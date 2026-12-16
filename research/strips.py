"""Whole Treasuries against the STRIPS that rebuild them: rich or cheap, bond by bond along the curve.

A coupon Treasury is a package of zeros. Each coupon is a coupon STRIP (C-STRIP: fungible, one CUSIP per
payment date whichever bond paid it) and the principal is the bond's own principal STRIP (P-STRIP, its
corpus). The package is priced two ways. On the strip curve, every cash flow, principal included, is
discounted at C-STRIP prices: every bond gets a value, so this reads the whole curve. Reconstitution puts
the coupons on C-STRIPS and the principal on the bond's own P-STRIP: what rebuilding the bond at the Fed
costs, so the bond against it is the stripping / reconstitution arbitrage before costs, for bonds whose
P-STRIP trades. The two differ by the corpus premium, the P-STRIP's price over the C-STRIP's on the same
date: strip-curve richness = reconstitution richness + corpus premium.

Rich is positive: the bond costs more than its strips (buy the strips, reconstitute, sell the bond); cheap
is negative (buy the bond, strip it, sell the pieces). In 32nds per 100 face, and in bp: the parallel shift
of the strip curve (continuously compounded) that reprices the package to the bond, comparable across
maturities. Bond dirty price is clean plus accrued at T+1, the settlement the strip prices are for; coupon
dates step back from maturity, and a month-end maturity pays on month-ends. Mid prices on both sides: no
bid/ask, Fed fees or financing. Settlement skips weekends, not holidays; bond-market holidays, when only some
bonds print, are dropped.

A coupon date with no priced C-STRIP that day takes a discount factor log-linear in time between its
neighbours. STRIPS whose price and yield imply a maturity far from the stored one are set aside: sec.strips
holds the wrong maturity for a few C-STRIPS (the first-coupon TINT override in data_pull/pull_strips.py
overwrites CUSIPs that pay later). The history starts in 2000. Bloomberg prices the quarterly C-STRIPS (the 15th
of Feb, May, Aug and Nov) every day; month-end and mid-month ones are patchy, so between quarterly dates the
curve is often interpolated. sec.strips holds the P-STRIPS of outstanding bonds only, and matured ones have
little Bloomberg history, so reconstitution and the corpus premium cover few bonds before about 2022.

Along the curve, bonds are grouped by years left to maturity around each benchmark tenor (TENOR_BUCKETS), and
each group's median, mean and quartiles are kept day by day. The signal test asks of each group's median two
things, measured from the next close (a value seen at today's close is acted on tomorrow): does it revert
(its correlation with its own change over the next h days, and its AR(1) half-life), and does it lead the
tenor's generic yield (correlation with that yield's change over the same days). A third column asks whether
single bonds revert: each bond's z against its own history so far against its own change. Windows overlap, so t
uses only non-overlapping windows and the numbers describe, they do not prove.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stats import half_life  # noqa: E402
from utils.helpers import query_db  # noqa: E402
from utils.market_data import load_wide  # noqa: E402

START = "2000-01-01"
UNIT = 32                      # richness in 32nds of a point
MATURITY_TOLERANCE = 0.1       # years between a STRIP's stored maturity and the one its price and yield imply
TENORS = (2, 3, 5, 7, 10, 20, 30)
# years left to maturity [from, to) that count as each point of the curve
TENOR_BUCKETS = {"2y": (1.0, 2.5), "3y": (2.5, 4.0), "5y": (4.0, 6.0), "7y": (6.0, 8.5), "10y": (8.5, 12.5),
                 "20y": (12.5, 22.5), "30y": (22.5, 31.0)}
YIELDS = {tenor: f"USGG{tenor[:-1]}YR Index" for tenor in TENOR_BUCKETS}  # each point's generic yield
MEASURES = ("recon", "rich", "corpus")  # vs reconstitution, vs the C-STRIP curve, corpus premium; {m}_bp columns
HORIZONS = (5, 10, 20)
CHANGE_DAYS = 20
FULL_DAY = 0.9                 # a day counts when at least this share of the usual number of bonds is valued
FULL_DAY_WINDOW = 21           # the usual number: the median count over this many closes, up to and including the day
Z_MIN_DAYS = 40


def load_strips(start: str = START) -> pl.DataFrame:
    """STRIP closes since `start`: ts, cusip, kind ('C' coupon, 'P' principal), maturity, parent (P only), px, yld."""
    raw = query_db(
        """
        SELECT e.ts, e.cusip, CASE WHEN s.strip_type = 'Coupon STRIP' THEN 'C' ELSE 'P' END AS kind,
               s.maturity_date AS maturity, s.parent_cusip AS parent,
               e.px_last::float AS px, e.yld_ytm_mid::float AS yld
        FROM md.strips_eod e JOIN sec.strips s USING (cusip)
        WHERE e.ts >= %s AND e.px_last > 0
          AND s.strip_type IN ('Coupon STRIP', 'Treasury Notes', 'Treasury Bonds')
        ORDER BY e.ts
        """,
        params=[start],
    )
    return pl.from_pandas(raw).with_columns(pl.col("ts").cast(pl.Date), pl.col("maturity").cast(pl.Date),
                                            pl.col("ts").dt.add_business_days(1).alias("settle"))


def check_maturities(strips: pl.DataFrame, tolerance: float = MATURITY_TOLERANCE) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(STRIPS kept, STRIPS set aside): set aside where price and yield imply a maturity `tolerance` years off.

    A zero's price is 100 / (1 + y/2)^(2T), so T = ln(100 / px) / (2 ln(1 + y/200)). Rows without a
    yield are kept.
    """
    implied = strips.with_columns(
        ((pl.col("maturity") - pl.col("settle")).dt.total_days() / 365.25).alias("years"),
        ((100.0 / pl.col("px")).log() / (2.0 * (1.0 + pl.col("yld") / 200.0).log())).alias("implied_years"))
    off = ((pl.col("implied_years") - pl.col("years")).abs() > tolerance).fill_null(False)
    return implied.filter(~off).drop("years", "implied_years"), implied.filter(off)


def tenor(term: str) -> str:
    """An auction's original term as the nearest standard tenor: '29-Year 9-Month' -> '30y'."""
    years = int(m.group(1)) if (m := re.search(r"(\d+)-Year", term or "")) else 0
    months = int(m.group(1)) if (m := re.search(r"(\d+)-Month", term or "")) else 0
    return f"{min(TENORS, key=lambda t: abs(t - years - months / 12))}y"


def load_bonds(start: str = START) -> pl.DataFrame:
    """Nominal fixed-coupon notes and bonds closing since `start`: ts, settle, cusip, coupon, maturity, issue, tenor, clean.

    Reopenings give a CUSIP several auction rows; coupon and maturity are the same on all of them, the issue
    date and original term are the first auction's, the term read as its standard tenor. Days before the
    bond settles (when-issued) are dropped. Callable bonds (the 1979-84 thirty-years, gone by 2014) are left out:
    priced to their call, they read hundreds of bp cheap to strips discounted to final maturity.
    """
    raw = query_db(
        """
        WITH terms AS (
            SELECT cusip, max(int_rate)::float AS coupon, max(maturity_date)::date AS maturity,
                   min(issue_date)::date AS issue,
                   (array_agg(original_security_term ORDER BY issue_date))[1] AS term
            FROM sec.auctioned_securities
            WHERE security_type IN ('Note', 'Bond') AND int_rate IS NOT NULL AND maturity_date > %s
              AND inflation_index_security = 'No' AND floating_rate = 'No' AND callable = 'No'
            GROUP BY cusip)
        SELECT e.ts, t.cusip, t.coupon, t.maturity, t.issue, t.term, e.px_last::float AS clean
        FROM terms t JOIN md.ust_eod e ON e.cusip = t.cusip
        WHERE e.ts >= %s AND e.px_last > 0
        ORDER BY e.ts
        """,
        params=[start, start],
    )
    tenors = {term: tenor(term) for term in raw["term"].unique()}
    return (pl.from_pandas(raw)
            .with_columns(pl.col("ts").cast(pl.Date), pl.col("maturity").cast(pl.Date), pl.col("issue").cast(pl.Date),
                          pl.col("term").replace_strict(tenors).alias("tenor"))
            .drop("term")
            .with_columns(pl.col("ts").dt.add_business_days(1).alias("settle"))
            .filter((pl.col("settle") >= pl.col("issue")) & (pl.col("settle") < pl.col("maturity"))))


def coupon_dates(maturity: dt.date, after: dt.date) -> list[dt.date]:
    """Semiannual coupon dates from the last one on or before `after` through maturity.

    Stepped back from maturity six months at a time. A maturity on the last day of its month pays on
    month-ends (a 30 Nov note pays 31 May); any other keeps its day, clamped to the month's length.
    """
    month_end = maturity.day == calendar.monthrange(maturity.year, maturity.month)[1]
    dates, hops = [], 0
    while True:
        year, month = divmod(maturity.year * 12 + maturity.month - 1 - 6 * hops, 12)
        last = calendar.monthrange(year, month + 1)[1]
        dates.append(dt.date(year, month + 1, last if month_end else min(maturity.day, last)))
        if dates[-1] <= after:
            return dates[::-1]
        hops += 1


def cash_flows(bonds: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(each bond-day's remaining cash flows: ts, settle, cusip, pay, cf, principal;
        each bond-day's accrued interest: ts, cusip, accrued).

    Accrued is act/act between the coupon dates either side of settlement.
    """
    first = bonds.group_by("cusip").agg(pl.col("maturity").first(), pl.col("settle").min())
    schedule = pl.DataFrame(
        [{"cusip": c, "pay": d} for c, m, s in first.iter_rows() for d in coupon_dates(m, s)],
        schema={"cusip": pl.String, "pay": pl.Date})
    every = bonds.select("ts", "settle", "cusip", "coupon", "maturity").join(schedule, on="cusip")
    accrued = (every.group_by("ts", "cusip")
               .agg(pl.col("coupon").first(),
                    pl.col("pay").filter(pl.col("pay") <= pl.col("settle")).max().alias("last"),
                    pl.col("pay").filter(pl.col("pay") > pl.col("settle")).min().alias("next"),
                    pl.col("settle").first())
               .select("ts", "cusip", (pl.col("coupon") / 2 * (pl.col("settle") - pl.col("last")).dt.total_days()
                                       / (pl.col("next") - pl.col("last")).dt.total_days()).alias("accrued")))
    flows = every.filter(pl.col("pay") > pl.col("settle")).select(
        "ts", "settle", "cusip", "pay", (pl.col("pay") == pl.col("maturity")).alias("principal"),
        (pl.col("coupon") / 2 + pl.when(pl.col("pay") == pl.col("maturity")).then(100.0).otherwise(0.0)).alias("cf"))
    return flows, accrued


def discount(flows: pl.DataFrame, coupon_strips: pl.DataFrame) -> pl.DataFrame:
    """`flows` with each payment's discount factor off that day's C-STRIPS: adds df.

    A date with its own C-STRIP takes its price / 100. Any other is log-linear in time between the
    C-STRIPS either side (settlement itself counts as a factor of 1); none beyond the longest C-STRIP.
    """
    points = pl.concat([
        coupon_strips.select("ts", pl.col("maturity").alias("pay"), (pl.col("px") / 100.0).log().alias("log_df")),
        coupon_strips.select("ts", pl.col("settle").alias("pay"), pl.lit(0.0).alias("log_df")).unique(),
    ]).group_by("ts", "pay").agg(pl.col("log_df").mean()).sort("pay")
    ordered = flows.sort("pay")
    lo = ordered.join_asof(points.rename({"pay": "pay_lo", "log_df": "ldf_lo"}), left_on="pay", right_on="pay_lo",
                           by="ts", strategy="backward", check_sortedness=False)
    both = lo.join_asof(points.rename({"pay": "pay_hi", "log_df": "ldf_hi"}), left_on="pay", right_on="pay_hi",
                        by="ts", strategy="forward", check_sortedness=False)
    span = (pl.col("pay_hi") - pl.col("pay_lo")).dt.total_days()
    weight = (pl.col("pay") - pl.col("pay_lo")).dt.total_days() / span
    log_df = (pl.when(pl.col("pay_lo") == pl.col("pay")).then(pl.col("ldf_lo"))
              .otherwise(pl.col("ldf_lo") + weight * (pl.col("ldf_hi") - pl.col("ldf_lo"))))
    return both.with_columns(log_df.exp().alias("df")).drop("pay_lo", "ldf_lo", "pay_hi", "ldf_hi")


def value_bonds(bonds: pl.DataFrame, flows: pl.DataFrame, accrued: pl.DataFrame,
                principal_strips: pl.DataFrame) -> pl.DataFrame:
    """Per bond-day: the package values, and the bond's richness to each in 32nds and bp.

    strip_value discounts every flow on C-STRIPS; recon_value swaps the principal for the bond's own P-STRIP.
    risk = sum(t x cf x df), so a price gap / (risk x 1e-4) is the parallel shift of the strip curve, in bp,
    that closes it. corpus_bp is the P-STRIP's continuously compounded yield below the C-STRIP curve's at
    maturity: positive, the corpus trades rich.
    """
    years = (pl.col("pay") - pl.col("settle")).dt.total_days() / 365.25
    package = (flows.group_by("ts", "cusip")
               .agg((pl.col("cf") * pl.col("df")).sum().alias("strip_value"),
                    (pl.col("cf") * pl.col("df") * years).sum().alias("risk"),
                    pl.col("df").filter(pl.col("principal")).first().alias("df_maturity"),
                    pl.col("df").is_null().any().alias("unpriced"), pl.len().alias("flows")))
    corpus = principal_strips.select("ts", pl.col("parent").alias("cusip"), pl.col("maturity").alias("p_maturity"),
                                     pl.col("px").alias("p_strip"), pl.col("yld").alias("p_yld")
                                     ).unique(["ts", "cusip"], keep="first")
    gap = lambda value: pl.col("dirty") - pl.col(value)  # noqa: E731
    out = (bonds.join(accrued, on=["ts", "cusip"]).join(package, on=["ts", "cusip"])
           .filter(~pl.col("unpriced"))
           .join(corpus, on=["ts", "cusip"], how="left")
           .with_columns(pl.when(pl.col("p_maturity") == pl.col("maturity")).then(pl.col("p_strip")).alias("p_strip"))
           .with_columns((pl.col("clean") + pl.col("accrued")).alias("dirty"),
                         ((pl.col("maturity") - pl.col("settle")).dt.total_days() / 365.25).alias("years"),
                         (pl.col("strip_value") - 100.0 * pl.col("df_maturity") + pl.col("p_strip")).alias("recon_value"))
           .with_columns((gap("strip_value") * UNIT).alias("rich_32"), (gap("strip_value") * 1e4 / pl.col("risk")).alias("rich_bp"),
                         (gap("recon_value") * UNIT).alias("recon_32"), (gap("recon_value") * 1e4 / pl.col("risk")).alias("recon_bp"),
                         ((pl.col("p_strip") - 100.0 * pl.col("df_maturity")) * UNIT).alias("corpus_32"),
                         ((pl.col("p_strip") / (100.0 * pl.col("df_maturity"))).log() / pl.col("years") * 1e4).alias("corpus_bp"))
           .drop("unpriced", "p_maturity"))
    return out.sort("cusip", "ts")


def full_days(valued: pl.DataFrame, share: float = FULL_DAY, window: int = FULL_DAY_WINDOW) -> pl.DataFrame:
    """Only the days on which at least `share` of the usual number of bonds was valued.

    On bond-market holidays Bloomberg still stores a close for every STRIP but only stale ones for some bonds,
    and a bad STRIPS day can leave the long end unpriced: either way, a partial day is dropped. The usual number
    is the median over the `window` closes up to the day, not over the whole history: the universe has grown from
    about 150 bonds a day in 2000 to about 340, and a whole-history median reads the early years as partial.
    """
    counts = (valued.group_by("ts").len().sort("ts")
              .with_columns(pl.col("len").rolling_median(window, min_samples=1).alias("usual")))
    full = counts.filter(pl.col("len") >= share * pl.col("usual"))["ts"]
    return valued.filter(pl.col("ts").is_in(full.implode()))


def with_history_stats(valued: pl.DataFrame, measures=MEASURES, change_days: int = CHANGE_DAYS,
                       z_min: int = Z_MIN_DAYS) -> pl.DataFrame:
    """Adds, per measure, each bond's change in bp over `change_days` closes and its z against its own history.

    The z is expanding (only days up to each row), from `z_min` closes: {m}_chg20 and {m}_z. With history
    starting May 2026 they describe, they do not test.
    """
    by = {"partition_by": "cusip", "order_by": "ts"}
    out = valued
    for m in measures:
        bp = pl.col(f"{m}_bp")
        seen = bp.cum_count().over(**by)
        mean = bp.cum_sum().over(**by) / seen
        var = ((bp ** 2).cum_sum().over(**by) / seen - mean ** 2) * seen / (seen - 1)
        out = out.with_columns((bp - bp.shift(change_days).over(**by)).alias(f"{m}_chg{change_days}"),
                               pl.when(bp.is_not_null() & (seen >= z_min)).then((bp - mean) / var.sqrt()).alias(f"{m}_z"))
    return out


def on_the_run(valued: pl.DataFrame) -> pl.Series:
    """Per bond-day: is it the latest issue of its tenor as of that day."""
    newest = pl.col("issue") == pl.col("issue").max().over("ts", "tenor")
    return valued.select(newest.alias("otr"))["otr"]


def tenor_bucket(buckets: dict = TENOR_BUCKETS) -> pl.Expr:
    """The point of the curve a row's years to maturity falls in, as `bucket` (null outside every bucket)."""
    out = pl.lit(None, pl.String)
    for name, (lo, hi) in reversed(list(buckets.items())):
        out = pl.when((pl.col("years") >= lo) & (pl.col("years") < hi)).then(pl.lit(name)).otherwise(out)
    return out.alias("bucket")


def tenor_history(valued: pl.DataFrame) -> pl.DataFrame:
    """Each point of the curve per day and measure: ts, bucket, measure, median, mean, p25, p75, bonds (bp)."""
    return (valued.with_columns(tenor_bucket()).drop_nulls("bucket")
            .select("ts", "bucket", *[f"{m}_bp" for m in MEASURES])
            .unpivot(index=["ts", "bucket"], variable_name="measure").drop_nulls("value")
            .with_columns(pl.col("measure").str.strip_suffix("_bp"))
            .group_by("ts", "bucket", "measure")
            .agg(pl.col("value").median().alias("median"), pl.col("value").mean().alias("mean"),
                 pl.col("value").quantile(0.25).alias("p25"), pl.col("value").quantile(0.75).alias("p75"),
                 pl.len().alias("bonds"))
            .sort("measure", "bucket", "ts"))


def tenor_table(history: pl.DataFrame, asof: dt.date) -> pl.DataFrame:
    """The day's points of the curve, in curve order: tenor, years, bonds, p_strips, then median and mean per measure."""
    now = history.filter(pl.col("ts") == asof)
    rows = []
    for bucket, (lo, hi) in TENOR_BUCKETS.items():
        row = {"tenor": bucket, "years": f"{lo:g}-{hi:g}"}
        for m in MEASURES:
            one = now.filter((pl.col("bucket") == bucket) & (pl.col("measure") == m))
            row.update({f"{m}_bonds": one["bonds"][0] if one.height else 0,
                        f"{m}_median": one["median"][0] if one.height else None,
                        f"{m}_mean": one["mean"][0] if one.height else None})
        rows.append(row)
    return pl.DataFrame(rows).rename({"rich_bonds": "bonds", "recon_bonds": "p_strips"}).drop("corpus_bonds")


def load_yields(start: str = START) -> pl.DataFrame:
    """Each point of the curve's generic yield in bp: ts, 2y, 3y, ..., 30y."""
    return load_wide(YIELDS, start=start, bps_cols="all").sort("ts")


def _ahead(col: pl.Expr, horizon: int) -> pl.Expr:
    """The change over the `horizon` closes after the next one: what a value seen at today's close earns from tomorrow."""
    return col.shift(-(1 + horizon)) - col.shift(-1)


def _corr(frame: pl.DataFrame, x: str, y: str, horizon: int) -> tuple[float | None, float | None, int]:
    """(Pearson correlation of x with y, its t on non-overlapping windows only, number of pairs)."""
    pairs = frame.select(x, y).drop_nulls().filter(pl.col(x).is_finite() & pl.col(y).is_finite())
    if pairs.height < 10 or not (pairs[x].std() > 0 and pairs[y].std() > 0):  # too few, or a flat series
        return None, None, pairs.height
    r = float(np.corrcoef(pairs[x], pairs[y])[0, 1])
    windows = pairs.height / horizon
    t = r * np.sqrt(windows - 2) / np.sqrt(1 - r * r) if windows > 2 and abs(r) < 1 else None
    return r, t, pairs.height


def tenor_series(history: pl.DataFrame, yields: pl.DataFrame, bucket: str, measure: str, horizon: int) -> pl.DataFrame:
    """One point of the curve through time: ts, median, mean, p25, p75, and the median's and yield's changes ahead."""
    return (history.filter((pl.col("bucket") == bucket) & (pl.col("measure") == measure))
            .join(yields.select("ts", pl.col(bucket).alias("yield")), on="ts", how="left").sort("ts")
            .with_columns(_ahead(pl.col("median"), horizon).alias("ahead"),
                          _ahead(pl.col("yield"), horizon).alias("yield_ahead")))


def scorecard(history: pl.DataFrame, valued: pl.DataFrame, yields: pl.DataFrame, measure: str,
              horizon: int) -> pl.DataFrame:
    """Per point of the curve: does its median `measure` revert, does it lead the tenor's yield, do single bonds revert.

    revert: corr(median today, its change over the `horizon` closes after the next); negative, it comes back.
    leads_yield: corr(median today, the tenor's generic yield change over the same closes); positive, bonds rich
    to their strips come before a higher yield. bonds_revert: each bond's z against its own history so far
    against its own change, pooled over the bucket's bonds. t counts only non-overlapping windows.
    """
    bonds = valued.with_columns(tenor_bucket(),
                                _ahead(pl.col(f"{measure}_bp"), horizon).over("cusip", order_by="ts").alias("ahead"))
    rows = []
    for bucket, (lo, hi) in TENOR_BUCKETS.items():
        one = tenor_series(history, yields, bucket, measure, horizon)
        revert, revert_t, days = _corr(one, "median", "ahead", horizon)
        leads, leads_t, _ = _corr(one, "median", "yield_ahead", horizon)
        single, _, pairs = _corr(bonds.filter(pl.col("bucket") == bucket), f"{measure}_z", "ahead", horizon)
        level = one["median"].drop_nulls()
        rows.append({"tenor": bucket, "years": f"{lo:g}-{hi:g}", "days": days,
                     "now": level[-1] if len(level) else None,
                     "half_life": half_life(level) if len(level) > 20 else None,
                     "revert": revert, "revert_t": revert_t, "leads_yield": leads, "leads_yield_t": leads_t,
                     "bonds_revert": single, "bond_pairs": pairs})
    return pl.DataFrame(rows)


def strip_curve_today(strips: pl.DataFrame, asof: dt.date) -> pl.DataFrame:
    """The day's STRIPS by maturity: kind, maturity, years, px, yld (Bloomberg's, semiannual)."""
    return (strips.filter(pl.col("ts") == asof)
            .select("kind", "cusip", "maturity", ((pl.col("maturity") - pl.col("settle")).dt.total_days() / 365.25)
                    .alias("years"), "px", "yld", "parent").sort("maturity"))


def default_bond(today: pl.DataFrame) -> str:
    """The bond a history chart opens on: the on-the-run 10y, else the longest bond."""
    otr = today.filter(pl.col("otr") & (pl.col("tenor") == "10y"))
    return (otr if not otr.is_empty() else today.sort("maturity").tail(1))["cusip"][0]


@lru_cache(maxsize=1)
def study(start: str = START) -> dict:
    """Everything the STRIPS tab shows. Cached: the tab's Update clears it to reload."""
    strips, set_aside = check_maturities(load_strips(start))
    coupon_strips, principal_strips = strips.filter(pl.col("kind") == "C"), strips.filter(pl.col("kind") == "P")
    bonds = load_bonds(start).filter(pl.col("ts").is_in(coupon_strips["ts"].unique().implode()))
    flows, accrued = cash_flows(bonds)
    valued = value_bonds(bonds, discount(flows, coupon_strips), accrued, principal_strips)
    valued = full_days(valued)
    valued = with_history_stats(valued.with_columns(on_the_run(valued)))
    asof, history = valued["ts"].max(), tenor_history(valued)
    return dict(asof=asof, start=valued["ts"].min(), valued=valued, today=valued.filter(pl.col("ts") == asof).sort("maturity"),
                history=history, tenors=tenor_table(history, asof), yields=load_yields(start),
                curve=strip_curve_today(strips, asof), set_aside=set_aside.filter(pl.col("ts") == asof))


def main(start: str = START) -> dict:
    # load STRIPS and set aside the ones whose stored maturity their price contradicts
    raw_strips = load_strips(start)
    strips, set_aside = check_maturities(raw_strips)
    coupon_strips, principal_strips = strips.filter(pl.col("kind") == "C"), strips.filter(pl.col("kind") == "P")

    # bonds on days the C-STRIP curve exists, and their remaining cash flows and accrued
    bonds = load_bonds(start).filter(pl.col("ts").is_in(coupon_strips["ts"].unique().implode()))
    flows, accrued = cash_flows(bonds)

    # discount every flow on the day's C-STRIPS, value the package both ways, and the bond against each;
    # drop partial (holiday) days, then each bond's change and z against its own history
    discounted = discount(flows, coupon_strips)
    valued = value_bonds(bonds, discounted, accrued, principal_strips)
    valued = full_days(valued)
    valued = with_history_stats(valued.with_columns(on_the_run(valued)))

    # today along the curve, and each point of the curve's spread of values through time
    asof = valued["ts"].max()
    today = valued.filter(pl.col("ts") == asof).sort("maturity")
    history = tenor_history(valued)
    tenors = tenor_table(history, asof)

    # does each point's value carry information: reverting, leading its yield, single bonds reverting
    yields = load_yields(start)
    scores = {(m, h): scorecard(history, valued, yields, m, h) for m in MEASURES for h in HORIZONS}

    with pl.Config(tbl_rows=400, tbl_cols=20, tbl_width_chars=250, float_precision=2):
        print(f"as of {asof}: {today.height} bonds valued, {today['recon_32'].is_not_null().sum()} with a priced P-STRIP; "
              f"{set_aside['cusip'].n_unique()} STRIPS set aside for a contradicted maturity")
        print(today.select("cusip", "tenor", "otr", "coupon", "maturity", "clean", "dirty", "strip_value", "rich_32",
                           "rich_bp", "recon_32", "recon_bp", "corpus_bp", "recon_z"))
        print(tenors)
        for (m, h), score in scores.items():
            print(f"{m} · {h}d ahead", score)
    return dict(raw_strips=raw_strips, strips=strips, set_aside=set_aside, bonds=bonds, flows=flows, accrued=accrued,
                discounted=discounted, valued=valued, asof=asof, today=today, history=history, tenors=tenors,
                yields=yields, scores=scores)


if __name__ == "__main__":
    main(*sys.argv[1:2])
