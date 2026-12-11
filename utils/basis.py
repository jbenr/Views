"""Cash-versus-futures basis for the Treasury futures complex.

Everything needed to turn `md.fut_eod` + `sec.fut_contracts.dlv_basket` +
`md.ust_eod` into a daily net basis series per contract root. This is data
access and rate construction, so it lives in utils/ alongside market_data;
`book/basis/cash_futures.py` is the strategy that trades the output.

    from utils.basis import net_basis, basis_panel, futures_roll, futures_roll_panel

    nb = net_basis(["TY", "US"], start="2015-01-01")
    panel = basis_panel(nb)
    roll = futures_roll(["TY", "US"], start="2015-01-01")
    roll_panel = futures_roll_panel(roll)

The measure. For each date pick the front contract (rolling to the deferred
one once the front is within `min_days` of delivery), price every bond in its
deliverable basket forward to the delivery date at the financing rate, and
compare against the futures invoice price. Writing d for the dirty price, r
for financing, n for days to delivery, and c for a coupon paid nc days before
delivery (zero when none falls in the window):

    forward_clean = d(1 + r n/360) - c(1 + r nc/360) - ai_delivery
    net_basis     = forward_clean - futures_px * conversion_factor
    implied_repo  solves  d(1 + r n/360) - c(1 + r nc/360) = invoice
                  where   invoice = futures_px * cf + ai_delivery

The CTD is the bond with the highest implied repo — equivalently the lowest
net basis. Net basis is the delivery option premium: buying the basis (long
cash, short futures) pays it, so a rich net basis is a sell.

Which series to trade on. `net_basis_32` is the measure in 32nds and is the
signal series: its noise is roughly constant across the contract cycle
(median |value| moves only 1.7 -> 2.2 from 15 to 105 days to delivery).
`net_basis_bps` restates the same number as an implied-repo spread, which is
easier to read but divides by days-to-delivery and so amplifies a fixed price
error as delivery approaches — median |spread| runs 88bp inside 30 days
against 23bp beyond 105. Treat it as a diagnostic, not a signal.

Strike times. Futures prices are the 3pm New York settlement; md.ust_eod bond
closes are 5pm. Mixing them puts the 3pm-to-5pm market move into the basis,
which for TY is 3.7/32 of daily noise against 0.5/32 on synchronous closes.
Everything here therefore defaults to the 3pm bond closes in md.ust_eod_3pm
(data_pull/pull_dlv_3pm.py, every deliverable from 2008-07-15); pass
cash_close="5pm" for the md.ust_eod closes, which go back further.

Two approximations, both deliberate and both material enough to state:

  * There is no repo rate in the database. Financing is proxied by the front
    SOFR future (`SFR1`, 2018+) falling back to the front Fed Funds future
    (`FF1`, 2000+). Both are unsecured/GC-ish overnight expectations, while
    true term repo on CTD collateral trades special (below SOFR), so the
    measured net basis is biased low and special-collateral richness shows up
    inside the signal rather than being netted out of it.
  * Delivery is assumed to occur on the last business day of the contract
    month, which is what a short with a positive-carry bond would do. The
    timing option is therefore not priced separately.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from utils.helpers import query_db

DELIVERABLE_ROOTS = ["TU", "FV", "TY", "UXY", "US", "WN"]

# Bloomberg futures month codes, used to recover a contract month for the
# handful of contracts whose sec.fut_contracts metadata was never populated.
MONTH_CODES = {
    "F": 1, "G": 2, "H": 3, "J": 4, "K": 5, "M": 6,
    "N": 7, "Q": 8, "U": 9, "V": 10, "X": 11, "Z": 12,
}

# Clean prices outside this band are quote errors rather than bonds. The
# common case is a when-issued row where px_last and yld_ytm_mid are
# transposed; the issue-date filter catches most of those and this catches
# the rest.
PRICE_BOUNDS = (20.0, 200.0)

# Bond closes by strike time. Futures settle at 3pm New York; see the module
# docstring for why the choice matters.
CASH_TABLES = {"5pm": "md.ust_eod", "3pm": "md.ust_eod_3pm"}


# ── loaders ──────────────────────────────────────────────────────────────────

def load_futures(roots: list[str], start: str) -> pl.DataFrame:
    """Front and deferred generic futures prices: ts, root, rank, contract, fut_px, volume."""
    generics = [f"{root}{rank}" for root in roots for rank in (1, 2)]
    raw = query_db(
        """
        SELECT ts, generic_ticker, contract, px_last::float AS fut_px, volume::float AS volume
        FROM md.fut_eod
        WHERE generic_ticker = ANY(%s) AND ts >= %s AND px_last IS NOT NULL
        ORDER BY ts
        """,
        params=[generics, start],
    )
    return pl.from_pandas(raw).with_columns(
        pl.col("ts").cast(pl.Date),
        pl.col("generic_ticker").str.replace(r"\d+$", "").alias("root"),
        pl.col("generic_ticker").str.extract(r"(\d+)$").cast(pl.Int8).alias("rank"),
    ).drop("generic_ticker")


def volume_front(futures: pl.DataFrame) -> pl.DataFrame:
    """Per (ts, root), the contract that traded more on its previous weekday: the one
    a desk is actually in. `futures` is `load_futures` output, or rows of it."""
    # Weekend rows are partial Sunday-evening sessions; they are not a prior day.
    return (
        futures.filter(pl.col("ts").dt.weekday() <= 5)
        .sort("ts")
        .with_columns(pl.col("volume").shift(1).over("contract").alias("prior_volume"))
        .sort(["ts", "root", "prior_volume", "rank"], descending=[False, False, True, False], nulls_last=True)
        .group_by(["ts", "root"], maintain_order=True)
        .first()
    )


def load_baskets(roots: list[str]) -> pl.DataFrame:
    """Deliverable baskets: contract, cusip (8-char), conversion factor.

    dlv_basket stores 8-character CUSIPs while md.ust_eod and
    sec.auctioned_securities store the 9-character form, so every join
    against a basket goes through left(cusip, 8).
    """
    raw = query_db(
        """
        SELECT contract,
               jsonb_array_elements(dlv_basket->'deliverables')->>'cusip' AS cusip,
               (jsonb_array_elements(dlv_basket->'deliverables')->>'conversion_factor')::float AS cf
        FROM sec.fut_contracts
        WHERE generic_ticker = ANY(%s) AND dlv_basket IS NOT NULL
        """,
        params=[roots],
    )
    return pl.from_pandas(raw).filter(pl.col("cf") > 0)


def load_bond_terms(cusips: list[str]) -> pl.DataFrame:
    """Coupon, maturity and original issue date per deliverable CUSIP.

    Reopenings give a CUSIP several auction rows; the coupon and maturity are
    invariant across them but int_rate is null on some, hence the max(). The
    issue date is taken as the earliest, which is when the bond starts
    trading for real rather than when-issued.
    """
    raw = query_db(
        """
        SELECT left(cusip, 8)      AS cusip,
               max(int_rate)::float AS coupon,
               max(maturity_date)::date AS maturity,
               min(issue_date)::date    AS issue_date
        FROM sec.auctioned_securities
        WHERE left(cusip, 8) = ANY(%s) AND int_rate IS NOT NULL
        GROUP BY 1
        """,
        params=[cusips],
    )
    return pl.from_pandas(raw).with_columns(
        pl.col("maturity").cast(pl.Date), pl.col("issue_date").cast(pl.Date)
    )


def load_deliverable_prices(cusips: list[str], start: str, cash_close: str = "3pm") -> pl.DataFrame:
    """Clean prices for deliverable CUSIPs: ts, cusip, clean.

    `cash_close` picks the bond close: "3pm" is md.ust_eod_3pm, struck with
    the futures settlement and stored from 2008-07-15; "5pm" is md.ust_eod.
    """
    raw = query_db(
        f"""
        SELECT ts, left(cusip, 8) AS cusip, px_last::float AS clean
        FROM {CASH_TABLES[cash_close]}
        WHERE left(cusip, 8) = ANY(%s) AND ts >= %s
          AND px_last BETWEEN %s AND %s
        ORDER BY ts
        """,
        params=[cusips, start, *PRICE_BOUNDS],
    )
    return pl.from_pandas(raw).with_columns(pl.col("ts").cast(pl.Date))


def load_financing(start: str) -> pl.DataFrame:
    """Financing proxy in percent: front SOFR future, falling back to Fed Funds.

    SFR1 only starts in 2018; FF1 goes back to 2000 and tracks it closely
    (2.44 vs 2.37 in mid-2019, 3.645 vs 3.633 in mid-2026), so the splice is
    not a regime break in the signal.
    """
    raw = query_db(
        """
        SELECT ts, generic_ticker, 100.0 - px_last::float AS rate
        FROM md.fut_eod
        WHERE generic_ticker IN ('SFR1', 'FF1') AND ts >= %s
          AND px_last IS NOT NULL
        """,
        params=[start],
    )
    wide = pl.from_pandas(raw).with_columns(pl.col("ts").cast(pl.Date)).pivot(
        index="ts", on="generic_ticker", values="rate"
    )
    for col in ("SFR1", "FF1"):
        if col not in wide.columns:
            wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(col))
    return wide.select(
        "ts", pl.coalesce("SFR1", "FF1").alias("financing")
    ).drop_nulls().sort("ts")


def delivery_dates(roots: list[str], observed_last: dict[str, dt.date]) -> dict[str, dt.date]:
    """Delivery date per contract: its last delivery day as stored in sec.fut_contracts
    (TU and FV deliver until the third business day of the next month, the rest on the
    last business day of the contract month), else the last business day of the month.

    contract_month comes from sec.fut_contracts where it was populated. Twelve
    contracts (the H5/M5 cycle) never got their metadata pulled, so their
    month is recovered from the Bloomberg month code plus the year implied by
    the last date the contract traded.
    """
    raw = query_db(
        """
        SELECT contract, generic_ticker AS root, contract_month, last_delivery_date::date AS last_delivery
        FROM sec.fut_contracts
        WHERE generic_ticker = ANY(%s)
        """,
        params=[roots],
    )
    known = pl.from_pandas(raw)

    out: dict[str, dt.date] = {}
    for row in known.iter_rows(named=True):
        contract, month = row["contract"], row["contract_month"]
        if row["last_delivery"] is not None:
            out[contract] = row["last_delivery"]
            continue
        if month is None:
            month = _month_from_ticker(contract, row["root"], observed_last.get(contract))
        if month is not None:
            out[contract] = _last_business_day(month)
    return out


def _month_from_ticker(contract: str, root: str, last_traded: dt.date | None) -> dt.date | None:
    """Contract month from the ticker's month code, e.g. TYM5 -> June of its year.

    The year digit is ambiguous (TYM5 could be 2005, 2015 or 2025), so the
    year is taken as whichever candidate places the contract month at or just
    after the last date the contract actually traded.
    """
    if last_traded is None:
        return None
    code = contract[len(root):][:1]
    month = MONTH_CODES.get(code)
    if month is None:
        return None
    for year in (last_traded.year, last_traded.year + 1):
        candidate = dt.date(year, month, 1)
        if candidate >= dt.date(last_traded.year, last_traded.month, 1):
            return candidate
    return None


def _last_business_day(month_start: dt.date) -> dt.date:
    day = (month_start.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    day -= dt.timedelta(days=1)
    while day.weekday() >= 5:
        day -= dt.timedelta(days=1)
    return day


# ── accrued interest ─────────────────────────────────────────────────────────

def _shift_back_months(date: pl.Expr, months: pl.Expr) -> pl.Expr:
    """`date` moved back `months` months, day clamped to the target month.

    Clamping is what makes end-of-month maturities work: a bond maturing
    31 Dec pays on 30 Jun, not an invalid 31 Jun.
    """
    total = date.dt.year() * 12 + date.dt.month() - 1 - months
    year = (total // 12).cast(pl.Int32)
    month = (total % 12 + 1).cast(pl.Int8)
    month_len = pl.date(year, month, 1).dt.month_end().dt.day()
    return pl.date(year, month, pl.min_horizontal(date.dt.day(), month_len))


def coupon_period(maturity: pl.Expr, on: pl.Expr, months: int = 6) -> tuple[pl.Expr, pl.Expr]:
    """The coupon dates bracketing `on`, as (previous, next).

    Coupon dates are stepped back from maturity in hops of `months`: six for
    semiannual coupons, twelve for annual.
    """
    gap_months = (
        maturity.dt.year() * 12 + maturity.dt.month()
        - on.dt.year() * 12 - on.dt.month()
    )
    hops = gap_months // months
    # A first guess of `hops` can land after `on` when the day of month falls
    # later than `on`'s; one more hop back always brackets it.
    guess = _shift_back_months(maturity, hops * months)
    hops = hops + (guess > on).cast(pl.Int32)
    return (
        _shift_back_months(maturity, hops * months),
        _shift_back_months(maturity, (hops - 1) * months),
    )


def accrued_interest(coupon: pl.Expr, maturity: pl.Expr, on: pl.Expr, months: int = 6) -> pl.Expr:
    """Act/act accrued interest per 100 face, coupons every `months` months."""
    last, nxt = coupon_period(maturity, on, months)
    elapsed = (on - last).dt.total_days()
    period = (nxt - last).dt.total_days()
    return coupon * months / 12.0 * elapsed / period


# ── the basis ────────────────────────────────────────────────────────────────

def basket_basis(
    roots: list[str] | None = None,
    start: str = "2010-01-01",
    min_days: int = 15,
    cash_close: str = "3pm",
    deferred: bool = False,
    volume_roll: bool = False,
) -> pl.DataFrame:
    """Every deliverable of the chosen contract, each day, priced against the future.

    One row per (ts, root, cusip): forward price, invoice, gross and net basis in
    price points and implied repo. `net_basis` keeps only each day's CTD row.

    Bond closes default to 3pm so they are struck with the futures settlement;
    days with no 3pm close (early market closes, anything before 2008-07-15)
    drop out.

    `min_days` is the roll rule — once the front contract is within this many
    calendar days of its assumed delivery date the deferred contract takes
    over. It keeps the series continuous and keeps implied repo, which
    divides by days-to-delivery, away from its singularity. `deferred` prices
    the deferred contract (generic rank 2) every day instead. `volume_roll`
    takes whichever contract traded more on its previous weekday, the one a
    desk is actually in; volume crosses before first notice, well ahead of the
    min_days cutoff.
    """
    roots = list(roots or DELIVERABLE_ROOTS)

    futures = load_futures(roots, start)
    baskets = load_baskets(roots).filter(
        pl.col("contract").is_in(futures["contract"].unique().implode())
    )
    cusips = baskets["cusip"].unique().to_list()
    terms = load_bond_terms(cusips)
    prices = load_deliverable_prices(cusips, start, cash_close)
    financing = load_financing(start)

    observed_last = {
        row["contract"]: row["last_ts"]
        for row in futures.group_by("contract")
        .agg(pl.col("ts").max().alias("last_ts"))
        .iter_rows(named=True)
    }
    delivery = delivery_dates(roots, observed_last)
    futures = futures.with_columns(
        pl.col("contract").replace_strict(delivery, default=None).alias("delivery")
    ).drop_nulls("delivery")

    # Roll rule: front contract until it is inside min_days of delivery, then
    # the deferred one. Ranking by (days_to_delivery >= min_days, -rank)
    # prefers the nearest contract that still clears the threshold.
    candidates = futures.with_columns(
        (pl.col("delivery") - pl.col("ts")).dt.total_days().alias("n_days")
    ).filter(pl.col("n_days") >= min_days)
    if deferred:
        chosen = candidates.filter(pl.col("rank") == 2)
    elif volume_roll:
        chosen = volume_front(candidates)
    else:
        chosen = (
            candidates.sort(["ts", "root", "rank"])
            .group_by(["ts", "root"], maintain_order=True)
            .first()
        )

    quotes = (
        chosen.join(baskets, on="contract")
        .join(prices, on=["ts", "cusip"])
        .join(terms, on="cusip")
        .join(financing, on="ts")
        # A bond quoted before it is issued is a when-issued quote, and
        # md.ust_eod transposes price and yield on those rows.
        .filter(pl.col("ts") >= pl.col("issue_date"))
    )

    return quotes.with_columns(
        accrued_interest(pl.col("coupon"), pl.col("maturity"), pl.col("ts")).alias("ai_now"),
        accrued_interest(pl.col("coupon"), pl.col("maturity"), pl.col("delivery")).alias("ai_dlv"),
        coupon_period(pl.col("maturity"), pl.col("ts"))[1].alias("next_coupon"),
    ).with_columns(
        (pl.col("clean") + pl.col("ai_now")).alias("dirty"),
        (pl.col("fut_px") * pl.col("cf")).alias("principal_invoice"),
        # A coupon falling between the quote date and delivery is cash in the
        # holder's hand for the rest of the window. Dropping it understates
        # the forward price by a whole coupon. A contract cycle is under six
        # months, so there is at most one.
        pl.when(pl.col("next_coupon") <= pl.col("delivery"))
        .then(pl.col("coupon") / 2.0)
        .otherwise(0.0)
        .alias("coupon_cash"),
        pl.when(pl.col("next_coupon") <= pl.col("delivery"))
        .then((pl.col("delivery") - pl.col("next_coupon")).dt.total_days())
        .otherwise(0)
        .alias("coupon_days"),
    ).with_columns(
        (pl.col("principal_invoice") + pl.col("ai_dlv")).alias("invoice"),
        (
            pl.col("dirty")
            * (1.0 + pl.col("financing") / 100.0 * pl.col("n_days") / 360.0)
            - pl.col("coupon_cash")
            * (1.0 + pl.col("financing") / 100.0 * pl.col("coupon_days") / 360.0)
            - pl.col("ai_dlv")
        ).alias("forward_clean"),
    ).with_columns(
        (pl.col("clean") - pl.col("principal_invoice")).alias("gross_basis"),
        (pl.col("forward_clean") - pl.col("principal_invoice")).alias("net_basis"),
        # The r that makes the purchase grow exactly into the invoice:
        #   dirty(1 + r n/360) - c(1 + r nc/360) = invoice
        (
            (pl.col("invoice") + pl.col("coupon_cash") - pl.col("dirty"))
            / (
                pl.col("dirty") * pl.col("n_days") / 360.0
                - pl.col("coupon_cash") * pl.col("coupon_days") / 360.0
            )
            * 100.0
        ).alias("implied_repo"),
    )


def net_basis(
    roots: list[str] | None = None,
    start: str = "2010-01-01",
    min_days: int = 15,
    cash_close: str = "3pm",
    volume_roll: bool = False,
) -> pl.DataFrame:
    """Daily CTD net basis per contract root.

    One row per (ts, root): the deliverable with the highest implied repo,
    its net basis in 32nds, and the implied-repo spread to financing in bps.
    See `basket_basis` for the roll rule.

    Bond closes default to 3pm, as in `basket_basis`.
    """
    priced = basket_basis(roots, start, min_days, cash_close, volume_roll=volume_roll)
    ctd = (
        priced.drop_nulls(["implied_repo", "net_basis"])
        .sort(["ts", "root", "implied_repo"], descending=[False, False, True])
        .group_by(["ts", "root"], maintain_order=True)
        .first()
        .sort(["root", "ts"])
    )

    return ctd.select(
        "ts",
        "root",
        "contract",
        "delivery",
        "n_days",
        pl.col("cusip").alias("ctd"),
        "coupon",
        "maturity",
        "cf",
        "clean",
        "fut_px",
        "financing",
        "implied_repo",
        (pl.col("gross_basis") * 32.0).alias("gross_basis_32"),
        (pl.col("net_basis") * 32.0).alias("net_basis_32"),
        # The rate view of the same number: positive means the basis is rich,
        # i.e. implied repo sits below financing. Unlike the 32nds it is
        # roughly invariant to days-to-delivery and comparable across roots.
        ((pl.col("financing") - pl.col("implied_repo")) * 100.0).alias("net_basis_bps"),
    )


def basis_panel(nb: pl.DataFrame) -> pl.DataFrame:
    """Pivot `net_basis` output wide, one signal and one tradable level per root.

    Per root:
      {root}_nb_bps  implied-repo spread in bps — the signal series
      {root}_nb32    net basis in 32nds — the trader's quote
      {root}_level   roll-stitched net basis in 32nds — what the engine marks

    The level exists because net basis is quoted per contract and jumps at
    every roll. Stitching accumulates within-contract changes only, so the
    roll gap never lands in the P&L; the series is a running 32nds total for
    a position held continuously through rolls, which is the back-adjusted
    convention futures P&L is always marked on.
    """
    stitched = nb.sort(["root", "ts"]).with_columns(
        pl.when(pl.col("contract") == pl.col("contract").shift(1).over("root"))
        .then(pl.col("net_basis_32").diff().over("root"))
        .otherwise(0.0)
        .alias("d_nb32")
    ).with_columns(
        pl.col("d_nb32").fill_null(0.0).cum_sum().over("root").alias("level")
    )

    frames = []
    for root in stitched["root"].unique(maintain_order=True):
        part = stitched.filter(pl.col("root") == root).select(
            "ts",
            pl.col("net_basis_bps").alias(f"{root}_nb_bps"),
            pl.col("net_basis_32").alias(f"{root}_nb32"),
            pl.col("level").alias(f"{root}_level"),
        )
        frames.append(part)

    panel = frames[0]
    for part in frames[1:]:
        panel = panel.join(part, on="ts", how="full", coalesce=True)
    return panel.sort("ts")


# -- the basis outside the US --------------------------------------------------

# Contract roots outside the US, with the currency whose overnight rate finances
# their bonds. OVERNIGHT gives that rate's md.index_eod tickers (the first one
# stored on a day wins) and its money-market year.
GLOBAL_ROOTS = {
    "DU": "EUR", "OE": "EUR", "RX": "EUR", "UB": "EUR", "OAT": "EUR", "IK": "EUR", "BTS": "EUR",
    "G ": "GBP", "CV": "CAD", "XQ": "CAD", "CN": "CAD", "JB": "JPY",
}
OVERNIGHT = {
    "EUR": (["ESTRON Index", "EONIA Index"], 360.0),
    "GBP": (["SONIO/N Index"], 365.0),
    "CAD": (["CAONREPO Index"], 365.0),
    "JPY": (["MUTKCALM Index"], 365.0),
}


def load_overnight(crncy: str, start: str) -> pl.DataFrame:
    """The currency's overnight rate in percent: ts, financing."""
    tickers, _ = OVERNIGHT[crncy]
    raw = query_db(
        "SELECT ts, ticker, px_last::float AS rate FROM md.index_eod WHERE ticker = ANY(%s) AND ts >= %s",
        params=[tickers, start],
    )
    wide = pl.from_pandas(raw).with_columns(pl.col("ts").cast(pl.Date)).pivot(index="ts", on="ticker", values="rate")
    return wide.select("ts", pl.coalesce([t for t in tickers if t in wide.columns]).alias("financing")).sort("ts")


def global_basket_basis(roots: list[str] | None = None, start: str = "2015-01-01", min_days: int = 15,
                        deferred: bool = False) -> pl.DataFrame:
    """`basket_basis` for the contracts in GLOBAL_ROOTS: every deliverable, each day.

    Same columns, with the bond's ISIN in `cusip`, plus `settle`, `crncy`, `freq`
    and `first_delivery`. What differs from the Treasury version:

      * bonds settle `lag` business days after the close, and accrued interest and
        carry run from that day, not from the close;
      * coupons are annual in Germany and France, semiannual elsewhere;
      * `delivery` is the contract's last delivery day as stored. Eurex and Osaka
        deliver on one day; the gilt and the Canadian contracts on any day of the
        month, which matters when carry is negative (`first_delivery` is kept);
      * financing is the currency's overnight rate, carried forward over days it is
        not published, on a 360-day year for EUR and 365 elsewhere.

    Accrued interest is act/act within the coupon period everywhere, a hair off the
    /365 conventions of Japan and Canada; the gilt ex-dividend period is ignored.
    Bond closes are Bloomberg's, not struck at each exchange's settlement time.
    """
    roots = list(roots or GLOBAL_ROOTS)
    futures = load_futures(roots, start)
    contracts = pl.from_pandas(query_db(
        """
        SELECT contract, first_delivery_date::date AS first_delivery, last_delivery_date::date AS delivery,
               d->>'isin' AS cusip, (d->>'conversion_factor')::float AS cf
        FROM sec.fut_contracts, jsonb_array_elements(dlv_basket->'deliverables') d
        WHERE generic_ticker = ANY(%s) AND d ? 'isin'
        """,
        params=[roots],
    )).with_columns(pl.col("first_delivery").cast(pl.Date), pl.col("delivery").cast(pl.Date))
    cusips = contracts["cusip"].unique().to_list()
    terms = pl.from_pandas(query_db(
        "SELECT isin AS cusip, coupon, maturity, issue_date, crncy, cpn_freq AS freq, days_to_settle AS lag "
        "FROM sec.govt_bonds WHERE isin = ANY(%s) AND coupon IS NOT NULL", params=[cusips],
    )).with_columns(pl.col("maturity").cast(pl.Date), pl.col("issue_date").cast(pl.Date))
    prices = pl.from_pandas(query_db(
        "SELECT ts, isin AS cusip, px_last::float AS clean FROM md.govt_eod "
        "WHERE isin = ANY(%s) AND ts >= %s AND px_last BETWEEN %s AND %s",
        params=[cusips, start, *PRICE_BOUNDS],
    )).with_columns(pl.col("ts").cast(pl.Date))

    # the front contract until it is inside min_days of delivery, then the deferred one;
    # `deferred` takes the deferred contract (generic rank 2) every day
    dated = futures.join(contracts.select("contract", "first_delivery", "delivery").unique(), on="contract")
    candidates = (dated.with_columns((pl.col("delivery") - pl.col("ts")).dt.total_days().alias("days_left"))
                  .filter(pl.col("days_left") >= min_days))
    chosen = (candidates.filter(pl.col("rank") == 2) if deferred else
              candidates.sort(["ts", "root", "rank"]).group_by(["ts", "root"], maintain_order=True).first())
    quotes = (
        chosen.join(contracts.select("contract", "cusip", "cf"), on="contract")
        .join(prices, on=["ts", "cusip"]).join(terms, on="cusip")
        .filter(pl.col("ts") >= pl.col("issue_date"))
    )

    frames = []
    for (crncy, freq, lag), part in quotes.group_by(["crncy", "freq", "lag"]):
        months, year = 12 // freq, OVERNIGHT[crncy][1]
        frames.append(
            part.sort("ts").join_asof(load_overnight(crncy, start), on="ts")
            .with_columns(pl.col("ts").dt.add_business_days(lag).alias("settle"))
            .with_columns(
                accrued_interest(pl.col("coupon"), pl.col("maturity"), pl.col("settle"), months).alias("ai_now"),
                accrued_interest(pl.col("coupon"), pl.col("maturity"), pl.col("delivery"), months).alias("ai_dlv"),
                coupon_period(pl.col("maturity"), pl.col("settle"), months)[1].alias("next_coupon"),
                (pl.col("delivery") - pl.col("settle")).dt.total_days().alias("n_days"),
                (pl.col("financing") / 100.0 / year).alias("daily"),
            ).with_columns(
                (pl.col("clean") + pl.col("ai_now")).alias("dirty"),
                (pl.col("fut_px") * pl.col("cf")).alias("principal_invoice"),
                # a coupon paid between settlement and delivery, reinvested to delivery; a
                # contract cycle is shorter than any coupon period, so there is at most one
                pl.when(pl.col("next_coupon") <= pl.col("delivery"))
                .then(pl.col("coupon") / freq).otherwise(0.0).alias("coupon_cash"),
                pl.when(pl.col("next_coupon") <= pl.col("delivery"))
                .then((pl.col("delivery") - pl.col("next_coupon")).dt.total_days()).otherwise(0).alias("coupon_days"),
            )
        )
    return pl.concat(frames).with_columns(
        (pl.col("principal_invoice") + pl.col("ai_dlv")).alias("invoice"),
        (
            pl.col("dirty") * (1.0 + pl.col("daily") * pl.col("n_days"))
            - pl.col("coupon_cash") * (1.0 + pl.col("daily") * pl.col("coupon_days"))
            - pl.col("ai_dlv")
        ).alias("forward_clean"),
    ).with_columns(
        (pl.col("clean") - pl.col("principal_invoice")).alias("gross_basis"),
        (pl.col("forward_clean") - pl.col("principal_invoice")).alias("net_basis"),
        (
            (pl.col("invoice") + pl.col("coupon_cash") - pl.col("dirty"))
            / (pl.col("dirty") * pl.col("n_days") - pl.col("coupon_cash") * pl.col("coupon_days"))
            / pl.col("daily") * pl.col("financing")
        ).alias("implied_repo"),
    ).drop("daily", "days_left").sort("ts", "root", "maturity")


# -- futures calendar roll ---------------------------------------------------

def futures_roll(
    roots: list[str] | None = None,
    start: str = "2010-01-01",
    min_days: int = 5,
) -> pl.DataFrame:
    """Daily front-minus-deferred futures roll per contract root.

    Returns one row per (ts, root), using Bloomberg generic rank 1 and rank 2
    futures. `roll` is front_px - deferred_px in futures price points. Positive
    means the front contract is rich to the deferred contract; buying the roll
    is long front / short deferred.

    `min_days` filters out the final days before the front contract delivery
    assumption. The roll is still a generic spread, so use futures_roll_panel()
    for a back-adjusted tradable level that does not book generic-roll gaps.
    """
    roots = list(roots or DELIVERABLE_ROOTS)
    futures = load_futures(roots, start)

    observed_last = {
        row["contract"]: row["last_ts"]
        for row in futures.group_by("contract")
        .agg(pl.col("ts").max().alias("last_ts"))
        .iter_rows(named=True)
    }
    delivery = delivery_dates(roots, observed_last)
    futures = futures.with_columns(
        pl.col("contract").replace_strict(delivery, default=None).alias("delivery")
    ).drop_nulls(["delivery", "fut_px"])

    front = futures.filter(pl.col("rank") == 1).select(
        "ts",
        "root",
        pl.col("contract").alias("front_contract"),
        pl.col("delivery").alias("front_delivery"),
        pl.col("fut_px").alias("front_px"),
    )
    deferred = futures.filter(pl.col("rank") == 2).select(
        "ts",
        "root",
        pl.col("contract").alias("deferred_contract"),
        pl.col("delivery").alias("deferred_delivery"),
        pl.col("fut_px").alias("deferred_px"),
    )

    return (
        front.join(deferred, on=["ts", "root"], how="inner")
        .with_columns(
            (pl.col("front_delivery") - pl.col("ts")).dt.total_days().alias("n_days"),
            (pl.col("deferred_delivery") - pl.col("ts")).dt.total_days().alias("deferred_n_days"),
            (pl.col("front_px") - pl.col("deferred_px")).alias("roll"),
        )
        .filter(pl.col("n_days") >= min_days)
        .sort(["root", "ts"])
    )


def futures_roll_panel(roll: pl.DataFrame) -> pl.DataFrame:
    """Pivot futures_roll() output wide with a stitched tradable level.

    Per root:
      {root}_roll   front-minus-deferred generic roll, in futures price points
      {root}_level  back-adjusted roll level, resetting roll gaps to zero PnL

    Generic futures rolls change contract identity. The level accumulates
    same-pair roll changes only, so a position marked through the generic roll
    date does not book the mechanical jump from one contract pair to the next.
    """
    if roll.is_empty():
        return pl.DataFrame(schema={"ts": pl.Date})

    required = {"ts", "root", "front_contract", "deferred_contract", "roll"}
    missing = required.difference(roll.columns)
    if missing:
        raise ValueError(f"futures roll frame missing columns: {sorted(missing)}")

    stitched = (
        roll.sort(["root", "ts"])
        .with_columns(
            pl.concat_str(
                [pl.col("front_contract"), pl.col("deferred_contract")],
                separator="/",
            ).alias("_pair")
        )
        .with_columns(
            pl.when(pl.col("_pair") == pl.col("_pair").shift(1).over("root"))
            .then(pl.col("roll").diff().over("root"))
            .otherwise(0.0)
            .alias("d_roll")
        )
        .with_columns(
            pl.col("d_roll").fill_null(0.0).cum_sum().over("root").alias("level")
        )
    )

    frames = []
    for root in stitched["root"].unique(maintain_order=True):
        part = stitched.filter(pl.col("root") == root).select(
            "ts",
            pl.col("roll").alias(f"{root}_roll"),
            pl.col("level").alias(f"{root}_level"),
        )
        frames.append(part)

    panel = frames[0]
    for part in frames[1:]:
        panel = panel.join(part, on="ts", how="full", coalesce=True)
    return panel.sort("ts")


# -- deliverable grades, conversion factors and bonds not yet issued ----------

# CME deliverable grades in months. `lo`/`hi` bound the remaining maturity
# counted from the first day of the delivery month (TU's upper bound counts
# from the last day), `original` caps the term at issue, and `monthly` says
# the conversion factor rounds maturity down to the month, not the quarter.
DELIVERY_GRADES = {
    "TU": dict(lo=21, hi=24, original=63, monthly=True),
    "FV": dict(lo=50, hi=63, original=63, monthly=True),
    "TY": dict(lo=78, hi=120, original=120, monthly=False),
    "UXY": dict(lo=113, hi=120, original=120, monthly=False),
    "US": dict(lo=180, hi=300, original=10_000, monthly=False),
    "WN": dict(lo=300, hi=10_000, original=10_000, monthly=False),
}
# TY baskets stop at 8 years remaining from this contract month on (the
# stored baskets run to 10 years before it).
TY_SHORT_FROM = dt.date(2023, 9, 1)
TY_SHORT_HI = 96


def _add_months(date: dt.date, months: int) -> dt.date:
    """`date` moved by `months`; a month-end stays a month-end."""
    total = date.year * 12 + date.month - 1 + months
    year, month = total // 12, total % 12 + 1
    month_len = ((dt.date(year, month, 28) + dt.timedelta(days=4)).replace(day=1) - dt.timedelta(days=1)).day
    is_month_end = (date + dt.timedelta(days=1)).month != date.month
    return dt.date(year, month, month_len if is_month_end else min(date.day, month_len))


def _whole_months(start: dt.date, end: dt.date) -> int:
    return (end.year - start.year) * 12 + end.month - start.month - (1 if end.day < start.day else 0)


def conversion_factor(root: str, coupon: float, maturity: dt.date, contract_month: dt.date) -> float:
    """CME conversion factor: the bond's price per 1 face at a 6% yield on the
    first day of the delivery month, maturity rounded down to the quarter
    (month for TU and FV). Reproduces every stored factor to the 4th decimal."""
    years, months = divmod(_whole_months(contract_month, maturity), 12)
    monthly = DELIVERY_GRADES[root]["monthly"]
    if not monthly:
        months -= months % 3
    c = coupon / 100.0
    v = months if months < 7 else (months - 6 if monthly else 3)
    a = 1.03 ** (-v / 6.0)
    b = c / 2.0 * (6 - v) / 6.0
    par = 1.03 ** -(2 * years if months < 7 else 2 * years + 1)
    return round(a * (c / 2.0 + par + c / 0.06 * (1.0 - par)) - b, 4)


def is_deliverable(root: str, maturity: dt.date, original_months: int, contract_month: dt.date) -> bool:
    """Whether a bond's maturity and original term put it in the contract's basket."""
    grade = DELIVERY_GRADES[root]
    hi = TY_SHORT_HI if root == "TY" and contract_month >= TY_SHORT_FROM else grade["hi"]
    if maturity < _add_months(contract_month, grade["lo"]) or original_months > grade["original"]:
        return False
    if root == "TU":
        return maturity <= _add_months(_add_months(contract_month, 1) - dt.timedelta(days=1), hi)
    if root == "US":
        return maturity < _add_months(contract_month, hi)
    return maturity <= _add_months(contract_month, hi)


def load_new_issues() -> pl.DataFrame:
    """Every first issue of a nominal coupon Treasury, reopenings left out:
    cusip (8-char), term (months), issue_date, maturity, coupon (null until auctioned)."""
    raw = query_db(
        """
        SELECT left(cusip, 8) AS cusip, min(issue_date)::date AS issue_date,
               max(maturity_date)::date AS maturity, max(int_rate)::float AS coupon
        FROM sec.auctioned_securities
        WHERE security_type IN ('Note', 'Bond') AND inflation_index_security = 'No'
          AND floating_rate = 'No'
        GROUP BY 1
        """
    )
    issues = pl.from_pandas(raw).with_columns(
        pl.col("issue_date").cast(pl.Date), pl.col("maturity").cast(pl.Date)
    )
    # 2-, 3-, 5-, 7-, 10-, 20- and 30-year lines; the day of month differs
    # between issue and maturity on some, so round to the year
    return issues.with_columns(
        (((pl.col("maturity") - pl.col("issue_date")).dt.total_days() / 365.25).round() * 12)
        .cast(pl.Int32).alias("term")
    ).sort("issue_date")


def upcoming_deliverables(
    root: str,
    contract_month: dt.date,
    last_delivery: dt.date,
    asof: dt.date,
    issues: pl.DataFrame,
) -> list[dict]:
    """Bonds deliverable into the contract that were not issued by `asof`.

    Two kinds, both from `issues` (load_new_issues): bonds already announced
    with an issue date after `asof`, and bonds not announced yet, placed by
    stepping each line's last two issues forward at their own spacing
    (monthly for 2s, 3s, 5s and 7s, quarterly for 10s, 20s and 30s). A bond
    counts if it is issued before the contract's last delivery day.

    Each is dict(cusip, term, issue_date, maturity, coupon); cusip and coupon
    are None where Treasury has not set them yet.
    """
    out = []
    for (term,), line in issues.group_by("term", maintain_order=True):
        if line.height < 2:
            continue
        for row in line.filter(pl.col("issue_date") > asof).iter_rows(named=True):
            out.append(row)
        last, prior = line.row(-1, named=True), line.row(-2, named=True)
        step = ((last["maturity"].year - prior["maturity"].year) * 12
                + last["maturity"].month - prior["maturity"].month)
        if step not in (1, 3):
            continue
        for k in range(1, 12):
            issue = _add_months(last["issue_date"], k * step)
            if issue >= last_delivery:
                break
            out.append(dict(cusip=None, term=term, issue_date=issue,
                            maturity=_add_months(last["maturity"], k * step), coupon=None))
    return sorted(
        (b for b in out if asof < b["issue_date"] < last_delivery
         and is_deliverable(root, b["maturity"], b["term"], contract_month)),
        key=lambda b: b["maturity"],
    )
