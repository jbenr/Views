"""On-the-run Treasury yields implied by futures prices, through the basis.

Each contract reads one tenor: TU 2y, FV 5y, TY 7y, UXY 10y, US 20y, WN 30y.

    basis = on-the-run clean price - futures price x the on-the-run's conversion factor

both at the 3pm settle. The conversion factor is the CME formula, so it exists
whether or not the bond is in that contract's basket (the newest 2y often is
not). The on-the-run issue and its 3pm yield come from md.index_eod_3pm. Given a
futures price, the on-the-run price is futures x CF + the last close's basis,
and its yield is the answer.

    hist = root_history("UXY", "2025-01-01")    # both listed contracts, each day
    row = last_close(hist).row(0, named=True)
    otr_yield(108.08, row)                      # on-the-run 10y yield at that price
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import polars as pl

from utils.basis import _month_from_ticker, conversion_factor, load_bond_terms, load_futures, volume_front
from utils.bonds import clean_price, yield_to_maturity
from utils.helpers import query_db

TENORS = {"2y": "TU", "5y": "FV", "7y": "TY", "10y": "UXY", "20y": "US", "30y": "WN"}
GENERICS = {
    "TU": "USGG2YR Index", "FV": "USGG5YR Index", "TY": "USGG7YR Index",
    "UXY": "USGG10YR Index", "US": "USGG20YR Index", "WN": "USGG30YR Index",
}
# A day's futures settle and 3pm bond close are both in by then.
CLOSE_IN = dt.time(17, 0)


def load_otr_3pm(generic: str, start: str) -> pl.DataFrame:
    """The on-the-run issue and its 3pm yield: ts, cusip (8-char), y_otr."""
    raw = query_db(
        "SELECT ts, left(cusip, 8) AS cusip, px_last::float AS y_otr FROM md.index_eod_3pm "
        "WHERE ticker = %s AND ts >= %s ORDER BY ts",
        params=[generic, start],
    )
    return pl.from_pandas(raw).with_columns(pl.col("ts").cast(pl.Date))


def basis_history(root: str, futures: pl.DataFrame, otr: pl.DataFrame) -> pl.DataFrame:
    """Daily basis of the on-the-run against each listed contract, with the previous
    close's basis alongside: the one a live futures price is read through."""
    rows = futures.join(otr, on="ts").join(load_bond_terms(otr["cusip"].unique().to_list()), on="cusip")
    otr_px, cf = [], []
    for r in rows.iter_rows(named=True):
        otr_px.append(float(clean_price(r["coupon"], r["maturity"], r["ts"], r["y_otr"])))
        cf.append(conversion_factor(root, r["coupon"], r["maturity"], _month_from_ticker(r["contract"], root, r["ts"])))
    return (
        rows.with_columns(pl.Series("otr_px", otr_px, dtype=pl.Float64), pl.Series("cf", cf, dtype=pl.Float64))
        .with_columns((pl.col("otr_px") - pl.col("fut_px") * pl.col("cf")).alias("basis"))
        .sort("ts")
        .with_columns(pl.col("basis").shift(1).over("contract", "cusip").alias("basis_prev"))
    )


def root_history(root: str, start: str) -> pl.DataFrame:
    """`basis_history` for both listed contracts of a root, `front` marking the one
    that traded more the day before."""
    futures = load_futures([root], start)
    front = volume_front(futures).select("ts", "contract", pl.lit(True).alias("front"))
    return (
        basis_history(root, futures, load_otr_3pm(GENERICS[root], start))
        .join(front, on=["ts", "contract"], how="left")
        .with_columns(pl.col("front").fill_null(False))
    )


def otr_yield(fut_px: float, row: dict, basis: str = "basis") -> float:
    """On-the-run yield implied by a futures price, through one day's basis."""
    return yield_to_maturity(row["coupon"], row["maturity"], row["ts"], fut_px * row["cf"] + row[basis])


def errors(hist: pl.DataFrame) -> pl.DataFrame:
    """Each day's settle of the front contract read through the previous close's
    basis, against the actual 3pm yield: ts, err_bp."""
    check = hist.filter(pl.col("front")).drop_nulls("basis_prev")
    implied = [otr_yield(r["fut_px"], r, "basis_prev") for r in check.iter_rows(named=True)]
    return check.with_columns(pl.Series("y_fut", implied, dtype=pl.Float64)).select(
        "ts", ((pl.col("y_fut") - pl.col("y_otr")) * 100).alias("err_bp"))


def last_close(hist: pl.DataFrame, now: dt.datetime | None = None) -> pl.DataFrame:
    """Every listed contract's row on the last completed close: before today, or
    today once CLOSE_IN has passed in New York."""
    now = now or dt.datetime.now(ZoneInfo("America/New_York"))
    done = hist.filter((pl.col("ts") < now.date()) | ((pl.col("ts") == now.date()) & (now.time() >= CLOSE_IN)))
    return done.filter(pl.col("ts") == done["ts"].max())


def combo_error_sd(errs: pl.DataFrame, weights: dict[str, float]) -> float | None:
    """sd of a weighted sum of tenors' daily errors (bp), on the days they all have one.
    `errs` is wide: ts plus a column per tenor."""
    both = errs.select(sum(pl.col(t) * w for t, w in weights.items()).alias("e")).drop_nulls()
    return both["e"].std() if both.height > 1 else None
