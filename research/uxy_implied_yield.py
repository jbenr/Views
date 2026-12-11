"""UXY-implied yield, and the USGG10YR level it implies.

The futures-implied yield is the CTD's yield at the invoice price F x CF,
settling on the delivery date. It sits away from the generic 10y (what the
signals are built on) by three gaps, each measured at the 3pm futures settle:

    y_impl - USGG10YR = option + carry + curve + stamp
      option  y_impl - CTD forward yield      the delivery option (net basis)
      carry   CTD forward - CTD spot yield    financing vs coupon to delivery
      curve   CTD spot - OTR 10y (3pm)        CTD is an older, shorter 10y
      stamp   OTR 10y (3pm) - USGG10YR        close time and pricing source

So implied generic = y_impl - gap. Live, the gap is only known as of the last
close, which makes the daily change in the gap the error in reading the
generic off a UXY price. Going the other way, a target USGG10YR level becomes
a UXY price through the last close's structural gap (option + carry + curve)
and the CTD's yield-to-price at delivery; carry decays and the CTD changes at
each roll, so that translation is redone every day. The stamp is left out:
it averages zero and is the market moving between the two closes.

The contract is whichever traded more on the previous weekday.
"""

import datetime as dt
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.basis import load_bond_terms, load_deliverable_prices, net_basis
from utils.bonds import clean_price, dv01, yield_to_maturity
from utils.helpers import query_db

START = "2016-01-01"
ROOT = "UXY"
GENERIC = "USGG10YR Index"
GAPS = ["option_bp", "carry_bp", "curve_bp", "stamp_bp"]


def load_generic(start: str) -> pl.DataFrame:
    """USGG10YR close: ts, usgg."""
    raw = query_db(
        "SELECT ts::date AS ts, px_last::float AS usgg FROM md.index_eod "
        "WHERE ticker = %s AND ts >= %s ORDER BY ts",
        params=[GENERIC, start],
    )
    return pl.from_pandas(raw).with_columns(pl.col("ts").cast(pl.Date))


def load_otr_10y(start: str) -> pl.DataFrame:
    """On-the-run 10y yield at the 3pm close: ts, otr_cusip, y_otr."""
    raw = query_db(
        "SELECT ts::date AS ts, left(cusip, 8) AS cusip FROM md.headline "
        "WHERE asset_class = 'nominal' AND status = 'c' AND tenor = '10-Year' AND ts >= %s",
        params=[start],
    )
    otr = pl.from_pandas(raw).with_columns(pl.col("ts").cast(pl.Date))
    cusips = otr["cusip"].unique().to_list()
    rows = (
        otr.join(load_deliverable_prices(cusips, start, "3pm"), on=["ts", "cusip"])
        .join(load_bond_terms(cusips), on="cusip")
    )
    y = [yield_to_maturity(r["coupon"], r["maturity"], r["ts"], r["clean"]) for r in rows.iter_rows(named=True)]
    return rows.select("ts", pl.col("cusip").alias("otr_cusip"), pl.Series("y_otr", y))


def ctd_yields(nb: pl.DataFrame) -> pl.DataFrame:
    """CTD yields from a `net_basis` frame: implied (F x CF), forward and spot."""
    implied, forward, spot = [], [], []
    for r in nb.iter_rows(named=True):
        invoice = r["fut_px"] * r["cf"]
        implied.append(yield_to_maturity(r["coupon"], r["maturity"], r["delivery"], invoice))
        forward.append(yield_to_maturity(r["coupon"], r["maturity"], r["delivery"], invoice + r["net_basis_32"] / 32.0))
        spot.append(yield_to_maturity(r["coupon"], r["maturity"], r["ts"], r["clean"]))
    return nb.with_columns(
        pl.Series("y_impl", implied), pl.Series("y_fwd", forward), pl.Series("y_ctd", spot)
    )


def decompose(ctd: pl.DataFrame, otr: pl.DataFrame, generic: pl.DataFrame) -> pl.DataFrame:
    """The gap from y_impl to USGG10YR in bp, split into its pieces, plus the implied generic."""
    return (
        ctd.join(otr, on="ts").join(generic, on="ts")
        .with_columns(
            ((pl.col("y_impl") - pl.col("y_fwd")) * 100).alias("option_bp"),
            ((pl.col("y_fwd") - pl.col("y_ctd")) * 100).alias("carry_bp"),
            ((pl.col("y_ctd") - pl.col("y_otr")) * 100).alias("curve_bp"),
            ((pl.col("y_otr") - pl.col("usgg")) * 100).alias("stamp_bp"),
            ((pl.col("y_impl") - pl.col("usgg")) * 100).alias("gap_bp"),
            ((pl.col("y_impl") - pl.col("y_otr")) * 100).alias("struct_bp"),
        )
        .with_columns(
            # Live reading: today's UXY price, yesterday's gap.
            (pl.col("y_impl") - pl.col("gap_bp").shift(1) / 100).alias("implied_usgg"),
        )
        .with_columns(((pl.col("implied_usgg") - pl.col("usgg")) * 100).alias("implied_err_bp"))
        .select(
            "ts", "contract", "ctd", "maturity", "otr_cusip", "n_days", "fut_px", "cf",
            "y_impl", "y_fwd", "y_ctd", "y_otr", "usgg", *GAPS, "gap_bp", "struct_bp", "implied_usgg", "implied_err_bp",
            "coupon", "delivery",
        )
    )


def fut_price_at(row: dict, usgg: float) -> float:
    """UXY price consistent with a USGG10YR level, given one day's `decompose` row."""
    y = usgg + row["struct_bp"] / 100
    return float(clean_price(row["coupon"], row["maturity"], row["delivery"], y)) / row["cf"]


def fut_dv01(row: dict) -> float:
    """UXY price points per bp of the generic: CTD forward DV01 over its conversion factor."""
    return dv01(row["coupon"], row["maturity"], row["delivery"], row["y_impl"]) / row["cf"]


def ladder(row: dict, steps_bp: list[int]) -> pl.DataFrame:
    """UXY price, in decimals and 32nds, for USGG10YR moves around the row's close."""
    levels = [row["usgg"] + b / 100 for b in steps_bp]
    px = [fut_price_at(row, y) for y in levels]
    return pl.DataFrame({"move_bp": steps_bp, "usgg": levels, "uxy_px": px,
                         "uxy_32": [f"{int(p)}-{(p % 1) * 32:05.2f}" for p in px]})


def gap_summary(dec: pl.DataFrame, since: dt.date) -> pl.DataFrame:
    """Per piece: level now, mean and sd since `since`, and sd of 1-day and 20-day changes."""
    d = dec.filter(pl.col("ts") >= since)
    rows = []
    for c in [*GAPS, "struct_bp", "gap_bp"]:
        s = d[c]
        rows.append({
            "piece": c, "now": s[-1], "mean": s.mean(), "sd": s.std(),
            "sd_1d_chg": s.diff().std(), "sd_20d_chg": (s - s.shift(20)).std(),
        })
    return pl.DataFrame(rows)


def main() -> dict:
    # CTD per day for the UXY contract with more volume the day before
    nb = net_basis([ROOT], start=START, volume_roll=True)

    # implied, forward and spot CTD yields
    ctd = ctd_yields(nb)

    # the two generic-side yields: OTR 10y at 3pm, USGG10YR
    otr = load_otr_10y(START)
    generic = load_generic(START)

    # gap decomposition and the implied generic
    dec = decompose(ctd, otr, generic)

    # how big and how stable each piece is, full history and last year
    summary_all = gap_summary(dec, dec["ts"].min())
    summary_1y = gap_summary(dec, dec["ts"].max() - dt.timedelta(days=365))

    # today's translation: USGG10YR level -> UXY price, and price per bp
    last = dec.row(-1, named=True)
    today = ladder(last, [-10, -5, 0, 5, 10])
    dv01_today = fut_dv01(last)

    return {"nb": nb, "ctd": ctd, "otr": otr, "generic": generic, "dec": dec,
            "summary_all": summary_all, "summary_1y": summary_1y,
            "last": last, "today": today, "dv01_today": dv01_today}


if __name__ == "__main__":
    state = main()
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(250)
    print(state["dec"].tail(8))
    print("full history\n", state["summary_all"])
    print("last year\n", state["summary_1y"])
    last = state["last"]
    print(f"{last['ts']} {last['contract']} at {last['fut_px']}, structural gap {last['struct_bp']:.2f}bp, "
          f"{state['dv01_today']:.4f} pts ({state['dv01_today'] * 32:.2f}/32) per bp")
    print(state["today"])
