"""How well each futures contract reads its on-the-run yield through the basis.

For every contract (TU 2y, FV 5y, TY 7y, UXY 10y, US 20y, WN 30y) each day's
settle is read through the previous close's basis and compared with the actual
3pm on-the-run yield; the error's spread is how far to trust a futures-implied
yield. The basis itself lives in utils.futures_implied.
"""

import datetime as dt
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.futures_implied import GENERICS, errors, last_close, root_history

START = "2016-01-01"


def root_summary(root: str, hist: pl.DataFrame, err: pl.DataFrame) -> dict:
    """One row: coverage, the error from yesterday's basis, and the last close."""
    year = err.filter(pl.col("ts") >= err["ts"].max() - dt.timedelta(days=365))["err_bp"]
    last = last_close(hist.filter(pl.col("front"))).row(0, named=True)
    return {
        "root": root, "generic": GENERICS[root], "days": hist["ts"].n_unique(), "since": hist["ts"].min(),
        "err_sd_all": err["err_bp"].std(), "err_sd_1y": year.std(), "err_p95_1y": year.abs().quantile(0.95),
        "ts": last["ts"], "contract": last["contract"], "fut_px": last["fut_px"],
        "basis_32": last["basis"] * 32, "y_otr": last["y_otr"],
    }


def main() -> dict:
    hists, errs, rows = {}, {}, []
    for root in GENERICS:
        # basis of the on-the-run against both contracts, each day at 3pm
        hist = root_history(root, START)

        # the front contract's settle through yesterday's basis vs the actual 3pm yield
        err = errors(hist)

        hists[root], errs[root] = hist, err
        rows.append(root_summary(root, hist, err))

    # one row per tenor
    summary = pl.DataFrame(rows)
    return {"hists": hists, "errs": errs, "summary": summary}


if __name__ == "__main__":
    state = main()
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(250)
    print(state["summary"])
