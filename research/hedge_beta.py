"""Hedge-beta contest: which hedge ratio best neutralises x over the time a trade is held.

For each pair (a spread target and the input it is hedged with) and each hedge
lookback, five hedge ratios are built with no lookahead: rolling OLS on daily
changes, the two daily-refit Kalman betas (also on daily changes), rolling OLS
on overlapping 20-day changes, and rolling OLS on levels. Each is frozen at a
close and held for 1, 20 and 60 days, as a trade holds it: the score is the RMS
of (y move - beta * x move) over the hold, against no hedge at all and against
changes OLS. Every day is a start date, so holds overlap; the confidence bands
resample whole blocks of dates. Lower hedged RMS wins.
"""

import numpy as np
import polars as pl

from stats import kalman_beta, roll_lr, roll_lr_diff
from utils.market_data import load_wide

TICKERS = {"2y": "USGG2YR Index", "5y": "USGG5YR Index", "10y": "USGG10YR Index", "20y": "USGG20YR Index",
           "30y": "USGG30YR Index"}
START = "2000-01-01"
LOOKBACKS = [63, 126, 252]
HORIZONS = [1, 20, 60]  # days the frozen hedge is held
CHANGE_DAYS = 20  # the change length of the ols_20d beta
BLOCK = 120  # bootstrap block, twice the longest hold
DRAWS = 2000
# pair name -> (target weights on the yield columns, hedge weights); the 20y only starts in May 2020
FLY = {"10y": -1, "20y": 2, "30y": -1}
PAIRS = {
    "2s10s vs 2y": ({"10y": 1, "2y": -1}, {"2y": 1}),
    "5s30s vs 5y": ({"30y": 1, "5y": -1}, {"5y": 1}),
    "10s30s vs 10y": ({"30y": 1, "10y": -1}, {"10y": 1}),
    "2s10s30s vs 10y": ({"2y": -1, "10y": 2, "30y": -1}, {"10y": 1}),
    "10s20s30s vs 10y": (FLY, {"10y": 1}),
    "10s20s30s vs 30y": (FLY, {"30y": 1}),
    "10s20s30s vs 10s30s": (FLY, {"30y": 1, "10y": -1}),
}


def load_yields() -> pl.DataFrame:
    return load_wide(TICKERS, start=START, bps_cols="all")


def pair_series(data: pl.DataFrame, target: dict, hedge: dict) -> tuple[pl.Series, np.ndarray, np.ndarray]:
    """(dates, x, y) on the days every leg of the pair has a yield."""
    legs = data.select("ts", *dict.fromkeys([*target, *hedge])).drop_nulls()
    y, x = (sum(w * legs[c].to_numpy().astype(float) for c, w in side.items()) for side in (target, hedge))
    return legs["ts"], x, y


def hedge_betas(x: np.ndarray, y: np.ndarray, lookback: int) -> dict[str, np.ndarray]:
    """Each method's beta known at each close, from the last ``lookback`` days only."""
    xs, ys, k = pl.Series(x), pl.Series(y), CHANGE_DAYS
    fits = {
        "ols": roll_lr_diff(xs, ys, lookback=lookback)["beta"],
        "kalman": kalman_beta(x, y, lookback)["beta"],
        "kalman_rw": kalman_beta(x, y, lookback, phi=1.0)["beta"],
        "ols_20d": roll_lr(pl.Series(x[k:] - x[:-k]), pl.Series(y[k:] - y[:-k]), lookback=lookback - k)["beta"],
        "levels": roll_lr(xs, ys, lookback=lookback)["beta"],
    }
    betas = {m: b.to_numpy().astype(float) for m, b in fits.items()}
    return {"none": np.zeros(len(x)), **{m: np.r_[np.full(len(x) - len(b), np.nan), b] for m, b in betas.items()}}


def hedged_moves(x: np.ndarray, y: np.ndarray, beta: np.ndarray, horizon: int) -> np.ndarray:
    """The hedged P&L of every hold: beta frozen at close t, held to close t + horizon."""
    return (y[horizon:] - y[:-horizon]) - beta[:-horizon] * (x[horizon:] - x[:-horizon])


def rms_ratio_band(moves: np.ndarray, base: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """90% block-bootstrap band of RMS(moves) / RMS(base) - 1, the same dates drawn for both."""
    starts = np.arange(0, len(moves), BLOCK)
    a, b = np.add.reduceat(moves ** 2, starts), np.add.reduceat(base ** 2, starts)
    pick = rng.integers(0, len(starts), (DRAWS, len(starts)))
    lo, hi = np.percentile(np.sqrt(a[pick].sum(1) / b[pick].sum(1)) - 1, [5, 95])
    return float(lo), float(hi)


def contest(data: pl.DataFrame) -> pl.DataFrame:
    """One row per pair x lookback x method x horizon. Every lookback and method of a
    pair is scored on the same start dates, those where all of them have a beta."""
    rows, rng = [], np.random.default_rng(0)
    for pair, (target, hedge) in PAIRS.items():
        ts, x, y = pair_series(data, target, hedge)
        betas = {lb: hedge_betas(x, y, lb) for lb in LOOKBACKS}
        common = np.all([np.isfinite(b) for fits in betas.values() for b in fits.values()], axis=0)
        for lb, h in [(lb, h) for lb in LOOKBACKS for h in HORIZONS]:
            keep = common[:-h]
            dx = (x[h:] - x[:-h])[keep]
            moves = {m: hedged_moves(x, y, b, h)[keep] for m, b in betas[lb].items()}
            rms = {m: float(np.sqrt(np.mean(v ** 2))) for m, v in moves.items()}
            half = len(dx) // 2
            for m, v in moves.items():
                lo, hi = rms_ratio_band(v, moves["ols"], rng)
                halves = [float(np.sqrt(np.mean(v[s] ** 2) / np.mean(moves["ols"][s] ** 2)) - 1)
                          for s in (slice(None, half), slice(half, None))]
                b = betas[lb][m][common]
                rows.append({"pair": pair, "start": ts.filter(pl.Series(common))[0], "days": len(dx), "lookback": lb,
                             "horizon": h, "method": m, "rms": rms[m], "vs_none": rms[m] / rms["none"] - 1,
                             "vs_ols": rms[m] / rms["ols"] - 1, "lo": lo, "hi": hi, "half1": halves[0],
                             "half2": halves[1], "left_beta": float(np.cov(v, dx)[0, 1] / np.var(dx, ddof=1)),
                             "beta_mean": float(b.mean()), "beta_std": float(b.std())})
    return pl.DataFrame(rows)


def main() -> dict:
    # generic yields in bps, each pair trimmed to its own history
    data = load_yields()

    # every pair x lookback x method x hold, on the hedge a trade would have frozen
    results = contest(data)

    # the best method and lookback for each pair and hold
    best = (results.sort("rms").group_by("pair", "horizon", maintain_order=True).first()
            .sort("horizon", "pair").select("horizon", "pair", "method", "lookback", "rms", "vs_none"))

    # the hold-horizon table: hedged RMS vs changes OLS, a column per method
    versus = (results.with_columns(pl.col("vs_ols") * 100)
              .pivot("method", index=["pair", "lookback", "horizon"], values="vs_ols").drop("ols"))

    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_width_chars=220, tbl_hide_dataframe_shape=True):
        print("best hedge per pair and hold", best)
        print("hedged RMS vs changes OLS at the same lookback, % (negative = better hedge)", versus)
        print("60-day holds in full", results.filter(pl.col("horizon") == 60).drop("horizon"))
    return {"data": data, "results": results, "best": best, "versus": versus}


if __name__ == "__main__":
    main()
