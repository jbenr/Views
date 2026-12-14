"""Curve PCA by regime: how level, slope and curvature hit each part of the curve when the world changes.

PCA is fitted on yield changes (bp): once on all days, once per state of a
chosen regime. A tenor's sensitivity is its loading times the size of the
factor move, so it reads as bp of yield per factor shock; a curve or fly's
sensitivity is the same sum over its legs. Each change belongs to the state
known at the close it starts from, so a day's own move never decides which
regime it is counted in. Whether a state really differs is judged against all
other days by resampling whole episodes, because regimes are long and few.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from research.curve_pca import load_curve
from research.panel import CATALOG
from research.regimes import (HISTORY_START, REGIMES, STATES, RegimeParams, _bucket, confirm_states, current_state,
                              episodes, load_inputs)
from stats import bootstrap_pca, fit_pca

FACTORS = {"PC1": "level", "PC2": "slope", "PC3": "curvature"}
STRUCTURES = ["2s5s", "2s10s", "2s30s", "5s10s", "5s30s", "10s20s", "10s30s",
              "2s5s10s", "2s10s30s", "5s10s30s", "10s20s30s"]
MIN_DAYS = 60       # a state with fewer changes than this is not fitted
MIN_EPISODES = 3    # fewer separate episodes than this cannot say whether a state really differs
MATERIAL = 0.1      # a gap under a tenth of the factor's average move per tenor is too small to flag
MAX_GAP_DAYS = 7    # a longer hole in the curve (the 3y has none for most of 2008) is not a one-step change
ALL = "all days"

# Regimes read off the curve itself, beside the macro ones of research.regimes: value in bp and the two cut-offs.
CURVE_REGIMES = {
    "trend20": dict(title="10y direction · 20d change", days=20, cuts=(-15.0, 15.0),
                    states=["rallying", "range", "selling off"]),
    "trend60": dict(title="10y direction · 60d change", days=60, cuts=(-25.0, 25.0),
                    states=["rallying", "range", "selling off"]),
    "slope": dict(title="2s10s slope", cuts=(0.0, 100.0), states=["inverted", "flat", "steep"]),
    "level": dict(title="10y level", cuts=(200.0, 400.0), states=["low yields", "middle", "high yields"]),
}
DRIVERS = {**{name: spec["title"] for name, spec in REGIMES.items()},
           **{name: spec["title"] for name, spec in CURVE_REGIMES.items()}}
UNITS = {name: REGIMES[name]["units"] if name in REGIMES else "bp" for name in DRIVERS}
# Where the custom cut-offs start for each regime, in its own units.
CUSTOM_CUTS = {"policy": (-25.0, 25.0), "vol": (75.0, 110.0), "implied": (85.0, 105.0), "oil": (0.0, 0.3),
               "inflation": (225.0, 275.0), **{name: spec["cuts"] for name, spec in CURVE_REGIMES.items()}}
QUANTILE_CUTS = {"thirds": 1 / 3, "quarters": 1 / 4}


# ---- data -------------------------------------------------------------------


def curve_changes(curve: pl.DataFrame, days: int) -> pl.DataFrame:
    """Each tenor's change over ``days`` bars, dated by its end (``ts``) and its start (``from``).

    Days on which the whole curve repeats the previous close (holidays) are
    dropped first, and no change spans a hole in the history.
    """
    tenors = [c for c in curve.columns if c != "ts"]
    moved = curve.select(pl.any_horizontal(pl.col(tenors).diff() != 0).fill_null(True)).to_series()
    hole = (pl.col("ts").diff().dt.total_days() > MAX_GAP_DAYS).fill_null(False).cum_sum()
    return (curve.filter(moved).with_columns(hole.alias("stretch"))
            .select("ts", pl.col("ts").shift(days).alias("from"), *[pl.col(t).diff(days) for t in tenors],
                    (pl.col("stretch") == pl.col("stretch").shift(days)).alias("unbroken"))
            .filter("unbroken").drop("unbroken"))


def regime_series(driver: str, params: RegimeParams) -> pl.DataFrame:
    """A regime's daily value and its state by its own definition, on its full history."""
    if driver in REGIMES:
        return REGIMES[driver]["build"](load_inputs(HISTORY_START), params).select("ts", "value", "state")
    spec, curve = CURVE_REGIMES[driver], load_curve(["2y", "10y"], HISTORY_START)
    value = {"slope": pl.col("10y") - pl.col("2y"), "level": pl.col("10y")}.get(driver)
    if value is None:
        value = pl.col("10y").diff(spec["days"])
    return cut_states(curve.select("ts", value.alias("value")), *spec["cuts"], spec["states"], params.confirm)


def cut_states(series: pl.DataFrame, low: float, high: float, names: list[str], confirm: int) -> pl.DataFrame:
    """``series`` with a confirmed state: names[0] below ``low``, names[2] at or above ``high``, names[1] between."""
    raw = _bucket(series["value"].cast(pl.Float64).fill_null(np.nan).to_numpy(), low, high, names)
    return series.with_columns(pl.Series("state", confirm_states(raw, confirm), dtype=pl.Utf8))


def cut_names(low: float, high: float, units: str) -> list[str]:
    """State names for cut-offs picked by the user or the sample: the ranges themselves."""
    lo, hi = (f"{v:.2f}" if units == "correlation" else f"{v:.0f}" for v in (low, high))
    return [f"< {lo}", f"{lo} to {hi}", f"≥ {hi}"]


def label_changes(changes: pl.DataFrame, series: pl.DataFrame) -> pl.DataFrame:
    """``changes`` with the state known at each one's starting close, and the episode it falls in.

    A day the regime did not print keeps the last state for up to a week;
    changes before the regime's history begins are dropped.
    """
    states = series.select(pl.col("ts").alias("from"), "state").drop_nulls().sort("from")
    return (changes.sort("from").join_asof(states, on="from", strategy="backward", tolerance="7d")
            .drop_nulls("state").with_columns(pl.col("state").rle_id().alias("episode")))


# ---- the fits ---------------------------------------------------------------


def oriented_loadings(fit: dict) -> np.ndarray:
    """All-days loadings (tenor x factor), signed so + is yields up, steeper, and belly up against the wings."""
    v = fit["loadings"].drop("column").to_numpy()
    facing = [v[:, 0].sum(), v[-1, 1] - v[0, 1], 2 * v[len(v) // 2, 2] - v[0, 2] - v[-1, 2]]
    return v * np.where(np.array(facing) < 0, -1.0, 1.0)


def state_fit(changes: pl.DataFrame, tenors: list[str], reference: np.ndarray | None = None) -> dict:
    """Three-factor PCA of some days' changes, signed like ``reference`` (the all-days loadings).

    ``overlap`` is each factor's cosine with the reference: 1 is the same
    shape, well below 1 a different factor under the same name.
    """
    fit = fit_pca(changes.select(tenors), n_components=len(FACTORS))
    loadings = oriented_loadings(fit)
    reference = loadings if reference is None else reference
    cosine = (loadings * reference).sum(axis=0)
    return dict(loadings=loadings * np.where(cosine < 0, -1.0, 1.0), overlap=np.abs(cosine),
                sd=np.sqrt(fit["eigenvalues"]), explained=fit["explained_variance"])


def structure_weights(tenors: list[str]) -> tuple[list[str], np.ndarray]:
    """The points a sensitivity is shown for -- tenors, then curves and flies they can build -- and their weights."""
    built = [s for s in STRUCTURES if set(CATALOG[s].legs) <= set(tenors)]
    legs = [{t: 1.0} for t in tenors] + [CATALOG[s].legs for s in built]
    return tenors + built, np.array([[leg.get(t, 0.0) for t in tenors] for leg in legs])


def differs(mine: pl.DataFrame, rest: pl.DataFrame, tenors: list[str], weights: np.ndarray, base: dict,
            own_size: bool) -> np.ndarray:
    """Whether a state's sensitivities clearly differ from every other day's (point x factor, True / False).

    Clearly: by more than two standard errors, both sides refitted on
    resampled episodes, and by a material amount. Never when either side has
    fewer than MIN_EPISODES. ``base`` is the all-days fit, whose factor
    moves are the shock unless each side takes its ``own_size``.
    """
    if min(mine["episode"].n_unique(), rest["episode"].n_unique()) < MIN_EPISODES:
        return np.full((len(weights), len(FACTORS)), False)
    centre, spread = [], []
    for days in (mine, rest):
        fit = state_fit(days, tenors, base["loadings"])
        boot = bootstrap_pca(days.select(tenors), days["episode"].to_numpy(), base["loadings"])
        low, high = np.percentile(weights @ (boot["loadings"] * (boot["sd"][:, None, :] if own_size else base["sd"])),
                                  [16, 84], axis=0)
        centre.append(weights @ (fit["loadings"] * (fit["sd"] if own_size else base["sd"])))
        spread.append((high - low) / 2)  # a standard error that one freak draw cannot blow up
    gap = np.abs(centre[0] - centre[1])
    return (gap > 2 * np.hypot(*spread)) & (gap > MATERIAL * average_move(base["sd"], tenors))


def average_move(sd: np.ndarray, tenors: list[str]) -> np.ndarray:
    """A factor's one-standard-deviation move in bp per tenor (root mean square), so it does not grow with tenors."""
    return sd / np.sqrt(len(tenors))


# ---- the study --------------------------------------------------------------


def regime_pca(driver: str, tenors: list[str], start: str, days: int = 1, cut: str = "own",
               custom: tuple[float, float] | None = None, own_size: bool = False,
               params: RegimeParams | None = None) -> dict:
    """Everything the PCA tab's regime section shows.

    ``cut``: "own" (the regime's definition), "thirds" / "quarters" of the
    sample's values, or "custom" cut-offs. ``own_size`` scales each state's
    factors to its own one standard deviation; otherwise every state takes
    the all-days move, so only the shape differs.
    """
    params = params or RegimeParams()
    curve = load_curve(tenors, start)
    tenors = list(curve.columns[1:])
    series = regime_series(driver, params)
    states = list(STATES[driver]) if driver in REGIMES else list(CURVE_REGIMES[driver]["states"])
    cuts = CURVE_REGIMES[driver]["cuts"] if driver in CURVE_REGIMES else None
    if cut != "own":
        seen = series.filter(pl.col("ts").is_between(curve["ts"][0], curve["ts"][-1]))["value"].drop_nulls()
        q = QUANTILE_CUTS.get(cut)
        cuts = tuple(custom) if q is None else (float(seen.quantile(q)), float(seen.quantile(1 - q)))
        states = cut_names(*cuts, UNITS[driver])
        series = cut_states(series, *cuts, states, params.confirm)

    labelled = label_changes(curve_changes(curve, days), series)
    if len(labelled) < MIN_DAYS:
        raise ValueError(f"only {len(labelled)} changes have both a curve and a {DRIVERS[driver]} state")
    base = state_fit(labelled, tenors)
    points, weights = structure_weights(tenors)

    fits, clear = {ALL: base}, {}
    for state in states:
        mine = labelled.filter(pl.col("state") == state)
        if len(mine) >= MIN_DAYS:
            fits[state] = state_fit(mine, tenors, base["loadings"])
            clear[state] = differs(mine, labelled.filter(pl.col("state") != state), tenors, weights, base, own_size)
    moves = {name: weights @ (fit["loadings"] * (fit["sd"] if own_size else base["sd"])) for name, fit in fits.items()}
    sensitivity = {pc: pl.DataFrame({"point": points, **{name: m[:, i] for name, m in moves.items()},
                                     **{f"clear_{name}": c[:, i] for name, c in clear.items()}})
                   for i, pc in enumerate(FACTORS)}

    runs = {row["state"]: row["episodes"] for row in episodes(labelled, states).to_dicts()}
    summary = pl.DataFrame([{
        "state": name, "days": len(labelled) if name == ALL else int((labelled["state"] == name).sum()),
        "episodes": sum(runs.values()) if name == ALL else runs[name],
        **{f"{pc}_share": float(fits[name]["explained"][i]) if name in fits else None for i, pc in enumerate(FACTORS)},
        **{f"{pc}_move": float(average_move(fits[name]["sd"], tenors)[i]) if name in fits else None
           for i, pc in enumerate(FACTORS)},
    } for name in [ALL, *states]], infer_schema_length=None)
    return dict(driver=driver, states=states, cuts=cuts, tenors=tenors, days=days, own_size=own_size,
                series=series.filter(pl.col("ts") >= labelled["from"][0]), current=current_state(series),
                labelled=labelled, sensitivity=sensitivity, summary=summary,
                overlap={name: fit["overlap"] for name, fit in fits.items()})


def main() -> dict:
    # does the curve load differently on its factors when the Fed is moving and when it is on hold?
    policy = regime_pca("policy", ["2y", "5y", "10y", "30y"], HISTORY_START)

    # the same question for the direction of the 10y
    trend = regime_pca("trend60", ["2y", "5y", "10y", "30y"], HISTORY_START)

    with pl.Config(tbl_rows=40, tbl_cols=12, float_precision=2, tbl_width_chars=160):
        for result in (policy, trend):
            print(DRIVERS[result["driver"]], result["current"])
            print(result["summary"])
            print(result["sensitivity"]["PC1"])
    return {"policy": policy, "trend": trend}


if __name__ == "__main__":
    main()
