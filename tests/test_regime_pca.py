"""PCA by regime: clean changes, states known beforehand, different loadings found and noise not flagged."""

import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

import research.regime_pca as rp
from stats import bootstrap_pca, fit_pca

TENORS = ["2y", "5y", "10y", "30y"]
QUIET_FRONT, LOUD_FRONT = np.array([0.5, 1.0, 1.1, 1.0]), np.array([1.4, 1.1, 1.0, 0.7])
SETTINGS = (5, 25.0, 20, 756, "25-75", 126, "0.3-0", "225-275")  # the Regimes tab's defaults


def _dates(n, start=dt.date(2015, 1, 1)):
    return [start + dt.timedelta(days=i) for i in range(n)]


def _world(n=3000, spell=100, seed=1, level_by_state=(QUIET_FRONT, LOUD_FRONT)):
    """A curve whose level factor hits the front end lightly in one state and hard in the other, and the states."""
    rng = np.random.default_rng(seed)
    on = (np.arange(n) // spell) % 2
    level = np.where(on[:, None] == 1, level_by_state[1], level_by_state[0]) * rng.normal(scale=5, size=(n, 1))
    slope = np.array([-1.0, -0.3, 0.3, 1.0]) * rng.normal(scale=1.5, size=(n, 1))
    belly = np.array([-0.5, 0.6, 0.3, -0.6]) * rng.normal(scale=0.6, size=(n, 1))
    moves = level + slope + belly + rng.normal(scale=0.1, size=(n, 4))
    curve = pl.DataFrame({"ts": _dates(n), **dict(zip(TENORS, (400 + np.cumsum(moves, axis=0)).T))})
    # the state of the NEXT move, known the day before it
    ahead = np.append(on[1:], on[-1])
    value = np.where(ahead == 1, 50.0, -50.0)
    states = pl.DataFrame({"ts": _dates(n), "value": value, "state": np.where(ahead == 1, "hiking", "cutting")})
    return curve, states


@pytest.fixture
def world(monkeypatch):
    def install(**kw):
        curve, states = _world(**kw)
        monkeypatch.setattr(rp, "load_curve", lambda tenors, start: curve.select("ts", *tenors))
        monkeypatch.setattr(rp, "regime_series", lambda driver, params: states)
        return curve, states
    return install


def test_changes_skip_repeated_closes_and_never_span_a_hole():
    days = [dt.date(2020, 1, 1), dt.date(2020, 1, 2), dt.date(2020, 1, 3), dt.date(2020, 1, 6),
            dt.date(2020, 12, 1), dt.date(2020, 12, 2)]
    curve = pl.DataFrame({"ts": days, "2y": [100.0, 101.0, 101.0, 104.0, 20.0, 21.0],
                          "10y": [200.0, 203.0, 203.0, 204.0, 90.0, 92.0]})
    out = rp.curve_changes(curve, 1)
    assert out["ts"].to_list() == [days[1], days[3], days[5]]  # not the repeat, not the 180bp "day" over the hole
    assert out["from"].to_list() == [days[0], days[1], days[4]]
    assert out["2y"].to_list() == [1.0, 3.0, 1.0]
    assert rp.curve_changes(curve, 2)["2y"].to_list() == [4.0]  # two steps, still none over the hole


def test_a_change_belongs_to_the_state_known_before_it():
    changes = pl.DataFrame({"ts": _dates(4)[1:], "from": _dates(4)[:-1], "2y": [1.0, 2.0, 3.0]})
    series = pl.DataFrame({"ts": _dates(4), "state": [None, "cutting", "hiking", "hiking"]})
    out = rp.label_changes(changes, series)
    # the first has no state yet; the second starts from the cutting close although the day it ends is hiking
    assert out["2y"].to_list() == [2.0, 3.0] and out["state"].to_list() == ["cutting", "hiking"]
    # a regime that stopped printing does not lend its last state forever
    later = pl.DataFrame({"ts": [dt.date(2016, 1, 2)], "from": [dt.date(2016, 1, 1)], "2y": [9.0]})
    assert rp.label_changes(later, series).is_empty()


def test_finds_each_states_own_level_shape_and_builds_curves_from_the_legs(world):
    world()
    out = rp.regime_pca("policy", TENORS, "2015-01-01")
    level = out["sensitivity"]["PC1"]
    assert level["point"].to_list()[:5] == [*TENORS, "2s5s"] and "10s20s" not in level["point"]  # no 20y leg
    by_point = {row["point"]: row for row in level.to_dicts()}
    for state, shape in (("cutting", QUIET_FRONT), ("hiking", LOUD_FRONT)):
        got = np.array([by_point[t][state] for t in TENORS])
        np.testing.assert_allclose(got / got[2], shape / shape[2], atol=0.06)
        assert by_point["2s10s"][state] == pytest.approx(by_point["10y"][state] - by_point["2y"][state])
        assert by_point["2s5s10s"][state] == pytest.approx(
            2 * by_point["5y"][state] - by_point["2y"][state] - by_point["10y"][state])
        assert by_point["2y"][f"clear_{state}"]
    assert "on hold" not in level.columns  # never happened, so not fitted
    summary = {row["state"]: row for row in out["summary"].to_dicts()}
    assert summary["on hold"]["days"] == 0 and summary["on hold"]["PC1_share"] is None
    assert summary["cutting"]["episodes"] == 15 and summary["hiking"]["episodes"] == 15
    assert summary["all days"]["days"] == len(out["labelled"]) == 2999


def test_states_with_the_same_curve_are_rarely_flagged(world):
    flags = []
    for seed in range(5):
        world(seed=seed, level_by_state=(QUIET_FRONT, QUIET_FRONT))
        out = rp.regime_pca("policy", TENORS, "2015-01-01")["sensitivity"]
        flags += [out[pc][f"clear_{s}"].mean() for pc in out for s in ("cutting", "hiking")]
    assert np.mean(flags) < 0.1


def test_same_shock_drops_vol_and_own_size_keeps_it(world, monkeypatch):
    curve, states = _world(level_by_state=(QUIET_FRONT, 2 * QUIET_FRONT))
    monkeypatch.setattr(rp, "load_curve", lambda tenors, start: curve.select("ts", *tenors))
    monkeypatch.setattr(rp, "regime_series", lambda driver, params: states)
    ratio = {own: (lambda t: t["hiking"][2] / t["cutting"][2])(
        rp.regime_pca("policy", TENORS, "2015-01-01", own_size=own)["sensitivity"]["PC1"]) for own in (False, True)}
    assert ratio[False] == pytest.approx(1.0, abs=0.03) and ratio[True] == pytest.approx(2.0, abs=0.15)


def test_states_can_be_cut_at_the_sample_or_by_hand(world):
    _, states = world()
    thirds = rp.regime_pca("slope", TENORS, "2015-01-01", cut="thirds")
    assert thirds["cuts"] == (-50.0, 50.0) and thirds["states"] == ["< -50", "-50 to 50", "≥ 50"]
    by_hand = rp.regime_pca("slope", TENORS, "2015-01-01", cut="custom", custom=(0.0, 10.0))
    assert by_hand["current"]["state"] == "≥ 10" and set(by_hand["labelled"]["state"]) == {"< 0", "≥ 10"}
    assert rp.cut_names(0.0, 0.3, "correlation") == ["< 0.00", "0.00 to 0.30", "≥ 0.30"]


def test_curve_regimes_use_only_the_past(monkeypatch):
    curve, _ = _world(n=400)
    monkeypatch.setattr(rp, "load_curve", lambda tenors, start: curve.select("ts", *tenors))
    for driver in rp.CURVE_REGIMES:
        full = rp.regime_series(driver, rp.RegimeParams())
        monkeypatch.setattr(rp, "load_curve", lambda tenors, start: curve.head(300).select("ts", *tenors))
        assert rp.regime_series(driver, rp.RegimeParams()).equals(full.head(300))
        monkeypatch.setattr(rp, "load_curve", lambda tenors, start: curve.select("ts", *tenors))


def test_bootstrap_matches_a_plain_refit_when_every_group_is_alike():
    rows = np.random.default_rng(0).normal(size=(60, 3)) @ np.diag([3.0, 2.0, 1.0])
    data, groups = pl.DataFrame(np.tile(rows, (4, 1)), schema=["a", "b", "c"], orient="row"), np.repeat(range(4), 60)
    fit = fit_pca(data, n_components=2)
    loadings = fit["loadings"].drop("column").to_numpy()
    boot = bootstrap_pca(data, groups, loadings, draws=20)  # any four copies of the same rows are the same sample
    np.testing.assert_allclose(boot["loadings"], np.broadcast_to(loadings, (20, 3, 2)), atol=1e-9)
    np.testing.assert_allclose(boot["sd"], np.broadcast_to(np.sqrt(fit["eigenvalues"]), (20, 2)), atol=1e-9)


def test_tab_runs_on_open_and_only_again_when_something_changed(world):
    from plotly.utils import PlotlyJSONEncoder
    from dash import no_update
    from research.app import build_app
    world()
    callbacks = {v["callback"].__wrapped__.__name__: v["callback"].__wrapped__ for v in build_app().callback_map.values()}

    def run(tab="fv", fv_tab="pca", cut="own", low=-25, high=25, tenors=TENORS, shown=None, regimes=SETTINGS):
        return callbacks["_regime_pca"](tab, fv_tab, "policy", cut, low, high, tenors, 1, "same", "2015-01-01", shown,
                                        *regimes)

    def text(view):
        # decoded and dumped again: Plotly's encoder escapes "·" whenever a chart's base64 happens to spell NaN
        return json.dumps(json.loads(json.dumps(view, cls=PlotlyJSONEncoder)), ensure_ascii=False)

    assert run(tab="setup") == run(fv_tab="tp") == (no_update, no_update)
    view, shown = run()
    assert all(word in text(view) for word in ("hiking · now", "PC3 · CURVATURE", "Not fitted", "2s10s30s"))
    assert run(shown=json.loads(json.dumps(shown))) == (no_update, no_update)  # back on the tab, nothing changed
    assert run(shown=shown, low=-40) == (no_update, no_update)  # the cut-offs only count once they are in use
    assert run(shown=shown, regimes=(10, *SETTINGS[1:]))[1]["params"]["confirm"] == 10  # the Regimes tab changed
    assert "at least three" in text(run(tenors=["2y", "10y"])[0])
    assert "low one at or below" in text(run(cut="custom", low=5, high=1)[0])
    assert "low one at or below" in text(run(cut="custom", low=None)[0])
    assert callbacks["_rp_custom_cuts"]("oil") == (0.0, 0.3)
