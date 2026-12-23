"""Oven engine: frozen-model trade arithmetic on the hedged portfolio, daily
marks that add up to the trades, and that it finds edge only where it exists."""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl

from backtest.engine import TRADE_COLS
from oven.engine import bake, config_grid, daily_marks, walk_model

# the engine's trade rows, read by name
COL = {c: i for i, c in enumerate(TRADE_COLS)}
CONFIG, DECIDED, EXIT_FILL, SIDE, PNL, REASON, SIZE, EXP_RETURN, EXP_BARS = (
    COL[c] for c in ("config", "decided", "exit_fill", "side", "pnl", "reason", "size", "exp_return", "exp_bars"))


def _panel(y, x, target="10s30s", feature="10y"):
    ts = [date(2000, 1, 3) + timedelta(days=i) for i in range(len(y))]
    data = pl.DataFrame({"ts": ts, target: y, feature: x})
    return SimpleNamespace(data=data, target=SimpleNamespace(name=target))


def _arrays(n, alpha=0.0, beta_l=0.5, beta_c=0.2, sigma=1.0, resid=None):
    resid = np.zeros(n) if resid is None else resid
    return {"alpha": np.full(n, alpha), "beta_levels": np.full(n, beta_l), "beta_changes": np.full(n, beta_c),
            "resid_sigma": np.full(n, sigma), "entry_z": resid / sigma, "resid": resid, "half_life": np.full(n, 5.0)}


def test_frozen_trade_is_the_hedged_portfolio():
    # residual y - 0.5x: 0 on bar 1, +3 on bar 2 (the cross), back to 0 on bar 4
    x = np.array([0.0, 0.0, 0.0, 2.0, 2.0, 4.0, 4.0])
    y = np.array([0.0, 0.0, 3.0, 4.0, 1.0, 2.0, 2.0])
    arrays = _arrays(7, resid=y - 0.5 * x)
    configs = pl.DataFrame(dict(scale=["raw"], entry=[2.0], revert=[1.0], max_hold=[10], stop=[0.0], hl_mult=[0.0]))

    trades, stats = walk_model(y, x, arrays, configs, hedge=1.0)
    assert len(trades) == 1
    decided, filled, side, pnl, reason = trades[0][[DECIDED, EXIT_FILL, SIDE, PNL, REASON]]
    assert (decided, filled, side, reason) == (2, 5, -1.0, 0)  # decided bar 2, reverted bar 4, filled bar 5
    # short the portfolio y - 0.2x from the bar-3 fill to the bar-5 fill: y 4 -> 2, x 2 -> 4
    assert np.isclose(pnl, -((2 - 4) - 0.2 * (4 - 2)))
    assert np.isclose(stats[0, 0], pnl)  # daily marks sum to the trade

    unhedged, _ = walk_model(y, x, arrays, configs, hedge=0.0)
    assert np.isclose(unhedged[0, PNL], -(2 - 4))  # an untradable input: y alone


def test_half_life_time_exit_and_reversion_off():
    # the residual crosses on bar 2 and never comes back: only a time stop can end the trade
    x = np.zeros(12)
    y = np.array([0.0, 0.0, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9])
    arrays = {**_arrays(12, resid=y - 0.5 * x), "half_life": np.full(12, 2.0)}
    base = dict(scale=["raw"], entry=[2.0], max_hold=[8], stop=[0.0])
    trades, _ = walk_model(y, x, arrays, pl.DataFrame({**base, "revert": [0.0], "hl_mult": [1.5]}))
    # 1.5 x half-life 2 = 3 bars: decided bar 2, timed out bar 5, filled bar 6, reason half_life
    assert (trades[0, DECIDED], trades[0, EXIT_FILL], trades[0, REASON]) == (2, 6, 3)
    trades, _ = walk_model(y, x, arrays, pl.DataFrame({**base, "revert": [0.0], "hl_mult": [0.0]}))
    assert (trades[0, EXIT_FILL], trades[0, REASON]) == (11, 2)  # no half-life stop: the 8-bar max hold, reason time

    # a reversion exit still wins when it comes first
    y2 = np.array([0.0, 0.0, 3.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    arrays2 = {**_arrays(12, resid=y2), "half_life": np.full(12, 4.0)}
    trades, _ = walk_model(y2, x, arrays2, pl.DataFrame({**base, "revert": [0.5], "hl_mult": [1.0]}))
    assert (trades[0, EXIT_FILL], trades[0, REASON]) == (4, 0)


def test_daily_marks_match_board_totals():
    rng = np.random.default_rng(3)
    n = 1500
    x = np.cumsum(rng.normal(0, 5, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 2)
    y = 0.5 * x + ou
    panel = _panel(y, x)
    configs = config_grid(z_entries=[2.0], raw_entries=[], reverts=[1.0], max_holds=[20], stops=[0.0], hl_mults=[0.0])
    run = bake(panel, ["10y"], lookbacks=[126], hedge_lookbacks=[126], configs=configs, cost=0.5, keep_trades=True)
    for basis in ("levels", "portfolio"):
        # the board scores closed trades; a position still open at the end is kept out
        trades = run["trades"].filter((pl.col("basis") == basis) & (pl.col("reason") != "open"))
        marks = daily_marks(panel.data["ts"], y, x, trades, cost=0.5)
        assert np.isclose(marks.sum(), run["board"].filter(pl.col("basis") == basis)["total_pnl"][0])
        assert np.isclose(marks.sum(), trades["pnl"].sum())


def test_reverting_residual_pays_and_random_walk_does_not():
    rng = np.random.default_rng(7)
    n = 3000
    x = np.cumsum(rng.normal(0, 5, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 2)
    configs = config_grid(z_entries=[2.0], raw_entries=[], reverts=[1.0], max_holds=[20], stops=[0.0], hl_mults=[0.0])

    reverting = bake(_panel(0.5 * x + ou, x), ["10y"], lookbacks=[252], hedge_lookbacks=[126], configs=configs)["board"]
    assert reverting["sharpe"][0] > 1 and reverting["trade_t"][0] > 3

    walk = np.cumsum(rng.normal(0, 2, n))
    placebo = bake(_panel(walk, x), ["10y"], lookbacks=[252], hedge_lookbacks=[126], configs=configs)["board"]
    assert abs(placebo["trade_t"][0]) < 3


def test_portfolio_basis_signal_is_the_traded_portfolio():
    rng = np.random.default_rng(11)
    n = 3000
    x = np.cumsum(rng.normal(0, 5, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 2)
    configs = config_grid(z_entries=[2.0], raw_entries=[], reverts=[1.0], max_holds=[20], stops=[0.0], hl_mults=[0.0])
    run = bake(_panel(0.5 * x + ou, x), ["10y"], lookbacks=[252], hedge_lookbacks=[126], configs=configs)
    board = run["board"].sort("basis")
    assert board["basis"].to_list() == ["levels", "portfolio"]
    assert board.filter(pl.col("basis") == "portfolio")["sharpe"][0] > 1


def test_trades_record_every_horizon_at_entry():
    rng = np.random.default_rng(5)
    n = 2000
    x = np.cumsum(rng.normal(0, 5, n))
    y = 0.5 * x + np.cumsum(rng.normal(0, 1, n)) * 0.3
    configs = config_grid(z_entries=[1.5], raw_entries=[], reverts=[1.0], max_holds=[20], stops=[0.0], hl_mults=[0.0])
    trades = bake(_panel(y, x), ["10y"], lookbacks=[63, 252], hedge_lookbacks=[126], configs=configs,
                  keep_trades=True)["trades"]
    assert {"z_lb63", "z_lb252"} <= set(trades.columns)
    for lb in (63, 252):  # a trade's own horizon is its entry z
        own = trades.filter(pl.col("lookback") == lb)
        assert np.allclose(own[f"z_lb{lb}"].to_numpy(), own["entry_z"].to_numpy(), equal_nan=True)


def test_untradable_input_trades_the_target_alone():
    rng = np.random.default_rng(1)
    n = 1200
    x, y = np.cumsum(rng.normal(size=n)), np.cumsum(rng.normal(size=n))
    configs = config_grid(z_entries=[1.0], raw_entries=[], reverts=[1.0], max_holds=[20], stops=[0.0], hl_mults=[0.0])
    run = bake(_panel(y, x, feature="oil"), ["oil"], lookbacks=[63], hedge_lookbacks=[126], configs=configs,
               keep_trades=True)
    assert (run["trades"]["hedge_ratio"] == 0).all()
    assert not run["board"]["hedged"][0]
    assert run["board"]["basis"].to_list() == ["levels"]  # no hedge, so no portfolio basis


def test_config_grid_keeps_fractional_entries_after_many_whole_ones():
    # the app sends whole numbers as ints; hundreds of int-entry rows must not truncate a later 2.5
    configs = config_grid(z_entries=[1, 1.5], raw_entries=[2.5, 5, 7.5], reverts=[0, 0.5, 1],
                          max_holds=[5, 10, 20, 40, 60, 120], stops=[0, 1, 2], hl_mults=[0, 1, 2, 3])
    assert configs["entry"].dtype == pl.Float64
    assert sorted(configs["entry"].unique().to_list()) == [1.0, 1.5, 2.5, 5.0, 7.5]


def test_position_still_held_at_the_end_is_an_open_trade_outside_the_stats():
    # the residual crosses on bar 2 and never reverts inside the sample
    x = np.zeros(7)
    y = np.array([0.0, 0.0, 3.0, 3.5, 4.0, 4.5, 5.0])
    arrays = _arrays(7, resid=y - 0.5 * x)
    configs = pl.DataFrame(dict(scale=["raw"], entry=[2.0], revert=[1.0], max_hold=[20], stop=[0.0], hl_mult=[0.0]))

    trades, stats = walk_model(y, x, arrays, configs, hedge=1.0, cost=0.5)
    assert len(trades) == 1
    decided, filled, side, pnl, reason = trades[0][[DECIDED, EXIT_FILL, SIDE, PNL, REASON]]
    assert (decided, filled, side, reason) == (2, 6, -1.0, 4)  # "open", marked to the last bar
    assert np.isclose(pnl, -(5.0 - 3.5))  # short from the bar-3 fill, no exit cost yet
    assert stats[0, 0] == 0.0 and stats[0, 4] == 0  # no closed trade: nothing scored


def test_stop_loss_fires_on_the_close_and_fills_a_bar_later():
    # short from the bar-3 fill at 3.0; on bar 5's close the trade is down 3 bps, past the 2 bp stop loss
    x = np.zeros(10)
    y = np.array([0.0, 0.0, 3.0, 3.0, 4.0, 6.0, 7.0, 7.0, 7.0, 7.0])
    arrays = _arrays(10, resid=y - 0.5 * x)
    configs = pl.DataFrame(dict(scale=["raw"] * 2, entry=[2.0] * 2, revert=[1.0] * 2, max_hold=[20] * 2,
                                stop=[0.0] * 2, hl_mult=[0.0] * 2, pnl_stop=[2.0, 0.0]))

    trades, _ = walk_model(y, x, arrays, configs, hedge=1.0)
    stopped = trades[trades[:, 0] == 0][0]
    assert (stopped[DECIDED], stopped[EXIT_FILL], stopped[REASON]) == (2, 6, 5)  # decided bar 5, filled bar 6, "pnl_stop"
    assert np.isclose(stopped[PNL], -(7.0 - 3.0))  # the fill is a bar after the close that tripped it
    assert trades[trades[:, 0] == 1][0][REASON] == 4  # without the stop loss it is still open


def test_expected_return_and_time_follow_the_ou_half_life():
    # entry residual 3 with a 2-bar half-life: half of it (revert 0.5) is due in one half-life
    x = np.array([0.0, 0.0, 0.0, 2.0, 2.0, 4.0, 4.0])
    y = np.array([0.0, 0.0, 3.0, 4.0, 1.0, 2.0, 2.0])
    arrays = {**_arrays(7, resid=y - 0.5 * x), "half_life": np.full(7, 2.0)}
    configs = pl.DataFrame(dict(scale=["raw"], entry=[2.0], revert=[0.5], max_hold=[10], stop=[0.0], hl_mult=[0.0]))

    trades, _ = walk_model(y, x, arrays, configs, hedge=1.0, cost=0.25)
    size, exp_return, exp_bars = trades[0][[SIZE, EXP_RETURN, EXP_BARS]]
    assert np.isclose(exp_bars, 2.0)
    assert np.isclose(exp_return, 3.0 * 0.5 - 0.25)  # net of cost
    assert size == 1.0  # flat


def test_sizing_by_expected_return_scales_each_trade_and_averages_one():
    # two trades, entry residuals 3 and 6, each fully reverting: flat P&L 3 and 6
    x = np.zeros(12)
    y = np.array([0.0, 0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 6.0, 6.0, 0.0, 0.0, 0.0])
    arrays = {**_arrays(12, resid=y), "half_life": np.full(12, 2.0)}
    base = dict(scale=["raw"] * 2, entry=[2.0] * 2, revert=[1.0] * 2, max_hold=[20] * 2, stop=[0.0] * 2,
                hl_mult=[0.0] * 2)
    configs = pl.DataFrame({**base, "sizing": ["flat", "exp_return"]})

    trades, stats = walk_model(y, x, arrays, configs, hedge=1.0)
    flat, sized = trades[trades[:, 0] == 0], trades[trades[:, 0] == 1]
    assert np.allclose(flat[:, PNL], [3.0, 6.0])
    assert np.isclose(sized[:, SIZE].mean(), 1.0)  # sizes scaled to average 1
    assert np.allclose(sized[:, SIZE], [2 / 3, 4 / 3], atol=1e-3)  # in proportion to expected return 3 : 6
    assert np.allclose(sized[:, PNL], flat[:, PNL] * sized[:, SIZE])
    assert np.isclose(stats[1, 0], sized[:, PNL].sum())  # the stats score the sized marks


def test_full_reversion_expects_ninety_percent_by_three_point_three_half_lives():
    x = np.zeros(12)
    y = np.array([0.0, 0.0, 3.0, 3.0, 0.0, 0.0, 0.0, 6.0, 6.0, 0.0, 0.0, 0.0])
    arrays = {**_arrays(12, resid=y), "half_life": np.full(12, 2.0)}
    configs = pl.DataFrame(dict(scale=["raw"], entry=[2.0], revert=[1.0], max_hold=[20], stop=[0.0], hl_mult=[0.0]))
    trades, _ = walk_model(y, x, arrays, configs, hedge=1.0)
    assert np.allclose(trades[:, EXP_BARS], 2.0 * np.log2(10))  # well inside the 20-bar max hold
    assert np.allclose(trades[:, EXP_RETURN], [0.9 * 3.0, 0.9 * 6.0])


def test_a_promoted_setup_runs_on_the_dashboard_as_it_did_in_the_bake(tmp_path):
    # bake a synthetic 10s30s vs 10y, promote its best setup, re-walk it the way the dashboard does
    from dashboard.registry import LiveRegistry
    from oven import app
    from oven.engine import model_frame, save
    from oven.live import OvenStrategy

    rng = np.random.default_rng(7)
    n = 1500
    x = np.cumsum(rng.normal(0, 5, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 2)
    panel = _panel(0.5 * x + ou, x)
    configs = config_grid(z_entries=[2.0], raw_entries=[], reverts=[1.0], max_holds=[20], stops=[0.0], hl_mults=[0.0])
    run = bake(panel, ["10y"], lookbacks=[126], hedge_lookbacks=[126], configs=configs, cost=0.5)
    run_dir = save(run, "10s30s", ["10y"], {"cost": 0.5}, root=tmp_path)
    best = run["board"].sort("sharpe", descending=True).row(0, named=True)

    registry = LiveRegistry(path=tmp_path / "live_signals.parquet")
    entry = registry.promote_oven(str(run_dir), "10y", app.setup_id(best))
    assert entry["kind"] == "oven" and registry.get(entry["signal_id"])["oven_setup"] == entry["oven_setup"]

    strategy = OvenStrategy(registry.get(entry["signal_id"]))
    log, _open, equity = strategy.history(model_frame(panel.data, "10s30s", "10y", 126, 126))
    assert len(log) == best["n_trades"]
    assert np.isclose(log["pnl_bps"].sum(), best["total_pnl"])
    assert set(equity.columns) == {"ts", "pnl_bps", "cumulative_pnl"}


def test_a_bake_keeps_no_trades_and_its_setups_rewalk_to_the_board(tmp_path, monkeypatch):
    """The board is scored from the engine's totals; opening a setup re-walks it on the
    bake's own panel and window, and gets the same trades the board counted."""
    from oven import app
    from oven.engine import save

    rng = np.random.default_rng(9)
    n = 1500
    x = np.cumsum(rng.normal(0, 5, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 2)
    panel = _panel(0.5 * x + ou, x)
    configs = config_grid(z_entries=[1.5, 2.0], raw_entries=[], reverts=[0.5, 1.0], max_holds=[20], stops=[0.0],
                          hl_mults=[0.0], rearms=["threshold", "by_exit"], fills=["same", "next"],
                          gates=["none", "r2:high_75"])
    run = bake(panel, ["10y"], lookbacks=[126], hedge_lookbacks=[126], configs=configs, cost=0.5)
    assert run["trades"].is_empty()
    run_dir = save(run, "10s30s", ["10y"], {"cost": 0.5, "lookbacks": [126]}, root=tmp_path)
    assert not (run_dir / "trades.parquet").exists()
    monkeypatch.setattr(app, "build_panel", lambda *_a, **_k: panel)
    for row in run["board"].iter_rows(named=True):
        setup = app.setup_from_id("10y", app.setup_id(row))
        trades = app.bake_trades(str(run_dir), setup)
        assert len(trades) == row["n_trades"]
        assert np.isclose(trades["pnl"].sum(), row["total_pnl"], rtol=1e-4)
    gated = run["board"].filter(pl.col("gate") != "none")
    ungated = run["board"].filter(pl.col("gate") == "none")
    assert gated["n_trades"].sum() < ungated["n_trades"].sum()


def test_setup_ids_from_older_bakes_keep_their_rules():
    from oven import app
    from oven.engine import LEGACY_RULES

    old = app.setup_from_id("10y", "126|504|portfolio|raw|2.5|0.75|40|0.0|2.0|0.0|bps_per_day")
    assert {k: old[k] for k in LEGACY_RULES} == LEGACY_RULES
    new = app.setup_from_id("10y", "126|504|portfolio|raw|2.5|0.75|40|0.0|2.0|0.0|flat|same|by_exit|r2:high_75|full|True")
    assert (new["fill"], new["rearm"], new["gate"], new["need_half_life"]) == ("same", "by_exit", "r2:high_75", True)
    assert old["hedge_fit"] == new["hedge_fit"] == "ols"  # before the hedge fit was a knob
    assert app.setup_id({**new, "hedge_fit": "ols"}) == "126|504|portfolio|raw|2.5|0.75|40|0.0|2.0|0.0|flat|same|by_exit|r2:high_75|full|True"


def test_hedge_fits_are_swept_and_their_setups_rewalk_to_the_board(tmp_path, monkeypatch):
    """Each hedge fit is its own setup on the board, with its own hedge ratios, and a
    Kalman-hedged setup re-walks to exactly what the board scored."""
    from oven import app
    from oven.engine import save

    rng = np.random.default_rng(11)
    n = 1500
    x = np.cumsum(rng.normal(0, 5, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 2)
    panel = _panel(0.5 * x + ou, x)
    configs = config_grid(z_entries=[2.0], raw_entries=[], reverts=[1.0], max_holds=[20], stops=[0.0], hl_mults=[0.0])
    run = bake(panel, ["10y"], lookbacks=[126], hedge_lookbacks=[126], configs=configs, cost=0.5,
               hedge_fits=["ols", "kalman", "kalman_rw", "levels"], keep_trades=True)
    assert set(run["board"]["hedge_fit"]) == {"ols", "kalman", "kalman_rw", "levels"}
    ratios = {f: run["trades"].filter((pl.col("hedge_fit") == f) & (pl.col("basis") == "portfolio"))["hedge_ratio"]
              for f in ("ols", "kalman")}
    assert not np.allclose(ratios["ols"].head(5).to_numpy(), ratios["kalman"].head(5).to_numpy())

    run["trades"] = pl.DataFrame()  # re-walk from the board, as a normal bake does
    run_dir = save(run, "10s30s", ["10y"], {"cost": 0.5, "lookbacks": [126]}, root=tmp_path)
    monkeypatch.setattr(app, "build_panel", lambda *_a, **_k: panel)
    for row in run["board"].filter(pl.col("hedge_fit") != "ols").iter_rows(named=True):
        sid = app.setup_id(row)
        assert sid.endswith(row["hedge_fit"])
        trades = app.bake_trades(str(run_dir), app.setup_from_id("10y", sid))
        assert len(trades) == row["n_trades"]
        assert np.isclose(trades["pnl"].sum(), row["total_pnl"], rtol=1e-4)
    with np.testing.assert_raises(ValueError):
        bake(panel, ["10y"], lookbacks=[126], hedge_lookbacks=[126], configs=configs, hedge_fits=["huber"])


def test_levels_hedge_is_the_levels_fit_over_the_hedge_lookback():
    from oven.engine import hedge_beta, model_arrays

    rng = np.random.default_rng(5)
    x = np.cumsum(rng.normal(0, 5, 800))
    y = 0.5 * x + rng.normal(0, 2, 800)
    beta = hedge_beta(y, x, 126, "levels")
    assert np.allclose(beta, model_arrays(y, x, 126, 63)["beta_levels"], equal_nan=True)
    assert not np.allclose(beta, hedge_beta(y, x, 126, "ols"), equal_nan=True)


def test_bake_skips_only_setups_that_repeat_another_and_counts_what_it_walks(monkeypatch):
    """An untradable input is walked at one hedge, and a levels hedge over the signal's own
    window drops the portfolio basis's raw, no-sigma-stop configs. Each skip repeats a
    setup the bake keeps, and bake_size counts exactly what the bake walks."""
    from oven import engine

    rng = np.random.default_rng(7)
    n = 1500
    x = np.cumsum(rng.normal(0, 5, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 2)
    y, dxy = 0.5 * x + ou, np.cumsum(rng.normal(0, 1, n))
    panel = _panel(y, x)
    panel.data = panel.data.with_columns(pl.Series("dxy", dxy))
    # z and raw entries, each with and without a sigma stop: one config of the four is SIGMA_FREE
    configs = config_grid(z_entries=[2.0], raw_entries=[3.0], reverts=[1.0], max_holds=[20], stops=[0.0, 1.0],
                          hl_mults=[0.0])
    walked = []
    walk = engine._walk_basis

    def counted(name, lookback, hedge_lb, fit, basis, *rest):  # rest[6] is the configs walked
        walked.append((name, hedge_lb, fit, basis, len(rest[6])))
        walk(name, lookback, hedge_lb, fit, basis, *rest)

    monkeypatch.setattr(engine, "_walk_basis", counted)
    bake(panel, ["10y", "dxy"], lookbacks=[126], hedge_lookbacks=[63, 126], configs=configs,
         hedge_fits=["ols", "levels"])

    assert {w[:4] for w in walked if w[0] == "dxy"} == {("dxy", 63, "ols", "levels")}
    assert [w[4] for w in walked if w[1:4] == (126, "levels", "portfolio")] == [3]
    size = engine.bake_size(["10y", "dxy"], [126], [63, 126], ["ols", "levels"], engine.BASES, 4, 1)
    assert size == (sum(w[4] for w in walked), 1 + 3 * 4) == (35, 13)

    def trades(xs, hedge_lb, fit, basis, hedge):
        arrays = engine.model_arrays(y, xs, 126, hedge_lb, fit)
        return walk_model(y, xs, arrays, configs, hedge, basis=basis, lookback=126)[0]

    def by_config(rows, config):
        return rows[rows[:, CONFIG] == config]

    # the skipped portfolio config (raw, no stop) trades the levels basis's trades
    sigma_free = int(np.flatnonzero(configs.select(engine.SIGMA_FREE).to_series().to_numpy())[0])
    on_levels, on_portfolio = (trades(x, 126, "levels", b, 1.0) for b in ("levels", "portfolio"))
    assert len(by_config(on_levels, sigma_free))
    assert np.allclose(by_config(on_levels, sigma_free), by_config(on_portfolio, sigma_free))
    # dxy's hedge changes nothing: the skipped hedges trade the walked one's trades
    kept = trades(dxy, 63, "ols", "levels", 0.0)
    assert len(kept)
    for hedge_lb, fit in [(63, "levels"), (126, "ols"), (126, "levels")]:
        assert np.allclose(trades(dxy, hedge_lb, fit, "levels", 0.0), kept)
