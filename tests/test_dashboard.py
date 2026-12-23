"""Live-dashboard presentation behavior."""

import base64
import importlib
import sys
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pytest
from matplotlib.collections import LineCollection

from dashboard import charts
from dashboard.charts import (
    _window_pnl_frame, gate_chart, input_chart, pnl_chart,
    return_distribution_chart,
)
from dashboard.params import params_from_row
from dashboard.registry import LiveRegistry
from tests import synthetic as syn


def test_dark_charts_render_both_palettes_without_changing_signal_hues():
    from io import BytesIO
    from PIL import Image
    from matplotlib.colors import to_hex

    fig, ax = plt.subplots(figsize=(3, 2))
    line, = ax.plot([0, 1], [1, 2], color="#E74C3C")
    ax.set_title("Signal")
    charts._dark_figure(fig)
    assert to_hex(ax.get_facecolor()) == "#202329"
    assert to_hex(ax.title.get_color()) == "#dcdfe4"
    assert line.get_color() == "#E74C3C"
    plt.close(fig)

    @charts.dual_theme_charts
    def draw():
        figure, axis = plt.subplots(figsize=(3, 2))
        axis.plot([0, 1], [1, 2])
        return charts._png(figure)

    png = draw()
    light = Image.open(BytesIO(base64.b64decode(png))).convert("RGB")
    dark = Image.open(BytesIO(base64.b64decode(png.dark))).convert("RGB")
    assert light.getpixel((0, 0)) == (255, 255, 255)
    assert dark.getpixel((0, 0)) == (23, 25, 29)
    assert not charts._DUAL_THEME.get()
    component = charts.chart_image(png).to_plotly_json()["props"]
    assert component["data-chart-dark"].endswith(png.dark)


def test_overview_distinguishes_traded_hedge_from_model_input(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    row = {"target": "10s30s", "feature": "10y"}
    assert app._trade_target(row, {"strategy": SimpleNamespace(feature="10y")}) == "10s30s"
    oven = SimpleNamespace(feature="10y", setup={})
    assert app._trade_target(row, {"strategy": oven}) == "10s30s − β×10y"
    oven.feature = "not_a_tradable_input"
    assert app._trade_target(row, {"strategy": oven}) == "10s30s"


def test_overview_details_tabularize_return_and_holding_period(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    setup = dict(hedge_lb=126, basis="portfolio", lookback=63, revert=0.5, max_hold=30, hl_mult=0.4, stop=0)
    strategy = SimpleNamespace(feature="10y", setup=setup, transaction_cost_bps=0.1)
    state = {"strategy": strategy, "params": {"stop_loss_bps": 5}}
    live = dict(exp_return=1.25, resid=5.38, exp_bars=11, half_life=26.5,
                confidence={"n_past": 42})
    detail = app._overview_details({"target": "10s30s"}, state, live,
                                  dict(bars_held=3, entry_date="2026-11-06", pnl_bps=0.7))
    assert dict(detail["position"])["held"] == "3 bars"
    usd = 1.25 * app.USD_PER_BP
    assert dict(detail["expected"]) == {"net": "+1.25bp", "recovery": "25% of 5.38bp", "days": "11",
                                        "$/day": app._usd(usd / 11), "cost": "0.1bp", "sharpe": "—"}
    # with a backtest behind it, its Sharpe from the first entry on, as the Deep Dive scores it
    days = pd.date_range("2026-01-01", periods=4).date.tolist()
    state["equity_curve"] = pl.DataFrame({"ts": days, "pnl_bps": [0.0, 1.0, -0.5, 2.0]})
    trades = pl.DataFrame({"entry_date": [days[1]], "pnl_bps": [2.5]})
    detail = app._overview_details({"target": "10s30s"}, state, live, None, trades)
    daily = np.array([1.0, -0.5, 2.0])
    assert dict(detail["expected"])["sharpe"] == f"{daily.mean() / daily.std() * np.sqrt(252):.2f}"
    assert dict(detail["target"])["hedge"] == "β×10y"
    assert dict(detail["reading"])["loss stop"] == "5bp"
    assert dict(detail["confidence"])["trades"] == "42"


def test_since_promotion_stats_cut_daily_pnl_and_new_trade_cohort(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    days = pd.date_range("2026-11-05", periods=5).date.tolist()
    equity = pl.DataFrame({"ts": days, "pnl_bps": [100.0, 50.0, -2.0, 1.0, 3.0]})
    trades = pl.DataFrame({"entry_date": [days[0], days[2]], "exit_date": [days[3], days[4]],
                           "pnl_bps": [151.0, -1.0]})
    stats = app._backtest_stats(equity, trades, after=days[1])
    assert stats["total_pnl"] == 2.0
    assert stats["bars"] == 3
    assert stats["n_trades"] == 1
    assert stats["hit_rate"] == 0.0
    assert stats["max_drawdown"] == -2.0  # includes the first loss from zero
    assert app._backtest_stats(equity, trades, after=days[-1]) is None
    # A carried position can produce P&L even with no new closed trades.
    carried = app._backtest_stats(equity, trades.head(1), after=days[1])
    assert carried["total_pnl"] == 2.0
    assert carried["n_trades"] == 0
    assert np.isnan(carried["hit_rate"])
    assert app._promotion_day({"promoted_at": "2026-11-07T01:00:00Z"}) == days[1]


def test_signal_panel_keeps_model_state_out_of_performance(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    state = dict(strategy=SimpleNamespace(transaction_cost_bps=0.1),
                 params=dict(entry_signal="ou_z", entry_threshold=1.7, exit_style="band", exit_param=1.5,
                             stop_loss_bps=15, gate=None),
                 last=dict(signal=-0.01, beta=-0.125, r2=0.52), fired="flat")
    live = dict(resid=-0.7, z=-0.01, exp_return=-0.03, exp_bars=np.nan, exp_risk=np.nan,
                level=35.9, fair=35.9, half_life=7.2,
                confidence=dict(label="LOW", n_past=68, drivers="test drivers"))
    panel = str(app._now_panel(state, live, None, 43.8))
    assert "β now" in panel and "R² now" in panel
    assert "live pnl" not in panel and "since promotion" not in panel
    assert "ENTRY ESTIMATE" in panel and "CONFIDENCE DRIVERS" in panel


def _load_app_module(monkeypatch, tmp_path):
    monkeypatch.setenv("VIEWS_STORE_DIR", str(tmp_path))
    sys.modules.pop("dashboard.app", None)
    return importlib.import_module("dashboard.app")


def _component_ids(component):
    component_id = getattr(component, "id", None)
    if component_id is not None:
        yield component_id
    children = getattr(component, "children", None)
    if children is None:
        return
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        if hasattr(child, "children") or getattr(child, "id", None) is not None:
            yield from _component_ids(child)


def test_dashboard_has_live_overview_and_selectable_deep_dive(monkeypatch, tmp_path):
    pl.DataFrame(
        [
            {
                "module": "book.curve.twos_10s30s",
                "name": "twos_10s30s",
                "family": "curve",
                "target": "10s30s",
                "feature": "2y",
                "entry_signal": "ou_z",
                "beta_lb": 90,
                "ou_lb": 470,
                "entry_threshold": 0.9,
                "exit_style": "revert_frac",
                "exit_param": 1.0,
                "gate": None,
                "stop_loss_bps": 25.0,
                "sharpe": 0.71,
                "n_trades": 58,
                "hit_rate": 0.707,
                "max_drawdown_bps": -52.4,
            }
        ]
    ).write_parquet(tmp_path / "live_signals.parquet")

    app_module = _load_app_module(monkeypatch, tmp_path)

    # The layout is deliberately only a shell: building the tabs costs an
    # Engine.run() per signal, and doing that before the response is sent
    # leaves the browser blank with no window to show a loading state in.
    layout = app_module.app.layout
    shell = set(_component_ids(layout() if callable(layout) else layout))
    assert {"page-boot", "page-body"} <= shell
    assert "dashboard-tabs" not in shell

    # ...so the page proper arrives via the boot callback, the way a browser
    # gets it. Exercise that rather than the builder, so the wiring is covered.
    response = app_module.app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": "page-body.children",
            "outputs": {"id": "page-body", "property": "children"},
            "inputs": [
                {"id": "viewport", "property": "data", "value": "desktop"}
            ],
            "changedPropIds": ["viewport.data"],
        },
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 200
    page = response.data.decode()
    for component_id in (
        "dashboard-tabs",
        "overview-content",
        "refresh-overview",
        "deep-dive-signal",
    ):
        assert component_id in page
    # each card carries a pattern-matching id keyed by its signal id
    assert '"type":"deep-card"' in page.replace(" ", "")
    assert '"sid":"book.curve.twos_10s30s"' in page.replace(" ", "")


def _boot_page(app_module) -> str:
    """The page body as a browser load gets it: the boot callback's response."""
    response = app_module.app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": "page-body.children",
            "outputs": {"id": "page-body", "property": "children"},
            "inputs": [{"id": "viewport", "property": "data", "value": "desktop"}],
            "changedPropIds": ["viewport.data"],
        },
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 200
    return response.data.decode().replace(" ", "")


def test_a_signal_promoted_after_startup_shows_on_the_next_page_load(monkeypatch, tmp_path):
    app_module = _load_app_module(monkeypatch, tmp_path)  # started with nothing promoted
    assert '"type":"deep-card"' not in _boot_page(app_module)

    row = {"module": "book.curve.twos_10s30s", "name": "twos_10s30s", "family": "curve", "target": "10s30s",
           "feature": "2y", "entry_signal": "ou_z", "beta_lb": 90, "ou_lb": 470, "entry_threshold": 0.9,
           "exit_style": "revert_frac", "exit_param": 1.0, "gate": None, "stop_loss_bps": 25.0, "sharpe": 0.71,
           "n_trades": 58, "hit_rate": 0.707, "max_drawdown_bps": -52.4}
    pl.DataFrame([row]).write_parquet(tmp_path / "live_signals.parquet")

    page = _boot_page(app_module)  # same server, no restart: a browser refresh
    assert '"sid":"book.curve.twos_10s30s"' in page
    # its card's controls are served by the pattern-matched callbacks registered at startup
    patterns = [k for k in app_module.app.callback_map if '"sid":["MATCH"]' in k.replace(" ", "")]
    assert patterns


def test_overview_snapshot_uses_exact_open_position(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    state = {
        "params": {
            "entry_signal": "ou_z",
            "entry_threshold": 0.9,
            "gate": None,
        },
        "last": {"signal": -1.2},
        "fired": "long",
        "data_asof": pd.Timestamp("2026-07-24").date(),
    }
    trades = pl.DataFrame({"pnl_bps": [4.0, -1.0]})
    open_entry = {"direction": "long", "pnl_bps": 2.5}
    monkeypatch.setattr(app.runner, "compute_signal", lambda _module: state)
    monkeypatch.setattr(
        app.runner,
        "trade_history",
        lambda _module, _state: (trades, open_entry),
    )

    snapshot = app._overview_snapshot(
        {
            "module": "book.curve.twos_10s30s",
            "target": "10s30s",
            "name": "twos_10s30s",
            "feature": "2y",
            "entry_signal": "ou_z",
            "beta_lb": 90,
            "ou_lb": 470,
            "entry_threshold": 0.9,
            "sharpe": 0.71,
            "n_trades": 58,
            "hit_rate": 0.707,
            "max_drawdown_bps": -52.4,
        }
    )

    assert snapshot["position"] == "LONG"
    # the live value and the threshold it is judged against share one cell
    assert snapshot["reading"] == "-1.20z / ±0.9z"
    assert snapshot["live_pnl_bps"] == 5.5
    # Feature is gone: the Signal name already leads with it
    assert "feature" not in snapshot
    assert snapshot["name"].startswith("2y_10s30s")


def test_dashboard_signal_names_match_the_module_input_target_order(
    monkeypatch, tmp_path
):
    """Display names read `<input>_<target>`, the same order the strategy
    modules are named in, so one signal has one name project-wide."""
    app = _load_app_module(monkeypatch, tmp_path)

    assert app._display_name(
        {
            "target": "10s30s",
            "feature": "2y",
            "variant_label": "OU430 · 0.9z",
        }
    ) == "2y_10s30s · OU430 · 0.9z"
    assert app._display_name(
        {
            "target": "2s10s",
            "feature": "real10y",
            "variant_label": "OU390 · 1.7z",
        }
    ) == "real10y_2s10s · OU390 · 1.7z"


def test_unlabeled_promotions_are_named_from_their_frozen_params(
    monkeypatch, tmp_path
):
    """A promotion with no curated variant name must still say what it is --
    "default" told the desk nothing about how the signal was configured."""
    app = _load_app_module(monkeypatch, tmp_path)

    assert app._display_name(
        {
            "target": "10s30s",
            "feature": "2y",
            "entry_signal": "ou_z",
            "beta_lb": 90,
            "ou_lb": 470,
            "entry_threshold": 0.9,
        }
    ) == "2y_10s30s · OU470 · 0.9z"
    assert app._display_name(
        {
            "target": "10s30s",
            "feature": "10y",
            "entry_signal": "residual",
            "beta_lb": 90,
            "ou_lb": None,
            "entry_threshold": 19.0,
        }
    ) == "10y_10s30s · RES90 · 19bps"


def _state(signal, threshold=1.7, fired="flat", gate=None, gate_window=None):
    return {
        "params": {
            "entry_signal": "ou_z",
            "entry_threshold": threshold,
            "gate": gate,
            "gate_window": gate_window,
        },
        "last": {"signal": signal},
        "fired": fired,
    }


def test_signal_column_reads_long_flat_or_short(monkeypatch, tmp_path):
    """The Signal column is only ever LONG, FLAT or SHORT: an open trade's side, else
    the side today fires; gated or warming up is FLAT (the Gate column says why)."""
    app = _load_app_module(monkeypatch, tmp_path)

    held = {"direction": "long", "pnl_bps": 2.5}
    assert app._position_label(_state(-2.0, fired="long"), held) == "LONG"
    # an open trade wins even when today's reading has gone quiet
    assert app._position_label(_state(0.1), held) == "LONG"

    assert app._position_label(_state(0.1), None) == "FLAT"
    assert app._position_label(_state(-2.0, fired="long"), None) == "LONG"
    assert app._position_label(_state(2.0, fired="short"), None) == "SHORT"
    assert app._position_label(_state(-2.0, fired="flat (gated)"), None) == "FLAT"
    assert app._position_label(_state(float("nan")), None) == "FLAT"


def test_gate_short_states_the_rule_and_its_percentile_basis():
    """The gate summary has to say what is being tested, and against what -- the
    same condition and bucket mean different gates on different lookbacks."""
    from dashboard.params import gate_short

    # compact, but the basis is never dropped
    assert gate_short({"gate": None}) == "none"
    assert gate_short(
        {"gate": ("r2", "tails_25_75"), "gate_window": 1260}
    ) == "r2 tails_25_75 /1260d"
    assert gate_short(
        {"gate": ("resid_half_life", "below_50"), "gate_window": None}
    ) == "resid_half_life below_50 /exp"


def test_registry_list_states_the_whole_frozen_configuration():
    """--list is the record of what is live, so it has to spell out every
    parameter -- including the gate basis and the filters that are off."""
    from dashboard.registry import describe

    frame = pl.DataFrame([{
        "signal_id": "book.curve.tens_10s30s",
        "module": "book.curve.tens_10s30s",
        "name": "tens_10s30s", "family": "curve",
        "target": "10s30s", "feature": "10y",
        "variant": None, "variant_label": None, "rationale": None,
        "rank": 0, "selection_source": None,
        "promoted_at": "2026-07-29T04:33:59+00:00",
        "entry_signal": "ou_z", "beta_lb": 80, "ou_lb": 400,
        "entry_threshold": 1.7, "exit_style": "revert_frac", "exit_param": 1.0,
        "gate": "('r2', 'tails_25_75')", "gate_window": 1260,
        "stop_loss_bps": 25.0,
        "sharpe": 0.70089, "n_trades": 17.0, "hit_rate": 0.882353,
        "max_drawdown_bps": -22.63,
    }])

    out = describe(frame)

    assert "CURVE" in out                              # grouped by family
    assert "10s30s" in out                             # target leads the row
    assert "ou_z b80/ou400" in out                     # both lookbacks
    assert "1.7z" in out                               # entry threshold + units
    assert "revert 100%" in out                        # exit rule and its size
    assert "25bps" in out
    assert "r2 tails_25_75 /1260d" in out              # gate basis, not just bucket
    assert "0.70" in out and "17" in out               # frozen backtest metrics
    assert "book.curve.tens_10s30s" in out             # full id, pasteable into --remove
    assert "Jul 29" in out                             # when it went live


def test_registry_list_groups_by_family_and_keeps_gates_off_visible():
    """Rows are only comparable within a family, so that is the grouping;
    target leads and orders each row. A signal with no gate still says so."""
    from dashboard.registry import describe

    def row(signal_id, target, feature, gate, window, family="curve"):
        return {
            "signal_id": signal_id, "module": signal_id,
            "name": signal_id, "family": family,
            "target": target, "feature": feature,
            "variant": None, "variant_label": None, "rationale": None,
            "rank": 0, "selection_source": None,
            "promoted_at": "2026-07-29T04:33:59+00:00",
            "entry_signal": "ou_z", "beta_lb": 80, "ou_lb": 400,
            "entry_threshold": 1.7, "exit_style": "band", "exit_param": 1.5,
            "gate": gate, "gate_window": window, "stop_loss_bps": 25.0,
            "sharpe": 0.70, "n_trades": 17.0, "hit_rate": 0.88,
            "max_drawdown_bps": -22.6,
        }

    out = describe(pl.DataFrame([
        row("a", "10s30s", "10y", "('r2', 'tails_25_75')", 1260),
        row("b", "10s30s", "2y", None, None),
        row("c", "2s10s", "real10y", "('r2', 'tails_25_75')", None),
        row("d", "1m10y", "move", None, None, family="rate_vol"),
    ]))

    assert "4 live signals · 3 targets · 2 families" in out
    assert "CURVE · 3 signals · 2 targets" in out
    assert "RATE_VOL · 1 signal · 1 target" in out
    assert "none" in out        # a disabled gate is stated, not blank
    assert "/exp" in out        # expanding percentile basis, distinct from a roll

    # inside a family, rows are ordered by target
    curve = out.split("CURVE")[1].split("RATE_VOL")[0]
    assert curve.index("10s30s") < curve.index("2s10s")


def test_registry_can_promote_curated_module_defaults(monkeypatch, tmp_path):
    mod = importlib.import_module("book.curve.twos_10s30s")
    syn.use(monkeypatch, mod.STRATEGY, syn.panel_for(mod, n=1500))
    monkeypatch.setattr(
        "dashboard.registry.load_strategy",
        lambda _module: mod.STRATEGY,
    )
    registry = LiveRegistry(tmp_path / "live.parquet")

    entry = registry.promote_defaults("book.curve.twos_10s30s")
    stored = registry.get("book.curve.twos_10s30s")

    assert entry["selection_source"] == "curated module defaults"
    assert stored["rank"] is None
    assert params_from_row(stored)["beta_lb"] == 90
    assert params_from_row(stored)["ou_lb"] == 470
    assert params_from_row(stored).get("gate") is None
    assert stored["n_trades"] > 0


def test_params_from_row_preserves_explicitly_disabled_filters():
    params = params_from_row(
        {
            "entry_signal": "residual",
            "beta_lb": 50.0,
            "ou_lb": 252.0,
            "gate": None,
        }
    )

    assert params["gate"] is None
    assert params["beta_lb"] == 50
    assert params["ou_lb"] == 252


def test_params_from_row_drops_null_required_values_from_union_schema():
    params = params_from_row(
        {
            "entry_signal": "residual",
            "beta_lb": 90.0,
            "ou_lb": None,
            "entry_threshold": 19.0,
            "exit_style": "revert_frac",
            "exit_param": 1.0,
            "stop_loss_bps": 25.0,
            "gate": None,
        }
    )

    assert "ou_lb" not in params
    assert params["gate"] is None


def test_registry_keeps_named_variants_beside_base(monkeypatch, tmp_path):
    mod = importlib.import_module("book.curve.twos_10s30s")
    syn.use(monkeypatch, mod.STRATEGY, syn.panel_for(mod, n=1500))
    monkeypatch.setattr(
        "dashboard.registry.load_strategy",
        lambda _module: mod.STRATEGY,
    )
    registry = LiveRegistry(tmp_path / "live.parquet")

    base = registry.promote_defaults("book.curve.twos_10s30s")
    challenger = registry.promote_variant(
        "book.curve.twos_10s30s",
        "ou430_e09",
    )
    rows = registry.list().sort("signal_id")

    assert rows.height == 2
    assert set(rows["signal_id"]) == {
        "book.curve.twos_10s30s",
        "book.curve.twos_10s30s::ou430_e09",
    }
    assert base["ou_lb"] == 470
    assert challenger["ou_lb"] == 430
    assert challenger["variant_label"] == "OU430 · 0.9z"
    assert registry.get(challenger["signal_id"])["ou_lb"] == 430
    assert registry.get("book.curve.twos_10s30s")["ou_lb"] == 470
    assert registry.remove(challenger["signal_id"])
    assert registry.list().height == 1
    assert registry.get("book.curve.twos_10s30s")["ou_lb"] == 470


def test_snap_range_adds_five_business_days_before_first_entry(
    monkeypatch, tmp_path
):
    app = _load_app_module(monkeypatch, tmp_path)
    trades = pl.DataFrame(
        {
            "entry_date": [pd.Timestamp("2026-07-13")],
            "exit_date": [pd.Timestamp("2026-07-20")],
        }
    )

    start, end = app._visible_trade_range(trades, None, 0, None)

    assert start == pd.Timestamp("2026-07-06")
    assert end == pd.Timestamp("2026-07-20")


def test_the_open_position_pages_in_first_so_every_page_holds_one_row_per_heatmap_year(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    closed = [{"entry_date": f"2026-0{i}-01", "exit_date": f"2026-0{i}-05", "pnl_bps": float(i)} for i in (9, 8, 7)]
    held = {"entry_date": "2026-10-01", "exit_date": "open", "pnl_bps": 1.0, "exit_reason": "active"}

    def find(c):
        if type(c).__name__ == "Table":
            return c
        kids = getattr(c, "children", None)
        for k in kids if isinstance(kids, list) else [kids]:
            if k is not None and not isinstance(k, str) and (hit := find(k)) is not None:
                return hit

    def shown(page):
        body = find(app._trade_table_block(closed, page, held, 2)).children[1]
        return [tr.children[0].children for tr in body.children]

    assert shown(0) == ["2026-10-01", "2026-09-01"] and shown(2) == ["2026-08-01", "2026-07-01"]
    assert app._trade_page_label(len(closed) + 1, 2, 2) == "rows 3–4 of 4 · page 2 of 2 · newest first"
    trades = pl.DataFrame({"entry_date": [pd.Timestamp(r["entry_date"]) for r in closed],
                           "exit_date": [pd.Timestamp(r["exit_date"]) for r in closed]})
    start, end = app._visible_trade_range(trades, {"entry_date": pd.Timestamp("2026-10-01")}, 2, None, 2)
    assert (start, end) == (pd.Timestamp("2026-06-24"), pd.Timestamp("2026-08-05"))


def test_confidence_tables_split_sharpe_pnl_hit_and_count_by_tier_and_feature(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    days = pd.bdate_range("2020-01-01", periods=400)
    trades = pl.DataFrame({
        "entry_date": [d.date() for d in days[5:395:10]], "exit_date": [d.date() for d in days[9:399:10]],
        "pnl_bps": [(-1.0) ** i * (i % 7) + 0.5 for i in range(39)], "conf": (["HIGH", "LOW", "—"] * 13),
        "conf_score": [0.1, -0.1, None] * 13, "conf_bucket_abs_z": ["low", "high", None] * 13,
        "conf_edge_abs_z": [0.1, -0.1, None] * 13})
    equity = pl.DataFrame({"ts": [d.date() for d in days], "pnl_bps": [0.1 * ((i % 5) - 2) for i in range(400)]})
    d, daily = app._scored_days(equity, trades)
    tiers = app._confidence_by_tier(d, daily, trades)
    assert tiers["conf"].to_list() == ["all", "HIGH", "LOW", "—"]
    assert tiers["trades"].to_list() == [39, 13, 13, 13]
    assert tiers.filter(pl.col("conf") == "all")["total_pnl"][0] == pytest.approx(trades["pnl_bps"].sum())
    assert tiers["share_of_pnl"][1:].sum() == pytest.approx(1.0)
    assert set(tiers.columns) >= {"sharpe", "hit_rate", "avg_trade"}
    parts = app._confidence_by_component(d, daily, trades)
    assert parts["tercile"].to_list() == ["low", "high"] and parts["feature"].to_list() == ["|z|", ""]


def test_a_group_of_like_trades_scores_the_sharpe_of_all_of_them_whatever_its_size(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    days = pd.bdate_range("2020-01-01", periods=200)
    # 20 trades of 5 days each, 10 days apart, every one marking +1, -0.5, +2, 0, +1; flat days between
    pattern = [1.0, -0.5, 2.0, 0.0, 1.0]
    daily = [pattern[i % 10] if i % 10 < 5 else 0.0 for i in range(200)]
    trades = pl.DataFrame({"entry_date": [days[i].date() for i in range(0, 200, 10)],
                           "exit_date": [days[i + 4].date() for i in range(0, 200, 10)], "pnl_bps": [3.5] * 20})
    equity = pl.DataFrame({"ts": [d.date() for d in days], "pnl_bps": daily})
    d, marks = app._scored_days(equity, trades)
    every = app._performance(d, marks, trades, 70.0)["sharpe"]
    three = app._performance(d, marks, trades.head(3), 70.0)["sharpe"]
    # all trades: the strategy's own Sharpe, flat days included
    assert every == pytest.approx(np.mean(daily) / np.std(daily) * np.sqrt(252))
    # three of them: the same days, 0 outside those three trades
    only = np.where(np.arange(200) < 30, daily, 0.0)
    assert three == pytest.approx(only.mean() / only.std() * np.sqrt(252)) and three < every


def test_exit_reasons_carry_the_sharpe_of_each_reasons_trades(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    days = pd.bdate_range("2020-01-01", periods=100)
    trades = pl.DataFrame({"entry_date": [days[i].date() for i in (0, 20, 40)],
                           "exit_date": [days[i].date() for i in (5, 25, 45)], "pnl_bps": [2.0, 3.0, -1.0],
                           "exit_reason": ["revert", "revert", "half_life"], "bars_held": [5, 5, 5]})
    equity = pl.DataFrame({"ts": [d.date() for d in days],
                           "pnl_bps": [0.1 * ((i % 3) - 1) + 0.05 for i in range(100)]})
    reasons = app._exit_reasons(equity, trades)
    assert reasons["reason"].to_list() == ["all", "revert", "half_life"]
    d, daily = app._scored_days(equity, trades)
    assert reasons["sharpe"][1] == pytest.approx(app._performance(d, daily, trades.head(2), 4.0)["sharpe"])


def test_regime_table_splits_trades_by_the_state_on_their_entry_day(monkeypatch, tmp_path):
    app = _load_app_module(monkeypatch, tmp_path)
    days = pd.bdate_range("2020-01-01", periods=100)
    # every regime "low" side for the first half, "high" side after; today: high
    sides = {"policy": ("cutting", "hiking"), "vol": ("low vol", "high vol"), "implied": ("low vol", "high vol"),
             "oil": ("none / inverse", "trades with oil"), "inflation": ("low inflation", "high inflation")}
    states = pl.DataFrame({"ts": [d.date() for d in days],
                           **{f"regime_{k}": [lo] * 50 + [hi] * 50 for k, (lo, hi) in sides.items()}})
    # implied vol's data starts late (day 60): only the last trade falls in its span
    states = states.with_columns(pl.when(pl.int_range(pl.len()) >= 60).then(pl.col("regime_implied")))
    trades = pl.DataFrame({"entry_date": [days[i].date() for i in (5, 20, 70)],
                           "exit_date": [days[i].date() for i in (8, 25, 75)], "pnl_bps": [1.0, 2.0, -4.0]})
    equity = pl.DataFrame({"ts": [d.date() for d in days], "pnl_bps": [0.1 * ((i % 3) - 1) for i in range(100)]})
    d, daily = app._scored_days(equity, trades)
    table = app._by_regime(d, daily, trades, states)
    policy = table.head(3)
    assert policy["regime"].to_list() == ["Policy cycle", "fed: 6m done + 6m priced", ""]
    assert policy["state"].to_list() == ["all", "cutting", "hiking"] and policy["now"].to_list() == ["", "", "●"]
    assert policy["range"].to_list() == ["", "< −25bp", "≥ +25bp"]
    assert policy["trades"].to_list() == [3, 2, 1] and policy["total_pnl"].to_list() == [-1.0, 3.0, -4.0]
    assert policy["data_from"][0] == "2020-01-01"
    implied = table.filter(pl.col("regime").str.starts_with("Implied"))
    assert implied["data_from"][0] == str(days[60].date()) and implied["trades"][0] == 1
    assert implied["share_of_pnl"][0] == 1.0  # of its own span's P&L, not the whole history's
    assert policy["time"].to_list() == [1.0, 0.5, 0.5]  # of all days, signal on or not


def test_setting_rows_one_short_pair_per_setting():
    import json

    from dashboard.params import setting_rows

    row = {
        "entry_signal": "residual",
        "beta_lb": 90,
        "ou_lb": None,
        "entry_threshold": 19.0,
        "exit_style": "revert_frac",
        "exit_param": 1.0,
        "stop_loss_bps": 25.0,
        "gate": "('beta_cv', 'tails_25_75')",
    }

    rows = dict(setting_rows(row))
    assert rows["exit"] == "revert 100%"
    assert rows["loss stop"] == "25bp"
    assert rows["gate"] == "beta_cv · tails_25_75 · expanding"

    setup = {"lookback": 63, "hedge_lb": 189, "basis": "portfolio", "scale": "raw", "entry": 4, "revert": 0.5,
             "hl_mult": 1, "max_hold": 40, "stop": 1, "pnl_stop": 7.5, "sizing": "exp_sharpe",
             "fill": "same", "rearm": "mean"}
    oven = setting_rows({"kind": "oven", "oven_setup": json.dumps(setup)})
    assert dict(oven)["entry"] == "raw > 4bps" and dict(oven)["loss stop"] == "7.5bp"
    assert all(len(value) <= 25 for _, value in oven)  # short enough to stack on a phone


def test_gate_chart_renders_png():
    dates = pl.date_range(
        pd.Timestamp("2025-01-01"),
        pd.Timestamp("2026-03-01"),
        interval="1d",
        eager=True,
    )
    n = len(dates)
    data = pl.DataFrame({"ts": dates})
    sig = pl.DataFrame(
        {
            "gate_percentile": [i / (n - 1) for i in range(n)],
            "gate_allow": [i / (n - 1) >= 0.75 for i in range(n)],
        }
    )

    encoded = gate_chart(
        data,
        sig,
        ("beta_cv", "tails_25_75"),
        window_bars=252,
    )

    assert encoded is not None
    assert base64.b64decode(encoded).startswith(b"\x89PNG\r\n\x1a\n")


def test_gate_chart_colors_only_adjacent_segments(monkeypatch):
    dates = pl.date_range(
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-04"),
        interval="1d",
        eager=True,
    )
    data = pl.DataFrame({"ts": dates})
    sig = pl.DataFrame(
        {
            "gate_percentile": [0.4, 0.6, 0.4, 0.6],
            "gate_allow": [True, False, True, False],
        }
    )
    captured = {}

    def capture_render(self, frame, render_fn, title=None, **_kwargs):
        fig, ax = plt.subplots()
        render_fn(fig, ax, frame.index.min(), frame.index.max())
        collections = [
            collection
            for collection in ax.collections
            if isinstance(collection, LineCollection)
        ]
        captured["segments"] = collections[0].get_segments()
        captured["colors"] = collections[0].get_colors()
        plt.close(fig)
        return "captured"

    monkeypatch.setattr(charts._PngViz, "_make_time_nav", capture_render)
    assert gate_chart(data, sig, ("x", "below_50"), window_bars=None) == "captured"

    assert len(captured["segments"]) == 3
    assert [segment[:, 1].tolist() for segment in captured["segments"]] == [
        [40.0, 60.0],
        [60.0, 40.0],
        [40.0, 60.0],
    ]
    assert len(captured["colors"]) == 3
    assert captured["colors"][0].tolist() == captured["colors"][2].tolist()
    assert captured["colors"][0].tolist() != captured["colors"][1].tolist()


def test_pnl_chart_renders_exact_cumulative_curve():
    dates = pl.date_range(
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-03-01"),
        interval="1d",
        eager=True,
    )
    pnl = [1.0 if i % 3 else -0.5 for i in range(len(dates))]
    equity = pl.DataFrame({"ts": dates, "pnl_bps": pnl}).with_columns(
        pl.col("pnl_bps").cum_sum().alias("cumulative_pnl")
    )

    encoded = pnl_chart(equity, window_bars=30)
    visible = _window_pnl_frame(equity, window_bars=30)

    assert base64.b64decode(encoded).startswith(b"\x89PNG\r\n\x1a\n")
    assert visible["cumulative_pnl"].iloc[0] == 0.0
    assert visible["cumulative_pnl"].iloc[-1] == (
        equity["cumulative_pnl"][-1] - equity["cumulative_pnl"][-30]
    )


def test_return_distribution_chart_renders_closed_trade_returns():
    trades = pl.DataFrame({"pnl_bps": [-8.0, -1.0, 0.5, 3.0, 7.5]})

    encoded = return_distribution_chart(trades)
    empty_encoded = return_distribution_chart(pl.DataFrame({"pnl_bps": []}))

    assert base64.b64decode(encoded).startswith(b"\x89PNG\r\n\x1a\n")
    assert base64.b64decode(empty_encoded).startswith(b"\x89PNG\r\n\x1a\n")


def test_input_chart_renders_the_strategy_feature_series():
    dates = pl.date_range(
        pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-15"),
        interval="1d", eager=True,
    )
    data = pl.DataFrame({"ts": dates, "input_x": range(len(dates))})

    encoded = input_chart(data, "input_x", window_bars=21)

    assert base64.b64decode(encoded).startswith(b"\x89PNG\r\n\x1a\n")


def test_a_card_with_no_data_yet_has_everything_its_ref_callback_needs(monkeypatch, tmp_path):
    """A just-promoted signal's card is drawn before its first pull. The browser drops a
    callback whose components aren't all on the page, which left its Ref button dead."""
    app = _load_app_module(monkeypatch, tmp_path)
    empty = [html_ids["type"] for html_ids in _component_ids(app._trade_table_section([], 0, None, "new"))
             if isinstance(html_ids, dict)]
    assert {"trade-table", "trades-status", "snap"} <= set(empty)

    monkeypatch.setattr(app, "_card_sections", lambda *_a, **_k: (None, None, None, None, None))
    monkeypatch.setattr(app, "_display_name", lambda _row: "new")
    card = {i["type"] for i in _component_ids(app._card({"signal_id": "new", "module": "new"})) if isinstance(i, dict)}
    needs = {"ref", "snap", "window", "snap-range", "trades-page", "trades-data", "trade-table", "trades-status",
             "card-summary", "card-charts", "card-months", "card-extra", *(f"window-{k}" for k in app.WINDOW_PRESETS)}
    assert needs <= card
