"""Pulls fresh data and runs the live analysis for a promoted signal.

Two distinct actions map to the dashboard's two buttons:

    pull_data(signal_id)   fresh Strategy.load_data(), cached per module.
                            No ledger write -- just refreshes the inputs.
    run_analysis(signal_id) Strategy.compute() on the cached data, checked
                            against the promoted entry threshold, ONE row
                            appended to the signal ledger.

compute_signal() is the shared, non-logging core both the dashboard's
chart rendering and run_analysis() use -- rendering a card must not itself
be an auditable event, only an explicit "re-run analysis" click is.
"""

from __future__ import annotations

import datetime as dt
import os
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl

from utils.market_data import last_updated, last_updated_by_ticker

from .ledger import SignalLedger
from .params import params_from_row
from .registry import LiveRegistry, load_strategy


def _store_dir() -> Path:
    return Path(
        os.getenv("VIEWS_STORE_DIR", str(Path(__file__).resolve().parents[1] / "store"))
    )


def _data_cache_path(name: str) -> Path:
    return _store_dir() / "live_data" / f"{name}.parquet"


def _f(value):
    return float(value) if value is not None else None


def _resolve(signal_id: str):
    """Return (registry row, strategy), accepting a base module for legacy use. An oven
    signal (kind "oven") is served by oven.live.OvenStrategy, oven's own engine."""
    row = LiveRegistry().get(signal_id)
    if row is not None and row.get("kind") == "oven":
        from oven.live import OvenStrategy

        return row, OvenStrategy(row)
    module = row["module"] if row is not None else signal_id
    return row, load_strategy(module)


def pull_data(signal_id: str) -> dict:
    """Fresh Strategy.load_data(), cached to store/live_data/<name>.parquet."""
    _, strategy = _resolve(signal_id)
    data = strategy.model_frame(strategy.load_data())
    cache_path = _data_cache_path(strategy.name)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data.write_parquet(cache_path)
    _freshness_cache.clear()  # a pull is exactly when freshness changes
    regime_states(refresh=True)  # the regimes' states up to the same day
    return {
        "data": data,
        "pulled_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "data_asof": data["ts"][-1],
    }


def cached_data(signal_id: str) -> pl.DataFrame | None:
    _, strategy = _resolve(signal_id)
    cache_path = _data_cache_path(strategy.name)
    if not cache_path.exists():
        return None
    return pl.read_parquet(cache_path)


def cache_written_at(signal_id: str) -> dt.datetime | None:
    """When this signal's data cache was last pulled, or None if never.

    The parquet's mtime is the pull time -- pull_data() is the only writer --
    so this needs no bookkeeping of its own. Callers compare it against the
    database's own write clock to tell whether a re-pull is owed.
    """
    _, strategy = _resolve(signal_id)
    cache_path = _data_cache_path(strategy.name)
    if not cache_path.exists():
        return None
    return dt.datetime.fromtimestamp(cache_path.stat().st_mtime, dt.timezone.utc)


FRESHNESS_TTL_SECONDS = 60.0
_freshness_cache: dict[tuple[str, ...], tuple[float, dict | None]] = {}


def db_freshness(signal_id: str) -> dict | None:
    """Newest bar and write time in md.index_eod for this signal's tickers.

    Cached per ticker set for FRESHNESS_TTL_SECONDS: one overview render asks
    this once per signal plus once per target, and the round trip costs far
    more than the query. pull_data() clears the cache, so a Ref always shows
    the state it just pulled.

    Returns None when the database is unreachable: the dashboard renders off
    cached parquet by design and must keep working when the DB is down, so a
    freshness readout is never allowed to break a card -- or to delay one.
    Hence wake=False: waking a slept WSL and waiting out a WAL replay takes
    far longer than a page render may block, and the answer is only a
    decoration on data already in hand.
    """
    _, strategy = _resolve(signal_id)
    key = tuple(sorted(strategy.tickers.values()))
    cached = _freshness_cache.get(key)
    now = time.monotonic()
    if cached is not None and now - cached[0] < FRESHNESS_TTL_SECONDS:
        return cached[1]
    try:
        fresh = last_updated(strategy.tickers, wake=False)
    except Exception:
        fresh = None
    _freshness_cache[key] = (now, fresh)
    return fresh


_regimes: pl.DataFrame | None = None


def regime_states(refresh: bool = False) -> pl.DataFrame | None:
    """The research app's macro regimes (research.regimes) as daily states: ts plus, per
    regime, regime_<name> (its state), regime_<name>_value (the series it is read
    off) and, for the ranked vols, regime_<name>_pct (that value's percentile) -- all
    causal, carried over days a regime's inputs did not print, null before its data
    starts. Built from the database once and cached to store/live_data/regimes.parquet,
    so page loads never touch the database; a Ref (pull_data) rebuilds it. None if it
    was never built and cannot be now."""
    global _regimes
    from research.regimes import HISTORY_START, REGIMES, RegimeParams, load_inputs, regime_column

    path = _store_dir() / "live_data" / "regimes.parquet"
    wanted = [f"{regime_column(name)}_value" for name in REGIMES]
    if not refresh:
        if _regimes is not None:
            return _regimes
        if path.exists():
            cached = pl.read_parquet(path)
            if all(c in cached.columns for c in wanted):  # else an older cache: rebuild below
                _regimes = cached
                return _regimes
    try:
        inputs = load_inputs(HISTORY_START)
    except Exception:
        return _regimes
    frame = None
    for name, spec in REGIMES.items():
        col = regime_column(name)
        built = spec["build"](inputs, RegimeParams())
        states = built.select(pl.col("ts").cast(pl.Date), pl.col("state").alias(col),
                              pl.col("value").cast(pl.Float64).alias(f"{col}_value"),
                              *([pl.col("percentile").alias(f"{col}_pct")] if "percentile" in built.columns else []))
        frame = states if frame is None else frame.join(states, on="ts", how="full", coalesce=True)
    frame = frame.sort("ts").with_columns(pl.exclude("ts").forward_fill())
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    _regimes = frame
    return frame


def prime_freshness(signal_ids: list[str]) -> None:
    """Fill db_freshness's cache for every signal from ONE query: a page lists many
    signals, and one round trip each to the database cost seconds on every load.
    Ticker sets already fresh in the cache are left alone; if the database is
    unreachable they are cached as None, as db_freshness would."""
    now = time.monotonic()
    keys = set()
    for signal_id in signal_ids:
        _, strategy = _resolve(signal_id)
        key = tuple(sorted(strategy.tickers.values()))
        cached = _freshness_cache.get(key)
        if cached is None or now - cached[0] >= FRESHNESS_TTL_SECONDS:
            keys.add(key)
    if not keys:
        return
    try:
        per_ticker = last_updated_by_ticker({t for key in keys for t in key}, wake=False)
    except Exception:
        per_ticker = None
    for key in keys:
        rows = None if per_ticker is None else per_ticker[per_ticker["ticker"].isin(key)]
        fresh = (None if rows is None or rows.empty or rows["last_ts"].isna().all()
                 else {"last_ts": rows["last_ts"].max(), "last_written": rows["last_written"].max()})
        _freshness_cache[key] = (now, fresh)


_analysis_cache: dict[str, tuple[tuple, dict]] = {}
_analysis_lock = threading.Lock()


def analysis(signal_id: str) -> dict:
    """compute_signal, trade_history, live_read and exit_status for one signal -- {state,
    trades, open_entry, live, exits} -- computed once and reused until the signal's cached data is
    rewritten (a Ref pulls it) or its registry row changes. The overview and the
    Deep Dive both read a signal on every page load; this is what keeps them from
    each recomputing it. Raises RuntimeError as compute_signal does."""
    row, strategy = _resolve(signal_id)
    cache_path = _data_cache_path(strategy.name)
    key = (repr(sorted((row or {}).items())), cache_path.stat().st_mtime_ns if cache_path.exists() else None)
    with _analysis_lock:
        cached = _analysis_cache.get(signal_id)
        if cached is not None and cached[0] == key:
            return cached[1]
        state = compute_signal(signal_id)
        trades, open_entry = trade_history(signal_id, state)
        try:
            live = live_read(state, trades, open_entry)
        except (KeyError, AttributeError):  # a signal whose state lacks what the live read needs
            live = None
        try:
            exits = exit_status(state, open_entry)
        except (KeyError, AttributeError):  # as above: a state without what the exit read needs
            exits = []
        out = dict(state=state, trades=trades, open_entry=open_entry, live=live, exits=exits)
        _analysis_cache[signal_id] = (key, out)
        return out


def compute_signal(signal_id: str) -> dict:
    """Recompute the promoted signal on cached data. No ledger write --
    used to render charts on every card refresh, not just on demand."""
    row, strategy = _resolve(signal_id)
    if row is None:
        raise RuntimeError(
            f"{signal_id}: not promoted -- run dashboard.registry --promote first"
        )
    data = cached_data(signal_id)
    if data is None:
        raise RuntimeError(
            f"{signal_id}: no market data cached yet -- click Ref to pull it"
        )
    params = params_from_row(row)

    sig = strategy.compute(data, params=params)
    last = sig.tail(1).to_dicts()[0]
    threshold = params["entry_threshold"]
    reading = last.get("signal")

    fired = "flat"
    if reading is not None:
        if reading <= -threshold:
            fired = "long"
        elif reading >= threshold:
            fired = "short"
    if fired != "flat" and last.get("gate_allow") is False:
        fired = "flat (gated)"

    return {
        "signal_id": row["signal_id"],
        "registry_row": row,
        "strategy": strategy,
        "data": data,
        "signal_frame": sig,
        "params": params,
        "last": last,
        "fired": fired,
        "data_asof": data["ts"][-1],
    }


def trade_history(signal_id: str, state: dict | None = None) -> tuple[pl.DataFrame, dict | None]:
    """Re-run the exact promoted pipeline against cached data to recover the
    closed trade log -- always derived from the same `data` the charts
    render, so markers/table can never disagree with the chart. Costs one
    full Engine.run() (a Python loop over cached history) per call; not
    cached. The exact daily equity curve is attached to ``state`` for the
    dashboard PnL chart. Returns (closed_trades, open_entry) -- open_entry
    describes the live position if the promoted config is currently in a
    trade (else None).
    """
    from backtest.legacy import BacktestConfig, Engine, trade_log

    state = state or compute_signal(signal_id)
    strategy, data, params = state["strategy"], state["data"], state["params"]
    if hasattr(strategy, "history"):  # an oven signal walks its own engine
        log, open_entry, state["equity_curve"] = strategy.history(data)
        return log, open_entry

    engine = Engine(BacktestConfig(transaction_cost_bps=strategy.transaction_cost_bps))
    result = engine.add_signal(strategy.make_pipeline(params)).run(data)
    state["equity_curve"] = result.equity_curve

    log = trade_log(result.closed_trades)
    if not log.is_empty():
        direction_sign = pl.when(pl.col("direction") == "long").then(1).otherwise(-1)
        log = log.with_columns(
            (pl.col("entry_level") - pl.col("entry_resid") + pl.col("entry_ou_mean"))
            .alias("target_lvl"),
            (direction_sign * (pl.col("entry_ou_mean") - pl.col("entry_resid")))
            .alias("expected_return_bps"),
        ).sort("exit_date", descending=True)

    open_entry = None
    if result.open_trades:  # max_positions=1 by default -- at most one
        pos = result.open_trades[0]
        current_level = float(data[strategy.target][-1])
        direction_sign = 1 if pos.direction == 1 else -1
        entry_resid = pos.entry_extras.get("resid")
        entry_ou_mean = pos.entry_extras.get("ou_mean")
        target_lvl = expected_return_bps = None
        if entry_resid is not None and entry_ou_mean is not None:
            target_lvl = pos.entry_level - entry_resid + entry_ou_mean
            expected_return_bps = direction_sign * (entry_ou_mean - entry_resid)
        open_entry = {
            "date": pos.entry_date,
            "level": pos.entry_level,
            "direction": "long" if pos.direction == 1 else "short",
            "entry_date": pos.entry_date,
            "exit_date": None,
            "entry_level": pos.entry_level,
            "exit_level": current_level,
            "target_lvl": target_lvl,
            "expected_return_bps": expected_return_bps,
            "pnl_bps": pos.unrealized_pnl(current_level),
            "entry_half_life": pos.entry_extras.get("half_life"),
            "bars_held": pos.bars_held,
            "exit_reason": "active",
            # what exit_status measures the trade's exits from
            "entry_signal": pos.entry_signal,
            "time_stop_bars": pos.dynamic_time_stop,
        }

    return log, open_entry


def _exit_rule(rule: str, now: str, exits_at: str, progress: float) -> dict:
    """One exit rule of an open trade: where it stands, where it fires, and how far
    along it is (0 at entry, 1 when it fires; below 0 if it has moved away)."""
    return dict(rule=rule, now=now, exits_at=exits_at, progress=float(progress))


def _toward(start: float, now: float, end: float) -> float:
    """How far ``now`` has come from ``start`` to ``end``, as a share of the way."""
    return (now - start) / (end - start) if end != start else 1.0


def exit_status(state: dict, open_entry: dict | None) -> list[dict]:
    """How close the open trade is to each of its exit rules, read with the rules the
    engine that walked it applies: [{rule, now, exits_at, progress}], empty when flat.

    A book signal exits on its signal (inside a band, or after a share of the entry
    signal has reverted), on a time stop at a multiple of the entry half-life, and on
    the hard stop loss. An oven signal's model is frozen at entry: it exits when the
    frozen residual has recovered its target share, widens to its stop, loses its
    stop-loss in P&L, or runs out of bars -- read off the exact walk's open trade."""
    if open_entry is None:
        return []
    strategy, data, params = state["strategy"], state["data"], state["params"]
    pnl = float(open_entry["pnl_bps"])
    rules = []
    if hasattr(strategy, "history"):  # oven: the exact walk's own open trade
        from backtest import engine as core
        from oven.engine import setup_model

        setup = strategy.setup
        model, config, hedge, gate = setup_model(strategy.model_frame(data), strategy.target, setup,
                                                 strategy.gate_edges)
        trades, _ = core.walk_exact(model, config, hedge=hedge, cost=strategy.cost, gate=gate)
        if not trades or trades[-1]["reason"] != "open":
            return []
        pos = trades[-1]
        m = {k: np.asarray(model[k], dtype=float) for k in ("y", "x", "alpha", "beta", "center", "sigma", "half_life")}
        y, x, d, last = m["y"], m["x"], pos["decided"], len(m["y"]) - 1

        def frozen(t: int) -> float:  # the entry-day model's residual, as walk_exact holds it
            return float(y[t] - m["alpha"][d] - m["beta"][d] * x[t] - m["center"][d])

        sign0 = 1.0 if frozen(d) > 0 else -1.0
        r0, now = abs(frozen(d)), sign0 * frozen(last)  # positive on the entry's side
        if setup["revert"] > 0:
            goal = (1.0 - setup["revert"]) * r0
            rules.append(_exit_rule(f"revert {setup['revert']:.0%}", f"resid {now:.2f}bp (entry {r0:.2f})",
                                    f"{goal:.2f}bp", _toward(r0, now, goal)))
        if setup["stop"] > 0:
            limit = r0 + setup["stop"] * float(m["sigma"][d])
            rules.append(_exit_rule(f"stop {setup['stop']:g}σ wider", f"resid {now:.2f}bp (entry {r0:.2f})",
                                    f"{limit:.2f}bp", _toward(r0, now, limit)))
        if setup.get("pnl_stop"):  # on the unsized trade, as the walk checks it
            f0 = pos["entry_fill"]
            pnl = float(pos["side"] * ((y[last] - y[f0]) - pos["hedge_ratio"] * (x[last] - x[f0])))
            rules.append(_exit_rule("stop loss", f"P&L {pnl:+.1f}bp", f"{-setup['pnl_stop']:+.1f}bp",
                                    -pnl / setup["pnl_stop"]))
        bars, timeout = core.horizon(int(setup["max_hold"]), float(setup["hl_mult"]), float(m["half_life"][d]))
        label = "time: half-life" if core.EXIT_REASONS[timeout] == "half_life" else "time: max hold"
        rules.append(_exit_rule(label, f"day {last - d}", f"day {bars}", (last - d) / bars))
        return rules

    units = "bps" if params["entry_signal"] == "residual" else "z"
    side = 1.0 if open_entry["direction"] == "long" else -1.0  # a long entered on a negative signal
    signal, entry = _num(state["last"].get("signal")), _num(open_entry.get("entry_signal"))
    style, param = params["exit_style"], float(params["exit_param"])
    if style in ("band", "revert_frac") and signal == signal and entry == entry:
        # the signal's distance from zero on the entry's side: it exits once that is small enough
        out_now, out_entry = -side * signal, -side * entry
        out_exit = param if style == "band" else out_entry * (1.0 - param)
        name = f"band {param:g}{units}" if style == "band" else f"revert {param:.0%}"
        rules.append(_exit_rule(name, f"signal {signal:+.2f}{units} (entry {entry:+.2f})",
                                f"{-side * out_exit:+.2f}{units}", _toward(out_entry, out_now, out_exit)))
    stop_bars = open_entry.get("time_stop_bars")
    if stop_bars:
        rules.append(_exit_rule("time: half-life", f"day {open_entry['bars_held']}", f"day {int(stop_bars)}",
                                open_entry["bars_held"] / stop_bars))
    if params.get("stop_loss_bps"):
        stop = float(params["stop_loss_bps"])
        rules.append(_exit_rule("stop loss", f"P&L {pnl:+.1f}bp", f"{-stop:+.1f}bp", -pnl / stop))
    return rules


def exit_plan(state: dict, live: dict | None) -> list[dict]:
    """The exits an entry at today's reading would carry, with the rules the engine applies:
    [{rule, exits_at}]. An oven signal's model freezes at entry, so each level is today's: the
    residual recovering its target share, widening to its stop, the P&L stop, and the time
    stop in days (a multiple of today's half-life, or the max hold). A book signal's are its
    signal exit, time stop and stop loss."""
    live, params = live or {}, state["params"]
    rules = []
    if hasattr(state["strategy"], "history"):  # oven
        from backtest import engine as core

        setup = state["strategy"].setup
        resid, z, half_life = live.get("resid"), live.get("z"), live.get("half_life")
        r0 = abs(float(resid)) if resid is not None and resid == resid else None
        if setup["revert"] > 0:
            at = f"resid {(1.0 - setup['revert']) * r0:.2f}bp (now {r0:.2f})" if r0 is not None else "—"
            rules.append(dict(rule=f"revert {setup['revert']:.0%}", exits_at=at))
        if setup["stop"] > 0:
            sigma = abs(float(resid) / float(z)) if r0 is not None and z else None
            at = f"resid {r0 + setup['stop'] * sigma:.2f}bp" if sigma else "—"
            rules.append(dict(rule=f"stop {setup['stop']:g}σ wider", exits_at=at))
        if setup.get("pnl_stop"):
            rules.append(dict(rule="stop loss", exits_at=f"P&L {-setup['pnl_stop']:+.1f}bp"))
        if half_life is not None and half_life == half_life:
            bars, timeout = core.horizon(int(setup["max_hold"]), float(setup["hl_mult"]), float(half_life))
            label = "time: half-life" if core.EXIT_REASONS[timeout] == "half_life" else "time: max hold"
            rules.append(dict(rule=label, exits_at=f"day {bars}"))
        return rules
    units = "bps" if params["entry_signal"] == "residual" else "z"
    style, param = params["exit_style"], float(params["exit_param"])
    signal = _num((state.get("last") or {}).get("signal"))
    if style == "band":
        rules.append(dict(rule=f"band {param:g}{units}", exits_at=f"signal inside ±{param:g}{units}"))
    elif style == "revert_frac":
        at = f"signal {signal * (1.0 - param):+.2f}{units} (now {signal:+.2f})" if signal == signal else "—"
        rules.append(dict(rule=f"revert {param:.0%}", exits_at=at))
    else:
        rules.append(dict(rule=f"{style} {param:g}", exits_at="—"))
    time_stop = (state.get("last") or {}).get("time_stop")
    if time_stop:
        rules.append(dict(rule="time: half-life", exits_at=f"day {int(time_stop)}"))
    if params.get("stop_loss_bps"):
        rules.append(dict(rule="stop loss", exits_at=f"P&L {-float(params['stop_loss_bps']):+.1f}bp"))
    return rules


# entry-state features confidence reads, per kind of signal: trade-log column -> label.
# Chosen for a reason, not mined: fast reversion, a big dislocation and a fit that
# holds are what should make a fade pay.
OVEN_CONFIDENCE = {"entry_half_life": "half-life", "abs_z": "|z|", "r2": "fit r²", "abs_drift": "|β drift|"}
BOOK_CONFIDENCE = {"entry_half_life": "half-life", "abs_signal": "|signal|"}


def _num(value) -> float:
    return float(value) if value is not None else float("nan")


def live_read(state: dict, trades: pl.DataFrame, open_entry: dict | None) -> dict:
    """The signal today, beyond its reading: the target level and the model's fair value
    for it, the residual and z, half-life, what an entry now would be expected to make
    (and how long it should take, for oven signals), and walk-forward confidence --
    for an entry today and for every closed trade at its own entry (``trades``,
    with conf columns added). One function for the Deep Dive page and the ledger,
    so what is shown is what is logged."""
    from stats import confidence_now, walk_forward_confidence

    strategy, data, last = state["strategy"], state["data"], state["last"]
    level = _num(data[strategy.target][-1])
    resid, z, half_life = _num(last.get("resid")), _num(last.get("ou_z")), _num(last.get("half_life"))
    out = dict(level=level, resid=resid, z=z, half_life=half_life, exp_return=float("nan"),
               exp_bars=float("nan"), bps_per_day=float("nan"), exp_risk=float("nan"))
    if hasattr(strategy, "history"):  # oven: the walk's own expectation arithmetic
        from oven import engine

        vol = data["port_vol60" if engine.hedgeable(strategy.feature) else "target_vol60"][-1]
        out.update(engine.expected_now(resid, half_life, _num(vol), strategy.setup, strategy.cost))
        out["fair"] = level - resid
        labels = OVEN_CONFIDENCE
        now = {"entry_half_life": half_life, "abs_z": abs(z), "r2": _num(data["r2"][-1]),
               "abs_drift": abs(_num(data["beta_drift20"][-1]))}
    else:  # a book signal reverts toward its OU mean
        ou_mean = _num(last.get("ou_mean"))
        out["fair"] = level - resid + (ou_mean if ou_mean == ou_mean else 0.0)
        if ou_mean == ou_mean and resid == resid:
            out["exp_return"] = abs(ou_mean - resid) - float(getattr(strategy, "transaction_cost_bps", 0.0))
        labels = BOOK_CONFIDENCE
        now = {"entry_half_life": half_life, "abs_signal": abs(_num(last.get("signal")))}
        if trades is not None and not trades.is_empty() and "entry_signal" in trades.columns:
            trades = trades.with_columns(pl.col("entry_signal").abs().alias("abs_signal"))
    usable = trades is not None and not trades.is_empty() and all(c in trades.columns for c in labels)
    if usable:
        trades = walk_forward_confidence(trades, labels, entry="entry_date", exit="exit_date", pnl="pnl_bps")
        out["confidence"] = confidence_now(trades, now, labels, pnl="pnl_bps")
    else:
        out["confidence"] = dict(score=None, label="—", drivers="", n_past=0)
    out["trades"] = trades
    out["held"] = open_entry
    return out


def verify(signal_id: str) -> dict:
    """Hold a promoted signal's backtest to the exact walk: its trades and statistics
    from backtest.engine's fast walk against walk_exact's, bar by bar, on the cached
    data. {"status": "match" | "MISMATCH" | why it can't be checked, ...}."""
    from backtest import engine as core

    row, strategy = _resolve(signal_id)
    if row is None or not hasattr(strategy, "setup"):
        return {"status": "not on backtest.engine yet (book signals move in phase 3)"}
    data = cached_data(signal_id)
    if data is None:
        return {"status": "no cached data -- click Ref on the dashboard first"}
    from oven.engine import setup_model

    model, config, hedge, gate = setup_model(strategy.model_frame(data), strategy.target, strategy.setup,
                                             strategy.gate_edges)
    gates = None if gate is None else gate[None, :]
    fast, stats = core.walk(model, core.configs_frame(config), hedge=hedge, cost=strategy.cost, gates=gates)
    exact, marks = core.walk_exact(model, config, hedge=hedge, cost=strategy.cost, gate=gate)
    s = model["signal_z" if config.get("scale", "z") == "z" else "signal_raw"]
    start = 1 + int(np.argmax(np.isfinite(s[1:])))
    want = core.exact_stats(exact, marks, start)
    reasons = [core.EXIT_REASONS.index(t["reason"]) if c == "reason" else t[c]
               for t in exact for c in core.TRADE_COLS[1:]]
    trades_match = len(fast) == len(exact) and np.allclose(fast[:, 1:].ravel(), reasons, rtol=1e-9, atol=1e-9)
    stats_match = np.allclose(stats[0], [want[k] for k in core.STATS], rtol=1e-9, atol=1e-9, equal_nan=True)
    return {"status": "match" if trades_match and stats_match else "MISMATCH", "trades": len(exact),
            "fast_trades": len(fast), "trades_match": trades_match, "stats_match": stats_match}


def run_analysis(signal_id: str) -> dict:
    """compute_signal() plus one auditable row appended to the ledger."""
    state = compute_signal(signal_id)
    last, params = state["last"], state["params"]

    entry = {
        "signal_id": state["signal_id"],
        "module": state["registry_row"]["module"],
        "variant": state["registry_row"].get("variant"),
        "name": state["strategy"].name,
        "run_ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "data_asof_ts": str(state["data_asof"]),
        "level": _f(state["data"][state["strategy"].target][-1]),
        "signal": _f(last.get("signal")),
        "resid": _f(last.get("resid")),
        "ou_z": _f(last.get("ou_z")),
        "beta": _f(last.get("beta")),
        "r2": _f(last.get("r2")),
        "half_life": _f(last.get("half_life")),
        "entry_signal": params["entry_signal"],
        "entry_threshold": _f(params["entry_threshold"]),
        "gate_value": _f(last.get("gate_value")),
        "gate_percentile": _f(last.get("gate_percentile")),
        "gate_allow": last.get("gate_allow"),
        "fired": state["fired"],
    }
    # what the Deep Dive shows, logged with the reading: fair value, what an entry now
    # expects, confidence and its drivers, and the open position
    trades, held = trade_history(signal_id, state)
    live = live_read(state, trades, held)
    entry.update({
        "fair": _f(live["fair"]),
        "expected_return_bps": _f(live["exp_return"]),
        "expected_bars": _f(live["exp_bars"]),
        "confidence": live["confidence"]["label"],
        "confidence_score": _f(live["confidence"]["score"]),
        "confidence_drivers": live["confidence"]["drivers"],
        "position": held["direction"] if held else "flat",
        "position_entry_date": str(held["entry_date"]) if held else None,
        "position_pnl_bps": _f(held["pnl_bps"]) if held else None,
        "position_expected_return_bps": _f(held.get("expected_return_bps")) if held else None,
    })
    if hasattr(state["strategy"], "history"):
        entry["oven_setup"] = state["registry_row"].get("oven_setup")
    SignalLedger().log(entry)
    return {**state, "ledger_entry": entry}
