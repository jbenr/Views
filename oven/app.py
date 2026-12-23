"""Oven app: bake one target against a boatload of inputs, then hunt for the setups
whose trades pay -- and pay consistently.

    python -m oven                              # http://127.0.0.1:8054
    python -m oven --host raptor --port 8054

Built from the research app's and the dashboard's own parts -- tabs, controls,
house tables, the logo loader, progress log and PNG charts -- so it looks and
reads the same. Two tabs:

  Bake     choose a target, inputs and grid; Bake runs as a background job
           (research.jobs), so a reload doesn't lose it. Every bake is saved
           under oven/data/.
  Results  three paged boards, each opened by an Inspect click on the one
           above: the inputs (each input's best setup), that input's setups,
           and one setup laid out as the dashboard's Dig card -- stats, chart
           window + Copy, the charts, the paged trade table with Snap chart
           to view above the monthly P&L heatmap, the regression scatters --
           followed by trade mechanics (exit reasons), multi-resolution and the
           Oven's own diagnostics (lookback x entry, years, entry state, P&L
           correlation with other inputs' best setups).

Every long table pages: header clicks sort ALL its rows on the server (click
again to flip) and the page buttons step through them.

Each trade holds the portfolio y hedged by x (the changes beta, frozen at
entry); an input that isn't tradable trades y alone. The engine is
oven.engine; this module only lays it out.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

from dashboard.charts import (WINDOW_PRESETS, chart_image, dual_theme_charts, input_chart, level_chart, pnl_chart,
                              return_distribution_chart, series_chart, signal_chart)
from oven import engine
from research import jobs
from research.app import (FEATURE_GROUPS, FEATURE_LABELS, INPUT, TARGET_OPTIONS,
                          _diverging, btn_style, field, heading, info, loading_panel, note, pnl_heatmap,
                          progress_view, regression_scatter, section, table)
from research.panel import CATALOG, build_panel
from utils.research_app import (BORDER, C0, C1, DIM, FOLDER_TAB, FOLDER_TAB_SELECTED, ORANGE, PANEL,
                                folder_tabs, make_app, run, shimmer_loader, stat_block)

ALL_INPUTS = list(dict.fromkeys(name for names in FEATURE_GROUPS.values() for name in names))
GRID_CONTROLS = {
    "lookbacks": ("signal lookbacks · levels OLS (d)", [21, 42, 63, 126, 189, 252, 378, 504], engine.LOOKBACKS),
    "z_entries": ("entries · normalized z", [1.0, 1.5, 2.0, 2.5, 3.0], engine.Z_ENTRIES),
    "raw_entries": ("entries · raw bps", [*[float(k) for k in range(1, 31)], 35.0, 40.0, 50.0],
                    engine.RAW_ENTRIES),
    "reverts": ("exit · share of frozen residual recovered (0 = no reversion exit)", [0.0, 0.25, 0.5, 0.75, 1.0],
                engine.REVERTS),
    "hl_mults": ("exit · time stop at × entry half-life (0 = off)", [0.0, 0.5, 1.0, 2.0, 3.0], engine.HL_MULTS),
    "max_holds": ("exit · max hold, the hard cap (bars)", [5, 10, 20, 40, 60, 120], engine.MAX_HOLDS),
    "stops": ("exit · stop, entry sigmas wider (0 = none)", [0.0, 0.5, 1.0, 2.0], engine.STOPS),
    "pnl_stops": ("exit · stop loss, bps lost on the close (0 = none)", [0.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0],
                  engine.PNL_STOPS),
    "hedge_lookbacks": ("hedge lookback · hedge fit window (d)", [21, 42, 63, 126, 189, 252, 378, 504],
                        engine.HEDGE_LOOKBACKS),
}
SETUP_COLS = ["lookback", "hedge_lb", "basis", "scale", "entry", "revert", "max_hold", "stop", "hl_mult", "pnl_stop",
              "sizing", "fill", "rearm", "gate", "gate_mode", "need_half_life", "hedge_fit"]
HEDGE_FIT_TEXT = {
    "ols": "rolling OLS on daily changes",
    "kalman": "Kalman, refit daily, pulled back to the window's β",
    "kalman_rw": "Kalman, refit daily, random-walk β (recency-weighted)",
    "levels": "rolling OLS on levels",
}
SIZING_TEXT = {
    "flat": "every trade the same size",
    "exp_return": "∝ expected return",
    "exp_sharpe": "∝ expected return ÷ expected risk",
    "bps_per_day": "∝ expected return ÷ expected days",
}
BASIS_TEXT = {
    "levels": "levels-fit residual, target − (a + levels β × input)",
    "portfolio": "the traded portfolio's own deviation from its mean",
}
STRATEGY_COLS = ["sharpe", "worst_half_sharpe", "sharpe_h1", "sharpe_h2", "total_pnl", "pnl_per_year", "n_trades",
                 "n_episodes", "trades_per_year", "hit_rate", "avg_trade", "profit_factor", "max_drawdown",
                 "calmar", "time_in_market", "avg_bars", "trade_t", "best_trade_share", "worst_trade"]
FILL_TEXT = {"same": "filled on the decision's close", "next": "filled on the next bar's close"}
REARM_TEXT = {
    "threshold": "back inside the entry band",
    "half": "back inside half the entry band",
    "mean": "back through the mean",
    "by_exit": "inside the band after a revert, through the mean after a stop or time exit",
}
PAGED = ("inputs", "setups", "trades")
PAGE_SIZE = {"inputs": 15, "setups": 15, "trades": 10}  # the Dig card sizes trades to its monthly P&L rows
DEFAULT_SORT = {"inputs": "score", "setups": "score", "trades": "entry"}
DEFAULT_WINDOW = "All"
SNAP_LEFT_BUFFER_BDAYS = 5  # as the dashboard's Snap chart to view
ET = ZoneInfo("America/New_York")
STATS_ROW = {"display": "flex", "gap": 28, "flexWrap": "wrap", "padding": "8px 2px 8px"}
IMG = {"width": "100%", "background": "#FFFFFF", "display": "block", "border": f"1px solid {BORDER}"}


# ---- data --------------------------------------------------------------------


def baked_at(stamp: str) -> str:
    """A run's UTC stamp ('20261016T235922Z') as 'Oct 16, 2026 · 7:59 PM ET'."""
    when = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).astimezone(ET)
    return f"{when:%b} {when.day}, {when.year} · {when.hour % 12 or 12}:{when:%M %p} ET"


def run_options() -> list[dict]:
    out = []
    for path in engine.list_runs():
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        out.append({"label": f"{meta['target']} · {len(meta['inputs'])} inputs · {meta['n_setups']:,} setups · "
                             f"{baked_at(meta['created_at'])}", "value": str(path)})
    return out


def _with_basis(frame: pl.DataFrame, hedge_lb: int) -> pl.DataFrame:
    """Older bakes: before the portfolio basis everything was levels-basis, before
    half-life time stops no setup had one, and before the hedge lookback was swept
    every setup used the bake's single one; before the stop loss, none had one; before
    sizing, every trade was flat (size 1)."""
    if "hedge_lb" not in frame.columns:
        frame = frame.with_columns(pl.lit(hedge_lb, pl.Int64).alias("hedge_lb"))
    if "basis" not in frame.columns:
        frame = frame.with_columns(pl.lit("levels").alias("basis"))
    if "hl_mult" not in frame.columns:
        frame = frame.with_columns(pl.lit(0.0).alias("hl_mult"))
    if "pnl_stop" not in frame.columns:
        frame = frame.with_columns(pl.lit(0.0).alias("pnl_stop"))
    if "sizing" not in frame.columns:
        frame = frame.with_columns(pl.lit("flat").alias("sizing"))
    if "hedge_fit" not in frame.columns:  # before the hedge fit was a knob, every hedge was rolling OLS
        frame = frame.with_columns(pl.lit("ols").alias("hedge_fit"))
    # before fills, re-arms and gates were knobs: the rules those bakes ran on
    frame = frame.with_columns(*[pl.lit(v).alias(k) for k, v in engine.LEGACY_RULES.items() if k not in frame.columns])
    if "sharpe" in frame.columns and "n_episodes" not in frame.columns:
        frame = frame.with_columns(pl.lit(None, pl.Int64).alias("n_episodes"))
    return frame


@lru_cache(maxsize=1)  # a big bake's board runs to 10+ GB: hold only the one being read
def load_run(path: str) -> dict:
    """A run's meta and board: all the boards need. Trades load only when a setup is opened."""
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    return dict(meta=meta, board=_with_basis(pl.read_parquet(p / "board.parquet"), _old_hedge_lb(meta)))


@lru_cache(maxsize=2)
def load_trades(path: str) -> pl.DataFrame:
    """An older run's saved closed trades. A bake's "open" rows are stale by the time it is
    read; the Dig card finds the open position on today's data instead (open_trade)."""
    trades = _with_basis(pl.read_parquet(Path(path) / "trades.parquet"), _old_hedge_lb(load_run(path)["meta"]))
    return trades.filter(pl.col("reason") != "open")


def saved_trades(path: str) -> bool:
    """Older bakes saved every trade; newer ones keep only the board and re-walk a setup's."""
    return (Path(path) / "trades.parquet").is_file()


@lru_cache(maxsize=2)
def run_panel(path: str) -> pl.DataFrame:
    """The bake's panel -- its target and every input -- as the bake built it."""
    meta = load_run(path)["meta"]
    return build_panel(CATALOG[meta["target"]], features=meta["inputs"]).data


@lru_cache(maxsize=32)
def bake_frame(path: str, name: str, lookback: int, hedge_lookback: int, hedge_fit: str = "ols") -> pl.DataFrame:
    """One model on the bake's panel, up to the last bar it baked: what its board was scored on."""
    meta = load_run(path)["meta"]
    frame = engine.model_frame(run_panel(path), meta["target"], name, lookback, hedge_lookback, hedge_fit)
    end = meta.get("data_end")
    return frame.filter(pl.col("ts").cast(pl.Date) <= date.fromisoformat(end[:10])) if end else frame


def bake_trades(path: str, setup: dict) -> pl.DataFrame:
    """One setup's closed trades as the bake scored them: saved (older bakes) or re-walked
    on the bake's own panel and window, with what the bake's other lookbacks said at entry."""
    if saved_trades(path):
        return matches(load_trades(path), setup).sort("entry_ts")
    meta = load_run(path)["meta"]
    name, lb, hlb, hfit = setup["input"], setup["lookback"], setup["hedge_lb"], setup.get("hedge_fit", "ols")
    horizons = {}
    for other in meta["settings"].get("lookbacks", [lb]):
        if other != lb:
            fit = bake_frame(path, name, int(other), hlb, hfit)
            horizons[int(other)] = {c: fit[c].to_numpy().astype(float) for c in fit.columns
                                    if c not in ("ts", meta["target"], name, "portfolio", "corr126")}
    trades = engine.setup_trades(bake_frame(path, name, lb, hlb, hfit), meta["target"], setup,
                                 float(meta["settings"].get("cost", engine.COST)), horizons)
    return trades.filter(pl.col("reason") != "open").sort("entry_ts") if not trades.is_empty() else trades


def setup_gate(path: str, setup: dict) -> dict | None:
    """The setup's gate as the bake cut it (engine.freeze_gate on its window), to apply on
    today's data and live; None without a full-sample gate."""
    if setup.get("gate", engine.NO_GATE) == engine.NO_GATE:
        return None
    return engine.freeze_gate(bake_frame(path, setup["input"], setup["lookback"], setup["hedge_lb"],
                                         setup.get("hedge_fit", "ols")),
                              load_run(path)["meta"]["target"], setup)


def open_trade(frame: pl.DataFrame, target: str, setup: dict, cost: float, gate_edges: dict | None = None):
    """The setup's position still held at the last bar of ``frame`` (today's data), as a
    one-row trade marked to that bar; empty when flat. Re-walks just this setup."""
    trades = engine.setup_trades(frame, target, setup, cost, gate_edges=gate_edges)
    return trades.filter(pl.col("reason") == "open") if not trades.is_empty() else trades


def _old_hedge_lb(meta: dict) -> int:
    return int(meta["settings"].get("hedge_lookback", engine.HEDGE_LOOKBACK))


def describe(setup: dict) -> str:
    """A setup in one line: 'lb 252 · hedge 126 · portfolio · raw > 5 · revert 1 · hl×1 · hold 120 · stop 2
    · stop loss 5bp'."""
    revert = f"revert {setup['revert']:g}" if setup["revert"] else "no revert"
    half_life = f" · hl×{setup['hl_mult']:g}" if setup["hl_mult"] else ""
    stop_loss = f" · stop loss {setup['pnl_stop']:g}bp" if setup.get("pnl_stop") else ""
    sizing = f" · sized {setup['sizing']}" if setup.get("sizing", "flat") != "flat" else ""
    rules = {k: setup.get(k, v) for k, v in engine.LEGACY_RULES.items()}
    gate = (f" · gate {rules['gate']}" + (" (point in time)" if rules["gate_mode"] == "causal" else "")
            if rules["gate"] != engine.NO_GATE else "")
    hedge_fit = "" if setup.get("hedge_fit", "ols") == "ols" else f" {setup['hedge_fit']}"
    return (f"lb {setup['lookback']} · hedge {setup['hedge_lb']}{hedge_fit} · {setup['basis']} · {setup['scale']} > {setup['entry']:g} · {revert}"
            f"{half_life} · hold {setup['max_hold']} · stop {setup['stop']:g}{stop_loss}{sizing} · {rules['fill']} fill"
            f" · re-arm {rules['rearm']}{gate}" + ("" if rules["need_half_life"] else " · no half-life needed"))


@lru_cache(maxsize=32)
def model_frame(target: str, name: str, lookback: int, hedge_lookback: int, hedge_fit: str = "ols") -> pl.DataFrame:
    """ts, the target and the input under their own names, every model array, the
    hedged portfolio's level and the 126d correlation of daily moves."""
    return engine.model_frame(build_panel(CATALOG[target], features=[name]).data, target, name, lookback,
                              hedge_lookback, hedge_fit)


@lru_cache(maxsize=1)
def ranked(path: str, by: str, min_trades: int) -> pl.DataFrame:
    """The bake's setups with ``min_trades``+ trades, best ``by`` first. Sorting a board of
    tens of millions takes seconds to minutes, so it is done once and every board, page
    and peer list reads this."""
    return engine.rank(load_run(path)["board"], by, min_trades, top=None)


def input_board(b: pl.DataFrame) -> pl.DataFrame:
    """One row per input: its best setup in ``b`` (ranked) and how many of its setups pay."""
    if b.is_empty():
        return b
    best = b.unique("input", keep="first", maintain_order=True)
    counts = b.group_by("input").agg(
        pl.len().alias("setups"), pl.col("sharpe").median().alias("median_sharpe"),
        (pl.col("sharpe") > 0.5).sum().alias("sharpe_above_0.5"),
        (pl.col("worst_half_sharpe") > 0.5).sum().alias("both_halves_above_0.5"))
    best = best.with_columns(pl.struct(SETUP_COLS).map_elements(describe, return_dtype=pl.Utf8).alias("best_setup"))
    return (best.select("input", "score", "sharpe", "worst_half_sharpe", "total_pnl", "n_trades", "hit_rate",
                        "max_drawdown", "best_setup", "hedged")
            .join(counts, on="input")
            .sort("score", descending=True, nulls_last=True)  # the join doesn't keep the ranking's order
            .with_columns(pl.col("input").replace_strict(FEATURE_LABELS, default="").alias("label")))


def setup_id(row: dict) -> str:
    """The setup's SETUP_COLS joined by '|'; an ols hedge fit is left off, so ids from
    before it was a knob still name the same setup."""
    cols = SETUP_COLS if row.get("hedge_fit", "ols") != "ols" else SETUP_COLS[:-1]
    return "|".join(str(row[c]) for c in cols)


def setup_from_id(name: str, sid: str) -> dict:
    """A setup from its id; an id from before fills, re-arms and gates (11 parts) is a
    setup on the rules it was baked under (engine.LEGACY_RULES), and one without a hedge
    fit (16 parts or fewer) hedged by rolling OLS."""
    parts = sid.split("|")
    lb, hedge_lb, basis, scale, entry, revert, hold, stop, hl_mult, pnl_stop, sizing = parts[:11]
    setup = dict(input=name, lookback=int(lb), hedge_lb=int(hedge_lb), basis=basis, scale=scale, entry=float(entry),
                 revert=float(revert), max_hold=int(hold), stop=float(stop), hl_mult=float(hl_mult),
                 pnl_stop=float(pnl_stop), sizing=sizing, hedge_fit=parts[16] if len(parts) > 16 else "ols")
    if len(parts) == 11:
        return {**setup, **engine.LEGACY_RULES}
    fill, rearm, gate, gate_mode, need_half_life = parts[11:16]
    return {**setup, "fill": fill, "rearm": rearm, "gate": gate, "gate_mode": gate_mode,
            "need_half_life": need_half_life == "True"}


def matches(frame: pl.DataFrame, setup: dict) -> pl.DataFrame:
    return frame.filter(pl.all_horizontal([pl.col(k) == v for k, v in setup.items() if k in frame.columns]))


def daily_frame(frame: pl.DataFrame, target: str, name: str, trades: pl.DataFrame, cost: float,
                held: pl.DataFrame | None = None) -> pl.DataFrame:
    """ts, daily P&L, cumulative P&L and drawdown of one setup; an open position
    ``held`` is marked to the last bar, with no exit cost yet."""
    y, x = frame[target].to_numpy().astype(float), frame[name].to_numpy().astype(float)
    marks = engine.daily_marks(frame["ts"], y, x, trades, cost)
    if held is not None and not held.is_empty():
        marks = marks + engine.daily_marks(frame["ts"], y, x, held, 0.0)
    cum = np.cumsum(marks)
    return pl.DataFrame({"ts": frame["ts"], "daily_pnl": marks, "cumulative_pnl": cum,
                         "drawdown": cum - np.maximum.accumulate(cum)})


def by_year(daily: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Per calendar year: P&L, Sharpe of the daily marks, trades and hit rate."""
    year_marks = daily.group_by(pl.col("ts").dt.year().alias("year")).agg(
        pl.col("daily_pnl").sum().alias("pnl"),
        (pl.col("daily_pnl").mean() / pl.col("daily_pnl").std(ddof=0) * np.sqrt(engine.PERIODS)).alias("sharpe"),
        (pl.col("daily_pnl") != 0).mean().alias("time_in_market"),
        (pl.col("daily_pnl") != 0).sum().alias("active_days"))
    year_trades = trades.group_by(pl.col("exit_ts").dt.year().alias("year")).agg(
        pl.len().alias("trades_closed"), (pl.col("pnl") > 0).mean().alias("hit_rate"),
        pl.col("pnl").mean().alias("avg_trade"))
    return (year_marks.join(year_trades, on="year", how="left")
            .with_columns(pl.col("trades_closed").fill_null(0).cast(pl.Int64)).sort("year"))


def with_expected(trades: pl.DataFrame, frame: pl.DataFrame, target: str, setup: dict, cost: float) -> pl.DataFrame:
    """Bakes from before expected return carry no size, exp_return or exp_bars: size is 1
    (they were all flat) and the expectations come from re-walking the setup, matched to
    each trade by its entry date."""
    if "size" not in trades.columns:
        trades = trades.with_columns(pl.lit(1.0, pl.Float32).alias("size"))
    if "exp_return" in trades.columns:
        return trades
    raw, *_ = engine.walk_setup(frame, target, setup, cost)
    col = {c: raw[:, i] for i, c in enumerate(engine.TRADE_COLS)}
    expected = pl.DataFrame({"entry_ts": frame["ts"].gather(col["entry_fill"].astype(np.int64)),
                             "exp_return": col["exp_return"].astype(np.float32),
                             "exp_bars": col["exp_bars"].astype(np.float32)})
    return trades.join(expected, on="entry_ts", how="left")


@lru_cache(maxsize=16)
def bundle(path: str, name: str, sid: str) -> dict:
    """Everything one setup's views draw from, built once and reused by the chart
    window, Snap and trade pages."""
    run = load_run(path)
    meta = run["meta"]
    setup = setup_from_id(name, sid)
    target = meta["target"]
    trades = bake_trades(path, setup)
    row = matches(run["board"], setup).to_dicts()
    frame = model_frame(target, name, setup["lookback"], setup["hedge_lb"], setup["hedge_fit"])
    cost = float(meta["settings"].get("cost", engine.COST))
    gate_edges = setup_gate(path, setup)
    if saved_trades(path):
        trades = with_expected(trades, frame, target, setup, cost)
    held = open_trade(frame, target, setup, cost, gate_edges)
    if not held.is_empty():  # a trade the bake saw close can't also be the open one
        trades = trades.filter(pl.col("entry_ts") < held["entry_ts"][0])
    daily = daily_frame(frame, target, name, trades, cost, held)
    levels = frame.select("ts", pl.col(target).alias("y"), pl.col(name).alias("x"), "portfolio")
    at = lambda when: levels.rename({"ts": f"{when}_ts", "y": f"{when}_level", "x": f"{when}_input",
                                     "portfolio": f"{when}_portfolio"})
    # the P&L split into its legs: what the target did for the trade, and what the hedge did;
    # the open position rides along as the last row, its "exit" today's mark
    shown = pl.concat([trades, held], how="diagonal_relaxed") if not held.is_empty() else trades
    with_levels = (shown.join(at("entry"), on="entry_ts", how="left").join(at("exit"), on="exit_ts", how="left")
                   .with_columns(
                       pl.when(pl.col("side") > 0).then(pl.lit("long")).otherwise(pl.lit("short")).alias("direction"),
                       (pl.col("side") * (pl.col("exit_level") - pl.col("entry_level"))).alias("target_leg"),
                       (-pl.col("side") * pl.col("hedge_ratio") * (pl.col("exit_input") - pl.col("entry_input")))
                       .alias("hedge_leg")))

    closed = with_levels.filter(pl.col("reason") != "open")
    position = with_levels.filter(pl.col("reason") == "open").to_dicts()
    position = position[0] if position else None

    def markers(prefix: str) -> pl.DataFrame:
        return closed.select(
            "direction", pl.col("entry_ts").cast(pl.Datetime).alias("entry_date"),
            pl.col(f"entry_{prefix}").alias("entry_level"), pl.col("exit_ts").cast(pl.Datetime).alias("exit_date"),
            pl.col(f"exit_{prefix}").alias("exit_level"))

    def open_entry(prefix: str) -> dict | None:  # level_chart's open-position marker
        return position and dict(date=position["entry_ts"], level=position[f"entry_{prefix}"],
                                 direction=position["direction"])
    return dict(meta=meta, setup=setup, target=target, trades=trades, with_levels=with_levels, gate_edges=gate_edges,
                row=row[0] if row else None, frame=frame, daily=daily, markers=markers("level"),
                portfolio_markers=markers("portfolio"), position=position, open_entry=open_entry("level"),
                portfolio_open_entry=open_entry("portfolio"), signal=engine.basis_arrays(frame, setup["basis"]),
                latest=frame.drop_nulls("beta_levels").tail(1).to_dicts()[0], years=_active_years(by_year(daily, trades)))


def _active_years(years: pl.DataFrame) -> pl.DataFrame:
    """Years from the first one the setup was ever in the market: the warm-up before
    the signal existed is all zeros and says nothing."""
    active = years.filter(pl.col("active_days") > 0)
    return years.filter(pl.col("year") >= active["year"].min()) if len(active) else years


def monthly_pnl(trades: pl.DataFrame) -> pl.DataFrame:
    return trades.group_by(pl.col("exit_ts").dt.truncate("1mo").alias("month")).agg(pl.col("pnl").sum())


def peer_correlations(path: str, setup: dict, by: str, min_trades: int, peers: int = 12) -> pl.DataFrame:
    """Monthly P&L correlation of this setup with the best setup of each other top input:
    does it add something to a book of signals, or is it the same bet?"""
    best = (ranked(path, by, min_trades).filter(pl.col("input") != setup["input"])
            .unique("input", keep="first", maintain_order=True).head(peers))
    mine = monthly_pnl(bake_trades(path, setup))
    rows = []
    for r in best.to_dicts():
        theirs = monthly_pnl(bake_trades(path, {k: r[k] for k in engine.SETUP}))
        both = mine.join(theirs, on="month", how="full", coalesce=True, suffix="_peer").fill_null(0.0)
        corr = both.select(pl.corr("pnl", "pnl_peer")).item()
        rows.append(dict(input=r["input"], best_setup=f"lb {r['lookback']} · {r['basis']} · {r['scale']} "
                                                       f"{r['entry']:g}",
                         sharpe=r["sharpe"], monthly_corr=corr,
                         months_both=int(((both["pnl"] != 0) & (both["pnl_peer"] != 0)).sum()),
                         overlap=overlap_label(corr)))
    return pl.DataFrame(rows)


def overlap_label(corr: float | None) -> str:
    """How much a peer's monthly P&L moves with this setup's: below 0.3 it diversifies a
    book, above 0.6 it is the same bet."""
    if corr is None or not np.isfinite(corr):
        return "—"
    return "diversifies" if corr < 0.3 else "same bet" if corr > 0.6 else "partly"


def peers_view(peers: pl.DataFrame) -> html.Div:
    """Overlap with other inputs' best setups, the correlation green where it diversifies
    (low or negative) and red where it is the same bet."""
    if peers.is_empty():
        return note("Overlap with other inputs needs a bake with more than one input; this bake has only this one.",
                    "dim")

    def style(col, value, _row):
        if col == "monthly_corr" and isinstance(value, float) and np.isfinite(value):
            return _diverging(-value, 1.0)  # low correlation is the good side
        return {"textAlign": "left"} if col in ("input", "best_setup", "overlap") else None

    return table(show(peers), title="overlap with other inputs' best setups · monthly P&L correlation",
                 float_fmt=",.2f", sortable=True, cell_style=style,
                 headers={"best_setup": "their best setup", "monthly_corr": "monthly corr",
                          "months_both": "months both traded"})


TERCILES = ("low", "mid", "high")


def entry_state(trades: pl.DataFrame, setup: dict, sharpe=None) -> pl.DataFrame:
    """One row per entry-state feature: its spearman correlation with trade P&L, the
    average trade (and count) in each tercile of the feature, and high minus low. With
    ``sharpe`` (trades -> Sharpe of holding only those), each tercile's Sharpe too
    (sharpe_<tercile>), on the same cuts as engine.characteristics."""
    terciles = engine.characteristics(trades, setup)
    rows = []
    for f in engine.FEATURES:
        part = {r["tercile"]: r for r in terciles.filter(pl.col("feature") == f).to_dicts()}
        if not part:
            continue
        v = trades.select(f, "pnl").drop_nulls().filter(pl.col(f).is_finite())
        row = dict(feature=f, corr_with_pnl=v.select(pl.corr(f, "pnl", method="spearman")).item(),
                   cuts=f"{part['low']['range_hi']:.3g} / {part['mid']['range_hi']:.3g}" if "mid" in part else "")
        for t in TERCILES:
            row[t] = part[t]["avg_trade"] if t in part else None
            row[f"n_{t}"] = part[t]["trades"] if t in part else 0
        row["high_minus_low"] = None if None in (row["high"], row["low"]) else row["high"] - row["low"]
        if sharpe is not None:
            lo, hi = v[f].quantile(1 / 3), v[f].quantile(2 / 3)
            x = pl.col(f)
            usable = trades.filter(x.is_not_null() & x.is_finite())
            for t, in_tercile in (("low", x <= lo), ("mid", (x > lo) & (x <= hi)), ("high", x > hi)):
                subset = usable.filter(in_tercile)
                row[f"sharpe_{t}"] = sharpe(subset) if len(subset) else None
        rows.append(row)
    return pl.DataFrame(rows)


def split_table(rows: pl.DataFrame, groups: tuple, base: float, title: str, headers: dict) -> html.Div:
    """A table whose ``groups`` columns are average trades with an n_<group> count beside
    them: each cell reads 'avg · n', green where it beats the setup's average trade
    ``base`` and red where it trails it."""
    pdf = show(rows.drop([f"n_{g}" for g in groups]))
    devs = {}
    for g in groups:
        avg, n = rows[g].to_list(), rows[f"n_{g}"].to_list()
        pdf[g] = ["" if a is None or not np.isfinite(a) else f"{a:+.2f} · {k}" for a, k in zip(avg, n)]
        devs[g] = [None if a is None or not np.isfinite(a) else a - base for a in avg]
        pdf[f"dev_{g}"] = devs[g]
    scale = max((abs(d) for ds in devs.values() for d in ds if d is not None), default=0.0) or 1.0
    columns = [c for c in rows.columns if not c.startswith("n_")]
    # any sharpe_* columns: green above zero, red below, on their own scale
    sharpes = [v for c in columns if c.startswith("sharpe_") for v in rows[c].to_list()
               if v is not None and np.isfinite(v)]
    sharpe_scale = max((abs(v) for v in sharpes), default=0.0) or 1.0

    def style(col, value, row):
        if col in groups:
            return _diverging(row[f"dev_{col}"], scale) if row[f"dev_{col}"] is not None else None
        if col.startswith("sharpe_"):
            return _diverging(value, sharpe_scale) if isinstance(value, float) and np.isfinite(value) else None
        return {"textAlign": "left"} if col in TEXT_COLS | {"other_horizon", "feature", "cuts"} else None

    return table(pdf, title=title, columns=columns, headers=headers, float_fmt=",.2f", cell_style=style)


def entry_state_view(b: dict, cost: float) -> html.Div:
    """Entry state: each feature's terciles' average trade and the Sharpe of holding only
    their trades (as the exit reasons table measures it), against the setup's own."""
    trades, setup = b["trades"], b["setup"]
    sharpe = lambda subset: subset_sharpe(b, subset, cost)  # noqa: E731
    rows = entry_state(trades, setup, sharpe)
    if rows.is_empty():
        return note("Too few trades to split by entry state.", "dim")
    return split_table(rows, TERCILES, trades["pnl"].mean(),
                       f"entry state · avg trade · n, and sharpe, in each tercile of the feature at entry "
                       f"(setup avg {trades['pnl'].mean():+.2f}, sharpe {sharpe(trades):.2f})",
                       {"corr_with_pnl": "spearman w/ pnl", "cuts": "tercile cuts", "high_minus_low": "high − low",
                        **{f"sharpe_{t}": f"sharpe {t}" for t in TERCILES}})


HORIZON_Z = 1.0  # |z| beyond which another horizon counts as saying something


STATES = ("agrees", "neutral", "disagrees")


def multi_resolution(trades: pl.DataFrame, setup: dict, sharpe=None) -> pl.DataFrame:
    """One row per OTHER signal horizon: the average trade (and count) of this setup's
    trades when that horizon, at entry, 'agrees' (same sign, |z| > HORIZON_Z: also rich,
    or also cheap), is 'neutral', or 'disagrees' (opposite sign beyond it), and agrees
    minus disagrees. A state whose average trade beats the setup's own is one where
    that horizon adds information. With ``sharpe`` (trades -> Sharpe of holding only
    those), each state's Sharpe too (sharpe_<state>)."""
    horizons = sorted((int(c[4:]), c) for c in trades.columns if c.startswith("z_lb"))
    own = pl.col("entry_z").sign()
    rows = []
    for lb, col in horizons:
        if lb == setup["lookback"]:
            continue
        z = pl.col(col)
        state = (pl.when(z.is_null() | z.is_nan() | (z.abs() <= HORIZON_Z)).then(pl.lit("neutral"))
                 .when(z.sign() == own).then(pl.lit("agrees")).otherwise(pl.lit("disagrees")))
        both = trades.select("entry_z", col).drop_nulls().filter(pl.col(col).is_not_nan())
        corr = both.select(pl.corr("entry_z", col, method="spearman")).item() if len(both) > 5 else None
        labelled = trades.with_columns(state.alias("state"))
        split = {r["state"]: r for r in labelled.group_by("state").agg(
            pl.len().alias("n"), pl.col("pnl").mean().alias("avg")).to_dicts()}
        row = dict(other_horizon=f"lb {lb}", z_corr_at_entry=corr)
        for s in STATES:
            row[s] = split[s]["avg"] if s in split else None
            row[f"n_{s}"] = split[s]["n"] if s in split else 0
        row["agree_minus_disagree"] = (None if None in (row["agrees"], row["disagrees"])
                                       else row["agrees"] - row["disagrees"])
        if sharpe is not None:
            for s in STATES:
                row[f"sharpe_{s}"] = sharpe(labelled.filter(pl.col("state") == s)) if s in split else None
        rows.append(row)
    return pl.DataFrame(rows)


def lookback_grid(board: pl.DataFrame, setup: dict, by: str) -> pl.DataFrame:
    """``by`` over lookback x entry for this input, holding the setup's scale, exit and stop."""
    fixed = {k: setup[k] for k in ("input", "hedge_lb", "hedge_fit", "basis", "scale", "revert", "max_hold", "stop", "hl_mult",
                                   "pnl_stop", "sizing", "fill", "rearm", "gate", "gate_mode", "need_half_life")}
    return (matches(board, fixed).select("lookback", pl.format("entry {}", pl.col("entry")).alias("entry"), by)
            .pivot(on="entry", index="lookback", values=by).sort("lookback"))


KNOBS = {"hedge_lb": "hedge lookback", "hedge_fit": "hedge fit", "basis": "basis", "revert": "revert", "max_hold": "max hold",
         "stop": "stop", "hl_mult": "half-life ×", "sizing": "sizing", "fill": "fill", "rearm": "re-arm",
         "gate": "gate"}


def sensitivity(board: pl.DataFrame, setup: dict, by: str) -> pl.DataFrame:
    """Each exit and hedge knob moved on its own, everything else held at this setup:
    the score, trades and total P&L at every value the bake tried (lookback and entry
    are the score grid's)."""
    frames = []
    for knob, label in KNOBS.items():
        fixed = {k: v for k, v in setup.items() if k in engine.SETUP and k != knob}
        frames.append(matches(board, fixed).sort(knob).select(
            pl.lit(label).alias("knob"), pl.col(knob).cast(pl.Utf8).alias("value"),
            (pl.col(knob) == setup[knob]).alias("this"), pl.col(by).alias("score"), "n_trades", "total_pnl"))
    return pl.concat(frames)


STOP_LEVELS = [0.0] + [2.5 * k for k in range(1, 13)]  # the stop-loss table's rows, bps (0 = no stop loss)


def _sharpe(total: float, total_sq: float, days: float) -> float:
    """Annualised Sharpe of daily marks from their sum, sum of squares and count (as engine._sharpe)."""
    if days <= 1:
        return np.nan
    mean = total / days
    var = total_sq / days - mean ** 2
    return mean / np.sqrt(var) * np.sqrt(engine.PERIODS) if var > 1e-12 else np.nan


def subset_sharpe(b: dict, trades: pl.DataFrame, cost: float) -> float:
    """Daily mark-to-market Sharpe of holding only ``trades`` (closed, from this setup),
    over the days the board scores: from the first bar the setup's signal exists."""
    frame, target, name = b["frame"], b["target"], b["setup"]["input"]
    marks = engine.daily_marks(frame["ts"], frame[target].to_numpy().astype(float),
                               frame[name].to_numpy().astype(float), trades, cost)
    signal = b["signal"]["resid" if b["setup"]["scale"] == "raw" else "z"].to_numpy()
    usable = np.flatnonzero(np.isfinite(signal))
    days = marks[usable[0] + 1:] if len(usable) else marks
    return _sharpe(days.sum(), (days ** 2).sum(), len(days))


def exit_reasons(b: dict, cost: float) -> pl.DataFrame:
    """Per exit reason, plus 'all': trades, avg and total P&L, its share of the total, hit
    rate, bars held and the Sharpe of holding only those trades."""
    trades = b["trades"]
    total = trades["pnl"].sum()
    groups = [("all", trades)] + [(r, trades.filter(pl.col("reason") == r))
                                  for r in trades["reason"].value_counts(sort=True)["reason"]]
    return pl.DataFrame([dict(reason=r, trades=len(t), sharpe=subset_sharpe(b, t, cost),
                              mean_pnl_bps=t["pnl"].mean(), total_pnl=t["pnl"].sum(),
                              share_of_pnl=t["pnl"].sum() / total if total else None,
                              hit_rate=(t["pnl"] > 0).mean(), avg_held=t["bars"].mean())
                         for r, t in groups])


def stop_table(b: dict, cost: float) -> pl.DataFrame:
    """This setup re-walked on today's data at every stop-loss level (STOP_LEVELS, plus its
    own): the strategy stats each level would have produced. A stop changes which later
    trades happen, so each level is a fresh walk, not a filter on the setup's trades."""
    setup, frame = b["setup"], b["frame"]
    levels = sorted({*STOP_LEVELS, float(setup["pnl_stop"])})
    usable = np.flatnonzero(np.isfinite(frame["entry_z"].to_numpy()))
    split = int(usable[0] + (len(frame) - usable[0]) // 2) if len(usable) else len(frame)  # as bake's halves
    raw, stats, _, _, _ = engine.walk_setup(frame, b["target"], setup, cost, levels, split, b["gate_edges"])
    stopped, still_open = engine.EXIT_REASONS.index("pnl_stop"), engine.EXIT_REASONS.index("open")
    REASON, PNL = engine.TRADE_COLS.index("reason"), engine.TRADE_COLS.index("pnl")
    rows = []
    for c, level in enumerate(levels):
        t = raw[(raw[:, 0] == c) & (raw[:, REASON] != still_open)]
        s = dict(zip(engine.STATS, stats[c]))
        h1, h2 = _sharpe(s["sum1"], s["sumsq1"], s["days1"]), _sharpe(s["sum2"], s["sumsq2"], s["days2"])
        rows.append(dict(stop_loss="off" if level == 0 else f"{level:g}", sharpe=_sharpe(s["sum"], s["sumsq"], s["days"]),
                         worst_half_sharpe=np.nanmin([h1, h2]) if np.isfinite([h1, h2]).all() else np.nan,
                         total_pnl=s["sum"], max_drawdown=s["max_dd"], n_trades=len(t),
                         stopped=int((t[:, REASON] == stopped).sum()), hit_rate=float((t[:, PNL] > 0).mean()) if len(t) else np.nan,
                         avg_trade=float(t[:, PNL].mean()) if len(t) else np.nan,
                         worst_trade=float(t[:, PNL].min()) if len(t) else np.nan, this=level == setup["pnl_stop"]))
    return pl.DataFrame(rows)


def stop_view(b: dict, cost: float) -> html.Div:
    rows = stop_table(b, cost)
    sharpes = rows["sharpe"].fill_nan(None).drop_nulls()
    colour = _score_style(float(sharpes.abs().max()) if len(sharpes) else 1.0)
    best = rows["sharpe"].fill_nan(None).arg_max()

    def style(col, value, row):
        cell = colour(value) if col in ("sharpe", "worst_half_sharpe") else None
        if col == "stop_loss":
            cell = {"textAlign": "left", **({"fontWeight": "bold", "color": ORANGE} if row["#"] == best else {})}
            return {**cell, **THIS} if row["this"] in (True,) else cell
        return cell

    frame = show(rows.with_row_index("#"))
    return html.Div([
        heading("stop loss"),
        table(frame, title="stop loss (bp lost on the close) · what each level would have done", float_fmt=",.2f",
              columns=["stop_loss", "sharpe", "worst_half_sharpe", "total_pnl", "max_drawdown", "n_trades", "stopped",
                       "hit_rate", "avg_trade", "worst_trade"],
              headers={"stop_loss": "stop loss (bp)", "worst_half_sharpe": "worst half", "total_pnl": "total pnl",
                       "max_drawdown": "max dd", "n_trades": "trades", "hit_rate": "hit", "avg_trade": "avg",
                       "worst_trade": "worst"}, cell_style=style),
    ], className="oven-full", style={"marginTop": 18})


def _score_style(scale: float):
    def style(score) -> dict | None:
        return _diverging(score, scale) if isinstance(score, (int, float)) and np.isfinite(score) else None
    return style


THIS = {"outline": f"2px solid {ORANGE}", "outlineOffset": "-2px", "fontWeight": "bold"}


def score_grid_view(board: pl.DataFrame, setup: dict, by: str) -> html.Div:
    grid = lookback_grid(board, setup, by)
    values = grid.drop("lookback").to_numpy().astype(float)
    colour = _score_style(float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 1.0)
    here = f"entry {setup['entry']}"

    def style(col, value, row):
        if col == "lookback":
            return {"fontWeight": "bold"}
        cell = colour(value) or {}
        return {**cell, **THIS} if col == here and row["lookback"] == setup["lookback"] else cell or None

    return table(show(grid), title=f"{engine.RANKS[by]} · lookback × entry ({setup['scale']}, same exit)",
                 float_fmt=",.2f", cell_style=style)


KNOB_CELLS = 10  # a knob with more values than this shows none, this setup's and the best of the rest


def gate_view(board: pl.DataFrame, setup: dict, by: str) -> html.Div:
    """Every gate the bake tried for this setup, everything else held: one row per gate
    condition, one column per bucket, each cell 'score · trades' coloured by the score,
    this setup's gate outlined and no gate in the title to beat."""
    rows = sensitivity(board, setup, by).filter(pl.col("knob") == KNOBS["gate"])
    gated = rows.filter(pl.col("value") != engine.NO_GATE)
    if gated.is_empty():
        return note("The bake swept no gates for this setup.", "dim")
    ungated = rows.filter(pl.col("value") == engine.NO_GATE)["score"].to_list()
    gated = gated.with_columns(pl.col("value").str.split_exact(":", 1).struct.rename_fields(["condition", "bucket"])
                               .alias("parts")).unnest("parts")
    buckets = [b for b in engine.GATE_BUCKETS if b in gated["bucket"].to_list()]
    buckets += [b for b in gated["bucket"].unique(maintain_order=True).to_list() if b not in buckets]
    order = (gated.group_by("condition").agg(pl.col("score").max().alias("best"))
             .sort("best", descending=True, nulls_last=True)["condition"].to_list())
    scores = gated["score"].drop_nulls().drop_nans()
    colour = _score_style(float(scores.abs().max()) if len(scores) else 1.0)
    records = []
    for condition in order:
        cells = {r["bucket"]: r for r in gated.filter(pl.col("condition") == condition).to_dicts()}
        record = {"condition": condition}
        for i, bucket in enumerate(buckets):
            r = cells.get(bucket)
            ok = r is not None and r["score"] is not None and np.isfinite(r["score"])
            record[f"c{i}"] = f"{r['score']:.2f} · {r['n_trades']}" if ok else ""
            record[f"score_{i}"], record[f"this_{i}"] = (r["score"] if ok else None), bool(r and r["this"])
        records.append(record)
    frame = pd.DataFrame(records).astype(object)
    frame = frame.where(frame.notna(), "")
    cells = [f"c{i}" for i in range(len(buckets))]

    def style(col, _value, row):
        if col == "condition":
            return {"textAlign": "left", "fontWeight": "bold"}
        i = col[1:]
        cell = colour(row.get(f"score_{i}")) or {}
        return {**cell, **THIS} if row.get(f"this_{i}") is True else cell or None

    none = f"{ungated[0]:.2f}" if ungated and ungated[0] is not None and np.isfinite(ungated[0]) else "—"
    return table(frame, title=f"{engine.RANKS[by]} by gate · score · trades · no gate {none}, this setup outlined",
                 columns=["condition", *cells], headers={"condition": "condition",
                                                         **{c: b for c, b in zip(cells, buckets)}},
                 cell_style=style)


def sensitivity_view(board: pl.DataFrame, setup: dict, by: str) -> html.Div:
    """One knob at a time, one row per knob: its values across the row, each cell 'value ·
    score' coloured by the score, this setup's value outlined. Knobs the bake didn't vary
    are left out."""
    rows = sensitivity(board, setup, by)
    scores = rows["score"].drop_nulls().drop_nans()
    colour = _score_style(float(scores.abs().max()) if len(scores) else 1.0)
    records, width = [], 0
    for knob in rows["knob"].unique(maintain_order=True).to_list():
        part = rows.filter(pl.col("knob") == knob)
        if len(part) < 2 or knob == KNOBS["gate"]:  # gates have their own table (gate_view)
            continue
        if len(part) > KNOB_CELLS:
            rest = part.filter(~pl.col("this") & (pl.col("value") != engine.NO_GATE))
            part = pl.concat([part.filter(pl.col("this")), part.filter(pl.col("value") == engine.NO_GATE),
                              rest.sort("score", descending=True, nulls_last=True).head(KNOB_CELLS - 2)])
            knob = f"{knob} · this, none, best {KNOB_CELLS - 2} of {len(rest) + 2}"
        record = {"knob": knob}
        for i, r in enumerate(part.to_dicts()):
            score = r["score"]
            record[f"c{i}"] = f"{r['value']} · {score:.2f}" if score is not None and np.isfinite(score) else r["value"]
            record[f"score_{i}"], record[f"this_{i}"] = score, bool(r["this"])
        records.append(record)
        width = max(width, len(part))
    if not records:
        return note("The bake varied no exit or hedge knob around this setup.", "dim")
    frame = pd.DataFrame(records).astype(object)
    frame = frame.where(frame.notna(), "")
    cells = [f"c{i}" for i in range(width)]

    def style(col, _value, row):
        if col == "knob":
            return {"textAlign": "left", "fontWeight": "bold"}
        i = col[1:]
        cell = colour(row.get(f"score_{i}")) or {}
        return {**cell, **THIS} if row.get(f"this_{i}") is True else cell or None

    return table(frame, title=f"{engine.RANKS[by]} · one knob at a time · value · score, this setup outlined",
                 columns=["knob", *cells], headers={"knob": "knob", **{c: "" for c in cells}}, cell_style=style)


# ---- paged tables ------------------------------------------------------------


def default_view(name: str) -> dict:
    return {"page": 0, "sort": DEFAULT_SORT[name], "desc": True}


@lru_cache(maxsize=4)
def inputs_rows(path: str, by: str, min_trades: int) -> pl.DataFrame:
    rows = input_board(ranked(path, by, min_trades))
    if rows.is_empty():
        return rows
    return rows.with_row_index("#", offset=1).select(
        "#", "input", "label", "score", "worst_half_sharpe", "total_pnl", "n_trades", "hit_rate", "max_drawdown",
        "best_setup", "setups", "median_sharpe", "sharpe_above_0.5", "both_halves_above_0.5", "hedged")


@lru_cache(maxsize=1)  # every page and sort click of the setups board reads this
def setups_rows(path: str, name: str, by: str, min_trades: int) -> pl.DataFrame:
    """One input's setups, best first. Their ids (sid, for Inspect) are built only for the
    page on screen, in paged_table: one per setup takes minutes on a bake of millions."""
    rows = ranked(path, by, min_trades).filter(pl.col("input") == name)
    if rows.is_empty():
        return rows
    return rows.with_row_index("#", offset=1).select("#", "score", *SETUP_COLS, *STRATEGY_COLS)


def trades_rows(path: str, picked: dict) -> pl.DataFrame:
    """The Dig tab's trade table columns, plus the frozen hedge and entry state."""
    b = bundle(path, picked["input"], picked["sid"])
    return b["with_levels"].select(
        pl.col("entry_ts").alias("entry"), pl.col("exit_ts").alias("exit"), pl.col("direction").alias("dir"),
        "entry_level", "exit_level", pl.col("pnl").alias("pnl_bps"), "target_leg", "hedge_leg",
        "size", "exp_return", "exp_bars",
        pl.col("hedge_ratio").alias("hedge_β"), pl.col("bars").alias("held"), pl.col("reason").alias("exit_reason"),
        "entry_z", "half_life", "r2")


def _sorted_page(rows: pl.DataFrame, name: str, view: dict) -> tuple[pl.DataFrame, dict]:
    """The rows on ``view``'s page, sorted by its column; the page is clamped to what exists."""
    size = view.get("size", PAGE_SIZE[name])
    pages = max(1, math.ceil(len(rows) / size))
    view = {**view, "page": min(max(int(view.get("page", 0)), 0), pages - 1)}
    if view["sort"] not in rows.columns:
        view = {**view, "sort": DEFAULT_SORT[name] if DEFAULT_SORT[name] in rows.columns else rows.columns[0]}
    # the boards arrive ranked: on their default sort, don't re-sort millions of rows per click;
    # otherwise order just the one column and fetch only this page's rows, not a sorted copy
    key = rows[view["sort"]]
    if key.is_sorted(descending=view["desc"], nulls_last=True):
        return rows.slice(view["page"] * size, size), view
    order = key.arg_sort(descending=view["desc"], nulls_last=True).slice(view["page"] * size, size)
    return rows[order], view


def inspect_button(kind: str, key: str) -> html.Button:
    """A row's Inspect button, sized to sit inside a table cell."""
    return html.Button("Inspect", id={"type": kind, "index": key}, n_clicks=0, className="ref-btn",
                       style={**btn_style(), "padding": "0 7px", "fontSize": 10, "lineHeight": "16px"})


def show(frame: pl.DataFrame):
    """A frame for the house table, with missing values blank rather than 'nan'."""
    pdf = frame.to_pandas()
    return pdf.astype(object).where(pdf.notna(), "")


# short display headers for the boards; sorting still keys off the real column
HEADERS = {"worst_half_sharpe": "worst half", "total_pnl": "total pnl", "n_trades": "trades", "hit_rate": "hit",
           "max_drawdown": "max dd", "best_setup": "best setup", "median_sharpe": "median sharpe",
           "sharpe_above_0.5": "sharpe>0.5", "both_halves_above_0.5": "both halves>0.5", "sharpe_h1": "h1",
           "sharpe_h2": "h2", "pnl_per_year": "pnl/yr", "trades_per_year": "trades/yr", "avg_trade": "avg",
           "median_trade": "median", "profit_factor": "pf", "time_in_market": "in mkt", "avg_bars": "avg bars",
           "trade_t": "trade t", "best_trade_share": "best share", "worst_trade": "worst", "max_hold": "hold",
           "hl_mult": "hl×", "pnl_stop": "stop loss", "n_episodes": "episodes", "rearm": "re-arm",
           "gate_mode": "gate mode", "need_half_life": "needs hl", "exp_return": "exp ret", "exp_bars": "exp bars",
           "exit_reason": "exit", "entry_level": "entry lvl", "exit_level": "exit lvl",
           "target_leg": "target leg", "hedge_leg": "hedge leg", "half_life": "half-life"}
TEXT_COLS = {"input", "label", "best_setup", "basis", "scale", "exit_reason"}


def _cell_style(trade_scale: float | None):
    """Text columns read left-aligned; on trades, direction and P&L are coloured and a
    position still open is flagged."""
    def style(column, value, _row):
        if column == "exit_reason" and value == "open":
            return {"textAlign": "left", "color": ORANGE, "fontWeight": "bold"}
        if column in TEXT_COLS:
            return {"textAlign": "left"}
        if column == "dir":
            return {"color": C1 if value == "long" else C0, "fontWeight": "bold"}
        if column == "pnl_bps" and trade_scale is not None and value != "":
            return _diverging(value, trade_scale)
        return None
    return style


def paged_table(name: str, rows: pl.DataFrame, view: dict, title: str) -> tuple[html.Div, dict]:
    """One page of a board: the house table (every header sorts all rows on the
    server), its Inspect buttons, and where the page sits."""
    if rows.is_empty():
        return note("Nothing to show.", "dim"), view
    # bakes saved before the engine left an undefined ratio blank carry ±inf; show those blank too
    rows = rows.with_columns(pl.when(pl.selectors.float().is_infinite()).then(None)
                             .otherwise(pl.selectors.float()).name.keep())
    shown, view = _sorted_page(rows, name, view)
    if name == "setups":  # each setup's id for its Inspect button, for this page only (see setups_rows)
        shown = shown.with_columns(pl.struct(SETUP_COLS).map_elements(setup_id, return_dtype=pl.Utf8).alias("sid"))
    cols = list(rows.columns)
    arrow = " ▼" if view["desc"] else " ▲"
    headers = {c: HEADERS.get(c, c) + (arrow if c == view["sort"] else "") for c in cols}
    store = f"oven-{name}-sort"
    cell_style = _cell_style(float(np.nanpercentile(np.abs(rows["pnl_bps"].to_numpy()), 95))
                             if name == "trades" else None)
    frame = show(shown)
    key = {"inputs": ("input", "oven-input-pick"), "setups": ("sid", "oven-setup-pick")}.get(name)
    if key:  # the row's own Inspect button, as its first cell
        frame.insert(0, "inspect", [inspect_button(key[1], k) for k in shown[key[0]].to_list()])
        cols, headers = ["inspect", *cols], {**headers, "inspect": ""}
    parts = [table(frame, title=title, columns=cols, headers=headers, float_fmt=",.2f",
                   max_rows=view.get("size", PAGE_SIZE[name]), sortable=True, cell_style=cell_style,
                   header_props={c: {"data-board-rule": c, "data-board-store": store} for c in cols
                                 if c != "inspect"})]
    size = view.get("size", PAGE_SIZE[name])
    first = view["page"] * size + 1
    pages = max(1, math.ceil(len(rows) / size))
    parts.append(html.Span(f"rows {first:,}–{first + len(shown) - 1:,} of {len(rows):,} · page {view['page'] + 1} "
                           f"of {pages} · sorted by {HEADERS.get(view['sort'], view['sort'])} "
                           f"{'high → low' if view['desc'] else 'low → high'}",
                           className="oven-pager-status"))
    # a new key per view makes React rebuild the table, clearing the " …" the sort click wrote
    return html.Div(parts, key=f"{view['sort']}-{view['desc']}-{view['page']}"), view


def pager(name: str, extra=()) -> html.Div:
    """The Dig tab's trade pager, for any board. Lives outside the replaced page."""
    small = {**btn_style(), "padding": "2px 8px", "fontSize": 11}
    return html.Div([
        html.Button("<<", id=f"oven-{name}-first", n_clicks=0, className="ref-btn", title="First page", style=small),
        html.Button("< prev", id=f"oven-{name}-prev", n_clicks=0, className="ref-btn", style=small),
        html.Button("next >", id=f"oven-{name}-next", n_clicks=0, className="ref-btn", style=small),
        html.Button(">>", id=f"oven-{name}-last", n_clicks=0, className="ref-btn", title="Last page", style=small),
        *extra,
    ], className="oven-pager")


def render_page(name: str, view: dict, path: str, by: str, min_trades, picked_input, picked_setup):
    min_trades = int(min_trades or 1)
    if name == "inputs":
        rows = inputs_rows(path, by, min_trades)
        return paged_table(name, rows, view, f"inputs · each input's best setup by {engine.RANKS[by]}")
    if name == "setups":
        rows = setups_rows(path, picked_input, by, min_trades)
        return paged_table(name, rows, view, f"{len(rows):,} setups with ≥{min_trades} trades")
    rows = trades_rows(path, picked_setup)
    return paged_table(name, rows, view, f"trades · {len(rows)} · P&L green gains, red losses")


# ---- views -------------------------------------------------------------------


def run_view(path: str, by: str, min_trades: int) -> tuple[html.Div, dict]:
    run = load_run(path)
    meta, board = run["meta"], run["board"]
    # just the columns the stats read: filtering all 41 copies a big board
    eligible = board.select("n_trades", "basis", "sharpe", "worst_half_sharpe").filter(pl.col("n_trades") >= min_trades)
    sharpe = eligible["sharpe"].drop_nulls()
    if not len(sharpe):
        return note(f"No setup has {min_trades}+ trades. Lower the minimum trades.", "warn"), default_view("inputs")
    # one row: where the setups' Sharpes sit, per signal basis and overall
    qs = {"10%": 0.1, "25%": 0.25, "median": 0.5, "75%": 0.75, "90%": 0.9, "99%": 0.99}
    quantiles = pl.DataFrame([
        {"setups": label, "n": len(s), **{k: s.quantile(q) for k, q in qs.items()}, "max": s.max()}
        for label, s in [("all", sharpe), *[(basis, eligible.filter(pl.col("basis") == basis)["sharpe"].drop_nulls())
                                            for basis in engine.BASES]] if len(s)])
    page, view = render_page("inputs", default_view("inputs"), path, by, min_trades, None, None)
    return html.Div([
        html.Div(style={**STATS_ROW, "borderBottom": f"1px solid {BORDER}", "marginBottom": 10}, children=[
            stat_block("target", meta["target"]), stat_block("inputs", f"{len(meta['inputs'])}"),
            stat_block("setups baked", f"{len(board):,}"),
            stat_block(f"with ≥{min_trades} trades", f"{len(eligible):,}"),
            stat_block("Sharpe > 0.5", f"{(sharpe > 0.5).sum():,}"),
            stat_block("both halves > 0.5", f"{(eligible['worst_half_sharpe'] > 0.5).sum():,}"),
            stat_block("best Sharpe", f"{sharpe.max():.2f}"),
            stat_block("trades", f"{meta['n_trades']:,}"), stat_block("baked", baked_at(meta["created_at"]))]),
        info("How to read these boards",
             "Each setup is one input, signal lookback, signal basis, entry scale and threshold, and exit. Every "
             "trade holds the portfolio target − changes β × input, with β frozen at entry; an input that isn't "
             "tradable trades the target alone. The basis is what the entry signal measures: 'levels' is the "
             "levels-OLS residual of the target on the input (rich/cheap vs the fit); 'portfolio' is that traded "
             "portfolio's own deviation from its mean, so its reversion is the trade's P&L. The model freezes at "
             "entry, so a trade exits only when prices move.",
             "Sharpe is annualised from daily mark-to-market P&L, flat days included. Worst-half Sharpe is the lower "
             "of the setup's Sharpe in the first and second half of its own sample: a setup that only worked in one "
             "era scores low. Best-trade share is the largest trade's share of total P&L.",
             "Click any column header to sort every row by it (click again to flip), and page with the buttons. "
             "Thousands of overlapping setups are searched, so the best of them look good partly by luck: prefer "
             "setups whose neighbours also pay, with both halves positive and no single trade carrying the total."),
        table(show(quantiles), title=f"Sharpe across setups with ≥{min_trades} trades", float_fmt=",.2f"),
        html.Div(page, id="oven-inputs-page"),
        pager("inputs"),
    ]), view


def setups_view(path: str, name: str, by: str, min_trades: int) -> tuple[html.Div, dict]:
    page, view = render_page("setups", default_view("setups"), path, by, min_trades, name, None)
    return html.Div([heading(f"setups · {FEATURE_LABELS.get(name, name)}"), html.Div(page, id="oven-setups-page"),
                     pager("setups")]), view


def _fmt(v, spec):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, spec)


def _slice(frame: pl.DataFrame, date_range) -> pl.DataFrame:
    if date_range is None:
        return frame
    start, end = (pd.Timestamp(d).date() for d in date_range)
    return frame.filter(pl.col("ts").is_between(start, end))


def signal_now(b: dict) -> float:
    """Today's reading of the setup's own signal, on its own scale."""
    sig = b["signal"]["resid" if b["setup"]["scale"] == "raw" else "z"]
    finite = sig.drop_nulls().drop_nans()
    return float(finite[-1]) if len(finite) else float("nan")


@dual_theme_charts
def charts_view(b: dict, window: str | None, date_range=None) -> list:
    """The Dig card's charts, one to a row: the traded portfolio, the target (both
    with trades), the entry signal, the input, cumulative P&L, the return
    distribution, betas, fit quality."""
    setup, target, name, frame, daily = b["setup"], b["target"], b["setup"]["input"], b["frame"], b["daily"]
    bars = None if date_range is not None else WINDOW_PRESETS[window or DEFAULT_WINDOW]
    raw = setup["scale"] == "raw"
    now = signal_now(b)
    fired = "short" if now > setup["entry"] else "long" if now < -setup["entry"] else "flat"
    sig_frame = pl.DataFrame({"resid": b["signal"]["resid"], "ou_z": b["signal"]["z"]})
    beta = b["latest"]["beta_changes"]
    traded = (f"{target} {'−' if beta >= 0 else '+'} {abs(beta):.2f} × {name}" if b["row"]["hedged"]
              else f"{target} alone")
    shown = frame.with_columns(pl.col("portfolio").alias(f"portfolio · {traded}"),
                               pl.Series("signal_half_life", b["signal"]["half_life"]))
    f = _slice(shown, date_range)
    pngs = [
        level_chart(shown, f"portfolio · {traded}", trades=b["portfolio_markers"],
                    open_entry=b["portfolio_open_entry"], window_bars=bars, date_range=date_range),
        level_chart(frame, target, trades=b["markers"], open_entry=b["open_entry"], window_bars=bars,
                    date_range=date_range),
        # signal_chart draws "resid" for the label "residual" and "ou_z" for any other label
        signal_chart(frame, sig_frame, "residual" if raw else f"{setup['basis']} z-score", setup["entry"],
                     window_bars=bars, date_range=date_range, fired=fired),
        input_chart(frame, name, window_bars=bars, date_range=date_range),
        pnl_chart(daily.select("ts", "cumulative_pnl"), window_bars=bars, date_range=date_range),
        return_distribution_chart(b["trades"].select(pl.col("pnl").alias("pnl_bps")), bins=40, density=True),
        # series_chart: yaxis_title names the right-hand axis, yaxis_right_title the left one (the `left` columns)
        series_chart(f.rename({"beta_changes": "beta_hedge"}), ["beta_levels", "beta_hedge", "corr126"],
                     f"levels beta · hedge beta ({engine.hedge_on(setup['hedge_fit'])}) · 126d corr", "corr",
                     left=["beta_levels", "beta_hedge"], yaxis_right_title="beta", window_bars=bars),
        series_chart(f.with_columns(  # a residual that barely reverts has a near-infinite half-life: leave those out
                         pl.when(pl.col("signal_half_life") <= 5 * setup["lookback"]).then(pl.col("signal_half_life"))
                         .otherwise(None).alias("signal_half_life")),
                     ["r2", "signal_half_life"], f"levels fit R² · {setup['basis']} residual half-life (≤ 5× lookback)",
                     "half-life (bars)", left=["r2"], yaxis_right_title="R²", window_bars=bars),
    ]
    return [chart_image(png, style=IMG) for png in pngs]


def window_row(window: str | None) -> list:
    """The Dig card's chart-window buttons and Copy, as styles keyed by window."""
    return [
        html.Span("Chart window", style={"fontSize": 10, "color": DIM, "textTransform": "uppercase",
                                         "marginRight": 2}),
        *[html.Button(k, id=f"oven-window-{k}", n_clicks=0, className="ref-btn", style=btn_style(primary=k == window))
          for k in WINDOW_PRESETS],
        html.Button("Copy", id="copy-charts-oven", n_clicks=0, className="ref-btn copy-charts-btn",
                    title="Copy all visible charts as one image", style={**btn_style(), "marginLeft": "auto"}),
        html.Span(id="copy-status-oven", style={"fontSize": 11, "color": DIM, "minWidth": 42}),
    ]


# the scatter fit windows: the setup's own lookback, then the same presets as the chart window
SCATTER_WINDOWS = ["lookback", *WINDOW_PRESETS]


@dual_theme_charts
def scatter_pair(b: dict, window: str) -> list:
    """The levels and changes scatters, fitted over ``window`` (a SCATTER_WINDOWS key)
    with the stretch of the same length before it in grey; All fits every day, with no grey."""
    target, name = b["target"], b["setup"]["input"]
    ts = b["frame"].select("ts", target, name).drop_nulls()["ts"]
    preset = WINDOW_PRESETS.get(window)
    if window == "lookback":
        days = b["setup"]["lookback"]
    elif preset == "YTD":
        days = int((ts.dt.year() == ts.max().year).sum())
    elif preset is None:  # All: regression_scatter wants 3 rows beyond its window (4 once changes drop a day)
        days = len(ts) - 4
    else:
        days = preset
    past = "none" if window == "All" else "previous"
    return [regression_scatter(b["frame"], target, name, basis, days, past) for basis in ("levels", "changes")]


def scatter_window_row(lookback: int, window: str) -> list:
    """The scatters' fit-window buttons."""
    return [
        html.Span("Fit window", style={"fontSize": 10, "color": DIM, "textTransform": "uppercase", "marginRight": 2}),
        *[html.Button(f"{lookback}d · lookback" if k == "lookback" else k, id=f"oven-scatter-{k}", n_clicks=0,
                      className="ref-btn", style=btn_style(primary=k == window)) for k in SCATTER_WINDOWS],
    ]


def detail_view(path: str, picked: dict, by: str, min_trades: int, window: str) -> tuple[html.Div, dict]:
    b = bundle(path, picked["input"], picked["sid"])
    setup, target, name, row, latest = b["setup"], b["target"], picked["input"], b["row"], b["latest"]
    trades, daily = b["trades"], b["daily"]
    if trades.is_empty() or row is None:
        return note("This setup has no trades.", "warn"), default_view("trades")
    now = signal_now(b)
    firing = abs(now) > setup["entry"]
    z_now, resid_now = (float(b["signal"][k].drop_nulls().drop_nans()[-1]) for k in ("z", "resid"))
    beta = latest["beta_changes"]
    on = engine.hedge_on(setup["hedge_fit"])
    hedge_text = (f"P&L: {target} {'−' if beta >= 0 else '+'} {abs(beta):.2f} × {name} ({on} β today; frozen "
                  f"per trade)" if row["hedged"] else f"P&L: {target} alone ({name} isn't tradable)")
    periods = b["years"].select("year", pl.col("pnl").alias("pnl_bps"), "active_days")
    # one trade row per monthly P&L row, so the two tables beside each other stand the same height
    page, view = render_page("trades", {**default_view("trades"), "size": max(len(periods), 5)}, path, by,
                             min_trades, name, picked)
    cost = float(b["meta"]["settings"].get("cost", engine.COST))
    reasons = exit_reasons(b, cost)
    sharpes = reasons["sharpe"].fill_nan(None).drop_nulls()
    reason_scale = float(sharpes.abs().max()) if len(sharpes) else 1.0
    board = load_run(path)["board"]

    card = html.Div(style={"border": f"1px solid {BORDER}", "background": PANEL, "padding": "14px 18px",
                           "marginBottom": 18}, children=[
        html.Div(style={"display": "flex", "alignItems": "baseline", "gap": 12, "marginBottom": 4}, children=[
            html.Span(f"{target} vs {name}", style={"fontSize": 15, "fontWeight": "bold", "color": ORANGE}),
            html.Span(describe(setup), style={"fontSize": 12, "color": DIM}),
            html.Span(hedge_text, style={"fontSize": 11, "color": DIM, "marginLeft": "auto", "fontStyle": "italic"}),
        ]),
        html.Div(style={"display": "flex", "gap": 10, "alignItems": "center", "flexWrap": "wrap", "margin": "4px 0"},
                 children=[
            html.Button("Send to dashboard", id="oven-promote", n_clicks=0, className="ref-btn",
                        title="Promote this setup to the dashboard as a live signal, run on oven's own engine",
                        style={**btn_style(primary=True), "padding": "3px 12px", "fontSize": 11}),
            html.Span(id="oven-promote-status", style={"fontSize": 11, "color": DIM}),
            html.Code(f'python -m dashboard.registry --oven "{path}" --input {name} --setup "{picked["sid"]}"',
                      style={"fontSize": 10, "color": DIM, "marginLeft": "auto", "userSelect": "all"}),
        ]),
        html.Div(style=STATS_ROW, children=[
            stat_block("reading", "short" if now > setup["entry"] else "long" if now < -setup["entry"] else "flat",
                       alert=firing),
            stat_block("open position", f"{b['position']['direction']} since {b['position']['entry_ts']} · "
                       f"{b['position']['pnl']:+.1f} bps · {b['position']['bars']} bars" if b["position"] else "flat",
                       alert=b["position"] is not None),
            stat_block(f"now · {setup['basis']} z / resid", f"{z_now:+.2f} / {resid_now:+.1f}"),
            stat_block(f"levels β / {on} hedge β", f"{latest['beta_levels']:+.3f} / {beta:+.3f}"),
            stat_block("r²", _fmt(latest["r2"], ".2f")),
            stat_block("half-life", _fmt(float(b["signal"]["half_life"][-1] or np.nan), ".1f") + "d"),
            stat_block("126d corr", _fmt(latest["corr126"], "+.2f")),
            stat_block("halves split", str(row["split_date"]))]),
        html.Div(style={**STATS_ROW, "borderTop": f"1px solid {BORDER}", "marginTop": 4, "paddingBottom": 14},
                 children=[
            stat_block("sharpe", _fmt(row["sharpe"], ".2f")),
            stat_block("halves", f"{_fmt(row['sharpe_h1'], '.2f')} / {_fmt(row['sharpe_h2'], '.2f')}"),
            stat_block("total pnl", f"{row['total_pnl']:+,.0f} bps"),
            stat_block("per year", f"{row['pnl_per_year']:+,.1f} bps"),
            stat_block("n trades", f"{row['n_trades']} · {row['trades_per_year']:.1f}/yr"),
            stat_block("hit rate", f"{row['hit_rate']:.0%}"),
            stat_block("avg / median", f"{row['avg_trade']:+.2f} / {trades['pnl'].median():+.2f}"),
            stat_block("episodes", "—" if row.get("n_episodes") is None else f"{row['n_episodes']}"),
            stat_block("profit factor", _fmt(row["profit_factor"], ".2f")),
            stat_block("max drawdown", f"{row['max_drawdown']:+,.1f} bps"),
            stat_block("calmar", _fmt(row["calmar"], ".2f")),
            stat_block("time in market", f"{row['time_in_market']:.0%}"),
            stat_block("best trade share", _fmt(row["best_trade_share"], ".0%"))]),
        html.Div(window_row(window), style={"display": "flex", "gap": 8, "marginBottom": 8, "alignItems": "center",
                                            "flexWrap": "wrap"}),
        html.Div(charts_view(b, window), id="card-charts-oven", className="oven-stack",
                 **{"data-copy-columns": "1"}),
        # the trades above the monthly P&L (see oven.css)
        html.Div(className="oven-trades-months", children=[
            html.Div(style={"minWidth": 0}, children=[
                html.Div(page, id="oven-trades-page"),
                pager("trades", extra=[html.Button("Snap chart to view", id="oven-snap", n_clicks=0,
                                                   className="ref-btn",
                                                   style={**btn_style(), "padding": "2px 8px", "fontSize": 11})]),
            ]),
            html.Div(pnl_heatmap(daily.filter(pl.col("ts").dt.year() >= periods["year"].min())
                                 .select("ts", pl.col("daily_pnl").alias("pnl_bps")), periods)),
        ]),
        html.Div(scatter_window_row(setup["lookback"], "lookback"),
                 style={"display": "flex", "gap": 8, "margin": "6px 0 8px", "alignItems": "center",
                        "flexWrap": "wrap"}),
        html.Div(scatter_pair(b, "lookback"), id="oven-scatters", className="oven-stack"),
    ])
    mechanics = html.Div([
        heading("trade mechanics"),
        note(f"Median closed-trade P&L: {trades['pnl'].median():,.2f} bps · of total P&L, the target leg made "
             f"{b['with_levels']['target_leg'].sum():+,.1f} bps and the hedge leg "
             f"{b['with_levels']['hedge_leg'].sum():+,.1f} bps", "dim"),
        table(show(reasons), title="Exit reasons · sharpe of only the trades that ended each way", float_fmt=",.2f",
              headers={"mean_pnl_bps": "avg trade", "total_pnl": "total pnl", "hit_rate": "hit",
                       "avg_held": "avg held", "share_of_pnl": "share of pnl"},
              cell_style=lambda col, value, row: (
                  {"textAlign": "left", **({"fontWeight": "bold"} if value == "all" else {})} if col == "reason"
                  else _diverging(value, reason_scale) if col == "sharpe" and isinstance(value, float)
                  and np.isfinite(value) else None)),
    ], style={"marginBottom": 18})
    peers = peer_correlations(path, setup, by, min_trades)
    return html.Div([card, mechanics, drivers_view(b, board, by, cost, peers), stop_view(b, cost)]), view


def resolution_table(b: dict, cost: float, table_rows: pl.DataFrame) -> html.Div:
    """Multi-resolution's numbers: each state's average trade (and count) and the Sharpe
    of holding only its trades (as the exit reasons table measures it)."""
    trades, setup = b["trades"], b["setup"]
    return split_table(table_rows, STATES, trades["pnl"].mean(),
                       f"this setup's {len(trades)} trades · avg trade · n, and sharpe, by each other horizon's "
                       f"{setup['basis']} z at entry (setup avg {trades['pnl'].mean():+.2f}, "
                       f"sharpe {subset_sharpe(b, trades, cost):.2f})",
                       {"other_horizon": "other horizon", "z_corr_at_entry": "z corr at entry",
                        "agree_minus_disagree": "agrees − disagrees",
                        **{f"sharpe_{s}": f"sharpe {s}" for s in STATES}})


def drivers_view(b: dict, board: pl.DataFrame, by: str, cost: float, peers: pl.DataFrame) -> html.Div:
    """What the setup's results rest on, as tables at full height: robustness (each knob
    moved alone; lookback x entry; overlap with other inputs) and when it works (entry
    state; what the other horizons said), with the Sharpe of holding only each bucket's
    trades."""
    setup, trades = b["setup"], b["trades"]
    horizon_rows = multi_resolution(trades, setup, lambda subset: subset_sharpe(b, subset, cost))
    share = subset_sharpe(b, trades, cost) / np.sqrt(3)
    column = {"display": "flex", "flexDirection": "column", "gap": 14, "minWidth": 0}
    robustness = html.Div([
        heading("robustness"),
        note(f"Is this setup a plateau or a spike? Each knob moved alone, everything else held at this setup "
             f"(outlined); a good setup sits among neighbours that also score.", "dim"),
        html.Div(sensitivity_view(board, setup, by), className="oven-full"),
        html.Div([score_grid_view(board, setup, by), peers_view(peers), gate_view(board, setup, by)],
                 className="oven-full", style={**column, "marginTop": 12}),
    ], style={"marginBottom": 18})
    when = html.Div([
        heading("when it works"),
        note(f"Which conditions at entry its trades paid in. A bucket's sharpe is lower than the setup's just for "
             f"holding fewer trades: a random third of them would score about {share:.2f}. 'agrees': that lookback "
             f"was also beyond ±{HORIZON_Z:g} z the same way; 'disagrees': beyond it the other way. Small buckets "
             f"are noise.", "dim"),
        html.Div([entry_state_view(b, cost),
                  resolution_table(b, cost, horizon_rows) if not horizon_rows.is_empty() else
                  note("This bake has no other horizons recorded. Re-bake with more than one signal lookback to "
                       "see what the other horizons said at each entry.", "dim")],
                 className="oven-full", style=column),
    ], style={"marginBottom": 18})
    return html.Div([robustness, when])


def snap_range(path: str, picked: dict, view: dict):
    """The dashboard's Snap chart to view: the dates of the trades on the visible page."""
    shown, _ = _sorted_page(trades_rows(path, picked), "trades", view or default_view("trades"))
    dates = [*shown["entry"].to_list(), *shown["exit"].to_list()]
    if not dates:
        return None
    return pd.Timestamp(min(dates)) - pd.offsets.BDay(SNAP_LEFT_BUFFER_BDAYS), pd.Timestamp(max(dates))


# ---- tabs --------------------------------------------------------------------


SMALL_BTN = {**btn_style(), "padding": "1px 8px", "fontSize": 10}


def loader(child) -> dcc.Loading:
    """The dashboard's logo loader, the previous content dimmed underneath."""
    return dcc.Loading(child, custom_spinner=shimmer_loader(image="guy.png"),
                       overlay_style={"visibility": "visible", "opacity": 0.35},
                       parent_className="dashboard-overview-loader")


def _all_none(prefix: str) -> html.Div:
    """The small all / none buttons under one multi-select."""
    return html.Div(style={"display": "flex", "gap": 6, "marginTop": -6, "marginBottom": 12}, children=[
        html.Button("all", id=f"{prefix}-all", n_clicks=0, className="ref-btn", style=SMALL_BTN),
        html.Button("none", id=f"{prefix}-none", n_clicks=0, className="ref-btn", style=SMALL_BTN),
    ])


def last_bake() -> dict:
    """The newest saved bake's target, inputs and settings: the Bake form opens with
    them, so it keeps what was baked last. {} before the first bake."""
    runs = engine.list_runs()
    if not runs:
        return {}
    meta = json.loads((runs[0] / "meta.json").read_text(encoding="utf-8"))
    return {"target": meta["target"], "inputs": meta["inputs"], **meta["settings"]}


def _kept(saved: dict, key: str, options, default) -> list:
    """The last bake's choices for one multi-select, minus any it no longer offers;
    the default for a knob that bake didn't have."""
    return [v for v in saved[key] if v in options] if key in saved else list(default)


def _multi(key: str, saved: dict) -> html.Div:
    label, options, default = GRID_CONTROLS[key]
    return html.Div([field(label, dcc.Dropdown(id=f"oven-{key}", value=_kept(saved, key, options, default), multi=True,
                                               options=[{"label": f"{v:g}", "value": v} for v in options])),
                     _all_none(f"oven-{key}")])


def bake_controls() -> html.Div:
    saved = last_bake()
    return html.Div([
        field("target", dcc.Dropdown(id="oven-target", clearable=False, options=TARGET_OPTIONS,
                                     value=next((o["value"] for o in TARGET_OPTIONS if o["value"] == saved.get("target")), "10s30s"))),
        field("inputs", dcc.Dropdown(
            id="oven-inputs", value=_kept(saved, "inputs", ALL_INPUTS, ALL_INPUTS), multi=True,
            options=[{"label": f"{FEATURE_LABELS.get(n, n)} · {n}", "value": n} for n in ALL_INPUTS],
            style={"maxHeight": 200, "overflowY": "auto"})),
        _all_none("oven-inputs"),
        html.Div(style={"display": "flex", "gap": 8, "marginBottom": 12}, children=[
            html.Button("Select all", id="oven-select-all", n_clicks=0, className="ref-btn",
                        title="Every input and every parameter value", style={**btn_style(), "flex": 1}),
            html.Button("Reset to defaults", id="oven-defaults", n_clicks=0, className="ref-btn",
                        style={**btn_style(), "flex": 1}),
        ]),
        section("Signal & entries", [
            html.Div([field("signal basis · what the entry signal measures", dcc.Dropdown(
                id="oven-bases", value=_kept(saved, "bases", engine.BASES, engine.BASES), multi=True,
                options=[{"label": f"{b} · {BASIS_TEXT[b]}", "value": b} for b in engine.BASES])),
                _all_none("oven-bases")]),
            *[_multi(k, saved) for k in ("lookbacks", "z_entries", "raw_entries")]]),
        section("Exits", [
            *[_multi(k, saved) for k in ("reverts", "hl_mults", "max_holds", "stops", "pnl_stops")]]),
        section("Sizing", [
            html.Div([field("sizing", dcc.Dropdown(
                id="oven-sizings", value=_kept(saved, "sizings", engine.SIZINGS, engine.SIZING_DEFAULT), multi=True,
                options=[{"label": f"{s} · {SIZING_TEXT[s]}", "value": s} for s in engine.SIZINGS])),
                _all_none("oven-sizings")]),
        ]),
        section("Fills & re-entry", [
            html.Div([field("fill", dcc.Dropdown(
                id="oven-fills", value=_kept(saved, "fills", engine.FILLS, engine.FILLS_DEFAULT), multi=True,
                options=[{"label": f"{f} · {FILL_TEXT[f]}", "value": f} for f in engine.FILLS])),
                _all_none("oven-fills")]),
            html.Div([field("re-arm · before the next entry, the signal is", dcc.Dropdown(
                id="oven-rearms", value=_kept(saved, "rearms", engine.REARMS, engine.REARMS_DEFAULT), multi=True,
                options=[{"label": f"{r} · {REARM_TEXT[r]}", "value": r} for r in engine.REARMS])),
                _all_none("oven-rearms")]),
        ]),
        section("Gates", [
            html.Div([field("conditions · none = no gate", dcc.Dropdown(
                id="oven-gate-conditions", value=_kept(saved, "gate_conditions", engine.GATE_CONDITIONS, []),
                multi=True,
                options=[{"label": c, "value": c} for c in engine.GATE_CONDITIONS])),
                _all_none("oven-gate-conditions")]),
            html.Div([field("buckets", dcc.Dropdown(
                id="oven-gate-buckets", value=_kept(saved, "gate_buckets", engine.GATE_BUCKETS, engine.GATE_BUCKETS_DEFAULT),
                multi=True,
                options=[{"label": b, "value": b} for b in engine.GATE_BUCKETS])),
                _all_none("oven-gate-buckets")]),
            field("bucket edges", dcc.Dropdown(id="oven-gate-mode", value=saved.get("gate_mode", "full"), clearable=False, options=[
                {"label": "full sample · fixed raw cut", "value": "full"},
                {"label": "point in time · no look-ahead", "value": "causal"}])),
        ], open=False),
        section("Hedge & costs", [
            _multi("hedge_lookbacks", saved),
            html.Div([field("hedge β method · fit on daily changes or on levels, over the hedge lookback", dcc.Dropdown(
                id="oven-hedge-fits", value=_kept(saved, "hedge_fits", engine.HEDGE_FITS, engine.HEDGE_FIT_DEFAULT),
                multi=True,
                options=[{"label": f"{h} · {HEDGE_FIT_TEXT[h]}", "value": h} for h in engine.HEDGE_FITS])),
                _all_none("oven-hedge-fits")]),
            field("cost · bps per round trip", dcc.Input(id="oven-cost", type="number", value=saved.get("cost", engine.COST), min=0,
                                                         step=0.1, style=INPUT)),
        ]),
        html.Div(id="oven-grid-size"),
        html.Button("Bake", id="oven-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%"}),
        html.Div(id="oven-run-note"),
    ])


def bake_tab() -> html.Div:
    # oven.css lays these out, so a phone can stack them
    return html.Div(className="oven-tab-body", children=[
        html.Div(className="oven-bake-grid", children=[
            bake_controls(),
            loading_panel("oven-bake-out", "oven", "baking"),
        ]),
    ])


def results_tab() -> html.Div:
    runs = run_options()
    return html.Div(className="oven-tab-body", children=[
        html.Div(className="oven-results-pickers", children=[
            field("saved bake", dcc.Dropdown(id="oven-run-pick", options=runs, clearable=False,
                                              value=runs[0]["value"] if runs else None)),
            field("rank by", dcc.Dropdown(id="oven-rank", value="sharpe", clearable=False,
                                          options=[{"label": v, "value": k} for k, v in engine.RANKS.items()])),
            field("min trades", dcc.Input(id="oven-min-trades", type="number", value=20, min=1, debounce=True,
                                          style=INPUT)),
        ]),
        loader(html.Div(id="oven-results")),
        loader(html.Div(id="oven-setups")),
        loader(html.Div(id="oven-detail")),
        dcc.Store(id="oven-input"),
        dcc.Store(id="oven-setup"),
        dcc.Store(id="oven-window", data=DEFAULT_WINDOW),
        *[dcc.Store(id=f"oven-{name}-{kind}") for name in PAGED for kind in ("view", "sort")],
        *[dcc.Store(id=f"oven-{section_id}-scrolled") for section_id in ("setups", "detail")],
    ])


def tabs() -> html.Div:
    return html.Div([
        dcc.Store(id="oven-session", data=uuid4().hex),
        dcc.Store(id="oven-seen-job"),
        dcc.Interval(id="oven-poll", interval=750),
        # the signal dashboard's folder tabs
        folder_tabs("oven-tabs", "bake", children=[
            dcc.Tab(label="Bake", value="bake", style=FOLDER_TAB, selected_style=FOLDER_TAB_SELECTED,
                    children=bake_tab()),
            dcc.Tab(label="Results", value="results", style=FOLDER_TAB, selected_style=FOLDER_TAB_SELECTED,
                    children=results_tab()),
        ]),
    ], className="research-bench oven-tight")


# ---- callbacks ---------------------------------------------------------------


def _clicked() -> bool:
    """A pattern-matched button really was clicked (re-rendered pickers fire with 0)."""
    return bool(ctx.triggered and ctx.triggered[0]["value"])


def register(app) -> None:
    choices = {"inputs": (ALL_INPUTS, ALL_INPUTS), "bases": (list(engine.BASES), list(engine.BASES)),
               "fills": (list(engine.FILLS), list(engine.FILLS_DEFAULT)),
               "rearms": (list(engine.REARMS), list(engine.REARMS_DEFAULT)),
               "gate-conditions": (list(engine.GATE_CONDITIONS), []),
               "gate-buckets": (list(engine.GATE_BUCKETS), list(engine.GATE_BUCKETS_DEFAULT)),
               "sizings": (list(engine.SIZINGS), list(engine.SIZING_DEFAULT)),
               "hedge-fits": (list(engine.HEDGE_FITS), list(engine.HEDGE_FIT_DEFAULT)),
               **{k: (opts, default) for k, (_label, opts, default) in GRID_CONTROLS.items()}}
    for key, (options, default) in choices.items():
        # one callback per control: its own all / none, and -- for the params, not the inputs --
        # the master Select all / Reset to defaults
        def _set(*_clicks, options=options, default=default, key=key):
            return {f"oven-{key}-all": list(options), "oven-select-all": list(options),
                    f"oven-{key}-none": [], "oven-defaults": list(default)}[ctx.triggered_id]

        # Select all leaves the inputs and gates alone: every gate multiplies the grid ~50x
        master = [] if key in ("inputs", "gate-conditions", "gate-buckets") else [
            Input("oven-select-all", "n_clicks"), Input("oven-defaults", "n_clicks")]
        app.callback(Output(f"oven-{key}", "value"),
                     Input(f"oven-{key}-all", "n_clicks"), Input(f"oven-{key}-none", "n_clicks"), *master,
                     prevent_initial_call=True)(_set)

    @app.callback(Output("oven-grid-size", "children"), Input("oven-target", "value"), Input("oven-inputs", "value"),
                  *[Input(f"oven-{k}", "value") for k in GRID_CONTROLS], Input("oven-bases", "value"),
                  Input("oven-sizings", "value"), Input("oven-fills", "value"), Input("oven-rearms", "value"),
                  Input("oven-gate-conditions", "value"), Input("oven-gate-buckets", "value"),
                  Input("oven-hedge-fits", "value"))
    def _grid_size(target, inputs, lookbacks, z, raw, reverts, hl_mults, holds, stops, pnl_stops, hedge_lbs, bases,
                   sizings, fills, rearms, gate_conditions, gate_buckets, hedge_fits):
        # the grid as _bake sends it, counted by the bake's own rules, duplicates left out
        bases = [b for b in engine.BASES if b in (bases or [])]
        fits = [h for h in engine.HEDGE_FITS if h in (hedge_fits or [])] or list(engine.HEDGE_FIT_DEFAULT)
        stops = stops or [0.0]
        # every config dimension but the entries and the stop
        rest = (len(reverts or []) * len(holds or []) * max(len(hl_mults or []), 1) * max(len(pnl_stops or []), 1)
                * max(len(sizings or []), 1) * max(len(fills or []), 1) * max(len(rearms or []), 1)
                * len(engine.gate_grid(gate_conditions or [], gate_buckets or [])))
        per_model = (len(z or []) + len(raw or [])) * len(stops) * rest
        sigma_free = len(raw or []) * (0 in stops) * rest  # raw entries with no sigma stop (engine.SIGMA_FREE)
        names = [i for i in dict.fromkeys(inputs or []) if i != target]
        setups, repeats = engine.bake_size(names, lookbacks or [], [int(h) for h in hedge_lbs or []], fits, bases,
                                           per_model, sigma_free)
        # a bake keeps one board row per setup (about 400 bytes in memory), not its trades
        ram_gb = setups * 400 / 1e9
        tone = "bad" if ram_gb > 40 else "warn" if ram_gb > 10 else "dim"
        text = (f"{setups:,} setups" + (f" · {repeats:,} duplicates skipped" if repeats else "")
                + f" · about {ram_gb:.1f} GB RAM for the board")
        if tone == "bad":
            text += " · too big for this machine; trim inputs or parameters"
        elif tone == "warn":
            text += " · big: the saved run and Results tab will be slower"
        return note(text, tone)

    @app.callback(Output("oven-run-note", "children"), Input("oven-run", "n_clicks"),
                  State("oven-target", "value"), State("oven-inputs", "value"),
                  *[State(f"oven-{k}", "value") for k in GRID_CONTROLS],
                  State("oven-cost", "value"), State("oven-bases", "value"), State("oven-sizings", "value"),
                  State("oven-fills", "value"), State("oven-rearms", "value"), State("oven-gate-conditions", "value"),
                  State("oven-gate-buckets", "value"), State("oven-gate-mode", "value"),
                  State("oven-hedge-fits", "value"),
                  prevent_initial_call=True)
    def _bake(_clicks, target, inputs, *grid):
        *lists, cost, bases, sizings, fills, rearms, gate_conditions, gate_buckets, gate_mode, hedge_fits = grid
        settings = dict(zip(GRID_CONTROLS, [sorted(v or []) for v in lists]), cost=float(cost or 0),
                        bases=[b for b in engine.BASES if b in (bases or [])],
                        sizings=[s for s in engine.SIZINGS if s in (sizings or [])] or ["flat"],
                        fills=[f for f in engine.FILLS if f in (fills or [])] or list(engine.FILLS_DEFAULT),
                        rearms=[r for r in engine.REARMS if r in (rearms or [])] or list(engine.REARMS_DEFAULT),
                        gate_conditions=[c for c in engine.GATE_CONDITIONS if c in (gate_conditions or [])],
                        gate_buckets=[g for g in engine.GATE_BUCKETS if g in (gate_buckets or [])],
                        gate_mode=gate_mode or "full",
                        hedge_fits=[h for h in engine.HEDGE_FITS if h in (hedge_fits or [])]
                        or list(engine.HEDGE_FIT_DEFAULT))
        settings["stops"] = settings["stops"] or [0.0]
        settings["hl_mults"] = settings["hl_mults"] or [0.0]
        settings["pnl_stops"] = settings["pnl_stops"] or [0.0]
        if not settings["bases"]:
            return note("Choose at least one signal basis.", "warn")
        inputs = [i for i in dict.fromkeys(inputs or []) if i != target]
        if not inputs:
            return note("Choose at least one input other than the target.", "warn")
        if not (settings["lookbacks"] and settings["hedge_lookbacks"] and (settings["z_entries"] or settings["raw_entries"])
                and settings["reverts"] and settings["max_holds"]):
            return note("The grid needs a signal lookback, a hedge lookback, an entry, a revert share and a max "
                        "hold.", "warn")
        try:
            jobs.submit("oven", f"bake {target} vs {len(inputs)} inputs", "oven.engine:oven_job",
                        target, inputs, settings)
        except jobs.JobRunning:
            return note("A bake is already running; its progress is shown on the right.", "warn")
        return note("Baking as a background job. It keeps running if you reload or leave this page; the result "
                    "opens on the Results tab when it finishes.", "dim")

    @app.callback(Output("oven-progress", "children"), Output("oven-run", "disabled"), Output("oven-run", "children"),
                  Input("oven-poll", "n_intervals"))
    def _progress(_tick):
        record = jobs.latest("oven")
        busy = bool(record) and record["status"] == "running"
        return (progress_view(jobs.progress_of("oven"), "baking") if record else "", busy,
                "Baking… (background job)" if busy else "Bake")

    @app.callback(Output("oven-bake-out", "children"), Output("oven-run-pick", "options"),
                  Output("oven-run-pick", "value"), Output("oven-tabs", "value"), Output("oven-seen-job", "data"),
                  Input("oven-poll", "n_intervals"), State("oven-seen-job", "data"), prevent_initial_call=True)
    def _finished(_tick, seen):
        record = jobs.latest("oven")
        if not record or record["status"] not in jobs.FINISHED or record["id"] == seen:
            return (no_update,) * 5
        if seen is None:  # first tick after a page load: remember what had already finished
            return no_update, no_update, no_update, no_update, record["id"]
        if record["status"] != "done":
            return (html.Div([note(record.get("error") or "The bake did not finish.", "bad"),
                              html.Pre(record.get("traceback") or "", style={"fontSize": 10, "whiteSpace": "pre-wrap"})]),
                    no_update, no_update, no_update, record["id"])
        path = record["result"]["run_path"]
        return (note(f"Done · {record['result']['summary']}. Opened on the Results tab.", "good"), run_options(), path,
                "results", record["id"])

    # Each step renders only on its own click, straight into its own section: the boards
    # never wait on a setup's charts, and nothing hangs off a chain of stores.
    @app.callback(Output("oven-results", "children"), Output("oven-setups", "children"),
                  Output("oven-detail", "children"), Output("oven-input", "data"), Output("oven-setup", "data"),
                  Output("oven-inputs-view", "data"),
                  Input("oven-run-pick", "value"), Input("oven-rank", "value"), Input("oven-min-trades", "value"))
    def _results(path, by, min_trades):
        if not path:
            return note("No bake yet: set one up on the Bake tab.", "dim"), "", "", None, None, None
        view, page_view = run_view(path, by, int(min_trades or 1))
        return view, "", "", None, None, page_view

    @app.callback(Output("oven-setups", "children", allow_duplicate=True),
                  Output("oven-detail", "children", allow_duplicate=True),
                  Output("oven-input", "data", allow_duplicate=True),
                  Output("oven-setups-view", "data", allow_duplicate=True),
                  Input({"type": "oven-input-pick", "index": ALL}, "n_clicks"),
                  State("oven-run-pick", "value"), State("oven-rank", "value"), State("oven-min-trades", "value"),
                  prevent_initial_call=True)
    def _pick_input(_clicks, path, by, min_trades):
        if not _clicked() or not path:
            return (no_update,) * 4
        name = ctx.triggered_id["index"]
        view, page_view = setups_view(path, name, by, int(min_trades or 1))
        return view, "", name, page_view

    @app.callback(Output("oven-detail", "children", allow_duplicate=True),
                  Output("oven-setup", "data", allow_duplicate=True),
                  Output("oven-trades-view", "data", allow_duplicate=True),
                  Output("oven-window", "data", allow_duplicate=True),
                  Input({"type": "oven-setup-pick", "index": ALL}, "n_clicks"),
                  State("oven-input", "data"), State("oven-run-pick", "value"), State("oven-rank", "value"),
                  State("oven-min-trades", "value"), State("oven-window", "data"), prevent_initial_call=True)
    def _pick_setup(_clicks, name, path, by, min_trades, window):
        if not _clicked() or not name or not path:
            return (no_update,) * 4
        picked = {"input": name, "sid": ctx.triggered_id["index"]}
        view, page_view = detail_view(path, picked, by, int(min_trades or 1), window or DEFAULT_WINDOW)
        return view, picked, page_view, window or DEFAULT_WINDOW

    # paging and server-side sorting, one callback per board
    for name in PAGED:
        def _page(*args, name=name):
            *_clicks, sort, view, path, by, min_trades, picked_input, picked_setup = args
            trigger = ctx.triggered_id
            if not path or (name != "inputs" and not picked_input) or (name == "trades" and not picked_setup):
                return no_update, no_update
            view = dict(view or default_view(name))
            if trigger == f"oven-{name}-sort":
                rule = (sort or {}).get("rule")
                if not rule:
                    return no_update, no_update
                view.update(desc=not view["desc"] if rule == view["sort"] else True, sort=rule, page=0)
            else:  # render_page clamps the page to what exists, so "last" can just overshoot
                button = trigger.rsplit("-", 1)[1]
                view["page"] = {"first": 0, "prev": view["page"] - 1, "next": view["page"] + 1,
                                "last": 10 ** 9}[button]
            return render_page(name, view, path, by, min_trades, picked_input, picked_setup)

        app.callback(Output(f"oven-{name}-page", "children"), Output(f"oven-{name}-view", "data", allow_duplicate=True),
                     *[Input(f"oven-{name}-{b}", "n_clicks") for b in ("first", "prev", "next", "last")],
                     Input(f"oven-{name}-sort", "data"), State(f"oven-{name}-view", "data"),
                     State("oven-run-pick", "value"), State("oven-rank", "value"), State("oven-min-trades", "value"),
                     State("oven-input", "data"), State("oven-setup", "data"), prevent_initial_call=True)(_page)

    # Send to dashboard: the same promotion as `python -m dashboard.registry --oven ...`
    @app.callback(Output("oven-promote-status", "children"), Input("oven-promote", "n_clicks"),
                  State("oven-setup", "data"), State("oven-run-pick", "value"), prevent_initial_call=True)
    def _promote(clicks, picked, path):
        if not clicks or not picked or not path:
            return no_update
        from dashboard.registry import LiveRegistry

        try:
            entry = LiveRegistry().promote_oven(path, picked["input"], picked["sid"])
        except Exception as exc:  # shown on the card rather than lost in the server log
            return note(f"Not sent: {exc}", "warn")
        return note(f"Sent · live as {entry['signal_id']} · refresh the dashboard to see it; Ref there pulls "
                    f"its data", "dim")

    # the scatters' fit window redraws only the two scatters
    @app.callback(Output("oven-scatters", "children"),
                  *[Output(f"oven-scatter-{k}", "style") for k in SCATTER_WINDOWS],
                  *[Input(f"oven-scatter-{k}", "n_clicks") for k in SCATTER_WINDOWS],
                  State("oven-setup", "data"), State("oven-run-pick", "value"), prevent_initial_call=True)
    def _scatter_window(*args):
        *clicks, picked, path = args
        if not any(clicks) or not picked or not path:
            return (no_update,) * (1 + len(SCATTER_WINDOWS))
        chosen = ctx.triggered_id.removeprefix("oven-scatter-")
        return (scatter_pair(bundle(path, picked["input"], picked["sid"]), chosen),
                *[btn_style(primary=(k == chosen)) for k in SCATTER_WINDOWS])

    # the Dig card's chart window and Snap chart to view redraw only the chart grid
    @app.callback(Output("card-charts-oven", "children", allow_duplicate=True), Output("oven-window", "data"),
                  *[Output(f"oven-window-{k}", "style") for k in WINDOW_PRESETS],
                  *[Input(f"oven-window-{k}", "n_clicks") for k in WINDOW_PRESETS],
                  State("oven-setup", "data"), State("oven-run-pick", "value"), prevent_initial_call=True)
    def _window(*args):
        *clicks, picked, path = args
        if not any(clicks) or not picked or not path:
            return (no_update,) * (2 + len(WINDOW_PRESETS))
        chosen = ctx.triggered_id.removeprefix("oven-window-")
        return (charts_view(bundle(path, picked["input"], picked["sid"]), chosen), chosen,
                *[btn_style(primary=(k == chosen)) for k in WINDOW_PRESETS])

    @app.callback(Output("card-charts-oven", "children", allow_duplicate=True),
                  *[Output(f"oven-window-{k}", "style", allow_duplicate=True) for k in WINDOW_PRESETS],
                  Input("oven-snap", "n_clicks"), State("oven-trades-view", "data"), State("oven-setup", "data"),
                  State("oven-run-pick", "value"), prevent_initial_call=True)
    def _snap(clicks, view, picked, path):
        if not clicks or not picked or not path:
            return (no_update,) * (1 + len(WINDOW_PRESETS))
        rng = snap_range(path, picked, view)
        if rng is None:
            return (no_update,) * (1 + len(WINDOW_PRESETS))
        return (charts_view(bundle(path, picked["input"], picked["sid"]), None, rng),
                *[btn_style() for _ in WINDOW_PRESETS])

    # bring a section into view when it fills in: it opens below a long board
    for section_id in ("setups", "detail"):
        app.clientside_callback(
            f"""function(children) {{
                if (children) setTimeout(() => document.getElementById('oven-{section_id}')
                    .scrollIntoView({{behavior: 'smooth', block: 'start'}}), 60);
                return window.dash_clientside.no_update;
            }}""",
            Output(f"oven-{section_id}-scrolled", "data"), Input(f"oven-{section_id}", "children"),
            prevent_initial_call=True)


def build_app():
    app = make_app(title="Oven", sliders=[], body=tabs, theme=True)
    register(app)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Oven: bake signals and dig through them")
    parser.add_argument("--port", type=int, default=8054)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--reload", action="store_true",
                        help="restart on saved source changes and refresh the browser (kills running bakes)")
    args = parser.parse_args()
    run(build_app(), port=args.port, host=args.host, reload=args.reload)


if __name__ == "__main__":
    main()
