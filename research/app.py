"""Research app.

    python -m research.app            # http://localhost:8052
    python -m research.app --port N
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import re
import threading

import psutil
import time
import traceback
from pathlib import Path
from uuid import uuid4

import polars as pl
import numpy as np
from stats import fit_lr
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

from dashboard.charts import (
    chart_image,
    dual_theme_all_charts,
    WINDOW_PRESETS,
    coverage_chart,
    gate_chart,
    regime_gate_chart,
    regime_loadings_chart,
    curve_fit_chart,
    hedge_weights_chart,
    ladder_chart,
    level_chart,
    regime_timeline_chart,
    series_chart,
    regression_scatter_chart,
    residual_bars_chart,
    xy_chart,
    scatter_chart,
)
from dataclasses import asdict
from research.regimes import REGIMES, STATES, RegimeParams, regime_column, regimes, with_regimes
from research.curve_pca import PCA_TENORS, PCA_WINDOWS, pca_curve
from research.regime_pca import ALL as RP_ALL, CUSTOM_CUTS, DRIVERS, FACTORS, MIN_DAYS, UNITS, regime_pca
from research.term_premium import CURVE as TP_CURVE, FLY as TP_FLY, TP_WINDOWS, term_premium
from research.inflation_carry import BREAKEVENS, HORIZONS, carry, carry_table, load_inflation
from research.sofr_ff import AHEADS as SF_AHEADS, LOOKBACKS as SF_LOOKBACKS, study as sofr_ff_study
from research.cta import TENORS as CTA_TENORS, study as cta_study
from research.cross_market import (LOOKBACKS as XM_LOOKBACKS, MARKETS as XM_MARKETS, TENORS as XM_TENORS,
                                   future_risk as xm_future_risk, study as cross_market_study)
from research.basis_basket import (CURVE_CHOICES as BASIS_CURVES, LOOKBACKS as BASIS_LOOKBACKS,
                                   ROOTS as BASIS_ROOTS, new_issue_history, study as basis_study)
from research.gamma import CFTC_LOOKBACKS as GAMMA_CFTC_LOOKBACKS, study as gamma_study
from research.strips import (HORIZONS as ST_HORIZONS, TENOR_BUCKETS as ST_BUCKETS, default_bond as st_default_bond,
                             scorecard as st_scorecard, study as strips_study, tenor_bucket as st_bucket,
                             tenor_series as st_tenor_series)

from research.panel import (
    BETA_LOOKBACK,
    CATALOG,
    START,
    PACKAGE_LEGS,
    TRADEABLE_LEGS,
    beta_package,
    structure_definition,
    VOLS,
    YIELDS,
    build_panel,
    dependent_leg,
    diagnostics,
    is_derived,
    parse_derived,
    resolve_target,
)
from research.dislocation import (BOARD_ROWS_SAVED, RANK_COLUMNS, RANK_RULES, REGIME_SCOPE, discovery_compact,
                                  discovery_memory_gb, placebo_scan)
from backtest.lab import REGIME_GATE_BUCKETS, gate_percentile_rank
from research.dislocation_backtest import detail_for, exit_cells, run_vector_grid, signal_frame, _entry_gate
from backtest.validation import event_overlap_diagnostics
from research.artifacts import append_details, save_run
from research.saved_runs import (board_rules, grid_spec, input_hash, list_exit_runs, list_runs, compare_run, load_board,
                                 load_run, run_path)
from research.saved_runs import target_definition, definition_match, target_label
from research import artifacts, jobs, progress as work
from research.preferences import load_controls, load_preferences, save_controls, save_preferences
from backtest.legacy import TradeDef
from utils.research_app import (
    BORDER, C0, C1, C2, DIM, FOLDER_TAB, FOLDER_TAB_SELECTED, FOLDER_TABS, ORANGE, PANEL, TEXT, folder_tabs, make_app, run,
    shimmer_loader, stat_block,
)
from utils.viz import table_div
from utils.bonds import bond_label

DEFAULT_TARGET = "10s20s30s"
DEFAULT_FEATURES: list[str] = []
BETA_LOOKBACKS = [63, 126, 189, 252, 504]
DEFAULT_CHART_WINDOW = "6M"
RESEARCH_CHART_MAX_WIDTH = "1120px"
CHART_IMG = {"width": "100%", "border": f"1px solid {BORDER}"}  # a chart PNG, shown with chart_image
DISLOCATION_BETA_LBS = [63, 126, 252]
DISLOCATION_RESIDUAL_LBS = [5, 10, 20, 40, 60, 100, 126]
DISLOCATION_NORM_LBS = [63, 126]
DISLOCATION_THRESHOLDS = [1.0, 1.5, 2.0, 2.5]
RAW_THRESHOLDS = [1.0, 2.0, 3.0, 5.0, 10.0, 15.0]
DISLOCATION_HORIZONS = [5, 10, 20, 40]
DISLOCATION_GATES = {
    "feature_level": "Feature · level",
    "feature_move20": "Feature · 20d change",
    "feature_vol20": "Feature · 20d volatility",
    "target_level": "Target · level",
    "target_move20": "Target · 20d change",
    "target_vol20": "Target · 20d volatility",
    "r2": "Model · R²",
    "beta": "Model · beta",
    "beta_cv": "Model · beta stability",
    "model_quality": "Model · quality",
    "beta_vol20": "Model · beta 20d volatility",
    "beta_mom10": "Model · beta 10d change",
    "r2_vol20": "Model · R² 20d volatility",
    "r2_mom10": "Model · R² 10d change",
    "resid_vol20": "Residual · 20d volatility",
    "resid_vol60": "Residual · 60d volatility",
    "resid_mom10": "Residual · 10d change",
    "resid_phi": "Residual · OU persistence",
    "resid_half_life": "Residual · OU half-life",
}
DEFAULT_DISLOCATION_GATES = [
    "feature_level", "feature_move20", "target_vol20",
    "r2", "beta", "beta_cv", "model_quality", "beta_vol20",
    "beta_mom10", "r2_vol20", "r2_mom10", "resid_vol20", "resid_mom10",
]
DISLOCATION_FIT_BASES = {
    "changes": "Changes · accumulated residual",
    "levels": "Levels · regression residual",
}

FEATURE_GROUPS = {
    "Treasury yields": sorted(YIELDS, key=lambda a: int(a[:-1])),
    "Curves & flies": sorted(name for name in CATALOG if name not in YIELDS),
    "Swap spreads": ["swsp2", "swsp5", "swsp10", "swsp20", "swsp30"],
    "Real rates & inflation": [
        "real5y", "real10y", "real30y", "be5", "be10", "be30",
    ],
    "SOFR OIS": ["sofr2", "sofr5", "sofr10", "sofr20", "sofr30"],
    "Mortgage": ["mtg_cc"],
    "Macro": ["dxy", "gold", "spx", "oil"],
    "Rate vol": sorted(VOLS),
}

FEATURE_LABELS = {
    **{name: f"{name[:-1]}Y Treasury yield" for name in YIELDS},
    "swsp2": "2Y Treasury swap spread",
    "swsp5": "5Y Treasury swap spread",
    "swsp10": "10Y Treasury swap spread",
    "swsp20": "20Y Treasury swap spread",
    "swsp30": "30Y Treasury swap spread",
    "real5y": "5Y real yield",
    "real10y": "10Y real yield",
    "real30y": "30Y real yield",
    "be5": "5Y breakeven inflation",
    "be10": "10Y breakeven inflation",
    "be30": "30Y breakeven inflation",
    "sofr2": "2Y SOFR OIS",
    "sofr5": "5Y SOFR OIS",
    "sofr10": "10Y SOFR OIS",
    "sofr20": "20Y SOFR OIS",
    "sofr30": "30Y SOFR OIS",
    "mtg_cc": "Fannie 30Y current-coupon yield",
    "dxy": "US dollar index",
    "gold": "Gold",
    "spx": "S&P 500",
    "oil": "WTI crude oil",
    **{
        name: f"{expiry} x {tenor}Y ATM normal vol"
        for name, (expiry, tenor) in VOLS.items()
    },
}

# Treasury curves read best by their names; single non-Treasury series by their labels.
TARGET_LABELS = {name: FEATURE_LABELS[name] if name in FEATURE_LABELS and name not in YIELDS else name
                 for name in CATALOG}


def _target_group(name: str) -> tuple[int, str]:
    """(order, group) of a catalog target, so the list reads Treasuries, curves, flies, then the rest."""
    legs = CATALOG[name].legs
    if name.startswith("swsp"):
        return 3, "Swap spread"
    if name.startswith("be"):
        return 4, "Breakeven"
    if name.startswith("real"):
        return 5, "TIPS"
    return {1: (0, "Treasury"), 2: (1, "Curve"), 3: (2, "Fly")}[len(legs)]


# Grouped, then by tenor (every number in the name, so 2s10s comes before 10s30s).
TARGET_OPTIONS = [
    {"label": f"{_target_group(n)[1]} · {TARGET_LABELS[n]}", "value": n}
    for n in sorted(CATALOG, key=lambda n: (_target_group(n)[0],
                                            [int(x) for x in re.findall(r"\d+", n)]))
]

TAB_STYLE, SELECTED_TAB_STYLE = FOLDER_TAB, FOLDER_TAB_SELECTED  # the signal dashboard's folder tabs
LABEL = {
    "color": DIM, "fontSize": 10, "fontWeight": "bold",
    "letterSpacing": "0.05em", "textTransform": "uppercase",
    "display": "block", "marginBottom": 6,
}
INPUT = {
    "width": "100%", "fontSize": 12, "fontFamily": "Arial, Helvetica, sans-serif",
    "padding": "5px 8px", "border": f"1px solid {BORDER}",
    "borderRadius": 3, "color": TEXT, "outline": "none",
}
HEADING = {"fontSize": 14, "fontWeight": "bold", "color": TEXT}


def btn_style(primary: bool = False) -> dict:
    return {
        "padding": "6px 14px", "fontSize": 12, "cursor": "pointer",
        "border": f"1px solid {ORANGE if primary else BORDER}",
        "background": ORANGE if primary else "#FFFFFF",
        "color": "#FFFFFF" if primary else TEXT,
        "borderRadius": 3,
    }


# ---- layout pieces ----------------------------------------------------------


def field(label: str, control) -> html.Div:
    if isinstance(control, dcc.Dropdown):
        if getattr(control, "multi", False):
            control.clearable = True
        options = getattr(control, "options", [])
        if options and all(isinstance(o.get("value"), (int, float)) for o in options):
            control.options = sorted(options, key=lambda o: o["value"])
    control.style = {"fontFamily": "Arial, Helvetica, sans-serif", "fontSize": 12,
                     **(getattr(control, "style", None) or {})}
    return html.Div([html.Span(label, style=LABEL), control],
                    id=f"{control.id}-field", className="research-field",
                    style={"marginBottom": 12, **({"display": "none"} if control.id in {"custom", "beta-lb"} else {})})


def note(text: str, tone: str = "dim") -> html.Div:
    colour = {"dim": DIM, "warn": ORANGE, "bad": C0, "good": C1}[tone]
    return html.Div(text, style={"fontSize": 11, "color": colour,
                                 "marginTop": 6, "lineHeight": 1.5})


TABLE_HEIGHT = 560  # about 20 rows under a sticky header; the rest scrolls


def info(summary: str, *text: str) -> html.Details:
    """Explanatory text folded behind a one-line summary."""
    return html.Details([html.Summary(summary), *[note(t, "dim") for t in text]],
                        className="research-info")


def section(title: str, children: list, open: bool = True) -> html.Details:
    """A collapsible group of controls."""
    return html.Details([html.Summary(title), html.Div(children, className="research-section-body")],
                        open=open, className="research-section")


def table(df, title=None, **kwargs) -> html.Div:
    """House table that shows about 20 rows and scrolls for the rest."""
    kwargs["table_style"] = {"minWidth": 0, **(kwargs.get("table_style") or {})}  # as wide as its contents
    return table_div(df, title=title, max_rows=kwargs.pop("max_rows", 2000), max_height=TABLE_HEIGHT, **kwargs)


def heading(text: str, right=None) -> html.Div:
    kids = [html.Div(text.upper(), style=HEADING)]
    if right is not None:
        kids.append(html.Div(right, style={"marginLeft": "auto"}))
    return html.Div(kids, style={"display": "flex", "alignItems": "center",
                                 "gap": 12, "marginBottom": 12})


def loader(child) -> dcc.Loading:
    """The logo loader, the previous content dimmed underneath."""
    return dcc.Loading(child, custom_spinner=shimmer_loader(image="guy.png"),
                       overlay_style={"visibility": "visible", "opacity": 0.35},
                       parent_className="dashboard-overview-loader")


def loading_panel(output_id: str, task: str, caption: str) -> html.Div:
    return html.Div([
        dcc.Loading(html.Div(id=output_id),
                    # Progress owns the logo and log as one positioned unit.
                    custom_spinner=html.Div(),
                    overlay_style={"visibility": "visible", "opacity": 0.35},
                    parent_className="research-panel-loader"),
        html.Div(id=f"{task}-progress", role="status"),
    ])


def progress_view(state: dict, caption: str):
    if not state:
        return ""
    done, total = state["done"], state["total"]
    failed = state["message"].startswith("Failed:")
    finished = state["message"].startswith(("Completed ·", "Failed:"))
    fraction = min(1.0, max(0.0, done / total)) if total else None
    count = f"{done:,} / {total:,} · {fraction:.0%}" if total else "Working"
    elapsed = state["elapsed"]
    clock = f"{int(elapsed)//60}:{int(elapsed)%60:02d}"
    phase_elapsed = state.get("phase_elapsed", elapsed)
    eta_seconds = phase_elapsed / done * (total-done) if total and 2 <= done < total else None
    eta = ""
    if eta_seconds is not None:
        eta = (f" · ~{eta_seconds / 3600:.1f}h remaining" if eta_seconds >= 3600 else
               f" · ~{eta_seconds / 60:.0f}m remaining" if eta_seconds >= 60 else
               f" · ~{eta_seconds:.0f}s remaining")
    bar = html.Div(html.Div(className="research-work-bar-fill", style={
        "width": f"{fraction * 100:.1f}%" if fraction is not None else "28%",
    }), className="research-work-bar", role="progressbar", **{
        "aria-label": caption, "aria-valuemin": "0", "aria-valuemax": "100",
        **({"aria-valuenow": str(round(fraction * 100))} if fraction is not None else {}),
    })
    content = [
        html.Div(f"Stopped · {clock} elapsed" if failed else f"{count} · {clock} elapsed{eta}",
                 className="research-work-count"),
        *([] if failed else [bar]),
        html.Div([html.Div(line, className="research-work-line", title=line,
                          key=str(state.get("message_count", len(state['history'])) - len(state['history']) + i),
                          **{"data-line-id": str(state.get("message_count", len(state['history'])) - len(state['history']) + i)})
                  for i, line in enumerate(state["history"])],
                 className="research-work-log", tabIndex=0,
                 title="Scroll up for earlier messages (latest 200 retained)",
                 **{"aria-label": "Progress history, newest messages at the bottom",
                    "data-log-key": caption, "data-run-id": str(state.get('started', ''))}),
    ]
    if finished:
        return html.Details([html.Summary(state["message"]), *content], className="research-work-finished")
    return html.Div([shimmer_loader(image="guy.png", caption=caption), *content],
                    className="research-work-status", **{"aria-live": "polite"})


def stub_tab(title: str, needs: list[str]) -> html.Div:
    return html.Div(style={"padding": "18px 24px", "maxWidth": 860}, children=[
        heading(title),
        html.Div(id=f"{title.lower().replace(' ', '-')}-context"),
        note("Not built yet. Load a panel on the Setup tab first; this tab "
             "will read it. Outstanding before it can be trusted:"),
        html.Ul([html.Li(n, style={"fontSize": 12, "color": TEXT,
                                   "marginBottom": 7}) for n in needs],
                style={"marginTop": 10, "lineHeight": 1.6}),
    ])


EXIT_CHOICES = {
    "time-stops": ([5, 10, 20, 40, 60], [3, 5, 10, 15, 20, 30, 40, 60, 80, 100]),
    "bands": ([0.0, 0.25], [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 2., 3., 5., 10., 15., 20.]),
    "revert-fracs": ([0.25, 0.5, 0.75, 1.0], [0.25, 0.5, 0.75, 1.0]),
    "half-lives": ([0.5, 0.75, 1.0, 1.5, 2.0, 3.0], [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]),
    "caps": ([0.0], [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]),
    "signal-stops": ([0.0], [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]),
    "stops": ([15.0], [0.0, 10.0, 15.0, 25.0, 40.0, 60.0]),
    "max-half-lives": ([0.0], [0.0, 5.0, 10.0, 20.0, 40.0, 60.0, 100.0]),
}


def exit_controls(prefix: str, styles: list, overrides: dict | None = None) -> list:
    """The exit menu shared by discovery and Trade mechanics.

    Same styles, parameters, caps and stops in both, so a discovery row's exit
    is one Trade mechanics can reproduce and refine exactly. 0 means none for
    caps and stops.
    """
    overrides = overrides or {}

    def multi(label, key):
        value, choices = overrides.get(key, EXIT_CHOICES[key])
        return field(label, dcc.Dropdown(
            id={("dis", "time-stops"): "dis-horizons", ("bt", "stops"): "bt-stop"}.get((prefix, key), f"{prefix}-{key}"),
            value=value, multi=True, clearable=False,
            options=[{"label": "none" if v == 0 and key in ("caps", "signal-stops", "stops", "max-half-lives")
                      else str(v), "value": v}
                     for v in choices]))

    return [
        field("exit styles", dcc.Checklist(
            id=f"{prefix}-exit-styles", value=styles,
            options=[
                {"label": " time stop (bars)", "value": "time"},
                {"label": " residual band (signal units)", "value": "band"},
                {"label": " reversion fraction", "value": "revert_frac"},
                {"label": " entry half-life multiple", "value": "half_life_frac"},
            ],
            labelStyle={"display": "block", "fontSize": 12, "marginBottom": 4, "color": TEXT},
            inputStyle={"marginRight": 5})),
        multi("time stops (bars)", "time-stops"),
        multi("exit bands (signal units)", "bands"),
        multi("reversion fractions", "revert-fracs"),
        multi("half-life multiples", "half-lives"),
        multi("half-life cap on band / reversion exits (× entry half-life)", "caps"),
        multi("signal stop (signal units beyond entry)", "signal-stops"),
        multi("hard stops (bp)", "stops"),
        multi("max entry half-life (days): enter only if the residual reverts this fast", "max-half-lives"),
        info("About the exits",
             "Time exits hold a fixed number of bars. Band exits leave when the signal comes back inside the band "
             "(0 = back to equilibrium). Reversion fraction leaves once that share of the entry dislocation has "
             "reverted. Half-life multiple holds for that multiple of the half-life estimated at entry.",
             "The half-life cap bounds band and reversion exits at that multiple of the entry half-life, so a trade "
             "that never reverts cannot sit forever. The signal stop leaves when the dislocation extends that far "
             "beyond where it was entered (the relationship breaking); hard stops are a P&L loss in bp.",
             "Max entry half-life skips entries where the residual's fitted half-life at the signal is longer than "
             "that (or it is not mean-reverting at all): a residual that takes 100 days to halve, or trends, is not "
             "a dislocation, and a half-life exit on it would hold for years."),
    ]


def dislocation_tab() -> html.Div:
    """Discovery by real backtests, then trade-mechanics testing for one selected row."""
    def multi(label, id_, value, choices):
        return field(label, dcc.Dropdown(
            id=id_, value=value, multi=True, clearable=False,
            options=[{"label": str(v), "value": v} for v in sorted(set(value) | set(choices))]))

    lookbacks = [20, 40, 60, 100, 130, 140, 190, 252, 360, 410, 504]
    controls = [
        section("Signal model", [
            field("signals", dcc.Dropdown(id="dis-signal", value=["normalized"], multi=True, clearable=False,
                options=[{"label": "Residual / rolling std", "value": "normalized"},
                         {"label": "OU z-score", "value": "ou_z"},
                         {"label": "Raw residual (target units)", "value": "raw"}])),
            field("regression basis", dcc.Checklist(
                id="dis-fit-on", value=["changes", "levels"],
                options=[{"label": label, "value": value} for value, label in DISLOCATION_FIT_BASES.items()],
                labelStyle={"display": "block", "fontSize": 12, "marginBottom": 4, "color": TEXT},
                inputStyle={"marginRight": 5})),
            multi("regression beta lookbacks", "dis-beta-lbs", DISLOCATION_BETA_LBS, lookbacks),
            multi("residual windows (changes basis)", "dis-residual-lbs", DISLOCATION_RESIDUAL_LBS, lookbacks),
            multi("normalization / OU lookbacks", "dis-norm-lbs", DISLOCATION_NORM_LBS, lookbacks),
            info("About the signals and bases",
                 "All signals start from the same residual r. Scaled residual = r / rolling std(r). "
                 "OU z = (r - fitted OU equilibrium) / rolling std(r). Raw uses r directly in target units.",
                 "Changes fits daily moves and accumulates the unexplained part over the residual window. "
                 "Levels uses the level-regression residual, so it has no residual window (shown as —).",
                 "For raw signals the normalization / OU window only affects OU gates, so raw cells repeat across it."),
        ]),
        section("Entries", [
            multi("entry thresholds (z)", "dis-thresholds", DISLOCATION_THRESHOLDS, [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]),
            field("raw entry thresholds (target units)", dcc.Dropdown(
                id="dis-raw-thresholds", value=RAW_THRESHOLDS, multi=True, clearable=False,
                options=[{"label": str(v), "value": v} for v in [.5, 1., 2., 3., 5., 10., 15., 20., 25., 40., 50.]])),
            field("minimum discovery-period trades", dcc.Input(id="dis-min-events", type="number", value=30, min=5, step=5, style=INPUT)),
            info("How discovery trades",
                 "Every cell is a real backtest: enter on the first threshold crossing, hold one position at a time, "
                 "and leave by the exit rule chosen under Exits, with the fills, costs and entry-frozen beta weights "
                 "below. Pick a row to carry its exact trade into Trade mechanics and refine it there."),
        ]),
        section("Exits", exit_controls("dis", ["time"], {
            "time-stops": (DISLOCATION_HORIZONS, EXIT_CHOICES["time-stops"][1]),
            "bands": ([0.0], EXIT_CHOICES["bands"][1]),
            "revert-fracs": ([0.5], EXIT_CHOICES["revert-fracs"][1]),
            "half-lives": ([1.0], EXIT_CHOICES["half-lives"][1]),
            "stops": ([0.0], EXIT_CHOICES["stops"][1]),
        })),
        section("Gates", [
            field("gate conditions", dcc.Dropdown(
                id="dis-gates", value=DEFAULT_DISLOCATION_GATES, multi=True, clearable=True,
                options=[{"label": label, "value": name} for name, label in DISLOCATION_GATES.items()])),
            html.Div(style={"display": "flex", "gap": 7, "marginTop": -6, "marginBottom": 12}, children=[
                html.Button("All", id="dis-gates-all", n_clicks=0, className="ref-btn", style=btn_style()),
                html.Button("None", id="dis-gates-none", n_clicks=0, className="ref-btn", style=btn_style()),
                html.Span("None = ungated only", style={"fontSize": 10, "color": DIM, "alignSelf": "center"}),
            ]),
            field("gate percentile lookbacks", dcc.Dropdown(
                id="dis-gate-windows", value=[126, 252, 504], multi=True, clearable=False,
                options=[{"label": str(v), "value": v} for v in [126, 252, 504, 756, 1260, 1764]])),
            field("macro regime gates", dcc.Checklist(
                id="dis-regimes", value=[],
                options=[{"label": f" {spec['title']} ({' / '.join(STATES[name])})", "value": name}
                         for name, spec in REGIMES.items()],
                labelStyle={"display": "block", "fontSize": 12, "marginBottom": 4, "color": TEXT},
                inputStyle={"marginRight": 5})),
            field("minimum regime episodes (discovery period)", dcc.Dropdown(
                id="dis-min-episodes", value=3, clearable=False,
                options=[{"label": str(v), "value": v} for v in (1, 2, 3, 5, 8)])),
            info("About gates",
                 "Each checked condition is ranked against its own trailing history (causal percentiles) and "
                 "adds 12 regime buckets per lookback. Ungated cells are always included. Percentile gates need "
                 "126 valid observations, so lookbacks must be at least 126.",
                 "Macro regime gates add one gate per regime state (e.g. policy cycle: hiking), defined exactly as "
                 "on the Regimes tab with its current settings. A state seen in fewer separate episodes than the "
                 "minimum during the discovery period gets no gate: one era cannot tell a lasting edge from luck. "
                 "The board's episodes column says how many episodes each regime gate rests on."),
        ], open=False),
        section("Costs & execution", [
            field("round-trip cost (bp)", dcc.Dropdown(id="dis-cost", value=0.1, clearable=False,
                options=[{"label": str(v), "value": v} for v in [0.0, 0.1, 0.25, 0.5, 1.0]])),
            field("execution", dcc.Dropdown(id="dis-lag", value=1, clearable=False,
                options=[{"label": "Next observation (signal known before fill)", "value": 1},
                         {"label": "Same observation (optimistic diagnostic)", "value": 0}])),
        ]),
        section("Sample & validation", [
            field("discovery period", dcc.Dropdown(id="dis-train", value=0.7, clearable=False,
                options=[{"label": "First 70%; hold out later 30%", "value": 0.7},
                         {"label": "First 80%; hold out later 20%", "value": 0.8},
                         {"label": "Full history (exploratory)", "value": 1.0}])),
            field("cross-validation blocks", dcc.Dropdown(id="dis-cv", value=0, clearable=False,
                options=[{"label": "Off", "value": 0}, *[{"label": f"{k} blocks", "value": k} for k in (3, 5, 8, 10)]])),
            field("rank by", dcc.Dropdown(id="dis-rank", value="family", clearable=False,
                options=[{"label": label, "value": value} for value, label in RANK_RULES.items()])),
            field("placebo runs (feature scrambled; each reruns the whole grid)", dcc.Dropdown(
                id="dis-placebo", value=0, clearable=False,
                options=[{"label": "Off", "value": 0}, *[{"label": str(k), "value": k} for k in (5, 10, 25, 50)]])),
            field("regime placebo runs (regime calendar shifted; reruns only its gates)", dcc.Dropdown(
                id="dis-regime-placebo", value=10, clearable=False,
                options=[{"label": "Off", "value": 0}, *[{"label": str(k), "value": k} for k in (5, 10, 25)]])),
            info("About validation",
                 "Ranking only ever uses the discovery period; the held-out later period is reported, never ranked on.",
                 "Cross-validation splits the discovery period into blocks, dropping the first longest-holding-period "
                 "bars after each boundary so no trade is scored in a block it was not opened in. Each cell gets its "
                 "block Sharpes; the selection checks then ask whether picking the top cell on some blocks picks a "
                 "good cell on a block it never saw (out-of-fold, and walk-forward using earlier blocks only).",
                 "Placebo runs rerun the whole grid with the feature's daily changes circularly shifted, which keeps "
                 "its behaviour but breaks any link to the target. If the real top score does not beat the "
                 "placebos' top scores, the search is finding noise. Each placebo costs one full discovery run, "
                 "and when the cross-validation checks already pass it rarely changes the verdict.",
                 "Regime placebo runs test the macro regime gates: each regime's daily states are rotated in time "
                 "(same episodes and lengths, wrong dates) and only that regime's gates are rerun, so they are "
                 "cheap. A regime gate is worth trusting when its best score beats its shifted calendars."),
        ]),
        html.Div(style={"display": "flex", "flexWrap": "wrap", "gap": 8, "alignItems": "center", "margin": "4px 0 6px"}, children=[
            html.Button("Select all sweep options", id="dis-select-all", n_clicks=0, className="ref-btn", style=btn_style()),
        ]),
        info("What Select all does",
             "Selects every discovery and exit-grid option. Keeps target, feature, data split, costs, validation and "
             "execution unchanged, and does not start a run."),
        html.Div(id="dis-grid-size"),
        html.Button("Run discovery", id="dis-run", n_clicks=0,
                    className="ref-btn", style={**btn_style(primary=True), "width": "100%", "marginTop": 6}),
        html.Div(id="dis-run-info"),
        section("Saved discovery runs", [
            dcc.Checklist(id="dis-saved-other", value=[], options=[{"label": " Include other / unverified target definitions", "value": "show"}],
                          style={"fontSize": 11, "marginBottom": 8}),
            field("same target definition / feature", dcc.Dropdown(id="dis-saved-run", options=[],
                  placeholder="Load a panel to find saved runs")),
            html.Div(id="dis-saved-summary"),
            html.Button("Open saved run", id="dis-saved-open", n_clicks=0, className="ref-btn", style=btn_style()),
            note("Opens the original snapshot. Run discovery always starts a fresh run.", "dim"),
        ], open=False),
        dcc.Store(id="dis-saved-query"),
    ]
    return remember_controls(html.Div(style={"padding": "18px 24px"}, children=[
        html.Div([
            html.Div(id="dis-context", style={"flex": "1 1 auto", "minWidth": 0}),
            field("feature (several loaded: choose one)", dcc.Dropdown(id="dis-feature", value=None, clearable=False,
                                                                      options=[], style={"width": 260})),
        ], className="research-banner"),
        heading("dislocation discovery"),
        html.Div(style={"display": "grid", "gridTemplateColumns": "320px minmax(0, 1fr)",
                        "gap": 26, "alignItems": "start"}, children=[
            html.Div(controls, className="research-controls"),
            loading_panel("dis-out", "dis", "searching"),
        ]),
        html.Div(style={"borderTop": f"1px solid {BORDER}", "marginTop": 24,
                        "paddingTop": 18}, children=[
            heading("trade mechanics"),
            html.Div(style={"display": "grid", "gridTemplateColumns": "320px minmax(0, 1fr)",
                            "gap": 26, "alignItems": "start"}, children=[
                dislocation_backtest_controls(),
                html.Div([loading_panel("bt-out", "bt", "backtesting"), html.Div(id="bt-detail")]),
            ]),
        ]),
        dcc.Store(id="dis-board"),
        dcc.Store(id="dis-sort"),
        dcc.Store(id="dis-candidate"),
        dcc.Store(id="bt-grid"),
        dcc.Store(id="bt-sort"),
        dcc.Store(id="controls-saved"),
        dcc.Store(id="dis-rendered"),
        dcc.Store(id="bt-rendered"),
        dcc.Store(id="dis-ready"),
        dcc.Store(id="bt-ready"),
    ]), load_controls())


REMEMBERED = [
    "dis-signal", "dis-fit-on", "dis-beta-lbs", "dis-residual-lbs", "dis-norm-lbs", "dis-thresholds",
    "dis-raw-thresholds", "dis-min-events", "dis-exit-styles", "dis-horizons", "dis-bands", "dis-revert-fracs",
    "dis-half-lives", "dis-caps", "dis-signal-stops", "dis-stops", "dis-max-half-lives", "dis-gates",
    "dis-gate-windows", "dis-cost",
    "dis-lag", "dis-train", "dis-cv", "dis-rank", "dis-placebo",
    "bt-entry-zs", "bt-exit-styles", "bt-time-stops", "bt-bands", "bt-revert-fracs", "bt-half-lives", "bt-caps",
    "bt-signal-stops", "bt-stop", "bt-max-half-lives", "bt-cost", "bt-lag",
    "weighting", "beta-lb", "custom-kind", "custom-leg-1", "custom-leg-2", "custom-leg-3",
    "fv-pca-tenors", "fv-pca-start", "fv-pca-window", "fv-pca-factors", "tp-start", "tp-lookback",
    "rp-regime", "rp-cut", "rp-low", "rp-high", "rp-tenors", "rp-days", "rp-size", "rp-start",
    "infl-horizon", "infl-start",
    "sf-ahead", "sf-lookback", "sf-adjust", "sf-entry", "sf-exit", "sf-hold", "sf-cost", "cta-tenor", "cta-start",
    "gm-start", "gm-cftc-lookback",
    "reg-start", "reg-pricing", "reg-vol-window", "reg-vol-rank", "reg-vol-bands", "reg-oil-window", "reg-oil-bands",
    "reg-infl-bands", "dis-regimes", "dis-min-episodes", "dis-regime-placebo",
    "reg-confirm",
]


def remember_controls(tree, saved: dict):
    """Give each REMEMBERED control its last saved value, if that value is still offered.

    Values no longer among a control's options are dropped; a multi-select
    left empty, or a single choice that is gone, keeps its default. The
    walk sets values in place and returns the tree.
    """
    def visit(node):
        if not hasattr(node, "to_plotly_json"):
            return
        key = getattr(node, "id", None)
        if isinstance(key, str) and key in REMEMBERED and key in saved:
            value, options = saved[key], getattr(node, "options", None)
            if options is None:  # free inputs (e.g. minimum trades)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    node.value = value
            else:
                allowed = [o["value"] if isinstance(o, dict) else o for o in options]
                if isinstance(node.value, list) and isinstance(value, list):
                    kept = [v for v in value if v in allowed]
                    if kept or not value:
                        node.value = kept
                elif not isinstance(node.value, list) and value in allowed:
                    node.value = value
        children = getattr(node, "children", None)
        for child in children if isinstance(children, (list, tuple)) else [children]:
            visit(child)
    visit(tree)
    return tree


def dislocation_backtest_controls() -> html.Div:
    """Controls deliberately limited to execution choices, not model refitting."""
    def multi(label, id_, value, choices):
        return field(label, dcc.Dropdown(id=id_, value=value, multi=True, clearable=False,
                                         options=[{"label": str(v), "value": v} for v in choices]))

    return html.Div(className="research-controls", children=[
        html.Div(id="bt-candidate", children=note(
            "Pick a discovery row's Backtest button to freeze its relationship and gate.", "dim")),
        html.Button("Select all", id="bt-select-all", n_clicks=0, className="ref-btn",
                    style={**btn_style(), "marginBottom": 8}),
        section("Entries", [
            multi("entry thresholds (selected signal units)", "bt-entry-zs", [0.5],
                  [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 5., 10., 15., 20., 25., 40., 50.]),
        ]),
        section("Exits & stops", exit_controls("bt", ["time", "band", "revert_frac", "half_life_frac"])),
        section("Costs & execution", [
            field("round-trip cost (bp)", dcc.Dropdown(
                id="bt-cost", value=0.1, clearable=False,
                options=[{"label": str(v), "value": v} for v in [0.0, 0.1, 0.25, 0.5, 1.0]])),
            field("execution", dcc.Dropdown(id="bt-lag", value=1, clearable=False,
                options=[{"label": "Next observation (signal known before fill)", "value": 1},
                         {"label": "Same observation (optimistic diagnostic)", "value": 0}])),
        ]),
        html.Button("Run backtest grid", id="bt-run", n_clicks=0,
                    className="ref-btn", style={**btn_style(primary=True), "width": "100%"}),
        html.Div(id="bt-run-info"),
        section("Saved backtest grids", [
            field("saved grid", dcc.Dropdown(id="bt-saved-run", options=[], placeholder="No saved grids yet")),
            html.Button("Open saved grid", id="bt-saved-open", n_clicks=0, className="ref-btn", style=btn_style()),
            note("Reopens a grid's saved results; inspecting a configuration reruns it exactly.", "dim"),
        ], open=False),
    ])


# ---- setup tab --------------------------------------------------------------


def _valid_derived(name: str) -> bool:
    try:
        return parse_derived(name).name == name
    except ValueError:
        return False


CUSTOM_LEG_ROLES = {"spread": ["short leg (−1)", "long leg (+1)"],
                    "fly": ["wing (−1)", "belly (+2)", "wing (−1)"]}


def custom_builder() -> html.Div:
    """Pick a structure and its legs; the custom definition below is written from them."""
    legs = [{"label": f"{leg} · {FEATURE_LABELS.get(leg, leg)}", "value": leg} for leg in TRADEABLE_LEGS]
    return html.Div([
        field("custom structure", dcc.RadioItems(
            id="custom-kind", value="fly", inline=True,
            options=[{"label": " spread", "value": "spread"}, {"label": " fly", "value": "fly"},
                     {"label": " free basket (type below)", "value": "basket"}],
            labelStyle={"marginRight": 14, "fontSize": 12, "color": TEXT}, inputStyle={"marginRight": 4})),
        *[html.Div([html.Span(role, id=f"custom-leg-{i}-label", style=LABEL),
                    dcc.Dropdown(id=f"custom-leg-{i}", value=default, clearable=False, options=legs,
                                 style={"fontFamily": "Arial, Helvetica, sans-serif", "fontSize": 12})],
                   id=f"custom-leg-{i}-box", className="research-field", style={"marginBottom": 12})
          for i, (role, default) in enumerate(zip(CUSTOM_LEG_ROLES["fly"], ["5y", "7y", "10y"]), start=1)],
        html.Div(note("Treasuries, SOFR swaps and swap spreads can all be legs. Beta weighting hedges the belly "
                      "(or the long leg) with fitted betas on the others.", "dim"), style={"marginBottom": 12}),
    ], id="custom-builder", style={"display": "none"})


def controls() -> html.Div:
    preferences = load_preferences(CATALOG, {name for names in FEATURE_GROUPS.values() for name in names},
                                   DEFAULT_TARGET, DEFAULT_FEATURES, extra_feature=_valid_derived)
    derived = [f for f in preferences['features'] if is_derived(f)]
    preferences['features'] = [f for f in preferences['features'] if not is_derived(f)]
    return html.Div(className="research-controls", children=[
        field("target", dcc.Dropdown(
            id="target", value=preferences['target'], clearable=False,
            options=TARGET_OPTIONS
                    + [{"label": "custom spread / fly / basket...", "value": "custom"}],
            style={"fontSize": 12})),
        custom_builder(),
        field("custom definition (name = leg:weight, ...)", dcc.Input(
            id="custom", type="text", value=preferences['custom'], placeholder="5s7s10s = 5y:-1, 7y:2, 10y:-1",
            debounce=True, style=INPUT)),
        html.Div(id="custom-error"),
        field("leg weighting", dcc.RadioItems(
            id="weighting", value="fixed",
            options=[
                {"label": " fixed", "value": "fixed"},
                {"label": " beta-weighted", "value": "beta"},
            ],
            inline=True,
            labelStyle={"marginRight": 16, "fontSize": 12, "color": TEXT},
            inputStyle={"marginRight": 4})),
        field("beta lookback (d)", dcc.Dropdown(
            id="beta-lb", value=BETA_LOOKBACK, clearable=False,
            options=[{"label": str(v), "value": v} for v in BETA_LOOKBACKS],
            style={"fontSize": 12})),
        html.Details([html.Summary("Advanced beta settings"), field("beta dependent leg", dcc.Input(
            id="beta-dependent", type="text", placeholder="auto (20y for 10s20s30s)",
            debounce=True, style=INPUT))], id="beta-advanced", style={"display": "none"}),
        field("features", dcc.Dropdown(
            id="features", value=preferences['features'], multi=True,
            options=[{"label": f"{group} · {FEATURE_LABELS.get(name, name)}", "value": name}
                     for group, names in FEATURE_GROUPS.items() for name in names],
            style={"fontSize": 12})),
        field("derived features (residual / beta-weighted)", dcc.Input(
            id="derived-features", type="text", value="; ".join(derived), debounce=True, style=INPUT,
            placeholder="10y ~ 2y; swsp10 ~ 10y; 20y ~ 10y + 30y @ 63")),
        dcc.Checklist(
            id="invert-feature", value=[],
            options=[{"label": " Invert feature in chart", "value": "invert"}],
            style={"fontSize": 11, "color": DIM, "marginTop": -6, "marginBottom": 12},
            inputStyle={"marginRight": 4},
        ),
        field("start date", dcc.Dropdown(
            id="start", value=START, clearable=False,
            options=[
                {"label": "All available · 2000", "value": "2000-01-01"},
                {"label": "2010 onward", "value": "2010-01-01"},
                {"label": "2020 onward", "value": "2020-01-01"},
                {"label": "Swaption-vol clean history · Sep 2021", "value": "2021-09-20"},
            ], style={"fontSize": 12})),
        html.Div(style={"display": "flex", "gap": 8, "marginTop": 2}, children=[
            html.Button("Load", id="load", n_clicks=0,
                        className="ref-btn",
                        style={**btn_style(primary=True), "flex": 1}),
            html.Button("Fill tabs", id="fill", n_clicks=0, className="ref-btn",
                        style=btn_style()),
        ]),
        html.Div(id="fill-out"),
    ])


def setup_tab() -> html.Div:
    return remember_controls(html.Div(style={"padding": "18px 24px"}, children=[
        heading("panel setup"),
        html.Div(style={"display": "grid",
                        "gridTemplateColumns": "300px minmax(0, 1fr)",
                        "gap": 26, "alignItems": "start"}, children=[
            controls(),
            html.Div([loading_panel("panel-out", "load", "loading"), scatter_section()]),
        ]),
        dcc.Store(id="research-level-data"),
        dcc.Store(id="research-level-window", data=DEFAULT_CHART_WINDOW),
    ]), load_controls())


def level_window_nav(current: str, prefix: str = "research-level-window") -> html.Div:
    """The live dashboard's exact chart-window control, reused for research."""
    return html.Div(
        style={"display": "flex", "gap": 8, "marginBottom": 8,
               "alignItems": "center", "flexWrap": "wrap"},
        children=[
            html.Span("Chart window", style={
                "fontSize": 10, "color": DIM, "textTransform": "uppercase",
                "marginRight": 2,
            }),
            *[
                html.Button(
                    key, id=f"{prefix}-{key}", n_clicks=0,
                    className="ref-btn", style=btn_style(primary=(key == current)),
                )
                for key in WINDOW_PRESETS
            ],
        ],
    )


def level_view(
    data: pl.DataFrame, target: str, features: list[str], window: str,
    invert_features: bool,
) -> html.Div:
    """The target chart exactly as rendered in the live signal dashboard."""
    png = level_chart(data, target, features=features, invert_features=invert_features,
                      window_bars=WINDOW_PRESETS[window], fig_height=4.2)
    return html.Div([
        level_window_nav(window),
        html.Div(chart_image(png, style=CHART_IMG), id="research-level-chart"),
    ], style={"marginBottom": 14, "maxWidth": RESEARCH_CHART_MAX_WIDTH})


def weights_view(panel, window: str) -> html.Div:
    """Rolling betas versus fixed ratios, on the main chart's window."""
    beta_cols = panel.beta_diagnostic_cols
    if not beta_cols:
        return html.Div(id="research-weight-chart", style={"display": "none"})
    dependent = dependent_leg(panel.target, panel.beta_dependent)
    scale = float(panel.target.legs[dependent])
    priors = {
        col: -float(panel.target.legs[col.removeprefix("w_")]) / scale
        for col in beta_cols
    }
    png = hedge_weights_chart(
        panel.data, beta_cols, priors, WINDOW_PRESETS[window], fig_height=3.5
    )
    return html.Div(chart_image(png, style=CHART_IMG), id="research-weight-chart",
                    style={"marginBottom": 14, "maxWidth": RESEARCH_CHART_MAX_WIDTH})


def coverage_view(coverage: pl.DataFrame) -> html.Div:
    png = coverage_chart(coverage)
    return html.Div(chart_image(png, style=CHART_IMG), style={"marginBottom": 14, "maxWidth": RESEARCH_CHART_MAX_WIDTH})


SCATTER_WINDOWS = [63, 126, 252, 504]


def scatter_section() -> html.Div:
    """Controls and chart for the target-vs-feature regression scatter (filled once a panel loads)."""
    def choice(id_, label, value, options, width):
        return html.Div(field(label, dcc.Dropdown(id=id_, value=value, clearable=False, options=options,
                                                  style={"width": width})), style={"flex": "0 0 auto"})
    return html.Div([
        heading("regression scatter"),
        html.Div([
            choice("scatter-feature", "feature", None, [], 220),
            choice("scatter-basis", "basis", "levels", [
                {"label": "Levels (target vs feature)", "value": "levels"},
                {"label": "Daily changes (Δ target vs Δ feature)", "value": "changes"}], 260),
            choice("scatter-window", "latest regression window", 126,
                   [{"label": f"{w} days", "value": w} for w in SCATTER_WINDOWS], 170),
            choice("scatter-past", "past", "previous", [
                {"label": "Previous window (same length)", "value": "previous"},
                {"label": "All earlier history", "value": "all"},
                {"label": "None", "value": "none"}], 230),
        ], style={"display": "flex", "gap": 16, "flexWrap": "wrap", "alignItems": "flex-end"}),
        html.Div(id="scatter-out"),
    ], style={"marginTop": 18, "paddingTop": 14, "borderTop": f"1px solid {BORDER}",
              "maxWidth": RESEARCH_CHART_MAX_WIDTH})


def scatter_fits(data: pl.DataFrame, target: str, feature: str, basis: str, window: int, past: str) -> dict:
    """The scatter's numbers: the latest ``window`` days and an older stretch, each with its OLS fit,
    and today's residual against the latest fit (also in residual standard deviations)."""
    frame = data.select("ts", target, feature).drop_nulls().sort("ts")
    if basis == "changes":
        frame = frame.with_columns(pl.col(target).diff(), pl.col(feature).diff()).drop_nulls()
    latest = frame.tail(window)
    older = frame.head(max(len(frame) - window, 0))
    deeper = {"previous": older.tail(window), "all": older, "none": older.head(0)}[past]
    fits = {"latest": fit_lr(latest[feature], latest[target]), "past": fit_lr(deeper[feature], deeper[target])}
    now = latest.tail(1).row(0, named=True) if len(latest) else None
    residual = (now[target] - (fits["latest"]["alpha"] + fits["latest"]["beta"] * now[feature])) if now else np.nan
    std = fits["latest"]["resid_std"]
    return dict(rows=len(frame), latest=latest, deeper=deeper, fits=fits, now=now, residual=residual,
                z=residual / std if std else np.nan)


def regression_scatter(data: pl.DataFrame, target: str, feature: str, basis: str, window: int,
                       past: str) -> html.Div:
    """Target against feature: the latest ``window`` days with their fitted line, an older
    stretch in grey with its own line, and today's point and residual against the latest fit."""
    s = scatter_fits(data, target, feature, basis, window, past)
    if s["rows"] < window + 3:
        return note(f"Only {s['rows']} usable observations; the latest window needs {window}.", "warn")
    latest, deeper, fits, now = s["latest"], s["deeper"], s["fits"], s["now"]
    units = "daily change" if basis == "changes" else "level"
    name = FEATURE_LABELS.get(feature, feature)

    def fit_label(which, fit):
        return f"{which} fit: β {fit['beta']:.3f}, R² {fit['r2']:.2f}"
    png = regression_scatter_chart(
        (latest[feature].to_numpy(), latest[target].to_numpy()),
        (deeper[feature].to_numpy(), deeper[target].to_numpy()), fits, (now[feature], now[target]),
        title=f"{target} vs {name} · {units}s", x_title=f"{name} ({units})", y_title=f"{target} ({units})",
        zero_lines=basis == "changes",
        labels={"latest": f"latest {window}d",
                "latest_fit": fit_label("latest", fits["latest"]),
                "past": "past" if len(deeper) else "",
                "past_fit": fit_label("past", fits["past"]),
                "now": "latest point", "extend_latest": past == "previous"})
    periods = f"Latest: {latest['ts'].min()} to {latest['ts'].max()} (n={fits['latest']['n']})."
    if len(deeper):
        periods += f" Past: {deeper['ts'].min()} to {deeper['ts'].max()} (n={fits['past']['n']})."
    summary = (f"Latest point is {s['residual']:+.2f} {'bp ' if units == 'level' else ''}"
               f"{'above' if s['residual'] >= 0 else 'below'} the latest {window}d line ({s['z']:+.1f} residual std).")
    if np.isfinite(fits["past"]["beta"]):
        summary += f" β moved {fits['past']['beta']:.3f} → {fits['latest']['beta']:.3f} from the past to the latest window."
    return html.Div([
        chart_image(png, style=CHART_IMG),
        note(periods, "dim"),
        note(summary, "dim"),
    ])


# ---- the load callback's output ---------------------------------------------


def latest_hedge(panel, trade) -> dict[str, float] | None:
    """Latest held weights of a beta-weighted target, per leg (dependent leg keeps its weight)."""
    if panel.weighting != "beta" or not panel.weight_cols:
        return None
    dependent = dependent_leg(trade, panel.beta_dependent)
    scale = float(trade.legs[dependent])
    last = panel.data.select(panel.weight_cols).drop_nulls()
    if not len(last):
        return None
    row = last.row(-1, named=True)
    return {leg: scale if leg == dependent else -scale * row[f"w_{leg}"] for leg in trade.legs}


def summary_bar(panel, trade, aligned_n: int, diag: dict) -> html.Div:
    hedge = latest_hedge(panel, trade)
    legs = "  ".join(f"{w:+.2f}·{leg}" if hedge else f"{w:+g}·{leg}" for leg, w in (hedge or trade.legs).items())
    level = panel.data[trade.name].drop_nulls()

    def move_block(bars: int) -> html.Div:
        if len(level) <= bars:
            return stat_block(f"target move · {bars}d", "—")
        value = float(level[-1] - level[-1 - bars])
        color = C0 if value > 0 else C1 if value < 0 else TEXT
        return html.Div([
            html.Span(f"target move · {bars}d", style={
                "color": DIM, "fontSize": 10, "display": "block",
                "textTransform": "uppercase", "letterSpacing": "0.05em",
            }),
            html.Span(f"{value:+.1f} bp", style={
                "fontWeight": "bold", "fontSize": 15, "fontFamily": "monospace",
                "color": color,
            }),
        ])

    blocks = [
        stat_block("target", trade.name),
        stat_block("legs · latest β" if hedge else "legs", legs),
        stat_block("weighting", panel.weighting
                   + (f" · {panel.beta_lookback}d" if panel.weighting == "beta" else "")),
        stat_block("loaded bars", f"{len(panel.data):,}"),
        stat_block("usable", f"{aligned_n:,}", alert=aligned_n < 500),
        stat_block("range", f"{panel.data['ts'].min()} → {panel.data['ts'].max()}"),
        move_block(1),
        move_block(5),
        move_block(20),
    ]
    remark = diag["remark"]
    if not remark.is_empty():
        worst = remark.sort("remark_share_of_var", descending=True).row(0, named=True)
        blocks.append(stat_block(
            "hedge re-mark @60d", f"{worst['remark_share_of_var']:.0%}", alert=True))
    return html.Div(blocks, style={"display": "flex", "gap": 28,
                                   "flexWrap": "wrap", "marginBottom": 14,
                                   "paddingBottom": 12,
                                   "borderBottom": f"1px solid {BORDER}"})


def warnings_for(panel, diag: dict, aligned_n: int) -> list:
    out = []
    gaps = diag["gaps"].row(0, named=True) if not diag["gaps"].is_empty() else {}
    if gaps.get("gaps_over_5d"):
        aligned = panel.data.drop_nulls(subset=panel.columns).sort("ts")
        dates = aligned["ts"].to_list()
        pairs = list(zip(dates[:-1], dates[1:]))
        start, end = max(pairs, key=lambda pair: (pair[1] - pair[0]).days)
        out.append(note(
            f"Missing-data interval: {start} → {end} "
            f"({gaps['largest_gap_days']} calendar days). The next observation "
            f"must not be treated as a one-day move.",
            "warn"))
    stale = diag["stale"].filter(pl.col("longest_repeat_run") >= 5)
    if len(stale):
        worst = stale.sort("longest_repeat_run", descending=True).row(0, named=True)
        out.append(note(
            f"{worst['series']} repeats one value for up to "
            f"{worst['longest_repeat_run']} bars ({worst['pct_unchanged']:.1%} of "
            f"bars unchanged). A stale print reads as a real observation that "
            f"did not move, and drags any correlation toward zero.", "warn"))
    if aligned_n < 500:
        out.append(note(
            f"common sample is only {aligned_n} bars -- too thin for regime or "
            f"era splits, whatever a scorecard reports.", "warn"))
    return out


def panel_view(
    panel, trade, diag: dict, chart_window: str, invert_features: bool
) -> html.Div:
    aligned = panel.data.drop_nulls(subset=panel.columns)
    return html.Div([
        summary_bar(panel, trade, len(aligned), diag),
        *warnings_for(panel, diag, len(aligned)),
        level_view(
            panel.data, trade.name, list(panel.features), chart_window, invert_features
        ),
        weights_view(panel, chart_window),
        coverage_view(diag["coverage"]),
    ])


BOARD_ROWS = BOARD_ROWS_SAVED  # every saved row of a board is shown; the table scrolls
# Board columns that have their own saved top rows: clicking one loads that board.
SORT_RULES = {**{column: rule for rule, column in RANK_COLUMNS.items()}, "trades_per_year": "n_trades"}


def exit_label(row: dict) -> str:
    """One discovery or grid row's exit, compactly: 'band 0 cap 2xHL sig 1 stop 15'."""
    text = f"{row.get('exit_style', 'time')} {row.get('exit_param', row.get('horizon'))}"
    for key, name in (("half_life_cap", "cap {}xHL"), ("signal_stop", "sig {}"), ("stop_loss_bps", "stop {}"),
                      ("max_entry_half_life", "maxHL {}")):
        if row.get(key):
            text += " " + name.format(row[key])
    return text


def scope_switch(scope: str) -> html.Div:
    """'All cells' / 'Macro regime gates only' buttons over a discovery board (handled in research_app.js)."""
    def button(label, value):
        return html.Button(label, className="ref-btn", style=btn_style(primary=scope == value),
                           **{"data-board-scope": value, "data-board-store": "dis-sort"})
    return html.Div([html.Span("Show", style={**LABEL, "marginBottom": 0, "alignSelf": "center"}),
                     button("All cells", "all"), button("Macro regime gates only", "regimes")],
                    style={"display": "flex", "gap": 8, "marginBottom": 8})


def gate_label(row: dict) -> str:
    """A row's gate in words: 'ungated', 'r2:high_90 w=252', or 'regime policy = hiking (6 episodes)'."""
    gate = row.get("gate") or "(none)"
    if gate == "(none)":
        return "ungated"
    if gate.startswith("regime:"):
        episodes = row.get("regime_episodes")
        return f"regime {gate.removeprefix('regime:')} = {row['gate_bucket']}" + (
            f" ({episodes} episodes)" if episodes is not None else "")
    return f"{gate}:{row['gate_bucket']} w={row['gate_window']}"


def board_row_picker(records: list[dict], enabled: bool = True) -> html.Div:
    """One line per discovery-board row, aligned to its index, with a Backtest
    action. table_div is the shared house table and has no room for a button
    cell, so the picker is a separate compact list rather than a table column.
    """
    if not records:
        return html.Div()
    lines = []
    for i, row in enumerate(records):
        gate_desc = gate_label(row)
        score = ("ic", row.get("ic")) if "ic" in row else ("sharpe", row.get("sharpe"))
        score_label = f"{score[1]:.3f}" if score[1] is not None else "n/a"
        label = (
            f"#{i + 1}  {score[0]}={score_label}  {row.get('signal_kind', 'normalized')}  {row['fit_on']}  beta_lb={row['beta_lb']}  "
            f"resid_lb={row['residual_lb'] if row['residual_lb'] is not None else '—'}  "
            f"norm_lb={row['norm_lb']}  {gate_desc}"
            + ("" if "ic" in row else f"  exit={exit_label(row)}")
        )
        lines.append(html.Div([
            html.Span(label, style={"fontSize": 11, "fontFamily": "monospace",
                                    "color": TEXT}),
            html.Button("Backtest", id={"type": "dis-pick", "index": i},
                        disabled=not enabled,
                        n_clicks=0, className="ref-btn",
                        style={**btn_style(), "padding": "2px 10px", "fontSize": 11,
                               "marginLeft": 12, "flexShrink": 0}),
        ], style={"display": "flex", "alignItems": "center", "gap": 8,
                  "padding": "3px 0", "borderBottom": f"1px solid {BORDER}"}))
    return html.Div(lines, style={"maxHeight": 260, "overflowY": "auto",
                                  "marginTop": 10})


def _display_board(board: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    shown = board.with_row_index("#", offset=1).with_columns(
        pl.col("residual_lb").cast(pl.Utf8).fill_null("—"))
    return shown.select([c for c in cols if c in shown.columns])


def run_stats(run_info: dict, feature: str, extra: list) -> html.Div:
    stats = [
        stat_block("result target", target_label(run_info)),
        stat_block("result source", run_info.get("result_source", "Fresh discovery")),
        stat_block("result data period", run_info.get("data_period", "Not recorded")),
        stat_block("feature", FEATURE_LABELS.get(feature, feature)),
        *extra,
        stat_block("elapsed", f"{run_info.get('elapsed_s', 0):.2f}s"),
    ]
    return html.Div(stats, style={"display": "flex", "gap": 28, "flexWrap": "wrap", "marginBottom": 14,
                                  "paddingBottom": 12, "borderBottom": f"1px solid {BORDER}"})


def validation_view(checks: list[dict], placebo: list[dict], real_score: float | None, rank_by: str,
                    regime_placebo: list[dict] | None = None) -> html.Div:
    """Whether picking the top of this board is likely to mean anything."""
    parts = []
    if regime_placebo:
        lines = []
        for r in regime_placebo:
            scores = np.array([s for s in r["placebo_scores"] if s is not None and np.isfinite(s)])
            title = REGIMES.get(r["regime"], {}).get("title", r["regime"])
            if not np.isfinite(r["real_score"]) or not len(scores):
                lines.append(note(f"{title}: no regime cell met the minimum trades, so nothing to test.", "dim"))
                continue
            beaten = int(np.sum(scores >= r["real_score"]))
            lines.append(note(
                f"{title} ({' / '.join(r['states'])}): best regime-gated score {r['real_score']:.3f} vs shifted "
                f"calendars median {np.median(scores):.3f}, max {scores.max():.3f}. {beaten} of {len(scores)} "
                f"shifted calendars matched or beat it (p ≈ {r['p_value']:.2f}).",
                "good" if r["p_value"] <= 0.1 else "warn"))
        parts += [html.Div("REGIME PLACEBO", style={"fontWeight": "bold", "fontSize": 11, "color": "#333"}), *lines]
    if checks:
        frame = pl.DataFrame(checks)
        lines = []
        for method, group in frame.group_by("method", maintain_order=True):
            pct = group["chosen_held_out_percentile"].mean()
            chosen = group["chosen_held_out_sharpe"].mean()
            median = group["median_config_held_out_sharpe"].mean()
            verdict = ("generalises: the chosen cell beats most cells on blocks it never saw" if pct >= 0.75 else
                       "does not generalise: the chosen cell lands near or below the typical cell on unseen blocks")
            lines.append(note(f"{method[0]}: picking the top cell {verdict} · average held-out Sharpe "
                              f"{chosen:.2f} vs median cell {median:.2f} · average percentile {pct:.0%}",
                              "good" if pct >= 0.75 else "warn"))
        parts += [html.Div("SELECTION CHECKS", style={"fontWeight": "bold", "fontSize": 11, "color": "#333"}),
                  *lines,
                  html.Details([html.Summary("Per-block detail"),
                                table(frame.drop("config_index").to_pandas(), float_fmt=",.2f")],
                               className="research-info")]
    if placebo:
        scores = np.array([p["best_score"] for p in placebo])
        beaten = int(np.sum(scores >= real_score)) if real_score is not None else len(scores)
        p_value = (1 + beaten) / (1 + len(scores))
        parts += [
            html.Div("PLACEBO", style={"fontWeight": "bold", "fontSize": 11, "color": "#333", "marginTop": 10}),
            note(f"Real top score {real_score:.3f} ({RANK_RULES[rank_by]}) vs placebo top scores: median "
                 f"{np.median(scores):.3f}, max {scores.max():.3f}. {beaten} of {len(scores)} placebos matched or beat it "
                 f"(p ≈ {p_value:.2f}).", "good" if p_value <= 0.05 else "warn"),
            html.Details([html.Summary("Placebo runs"), table(pl.DataFrame(placebo).to_pandas(), float_fmt=",.3f")],
                         className="research-info"),
        ]
    if not parts:
        return html.Div()
    return html.Div(parts, style={"marginBottom": 14, "paddingBottom": 12, "borderBottom": f"1px solid {BORDER}"})


def _with_exit_columns(results: pl.DataFrame) -> pl.DataFrame:
    """Backtest runs saved before exits joined discovery held for ``horizon`` bars."""
    if "max_entry_half_life" not in results.columns and "exit_style" in results.columns:
        results = results.with_columns(pl.lit(None, dtype=pl.Float64).alias("max_entry_half_life"))
    if "exit_style" in results.columns:
        return results
    return results.with_columns(
        pl.lit("time").alias("exit_style"), pl.col("horizon").cast(pl.Float64).alias("exit_param"),
        *[pl.lit(None, dtype=pl.Float64).alias(c) for c in ("half_life_cap", "signal_stop", "stop_loss_bps")])


def backtest_discovery_view(
    board: pl.DataFrame, feature: str, run_info: dict, min_trades: int = 30,
    rank_by: str = "family", checks: list | None = None, placebo: list | None = None,
    cells: int | None = None, eligible: int | None = None, sort_by: str | None = None,
    available=(), real_score: float | None = None, scope: str = "all", regime_boards: bool = False,
) -> tuple[html.Div, list[dict]]:
    """Discovery board of real backtests, ranked on the discovery period only.

    ``board`` is already ranked (see ``rank_board`` / ``discovery_compact``)
    by ``sort_by`` (default ``rank_by``, the run's selection rule); only its
    saved top rows exist, so no full grid is ever needed here. Columns whose
    rule is in ``available`` load their own board when their header is clicked.
    ``real_score`` is the selection rule's top score, for the placebo test.
    ``scope`` "regimes" shows the board ranked over macro-regime-gated cells
    only (``regime_boards``: the run saved such boards, so offer the switch).
    """
    shown = sort_by or rank_by
    if board.is_empty():
        # e.g. no regime-gated cell reached the minimum trades
        return html.Div([
            scope_switch(scope) if regime_boards else None,
            note(f"No {'macro-regime-gated ' if scope == 'regimes' else ''}cell has at least {min_trades} discovery-"
                 "period trades. Lower the minimum trades to see more cells.", "warn"),
        ]), []
    board = _with_exit_columns(board).head(BOARD_ROWS)
    if real_score is None and shown == rank_by and scope == "all" and len(board):
        real_score = float(board["rank_score"][0])
    if "regime_episodes" in board.columns:
        # how many separate spells of a regime gate's state the discovery period had; blank, not nan, off regime
        board = board.with_columns(pl.col("regime_episodes").cast(pl.Utf8).fill_null("").alias("episodes"))
    cols = ["#", "signal_kind", "fit_on", "beta_lb", "residual_lb", "norm_lb", "entry_z", "exit_style", "exit_param",
            "half_life_cap", "signal_stop", "stop_loss_bps", "max_entry_half_life", "gate", "gate_bucket",
            "gate_window", "episodes",
            "family_median_sharpe", "sharpe", "cv_mean_sharpe", "cv_worst_sharpe", "cv_positive_share", "n_trades",
            "trades_per_year", "avg_holding_days", "win_rate", "pnl_bps", "later_sharpe", "later_pnl_bps", "later_trades"]
    display = _display_board(board, cols).rename({"entry_z": "entry", "half_life_cap": "hl_cap",
                                                  "max_entry_half_life": "max_entry_hl"}, strict=False)
    records = board.to_dicts()
    view = html.Div([
        run_stats(run_info, feature, [
            stat_block("cells backtested", f"{cells:,}" if cells is not None else "not recorded"),
            stat_block(f"cells with ≥{min_trades} trades", f"{eligible:,}" if eligible is not None else "not recorded"),
            stat_block("sorted by", RANK_RULES[shown] + (" · macro regime gates only" if scope == "regimes" else "")),
            *([stat_block("selection rule", RANK_RULES[rank_by])] if shown != rank_by else []),
            stat_block("cost · execution", f"{run_info.get('cost_bps', 0)} bp · "
                       f"{'next bar' if run_info.get('execution_lag', 1) else 'same bar'}"),
        ]),
        validation_view(checks or [], placebo or [], real_score, rank_by, run_info.get("regime_placebo")),
        info("How to read this board",
             "Each row is a real backtest of one model, gate, entry and holding period. Sharpe, trades, win rate and "
             "P&L are for the discovery period. Blank caps and stops mean none. Family median is the median Sharpe "
             "across model lookbacks for the same signal, basis, entry, exit and gate.",
             f"The run saved the top {BOARD_ROWS} cells by each of: {', '.join(RANK_RULES[r] for r in RANK_RULES if r in available)}. "
             "Clicking one of those column headers loads that column's own top cells, best first; clicking it again "
             "flips the order. Other columns only reorder the rows shown.",
             "Later columns are the held-out period: they are never ranked on, and choosing rows by them turns that "
             "period into research data.",
             "A macro regime gate reads gate = regime:policy, gate_bucket = hiking; episodes is how many separate "
             "spells of that state (not days) the discovery period had. Regime-gated cells rarely reach "
             "the top of a grid of millions, so the run also saved each ranking over regime gates only: switch to "
             "it above the board."),
        scope_switch(scope) if regime_boards else None,
        table(display.to_pandas(), title=f"backtest discovery board · top {len(board)} by {RANK_RULES[shown]}"
                                         + (" · macro regime gates only" if scope == "regimes" else ""),
              max_rows=BOARD_ROWS, float_fmt=",.3f", sortable=True,
              header_props={column: {"data-board-rule": rule, "data-board-store": "dis-sort"}
                            for column, rule in SORT_RULES.items() if rule in available},
              sorted_by=(RANK_COLUMNS[shown], "desc")),
        note("Pick a row's Backtest button to freeze its relationship and gate "
             "for exact trade-mechanics testing below.", "dim"),
        board_row_picker(records, enabled=run_info.get("can_backtest", True)),
    ])
    return view, records


def dislocation_view(
    results: pl.DataFrame, feature: str, run_info: dict, min_events: int = 30,
    data: pl.DataFrame | None = None,
) -> tuple[html.Div, list[dict]]:
    """Legacy IC board, kept so saved IC discovery runs still open."""
    if "signal_kind" not in results.columns:
        results = results.with_columns(pl.lit("normalized").alias("signal_kind"))
    discovery = results.filter(pl.col("sample") != "test") if "sample" in results.columns else results
    valid = discovery.filter(pl.col("n_obs") >= min_events)
    valid = valid.with_columns(pl.col("ic").median().over(
        ["signal_kind", "fit_on", "entry_z", "horizon", "gate", "gate_bucket", "gate_window"]
    ).alias("model_family_median_ic"))
    gated = valid.filter(pl.col("gate") != "(none)")
    agreement = (
        gated.filter(pl.col("ic") > 0)
        .group_by("signal_kind", "fit_on", "beta_lb", "residual_lb", "norm_lb", "entry_z", "horizon", "gate", "gate_bucket")
        .agg(pl.col("gate_window").n_unique().alias("positive_windows_30plus"))
    )
    board = (
        valid.join(
            agreement,
            on=["signal_kind", "fit_on", "beta_lb", "residual_lb", "norm_lb", "entry_z", "horizon", "gate", "gate_bucket"],
            how="left",
            nulls_equal=True,
        )
        .with_columns(
            pl.when(pl.col("gate") == "(none)").then(None)
            .otherwise(pl.col("positive_windows_30plus").fill_null(0))
            .alias("positive_windows_30plus")
        )
        .sort(["model_family_median_ic", "ic"], descending=True, nulls_last=True)
        .head(40)
    )
    if "sample" in results.columns and "test" in results["sample"].to_list():
        keys = ["signal_kind", "fit_on", "beta_lb", "residual_lb", "norm_lb", "entry_z", "horizon", "gate", "gate_bucket", "gate_window"]
        later = results.filter(pl.col("sample") == "test").select(
            *keys, pl.col("ic").alias("later_ic"),
            pl.col("hit_rate").alias("later_event_hit_rate"), pl.col("n_obs").alias("later_events"))
        board = board.join(later, on=keys, how="left", nulls_equal=True)
    # The board picker needs the real (nullable) residual_lb; the display
    # table wants the "—" placeholder. Keep records before that string cast.
    board_records = board.to_dicts()
    if data is not None:
        cache = {}
        cutoff = int(len(data) * run_info.get("train_fraction", 1.0))
        for row in board_records:
            key = tuple(row.get(k) for k in ("fit_on", "beta_lb", "residual_lb", "norm_lb", "signal_kind"))
            if key not in cache:
                cache[key] = signal_frame(data, target=run_info["target"], feature=feature,
                    fit_on=row["fit_on"], beta_lb=row["beta_lb"], residual_lb=row["residual_lb"],
                    norm_lb=row["norm_lb"], signal_kind=row.get("signal_kind", "normalized"))
            state = cache[key]
            z = state["signal"].to_numpy()
            prev = np.r_[np.nan, z[:-1]]
            e = row["entry_z"]
            crossed = ((z >= e) & ~(prev >= e)) | ((z <= -e) & ~(prev <= -e))
            events = np.flatnonzero(crossed & np.isfinite(z) & _entry_gate(state, row)
                                   & (np.arange(len(z)) + row["horizon"] < cutoff))
            evidence = event_overlap_diagnostics(events, row["horizon"])
            row.update({k: evidence[k] for k in ("n_non_overlapping", "overlap_fraction")})
        if board_records:
            board = pl.DataFrame(board_records, infer_schema_length=None)
    cols = [
        "#", "signal_kind", "signal_units", "fit_on", "beta_lb", "residual_lb", "norm_lb", "entry_z", "horizon", "gate",
        "gate_bucket", "gate_window", "positive_windows_30plus", "model_family_median_ic", "ic", "hit_rate",
        "n_obs", "events_per_year", "later_ic", "later_event_hit_rate", "later_events",
        "n_non_overlapping", "overlap_fraction",
    ]
    display = _display_board(board, cols).rename({"hit_rate": "event_hit_rate", "entry_z": "entry_threshold"})
    view = html.Div([
        run_stats(run_info, feature, [
            stat_block("cells tested", f"{len(results):,}"),
            stat_block(f"cells with ≥{min_events} events", f"{len(valid):,}"),
            stat_block("gated cells", f"{len(gated):,}"),
            stat_block("scoring", "IC (legacy)"),
        ]),
        info("How to read this legacy IC board",
             "Saved before discovery switched to real backtests. Ranked by median discovery IC across tested model "
             "lookbacks, then individual IC. Event hit rate is the fraction of threshold-crossing events with a "
             "favourable forward move, not winning trades. Forward windows can overlap. Later-period columns "
             "evaluate the same candidates; repeatedly choosing from them turns that period into research data."),
        table(display.to_pandas(), title="IC discovery board", max_rows=40, float_fmt=",.3f", sortable=True),
        note("Pick a row's Backtest button to freeze its relationship and gate "
             "for exact trade-mechanics testing below.", "dim"),
        board_row_picker(board_records, enabled=run_info.get("can_backtest", True)),
    ])
    return view, board_records


def banner_fact(label: str, value) -> html.Div:
    """One labelled fact in the strip across the top of a tab."""
    return html.Div([html.Span(label, style=LABEL),
                     html.Span(value, style={"fontSize": 13, "color": TEXT, "fontWeight": "bold"})])


def construction(stored: dict) -> str:
    """How the loaded target is built from its legs, in one line."""
    legs = stored.get("legs") or {}
    if stored.get("weighting") == "beta":
        held = stored.get("weight_columns") or {}
        last = next((row for row in reversed(stored.get("rows") or [])
                     if held and all(row.get(col) is not None for col in held.values())), None)
        if last:
            weights = "  ".join(f"{last[col]:+.2f}·{leg}" for leg, col in held.items())
            return f"beta-weighted · {weights} (latest β) · {stored.get('beta_lookback', '?')}d, held daily"
        dependent = stored.get("beta_dependent") or next((leg for leg, w in legs.items() if w > 0), "?")
        hedges = " + ".join(f"β×{leg}" for leg in legs if leg != dependent)
        return f"beta-weighted · {dependent} vs {hedges} · {stored.get('beta_lookback', '?')}d β, held daily"
    return "fixed · " + ", ".join(f"{leg} {weight:+g}" for leg, weight in legs.items())


GAIN, LOSS, FLAT = (39, 174, 96), (227, 73, 72), (240, 239, 236)  # diverging green / red, gray midpoint
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _diverging(value, scale: float) -> dict | None:
    """Cell fill for P&L on a symmetric scale; dark fills switch to white ink."""
    if value is None or not isinstance(value, (int, float)) or np.isnan(value) or scale <= 0:
        return None
    weight = min(abs(value) / scale, 1.0)
    pole = GAIN if value > 0 else LOSS
    rgb = [round(f + (p - f) * weight) for f, p in zip(FLAT, pole)]
    return {"background": f"rgb({rgb[0]},{rgb[1]},{rgb[2]})", "color": "#FFFFFF" if weight > 0.6 else TEXT,
            "borderBottom": "2px solid #FFFFFF", "borderRight": "2px solid #FFFFFF"}


def pnl_heatmap(equity: pl.DataFrame, periods: pl.DataFrame) -> html.Div:
    """Monthly P&L by year, coloured by sign and size, with the full-year total."""
    monthly = (equity.with_columns(pl.col("ts").cast(pl.Date))
               .group_by(pl.col("ts").dt.year().alias("year"), pl.col("ts").dt.month().alias("month"))
               .agg(pl.col("pnl_bps").sum()))
    grid = monthly.pivot(on="month", index="year", values="pnl_bps").rename(
        {str(m): MONTHS[m - 1] for m in range(1, 13)}, strict=False)
    grid = grid.with_columns(*[pl.lit(None, dtype=pl.Float64).alias(m) for m in MONTHS if m not in grid.columns])
    if len(periods):
        grid = grid.join(periods.select("year", pl.col("pnl_bps").alias("full_year"), "active_days"),
                         on="year", how="left")
    else:
        grid = grid.with_columns(pl.sum_horizontal(MONTHS).alias("full_year"), pl.lit(None).alias("active_days"))
    grid = grid.sort("year")
    values = MONTHS + ["full_year"]
    month_scale = float(np.nanmax(np.abs(grid.select(MONTHS).to_numpy().astype(float)))) if len(grid) else 0.0
    year_scale = float(np.nanmax(np.abs(grid["full_year"].to_numpy().astype(float)))) if len(grid) else 0.0
    # Cells show formatted text (blank where a month has no data); raw numbers
    # ride along unrendered as raw_<col> so the fill still keys off the value.
    shown = grid.with_columns(
        *[pl.col(c).alias(f"raw_{c}") for c in values],
        *[pl.col(c).map_elements(lambda v: f"{v:,.1f}", return_dtype=pl.Utf8).fill_null("").alias(c) for c in values],
        pl.col("year").cast(pl.Utf8), pl.col("active_days").cast(pl.Utf8).fill_null(""),
    )

    def colour(column, _value, row):
        if column in MONTHS:
            return _diverging(row[f"raw_{column}"], month_scale)
        if column == "full_year":
            return {**(_diverging(row["raw_full_year"], year_scale) or {}), "fontWeight": "bold"}
        return None

    return table(shown.to_pandas(), title="monthly P&L (bp)",
                 columns=["year", *MONTHS, "full_year", "active_days"], cell_style=colour,
                 headers={"full_year": "full year", "active_days": "active days"})


def _png_img(png: str) -> html.Img:
    return chart_image(png, style={**CHART_IMG, "marginBottom": 14})


def pca_view(result: dict, window: int, n_components: int) -> html.Div:
    """Today's curve against the curve its factors imply, and each tenor's gap in bp and in z-score."""
    table, curve = result["table"], result["curve"]
    explained = "  ·  ".join(f"PC{i + 1} {v:.1%}" for i, v in enumerate(result["explained"]))
    tenors = table["tenor"].to_list()
    as_of = result["as_of"]
    return html.Div([
        html.Div([
            stat_block("as of", str(as_of)),
            stat_block("fit", f"{window}d trailing, point-in-time" if window else "whole sample (in-sample)"),
            stat_block("history", f"{curve['ts'][0]} → {curve['ts'][-1]} · {len(curve):,} days"),
            stat_block(f"variance explained · {n_components} factors", explained),
        ], style={"display": "flex", "gap": 28, "flexWrap": "wrap", "marginBottom": 14, "paddingBottom": 12,
                  "borderBottom": f"1px solid {BORDER}"}),
        _png_img(curve_fit_chart(table["years"].to_list(), table["actual_bp"].to_list(), table["fair_bp"].to_list(),
                                 f"Treasury curve vs PCA-implied curve · {as_of}")),
        html.Div([
            html.Div(_png_img(residual_bars_chart(tenors, table["residual_bp"].to_list(),
                                                  "residual · actual − PCA-implied (bp)", "bp")),
                     style={"flex": "1 1 380px", "minWidth": 0}),
            html.Div(_png_img(residual_bars_chart(tenors, table["z"].to_list(),
                                                  "residual z-score (vs its own history)", "z", bands=(1.0, 2.0))),
                     style={"flex": "1 1 380px", "minWidth": 0}),
        ], style={"display": "flex", "gap": 18, "flexWrap": "wrap"}),
        note("Blue: the yield is above the PCA-implied curve (cheap against the rest of the curve). Red: below it "
             "(rich). z divides today's gap by that tenor's residual standard deviation over the history shown; "
             "dotted and dashed lines mark ±1 and ±2.", "dim"),
    ])


def regime_pca_view(result: dict, params: RegimeParams) -> html.Div:
    """Each factor's sensitivity along the curve by regime, what it explains in each, and when each state held."""
    states, now, labelled = result["states"], result["current"], result["labelled"]
    driver, tenors = result["driver"], result["tenors"]
    title, units = DRIVERS[driver], UNITS[driver]
    fitted = [s for s in states if s in result["overlap"]]
    shown = f"{now['value']:.2f}" if units == "correlation" else f"{now['value']:.0f} {units}"
    per = f"{result['days']}-day" if result["days"] > 1 else "daily"
    unit = f"bp per 1-sd {per} move"  # not σ: titles are upper-cased
    headers = {"point": "", **{s: f"{s} · now" if s == now["state"] else s for s in states}}

    def bold_if_different(column, _value, row):
        return {"fontWeight": "bold"} if row.get(f"clear_{column}") else None

    factors = []
    for pc, name in FACTORS.items():
        frame = result["sensitivity"][pc]
        along = frame.head(len(tenors))
        factors.append(html.Div([
            chart_image(regime_loadings_chart(tenors, along[RP_ALL].to_list(),
                                              {s: along[s].to_list() for s in fitted}, states, f"{pc} · {name}", unit),
                        # one shape for all three, so the tables under them line up
                        style={**CHART_IMG, "marginBottom": 14, "aspectRatio": "1.45", "objectFit": "contain"}),
            table(_formatted(frame, {c: "{:+.2f}" for c in [RP_ALL, *fitted]}), title=f"{pc} · {name} · {unit}",
                  columns=["point", RP_ALL, *fitted], headers=headers, cell_style=bold_if_different),
        ], style={"flex": "1 1 380px", "minWidth": 0}))

    thin = [s for s in states if s not in fitted]
    changed = [f"{pc} in {s} ({overlap:.2f})" for s in fitted
               for pc, overlap in zip(FACTORS, result["overlap"][s]) if overlap < 0.8]
    return html.Div([
        _stats_bar(stat_block("as of", str(labelled["ts"][-1])), stat_block(f"{title} now", now["state"]),
                   stat_block("value", shown), stat_block("since", str(now["since"])),
                   stat_block("sample", f"{labelled['from'][0]} → {labelled['ts'][-1]}")),
        html.Div(factors, style={"display": "flex", "gap": 18, "flexWrap": "wrap"}),
        note("How far each yield, curve or fly moves when the factor makes a + move: PC1 + is yields up, PC2 + is "
             "steeper, PC3 + is the belly up against the wings. " +
             ("Each regime takes its own 1-sd move, so vol and shape both differ. " if result["own_size"] else
              "Every regime takes the same shock (the all-days 1-sd move), so only the shape differs. ") +
             "Bold: clearly different from all other days, by more than 2 standard errors (resampling whole episodes) "
             "and a tenth of the factor's average move. With this many cells, an odd bold one can be luck.", "dim"),
        note(f"Not fitted, fewer than {MIN_DAYS} changes: {', '.join(thin)}.", "warn") if thin else None,
        note(f"A different factor, not just a different size (overlap with the all-days one, 1 = same shape): "
             f"{', '.join(changed)}.", "warn") if changed else None,
        html.Div(table(_formatted(result["summary"], {**{f"{pc}_share": "{:.1%}" for pc in FACTORS},
                                                      **{f"{pc}_move": "{:.1f}" for pc in FACTORS}}),
                       title=f"what each factor explains, and its 1-sd {per} move (bp, averaged across tenors)",
                       headers={**{f"{pc}_share": f"{pc} explains" for pc in FACTORS},
                                **{f"{pc}_move": f"{pc} 1-sd" for pc in FACTORS}}), style={"marginTop": 16}),
        _png_img(regime_timeline_chart(result["series"], states, f"{title} · {units}", units,
                                       result["cuts"] or regime_thresholds(params)[driver])),
    ])


def trade_distribution(pnl: np.ndarray) -> dcc.Graph:
    """Histogram of closed-trade P&L; bins below zero red, above green."""
    pnl = pnl[np.isfinite(pnl)]
    # zero is always a bin edge, so no bar mixes winners and losers
    width = max(float(pnl.max() - pnl.min()), 1e-9) / min(100, max(20, len(pnl) // 2))  # ~1 bucket per 2 trades
    edges = np.arange(np.floor(pnl.min() / width), np.ceil(pnl.max() / width) + 1) * width
    counts, edges = np.histogram(pnl, bins=edges if len(edges) > 1 else 1)
    centres = (edges[:-1] + edges[1:]) / 2
    colours = [f"rgb{LOSS}" if c < 0 else f"rgb{GAIN}" for c in centres]
    return dcc.Graph(figure={
        "data": [{"type": "bar", "x": centres.tolist(), "y": counts.tolist(), "width": float(edges[1] - edges[0]) * 0.92,
                  "marker": {"color": colours},
                  # each bar is a bucket: say its range, not its midpoint
                  "customdata": np.column_stack([edges[:-1], edges[1:]]).tolist(),
                  "hovertemplate": "%{customdata[0]:.1f} to %{customdata[1]:.1f} bp: %{y} trades<extra></extra>"}],
        "layout": {"title": {"text": f"Trade return distribution · {len(pnl)} closed trades · mean {pnl.mean():.1f} bp, "
                                     f"median {np.median(pnl):.1f} bp", "font": {"size": 13}},
                   "xaxis": {"title": {"text": "trade P&L (bp)"}, "zeroline": True},
                   "yaxis": {"title": {"text": "trades"}},
                   "height": 300, "bargap": 0, "margin": {"l": 55, "r": 20, "t": 45, "b": 45}},
    }, config={"displayModeBar": False})


def safe_view(build, what: str):
    """``build()``, or a short note if it fails, so one chart cannot take down the view around it."""
    try:
        return build()
    except Exception as exc:
        return note(f"Could not draw the {what}: {type(exc).__name__}: {exc}", "warn")


GATE_WINDOW = "All"  # the gate chart opens on the whole history


def gate_state(saved_dir: Path) -> dict | None:
    """A saved grid's frozen candidate, its signal frame, and the days its gate allows entries."""
    meta = json.loads((saved_dir / "metadata.json").read_text(encoding="utf-8"))
    candidate = meta.get("candidate") or {}
    if not candidate or not (saved_dir / "data.parquet").is_file():
        return None
    state = signal_frame(pl.read_parquet(saved_dir / "data.parquet"), target=candidate["target"],
                         feature=candidate["feature"], fit_on=candidate["fit_on"], beta_lb=int(candidate["beta_lb"]),
                         residual_lb=None if candidate.get("residual_lb") is None else int(candidate["residual_lb"]),
                         norm_lb=int(candidate["norm_lb"]), signal_kind=candidate.get("signal_kind", "normalized"))
    return {"candidate": candidate, "state": state, "allowed": _entry_gate(state, candidate)}


def gate_png(saved_dir: Path, window: str = GATE_WINDOW) -> tuple[str | None, str]:
    """(chart PNG or None when ungated, one-line summary) of when the candidate's gate is open."""
    gate = gate_state(saved_dir)
    if gate is None or (gate["candidate"].get("gate") or "(none)") == "(none)":
        return None, "ungated"
    candidate, state, allowed = gate["candidate"], gate["state"], gate["allowed"]
    spells = int(np.sum(allowed[1:] & ~allowed[:-1]) + (1 if len(allowed) and allowed[0] else 0))
    summary = f"{gate_label(candidate)} · open {allowed.mean():.0%} of days, {spells} spells"
    bars = WINDOW_PRESETS.get(window)
    if candidate["gate"].startswith("regime:"):
        png = regime_gate_chart(state.select("ts").with_columns(pl.Series("gate_allow", allowed)),
                                f"gate: {summary}", window_bars=bars)
    else:
        ranks = gate_percentile_rank(state[f"gate_{candidate['gate']}"].cast(pl.Float64).to_numpy(), min_history=126,
                                     window=int(candidate["gate_window"]))
        png = gate_chart(state.select("ts"), pl.DataFrame({"gate_percentile": ranks, "gate_allow": allowed}),
                         (candidate["gate"], candidate["gate_bucket"]), window_bars=bars,
                         gate_window=int(candidate["gate_window"]))
    return png, summary


def gate_section(saved_dir: Path, window: str = GATE_WINDOW) -> html.Div:
    """The candidate's gate through time, with the time-frame buttons."""
    png, summary = gate_png(saved_dir, window)
    if png is None:
        return note("Ungated candidate: entries are allowed on every day.", "dim")
    return html.Div([
        level_window_nav(window, prefix="bt-gate-window"),
        html.Div(chart_image(png, style=CHART_IMG), id="bt-gate-img"),
        note(f"When the frozen candidate may enter: {summary}.", "dim"),
    ], style={"marginBottom": 14, "maxWidth": RESEARCH_CHART_MAX_WIDTH})


INSPECT_CHOICES = 500


GRID_ROWS = 200  # rows of the trade-mechanics grid shown; the whole grid is on disk
# Grid metrics a header click ranks the whole grid by (parameters and labels only reorder the rows shown).
GRID_SORT_COLUMNS = [
    "sharpe", "total_pnl_bps", "n_trades", "trade_win_rate", "avg_pnl_per_trade_bps", "median_pnl_bps",
    "avg_holding_days", "time_in_market_pct", "max_drawdown_bps", "open_trades", "earlier_sharpe", "later_sharpe",
    "earlier_pnl_bps", "later_pnl_bps", "closed_pnl_bps",
]


def backtest_grid_view(grid: pl.DataFrame, selected: dict, sort_by: str | None = None) -> html.Div:
    """Every requested entry/exit cell for the frozen candidate.

    No refitting happens here -- the relationship and gate are frozen from
    the discovery candidate; only trade mechanics vary across the grid.
    ``sort_by`` shows the whole grid's top rows by that metric (default: the
    run's rank metric).
    """
    best = selected["metrics"]
    rank_metric = selected.get("rank_metric", "sharpe")
    shown = sort_by if sort_by in grid.columns else rank_metric
    stats = [
        stat_block("cells run", f"{len(grid):,}"),
        stat_block(f"selected {rank_metric}", f"{best[rank_metric]:.2f}"),
        stat_block("best cell", f"entry={best['entry_z']} ({best.get('signal_units', 'standard deviations')}) · {best['exit_style']}={best['exit_param']}"),
        stat_block("total pnl (best)", f"{best['total_pnl_bps']:,.0f} bps"),
        stat_block("trades (best)", f"{best['n_trades']:,}"),
        stat_block("winning closed trades (best)", f"{best['trade_win_rate']:.1%}"),
        stat_block("time in market (best)", f"{best['time_in_market_pct']:.1%}"),
    ]
    cols = [
        "config_id", "signal_kind", "signal_units", "entry_z", "exit_style", "exit_param", "half_life_cap", "signal_stop",
        "stop_loss_bps", "max_entry_half_life", "sharpe", "total_pnl_bps",
        "n_trades", "trade_win_rate", "avg_pnl_per_trade_bps", "median_pnl_bps",
        "avg_holding_days", "time_in_market_pct", "max_drawdown_bps", "open_trades",
        "earlier_sharpe", "later_sharpe", "earlier_pnl_bps", "later_pnl_bps",
        "closed_pnl_bps",
    ]
    ordered = grid.sort(shown, descending=True, nulls_last=True)
    choices = ordered.head(INSPECT_CHOICES)
    if str(best["config_id"]) not in set(choices["config_id"].cast(pl.Utf8).to_list()):
        choices = pl.concat([grid.filter(pl.col("config_id") == best["config_id"]), choices], how="diagonal_relaxed")
    return html.Div([
        html.Div(stats, style={"display": "flex", "gap": 28, "flexWrap": "wrap",
                               "marginBottom": 14, "paddingBottom": 12,
                               "borderBottom": f"1px solid {BORDER}"}),
        info("How this grid is computed",
             "Every cell runs through the vectorised engine (backtest/vector.py), which tests hold to the exact "
             "Engine trade for trade. Inspecting a configuration reruns it through Engine itself and reports any disagreement, "
             "with its median trade P&L. Legs are re-marked and transaction cost applied. Stops are evaluated on "
             "observations, not intraday fills. Ranking uses the earlier period when a split is selected. Later "
             "daily P&L includes positions carried across the split. This is a chronological diagnostic, not a "
             "complete walk-forward validation.",
             f"Clicking a metric's header shows the top {GRID_ROWS} cells of the whole grid by that metric; clicking "
             "it again flips the order. Picking cells by the later columns turns the held-out period into research "
             "data."),
        table(ordered.head(GRID_ROWS).select([c for c in cols if c in ordered.columns]).to_pandas(),
              title=f"backtest grid · top {min(GRID_ROWS, len(ordered)):,} of {len(ordered):,} by {shown}",
              max_rows=GRID_ROWS, float_fmt=",.2f", sortable=True,
              header_props={c: {"data-board-rule": c, "data-board-store": "bt-sort"}
                            for c in GRID_SORT_COLUMNS if c in ordered.columns},
              sorted_by=(shown, "desc")),
        # A select-all grid has 100k+ configurations; listing them all sent tens
        # of MB to the browser and froze the page. Offer the best few hundred.
        field(f"inspect configuration (top {min(INSPECT_CHOICES, len(ordered)):,} of {len(ordered):,} by {shown})",
              dcc.Dropdown(id="bt-inspect", value=str(best["config_id"]), options=[
                  {"label": f"#{r['config_id']} · entry {r['entry_z']} · {exit_label(r)}", "value": str(r["config_id"])}
                  for r in choices.iter_rows(named=True)])),
    ])


# ---- app --------------------------------------------------------------------


def tabs() -> html.Div:
    return html.Div([dcc.Store(id="research-session", data=uuid4().hex),
        dcc.Interval(id="research-progress-poll", interval=750),
        folder_tabs("bench-tabs", "setup", children=[
        dcc.Tab(label="Setup", value="setup", style=TAB_STYLE,
                selected_style=SELECTED_TAB_STYLE, children=setup_tab()),
        dcc.Tab(label="Dislocation", value="dis", style=TAB_STYLE,
                selected_style=SELECTED_TAB_STYLE, children=dislocation_tab()),
        dcc.Tab(label="Regimes", value="reg", style=TAB_STYLE,
                selected_style=SELECTED_TAB_STYLE, children=regimes_tab()),
        dcc.Tab(label="Relative Value", value="rv", style=TAB_STYLE,
                selected_style=SELECTED_TAB_STYLE, children=stub_tab(
                    "Relative Value", [
                        "BLOCKED: PairRVStudy.research scores the forward change in "
                        "rv_value, which is re-marked by a drifting hedge ratio. "
                        "That re-marking is 60.6% of scored variance and correlates "
                        "only 0.63 with holdable P&L (dig/audit_research.py).",
                        "Score a held position instead: d(left) - beta_entry * "
                        "d(right), with the entry beta frozen. The Setup tab's "
                        "re-marking table already computes exactly this split.",
                        "PCRelativeValueStudy fades against rv_value the same way "
                        "and needs the same fix.",
                    ])),
        dcc.Tab(label="Fair Value", value="fv", style=TAB_STYLE,
                selected_style=SELECTED_TAB_STYLE, children=fair_value_tab()),
        dcc.Tab(label="Idio", value="idio", style=TAB_STYLE,
                selected_style=SELECTED_TAB_STYLE, children=idio_tab()),
        dcc.Tab(label="Basis", value="basis", style=TAB_STYLE,
                selected_style=SELECTED_TAB_STYLE, children=basis_tab()),
        dcc.Tab(label="Cross-Market", value="xm", style=TAB_STYLE,
                selected_style=SELECTED_TAB_STYLE, children=cross_market_tab()),
    ])], className="research-bench")


SUB_FOLDER_TABS = {**FOLDER_TABS, "padding": "0"}
SUB_TAB_STYLE = {**FOLDER_TAB, "padding": "6px 14px", "fontSize": 11, "minWidth": 0}
SUB_TAB_SELECTED = {**FOLDER_TAB_SELECTED, "padding": "6px 14px", "fontSize": 11, "minWidth": 0, "color": TEXT}


def fv_placeholder(title: str, what: str, plan: list[str], data: list[str]) -> html.Div:
    """A Fair Value sub-tab that is planned but not built: what it will answer and what it needs."""
    return html.Div([
        html.Div([html.Div(title.upper(), style=HEADING), note(what, "dim")], className="research-banner",
                 style={"display": "block"}),
        html.Div([
            html.Div([html.Span("plan", style=LABEL),
                      html.Ul([html.Li(p, style={"fontSize": 12, "color": TEXT, "marginBottom": 6}) for p in plan])]),
            html.Div([html.Span("data", style=LABEL),
                      html.Ul([html.Li(d, style={"fontSize": 12, "color": TEXT, "marginBottom": 6}) for d in data])]),
        ], style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": 32, "maxWidth": 1100}),
    ])


def pca_controls() -> html.Div:
    return html.Div([
        field("tenors", dcc.Checklist(
            id="fv-pca-tenors", value=PCA_TENORS,
            options=[{"label": f" {t}" + (" (from 2020)" if t == "20y" else " (from 2009)" if t == "7y" else ""),
                      "value": t} for t in sorted(YIELDS, key=lambda t: int(t[:-1]))],
            labelStyle={"display": "block", "fontSize": 12, "marginBottom": 3, "color": TEXT},
            inputStyle={"marginRight": 5})),
        field("history from", dcc.Dropdown(id="fv-pca-start", value="2010-01-01", clearable=False, options=[
            {"label": "2000", "value": "2000-01-01"}, {"label": "2010", "value": "2010-01-01"},
            {"label": "2015", "value": "2015-01-01"}, {"label": "2020", "value": "2020-01-01"}])),
        field("fit window (point-in-time)", dcc.Dropdown(id="fv-pca-window", value=504, clearable=False, options=[
            *[{"label": f"{w} days, trailing", "value": w} for w in PCA_WINDOWS],
            {"label": "whole sample (in-sample, uses the future)", "value": 0}])),
        field("factors kept", dcc.Dropdown(id="fv-pca-factors", value=3, clearable=False, options=[
            {"label": "2 (level, slope)", "value": 2}, {"label": "3 (level, slope, curvature)", "value": 3},
            {"label": "4", "value": 4}])),
        html.Button("Run PCA", id="fv-pca-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("How the fair value is built",
             "Each day, PCA is fitted on the trailing window of curve levels (only data known that day), and the day's "
             "curve is rebuilt from the kept factors. That rebuilt curve is the PCA-implied curve; the residual is "
             "actual minus implied.",
             "z is today's residual over the standard deviation of that tenor's residual history.",
             "The 20y only exists from 2020 and the 7y from 2009; including them shortens the history. Untick the "
             "20y for a longer one."),
    ], className="research-controls")


def regime_pca_controls() -> html.Div:
    def choice(id_, label, value, options):
        return field(label, dcc.Dropdown(id=id_, value=value, clearable=False,
                                         options=[{"label": text, "value": v} for v, text in options]))

    starts = {"3y": " (none Dec 2007 – Nov 2008)", "7y": " (from 2009)", "20y": " (from 2020)"}
    low, high = CUSTOM_CUTS["policy"]
    return html.Div([
        choice("rp-regime", "regime defined by", "policy", DRIVERS.items()),
        choice("rp-cut", "states cut at", "own", [
            ("own", "the regime's own thresholds"), ("thirds", "bottom / top third of the sample"),
            ("quarters", "bottom / top quarter of the sample"), ("custom", "my own cut-offs")]),
        field("low state below", dcc.Input(id="rp-low", type="number", value=low, debounce=True, style=INPUT)),
        field("high state at or above", dcc.Input(id="rp-high", type="number", value=high, debounce=True, style=INPUT)),
        field("part of the curve", dcc.Checklist(
            id="rp-tenors", value=["2y", "5y", "10y", "30y"],
            options=[{"label": f" {t}{starts.get(t, '')}", "value": t} for t in PCA_TENORS],
            labelStyle={"display": "block", "fontSize": 12, "marginBottom": 3, "color": TEXT},
            inputStyle={"marginRight": 5})),
        choice("rp-days", "yield changes over", 1, [(1, "1 day"), (5, "5 days"), (20, "20 days")]),
        choice("rp-size", "factor move", "same", [
            ("same", "same shock in every regime (shape only)"), ("own", "each regime's own 1-sd (shape and vol)")]),
        choice("rp-start", "history from", "2000-01-01", [
            ("2000-01-01", "2000"), ("2010-01-01", "2010"), ("2015-01-01", "2015"), ("2020-01-01", "2020")]),
        info("How the regimes are defined",
             "Policy cycle, rate vol, implied vol, oil and inflation are the Regimes tab's, with its current "
             "settings. 10y direction (±15bp over 20 days, ±25bp over 60), 2s10s slope (below 0 / 100bp and up) "
             "and 10y level (below 2% / 4% and up) are read off the curve.",
             "Any of them can be cut again at the sample's own thirds or quarters, or at your cut-offs, in the units "
             "of its chart. Sample cuts use the whole history, so they describe; they are not a live signal. The "
             "Regimes tab's confirmation period applies to every definition."),
        info("How the sensitivities are built",
             "PCA is fitted on yield changes (bp, not scaled by vol), once on all days and once per state. A "
             "sensitivity is the loading times the size of the factor move; a curve or fly is the sum over its legs "
             "(2s10s = 10y − 2y, 2s5s10s = 2 × 5y − 2y − 10y).",
             "A change counts in the state known at the close it starts from, so a big day does not choose its own "
             "regime. Repeated holiday closes are dropped, and no change spans a hole in the data.",
             "Episodes are unbroken runs of a state. A few long ones can make most of a sample, so whether a state "
             "differs is judged by resampling episodes, not days. Multi-day changes overlap."),
    ], className="research-controls")


def regime_pca_section() -> html.Div:
    return html.Div([
        html.Div([html.Div("PCA BY REGIME", style=HEADING), note(
            "How each part of the curve responds to level, slope and curvature in different environments: the same "
            "factor shock, read off a PCA of the days in each regime. Changes apply as you make them.", "dim")],
            className="research-banner", style={"display": "block"}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "300px minmax(0, 1fr)", "gap": 26,
                        "alignItems": "start"}, children=[
            regime_pca_controls(),
            loader(html.Div(id="rp-out")),
        ]),
        dcc.Store(id="rp-shown"),
    ], style={"borderTop": f"1px solid {BORDER}", "marginTop": 24, "paddingTop": 18})


def pca_tab() -> html.Div:
    return html.Div([
        html.Div([html.Div("PCA · CURVE FAIR VALUE", style=HEADING), note(
            "Level, slope and curvature explain almost all of the curve. Each tenor's gap to the curve they "
            "imply is where it is rich or cheap against the rest of the curve.",
            "dim")], className="research-banner", style={"display": "block"}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "300px minmax(0, 1fr)", "gap": 26,
                        "alignItems": "start"}, children=[
            pca_controls(),
            loader(html.Div(id="fv-pca-out")),
        ]),
        dcc.Store(id="fv-pca-settings"),
        regime_pca_section(),
    ])


def regimes_controls() -> html.Div:
    def choice(id_, label, value, options):
        return field(label, dcc.Dropdown(id=id_, value=value, clearable=False,
                                         options=[{"label": text, "value": v} for v, text in options]))
    return html.Div([
        choice("reg-start", "history from", "2000-01-01",
               [("2000-01-01", "2000"), ("2007-01-01", "2007 (SOFR OIS history)"), ("2015-01-01", "2015")]),
        choice("reg-confirm", "confirm a new state after", 5,
               [(1, "1 day (no confirmation)"), (5, "5 days"), (10, "10 days"), (20, "20 days")]),
        section("Policy cycle", [
            choice("reg-pricing", "hiking / cutting beyond (realized + priced)", 25.0,
                   [(10.0, "±10bp"), (25.0, "±25bp"), (50.0, "±50bp")]),
        ]),
        section("Rate vol · realized and 1m10y implied", [
            choice("reg-vol-window", "realized-vol window", 20, [(10, "10 days"), (20, "20 days"), (60, "60 days")]),
            choice("reg-vol-rank", "ranked against the trailing", 756,
                   [(504, "2 years"), (756, "3 years"), (1260, "5 years")]),
            choice("reg-vol-bands", "low / high vol", "25-75",
                   [("25-75", "bottom 25% / top 25%"), ("10-90", "bottom 10% / top 10%")]),
        ]),
        section("Oil sensitivity", [
            choice("reg-oil-window", "correlation window", 126, [(63, "63 days"), (126, "126 days"), (252, "252 days")]),
            choice("reg-oil-bands", "trades with oil at / none below", "0.3-0",
                   [("0.2-0", "≥ 0.2 / < 0"), ("0.3-0", "≥ 0.3 / < 0"), ("0.4-0.1", "≥ 0.4 / < 0.1")]),
        ]),
        section("Inflation", [
            choice("reg-infl-bands", "5y inflation swap: low below / high at", "225-275",
                   [("200-250", "2.00% / 2.50%"), ("225-275", "2.25% / 2.75%"), ("225-300", "2.25% / 3.00%")]),
        ]),
        html.Button("Update regimes", id="reg-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("How the regimes are built",
             "Every regime uses only data known that day. The policy cycle comes from fed funds futures (history "
             "from 2000): the front-month rate's change over the last six months (moves made) plus the change "
             "priced over the next six (front month vs the contract six months out). Together they span the year "
             "around today, so a cycle shows up as soon as it is priced and stays on while it is delivered.",
             "Inflation is the 5y zero-coupon inflation swap against fixed bands. The 1y swap has bad prints, so "
             "it is not used.",
             "Rate vol is the realized volatility of daily 10y changes, ranked against its own trailing history, "
             "so 'high vol' means high for its recent era. Implied rate vol is the 1m10y ATM swaption normal vol, "
             "ranked the same way; its data starts in September 2021. Oil sensitivity is the rolling correlation of daily 10y "
             "changes with daily changes in front-month WTI, in dollars (percent changes break when WTI went "
             "negative in April 2020).",
             "A new state counts only after it has held for the confirmation period, so a value sitting on a "
             "threshold does not flicker. An episode is one unbroken run of a state: regimes are long and few, so "
             "the episode count is how much independent history a gate really has."),
    ], className="research-controls")


REGIME_WINDOW = "All"  # regimes are about eras, so the charts open on the whole history


def regimes_tab() -> html.Div:
    return remember_controls(html.Div(style={"padding": "18px 24px"}, children=[
        html.Div([html.Div("REGIMES", style=HEADING), note(
            "Causal states of the world: whether the Fed is hiking or cutting, whether realized and implied rate "
            "vol are high or low for their era, whether rates are trading off oil, and where inflation expectations "
            "sit. Check each definition by eye here; discovery can then "
            "use them as gates.", "dim")], className="research-banner", style={"display": "block"}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "300px minmax(0, 1fr)", "gap": 26,
                        "alignItems": "start"}, children=[
            regimes_controls(),
            html.Div([level_window_nav(REGIME_WINDOW, prefix="reg-window"),
                      loader(html.Div(id="reg-out"))]),
        ]),
        dcc.Store(id="reg-shown"),
        dcc.Store(id="reg-window", data=REGIME_WINDOW),
    ]), load_controls())


def regime_params(confirm, pricing, vol_window, vol_rank, vol_bands, oil_window, oil_bands,
                  infl_bands=None) -> RegimeParams:
    """The tab's choices as RegimeParams ('25-75' style bands are low-high)."""
    vol_low, vol_high = (float(x) / 100 for x in str(vol_bands or "25-75").split("-"))
    oil_high, oil_low = (float(x) for x in str(oil_bands or "0.3-0").split("-"))
    infl_low, infl_high = (float(x) for x in str(infl_bands or "225-275").split("-"))
    return RegimeParams(cycle_threshold_bp=float(pricing or 25), vol_window=int(vol_window or 20),
                        inflation_low_bp=infl_low, inflation_high_bp=infl_high,
                        vol_rank_window=int(vol_rank or 756), vol_low=vol_low, vol_high=vol_high,
                        oil_window=int(oil_window or 126), oil_high=oil_high, oil_low=oil_low,
                        confirm=int(confirm or 5))


def regime_parts(series: pl.DataFrame) -> list:
    """Today's components, for regimes built from more than one piece (the policy cycle)."""
    labels = {"policy_rate": "fed funds now", "realized": "moved, last 6m", "priced": "priced, next 6m"}
    last = series.drop_nulls("value")
    if not len(last):
        return []
    row = last.row(-1, named=True)
    return [stat_block(label, f"{row[col]:+.0f} bp" if col != "policy_rate" else f"{row[col]:.0f} bp")
            for col, label in labels.items() if col in series.columns and row.get(col) is not None]


def regime_thresholds(params: RegimeParams) -> dict[str, tuple]:
    """Each regime's cut-offs on its own chart; none for the vols, which are cut on their percentile."""
    return {"policy": (-params.cycle_threshold_bp, params.cycle_threshold_bp), "vol": (), "implied": (),
            "inflation": (params.inflation_low_bp, params.inflation_high_bp),
            "oil": (params.oil_low, params.oil_high)}


def regimes_view(result: dict, params: RegimeParams, window: str = REGIME_WINDOW) -> html.Div:
    """One card per regime: today's state, its timeline (zoomed to ``window``), and its full-history episodes."""
    thresholds = regime_thresholds(params)
    cards = []
    for name, r in result.items():
        now = r["current"]
        value = now.get("value")
        shown = "—" if value is None else f"{value:.2f}" if r["units"] == "correlation" else f"{value:.0f} {r['units']}"
        cards.append(html.Div([
            html.Div([
                stat_block(r["title"], now.get("state", "—")),
                stat_block("value", shown),
                *regime_parts(r["series"]),
                stat_block("since", str(now.get("since", "—"))),
                stat_block("as of", str(now.get("as_of", "—"))),
            ], style={"display": "flex", "gap": 28, "flexWrap": "wrap", "marginBottom": 8}),
            note(r["what"], "dim"),
            _png_img(regime_timeline_chart(r["series"], STATES[name], f"{r['title']} · {r['units']}", r["units"],
                                           thresholds[name], WINDOW_PRESETS.get(window))),
            table(r["episodes"].to_pandas(), title=f"{r['title']} · episodes (full history)", float_fmt=",.2f",
                  headers={"share_of_days": "share of days", "median_days": "median length (d)",
                           "longest_days": "longest (d)", "last_started": "last began"}),
        ], style={"marginBottom": 22, "paddingBottom": 14, "borderBottom": f"1px solid {BORDER}"}))
    return html.Div(cards)


def window_start(dates: pl.Series, window: str):
    """The first date a chart window shows, counted in bars of a daily ``dates`` series (None = all history)."""
    bars = WINDOW_PRESETS.get(window)
    if bars is None or not len(dates):
        return None
    if bars == "YTD":
        return dates[-1].replace(month=1, day=1)
    return dates[max(0, len(dates) - int(bars))]


TP_WINDOW = "5Y"  # the term premium charts open on five years


def term_premium_tab() -> html.Div:
    controls = html.Div([
        field("history from", dcc.Dropdown(id="tp-start", value="2000-01-01", clearable=False, options=[
            {"label": "2000", "value": "2000-01-01"}, {"label": "2010", "value": "2010-01-01"},
            {"label": "2015", "value": "2015-01-01"}])),
        field("regression window (rolling, point-in-time)", dcc.Dropdown(
            id="tp-lookback", value=504, clearable=False,
            options=[{"label": f"{w} days", "value": w} for w in TP_WINDOWS])),
        html.Button("Update", id="tp-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("How this is built",
             f"The {TP_FLY} fly (2 x 10y - 2y - 30y) is regressed on {TP_CURVE} over a rolling window using only data "
             "known each day. Fair value is the fitted fly; the residual (fly - fair value) is how far the 10y sits "
             "against its wings beyond what the curve's slope implies -- a structural, model-free read on long-end "
             "compensation. z divides it by its own rolling standard deviation; R2 is the window's squared "
             f"correlation of the fly with {TP_CURVE}.",
             "The ACM term premium is the NY Fed's model estimate (Adrian, Crump & Moench), downloaded from the NY "
             "Fed and cached for a day. Without the xlrd package only the month-end 10y series is available; "
             "install it (mamba install -n 2s10s xlrd) for the daily series at every tenor."),
    ], className="research-controls")
    return html.Div([
        html.Div([html.Div("TERM PREMIUM", style=HEADING), note(
            f"The {TP_FLY} fly's residual against {TP_CURVE}, beside the NY Fed's ACM term premium: a model-free "
            "proxy and the standard model estimate of the compensation for holding the long end.", "dim")],
            className="research-banner", style={"display": "block"}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "300px minmax(0, 1fr)", "gap": 26,
                        "alignItems": "start"}, children=[
            controls,
            html.Div([level_window_nav(TP_WINDOW, prefix="tp-window"),
                      loader(html.Div(id="tp-out"))]),
        ]),
        dcc.Store(id="tp-shown"),
        dcc.Store(id="tp-window", data=TP_WINDOW),
    ])


def term_premium_view(result: dict, lookback: int, window: str = TP_WINDOW) -> html.Div:
    """Today's numbers, the fly against its fair value, the residual against ACM, beta and R2, and ACM's split."""
    signals = result["signals"]
    live = signals.drop_nulls("residual")
    if live.is_empty():
        return note("Not enough history for the regression window.", "warn")
    now = live.row(-1, named=True)
    acm, tenor, freq = result["acm"], result["tenor"], result["acm_frequency"]
    tp = f"tp{tenor}"
    acm_live = acm.drop_nulls(tp)
    acm_now = acm_live.row(-1, named=True) if len(acm_live) else None
    year_ago = acm_live.filter(pl.col("ts") <= pl.lit(acm_now["ts"]).dt.offset_by("-1y")) if acm_now else None
    acm_change = (acm_now[tp] - year_ago[tp][-1]) if acm_now and year_ago is not None and len(year_ago) else None
    comparison = result["comparison"]
    # Window by date, from the daily data: a bar count on the monthly ACM series would span decades.
    since = window_start(signals["ts"], window)
    if since is not None:
        signals, acm = signals.filter(pl.col("ts") >= since), acm.filter(pl.col("ts") >= since)
    bars = None
    std = float(live["residual"].std())
    beta_col = f"beta_{TP_CURVE}"
    joined = signals.select("ts", pl.col(TP_FLY).alias("2s10s30s fly"), pl.col("fair_value").alias("fair value from 2s10s"),
                            pl.col("residual").alias("fly residual"), pl.col(beta_col).alias("beta to 2s10s"),
                            pl.col("r2").alias("R2"))
    with_acm = joined.join(acm.select("ts", pl.col(tp).alias(f"ACM {tenor}y term premium")), on="ts", how="full",
                           coalesce=True).sort("ts")
    stats = html.Div([
        stat_block("as of", str(now["ts"])),
        stat_block(f"{TP_FLY} fly", f"{now[TP_FLY]:.1f} bp"),
        stat_block("fair value", f"{now['fair_value']:.1f} bp"),
        stat_block("residual", f"{now['residual']:+.1f} bp"),
        stat_block("z", f"{now['z']:+.2f}" if now.get("z") is not None else "—"),
        stat_block(f"beta · R2 ({lookback}d)", f"{now[beta_col]:.2f} · {now['r2']:.2f}"),
        stat_block("residual half-life", f"{result['half_life']:.0f} d" if result.get("half_life") else "—"),
        stat_block(f"ACM {tenor}y term premium", f"{acm_now[tp]:+.0f} bp ({acm_now['ts']})" if acm_now else "—"),
        stat_block("ACM 1y change", f"{acm_change:+.0f} bp" if acm_change is not None else "—"),
    ], style={"display": "flex", "gap": 28, "flexWrap": "wrap", "marginBottom": 14, "paddingBottom": 12,
              "borderBottom": f"1px solid {BORDER}"})
    corr = (f"Fly residual vs ACM {tenor}y on ACM's {'dates' if freq == 'daily' else 'month-ends'}: correlation "
            f"{comparison['level_corr']:+.2f} in levels, {comparison['change_corr']:+.2f} in changes."
            if comparison.get("level_corr") is not None and comparison.get("change_corr") is not None else "")
    return html.Div([
        stats,
        _png_img(series_chart(with_acm, ["fly residual", f"ACM {tenor}y term premium"],
                              f"fly residual vs ACM {tenor}y term premium", yaxis_title="residual bp",
                              left=[f"ACM {tenor}y term premium"], yaxis_right_title="ACM bp",
                              hlines=[{"value": k * std, "style": "dotted", "color": DIM, "alpha": 0.7}
                                      for k in (-2, -1, 1, 2)] + [{"value": 0.0, "style": "solid", "color": DIM}],
                              window_bars=bars, line_colors={"fly residual": ORANGE,
                                                             f"ACM {tenor}y term premium": C2})),
        note(corr + (" ACM here is month-end only; install xlrd for the daily series." if freq != "daily" else ""),
             "dim"),
        _png_img(series_chart(joined, ["2s10s30s fly", "fair value from 2s10s"],
                              f"{TP_FLY} vs its fair value from {TP_CURVE} ({lookback}d rolling)", window_bars=bars,
                              line_colors={"2s10s30s fly": ORANGE, "fair value from 2s10s": C2})),
        _png_img(series_chart(joined, ["beta to 2s10s", "R2"], f"rolling beta to {TP_CURVE} and R2", yaxis_title="beta",
                              left=["R2"], yaxis_right_title="R2", window_bars=bars,
                              line_colors={"beta to 2s10s": ORANGE, "R2": DIM}, fig_height=3.6)),
        _png_img(series_chart(acm.select("ts", pl.col(f"fitted{tenor}").alias(f"ACM fitted {tenor}y yield"),
                                         pl.col(f"expected{tenor}").alias("expected path (risk-neutral)"),
                                         pl.col(tp).alias("term premium")),
                              [f"ACM fitted {tenor}y yield", "expected path (risk-neutral)", "term premium"],
                              f"ACM {tenor}y: yield = expected path + term premium", window_bars=bars,
                              left=["term premium"], yaxis_right_title="term premium bp",
                              line_colors={f"ACM fitted {tenor}y yield": "#333", "expected path (risk-neutral)": C2,
                                           "term premium": ORANGE})),
    ])


INFL_WINDOW = "5Y"


def inflation_tab() -> html.Div:
    controls = html.Div([
        field("carry horizon", dcc.Dropdown(id="infl-horizon", value="3m", clearable=False,
                                            options=[{"label": k, "value": k} for k in HORIZONS])),
        field("history from", dcc.Dropdown(id="infl-start", value="2004-01-01", clearable=False, options=[
            {"label": "2004 (inflation swaps start)", "value": "2004-01-01"}, {"label": "2010", "value": "2010-01-01"},
            {"label": "2015", "value": "2015-01-01"}])),
        html.Button("Update", id="infl-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("How carry is measured",
             "A long breakeven (long TIPS, short nominals) earns realized inflation on the TIPS and pays the "
             "breakeven on the nominal. Over the horizon h that is (near-term inflation - breakeven) x h; divided by "
             "the tenor as a duration proxy it is in breakeven bp. Near-term inflation is the 1y zero-coupon "
             "inflation swap (no CPI fixings are in the database).",
             "Roll-down is the breakeven sliding along the curve as an N-year becomes an (N-h)-year, read off the "
             "inflation swap curve (the breakeven curve has only 5/10/30y points). Carry = accrual + roll-down: how "
             "many bp the breakeven can fall over the horizon before a long loses money. Carry / vol divides it by "
             "the breakeven's realized vol over the same horizon (last 63 days).",
             "Isolated one-day inflation-swap spikes -- a print that jumps more than 40bp (1y) or 20bp (longer "
             "tenors) away from both neighbours, which agree -- are treated as bad prints (e.g. Good Friday 2024's "
             "sign flip) and replaced by the previous print. Real moves, like late 2008's collapse, stay."),
    ], className="research-controls")
    return html.Div([
        html.Div([html.Div("INFLATION · BREAKEVEN CARRY", style=HEADING), note(
            "What a long breakeven earns if nothing moves: near-term inflation accrued against the breakeven paid, "
            "plus the roll down the inflation curve, for 5, 10 and 30y breakevens.", "dim")],
            className="research-banner", style={"display": "block"}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "300px minmax(0, 1fr)", "gap": 26,
                        "alignItems": "start"}, children=[
            controls,
            html.Div([level_window_nav(INFL_WINDOW, prefix="infl-window"),
                      loader(html.Div(id="infl-out"))]),
        ]),
        dcc.Store(id="infl-shown"),
        dcc.Store(id="infl-window", data=INFL_WINDOW),
    ])


def inflation_view(series: pl.DataFrame, horizon: str, window: str = INFL_WINDOW) -> html.Div:
    """Today's carry by tenor, the carry history, the 10y's components, and breakevens vs the 1y swap."""
    live = series.drop_nulls("carry10")
    if live.is_empty():
        return note("Not enough inflation data for the chosen history.", "warn")
    today = carry_table(series)
    scale = max(float(today["carry_bp"].abs().max() or 0), 0.5)
    since = window_start(series["ts"], window)
    shown = series.filter(pl.col("ts") >= since) if since is not None else series
    tenors = list(BREAKEVENS)
    zero = [{"value": 0.0, "style": "solid", "color": DIM}]
    return html.Div([
        html.Div([stat_block("as of", str(live["ts"][-1])), stat_block("horizon", horizon),
                  stat_block("1y inflation swap", f"{live['is1'][-1]:.0f} bp")],
                 style={"display": "flex", "gap": 28, "flexWrap": "wrap", "marginBottom": 14, "paddingBottom": 12,
                        "borderBottom": f"1px solid {BORDER}"}),
        table(today.to_pandas(), title=f"breakeven carry over {horizon} · in breakeven bp", float_fmt=",.2f",
              headers={"level_bp": "breakeven", "1y_infl_swap_bp": "1y infl swap", "accrual_bp": "accrual",
                       "roll_bp": "roll-down", "carry_bp": "carry", "vol_bp": f"{horizon} vol",
                       "carry_per_vol": "carry / vol"},
              cell_style=lambda column, value, _row: _diverging(value, scale) if column == "carry_bp" else None),
        _png_img(series_chart(shown.select("ts", *[pl.col(f"carry{n}").alias(f"{n}y") for n in tenors]),
                              [f"{n}y" for n in tenors], f"breakeven carry over {horizon} (bp)", hlines=zero,
                              line_colors={"5y": ORANGE, "10y": C2, "30y": DIM})),
        _png_img(series_chart(shown.select("ts", pl.col("accrual10").alias("accrual"), pl.col("roll10").alias("roll-down"),
                                           pl.col("carry10").alias("carry")),
                              ["carry", "accrual", "roll-down"], f"10y breakeven carry over {horizon}: accrual + roll-down",
                              hlines=zero, line_colors={"carry": "#333", "accrual": ORANGE, "roll-down": C2},
                              fig_height=3.8)),
        _png_img(series_chart(shown.select("ts", pl.col("is1").alias("1y inflation swap"),
                                           *[pl.col(f"be{n}").alias(f"{n}y breakeven") for n in tenors]),
                              ["1y inflation swap", *[f"{n}y breakeven" for n in tenors]],
                              "breakevens vs near-term inflation (1y inflation swap)",
                              line_colors={"1y inflation swap": "#333", "5y breakeven": ORANGE, "10y breakeven": C2,
                                           "30y breakeven": DIM})),
        note("Carry is positive while near-term inflation runs above the breakeven, and when the inflation curve "
             "slopes up enough to roll down. Long-dated carry is small next to the breakeven's own volatility.", "dim"),
    ])


IDIO_WINDOW = "5Y"


def _stats_bar(*blocks) -> html.Div:
    return html.Div(list(blocks), style={"display": "flex", "gap": 28, "flexWrap": "wrap", "marginBottom": 14,
                                         "paddingBottom": 12, "borderBottom": f"1px solid {BORDER}"})


def _idio_layout(title: str, what: str, controls: html.Div, prefix: str, body=None) -> html.Div:
    """Banner, the controls column and the output column. `body` replaces the default output column (the chart
    window and one `{prefix}-out` area) for a tab that lays out its own sections."""
    return html.Div([
        html.Div([html.Div(title.upper(), style=HEADING), note(what, "dim")], className="research-banner",
                 style={"display": "block"}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "300px minmax(0, 1fr)", "gap": 26,
                        "alignItems": "start"}, children=[
            controls,
            body if body is not None else html.Div([level_window_nav(IDIO_WINDOW, prefix=f"{prefix}-window"),
                                                    loader(html.Div(id=f"{prefix}-out"))]),
        ]),
        dcc.Store(id=f"{prefix}-shown"),
        dcc.Store(id=f"{prefix}-window", data=IDIO_WINDOW),
    ])


def sofr_ff_tab() -> html.Div:
    controls = html.Div([
        field("months ahead", dcc.Dropdown(id="sf-ahead", value=2, clearable=False,
                                           options=[{"label": f"{k}", "value": k} for k in SF_AHEADS])),
        field("range lookback (days)", dcc.Dropdown(id="sf-lookback", value=126, clearable=False,
                                                    options=[{"label": f"{k}", "value": k} for k in SF_LOOKBACKS])),
        field("signal", dcc.Dropdown(id="sf-adjust", value="adj", clearable=False, options=[
            {"label": "seasonally adjusted basis", "value": "adj"}, {"label": "raw basis", "value": "raw"}])),
        field("entry |z|", dcc.Dropdown(id="sf-entry", value=2.0, clearable=False,
                                        options=[{"label": f"{k}", "value": k} for k in (1.0, 1.5, 2.0, 2.5, 3.0)])),
        field("exit |z|", dcc.Dropdown(id="sf-exit", value=0.5, clearable=False,
                                       options=[{"label": f"{k}", "value": k} for k in (0.0, 0.25, 0.5, 1.0)])),
        field("time stop (days)", dcc.Dropdown(id="sf-hold", value=40, clearable=False,
                                               options=[{"label": f"{k}", "value": k} for k in (10, 20, 40, 60)])),
        field("round-trip cost (bp)", dcc.Dropdown(id="sf-cost", value=0.5, clearable=False,
                                                   options=[{"label": f"{k}", "value": k} for k in (0.0, 0.25, 0.5, 1.0)])),
        html.Button("Update", id="sf-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("What the basis is",
             "One-month SOFR (SER) and 30-day Fed Funds (FF) futures both settle to the average of a daily fixing "
             "over the calendar month. For the same delivery month, (FF - SER) x 100 is the market's expected "
             "SOFR - EFFR in bp. Positive: repo above fed funds (reserves scarce, collateral heavy, quarter/year-end, "
             "tax dates). Negative: a cash glut.",
             "Long basis = long FF, short SER: gains when SOFR rises against EFFR. FF is $41.67 a bp and SER $25, "
             "so 3 FF : 5 SER is bp-neutral. P&L here is in bp of basis per unit."),
        info("How the signal and backtest work",
             "The basis for a fixed number of months ahead is stitched across month rolls. z = (value - rolling "
             "mean) / rolling sd. The seasonal adjustment subtracts the usual premium of that delivery month "
             "(December's year-end, May's bill paydowns) over its neighbours, averaged over strictly earlier days.",
             "Trades fade z beyond the entry level, decided at the close and done at the next close, holding the "
             "signalled delivery month to the end. Exit when z is back inside the exit level or crosses zero, at the "
             "time stop, or on the first day of the contract's own delivery month."),
    ], className="research-controls")
    return _idio_layout("SOFR / Fed Funds basis", "SOFR minus EFFR priced for the same month, against its own "
                        "range: fade it when funding pressure looks stretched, with seasonal turns stripped out.",
                        controls, "sf")


def sofr_ff_view(result: dict, window: str) -> html.Div:
    sig, bt = result["signal"].drop_nulls("z"), result["backtest"]
    if sig.is_empty():
        return note("Not enough matched SOFR / FF history for this lookback.", "warn")
    now, summary = sig.row(-1, named=True), bt["summary"]
    since = window_start(sig["ts"], window)
    shown = sig.filter(pl.col("ts") >= since) if since is not None else sig
    equity = bt["equity"].filter(pl.col("ts") >= since) if since is not None else bt["equity"]
    label = "adjusted basis" if result["adjust"] else "basis"
    zero = [{"value": 0.0, "style": "solid", "color": DIM}]
    trades = bt["trades"].sort("entry", descending=True)
    return html.Div([
        _stats_bar(stat_block("as of", str(now["ts"])), stat_block(f"{result['ahead']}m-ahead basis",
                                                                    f"{now['basis']:+.2f} bp"),
                   stat_block(label, f"{now['value']:+.2f} bp"), stat_block("range mean", f"{now['mean']:+.2f} bp"),
                   stat_block("z", f"{now['z']:+.2f}", alert=abs(now["z"]) > 2),
                   stat_block("trades", f"{summary['trades']}"),
                   stat_block("win rate", f"{summary['win_rate']:.0%}" if summary["win_rate"] is not None else "—"),
                   stat_block("total", f"{summary['total_bp']:+.1f} bp")),
        table(result["today"].to_pandas(), title="today's strip · basis = (FF - SER) x 100 · turn = premium over "
              "neighbouring months · seasonal = its usual turn so far", float_fmt=",.2f"),
        _png_img(series_chart(shown.select("ts", pl.col("value").alias(label), pl.col("mean").alias("range mean"),
                                           (pl.col("mean") + 2 * pl.col("sd")).alias("+2 sd"),
                                           (pl.col("mean") - 2 * pl.col("sd")).alias("-2 sd")),
                              [label, "range mean", "+2 sd", "-2 sd"],
                              f"{result['ahead']}m-ahead SOFR - EFFR {label} and its {result['lookback']}d range",
                              hlines=zero, line_colors={label: ORANGE, "range mean": "#333", "+2 sd": DIM,
                                                        "-2 sd": DIM})),
        _png_img(series_chart(shown.select("ts", "z"), ["z"], "z-score", yaxis_title="z", fig_height=3.2,
                              hlines=zero + [{"value": k, "style": "dotted", "color": DIM} for k in (-2, 2)],
                              line_colors={"z": C2})),
        _png_img(series_chart(equity.select("ts", pl.col("equity").alias("cumulative P&L")), ["cumulative P&L"],
                              "fade-the-range backtest · cumulative bp of basis per unit", fig_height=3.4,
                              hlines=zero, line_colors={"cumulative P&L": "#333"})),
        table(result["forward"].to_pandas(), title="does a stretched basis come back? average change of the "
              "signalled contract after each z bucket (bp; positive = wider)", float_fmt=",.2f"),
        table(result["shocks"].to_pandas(), title="after equity sell-offs (5-day S&P return below -2 sd of the "
              "past year) vs all days · same contract, bp", float_fmt=",.2f"),
        table(result["seasonal"].to_pandas(), title="turn premium by delivery month · whole sample, descriptive",
              float_fmt=",.2f"),
        table(trades.to_pandas(), title="closed trades", float_fmt=",.2f") if not trades.is_empty()
        else note("No closed trades with these settings.", "dim"),
        note("Overlapping forward windows: bucket averages describe, they are not significance tests. Not modelled: "
             "the realized SOFR and EFFR fixings (not in the database yet), so the basis cannot be compared with "
             "today's spot spread.", "dim"),
    ])


def cta_tab() -> html.Div:
    controls = html.Div([
        field("tenor", dcc.Dropdown(id="cta-tenor", value="10y", clearable=False,
                                    options=[{"label": k, "value": k} for k in CTA_TENORS])),
        field("history from", dcc.Dropdown(id="cta-start", value="2000-01-01", clearable=False, options=[
            {"label": "2000", "value": "2000-01-01"}, {"label": "2010", "value": "2010-01-01"},
            {"label": "2018", "value": "2018-01-01"}])),
        html.Button("Update", id="cta-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("How positioning is replicated",
             "Each lookback (21, 63, 126, 252 days) scores the yield move over that window against the move "
             "ordinary vol would make (63-day daily sd x sqrt of the window), clipped to +-1. Position is minus "
             "the average: +1 is max long bonds, -1 max short.",
             "Flip yields are known a day ahead: tomorrow each lookback compares against a fixed past day. Flow is "
             "the change in replicated position if tomorrow's yield moved by the given amount: where it is large, "
             "trend followers add to the move."),
        info("CFTC check",
             "Leveraged-fund positions from the CFTC are shown as weekly changes. Their level is dominated by the "
             "cash-futures basis trade, so it is not a CTA position."),
    ], className="research-controls")
    return _idio_layout("CTA trend positioning", "How long or short trend followers likely are, the yields where "
                        "they flip, and how much they would trade on the next move.", controls, "cta")


def cta_view(result: dict, window: str) -> html.Div:
    pos, tenor = result["positions"], result["tenor"]
    if pos.is_empty():
        return note("Not enough history for a 252-day trend.", "warn")
    now = pos.row(-1, named=True)
    since = window_start(pos["ts"], window)
    shown = pos.filter(pl.col("ts") >= since) if since is not None else pos
    zero = [{"value": 0.0, "style": "solid", "color": DIM}]
    check = result["cftc_check"]
    lookbacks = [c for c in pos.columns if c.startswith("s") and c[1:].isdigit()]
    cftc = result["cftc"].filter(pl.col("ts") >= shown["ts"][0]) if "lev_pct" in result["cftc"].columns else None
    return html.Div([
        _stats_bar(stat_block("as of", str(now["ts"])), stat_block(f"{tenor} yield", f"{now['y'] / 100:.3f}%"),
                   stat_block("replicated position", f"{now['position']:+.2f}", alert=abs(now["position"]) > 0.8),
                   stat_block("5-day flow", f"{now['flow5']:+.2f}"),
                   stat_block("daily vol", f"{now['vol']:.1f} bp"),
                   stat_block("CFTC weekly check", f"corr {check['corr']:+.2f} over {check['weeks']} wks"
                              if check["corr"] is not None else "—")),
        table(result["triggers"].to_pandas(), title="per lookback · score (+ = long bonds) and the yields that flip "
              "it or make it a full position tomorrow", float_fmt=",.3f"),
        table(result["flow"].to_pandas(), title="if tomorrow's yield moved by ... · replicated position and the flow "
              "(+ = buying bonds)", float_fmt=",.3f"),
        _png_img(series_chart(shown.select("ts", (pl.col("y") / 100).alias(f"{tenor} yield %"), "position"),
                              [f"{tenor} yield %", "position"], f"{tenor} yield and replicated trend position",
                              yaxis_title="position", left=[f"{tenor} yield %"], yaxis_right_title="yield %",
                              hlines=zero, line_colors={f"{tenor} yield %": "#333", "position": ORANGE})),
        _png_img(series_chart(shown.select("ts", *[(-pl.col(c)).alias(f"{c[1:]}d") for c in lookbacks]),
                              [f"{c[1:]}d" for c in lookbacks], "score by lookback (+ = long bonds)",
                              yaxis_title="score", fig_height=3.4, hlines=zero)),
        table(result["predictive"].to_pandas(), title="does trend flow come before more of the same move? bond "
              "return = minus the yield change, bp", float_fmt=",.3f"),
        _png_img(series_chart(cftc.select("ts", pl.col("lev_pct").alias("leveraged funds"),
                                          pl.col("am_pct").alias("asset managers")),
                              ["leveraged funds", "asset managers"], "CFTC net futures position, % of open interest",
                              yaxis_title="%", fig_height=3.4, hlines=zero,
                              line_colors={"leveraged funds": ORANGE, "asset managers": C2}))
        if cftc is not None and not cftc.is_empty() else note("No CFTC data in this window.", "dim"),
        note("Overlapping forward windows: correlations describe, they are not significance tests. The replication "
             "is a generic trend model, not any fund's book; real CTAs also risk-scale by vol and trade futures "
             "across many markets.", "dim"),
    ])


def gamma_tab() -> html.Div:
    controls = html.Div([
        field("history from", dcc.Dropdown(id="gm-start", value="2024-06-01", clearable=False, options=[
            {"label": "Jun 2024 (backfill start)", "value": "2024-06-01"}, {"label": "2025", "value": "2025-01-01"},
            {"label": "2026", "value": "2026-01-01"}])),
        field("CFTC regression window (weeks)", dcc.Dropdown(id="gm-cftc-lookback", value=52, clearable=False,
                                                             options=[{"label": f"{k}", "value": k}
                                                                      for k in GAMMA_CFTC_LOOKBACKS])),
        html.Button("Update", id="gm-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("The engine",
             "Every listed TY option in md.opt_eod -- quarterly, serial and weekly (Mon-Fri) expiries -- gets an "
             "implied vol from its settlement (Black-76 on its quarterly future, out-of-the-money side) and its "
             "delta, gamma, vega, vanna and charm. data_pull/build_opt_exposure.py stores them per option, per "
             "strike (md.opt_strike_exposure) and as daily levels (md.opt_levels, md.opt_profile).",
             "Raw positioning: open interest does not say who is long. Calls and puts are kept apart; 'net' is calls "
             "minus puts -- the book of a holder long calls and short puts. Walls, the gamma peak and max pain do not "
             "depend on that sign; the flip and the hedge flows do.",
             "Flip: the futures move where net gamma changes sign, revaluing every option with vols held. Call / put "
             "wall: the strike with the most call / put gamma x open interest. Hedge flow: futures the net holder "
             "trades to stay delta-neutral after the move (+ buys). Open interest for a day is published the next "
             "morning, so tests start from the following close."),
        info("CFTC estimate",
             "Futures-and-options positions minus futures-only positions is each group's delta-equivalent options "
             "position (weekly, from 2006). If dealers are long gamma, their options delta rises as yields fall: "
             "minus the rolling slope of its weekly change on the 10y yield change estimates their gamma, in "
             "contracts per bp, usable from the Friday release."),
    ], className="research-controls")
    return _idio_layout("Options gamma", "Where options hedging in TY sits strike by strike, where it flips, and "
                        "whether the future respects those levels.", controls, "gm")


def gamma_view(result: dict, window: str) -> html.Div:
    levels, est = result["levels"], result["cftc"]
    zero = [{"value": 0.0, "style": "solid", "color": DIM}]
    parts = []
    if not levels.is_empty():
        now = result["today"]
        px, flip_level = now["px"], now["flip"]
        marks = {"future": px, **({"flip": flip_level} if flip_level is not None else {}),
                 "call wall": now["call_wall"], "put wall": now["put_wall"]}
        since = window_start(levels["ts"], window)
        shown = levels.filter(pl.col("ts") >= since) if since is not None else levels
        prof, ladder = result["profile"], result["ladder"]
        parts += [
            _stats_bar(stat_block("as of", str(now["ts"])), stat_block(now["underlying"], f"{px:.3f}"),
                       stat_block("net gamma (calls - puts)", f"{now['net_gamma']:+,.0f} fut / pt",
                                  alert=now["net_gamma"] < 0),
                       stat_block("gross gamma", f"{now['gross_gamma']:,.0f} fut / pt"),
                       stat_block("flip", f"{flip_level:.2f} ({now['flip_move']:+.2f})" if flip_level is not None
                                  else "none within ±4 pts"),
                       stat_block("call / put wall", f"{now['call_wall']:g} / {now['put_wall']:g}"),
                       stat_block("gamma peak · max pain", f"{now['gamma_peak']:g} · {now['max_pain']:g}"),
                       stat_block("weeklies' share of gamma", f"{now['weekly_gamma_share']:.0%}"
                                  if now["weekly_gamma_share"] is not None else "—")),
            _png_img(ladder_chart(ladder["strike"].to_list(),
                                  {"calls · weekly": ladder["call_weekly"].to_list(),
                                   "calls · standard": ladder["call_standard"].to_list()},
                                  {"puts · weekly": ladder["put_weekly"].to_list(),
                                   "puts · standard": ladder["put_standard"].to_list()},
                                  "gamma x open interest by strike, all expiries (calls up, puts down)",
                                  "futures per point", vlines=marks)),
            _png_img(xy_chart([px + m for m in prof["move"].to_list()],
                              {"calls": prof["call_gamma"].to_list(), "puts": prof["put_gamma"].to_list(),
                               "net (calls - puts)": prof["net_gamma"].to_list()},
                              "open-interest gamma if the front future were at each price · futures per point",
                              xaxis_title="front future price", yaxis_title="futures per point", vlines=marks,
                              line_colors={"calls": C2, "puts": C0, "net (calls - puts)": ORANGE})),
            table(result["flows"].to_pandas(), title="hedge flow: futures the net holder trades to stay neutral "
                  "after each move (+ buys) and as a share of 20-day average TY volume", float_fmt=",.3f"),
            table(result["positioning"].to_pandas(), title="today's positioning: the strikes where open interest "
                  "changed most", float_fmt=",.0f"),
            _png_img(series_chart(shown.select("ts", pl.col("px").alias("front future"), "flip",
                                               pl.col("call_wall").alias("call wall"),
                                               pl.col("put_wall").alias("put wall")),
                                  ["front future", "flip", "call wall", "put wall"],
                                  "front future against its options levels", yaxis_title="price",
                                  line_colors={"front future": "#333", "flip": ORANGE, "call wall": C2,
                                               "put wall": C0})),
            _png_img(series_chart(shown.select("ts", pl.col("net_gamma").alias("net gamma"),
                                               pl.col("gross_gamma").alias("gross gamma")),
                                  ["net gamma", "gross gamma"], "net and gross open-interest gamma at the day's price",
                                  yaxis_title="futures per point", hlines=zero, fig_height=3.4,
                                  line_colors={"net gamma": ORANGE, "gross gamma": DIM})),
            table(result["regime"].to_pandas(), title=f"regime: the next {result['horizon']} days by where the future "
                  "sits against the flip (moves in 20-day sd units)", float_fmt=",.3f")
            if not result["regime"].is_empty() else note("Too few days for the regime test.", "dim"),
            table(result["walls"].to_pandas(), title=f"walls: closes through each wall within {result['horizon']} "
                  "days, against a placebo half a point further out", float_fmt=",.3f"),
        ]
    else:
        parts.append(note("No levels in md.opt_levels. Run data_pull/pull_options.py, then "
                          "data_pull/build_opt_exposure.py.", "warn"))
    if not est.is_empty():
        last = est.row(-1, named=True)
        cftc_shown = est.filter(pl.col("ts") >= levels["ts"][0]) if window != "MAX" and not levels.is_empty() else est
        parts += [
            html.Div("CFTC · WEEKLY, FROM 2006", style={**HEADING, "marginTop": 18, "marginBottom": 8}),
            _stats_bar(stat_block("report", str(last["ts"])),
                       stat_block("dealer options delta", f"{last['dealer']:+,.0f} fut"),
                       stat_block("estimated dealer gamma", f"{last['gamma_est']:+,.0f} fut / bp",
                                  alert=last["gamma_est"] < 0),
                       stat_block(f"fit R2 ({result['cftc_lookback']}w)", f"{last['r2']:.2f}")),
            _png_img(series_chart(est.select("ts", pl.col("dealer").alias("dealers"),
                                             pl.col("asset_mgr").alias("asset managers"),
                                             pl.col("lev_money").alias("leveraged funds")),
                                  ["dealers", "asset managers", "leveraged funds"],
                                  "10y note options, delta-equivalent futures by trader group (CFTC)",
                                  yaxis_title="futures", hlines=zero, fig_height=3.6,
                                  line_colors={"dealers": ORANGE, "asset managers": C2, "leveraged funds": "#333"})),
            _png_img(series_chart(est.select("ts", pl.col("gamma_est").alias("estimated dealer gamma")),
                                  ["estimated dealer gamma"], f"estimated dealer gamma, {result['cftc_lookback']}-week "
                                  "rolling (futures per bp; + = long gamma)", yaxis_title="futures / bp",
                                  hlines=zero, fig_height=3.4, line_colors={"estimated dealer gamma": ORANGE})),
            table(result["cftc_tests"].to_pandas(), title="10y yield vol after each release, by sign of the "
                  "estimate · compare vol change, not level: high-vol years dominate the level", float_fmt=",.2f"),
        ]
    parts.append(note("Weeklies are stored from late September 2026 (backfill with pull_options.py backfill-weekly); "
                      "earlier levels miss them. Overlapping windows: the tables describe, they are not significance "
                      "tests.", "dim"))
    return html.Div(parts)


BASIS_BOND_HEADERS = {
    "bond": "Bond", "cusip": "CUSIP", "cf": "CF", "clean": "Price", "yld": "Yield", "gross_32": "Gross (32)",
    "carry_32": "Carry (32)", "delivers": "Delivers", "net_32": "Net (32)", "switch_32": "Switch (32)", "timing_32": "Early dlv (32)",
    "wild_32": "Wild card (32)", "model_32": "Model (32)", "rich_32": "Net − model (32)",
    "implied_repo": "IRR %", "irr_spread_bp": "IRR − fin (bp)",
    "dv01_usd": "DV01 $", "dv01_cf_usd": "DV01/CF $", "p_ctd": "P(CTD)",
}
BASIS_BOND_FORMATS = {
    "cf": "{:.4f}", "clean": "{:.3f}", "yld": "{:.3f}", "gross_32": "{:+.2f}", "carry_32": "{:+.2f}",
    "net_32": "{:+.2f}", "switch_32": "{:.2f}", "timing_32": "{:.2f}", "wild_32": "{:.2f}", "model_32": "{:.2f}", "rich_32": "{:+.2f}", "implied_repo": "{:.3f}", "irr_spread_bp": "{:+.0f}", "dv01_usd": "{:,.2f}",
    "dv01_cf_usd": "{:,.2f}", "p_ctd": "{:.1f}%",
}
# one pastel per bond, shared by its basket row and its cells in the CTD matrix
BASIS_PASTELS = ["#FAD7A0", "#AED6F1", "#A9DFBF", "#F5B7B1", "#D7BDE2", "#F9E79F", "#A3E4D7", "#F5CBA7",
                 "#C5CAE9", "#DCEDC8", "#F8BBD0", "#B2EBF2"]


BASIS_AXIS = "2px solid #222"     # the unmoved row and column of the CTD matrix
BASIS_TODAY = "3px solid #D0021B"  # the unmoved cell: today's CTD
BASIS_TIGHT = {"minWidth": 0}      # columns as wide as their contents, not stretched across the page


def basis_pastel(i: int) -> str:
    """The i-th bond colour: the hand-picked pastels, then evenly spread hues for long baskets."""
    if i < len(BASIS_PASTELS):
        return BASIS_PASTELS[i]
    return f"hsl({(i * 137.5) % 360:.0f}, 55%, {82 + 6 * (i % 2)}%)"


def basis_tab() -> html.Div:
    controls = html.Div([
        field("curve the basket sits on", dcc.Dropdown(id="basis-curve", value="auto", clearable=False, options=[
            {"label": "contract default", "value": "auto"}, *[{"label": k, "value": k} for k in BASIS_CURVES]])),
        field("vol lookback (days)", dcc.Dropdown(id="basis-lookback", value=252, clearable=False,
                                                  options=[{"label": f"{k}", "value": k} for k in BASIS_LOOKBACKS])),
        html.Button("Update", id="basis-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("The basket table",
             "Each deliverable is priced against the future. Gross basis = price − future × CF. Carry = gross − net. "
             "Net basis is what is left after carry to delivery: the delivery option premium. IRR is the implied "
             "repo of buying the bond and delivering it; the highest IRR is the CTD. Each bond has its own "
             "colour, used again in the matrix. Bond prices are 3pm New York closes, struck with the futures "
             "settlement.",
             "Switch is what the bond's basis is worth at delivery in the matrix's scenarios: CF × (its converted "
             "price − the cheapest converted price), probability-weighted. Early dlv and Wild card are the timing "
             "options. Model is the three added up, in the same 32nds as Net. Net − model above zero means the "
             "market charges more for the options than the model says they are worth (basis rich: a sale); below "
             "zero, less (cheap: a buy).",
             "Delivers is the day a short holding that bond would deliver it: the first delivery day (early) when "
             "its carry to delivery is negative, so every day held costs money, else the last (late). Blank for "
             "bonds not issued yet and for contracts outside the US.",
             "DV01 $ is per contract face; DV01/CF is the DV01 the future would carry if that bond were the one "
             "delivered. Financing is the front SOFR future, delivery the contract's last delivery day: the last "
             "business day of the month, or for TU and FV the third business day of the next."),
        info("The delivery options",
             "Named as in the Red Book (Burghardt, ch. 3). Switch and quality are two names for one option: the "
             "short delivers whichever bond is cheapest, so any change of CTD while the future still trades is "
             "worth something. Three things drive it: yield levels (duration decides which bond is cheap), yield "
             "spreads between the deliverables, and new issues joining the basket.",
             "The end-of-month option is the same switch after the last trading day, when the futures price is "
             "fixed and DV01, not duration, decides. It is not valued on its own here: the switch scenarios run "
             "to the last delivery day as if the future traded until then.",
             "The timing options are about when to deliver. Carry: with negative carry the short delivers on "
             "the first day, giving up the switch value the month still holds. Wild card: futures settle at 2pm "
             "Chicago and delivery notices close in the evening; a basis position holds 1 bond per CF futures, "
             "so delivering leaves a tail of (1 − CF) bonds to trade at the evening's price against a fixed "
             "invoice. It pays (1 − CF) × the price move, less the basis given up on the CF futures. Limit "
             "moves, the third timing option, are not valued.",
             "Both timing options are worked out for the CTD on today's forwards and reach every bond through "
             "the futures price, so a bond's share is its CF × the CTD's value / the CTD's CF."),
        info("Contracts outside the US",
             "DU, OE, RX and UB are the German Schatz, Bobl, Bund and Buxl; OAT is France; IK and BTS the long and "
             "short BTP; G the long gilt; CV, XQ and CN the Canadian 2-, 5- and 10-year; JB the 10-year JGB. Each "
             "is priced on its own bonds, coupon frequency, settlement lag and overnight rate, and its scenarios "
             "use that country's benchmark yields. Basis columns are in 100ths of a price point, DV01 in the "
             "contract's currency.",
             "Eurex and Osaka deliver on a single day, so those contracts have no timing options. The gilt and "
             "the Canadian contracts deliver on any day of the month; here they are priced to the last day and "
             "their timing options are not valued, which understates them when carry is negative. Bonds not "
             "issued yet are not added to these baskets, and bond closes are not struck at the exchange's "
             "settlement time."),
        info("Bonds not issued yet",
             "A basket grows until delivery: every new issue auctioned before the last delivery day joins it. "
             "Those are marked * and compete in the matrix. A * bond has no price, so its yield is read off the "
             "basket (nearest bond plus the basket's yield slope), its net basis is its forward price at that "
             "yield less future x CF, and gross, carry and IRR are blank.",
             "Until Treasury sets its coupon at auction, the coupon is estimated too: the modelled yield rounded "
             "down to an eighth, with the CME conversion factor at that coupon, held fixed across the scenarios. "
             "A bond already issued that the auction table does not have yet is modelled the same way."),
        info("The CTD matrix",
             "Each bond's forward yield is shifted by a parallel move plus a curve move, the bond is repriced on "
             "the delivery date, and the cheapest is the lowest price / CF. A bond's shift is level + curve × "
             "(its maturity − short tenor) / (long tenor − short tenor): level is the short leg's yield change, "
             "curve the change in the curve itself.",
             "Scenarios run to ±2 sd of each over the days left to delivery, from daily changes over the lookback, "
             "with their correlation. A cell takes the colour of the bond that is cheapest there; the red box is "
             "the unmoved scenario, its row a pure parallel shift and its column a pure curve move. P(CTD) in the "
             "basket table sums the probability of every scenario in which the bond is cheapest. Not modelled: "
             "the end-of-month option on its own, repo specialness, moves that are not level plus this one curve."),
    ], className="research-controls")
    return html.Div(style={"padding": "14px 24px"}, children=[
        folder_tabs("basis-tabs", "TY", style=SUB_FOLDER_TABS, children=[
            dcc.Tab(label=root.strip(), value=root, style=SUB_TAB_STYLE, selected_style=SUB_TAB_SELECTED)
            for root in BASIS_ROOTS]),
        # which of the root's contracts: the front (utils.basis's roll rule) or the next one
        dcc.RadioItems(id="basis-month", value="front", inline=True,
                       options=[{"label": " front", "value": "front"}, {"label": " back", "value": "back"}],
                       style={"paddingTop": 10}, labelStyle={"marginRight": 16, "fontSize": 12, "color": TEXT},
                       inputStyle={"marginRight": 4}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "300px minmax(0, 1fr)", "gap": 26,
                        "alignItems": "start", "paddingTop": 14}, children=[
            controls, loader(html.Div(id="basis-out"))]),
        dcc.Store(id="basis-shown"),
    ])


def basis_view(result: dict) -> html.Div:
    bonds, ctd, moves, matrix = result["bonds"], result["ctd"], result["moves"], result["matrix"]
    # a bond with no market price (not issued yet, or missing from the auction table) is modelled: marked *
    labels = {b["cusip"]: ("*" if b["wi"] else "") + bond_label(b["coupon"], b["maturity"])
              for b in bonds.iter_rows(named=True)}
    colour = {c: basis_pastel(i) for i, c in enumerate(bonds["cusip"])}
    # Treasuries quote the basis in 32nds and DV01 in dollars; other contracts in 100ths and their own currency
    unit, treasury = result["unit"], result["crncy"] == "USD"
    money = "$" if treasury else f"{result['crncy']} "
    headers = {k: v.replace("(32)", f"({unit})").replace("$", money.strip()).replace("CUSIP", "CUSIP" if treasury else "ISIN")
               for k, v in BASIS_BOND_HEADERS.items()}
    frame = bonds.select(pl.Series("bond", [labels[c] for c in bonds["cusip"]]), "cusip", "cf", "clean", "yld",
                         "gross_32", "carry_32", pl.col("delivers").fill_null(""), "net_32", "switch_32", "timing_32", "wild_32", "model_32", "rich_32",
                         "implied_repo", "irr_spread_bp",
                         "dv01_usd", "dv01_cf_usd", (pl.col("p_ctd") * 100).alias("p_ctd")).to_pandas()
    for column, fmt in BASIS_BOND_FORMATS.items():  # a WI has no price, so no gross, carry or IRR
        frame[column] = frame[column].map(lambda v, fmt=fmt: "" if v is None or v != v else fmt.format(v))

    def bond_style(column, _value, row):
        return {"backgroundColor": colour[row["cusip"]], "color": "#222",
                **({"textAlign": "left"} if column in ("bond", "cusip") else {}),
                **({"fontWeight": "bold"} if row["cusip"] == ctd["cusip"] else {})}

    # the matrix: rows are curve moves, columns parallel moves; a cell is the colour of its CTD
    cheapest = [[matrix["cusips"][i] for i in row] for row in matrix["ctd"]]
    level_cols = [f"{v:+.0f}" for v in matrix["level"]]
    grid, owner = [], {}
    for r, curve_move in enumerate(matrix["curve"]):
        row = {"curve": f"{curve_move:+.0f}"}
        for c, name in enumerate(level_cols):
            row[name] = labels[cheapest[r][c]]
            owner[(row["curve"], name)] = cheapest[r][c]
        grid.append(row)
    middle = (grid[len(grid) // 2]["curve"], level_cols[len(level_cols) // 2])  # the no-move scenario

    def matrix_style(column, _value, row):
        if column == "curve":
            return {"fontWeight": "bold"}
        style = {"backgroundColor": colour[owner[(row["curve"], column)]], "color": "#222", "textAlign": "center"}
        # a crosshair through today: along its row the curve is unmoved (a pure parallel shift),
        # down its column the level is unmoved (a pure curve move)
        if row["curve"] == middle[0]:
            style.update(borderTop=BASIS_AXIS, borderBottom=BASIS_AXIS)
        if column == middle[1]:
            style.update(borderLeft=BASIS_AXIS, borderRight=BASIS_AXIS)
        if (row["curve"], column) == middle:
            style.update(border=BASIS_TODAY, fontWeight="bold")
        return style

    notes = []
    if ctd["net_32"] < 0:
        notes.append(note(f"The CTD's net basis is negative ({ctd['net_32']:+.2f}/{unit}). " + (
            "Bond and futures closes are both 3pm, so either the future is rich to cash or the financing proxy "
            "is above true repo." if treasury else
            "Bond closes are not struck at the futures settlement here and financing is the overnight rate, so "
            "a small negative is within the noise."), "warn"))
    priced = bonds.filter(pl.col("wi") == "").height
    history = new_issue_history(result["root"], asof=result["asof"]) if treasury else None
    if priced < result["basket_size"]:
        notes.append(note(f"{priced} of {result['basket_size']} deliverables are priced on {result['asof']}; "
                          "the rest are left out or modelled (*).", "warn"))
    return html.Div([
        _stats_bar(stat_block("contract", result["contract"]), stat_block("as of", str(result["asof"])),
                   stat_block("future", f"{result['fut_px']:.4f}"),
                   stat_block("delivery", f"{result['delivery']} · {result['days']}bd"),
                   stat_block("financing", f"{result['financing']:.3f}%"),
                   stat_block("CTD", labels[ctd["cusip"]]),
                   stat_block("CTD net basis", f"{ctd['net_32']:+.2f}/{unit}", alert=ctd["net_32"] < 0),
                   stat_block("model option value", f"{ctd['model_32']:.2f}/{unit}"),
                   stat_block("net − model", f"{ctd['rich_32']:+.2f}/{unit}"),
                   stat_block("CTD IRR", f"{ctd['implied_repo']:.3f}%"),
                   stat_block("CTD DV01/CF", f"{money}{ctd['dv01_cf_usd']:,.2f}"),
                   stat_block("P(CTD)-weighted DV01/CF", f"{money}{result['blend_dv01']:,.2f}")),
        *notes,
        table(frame, title="deliverable basket · richest IRR first, bonds not issued yet last · gross, carry "
              f"and net basis in {unit}{'nds' if unit == 32 else 'ths'}", columns=list(BASIS_BOND_HEADERS),
              headers=headers, cell_style=bond_style, table_style=BASIS_TIGHT),
        *([note("* estimated: not issued yet, so no market price. Its yield is read off the basket and its "
                "forward price and net basis follow from it; until it is auctioned the coupon is estimated too.",
                "dim")] if priced < bonds.height else []),
        *([note(f"New issues as CTD, {result['root']} since {history['start'][:4]}: a bond issued after "
                f"its contract went front was the CTD at some point in {history['ever']} of {history['contracts']} "
                f"contracts, for five or more days in {history['week']}, and on the last day measured in "
                f"{history['at_end']} ({history['days_new']:,} of {history['days']:,} days).", "dim")]
          if history else []),
        html.Div(style={"height": 18}),
        table(pl.DataFrame(grid).to_pandas(), title=f"cheapest to deliver at delivery · columns: parallel shift in "
              f"bp · rows: {result['curve']} shift in bp · each cell: the CTD, in its colour from the table above · "
              "red box: today",
              columns=["curve", *level_cols], headers={"curve": f"{result['curve']} / level"},
              cell_style=matrix_style, table_style=BASIS_TIGHT),
        note(f"Over {result['days']} business days: level sd {moves['level']:.1f}bp, {result['curve']} sd "
             f"{moves['curve']:.1f}bp, correlation {moves['corr']:+.2f} ({moves['observations']} daily changes). "
             f"Scenarios shown at 0, ±0.5, ±1, ±1.5 and ±2 sd. The red box is today's CTD; along its row only the level "
             f"moves (a parallel shift), down its column only the {result['curve']} curve moves. The future at delivery, "
             f"averaged over all scenarios with no option value left: {result['expected_future']:.4f}.", "dim"),
    ])


XM_HEADERS = {
    "bond": "Bond", "future": "Future", "fut_duration": "Fut dur (y)", "fut_dv01": "Fut DV01",
    "fut_asof": "Fut as of", "asof": "As of", "yld": "Yield", "ois": "OIS", "local_asw": "Local ASW",
    "ccbs": "CCBS", "bpv_ratio": "BPV ratio", "usd_asw": "USD ASW", "pickup": "vs UST", "change_20d": "20d chg",
    "z": "z", "half_life": "Half-life (d)", "days": "Days",
}
XM_FORMATS = {"fut_duration": "{:.2f}", "fut_dv01": "{:,.2f}",
              "yld": "{:.1f}", "ois": "{:.1f}", "local_asw": "{:+.1f}", "ccbs": "{:+.1f}", "bpv_ratio": "{:.3f}",
              "usd_asw": "{:+.1f}", "pickup": "{:+.1f}", "change_20d": "{:+.1f}", "z": "{:+.2f}", "half_life": "{:.0f}"}


def cross_market_tab() -> html.Div:
    controls = html.Div([
        field("tenor (years)", dcc.Dropdown(id="xm-tenor", value=10, clearable=False,
                                            options=[{"label": f"{k}", "value": k} for k in XM_TENORS])),
        field("market against the Treasury", dcc.Dropdown(id="xm-market", value="CA", clearable=False, options=[
            {"label": f"{name} ({crncy})", "value": k} for k, (name, crncy, *_) in XM_MARKETS.items() if k != "US"])),
        field("range lookback (days)", dcc.Dropdown(id="xm-lookback", value=252, clearable=False,
                                                    options=[{"label": f"{k}", "value": k} for k in XM_LOOKBACKS])),
        html.Button("Update", id="xm-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("The yardstick",
             "Huggins & Schaller ch. 15-17. Any government bond can be asset swapped into its own overnight rate "
             "plus a spread, and that floating leg basis swapped into SOFR. What is left is one number, the "
             "bond's spread over USD SOFR, comparable across every market.",
             "USD ASW = (Local ASW − CCBS) × BPV ratio. Local ASW is the benchmark yield less the OIS swap rate "
             "of the same tenor in its own currency. CCBS is the cross-currency basis swap against SOFR, the "
             "spread on the foreign leg. The BPV ratio turns a basis point a year in the foreign currency into "
             "one in dollars. A Treasury's USD ASW is just its yield less SOFR swaps.",
             "vs UST is a market's USD ASW less the Treasury's: what a dollar investor picks up owning that "
             "bond swapped into dollars in place of the Treasury. Positive is cheap to the Treasury. z is that "
             "pick-up against its own mean and sd over the lookback."),
        info("What it leaves out",
             "Benchmark yields less the swap rate, not a par asset swap on each bond. No credit adjustment: the "
             "book subtracts an adjusted CDS, so here Italy's and France's credit sits in their spread and a "
             "level comparison with Bunds is not a richness comparison. No repo specialness or haircut terms.",
             "Closes are local to each market, so one day's change mixes time zones; levels and z-scores are "
             "not affected much. SOFR-based basis swaps start in 2021 (Canada mid-2022), which caps the "
             "history. Japan is missing until its basis swap is stored. The spreads are the benchmark bonds'; "
             "nothing here is a futures price."),
        info("Futures duration",
             "The future named is how a view would be traded. Fut DV01 is the Basis tab's P(CTD)-weighted "
             "DV01/CF: each deliverable's DV01 over its conversion factor, weighted by the model's probability "
             "that it is cheapest to deliver, per contract in the contract's own currency. Fut dur is that over "
             "the futures price, in years: the percent the future moves for 100bp on its deliverables' yields.",
             "It is the duration of the bonds the contract delivers, which can be well short of the tenor (TY's "
             "are near 7 years). Fut as of is the last day the whole basket was priced, which can be before the "
             "yields' date. Update reprices the baskets. Blank means no future at that tenor."),
    ], className="research-controls")
    return html.Div(style={"padding": "14px 24px"}, children=[
        html.Div(style={"display": "grid", "gridTemplateColumns": "300px minmax(0, 1fr)", "gap": 26,
                        "alignItems": "start"}, children=[
            controls,
            html.Div([level_window_nav(IDIO_WINDOW, prefix="xm-window"), loader(html.Div(id="xm-out"))]),
        ]),
        dcc.Store(id="xm-shown"),
        dcc.Store(id="xm-window", data=IDIO_WINDOW),
    ])


def cross_market_view(result: dict, market: str, window: str) -> html.Div:
    today, signal, tenor = result["today"], result["signal"], result["tenor"]
    bars = WINDOW_PRESETS.get(window)
    name = XM_MARKETS[market][0]
    one = signal.filter(pl.col("market") == market)
    now = one.row(-1, named=True)
    frame = today.to_pandas()
    for column, fmt in XM_FORMATS.items():  # the Treasury has no pick-up over itself
        frame[column] = frame[column].map(lambda v, fmt=fmt: "" if v is None or v != v else fmt.format(v))
    frame.loc[frame["market"] == "US", ["pickup", "change_20d", "z"]] = ""
    frame["fut_dv01"] = [f"{XM_MARKETS[m][1]} {v}" if v else "" for m, v in zip(frame["market"], frame["fut_dv01"])]
    frame["fut_asof"] = ["" if day is None else str(day) for day in today["fut_asof"]]
    unpriced = today.filter((pl.col("future") != "") & pl.col("fut_dv01").is_null())["future"].to_list()

    def row_style(column, _value, row):
        return {**({"textAlign": "left"} if column in ("bond", "future", "fut_asof", "asof") else {}),
                **({"fontWeight": "bold"} if row["market"] in (market, "US") else {})}

    wide = signal.pivot(index="ts", on="market", values="usd_asw").sort("ts").rename(
        {k: v[0] for k, v in XM_MARKETS.items()})
    names = [v[0] for k, v in XM_MARKETS.items() if v[0] in wide.columns]
    zero = [{"value": 0.0, "style": "solid", "color": DIM}]
    label = f"{name} over Treasury"
    return html.Div([
        _stats_bar(stat_block("as of", str(now["ts"])), stat_block("tenor", f"{tenor}y"),
                   stat_block(f"{name} USD ASW", f"{now['usd_asw']:+.1f} bp"),
                   stat_block("Treasury USD ASW", f"{now['ust_asw']:+.1f} bp"),
                   stat_block(label, f"{now['pickup']:+.1f} bp"),
                   stat_block("range mean", f"{now['mean']:+.1f} bp" if now["mean"] is not None else "—"),
                   stat_block("z", f"{now['z']:+.2f}" if now["z"] is not None else "—",
                              alert=now["z"] is not None and abs(now["z"]) > 2)),
        table(frame, title=f"{tenor}y benchmarks as a spread over USD SOFR · bp · richest first · USD ASW = "
              "(Local ASW − CCBS) × BPV ratio · vs UST = USD ASW less the Treasury's",
              columns=list(XM_HEADERS), headers=XM_HEADERS, cell_style=row_style, table_style=BASIS_TIGHT),
        *([note(f"No duration for {', '.join(r.strip() for r in unpriced)}: its basket could not be priced.", "bad")]
          if unpriced else []),
        _png_img(series_chart(one.select("ts", pl.col("pickup").alias(label), pl.col("mean").alias("range mean"),
                                         (pl.col("mean") + 2 * pl.col("sd")).alias("+2 sd"),
                                         (pl.col("mean") - 2 * pl.col("sd")).alias("-2 sd")),
                              [label, "range mean", "+2 sd", "-2 sd"],
                              f"{tenor}y {name} swapped into dollars, pick-up over the Treasury (bp) and its "
                              f"{result['lookback']}d range", hlines=zero, window_bars=bars,
                              line_colors={label: ORANGE, "range mean": "#333", "+2 sd": DIM, "-2 sd": DIM})),
        _png_img(series_chart(one.select("ts", pl.col("local_asw").alias("local ASW"),
                                         (-pl.col("ccbs")).alias("basis swap (−CCBS)"),
                                         (-pl.col("ust_asw")).alias("Treasury (−USD ASW)")),
                              ["local ASW", "basis swap (−CCBS)", "Treasury (−USD ASW)"],
                              f"what the pick-up is made of (bp, before the BPV ratio): {name} against its own "
                              "swaps, the basis swap, and the Treasury against SOFR", hlines=zero, window_bars=bars,
                              fig_height=3.4)),
        _png_img(series_chart(wide.select("ts", *names), names,
                              f"{tenor}y USD ASW by market (bp): higher is cheaper against SOFR", hlines=zero,
                              window_bars=bars)),
        note("Italy and France carry credit the book would strip out with an adjusted CDS; read their level "
             "against Bunds as credit plus richness, and their z-score as the move in both.", "dim"),
    ])


ST_MEASURES = {"recon": "vs reconstitution", "rich": "vs C-STRIP curve", "corpus": "corpus premium"}
ST_TITLES = {"recon": "whole bond against reconstitution (own P-STRIP)",
             "rich": "whole bond against the C-STRIP curve",
             "corpus": "corpus premium: P-STRIP yield below the C-STRIP curve"}
ST_CHOICES = {  # each section's buttons: {store id: ({key: label}, default)}
    "st-view": ({**ST_MEASURES, "yields": "STRIPS yields"}, "recon"),
    "st-tenor": ({t: t for t in ST_BUCKETS}, "10y"),
    "st-measure": (ST_MEASURES, "recon"),
    "st-horizon": ({str(h): f"{h}d" for h in ST_HORIZONS}, "10"),
}
ST_MIN_YEARS = 1.0  # curve charts leave out bonds this close to maturity: a few cents there is many bp
ST_HEADERS = {
    "bond": "Bond", "cusip": "CUSIP", "tenor": "Tenor", "years": "Years", "clean": "Clean", "dirty": "Dirty",
    "recon_value": "Recon value", "recon_32": "vs recon (32)", "recon_bp": "vs recon (bp)",
    "strip_value": "C-curve value", "rich_32": "vs C curve (32)", "rich_bp": "vs C curve (bp)",
    "corpus_32": "Corpus prem (32)", "corpus_bp": "Corpus prem (bp)", "chg": "20d chg (bp)", "z": "z",
}
ST_FORMATS = {"years": "{:.2f}", "clean": "{:.3f}", "dirty": "{:.3f}", "recon_value": "{:.3f}",
              "recon_32": "{:+.1f}", "recon_bp": "{:+.2f}", "strip_value": "{:.3f}", "rich_32": "{:+.1f}",
              "rich_bp": "{:+.2f}", "corpus_32": "{:+.1f}", "corpus_bp": "{:+.1f}", "chg": "{:+.2f}", "z": "{:+.2f}"}
ST_TENOR_HEADERS = {
    "tenor": "Tenor", "years": "Years left", "bonds": "Bonds", "p_strips": "With P-STRIP",
    "recon_median": "vs recon median", "recon_mean": "vs recon mean", "rich_median": "vs C curve median",
    "rich_mean": "vs C curve mean", "corpus_median": "Corpus median", "corpus_mean": "Corpus mean",
}
ST_SCORE_HEADERS = {
    "tenor": "Tenor", "years": "Years left", "days": "Days", "now": "Median now (bp)", "half_life": "Half-life (d)",
    "revert": "Reverts: corr", "revert_t": "t", "leads_yield": "Leads yield: corr", "leads_yield_t": "t",
    "bonds_revert": "Bonds revert: corr", "bond_pairs": "Bond-days",
}
ST_SCORE_FORMATS = {"now": "{:+.2f}", "half_life": "{:.1f}", "revert": "{:+.2f}", "revert_t": "{:+.1f}",
                    "leads_yield": "{:+.2f}", "leads_yield_t": "{:+.1f}", "bonds_revert": "{:+.2f}",
                    "bond_pairs": "{:,.0f}"}


def choice_nav(store_id: str, label: str, choices: dict, current: str) -> html.Div:
    """A row of buttons picking one of `choices` ({key: label}); the pick is kept in dcc.Store `store_id`."""
    return html.Div(style={"display": "flex", "gap": 8, "marginBottom": 8, "alignItems": "center", "flexWrap": "wrap"},
                    children=[
                        html.Span(label, style={"fontSize": 10, "color": DIM, "textTransform": "uppercase",
                                                "marginRight": 2, "minWidth": 96}),
                        *[html.Button(text, id=f"{store_id}-{key}", n_clicks=0, className="ref-btn",
                                      style=btn_style(primary=(key == current))) for key, text in choices.items()],
                        dcc.Store(id=store_id, data=current)])


def _formatted(frame: pl.DataFrame, formats: dict):
    """`frame` as pandas with each column in `formats` written out; missing values blank."""
    out = frame.to_pandas()
    for column, fmt in formats.items():
        if column in out.columns:
            out[column] = out[column].map(lambda v, fmt=fmt: "" if v is None or v != v else fmt.format(v))
    return out


def strips_tab() -> html.Div:
    controls = html.Div([
        html.Button("Update", id="st-run", n_clicks=0, className="ref-btn",
                    style={**btn_style(primary=True), "width": "100%", "marginTop": 4, "marginBottom": 14}),
        info("What the strips package is",
             "A coupon Treasury is a package of zeros. Each coupon is a coupon STRIP (C-STRIP): fungible, one CUSIP "
             "per payment date whichever bond paid it. The principal is the bond's own principal STRIP (P-STRIP, its "
             "corpus), which only that bond's principal makes.",
             "Reconstitution: coupons on C-STRIPS, principal on the bond's own P-STRIP. That is what rebuilding the "
             "bond at the Fed costs, so the bond against it is the strip / reconstitution arbitrage before costs. "
             "Only for bonds whose P-STRIP trades (some of the issue has been stripped).",
             "C-STRIP curve: every cash flow, principal included, on C-STRIPS. Every bond gets a value. The two "
             "differ by the corpus premium, the P-STRIP's yield below the C-STRIP curve's on the same date: "
             "vs C curve = vs recon + corpus premium."),
        info("Reading the numbers",
             "Rich is positive: the bond costs more than its strips (buy the strips, reconstitute, sell the bond). "
             "Cheap is negative (buy the bond, strip it, sell the pieces). 32 is 32nds per 100 face; bp is the "
             "parallel shift of the strip curve that reprices the package to the bond, comparable along the curve.",
             "Bond dirty price is the close plus accrued at T+1, the settlement STRIP prices are for. Mid against "
             "mid: bid/ask on long STRIPS is a few 32nds, and Fed fees and financing are left out, so small numbers "
             "are not an arbitrage. Bold rows are on-the-run. z is against the bond's own history so far."),
        info("Points of the curve",
             "A tenor is the bonds with this many years left: " + ", ".join(
                 f"{t} {lo:g}-{hi:g}" for t, (lo, hi) in ST_BUCKETS.items()) + ". Its median, mean and quartiles "
             "are taken each day, so bonds roll from one tenor into the next as they age.",
             "The 10y point holds the 10y notes and the old 30y bonds maturing 2035-39, whose P-STRIPS trade far "
             "richer than the notes': its mean and median can sit apart."),
        info("Is it a signal?",
             "Each tenor's median is tested from the next close: a value seen at today's close is acted on "
             "tomorrow. Reverts: correlation of the median with its own change over the next h days; negative "
             "means it comes back. Half-life is from an AR(1) on the daily median.",
             "Leads yield: correlation with the change in that tenor's generic yield (USGG) over the same days; "
             "positive means bonds rich to their strips came before a higher yield. Bonds revert: each bond's z "
             "against its own history so far against its own change, pooled over the tenor's bonds.",
             "Windows overlap, so t counts only non-overlapping windows (days / h). History starts May 2026: "
             "a few months of one regime, descriptive only."),
        info("Data and gaps",
             "C-STRIP prices start 2026-05-08, so the history does too. STRIPS whose price and yield imply a "
             "maturity well away from the stored one are set aside and listed under Bonds: sec.strips stores the "
             "wrong maturity for several C-STRIPS (the first-coupon TINT override in data_pull/pull_strips.py).",
             "Notes with nothing stripped have no P-STRIP price, so no reconstitution value. Settlement skips "
             "weekends, not holidays. Days when under 90% of the usual bonds price are dropped: on bond-market "
             "holidays Bloomberg keeps stale closes for some bonds beside a full set of STRIPS."),
    ], className="research-controls")
    nav = {store: choice_nav(store, label, *ST_CHOICES[store]) for store, label in
           (("st-view", "chart"), ("st-tenor", "tenor"), ("st-measure", "value"), ("st-horizon", "signal horizon"))}
    body = html.Div([
        html.Div(id="st-head"),
        heading("curve today"), nav["st-view"], loader(html.Div(id="st-curve-out")),
        html.Div(heading("by tenor"), style={"marginTop": 24}), nav["st-tenor"], nav["st-measure"], nav["st-horizon"],
        level_window_nav(IDIO_WINDOW, prefix="st-window"), loader(html.Div(id="st-tenor-out")),
        html.Div(heading("bonds"), style={"marginTop": 24}),
        html.Div(field("bond history", dcc.Dropdown(id="st-bond", clearable=False,
                                                    placeholder="fills when the tab loads")), style={"maxWidth": 360}),
        loader(html.Div(id="st-bond-out")),
        dcc.Store(id="st-loaded"),
    ])
    return _idio_layout("STRIPS valuation", "Each Treasury against the STRIPS that rebuild it, point by point along "
                        "the curve: rich means the whole bond costs more than its pieces.", controls, "st", body=body)


def strips_options(today: pl.DataFrame) -> list[dict]:
    return [{"label": f"{bond_label(r['coupon'], r['maturity'])} · {r['tenor']}{' OTR' if r['otr'] else ''}",
             "value": r["cusip"]} for r in today.sort("maturity").iter_rows(named=True)]


def strips_head(result: dict) -> html.Div:
    today = result["today"]
    return _stats_bar(stat_block("as of", str(result["asof"])), stat_block("bonds", f"{today.height}"),
                      stat_block("with a priced P-STRIP", f"{today['recon_bp'].is_not_null().sum()}"),
                      stat_block("STRIPS set aside", f"{result['set_aside'].height}"),
                      stat_block("history from", str(result["start"])))


def strips_curve_view(result: dict, view: str) -> html.Div:
    """Today along the curve: the chosen scatter, then every tenor's median and mean."""
    today, curve = result["today"], result["curve"]
    shown = today.filter(pl.col("years") >= ST_MIN_YEARS)
    otr_labels = lambda frame, col: [(r["years"], r[col], r["tenor"])  # noqa: E731
                                     for r in frame.filter(pl.col("otr")).iter_rows(named=True)]
    if view in ("recon", "rich"):
        bp = f"{view}_bp"
        priced = shown.drop_nulls(bp)
        otr, off = priced.filter(pl.col("otr")), priced.filter(~pl.col("otr"))
        png = scatter_chart({"off-the-run": (off["years"].to_list(), off[bp].to_list()),
                             "on-the-run": (otr["years"].to_list(), otr[bp].to_list())},
                            f"{ST_TITLES[view]}, by maturity · bp, rich +", "years to maturity", "bp",
                            labels=otr_labels(otr, bp))
    elif view == "corpus":
        corpus = shown.drop_nulls("corpus_bp")
        bond_corpus = pl.col("tenor").is_in(["20y", "30y"])  # P-STRIPS of bonds (20y, 30y) and of notes trade apart
        png = scatter_chart({f"{kind} P-STRIPS": (part["years"].to_list(), part["corpus_bp"].to_list())
                             for kind, part in (("note", corpus.filter(~bond_corpus)), ("bond", corpus.filter(bond_corpus)))},
                            f"{ST_TITLES['corpus']}, by maturity · bp", "years to maturity", "bp",
                            labels=otr_labels(corpus, "corpus_bp"))
    else:
        c_strips, p_strips = (curve.filter((pl.col("kind") == k) & (pl.col("years") > 0)).drop_nulls("yld") for k in "CP")
        png = scatter_chart({"C-STRIPS": (c_strips["years"].to_list(), c_strips["yld"].to_list()),
                             "P-STRIPS": (p_strips["years"].to_list(), p_strips["yld"].to_list())},
                            "STRIPS yields by maturity (Bloomberg, semiannual)", "years to maturity", "%",
                            colors={"C-STRIPS": C2, "P-STRIPS": ORANGE}, zero=False)
    tenors = _formatted(result["tenors"], {c: "{:+.2f}" for c in result["tenors"].columns if c.endswith(("_median", "_mean"))})
    return html.Div([
        _png_img(png),
        table(tenors, title="points of the curve today · median and mean in bp, rich + · corpus premium only where "
              "the P-STRIP trades", columns=list(ST_TENOR_HEADERS), headers=ST_TENOR_HEADERS,
              cell_style=lambda column, _v, _r: {"textAlign": "left"} if column in ("tenor", "years") else None,
              table_style=BASIS_TIGHT),
        note(f"The chart leaves out bonds under {ST_MIN_YEARS:g} year to maturity; the tables keep them.", "dim"),
    ])


def strips_tenor_view(result: dict, tenor: str, measure: str, horizon: int, window: str) -> html.Div:
    """One point of the curve: its history, whether it carries information, and its bonds today."""
    history, yields, valued = result["history"], result["yields"], result["valued"]
    lo, hi = ST_BUCKETS[tenor]
    name = ST_MEASURES[measure]
    zero = [{"value": 0.0, "style": "solid", "color": DIM}]
    series = st_tenor_series(history, yields, tenor, measure, horizon)
    if series.is_empty():
        return note(f"No bonds in the {tenor} point for this measure.", "warn")
    since = window_start(series["ts"], window)
    shown = series if since is None else series.filter(pl.col("ts") >= since)
    lines = {"median": ORANGE, "mean": C2, "25th pct": DIM, "75th pct": DIM}
    scores = st_scorecard(history, valued, yields, measure, horizon)
    pairs = series.drop_nulls(["median", "ahead", "yield_ahead"])
    bonds = result["today"].with_columns(st_bucket()).filter(pl.col("bucket") == tenor)
    labels = {c: bond_label(k, m) for c, k, m in bonds.select("cusip", "coupon", "maturity").iter_rows()}
    columns = ["bond", "cusip", "tenor", "years", f"{measure}_32", f"{measure}_bp", "chg", "z"]
    frame = bonds.select(pl.Series("bond", [labels[c] for c in bonds["cusip"]], dtype=pl.String), "cusip", "tenor",
                         "otr", "years", f"{measure}_32", f"{measure}_bp", pl.col(f"{measure}_chg20").alias("chg"),
                         pl.col(f"{measure}_z").alias("z"))
    return html.Div([
        _png_img(series_chart(shown.select("ts", "median", "mean", pl.col("p25").alias("25th pct"),
                                           pl.col("p75").alias("75th pct")), list(lines),
                              f"{tenor} point ({lo:g}-{hi:g} years left) · {ST_TITLES[measure]} · bp, rich +",
                              hlines=zero, line_colors=lines, fig_height=3.8)),
        table(_formatted(scores, ST_SCORE_FORMATS),
              title=f"is {name} a signal? every tenor, {horizon} days ahead from tomorrow's close · reverts < 0 and "
              "leads yield ≠ 0 would be information · bold = chosen tenor",
              columns=list(ST_SCORE_HEADERS), headers=ST_SCORE_HEADERS, table_style=BASIS_TIGHT,
              cell_style=lambda column, _v, row: {**({"textAlign": "left"} if column in ("tenor", "years") else {}),
                                                  **({"fontWeight": "bold"} if row["tenor"] == tenor else {})}),
        _png_img(scatter_chart({"days": (pairs["median"].to_list(), pairs["ahead"].to_list())},
                               f"{tenor}: median {name} today against its own change over the next {horizon} days",
                               f"median {name} today (bp)", f"its change over {horizon} days (bp)")),
        _png_img(scatter_chart({"days": (pairs["median"].to_list(), pairs["yield_ahead"].to_list())},
                               f"{tenor}: median {name} today against the {tenor} yield's change over the next "
                               f"{horizon} days", f"median {name} today (bp)", f"{tenor} yield change (bp)")),
        table(_formatted(frame, ST_FORMATS), title=f"{tenor} point's bonds today · {name} · bold = on-the-run",
              columns=columns, headers=ST_HEADERS, table_style=BASIS_TIGHT,
              cell_style=lambda column, _v, row: {**({"textAlign": "left"} if column in ("bond", "cusip", "tenor") else {}),
                                                  **({"fontWeight": "bold"} if row["otr"] else {})})
        if not frame.is_empty() else note(f"No bonds in the {tenor} point today.", "dim"),
    ])


def strips_bond_view(result: dict, bond: str, window: str) -> html.Div:
    """One bond against its strips through time, then every bond today and the STRIPS set aside."""
    today, valued, aside = result["today"], result["valued"], result["set_aside"]
    zero = [{"value": 0.0, "style": "solid", "color": DIM}]
    labels = {c: bond_label(k, m) for c, k, m in today.select("cusip", "coupon", "maturity").iter_rows()}
    one = valued.filter(pl.col("cusip") == bond)
    since = window_start(valued["ts"].unique().sort(), window)
    one = one if since is None else one.filter(pl.col("ts") >= since)
    lines = {"vs C-STRIP curve": C2, "vs reconstitution": ORANGE, "corpus premium": DIM}
    frame = today.select(pl.Series("bond", [labels[c] for c in today["cusip"]]), "cusip", "tenor", "otr", "years",
                         "clean", "dirty", "recon_value", "recon_32", "recon_bp", "strip_value", "rich_32", "rich_bp",
                         "corpus_bp", pl.col("recon_chg20").alias("chg"), pl.col("recon_z").alias("z"))
    columns = ["bond", "cusip", "tenor", "years", "clean", "dirty", "recon_value", "recon_32", "recon_bp",
               "strip_value", "rich_32", "rich_bp", "corpus_bp", "chg", "z"]
    return html.Div([
        _png_img(series_chart(one.select("ts", pl.col("rich_bp").alias("vs C-STRIP curve"),
                                         pl.col("recon_bp").alias("vs reconstitution"),
                                         pl.col("corpus_bp").alias("corpus premium")), list(lines),
                              f"{labels.get(bond, bond)} against its strips · bp, rich +", hlines=zero,
                              line_colors=lines, fig_height=3.6)),
        table(_formatted(frame, ST_FORMATS), title="every bond today · rich + · 20d chg and z for vs recon · "
              "bold = on-the-run", columns=columns, headers=ST_HEADERS, table_style=BASIS_TIGHT,
              cell_style=lambda column, _v, row: {**({"textAlign": "left"} if column in ("bond", "cusip", "tenor") else {}),
                                                  **({"fontWeight": "bold"} if row["otr"] else {})}),
        table(aside.select("cusip", "kind", "maturity", "parent", "px", "yld", "implied_years").to_pandas(),
              title=f"STRIPS set aside on {result['asof']}: stored maturity contradicted by price and yield",
              float_fmt=",.3f", headers={"kind": "C/P", "maturity": "stored maturity", "parent": "parent (sec.strips)",
                                         "implied_years": "years implied by price"})
        if not aside.is_empty() else note("No STRIPS set aside.", "dim"),
        note("Mid prices: STRIPS bid/ask, Fed fees and financing are not netted, so a few 32nds is inside the costs.",
             "dim"),
    ])


def idio_tab() -> html.Div:
    return remember_controls(html.Div(style={"padding": "14px 24px"}, children=[
        folder_tabs("idio-tabs", "sf", style=SUB_FOLDER_TABS, children=[
            dcc.Tab(label="SOFR / FF basis", value="sf", style=SUB_TAB_STYLE, selected_style=SUB_TAB_SELECTED,
                    children=html.Div(sofr_ff_tab(), style={"paddingTop": 14})),
            dcc.Tab(label="CTA trend", value="cta", style=SUB_TAB_STYLE, selected_style=SUB_TAB_SELECTED,
                    children=html.Div(cta_tab(), style={"paddingTop": 14})),
            dcc.Tab(label="Options gamma", value="gamma", style=SUB_TAB_STYLE, selected_style=SUB_TAB_SELECTED,
                    children=html.Div(gamma_tab(), style={"paddingTop": 14})),
            dcc.Tab(label="STRIPS", value="st", style=SUB_TAB_STYLE, selected_style=SUB_TAB_SELECTED,
                    children=html.Div(strips_tab(), style={"paddingTop": 14})),
        ]),
    ]), load_controls())


def fair_value_tab() -> html.Div:
    return remember_controls(html.Div(style={"padding": "14px 24px"}, children=[
        html.Div(id="fair-value-context", style={"display": "none"}),  # Setup's Fill tabs still writes here
        folder_tabs("fv-tabs", "pca", style=SUB_FOLDER_TABS, children=[
            dcc.Tab(label="PCA", value="pca", style=SUB_TAB_STYLE, selected_style=SUB_TAB_SELECTED,
                    children=html.Div(pca_tab(), style={"paddingTop": 14})),
            dcc.Tab(label="Term Premium", value="tp", style=SUB_TAB_STYLE, selected_style=SUB_TAB_SELECTED,
                    children=html.Div(term_premium_tab(), style={"paddingTop": 14})),
            dcc.Tab(label="Inflation", value="infl", style=SUB_TAB_STYLE, selected_style=SUB_TAB_SELECTED,
                    children=html.Div(inflation_tab(), style={"paddingTop": 14})),
            dcc.Tab(label="Positioning", value="pos", style=SUB_TAB_STYLE, selected_style=SUB_TAB_SELECTED,
                    children=html.Div(fv_placeholder(
                        "positioning",
                        "Who is long or short Treasury futures (dealers, asset managers, leveraged funds), and how "
                        "extreme that is against history.",
                        ["Net positions by trader type and tenor (TU, FV, TY, UXY, US, WN), in contracts and DV01, "
                         "as z-scores and percentiles; crowding against curve and level moves."],
                        ["md.cftc (CFTC Traders in Financial Futures, futures only) and md.cftc_combined "
                         "(futures and options) have every weekly report from Jun 2006 (data_pull/pull_cftc.py).",
                         "Contract code 020604 is the old long bond in 2010–12 but the Ultra bond in 2026."]),
                        style={"paddingTop": 14})),
        ]),
    ]), load_controls())


MECHANICS_EXITS = ["bt-exit-styles", "bt-time-stops", "bt-bands", "bt-revert-fracs",
                   "bt-half-lives", "bt-caps", "bt-signal-stops", "bt-stop", "bt-max-half-lives"]


def freeze_candidate(board: dict, idx: int, entry_zs=None, current: dict | None = None) -> tuple:
    """Freeze one board row for Trade mechanics.

    Returns the candidate, its label, the entry thresholds, every exit control
    in MECHANICS_EXITS order, cost and fill timing. The row's own exit,
    cost and execution are added to what is already selected, so the grid
    always contains the exact trade the discovery row described.
    """
    current = current or {}
    row = board["rows"][idx]
    candidate = {
        "target": board["target"], "feature": board["feature"],
        "fit_on": row["fit_on"], "beta_lb": int(row["beta_lb"]),
        "residual_lb": (
            None if row["residual_lb"] is None else int(row["residual_lb"])
        ),
        "norm_lb": int(row["norm_lb"]), "gate": row["gate"],
        "gate_bucket": row["gate_bucket"], "gate_window": row["gate_window"],
        "signal_kind": row.get("signal_kind", "normalized"),
        "entry_z": row["entry_z"], "panel_id": board["panel_id"],
        "split_date": board.get("split_date"), "discovery_run": board.get("run_path"),
        "archive_id": board.get("archive_id"),
        "target_definition": board.get("target_definition", {}),
        "weight_columns": board.get("weight_columns", {}),
        "regime_params": board.get("regime_params"),
    }
    gate_desc = gate_label({**candidate, "regime_episodes": row.get("regime_episodes")})
    label = (
        f"{target_label(candidate.get('target_definition') or {'target': candidate['target']})} vs "
        f"{FEATURE_LABELS.get(candidate['feature'], candidate['feature'])} · "
        f"{candidate['signal_kind']} ({'target units; bp for rates' if candidate['signal_kind'] == 'raw' else 'standard deviations'}) · {candidate['fit_on']} · beta_lb={candidate['beta_lb']} · "
        f"resid_lb={candidate['residual_lb'] or '—'} · "
        f"norm_lb={candidate['norm_lb']} · {gate_desc} · discovery exit {exit_label(row)}"
    )
    style = row.get("exit_style", "time")  # IC rows: the forward horizon as a time stop
    param = row["exit_param"] if "exit_style" in row else float(row["horizon"])
    values = {key: list(current.get(key) or []) for key in MECHANICS_EXITS}
    values["bt-exit-styles"] = list(dict.fromkeys([*values["bt-exit-styles"], style]))
    control = {"time": "bt-time-stops", "band": "bt-bands", "revert_frac": "bt-revert-fracs",
               "half_life_frac": "bt-half-lives"}[style]
    for key, value in ((control, param), ("bt-caps", row.get("half_life_cap") or 0.0),
                       ("bt-signal-stops", row.get("signal_stop") or 0.0), ("bt-stop", row.get("stop_loss_bps") or 0.0),
                       ("bt-max-half-lives", row.get("max_entry_half_life") or 0.0)):
        values[key] = sorted({*values[key], int(value) if key == "bt-time-stops" else float(value)})
    cost, lag = board.get("cost_bps"), board.get("execution_lag")
    return (candidate, note(f"Frozen: {label}", "good"),
            entry_zs if entry_zs and len(entry_zs) > 1 else [row["entry_z"]],
            *[values[key] for key in MECHANICS_EXITS],
            no_update if cost is None else cost, no_update if lag is None else lag)


JOB_SESSION = "jobs"  # progress for background jobs is shared by every page, so reloads see it


def _job_paths(settings: dict) -> None:
    """In a worker process, save where the app that launched it saves (tests point this elsewhere)."""
    if settings.get("runs_dir"):
        artifacts.RUNS = Path(settings["runs_dir"])


def leave_cores_for_the_app(spare: int = 2) -> None:
    """In a job's process: keep ``spare`` cores out of the backtest so the app and browser stay responsive."""
    import numba
    numba.set_num_threads(max(1, numba.config.NUMBA_NUM_THREADS - spare))


def discovery_job(stored: dict, feature: str, settings: dict) -> dict:
    """One discovery run, start to saved result. Runs as a background job.

    ``settings`` holds the validated discovery controls. Returns the saved
    run's path and a one-line summary; the page renders the result from disk.
    """
    def progress(done, total, message):
        work.update(JOB_SESSION, "dis", message, done, total)

    s = settings
    _job_paths(s)
    leave_cores_for_the_app()
    work.start(JOB_SESSION, "dis", "Preparing loaded panel and discovery grid")
    try:
        target = stored["target"]
        rows = stored["rows"]
        frame = pl.DataFrame({
            "ts": pl.Series([row["ts"] for row in rows], dtype=pl.Utf8),
            **{col: pl.Series([row[col] for row in rows], dtype=pl.Float64)
               for col in dict.fromkeys([target, feature, *stored['legs'], *stored.get('weight_columns', {}).values()])},
        }).with_columns(pl.col("ts").str.to_date())
        if s.get("regimes"):
            progress(0, 0, f"Adding macro regime states: {', '.join(REGIMES[r]['title'] for r in s['regimes'])}")
            frame = with_regimes(frame, s["regimes"], RegimeParams(**s["regime_params"]))
        scan = dict(
            target=target, legs=stored["legs"], weight_columns=stored.get("weight_columns") or None,
            fit_on=s["fit_on"], beta_lookbacks=s["beta_lbs"], residual_lookbacks=s["residual_lbs"],
            normalization_lookbacks=s["norm_lbs"], thresholds=s["thresholds"], raw_thresholds=s["raw_entries"],
            exit_params=s["exit_params"], stop_losses=s["stops"] or [None], half_life_caps=s["caps"] or [None],
            signal_stops=s["signal_stops"] or [None], max_half_lives=s.get("max_half_lives") or [None],
            gate_names=s["gates"], gate_windows=s["gate_windows"],
            signal_kind=s["signal_kind"], train_fraction=float(s["train_fraction"]),
            cost_bps=float(s["cost"] or 0.0), execution_lag=int(s["lag"]), cv_folds=int(s["cv"] or 0),
            regime_gates=s.get("regimes") or [], min_regime_episodes=int(s.get("min_regime_episodes", 3)),
        )
        started = time.perf_counter()
        # Only each cell's ranking numbers are kept while backtesting; every rank
        # rule's top rows are rebuilt in full at the end and saved as boards.
        found = discovery_compact(frame, feature=feature, progress=progress, selection_rule=s["rank_by"],
                                  selection_min_trades=s["min_trades"], checkpoints=jobs.JOBS / "checkpoints",
                                  regime_placebos=int(s.get("regime_placebos") or 0), **scan)
        frame, checks, cells = found["frame"], found["checks"], found["cells"]
        scan_s = time.perf_counter() - started
        placebo = []
        if s["placebos"]:
            progress(0, 0, f"Starting {int(s['placebos'])} placebo runs: each reruns all {cells:,} cells "
                           f"with the feature scrambled, about {scan_s:,.0f}s each "
                           f"(~{scan_s * int(s['placebos']) / 60:,.0f} min in total)")
            placebo = placebo_scan(frame, feature=feature, placebos=int(s["placebos"]), rank_by=s["rank_by"],
                                   min_trades=s["min_trades"], progress=progress,
                                   checkpoints=jobs.JOBS / "checkpoints", **scan)
        elapsed_s = time.perf_counter() - started
        info = {
            "backend": "Vectorised backtests (backtest/vector.py)",
            "elapsed_s": elapsed_s,
            "cells_per_second": cells / max(elapsed_s, 1e-9),
            "train_fraction": s["train_fraction"], "target": target,
            "cost_bps": float(s["cost"] or 0.0), "execution_lag": int(s["lag"]),
        }
        info.update(target_definition(stored))
        info.update(result_source='Fresh discovery', data_period=f"{frame['ts'].min()} to {frame['ts'].max()}")
        progress(0, 0, f"Saving {len(found['boards'])} ranked boards (top rows per rank rule and minimum trades)")
        saved = save_run("discovery", frame, None, dict(feature=feature,
            grid=grid_spec(s["fit_on"], s["beta_lbs"], s["residual_lbs"], s["norm_lbs"], s["thresholds"],
                           s["horizons"], s["gates"], s["gate_windows"], s["signal_kind"], s["train_fraction"],
                           s["raw_entries"], scoring="backtest", cost=s["cost"], lag=s["lag"], cv_folds=s["cv"],
                           exits=s["exits"], regimes=s.get("regimes"), min_regime_episodes=s.get("min_regime_episodes"),
                           regime_params=s.get("regime_params")),
            input_sha256=input_hash(stored, feature),
            signal_kind=s["signal_kind"], min_events=s["min_trades"], scoring="backtest", rank_by=s["rank_by"],
            cv_folds=int(s["cv"] or 0), selection_checks=checks, placebo=placebo,
            panel_id=stored["panel_id"], gate_min_history=126,
            regime_gates=s.get("regimes") or [], regime_params=s.get("regime_params"),
            min_regime_episodes=s.get("min_regime_episodes"), regime_placebo=found.get("regime_placebo") or [],
            skipped_regime_gates=found.get("skipped_regime_gates") or [],
            board_counts={"cells": cells, "eligible": {str(k): v for k, v in found["eligible"].items()}},
            **info), boards=found["boards"])
    except Exception as exc:
        work.update(JOB_SESSION, "dis", f"Failed: {exc}", 1, 1)
        raise
    summary = (f"{cells:,} backtested cells" + (f" + {len(placebo)} placebo runs" if placebo else "")
               + f" in {elapsed_s:.1f}s")
    work.update(JOB_SESSION, "dis", f"Completed · {summary} · saved {saved}", 1, 1)
    return {"run_path": saved, "summary": summary}


def render_discovery(run_id: str, min_events=None, fresh: bool = False, query: dict | None = None,
                     sort_by: str | None = None, scope: str = "all"):
    """A saved discovery run as (view, status note, board), for fresh jobs and reopened runs alike.

    The board is built from the run's own snapshot, so picking a row and
    testing exits works whether or not a panel is loaded on this page.
    ``sort_by`` shows another saved angle's board (default: the run's rank rule).
    """
    meta, frame, _ = load_run(run_id, include_results=False)
    info = dict(meta, data_period=f"{frame['ts'].min()} to {frame['ts'].max()}",
                can_backtest=bool(meta.get('legs')) and meta.get('weighting') in {'fixed', 'beta'}
                    and (meta.get('weighting') != 'beta' or bool(meta.get('weight_columns'))),
                elapsed_s=meta.get('elapsed_s', 0), cells_per_second=meta.get('cells_per_second', 0))
    if not fresh:
        info.update(backend='Saved results (no scan)', result_source=f'Archive {run_id}')
    if meta.get('scoring') == 'backtest':
        wanted = int(min_events or meta.get('min_events') or 30)
        rank_by = meta.get('rank_by', 'family')
        saved = board_rules(run_id)
        regime_rules = {r.removeprefix(REGIME_SCOPE) for r in saved if r.startswith(REGIME_SCOPE)}
        available = (regime_rules if scope == 'regimes' and regime_rules
                     else {r for r in saved if not r.startswith(REGIME_SCOPE)})
        scope = 'regimes' if scope == 'regimes' and regime_rules else 'all'
        shown = sort_by if sort_by in available else (rank_by if rank_by in available else next(iter(sorted(available)), rank_by))
        board, used, cells, eligible = load_board(run_id, (REGIME_SCOPE if scope == 'regimes' else '') + shown, wanted)
        real_score = None
        if (shown != rank_by or scope == 'regimes') and meta.get('placebo') and rank_by in saved:
            top = load_board(run_id, rank_by, wanted, 1)[0]
            real_score = float(top['rank_score'][0]) if len(top) else None
        view, records = backtest_discovery_view(
            board, meta['feature'], info, used, rank_by, meta.get('selection_checks'), meta.get('placebo'),
            cells=cells, eligible=eligible, sort_by=shown, available=available, real_score=real_score,
            scope=scope, regime_boards=bool(regime_rules))
        if used != wanted:
            view = html.Div([note(f"This run saved boards for set minimum-trade levels; showing ≥{used} trades "
                                  f"(closest to the {wanted} requested).", "warn"), view])
    else:
        _, _, results = load_run(run_id)
        view, records = dislocation_view(results, meta['feature'], info, int(min_events or 30), frame)
    fraction = float(meta.get('train_fraction', 1))
    split = str(frame['ts'][int(len(frame)*fraction)]) if fraction < 1 else None
    board = dict(target=meta['target'], feature=meta['feature'], rows=records,
        panel_id='archive:'+run_id, split_date=split, run_path=str(run_path(run_id)),
        archive_id=run_id, weight_columns=meta.get('weight_columns', {}),
        target_definition=target_definition(meta),
        cost_bps=meta.get('cost_bps'), execution_lag=meta.get('execution_lag'), fresh=fresh,
        regime_params=meta.get('regime_params'), sort_by=sort_by, scope=scope)
    if fresh:
        text = f"Completed · {meta.get('board_counts', {}).get('cells', 0):,} backtested cells in {info['elapsed_s']:.1f}s · saved as {run_id}"
    else:
        text = (f"Saved result target: {target_label(meta)}. Opened run {run_id}: {frame['ts'].min()} to {frame['ts'].max()} · "
                "Original settings/data; not a new scan. "
                + ("Exit tests use this saved snapshot and current engine code." if info['can_backtest']
                   else "View only: saved trade weights are incomplete; exit testing is disabled."))
    tone = 'good'
    if query and definition_match(meta, query.get('target_definition', {})) != 'match':
        warning = f"Historical comparison only: this is NOT a verified match for Current Setup ({target_label(query['target_definition'])})."
        view = html.Div([note(warning, 'warn'), view])
        text, tone = warning + ' ' + text, 'warn'
    return view, note(text, tone), board


def mechanics_job(stored: dict, candidate: dict, settings: dict) -> dict:
    """One trade-mechanics grid, start to saved result. Runs as a background job."""
    s = settings
    _job_paths(s)
    leave_cores_for_the_app()
    work.start(JOB_SESSION, "bt", "Building the frozen candidate signal and all exit combinations")
    try:
        trade = TradeDef(stored["target"], stored["legs"])
        rows = stored["rows"]
        needed = list(dict.fromkeys([trade.name, candidate["feature"], *trade.legs, *candidate.get("weight_columns", {}).values()]))
        columns = {"ts": pl.Series([row["ts"] for row in rows], dtype=pl.Utf8)}
        columns.update({col: pl.Series([row[col] for row in rows], dtype=pl.Float64) for col in needed})
        data = pl.DataFrame(columns).with_columns(pl.col("ts").str.to_date())
        gate = candidate.get("gate") or "(none)"
        if gate.startswith("regime:"):
            # The discovery run's own regime states when its snapshot has them; otherwise rebuilt with its settings.
            column = regime_column(gate.removeprefix("regime:"))
            if rows and column in rows[0]:
                data = data.with_columns(pl.Series(column, [row.get(column) for row in rows], dtype=pl.Utf8))
            else:
                data = with_regimes(data, [gate.removeprefix("regime:")],
                                    RegimeParams(**(candidate.get("regime_params") or {})))
        started = time.perf_counter()
        work.update(JOB_SESSION, "bt", "Running every cell through the vectorised engine; exact Engine detail for the best")
        grid, selected, yearly, _ = run_vector_grid(
            data, trade, candidate, entry_zs=s["entry_zs"], exit_params=s["exit_params"],
            round_trip_cost_bps=s["cost"] or 0.0, stop_losses=s["stops"] or [None], execution_lag=int(s["lag"]),
            half_life_caps=s["caps"] or [None], signal_stops=s["signal_stops"] or [None],
            max_half_lives=s.get("max_half_lives") or [None],
        )
        elapsed_s = time.perf_counter() - started
        work.update(JOB_SESSION, "bt", "Saving every configuration's results and yearly P&L, and the best one's trades")
        saved = save_run("exits", data, grid, dict(candidate=candidate,
            legs=stored["legs"], weighting=stored.get("weighting"),
            beta_lookback=stored.get('beta_lookback'), beta_dependent=stored.get('beta_dependent'),
            weight_columns=stored.get('weight_columns', {}), execution_lag=s["lag"],
            cost_bps=s["cost"], stop_losses=s["stops"], half_life_caps=s["caps"], signal_stops=s["signal_stops"],
            max_half_lives=s.get("max_half_lives"),
            engine="vector", rank_metric=selected["rank_metric"], best_config_id=selected["metrics"]["config_id"],
            elapsed_s=elapsed_s), selected["runs"])
        yearly.write_parquet(Path(saved) / "yearly.parquet")
    except Exception as exc:
        work.update(JOB_SESSION, "bt", f"Failed: {exc}", 1, 1)
        raise
    summary = f"{len(grid):,} cells in {elapsed_s:.2f}s"
    work.update(JOB_SESSION, "bt", f"Completed · {summary} · saved {saved}", len(grid), len(grid))
    return {"run_path": saved, "summary": summary}


def render_mechanics(saved: str | Path, sort_by: str | None = None):
    """A saved trade-mechanics grid as (view, status note, grid store), ranked by ``sort_by`` if given."""
    path = Path(saved)
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    grid = pl.read_parquet(path / "results.parquet")
    candidate = meta.get("candidate", {})
    rank_metric = meta.get("rank_metric") or ("earlier_sharpe" if candidate.get("split_date") else "sharpe")
    best_id = meta.get("best_config_id") or grid.sort(rank_metric, descending=True)["config_id"][0]
    best = grid.filter(pl.col("config_id") == str(best_id)).row(0, named=True)
    text = (f"Completed · {len(grid):,} cells"
            + (f" in {meta['elapsed_s']:.2f}s" if meta.get("elapsed_s") is not None else "")
            + f" · {candidate.get('target', '')} vs {candidate.get('feature', '')} · saved as {path.name}")
    return (backtest_grid_view(grid, {"metrics": best, "rank_metric": rank_metric}, sort_by), note(text, "good"),
            # The browser gets where the grid is, not its rows: inspect reads one row from disk.
            {"run_path": str(path), "discovery_run": candidate.get("discovery_run"), "cells": len(grid),
             "target_definition": candidate.get("target_definition"), "feature": candidate.get("feature")})


_RENDERS: dict = {}
_RENDERS_LOCK = threading.Lock()


def render_once(key, render):
    """Render a finished job's result once; concurrent requests for it wait and share it.

    Several open tabs (or a reload mid-render) used to each start their own
    render of the same result at the same time.
    """
    with _RENDERS_LOCK:
        entry = _RENDERS.get(key)
        owner = entry is None
        if owner:
            entry = _RENDERS[key] = {"done": threading.Event(), "result": None, "error": None}
    if not owner:
        entry["done"].wait()
        if entry["error"] is not None:
            raise entry["error"]
        return entry["result"]
    try:
        entry["result"] = render()
    except Exception as exc:
        entry["error"] = exc
        with _RENDERS_LOCK:
            _RENDERS.pop(key, None)
        raise
    finally:
        entry["done"].set()
    with _RENDERS_LOCK:
        for old in [k for k, v in _RENDERS.items() if v["done"].is_set()][:-8]:
            _RENDERS.pop(old)
    return entry["result"]


def show_job(kind: str, job_id: str, min_events=None) -> tuple:
    """(view, status note, store) for one finished job: its result, or why it has none."""
    record = jobs.get(job_id)
    if not record or record["status"] != "done":
        return (job_failure(record or {"error": "Job record not found."}),
                note(f"Job {(record or {}).get('status', 'missing')}: {(record or {}).get('error')}", "bad"), no_update)
    try:
        if kind == "dis":
            run = Path(record["result"]["run_path"]).name
            return render_once(("dis", job_id, min_events), lambda: render_discovery(run, min_events, fresh=True))
        return render_once(("bt", job_id), lambda: render_mechanics(record["result"]["run_path"]))
    except Exception as exc:
        return job_failure(dict(error=f"Cannot show result: {exc}", traceback=traceback.format_exc())), no_update, no_update


def job_failure(record: dict) -> html.Div:
    return html.Div([
        note(f"{record.get('error') or 'Job did not finish.'}", "bad"),
        html.Pre(record.get("traceback") or "", style={"fontSize": 10, "color": DIM, "whiteSpace": "pre-wrap"}),
    ])


def register_callbacks(app) -> None:
    sweep_controls = ["dis-signal", "dis-fit-on", "dis-beta-lbs", "dis-residual-lbs",
        "dis-norm-lbs", "dis-thresholds", "dis-horizons", "dis-gates", "dis-gate-windows", "dis-regimes", "dis-raw-thresholds",
        "dis-exit-styles", "dis-bands", "dis-revert-fracs", "dis-half-lives", "dis-caps", "dis-signal-stops", "dis-stops",
        "dis-max-half-lives", "bt-entry-zs", *MECHANICS_EXITS]

    @app.callback(*[Output(control, "value", allow_duplicate=True) for control in sweep_controls],
        Input("dis-select-all", "n_clicks"),
        *[State(control, "options") for control in sweep_controls], prevent_initial_call=True)
    def _select_all_sweeps(_clicks, *options):
        return [[option['value'] for option in choices if not option.get('disabled', False)]
                for choices in options]

    mechanics_controls = ["bt-entry-zs", *MECHANICS_EXITS]

    @app.callback(*[Output(control, "value", allow_duplicate=True) for control in mechanics_controls],
        Input("bt-select-all", "n_clicks"),
        *[State(control, "options") for control in mechanics_controls], prevent_initial_call=True)
    def _select_all_mechanics(_clicks, *options):
        # Entries, exits and stops only: cost and execution stay as chosen.
        return [[option['value'] for option in choices] for choices in options]

    grid_inputs = ["dis-signal", "dis-fit-on", "dis-beta-lbs", "dis-residual-lbs", "dis-norm-lbs", "dis-thresholds",
                   "dis-raw-thresholds", "dis-gates", "dis-gate-windows", "dis-exit-styles", "dis-horizons", "dis-bands",
                   "dis-revert-fracs", "dis-half-lives", "dis-caps", "dis-signal-stops", "dis-stops", "dis-cv", "dis-placebo", "dis-regimes",
                   "dis-max-half-lives"]

    @app.callback(Output("controls-saved", "data"), *[Input(control, "value") for control in REMEMBERED],
                  prevent_initial_call=True)
    def _remember_controls(*values):
        # Any change, by hand, Select all or a picked row, becomes the next page's starting point.
        try:
            save_controls(dict(zip(REMEMBERED, values)))
        except OSError:
            return no_update
        return True

    @app.callback(Output("dis-grid-size", "children"), *[Input(control, "value") for control in grid_inputs])
    def _grid_size(signals, bases, beta, residual, norm, entries, raw_entries, gates, windows, styles, times,
                   bands, reverts, half_lives, caps, signal_stops, stops, cv, placebos, regime_gates=None,
                   max_half_lives=None):
        signals = [signals] if isinstance(signals, str) else signals or []
        per_kind = len(beta or [])*len(norm or [])*(
            (len(residual or []) if 'changes' in (bases or []) else 0)
            + (1 if 'levels' in (bases or []) else 0))
        gate_cells = (1 + len(gates or [])*len(windows or [])*len(REGIME_GATE_BUCKETS)
                      + sum(len(STATES[r]) for r in (regime_gates or []) if r in STATES))  # at most; thin states are dropped
        params = {"time": times, "band": bands, "revert_frac": reverts, "half_life_frac": half_lives}
        exits = {s: v for s, v in params.items() if s in (styles or []) and v}
        per_model = sum(len(exit_cells((raw_entries if s == 'raw' else entries) or [], exits, stops or [None],
                                       caps or [None], signal_stops or [None], max_half_lives or [None]))
                        for s in signals)
        cells = per_kind*per_model*gate_cells
        # ~200k backtests/s on this machine; memory is what discovery keeps per cell plus ranking
        seconds = cells / 200_000
        gigabytes = discovery_memory_gb(cells, cv or 0)
        machine = psutil.virtual_memory().total / 1e9

        def span(sec):
            return f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.0f} min" if sec >= 60 else f"{sec:.0f} s"
        text = (f"{per_kind*len(signals):,} models · {cells:,} backtested discovery cells · "
                f"about {span(seconds)} and {gigabytes:.0f} GB of this machine's {machine:.0f} GB")
        if placebos:
            text += f" · {placebos} placebos rerun the whole grid: about {span(seconds * (1 + placebos))} in total"
        # Past ~70% of RAM the machine starts paging and everything, the app included, stops responding.
        if gigabytes > 0.7 * machine:
            fits = int(0.7 * machine / max(gigabytes / max(cells, 1), 1e-12))
            return note(text + f" · Too large for this machine: it will run out of memory. Narrow the selections to "
                               f"about {fits:,} cells or fewer" + (", or turn cross-validation off." if cv else "."), 'bad')
        return note(text + ".", 'warn' if gigabytes > 0.4 * machine else 'dim')

    @app.callback(
        Output("dis-gates", "value"),
        Input("dis-gates-all", "n_clicks"),
        Input("dis-gates-none", "n_clicks"),
        prevent_initial_call=True,
    )
    def _set_dislocation_gates(_all, _none):
        return list(DISLOCATION_GATES) if ctx.triggered_id == "dis-gates-all" else []

    @app.callback(Output("dis-raw-thresholds-field", "style"), Input("dis-signal", "value"))
    def _raw_threshold_visibility(signals):
        return {"marginBottom": 12} if 'raw' in (signals or []) else {"display": "none"}

    @app.callback(Output("custom-field", "style"), Output("beta-lb-field", "style"),
                  Output("beta-advanced", "style"), Output("custom-builder", "style"),
                  Input("target", "value"), Input("weighting", "value"))
    def _weight_controls(target, weighting):
        show, hide = {"marginBottom": 12}, {"display": "none"}
        return (show if target == "custom" else hide, show if weighting == "beta" else hide,
                show if weighting == "beta" else hide, {} if target == "custom" else hide)

    @app.callback(*[Output(f"custom-leg-{i}-box", "style") for i in (1, 2, 3)],
                  *[Output(f"custom-leg-{i}-label", "children") for i in (1, 2, 3)],
                  Input("custom-kind", "value"))
    def _custom_roles(kind):
        # A spread uses two legs, a fly three; a free basket is typed, so no pickers.
        roles = CUSTOM_LEG_ROLES.get(kind, [])
        return (*[{"marginBottom": 12} if i < len(roles) else {"display": "none"} for i in range(3)],
                *[roles[i] if i < len(roles) else "" for i in range(3)])

    @app.callback(Output("custom", "value"), Output("custom-error", "children"),
                  Input("custom-kind", "value"), *[Input(f"custom-leg-{i}", "value") for i in (1, 2, 3)],
                  prevent_initial_call=True)
    def _custom_definition(kind, *legs):
        # The builder writes the definition; a free basket is typed by hand instead.
        if kind not in CUSTOM_LEG_ROLES:
            return no_update, ""
        try:
            return structure_definition(kind, list(legs[:len(CUSTOM_LEG_ROLES[kind])])), ""
        except ValueError as exc:
            return no_update, note(str(exc), "warn")

    @app.callback(Output("custom", "value", allow_duplicate=True), Input("target", "value"),
                  State("custom", "value"), State("custom-kind", "value"),
                  *[State(f"custom-leg-{i}", "value") for i in (1, 2, 3)], prevent_initial_call=True)
    def _custom_on_select(target, current, kind, *legs):
        # Choosing custom fills an empty definition from the builder; one already typed is kept.
        if target != "custom" or (current or "").strip() or kind not in CUSTOM_LEG_ROLES:
            return no_update
        try:
            return structure_definition(kind, list(legs[:len(CUSTOM_LEG_ROLES[kind])]))
        except ValueError:
            return no_update

    @app.callback(Output("weighting", "options"), Output("weighting", "value", allow_duplicate=True),
                  Input("target", "value"), State("weighting", "value"), prevent_initial_call="initial_duplicate")
    def _beta_only_for_packages(target, weighting):
        # Beta weighting needs a second leg. Swap spreads and breakevens get
        # theirs (swap vs Treasury, nominal vs TIPS); an outright has none, so
        # the option is disabled.
        package = PACKAGE_LEGS.get(target)
        single = target in CATALOG and len(CATALOG[target].legs) < 2 and not package
        label = (f" beta-weighted ({package[0]} vs β × {package[1]})"
                 if package else " beta-weighted" + (" (needs 2+ legs)" if single else ""))
        options = [{"label": " fixed", "value": "fixed"},
                   {"label": label, "value": "beta", "disabled": single}]
        return options, "fixed" if single and weighting == "beta" else no_update

    for prefix in ("dis", "bt"):
        time_id = "dis-horizons" if prefix == "dis" else "bt-time-stops"

        @app.callback(*[Output(f"{name}-field", "style") for name in
                        (time_id, f"{prefix}-bands", f"{prefix}-revert-fracs", f"{prefix}-half-lives", f"{prefix}-caps")],
                      Input(f"{prefix}-exit-styles", "value"))
        def _exit_controls(styles):
            show, hide = {"marginBottom": 12}, {"display": "none"}
            styles = styles or []
            return [*[show if style in styles else hide for style in ("time", "band", "revert_frac", "half_life_frac")],
                    show if {"band", "revert_frac"} & set(styles) else hide]

    @app.callback(Output("reg-window", "data"), *[Output(f"reg-window-{key}", "style") for key in WINDOW_PRESETS],
                  *[Input(f"reg-window-{key}", "n_clicks") for key in WINDOW_PRESETS], prevent_initial_call=True)
    def _regime_window(*clicks):
        if not any(clicks):
            return (no_update,) * (1 + len(WINDOW_PRESETS))
        selected = ctx.triggered_id.removeprefix("reg-window-")
        return (selected, *[btn_style(primary=(key == selected)) for key in WINDOW_PRESETS])

    @app.callback(Output("reg-out", "children"), Output("reg-shown", "data"),
                  Input("reg-run", "n_clicks"), Input("bench-tabs", "value"), Input("reg-window", "data"),
                  State("reg-start", "value"), State("reg-confirm", "value"), State("reg-pricing", "value"),
                  State("reg-vol-window", "value"), State("reg-vol-rank", "value"), State("reg-vol-bands", "value"),
                  State("reg-oil-window", "value"), State("reg-oil-bands", "value"), State("reg-shown", "data"),
                  State("reg-infl-bands", "value"))
    def _regimes(clicks, tab, window, start, confirm, pricing, vol_window, vol_rank, vol_bands, oil_window, oil_bands,
                 shown, infl_bands=None):
        # Runs on the button, when the Regimes tab is first opened, and when the chart window changes.
        window = window if window in WINDOW_PRESETS else REGIME_WINDOW
        if not clicks and (tab != "reg" or shown == window):
            return no_update, no_update
        params = regime_params(confirm, pricing, vol_window, vol_rank, vol_bands, oil_window, oil_bands, infl_bands)
        try:
            return regimes_view(regimes(start or "2000-01-01", params), params, window), window
        except Exception as exc:
            return note(f"Regimes failed: {type(exc).__name__}: {exc}", "bad"), no_update

    @app.callback(Output("infl-window", "data"), *[Output(f"infl-window-{key}", "style") for key in WINDOW_PRESETS],
                  *[Input(f"infl-window-{key}", "n_clicks") for key in WINDOW_PRESETS], prevent_initial_call=True)
    def _infl_window(*clicks):
        if not any(clicks):
            return (no_update,) * (1 + len(WINDOW_PRESETS))
        selected = ctx.triggered_id.removeprefix("infl-window-")
        return (selected, *[btn_style(primary=(key == selected)) for key in WINDOW_PRESETS])

    @app.callback(Output("infl-out", "children"), Output("infl-shown", "data"),
                  Input("infl-run", "n_clicks"), Input("bench-tabs", "value"), Input("fv-tabs", "value"),
                  Input("infl-window", "data"), State("infl-horizon", "value"), State("infl-start", "value"),
                  State("infl-shown", "data"))
    def _inflation(clicks, tab, fv_tab, window, horizon, start, shown):
        # Runs on Update, when the Inflation tab is first opened, and when the chart window changes.
        window = window if window in WINDOW_PRESETS else INFL_WINDOW
        if not clicks and (tab != "fv" or fv_tab != "infl" or shown == window):
            return no_update, no_update
        try:
            horizon = horizon if horizon in HORIZONS else "3m"
            return inflation_view(carry(load_inflation(start or "2004-01-01"), horizon), horizon, window), window
        except Exception as exc:
            return note(f"Inflation carry failed: {type(exc).__name__}: {exc}", "bad"), no_update

    for prefix in ("sf", "cta", "gm", "xm", "st"):
        @app.callback(Output(f"{prefix}-window", "data"),
                      *[Output(f"{prefix}-window-{key}", "style") for key in WINDOW_PRESETS],
                      *[Input(f"{prefix}-window-{key}", "n_clicks") for key in WINDOW_PRESETS],
                      prevent_initial_call=True)
        def _idio_window(*clicks, prefix=prefix):
            if not any(clicks):
                return (no_update,) * (1 + len(WINDOW_PRESETS))
            selected = ctx.triggered_id.removeprefix(f"{prefix}-window-")
            return (selected, *[btn_style(primary=(key == selected)) for key in WINDOW_PRESETS])

    @app.callback(Output("basis-out", "children"), Output("basis-shown", "data"),
                  Input("basis-run", "n_clicks"), Input("bench-tabs", "value"), Input("basis-tabs", "value"),
                  Input("basis-month", "value"),
                  State("basis-curve", "value"), State("basis-lookback", "value"), State("basis-shown", "data"))
    def _basis(_clicks, tab, root, month, curve, lookback, shown):
        # Runs on Update, when the Basis tab is first opened, and when the contract sub-tab or month changes.
        key = f"{root}|{month}|{curve}|{lookback}"
        if tab != "basis" or (ctx.triggered_id != "basis-run" and shown == key):
            return no_update, no_update
        try:
            result = basis_study(root, curve=None if curve in (None, "auto") else curve, lookback=int(lookback or 252),
                                 deferred=month == "back")
            return basis_view(result), key
        except Exception as exc:
            return note(f"{root} basket failed: {type(exc).__name__}: {exc}", "bad"), no_update

    @app.callback(Output("xm-out", "children"), Output("xm-shown", "data"),
                  Input("xm-run", "n_clicks"), Input("bench-tabs", "value"), Input("xm-window", "data"),
                  State("xm-tenor", "value"), State("xm-market", "value"), State("xm-lookback", "value"),
                  State("xm-shown", "data"))
    def _cross_market(_clicks, tab, window, tenor, market, lookback, shown):
        # Runs on Update, when the Cross-Market tab is first opened, and when the chart window changes.
        window = window if window in WINDOW_PRESETS else IDIO_WINDOW
        key = f"{tenor}|{market}|{lookback}|{window}"
        if tab != "xm" or (ctx.triggered_id != "xm-run" and shown == key):
            return no_update, no_update
        if ctx.triggered_id == "xm-run":  # a window change redraws on the durations already worked out
            xm_future_risk.cache_clear()
        try:
            return cross_market_view(cross_market_study(int(tenor), int(lookback)), market, window), key
        except Exception as exc:
            return note(f"Cross-market study failed: {type(exc).__name__}: {exc}", "bad"), no_update

    @app.callback(Output("sf-out", "children"), Output("sf-shown", "data"),
                  Input("sf-run", "n_clicks"), Input("bench-tabs", "value"), Input("idio-tabs", "value"),
                  Input("sf-window", "data"), State("sf-ahead", "value"), State("sf-lookback", "value"),
                  State("sf-adjust", "value"), State("sf-entry", "value"), State("sf-exit", "value"),
                  State("sf-hold", "value"), State("sf-cost", "value"), State("sf-shown", "data"))
    def _sofr_ff(clicks, tab, idio_tab, window, ahead, lookback, adjust, entry, exit_z, hold, cost, shown):
        # Runs on Update, when the SOFR / FF tab is first opened, and when the chart window changes.
        window = window if window in WINDOW_PRESETS else IDIO_WINDOW
        if not clicks and (tab != "idio" or idio_tab != "sf" or shown == window):
            return no_update, no_update
        try:
            result = sofr_ff_study(ahead=int(ahead or 2), lookback=int(lookback or 126), adjust=adjust != "raw",
                                   entry=float(entry or 2.0), exit=float(exit_z or 0.0), max_hold=int(hold or 40),
                                   cost=float(cost or 0.0))
            return sofr_ff_view(result, window), window
        except Exception as exc:
            return note(f"SOFR / FF basis failed: {type(exc).__name__}: {exc}", "bad"), no_update

    @app.callback(Output("cta-out", "children"), Output("cta-shown", "data"),
                  Input("cta-run", "n_clicks"), Input("bench-tabs", "value"), Input("idio-tabs", "value"),
                  Input("cta-window", "data"), State("cta-tenor", "value"), State("cta-start", "value"),
                  State("cta-shown", "data"))
    def _cta(clicks, tab, idio_tab, window, tenor, start, shown):
        # Runs on Update, when the CTA tab is first opened, and when the chart window changes.
        window = window if window in WINDOW_PRESETS else IDIO_WINDOW
        if not clicks and (tab != "idio" or idio_tab != "cta" or shown == window):
            return no_update, no_update
        try:
            tenor = tenor if tenor in CTA_TENORS else "10y"
            return cta_view(cta_study(tenor, start or "2000-01-01"), window), window
        except Exception as exc:
            return note(f"CTA positioning failed: {type(exc).__name__}: {exc}", "bad"), no_update

    @app.callback(Output("gm-out", "children"), Output("gm-shown", "data"),
                  Input("gm-run", "n_clicks"), Input("bench-tabs", "value"), Input("idio-tabs", "value"),
                  Input("gm-window", "data"), State("gm-start", "value"),
                  State("gm-cftc-lookback", "value"), State("gm-shown", "data"))
    def _gamma(clicks, tab, idio_tab, window, start, lookback, shown):
        # Runs on Update, when the Options gamma tab is first opened, and when the chart window changes.
        window = window if window in WINDOW_PRESETS else IDIO_WINDOW
        if not clicks and (tab != "idio" or idio_tab != "gamma" or shown == window):
            return no_update, no_update
        try:
            result = gamma_study(start or "2024-06-01", int(lookback or 52))
            return gamma_view(result, window), window
        except Exception as exc:
            return note(f"Options gamma failed: {type(exc).__name__}: {exc}", "bad"), no_update

    for store, (choices, _default) in ST_CHOICES.items():
        @app.callback(Output(store, "data"), *[Output(f"{store}-{key}", "style") for key in choices],
                      *[Input(f"{store}-{key}", "n_clicks") for key in choices], prevent_initial_call=True)
        def _st_choice(*clicks, store=store, choices=choices):
            if not any(clicks):
                return (no_update,) * (1 + len(choices))
            picked = ctx.triggered_id.removeprefix(f"{store}-")
            return (picked, *[btn_style(primary=(key == picked)) for key in choices])

    @app.callback(Output("st-head", "children"), Output("st-loaded", "data"), Output("st-bond", "options"),
                  Output("st-bond", "value"),
                  Input("st-run", "n_clicks"), Input("bench-tabs", "value"), Input("idio-tabs", "value"),
                  State("st-loaded", "data"), State("st-bond", "value"))
    def _strips(_clicks, tab, idio_tab, loaded, bond):
        # Loads when the STRIPS tab is first opened and on Update; each section then redraws from the cached study.
        if tab != "idio" or idio_tab != "st" or (ctx.triggered_id != "st-run" and loaded):
            return no_update, no_update, no_update, no_update
        if ctx.triggered_id == "st-run":  # reload from the database
            strips_study.cache_clear()
        try:
            result = strips_study()
            today = result["today"]
            bond = bond if bond in set(today["cusip"]) else st_default_bond(today)
            return strips_head(result), uuid4().hex, strips_options(today), bond
        except Exception as exc:
            return note(f"STRIPS valuation failed: {type(exc).__name__}: {exc}", "bad"), no_update, no_update, no_update

    @app.callback(Output("st-curve-out", "children"), Input("st-loaded", "data"), Input("st-view", "data"))
    def _strips_curve(loaded, view):
        if not loaded:
            return no_update
        try:
            return strips_curve_view(strips_study(), view)
        except Exception as exc:
            return note(f"STRIPS curve failed: {type(exc).__name__}: {exc}", "bad")

    @app.callback(Output("st-tenor-out", "children"), Input("st-loaded", "data"), Input("st-tenor", "data"),
                  Input("st-measure", "data"), Input("st-horizon", "data"), Input("st-window", "data"))
    def _strips_tenor(loaded, tenor, measure, horizon, window):
        if not loaded:
            return no_update
        try:
            return strips_tenor_view(strips_study(), tenor, measure, int(horizon),
                                     window if window in WINDOW_PRESETS else IDIO_WINDOW)
        except Exception as exc:
            return note(f"STRIPS tenor view failed: {type(exc).__name__}: {exc}", "bad")

    @app.callback(Output("st-bond-out", "children"), Input("st-loaded", "data"), Input("st-bond", "value"),
                  Input("st-window", "data"))
    def _strips_bond(loaded, bond, window):
        if not loaded or not bond:
            return no_update
        try:
            return strips_bond_view(strips_study(), bond, window if window in WINDOW_PRESETS else IDIO_WINDOW)
        except Exception as exc:
            return note(f"STRIPS bond view failed: {type(exc).__name__}: {exc}", "bad")

    @app.callback(Output("tp-window", "data"), *[Output(f"tp-window-{key}", "style") for key in WINDOW_PRESETS],
                  *[Input(f"tp-window-{key}", "n_clicks") for key in WINDOW_PRESETS], prevent_initial_call=True)
    def _tp_window(*clicks):
        if not any(clicks):
            return (no_update,) * (1 + len(WINDOW_PRESETS))
        selected = ctx.triggered_id.removeprefix("tp-window-")
        return (selected, *[btn_style(primary=(key == selected)) for key in WINDOW_PRESETS])

    @app.callback(Output("tp-out", "children"), Output("tp-shown", "data"),
                  Input("tp-run", "n_clicks"), Input("bench-tabs", "value"), Input("fv-tabs", "value"),
                  Input("tp-window", "data"), State("tp-start", "value"), State("tp-lookback", "value"),
                  State("tp-shown", "data"))
    def _term_premium(clicks, tab, fv_tab, window, start, lookback, shown):
        # Runs on Update, when the Term Premium tab is first opened, and when the chart window changes.
        window = window if window in WINDOW_PRESETS else TP_WINDOW
        if not clicks and (tab != "fv" or fv_tab != "tp" or shown == window):
            return no_update, no_update
        try:
            result = term_premium(start or "2000-01-01", int(lookback or 504))
            return term_premium_view(result, int(lookback or 504), window), window
        except Exception as exc:
            return note(f"Term premium failed: {type(exc).__name__}: {exc}", "bad"), no_update

    @app.callback(Output("fv-pca-out", "children"), Output("fv-pca-settings", "data"),
                  Input("fv-pca-run", "n_clicks"), Input("bench-tabs", "value"),
                  State("fv-pca-tenors", "value"), State("fv-pca-start", "value"), State("fv-pca-window", "value"),
                  State("fv-pca-factors", "value"), State("fv-pca-settings", "data"))
    def _run_pca(clicks, tab, tenors, start, window, factors, shown):
        # Runs on the button, and once when the Fair Value tab is first opened.
        if not clicks and (tab != "fv" or shown):
            return no_update, no_update
        tenors = [t for t in (tenors or []) if t in YIELDS]
        if len(tenors) < 3:
            return note("Choose at least three tenors.", "warn"), None
        settings = dict(tenors=tenors, start=start, window=int(window or 0), factors=int(factors or 3))
        try:
            result = pca_curve(tenors, start, settings["window"] or None, settings["factors"])
        except Exception as exc:
            return note(f"PCA failed: {type(exc).__name__}: {exc}", "bad"), None
        return pca_view(result, settings["window"], settings["factors"]), settings

    @app.callback(Output("rp-low-field", "style"), Output("rp-high-field", "style"), Input("rp-cut", "value"))
    def _rp_custom_fields(cut):
        style = {"marginBottom": 12} if cut == "custom" else {"display": "none"}
        return style, style

    @app.callback(Output("rp-low", "value"), Output("rp-high", "value"), Input("rp-regime", "value"),
                  prevent_initial_call=True)
    def _rp_custom_cuts(driver):
        return CUSTOM_CUTS[driver]  # each regime has its own units

    @app.callback(Output("rp-out", "children"), Output("rp-shown", "data"),
                  Input("bench-tabs", "value"), Input("fv-tabs", "value"), Input("rp-regime", "value"),
                  Input("rp-cut", "value"), Input("rp-low", "value"), Input("rp-high", "value"),
                  Input("rp-tenors", "value"), Input("rp-days", "value"), Input("rp-size", "value"),
                  Input("rp-start", "value"), State("rp-shown", "data"),
                  State("reg-confirm", "value"), State("reg-pricing", "value"), State("reg-vol-window", "value"),
                  State("reg-vol-rank", "value"), State("reg-vol-bands", "value"), State("reg-oil-window", "value"),
                  State("reg-oil-bands", "value"), State("reg-infl-bands", "value"))
    def _regime_pca(tab, fv_tab, driver, cut, low, high, tenors, days, size, start, shown, *regime_settings):
        # Runs when the PCA tab is opened and on every change of its controls; coming back with nothing changed
        # (here or on the Regimes tab) keeps what is there.
        if tab != "fv" or fv_tab != "pca":
            return no_update, no_update
        params = regime_params(*regime_settings)
        settings = dict(driver=driver, cut=cut, custom=[low, high] if cut == "custom" else None,
                        tenors=[t for t in PCA_TENORS if t in (tenors or [])], days=days, own_size=size == "own",
                        start=start)
        key = {**settings, "params": asdict(params)}
        if key == shown:
            return no_update, no_update
        if len(settings["tenors"]) < 3:
            return note("Choose at least three tenors.", "warn"), None
        if cut == "custom" and (low is None or high is None or low > high):
            return note("Give both cut-offs, the low one at or below the high one.", "warn"), None
        try:
            return regime_pca_view(regime_pca(**settings, params=params), params), key
        except Exception as exc:
            return note(f"PCA by regime failed: {type(exc).__name__}: {exc}", "bad"), None

    @app.callback(Output("scatter-feature", "options"), Output("scatter-feature", "value"),
                  Input("research-level-data", "data"), State("scatter-feature", "value"))
    def _scatter_features(stored, current):
        if not stored:
            return [], None
        features = [f for f in stored.get("features", []) if f != stored["target"]]
        return ([{"label": FEATURE_LABELS.get(f, f), "value": f} for f in features],
                current if current in features else (features[0] if features else None))

    @app.callback(Output("scatter-out", "children"), Input("research-level-data", "data"),
                  Input("scatter-feature", "value"), Input("scatter-basis", "value"),
                  Input("scatter-window", "value"), Input("scatter-past", "value"))
    def _scatter(stored, feature, basis, window, past):
        if not stored:
            return note("Load a panel to see the target against its feature.", "dim")
        if not feature:
            return note("Add a feature on the left and Load to see the regression scatter.", "dim")
        rows = stored["rows"]
        data = pl.DataFrame({"ts": [r["ts"] for r in rows],
                             **{c: pl.Series([r.get(c) for r in rows], dtype=pl.Float64) for c in (stored["target"], feature)}})
        return regression_scatter(data, stored["target"], feature, basis, int(window), past)

    @app.callback(Output("dis-feature", "options"), Output("dis-feature", "value"),
                  Output("dis-context", "children"), Output("fill-out", "children"),
                  Output("relative-value-context", "children"), Output("fair-value-context", "children"),
                  Output("dis-feature-field", "style"),
                  Input("research-level-data", "data"), State("dis-feature", "value"))
    def _fill(stored, current):
        hidden = {"display": "none"}
        if not stored:
            return [], None, note("Load a target and feature on Setup, then Fill tabs.", "dim"), "", "", "", hidden
        features = [f for f in stored.get("features", []) if f != stored["target"]]
        options = [{"label": FEATURE_LABELS.get(f, f), "value": f} for f in features]
        chosen = current if current in features else (features[0] if features else None)
        dates = [row["ts"] for row in stored["rows"]]
        headline = html.Div([
            html.Div([
                banner_fact("target", stored["target"]),
                banner_fact("construction", construction(stored)),
                banner_fact("feature", FEATURE_LABELS.get(chosen, chosen) if len(features) == 1 else
                            (f"{len(features)} loaded · choose one" if features else "none: add one on Setup")),
                banner_fact("data", f"{min(dates)} to {max(dates)} · {len(dates):,} observations"),
            ], style={"display": "flex", "gap": 32, "flexWrap": "wrap", "alignItems": "flex-start"}),
            note("Discovery backtests every signal model, entry, exit and gate on the discovery period and saves the "
                 "best cells from several angles. Freeze a row to test its trade mechanics exactly below.", "dim"),
        ])
        context = note(f"Current Setup: {target_label(stored)} · {len(stored['rows']):,} observations · "
                       f"features: {', '.join(features) or 'none selected'}")
        return (options, chosen, headline,
                note("Loaded setup carried into discovery. Choose a discovery row to fill trade mechanics.", "good"),
                context, context, {"marginBottom": 12} if len(features) > 1 else hidden)

    # The invalidation callbacks reset what is *frozen* (the candidate) but never
    # wipe the backtest-grid area. Wiping it raced its own inspect update: the
    # update arrived for a component that was gone, the page threw, and Dash
    # stopped applying the updates queued behind it (e.g. Setup's controls).
    @app.callback(
        Output("dis-out", "children", allow_duplicate=True), Output("dis-board", "data", allow_duplicate=True),
        Output("dis-candidate", "data", allow_duplicate=True), Output("bt-candidate", "children", allow_duplicate=True),
        Output("bt-out", "children", allow_duplicate=True), Output("bt-grid", "data", allow_duplicate=True),
        Output("bt-detail", "children", allow_duplicate=True),
        Input("research-level-data", "data"), State("dis-board", "data"), State("bt-grid", "data"),
        prevent_initial_call=True,
    )
    def _invalidate_panel(stored, board, grid):
        """Loading a setup clears shown results that belong to a different target or feature.

        Results for the same target definition and a loaded feature stay. The
        inspect detail lives outside the grid area, so clearing the grid cannot
        leave an inspect update with nowhere to land.
        """
        if not stored:
            return (no_update,) * 7
        current = target_definition(stored)
        loaded = set(stored.get("features", []))

        def stale(shown):
            return bool(shown) and not (definition_match(shown.get("target_definition") or {}, current) == "match"
                                        and shown.get("feature") in loaded)

        def was(shown):
            return (f"{target_label(shown.get('target_definition') or {'target': shown.get('target', 'another target')})}"
                    f" vs {FEATURE_LABELS.get(shown.get('feature'), shown.get('feature') or 'another feature')}")
        dis = bt = (no_update,) * 3
        candidate = no_update
        if stale(board):
            dis = (note(f"The board shown was for {was(board)}; run discovery for the loaded setup.", "dim"), None, None)
            candidate = note("Choose Backtest on a discovery row to fill trade mechanics.")
        if stale(grid):
            bt = (note(f"The grid shown was for {was(grid)}.", "dim"), None, "")
        return (*dis, candidate, *bt)

    @app.callback(
        Output("dis-candidate", "data", allow_duplicate=True),
        Output("bt-candidate", "children", allow_duplicate=True),
        Input("dis-board", "data"), State("bt-grid", "data"), State("dis-candidate", "data"),
        prevent_initial_call=True,
    )
    def _invalidate_candidate_for_board(board, grid, candidate=None):
        # A new board un-freezes the candidate; a grid already shown stays on screen.
        # Re-sorting the same run's board keeps what was frozen from it.
        if board and ((grid and grid.get("discovery_run") == board.get("run_path"))
                      or (candidate and candidate.get("discovery_run") == board.get("run_path"))):
            return (no_update,) * 2
        return None, note("Choose Backtest on a row from this discovery run.", "dim")

    @app.callback(*[Output(f"{name}-progress", "children") for name in ("load", "dis", "bt")],
                  Input("research-progress-poll", "n_intervals"), State("research-session", "data"))
    def _progress(_tick, session):
        # Jobs run in worker processes, which report progress through a file. A finished or failed job's log
        # is not shown: on a restart it read as if that job were running again.
        return [progress_view(work.snapshot(session, name) if name == "load"
                              else jobs.progress_of(name) if jobs.running(name) else {}, caption)
                for name, caption in (("load", "loading"), ("dis", "searching"), ("bt", "backtesting"))]

    @app.callback(Output("bt-gate-img", "children"), *[Output(f"bt-gate-window-{key}", "style") for key in WINDOW_PRESETS],
                  *[Input(f"bt-gate-window-{key}", "n_clicks") for key in WINDOW_PRESETS], State("bt-grid", "data"),
                  prevent_initial_call=True)
    def _gate_window(*args):
        # The gate chart's time-frame buttons redraw it over the chosen window.
        *clicks, grid = args
        if not any(clicks) or not grid or not grid.get("run_path"):
            return (no_update,) * (1 + len(WINDOW_PRESETS))
        selected = ctx.triggered_id.removeprefix("bt-gate-window-")
        png, _ = gate_png(Path(grid["run_path"]), selected)
        return (chart_image(png, style=CHART_IMG) if png else no_update,
                *[btn_style(primary=(key == selected)) for key in WINDOW_PRESETS])

    @app.callback(Output("bt-detail", "children"), Input("bt-inspect", "value"), State("bt-grid", "data"))
    def _inspect(config_id, stored):
        # The grid's run saves exact Engine detail for its best cell only. Any
        # other cell is rerun through Engine on first inspection and added to
        # the run, so its trades are exact and saved like the best cell's.
        saved_dir = Path((stored or {}).get("run_path", "")) if stored else None
        if not saved_dir or not (saved_dir / "metadata.json").is_file():
            return note("Run a backtest grid to inspect trades.")
        cid = str(config_id)
        results = saved_dir / "results.parquet"
        found = (pl.scan_parquet(results).filter(pl.col("config_id") == cid).collect().to_dicts()
                 if results.is_file() else [])
        row = found[0] if found else None
        equity_file = saved_dir / "equity.parquet"
        equity = (pl.read_parquet(equity_file).filter(pl.col("config_id") == cid)
                  if equity_file.is_file() else pl.DataFrame())
        detail = None
        if equity.is_empty():
            if row is None:
                return note("No such configuration in this grid.")
            try:
                meta = json.loads((saved_dir / "metadata.json").read_text(encoding="utf-8"))
                candidate = meta["candidate"]
                detail = detail_for(
                    pl.read_parquet(saved_dir / "data.parquet"), TradeDef(candidate["target"], meta["legs"]),
                    candidate, config_id=cid, entry_z=row["entry_z"], exit_style=row["exit_style"],
                    exit_param=row["exit_param"], stop_loss_bps=row["stop_loss_bps"],
                    round_trip_cost_bps=meta.get("cost_bps") or 0.0, execution_lag=int(meta["execution_lag"]),
                    half_life_cap=row.get("half_life_cap"), signal_stop=row.get("signal_stop"),
                    max_entry_half_life=row.get("max_entry_half_life"),
                )
                append_details(saved_dir, {cid: detail})
            except Exception as exc:
                return note(f"Exact Engine rerun failed: {type(exc).__name__}: {exc}", "bad")
            equity = pl.read_parquet(equity_file).filter(pl.col("config_id") == cid)
        parity = None
        if row is not None and detail is not None:
            gap = max(abs(detail["metrics"]["sharpe"] - row["sharpe"]),
                      abs(detail["metrics"]["total_pnl_bps"] - row["total_pnl_bps"]))
            same = gap < 1e-6 and detail["metrics"]["n_trades"] == row["n_trades"]
            parity = note(f"Exact Engine rerun {'matches' if same else 'DISAGREES WITH'} the vectorised grid "
                          f"(max |difference| in Sharpe/P&L {gap:.1e}; trades {detail['metrics']['n_trades']} vs {row['n_trades']}).",
                          "good" if same else "bad")
        periods_file = saved_dir / "periods.parquet"
        periods = (pl.read_parquet(periods_file).filter(pl.col("config_id") == cid).drop("config_id")
                   if periods_file.is_file() else pl.DataFrame())
        trades_file = saved_dir / "trades.parquet"
        trades = (pl.read_parquet(trades_file).filter(pl.col("config_id") == cid).drop("config_id")
                  if trades_file.is_file() else pl.DataFrame())
        median = note(f"Median closed-trade P&L: {trades['pnl_bps'].median():,.2f} bps", "dim") if len(trades) else None
        scale = float(np.nanpercentile(np.abs(trades["pnl_bps"].to_numpy()), 95)) if len(trades) else 0.0
        return html.Div([
            parity, median,
            dcc.Graph(figure={"data": [{"x": equity["ts"].to_list(),
                                       "y": equity["cumulative_pnl"].to_list(),
                                       "type": "scatter", "mode": "lines", "name": "Net P&L"}],
                              "layout": {"title": {"text": "Selected configuration · cumulative P&L", "font": {"size": 13}},
                                         "yaxis": {"title": {"text": "bp"}},
                                         "height": 320, "margin": {"l": 55, "r": 20, "t": 45, "b": 40}}}),
            safe_view(lambda: gate_section(saved_dir), "gate chart"),
            pnl_heatmap(equity, periods),
            html.Div([
                html.Div(trade_distribution(trades["pnl_bps"].to_numpy()), style={"flex": "2 1 420px", "minWidth": 0}),
                html.Div(table(trades.group_by("exit_reason").agg(
                    pl.len().alias("trades"), pl.col("pnl_bps").mean().alias("mean_pnl_bps")).to_pandas(),
                    title="Exit reasons"), style={"flex": "1 1 260px", "minWidth": 0}),
            ], style={"display": "flex", "gap": 24, "flexWrap": "wrap", "alignItems": "flex-start"}) if len(trades) else None,
            table(trades.to_pandas(), title="Closed trades · MAE/MFE measured on observations · P&L green gains, red losses",
                  cell_style=lambda column, value, _row: _diverging(value, scale) if column == "pnl_bps" else None)
            if len(trades) else note("No closed trades for this configuration."),
        ])

    @app.callback(
        Output("dis-saved-run", "options"), Output("dis-saved-run", "value"),
        Output("dis-saved-query", "data"),
        Input("research-level-data", "data"), Input("dis-feature", "value"),
        Input("dis-fit-on", "value"), Input("dis-beta-lbs", "value"),
        Input("dis-residual-lbs", "value"), Input("dis-norm-lbs", "value"),
        Input("dis-thresholds", "value"), Input("dis-horizons", "value"),
        Input("dis-gates", "value"), Input("dis-gate-windows", "value"),
        Input("dis-signal", "value"), Input("dis-train", "value"),
        Input("dis-board", "data"), State("dis-saved-run", "value"),
        Input("dis-raw-thresholds", "value"),
        Input("dis-saved-other", "value"),
        Input("dis-cost", "value"), Input("dis-lag", "value"), Input("dis-cv", "value"),
        Input("dis-regimes", "value"), Input("dis-min-episodes", "value"),
        State("reg-confirm", "value"), State("reg-pricing", "value"), State("reg-vol-window", "value"),
        State("reg-vol-rank", "value"), State("reg-vol-bands", "value"), State("reg-oil-window", "value"),
        State("reg-oil-bands", "value"), State("reg-infl-bands", "value"),
    )
    def _find_saved(stored, feature, bases, beta, residual, norm, entries, horizons,
                    gates, windows, signal, train, _board, selected, raw_entries=None, show_other=None,
                    cost=0.1, lag=1, cv=0, regime_gates=None, min_episodes=3, *regime_settings):
        if not stored or feature not in stored.get('features', []):
            return [], None, None
        request = grid_spec(bases or ['changes'], beta or DISLOCATION_BETA_LBS,
            residual or DISLOCATION_RESIDUAL_LBS, norm or DISLOCATION_NORM_LBS,
            entries or DISLOCATION_THRESHOLDS, horizons or DISLOCATION_HORIZONS,
            gates or [], windows or [126, 252, 504], signal, train, raw_entries or RAW_THRESHOLDS,
            scoring="backtest", cost=cost, lag=lag, cv_folds=cv,
            regimes=[r for r in (regime_gates or []) if r in REGIMES], min_regime_episodes=int(min_episodes or 3),
            regime_params=asdict(regime_params(*regime_settings)) if len(regime_settings) == 8 else asdict(RegimeParams()))
        fingerprint = input_hash(stored, feature)
        runs = list_runs(stored['target'], feature)
        definition = target_definition(stored)
        hidden = sum(definition_match(m, definition) != 'match' for m in runs)
        if not show_other:
            runs = [m for m in runs if definition_match(m, definition) == 'match']
        runs.sort(key=lambda m: (m.get('input_sha256') == fingerprint,
                                m.get('grid') == request), reverse=True)
        options = [dict(value=m['run_id'], label=f"{target_label(m)} | {definition_match(m, definition)} | {m.get('created_at', m['run_id'])} | "
                    f"{m['data_start']} to {m['data_end']} | "
                    + ('same inputs' if m.get('input_sha256') == fingerprint else 'historical / unverified')) for m in runs]
        value = selected if selected in {m['run_id'] for m in runs} else (runs[0]['run_id'] if runs else None)
        return options, value, dict(grid=request, fingerprint=fingerprint,
            target_definition=definition, hidden_definitions=hidden,
            target=stored['target'], feature=feature,
            current_start=min(r['ts'] for r in stored['rows']),
            current_end=max(r['ts'] for r in stored['rows']))

    @app.callback(Output("dis-saved-summary", "children"),
                  Input("dis-saved-run", "value"), Input("dis-saved-query", "data"))
    def _saved_summary(run_id, query):
        if not run_id or not query:
            hidden = (query or {}).get('hidden_definitions', 0)
            return note(f"No saved runs with a verified matching target definition. {hidden} other / unverified runs are hidden; use the checkbox to browse them explicitly.", "dim")
        meta = next((m for m in list_runs(query['target'], query['feature']) if m['run_id'] == run_id), None)
        if meta is None:
            return note("Saved run is no longer available.", "warn")
        explanation = note(f"Saved target: {target_label(meta)}. Current target: {target_label(query['target_definition'])}. "
                    f"Target-definition comparison: {definition_match(meta, query['target_definition'])}. "
                    f"Saved: {meta['data_start']} to {meta['data_end']} ({meta['data_rows']:,} observations). "
                    f"Loaded: {query['current_start']} to {query['current_end']}. "
                    + compare_run(meta, query['grid'], query['fingerprint']), "dim")
        settings = meta.get('grid', {})
        return html.Div([explanation, html.Details([
            html.Summary('Saved settings'),
            *[note(f'{key}: {value}', 'dim') for key, value in settings.items()],
            note(f"Leg weights: {meta.get('legs', 'not recorded')} · "
                 f"Gate minimum history: {meta.get('gate_min_history', 'not recorded')}", 'dim'),
        ], style={'marginBottom': 10})])

    @app.callback(
        Output("dis-out", "children", allow_duplicate=True),
        Output("dis-run-info", "children", allow_duplicate=True),
        Output("dis-board", "data", allow_duplicate=True),
        Input("dis-saved-open", "n_clicks"), State("dis-saved-run", "value"),
        State("dis-min-events", "value"), State("research-session", "data"),
        State("dis-saved-query", "data"),
        prevent_initial_call=True,
        running=[(Output("dis-saved-open", "disabled"), True, False)],
    )
    def _open_saved(_n, run_id, min_events, session, query=None):
        if not run_id:
            return no_update, note("Choose a saved run first.", "warn"), no_update
        try:
            return render_discovery(run_id, min_events, fresh=False, query=query)
        except Exception as exc:
            return no_update, note(f'Cannot open saved run: {exc}', 'bad'), no_update

    @app.callback(
        Output("dis-out", "children", allow_duplicate=True),
        Output("dis-board", "data", allow_duplicate=True),
        Input("dis-sort", "data"), State("dis-board", "data"),
        State("dis-min-events", "value"), State("dis-saved-query", "data"),
        prevent_initial_call=True,
    )
    def _sort_board(sort, board, min_events, query):
        # A header click (a rule) or the scope switch (all cells / regime gates only) shows that saved board;
        # whichever of the two was not just chosen stays as it was.
        if not sort or not board or not board.get("archive_id"):
            return no_update, no_update
        try:
            view, _status, new_board = render_discovery(
                board["archive_id"], min_events, fresh=board.get("fresh", False), query=query,
                sort_by=sort.get("rule") or board.get("sort_by"), scope=sort.get("scope") or board.get("scope", "all"))
        except Exception as exc:
            return note(f"Cannot load that board: {exc}", "bad"), no_update
        return view, new_board

    @app.callback(
        Output("dis-run-info", "children", allow_duplicate=True),
        Input("dis-run", "n_clicks"),
        State("research-level-data", "data"),
        State("dis-feature", "value"),
        State("dis-fit-on", "value"),
        State("dis-beta-lbs", "value"), State("dis-residual-lbs", "value"),
        State("dis-norm-lbs", "value"), State("dis-thresholds", "value"),
        State("dis-horizons", "value"), State("dis-gates", "value"),
        State("dis-gate-windows", "value"),
        State("dis-signal", "value"), State("dis-train", "value"),
        State("dis-min-events", "value"), State("research-session", "data"),
        State("dis-raw-thresholds", "value"),
        State("dis-cost", "value"), State("dis-lag", "value"), State("dis-cv", "value"),
        State("dis-rank", "value"), State("dis-placebo", "value"),
        State("dis-exit-styles", "value"), State("dis-bands", "value"), State("dis-revert-fracs", "value"),
        State("dis-half-lives", "value"), State("dis-caps", "value"), State("dis-signal-stops", "value"),
        State("dis-stops", "value"), State("dis-max-half-lives", "value"),
        State("dis-regimes", "value"), State("dis-min-episodes", "value"), State("dis-regime-placebo", "value"),
        State("reg-confirm", "value"), State("reg-pricing", "value"), State("reg-vol-window", "value"),
        State("reg-vol-rank", "value"), State("reg-vol-bands", "value"), State("reg-oil-window", "value"),
        State("reg-oil-bands", "value"), State("reg-infl-bands", "value"),
        prevent_initial_call=True,
    )
    def _run_dislocation(
        _n, stored, feature, fit_on, beta_lbs, residual_lbs, norm_lbs, thresholds,
        horizons, gates, gate_windows, signal_kind, train_fraction, min_events, session, raw_entries=None,
        cost=0.1, lag=1, cv=0, rank_by="family", placebos=0, exit_styles=None, bands=None, revert_fracs=None,
        half_lives=None, caps=None, signal_stops=None, stops=None, max_half_lives=None, regime_gates=None,
        min_episodes=3,
        regime_placebos=0, *regime_settings,
    ):
        if jobs.running("dis"):
            return note("A discovery job is already running; its progress is shown on the right.", "warn")
        if not stored:
            return note("Load a target and this feature on Setup first.", "warn")
        if feature not in stored.get("features", []):
            return note(
                f"{FEATURE_LABELS.get(feature, feature)} is not in the loaded panel. "
                "Add it on Setup, then Load.", "warn"
            )
        rank_by = rank_by or "family"
        if rank_by.startswith("cv") and not cv:
            return note("CV ranking needs cross-validation blocks: choose a block count under Sample & validation.", "warn")
        min_trades = int(min_events or 30)
        exit_params = {style: values for style, values in {
            "time": horizons or DISLOCATION_HORIZONS, "band": bands, "revert_frac": revert_fracs,
            "half_life_frac": half_lives}.items() if style in (exit_styles or ["time"]) and values}
        if not exit_params:
            return note("Choose at least one exit style with at least one parameter under Exits.", "warn")
        exits = dict(styles=sorted(exit_params), **{style: sorted(v) for style, v in exit_params.items()},
                     half_life_caps=sorted(caps or [0.0]), signal_stops=sorted(signal_stops or [0.0]),
                     stops=sorted(stops or [0.0]), max_entry_half_lives=sorted(max_half_lives or [0.0]))
        settings = dict(
            fit_on=fit_on or ["changes"], beta_lbs=beta_lbs or DISLOCATION_BETA_LBS,
            residual_lbs=residual_lbs or DISLOCATION_RESIDUAL_LBS, norm_lbs=norm_lbs or DISLOCATION_NORM_LBS,
            thresholds=thresholds or DISLOCATION_THRESHOLDS, raw_entries=raw_entries or RAW_THRESHOLDS,
            horizons=horizons or DISLOCATION_HORIZONS, gates=gates or [], gate_windows=gate_windows or [126, 252, 504],
            signal_kind=signal_kind, train_fraction=train_fraction, min_trades=min_trades, cost=cost, lag=lag,
            cv=cv, rank_by=rank_by, placebos=placebos, exit_params=exit_params, exits=exits, caps=caps,
            signal_stops=signal_stops, stops=stops, max_half_lives=max_half_lives,
            regimes=[r for r in (regime_gates or []) if r in REGIMES], min_regime_episodes=int(min_episodes or 3),
            regime_placebos=int(regime_placebos or 0),
            regime_params=asdict(regime_params(*regime_settings)) if len(regime_settings) == 8 else asdict(RegimeParams()))
        try:
            # A worker process: a native crash can only end the job, and it is relaunched to resume.
            jobs.submit("dis", f"{stored['target']} vs {feature} discovery", "research.app:discovery_job",
                        stored, feature, dict(settings, runs_dir=str(artifacts.RUNS)))
        except jobs.JobRunning:
            return note("A discovery job is already running; its progress is shown on the right.", "warn")
        return note("Discovery started as a background job. It keeps running if you reload or leave this page; "
                    "the result appears here when it finishes.", "dim")

    @app.callback(
        Output("dis-candidate", "data"),
        Output("bt-candidate", "children"),
        Output("bt-entry-zs", "value"),
        *[Output(control, "value", allow_duplicate=True) for control in MECHANICS_EXITS],
        Output("bt-cost", "value"),
        Output("bt-lag", "value"),
        Input({"type": "dis-pick", "index": ALL}, "n_clicks"),
        State("dis-board", "data"),
        State("bt-entry-zs", "value"),
        *[State(control, "value") for control in MECHANICS_EXITS],
        prevent_initial_call=True,
    )
    def _pick_dislocation_candidate(n_clicks, board, entry_zs=None, *exits):
        # Dash fires this the moment the row buttons first appear (all zero
        # clicks), before any real click. Only a genuine click should freeze
        # a candidate.
        outputs = 5 + len(MECHANICS_EXITS)
        if not board or not any(n_clicks or []):
            return (no_update,) * outputs
        triggered = ctx.triggered_id
        if not isinstance(triggered, dict) or triggered["index"] >= len(board["rows"]):
            return (no_update,) * outputs
        return freeze_candidate(board, triggered["index"], entry_zs, dict(zip(MECHANICS_EXITS, exits)))

    @app.callback(
        Output("bt-run-info", "children", allow_duplicate=True),
        Input("bt-run", "n_clicks"),
        State("dis-candidate", "data"),
        State("research-level-data", "data"),
        State("target", "value"), State("custom", "value"),
        State("bt-entry-zs", "value"), State("bt-exit-styles", "value"),
        State("bt-time-stops", "value"), State("bt-bands", "value"),
        State("bt-revert-fracs", "value"), State("bt-stop", "value"),
        State("bt-cost", "value"),
        State("bt-half-lives", "value"), State("bt-lag", "value"), State("research-session", "data"),
        State("bt-caps", "value"), State("bt-signal-stops", "value"), State("bt-max-half-lives", "value"),
        prevent_initial_call=True,
    )
    def _run_backtest_grid(
        _n, candidate, stored, target, custom, entry_zs, exit_styles,
        time_stops, bands, revert_fracs, stop_bp, cost_bp, half_lives, lag, session, caps=None, signal_stops=None,
        max_half_lives=None,
    ):
        if jobs.running("bt"):
            return note("A backtest grid is already running; its progress is shown on the right.", "warn")
        if not candidate:
            return note("Choose Backtest on a discovery row first.", "warn")
        if candidate.get("archive_id"):
            try:
                meta, snapshot, _ = load_run(candidate['archive_id'], include_results=False)
                if (not meta.get('legs') or meta.get('weighting') not in {'fixed', 'beta'}
                        or (meta.get('weighting') == 'beta' and not meta.get('weight_columns'))):
                    return note("This legacy run lacks saved trade weights. View its results, but rerun discovery to enable reliable exit tests.", "warn")
                stored = dict(target=meta['target'], features=[meta['feature']], legs=meta['legs'],
                    weighting=meta.get('weighting'), beta_lookback=meta.get('beta_lookback'),
                    beta_dependent=meta.get('beta_dependent'), weight_columns=meta.get('weight_columns', {}),
                    panel_id=candidate['panel_id'], rows=snapshot.with_columns(pl.col('ts').cast(pl.Utf8)).to_dicts())
            except Exception as exc:
                return note(f"Cannot open saved snapshot: {exc}", "bad")
        if not stored:
            return note("Load a target on Setup first.", "warn")
        if candidate.get("panel_id") != stored.get("panel_id"):
            return note("The loaded panel changed. Run discovery and select a row from the new panel.", "warn")
        if candidate["target"] != stored["target"]:
            return note(
                "Loaded target has changed since discovery ran; rerun discovery "
                "for the current target.", "warn",
            )
        if candidate["feature"] not in stored.get("features", []):
            return note(
                f"{FEATURE_LABELS.get(candidate['feature'], candidate['feature'])} is "
                "not in the loaded panel. Add it on Setup, then Load.", "warn",
            )
        exit_params = {
            style: values
            for style, values in {
                "time": time_stops, "band": bands, "revert_frac": revert_fracs,
                "half_life_frac": half_lives,
            }.items()
            if style in (exit_styles or []) and values
        }
        if not exit_params or not entry_zs:
            return note(
                "Choose at least one entry threshold and one exit style.", "warn",
            )
        settings = dict(entry_zs=entry_zs, exit_params=exit_params, cost=cost_bp, stops=stop_bp, lag=lag,
                        caps=caps, signal_stops=signal_stops, max_half_lives=max_half_lives)
        try:
            jobs.submit("bt", f"{candidate['target']} vs {candidate['feature']} trade mechanics",
                        "research.app:mechanics_job", stored, candidate, dict(settings, runs_dir=str(artifacts.RUNS)))
        except jobs.JobRunning:
            return note("A backtest grid is already running; its progress is shown on the right.", "warn")
        return note("Backtest grid started as a background job; the result appears here when it finishes.", "dim")

    @app.callback(
        Output("dis-ready", "data"), Output("bt-ready", "data"),
        Output("dis-run", "disabled"), Output("dis-run", "children"),
        Output("bt-run", "disabled"), Output("bt-run", "children"),
        Input("research-progress-poll", "n_intervals"),
        State("dis-rendered", "data"), State("bt-rendered", "data"),
        State("dis-ready", "data"), State("bt-ready", "data"),
        State("dis-run", "disabled"), State("bt-run", "disabled"),
        prevent_initial_call=True,
    )
    def _job_status(_tick, dis_shown, bt_shown, dis_ready, bt_ready, dis_was_busy, bt_was_busy):
        """The cheap per-tick check: Run buttons, and which finished job each result area should show.

        It never outputs to the result areas themselves. Doing that on every
        tick made Dash dim them as 'loading' each time: the flashing.
        """
        out = []
        for kind, label, shown, ready, was_busy in (("dis", "Run discovery", dis_shown, dis_ready, dis_was_busy),
                                                    ("bt", "Run backtest grid", bt_shown, bt_ready, bt_was_busy)):
            record = jobs.latest(kind)
            busy = bool(record) and record["status"] == "running"
            new = (record["id"] if record and record["status"] in jobs.FINISHED and record["id"] not in (shown, ready)
                   else no_update)
            changed = busy != bool(was_busy)
            out.append((new, busy if changed else no_update,
                        ("Running… (background job)" if busy else label) if changed else no_update))
        (d_new, d_busy, d_label), (b_new, b_busy, b_label) = out
        return d_new, b_new, d_busy, d_label, b_busy, b_label

    @app.callback(
        Output("dis-out", "children", allow_duplicate=True),
        Output("dis-run-info", "children", allow_duplicate=True),
        Output("dis-board", "data", allow_duplicate=True),
        Output("dis-rendered", "data"),
        Input("dis-ready", "data"), State("dis-min-events", "value"),
        prevent_initial_call=True,
    )
    def _show_discovery_job(job_id, min_events):
        # Runs once per finished job, so the discovery area only redraws when there is something new.
        if not job_id:
            return (no_update,) * 4
        return (*show_job("dis", job_id, min_events), job_id)

    @app.callback(
        Output("bt-out", "children", allow_duplicate=True),
        Output("bt-run-info", "children", allow_duplicate=True),
        Output("bt-grid", "data", allow_duplicate=True),
        Output("bt-rendered", "data"),
        Input("bt-ready", "data"),
        prevent_initial_call=True,
    )
    def _show_grid_job(job_id):
        if not job_id:
            return (no_update,) * 4
        return (*show_job("bt", job_id), job_id)

    @app.callback(Output("bt-saved-run", "options"), Input("bt-grid", "data"), Input("bench-tabs", "value"))
    def _saved_grids(_grid, _tab):
        return [{"label": m["label"], "value": m["path"]} for m in list_exit_runs()]

    @app.callback(
        Output("bt-out", "children", allow_duplicate=True),
        Output("bt-run-info", "children", allow_duplicate=True),
        Output("bt-grid", "data", allow_duplicate=True),
        Input("bt-saved-open", "n_clicks"), State("bt-saved-run", "value"),
        prevent_initial_call=True,
    )
    def _open_saved_grid(_n, saved):
        if not saved:
            return no_update, note("Choose a saved grid first.", "warn"), no_update
        try:
            return render_mechanics(saved)
        except Exception as exc:
            return no_update, note(f"Cannot open saved grid: {exc}", "bad"), no_update

    @app.callback(Output("bt-out", "children", allow_duplicate=True), Input("bt-sort", "data"),
                  State("bt-grid", "data"), prevent_initial_call=True)
    def _sort_grid(sort, grid):
        # A metric header click shows the whole saved grid's top rows by that metric.
        if not sort or not grid or not grid.get("run_path"):
            return no_update
        try:
            return render_mechanics(grid["run_path"], sort.get("rule"))[0]
        except Exception as exc:
            return note(f"Cannot sort the grid: {exc}", "bad")

    @app.callback(
        Output("panel-out", "children"),
        Output("research-level-data", "data"),
        Output("target", "value"),
        Input("load", "n_clicks"),
        Input("fill", "n_clicks"),
        State("target", "value"), State("custom", "value"),
        State("weighting", "value"), State("beta-lb", "value"),
        State("beta-dependent", "value"),
        State("features", "value"), State("start", "value"),
        State("invert-feature", "value"), State("derived-features", "value"),
        State("research-level-window", "data"),
        State("research-session", "data"),
        running=[(Output("load", "disabled"), True, False), (Output("fill", "disabled"), True, False)],
    )
    def _load(
        _n, _fill_n, target, custom, weighting, beta_lb, beta_dependent, features, start,
        invert_feature, derived, chart_window, session,
    ):
        try:
            work.start(session, "load", "Loading market history for the target and selected features")
            selected_target = target
            trade = resolve_target(selected_target, custom)
            fallback = None
            if weighting == "beta":
                trade = beta_package(trade)  # swap spreads: swap vs beta x Treasury
            if weighting == "beta" and len(trade.legs) < 2:
                weighting, fallback = "fixed", (
                    f"{trade.name} is one series with no second leg to hedge, so it loaded with fixed weighting.")
            features = list(dict.fromkeys([
                *(features or []),
                *(parse_derived(spec).name for spec in (derived or "").split(";") if spec.strip()),
            ]))
            panel = build_panel(trade, features, start=start or START,
                                weighting=weighting or "fixed",
                                beta_lookback=int(beta_lb or BETA_LOOKBACK),
                                beta_dependent=(beta_dependent or None) if weighting == "beta" else None,
                                progress=lambda message: work.update(session, "load", message))
            work.update(session, "load", "Computing coverage and relationship diagnostics", 2, 4)
            diag = diagnostics(panel)
        except Exception as exc:
            work.update(session, "load", f"Failed: {exc}", 1, 1)
            return html.Div([
                note(f"{type(exc).__name__}: {exc}", "bad"),
                html.Pre(traceback.format_exc(),
                         style={"fontSize": 10, "color": DIM,
                                "whiteSpace": "pre-wrap"}),
            ]), None, no_update
        chart_features = list(panel.features)
        weight_cols = panel.beta_diagnostic_cols
        # Legs ride along so a later exact-mechanics backtest (Dislocation tab)
        # can re-mark the actual tradeable instruments, not just the composite.
        store_cols = list(dict.fromkeys(
            [trade.name, *chart_features, *weight_cols, *trade.legs]
        ))
        chart_data = panel.data.select("ts", *store_cols).with_columns(
            pl.col("ts").cast(pl.Utf8)
        )
        weight_columns = {}
        if panel.weighting == "beta" and len(trade.legs) > 1:
            dep = dependent_leg(trade, panel.beta_dependent)
            scale = float(trade.legs[dep])
            weight_columns = {leg: f"held_weight_{leg}" for leg in trade.legs}
            chart_data = chart_data.with_columns(*[
                (pl.lit(scale) if leg == dep else -scale * pl.col(f"w_{leg}")).alias(col)
                for leg, col in weight_columns.items()
            ])
        if weight_cols:
            dependent = dependent_leg(trade, panel.beta_dependent)
            scale = float(trade.legs[dependent])
            weight_priors = {
                col: -float(trade.legs[col.removeprefix("w_")]) / scale
                for col in weight_cols
            }
        else:
            weight_priors = {}
        work.update(session, "load", "Rendering charts and filling the research panel", 3, 4)
        view = panel_view(
            panel, trade, diag, chart_window or DEFAULT_CHART_WINDOW,
            "invert" in (invert_feature or []),
        )
        if fallback:
            view = html.Div([note(fallback, "warn"), view])
        try:
            save_preferences(selected_target, chart_features, custom)
        except OSError as exc:
            view = html.Div([note(f"Panel loaded, but Setup preferences could not be saved: {exc}", "warn"), view])
        work.update(session, "load", "Completed · setup available in discovery", 4, 4)
        return view, {
            "target": trade.name,
            "legs": trade.legs, "weighting": panel.weighting,
            "weight_columns": weight_columns,
            "beta_dependent": dependent_leg(trade, panel.beta_dependent) if panel.weighting == 'beta' else None,
            "beta_lookback": panel.beta_lookback,
            "panel_id": uuid4().hex,
            "features": chart_features,
            "weight_cols": weight_cols,
            "weight_priors": weight_priors,
            "invert_features": "invert" in (invert_feature or []),
            "rows": chart_data.to_dicts(),
        }, selected_target

    @app.callback(
        Output("research-level-chart", "children"),
        Output("research-weight-chart", "children"),
        Output("research-level-window", "data"),
        *[
            Output(f"research-level-window-{key}", "style")
            for key in WINDOW_PRESETS
        ],
        *[
            Input(f"research-level-window-{key}", "n_clicks")
            for key in WINDOW_PRESETS
        ],
        Input("invert-feature", "value"),
        State("research-level-data", "data"),
        State("research-level-window", "data"),
        prevent_initial_call=True,
    )
    def _resize_level(*args):
        *clicks, invert_feature, chart_data, current = args
        inversion_changed = ctx.triggered_id == "invert-feature"
        # Adding a freshly loaded chart also adds its buttons. Dash may invoke
        # this callback at that point with every n_clicks still zero; choosing
        # the first input would silently reset the user's window to 1M.
        if not inversion_changed and not any(clicks):
            return no_update, no_update, current, *[no_update] * len(WINDOW_PRESETS)
        selected = (current or DEFAULT_CHART_WINDOW) if inversion_changed else ctx.triggered_id.removeprefix("research-level-window-")
        if not chart_data:
            return no_update, no_update, current, *[no_update] * len(WINDOW_PRESETS)
        target = chart_data["target"]
        features = chart_data.get("features", [])
        invert_features = "invert" in (invert_feature or [])
        rows = chart_data["rows"]
        # Dash serializes leading beta-warmup nulls as JSON null. Declare the
        # dtype rather than letting Polars infer a Null column from those rows.
        columns = {
            "ts": pl.Series([row["ts"] for row in rows], dtype=pl.Utf8),
            target: pl.Series([row[target] for row in rows], dtype=pl.Float64),
        }
        columns.update({
            feature: pl.Series([row[feature] for row in rows], dtype=pl.Float64)
            for feature in features
        })
        weight_cols = chart_data.get("weight_cols", [])
        columns.update({
            col: pl.Series([row[col] for row in rows], dtype=pl.Float64)
            for col in weight_cols
        })
        frame = pl.DataFrame(columns).with_columns(pl.col("ts").str.to_date())
        png = level_chart(
            frame, target, features=features, invert_features=invert_features,
            window_bars=WINDOW_PRESETS[selected], fig_height=4.2
        )
        weights_png = (
            chart_image(hedge_weights_chart(
                frame, weight_cols, chart_data.get('weight_priors', {}),
                WINDOW_PRESETS[selected], fig_height=3.5
            ), style=CHART_IMG)
            if weight_cols and not inversion_changed
            else no_update
        )
        return (
            chart_image(png, style=CHART_IMG), weights_png, selected,
            *[btn_style(primary=(key == selected)) for key in WINDOW_PRESETS],
        )


def build_app():
    dual_theme_all_charts()  # every chart carries a dark copy for the theme toggle
    app = make_app(title="Research", sliders=[], body=tabs, theme=True)
    register_callbacks(app)
    return app


CRASH_LOG = Path(__file__).parent / "data" / "logs" / "crashes.log"


def record_native_crashes(path: Path = CRASH_LOG):
    """Write every thread's Python stack to ``path`` if the process dies natively.

    A crash inside compiled code (access violation, abort) kills the server
    with no traceback in the terminal; this log shows what each thread was
    running at that moment. Returns the open file, which must stay open.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    log = open(path, "a", encoding="utf-8")
    log.write(f"\n=== research server started {time.strftime('%Y-%m-%d %H:%M:%S')} · pid {os.getpid()} ===\n")
    log.flush()
    faulthandler.enable(file=log, all_threads=True)
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description="research bench")
    parser.add_argument("--port", type=int, default=8052)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--reload", action="store_true",
                        help="restart on saved source changes and refresh the browser (kills running jobs)")
    args = parser.parse_args()
    crash_log = record_native_crashes()  # noqa: F841 - faulthandler writes to it until exit
    print(f"  Native crashes are recorded in {CRASH_LOG}")
    run(build_app(), port=args.port, host=args.host, reload=args.reload)


if __name__ == "__main__":
    main()
