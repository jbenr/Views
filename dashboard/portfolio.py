"""The IBKR account at the top of the Portfolio tab: the connection, and the account's value
-- its NAV now, today and since the first snapshot, and day by day -- with its margin folded
beneath. What it holds is under POSITIONS, by signal, and its orders and fills under ORDERS
(dashboard.trades)."""
import time
from decimal import Decimal, InvalidOperation

import pandas as pd
import polars as pl
from dash import Input, Output, State, ctx, dcc, html, no_update

from dashboard.charts import chart_image, dual_theme_charts, series_chart
from dashboard.sheet import grid_table, heading, usd
from execution.journal import TradeJournal
from utils.formatting import et
from execution.portfolio import fetch_snapshot
from execution.session import BUSY, Session
from utils.research_app import shimmer_loader

SESSION = Session()  # the dashboard's one broker connection; it dies with the server process


ACCOUNT_HEADERS = {"account": "Account", "as_of": "Snapshot (ET)", "nav": "NAV (net liquidation)",
                   "today": "Today", "since": "Since start", "pnl": "Unrealized P&L", "margin": "Margin / NAV"}
MARGIN_HEADERS = {"basis": "", "initial": "Initial margin", "maintenance": "Maintenance margin"}
# each margin row's IBKR tags: initial, maintenance
MARGIN_ROWS = {"now": ("InitMarginReq", "MaintMarginReq"),
               "full": ("FullInitMarginReq", "FullMaintMarginReq"),
               "look-ahead": ("LookAheadInitMarginReq", "LookAheadMaintMarginReq")}
GAIN, LOSS, BUSY_COLOUR = "#27AE60", "#E74C3C", "#D35400"


def _account_value(balances, tag):
    values = []
    for row in balances:
        if row.get("tag") != tag:
            continue
        try:
            value = Decimal(str(row["value"]))
        except (InvalidOperation, ValueError, KeyError):
            continue
        if not value.is_finite() or abs(value) > Decimal("1e100"):
            continue
        if tag == "Cushion":
            values.append(f"{value * 100:,.1f}%")
        else:
            currency = row.get("currency") or ""
            values.append(f"{value:,.2f} {currency}".strip())
    return " / ".join(dict.fromkeys(values)) or "—"


def _unrealized(positions):
    """IBKR's unrealized P&L on everything held, per currency (never added across them), and
    its sign; '—' when nothing is held."""
    totals = {}
    for p in positions:
        if p.get("unrealized_pnl") is not None:
            currency = p.get("currency") or ""
            totals[currency] = totals.get(currency, 0.0) + float(p["unrealized_pnl"])
    text = " / ".join(f"{value:+,.2f} {currency}".strip() for currency, value in totals.items()) or "—"
    return text, sum(totals.values()) if len(totals) == 1 else None


def _number(balances, tag):
    """One balance as a number (the first currency IBKR gives), None when missing."""
    for row in balances:
        if row.get("tag") == tag:
            try:
                return float(row["value"])
            except (KeyError, TypeError, ValueError):
                return None
    return None


def _nav_moves(history, as_of):
    """NAV's change since the prior day's last snapshot and since the account's first one,
    from nav_history; and the first snapshot's day. Nones without the history to say."""
    if not history:
        return None, None, None
    now = history[-1][1]
    before = [value for day, value in history if day < et(as_of, "%Y-%m-%d")]
    return (now - before[-1] if before else None), now - history[0][1], history[0][0]


@dual_theme_charts
def _nav_chart(history):
    """NAV by day, from the last snapshot of each; nothing until there are two days."""
    if len(history) < 2:
        return None
    frame = pl.DataFrame({"ts": [pd.Timestamp(day) for day, _ in history],
                          "NAV ($000)": [value / 1000 for _, value in history]})
    return chart_image(series_chart(frame, ["NAV ($000)"], "net liquidation · last snapshot each day",
                                    yaxis_title="$000", fig_height=2.6), className="sd-nav-chart", alt="NAV by day")


def _summary():
    """The account at the top of the page: who, as of when, its NAV and how it has moved,
    what it has made on what it holds and the margin that uses, then NAV by day and the
    margin in full, folded."""
    journal = TradeJournal()
    snapshot = journal.latest_snapshot()
    if not snapshot:
        return [html.Div("No broker snapshot yet. Connect IBKR for the account's value.", className="sd-note")]
    balances = snapshot.get("balances", [])
    pnl_text, pnl = _unrealized(snapshot.get("positions", []))
    history = journal.nav_history(snapshot["account"])
    today, since, first = _nav_moves(history, snapshot["as_of"])
    nav, margin_used = _number(balances, "NetLiquidation"), _number(balances, "InitMarginReq")
    account = pd.DataFrame([dict(account=snapshot["account"], as_of=et(snapshot["as_of"], "%Y-%m-%d %H:%M:%S"),
                                 nav=_account_value(balances, "NetLiquidation"), today=usd(today), since=usd(since),
                                 pnl=pnl_text,
                                 margin=f"{margin_used / nav:.1%}" if nav and margin_used is not None else "—")])
    headers = dict(ACCOUNT_HEADERS, since=f"Since {first}" if first else "Since start")
    moves = {"today": today, "since": since}
    margin = pd.DataFrame([dict(basis=basis, initial=_account_value(balances, initial),
                                maintenance=_account_value(balances, maintenance))
                           for basis, (initial, maintenance) in MARGIN_ROWS.items()])

    def account_style(column, _value, _row):
        if column == "pnl" and pnl:
            return {"color": GAIN if pnl > 0 else LOSS, "fontWeight": "bold"}
        if moves.get(column):
            return {"color": GAIN if moves[column] > 0 else LOSS, "fontWeight": "bold"}
        return {"textAlign": "left"} if column in ("account", "as_of") else None

    def margin_style(column, _value, _row):
        return {"textAlign": "left"} if column == "basis" else None

    return [
        *[html.Div(w, role="status", className="sd-note", style={"color": "#D35400"})
          for w in snapshot.get("warnings", [])],
        grid_table(account, columns=list(headers), headers=headers, cell_style=account_style),
        *([chart] if (chart := _nav_chart(history)) is not None else []),
        html.Details([
            html.Summary("MARGIN"),
            html.Div([
                grid_table(margin, columns=list(MARGIN_HEADERS), headers=MARGIN_HEADERS, cell_style=margin_style),
                html.Div("Full figures exclude intraday credits; look-ahead figures reflect the next margin change.",
                         className="sd-note"),
            ], className="sd-fold-body"),
        ], className="sd-fold"),
    ]


def _connection(status):
    """The connect button's label, the status line beside it, and whether to keep polling."""
    state, detail = status["state"], status["detail"]
    if state == "connected":
        mode = "paper" if status["account"].startswith("D") else "live"
        text = " · ".join(filter(None, ["connected", status["account"], mode, detail]))
        return "Disconnect", html.Span(text, style={"color": GAIN}), False
    if state in BUSY:
        return "Cancel", html.Span(detail, style={"color": BUSY_COLOUR}), False
    if state == "failed":
        return "Connect IBKR", html.Span(f"connection failed · {detail}", style={"color": LOSS}), True
    return "Connect IBKR", " · ".join(filter(None, ["not connected", detail])), True


def layout(controls=()):
    """The account section: connect and refresh, with ``controls`` (the paper/live switch) at
    the right of the same bar, then the account's value and its margin."""
    config = SESSION.config()
    status = SESSION.status()
    label, text, idle = _connection(status)
    return html.Div([
        heading("ACCOUNT (IBKR)", f"orders go to a paper account only · {config.host}:{config.port} "
                                  f"client {config.client_id}"),
        html.Div(className="sd-bar sd-account-bar", children=[
            html.Button(label, id="ibkr-connect", className="ref-btn sd-btn"),
            html.Button("Refresh IBKR", id="ibkr-refresh", className="ref-btn sd-btn"),
            dcc.ConfirmDialogProvider(
                html.Button("Close Gateway", className="ref-btn sd-btn"), id="ibkr-close-gateway",
                message="Close IB Gateway on the dashboard machine? It logs out of IBKR; "
                        "Connect IBKR starts it again."),
            html.Div(text, id="ibkr-status", role="status", className="sd-note"),
            html.Div(id="ibkr-message", role="status", className="sd-note"),
            *controls,
        ]),
        # ticks only while a connection is up or being made; the snapshot stamp it last drew
        dcc.Interval(id="ibkr-poll", interval=2000, disabled=idle),
        dcc.Store(id="ibkr-drawn", data=status["snapshot"]),
        dcc.Store(id="ibkr-updated"),  # set on every redraw below; POSITIONS and ORDERS follow it
        dcc.Loading(
            html.Div(id="ibkr-summary", children=_summary()),
            custom_spinner=shimmer_loader(image="guy.png"),
            overlay_style={"visibility": "visible"},
            parent_className="dashboard-portfolio-loader",
        ),
    ])


def register_callbacks(app):
    @app.callback(Output("ibkr-connect", "children"), Output("ibkr-status", "children"),
                  Output("ibkr-poll", "disabled"), Output("ibkr-drawn", "data"),
                  Input("ibkr-connect", "n_clicks"), Input("ibkr-close-gateway", "submit_n_clicks"),
                  Input("ibkr-poll", "n_intervals"), State("ibkr-drawn", "data"), prevent_initial_call=True)
    def connection(_connect, _close, _tick, drawn):
        if ctx.triggered_id == "ibkr-close-gateway":
            try:
                SESSION.close_gateway()
            except RuntimeError as exc:
                return "Connect IBKR", html.Span(str(exc), style={"color": LOSS}), True, no_update
        elif ctx.triggered_id == "ibkr-connect":
            if SESSION.state == "connected" or SESSION.state in BUSY:
                SESSION.disconnect()
            else:
                SESSION.connect()
        status = SESSION.status()
        # a new snapshot stamp redraws the tables below; the tick alone never does
        return *_connection(status), status["snapshot"] if status["snapshot"] != drawn else no_update

    @app.callback(Output("ibkr-summary", "children"), Output("ibkr-message", "children"),
                  Output("ibkr-updated", "data"),
                  Input("ibkr-refresh", "n_clicks"), Input("ibkr-drawn", "data"), prevent_initial_call=True)
    def update(_refresh, _drawn):
        if ctx.triggered_id != "ibkr-refresh":
            return _summary(), "", time.time()
        try:
            if SESSION.state == "connected":
                SESSION.refresh()
                message = "Snapshot refreshed."
            else:
                TradeJournal().save_snapshot(fetch_snapshot())
                message = "Snapshot refreshed. Broker connection closed."
        except Exception as exc:
            message = f"Refresh/action failed ({type(exc).__name__}): {exc}. Previous snapshot retained."
        return _summary(), message, time.time()
