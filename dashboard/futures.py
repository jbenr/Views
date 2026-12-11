"""Live Treasury futures quotes on the Market tab, from the Portfolio tab's IBKR connection."""
from __future__ import annotations

import datetime as dt
import re
from zoneinfo import ZoneInfo

import pandas as pd
from dash import Input, Output, dcc, html

from dashboard import markets
from dashboard.portfolio import BUSY_COLOUR, GAIN, LOSS, SESSION
from dashboard.sheet import grid_table, heading
from utils.bonds import bond_label
from utils.formatting import format_tsy_price
from utils.research_app import C0, C1, TEXT

COLUMNS = {"root": "", "contract": "Contract", "bid_size": "Bid sz", "bid": "Bid", "ask": "Ask",
           "ask_size": "Ask sz", "last": "Last", "change": "Chg (32nds)", "volume": "Volume",
           "time": "Tick (ET)"}


def _price(value, tick):
    return "—" if value is None else format_tsy_price(value, is_ticks=False, tick_32nds=tick)


def _size(value):
    return "—" if value is None else f"{value:,.0f}"


def _table(rows):
    records = []
    for r in rows:
        stamp = dt.datetime.fromisoformat(r["time"]).astimezone(ZoneInfo("America/New_York")) if r["time"] else None
        records.append({
            "root": r["root"], "contract": r["contract"], "bid": _price(r["bid"], r["tick"]),
            "ask": _price(r["ask"], r["tick"]), "last": _price(r["last"], r["tick"]),
            "change": "—" if r["change"] is None else f"{r['change'] * 32:+.2f}",
            "bid_size": _size(r["bid_size"]), "ask_size": _size(r["ask_size"]), "volume": _size(r["volume"]),
            "time": f"{stamp:%H:%M:%S}" if stamp else "—", "_change": r["change"],
        })

    def style(column, _value, row):
        if column in ("root", "contract"):
            return {"textAlign": "left", **({"fontWeight": "bold"} if column == "root" else {})}
        if column == "change" and row["_change"]:
            return {"color": GAIN if row["_change"] > 0 else LOSS}
        return None

    return grid_table(pd.DataFrame(records), columns=list(COLUMNS), headers=COLUMNS, cell_style=style)


IMPLIED_COLUMNS = {"group": "", "name": "", "level": "Implied", "chg": "Chg (bps)", "err": "± typical"}
# each tenor's working, left to right: the close that fixes the basis, then the live price through it
WORKING_COLUMNS = {"tenor": "", "contract": "Future", "otr": "On-the-run", "settle": "Settle", "cf": "CF",
                   "otr_close_px": "OTR 3pm px", "basis": "Basis (32nds)", "px": "Live mid", "otr_px": "OTR px",
                   "y": "Yield", "y_close": "3pm yield", "chg": "Chg (bps)"}


def _bloomberg_contract(row):
    """IBKR's lead contract under the Bloomberg ticker the basis is cached by: ZNH7 -> TYH7."""
    found = re.search(r"([FGHJKMNQUVXZ])(\d)$", row["contract"] or "")
    return f"{row['root']}{found.group(1)}{found.group(2)}" if found else None


def _live_price(row):
    """The mid when IBKR shows both sides, else the last trade."""
    if row["bid"] is not None and row["ask"] is not None:
        return (row["bid"] + row["ask"]) / 2
    return row["last"]


def _implied_table(rows):
    """The Market board's yields, curves and flies read off these quotes through each
    contract's basis to its on-the-run issue at the last 3pm close."""
    markets.refresh_implied_if_stale()
    cache = markets.implied_cached()
    if cache is None:
        return [html.Div("Futures-implied yields not loaded yet: click Ref.", className="sd-note")]
    prices = {}
    for r in rows:
        contract, px = _bloomberg_contract(r), _live_price(r)
        if contract and px is not None:
            prices[contract] = px
    lines = markets.implied_board(cache, prices)

    def num(value, fmt):
        # rounded to the shown digits first, and + 0.0, so a tiny negative reads 0.0, not -0.0
        return "—" if value is None else format(round(value, int(fmt[-2])) + 0.0, fmt)

    records = []
    for title, key, fmt in (("YIELDS (%)", "yields", ".3f"), ("CURVES", "curves", ".1f"), ("FLIES", "flies", ".1f")):
        records += [{"group": title if i == 0 else "", "name": r["name"], "level": num(r["level"], fmt),
                     "chg": num(r["chg"], "+.1f"), "err": "—" if r["err"] is None else f"±{r['err']:.1f}",
                     "_chg": r["chg"]} for i, r in enumerate(lines[key])]

    def style(column, _value, row):
        rule = {"borderTop": f"1px solid {TEXT}"} if row["group"] else {}
        if column in ("group", "name"):
            return {"textAlign": "left", "fontWeight": "bold", **rule}
        if column == "chg" and row["_chg"] is not None and round(row["_chg"], 1):
            return {"color": C0 if row["_chg"] < 0 else C1, **rule}
        return rule or None

    return [
        heading("FUTURES-IMPLIED", f"basis at the {lines['close']} 3pm close"),
        grid_table(pd.DataFrame(records), columns=list(IMPLIED_COLUMNS), headers=IMPLIED_COLUMNS, cell_style=style),
        html.Div("On-the-run yields read off the futures, worked below · curves and flies are these yields' "
                 "differences in bps (flies 2 × belly − wings) · Chg against the 3pm close · ± typical: sd of "
                 "the daily error over the last year (each settle through the prior close's basis vs the 3pm "
                 "yield), in bps", className="sd-note", style={"marginTop": 6}),
        html.Div(_working_table(lines), style={"marginTop": 16}),
    ]


def _working_table(lines):
    """Where each implied yield comes from: the basis fixed at the 3pm close, and the live price through it."""
    def px(value):
        # bonds under par: the formatter pads the handle to three digits (099-233)
        return "—" if value is None else format_tsy_price(value, is_ticks=False, tick_32nds=0.125).lstrip("0")

    records = []
    for tenor, leg in lines["legs"].items():
        chg = (leg["y"] - leg["y_close"]) * 100
        records.append({
            "tenor": tenor, "contract": leg["contract"], "otr": bond_label(leg["coupon"], leg["maturity"]),
            "settle": px(leg.get("settle")), "cf": f"{leg['cf']:.4f}", "otr_close_px": px(leg.get("otr_close_px")),
            "basis": f"{leg['basis'] * 32:+.1f}", "px": px(leg["px"]), "otr_px": px(leg["otr_px"]),
            "y": f"{leg['y']:.3f}", "y_close": f"{leg['y_close']:.3f}", "chg": f"{round(chg, 1) + 0.0:+.1f}",
            "_chg": chg,
        })

    def style(column, _value, row):
        if column in ("tenor", "contract", "otr"):
            return {"textAlign": "left", **({"fontWeight": "bold"} if column == "tenor" else {})}
        if column == "chg" and round(row["_chg"], 1):
            return {"color": C0 if row["_chg"] < 0 else C1}
        return None

    close = lines["close"]
    return [
        heading("WHERE THE YIELDS COME FROM", f"basis fixed at the {close} 3pm close"),
        grid_table(pd.DataFrame(records), columns=list(WORKING_COLUMNS), headers=WORKING_COLUMNS, cell_style=style),
        html.Div(f"Basis = OTR 3pm px − Settle × CF, at the {close} close (prices from 3pm on-the-run yields, "
                 "md.index_eod_3pm) · OTR px = Live mid × CF + Basis · Yield = OTR px's yield to maturity · "
                 "Chg = Yield − 3pm yield · CF: the CME conversion factor of the on-the-run issue into the "
                 "future · prices in 32nds · the basis refreshes itself once a newer 3pm close is in the database",
                 className="sd-note", style={"marginTop": 6}),
    ]


def _content():
    if SESSION.state != "connected":
        return [html.Div("Not connected: click Connect IBKR on the Portfolio tab for live futures quotes.",
                         className="sd-note")]
    quotes = SESSION.quotes()
    rows = quotes["rows"]
    notes = []
    if quotes["note"]:
        notes.append(html.Div(quotes["note"], role="status", className="sd-note", style={"color": BUSY_COLOUR}))
    if any(r["delayed"] for r in rows):
        notes.append(html.Div("Delayed quotes: IBKR is not serving this session real-time CBOT data.",
                              className="sd-note", style={"color": BUSY_COLOUR}))
    if not rows:
        return notes or [html.Div("Subscribing to futures quotes…", className="sd-note")]
    return [*notes, _table(rows),
            html.Div("IBKR's lead contract for each future · prices in 32nds · change against the prior settlement",
                     className="sd-note", style={"marginTop": 6}),
            html.Div(_implied_table(rows), style={"marginTop": 20})]


def layout():
    return html.Div([
        html.Div([
            heading("TREASURY FUTURES (IBKR)", "streaming · read-only"),
            html.Span(id="futures-activity", className="sd-futures-activity",
                      title="Waiting for next table refresh", role="img",
                      **{"aria-label": "Quote table refresh indicator"}),
        ], className="sd-futures-heading"),
        html.Div(id="futures-content", children=_content()),
        dcc.Interval(id="futures-poll", interval=1000),
    ], style={"marginBottom": 20})


def register_callbacks(app):
    @app.callback(Output("futures-content", "children"),
                  Input("futures-poll", "n_intervals"),
                  prevent_initial_call=True,
                  running=[
                      (Output("futures-activity", "className"),
                       "sd-futures-activity sd-futures-activity--updating", "sd-futures-activity"),
                      (Output("futures-activity", "title"),
                       "Updating quote table", "Waiting for next table refresh"),
                  ])
    def update(_tick):
        return _content()
