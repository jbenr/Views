"""The positions, signals, trades and orders of the Portfolio tab.

POSITIONS: what IBKR holds -- the truth -- a row per signal whose tickets put it on, and
one for whatever was put on elsewhere: its contracts, since when, its dollars by IBKR's
fills and marks, its DV01, and what the model says of it now. Exit opens a ticket that
closes the signal's holdings.

SIGNALS: one row per signal that is in a trade or calling for one, by its model -- the
model's P&L, size, expected return and nearest exit, and how much of it IBKR holds --
opened for its readings at entry and now, the futures legs that express its package (as
modelled and as whole contracts, beside what IBKR holds of each), and how close it is to
each exit. Where IBKR holds nothing for it, Enter opens an order ticket whose legs go to
IBKR as limit orders, on a paper account only.

TRADES: each signal's round trips as IBKR filled them, flat to flat, each opened for its
story: the tickets (with the model's reading when each was raised), their orders, the fills.

ORDERS: what IBKR is working, every order sent from here grouped by ticket, newest first,
and, folded, IBKR's recent completed orders and every fill it has reported."""
from __future__ import annotations

import datetime as dt

import pandas as pd
from dash import ALL, MATCH, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from dashboard import runner
from dashboard.portfolio import SESSION
from dashboard.sheet import grid_table, heading, kv, kv_range, qty, usd
from execution.grouping import attribute
from execution.journal import TradeJournal
from execution.lifecycle import CLOSED, OPEN, entries, events, leg_pnl, pnl, round_trips
from execution.legging import SLIP_TICKS, pick_lead, thin_hedges
from execution.package import at_mid, executable
from execution.quotes import FUTURES, SPREADS
from execution.ticket import (ROOTS, contract_legs, futures_dv01, package_dv01, spread_orders, yield_covariance,
                              yield_legs)
from oven.engine import LEGACY_RULES, hedgeable
from research.basis_basket import FACE
from research.panel import CATALOG
from utils.basis import load_futures
from utils.formatting import EASTERN, eastern, et, format_tsy_price, parse_tsy_price

# the signals table: a +/- marker, then these; the numbers read right-aligned
SHEET_COLUMNS = ["Signal", "Package", "Entry", "IBKR", "Model bp", "Model $", "DV01 $/bp", "Exp bp", "Days",
                 "Next exit", "Name"]
SHEET_NUMBERS = {"Model bp", "Model $", "DV01 $/bp", "Exp bp", "Days"}
# the positions table (what IBKR holds), each row opened for its contracts
POSITION_COLUMNS = ["Signal", "Contracts", "Opened (ET)", "P&L $", "DV01 $/bp", "Model", "Exit", ""]
HELD_HEADERS = {"contract": "Contract", "quantity": "Qty", "entry": "Entry px", "mark": "Mark", "pnl": "P&L $",
                "dv01": "DV01 $/bp"}
# the trades table: a round trip a row, opened for its story
TRADE_COLUMNS = ["Signal", "Opened (ET)", "Closed (ET)", "Status", "Put on", "P&L $", "Exp $"]
EVENT_HEADERS = {"time": "Time (ET)", "event": "Event", "detail": "Detail"}
# the narrowest each column of those two sheets goes (marker first); a longer cell widens its column (_fit_columns)
BOOK_MIN_PX = [18, 236, 200, 124, 84, 84, 190, 190, 64]
SIGNALS_MIN_PX = [18, 74, 160, 88, 76, 76, 68, 84, 60, 50, 150, 236]
LIFECYCLE_MIN_PX = [18, 236, 124, 124, 190, 200, 84, 76]
# trades opened before this were paper practice, flattened outside the dashboard: the lifecycle starts here
LIFECYCLE_SINCE = "2026-12-11"
READING_HEADERS = {"when": "", "date": "Date", "level": "Level bp", "fair": "Fair bp", "reading": "Residual bp",
                   "threshold": "Threshold", "half_life": "Half-life d", "exp": "Exp bp"}
PNL_HEADERS = {"model": "Model P&L $", "futures": "Futures P&L $", "slip": "Slippage $"}
# a leg as modelled (exact contracts, and the $/bp the package wants on it) beside the whole contracts
# that carry it, and what IBKR holds of that contract for this signal
LEG_HEADERS = {"action": "Side", "quantity": "Qty", "contract": "Contract", "exact": "Model qty", "held": "DV01 $/bp",
               "risk": "Model DV01", "entry": "Entry px", "last": "Last px", "pnl": "P&L $", "ibkr": "At IBKR"}
EXIT_HEADERS = {"rule": "Exit rule", "now": "Now", "exits_at": "Exits at", "progress": "Progress"}
PLAN_HEADERS = {"rule": "Exit rule", "exits_at": "Exits at"}
NEAR_EXIT = 0.75  # an exit rule this far along is flagged
TICKS = {root: tick for root, tick in FUTURES.values()}  # each contract's price tick in 32nds
# IBKR quotes and trades no CBOT inter-commodity spreads (no data, 10092 on depth, orders refused on paper):
# packages are legged, lead first (execution.legging). Flip this on if IBKR ever supports them.
USE_SPREADS = False
CAP_TICKS = 4  # an exit leg's default cap: this many ticks through the far touch
CIX_LIMIT_BP = 0.5  # a package ticket's default CIX limit, bp against you (at most half the expected return)
GAIN, LOSS, WARN = "#27AE60", "#E74C3C", "#D35400"
TOTAL_RULE = {"borderTop": "2px solid #333333", "fontWeight": "bold"}
_dv01_cache: dict[dt.date, tuple[dict, dict]] = {}
_close_cache: dict[tuple, dict] = {}


def _dv01() -> tuple[dict, dict]:
    """The contracts' DV01 and how the tenors' yields move together (execution.ticket), one
    load per day per server process; a failed one is retried next load."""
    today = dt.date.today()
    if today not in _dv01_cache:
        _dv01_cache.clear()
        _dv01_cache[today] = futures_dv01(), yield_covariance()
    return _dv01_cache[today]


def _closes(start: dt.date) -> dict[str, dict[dt.date, float]]:
    """Daily closes per futures contract from `start`; one load per day per start date."""
    key = (dt.date.today(), start)
    if key not in _close_cache:
        _close_cache.clear()
        frame = load_futures(list(ROOTS.values()), start.isoformat())
        _close_cache[key] = {name: dict(zip(group["ts"], group["fut_px"]))
                             for (name,), group in frame.group_by("contract")}
    return _close_cache[key]


def package(row: dict, read: dict) -> dict | None:
    """What the signal holds or wants: side, hedge and the beta that hedge is frozen at, and
    the package's name with and without its side. None when it is flat."""
    state, held = read["state"], read["open_entry"]
    if held is not None:
        side, on = held["direction"], held["entry_date"]
    elif state["fired"] in ("long", "short"):
        side, on = state["fired"], None
    else:
        return None
    strategy, data = state["strategy"], state["data"]
    hedge, beta = None, 0.0
    if getattr(strategy, "setup", {}).get("basis") == "portfolio" and hedgeable(strategy.feature):
        betas = data.filter(data["ts"] <= on) if on is not None else data
        hedge, beta = strategy.feature, float(betas["beta_changes"][-1])
    target = row["target"]
    name = f"{target} {'−' if beta >= 0 else '+'} {abs(beta):.2f}×{hedge}" if hedge else target
    return dict(target=target, side=1 if side == "long" else -1, hedge=hedge, beta=beta,
                package=name, name=f"{side} {name}")


def size(trade: dict, usd_per_bp: float, dv01: dict | None, cov: dict | None, closes: dict, marks: dict) -> None:
    """Add the trade's futures legs and what owning them since entry has made: legs,
    held_dv01, leak, model_pnl, fut_pnl and slip (dollars), or why there are no legs.
    cov is how the tenors' yields move together, which the whole contracts are solved by.
    A leg is marked at its live price in `marks` (by contract) when there is one, else its last close;
    close_px is its close on the model's day, which an entry ticket's CIX is measured from."""
    pack, held = trade["pack"], trade["held"]
    model_day = trade["state"]["data"]["ts"][-1]
    trade.update(legs=None, why=None, held_dv01=None, leak=None, model_pnl=None, fut_pnl=None, slip=None)
    if dv01 is None or cov is None:
        trade["why"] = "Futures DV01 or yield history unavailable: the legs cannot be sized."
        return
    if pack["target"] not in CATALOG or any(t not in ROOTS for t in CATALOG[pack["target"]].legs):
        trade["why"] = "No futures expression for this package."
        return
    legs = contract_legs(yield_legs(pack["target"], pack["side"], pack["hedge"], pack["beta"]), usd_per_bp, dv01,
                         cov)
    for leg in legs:
        history = closes.get(leg["contract"]) or {}
        leg["last_px"] = marks.get(leg["contract"]) or (history[max(history)] if history else None)
        leg["entry_px"] = history.get(held["entry_date"]) if held is not None else None
        leg["close_px"] = history.get(model_day)
        leg["pnl"] = None
        if leg["signed"] is not None and leg["entry_px"] is not None:
            # a price point on one contract is 1% of its face
            leg["pnl"] = leg["signed"] * (leg["last_px"] - leg["entry_px"]) * FACE.get(leg["root"], 100_000) / 100.0
    trade["legs"], trade["held_dv01"] = legs, package_dv01(legs)
    if trade["held_dv01"] is not None:
        trade["leak"] = sum(leg["residual"] for leg in legs)
    if held is not None:
        trade["model_pnl"] = float(held["pnl_bps"]) * usd_per_bp
        if all(leg["pnl"] is not None for leg in legs):
            trade["fut_pnl"] = sum(leg["pnl"] for leg in legs)
            trade["slip"] = trade["fut_pnl"] - trade["model_pnl"]


def _signed(value) -> dict | None:
    """A P&L's ink: green from zero up, red below; none without a number."""
    return None if value is None else {"color": GAIN if value >= 0 else LOSS, "fontWeight": "bold"}


def _cell(text, className: str = "", style: dict | None = None, title: str | None = None) -> html.Span:
    return html.Span(text, className=className, style=style, title=title)


def _legend() -> html.Div:
    """The header row over the positions; its first cell sits over the rows' +/- marker."""
    return html.Div([html.Span(), *[html.Span(label, role="columnheader",
                                              className="sd-num" if label in SHEET_NUMBERS else "")
                                    for label in SHEET_COLUMNS]], className="sd-row-legend")


def _at_ibkr(trade: dict) -> tuple[str, dict | None]:
    """How much of the package IBKR holds for this signal: 'on' (every leg, the package's
    way), 'flat' (nothing), else legs on of the package's ('1/3 legs'), in orange unless on.
    '—' without a snapshot or sized legs."""
    sized = [leg for leg in trade["legs"] or [] if leg["signed"]]
    if trade["ibkr"] is None or not sized:
        return "—", None
    on = sum(1 for leg in sized if trade["ibkr"].get(leg["contract"], 0) * leg["signed"] > 0)
    if on == len(sized):
        return "on", None
    flag = {"color": WARN, "fontWeight": "bold"}
    return ("flat", flag) if not any(trade["ibkr"].values()) else (f"{on}/{len(sized)} legs", flag)


def _flat_at_ibkr(trade: dict) -> bool:
    """IBKR holds nothing for the signal; without a snapshot, as the model has it (not in a trade)."""
    return trade["held"] is None if trade["ibkr"] is None else not any(trade["ibkr"].values())


def _row(trade: dict) -> html.Details:
    """One signal by its model: what it holds and how it stands, opened for its readings, its
    futures legs and, once in a trade, its exits. Where IBKR holds nothing for it there is an
    Enter button; otherwise the model's entry date. Exp bp is the expectation at entry, or for
    a new entry at today's reading."""
    held, rules, pack = trade["held"], trade["rules"], trade["pack"]
    side = "long" if pack["side"] > 0 else "short"
    model_pnl = nearest = None
    if held is not None:
        model_pnl, expected, entry = float(held["pnl_bps"]), held.get("expected_return_bps"), str(held["entry_date"])
        nearest = max(rules, key=lambda r: r["progress"], default=None)
    else:
        expected, entry = trade["live"].get("exp_return"), "—"
    if _flat_at_ibkr(trade):
        late = f": the model entered on {held['entry_date']}" if held is not None else ""
        entry = html.Button("Enter", id={"type": "trade-enter", "signal": trade["id"]}, n_clicks=0,
                            className="ref-btn sd-btn sd-status-btn", title=f"Open the order ticket{late}")
    near = bool(nearest and nearest["progress"] >= NEAR_EXIT)
    at_ibkr, flag = _at_ibkr(trade)
    head = html.Summary(className="sd-row-head", children=[
        _cell(side.upper(), f"sd-pos sd-pos--{side}"),
        _cell(pack["package"], "sd-target", title=pack["package"]),
        _cell(entry),
        _cell(at_ibkr, "", flag, title="how much of the package IBKR holds for this signal"),
        _cell("—" if model_pnl is None else f"{model_pnl:+.1f}", "sd-num", _signed(model_pnl)),
        _cell(usd(trade["fut_pnl"]), "sd-num", _signed(trade["fut_pnl"])),
        _cell("—" if trade["held_dv01"] is None else f"${trade['held_dv01']:,.0f}", "sd-num"),
        _cell(_num(expected, "+.1f"), "sd-num"),
        _cell("—" if held is None else str(held["bars_held"]), "sd-num"),
        _cell(f"{nearest['rule']} · {max(nearest['progress'], 0.0):.0%}" if nearest else _plan_short(trade),
              style={"color": WARN, "fontWeight": "bold"} if near else None),
        _cell(trade["name"], title=trade["name"]),
    ])
    body = html.Div(className="sd-row-body sd-trade-body", children=[
        _block("readings", _specs(trade)),
        html.Div([_block("futures legs", _legs(trade)), *_exit_blocks(trade)], className="sd-trade-stack"),
    ])
    return html.Details([head, body], className="sd-row")


def _total(trades: list[dict]) -> list:
    """The model's open trades' P&L added up, as a row of its own once two or more are open.
    Futures P&L totals only when every open trade has one."""
    open_trades = [t for t in trades if t["held"] is not None]
    if len(open_trades) < 2:
        return []
    pnl = sum(float(t["held"]["pnl_bps"]) for t in open_trades)
    futures = [t["fut_pnl"] for t in open_trades]
    fut = None if None in futures else sum(futures)
    cells = {"Signal": html.Span("Model total"), "Model bp": _cell(f"{pnl:+.1f}", "sd-num", _signed(pnl)),
             "Model $": _cell(usd(fut), "sd-num", _signed(fut))}
    return [html.Div([html.Span(), *[cells[column] if column in cells else html.Span() for column in SHEET_COLUMNS]],
                     className="sd-row-total")]


def _block(title: str, child) -> html.Div:
    """One part of an opened row, under its small label."""
    return html.Div([html.Div(title, className="sd-detail-label"), child], className="sd-trade-block")


def _legs(trade: dict) -> html.Div:
    """The package as futures, one row per leg, and their net: each leg as modelled (its exact
    contracts, and the dollars per bp the package wants on it) beside the whole contracts that
    carry it, once in a trade its prices and P&L since entry, and what IBKR holds of that
    contract for this signal."""
    if trade["legs"] is None:
        return html.Div(trade["why"], className="sd-note")

    def price(leg, key):
        return "—" if leg[key] is None else format_tsy_price(leg[key], is_ticks=False, tick_32nds=TICKS[leg["root"]])

    records = []
    for leg in trade["legs"]:
        priced = leg["dv01"] is not None
        at = (trade["ibkr"] or {}).get(leg["contract"])
        records.append(dict(
            action=leg["action"] or "—", quantity=str(leg["quantity"]) if priced else "—",
            contract=leg["contract"] or f"{leg['root']} (no DV01)",
            exact=f"{abs(leg['exact']):.2f}" if priced else "—", held=usd(leg["held"]), risk=usd(leg["risk"]),
            entry=price(leg, "entry_px"), last=price(leg, "last_px"), pnl=usd(leg["pnl"]),
            ibkr=f"{at:+,.0f}" if at else "—", _action=leg["action"], _pnl=leg["pnl"], _total=False))
    held = [leg["held"] for leg in trade["legs"]]
    records.append(dict(action="Net", quantity="", contract="", exact="", held=usd(None if None in held else sum(held)),
                        risk=usd(sum(leg["risk"] for leg in trade["legs"])), entry="", last="",
                        pnl=usd(trade["fut_pnl"]), ibkr="", _action=None, _pnl=trade["fut_pnl"], _total=True))

    def style(column, _value, record):
        rule = TOTAL_RULE if record["_total"] else {}
        if column == "action" and record["_action"]:
            return {"textAlign": "left", "color": GAIN if record["_action"] == "BUY" else LOSS, "fontWeight": "bold"}
        if column == "pnl" and record["_pnl"] is not None:
            return {"color": GAIN if record["_pnl"] >= 0 else LOSS, "fontWeight": "bold", **rule}
        return {**({"textAlign": "left"} if column in ("action", "contract") else {}), **rule} or None

    # a signal still to enter has no entry price or P&L yet
    columns = [c for c in LEG_HEADERS if trade["held"] is not None or c not in ("entry", "pnl")]
    return grid_table(pd.DataFrame(records), columns=columns, headers=LEG_HEADERS, cell_style=style)


def _plan_short(trade: dict) -> str:
    """The exit plan in one cell: each rule by name, the time stop by its day."""
    parts = [r["exits_at"].replace("day ", "out by day ") if r["rule"].startswith("time") else r["rule"]
             for r in trade.get("plan") or []]
    return " · ".join(parts) or "—"


def _exit_blocks(trade: dict, whose: str = "") -> list:
    """The exits of a signal's trade, opened: how close the model's open trade is to each,
    or, before it has one, the plan an entry at today's reading would carry."""
    if trade is None:
        return []
    if trade["held"] is not None and trade["rules"]:
        return [_block(f"{whose}exits, trade since {trade['held']['entry_date']}", _exits(trade["rules"]))]
    if trade.get("plan"):
        plan = grid_table(pd.DataFrame(trade["plan"]), columns=list(PLAN_HEADERS), headers=PLAN_HEADERS,
                          cell_style=lambda column, _value, _row: {"textAlign": "left"})
        return [_block(f"{whose}exit plan, for an entry at today's reading", plan)]
    return []


def _exits(rules: list[dict]) -> html.Div:
    """Each exit rule of an open trade: where it stands and where it fires."""
    records = [dict(rule=r["rule"], now=r["now"], exits_at=r["exits_at"],
                    progress=f"{max(r['progress'], 0.0):.0%}", _near=r["progress"] >= NEAR_EXIT) for r in rules]

    def style(column, _value, record):
        flag = {"color": WARN, "fontWeight": "bold"} if column in ("rule", "progress") and record["_near"] else {}
        return {**({"textAlign": "left"} if column != "progress" else {}), **flag} or None

    return grid_table(pd.DataFrame(records), columns=list(EXIT_HEADERS), headers=EXIT_HEADERS, cell_style=style)


def _num(value, fmt: str = ".2f", unit: str = "") -> str:
    """A possibly missing or NaN number, else '—'."""
    if value is None or value != value:
        return "—"
    return f"{float(value):{fmt}}{unit}"


def _entry_reading(trade: dict):
    """The reading that put the open trade on, in its entry threshold's units. A book signal
    keeps it with the trade. An oven signal decided at its entry day's close, or at the close
    before for a setup that fills a bar later (every setup saved before fill timing was a
    setting)."""
    state, held = trade["state"], trade["held"]
    setup = getattr(state["strategy"], "setup", None)
    if setup is None:
        return held.get("entry_signal")
    frame = state["signal_frame"]
    days = frame["ts"].to_list()
    if held["entry_date"] not in days:
        return None
    decided = days.index(held["entry_date"]) - (setup.get("fill", LEGACY_RULES["fill"]) == "next")
    return frame["signal"][decided] if decided >= 0 else None


def _specs(trade: dict) -> html.Div:
    """The signal's own numbers, a row for entry (once in a trade) and one for now, so the two
    read across: date, level, fair value, residual beside the threshold it enters past,
    half-life and expected return. In a trade, its P&L as modelled against the futures' below."""
    held, live, state = trade["held"], trade["live"], trade["state"]
    params = state["params"]
    unit = "bp" if params["entry_signal"] == "residual" else "z"  # a signal enters on its residual, or that as a z
    threshold = f"±{float(params['entry_threshold']):g}"
    rows = []
    if held is not None:
        rows.append(dict(when="Entry", date=str(held["entry_date"]), level=_num(held.get("entry_level")),
                         fair=_num(held.get("target_lvl")), reading=_num(_entry_reading(trade), "+.2f"),
                         threshold=threshold, half_life=_num(held.get("entry_half_life"), ".1f"),
                         exp=_num(held.get("expected_return_bps"), "+.1f")))
    rows.append(dict(when="Now", date=str(state["data"]["ts"][-1]), level=_num(live.get("level")),
                     fair=_num(live.get("fair")), reading=_num(live.get("resid") if unit == "bp" else live.get("z"), "+.2f"),
                     threshold=threshold, half_life=_num(live.get("half_life"), ".1f"),
                     exp=_num(live.get("exp_return"), "+.1f")))
    headers = dict(READING_HEADERS, reading=f"Residual {unit}")
    readings = grid_table(pd.DataFrame(rows), columns=list(headers), headers=headers,
                          cell_style=lambda column, _value, _row: {"textAlign": "left"} if column == "when" else None)
    if held is None:
        return readings
    money = dict(model=trade["model_pnl"], futures=trade["fut_pnl"], slip=trade["slip"])
    pnl = grid_table(pd.DataFrame([{k: usd(v) for k, v in money.items()}]), columns=list(PNL_HEADERS),
                     headers=PNL_HEADERS, cell_style=lambda column, _value, _row: _signed(money[column]))
    return html.Div([readings, html.Div(pnl, style={"marginTop": 6})])


def _marks() -> dict:
    """Each futures contract's price from the IBKR stream while it is connected: the mid,
    else the last trade. Keyed by the name the legs use (ZNZ6 streams as TYZ6)."""
    marks = {}
    if SESSION.state == "connected":
        for quote in SESSION.quotes()["rows"]:
            bid, ask, last = quote["bid"], quote["ask"], quote["last"]
            price = (bid + ask) / 2 if bid and ask and bid > 0 and ask > 0 else last
            if price and price > 0:
                marks[quote["root"] + quote["contract"][-2:]] = price
    return marks


def sized(rows: list[dict], usd_per_bp: float, label) -> tuple[list[dict], dict | None, dict, dict]:
    """Every signal in a trade or calling for one, with its futures legs: (trades, the
    contracts' DV01, their closes, their live marks). label(row) names a signal the way
    the rest of the page does."""
    marks, trades = _marks(), []
    for row in rows:
        signal_id = row.get("signal_id") or row["module"]
        try:
            read = runner.analysis(signal_id)
        except RuntimeError:
            continue
        pack = package(row, read)
        if pack is not None:
            try:
                plan = runner.exit_plan(read["state"], read["live"])
            except (KeyError, AttributeError, TypeError):  # a state without what the plan needs
                plan = []
            trades.append(dict(id=signal_id, module=row["module"], name=label(row), pack=pack,
                               held=read["open_entry"], rules=read.get("exits") or [], plan=plan, live=read["live"],
                               state=read["state"]))
    try:  # database asleep: the legs say so, the rest of the page stands
        dv01, cov = _dv01()
        entries = [t["held"]["entry_date"] for t in trades if t["held"] is not None]
        closes = _closes(min(entries, default=dt.date.today()) - dt.timedelta(days=7))
    except Exception:
        dv01, cov, closes = None, None, {}
    for trade in trades:
        size(trade, usd_per_bp, dv01, cov, closes, marks)
    return trades, dv01, closes, marks


def _leg_name(symbol) -> str:
    """An IBKR futures symbol the way the legs name its contract: ZNZ6 is TYZ6, TNZ6 UXYZ6."""
    symbol = str(symbol)
    root = FUTURES.get(symbol[:2], (None,))[0]
    return root + symbol[2:] if root else symbol


def _book() -> dict:
    """The account as IBKR and the journal have it, read once: the latest snapshot (None
    without one), every fill, each ticket by its order ref, what IBKR holds by contract and
    by the signal whose tickets put it on (execution.grouping.attribute: held is {signal, or
    None for trades placed elsewhere: {con_id: signed contracts}}), each contract's name as
    the legs give it, and its mark: the live stream's while IBKR is connected, else IBKR's
    at the snapshot."""
    journal = TradeJournal()
    snapshot = journal.latest_snapshot()
    intents = {r["order_ref"]: r for r in journal.records("intent")}
    if snapshot is None:
        return dict(snapshot=None, fills=[], intents=intents, held={}, names={}, marks={}, journal=journal)
    positions, fills = snapshot.get("positions", []), _fills(journal, snapshot)
    names = {f.get("con_id"): _leg_name(f.get("symbol")) for f in fills} | {
        p["con_id"]: _leg_name(p["symbol"]) for p in positions}
    held = {}
    for con_id, split in attribute(positions, fills, lambda ref: (intents.get(ref) or {}).get("signal_id")).items():
        for owner, quantity in split.items():
            held.setdefault(owner, {})[con_id] = quantity
    live = _marks()
    marks = {p["con_id"]: p.get("current_price") for p in positions}
    marks |= {con_id: live[name] for con_id, name in names.items() if name in live}
    return dict(snapshot=snapshot, fills=fills, intents=intents, held=held, names=names, marks=marks, journal=journal)


def _holdings(book: dict | None = None) -> tuple[dict, str | None]:
    """What IBKR holds by the latest snapshot, split by the signal whose tickets put it on:
    {signal id, or None for trades placed outside the dashboard: {contract: signed
    contracts}}, and the snapshot's time (None without one)."""
    book = book or _book()
    if book["snapshot"] is None:
        return {}, None
    return ({owner: {book["names"].get(con_id, str(con_id)): q for con_id, q in held.items()}
             for owner, held in book["held"].items()}, book["snapshot"].get("as_of"))


def _trips(book: dict) -> list[dict]:
    """Every signal's round trips by its own fills (execution.lifecycle), oldest first."""
    return round_trips(book["fills"], lambda ref: (book["intents"].get(ref) or {}).get("signal_id"), book["held"])


def _root(name: str) -> str:
    """A leg's root from its contract's name: TYZ6 is TY, UXYZ6 UXY."""
    return name[:-2]


def _contracts(quantities: dict) -> str:
    """Contracts by name, signed: 'FVZ6 +17 · TYZ6 −12'."""
    return " · ".join(f"{name} {q:+,.0f}".replace("-", "−") for name, q in sorted(quantities.items())) or "—"


def _model(trade: dict | None, held: dict) -> tuple[str, bool]:
    """What the model says of a signal IBKR holds, and whether that calls for an exit: flat,
    or on the other side of what is held. held is {contract name: signed contracts}."""
    if trade is None:
        return "model flat: exit", True
    side = "long" if trade["pack"]["side"] > 0 else "short"
    by_root = {}
    for contract, quantity in held.items():  # by root: a roll since entry must not hide which way it is held
        by_root[_root(contract)] = by_root.get(_root(contract), 0.0) + quantity
    agree = sum(by_root.get(leg["root"], 0.0) * (leg["signed"] or 0) for leg in trade["legs"] or [])
    if agree < 0:
        return f"model {side}: exit", True
    since = trade["held"]["entry_date"] if trade["held"] is not None else None
    return (f"{side} since {since}" if since else f"calling {side}"), False


def _position_row(owner, held: dict, book: dict, trip: dict | None, trade: dict | None, label: str,
                  dv01: dict | None) -> tuple[html.Details, float | None, float | None]:
    """One signal's holdings at IBKR: its contracts, since when, its dollars by IBKR's fills
    and marks, its DV01 to a parallel move, what the model says, and Exit. Opened for each
    contract. Also its dollars and DV01, for the total."""
    names = {con_id: book["names"].get(con_id, str(con_id)) for con_id in held}
    by_name = {names[con_id]: q for con_id, q in held.items()}
    legs = leg_pnl(trip, book["marks"]) if trip is not None and trip["status"] == OPEN else {}
    bought = entries(trip) if trip is not None else {}
    records, risk = [], 0.0
    for con_id, quantity in sorted(held.items(), key=lambda item: names[item[0]]):
        name, root = names[con_id], _root(names[con_id])
        each = (dv01 or {}).get(root, {}).get("dv01")
        leg_risk = None if each is None else -quantity * each  # long futures lose as yields rise
        risk = None if risk is None or leg_risk is None else risk + leg_risk
        mark = book["marks"].get(con_id)
        entry = (bought.get(con_id) or {}).get("price")
        records.append(dict(contract=name, quantity=f"{quantity:+,.0f}", entry=_price_of(root, entry),
                            mark=_price_of(root, mark), pnl=usd(legs.get(con_id)), dv01=usd(leg_risk),
                            _pnl=legs.get(con_id)))
    money = pnl(trip, book["marks"]) if trip is not None else None
    nearest = max(trade["rules"], key=lambda r: r["progress"], default=None) if (
        trade is not None and trade["held"] is not None) else None
    exit_near = bool(nearest and nearest["progress"] >= NEAR_EXIT)
    exit_text = (f"{nearest['rule']} · {max(nearest['progress'], 0.0):.0%}" if nearest else
                 _plan_short(trade) if trade is not None else "")
    if owner is None:
        model, exit_due, opened, action = "", False, "", ""
        signal = html.Span("outside the dashboard", title="trades placed in TWS, the phone app or elsewhere")
    else:
        model, exit_due = _model(trade, by_name)
        opened = et(trip["opened"]) if trip is not None else "—"
        if trip is not None and trip["status"] != OPEN:
            money = None
            opened = html.Span(opened, title=trip["status"])
        action = html.Button("Exit", id={"type": "trade-exit", "signal": owner}, n_clicks=0,
                             className="ref-btn sd-btn sd-status-btn", title="Open a ticket that closes these")
        signal = label
    head = html.Summary(className="sd-row-head", children=[
        _cell(signal, "sd-target", title=signal if isinstance(signal, str) else None),
        _cell(_contracts(by_name), title=_contracts(by_name)),
        _cell(opened),
        _cell(usd(money), "sd-num", _signed(money)),
        _cell(usd(risk) if held else "—", "sd-num"),
        _cell(model, style={"color": WARN, "fontWeight": "bold"} if exit_due else None, title=model),
        _cell(exit_text, style={"color": WARN, "fontWeight": "bold"} if exit_near else None, title=exit_text),
        _cell(action),
    ])

    def style(column, _value, record):
        if column == "pnl" and record["_pnl"] is not None:
            return {"color": GAIN if record["_pnl"] >= 0 else LOSS, "fontWeight": "bold"}
        return {"textAlign": "left"} if column == "contract" else None

    notes = []
    if trip is not None and trip["status"] != OPEN:
        notes.append(html.Div(f"Its own fills no longer add up to what IBKR holds for it ({trip['status']}): "
                              "dollars are not counted.", className="sd-note", style={"color": WARN}))
    if owner is None:
        notes.append(html.Div("Put on outside the dashboard: close these in TWS.", className="sd-note"))
    table = grid_table(pd.DataFrame(records), columns=list(HELD_HEADERS), headers=HELD_HEADERS, cell_style=style)
    body = html.Div([_block("at IBKR", html.Div([table, *notes])), *_exit_blocks(trade, "the model's ")],
                    className="sd-row-body sd-trade-body")
    return html.Details([head, body], className="sd-row"), money, risk


def _price_of(root: str, value) -> str:
    """A price in 32nds on its root's tick, '—' without one or for a root that is not a Treasury future."""
    return "—" if not value or root not in TICKS else format_tsy_price(value, is_ticks=False, tick_32nds=TICKS[root])


def positions(book: dict, trades: list[dict], trips: list[dict], dv01: dict | None, names: dict) -> list:
    """The POSITIONS section: what IBKR holds, a row per signal whose tickets put it on and
    one for whatever was put on elsewhere, each opened for its contracts; then the total."""
    snapshot = book["snapshot"]
    if snapshot is None:
        return [heading("POSITIONS"), html.Div("No IBKR snapshot yet: connect IBKR for what the account holds.",
                                               className="sd-note")]
    stamp = et(snapshot["as_of"])
    held = {owner: h for owner, h in book["held"].items() if any(h.values())}
    stale = _stale(snapshot["as_of"])
    if not held:
        return [heading("POSITIONS", f"IBKR as of {stamp} ET"), *stale,
                html.Div("IBKR holds nothing.", className="sd-note")]
    model = {t["id"]: t for t in trades}
    latest = {}
    for trip in trips:
        latest[trip["signal"]] = trip  # oldest first: each signal's latest trip wins
    rows, money, risk = [], [], []
    for owner in sorted(held, key=lambda o: (o is None, names.get(o, o or ""))):
        row, dollars, dv = _position_row(owner, held[owner], book, latest.get(owner) if owner else None,
                                         model.get(owner), names.get(owner, owner), dv01)
        rows.append(row)
        if owner is not None:  # what was put on elsewhere has no fills here to count dollars from
            money.append(dollars)
        risk.append(dv)
    total_money = None if not money or None in money else sum(money)
    total_risk = None if None in risk else sum(risk)
    total = html.Div([html.Span(), *[_cell(text, cls, style) for text, cls, style in [
        ("Total", "", None), ("", "", None), ("", "", None), (usd(total_money), "sd-num", _signed(total_money)),
        (usd(total_risk), "sd-num", None), ("", "", None), ("", "", None), ("", "", None)]]], className="sd-row-total")
    marked = "marked from the IBKR stream" if _marks() else f"marked by IBKR at {stamp} ET"
    legend = _position_legend()
    fit = _fit_columns([legend.children, *[[None, *row.children[0].children] for row in rows], total.children],
                       BOOK_MIN_PX)
    return [heading("POSITIONS", f"what IBKR holds, by the signal whose tickets put it on · {marked} · "
                                 "P&L $ from fills, before commissions · DV01 $/bp to a parallel rise in yields"),
            *stale, html.Div([legend, *rows, total], className="sd-sheet sd-book", style=fit)]


def _fit_columns(rows: list[list], minimums: list[int]) -> dict:
    """A sheet's --sd-columns with each column as wide as its longest cell text over `rows`
    (each row's cells in column order, None for one with no text, like a row's +/- marker),
    never narrower than its minimum: no cell is cut short, and the header and every row,
    each its own grid, keep the same columns."""
    longest = [0] * len(minimums)
    for cells in rows:
        for i, cell in enumerate(cells[:len(minimums)]):
            text = getattr(cell, "children", None)
            while text is not None and not isinstance(text, str):  # a cell may wrap its text, or hold a button
                text = getattr(text, "children", None)
            if text:
                longest[i] = max(longest[i], len(text))
    return {"--sd-columns": " ".join(f"max({least}px, calc({n}ch + 20px))" if n else f"{least}px"
                                     for least, n in zip(minimums, longest))}


def _stale(as_of) -> list:
    """A warning while IBKR is not connected: the positions are the last snapshot's, which
    may no longer be what the account holds. Nothing while connected."""
    if SESSION.state == "connected":
        return []
    taken = eastern(as_of)
    hours = (dt.datetime.now(dt.timezone.utc) - taken).total_seconds() / 3600
    age = f"{hours * 60:.0f} minutes" if hours < 1 else f"{hours:.1f} hours" if hours < 48 else f"{hours / 24:.0f} days"
    return [html.Div(f"Not connected: this is IBKR's last snapshot, from {taken:%a %d %b %H:%M} ET "
                     f"({age} ago). Anything closed or opened since is not shown: Connect IBKR for what it holds now.",
                     role="status", className="sd-note", style={"color": WARN, "fontWeight": "bold"})]


def _position_legend() -> html.Div:
    return html.Div([html.Span(), *[html.Span(label, role="columnheader",
                                              className="sd-num" if label in ("P&L $", "DV01 $/bp") else "")
                                    for label in POSITION_COLUMNS]], className="sd-row-legend")


def _reading_text(reading: dict | None) -> str:
    """The model's reading on a ticket, in a line: its side, residual against its entry
    threshold, and expected return."""
    if not reading:
        return ""
    parts = [f"model {reading.get('model', '—')} on {reading.get('asof', '—')}"]
    if reading.get("reading") is not None:
        parts.append(f"{reading['label']} {reading['reading']:+.2f} vs ±{reading['threshold']:g}")
    if reading.get("exp_bps") is not None:
        parts.append(f"expected {reading['exp_bps']:+.1f} bp ({usd(reading['exp_bps'] * reading['usd_per_bp'])})")
    return " · ".join(parts)


def _event_rows(trip: dict, book: dict) -> list[dict]:
    """A round trip's timeline, as table rows: its tickets with the model's reading, their
    orders, and the fills; then how it ended."""
    tickets = {r["id"]: r for r in book["intents"].values()}
    by_intent = {}
    for record in book["journal"].records("orders"):
        by_intent.setdefault(record["intent_id"], []).append(record)
    rows = []
    for event in events(trip, book["intents"].get, lambda intent_id: by_intent.get(intent_id, [])):
        time = et(event["time"], "%Y-%m-%d %H:%M:%S", missing="")
        if event["kind"] == "ticket":
            intent = tickets[event["intent"]["id"]]
            rows.append(dict(time=time, event=f"{intent.get('action', 'enter')} ticket",
                             detail=_reading_text(intent.get("reading"))))
        elif event["kind"] == "order":
            o = event["order"]
            root = o.get("root") or _root(_leg_name(o.get("contract", "")))
            role = f"{o['role']} " if o.get("role") else ""
            rows.append(dict(time=time, event=f"{role}order",
                             detail=f"{o['action']} {int(o['quantity'])} {o['contract']} at "
                                    f"{_price_of(root, o.get('limit'))} · {o.get('status', '')}" + (f" · {o['message']}" if o.get("message") else "")))
        else:
            f = event["fill"]
            name = _leg_name(f.get("symbol"))
            rows.append(dict(time=time, event="fill",
                             detail=f"{f['side']} {qty(f['quantity'])} {f.get('symbol')} at "
                                    f"{_price_of(_root(name), f.get('price'))}"))
    if trip["status"] == CLOSED:
        rows.append(dict(time=et(trip["closed"], "%Y-%m-%d %H:%M:%S"), event="flat", detail="every contract back to zero"))
    elif trip["status"] != OPEN:
        rows.append(dict(time="", event=trip["status"], detail="IBKR no longer holds what its own fills put on"))
    return rows


def lifecycle(book: dict, trips: list[dict], names: dict, usd_per_bp: float) -> list:
    """The TRADES section: every round trip from LIFECYCLE_SINCE, newest first, each opened
    for its story from ticket to flat."""
    shown = [t for t in trips if et(t["opened"], "%Y-%m-%d", missing="") >= LIFECYCLE_SINCE][::-1]
    head = heading("TRADES", f"each signal's trades as IBKR filled them, from flat back to flat, since "
                             f"{LIFECYCLE_SINCE} · newest first · P&L $ from fills, before commissions")
    if not shown:
        return [head, html.Div(f"No trade since {LIFECYCLE_SINCE}: the first Enter that fills starts one.",
                               className="sd-note")]
    out = []
    for trip in shown:
        money = pnl(trip, book["marks"])
        put_on = {book["names"].get(con_id, str(con_id)): e["quantity"] for con_id, e in entries(trip).items()}
        first = next((book["intents"][f.get("order_ref")] for f in trip["fills"]
                      if f.get("order_ref") in book["intents"]), {})
        reading = first.get("reading") or {}
        expected = (reading["exp_bps"] * reading["usd_per_bp"] if reading.get("exp_bps") is not None else None)
        status_style = {"color": WARN, "fontWeight": "bold"} if trip["status"] not in (OPEN, CLOSED) else None
        summary = html.Summary(className="sd-row-head", children=[
            _cell(names.get(trip["signal"], trip["signal"]), "sd-target"),
            _cell(et(trip["opened"])),
            _cell(et(trip["closed"])),
            _cell(trip["status"], style=status_style, title=trip["status"]),
            _cell(_contracts(put_on), title=_contracts(put_on)),
            _cell(usd(money), "sd-num", _signed(money)),
            _cell(usd(expected), "sd-num"),
        ])
        table = grid_table(pd.DataFrame(_event_rows(trip, book)), columns=list(EVENT_HEADERS), headers=EVENT_HEADERS,
                           cell_style=lambda column, _value, _row: {"textAlign": "left"})
        out.append(html.Details([summary, html.Div(_block("story", table), className="sd-row-body sd-trade-body")],
                                className="sd-row"))
    legend = html.Div([html.Span(), *[html.Span(label, role="columnheader",
                                                className="sd-num" if label in ("P&L $", "Exp $") else "")
                                      for label in TRADE_COLUMNS]], className="sd-row-legend")
    fit = _fit_columns([legend.children, *[[None, *row.children[0].children] for row in out]], LIFECYCLE_MIN_PX)
    return [head, html.Div([legend, *out], className="sd-sheet sd-lifecycle", style=fit)]


def content(rows: list[dict], usd_per_bp: float, label) -> list:
    """The Portfolio tab below the account: POSITIONS (what IBKR holds, by signal), SIGNALS
    (what the models hold or call for), and TRADES (each round trip, ticket to flat)."""
    trades, dv01, closes, marks = sized(rows, usd_per_bp, label)
    book = _book()
    holdings, as_of = _holdings(book)
    for trade in trades:
        trade["ibkr"] = None if as_of is None else holdings.get(trade["id"], {})
    names = {row.get("signal_id") or row["module"]: label(row) for row in rows}
    trips = _trips(book)
    return [*positions(book, trades, trips, dv01, names), *signals(trades, closes, marks, as_of, usd_per_bp),
            *lifecycle(book, trips, names, usd_per_bp)]


def signals(trades: list[dict], closes: dict, marks: dict, as_of, usd_per_bp: float) -> list:
    """The SIGNALS section: one row per signal in a trade or calling for one, by its model,
    opened for its details; Enter where IBKR holds nothing for it."""
    if not trades:
        return [heading("SIGNALS"), html.Div("No signal is in a trade or calling for one.", className="sd-note")]
    in_trade = sum(t["held"] is not None for t in trades)
    last_close = max((day for history in closes.values() for day in history), default="—")
    marked = (f"futures marked from IBKR at {dt.datetime.now(EASTERN):%H:%M:%S} ET" if marks
              else f"futures marked at the {last_close} close (connect IBKR, then Refresh IBKR, for live)")
    at = "no IBKR snapshot yet" if as_of is None else f"IBKR as of {et(as_of)} ET"
    legend, rows, total = _legend(), [_row(trade) for trade in trades], _total(trades)
    return [
        heading("SIGNALS", f"what the models hold or call for · {in_trade} in a trade · "
                           f"{len(trades) - in_trade} calling · model P&L from the model's entry · {marked} · "
                           f"{at} · ${usd_per_bp:,.0f} per bp"),
        html.Div([legend, *rows, *total], className="sd-sheet sd-trades",
                 style=_fit_columns([legend.children, *[[None, *row.children[0].children] for row in rows]],
                                    SIGNALS_MIN_PX)),
    ]


# ── the orders ───────────────────────────────────────────────────────────────

SENT_HEADERS = {"sent": "Sent (ET)", "signal": "Signal", "role": "Role", "action": "Side", "quantity": "Qty",
                "contract": "Contract", "limit": "Limit", "book": "Bid / ask at send", "status": "Status",
                "fill": "Avg fill", "message": "IBKR", "order_id": "Order id"}
PACKAGE_LOG_HEADERS = {"since": "Since (ET)", "signal": "Signal", "legs": "Legs", "limit": "CIX limit bp",
                       "cix": "CIX now bp", "status": "Status", "until": "Until (ET)", "cancel": ""}
BROKER_HEADERS = {"signal": "Signal", "action": "Side", "quantity": "Qty", "symbol": "Contract", "status": "Status",
                  "filled": "Filled", "remaining": "Remaining", "avg_fill_price": "Avg fill"}
FILL_HEADERS = {"time": "Time (ET)", "signal": "Signal", "side": "Side", "quantity": "Qty", "symbol": "Contract",
                "price": "Price"}
# over each ticket's first order in the log: wider than the 1px cell rules, so the collapsed border
# shows (a tie goes to the row above), and still marks the group in dark mode, which recolours rules
TICKET_RULE = {"borderTop": "2px solid #AAAAAA"}
TICK_OF = {symbol: tick for symbol, (_root, tick) in FUTURES.items()}  # CBOT symbol -> its tick in 32nds


def _side_style(side) -> dict:
    """A side's ink: buys green, sells red (IBKR writes fills as BOT and SLD)."""
    return {"textAlign": "left", "color": GAIN if side in ("BUY", "BOT") else LOSS, "fontWeight": "bold"}


def _sent_table(records: list[dict], signal: bool, title: str | None = None) -> html.Div:
    """Orders as sent: each leg's limit beside the bid / ask it was sent into, in 32nds. With
    ``signal``, the page's log: records come grouped by ticket (_tickets), each ticket's signal
    and send time on its first row, under a rule."""
    def price(value, record):
        if record.get("kind") == "spread":
            return _spread_price(value)
        return "—" if not value else format_tsy_price(value, is_ticks=False, tick_32nds=TICKS.get(record["root"], 1))

    rows, day = [], None
    for r in records:
        sent = et(r.get("sent"), "%Y-%m-%d %H:%M:%S", missing="")
        first = not signal or r.get("_first", True)
        rows.append({
            # a ticket's later orders show only their time, unless they went on another day
            "sent": sent if first or sent[:10] != day else sent[11:], "signal": r.get("signal", "") if first else "",
            # the lead's other legs were journaled as hedges before 2026-12-11
            "role": "leg" if r.get("role") == "hedge" else r.get("role", ""), "action": r["action"],
            "quantity": str(int(r["quantity"])),
            "contract": r["contract"], "limit": price(r["limit"], r),
            "book": f"{price(r.get('bid'), r)} / {price(r.get('ask'), r)}", "status": r.get("now") or r["status"],
            "fill": price(r.get("avg_fill"), r) if r.get("avg_fill") else "",
            "message": (r.get("message") or "").replace("hedge for lead fill", "leg for lead fill"), "order_id": "—" if r["order_id"] is None else str(r["order_id"]),
            "_rule": signal and first})
        day = sent[:10]

    def style(column, _value, row):
        rule = TICKET_RULE if row["_rule"] else {}
        if column == "action":
            return {**_side_style(row["action"]), **rule}
        left = column in ("sent", "signal", "role", "contract", "status", "message")
        return {**({"textAlign": "left"} if left else {}), **({"fontWeight": "bold"} if column == "signal" else {}),
                **rule} or None

    columns = [c for c in SENT_HEADERS if signal or c != "signal"]
    return grid_table(pd.DataFrame(rows), columns=columns, headers=SENT_HEADERS, cell_style=style, title=title)


def _tickets(submissions: list[dict], label_of: dict) -> list[dict]:
    """Every order sent from here: newest ticket first, each ticket's orders in the order they
    went (the lead before the hedges it set off), its first marked _first. A ticket is one
    signal's flag for one run (TradeJournal.flag), so its lead and every hedge share it."""
    tickets: dict[str, list] = {}
    for submission in submissions:  # the journal's newest first
        tickets.setdefault(submission.get("intent_id") or submission["id"], []).append(submission)
    out = []
    for submissions_of in tickets.values():
        sent = [dict(order, signal=label_of.get(sub["signal_id"], sub["signal_id"]))
                for sub in sorted(submissions_of, key=lambda s: s["created"]) for order in sub["orders"]]
        out += [dict(order, _first=i == 0) for i, order in enumerate(sent)]
    return out


def _broker_price(symbol, value) -> str:
    """A price IBKR reports: in 32nds when it is a Treasury future's on its tick, else as it came."""
    if not value:
        return "—"
    tick = TICK_OF.get(str(symbol)[:2])
    if tick is not None and abs(value * 32 / tick - round(value * 32 / tick)) < 1e-6:
        return format_tsy_price(value, is_ticks=False, tick_32nds=tick)
    return f"{value:,.4f}"


def _broker_table(records: list[dict], headers: dict, title: str) -> html.Div:
    """IBKR's orders or fills, gridded: sides in colour, prices in 32nds."""
    frame = pd.DataFrame([{
        **{column: "" if r.get(column) is None else str(r[column]) for column in headers},
        "quantity": qty(r.get("quantity")), "filled": qty(r.get("filled")), "remaining": qty(r.get("remaining")),
        "avg_fill_price": _broker_price(r.get("symbol"), r.get("avg_fill_price")),
        "price": _broker_price(r.get("symbol"), r.get("price")), "time": et(r.get("time"), "%Y-%m-%d %H:%M:%S", missing=""),
    } for r in records])

    def style(column, value, _row):
        if column in ("action", "side"):
            return _side_style(value)
        return {"textAlign": "left"} if column in ("signal", "symbol", "status", "time") else None

    return grid_table(frame, columns=list(headers), headers=headers, cell_style=style, title=title)


def _fills(journal: TradeJournal, snapshot: dict) -> list[dict]:
    """Every fill IBKR has reported for the snapshot's account, newest first; the journal keeps
    them after they drop out of IBKR's recent history. The snapshot's copy of a fill wins: it
    may carry what an older save did not (its order id)."""
    seen = {}
    for fill in snapshot.get("fills", []) + journal.saved_fills(snapshot["account"]):
        seen.setdefault(fill.get("exec_id") or len(seen), fill)
    return sorted(seen.values(), key=lambda f: str(f.get("time") or ""), reverse=True)


def _now_status(sent: list[dict], snapshot: dict, fills: list[dict]) -> None:
    """Each order sent from here, as IBKR has it by the snapshot: now (filled, partly filled,
    or IBKR's status while it works) and avg_fill, by its order id."""
    done = {}
    for fill in fills:
        if fill.get("order_id"):
            quantity, cost = done.get(fill["order_id"], (0.0, 0.0))
            done[fill["order_id"]] = (quantity + float(fill["quantity"]), cost + float(fill["quantity"]) * fill["price"])
    working = {o.get("order_id"): o for o in snapshot.get("orders", []) if o.get("order_id")}
    for order in sent:
        filled, cost = done.get(order.get("order_id"), (0.0, 0.0))
        if filled:
            order["avg_fill"] = cost / filled
            order["now"] = "Filled" if filled >= order["quantity"] else f"Filled {filled:g} of {order['quantity']:g}"
        elif order.get("order_id") in working:
            order["now"] = working[order["order_id"]].get("status")


def _packages(label_of: dict) -> list:
    """The PACKAGES block: each package worked against its CIX, newest first, with its CIX now
    while it works here, and Cancel while it is still working."""
    packages = SESSION.packages() if SESSION.account else TradeJournal().records("package")
    if not packages:
        return []
    records = []
    for p in packages[:20]:
        working = p["status"] == "working"
        records.append(dict(
            since=et(p.get("since"), "%Y-%m-%d %H:%M:%S"), signal=label_of.get(p["signal_id"], p["signal_id"]),
            legs=" · ".join(f"{leg['action']} {leg['quantity']} {leg['contract']}" for leg in p["legs"]),
            limit=f"{p['limit_bp']:+.2f}", cix=_num(p.get("sent_cix") if p["status"] == "sent" else p.get("cix"), "+.2f"),
            status=p["status"], until=et(p.get("until"), "%H:%M"),
            cancel=html.Button("Cancel", id={"type": "package-cancel", "key": p["key"]}, n_clicks=0,
                               className="ref-btn sd-btn sd-status-btn") if working else ""))

    def style(column, _value, record):
        if column == "status":
            return {"textAlign": "left", "fontWeight": "bold",
                    "color": WARN if record["status"] == "working" else GAIN if record["status"] == "sent" else None}
        return {"textAlign": "left"} if column in ("since", "signal", "legs") else None

    return [html.Div(grid_table(pd.DataFrame(records), columns=list(PACKAGE_LOG_HEADERS), headers=PACKAGE_LOG_HEADERS,
                                cell_style=style, title="packages"), className="sd-orders-log")]


def orders(rows: list[dict], label) -> list:
    """The ORDERS section: what IBKR is working, every order sent from here, newest ticket
    first, and, folded, IBKR's recent completed orders and every fill. A broker record names
    the signal whose ticket sent it (by its order ref); '—' is an order placed elsewhere."""
    label_of = {row.get("signal_id") or row["module"]: label(row) for row in rows}
    journal = TradeJournal()
    refs = {r["order_ref"]: r["signal_id"] for r in journal.records("intent")}

    def named(records):
        return [dict(r, signal=label_of.get(refs.get(r.get("order_ref")), refs.get(r.get("order_ref"))) or "—")
                for r in records]

    snapshot = journal.latest_snapshot()
    sent = _tickets(journal.records("orders"), label_of)
    if snapshot is not None:
        _now_status(sent, snapshot, _fills(journal, snapshot))
    out = [heading("ORDERS", "working at IBKR, then every order sent from here, newest ticket first · bid and ask "
                             "are IBKR's book the instant each leg was sent · prices in 32nds")]
    if snapshot is None:
        out.append(html.Div("No IBKR snapshot yet: connect IBKR for its working orders and fills.",
                            className="sd-note"))
    else:
        stamp = et(snapshot["as_of"])
        working = named(snapshot.get("orders", []))
        out.append(html.Div(_broker_table(working, BROKER_HEADERS, f"working at IBKR · {stamp} ET") if working else
                            html.Div(f"Nothing working at IBKR (as of {stamp} ET).", className="sd-note")))
    out += _packages(label_of)
    out.append(html.Div(_sent_table(sent, signal=True, title="sent from here") if sent else
                        html.Div("Nothing sent from here yet.", className="sd-note"), className="sd-orders-log"))
    if snapshot is not None:
        completed, fills = named(snapshot.get("completed_orders", [])), named(_fills(journal, snapshot))
        out.append(html.Details([
            html.Summary(["IBKR HISTORY", html.Span(f"{len(completed)} recent completed orders · {len(fills)} fills",
                                                    className="sd-h-note")]),
            html.Div([
                _broker_table(completed, BROKER_HEADERS, "completed orders, recent") if completed else
                html.Div("No recently completed orders.", className="sd-note"),
                _broker_table(fills, FILL_HEADERS, "fills, newest first") if fills else
                html.Div("No fills reported.", className="sd-note"),
            ], className="sd-fold-body"),
        ], className="sd-fold"))
    return out


# ── the order ticket ─────────────────────────────────────────────────────────

TICKET_HEADERS = {"action": "Side", "contract": "Contract", "quantity": "Qty", "limit": "Limit (lead) · cap (legs)",
                  "bid": "Bid", "ask": "Ask", "dv01": "DV01 $/bp"}
PACKAGE_HEADERS = {"action": "Side", "contract": "Contract", "quantity": "Qty", "bid": "Bid", "ask": "Ask",
                   "close": "Model close", "dv01": "DV01 $/bp"}
HIDDEN, SHOWN = {"display": "none"}, {"display": "flex"}


def order_layout() -> html.Div:
    """The order ticket: hidden until an Enter click asks for one."""
    return html.Div([
        dcc.Store(id="order-ticket"),
        dcc.Store(id="order-request"),  # {signal, clicks}, written only by a real Enter click (register_callbacks)
        dcc.Interval(id="order-tick", interval=1000, disabled=True),  # a package ticket's CIX, kept live while open
        # shown while the ticket is being built (the enter callback's `running`)
        html.Div(id="order-loading", className="sd-modal", style=HIDDEN, children=html.Div([
            html.Div("Building the order ticket…", className="sd-note", role="status"),
        ], className="sd-modal-box sd-loading-box")),
        html.Div(id="order-modal", className="sd-modal", style=HIDDEN, children=html.Div([
            html.Div(id="order-body"),
            html.Div(className="sd-bar", children=[
                html.Button("Submit to IBKR", id="order-submit", className="ref-btn sd-btn", disabled=True),
                html.Button("Close", id="order-close", className="ref-btn sd-btn"),
            ]),
            html.Div(id="order-result", role="status"),
        ], className="sd-modal-box")),
    ])


def _price(value, root) -> str:
    """A futures price in 32nds on the contract's tick; '—' when there is none."""
    return "—" if not value or value <= 0 else format_tsy_price(value, is_ticks=False, tick_32nds=TICKS[root])


def _spread_price(value) -> str:
    """A spread price in signed 32nds (the spreads table's units); '—' when there is none."""
    return "—" if value is None else f"{value * 32:+.3f}"


def _parse(leg: dict, text):
    """A typed limit as a decimal price: 32nds like 110-16+ (or decimal) for a future,
    signed 32nds for a spread."""
    if leg.get("kind") != "spread":
        return parse_tsy_price(text)
    try:
        value = float(str(text or "").strip())
    except ValueError:
        return None
    return value / 32 if value == value else None


def _format(leg: dict, value) -> str:
    return _spread_price(value) if leg.get("kind") == "spread" else _price(value, leg["root"])


def _parts(leg: dict) -> list:
    """Each root this order trades and its signed contracts per unit of the order."""
    return leg["parts"] if leg.get("kind") == "spread" else [(leg["root"], 1 if leg["action"] == "BUY" else -1)]


def _ticket_stats(ticket: dict, quantities: list, limits: list) -> tuple[list[str], html.Div]:
    """What the ticket as typed would put on: each order's DV01, and for the package its
    DV01 against the target, contracts, what the limits pay over mid, and the signal's
    expected return at this size. Unreadable quantities or limits count as missing. A
    spread's cost vs mid is unknown until its price convention is confirmed by a fill."""
    roots = ticket["roots"]
    net, shown, cost = {root: 0 for root in roots}, [], 0.0
    for leg, quantity, text in zip(ticket["legs"], quantities, limits):
        quantity = int(quantity) if quantity and quantity > 0 else 0
        held = 0.0
        for root, per in _parts(leg):
            net[root] += per * quantity
            dv01 = roots[root]["dv01"]
            held = None if held is None or dv01 is None else held - per * quantity * dv01
        shown.append(usd(held))
        limit, side = _parse(leg, text), 1 if leg["action"] == "BUY" else -1
        if cost is not None and leg.get("kind") != "spread" and leg["bid"] and leg["ask"] and limit:
            cost += side * (limit - (leg["bid"] + leg["ask"]) / 2) * quantity * FACE.get(leg["root"], 100_000) / 100
        else:
            cost = None  # one leg without a market or a limit leaves the total unknown
    contracts = sum(abs(n) for n in net.values())
    if ticket.get("action") == "exit":
        return shown, kv_range([
            kv("contracts", str(contracts), "closing what IBKR holds for the signal"),
            kv("cost vs mid", usd(cost) if cost is not None else "—"),
        ])
    rows = [dict(weight=info["weight"], held=-net[root] * info["dv01"]) for root, info in roots.items()]
    dv01 = package_dv01(rows)
    size = abs(dv01) if dv01 else None
    expected = ticket.get("exp_bps")
    stats = kv_range([
        kv("package DV01", usd(dv01), f"$/bp · target ${ticket['target']:,.0f}"),
        kv("contracts", str(contracts)),
        kv("cost vs mid", usd(cost) if cost is not None else "—",
           f"{cost / size:+.2f} bp" if cost is not None and size else ""),
        kv("expected return", _num(expected, "+.1f", " bp"),
           usd(expected * size) if expected is not None and size else ""),
    ])
    return shown, stats


def _orders(sized: list[dict]) -> tuple[list[dict], str]:
    """The ticket's orders for the sized legs: whole exchange-listed spreads where they
    fit (spread_orders picks them to leave the least DV01 legged), the rest as outright
    futures. Each order carries its bid and ask from the IBKR stream, or, where the stream
    is on another month than the leg, no prices and that month as `streamed`; also a note
    when spreads were not tried or a month does not match."""
    signed = {leg["root"]: leg["signed"] for leg in sized}
    months = {leg["contract"][-2:] for leg in sized}
    listing, note = {}, ""
    if USE_SPREADS and SESSION.state == "connected" and len(months) == 1 and len(sized) > 1:
        try:
            listing = SESSION.spread_listing(months.pop())
        except Exception as exc:
            note = f"Spreads not tried ({type(exc).__name__}: {exc}): every leg goes outright."
    spreads, left = spread_orders(signed, {leg["root"]: leg["dv01"] for leg in sized},
                                  {name: (*SPREADS[name], info["front_ratio"], info["back_ratio"])
                                   for name, info in listing.items()})
    book = SESSION.spread_book([listing[s["name"]]["contract"] for s in spreads]) if spreads else {}
    orders = [dict(s, kind="spread", contract=listing[s["name"]]["contract"], tick=listing[s["name"]]["tick"],
                   **{k: (book.get(listing[s["name"]]["contract"]) or {}).get(k) for k in ("bid", "ask")})
              for s in spreads]
    quotes = {q["root"]: q for q in SESSION.quotes()["rows"]} if SESSION.state == "connected" else {}
    for leg in sized:
        if not left[leg["root"]]:
            continue
        quote, streamed = quotes.get(leg["root"]) or {}, None
        if quote and quote["contract"][-2:] != leg["contract"][-2:]:
            streamed = quote["contract"]
            # orders go on the streamed contract: a ticket on another month must not go
            note = (f"{note} " if note else "") + (
                f"IBKR streams {quote['contract']} for {leg['root']}, but the legs are sized on {leg['contract']}: "
                "no prices, and Submit stays off until the two agree (around a roll, Refresh IBKR or Ref the "
                "futures data).")
            quote = {}
        bid, ask, bid_size, ask_size = [value if value and value > 0 else None for value in (
            quote.get("bid"), quote.get("ask"), quote.get("bid_size"), quote.get("ask_size"))]
        orders.append(dict(root=leg["root"], contract=leg["contract"], action="BUY" if left[leg["root"]] > 0 else "SELL",
                           quantity=abs(left[leg["root"]]), bid=bid, ask=ask, bid_size=bid_size, ask_size=ask_size,
                           streamed=streamed))
    return orders, note


def _start(order: dict, lead: bool):
    """Where a row's price starts: the lead rests at the near touch (the bid to buy); a
    hedge's cap sits CAP_TICKS through the far touch, the worst it may pay once the lead fills."""
    if lead:
        return order["bid"] if order["action"] == "BUY" else order["ask"]
    touch = order["ask"] if order["action"] == "BUY" else order["bid"]
    if touch is None:
        return None
    tick = TICKS[order["root"]] / 32.0
    return touch + CAP_TICKS * tick if order["action"] == "BUY" else touch - CAP_TICKS * tick


def _legging_notes(legs: list[dict], quantities: list, lead: int) -> list:
    """Which leg leads, and each hedge too big for the size showing at its touch."""
    sized = [dict(leg, quantity=int(q or 0)) for leg, q in zip(legs, quantities)]
    notes = [html.Div(f"Lead: {legs[lead]['contract']} rests at its limit. "
                      + ("The others go out only as it fills, in proportion, as marketable limits "
                         f"{SLIP_TICKS} ticks through the far touch and never past their cap."
                         if len(legs) > 1 else ""), className="sd-note")]
    notes += [html.Div(f"Thin: {warning}.", className="sd-note", style={"color": WARN})
              for warning in thin_hedges(sized, lead)]
    return notes


def _ticket(trade: dict, usd_per_bp: float) -> tuple[list, dict]:
    """The ticket's body for one trade, and what the callbacks need of it (its orders,
    roots, lead, target and expected return). The lead -- the leg hardest to fill, or the
    one picked -- starts at its near touch; each hedge's cap a few ticks through its far
    touch. ‹ › step a tick at a time."""
    sized = [leg for leg in trade["legs"] or [] if leg["signed"]]
    orders, note = _orders(sized)
    by_contract = {leg["contract"]: leg for leg in sized}
    legs = [dict(root=o["root"], contract=o["contract"], action=o["action"], quantity=o["quantity"],
                 signed=o["quantity"] if o["action"] == "BUY" else -o["quantity"],
                 close=by_contract[o["contract"]].get("close_px"), multiplier=FACE.get(o["root"], 100_000) / 100.0,
                 tick=TICKS[o["root"]] / 32.0, weight=by_contract[o["contract"]]["weight"],
                 dv01=by_contract[o["contract"]]["dv01"], bid=o["bid"], ask=o["ask"], streamed=o.get("streamed"))
            for o in orders if o.get("kind") != "spread"]
    expected = trade["live"].get("exp_return")
    asof = str(trade["state"]["data"]["ts"][-1])
    ticket = dict(kind="package", signal_id=trade["id"], module=trade["module"], asof=asof, legs=legs,
                  blocked=any(leg["streamed"] for leg in legs), target=usd_per_bp, exp_bps=expected, action="enter",
                  reading=_reading(trade["state"], trade["live"], trade["held"], usd_per_bp))
    title = trade["name"].upper()
    if not legs:
        return [heading(title, trade["pack"]["name"]),
                html.Div(trade["why"] or "No legs to send.", className="sd-note")], ticket
    limit = CIX_LIMIT_BP if not expected or expected <= 0 else round(min(CIX_LIMIT_BP, expected / 2), 2)
    missing = [leg["contract"] for leg in legs if leg["close"] is None]
    if missing:
        note = (f"{note} " if note else "") + f"No {asof} close for {', '.join(missing)}: no CIX to work against."
        ticket["blocked"] = True
    records = [dict(action=leg["action"], contract=leg["contract"],
                    quantity=dcc.Input(id={"type": "order-qty", "leg": i}, type="number", min=1, step=1, debounce=True,
                                       value=leg["quantity"], className="sd-qty"),
                    bid=_price(leg["bid"], leg["root"]), ask=_price(leg["ask"], leg["root"]),
                    close=_price(leg["close"], leg["root"]), dv01=html.Span("", id={"type": "order-dv01", "leg": i}))
               for i, leg in enumerate(legs)]

    def style(column, _value, record):
        if column == "action":
            return {"textAlign": "left", "color": GAIN if record["action"] == "BUY" else LOSS, "fontWeight": "bold"}
        return {"textAlign": "left"} if column == "contract" else None

    dv01s, stats, notes = _package_stats(ticket, [leg["quantity"] for leg in legs], limit)
    for record, dv01 in zip(records, dv01s):
        record["dv01"].children = dv01
    if SESSION.can_trade():
        where = html.Div(
            f"Submit works the package on paper account {SESSION.account}: the dashboard watches the CIX and, the "
            "moment it is at or inside the limit, sends every leg at once as a day limit at its far touch, with as "
            f"many ticks of slack (up to {SLIP_TICKS}) as still keep the package inside the limit. Until then nothing "
            "goes; it works until it fills, you cancel it under ORDERS, or 5pm ET. The CIX is what entering now "
            f"rather than at the {asof} close the signal read costs, in bp of the package: positive is against you.",
            className="sd-note", style={"marginTop": 6})
    else:
        where = html.Div("Orders are only sent to a connected paper account: connect IBKR on a paper port first.",
                         className="sd-note", style={"marginTop": 6, "color": WARN})
    return [heading(title, f"{trade['pack']['name']} · package ticket"),
            grid_table(pd.DataFrame(records), columns=list(PACKAGE_HEADERS), headers=PACKAGE_HEADERS, cell_style=style),
            html.Div([html.Span("CIX limit, bp against you", className="sd-detail-label"),
                      dcc.Input(id={"type": "order-cix", "n": 0}, type="number", step=0.01, value=limit, debounce=True,
                                className="sd-qty")], className="sd-lead"),
            html.Div([html.Div(note, className="sd-note", style={"color": WARN})] if note else notes,
                     id="order-legging", style={"marginTop": 6}),
            html.Div(stats, id="order-stats", style={"marginTop": 8}), where], ticket


def _package_legs(ticket: dict, quantities: list) -> list[dict]:
    """The ticket's legs at the quantities as typed (an unreadable one counts as none),
    priced at the IBKR stream's bid and ask now when it streams that month."""
    quotes = {q["root"]: q for q in SESSION.quotes()["rows"]} if SESSION.state == "connected" else {}
    out = []
    for leg, quantity in zip(ticket["legs"], quantities):
        quantity = int(quantity) if quantity and quantity > 0 else 0
        quote = quotes.get(leg["root"])
        bid, ask = leg["bid"], leg["ask"]
        if quote and quote["contract"][-2:] == leg["contract"][-2:]:
            bid, ask = [v if v and v > 0 else None for v in (quote["bid"], quote["ask"])]
        out.append(dict(leg, quantity=quantity, signed=quantity if leg["action"] == "BUY" else -quantity,
                        bid=bid, ask=ask))
    return out


def _package_dv01(legs: list[dict]) -> float | None:
    """Dollars per bp of the package the legs carry (execution.ticket.package_dv01)."""
    return package_dv01([dict(weight=leg["weight"], held=-leg["signed"] * leg["dv01"]) for leg in legs])


def _package_stats(ticket: dict, quantities: list, limit) -> tuple[list[str], html.Div, list]:
    """Each leg's DV01, and the package's CIX now (every leg at its far touch, and at mid),
    its limit, the edge left after paying it, and its DV01; and any warning."""
    legs = _package_legs(ticket, quantities)
    dv01 = _package_dv01(legs)
    now, middle = (executable(legs, dv01), at_mid(legs, dv01)) if dv01 else (None, None)
    expected = ticket.get("exp_bps")
    try:
        limit = float(limit)
    except (TypeError, ValueError):
        limit = None
    inside = now is not None and limit is not None and now <= limit
    stats = kv_range([
        kv("CIX now", _num(now, "+.2f", " bp"), "every leg at its far touch: what sending now costs vs the close"),
        kv("CIX at mid", _num(middle, "+.2f", " bp")),
        kv("limit", _num(limit, "+.2f", " bp"), "inside: the legs would go now" if inside else
           "outside: the package waits" if now is not None and limit is not None else ""),
        kv("edge left", _num(None if now is None or expected is None else expected - now, "+.2f", " bp"),
           f"expected {_num(expected, '+.1f', ' bp')} less the CIX now"),
        kv("package DV01", usd(dv01), f"$/bp · target ${ticket['target']:,.0f}"),
        kv("contracts", str(sum(abs(leg["signed"]) for leg in legs))),
    ])
    notes = [html.Div(f"No quote for {', '.join(leg['contract'] for leg in legs if leg['bid'] is None or leg['ask'] is None)}"
                      ": the CIX needs every leg's bid and ask.", className="sd-note", style={"color": WARN})] if (
        any(leg["bid"] is None or leg["ask"] is None for leg in legs)) else []
    return [usd(-leg["signed"] * leg["dv01"]) for leg in legs], stats, notes


def _reading(state: dict, live: dict | None, held: dict | None, usd_per_bp: float) -> dict:
    """The model's reading for a ticket's record: its side (in a trade, calling one, or flat),
    the day, its residual (or z) against its entry threshold, and its expected return."""
    live, params = live or {}, state["params"]
    unit = "bp" if params["entry_signal"] == "residual" else "z"
    value = live.get("resid") if unit == "bp" else live.get("z")
    model = held["direction"] if held is not None else state["fired"]
    return dict(model=model, asof=str(state["data"]["ts"][-1]), label=f"residual ({unit})",
                reading=None if value is None or value != value else float(value),
                threshold=float(params["entry_threshold"]),
                exp_bps=None if live.get("exp_return") is None else float(live["exp_return"]), usd_per_bp=usd_per_bp)


def _exit_ticket(signal_id: str, module: str, name: str, held: dict, usd_per_bp: float) -> tuple[list, dict]:
    """A ticket that closes what IBKR holds for a signal (held: {contract name: signed
    contracts}), legged like an entry. Every contract must be the month IBKR streams for its
    root, as orders go on the streamed contract: one that is not is closed in TWS instead."""
    try:
        read = runner.analysis(signal_id)
        reading = _reading(read["state"], read["live"], read["open_entry"], usd_per_bp)
        asof = reading["asof"]
    except (RuntimeError, KeyError):  # a signal no longer promoted, or one that cannot be read
        reading, asof = None, str(dt.date.today())
    quotes = {q["root"]: q for q in SESSION.quotes()["rows"]} if SESSION.state == "connected" else {}
    try:
        dv01 = _dv01()[0]
    except Exception:
        dv01 = {}
    orders, why = [], None
    for contract, quantity in sorted(held.items()):
        root = _root(contract)
        if root not in TICKS:
            why = f"{contract} is not a Treasury future this dashboard trades: close it in TWS."
            break
        quote = quotes.get(root)
        if quote and quote["contract"][-2:] != contract[-2:]:
            why = (f"IBKR streams {quote['contract']} for {root} but the signal holds {contract}: orders would go on "
                   "the streamed month, so close it in TWS.")
            break
        quote = quote or {}
        bid, ask, bid_size, ask_size = [value if value and value > 0 else None for value in (
            quote.get("bid"), quote.get("ask"), quote.get("bid_size"), quote.get("ask_size"))]
        orders.append(dict(root=root, contract=contract, action="SELL" if quantity > 0 else "BUY",
                           quantity=int(abs(quantity)), bid=bid, ask=ask, bid_size=bid_size, ask_size=ask_size))
    if why:
        orders = []
    ticket = dict(signal_id=signal_id, module=module, asof=asof, action="exit", reading=reading, target=usd_per_bp,
                  roots={o["root"]: dict(weight=None, dv01=(dv01.get(o["root"]) or {}).get("dv01")) for o in orders})
    where = None
    if SESSION.can_trade():
        where = ("Submit works the exit on paper account {account} like an entry: the lead goes now as a day limit, "
                 "each hedge only as the lead fills, so a lead that never fills leaves everything still on. Keep the "
                 "dashboard connected while the lead works. Type a price in 32nds (110-16+) or decimal; ‹ › move one "
                 "tick.")
    return _ticket_view(name.upper(), f"exit · close {_contracts(held)}", orders, None, ticket,
                        why or "IBKR holds nothing for this signal.", where)


def _ticket_view(title: str, subtitle: str, orders: list[dict], note: str | None, ticket: dict, why: str | None,
                 where: str | None) -> tuple[list, dict]:
    """The ticket's body for its orders, and the ticket the callbacks need (with its legs and
    lead added). where is how Submit works, {account} filled in; None when orders cannot go."""
    spreads = any(order.get("kind") == "spread" for order in orders)
    lead = None if spreads or not orders else pick_lead(orders)
    legs, records = [], []
    for i, order in enumerate(orders):
        spread = order.get("kind") == "spread"
        start = (order["ask"] if order["action"] == "BUY" else order["bid"]) if spread else _start(order, i == lead)
        records.append(dict(
            action=order["action"], contract=order["contract"], bid=_format(order, order["bid"]),
            ask=_format(order, order["ask"]), dv01=html.Span("", id={"type": "order-dv01", "leg": i}),
            quantity=dcc.Input(id={"type": "order-qty", "leg": i}, type="number", min=1, step=1, debounce=True,
                               value=order["quantity"], className="sd-qty"),
            limit=html.Div([
                html.Button("‹", id={"type": "order-down", "leg": i}, n_clicks=0, title="down one tick"),
                dcc.Input(id={"type": "order-limit", "leg": i}, type="text", debounce=True, className="sd-limit",
                          value=_format(order, start) if start is not None else "",
                          placeholder="+12.500" if spread else "110-16+"),
                html.Button("›", id={"type": "order-up", "leg": i}, n_clicks=0, title="up one tick"),
            ], className="sd-stepper")))
        legs.append({k: v for k, v in order.items() if k != "quantity"})

    def style(column, _value, record):
        if column == "action":
            return {"textAlign": "left", "color": GAIN if record["action"] == "BUY" else LOSS, "fontWeight": "bold"}
        return {"textAlign": "left"} if column == "contract" else None

    ticket = dict(ticket, legs=legs, lead=lead)
    if not legs:
        return [heading(title, subtitle), html.Div(why or "No legs to send.", className="sd-note")], ticket
    if where:
        where = html.Div(where.format(account=SESSION.account), className="sd-note", style={"marginTop": 6})
    else:
        where = html.Div("Orders are only sent to a connected paper account: connect IBKR on a paper port first.",
                         className="sd-note", style={"marginTop": 6, "color": WARN})
    if note:
        where = html.Div([html.Div(note, className="sd-note", style={"color": WARN}), where])
    dv01s, stats = _ticket_stats(ticket, [order["quantity"] for order in orders],
                                 [record["limit"].children[1].value for record in records])
    for record, dv01 in zip(records, dv01s):
        record["dv01"].children = dv01
    picker = [] if lead is None else [html.Div([
        html.Span("Lead leg", className="sd-detail-label"),
        dcc.RadioItems(id="order-lead", value=lead, inline=True, className="sd-lead-pick",
                       options=[{"label": order["contract"], "value": i} for i, order in enumerate(orders)]),
    ], className="sd-lead")]
    notes = [] if lead is None else _legging_notes(legs, [order["quantity"] for order in orders], lead)
    return [heading(title, f"{subtitle} · order ticket"), *picker,
            grid_table(pd.DataFrame(records), columns=list(TICKET_HEADERS), headers=TICKET_HEADERS, cell_style=style),
            html.Div(notes, id="order-legging", style={"marginTop": 6}),
            html.Div(stats, id="order-stats", style={"marginTop": 8}), where], ticket


def _contingent_result(sent: list[dict]) -> list:
    """What a contingent submission did: the lead working (or refused), the hedges waiting on it."""
    lead, hedges = sent[0], sent[1:]
    if lead["status"] not in ("PreSubmitted", "Submitted", "Filled"):
        text = (f"IBKR did not accept the lead {lead['contract']}"
                f"{': ' + lead['message'] if lead['message'] else ''}. No other leg was sent, so nothing is on. ")
        colour = LOSS
    else:
        text = (f"Lead {lead['action']} {int(lead['quantity'])} {lead['contract']} is {lead['status'].lower()}. "
                + (f"{', '.join(h['contract'] for h in hedges)} go out as it fills, in proportion. " if hedges else ""))
        colour = GAIN
    return [html.Div(text + "Each order is under ORDERS on the Portfolio tab as it goes, with IBKR's working "
                     "orders.", className="sd-note", style={"color": colour, "margin": "8px 0 4px"}),
            _sent_table(sent, signal=False)]


def _send_package(ticket: dict, quantities: list, cix_limit) -> list:
    """Hand the package to the session to work against its CIX; what it is doing, in a line."""
    try:
        limit = float(cix_limit)
    except (TypeError, ValueError):
        raise ValueError("the CIX limit must be a number of bp") from None
    legs = _package_legs(ticket, quantities)
    if any(leg["quantity"] <= 0 for leg in legs):
        raise ValueError("every leg needs a whole number of contracts above zero")
    dv01 = _package_dv01(legs)
    if not dv01:
        raise ValueError("the package has no DV01 to measure its CIX in")
    journal = TradeJournal()
    intent = journal.flag(ticket["signal_id"], ticket["module"], ticket["asof"], action="enter",
                          reading=ticket.get("reading"))
    keep = ("root", "contract", "action", "quantity", "signed", "close", "multiplier", "tick")
    plan = SESSION.submit_package([{k: leg[k] for k in keep} for leg in legs], limit, dv01, f"views:{intent}",
                                  intent, ticket["signal_id"])
    now = executable(legs, dv01)
    return [html.Div(f"Working the package against CIX {limit:+.2f} bp (now {_num(now, '+.2f', ' bp')}): every leg goes "
                     "together the moment it is inside. It is under ORDERS, PACKAGES, where you can cancel it; it "
                     f"stops at {et(plan['until'], '%H:%M')} ET.", className="sd-note",
                     style={"color": GAIN, "margin": "8px 0 4px"})]


def register_callbacks(app, rows, usd_per_bp: float, label) -> None:
    """rows() is the registry's signals now; usd_per_bp and label as in content()."""

    # A redrawn positions table (every account redraw re-marks it) makes new Enter buttons, which fire
    # with no click behind them. Only a real click becomes a request, in the browser, so the
    # ticket's loading box below shows for nothing else.
    app.clientside_callback(
        """function(_enters, _exits) {
            const hit = dash_clientside.callback_context.triggered.find((t) => t.value);
            if (!hit) { return dash_clientside.no_update; }
            const id = JSON.parse(hit.prop_id.slice(0, hit.prop_id.lastIndexOf('.')));
            return {signal: id.signal, clicks: hit.value, action: id.type === 'trade-exit' ? 'exit' : 'enter'};
        }""",
        Output("order-request", "data"), Input({"type": "trade-enter", "signal": ALL}, "n_clicks"),
        Input({"type": "trade-exit", "signal": ALL}, "n_clicks"), prevent_initial_call=True,
    )

    @app.callback(Output("order-modal", "style"), Output("order-body", "children"), Output("order-ticket", "data"),
                  Output("order-result", "children"), Output("order-submit", "disabled"),
                  Output("order-tick", "disabled"), Input("order-request", "data"),
                  running=[(Output("order-loading", "style"), SHOWN, HIDDEN)], prevent_initial_call=True)
    def show(request):
        if request.get("action") == "exit":
            row = next((r for r in rows() if (r.get("signal_id") or r["module"]) == request["signal"]), None)
            held = _holdings()[0].get(request["signal"]) or {}
            body, ticket = _exit_ticket(request["signal"], row["module"] if row else request["signal"],
                                        label(row) if row else request["signal"], held, usd_per_bp)
            return SHOWN, body, ticket, "", not (ticket["legs"] and SESSION.can_trade()), True
        trade = next((t for t in sized(rows(), usd_per_bp, label)[0] if t["id"] == request["signal"]), None)
        if trade is None:
            raise PreventUpdate
        body, ticket = _ticket(trade, usd_per_bp)
        blocked = not (ticket["legs"] and SESSION.can_trade()) or bool(ticket.get("blocked"))
        return SHOWN, body, ticket, "", blocked, not ticket["legs"]

    @app.callback(Output("order-modal", "style", allow_duplicate=True),
                  Output("order-ticket", "data", allow_duplicate=True),
                  Output("order-result", "children", allow_duplicate=True),
                  Output("order-submit", "disabled", allow_duplicate=True),
                  Output("order-tick", "disabled", allow_duplicate=True),
                  Input("order-close", "n_clicks"), prevent_initial_call=True)
    def close(clicks):
        if not clicks:
            raise PreventUpdate
        return HIDDEN, None, "", True, True

    @app.callback(Output("orders-content", "children"), Input("ibkr-updated", "data"), prevent_initial_call=True)
    def reorders(_updated):
        """The ORDERS section follows every redraw of the account (a refresh, a new snapshot)."""
        return orders(rows(), label)

    @app.callback(Output("orders-content", "children", allow_duplicate=True),
                  Input({"type": "package-cancel", "key": ALL}, "n_clicks"), prevent_initial_call=True)
    def cancel(clicks):
        """Stop working a package; redrawn Cancel buttons fire with no click behind them."""
        if not ctx.triggered_id or not ctx.triggered[0]["value"]:
            raise PreventUpdate
        SESSION.cancel_package(ctx.triggered_id["key"])
        return orders(rows(), label)

    @app.callback(Output({"type": "order-limit", "leg": MATCH}, "value"),
                  Input({"type": "order-down", "leg": MATCH}, "n_clicks"),
                  Input({"type": "order-up", "leg": MATCH}, "n_clicks"),
                  State({"type": "order-limit", "leg": MATCH}, "value"), State("order-ticket", "data"),
                  prevent_initial_call=True)
    def step(_down, _up, text, ticket):
        """‹ and › move a leg's limit one of its contract's ticks; an unreadable limit
        starts again from the far touch."""
        trigger = ctx.triggered_id
        if not ticket or not ctx.triggered[0]["value"]:
            return no_update
        leg = ticket["legs"][trigger["leg"]]
        start = _parse(leg, text)
        if start is None:
            start = leg["ask"] if leg["action"] == "BUY" else leg["bid"]
        if start is None:
            return no_update
        tick = leg["tick"] if leg.get("kind") == "spread" else TICKS[leg["root"]] / 32.0
        moved = round(start / tick) * tick + (tick if trigger["type"] == "order-up" else -tick)
        return _format(leg, moved)

    @app.callback(Output({"type": "order-dv01", "leg": ALL}, "children"), Output("order-stats", "children"),
                  Output("order-legging", "children"),
                  Input({"type": "order-qty", "leg": ALL}, "value"),
                  Input({"type": "order-limit", "leg": ALL}, "value"),
                  Input({"type": "order-cix", "n": ALL}, "value"), Input("order-tick", "n_intervals"),
                  State("order-ticket", "data"), prevent_initial_call=True)
    def restat(quantities, limits, cix_limits, _tick, ticket):
        """The legs' and package's numbers, and the warnings, follow the quantities and limits
        as typed; a package ticket's CIX also follows the stream, every tick."""
        if not ticket or len(quantities) != len(ticket["legs"]):
            raise PreventUpdate  # (a bare no_update is refused for the per-leg output)
        if ticket.get("kind") == "package":
            if ticket.get("blocked"):
                raise PreventUpdate  # its warning stands as the ticket drew it
            return _package_stats(ticket, quantities, (cix_limits or [None])[0])
        lead = ticket.get("lead")
        notes = [] if lead is None else _legging_notes(ticket["legs"], quantities, lead)
        return *_ticket_stats(ticket, quantities, limits), notes

    @app.callback(Output({"type": "order-limit", "leg": ALL}, "value", allow_duplicate=True),
                  Output("order-ticket", "data", allow_duplicate=True),
                  Input("order-lead", "value"), State("order-ticket", "data"), prevent_initial_call=True)
    def relead(lead, ticket):
        """A new lead: it starts at its near touch, every other leg's cap through its far touch."""
        if not ticket or lead is None or lead == ticket.get("lead"):
            raise PreventUpdate  # the ticket opening sets its own lead; a bare no_update is refused per leg
        starts = [_start(leg, i == lead) for i, leg in enumerate(ticket["legs"])]
        return ([_format(leg, s) if s is not None else "" for leg, s in zip(ticket["legs"], starts)],
                dict(ticket, lead=lead))

    @app.callback(Output("order-result", "children", allow_duplicate=True),
                  Output("order-submit", "disabled", allow_duplicate=True),
                  Output("orders-content", "children", allow_duplicate=True),
                  Input("order-submit", "n_clicks"), State("order-ticket", "data"),
                  State({"type": "order-qty", "leg": ALL}, "value"),
                  State({"type": "order-limit", "leg": ALL}, "value"), State({"type": "order-cix", "n": ALL}, "value"),
                  prevent_initial_call=True)
    def send(clicks, ticket, quantities, limits, cix_limits):
        """Send the ticket as typed; the ORDERS section below redraws with it."""
        if not clicks or not ticket:
            raise PreventUpdate
        try:
            if ticket.get("blocked"):
                raise ValueError("IBKR streams another month than the legs are sized on, or a leg has no close to "
                                 "measure the CIX from")
            if ticket.get("kind") == "package":
                return _send_package(ticket, quantities, (cix_limits or [None])[0]), True, orders(rows(), label)
            prices = [_parse(leg, text) for leg, text in zip(ticket["legs"], limits)]
            if None in quantities or None in prices or len(quantities) != len(ticket["legs"]):
                raise ValueError("every row needs a quantity and a limit price (32nds like 110-16+ for a future, "
                                 "signed 32nds like +12.500 for a spread)")
            legs = [dict(kind="spread", contract=leg["contract"], name=leg["name"], action=leg["action"],
                         quantity=quantity, limit=price) if leg.get("kind") == "spread" else
                    dict(root=leg["root"], action=leg["action"], quantity=quantity, limit=price)
                    for leg, quantity, price in zip(ticket["legs"], quantities, prices)]
            journal = TradeJournal()
            intent = journal.flag(ticket["signal_id"], ticket["module"], ticket["asof"],
                                  action=ticket.get("action", "enter"), reading=ticket.get("reading"))
            lead = ticket.get("lead")
            if lead is not None:
                # the tag ties orders and fills back to the signal; hedges are journaled as they go
                sent = SESSION.submit_contingent(
                    legs[lead], [dict(leg, cap=leg.pop("limit")) for i, leg in enumerate(legs) if i != lead],
                    f"views:{intent}", intent, ticket["signal_id"])
                journal.save_orders(intent, ticket["signal_id"], [r for r in sent if r["status"] != "Waiting for lead"])
                return _contingent_result(sent), True, orders(rows(), label)
            sent = SESSION.submit(legs, f"views:{intent}")
            journal.save_orders(intent, ticket["signal_id"], sent)
        except Exception as exc:
            return html.Div(f"Not sent ({type(exc).__name__}): {exc}", className="sd-note",
                            style={"color": LOSS, "marginTop": 8}), False, no_update
        went = [r for r in sent if r["order_id"] is not None]
        refused = [r for r in went if r["status"] not in ("PreSubmitted", "Submitted", "Filled")]
        if refused or len(went) < len(sent):
            text = (f"IBKR did not accept {', '.join(r['contract'] for r in refused) or 'every order'}"
                    f"{': ' + refused[0]['message'] if refused and refused[0]['message'] else ''}. "
                    f"{len(sent) - len(went)} outright orders were held back, so nothing is half on. "
                    if len(went) < len(sent) else
                    f"IBKR did not accept {', '.join(r['contract'] for r in refused)}: see the table. ")
            colour = LOSS
        else:
            text, colour = f"Sent {len(went)} limit orders to {SESSION.account}, one per row. ", GAIN
        return [html.Div(text + "Every row is under ORDERS on the Portfolio tab, with IBKR's working orders.",
                         className="sd-note", style={"color": colour, "margin": "8px 0 4px"}),
                _sent_table(sent, signal=False)], True, orders(rows(), label)
