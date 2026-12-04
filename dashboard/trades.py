"""The positions and orders of the Portfolio tab.

POSITIONS: one row per signal that is in a trade or calling for one -- what it holds, how
many of its legs IBKR holds, its P&L, size, expected return and nearest exit -- opened for
its readings at entry and now, the futures legs that express its package (as modelled and
as whole contracts, beside what IBKR holds of each), and how close it is to each exit. A
last row holds whatever else IBKR holds. A signal calling for a trade has an Enter button:
it opens an order ticket whose legs go to IBKR as limit orders, on a paper account only.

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
from execution.legging import SLIP_TICKS, pick_lead, thin_hedges
from execution.quotes import FUTURES, SPREADS
from execution.ticket import (ROOTS, contract_legs, futures_dv01, package_dv01, spread_orders, yield_covariance,
                              yield_legs)
from oven.engine import LEGACY_RULES, hedgeable
from research.basis_basket import FACE
from research.panel import CATALOG
from utils.basis import load_futures
from utils.formatting import format_tsy_price, parse_tsy_price

# the positions table: a +/- marker, then these; the numbers read right-aligned
SHEET_COLUMNS = ["Position", "Package", "Entry", "At IBKR", "P&L bp", "P&L $", "DV01 $/bp", "Exp bp", "Days",
                 "Next exit", "Signal"]
SHEET_NUMBERS = {"At IBKR", "P&L bp", "P&L $", "DV01 $/bp", "Exp bp", "Days"}
SPEC_HEADERS = {"spec": "", "entry": "Entry", "now": "Now"}
# a leg as modelled (exact contracts, and the $/bp the package wants on it) beside the whole contracts
# that carry it, and what IBKR holds of that contract for this signal
LEG_HEADERS = {"action": "Side", "quantity": "Qty", "contract": "Contract", "exact": "Model qty", "held": "DV01 $/bp",
               "risk": "Model DV01", "entry": "Entry px", "last": "Last px", "pnl": "P&L $", "ibkr": "At IBKR"}
OTHER_HEADERS = {"contract": "Contract", "quantity": "Qty", "source": "Put on by"}
EXIT_HEADERS = {"rule": "Exit rule", "now": "Now", "exits_at": "Exits at", "progress": "Progress"}
NEAR_EXIT = 0.75  # an exit rule this far along is flagged
TICKS = {root: tick for root, tick in FUTURES.values()}  # each contract's price tick in 32nds
# IBKR quotes and trades no CBOT inter-commodity spreads (no data, 10092 on depth, orders refused on paper):
# packages are legged, lead first (execution.legging). Flip this on if IBKR ever supports them.
USE_SPREADS = False
CAP_TICKS = 4  # a hedge's default cap: this many ticks through the far touch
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
    A leg is marked at its live price in `marks` (by contract) when there is one, else its last close."""
    pack, held = trade["pack"], trade["held"]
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
    """How many of the package's legs IBKR holds for this signal, the way the package has them
    ('1/3'), in orange where that is not what the signal says: an open trade short of legs, or
    a signal to enter that already has some on. '—' without a snapshot or sized legs."""
    sized = [leg for leg in trade["legs"] or [] if leg["signed"]]
    if trade["ibkr"] is None or not sized:
        return "—", None
    on = sum(1 for leg in sized if trade["ibkr"].get(leg["contract"], 0) * leg["signed"] > 0)
    expected = len(sized) if trade["held"] is not None else 0
    return f"{on}/{len(sized)}", None if on == expected else {"color": WARN, "fontWeight": "bold"}


def _row(trade: dict) -> html.Details:
    """One signal: what it holds and how it stands, opened for its readings, its futures legs
    and, once in a trade, its exits. One calling for a trade has an Enter button where an
    open one has its entry date. Exp bp is the expectation at entry, or for a new entry at
    today's reading."""
    held, rules, pack = trade["held"], trade["rules"], trade["pack"]
    side = "long" if pack["side"] > 0 else "short"
    pnl = nearest = None
    if held is not None:
        pnl, expected, entry = float(held["pnl_bps"]), held.get("expected_return_bps"), str(held["entry_date"])
        nearest = max(rules, key=lambda r: r["progress"], default=None)
    else:
        expected = trade["live"].get("exp_return")
        entry = html.Button("Enter", id={"type": "trade-enter", "signal": trade["id"]}, n_clicks=0,
                            className="ref-btn sd-btn sd-status-btn", title="Open the order ticket")
    near = bool(nearest and nearest["progress"] >= NEAR_EXIT)
    at_ibkr, flag = _at_ibkr(trade)
    head = html.Summary(className="sd-row-head", children=[
        _cell(side.upper(), f"sd-pos sd-pos--{side}"),
        _cell(pack["package"], "sd-target", title=pack["package"]),
        _cell(entry),
        _cell(at_ibkr, "sd-num", flag, title="legs IBKR holds for this signal, of the package's legs"),
        _cell("—" if pnl is None else f"{pnl:+.1f}", "sd-num", _signed(pnl)),
        _cell(usd(trade["fut_pnl"]), "sd-num", _signed(trade["fut_pnl"])),
        _cell("—" if trade["held_dv01"] is None else f"${trade['held_dv01']:,.0f}", "sd-num"),
        _cell(_num(expected, "+.1f"), "sd-num"),
        _cell("—" if held is None else str(held["bars_held"]), "sd-num"),
        _cell(f"{nearest['rule']} · {max(nearest['progress'], 0.0):.0%}" if nearest else "—",
              style={"color": WARN, "fontWeight": "bold"} if near else None),
        _cell(trade["name"], title=trade["name"]),
    ])
    body = html.Div(className="sd-row-body sd-trade-body", children=[
        _block("readings", _specs(trade)),
        html.Div([_block("futures legs", _legs(trade)),
                  *([_block("exits", _exits(rules))] if held is not None and rules else [])],
                 className="sd-trade-stack"),
    ])
    return html.Details([head, body], className="sd-row")


def _total(trades: list[dict]) -> list:
    """The open trades' P&L added up, as a row of its own once two or more are open. Futures
    P&L totals only when every open trade has one."""
    open_trades = [t for t in trades if t["held"] is not None]
    if len(open_trades) < 2:
        return []
    pnl = sum(float(t["held"]["pnl_bps"]) for t in open_trades)
    futures = [t["fut_pnl"] for t in open_trades]
    fut = None if None in futures else sum(futures)
    cells = {"Position": html.Span("Total"), "P&L bp": _cell(f"{pnl:+.1f}", "sd-num", _signed(pnl)),
             "P&L $": _cell(usd(fut), "sd-num", _signed(fut))}
    return [html.Div([html.Span(), *[cells[column] if column in cells else html.Span() for column in SHEET_COLUMNS]],
                     className="sd-row-total")]


def _other(holdings: dict, trades: list[dict], names: dict) -> list:
    """What else IBKR holds, as one row opened for its contracts: trades placed outside the
    dashboard, and the contracts of a signal with no row above (flat now) or outside its legs.
    names maps a signal id to the name the page gives it."""
    legs = {t["id"]: {leg["contract"] for leg in t["legs"] or []} for t in trades}

    def contracts(quantity) -> str:  # a live account can hold more than futures, some in fractions
        return f"{quantity:+,.0f}" if quantity.is_integer() else f"{quantity:+,g}"

    records = sorted((dict(contract=contract, quantity=contracts(quantity),
                           source=names.get(owner, owner) if owner else "outside the dashboard")
                      for owner, held in holdings.items() for contract, quantity in held.items()
                      if contract not in legs.get(owner, ())), key=lambda r: (r["source"], r["contract"]))
    if not records:
        return []
    sources = ", ".join(dict.fromkeys(r["source"] for r in records))
    head = html.Summary(className="sd-row-head", children=[
        _cell("—", "sd-pos sd-pos--quiet"), _cell("Other at IBKR", "sd-target"),
        *[_cell("") for _ in SHEET_COLUMNS[2:-1]], _cell(sources, title=sources)])
    table = grid_table(pd.DataFrame(records), columns=list(OTHER_HEADERS), headers=OTHER_HEADERS,
                       cell_style=lambda column, _value, _row: None if column == "quantity" else {"textAlign": "left"})
    return [html.Details([head, html.Div(_block("at IBKR", table), className="sd-row-body sd-trade-body")],
                         className="sd-row")]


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
    """The signal's own numbers, at entry and now: date, level, residual against its entry
    threshold, fair value, half-life and expected return, and its P&L as modelled against the
    futures'. A signal only calling for a trade has no entry column."""
    held, live, state = trade["held"], trade["live"], trade["state"]
    params = state["params"]
    unit = "bp" if params["entry_signal"] == "residual" else "z"  # a signal enters on its residual, or that as a z
    reading, threshold = f"residual ({unit})", f"entry threshold ({unit})"
    now = {"date": str(state["data"]["ts"][-1]), "level (bp)": _num(live.get("level")),
           reading: _num(live.get("resid") if unit == "bp" else live.get("z"), "+.2f"),
           threshold: f"±{float(params['entry_threshold']):g}",
           "fair value (bp)": _num(live.get("fair")), "half-life (days)": _num(live.get("half_life"), ".1f"),
           "expected return (bp)": _num(live.get("exp_return"), "+.1f")}
    entry = {}
    if held is not None:
        entry = {"date": str(held["entry_date"]), "level (bp)": _num(held.get("entry_level")),
                 reading: _num(_entry_reading(trade), "+.2f"), threshold: now[threshold],
                 "fair value (bp)": _num(held.get("target_lvl")),
                 "half-life (days)": _num(held.get("entry_half_life"), ".1f"),
                 "expected return (bp)": _num(held.get("expected_return_bps"), "+.1f")}
        now.update({"P&L model ($)": usd(trade["model_pnl"]), "P&L futures ($)": usd(trade["fut_pnl"]),
                    "slippage ($)": usd(trade["slip"])})
    records = [dict(spec=spec, entry=entry.get(spec, ""), now=value) for spec, value in now.items()]
    signed = {"P&L model ($)": trade["model_pnl"], "P&L futures ($)": trade["fut_pnl"], "slippage ($)": trade["slip"]}

    def style(column, _value, record):
        if column == "spec":
            return {"textAlign": "left"}
        if column == "now" and signed.get(record["spec"]) is not None:
            return {"color": GAIN if signed[record["spec"]] >= 0 else LOSS, "fontWeight": "bold"}
        return None

    columns = ["spec", "entry", "now"] if held is not None else ["spec", "now"]
    return grid_table(pd.DataFrame(records), columns=columns, headers=SPEC_HEADERS, cell_style=style)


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
            trades.append(dict(id=signal_id, module=row["module"], name=label(row), pack=pack,
                               held=read["open_entry"], rules=read.get("exits") or [], live=read["live"],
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


def _holdings() -> tuple[dict, str | None]:
    """What IBKR holds by the latest snapshot, split by the signal whose tickets put it on
    (execution.grouping.attribute): {signal id, or None for trades placed outside the
    dashboard: {contract: signed contracts}}, and the snapshot's time (None without one)."""
    journal = TradeJournal()
    snapshot = journal.latest_snapshot()
    if snapshot is None:
        return {}, None
    owners = {r["order_ref"]: r["signal_id"] for r in journal.records("intent")}
    positions, fills = snapshot.get("positions", []), _fills(journal, snapshot)
    symbols = {f.get("con_id"): f.get("symbol") for f in fills} | {p["con_id"]: p["symbol"] for p in positions}
    out = {}
    for con_id, split in attribute(positions, fills, owners.get).items():
        for owner, quantity in split.items():
            out.setdefault(owner, {})[_leg_name(symbols.get(con_id, con_id))] = quantity
    return out, snapshot.get("as_of")


def content(rows: list[dict], usd_per_bp: float, label) -> list:
    """The POSITIONS section: one row per signal in a trade or calling for one, opened for its
    details, then a row for whatever else IBKR holds."""
    trades, _dv01s, closes, marks = sized(rows, usd_per_bp, label)
    holdings, as_of = _holdings()
    for trade in trades:
        trade["ibkr"] = None if as_of is None else holdings.get(trade["id"], {})
    other = _other(holdings, trades, {row.get("signal_id") or row["module"]: label(row) for row in rows})
    if not trades and not other:
        return [heading("POSITIONS"),
                html.Div("No signal is in a trade or calling for one, and IBKR holds nothing.", className="sd-note")]
    in_trade = sum(t["held"] is not None for t in trades)
    last_close = max((day for history in closes.values() for day in history), default="—")
    marked = (f"futures marked from IBKR at {dt.datetime.now():%H:%M:%S}" if marks
              else f"futures marked at the {last_close} close (connect IBKR, then Refresh IBKR, for live)")
    at = "no IBKR snapshot yet" if as_of is None else f"IBKR as of {str(as_of)[:16].replace('T', ' ')} UTC"
    return [
        heading("POSITIONS", f"{in_trade} open · {len(trades) - in_trade} to enter · {marked} · {at} · "
                             f"${usd_per_bp:,.0f} per bp"),
        html.Div([_legend(), *[_row(trade) for trade in trades], *other, *_total(trades)],
                 className="sd-sheet sd-trades"),
    ]


# ── the orders ───────────────────────────────────────────────────────────────

SENT_HEADERS = {"sent": "Sent (UTC)", "signal": "Signal", "role": "Role", "action": "Side", "quantity": "Qty",
                "contract": "Contract", "limit": "Limit", "book": "Bid / ask at send", "status": "Status at send",
                "message": "IBKR", "order_id": "Order id"}
BROKER_HEADERS = {"signal": "Signal", "action": "Side", "quantity": "Qty", "symbol": "Contract", "status": "Status",
                  "filled": "Filled", "remaining": "Remaining", "avg_fill_price": "Avg fill"}
FILL_HEADERS = {"time": "Time (UTC)", "signal": "Signal", "side": "Side", "quantity": "Qty", "symbol": "Contract",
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
        sent = (r.get("sent") or "")[:19].replace("T", " ")
        first = not signal or r.get("_first", True)
        rows.append({
            # a ticket's later orders show only their time, unless they went on another day
            "sent": sent if first or sent[:10] != day else sent[11:], "signal": r.get("signal", "") if first else "",
            "role": r.get("role", ""), "action": r["action"], "quantity": str(int(r["quantity"])),
            "contract": r["contract"], "limit": price(r["limit"], r),
            "book": f"{price(r.get('bid'), r)} / {price(r.get('ask'), r)}", "status": r["status"],
            "message": r.get("message") or "", "order_id": "—" if r["order_id"] is None else str(r["order_id"]),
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
        "price": _broker_price(r.get("symbol"), r.get("price")), "time": str(r.get("time") or "")[:19],
    } for r in records])

    def style(column, value, _row):
        if column in ("action", "side"):
            return _side_style(value)
        return {"textAlign": "left"} if column in ("signal", "symbol", "status", "time") else None

    return grid_table(frame, columns=list(headers), headers=headers, cell_style=style, title=title)


def _fills(journal: TradeJournal, snapshot: dict) -> list[dict]:
    """Every fill IBKR has reported for the snapshot's account, newest first; the journal keeps
    them after they drop out of IBKR's recent history."""
    seen = {}
    for fill in journal.saved_fills(snapshot["account"]) + snapshot.get("fills", []):
        seen.setdefault(fill.get("exec_id") or len(seen), fill)
    return sorted(seen.values(), key=lambda f: str(f.get("time") or ""), reverse=True)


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
    out = [heading("ORDERS", "working at IBKR, then every order sent from here, newest ticket first · bid and ask "
                             "are IBKR's book the instant each leg was sent · prices in 32nds")]
    if snapshot is None:
        out.append(html.Div("No IBKR snapshot yet: connect IBKR for its working orders and fills.",
                            className="sd-note"))
    else:
        stamp = str(snapshot["as_of"])[:16].replace("T", " ")
        working = named(snapshot.get("orders", []))
        out.append(html.Div(_broker_table(working, BROKER_HEADERS, f"working at IBKR · {stamp} UTC") if working else
                            html.Div(f"Nothing working at IBKR (as of {stamp} UTC).", className="sd-note")))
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

TICKET_HEADERS = {"action": "Side", "contract": "Contract", "quantity": "Qty", "limit": "Limit (lead) · cap (hedge)",
                  "bid": "Bid", "ask": "Ask", "dv01": "DV01 $/bp"}
HIDDEN, SHOWN = {"display": "none"}, {"display": "flex"}


def order_layout() -> html.Div:
    """The order ticket: hidden until an Enter click asks for one."""
    return html.Div([
        dcc.Store(id="order-ticket"),
        dcc.Store(id="order-request"),  # {signal, clicks}, written only by a real Enter click (register_callbacks)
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
            held -= per * quantity * roots[root]["dv01"]
        shown.append(usd(held))
        limit, side = _parse(leg, text), 1 if leg["action"] == "BUY" else -1
        if cost is not None and leg.get("kind") != "spread" and leg["bid"] and leg["ask"] and limit:
            cost += side * (limit - (leg["bid"] + leg["ask"]) / 2) * quantity * FACE.get(leg["root"], 100_000) / 100
        else:
            cost = None  # one leg without a market or a limit leaves the total unknown
    rows = [dict(weight=info["weight"], held=-net[root] * info["dv01"]) for root, info in roots.items()]
    contracts = sum(abs(n) for n in net.values())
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
    futures. Each order carries its bid and ask; also a note when spreads were not tried."""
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
        quote = quotes.get(leg["root"]) or {}
        if quote and quote["contract"][-2:] != leg["contract"][-2:]:
            quote = {}  # the stream is on another month than the one the legs are sized on
        bid, ask, bid_size, ask_size = [value if value and value > 0 else None for value in (
            quote.get("bid"), quote.get("ask"), quote.get("bid_size"), quote.get("ask_size"))]
        orders.append(dict(root=leg["root"], contract=leg["contract"], action="BUY" if left[leg["root"]] > 0 else "SELL",
                           quantity=abs(left[leg["root"]]), bid=bid, ask=ask, bid_size=bid_size, ask_size=ask_size))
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

    pack = trade["pack"]
    ticket = dict(signal_id=trade["id"], module=trade["module"], asof=str(trade["state"]["data"]["ts"][-1]),
                  legs=legs, roots={leg["root"]: dict(weight=leg["weight"], dv01=leg["dv01"]) for leg in sized},
                  lead=lead, target=usd_per_bp, exp_bps=trade["live"].get("exp_return"))
    if not legs:
        return [heading(trade["name"].upper(), pack["name"]),
                html.Div(trade["why"] or "No legs to send.", className="sd-note")], ticket
    if SESSION.can_trade():
        where = html.Div(f"Submit works the package on paper account {SESSION.account} as one lead and its hedges: "
                         "the lead goes now as a day limit; each hedge only as the lead fills, its share of each fill, "
                         "so a lead that never fills leaves nothing on. Keep the dashboard connected while the lead "
                         "works; if it restarts, it sends any hedges owed when it reconnects. Type a price in 32nds "
                         "(110-16+) or decimal; ‹ › move one tick. Cost vs mid is at the lead's limit and the hedges' "
                         "caps, the worst case; expected return is the signal's for a new entry, at this DV01.",
                         className="sd-note", style={"marginTop": 6})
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
    return [heading(trade["name"].upper(), f"{pack['name']} · order ticket"), *picker,
            grid_table(pd.DataFrame(records), columns=list(TICKET_HEADERS), headers=TICKET_HEADERS, cell_style=style),
            html.Div(notes, id="order-legging", style={"marginTop": 6}),
            html.Div(stats, id="order-stats", style={"marginTop": 8}), where], ticket


def _contingent_result(sent: list[dict]) -> list:
    """What a contingent submission did: the lead working (or refused), the hedges waiting on it."""
    lead, hedges = sent[0], sent[1:]
    if lead["status"] not in ("PreSubmitted", "Submitted", "Filled"):
        text = (f"IBKR did not accept the lead {lead['contract']}"
                f"{': ' + lead['message'] if lead['message'] else ''}. No hedge was sent, so nothing is on. ")
        colour = LOSS
    else:
        text = (f"Lead {lead['action']} {int(lead['quantity'])} {lead['contract']} is {lead['status'].lower()}. "
                + (f"{', '.join(h['contract'] for h in hedges)} go out as it fills, in proportion. " if hedges else ""))
        colour = GAIN
    return [html.Div(text + "Each order is under ORDERS on the Portfolio tab as it goes, with IBKR's working "
                     "orders.", className="sd-note", style={"color": colour, "margin": "8px 0 4px"}),
            _sent_table(sent, signal=False)]


def register_callbacks(app, rows, usd_per_bp: float, label) -> None:
    """rows() is the registry's signals now; usd_per_bp and label as in content()."""

    # A redrawn positions table (every account redraw re-marks it) makes new Enter buttons, which fire
    # with no click behind them. Only a real click becomes a request, in the browser, so the
    # ticket's loading box below shows for nothing else.
    app.clientside_callback(
        """function(_clicks) {
            const hit = dash_clientside.callback_context.triggered.find((t) => t.value);
            if (!hit) { return dash_clientside.no_update; }
            const id = JSON.parse(hit.prop_id.slice(0, hit.prop_id.lastIndexOf('.')));
            return {signal: id.signal, clicks: hit.value};
        }""",
        Output("order-request", "data"), Input({"type": "trade-enter", "signal": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )

    @app.callback(Output("order-modal", "style"), Output("order-body", "children"), Output("order-ticket", "data"),
                  Output("order-result", "children"), Output("order-submit", "disabled"),
                  Input("order-request", "data"),
                  running=[(Output("order-loading", "style"), SHOWN, HIDDEN)], prevent_initial_call=True)
    def show(request):
        trade = next((t for t in sized(rows(), usd_per_bp, label)[0] if t["id"] == request["signal"]), None)
        if trade is None:
            raise PreventUpdate
        body, ticket = _ticket(trade, usd_per_bp)
        return SHOWN, body, ticket, "", not (ticket["legs"] and SESSION.can_trade())

    @app.callback(Output("order-modal", "style", allow_duplicate=True),
                  Output("order-ticket", "data", allow_duplicate=True),
                  Output("order-result", "children", allow_duplicate=True),
                  Output("order-submit", "disabled", allow_duplicate=True),
                  Input("order-close", "n_clicks"), prevent_initial_call=True)
    def close(clicks):
        if not clicks:
            raise PreventUpdate
        return HIDDEN, None, "", True

    @app.callback(Output("orders-content", "children"), Input("ibkr-updated", "data"), prevent_initial_call=True)
    def reorders(_updated):
        """The ORDERS section follows every redraw of the account (a refresh, a new snapshot)."""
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
                  Input({"type": "order-limit", "leg": ALL}, "value"), State("order-ticket", "data"),
                  prevent_initial_call=True)
    def restat(quantities, limits, ticket):
        """The legs' and package's numbers, and the thin-book warnings, follow the
        quantities and limits as typed."""
        if not ticket or len(quantities) != len(ticket["legs"]):
            raise PreventUpdate  # (a bare no_update is refused for the per-leg output)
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
                  State({"type": "order-limit", "leg": ALL}, "value"), prevent_initial_call=True)
    def send(clicks, ticket, quantities, limits):
        """Send the ticket as typed; the ORDERS section below redraws with it."""
        if not clicks or not ticket:
            raise PreventUpdate
        try:
            prices = [_parse(leg, text) for leg, text in zip(ticket["legs"], limits)]
            if None in quantities or None in prices or len(quantities) != len(ticket["legs"]):
                raise ValueError("every row needs a quantity and a limit price (32nds like 110-16+ for a future, "
                                 "signed 32nds like +12.500 for a spread)")
            legs = [dict(kind="spread", contract=leg["contract"], name=leg["name"], action=leg["action"],
                         quantity=quantity, limit=price) if leg.get("kind") == "spread" else
                    dict(root=leg["root"], action=leg["action"], quantity=quantity, limit=price)
                    for leg, quantity, price in zip(ticket["legs"], quantities, prices)]
            journal = TradeJournal()
            intent = journal.flag(ticket["signal_id"], ticket["module"], ticket["asof"])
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
