"""Each signal's trades as IBKR filled them: from flat, to holding, back to flat.

A signal's trade is its own fills -- those whose order ref is one of its tickets -- from
the first that takes it off flat to the one that brings every contract back to zero.
What IBKR holds now (execution.grouping.attribute) decides how a trade still holding
by its own fills stands: still open, or closed or changed by trades made elsewhere.
Dollars come from fill prices and contract multipliers, before commissions.
"""
from __future__ import annotations

from execution.grouping import _when

OPEN, CLOSED = "open", "closed"
CLOSED_OUTSIDE, CHANGED_OUTSIDE = "closed outside the dashboard", "changed outside the dashboard"


def signed(fill) -> float:
    """A fill's contracts, positive bought."""
    return float(fill["quantity"]) * (1 if fill["side"] == "BOT" else -1)


def round_trips(fills, owner_of, held) -> list[dict]:
    """Every signal's trades, oldest first: dict(signal, fills (its own, oldest first),
    opened and closed (times of its first fill and of the one that took it flat; closed
    is None while it holds), status, net {con_id: contracts it still holds}).

    owner_of(order_ref) names the signal whose ticket sent an order, None for anywhere
    else; held is {signal: {con_id: contracts}}, what IBKR holds for each signal now. A
    trade still holding by its own fills is open while IBKR holds exactly that for it,
    closed outside the dashboard when IBKR holds nothing for it, else changed outside."""
    seen, by_signal = set(), {}
    for fill in sorted(fills, key=_when):
        if fill.get("exec_id"):
            if fill["exec_id"] in seen:
                continue
            seen.add(fill["exec_id"])
        owner = owner_of(fill.get("order_ref"))
        if owner is not None:
            by_signal.setdefault(owner, []).append(fill)
    out = []
    for signal, own in by_signal.items():
        trade = None
        for fill in own:
            if trade is None:
                trade = dict(signal=signal, fills=[], opened=fill.get("time"), closed=None, status=OPEN, net={})
            trade["fills"].append(fill)
            trade["net"][fill["con_id"]] = trade["net"].get(fill["con_id"], 0.0) + signed(fill)
            if not any(trade["net"].values()):
                trade.update(closed=fill.get("time"), status=CLOSED, net={})
                out.append(trade)
                trade = None
        if trade is not None:
            net = {con_id: q for con_id, q in trade["net"].items() if q}
            now = {con_id: q for con_id, q in (held.get(signal) or {}).items() if q}
            trade["net"] = net
            trade["status"] = OPEN if now == net else CLOSED_OUTSIDE if not now else CHANGED_OUTSIDE
            out.append(trade)
    return sorted(out, key=lambda t: _when(dict(time=t["opened"])))


def leg_pnl(trade, marks) -> dict:
    """Each contract's dollars in the trade: what its fills paid and took in, plus what the
    trade still holds of it at marks ({con_id: price}); None for a contract it holds with no
    mark, or whose fills carry no multiplier."""
    cash, multiplier = {}, {}
    for fill in trade["fills"]:
        con_id = fill["con_id"]
        try:
            multiplier[con_id] = float(fill["multiplier"])
        except (KeyError, TypeError, ValueError):
            multiplier[con_id] = None
        if multiplier[con_id] is None or cash.get(con_id, 0.0) is None:
            cash[con_id] = None
            continue
        cash[con_id] = cash.get(con_id, 0.0) - signed(fill) * float(fill["price"]) * multiplier[con_id]
    for con_id, quantity in trade["net"].items():
        if cash.get(con_id) is not None:
            mark = marks.get(con_id)
            cash[con_id] = None if mark is None else cash[con_id] + quantity * mark * multiplier[con_id]
    return cash


def pnl(trade, marks) -> float | None:
    """The trade's dollars (leg_pnl added up). None when trades made elsewhere changed it
    (its own fills no longer say what it holds), or any leg's dollars are unknown."""
    if trade["status"] not in (OPEN, CLOSED):
        return None
    legs = leg_pnl(trade, marks).values()
    return None if None in legs else sum(legs)


def entries(trade) -> dict:
    """What the trade put on of each contract: {con_id: dict(quantity (signed contracts),
    price (their average))}, over the fills that opened or added to it, not those that took
    some off."""
    added, running = {}, {}
    for fill in trade["fills"]:
        con_id, quantity = fill["con_id"], signed(fill)
        before = running.get(con_id, 0.0)
        running[con_id] = before + quantity
        if before == 0 or before * quantity > 0:
            total, cost = added.get(con_id, (0.0, 0.0))
            added[con_id] = (total + quantity, cost + abs(quantity) * float(fill["price"]))
    return {con_id: dict(quantity=total, price=cost / abs(total)) for con_id, (total, cost) in added.items() if total}


def events(trade, intent_of, orders_of) -> list[dict]:
    """The trade's story, oldest first: each ticket that filled into it (when it was raised,
    with the model's reading then), every order that ticket sent, and every fill. Each is
    dict(time, kind, ...): kind 'ticket' carries the intent, 'order' the order as sent,
    'fill' the fill. intent_of(order_ref) is the ticket's intent record, orders_of(intent
    id) its order records (TradeJournal 'orders', each with its orders list)."""
    out, tickets = [], {}
    for fill in trade["fills"]:
        intent = intent_of(fill.get("order_ref"))
        if intent is not None:
            tickets.setdefault(intent["id"], intent)
        out.append(dict(time=fill.get("time"), kind="fill", fill=fill))
    for intent_id, intent in tickets.items():
        out.append(dict(time=intent.get("created"), kind="ticket", intent=intent))
        for record in orders_of(intent_id):
            for order in record["orders"]:
                out.append(dict(time=order.get("sent") or record.get("created"), kind="order", order=order))
    rank = {"ticket": 0, "order": 1, "fill": 2}  # a ticket before its orders before their fills, at a tie
    return sorted(out, key=lambda e: (_when(dict(time=e["time"])), rank[e["kind"]]))
