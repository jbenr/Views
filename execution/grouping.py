"""Which signal holds each IBKR position: the one whose tickets' fills put it on."""
from datetime import datetime, timezone


def _when(fill) -> datetime:
    """A fill's time in UTC, to put fills in order; an unreadable one counts as the oldest."""
    try:
        stamp = datetime.fromisoformat(str(fill.get("time")))
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def _close(lots, quantity):
    """Take ``quantity`` (signed contracts) off the oldest lots it offsets; what is left of it."""
    for lot in lots:
        if lot[1] * quantity < 0:
            taken = min(abs(lot[1]), abs(quantity)) * (1 if quantity > 0 else -1)
            lot[1] += taken
            quantity -= taken
    return quantity


def attribute(positions, fills, owner_of):
    """IBKR's positions split by who put them on: {con_id: {owner: signed contracts}}.

    A fill's owner is owner_of(its order_ref): the signal whose ticket sent the order, or
    None for a trade placed anywhere else. Fills count oldest first. A signal's fill is
    always its own; any other fill first closes the oldest holdings it offsets, whoever
    holds them, and keeps what is left. What IBKR holds beyond the saved fills (trades made
    while no snapshot saved them) closes holdings the same way, so each contract's split
    adds up to IBKR's position."""
    books, seen = {}, set()
    for fill in sorted(fills, key=_when):
        if fill.get("exec_id"):
            if fill["exec_id"] in seen:
                continue
            seen.add(fill["exec_id"])
        quantity = float(fill["quantity"]) * (1 if fill["side"] == "BOT" else -1)
        owner, lots = owner_of(fill.get("order_ref")), books.setdefault(fill["con_id"], [])
        if owner is None:
            quantity = _close(lots, quantity)
        if quantity:
            lots.append([owner, quantity])
    held = {p["con_id"]: float(p["quantity"]) for p in positions}
    out = {}
    for con_id in {*held, *books}:
        lots = books.get(con_id, [])
        gap = _close(lots, held.get(con_id, 0.0) - sum(quantity for _, quantity in lots))
        if gap:
            lots.append([None, gap])
        split = {}
        for owner, quantity in lots:
            split[owner] = split.get(owner, 0.0) + quantity
        if any(split.values()):
            out[con_id] = {owner: quantity for owner, quantity in split.items() if quantity}
    return out
