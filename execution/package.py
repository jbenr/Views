"""A package worked against its CIX: the legs' live prices as one number, in bp of the package.

The CIX is what entering the package now, rather than at the close the signal read, costs:
sum of contracts x (price - that close) x multiplier, over the package's DV01. Positive is
against you. The executable CIX prices each leg where it would trade now -- a buy at the ask,
a sell at the bid -- so it counts the spread paid as well as the drift since the close.

The package goes only while its executable CIX is at or inside the limit, every leg at once,
each at its far touch plus as many ticks of slack (the same for every leg, at most SLIP_TICKS)
as still keep the worst case inside the limit. These are the pure rules; the session watches
the quotes and places the orders.
"""
from __future__ import annotations

from execution.legging import SLIP_TICKS


def touch(leg: dict) -> float | None:
    """Where a leg trades now: a buy at the ask, a sell at the bid."""
    return leg.get("ask") if leg["signed"] > 0 else leg.get("bid")


def mid(leg: dict) -> float | None:
    bid, ask = leg.get("bid"), leg.get("ask")
    return (bid + ask) / 2 if bid and ask else None


def cix(legs: list[dict], prices: list, dv01: float) -> float | None:
    """The package's cost against the model's close, in bp of the package, with each leg at
    its price in `prices`. Each leg is dict(signed (contracts, positive bought), close,
    multiplier ($ per price point)). None when a price or close is missing."""
    if not dv01 or any(p is None for p in prices) or any(leg.get("close") is None for leg in legs):
        return None
    dollars = sum(leg["signed"] * (price - leg["close"]) * leg["multiplier"] for leg, price in zip(legs, prices))
    return dollars / abs(dv01)


def executable(legs: list[dict], dv01: float) -> float | None:
    """The CIX with every leg at its far touch: what the package would cost if sent now."""
    return cix(legs, [touch(leg) for leg in legs], dv01)


def at_mid(legs: list[dict], dv01: float) -> float | None:
    return cix(legs, [mid(leg) for leg in legs], dv01)


def leg_limits(legs: list[dict], limit_bp: float, dv01: float, slip: int = SLIP_TICKS) -> list[float] | None:
    """Each leg's limit price to send now, or None while the package is outside its limit (or
    a leg has no touch). Every leg sits at its far touch plus k of its ticks (leg['tick'], a
    price), k the most up to `slip` that keeps the CIX at those prices within `limit_bp`."""
    now = executable(legs, dv01)
    if now is None or now > limit_bp:
        return None
    per_tick = sum(abs(leg["signed"]) * leg["tick"] * leg["multiplier"] for leg in legs) / abs(dv01)
    k = slip
    while k and now + k * per_tick > limit_bp:
        k -= 1
    return [round((touch(leg) + (k if leg["signed"] > 0 else -k) * leg["tick"]) / leg["tick"]) * leg["tick"]
            for leg in legs]
