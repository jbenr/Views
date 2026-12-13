"""A signal's trade as Treasury futures: yield legs, then the whole contracts that carry them.

A signal trades a package in yield space -- its target, less beta of its input when
the setup holds the input as a hedge -- sized in dollars per bp of that package. Each
tenor leg becomes the future that tracks it. The legs' contracts are solved together,
not rounded one by one: the whole numbers whose package tracks the modelled one most
closely, judged by how the tenors' yields move together day to day.
Preview only: nothing here talks to the broker.
"""
from __future__ import annotations

import datetime as dt
import itertools

import numpy as np

from research import basis_basket
from research.panel import CATALOG, YIELDS
from utils.market_data import load_wide

# Which future stands in for each yield tenor. The classic bond (US) is the nearest
# thing to 20y; TY's deliverables sit near 7y, so 10y goes to the ultra 10.
ROOTS = {"2y": "TU", "5y": "FV", "7y": "TY", "10y": "UXY", "20y": "US", "30y": "WN"}
MOVE_DAYS = 252  # a year of daily yield moves weighs a miss on one leg against a miss on another


def yield_legs(target: str, side: int, hedge: str | None = None, beta: float = 0.0) -> dict[str, float]:
    """Bp of exposure to each tenor's yield per bp of the package, signed: positive
    gains when that yield rises. side is +1 long the package, -1 short."""
    legs = dict(CATALOG[target].legs)
    if hedge is not None:
        for tenor, weight in CATALOG[hedge].legs.items():
            legs[tenor] = legs.get(tenor, 0.0) - beta * weight
    return {tenor: side * weight for tenor, weight in legs.items() if weight}


def futures_dv01() -> dict[str, dict]:
    """Per root: the active contract -- the one that traded the most the day before, the
    one a desk is in and IBKR streams -- and its DV01 in dollars, each deliverable's DV01 /
    conversion factor weighted by its probability of being cheapest to deliver
    (research.basis_basket). A root whose basket cannot be priced is left out."""
    out = {}
    for root in ROOTS.values():
        try:
            basket = basis_basket.study(root, volume_roll=True)
        except Exception:
            continue
        out[root] = dict(contract=basket["contract"], asof=basket["asof"], dv01=basket["blend_dv01"])
    return out


def yield_covariance(days: int = MOVE_DAYS) -> dict[str, dict[str, float]]:
    """How each futures tenor's yield moves with every other's: the covariance (bp^2) of
    their daily changes over the last `days` days all of them printed, from the generic
    yields the signals are built on."""
    tenors = list(ROOTS)
    start = (dt.date.today() - dt.timedelta(days=2 * days)).isoformat()
    frame = load_wide({t: YIELDS[t] for t in tenors}, start=start, bps_cols="all")
    levels = frame.select(tenors).drop_nulls().tail(days + 1).to_numpy()
    cov = np.cov(np.diff(levels, axis=0), rowvar=False)
    return {a: {b: float(cov[i, j]) for j, b in enumerate(tenors)} for i, a in enumerate(tenors)}


def closest_whole(centre: np.ndarray, metric: np.ndarray) -> np.ndarray:
    """The whole numbers n with the least (n - centre)' metric (n - centre). Every whole
    point at least as close as rounding each number alone is tried, one coordinate at a
    time from the last (Fincke-Pohst), so the answer is exact; a few legs take no time."""
    upper = np.linalg.cholesky(metric).T  # metric = upper' upper, upper triangular
    best = np.round(centre)
    bound = float((best - centre) @ metric @ (best - centre))
    point = np.zeros(len(centre))

    def walk(i: int, spent: float) -> None:
        nonlocal best, bound
        # with the coordinates after i fixed, coordinate i adds (upper[i, i] * (n - middle))^2
        middle = centre[i] - upper[i, i + 1:] @ (point[i + 1:] - centre[i + 1:]) / upper[i, i]
        reach = np.sqrt(max(bound - spent, 0.0)) / upper[i, i]
        for n in range(int(np.ceil(middle - reach)), int(np.floor(middle + reach)) + 1):
            point[i] = n
            total = spent + (upper[i, i] * (n - middle)) ** 2
            if total >= bound:
                continue
            if i:
                walk(i - 1, total)
            else:
                best, bound = point.copy(), total

    walk(len(centre) - 1, 0.0)
    return best.astype(int)


def contract_legs(legs: dict[str, float], usd_per_bp: float, dv01: dict[str, dict],
                  cov: dict[str, dict[str, float]]) -> list[dict]:
    """Each yield leg as a futures order: buy contracts to be short the yield, sell to be
    long it. risk is the dollars per bp the model wants on that leg, exact the contracts
    that would carry it, held what the whole contracts carry, residual the difference;
    signed is contracts, positive long. The whole contracts are solved together, not
    rounded leg by leg: those whose package's daily P&L strays least from the modelled
    package's, by the covariance of the tenors' daily yield moves (`cov`, bp^2). So a leg
    may sit a few contracts off its exact size to keep the package's shape, rather than
    leave the package long or short the curve. A leg without a DV01 is left unsized."""
    rows = []
    for tenor, weight in legs.items():
        root = ROOTS.get(tenor)
        risk = weight * usd_per_bp  # dollars gained per bp rise in this yield
        row = dict(tenor=tenor, weight=weight, root=root, risk=risk, contract=None, dv01=None, exact=None,
                   quantity=None, signed=None, action=None, held=None, residual=None)
        if root in dv01:
            each = dv01[root]["dv01"]
            row.update(contract=dv01[root]["contract"], dv01=each, exact=-risk / each)
        rows.append(row)
    priced = [row for row in rows if row["exact"] is not None]
    if priced:
        # n contracts on a leg miss its risk by -(n - exact) * dv01 dollars per bp of its yield
        per_contract = np.array([row["dv01"] for row in priced])
        moves = np.array([[cov[a["tenor"]][b["tenor"]] for b in priced] for a in priced])
        whole = closest_whole(np.array([row["exact"] for row in priced]),
                              per_contract[:, None] * moves * per_contract[None, :])
        for row, quantity in zip(priced, whole.tolist()):
            row.update(quantity=abs(quantity), signed=quantity,
                       action="BUY" if quantity > 0 else "SELL" if quantity < 0 else None,
                       held=-quantity * row["dv01"], residual=row["risk"] + quantity * row["dv01"])
    return rows


def spread_orders(signed: dict[str, int], dv01: dict[str, float],
                  listed: dict[str, tuple[str, str, int, int]]) -> tuple[list[dict], dict[str, int]]:
    """Cover the legs' contracts with whole exchange-listed spreads, leaving the least DV01
    to trade outright (the legging risk), then the fewest outright contracts, then the
    fewest spread orders. signed is contracts per root, positive long; listed is name ->
    (front root, back root, front ratio, back ratio), and buying one spread buys the front
    ratio and sells the back. A spread is used only where the package trades its two legs
    opposite ways and never for more than a leg holds, so the package stays exactly as
    sized. Returns the spread orders -- name, action, quantity and parts, each part a root
    and its signed contracts per spread -- and the contracts left to trade outright."""
    candidates = []
    for name, (front, back, front_ratio, back_ratio) in listed.items():
        if signed.get(front, 0) * signed.get(back, 0) < 0:
            side = 1 if signed[front] > 0 else -1
            most = min(abs(signed[front]) // front_ratio, abs(signed[back]) // back_ratio)
            if most:
                candidates.append((name, side, [(front, side * front_ratio), (back, -side * back_ratio)], most))
    best = None
    for units in itertools.product(*[range(most + 1) for *_, most in candidates]):
        left = dict(signed)
        for count, (_, _, parts, _) in zip(units, candidates):
            for root, per in parts:
                left[root] -= count * per
        if any(left[root] * signed[root] < 0 for root in left):
            continue  # a shared leg overdrawn by two spreads
        key = (sum(abs(n) * dv01[root] for root, n in left.items()), sum(abs(n) for n in left.values()),
               sum(1 for count in units if count))
        if best is None or key < best[0]:
            best = key, units, left
    if best is None:
        return [], dict(signed)
    _, units, left = best
    orders = [dict(name=name, action="BUY" if side > 0 else "SELL", quantity=count, parts=parts)
              for count, (name, side, parts, _) in zip(units, candidates) if count]
    return orders, left


def package_dv01(rows: list[dict]) -> float | None:
    """Dollars per bp of the package the whole contracts carry: the held leg risks projected
    onto the package's leg weights (least squares). None when a leg has no DV01."""
    if any(row["held"] is None for row in rows):
        return None
    return sum(row["held"] * row["weight"] for row in rows) / sum(row["weight"] ** 2 for row in rows)
