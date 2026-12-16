"""STRIPS tab: coupon schedules, the maturity check, discounting off C-STRIPS, and richness to the package."""

import datetime as dt
import json
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from dash import no_update

from research import strips as S

RATE = 0.045  # a flat, continuously compounded zero curve: every bond and STRIP priced on it


def _weekdays(start, n):
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += dt.timedelta(days=1)
    return out


def _settle(day):
    return day + dt.timedelta(days=3 if day.weekday() == 4 else 1)


def _zero(day, pay):
    """Price per 100 of a zero paying on `pay`, and its semiannual yield, on the flat curve."""
    t = (pay - _settle(day)).days / 365.25
    return 100.0 * math.exp(-RATE * t), 200.0 * (math.exp(RATE / 2) - 1.0)


BONDS = {"A": (4.0, dt.date(2036, 11, 15), "10y"), "B": (4.5, dt.date(2028, 11, 30), "2y")}


def _market(days, drop=None, bump=None):
    """(STRIPS, bonds) in the shape load_strips / load_bonds return, all on the flat curve.

    `drop` is a coupon date with no C-STRIP; `bump` adds that many points to bond B's clean price on the last day.
    A's P-STRIP trades half a point over the C-STRIP of its maturity.
    """
    strips, bonds = [], []
    for day in days:
        settle = _settle(day)
        dates = sorted({d for c, (_, m, _) in BONDS.items() for d in S.coupon_dates(m, settle) if d > settle})
        for pay in dates:
            if pay != drop:
                px, yld = _zero(day, pay)
                strips.append((day, f"C{pay}", "C", pay, None, px, yld, settle))
        px = _zero(day, BONDS["A"][1])[0] + 0.5
        years = (BONDS["A"][1] - settle).days / 365.25
        strips.append((day, "PA", "P", BONDS["A"][1], "A", px, 200.0 * ((100.0 / px) ** (1 / (2 * years)) - 1), settle))
        for cusip, (coupon, maturity, tenor) in BONDS.items():
            schedule = S.coupon_dates(maturity, settle)
            last, ahead = schedule[0], schedule[1:]
            accrued = coupon / 2 * (settle - last).days / (ahead[0] - last).days
            dirty = sum((coupon / 2 + (100.0 if d == maturity else 0.0)) * _zero(day, d)[0] / 100.0 for d in ahead)
            clean = dirty - accrued + (bump if bump and cusip == "B" and day == days[-1] else 0.0)
            bonds.append((day, cusip, coupon, maturity, dt.date(2026, 1, 1), tenor, clean, settle))
    return (pl.DataFrame(strips, schema=["ts", "cusip", "kind", "maturity", "parent", "px", "yld", "settle"], orient="row"),
            pl.DataFrame(bonds, schema=["ts", "cusip", "coupon", "maturity", "issue", "tenor", "clean", "settle"],
                         orient="row"))


def _value(strips, bonds):
    kept, _ = S.check_maturities(strips)
    flows, accrued = S.cash_flows(bonds)
    discounted = S.discount(flows, kept.filter(pl.col("kind") == "C"))
    return S.value_bonds(bonds, discounted, accrued, kept.filter(pl.col("kind") == "P"))


def test_coupon_dates_keep_month_ends():
    assert S.coupon_dates(dt.date(2028, 11, 30), dt.date(2026, 12, 11))[:3] == [
        dt.date(2026, 11, 30), dt.date(2027, 5, 31), dt.date(2027, 11, 30)]
    assert dt.date(2027, 8, 31) in S.coupon_dates(dt.date(2028, 2, 29), dt.date(2026, 12, 11))
    assert S.coupon_dates(dt.date(2036, 11, 15), dt.date(2026, 12, 11))[:2] == [dt.date(2026, 11, 15),
                                                                              dt.date(2027, 5, 15)]


def test_a_strip_whose_price_contradicts_its_maturity_is_set_aside():
    day, settle = dt.date(2026, 12, 10), dt.date(2026, 12, 11)
    px, yld = _zero(day, dt.date(2029, 6, 15))  # priced as a 2.5-year zero ...
    strips = pl.DataFrame({"ts": [day, day], "cusip": ["right", "wrong"], "kind": ["C", "C"],
                           "maturity": [dt.date(2029, 6, 15), dt.date(2026, 12, 15)],  # ... stored as a 4-day one
                           "parent": [None, None], "px": [px, px], "yld": [yld, yld], "settle": [settle, settle]})
    kept, aside = S.check_maturities(strips)
    assert kept["cusip"].to_list() == ["right"] and aside["cusip"].to_list() == ["wrong"]


def test_full_days_drops_a_holiday_but_keeps_the_years_before_the_universe_grew():
    days = _weekdays(dt.date(2010, 1, 4), 120)
    holiday = days[100]
    counts = {d: 100 if i < 60 else 200 for i, d in enumerate(days)}  # the universe doubles halfway through
    counts[holiday] = 120  # only stale closes for some bonds
    valued = pl.DataFrame({"ts": [d for d in days for _ in range(counts[d])]})
    kept = set(S.full_days(valued)["ts"].unique())
    assert set(days[:60]) <= kept and holiday not in kept and len(kept) == len(days) - 1


def test_bonds_on_the_strip_curve_are_fair_and_the_corpus_premium_splits_the_measures():
    days = _weekdays(dt.date(2026, 11, 2), 5)
    gap = dt.date(2031, 5, 15)  # a coupon date of A with no C-STRIP: log-linear between neighbours, exact here
    valued = _value(*_market(days, drop=gap, bump=1 / 32))
    last = {r["cusip"]: r for r in valued.filter(pl.col("ts") == days[-1]).iter_rows(named=True)}
    first = {r["cusip"]: r for r in valued.filter(pl.col("ts") == days[0]).iter_rows(named=True)}
    assert first["A"]["rich_32"] == pytest.approx(0.0, abs=1e-6) and first["B"]["rich_32"] == pytest.approx(0.0, abs=1e-6)
    assert last["B"]["rich_32"] == pytest.approx(1.0, abs=1e-6)  # a 32nd over the package is a 32nd rich
    assert last["B"]["rich_bp"] > 0 and last["B"]["recon_32"] is None  # no P-STRIP, no reconstitution
    assert last["A"]["corpus_32"] == pytest.approx(16.0)  # the P-STRIP's half point
    assert last["A"]["recon_32"] == pytest.approx(last["A"]["rich_32"] - last["A"]["corpus_32"])
    assert last["A"]["corpus_bp"] > 0


def test_scorecard_measures_from_the_next_close_and_sees_reversion():
    n = 300
    days = _weekdays(dt.date(2025, 1, 6), n)
    rng = np.random.default_rng(7)
    x = [0.0]
    for _ in range(n - 1):  # AR(1), phi 0.5: a one-day half-life
        x.append(0.5 * x[-1] + float(rng.normal()))
    history = pl.DataFrame({"ts": days, "bucket": "10y", "measure": "recon", "median": x, "mean": x, "p25": x,
                            "p75": x, "bonds": 1})
    yields = pl.DataFrame({"ts": days, **{t: [400.0 + i for i in range(n)] for t in S.TENOR_BUCKETS}})
    series = S.tenor_series(history, yields, "10y", "recon", 5)
    assert series["ahead"][0] == pytest.approx(x[6] - x[1])  # seen at today's close, earned from tomorrow's
    assert series["yield_ahead"][0] == pytest.approx(5.0)
    valued = pl.DataFrame({"ts": days, "cusip": "A", "years": 10.0, "recon_bp": x, "recon_z": x})
    score = S.scorecard(history, valued, yields, "recon", 5).filter(pl.col("tenor") == "10y").row(0, named=True)
    assert score["revert"] < -0.2 and score["revert_t"] < 0 and score["bonds_revert"] < -0.2
    assert score["half_life"] == pytest.approx(1.0, abs=0.4)
    assert score["days"] == n - 6


def test_strips_tab_runs_when_opened(monkeypatch):
    from plotly.utils import PlotlyJSONEncoder
    from research import app as ui
    days = _weekdays(dt.date(2026, 9, 1), 60)
    strips, bonds = _market(days)
    yields = pl.DataFrame({"ts": days, **{t: [400.0 + i for i in range(len(days))] for t in S.TENOR_BUCKETS}})
    monkeypatch.setattr(S, "load_strips", lambda start=S.START: strips)
    monkeypatch.setattr(S, "load_bonds", lambda start=S.START: bonds)
    monkeypatch.setattr(S, "load_yields", lambda start=S.START: yields)
    monkeypatch.setattr(ui, "ctx", SimpleNamespace(triggered_id="idio-tabs"))
    S.study.cache_clear()
    rendered = lambda view: json.dumps(view, cls=PlotlyJSONEncoder)  # noqa: E731
    try:
        callbacks = {v["callback"].__wrapped__.__name__: v["callback"].__wrapped__
                     for v in ui.build_app().callback_map.values()}
        idle = callbacks["_strips"](0, "fv", "st", None, None)
        assert all(part is no_update for part in idle)  # not until the STRIPS tab is open
        head, loaded, options, bond = callbacks["_strips"](0, "idio", "st", None, None)
        assert loaded and bond == "A" and len(options) == 2  # opens on the on-the-run 10y
        assert callbacks["_strips"](0, "idio", "st", loaded, bond)[1] is no_update  # loaded once, not per visit
        assert callbacks["_strips_curve"](None, "recon") is no_update  # sections wait for the load
        for view in ("recon", "rich", "corpus", "yields"):
            text = rendered(callbacks["_strips_curve"](loaded, view))
            assert text.count('"type": "Img"') == 1 and "failed" not in text
        text = rendered(callbacks["_strips_tenor"](loaded, "10y", "corpus", "10", "5Y"))
        assert text.count('"type": "Img"') == 3 and "failed" not in text  # history and the two signal charts
        assert "No bonds in the 3y point" in rendered(callbacks["_strips_tenor"](loaded, "3y", "recon", "5", "5Y"))  # empty point
        text = rendered(callbacks["_strips_bond"](loaded, "B", "3M"))
        assert text.count('"type": "Img"') == 1 and "failed" not in text
    finally:
        S.study.cache_clear()
