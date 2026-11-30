"""Cross-Market tab: the modelled duration shown beside each future."""

import datetime as dt

import polars as pl

from research import basis_basket as bb
from research import cross_market as xm
from research.app import cross_market_view

D = dt.date


def _signal(tenor=10, n=300):
    days = pl.date_range(D(2025, 1, 1), D(2025, 1, 1) + dt.timedelta(days=n - 1), eager=True)
    frames = []
    for k, market in enumerate(xm.MARKETS):
        asw = pl.Series([10.0 * k + (i % 7) for i in range(n)])
        frames.append(pl.DataFrame(dict(
            ts=days, market=[market] * n, yld=[400.0] * n, ois=[380.0] * n, ccbs=[-5.0] * n, bpv_ratio=[1.0] * n,
            local_asw=asw, usd_asw=asw, ust_asw=[0.0] * n, pickup=asw - 0.0)))
    return xm.with_signal(pl.concat(frames), 63)


def test_every_future_on_the_tab_is_a_contract_the_basis_model_prices():
    assert {root for by_tenor in xm.FUTURES.values() for root in by_tenor.values()} <= set(bb.ROOTS)


def test_a_future_carries_the_basis_models_duration_and_is_priced_once_a_day(monkeypatch):
    calls = []

    def study(root):
        calls.append(root)
        if root == "RX":
            raise ValueError("no priced day")
        return dict(blend_duration=7.0, blend_dv01=81.55, asof=D(2026, 11, 13))

    monkeypatch.setattr(bb, "study", study)
    xm.future_risk.cache_clear()
    risk = xm.futures_risk(10)
    assert set(risk) == {"TY", "CN", "OAT", "IK", "G "}  # the basket that fails is left out, not the tab
    assert risk["CN"] == dict(fut_duration=7.0, fut_dv01=81.55, fut_asof=D(2026, 11, 13))
    xm.futures_risk(10)
    assert calls.count("CN") == 1
    xm.future_risk.cache_clear()


def test_the_tab_shows_duration_and_names_the_contract_without_one():
    risk = {root: dict(fut_duration=7.004, fut_dv01=1081.554, fut_asof=D(2026, 11, 13)) for root in ("CN", "G ")}
    today = xm.snapshot(_signal(), 10, risk)
    rows = {row["market"]: row for row in today.iter_rows(named=True)}
    assert rows["CA"]["fut_duration"] == 7.004 and rows["DE"]["fut_duration"] is None
    text = str(cross_market_view(dict(tenor=10, lookback=63, signal=_signal(), today=today), "CA", "1Y"))
    assert "CAD 1,081.55" in text and "GBP 1,081.55" in text and "7.00" in text and "2026-11-13" in text
    missing = text.split("No duration for ")[1].split(":")[0].split(", ")
    assert set(missing) == {"TY", "RX", "OAT", "IK"}
    # no future at this tenor is blank, not a failure
    two = cross_market_view(dict(tenor=2, lookback=63, signal=_signal(2), today=xm.snapshot(
        _signal(2), 2, {r: risk["CN"] for r in ("TU", "CV", "DU", "BTS")})), "CA", "1Y")
    assert "No duration for" not in str(two)
