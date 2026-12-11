"""Tests for the Market tab's futures-implied board: which lines it covers and how a live price becomes them."""

import datetime as dt
import threading
from zoneinfo import ZoneInfo

import polars as pl

from dashboard import markets
from utils.futures_implied import combo_error_sd, otr_yield

CLOSE = "2026-12-10"


def _contract(tenor, root, coupon, maturity, settle):
    """A cached contract whose basis makes `settle` read back to a 3pm yield of `coupon`."""
    row = {"tenor": tenor, "root": root, "contract": f"{root}H7", "ts": CLOSE, "coupon": coupon,
           "maturity": maturity, "cf": 0.9, "basis": 0.5}
    from datetime import date
    row["y_close"] = otr_yield(settle, {**row, "ts": date.fromisoformat(CLOSE), "maturity": date.fromisoformat(maturity)})
    return row


def _cache():
    return {"contracts": [_contract("5y", "FV", 4.0, "2031-11-30", 109.0),
                          _contract("10y", "UXY", 4.5, "2036-11-15", 111.0),
                          _contract("30y", "WN", 5.0, "2056-11-15", 118.0)],
            "err_sd": {"10y": 0.2, "5s10s30s": 0.5}}


def _line(board, group, name):
    return next(r for r in board[group] if r["name"] == name)


def test_futures_cover_every_board_line_but_the_3y():
    weights = markets.implied_weights()
    assert list(weights["yields"]) == ["2y", "5y", "7y", "10y", "20y", "30y"]
    assert list(weights["curves"]) == list(markets.CURVES)
    assert weights["curves"]["10s30s"] == {"10y": -1.0, "30y": 1.0}
    assert weights["flies"]["5s10s30s"] == {"5y": -1.0, "10y": 2.0, "30y": -1.0}


def test_the_settle_reads_back_to_the_close_with_no_change():
    board = markets.implied_board(_cache(), {"FVH7": 109.0, "UXYH7": 111.0, "WNH7": 118.0})
    ten = _line(board, "yields", "10y")
    assert abs(ten["chg"]) < 1e-9 and ten["err"] == 0.2
    fly = _line(board, "flies", "5s10s30s")
    levels = {r["name"]: r["level"] for r in board["yields"] if r["level"] is not None}
    assert abs(fly["level"] - (2 * levels["10y"] - levels["5y"] - levels["30y"]) * 100) < 1e-9
    assert {t: leg["contract"] for t, leg in board["legs"].items()} == {"5y": "FVH7", "10y": "UXYH7", "30y": "WNH7"}


def test_each_tenors_working_adds_up():
    board = markets.implied_board(_cache(), {"FVH7": 109.0, "UXYH7": 111.5, "WNH7": 118.0})
    leg = board["legs"]["10y"]
    assert leg["otr_px"] == 111.5 * 0.9 + 0.5
    assert leg["y"] == _line(board, "yields", "10y")["level"]


def test_a_higher_price_is_a_lower_yield_and_moves_curves_through_their_legs():
    board = markets.implied_board(_cache(), {"FVH7": 109.0, "UXYH7": 112.0, "WNH7": 118.0})
    ten = _line(board, "yields", "10y")
    assert ten["chg"] < 0
    assert abs(_line(board, "curves", "10s30s")["chg"] + ten["chg"]) < 1e-9  # only the 10y leg moved


def test_a_line_missing_a_leg_shows_nothing_rather_than_a_partial_level():
    board = markets.implied_board(_cache(), {"UXYH7": 111.0, "WNH7": 118.0})
    assert _line(board, "yields", "5y")["level"] is None
    assert _line(board, "curves", "5s30s")["level"] is None
    assert _line(board, "curves", "10s30s")["level"] is not None


def test_a_combination_error_counts_only_days_every_leg_has():
    errs = pl.DataFrame({"10y": [1.0, -1.0, None, 1.0], "30y": [0.0, 0.0, 5.0, 2.0]})
    # 30y - 10y on the three full days: -1, 1, 1
    assert abs(combo_error_sd(errs, {"10y": -1.0, "30y": 1.0}) - pl.Series([-1.0, 1.0, 1.0]).std()) < 1e-12


def _ny(*args):
    return dt.datetime(*args, tzinfo=ZoneInfo("America/New_York"))


def test_the_latest_close_is_today_only_after_the_close_is_in_and_never_a_weekend():
    assert markets.expected_close(_ny(2026, 12, 10, 16, 59)) == dt.date(2026, 12, 9)
    assert markets.expected_close(_ny(2026, 12, 10, 17, 0)) == dt.date(2026, 12, 10)
    assert markets.expected_close(_ny(2026, 12, 13, 12, 0)) == dt.date(2026, 12, 11)  # Sunday -> Friday
    assert markets.expected_close(_ny(2026, 12, 14, 9, 0)) == dt.date(2026, 12, 11)   # Monday morning -> Friday


def test_a_stale_basis_refreshes_itself_at_most_every_retry(monkeypatch):
    pulls = []
    monkeypatch.setattr(markets, "_pull_implied_quietly", lambda: pulls.append(1))
    monkeypatch.setattr(markets, "_implied_refresh", {"lock": threading.Lock(), "tried": None, "thread": None})
    monkeypatch.setattr(markets, "implied_cached", lambda: {"contracts": [{"ts": "2026-12-09"}]})
    evening = _ny(2026, 12, 10, 18, 0)
    assert markets.refresh_implied_if_stale(evening)
    markets._implied_refresh["thread"].join()
    assert not markets.refresh_implied_if_stale(evening + dt.timedelta(minutes=5))
    assert markets.refresh_implied_if_stale(evening + markets.IMPLIED_RETRY)
    markets._implied_refresh["thread"].join()
    assert len(pulls) == 2


def test_a_current_basis_is_left_alone(monkeypatch):
    monkeypatch.setattr(markets, "_implied_refresh", {"lock": threading.Lock(), "tried": None, "thread": None})
    monkeypatch.setattr(markets, "implied_cached", lambda: {"contracts": [{"ts": "2026-12-10"}]})
    assert not markets.refresh_implied_if_stale(_ny(2026, 12, 10, 18, 0))
