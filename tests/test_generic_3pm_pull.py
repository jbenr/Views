"""Tests for which issue the 3pm generic pull treats as on the run, and which days it asks for."""

import datetime as dt
import sys
from pathlib import Path

import polars as pl

DATA_PULL = Path(__file__).resolve().parents[1] / "data_pull"
sys.path.insert(0, str(DATA_PULL))

import pull_generic_3pm as gen

D = dt.date
TEN = "USGG10YR Index"


def _issues(rows):
    return pl.DataFrame(rows, schema={"ticker": pl.String, "cusip": pl.String, "issue_date": pl.Date}, orient="row")


def _spans(df):
    return {r["cusip"]: (r["lo"], r["hi"]) for r in df.iter_rows(named=True)}


def test_an_issue_is_the_generic_from_its_issue_date_until_the_next_one():
    issues = _issues([(TEN, "AUG", D(2026, 8, 17)), (TEN, "NOV", D(2026, 11, 16))])
    assert _spans(gen.otr_spans(issues, D(2026, 12, 10))) == {
        "AUG": (D(2026, 8, 17), D(2026, 11, 15)),
        "NOV": (D(2026, 11, 16), D(2026, 12, 10)),
    }


def test_tenors_roll_independently():
    issues = _issues([(TEN, "T1", D(2026, 8, 17)), ("USGG2YR Index", "A", D(2026, 10, 31)),
                      ("USGG2YR Index", "B", D(2026, 11, 30)), (TEN, "T2", D(2026, 11, 16))])
    spans = _spans(gen.otr_spans(issues, D(2026, 12, 10)))
    assert spans["T1"] == (D(2026, 8, 17), D(2026, 11, 15))
    assert spans["A"] == (D(2026, 10, 31), D(2026, 11, 29))


def test_an_issue_stops_being_the_generic_when_its_tenor_stops_being_auctioned():
    # a 3y issued in 2007, then no new 3y until late 2008
    issues = _issues([("USGG3YR Index", "OLD", D(2007, 5, 15)), ("USGG3YR Index", "NEW", D(2008, 11, 17))])
    assert _spans(gen.otr_spans(issues, D(2026, 12, 10)))["OLD"] == (D(2007, 5, 15), D(2007, 5, 15) + gen.MAX_AGE)


def test_a_stored_ticker_is_pulled_again_from_its_last_day_and_nothing_before():
    spans = gen.otr_spans(_issues([(TEN, "AUG", D(2026, 8, 17)), (TEN, "NOV", D(2026, 11, 16))]), D(2026, 12, 10))
    assert _spans(gen.pulls_needed(spans, {TEN: D(2026, 12, 9)})) == {"NOV": (D(2026, 12, 9), D(2026, 12, 10))}


def test_nothing_before_bbt3_history_is_asked_for():
    spans = gen.otr_spans(_issues([(TEN, "OLD", D(2008, 5, 15)), (TEN, "NEW", D(2008, 8, 15))]), D(2008, 12, 1))
    assert _spans(gen.pulls_needed(spans, {})) == {"OLD": (gen.HISTORY_START, D(2008, 8, 14)),
                                                    "NEW": (D(2008, 8, 15), D(2008, 12, 1))}
