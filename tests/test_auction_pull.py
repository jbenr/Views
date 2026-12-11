"""Tests for Treasury auction incremental refresh behavior."""

import datetime as dt
import sys
from pathlib import Path

import pandas as pd


DATA_PULL = Path(__file__).resolve().parents[1] / "data_pull"
sys.path.insert(0, str(DATA_PULL))

import pull_ust_cusips_postgres as auctions


class FakeCursor:
    def __init__(self, rows=None, one=None):
        self.rows = rows or []
        self.one = one
        self.sql = None
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, sql, params=None):
        self.sql = sql

    def executemany(self, sql, rows):
        self.sql = sql
        self.rowcount = len(rows)

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.one


class FakeConnection:
    def __init__(self, cursor):
        self.cursor_instance = cursor

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        pass


def _td_row(**overrides):
    row = {field: "" for field in (*auctions.TIMESTAMP_COLUMNS.values(), *auctions.FLOAT_COLUMNS.values(),
                                   *auctions.DATE_TEXT_COLUMNS.values(), *auctions.TEXT_COLUMNS.values())}
    row.update(cusip="91282CQA2", competitiveAuctionCloseDate="2026-02-10T00:00:00", issueDate="2026-02-17T00:00:00",
               maturityDate="2029-02-15T00:00:00", announcementDate="2026-02-04T00:00:00", securityType="Note",
               floatingRate="No", updatedTimestamp="2026-02-10T13:01:00")
    row.update(overrides)
    return row


def test_treasurydirect_rows_take_the_tables_column_names_and_formats():
    out = auctions.to_table(pd.DataFrame([_td_row(interestRate="3.500", spread="")]))
    row = out.iloc[0]
    assert row["auction_date"] == pd.Timestamp("2026-02-10")
    assert row["record_date"] == row["issue_date"] == pd.Timestamp("2026-02-17")  # as Fiscal Data stored it
    assert row["int_rate"] == 3.5
    assert row["announcemt_date"] == "2026-02-04"  # a text column: the date alone
    assert row["floating_rate"] == "No"
    assert row["spread"] is None  # empty is null, so the upsert keeps what is stored


def test_the_latest_updated_row_of_an_auction_is_kept():
    announced = _td_row(updatedTimestamp="2026-02-04T11:00:00")
    auctioned = _td_row(interestRate="3.500", updatedTimestamp="2026-02-10T13:01:00")
    out = auctions.to_table(pd.DataFrame([auctioned, announced]))
    assert len(out) == 1 and out.iloc[0]["int_rate"] == 3.5


def test_insert_updates_existing_auction_rows_without_blanking_them():
    columns = [(name,) for name in ("cusip", "auction_date", "record_date", "int_rate")]
    cursor = FakeCursor(rows=columns)
    conn = FakeConnection(cursor)
    df = pd.DataFrame({
        "cusip": ["912TEST"],
        "auction_date": [pd.Timestamp("2026-08-04")],
        "record_date": [pd.Timestamp("2026-08-06")],
        "int_rate": [None],
    })

    assert auctions._insert_dataframe(conn, df) == 1
    assert 'DO UPDATE SET' in cursor.sql
    assert '"int_rate" = COALESCE(EXCLUDED."int_rate", "sec"."auctioned_securities"."int_rate")' in cursor.sql


def test_incremental_pull_asks_for_recent_and_announced_issues(monkeypatch):
    asked = {}

    def fetch(start, end):
        asked.update(start=start, end=end)
        return pd.DataFrame([_td_row(interestRate="3.500")])

    monkeypatch.setattr(auctions, "fetch_issued", fetch)
    monkeypatch.setattr(auctions, "_upsert", lambda df, what: asked.update(rows=len(df)))

    auctions.incremental_update()

    today = dt.date.today()
    assert asked == {"start": today - dt.timedelta(days=auctions.WINDOW_BACK_DAYS),
                     "end": today + dt.timedelta(days=auctions.WINDOW_AHEAD_DAYS), "rows": 1}
