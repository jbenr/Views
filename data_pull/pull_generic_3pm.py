#!/usr/bin/env python3
"""Pull 3pm New York on-the-run Treasury yields into md.index_eod_3pm as USGG generics.

The signals are built on the Bloomberg generics (USGG10YR Index and the rest of
the headline curve), which are struck at a later close than the 3pm futures
settlement; mixing the two puts roughly 2bp a day of market move into anything
that compares a futures price to a signal level. Bloomberg ignores a pricing
source on a generic (GT10@BBT3 Govt returns the GT10 close), so the 3pm generic
is built here: each day, the on-the-run issue of each tenor, priced on BBT3,
the same 3pm source as md.ust_eod_3pm. Rows are keyed by the generic's ticker
so a loader can read them in place of md.index_eod.

The on-the-run issue is the latest original issue (not a reopening, TIPS or
FRN) of the tenor, from its issue date until the next one's. Whether the
Bloomberg generic rolls on auction or issue date is not settled by the data:
the two issues sit 0.2-0.4bp apart in the days between. BBT3 history starts
2008-07-15.

Incremental: each ticker is pulled again from its last stored date.
    python pull_generic_3pm.py          # extend what is stored
    python pull_generic_3pm.py --full   # pull the whole history again
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import polars as pl
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pull.berg import Bbg
from utils.helpers import DB_DSN, query_db
from utils.tickers import headline

SOURCE = "BBT3"
HISTORY_START = dt.date(2008, 7, 15)  # first day BBT3 has prices
BATCH_SIZE = 25
# An issue older than this is not on the run: the tenor stopped being auctioned
# (3s in 2007-08, 7s before 2009, 20s before 2020).
MAX_AGE = dt.timedelta(days=200)


def ensure_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS md.index_eod_3pm (
                ts          date    NOT NULL,
                ticker      text    NOT NULL,
                cusip       text    NOT NULL,
                px_last     double precision,
                source      text    NOT NULL DEFAULT 'BBT3',
                created_at  timestamptz NOT NULL DEFAULT now(),
                updated_at  timestamptz NOT NULL DEFAULT now(),
                PRIMARY KEY (ticker, ts)
            )
            """
        )
    conn.commit()


def load_issues() -> pl.DataFrame:
    """Original issues of the headline nominal tenors: ticker, cusip, issue_date."""
    raw = query_db(
        """
        SELECT cusip, original_security_term AS term, min(issue_date)::date AS issue_date
        FROM sec.auctioned_securities
        WHERE security_type IN ('Note', 'Bond') AND reopening = 'No'
          AND floating_rate = 'No' AND inflation_index_security = 'No'
          AND original_security_term = ANY(%s)
        GROUP BY 1, 2
        """,
        params=[[f"{n}-Year" for n in headline]],
    )
    return pl.from_pandas(raw).select(
        pl.format("USGG{}YR Index", pl.col("term").str.extract(r"^(\d+)")).alias("ticker"),
        "cusip",
        pl.col("issue_date").cast(pl.Date),
    )


def otr_spans(issues: pl.DataFrame, end: dt.date) -> pl.DataFrame:
    """The days each issue is the generic: ticker, cusip, lo, hi.

    From its issue date to the day before the next issue of its tenor, `end`
    for the latest, and never past MAX_AGE.
    """
    return (
        issues.sort("ticker", "issue_date")
        .with_columns(
            (pl.col("issue_date").shift(-1).over("ticker") - pl.duration(days=1)).fill_null(end).alias("hi"),
        )
        .with_columns(
            pl.col("issue_date").alias("lo"),
            pl.min_horizontal("hi", pl.col("issue_date") + MAX_AGE).alias("hi"),
        )
        .select("ticker", "cusip", "lo", "hi")
    )


def pulls_needed(spans: pl.DataFrame, stored: dict[str, dt.date]) -> pl.DataFrame:
    """Spans clipped to what is missing: from HISTORY_START, or a ticker's last
    stored date, which is pulled again to replace an intraday print."""
    starts = pl.DataFrame({"ticker": list(stored), "have_hi": list(stored.values())},
                          schema={"ticker": pl.String, "have_hi": pl.Date})
    return (
        spans.join(starts, on="ticker", how="left")
        .with_columns(pl.max_horizontal("lo", pl.coalesce("have_hi", pl.lit(HISTORY_START))).alias("lo"))
        .filter(pl.col("lo") <= pl.col("hi"))
        .select("ticker", "cusip", "lo", "hi")
        .sort("lo", "ticker")
    )


def stored_last() -> dict[str, dt.date]:
    """Last date md.index_eod_3pm holds per ticker."""
    raw = query_db("SELECT ticker, max(ts)::date AS hi FROM md.index_eod_3pm GROUP BY 1")
    return dict(zip(raw["ticker"], raw["hi"]))


def fetch_3pm(bbg: Bbg, batch: pl.DataFrame) -> pd.DataFrame:
    """BBT3 yields for a batch of spans, each kept to its own days: ts, ticker, cusip, px_last."""
    data = bbg.bdh([f"{c}@{SOURCE} Govt" for c in batch["cusip"]], ["YLD_YTM_MID"],
                   start=batch["lo"].min(), end=batch["hi"].max())
    frames = []
    for span in batch.iter_rows(named=True):
        df = data.get(f"{span['cusip']}@{SOURCE} Govt")
        if df is None or df.empty or "YLD_YTM_MID" not in df.columns:
            continue
        df = df.reset_index().rename(columns={"date": "ts", "YLD_YTM_MID": "px_last"})
        df["ts"] = pd.to_datetime(df["ts"]).dt.date
        df = df[(df["ts"] >= span["lo"]) & (df["ts"] <= span["hi"])]
        frames.append(df.assign(ticker=span["ticker"], cusip=span["cusip"])[["ts", "ticker", "cusip", "px_last"]])
    return pd.concat(frames, ignore_index=True).dropna() if frames else pd.DataFrame()


def upsert(conn, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    rows = [(r.ts, r.ticker, r.cusip, float(r.px_last), SOURCE) for r in df.itertuples(index=False)]
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO md.index_eod_3pm (ts, ticker, cusip, px_last, source) VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (ticker, ts) DO UPDATE SET
              cusip = EXCLUDED.cusip, px_last = EXCLUDED.px_last,
              source = EXCLUDED.source, updated_at = now()
            """,
            rows,
        )
    conn.commit()
    return len(rows)


def main() -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="pull the whole history again")
    args = parser.parse_args()
    today = dt.date.today()
    with psycopg.connect(DB_DSN) as conn:
        ensure_table(conn)

        # which issue is the generic on which days, and what is missing from storage
        spans = otr_spans(load_issues(), today)
        todo = pulls_needed(spans, {} if args.full else stored_last())
        print(f"{todo.height} on-the-run spans need 3pm yields.")
        if todo.is_empty():
            return {"spans": spans, "todo": todo, "rows": 0}

        # pull and store, batches of spans that sit next to each other in time
        bbg = Bbg()
        rows = 0
        for i in range(0, todo.height, BATCH_SIZE):
            rows += upsert(conn, fetch_3pm(bbg, todo.slice(i, BATCH_SIZE)))

    print(f"Upserted {rows} rows into md.index_eod_3pm")
    return {"spans": spans, "todo": todo, "rows": rows}


if __name__ == "__main__":
    main()
