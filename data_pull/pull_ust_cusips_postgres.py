#!/usr/bin/env python3
# pull_ust_cusips_postgres.py
#
# Full + incremental loader for Treasury auctions from TreasuryDirect (TA_WS securities
# search) -> sec.auctioned_securities, the table every UST reader here uses.
#
# The table's columns are Fiscal Data's (its auctions_query was the source until it
# stopped updating in Oct 2026). TreasuryDirect has the same auctions under its own
# field names; COLUMNS maps one to the other, each pair checked equal on every auction
# both sources held. Columns TreasuryDirect has no field for (tint_cusip_1/2,
# first_int_payment_date, the bidder breakdowns), or writes differently (auction_format,
# cpi_base_reference_period) or for which its field means something else (price_per100),
# keep what Fiscal Data stored and stay empty on new auctions. An upsert never blanks a
# stored value.
#
#   python pull_ust_cusips_postgres.py         # issued in the last WINDOW_BACK_DAYS, or announced
#   python pull_ust_cusips_postgres.py full    # every auction since HISTORY_START_YEAR

import os
import sys
from datetime import date, timedelta
from typing import List

import requests
import pandas as pd

try:
    import psycopg  # type: ignore
    _PSYCOPG_V3 = True
except ImportError:
    import psycopg2 as psycopg  # type: ignore
    _PSYCOPG_V3 = False


# ────────────────────────────────────────────────────────────────────────────────
# Config
# ────────────────────────────────────────────────────────────────────────────────

TD_URL = "https://www.treasurydirect.gov/TA_WS/securities/search"
DB_DSN = os.getenv("DB_DSN", "postgresql://benjils:snickers@raptor:5432/markets")
TABLE = os.getenv("AUCTIONS_TABLE", "sec.auctioned_securities")  # schema.table
HISTORY_START_YEAR = 1979
# The search filters on issue date. An auction's result lands before it issues, and
# announced auctions are listed with their coming issue date, so a window from a few
# weeks back to a few months ahead holds every row still changing.
WINDOW_BACK_DAYS = 45
WINDOW_AHEAD_DAYS = 120

# table column -> TreasuryDirect field
TIMESTAMP_COLUMNS = {
    "record_date": "issueDate",  # Fiscal Data's record_date is the issue date on every row
    "auction_date": "competitiveAuctionCloseDate",
    "issue_date": "issueDate",
    "maturity_date": "maturityDate",
    "dated_date": "datedDate",
}
FLOAT_COLUMNS = {
    "int_rate": "interestRate",
    "high_yield": "highYield",
    "low_yield": "lowYield",
    "avg_med_yield": "medianYield",
    "bid_to_cover_ratio": "bidToCoverRatio",
    "total_accepted": "grandTotalParAwarded",
    "total_tendered": "grandTotalParRecognized",
}
DATE_TEXT_COLUMNS = {  # text columns holding YYYY-MM-DD
    "announcemt_date": "announcementDate",
    "original_issue_date": "originalIssueDate",
    "original_dated_date": "originalDatedDate",
    "mat_date": "maturingDate",
    "frn_index_determination_date": "indexDeterminationDate",
}
TEXT_COLUMNS = {
    "security_type": "securityType",
    "security_term": "securityTerm",
    "original_security_term": "originalSecurityTerm",
    "reopening": "reopening",
    "floating_rate": "floatingRate",
    "inflation_index_security": "inflationProtected",
    "cash_management_bill_cmb": "cashManagementBill",
    "callable": "callable",
    "series": "series",
    "corpus_cusip": "corpusCusip",
    "strippable": "strippable",
    "min_strip_amt": "minimumAmountRequiredForStrips",
    "int_payment_frequency": "frequencyOfInterestPayments",
    "first_int_period": "firstInterestPaymentLength",
    "std_int_payment_per1000": "standardInterestPayment",
    "back_dated": "datedDateDifferentFromIssueDate",
    "offering_amt": "offeringAmount",
    "currently_outstanding": "currentlyOutstanding",
    "soma_holdings": "somaHoldings",
    "high_price": "highPrice",
    "high_discnt_rate": "highRate",
    "low_discnt_rate": "lowRate",
    "avg_med_discnt_rate": "medianRate",
    "high_investment_rate": "investmentRate",
    "high_discnt_margin": "highDiscountMargin",
    "low_discnt_margin": "lowDiscountMargin",
    "avg_med_discnt_margin": "medianDiscountMargin",
    "spread": "spread",
    "frn_index_determination_rate": "indexDeterminationRate",
    "index_ratio_on_issue_date": "indexRatioOnIssueDate",
    "ref_cpi_on_issue_date": "referenceCpiOnIssueDate",
    "ref_cpi_on_dated_date": "referenceCpiOnOriginalDatedDate",
    "tiin_conversion_factor_per1000": "tiinConversionFactor",
    "closing_time_comp": "competitiveAuctionCloseTime",
    "closing_time_noncomp": "noncompetitiveAuctionCloseTime",
    "announcemtd_cusip": "announcedAsCusip",
    "pdf_filenm_announcemt": "treasuryOfferingAnnouncementPressReleaseFileName",
    "pdf_filenm_comp_results": "treasuryAuctionResultsPressReleaseFileName",
    "pdf_filenm_noncomp_results": "treasuryNoncompetitiveAuctionResultsPressReleaseFileName",
    "xml_filenm_announcemt": "treasuryOfferingAnnouncementXmlFileName",
    "xml_filenm_comp_results": "treasuryAuctionResultsXmlFileName",
}

# Split schema + table safely, and build a properly-quoted qualified name.
if "." not in TABLE:
    raise ValueError(f"TABLE must be schema-qualified like 'sec.auctioned_securities', got: {TABLE!r}")
SCHEMA, TABLE_NAME = TABLE.split(".", 1)


def qname() -> str:
    """Quoted schema-qualified table name: "sec"."auctioned_securities"."""
    return f'"{SCHEMA}"."{TABLE_NAME}"'


# ────────────────────────────────────────────────────────────────────────────────
# DB helpers
# ────────────────────────────────────────────────────────────────────────────────

def get_conn():
    return psycopg.connect(DB_DSN)


def _pg_type(dtype) -> str:
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "TIMESTAMPTZ"
    if pd.api.types.is_integer_dtype(dtype):
        return "BIGINT"
    if pd.api.types.is_float_dtype(dtype):
        return "DOUBLE PRECISION"
    if pd.api.types.is_bool_dtype(dtype):
        return "BOOLEAN"
    return "TEXT"


def _ensure_schema_and_indexes(conn, df: pd.DataFrame) -> None:
    """Create schema/table (columns inferred from df) + a few useful indexes."""
    cols = [f'"{name}" {_pg_type(dtype)}' for name, dtype in df.dtypes.items()]
    ddl_schema = f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA}";'
    ddl_table = f'CREATE TABLE IF NOT EXISTS {qname()} ({", ".join(cols)});'

    with conn.cursor() as cur:
        cur.execute(ddl_schema)
        cur.execute(ddl_table)

        # Index names should avoid dots; use schema_table prefix.
        idx_prefix = f"{SCHEMA}_{TABLE_NAME}"

        if {"cusip", "auction_date"}.issubset(df.columns):
            cur.execute(
                f'CREATE UNIQUE INDEX IF NOT EXISTS idx_{idx_prefix}_cusip_auction_date '
                f'ON {qname()}("cusip","auction_date");'
            )
        if "cusip" in df.columns:
            cur.execute(
                f'CREATE INDEX IF NOT EXISTS idx_{idx_prefix}_cusip '
                f'ON {qname()}("cusip");'
            )
        if "auction_date" in df.columns:
            cur.execute(
                f'CREATE INDEX IF NOT EXISTS idx_{idx_prefix}_auction_date '
                f'ON {qname()}("auction_date");'
            )

    conn.commit()


def _get_db_columns(conn) -> List[str]:
    """List columns in the target table using schema+table filters (correct for schema-qualified names)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s
            ORDER BY ordinal_position
            """,
            (SCHEMA, TABLE_NAME),
        )
        return [r[0] for r in cur.fetchall()]


def _insert_dataframe(conn, df: pd.DataFrame) -> int:
    """
    Insert rows from df into the target table.
    - Only inserts columns that exist in DB (ignores extras).
    - Uses ON CONFLICT (cusip, auction_date) DO UPDATE when possible; a value the
      source leaves empty keeps what is stored.
    Returns rows inserted (best-effort; rowcount can be driver-dependent).
    """
    if df.empty:
        return 0

    db_cols = _get_db_columns(conn)
    cols = [c for c in db_cols if c in df.columns]
    if not cols:
        return 0

    df = df[cols]
    col_list = ", ".join(f'"{c}"' for c in cols)
    placeholders = "(" + ",".join(["%s"] * len(cols)) + ")"

    conflict = ""
    if {"cusip", "auction_date"}.issubset(cols):
        update_cols = [c for c in cols if c not in {"cusip", "auction_date"}]
        assignments = ", ".join(
            f'"{c}" = COALESCE(EXCLUDED."{c}", {qname()}."{c}")' for c in update_cols
        )
        conflict = f' ON CONFLICT ("cusip","auction_date") DO UPDATE SET {assignments}'

    sql = f"INSERT INTO {qname()} ({col_list}) VALUES {placeholders}{conflict};"

    rows = [tuple(None if pd.isna(v) else v for v in row) for row in df.to_numpy()]

    with conn.cursor() as cur:
        cur.executemany(sql, rows)
        inserted = cur.rowcount  # may be -1 in some drivers; still okay as a signal
    conn.commit()
    return inserted


# ────────────────────────────────────────────────────────────────────────────────
# API helpers
# ────────────────────────────────────────────────────────────────────────────────

def fetch_issued(start: date, end: date) -> pd.DataFrame:
    """TreasuryDirect's rows for securities issuing from start to end, announced ones included."""
    resp = requests.get(
        TD_URL,
        params={"format": "json", "startDate": start.isoformat(), "endDate": end.isoformat()},
        timeout=300,
    )
    resp.raise_for_status()
    return pd.DataFrame(resp.json())


def to_table(raw: pd.DataFrame) -> pd.DataFrame:
    """TreasuryDirect rows as table rows: one per (cusip, auction_date), the latest
    updated kept; empty strings become nulls."""
    if raw.empty:
        return pd.DataFrame()
    raw = (raw.replace("", None)
           .sort_values("updatedTimestamp")
           .drop_duplicates(["cusip", "competitiveAuctionCloseDate"], keep="last"))
    out = pd.DataFrame({"cusip": raw["cusip"].to_numpy()})
    for col, field in TIMESTAMP_COLUMNS.items():
        out[col] = pd.to_datetime(raw[field], errors="coerce").to_numpy()
    for col, field in FLOAT_COLUMNS.items():
        out[col] = pd.to_numeric(raw[field], errors="coerce").to_numpy()
    for col, field in DATE_TEXT_COLUMNS.items():
        out[col] = raw[field].str.slice(0, 10).to_numpy()
    for col, field in TEXT_COLUMNS.items():
        out[col] = raw[field].to_numpy()
    return out.dropna(subset=["cusip", "auction_date"]).reset_index(drop=True)


# ────────────────────────────────────────────────────────────────────────────────
# Modes
# ────────────────────────────────────────────────────────────────────────────────

def _upsert(df: pd.DataFrame, what: str) -> None:
    if df.empty:
        print(f"No auctions returned for {what}.", file=sys.stderr)
        sys.exit(1)
    with get_conn() as conn:
        _ensure_schema_and_indexes(conn, df)
        upserted = _insert_dataframe(conn, df)
    print(
        f"✅ {what}: {len(df)} auctions, "
        f"{df['auction_date'].min():%Y-%m-%d} to {df['auction_date'].max():%Y-%m-%d}\n"
        f"   Rows upserted into {SCHEMA}.{TABLE_NAME}: {upserted}"
    )


def full_refresh() -> None:
    """Every auction since HISTORY_START_YEAR, a year of issue dates per request."""
    today = date.today()
    print(f"📡 Fetching auctions issued {HISTORY_START_YEAR} to {today.year + 1} from TreasuryDirect …")
    raw = pd.concat(
        [fetch_issued(date(year, 1, 1), date(year, 12, 31)) for year in range(HISTORY_START_YEAR, today.year + 2)],
        ignore_index=True,
    )
    _upsert(to_table(raw), "Full refresh")


def incremental_update() -> None:
    """Auctions issued in the last WINDOW_BACK_DAYS or announced to issue in the next
    WINDOW_AHEAD_DAYS: new auctions, results and revisions."""
    today = date.today()
    start, end = today - timedelta(days=WINDOW_BACK_DAYS), today + timedelta(days=WINDOW_AHEAD_DAYS)
    print(f"📡 Fetching auctions issued {start} to {end} from TreasuryDirect …")
    _upsert(to_table(fetch_issued(start, end)), "Incremental update")


# ────────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────────

def main() -> None:
    mode = "incremental"
    if len(sys.argv) > 1 and sys.argv[1].lower() in {"full", "all", "refresh"}:
        mode = "full"
    (full_refresh if mode == "full" else incremental_update)()


if __name__ == "__main__":
    main()
