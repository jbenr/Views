"""Headline Treasury market for the overview: yields, curves and flies, each with its
last level and its 1d, 1m and YTD moves.

Pulled from the md.index_eod generics on the overview's Ref and cached to
store/live_data/headline.parquet. A page load reads only that cache, as the
signals do, so the page never waits on the database.
"""

from __future__ import annotations

import datetime as dt
import os
import json
import re
import threading
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import polars as pl

from utils.futures_implied import CLOSE_IN, TENORS, combo_error_sd, errors, last_close, otr_yield, root_history
from utils.helpers import query_db
from utils.market_data import long_to_wide

YIELDS = {
    "2y": "USGG2YR Index", "3y": "USGG3YR Index", "5y": "USGG5YR Index", "7y": "USGG7YR Index",
    "10y": "USGG10YR Index", "20y": "USGG20YR Index", "30y": "USGG30YR Index",
}
# Bloomberg's own curve tickers, as the curve signals use: they can differ from the
# difference of the two generics by a few tenths of a bp
CURVES = {
    "2s5s": "USYC2Y5Y Index", "2s10s": "USYC2Y10 Index", "5s7s": "USYC5Y7Y Index",
    "7s10s": "USYC7Y10 Index", "5s30s": "USYC5Y30 Index", "10s30s": "USYC1030 Index",
}
TICKERS = {**YIELDS, **CURVES}
FLIES = [("2y", "5y", "10y"), ("5y", "7y", "10y"), ("5y", "10y", "30y"), ("7y", "10y", "30y")]

# Example only: no live trades are wired to the dashboard yet. Name -> direction.
HELD = {"10s30s": "long"}
HELD_IS_EXAMPLE = True


def _name(*legs: str) -> str:
    """('7y', '10y', '30y') -> '7s10s30s', the panel catalog's names."""
    return "".join(f"{leg[:-1]}s" for leg in legs)


def _cache_path() -> Path:
    store = os.getenv("VIEWS_STORE_DIR", str(Path(__file__).resolve().parents[1] / "store"))
    return Path(store) / "live_data" / "headline.parquet"


def pull(today: dt.date | None = None) -> pl.DataFrame:
    """Fresh yields and curves (bps) since December of last year, enough for YTD and 1m, cached.
    wake=False: the overview must not hang on a sleeping database."""
    today = today or dt.date.today()
    long_df = query_db(
        "SELECT ts, ticker, px_last::float AS px, updated_at, is_live "
        "FROM md.index_eod WHERE ticker = ANY(%s) AND ts >= %s ORDER BY ts",
        params=[list(TICKERS.values()), dt.date(today.year - 1, 12, 1)],
        wake=False,
    )
    frame = long_to_wide(long_df, TICKERS, bps_cols=list(YIELDS))  # curve tickers are quoted in bps already
    # Store provenance with the prices so a later DB/cache refresh cannot make
    # yesterday's quote appear freshly observed. Ignore rows without a price.
    long_frame = pl.from_pandas(long_df) if not isinstance(long_df, pl.DataFrame) else long_df
    latest = (long_frame.filter(pl.col("px").is_not_null() & pl.col("px").cast(pl.Float64).is_finite())
              .sort("ts").unique("ticker", keep="last"))
    source = latest.select("ticker", "ts", "updated_at", "is_live").to_dicts()
    frame = frame.with_columns(pl.lit(json.dumps(source, default=str)).alias("_source_rows"))
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}.parquet")
    try:
        frame.write_parquet(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    pull_implied(today)
    return frame


def source_stamp(frame: pl.DataFrame) -> str:
    """Describe the provider update of the displayed rows, never cache mtime."""
    if frame.is_empty() or "_source_rows" not in frame.columns:
        return f"Data as of {asof(frame) or 'unknown'} · source update time unavailable; click Ref to load it"
    source = json.loads(frame["_source_rows"][0])
    if not source:
        return "Data as of unknown · no source prices available"
    dates = sorted({str(row["ts"])[:10] for row in source})
    bars = dates[0] if len(dates) == 1 else f"{dates[0]} – {dates[-1]} (mixed dates)"
    times = []
    for row in source:
        try:
            stamp = dt.datetime.fromisoformat(row["updated_at"])
            if stamp.tzinfo is not None:
                times.append(stamp.astimezone(ZoneInfo("America/New_York")))
        except (TypeError, ValueError):
            pass
    # Historical bars have a date, not a precise observation time; live rows
    # use the time Bloomberg's snapshot was written to the source database.
    mode = "live snapshot" if all(r["is_live"] for r in source) else "EOD / mixed snapshot"
    if not times:
        return f"Data as of {bars} · Bloomberg update time unavailable"
    start, end = min(times), max(times)
    fmt = "%b %d, %Y %I:%M:%S %p %Z"
    updated = start.strftime(fmt) if start == end else f"{start.strftime(fmt)} – {end.strftime(fmt)}"
    missing = len(source) - len(times)
    suffix = f" · {missing} source timestamps unavailable" if missing else ""
    return f"Data as of {bars} · Bloomberg {mode} saved {updated}{suffix}"


def cached() -> tuple[pl.DataFrame | None, dt.datetime | None]:
    """The last pull and when it was written, or (None, None) before the first Ref."""
    path = _cache_path()
    if not path.exists():
        return None, None
    return pl.read_parquet(path), dt.datetime.fromtimestamp(path.stat().st_mtime)


def _moves(ts: pl.Series, level: pl.Series, name: str) -> dict:
    """Last level and its change over the last bar, ~1 month and the year to date."""
    frame = pl.DataFrame({"ts": ts, "level": level}).drop_nulls()
    if frame.is_empty():
        return dict(name=name, last=None, d1=None, m1=None, ytd=None)
    last_ts, last = frame["ts"][-1], frame["level"][-1]

    def since(cutoff):
        earlier = frame.filter(pl.col("ts") <= cutoff)["level"]
        return last - earlier[-1] if len(earlier) else None

    prior = frame["level"][-2] if len(frame) > 1 else None
    return dict(name=name, last=last, d1=None if prior is None else last - prior,
                m1=since(last_ts - dt.timedelta(days=30)), ytd=since(dt.date(last_ts.year - 1, 12, 31)))


def board(frame: pl.DataFrame) -> dict[str, list[dict]]:
    """Yields, curves and flies as rows of {name, last, d1, m1, ytd, held}. Yields' last
    is in percent; every other number is bps. Flies are 2*belly - wings (positive =
    belly cheap), the catalog's convention."""
    ts = frame["ts"]

    def rows(series: list[tuple[str, pl.Series]]) -> list[dict]:
        return [{**_moves(ts, s, name), "held": HELD.get(name)} for name, s in series]

    have = [k for k in TICKERS if k in frame.columns]
    yields = rows([(k, frame[k]) for k in YIELDS if k in have])
    for row in yields:
        row["last"] = None if row["last"] is None else row["last"] / 100
    curves = rows([(k, frame[k]) for k in CURVES if k in have])
    flies = rows([(_name(a, b, c), 2 * frame[b] - frame[a] - frame[c]) for a, b, c in FLIES
                  if a in have and b in have and c in have])
    return {"yields": yields, "curves": curves, "flies": flies}


def asof(frame: pl.DataFrame) -> dt.date | None:
    """The newest bar any headline series has."""
    return None if frame.is_empty() else frame["ts"][-1]


# ── futures-implied board ─────────────────────────────────────────────────────
# The same yields, curves and flies read off live futures through each contract's
# basis to its on-the-run issue (utils.futures_implied). The basis is taken at the
# last 3pm close and cached on Ref; live prices come from the IBKR quotes.

IMPLIED_LOOKBACK = dt.timedelta(days=400)  # a year of daily errors, plus the close before it
IMPLIED_RETRY = dt.timedelta(minutes=15)  # how often a stale basis tries the database again
_implied_memo: dict = {}
_implied_refresh = {"lock": threading.Lock(), "tried": None, "thread": None}


def _implied_path() -> Path:
    return _cache_path().with_name("futures_implied.json")


def implied_weights() -> dict[str, dict[str, dict[str, float]]]:
    """The board's lines that futures cover, each as tenor weights: a yield is itself,
    a curve long minus short, a fly 2*belly - wings. No future reads the 3y."""
    def tenors(name):
        return [f"{n}y" for n in re.findall(r"\d+", name)]

    curves = {k: dict(zip(tenors(k), (-1.0, 1.0))) for k in CURVES if set(tenors(k)) <= set(TENORS)}
    flies = {_name(a, b, c): {a: -1.0, b: 2.0, c: -1.0} for a, b, c in FLIES if {a, b, c} <= set(TENORS)}
    return {"yields": {k: {k: 1.0} for k in YIELDS if k in TENORS}, "curves": curves, "flies": flies}


def pull_implied(today: dt.date | None = None) -> dict:
    """Each listed contract's basis at the last 3pm close, and every line's typical
    error (sd over the last year, in bp, of the settle read through the prior close's
    basis against the 3pm yield), cached for the live board."""
    today = today or dt.date.today()
    start = (today - IMPLIED_LOOKBACK).isoformat()
    contracts, errs = [], None
    for tenor, root in TENORS.items():
        hist = root_history(root, start)
        contracts += [{"tenor": tenor, "root": root, "contract": r["contract"], "ts": r["ts"].isoformat(),
                       "cusip": r["cusip"], "coupon": r["coupon"], "maturity": r["maturity"].isoformat(),
                       "cf": r["cf"], "settle": r["fut_px"], "otr_close_px": r["otr_px"], "basis": r["basis"],
                       "y_close": r["y_otr"]}
                      for r in last_close(hist).iter_rows(named=True)]
        err = errors(hist).rename({"err_bp": tenor})
        errs = err if errs is None else errs.join(err, on="ts", how="full", coalesce=True)
    year = errs.filter(pl.col("ts") > errs["ts"].max() - dt.timedelta(days=365))
    err_sd = {name: combo_error_sd(year, w) for group in implied_weights().values() for name, w in group.items()}
    payload = {"contracts": contracts, "err_sd": err_sd}
    path = _implied_path()
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}.json")
    try:
        temporary.write_text(json.dumps(payload))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return payload


def implied_cached() -> dict | None:
    """The last `pull_implied`, read again only when the file changes: the live board asks every second."""
    path = _implied_path()
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    if _implied_memo.get("mtime") != mtime:
        _implied_memo.update(mtime=mtime, payload=json.loads(path.read_text()))
    return _implied_memo["payload"]


def expected_close(now: dt.datetime | None = None) -> dt.date:
    """The latest close that should be in: today once CLOSE_IN has passed in New York
    on a weekday, else the weekday before."""
    now = now or dt.datetime.now(ZoneInfo("America/New_York"))
    day = now.date() if now.time() >= CLOSE_IN else now.date() - dt.timedelta(days=1)
    while day.weekday() >= 5:
        day -= dt.timedelta(days=1)
    return day


def _pull_implied_quietly() -> None:
    try:
        pull_implied()
    except Exception:  # db down or the close not in yet: the board keeps its basis and says which close it is
        pass


def refresh_implied_if_stale(now: dt.datetime | None = None) -> bool:
    """Start `pull_implied` in the background when the cached basis predates the
    latest close, at most once per IMPLIED_RETRY, so the basis follows each new 3pm
    close without a Ref. True when a refresh was started."""
    now = now or dt.datetime.now(ZoneInfo("America/New_York"))
    cache = implied_cached()
    have = max((c["ts"] for c in cache["contracts"]), default=None) if cache else None
    if have is not None and dt.date.fromisoformat(have) >= expected_close(now):
        return False
    state = _implied_refresh
    with state["lock"]:
        busy = state["thread"] is not None and state["thread"].is_alive()
        if busy or (state["tried"] is not None and now - state["tried"] < IMPLIED_RETRY):
            return False
        state["tried"] = now
        state["thread"] = threading.Thread(target=_pull_implied_quietly, name="futures-implied", daemon=True)
        state["thread"].start()
    return True


def implied_board(cache: dict, prices: dict[str, float]) -> dict:
    """Yields, curves and flies from live futures prices ({Bloomberg contract: price}):
    rows of {name, level, chg, err}, levels as in `board` (yields %, the rest bps), chg
    against the 3pm close in bps, err the line's typical error in bps. Also the close
    the basis was taken at, and each tenor's working ("legs": the cached close row plus
    the live price, the on-the-run price it implies and that price's yield)."""
    now, close, legs = {}, {}, {}
    for c in cache["contracts"]:
        px = prices.get(c["contract"])
        if px is None:
            continue
        row = {**c, "ts": dt.date.fromisoformat(c["ts"]), "maturity": dt.date.fromisoformat(c["maturity"])}
        now[c["tenor"]], close[c["tenor"]] = otr_yield(px, row), c["y_close"]
        legs[c["tenor"]] = {**row, "px": px, "otr_px": px * c["cf"] + c["basis"], "y": now[c["tenor"]]}

    def line(name, weights):
        if not set(weights) <= set(now):
            return dict(name=name, level=None, chg=None, err=cache["err_sd"].get(name))
        level = sum(w * now[t] for t, w in weights.items())
        chg = sum(w * (now[t] - close[t]) for t, w in weights.items()) * 100
        return dict(name=name, level=level if len(weights) == 1 else level * 100, chg=chg,
                    err=cache["err_sd"].get(name))

    out = {group: [line(n, w) for n, w in lines.items()] for group, lines in implied_weights().items()}
    out["close"] = max((c["ts"] for c in cache["contracts"]), default=None)
    out["legs"] = legs
    return out
