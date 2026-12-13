import datetime as dt
import re
from zoneinfo import ZoneInfo

from tabulate import tabulate

try:
    import polars as pl
except ImportError:  # pragma: no cover - polars is a project dependency
    pl = None


def pdf(df):
    if pl is not None and isinstance(df, pl.DataFrame):
        df = df.to_pandas()
    elif pl is not None and isinstance(df, pl.Series):
        df = df.to_frame().to_pandas()
    print(tabulate(df, headers="keys", tablefmt="simple"))


def format_tsy_price(decimal_price, is_ticks=True, tick_32nds=0.125):
    """
    Convert decimal price to Treasury futures notation.

    tick_32nds is the contract's minimum tick in 32nds, used for rounding:
    1/8 for TU, 1/4 for FV, 1/2 for TY/UXY, 1 for US/WN.

    Examples:
        112.64062500 -> 112-20+
        112.625 -> 112-20  (if is_ticks=False)
        112.640625 -> 112-20+ (20.5/32)
        112.65625 -> 112-21  (21/32)
    """
    # Split into handles and fractional part
    handles = int(decimal_price)
    frac = decimal_price - handles

    if is_ticks:
        # Price is in ticks where 1 tick = 1/256 (32nds of 32nds, or 1/(32*8))
        # Convert to 32nds
        ticks = frac * 256  # total ticks
        thirty_seconds = ticks / 8  # convert to 32nds
    else:
        # Price already in 32nds (fractional part represents 32nds directly)
        thirty_seconds = frac * 32

    # Round to the nearest tick (default 1/8th of a 32nd), carrying into the handle
    eighth_of_32nd = round(thirty_seconds / tick_32nds) * tick_32nds
    if eighth_of_32nd >= 32:
        handles += 1
        eighth_of_32nd -= 32

    # Split into whole 32nds and the fraction
    whole_32nds = int(eighth_of_32nd)
    remainder = eighth_of_32nd - whole_32nds

    # Format the fractional part
    if abs(remainder - 0.5) < 0.001:  # it's a half (4/8)
        suffix = "+"
    elif abs(remainder - 0.25) < 0.001:  # it's 2/8
        suffix = "2"
    elif abs(remainder - 0.75) < 0.001:  # it's 6/8
        suffix = "6"
    elif abs(remainder) < 0.001:  # it's 0/8
        suffix = ""
    else:
        # Shouldn't happen after rounding to 1/8th, but just in case
        suffix = f"{int(remainder * 8)}"

    return f"{handles:03d}-{whole_32nds:02d}{suffix}"


def parse_tsy_price(text):
    """
    Treasury futures notation back to a decimal price; the inverse of format_tsy_price.

    The digit after the 32nds is eighths of a 32nd ("+" is a half). A plain decimal
    passes through. None when the text is neither.

    Examples:
        "110-16+" -> 110.515625
        "104-032" -> 104.0703125 (3 and 2/8 32nds)
        "110.5"   -> 110.5
    """
    text = str(text or "").strip()
    match = re.fullmatch(r"(\d+)-(\d{2})([+0-7]?)", text)
    if match:
        handles, thirty_seconds, eighth = match.groups()
        eighths = 4 if eighth == "+" else int(eighth or 0)
        if int(thirty_seconds) > 31:
            return None
        return int(handles) + (int(thirty_seconds) + eighths / 8) / 32
    try:
        value = float(text)
    except ValueError:
        return None
    return value if value == value else None


EASTERN = ZoneInfo("America/New_York")  # every time the desk reads is US Eastern


def eastern(value):
    """A timestamp -- a datetime, or ISO text as stored ('2026-12-11 15:00:00+00:00') -- as
    US Eastern time. Stored times are UTC: one with no zone is taken as UTC. None when
    missing or unreadable."""
    if value is None or value == "":
        return None
    try:
        when = value if isinstance(value, dt.datetime) else dt.datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return (when if when.tzinfo else when.replace(tzinfo=dt.timezone.utc)).astimezone(EASTERN)


def et(value, fmt="%Y-%m-%d %H:%M", missing="—"):
    """A timestamp as Eastern wall-clock text in `fmt`; `missing` without one."""
    when = eastern(value)
    return missing if when is None else when.strftime(fmt)
