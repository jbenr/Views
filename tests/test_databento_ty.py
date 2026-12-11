"""Estimate every trade for the six Treasury futures, with cost checks before pulls.

Setup (PowerShell):
    pip install databento python-dotenv
    Set DATABENTO_API_KEY in the repository root .env file.

Estimate only (default):
    python test_databento_ty.py --start 2024-05-21 --end 2024-05-22
Estimate, then ask for confirmation before downloading:
    python test_databento_ty.py --start 2024-05-21 --end 2024-05-22 --download

ZT = 2-year, ZF = 5-year, ZN = 10-year, TN = Ultra 10-year,
ZB = Treasury bond, UB = Ultra Treasury bond.
Parent .FUT symbols cover all expiries AND associated futures spreads, not options.
Uses individual trade records, with no row limit or front-contract filter.
Times default to UTC; start is inclusive and end exclusive.
No API calls occur during import or pytest collection.
"""

import argparse
import math
import os
from pathlib import Path


TREASURY_SYMBOLS = ["ZT.FUT", "ZF.FUT", "ZN.FUT", "TN.FUT", "ZB.FUT", "UB.FUT"]


def estimate_and_pull(client, request, *, download=False, confirm=input):
    """Fail closed if quoting fails; use identical filters for quote and pull."""
    print(f"Request: {request}")
    cost = float(client.metadata.get_cost(**request))
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("Invalid cost estimate; download blocked.")
    print(f"Estimated cost: USD {cost:.10f} (estimate, not a billing cap)")
    if not download:
        print("Estimate only. Use --download to request a confirmed pull.")
        return None
    if confirm("Type DOWNLOAD to approve this request at the estimated cost: ").strip() != "DOWNLOAD":
        print("Cancelled; no data downloaded.")
        return None
    return client.timeseries.get_range(**request)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", required=True, help="Inclusive start, UTC unless offset specified")
    parser.add_argument("--end", required=True, help="Exclusive end, UTC unless offset specified")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("databento_ty.dbn"))
    args = parser.parse_args()
    from datetime import datetime, timezone

    try:
        start, end = (datetime.fromisoformat(value.replace("Z", "+00:00")) for value in (args.start, args.end))
        start = start.replace(tzinfo=timezone.utc) if start.tzinfo is None else start
        end = end.replace(tzinfo=timezone.utc) if end.tzinfo is None else end
    except ValueError:
        parser.error("Use ISO dates or timestamps, e.g. 2024-05-21 or 2024-05-21T15:00:00Z.")
    if start >= end:
        parser.error("--end must be later than --start.")
    if args.download and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("Output must be a new file in an existing directory.")
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        parser.error("Set DATABENTO_API_KEY in the repository .env or your environment first.")
    import databento as db

    request = dict(
        dataset="GLBX.MDP3",
        schema="trades",
        symbols=TREASURY_SYMBOLS.copy(),
        stype_in="parent",
        start=start.isoformat(),
        end=end.isoformat(),
    )
    print("All six Treasury futures: all expiries, including associated futures spreads.")
    print("Full trade records; no row limit. The estimate below covers the combined request.")
    data = estimate_and_pull(db.Historical(api_key), request, download=args.download)
    if data is not None:
        data.to_file(args.output)
        print(f"Saved to {args.output.resolve()}")


def test_cost_guard():
    """Offline: quote first, no default pull, explicit approval, same filters."""
    from unittest.mock import Mock

    client = Mock()
    client.metadata.get_cost.return_value = 0.125
    request = {"dataset": "GLBX.MDP3", "symbols": ["ZN.v.0"]}
    estimate_and_pull(client, request)
    estimate_and_pull(client, request, download=True, confirm=lambda _: "no")
    client.timeseries.get_range.assert_not_called()
    client.reset_mock()
    estimate_and_pull(client, request, download=True, confirm=lambda _: "DOWNLOAD")
    assert [call[0] for call in client.mock_calls] == ["metadata.get_cost", "timeseries.get_range"]
    client.metadata.get_cost.assert_called_once_with(**request)
    client.timeseries.get_range.assert_called_once_with(**request)


def test_failed_quote_blocks_download():
    from unittest.mock import Mock
    import pytest

    for quote in [float("nan"), float("inf"), -1, RuntimeError("Quote unavailable")]:
        client = Mock()
        if isinstance(quote, Exception):
            client.metadata.get_cost.side_effect = quote
        else:
            client.metadata.get_cost.return_value = quote
        with pytest.raises((ValueError, RuntimeError)):
            estimate_and_pull(client, {}, download=True, confirm=lambda _: "DOWNLOAD")
        client.timeseries.get_range.assert_not_called()


if __name__ == "__main__":
    main()
