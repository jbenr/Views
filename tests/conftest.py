"""Keep tests away from the user's real research settings, job records and store."""

import os
import tempfile

import pytest


def pytest_configure(config):
    # The store holds the trade journal, the registry and the ledger. A test that sets
    # VIEWS_STORE_DIR gets it back at teardown, but a background thread it started (the
    # IBKR session's event loop) can still write after that: without this, into the real
    # store. Every test run gets its own empty one.
    os.environ["VIEWS_STORE_DIR"] = tempfile.mkdtemp(prefix="views-test-store-")


@pytest.fixture(autouse=True)
def _isolated_research_state(tmp_path_factory, monkeypatch):
    # The app reads saved control values when building its layout and writes
    # them on every change; jobs record themselves on disk. Tests must neither
    # see the user's choices nor overwrite them.
    from research import jobs, preferences
    root = tmp_path_factory.mktemp("research_state")
    monkeypatch.setattr(preferences, "PREFERENCES", root / "preferences.json")
    monkeypatch.setattr(jobs, "JOBS", root / "jobs")
