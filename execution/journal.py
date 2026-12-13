"""Durable local review queue and broker snapshot history, separate from research."""
import datetime as dt
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from utils.formatting import et


class TradeJournal:
    def __init__(self, path=None):
        self.path = Path(path) if path else Path(os.getenv(
            "VIEWS_STORE_DIR", str(Path(__file__).resolve().parents[1] / "store"))) / "execution.sqlite3"

    @contextmanager
    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, kind TEXT, created TEXT, payload TEXT)")
                yield db
        finally:
            db.close()

    def _save(self, kind, payload, key=None):
        key = key or str(uuid.uuid4())
        with self._connect() as db:
            db.execute("INSERT OR IGNORE INTO records VALUES (?, ?, ?, ?)",
                       (key, kind, dt.datetime.now(dt.timezone.utc).isoformat(), json.dumps(payload, allow_nan=False)))
        return key

    def save_plan(self, key, plan):
        """A contingent-legging plan (execution.legging), rewritten in place as its hedges go.
        A plan read back by records() carries the row's own id and created: they are not saved twice."""
        payload = {k: v for k, v in plan.items() if k not in ("id", "created")}
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO records VALUES (?, 'legging', ?, ?)",
                       (key, dt.datetime.now(dt.timezone.utc).isoformat(), json.dumps(payload, allow_nan=False)))

    def save_package(self, key, plan):
        """A package worked against its CIX (execution.package), rewritten in place as it goes."""
        payload = {k: v for k, v in plan.items() if k not in ("id", "created")}
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO records VALUES (?, 'package', ?, ?)",
                       (key, dt.datetime.now(dt.timezone.utc).isoformat(), json.dumps(payload, allow_nan=False)))

    def records(self, kind):
        with self._connect() as db:
            return [dict(id=r[0], created=r[1], **json.loads(r[2])) for r in db.execute(
                "SELECT id, created, payload FROM records WHERE kind=? ORDER BY created DESC", (kind,))]

    def flag(self, signal_id, module, signal_run=None, action="enter", reading=None):
        """A ticket for a signal: to enter its trade or to exit it, with the model's reading
        when it was raised. Its order_ref tags every order the ticket sends."""
        if not signal_id or not module:
            raise ValueError("A promoted signal and strategy module are required.")
        if action not in ("enter", "exit"):
            raise ValueError(f"action is enter or exit, not {action!r}")
        # One ticket per signal/run and action, even across duplicate browser clicks.
        name = f"views:{signal_id}:{signal_run}" + (":exit" if action == "exit" else "")
        key = str(uuid.uuid5(uuid.NAMESPACE_URL, name))
        return self._save("intent", dict(signal_id=signal_id, module=module, signal_run=signal_run,
                                         status="pending_review", order_ref=f"views:{key}", action=action,
                                         reading=reading), key)

    def save_orders(self, intent_id, signal_id, orders):
        """What was sent to the broker for a flagged signal: one record per submission."""
        return self._save("orders", dict(intent_id=intent_id, signal_id=signal_id, orders=orders))

    def save_snapshot(self, snapshot):
        # Retain executions when they disappear from TWS's recent-history window.
        for fill in snapshot.get("fills", []):
            if fill.get("exec_id"):
                self._save("fill", dict(fill, account=snapshot["account"]),
                           f"fill:{snapshot['account']}:{fill['exec_id']}")
        return self._save("snapshot", snapshot)

    def saved_fills(self, account):
        return [r for r in self.records("fill") if r["account"] == account]

    def nav_history(self, account):
        """The account's net liquidation at the last snapshot of each US Eastern day, oldest
        first: [(date text, value)]."""
        days = {}
        with self._connect() as db:
            rows = db.execute("SELECT payload FROM records WHERE kind='snapshot' ORDER BY created").fetchall()
        for (payload,) in rows:
            snapshot = json.loads(payload)
            if snapshot.get("account") != account:
                continue
            for row in snapshot.get("balances", []):
                if row.get("tag") == "NetLiquidation":
                    try:
                        days[et(snapshot["as_of"], "%Y-%m-%d")] = float(row["value"])
                    except (KeyError, TypeError, ValueError):
                        pass
                    break
        return sorted(days.items())

    def latest_snapshot(self):
        with self._connect() as db:
            row = db.execute("SELECT payload FROM records WHERE kind='snapshot' ORDER BY created DESC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None
