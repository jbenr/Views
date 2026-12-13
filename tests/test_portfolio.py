import asyncio
import os
import time
from types import SimpleNamespace as NS

import pytest

from execution.ibkr import IBKRConfig
from execution.journal import TradeJournal
from execution.portfolio import fetch_snapshot


class FakeIB:
    accounts = ["DU1"]
    fail = False
    def __init__(self):
        self.closed = False
    async def connectAsync(self, *args, **kwargs):
        assert kwargs["readonly"] is True
        if self.fail:
            raise ConnectionError("offline")
    def managedAccounts(self):
        return self.accounts
    async def reqAccountSummaryAsync(self):
        pass
    async def accountSummaryAsync(self):
        return [NS(account=a, tag="NetLiquidation", value="100", currency="USD") for a in ["DU1", "DU2"]]
    async def reqPositionsAsync(self):
        c = NS(conId=123, localSymbol="ZNZ6", symbol="ZN", secType="FUT", currency="USD",
               lastTradeDateOrContractMonth="202612", multiplier="1000")
        return [NS(account=a, contract=c, position=2, avgCost=110000) for a in ["DU1", "DU2"]]
    async def reqAllOpenOrdersAsync(self):
        return []
    async def reqAccountUpdatesAsync(self, account):
        pass
    def portfolio(self, account):
        c = NS(conId=123)
        return [NS(account=account, contract=c, position=2, marketPrice=111, unrealizedPNL=2000)]
    async def reqCompletedOrdersAsync(self, apiOnly):
        return []
    async def reqExecutionsAsync(self):
        return []
    def disconnect(self):
        self.closed = True


def test_snapshot_filtered_and_disconnected():
    ib = FakeIB()
    result = fetch_snapshot(IBKRConfig(account="DU1"), lambda: ib)
    assert ib.closed
    assert len(result["positions"]) == len(result["balances"]) == 1
    assert result["positions"][0]["strategy"] == "Unattributed"
    assert result["positions"][0]["avg_cost"] == 110
    assert result["positions"][0]["current_price"] == 111
    assert result["positions"][0]["unrealized_pnl"] == 2000
    assert result["as_of"].endswith("+00:00")


def test_snapshot_of_a_flat_account_does_not_wait_on_account_updates():
    """A position closed today stays in IBKR's positions at quantity 0 but leaves the
    portfolio; re-requesting account updates then never ends (seen 2026-12-11)."""
    class FlatIB(FakeIB):
        async def reqPositionsAsync(self):
            return [NS(account=p.account, contract=p.contract, position=0, avgCost=0)
                    for p in await super().reqPositionsAsync()]
        def portfolio(self, account):
            return []
        async def reqAccountUpdatesAsync(self, account):
            raise AssertionError("re-requested account updates for a flat account")

    result = fetch_snapshot(IBKRConfig(account="DU1"), FlatIB)
    assert [p["quantity"] for p in result["positions"]] == ["0"]


def test_account_selection_and_disconnect_on_error():
    ib = FakeIB()
    ib.accounts = ["DU1", "DU2"]
    with pytest.raises(ValueError, match="exactly one"):
        fetch_snapshot(IBKRConfig(), lambda: ib)
    assert ib.closed


def test_history_timeout_preserves_portfolio():
    class MissingHistoryIB(FakeIB):
        async def reqCompletedOrdersAsync(self, apiOnly):
            raise TimeoutError()
    ib = MissingHistoryIB()
    result = fetch_snapshot(IBKRConfig(account="DU1"), lambda: ib)
    assert len(result["positions"]) == 1
    assert result["completed_orders"] == []
    assert "Completed-order history" in result["warnings"][0]
    assert ib.closed
    ib.fail = True
    with pytest.raises(ConnectionError):
        fetch_snapshot(IBKRConfig(), lambda: ib)
    assert ib.closed


def test_reject_binding_client():
    with pytest.raises(ValueError, match="positive"):
        fetch_snapshot(IBKRConfig(client_id=0), FakeIB)


def test_refused_connection_reports_endpoint_and_setup():
    class RefusedIB(FakeIB):
        async def connectAsync(self, *args, **kwargs):
            raise ConnectionRefusedError("refused")
    ib = RefusedIB()
    with pytest.raises(ConnectionError, match="127.0.0.1:4002") as error:
        fetch_snapshot(IBKRConfig(port=4002), lambda: ib)
    assert "Socket Port" in str(error.value)
    assert ib.closed


def test_local_config_and_environment_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("VIEWS_STORE_DIR", str(tmp_path))
    for key in ("VIEWS_IB_HOST", "VIEWS_IB_PORT", "VIEWS_IB_CLIENT_ID", "VIEWS_IB_ACCOUNT"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "ibkr.json"
    path.write_text('{"port": 4001}', encoding="utf-8")
    assert IBKRConfig.from_env().port == 4001
    path.write_text('{"port": 4002}', encoding="utf-8")
    assert IBKRConfig.from_env().port == 4002
    monkeypatch.setenv("VIEWS_IB_PORT", "7497")
    assert IBKRConfig.from_env().port == 7497


def test_durable_flags_and_snapshot_history(tmp_path):
    journal = TradeJournal(tmp_path / "execution.sqlite3")
    first = journal.flag("strategy::variant", "strategy", "2026-11-04")
    assert journal.flag("strategy::variant", "strategy", "2026-11-04") == first
    assert len(journal.records("intent")) == 1
    journal.flag("strategy::other", "strategy", "2026-11-04")
    assert len(journal.records("intent")) == 2
    journal.save_snapshot({"account": "DU1", "as_of": "now"})
    assert TradeJournal(journal.path).latest_snapshot()["account"] == "DU1"
    assert journal.records("intent")[0]["status"] == "pending_review"


def test_positions_split_by_the_signal_whose_tickets_filled_them():
    from execution.grouping import attribute

    def fill(con_id, side, quantity, day, ref=None):
        return dict(con_id=con_id, side=side, quantity=f"{quantity}.0", time=f"2026-11-{day}:00+00:00",
                    order_ref=ref, exec_id=f"{con_id}{side}{day}")

    fills = [fill(1, "BOT", 1, "11 21:40", "87531086"),  # bought in TWS
             fill(1, "SLD", 12, "17 03:24", "views:a"), fill(2, "BOT", 17, "17 03:24", "views:a"),
             fill(1, "SLD", 12, "19 03:38", "views:b"), fill(3, "BOT", 7, "19 03:38", "views:b"),
             fill(2, "SLD", 33, "19 05:25", "views:a"), fill(3, "BOT", 9, "19 05:25", "views:a"),
             # b's first lot is sold in TWS, then b's ticket buys again
             fill(4, "BOT", 5, "20 10:00", "views:b"), fill(4, "SLD", 5, "21 10:00"),
             fill(4, "BOT", 5, "22 10:00", "views:b")]
    # contract 3 was sold in TWS with no snapshot saving the fills; contract 5 has no fill saved at all
    positions = [dict(con_id=1, quantity="-23.0"), dict(con_id=2, quantity="-16.0"), dict(con_id=4, quantity="5.0"),
                 dict(con_id=5, quantity="3.0")]
    owner = {"views:a": "a", "views:b": "b"}.get
    split = attribute(positions, fills[::-1] + fills[:1], owner)  # in any order, a fill saved twice counting once
    assert split == {1: {None: 1.0, "a": -12.0, "b": -12.0}, 2: {"a": -16.0}, 4: {"b": 5.0}, 5: {None: 3.0}}
    assert attribute([], [fill(1, "BOT", 2, "11 21:40", "views:a")], owner) == {}  # closed since: nothing held


def test_fills_persist_across_refreshes_and_stay_account_scoped(tmp_path):
    journal = TradeJournal(tmp_path / "journal.sqlite3")
    fill = dict(exec_id="e1", con_id=123, time="2026-11-04 15:00:00+00:00")
    for account in ("DU1", "DU1", "DU2"):
        journal.save_snapshot(dict(account=account, fills=[fill]))
    journal.save_snapshot(dict(account="DU1", fills=[]))
    assert len(journal.saved_fills("DU1")) == 1
    assert len(journal.saved_fills("DU2")) == 1
    assert journal.saved_fills("DU3") == []


class _Handlers(list):
    """Stands in for an ib_async event: `+=` a handler onto it, fire() calls them."""
    def __iadd__(self, handler):
        self.append(handler)
        return self

    def __isub__(self, handler):
        self.remove(handler)
        return self

    def fire(self):
        for handler in self:
            handler()


class SessionIB(FakeIB):
    readonly = False  # the default port is a paper one, where the session may trade

    def __init__(self):
        super().__init__()
        self.disconnectedEvent = _Handlers()
        self.errorEvent = _Handlers()
        self.placed = []
        self.refuse = set()  # localSymbols IBKR rejects, as it does spreads on a paper account
        self.trades = []

    async def connectAsync(self, *args, **kwargs):
        assert kwargs["readonly"] is self.readonly
        if self.fail:
            raise ConnectionError("offline")

    def placeOrder(self, contract, order):
        self.placed.append((contract.localSymbol, order.action, order.totalQuantity, order.lmtPrice, order.orderRef))
        order_id = len(self.placed)
        refused = contract.localSymbol in self.refuse
        if refused:  # IBKR says why as an error keyed by the order id
            for handler in list(self.errorEvent):
                handler(order_id, 201, "Order rejected - reason:Orders not supported for this contract type", contract)
        trade = NS(contract=contract, order=NS(orderId=order_id, permId=1000 + order_id), log=[], fills=[],
                   orderStatus=NS(status="Inactive" if refused else "Submitted", filled=0),
                   fillEvent=_Handlers(), statusEvent=_Handlers())
        self.trades.append(trade)
        return trade

    def openTrades(self):
        return [t for t in self.trades if t.orderStatus.status in ("PreSubmitted", "Submitted")]

    def fills(self):
        return [f for t in self.trades for f in t.fills]


def _wait(session, state, seconds=5):
    deadline = time.monotonic() + seconds
    while session.state != state and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session.state == state, session.status()


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    """A machine whose Gateway API port opens only once `up` is set; counts launches."""
    from execution import session
    box = NS(up=False, running=False, launches=0)

    async def port_open(host, port):
        return box.up

    def launch(port):
        box.launches += 1
        box.running = True

    monkeypatch.setenv("VIEWS_STORE_DIR", str(tmp_path))
    monkeypatch.setenv("VIEWS_IB_ACCOUNT", "DU1")
    monkeypatch.setattr(session, "port_open", port_open)
    monkeypatch.setattr(session, "gateway_running", lambda: box.running)
    monkeypatch.setattr(session, "launch_gateway", launch)
    monkeypatch.setattr(session, "auto_login", lambda *_: False)
    monkeypatch.setattr(session, "IBC_LIVE_CONFIG", tmp_path / "config-live.ini")  # never the real one
    monkeypatch.setattr(session, "stop_gateway", lambda: setattr(box, "running", False) or setattr(box, "up", False))
    monkeypatch.setattr(session, "POLL", 0.01)
    return box


def test_session_launches_gateway_once_then_connects_and_snapshots(gateway):
    from execution.session import Session
    ib = SessionIB()
    session = Session(lambda: ib)
    session.connect()
    _wait(session, "waiting")
    session.connect()  # a second click while waiting does nothing
    assert gateway.launches == 1 and "log in" in session.detail
    gateway.up = True
    _wait(session, "connected")
    assert session.account == "DU1"
    deadline = time.monotonic() + 5
    while not session.snapshot_as_of and time.monotonic() < deadline:
        time.sleep(0.01)
    assert TradeJournal().latest_snapshot()["as_of"] == session.snapshot_as_of
    first = session.snapshot_as_of
    session.refresh()
    assert session.snapshot_as_of != first
    ib.disconnectedEvent.fire()  # Gateway drops us
    assert session.state == "disconnected" and "closed" in session.detail
    with pytest.raises(ConnectionError):
        session.refresh()


def test_session_uses_running_gateway_and_cancel_stops_waiting(gateway):
    from execution.session import Session
    gateway.running = True  # sitting at its login window
    ib = SessionIB()
    session = Session(lambda: ib)
    session.connect()
    _wait(session, "waiting")
    session.disconnect()
    assert session.state == "disconnected" and gateway.launches == 0
    gateway.up = True
    time.sleep(0.1)
    assert session.state == "disconnected"  # the abandoned connect did not carry on


def test_session_close_gateway_disconnects_and_stops_it(gateway):
    from execution.session import Session
    gateway.up = gateway.running = True
    session = Session(lambda: SessionIB())
    session.connect()
    _wait(session, "connected")
    session.close_gateway()
    assert session.state == "disconnected" and session.detail == "IB Gateway closed."
    assert not gateway.running


def test_session_reports_failure_and_can_retry(gateway):
    from execution.session import Session
    gateway.up = True
    ib = SessionIB()
    ib.accounts = ["DU9"]  # not the configured account
    session = Session(lambda: ib)
    session.connect()
    _wait(session, "failed")
    assert "not available" in session.detail and ib.closed
    ib.accounts = ["DU1"]
    session.connect()
    _wait(session, "connected")
    session.disconnect()
    assert session.state == "disconnected"



def test_session_sends_orders_only_to_a_paper_account(gateway, monkeypatch):
    from execution.session import Session
    gateway.up = True
    ib = SessionIB()
    session = Session(lambda: ib)
    session.connect()
    _wait(session, "connected")
    session._tickers = {"ZN": NS(contract=NS(localSymbol="ZNZ6", conId=1), bid=110.5, ask=110.515625,
                                 bidSize=40, askSize=float("nan"), last=-1)}
    leg = dict(root="TY", action="BUY", quantity=2, limit=110.515625)
    with pytest.raises(ValueError, match="price tick"):
        session.submit([dict(leg, limit=110.51)], "views:x")
    with pytest.raises(ValueError, match="No streamed contract"):
        session.submit([dict(leg, root="WN")], "views:x")
    assert not ib.placed  # nothing goes out when any leg is bad
    [sent] = session.submit([leg], "views:x")
    assert ib.placed == [("ZNZ6", "BUY", 2, 110.515625, "views:x")] and sent["status"] == "Submitted"
    # the book it was sent into is kept with it, and fits the journal (no NaN)
    assert (sent["bid"], sent["ask"], sent["bid_size"], sent["ask_size"], sent["last"]) == (
        110.5, 110.515625, 40, None, None) and sent["sent"].endswith("+00:00")
    from dashboard.trades import _sent_table
    cells = str(_sent_table([sent], signal=False).to_plotly_json())
    assert "110-16 / 110-16+" in cells and "Bid / ask at send" in cells and "Signal" not in cells
    # an exchange-listed spread goes as one order on its own contract, priced off its own tick
    nob = NS(localSymbol="NOB 02-01 Z6", conId=9)
    session._listings = {"Z6": {"NOB": (nob, dict(contract="NOB 02-01 Z6", front_ratio=2, back_ratio=1,
                                                  tick=0.015625))}}
    session._spreads = {"NOB": NS(contract=nob, bid=-0.375, ask=-0.359375, bidSize=5, askSize=7, last=float("nan"))}
    spread = dict(kind="spread", contract="NOB 02-01 Z6", name="NOB", action="SELL", quantity=3, limit=-0.375)
    with pytest.raises(ValueError, match="price tick"):
        session.submit([dict(spread, limit=-0.37)], "views:y")
    [sent] = session.submit([spread], "views:y")
    assert ib.placed[-1] == ("NOB 02-01 Z6", "SELL", 3, -0.375, "views:y")
    assert (sent["bid"], sent["ask"], sent["last"]) == (-0.375, -0.359375, None)
    assert "-12.000" in str(_sent_table([sent], signal=False).to_plotly_json())
    # a refused spread holds back the package's outrights: nothing goes on half done
    ib.refuse.add("NOB 02-01 Z6")
    before, listeners = len(ib.placed), len(ib.errorEvent)
    nob_sent, held = session.submit([spread, leg], "views:z")
    assert ib.placed[before:] == [("NOB 02-01 Z6", "SELL", 3, -0.375, "views:z")]  # the TY leg never went
    assert nob_sent["status"] == "Inactive" and nob_sent["message"].startswith("201 Order rejected")
    assert (held["status"], held["order_id"], held["contract"]) == ("Not sent", None, "ZNZ6")
    assert "NOB 02-01 Z6 not accepted" in held["message"] and len(ib.errorEvent) == listeners  # listener removed
    assert "Not sent" in str(_sent_table([nob_sent, held], signal=False).to_plotly_json())
    session.disconnect()

    monkeypatch.setenv("VIEWS_IB_PORT", "4001")  # a live port: read-only, and submit refuses
    live = SessionIB()
    live.readonly = True
    session = Session(lambda: live)
    session.connect()
    _wait(session, "connected")
    assert not session.can_trade()
    with pytest.raises(PermissionError):
        session.submit([leg], "views:x")
    assert not live.placed


def test_live_mode_reconnects_read_only_on_the_live_port(gateway, monkeypatch):
    from execution.session import LIVE_PORT, Session
    gateway.up = True
    ib = SessionIB()
    session = Session(lambda: ib)
    session.connect()
    _wait(session, "connected")
    assert session.can_trade() and session.config().port == 7497  # the configured paper port
    live = SessionIB()
    live.readonly = True  # connectAsync asserts the session asks for read-only
    live.accounts = ["U7"]
    session._factory = lambda: live
    monkeypatch.delenv("VIEWS_IB_ACCOUNT")
    from execution import session as session_module
    monkeypatch.setattr(session_module, "env_value", os.getenv)  # the environment only, never the real .env
    monkeypatch.delenv("VIEWS_IB_LIVE_USER", raising=False)
    monkeypatch.setenv("VIEWS_IB_LIVE_PASS", "pw")
    with pytest.raises(RuntimeError, match="add VIEWS_IB_LIVE_USER to .env. Still on paper"):
        session.set_mode("live")  # no live login: refused before paper is touched
    assert session.state == "connected" and session.mode == "paper" and gateway.up  # Gateway never stopped
    monkeypatch.setenv("VIEWS_IB_LIVE_USER", "liveuser")
    session.set_mode("live")  # closes Gateway: it is logged in to paper
    assert session.config().port == LIVE_PORT and session.status()["mode"] == "live"
    gateway.up = True
    _wait(session, "connected")
    assert session.account == "U7" and not session.can_trade()
    with pytest.raises(PermissionError):
        session.submit([dict(root="TY", action="BUY", quantity=1, limit=110.5)], "views:x")
    with pytest.raises(ValueError):
        session.set_mode("demo")
    session.disconnect()


def test_live_ibc_config_carries_the_env_login_only_until_used(tmp_path, monkeypatch):
    from execution import session
    paper, live = tmp_path / "config.ini", tmp_path / "config-live.ini"
    paper.write_text("IbLoginId=paperuser\nIbPassword=paperpw\nTradingMode=paper\nAcceptNonBrokerageAccountWarning=yes\n",
                     encoding="utf-8")
    monkeypatch.setattr(session, "IBC_CONFIG", paper)
    monkeypatch.setattr(session, "IBC_LIVE_CONFIG", live)
    monkeypatch.setattr(session, "env_value", {"VIEWS_IB_LIVE_USER": "me", "VIEWS_IB_LIVE_PASS": r"p$w\1"}.get)
    session.write_live_config()
    assert live.read_text(encoding="utf-8") == ("IbLoginId=me\nIbPassword=p$w\\1\nTradingMode=live\n"
                                                "AcceptNonBrokerageAccountWarning=yes\n")
    assert "paperpw" in paper.read_text(encoding="utf-8")  # the paper config is untouched
    session.scrub_live_config()
    assert live.read_text(encoding="utf-8").startswith("IbLoginId=\nIbPassword=\nTradingMode=live\n")
    monkeypatch.setattr(session, "env_value", {}.get)
    with pytest.raises(RuntimeError, match="VIEWS_IB_LIVE_USER and VIEWS_IB_LIVE_PASS"):
        session.write_live_config()


def test_live_passcode_gate_locks_after_five_misses(tmp_path, monkeypatch):
    from dashboard.live_switch import PASSCODE_ENV, PasscodeGate, press
    from utils import helpers
    env = tmp_path / ".env"
    monkeypatch.delenv(PASSCODE_ENV, raising=False)
    monkeypatch.setattr(helpers, "ENV_FILE", env)
    monkeypatch.setattr(helpers.env_value, "__defaults__", (env,))
    now = [0.0]
    gate = PasscodeGate(clock=lambda: now[0])
    accepted, why = gate.check("1234")
    assert not accepted and "No live passcode" in why and gate.misses == 0  # unset is not a miss
    env.write_text("# broker\nexport VIEWS_LIVE_PASSCODE='482913'\n", encoding="utf-8")
    assert gate.check("482913") == (True, "")
    for left in (4, 3, 2, 1):
        assert gate.check("0000") == (False, f"Wrong passcode: {left} tries left.")
    assert "Locked for 15 min" in gate.check("0000")[1]
    assert not gate.check("482913")[0]  # even the right code waits out the lockout
    now[0] += 15 * 60
    assert gate.check("482913") == (True, "")
    digits = ""
    for key in ["4", "8", "2", "back", "clear", "9", "0"]:
        digits = press(digits, key)
    assert digits == "90" and press("1" * 12, "5") == "1" * 12


def test_quote_rows_and_futures_table_render():
    import datetime as dt
    import math
    from dashboard import futures
    from execution.quotes import quote_row
    ticker = NS(contract=NS(localSymbol="ZNZ6", conId=1), bid=110.5, ask=110.515625, last=110.515625, close=110.25,
                bidSize=120, askSize=math.nan, volume=5000, marketDataType=3,
                time=dt.datetime(2026, 11, 11, 15, 0, tzinfo=dt.timezone.utc))
    row = quote_row("ZN", ticker)
    assert row["change"] == pytest.approx(0.265625) and row["ask_size"] is None and row["delayed"]
    cells = str(futures._table([row]).to_plotly_json())
    assert "110-16+" in cells and "+8.50" in cells and "10:00:00" in cells and row["root"] == "TY"
    silent = quote_row("ZB", NS(contract=NS(localSymbol="ZBZ6", conId=2), bid=math.nan, ask=math.nan, last=math.nan,
                                close=math.nan, bidSize=math.nan, askSize=math.nan, volume=math.nan,
                                marketDataType=1, time=None))
    assert silent["last"] is None and silent["change"] is None
    futures._table([silent])


def test_tsy_prices_read_back_from_32nds():
    from utils.formatting import format_tsy_price, parse_tsy_price
    assert parse_tsy_price("110-16+") == 110.515625 and parse_tsy_price("104-032") == pytest.approx(104 + 3.25 / 32)
    assert parse_tsy_price(" 110.5 ") == 110.5 and parse_tsy_price("110-32") is None and parse_tsy_price("x") is None
    for price, tick in [(103.9921875, 0.25), (104.0703125, 0.25), (109.50390625, 0.125), (121.3125, 1)]:
        assert parse_tsy_price(format_tsy_price(price, is_ticks=False, tick_32nds=tick)) == pytest.approx(price)


def test_order_ticket_stats_follow_the_typed_size_and_limits():
    from dashboard.trades import _ticket_stats
    # a 5s7s steepener: buy FV, sell TY, $750/bp; FV $45/bp each, TY $62.5/bp each
    ticket = dict(target=750, exp_bps=4.0, roots={"FV": dict(weight=-1.0, dv01=45.0), "TY": dict(weight=1.0, dv01=62.5)},
                  legs=[dict(root="FV", action="BUY", bid=104.0, ask=104.0078125),
                        dict(root="TY", action="SELL", bid=110.5, ask=110.515625)])
    legs, stats = _ticket_stats(ticket, [17, 12], ["104-002", "110-16"])  # both at the far touch
    assert legs == ["-$765", "+$750"]
    text = str(stats.to_plotly_json())
    # package DV01 (765 + 750) / 2 = 757.5; each leg pays half its spread over mid at $1,000 a point:
    # FV 1/8 32nd on 17 ($66.41), TY 1/4 32nd on 12 ($93.75), $160.16 = 0.21 bp of 757.5
    assert "+$758" in text and "target $750" in text and "'29'" in text
    assert "+$160" in text and "+0.21 bp" in text and "+$3,030" in text
    _legs, blank = _ticket_stats(ticket, [17, 12], ["104-002", ""])
    assert "cost vs mid" in str(blank.to_plotly_json()) and "+$160" not in str(blank.to_plotly_json())


def test_spread_orders_leave_the_least_dv01_legged():
    from execution.ticket import spread_orders
    dv01 = {"TU": 38.0, "FV": 45.0, "TY": 62.5, "UXY": 80.0, "US": 130.0}
    # a steepener: buy 7 TU, sell 4 UXY; TUX trades 5:2, so one spread and 2 of each outright
    orders, left = spread_orders({"TU": 7, "UXY": -4}, dv01, {"TUX": ("TU", "UXY", 5, 2)})
    assert [(o["name"], o["action"], o["quantity"]) for o in orders] == [("TUX", "BUY", 1)]
    assert orders[0]["parts"] == [("TU", 5), ("UXY", -2)] and left == {"TU": 2, "UXY": -2}
    # a fly sold through two spreads sharing the belly: nothing left to leg
    orders, left = spread_orders({"FV": -3, "TY": 4, "US": -1}, dv01,
                                 {"FYT": ("FV", "TY", 3, 2), "NOB": ("TY", "US", 2, 1), "FOB": ("FV", "US", 3, 1)})
    assert sorted((o["name"], o["action"], o["quantity"]) for o in orders) == [("FYT", "SELL", 1), ("NOB", "BUY", 1)]
    assert left == {"FV": 0, "TY": 0, "US": 0}
    # the belly cannot feed both spreads twice over: the choice is the one leaving the least DV01
    orders, left = spread_orders({"FV": -6, "TY": 4, "US": -2}, dv01,
                                 {"FYT": ("FV", "TY", 3, 2), "NOB": ("TY", "US", 2, 1)})
    assert all(left[r] * s >= 0 for r, s in {"FV": -6, "TY": 4, "US": -2}.items())
    assert sum(abs(n) * dv01[r] for r, n in left.items()) == min(
        (6 - 3 * a) * 45 + (4 - 2 * a - 2 * b) * 62.5 + (2 - b) * 130
        for a in range(3) for b in range(3) if 2 * a + 2 * b <= 4)
    # same-way legs, or too few contracts for one spread: everything outright
    assert spread_orders({"TU": 5, "FV": 5}, dv01, {"TUF": ("TU", "FV", 1, 1)}) == ([], {"TU": 5, "FV": 5})
    assert spread_orders({"TY": 1, "US": -1}, dv01, {"NOB": ("TY", "US", 2, 1)}) == ([], {"TY": 1, "US": -1})


def test_legging_rules_size_price_and_pick_the_lead():
    from execution.legging import hedge_due, hedge_price, pick_lead, thin_hedges
    # 12 TY hedge against a 5-lot lead, filled 1, then 3, then all 5
    assert [hedge_due(f, 5, 12, s) for f, s in [(1, 0), (3, 2), (5, 7)]] == [2, 5, 5]
    assert hedge_due(2.5, 5, 7, 0) == 4 and hedge_due(0, 5, 12, 0) == 0  # half rounds up; nothing before a fill
    tick = 1 / 64
    assert hedge_price("BUY", 105.0, 105.015625, tick, 106.0) == 105.015625 + 2 * tick  # 2 ticks through the ask
    assert hedge_price("SELL", 105.0, 105.015625, tick, 104.9921875) == 104.9921875  # never past the cap
    assert hedge_price("BUY", None, None, tick, 105.5) == 105.5  # no market: the cap
    legs = [dict(contract="TYZ6", action="SELL", quantity=12, bid_size=900.0, ask_size=1000.0),
            dict(contract="UXYZ6", action="BUY", quantity=17, bid_size=150.0, ask_size=40.0),
            dict(contract="WNZ6", action="SELL", quantity=5, bid_size=20.0, ask_size=30.0)]
    assert pick_lead(legs) == 1  # 17 of 40 at the ask is the hardest to fill
    assert thin_hedges(legs, 2) == ["UXYZ6: 17 to fill vs 40 at the ask"][:0] and \
        thin_hedges([dict(legs[0], quantity=950)] + legs[1:], 1) == ["TYZ6: 950 to fill vs 900 at the bid"]
    assert pick_lead([dict(legs[0], bid_size=None)] + legs[1:]) == 0  # no size showing: hardest


def test_contingent_legging_hedges_each_lead_fill_and_resumes(gateway, monkeypatch):
    from execution import session as session_module
    from execution.session import Session
    from execution.journal import TradeJournal
    gateway.up = True
    ib = SessionIB()
    q = dict(bid=105.0, ask=105.015625, bidSize=900, askSize=800, last=105.0)
    streams = {"ZN": NS(contract=NS(localSymbol="ZNZ6", conId=1), **q),
               "UB": NS(contract=NS(localSymbol="UBZ6", conId=2), bid=120.0, ask=120.03125, bidSize=50,
                        askSize=60, last=120.0)}

    async def subscribe(_ib):  # the futures stream, as each connect subscribes it
        return dict(streams)

    monkeypatch.setattr(session_module, "subscribe", subscribe)
    session = Session(lambda: ib)
    session.connect()
    _wait(session, "connected")
    session._tickers = dict(streams)
    lead = dict(root="WN", action="SELL", quantity=4, limit=120.03125)
    hedge = dict(root="TY", action="BUY", quantity=10, cap=105.0625)
    rows = session.submit_contingent(lead, [hedge], "views:legs", "intent-1", "sig-1")
    assert [r["status"] for r in rows] == ["Submitted", "Waiting for lead"] and len(ib.placed) == 1  # lead only
    trade = ib.trades[0]

    def fill(exec_id, shares):
        trade.fills.append(NS(execution=NS(execId=exec_id, shares=shares, permId=trade.order.permId,
                                           orderId=trade.order.orderId)))
        for handler in list(trade.fillEvent):
            handler(trade, trade.fills[-1])

    fill("e1", 1)  # 1 of 4: 10/4 = 2.5 rounds to 3 TY, at the ask + 2 ticks of 1/64
    assert ib.placed[-1] == ("ZNZ6", "BUY", 3, 105.046875, "views:legs")
    fill("e1", 1)  # IBKR resending the same execution hedges nothing more
    assert len(ib.placed) == 2
    streams["ZN"].ask = 105.25  # the market runs: the hedge stops at its cap
    fill("e2", 2)
    assert ib.placed[-1] == ("ZNZ6", "BUY", 5, 105.0625, "views:legs")  # 3 of 4 filled: 8 of 10, 3 sent
    [plan] = TradeJournal().records("legging")
    assert plan["hedges"][0]["sent"] == 8 and not plan["done"]
    logged = [o for sub in TradeJournal().records("orders") for o in sub["orders"]]
    assert sorted(o["quantity"] for o in logged) == [3, 5] and all(o["role"] == "leg" for o in logged)

    # the dashboard restarts; the last lot fills while it is away; reconnecting catches up
    trade.fills.append(NS(execution=NS(execId="e3", shares=1, permId=trade.order.permId, orderId=trade.order.orderId)))
    trade.orderStatus.status = "Filled"
    session.disconnect()
    session.connect()
    _wait(session, "connected")
    deadline = time.monotonic() + 5
    while ib.placed[-1][2] != 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ib.placed[-1][:3] == ("ZNZ6", "BUY", 2)  # the last 2 of 10
    assert TradeJournal().records("legging")[0]["done"]
    session.disconnect()

    # a refused lead sends no hedge at all
    ib.refuse.add("UBZ6")
    session = Session(lambda: ib)
    session.connect()
    _wait(session, "connected")
    before = len(ib.placed)
    lead_row, held = session.submit_contingent(dict(lead, limit=105.0), [hedge], "views:no", "intent-2", "sig-1")
    assert lead_row["status"] == "Inactive" and held["status"] == "Not sent" and len(ib.placed) == before + 1
    session.disconnect()


def test_ticket_stats_count_a_spread_in_both_its_legs():
    from dashboard.sheet import usd
    from dashboard.trades import _ticket_stats
    ticket = dict(target=750, exp_bps=None, roots={"TY": dict(weight=1.0, dv01=62.5), "US": dict(weight=-1.0, dv01=130.0)},
                  legs=[dict(kind="spread", contract="NOB 02-01 Z6", action="SELL", parts=[["TY", -2], ["US", 1]],
                             tick=0.015625, bid=None, ask=None),
                        dict(root="TY", action="SELL", bid=110.5, ask=110.515625)])
    shown, stats = _ticket_stats(ticket, [3, 1], ["+12.500", "110-16"])
    # 3 spreads short 6 TY, long 3 US; the outright shorts one more TY
    assert shown == [usd(6 * 62.5 - 3 * 130), usd(62.5)]
    text = str(stats.to_plotly_json())
    assert "'10'" in text and "cost vs mid" in text and "+$" not in text.split("cost vs mid")[1].split("expected")[0]


def _moving_together(tenors, vol=6.0, correlation=0.98):
    """A covariance of daily yield moves (bp^2): each tenor `vol` bp a day, every pair correlated alike."""
    return {a: {b: vol ** 2 * (1.0 if a == b else correlation) for b in tenors} for a in tenors}


def test_ticket_legs_net_the_hedge_and_come_in_whole_contracts():
    from execution.ticket import contract_legs, yield_legs
    legs = yield_legs("7s10s30s", -1, "10y", 0.1)  # short the fly, belly hedge netted into the belly
    assert legs == pytest.approx({"7y": 1.0, "10y": -1.9, "30y": 1.0})
    assert yield_legs("5s7s", 1) == {"5y": -1.0, "7y": 1.0}
    dv01 = {"TY": dict(contract="TYZ6", dv01=50.0), "UXY": dict(contract="UXYZ6", dv01=80.0)}
    seven, ten, thirty = contract_legs(legs, 750, dv01, _moving_together(["7y", "10y", "30y"]))
    assert (seven["action"], seven["quantity"], seven["residual"]) == ("SELL", 15, 0.0)  # long the yield
    assert (ten["action"], ten["quantity"]) == ("BUY", 18) and ten["exact"] == pytest.approx(17.8125)
    assert ten["residual"] == pytest.approx(-1425 + 18 * 80)
    assert thirty["root"] == "WN" and thirty["quantity"] is None  # no $/bp for it: left unsized


def test_whole_contracts_are_solved_for_the_package_not_rounded_leg_by_leg():
    from execution.ticket import contract_legs
    dv01 = {"FV": dict(contract="FVZ6", dv01=50.0), "TY": dict(contract="TYZ6", dv01=50.0)}
    legs = {"5y": -1.0, "7y": 1.02}  # a steepener, 2% heavier in 7s
    five, seven = contract_legs(legs, 520, dv01, _moving_together(["5y", "7y"]))
    assert (five["exact"], seven["exact"]) == pytest.approx((10.4, -10.608))
    # rounding each leg (10 FV, 11 TY) would leave the package short $40/bp of duration; with
    # 5s and 7s moving together, 11 and 11 track the modelled steepener far better
    assert (five["signed"], seven["signed"]) == (11, -11)
    assert five["held"] + seven["held"] == pytest.approx(0.0)
    # yields moving independently make each leg its own problem: then rounding is the answer
    five, seven = contract_legs(legs, 520, dv01, _moving_together(["5y", "7y"], correlation=0.0))
    assert (five["signed"], seven["signed"]) == (10, -11)


def test_closest_whole_beats_every_other_whole_point_however_stretched_the_metric():
    import numpy as np
    from execution.ticket import closest_whole
    rng = np.random.default_rng(7)
    grid = np.array(np.meshgrid(*[np.arange(-10, 11)] * 3, indexing="ij")).reshape(3, -1).T
    for _ in range(40):
        loadings = rng.normal(size=(3, 3)) * [1.0, 0.2, 0.03]  # one big factor, two small: rates-like
        metric = loadings @ loadings.T
        centre = rng.uniform(-3, 3, size=3)
        found = closest_whole(centre, metric)
        miss = grid - centre
        every = np.einsum("ij,jk,ik->i", miss, metric, miss)
        assert (found - centre) @ metric @ (found - centre) <= every.min() + 1e-12


def _texts(node) -> list:
    """Every string a Dash component tree renders, in order."""
    if isinstance(node, str):
        return [node]
    if isinstance(node, (list, tuple)):
        return [text for child in node for text in _texts(child)]
    return _texts(getattr(node, "children", None) or [])


def test_order_log_groups_each_ticket_and_names_the_broker_records(tmp_path, monkeypatch):
    monkeypatch.setenv("VIEWS_STORE_DIR", str(tmp_path / "empty"))
    from dashboard import trades
    labels = {"sig-a": "A-LABEL", "sig-b": "B-LABEL"}
    rows = [dict(signal_id=s, module=s) for s in labels]
    empty = " ".join(_texts(trades.orders(rows, lambda row: labels[row["signal_id"]])))
    assert "No IBKR snapshot yet" in empty and "Nothing sent from here yet." in empty

    monkeypatch.setenv("VIEWS_STORE_DIR", str(tmp_path))
    journal = TradeJournal()
    a, b = journal.flag("sig-a", "sig-a", "2026-11-18"), journal.flag("sig-b", "sig-b", "2026-11-18")
    lead = dict(root="TU", action="BUY", quantity=21, limit=101.921875, role="lead", bid=101.921875,
                ask=101.92578125, contract="ZTZ6", order_id=127, status="Submitted", message="",
                sent="2026-11-19T04:58:09.149+00:00")
    journal.save_orders(a, "sig-a", [lead])
    journal.save_orders(b, "sig-b", [dict(lead, root="TY", contract="ZNZ6", limit=110.5, bid=110.5, ask=110.515625,
                                          order_id=128, sent="2026-11-19T05:00:00.000+00:00")])
    # ticket a's hedge goes out after ticket b, as a's lead fills
    journal.save_orders(a, "sig-a", [dict(lead, root="FV", action="SELL", quantity=31, limit=104.296875, role="leg",
                                          bid=104.296875, ask=104.3046875, contract="ZFZ6", order_id=133,
                                          status="PendingSubmit", sent="2026-11-19T05:25:27.793+00:00")])
    sent = trades._tickets(journal.records("orders"), labels)
    # the ticket with the latest activity first; within it the lead, then the hedge it set off
    assert [(r["signal"], r["role"], r["_first"]) for r in sent] == [
        ("A-LABEL", "lead", True), ("A-LABEL", "leg", False), ("B-LABEL", "lead", True)]
    log = _texts(trades._sent_table(sent, signal=True))
    assert log.count("A-LABEL") == 1 and log.count("B-LABEL") == 1  # a ticket's signal once, on its first row
    # Eastern: the hedge at 00:25 went the day after its lead, so it carries its date
    assert "2026-11-18 23:58:09" in log and "2026-11-19 00:25:27" in log and "101-29+" in log

    journal.save_snapshot(dict(
        as_of="2026-11-19T06:00:00+00:00", account="DU1", warnings=[], balances=[], positions=[], completed_orders=[],
        orders=[dict(symbol="ZNZ6", action="SELL", quantity="12.0", status="Submitted", filled="0.0",
                     remaining="12.0", avg_fill_price=0.0, order_ref=f"views:{b}")],
        fills=[dict(symbol="ZTZ6", side="BOT", quantity="21.0", price=101.921875, exec_id="e1", con_id=1,
                    time="2026-11-19 05:25:27+00:00", order_ref=f"views:{a}")]))
    section = _texts(trades.orders(rows, lambda row: labels[row["signal_id"]]))
    # IBKR's working order and its fill name the signal that sent them; quantities read whole, prices in 32nds
    assert section.count("B-LABEL") == 2 and section.count("A-LABEL") == 2
    assert "12" in section and "12.0" not in section and section.count("101-29+") >= 2
    assert "IBKR HISTORY" in section and not any(text.startswith("Nothing working") for text in section)


def test_signals_are_a_row_per_signal_with_enter_only_where_ibkr_holds_nothing(monkeypatch):
    import datetime as dt

    import polars as pl
    from dash import html

    from dashboard import trades
    days = [dt.date(2026, 12, 1), dt.date(2026, 12, 2)]
    # an oven setup from before fills were a setting: it decided on the close before its entry day
    state = dict(data=pl.DataFrame({"ts": days, "resid": [0.4, 0.7]}), strategy=NS(setup={}, feature="10y"),
                 params=dict(entry_signal="residual", entry_threshold=2.5),
                 signal_frame=pl.DataFrame({"ts": days, "signal": [2.66, 2.94]}))
    leg = dict(root="TY", action="SELL", quantity=12, contract="TYZ6", dv01=61.3, held=736.0, entry_px=None,
               last_px=105.71875, pnl=None, signed=-12, exact=-12.24, risk=750.0)

    def trade(signal, held, ibkr, side=-1):
        return dict(id=signal, module=signal, name=f"{signal} LABEL", held=held, state=state, ibkr=ibkr,
                    live=dict(exp_return=2.1, level=-25.5, resid=2.94, fair=-28.45, half_life=16.7),
                    pack=dict(side=side, package="7s10s30s − 0.11×10y", name="7s10s30s"),
                    rules=[dict(rule="time: half-life", now="day 3", exits_at="day 4", progress=0.8)] if held else [],
                    legs=[leg], why=None, held_dv01=755.0, fut_pnl=None if held is None else 120.0,
                    model_pnl=None if held is None else 1875.0, slip=None)

    held = dict(entry_date=dt.date(2026, 12, 2), pnl_bps=2.5, expected_return_bps=1.9, bars_held=3, entry_level=-25.5,
                target_lvl=None, entry_half_life=16.5)
    # a is on at IBKR; b calls for a trade and IBKR holds nothing for it; c is in the model's trade, flat at IBKR
    signals = [trade("a", held, {"TYZ6": -12.0}), trade("b", None, {}, side=1), trade("c", held, {})]
    # b calls for a trade: the exits an entry today would carry
    signals[1]["plan"] = [dict(rule="revert 25%", exits_at="resid 2.21bp (now 2.94)"),
                          dict(rule="time: half-life", exits_at="day 9")]
    heading, sheet = trades.signals(signals, {}, {}, "2026-12-03T03:36:48+00:00", 750.0)
    legend, on_row, enter_row, late_row, total = sheet.children
    assert "sd-trades" in sheet.className and isinstance(on_row, html.Details)
    assert "IBKR as of 2026-12-02 22:36 ET" in _texts(heading)[1] and "IBKR" in _texts(legend)
    assert {"Model bp", "Model $"} <= set(_texts(legend))
    head = _texts(on_row.children[0])
    assert head == ["SHORT", "7s10s30s − 0.11×10y", "2026-12-02", "on", "+2.5", "+$120", "$755", "+1.9", "3",
                    "time: half-life · 80%", "a LABEL"]
    assert on_row.children[0].children[9].style["color"] == trades.WARN  # an exit 75% along is flagged
    assert on_row.children[0].children[3].style is None  # on at IBKR, as the model has it
    button = enter_row.children[0].children[2].children
    assert button.id == {"type": "trade-enter", "signal": "b"} and _texts(enter_row.children[0])[0] == "LONG"
    assert "+2.1" in _texts(enter_row.children[0])  # a new entry's expected return, at today's reading
    assert "revert 25% · out by day 9" in _texts(enter_row.children[0])  # its exit plan, where a trade's next exit goes
    assert {"exit plan, for an entry at today's reading", "resid 2.21bp (now 2.94)"} <= set(_texts(enter_row.children[1]))
    assert _texts(enter_row.children[0])[3] == "flat"
    assert enter_row.children[0].children[3].style["color"] == trades.WARN
    # the model has been in c since 12-02 but IBKR holds none of it: Enter, saying so
    late = late_row.children[0].children[2].children
    assert late.id == {"type": "trade-enter", "signal": "c"} and "2026-12-02" in late.title
    opened = _texts(on_row.children[1])
    assert "Entry px" in opened and "exits, trade since 2026-12-02" in opened
    assert "Entry px" not in _texts(enter_row.children[1])
    assert {"Model qty", "Model DV01", "At IBKR", "12.24", "+$750", "-12"} <= set(opened)
    # the residual against its threshold: at entry, the close the setup decided on, a day before its fill
    # one row a moment, read across: the residual beside the threshold it entered past
    header = opened[opened.index("Date"):opened.index("Date") + 7]
    assert header == ["Date", "Level bp", "Fair bp", "Residual bp", "Threshold", "Half-life d", "Exp bp"]
    entry, now = (opened[opened.index(when):opened.index(when) + 8] for when in ("Entry", "Now"))
    assert entry == ["Entry", "2026-12-02", "-25.50", "—", "+2.66", "±2.5", "16.5", "+1.9"]
    assert now[:6] == ["Now", "2026-12-02", "-25.50", "-28.45", "+2.94", "±2.5"]
    assert {"Model P&L $", "+$1,875", "Futures P&L $", "+$120"} <= set(opened)
    assert total.className == "sd-row-total" and _texts(total)[:3] == ["Model total", "+5.0", "+$240"]


def _fill(con_id, symbol, side, quantity, price, time, ref, multiplier="1000"):
    return dict(con_id=con_id, symbol=symbol, side=side, quantity=f"{quantity}.0", price=price, multiplier=multiplier,
                time=f"2026-12-{time}:00+00:00", order_ref=ref, exec_id=f"{con_id}{side}{time}")


def test_round_trips_run_flat_to_flat_and_count_dollars_from_fills():
    from execution import lifecycle
    fills = [_fill(1, "ZFH7", "BOT", 17, 104.0, "11 15:00", "views:a"),
             _fill(2, "ZNH7", "SLD", 12, 110.0, "11 15:01", "views:a"),
             _fill(1, "ZFH7", "SLD", 17, 104.5, "12 15:00", "views:a2"),   # a's exit ticket
             _fill(2, "ZNH7", "BOT", 12, 109.5, "12 15:01", "views:a2"),
             _fill(1, "ZFH7", "BOT", 10, 104.25, "13 15:00", "views:a"),   # a enters again, still open
             _fill(3, "ZTH7", "BOT", 20, 102.0, "11 16:00", "views:b", multiplier="2000"),  # b: sold in TWS since
             _fill(2, "ZNH7", "SLD", 5, 110.0, "11 17:00", "views:c"),     # c: half bought back in TWS
             _fill(2, "ZNH7", "BOT", 1, 110.0, "11 18:00", None)]          # a trade placed in TWS
    owner = {"views:a": "a", "views:a2": "a", "views:b": "b", "views:c": "c"}.get
    held = {"a": {1: 10.0}, "c": {2: -2.0}}
    trips = lifecycle.round_trips(fills[::-1] + fills[:1], owner, held)  # any order; a fill saved twice counts once
    assert [(t["signal"], t["status"]) for t in trips] == [
        ("a", "closed"), ("b", "closed outside the dashboard"), ("c", "changed outside the dashboard"), ("a", "open")]
    closed, gone, changed, open_ = trips
    # long 17 FV up half a point, short 12 TY down half a point: $500 a contract-point each way
    assert lifecycle.pnl(closed, {}) == 17 * 0.5 * 1000 + 12 * 0.5 * 1000
    assert closed["closed"] == "2026-12-12 15:01:00+00:00" and closed["net"] == {}
    assert lifecycle.pnl(open_, {1: 104.5}) == 10 * 0.25 * 1000
    assert lifecycle.pnl(open_, {}) is None  # held, with no mark
    assert lifecycle.pnl(gone, {3: 103.0}) is None and lifecycle.pnl(changed, {2: 109.0}) is None
    assert lifecycle.entries(closed) == {1: dict(quantity=17.0, price=104.0), 2: dict(quantity=-12.0, price=110.0)}
    intents = {"views:a": dict(id="ia", created="2026-12-11T14:59:00+00:00", action="enter"),
               "views:a2": dict(id="ia2", created="2026-12-12T14:59:00+00:00", action="exit")}
    orders = {"ia": [dict(created="2026-12-11T15:00:00+00:00",
                          orders=[dict(action="BUY", quantity=17, contract="ZFH7", sent="2026-12-11T14:59:30+00:00")])]}
    story = lifecycle.events(closed, intents.get, lambda intent_id: orders.get(intent_id, []))
    assert [e["kind"] for e in story] == ["ticket", "order", "fill", "fill", "ticket", "fill", "fill"]


def test_positions_are_what_ibkr_holds_by_signal_with_exit_where_the_model_is_flat(tmp_path, monkeypatch):
    monkeypatch.setenv("VIEWS_STORE_DIR", str(tmp_path))
    from dashboard import trades
    journal = TradeJournal()
    a = journal.flag("sig-a", "sig-a", "2026-12-11", reading=dict(model="long", asof="2026-12-11", exp_bps=2.0,
                                                                  usd_per_bp=750.0, label="residual (bp)",
                                                                  reading=-3.1, threshold=2.5))
    fills = [_fill(1, "ZFH7", "BOT", 17, 104.0, "11 15:00", f"views:{a}"),
             _fill(2, "ZNH7", "SLD", 12, 110.0, "11 15:01", f"views:{a}"),
             _fill(3, "ZNZ6", "BOT", 1, 109.0, "11 18:00", None)]  # bought in TWS
    journal.save_snapshot(dict(
        as_of="2026-12-11T20:00:00+00:00", account="DU1", warnings=[], balances=[], orders=[], completed_orders=[],
        positions=[dict(con_id=1, symbol="ZFH7", quantity="17.0", current_price=104.5),
                   dict(con_id=2, symbol="ZNH7", quantity="-12.0", current_price=109.5),
                   dict(con_id=3, symbol="ZNZ6", quantity="1.0", current_price=109.5)],
        fills=fills))
    monkeypatch.setattr(trades, "_dv01", lambda: ({"FV": dict(dv01=45.0), "TY": dict(dv01=64.0)}, {}))
    book = trades._book()
    trips = trades._trips(book)
    heading, _stale, sheet = trades.positions(book, [], trips, trades._dv01()[0], {"sig-a": "A-LABEL"})
    legend, row, outside, total = sheet.children
    assert "sd-book" in sheet.className and "Model" in _texts(legend)
    # each column as wide as its longest cell: "FVH7 +17 · TYH7 −12" (19 characters) is not cut short
    columns = sheet.style["--sd-columns"].split(" max(")
    assert columns[0].startswith("18px") and "calc(19ch + 20px)" in sheet.style["--sd-columns"]
    # not connected: the snapshot may be out of date, and the section says so
    stale = trades.positions(book, [], trips, trades._dv01()[0], {"sig-a": "A-LABEL"})[1]
    assert _texts(stale)[0].startswith("Not connected: this is IBKR's last snapshot")
    monkeypatch.setattr(trades.SESSION, "state", "connected")
    heading, sheet = trades.positions(book, [], trips, trades._dv01()[0], {"sig-a": "A-LABEL"})
    monkeypatch.setattr(trades.SESSION, "state", "disconnected")
    head = _texts(row.children[0])
    # +17 FV up half a point, −12 TY down half a point; DV01: long FV −$765, short TY +$768
    assert head == ["A-LABEL", "FVH7 +17 · TYH7 −12", "2026-12-11 10:00", "+$14,500", "+$3", "model flat: exit",
                    "Exit"]
    assert row.children[0].children[5].style["color"] == trades.WARN
    assert row.children[0].children[7].children.id == {"type": "trade-exit", "signal": "sig-a"}
    legs = _texts(row.children[1])
    assert {"FVH7", "+17", "104-00", "104-16", "+$8,500", "-$765", "TYH7", "-12", "110-00", "109-16", "+$6,000",
            "+$768"} <= set(legs)
    assert _texts(outside.children[0])[:2] == ["outside the dashboard", "TYZ6 +1"]
    assert not any(getattr(c, "id", None) for c in outside.children[0].children)  # nothing to exit from here
    assert _texts(total)[:3] == ["Total", "+$14,500", "-$61"]  # DV01 counts what TWS put on too
    # only what was put on elsewhere: no dollars to add up, but its DV01 still counts
    alone = dict(book, held={None: book["held"][None]})
    assert _texts(trades.positions(alone, [], [], trades._dv01()[0], {})[-1].children[-1])[:3] == [
        "Total", "—", "-$64"]
    # the lifecycle: one open trade, opened for its story from ticket to fills
    trades_heading, sheet = trades.lifecycle(book, trips, {"sig-a": "A-LABEL"}, 750.0)
    _legend, trip = sheet.children
    assert _texts(trip.children[0]) == ["A-LABEL", "2026-12-11 10:00", "—", "open", "FVH7 +17 · TYH7 −12",
                                        "+$14,500", "+$1,500"]
    story = _texts(trip.children[1])
    assert "enter ticket" in story and story.count("fill") == 2
    assert any("residual (bp) -3.10 vs ±2.5" in text for text in story)


def test_exit_ticket_closes_what_the_signal_holds_on_the_streamed_month(monkeypatch):
    from dashboard import runner, trades

    def unread(_signal):
        raise RuntimeError("not promoted")

    monkeypatch.setattr(runner, "analysis", unread)
    monkeypatch.setattr(trades, "_dv01", lambda: ({"FV": dict(dv01=45.0), "TY": dict(dv01=64.0)}, {}))
    quotes = [dict(root="FV", contract="ZFH7", bid=104.5, ask=104.5078125, bid_size=40, ask_size=30),
              dict(root="TY", contract="ZNH7", bid=109.5, ask=109.515625, bid_size=50, ask_size=60)]
    monkeypatch.setattr(trades.SESSION, "state", "connected")
    monkeypatch.setattr(trades.SESSION, "quotes", lambda: dict(rows=quotes, note=""))
    body, ticket = trades._exit_ticket("sig-a", "sig-a", "A-LABEL", {"FVH7": 17.0, "TYH7": -12.0}, 750.0)
    assert ticket["action"] == "exit" and ticket["reading"] is None
    assert [(leg["action"], leg["contract"]) for leg in ticket["legs"]] == [("SELL", "FVH7"), ("BUY", "TYH7")]
    assert "exit · close FVH7 +17 · TYH7 −12 · order ticket" in _texts(body)
    assert "closing what IBKR holds for the signal" in _texts(body)
    # a contract on another month than IBKR streams is not sent: it would trade the streamed month
    _body, ticket = trades._exit_ticket("sig-a", "sig-a", "A-LABEL", {"FVZ6": 17.0}, 750.0)
    assert ticket["legs"] == [] and any("close it in TWS" in text for text in _texts(_body))


def test_ticket_orders_take_the_streams_prices_only_on_its_month(monkeypatch):
    from dashboard import trades
    quotes = [dict(root="TY", contract="ZNH7", bid=110.5, ask=110.515625, bid_size=50, ask_size=60)]
    monkeypatch.setattr(trades.SESSION, "state", "connected")
    monkeypatch.setattr(trades.SESSION, "quotes", lambda: dict(rows=quotes, note=""))
    leg = dict(root="TY", contract="TYH7", signed=-12, dv01=64.0)
    [order], note = trades._orders([leg])
    assert (order["action"], order["quantity"], order["bid"], order["ask"]) == ("SELL", 12, 110.5, 110.515625)
    assert order["streamed"] is None and not note
    # sized on December while IBKR streams March: no prices, flagged, and why
    [order], note = trades._orders([dict(leg, contract="TYZ6")])
    assert order["bid"] is None and order["ask"] is None and order["streamed"] == "ZNH7"
    assert "IBKR streams ZNH7 for TY, but the legs are sized on TYZ6" in note


def test_cix_is_the_packages_cost_against_the_models_close_in_bp():
    from execution import package
    # long the 2s5s10s fly: buy 19 TU, sell 32 FV, buy 9 UXY; $750/bp of package
    tick = {"TU": 1 / 256, "FV": 1 / 128, "UXY": 1 / 64}
    legs = [dict(signed=19, close=101.90625, multiplier=2000.0, tick=tick["TU"], bid=101.90625, ask=101.91015625),
            dict(signed=-32, close=104.71875, multiplier=1000.0, tick=tick["FV"], bid=104.7109375, ask=104.71875),
            dict(signed=9, close=108.34375, multiplier=1000.0, tick=tick["UXY"], bid=108.34375, ask=108.359375)]
    # at mid: TU up half a tick (+$74.22), FV down half a tick (short: +$125), UXY up half a tick (+$70.31)
    assert package.at_mid(legs, 750.0) == pytest.approx((19 * 2000 / 512 + 32 * 1000 / 256 + 9 * 1000 / 128) / 750)
    # crossing every leg: buy TU and UXY at the ask, sell FV at the bid, a full tick each from the close
    now = package.executable(legs, 750.0)
    assert now == pytest.approx((19 * 2000 / 256 + 32 * 1000 / 128 + 9 * 1000 / 64) / 750)  # +0.58bp against you
    assert package.leg_limits(legs, now - 0.01, 750.0) is None  # outside the limit: nothing goes
    # inside: each leg at its far touch plus the most ticks that keep the worst case within the limit
    per_tick = (19 * 2000 / 256 + 32 * 1000 / 128 + 9 * 1000 / 64) / 750
    assert package.leg_limits(legs, now, 750.0) == [101.91015625, 104.7109375, 108.359375]
    assert package.leg_limits(legs, now + per_tick, 750.0) == [101.9140625, 104.703125, 108.375]
    assert package.leg_limits(legs, now + 10, 750.0) == [101.91796875, 104.6953125, 108.390625]  # at most 2 ticks
    assert package.executable([dict(legs[0], ask=None)] + legs[1:], 750.0) is None


def test_package_works_until_its_cix_is_inside_then_sends_every_leg(gateway, monkeypatch):
    from execution import session as session_module
    from execution.session import Session
    gateway.up = True
    ib = SessionIB()
    ty = NS(contract=NS(localSymbol="ZNH7", conId=1), bid=110.5, ask=110.515625, bidSize=900, askSize=800, last=110.5)

    async def subscribe(_ib):  # the futures stream, as each connect subscribes it
        return {"ZN": ty}

    monkeypatch.setattr(session_module, "subscribe", subscribe)
    monkeypatch.setattr(session_module, "PACKAGE_POLL", 0.01)
    session = Session(lambda: ib)
    session.connect()
    _wait(session, "connected")
    session._tickers = {"ZN": ty}  # "connected" lands a moment before the stream is subscribed
    leg = dict(root="TY", contract="TYH7", action="SELL", quantity=12, signed=-12, close=110.53125, multiplier=1000.0,
               tick=1 / 64)
    # selling at 110-16 against a 110-17 close: one 32nd against the short, $375 on $750/bp = +0.5bp
    plan = session.submit_package([leg], 0.25, 750.0, "views:p", "intent-p", "sig-p")
    time.sleep(0.2)
    [working] = session.packages()
    assert working["status"] == "working" and working["cix"] == pytest.approx(0.5) and not ib.placed
    ty.bid, ty.ask = 110.53125, 110.546875  # the market lifts a 32nd: the short now sells at the close
    deadline = time.monotonic() + 5
    while not ib.placed and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ib.placed[0][:3] == ("ZNH7", "SELL", 12)
    deadline = time.monotonic() + 5
    while session.packages()[0]["status"] != "sent" and time.monotonic() < deadline:
        time.sleep(0.02)
    sent = session.packages()[0]
    assert sent["status"] == "sent" and sent["sent_cix"] == pytest.approx(0.0)
    [record] = TradeJournal().records("orders")
    assert record["intent_id"] == "intent-p" and record["orders"][0]["role"] == "leg"
    # a second package is cancelled before it goes: nothing more is placed
    ty.bid, ty.ask = 110.5, 110.515625
    plan = session.submit_package([leg], 0.25, 750.0, "views:q", "intent-q", "sig-p")
    assert session.cancel_package(plan["key"]) and not session.cancel_package(plan["key"])
    time.sleep(0.1)
    assert len(ib.placed) == 1 and {p["status"] for p in session.packages()} == {"sent", "cancelled"}


def test_order_log_reads_each_orders_status_as_ibkr_has_it_now():
    from dashboard import trades
    sent = [dict(order_id=158, quantity=32, status="Filled"), dict(order_id=159, quantity=19, status="PendingSubmit"),
            dict(order_id=160, quantity=9, status="PendingSubmit"), dict(order_id=161, quantity=5, status="Submitted")]
    fills = [dict(order_id=158, quantity="32", price=104.71875), dict(order_id=159, quantity="10", price=101.921875),
             dict(order_id=159, quantity="9", price=101.92578125), dict(order_id=160, quantity="4", price=108.359375)]
    snapshot = dict(orders=[dict(order_id=160, status="Submitted"), dict(order_id=161, status="PreSubmitted")])
    trades._now_status(sent, snapshot, fills)
    assert [o.get("now") for o in sent] == ["Filled", "Filled", "Filled 4 of 9", "PreSubmitted"]
    assert sent[1]["avg_fill"] == pytest.approx((10 * 101.921875 + 9 * 101.92578125) / 19)


def test_exit_plan_reads_where_an_entry_today_would_exit():
    from dashboard import runner
    setup = dict(revert=0.25, stop=2.0, pnl_stop=10.0, max_hold=40, hl_mult=1.0)
    state = dict(strategy=NS(history=None, setup=setup), params=dict(entry_signal="residual"))
    plan = runner.exit_plan(state, dict(resid=-6.0, z=-2.0, half_life=5.8))
    # a 6bp residual recovers 25% at 4.5bp, stops 2σ (3bp each) wider at 12bp, or runs out at ceil(5.8) days
    assert plan == [dict(rule="revert 25%", exits_at="resid 4.50bp (now 6.00)"),
                    dict(rule="stop 2σ wider", exits_at="resid 12.00bp"),
                    dict(rule="stop loss", exits_at="P&L -10.0bp"),
                    dict(rule="time: half-life", exits_at="day 6")]
    assert runner.exit_plan(state, None)[0] == dict(rule="revert 25%", exits_at="—")  # no reading today


def test_exit_tickets_are_their_own_intents_and_nav_reads_day_by_day(tmp_path):
    journal = TradeJournal(tmp_path / "execution.sqlite3")
    enter = journal.flag("sig", "sig", "2026-12-11", reading=dict(model="long"))
    leave = journal.flag("sig", "sig", "2026-12-11", action="exit")
    assert enter != leave and journal.flag("sig", "sig", "2026-12-11", action="exit") == leave
    by_id = {r["id"]: r for r in journal.records("intent")}
    assert by_id[enter]["action"] == "enter" and by_id[enter]["reading"] == dict(model="long")
    assert by_id[leave]["action"] == "exit"
    with pytest.raises(ValueError):
        journal.flag("sig", "sig", "2026-12-11", action="flip")
    for as_of, nav, account in [("2026-12-10T15:00", "100", "DU1"), ("2026-12-10T20:00", "110", "DU1"),
                                ("2026-12-11T15:00", "105", "DU1"), ("2026-12-11T16:00", "999", "DU2")]:
        journal.save_snapshot(dict(account=account, as_of=as_of, balances=[dict(tag="NetLiquidation", value=nav)]))
    assert journal.nav_history("DU1") == [("2026-12-10", 110.0), ("2026-12-11", 105.0)]
    journal.save_snapshot(dict(account="DU1", as_of="2026-12-12T01:30:00+00:00",  # 8:30pm Eastern on the 11th
                               balances=[dict(tag="NetLiquidation", value="107")]))
    assert journal.nav_history("DU1")[-1] == ("2026-12-11", 107.0)


def test_account_reads_as_one_table_with_its_margin_in_one_fold(tmp_path, monkeypatch):
    from dash import html

    from dashboard import portfolio
    monkeypatch.setenv("VIEWS_STORE_DIR", str(tmp_path))
    assert "No broker snapshot yet" in _texts(portfolio._summary())[0]
    tags = [("NetLiquidation", "1048080.67"), ("InitMarginReq", "75718.66"), ("MaintMarginReq", "65842.31"),
            ("FullInitMarginReq", "75718.66"), ("LookAheadMaintMarginReq", "65000")]
    TradeJournal().save_snapshot(dict(
        account="DU1", as_of="2026-12-03T03:36:48+00:00", warnings=[], fills=[],
        balances=[dict(tag=tag, value=value, currency="USD") for tag, value in tags],
        positions=[dict(con_id=1, symbol="ZFZ6", quantity="-16.0", unrealized_pnl=3100.84, currency="USD"),
                   dict(con_id=2, symbol="ZNZ6", quantity="-23.0", unrealized_pnl=368.07, currency="USD")]))
    table, margin = portfolio._summary()  # no margin in the table; one fold under it holds all of it
    assert {"DU1", "2026-12-02 22:36:48", "1,048,080.67 USD", "+3,468.91 USD", "7.2%"} <= set(_texts(table))
    assert not {"75,718.66 USD", "65,842.31 USD"} & set(_texts(table))
    TradeJournal().save_snapshot(dict(account="DU1", as_of="2026-12-04T15:00:00+00:00", warnings=[], fills=[],
                                      positions=[], balances=[dict(tag="NetLiquidation", value="1040000",
                                                                   currency="USD")]))
    table, chart, _margin = portfolio._summary()  # a second day: NAV's moves, and NAV by day
    assert {"1,040,000.00 USD", "-$8,081", "Since 2026-12-02"} <= set(_texts(table))  # its first Eastern day
    assert chart.alt == "NAV by day" and chart.src.startswith("data:image/png")
    assert isinstance(margin, html.Details) and _texts(margin)[0] == "MARGIN"
    assert {"now", "full", "look-ahead", "75,718.66 USD", "65,842.31 USD", "65,000.00 USD"} <= set(_texts(margin))


def test_enter_clicks_reach_the_ticket_only_through_the_browser_filter():
    """A redrawn signals table makes Enter buttons that fire with no click behind them. Only the
    clientside filter listens to them, so the ticket's server callback, and the loading box that
    shows while it runs, wait for a real click."""
    import dash

    from dashboard import trades
    app = dash.Dash(__name__)
    trades.register_callbacks(app, lambda: [], 750.0, str)
    fed = [key for key, callback in app.callback_map.items()
           if "trade-enter" in str(callback["inputs"]) or "trade-exit" in str(callback["inputs"])]
    assert fed == ["order-request.data"]
    [request] = [c for c in app._callback_list if c["output"] == "order-request.data"]
    assert request["clientside_function"]
    [ticket] = [c for key, c in app.callback_map.items() if key.startswith("..order-modal.style...order-body")]
    assert [i["id"] for i in ticket["inputs"]] == ["order-request"]
