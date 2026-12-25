"""Logged limit orders: POST /api/orders, /api/orders/cancel, GET /api/resting-orders,
the fill/unplace transitions, and GET /api/maker-pilot (all record-only)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from evmax.agents.cleanup.limit_orders import (
    LimitOrderError,
    cancel_limit_order,
    log_limit_order,
)
from evmax.agents.cleanup.resting_orders import kickoff_time, order_status
from evmax.web.app import app

_SCHEMA = """
CREATE TABLE ev_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_date TEXT NOT NULL, market_id TEXT NOT NULL, event_id TEXT, sector TEXT,
    yes_team TEXT, market_type TEXT, event_title TEXT, event_date TEXT, line REAL,
    kalshi_yes_price REAL, captured_yes_price REAL, blended_true_prob REAL,
    ev_pct REAL, kelly_fraction REAL,
    voided INTEGER NOT NULL DEFAULT 0, placed INTEGER NOT NULL DEFAULT 0,
    placed_at TEXT, placed_price REAL, placed_stake REAL,
    mode TEXT NOT NULL DEFAULT 'live', venue TEXT NOT NULL DEFAULT 'kalshi',
    maker_ev_pct REAL, maker_fill INTEGER NOT NULL DEFAULT 0,
    model_sources TEXT, logged_at TEXT, minutes_to_tipoff INTEGER,
    order_status TEXT, order_price REAL, order_stake REAL, order_at TEXT,
    UNIQUE(market_id)
);
CREATE TABLE ev_outcomes (market_id TEXT UNIQUE, outcome INTEGER);
"""


class _NoCloseConn:
    def __init__(self, inner):
        self._inner = inner

    def close(self):
        pass

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _ts(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _insert(conn, mid, *, logged_ago_min=30, tip_in_min_at_log=300, mode="shadow",
            placed=0, maker_ev=0.03, sources="spread_pmf+maker_pilot", voided=0):
    now = datetime.now(timezone.utc)
    conn.execute(
        """INSERT INTO ev_predictions
           (scan_date, market_id, sector, yes_team, market_type, event_title, line,
            kalshi_yes_price, captured_yes_price, blended_true_prob, kelly_fraction,
            voided, placed, mode, maker_ev_pct, model_sources, logged_at,
            minutes_to_tipoff)
           VALUES (?, ?, 'nfl', 'Texans', 'spread', 'A vs B', 7.5, 0.4, 0.4, 0.45, 0.01,
                   ?, ?, ?, ?, ?, ?, ?)""",
        (now.strftime("%Y-%m-%d"), mid, voided, placed, mode, maker_ev, sources,
         _ts(now - timedelta(minutes=logged_ago_min)), tip_in_min_at_log),
    )
    conn.commit()


@pytest.fixture
def db(monkeypatch):
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    monkeypatch.setattr("evmax.agents.cleanup.db.get_connection", lambda: _NoCloseConn(conn))
    monkeypatch.setattr(
        "evmax.cli.commands.shadow._fetch_clv_rows", lambda *a, **k: ([], 0)
    )
    yield conn
    conn.close()


def _client():
    return TestClient(app)


def _resting():
    with _client() as c:
        res = c.get("/api/resting-orders")
    assert res.status_code == 200
    return res.json()["orders"]


def _log(*orders):
    with _client() as c:
        res = c.post("/api/orders", json={"orders": list(orders)})
    assert res.status_code == 200
    return res.json()


# ── Resting list = only what the user logged ──────────────────────────────

def test_suggested_maker_rows_are_not_resting_orders(db):
    # Every row here was a maker suggestion (maker_ev_pct set, pilot token),
    # but the user logged none of them, so the Resting tab is empty. This is
    # the bug that filled the old panel with 128 hidden shadow rows.
    _insert(db, "m-pilot")
    _insert(db, "m-shadow-pmf", sources="sharp+spread_pmf")
    _insert(db, "m-live", mode="live")
    assert _resting() == []


def test_logged_order_appears_with_price_stake_and_kickoff(db):
    _insert(db, "m1", logged_ago_min=30, tip_in_min_at_log=300)
    body = _log({"market_id": "m1", "price": 25, "stake": 12.5})
    assert body["logged"] == 1 and body["skipped"] == []
    [o] = _resting()
    assert o["market_id"] == "m1"
    assert o["order_price"] == pytest.approx(0.25)
    assert o["order_stake"] == pytest.approx(12.5)
    assert o["fair_prob"] == pytest.approx(0.45)
    assert o["status"] == "resting"
    assert o["kickoff_at"] is not None
    assert 0 <= o["age_minutes"] <= 1


def test_past_kickoff_order_is_flagged(db):
    _insert(db, "m-past", logged_ago_min=600, tip_in_min_at_log=300)
    _log({"market_id": "m-past", "price": 0.3, "stake": 5})
    assert _resting()[0]["status"] == "past_kickoff"


def test_resolved_and_voided_orders_drop_out(db):
    _insert(db, "m-done")
    _insert(db, "m-void")
    _log({"market_id": "m-done", "price": 0.3, "stake": 5},
         {"market_id": "m-void", "price": 0.3, "stake": 5})
    db.execute("INSERT INTO ev_outcomes VALUES ('m-done', 1)")
    db.execute("UPDATE ev_predictions SET voided = 1 WHERE market_id = 'm-void'")
    assert _resting() == []


# ── Validation ────────────────────────────────────────────────────────────

def test_log_rejects_bad_rows_without_failing_the_batch(db):
    _insert(db, "ok")
    _insert(db, "placed", placed=1)
    body = _log(
        {"market_id": "ok", "price": 0.2, "stake": 3},
        {"market_id": "missing", "price": 0.2, "stake": 3},
        {"market_id": "placed", "price": 0.2, "stake": 3},
        {"market_id": "ok", "price": 0.2, "stake": 3},  # already resting now
    )
    assert body["logged"] == 1
    assert len(body["skipped"]) == 3


@pytest.mark.parametrize("price,stake,reason", [
    (0, 5, "invalid_price"), (100, 5, "invalid_price"), (0.3, 0, "invalid_stake"),
    ("x", 5, "invalid_price"), (0.3, None, "invalid_stake"),
])
def test_log_limit_order_validation(db, price, stake, reason):
    _insert(db, "m")
    with pytest.raises(LimitOrderError) as e:
        log_limit_order(db, "m", price, stake)
    assert e.value.reason == reason


def test_log_refuses_settled_row(db):
    _insert(db, "m")
    db.execute("INSERT INTO ev_outcomes VALUES ('m', 0)")
    with pytest.raises(LimitOrderError) as e:
        log_limit_order(db, "m", 0.3, 5)
    assert e.value.reason == "resolved"


# ── Transitions ───────────────────────────────────────────────────────────

def test_cancel_removes_order_and_allows_relog(db):
    _insert(db, "m")
    _log({"market_id": "m", "price": 0.3, "stake": 5})
    with _client() as c:
        res = c.post("/api/orders/cancel", json={"market_ids": ["m", "nope"]})
    assert res.json()["cancelled"] == 1 and len(res.json()["skipped"]) == 1
    assert _resting() == []
    assert db.execute("SELECT order_status FROM ev_predictions").fetchone()[0] == "cancelled"
    # The user can re-rest it later.
    assert _log({"market_id": "m", "price": 0.31, "stake": 5})["logged"] == 1
    assert len(_resting()) == 1


def test_cancel_requires_resting(db):
    _insert(db, "m")
    with pytest.raises(LimitOrderError) as e:
        cancel_limit_order(db, "m")
    assert e.value.reason == "not_resting"


def test_fill_moves_order_to_positions_and_unplace_restores_it(db):
    _insert(db, "m")
    _log({"market_id": "m", "price": 0.3, "stake": 6})
    with _client() as c:
        res = c.post("/api/fill", json={"fills": [{"market_id": "m", "fill_price": 0.3, "fill_stake": 6}]})
        assert res.json()["filled"] == 1
    row = db.execute("SELECT placed, mode, maker_fill, order_status FROM ev_predictions").fetchone()
    assert tuple(row) == (1, "live", 1, "filled")
    assert _resting() == []
    with _client() as c:
        assert c.post("/api/unplace", json={"market_ids": ["m"]}).json()["removed"] == 1
    row = db.execute("SELECT placed, mode, order_status FROM ev_predictions").fetchone()
    assert tuple(row) == (0, "shadow", "resting")
    assert len(_resting()) == 1


def test_fill_without_logged_order_leaves_order_status_null(db):
    _insert(db, "m")
    with _client() as c:
        c.post("/api/fill", json={"fills": [{"market_id": "m", "fill_price": 0.3, "fill_stake": 6}]})
    assert db.execute("SELECT order_status FROM ev_predictions").fetchone()[0] is None


# ── Maker-pilot readout (moved to its own route) ─────────────────────────

def test_maker_pilot_readout_collecting(db):
    with _client() as c:
        r = c.get("/api/maker-pilot").json()
    assert r["verdict"] == "COLLECTING"
    assert r["games"] == 0
    assert r["checkpoint_games"] == 15 and r["gate_games"] == 30
    assert r["fill_rate"] is None


def test_maker_pilot_scores_filled_rows_net_of_maker_fee(db, monkeypatch):
    rows = [
        {"event_id": f"G{i}::spread", "kalshi_clv_pct": 2.0, "placed_price": 0.4, "venue": "kalshi"}
        for i in range(15)
    ]
    monkeypatch.setattr("evmax.cli.commands.shadow._fetch_clv_rows", lambda *a, **k: (rows, 1))
    with _client() as c:
        r = c.get("/api/maker-pilot").json()
    assert r["games"] == 15
    assert r["verdict"] in {"STEP-UP", "HOLD", "STOP"}
    assert r["mean_net_pp"] < 2.0  # maker fee is subtracted
    assert r["stale_close_excluded"] == 1


def test_helpers():
    now = datetime(2026, 10, 18, 18, 0, tzinfo=timezone.utc)
    k = kickoff_time("2026-10-18 12:00:00", 360)
    assert k == now
    assert order_status(0, k, now) == "past_kickoff"
    assert order_status(0, k, now - timedelta(minutes=1)) == "resting"
    assert order_status(1, k, now) == "filled"
    assert kickoff_time(None, 10) is None
