"""The sector breakdown reads settled props through a narrow query.

It must give exactly the breakdown the full _settled_prop_bets rows give, and
its rows must still work with the /api/sectors date-range filter.
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from evmax.agents.cleanup import db as cleanup_db
from evmax.web import app as web

TODAY = date.today().isoformat()
OLD = (date.today() - timedelta(days=60)).isoformat()

# (scan_date, event_date, sector, kalshi_price, sharp_prob, ev_pct, outcome, model_version)
ROWS = [
    (TODAY, TODAY, "nfl", 0.40, 0.45, 0.05, 1, "pinnacle-anchor-v2"),
    (OLD, OLD, "nfl", 0.31, 0.37, 0.10, 0, "pinnacle-anchor-v1"),
    (OLD, OLD, "nba", 0.55, 0.58, 0.04, 1, "pinnacle-anchor-v1"),
    (TODAY, None, "nba", 0.62, 0.71, 0.12, 1, "pinnacle-anchor-v2"),  # scan_date fallback, in range
    (OLD, None, "baseball", 0.22, 0.27, 0.15, 0, "pinnacle-anchor-v2"),  # fallback, out of range
    (OLD, TODAY, "baseball", 0.47, 0.52, 0.08, 0, "pinnacle-anchor-v2"),  # event_date wins
    (TODAY, TODAY, "nba", 0.50, 0.50, 0.03, 1, "pinnacle-anchor-v2"),  # zero Kelly: skipped
    (TODAY, TODAY, "nfl", 0.40, 0.45, 0.01, 1, "pinnacle-anchor-v2"),  # below the EV threshold
    (TODAY, TODAY, "nfl", 0.40, 0.45, 0.05, None, "pinnacle-anchor-v2"),  # unresolved
    (TODAY, TODAY, "nfl", 0.40, 0.45, 0.05, 1, "pinnacle-v1"),  # legacy pricing
]


@pytest.fixture
def pred_db(tmp_path, monkeypatch):
    monkeypatch.setattr(cleanup_db, "DB_PATH", tmp_path / "predictions.db")
    conn = cleanup_db.get_connection()
    for i, row in enumerate(ROWS):
        conn.execute(
            "INSERT INTO prop_observations (scan_date, event_date, sector, kalshi_price, "
            "sharp_prob, ev_pct, outcome, model_version, player_name, stat_type, line, "
            "market_id, event_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'p', 'points', 20, ?, 'e')",
            (*row, f"kalshi:T{i}"),
        )
    conn.commit()
    conn.close()


def _counts(period: str) -> dict[str, int]:
    resp = TestClient(web.app).get("/api/sectors", params={"range": period})
    assert resp.status_code == 200
    return {s["sector"]: s["bets"] for s in resp.json()}


def test_narrow_rows_match_full_rows(pred_db):
    full = web._settled_prop_bets()
    narrow = web._settled_prop_bets_for_breakdown()

    assert {b["model_sources"] for b in full} == {"pinnacle-anchor-v1", "pinnacle-anchor-v2"}
    assert len(full) == 6
    # Same rows, same order (float sums depend on it), same values on every key.
    assert narrow == [{k: b[k] for k in narrow[0]} for b in full]

    breakdown = web._sector_breakdown(narrow)
    assert breakdown == web._sector_breakdown(full)
    assert {s["sector"] for s in breakdown} == {"nfl_props", "nba_props", "baseball_props"}


def test_sectors_date_range_falls_back_to_scan_date(pred_db):
    assert _counts("all") == {"nfl_props": 2, "nba_props": 2, "baseball_props": 2}
    assert _counts("1w") == {"nfl_props": 1, "nba_props": 1, "baseball_props": 1}


def test_dashboard_sectors_use_the_same_breakdown(pred_db):
    body = TestClient(web.app).get("/api/dashboard").json()
    assert body["sectors"] == web._sector_breakdown(web._settled_prop_bets())
