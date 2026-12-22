"""resolve_backlog: the second look at ESPN-sector rows left open by their own run.

Real cases, NCAAW 2026-12: four games in re-drawn brackets were never played
(Kalshi scalar refund, ESPN has no game), and rows whose team name got an alias
after their resolve date were never retried.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import date
from unittest.mock import AsyncMock, patch

import pytest

from evmax.agents.cleanup import resolver
from evmax.agents.cleanup.db import SCHEMA
from evmax.clients.kalshi import KalshiClient

TODAY = date(2026, 12, 21)


class _NoCloseConn:
    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, item):
        return getattr(self._conn, item)

    def close(self):
        pass


class _FakeKalshi:
    def __init__(self, verdicts):
        self.verdicts = verdicts
        self.calls: list[tuple[str, bool]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get_market_settlement(self, ticker, settled_only=False):
        self.calls.append((ticker, settled_only))
        return self.verdicts.get(ticker)


@pytest.fixture
def conn():
    raw = sqlite3.connect(":memory:")
    raw.row_factory = sqlite3.Row
    raw.executescript(SCHEMA)
    return _NoCloseConn(raw)


def _seed(conn, market_id, slug="drexel_vs_villanova", yes="drexel", event_date="2026-12-06",
          sector="ncaaw", market_type="moneyline", line=None, voided=0):
    conn.execute(
        """INSERT INTO ev_predictions
           (scan_date, market_id, event_id, sector, yes_team, market_type, event_title,
            event_date, kalshi_yes_price, sharp_true_prob, blended_true_prob, ev_pct,
            kelly_fraction, bankroll_used, line, voided)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (event_date, market_id, f"{sector}::{event_date}::{slug}", sector, yes, market_type,
         slug, event_date, 0.3, 0.35, 0.35, 0.05, 0.0, 500.0, line, voided),
    )
    conn.commit()


def _game(home, away, hs, as_, day="2026-12-06"):
    return {"home_name": home, "away_name": away, "home_score": hs, "away_score": as_,
            "home_won": hs > as_, "completed": True, "game_date": day}


def _run(conn, games=(), verdicts=None):
    kalshi = _FakeKalshi(verdicts or {})

    async def fetch(client, sport, league, espn_date, *a, **k):
        return [g for g in games if g["game_date"].replace("-", "") == espn_date]

    with patch.object(resolver, "get_connection", return_value=conn), \
         patch.object(resolver, "_fetch_espn_scores", side_effect=fetch) as espn, \
         patch("evmax.clients.kalshi.KalshiClient", lambda: kalshi):
        out = asyncio.run(resolver.resolve_backlog(today=TODAY))
    return out, kalshi, espn


def _outcome(conn, market_id):
    row = conn.execute(
        "SELECT outcome, result_source FROM ev_outcomes WHERE market_id = ?", (market_id,)
    ).fetchone()
    return tuple(row) if row else None


def _voided(conn, market_id):
    return conn.execute(
        "SELECT voided FROM ev_predictions WHERE market_id = ?", (market_id,)
    ).fetchone()["voided"]


def test_game_never_played_is_voided(conn):
    _seed(conn, "kalshi:G-DREX")
    out, kalshi, _ = _run(
        conn, [_game("Drexel Dragons", "La Salle Explorers", 68, 50)], {"G-DREX": "void"})
    assert (out["voided"], out["resolved"], out["open"]) == (1, 0, 0)
    assert _voided(conn, "kalshi:G-DREX") == 1
    assert _outcome(conn, "kalshi:G-DREX") is None
    assert kalshi.calls == [("G-DREX", True)]  # real settlements only


def test_espn_retry_wins_before_kalshi(conn):
    _seed(conn, "kalshi:G-DREX")
    out, kalshi, _ = _run(conn, [_game("Villanova Wildcats", "Drexel Dragons", 60, 70)])
    assert out["resolved"] == 1 and out["via_kalshi"] == []
    assert _outcome(conn, "kalshi:G-DREX") == (1, "espn")
    assert kalshi.calls == []


def test_unmatched_but_settled_row_is_graded_and_reported(conn):
    _seed(conn, "kalshi:G-X", slug="mystery_u_vs_villanova", yes="mystery u")
    out, _, _ = _run(conn, verdicts={"G-X": "no"})
    assert out["via_kalshi"] == ["kalshi:G-X"]
    assert _outcome(conn, "kalshi:G-X") == (0, "kalshi_settlement")


@pytest.mark.parametrize("verdict,expected", [("yes", 0), ("no", 1)])
def test_no_side_row_inverts_the_yes_ticker(conn, verdict, expected):
    _seed(conn, "kalshi:S-21:no", slug="mystery_u_vs_villanova::spread", yes="mystery u",
          market_type="spread", line=20.5)
    _, kalshi, _ = _run(conn, verdicts={"S-21": verdict})
    assert kalshi.calls == [("S-21", True)]
    assert _outcome(conn, "kalshi:S-21:no") == (expected, "kalshi_settlement")


def test_no_side_void_stays_void(conn):
    _seed(conn, "kalshi:S-21:no", slug="mystery_u_vs_villanova::spread", yes="mystery u",
          market_type="spread", line=20.5)
    _run(conn, verdicts={"S-21": "void"})
    assert _voided(conn, "kalshi:S-21:no") == 1


def test_unsettled_row_stays_open(conn):
    _seed(conn, "kalshi:G-DREX")
    out, _, _ = _run(conn)
    assert out["open"] == 1
    assert _voided(conn, "kalshi:G-DREX") == 0 and _outcome(conn, "kalshi:G-DREX") is None


def test_out_of_scope_rows_are_ignored(conn):
    _seed(conn, "kalshi:YESTERDAY", event_date="2026-12-20")
    _seed(conn, "kalshi:ANCIENT", event_date="2026-11-01")
    _seed(conn, "kalshi:VOIDED", voided=1)
    _seed(conn, "kalshi:TENNIS", sector="tennis")
    _seed(conn, "kalshi:PROP", slug="prop::someone::points::9.5", sector="nba")
    out, kalshi, espn = _run(conn)
    assert out == {"resolved": 0, "voided": 0, "open": 0, "via_kalshi": []}
    assert kalshi.calls == [] and espn.call_count == 0


@pytest.mark.parametrize("market_id", ["polymarket_us:aec-cbb-x", "novig:01a26de4:home"])
def test_other_venue_row_stays_open_without_a_kalshi_lookup(conn, market_id):
    _seed(conn, market_id)
    out, kalshi, _ = _run(conn)
    assert out["open"] == 1 and kalshi.calls == []


def test_soccer_fetches_every_league(conn):
    _seed(conn, "kalshi:SOC", slug="arsenal_vs_chelsea", yes="arsenal", sector="soccer")
    out, _, espn = _run(conn, verdicts={"SOC": "yes"})
    assert out["resolved"] == 1
    assert espn.call_count == 3 * len(resolver.ESPN_SOCCER_LEAGUES)


def test_oklahoma_st_cowgirls_no_side_resolves_on_espn(conn):
    _seed(conn, "kalshi:SCAR21:no", slug="south_carolina_vs_oklahoma_state::spread",
          yes="oklahoma st cowgirls", market_type="spread", line=20.5)
    _run(conn, [_game("South Carolina Gamecocks", "Oklahoma State Cowgirls", 98, 76)])
    assert _outcome(conn, "kalshi:SCAR21:no") == (0, "espn")  # lost by 22


def test_settled_only_ignores_a_decided_looking_open_price():
    client = KalshiClient.__new__(KalshiClient)
    client._get = AsyncMock(return_value={"market": {
        "result": "", "status": "active", "yes_bid_dollars": "0.99", "yes_ask_dollars": "1.00"}})
    assert asyncio.run(client.get_market_settlement("T")) == "yes"
    assert asyncio.run(client.get_market_settlement("T", settled_only=True)) is None
    client._get = AsyncMock(return_value={"market": {"result": "scalar", "status": "finalized"}})
    assert asyncio.run(client.get_market_settlement("T", settled_only=True)) == "void"
