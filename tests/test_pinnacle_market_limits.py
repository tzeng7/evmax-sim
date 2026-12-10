"""Pinnacle per-market max-stake limits: parsed onto SharpOdds and archived.

Pinnacle's straight markets carry ``limits: [{"amount": N, "type":
"maxRiskStake"}]``. A probe on 2026-12-09 found medians of $125 on basketball
and $1,000 on football alt spreads, up to $50,000. Before this change the
client dropped the field. It is now archived as ``archived_sharp_odds.max_stake``
so anchor reliability can be measured by limit band. Nothing prices off it yet.
"""
from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone

import pytest

from evmax.archiver import DataArchiver
from evmax.clients.esports_pinnacle import PinnacleGuestClient, market_max_stake
from evmax.models.odds import SharpBook, SharpOdds


# --- market_max_stake ----------------------------------------------------------

class TestMarketMaxStake:
    def test_reads_max_risk_stake(self):
        assert market_max_stake({"limits": [{"amount": 250, "type": "maxRiskStake"}]}) == 250.0

    def test_float_amount(self):
        assert market_max_stake({"limits": [{"amount": "1125.5", "type": "maxRiskStake"}]}) == 1125.5

    def test_skips_other_limit_types(self):
        market = {"limits": [
            {"amount": 9, "type": "somethingElse"},
            {"amount": 4500, "type": "maxRiskStake"},
        ]}
        assert market_max_stake(market) == 4500.0

    @pytest.mark.parametrize("market", [
        {},
        {"limits": None},
        {"limits": []},
        {"limits": "250"},
        {"limits": [{"amount": 250, "type": "other"}]},
        {"limits": [{"type": "maxRiskStake"}]},
        {"limits": [{"amount": "n/a", "type": "maxRiskStake"}]},
        {"limits": [{"amount": 0, "type": "maxRiskStake"}]},
        {"limits": [{"amount": -5, "type": "maxRiskStake"}]},
        {"limits": [{"amount": float("nan"), "type": "maxRiskStake"}]},
        {"limits": ["junk"]},
    ])
    def test_unknown_or_malformed_is_none(self, market):
        assert market_max_stake(market) is None


# --- client parsing ---------------------------------------------------------------

def _limits(amount):
    return [{"amount": amount, "type": "maxRiskStake"}] if amount is not None else None


def _ml(mid, amount):
    m = {"matchupId": mid, "type": "moneyline", "period": 0, "status": "open",
         "isAlternate": False,
         "prices": [{"designation": "home", "price": -150},
                    {"designation": "away", "price": 130}]}
    if amount is not None:
        m["limits"] = _limits(amount)
    return m


def _spread(mid, home_pts, is_alt, amount):
    return {"matchupId": mid, "type": "spread", "period": 0, "status": "open",
            "isAlternate": is_alt, "limits": _limits(amount),
            "prices": [{"designation": "home", "points": home_pts, "price": -110},
                       {"designation": "away", "points": -home_pts, "price": -110}]}


def _total(mid, line, is_alt, amount):
    return {"matchupId": mid, "type": "total", "period": 0, "status": "open",
            "isAlternate": is_alt, "limits": _limits(amount),
            "prices": [{"designation": "over", "points": line, "price": -105},
                       {"designation": "under", "points": line, "price": -115}]}


def _matchup(mid, home, away):
    return {"id": mid, "startTime": "2026-12-10T00:30:00Z",
            "participants": [{"name": home, "alignment": "home"},
                             {"name": away, "alignment": "away"}]}


class TestClientCarriesLimits:
    def _odds(self, sector, markets, **kw):
        client = PinnacleGuestClient()
        return asyncio.run(client._fetch_matchup_odds(
            _matchup("m1", "Boston Celtics", "Brooklyn Nets"), sector,
            markets_override=markets, **kw,
        ))

    def test_each_market_keeps_its_own_limit(self):
        markets = [
            _ml("m1", 2500),
            _spread("m1", -6.5, False, 4500),
            _spread("m1", -10.5, True, 125),
            _total("m1", 224.5, False, 3000),
            _total("m1", 230.5, True, 100),
        ]
        out = self._odds("nba", markets, include_alternate_spreads=True)
        # Totals records do not carry is_alternate, so key every record by its line.
        stakes = {(o.spread_line, o.total_line): o.max_stake for o in out}
        assert stakes[(None, None)] == 2500.0          # moneyline
        assert stakes[(-6.5, None)] == 4500.0          # main spread
        assert stakes[(-10.5, None)] == 125.0           # alt spread rung
        assert stakes[(None, 224.5)] == 3000.0         # total main
        assert stakes[(None, 230.5)] == 100.0           # total alt rung

    def test_missing_limits_gives_none_and_still_prices(self):
        out = self._odds("nba", [_ml("m1", None)])
        assert len(out) == 1
        assert out[0].max_stake is None
        assert out[0].true_prob_a > 0.5

    def test_prop_carries_limit(self):
        client = PinnacleGuestClient()
        matchup = {"id": 7, "startTime": "2026-12-10T00:30:00Z",
                   "special": {"description": "Brock Purdy Total Passing Yards"}}
        own = [{"matchupId": 7, "type": "total", "limits": _limits(500),
                "prices": [{"designation": "over", "points": 245.5, "price": -110},
                           {"designation": "under", "points": 245.5, "price": -110}]}]
        odds = client._parse_prop_matchup(matchup, own, "nfl")
        assert odds is not None
        assert odds.max_stake == 500.0

    def test_advance_record_inherits_regulation_limit(self):
        ml = SharpOdds(
            event_id="worldcup::2026-07-04::a_vs_b", book=SharpBook.pinnacle,
            sector="worldcup", outcome_a_label="a", outcome_b_label="b",
            outcome_a_decimal=2.2, outcome_b_decimal=3.6, outcome_draw_decimal=3.3,
            true_prob_a=0.43, true_prob_b=0.26, true_prob_draw=0.31,
            margin=0.04, max_stake=20000.0,
        )
        adv = PinnacleGuestClient.derive_advance_odds(ml)
        assert adv is not None and adv.max_stake == 20000.0

    def test_cache_round_trip_keeps_limit(self):
        """get_odds' disk cache stores model_dump() and rebuilds SharpOdds(**d)."""
        out = self._odds("nba", [_ml("m1", 750)])
        rebuilt = SharpOdds(**out[0].model_dump())
        assert rebuilt.max_stake == 750.0
        # A cache entry written before the field existed still loads.
        legacy = out[0].model_dump()
        legacy.pop("max_stake")
        assert SharpOdds(**legacy).max_stake is None


# --- archiver ---------------------------------------------------------------------

@pytest.fixture
def temp_archive_db(tmp_path, monkeypatch):
    db_path = tmp_path / "archive_test.db"
    monkeypatch.setattr("evmax.archiver.DB_PATH", db_path)
    return db_path


def _sharp(event_id, max_stake):
    return SharpOdds(
        event_id=event_id, book=SharpBook.pinnacle, sector="nba",
        outcome_a_label="celtics", outcome_b_label="nets",
        outcome_a_decimal=1.5, outcome_b_decimal=2.7,
        true_prob_a=0.63, true_prob_b=0.37, margin=0.03,
        max_stake=max_stake,
        event_date=datetime(2026, 12, 10, 0, 30, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 12, 9, 20, 0, tzinfo=timezone.utc),
    )


class TestArchiverMaxStake:
    def test_persists_max_stake_and_null(self, temp_archive_db):
        archiver = DataArchiver()
        archiver.open_session("s1", ["nba"], "test")
        n = archiver.archive_sharp_odds("s1", "nba", [
            _sharp("nba::2026-12-09::celtics_vs_nets", 4500.0),
            _sharp("nba::2026-12-09::celtics_vs_nets::spread", None),
        ])
        assert n == 2
        conn = sqlite3.connect(temp_archive_db)
        rows = dict(conn.execute("SELECT event_id, max_stake FROM archived_sharp_odds").fetchall())
        assert rows["nba::2026-12-09::celtics_vs_nets"] == 4500.0
        assert rows["nba::2026-12-09::celtics_vs_nets::spread"] is None

    def test_migrates_a_table_without_the_column(self, temp_archive_db):
        """An archive.db created before 2026-12-09 gains max_stake on first use."""
        conn = sqlite3.connect(temp_archive_db)
        conn.execute("""CREATE TABLE archived_sharp_odds (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
            fetched_at TEXT NOT NULL, sector TEXT NOT NULL, event_id TEXT NOT NULL,
            book TEXT NOT NULL, outcome_a_label TEXT, outcome_b_label TEXT,
            outcome_a_decimal REAL NOT NULL, outcome_b_decimal REAL NOT NULL,
            outcome_draw_decimal REAL, true_prob_a REAL NOT NULL,
            true_prob_b REAL NOT NULL, true_prob_draw REAL, margin REAL NOT NULL,
            spread_line REAL, event_date TEXT,
            UNIQUE(session_id, event_id, book))""")
        conn.execute(
            "INSERT INTO archived_sharp_odds (session_id, fetched_at, sector, event_id, book,"
            " outcome_a_decimal, outcome_b_decimal, true_prob_a, true_prob_b, margin)"
            " VALUES ('old', '2026-11-01', 'nba', 'old_ev', 'pinnacle', 1.9, 1.9, 0.5, 0.5, 0.04)"
        )
        conn.commit()
        conn.close()

        archiver = DataArchiver()
        archiver.open_session("s2", ["nba"], "test")
        archiver.archive_sharp_odds("s2", "nba", [_sharp("new_ev", 125.0)])

        conn = sqlite3.connect(temp_archive_db)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(archived_sharp_odds)")}
        assert "max_stake" in cols
        rows = dict(conn.execute("SELECT event_id, max_stake FROM archived_sharp_odds").fetchall())
        assert rows == {"old_ev": None, "new_ev": 125.0}
