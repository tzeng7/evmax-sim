"""Integration tests for AgentCoordinator.run_cycle().

TEST-4 from TODO.md — the single test that exercises the full scan pipeline
end-to-end against fixture data. Every individual agent has unit tests, but
nothing verified they were wired together correctly until this file.

These tests mock the network boundary (Kalshi, Pinnacle, ESPN, nflverse)
and run a real coordinator through matching → ensemble → EVGap → exposure
guard. The assertions check that the output CycleResult has the right
shape and that EV gaps appear when the fixture prices imply an edge.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from evmax.agents.base import AgentRequest, AgentResponse
from evmax.agents.coordinator import AgentCoordinator, CycleResult
from evmax.models.market import MarketSource, MarketType, PredictionMarket
from evmax.models.odds import SharpBook, SharpOdds


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _freeze_prestart_gate_clock(monkeypatch):
    """Fixtures here use fixed 2026-04-20 game dates; pin the EV agent's pre-start
    gate clock before them so the games count as upcoming."""
    import evmax.agents.odds.ev_gap_agent as ev_gap_agent

    monkeypatch.setattr(
        ev_gap_agent, "_scan_now", lambda: datetime(2026, 4, 20, 6, 0, tzinfo=timezone.utc)
    )



@pytest.fixture(autouse=True)
def _no_live_playoff_context(monkeypatch):
    """PlayoffAgent reads TODAY's live ESPN scoreboard. During the NBA/NHL/
    WNBA playoffs that returns real series data, so a cycle test's result
    would depend on the calendar. Every fixture here is regular-season."""
    from evmax.agents.intelligence.playoff_agent import PlayoffAgent

    async def _no_series(self, url, sector):  # noqa: ARG001
        return {}

    monkeypatch.setattr(PlayoffAgent, "_fetch_playoff_data", _no_series)


@pytest.fixture(autouse=True)
def _props_categories_on():
    """The prop PIPELINE is under test here, not the shipped modes: all three
    `*_props` categories ship `disabled` (2026-10-18 scope cut), and the
    coordinator now skips the prop fetch for a disabled category. Turn them on
    for this module; the skip itself is pinned in tests/test_modes.py."""
    from evmax.modes import clear_runtime_overrides, set_runtime_overrides

    set_runtime_overrides(
        {"nba_props": "shadow", "nfl_props": "shadow", "baseball_props": "shadow"}
    )
    yield
    clear_runtime_overrides()


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _make_market(
    *,
    market_id: str,
    sector: str,
    team_home: str,
    team_away: str,
    yes_team: str,
    yes_price: float,
    market_type: MarketType = MarketType.moneyline,
    event_date: Optional[datetime] = None,
    player_name: Optional[str] = None,
    stat_type: Optional[str] = None,
    threshold: Optional[float] = None,
    event_id: Optional[str] = None,
    source: MarketSource = MarketSource.kalshi,
) -> PredictionMarket:
    # Noon UTC: the Kalshi ticker-date anchor (_parse_ticker_date). A midnight
    # UTC default lands on 04-19 on the ET game day and only ever matched the
    # 04-20 sharp keys below through the old ±1-day fuzzy window.
    ed = event_date or datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc)
    return PredictionMarket(
        id=market_id,
        source=source,
        sector=sector,
        market_type=market_type,
        title=f"{team_home} vs {team_away}",
        yes_team=yes_team,
        yes_price=yes_price,
        # ~2% vig so spread_pct > 0 (empty-book filter passes).
        no_price=round(min(0.99, max(0.01, (1.0 - yes_price) + 0.02)), 4),
        team_home=team_home,
        team_away=team_away,
        event_date=ed,
        event_id=event_id or f"{sector}::2026-04-20::{team_home.lower()}_vs_{team_away.lower()}",
        player_name=player_name,
        stat_type=stat_type,
        threshold=threshold,
    )


def _make_sharp(
    *,
    event_id: str,
    sector: str,
    outcome_a: str,
    outcome_b: str,
    true_prob_a: float,
    event_date: Optional[datetime] = None,
    prop_player_name: Optional[str] = None,
    prop_stat_type: Optional[str] = None,
    total_line: Optional[float] = None,
    true_prob_over: Optional[float] = None,
    true_prob_under: Optional[float] = None,
    prop_l15_games: int = 0,
) -> SharpOdds:
    ed = event_date or datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc)
    return SharpOdds(
        event_id=event_id,
        book=SharpBook.pinnacle,
        sector=sector,
        outcome_a_label=outcome_a,
        outcome_b_label=outcome_b,
        outcome_a_decimal=1.0 / true_prob_a if true_prob_a > 0 else 10.0,
        outcome_b_decimal=1.0 / (1 - true_prob_a) if true_prob_a < 1 else 10.0,
        true_prob_a=true_prob_a,
        true_prob_b=1.0 - true_prob_a,
        margin=0.02,
        event_date=ed,
        total_line=total_line,
        prop_player_name=prop_player_name,
        prop_stat_type=prop_stat_type,
        prop_l15_games=prop_l15_games,
        true_prob_over=true_prob_over,
        true_prob_under=true_prob_under,
    )


def _resp(agent_name: str, sector: str, data: Any) -> AgentResponse:
    return AgentResponse(agent_name=agent_name, sector=sector, data=data)


async def _empty_polymarket(req):
    """Hermetic stub: the coordinator fetches Polymarket US in every sector
    fan-out — tests must never hit the live gateway."""
    return _resp("polymarket_us", req.sector, [])


def _noop_archiver():
    """Return a no-op DataArchiver mock."""
    archiver = MagicMock()
    archiver.archive_kalshi_markets.return_value = 0
    archiver.archive_sharp_odds.return_value = 0
    return archiver


# ---------------------------------------------------------------------------
# NBA game-level integration test
# ---------------------------------------------------------------------------


class TestNbaGameCycle:
    """Run a full cycle for NBA with one game where the model edge is
    ~10% — Kalshi prices the home team at 45% but Pinnacle devigs to 55%.
    The ensemble is disabled so the blend = sharp. EVGap should fire."""

    NBA_MARKETS = [
        _make_market(
            market_id="kalshi-nba-lal-gsw-yes",
            sector="nba",
            team_home="Los Angeles Lakers",
            team_away="Golden State Warriors",
            yes_team="Los Angeles Lakers",
            # Within the oversized-gap cap (evmax/ev/gap_cap.py): ~5pp net.
            yes_price=0.48,
        ),
    ]

    NBA_SHARP = [
        _make_sharp(
            event_id="nba::2026-04-20::lakers_vs_warriors",
            sector="nba",
            outcome_a="Los Angeles Lakers",
            outcome_b="Golden State Warriors",
            true_prob_a=0.55,
        ),
    ]

    def _build_coord(self) -> AgentCoordinator:
        coord = AgentCoordinator(
            sectors=["nba"],
            enable_models=False,
            enable_injuries=False,
            bankroll=500.0,
            kelly_fraction=0.5,
        )
        # Replace agent callables with async stubs
        async def _kalshi_stub(req):
            return _resp("kalshi", req.sector, self.NBA_MARKETS)

        async def _sharp_stub(req):
            return _resp("sharp", req.sector, self.NBA_SHARP)

        async def _standings_stub(req):
            return _resp("standings", req.sector, {})

        # Stub the prop branch so this hermetic test doesn't hit live
        # Kalshi / Pinnacle. Anchor-priced props flow through the same
        # cycle.ev_gaps stream after 2026-05-10, but this fixture only
        # asserts game-market behavior.
        async def _no_props(self, sector):  # noqa: ARG001
            return [], [], []

        coord.kalshi_agent = _kalshi_stub
        coord.polymarket_us_agent = _empty_polymarket
        coord.sharp_agent = _sharp_stub
        coord.standings_agent = _standings_stub
        coord._fetch_props = _no_props.__get__(coord, AgentCoordinator)
        coord._archiver = _noop_archiver()
        coord._notifier = MagicMock()
        return coord

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_cycle_produces_ev_gap_for_mispriced_game(self, _save, _load):
        coord = self._build_coord()
        result = _run(coord.run_cycle())

        assert isinstance(result, CycleResult)
        assert "nba" in result.sectors_scanned
        assert result.markets_fetched >= 1
        assert len(result.errors) == 0
        assert len(result.ev_gaps) >= 1

        gap = result.ev_gaps[0]
        assert gap.sector == "nba"
        assert gap.ev_pct > 0.05  # ~10% EV from 0.48 vs 0.55 (net of fee)
        assert gap.blended_true_prob >= 0.50
        assert gap.kelly_fraction > 0

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_cycle_result_has_correct_bankroll(self, _save, _load):
        coord = self._build_coord()
        result = _run(coord.run_cycle())
        assert result.bankroll == 500.0
        assert result.kelly_fraction == 0.5

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_partial_kalshi_fetch_lands_in_sector_stats(self, _save, _load):
        """A partial Kalshi fetch (some series failed) still prices what it got,
        keeps `error` NULL (so the match-rate check still reads the sector) and
        records the failed series in `fetch_errors` for the integrity sweep."""
        coord = self._build_coord()
        markets = self.NBA_MARKETS

        async def _partial(req):
            return AgentResponse(
                agent_name="kalshi_odds", sector=req.sector, data=markets,
                status="partial", error="kalshi series failed markets:KXNBATOTAL",
            )

        coord.kalshi_agent = _partial
        result = _run(coord.run_cycle())
        st = result.sector_stats["nba"]
        assert st["error"] is None
        assert st["fetch_errors"] == "kalshi series failed markets:KXNBATOTAL"
        assert st["markets_fetched"] == 1 and len(result.ev_gaps) >= 1

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_clean_kalshi_fetch_has_no_fetch_errors(self, _save, _load):
        result = _run(self._build_coord().run_cycle())
        assert result.sector_stats["nba"]["fetch_errors"] is None


# ---------------------------------------------------------------------------
# No-edge scenario — Kalshi and Pinnacle agree
# ---------------------------------------------------------------------------


class TestNoEdgeCycle:
    """When Kalshi yes_price ≈ Pinnacle true_prob, no EVGap should fire."""

    def _build_coord(self) -> AgentCoordinator:
        coord = AgentCoordinator(
            sectors=["nba"],
            enable_models=False,
            enable_injuries=False,
        )

        async def _kalshi_stub(req):
            return _resp("kalshi", req.sector, [
                _make_market(
                    market_id="kalshi-nba-fair",
                    sector="nba",
                    team_home="Miami Heat",
                    team_away="Boston Celtics",
                    yes_team="Miami Heat",
                    yes_price=0.52,
                ),
            ])

        async def _sharp_stub(req):
            return _resp("sharp", req.sector, [
                _make_sharp(
                    event_id="nba::2026-04-20::heat_vs_celtics",
                    sector="nba",
                    outcome_a="Miami Heat",
                    outcome_b="Boston Celtics",
                    true_prob_a=0.50,
                ),
            ])

        async def _standings_stub(req):
            return _resp("standings", req.sector, {})

        async def _no_props(self, sector):  # noqa: ARG001
            return [], [], []

        coord.kalshi_agent = _kalshi_stub
        coord.polymarket_us_agent = _empty_polymarket
        coord.sharp_agent = _sharp_stub
        coord.standings_agent = _standings_stub
        coord._fetch_props = _no_props.__get__(coord, AgentCoordinator)
        coord._archiver = _noop_archiver()
        coord._notifier = MagicMock()
        return coord

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_no_gaps_when_price_matches_sharp(self, _save, _load):
        coord = self._build_coord()
        result = _run(coord.run_cycle())
        assert len(result.ev_gaps) == 0
        assert len(result.errors) == 0


# ---------------------------------------------------------------------------
# Multi-sector cycle
# ---------------------------------------------------------------------------


class TestMultiSectorCycle:
    """Run NBA + soccer in one cycle. Both have an edge. Verify both
    sectors produce gaps and appear in sectors_scanned."""

    def _build_coord(self) -> AgentCoordinator:
        coord = AgentCoordinator(
            sectors=["nba", "soccer"],
            enable_models=False,
            enable_injuries=False,
        )
        markets_by_sector = {
            "nba": [
                _make_market(
                    market_id="kalshi-nba-multi",
                    sector="nba",
                    team_home="Denver Nuggets",
                    team_away="Phoenix Suns",
                    yes_team="Denver Nuggets",
                    yes_price=0.42,
                ),
            ],
            "soccer": [
                _make_market(
                    market_id="kalshi-epl-multi",
                    sector="soccer",
                    team_home="Arsenal",
                    team_away="Chelsea",
                    yes_team="Arsenal",
                    yes_price=0.40,
                ),
            ],
        }
        sharp_by_sector = {
            "nba": [
                _make_sharp(
                    event_id="nba::2026-04-20::nuggets_vs_suns",
                    sector="nba",
                    outcome_a="Denver Nuggets",
                    outcome_b="Phoenix Suns",
                    true_prob_a=0.58,
                ),
            ],
            "soccer": [
                _make_sharp(
                    event_id="soccer::2026-04-20::arsenal_vs_chelsea",
                    sector="soccer",
                    outcome_a="Arsenal",
                    outcome_b="Chelsea",
                    true_prob_a=0.55,
                ),
            ],
        }

        async def _kalshi_stub(req):
            return _resp("kalshi", req.sector, markets_by_sector.get(req.sector, []))

        async def _sharp_stub(req):
            return _resp("sharp", req.sector, sharp_by_sector.get(req.sector, []))

        async def _standings_stub(req):
            return _resp("standings", req.sector, {})

        # nba is in _PROP_SECTORS: unstubbed, the cycle fetches live Kalshi +
        # Pinnacle NBA props.
        async def _no_props(self, sector):  # noqa: ARG001
            return [], [], []

        coord.kalshi_agent = _kalshi_stub
        coord.polymarket_us_agent = _empty_polymarket
        coord.sharp_agent = _sharp_stub
        coord.standings_agent = _standings_stub
        coord._fetch_props = _no_props.__get__(coord, AgentCoordinator)
        coord._archiver = _noop_archiver()
        coord._notifier = MagicMock()
        return coord

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_both_sectors_produce_gaps(self, _save, _load):
        coord = self._build_coord()
        result = _run(coord.run_cycle())

        assert set(result.sectors_scanned) == {"nba", "soccer"}
        assert len(result.errors) == 0
        sectors_in_gaps = {g.sector for g in result.ev_gaps}
        assert "nba" in sectors_in_gaps
        assert "soccer" in sectors_in_gaps


# ---------------------------------------------------------------------------
# Sector failure resilience
# ---------------------------------------------------------------------------


class TestSectorFailureResilience:
    """If one sector's _run_sector hard-fails, the other sectors still
    produce gaps and the error is captured in result.errors."""

    def _build_coord(self) -> AgentCoordinator:
        coord = AgentCoordinator(
            sectors=["nba", "nhl"],
            enable_models=False,
            enable_injuries=False,
        )
        # NBA stubs — returns a game with no edge (we just want it to survive)
        async def _kalshi_stub(req):
            return _resp("kalshi", req.sector, [
                _make_market(
                    market_id="kalshi-nba-resil",
                    sector="nba",
                    team_home="Chicago Bulls",
                    team_away="Milwaukee Bucks",
                    yes_team="Milwaukee Bucks",
                    yes_price=0.50,
                ),
            ])

        async def _sharp_stub(req):
            return _resp("sharp", req.sector, [
                _make_sharp(
                    event_id="nba::2026-04-20::bulls_vs_bucks",
                    sector="nba",
                    outcome_a="Chicago Bulls",
                    outcome_b="Milwaukee Bucks",
                    true_prob_a=0.50,
                ),
            ])

        async def _standings_stub(req):
            return _resp("standings", req.sector, {})

        # Stub the prop branch: nba is in _PROP_SECTORS, so unstubbed it
        # fetches live Kalshi NBA props and adds them to markets_fetched
        # (1 game + 4 live props = 5 once the 2026-27 props listed).
        async def _no_props(self, sector):  # noqa: ARG001
            return [], [], []

        coord.kalshi_agent = _kalshi_stub
        coord.polymarket_us_agent = _empty_polymarket
        coord.sharp_agent = _sharp_stub
        coord.standings_agent = _standings_stub
        coord._fetch_props = _no_props.__get__(coord, AgentCoordinator)
        coord._archiver = _noop_archiver()
        coord._notifier = MagicMock()

        # Make NHL's _run_sector hard-crash. This simulates a real sector
        # failure (unhandled exception in matching/model/gap code) — the
        # kind of crash that asyncio.gather with return_exceptions=True
        # captures and routes to result.errors.
        original = coord._run_sector

        async def _crashing_run_sector(sector, cid):
            if sector == "nhl":
                raise RuntimeError("NHL sector crashed unexpectedly")
            return await original(sector, cid)

        coord._run_sector = _crashing_run_sector
        return coord

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_healthy_sector_survives_sibling_failure(self, _save, _load):
        coord = self._build_coord()
        result = _run(coord.run_cycle())

        assert "nba" in result.sectors_scanned
        assert "nhl" not in result.sectors_scanned
        assert len(result.errors) >= 1

        # Per-sector ledger input (scan_sector_stats): the healthy sector
        # reports its fetch/match tallies, the crashed one zeros + its error.
        assert result.sector_stats["nba"]["markets_fetched"] == 1
        assert result.sector_stats["nba"]["markets_matched"] == 1
        assert result.sector_stats["nba"]["error"] is None
        # Game-level Pinnacle records the cycle had to match against — lets
        # the integrity zero-match streak separate a parser break from
        # "Pinnacle posted nothing". A crashed sector reports no count.
        assert result.sector_stats["nba"]["sharp_events"] == 1
        assert "sharp_events" not in result.sector_stats["nhl"]
        assert result.sector_stats["nhl"]["markets_fetched"] == 0
        assert "NHL sector crashed" in result.sector_stats["nhl"]["error"]
        assert any("nhl" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# NBA prop flow — verify _fetch_props produces prop_sharp_pairs
# ---------------------------------------------------------------------------


class TestNbaPropFlow:
    """Verify that NBA props flow through _fetch_props into the CycleResult
    prop_sharp_pairs, independent of whether they produce EVGaps."""

    def _build_coord(self, nfl_parquets_fixture=None) -> AgentCoordinator:
        coord = AgentCoordinator(
            sectors=["nba"],
            enable_models=False,
            enable_injuries=False,
        )
        # One unmatched game market (no sharp game odds ⇒ no game-level EVGap
        # noise). A NON-EMPTY game pool is required since the dead-sector prop
        # guard: zero game markets ⇒ the prop fetch is cancelled as pointless.
        game_market = _make_market(
            market_id="kalshi-nba-lal-gsw",
            sector="nba",
            team_home="LAL",
            team_away="GSW",
            yes_team="LAL",
            yes_price=0.55,
        )

        async def _kalshi_stub(req):
            return _resp("kalshi", req.sector, [game_market])

        async def _sharp_stub(req):
            return _resp("sharp", req.sector, [])

        async def _standings_stub(req):
            return _resp("standings", req.sector, {})

        coord.kalshi_agent = _kalshi_stub
        coord.polymarket_us_agent = _empty_polymarket
        coord.sharp_agent = _sharp_stub
        coord.standings_agent = _standings_stub
        coord._archiver = _noop_archiver()
        coord._notifier = MagicMock()

        # Mock _fetch_props to return canned prop data
        prop_market = _make_market(
            market_id="kalshi-nba-pts-lebron",
            sector="nba",
            team_home="LAL",
            team_away="GSW",
            yes_team="LeBron James",
            yes_price=0.55,
            market_type=MarketType.player_prop,
            player_name="LeBron James",
            stat_type="points",
            threshold=25.5,
            event_id="nba::2026-04-20::prop::lebron_james::points::25.5",
        )
        prop_sharp = _make_sharp(
            event_id="nba::2026-04-20::prop::lebron_james::points::25.5",
            sector="nba",
            outcome_a="over",
            outcome_b="under",
            true_prob_a=0.0,
            prop_player_name="LeBron James",
            prop_stat_type="points",
            total_line=25.5,
            true_prob_over=0.60,
            true_prob_under=0.40,
            prop_l15_games=15,
        )

        async def _mock_fetch_props(sector):
            return [prop_market], [prop_sharp], []

        coord._fetch_props = _mock_fetch_props
        return coord

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_prop_sharp_pairs_appear_in_result(self, _save, _load):
        coord = self._build_coord()
        result = _run(coord.run_cycle())

        assert len(result.prop_sharp_pairs) == 1
        sharp, market = result.prop_sharp_pairs[0]
        assert sharp.prop_player_name == "LeBron James"
        assert market.player_name == "LeBron James"
        assert sharp.true_prob_over == 0.60


class TestPropArchiveLabelling:
    """run_cycle must hand the archiver BOTH the derived prop rungs (in the
    sector's sharp odds) and the raw Pinnacle prop anchors, so archive.db
    files the rungs as 'pinnacle_derived' and keeps the real quotes as
    'pinnacle'. The raw anchors must never reach matching or EV."""

    def _build_coord(self, archiver) -> AgentCoordinator:
        coord = TestNbaPropFlow()._build_coord()
        coord._archiver = archiver
        derived_rung = _make_sharp(
            event_id="nba::2026-04-20::prop::lebron_james::points::30",
            sector="nba",
            outcome_a="over",
            outcome_b="under",
            true_prob_a=0.0,
            prop_player_name="LeBron James",
            prop_stat_type="points",
            total_line=30.0,
            true_prob_over=0.22,
            true_prob_under=0.78,
        ).model_copy(update={"derived": True, "anchor_line": 25.5,
                             "anchor_prob_over": 0.60})
        raw_anchor = _make_sharp(
            event_id="nba::2026-04-20::prop::lebron_james::points::25.5",
            sector="nba",
            outcome_a="over",
            outcome_b="under",
            true_prob_a=0.0,
            prop_player_name="LeBron James",
            prop_stat_type="points",
            total_line=25.5,
            true_prob_over=0.60,
            true_prob_under=0.40,
        )
        prop_market = _make_market(
            market_id="kalshi-nba-pts-lebron-30",
            sector="nba",
            team_home="LAL",
            team_away="GSW",
            yes_team="LeBron James",
            yes_price=0.20,
            market_type=MarketType.player_prop,
            player_name="LeBron James",
            stat_type="points",
            threshold=30.0,
            event_id="nba::2026-04-20::prop::lebron_james::points::30",
        )

        async def _fetch(sector):  # noqa: ARG001
            return [prop_market], [derived_rung], [raw_anchor]

        coord._fetch_props = _fetch
        return coord, derived_rung, raw_anchor

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_archiver_receives_derived_rungs_and_raw_anchors(self, _save, _load):
        archiver = _noop_archiver()
        coord, derived_rung, raw_anchor = self._build_coord(archiver)
        result = _run(coord.run_cycle())

        archived = [o for call in archiver.archive_sharp_odds.call_args_list
                    for o in call.args[2]]
        assert derived_rung in archived
        assert raw_anchor in archived
        # The raw anchor is archive-only: never paired with a Kalshi market.
        paired = [s for s, _m in result.prop_sharp_pairs]
        assert paired == [derived_rung]

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_archive_db_books_split_quotes_from_model_output(
        self, _save, _load, tmp_path, monkeypatch,
    ):
        import sqlite3

        from evmax.archiver import DataArchiver

        db = tmp_path / "archive.db"
        monkeypatch.setattr("evmax.archiver.DB_PATH", db)
        coord, _rung, _anchor = self._build_coord(DataArchiver())
        _run(coord.run_cycle())

        with sqlite3.connect(db) as conn:
            rows = conn.execute(
                "SELECT book, total_line, derived, anchor_line, anchor_prob_over "
                "FROM archived_sharp_odds WHERE prop_player_name IS NOT NULL "
                "ORDER BY total_line"
            ).fetchall()
        assert rows == [
            ("pinnacle", 25.5, 0, None, None),
            ("pinnacle_derived", 30.0, 1, 25.5, 0.60),
        ]


class TestBaseballPropFlow:
    """Regression: baseball must be in AgentCoordinator._PROP_SECTORS so
    _fetch_props actually runs during a baseball scan. The whole MLB props
    pipeline (baseball_props_cache.py, ev/prop_pricing.py) was built and
    validated but silently never fired in production because this set was
    never updated — mirrors TestNbaPropFlow but for the baseball sector."""

    def _build_coord(self) -> AgentCoordinator:
        coord = AgentCoordinator(
            sectors=["baseball"],
            enable_models=False,
            enable_injuries=False,
            # Explicit sector, like the CLI's --sectors: without this the test
            # failed every day outside baseball's season window (from 11-06).
            respect_season_window=False,
        )

        # Non-empty game pool so the dead-sector prop guard doesn't cancel
        # the prop fetch (unmatched market ⇒ no game-gap noise, same as NBA).
        game_market = _make_market(
            market_id="kalshi-mlb-nyy-bos",
            sector="baseball",
            team_home="NYY",
            team_away="BOS",
            yes_team="NYY",
            yes_price=0.55,
        )

        async def _kalshi_stub(req):
            return _resp("kalshi", req.sector, [game_market])

        async def _sharp_stub(req):
            return _resp("sharp", req.sector, [])

        async def _standings_stub(req):
            return _resp("standings", req.sector, {})

        coord.kalshi_agent = _kalshi_stub
        coord.polymarket_us_agent = _empty_polymarket
        coord.sharp_agent = _sharp_stub
        coord.standings_agent = _standings_stub
        coord._archiver = _noop_archiver()
        coord._notifier = MagicMock()

        prop_market = _make_market(
            market_id="kalshi-mlb-strikeouts-cole",
            sector="baseball",
            team_home="NYY",
            team_away="BOS",
            yes_team="Gerrit Cole",
            yes_price=0.55,
            market_type=MarketType.player_prop,
            player_name="Gerrit Cole",
            stat_type="strikeouts",
            threshold=6.5,
            event_id="baseball::2026-07-13::prop::gerrit_cole::strikeouts::6.5",
        )
        prop_sharp = _make_sharp(
            event_id="baseball::2026-07-13::prop::gerrit_cole::strikeouts::6.5",
            sector="baseball",
            outcome_a="over",
            outcome_b="under",
            true_prob_a=0.0,
            prop_player_name="Gerrit Cole",
            prop_stat_type="strikeouts",
            total_line=6.5,
            true_prob_over=0.60,
            true_prob_under=0.40,
            prop_l15_games=15,
        )

        async def _mock_fetch_props(sector):
            return [prop_market], [prop_sharp], []

        coord._fetch_props = _mock_fetch_props
        return coord

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_prop_sharp_pairs_appear_in_result(self, _save, _load):
        coord = self._build_coord()
        result = _run(coord.run_cycle())

        assert len(result.prop_sharp_pairs) == 1
        sharp, market = result.prop_sharp_pairs[0]
        assert sharp.prop_player_name == "Gerrit Cole"
        assert market.player_name == "Gerrit Cole"
        assert sharp.true_prob_over == 0.60


class TestDeadSectorPropCancel:
    """Dead-sector prop guard: a sector whose game-market fetch SUCCEEDS with
    zero markets (offseason nba) has no games, so its in-flight prop fetch is
    cancelled instead of awaited for up to 20s of stats-API I/O. A FAILED
    game fetch keeps the old behavior — an empty pool from a fetch error is
    not evidence the sector is dead."""

    def _build_coord(self, *, kalshi_fails: bool) -> tuple[AgentCoordinator, dict]:
        coord = AgentCoordinator(
            sectors=["nba"],
            enable_models=False,
            enable_injuries=False,
        )

        # Gate the prop coroutine on this event. On the empty-markets path it
        # is NEVER set, so the coroutine cannot complete on its own — only the
        # guard's cancel can end it (a guard regression would instead surface
        # as the 20s wait_for timeout, caught by the wall-clock bound below).
        # On the failed-fetch path the failing stub sets it, so the coroutine
        # completes normally and the old await-the-props behavior is visible.
        release_props = asyncio.Event()

        async def _kalshi_empty(req):
            return _resp("kalshi", req.sector, [])

        async def _kalshi_boom(req):
            release_props.set()
            raise RuntimeError("kalshi down")

        async def _sharp_stub(req):
            return _resp("sharp", req.sector, [])

        async def _standings_stub(req):
            return _resp("standings", req.sector, {})

        coord.kalshi_agent = _kalshi_boom if kalshi_fails else _kalshi_empty
        coord.polymarket_us_agent = _empty_polymarket
        coord.sharp_agent = _sharp_stub
        coord.standings_agent = _standings_stub
        coord._archiver = _noop_archiver()
        coord._notifier = MagicMock()

        # Prop fetch that records whether it was cancelled or ran to the end.
        # No sleep on the success path — the test must not depend on timing.
        state = {"cancelled": False, "completed": False}

        prop_market = _make_market(
            market_id="kalshi-nba-pts-lebron",
            sector="nba",
            team_home="LAL",
            team_away="GSW",
            yes_team="LeBron James",
            yes_price=0.55,
            market_type=MarketType.player_prop,
            player_name="LeBron James",
            stat_type="points",
            threshold=25.5,
            event_id="nba::2026-04-20::prop::lebron_james::points::25.5",
        )
        prop_sharp = _make_sharp(
            event_id="nba::2026-04-20::prop::lebron_james::points::25.5",
            sector="nba",
            outcome_a="over",
            outcome_b="under",
            true_prob_a=0.0,
            prop_player_name="LeBron James",
            prop_stat_type="points",
            total_line=25.5,
            true_prob_over=0.60,
            true_prob_under=0.40,
            prop_l15_games=15,
        )

        async def _instrumented_fetch_props(sector):
            try:
                await release_props.wait()
                state["completed"] = True
                return [prop_market], [prop_sharp], []
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        coord._fetch_props = _instrumented_fetch_props
        return coord, state

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_zero_markets_cancels_prop_fetch(self, _save, _load):
        import time as _time

        coord, state = self._build_coord(kalshi_fails=False)
        t0 = _time.monotonic()
        result = _run(coord.run_cycle())
        elapsed = _time.monotonic() - t0

        assert result.prop_sharp_pairs == []
        assert state["completed"] is False
        assert state["cancelled"] is True
        # Guard regression would fall through to the 20s wait_for timeout
        # (which also cancels the task, setting the same flags) — the wall
        # clock is what distinguishes an immediate cancel from a timeout.
        assert elapsed < 10.0

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_failed_kalshi_fetch_keeps_prop_fetch(self, _save, _load):
        coord, state = self._build_coord(kalshi_fails=True)
        result = _run(coord.run_cycle())

        # Fetch FAILURE (not a clean empty pool) ⇒ props still awaited.
        assert state["completed"] is True
        assert state["cancelled"] is False
        assert len(result.prop_sharp_pairs) == 1


# ---------------------------------------------------------------------------
# Polymarket US venue integration — merge + shadow firewall
# ---------------------------------------------------------------------------


class TestPolymarketUsVenueCycle:
    """A mispriced Polymarket US market must flow through matching → EV gap
    with venue='polymarket_us', and the venue shadow firewall must zero its
    Kelly until settings.polymarket_us_live is flipped."""

    KALSHI_MARKETS = [
        _make_market(
            market_id="kalshi:nba-lal-gsw",
            sector="nba",
            team_home="Los Angeles Lakers",
            team_away="Golden State Warriors",
            yes_team="Los Angeles Lakers",
            # Both venues within the oversized-gap cap (evmax/ev/gap_cap.py).
            yes_price=0.48,
        ),
    ]

    POLYMARKET_MARKETS = [
        _make_market(
            market_id="polymarket_us:aec-nba-gsw-lal-2026-04-20:lal",
            sector="nba",
            team_home="Los Angeles Lakers",
            team_away="Golden State Warriors",
            yes_team="Los Angeles Lakers",
            yes_price=0.485,
            source=MarketSource.polymarket_us,
        ),
    ]

    SHARP = [
        _make_sharp(
            event_id="nba::2026-04-20::lakers_vs_warriors",
            sector="nba",
            outcome_a="Los Angeles Lakers",
            outcome_b="Golden State Warriors",
            true_prob_a=0.55,
        ),
    ]

    def _build_coord(self) -> AgentCoordinator:
        coord = AgentCoordinator(
            sectors=["nba"],
            enable_models=False,
            enable_injuries=False,
            bankroll=500.0,
            kelly_fraction=0.5,
        )

        async def _kalshi_stub(req):
            return _resp("kalshi", req.sector, self.KALSHI_MARKETS)

        async def _polymarket_stub(req):
            return _resp("polymarket_us", req.sector, self.POLYMARKET_MARKETS)

        async def _sharp_stub(req):
            return _resp("sharp", req.sector, self.SHARP)

        async def _standings_stub(req):
            return _resp("standings", req.sector, {})

        async def _no_props(self, sector):  # noqa: ARG001
            return [], [], []

        coord.kalshi_agent = _kalshi_stub
        coord.polymarket_us_agent = _polymarket_stub
        coord.sharp_agent = _sharp_stub
        coord.standings_agent = _standings_stub
        coord._fetch_props = _no_props.__get__(coord, AgentCoordinator)
        coord._archiver = _noop_archiver()
        coord._notifier = MagicMock()
        return coord

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_polymarket_gap_fires_with_venue_and_zero_kelly(self, _save, _load):
        # The shipped default now runs the Poly master switch ON (2026-09-18),
        # so raise the firewall explicitly to exercise the zeroing behavior:
        # an un-cleared Poly sector (nba is not in the allowlist) is shadow-bound.
        from evmax.settings import get_settings
        settings = get_settings()
        orig_live = settings.polymarket_us_live
        orig_sectors = settings.polymarket_us_live_sectors
        settings.polymarket_us_live = False
        settings.polymarket_us_live_sectors = "wnba"
        try:
            coord = self._build_coord()
            result = _run(coord.run_cycle())
        finally:
            settings.polymarket_us_live = orig_live
            settings.polymarket_us_live_sectors = orig_sectors

        assert result.markets_fetched == 2  # kalshi + polymarket merged
        by_venue = {g.venue: g for g in result.ev_gaps}
        assert set(by_venue) == {"kalshi", "polymarket_us"}

        pm_gap = by_venue["polymarket_us"]
        assert pm_gap.ev_pct > 0.05
        # Shadow firewall: kelly zeroed, excluded from bankroll sizing
        assert pm_gap.kelly_fraction == 0.0
        # ...but the pre-zero Kelly is kept for the would-be stake display.
        assert pm_gap.shadow_kelly_fraction is not None and pm_gap.shadow_kelly_fraction > 0
        # Kalshi gap unaffected
        assert by_venue["kalshi"].kelly_fraction > 0

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_polymarket_gap_sized_after_promotion(self, _save, _load, monkeypatch=None):
        from evmax.settings import get_settings
        coord = self._build_coord()
        settings = get_settings()
        original = settings.polymarket_us_live
        settings.polymarket_us_live = True
        try:
            result = _run(coord.run_cycle())
        finally:
            settings.polymarket_us_live = original

        pm_gaps = [g for g in result.ev_gaps if g.venue == "polymarket_us"]
        assert pm_gaps and pm_gaps[0].kelly_fraction > 0

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_venue_fetch_disabled_skips_polymarket(self, _save, _load):
        from evmax.settings import get_settings
        coord = self._build_coord()
        settings = get_settings()
        original = settings.polymarket_us_enabled
        settings.polymarket_us_enabled = False
        try:
            result = _run(coord.run_cycle())
        finally:
            settings.polymarket_us_enabled = original

        assert result.markets_fetched == 1  # kalshi only
        assert all(g.venue == "kalshi" for g in result.ev_gaps)


class TestNovigVenueCycle:
    """Novig markets (read from the watch-novig store) merge into the scan and
    stay shadow: novig_live is False by default, so Kelly is zeroed."""

    KALSHI = TestPolymarketUsVenueCycle.KALSHI_MARKETS
    NOVIG = [
        _make_market(
            market_id="novig:m-lal:home",
            sector="nba",
            team_home="Los Angeles Lakers",
            team_away="Golden State Warriors",
            yes_team="Los Angeles Lakers",
            yes_price=0.485,
            source=MarketSource.novig,
        ),
    ]

    def _build_coord(self) -> AgentCoordinator:
        coord = TestPolymarketUsVenueCycle()._build_coord()

        async def _empty_poly(req):
            return _resp("polymarket_us", req.sector, [])

        async def _novig_stub(req):
            return _resp("novig", req.sector, self.NOVIG)

        coord.polymarket_us_agent = _empty_poly
        coord.novig_agent = _novig_stub
        return coord

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_novig_gap_merges_as_shadow(self, _save, _load):
        result = _run(self._build_coord().run_cycle())
        assert result.markets_fetched == 2
        by_venue = {g.venue: g for g in result.ev_gaps}
        assert set(by_venue) == {"kalshi", "novig"}
        assert by_venue["novig"].kelly_fraction == 0.0
        assert by_venue["kalshi"].kelly_fraction > 0

    @patch("evmax.agents.coordinator._load_steam_cache", return_value={})
    @patch("evmax.agents.coordinator._save_steam_cache")
    def test_novig_disabled_skips_the_store(self, _save, _load):
        from evmax.settings import get_settings
        settings = get_settings()
        original = settings.novig_enabled
        settings.novig_enabled = False
        try:
            result = _run(self._build_coord().run_cycle())
        finally:
            settings.novig_enabled = original
        assert result.markets_fetched == 1
        assert all(g.venue == "kalshi" for g in result.ev_gaps)
