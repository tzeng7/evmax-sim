"""Lower-tier tennis (ATP Challenger, WTA 125, ITF) as a shadow-only sector.

Added 2026-12-09 to measure whether LOW-LIMIT Pinnacle lines leave a Kalshi
edge. ``tennis_minor`` is its own category, so its mode (shadow) can never
leak into the live ``tennis`` category. Kalshi lists these tiers in separate
series from the tour, and Pinnacle names their leagues "ATP Challenger ...",
"WTA 125k ..." and "ITF Men/Women ...".

The Kalshi fixture is a trimmed live payload captured 2026-12-09
(tests/fixtures/kalshi/tennis_minor_2026-12-09.json).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from evmax.clients import esports_pinnacle as ep
from evmax.clients.esports_pinnacle import PinnacleGuestClient, _name_matched_sector
from evmax.clients.kalshi import SECTOR_SERIES_MAP, KalshiClient
from evmax.models.market import MarketType

FIXTURE = Path(__file__).parent / "fixtures" / "kalshi" / "tennis_minor_2026-12-09.json"
MINOR_SERIES = {"KXATPCHALLENGERMATCH", "KXWTACHALLENGERMATCH", "KXITFMATCH", "KXITFWMATCH"}


# --- registry: a separate, shadow-only, sharp-only category ------------------------

class TestCategory:
    def test_category_is_shadow_sharp_only_kalshi_settled(self):
        from evmax.categories import get_category, validate_registry

        validate_registry()
        spec = get_category("tennis_minor")
        assert spec.mode == "shadow"
        assert list(spec.models) == ["sharp"]
        assert spec.resolver == "kalshi_settlement"
        assert [str(getattr(t, "value", t)) for t in spec.market_types] == ["moneyline"]

    def test_effective_mode_is_shadow(self):
        from evmax.modes import get_mode

        assert get_mode("tennis_minor") == "shadow"

    def test_series_are_wired_and_disjoint_from_live_tennis(self):
        assert set(SECTOR_SERIES_MAP["tennis_minor"]) == MINOR_SERIES
        assert not set(SECTOR_SERIES_MAP["tennis"]) & MINOR_SERIES

    def test_resolves_from_kalshi_settlement(self):
        from evmax.agents.cleanup.resolver import KALSHI_SETTLEMENT_SECTORS

        assert "tennis_minor" in KALSHI_SETTLEMENT_SECTORS

    def test_generic_models_are_zeroed_explicitly(self):
        from evmax.agents.models.ensemble_agent import EnsembleModelAgent

        overrides = EnsembleModelAgent.SECTOR_WEIGHT_OVERRIDES["tennis_minor"]
        assert overrides == {"elo": 0.0, "form": 0.0, "poisson": 0.0}

    def test_handler_shares_the_tennis_alias_map(self):
        from evmax.sectors.registry import get_handler

        minor, tour = get_handler("tennis_minor"), get_handler("tennis")
        assert minor.name == "tennis_minor"
        assert minor._aliases == tour._aliases and minor._aliases
        for name in ("Alex de Minaur", "Nicolas Kicker", "Hugo Hashimoto"):
            assert minor.normalize_team(name) == tour.normalize_team(name)


# --- Pinnacle league routing ------------------------------------------------------------

class TestPinnacleRouting:
    @pytest.mark.parametrize("league", [
        "ATP Challenger Trnava - R16",
        "ATP Challenger Nonthaburi - QF",
        "WTA 125k Colina - R3",
        "WTA 125K Newport - Final",
        "WTA Challenger Sopo - R16",
        "ITF Men Singapore - R16",
        "ITF Women Lima - R16",
    ])
    def test_lower_tiers_route_to_tennis_minor(self, league):
        assert _name_matched_sector(league) == "tennis_minor"

    @pytest.mark.parametrize("league", [
        "ATP Paris - R32",
        "WTA Hong Kong - QF",
        "Next Generation ATP Finals - Round Robin",
        "ATP World Tour Finals - Final",
    ])
    def test_tour_level_stays_tennis(self, league):
        assert _name_matched_sector(league) == "tennis"

    def test_sector_is_name_matched_on_the_tennis_sport(self):
        assert "tennis_minor" in ep.NAME_MATCHED_SECTORS
        assert ep.SECTOR_SPORT_LEAGUES["tennis_minor"][0] == ep.SECTOR_SPORT_LEAGUES["tennis"][0] == 33


# --- Kalshi parse + match, end to end ----------------------------------------------

@pytest.fixture
def _no_cache(monkeypatch):
    from evmax import settings as settings_module

    settings = settings_module.get_settings()
    monkeypatch.setattr(settings, "offline_mode", False)
    monkeypatch.setattr(settings, "cache_ttl_secs", 0)
    monkeypatch.setattr(settings, "kalshi_ws_enabled", False)


def _kalshi_markets():
    data = json.loads(FIXTURE.read_text())

    async def fake_get(path, params=None):
        series = (params or {}).get("series_ticker", "")
        payload = data.get(series, {"markets": [], "events": []})
        if path == "/markets":
            return {"markets": payload["markets"]}
        if path == "/events":
            return {"events": payload["events"]}
        return {}

    async def run():
        async with KalshiClient() as client:
            with patch.object(client, "_get", side_effect=fake_get):
                return await client.get_markets(sector="tennis_minor")

    return asyncio.run(run())


class TestKalshiParse:
    def test_parses_players_from_short_titles(self, _no_cache):
        from evmax.sectors.registry import get_handler

        norm = get_handler("tennis_minor").normalize_team
        markets = _kalshi_markets()
        assert len(markets) == 6
        expected = {
            "KXATPCHALLENGERMATCH": {norm("Alvaro Guillen Meza"), norm("Nicolas Kicker")},
            "KXITFMATCH": {norm("Ryan Seggerman"), norm("Hugo Hashimoto")},
            "KXITFWMATCH": {norm("Rasheeda McAdoo"), norm("Jessica Hinojosa Gomez")},
        }
        for m in markets:
            series = m.ticker.split("-", 1)[0]
            pair = expected[series]
            assert len(pair) == 2
            assert m.sector == "tennis_minor"
            assert m.market_type == MarketType.moneyline
            # Both players come from the event title ("Guillen Meza vs Kicker").
            # The parser keeps the title's spelling; the matcher normalizes it.
            assert {norm(m.team_home), norm(m.team_away)} == pair
            assert m.yes_team in pair
        # Each event yields one YES market per player.
        assert {m.yes_team for m in markets} == set().union(*expected.values())


def _pinnacle_kicker_match():
    """The same Challenger match as the Kalshi fixture, in Pinnacle's shape."""
    matchup = {
        "id": 9001, "startTime": "2026-12-10T15:00:00Z",
        "participants": [
            {"name": "Alvaro Guillen Meza", "alignment": "home"},
            {"name": "Nicolas Kicker", "alignment": "away"},
        ],
    }
    markets = [{
        "matchupId": 9001, "type": "moneyline", "period": 0, "status": "open",
        "isAlternate": False, "limits": [{"amount": 1750, "type": "maxRiskStake"}],
        "prices": [{"designation": "home", "price": 160},
                   {"designation": "away", "price": -190}],
    }]
    client = PinnacleGuestClient()
    return asyncio.run(client._fetch_matchup_odds(matchup, "tennis_minor", markets_override=markets))


class TestMatchAndAlign:
    def test_kalshi_markets_match_pinnacle_and_orient_yes(self, _no_cache):
        from evmax.matching.alignment import align_yes_side
        from evmax.matching.engine import MatchingEngine
        from evmax.matching.normalizer import NameNormalizer

        sharp = _pinnacle_kicker_match()
        assert len(sharp) == 1
        assert sharp[0].sector == "tennis_minor"
        assert sharp[0].event_id.startswith("tennis_minor::")
        assert sharp[0].max_stake == 1750.0

        challenger = [m for m in _kalshi_markets() if m.ticker.startswith("KXATPCHALLENGERMATCH")]
        pairs = MatchingEngine().match_all(challenger, sharp)
        assert len(pairs) == 2

        norm = NameNormalizer("tennis_minor")
        for market, odds, _conf in pairs:
            alignment = align_yes_side(market, odds, norm)
            assert alignment is not None
            yes_is_kicker = market.ticker.endswith("-KIC")
            # Kicker is Pinnacle's away side = outcome_b.
            assert alignment.is_outcome_b is yes_is_kicker
