"""Sector handler registry."""

from evmax.sectors.base import SectorHandler
from evmax.sectors.nfl import NFLHandler
from evmax.sectors.nba import NBAHandler
from evmax.sectors.ncaab import NCAABHandler
from evmax.sectors.ncaaf import NCAAFHandler
from evmax.sectors.soccer import SoccerHandler
from evmax.sectors.worldcup import WorldCupHandler
from evmax.sectors.lol import LoLHandler
from evmax.sectors.cs2 import CS2Handler
from evmax.sectors.valorant import ValorantHandler
from evmax.sectors.tennis import TennisHandler, TennisMinorHandler
from evmax.sectors.ufc import UFCHandler
from evmax.sectors.baseball import BaseballHandler
from evmax.sectors.ncaaw import NCAAWHandler
from evmax.sectors.nhl import NHLHandler
from evmax.sectors.wnba import WNBAHandler

_REGISTRY: dict[str, SectorHandler] = {
    "nfl": NFLHandler(),
    "nba": NBAHandler(),
    "ncaab": NCAABHandler(),
    "ncaaf": NCAAFHandler(),
    "ncaaw": NCAAWHandler(),
    "soccer": SoccerHandler(),
    "worldcup": WorldCupHandler(),
    "lol": LoLHandler(),
    "cs2": CS2Handler(),
    "valorant": ValorantHandler(),
    "tennis": TennisHandler(),
    "tennis_minor": TennisMinorHandler(),
    "ufc": UFCHandler(),
    "baseball": BaseballHandler(),
    "nhl": NHLHandler(),
    "wnba": WNBAHandler(),
}

ALL_SECTORS = list(_REGISTRY.keys())


def get_handler(sector: str) -> SectorHandler:
    """Get the handler for a sector. Raises KeyError if not found."""
    sector = sector.lower()
    if sector not in _REGISTRY:
        raise KeyError(f"Unknown sector: {sector!r}. Available: {ALL_SECTORS}")
    return _REGISTRY[sector]
