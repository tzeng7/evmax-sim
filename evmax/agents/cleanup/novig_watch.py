"""Background Novig price capture (``evmax cleanup watch-novig``).

Novig's public book route allows ~2 requests/second per IP (see
evmax/clients/novig.py), and Novig lists every game with a deep ladder
(~1,800 NCAAB spread/total rungs in a two-day window). A scan cannot fetch
those books inside its sector deadline, so this poller does it in the
background and the scan reads the result (``novig.load_latest``).

Each sweep:
  1. fetches Novig's catalog and Pinnacle's lines for every sector;
  2. keeps only contracts Pinnacle prices DIRECTLY (:func:`select_stubs`):
     moneylines, and spread/total rungs at a line Pinnacle posts, at most
     ``MAX_RUNGS_PER_TYPE`` per game and market type, nearest 50/50 first;
  3. refreshes a contract only when it is due (:func:`refresh_interval_secs`:
     every 5 min inside 2 h of the start, 15 min inside 24 h, hourly beyond);
  4. fetches the due books soonest game first, up to ``budget`` books;
  5. writes the prices to the store the scan reads and archives every snapshot
     to archive.db (``archived_kalshi_markets`` + ``archived_orderbook_depth``,
     keyed by the full ``novig:...`` id like Polymarket US rows).

The near-tip refreshes are the Novig CLOSE: backfill_clv reads the last
pre-start snapshot under the same id, so Novig rows need no watch-closes hook.
Only pre-game events are fetched, so no in-play print can become a close.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import structlog

from evmax.clients.novig import (
    NOVIG_LEAGUE_MAP,
    NovigClient,
    NovigStub,
    _read_store,
    _store_path,
    build_stubs,
    save_latest,
)
from evmax.models.market import MarketType, PredictionMarket
from evmax.models.odds import SharpOdds

logger = structlog.get_logger(__name__)

MAX_RUNGS_PER_TYPE = 3
DEFAULT_HORIZON_DAYS = 2
# Weekly sectors list games days ahead (mirrors scan_horizon_days in categories.yaml).
HORIZON_DAYS = {"nfl": 7, "ncaaf": 7}
_EXACT = 0.01


def refresh_interval_secs(hours_to_start: float) -> int:
    """How stale a snapshot may get before the poller re-fetches it."""
    if hours_to_start <= 2:
        return 300
    if hours_to_start <= 24:
        return 900
    return 3600


def select_stubs(
    sector: str,
    stubs: list[NovigStub],
    sharp_odds: list[SharpOdds],
    max_rungs: int = MAX_RUNGS_PER_TYPE,
) -> list[NovigStub]:
    """Contracts Pinnacle prices directly, ``event_id`` set from the match.

    * moneyline: any matched contract;
    * total: the matched Pinnacle record's ``total_line`` equals the rung;
    * spread: the matched Pinnacle rung is the SAME bet as the YES contract
      (``alignment.spread_rung_prices_yes``, exact line).
    Per (game, market type) at most ``max_rungs`` rungs survive, those whose
    Pinnacle probability is nearest 0.5 (the main-line neighbourhood, where the
    venues' liquidity is).
    """
    if not stubs or not sharp_odds:
        return []
    from evmax.matching.alignment import align_yes_side, spread_rung_prices_yes
    from evmax.matching.engine import MatchingEngine

    engine = MatchingEngine()
    normalizer = engine.normalizer_for(sector)
    by_id = {s.market.id: s for s in stubs}
    matched = engine.match_all([s.market for s in stubs], sharp_odds)

    keep: dict[tuple, list[tuple[float, NovigStub]]] = {}
    for market, sharp, _conf in matched:
        stub = by_id.get(market.id)
        if stub is None:
            continue
        mt = market.market_type
        if mt == MarketType.moneyline:
            # A moneyline fuzzy-matched to a ::spread / ::total record (Pinnacle
            # posts no moneyline for the game) is not a direct price.
            if sharp.spread_line is not None or sharp.total_line is not None:
                continue
            closeness = 0.0
        elif mt == MarketType.total:
            if sharp.total_line is None or market.line is None:
                continue
            if abs(sharp.total_line - market.line) > _EXACT:
                continue
            p = sharp.true_prob_over if sharp.true_prob_over is not None else 0.5
            closeness = abs(p - 0.5)
        elif mt == MarketType.spread:
            alignment = align_yes_side(market, sharp, normalizer)
            if not spread_rung_prices_yes(market, sharp, alignment, _EXACT):
                continue
            closeness = abs(sharp.true_prob_a - 0.5)
        else:
            continue
        priced = NovigStub(
            stub.novig_market_id, stub.yes_outcome_id, stub.no_outcome_id,
            market.model_copy(update={"event_id": sharp.event_id}),
        )
        game = sharp.event_id.split("::spread")[0].split("::total")[0]
        keep.setdefault((game, mt.value), []).append((closeness, priced))

    out: list[NovigStub] = []
    for (_game, mt), group in keep.items():
        group.sort(key=lambda t: t[0])
        limit = len(group) if mt == MarketType.moneyline.value else max_rungs
        out.extend(s for _c, s in group[:limit])
    return out


def due_stubs(
    stubs: list[NovigStub],
    last_fetched: dict[str, datetime],
    now: datetime,
) -> list[NovigStub]:
    """Stubs whose snapshot is missing or older than its refresh interval."""
    out = []
    for s in stubs:
        start = s.market.event_date
        if start is None or start <= now:
            continue
        hours = (start - now).total_seconds() / 3600.0
        last = last_fetched.get(s.market.id)
        if last is None or (now - last).total_seconds() >= refresh_interval_secs(hours):
            out.append(s)
    return out


def take_budget(stubs: list[NovigStub], budget: int) -> list[NovigStub]:
    """Soonest games first; stop before the distinct-book count passes ``budget``.

    A moneyline is two stubs on ONE book, so the budget counts books.
    """
    ordered = sorted(stubs, key=lambda s: (s.market.event_date, s.novig_market_id))
    chosen: list[NovigStub] = []
    books: set[str] = set()
    for s in ordered:
        if s.novig_market_id not in books:
            if len(books) >= budget:
                continue
            books.add(s.novig_market_id)
        chosen.append(s)
    return chosen


@dataclass
class SweepStats:
    sectors: dict[str, dict] = field(default_factory=dict)
    books: int = 0
    priced: int = 0
    archived: int = 0


async def run_sweep(
    sectors: list[str],
    budget: int = 300,
    archive: bool = True,
    novig: Optional[NovigClient] = None,
) -> SweepStats:
    """One poller sweep over ``sectors`` (see module docstring)."""
    from evmax.clients.esports_pinnacle import PinnacleGuestClient

    stats = SweepStats()
    now = datetime.now(timezone.utc)

    async def _sector_inputs(client: NovigClient, pin: PinnacleGuestClient, sector: str):
        horizon = timedelta(days=HORIZON_DAYS.get(sector, DEFAULT_HORIZON_DAYS))
        try:
            (events, markets), sharp = await asyncio.gather(
                client.get_catalog(sector, horizon), pin.get_odds(sector),
            )
        except Exception as e:  # noqa: BLE001 — one sector never stops the sweep
            logger.warning("novig_watch_sector_failed", sector=sector, error=str(e))
            return sector, [], 0
        stubs = build_stubs(sector, events, markets)
        return sector, select_stubs(sector, stubs, sharp), len(stubs)

    own = novig is None
    client = novig or NovigClient()
    if own:
        await client.__aenter__()
    try:
        async with PinnacleGuestClient() as pin:
            results = await asyncio.gather(*(_sector_inputs(client, pin, s) for s in sectors))
        due_all: list[NovigStub] = []
        for sector, selected, n_stubs in results:
            last = {m.id: m.fetched_at for m in _read_store(_store_path(sector))}
            due = due_stubs(selected, last, now)
            stats.sectors[sector] = {"listed": n_stubs, "selected": len(selected), "due": len(due)}
            due_all.extend(due)
        chosen = take_budget(due_all, budget)
        stats.books = len({s.novig_market_id for s in chosen})
        priced = await client.price_stubs(chosen)
    finally:
        if own:
            await client.__aexit__(None, None, None)

    stats.priced = len(priced)
    by_sector: dict[str, list[PredictionMarket]] = {}
    for m in priced:
        by_sector.setdefault(m.sector, []).append(m)
    for sector, markets in by_sector.items():
        save_latest(sector, markets)
        stats.sectors[sector]["priced"] = len(markets)
        if archive:
            stats.archived += _archive(sector, markets)
    return stats


def _archive(sector: str, markets: list[PredictionMarket]) -> int:
    """Archive one sweep's Novig prices + top-of-book depth (fresh session per sweep)."""
    from evmax.archiver import DataArchiver

    session_id = "novig-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    archiver = DataArchiver()
    n = archiver.archive_kalshi_markets(session_id, sector, markets)
    archiver.archive_orderbook_depth(session_id, sector, [
        {
            "ticker": m.id,
            "yes_ask": m.yes_price,
            "yes_ask_depth_usd": m.yes_ask_depth_usd,
            "yes_bid": m.yes_bid,
            "source": "novig_rest",
        }
        for m in markets
    ])
    return n


def default_sectors() -> list[str]:
    return list(NOVIG_LEAGUE_MAP)
