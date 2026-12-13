"""Novig exchange — read-only market data from the PUBLIC catalog routes.

Novig (a CFTC-registered exchange since June 2026) serves its catalog and
order books without a signature under ``/v3/public/...``
(docs.novig.com, "Also served without a signature"). No account or key is
used here.

Data model (docs.novig.com/api/concepts/universe-model):
  * an event is one game, ``description`` "Away @ Home", ``startsTs`` in ms;
  * a market is one question: ``MONEY`` (Home/Away), ``SPREAD`` (Home/Away,
    ``strike`` = the HOME handicap), ``TOTAL`` (Over/Under, ``strike`` = line);
  * each OUTCOME has its own book of resting BUY orders ("every order buys").

So the price to TAKE outcome X is ``1 − best resting bid on the other outcome``
(the counterparty buys the complement at ``1 − P``), and a maker joining X
bids at X's own best bid. A contract pays 1 cent, so ``qty`` × $0.01 is the
dollar face of a resting order.

Rate limit (measured 2026-12-12): the public BOOK route allows a burst of ~9
then ~2 requests/second per IP (429 + ``retry-after: 1`` beyond that). The
catalog list routes return a whole league in one call, so the book fetch is the
binding constraint: one book per market, ~1,800 NCAAB rungs in a two-day
window. The scan therefore never fetches Novig books itself: the
``evmax cleanup watch-novig`` poller fetches a SELECTED set of books in the
background and writes the latest prices to a store the scan reads
(:func:`save_latest` / :func:`load_latest`).

Fees (docs.novig.com/api/concepts/fees): taker ``c·P(1−P)`` with c = 0.03
pre-game and 0.06 in-game on game lines; makers never pay. See evmax/fees.py.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import structlog
from aiolimiter import AsyncLimiter

from evmax.clients.base import BaseAPIClient
from evmax.models.market import MarketSource, MarketType, PredictionMarket

logger = structlog.get_logger(__name__)

NOVIG_BASE_URL = "https://api.novig.com"
NOVIG_ID_PREFIX = "novig:"

# Public book route: ~2 req/s sustained per IP (measured). One process-wide
# limiter; the BaseAPIClient retry honors 429s that slip past it.
_NOVIG_BOOK_LIMITER = AsyncLimiter(2, 1.0)
# Catalog list routes (one call per league) — light, but keep them polite.
_NOVIG_CATALOG_LIMITER = AsyncLimiter(2, 1.0)

# evmax sector → Novig league names (docs: GET /v3/public/types/leagues).
# Two-way team sports only. Soccer (three Yes/No markets per game), tennis,
# UFC and esports are not wired: their outcome shapes differ and need their
# own parsers and settlement handling.
NOVIG_LEAGUE_MAP: dict[str, list[str]] = {
    "nfl": ["NFL"],
    "nba": ["NBA"],
    "ncaab": ["NCAAB"],
    "ncaaw": ["NCAAWB"],
    "ncaaf": ["NCAAF"],
    "nhl": ["NHL"],
    "baseball": ["MLB"],
    "wnba": ["WNBA"],
}

# Novig marketType → evmax MarketType. Everything else (team totals, halves,
# props, 3-way soccer) is skipped.
_MARKET_TYPES: dict[str, MarketType] = {
    "MONEY": MarketType.moneyline,
    "SPREAD": MarketType.spread,
    "TOTAL": MarketType.total,
}

_PREGAME = "OPEN_PREGAME"
_TRAILING_NUMBER = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*$")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _parse_ts(ms: Any) -> Optional[datetime]:
    try:
        return datetime.fromtimestamp(int(ms) / 1000.0, tz=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def split_event_teams(description: str) -> Optional[tuple[str, str]]:
    """``"Away @ Home"`` → ``(home, away)`` raw names, else None.

    Novig's docs call ``description`` display text; it is the only public field
    that names both teams (the participants route needs a key). Exactly one
    ``" @ "`` is required — anything else is rejected rather than guessed.
    """
    if not description or description.count(" @ ") != 1:
        return None
    away, home = (p.strip() for p in description.split(" @ "))
    if not away or not home:
        return None
    return home, away


@dataclass(frozen=True)
class NovigStub:
    """One selectable YES contract, before its book is fetched.

    ``yes_outcome_id`` / ``no_outcome_id`` name the two outcome books the
    prices come from. ``market`` is a PredictionMarket with PLACEHOLDER prices
    (0.5 / 0.5) used only for matching; :func:`price_stub` returns the priced copy.
    """

    novig_market_id: str
    yes_outcome_id: str
    no_outcome_id: str
    market: PredictionMarket


def _canon(sector: str, name: str) -> Optional[str]:
    from evmax.matching.normalizer import NameNormalizer

    out = NameNormalizer(sector).normalize(name)
    return out or None


def build_stubs(
    sector: str,
    events: list[dict[str, Any]],
    markets: list[dict[str, Any]],
) -> list[NovigStub]:
    """Turn catalog events + markets into unpriced YES-contract stubs.

    Emission mirrors Polymarket US (evmax/clients/polymarket_us.py):
      * MONEY  → one contract per side (YES = that team), id ``novig:{m}:home|away``;
      * SPREAD → one contract, YES = the HOME outcome at its own signed handicap
                 (the away side is the NO-side derivation downstream);
      * TOTAL  → one contract, YES = Over at ``strike``.
    Markets whose event is missing, not pre-game, or unparseable are skipped.
    """
    by_event: dict[str, dict[str, Any]] = {e.get("eventId"): e for e in events if e.get("eventId")}
    team_cache: dict[str, Optional[tuple[str, str, datetime, str]]] = {}

    def _event_info(event_id: str) -> Optional[tuple[str, str, datetime, str]]:
        if event_id in team_cache:
            return team_cache[event_id]
        info = None
        ev = by_event.get(event_id)
        if ev is not None and ev.get("status") == _PREGAME:
            teams = split_event_teams(ev.get("description") or "")
            start = _parse_ts(ev.get("startsTs"))
            if teams and start:
                home = _canon(sector, teams[0])
                away = _canon(sector, teams[1])
                if home and away and home != away:
                    info = (home, away, start, ev.get("description") or "")
        team_cache[event_id] = info
        return info

    stubs: list[NovigStub] = []
    for m in markets:
        mtype = _MARKET_TYPES.get(m.get("marketType") or "")
        if mtype is None or m.get("status") != "OPEN":
            continue
        info = _event_info(m.get("eventId") or "")
        if info is None:
            continue
        home, away, start, title = info
        by_side = {(o.get("side") or "").upper(): o for o in m.get("outcomes") or []}
        mid = m.get("marketId")
        if not mid:
            continue
        base = dict(
            source=MarketSource.novig, sector=sector, title=title,
            yes_price=0.5, no_price=0.5,
            team_home=home, team_away=away, event_date=start,
            volume_usd=float(m.get("volume") or 0) / 100.0,
        )
        if mtype == MarketType.moneyline:
            h, a = by_side.get("HOME"), by_side.get("AWAY")
            if not h or not a:
                continue
            for yes, no, team, key in ((h, a, home, "home"), (a, h, away, "away")):
                mk_id = f"{NOVIG_ID_PREFIX}{mid}:{key}"
                stubs.append(NovigStub(mid, yes["outcomeId"], no["outcomeId"], PredictionMarket(
                    id=mk_id, ticker=mk_id, market_type=mtype, yes_team=team, line=None, **base,
                )))
        elif mtype == MarketType.spread:
            h, a = by_side.get("HOME"), by_side.get("AWAY")
            if not h or not a:
                continue
            line = _home_handicap(h, m.get("strike"))
            if line is None:
                continue
            mk_id = f"{NOVIG_ID_PREFIX}{mid}"
            stubs.append(NovigStub(mid, h["outcomeId"], a["outcomeId"], PredictionMarket(
                id=mk_id, ticker=mk_id, market_type=mtype, yes_team=home, line=line, **base,
            )))
        else:  # total
            over, under = by_side.get("OVER"), by_side.get("UNDER")
            try:
                line = float(m.get("strike"))
            except (TypeError, ValueError):
                continue
            if not over or not under:
                continue
            mk_id = f"{NOVIG_ID_PREFIX}{mid}"
            stubs.append(NovigStub(mid, over["outcomeId"], under["outcomeId"], PredictionMarket(
                id=mk_id, ticker=mk_id, market_type=mtype, yes_team="over", line=line, **base,
            )))
    return stubs


def _home_handicap(home_outcome: dict[str, Any], strike: Any) -> Optional[float]:
    """The HOME side's signed handicap, read from its own outcome name.

    The outcome name ("MIN +5.5", "KC -1.5") is the HOME team's handicap and
    agrees with ``strike`` on every market observed 2026-12-12. Both are read;
    a disagreement means the convention changed, so the market is dropped
    rather than priced on the wrong side.
    """
    match = _TRAILING_NUMBER.search(home_outcome.get("name") or "")
    try:
        from_strike = float(strike) if strike is not None else None
    except (TypeError, ValueError):
        from_strike = None
    from_name = float(match.group(1)) if match else None
    if from_name is None:
        return from_strike
    if from_strike is not None and abs(from_name - from_strike) > 1e-9:
        logger.warning("novig_spread_sign_mismatch", name=home_outcome.get("name"), strike=strike)
        return None
    return from_name


def best_bid(orders: list[dict[str, Any]]) -> Optional[tuple[float, float]]:
    """``(price, qty)`` at the best (highest) resting bid, qty summed over that level."""
    best_p: Optional[float] = None
    qty = 0.0
    for o in orders or []:
        try:
            p = float(o.get("price"))
            q = float(o.get("qty") or 0)
        except (TypeError, ValueError):
            continue
        if q <= 0 or not (0.0 < p < 1.0):
            continue
        if best_p is None or p > best_p + 1e-12:
            best_p, qty = p, q
        elif abs(p - best_p) <= 1e-12:
            qty += q
    return None if best_p is None else (best_p, qty)


def price_stub(stub: NovigStub, book: dict[str, Any]) -> Optional[PredictionMarket]:
    """Price a stub from its market's book. Two-sided books only.

    YES ask = 1 − best bid on the NO outcome; NO ask = 1 − best bid on the YES
    outcome. A side with no resting bid has no taker price, so the contract is
    dropped (mirrors Polymarket US requiring both sides quoted).
    """
    orders = (book or {}).get("orders") or {}
    yes_bid = best_bid(orders.get(stub.yes_outcome_id) or [])
    no_bid = best_bid(orders.get(stub.no_outcome_id) or [])
    if yes_bid is None or no_bid is None:
        return None
    yes_ask = round(1.0 - no_bid[0], 4)
    no_ask = round(1.0 - yes_bid[0], 4)
    if not (0.0 < yes_ask < 1.0 and 0.0 < no_ask < 1.0):
        return None
    return stub.market.model_copy(update={
        "yes_price": yes_ask,
        "no_price": no_ask,
        "yes_bid": yes_bid[0],
        "no_bid": no_bid[0],
        # Dollars a YES taker can spend at the best ask: the contracts resting
        # at the best NO bid, each costing the YES ask (1 contract = $0.01 face).
        "yes_ask_depth_usd": round(no_bid[1] * 0.01 * yes_ask, 2),
        "fetched_at": datetime.now(timezone.utc),
    })


class NovigClient(BaseAPIClient):
    """Read-only client for Novig's public (unsigned) catalog and book routes."""

    def __init__(self) -> None:
        super().__init__(
            base_url=NOVIG_BASE_URL,
            concurrency=4,
            timeout=15.0,
            max_retries=4,
            retry_max_wait=8.0,
        )

    async def _paged(self, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        after: Optional[str] = None
        for _ in range(20):  # 20 × 5000 rows is far beyond any league
            q = dict(params, limit=5000)
            if after:
                q["after"] = after
            await _NOVIG_CATALOG_LIMITER.acquire()
            data = await self._get(path, params=q)
            items.extend(data.get("items") or [])
            after = data.get("next")
            if not after or not data.get("items"):
                break
        return items

    async def get_catalog(
        self, sector: str, horizon: timedelta,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Pre-game events and their MONEY/SPREAD/TOTAL markets within ``horizon``."""
        leagues = NOVIG_LEAGUE_MAP.get(sector.lower(), [])
        if not leagues:
            return [], []
        now = _now_ms()
        until = now + int(horizon.total_seconds() * 1000)
        common = {"league": ",".join(leagues), "startsAfter": now, "startsBefore": until}
        events = await self._paged(
            "/v3/public/catalog/events", dict(common, status=_PREGAME),
        )
        markets = await self._paged(
            "/v3/public/catalog/markets",
            dict(common, eventStatus=_PREGAME, marketType=",".join(_MARKET_TYPES)),
        )
        return events, markets

    async def get_market(self, market_id: str) -> Optional[dict[str, Any]]:
        await _NOVIG_BOOK_LIMITER.acquire()
        try:
            return await self._get(f"/v3/public/catalog/markets/{market_id}")
        except Exception as e:  # noqa: BLE001
            logger.warning("novig_market_fetch_failed", market_id=market_id, error=str(e))
            return None

    async def get_book(self, market_id: str) -> Optional[dict[str, Any]]:
        """Best price level of both outcomes' books (``depth=1``)."""
        await _NOVIG_BOOK_LIMITER.acquire()
        try:
            return await self._get(
                f"/v3/public/catalog/markets/{market_id}/book", params={"depth": 1},
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("novig_book_fetch_failed", market_id=market_id, error=str(e))
            return None

    async def price_stubs(self, stubs: list[NovigStub]) -> list[PredictionMarket]:
        """Fetch one book per distinct Novig market and price every stub on it."""
        by_market: dict[str, list[NovigStub]] = {}
        for s in stubs:
            by_market.setdefault(s.novig_market_id, []).append(s)
        books = await asyncio.gather(*(self.get_book(mid) for mid in by_market))
        out: list[PredictionMarket] = []
        for (mid, group), book in zip(by_market.items(), books):
            if not book:
                continue
            for s in group:
                priced = price_stub(s, book)
                if priced is not None:
                    out.append(priced)
        return out


# ---------------------------------------------------------------------------
# Latest-price store (written by the watch-novig poller, read by the scan)
# ---------------------------------------------------------------------------

def _store_dir() -> Path:
    """``$EVMAX_DB_DIR/novig`` when set (a worktree reading the main checkout's
    data), else this checkout's ``data/novig``."""
    from evmax.db_location import resolve_db_path

    return resolve_db_path("novig", Path(__file__).resolve().parents[2] / "data" / "novig")


def _store_path(sector: str) -> Path:
    return _store_dir() / f"latest_{sector.lower()}.json"


def save_latest(sector: str, markets: list[PredictionMarket]) -> None:
    """Merge freshly priced markets into the sector's store (keyed by id).

    A market not re-fetched this sweep keeps its older snapshot (and its own
    ``fetched_at``), so readers judge staleness per market. Markets whose game
    has started are dropped.
    """
    from evmax.db_location import readonly_enabled

    if readonly_enabled():
        # EVMAX_DB_DIR / EVMAX_DB_READONLY point at another checkout's data,
        # which must never be written by accident (same rule as the databases).
        logger.info("novig_store_write_skipped_readonly", sector=sector)
        return
    path = _store_path(sector)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = {m.id: m for m in _read_store(path)}
    for m in markets:
        current[m.id] = m
    now = datetime.now(timezone.utc)
    keep = [m for m in current.values() if m.event_date is None or m.event_date > now]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([m.model_dump(mode="json") for m in keep]))
    tmp.replace(path)


def _read_store(path: Path) -> list[PredictionMarket]:
    if not path.exists():
        return []
    try:
        return [PredictionMarket.model_validate(r) for r in json.loads(path.read_text())]
    except Exception as e:  # noqa: BLE001 — a corrupt store never breaks a scan
        logger.warning("novig_store_read_failed", path=str(path), error=str(e))
        return []


def load_latest(sector: str, max_age_secs: float) -> list[PredictionMarket]:
    """Pre-game Novig markets for ``sector`` priced within ``max_age_secs``."""
    now = datetime.now(timezone.utc)
    out = []
    for m in _read_store(_store_path(sector)):
        if m.event_date is not None and m.event_date <= now:
            continue
        if (now - m.fetched_at).total_seconds() > max_age_secs:
            continue
        out.append(m)
    return out


def split_novig_id(market_id: str) -> tuple[Optional[str], Optional[str]]:
    """``novig:{marketId}[:home|away][:no]`` → ``(marketId, side_key)``."""
    if not market_id or not market_id.startswith(NOVIG_ID_PREFIX):
        return None, None
    parts = market_id[len(NOVIG_ID_PREFIX):].split(":")
    if parts and parts[-1] == "no":
        parts = parts[:-1]
    if not parts or not parts[0]:
        return None, None
    return parts[0], (parts[1] if len(parts) > 1 else None)
