"""Polymarket US gateway API client.

Polymarket US (QCX LLC, the CFTC-regulated exchange from the QCEX
acquisition) is a completely separate API from international Polymarket —
no CLOB, no Gamma, no blockchain identifiers. Market slugs and integer ids
are the only keys.

Docs:  https://docs.polymarket.us/  (index: /llms.txt)
Base:  https://gateway.polymarket.us  (v1 + v2)

Public market data requires NO authentication. The Ed25519 API key
(keyId + secretKey from polymarket.us/developer) is only needed for
trading, portfolio, and WebSocket subscriptions — signing is implemented
here for the read paths that will eventually need it, but every endpoint
this client calls today works unauthenticated.

Sports hierarchy: Sport → League → Event (game) → markets[] → marketSides[].
`GET /v2/leagues/{slug}/events` is the scanner workhorse: one call per
league returns every upcoming game with its embedded markets and live quotes.
Since ~2026-10-19 that feed embeds ONLY the full-game winner market (NFL, NBA,
CFB checked 2026-11-21), although each event's `marketCounts` still reports
its spreads/totals (e.g. 300 for one NFL game). `GET /v1/events/slug/{slug}`
returns the full market list in the same shape, so `get_markets` re-fetches
an event through it when the feed omitted spreads/totals the event has — only
for the sectors in `_DETAIL_FETCH_SECTORS` and only for games starting inside
the sector's scan window, because the full event also carries every player
prop (~3 MB per NFL game).

Payload conventions (verified live 2026-07-08):
  - side.quote.value       — the ASK to buy that side, 0–1 decimal string
  - side.long              — True for the market's canonical (long) side
  - side.team.ordering     — "home"/"away" (authoritative; trust long/Yes
                             sides only — the No side of soccer outcome
                             markets carries a bogus ordering)
  - market.line            — spread/total line; for spreads it is the LONG
                             side's handicap (+3.5 = long team covers +3.5)
  - market.sportsMarketType — period qualifier lives here
                             ("baseball_team_full_game_spread" vs
                             "..._first_five_spread"); only full-game
                             markets are kept
  - soccer "drawable_outcome" markets are one market PER OUTCOME with
    Yes/No sides (team=None on the draw market) — same shape as Kalshi's
    per-outcome YES markets, so they map 1:1
"""

from __future__ import annotations

import asyncio
import base64
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import httpx
import structlog
from aiolimiter import AsyncLimiter

from evmax.sectors.soccer_leagues import league_for_polymarket_slug
from evmax.clients.base import BaseAPIClient
from evmax.disk_cache import cache_get, cache_set, cache_get_offline
from evmax.models.market import MarketSource, MarketType, PredictionMarket
from evmax.settings import get_settings

logger = structlog.get_logger(__name__)

# Module-level token bucket shared across all client instances. Documented
# limit is 20 req/s per IP (public) / per key (authed); stay under it.
_POLYMARKET_US_RATE_LIMITER = AsyncLimiter(15, 1.0)
# The order-book endpoints (/v1/markets/{slug}/book and /bbo) share a far
# stricter limit than the rest of the gateway: measured 2026-11-15, the 6th
# request inside ~10 s returns 429 with ``retry-after: 10``. The league-events
# feed and /v1/market/slug are NOT throttled by it, so book capture cannot
# starve a scan. 4 per 10 s stays under the limit.
_POLYMARKET_US_BOOK_LIMITER = AsyncLimiter(4, 10.0)

# Map evmax sector names → Polymarket US league slugs. Only sectors with a
# live Polymarket US product are listed; everything else (worldcup, lol,
# cs2, ncaaw, props) stays Kalshi-only. Every key here MUST also exist in
# data/categories.yaml (tested in tests/test_polymarket_us_client.py).
POLYMARKET_US_LEAGUE_MAP: dict[str, list[str]] = {
    "nba": ["nba"],
    "wnba": ["wnba"],
    "nfl": ["nfl"],
    "ncaab": ["cbb"],
    "baseball": ["mlb"],
    "nhl": ["nhl"],
    "soccer": ["epl", "ucl", "mls", "lmx", "bra", "eflch"],
    "tennis": ["atp", "wta"],
}

# Sports whose event titles list the HOME side first ("Qairat vs Sutjeska";
# tennis lists the "home" player first per its side orderings). US team
# sports list the away side first — this is the fallback when no market
# side carries a usable team.ordering. Slugs verified against the /v2/sports
# catalog's per-league `ordering` field (all soccer + esports = "home").
_HOME_FIRST_LEAGUES = {
    "epl", "ucl", "mls", "atp", "wta",
    "fwc", "uefa", "lal", "bun", "sea",  # World Cup + extra soccer leagues
    "lmx", "bra", "eflch",               # Liga MX / Brasileirão / Championship
    "lol", "cs2",                         # esports
}

# League-scoped team-name maps — the Polymarket US twin of kalshi.py's
# _SERIES_TEAM_CODE_MAPS. Soccer's alias namespace is shared across leagues,
# so a name that could mean two clubs resolves here ONLY inside the named
# PolyUS league. Keys are the lowercased PolyUS team name; values must be
# soccer.yaml canonicals (what Pinnacle's full names normalize to).
_LEAGUE_TEAM_NAME_MAPS: dict[str, dict[str, str]] = {
    # PolyUS lists AEK Athens as a bare "AEK" in the 2026-27 league phase.
    # AEK Larnaca also exists, so a flat soccer.yaml "aek" alias could name
    # the wrong club in another league (Kalshi scopes its AEK code the same
    # way, to KXUCLGAME).
    "ucl": {"aek": "aek athens"},
}


def _league_team_name(league: Optional[str], name: str) -> Optional[str]:
    """Canonical for ``name`` from the league-scoped map, else None."""
    return _LEAGUE_TEAM_NAME_MAPS.get(league or "", {}).get(name.strip().lower())


# sportsMarketType values we accept. Anything with a period qualifier
# (first_five, first_half, sets, quarters…) would otherwise fuzzy-match the
# same game's FULL-GAME Pinnacle line and produce phantom edges.
_FULL_GAME_MARKERS = ("full_game", "full_time", "match_winner")


def _is_full_game(sports_market_type: Optional[str]) -> bool:
    smt = (sports_market_type or "").lower()
    if not smt:
        # No qualifier at all — trust marketType alone.
        return True
    return any(marker in smt for marker in _FULL_GAME_MARKERS)


def _is_team_total(m: dict[str, Any]) -> bool:
    """True for a totals market on ONE team's score (a team total).

    Polymarket US lists NFL/CFB team totals as marketType "totals" with
    sportsMarketType "football_team_points_full_game_total" (slug "-tt-gb-"),
    which passes _is_full_game. The GAME total is the confusingly named
    "football_team_full_game_total" (slug "-total-"), so "team" in the type
    name does not discriminate. Team totals carry metadata.teamId and a
    "team_points" type; either marks the market. Parsed as a game total, the
    Packers "Over 35.5" team total (14¢) was priced off the combined-score
    distribution (73%) and logged as a +399% EV play.
    """
    smt = (m.get("sportsMarketType") or "").lower()
    if "team_points" in smt:
        return True
    return bool((m.get("metadata") or {}).get("teamId"))


def _canon_team(
    sector: str, side: dict[str, Any], league: Optional[str] = None
) -> Optional[str]:
    """Canonicalize a marketSide's team through the sector alias map.

    Produces the SAME canonical names Kalshi rows carry (Kalshi ticker codes
    go through NameNormalizer too), so outcome labels, matching keys, and
    resolution are venue-agnostic — 'Sparks ML' on both venues, never
    'Los angeles ML' on one. The team's nickname (`alias`) is appended when
    it adds information: 'Los Angeles' alone is ambiguous in the NBA, but
    'Los Angeles Lakers' resolves. A ``league``-scoped name map
    (_LEAGUE_TEAM_NAME_MAPS) wins over both.
    """
    team = side.get("team") or {}
    name = (team.get("name") or side.get("description") or "").strip()
    if not name:
        return None
    scoped = _league_team_name(league, name)
    if scoped:
        return scoped
    from evmax.matching.normalizer import NameNormalizer
    normalizer = NameNormalizer(sector)
    plain = normalizer.normalize(name)
    alias = (team.get("alias") or "").strip()
    if alias and alias.lower() not in name.lower():
        # Try the name+nickname combination too ("Los Angeles" alone is
        # ambiguous in the NBA; "Los Angeles Lakers" resolves). Keep the
        # SHORTER result: canonical names are short nicknames, so a long
        # output means the combination missed the alias map — some teams'
        # `alias` field is marketing text, not a nickname (e.g. Qairat's
        # "Халық командасы"), and appending it just produces garbage. Length
        # is only a proxy, so a plain name that already reached a known
        # canonical is never displaced by a combination that did not:
        # "D.C. United SC" → "dc united", but with its alias "DCU" appended
        # the name loses "united" to the noise strip and comes out
        # "d.c. dcu", which is shorter.
        combined = normalizer.normalize(f"{name} {alias}")
        if combined and (not plain or len(combined) < len(plain)):
            if not (
                normalizer.is_known_team(plain)
                and not normalizer.is_known_team(combined)
            ):
                return combined
    return plain or None


def _parse_quote(side: dict[str, Any]) -> Optional[float]:
    """Extract the 0–1 ask price from a marketSide's quote."""
    try:
        value = ((side.get("quote") or {}).get("value"))
        if value is None:
            return None
        price = float(value)
    except (TypeError, ValueError):
        return None
    if price <= 0.0 or price >= 1.0:
        return None
    return price


def polymarket_book_depth_metrics(book: dict[str, Any], long: bool = True) -> Optional[dict]:
    """Summarize a ``/v1/markets/{slug}/book`` payload for ONE side of a market.

    The book is quoted for the market's LONG instrument: ``bids`` buy long,
    ``offers`` sell long, each level ``{"px": {"value": "0.2975"}, "qty": "7038"}``.
    ``long=True`` reads the long side as YES. ``long=False`` reads the short
    side: its ask is 1 − best long bid and its bid is 1 − best long offer.

    Output keys and dollar convention match Kalshi's ``book_depth_metrics`` so
    one ``archived_orderbook_depth`` table serves both venues: a depth figure
    is the dollars RESTING at that level, counted at the resting side's own
    price. Selling long at px is buying short at 1 − px, so:
      - yes_ask / yes_ask_depth_usd — price a YES taker pays; $ resting there
      - yes_bid / yes_bid_depth_usd — best resting YES bid; $ at it
      - yes_book_usd / no_book_usd  — total $ on the YES-bid / NO-bid ladders

    Returns None when the market is not open (suspended, halted, expired): a
    stale ladder is not a fillable quote. Malformed levels are skipped. An
    empty side gives None for its price and depth and 0.0 for its ladder.
    """
    state = book.get("state")
    if state not in (None, "MARKET_STATE_OPEN"):
        return None

    def _levels(key: str) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for entry in book.get(key) or []:
            try:
                px = float((entry.get("px") or {}).get("value"))
                qty = float(entry.get("qty"))
            except (TypeError, ValueError, AttributeError):
                continue
            if 0.0 < px < 1.0 and qty > 0.0:
                out.append((px, qty))
        return out

    bids, offers = _levels("bids"), _levels("offers")
    best_bid = max(bids) if bids else None      # highest price buying long
    best_offer = min(offers) if offers else None  # lowest price selling long
    long_bid_usd = sum(px * q for px, q in bids)
    short_bid_usd = sum((1.0 - px) * q for px, q in offers)

    if long:
        ask, bid = best_offer, best_bid
        return {
            "yes_ask": ask[0] if ask else None,
            "yes_ask_depth_usd": (1.0 - ask[0]) * ask[1] if ask else None,
            "yes_bid": bid[0] if bid else None,
            "yes_bid_depth_usd": bid[0] * bid[1] if bid else None,
            "yes_book_usd": long_bid_usd,
            "no_book_usd": short_bid_usd,
        }
    return {
        "yes_ask": round(1.0 - best_bid[0], 6) if best_bid else None,
        "yes_ask_depth_usd": best_bid[0] * best_bid[1] if best_bid else None,
        "yes_bid": round(1.0 - best_offer[0], 6) if best_offer else None,
        "yes_bid_depth_usd": (1.0 - best_offer[0]) * best_offer[1] if best_offer else None,
        "yes_book_usd": short_bid_usd,
        "no_book_usd": long_bid_usd,
    }


# Full-event re-fetch (see module docstring). A daily sector looks this many
# days ahead; a weekly sector (nfl, ncaaf) uses its scan_horizon_days instead.
_DETAIL_HORIZON_DAYS_DEFAULT = 2
# Full events are ~3 MB each; cap how many are in flight at once.
_DETAIL_FETCH_CONCURRENCY = 4
_LADDER_MARKET_TYPES = ("spreads", "totals")
# Sectors whose PolyUS spread/total lanes came through the league feed before
# it dropped them (archive: nfl/nba/ncaab/baseball/nhl/wnba ladders up to
# 2026-10-19). Every one of those lanes resolves to shadow or disabled on
# PolyUS today. Soccer and tennis are deliberately NOT listed: PolyUS soccer
# spreads were never in the feed and have never been logged on any venue,
# while soccer `spread` resolves to LIVE on PolyUS — adding soccer here would
# open an unvalidated live lane (the first parse also needs checking: the
# "Brighton wins by over 1.5" market reads as YES = Hull +1.5). Tennis lists
# no spreads/totals on PolyUS.
_DETAIL_FETCH_SECTORS = frozenset({"nfl", "nba", "ncaab", "wnba", "baseball", "nhl"})


def _now_utc() -> datetime:
    """Current UTC time. A function so tests can freeze it."""
    return datetime.now(timezone.utc)


def _detail_horizon_days(sector: str) -> int:
    from evmax.categories import scan_horizon_days

    return max(_DETAIL_HORIZON_DAYS_DEFAULT, scan_horizon_days(sector) or 0)


def _needs_detail_fetch(
    event: dict[str, Any], now: datetime, horizon_end: datetime
) -> bool:
    """True when the league feed dropped spreads/totals this event has.

    Requires all of:
      - ``marketCounts.numSpreadsAndTotalsMarkets`` > 0 (the event has them),
      - no spreads/totals market embedded in the feed copy (an event that
        already carries them is parsed as-is, with no extra request),
      - a start time strictly after ``now`` and at or before ``horizon_end``
        (in-play games are dropped by the scanner's pre-start gate anyway, and
        games beyond the scan window are not persisted).
    """
    counts = event.get("marketCounts") or {}
    try:
        n_ladder = int(counts.get("numSpreadsAndTotalsMarkets") or 0)
    except (TypeError, ValueError):
        return False
    if n_ladder <= 0:
        return False
    for m in event.get("markets") or []:
        if (m.get("marketType") or "").lower() in _LADDER_MARKET_TYPES:
            return False
    start = _parse_start(event.get("startTime") or event.get("startDate"))
    if start is None:
        return False
    return now < start <= horizon_end


def _parse_start(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


class PolymarketUSClient(BaseAPIClient):
    """Read-only market-data client for the Polymarket US gateway API.

    Mirrors KalshiClient.get_markets(sector) so the coordinator can fan out
    to both venues with the same call shape. Every PredictionMarket it
    returns has source=MarketSource.polymarket_us and id
    "polymarket_us:{market_slug}[:{side}]".
    """

    def __init__(self) -> None:
        settings = get_settings()
        super().__init__(
            base_url=settings.polymarket_us_base_url,
            concurrency=10,
            timeout=20.0,
            max_retries=4,
            retry_max_wait=30.0,
        )
        self._key_id = settings.polymarket_api_key
        self._secret_key = settings.polymarket_us_secret_key

    # ------------------------------------------------------------------
    # Auth (trading / WebSocket only — market data is public)
    # ------------------------------------------------------------------

    def _sign_request(self, method: str, path: str) -> dict[str, str]:
        """Ed25519 signature headers per docs.polymarket.us/authentication.

        Returns {} when no key material is configured — all market-data
        endpoints work unauthenticated, so this is never fatal for scans.
        """
        if not self._key_id or not self._secret_key:
            return {}
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                Ed25519PrivateKey,
            )

            raw = base64.b64decode(self._secret_key)
            # Docs hand out the 32-byte seed (sometimes seed+pubkey, 64B).
            private_key = Ed25519PrivateKey.from_private_bytes(raw[:32])
            timestamp_ms = str(int(time.time() * 1000))
            message = f"{timestamp_ms}{method}{path}"
            signature = private_key.sign(message.encode("utf-8"))
            return {
                "X-PM-Access-Key": self._key_id,
                "X-PM-Timestamp": timestamp_ms,
                "X-PM-Signature": base64.b64encode(signature).decode(),
            }
        except Exception as e:
            logger.warning("polymarket_us_sign_failed", error=str(e))
            return {}

    # ------------------------------------------------------------------
    # Market fetch
    # ------------------------------------------------------------------

    async def get_markets(
        self,
        sector: str,
        status: str = "open",
        limit: int = 200,
        leagues: Optional[list[str]] = None,
        fresh: bool = False,
    ) -> list[PredictionMarket]:
        """Fetch active full-game markets for a sector across its leagues.

        Signature mirrors KalshiClient.get_markets. `status` is accepted for
        interface parity; the league-events endpoint only returns active
        (non-closed) events, so it is not forwarded.

        ``leagues`` overrides the sector's POLYMARKET_US_LEAGUE_MAP entry —
        used by callers with broader coverage needs than the betting pipeline
        (e.g. the arb scanner's ARB_LEAGUE_MAP, which adds worldcup/lol/cs2
        without flipping them on for scans). Overridden fetches get their own
        cache namespace so they can't poison the betting pipeline's cache.

        ``fresh`` bypasses the cache READ so a live-quote refresh (the pick /
        verify entry-timing gate) always sees the current ask, regardless of
        cache_ttl_secs — the fetched result is still written back to the cache.
        Ignored in offline_mode, which has no live source to be fresh against.
        """
        cfg = get_settings()
        cache_key = f"polymarket_us_{sector}_{status}"
        if leagues is not None:
            cache_key += "_" + "-".join(sorted(leagues))

        if cfg.offline_mode:
            raw = cache_get_offline(cache_key)
            return [PredictionMarket.model_validate(r) for r in raw]

        if cfg.cache_ttl_secs > 0 and not fresh:
            raw = cache_get(cache_key, cfg.cache_ttl_secs)
            if raw is not None:
                return [PredictionMarket.model_validate(r) for r in raw]

        if leagues is None:
            leagues = POLYMARKET_US_LEAGUE_MAP.get(sector.lower(), [])

        now = _now_utc()
        horizon_end = now + timedelta(days=_detail_horizon_days(sector))
        detail_sem = asyncio.Semaphore(_DETAIL_FETCH_CONCURRENCY)

        detail_enabled = sector.lower() in _DETAIL_FETCH_SECTORS

        async def _full_event(event: dict[str, Any]) -> dict[str, Any]:
            """The event with its full market list, else the feed copy."""
            if not detail_enabled or not _needs_detail_fetch(event, now, horizon_end):
                return event
            slug = event.get("slug")
            if not slug:
                return event
            full = await self.get_event(slug, semaphore=detail_sem)
            if not full or not full.get("markets"):
                return event
            return full

        async def _fetch_league(league: str) -> list[PredictionMarket]:
            try:
                await _POLYMARKET_US_RATE_LIMITER.acquire()
                data = await self._get(
                    f"/v2/leagues/{league}/events",
                    params={"limit": limit},
                )
                events = data.get("events", []) or []
                events = await asyncio.gather(*(_full_event(e) for e in events))
                n_detail = sum(
                    1 for e in events
                    if any(
                        (m.get("marketType") or "").lower() in _LADDER_MARKET_TYPES
                        for m in e.get("markets") or []
                    )
                )
                logger.debug(
                    "polymarket_us_league_events",
                    league=league, events=len(events), with_ladders=n_detail,
                )
                parsed: list[PredictionMarket] = []
                for event in events:
                    parsed.extend(self._parse_event(event, sector, league))
                return parsed
            except Exception as e:
                err = str(e) or repr(e) or type(e).__name__
                logger.warning(
                    "polymarket_us_fetch_failed", league=league, error=err
                )
                return []

        results = await asyncio.gather(*(_fetch_league(lg) for lg in leagues))
        all_markets: list[PredictionMarket] = [m for batch in results for m in batch]

        if cfg.cache_ttl_secs > 0 and all_markets:
            cache_set(cache_key, [m.model_dump(mode="json") for m in all_markets])

        return all_markets

    async def get_event(
        self,
        event_slug: str,
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> Optional[dict[str, Any]]:
        """``GET /v1/events/slug/{slug}`` → the event with ALL its markets.

        Public, same event/market shape as the league feed. Returns None on
        any error (logged), so a failed re-fetch degrades the event to its
        feed copy (moneyline only) instead of dropping the league.
        """
        async def _do() -> Optional[dict[str, Any]]:
            await _POLYMARKET_US_RATE_LIMITER.acquire()
            return await self._get(f"/v1/events/slug/{event_slug}")

        try:
            if semaphore is not None:
                async with semaphore:
                    data = await _do()
            else:
                data = await _do()
        except Exception as e:
            logger.warning(
                "polymarket_us_event_fetch_failed",
                slug=event_slug, error=str(e) or type(e).__name__,
            )
            return None
        if not isinstance(data, dict):
            return None
        event = data.get("event", data)
        return event if isinstance(event, dict) else None

    # ------------------------------------------------------------------
    # Settlement (outcome resolution)
    # ------------------------------------------------------------------

    async def get_market_settlement(self, market_slug: str) -> Optional[float]:
        """Settlement price for a market slug, or None if not yet settled.

        ``GET /v1/markets/{slug}/settlement`` 404s until the market settles.
        The price is quoted for the market's LONG side: 1 → long side won,
        0 → short side won. A fractional value is a non-binary settlement
        (tie 50-50, cancellation at last-traded prices, pre-match walkover
        per the market rules) — the caller's cue to void rather than score.
        """
        try:
            await _POLYMARKET_US_RATE_LIMITER.acquire()
            data = await self._get(f"/v1/markets/{market_slug}/settlement")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            raise
        settlement = data.get("settlement")
        return float(settlement) if settlement is not None else None

    async def get_balance(self, currency: str = "USD") -> Optional[float]:
        """TOTAL account wealth in DOLLARS for ``currency`` (Kelly base), or None.

        ``GET /v1/account/balances`` on the PORTFOLIO host (api.polymarket.us,
        NOT the gateway host used for market data), Ed25519-signed. Returns
        total equity = ``currentBalance + assetAvailable``:

          * ``currentBalance`` — fiat cash, excluding security values.
          * ``assetAvailable`` — "available collateral value of all securities",
            the mark-to-market value of open positions. NOT ``assetNotional``,
            which is face value (contracts × $1) and overstates a sub-$1
            position, nor ``buyingPower``, which nets out open orders and is
            deployable-cash, not total wealth.

        Total wealth (cash + position value) is the Kelly base the user chose:
        placing a fairly-priced bet moves cash into an equal-value position, so
        the bankroll stays ~constant rather than shrinking per bet. Returns None
        when no key material is configured or the call fails — the caller falls
        back to a manual bankroll rather than sizing real money against a guess.
        """
        data = await self._get_balances_payload()
        if data is None:
            return None
        balances = data.get("balances") or []
        target = currency.upper()
        for b in balances:
            if (b.get("currency") or "").upper() == target:
                cash = b.get("currentBalance")
                if cash is None:
                    return None
                positions = b.get("assetAvailable") or 0
                try:
                    return round(float(cash) + float(positions), 2)
                except (TypeError, ValueError):
                    return None
        return None

    async def _get_balances_payload(self) -> Optional[dict]:
        """Signed ``GET /v1/account/balances`` → raw payload dict, or None.

        Shared by :meth:`get_balance` (total wealth) and
        :meth:`get_cash_balance` (deployable cash) so the Ed25519 signing and
        the fail-soft error handling live in one place. Returns None on
        no-credentials / network error (never fail-open).
        """
        path = "/v1/account/balances"
        headers = self._sign_request("GET", path)
        if not headers:
            return None
        if self._client is None:
            raise RuntimeError("Client not initialised — use async context manager")
        url = get_settings().polymarket_us_api_base_url.rstrip("/") + path
        try:
            await _POLYMARKET_US_RATE_LIMITER.acquire()
            resp = await self._client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("polymarket_us_balance_fetch_failed", error=str(e))
            return None

    async def get_cash_balance(self, currency: str = "USD") -> Optional[float]:
        """DEPLOYABLE CASH in DOLLARS for ``currency`` (fundability cap), or None.

        ``GET /v1/account/balances`` → ``buyingPower`` (the deployable-cash
        figure that nets out resting open orders), falling back to
        ``currentBalance`` (fiat cash) when ``buyingPower`` is absent. A new bet
        is funded from cash, not from the value locked in open positions, so the
        per-venue cash cap sizes against this. This is distinct from
        :meth:`get_balance` (total wealth = currentBalance + assetAvailable),
        which is the Kelly base. Fail-soft: None on no-credentials / error.
        """
        data = await self._get_balances_payload()
        if data is None:
            return None
        balances = data.get("balances") or []
        target = currency.upper()
        for b in balances:
            if (b.get("currency") or "").upper() == target:
                cash = b.get("buyingPower")
                if cash is None:
                    cash = b.get("currentBalance")
                if cash is None:
                    return None
                try:
                    return round(float(cash), 2)
                except (TypeError, ValueError):
                    return None
        return None

    async def get_market_book(self, market_slug: str) -> Optional[dict[str, Any]]:
        """Raw order book (``marketData``) for one market slug, or None.

        ``GET /v1/markets/{slug}/book`` is public (no signature). The book is
        quoted for the LONG instrument; see ``polymarket_book_depth_metrics``.
        Any failure returns None: a missing book must not abort a sweep.
        """
        try:
            await _POLYMARKET_US_BOOK_LIMITER.acquire()
            data = await self._get(f"/v1/markets/{market_slug}/book")
        except Exception as e:  # noqa: BLE001
            logger.debug("polymarket_us_book_failed", slug=market_slug,
                         error=str(e) or type(e).__name__)
            return None
        book = data.get("marketData") if isinstance(data, dict) else None
        return book if isinstance(book, dict) else None

    async def get_market_books_batch(
        self, market_slugs: list[str]
    ) -> dict[str, Optional[dict[str, Any]]]:
        """Order books for several slugs, keyed by slug (None = no book).

        Requests go through ``_POLYMARKET_US_BOOK_LIMITER`` (4 per 10 s), so
        40 slugs take about 100 s. Callers must budget the slug count.
        """
        slugs = list(dict.fromkeys(s for s in market_slugs if s))
        books = await asyncio.gather(*(self.get_market_book(s) for s in slugs))
        return dict(zip(slugs, books))

    async def get_market_sides(self, market_slug: str) -> list[dict[str, Any]]:
        """Raw ``marketSides`` for a market slug (works after close/settle).

        Used at resolve time to map a per-side market id
        (``polymarket_us:{slug}:{side_key}``) back to the long/short
        instrument the settlement price is quoted for.
        """
        await _POLYMARKET_US_RATE_LIMITER.acquire()
        data = await self._get(f"/v1/market/slug/{market_slug}")
        return (data.get("market") or {}).get("marketSides", []) or []

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def _parse_event(
        self, event: dict[str, Any], sector: str, league: str
    ) -> list[PredictionMarket]:
        """Parse one league event (game) into PredictionMarket objects.

        Emission rules (mirrors Kalshi's one-YES-market-per-outcome model):
          - moneyline          → one market per tradable side (YES = that team)
          - drawable_outcome   → one market per outcome market (YES = team/draw)
          - spreads            → one market, YES = long side at market.line;
                                 the short side is reachable via the existing
                                 NO-side spread derivation in EVGapAgent
          - totals             → one market, YES = Over (Kalshi convention);
                                 Under via the NO-side total derivation
        """
        markets_out: list[PredictionMarket] = []
        league_key = league_for_polymarket_slug(league)
        event_date = _parse_start(event.get("startTime") or event.get("startDate"))
        event_title = event.get("title") or event.get("description") or ""
        raw_markets = event.get("markets", []) or []
        team_home, team_away = self._extract_event_teams(
            raw_markets, event_title, league, sector
        )

        for m in raw_markets:
            try:
                if not m.get("active", True) or m.get("closed", False):
                    continue
                if not _is_full_game(m.get("sportsMarketType")):
                    continue
                market_type_raw = (m.get("marketType") or "").lower()
                if market_type_raw == "moneyline":
                    markets_out.extend(
                        self._parse_moneyline(
                            m, sector, event_date, event_title, team_home, team_away,
                            league=league,
                        )
                    )
                elif market_type_raw == "drawable_outcome":
                    parsed = self._parse_drawable_outcome(
                        m, sector, event_date, event_title, team_home, team_away,
                        league=league,
                    )
                    if parsed:
                        markets_out.append(parsed)
                elif market_type_raw == "spreads":
                    parsed = self._parse_spread(
                        m, sector, event_date, event_title, team_home, team_away,
                        league=league,
                    )
                    if parsed:
                        markets_out.append(parsed)
                elif market_type_raw == "totals":
                    parsed = self._parse_total(
                        m, sector, event_date, event_title, team_home, team_away
                    )
                    if parsed:
                        markets_out.append(parsed)
                # anything else (futures, specials) is skipped silently
            except Exception as e:
                logger.warning(
                    "polymarket_us_parse_failed",
                    slug=m.get("slug"),
                    error=str(e),
                )
        if league_key:
            for mk in markets_out:
                mk.league = league_key
        return markets_out

    def _extract_event_teams(
        self,
        raw_markets: list[dict[str, Any]],
        event_title: str,
        league: str,
        sector: str,
    ) -> tuple[Optional[str], Optional[str]]:
        """Resolve (team_home, team_away) for an event, canonicalized.

        Primary source: team.ordering — but ONLY from a market whose two
        sides are two DISTINCT teams carrying one "home" and one "away"
        (i.e. a real moneyline/spread pairing). Markets where both sides
        share one team (soccer drawable_outcome / per-team outcome markets)
        carry bogus orderings on either side and are never trusted.
        Fallback: split the event title on " vs. " using the league's
        listing convention (soccer and tennis list home first, US team
        sports away first).

        Names are canonicalized through the sector alias map so they carry
        the same values a Kalshi row would (see _canon_team).
        """
        home: Optional[str] = None
        away: Optional[str] = None
        for m in raw_markets:
            sides = m.get("marketSides", []) or []
            by_ordering: dict[str, str] = {}
            for side in sides:
                team = side.get("team") or {}
                name = team.get("name")
                ordering = (team.get("ordering") or "").lower()
                if name and ordering in ("home", "away"):
                    canon = _canon_team(sector, side, league)
                    if canon:
                        by_ordering.setdefault(ordering, canon)
            h, a = by_ordering.get("home"), by_ordering.get("away")
            if h and a and h != a:
                return h, a

        # Title fallback: "A vs. B" / "A vs B"
        from evmax.matching.normalizer import NameNormalizer
        normalizer = NameNormalizer(sector)
        title = event_title.replace(" vs. ", " vs ")
        if " vs " in title:
            a, _, b = title.partition(" vs ")
            a = _league_team_name(league, a) or normalizer.normalize(a.strip()) or None
            b = _league_team_name(league, b) or normalizer.normalize(b.strip()) or None
            if a and b:
                if league in _HOME_FIRST_LEAGUES:
                    return home or a, away or b
                return home or b, away or a
        return home, away

    def _base_kwargs(
        self,
        m: dict[str, Any],
        sector: str,
        event_date: Optional[datetime],
        event_title: str,
        team_home: Optional[str],
        team_away: Optional[str],
    ) -> dict[str, Any]:
        return {
            "source": MarketSource.polymarket_us,
            "sector": sector,
            "title": m.get("title") or m.get("question") or event_title,
            "ticker": m.get("slug", ""),
            "volume_usd": float(m.get("volume") or 0),
            "open_interest_usd": 0.0,
            "team_home": team_home,
            "team_away": team_away,
            "event_date": event_date,
        }

    def _parse_moneyline(
        self,
        m: dict[str, Any],
        sector: str,
        event_date: Optional[datetime],
        event_title: str,
        team_home: Optional[str],
        team_away: Optional[str],
        league: Optional[str] = None,
    ) -> list[PredictionMarket]:
        """2-way moneyline → one PredictionMarket per tradable side.

        Mirrors Kalshi's separate per-team YES markets: buying side X at its
        quote is YES on X; the opposite side's quote is the NO ask.
        """
        sides = m.get("marketSides", []) or []
        if len(sides) != 2:
            return []
        out: list[PredictionMarket] = []
        slug = m.get("slug", "")
        for i, side in enumerate(sides):
            if not side.get("tradable", True):
                continue
            yes_price = _parse_quote(side)
            other = sides[1 - i]
            no_price = _parse_quote(other)
            if yes_price is None or no_price is None:
                continue  # need both sides quoted to trust the book
            team = side.get("team") or {}
            yes_team = _canon_team(sector, side, league)
            if not yes_team:
                continue
            side_key = team.get("abbreviation") or ("a" if side.get("long") else "b")
            out.append(
                PredictionMarket(
                    id=f"polymarket_us:{slug}:{side_key}",
                    market_type=MarketType.moneyline,
                    yes_price=yes_price,
                    no_price=no_price,
                    yes_team=yes_team,
                    line=None,
                    venue_long=bool(side.get("long")),
                    **self._base_kwargs(
                        m, sector, event_date, event_title, team_home, team_away
                    ),
                )
            )
        return out

    def _parse_drawable_outcome(
        self,
        m: dict[str, Any],
        sector: str,
        event_date: Optional[datetime],
        event_title: str,
        team_home: Optional[str],
        team_away: Optional[str],
        league: Optional[str] = None,
    ) -> Optional[PredictionMarket]:
        """Soccer 3-way: one market per outcome with Yes/No sides.

        The draw market has team=None on its sides → yes_team="draw", which
        the EV pipeline already routes to true_prob_draw (Kalshi TIE path).
        """
        sides = m.get("marketSides", []) or []
        yes_side = next((s for s in sides if s.get("long")), None)
        no_side = next((s for s in sides if not s.get("long")), None)
        if yes_side is None or no_side is None:
            return None
        yes_price = _parse_quote(yes_side)
        no_price = _parse_quote(no_side)
        if yes_price is None or no_price is None:
            return None
        # Draw markets have team=None on their sides (descriptions are just
        # Yes/No) — only canonicalize when a real team is attached.
        has_team = bool((yes_side.get("team") or {}).get("name"))
        yes_team = (_canon_team(sector, yes_side, league) if has_team else None) or "draw"
        return PredictionMarket(
            id=f"polymarket_us:{m.get('slug', '')}",
            market_type=MarketType.moneyline,
            yes_price=yes_price,
            no_price=no_price,
            yes_team=yes_team,
            line=None,
            venue_long=True,  # yes_side is the long side by construction
            **self._base_kwargs(
                m, sector, event_date, event_title, team_home, team_away
            ),
        )

    def _parse_spread(
        self,
        m: dict[str, Any],
        sector: str,
        event_date: Optional[datetime],
        event_title: str,
        team_home: Optional[str],
        team_away: Optional[str],
        league: Optional[str] = None,
    ) -> Optional[PredictionMarket]:
        """Spread market → YES = the long side at market.line.

        market.line is the LONG side's handicap (verified live: line=+3.5 →
        long side desc "+3.50"; line=-1.5 → long desc "-1.50"), which matches
        the evmax convention that PredictionMarket.line is the yes_team's
        handicap. The short side stays reachable as the NO-side derivation.
        """
        sides = m.get("marketSides", []) or []
        long_side = next((s for s in sides if s.get("long")), None)
        short_side = next((s for s in sides if not s.get("long")), None)
        if long_side is None or short_side is None:
            return None
        # Both sides must be TRADABLE, mirroring _parse_moneyline — a not-yet-open
        # / placeholder alternate-spread rung carries a stale seed quote on a
        # non-tradable side and would otherwise surface as a phantom edge.
        if not long_side.get("tradable", True) or not short_side.get("tradable", True):
            return None
        yes_price = _parse_quote(long_side)
        no_price = _parse_quote(short_side)
        line = m.get("line")
        if yes_price is None or no_price is None or line is None:
            return None
        yes_team = _canon_team(sector, long_side, league)
        if not yes_team:
            return None
        return PredictionMarket(
            id=f"polymarket_us:{m.get('slug', '')}",
            market_type=MarketType.spread,
            yes_price=yes_price,
            no_price=no_price,
            yes_team=yes_team,
            line=float(line),
            venue_long=True,  # YES = long_side
            **self._base_kwargs(
                m, sector, event_date, event_title, team_home, team_away
            ),
        )

    def _parse_total(
        self,
        m: dict[str, Any],
        sector: str,
        event_date: Optional[datetime],
        event_title: str,
        team_home: Optional[str],
        team_away: Optional[str],
    ) -> Optional[PredictionMarket]:
        """Totals market → YES = Over (Kalshi convention), Under via NO side."""
        # A team total has no game-total Pinnacle analogue; matching it to the
        # game total prices one team's points off the combined score.
        if _is_team_total(m):
            return None
        sides = m.get("marketSides", []) or []
        over_side = next(
            (s for s in sides if (s.get("description") or "").lower() == "over"),
            None,
        )
        under_side = next(
            (s for s in sides if (s.get("description") or "").lower() == "under"),
            None,
        )
        if over_side is None or under_side is None:
            return None
        # Both sides must be TRADABLE, mirroring _parse_moneyline. A not-yet-open
        # / placeholder totals market carries a stale seed quote on a
        # non-tradable side and would surface as a phantom edge. (The "Over
        # 35.5 @ ~9¢" NFL phantom first blamed on this was a team total —
        # tradable on both sides — and is dropped by _is_team_total above.)
        if not over_side.get("tradable", True) or not under_side.get("tradable", True):
            return None
        yes_price = _parse_quote(over_side)
        no_price = _parse_quote(under_side)
        line = m.get("line")
        if yes_price is None or no_price is None or line is None:
            return None
        return PredictionMarket(
            id=f"polymarket_us:{m.get('slug', '')}",
            market_type=MarketType.total,
            yes_price=yes_price,
            no_price=no_price,
            yes_team="over",
            line=float(line),
            # Sides are picked by description, so read which one is long.
            venue_long=bool(over_side.get("long")),
            **self._base_kwargs(
                m, sector, event_date, event_title, team_home, team_away
            ),
        )
