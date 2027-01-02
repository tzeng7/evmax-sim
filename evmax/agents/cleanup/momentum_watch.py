"""Paper-only recorder: does Novig lag a Pinnacle move? (``evmax cleanup watch-momentum``)

Rules and decision: docs/pinnacle-momentum-prereg.md. Each league's Pinnacle
prices are polled once per cache expiry (the guest feed is served from a
~15-minute CDN cache; the cache is respected, never bypassed). When the fair
price of a contract side rises, its Novig book is fetched at once and compared
with the price the ``watch-novig`` poller stored BEFORE the move.

Writes only its own ``data/momentum.db``. Never writes predictions.db,
archive.db or the scan's Novig store, and never places an order.
"""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import structlog

from evmax.clients.novig import NovigClient, NovigStub, _read_store, _store_path, best_bid, build_stubs
from evmax.fees import novig_fee_prob
from evmax.models.market import MarketType
from evmax.models.odds import SharpOdds

logger = structlog.get_logger(__name__)

DEFAULT_SECTORS = ("nba", "ncaab", "nhl", "nfl", "ncaaf")
DEFAULT_DB = Path(__file__).resolve().parents[3] / "data" / "momentum.db"

# Pre-registered (docs/pinnacle-momentum-prereg.md). Do not tune on the results.
MIN_MOVE_PP = 1.0
MAX_VENUE_MOVE_PP = 0.5
MIN_EDGE_PP = 0.5
MIN_DEPTH_USD = 50.0
MAX_COPY_GAP_MIN = 35.0
MAX_BASELINE_AGE_MIN = 45.0
MIN_LEAD_MIN = 15.0
MAX_CLOSE_AGE_MIN = 45.0
FIRST_LOOK_GAMES, FINAL_LOOK_GAMES, Z_BOUND = 50, 100, 2.18

FOLLOW_UP_MIN = (2, 5, 15)
FOLLOW_UP_MAX_LATE = timedelta(minutes=1)
MAX_BOOKS_PER_POLL = 20     # shares Novig's ~2 books/s limit with watch-novig
MAX_BOOKS_PER_GAME = 3
CATALOG_REFRESH_SECS = 900
HORIZON = timedelta(days=2)
_ALL_RUNGS = 10_000
_DEFAULT_MAX_AGE = 900.0
_MIN_POLL_SECS = 20.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS polls (
    id INTEGER PRIMARY KEY, polled_at TEXT NOT NULL, sector TEXT NOT NULL,
    as_of TEXT, contracts INTEGER, moves INTEGER, error TEXT
);
CREATE TABLE IF NOT EXISTS fairs (
    contract_id TEXT PRIMARY KEY, sector TEXT NOT NULL, event_id TEXT NOT NULL,
    fair_yes REAL NOT NULL, as_of TEXT NOT NULL, start_at TEXT NOT NULL,
    ask_yes REAL, ask_no REAL, ask_at TEXT  -- Novig, stored no later than as_of
);
-- Every later Pinnacle copy of a contract that moved: the close is read from here.
CREATE TABLE IF NOT EXISTS fair_history (
    contract_id TEXT NOT NULL, as_of TEXT NOT NULL, fair_yes REAL NOT NULL,
    start_at TEXT NOT NULL, PRIMARY KEY (contract_id, as_of)
);
CREATE TABLE IF NOT EXISTS moves (
    id INTEGER PRIMARY KEY, sector TEXT NOT NULL, game TEXT NOT NULL,
    contract_id TEXT NOT NULL, side TEXT NOT NULL, market_type TEXT NOT NULL,
    title TEXT, outcome TEXT, line REAL, start_at TEXT NOT NULL,
    fair_before REAL NOT NULL, fair_after REAL NOT NULL,
    before_as_of TEXT NOT NULL, after_as_of TEXT NOT NULL,
    baseline_ask REAL, baseline_at TEXT,
    UNIQUE (contract_id, side, after_as_of)
);
CREATE TABLE IF NOT EXISTS looks (
    move_id INTEGER NOT NULL REFERENCES moves(id), minutes_after INTEGER NOT NULL,
    looked_at TEXT NOT NULL, ask REAL, depth_usd REAL, edge_pp REAL,
    PRIMARY KEY (move_id, minutes_after)
);
"""


@dataclass(frozen=True)
class Contract:
    """One Novig YES contract with Pinnacle's current fair for the SAME bet."""

    stub: NovigStub
    fair_yes: float

    @property
    def id(self) -> str:
        return self.stub.market.id


@dataclass(frozen=True)
class Fair:
    """One contract at one Pinnacle copy, with Novig's asks as stored by then."""

    fair_yes: float
    as_of: datetime
    ask_yes: Optional[float] = None
    ask_no: Optional[float] = None
    ask_at: Optional[str] = None


@dataclass(frozen=True)
class Move:
    contract: Contract
    side: str           # "yes" | "no": the side Pinnacle moved toward
    before: float       # fair of that side
    after: float
    before_as_of: datetime
    after_as_of: datetime
    baseline_ask: Optional[float] = None    # Novig's ask as of ``before_as_of``
    baseline_at: Optional[str] = None

    @property
    def size_pp(self) -> float:
        return (self.after - self.before) * 100.0

    @property
    def has_usable_baseline(self) -> bool:
        return self.baseline_ask is not None and self.baseline_at is not None and (
            _minutes(self.after_as_of.isoformat(), self.baseline_at) <= MAX_BASELINE_AGE_MIN)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def game_key(event_id: str) -> str:
    return event_id.split("::spread")[0].split("::total")[0]


def cache_state(headers: dict[str, str], now: datetime) -> tuple[datetime, float]:
    """``(when the served copy was stored, seconds until it expires)`` from HTTP headers."""
    h = {k.lower(): v for k, v in headers.items()}
    try:
        age = max(0.0, float(h.get("age", 0)))
    except ValueError:
        age = 0.0
    max_age = _DEFAULT_MAX_AGE
    for part in h.get("cache-control", "").split(","):
        name, _, value = part.strip().partition("=")
        if name == "max-age":
            try:
                max_age = float(value)
            except ValueError:
                pass
    return now - timedelta(seconds=age), max(0.0, max_age - age)


def fair_contracts(sector: str, stubs: list[NovigStub], sharp: list[SharpOdds]) -> list[Contract]:
    """Every Novig contract Pinnacle prices directly, with its devigged YES fair."""
    from evmax.agents.cleanup.novig_watch import select_stubs
    from evmax.matching.alignment import align_yes_side
    from evmax.matching.engine import MatchingEngine
    from evmax.models_ml.spread_distribution import spread_ladder_enabled

    by_event = {s.event_id: s for s in sharp}
    normalizer = MatchingEngine().normalizer_for(sector)
    if not spread_ladder_enabled(sector):
        # Main line only: when it moves, the old rung loses its Pinnacle price and
        # its close, exactly in the games that kept moving. Leave spreads out.
        stubs = [s for s in stubs if s.market.market_type != MarketType.spread]
    out = []
    for stub in select_stubs(sector, stubs, sharp, max_rungs=_ALL_RUNGS):
        record = by_event.get(stub.market.event_id or "")
        if record is None:
            continue
        alignment = align_yes_side(stub.market, record, normalizer)
        fair = alignment.sharp_prob(record) if alignment else None
        if fair is not None and 0.0 < fair < 1.0:
            out.append(Contract(stub, fair))
    return out


def find_moves(
    contracts: list[Contract], previous: dict[str, Fair], as_of: datetime, now: datetime,
    min_move_pp: float = MIN_MOVE_PP,
) -> list[Move]:
    """Contract sides whose fair rose >= ``min_move_pp`` since the previous copy, largest first.

    A moneyline is two mirrored contracts, so only its YES side is used; a
    spread/total is one contract, so a fall in its YES fair is a rise in NO.
    """
    moves = []
    for c in contracts:
        start, prev = c.stub.market.event_date, previous.get(c.id)
        if prev is None or start is None or start - now < timedelta(minutes=MIN_LEAD_MIN):
            continue
        gap = (as_of - prev.as_of).total_seconds() / 60.0
        if not 0 < gap <= MAX_COPY_GAP_MIN:
            continue
        delta = (c.fair_yes - prev.fair_yes) * 100.0
        if delta >= min_move_pp - 1e-9:
            moves.append(Move(c, "yes", prev.fair_yes, c.fair_yes, prev.as_of, as_of,
                              prev.ask_yes, prev.ask_at))
        elif -delta >= min_move_pp - 1e-9 and c.stub.market.market_type.value != "moneyline":
            moves.append(Move(c, "no", 1 - prev.fair_yes, 1 - c.fair_yes, prev.as_of, as_of,
                              prev.ask_no, prev.ask_at))
    return sorted(moves, key=lambda m: -m.size_pp)


def moves_to_look_at(moves: list[Move]) -> list[Move]:
    """Moves with a usable earlier ask first, at most 3 books per game, 20 in all.

    Without this, one steaming game's deep ladder would use every slot on rungs
    that can never qualify (watch-novig stores only the main few per game).
    """
    ranked = sorted(moves, key=lambda m: (not m.has_usable_baseline, -m.size_pp))
    per_game: dict[str, int] = {}
    out = []
    for m in ranked:
        game = game_key(m.contract.stub.market.event_id or "")
        if per_game.get(game, 0) < MAX_BOOKS_PER_GAME:
            per_game[game] = per_game.get(game, 0) + 1
            out.append(m)
    return out[:MAX_BOOKS_PER_POLL]


def side_quote(stub: NovigStub, side: str, book: Optional[dict[str, Any]]) -> Optional[tuple[float, float]]:
    """``(ask, dollars offered at it)`` for one side; every Novig order is a BUY of one outcome."""
    other = stub.no_outcome_id if side == "yes" else stub.yes_outcome_id
    bid = best_bid(((book or {}).get("orders") or {}).get(other) or [])
    if bid is None:
        return None
    ask = round(1.0 - bid[0], 4)
    return (ask, round(bid[1] * 0.01 * ask, 2)) if 0.0 < ask < 1.0 else None


def edge_pp(fair: float, ask: float) -> float:
    return (fair - ask - novig_fee_prob(ask)) * 100.0


def connect(path: Path = DEFAULT_DB) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


class MomentumRecorder:
    def __init__(
        self, conn: sqlite3.Connection, novig: Any, pinnacle: Any,
        sectors: tuple[str, ...] = DEFAULT_SECTORS,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        self.conn, self.novig, self.pin, self.sectors, self._now = conn, novig, pinnacle, sectors, now
        self._catalog: dict[str, tuple[datetime, list[NovigStub], list[dict]]] = {}
        self.follow_ups: list[tuple[datetime, int, int, Move]] = []

    async def _load_catalog(self, sector: str) -> tuple[list[NovigStub], list[dict]]:
        from evmax.clients.esports_pinnacle import SECTOR_SPORT_LEAGUES

        cached = self._catalog.get(sector)
        if cached and (self._now() - cached[0]).total_seconds() < CATALOG_REFRESH_SECS:
            return cached[1], cached[2]
        sport_id, league_ids = SECTOR_SPORT_LEAGUES[sector]
        events, markets = await self.novig.get_catalog(sector, HORIZON)
        listed = await self.pin._get(f"/sports/{sport_id}/matchups", params={"withSpecials": "false"})
        matchups = [
            m for m in listed
            if m.get("parentId") is None and m.get("type") == "matchup"
            and (m.get("league") or {}).get("id") in league_ids
        ]
        stubs = build_stubs(sector, events, markets)
        self._catalog[sector] = (self._now(), stubs, matchups)
        return stubs, matchups

    async def _league_odds(self, sector: str, matchups: list[dict]) -> tuple[list[SharpOdds], datetime, float]:
        from evmax.clients.esports_pinnacle import SECTOR_SPORT_LEAGUES

        by_matchup: dict[int, list[dict]] = {}
        as_of, expires_in = self._now(), _DEFAULT_MAX_AGE
        for league_id in SECTOR_SPORT_LEAGUES[sector][1]:
            data = await self.pin._get(f"/leagues/{league_id}/markets/straight")
            stored, left = cache_state(self.pin._last_response_headers, self._now())
            as_of, expires_in = min(as_of, stored), min(expires_in, left)
            for mk in data:
                by_matchup.setdefault(mk.get("matchupId"), []).append(mk)
        odds: list[SharpOdds] = []
        for m in matchups:
            # Skip games with no markets: an empty override makes the client
            # fall back to one HTTP call per game.
            if markets := by_matchup.get(m.get("id")):
                odds.extend(await self.pin._fetch_matchup_odds(m, sector, markets_override=markets) or [])
        return odds, as_of, expires_in

    async def poll(self, sector: str) -> tuple[float, int]:
        """One Pinnacle poll. Returns ``(seconds until the next one, moves found)``."""
        stubs, matchups = await self._load_catalog(sector)
        if not stubs or not matchups:
            return CATALOG_REFRESH_SECS, 0
        odds, as_of, expires_in = await self._league_odds(sector, matchups)
        now = self._now()
        contracts = [
            c for c in fair_contracts(sector, stubs, odds)
            if c.stub.market.event_date and c.stub.market.event_date > now
        ]
        previous = {
            r["contract_id"]: Fair(
                r["fair_yes"], datetime.fromisoformat(r["as_of"]), r["ask_yes"], r["ask_no"], r["ask_at"])
            for r in self.conn.execute("SELECT * FROM fairs WHERE sector = ?", (sector,))
        }
        moves = find_moves(contracts, previous, as_of, now)
        # Asks stored after this copy may already reflect the next move: keep the older ones.
        asks = {
            m.id: (m.yes_price, m.no_price, m.fetched_at.isoformat())
            for m in _read_store(_store_path(sector)) if m.fetched_at <= as_of
        }
        with self.conn:
            # An older copy (another CDN node) never overwrites a newer one.
            self.conn.executemany(
                """INSERT INTO fairs VALUES (?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(contract_id) DO UPDATE SET event_id=excluded.event_id,
                     fair_yes=excluded.fair_yes, as_of=excluded.as_of, start_at=excluded.start_at,
                     ask_yes=COALESCE(excluded.ask_yes, fairs.ask_yes),
                     ask_no=COALESCE(excluded.ask_no, fairs.ask_no),
                     ask_at=COALESCE(excluded.ask_at, fairs.ask_at)
                   WHERE excluded.as_of > fairs.as_of""",
                [(c.id, sector, c.stub.market.event_id, c.fair_yes, as_of.isoformat(),
                  c.stub.market.event_date.isoformat(), *asks.get(c.id, (None, None, None)))
                 for c in contracts],
            )
            self.conn.executemany(
                """INSERT OR IGNORE INTO fair_history
                   SELECT ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM moves WHERE contract_id = ?)""",
                [(c.id, as_of.isoformat(), c.fair_yes, c.stub.market.event_date.isoformat(), c.id)
                 for c in contracts],
            )
            self.conn.execute(
                "INSERT INTO polls (polled_at, sector, as_of, contracts, moves) VALUES (?,?,?,?,?)",
                (now.isoformat(), sector, as_of.isoformat(), len(contracts), len(moves)),
            )
        await self._look_at_moves(sector, moves_to_look_at(moves))
        return max(_MIN_POLL_SECS, expires_in + 2.0), len(moves)

    async def _look_at_moves(self, sector: str, moves: list[Move]) -> None:
        async def _one(move: Move) -> None:
            market = move.contract.stub.market
            with self.conn:
                cur = self.conn.execute(
                    """INSERT OR IGNORE INTO moves (sector, game, contract_id, side, market_type,
                         title, outcome, line, start_at, fair_before, fair_after, before_as_of,
                         after_as_of, baseline_ask, baseline_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (sector, game_key(market.event_id), market.id, move.side, market.market_type.value,
                     market.title, market.yes_team, market.line, market.event_date.isoformat(),
                     move.before, move.after, move.before_as_of.isoformat(), move.after_as_of.isoformat(),
                     move.baseline_ask, move.baseline_at),
                )
            if cur.rowcount != 1:
                return
            move_id = cur.lastrowid
            edge = await self.look(move_id, 0, move)
            if edge is not None and edge >= MIN_EDGE_PP:
                t0 = self._now()
                self.follow_ups += [(t0 + timedelta(minutes=k), move_id, k, move) for k in FOLLOW_UP_MIN]

        await asyncio.gather(*(_one(m) for m in moves))

    async def look(self, move_id: int, minutes: int, move: Move) -> Optional[float]:
        """Fetch the book and store what the side costs now. A failed fetch stores nothing."""
        book = await self.novig.get_book(move.contract.stub.novig_market_id)
        if not book:
            return None
        quote = side_quote(move.contract.stub, move.side, book)
        edge = edge_pp(move.after, quote[0]) if quote else None
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO looks VALUES (?,?,?,?,?,?)",
                (move_id, minutes, self._now().isoformat(), *(quote or (None, None)), edge),
            )
        return edge

    async def run_follow_ups(self) -> None:
        now = self._now()
        due = [f for f in self.follow_ups if f[0] <= now]
        self.follow_ups = [f for f in self.follow_ups if f[0] > now]
        for at, move_id, minutes, move in due:
            # After a sleep, a late look must not be stored as the 2-minute one.
            if self._now() - at <= FOLLOW_UP_MAX_LATE and move.contract.stub.market.event_date > now:
                await self.look(move_id, minutes, move)

    async def run(self, minutes: Optional[float] = None, on_poll: Callable[[str], None] = lambda _m: None) -> None:
        stop = None if minutes is None else time.monotonic() + minutes * 60
        due = {s: 0.0 for s in self.sectors}
        while stop is None or time.monotonic() < stop:
            try:
                await self.run_follow_ups()
            except Exception as e:  # noqa: BLE001
                logger.warning("momentum_follow_up_failed", error=str(e))
            sector = min(due, key=due.__getitem__)
            if due[sector] <= time.monotonic():
                try:
                    wait, n = await self.poll(sector)
                    on_poll(f"{sector}: {n} moves, next poll in {wait:.0f}s")
                except Exception as e:  # noqa: BLE001 — one bad poll never stops the recorder
                    wait = 120.0
                    logger.warning("momentum_poll_failed", sector=sector, error=str(e))
                    on_poll(f"{sector}: poll failed ({type(e).__name__})")
                    with self.conn:
                        self.conn.execute(
                            "INSERT INTO polls (polled_at, sector, error) VALUES (?,?,?)",
                            (self._now().isoformat(), sector, str(e)[:300]),
                        )
                due[sector] = time.monotonic() + wait
                continue
            await asyncio.sleep(1.0)


async def record(
    sectors: tuple[str, ...], db: Path = DEFAULT_DB, minutes: Optional[float] = None,
    on_poll: Callable[[str], None] = lambda _m: None,
) -> None:
    from evmax.clients.esports_pinnacle import PinnacleGuestClient

    conn = connect(db)
    try:
        async with NovigClient() as novig, PinnacleGuestClient() as pin:
            await MomentumRecorder(conn, novig, pin, sectors).run(minutes, on_poll)
    finally:
        conn.close()


# --------------------------------------------------------------------- readout

@dataclass(frozen=True)
class Entry:
    game: str
    sector: str
    market_type: str
    title: str
    outcome: str
    move_pp: float
    ask: float
    edge_pp: float
    clv_pp: Optional[float]      # closing fair - ask - fee; None = no valid close
    start_at: str
    started: bool
    later_edges: dict[int, Optional[float]]


def _minutes(later: str, earlier: str) -> float:
    return (datetime.fromisoformat(later) - datetime.fromisoformat(earlier)).total_seconds() / 60.0


def entries(conn: sqlite3.Connection, now: datetime, require_unmoved: bool = True) -> list[Entry]:
    """The pre-registered entries: each game's first qualifying look."""
    rows = conn.execute(
        """SELECT m.*, l.looked_at, l.ask, l.depth_usd, l.edge_pp
           FROM moves m JOIN looks l ON l.move_id = m.id AND l.minutes_after = 0
           ORDER BY l.looked_at, m.id"""
    ).fetchall()
    later: dict[int, dict[int, Optional[float]]] = {}
    for r in conn.execute("SELECT move_id, minutes_after, edge_pp FROM looks WHERE minutes_after > 0"):
        later.setdefault(r["move_id"], {})[r["minutes_after"]] = r["edge_pp"]
    history: dict[str, list[sqlite3.Row]] = {}
    for h in conn.execute("SELECT * FROM fair_history ORDER BY as_of"):
        history.setdefault(h["contract_id"], []).append(h)
    out: dict[str, Entry] = {}
    for r in rows:
        if r["game"] in out or r["ask"] is None or r["edge_pp"] < MIN_EDGE_PP:
            continue
        if (r["depth_usd"] or 0) < MIN_DEPTH_USD or _minutes(r["start_at"], r["looked_at"]) < MIN_LEAD_MIN:
            continue
        move = (r["fair_after"] - r["fair_before"]) * 100.0
        if move < MIN_MOVE_PP - 1e-9:
            continue
        if require_unmoved:
            # "Before the move" = stored no later than the last copy WITHOUT it. Pinnacle
            # moved somewhere between the two copies, and Novig may have followed by the second.
            if r["baseline_ask"] is None or r["baseline_at"] > r["before_as_of"] \
                    or _minutes(r["looked_at"], r["baseline_at"]) > MAX_BASELINE_AGE_MIN:
                continue
            if (r["ask"] - r["baseline_ask"]) * 100.0 > MAX_VENUE_MOVE_PP + 1e-9:
                continue
        copies = history.get(r["contract_id"], [])
        start_at = copies[-1]["start_at"] if copies else r["start_at"]   # starts can slip
        started = datetime.fromisoformat(start_at) <= now
        clv = None
        before_start = [h for h in copies if r["looked_at"] < h["as_of"] <= start_at]
        if started and before_start and _minutes(start_at, before_start[-1]["as_of"]) <= MAX_CLOSE_AGE_MIN:
            fair = before_start[-1]["fair_yes"]
            clv = edge_pp(fair if r["side"] == "yes" else 1 - fair, r["ask"])
        outcome = f"{'NOT ' if r['side'] == 'no' else ''}{r['outcome']}" + (
            f" {r['line']:+g}" if r["line"] is not None and r["market_type"] == "spread"
            else f" {r['line']:g}" if r["line"] is not None else " ML")
        out[r["game"]] = Entry(
            r["game"], r["sector"], r["market_type"], r["title"], outcome, move, r["ask"],
            r["edge_pp"], clv, start_at, started, later.get(r["id"], {}),
        )
    # Start order, so the first 50 / 100 scored games stay the same on every read.
    return sorted(out.values(), key=lambda e: (e.start_at, e.game))


def verdict(clvs: list[float]) -> tuple[str, float, float]:
    """``(verdict, mean, z)`` under the pre-registered two-look rule.

    The 50-game look scores exactly the first 50 games and the final look
    exactly the first 100, so reading the result on another day cannot add looks.
    """
    def stats(xs: list[float]) -> tuple[float, float]:
        mean = sum(xs) / len(xs)
        if len(xs) < 2:
            return mean, 0.0
        sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))
        return mean, (mean / (sd / math.sqrt(len(xs))) if sd > 0 else 0.0)

    if not clvs:
        return "COLLECTING", 0.0, 0.0
    if len(clvs) < FIRST_LOOK_GAMES:
        return ("COLLECTING", *stats(clvs))
    mean, z = stats(clvs[:FIRST_LOOK_GAMES])
    if mean <= 0:
        return "FAIL", mean, z
    if z >= Z_BOUND:
        return "PASS", mean, z
    if len(clvs) < FINAL_LOOK_GAMES:
        return "CONTINUE", mean, z
    mean, z = stats(clvs[:FINAL_LOOK_GAMES])
    return ("PASS" if mean > 0 and z >= Z_BOUND else "FAIL"), mean, z
