"""Kalshi REST + WebSocket API v2 client.

Authenticates via RSA key pair (PKCS8 private key).
Fetches active markets for each sector using series tickers.

REST:  https://trading-api.readme.io/reference/getmarkets
WS:    wss://api.elections.kalshi.com/trade-api/ws/v2
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import structlog
from aiolimiter import AsyncLimiter

from evmax.sectors.soccer_leagues import league_for_ticker
from evmax.clients.base import BaseAPIClient
from evmax.disk_cache import cache_get, cache_set, cache_get_offline
from evmax.models.market import MarketSource, MarketType, PredictionMarket
from evmax.settings import get_settings

logger = structlog.get_logger(__name__)

# Module-level token bucket shared by every KalshiClient in the process.
# KalshiClient._get takes one token per ATTEMPT (retries included), so this is
# the real request rate. Measured 2026-11-20: SIGNED reads held 30 req/s for
# 4 s with zero 429s; UNSIGNED reads get an anonymous bucket of about 8 req/s
# (x-ratelimit-cost 50, ~24 successes per 3 s at any rate). Reads are signed
# whenever key material is configured (see _get), so 20/s leaves headroom for
# the watch-closes / watch-listings services that share the same key.
_KALSHI_RATE_LIMITER = AsyncLimiter(20, 1.0)

# Attempts per Kalshi GET (first try + retries) and the cap on one 429 wait.
_KALSHI_MAX_ATTEMPTS = 4
_KALSHI_429_MAX_WAIT_S = 10.0

# Page size for /markets. Kalshi accepts up to 1000 (verified 2026-11-20: a
# limit=1000 request returned 1000 markets plus a cursor). This is a PAGE size,
# not a cap: _get_all_pages follows the cursor, so a larger page only means
# fewer requests (KXNCAAFSPREAD: 13 pages at 200 -> 3 at 1000).
# /events caps `limit` at 200 (201+ -> 400), so events stay at 200.
_KALSHI_MARKETS_PAGE_LIMIT = 1000
_KALSHI_EVENTS_PAGE_LIMIT = 200

# Kalshi's /markets and /events collection endpoints are cursor-paginated, so a
# single GET returns only the first page. High-volume series overflow one page
# (NCAAF lists 500+ open KXNCAAFGAME markets across FBS + FCS + lower
# divisions), and the first page is dominated by early-sorting FCS tickers —
# which silently dropped the FBS games the scanner actually prices (e.g.
# 26AUG29 SJSU-USC lived on page 2 and never reached matching). Follow the
# cursor up to this many pages per series (a runaway guard: 30 x 1000 markets).
_MAX_KALSHI_PAGES = 30

# Parsed RSA private keys, keyed by (path, mtime_ns). Parsing a PEM key costs
# ~70 ms of synchronous CPU; signing every read makes that a per-request cost
# on the event loop unless the parsed key is reused.
_PRIVATE_KEY_CACHE: dict[tuple[str, int], Any] = {}


def _ratelimit_reset_seconds(headers: Any) -> float:
    """Seconds to wait after a Kalshi 429.

    Kalshi sends ``x-ratelimit-reset`` as seconds until the bucket refills
    (observed values ~2.8). Falls back to ``retry-after``, then 1 s. Clamped to
    [0.25, _KALSHI_429_MAX_WAIT_S] so a bad header can neither spin nor stall.
    """
    for name in ("x-ratelimit-reset", "retry-after"):
        raw = headers.get(name) if headers is not None else None
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        return max(0.25, min(value, _KALSHI_429_MAX_WAIT_S))
    return 1.0

# YYMONDD date format used in Kalshi game tickers (e.g. "26FEB24" → 2026-02-24)
_MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
# Ticker date pattern: 2-digit year + 3-letter month + 2-digit day
_TICKER_DATE_RE = re.compile(r"(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(\d{2})", re.IGNORECASE)

# Map sector names → Kalshi series tickers for per-game/match markets
# Verified against live Kalshi series API (2026-02-23)
SECTOR_SERIES_MAP: dict[str, list[str]] = {
    "nfl": ["KXNFLGAME", "KXNFLSPREAD", "KXNFLTOTAL"],
    "nba": ["KXNBAGAME", "KXNBASPREAD", "KXNBATOTAL"],
    "ncaab": ["KXNCAABGAME", "KXNCAAMBGAME", "KXNCAAMBSPREAD", "KXNCAAMBTOTAL"],
    "ncaaw": ["KXNCAAWBGAME", "KXNCAAWBSPREAD", "KXNCAAWBTOTAL"],
    # NCAA football (FBS). KXNCAAFGAME (moneyline) verified live on Kalshi
    # 2026-08-01 (markets list ~week of kickoff). KXNCAAFSPREAD / KXNCAAFTOTAL
    # series exist but sit empty pre-season and populate near the slate. The
    # exotic KXNCAAF* series (conf champ / win totals / AP rank / playoff) are
    # deliberately NOT wired — game markets only.
    "ncaaf": ["KXNCAAFGAME", "KXNCAAFSPREAD", "KXNCAAFTOTAL"],
    "baseball": ["KXMLBGAME", "KXMLBSPREAD", "KXMLBTOTAL"],
    "nhl": ["KXNHLGAME", "KXNHLSPREAD", "KXNHLTOTAL"],
    "wnba": ["KXWNBAGAME", "KXWNBASPREAD", "KXWNBATOTAL"],
    "nba_props": ["KXNBAPTS", "KXNBAREB", "KXNBAAST", "KXNBA3PT", "KXNBASTL", "KXNBABLK", "KXNBAPRA"],
    # MLB player props — verified live on Kalshi 2026-06-27. Pitcher props
    # (KXMLBKS strikeouts, KXMLBOUTS outs recorded) + hitter props (KXMLBTB
    # total bases, KXMLBHR home runs, KXMLBHIT hits, KXMLBHRR hits+runs+RBIs,
    # KXMLBRBI RBIs). Pinnacle anchors exist for K / Outs / TB / HR only — the
    # rest are model-priced (no Pinnacle line). Shadow mode; see baseball_props
    # in data/categories.yaml.
    "baseball_props": ["KXMLBKS", "KXMLBOUTS", "KXMLBTB", "KXMLBHR", "KXMLBHIT", "KXMLBHRR", "KXMLBRBI"],
    # NFL prop series verified live on Kalshi 2026-04 during PR #6 investigation.
    # The shorter KXNFLPAS / KXNFLRSH / KXNFLREC / KXNFLTD names that shipped
    # originally are not real tickers and returned zero markets on every scan.
    "nfl_props": [
        "KXNFLPASSYDS",   # passing yards
        "KXNFLRSHYDS",    # rushing yards
        "KXNFLRECYDS",    # receiving yards
        "KXNFLANYTD",     # anytime touchdown
        "KXNFLPASSTDS",   # passing TDs (1.5+, 2.5+)
        "KXNFLREC",       # receptions
    ],
    "soccer": [
        "KXEPLGAME",        # English Premier League
        "KXUCLGAME",        # UEFA Champions League
        "KXMLSGAME",        # Major League Soccer
        "KXLALIGAGAME",     # La Liga
        "KXBUNDESLIGAGAME", # Bundesliga
        "KXSERIEAGAME",     # Serie A
        "KXLIGUE1GAME",     # Ligue 1
        "KXUELGAME",        # UEFA Europa League
        # 2026-09-05 — five more leagues, all shadow at the LEAGUE level
        # (data/soccer_league_tiers.yaml `shadow_leagues`) until each clears
        # the per-league CLV gate (`cleanup shadow clv-leagues soccer`).
        "KXLIGAMXGAME",           # Liga MX
        "KXJLEAGUEGAME",          # J League
        "KXEREDIVISIEGAME",       # Eredivisie
        "KXBRASILEIROGAME",       # Brasileirão Série A
        "KXEFLCHAMPIONSHIPGAME",  # EFL Championship
    ],
    # National-team World Cup — 3-way REGULATION match winner (TeamA / TeamB /
    # TIE, "does not include extra time or penalties" per Kalshi rules) plus
    # the knockout-round KXWCADVANCE series (2-way "Team X advances", i.e.
    # winner INCLUDING extra time / penalties — one YES market per team).
    # Tickers encode 3-letter FIFA codes (KXWCGAME-26JUN27CODUZB-COD,
    # KXWCADVANCE-26JUL09FRAMAR-MAR); the worldcup alias map normalizes those
    # onto the same canonical the Pinnacle full names resolve to. Spread/total
    # WC series exist (KXWCSPREAD/KXWCTOTAL) but are intentionally not wired.
    "worldcup": ["KXWCGAME", "KXWCADVANCE"],
    "lol": ["KXLOLGAME"],
    "cs2": ["KXCS2GAME", "KXCS2GAMES"],
    "tennis": ["KXATPMATCH", "KXWTAMATCH"],
    # Lower-tier tennis (2026-12-09, shadow-only measurement lane): Kalshi
    # lists these as separate series from the tour-level ones above, and
    # Pinnacle limits them to ~$100-1,900 vs $1,500+ on the tour.
    "tennis_minor": [
        "KXATPCHALLENGERMATCH", "KXWTACHALLENGERMATCH",
        "KXITFMATCH", "KXITFWMATCH",
    ],
    # UFC fight winner — verified live 2026-07-11 (per-fighter YES markets,
    # tennis-style: KXUFCFIGHT-26JUL11SAIPIM-SAI, titles "Will {Fighter} win
    # the {A} vs {B} professional MMA fight scheduled for {date}?"). Other
    # UFC series exist (KXUFCROUNDS/KXUFCMOV/KXUFCDISTANCE/KXUFCTITLE...)
    # but only the moneyline is wired — see data/categories.yaml `ufc`.
    "ufc": ["KXUFCFIGHT"],
}


# Series-scoped team-code maps for multi-league sectors. Soccer's alias
# namespace is shared across leagues, so a flat "code → canonical" alias in
# soccer.yaml collides — "TOR" is Torino in KXSERIEAGAME but Toronto FC in
# KXMLSGAME (the flat alias sent Kalshi's Toronto markets to "torino" until
# 2026-07-09), and "POR" would be Porto vs Portland. These maps resolve a
# ticker code to its canonical name ONLY for the named series; codes not
# listed fall through to the generic NameNormalizer path. Canonical values
# must match soccer.yaml's canonicals (what Pinnacle / Polymarket US full
# names normalize to).
_SERIES_TEAM_CODE_MAPS: dict[str, dict[str, str]] = {
    # MLS — standard club abbreviations. Verified from live KXMLSGAME tickers
    # 2026-07-09 (SEA/POR/STL/SKC/CHI/VAN/MTL/TOR); the rest are the official
    # MLS code set. LA Galaxy appears as both LA and LAG upstream.
    "KXMLSGAME": {
        "atl": "atlanta",
        "atx": "austin",
        "clt": "charlotte",
        "chi": "chicago",
        "cin": "cincinnati",
        "col": "colorado",
        "clb": "columbus",
        "dal": "dallas",
        "dc": "dc united",
        "hou": "houston",
        "la": "la galaxy",
        "lag": "la galaxy",
        "lafc": "lafc",
        "mia": "inter miami",
        "min": "minnesota",
        "mtl": "montreal",
        "nsh": "nashville",
        "ne": "new england",
        "nyc": "nycfc",
        "rbny": "red bulls",
        "nyrb": "red bulls",
        "ny": "red bulls",
        "dcu": "dc united",
        "orl": "orlando",
        "phi": "philadelphia",
        "por": "portland",
        "rsl": "salt lake",
        "sd": "san diego",
        "sj": "san jose",
        "sea": "seattle",
        "skc": "sporting kc",
        "stl": "st louis",
        "tor": "toronto",
        "van": "vancouver",
    },
    # UEFA Champions League — 2026-27 league-phase codes, read off the live
    # KXUCLGAME tickers on 2026-09-04 (matchday 1, 18 games / 36 clubs). The
    # flat soccer.yaml map only carried the big-five-league codes, so 13 of
    # 18 games never matched Pinnacle (13 clubs' codes were missing outright
    # and Kalshi's INT normalized to "inter" while Pinnacle's "Internazionale"
    # did not). Canonicals are what Pinnacle's full names normalize to.
    "KXUCLGAME": {
        "aek": "aek athens",
        "ars": "arsenal",
        "ask": "lask linz",
        "atm": "atletico",
        "avl": "aston villa",
        "bar": "barcelona",
        "bmu": "bayern",
        "bog": "bodo glimt",
        "bru": "brugge",
        "bvb": "dortmund",
        "com": "como",
        "fcp": "porto",
        "fen": "fenerbahce",
        "fey": "feyenoord",
        "gal": "galatasaray",
        "int": "inter",
        "lfc": "liverpool",
        "lil": "lille",
        "mci": "man city",
        "mun": "man united",
        "nap": "napoli",
        "psg": "psg",
        "psv": "psv",
        "rbb": "betis",
        "rbl": "leipzig",
        "rcl": "lens",
        "rma": "real madrid",
        "rom": "roma",
        "sbh": "sabah",
        "sha": "shakhtar donetsk",
        "sla": "slavia prague",
        "slo": "slovan bratislava",
        "spo": "sporting cp",
        "vfb": "stuttgart",
        "vik": "viking",
        "vil": "villarreal",
    },
}


_EVENT_SUBTITLE_CODES_RE = re.compile(r"^\s*([A-Z0-9]{2,5})\s+vs\.?\s+([A-Z0-9]{2,5})\b", re.IGNORECASE)

# Sectors whose Kalshi series are WINNER markets only (no spread/total/prop
# series): tennis (KXATPMATCH/KXWTAMATCH), UFC (KXUFCFIGHT) and esports
# (KXLOLGAME/KXCS2GAME — Kalshi lists esports spreads, totals and map winners
# as SEPARATE series: KXLOLSPREAD, KXCS2TOTALMAPS, KXCS2MAP, ...). Market type
# is fixed to moneyline instead of inferred from a title that is a name.
_WINNER_ONLY_SECTORS = frozenset({"tennis", "tennis_minor", "ufc", "lol", "cs2"})

# Sectors parsed with the tennis "{Name} wins" + event-title rules.
_TENNIS_SECTORS: frozenset[str] = frozenset({"tennis", "tennis_minor"})

# Game-series market type by the SERIES ticker's suffix (the part before the
# first "-"): KXEPLGAME → moneyline, KXNCAAFSPREAD → spread, KXNCAAFTOTAL →
# total. Kalshi names the product in the series, so the suffix is ground truth.
# Title keywords are not: on the short "{Team} wins" titles, "under" inside
# "Sunderland" read as a total and the hyphen in "Louisiana-Monroe" /
# "Ararat-Armenia" as a spread, so those YES sides were dropped; and every
# KXNCAAFSPREAD rung ("wins by over 7.5 points") read as a lineless total
# because the old hand-kept prefix lists omitted the NCAAF series (2026-10-13).
_SERIES_SUFFIX_MARKET_TYPES: tuple[tuple[str, MarketType], ...] = (
    ("SPREAD", MarketType.spread),
    ("TOTAL", MarketType.total),
    ("GAME", MarketType.moneyline),
)


def _series_market_type(ticker: str) -> Optional[MarketType]:
    """Market type named by a Kalshi ticker's series suffix, else None.

    None means the series carries no known suffix (KXWCADVANCE, KXATPMATCH,
    KXUFCFIGHT, KXCS2GAMES); the caller decides those by sector or title.
    """
    series = ticker.split("-", 1)[0].upper()
    for suffix, market_type in _SERIES_SUFFIX_MARKET_TYPES:
        if series.endswith(suffix):
            return market_type
    return None


# Esports sectors whose teams come from the per-event join (_esports_event_teams).
_ESPORTS_TITLE_SECTORS = frozenset({"lol", "cs2"})

# College basketball: teams are read from the EVENT title, by name.
# Kalshi's per-team titles are the short "{Team} wins" (the tennis / UFC /
# esports break), so the only team identity left on a market is its ticker
# code ("UNCG", "LBSU", "MTST"). ~360 schools per league, new codes every
# season: a code resolves only when someone has hand-added it to the alias
# map. In live scans 2026-11-09..15 men's college basketball matched 81-254 of
# 1,800-3,000 fetched markets a day. The event title ("UNC Greensboro vs
# Cornell") and sub_title ("UNCG vs COR (Nov 14)") carry both names and both
# codes in the same order, so every code can be named without an alias.
_COLLEGE_NAME_SECTORS: frozenset[str] = frozenset({"ncaab", "ncaaw"})

# Sectors whose /events rows are joined onto markets at parse time.
_EVENT_TITLE_SECTORS: frozenset[str] = frozenset(
    {"soccer", "ufc"} | _TENNIS_SECTORS | _ESPORTS_TITLE_SECTORS | _COLLEGE_NAME_SECTORS
)

# "UNC Greensboro vs Cornell: Spread" / "...: Point Total" → the matchup part.
_EVENT_TITLE_SUFFIX_RE = re.compile(r"\s*:\s*[^:]*$")


def _event_code_names(
    ev_title: Optional[str],
    ev_codes: Optional[tuple[str, str]],
    normalize,
) -> Optional[dict[str, str]]:
    """{ticker code: normalized team name} for the two teams of one event.

    ``ev_title`` is the event title ("UNC Greensboro vs Cornell", optionally
    with a ": Spread" / ": Point Total" suffix) and ``ev_codes`` the code pair
    from its sub_title ("UNCG vs COR (Nov 14)" → ("uncg", "cor")). Both list
    the teams in the same order. Returns None unless both names and both codes
    are present and distinct — a partial join must never name the wrong team.
    """
    if not ev_title or not ev_codes:
        return None
    title = ev_title.strip()
    if ":" in title:
        head = _EVENT_TITLE_SUFFIX_RE.sub("", title)
        if _MATCHUP_SPLIT_RE.search(head):
            title = head
    parts = _MATCHUP_SPLIT_RE.split(title, maxsplit=1)
    if len(parts) != 2:
        return None
    n1 = normalize(_expand_trailing_state(parts[0].strip().rstrip("?")))
    n2 = normalize(_expand_trailing_state(parts[1].strip().rstrip("?")))
    c1, c2 = (ev_codes[0] or "").lower(), (ev_codes[1] or "").lower()
    if not n1 or not n2 or not c1 or not c2 or c1 == c2 or n1 == n2:
        return None
    return {c1: n1, c2: n2}


_TRAILING_ST_RE = re.compile(r"\s+St\.?$")


def _expand_trailing_state(name: str) -> str:
    """"Missouri St." → "Missouri State". Only a TRAILING "St." is expanded.

    Kalshi abbreviates State at the end of a school name; the sharp book
    spells it out. A leading "St." is Saint ("St. Thomas", "St. John's") and
    is left alone, as is "St." in the middle of a name.
    """
    return _TRAILING_ST_RE.sub(" State", name)


def _name_for_code(code: Optional[str], names: dict[str, str], normalize) -> Optional[str]:
    """Team name for a ticker code: a curated alias first, else the event title.

    A code the alias map already resolves keeps that canonical — those entries
    were confirmed against the sharp book's spelling. Every other code takes
    the name Kalshi itself printed for it on the event.
    """
    if not code:
        return None
    code = code.lower()
    aliased = normalize(code)
    if aliased and aliased != code:
        return aliased
    return names.get(code) or aliased


# --- UFC (KXUFCFIGHT) fighter recovery -------------------------------------
# Kalshi switched the per-fighter market title from the long form "Will {X}
# win the {A} vs {B} professional MMA fight scheduled for {date}?" to the
# short "{Full Name} wins" (first seen 2026-08-19, every market from 08-23) —
# the identical break the tennis parser took in 2026-08. The short title has
# no opponent, so every UFC market parsed with empty fighters and matched
# nothing for a month. Both fighters are now recovered per EVENT (the helpers
# below); the long-form title regex is only the last-resort fallback.
_MATCHUP_SPLIT_RE = re.compile(r"\s+vs\.?\s+", re.IGNORECASE)
# The short per-fighter title itself: "Raul Rosas Jr wins" → "Raul Rosas Jr".
# Only consulted when a row lacks yes_sub_title (which carries the same name).
_SHORT_WINS_TITLE_RE = re.compile(r"^\s*(?!will\s)(.+?)\s+wins\s*\??\s*$", re.IGNORECASE)


def _ufc_matchup_from_event(ev: dict[str, Any]) -> Optional[tuple[str, str]]:
    """(first_listed, second_listed) fighter labels from a KXUFCFIGHT event.

    ``sub_title`` is "Demopoulos vs Jauregui"; ``title`` carries a card prefix
    ("Fight Night: Demopoulos vs Jauregui", "332: McGee vs Nolan"). A trailing
    "(Sep 26)" date (the soccer sub_title shape) is tolerated. The labels are
    the surnames AS KALSHI PRINTS THEM ("Dumont Viana", "Rosas Jr", "Anjos").
    """
    for text in (ev.get("sub_title"), ev.get("title")):
        if not text:
            continue
        s = re.sub(r"\s*\([^)]*\)\s*$", "", str(text).strip())
        s = s.rsplit(": ", 1)[-1]
        parts = _MATCHUP_SPLIT_RE.split(s, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            return parts[0].strip(), parts[1].strip()
    return None


def _ufc_label_names(label: str, full_name: str) -> bool:
    """Whether a matchup label ("Anjos", "Dumont Viana") names ``full_name``
    ("Rafael Dos Anjos", "Norma Dumont Viana") — equality or a whole-word
    suffix, accent/period-insensitive."""
    from evmax.agents.models.tennis_common import fold_accents

    a = fold_accents(label).lower().replace(".", "").strip()
    b = fold_accents(full_name).lower().replace(".", "").strip()
    return bool(a) and (a == b or b.endswith(" " + a))


def _ticker_pair_is(pair: str, codes: str) -> bool:
    """Whether an event ticker's team-pair segment is exactly ``codes``.

    Tolerates the 4-digit HHMM start time esports tickers put between the date
    and the codes (KXLOLGAME-26SEP271600TLC9 → "1600TLC9" is TL + C9). The
    codes themselves may start with digits (9G, 3DMAX, 9INE), so the time is
    peeled off only when exactly the codes remain.
    """
    if not codes or not pair.endswith(codes):
        return False
    rest = pair[: len(pair) - len(codes)]
    return rest == "" or (len(rest) == 4 and rest.isdigit())


def _orient_event_siblings(
    event_ticker: str,
    by_code: dict[str, str],
    matchup: Optional[tuple[str, str]],
    label_names: Callable[[str, str], bool],
) -> Optional[tuple[str, str]]:
    """Order an event's two sibling full names as (away, home).

    ``by_code`` maps each sibling market's outcome code (ticker suffix) to its
    ``yes_sub_title``. Orientation, strongest first: the event ticker's
    {AWAY}{HOME} code pair (KXUFCFIGHT-26SEP26DEMJAU → DEM away, JAU home;
    KXLOLGAME-26SEP271600TLC9 → TL away, C9 home); then the event matchup's
    listed order, compared by ``label_names(label, full_name)``. With no
    matchup to fall back on, the siblings are returned in listed order — the
    matcher's token-sort fuzzy fallback is order-insensitive. Returns None
    when the siblings are unusable (not exactly two distinct names) or when a
    matchup exists but cannot be reconciled with them (the caller then uses
    the matchup itself).
    """
    if len(by_code) != 2:
        return None
    (c1, n1), (c2, n2) = by_code.items()
    if not n1 or not n2 or n1.strip().lower() == n2.strip().lower():
        return None
    seg = event_ticker.rsplit("-", 1)[-1].upper()
    date_m = _TICKER_DATE_RE.match(seg)
    pair = seg[date_m.end():] if date_m else ""
    fwd, rev = _ticker_pair_is(pair, c1 + c2), _ticker_pair_is(pair, c2 + c1)
    if fwd != rev:
        return (n1, n2) if fwd else (n2, n1)
    if matchup is None:
        return (n1, n2)
    first, second = matchup
    as_listed = label_names(first, n1) and label_names(second, n2)
    swapped = label_names(first, n2) and label_names(second, n1)
    if as_listed != swapped:
        return (n1, n2) if as_listed else (n2, n1)
    return None


def _event_sibling_sides(
    market_rows: Optional[list[dict[str, Any]]],
    event_rows: Optional[list[dict[str, Any]]],
    matchup_from_event: Callable[[dict[str, Any]], Optional[tuple[str, str]]],
    label_names: Callable[[str, str], bool],
) -> dict[str, tuple[str, str]]:
    """event_ticker → (away, home) competitor names for a per-competitor
    winner series (one YES market per side, short "{Name} wins" titles).

    Primary source: the two sibling markets' ``yes_sub_title`` (each side's
    full name), oriented by ``_orient_event_siblings``. Needs no /events
    call, so it survives an events-fetch failure. Fallback: the event's
    "A vs B" matchup from ``matchup_from_event``.
    """
    matchups: dict[str, tuple[str, str]] = {}
    for ev in event_rows or []:
        et = ev.get("event_ticker")
        mu = matchup_from_event(ev) if et else None
        if mu:
            matchups[et] = mu
    siblings: dict[str, dict[str, str]] = {}
    for m in market_rows or []:
        et = m.get("event_ticker")
        ticker = m.get("ticker") or ""
        ys = (m.get("yes_sub_title") or "").strip()
        if et and ys and "-" in ticker:
            siblings.setdefault(et, {})[ticker.rsplit("-", 1)[1].upper()] = ys
    out: dict[str, tuple[str, str]] = {}
    for et in siblings.keys() | matchups.keys():
        pair = _orient_event_siblings(
            et, siblings.get(et, {}), matchups.get(et), label_names,
        )
        if pair is None:
            pair = matchups.get(et)
        if pair:
            out[et] = pair
    return out


def _orient_ufc_siblings(
    event_ticker: str,
    by_code: dict[str, str],
    matchup: Optional[tuple[str, str]],
) -> Optional[tuple[str, str]]:
    """``_orient_event_siblings`` with the UFC surname-label rule."""
    return _orient_event_siblings(event_ticker, by_code, matchup, _ufc_label_names)


def _ufc_event_fighters(
    market_rows: Optional[list[dict[str, Any]]],
    event_rows: Optional[list[dict[str, Any]]],
) -> dict[str, tuple[str, str]]:
    """event_ticker → (away, home) fighter names for the KXUFCFIGHT series.

    Primary source: the two sibling markets' ``yes_sub_title`` — each
    fighter's FULL name, the form the surname normalizer and alias map are
    keyed on ("Norma Dumont Viana", "Wang Cong", "Raul Rosas Jr"; the event
    sub_title would give "Dumont Viana" / "Cong" / "Rosas Jr"). Needs no
    /events call, so it survives an events-fetch failure. Fallback: the event
    sub_title/title "A vs B". Order convention is first-listed = away,
    second = home — the ticker's {AWAY}{HOME} layout, which matches
    Pinnacle's home/away (verified on 14 live fights 2026-09-22).
    """
    return _event_sibling_sides(
        market_rows, event_rows, _ufc_matchup_from_event, _ufc_label_names,
    )


# --- Esports (KXLOLGAME / KXCS2GAME) team recovery -------------------------
# Kalshi moved the esports per-team titles to the same short "{Team} wins" form
# (first seen 2026-08-19, every market from 08-23). The parser had keyed
# esports events off the ticker codes (KXLOLGAME-26SEP261200FURRED →
# red_vs_fur), which are per-event abbreviations no alias map covers, so lol and
# cs2 matched only when a code happened to equal a canonical (MOUZ, NAVI) and 0
# from 2026-09-21. The event title ("FURIA Esports vs. RED Canids") and the
# sibling yes_sub_titles carry both teams by FULL name (the same strings on
# 226/226 live markets, 2026-09-24), so esports now uses the UFC sibling join.
# The event sub_title repeats the title with the game date: "... (Sep 24)".
_EVENT_DATE_SUFFIX_RE = re.compile(r"\s*\([A-Za-z]{3,9}\.?\s+\d{1,2}\)\s*$")


def _esports_matchup_from_event(ev: dict[str, Any]) -> Optional[tuple[str, str]]:
    """(first_listed, second_listed) team names from a KXLOLGAME/KXCS2GAME event:
    ``title`` "T1 Academy vs. DN SOOPers Challengers", else ``sub_title`` with
    its trailing "(Sep 24)" date removed."""
    for text in (ev.get("title"), ev.get("sub_title")):
        if not text:
            continue
        s = _EVENT_DATE_SUFFIX_RE.sub("", str(text).strip())
        parts = _MATCHUP_SPLIT_RE.split(s, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            return parts[0].strip(), parts[1].strip()
    return None


def _esports_label_names(label: str, full_name: str) -> bool:
    """Whether an event-title label names ``full_name`` — the event title and
    the yes_sub_titles carry the same full team names, so this is equality
    (case/accent/whitespace-insensitive), never a partial-name rule."""
    from evmax.sectors.base import fold_accents

    a = " ".join(fold_accents(label).lower().split())
    b = " ".join(fold_accents(full_name).lower().split())
    return bool(a) and a == b


def _esports_event_teams(
    market_rows: Optional[list[dict[str, Any]]],
    event_rows: Optional[list[dict[str, Any]]],
) -> dict[str, tuple[str, str]]:
    """event_ticker → (away, home) team names for KXLOLGAME / KXCS2GAME.

    Sibling yes_sub_titles oriented by the ticker's [HHMM]{AWAY}{HOME} code
    pair, else the event title "A vs. B". First-listed = away (the ticker
    layout). Pinnacle's esports home/away is arbitrary relative to Kalshi and
    its keys carry the UTC date (Kalshi tickers: ET), so a minority of events
    (14-24% in the 2026-08/09 archive replay) match through the
    order-insensitive, ±1-day fuzzy step instead of the exact key.
    """
    return _event_sibling_sides(
        market_rows, event_rows, _esports_matchup_from_event, _esports_label_names,
    )


def _series_team_code_map(ticker: str) -> Optional[dict[str, str]]:
    """Return the series-scoped code map for a ticker, if one exists."""
    upper = ticker.upper()
    for prefix, mapping in _SERIES_TEAM_CODE_MAPS.items():
        if upper.startswith(prefix):
            return mapping
    return None


# Prop series prefix → canonical stat type
_PROP_SERIES_TO_STAT: dict[str, str] = {
    "KXNBAPTS": "points",
    "KXNBAREB": "rebounds",
    "KXNBAAST": "assists",
    "KXNBA3PT": "threes",
    "KXNBASTL": "steals",
    "KXNBABLK": "blocks",
    "KXNBAPRA": "points_rebounds_assists",
    "KXNFLPASSYDS": "passing_yards",
    "KXNFLRSHYDS": "rushing_yards",
    "KXNFLRECYDS": "receiving_yards",
    "KXNFLANYTD": "anytime_td",
    "KXNFLPASSTDS": "passing_tds",
    "KXNFLREC": "receptions",
    # MLB (2026-06-27)
    "KXMLBKS": "strikeouts",
    "KXMLBOUTS": "pitching_outs",
    "KXMLBTB": "total_bases",
    "KXMLBHR": "home_runs",
    "KXMLBHIT": "hits",
    "KXMLBHRR": "hits_runs_rbis",
    "KXMLBRBI": "rbis",
}

# Prop market title patterns
# e.g. "Will LeBron James score 24+ points?" → player=LeBron James, threshold=24.0, stat=points
# e.g. "LeBron James - Points O/U 24.5" → player=LeBron James, threshold=24.5, stat=points
_PROP_TITLE_RE = re.compile(
    r"(?:Will\s+)?(.+?)\s+(?:score\s+|record\s+|make\s+|have\s+)?(\d+(?:\.\d+)?)\+?\s*"
    r"(?:or\s+more\s+)?(?:O/U\s+|over/under\s+)?",
    re.IGNORECASE,
)
_PROP_OU_RE = re.compile(
    r"^(.+?)\s*[-–]\s*(.+?)\s+[Oo]/[Uu]\s+(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


class KalshiWSClient:
    """Short-lived Kalshi WebSocket client for real-time orderbook snapshots.

    Opens one connection, authenticates, subscribes to orderbook_delta for all
    requested tickers, collects one full snapshot per ticker, then closes.

    Usage:
        async with KalshiWSClient(sign_fn, key_id, ws_url, timeout) as ws:
            prices = await ws.fetch_asks(["KXNBAGAME-...", ...])
            # prices: dict[ticker, yes_ask_float | None]
    """

    def __init__(
        self,
        sign_fn: Callable[[str, str], dict[str, str]],
        key_id: str,
        ws_url: str,
        snapshot_timeout: float = 5.0,
    ) -> None:
        self._sign_fn = sign_fn
        self._key_id = key_id
        self._ws_url = ws_url
        self._timeout = snapshot_timeout
        self._ws: Any = None  # websockets connection

    async def __aenter__(self) -> "KalshiWSClient":
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

    async def fetch_asks(self, tickers: list[str]) -> dict[str, Optional[float]]:
        """Subscribe to orderbook_delta, collect one snapshot per ticker.

        Returns dict mapping ticker → YES ask (0.0–1.0), or None if unavailable.
        Tickers that don't receive a snapshot within timeout fall through to REST.

        Note: this is a YES-only projection of `fetch_quotes`. If you need both
        yes_ask and no_ask (e.g. to preserve bid/ask spread), call
        `fetch_quotes` directly so the no-side ladder isn't discarded.
        """
        quotes = await self.fetch_quotes(tickers)
        # fetch_quotes marks a ticker that got no WS snapshot as None (so the
        # caller falls back to REST) — indexing it raised TypeError and took
        # down `agents pick --live` / `prune-stale` whenever one ticker missed.
        return {t: (q[0] if q else None) for t, q in quotes.items()}

    async def fetch_quotes(
        self, tickers: list[str],
    ) -> dict[str, tuple[Optional[float], Optional[float]]]:
        """Subscribe to orderbook_delta, collect (yes_ask, no_ask) per ticker.

        Returns dict[ticker, (yes_ask, no_ask)]. Either side may be None if
        that side of the ladder is empty in the snapshot. Tickers that don't
        receive a snapshot within timeout fall through to REST.

        Both prices come from the SAME orderbook snapshot, so the resulting
        bid/ask spread (yes_ask + no_ask − 1.0 = vig) reflects the live book.
        """
        try:
            import websockets.asyncio.client as ws_client
        except ImportError:
            logger.debug("kalshi_ws_import_failed", hint="pip install 'websockets>=12.0'")
            return {t: (None, None) for t in tickers}

        results: dict[str, tuple[Optional[float], Optional[float]]] = {}
        remaining = set(tickers)

        try:
            # Authenticate via HTTP headers on the WebSocket upgrade request.
            # Kalshi requires KALSHI-ACCESS-KEY, KALSHI-ACCESS-SIGNATURE, and
            # KALSHI-ACCESS-TIMESTAMP as headers. The signature signs:
            #   {timestamp_ms}GET/trade-api/ws/v2
            auth_headers = self._sign_fn("GET", "/trade-api/ws/v2")
            extra_headers = {}
            if auth_headers:
                extra_headers = {
                    "KALSHI-ACCESS-KEY": auth_headers.get("KALSHI-ACCESS-KEY", ""),
                    "KALSHI-ACCESS-SIGNATURE": auth_headers.get("KALSHI-ACCESS-SIGNATURE", ""),
                    "KALSHI-ACCESS-TIMESTAMP": auth_headers.get("KALSHI-ACCESS-TIMESTAMP", ""),
                }

            async with ws_client.connect(
                self._ws_url,
                open_timeout=5,
                additional_headers=extra_headers if extra_headers else None,
            ) as ws:
                self._ws = ws

                # Auth is handled via HTTP headers on the upgrade request above.
                # No in-band login command needed for Kalshi WS v2.

                # Subscribe to orderbook for all tickers at once
                await ws.send(json.dumps({
                    "id": 1,
                    "cmd": "subscribe",
                    "params": {
                        "channels": ["orderbook_delta"],
                        "market_tickers": list(tickers),
                    },
                }))

                # Collect snapshots until all received or timeout
                deadline = asyncio.get_event_loop().time() + self._timeout
                while remaining:
                    wait = deadline - asyncio.get_event_loop().time()
                    if wait <= 0:
                        break
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=wait)
                        msg = json.loads(raw)
                        ticker, yes_ask, no_ask = self._parse_message(msg)
                        if ticker and ticker in remaining and (yes_ask is not None or no_ask is not None):
                            results[ticker] = (yes_ask, no_ask)
                            remaining.discard(ticker)
                    except asyncio.TimeoutError:
                        break
                    except Exception as e:
                        logger.debug("kalshi_ws_recv_error", error=str(e))
                        break

        except Exception as e:
            logger.debug("kalshi_ws_connect_error", error=str(e))

        # Mark remaining tickers as None (will fall back to REST)
        for t in remaining:
            results.setdefault(t, None)
        return results

    async def fetch_books(
        self, tickers: list[str],
    ) -> dict[str, Optional[dict]]:
        """Subscribe to orderbook_delta, collect the FULL bid ladders per ticker.

        Returns dict[ticker, {"yes_bids": [(price, usd), ...],
                              "no_bids":  [(price, usd), ...]} | None].
        Ladders are ascending by price (best bid last), prices 0.0–1.0, sizes
        in dollars — the raw material for depth metrics (see
        ``book_depth_metrics``). Tickers with no snapshot inside the timeout
        map to None so the caller can fall back to REST.
        """
        try:
            import websockets.asyncio.client as ws_client
        except ImportError:
            logger.debug("kalshi_ws_import_failed", hint="pip install 'websockets>=12.0'")
            return {t: None for t in tickers}

        results: dict[str, Optional[dict]] = {}
        remaining = set(tickers)

        try:
            auth_headers = self._sign_fn("GET", "/trade-api/ws/v2")
            extra_headers = {}
            if auth_headers:
                extra_headers = {
                    "KALSHI-ACCESS-KEY": auth_headers.get("KALSHI-ACCESS-KEY", ""),
                    "KALSHI-ACCESS-SIGNATURE": auth_headers.get("KALSHI-ACCESS-SIGNATURE", ""),
                    "KALSHI-ACCESS-TIMESTAMP": auth_headers.get("KALSHI-ACCESS-TIMESTAMP", ""),
                }

            async with ws_client.connect(
                self._ws_url,
                open_timeout=5,
                additional_headers=extra_headers if extra_headers else None,
            ) as ws:
                self._ws = ws
                await ws.send(json.dumps({
                    "id": 1,
                    "cmd": "subscribe",
                    "params": {
                        "channels": ["orderbook_delta"],
                        "market_tickers": list(tickers),
                    },
                }))
                deadline = asyncio.get_event_loop().time() + self._timeout
                while remaining:
                    wait = deadline - asyncio.get_event_loop().time()
                    if wait <= 0:
                        break
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=wait)
                        msg = json.loads(raw)
                        ticker, yes_bids, no_bids = self._parse_book(msg)
                        if ticker and ticker in remaining and (yes_bids or no_bids):
                            results[ticker] = {"yes_bids": yes_bids, "no_bids": no_bids}
                            remaining.discard(ticker)
                    except asyncio.TimeoutError:
                        break
                    except Exception as e:
                        logger.debug("kalshi_ws_recv_error", error=str(e))
                        break

        except Exception as e:
            logger.debug("kalshi_ws_connect_error", error=str(e))

        for t in remaining:
            results.setdefault(t, None)
        return results

    async def _login(self, ws: Any) -> None:
        """Send Kalshi WS login message and wait for acknowledgement."""
        headers = self._sign_fn("GET", "/trade-api/ws/v2")
        timestamp = headers.get("KALSHI-ACCESS-TIMESTAMP", str(int(time.time() * 1000)))
        signature = headers.get("KALSHI-ACCESS-SIGNATURE", "")

        await ws.send(json.dumps({
            "id": 0,
            "cmd": "login",
            "params": {
                "key_id": self._key_id,
                "signature": signature,
                "timestamp": timestamp,
            },
        }))

        # Read messages until we see login ack (or a non-login message, which
        # means auth was skipped — some Kalshi envs allow unauthed orderbook reads)
        for _ in range(5):
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                msg = json.loads(raw)
                msg_type = msg.get("type", "")
                if msg_type in ("login_acknowledged", "authenticated"):
                    return
                if msg_type == "error":
                    logger.debug("kalshi_ws_login_error", msg=msg)
                    raise RuntimeError(f"WS login failed: {msg}")
                # Any other message (e.g. subscription ack) means auth was accepted
                return
            except asyncio.TimeoutError:
                break

    def _parse_message(
        self, msg: dict[str, Any],
    ) -> tuple[Optional[str], Optional[float], Optional[float]]:
        """Extract (ticker, yes_ask, no_ask) from a WS orderbook snapshot.

        WS v2 snapshot format:
          {"type": "orderbook_snapshot", "msg": {
            "market_ticker": "KXNBA...",
            "yes_dollars_fp": [["0.01", "1000.00"], ..., ["0.33", "5.00"]],
            "no_dollars_fp":  [["0.01", "2000.00"], ..., ["0.45", "5.00"]],
          }}

        Both ladders are BID ladders (buy orders), sorted ascending by price.
          - YES ask = 1 − best_no_bid  (highest entry in no_dollars_fp)
          - NO ask  = 1 − best_yes_bid (highest entry in yes_dollars_fp)

        Pulling both from the SAME snapshot preserves the bid/ask spread
        (yes_ask + no_ask − 1.0 = vig). Returning only yes_ask and forcing
        no_ask = 1 − yes_ask destroys this signal — the caller can no
        longer distinguish a real liquid book from an empty/stale one.
        """
        none = (None, None, None)
        ticker, yes_bids, no_bids = self._parse_book(msg)
        if not ticker:
            return none

        best_no_bid = no_bids[-1][0] if no_bids else None
        best_yes_bid = yes_bids[-1][0] if yes_bids else None

        yes_ask = (1.0 - best_no_bid) if best_no_bid is not None else None
        no_ask = (1.0 - best_yes_bid) if best_yes_bid is not None else None

        # Sanity-clamp to (0, 1) — anything outside is a malformed snapshot.
        if yes_ask is not None and not (0 < yes_ask < 1):
            yes_ask = None
        if no_ask is not None and not (0 < no_ask < 1):
            no_ask = None

        return ticker, yes_ask, no_ask

    def _parse_book(
        self, msg: dict[str, Any],
    ) -> tuple[Optional[str], list[tuple[float, float]], list[tuple[float, float]]]:
        """Extract (ticker, yes_bids, no_bids) ladders from a WS snapshot.

        Ladders come back as lists of (price, dollars) tuples, ascending by
        price (best bid last), exactly as Kalshi sends the ``*_dollars_fp``
        arrays. Malformed entries are skipped; a non-snapshot message returns
        (None, [], []).
        """
        empty: tuple[Optional[str], list, list] = (None, [], [])
        if msg.get("type", "") != "orderbook_snapshot":
            return empty

        body = msg.get("msg", msg)
        ticker = body.get("market_ticker") or msg.get("market_ticker")
        if not ticker:
            return empty

        def _ladder(entries) -> list[tuple[float, float]]:
            out: list[tuple[float, float]] = []
            for e in entries or []:
                try:
                    out.append((float(e[0]), float(e[1])))
                except (ValueError, TypeError, IndexError):
                    continue
            return out

        return (
            ticker,
            _ladder(body.get("yes_dollars_fp", [])),
            _ladder(body.get("no_dollars_fp", [])),
        )


# Max tickers per WS orderbook-snapshot session in get_market_books_batch —
# one session has a single snapshot-collection timeout, so oversized batches
# starve the tail into the REST fallback.
_WS_BOOK_CHUNK = 100


def book_depth_metrics(
    yes_bids: list[tuple[float, float]],
    no_bids: list[tuple[float, float]],
) -> dict:
    """Summarize a Kalshi bid-ladder pair into taker-perspective depth numbers.

    Both inputs are BID ladders ascending by price (best bid last), sizes in
    dollars. On Kalshi a YES taker crosses with resting NO bids, so:
      - yes_ask            = 1 − best NO bid  (price a YES buyer pays now)
      - yes_ask_depth_usd  = dollars resting at that best NO bid — the size a
                             YES taker can fill without moving the price
      - yes_bid / yes_bid_depth_usd = best resting YES bid and its size (what a
                             maker entry would join / a YES seller hits)
      - yes_book_usd / no_book_usd  = total dollars on each ladder (0.0 for an
                             empty ladder — the freshly-listed placeholder case)
    Prices outside (0, 1) mark a malformed level: that side's price AND depth
    are both None so a bad snapshot can't masquerade as a fillable quote.
    """
    best_yes = yes_bids[-1] if yes_bids else None
    best_no = no_bids[-1] if no_bids else None

    yes_ask = (1.0 - best_no[0]) if best_no else None
    if yes_ask is not None and not (0 < yes_ask < 1):
        yes_ask = None
    yes_bid = best_yes[0] if best_yes else None
    if yes_bid is not None and not (0 < yes_bid < 1):
        yes_bid = None

    return {
        "yes_ask": yes_ask,
        "yes_ask_depth_usd": best_no[1] if (best_no and yes_ask is not None) else None,
        "yes_bid": yes_bid,
        "yes_bid_depth_usd": best_yes[1] if (best_yes and yes_bid is not None) else None,
        "yes_book_usd": sum(e[1] for e in yes_bids) if yes_bids else 0.0,
        "no_book_usd": sum(e[1] for e in no_bids) if no_bids else 0.0,
    }


class KalshiClient(BaseAPIClient):
    """Client for Kalshi's trading API v2."""

    def __init__(self) -> None:
        settings = get_settings()
        super().__init__(
            base_url=settings.kalshi_base_url,
            concurrency=50,     # _KALSHI_RATE_LIMITER is the real throttle; inner semaphore must not block
            timeout=20.0,
            # Retries for Kalshi GETs live in KalshiClient._get (limiter-aware,
            # honors x-ratelimit-reset); these only govern BaseAPIClient._post.
            max_retries=_KALSHI_MAX_ATTEMPTS,
            retry_max_wait=30.0,
        )
        self._key_id = settings.kalshi_api_key_id
        self._private_key_path = settings.kalshi_private_key_path
        # Series prefixes whose /markets fetch failed in the last get_markets
        # call (markets dropped), and prefixes whose /events join failed
        # (markets kept, parsed without the event titles). Read by
        # KalshiOddsAgent so a partial fetch is visible in scan_sector_stats.
        self.last_failed_series: list[str] = []
        self.last_failed_events: list[str] = []

    def _load_private_key(self):
        """Load the RSA private key for request signing (parsed once per file).

        Cached by (path, mtime) at module level: parsing costs ~70 ms of CPU,
        and every Kalshi read is signed. A missing file is not cached, so a key
        added later is picked up.
        """
        try:
            from cryptography.hazmat.primitives import serialization

            key_path = Path(self._private_key_path)
            if not key_path.exists():
                return None
            cache_key = (str(key_path), key_path.stat().st_mtime_ns)
            cached = _PRIVATE_KEY_CACHE.get(cache_key)
            if cached is not None:
                return cached
            with open(key_path, "rb") as f:
                key = serialization.load_pem_private_key(f.read(), password=None)
            _PRIVATE_KEY_CACHE[cache_key] = key
            return key
        except Exception as e:
            logger.warning("kalshi_key_load_failed", error=str(e))
            return None

    async def _get(
        self,
        path: str,
        params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Signed, rate-limited GET with Kalshi-aware retries.

        - Every attempt (retries included) takes a _KALSHI_RATE_LIMITER token.
          The base client's tenacity retries did not, so a 429 burst turned
          into a retry storm well above the limiter rate (16-23 req/s observed).
        - The request is signed when key material is configured. Signed reads
          get the account's rate limit instead of the anonymous per-IP bucket
          (2026-11-20: 59% of unsigned scan reads were 429s). Without key
          material the request goes out unsigned, as before.
        - A 429 waits for Kalshi's ``x-ratelimit-reset`` (seconds, capped at
          _KALSHI_429_MAX_WAIT_S). 5xx and transport errors back off
          exponentially. Other HTTP errors raise immediately.
        """
        from urllib.parse import urlsplit

        if self._client is None:
            raise RuntimeError("Client not initialised — use async context manager")
        # The signature covers the full URL path, never the query string.
        signed_path = urlsplit(self.base_url).path + path
        last_exc: Optional[BaseException] = None
        for attempt in range(_KALSHI_MAX_ATTEMPTS):
            await _KALSHI_RATE_LIMITER.acquire()
            headers = self._sign_request("GET", signed_path)
            try:
                logger.debug("http_get", path=path, params=params, signed=bool(headers))
                response = await self._client.get(path, params=params, headers=headers or None)
                response.raise_for_status()
                self._last_response_headers = dict(response.headers)
                return response.json()
            except httpx.HTTPStatusError as e:
                last_exc = e
                status = e.response.status_code
                if status == 429:
                    wait = _ratelimit_reset_seconds(e.response.headers)
                elif status in (500, 502, 503, 504):
                    wait = min(2.0 ** attempt, 8.0)
                else:
                    raise
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last_exc = e
                wait = min(2.0 ** attempt, 8.0)
            if attempt + 1 < _KALSHI_MAX_ATTEMPTS:
                await asyncio.sleep(wait)
        assert last_exc is not None
        raise last_exc

    def _sign_request(self, method: str, path: str) -> dict[str, str]:
        """Generate Kalshi RSA signature headers ({} without key material)."""
        if not self._key_id:
            return {}
        private_key = self._load_private_key()
        if not private_key:
            return {}

        try:
            from cryptography.hazmat.primitives.asymmetric import padding
            from cryptography.hazmat.primitives import hashes

            timestamp_ms = str(int(time.time() * 1000))
            message = f"{timestamp_ms}{method}{path}"
            signature = private_key.sign(
                message.encode("utf-8"),
                padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()),
                    salt_length=padding.PSS.DIGEST_LENGTH,
                ),
                hashes.SHA256(),
            )
            return {
                "KALSHI-ACCESS-KEY": self._key_id,
                "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
                "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
            }
        except Exception as e:
            logger.warning("kalshi_sign_failed", error=str(e))
            return {}

    async def get_balance(self) -> Optional[float]:
        """TOTAL account wealth in DOLLARS (Kelly bankroll base), or None.

        ``GET /portfolio/balance`` (RSA-PSS signed). Returns total equity =
        ``(balance + portfolio_value) / 100`` where ``balance`` is available
        cash and ``portfolio_value`` is the mark-to-market value of open
        positions — both in integer cents. Total wealth (cash + positions) is
        the theoretically correct Kelly base: placing a fairly-priced bet moves
        cash into a position of equal value, so the bankroll stays ~constant
        instead of shrinking with each bet (which cash-only would do).

        Returns None when no key material is configured, the key lacks
        portfolio scope, or the call fails — the caller falls back to a manual
        bankroll rather than sizing real money against a guess (never
        fail-open).
        """
        data = await self._get_portfolio_balance_data()
        if data is None:
            return None
        cash_cents = data.get("balance")
        if cash_cents is None:
            return None
        positions_cents = data.get("portfolio_value") or 0
        try:
            return round((float(cash_cents) + float(positions_cents)) / 100.0, 2)
        except (TypeError, ValueError):
            return None

    async def _get_portfolio_balance_data(self) -> Optional[dict]:
        """Signed ``GET /portfolio/balance`` → raw payload dict, or None.

        Shared by :meth:`get_balance` (total wealth) and
        :meth:`get_cash_balance` (deployable cash) so the RSA-PSS signing and
        the fail-soft error handling live in one place. Returns None on
        no-credentials / network error (never fail-open).
        """
        from urllib.parse import urlsplit

        # Signed path must include the base_url path prefix (/trade-api/v2);
        # httpx re-adds it to the request URL from base_url, so the relative
        # request path stays "/portfolio/balance".
        signed_path = urlsplit(self.base_url).path + "/portfolio/balance"
        headers = self._sign_request("GET", signed_path)
        if not headers:
            return None
        if self._client is None:
            raise RuntimeError("Client not initialised — use async context manager")
        try:
            await _KALSHI_RATE_LIMITER.acquire()
            resp = await self._client.get("/portfolio/balance", headers=headers)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.warning("kalshi_balance_fetch_failed", error=str(e))
            return None

    async def get_orders(
        self,
        *,
        status: Optional[str] = None,
        ticker: Optional[str] = None,
        min_ts: Optional[int] = None,
        max_pages: int = 50,
    ) -> Optional[list[dict]]:
        """The account's own orders via signed ``GET /portfolio/orders``, or None.

        READ-ONLY. Pages through ``cursor`` (limit 200 per page, at most
        ``max_pages`` pages) and returns the raw order dicts. ``status`` is
        ``resting`` / ``canceled`` / ``executed``; ``min_ts`` is a unix-seconds
        lower bound on order creation. Fail-soft like :meth:`get_balance`: None
        when no key material is configured or a request fails, never a partial
        list presented as complete.
        """
        from urllib.parse import urlsplit

        if self._client is None:
            raise RuntimeError("Client not initialised — use async context manager")
        # The signature covers the path only — never the query string.
        signed_path = urlsplit(self.base_url).path + "/portfolio/orders"
        out: list[dict] = []
        cursor: Optional[str] = None
        for _ in range(max_pages):
            headers = self._sign_request("GET", signed_path)
            if not headers:
                return None
            params: dict[str, Any] = {"limit": 200}
            if status:
                params["status"] = status
            if ticker:
                params["ticker"] = ticker
            if min_ts is not None:
                params["min_ts"] = int(min_ts)
            if cursor:
                params["cursor"] = cursor
            try:
                await _KALSHI_RATE_LIMITER.acquire()
                resp = await self._client.get(
                    "/portfolio/orders", headers=headers, params=params
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                logger.warning("kalshi_orders_fetch_failed", error=str(e))
                return None
            out.extend(data.get("orders") or [])
            cursor = data.get("cursor") or None
            if not cursor:
                return out
        logger.warning("kalshi_orders_max_pages_reached", pages=max_pages)
        return None

    async def get_cash_balance(self) -> Optional[float]:
        """DEPLOYABLE CASH in DOLLARS (per-venue fundability cap base), or None.

        ``GET /portfolio/balance`` → ``balance / 100`` — the available-cash
        field ONLY, EXCLUDING ``portfolio_value`` (open-position value). A new
        bet is funded from cash, not from the mark-to-market value of open
        positions, so the per-venue cash cap sizes against this figure. This is
        distinct from :meth:`get_balance` (total wealth = cash + positions),
        which is the Kelly base. Fail-soft: None on no-credentials / error.
        """
        data = await self._get_portfolio_balance_data()
        if data is None:
            return None
        cash_cents = data.get("balance")
        if cash_cents is None:
            return None
        try:
            return round(float(cash_cents) / 100.0, 2)
        except (TypeError, ValueError):
            return None

    async def _get_all_pages(
        self,
        path: str,
        params: dict[str, Any],
        list_key: str,
    ) -> list[dict[str, Any]]:
        """GET a cursor-paginated Kalshi collection endpoint in full.

        Kalshi's /markets and /events return at most one page per call and
        expose a `cursor` for the next page; a large `limit` does NOT widen
        the page. A single GET therefore silently truncates any series with
        more than one page of results. Follow the cursor until it is empty
        (or a page is empty), capped at _MAX_KALSHI_PAGES as a runaway guard.
        Each page takes its own rate-limiter token inside ``_get``.
        """
        items: list[dict[str, Any]] = []
        cursor: Optional[str] = None
        for _ in range(_MAX_KALSHI_PAGES):
            page_params = dict(params)
            if cursor:
                page_params["cursor"] = cursor
            data = await self._get(path, params=page_params)
            batch = data.get(list_key, []) or []
            items.extend(batch)
            cursor = data.get("cursor")
            if not cursor or not batch:
                break
        return items

    async def get_markets(
        self,
        sector: str,
        status: str = "open",
        limit: int = _KALSHI_MARKETS_PAGE_LIMIT,
        skip_market_types: Optional[frozenset[MarketType]] = None,
    ) -> list[PredictionMarket]:
        """Fetch active markets for a given sector.

        ``limit`` is the /markets PAGE size; every page is fetched (see
        _get_all_pages). ``skip_market_types`` drops whole series whose ticker
        suffix names one of those types (``*SPREAD`` -> spread, ``*TOTAL`` ->
        total, ``*GAME`` -> moneyline) BEFORE any request is sent. The scanner
        passes a sector's ``disabled`` market types here: those rows are dropped
        before persistence anyway (NCAAF spread+total ladders were 93% of its
        4,808 markets on 2026-11-20). Series with no known suffix are always
        fetched. Callers that archive ladders (watch-listings) pass nothing.

        After the call, ``last_failed_series`` lists prefixes whose markets
        were dropped by a fetch error, and ``last_failed_events`` lists
        prefixes whose /events join failed (markets kept).
        """
        cfg = get_settings()
        skip = frozenset(skip_market_types or ())
        cache_key = f"kalshi_{sector}_{status}"
        if skip:
            cache_key += "_skip-" + "-".join(sorted(mt.value for mt in skip))
        self.last_failed_series = []
        self.last_failed_events = []

        def _not_skipped(markets: list[PredictionMarket]) -> list[PredictionMarket]:
            if not skip:
                return markets
            return [
                m for m in markets
                if _series_market_type(m.ticker or "") not in skip
            ]

        # Offline mode: always use cache (stale is fine). A skip-filtered scan
        # falls back to the unfiltered entry, filtered the same way.
        if cfg.offline_mode:
            raw = cache_get_offline(cache_key)
            if not raw and skip:
                raw = cache_get_offline(f"kalshi_{sector}_{status}")
            return _not_skipped([PredictionMarket.model_validate(r) for r in raw])

        # Dev cache: skip API if fresh cached data exists
        if cfg.cache_ttl_secs > 0:
            raw = cache_get(cache_key, cfg.cache_ttl_secs)
            if raw is not None:
                return [PredictionMarket.model_validate(r) for r in raw]

        series_prefixes = [
            p for p in SECTOR_SERIES_MAP.get(sector.lower(), [])
            if _series_market_type(p) not in skip
        ] if skip else SECTOR_SERIES_MAP.get(sector.lower(), [])
        is_prop_sector = sector.lower().endswith("_props")

        # Tennis only: also fetch parent events to get product_metadata.competition,
        # which is the primary signal for TennisModelAgent surface detection.
        # Non-tennis sectors skip this — no behavior change, no extra latency.
        # Tennis needs the event join for the "{Name} wins" titles; soccer
        # needs it because ticker team codes are a per-league namespace that
        # goes stale every promotion/qualification cycle and collides across
        # series (LEV = Leverkusen in KXBUNDESLIGAGAME, Levante in
        # KXLALIGAGAME). The event title "Home vs Away" carries both clubs
        # by name (2026-09-04 audit: 57 of 190 open soccer games unmatched).
        # UFC took the tennis title break in 2026-08 ("{Name} wins"); its
        # fighters come from sibling yes_sub_titles + the event sub_title
        # (see _ufc_event_fighters). Esports (lol/cs2) took the same break;
        # its teams come from the same sibling join (_esports_event_teams).
        fetch_events = sector.lower() in _EVENT_TITLE_SECTORS
        is_ufc = sector.lower() == "ufc"
        is_esports = sector.lower() in _ESPORTS_TITLE_SECTORS

        async def _fetch_prefix(prefix: str) -> list[PredictionMarket]:
            try:
                base_params = {"status": status, "series_ticker": prefix, "limit": limit}
                # Follow the cursor to fetch EVERY page — a single call only
                # returns Kalshi's first page, which drops overflow markets
                # for high-volume series (see _MAX_KALSHI_PAGES above).
                markets_task = self._get_all_pages("/markets", base_params, "markets")
                if fetch_events:
                    # Kalshi's /events endpoint caps `limit` at 200 (201+ →
                    # 400 Bad Request), unlike /markets which allows up to 1000.
                    # Cap it independently so a larger markets `limit` can't 400
                    # the events call. Both are cursor-paginated, so page through
                    # each. Keep events NON-FATAL: an events failure must not
                    # wipe the markets — it only costs surface detection and
                    # (for the short "{Name} wins" titles) the matchup join,
                    # both of which degrade to the title parse.
                    event_params = {
                        "status": status,
                        "series_ticker": prefix,
                        "limit": min(limit, _KALSHI_EVENTS_PAGE_LIMIT),
                    }
                    events_task = self._get_all_pages("/events", event_params, "events")
                    market_rows, event_rows = await asyncio.gather(
                        markets_task, events_task, return_exceptions=True,
                    )
                    if isinstance(market_rows, BaseException):
                        raise market_rows  # markets are essential — fail the prefix
                    if isinstance(event_rows, BaseException):
                        logger.warning(
                            "kalshi_events_fetch_failed",
                            prefix=prefix, error=str(event_rows),
                        )
                        self.last_failed_events.append(prefix)
                        event_rows = None
                else:
                    market_rows = await markets_task
                    event_rows = None

                # Build event_ticker → competition / matchup-title dicts for
                # tennis joins. The competition drives surface detection; the
                # event title ("A vs B") carries BOTH competitors, which the
                # short "{Name} wins" market titles (Kalshi changed the tennis
                # format 2026-08) no longer do.
                competitions: Optional[dict[str, str]] = None
                event_titles: Optional[dict[str, str]] = None
                event_codes: Optional[dict[str, tuple[str, str]]] = None
                if event_rows is not None:
                    competitions = {}
                    event_titles = {}
                    event_codes = {}
                    for ev in event_rows:
                        et = ev.get("event_ticker")
                        if not et:
                            continue
                        pm = ev.get("product_metadata") or {}
                        comp = pm.get("competition")
                        if comp:
                            competitions[et] = comp
                        ev_title = ev.get("title")
                        if ev_title:
                            event_titles[et] = ev_title
                        # Soccer event sub_title is "RBB vs RMA (Sep 4)" — the
                        # per-event code pair in HOME-AWAY order, which the
                        # ticker split can't recover for a TIE outcome on
                        # variable-width codes (NYCNYRB).
                        codes = _EVENT_SUBTITLE_CODES_RE.match(ev.get("sub_title") or "")
                        if codes:
                            event_codes[et] = (codes.group(1).lower(), codes.group(2).lower())

                # UFC: both fighters per event from the sibling markets'
                # yes_sub_title (+ event sub_title fallback). Built from the
                # market rows too, so it survives an /events failure.
                event_fighters = (
                    _ufc_event_fighters(market_rows, event_rows) if is_ufc else None
                )
                # Esports: both teams per event, by full name, the same way.
                event_teams = (
                    _esports_event_teams(market_rows, event_rows) if is_esports else None
                )

                parsed = []
                for m in market_rows:
                    if is_prop_sector:
                        stat_type = _PROP_SERIES_TO_STAT.get(prefix.upper(), "unknown")
                        p = self._parse_prop_market(m, sector, stat_type)
                    else:
                        p = self._parse_market(
                            m, sector,
                            competitions=competitions,
                            event_titles=event_titles,
                            event_codes=event_codes,
                            event_fighters=event_fighters,
                            event_teams=event_teams,
                        )
                    if p:
                        parsed.append(p)
                return parsed
            except Exception as e:
                err = str(e) or repr(e) or type(e).__name__
                logger.warning("kalshi_fetch_failed", prefix=prefix, error=err)
                self.last_failed_series.append(prefix)
                return []

        results = await asyncio.gather(*(_fetch_prefix(p) for p in series_prefixes))
        all_markets: list[PredictionMarket] = [m for batch in results for m in batch]

        # WebSocket price refresh: only for small batches (e.g. verify).
        # For large scans (>50 markets), REST prices are fresh enough —
        # WS subscribe + snapshot for 200+ tickers takes 8s+ and dominates scan time.
        if cfg.kalshi_ws_enabled and all_markets and len(all_markets) <= 50:
            tickers = [m.ticker for m in all_markets if m.ticker]
            if tickers:
                try:
                    async with self._ws_client() as ws:
                        ws_quotes = await ws.fetch_quotes(tickers)
                    refreshed = 0
                    for m in all_markets:
                        quote = ws_quotes.get(m.ticker)
                        if quote is None:
                            continue
                        ws_yes_ask, ws_no_ask = quote
                        # Update yes_price ONLY if we got a real yes_ask.
                        # Same for no_price. Don't synthesize one from the
                        # other — that destroys the bid/ask spread, which
                        # downstream uses (via spread_pct) as the empty-
                        # orderbook signal.
                        if ws_yes_ask is not None and 0 < ws_yes_ask < 1:
                            m.yes_price = ws_yes_ask
                            refreshed += 1
                        if ws_no_ask is not None and 0 < ws_no_ask < 1:
                            m.no_price = ws_no_ask
                    if refreshed:
                        logger.debug("kalshi_ws_refresh", refreshed=refreshed, total=len(tickers))
                except Exception as e:
                    logger.debug("kalshi_ws_refresh_failed", error=str(e))

        # Write to dev cache if enabled
        if cfg.cache_ttl_secs > 0 and all_markets:
            cache_set(cache_key, [m.model_dump(mode="json") for m in all_markets])

        return all_markets

    def _ws_client(self) -> "KalshiWSClient":
        """Create a KalshiWSClient bound to this client's auth credentials."""
        settings = get_settings()
        return KalshiWSClient(
            sign_fn=self._sign_request,
            key_id=self._key_id,
            ws_url=settings.kalshi_ws_url,
            snapshot_timeout=settings.kalshi_ws_snapshot_timeout,
        )

    async def get_market_asks_batch(
        self,
        tickers: list[str],
    ) -> dict[str, Optional[float]]:
        """Fetch YES ask prices for multiple tickers in one WebSocket session.

        Opens a single WS connection, subscribes to all tickers at once, and
        collects orderbook snapshots. Any ticker that doesn't receive a snapshot
        within the timeout falls back to individual REST orderbook calls.

        Args:
            tickers: Ticker strings (with or without "kalshi:" prefix).
        Returns:
            Dict mapping each input ticker to its YES ask (0.0–1.0) or None.
        """
        settings = get_settings()
        # Normalise tickers (strip source prefix) while keeping original keys
        api_tickers = {t: (t.split(":", 1)[-1] if ":" in t else t) for t in tickers}

        results: dict[str, Optional[float]] = {}

        if settings.kalshi_ws_enabled:
            async with self._ws_client() as ws:
                ws_results = await ws.fetch_asks(list(api_tickers.values()))

            # Map api_ticker results back to original ticker keys
            for orig, api in api_tickers.items():
                if ws_results.get(api) is not None:
                    results[orig] = ws_results[api]

        # REST fallback for any ticker not resolved by WS
        missing = [t for t in tickers if t not in results]
        if missing:
            rest_asks = await asyncio.gather(
                *(self.get_market_ask(t) for t in missing),
                return_exceptions=True,
            )
            for t, ask in zip(missing, rest_asks):
                results[t] = ask if not isinstance(ask, Exception) else None

        return results

    async def get_market_quotes_batch(
        self,
        tickers: list[str],
    ) -> dict[str, tuple[Optional[float], Optional[float]]]:
        """(YES ask, NO ask) per ticker, both from the same book snapshot.

        Same WS-first / REST-fallback shape as ``get_market_asks_batch``, but
        keeps the NO ladder: near-tip close snapshots need the NO ask so a
        NO-side bet's CLV compares ask to ask (``1 − YES ask`` is the NO bid).
        The REST fallback only recovers the YES ask (NO = None → the archive
        derives it), so a WS outage degrades to the old behavior, never worse.
        """
        settings = get_settings()
        api_tickers = {t: (t.split(":", 1)[-1] if ":" in t else t) for t in tickers}
        results: dict[str, tuple[Optional[float], Optional[float]]] = {}

        if settings.kalshi_ws_enabled:
            try:
                async with self._ws_client() as ws:
                    ws_quotes = await ws.fetch_quotes(list(api_tickers.values()))
            except Exception as e:  # noqa: BLE001 — never kill the sweep
                logger.debug("kalshi_ws_quotes_failed", error=str(e))
                ws_quotes = {}
            for orig, api in api_tickers.items():
                q = ws_quotes.get(api)
                if q is not None and q[0] is not None:
                    results[orig] = q

        missing = [t for t in tickers if t not in results]
        if missing:
            rest_asks = await asyncio.gather(
                *(self.get_market_ask(t) for t in missing),
                return_exceptions=True,
            )
            for t, ask in zip(missing, rest_asks):
                results[t] = (ask if not isinstance(ask, Exception) else None, None)

        return results

    async def get_market_books_batch(
        self,
        tickers: list[str],
    ) -> dict[str, Optional[dict]]:
        """Fetch order-book DEPTH metrics for multiple tickers.

        Same WS-first / REST-fallback shape as ``get_market_asks_batch``, but
        instead of collapsing the book to the best ask it returns
        ``book_depth_metrics`` per ticker (yes_ask, yes_ask_depth_usd, yes_bid,
        yes_bid_depth_usd, yes_book_usd, no_book_usd) plus a ``source`` key
        ('ws' | 'rest'). This is what makes a quote distinguishable from a
        MARKET: a freshly-listed WNBA spread rung shows an MM placeholder ask
        with ~$0 behind it — depth is the fillability signal the listing-window
        watcher archives.

        Args:
            tickers: Ticker strings (with or without "kalshi:" prefix).
        Returns:
            Dict mapping each input ticker to its metrics dict, or None when
            neither WS nor REST produced a book.
        """
        settings = get_settings()
        api_tickers = {t: (t.split(":", 1)[-1] if ":" in t else t) for t in tickers}

        results: dict[str, Optional[dict]] = {}

        if settings.kalshi_ws_enabled:
            # Chunk the WS subscription: one session must collect every
            # snapshot inside its ~5s timeout, and a multi-sector sweep can
            # carry hundreds of tickers — an oversized batch silently drops the
            # tail to the (much slower) REST fallback.
            books: dict[str, Optional[dict]] = {}
            api_list = list(api_tickers.values())
            for i in range(0, len(api_list), _WS_BOOK_CHUNK):
                chunk = api_list[i:i + _WS_BOOK_CHUNK]
                try:
                    async with self._ws_client() as ws:
                        books.update(await ws.fetch_books(chunk))
                except Exception as e:  # noqa: BLE001 — WS failure must not kill the sweep
                    logger.debug("kalshi_ws_books_failed", error=str(e))
            for orig, api in api_tickers.items():
                book = books.get(api)
                if book is not None:
                    metrics = book_depth_metrics(book["yes_bids"], book["no_bids"])
                    metrics["source"] = "ws"
                    results[orig] = metrics

        missing = [t for t in tickers if t not in results]
        if missing:
            rest_books = await asyncio.gather(
                *(self._rest_book_metrics(t) for t in missing),
                return_exceptions=True,
            )
            for t, m in zip(missing, rest_books):
                results[t] = m if not isinstance(m, Exception) else None

        return results

    async def _rest_book_metrics(self, ticker: str) -> Optional[dict]:
        """REST fallback for one ticker's depth metrics (see get_market_books_batch).

        Prefers the ``*_dollars`` ladders (sizes already in dollars); falls back
        to the legacy cent-price/contract-count ladders, converting size to
        dollars as contracts × price.
        """
        api_ticker = ticker.split(":", 1)[-1] if ":" in ticker else ticker
        try:
            ob_data = await self._get(f"/markets/{api_ticker}/orderbook")
        except Exception as e:
            logger.debug("kalshi_orderbook_depth_failed", ticker=api_ticker, error=str(e))
            return None

        ob = ob_data.get("orderbook_fp", ob_data.get("orderbook", {})) or {}

        def _ladder(dollars_key: str, cents_key: str) -> list[tuple[float, float]]:
            out: list[tuple[float, float]] = []
            entries = ob.get(dollars_key)
            if entries:
                for e in entries:
                    try:
                        out.append((float(e[0]), float(e[1])))
                    except (ValueError, TypeError, IndexError):
                        continue
                return out
            for e in ob.get(cents_key) or []:
                try:
                    price = float(e[0]) / 100.0
                    out.append((price, float(e[1]) * price))
                except (ValueError, TypeError, IndexError):
                    continue
            return out

        yes_bids = _ladder("yes_dollars", "yes")
        no_bids = _ladder("no_dollars", "no")
        if not yes_bids and not no_bids:
            return None
        metrics = book_depth_metrics(yes_bids, no_bids)
        metrics["source"] = "rest"
        return metrics

    async def get_market_ask(self, ticker: str) -> Optional[float]:
        """Fetch the current YES ask price for a single market.

        Fast path: WebSocket real-time orderbook snapshot.
        Fallback: REST orderbook endpoint → market snapshot.

        Returns YES ask (0.0–1.0), or None if settled / unavailable.
        """
        api_ticker = ticker.split(":", 1)[-1] if ":" in ticker else ticker
        settings = get_settings()

        # Fast path: WebSocket (sub-second real-time price)
        if settings.kalshi_ws_enabled:
            try:
                async with self._ws_client() as ws:
                    ws_results = await ws.fetch_asks([api_ticker])
                    ws_price = ws_results.get(api_ticker)
                    if ws_price is not None:
                        return ws_price
            except Exception as e:
                logger.debug("kalshi_ws_ask_failed", ticker=api_ticker, error=str(e))

        # Fallback: check settlement status + REST orderbook
        try:
            data = await self._get(f"/markets/{api_ticker}")
            market = data.get("market", {})
            if market.get("result") in ("yes", "no"):
                return None  # settled
            if market.get("yes_ask_dollars") is not None:
                snapshot_ask = float(market.get("yes_ask_dollars") or 0)
            else:
                snapshot_ask = (market.get("yes_ask") or 0) / 100.0
        except Exception as e:
            logger.warning("kalshi_get_market_ask_failed", ticker=ticker, error=str(e))
            return None

        try:
            ob_data = await self._get(f"/markets/{api_ticker}/orderbook")
            ob = ob_data.get("orderbook_fp", ob_data.get("orderbook", {}))
            no_entries = ob.get("no_dollars", ob.get("no", []))
            if no_entries:
                last = no_entries[-1]
                best_no_bid = float(last[0]) if isinstance(last, (list, tuple)) else float(last.get("price", 0))
                yes_ask = 1.0 - best_no_bid
                if 0 < yes_ask < 1:
                    return yes_ask
        except Exception as e:
            logger.debug("kalshi_orderbook_failed", ticker=api_ticker, error=str(e))

        return snapshot_ask if snapshot_ask > 0 else None

    async def get_market_price(self, ticker: str) -> Optional[float]:
        """
        Fetch the current YES price for a single market by ticker.

        Unlike get_markets(), this returns 0.0 and 1.0 for settled markets so
        the resolver can detect finalized outcomes.

        Returns:
            YES price 0.0–1.0, or None on error.
        """
        api_ticker = ticker.split(":", 1)[-1] if ":" in ticker else ticker
        try:
            data = await self._get(f"/markets/{api_ticker}")
            market = data.get("market", {})
            result = market.get("result", "")
            # Kalshi settled markets: result="yes" or result="no"
            if result == "yes":
                return 1.0
            if result == "no":
                return 0.0
            # Still open — use mid-price. Kalshi now returns only the
            # *_dollars decimals; the legacy integer-cent fields are gone (and
            # cannot carry sub-cent ticks), so prefer the decimals.
            if market.get("yes_bid_dollars") is not None or market.get("yes_ask_dollars") is not None:
                yes_bid = float(market.get("yes_bid_dollars") or 0)
                yes_ask = float(market.get("yes_ask_dollars") or 0)
            else:
                yes_bid = (market.get("yes_bid") or 0) / 100.0
                yes_ask = (market.get("yes_ask") or 0) / 100.0
            if yes_ask > 0:
                return (yes_bid + yes_ask) / 2.0
            return yes_bid if yes_bid > 0 else None
        except Exception as e:
            logger.warning("kalshi_get_market_failed", ticker=ticker, error=str(e))
            return None

    async def get_market_settlement(self, ticker: str, settled_only: bool = False) -> Optional[str]:
        """Classify a market's settlement for outcome resolution.

        Like :meth:`get_market_price` but returns a discrete verdict instead of
        a price, and recognizes Kalshi *scalar* settlements — when a match is
        cancelled / walkover / withdrawal before a ball is played, Kalshi
        finalizes the binary market to a fair refund price (``result="scalar"``)
        rather than resolving Yes/No. Those have no binary outcome and must be
        voided, not scored.

        ``settled_only`` ignores the open-market price rule below. A market that
        is still open days after its listed date is usually a postponed game, so
        a 0.99 price there is a heavy favourite, not a result.

        Returns:
            "yes"  — settled YES (or open but ≥0.99, effectively decided)
            "no"   — settled NO  (or open but ≤0.01 with a real price)
            "void" — finalized without a Yes/No result (scalar fair-price refund)
            None   — still open with no decisive price, or fetch error
        """
        api_ticker = ticker.split(":", 1)[-1] if ":" in ticker else ticker
        try:
            data = await self._get(f"/markets/{api_ticker}")
            market = data.get("market", {})
            result = market.get("result", "")
            if result == "yes":
                return "yes"
            if result == "no":
                return "no"
            # Finalized but not Yes/No → scalar fair-price refund (cancelled
            # match / walkover / withdrawal before play). No binary outcome.
            if result == "scalar" or market.get("status") == "finalized":
                return "void"
            if settled_only:
                return None
            # Still open — use mid-price to catch effectively-decided markets.
            # Prefer the new _dollars decimals; fall back to legacy cents.
            if market.get("yes_bid_dollars") is not None:
                yes_bid = float(market.get("yes_bid_dollars") or 0)
                yes_ask = float(market.get("yes_ask_dollars") or 0)
            else:
                yes_bid = (market.get("yes_bid") or 0) / 100.0
                yes_ask = (market.get("yes_ask") or 0) / 100.0
            mid = (yes_bid + yes_ask) / 2.0 if yes_ask > 0 else yes_bid
            if mid >= 0.99:
                return "yes"
            if 0 < mid <= 0.01:
                return "no"
            return None
        except Exception as e:
            logger.warning("kalshi_get_settlement_failed", ticker=ticker, error=str(e))
            return None

    async def get_market_candlesticks(
        self,
        series_ticker: str,
        ticker: str,
        start_ts: int,
        end_ts: int,
        period_interval: int = 60,
        include_latest_before_start: bool = False,
    ) -> list[dict]:
        """Fetch OHLC bid/ask candlesticks for one market (public, unauthenticated).

        Kalshi keeps candle history for settled markets, so this works as a
        historical backfill source — the only per-minute/hourly price record
        Kalshi exposes after the fact.

        Args:
            series_ticker: series prefix, e.g. "KXWNBASPREAD" (path component,
                distinct from the market ticker).
            ticker: full market ticker; ``kalshi:`` prefix and ``:no`` suffix
                are stripped like every other single-market method here.
            start_ts / end_ts: unix seconds; candles whose period END falls in
                [start_ts, end_ts] are returned.
            period_interval: candle width in minutes — Kalshi accepts 1, 60, 1440.
            include_latest_before_start: prepend the last candle ending before
                start_ts (useful to seed a price at window open).

        Returns:
            List of normalized dicts sorted by end_ts ascending:
            ``{"end_ts", "yes_bid_close", "yes_ask_close", "price_close",
            "volume", "open_interest"}`` — prices 0.0–1.0 floats or None.
            Empty list on error or no data.
        """
        api_ticker = ticker.split(":", 1)[-1] if ":" in ticker else ticker
        if api_ticker.endswith(":no"):
            api_ticker = api_ticker[: -len(":no")]
        params: dict[str, Any] = {
            "start_ts": start_ts,
            "end_ts": end_ts,
            "period_interval": period_interval,
        }
        if include_latest_before_start:
            params["include_latest_before_start"] = "true"
        try:
            data = await self._get(
                f"/series/{series_ticker}/markets/{api_ticker}/candlesticks",
                params=params,
            )
        except Exception as e:
            logger.warning("kalshi_candlesticks_failed", ticker=api_ticker, error=str(e))
            return []

        def _close(struct: Optional[dict]) -> Optional[float]:
            # _dollars values are fixed-point strings; legacy fields are cents.
            if not struct:
                return None
            if struct.get("close_dollars") is not None:
                try:
                    return float(struct["close_dollars"])
                except (ValueError, TypeError):
                    return None
            if struct.get("close") is not None:
                try:
                    return float(struct["close"]) / 100.0
                except (ValueError, TypeError):
                    return None
            return None

        out: list[dict] = []
        for c in data.get("candlesticks") or []:
            end = c.get("end_period_ts")
            if end is None:
                continue
            out.append({
                "end_ts": int(end),
                "yes_bid_close": _close(c.get("yes_bid")),
                "yes_ask_close": _close(c.get("yes_ask")),
                "price_close": _close(c.get("price")),
                "volume": float(c.get("volume_fp") or c.get("volume") or 0),
                "open_interest": float(c.get("open_interest_fp") or c.get("open_interest") or 0),
            })
        out.sort(key=lambda c: c["end_ts"])
        return out

    def _parse_market(
        self,
        raw: dict[str, Any],
        sector: str,
        competitions: Optional[dict[str, str]] = None,
        event_titles: Optional[dict[str, str]] = None,
        event_codes: Optional[dict[str, tuple[str, str]]] = None,
        event_fighters: Optional[dict[str, tuple[str, str]]] = None,
        event_teams: Optional[dict[str, tuple[str, str]]] = None,
    ) -> Optional[PredictionMarket]:
        """Parse a raw Kalshi market dict into a PredictionMarket.

        The API uses '_dollars' suffix fields (values already in 0.0–1.0 decimal
        form) with '_fp' suffix for volume/open_interest counts.  Falls back to
        legacy integer cent fields ('yes_bid', 'yes_ask') if present.

        If ``competitions`` is provided (tennis only), the market's
        ``event_ticker`` is looked up in the dict to populate
        ``PredictionMarket.competition`` (e.g. "ATP Munich").

        If ``event_titles`` is provided (tennis only), the market's
        ``event_ticker`` is looked up to recover the "A vs B" matchup — the
        short "{Name} wins" market titles no longer carry the opponent.

        If ``event_fighters`` is provided (UFC only; built by
        ``_ufc_event_fighters``), the market's ``event_ticker`` is looked up
        to recover the (away, home) fighters for the same reason.

        If ``event_teams`` is provided (lol/cs2 only; built by
        ``_esports_event_teams``), it recovers the (away, home) teams by full
        name the same way.
        """
        try:
            ticker = raw.get("ticker", "")

            # New API: _dollars fields are already 0.0–1.0 decimals
            if raw.get("yes_bid_dollars") is not None:
                yes_bid = float(raw.get("yes_bid_dollars") or 0)
                yes_ask = float(raw.get("yes_ask_dollars") or 0)
                no_bid = float(raw.get("no_bid_dollars") or 0)
                no_ask = float(raw.get("no_ask_dollars") or 0)
                volume = float(raw.get("volume_fp") or raw.get("volume_24h_fp") or 0)
                open_interest = float(raw.get("open_interest_fp") or 0)
            else:
                # Legacy API: integer cents → divide by 100
                yes_bid = (raw.get("yes_bid") or 0) / 100.0
                yes_ask = (raw.get("yes_ask") or 0) / 100.0
                no_bid = (raw.get("no_bid") or 0) / 100.0
                no_ask = (raw.get("no_ask") or 0) / 100.0
                volume = float(raw.get("volume") or 0)
                open_interest = float(raw.get("open_interest") or 0)

            # Use ask price (what you pay to buy YES/NO immediately at market).
            # Mid-price would understate cost, inflating apparent EV.
            yes_price = yes_ask if yes_ask > 0 else yes_bid
            no_price = no_ask if no_ask > 0 else no_bid

            # Fallback: use last_price_dollars if mid not available
            if yes_price <= 0 and raw.get("last_price_dollars"):
                yes_price = float(raw["last_price_dollars"])
                no_price = 1.0 - yes_price

            if yes_price <= 0 or yes_price >= 1.0:
                return None

            title = raw.get("title", "")

            # --- Game date: parse from ticker (YYMONDD), not close_time ---
            # close_time is the market resolution deadline (~2wks after game)
            event_date = self._parse_ticker_date(ticker)

            # Market type comes from the series suffix (GAME / SPREAD /
            # TOTAL), never the title — see _series_market_type. Winner-only
            # sectors stay moneyline whatever their series is named. A total's
            # outcome is the line itself (KXWNBATOTAL-26MAY08CONNNY-165 →
            # line=165), not a team code.
            series_type = (
                None if sector in _WINNER_ONLY_SECTORS else _series_market_type(ticker)
            )
            is_spread = series_type == MarketType.spread
            is_total = series_type == MarketType.total
            # World Cup knockout "to advance" series — 2-way winner incl.
            # extra time / penalties. Detected by ticker prefix (the title
            # keyword "advance" would otherwise fall into series_winner via
            # _infer_market_type, an esports concept).
            is_advance = ticker.upper().startswith("KXWCADVANCE")

            # --- Teams: for tennis use title (ticker codes are 3-letter abbreviations);
            # for other sectors parse 3-letter codes from ticker, fall back to title ---
            if sector in _TENNIS_SECTORS:
                # Kalshi changed the tennis market title to the short form
                # "{Full Name} wins" (2026-08), dropping the "A vs B" matchup
                # the old "Will {Name} win the {A} vs {B}" parser relied on.
                # Recover both competitors from the parent EVENT title (joined
                # by event_ticker) and the YES player from the market's
                # yes_sub_title (the exact full name). Fall back to the legacy
                # title parse when the event join / subtitle are unavailable,
                # so old-format markets and cached data still parse.
                event_ticker = raw.get("event_ticker")
                event_title = (
                    (event_titles or {}).get(event_ticker) if event_ticker else None
                )
                team_home, team_away = self._extract_teams_from_title(
                    event_title or title
                )
                yes_sub = (raw.get("yes_sub_title") or "").strip()
                if yes_sub:
                    from evmax.matching.normalizer import NameNormalizer
                    yes_team = NameNormalizer(sector).normalize(yes_sub)
                else:
                    yes_team = self._extract_tennis_yes_player(title, sector)
            elif sector == "ufc":
                # UFC ticker codes are 3-letter surname truncations (SAI/PIM)
                # with no alias table, so fighters come from names. Kalshi
                # moved KXUFCFIGHT to the short "{Full Name} wins" title in
                # 2026-08 (the tennis break), so the per-event join built by
                # _ufc_event_fighters (sibling yes_sub_titles, event
                # sub_title) is primary and the long-form "Will X win the A
                # vs B ... MMA fight" regex is the fallback for old-format /
                # cached rows. Order is away-first (the ticker's {AWAY}{HOME}
                # convention and Pinnacle's home/away), so the second-listed
                # fighter is team_home; fuzzy matching is order-insensitive
                # anyway if a card deviates.
                ev_key = raw.get("event_ticker")
                fighters = (event_fighters or {}).get(ev_key) if ev_key else None
                if fighters:
                    team_away, team_home = fighters
                else:
                    team_away, team_home = self._extract_ufc_fighters_from_title(title)
                yes_team = self._yes_name_from_market(raw, title, sector)
            elif sector in _ESPORTS_TITLE_SECTORS:
                # KXLOLGAME / KXCS2GAME took the same "{Team} wins" break
                # (2026-08). Their ticker codes (FUR/RED, SC/PIV) are per-event
                # abbreviations no alias map covers, so keying events off them
                # (red_vs_fur) never matched Pinnacle's full names
                # (furia_vs_red_canids). Precedence: the per-event join built by
                # _esports_event_teams (sibling yes_sub_titles, event title) >
                # the legacy "Will X win the A vs. B <game> match?" title > the
                # ticker codes (the old behaviour, for cached/partial rows).
                # First-listed = away, the ticker's {AWAY}{HOME} layout.
                ev_key = raw.get("event_ticker")
                teams = (event_teams or {}).get(ev_key) if ev_key else None
                if teams:
                    team_away, team_home = teams
                else:
                    team_away, team_home = self._extract_esports_teams_from_legacy_title(title)
                    if not (team_home and team_away):
                        team_home, team_away = self._extract_teams_from_ticker(ticker, sector)
                yes_team = self._yes_name_from_market(raw, title, sector)
                if not yes_team and "-" in ticker:
                    # Ticker code as-is: esports series carry no line digits,
                    # so the spread-style digit strip in _extract_yes_team
                    # would turn C9 into "c" and G2 into "g".
                    from evmax.matching.normalizer import NameNormalizer
                    yes_team = NameNormalizer(sector).normalize(ticker.rsplit("-", 1)[1].lower())
            else:
                team_home, team_away = self._extract_teams_from_ticker(ticker, sector)
                code_map = _series_team_code_map(ticker)
                if code_map:
                    team_home = code_map.get(team_home, team_home) if team_home else team_home
                    team_away = code_map.get(team_away, team_away) if team_away else team_away
                if not team_home:
                    # Totals titles carry noise like "Game 4:" prefix or
                    # ": Total Points/Goals/Runs" suffix that confuses the
                    # plain " vs "/" at " splitter — strip first.
                    parse_title = self._strip_totals_title_noise(title) if is_total else title
                    team_home, team_away = self._extract_teams_from_title(parse_title)
                    # Kalshi titles follow "AWAY vs HOME" convention (sports
                    # standard — visitors listed first), but the title splitter
                    # returns the " vs " sides as (team_a, team_b) which it
                    # assigns to (home, away). For totals, where matching keys
                    # are home_vs_away, this swap fixes WNBA's title-only path
                    # (e.g. Kalshi "Washington vs Seattle" → away=Mystics,
                    # home=Storm, matching Pinnacle's storm_vs_mystics key).
                    if is_total and team_home and team_away:
                        team_home, team_away = team_away, team_home
                # Kalshi totals tickers encode YES = OVER (the per-line market
                # threshold lives in `floor_strike`, not in the outcome code),
                # so there's no team-side YES for totals — set "over" so the
                # EV gap agent's yes_team_norm == "under" check resolves to False.
                yes_team = "over" if is_total else self._extract_yes_team(ticker, sector)
                # College basketball: name every ticker code from the event
                # title (see _COLLEGE_NAME_SECTORS). The event's code pair is
                # AWAY then HOME, the ticker's own order, so the totals series
                # (no outcome code to anchor a variable-width split on) gets
                # its teams the same way.
                if sector in _COLLEGE_NAME_SECTORS and event_titles:
                    ev_key = raw.get("event_ticker")
                    codes = (event_codes or {}).get(ev_key) if ev_key else None
                    from evmax.matching.normalizer import NameNormalizer
                    _cn = NameNormalizer(sector).normalize
                    names = _event_code_names(
                        event_titles.get(ev_key) if ev_key else None, codes, _cn)
                    if names and codes:
                        team_away = _name_for_code(codes[0], names, _cn)
                        team_home = _name_for_code(codes[1], names, _cn)
                        if not is_total:
                            out_code = re.sub(r"\d+$", "", ticker.rsplit("-", 1)[-1]).lower()
                            if out_code in names:
                                yes_team = _name_for_code(out_code, names, _cn)
                # Soccer: prefer the event title's full club names over the
                # ticker codes. Kalshi soccer event titles are "Home vs Away"
                # (verified against Pinnacle's home/away on 2026-09-04) and
                # the market's yes_sub_title is the YES club's full name (or
                # "Tie"). Codes remain the fallback when the events join is
                # unavailable (cached/offline data, events fetch failure).
                # Precedence per side: curated series code map (exact) >
                # event-title club name > flat alias on the ticker code.
                # Kalshi's title spellings drift ("Bodoe Glimt", "Eindhoven",
                # "New York RB"), so a code the series map knows always wins.
                if sector == "soccer" and event_titles:
                    ev_key = raw.get("event_ticker")
                    ev_title = event_titles.get(ev_key) if ev_key else None
                    ev_home, ev_away = self._teams_from_event_title(ev_title, sector)
                    if ev_home and ev_away:
                        codes = (event_codes or {}).get(ev_key) if ev_key else None
                        if codes and code_map:
                            team_home = code_map.get(codes[0], ev_home)
                            team_away = code_map.get(codes[1], ev_away)
                        else:
                            team_home, team_away = ev_home, ev_away
                        if not is_total:
                            ys = (raw.get("yes_sub_title") or "").strip()
                            out_code = re.sub(r"\d+$", "", ticker.rsplit("-", 1)[-1]).lower()
                            if ys.lower() in ("tie", "draw") or out_code == "tie":
                                yes_team = "tie"
                            elif code_map and out_code in code_map:
                                yes_team = code_map[out_code]
                            elif ys:
                                from evmax.matching.normalizer import NameNormalizer
                                yes_team = NameNormalizer(sector).normalize(ys)
            # Prefer Kalshi's authoritative `floor_strike` field over parsing
            # the integer suffix out of the ticker. Kalshi uses different
            # ticker conventions per series — NBA encodes ticker_int = floor(line)
            # so SAS7 → floor_strike 7.5 → line -7.5 (matches the old +0.5
            # heuristic), but WNBA encodes ticker_int = ceil(line) so GS8 →
            # floor_strike 7.5 → line -7.5 (the +0.5 heuristic produced -8.5,
            # one full point too long). Same divergence on totals (NBA 233 →
            # 233.5, WNBA 192 → 191.5). The `floor_strike` field is set by
            # Kalshi server-side and matches the market title's "wins by over
            # X.5" / "scores over X.5" wording exactly, so we treat it as
            # ground truth and only fall back to ticker parsing for
            # WebSocket update messages that don't carry market metadata.
            floor_strike = raw.get("floor_strike")
            if is_spread:
                market_type = MarketType.spread
                if floor_strike is not None:
                    spread_line = -float(floor_strike)
                else:
                    spread_line = self._extract_spread_line(ticker)
            elif is_total:
                market_type = MarketType.total
                if floor_strike is not None:
                    spread_line = float(floor_strike)
                else:
                    spread_line = self._extract_total_line(ticker)
            elif is_advance:
                market_type = MarketType.advance
                spread_line = None
            elif sector in _WINNER_ONLY_SECTORS:
                # KXATPMATCH / KXWTAMATCH / KXUFCFIGHT / KXLOLGAME / KXCS2GAME
                # are match / fight WINNER series only. Their short titles
                # ("{Name} wins") carry a name, so title-keyword inference
                # misfires on it: a hyphenated name reads as a spread ("Felix
                # Auger-Aliassime wins", "ex-Zero Tenacity wins"), "over" /
                # "under" inside a name as a total ("Glover Teixeira wins",
                # "Overtake wins", "ThunderTalk Gaming wins") and "round" as a
                # map handicap ("RoundsGG wins"), and the market is silently
                # dropped (~10k archived lol/cs2 snapshot rows carry such types).
                market_type = MarketType.moneyline
                spread_line = None
            elif series_type == MarketType.moneyline:
                # A *GAME series is a winner market (incl. soccer's TIE leg).
                market_type = MarketType.moneyline
                spread_line = None
            else:
                # Last resort: a series with no known suffix.
                market_type = self._infer_market_type(title, sector)
                spread_line = None

            competition: Optional[str] = None
            if competitions:
                event_ticker = raw.get("event_ticker")
                if event_ticker:
                    competition = competitions.get(event_ticker)

            # Best resting bids (for maker limit-order placement). Kalshi's REST
            # payload carries them directly; keep only a sane 0<x<1 value so a
            # missing/empty bid side surfaces as None (no maker rest price) rather
            # than a fabricated 0.
            yes_bid_val = yes_bid if 0.0 < yes_bid < 1.0 else None
            no_bid_val = no_bid if 0.0 < no_bid < 1.0 else None

            return PredictionMarket(
                id=f"kalshi:{ticker}",
                source=MarketSource.kalshi,
                sector=sector,
                market_type=market_type,
                title=title,
                ticker=ticker,
                yes_price=max(0.01, min(0.99, yes_price)),
                no_price=max(0.01, min(0.99, no_price)),
                yes_bid=yes_bid_val,
                no_bid=no_bid_val,
                volume_usd=float(volume),
                open_interest_usd=float(open_interest),
                team_home=team_home,
                team_away=team_away,
                line=spread_line,
                event_date=event_date,
                yes_team=yes_team,
                competition=competition,
                league=league_for_ticker(ticker),
            )
        except Exception as e:
            logger.warning("kalshi_parse_failed", error=str(e), raw=raw)
            return None

    def _parse_ticker_date(self, ticker: str) -> Optional[datetime]:
        """
        Extract game date from a Kalshi game ticker.

        Format: {SERIES}-{YYMONDD}{TEAMS}-{OUTCOME}
        Example: KXNBAGAME-26FEB24ORLLAL-ORL  →  2026-02-24
        """
        m = _TICKER_DATE_RE.search(ticker.upper())
        if not m:
            return None
        try:
            year = 2000 + int(m.group(1))
            month = _MONTH_MAP[m.group(2).upper()]
            day = int(m.group(3))
            # Anchor at noon UTC (≈ morning across all US time zones) so any
            # downstream .astimezone() can't slide the date backward into the
            # previous calendar day.
            return datetime(year, month, day, 12, 0, tzinfo=timezone.utc)
        except (ValueError, KeyError):
            return None

    def _extract_teams_from_ticker(
        self, ticker: str, sector: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[str]]:
        """
        Extract away/home team codes from the ticker's team-pair segment.

        Format: {SERIES}-{YYMONDD}{AWAY}{HOME}-{OUTCOME[digits]}
        Example: KXNBAGAME-26FEB24ORLLAL-ORL  →  away=ORL, home=LAL
        Example: KXWNBAGAME-26MAY08GSSEA-SEA  →  away=GS,  home=SEA  (mixed lengths)
        Example: KXWNBAGAME-26MAY08CONNNY-NY →  away=CONN,home=NY   (mixed lengths)

        Strategy: anchor on the OUTCOME suffix (always one of the two teams).
        Whichever end of the pair the outcome matches identifies that team's
        side; the remainder is the other team. Falls back to the legacy
        3+3 split when outcome anchoring is ambiguous.

        Totals tickers have a numeric outcome (the line), so outcome anchoring
        is impossible. For sectors with fixed-width 3-char codes (NBA/NFL/MLB/
        NHL/NCAAM) we fall through to the deterministic 3+3 split. For WNBA
        (variable-width codes like CONN) we bail to the title fallback because
        a blind 3+3 would mis-split CONNNY as CON/NNY.
        """
        date_match = _TICKER_DATE_RE.search(ticker.upper())
        if not date_match:
            return None, None

        after_date = ticker.upper()[date_match.end():]
        # MLB tickers embed a 4-digit first-pitch time (HHMM) between the
        # date and the team pair — e.g. KXMLBGAME-26MAY121907TBTOR-TOR.
        # No other series ships this prefix today; strip it so team_pair
        # is just the two-team segment.
        after_date = re.sub(r"^\d{4}(?=[A-Z])", "", after_date)
        if "-" not in after_date:
            return None, None
        team_pair, outcome = after_date.rsplit("-", 1)
        # Strip trailing digits (spread tickers append the line, e.g. "OKC7").
        outcome_code = re.sub(r"\d+$", "", outcome)

        # Total markets encode the line as a pure-number outcome (e.g. "159").
        # WNBA's variable-width codes (CONN, etc.) would mis-split under the
        # 3+3 fallback, so bail to title parsing. Other sectors use fixed
        # 3-char codes and can safely 3+3.
        if not outcome_code:
            if sector and sector.lower() == "wnba":
                return None, None
            # Fall through to the 3+3 fallback below.

        # Try the full outcome first (codes can legitimately end in digits —
        # Bundesliga "M05" for Mainz 05 — and blindly stripping them turned
        # M05SGE into "05sge" / "m"), then the digit-stripped spread form.
        for code in dict.fromkeys([outcome, outcome_code]):
            if not code or len(team_pair) <= len(code):
                continue
            ends_with = team_pair.endswith(code)
            starts_with = team_pair.startswith(code)
            # Prefer endswith (outcome = HOME); fall back to startswith (outcome = AWAY).
            # If both match (e.g. palindromic codes — extremely unlikely), the 3+3
            # legacy split below would tie-break, but we never observe this in real data.
            if ends_with and not starts_with:
                return code.lower(), team_pair[:-len(code)].lower()
            if starts_with and not ends_with:
                return team_pair[len(code):].lower(), code.lower()

        # Legacy fallback: deterministic 3+3 split for sports with fixed-width codes.
        if len(team_pair) == 6:
            return team_pair[3:].lower(), team_pair[:3].lower()  # (home, away)

        # LoL/esports use variable-length team names — fall back to title
        return None, None

    def _strip_totals_title_noise(self, title: str) -> str:
        """Remove totals-specific noise from a market title before team-splitting.

        Kalshi titles for totals series carry extra context that breaks the
        plain " vs "/" at " splitter in `_extract_teams_from_title`:
          - `Game 4: Oklahoma City at San Antonio: Total Points` (NBA playoffs)
          - `Colorado vs Vegas: Total Goals`                      (NHL)
          - `Tampa Bay vs New York Y Total Runs?`                 (MLB)
        Stripping the `Game N:` prefix and the trailing `: Total <Stat>` /
        ` Total <Stat>` suffix leaves a clean `TeamA vs/at TeamB` for the
        existing parser to split.
        """
        if not title:
            return title
        cleaned = re.sub(r"^Game\s+\d+\s*:\s*", "", title, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"\s*:?\s*Total\s+(?:Points|Goals|Runs|Yards)\s*\??\s*$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned.strip()

    def _teams_from_event_title(
        self, title: Optional[str], sector: str,
    ) -> tuple[Optional[str], Optional[str]]:
        """Split a Kalshi EVENT title "Home vs Away" into normalized names.

        Returns (home, away) as sector canonicals, or (None, None) when the
        title is missing or has no " vs " separator.
        """
        if not title:
            return None, None
        m = re.split(r"\s+vs\.?\s+", title.strip(), maxsplit=1, flags=re.IGNORECASE)
        if len(m) != 2 or not m[0].strip() or not m[1].strip():
            return None, None
        from evmax.matching.normalizer import NameNormalizer
        n = NameNormalizer(sector)
        home = n.normalize(m[0].strip().rstrip("?"))
        away = n.normalize(m[1].strip().rstrip("?"))
        if not home or not away:
            return None, None
        return home, away

    def _extract_teams_from_title(self, title: str) -> tuple[Optional[str], Optional[str]]:
        """Fall-back: extract teams from market title text."""
        # Tennis/prediction-market style: "Will X win the A vs B : Round Of 128 match?"
        win_the = re.search(r"win(?:s)?\s+the\s+(.+?)\s*(?:\s*:\s|\s+match[\?\.]?$)", title, re.IGNORECASE)
        if win_the:
            match_part = win_the.group(1).strip()
            for sep in [" vs ", " vs. "]:
                if sep.lower() in match_part.lower():
                    idx = match_part.lower().find(sep.lower())
                    return match_part[:idx].strip(), match_part[idx + len(sep):].strip()

        # Strip trailing noise like " Winner?", " Moneyline?", etc.
        clean = re.sub(r"\s+(winner|moneyline|ml|spread|total)\??$", "", title, flags=re.IGNORECASE).strip()

        separators = [" vs ", " vs. ", " @ ", " at "]
        for sep in separators:
            if sep.lower() in clean.lower():
                idx = clean.lower().find(sep.lower())
                team_a = clean[:idx].strip().rstrip("?")
                team_b = clean[idx + len(sep):].strip().rstrip("?")
                if "@" in sep or sep.strip().lower() == "at":
                    return team_b.strip(), team_a.strip()  # home, away
                return team_a.strip(), team_b.strip()
        return None, None

    # LEGACY UFC fight-winner titles (Kalshi moved to "{Name} wins" in
    # 2026-08 — see _ufc_event_fighters; this is now only the fallback):
    # "Will Benoit Saint-Denis win the Saint-Denis vs Pimblett professional
    # MMA fight scheduled for Jul 11, 2026?"
    # The matchup segment may carry surnames OR full names (both observed
    # live 2026-07-11) — the ufc sector handler normalizes either to the
    # canonical surname.
    _UFC_TITLE_RE = re.compile(
        r"win\s+the\s+(.+?)\s+(?:professional\s+)?MMA\s+fight",
        re.IGNORECASE,
    )

    def _extract_ufc_fighters_from_title(
        self, title: str,
    ) -> tuple[Optional[str], Optional[str]]:
        """Extract (first_listed, second_listed) fighters from a UFC title."""
        m = self._UFC_TITLE_RE.search(title or "")
        if not m:
            return None, None
        match_part = m.group(1).strip()
        for sep in (" vs ", " vs. "):
            idx = match_part.lower().find(sep)
            if idx >= 0:
                return (
                    match_part[:idx].strip(),
                    match_part[idx + len(sep):].strip(),
                )
        return None, None

    # LEGACY esports titles (Kalshi moved to "{Team} wins" in 2026-08 — see
    # _esports_event_teams; this is now only the fallback). Teams are listed in
    # ticker order ({AWAY}{HOME}); the trailing game name is not part of B:
    # "Will T1 win the T1 vs. DN Freecs League of Legends match?"
    # "Will Benched gods win the Phantom Academy vs. Benched gods CS2 match?"
    _ESPORTS_LEGACY_TITLE_RE = re.compile(
        r"^\s*will\s+.+?\s+win\s+the\s+(.+?)"
        r"(?:\s+(?:league\s+of\s+legends|cs2))?\s+match\s*\??\s*$",
        re.IGNORECASE,
    )

    def _extract_esports_teams_from_legacy_title(
        self, title: str,
    ) -> tuple[Optional[str], Optional[str]]:
        """(first_listed, second_listed) teams from a legacy esports title."""
        m = self._ESPORTS_LEGACY_TITLE_RE.match(title or "")
        if not m:
            return None, None
        parts = _MATCHUP_SPLIT_RE.split(m.group(1).strip(), maxsplit=1)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            return None, None
        return parts[0].strip(), parts[1].strip()

    def _yes_name_from_market(
        self, raw: dict[str, Any], title: str, sector: str,
    ) -> Optional[str]:
        """Normalized YES side of a per-competitor winner market (UFC, esports).

        ``yes_sub_title`` is the side's exact full name; the short
        "{Name} wins" title carries the same string; the legacy "Will {Name}
        win the ..." title is the last resort.
        """
        yes_sub = (raw.get("yes_sub_title") or "").strip()
        if not yes_sub:
            short = _SHORT_WINS_TITLE_RE.match(title or "")
            yes_sub = short.group(1).strip() if short else ""
        if yes_sub:
            from evmax.matching.normalizer import NameNormalizer
            return NameNormalizer(sector).normalize(yes_sub)
        return self._extract_tennis_yes_player(title, sector)

    def _extract_tennis_yes_player(self, title: str, sector: str) -> Optional[str]:
        """Extract and normalize the YES player from a tennis market title.

        Title format: "Will [Full Name] win the [A] vs [B] : Round..."
        Returns normalized last name of the YES player.
        """
        m = re.match(r"will\s+(.+?)\s+win\s+the\s+", title, re.IGNORECASE)
        if not m:
            return None
        full_name = m.group(1).strip()
        from evmax.matching.normalizer import NameNormalizer
        return NameNormalizer(sector).normalize(full_name)

    def _extract_yes_team(self, ticker: str, sector: str) -> Optional[str]:
        """
        Extract and normalize the team that the YES side represents.

        For game tickers like KXNBAGAME-26FEB23SASDET-DET:
          - The outcome code is the last segment after '-' → 'DET'
          - Normalize 'det' via sector alias → 'pistons'

        For spread tickers like KXNBASPREAD-26MAR09DENOKC-OKC7:
          - The outcome code is 'OKC7' → strip trailing digits → 'OKC'
          - Normalize 'okc' → 'thunder'
        """
        parts = ticker.rsplit("-", 1)
        if len(parts) < 2 or not parts[-1]:
            return None
        outcome_code = re.sub(r"\d+$", "", parts[-1]).lower()
        # Series-scoped code maps win over the shared alias namespace —
        # "TOR" is Toronto FC in KXMLSGAME but Torino in KXSERIEAGAME.
        code_map = _series_team_code_map(ticker)
        if code_map and outcome_code in code_map:
            return code_map[outcome_code]
        from evmax.matching.normalizer import NameNormalizer
        return NameNormalizer(sector).normalize(outcome_code)

    def _extract_spread_line(self, ticker: str) -> Optional[float]:
        """
        Extract the spread line from a spread ticker outcome segment.

        KXNBASPREAD-26MAR09DENOKC-OKC7 → outcome='OKC7' → digits=7 → line=-7.5
        The YES side covers -N.5 (wins by more than N.5 points).
        Returns the covering team's line as a negative float (e.g., -7.5).
        """
        parts = ticker.rsplit("-", 1)
        if len(parts) < 2:
            return None
        digits = re.search(r"(\d+)$", parts[-1])
        if not digits:
            return None
        line_int = int(digits.group(1))
        # Sanity check: spread lines should be 0–50 pts for any real sport
        if line_int == 0 or line_int > 50:
            logger.debug("kalshi_spread_line_out_of_bounds", ticker=ticker, line_int=line_int)
            return None
        return -(line_int + 0.5)

    def _extract_total_line(self, ticker: str) -> Optional[float]:
        """Extract the total (over/under) line from a totals ticker outcome.

        KXWNBATOTAL-26MAY08CONNNY-165 → outcome="165" → line=165.5
        Total outcomes encode the over/under threshold; YES = "OVER N.5",
        which is canonically N+0.5 pts. Returns the over-line as a positive float.
        """
        parts = ticker.rsplit("-", 1)
        if len(parts) < 2:
            return None
        digits = re.search(r"^(\d+)$", parts[-1])
        if not digits:
            return None
        line_int = int(digits.group(1))
        # Totals are bigger than spreads — sanity check: 50–400 pts
        if line_int < 50 or line_int > 400:
            logger.debug("kalshi_total_line_out_of_bounds", ticker=ticker, line_int=line_int)
            return None
        return line_int + 0.5

    def _infer_market_type(self, title: str, sector: str = "") -> MarketType:
        """Infer market type from title keywords.

        Last resort only: _parse_market classifies by series suffix first
        (_series_market_type), because substring keywords misfire on names
        ("Sunderland" → total, "Louisiana-Monroe" → spread).
        """
        title_lower = title.lower()
        if any(kw in title_lower for kw in ["over", "under", "total"]):
            return MarketType.total
        if any(kw in title_lower for kw in ["spread", "+", "-"]) and "vs" not in title_lower:
            return MarketType.spread
        # "round" in tennis titles means tournament round (e.g. "Round Of 16"),
        # not set/game handicap. Only flag map_handicap for esports (LoL/CS2).
        if sector.lower() not in _TENNIS_SECTORS:
            if any(kw in title_lower for kw in ["map", "round"]):
                return MarketType.map_handicap
        if any(kw in title_lower for kw in ["series", "championship", "advance"]):
            return MarketType.series_winner
        return MarketType.moneyline

    def _parse_prop_market(
        self,
        raw: dict[str, Any],
        sector: str,
        stat_type: str,
    ) -> Optional[PredictionMarket]:
        """Parse a raw Kalshi prop market into a PredictionMarket with player_prop type.

        Extracts player name and threshold from the market title.
        YES = player records OVER the threshold.
        """
        try:
            ticker = raw.get("ticker", "")

            if raw.get("yes_bid_dollars") is not None:
                yes_bid = float(raw.get("yes_bid_dollars") or 0)
                yes_ask = float(raw.get("yes_ask_dollars") or 0)
                no_bid = float(raw.get("no_bid_dollars") or 0)
                no_ask = float(raw.get("no_ask_dollars") or 0)
                volume = float(raw.get("volume_fp") or raw.get("volume_24h_fp") or 0)
                open_interest = float(raw.get("open_interest_fp") or 0)
            else:
                yes_bid = (raw.get("yes_bid") or 0) / 100.0
                yes_ask = (raw.get("yes_ask") or 0) / 100.0
                no_bid = (raw.get("no_bid") or 0) / 100.0
                no_ask = (raw.get("no_ask") or 0) / 100.0
                volume = float(raw.get("volume") or 0)
                open_interest = float(raw.get("open_interest") or 0)

            yes_price = yes_ask if yes_ask > 0 else yes_bid
            no_price = no_ask if no_ask > 0 else no_bid

            if yes_price <= 0 or yes_price >= 1.0:
                return None

            title = raw.get("title", "")
            event_date = self._parse_ticker_date(ticker)

            # Extract player name and threshold from title
            player_name, threshold = self._parse_prop_title(title, stat_type)
            if player_name is None:
                return None

            # Normalize player name
            base_sector = sector.replace("_props", "")
            from evmax.players import normalize_player_name
            player_name_norm = normalize_player_name(player_name, base_sector)

            return PredictionMarket(
                id=f"kalshi:{ticker}",
                source=MarketSource.kalshi,
                sector=base_sector,
                market_type=MarketType.player_prop,
                title=title,
                ticker=ticker,
                yes_price=max(0.01, min(0.99, yes_price)),
                no_price=max(0.01, min(0.99, no_price)),
                volume_usd=float(volume),
                open_interest_usd=float(open_interest),
                event_date=event_date,
                player_name=player_name_norm,
                stat_type=stat_type,
                threshold=threshold,
            )
        except Exception as e:
            logger.warning("kalshi_prop_parse_failed", error=str(e), raw=raw)
            return None

    def _parse_prop_title(
        self,
        title: str,
        stat_type: str,
    ) -> tuple[Optional[str], Optional[float]]:
        """Extract (player_name, threshold) from a prop market title.

        Handles Kalshi title formats:
          - "Derik Queen: 20+ points"         ← current live format (2026)
          - "LeBron James - Points O/U 24.5"
          - "Will LeBron James score 25+ points?"
          - "LeBron James Points Over 24.5?"
        Returns (None, None) if parsing fails.
        """
        # Primary format: "First Last: 20+ stat"  (live Kalshi format as of 2026)
        colon_m = re.match(r"^(.+?):\s*(\d+(?:\.\d+)?)\+?\s+\w", title, re.IGNORECASE)
        if colon_m:
            player_name = colon_m.group(1).strip()
            threshold = float(colon_m.group(2))
            return player_name, threshold

        # Format: "Player - Stat O/U threshold"
        m = _PROP_OU_RE.match(title)
        if m:
            player_name = m.group(1).strip().rstrip(":").strip()
            threshold = float(m.group(3))
            return player_name, threshold

        # Format: "Will Player score/record N+ stat?"
        will_m = re.match(r"will\s+(.+?)\s+(?:score|record|make|have|get|grab|dish|hit)\s+(\d+(?:\.\d+)?)", title, re.IGNORECASE)
        if will_m:
            player_name = will_m.group(1).strip().rstrip(":").strip()
            threshold = float(will_m.group(2))
            return player_name, threshold

        # Format: "LeBron James Over 24.5 Points" or "LeBron James 25+ Points"
        over_m = re.match(r"^(.+?)\s+(?:over\s+)?(\d+(?:\.\d+)?)\+?\s+\w+", title, re.IGNORECASE)
        if over_m:
            player_name = over_m.group(1).strip().rstrip(":").strip()
            if len(player_name.split()) >= 2:
                threshold = float(over_m.group(2))
                return player_name, threshold

        return None, None
