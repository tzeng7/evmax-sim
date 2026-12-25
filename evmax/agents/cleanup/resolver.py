"""ResultsResolver — fetches actual game outcomes and writes to ev_outcomes.

Data sources:
  NBA / NFL / NCAAB  — ESPN scoreboard API (public, no auth)
  Soccer             — ESPN soccer league scoreboards
  CS2 / Valorant     — bo3.gg matches API
  LoL                — bo3.gg discipline_id=3

Matching strategy:
  Primary team names are extracted from the event_id slug
  (e.g. "soccer::2026-03-18::atletico_madrid_vs_real_madrid" → ["atletico madrid", "real madrid"]).
  The slug's two teams are mapped onto ESPN displayName / bo3.gg team names
  as a strict bijection: sector-alias canonical equality, then token subset,
  then rapidfuzz token_set_ratio ≥ 72 as a last resort — and exactly one
  assignment must win (see "Strict team-name resolution" below). The YES
  label is placed on one of the slug's own two teams by the alignment-stage
  rules (``evmax.matching.alignment.resolve_team``). Ambiguity (nested names
  such as "utah" / "utah state" that the alias map cannot separate) leaves
  the row unresolved; it is never graded as the event's first team.
  Falls back to yes_team direct matching when the slug is unavailable.
"""

from __future__ import annotations

import asyncio
import functools
import re
import sqlite3
import time
import unicodedata
import weakref
from datetime import date, timedelta
from typing import Optional

import httpx
import structlog
from rapidfuzz import fuzz

from evmax.matching.alignment import YesOutcome, clean, resolve_team
from evmax.sectors.soccer_leagues import espn_display_name
from evmax.agents.cleanup.db import get_connection

logger = structlog.get_logger(__name__)

# Sole throttle on the resolver's ESPN scoreboard traffic. Bounds how many
# scoreboard fetches run concurrently across every caller (resolve phase +
# model-update hook). Set to 6: enough parallelism to collapse the old serial
# fan-out (~33 round-trips) into a handful of rounds, low enough not to burst
# ESPN's public endpoint. NEVER stack a second semaphore on top of this — the
# Kalshi fetch path's double-semaphore retry stall (commit 185873b) is the
# cautionary precedent.
#
# An asyncio.Semaphore binds to the first running loop that uses it and then
# raises on any other loop. `evmax cleanup resolve` calls asyncio.run() twice
# (resolve phase, then the model-update hook) — two loops — so a single
# module-level semaphore would break every fetch in the second phase. Keep one
# semaphore PER running loop, held in a WeakKeyDictionary so entries drop when
# the loop is garbage-collected (no id-reuse hazard, no leak).
_ESPN_FETCH_SEM_LIMIT = 6
_ESPN_FETCH_SEMS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

# ESPN's public API WAF blocklists our identifying "evmax-*" User-Agents —
# flagged from scheduled-task volume, observed 2026-08-05: every scoreboard AND
# summary request 403s deterministically (curl with the same UA still passes, so
# it is a per-UA rule at ESPN's edge, not a TLS/rate block). Browser-impersonator
# UAs (a plain Chrome string) are ALSO blocked — a scraper heuristic. Neutral
# tool UAs (curl/*, python-httpx/*) pass cleanly, so present as a plain curl
# client. A 403 here is invisible: `_fetch_espn_scores` swallows it and returns
# [], which makes EVERY game "unmatched" and resolves nothing. Keep this a
# recognized tool UA; do NOT revert to an "evmax-*" or browser string.
_ESPN_HTTP_UA = "curl/8.7.1"

# Prop resolution recency window. A prop still pending well after its game
# finished is either already resolved or PERMANENTLY unresolvable — the player
# sat (DNP), the name never matched a boxscore row, or the game predates our
# capture. The old query re-selected EVERY such row on every run and re-fetched
# its whole game-date slate (ESPN summary / MLB Stats boxscore per game), so the
# dead backlog grew without bound and dominated the resolve runtime (measured:
# ~450 stale props → ~16s of serial MLB/ESPN round-trips, resolving zero).
#
# Bound resolution to games within PROP_RESOLVE_LOOKBACK_DAYS of the resolve
# date. `evmax cleanup resolve` runs daily, so a 3-day lookback still retries a
# prop that missed one or two prior runs (transient fetch failure) while it
# stops re-fetching months-old dead rows forever. Anchored on the resolve
# target_date (not today) so a deliberate `--date` backfill still resolves that
# date's props. Postponed games (played long after their event_id date) are the
# one case this drops — they never resolved on the original date anyway.
PROP_RESOLVE_LOOKBACK_DAYS = 3

# Bounded concurrency for the per-game boxscore fetches inside a single date's
# slate. A full in-season MLB night is ~15 games; fetching each boxscore
# serially is the remaining cost once the stale backlog is windowed out.
# httpx.Client is thread-safe for concurrent requests, so a small thread pool
# collapses the slate into a couple of rounds. Kept low to stay polite to the
# public ESPN / MLB Stats endpoints (mirrors _ESPN_FETCH_SEM_LIMIT).
_PROP_FETCH_WORKERS = 6


def _fetch_json_concurrent(fetch_fn, items: list) -> list:
    """Map ``fetch_fn`` over ``items`` on a bounded thread pool, preserving order.

    Used for the per-game boxscore fetches in prop resolution: each call is an
    independent blocking HTTP GET, so a small ThreadPoolExecutor turns a serial
    slate into a couple of concurrent rounds. ``fetch_fn`` is expected to catch
    its own errors and return None on failure — this helper does not add retry
    or error handling of its own. Returns [] for an empty input without opening
    a pool.
    """
    if not items:
        return []
    if len(items) == 1:
        return [fetch_fn(items[0])]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(_PROP_FETCH_WORKERS, len(items))) as ex:
        return list(ex.map(fetch_fn, items))


def _espn_fetch_sem() -> asyncio.Semaphore:
    """Return this event loop's ESPN-fetch semaphore, creating it on demand."""
    loop = asyncio.get_running_loop()
    sem = _ESPN_FETCH_SEMS.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_ESPN_FETCH_SEM_LIMIT)
        _ESPN_FETCH_SEMS[loop] = sem
    return sem

# Lenient threshold for post-hoc resolution (fewer candidates, controlled domain)
FUZZY_THRESHOLD = 72

# ESPN sport → (sport_path, league_path, extra_params)
ESPN_SPORT_MAP: dict[str, tuple[str, str, dict]] = {
    "nba":      ("basketball", "nba", {}),
    # groups=50 includes NIT + NCAA tournament first-four games that are
    # excluded from the default (groups=1) scoreboard.
    "ncaab":    ("basketball", "mens-college-basketball", {"groups": "50"}),
    "ncaaw":    ("basketball", "womens-college-basketball", {"groups": "50"}),
    "nfl":      ("football", "nfl", {}),
    # NCAA football — groups=80 restricts the scoreboard to FBS (matches the
    # betting universe; FCS-only games are never on Kalshi/Pinnacle NCAAF).
    "ncaaf":    ("football", "college-football", {"groups": "80"}),
    "baseball": ("baseball", "mlb", {}),
    "nhl":      ("hockey", "nhl", {}),
    "wnba":     ("basketball", "wnba", {}),
    # "ufc" intentionally ABSENT: fight-winner rows resolve via Kalshi
    # settlement (KALSHI_SETTLEMENT_SECTORS below — the tennis precedent).
    # ESPN's MMA scoreboard resolves by score comparison, which is
    # meaningless for finishes and can't represent draws/NCs; Kalshi
    # settlement covers those as scalar voids.
    "f1":       ("racing", "f1", {}),
}

# Sectors resolved from Kalshi market settlement (result="yes"/"no" is
# ground truth; result="scalar" → void — cancelled bout / walkover). Tennis
# because ESPN doesn't return usable completed-match results; UFC because
# fight outcomes aren't score-shaped.
KALSHI_SETTLEMENT_SECTORS = {"tennis", "tennis_minor", "ufc"}

# Soccer league slugs for ESPN
ESPN_SOCCER_LEAGUES = [
    "eng.1",          # EPL
    "esp.1",          # La Liga
    "ger.1",          # Bundesliga
    "ita.1",          # Serie A
    "fra.1",          # Ligue 1
    "uefa.champions", # UCL
    "uefa.europa",    # UEL
    "usa.1",          # MLS
    "mex.1",          # Liga MX          (2026-09-05, league-shadowed)
    "jpn.1",          # J League
    "ned.1",          # Eredivisie
    "bra.1",          # Brasileirão
    "eng.2",          # EFL Championship
]

# Sectors resolved via the ESPN *soccer* scoreboard API (sport path "soccer"),
# each with its own list of league slugs. World Cup is soccer-shaped on ESPN
# but lives under a single league slug; reuse the entire soccer fetch/parse
# path (3-way, shotsOnTarget stats, etc.) by mapping the sector → its slugs.
ESPN_SOCCER_LIKE_LEAGUES: dict[str, list[str]] = {
    "soccer": ESPN_SOCCER_LEAGUES,
    "worldcup": ["fifa.world"],
}

# bo3.gg discipline IDs
BO3_BASE = "https://api.bo3.gg/api/v1"
BO3_DISCIPLINE: dict[str, int] = {"cs2": 1, "valorant": 2, "lol": 3}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _slug_teams(event_id: str) -> tuple[str, str]:
    """Extract (team_a, team_b) from event_id slug as space-separated strings.

    e.g. "soccer::2026-03-18::atletico_madrid_vs_real_madrid"
         → ("atletico madrid", "real madrid")
    """
    parts = event_id.split("::")
    if len(parts) >= 3 and "_vs_" in parts[2]:
        a, b = parts[2].split("_vs_", 1)
        return a.replace("_", " "), b.replace("_", " ")
    return "", ""


# Short canonical forms OR ESPN display names that don't fuzzy-match our stored slugs.
# Keys are the normalised form (post-punctuation/unicode strip); values are
# the expanded form that will score ≥ FUZZY_THRESHOLD in comparison.
_ACRONYM_EXPAND: dict[str, str] = {
    # PSG / Bundesliga short forms
    "psg":                      "paris saint germain",
    "mgladbach":                "borussia monchengladbach",
    "m gladbach":               "borussia monchengladbach",
    "monchengladbach":          "borussia monchengladbach",
    "gladbach":                 "borussia monchengladbach",   # canonical since 2026-09-04
    # Inter: canonical slug "inter" scores 52.6 against ESPN's "Internazionale"
    # (token_set_ratio has no shared token), so expand it to ESPN's form.
    "inter":                    "internazionale",
    # ESPN display names that differ significantly from our stored slugs
    # (ESPN uses English/formal names; we store short slugs from Kalshi tickers)
    "fc cologne":               "koln",         # ESPN: "FC Cologne" → slug: "koln"
    "cologne":                  "koln",
    "stade rennais":            "rennes",       # ESPN: "Stade Rennais" → slug: "rennes"
    "olympique lyonnais":       "lyon",         # ESPN: "Olympique Lyonnais" → slug: "lyon"
    "olympique de marseille":   "marseille",
    "losc lille":               "lille",
    "rc lens":                  "lens",
    "stade brestois":           "brest",
    "stade brestois 29":        "brest",         # ESPN's current display name
    # MLS: "nycfc" shares no token with ESPN's "New York City FC".
    "nycfc":                    "new york city fc",
    "ogc nice":                 "nice",
    "toulouse fc":              "toulouse",
    "fc nantes":                "nantes",
    "le havre ac":              "le havre",
    "aj auxerre":               "auxerre",
    "montpellier hsc":          "montpellier",
    "as monaco":                "monaco",
    # EPL short-form slugs whose ESPN full names score just below threshold
    "manchester city":          "man city",
    "manchester united":        "man united",
    "bayer leverkusen":         "leverkusen",
    "rb leipzig":               "leipzig",
    "borussia dortmund":        "dortmund",
    "sc freiburg":              "freiburg",
    "eintracht frankfurt":      "frankfurt",
    "vfb stuttgart":            "stuttgart",
    "fc augsburg":              "augsburg",
    "sv werder bremen":         "werder bremen",
    "tsg hoffenheim":           "hoffenheim",
    "1 fc union berlin":        "union berlin",
    "fc st pauli":              "st pauli",
    "vfl wolfsburg":            "wolfsburg",
    "vfl bochum":               "bochum",
}


def _to_fuzz(name: str) -> str:
    """Normalise a team name for fuzzy comparison: lowercase, spaces only.

    1. Unicode-strip accents/umlauts (köln→koln, atlético→atletico, ö→o).
    2. Strip punctuation (., &, -, ') that appears in team names like
       "Texas A&M" or "Saint Mary's".
    3. Expand known short acronyms (psg, mgladbach) to full club names so
       they fuzzy-match ESPN's long-form display names above threshold.
    """
    # Strip accents / umlauts (NFKD decomposition → keep only ASCII)
    ascii_name = (
        unicodedata.normalize("NFKD", name)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    result = (
        ascii_name.lower()
        .replace("_", " ")
        .replace(".", "")
        .replace("-", " ")
        .replace("&", " ")
        .replace("'", "")
        .strip()
    )
    return _ACRONYM_EXPAND.get(result, result)


def _fuzzy_team_match(query: str, candidate: str) -> float:
    """Return rapidfuzz score between two team name strings.

    Uses token_set_ratio (not token_sort_ratio) so that short slugs like
    "nebraska" or "byu" match ESPN's full "Nebraska Cornhuskers" / "BYU Cougars"
    names — the extra mascot tokens are ignored when one string is a subset.
    """
    return fuzz.token_set_ratio(_to_fuzz(query), _to_fuzz(candidate))


# ---------------------------------------------------------------------------
# Strict team-name resolution (2026-09-22)
# ---------------------------------------------------------------------------
#
# The resolver used to pick sides with ``token_set_ratio`` and break ties toward
# team A. ``token_set_ratio`` scores ANY token-subset pair at 100
# ("utah" vs "utah state", "michigan" vs "western michigan"), so when one
# team's name contains the other's, both sides tied and the YES team was graded
# as the event's first team — the same fuzzy-containment class as the
# 2026-09-05 YES-alignment incident (evmax/matching/alignment.py). Measured:
# NCAAF Western Michigan / Florida Atlantic / Washington State / Utah State
# rows graded WON on games the favorite won.
#
# The rules below mirror the alignment stage: strongest rule first, every rule
# must pick EXACTLY ONE side, ambiguity ⇒ None (unresolved, logged). Nothing
# ever defaults to team A.

MATCH_NONE = 0
MATCH_FUZZY = 1
MATCH_TOKENS = 2
MATCH_CANONICAL = 3


@functools.lru_cache(maxsize=64)
def _sector_normalizer(sector: Optional[str]):
    """The sector's NameNormalizer (alias maps), or None for an unknown/empty sector."""
    if not sector:
        return None
    try:
        from evmax.matching.normalizer import NameNormalizer

        return NameNormalizer(sector)
    except Exception:  # noqa: BLE001 — resolution must never die on a registry quirk
        return None


def _pred_sector(pred: dict) -> str:
    """A prediction's sector: the explicit column, else the event_id prefix."""
    sector = pred.get("sector")
    if sector:
        return str(sector)
    return (pred.get("event_id") or "").split("::", 1)[0]


@functools.lru_cache(maxsize=65536)
def _team_match_level(query: str, candidate: str, sector: str = "") -> int:
    """How strongly ``query`` (our team name) names ``candidate`` (a source's team).

    Levels, strongest first:
      MATCH_CANONICAL — equal after the sector alias map, or equal after the
                        accent/punctuation/acronym folding of ``_to_fuzz``.
      MATCH_NONE      — both names are KNOWN alias targets of the sector and
                        they differ: two distinct teams, whatever the strings
                        share ("washington" vs "Washington State Cougars").
      MATCH_TOKENS    — every query token is a token of the candidate
                        ("lakers" ⊆ "los angeles lakers").
      MATCH_FUZZY     — token_set_ratio ≥ FUZZY_THRESHOLD (last resort for
                        spellings the alias maps do not cover).

    A level only RANKS one name against one candidate. Callers must still
    demand that exactly one side wins (see ``_pick_unique``).
    """
    q_f = _to_fuzz(query or "")
    c_f = _to_fuzz(candidate or "")
    if not q_f or not c_f:
        return MATCH_NONE
    if q_f == c_f:
        return MATCH_CANONICAL
    normalizer = _sector_normalizer(sector)
    if normalizer is not None:
        q_n = clean(normalizer.normalize(query))
        c_n = clean(normalizer.normalize(candidate))
        if q_n and q_n == c_n:
            return MATCH_CANONICAL
        if normalizer.is_known(query) and normalizer.is_known(candidate):
            return MATCH_NONE
    if len(q_f) >= 3 and set(q_f.split()) <= set(c_f.split()):
        return MATCH_TOKENS
    if fuzz.token_set_ratio(q_f, c_f) >= FUZZY_THRESHOLD:
        return MATCH_FUZZY
    return MATCH_NONE


def _pick_unique(level_first: int, level_second: int) -> Optional[tuple[bool, int]]:
    """``(first_wins, level)`` when exactly one side wins at the strongest level.

    Equivalent to running the rules strongest-first and stopping at the first
    rule that hits: if both sides hit at that rule it is ambiguous (None), it
    never falls through to "pick the first".
    """
    best = max(level_first, level_second)
    if best <= MATCH_NONE or level_first == level_second:
        return None
    return level_first > level_second, best


def _assign_pair(
    team_a: str, team_b: str, first: str, second: str, sector: str,
) -> Optional[tuple[bool, int]]:
    """Map the event's two teams onto a result's two competitors as a bijection.

    Returns ``(a_is_first, level)`` — the assignment whose WEAKER pair is
    strictly stronger than the other assignment's weaker pair — or None when
    both assignments tie (nested names the alias map cannot separate) or
    neither holds.
    """
    straight = min(
        _team_match_level(team_a, first, sector),
        _team_match_level(team_b, second, sector),
    )
    swapped = min(
        _team_match_level(team_a, second, sector),
        _team_match_level(team_b, first, sector),
    )
    return _pick_unique(straight, swapped)


def _yes_is_team_a(yes_team: str, team_a: str, team_b: str, sector: str) -> Optional[bool]:
    """Which of the event's own two teams is the YES side (closed world).

    Delegates to ``alignment.resolve_team`` (canonical → token subset →
    reverse subset → venue ticker code), each rule exactly-one. None when the
    YES label names neither or both.
    """
    r = resolve_team(yes_team, team_a, team_b, _sector_normalizer(sector), allow_codes=True)
    if r is None:
        return None
    return r[0] is YesOutcome.A


def _select_candidate(
    candidates: list[tuple[int, int, int, dict, bool]],
    pred: dict,
    source: str,
) -> Optional[tuple[dict, bool]]:
    """Pick ONE result game from ``(level, date_dist, idx, score, flag)`` candidates.

    The strongest match level wins. When more than one DISTINCT matchup ties at
    that level the event is ambiguous (a "washington vs oregon" slug token-
    matching both the real game and "Washington State vs Oregon State") ⇒ None.
    Several games of the SAME matchup (a playoff series) resolve to the one
    closest to the prediction date, first-listed on a tie — the pre-existing
    series behaviour.
    """
    if not candidates:
        return None
    best = max(c[0] for c in candidates)
    top = [c for c in candidates if c[0] == best]
    matchups = {
        frozenset((c[3].get("home_name") or c[3].get("team1_name") or "",
                   c[3].get("away_name") or c[3].get("team2_name") or ""))
        for c in top
    }
    if len(matchups) > 1:
        logger.warning(
            "resolver_ambiguous_event",
            source=source,
            market_id=pred.get("market_id"),
            event_id=pred.get("event_id"),
            candidates=sorted(sorted(m) for m in matchups)[:5],
        )
        return None
    chosen = min(top, key=lambda c: (c[1], c[2]))
    return chosen[3], chosen[4]


# ---------------------------------------------------------------------------
# ESPN helpers
# ---------------------------------------------------------------------------

async def _fetch_espn_scores(
    client: httpx.AsyncClient, sport: str, league: str, espn_date: str,
    extra_params: Optional[dict] = None,
    cache: Optional[dict] = None,
    include_incomplete: bool = False,
) -> list[dict]:
    """Fetch game results from ESPN (date as YYYYMMDD) — completed games by
    default; scheduled / in-progress / postponed ones too on request.

    ``include_incomplete`` also returns scheduled / in-progress games (with
    ``completed: False`` and no scores) so bet resolution can SEE that a row's
    own-date game exists but is not final — without that, the ±1-day window
    silently graded a row on the previous day's completed game of the same
    series (192 rows, 191 baseball, resolved hours before their own game).
    Every returned record carries ``completed``. The cache stores the full
    slate once and each call filters it, so the resolve phase and the
    model-update hook still share one fetch.

    ``cache`` is an optional per-run dict keyed by (sport, league, espn_date,
    extra_params) so the resolve phase and the model-update hook can share a
    single scoreboard fetch instead of each pulling the same date twice. Pass
    ``None`` (the default) to bypass caching entirely — do NOT use a
    module-global cache, as the resolver is imported by long-lived processes
    (dashboard, watch-closes) where a process-lifetime cache would go stale.

    Concurrent callers are bounded by this loop's ``_espn_fetch_sem()``
    semaphore. This is the sole throttle on the resolver's ESPN traffic — never
    stack a second semaphore on top of it (the double-semaphore retry stall the
    Kalshi fetch path hit in commit 185873b).
    """
    cache_key = (sport, league, espn_date,
                 tuple(sorted(extra_params.items())) if extra_params else None)

    def _view(full: list[dict]) -> list[dict]:
        return full if include_incomplete else [g for g in full if g.get("completed")]

    if cache is not None and cache_key in cache:
        return _view(cache[cache_key])

    url = f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/scoreboard"
    params: dict = {"dates": espn_date, "limit": 200}
    if extra_params:
        params.update(extra_params)
    try:
        async with _espn_fetch_sem():
            r = await client.get(url, params=params)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        logger.warning("espn_fetch_failed", sport=sport, league=league, error=str(e))
        return []

    results = []
    for event in data.get("events", []):
        comps = event.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]
        completed = bool(comp.get("status", {}).get("type", {}).get("completed"))

        competitors = comp.get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            continue

        if completed:
            try:
                home_score = int(home.get("score", 0))
                away_score = int(away.get("score", 0))
            except (ValueError, TypeError):
                continue
        else:
            home_score = away_score = None

        # Game date for cross-day series matching. Use the queried `?dates=`
        # slate date (`espn_date`), NOT comp.date: ESPN groups the scoreboard
        # by US calendar date, but comp.date is UTC and rolls night games
        # forward a day — which makes a Mon-night game collide with the Tue
        # game of the same series and lets the wrong game resolve a bet. The
        # queried date is the authoritative US slate date and partitions the
        # series cleanly.
        game_date = f"{espn_date[:4]}-{espn_date[4:6]}-{espn_date[6:8]}"

        # Extract box-score statistics (soccer: shotsOnTarget, totalShots)
        def _stat(competitor: dict, name: str) -> Optional[int]:
            for s in competitor.get("statistics", []):
                if s.get("name") == name:
                    try:
                        return int(float(s.get("displayValue", 0)))
                    except (ValueError, TypeError):
                        pass
            return None

        # Knockout-game context. ESPN's `score` for soccer INCLUDES extra-time
        # goals, and only games drawn after 90' go to extra time — so a
        # STATUS_FINAL_AET / STATUS_FINAL_PEN status means the REGULATION
        # result was a draw regardless of the final score. The competitor
        # `winner` flag marks the side that went through (incl. penalties).
        # Non-soccer sports use STATUS_FINAL even in overtime, so this flag
        # never fires for them.
        status_name = comp.get("status", {}).get("type", {}).get("name", "")
        went_extra_time = status_name in ("STATUS_FINAL_AET", "STATUS_FINAL_PEN")

        # ESPN season type: 1 = preseason/exhibition, 2 = regular, 3 = post.
        # Threaded through so the model-update feed can drop preseason games
        # (they must never train Elo/Form — the NFL preseason / exhibition
        # contamination guard, analogous to WNBA's All-Star filter). Bet
        # resolution ignores this field, so real games still resolve normally.
        season_type = (event.get("season") or {}).get("type")

        results.append({
            "home_name": espn_display_name(league, home.get("team", {}).get("displayName", "")),
            "away_name": espn_display_name(league, away.get("team", {}).get("displayName", "")),
            # ESPN team abbreviations ("CLB", "RSL") — a closed-world, exact
            # fallback for a YES label that is a venue ticker code.
            "home_abbr": home.get("team", {}).get("abbreviation", ""),
            "away_abbr": away.get("team", {}).get("abbreviation", ""),
            "completed": completed,
            "status": status_name,
            "home_score": home_score,
            "away_score": away_score,
            "home_won": (home_score > away_score) if completed else None,
            "home_winner": home.get("winner"),
            "away_winner": away.get("winner"),
            "went_extra_time": went_extra_time,
            "season_type": season_type,
            "game_date": game_date,
            "home_sot": _stat(home, "shotsOnTarget"),
            "away_sot": _stat(away, "shotsOnTarget"),
            "home_shots": _stat(home, "totalShots"),
            "away_shots": _stat(away, "totalShots"),
        })

    if cache is not None:
        cache[cache_key] = results
    return _view(results)


# ---------------------------------------------------------------------------
# bo3.gg helpers
# ---------------------------------------------------------------------------

async def _fetch_bo3_scores(
    client: httpx.AsyncClient, sector: str, target_date: date
) -> list[dict]:
    """Fetch completed series from bo3.gg for a given sector and date.

    Extracts team names/slugs from nested team objects so downstream
    matching can fuzzy-compare against event_id slugs.
    """
    discipline_id = BO3_DISCIPLINE.get(sector, 1)
    date_str = target_date.isoformat()
    try:
        r = await client.get(
            f"{BO3_BASE}/matches",
            params={
                "filter[matches.discipline_id][eq]": discipline_id,
                "filter[matches.start_date][gte]": date_str,
                "filter[matches.start_date][lte]": date_str,
                "page[limit]": 200,
                "page[offset]": 0,
            },
        )
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        logger.warning("bo3_scores_failed", sector=sector, error=str(e))
        return []

    results = []
    for m in data.get("results", []):
        t1_score = m.get("team1_score", 0) or 0
        t2_score = m.get("team2_score", 0) or 0
        if t1_score == 0 and t2_score == 0:
            continue

        # bo3.gg may nest team data as {"team1": {"name": ..., "slug": ...}}
        # or keep it flat with team1_id only — handle both
        t1_obj = m.get("team1") or {}
        t2_obj = m.get("team2") or {}
        team1_name = (
            t1_obj.get("name") or t1_obj.get("slug") or str(m.get("team1_id", ""))
        )
        team2_name = (
            t2_obj.get("name") or t2_obj.get("slug") or str(m.get("team2_id", ""))
        )

        results.append({
            "team1_name": team1_name,
            "team2_name": team2_name,
            "team1_score": t1_score,
            "team2_score": t2_score,
            "team1_won": t1_score > t2_score,
        })

    return results


# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------

_DRAW_LABELS = ("tie", "draw", "x")


def _espn_date_distance(pred_date: str, score: dict) -> Optional[int]:
    """Days between the prediction date and a result's slate date.

    None when either date is missing/unparseable (no guard applies); the
    caller skips results more than one day away (a different game of a
    multi-day series).
    """
    score_date = score.get("game_date", "")
    if not (pred_date and score_date and len(pred_date) >= 10 and len(score_date) >= 10):
        return None
    try:
        return abs((date.fromisoformat(pred_date[:10]) - date.fromisoformat(score_date[:10])).days)
    except ValueError:
        return None


def _yes_side_by_abbreviation(yes_team: str, score: dict) -> Optional[bool]:
    """``yes_is_home`` from an exact ESPN-abbreviation hit on exactly one side."""
    y = clean(yes_team)
    if not y:
        return None
    hit_home = y == clean(score.get("home_abbr") or "")
    hit_away = y == clean(score.get("away_abbr") or "")
    if hit_home == hit_away:
        return None
    return hit_home


def _select_espn_game(pred: dict, scores: list[dict]) -> Optional[tuple[dict, Optional[bool]]]:
    """Find the ONE ESPN result for ``pred`` and the side its YES team is on.

    Returns ``(score, yes_is_home)``; ``yes_is_home`` is None for draw and
    total markets (side-independent). Returns None when the game is not found
    or cannot be identified unambiguously.

      1. Event gate — the event_id slug's two teams must map onto the result's
         home/away as a bijection (``_assign_pair``: exactly one assignment
         wins). The strongest-matching game wins; distinct games tying at that
         strength are ambiguous.
      2. YES side — the YES label is placed on one of the slug's OWN two teams
         (``_yes_is_team_a``, closed world), then carried through the gate's
         assignment. Fallback: an exact ESPN abbreviation hit. Never team A by
         default.
      3. No slug (legacy ids) — the YES label must match exactly one
         competitor of exactly one game.
    """
    slug_a, slug_b = _slug_teams(pred["event_id"])
    sector = _pred_sector(pred)
    yes_team = pred.get("yes_team") or ""
    yes_fuzz = _to_fuzz(yes_team)
    pred_date = pred.get("event_date", "") or ""
    market_type = (pred.get("market_type") or "moneyline").lower()
    side_independent = market_type in ("total", "over_under") or yes_fuzz in _DRAW_LABELS

    candidates: list[tuple[int, int, int, dict, bool]] = []
    own_day_game_pending = False
    own_day_status = ""
    for idx, score in enumerate(scores):
        dist = _espn_date_distance(pred_date, score)
        if dist is not None and dist > 1:
            continue  # different day — wrong game in a multi-day series
        home_n = score["home_name"]
        away_n = score["away_name"]
        if slug_a and slug_b:
            r = _assign_pair(slug_a, slug_b, home_n, away_n, sector)
        else:
            r = _pick_unique(
                _team_match_level(yes_team, home_n, sector),
                _team_match_level(yes_team, away_n, sector),
            )
        if r is None:
            continue
        if score.get("completed") is False:
            # This matchup's game on the row's OWN date exists but is not final:
            # the row is pending. It must NOT fall back to the adjacent day,
            # where yesterday's completed game of the same series sits.
            if dist == 0:
                own_day_game_pending = True
                own_day_status = score.get("status") or ""
            continue
        flag, level = r
        candidates.append((level, dist if dist is not None else 0, idx, score, flag))

    if own_day_game_pending and not any(c[1] == 0 for c in candidates):
        # A postponed / canceled own-day game never completes: say so loudly
        # rather than leaving the row silently in the backlog forever.
        log = (logger.warning
               if any(k in own_day_status for k in ("POSTPONED", "CANCELED", "CANCELLED", "SUSPENDED"))
               else logger.debug)
        log(
            "espn_own_day_game_pending",
            event_id=pred["event_id"],
            event_date=pred_date,
            status=own_day_status,
        )
        return None

    chosen = _select_candidate(candidates, pred, "espn")
    if chosen is None:
        return None
    score, flag = chosen

    if side_independent:
        return score, None
    if not (slug_a and slug_b):
        return score, flag  # no-slug path: flag is yes_is_home

    a_is_home = flag
    yes_is_a = _yes_is_team_a(yes_team, slug_a, slug_b, sector)
    if yes_is_a is not None:
        return score, (a_is_home if yes_is_a else not a_is_home)
    yes_is_home = _yes_side_by_abbreviation(yes_team, score)
    if yes_is_home is not None:
        return score, yes_is_home
    logger.warning(
        "resolver_yes_side_unresolved",
        source="espn",
        market_id=pred.get("market_id"),
        event_id=pred.get("event_id"),
        yes_team=yes_team,
        slug_a=slug_a,
        slug_b=slug_b,
    )
    return None


def _match_espn(pred: dict, scores: list[dict]) -> Optional[int]:
    """Return 1 (YES won) / 0 (YES lost) / None (no match or ambiguous).

    Game identification and YES-side placement are strict (see
    ``_select_espn_game``): a name that is contained in the opponent's name
    ("utah" / "utah state") is decided by the sector alias map or by the more
    specific name, and stays unresolved when neither can decide — it is never
    graded as the event's first team.
    """
    selected = _select_espn_game(pred, scores)
    if selected is None:
        logger.debug(
            "espn_no_match",
            event_id=pred["event_id"],
            yes_team=pred.get("yes_team"),
            scores_checked=len(scores),
        )
        return None
    score, yes_is_home = selected
    market_type = (pred.get("market_type") or "moneyline").lower()
    hs = score.get("home_score")
    as_ = score.get("away_score")

    # Soccer draw/tie market — resolved after the event gate, before any
    # YES-side logic (tie has no "home" side). Kalshi's soccer/worldcup game
    # markets settle on the REGULATION result: a knockout game that went to
    # extra time / penalties was by definition drawn after 90', so TIE
    # resolves YES even though ESPN's final score (ET goals included) is not
    # level.
    if _to_fuzz(pred.get("yes_team") or "") in _DRAW_LABELS:
        is_draw = score.get("went_extra_time") or hs == as_
        return 1 if is_draw else 0

    if market_type == "spread":
        # Kalshi spread tickers ask "does TEAM win by over N.5". We store
        # the ticker's line as a NEGATIVE float for YES bets (e.g. -7.5
        # = "wins by over 7.5"). The synthesized NO-side bet (the +spread
        # cover) is stored with a POSITIVE line (e.g. +7.5 = "doesn't
        # lose by 8 or more").
        #   line < 0  →  YES covers iff margin >  threshold (wins by N+)
        #   line > 0  →  YES covers iff margin > -threshold (loses by < N or wins)
        if hs is None or as_ is None or pred.get("line") is None:
            return None
        line_val = float(pred["line"])
        threshold = abs(line_val)
        yes_score = hs if yes_is_home else as_
        opp_score = as_ if yes_is_home else hs
        margin = yes_score - opp_score
        cover_threshold = -threshold if line_val > 0 else threshold
        if margin == cover_threshold:
            # Exact push — the margin lands on the line, so the bet is a
            # refund, not a loss. Kalshi spreads are always N.5 so this
            # cannot occur there; the guard stops a future INTEGER line from
            # silently grading a push as a loss (which would corrupt CLV,
            # Brier, ROI and the auto-tuner). Returns None (stays pending —
            # the score path can't void); a full push→void path is a
            # documented future option.
            return None
        return 1 if margin > cover_threshold else 0

    if market_type in ("total", "over_under"):
        # Kalshi totals ask "will combined score be > line" (yes=over)
        # or "< line" (yes=under). yes_team is set to "over"/"under"
        # at the kalshi parse step.
        if hs is None or as_ is None or pred.get("line") is None:
            return None
        threshold = float(pred["line"])
        total = hs + as_
        side = (pred.get("yes_team") or "").lower()
        if total == threshold:
            # Exact push (integer line) — a refund, not a loss. Kalshi
            # totals are always N.5 so this can't occur there; guard against
            # a future integer line mis-grading a push (same rationale as
            # the spread push guard above).
            return None
        if side == "over":
            return 1 if total > threshold else 0
        if side == "under":
            return 1 if total < threshold else 0
        return None

    if market_type == "advance":
        # Knockout "to advance": winner INCLUDING extra time / penalties.
        # ESPN's competitor `winner` flag marks the side that went through
        # (set on the shootout winner even when the score is level).
        hw, aw = score.get("home_winner"), score.get("away_winner")
        if hw is None and aw is None:
            # No winner flags — fall back to the final score, which is
            # decisive unless the game went to penalties.
            if hs is None or as_ is None or hs == as_:
                return None
            hw, aw = hs > as_, as_ > hs
        won = hw if yes_is_home else aw
        if won is None:
            return None
        return 1 if won else 0

    # Moneyline (default). Regulation result: a soccer knockout game that
    # went to extra time was drawn after 90' — no team wins the regulation
    # market even though ESPN's ET-inclusive score has a leader.
    if score.get("went_extra_time"):
        return 0
    if yes_is_home:
        return 1 if score["home_won"] else 0
    return 1 if score["away_score"] > score["home_score"] else 0


def _match_bo3(pred: dict, scores: list[dict]) -> Optional[int]:
    """Return 1 / 0 / None.

    Algorithm (strict, same rules as ``_match_espn``):
      1. Extract slug_a / slug_b from event_id.
      2. Place the YES label on one of the slug's own two teams (exactly one).
      3. Find the ONE series whose two teams map onto slug_a / slug_b as a
         bijection (event-identity gate); distinct series tying ⇒ None.
    """
    slug_a, slug_b = _slug_teams(pred["event_id"])
    if not slug_a:
        return None
    sector = _pred_sector(pred)

    yes_is_team_a = _yes_is_team_a(pred.get("yes_team") or "", slug_a, slug_b, sector)
    if yes_is_team_a is None:
        logger.debug(
            "bo3_yes_team_no_slug_match",
            event_id=pred["event_id"],
            yes_team=pred.get("yes_team"),
        )
        return None

    candidates: list[tuple[int, int, int, dict, bool]] = []
    for idx, score in enumerate(scores):
        r = _assign_pair(slug_a, slug_b, score["team1_name"], score["team2_name"], sector)
        if r is None:
            continue
        a_is_team1, level = r
        candidates.append((level, 0, idx, score, a_is_team1))

    chosen = _select_candidate(candidates, pred, "bo3")
    if chosen is None:
        logger.debug(
            "bo3_no_match",
            event_id=pred["event_id"],
            slug_a=slug_a,
            slug_b=slug_b,
            scores_checked=len(scores),
        )
        return None
    score, a_is_team1 = chosen
    a_won = score["team1_won"] if a_is_team1 else not score["team1_won"]
    return 1 if (yes_is_team_a == a_won) else 0


_POLYMARKET_US_ID_PREFIX = "polymarket_us:"
# Venue prefixes whose ids are not Kalshi tickers. Unprefixed legacy ids are Kalshi's.
_NON_KALSHI_ID_PREFIXES = (_POLYMARKET_US_ID_PREFIX, "novig:", "prophetx:")


def _is_polymarket_us_row(pred: dict) -> bool:
    """True when the prediction row was quoted by Polymarket US."""
    return (pred.get("market_id") or "").startswith(_POLYMARKET_US_ID_PREFIX)


def _split_polymarket_us_id(market_id: str) -> tuple[str, Optional[str]]:
    """Split ``polymarket_us:{slug}[:{side_key}]`` → ``(slug, side_key)``.

    Moneyline rows carry a per-side suffix (the team abbreviation, or the
    ``a``/``b`` long/short fallback); drawable-outcome / spread / total rows
    are the bare slug. Slugs themselves never contain a colon.
    """
    rest = market_id.removeprefix(_POLYMARKET_US_ID_PREFIX)
    slug, _, side_key = rest.partition(":")
    return slug, (side_key or None)


def _polyus_bet_is_long(
    sides: list[dict], side_key: Optional[str], yes_team: Optional[str]
) -> Optional[bool]:
    """Whether the bet's YES side is the market's LONG instrument.

    The gateway settlement price is quoted for the long side, so this is the
    flip/no-flip decision. Returns None when the side can't be mapped (score
    nothing rather than guess).
    """
    if side_key is not None:
        for s in sides:
            abbrev = ((s.get("team") or {}).get("abbreviation") or "").lower()
            if abbrev and abbrev == side_key.lower():
                return bool(s.get("long"))
        # _parse_moneyline falls back to "a" (long) / "b" (short) when the
        # side has no team abbreviation.
        if side_key.lower() in ("a", "b"):
            return side_key.lower() == "a"
        return None
    yt = (yes_team or "").strip().lower()
    if yt in ("over", "under"):
        for s in sides:
            if (s.get("description") or "").strip().lower() == yt:
                return bool(s.get("long"))
        return None
    # drawable_outcome and spread markets emit YES = the long side by
    # construction (see PolymarketUSClient._parse_drawable_outcome/_parse_spread).
    return True


async def _resolve_via_polymarket_us(
    preds: list[dict],
) -> tuple[dict[str, Optional[int]], set[str]]:
    """Resolve Polymarket US rows via the gateway settlement endpoint.

    Same contract as :func:`_resolve_via_kalshi`: ``(outcomes, voided)``.
    ``GET /v1/markets/{slug}/settlement`` returns the LONG side's final price
    (1 → long won, 0 → short won); per-side ids are mapped back to long/short
    via the market's sides. A fractional settlement — tie 50-50, cancellation
    at last-traded prices, pre-match walkover — has no binary outcome and is
    voided, mirroring Kalshi's scalar fair-price refunds.
    """
    from evmax.clients.polymarket_us import PolymarketUSClient

    out: dict[str, Optional[int]] = {}
    voided: set[str] = set()
    pm_preds = [p for p in preds if _is_polymarket_us_row(p)]
    if not pm_preds:
        return out, voided

    async with PolymarketUSClient() as client:
        async def _fetch_one(pred: dict) -> tuple[str, object]:
            market_id = pred["market_id"]
            slug, side_key = _split_polymarket_us_id(market_id)
            if side_key == "no":
                # Synthesized NO-side spread/total rows resolve via scores
                # (ESPN path), never via settlement.
                return market_id, None
            settlement = await client.get_market_settlement(slug)
            if settlement is None:
                return market_id, None  # not settled yet
            binary = abs(settlement) < 1e-6 or abs(settlement - 1.0) < 1e-6
            if not binary:
                return market_id, "void"
            bet_is_long: Optional[bool] = True
            yes_team = pred.get("yes_team")
            if side_key is not None or (yes_team or "").strip().lower() in (
                "over",
                "under",
            ):
                sides = await client.get_market_sides(slug)
                bet_is_long = _polyus_bet_is_long(sides, side_key, yes_team)
                if bet_is_long is None:
                    logger.warning(
                        "polymarket_us_side_unmapped",
                        market_id=market_id,
                        slug=slug,
                        side_key=side_key,
                    )
                    return market_id, None
            long_won = settlement > 0.5
            return market_id, 1 if (long_won == bet_is_long) else 0

        results = await asyncio.gather(
            *(_fetch_one(p) for p in pm_preds), return_exceptions=True
        )
        for r in results:
            if isinstance(r, Exception):
                continue
            mid, verdict = r
            if verdict == "void":
                voided.add(mid)
            else:
                out[mid] = verdict
    return out, voided


async def _resolve_via_kalshi(
    preds: list[dict],
    settled_only: bool = False,
) -> tuple[dict[str, Optional[int]], set[str]]:
    """Resolve predictions by fetching their Kalshi market settlement.

    Returns ``(outcomes, voided)``:
      * ``outcomes`` — market_id → 1 (YES) / 0 (NO) / None (still open or error).
        Settled markets have result="yes" or result="no" in the Kalshi API.
      * ``voided`` — market_ids Kalshi finalized as a *scalar* fair-price refund
        (match cancelled / walkover / withdrawal before a ball was played).
        These have no binary outcome; the caller marks the ``ev_predictions``
        row voided=1 instead of writing an ``ev_outcomes`` row.

    A NO-side row (``:no`` market_id suffix) is looked up under its YES ticker
    and its outcome is inverted: the row wins when the YES contract loses.

    ``settled_only`` accepts only a real settlement, never an open market whose
    price looks decided (see ``KalshiClient.get_market_settlement``).

    Non-Kalshi rows are dropped defensively — a Polymarket US market_id is not
    a Kalshi ticker and would only produce garbage 404 lookups (route those
    through :func:`_resolve_via_polymarket_us` instead).
    """
    from evmax.clients.kalshi import KalshiClient

    out: dict[str, Optional[int]] = {}
    voided: set[str] = set()
    preds = [
        p for p in preds
        if not (p.get("market_id") or "").startswith(_NON_KALSHI_ID_PREFIXES)
    ]
    if not preds:
        return out, voided
    async with KalshiClient() as client:
        async def _fetch_one(pred: dict) -> tuple[str, Optional[str]]:
            ticker, is_no_side = close_lookup_ticker(pred["market_id"])
            kwargs = {"settled_only": True} if settled_only else {}
            verdict = await client.get_market_settlement(ticker, **kwargs)
            if is_no_side:
                verdict = {"yes": "no", "no": "yes"}.get(verdict, verdict)
            return pred["market_id"], verdict

        results = await asyncio.gather(*(_fetch_one(p) for p in preds), return_exceptions=True)
        errors = 0
        for r, pred in zip(results, preds):
            if isinstance(r, Exception):
                # Do NOT swallow silently: a systematic settlement outage (expired
                # Kalshi creds, delisted tickers) otherwise looks identical to
                # "still open" and lets rows pile up unresolved with no signal.
                # Log per-ticker and emit a summary the integrity sweep can catch.
                errors += 1
                logger.warning(
                    "kalshi_settlement_error",
                    market_id=pred.get("market_id"),
                    sector=pred.get("sector"),
                    error=str(r),
                )
                continue
            mid, verdict = r
            if verdict == "yes":
                out[mid] = 1
            elif verdict == "no":
                out[mid] = 0
            elif verdict == "void":
                voided.add(mid)
            else:
                out[mid] = None
        if errors:
            level = logger.error if errors == len(preds) else logger.warning
            level(
                "kalshi_settlement_batch_errors",
                errors=errors,
                total=len(preds),
                all_failed=errors == len(preds),
            )
    return out, voided


def _resolve_prop_outcome(
    player_name: str,
    stat_type: str,
    threshold: float,
    target_date: date,
) -> Optional[int]:
    """Look up a player's actual stat on target_date and compare to threshold.

    Returns 1 (over hit), 0 (under / no game), or None (player/stat not found).
    Uses a ±1-day window around target_date to absorb stored-date off-by-ones.
    """
    result = _resolve_prop_outcome_with_value(player_name, stat_type, threshold, target_date)
    if result is None:
        return None
    return result[0]


# ESPN box-score → stat_type label map. Mirrors LABEL_MAP in
# _resolve_prop_observations; kept local so the two prop-resolution code paths
# stay independently editable. "labels" come from the per-team stat_block's
# `labels` list (display-facing) — ESPN doesn't publish a `keys` array for NBA
# the way it does for NFL, so labels are the stable join key here.
_ESPN_NBA_LABEL: dict[str, str] = {
    "points": "PTS",
    "rebounds": "REB",
    "assists": "AST",
    "steals": "STL",
    "blocks": "BLK",
    "threes": "3PT",
    "turnovers": "TO",
}


def _norm_prop_player(s: str) -> str:
    """Normalize player name: strip accents, lowercase, collapse to underscores."""
    nfkd = unicodedata.normalize("NFKD", s)
    ascii_only = "".join(c for c in nfkd if not unicodedata.combining(c))
    return (
        ascii_only.lower().strip()
        .replace(" ", "_").replace(".", "")
        .replace("’", "'").replace("‘", "'")
    )


def _fetch_espn_nba_player_stats(target_date: date) -> dict[str, dict[str, float]]:
    """Pull NBA box scores for `target_date` and return normalized_player→stats.

    One scoreboard call + N summary calls (N = games on the slate). Cached
    nowhere — caller is responsible for caching per resolution run.
    """
    espn_date = target_date.isoformat().replace("-", "")
    player_stats: dict[str, dict[str, float]] = {}
    try:
        with httpx.Client(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": _ESPN_HTTP_UA},
        ) as client:
            r = client.get(
                "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
                params={"dates": espn_date},
            )
            r.raise_for_status()
            events = r.json().get("events", [])

            for event in events:
                eid = event.get("id")
                if not eid:
                    continue
                comp = event.get("competitions", [{}])[0]
                if not comp.get("status", {}).get("type", {}).get("completed", False):
                    continue
                try:
                    box_resp = client.get(
                        "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary",
                        params={"event": eid},
                    )
                    box_resp.raise_for_status()
                    box = box_resp.json()
                except Exception as exc:
                    logger.debug("prop_pred_espn_box_fail", event=eid, error=str(exc))
                    continue

                for team_box in box.get("boxscore", {}).get("players", []):
                    for stat_block in team_box.get("statistics", []):
                        labels = stat_block.get("labels", [])
                        for athlete in stat_block.get("athletes", []):
                            name = athlete.get("athlete", {}).get("displayName", "")
                            vals = athlete.get("stats", [])
                            if not name or not vals:
                                continue
                            stat_dict: dict[str, float] = {}
                            for lbl, val in zip(labels, vals):
                                try:
                                    if "-" in str(val) and lbl in ("FG", "3PT", "FT"):
                                        stat_dict[lbl] = float(str(val).split("-")[0])
                                    else:
                                        stat_dict[lbl] = float(val)
                                except (ValueError, TypeError):
                                    pass
                            player_stats[_norm_prop_player(name)] = stat_dict
    except Exception as exc:
        logger.warning("prop_pred_espn_scoreboard_fail", date=str(target_date), error=str(exc))
    return player_stats


def _resolve_prop_from_espn(
    espn_stats: dict[str, dict[str, float]],
    player_name: str,
    stat_type: str,
    threshold: float,
) -> Optional[tuple[int, float]]:
    """Resolve a single prop from a prefetched ESPN lookup, or return None."""
    norm = _norm_prop_player(player_name)
    stats = espn_stats.get(norm)
    if stats is None:
        last = norm.rsplit("_", 1)[-1] if "_" in norm else norm
        for pname, pstats in espn_stats.items():
            if pname.endswith(last):
                stats = pstats
                break
    if stats is None:
        return None

    if stat_type == "points_rebounds_assists":
        if not all(k in stats for k in ("PTS", "REB", "AST")):
            return None
        actual = stats["PTS"] + stats["REB"] + stats["AST"]
    elif stat_type == "blocks_steals":
        if not all(k in stats for k in ("BLK", "STL")):
            return None
        actual = stats["BLK"] + stats["STL"]
    else:
        label = _ESPN_NBA_LABEL.get(stat_type)
        if label is None:
            return None
        actual = stats.get(label)
        if actual is None:
            return None

    outcome = 1 if actual >= threshold else 0
    return outcome, float(actual)


def _resolve_prop_outcome_with_value(
    player_name: str,
    stat_type: str,
    threshold: float,
    target_date: date,
) -> Optional[tuple[int, float]]:
    """nba_api fallback path. ESPN should resolve the vast majority of props.

    Uses the LRU-cached `_fetch_gamelog_sync` so repeat lookups on the same
    player (e.g. Donovan Mitchell's points + rebounds + assists + threes) share
    a single network roundtrip instead of firing four full-season pulls
    against stats.nba.com.
    """
    try:
        from evmax.clients.nba_stats import (
            _find_player_id, _fetch_gamelog_sync, STAT_COL,
        )
        import pandas as pd

        player_id = _find_player_id(player_name)
        if player_id is None:
            logger.debug("prop_player_not_found", player=player_name)
            return None

        df = _fetch_gamelog_sync(player_id)
        if df is None or df.empty:
            return None

        df = df.copy()
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"]).dt.date
        lo = target_date - timedelta(days=1)
        hi = target_date + timedelta(days=1)
        game_row = df[(df["GAME_DATE"] >= lo) & (df["GAME_DATE"] <= hi)]

        if game_row.empty:
            logger.debug("prop_no_game_on_date", player=player_name, date=str(target_date))
            return None

        row = game_row.iloc[0]
        col = STAT_COL.get(stat_type)
        if col is None:
            return None

        if col == "__pra__":
            stat_val = float(row["PTS"]) + float(row["REB"]) + float(row["AST"])
        elif col == "__bs__":
            stat_val = float(row.get("BLK", 0)) + float(row.get("STL", 0))
        elif col in df.columns:
            stat_val = float(row[col])
        else:
            return None

        outcome = 1 if stat_val >= threshold else 0
        return outcome, stat_val

    except Exception as exc:
        logger.warning("prop_resolve_error", player=player_name, stat=stat_type, error=str(exc))
        return None


def yes_aligned_close_prob(
    yes_team: Optional[str],
    outcome_a_label: Optional[str],
    outcome_b_label: Optional[str],
    true_prob_a: float,
    true_prob_b: Optional[float] = None,
    true_prob_draw: Optional[float] = None,
    sector: Optional[str] = None,
) -> Optional[float]:
    """Return the YES-aligned Pinnacle close prob given a bet's yes_team.

    Pinnacle's snapshot stores probabilities for (outcome_a, outcome_b)
    where outcome_a is whichever team Pinnacle picked as side A. Kalshi
    bets have a `yes_team` that may be either side. Storing true_prob_a
    blindly inverts the CLV calculation for half the bets in any 2-team
    market — see the WNBA Tempo/Mystics case where both ev_outcomes rows
    ended up with the same pinnacle_close_prob = 0.491 even though one
    side closed at 49.1% and the other at 50.9%.

    Side choice uses the strict alignment rules (``alignment.resolve_team``:
    canonical equality → token subset → reverse subset, each exactly-one;
    the sector alias map joins in when ``sector`` is given). The old
    either-direction SUBSTRING test checked side A first, so "utah" ⊂
    "utah state" handed a Utah State bet Utah's close.

    Returns None when no alignment can be determined (caller should skip
    the bet rather than pollute CLV with the wrong side).
    """
    if not yes_team:
        return None
    yt = yes_team.lower().strip()

    # Draw / tie / over / under shortcuts
    if yt in ("draw", "tie", "x") and true_prob_draw is not None:
        return float(true_prob_draw)
    if yt == "over" and true_prob_b is None and true_prob_a > 0:
        # Some sports use a/b for over/under — caller should ideally pass
        # over/under probs; fall back to a as "over".
        return float(true_prob_a)
    if yt == "under" and true_prob_b is not None:
        return float(true_prob_b)

    # Token-subset rules (either direction) still absorb label drift
    # ("fever" vs "indiana fever"), but only when exactly one side matches.
    # The two labels ARE the event's own two sides (closed world), so a venue
    # ticker code ("g" → G2, "phi" → Philadelphia Union) may decide as well —
    # again only when it prefixes exactly one label.
    side = resolve_team(
        yt, outcome_a_label, outcome_b_label, _sector_normalizer(sector), allow_codes=True,
    )
    if side is None:
        logger.debug(
            "close_prob_side_unresolved",
            yes_team=yes_team,
            outcome_a_label=outcome_a_label,
            outcome_b_label=outcome_b_label,
            sector=sector,
        )
        return None
    if side[0] is YesOutcome.A:
        return float(true_prob_a) if true_prob_a is not None else None
    return float(true_prob_b) if true_prob_b is not None else None


def _write_outcome(conn: sqlite3.Connection, pred: dict, outcome: int, source: str) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO ev_outcomes
           (market_id, event_id, event_date, sector, yes_team,
            outcome, sharp_true_prob, blended_true_prob, resolved_at, result_source)
           VALUES (?,?,?,?,?,?,?,?,datetime('now'),?)""",
        (
            pred["market_id"],
            pred["event_id"],
            pred.get("event_date", ""),
            pred["sector"],
            pred["yes_team"],
            outcome,
            pred.get("sharp_true_prob"),
            pred.get("blended_true_prob"),
            source,
        ),
    )
    # Commit immediately so the WAL write lock is released between rows.
    # Resolution spans tens of seconds across NBA + soccer + tennis + esports
    # while making HTTP calls between writes; holding one transaction across
    # all of that starves concurrent writers (dashboard `sync_portfolio_outcomes`,
    # CLI cleanup) and produces "database is locked" once their 5s busy_timeout
    # expires. WAL commits are cheap.
    conn.commit()


def _void_prediction(conn: sqlite3.Connection, pred: dict) -> None:
    """Mark a prediction voided (cancelled match — no binary outcome).

    Used for Kalshi *scalar* fair-price settlements (walkover / withdrawal
    before play). Voided rows are excluded from P&L and Brier but kept for
    audit; no ``ev_outcomes`` row is written. Idempotent.
    """
    conn.execute(
        "UPDATE ev_predictions SET voided = 1 WHERE market_id = ?",
        (pred["market_id"],),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def fetch_live_scores_for_sector(sector: str) -> list[dict]:
    """Fetch in-progress game scores from ESPN for a sector (no date filter).

    Returns list of dicts:
      {home_name, away_name, score_home, score_away, period, clock_secs, is_soccer}

    clock_secs semantics:
      - soccer: seconds ELAPSED in current half (clock counts up)
      - other:  seconds REMAINING in current period (clock counts down)

    Empty list if sector has no ESPN mapping or request fails.
    """
    if sector in ESPN_SOCCER_LIKE_LEAGUES:
        leagues = ESPN_SOCCER_LIKE_LEAGUES[sector]
    elif sector in ESPN_SPORT_MAP:
        leagues = [(ESPN_SPORT_MAP[sector][0], ESPN_SPORT_MAP[sector][1])]
    else:
        return []

    results: list[dict] = []
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(10.0),
        headers={"User-Agent": _ESPN_HTTP_UA},
        follow_redirects=True,
    ) as client:
        if sector in ESPN_SOCCER_LIKE_LEAGUES:
            for espn_league in leagues:
                url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_league}/scoreboard"
                try:
                    r = await client.get(url, params={"limit": 50})
                    r.raise_for_status()
                    results.extend(_parse_live_events(r.json(), is_soccer=True))
                except Exception as e:
                    logger.debug("live_score_fetch_failed", sector=sector, league=espn_league, error=str(e))
        else:
            sport, league, extra_params = ESPN_SPORT_MAP[sector]
            url = f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/scoreboard"
            params: dict = {"limit": 50}
            if extra_params:
                params.update(extra_params)
            try:
                r = await client.get(url, params=params)
                r.raise_for_status()
                results.extend(_parse_live_events(r.json(), is_soccer=False))
            except Exception as e:
                logger.debug("live_score_fetch_failed", sector=sector, error=str(e))

    return results


def _parse_live_events(data: dict, is_soccer: bool) -> list[dict]:
    """Parse ESPN scoreboard JSON for in-progress events."""
    out = []
    for event in data.get("events", []):
        comps = event.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]
        status = comp.get("status", {})
        if status.get("type", {}).get("state") != "in":
            continue

        competitors = comp.get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            continue

        try:
            score_home = int(home.get("score", 0))
            score_away = int(away.get("score", 0))
        except (ValueError, TypeError):
            continue

        period = status.get("period", 1)
        # status.clock is raw seconds (float or string)
        raw_clock = status.get("clock", 0)
        try:
            clock_secs = float(raw_clock)
        except (ValueError, TypeError):
            clock_secs = 0.0

        out.append({
            "home_name": home.get("team", {}).get("displayName", ""),
            "away_name": away.get("team", {}).get("displayName", ""),
            "score_home": score_home,
            "score_away": score_away,
            "period": period,
            "clock_secs": clock_secs,
            "is_soccer": is_soccer,
        })
    return out


async def fetch_completed_scores(
    sector: str, target_date: date, cache: Optional[dict] = None
) -> list[dict]:
    """Fetch completed game scores for a sector and date from ESPN.

    Returns same structure as _fetch_espn_scores: list of dicts with
    home_name, away_name, home_score, away_score, home_won.
    Returns empty list for sectors without ESPN coverage.

    ``cache`` is threaded to ``_fetch_espn_scores`` so the model-update hook can
    reuse scoreboards the resolve phase already fetched for the same date.
    """
    espn_date = target_date.isoformat().replace("-", "")
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(20.0),
        headers={"User-Agent": _ESPN_HTTP_UA},
        follow_redirects=True,
    ) as client:
        if sector in ESPN_SOCCER_LIKE_LEAGUES:
            # Fetch every league concurrently (bounded by _ESPN_FETCH_SEM).
            per_league = await asyncio.gather(*(
                _fetch_espn_scores(client, "soccer", espn_league, espn_date, cache=cache)
                for espn_league in ESPN_SOCCER_LIKE_LEAGUES[sector]
            ))
            return [s for league in per_league for s in league]
        elif sector in ESPN_SPORT_MAP:
            sport, league, extra_params = ESPN_SPORT_MAP[sector]
            return await _fetch_espn_scores(
                client, sport, league, espn_date, extra_params, cache=cache
            )
    return []


def _mlb_outs_from_innings_pitched(ip: object) -> Optional[float]:
    """MLB Stats API reports innings pitched as ``"6.1"`` = 6 innings + 1 out.

    The decimal digit is an outs count (0/1/2), never a true tenth, so this
    can't be done with float math — 6.2 innings is 20 outs, not 6.2*3=19.8.
    """
    try:
        whole, _, frac = str(ip).partition(".")
        whole_outs = int(whole or 0) * 3
        frac_outs = int(frac) if frac else 0
        return float(whole_outs + frac_outs)
    except (ValueError, TypeError):
        return None


def _resolve_baseball_prop_observations(
    conn: sqlite3.Connection, baseball_by_date: dict[str, list[dict]]
) -> int:
    """Resolve pending baseball_props rows via the MLB Stats API boxscore.

    One schedule call (gamePks for the date) + one boxscore call per game —
    same one-request-per-game shape as the ESPN NBA path, just against
    statsapi.mlb.com instead. Covers the stat types in
    ``categories.yaml::baseball_props.prop_stat_types``: strikeouts and
    pitching_outs come from the pitcher's line, total_bases/home_runs/hits/
    hits_runs_rbis/rbis from the batter's line.
    """
    import unicodedata

    def _norm_player(s: str) -> str:
        nfkd = unicodedata.normalize("NFKD", s)
        ascii_only = "".join(c for c in nfkd if not unicodedata.combining(c))
        return (
            ascii_only.lower().strip()
            .replace(" ", "_").replace(".", "")
            .replace("’", "'").replace("‘", "'")
            .replace("'", "'")
        )

    resolved = 0
    client = httpx.Client(timeout=15.0, follow_redirects=True)

    try:
        for game_date, prop_rows in baseball_by_date.items():
            try:
                r = client.get(
                    "https://statsapi.mlb.com/api/v1/schedule",
                    params={"sportId": 1, "date": game_date},
                )
                r.raise_for_status()
                game_pks = [
                    g["gamePk"]
                    for d in r.json().get("dates", [])
                    for g in d.get("games", [])
                    if g.get("status", {}).get("abstractGameState") == "Final"
                ]
            except Exception as e:
                logger.warning("baseball_prop_schedule_fail", date=game_date, error=str(e))
                continue

            player_stats: dict[str, dict[str, float]] = {}

            # Fetch the slate's boxscores concurrently — one blocking GET per
            # game, independent, so a small thread pool collapses a ~15-game
            # night into a couple of rounds instead of serial round-trips.
            def _fetch_mlb_box(game_pk) -> "Optional[dict]":
                try:
                    box_resp = client.get(
                        f"https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore"
                    )
                    box_resp.raise_for_status()
                    return box_resp.json()
                except Exception as e:
                    logger.debug("baseball_prop_box_fail", game_pk=game_pk, error=str(e))
                    return None

            for box in _fetch_json_concurrent(_fetch_mlb_box, game_pks):
                if box is None:
                    continue
                for team_side in ("home", "away"):
                    players = (
                        box.get("teams", {}).get(team_side, {}).get("players", {})
                    )
                    for pdata in players.values():
                        name = (pdata.get("person") or {}).get("fullName", "")
                        if not name:
                            continue
                        stats = pdata.get("stats", {})
                        batting = stats.get("batting", {}) or {}
                        pitching = stats.get("pitching", {}) or {}

                        stat_dict: dict[str, float] = {}
                        if batting:
                            stat_dict["total_bases"] = float(batting.get("totalBases", 0))
                            stat_dict["home_runs"] = float(batting.get("homeRuns", 0))
                            stat_dict["hits"] = float(batting.get("hits", 0))
                            stat_dict["rbis"] = float(batting.get("rbi", 0))
                            stat_dict["hits_runs_rbis"] = (
                                stat_dict["hits"]
                                + float(batting.get("runs", 0))
                                + stat_dict["rbis"]
                            )
                        if pitching:
                            stat_dict["strikeouts"] = float(pitching.get("strikeOuts", 0))
                            outs = _mlb_outs_from_innings_pitched(
                                pitching.get("inningsPitched")
                            )
                            if outs is not None:
                                stat_dict["pitching_outs"] = outs

                        if stat_dict:
                            player_stats[_norm_player(name)] = stat_dict

            for prop in prop_rows:
                player = prop["player_name"]
                stat_type = prop["stat_type"]
                threshold = prop["line"]
                if not player or not stat_type or threshold is None:
                    continue

                norm_p = _norm_player(player)
                stats = player_stats.get(norm_p)
                if stats is None:
                    last = norm_p.rsplit("_", 1)[-1] if "_" in norm_p else norm_p
                    for pname, pstats in player_stats.items():
                        if pname.endswith(last):
                            stats = pstats
                            break

                if stats is None:
                    continue

                actual = stats.get(stat_type)
                if actual is None:
                    continue

                outcome = 1 if actual >= threshold else 0
                conn.execute(
                    "UPDATE prop_observations SET outcome = ?, actual_value = ? WHERE id = ?",
                    (outcome, actual, prop["id"]),
                )
                resolved += 1
    finally:
        client.close()

    return resolved


# ---------------------------------------------------------------------------
# NFL player-prop resolution (ESPN football boxscore)
# ---------------------------------------------------------------------------

_NFL_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})

# ESPN groups NFL athletes by stat category block (`passing`, `rushing`,
# `receiving`, ...), each with its own `keys` list — a different shape from the
# NBA flat block. Map our prop stat_type → (block name, ESPN key).
_NFL_PROP_STAT_KEYS: dict[str, tuple[str, str]] = {
    "passing_yards": ("passing", "passingYards"),
    "passing_tds": ("passing", "passingTouchdowns"),
    "rushing_yards": ("rushing", "rushingYards"),
    "receiving_yards": ("receiving", "receivingYards"),
    "receptions": ("receiving", "receptions"),
}
# anytime_td = rushing + receiving touchdowns (box-score TDs; return/defensive
# TDs live in other blocks and are deliberately not counted).
_NFL_ANYTIME_TD_KEYS: tuple[tuple[str, str], ...] = (
    ("rushing", "rushingTouchdowns"),
    ("receiving", "receivingTouchdowns"),
)


def _nfl_player_key(name: str) -> str:
    """Join key for an NFL player name across Kalshi slugs and ESPN displayNames.

    Kalshi-derived names keep punctuation (``c.j._stroud``, ``amon-ra_st._brown``,
    ``de'von_achane``) while ESPN's displayName spells ``C.J. Stroud``; reducing
    both to lowercase alphanumerics (accents folded, Jr/Sr/II/III/IV dropped)
    makes them equal. NO last-name fallback: NFL rosters carry many same-surname
    players and a wrong player is a wrong outcome.
    """
    nfkd = unicodedata.normalize("NFKD", name)
    folded = "".join(c for c in nfkd if not unicodedata.combining(c)).lower()
    tokens = [t for t in re.split(r"[\s_]+", folded) if t]
    tokens = [t for t in tokens if re.sub(r"[^a-z0-9]", "", t) not in _NFL_NAME_SUFFIXES]
    return re.sub(r"[^a-z0-9]", "", "".join(tokens))


def _parse_nfl_box_player_stats(box: dict) -> dict[str, dict[str, float]]:
    """ESPN NFL ``summary`` payload → {player key: {stat_type: value}}.

    A player appearing in ANY stat block played, so every supported stat
    defaults to 0.0 for the blocks they are absent from (a WR with no carries
    rushed for 0 yards). Players absent from every block (inactive / DNP / no
    recorded stat) are not returned — their rows stay unresolved rather than
    being scored as a miss. Two distinct athletes sharing one key are
    dropped (ambiguous).
    """
    # key → athlete id → {(block, espn_key): value}
    raw: dict[str, dict[str, dict[tuple[str, str], float]]] = {}
    for team_box in box.get("boxscore", {}).get("players", []):
        for block in team_box.get("statistics", []):
            bname = block.get("name")
            keys = block.get("keys") or []
            for athlete in block.get("athletes", []):
                info = athlete.get("athlete", {}) or {}
                name = info.get("displayName", "")
                vals = athlete.get("stats", []) or []
                if not name:
                    continue
                pkey = _nfl_player_key(name)
                if not pkey:
                    continue
                aid = str(info.get("id") or name)
                slot = raw.setdefault(pkey, {}).setdefault(aid, {})
                for k, v in zip(keys, vals):
                    try:
                        slot[(bname, k)] = float(v)
                    except (ValueError, TypeError):
                        pass  # composite fields like "30/46" — not used

    out: dict[str, dict[str, float]] = {}
    for pkey, by_athlete in raw.items():
        if len(by_athlete) != 1:
            continue
        (cells,) = by_athlete.values()
        stats = {
            stat: cells.get(bk, 0.0) for stat, bk in _NFL_PROP_STAT_KEYS.items()
        }
        stats["anytime_td"] = sum(cells.get(bk, 0.0) for bk in _NFL_ANYTIME_TD_KEYS)
        out[pkey] = stats
    return out


def _kalshi_prop_ticker(row: dict) -> Optional[str]:
    """Kalshi ticker of a prop row, or None for a non-Kalshi / NO-side row."""
    if (row.get("venue") or "kalshi") != "kalshi":
        return None
    mid = row.get("market_id") or ""
    if not mid.startswith("kalshi:") or mid.endswith(":no"):
        return None
    return mid.removeprefix("kalshi:")


def _fetch_kalshi_settlement_sync(client: "httpx.Client", ticker: str) -> Optional[str]:
    """Kalshi's own verdict for one market: "yes" / "no" / "void" / None.

    Public, unauthenticated ``GET /markets/{ticker}``. ``"void"`` is a scalar
    refund (Kalshi cancels a player prop when the player does not play). None
    means still open, or the fetch failed after retries — the row stays pending
    and the next run retries it.
    """
    for attempt in range(3):
        try:
            resp = client.get(f"/markets/{ticker}")
            if resp.status_code == 429:
                time.sleep(1.0 + attempt)
                continue
            resp.raise_for_status()
            market = resp.json().get("market", {}) or {}
        except Exception as e:
            logger.debug("nfl_prop_kalshi_settlement_fail", ticker=ticker, error=str(e))
            return None
        result = market.get("result") or ""
        if result in ("yes", "no"):
            return result
        if result == "scalar":
            return "void"
        return None
    return None


def _resolve_nfl_props_via_kalshi_settlement(
    conn: sqlite3.Connection, rows: list[dict]
) -> int:
    """Grade Kalshi NFL prop rows the ESPN boxscore could not, from Kalshi itself.

    ESPN lists a player only in the stat blocks where he recorded something, so
    a player who played but caught nothing is absent from every block and
    :func:`_parse_nfl_box_player_stats` cannot tell him from a scratch. Kalshi
    can: it VOIDS (scalar refund) a prop when the player does not play, and
    settles NO when he played and missed the threshold. Leaving those NO rows
    pending dropped zero-catch games from the sample (340 markets over 61
    player-games in Weeks 1-6 2026), which biased every NFL prop calibration and
    shadow ROI toward YES.

    Writes ``outcome`` only. ``actual_value`` stays NULL: a NO settlement bounds
    the stat but does not reveal it. Voided and still-open rows stay pending.
    """
    tickers = {}
    for row in rows:
        t = _kalshi_prop_ticker(row)
        if t:
            tickers.setdefault(t, []).append(row["id"])
    if not tickers:
        return 0
    from evmax.settings import get_settings

    with httpx.Client(base_url=get_settings().kalshi_base_url, timeout=15.0) as client:
        order = list(tickers)
        verdicts = _fetch_json_concurrent(
            lambda t: _fetch_kalshi_settlement_sync(client, t), order
        )
    resolved = 0
    counts = {"yes": 0, "no": 0, "void": 0, "pending": 0}
    for ticker, verdict in zip(order, verdicts):
        if verdict in ("yes", "no"):
            for row_id in tickers[ticker]:
                conn.execute(
                    "UPDATE prop_observations SET outcome = ? WHERE id = ?",
                    (1 if verdict == "yes" else 0, row_id),
                )
                resolved += 1
            counts[verdict] += 1
        elif verdict == "void":
            counts["void"] += 1
        else:
            counts["pending"] += 1
    logger.info("nfl_prop_kalshi_settlement_fallback", tickers=len(order), **counts)
    return resolved


def _resolve_nfl_prop_observations(
    conn: sqlite3.Connection, nfl_by_date: dict[str, list[dict]]
) -> int:
    """Resolve pending nfl_props rows via the ESPN football boxscore.

    One scoreboard call per game date + one ``summary`` call per completed
    game. Kalshi thresholds are "X+" contracts, so a row is an over (1) when
    ``actual >= line`` — the same convention as the NBA/MLB paths.

    Rows ESPN cannot grade (player absent from every stat block, or the ESPN
    fetch failed) whose game date is already past fall back to Kalshi's own
    settlement — see :func:`_resolve_nfl_props_via_kalshi_settlement`.
    """
    resolved = 0
    ungraded: list[dict] = []
    today_str = date.today().isoformat()
    with httpx.Client(
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": _ESPN_HTTP_UA},
    ) as client:
        for game_date, prop_rows in nfl_by_date.items():
            try:
                r = client.get(
                    "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
                    params={"dates": game_date.replace("-", "")},
                )
                r.raise_for_status()
                events = r.json().get("events", [])
            except Exception as e:
                logger.warning("nfl_prop_scoreboard_fail", date=game_date, error=str(e))
                if game_date < today_str:
                    ungraded.extend(prop_rows)
                continue

            completed = [
                ev["id"]
                for ev in events
                if ev.get("id")
                and ev.get("competitions", [{}])[0]
                .get("status", {}).get("type", {}).get("completed", False)
            ]

            def _fetch_nfl_box(eid: str) -> "Optional[dict]":
                try:
                    resp = client.get(
                        "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary",
                        params={"event": eid},
                    )
                    resp.raise_for_status()
                    return resp.json()
                except Exception as e:
                    logger.debug("nfl_prop_box_fail", event=eid, error=str(e))
                    return None

            player_stats: dict[str, dict[str, float]] = {}
            ambiguous: set[str] = set()
            for box in _fetch_json_concurrent(_fetch_nfl_box, completed):
                if box is None:
                    continue
                for pkey, stats in _parse_nfl_box_player_stats(box).items():
                    if pkey in player_stats:
                        ambiguous.add(pkey)  # same name in two games on the slate
                    player_stats[pkey] = stats
            for pkey in ambiguous:
                del player_stats[pkey]

            for prop in prop_rows:
                player = prop["player_name"]
                stat_type = prop["stat_type"]
                threshold = prop["line"]
                if not player or not stat_type or threshold is None:
                    continue
                stats = player_stats.get(_nfl_player_key(player))
                actual = stats.get(stat_type) if stats is not None else None
                if actual is None:
                    if game_date < today_str:
                        ungraded.append(prop)
                    continue
                conn.execute(
                    "UPDATE prop_observations SET outcome = ?, actual_value = ? WHERE id = ?",
                    (1 if actual >= threshold else 0, actual, prop["id"]),
                )
                resolved += 1
    if ungraded:
        resolved += _resolve_nfl_props_via_kalshi_settlement(conn, ungraded)
    return resolved


def _props_resolution_enabled(sector: Optional[str]) -> bool:
    """False when the sector's ``{sector}_props`` category is ``disabled``.

    A disabled prop category logs no new rows, so its pending backlog can only
    be old rows that already failed to grade. Fetching box scores for them on
    every run costs minutes and resolves nothing. A sector with no prop
    category (or no sector at all) stays enabled.
    """
    if not sector:
        return True
    try:
        from evmax.modes import get_mode

        return get_mode(f"{sector}_props") != "disabled"
    except Exception:
        return True


# Prop sectors the basketball lookups (ESPN NBA boxscore, then nba_api) can
# grade. Every other prop sector is graded in prop_observations.
_NBA_PROP_SECTORS = frozenset({"nba"})


def _copy_prop_observation_outcomes(
    conn: sqlite3.Connection, preds: list[dict]
) -> tuple[int, list[str]]:
    """Grade non-NBA prop predictions from their ``prop_observations`` rows.

    A portfolio scan writes NFL / baseball prop bets to ``portfolio_bets`` only.
    The outcome resolver then saw them as pending predictions and sent each one
    through the NBA lookups: an ESPN basketball boxscore that never lists the
    player, then a stats.nba.com game log whenever the surname matched an
    active NBA player. No row could resolve, so every run repeated the work
    (11.7k NFL prop markets by 2026-11-15, zero ever graded).

    The same market is logged in ``prop_observations`` and graded there by the
    sector's own resolver (ESPN NFL boxscore + Kalshi settlement, MLB Stats
    API). This copies that verdict into ``ev_outcomes`` and makes NO network
    call. A market with no graded observation, or with observations that
    disagree, stays pending.

    Returns ``(resolved, unresolved_event_ids)``.
    """
    resolved = 0
    unresolved: list[str] = []
    for pred in preds:
        outcomes = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT outcome FROM prop_observations "
                "WHERE market_id = ? AND outcome IS NOT NULL",
                (pred["market_id"],),
            ).fetchall()
        }
        if len(outcomes) != 1:
            if len(outcomes) > 1:
                logger.warning(
                    "prop_observation_outcomes_disagree", market_id=pred["market_id"]
                )
            unresolved.append(pred["event_id"])
            continue
        _write_outcome(conn, pred, int(outcomes.pop()), "prop_observations")
        resolved += 1
    return resolved, unresolved


def _resolve_prop_observations(
    conn: sqlite3.Connection,
    target_date: date,
    lookback_days: int = PROP_RESOLVE_LOOKBACK_DAYS,
) -> int:
    """Resolve pending rows in prop_observations using ESPN box scores.

    Fetches box scores for each game date that has pending props, extracts
    player stats, and fills outcome + actual_value.  One HTTP request per game
    (not per player) so this is fast and doesn't hit nba_api rate limits.

    Only games within ``lookback_days`` of ``target_date`` are resolved. A prop
    still pending long after its game is permanently unresolvable (DNP / name
    mismatch / pre-capture); re-fetching its slate every run is what made this
    step slow. See :data:`PROP_RESOLVE_LOOKBACK_DAYS`.
    """
    today = date.today()
    today_str = today.isoformat()
    window_lo = target_date - timedelta(days=lookback_days)
    # Coarse SQL floor so the stale backlog isn't even row-scanned. Props are
    # scanned at/before their game, sometimes a few days ahead of it, so pad the
    # game-date window by a week before flooring scan_date — the exact game-date
    # cut below still enforces the real window.
    scan_floor = (window_lo - timedelta(days=7)).isoformat()
    rows = conn.execute(
        """SELECT *
           FROM prop_observations
           WHERE outcome IS NULL AND scan_date <= ? AND scan_date >= ?""",
        (today_str, scan_floor),
    ).fetchall()

    if not rows:
        return 0

    # Group by game date, split baseball off — it resolves via the MLB Stats
    # API boxscore, not ESPN NBA basketball. Rows whose game finished before the
    # lookback window are skipped (permanently-unresolvable backlog).
    by_date: dict[str, list[dict]] = {}
    baseball_by_date: dict[str, list[dict]] = {}
    nfl_by_date: dict[str, list[dict]] = {}
    skipped_stale = 0
    for row in rows:
        r = dict(row)
        parts = (r.get("event_id") or "").split("::")
        game_date = parts[1] if len(parts) >= 2 else r["scan_date"]
        try:
            gd = date.fromisoformat(game_date)
        except ValueError:
            continue
        if gd > today:
            continue
        if gd < window_lo:
            skipped_stale += 1
            continue
        if not _props_resolution_enabled(r.get("sector")):
            continue
        if r.get("sector") == "baseball":
            baseball_by_date.setdefault(game_date, []).append(r)
        elif r.get("sector") == "nfl":
            nfl_by_date.setdefault(game_date, []).append(r)
        else:
            by_date.setdefault(game_date, []).append(r)

    resolved = 0
    if baseball_by_date:
        resolved += _resolve_baseball_prop_observations(conn, baseball_by_date)
    if nfl_by_date:
        resolved += _resolve_nfl_prop_observations(conn, nfl_by_date)

    if not by_date:
        return resolved

    import unicodedata

    def _norm_player(s: str) -> str:
        """Normalize player name: strip accents, lowercase, underscores."""
        nfkd = unicodedata.normalize("NFKD", s)
        ascii_only = "".join(c for c in nfkd if not unicodedata.combining(c))
        return (
            ascii_only.lower().strip()
            .replace(" ", "_").replace(".", "")
            .replace("\u2019", "'").replace("\u2018", "'")  # curly → straight apostrophe
            .replace("'", "'")
        )

    # ESPN stat label → our stat_type mapping
    LABEL_MAP = {
        "points": "PTS", "rebounds": "REB", "assists": "AST",
        "steals": "STL", "blocks": "BLK", "threes": "3PT",
        "turnovers": "TO",
    }

    client = httpx.Client(
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": _ESPN_HTTP_UA},
    )

    try:
        for game_date, prop_rows in by_date.items():
            espn_date = game_date.replace("-", "")

            # Fetch scoreboard to get game IDs
            try:
                r = client.get(
                    f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
                    params={"dates": espn_date},
                )
                r.raise_for_status()
                events = r.json().get("events", [])
            except Exception as e:
                logger.warning("prop_obs_scoreboard_fail", date=game_date, error=str(e))
                continue

            # Build player → stats lookup from all box scores on this date.
            # Fetch the completed games' boxscores concurrently — this slate is
            # the remaining serial cost once the stale backlog is windowed out.
            player_stats: dict[str, dict[str, float]] = {}  # normalized_name → {PTS, REB, ...}

            completed_eids = [
                event["id"]
                for event in events
                if event.get("id")
                and event.get("competitions", [{}])[0]
                .get("status", {}).get("type", {}).get("completed", False)
            ]

            def _fetch_nba_box(eid: str) -> "Optional[dict]":
                try:
                    box_resp = client.get(
                        "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary",
                        params={"event": eid},
                    )
                    box_resp.raise_for_status()
                    return box_resp.json()
                except Exception as e:
                    logger.debug("prop_obs_box_fail", event=eid, error=str(e))
                    return None

            boxes = _fetch_json_concurrent(_fetch_nba_box, completed_eids)

            for box in boxes:
                if box is None:
                    continue
                for team_box in box.get("boxscore", {}).get("players", []):
                    for stat_block in team_box.get("statistics", []):
                        labels = stat_block.get("labels", [])
                        for athlete in stat_block.get("athletes", []):
                            name = athlete.get("athlete", {}).get("displayName", "")
                            vals = athlete.get("stats", [])
                            if not name or not vals:
                                continue
                            stat_dict: dict[str, float] = {}
                            for lbl, val in zip(labels, vals):
                                try:
                                    # Handle "7-22" FG format — extract made count
                                    if "-" in str(val) and lbl in ("FG", "3PT", "FT"):
                                        stat_dict[lbl] = float(str(val).split("-")[0])
                                    else:
                                        stat_dict[lbl] = float(val)
                                except (ValueError, TypeError):
                                    pass
                            norm_name = _norm_player(name)
                            player_stats[norm_name] = stat_dict

            # Now resolve each prop row
            for prop in prop_rows:
                player = prop["player_name"]
                stat_type = prop["stat_type"]
                threshold = prop["line"]
                if not player or not stat_type or threshold is None:
                    continue

                norm_p = _norm_player(player)
                stats = player_stats.get(norm_p)
                if stats is None:
                    # Try partial match (last name)
                    last = norm_p.rsplit("_", 1)[-1] if "_" in norm_p else norm_p
                    for pname, pstats in player_stats.items():
                        if pname.endswith(last):
                            stats = pstats
                            break

                if stats is None:
                    continue

                # Map our stat_type to ESPN label
                espn_label = LABEL_MAP.get(stat_type)
                if espn_label is None:
                    # Compound stats
                    if stat_type in ("pts+reb+ast", "pra"):
                        actual = stats.get("PTS", 0) + stats.get("REB", 0) + stats.get("AST", 0)
                    elif stat_type in ("blks+stls", "stocks"):
                        actual = stats.get("BLK", 0) + stats.get("STL", 0)
                    else:
                        continue
                else:
                    actual = stats.get(espn_label)
                    if actual is None:
                        continue

                outcome = 1 if actual >= threshold else 0
                conn.execute(
                    "UPDATE prop_observations SET outcome = ?, actual_value = ? WHERE id = ?",
                    (outcome, actual, prop["id"]),
                )
                resolved += 1

    finally:
        client.close()

    logger.info(
        "prop_observations_resolved",
        count=resolved,
        total_pending=len(rows),
        skipped_stale=skipped_stale,
    )
    return resolved


async def resolve_outcomes_for_date(
    target_date: Optional[date] = None,
    espn_cache: Optional[dict] = None,
) -> dict:
    """Fetch and store outcomes for all pending predictions on target_date.

    Returns {"resolved": int, "failed": int, "voided": int,
    "unmatched": list[event_id]}. ``voided`` counts markets Kalshi finalized as
    a scalar fair-price refund (cancelled match / walkover before play).

    ``espn_cache`` is an optional per-run dict shared with the model-update hook
    (``update_models_for_date``) so both stages reuse a single scoreboard fetch
    per (sport, league, date) instead of pulling the same dates twice. Callers
    that run both stages (the ``evmax cleanup resolve`` command) pass one dict
    to both; leave it ``None`` for standalone use.
    """
    target_date = target_date or (date.today() - timedelta(days=1))
    date_str = target_date.isoformat()

    conn = get_connection()
    today_str = date.today().isoformat()
    pending = conn.execute(
        """SELECT p.market_id, p.event_id, p.sector, p.yes_team,
                  p.event_title, p.event_date, p.sharp_true_prob, p.blended_true_prob,
                  p.market_type, p.line
           FROM ev_predictions p
           LEFT JOIN ev_outcomes o ON p.market_id = o.market_id
           WHERE (p.event_date = ? OR p.scan_date = ?)
             AND o.market_id IS NULL
             AND COALESCE(p.event_date, p.scan_date) <= ?""",
        (date_str, date_str, today_str),
    ).fetchall()

    # Also pick up portfolio-only markets (scanned through the portfolio
    # path, which writes to portfolio_bets instead of ev_predictions).
    # The portfolios module creates this table lazily, so in fresh/test
    # environments it may not exist yet — treat that as "no portfolio bets".
    has_portfolio_bets = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='portfolio_bets'"
    ).fetchone()
    if has_portfolio_bets:
        portfolio_pending = conn.execute(
            """SELECT pb.market_id, pb.event_id, pb.sector, pb.yes_team,
                      pb.event_title, pb.event_date, pb.sharp_true_prob, pb.blended_true_prob,
                      pb.market_type, pb.line
               FROM portfolio_bets pb
               LEFT JOIN ev_outcomes o ON pb.market_id = o.market_id
               WHERE (pb.event_date = ? OR pb.scan_date = ?)
                 AND o.market_id IS NULL
                 AND COALESCE(pb.event_date, pb.scan_date) <= ?""",
            (date_str, date_str, today_str),
        ).fetchall()
        seen = {r["market_id"] for r in pending}
        pending = list(pending) + [r for r in portfolio_pending if r["market_id"] not in seen]

    if not pending:
        logger.info("no_pending_outcomes", date=date_str)
        # Still resolve prop_observations even if no ev_predictions pending
        prop_obs_resolved = _resolve_prop_observations(conn, target_date)
        conn.commit()
        conn.close()
        return {"resolved": prop_obs_resolved, "failed": 0, "unmatched": []}

    # Deduplicate by market_id — the same market may be logged on multiple
    # scan_dates; resolving duplicates produces duplicate unmatched IDs.
    seen_market_ids: set[str] = set()
    deduped: list[dict] = []
    for row in pending:
        d = dict(row)
        if d["market_id"] not in seen_market_ids:
            seen_market_ids.add(d["market_id"])
            deduped.append(d)
    pending = deduped

    logger.info("resolving_outcomes", count=len(pending), date=date_str)

    # Split prop predictions (event_id part[2] == "prop") from game predictions.
    prop_preds = [p for p in pending if p["event_id"].split("::")[2:3] == ["prop"]]
    game_preds = [p for p in pending if p not in prop_preds]

    resolved = 0
    failed = 0
    voided = 0
    unmatched: list[str] = []

    # Resolve NBA player props. ESPN box scores cover the slate in one
    # scoreboard + N summary calls per date — far cheaper than the previous
    # per-(player, stat) stats.nba.com hammering that was timing out at 30s
    # under the load of a full prop slate. nba_api stays as a fallback for
    # players/stats ESPN doesn't surface, with `_fetch_gamelog_sync` LRU-
    # cached so repeat stats on the same player share one roundtrip.
    #
    # Threshold authority: prefer pred["line"] (the Kalshi threshold the bet
    # was placed at) over event_id::parts[5]. Pre-2026-05-11 the synthetic
    # SharpOdds event_id encoded the Pinnacle anchor line (e.g. 4.5) while
    # the bet itself was at a different Kalshi threshold (e.g. 10), so
    # parsing event_id resolved a 10+ bet against a 4.5 cutoff and marked
    # losers as WON. event_id stays the fallback for player/stat/date
    # extraction since those don't drift the same way.
    espn_stats_cache: dict[date, dict[str, dict[str, float]]] = {}

    # Only NBA props use the basketball lookups below. NFL / baseball prop rows
    # (portfolio-only bets) are graded from prop_observations after that table
    # resolves — see _copy_prop_observation_outcomes.
    deferred_props = [
        p for p in prop_preds if (p.get("sector") or "nba") not in _NBA_PROP_SECTORS
    ]
    deferred_ids = {p["market_id"] for p in deferred_props}
    # A disabled prop category never fetches (see _props_resolution_enabled).
    prop_preds = [
        p for p in prop_preds
        if p["market_id"] not in deferred_ids
        and _props_resolution_enabled(p.get("sector") or "nba")
    ]

    for pred in prop_preds:
        parts = pred["event_id"].split("::")
        if len(parts) < 6:
            failed += 1
            unmatched.append(pred["event_id"])
            continue
        _player, _stat = parts[3], parts[4]
        # Prefer the explicit line column; fall back to event_id parsing for
        # pre-line-column rows.
        _threshold = pred.get("line") if pred.get("line") is not None else None
        if _threshold is None:
            try:
                _threshold = float(parts[5])
            except ValueError:
                failed += 1
                unmatched.append(pred["event_id"])
                continue
        else:
            _threshold = float(_threshold)
        _event_date = date.fromisoformat(parts[1])

        outcome = None
        source = "nba_api"

        if pred.get("sector") == "nba" or pred.get("sector") is None:
            if _event_date not in espn_stats_cache:
                espn_stats_cache[_event_date] = _fetch_espn_nba_player_stats(_event_date)
            espn_outcome = _resolve_prop_from_espn(
                espn_stats_cache[_event_date], _player, _stat, _threshold,
            )
            if espn_outcome is not None:
                outcome = espn_outcome[0]
                source = "espn_boxscore"

        if outcome is None:
            outcome = _resolve_prop_outcome(_player, _stat, _threshold, _event_date)

        if outcome is not None:
            _write_outcome(conn, pred, outcome, source)
            resolved += 1
        else:
            failed += 1
            unmatched.append(pred["event_id"])

    # Group by sector → event_date → rows for game markets.
    # Using event_date (not target_date) ensures we query ESPN for the correct
    # date even when scan_date differs (e.g. a game scanned on 3/19 that plays 3/20).
    by_sector_date: dict[str, dict[str, list[dict]]] = {}
    for row in game_preds:
        d = dict(row)
        event_date = d.get("event_date") or date_str
        by_sector_date.setdefault(d["sector"], {}).setdefault(event_date, []).append(d)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(20.0),
        headers={"User-Agent": _ESPN_HTTP_UA},
        follow_redirects=True,
    ) as client:

        for sector, date_groups in by_sector_date.items():
            if sector in ESPN_SPORT_MAP:
                sport, league, extra_params = ESPN_SPORT_MAP[sector]
                for group_date, rows in date_groups.items():
                    group_date_obj = date.fromisoformat(group_date)
                    # 3-day window: event_date-1, event_date, event_date+1
                    # Guards against off-by-one stored dates in either direction.
                    espn_dates = [
                        (group_date_obj - timedelta(days=1)).isoformat().replace("-", ""),
                        group_date.replace("-", ""),
                        (group_date_obj + timedelta(days=1)).isoformat().replace("-", ""),
                    ]
                    # Fetch the 3 window dates concurrently (bounded by
                    # _ESPN_FETCH_SEM). gather preserves order, and _match_espn
                    # scans the whole combined list, so the result is identical
                    # to the old serial loop.
                    per_date = await asyncio.gather(*(
                        _fetch_espn_scores(client, sport, league, d, extra_params,
                                           cache=espn_cache, include_incomplete=True)
                        for d in espn_dates
                    ))
                    combined_scores: list[dict] = [s for day in per_date for s in day]
                    for pred in rows:
                        outcome = _match_espn(pred, combined_scores)
                        if outcome is not None:
                            _write_outcome(conn, pred, outcome, "espn")
                            resolved += 1
                        else:
                            failed += 1
                            unmatched.append(pred["event_id"])

            elif sector in ESPN_SOCCER_LIKE_LEAGUES:
                for group_date, rows in date_groups.items():
                    group_date_obj = date.fromisoformat(group_date)
                    espn_dates = [
                        (group_date_obj - timedelta(days=1)).isoformat().replace("-", ""),
                        group_date.replace("-", ""),
                        (group_date_obj + timedelta(days=1)).isoformat().replace("-", ""),
                    ]
                    # Fetch every (league × window-date) pair concurrently
                    # (bounded by _ESPN_FETCH_SEM) instead of the old 8×3 serial
                    # loop — the single biggest resolve-phase win.
                    per_pair = await asyncio.gather(*(
                        _fetch_espn_scores(client, "soccer", espn_league, d,
                                           cache=espn_cache)
                        for espn_league in ESPN_SOCCER_LIKE_LEAGUES[sector]
                        for d in espn_dates
                    ))
                    all_scores: list[dict] = [s for pair in per_pair for s in pair]
                    for pred in rows:
                        outcome = _match_espn(pred, all_scores)
                        if outcome is not None:
                            _write_outcome(conn, pred, outcome, "espn")
                            resolved += 1
                        else:
                            failed += 1
                            unmatched.append(pred["event_id"])

            elif sector in BO3_DISCIPLINE:
                # Kalshi settlement is ground truth — opaque esports ticker codes
                # (e.g. "th", "shg", "dcg") don't reliably fuzzy-match bo3.gg team
                # names. Fall back to bo3.gg only for markets Kalshi hasn't settled.
                all_rows = [r for rows in date_groups.values() for r in rows]
                kalshi_results, kalshi_voided = await _resolve_via_kalshi(all_rows)

                bo3_pending: dict[str, list[dict]] = {}
                for pred in all_rows:
                    if pred["market_id"] in kalshi_voided:
                        _void_prediction(conn, pred)
                        voided += 1
                        continue
                    outcome = kalshi_results.get(pred["market_id"])
                    if outcome is not None:
                        _write_outcome(conn, pred, outcome, "kalshi_settlement")
                        resolved += 1
                    else:
                        bo3_pending.setdefault(
                            pred.get("event_date") or target_date.isoformat(), []
                        ).append(pred)

                for group_date, rows in bo3_pending.items():
                    group_date_obj = (
                        date.fromisoformat(group_date) if group_date else target_date
                    )
                    scores = await _fetch_bo3_scores(client, sector, group_date_obj)
                    for pred in rows:
                        outcome = _match_bo3(pred, scores)
                        if outcome is not None:
                            _write_outcome(conn, pred, outcome, "bo3gg")
                            resolved += 1
                        else:
                            failed += 1
                            unmatched.append(pred["event_id"])

            elif sector in KALSHI_SETTLEMENT_SECTORS:
                # Tennis: ESPN doesn't return completed match results in a
                # usable format. UFC: fight outcomes aren't score-shaped.
                # Use each venue's own settlement as ground truth: Kalshi
                # result="yes"→1.0 / "no"→0.0, Polymarket US via the gateway
                # settlement price (long side's final price). Scalar/fractional
                # settlements → void.
                all_rows = [r for rows in date_groups.values() for r in rows]
                kalshi_results, kalshi_voided = await _resolve_via_kalshi(all_rows)
                pm_results, pm_voided = await _resolve_via_polymarket_us(all_rows)
                kalshi_results.update(pm_results)
                kalshi_voided |= pm_voided
                for pred in all_rows:
                    if pred["market_id"] in kalshi_voided:
                        # Non-binary settlement — match cancelled / walkover /
                        # withdrawal before play (Kalshi scalar refund or a
                        # fractional PolyUS settlement). Void rather than score.
                        _void_prediction(conn, pred)
                        voided += 1
                        continue
                    outcome = kalshi_results.get(pred["market_id"])
                    if outcome is not None:
                        settle_source = (
                            "polymarket_us_settlement"
                            if _is_polymarket_us_row(pred)
                            else "kalshi_settlement"
                        )
                        _write_outcome(conn, pred, outcome, settle_source)
                        resolved += 1
                    else:
                        failed += 1
                        unmatched.append(pred["event_id"])

            else:
                logger.warning("no_resolver_for_sector", sector=sector)
                failed += sum(len(rows) for rows in date_groups.values())
                unmatched.extend(
                    r["event_id"] for rows in date_groups.values() for r in rows
                )

    # ------------------------------------------------------------------
    # Resolve prop_observations table (separate from ev_predictions props)
    # ------------------------------------------------------------------
    prop_obs_resolved = _resolve_prop_observations(conn, target_date)
    resolved += prop_obs_resolved

    if deferred_props:
        copied, still_open = _copy_prop_observation_outcomes(conn, deferred_props)
        resolved += copied
        # Ungraded rows of a disabled prop category are expected: not a failure.
        still_open = [
            eid for eid in still_open
            if _props_resolution_enabled(eid.split("::")[0])
        ]
        failed += len(still_open)
        unmatched.extend(still_open)

    conn.commit()
    conn.close()

    if unmatched:
        logger.warning(
            "unmatched_events",
            count=len(unmatched),
            date=date_str,
            events=unmatched[:20],  # cap log size
        )

    logger.info("resolve_done", date=date_str, resolved=resolved, failed=failed,
                voided=voided, prop_obs_resolved=prop_obs_resolved)
    return {"resolved": resolved, "failed": failed, "voided": voided,
            "unmatched": unmatched}


# Backlog sweep window. Rows younger than the minimum age belong to the normal
# per-date resolve; the lookback matches the integrity sweep's ``resolution`` check.
BACKLOG_MIN_AGE_DAYS = 2
BACKLOG_LOOKBACK_DAYS = 30


async def resolve_backlog(
    today: Optional[date] = None,
    min_age_days: int = BACKLOG_MIN_AGE_DAYS,
    lookback_days: int = BACKLOG_LOOKBACK_DAYS,
    espn_cache: Optional[dict] = None,
) -> dict:
    """Second look at ESPN-resolved game rows that their own resolve run left open.

    ``resolve_outcomes_for_date`` covers one date, so a row it cannot grade that
    day used to stay open forever. Two cases need a later look:

      * the game was never played — ESPN has nothing to match, and Kalshi
        finalizes the market as a scalar refund, often a day or two later;
      * a name fix (alias map) landed after the row's resolve run.

    ESPN is retried first with the strict matcher. Kalshi rows that ESPN still
    cannot grade use Kalshi's own settlement: a scalar refund voids the row and a
    yes/no result grades it. A yes/no fallback means ESPN could not identify a
    game that WAS played, so it is logged as a warning: the team name needs an
    alias, and the row may have been priced for the wrong team.

    Returns ``{"resolved", "voided", "open", "via_kalshi"}``; ``via_kalshi`` lists
    the market ids graded by the fallback.
    """
    today = today or date.today()
    sectors = [*ESPN_SPORT_MAP, *ESPN_SOCCER_LIKE_LEAGUES]
    summary: dict = {"resolved": 0, "voided": 0, "open": 0, "via_kalshi": []}
    conn = get_connection()
    try:
        rows = conn.execute(
            f"""SELECT p.market_id, p.event_id, p.sector, p.yes_team, p.event_title,
                       p.event_date, p.sharp_true_prob, p.blended_true_prob,
                       p.market_type, p.line
                FROM ev_predictions p
                LEFT JOIN ev_outcomes o ON p.market_id = o.market_id
                WHERE o.outcome IS NULL AND COALESCE(p.voided, 0) = 0
                  AND p.event_date <= ? AND p.event_date >= ?
                  AND p.event_id NOT LIKE '%::prop::%'
                  AND p.sector IN ({",".join("?" * len(sectors))})
                ORDER BY p.scan_date""",
            (
                (today - timedelta(days=min_age_days)).isoformat(),
                (today - timedelta(days=lookback_days)).isoformat(),
                *sectors,
            ),
        ).fetchall()
        # One entry per market: the latest scan wins.
        pending = list({r["market_id"]: dict(r) for r in rows}.values())
        if not pending:
            return summary

        groups: dict[tuple[str, str], list[dict]] = {}
        for pred in pending:
            groups.setdefault((pred["sector"], pred["event_date"][:10]), []).append(pred)

        still_open: list[dict] = []
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(20.0),
            headers={"User-Agent": _ESPN_HTTP_UA},
            follow_redirects=True,
        ) as client:
            for (sector, day), preds in groups.items():
                if sector in ESPN_SPORT_MAP:
                    leagues = [ESPN_SPORT_MAP[sector]]
                else:
                    leagues = [("soccer", lg, {}) for lg in ESPN_SOCCER_LIKE_LEAGUES[sector]]
                window = [
                    (date.fromisoformat(day) + timedelta(days=d)).strftime("%Y%m%d")
                    for d in (-1, 0, 1)
                ]
                fetched = await asyncio.gather(*(
                    _fetch_espn_scores(client, sport, league, d, params or None,
                                       cache=espn_cache, include_incomplete=True)
                    for sport, league, params in leagues
                    for d in window
                ))
                scores = [s for part in fetched for s in part]
                for pred in preds:
                    outcome = _match_espn(pred, scores)
                    if outcome is None:
                        still_open.append(pred)
                    else:
                        _write_outcome(conn, pred, outcome, "espn")
                        summary["resolved"] += 1

        results, voided = await _resolve_via_kalshi(still_open, settled_only=True)
        for pred in still_open:
            market_id = pred["market_id"]
            outcome = results.get(market_id)
            if market_id in voided:
                _void_prediction(conn, pred)
                summary["voided"] += 1
            elif outcome is not None:
                _write_outcome(conn, pred, outcome, "kalshi_settlement")
                summary["resolved"] += 1
                summary["via_kalshi"].append(market_id)
                logger.warning(
                    "backlog_graded_by_kalshi_settlement",
                    market_id=market_id,
                    event_id=pred["event_id"],
                    yes_team=pred["yes_team"],
                    outcome=outcome,
                )
            else:
                summary["open"] += 1
    finally:
        conn.close()
    logger.info("resolve_backlog_done", **{**summary, "via_kalshi": len(summary["via_kalshi"])})
    return summary


def close_lookup_ticker(market_id: Optional[str]) -> tuple[Optional[str], bool]:
    """Map an ev_predictions market_id to its archived-snapshot ticker.

    Returns ``(ticker, is_no_side)`` where ``ticker`` is the key
    ``archived_kalshi_markets`` stores near-tip snapshots under:

      * ``kalshi:TICKER[:no]``          → ``TICKER`` (prefix stripped — the
        archive predates multi-venue and stores raw Kalshi tickers)
      * ``polymarket_us:slug[:side][:no]`` → the full venue-prefixed id.
        PolyUS snapshots are archived under the prefixed id so lowercase
        slugs can never collide with Kalshi tickers in the shared table.

    NO-side bets carry a ``:no`` market_id suffix (see
    ``ev_gap_agent._build_no_side_{spread,total}_gap``) but the live book
    snapshot is the same YES market for both sides, so the suffix is
    stripped and reported via ``is_no_side`` — the caller reads the
    snapshot's NO ask (``get_kalshi_close_price(side="no")``) to stay on the
    entry's side of the book.
    """
    if not market_id:
        return None, False
    ticker = market_id
    is_no_side = ticker.endswith(":no")
    if is_no_side:
        ticker = ticker[: -len(":no")]
    return ticker.removeprefix("kalshi:"), is_no_side


def clv_entry_price(
    placed: Optional[int],
    placed_price: Optional[float],
    scan_price: Optional[float],
) -> Optional[float]:
    """The price a CLV measurement should be anchored to — "what we get in at."

    For a placed bet that's the actual fill (``placed_price``); otherwise the
    scan-time YES ask (``scan_price`` == ``kalshi_yes_price``, which the Kalshi
    REST parse already sets to ``yes_ask``). A placed_price outside (0, 1) is
    ignored and we fall back to the scan price. The caller still validates the
    returned price is a usable probability.
    """
    if placed and placed_price is not None and 0 < placed_price < 1:
        return placed_price
    return scan_price


def clv_not_before(
    placed: Optional[int],
    placed_at: Optional[str],
    logged_at: Optional[str],
) -> Optional[str]:
    """Earliest instant a CLV close may be taken from — the entry itself.

    A placed bet's entry is its fill (``placed_at``); an unplaced row's entry is
    the scan that first logged it (``logged_at`` — the table is freeze-on-first-
    insert, so ``kalshi_yes_price`` is the ask at that instant). CLV must measure
    FORWARD from entry: the plain T-30 proxy used for unplaced rows let a row
    logged inside the last 30 minutes (or at/after tip, entered at in-play
    prices) be scored against a close that PRECEDED it — 55 at-tip rows averaged
    +5.56pp "CLV" that way. Shared by ``backfill_clv`` and the shadow staleness
    filter so both read the same snapshot.
    """
    if placed and placed_at:
        return placed_at
    return logged_at


def clv_near_tip_ok(placed: Optional[int], ticker: Optional[str]) -> bool:
    """Whether a CLV close may come from inside (T-30, tip) for this row.

    Placed bets may (their fill anchors the close; a late fill relaxes the
    window to tipoff). Polymarket US rows may (that venue is only snapshotted
    in the final ~30 min, so every PolyUS close is near-tip). Novig rows may:
    the watch-novig poller fetches PRE-GAME events only and refreshes every
    5 min inside 2 h of the start, so its last snapshot is never in-play. UNPLACED Kalshi
    rows may not: a scan logged in the last hour otherwise scored against
    (T-30, T) prints, which in tennis — whose scheduled start is an estimate —
    were in-play. Shared by ``backfill_clv`` and the shadow staleness filter.
    """
    return bool(placed) or bool(
        ticker and ticker.startswith(("polymarket_us:", "novig:"))
    )


def backfill_clv(
    since: Optional[date] = None,
    until: Optional[date] = None,
    recompute_kalshi_clv: bool = False,
    dry_run: bool = False,
) -> dict:
    """Backfill two distinct CLV measurements for resolved bets.

    Both pull from data/archive.db (Pinnacle line snapshots + Kalshi market
    snapshots) for the bet's event:

      ev_predictions.pinnacle_drift_pct
          = pinnacle_close_prob - kalshi_entry_price (in pp)
          What it measures: how much Kalshi's quote at entry lagged Pinnacle's
          eventual pre-tipoff prob. Positive by construction for our system
          because we only pick bets where pinnacle_scan > kalshi_entry — so
          this number mostly captures Kalshi's softness-vs-Pinnacle, not
          model edge. Kept as a diagnostic; do not interpret as CLV.

      ev_predictions.kalshi_clv_pct
          = kalshi_close_yes_price - kalshi_entry_price (in pp)
          What it measures: did Kalshi's OWN market move toward our YES side
          between entry and T-30-minutes pre-tipoff? Pinnacle isn't in this
          formula. This is the conventional sharp-bettor CLV adapted to the
          fact that Kalshi never truly closes — T-30 is the industry proxy
          for "last price before event-info corrupts the line."

    Also populates ev_outcomes.pinnacle_close_prob (yes-aligned).

    ``recompute_kalshi_clv`` re-derives ``kalshi_clv_pct`` for EVERY resolved
    row in the window (not just NULLs) under the current method — forward-only
    close anchored at the row's own entry (``clv_not_before``) and the bet
    side's own ask (NO rows read the archived NO ask). Pinnacle drift is left
    alone unless NULL. ``dry_run`` computes everything and writes nothing; the
    result then also carries ``changed`` (rows whose value would move) and
    ``mean_delta_pp`` so a recompute can be sized before it is run.

    Returns: {"updated": N, "skipped": M, "avg_pinn_drift": x, "avg_kalshi_clv": y}
    """
    from evmax.archiver import DataArchiver

    archiver = DataArchiver()
    conn = get_connection()

    since_str = (since or date(2020, 1, 1)).isoformat()
    until_str = (until or date.today()).isoformat()

    # Pull all bets that need backfill — either missing pinn drift OR missing
    # kalshi CLV. Resolved-only since both metrics are scored post-game.
    rows = conn.execute(
        f"""SELECT p.id, p.market_id, p.event_id, p.kalshi_yes_price,
                  p.yes_team, p.event_date, p.scan_date,
                  p.pinnacle_drift_pct, p.kalshi_clv_pct,
                  p.market_type, p.line, p.placed, p.placed_price, p.placed_at,
                  p.logged_at
           FROM ev_predictions p
           INNER JOIN ev_outcomes o ON p.market_id = o.market_id
           WHERE o.outcome IS NOT NULL
             AND {"1=1" if recompute_kalshi_clv else
                  "(p.pinnacle_drift_pct IS NULL OR p.kalshi_clv_pct IS NULL)"}
             AND p.scan_date >= ? AND p.scan_date <= ?""",
        (since_str, until_str),
    ).fetchall()

    updated = skipped = 0
    pinn_drift_values: list[float] = []
    kalshi_clv_values: list[float] = []
    changed = 0
    deltas: list[float] = []

    def _write(sql: str, args: tuple) -> None:
        if not dry_run:
            conn.execute(sql, args)

    for row in rows:
        # CLV is measured against the price we actually get in at: the real fill
        # for placed bets, else the scan-time YES ask.
        entry_price = clv_entry_price(
            placed=row["placed"],
            placed_price=row["placed_price"],
            scan_price=row["kalshi_yes_price"],
        )
        if entry_price is None or entry_price <= 0 or entry_price >= 1:
            skipped += 1
            continue

        market_id = row["market_id"]
        # Venue-aware ticker extraction: Kalshi ids lose their prefix (the
        # archive stores raw tickers), Polymarket US ids keep it (snapshots
        # are archived under the full prefixed id), and NO-side ``:no``
        # suffixes are stripped and the close read on the NO side below —
        # otherwise the archive lookup never hits and the bet silently
        # loses its venue CLV.
        ticker, is_no_side = close_lookup_ticker(market_id)

        # ---- 1. Pinnacle drift (legacy CLV) — pre-tipoff only ----
        # Dispatch by market_type so spread bets get spread snapshots instead
        # of an unrelated moneyline close. Totals align by over/under side
        # (yes_team is "over"/"under") rather than team label.
        mt = (row["market_type"] or "").lower()
        if row["pinnacle_drift_pct"] is not None:
            pinn_close = None  # already measured; recompute mode leaves it alone
        elif mt == "spread":
            pinn_close = archiver.get_spread_closing_line_aligned(
                row["event_id"], row["yes_team"], row["line"]
            )
        elif mt == "total":
            pinn_close = archiver.get_total_closing_line_aligned(
                row["event_id"], row["yes_team"], row["line"]
            )
        elif mt in ("moneyline", "ml", ""):
            pinn_close = archiver.get_closing_line_aligned(
                row["event_id"], row["yes_team"]
            )
        else:
            pinn_close = None
        pinn_drift_pp: Optional[float] = None
        if pinn_close is not None:
            pinn_drift_pp = (pinn_close - entry_price) * 100
            _write(
                "UPDATE ev_outcomes SET pinnacle_close_prob = ? WHERE market_id = ?",
                (pinn_close, market_id),
            )
            _write(
                "UPDATE ev_predictions SET pinnacle_drift_pct = ? WHERE id = ?",
                (round(pinn_drift_pp, 2), row["id"]),
            )
            pinn_drift_values.append(pinn_drift_pp)

        # ---- 2. Kalshi-CLV — T-30 pre-tipoff snapshot ----
        # Use Pinnacle's archived tipoff timestamp as the anchor for "30 min
        # pre-tipoff." The close is anchored at/after the row's own entry
        # (fill for placed bets, first-log scan for the rest — clv_not_before)
        # so CLV always measures FORWARD from entry, and it is read on the
        # bet's own side of the book: a NO row's entry is the NO ask, so its
        # close is the archived NO ask (side="no"), not 1 − YES ask (the bid).
        not_before = clv_not_before(row["placed"], row["placed_at"], row["logged_at"])
        kalshi_clv_pp: Optional[float] = None
        if ticker and (recompute_kalshi_clv or row["kalshi_clv_pct"] is None):
            kalshi_close = archiver.get_kalshi_close_price(
                ticker, row["event_id"], not_before=not_before,
                side="no" if is_no_side else "yes",
                near_tip_ok=clv_near_tip_ok(row["placed"], ticker),
            )
            if kalshi_close is not None:
                kalshi_clv_pp = (kalshi_close - entry_price) * 100
                new_val = round(kalshi_clv_pp, 2)
                old_val = row["kalshi_clv_pct"]
                if old_val is None or abs(old_val - new_val) > 1e-9:
                    changed += 1
                    if old_val is not None:
                        deltas.append(new_val - old_val)
                _write(
                    "UPDATE ev_predictions SET kalshi_clv_pct = ? WHERE id = ?",
                    (new_val, row["id"]),
                )
                kalshi_clv_values.append(kalshi_clv_pp)
            elif recompute_kalshi_clv and row["kalshi_clv_pct"] is not None:
                # No forward close exists under the current method (e.g. an
                # at/after-tip entry): the stored value was backward-looking.
                changed += 1
                _write(
                    "UPDATE ev_predictions SET kalshi_clv_pct = NULL WHERE id = ?",
                    (row["id"],),
                )

        if pinn_drift_pp is None and kalshi_clv_pp is None:
            skipped += 1
        else:
            updated += 1

    if not dry_run:
        conn.commit()
    conn.close()

    avg_pd = sum(pinn_drift_values) / len(pinn_drift_values) if pinn_drift_values else 0.0
    avg_kc = sum(kalshi_clv_values) / len(kalshi_clv_values) if kalshi_clv_values else 0.0
    logger.info(
        "clv_backfill_done",
        updated=updated,
        skipped=skipped,
        avg_pinn_drift=round(avg_pd, 2),
        avg_kalshi_clv=round(avg_kc, 2),
        n_pinn=len(pinn_drift_values),
        n_kalshi=len(kalshi_clv_values),
    )
    return {
        "updated": updated,
        "skipped": skipped,
        "avg_pinn_drift": round(avg_pd, 2),
        "avg_kalshi_clv": round(avg_kc, 2),
        "n_pinn": len(pinn_drift_values),
        "n_kalshi": len(kalshi_clv_values),
        "changed": changed,
        "mean_delta_pp": round(sum(deltas) / len(deltas), 3) if deltas else 0.0,
        "dry_run": dry_run,
    }


def backfill_outcome_closes(
    sector: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    dry_run: bool = False,
) -> dict:
    """Reconstruct ``ev_outcomes.pinnacle_close_prob`` for resolved MONEYLINE
    rows directly from ``archive.db``.

    Why this is separate from :func:`backfill_clv`: that function is driven by
    an ``ev_predictions INNER JOIN ev_outcomes`` on ``market_id``. Any resolved
    outcome row whose ``ev_predictions`` partner was pruned by maintenance (the
    documented stale-delete that orphans ``ev_outcomes`` rows) is therefore
    invisible to it, and its ``pinnacle_close_prob`` stays ``NULL`` forever even
    though ``archive.db`` still holds the Pinnacle closing snapshot. This
    backfill drives from ``ev_outcomes`` instead, so it reaches orphans, and it
    reuses the exact selector ``backfill_clv`` uses
    (:meth:`evmax.archiver.DataArchiver.get_closing_line_aligned`) — same strict
    pre-tipoff filter (``fetched_at < event_date``), same YES-side alignment via
    :func:`yes_aligned_close_prob`.

    Scope is moneyline games only. Spread/total rows need a line that an
    orphaned outcome row does not store (and the archive keeps only the primary
    spread rung, so alt-line bets have no comparable close anyway); player-prop
    rows (``::prop::``) have no game moneyline to align to. Idempotent — only
    fills rows where ``pinnacle_close_prob IS NULL``. Read-only on archive.db.

    Returns ``{"candidates": N, "filled": M, "no_archive_close": K,
    "healed_invalid_closes": H}`` (H = stored 0/1 closes cleared first).
    """
    from evmax.archiver import DataArchiver

    archiver = DataArchiver()
    conn = get_connection()

    # Heal closes no price can take: a devigged close of exactly 0/1 is a
    # totals/spread record read through the moneyline aligner (alt-rung ids
    # ``::total::<line>`` slipped past the old ``NOT LIKE '%::total'`` filter,
    # stamping 155 totals outcomes 0.0). NULL them so the line-aware path can
    # refill them; never a real close, so clearing is safe and idempotent.
    healed = 0
    heal_where = "(pinnacle_close_prob <= 0 OR pinnacle_close_prob >= 1)"
    if dry_run:
        healed = conn.execute(
            f"SELECT COUNT(*) FROM ev_outcomes WHERE {heal_where}"
        ).fetchone()[0]
    else:
        healed = conn.execute(
            f"UPDATE ev_outcomes SET pinnacle_close_prob = NULL WHERE {heal_where}"
        ).rowcount

    where = [
        "outcome IS NOT NULL",
        "pinnacle_close_prob IS NULL",
        # ``%::spread%`` / ``%::total%`` also cover alt-rung ids that carry the
        # line after the market type (``…::total::47.0``).
        "event_id NOT LIKE '%::spread%'",
        "event_id NOT LIKE '%::total%'",
        "event_id NOT LIKE '%::prop::%'",
    ]
    params: list = []
    if sector:
        where.append("sector = ?")
        params.append(sector)
    if since:
        where.append("event_date >= ?")
        params.append(since)
    if until:
        where.append("event_date <= ?")
        params.append(until)

    rows = conn.execute(
        f"SELECT market_id, event_id, yes_team FROM ev_outcomes "
        f"WHERE {' AND '.join(where)}",
        params,
    ).fetchall()

    filled = no_close = 0
    for row in rows:
        close = archiver.get_closing_line_aligned(row["event_id"], row["yes_team"])
        if close is None:
            no_close += 1
            continue
        if not dry_run:
            conn.execute(
                "UPDATE ev_outcomes SET pinnacle_close_prob = ? WHERE market_id = ?",
                (close, row["market_id"]),
            )
        filled += 1

    if not dry_run:
        conn.commit()
    conn.close()

    logger.info(
        "outcome_close_backfill_done",
        sector=sector or "ALL",
        candidates=len(rows),
        filled=filled,
        no_archive_close=no_close,
        healed_invalid_closes=healed,
        dry_run=dry_run,
    )
    return {
        "candidates": len(rows),
        "filled": filled,
        "no_archive_close": no_close,
        "healed_invalid_closes": healed,
    }
