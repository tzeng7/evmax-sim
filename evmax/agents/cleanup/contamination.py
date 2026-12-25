"""Exclude prediction rows produced by a superseded code state.

When the scanner is run from a stale branch — or before a model fix lands —
``ev_predictions`` rows get persisted that don't reflect the current pipeline.
Scoring a promotion gate against those rows gives a false read: the "baseball
June code contamination" (rows logged 2026-06-01 → 06-10 came from three
different code states) is exactly this failure. Of 49 resolved baseball-ML
shadow rows, only 3 were produced by the current code — the rest still ran
Poisson or predate the pitcher-required guard, so the headline Brier/ROI was
measuring old code, not what we'd ship live.

This module encodes the *documented* contamination signatures so the shadow
metrics / promotion path only ever scores current-code rows. It is the single
source of truth — both the SQL builder and the Python predicate derive from
``CONTAMINATION_RULES`` so they can't drift.

Each rule is a ``RowRule`` predicate over a single prediction row. A row is
contaminated if it matches ANY rule for its sector.

Baseball (see data/categories.yaml notes + CLAUDE.md):
  - ``model_sources`` containing ``poisson``: Poisson was removed from
    baseball on 2026-06-01 (``SUPPORTED_SECTORS`` in ``poisson_agent.py``).
    Any baseball row whose blend still lists poisson was scanned from pre-06-01
    code, where poisson contributed at its 0.30 class-weight fallback.
  - baseball ``moneyline`` WITHOUT ``pitcher`` in ``model_sources``: the
    pitcher-required guard shipped 2026-06-06 (``ev_gap_agent.py``, 80d491b).
    A pitcher-less baseball-ML row predates the guard and is a generic
    elo(+poisson)+sharp blend with no independent edge (−23% live ROI, n=13).
  - baseball ``spread`` with ``|line| > 1.5``: the alt-run-line gate
    (``_LOW_SCORING_MAX_ABS_LINE`` in ``models_ml/spread_distribution.py``,
    PR #13) rejects every baseball spread beyond the standard ±1.5 run line —
    the normal-CDF cover prob is unreliable that deep into a skewed margin
    distribution (−4.5 alt lines went 2-of-15 while the model predicted
    27–46%). Current code would never place these, so any resolved −2.5/−4.5
    row in the DB is pre-gate.

WNBA (see data/categories.yaml notes + project_wnba_spread_no_edge memory):
  - ``spread`` with ``possession_sim`` in ``model_sources``:
    ``SPREAD_SIM_WEIGHT_OVERRIDES{wnba:0}`` (2026-06-19, ``ev_gap_agent.py``)
    retired the possession-sim blend from WNBA spread pricing. Current code
    prices spread as the pure Pinnacle-CDF ``SpreadDistributionModel``
    (``model_sources == "sharp+spread_dist"``, no ``possession_sim``). A wnba
    spread row whose blend still lists ``possession_sim`` was priced by the old
    ``sim_weight=0.35`` regime, which the leak-free walk-forward
    (``scripts/backtest_wnba_spread_walkforward.py``) showed was behind the
    market and degraded both Brier and bet selection. Excluding these is what
    lets ``evmax cleanup shadow clv wnba -m spread`` score only current pricing
    without a manual ``--since``.

Soccer (see MIN_NONSHARP_MODELS in ``ev_gap_agent.py``):
  - soccer ``moneyline`` with zero non-sharp model tokens: the sharp-only
    guard shipped 2026-07-19. Before it, MLS games (scanned from 2026-07-09
    but never seeded) produced ``model_sources='sharp'`` rows that logged as
    LIVE plays — sharp-passthrough arb with no model edge. Current code
    demotes those to shadow, so any live-mode sharp-only soccer ML row is
    pre-guard.

NCAAF (see the NCAAF Efficiency row in CLAUDE.md):
  - ``moneyline`` with the v1 ``ncaaf_efficiency`` token but NOT
    ``ncaaf_efficiency_v2``: v2 (2026-09-03) replaced the EPA-only margin
    with EPA + opponent-adjusted success rate on an FPI-mixed preseason
    prior (held-out Brier −5 to −7/1000 on 2023/2024/2025) and renamed the
    model so the promotion sample only scores v2-priced rows — the
    pitcher → pitcher_v2 precedent. Rows without either token (elo+sharp
    early-season blends) are legitimate and stay clean.

NFL (see ``_PMF_SECTORS`` in ``models_ml/spread_distribution.py``):
  - ``spread`` with the ``spread_dist`` token: the key-number margin PMF
    (``models_ml/spread_pmf.py``, 2026-09-22) replaced the normal CDF for NFL
    alt-spread pricing. PMF-priced rows carry ``spread_pmf`` instead. A
    ``spread_dist`` NFL spread row was priced (and EV-selected) by the
    superseded normal, which the 2019-2025 holdout showed misprices every rung
    that crosses 3 or 7 (ΔBrier -1.62/1000 for the PMF, z -4.95). Excluding
    these rows restarts the NFL spread CLV sample on PMF pricing only, the
    ncaaf_efficiency_v2 precedent. The same rule also dates out rows priced
    by the normal fallback (artifact missing). ``sharp_ladder`` rows are not
    flagged. The superseded sample stays readable via
    ``cleanup shadow metrics --include-contaminated``.

NHL (see ``_POSTED_RUNG_ONLY_SECTORS`` in ``models_ml/spread_distribution.py``):
  - ``spread`` with the ``spread_dist`` token: from 2026-10-07 NHL prices only
    Pinnacle's own posted puck-line rung, and those rows carry ``puck_line``.
    Before that the normal CDF also priced the "mirror" rung (the other team's
    −1.5 and its +1.5 complement), ~10pp too high against Pinnacle's own quote
    for the same contract. Every one of the 118 NHL spread rows logged before
    the change was that mirror rung, so a ``spread_dist`` NHL spread row was
    selected by a phantom edge. The NFL ``spread_dist`` precedent.

NBA (see the nba notes in data/categories.yaml):
  - ``moneyline`` missing ANY of the four stat-stack tokens (``efficiency``,
    ``possession_sim``, ``shot_quality``, ``matchup``): the 2026-27 opening
    weeks priced NBA moneylines on elo+form+sharp only, because the stat
    models abstain until both teams have ``MIN_GAMES`` games. NBA Elo is
    results-only and roster-blind, so those rows sat 3-6pp off a Pinnacle
    line the venue already matched (blend Brier worse than sharp in every
    bucket). The full six-model blend fires on every row from 2026-11-08.
    The promotion sample for lifting moneyline out of
    ``shadow_market_types`` is the full-blend rows only. The rule also dates
    out a later row where a stat model went missing (nba_api outage): that
    row is a degraded blend, not the product being promoted.

To add a sector rule later, append to ``CONTAMINATION_RULES`` — the metrics
command and any SQL caller pick it up automatically.

Blend-weight regime (time-based; see ``blend_weight_regime_contaminated``):
  - Before PR #315 (merged 2026-09-23 07:26:33 UTC) the coordinator defaulted
    to sharp_weight 0.40 and the dashboard never passed a weight, so dashboard
    (and Discord / portfolio) scans blended every sector WITHOUT a
    ``sharp_weight_by_sector`` entry — nfl, ncaaf, wnba, ncaab, ncaaw, nhl,
    worldcup — at 0.40, while CLI scans used 0.85. ``log_gaps`` stamped 0.85 on
    every row, so the stored ``sharp_weight_used`` cannot tell the two apart.
    Dashboard moneyline rows sit 2.8-3.1pp from sharp against 0.3-0.6pp for
    CLI rows. Every moneyline/advance row in those sectors logged before the
    merge is dated out: its blend weight is unknowable from the row.
  - Soccer had its own 0.40 paths: MLS and unmapped leagues (tier default)
    until PR #318 (2026-09-23 07:44:00 UTC), and every Polymarket US soccer
    market, which ignored ``league`` and fell to the 0.40 default, until
    PR #253 (2026-09-06 05:19:48 UTC). Kalshi top-tier leagues were at 0.85
    throughout and stay clean.
  These rows made the 90-day board read NCAAF ML −2.47/1000 (z −2.0) and
  PolyUS soccer ML −1.16/1000 (z −3.0) worse than sharp. Rows scored after the
  fixes read +0.21/1000 (NCAAF) and −0.04/1000 (PolyUS soccer).
  Callers must pass ``logged_at`` (plus ``venue`` / ``league`` for soccer);
  ``is_contaminated_row`` reads them off a fetched row.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

# A rule inspects (market_type, model_sources, line) for a single row in its
# sector and returns True when the row is contaminated. ``market_type`` is the
# stored lowercase enum value ("moneyline" / "spread" / "total" /
# "player_prop"); ``model_sources`` is the "+"-joined contributor string (may
# be None/empty); ``line`` is the spread/total line (may be None).
RowRule = Callable[[Optional[str], Optional[str], Optional[float]], bool]

# Standard baseball run line. Beyond this the alt-run-line gate rejects the
# market (mirrors _LOW_SCORING_MAX_ABS_LINE["baseball"] in
# models_ml/spread_distribution.py — kept as a local literal to avoid importing
# a private from the models layer into cleanup).
_BASEBALL_MAX_ABS_SPREAD = 1.5


def _has(model_sources: Optional[str], token: str) -> bool:
    return token in (model_sources or "")


# Tokens that are not independent model signal (sharp anchor, adjustment
# layers, pricing derivations, side flags). Local literal mirroring
# _NON_MODEL_TOKENS in evmax/agents/odds/ev_gap_agent.py — kept local per
# this file's convention of not importing model-layer internals (see
# _BASEBALL_MAX_ABS_SPREAD above).
_NON_MODEL_TOKENS = frozenset({
    "", "sharp", "sharp(capped)", "injury", "late_news", "rest", "playoff",
    "advance_derived", "spread_dist", "total_dist", "no_side",
    "sharp_ladder", "spread_pmf", "maker_pilot", "puck_line", "total_pmf", "model_anchor", "soft_anchor", "gap_cap",
})


def _nonsharp_count(model_sources: Optional[str]) -> int:
    tokens = {tok.strip() for tok in (model_sources or "").split("+")}
    return len(tokens - _NON_MODEL_TOKENS)


# The four NBA stat-stack models. Local literal (this file never imports
# model-layer internals); the tokens are the agents' canonical names in
# evmax.categories.KNOWN_MODELS.
_NBA_STAT_STACK = ("efficiency", "possession_sim", "shot_quality", "matchup")


def _tokens(model_sources: Optional[str]) -> set[str]:
    return {tok.strip() for tok in (model_sources or "").split("+")}



def _superseded_line_curve(mt: Optional[str], src: Optional[str], line) -> bool:
    """Layered alt-line stack (2026-11-16; ``SPREAD_LADDER_SECTORS`` /
    ``_LINE_PMF_SECTORS`` in ``models_ml/spread_distribution.py`` and
    ``TOTAL_LADDER_SECTORS`` in ``models_ml/total_distribution.py``).

    Current rows are priced by Pinnacle's own rung (``sharp_ladder``) or the
    fitted LinePMF (``spread_pmf`` / ``total_pmf``). A spread row carrying
    ``spread_dist`` or a total row carrying ``total_dist`` was priced, and
    EV-selected, by the superseded normal curve (or its missing-artifact
    fallback). The NFL ``spread_dist`` precedent.
    """
    return (mt == "spread" and _has(src, "spread_dist")) or (
        mt == "total" and _has(src, "total_dist")
    )


CONTAMINATION_RULES: dict[str, list[RowRule]] = {
    "nba": [
        # Full stat stack fires on every NBA ML row from 2026-11-08. A row
        # missing any of the four stat models is an opening-weeks
        # elo+form+sharp blend (roster-blind Elo) or a degraded blend.
        # Exact token match: a substring test would let `efficiency` match
        # inside another model's name.
        lambda mt, src, line: (
            mt == "moneyline" and not set(_NBA_STAT_STACK) <= _tokens(src)
        ),
        _superseded_line_curve,
    ],
    "ncaab": [_superseded_line_curve],
    "ncaaw": [_superseded_line_curve],
    "baseball": [
        # Poisson removed from baseball 2026-06-01 — its presence dates the row.
        lambda mt, src, line: _has(src, "poisson"),
        # pitcher_v2 shipped 2026-07-19 (bullpen + park + offense + xERA;
        # model renamed pitcher → pitcher_v2). Any ML row without the v2
        # token was priced by a superseded model state: v1 rows carry
        # "pitcher", pre-guard rows carry neither — both are dated out of
        # the clean promotion sample. Subsumes the old "without pitcher"
        # rule (guard shipped 2026-06-06, −23% live ROI on pitcher-less ML).
        lambda mt, src, line: mt == "moneyline" and not _has(src, "pitcher_v2"),
        # Alt-run-line gate (PR #13): current code rejects baseball spreads
        # beyond ±1.5, so a resolved −2.5/−4.5 row is pre-gate.
        lambda mt, src, line: (
            mt == "spread" and line is not None and abs(line) > _BASEBALL_MAX_ABS_SPREAD
        ),
    ],
    "wnba": [
        # WNBA spread sim weight zeroed 2026-06-19 (SPREAD_SIM_WEIGHT_OVERRIDES).
        # Current code prices spread as pure sharp+spread_dist; a row that still
        # lists possession_sim in its blend was priced by the retired
        # sim_weight=0.35 regime.
        lambda mt, src, line: mt == "spread" and _has(src, "possession_sim"),
    ],
    "soccer": [
        # Sharp-only guard shipped 2026-07-19 (MIN_NONSHARP_MODELS in
        # ev_gap_agent.py). A soccer ML row with zero non-sharp model tokens
        # (the unseeded-MLS sharp-passthrough failure) predates the guard —
        # current code demotes those to shadow instead of logging them live.
        lambda mt, src, line: mt == "moneyline" and _nonsharp_count(src) == 0,
    ],
    "ncaaf": [
        # ncaaf_efficiency_v2 shipped 2026-09-03 (EPA + success rate, FPI-mixed
        # prior; model renamed). Any ML row WITHOUT the v2 token is outside the
        # v2 promotion sample: v1-token rows were priced by the superseded
        # EPA-only margin, and token-less (elo+sharp) rows were priced with v2
        # silent — including 2026-09-03→09-05 when the renamed agent read a
        # non-existent state file and withheld on every game. Mirrors the
        # baseball "ML without pitcher_v2" rule.
        lambda mt, src, line: mt == "moneyline" and not _has(src, "ncaaf_efficiency_v2"),
    ],
    "nfl": [
        # Key-number margin PMF shipped 2026-09-22 (_PMF_SECTORS in
        # models_ml/spread_distribution.py). NFL spread rows still carrying the
        # normal-CDF `spread_dist` token were priced and EV-selected by the
        # superseded normal (or its missing-artifact fallback); PMF rows carry
        # `spread_pmf`. Moneyline/total rows are untouched.
        lambda mt, src, line: mt == "spread" and _has(src, "spread_dist"),
        # NFL totals joined the layered stack 2026-11-16: `total_dist` rows
        # were priced by the normal curve (sigma 13.5), now `sharp_ladder` /
        # `total_pmf`.
        lambda mt, src, line: mt == "total" and _has(src, "total_dist"),
    ],
    "nhl": [
        # Posted-rung-only NHL spreads shipped 2026-10-07
        # (_POSTED_RUNG_ONLY_SECTORS in models_ml/spread_distribution.py).
        # Current rows carry `puck_line`; a `spread_dist` NHL spread row was
        # the normal-extrapolated mirror rung, priced ~10pp too high.
        lambda mt, src, line: mt == "spread" and _has(src, "spread_dist"),
    ],
}


# --- Blend-weight regime (time-based) --------------------------------------
# Cutoffs are UTC in the ``ev_predictions.logged_at`` format (SQLite
# ``datetime('now')``: "YYYY-MM-DD HH:MM:SS"), each the merge time of its fix.
DASHBOARD_WEIGHT_FIX_UTC = "2026-09-23 07:26:33"      # PR #315
SOCCER_TIER_WEIGHT_FIX_UTC = "2026-09-23 07:44:00"    # PR #318 (MLS + unmapped)
POLYUS_SOCCER_LEAGUE_FIX_UTC = "2026-09-06 05:19:48"  # PR #253 (PolyUS league lookup)
# NBA moneyline blended at sharp_weight 0.70 with no FLB re-blend (≈30% model
# share, a 2-4pp model pull at the ask) until this change; since then 0.85 + FLB
# like every sector (≈2%). The old rows are a different product: their EV was
# mostly the models' pull, which the 2026-27 walk-forward found worse than
# Pinnacle. Set when the change was written; if it merges much later, move
# this to the merge time so 0.70 rows logged in between are dated out too.
NBA_SHARP_WEIGHT_FIX_UTC = "2026-12-10 05:45:00"

# Sectors without a sharp_weight_by_sector entry when #315 merged: the
# dashboard blended them at the coordinator's 0.40 default.
_DASHBOARD_WEIGHT_SECTORS = frozenset(
    {"nfl", "ncaaf", "wnba", "ncaab", "ncaaw", "nhl", "worldcup"}
)
# Market types whose fair value is the model blend. Spread / total fairs are
# sharp-derived (blended == sharp), so the sharp weight never touched them.
_BLENDED_MARKET_TYPES = frozenset({"moneyline", "advance"})
# Soccer leagues that sat on the 0.40 tier before #318. None = unmapped.
_SOCCER_LOW_TIER_LEAGUES = frozenset({"mls", None})


def _norm_ts(logged_at: Any) -> Optional[str]:
    if logged_at is None:
        return None
    s = str(logged_at).strip().replace("T", " ")[:19]
    return s or None


def blend_weight_regime_contaminated(
    sector: Optional[str],
    market_type: Optional[str],
    logged_at: Any,
    venue: Optional[str] = None,
    league: Optional[str] = None,
) -> bool:
    """True if the row's model blend ran at the buggy 0.40 sharp weight (or
    may have, with no way to tell from the row). See the module docstring.

    A row without ``logged_at`` cannot be dated and is never flagged.
    """
    mt = (market_type or "").lower()
    if mt not in _BLENDED_MARKET_TYPES:
        return False
    ts = _norm_ts(logged_at)
    if ts is None:
        return False
    sec = (sector or "").lower()
    if sec in _DASHBOARD_WEIGHT_SECTORS:
        return ts < DASHBOARD_WEIGHT_FIX_UTC
    if sec == "nba":
        return ts < NBA_SHARP_WEIGHT_FIX_UTC
    if sec == "soccer":
        lg = (league or "").lower() or None
        if lg in _SOCCER_LOW_TIER_LEAGUES and ts < SOCCER_TIER_WEIGHT_FIX_UTC:
            return True
        ven = (venue or "kalshi").lower()
        return ven == "polymarket_us" and ts < POLYUS_SOCCER_LEAGUE_FIX_UTC
    return False


def is_contaminated(
    sector: Optional[str],
    market_type: Optional[str],
    model_sources: Optional[str],
    line: Optional[float] = None,
    *,
    logged_at: Any = None,
    venue: Optional[str] = None,
    league: Optional[str] = None,
) -> bool:
    """True if this row was produced by a superseded code state.

    The time-based blend-weight regime rule applies only when ``logged_at``
    is passed; prefer ``is_contaminated_row`` so it is never forgotten.
    Rows for sectors without rules are never flagged (returns False).
    """
    if blend_weight_regime_contaminated(sector, market_type, logged_at, venue, league):
        return True
    rules = CONTAMINATION_RULES.get((sector or "").lower())
    if not rules:
        return False
    return any(rule(market_type, model_sources, line) for rule in rules)


def _get(row: Mapping, key: str) -> Any:
    try:
        return row[key]
    except (KeyError, IndexError):
        return None


def is_contaminated_row(row: Mapping) -> bool:
    """``is_contaminated`` over a fetched row (dict or sqlite3.Row).

    Reads ``sector``, ``market_type``, ``model_sources``, ``line``,
    ``logged_at``, ``venue`` and ``league``; a missing column reads as None.
    SELECT ``logged_at`` (and ``venue`` / ``league``) or the blend-weight
    regime rule cannot fire.
    """
    return is_contaminated(
        _get(row, "sector"),
        _get(row, "market_type"),
        _get(row, "model_sources"),
        _get(row, "line"),
        logged_at=_get(row, "logged_at"),
        venue=_get(row, "venue"),
        league=_get(row, "league"),
    )
