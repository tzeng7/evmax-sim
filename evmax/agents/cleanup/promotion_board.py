"""Promotion scoreboard — one health row per (sector, market_type, venue).

The single surface that answers "which sectors can I actually rely on, and
what is blocking the rest?" (2026-07-19, WS4 of the diversification plan).
Combines, per group over a trailing window of GAME dates:

  - sample:      n_logged / n_resolved / n_clean (contamination-filtered AND
                 live-eligible), live/shadow mode split
  - eligibility: every gate (clean-n, paired Brier, CLV) scores only rows
                 that could log LIVE if the lane were promoted —
                 ``ev_gap_agent.has_full_blend`` is True. The scanner demotes
                 the rest to shadow whatever the YAML mode says, so gating on
                 them judges a population that can never go live (2026-10-07:
                 NFL spread [kalshi] read PROMOTE-READY on 294 CLV rows, 285 of
                 them ``spread_pmf``; only ``sharp_ladder`` rungs can go live).
                 ``n_not_live_eligible``
                 counts the clean resolved rows this drops.
  - accuracy:    Brier of the blend vs the sharp anchor on clean resolved
                 rows, paired Δ/1000 with z (reuses value_audit internals)
  - CLV:         evmax.cli.commands.shadow.clv_stats — the promotion lens
                 (contamination-filtered, venue-aware, staleness-filtered)
  - divergence:  mean |blended − sharp| in pp over ALL logged rows — the
                 first-class "is this blend sharp-passthrough?" indicator.
                 Measured 2026-07-18: wnba 4.82pp (real signal) vs tennis
                 0.17 / baseball 0.10 / soccer 0.00 (passthrough). A blend
                 that never disagrees with Pinnacle cannot out-predict it.
  - gates:       the shadow-promotion checklist (clean-n ≥ 30; CLV n ≥ 30,
                 mean ≥ 0, %pos ≥ 55) — constants imported from shadow.py,
                 the single source of truth
  - blockers:    aggregated why-not diagnostics (model_diagnostics JSON) —
                 which model is most often missing/gated for the sector,
                 counted over rows LOGGED in the last BLOCKER_WINDOW_DAYS
                 only. A diagnostic describes the model state at scan time,
                 so a gap that was fixed weeks ago (e.g. the NBA stack below
                 its games-played floor in the season's first two weeks)
                 must not stay the group's top blocker for the whole window.

Scope: game markets (ev_predictions). Player props live in
prop_observations and have their own evaluator; they are not board rows.

Verdict ladder (first match wins):
  SHARP-PASSTHROUGH  moneyline blend divergence < 0.5pp — fix seeding/models
                     before reading anything else
  COLLECTING n/30    not enough clean resolved rows to judge
  PROMOTE-READY      shadow-mode group whose gates all clear
  FAILING-CLV        enough sample, CLV gate fails
  LIVE-HEALTHY       live-mode group with non-negative mean CLV
  LIVE-DEGRADING     live-mode group with n ≥ 30 and negative mean CLV
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)

# A moneyline blend whose mean |blended − sharp| is below this is treated as
# sharp passthrough: any apparent EV is Kalshi-vs-Pinnacle divergence, not
# model edge.
SHARP_PASSTHROUGH_PP = 0.5


def _effective_mode(
    sector: str, market_type: str, venue: Optional[str] = None
) -> Optional[str]:
    """Effective mode for a (sector, market_type), or None if unknown.

    Delegates to evmax.modes.get_mode, which already layers runtime/env/YAML
    resolution with the per-market-type shadow/disabled refinements.
    """
    try:
        from evmax.modes import get_mode

        return get_mode(sector, market_type, venue=venue)
    except Exception:
        return None


_CATEGORIES_YAML = "data/categories.yaml"


def promote_hint(
    sector: str, market_type: Optional[str] = None, venue: Optional[str] = None
) -> str:
    """The action that takes a cleared (sector, market_type, venue) lane live.

    ``cleanup shadow promote <sector>`` only flips a sector-level ``mode:``
    line, and it refuses a sector that is already live. A market type under a
    live sector is held back by a YAML list instead (``shadow_market_types``,
    ``shadow_venue_market_types`` or ``disabled_market_types``), so the action
    is a YAML edit. Reads the YAML base spec, not the effective mode: the
    promote command edits the YAML too.
    """
    try:
        from evmax.categories import get_category

        spec = get_category(sector)
    except Exception:
        return f"`evmax cleanup shadow promote {sector}`"

    steps: list[str] = []
    if spec.mode == "shadow":
        steps.append(f"`evmax cleanup shadow promote {sector}`")
    elif spec.mode != "live":
        steps.append(f"set `{sector}.mode: live` in {_CATEGORIES_YAML}")
    if market_type:
        if market_type in spec.disabled_market_types:
            steps.append(
                f"remove `{market_type}` from `{sector}.disabled_market_types` "
                f"in {_CATEGORIES_YAML}"
            )
        if market_type in spec.shadow_market_types:
            steps.append(
                f"remove `{market_type}` from `{sector}.shadow_market_types` "
                f"in {_CATEGORIES_YAML} (venue-blind: every venue goes live; "
                f"keep another venue shadow under `shadow_venue_market_types`)"
            )
        if venue and market_type in spec.shadow_venue_market_types.get(venue, ()):
            steps.append(
                f"remove `{market_type}` from "
                f"`{sector}.shadow_venue_market_types.{venue}` in {_CATEGORIES_YAML}"
            )
    if steps:
        return " and ".join(steps)
    # YAML already live with no market-type hold: shadow comes from outside the
    # YAML lists — the off-season window, or a runtime / env override.
    if not spec.is_in_season():
        return (
            f"no action: {sector} is live in {_CATEGORIES_YAML}; shadow only "
            f"because today is outside its season_window"
        )
    return (
        f"no YAML action: {sector} is live in {_CATEGORIES_YAML}; check for an "
        f"EVMAX_CATEGORY_MODES or --shadow override"
    )


# Every verdict KIND `_verdict` can emit. COLLECTING carries a ``n/30[g]``
# suffix, so the kind is the prefix (see `verdict_kind`). The dashboard's
# VERDICT_STYLE must define each one (tests/test_promotion_board.py pins it).
VERDICT_KINDS: tuple[str, ...] = (
    "SHARP-PASSTHROUGH",
    "COLLECTING",
    "FAILING-CLV",
    "PROMOTE-READY",
    "LIVE-DEGRADING",
    "LIVE-HEALTHY",
)


def verdict_kind(verdict: str) -> str:
    """Strip the ``COLLECTING 12/30g`` progress suffix."""
    return "COLLECTING" if verdict.startswith("COLLECTING") else verdict


def _verdict(
    market_type: str,
    divergence_pp: Optional[float],
    n_clean: int,
    clv: dict,
    mode: Optional[str],
    min_clean: int,
) -> str:
    if (
        market_type == "moneyline"
        and divergence_pp is not None
        and divergence_pp < SHARP_PASSTHROUGH_PP
    ):
        return "SHARP-PASSTHROUGH"
    if n_clean < min_clean:
        return f"COLLECTING {n_clean}/{min_clean}"
    # The CLV sample is judged in independent GAMES (alt ladders log many
    # correlated rungs per game): too few games is still collecting, not failing.
    clv_games = clv.get("games", clv.get("n", 0))
    if mode == "shadow" and clv.get("clears"):
        return "PROMOTE-READY"
    if not clv.get("clears"):
        if mode == "live":
            if clv_games >= min_clean and clv.get("mean_clv_pp", 0.0) < 0:
                return "LIVE-DEGRADING"
            return "LIVE-HEALTHY"
        if clv_games < min_clean:
            return f"COLLECTING {clv_games}/{min_clean}g"
        return "FAILING-CLV"
    if mode == "live":
        return "LIVE-HEALTHY"
    return "PROMOTE-READY"


BLOCKER_WINDOW_DAYS = 7


def _recent_diagnostics(
    rows: list[dict], window_days: int = BLOCKER_WINDOW_DAYS,
    today: Optional[date] = None,
) -> list[Optional[str]]:
    """model_diagnostics of the rows logged in the last ``window_days`` days.

    ``logged_at`` is a UTC timestamp string; only its date part is compared,
    so both ``YYYY-MM-DD HH:MM:SS`` and ISO ``T`` forms work. A row with no
    ``logged_at`` is dropped (its scan time is unknown).
    """
    today = today or datetime.now(timezone.utc).date()
    cutoff = (today - timedelta(days=window_days)).isoformat()
    return [
        r.get("model_diagnostics")
        for r in rows
        if (r.get("logged_at") or "")[:10] >= cutoff
    ]


def _top_blockers(diag_rows: list[str], top_n: int = 2) -> list[str]:
    """Most frequent missing/gated models across a group's diagnostics."""
    counts: Counter[str] = Counter()
    for raw in diag_rows:
        if not raw:
            continue
        try:
            diag = json.loads(raw)
        except (ValueError, TypeError):
            continue
        for name in diag.get("missing") or []:
            counts[f"{name}:missing"] += 1
        for name in (diag.get("gated") or {}):
            counts[f"{name}:gated"] += 1
    return [f"{k}×{v}" for k, v in counts.most_common(top_n)]


def compute_promotion_board(
    days: int = 30,
    staleness_h: Optional[float] = 3.0,
    sector: Optional[str] = None,
    league: Optional[str] = None,
    price_bucket: Optional[str] = None,
) -> list[dict]:
    """Build the board: one dict per (sector, market_type, venue).

    ``league`` restricts a multi-league sector (soccer) to one league — the
    Brier/divergence columns AND the CLV gate are both computed on that
    league's rows only.

    ``price_bucket`` restricts every column to rows whose OUR-side entry price
    (placed fill, else scan ask — the CLV anchor) falls in one bucket of
    ``price_buckets.BUCKET_ORDER``. A filter, not a group key, so the row shape
    is unchanged; the favorite–longshot lens for "is this group's health carried
    by cheap contracts?".

    ``days`` windows on event_date, for every column including the CLV
    gate. ``staleness_h`` feeds clv_stats'
    stale-close filter (None disables it). ``sector`` restricts to one
    sector. Rows are sorted worst-first within sector (passthrough and
    degrading groups float up).
    """
    from evmax.agents.cleanup.contamination import is_contaminated_row
    from evmax.agents.cleanup.db import get_connection
    from evmax.agents.cleanup.price_buckets import bucket_for_row, validate_bucket
    from evmax.agents.cleanup.value_audit import _brier, _calibration, _paired_diff_stats
    from evmax.agents.odds.ev_gap_agent import has_full_blend
    from evmax.cli.commands.shadow import (
        MIN_CLEAN_RESOLVED,
        clv_stats,
    )

    price_bucket = validate_bucket(price_bucket)
    since = (date.today() - timedelta(days=days)).isoformat()
    where = [
        "p.voided = 0",
        "(p.event_date >= ? OR p.event_date IS NULL)",
        "p.event_id NOT LIKE '%::prop::%'",
    ]
    params: list = [since]
    if sector:
        where.append("p.sector = ?")
        params.append(sector.lower())
    if league:
        where.append("p.league = ?")
        params.append(league.lower())

    sql = f"""
        SELECT p.sector, p.market_type, p.venue, p.mode, p.line,
               p.model_sources, p.model_diagnostics, p.logged_at, p.league,
               p.blended_true_prob, p.sharp_true_prob,
               p.placed, p.placed_price, p.kalshi_yes_price,
               o.outcome
        FROM ev_predictions p
        LEFT JOIN ev_outcomes o ON p.market_id = o.market_id
        WHERE {' AND '.join(where)}
    """
    with get_connection() as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    if price_bucket is not None:
        rows = [r for r in rows if bucket_for_row(r) == price_bucket]

    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        key = (
            r["sector"] or "?",
            r["market_type"] or "?",
            r["venue"] or "kalshi",
        )
        groups[key].append(r)

    board: list[dict] = []
    for (sec, mt, ven), grp in sorted(groups.items()):
        resolved = [r for r in grp if r["outcome"] is not None]
        clean_all = [
            r for r in resolved
            if not is_contaminated_row(r)
        ]
        # Gate population: rows that could log live if this lane were promoted.
        clean = [
            r for r in clean_all
            if has_full_blend(sec, r["model_sources"], mt)
        ]
        mode_split = Counter(r["mode"] or "live" for r in grp)

        div_all = [
            abs(r["blended_true_prob"] - r["sharp_true_prob"]) * 100
            for r in grp
            if r["blended_true_prob"] is not None and r["sharp_true_prob"] is not None
        ]
        div_resolved = [
            abs(r["blended_true_prob"] - r["sharp_true_prob"]) * 100
            for r in clean
            if r["blended_true_prob"] is not None and r["sharp_true_prob"] is not None
        ]
        divergence_pp = round(sum(div_all) / len(div_all), 2) if div_all else None
        divergence_resolved_pp = (
            round(sum(div_resolved) / len(div_resolved), 2) if div_resolved else None
        )

        brier_blend = _brier(clean, "blended_true_prob")
        brier_sharp = _brier(clean, "sharp_true_prob")
        paired = _paired_diff_stats(clean, "sharp_true_prob", "blended_true_prob")
        calib = _calibration(clean)

        clv = clv_stats(
            sec,
            market_type=mt,
            mode=None,
            # Always the lane's own venue: None would pool every exchange's CLV
            # into this row (it did for Novig until 2026-12-24).
            venue=ven,
            max_staleness_h=None if ven == "polymarket_us" else staleness_h,
            league=league,
            price_bucket=price_bucket,
            live_eligible_only=True,
            # Same game-date window as the count/Brier columns. Before
            # 2026-12-03 the CLV gate read every resolved row ever logged, so
            # "last 30 days" scored NFL spread on the whole season (106 games).
            event_since=since,
        )

        mode = _effective_mode(sec, mt, ven)
        gates = {
            "clean_n": {
                "value": len(clean),
                "required": MIN_CLEAN_RESOLVED,
                "ok": len(clean) >= MIN_CLEAN_RESOLVED,
            },
            # Independent GAMES, not rows — alt ladders log many correlated
            # rungs per game (see shadow._aggregate_clv).
            "clv_n": {
                "value": clv.get("games", clv["n"]),
                "required": MIN_CLEAN_RESOLVED,
                "ok": clv.get("games", clv["n"]) >= MIN_CLEAN_RESOLVED,
            },
            "clv_mean": {
                "value": clv["mean_clv_pp"],
                "required": 0.0,
                "ok": clv["mean_clv_pp"] >= 0.0,
            },
            "clv_frac_pos": {
                "value": clv["frac_positive"],
                "required": 0.55,
                "ok": clv["frac_positive"] >= 0.55,
            },
        }

        passthrough = (
            mt == "moneyline"
            and divergence_pp is not None
            and divergence_pp < SHARP_PASSTHROUGH_PP
        )

        verdict = _verdict(mt, divergence_pp, len(clean), clv, mode, MIN_CLEAN_RESOLVED)
        board.append({
            "sector": sec,
            "market_type": mt,
            "venue": ven,
            "mode": mode,
            "mode_split": dict(mode_split),
            "n_logged": len(grp),
            "n_resolved": len(resolved),
            "n_clean_resolved": len(clean),
            "n_not_live_eligible": len(clean_all) - len(clean),
            "brier_blend": round(brier_blend, 4) if brier_blend is not None else None,
            "brier_sharp": round(brier_sharp, 4) if brier_sharp is not None else None,
            "brier_delta_per_1000": (
                round(paired["mean"] * 1000, 2) if paired else None
            ),
            "brier_delta_z": round(paired["z"], 2) if paired else None,
            "blend_divergence_pp": divergence_pp,
            "blend_divergence_resolved_pp": divergence_resolved_pp,
            "calib_bias_pp": round(calib["signed_bias_pp"], 2),
            "calib_ece_pp": round(calib["ece_pp"], 2),
            "sharp_passthrough": passthrough,
            "clv": {
                "n": clv["n"],
                "games": clv.get("games", clv["n"]),
                "mean_clv_pp": clv["mean_clv_pp"],
                "frac_positive": clv["frac_positive"],
                "clears": clv["clears"],
                "excluded_stale": clv.get("excluded_stale", 0),
            },
            "gates": gates,
            "verdict": verdict,
            "promote_hint": (
                promote_hint(sec, mt, ven) if verdict == "PROMOTE-READY" else None
            ),
            "top_blockers": _top_blockers(_recent_diagnostics(grp)),
        })

    _SEVERITY = {
        "SHARP-PASSTHROUGH": 0,
        "LIVE-DEGRADING": 1,
        "FAILING-CLV": 2,
        "PROMOTE-READY": 3,
        "LIVE-HEALTHY": 5,
    }

    def _rank(row: dict) -> tuple:
        v = row["verdict"]
        sev = _SEVERITY.get(v, 4 if v.startswith("COLLECTING") else 6)
        return (row["sector"], sev, row["market_type"], row["venue"])

    board.sort(key=_rank)
    return board
