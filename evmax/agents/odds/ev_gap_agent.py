"""EVGapAgent — compares Kalshi odds vs sharp odds to identify +EV gaps.

Inputs (via request.params):
  kalshi_markets  : list[PredictionMarket]
  sharp_odds      : list[SharpOdds]
  blended_preds   : dict[event_id, BlendedPrediction]  — full model blend (prob_a+prob_b)
  injuries        : dict[team_name, InjuryReport]       — from InjuryReportAgent
  model_sources   : dict[event_id, str]
  kelly_base_fraction : float   — Kelly multiplier (default 0.25)

Published topic: "ev.gaps.{sector}"
Output data: list[EVGap] sorted descending by ev_pct.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, TYPE_CHECKING

from evmax.agents.base import Agent, AgentRequest, AgentResponse
from evmax.ev.calculator import (
    calculate_ev,
    dual_ev,
    effective_price,
    max_maker_limit_price,
    suggested_maker_bid,
)
from evmax.ev.kelly import KellyResult, compute_kelly
from evmax.ev.maker_pilot import MAKER_PILOT_TOKEN, apply_maker_pilot
from evmax.ev.sizing import SizingConfig, edge_is_quarantined, size_position
from evmax.formatting import format_outcome_label
from evmax.matching.alignment import (
    YesOutcome,
    align_yes_side,
    alignment_looks_suspect,
    spread_rung_prices_yes,
)
from evmax.matching.engine import MatchingEngine
from evmax.matching.prop_matcher import PropMatcher
from evmax.modes import get_mode
from evmax.models.market import PredictionMarket, MarketType
from evmax.models.odds import SharpOdds
from evmax.models_ml.spread_distribution import (
    SPREAD_DIST_TOKEN,
    SpreadDistributionModel,
    spread_ladder_enabled,
    spread_ladder_required,
    spread_ladder_tolerance,
)
from evmax.models_ml.total_distribution import (
    TOTAL_DIST_TOKEN,
    TOTAL_LADDER_TOKEN,
    TotalDistributionModel,
    is_game_total,
    total_ladder_enabled,
    total_rung_is_exact,
)
from evmax.ev.devig import derive_advance_prob
from evmax.ev.gap_cap import GAP_CAP_TOKEN, apply_gap_cap
from evmax.settings import get_settings

ADVANCE_SUFFIX = "::advance"


@dataclass
class EVGap:
    """A single +EV opportunity found by comparing Kalshi vs sharp odds."""

    market_id: str
    event_id: str
    sector: str
    yes_team: str
    market_type: str
    kalshi_yes_price: float
    sharp_true_prob: float      # devigged Pinnacle, YES-aligned
    blended_true_prob: float    # after model blend + injury adj
    ev_pct: float
    kelly_full: float
    kelly_fraction: float
    match_confidence: float
    volume_usd: float
    spread_pct: float
    event_date: Optional[datetime] = None
    model_sources: str = "sharp"
    line: Optional[float] = None          # spread/total line (e.g. -8.5, 220.5)
    event_title: str = ""                 # e.g. "Celtics vs Wizards"
    steam_move: bool = False              # True if Pinnacle line moved ≥ 2pp since last scan
    line_velocity: float | None = None   # prob change per hour (pp/hr), from archived line history
    velocity_flag: str | None = None     # "STEAM" if |velocity| > 1.5 pp/hr, "STALE" if no move 4+hrs
    book_count: int = 1                  # number of sharp books in consensus
    # Player prop fields (only set when market_type == player_prop)
    prop_player_name: Optional[str] = None
    prop_stat_type: Optional[str] = None
    prop_threshold: Optional[float] = None
    prop_l15_games: int = 0   # number of games in the L15 sample (0 = unknown)
    prop_minutes_volatile: bool = False  # True if player had abnormal recent minutes
    prop_minutes_cv: float = 0.0         # minutes coefficient of variation
    # Scan timing — minutes between scan time and tipoff. Drives the CLV
    # stratification in scripts/clv_report.py: late scans (<30 min pre-tipoff)
    # are when late-news edge can manifest; early scans (>6h) measure mostly
    # post-scan market drift and are inherently noisy regardless of news flow.
    minutes_to_tipoff: Optional[int] = None
    # False when the sector requires a full model blend (REQUIRED_BLEND_MODELS)
    # and this gap's model_sources is missing a required model. Partial-blend
    # gaps are hidden from the play table, excluded from the exposure budget,
    # and demoted to mode='shadow' at persistence — never bankroll-sized.
    full_blend: bool = True
    # True when the pre-persist quarantine gate (evmax/ev/sizing.py) fired: the
    # blended prob grossly disagreed with BOTH the sharp anchor and the price, so
    # this is a wrong-probability row (mis-aligned side / stale seed), not an
    # edge. Kelly is zeroed at construction and the logger demotes it to shadow.
    quarantined: bool = False
    # Top-of-book fillable dollars for this side (from the quoting market). Used
    # by the depth-keyed liquidity discount (evmax/ev/sizing.py, Phase 3), which
    # the coordinator applies once the scan bankroll is known. None = not
    # measured → the spread proxy governs.
    yes_ask_depth_usd: Optional[float] = None
    # Which prediction-market venue quoted this gap (MarketSource value:
    # "kalshi" | "polymarket_us"). kalshi_yes_price above is the venue's YES
    # ask regardless of venue — the field name predates multi-venue support.
    venue: str = "kalshi"
    # Canonical league inside a multi-league sector (soccer: epl/ucl/mls/...,
    # evmax/sectors/soccer_leagues.py); None elsewhere. Persisted to
    # ev_predictions.league so per-league CLV/Brier readouts don't have to
    # reverse-engineer the ticker prefix (impossible for Polymarket US ids).
    league: Optional[str] = None
    # JSON why-not diagnostics from the ensemble (BlendedPrediction.diagnostics:
    # fired/gated/missing per model). Only set on gaps whose price came from the
    # model blend (moneyline family) — spread/total distribution pricing and
    # props carry None. Persisted to ev_predictions.model_diagnostics.
    model_diagnostics: Optional[str] = None
    # Maker-fee EV: EV of this contract if the position is opened as a resting
    # limit order (maker fee) instead of crossing the spread (taker fee).
    # Always >= ev_pct (the maker fee is never larger than the taker fee).
    # None when fee accounting is off. See evmax.ev.calculator.dual_ev.
    maker_ev_pct: Optional[float] = None
    # True when this gap clears the EV floor ONLY as a maker — the taker EV
    # (ev_pct) is below the floor. Fill-contingent: sized at zero live stake,
    # demoted to mode='shadow' at persistence, tagged MAKER in the play table.
    # Promote to a real position with `evmax agents fill` once the resting
    # order actually fills.
    maker_only: bool = False
    # The highest limit-order price at which a resting maker buy still clears the
    # EV floor (net of the maker fee) — i.e. "rest your buy at or below this ¢".
    # None when fee accounting is off or the price is degenerate. See
    # evmax.ev.calculator.max_maker_limit_price.
    maker_limit_price: Optional[float] = None
    # The concrete price to REST a maker buy at, given the live book: one tick
    # above the current best bid, never crossing the ask or exceeding the maker
    # ceiling (see evmax.ev.calculator.suggested_maker_bid). This is the
    # actionable "bid to set" — distinct from maker_limit_price (a break-even
    # ceiling that can sit above the ask). None when there's no fillable +EV
    # maker rest price (no bid ladder, fees off, or bid already past the ceiling).
    maker_bid_price: Optional[float] = None
    # Maker EV (fraction) if the resting order fills at maker_bid_price. >= the
    # maker EV at the ask, since maker_bid_price <= ask.
    maker_bid_ev_pct: Optional[float] = None
    # Kelly fraction sized at maker_bid_price with the maker payout — the
    # suggested stake for the resting order (bankroll × this). Advisory only:
    # maker plays log as shadow and touch no bankroll until the fill is recorded
    # via `evmax agents fill`.
    maker_bid_kelly_fraction: Optional[float] = None
    # Best-execution annotation (GAP 3): when the SAME bet (same outcome + side)
    # is also +EV on the OTHER venue, the display layer collapses the two legs
    # to one actionable row on the better venue and records the alternative here
    # so the user can still line-shop. View-layer only — both venue rows are
    # still persisted independently for CLV/shadow. See
    # evmax.ev.best_execution.collapse_best_execution.
    alt_venue: Optional[str] = None
    alt_venue_price: Optional[float] = None       # the other venue's YES ask (0–1)
    alt_venue_ev_pct: Optional[float] = None       # the other venue's taker EV (fraction)
    # Full venue option set for the display dropdown: every venue leg quoting
    # this exact bet (same outcome + side), best-execution winner first. Each
    # entry is a full EVGap carrying its own venue / price / taker+maker EV /
    # kelly / market_id, so the dashboard can offer a venue dropdown and
    # re-target pick/fill to the chosen venue. None (or a single element) means
    # only one venue quotes the bet — no dropdown. View-layer only: set by
    # evmax.ev.best_execution.collapse_best_execution, never persisted. Nested
    # option legs carry venue_options=None (no recursion).
    venue_options: Optional[list["EVGap"]] = None
    # The Kelly fraction this gap carried BEFORE a shadow gate zeroed
    # kelly_fraction (partial blend, venue firewall / bankroll-venue scope,
    # league shadow list, non-sharp anchor). Display only: the play list shows
    # it as the would-be stake of a shadow row. kelly_fraction stays 0, so the
    # exposure guard, the portfolio ledger and persistence never act on it.
    # None = never zeroed (kelly_fraction is the stake). See zero_live_kelly.
    shadow_kelly_fraction: Optional[float] = None

    @property
    def edge_label(self) -> str:
        if self.ev_pct >= 0.10:
            return "STRONG"
        if self.ev_pct >= 0.05:
            return "GOOD"
        return "MARGINAL"

    @property
    def implied_prob(self) -> float:
        return self.kalshi_yes_price

    @property
    def display_label(self) -> str:
        """Human-readable label: team + market type + line where applicable.

        Delegates to the canonical formatter so every surface (CLI, web,
        notifier) renders outcomes identically.
        """
        return format_outcome_label(
            yes_team=self.yes_team,
            market_type=self.market_type,
            line=self.line,
            prop_player_name=self.prop_player_name,
            prop_stat_type=self.prop_stat_type,
            prop_threshold=self.prop_threshold,
        )

    @property
    def confidence_stars(self) -> int:
        """0–3 confidence stars based on match quality, volume, and signal quality."""
        stars = 0
        if self.match_confidence >= 0.90:
            stars += 1
        if self.volume_usd >= 5000:
            stars += 1
        # Extra star for multi-book consensus OR model blend
        if self.book_count >= 2 or self.model_sources not in ("sharp", "sharp(capped)"):
            stars += 1
        return stars

    @property
    def stars_display(self) -> str:
        n = self.confidence_stars
        return "★" * n + "☆" * (3 - n)

    def summary(self) -> str:
        return (
            f"[{self.edge_label}] {self.display_label} | {self.sector.upper()} "
            f"| Kalshi={self.kalshi_yes_price:.2f} TrueP={self.blended_true_prob:.3f} "
            f"EV={self.ev_pct*100:.1f}% Kelly={self.kelly_fraction*100:.2f}% {self.stars_display}"
        )


# Sectors listed here only produce LIVE plays when every required model
# contributed to the blend. Tennis requires the four primary signal models;
# tennis_h2h (needs ≥3 prior meetings) and tennis_ranking_trend (needs fresh
# weekly snapshots for both players) are deliberately optional — they
# structurally can't fire on most matches. Walk-forward evidence
# (scripts/compare_tennis_blend_buckets.py, n=2576 leak-free 2025+2026):
# the full blend beats sharp by +2.6 Brier/1000 while a sparse blend is a
# wash — sharp-passthrough "edges" are thin Kalshi-vs-Pinnacle arb, not
# model edge.
REQUIRED_BLEND_MODELS: dict[str, frozenset] = {
    "tennis": frozenset({
        "tennis_surface",
        "tennis_serve_return",
        "tennis_form",
        "tennis_advanced",
    }),
}

# Sectors where a LIVE play additionally requires at least `min_count`
# non-sharp models in the blend for the listed market types. Complements
# REQUIRED_BLEND_MODELS (all-of): this is an any-N-of floor, so early-season
# or newly-promoted teams aren't all-or-nothing — any one of elo/form/
# poisson/xg satisfies it. Sectors absent here (ufc, lol, cs2, ...)
# are unaffected: sharp-dominance there is by design.
#
# Motivation (2026-07-18): MLS was scanned (KXMLSGAME, 2026-07-09) before
# it was ever seeded, so every MLS gap blended to model_sources='sharp'
# and 11 sharp-passthrough rows logged as LIVE plays — thin Kalshi-vs-
# Pinnacle arb, not model edge (the exact failure the tennis gate exists
# to suppress). Soccer totals are deliberately NOT listed: no model prices
# them, so a floor would demote 100% of them — that is a separate product
# decision.
MIN_NONSHARP_MODELS: dict[str, dict] = {
    "soccer":   {"min_count": 1, "market_types": frozenset({"moneyline"})},
    "worldcup": {"min_count": 1, "market_types": frozenset({"moneyline", "advance"})},
    # NCAA football: same failure mode as MLS — early-season and unseeded/FCS
    # opponents blend to sharp-only, which is thin Kalshi-vs-Pinnacle arb, not
    # model edge. Require ≥1 genuine model (elo/form/ncaaf_efficiency_v2) on a live
    # moneyline play; sharp-only rows demote to shadow. (ncaaf launches shadow,
    # so this bites at promotion, exactly when it should.)
    "ncaaf":    {"min_count": 1, "market_types": frozenset({"moneyline"})},
    # NHL (2026-09-22): nhl_xg fires from opening night on its regressed prior
    # and elo is seeded, so a sharp-only NHL moneyline means a model went
    # missing (unresolved team name, blanked state) — thin Kalshi-vs-Pinnacle
    # arb, not model edge. nhl ships shadow, so this bites at promotion.
    "nhl":      {"min_count": 1, "market_types": frozenset({"moneyline"})},
    # College basketball (2026-11-11): both sectors are LIVE, and the
    # efficiency stack stays dark each November until the current-season
    # reseed reaches MIN_GAMES. Unseeded teams then blend to sharp-only:
    # 3 of 21 NCAAB moneyline games from 2026-11-03 to 11-11 logged
    # model_sources='sharp' as live plays (divergence 0.00pp).
    "ncaab":    {"min_count": 1, "market_types": frozenset({"moneyline"})},
    "ncaaw":    {"min_count": 1, "market_types": frozenset({"moneyline"})},
}

# Tokens in model_sources that are NOT independent model signal: the sharp
# anchor itself, adjustment layers applied on top of the blend, pricing
# derivations, and side flags. "sharp(capped)" rows count zero non-sharp
# models — a capped row's final price IS the sharp price.
_NON_MODEL_TOKENS = frozenset({
    "", "sharp", "sharp(capped)", "injury", "late_news", "rest", "playoff",
    "advance_derived", "spread_dist", "total_dist", "no_side",
    # sharp_ladder = priced off the book's own alt-spread rung; it is the sharp
    # price, not an independent model signal, so it counts as non-model.
    "sharp_ladder",
    # spread_pmf = the key-number margin PMF (models_ml/spread_pmf.py) that
    # replaces spread_dist on _PMF_SECTORS. A pricing method, not a model.
    "spread_pmf",
    # puck_line = NHL spread priced at Pinnacle's own posted puck-line rung
    # (models_ml/spread_distribution.py). The sharp price, not a model.
    "puck_line",
    # total_pmf = total priced by the fitted LinePMF off the matched Pinnacle
    # total (a pricing derivation of the sharp line, not an independent model)
    "total_pmf",
    # model_anchor stands where `sharp` would: the anchor was our own blend
    "model_anchor",
    # soft_anchor: the anchor was another (retail) book's line
    # (evmax/clients/soft_anchor.py). Not a model, and not a sharp price.
    "soft_anchor",
    # maker_pilot = sized by the maker-only pilot lane (evmax/ev/maker_pilot.py).
    # An execution/sizing tag, not a model.
    "maker_pilot",
    # gap_cap = oversized venue-vs-probability gap (evmax/ev/gap_cap.py).
    # A demotion tag, not a model.
    "gap_cap",
})

# How much of the possession-sim cover probability to mix into the market-anchored
# spread price (the remainder is the Pinnacle-CDF SpreadDistributionModel). Default
# 0.35; per-sector overrides win.
#
# wnba=0.0: the WNBA spread walk-forward (scripts/backtest_wnba_spread_walkforward.py,
# leak-free, n=89 main-line games over 2026-to-date) shows the sim is strictly behind
# the market and the blend Brier is MONOTONIC in sim weight — every increment hurts
# (main-line Brier vs Kalshi 0.2394@w=0 -> 0.2465@w=0.35; vs Pinnacle 0.2518 -> 0.2562).
# Early-season Bayesian shrinkage compresses team margins, so favorites are under-
# priced — the same variance-dominated story as WNBA totals (project_wnba_totals_no_edge).
# Keep WNBA spread market-anchored; re-run the walk-forward once a fuller season has
# accrued before reintroducing any sim weight. NBA stays at 0.35 (untested here).
SPREAD_SIM_WEIGHT_DEFAULT: float = 0.35
SPREAD_SIM_WEIGHT_OVERRIDES: dict[str, float] = {
    "wnba": 0.0,
}


def spread_sim_weight(sector: Optional[str]) -> float:
    """Sim blend weight for a sector's spread price (see SPREAD_SIM_WEIGHT_*)."""
    return SPREAD_SIM_WEIGHT_OVERRIDES.get(
        (sector or "").lower(), SPREAD_SIM_WEIGHT_DEFAULT
    )


def scale_adjustment_to_model_share(
    pre: float, adjusted: float, model_weight: float
) -> float:
    """Keep only the model's share of an injury/rest/playoff adjustment shove.

    The injury / rest / playoff layers estimate the FULL win-probability impact
    of news (a star OUT, a rested starter, a Game-7 home edge). They are applied
    on top of ``blended_prob``, which is ``effective_sharp_weight * sharp +
    (1 - effective_sharp_weight) * model``. Sharp — the dominant weight — has
    already priced known news (that is exactly why these layers are skipped for
    spreads). Only the model portion of the blend is uninformed, so re-applying
    the FULL impact double-counts what sharp already knows and over-corrects the
    blend by ``effective_sharp_weight * impact``.

    ``model_weight`` is ``1 - effective_sharp_weight`` — the share of the blend
    the adjustment is entitled to move. A sharp-only or drift-capped blend has
    no model share (``model_weight == 0``), so the adjustment is fully
    suppressed (pure sharp already prices the news).

    Backtest (n=353 injury moneyline rows, 100% Pinnacle-close coverage): the
    Pinnacle close realizes only ~9% of the full shove — regressing the realized
    line move on our shove gives a slope of 0.09 [95% CI -0.01, 0.20], which
    excludes 1.0 (full) and brackets the model-share scale. Full impact is
    ~6-10x too large. Reproduce via scripts/backtest_adjustment_scaling.py.
    """
    return pre + model_weight * (adjusted - pre)


def has_full_blend(
    sector: Optional[str],
    model_sources: Optional[str],
    market_type: Optional[str] = None,
) -> bool:
    """True when the sector's blend requirements are satisfied.

    Two independent checks, both must pass:
    - REQUIRED_BLEND_MODELS (all-of): every listed model contributed.
    - MIN_NONSHARP_MODELS (any-N-of floor): at least ``min_count`` genuine
      model tokens (non-sharp, non-adjustment) contributed for the listed
      market types. When ``market_type`` is None the floor applies
      unscoped (fail-closed) — the single production call site always
      passes the market type.

    Sectors without entries in either config always pass.
    """
    sec = (sector or "").lower()
    contributing = {tok.strip() for tok in (model_sources or "").split("+")}

    # A row anchored on our own model (no sharp line existed) is a measurement,
    # never a play: see evmax/agents/models/model_anchor.py.
    if "model_anchor" in contributing or "soft_anchor" in contributing:
        return False

    # Oversized gap vs the venue price (evmax/ev/gap_cap.py): never a play.
    if GAP_CAP_TOKEN in contributing:
        return False

    required = REQUIRED_BLEND_MODELS.get(sec)
    if required and not (required <= contributing):
        return False

    # Ladder-only spreads: a rung with no Pinnacle price at its line still prices
    # through the model (spread_pmf) but is backend-only — logged shadow for
    # evaluation, never displayed or sized. Fail-closed when market_type is None.
    # Exception: a shallow rung the maker-only pilot sized (evmax/ev/maker_pilot.py)
    # is a displayed MAKER play; it still persists shadow until its order fills.
    if spread_ladder_required(sec) and market_type in (None, "spread"):
        if "sharp_ladder" not in contributing and MAKER_PILOT_TOKEN not in contributing:
            return False

    floor = MIN_NONSHARP_MODELS.get(sec)
    if floor and (market_type is None or market_type in floor["market_types"]):
        if len(contributing - _NON_MODEL_TOKENS) < floor["min_count"]:
            return False

    return True


def zero_live_kelly(gap: "EVGap") -> "EVGap":
    """Copy of ``gap`` with its live Kelly zeroed for a shadow gate.

    The pre-zero Kelly moves to ``shadow_kelly_fraction`` so the play list can
    show what the row would stake if its lane were live. A gap zeroed twice
    keeps the first (non-zero) value.
    """
    import dataclasses

    keep = gap.kelly_fraction if gap.kelly_fraction > 0 else gap.shadow_kelly_fraction
    return dataclasses.replace(gap, kelly_fraction=0.0, shadow_kelly_fraction=keep)


def display_kelly_fraction(gap) -> float:
    """Kelly fraction to DISPLAY as a row's stake: the live Kelly when it is
    positive, else the would-be Kelly a shadow gate zeroed. Accepts an EVGap or
    a play-list dict. Never use it for sizing, exposure or persistence."""
    get = gap.get if isinstance(gap, dict) else (lambda k: getattr(gap, k, None))
    live = float(get("kelly_fraction") or 0.0)
    if live > 0:
        return live
    return float(get("shadow_kelly_fraction") or 0.0)


def _minutes_to_tipoff(event_date: Optional[datetime]) -> Optional[int]:
    """Minutes between scan time and event start, or None if unknown.

    Negative values are clamped to 0 — happens occasionally when scans
    fire after a game already started but Kalshi still has the market
    listed (pre-tipoff exclusives that resolved late, sport rescheduled,
    etc.). For CLV stratification we only care about pre-tipoff windows.
    """
    if event_date is None:
        return None
    now = datetime.now(timezone.utc)
    et = event_date if event_date.tzinfo else event_date.replace(tzinfo=timezone.utc)
    delta = (et - now).total_seconds() / 60.0
    return max(0, int(delta))


def _scan_now() -> datetime:
    """Clock for the pre-start gate. Tests with fixed-date fixtures freeze it."""
    return datetime.now(timezone.utc)


def _event_started(sharp, now: Optional[datetime] = None) -> bool:
    """True when the sharp record's start time is at or before ``now``.

    Pinnacle's guest API keeps serving a matchup's FROZEN pre-game line for
    40+ minutes after the start (2026-11-14 Le Moyne vs Manhattan: start
    23:00Z, same 0.551/0.449 line still served at 23:39Z). The venue ask is
    in-play by then, so pricing it against the frozen line produces phantom
    edges (+135% EV logged live). Only the sharp start time is used: a venue
    ``event_date`` is a noon-UTC ticker-date anchor, not a start time. A
    record with no start time is NOT treated as started (fail-open, the
    pre-existing behaviour).
    """
    start = getattr(sharp, "event_date", None)
    if start is None:
        return False
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return start <= (now or _scan_now())


def _maker_bid_plan(
    true_prob: float,
    ask: float,
    best_bid: Optional[float],
    maker_limit: Optional[float],
    fee_venue: Optional[str],
    spread_pct: float,
    kelly_base: float,
    max_kelly: float,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Resolve the actionable maker rest price, its EV, and a suggested size.

    Returns ``(bid_price, bid_ev, bid_kelly_fraction)`` — the concrete price to
    rest a maker buy at, the maker EV if it fills there, and the Kelly fraction
    sized at that fill (all None when there's no fillable +EV maker rest price,
    or when fee accounting is off so ``fee_venue`` is None). See
    :func:`evmax.ev.calculator.suggested_maker_bid`.
    """
    if fee_venue is None:
        return None, None, None
    bid = suggested_maker_bid(best_bid, ask, maker_limit)
    if bid is None:
        return None, None, None
    eff = effective_price(bid, fee_venue, maker=True)
    if not (0.0 < eff < 1.0):
        return bid, None, None
    ev, edge = calculate_ev(eff, true_prob)
    kelly = compute_kelly(
        true_prob=true_prob,
        payout_decimal=1.0 / eff,
        edge_pct=edge,
        spread_pct=spread_pct,
        base_fraction=kelly_base,
        max_kelly=max_kelly,
    )
    return bid, ev, kelly.kelly_fraction


def _total_event_title(sharp: SharpOdds) -> str:
    """Display title for a totals market.

    Totals SharpOdds carry ``outcome_a_label`` / ``outcome_b_label`` of
    "over" / "under", so using them as the matchup yields a useless
    "over vs under" event title. Derive the team matchup from the event_id
    slug instead (e.g. ``baseball::2026-06-02::redsox_vs_orioles::total::6.5``
    → "Redsox vs Orioles"). Falls back to the outcome labels if the slug
    can't be parsed.
    """
    parts = (sharp.event_id or "").split("::")
    if len(parts) >= 3 and "_vs_" in parts[2]:
        return " vs ".join(p.replace("_", " ").title() for p in parts[2].split("_vs_"))
    return f"{sharp.outcome_a_label or '?'} vs {sharp.outcome_b_label or '?'}"


def _dedup_mutually_exclusive_sides(gaps: "list[EVGap]") -> "list[EVGap]":
    """Drop the lower-EV gap when two bets cover opposite sides of a market.

    A Kalshi market quotes YES on each side independently — same event_id +
    market_type + line, different yes_team. The outcomes are mutually
    exclusive (only one can win), so logging both is a vig double-pay with
    no net edge. Keep the higher-EV side per ``(venue, event_id,
    market_type, |line|)`` group. The venue is in the key because each book
    quotes independently — the same game's Kalshi and Polymarket US markets
    are distinct bets, and the no-middling argument only applies to two
    sides of the SAME book's market. Player props are exempt: Kalshi posts
    each threshold (e.g. 20+ / 25+ / 30+ points for the same player) as a
    separate market, and those are independent bets, not opposite sides of
    the same market.
    """
    best: dict[tuple, "EVGap"] = {}
    pass_through: list["EVGap"] = []
    for g in gaps:
        if g.market_type == "player_prop":
            pass_through.append(g)
            continue
        line_key = abs(g.line) if g.line is not None else 0.0
        key = (getattr(g, "venue", "kalshi"), g.event_id, g.market_type, line_key)
        prev = best.get(key)
        if prev is None or (g.ev_pct or 0) > (prev.ev_pct or 0):
            best[key] = g
    return list(best.values()) + pass_through


class EVGapAgent(Agent):
    """
    Matches Kalshi markets to sharp events and computes EV gaps.

    YES-team alignment:
      Kalshi has one YES market per team/outcome.  outcome_a in SharpOdds is always
      the home/favored team (Pinnacle convention).  When the YES side of a Kalshi
      market is the away team, we use true_prob_b (and blended.true_prob_b) instead
      of the default true_prob_a.

    Model blend integration:
      BlendedPrediction objects (from EnsembleModelAgent) carry both true_prob_a and
      true_prob_b.  EVGapAgent picks the correct side based on YES alignment and
      applies injury adjustments on top.
    """

    name = "ev_gap"
    description = (
        "Matches Kalshi markets to Pinnacle odds, aligns YES probabilities, "
        "applies model blend and injury adjustments, computes EV gaps ≥ threshold."
    )

    # Line velocity thresholds (pp/hr)
    _STEAM_THRESHOLD = 1.5   # |velocity| > this → "STEAM" flag
    _STALE_HOURS = 4         # no line history in this many hours → "STALE"

    def __init__(self) -> None:
        super().__init__()
        self._settings = get_settings()
        self._matching = MatchingEngine()
        self._prop_matcher = PropMatcher()
        self._spread_model = SpreadDistributionModel()
        self._total_model = TotalDistributionModel()
        self._no_pitcher_skips = 0
        # Sizing layers config (edge shrinkage / depth liquidity), built once so
        # the shrinkage state file is read at most once per agent. All layers are
        # off by default → size_position reduces to the old compute_kelly path.
        self._sizing_cfg = SizingConfig.from_settings(self._settings)
        # Per-sector count of markets dropped because the YES side could not be
        # aligned to a sharp outcome (evmax.matching.alignment). Surfaced in
        # the cycle summary so a broken alias map shows up as a number, not
        # as a silently missing play.
        self._alignment_failures: dict[str, int] = {}
        try:
            from evmax.archiver import DataArchiver
            self._archiver = DataArchiver()
        except Exception:
            self._archiver = None

    async def run(self, request: AgentRequest) -> AgentResponse:
        sector = request.sector
        markets: list[PredictionMarket] = request.params.get("kalshi_markets", [])
        sharp_list: list[SharpOdds] = request.params.get("sharp_odds", [])
        blended_preds: dict = request.params.get("blended_preds", {})
        injuries: dict = request.params.get("injuries", {})
        standings: dict = request.params.get("standings", {})
        playoff_data: dict = request.params.get("playoff_data", {})
        model_sources: dict[str, str] = request.params.get("model_sources", {})
        kelly_base: float = request.params.get("kelly_base_fraction", 0.25)
        steam_events: set[str] = request.params.get("steam_events", set())
        self._possession_sim = request.params.get("possession_sim_agent")
        self._wnba_possession_sim = request.params.get("wnba_possession_sim_agent")

        self.log.info(
            "ev_gap_start",
            sector=sector,
            markets=len(markets),
            sharp_events=len(sharp_list),
            model_overrides=len(blended_preds),
        )

        # Split prop markets from regular markets
        prop_markets = [m for m in markets if m.market_type == MarketType.player_prop]
        regular_markets = [m for m in markets if m.market_type != MarketType.player_prop]
        sharp_props = [s for s in sharp_list if s.prop_player_name is not None]
        sharp_regular = [s for s in sharp_list if s.prop_player_name is None]

        matched = self._matching.match_all(regular_markets, sharp_regular)
        prop_matched = self._prop_matcher.match_all(prop_markets, sharp_props)
        gaps: list[EVGap] = []

        # Pre-start gate: never price a market whose game has already started
        # (see _event_started). Applies to every sector and market type.
        now = _scan_now()
        n_before = len(matched) + len(prop_matched)
        matched = [t for t in matched if not _event_started(t[1], now)]
        prop_matched = [t for t in prop_matched if not _event_started(t[1], now)]
        n_started = n_before - len(matched) - len(prop_matched)
        if n_started:
            self.log.info("ev_gap_started_events_skipped", sector=sector, count=n_started)

        for market, sharp, confidence in matched:
            yes_gap, blend_payload = self._evaluate_pair(
                market=market,
                sharp=sharp,
                confidence=confidence,
                sector=sector,
                blended_preds=blended_preds,
                injuries=injuries,
                standings=standings,
                playoff_data=playoff_data,
                model_sources=model_sources,
                kelly_base=kelly_base,
                steam_events=steam_events,
                return_blend=True,
            )
            if yes_gap is not None:
                gaps.append(yes_gap)

            # For spreads, also evaluate the NO side (i.e. the opposing
            # team's "+spread"). NO on a "Team X wins by N+" Kalshi ticker
            # is the only way to get +spread exposure — there is no Kalshi
            # ticker for "Team Y +N.5". Vig guarantees only one of YES / NO
            # can be +EV at a given price/prob, so we never double-count.
            if (
                market.market_type == MarketType.spread
                and market.line is not None
                and blend_payload is not None
            ):
                no_gap = self._build_no_side_spread_gap(
                    market=market,
                    sharp=sharp,
                    blend_payload=blend_payload,
                    confidence=confidence,
                    sector=sector,
                    kelly_base=kelly_base,
                    steam_events=steam_events,
                )
                if no_gap is not None:
                    gaps.append(no_gap)

            # Totals are framed YES = OVER on Kalshi, so the UNDER is only
            # reachable as the NO side — mirror the spread NO-side derivation.
            if (
                market.market_type == MarketType.total
                and market.line is not None
                and blend_payload is not None
            ):
                no_gap = self._build_no_side_total_gap(
                    market=market,
                    sharp=sharp,
                    blend_payload=blend_payload,
                    confidence=confidence,
                    sector=sector,
                    kelly_base=kelly_base,
                    steam_events=steam_events,
                )
                if no_gap is not None:
                    gaps.append(no_gap)

        for market, sharp, confidence in prop_matched:
            gap = self._evaluate_prop_pair(
                market=market,
                sharp=sharp,
                confidence=confidence,
                sector=sector,
                kelly_base=kelly_base,
                injuries=injuries,
            )
            if gap is not None:
                gaps.append(gap)

        # Oversized-gap cap (evmax/ev/gap_cap.py): a price more than
        # GAP_CAP_PP below our probability is the venue being right, not an
        # edge. Tagged + demoted to shadow; still logged for measurement.
        n_capped = apply_gap_cap(gaps, self._settings.fees_in_pricing)
        if n_capped:
            self.log.info("ev_gaps_gap_capped", sector=sector, count=n_capped)

        gaps.sort(key=lambda g: g.ev_pct, reverse=True)

        # No-middling dedup: when Kalshi's vig is wide enough that BOTH
        # sides of a market (Lakers ML vs Warriors ML; Lakers -7.5 vs
        # Warriors +7.5; Over vs Under same line) pass our EV threshold,
        # we used to log both. The outcomes are mutually exclusive so
        # we're effectively arbing against ourselves and paying Kalshi
        # vig twice. Industry-standard sharp-bettor convention (OddsJam,
        # Unabated): keep only the higher-EV side per (event, market_type,
        # |line|) group. Player props are exempt — different thresholds on
        # the same player+stat are genuinely independent bets (Kalshi
        # posts 20+ / 25+ / 30+ as separate markets, none are "opposites").
        gaps = _dedup_mutually_exclusive_sides(gaps)
        gaps.sort(key=lambda g: g.ev_pct, reverse=True)

        self.log.info("ev_gaps_found", sector=sector, count=len(gaps))
        if self._no_pitcher_skips:
            self.log.info(
                "baseball_ml_skipped_no_pitcher_summary",
                sector=sector,
                count=self._no_pitcher_skips,
            )
            self._no_pitcher_skips = 0
        if self._alignment_failures.get(sector):
            self.log.warning(
                "yes_alignment_failed_summary",
                sector=sector,
                count=self._alignment_failures[sector],
                hint="fix the sector alias map / series code map — these markets were not priced",
            )
            self._alignment_failures[sector] = 0

        await self.publish(f"ev.gaps.{sector}", gaps, request.correlation_id)

        return AgentResponse(
            agent_name=self.name,
            sector=sector,
            data=gaps,
        )

    # ------------------------------------------------------------------
    # Possession-sim dispatch
    # ------------------------------------------------------------------

    def _sim_for_sector(self, sector: str):
        """Return the possession-sim agent for a given sector, or None.

        NBA and WNBA each have their own possession-sim agent with
        sector-tuned constants (HOME_EDGE_PTS, SCORE_STDEV, pace clip).
        Other sectors don't have a sim integration and return None.
        """
        s = (sector or "").lower()
        if s == "nba":
            return getattr(self, "_possession_sim", None)
        if s == "wnba":
            return getattr(self, "_wnba_possession_sim", None)
        return None

    # ------------------------------------------------------------------
    # Line velocity
    # ------------------------------------------------------------------

    def _compute_velocity(self, event_id: str) -> tuple[float | None, str | None]:
        """Compute line velocity (pp/hr) and flag from archived line history.

        Returns (velocity, flag) where flag is "STEAM", "STALE", or None.
        """
        if self._archiver is None:
            return None, None

        try:
            history = self._archiver.get_line_history(event_id, hours=6)
        except Exception:
            return None, None

        if len(history) < 2:
            if not history:
                return None, "STALE"
            return None, None

        # Compute velocity from first to last snapshot
        first_time, first_prob = history[0]
        last_time, last_prob = history[-1]

        try:
            from datetime import datetime as _dt
            t0 = _dt.fromisoformat(first_time)
            t1 = _dt.fromisoformat(last_time)
            hours_elapsed = (t1 - t0).total_seconds() / 3600.0
        except Exception:
            return None, None

        if hours_elapsed < 0.01:
            return 0.0, None

        # Velocity in probability points per hour (multiply by 100 for pp/hr)
        velocity_pp_hr = ((last_prob - first_prob) * 100) / hours_elapsed

        if abs(velocity_pp_hr) > self._STEAM_THRESHOLD:
            return round(velocity_pp_hr, 2), "STEAM"

        # Check staleness: if all snapshots are old (> _STALE_HOURS ago)
        try:
            from datetime import datetime as _dt, timezone as _tz
            now = _dt.now(_tz.utc)
            last_dt = _dt.fromisoformat(last_time)
            if not last_dt.tzinfo:
                from datetime import timezone as _tz2
                last_dt = last_dt.replace(tzinfo=_tz2.utc)
            hours_since_last = (now - last_dt).total_seconds() / 3600.0
            if hours_since_last > self._STALE_HOURS:
                return round(velocity_pp_hr, 2), "STALE"
        except Exception:
            pass

        return round(velocity_pp_hr, 2), None

    # ------------------------------------------------------------------
    # Core evaluation
    # ------------------------------------------------------------------

    def _evaluate_pair(
        self,
        market: PredictionMarket,
        sharp: SharpOdds,
        confidence: float,
        sector: str,
        blended_preds: dict,
        injuries: dict,
        standings: dict | None = None,
        playoff_data: dict | None = None,
        model_sources: dict[str, str] | None = None,
        kelly_base: float = 0.25,
        steam_events: Optional[set] = None,
        return_blend: bool = False,
    ):
        """Evaluate a Kalshi/Sharp pair for the YES side.

        Default: returns the EVGap or None (legacy).

        When return_blend=True: returns a 2-tuple (gap_or_none, blend_payload).
        blend_payload is None when the YES blend itself could not be computed
        (alignment failed, spread line too far, type mismatch) — caller MUST
        skip NO-side derivation in that case. It is non-None as soon as the
        full blend pipeline (alignment → spread/total dist → model blend →
        drift cap → injuries / standings / playoff) has produced a sound
        blended_prob, even if YES later fails the EV threshold or dead-book
        guard. NO-side derivation is therefore safe to attempt whenever
        blend_payload is not None.
        """
        def _ret(gap, payload):
            return (gap, payload) if return_blend else gap

        if market.yes_price <= 0 or market.yes_price >= 1.0:
            return _ret(None, None)

        # A market_type disabled for this sector (e.g. baseball totals) never
        # gets persisted regardless of what the blend produces — skip the
        # spread/total distribution model and the rest of the pipeline before
        # doing that work, rather than computing a gap only to drop it later.
        if get_mode(sector, market.market_type.value) == "disabled":
            return _ret(None, None)

        # ------------------------------------------------------------------
        # Type-mismatch guards: incompatible market/sharp combinations
        # ------------------------------------------------------------------
        is_total = market.market_type == MarketType.total
        is_sharp_total = sharp.total_line is not None

        # Totals market must match totals sharp record and vice versa
        if is_total and not is_sharp_total:
            return _ret(None, None)
        if not is_total and is_sharp_total:
            return _ret(None, None)

        # Moneyline must not match spread record
        if market.market_type == MarketType.moneyline and sharp.spread_line is not None:
            return _ret(None, None)

        # Advance markets (knockout winner incl. ET/pens) must pair with an
        # advance sharp record and vice versa — the regulation 3-way and the
        # advance market price different events on the same game.
        is_advance = market.market_type == MarketType.advance
        if is_advance != sharp.event_id.endswith(ADVANCE_SUFFIX):
            return _ret(None, None)

        # Reject team scoring props mistakenly typed as totals (e.g. "Lakers O109.5")
        if is_total and market.line is not None and not is_game_total(market.line, sector):
            return _ret(None, None)

        # ------------------------------------------------------------------
        # Step 1: YES-side alignment (which sharp prob belongs to the YES side?)
        # ------------------------------------------------------------------
        # Delegated to evmax.matching.alignment — the ONE place this question
        # is answered. Canonical equality / unique token-subset / venue-team
        # code resolution; never fuzzy, never "default to outcome A". An
        # unresolvable YES side is not priced (fail-clear).
        alignment = align_yes_side(market, sharp, self._matching.normalizer_for(sector))
        if alignment is None:
            self._alignment_failures[sector] = self._alignment_failures.get(sector, 0) + 1
            self.log.warning(
                "yes_alignment_failed",
                sector=sector,
                market_id=market.id,
                yes_team=market.yes_team,
                outcome_a=sharp.outcome_a_label,
                outcome_b=sharp.outcome_b_label,
                home=market.team_home,
                away=market.team_away,
            )
            return _ret(None, None)
        sharp_true_prob = alignment.sharp_prob(sharp)
        if sharp_true_prob is None:
            return _ret(None, None)
        yes_is_outcome_b = alignment.is_outcome_b
        yes_is_under = alignment.is_under
        is_draw = alignment.outcome is YesOutcome.DRAW
        if alignment.method == "price":
            self.log.info(
                "yes_alignment_price_fallback",
                sector=sector, market_id=market.id, yes_team=market.yes_team,
                outcome=alignment.outcome.value,
            )
        if alignment_looks_suspect(alignment, market.yes_price, sharp):
            self.log.warning(
                "yes_alignment_suspect",
                sector=sector, market_id=market.id, yes_team=market.yes_team,
                outcome=alignment.outcome.value, method=alignment.method,
                ask=market.yes_price, sharp_yes=sharp_true_prob,
                outcome_a=sharp.outcome_a_label, outcome_b=sharp.outcome_b_label,
            )

        # ------------------------------------------------------------------
        # Step 2a: Spread markets — blend Pinnacle CDF with sim distribution
        # ------------------------------------------------------------------
        used_spread_model = False
        used_spread_ladder = False
        # Pricing-method token for the CDF/PMF path: `spread_dist` (normal CDF)
        # or `spread_pmf` (key-number margin PMF, _PMF_SECTORS in
        # spread_distribution.py). Lets the CLV gate isolate PMF-priced rows.
        spread_method = SPREAD_DIST_TOKEN
        if market.market_type == MarketType.spread and market.line is not None:
            # Ladder hit: the matched Pinnacle record is the rung for THIS line
            # (its |spread_line| ≈ the market |line|), so `sharp_true_prob` — the
            # book's devigged cover prob, already oriented to the YES side by
            # align_yes_side above — IS the fair. No CDF, no σ, no sim overlay:
            # we read the book's own price instead of extrapolating one. Inert
            # while the flag is off (the matcher emits no exact-line alt rungs,
            # and a main-line rung still takes the CDF path below).
            ladder_hit = (
                spread_ladder_enabled(sector)
                and spread_rung_prices_yes(
                    market, sharp, alignment, spread_ladder_tolerance(sector),
                )
            )
            if not ladder_hit and sharp.is_alternate:
                # An alternate rung that is not this YES contract's bet cannot
                # anchor the CDF/PMF either (both anchor on the MAIN line).
                return _ret(None, None)
            if ladder_hit:
                used_spread_model = True   # skip the ensemble blend (step 3)
                used_spread_ladder = True
                # sharp_true_prob already set from alignment.sharp_prob(sharp).
            else:
                spread_result = self._spread_model.predict(
                    sharp_odds=sharp,
                    target_line=market.line,
                    sector=sector,
                    yes_is_underdog=yes_is_outcome_b,
                )
                if spread_result is None:
                    # CDF gap-filler bailed (line too far) — blend is unreliable
                    # for both YES and NO. Skip the NO-side too.
                    return _ret(None, None)
                sharp_true_prob = spread_result.true_prob
                used_spread_model = True
                spread_method = spread_result.method

                # Blend with PossessionSim margin distribution for NBA/WNBA.
                # The sim's `cover_probability` is computed from the raw
                # outcome_a-perspective margin distribution; we MUST pass
                # the original `yes_is_outcome_b` so it flips correctly when
                # YES is the underdog. (Earlier a post-reset value of False
                # silently fed the favorite's cover prob into underdog-cover
                # spreads — inflating EVs by 30+pp.)
                sim_weight = spread_sim_weight(sector)
                sim = self._sim_for_sector(sector) if sim_weight > 0 else None
                if sim is not None:
                    sim_prob = sim.cover_probability(
                        sharp.event_id, market.line, yes_is_underdog=yes_is_outcome_b,
                    )
                    if sim_prob is not None:
                        sharp_true_prob = (1.0 - sim_weight) * sharp_true_prob + sim_weight * sim_prob
                        used_spread_model = True

                # Do NOT reset yes_is_outcome_b here. sharp_true_prob is now
                # the YES-side cover prob (already aligned). Step 3 (model
                # blend) is guarded by skip_blend=True for spreads, so no
                # double-swap risk. Steps 4–4c (injury / standings / playoff)
                # do their own orientation flip via:
                #   true_prob_a = blended_prob if not yes_is_outcome_b else 1 - blended_prob
                # which only puts the YES cover prob on the right team if
                # yes_is_outcome_b reflects the actual alignment. Forcing it
                # to False here previously caused underdog-cover injury
                # adjustments to flow in the WRONG direction (e.g., PHI
                # injured → P(PHI covers) went UP).

        # ------------------------------------------------------------------
        # Step 2b: Total markets — use TotalDistributionModel (line-adjusted)
        # ------------------------------------------------------------------
        used_total_model = False
        total_method = TOTAL_DIST_TOKEN
        if is_total and market.line is not None and total_rung_is_exact(
            sector, sharp.total_line, market.line,
        ):
            # Layered stack, step 1: the matched Pinnacle total IS this line, so
            # `sharp_true_prob` (the book's devigged over / under, already on the
            # YES side) is the fair. No curve, no sim overlay.
            used_total_model = True
            total_method = TOTAL_LADDER_TOKEN
        elif is_total and market.line is not None:
            total_result = self._total_model.predict(
                sharp_odds=sharp,
                target_line=market.line,
                sector=sector,
                yes_is_under=yes_is_under,
            )
            if total_result is not None:
                sharp_true_prob = total_result.true_prob
                used_total_model = True
                total_method = total_result.method

                # Layered sectors price off the sharp book's distribution only.
                sim = None if total_ladder_enabled(sector) else self._sim_for_sector(sector)
                if sim is not None:
                    sim_prob = sim.total_probability(
                        sharp.event_id, market.line, is_over=not yes_is_under,
                    )
                    if sim_prob is not None:
                        sim_weight = 0.35
                        sharp_true_prob = (1.0 - sim_weight) * sharp_true_prob + sim_weight * sim_prob
            # If None (line too far), fall through with raw Pinnacle over/under prob

        # ------------------------------------------------------------------
        # Step 2c: Advance markets — derive the model's advance prob from the
        # SAME game's regulation 3-way blend (keyed without the ::advance
        # suffix). The ensemble never produces advance probs directly.
        # ------------------------------------------------------------------
        used_advance_model = False
        advance_model_prob: Optional[float] = None
        advance_base_blend = None
        if is_advance:
            base_key = sharp.event_id[: -len(ADVANCE_SUFFIX)]
            advance_base_blend = blended_preds.get(base_key)
            if advance_base_blend is not None:
                adv_a = derive_advance_prob(
                    advance_base_blend.true_prob_a,
                    advance_base_blend.true_prob_b,
                    getattr(advance_base_blend, "true_prob_draw", None),
                )
                if adv_a is not None:
                    advance_model_prob = 1.0 - adv_a if yes_is_outcome_b else adv_a
                    used_advance_model = True

        skip_blend = used_spread_model or used_total_model or is_total or is_advance

        # ------------------------------------------------------------------
        # Step 3: Model blend override — skip for spreads/totals
        # EnsembleModelAgent only carries team-side probs (true_prob_a/b),
        # not over/under probs, so totals always use sharp directly.
        # ------------------------------------------------------------------
        blend = blended_preds.get(sharp.event_id)
        if blend is not None and not skip_blend:
            if is_draw:
                blended_prob = blend.true_prob_draw if blend.true_prob_draw is not None else sharp_true_prob
            elif yes_is_outcome_b:
                blended_prob = blend.true_prob_b
            else:
                blended_prob = blend.true_prob_a
            src = model_sources.get(sharp.event_id, blend.model_sources)
        else:
            blended_prob = sharp_true_prob
            if used_spread_ladder:
                # Priced off the book's own alt-spread rung for this exact line —
                # no CDF. The token lets `cleanup shadow clv --sources-token
                # sharp_ladder` isolate ladder-priced rows from extrapolated ones.
                src = "sharp+sharp_ladder"
            elif used_spread_model:
                sim = self._sim_for_sector(sector) if spread_sim_weight(sector) > 0 else None
                has_sim = sim is not None and sharp.event_id in getattr(sim, "_margin_cache", {})
                src = (
                    f"sharp+{spread_method}+possession_sim" if has_sim
                    else f"sharp+{spread_method}"
                )
            elif used_total_model:
                src = f"sharp+{total_method}"
            elif used_advance_model and advance_model_prob is not None:
                # Model advance prob derived from the base 3-way blend, with
                # the same sanity cap step 3b applies to direct blends.
                base_key = sharp.event_id[: -len(ADVANCE_SUFFIX)]
                base_src = (model_sources or {}).get(
                    base_key, getattr(advance_base_blend, "model_sources", "sharp"),
                )
                if sharp_true_prob > 0 and not (
                    0.5 < advance_model_prob / sharp_true_prob < 2.0
                ):
                    self.log.debug(
                        "advance_model_drift_capped",
                        event_id=sharp.event_id,
                        sharp=round(sharp_true_prob, 3),
                        derived=round(advance_model_prob, 3),
                    )
                    src = "sharp(capped)"
                else:
                    blended_prob = advance_model_prob
                    src = f"{base_src}+advance_derived"
            else:
                src = model_sources.get(sharp.event_id, "sharp")

        # ------------------------------------------------------------------
        # Step 3b: Sanity-cap model drift vs sharp
        # ------------------------------------------------------------------
        if blend is not None and not skip_blend and sharp_true_prob > 0:
            ratio = blended_prob / sharp_true_prob
            if ratio >= 2.0 or ratio <= 0.5:
                self.log.debug(
                    "model_drift_capped",
                    event_id=sharp.event_id,
                    sharp=round(sharp_true_prob, 3),
                    blended=round(blended_prob, 3),
                    ratio=round(ratio, 2),
                )
                blended_prob = sharp_true_prob
                src = "sharp(capped)"

        # ------------------------------------------------------------------
        # Step 3c: Baseball moneyline requires the pitcher model.
        # ------------------------------------------------------------------
        # When ESPN hasn't posted the probable starter (night-before / early
        # scans) or a name-match miss drops it, the pitcher agent returns None
        # and the baseball ML blend degrades to a generic elo+form devig with
        # no independent edge. Those pitcher-less bets went -23% flat ROI live
        # (n=13, Apr-Jun 2026) vs +18% when the pitcher contributed. Skip the
        # bet rather than fire blind. Scoped to moneyline: spread uses the
        # cover-prob model and total is pure sharp devig — neither consumes the
        # pitcher agent, so requiring it there would wrongly zero them out.
        # The substring check deliberately matches both "pitcher" (v1 rows)
        # and "pitcher_v2" (the 2026-07-19 rework) — the guard's job is
        # "some pitcher model contributed", not a version pin.
        if (
            (market.sector or "").lower() == "baseball"
            and market.market_type == MarketType.moneyline
            and "pitcher" not in src
        ):
            self._no_pitcher_skips += 1
            return _ret(None, None)

        # ------------------------------------------------------------------
        # Adjustment-layer scaling — the injury/rest/playoff layers below
        # correct the blend for news the MODELS have not absorbed. Sharp (the
        # dominant blend weight) has already priced known injuries/rest/playoff,
        # so applying the FULL adjustment to the whole (mostly-sharp) blend
        # re-counts what sharp knows and over-corrects by
        # effective_sharp_weight * impact. Scale each layer to the model's share
        # of the blend, (1 - effective_sharp_weight). A sharp-only or
        # drift-capped blend has no model share, so the adjustment is fully
        # suppressed. Backtest (n=353 injury ML): the Pinnacle close realizes
        # only ~9% of the full shove; full impact is 6-10x too large
        # (scripts/backtest_adjustment_scaling.py).
        if blend is not None and not skip_blend and src not in ("sharp", "sharp(capped)"):
            adj_model_weight = max(
                0.0, 1.0 - getattr(blend, "effective_sharp_weight", 1.0)
            )
        else:
            adj_model_weight = 0.0

        # ------------------------------------------------------------------
        # Step 4: Injury adjustment.
        # Skipped for:
        #   - totals: injury impact on team scoring is symmetric in O/U math
        #   - spreads: Pinnacle's spread line already prices in known injuries
        #     (sharp book, fast reaction, insider networks). Adding ESPN-derived
        #     adjustments on top double-counts the signal AND uses moneyline-
        #     shaped impact (zero-sum, cap ±10pp) on a tail probability where
        #     the relationship is non-linear. See commit `__PATH_B__` for the
        #     Cavaliers +9.5 case study where this layer drove EV from +1.3%
        #     (real model edge) to phantom +12.9%.
        # The impact that survives is additionally scaled to adj_model_weight
        # (see scale_adjustment_to_model_share) so sharp's already-priced share
        # is not double-counted.
        # ------------------------------------------------------------------
        if injuries and not is_total and not used_spread_model:
            from evmax.agents.intelligence.injury_agent import InjuryReportAgent
            team_a = (sharp.outcome_a_label or "").lower()
            team_b = (sharp.outcome_b_label or "").lower()
            new_a, new_b, inj_notes = InjuryReportAgent.apply_adjustments(
                reports=injuries,
                true_prob_a=blended_prob if not yes_is_outcome_b else 1.0 - blended_prob,
                true_prob_b=blended_prob if yes_is_outcome_b else 1.0 - blended_prob,
                team_a=team_a,
                team_b=team_b,
                # spread_multiplier=2.0 was redundant under the old guard
                # (the line was always reached with used_spread_model True).
                # With Path B it can never fire, so default 1.0 is fine.
            )
            # Only tag/apply when there is a model share to correct — a
            # sharp-only or drift-capped blend (adj_model_weight == 0) leaves
            # blended_prob untouched, so it must not carry a "+injury" tag the
            # injury-CLV analysis would key off.
            if inj_notes and adj_model_weight > 0:
                adjusted = new_b if yes_is_outcome_b else new_a
                blended_prob = scale_adjustment_to_model_share(
                    blended_prob, adjusted, adj_model_weight
                )
                src = f"{src}+injury"

            # Late-news edge detector. Pinnacle's algorithm typically adjusts
            # on injury news within minutes, but Kalshi's retail-driven market
            # can lag by hours. If a starter/star on either team had a status
            # change reported in the last 6 hours AND the change is OUT or
            # DOUBTFUL (the moves that actually shift lines), tag the gap so
            # post-hoc CLV analysis can isolate whether we're capturing the
            # edge there. Threshold from Pikkit/Unabated guidance: 6 hours
            # is the window where soft books historically haven't caught up.
            from datetime import datetime, timezone, timedelta
            cutoff = (datetime.now(timezone.utc) - timedelta(hours=6)).isoformat()
            late_news = False
            for tname in (team_a, team_b):
                report = injuries.get(tname)
                if not report or not report.has_significant_out:
                    continue
                stamp = report.latest_report_at
                if stamp and stamp >= cutoff:
                    late_news = True
                    break
            if late_news:
                src = f"{src}+late_news"

        # ------------------------------------------------------------------
        # Step 4b: Standings / rest-risk adjustment. Skipped for totals and
        # spreads (Pinnacle's line prices rest/standings already).
        # ------------------------------------------------------------------
        if standings and not is_total and not used_spread_model:
            from evmax.agents.intelligence.standings_agent import StandingsAgent
            team_a = (sharp.outcome_a_label or "").lower()
            team_b = (sharp.outcome_b_label or "").lower()
            new_a, new_b, rest_notes = StandingsAgent.apply_adjustments(
                standings=standings,
                true_prob_a=blended_prob if not yes_is_outcome_b else 1.0 - blended_prob,
                true_prob_b=blended_prob if yes_is_outcome_b else 1.0 - blended_prob,
                team_a=team_a,
                team_b=team_b,
            )
            if rest_notes and adj_model_weight > 0:
                adjusted = new_b if yes_is_outcome_b else new_a
                blended_prob = scale_adjustment_to_model_share(
                    blended_prob, adjusted, adj_model_weight
                )
                src = f"{src}+rest"

        # ------------------------------------------------------------------
        # Step 4c: Playoff adjustment — series score, elimination, home court.
        # Skipped for spreads (Pinnacle's spread line already prices in
        # playoff context — series-trailing teams' urgency, home court, etc.).
        # Still applies to totals (different shape — affects pace/scoring,
        # not relative team strength).
        # ------------------------------------------------------------------
        if playoff_data and not used_spread_model:
            from evmax.agents.intelligence.playoff_agent import PlayoffAgent
            team_a = (sharp.outcome_a_label or "").lower()
            team_b = (sharp.outcome_b_label or "").lower()
            new_a, new_b, playoff_notes, is_playoff = PlayoffAgent.apply_adjustments(
                playoff_data=playoff_data,
                true_prob_a=blended_prob if not yes_is_outcome_b else 1.0 - blended_prob,
                true_prob_b=blended_prob if yes_is_outcome_b else 1.0 - blended_prob,
                team_a=team_a,
                team_b=team_b,
                is_total=is_total,
            )
            if playoff_notes and adj_model_weight > 0:
                adjusted = new_b if yes_is_outcome_b else new_a
                blended_prob = scale_adjustment_to_model_share(
                    blended_prob, adjusted, adj_model_weight
                )
                src = f"{src}+playoff"

        # ------------------------------------------------------------------
        # Blend pipeline complete — capture the payload that the NO-side
        # spread derivation needs. From this point on, blend_payload is
        # available even if the YES side fails the dead-book or ev_floor
        # filters below.
        # ------------------------------------------------------------------
        blend_payload = {
            "blended_prob_yes": blended_prob,
            "sharp_true_prob_yes": sharp_true_prob,
            "src": src,
            "yes_is_outcome_b": yes_is_outcome_b,
            "used_spread_model": used_spread_model,
        }

        # ------------------------------------------------------------------
        # Step 5: EV and Kelly sizing
        # ------------------------------------------------------------------
        # Filter out dead orderbooks: 99¢ asks are Kalshi's default when all
        # orders have been pulled (common for live/in-game markets). The 1¢
        # floor is the symmetric case — when all YES bids are pulled, ask
        # collapses to the minimum tick. We saw this on 3 settled tennis
        # markets where blended prob (~0.6-0.8) vs 1¢ price produced bogus
        # 5000-7000% EVs (commit 3de2c26 diagnostic).
        if market.yes_price >= 0.99 or market.yes_price <= 0.01:
            return _ret(None, blend_payload)

        # Heavy-chalk guard: skip $22-to-win-$2 bets even when +EV. blend_payload
        # is preserved so the NO side (which would NOT be chalk in this case)
        # can still derive normally.
        if market.yes_price > self._settings.chalk_price_ceiling:
            return _ret(None, blend_payload)

        # Filter out empty/stale orderbooks. spread_pct = |yes_ask - (1 -
        # no_ask)| / mid. A real two-sided book always sums to >1.0 due to
        # vig, so spread_pct < 0.5% means we're seeing a one-sided ladder,
        # last-trade fallback, or computed complement — not fillable
        # liquidity. volume_usd is CUMULATIVE LIFETIME (not current depth)
        # and can show $thousands on a market with no live quotes, which
        # is why we use spread_pct, not volume, as the floor.
        if market.spread_pct < 0.005:
            return _ret(None, blend_payload)


        # Phantom-EV guard for esports: opaque Kalshi ticker codes ("th",
        # "dcg", "shg") can defeat the YES-alignment resolver and historically
        # assigned the opposite team's devigged prob to the YES side — the
        # 442%/107%/53% LoL bugs on 2026-04-12. Signature: sharp-only blend
        # where blended_prob mirrors (1 − market.yes_price) with a large face
        # edge. Scoped to esports because team-sport markets have reliable
        # name matching and symmetric mispricings there are real edges.
        is_sharp_only = src in ("sharp", "sharp(capped)") or src.startswith("sharp+")
        if is_sharp_only and (market.sector or "").lower() in ("lol", "cs2", "valorant"):
            mirror_distance = abs(blended_prob - (1.0 - market.yes_price))
            face_edge = abs(blended_prob - market.yes_price)
            if mirror_distance < 0.05 and face_edge > 0.15:
                # Alignment is suspect — skip both YES and NO.
                return _ret(None, None)

        # Price the contract net of the venue's trading fee, under BOTH taker
        # (cross the spread) and maker (rest a limit order) execution — see
        # evmax.ev.calculator.dual_ev. The gate passes if EITHER mode clears the
        # floor; a gap that clears only as a maker is fill-contingent (see
        # EVGap.maker_only) — surfaced with its maker EV, but sized at zero live
        # stake and demoted to shadow. The raw ask is still what we display /
        # store in kalshi_yes_price below.
        fee_venue = market.source.value if self._settings.fees_in_pricing else None

        # Sharp-only signals need a higher EV bar — vig removal alone can
        # produce phantom 2-3% edges that don't hold empirically.
        ev_floor = self._settings.ev_threshold
        sector_lower = (market.sector or "").lower()
        if sector_lower == "tennis" and src == "sharp":
            ev_floor = 0.05  # Tennis sharp-only needs bigger edge
        elif sector_lower == "baseball" and src == "sharp":
            ev_floor = 0.05  # Baseball sharp-only needs bigger edge (stale model data)

        priced = dual_ev(market.yes_price, blended_prob, fee_venue, ev_floor)
        if not priced.passes:
            return _ret(None, blend_payload)

        ev, edge_pct = priced.taker_ev, priced.taker_edge
        maker_limit = max_maker_limit_price(blended_prob, fee_venue, ev_floor)
        # Actionable maker rest price: buying YES rests at the best YES bid
        # (raw from Kalshi's book, or the 1 − no-ask complement when the venue
        # exposes no bid ladder, e.g. Polymarket US).
        best_yes_bid = market.yes_bid if market.yes_bid is not None else (1.0 - market.no_price)
        maker_bid, maker_bid_ev, maker_bid_kelly = _maker_bid_plan(
            blended_prob, market.yes_price, best_yes_bid, maker_limit,
            fee_venue, market.spread_pct, kelly_base, self._settings.max_kelly_fraction,
        )
        # Pre-persist quarantine (Phase 2 safety gate): a blended prob that
        # grossly disagrees with BOTH the sharp anchor and the price is a
        # wrong-probability row, not an edge. Zero its stake; the logger demotes
        # it to shadow. Off unless sizing_quarantine_pp > 0.
        quarantined = edge_is_quarantined(
            blended_prob, sharp_true_prob, market.yes_price,
            self._settings.sizing_quarantine_pp,
        )
        if priced.maker_only or quarantined:
            # maker_only: not crossable at the current ask — no live taker stake;
            # the maker EV is the signal, the position becomes real only if the
            # resting limit order fills (`evmax agents fill`).
            # quarantined: demoted to shadow, never bankroll-sized.
            kelly = KellyResult(0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            kelly = size_position(
                true_prob=blended_prob,
                payout_decimal=priced.taker_payout,
                edge_pct=edge_pct,
                sector=market.sector,
                price=market.yes_price,
                spread_pct=market.spread_pct,
                base_fraction=kelly_base,
                max_kelly=self._settings.max_kelly_fraction,
                config=self._sizing_cfg,
            )

        is_steam = bool(steam_events and sharp.event_id in steam_events)

        # Line velocity from archived sharp odds history
        velocity, vel_flag = self._compute_velocity(sharp.event_id)
        # Legacy steam detection also sets steam flag
        if vel_flag == "STEAM":
            is_steam = True

        gap = EVGap(
            market_id=market.id,
            event_id=sharp.event_id,
            sector=sector,
            yes_team=market.yes_team or market.team_home or "?",
            market_type=market.market_type.value if market.market_type else "moneyline",
            kalshi_yes_price=market.yes_price,
            sharp_true_prob=sharp_true_prob,
            blended_true_prob=blended_prob,
            ev_pct=ev,
            maker_ev_pct=priced.maker_ev,
            maker_only=priced.maker_only,
            maker_limit_price=maker_limit,
            maker_bid_price=maker_bid,
            maker_bid_ev_pct=maker_bid_ev,
            maker_bid_kelly_fraction=maker_bid_kelly,
            kelly_full=kelly.kelly_full,
            kelly_fraction=kelly.kelly_fraction,
            quarantined=quarantined,
            yes_ask_depth_usd=market.yes_ask_depth_usd,
            match_confidence=confidence,
            volume_usd=market.volume_usd,
            spread_pct=market.spread_pct,
            event_date=sharp.event_date or market.event_date,\
            minutes_to_tipoff=_minutes_to_tipoff(sharp.event_date or market.event_date),
            line=market.line,
            model_sources=src,
            event_title=(
                _total_event_title(sharp) if is_total
                else f"{sharp.outcome_a_label or '?'} vs {sharp.outcome_b_label or '?'}"
            ),
            steam_move=is_steam,
            line_velocity=velocity,
            velocity_flag=vel_flag,
            book_count=getattr(sharp, "book_count", 1),
            full_blend=has_full_blend(
                sector, src,
                market.market_type.value if market.market_type else "moneyline",
            ),
            venue=market.source.value,
            league=getattr(market, "league", None),
            model_diagnostics=(
                json.dumps(getattr(blend, "diagnostics", None))
                if blend is not None and not skip_blend
                and getattr(blend, "diagnostics", None)
                else None
            ),
        )
        # Shallow model-priced NFL underdog rungs become ¼-Kelly maker-only
        # plays (no-op for every other gap). See evmax/ev/maker_pilot.py.
        # outcome_b is Pinnacle's underdog — the same flag the PMF receives.
        gap = apply_maker_pilot(gap, yes_is_underdog=yes_is_outcome_b)
        return _ret(gap, blend_payload)

    # ------------------------------------------------------------------
    # NO-side spread derivation
    # ------------------------------------------------------------------

    def _build_no_side_spread_gap(
        self,
        market: PredictionMarket,
        sharp: SharpOdds,
        blend_payload: dict,
        confidence: float,
        sector: str,
        kelly_base: float = 0.25,
        steam_events: Optional[set] = None,
    ) -> Optional[EVGap]:
        """Build the NO-side EVGap for a Kalshi spread market.

        Kalshi spread tickers are phrased as "Team X wins by over N.5". The
        NO side of such a ticker is the opposing team's "+spread" cover —
        the only way to get +spread exposure on Kalshi. We synthesize an
        EVGap as if it were a YES bet on the opponent at a positive line:

          - market_id : original_id + ":no"  (avoids UNIQUE collision)
          - yes_team  : opponent label
          - line      : -market.line  (positive value, e.g. +9.5)
          - kalshi_yes_price : market.no_price (actual NO ask, includes vig)
          - true_prob : 1 - blended_yes_prob

        Returns None if NO is below EV threshold or NO orderbook is dead.
        """
        # Determine the actual NO ask. Kalshi reports yes_price + no_price
        # separately (sum > 1 due to vig). market.no_price is set by the
        # Kalshi parser; only fall back if missing.
        no_ask = market.no_price
        if no_ask is None or no_ask <= 0 or no_ask >= 1.0:
            no_ask = 1.0 - market.yes_price
        if no_ask <= 0.01 or no_ask >= 0.99:
            return None  # dead orderbook on the NO side

        # Same empty-book filter as the YES side: spread_pct < 0.5% means
        # the book isn't really two-sided, even if cumulative volume looks
        # healthy. Don't surface a NO bet against a stale ladder.
        if market.spread_pct < 0.005:
            return None

        blended_no = max(0.01, min(0.99, 1.0 - blend_payload["blended_prob_yes"]))
        sharp_no = max(0.01, min(0.99, 1.0 - blend_payload["sharp_true_prob_yes"]))

        fee_venue = market.source.value if self._settings.fees_in_pricing else None
        # NO-side spreads run a 5% EV floor regardless of sector / model source.
        # Normal-CDF cover-prob conversion under-estimates fat tails on alt-line
        # covers, so the scanner's standard 2% threshold mostly surfaces tail
        # mispricing rather than real edge. Backtest 2026-05-07 (sigma=14
        # sharp-only, archive sample, scripts/backtest_no_side_spreads.py):
        # EV>=2% NO-side ROI -11c/$1; EV>=5% cleared breakeven.
        ev_floor = max(self._settings.ev_threshold, 0.05)
        priced = dual_ev(no_ask, blended_no, fee_venue, ev_floor)
        if not priced.passes:
            return None
        ev, edge_pct = priced.taker_ev, priced.taker_edge
        maker_limit = max_maker_limit_price(blended_no, fee_venue, ev_floor)
        # Actionable maker rest price for the NO side: rest at the best NO bid
        # (raw, or the 1 − yes-ask complement when no bid ladder is exposed).
        best_no_bid = market.no_bid if market.no_bid is not None else (1.0 - market.yes_price)
        maker_bid, maker_bid_ev, maker_bid_kelly = _maker_bid_plan(
            blended_no, no_ask, best_no_bid, maker_limit,
            fee_venue, market.spread_pct, kelly_base, self._settings.max_kelly_fraction,
        )
        src_yes = blend_payload["src"]

        # Opponent name = whichever sharp outcome the YES side did NOT cover.
        # Normalize to the canonical short form (e.g. "Cleveland Cavaliers"
        # → "cavaliers") so it matches how YES-side rows store yes_team
        # (parsed from the Kalshi ticker via the same NameNormalizer).
        opp_label = (
            sharp.outcome_a_label if blend_payload["yes_is_outcome_b"]
            else sharp.outcome_b_label
        )
        from evmax.matching.normalizer import NameNormalizer
        opp_team = NameNormalizer(sector).normalize(opp_label or "") or (
            (opp_label or "?").lower().strip() or "?"
        )

        if priced.maker_only:
            kelly = KellyResult(0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            kelly = size_position(
                true_prob=blended_no,
                payout_decimal=priced.taker_payout,
                edge_pct=edge_pct,
                sector=market.sector,
                price=no_ask,
                spread_pct=market.spread_pct,
                base_fraction=kelly_base,
                max_kelly=self._settings.max_kelly_fraction,
                config=self._sizing_cfg,
            )

        is_steam = bool(steam_events and sharp.event_id in steam_events)
        velocity, vel_flag = self._compute_velocity(sharp.event_id)
        if vel_flag == "STEAM":
            is_steam = True

        # Flip sign so the line stored is positive (e.g. -9.5 → +9.5)
        no_line = -market.line if market.line is not None else None

        gap = EVGap(
            market_id=f"{market.id}:no",
            event_id=sharp.event_id,
            sector=sector,
            yes_team=opp_team,
            market_type=MarketType.spread.value,
            kalshi_yes_price=no_ask,
            sharp_true_prob=sharp_no,
            blended_true_prob=blended_no,
            ev_pct=ev,
            maker_ev_pct=priced.maker_ev,
            maker_only=priced.maker_only,
            maker_limit_price=maker_limit,
            maker_bid_price=maker_bid,
            maker_bid_ev_pct=maker_bid_ev,
            maker_bid_kelly_fraction=maker_bid_kelly,
            kelly_full=kelly.kelly_full,
            kelly_fraction=kelly.kelly_fraction,
            match_confidence=confidence,
            volume_usd=market.volume_usd,
            spread_pct=market.spread_pct,
            event_date=sharp.event_date or market.event_date,\
            minutes_to_tipoff=_minutes_to_tipoff(sharp.event_date or market.event_date),
            line=no_line,
            model_sources=f"{src_yes}+no_side",
            event_title=f"{sharp.outcome_a_label or '?'} vs {sharp.outcome_b_label or '?'}",
            steam_move=is_steam,
            line_velocity=velocity,
            velocity_flag=vel_flag,
            book_count=getattr(sharp, "book_count", 1),
            full_blend=has_full_blend(sector, src_yes, MarketType.spread.value),
            venue=market.source.value,
            league=getattr(market, "league", None),
        )
        # Same maker-only pilot as the YES side (evmax/ev/maker_pilot.py). The
        # NO side bets the opponent, so it is the underdog when YES is not.
        yes_b = blend_payload.get("yes_is_outcome_b")
        return apply_maker_pilot(
            gap, yes_is_underdog=None if yes_b is None else not yes_b,
        )

    # ------------------------------------------------------------------
    # NO-side total derivation
    # ------------------------------------------------------------------

    def _build_no_side_total_gap(
        self,
        market: PredictionMarket,
        sharp: SharpOdds,
        blend_payload: dict,
        confidence: float,
        sector: str,
        kelly_base: float = 0.25,
        steam_events: Optional[set] = None,
    ) -> Optional[EVGap]:
        """Build the NO-side EVGap for a Kalshi total market.

        Kalshi totals tickers are framed YES = OVER (``kalshi.py`` sets
        ``yes_team = "over"`` for every total series), so the NO side is the
        UNDER — the only way to get under exposure on Kalshi. We synthesize an
        EVGap as if it were a YES bet on the under at the same line:

          - market_id : original_id + ":no"  (avoids UNIQUE collision)
          - yes_team  : "under"
          - line      : market.line  (totals line is side-agnostic, NOT flipped)
          - kalshi_yes_price : market.no_price (actual UNDER ask, includes vig)
          - true_prob : 1 - blended_over_prob

        Returns None if UNDER is below the EV threshold or the NO book is dead.
        Mirrors :meth:`_build_no_side_spread_gap`; vig guarantees only one of
        OVER (YES) / UNDER (NO) can be +EV at a given price, so no double-count.
        """
        no_ask = market.no_price
        if no_ask is None or no_ask <= 0 or no_ask >= 1.0:
            no_ask = 1.0 - market.yes_price
        if no_ask <= 0.01 or no_ask >= 0.99:
            return None  # dead orderbook on the UNDER side

        if market.spread_pct < 0.005:
            return None  # one-sided / stale ladder

        blended_under = max(0.01, min(0.99, 1.0 - blend_payload["blended_prob_yes"]))
        sharp_under = max(0.01, min(0.99, 1.0 - blend_payload["sharp_true_prob_yes"]))

        fee_venue = market.source.value if self._settings.fees_in_pricing else None
        priced = dual_ev(no_ask, blended_under, fee_venue, self._settings.ev_threshold)
        if not priced.passes:
            return None
        ev, edge_pct = priced.taker_ev, priced.taker_edge
        maker_limit = max_maker_limit_price(blended_under, fee_venue, self._settings.ev_threshold)
        # Actionable maker rest price for the UNDER (NO) side.
        best_no_bid = market.no_bid if market.no_bid is not None else (1.0 - market.yes_price)
        maker_bid, maker_bid_ev, maker_bid_kelly = _maker_bid_plan(
            blended_under, no_ask, best_no_bid, maker_limit,
            fee_venue, market.spread_pct, kelly_base, self._settings.max_kelly_fraction,
        )
        src_yes = blend_payload["src"]

        if priced.maker_only:
            kelly = KellyResult(0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            kelly = size_position(
                true_prob=blended_under,
                payout_decimal=priced.taker_payout,
                edge_pct=edge_pct,
                sector=market.sector,
                price=no_ask,
                spread_pct=market.spread_pct,
                base_fraction=kelly_base,
                config=self._sizing_cfg,
                max_kelly=self._settings.max_kelly_fraction,
            )

        is_steam = bool(steam_events and sharp.event_id in steam_events)
        velocity, vel_flag = self._compute_velocity(sharp.event_id)
        if vel_flag == "STEAM":
            is_steam = True

        return EVGap(
            market_id=f"{market.id}:no",
            event_id=sharp.event_id,
            sector=sector,
            yes_team="under",
            market_type=MarketType.total.value,
            kalshi_yes_price=no_ask,
            sharp_true_prob=sharp_under,
            blended_true_prob=blended_under,
            ev_pct=ev,
            maker_ev_pct=priced.maker_ev,
            maker_only=priced.maker_only,
            maker_limit_price=maker_limit,
            maker_bid_price=maker_bid,
            maker_bid_ev_pct=maker_bid_ev,
            maker_bid_kelly_fraction=maker_bid_kelly,
            kelly_full=kelly.kelly_full,
            kelly_fraction=kelly.kelly_fraction,
            match_confidence=confidence,
            volume_usd=market.volume_usd,
            spread_pct=market.spread_pct,
            event_date=sharp.event_date or market.event_date,
            minutes_to_tipoff=_minutes_to_tipoff(sharp.event_date or market.event_date),
            line=market.line,
            model_sources=f"{src_yes}+no_side",
            event_title=_total_event_title(sharp),
            steam_move=is_steam,
            line_velocity=velocity,
            velocity_flag=vel_flag,
            book_count=getattr(sharp, "book_count", 1),
            venue=market.source.value,
            league=getattr(market, "league", None),
        )

    def _evaluate_prop_pair(
        self,
        market: PredictionMarket,
        sharp: SharpOdds,
        confidence: float,
        sector: str,
        kelly_base: float = 0.25,
        injuries: dict | None = None,
    ) -> Optional[EVGap]:
        """Evaluate a matched player prop pair for EV.

        YES side on Kalshi = player goes OVER the threshold. The probability
        on ``sharp.true_prob_over`` comes from anchor pricing in
        :mod:`evmax.ev.prop_pricing` — Pinnacle posts a single half-point line
        per (player, stat) and the pricing module fits a Normal (high-mean
        stats) or Negative Binomial (low-mean count stats) to that anchor,
        then reads off P(stat >= K) for the Kalshi threshold ``K``.

        Bankroll safety: production prop categories sit in ``mode='shadow'``
        per ``data/categories.yaml``; shadow rows skip Kelly bankroll
        accounting in the logger. Flipping a prop category from shadow → live
        is the single point where real money becomes at risk.

        Pre-2026-05-10 this returned ``None`` unconditionally — the old L15
        model that fed this evaluator was structurally bad (Brier 0.253 vs
        0.233 baseline). Anchor pricing replaced L15; this evaluator is now
        the standard School-1 (sharp-anchor + devig + threshold compare)
        path, uniform with game-market evaluation.
        """
        sharp_true_prob = sharp.true_prob_over
        if sharp_true_prob is None:
            return None
        src = "pinnacle_anchor"

        # Dead-orderbook guard (same fix as _evaluate_pair / commit 3de2c26):
        # a 1¢ ask is Kalshi's minimum tick once all YES bids are pulled —
        # common for a player-prop stat that's already been decided in-game
        # (e.g. a pitcher pulled after 5 innings with the K count locked in).
        # The pre-game anchor-pricing estimate has no live in-game state, so
        # it keeps projecting the pre-game probability against a price that
        # already reflects the real outcome, producing bogus 5000%+ "edges".
        if market.yes_price >= 0.99 or market.yes_price <= 0.01:
            return None

        # Injury boost: when TEAMMATES are OUT, this player absorbs usage.
        #
        # We look up the player's team directly from the NBA props cache rather
        # than trying to parse a game slug out of the event_id — prop event_ids
        # are `{sector}::{date}::prop::{player}::{stat}::{threshold}` and carry
        # no game slug, so the old `parts[2]` approach always produced "prop"
        # and silently skipped the boost.
        injury_boost = 0.0
        if injuries and market.player_name:
            try:
                from evmax.agents.intelligence.injury_agent import InjuryReportAgent
                from evmax.clients.nba_props_cache import lookup_player_team

                player_name_norm = market.player_name.lower().replace("_", " ")
                team_str = lookup_player_team(market.player_name)

                if team_str:
                    out_players = InjuryReportAgent.get_out_players(injuries, team_str)
                    if out_players:
                        # Don't boost if our prop player is themselves OUT.
                        player_is_out = any(
                            player_name_norm in op["name"].lower()
                            or op["name"].lower() in player_name_norm
                            for op in out_players
                        )
                        if not player_is_out:
                            injury_boost = InjuryReportAgent.compute_prop_injury_boost(
                                injuries, team_str
                            )

                if injury_boost > 0:
                    sharp_true_prob = min(0.95, sharp_true_prob * (1 + injury_boost))
                    src = f"pinnacle_anchor+inj({injury_boost:.0%})"
            except Exception:
                pass

        fee_venue = market.source.value if self._settings.fees_in_pricing else None
        eff_price = effective_price(market.yes_price, fee_venue)
        ev, edge_pct = calculate_ev(eff_price, sharp_true_prob)
        if ev < self._settings.ev_threshold:
            return None

        payout = 1.0 / eff_price
        kelly = size_position(
            true_prob=sharp_true_prob,
            payout_decimal=payout,
            edge_pct=edge_pct,
            sector=sector,
            price=market.yes_price,
            spread_pct=market.spread_pct,
            base_fraction=kelly_base,
            max_kelly=self._settings.max_kelly_fraction,
            config=self._sizing_cfg,
        )

        player_display = (market.player_name or "?").replace("_", " ").title()

        return EVGap(
            market_id=market.id,
            event_id=sharp.event_id,
            sector=sector,
            yes_team=market.player_name or "?",
            market_type=MarketType.player_prop.value,
            kalshi_yes_price=market.yes_price,
            sharp_true_prob=sharp.true_prob_over,  # original sharp prob (pre-boost)
            blended_true_prob=sharp_true_prob,      # after injury boost
            ev_pct=ev,
            kelly_full=kelly.kelly_full,
            kelly_fraction=kelly.kelly_fraction,
            match_confidence=confidence,
            volume_usd=market.volume_usd,
            spread_pct=market.spread_pct,
            event_date=sharp.event_date or market.event_date,\
            minutes_to_tipoff=_minutes_to_tipoff(sharp.event_date or market.event_date),
            line=market.threshold,
            model_sources=src,
            event_title=player_display,
            prop_player_name=market.player_name,
            prop_stat_type=market.stat_type,
            prop_threshold=market.threshold,
            prop_l15_games=sharp.prop_l15_games,
            prop_minutes_volatile=sharp.prop_minutes_volatile,
            prop_minutes_cv=sharp.prop_minutes_cv,
            venue=market.source.value,
            league=getattr(market, "league", None),
        )
