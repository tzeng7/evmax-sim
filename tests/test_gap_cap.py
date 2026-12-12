"""Oversized-gap cap: a price far below our probability is demoted, never staked.

Evidence and rule: evmax/ev/gap_cap.py (2026-12-12; > 6pp gaps won 30-50pp
less often than our probability said, in both the fit and the holdout period).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from evmax.agents.base import AgentRequest
from evmax.agents.cleanup import contamination, improve_triggers, integrity
from evmax.agents.cleanup.reprice import recompute_at_price
from evmax.agents.cleanup.stale_positions import decide_actions
from evmax.agents.odds.ev_gap_agent import (
    _NON_MODEL_TOKENS,
    EVGap,
    EVGapAgent,
    has_full_blend,
)
from evmax.ev.calculator import effective_price
from evmax.ev.gap_cap import (
    GAP_CAP_PP,
    GAP_CAP_TOKEN,
    apply_gap_cap,
    exceeds_gap_cap,
    gap_pp,
)
from evmax.models.market import MarketSource, MarketType, PredictionMarket
from evmax.models.odds import SharpBook, SharpOdds


def _gap(**kw) -> EVGap:
    base = dict(
        market_id="kalshi:KXNBAGAME-T-LAL", event_id="nba::2026-12-12::lakers_vs_celtics",
        sector="nba", yes_team="lakers", market_type="moneyline", kalshi_yes_price=0.40,
        sharp_true_prob=0.50, blended_true_prob=0.50, ev_pct=0.20, kelly_full=0.10,
        kelly_fraction=0.03, match_confidence=95.0, volume_usd=1000.0, spread_pct=0.02,
        model_sources="elo+sharp", venue="kalshi", maker_bid_kelly_fraction=0.02,
    )
    base.update(kw)
    return EVGap(**base)


# --- the gap measure --------------------------------------------------------

def test_gap_is_probability_minus_fee_inclusive_price():
    g = gap_pp(0.50, 0.40, "kalshi")
    assert g == pytest.approx(100 * (0.50 - effective_price(0.40, "kalshi")))
    assert g < 10.0  # the fee shrinks the raw 10pp gap


def test_gap_without_fee_accounting_uses_the_raw_price():
    assert gap_pp(0.50, 0.40, None) == pytest.approx(10.0)


@pytest.mark.parametrize("price", [None, 0.0, 1.0, 1.2])
def test_degenerate_price_is_never_capped(price):
    assert gap_pp(0.5, price, "kalshi") is None
    assert not exceeds_gap_cap(0.5, price, "kalshi")


def test_cap_is_strictly_above_the_threshold():
    assert not exceeds_gap_cap(0.56, 0.50, None)          # exactly 6pp
    assert exceeds_gap_cap(0.5601, 0.50, None)
    assert GAP_CAP_PP == 6.0


# --- demotion ---------------------------------------------------------------

def test_oversized_gap_is_tagged_demoted_and_keeps_its_would_be_stake():
    g = _gap(kalshi_yes_price=0.40, blended_true_prob=0.50)  # ~8.4pp net
    assert apply_gap_cap([g], fees_in_pricing=True) == 1
    assert g.model_sources == "elo+sharp+gap_cap"
    assert g.full_blend is False
    assert g.kelly_fraction == 0.0 and g.kelly_full == 0.0
    assert g.maker_bid_kelly_fraction == 0.0
    assert g.shadow_kelly_fraction == pytest.approx(0.03)


def test_gap_within_the_cap_is_untouched():
    g = _gap(kalshi_yes_price=0.46, blended_true_prob=0.50)
    assert apply_gap_cap([g], fees_in_pricing=True) == 0
    assert g.model_sources == "elo+sharp" and g.full_blend and g.kelly_fraction == 0.03


def test_fee_decides_a_borderline_gap():
    # 6.5pp raw; the Kalshi taker fee at 0.435 is ~1.7pp, so net it is under 6.
    g = _gap(kalshi_yes_price=0.435, blended_true_prob=0.50)
    assert apply_gap_cap([g], fees_in_pricing=True) == 0
    assert apply_gap_cap([g], fees_in_pricing=False) == 1


def test_no_side_rows_use_their_own_price_and_probability():
    g = _gap(market_id="kalshi:KXNBASPREAD-T-LAL5:no", market_type="spread",
             kalshi_yes_price=0.30, blended_true_prob=0.45, model_sources="sharp+spread_dist+no_side")
    assert apply_gap_cap([g], fees_in_pricing=True) == 1
    assert g.model_sources.endswith("+gap_cap")


def test_props_are_exempt():
    g = _gap(event_id="nba::2026-12-12::prop::lebron::points", kalshi_yes_price=0.20,
             blended_true_prob=0.50)
    assert apply_gap_cap([g], fees_in_pricing=True) == 0
    assert g.kelly_fraction == 0.03


def test_tag_is_added_once():
    g = _gap(model_sources="elo+sharp+gap_cap")
    apply_gap_cap([g], fees_in_pricing=True)
    assert g.model_sources.count("gap_cap") == 1


def test_a_zero_kelly_row_keeps_no_shadow_stake():
    g = _gap(kelly_fraction=0.0, shadow_kelly_fraction=None)
    apply_gap_cap([g], fees_in_pricing=True)
    assert g.shadow_kelly_fraction is None


# --- every surface treats the tag as a non-play -----------------------------

def test_tagged_row_is_never_live_eligible():
    assert has_full_blend("nba", "elo+sharp", "moneyline")
    assert not has_full_blend("nba", "elo+sharp+gap_cap", "moneyline")


def test_tag_is_not_a_model_in_any_token_list():
    assert GAP_CAP_TOKEN in _NON_MODEL_TOKENS
    assert GAP_CAP_TOKEN in contamination._NON_MODEL_TOKENS
    assert GAP_CAP_TOKEN in improve_triggers._NON_MODEL_TOKENS
    assert GAP_CAP_TOKEN in integrity._NON_MODEL_SOURCE_TOKENS


# --- pick-time repricing and the stale pruner -------------------------------

def _rc(prob, price):
    return recompute_at_price(blended_prob=prob, price=price, base_kelly=0.5, max_kelly=0.05,
                              bankroll=1000.0, min_ev=0.02, min_prob=0.15, venue="kalshi",
                              sector="nba")


def test_pick_never_stakes_a_live_price_past_the_cap():
    rc = _rc(0.50, 0.40)
    assert rc["gap_capped"] is True
    assert rc["is_live"] is False and rc["stake"] == 0.0
    assert rc["ev"] > 0.02  # the EV is still reported, only not staked


def test_pick_stakes_a_normal_gap():
    rc = _rc(0.50, 0.465)
    assert rc["gap_capped"] is False
    assert rc["is_live"] is True and rc["stake"] > 0


def test_missing_price_reports_not_capped():
    assert _rc(0.50, None)["gap_capped"] is False


_NOW = datetime(2026, 12, 12, 18, 0, tzinfo=timezone.utc)


def _bet(**kw):
    base = dict(market_id="kalshi:m", event_title="A vs B", sector="nba", yes_team="A",
                market_type="moneyline", line=None, venue="kalshi", scan_ask=0.45,
                live_ask=0.40, ev_pct=0.08, blended_true_prob=0.50, pin_is_live=True,
                price_is_live=True, live_ev_real=0.20, is_live=False, gap_capped=True,
                event_start=_NOW + timedelta(hours=2), voided=0, void_reason=None)
    base.update(kw)
    return base


def _act(bet):
    return decide_actions([bet], min_ev=0.02, min_prob=0.15, hysteresis=0.01,
                          now=_NOW, lookahead_hours=12)[0]["action"]


def test_pruner_never_voids_a_capped_row_as_reverted():
    assert _act(_bet()) == "skip_gap_cap"


def test_pruner_still_voids_a_genuinely_reverted_row():
    assert _act(_bet(gap_capped=False, live_ev_real=0.005)) == "void"


def test_pruner_still_skips_started_games_first():
    assert _act(_bet(event_start=_NOW - timedelta(minutes=5))) == "skip_inplay"


# --- end to end through the scanner -----------------------------------------

def _market(ask: float) -> PredictionMarket:
    return PredictionMarket(
        id="kalshi:lakers_vs_celtics", source=MarketSource.kalshi, sector="nba",
        market_type=MarketType.moneyline, title="lakers vs celtics",
        ticker="KXNBAGAME-TEST-LAKERS", yes_price=ask, no_price=1.02 - ask,
        volume_usd=10_000.0, open_interest_usd=5_000.0, team_home="lakers",
        team_away="celtics", yes_team="lakers",
        event_date=datetime.now(timezone.utc) + timedelta(days=1),
    )


def _sharp(p: float) -> SharpOdds:
    return SharpOdds(
        event_id="nba::2026-12-12::lakers_vs_celtics", book=SharpBook.pinnacle, sector="nba",
        outcome_a_label="lakers", outcome_b_label="celtics",
        outcome_a_decimal=1.0 / p, outcome_b_decimal=1.0 / (1 - p),
        true_prob_a=p, true_prob_b=1 - p, margin=0.04,
        event_date=datetime.now(timezone.utc) + timedelta(hours=3),
    )


async def _scan(ask: float, p: float):
    agent = EVGapAgent()
    market, sharp = _market(ask), _sharp(p)
    with patch.object(agent._matching, "match_all", return_value=[(market, sharp, 95.0)]):
        resp = await agent(AgentRequest(sector="nba",
                                        params={"kalshi_markets": [market], "sharp_odds": [sharp]}))
    return [g for g in resp.data if g.market_id == market.id]


@pytest.mark.asyncio
async def test_scanner_logs_but_demotes_an_oversized_gap():
    gaps = await _scan(ask=0.45, p=0.58)
    assert len(gaps) == 1
    g = gaps[0]
    assert GAP_CAP_TOKEN in g.model_sources.split("+")
    assert g.full_blend is False and g.kelly_fraction == 0.0


@pytest.mark.asyncio
async def test_scanner_leaves_a_normal_gap_alone():
    gaps = await _scan(ask=0.53, p=0.58)
    assert len(gaps) == 1
    assert GAP_CAP_TOKEN not in gaps[0].model_sources.split("+")
