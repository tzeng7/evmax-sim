"""Shadow rows show a would-be stake (owner decision 2026-12-08).

A shadow gate (venue firewall / bankroll-venue scope, league shadow, partial
blend, non-sharp anchor) zeroes ``kelly_fraction`` so nothing sizes the row.
The pre-zero value moves to ``shadow_kelly_fraction`` and every display surface
(dashboard play list, Discord feed, CLI table) shows it as the stake.
"""

from __future__ import annotations

from datetime import datetime, timezone

from evmax.agents.models.model_anchor import demote_anchored_gaps
from evmax.agents.odds.ev_gap_agent import EVGap, display_kelly_fraction, zero_live_kelly
from evmax.discord_bot.embeds import default_fill, recomputed_stake


def _gap(kelly: float = 0.02, **kw) -> EVGap:
    base = dict(
        market_id="kalshi:X", event_id="nba::2026-12-08::a_vs_b", sector="nba",
        yes_team="a", market_type="moneyline", kalshi_yes_price=0.45,
        sharp_true_prob=0.5, blended_true_prob=0.5, ev_pct=0.05,
        kelly_full=0.1, kelly_fraction=kelly, match_confidence=0.95,
        volume_usd=1000.0, spread_pct=0.02, event_title="A vs B",
        event_date=datetime(2026, 12, 8, 23, tzinfo=timezone.utc),
    )
    base.update(kw)
    return EVGap(**base)


class TestZeroLiveKelly:
    def test_moves_live_kelly_to_shadow_field(self):
        g = zero_live_kelly(_gap(kelly=0.03))
        assert g.kelly_fraction == 0.0
        assert g.shadow_kelly_fraction == 0.03

    def test_second_zeroing_keeps_first_value(self):
        # Partial blend then venue firewall: the second gate sees kelly 0 and
        # must not overwrite the recorded would-be Kelly with 0.
        g = zero_live_kelly(zero_live_kelly(_gap(kelly=0.03)))
        assert g.shadow_kelly_fraction == 0.03

    def test_zero_kelly_gap_records_nothing(self):
        g = zero_live_kelly(_gap(kelly=0.0))
        assert g.shadow_kelly_fraction is None


class TestDisplayKellyFraction:
    def test_live_kelly_wins(self):
        assert display_kelly_fraction(_gap(kelly=0.02, shadow_kelly_fraction=0.04)) == 0.02

    def test_falls_back_to_shadow_kelly(self):
        assert display_kelly_fraction(zero_live_kelly(_gap(kelly=0.04))) == 0.04

    def test_reads_play_list_dicts(self):
        assert display_kelly_fraction({"kelly_fraction": 0.0, "shadow_kelly_fraction": 0.01}) == 0.01
        assert display_kelly_fraction({"kelly_fraction": 0.0}) == 0.0


def test_anchor_demotion_keeps_would_be_kelly():
    g = _gap(kelly=0.02, event_id="ncaaw::2026-12-08::a_vs_b")
    n = demote_anchored_gaps([g], {"ncaaw::2026-12-08::a_vs_b": "soft_anchor"})
    assert n == 1
    assert g.kelly_fraction == 0.0 and g.full_blend is False
    assert g.shadow_kelly_fraction == 0.02


class TestDiscordFeedStake:
    def test_shadow_row_shows_would_be_stake(self):
        row = {"kelly_fraction": 0.0, "shadow_kelly_fraction": 0.02, "kalshi_price": 0.45, "mode": "shadow"}
        assert recomputed_stake(row, 500.0, 0.5, 0.5) == 10.0
        assert default_fill(row, 500.0, 0.5, 0.5)[1] == "10.00"

    def test_shadow_stake_still_capped(self):
        row = {"kelly_fraction": 0.0, "shadow_kelly_fraction": 0.09}
        assert recomputed_stake(row, 500.0, 0.5, 0.5) == 25.0
