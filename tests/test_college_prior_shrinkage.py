"""Prior-season shrinkage target for the NCAAB / NCAAW efficiency stack.

Shipped 2026-12-08 (docs/college-shrinkage-resweep.md): when the seeded state
carries a prior block (`prior_season == source_season - 1`), each team
shrinks toward its regressed END-OF-PRIOR-SEASON rating instead of the
league average, with per-league constants. Without the block the agents keep
the legacy constants. Covers the core helpers, the agents, the sims and the
seed's `attach_prior`.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import pytest

from evmax.agents.models._college_efficiency import (
    college_season_start_year,
    prior_relative_ratings,
    prior_shrink_target,
    project_matchup,
    shrink_team_stats,
    state_has_prior,
)
from evmax.agents.models import ncaab_efficiency_agent as beff
from evmax.agents.models import ncaab_possession_sim_agent as bsim
from evmax.agents.models import ncaaw_efficiency_agent as weff
from evmax.agents.models import ncaaw_possession_sim_agent as wsim

LEAGUE = {
    "league_avg_ortg": 100.0,
    "league_avg_drtg": 100.0,
    "league_avg_pace": 70.0,
    "league_avg_tov_pct": 0.17,
}

SEASON = str(college_season_start_year(date.today()))
PRIOR = str(int(SEASON) - 1)


def _state(with_prior: bool) -> dict:
    """Two early-season teams; 'elite' was elite last season, 'minnow' was bad.

    The in-season sample (gp=4) understates the gap — exactly the case where
    league-average shrinkage compressed the projection.
    """
    teams = {
        "elite": {"ortg": 110.0, "drtg": 94.0, "pace": 70.0, "gp": 4, "tov_pct": 0.15,
                  "full_name": "elite eagles", "team_id": "1"},
        "minnow": {"ortg": 94.0, "drtg": 106.0, "pace": 68.0, "gp": 4, "tov_pct": 0.20,
                   "full_name": "minnow minnows", "team_id": "2"},
        "newbie": {"ortg": 100.0, "drtg": 100.0, "pace": 70.0, "gp": 4, "tov_pct": 0.17,
                   "full_name": "newbie newts", "team_id": "3"},
    }
    if with_prior:
        teams["elite"]["prior_rel"] = {"ortg": 1.20, "drtg": 0.85, "pace": 1.0}
        teams["minnow"]["prior_rel"] = {"ortg": 0.88, "drtg": 1.10, "pace": 0.97}
        # newbie: new to D1, no prior row
    state = {
        "source_season": SEASON,
        "league_avg_ortg": 100.0,
        "league_avg_drtg": 100.0,
        "league_avg_pace": 70.0,
        "league_avg_tov_pct": 0.17,
        "hca_eff": 4.0,
        "fetched_at": date.today().isoformat(),
        "teams": teams,
    }
    if with_prior:
        state["prior_season"] = PRIOR
    return state


def _pair(sector, home, away):
    from evmax.models.market import MarketSource, MarketType, PredictionMarket
    from evmax.models.odds import SharpBook, SharpOdds

    eid = f"{sector}::2026-12-10::{home}_vs_{away}"
    market = PredictionMarket(
        id="t1", event_id=eid, ticker="TEST", title=f"{home} vs {away}",
        yes_price=0.55, no_price=0.45, sector=sector,
        source=MarketSource.kalshi, market_type=MarketType.moneyline,
        team_home=home, team_away=away, yes_team=home,
    )
    sharp = SharpOdds(
        event_id=eid, book=SharpBook.pinnacle, sector=sector,
        team_a=home, team_b=away, true_prob_a=0.6, true_prob_b=0.4,
        outcome_a_decimal=1.67, outcome_b_decimal=2.50,
        outcome_a_label=home, outcome_b_label=away,
    )
    return market, sharp


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


class TestShrinkTarget:
    def test_no_target_is_unchanged_league_shrinkage(self):
        stats = {"ortg": 110.0, "drtg": 90.0, "pace": 74.0, "gp": 6, "tov_pct": 0.2}
        a = shrink_team_stats(stats, LEAGUE, k=6.0)
        b = shrink_team_stats(stats, LEAGUE, k=6.0, target=None)
        assert a == b
        assert a["ortg"] == pytest.approx(105.0)     # (6·110 + 6·100) / 12

    def test_shrinks_toward_target_not_league(self):
        stats = {"ortg": 110.0, "drtg": 90.0, "pace": 74.0, "gp": 4}
        tgt = {"ortg": 120.0, "drtg": 86.0, "pace": 70.0}
        out = shrink_team_stats(stats, LEAGUE, k=4.0, target=tgt)
        assert out["ortg"] == pytest.approx(115.0)
        assert out["drtg"] == pytest.approx(88.0)
        assert out["pace"] == pytest.approx(72.0)

    def test_tov_pct_still_shrinks_toward_league(self):
        stats = {"ortg": 110.0, "drtg": 90.0, "pace": 74.0, "gp": 4, "tov_pct": 0.21}
        tgt = {"ortg": 120.0, "drtg": 86.0, "pace": 70.0}
        out = shrink_team_stats(stats, LEAGUE, k=4.0, target=tgt)
        assert out["tov_pct"] == pytest.approx(0.19)

    def test_partial_target_falls_back_per_key(self):
        stats = {"ortg": 110.0, "drtg": 90.0, "pace": 74.0, "gp": 4}
        out = shrink_team_stats(stats, LEAGUE, k=4.0, target={"ortg": 120.0})
        assert out["ortg"] == pytest.approx(115.0)
        assert out["drtg"] == pytest.approx(95.0)    # league 100

    def test_zero_gp_passthrough(self):
        stats = {"ortg": 110.0, "drtg": 90.0, "pace": 74.0, "gp": 0}
        assert shrink_team_stats(stats, LEAGUE, k=4.0, target={"ortg": 1.0}) == stats


class TestPriorShrinkTarget:
    def test_rho_one_is_league_times_relative(self):
        t = prior_shrink_target({"prior_rel": {"ortg": 1.2, "drtg": 0.9, "pace": 1.1}},
                                LEAGUE, rho=1.0)
        assert t == pytest.approx({"ortg": 120.0, "drtg": 90.0, "pace": 77.0})

    def test_rho_regresses_toward_league(self):
        t = prior_shrink_target({"prior_rel": {"ortg": 1.2, "drtg": 0.9, "pace": 1.1}},
                                LEAGUE, rho=0.5)
        assert t == pytest.approx({"ortg": 110.0, "drtg": 95.0, "pace": 73.5})
        t0 = prior_shrink_target({"prior_rel": {"ortg": 1.2, "drtg": 0.9, "pace": 1.1}},
                                 LEAGUE, rho=0.0)
        assert t0 == pytest.approx({"ortg": 100.0, "drtg": 100.0, "pace": 70.0})

    def test_missing_or_malformed_prior_is_none(self):
        assert prior_shrink_target({}, LEAGUE, rho=1.0) is None
        assert prior_shrink_target({"prior_rel": None}, LEAGUE, rho=1.0) is None
        assert prior_shrink_target({"prior_rel": {"ortg": 1.1}}, LEAGUE, rho=1.0) is None
        assert prior_shrink_target({"prior_rel": {"ortg": "x", "drtg": 1, "pace": 1}},
                                   LEAGUE, rho=1.0) is None


class TestStateHasPrior:
    def test_prior_from_previous_season(self):
        assert state_has_prior({"source_season": "2026", "prior_season": "2025"})

    @pytest.mark.parametrize("state", [
        {"source_season": "2026"},
        {"source_season": "2026", "prior_season": "2026"},
        {"source_season": "2026", "prior_season": "2024"},
        {"source_season": "2026", "prior_season": "junk"},
        {"prior_season": "2025"},
        {},
    ])
    def test_anything_else_is_no_prior(self, state):
        assert not state_has_prior(state)


class TestPriorRelativeRatings:
    def test_relative_to_league_keyed_by_team_id(self):
        st = {
            "league_avg_ortg": 100.0, "league_avg_drtg": 100.0, "league_avg_pace": 70.0,
            "teams": {
                "a": {"ortg": 120.0, "drtg": 90.0, "pace": 77.0, "team_id": "11"},
                "b": {"ortg": 95.0, "drtg": 105.0, "pace": 63.0, "team_id": 12},
                "c": {"ortg": 95.0, "drtg": 105.0, "pace": 63.0},          # no id
            },
        }
        rel = prior_relative_ratings(st)
        assert set(rel) == {"11", "12"}
        assert rel["11"] == pytest.approx({"ortg": 1.2, "drtg": 0.9, "pace": 1.1})


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

AGENTS = [
    ("ncaab", beff, "NcaabEfficiencyModelAgent"),
    ("ncaaw", weff, "NcaawEfficiencyModelAgent"),
]


class TestShrinkageConfig:
    @pytest.mark.parametrize("sector,mod,_", AGENTS)
    def test_legacy_without_prior_block(self, sector, mod, _):
        assert mod.shrinkage_config(_state(False)) == (mod.SHRINK_K, mod.SCORE_STDEV, None)

    @pytest.mark.parametrize("sector,mod,_", AGENTS)
    def test_prior_constants_with_prior_block(self, sector, mod, _):
        assert mod.shrinkage_config(_state(True)) == (
            mod.SHRINK_K_PRIOR, mod.SCORE_STDEV_PRIOR, mod.PRIOR_RHO)

    def test_validated_constants(self):
        """Pin the re-sweep's frozen choices (scripts/backtest_college_shrinkage.py)."""
        assert (beff.SHRINK_K_PRIOR, beff.SCORE_STDEV_PRIOR, beff.PRIOR_RHO) == (4.0, 12.5, 0.85)
        assert (weff.SHRINK_K_PRIOR, weff.SCORE_STDEV_PRIOR, weff.PRIOR_RHO) == (2.0, 13.5, 1.0)
        # Legacy constants unchanged for states without a prior block.
        assert (beff.SHRINK_K, beff.SCORE_STDEV) == (6.0, 10.5)
        assert (weff.SHRINK_K, weff.SCORE_STDEV) == (6.0, 10.5)

    def test_sims_share_the_efficiency_config(self):
        assert bsim.shrinkage_config is beff.shrinkage_config
        assert wsim.shrinkage_config is weff.shrinkage_config
        assert bsim.shrinkage_targets is beff.shrinkage_targets
        assert wsim.shrinkage_targets is weff.shrinkage_targets


class TestEfficiencyAgentWithPrior:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("sector,mod,cls", AGENTS)
    async def test_prior_state_prices_with_prior_targets(self, sector, mod, cls):
        agent = getattr(mod, cls)()
        agent._state = _state(True)
        market, sharp = _pair(sector, "elite", "minnow")
        pred = await agent.predict_pair(market, sharp)
        assert pred is not None

        st = agent._state
        league = {k: st[k] for k in ("league_avg_ortg", "league_avg_drtg", "league_avg_pace")}
        a, b = st["teams"]["elite"], st["teams"]["minnow"]
        expected = project_matchup(
            a, b, league, hca_eff=4.0,
            score_stdev=mod.SCORE_STDEV_PRIOR, shrink_k=mod.SHRINK_K_PRIOR,
            target_home=prior_shrink_target(a, league, mod.PRIOR_RHO),
            target_away=prior_shrink_target(b, league, mod.PRIOR_RHO),
        )
        assert pred.true_prob_a == pytest.approx(expected["prob_home"])
        assert "shrink=prior" in pred.notes

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sector,mod,cls", AGENTS)
    async def test_prior_widens_early_season_gap(self, sector, mod, cls):
        """The point of the change: a strong prior keeps the favorite a favorite."""
        legacy = getattr(mod, cls)()
        legacy._state = _state(False)
        new = getattr(mod, cls)()
        new._state = _state(True)
        market, sharp = _pair(sector, "elite", "minnow")
        p_legacy = (await legacy.predict_pair(market, sharp)).true_prob_a
        p_new = (await new.predict_pair(market, sharp)).true_prob_a
        assert p_new > p_legacy
        assert "shrink=league" in (await legacy.predict_pair(market, sharp)).notes

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sector,mod,cls", AGENTS)
    async def test_team_without_prior_shrinks_to_league_with_new_k(self, sector, mod, cls):
        agent = getattr(mod, cls)()
        agent._state = _state(True)
        market, sharp = _pair(sector, "elite", "newbie")
        pred = await agent.predict_pair(market, sharp)
        st = agent._state
        league = {k: st[k] for k in ("league_avg_ortg", "league_avg_drtg", "league_avg_pace")}
        a, b = st["teams"]["elite"], st["teams"]["newbie"]
        expected = project_matchup(
            a, b, league, hca_eff=4.0,
            score_stdev=mod.SCORE_STDEV_PRIOR, shrink_k=mod.SHRINK_K_PRIOR,
            target_home=prior_shrink_target(a, league, mod.PRIOR_RHO), target_away=None,
        )
        assert pred.true_prob_a == pytest.approx(expected["prob_home"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sector,mod,cls", AGENTS)
    async def test_prior_block_from_wrong_season_is_ignored(self, sector, mod, cls):
        stale = _state(True)
        stale["prior_season"] = str(int(SEASON) - 2)
        a1 = getattr(mod, cls)()
        a1._state = stale
        a2 = getattr(mod, cls)()
        a2._state = _state(False)
        market, sharp = _pair(sector, "elite", "minnow")
        p1 = (await a1.predict_pair(market, sharp)).true_prob_a
        p2 = (await a2.predict_pair(market, sharp)).true_prob_a
        assert p1 == pytest.approx(p2)


class TestSimWithPrior:
    @pytest.mark.parametrize("sim_cls,sector,eff_mod", [
        (bsim.NcaabPossessionSimAgent, "ncaab", beff),
        (wsim.NcaawPossessionSimAgent, "ncaaw", weff),
    ])
    def test_sim_uses_the_same_shrunk_inputs(self, sim_cls, sector, eff_mod):
        agent = sim_cls()
        agent._efficiency_data = _state(True)
        sim = agent.simulate_matchup("elite", "minnow")
        assert sim is not None
        st = agent._efficiency_data
        league = {k: st[k] for k in ("league_avg_ortg", "league_avg_drtg", "league_avg_pace")}
        a, b = st["teams"]["elite"], st["teams"]["minnow"]
        proj = project_matchup(
            a, b, league, hca_eff=4.0,
            score_stdev=eff_mod.SCORE_STDEV_PRIOR, shrink_k=eff_mod.SHRINK_K_PRIOR,
            target_home=prior_shrink_target(a, league, eff_mod.PRIOR_RHO),
            target_away=prior_shrink_target(b, league, eff_mod.PRIOR_RHO),
        )
        for key in ("ortg", "drtg", "pace"):
            assert sim["stats_home"][key] == pytest.approx(proj["stats_home"][key])
            assert sim["stats_away"][key] == pytest.approx(proj["stats_away"][key])


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "seed_ncaab_efficiency.py"


def _load_seed():
    spec = importlib.util.spec_from_file_location("seed_ncaab_efficiency_prior", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestAttachPrior:
    def test_attaches_by_team_id_and_marks_season(self):
        seed = _load_seed()
        state = _state(False)
        state["teams"]["minnow"]["prior_rel"] = {"ortg": 9, "drtg": 9, "pace": 9}  # stale
        prior_state = {
            "league_avg_ortg": 100.0, "league_avg_drtg": 100.0, "league_avg_pace": 70.0,
            "teams": {
                # same school under a different key last season: matched by id
                "elite u": {"ortg": 118.0, "drtg": 88.0, "pace": 70.0, "team_id": "1"},
                "gone": {"ortg": 90.0, "drtg": 110.0, "pace": 66.0, "team_id": "99"},
            },
        }
        n = seed.attach_prior(state, prior_state, int(PRIOR))
        assert n == 1
        assert state["prior_season"] == PRIOR
        assert state["prior_teams"] == 1
        assert state["teams"]["elite"]["prior_rel"] == pytest.approx(
            {"ortg": 1.18, "drtg": 0.88, "pace": 1.0})
        assert "prior_rel" not in state["teams"]["minnow"]   # stale value removed
        assert "prior_rel" not in state["teams"]["newbie"]
        assert state_has_prior(state)
