"""Batch memo of the possession sims (evmax/agents/models/_sim_memo.py).

One run() batch simulates each matchup once, however many rungs it has, and
the predictions and cached distributions equal the unmemoized ones. Everything
runs in one process: the sim seed uses hash(str), which is salted per process.
"""

from __future__ import annotations

import asyncio
import copy
from datetime import date, datetime, timezone

import numpy as np
import pytest

from evmax.agents.base import AgentRequest
from evmax.agents.models._college_efficiency import college_season_start_year
from evmax.agents.models.ncaab_possession_sim_agent import NcaabPossessionSimAgent
from evmax.agents.models.ncaaw_possession_sim_agent import NcaawPossessionSimAgent
from evmax.agents.models.possession_sim_agent import PossessionSimAgent
from evmax.agents.models.wnba_possession_sim_agent import WNBAPossessionSimAgent
from evmax.clients.nba_season import nba_season_label
from evmax.models.market import MarketSource, MarketType, PredictionMarket
from evmax.models.odds import SharpBook, SharpOdds

AGENTS = {
    "nba": PossessionSimAgent,
    "ncaab": NcaabPossessionSimAgent,
    "ncaaw": NcaawPossessionSimAgent,
    "wnba": WNBAPossessionSimAgent,
}
HOME, AWAY, THIN = "team one", "team two", "team thin"
GAME_DAY = datetime.now(timezone.utc)


def _team(ortg, drtg, gp=40):
    return {"ortg": ortg, "drtg": drtg, "pace": 85.0, "tov_pct": 0.15, "gp": gp}


def _state(sector):
    season = {
        "nba": nba_season_label(),
        "wnba": str(date.today().year),
    }.get(sector, str(college_season_start_year(date.today())))
    return {
        "season": season, "source_season": season,
        "fetched_at": date.today().isoformat(),
        "league_avg_ortg": 105.0, "league_avg_drtg": 105.0, "league_avg_pace": 85.0,
        "teams": {HOME: _team(112.0, 100.0), AWAY: _team(103.0, 108.0),
                  THIN: _team(103.0, 108.0, gp=1)},
    }


def _agent(sector):
    agent = AGENTS[sector]()
    agent.state = _state(sector)
    agent._load_efficiency_state = lambda: agent.state
    agent.sim_calls = []
    real = agent.simulate_matchup

    def counted(home, away, **kw):
        agent.sim_calls.append((home, away))
        return real(home, away, **kw)

    agent.simulate_matchup = counted
    return agent


def _pair(sector, rung, home=HOME, away=AWAY, when=GAME_DAY):
    event_id = f"{sector}::{home}_vs_{away}::{when:%Y-%m-%d}::spread::{rung}"
    market = PredictionMarket(
        id=f"m{event_id}", event_id=event_id, ticker="T", title="t",
        yes_price=0.5, no_price=0.5, sector=sector, source=MarketSource.kalshi,
        market_type=MarketType.spread, team_home=home, team_away=away,
        yes_team=home, line=rung, event_date=when,
    )
    sharp = SharpOdds(
        event_id=event_id, book=SharpBook.pinnacle, sector=sector,
        outcome_a_label=home, outcome_b_label=away,
        outcome_a_decimal=1.9, outcome_b_decimal=1.9,
        true_prob_a=0.5, true_prob_b=0.5,
    )
    return {"market": market, "sharp": sharp}


def _request(sector, pairs):
    return AgentRequest(sector=sector, params={"pairs": pairs}, correlation_id="t")


def _run(agent, sector, pairs):
    return asyncio.run(agent.run(_request(sector, pairs))).data


def _direct(agent, pairs):
    """The unmemoized path: predict_pair outside run()."""
    return {
        p["sharp"].event_id: asyncio.run(agent.predict_pair(p["market"], p["sharp"]))
        for p in pairs
    }


def _assert_same(agent, preds, ref_agent, ref_preds):
    assert preds == ref_preds
    for name in ("_margin_cache", "_total_cache"):
        got, want = getattr(agent, name), getattr(ref_agent, name)
        assert set(got) == set(want) == set(preds)
        assert all(np.array_equal(got[k], want[k]) for k in want)


@pytest.fixture(autouse=True)
def _offline_and_in_season(monkeypatch):
    async def fresh(*_a, **_k):
        return True

    monkeypatch.setattr("evmax.agents.models._nba_freshness.state_is_fresh", fresh)


@pytest.mark.parametrize("sector", AGENTS)
class TestBatchSimMemo:
    def test_one_sim_for_all_rungs_with_identical_output(self, sector):
        pairs = [_pair(sector, r) for r in (-7.5, -4.5, -1.5, 2.5)]
        agent, ref = _agent(sector), _agent(sector)
        preds, ref_preds = _run(agent, sector, pairs), _direct(ref, pairs)

        assert len(agent.sim_calls) == 1
        assert len(ref.sim_calls) == 4  # direct calls are not memoized
        assert set(preds) == {p["sharp"].event_id for p in pairs}
        assert all(eid == pred.event_id for eid, pred in preds.items())
        _assert_same(agent, preds, ref, ref_preds)

    def test_reversed_orientation_is_its_own_sim(self, sector):
        pairs = [_pair(sector, -1.5), _pair(sector, -1.5, home=AWAY, away=HOME)]
        agent, ref = _agent(sector), _agent(sector)
        preds, ref_preds = _run(agent, sector, pairs), _direct(ref, pairs)

        assert agent.sim_calls == [(HOME, AWAY), (AWAY, HOME)]
        first, second = (preds[p["sharp"].event_id].true_prob_a for p in pairs)
        assert first > 0.5 > second
        _assert_same(agent, preds, ref, ref_preds)

    def test_state_change_between_runs_is_picked_up(self, sector):
        pairs = [_pair(sector, r) for r in (-4.5, -1.5)]
        agent = _agent(sector)
        before = _run(agent, sector, pairs)
        # Mutated in place: same object id, new ratings.
        agent.state["teams"][HOME], agent.state["teams"][AWAY] = (
            agent.state["teams"][AWAY], agent.state["teams"][HOME],
        )
        ref = _agent(sector)
        ref.state = copy.deepcopy(agent.state)
        after = _run(agent, sector, pairs)

        assert len(agent.sim_calls) == 2
        assert all(after[k].true_prob_a < before[k].true_prob_a for k in before)
        _assert_same(agent, after, ref, _direct(ref, pairs))

    def test_none_result_is_remembered(self, sector):
        agent = _agent(sector)
        pairs = [_pair(sector, r, away=THIN) for r in (-4.5, -1.5)]
        assert _run(agent, sector, pairs) == {}
        assert len(agent.sim_calls) == 1
        assert agent._margin_cache == {} and agent._total_cache == {}

    def test_concurrent_runs_keep_separate_memos(self, sector):
        """The coordinator gathers all sectors through the same agent instance."""
        agent = _agent(sector)
        pairs = [_pair(sector, r) for r in (-4.5, -1.5)]

        async def both():
            return await asyncio.gather(
                agent.run(_request(sector, pairs)), agent.run(_request("soccer", [])),
                agent.run(_request(sector, pairs)),
            )

        first, _, second = asyncio.run(both())
        assert len(agent.sim_calls) == 2
        assert first.data == second.data and len(first.data) == 2


@pytest.mark.parametrize("sector", AGENTS)
def test_different_game_date(sector):
    """NBA checks the state's season against the game date, so the date is part
    of its key. The other sims never read the date: one sim serves both games."""
    other = GAME_DAY.replace(year=GAME_DAY.year - 3, day=1)
    pairs = [_pair(sector, -1.5), _pair(sector, -1.5, when=other)]
    agent, ref = _agent(sector), _agent(sector)
    preds = _run(agent, sector, pairs)
    ref_preds = {k: v for k, v in _direct(ref, pairs).items() if v is not None}

    assert len(agent.sim_calls) == (2 if sector == "nba" else 1)
    assert len(preds) == (1 if sector == "nba" else 2)
    _assert_same(agent, preds, ref, ref_preds)


def test_nba_freshness_is_still_checked_per_pair(monkeypatch):
    checks = []

    async def fresh_once(*_a, **_k):
        checks.append(1)
        return len(checks) == 1

    monkeypatch.setattr("evmax.agents.models._nba_freshness.state_is_fresh", fresh_once)
    pairs = [_pair("nba", r) for r in (-4.5, -1.5)]
    preds = _run(_agent("nba"), "nba", pairs)
    assert len(checks) == 2
    assert set(preds) == {pairs[0]["sharp"].event_id}
