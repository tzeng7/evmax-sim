"""Batch-scoped memo for the possession-sim agents (sector-neutral, no constants).

Every spread rung of a game is its own (market, sharp) pair with its own
event_id, but the simulation depends only on the ordered matchup. Within one
``run()`` batch each matchup is simulated once and the result is reused for the
other rungs. The sims seed their RNG from the matchup and the day, so a reused
result equals a recomputed one.

The memo lives in a ContextVar, not on the agent: the coordinator runs all
sectors concurrently through the same agent instances, and each ``run()`` must
see only its own batch. Outside ``run()`` there is no memo, so direct
``predict_pair`` / ``simulate_matchup`` calls always simulate.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Optional

from evmax.agents.base import AgentRequest, AgentResponse

_BATCH_MEMO: ContextVar[Optional[dict[tuple, Optional[dict]]]] = ContextVar(
    "evmax_possession_sim_batch_memo", default=None,
)


class BatchSimMemoMixin:
    """Put before ``ModelAgent`` in the bases of an agent with ``simulate_matchup``."""

    async def run(self, request: AgentRequest) -> AgentResponse:
        token = _BATCH_MEMO.set({})
        try:
            return await super().run(request)
        finally:
            _BATCH_MEMO.reset(token)

    def _simulate_once(
        self, home_team: str, away_team: str, event_id: str, **inputs: Any,
    ) -> Optional[dict]:
        """``simulate_matchup``, at most once per distinct input set in a batch.

        The key keeps the (home, away) order: the sim is not symmetric. A None
        result (no state, too few games) is remembered too.
        """
        memo = _BATCH_MEMO.get()
        if memo is None:
            return self.simulate_matchup(home_team, away_team, event_id=event_id, **inputs)

        key = (home_team, away_team, *sorted(inputs.items()))
        if key not in memo:
            memo[key] = self.simulate_matchup(home_team, away_team, event_id=event_id, **inputs)
            return memo[key]

        sim = memo[key]
        if sim is None:
            return None
        # ev_gap_agent looks the distributions up by each rung's own event_id.
        eid = event_id or sim["event_id"]
        self._margin_cache[eid] = sim["margin"]
        self._total_cache[eid] = sim["total"]
        return {**sim, "event_id": eid}
