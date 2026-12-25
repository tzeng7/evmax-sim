"""NovigOddsAgent — Novig prices for a sector, read from the poller's store.

Publishes to topic: "odds.novig.{sector}"

Novig's public book route allows ~2 requests/second, far too slow to fetch a
sector's books inside a scan, so this agent does NO network I/O: it reads the
prices ``evmax cleanup watch-novig`` last wrote (evmax/clients/novig.py
``load_latest``), dropping any older than ``settings.novig_max_age_secs``. With
the poller not running it returns an empty list and the scan is unchanged.
Novig rows sit behind the per-venue shadow firewall (``novig_live``), so they
are logged for measurement and never sized.
"""

from __future__ import annotations

from evmax.agents.base import Agent, AgentRequest, AgentResponse
from evmax.clients.novig import load_latest
from evmax.models.market import PredictionMarket
from evmax.settings import get_settings


class NovigOddsAgent(Agent):
    name = "novig_odds"
    description = (
        "Reads the latest Novig prices captured by watch-novig, publishes to "
        "odds.novig.{sector}."
    )

    async def run(self, request: AgentRequest) -> AgentResponse:
        sector = request.sector
        markets: list[PredictionMarket] = load_latest(
            sector, get_settings().novig_max_age_secs
        )
        self.log.info("novig_loaded", sector=sector, count=len(markets))
        await self.publish(f"odds.novig.{sector}", markets, request.correlation_id)
        return AgentResponse(agent_name=self.name, sector=sector, data=markets)
