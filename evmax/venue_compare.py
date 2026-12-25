"""Cross-venue price comparison against Pinnacle (``evmax venues compare``).

For every contract that Pinnacle prices DIRECTLY (moneylines, and spread/total
rungs at a line Pinnacle posts), list the fee-inclusive cost to buy it on each
venue that quotes it, and which venue is cheapest. Read-only.

A "contract" is one side of one bet: a team's moneyline, a team at a signed
handicap, or Over/Under a total line. Each venue market yields TWO contracts,
its YES side at ``yes_price`` and its NO side at ``no_price`` (the NO of
"Lakers −5.5" is "Celtics +5.5"), so a bet one venue lists as YES and another
as NO still lines up. Two-way markets only: the fair NO probability is
``1 − fair YES``.

Cost = ask + the venue's taker fee in probability units (evmax/fees.py), the
same fee-inclusive price the EV math uses. Edge = Pinnacle fair − cost, in
percentage points. A positive edge here is a raw Pinnacle-vs-venue gap, not a
recommendation: the scan's blend, gates and the oversized-gap cap still apply.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from evmax.fees import venue_fee_prob
from evmax.models.market import MarketType, PredictionMarket, venue_label
from evmax.models.odds import SharpOdds

_EXACT = 0.01


@dataclass
class Quote:
    venue: str
    market_id: str
    ask: float
    cost: float          # ask + taker fee (probability units)
    depth_usd: Optional[float] = None


@dataclass
class ContractRow:
    """One contract with its Pinnacle fair price and every venue's quote."""

    sector: str
    game_key: str
    event: str
    outcome: str
    market_type: str
    fair: float
    quotes: dict[str, Quote] = field(default_factory=dict)

    @property
    def best(self) -> Optional[Quote]:
        return min(self.quotes.values(), key=lambda q: q.cost) if self.quotes else None

    @property
    def best_edge_pp(self) -> Optional[float]:
        b = self.best
        return None if b is None else 100.0 * (self.fair - b.cost)

    def edge_pp(self, venue: str) -> Optional[float]:
        q = self.quotes.get(venue)
        return None if q is None else 100.0 * (self.fair - q.cost)


def _game_key(event_id: str) -> str:
    return event_id.split("::spread")[0].split("::total")[0]


def game_title(game_key: str) -> str:
    """``"nba::2026-12-12::magic_vs_76ers"`` → ``"Magic vs 76ers"`` (canonical names).

    Taken from the matched Pinnacle key so every venue's rows show one title
    (Kalshi's own titles are ticker codes such as "Orl @ Phi").
    """
    teams = game_key.split("::")[-1]
    if "_vs_" not in teams:
        return teams
    a, b = teams.split("_vs_", 1)
    return f"{_name(a)} vs {_name(b)}"


def _name(key: str) -> str:
    return " ".join(w if w[:1].isdigit() else w.capitalize() for w in key.split("_"))


def _other_team(m: PredictionMarket, team: str) -> Optional[str]:
    teams = [t for t in (m.team_home, m.team_away) if t]
    if len(teams) != 2 or team not in teams:
        return None
    return teams[1] if teams[0] == team else teams[0]


def _fmt_line(line: float) -> str:
    return f"{line:+g}"


def contract_sides(
    m: PredictionMarket, fair_yes: float,
) -> list[tuple[tuple, str, float, float]]:
    """``[(key, outcome label, fair prob, ask), ...]`` for a market's YES and NO side.

    The key is venue-agnostic: (market type, side, signed line) — the same bet
    on any venue maps to the same key.
    """
    out: list[tuple[tuple, str, float, float]] = []
    yes = (m.yes_team or "").lower()
    mt = m.market_type
    if mt == MarketType.moneyline:
        other = _other_team(m, yes)
        out.append((("moneyline", yes, None), f"{yes.title()} ML", fair_yes, m.yes_price))
        if other:
            out.append((("moneyline", other, None), f"{other.title()} ML", 1 - fair_yes, m.no_price))
    elif mt == MarketType.spread and m.line is not None:
        other = _other_team(m, yes)
        out.append((("spread", yes, round(m.line, 2)),
                    f"{yes.title()} {_fmt_line(m.line)}", fair_yes, m.yes_price))
        if other:
            out.append((("spread", other, round(-m.line, 2)),
                        f"{other.title()} {_fmt_line(-m.line)}", 1 - fair_yes, m.no_price))
    elif mt == MarketType.total and m.line is not None:
        out.append((("total", "over", round(m.line, 2)), f"Over {m.line:g}", fair_yes, m.yes_price))
        out.append((("total", "under", round(m.line, 2)), f"Under {m.line:g}", 1 - fair_yes, m.no_price))
    return out


def direct_fair_yes(
    market: PredictionMarket, sharp: SharpOdds, normalizer,
) -> Optional[float]:
    """Pinnacle's devigged probability for the market's YES side, or None.

    None unless Pinnacle quotes the SAME bet: moneyline any match; total the
    same line; spread the rung that is this exact contract. No curve pricing.
    """
    from evmax.matching.alignment import align_yes_side, spread_rung_prices_yes

    alignment = align_yes_side(market, sharp, normalizer)
    if alignment is None:
        return None
    mt = market.market_type
    if mt == MarketType.total:
        if sharp.total_line is None or market.line is None:
            return None
        if abs(sharp.total_line - market.line) > _EXACT:
            return None
    elif mt == MarketType.spread:
        if not spread_rung_prices_yes(market, sharp, alignment, _EXACT):
            return None
    elif mt == MarketType.moneyline:
        # The matcher's fuzzy step can pair a moneyline with a game's ::spread
        # or ::total record when Pinnacle posts no moneyline (lopsided games);
        # that record's probability is a cover price, not a win price.
        if sharp.spread_line is not None or sharp.total_line is not None:
            return None
    else:
        return None
    p = alignment.sharp_prob(sharp)
    if p is None or not (0.0 < p < 1.0):
        return None
    return p


def build_comparison(
    sector: str,
    markets: list[PredictionMarket],
    sharp_odds: list[SharpOdds],
    now: Optional[datetime] = None,
) -> list[ContractRow]:
    """Match every venue market to Pinnacle and group the quotes by contract.

    Games whose Pinnacle start time has passed are dropped: Pinnacle keeps
    serving the frozen pre-game line after the start while the venues trade
    in-play (the scan's pre-start gate, ``ev_gap_agent._event_started``).
    """
    from evmax.agents.odds.ev_gap_agent import _event_started
    from evmax.matching.engine import MatchingEngine

    now = now or datetime.now(timezone.utc)
    sharp_odds = [s for s in sharp_odds if not _event_started(s, now)]

    engine = MatchingEngine()
    normalizer = engine.normalizer_for(sector)
    rows: dict[tuple, ContractRow] = {}
    for market, sharp, _conf in engine.match_all(markets, sharp_odds):
        if sharp.true_prob_draw:
            continue  # two-way only
        fair_yes = direct_fair_yes(market, sharp, normalizer)
        if fair_yes is None:
            continue
        venue = market.source.value
        game = _game_key(sharp.event_id)
        for key, label, fair, ask in contract_sides(market, fair_yes):
            if ask is None or not (0.0 < ask < 1.0):
                continue
            row = rows.get((game,) + key)
            if row is None:
                row = rows[(game,) + key] = ContractRow(
                    sector=sector, game_key=game, event=game_title(game), outcome=label,
                    market_type=key[0], fair=fair,
                )
            cost = ask + venue_fee_prob(venue, ask)
            q = Quote(venue, market.id, ask, cost,
                      market.yes_ask_depth_usd if ask == market.yes_price else None)
            old = row.quotes.get(venue)
            if old is None or q.cost < old.cost:
                row.quotes[venue] = q
    return list(rows.values())


@dataclass
class ComparisonSummary:
    contracts: int
    multi_venue: int
    cheapest: dict[str, int]
    saving_vs: dict[str, tuple[int, float]]   # venue → (n, mean pp the best saves vs it)
    positive_edge: dict[str, int]             # venue → contracts with edge > 0 there


def summarize(rows: list[ContractRow]) -> ComparisonSummary:
    multi = [r for r in rows if len(r.quotes) >= 2]
    cheapest: dict[str, int] = {}
    savings: dict[str, list[float]] = {}
    positive: dict[str, int] = {}
    for r in multi:
        best = r.best
        cheapest[best.venue] = cheapest.get(best.venue, 0) + 1
        for v, q in r.quotes.items():
            savings.setdefault(v, []).append(100.0 * (q.cost - best.cost))
    for r in rows:
        for v in r.quotes:
            if (r.edge_pp(v) or 0.0) > 0:
                positive[v] = positive.get(v, 0) + 1
    return ComparisonSummary(
        contracts=len(rows),
        multi_venue=len(multi),
        cheapest=cheapest,
        saving_vs={v: (len(s), sum(s) / len(s)) for v, s in savings.items()},
        positive_edge=positive,
    )


def venue_name(v: str) -> str:
    return venue_label(v)
