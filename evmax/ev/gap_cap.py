"""Oversized-gap cap: a price far below our probability is a warning, not a play.

When a venue's fee-inclusive price sits more than ``GAP_CAP_PP`` below our
YES-side probability, the row is tagged ``gap_cap`` and demoted: logged
``mode='shadow'`` for measurement, Kelly zero, hidden from every play list
(``has_full_blend`` rejects the token, so the coordinator, logger, dashboard,
Discord feed and CLI all treat it as a non-play through the existing path).

Evidence (2026-12-12, clean resolved game rows, flat $1, fee-net; gap =
blended_true_prob - fee-inclusive entry price). The cap was chosen on
Jan-Sep and checked once on Oct-Dec:

  gap > 6pp   won - our prob   Jan-Sep  -48.4pp +- 7.8  (31 games)
                               Oct-Dec  -32.2pp +- 7.0  (32 games, ROI -54.8%)
  gap 2-6pp                    -2.5 to -8.2pp, noisy in both periods

The blend sat on Pinnacle for these rows (median blend - sharp 0.0pp): they
are Pinnacle-vs-venue gaps (alt spread rungs off a fitted curve, stale or
mismatched lines), and the venue was the side that was right. Their entry->close
CLV was still positive (+2.9pp), the same pattern as NBA Elo: the line moves
toward us and the result does not. Judge any change to the cap on results,
not on CLV.

Scope: game-level gaps from ``EVGapAgent`` (player props are exempt; the
evidence is game rows only). The watch-listings anchored-entry stream builds
its rows elsewhere and is not capped here.
"""

from __future__ import annotations

from typing import Iterable, Optional

from evmax.ev.calculator import effective_price

GAP_CAP_PP = 6.0
GAP_CAP_TOKEN = "gap_cap"


def gap_pp(true_prob: float, price: float, venue: Optional[str]) -> Optional[float]:
    """Our probability minus the fee-inclusive price, in percentage points.

    ``venue=None`` (fee accounting off) uses the raw price. Returns None for a
    degenerate price or probability.
    """
    if true_prob is None or price is None or not (0.0 < price < 1.0):
        return None
    return 100.0 * (true_prob - effective_price(price, venue))


def exceeds_gap_cap(true_prob: float, price: float, venue: Optional[str],
                    cap_pp: float = GAP_CAP_PP) -> bool:
    """True when the gap is strictly above ``cap_pp`` (float noise ignored:
    0.56 - 0.50 is 6.000000000000005pp, which is still exactly 6)."""
    g = gap_pp(true_prob, price, venue)
    return g is not None and g > cap_pp + 1e-9


def _add_token(sources: Optional[str]) -> str:
    toks = [t for t in (sources or "").split("+") if t]
    if GAP_CAP_TOKEN not in toks:
        toks.append(GAP_CAP_TOKEN)
    return "+".join(toks)


def apply_gap_cap(gaps: Iterable, fees_in_pricing: bool,
                  cap_pp: float = GAP_CAP_PP) -> int:
    """Tag and neutralize every game-level gap whose gap exceeds ``cap_pp``.

    Mutates the gaps in place: sources gain ``gap_cap``, ``full_blend`` False,
    Kelly (taker and maker-bid) zero. The pre-zero Kelly is kept in
    ``shadow_kelly_fraction`` for display only. Returns the count capped.
    """
    n = 0
    for g in gaps:
        if "::prop::" in (getattr(g, "event_id", "") or ""):
            continue
        venue = (getattr(g, "venue", None) or "kalshi") if fees_in_pricing else None
        if not exceeds_gap_cap(g.blended_true_prob, g.kalshi_yes_price, venue, cap_pp):
            continue
        g.model_sources = _add_token(g.model_sources)
        g.full_blend = False
        if (g.kelly_fraction or 0) > 0:
            g.shadow_kelly_fraction = g.kelly_fraction
        g.kelly_fraction = 0.0
        g.kelly_full = 0.0
        if getattr(g, "maker_bid_kelly_fraction", None):
            g.maker_bid_kelly_fraction = 0.0
        n += 1
    return n
