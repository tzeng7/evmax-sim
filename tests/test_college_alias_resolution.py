"""The 2026-12-05 ncaaw resolution backlog, graded through the real resolver.

Five ncaaw rows sat unresolved past 3 days: two UMass games (Kalshi "UMass" →
``umass``; ESPN "Massachusetts Minutewomen" → ``massachusetts``), one soft-anchor
NO-side spread whose ``yes_team`` was the raw label "Mississippi St Bulldogs",
and two Penn games that ncaaw's ``"penn": "penn state"`` alias had turned into
Penn State games. The first three now resolve. The Penn rows must stay
unresolved: they were priced as a different school, and grading them against
Pennsylvania's result would book a mispriced row as a clean outcome.
"""
from __future__ import annotations

import pytest

from evmax.agents.cleanup.resolver import _match_espn


def _game(home, away, hs, as_):
    return {
        "home_name": home, "away_name": away, "home_abbr": "", "away_abbr": "",
        "home_score": hs, "away_score": as_, "completed": True,
        "status": "STATUS_FINAL", "home_won": hs > as_,
    }


def _pred(event_id, yes_team, market_type="moneyline", line=None):
    return {"event_id": event_id, "yes_team": yes_team, "market_type": market_type,
            "sector": "ncaaw", "line": line}


@pytest.mark.parametrize("pred, game, expected", [
    (_pred("ncaaw::2026-11-20::boston_college_vs_umass", "boston college"),
     _game("Boston College Eagles", "Massachusetts Minutewomen", 70, 61), 1),
    (_pred("ncaaw::2026-11-29::umass_vs_washington", "washington"),
     _game("Massachusetts Minutewomen", "Washington Huskies", 55, 80), 1),
    (_pred("ncaaw::2026-11-29::umass_vs_washington", "umass"),
     _game("Massachusetts Minutewomen", "Washington Huskies", 55, 80), 0),
    (_pred("ncaaw::2026-11-28::mississippi_state_vs_tcu::spread",
           "mississippi st bulldogs", "spread", 13.0),
     _game("TCU Horned Frogs", "Mississippi State Bulldogs", 70, 60), 1),
])
def test_backlog_rows_now_resolve(pred, game, expected):
    assert _match_espn(pred, [game]) == expected


def test_a_row_priced_as_penn_state_is_never_graded_on_penns_game():
    pred = _pred("ncaaw::2026-11-22::maine_vs_penn_state", "maine")
    assert _match_espn(pred, [_game("Maine Black Bears", "Pennsylvania Quakers", 60, 55)]) is None
