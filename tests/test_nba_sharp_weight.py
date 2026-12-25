"""NBA blends like every other sector (2026-12-09).

NBA used to blend at sharp_weight 0.70 and skip the favorite-longshot re-blend,
so its models carried ~30% of the fair price and produced 2-4pp "edges" at asks
equal to Pinnacle's price. The 2026-27 walk-forward found every NBA model worse
than Pinnacle, so NBA now runs 0.85 + FLB (~2% model share).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evmax.agents.cleanup.contamination import (
    NBA_SHARP_WEIGHT_FIX_UTC,
    blend_weight_regime_contaminated,
)
from evmax.agents.models.base import ModelAgentPrediction
from evmax.agents.models.ensemble_agent import EnsembleModelAgent
from evmax.models.odds import SharpBook, SharpOdds

REPO = Path(__file__).resolve().parent.parent


def _sharp(sector: str, pa: float) -> SharpOdds:
    return SharpOdds(
        event_id=f"{sector}::2026-12-10::a_vs_b", book=SharpBook.pinnacle, sector=sector,
        outcome_a_label="a", outcome_b_label="b",
        outcome_a_decimal=1 / pa, outcome_b_decimal=1 / (1 - pa),
        true_prob_a=pa, true_prob_b=1 - pa, margin=0.03,
    )


def _blend(sector: str, model_name: str, pa: float, ma: float, sw: float, monkeypatch):
    # Identity calibration so the test isolates the blend arithmetic.
    monkeypatch.setattr(EnsembleModelAgent, "_apply_sector_calibration",
                        lambda self, sector, a, b, d: (a, b, d))
    ens = EnsembleModelAgent(models=[], sharp_weight=sw)
    preds = {model_name: ModelAgentPrediction(
        event_id="x", model_name=model_name, true_prob_a=ma, true_prob_b=1 - ma,
        true_prob_draw=None, confidence=0.8, weight=1.0)}
    return ens._blend("x", preds, _sharp(sector, pa), sw, sector=sector)


def test_shipped_config_puts_nba_at_the_default_weight():
    cfg = json.loads((REPO / "data" / "model_config.json").read_text())
    assert cfg["sharp_weight_by_sector"]["nba"] == pytest.approx(0.85)


def test_nba_blend_runs_the_flb_reblend(monkeypatch):
    # Pinnacle 41%, models 46% (inside the 10pp ramp threshold).
    b = _blend("nba", "efficiency", 0.41, 0.46, 0.85, monkeypatch)
    one_shrink = 0.85 * 0.41 + 0.15 * 0.46
    assert b.true_prob_a < one_shrink - 0.005          # FLB shrank the pull again
    # Model share ≈ (1 − 0.85)² ≈ 2.2% of the 5pp gap.
    assert b.true_prob_a - 0.41 == pytest.approx(0.05 * 0.0225, abs=0.0005)


def test_nba_pull_matches_a_default_sector(monkeypatch):
    nba = _blend("nba", "efficiency", 0.41, 0.46, 0.85, monkeypatch).true_prob_a
    nfl = _blend("nfl", "elo", 0.41, 0.46, 0.85, monkeypatch).true_prob_a
    assert nba == pytest.approx(nfl, abs=1e-9)


def test_old_nba_moneyline_rows_are_dated_out():
    assert blend_weight_regime_contaminated("nba", "moneyline", "2026-12-09 05:20:47")
    assert not blend_weight_regime_contaminated("nba", "moneyline", NBA_SHARP_WEIGHT_FIX_UTC)
    assert not blend_weight_regime_contaminated("nba", "moneyline", "2026-12-11 00:00:00")
    # Spreads and totals are sharp-priced, untouched by the blend weight.
    assert not blend_weight_regime_contaminated("nba", "spread", "2026-12-09 05:20:47")
