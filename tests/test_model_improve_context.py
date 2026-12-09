"""Tests for scripts/model_improve_context.py — the model-improve graph's Observe pack.

The graph re-checks every trigger threshold in JS, so what matters here is that the
pack passes findings through without re-judging them, maps the value audit's own
verdict faithfully, keeps only recent model-improve ledger rows, and never lets one
failing source hide the other.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "model_improve_context.py"


def _load():
    spec = importlib.util.spec_from_file_location("model_improve_context", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mic = _load()

AUDIT_ROW = {
    "sector": "nba", "n": 120,
    "edge_vs_sharp": {"mean": -0.003, "z": -2.2},
    "calibration": {"ece_pp": 4.1, "signed_bias_pp": 1.2},
    "verdict": {"tag": "model_subtracts", "actionable": True, "reason": "blend worse (z=-2.20)"},
}


def test_audit_findings_maps_the_audit_verdict_without_rejudging():
    rows = [
        AUDIT_ROW,
        {"sector": "nfl", "n": 10, "edge_vs_sharp": None, "calibration": {},
         "verdict": {"tag": "insufficient", "actionable": False, "reason": "only 10 resolved"}},
        {"sector": "wnba", "n": 80, "edge_vs_sharp": {"z": 0.1}, "calibration": {"ece_pp": 6.0, "signed_bias_pp": 3.4},
         "verdict": {"tag": "calibration_bias", "actionable": True, "reason": "systematic over-confidence"}},
    ]
    out = mic.audit_findings(rows)
    assert [(f["sector"], f["gap_type"], f["actionable"]) for f in out] == [
        ("nba", "model_subtracts", True), ("nfl", "insufficient", False), ("wnba", "calibration_bias", True)]
    assert out[0]["z_score"] == -2.2 and out[0]["n_clean"] == 120 and out[0]["calib_bias"] is False
    assert out[1]["z_score"] is None
    assert out[2]["calib_bias"] is True
    assert "ECE 6.0pp" in out[2]["evidence"]
    assert mic.audit_findings([]) == [] and mic.audit_findings(None) == []


def test_ledger_rows_keeps_recent_model_improve_rows_only(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text("\n".join([
        json.dumps({"ts": "2026-12-01", "loop": "model-improve-ncaab", "decision": "diagnosed-no-fix"}),
        json.dumps({"ts": "2026-07-01", "loop": "model-improve-nba", "decision": "revert/no-change"}),  # too old
        json.dumps({"ts": "2026-12-02", "loop": "wnba-blend-resweep", "decision": "revert/no-change"}),  # other loop
        "{not json",
        json.dumps(["a", "list"]),
        "",
        json.dumps({"ts": "2026-12-07", "loop": "model-improve-ncaaw", "decision": "keep-PR"}),
    ]))
    rows = mic.ledger_rows(path, date(2026, 12, 8))
    assert [r["loop"] for r in rows] == ["model-improve-ncaab", "model-improve-ncaaw"]
    assert mic.ledger_rows(tmp_path / "missing.jsonl", date(2026, 12, 8)) == []


def test_state_file_stamps_reads_dating_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(mic, "REPO", tmp_path)
    good = tmp_path / "ncaab_efficiency_state.json"
    good.write_text(json.dumps({"fetched_at": "2026-12-08", "source_season": "2026", "teams": {}}))
    bad = tmp_path / "broken_state.json"
    bad.write_text("{")
    out = mic.state_file_stamps([good, bad])
    by_file = {e["file"]: e for e in out}
    assert by_file["ncaab_efficiency_state.json"]["fetched_at"] == "2026-12-08"
    assert by_file["ncaab_efficiency_state.json"]["source_season"] == "2026"
    assert "error" in by_file["broken_state.json"]


def test_state_stem_matches_exact_model_names():
    assert mic._state_stem(Path("ncaab_efficiency_state.json")) == "ncaab_efficiency"
    assert mic._state_stem(Path("elo_state.json")) == "elo"


def test_build_context_survives_one_failing_source(monkeypatch, tmp_path):
    import evmax.agents.cleanup.improve_triggers as it
    import evmax.agents.cleanup.value_audit as va

    def boom(**_):
        raise RuntimeError("db locked")

    monkeypatch.setattr(va, "compute_value_audit", boom)
    monkeypatch.setattr(it, "compute_improve_triggers", lambda: {
        "findings": [{"trigger": "close_capture", "sector": "ncaaw", "fires": True, "n": 197, "value": 0.32,
                      "judge_metric": "clv_coverage_frac", "evidence": "x", "details": {"big": 1}}],
        "ran": ["close_capture"], "failed": {}})
    monkeypatch.setattr(mic, "sector_context", lambda s: {"mode": "shadow", "sector": s})
    monkeypatch.setattr(mic, "LEDGER", tmp_path / "none.jsonl")

    ctx = mic.build_context(today=date(2026, 12, 8))
    assert ctx["today"] == "2026-12-08"
    assert ctx["errors"] == {"value_audit": "db locked"}
    assert ctx["audit_findings"] == []
    assert ctx["trigger_findings"][0]["sector"] == "ncaaw"
    assert "details" not in ctx["trigger_findings"][0]          # bulky diagnostics stay out of the pack
    assert ctx["sectors"] == {"ncaaw": {"mode": "shadow", "sector": "ncaaw"}}
    assert ctx["ledger"] == []
    json.dumps(ctx)                                              # the pack is plain JSON
