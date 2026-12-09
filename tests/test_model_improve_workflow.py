"""Deterministic orchestration of `.claude/workflows/model-improve.js`.

The graph keeps its gates in plain JavaScript: which triggers may queue work
(value_audit always; the improve-triggers set only when a run enables them), the
JS re-check of every trigger threshold, the allowed change kinds per trigger,
the denied-file guard, integrity before signal, and the per-trigger signal rule
(Brier for model changes; rows priced / CLV coverage for coverage and data
fixes, never Brier). These tests run the graph under tests/workflow_harness.mjs
with stubbed agents and pin that logic, plus its parity with
evmax/agents/cleanup/improve_triggers.py.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from evmax.agents.cleanup import improve_triggers as it

REPO = Path(__file__).resolve().parents[1]
GRAPH = ".claude/workflows/model-improve.js"
HARNESS = REPO / "tests" / "workflow_harness.mjs"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is required for the workflow harness")


def _harness(tmp_path: Path, scenario: dict) -> dict:
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps({"script": GRAPH, **scenario}))
    cp = subprocess.run(["node", str(HARNESS), str(path)], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert cp.returncode == 0, cp.stderr
    return json.loads(cp.stdout)


def _call(tmp_path: Path, fn: str, *argsets: list) -> list:
    return _harness(tmp_path, {"mode": "call", "calls": [{"fn": fn, "args": a} for a in argsets]})["results"]


def _run(tmp_path: Path, responses: dict, args: dict | None = None) -> dict:
    return _harness(tmp_path, {"mode": "run", "args": args or {}, "responses": responses})


# ---- fixtures ---------------------------------------------------------------

def _tf(trigger: str, sector: str, **over) -> dict:
    """A trigger finding shaped like `evmax cleanup improve-triggers --json` output."""
    base = {
        "passthrough": dict(market_type="moneyline", venue="polymarket_us", n=23, value=0.16, threshold=0.5, priority=0.34),
        "model_coverage": dict(model="ncaab_efficiency", n=25, value=1.0, threshold=0.5, priority=1.0),
        "close_capture": dict(venue="kalshi", n=15, value=0.333, threshold=0.3, priority=0.333),
        "calibration_bucket": dict(market_type="moneyline", bucket="10-20", n=200, value=8.0, threshold=3.0, z=4.1, priority=4.1),
    }[trigger]
    f = {"trigger": trigger, "sector": sector, "market_type": None, "venue": None, "model": None, "bucket": None,
         "z": None, "fires": True, "judge_metric": it.JUDGE_METRIC[trigger], "evidence": f"{trigger} {sector}"}
    f.update(base)
    f.update(over)
    return f


AUDIT_QUIET = {"findings": [{"sector": "nfl", "gap_type": "neutral", "actionable": False, "evidence": "within noise"}]}
AUDIT_GAP = {"findings": [
    {"sector": "nba", "gap_type": "model_subtracts", "z_score": -2.1, "actionable": True, "evidence": "worse"},
    {"sector": "nfl", "gap_type": "neutral", "actionable": False, "evidence": "within noise"},
]}
COVERAGE_TRIGGERS = {"findings": [
    _tf("model_coverage", "ncaab"),
    _tf("model_coverage", "ncaab", model="ncaab_possession_sim", priority=0.9),
    _tf("passthrough", "ncaab"),
    _tf("passthrough", "tennis", value=0.17, priority=0.33),
    _tf("close_capture", "ncaab"),
], "ran": list(it.TRIGGERS), "failed": {}}

SPEC_COVERAGE = {"sector": "ncaab", "kind": "coverage_fix", "params": "alias X", "novel": True, "target": "aliases",
                 "files_to_change": ["evmax/sectors/aliases/ncaab.yaml"], "confidence": "high"}
WT = "/tmp/evmax-sched/model-improve-ncaab-coverage_fix-2026-12-08-1"
IMPL_OK = {"ready": True, "worktree": WT, "branch": "model-improve/ncaab-coverage_fix-2026-12-08",
           "files_changed": ["evmax/sectors/aliases/ncaab.yaml", "tests/test_team_lookup.py"], "diff_summary": "alias"}
COV_PASS = {"ran": True, "coverage_before": 0.0, "coverage_after": 0.8, "newly_priced_n": 40, "harm_z": 0.3, "note": "replayed"}
ACCEPT = {"accept": True, "reason": "genuine alias fix"}
KEPT = {"action": "kept", "pr_url": "https://github.com/x/y/pull/1", "ci": "pass", "sha": "abc1234"}
REVERTED = {"action": "reverted", "worktree_removed": True}
BUG_DIAG = {"cause": "code_bug", "subsystem": "name_resolution", "confidence": "high", "evidence": "alias missing"}
TODAY = "2026-12-08"


def _ctx(audit=None, triggers=None, ledger=None, **over) -> dict:
    """A context pack shaped like `scripts/model_improve_context.py` output."""
    c = {"today": TODAY, "head": "abc1234", "audit_findings": (audit or AUDIT_QUIET)["findings"],
         "trigger_findings": (triggers or COVERAGE_TRIGGERS)["findings"], "triggers_ran": list(it.TRIGGERS),
         "triggers_failed": {}, "ledger": ledger or [], "sectors": {"ncaab": {"mode": "live"}}, "errors": {}}
    c.update(over)
    return c


def _ledger(trigger, sector, decision, ts, finding_value, **lane):
    f = _tf(trigger, sector, **lane) if trigger != "value_audit" else {"trigger": "value_audit", "sector": sector}
    fp = "|".join([trigger, sector, f.get("market_type") or "", f.get("venue") or "", f.get("model") or "", f.get("bucket") or ""])
    return {"ts": ts, "loop": f"model-improve-{sector}", "trigger": trigger, "fingerprint": fp,
            "finding_value": finding_value, "decision": decision}


# ---- parity with the Python trigger module ------------------------------------

def test_trigger_rules_match_python_constants(tmp_path):
    [cfg] = _call(tmp_path, "triggerConfig", [])
    rules = cfg["TRIGGER_RULES"]
    assert cfg["DEFAULT_TRIGGERS"] == ["value_audit"]
    assert set(cfg["TRIGGER_ORDER"]) == set(it.TRIGGERS)
    for t in it.TRIGGERS:
        assert rules[t]["judge"] == it.JUDGE_METRIC[t]
    assert rules["passthrough"]["min_n"] == it.PASSTHROUGH_MIN_N
    assert rules["passthrough"]["max_value"] == it.PASSTHROUGH_MAX_DIVERGENCE_PP
    assert rules["model_coverage"]["min_n"] == it.COVERAGE_MIN_N
    assert rules["model_coverage"]["min_value"] == it.COVERAGE_MIN_UNPRICED_FRAC
    assert rules["close_capture"]["min_n"] == it.CLOSE_CAPTURE_MIN_N
    assert rules["close_capture"]["min_value_exclusive"] == it.CLOSE_CAPTURE_MAX_NULL_FRAC
    assert rules["calibration_bucket"]["min_n"] == it.CALIB_BUCKET_MIN_N
    assert rules["calibration_bucket"]["min_abs_value"] == it.CALIB_BUCKET_MIN_ERR_PP
    assert rules["calibration_bucket"]["min_abs_z"] == it.CALIB_BUCKET_MIN_Z
    # coverage / data fixes may never be judged on Brier
    assert {rules[t]["judge"] for t in ("passthrough", "model_coverage", "close_capture")}.isdisjoint({"holdout_brier"})
    # passthrough must never allow a weight change (sharp_weight is owned by `cleanup adjust`)
    assert rules["passthrough"]["kinds"] == ["coverage_fix"]


def test_python_findings_pass_the_js_recheck(tmp_path):
    """A finding the Python module emits must be eligible in JS; otherwise the two drift."""
    board = [{"sector": "ncaab", "market_type": "moneyline", "venue": "kalshi", "mode": "live",
              "blend_divergence_pp": 0.3, "n_logged": it.PASSTHROUGH_MIN_N}]
    rows = [{"sector": "ncaab", "model_diagnostics": json.dumps({"missing": ["ncaab_efficiency"]})}] * it.COVERAGE_MIN_N
    close = [{"sector": "ncaaf", "market_type": "moneyline", "market_id": f"K{i}",
              "kalshi_clv_pct": None if i < 4 else 1.0} for i in range(12)]
    found = it.passthrough_findings(board) + it.coverage_findings(rows) + it.close_capture_findings(close)
    assert len(found) == 3
    assert [r["ok"] for r in _call(tmp_path, "triggerEligible", *[[f] for f in found])] == [True, True, True]


# ---- pure gates ---------------------------------------------------------------

def test_resolve_triggers_always_keeps_value_audit(tmp_path):
    res = _call(tmp_path, "resolveTriggers", [None], [{}], [{"triggers": ["model_coverage", "bogus"]}],
                [{"triggers": "model_coverage"}])
    assert res[0] == res[1] == {"enabled": ["value_audit"], "unknown": []}
    assert res[2] == {"enabled": ["value_audit", "model_coverage"], "unknown": ["bogus"]}
    assert res[3]["enabled"] == ["value_audit"]   # a non-array is ignored, never widened


def test_trigger_eligible_rechecks_thresholds(tmp_path):
    cases = [
        _tf("passthrough", "ncaab"),
        _tf("passthrough", "ncaab", value=0.5),                    # not strictly below
        _tf("passthrough", "ncaab", n=9),
        _tf("model_coverage", "ncaab", value=0.49),
        _tf("close_capture", "ncaab", value=0.3),                  # must be > 0.30
        _tf("calibration_bucket", "nba", z=2.4),
        _tf("calibration_bucket", "nba", value=-8.0, z=-4.0),      # under-confidence counts too
        _tf("model_coverage", "ncaab", fires=False),
        _tf("model_coverage", "ncaab", judge_metric="holdout_brier"),
        {**_tf("model_coverage", "ncaab"), "trigger": "value_audit"},
        {**_tf("model_coverage", "ncaab"), "sector": ""},
        None,
    ]
    ok = [r["ok"] for r in _call(tmp_path, "triggerEligible", *[[c] for c in cases])]
    assert ok == [True, False, False, False, False, False, True, False, False, False, False, False]


def test_build_queue_default_keeps_new_triggers_in_shadow(tmp_path):
    [q] = _call(tmp_path, "buildQueue", [AUDIT_GAP["findings"], COVERAGE_TRIGGERS["findings"], ["value_audit"], 3])
    assert [(f["trigger"], f["sector"]) for f in q["queue"]] == [("value_audit", "nba")]
    assert {(f["trigger"], f["sector"]) for f in q["shadow"]} == {
        ("model_coverage", "ncaab"), ("passthrough", "ncaab"), ("passthrough", "tennis"), ("close_capture", "ncaab")}


def test_build_queue_enabled_dedupes_and_round_robins(tmp_path):
    enabled = ["value_audit", "model_coverage", "passthrough", "close_capture"]
    [q] = _call(tmp_path, "buildQueue", [AUDIT_GAP["findings"], COVERAGE_TRIGGERS["findings"], enabled, 10])
    order = [(f["trigger"], f["sector"]) for f in q["queue"]]
    # value audit leads; ncaab passthrough rides along the ncaab coverage finding; one per (trigger, sector)
    assert order == [("value_audit", "nba"), ("model_coverage", "ncaab"), ("passthrough", "tennis"), ("close_capture", "ncaab")]
    cov = q["queue"][1]
    assert cov["model"] == "ncaab_efficiency"
    assert cov["related"] == ["model_coverage ncaab", "passthrough ncaab"]
    assert q["shadow"] == []


def test_build_queue_caps_and_reports_rejected(tmp_path):
    bad = _tf("close_capture", "nhl", n=3)
    [q] = _call(tmp_path, "buildQueue", [[], COVERAGE_TRIGGERS["findings"] + [bad], ["model_coverage", "passthrough"], 1])
    assert len(q["queue"]) == 1
    assert q["rejected"] == [{"trigger": "close_capture", "sector": "nhl", "reason": "n=3 < 10"}]


def test_kind_allowed_and_denied_files(tmp_path):
    kinds = _call(tmp_path, "kindAllowed", ["passthrough", "reweight"], ["passthrough", "coverage_fix"],
                  ["close_capture", "data_fix"], ["close_capture", "coverage_fix"], ["value_audit", "add_feature"],
                  ["calibration_bucket", "reweight"], ["nope", "reweight"])
    assert kinds == [False, True, True, False, True, False, False]
    [denied] = _call(tmp_path, "deniedFiles", [["./data/categories.yaml", "evmax/sectors/aliases/ncaab.yaml",
                                                "data/model_config.json", "evmax/settings.py"]])
    assert denied == ["data/categories.yaml", "data/model_config.json", "evmax/settings.py"]


def test_signal_verdict_per_judge(tmp_path):
    cases = [
        ["value_audit", {"ran": True, "baseline_holdout_brier": 0.21, "candidate_holdout_brier": 0.207}],
        ["value_audit", {"ran": True, "baseline_holdout_brier": 0.21, "candidate_holdout_brier": 0.2095}],
        ["model_coverage", COV_PASS],
        ["model_coverage", {**COV_PASS, "coverage_after": 0.05}],                 # gain below 10 points
        ["model_coverage", {**COV_PASS, "newly_priced_n": 5}],
        ["model_coverage", {**COV_PASS, "harm_z": 2.0}],                         # newly priced rows worse
        ["model_coverage", {**COV_PASS, "coverage_after": 80}],                  # percent, not fraction
        ["model_coverage", {k: v for k, v in COV_PASS.items() if k != "harm_z"}],  # guard missing
        # a coverage fix carrying ONLY a Brier gain is not a coverage win
        ["passthrough", {"ran": True, "baseline_holdout_brier": 0.21, "candidate_holdout_brier": 0.1}],
        ["close_capture", {"ran": True, "coverage_before": 0.6, "coverage_after": 0.9, "newly_priced_n": 6, "rule_violations": 0}],
        ["close_capture", {"ran": True, "coverage_before": 0.6, "coverage_after": 0.9, "newly_priced_n": 6, "rule_violations": 1}],
        ["calibration_bucket", {"ran": True, "bucket_err_before_pp": 8, "bucket_err_after_pp": 3,
                                "baseline_holdout_brier": 0.21, "candidate_holdout_brier": 0.211}],
        ["calibration_bucket", {"ran": True, "bucket_err_before_pp": 8, "bucket_err_after_pp": 3,
                                "baseline_holdout_brier": 0.21, "candidate_holdout_brier": 0.215}],
        ["model_coverage", {"ran": False, "note": "no data"}],
        ["bogus", COV_PASS],
    ]
    res = _call(tmp_path, "signalVerdict", *cases)
    assert [r["pass"] for r in res] == [True, False, True, False, False, False, False, False, False,
                                        True, False, True, False, False, False]


# ---- specialist-graph pure helpers ----------------------------------------------

def test_route_specialists_follows_subsystem_and_panels_when_unsure(tmp_path):
    res = _call(tmp_path, "routeSpecialists",
                ["model_coverage", {"subsystem": "name_resolution", "confidence": "high"}],
                ["model_coverage", {"subsystem": "model_stack", "confidence": "medium"}],
                ["close_capture", {"subsystem": "none", "confidence": "high"}],
                ["calibration_bucket", {"subsystem": "venue_parsing", "confidence": "low"}],
                ["value_audit", {"subsystem": "model_stack", "confidence": "low"}],
                ["bogus", {"subsystem": "model_stack", "confidence": "high"}])
    assert res[0] == ["data"]                 # the subsystem owner alone on a high-confidence diagnosis
    assert res[1] == ["model", "data"]        # owner first, second opinion when unsure
    assert res[2] == ["data"]                 # trigger default when no owning subsystem
    # only a specialist that can produce an allowed kind is asked: data cannot recalibrate
    assert res[3] == ["model"]
    assert res[4] == ["model"]
    assert res[5] == []


def test_every_specialist_agent_file_exists():
    for name in ("improve-model-specialist", "improve-data-specialist", "improve-diagnostician", "improve-measurer"):
        text = (REPO / ".claude" / "agents" / f"{name}.md").read_text()
        assert text.startswith("---\n") and f"name: {name}\n" in text
    src = (REPO / GRAPH).read_text()
    for name in ("improve-model-specialist", "improve-data-specialist", "improve-diagnostician", "improve-measurer"):
        assert f"'{name}'" in src


def test_diagnosis_fixable_per_trigger(tmp_path):
    res = _call(tmp_path, "diagnosisFixable",
                ["model_coverage", {"cause": "code_bug"}], ["model_coverage", {"cause": "self_healing"}],
                ["model_coverage", {"cause": "by_design"}], ["close_capture", {"cause": "operational"}],
                ["calibration_bucket", {"cause": "miscalibration"}], ["calibration_bucket", {"cause": "code_bug"}],
                ["value_audit", {"cause": "model_gap"}], ["passthrough", None],
                ["value_audit", {"cause": "code_bug"}])
    # value_audit's kinds (reweight/recalibrate/add_feature) cannot fix a code bug
    assert res == [True, False, False, False, True, False, True, False, False]


def test_pick_proposal_filters_and_ranks(tmp_path):
    good_med = {**SPEC_COVERAGE, "confidence": "medium", "specialist": "model"}
    good_high = {**SPEC_COVERAGE, "params": "alias Y", "confidence": "high", "specialist": "data"}
    [r] = _call(tmp_path, "pickProposal", ["model_coverage", [
        good_med, good_high, None,
        {**SPEC_COVERAGE, "kind": "reweight", "specialist": "model"},
        {**SPEC_COVERAGE, "novel": False, "specialist": "data"},
        {**SPEC_COVERAGE, "files_to_change": ["data/model_config.json"], "specialist": "model"},
        {**SPEC_COVERAGE, "kind": "none", "specialist": "data"},
    ]])
    assert r["pick"]["params"] == "alias Y"
    reasons = " | ".join(x["reason"] for x in r["rejected"])
    assert "not allowed" in reasons and "not novel" in reasons and "data/model_config.json" in reasons and "kind none" in reasons
    [empty] = _call(tmp_path, "pickProposal", ["model_coverage", []])
    assert empty["pick"] is None


def test_cooldown_skips_recent_unfixable_lane_until_value_moves(tmp_path):
    q = [_tf("model_coverage", "ncaab", model="ncaab_efficiency", value=1.0),
         _tf("close_capture", "ncaaw", venue="kalshi", value=0.32)]
    ledger = [
        _ledger("model_coverage", "ncaab", "diagnosed-no-fix", "2026-12-01", 1.0, model="ncaab_efficiency"),
        _ledger("close_capture", "ncaaw", "diagnosed-no-fix", "2026-12-03", 0.2, venue="kalshi"),  # moved 0.2→0.32
    ]
    [r] = _call(tmp_path, "applyCooldown", [q, ledger, TODAY])
    assert [f["sector"] for f in r["active"]] == ["ncaaw"] and r["active"][0]["rearmed_from"] == "2026-12-03"
    assert [c["sector"] for c in r["cooled"]] == ["ncaab"]
    # expired (≥ 14 days), a blocked / ship-failed attempt, or an old row without a fingerprint never cools
    old = [_ledger("model_coverage", "ncaab", "diagnosed-no-fix", "2026-11-20", 1.0, model="ncaab_efficiency"),
           _ledger("model_coverage", "ncaab", "blocked", "2026-12-07", 1.0, model="ncaab_efficiency"),
           _ledger("model_coverage", "ncaab", "ship-failed", "2026-12-07", 1.0, model="ncaab_efficiency"),
           {"ts": "2026-12-07", "loop": "model-improve-ncaab", "decision": "revert/no-change"}]
    [r2] = _call(tmp_path, "applyCooldown", [q[:1], old, TODAY])
    assert len(r2["active"]) == 1 and r2["cooled"] == []
    # an open PR (keep-PR) cools its lane, so the next run cannot open a duplicate
    pr = [_ledger("model_coverage", "ncaab", "keep-PR", "2026-12-07", 1.0, model="ncaab_efficiency")]
    [r3] = _call(tmp_path, "applyCooldown", [q[:1], pr, TODAY])
    assert r3["active"] == [] and r3["cooled"][0]["decision"] == "keep-PR"


def test_near_misses_and_sensor_health(tmp_path):
    findings = [_tf("close_capture", "nhl", fires=False, value=0.25),        # 0.25/0.30 = 0.83
                _tf("close_capture", "nba", fires=False, value=0.10),        # far
                _tf("passthrough", "tennis", fires=False, value=0.6),        # no near-miss notion
                _tf("calibration_bucket", "nba", fires=False, value=-2.5, z=1.0)]  # |−2.5|/3 = 0.83
    [nm] = _call(tmp_path, "nearMisses", [findings])
    assert {(x["trigger"], x["sector"]) for x in nm} == {("close_capture", "nhl"), ("calibration_bucket", "nba")}
    res = _call(tmp_path, "sensorHealth",
                [[{"gap_type": "insufficient"}, {"gap_type": "insufficient"}]],
                [[{"gap_type": "insufficient"}, {"gap_type": "neutral"}]], [[]])
    assert [r["starved"] for r in res] == [True, False, False]


def test_isolated_worktree_and_unexpected_files(tmp_path):
    ok = _call(tmp_path, "isolatedWorktree", ["/tmp/evmax-sched/x"], ["/Users/ktzeng/Projects/evmax"],
               ["/Users/ktzeng/Projects/evmax/"], ["/Users/ktzeng/Projects"], ["/Users/ktzeng/Projects/evmax/evmax"],
               ["/Users/ktzeng/Projects/evmax/.claude/worktrees/a"], ["relative/path"], [None],
               ["/tmp/evmax-sched/../../Users/ktzeng/Projects/evmax"])
    assert ok == [True, False, False, False, False, True, False, False, False]
    [extra] = _call(tmp_path, "unexpectedFiles", [SPEC_COVERAGE, ["./evmax/sectors/aliases/ncaab.yaml",
                                                                 "tests/test_x.py", "evmax/agents/models/elo_agent.py"]])
    assert extra == ["evmax/agents/models/elo_agent.py"]
    [b] = _call(tmp_path, "branchName", ["NCAAB", "coverage_fix", TODAY])
    assert b == "model-improve/ncaab-coverage_fix-2026-12-08"


# ---- full graph runs ------------------------------------------------------------

def test_default_run_stops_but_reports_shadow_queue(tmp_path):
    out = _run(tmp_path, {"context": [_ctx()]})
    res = out["result"]
    assert res["stopped"] == "no_actionable_gap" and res["enabled"] == ["value_audit"]
    assert {(f["trigger"], f["sector"]) for f in res["shadow_queue"]} >= {("model_coverage", "ncaab"), ("close_capture", "ncaab")}
    assert [c["label"] for c in out["calls"]] == ["context"]   # nothing acted on, nothing written


def test_dead_context_agent_stops_without_acting(tmp_path):
    out = _run(tmp_path, {}, {"triggers": ["model_coverage"]})
    assert out["result"]["stopped"] == "observe_failed"
    assert [c["label"] for c in out["calls"]] == ["context"]


def test_starved_audit_is_reported(tmp_path):
    starved = {"findings": [{"sector": s, "gap_type": "insufficient", "actionable": False, "evidence": "n<30"} for s in ("nba", "nfl")]}
    out = _run(tmp_path, {"context": [_ctx(audit=starved)]})
    assert out["result"]["sensor_health"] == {"audit_sectors": 2, "insufficient": 2, "starved": True}
    assert any("SENSOR STARVED" in m for m in out["logs"])


def test_dry_run_returns_queue_without_diagnosing(tmp_path):
    out = _run(tmp_path, {"context": [_ctx()]}, {"dry_run": True, "triggers": ["model_coverage", "close_capture"]})
    res = out["result"]
    assert res["decision"] == "dry_run"
    assert [(f["trigger"], f["sector"]) for f in res["queue"]] == [("model_coverage", "ncaab"), ("close_capture", "ncaab")]
    assert [(f["trigger"], f["sector"]) for f in res["shadow_queue"]] == [("passthrough", "tennis")]
    assert [c["label"] for c in out["calls"]] == ["context"]


def test_coverage_fix_routed_to_data_specialist_and_shipped(tmp_path):
    out = _run(tmp_path, {
        "context": [_ctx()], "diagnose": [BUG_DIAG], "propose:data": [SPEC_COVERAGE],
        "implement": [IMPL_OK], "measure": [COV_PASS], "integrity": [ACCEPT], "dispose:keep": [KEPT],
        "ledger": [{"appended": 1}],
    }, {"triggers": ["model_coverage"]})
    res = out["result"]
    assert res["decision"] == "kept" and res["trigger"] == "model_coverage" and res["specialist"] == "data"
    assert res["judge_metric"] == "rows_priced_frac" and res["delta"] == pytest.approx(0.8)
    assert res["holdout_delta"] is None and res["pr_url"].endswith("/pull/1")
    calls = {c["label"]: c for c in out["calls"]}
    assert calls["diagnose:model_coverage:ncaab#1"]["agentType"] == "improve-diagnostician"
    assert calls["propose:data:model_coverage:ncaab#1"]["agentType"] == "improve-data-specialist"
    assert "propose:model:model_coverage:ncaab#1" not in calls          # high-confidence → owner only
    assert calls["measure:model_coverage:ncaab#1"]["agentType"] == "improve-measurer"
    assert calls["integrity:model_coverage:ncaab#1"]["agentType"] == "iteration-reviewer"
    p = out["prompts"]
    assert "judged on rows priced, NOT on Brier" in p["measure:model_coverage:ncaab#1"]
    assert "loosening a confidence gate" in p["integrity:model_coverage:ncaab#1"]
    assert "Loosening a gate" in p["propose:data:model_coverage:ncaab#1"]
    assert "sched_worktree.py open --branch model-improve/ncaab-coverage_fix-2026-12-08" in p["implement:model_coverage:ncaab#1"]
    assert "sched_worktree.py ship" in p["dispose:keep:model_coverage:ncaab#1"]
    # the attempt row is built in JS and written once
    assert '"decision":"keep-PR"' in p["ledger"] and '"fingerprint":"model_coverage|ncaab|||ncaab_efficiency|"' in p["ledger"]


def test_unfixable_diagnosis_writes_ledger_and_never_proposes(tmp_path):
    out = _run(tmp_path, {
        "context": [_ctx()], "diagnose": [{**BUG_DIAG, "cause": "self_healing", "subsystem": "model_stack"}],
        "ledger": [{"appended": 2}],
    }, {"triggers": ["model_coverage", "close_capture"]})
    res = out["result"]
    assert res["decision"] == "no_validated_change" and res["ledger_appended"] == 2
    assert [a["outcome"] for a in res["attempts"]] == ["not_fixable", "not_fixable"]
    labels = [c["label"] for c in out["calls"]]
    assert not any(lbl.startswith(("propose", "implement")) for lbl in labels)
    assert out["prompts"]["ledger"].count('"decision":"diagnosed-no-fix"') == 2


def test_cooled_lane_is_not_rediagnosed(tmp_path):
    ledger = [_ledger("model_coverage", "ncaab", "diagnosed-no-fix", "2026-12-05", 1.0, model="ncaab_efficiency")]
    out = _run(tmp_path, {"context": [_ctx(ledger=ledger)]}, {"triggers": ["model_coverage"]})
    res = out["result"]
    assert res["stopped"] == "no_actionable_gap"
    assert [(c["trigger"], c["sector"]) for c in res["cooled"]] == [("model_coverage", "ncaab")]
    assert [c["label"] for c in out["calls"]] == ["context"]


def test_disallowed_kind_is_dropped_before_implement(tmp_path):
    out = _run(tmp_path, {
        "context": [_ctx()], "diagnose": [{**BUG_DIAG, "confidence": "medium", "subsystem": "model_stack"}],
        "propose": [{**SPEC_COVERAGE, "kind": "reweight"}], "ledger": [{"appended": 2}],
    }, {"triggers": ["passthrough"]})
    res = out["result"]
    assert [a["outcome"] for a in res["attempts"]] == ["no_novel_change", "no_novel_change"]
    labels = [c["label"] for c in out["calls"]]
    assert "propose:model:passthrough:ncaab#1" in labels
    assert "propose:data:passthrough:ncaab#1" in labels                # medium confidence → panel
    assert not any(lbl.startswith("implement") for lbl in labels)
    assert "kind reweight not allowed" in out["prompts"]["ledger"]


def test_denied_file_discards_without_measuring(tmp_path):
    out = _run(tmp_path, {
        "context": [_ctx()], "diagnose": [BUG_DIAG], "propose": [SPEC_COVERAGE],
        "implement": [{**IMPL_OK, "files_changed": ["data/model_config.json"]}],
        "dispose:revert": [REVERTED], "ledger": [{"appended": 1}],
    }, {"triggers": ["model_coverage"]})
    labels = [c["label"] for c in out["calls"]]
    assert not any(lbl.startswith(("measure", "integrity", "dispose:keep")) for lbl in labels)
    assert "dispose:revert:model_coverage:ncaab#1" in labels
    assert "discard --branch model-improve/ncaab-coverage_fix-2026-12-08" in out["prompts"]["dispose:revert:model_coverage:ncaab#1"]
    assert out["result"]["decision"] == "no_validated_change"
    # a denied file is a gate rejection (cools the lane), not an infrastructure block
    assert out["result"]["attempts"][0]["outcome"] == "reverted"
    assert '"decision":"revert/no-change"' in out["prompts"]["ledger"]


def test_shared_checkout_as_worktree_is_blocked(tmp_path):
    out = _run(tmp_path, {
        "context": [_ctx()], "diagnose": [BUG_DIAG], "propose": [SPEC_COVERAGE],
        "implement": [{**IMPL_OK, "worktree": "/Users/ktzeng/Projects/evmax"}], "ledger": [{"appended": 1}],
    }, {"triggers": ["model_coverage"]})
    labels = [c["label"] for c in out["calls"]]
    assert not any(lbl.startswith(("measure", "dispose")) for lbl in labels)   # never discard the shared checkout
    assert out["result"]["attempts"][0]["outcome"] == "blocked"


def test_integrity_reject_beats_a_passing_signal(tmp_path):
    out = _run(tmp_path, {
        "context": [_ctx()], "diagnose": [BUG_DIAG], "propose": [SPEC_COVERAGE],
        "implement": [IMPL_OK], "measure": [COV_PASS],
        "integrity": [{"accept": False, "reason": "lowered MIN_GAMES"}], "dispose:revert": [REVERTED],
        "ledger": [{"appended": 1}],
    }, {"triggers": ["model_coverage"]})
    assert out["result"]["attempts"][0]["outcome"] == "reverted"
    assert "integrity: lowered MIN_GAMES" in out["prompts"]["ledger"]


def test_value_audit_path_routes_to_model_specialist(tmp_path):
    out = _run(tmp_path, {
        "context": [_ctx(audit=AUDIT_GAP, triggers={"findings": []})],
        "diagnose": [{"cause": "model_gap", "subsystem": "model_stack", "confidence": "high", "evidence": "eff drags"}],
        "propose:model": [{"sector": "nba", "kind": "reweight", "params": "eff 0.30→0.35", "novel": True,
                           "files_to_change": ["evmax/agents/models/ensemble_agent.py"]}],
        "implement": [{**IMPL_OK, "files_changed": ["evmax/agents/models/ensemble_agent.py"]}],
        "measure": [{"ran": True, "baseline_holdout_brier": 0.2100, "candidate_holdout_brier": 0.2070, "note": "wf"}],
        "integrity": [ACCEPT], "dispose:keep": [KEPT], "ledger": [{"appended": 1}],
    })
    res = out["result"]
    assert res["decision"] == "kept" and res["trigger"] == "value_audit" and res["specialist"] == "model"
    assert res["holdout_delta"] == pytest.approx(0.003)


# ---- review regressions (2026-12-08 change-validator) ------------------------------

def test_cooled_lanes_do_not_take_diagnosis_slots(tmp_path):
    lanes = [_tf("model_coverage", f"s{i}", model=f"m{i}") for i in range(1, 8)]
    ledger = [_ledger("model_coverage", f"s{i}", "diagnosed-no-fix", "2026-12-05", 1.0, model=f"m{i}") for i in range(1, 7)]
    out = _run(tmp_path, {"context": [_ctx(triggers={"findings": lanes}, ledger=ledger)]},
               {"dry_run": True, "triggers": ["model_coverage"]})
    res = out["result"]
    assert [f["sector"] for f in res["queue"]] == ["s7"]
    assert len(res["cooled"]) == 6


def test_ship_failure_after_gates_stops_the_run(tmp_path):
    two = {"findings": [_tf("model_coverage", "ncaab"), _tf("close_capture", "ncaaf")]}
    out = _run(tmp_path, {
        "context": [_ctx(triggers=two)], "diagnose": [BUG_DIAG],
        "propose:data:model_coverage": [SPEC_COVERAGE],
        "propose:data:close_capture": [{**SPEC_COVERAGE, "sector": "ncaaf", "kind": "data_fix"}],
        "implement": [IMPL_OK], "measure": [COV_PASS, {"ran": True, "coverage_before": 0.6, "coverage_after": 0.9,
                                                       "newly_priced_n": 6, "rule_violations": 0, "note": "x"}],
        "integrity": [ACCEPT], "dispose:keep": [None, KEPT], "ledger": [{"appended": 1}],
    }, {"triggers": ["model_coverage", "close_capture"]})
    res = out["result"]
    assert res["decision"] == "ship_failed" and res["worktree_left"] == WT
    labels = [c["label"] for c in out["calls"]]
    assert "implement:close_capture:ncaaf#2" not in labels           # no second design, so no second PR
    assert not any(lbl.startswith("dispose:revert") for lbl in labels)   # the worktree is left for a person
    assert '"decision":"ship-failed"' in out["prompts"]["ledger"]


def test_agent_error_mid_attempt_keeps_the_ledger(tmp_path):
    two = {"findings": [_tf("model_coverage", "ncaab"), _tf("close_capture", "ncaaf")]}
    out = _run(tmp_path, {
        "context": [_ctx(triggers=two)],
        "diagnose:model_coverage": [BUG_DIAG],
        "diagnose:close_capture": [{**BUG_DIAG, "cause": "by_design"}],
        "propose": [SPEC_COVERAGE], "implement": [{"__throw__": "agent crashed"}],
        "ledger": [{"appended": 1}],
    }, {"triggers": ["model_coverage", "close_capture"]})
    res = out["result"]
    assert res["decision"] == "no_validated_change"
    assert {a["outcome"] for a in res["attempts"]} == {"not_fixable", "blocked"}
    ledger_calls = [c for c in out["calls"] if c["label"] == "ledger"]
    assert len(ledger_calls) == 2                                     # diagnoses first, then the attempt
    assert '"decision":"blocked"' in out["prompts"]["ledger"]
    assert any("agent error" in m for m in out["logs"])


def test_ci_fix_touching_a_denied_file_is_flagged(tmp_path):
    out = _run(tmp_path, {
        "context": [_ctx()], "diagnose": [BUG_DIAG], "propose": [SPEC_COVERAGE],
        "implement": [IMPL_OK], "measure": [COV_PASS], "integrity": [ACCEPT],
        "dispose:keep": [{**KEPT, "fix_files": ["data/model_config.json"]}], "ledger": [{"appended": 1}],
    }, {"triggers": ["model_coverage"]})
    res = out["result"]
    assert res["decision"] == "kept" and res["ci_fix_violation"] == ["data/model_config.json"]
    assert "CI FIX TOUCHED data/model_config.json" in out["prompts"]["ledger"]
    assert "never data/categories.yaml" in out["prompts"]["dispose:keep:model_coverage:ncaab#1"]
