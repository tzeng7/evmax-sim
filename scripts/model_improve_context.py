#!/usr/bin/env python3
"""Context pack for the model-improve Workflow graph (`.claude/workflows/model-improve.js`).

WHY THIS EXISTS
---------------
The graph used to spend two LLM agents re-typing JSON: one ran
`evmax cleanup value-audit --json` and mapped it onto the graph's finding shape, the
other copied `evmax cleanup improve-triggers --json`. A transcription is a place for
a dropped or re-judged finding, and both agents started cold, so every downstream
agent re-discovered the same facts (today's date, the ledger, a sector's models and
state stamps). This script does the deterministic part once and prints ONE JSON
object; the graph's Observe agent only runs it and returns it.

Read-only: it queries predictions.db through the normal read paths and reads the
gitignored ledger. It writes nothing unless ``--out`` is given (a scratch path).

Output shape (all keys always present)::

    {
      "today": "YYYY-MM-DD",
      "head": "<short sha of HEAD>",
      "audit_findings": [ {sector, market_type, gap_type, z_score, calib_bias,
                           n_clean, actionable, evidence} ],
      "trigger_findings": [ ...improve_triggers findings, unchanged... ],
      "triggers_ran": [...], "triggers_failed": {...},
      "ledger": [ recent model-improve ledger rows ],
      "sectors": { sector: {mode, models, market_types, shadow_market_types,
                            disabled_market_types, state_files: [...] } },
      "errors": { stage: message }
    }
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / ".claude" / "improvement-ledger.jsonl"
STATE_DIR = REPO / "data" / "models"
LEDGER_DAYS = 90
# Top-level keys that date a model state (the staleness guards read these).
STATE_STAMP_KEYS = ("last_updated", "fetched_at", "seeded_at", "source_season",
                    "season", "seasons_used", "schema_version", "prior_season")


def audit_findings(audit: list[dict]) -> list[dict]:
    """Map `value_audit.compute_value_audit` rows onto the graph's finding shape.

    ``actionable`` and ``gap_type`` come from the audit's own ``verdict`` (its
    rule: z <= -1.64 vs entry-sharp, or a consistent calibration bias). Nothing
    is re-judged here.
    """
    out = []
    for a in audit or []:
        verdict = a.get("verdict") or {}
        edge = a.get("edge_vs_sharp") or {}
        calib = a.get("calibration") or {}
        z = edge.get("z")
        out.append({
            "sector": a.get("sector"),
            "market_type": None,
            "gap_type": verdict.get("tag", "none"),
            "z_score": float(z) if isinstance(z, (int, float)) else None,
            "calib_bias": verdict.get("tag") == "calibration_bias",
            "n_clean": int(a.get("n") or 0),
            "actionable": bool(verdict.get("actionable")),
            "evidence": (f"{verdict.get('reason', '')} "
                         f"[n={a.get('n')}, ECE {calib.get('ece_pp', 0.0):.1f}pp, "
                         f"signed bias {calib.get('signed_bias_pp', 0.0):+.2f}pp]").strip(),
        })
    return out


def ledger_rows(path: Path, today: date, days: int = LEDGER_DAYS) -> list[dict]:
    """Recent model-improve rows of the ledger. Unparseable lines are skipped."""
    if not path.exists():
        return []
    since = (today - timedelta(days=days)).isoformat()
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        if not str(row.get("loop", "")).startswith("model-improve"):
            continue
        if str(row.get("ts", "")) < since:
            continue
        rows.append(row)
    return rows


def state_file_stamps(paths: list[Path]) -> list[dict]:
    """File name + the top-level keys that date each state file."""
    out = []
    for p in sorted(paths):
        entry: dict = {"file": str(p.relative_to(REPO))}
        try:
            data = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError) as e:
            entry["error"] = str(e)[:120]
            out.append(entry)
            continue
        if isinstance(data, dict):
            for k in STATE_STAMP_KEYS:
                if k in data:
                    v = data[k]
                    entry[k] = v if not isinstance(v, (list, dict)) or len(json.dumps(v)) < 120 else "…"
            entry["top_keys"] = sorted(data.keys())[:12]
        out.append(entry)
    return out


def _state_stem(p: Path) -> str:
    """``ncaab_efficiency_state.json`` → ``ncaab_efficiency``."""
    return p.name[: -len("_state.json")]


def sector_context(sector: str) -> dict:
    """Registry facts + state-file stamps for one sector (a hint, not a verdict)."""
    from evmax.categories import get_category

    cat = get_category(sector)
    models = [m for m in cat.models if m != "sharp"]
    names = {sector, *models}
    files = [p for p in STATE_DIR.glob("*_state.json")
             if _state_stem(p) in names or _state_stem(p).startswith(f"{sector}_")]
    return {
        "mode": str(getattr(cat.mode, "value", cat.mode)),
        "models": models,
        "market_types": [str(getattr(m, "value", m)) for m in cat.market_types],
        "shadow_market_types": list(cat.shadow_market_types),
        "disabled_market_types": list(cat.disabled_market_types),
        "state_files": state_file_stamps(files),
    }


def _head() -> str:
    cp = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                        capture_output=True, text=True, check=False)
    return cp.stdout.strip()


def build_context(weeks: int = 12, today: date | None = None) -> dict:
    today = today or date.today()
    ctx: dict = {
        "today": today.isoformat(),
        "head": _head(),
        "audit_findings": [],
        "trigger_findings": [],
        "triggers_ran": [],
        "triggers_failed": {},
        "ledger": ledger_rows(LEDGER, today),
        "sectors": {},
        "errors": {},
    }
    try:
        from evmax.agents.cleanup.value_audit import compute_value_audit
        ctx["audit_findings"] = audit_findings(compute_value_audit(weeks=weeks))
    except Exception as e:  # noqa: BLE001 — one failed source must not hide the other
        ctx["errors"]["value_audit"] = str(e)
    try:
        from evmax.agents.cleanup.improve_triggers import compute_improve_triggers
        trig = compute_improve_triggers()
        ctx["trigger_findings"] = [
            {k: v for k, v in f.items() if k != "details"} for f in trig["findings"]
        ]
        ctx["triggers_ran"] = trig["ran"]
        ctx["triggers_failed"] = trig["failed"]
    except Exception as e:  # noqa: BLE001
        ctx["errors"]["improve_triggers"] = str(e)

    sectors = {f["sector"] for f in ctx["audit_findings"] if f.get("actionable")}
    sectors |= {f["sector"] for f in ctx["trigger_findings"] if f.get("fires")}
    for s in sorted(x for x in sectors if x):
        try:
            ctx["sectors"][s] = sector_context(s)
        except Exception as e:  # noqa: BLE001 — unknown sector key, bad state file …
            ctx["errors"][f"sector:{s}"] = str(e)
    return ctx


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--weeks", type=int, default=12, help="value-audit look-back (default 12)")
    p.add_argument("--out", type=Path, default=None, help="also write the JSON here")
    args = p.parse_args(argv)
    ctx = build_context(weeks=args.weeks)
    text = json.dumps(ctx, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
