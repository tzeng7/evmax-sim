"""Per-sector model-information report: does each model's disagreement with
Pinnacle carry information Pinnacle lacks? See
evmax/agents/cleanup/model_information.py for the tests and the pre-registered
verdicts. Read-only against the databases.

Sources:
  live     archived_model_forecasts (written by every scan from 2026-12-11):
           the models' own probability per game, with the same scan's
           Pinnacle price as the reference. Outcomes from ESPN through the
           production resolver (cached under data/cache/model_information/).
  harness  a walk-forward dump; reference = Pinnacle's opener.
           --format nba_stack reads scripts/backtest_nba_stack.py results;
           --format nfl_efficiency reads backtest_nfl_efficiency.py --dump-preds;
           --format generic reads a JSON list of
           {date, home, away, p_home, home_won}.

Examples:
  python scripts/model_information_report.py live -s nba,ncaab,ncaaf,nfl,nhl --since 2026-12-11
  python scripts/model_information_report.py live -s nba --model efficiency
  python scripts/model_information_report.py harness -s nba \\
      --forecasts data/backtest/nba_stack/results_2627_every3.json --format nba_stack \\
      --model elo,efficiency,possession_sim,shot_quality,matchup,form,live_full
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from evmax.agents.cleanup import model_information as mi  # noqa: E402


def _ro(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise SystemExit(f"database not found: {path}")
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _f(x, fmt="{:+.3f}"):
    return "—" if x is None else fmt.format(x)


def print_reports(reports: list[mi.SectorReport]) -> None:
    print(f"\n{'sector':8}{'model':16}{'games':>6}{'w/ out':>7}  "
          f"{'b (vs ref) [t]':>17}{'OOS ΔBrier/1k [z]':>20}{'b (vs close) [t]':>19}"
          f"{'line move a [t]':>18}{'|gap| pp':>9}  outcome / line verdict   weight")
    for r in reports:
        o, c, s, lm = r.outcome_vs_ref, r.outcome_vs_close, r.oos_vs_ref, r.line_move
        print(
            f"{r.sector:8}{r.model:16}{r.n_games:>6}{r.n_with_outcome:>7}  "
            f"{_f(o.b):>8} [{_f(o.t, '{:+.1f}'):>5}] "
            f"{_f(s.brier_delta_per_1000, '{:+.2f}'):>10} [{_f(s.z, '{:+.1f}'):>5}] "
            f"{_f(c.b):>9} [{_f(c.t, '{:+.1f}'):>5}] "
            f"{_f(lm.a):>9} [{_f(lm.t, '{:+.1f}'):>5}]"
            f"{_f(lm.mean_abs_disagreement_pp, '{:.1f}'):>9}  "
            f"{r.outcome_verdict} / {r.line_verdict}   {r.recommended_model_weight:.2f}"
        )
    print("\nb = the model's weight in logit space that best predicts results given Pinnacle's price"
          "\n    (0 = noise, use Pinnacle). 'vs ref' = Pinnacle at the forecast moment; 'vs close' ="
          "\n    Pinnacle's last pre-start price. a > 0 = Pinnacle later moved toward the model."
          "\nOOS ΔBrier = the b-weighted blend minus Pinnacle, b fitted on earlier dates only"
          " (< 0 = better).")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["live", "harness"])
    ap.add_argument("-s", "--sectors", required=True, help="comma list")
    ap.add_argument("--model", default=None,
                    help="comma list; live default 'blend', harness nba_stack default 'live_full'")
    ap.add_argument("--since", default="2026-10-01")
    ap.add_argument("--until", default=None)
    ap.add_argument("--at", choices=["first", "last"], default="first",
                    help="live: use each game's first (default) or last pre-start forecast")
    ap.add_argument("--forecasts", type=Path, help="harness: results file")
    ap.add_argument("--format", choices=["nba_stack", "nfl_efficiency", "generic"], default="generic")
    ap.add_argument("--archive-db", type=Path, default=_REPO / "data" / "archive.db")
    ap.add_argument("--outcome-cache", type=Path,
                    default=_REPO / "data" / "cache" / "model_information")
    ap.add_argument("--no-outcomes", action="store_true", help="live: skip ESPN (line-move test only)")
    ap.add_argument("--json", type=Path, help="write the reports as JSON")
    args = ap.parse_args()

    conn = _ro(args.archive_db)
    sectors = [s.strip() for s in args.sectors.split(",") if s.strip()]
    reports: list[mi.SectorReport] = []
    for sector in sectors:
        if args.source == "harness":
            if not args.forecasts:
                raise SystemExit("harness needs --forecasts")
            default_model = {"nba_stack": "live_full", "nfl_efficiency": "blend"}.get(args.format, "model")
            models = (args.model or default_model).split(",")
            games = mi.load_pinnacle_games(conn, sector, args.since, args.until)
            for model in models:
                if args.format == "nba_stack":
                    recs = mi.nba_stack_records(args.forecasts, model)
                elif args.format == "nfl_efficiency":
                    recs = mi.nfl_efficiency_records(args.forecasts, model)
                else:
                    recs = json.loads(args.forecasts.read_text())
                obs, unmatched = mi.match_harness_records(recs, games, sector)
                r = mi.build_report(obs, sector, model, f"harness:{args.forecasts.name}")
                r.notes.append(f"{unmatched} records had no Pinnacle game")
                reports.append(r)
        else:
            models = (args.model or "blend").split(",")
            for model in models:
                fc = mi.load_live_forecasts(conn, sector, args.since, args.until, model, args.at)
                outcomes = {} if args.no_outcomes else mi.resolve_outcomes_espn(
                    sector, [g for g, *_ in fc], args.outcome_cache / f"{sector}.json")
                obs = mi.live_observations(fc, outcomes, sector)
                reports.append(mi.build_report(obs, sector, model, "live"))
    print_reports(reports)
    for r in reports:
        for n in r.notes:
            print(f"  note [{r.sector}/{r.model}]: {n}")
    if args.json:
        args.json.write_text(json.dumps([r.as_dict() for r in reports], indent=2, default=str))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
