"""`evmax cleanup eval` — the CLI front end of evaluation.run_eval."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import evmax.agents.cleanup.db as cleanup_db
from evmax.agents.cleanup import evaluation as ev
from evmax.cli.commands.cleanup import app


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(cleanup_db, "DB_PATH", tmp_path / "predictions.db")
    with cleanup_db.get_connection() as conn:
        for i, (sector, outcome) in enumerate([("wnba", 1), ("wnba", 0), ("nba", 1)]):
            conn.execute(
                """INSERT INTO ev_predictions
                   (scan_date, market_id, event_id, sector, yes_team, market_type,
                    event_date, ev_pct, kelly_fraction, kalshi_yes_price, sharp_true_prob,
                    blended_true_prob, model_sources, mode, venue)
                   VALUES ('2026-10-01', ?, ?, ?, 't', 'moneyline', '2026-10-01', 0.1, 0.01,
                           0.5, 0.55, 0.6, 'elo+sharp', 'live', 'kalshi')""",
                (f"m{i}", f"{sector}-g{i}", sector),
            )
            conn.execute(
                "INSERT INTO ev_outcomes (market_id, event_id, event_date, sector, yes_team,"
                " outcome, resolved_at) VALUES (?, ?, '2026-10-01', ?, 't', ?, '2026-10-02')",
                (f"m{i}", f"{sector}-g{i}", sector, outcome),
            )
    return tmp_path


def _run(args):
    # Wide terminal so Rich does not truncate the 17-column summary table.
    return CliRunner().invoke(app, ["eval", *args], env={"COLUMNS": "250"})


def test_json_is_byte_identical_to_run_eval(db):
    r = _run(["-s", "wnba", "-m", "moneyline", "--population", "raw",
              "--max-staleness-h", "0", "--json"])
    assert r.exit_code == 0, r.output
    spec = ev.EvalSpec(sector="wnba", market_type="moneyline", population="raw",
                       max_staleness_h=0.0)
    assert r.output == ev.to_json(ev.run_eval(spec)) + "\n"


def test_dashboard_flags_are_accepted(db):
    # The dashboard Eval tab prints a copyable command with these flags.
    r = _run(["-s", "wnba", "-m", "moneyline", "--venue", "kalshi", "--mode", "live",
              "--since", "2026-09-01", "--until", "2026-12-31", "--population", "raw",
              "--max-staleness-h", "3", "--group-by", "sector,venue", "--json"])
    assert r.exit_code == 0, r.output
    spec = ev.EvalSpec(sector="wnba", market_type="moneyline", venue="kalshi", mode="live",
                       since="2026-09-01", until="2026-12-31", population="raw",
                       max_staleness_h=3.0, group_by=("sector", "venue"))
    assert r.output == ev.to_json(ev.run_eval(spec)) + "\n"


def test_table_shows_groups_and_funnel(db):
    r = _run(["--population", "raw", "--group-by", "sector", "--max-staleness-h", "0"])
    assert r.exit_code == 0, r.output
    assert "Funnel" in r.output
    assert "not_voided" in r.output
    assert "wnba" in r.output and "nba" in r.output
    assert "+0.0%" in r.output  # wnba: 1 win + 1 loss at 0.50 → 0% gross ROI


def test_empty_selection_explains_itself(db):
    r = _run(["-s", "nhl"])
    assert r.exit_code == 0, r.output
    assert "no rows match the spec" in r.output


@pytest.mark.parametrize("args", [["--population", "bogus"], ["--venue", "x"],
                                  ["--mode", "x"], ["--side", "x"],
                                  ["--group-by", "league"], ["--max-staleness-h", "-1"]])
def test_bad_spec_exits_2(db, args):
    r = _run(args)
    assert r.exit_code == 2
    assert "Invalid spec" in r.output


def test_eval_does_not_write(db):
    before = ev.run_eval(ev.EvalSpec())["db"]
    assert _run(["-s", "wnba"]).exit_code == 0
    assert ev.run_eval(ev.EvalSpec())["db"] == before


def test_tables_fit_a_normal_width_terminal(db):
    # A single 17-column table collapsed into "…" cells at 80-100 columns.
    r = CliRunner().invoke(app, ["eval", "--population", "raw", "--group-by", "sector",
                                 "--max-staleness-h", "0"], env={"COLUMNS": "100"})
    assert r.exit_code == 0, r.output
    for header in ("ROI gross", "ROI net", "Net CI95", "CLV net pp", "Gate(net)", "Placed ROI"):
        assert header in r.output


def test_novig_venue_is_accepted(db):
    r = _run(["--venue", "novig", "--json"])
    assert r.exit_code == 0, r.output
    assert r.output.strip() == ev.to_json(ev.run_eval(ev.EvalSpec(venue="novig")))
