"""Tests for the model-information report (evmax/agents/cleanup/model_information.py),
the archived per-game model forecasts it reads (archiver.archive_model_forecasts)
and the models' own probability on BlendedPrediction."""

from __future__ import annotations

import json
import math
import random
import sqlite3

import pytest

from evmax.agents.base import AgentRequest
from evmax.agents.cleanup import model_information as mi
from evmax.agents.models.base import ModelAgent, ModelAgentPrediction
from evmax.agents.models.ensemble_agent import BlendedPrediction, EnsembleModelAgent
from evmax.models.market import MarketSource, MarketType, PredictionMarket
from evmax.models.odds import SharpBook, SharpOdds


# ── synthetic data ───────────────────────────────────────────────────────────

def _synthetic(n: int, b_true: float, move: float = 0.0, seed: int = 7) -> list[mi.GameObs]:
    """Games where the truth is logit(ref) + b_true·d and the close moves by move·d."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        ref = rng.uniform(0.2, 0.8)
        d = rng.gauss(0.0, 0.4)
        model = mi.sigmoid(mi.logit(ref) + d)
        p_true = mi.sigmoid(mi.logit(ref) + b_true * d)
        close = mi.sigmoid(mi.logit(ref) + move * d + rng.gauss(0.0, 0.05))
        y = 1 if rng.random() < p_true else 0
        day = f"2026-{10 + (i // 3000):02d}-{1 + (i % 28):02d}"
        out.append(mi.GameObs("nba", f"nba::{day}::g{i}_vs_h{i}", day, model, ref, close, y))
    return out


class TestOutcomeCoefficient:
    def test_recovers_true_weight(self):
        obs = _synthetic(20000, b_true=0.5)
        fit = mi.fit_outcome_coef([(mi.logit(o.ref_prob), mi.disagreement(o), o.outcome, o.game_date)
                                   for o in obs])
        assert fit.b == pytest.approx(0.5, abs=0.08)
        assert fit.t > 5

    def test_noise_model_has_no_weight(self):
        obs = _synthetic(20000, b_true=0.0)
        fit = mi.fit_outcome_coef([(mi.logit(o.ref_prob), mi.disagreement(o), o.outcome, o.game_date)
                                   for o in obs])
        assert abs(fit.b) < 0.08
        assert abs(fit.t) < 3

    def test_zero_disagreement_is_undefined(self):
        fit = mi.fit_outcome_coef([(0.0, 0.0, 1, "d1"), (0.0, 0.0, 0, "d2")])
        assert fit.b is None

    def test_orientation_invariant(self):
        obs = _synthetic(3000, b_true=0.4)
        flipped = [mi.GameObs(o.sector, o.event_id, o.game_date, 1 - o.model_prob, 1 - o.ref_prob,
                              1 - o.close_prob, 1 - o.outcome) for o in obs]
        a = mi.build_report(obs, "nba", "m", "t")
        b = mi.build_report(flipped, "nba", "m", "t")
        assert a.outcome_vs_ref.b == pytest.approx(b.outcome_vs_ref.b, abs=1e-6)
        assert a.line_move.a == pytest.approx(b.line_move.a, abs=1e-6)


class TestOutOfSample:
    def test_informative_model_beats_reference(self):
        obs = _synthetic(20000, b_true=0.5)
        oos = mi.oos_brier(obs)
        assert oos.brier_delta_per_1000 < 0
        assert oos.z <= mi.OOS_Z_MAX
        assert oos.mean_b == pytest.approx(0.5, abs=0.15)

    def test_noise_model_does_not(self):
        obs = _synthetic(20000, b_true=0.0)
        oos = mi.oos_brier(obs)
        assert oos.z is None or oos.z > mi.OOS_Z_MAX

    def test_first_block_never_scored(self):
        obs = _synthetic(500, b_true=0.3)
        oos = mi.oos_brier(obs, k=5)
        assert 0 < oos.n_games < 500


class TestLineMove:
    def test_recovers_move_toward_model(self):
        obs = _synthetic(5000, b_true=0.0, move=0.3)
        fit = mi.fit_line_move(obs)
        assert fit.a == pytest.approx(0.3, abs=0.02)
        assert fit.t > 10

    def test_games_without_close_are_skipped(self):
        obs = [mi.GameObs("nba", "e", "2026-10-01", 0.6, 0.5, None, 1)]
        assert mi.fit_line_move(obs).n_games == 0


class TestVerdicts:
    def test_information_sets_weight(self):
        r = mi.build_report(_synthetic(20000, b_true=0.5), "nba", "m", "t")
        assert r.outcome_verdict == "INFORMATION"
        assert r.recommended_model_weight == pytest.approx(0.5, abs=0.08)

    def test_noise_gets_zero_weight(self):
        r = mi.build_report(_synthetic(20000, b_true=0.0), "nba", "m", "t")
        assert r.outcome_verdict in ("NO_INFORMATION", "HARMFUL")
        assert r.recommended_model_weight == 0.0

    def test_harmful(self):
        r = mi.build_report(_synthetic(20000, b_true=-0.5), "nba", "m", "t")
        assert r.outcome_verdict == "HARMFUL"
        assert r.recommended_model_weight == 0.0

    def test_underpowered(self):
        r = mi.build_report(_synthetic(50, b_true=0.5), "nba", "m", "t")
        assert r.outcome_verdict == "UNDERPOWERED"
        assert r.line_verdict == "UNDERPOWERED"

    def test_line_verdicts(self):
        assert mi.build_report(_synthetic(5000, 0.0, move=0.3), "nba", "m", "t").line_verdict == "CLV_SHAPED"
        assert mi.build_report(_synthetic(5000, 0.0, move=-0.3), "nba", "m", "t").line_verdict == "AGAINST"
        assert mi.build_report(_synthetic(5000, 0.0, move=0.0), "nba", "m", "t").line_verdict == "NO_SIGNAL"


# ── archive fixtures ─────────────────────────────────────────────────────────

_SHARP_DDL = """CREATE TABLE archived_sharp_odds (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, fetched_at TEXT, sector TEXT,
    event_id TEXT, book TEXT, outcome_a_label TEXT, outcome_b_label TEXT,
    outcome_a_decimal REAL, outcome_b_decimal REAL, true_prob_a REAL, true_prob_b REAL,
    margin REAL, spread_line REAL, event_date TEXT, total_line REAL, prop_player_name TEXT)"""


def _sharp(conn, eid, fetched, pa, start="2026-11-02T00:00:00+00:00", book="pinnacle",
           spread=None, total=None, prop=None, la="Phoenix Suns", lb="Denver Nuggets"):
    conn.execute(
        "INSERT INTO archived_sharp_odds (session_id, fetched_at, sector, event_id, book,"
        " outcome_a_label, outcome_b_label, outcome_a_decimal, outcome_b_decimal, true_prob_a,"
        " true_prob_b, margin, spread_line, event_date, total_line, prop_player_name)"
        " VALUES (?,?,?,?,?,?,?,2,2,?,?,0.03,?,?,?,?)",
        (fetched, fetched, eid.split("::")[0], eid, book, la, lb, pa, 1 - pa, spread, start, total, prop))


@pytest.fixture
def archive():
    conn = sqlite3.connect(":memory:")
    conn.execute(_SHARP_DDL)
    from evmax.archiver import SCHEMA
    ddl = SCHEMA[SCHEMA.index("CREATE TABLE IF NOT EXISTS archived_model_forecasts"):]
    conn.executescript(ddl)
    eid = "nba::2026-11-01::suns_vs_nuggets"
    _sharp(conn, eid, "2026-11-01T02:00:00+00:00", 0.40)   # opener
    _sharp(conn, eid, "2026-11-01T12:00:00+00:00", 0.42)
    _sharp(conn, eid, "2026-11-01T23:30:00+00:00", 0.45)   # close
    _sharp(conn, eid, "2026-11-02T00:30:00+00:00", 0.90)   # in-play: dropped
    _sharp(conn, eid + "::spread", "2026-11-01T03:00:00+00:00", 0.50, spread=-3.5)
    _sharp(conn, eid, "2026-11-01T03:00:00+00:00", 0.50, book="pinnacle_derived")
    return conn


class TestPinnacleGames:
    def test_opener_close_and_prestart_only(self, archive):
        games = mi.load_pinnacle_games(archive, "nba", "2026-10-01")
        assert list(games) == ["nba::2026-11-01::suns_vs_nuggets"]
        g = games["nba::2026-11-01::suns_vs_nuggets"]
        assert g.opener == 0.40
        assert g.close == 0.45
        assert (g.team_a, g.team_b) == ("suns", "nuggets")

    def test_at_returns_last_snapshot_before(self, archive):
        g = mi.load_pinnacle_games(archive, "nba", "2026-10-01")["nba::2026-11-01::suns_vs_nuggets"]
        assert g.at(mi._parse_ts("2026-11-01T13:00:00+00:00")) == 0.42
        assert g.at(mi._parse_ts("2026-11-01T01:00:00+00:00")) is None

    def test_window(self, archive):
        assert mi.load_pinnacle_games(archive, "nba", "2026-11-02") == {}
        assert mi.load_pinnacle_games(archive, "nba", "2026-10-01", "2026-10-31") == {}


class TestHarnessJoin:
    def test_orients_on_outcome_a(self, archive):
        games = mi.load_pinnacle_games(archive, "nba", "2026-10-01")
        # Nuggets at home, home side = outcome b.
        recs = [{"date": "2026-11-01", "home": "nuggets", "away": "suns", "p_home": 0.7, "home_won": 0}]
        obs, unmatched = mi.match_harness_records(recs, games, "nba")
        assert unmatched == 0
        assert obs[0].model_prob == pytest.approx(0.3)
        assert obs[0].outcome == 1
        assert obs[0].ref_prob == 0.40 and obs[0].close_prob == 0.45

    def test_plus_one_day_and_unmatched(self, archive):
        games = mi.load_pinnacle_games(archive, "nba", "2026-10-01")
        recs = [
            {"date": "2026-10-31", "home": "suns", "away": "nuggets", "p_home": 0.5, "home_won": 1},
            {"date": "2026-11-01", "home": "lakers", "away": "suns", "p_home": 0.5, "home_won": 1},
        ]
        obs, unmatched = mi.match_harness_records(recs, games, "nba")
        assert len(obs) == 1 and unmatched == 1

    def test_nba_stack_records(self, tmp_path):
        p = tmp_path / "r.json"
        p.write_text(json.dumps([
            {"date": "2026-11-01", "home": "a", "away": "b", "home_won": 1, "regular_season": True,
             "probs": {"elo": 0.6}, "blends": {"live_full": 0.55}},
            {"date": "2026-11-02", "home": "a", "away": "b", "home_won": 1, "regular_season": False,
             "probs": {"elo": 0.6}, "blends": {"live_full": 0.55}},
        ]))
        assert mi.nba_stack_records(p, "elo")[0]["p_home"] == 0.6
        recs = mi.nba_stack_records(p, "live_full")
        assert len(recs) == 1 and recs[0]["p_home"] == 0.55


class TestLiveForecasts:
    def _fc(self, conn, fetched, sharp_a, model_a, per_model=None, book="pinnacle"):
        conn.execute(
            "INSERT INTO archived_model_forecasts (session_id, fetched_at, sector, event_id, book,"
            " sharp_prob_a, model_prob_a, per_model) VALUES (?,?,?,?,?,?,?,?)",
            (fetched, fetched, "nba", "nba::2026-11-01::suns_vs_nuggets", book, sharp_a, model_a,
             json.dumps(per_model) if per_model else None))

    def test_first_last_and_post_start(self, archive):
        self._fc(archive, "2026-11-01T05:00:00+00:00", 0.41, 0.50, {"elo": [0.55, 0.8]})
        self._fc(archive, "2026-11-01T20:00:00+00:00", 0.44, 0.52, {"elo": [0.57, 0.8]})
        self._fc(archive, "2026-11-02T01:00:00+00:00", 0.80, 0.90)          # after start
        self._fc(archive, "2026-11-01T06:00:00+00:00", 0.40, 0.60, book="evmax_model")
        first = mi.load_live_forecasts(archive, "nba", "2026-10-01", at="first")
        last = mi.load_live_forecasts(archive, "nba", "2026-10-01", at="last")
        assert [(p, ref) for _, p, ref, _ in first] == [(0.50, 0.41)]
        assert [(p, ref) for _, p, ref, _ in last] == [(0.52, 0.44)]
        elo = mi.load_live_forecasts(archive, "nba", "2026-10-01", model="elo")
        assert elo[0][1] == 0.55
        assert mi.load_live_forecasts(archive, "nba", "2026-10-01", model="form") == []

    def test_live_observations_attach_close_and_outcome(self, archive):
        self._fc(archive, "2026-11-01T05:00:00+00:00", 0.41, 0.50)
        fc = mi.load_live_forecasts(archive, "nba", "2026-10-01")
        obs = mi.live_observations(fc, {"nba::2026-11-01::suns_vs_nuggets": 1}, "nba")
        assert obs[0].close_prob == 0.45 and obs[0].outcome == 1


class TestEspnOutcomes:
    def test_uses_resolver_and_caches(self, archive, tmp_path, monkeypatch):
        from evmax.agents.cleanup import resolver

        calls = []

        async def fake_scores(sector, d, cache=None):
            calls.append(d.isoformat())
            return [{"game_date": "2026-11-01"}]

        monkeypatch.setattr(resolver, "fetch_completed_scores", fake_scores)
        monkeypatch.setattr(resolver, "_match_espn", lambda pred, scores: 1 if scores else None)
        games = list(mi.load_pinnacle_games(archive, "nba", "2026-10-01").values())
        cache = tmp_path / "nba.json"
        out = mi.resolve_outcomes_espn("nba", games, cache)
        assert out == {"nba::2026-11-01::suns_vs_nuggets": 1}
        n_calls = len(calls)
        assert mi.resolve_outcomes_espn("nba", games, cache) == out
        assert len(calls) == n_calls   # second run served from the cache


# ── archiver ─────────────────────────────────────────────────────────────────

def _sharp_odds(event_id: str, pa: float = 0.55) -> SharpOdds:
    return SharpOdds(
        event_id=event_id, book=SharpBook.pinnacle, sector="nba",
        market_type=MarketType.moneyline, outcome_a_label="Suns", outcome_b_label="Nuggets",
        outcome_a_decimal=1 / pa, outcome_b_decimal=1 / (1 - pa),
        true_prob_a=pa, true_prob_b=1 - pa, margin=0.03,
    )


def _pred(name: str, pa: float) -> ModelAgentPrediction:
    return ModelAgentPrediction(event_id="x", model_name=name, true_prob_a=pa, true_prob_b=1 - pa,
                                true_prob_draw=None, confidence=0.8, weight=1.0, sample_size=10)


class TestArchiveModelForecasts:
    def test_writes_game_level_rows_only(self, tmp_path, monkeypatch):
        from evmax import archiver

        monkeypatch.setattr("evmax.archiver.DB_PATH", tmp_path / "archive.db")
        ml = "nba::2026-11-01::suns_vs_nuggets"
        blends = {
            ml: BlendedPrediction(ml, 0.56, 0.44, None, 0.8, "elo+sharp", {"elo": _pred("elo", 0.6)},
                                  effective_sharp_weight=0.85, model_prob_a=0.6, model_prob_b=0.4),
            ml + "::spread": BlendedPrediction(ml + "::spread", 0.5, 0.5, None, 0.8, "sharp", {}),
            "nba::2026-11-01::lakers_vs_kings": BlendedPrediction(
                "nba::2026-11-01::lakers_vs_kings", 0.5, 0.5, None, 0.5, "sharp", {}),
        }
        n = archiver.DataArchiver().archive_model_forecasts("s1", "nba", blends, [_sharp_odds(ml)])
        assert n == 2
        conn = sqlite3.connect(tmp_path / "archive.db")
        rows = conn.execute(
            "SELECT event_id, book, sharp_prob_a, model_prob_a, per_model FROM archived_model_forecasts"
            " ORDER BY event_id").fetchall()
        assert rows[1][0] == ml and rows[1][1] == "pinnacle" and rows[1][2] == 0.55
        assert rows[1][3] == 0.6 and json.loads(rows[1][4]) == {"elo": [0.6, 0.8]}
        # A game with no sharp record and no model keeps NULLs (coverage count).
        assert rows[0][1] is None and rows[0][3] is None
        # Idempotent per (session, event).
        assert archiver.DataArchiver().archive_model_forecasts("s1", "nba", blends, []) == 2
        assert conn.execute("SELECT COUNT(*) FROM archived_model_forecasts").fetchone()[0] == 2

    def test_empty(self, tmp_path, monkeypatch):
        from evmax import archiver

        monkeypatch.setattr("evmax.archiver.DB_PATH", tmp_path / "archive.db")
        assert archiver.DataArchiver().archive_model_forecasts("s1", "nba", {}, []) == 0


# ── ensemble: the models' own probability ───────────────────────────────────

def _stub(name_: str, pa: float, conf: float = 0.8):
    class _Stub(ModelAgent):
        name = name_
        weight = 1.0

        def load_state(self) -> None:
            self._state = {}

        def save_state(self) -> None:
            pass

        async def update(self, *args, **kwargs):
            return None

        async def predict_pair(self, market, sharp_odds):
            return ModelAgentPrediction(event_id=sharp_odds.event_id, model_name=self.name,
                                        true_prob_a=pa, true_prob_b=1 - pa, true_prob_draw=None,
                                        confidence=conf, weight=1.0, sample_size=10)

    return _Stub()


def _market() -> PredictionMarket:
    return PredictionMarket(id="m", source=MarketSource.kalshi, sector="nba",
                            market_type=MarketType.moneyline, title="A vs B", yes_price=0.5,
                            no_price=0.5, team_home="suns", team_away="nuggets")


@pytest.mark.asyncio
async def test_blend_exposes_model_side_before_sharp(tmp_path, monkeypatch):
    monkeypatch.setattr("evmax.agents.models.base.STATE_DIR", tmp_path)
    ens = EnsembleModelAgent(models=[_stub("elo", 0.60), _stub("form", 0.70)], sharp_weight=0.85)
    eid = "nba::2026-11-01::suns_vs_nuggets"
    resp = await ens(AgentRequest(sector="nba", params={
        "pairs": [{"market": _market(), "sharp": _sharp_odds(eid, 0.55)}], "sharp_weight": 0.85}))
    blend = resp.data[eid]
    expected = ens._apply_sector_calibration("nba", 0.65, 0.35, None)[0]
    assert blend.model_prob_a == pytest.approx(expected, abs=1e-4)
    assert blend.model_prob_b == pytest.approx(1 - expected, abs=1e-4)
    # The final probability is pulled toward sharp, the model side is not.
    assert abs(blend.true_prob_a - 0.55) < abs(blend.model_prob_a - 0.55)


@pytest.mark.asyncio
async def test_sharp_only_blend_has_no_model_side(tmp_path, monkeypatch):
    monkeypatch.setattr("evmax.agents.models.base.STATE_DIR", tmp_path)
    ens = EnsembleModelAgent(models=[_stub("elo", 0.60, conf=0.3)], sharp_weight=0.85)
    eid = "nba::2026-11-01::suns_vs_nuggets"
    resp = await ens(AgentRequest(sector="nba", params={
        "pairs": [{"market": _market(), "sharp": _sharp_odds(eid)}], "sharp_weight": 0.85}))
    assert resp.data[eid].model_prob_a is None


def test_logit_sigmoid_roundtrip():
    for p in (0.01, 0.3, 0.5, 0.9):
        assert mi.sigmoid(mi.logit(p)) == pytest.approx(p)
    assert math.isfinite(mi.logit(0.0)) and math.isfinite(mi.logit(1.0))


def test_nfl_efficiency_records_blend(tmp_path):
    p = tmp_path / "nfl.json"
    p.write_text(json.dumps([
        {"game_date": "2026-09-10", "home": "chiefs", "away": "ravens", "home_won": True,
         "elo": 0.6, "form": 0.5, "nfl_efficiency": None, "nfl_qb_elo_depth": 0.7},
    ]))
    rec = mi.nfl_efficiency_records(p, "blend")[0]
    # elo .20, form .30, qb_elo_depth .25 renormalized over .75 (efficiency absent).
    assert rec["p_home"] == pytest.approx((0.2 * 0.6 + 0.3 * 0.5 + 0.25 * 0.7) / 0.75)
    assert rec["home_won"] == 1
    assert mi.nfl_efficiency_records(p, "nfl_efficiency")[0]["p_home"] is None
