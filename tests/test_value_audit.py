"""Tests for the per-sector model-blend value audit (evmax/agents/cleanup/value_audit.py).

The observer's whole job is to tell a REAL gap apart from noise, so the tests focus on
the statistics (paired diff sign + significance), the calibration-bias direction logic,
and the verdict classification — not just happy-path plumbing.
"""

from __future__ import annotations

from evmax.agents.cleanup import value_audit as va


def _row(out, sharp, blended, close=None, clv=None, mt="moneyline"):
    return {
        "outcome": out,
        "sharp_true_prob": sharp,
        "blended_true_prob": blended,
        "pinnacle_close_prob": close,
        "kalshi_clv_pct": clv,
        "market_type": mt,
        "sector": "test",
    }


class TestBrier:
    def test_brier_basic(self):
        rows = [_row(1, 0.5, 0.6), _row(0, 0.5, 0.4)]
        # model: (0.6-1)^2=0.16, (0.4-0)^2=0.16 -> 0.16
        assert abs(va._brier(rows, "blended_true_prob") - 0.16) < 1e-9

    def test_brier_skips_none(self):
        rows = [_row(1, 0.5, 0.6, close=0.55), _row(0, 0.5, 0.4, close=None)]
        # only first row has close
        assert abs(va._brier(rows, "pinnacle_close_prob") - (0.55 - 1) ** 2) < 1e-9

    def test_brier_all_none_returns_none(self):
        rows = [_row(1, 0.5, 0.6, close=None)]
        assert va._brier(rows, "pinnacle_close_prob") is None


class TestPairedDiff:
    def test_model_better_positive_mean(self):
        # model closer to outcome than sharp on every row -> mean diff > 0, varied -> z > 0
        rows = [_row(1, 0.5, 0.8), _row(0, 0.5, 0.3),
                _row(1, 0.6, 0.9), _row(0, 0.4, 0.2)] * 10
        st = va._paired_diff_stats(rows, "sharp_true_prob", "blended_true_prob")
        assert st["mean"] > 0
        assert st["z"] > 0

    def test_model_worse_negative_mean(self):
        # model farther from outcome than sharp on every row -> mean diff < 0, z < 0
        rows = [_row(1, 0.8, 0.5), _row(0, 0.3, 0.5),
                _row(1, 0.9, 0.6), _row(0, 0.2, 0.4)] * 10
        st = va._paired_diff_stats(rows, "sharp_true_prob", "blended_true_prob")
        assert st["mean"] < 0
        assert st["z"] < 0

    def test_identical_columns_zero_mean(self):
        rows = [_row(1, 0.6, 0.6), _row(0, 0.4, 0.4)] * 10
        st = va._paired_diff_stats(rows, "sharp_true_prob", "blended_true_prob")
        assert abs(st["mean"]) < 1e-12
        assert st["se"] == 0.0

    def test_needs_two_paired_rows(self):
        assert va._paired_diff_stats([_row(1, 0.5, 0.6)], "sharp_true_prob", "blended_true_prob") is None

    def test_only_uses_rows_with_both_present(self):
        rows = [_row(1, 0.5, 0.6, close=None)] * 5  # close missing -> can't pair vs close
        assert va._paired_diff_stats(rows, "pinnacle_close_prob", "blended_true_prob") is None


class TestClv:
    def test_clv_mean_and_fraction(self):
        rows = [_row(1, 0.5, 0.5, clv=2.0), _row(0, 0.5, 0.5, clv=-1.0),
                _row(1, 0.5, 0.5, clv=3.0), _row(0, 0.5, 0.5, clv=None)]
        st = va._clv_stats(rows)
        assert st["n"] == 3
        assert abs(st["mean_pp"] - (2.0 - 1.0 + 3.0) / 3) < 1e-9
        assert abs(st["frac_positive"] - 2 / 3) < 1e-9

    def test_clv_none_when_empty(self):
        assert va._clv_stats([_row(1, 0.5, 0.5, clv=None)]) is None


class TestCalibration:
    def test_overconfident_positive_bias(self):
        # predict 0.9 but only win half -> over-confident -> positive signed bias
        rows = [_row(1, 0.5, 0.9), _row(0, 0.5, 0.9)] * 25
        cal = va._calibration(rows)
        assert cal["signed_bias_pp"] > 0
        assert cal["consistent_direction"] is True

    def test_underconfident_negative_bias(self):
        rows = [_row(1, 0.5, 0.1), _row(1, 0.5, 0.1)] * 25  # predict 0.1, always win
        cal = va._calibration(rows)
        assert cal["signed_bias_pp"] < 0
        assert cal["consistent_direction"] is True

    def test_mixed_direction_not_consistent(self):
        # one bucket over-confident, another under-confident
        rows = ([_row(0, 0.5, 0.9)] * 10  # 0.9 bucket: predicted high, lost -> over
                + [_row(1, 0.5, 0.1)] * 10)  # 0.1 bucket: predicted low, won -> under
        cal = va._calibration(rows)
        assert cal["consistent_direction"] is False

    def test_ece_is_nonnegative_and_present(self):
        rows = [_row(1, 0.5, 0.9), _row(0, 0.5, 0.9)] * 25
        cal = va._calibration(rows)
        assert "ece_pp" in cal
        assert cal["ece_pp"] >= 0.0

    def test_ece_zero_when_perfectly_calibrated(self):
        # 0.5 bucket that hits exactly 50% -> zero calibration error
        rows = [_row(1, 0.5, 0.5), _row(0, 0.5, 0.5)] * 25
        cal = va._calibration(rows)
        assert cal["ece_pp"] < 1e-9

    def test_ece_does_not_cancel_when_signed_bias_does(self):
        # High-on-favorites + low-on-dogs cancels in signed_bias_pp but NOT in ECE.
        # 0.9 bucket predicted 0.9, hits 0.5 (over by 40pp); 0.1 bucket predicted 0.1,
        # hits 0.5 (under by 40pp). Equal populations -> signed ~0, ECE ~40pp.
        rows = ([_row(1, 0.5, 0.9), _row(0, 0.5, 0.9)] * 25
                + [_row(1, 0.5, 0.1), _row(0, 0.5, 0.1)] * 25)
        cal = va._calibration(rows)
        assert abs(cal["signed_bias_pp"]) < 1.0     # cancels
        assert cal["ece_pp"] > 30.0                 # does not cancel


class TestVerdict:
    def test_insufficient_below_min_n(self):
        v = va._verdict(None, {"signed_bias_pp": 0, "consistent_direction": False}, n=va.MIN_N - 1)
        assert v["tag"] == "insufficient"
        assert v["actionable"] is False

    def test_model_subtracts_flagged_actionable(self):
        edge = {"mean": -0.01, "se": 0.001, "z": -3.0, "ci_lo": -0.012, "ci_hi": -0.008, "n": 100}
        v = va._verdict(edge, {"signed_bias_pp": 0, "consistent_direction": False}, n=100)
        assert v["tag"] == "model_subtracts"
        assert v["actionable"] is True

    def test_calibration_bias_flagged(self):
        edge = {"mean": 0.0, "se": 0.001, "z": 0.1, "ci_lo": 0, "ci_hi": 0, "n": 100}
        cal = {"signed_bias_pp": va.CALIB_BIAS_PP + 1, "consistent_direction": True}
        v = va._verdict(edge, cal, n=100)
        assert v["tag"] == "calibration_bias"
        assert v["actionable"] is True

    def test_adds_value_not_actionable(self):
        edge = {"mean": 0.01, "se": 0.001, "z": 3.0, "ci_lo": 0.008, "ci_hi": 0.012, "n": 100}
        v = va._verdict(edge, {"signed_bias_pp": 0, "consistent_direction": False}, n=100)
        assert v["tag"] == "adds_value"
        assert v["actionable"] is False

    def test_neutral_within_noise(self):
        edge = {"mean": 0.001, "se": 0.002, "z": 0.5, "ci_lo": -0.003, "ci_hi": 0.005, "n": 100}
        v = va._verdict(edge, {"signed_bias_pp": 1.0, "consistent_direction": False}, n=100)
        assert v["tag"] == "neutral"
        assert v["actionable"] is False

    def test_inconsistent_large_bias_not_flagged(self):
        # large signed bias but NOT consistent direction -> not actionable (avoids noise chasing)
        edge = {"mean": 0.0, "se": 0.001, "z": 0.0, "ci_lo": 0, "ci_hi": 0, "n": 100}
        cal = {"signed_bias_pp": 9.0, "consistent_direction": False}
        v = va._verdict(edge, cal, n=100)
        assert v["actionable"] is False


class TestCalibrationAlert:
    def test_none_when_nothing_flagged(self):
        assert va.format_calibration_alert([]) is None

    def test_message_names_sector_and_fix_command(self):
        flagged = [{
            "sector": "wnba", "n": 60,
            "calibration": {"ece_pp": 5.4, "signed_bias_pp": 6.0},
            "verdict": {"tag": "calibration_bias", "actionable": True,
                        "reason": "systematic over-confidence: mean signed error +6.00pp"},
        }]
        msg = va.format_calibration_alert(flagged)
        assert msg is not None
        assert "wnba" in msg
        assert "recalibrate --sector wnba" in msg   # actionable fix is in the alert
        assert "5.4pp" in msg                        # ECE surfaced

    def test_multiple_sectors_each_on_own_line(self):
        flagged = [
            {"sector": "wnba", "n": 60, "calibration": {"ece_pp": 5.0},
             "verdict": {"reason": "over"}},
            {"sector": "nhl", "n": 40, "calibration": {"ece_pp": 8.0},
             "verdict": {"reason": "under"}},
        ]
        msg = va.format_calibration_alert(flagged)
        assert msg.count("recalibrate --sector") == 2


# ---------------------------------------------------------------------------
# Scored population + game clustering (2026-12-09: live-only rows starved the audit)
# ---------------------------------------------------------------------------


class TestClusteredDiff:
    def test_one_row_per_cluster_matches_plain_se(self):
        base = [_row(1, 0.5, 0.8), _row(0, 0.5, 0.3), _row(1, 0.6, 0.5), _row(0, 0.4, 0.45)] * 5
        rows = [dict(r, game=f"g{i}") for i, r in enumerate(base)]
        plain = va._paired_diff_stats(rows, "sharp_true_prob", "blended_true_prob")
        clus = va._paired_diff_stats(rows, "sharp_true_prob", "blended_true_prob", cluster_key="game")
        assert abs(plain["mean"] - clus["mean"]) < 1e-12
        assert abs(plain["se"] - clus["se"]) < 1e-12
        assert clus["n_clusters"] == len(rows)

    def test_duplicated_sides_do_not_inflate_z(self):
        # Both sides of a two-way game have identical squared-error differences.
        base = [_row(1, 0.5, 0.8), _row(0, 0.5, 0.3), _row(1, 0.6, 0.5), _row(0, 0.4, 0.45)] * 5
        one_side = []
        both_sides = []
        for i, r in enumerate(base):
            a = dict(r, game=f"g{i}")
            b = dict(outcome=1 - r["outcome"], sharp_true_prob=1 - r["sharp_true_prob"],
                     blended_true_prob=1 - r["blended_true_prob"], game=f"g{i}")
            one_side.append(a)
            both_sides += [a, b]
        z1 = va._paired_diff_stats(one_side, "sharp_true_prob", "blended_true_prob", cluster_key="game")["z"]
        naive = va._paired_diff_stats(both_sides, "sharp_true_prob", "blended_true_prob")["z"]
        clus = va._paired_diff_stats(both_sides, "sharp_true_prob", "blended_true_prob", cluster_key="game")
        assert abs(naive) > abs(z1) * 1.3           # row-level z overstates
        assert abs(abs(clus["z"]) - abs(z1)) < 0.2 * abs(z1)  # clustered z does not
        assert clus["n_clusters"] == len(base)

    def test_single_cluster_returns_none(self):
        rows = [dict(_row(1, 0.5, 0.8), game="g"), dict(_row(0, 0.5, 0.3), game="g")]
        assert va._paired_diff_stats(rows, "sharp_true_prob", "blended_true_prob", cluster_key="game") is None


class TestGameKey:
    def test_strips_market_suffix(self):
        assert va.game_key("nfl::2026-12-07::bills_vs_jets::spread::-3.5") == "nfl::2026-12-07::bills_vs_jets"
        assert va.game_key("nba::2026-12-07::a_vs_b") == "nba::2026-12-07::a_vs_b"
        assert va.game_key(None) == ""


def _prow(sector="nba", mt="moneyline", sources="efficiency+elo+form+matchup+possession_sim+shot_quality+sharp",
          logged_at="2026-12-01 18:00:00", **kw):
    r = {"sector": sector, "market_type": mt, "model_sources": sources, "line": None,
         "logged_at": logged_at, "venue": "kalshi", "league": None}
    r.update(kw)
    return r


class TestExclusionReason:
    tokens = va._model_tokens()

    def test_model_priced_moneyline_is_scored(self):
        assert va._exclusion_reason(_prow(), self.tokens) is None

    def test_sharp_is_not_a_model(self):
        assert "sharp" not in self.tokens

    def test_anchored_row_is_not_live_eligible(self):
        r = _prow(sector="ncaaw", sources="ncaaw_efficiency+soft_anchor")
        assert va._exclusion_reason(r, self.tokens) == "not_live_eligible"

    def test_tennis_partial_blend_is_not_live_eligible(self):
        r = _prow(sector="tennis", sources="tennis_surface+sharp")
        assert va._exclusion_reason(r, self.tokens) == "not_live_eligible"

    def test_sharp_derived_spread_is_not_model_priced(self):
        r = _prow(sector="nba", mt="total", sources="sharp+total_pmf+anchored_entry")
        assert va._exclusion_reason(r, self.tokens) == "not_model_priced"

    def test_sharp_only_sector_row_is_not_model_priced(self):
        r = _prow(sector="lol", sources="sharp")
        assert va._exclusion_reason(r, self.tokens) == "not_model_priced"


def _insert(conn, mid, event_id, sector, mt, sources, mode, outcome, sharp, blended,
            game="2099-01-01", voided=0, void_reason=None):
    conn.execute(
        """INSERT INTO ev_predictions
           (logged_at, scan_date, market_id, event_id, sector, yes_team,
            market_type, event_date, kalshi_yes_price, sharp_true_prob,
            blended_true_prob, ev_pct, kelly_fraction, model_sources, mode,
            voided, void_reason)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("2098-12-31 12:00:00", game, mid, event_id, sector, "a", mt, game, 0.5,
         sharp, blended, 0.05, 0.01, sources, mode, voided, void_reason),
    )
    conn.execute(
        """INSERT INTO ev_outcomes
           (market_id, event_id, event_date, sector, yes_team, outcome,
            sharp_true_prob, blended_true_prob)
           VALUES (?,?,?,?,?,?,?,?)""",
        (mid, event_id, game, sector, "a", outcome, sharp, blended),
    )


NBA_SRC = "efficiency+elo+form+matchup+possession_sim+shot_quality+sharp"


def test_compute_value_audit_scores_shadow_rows_and_clusters_games(tmp_path, monkeypatch):
    from evmax.agents.cleanup import db as db_module

    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "predictions.db")
    with db_module.get_connection() as conn:
        # 40 games, both sides logged as SHADOW moneyline rows.
        for g in range(40):
            ev = f"nba::2099-01-01::t{g}_vs_u{g}"
            _insert(conn, f"m{g}a", ev, "nba", "moneyline", NBA_SRC, "shadow", g % 2, 0.55, 0.57)
            _insert(conn, f"m{g}b", ev, "nba", "moneyline", NBA_SRC, "shadow", 1 - g % 2, 0.45, 0.43)
        # 2 live rows from 2 more games.
        for g in range(40, 42):
            _insert(conn, f"m{g}", f"nba::2099-01-01::t{g}_vs_u{g}", "nba", "moneyline",
                    NBA_SRC, "live", 1, 0.6, 0.62)
        # A stale_reverted void still counts; an in-play void does not.
        _insert(conn, "mv1", "nba::2099-01-01::v1_vs_w1", "nba", "moneyline", NBA_SRC,
                "live", 1, 0.6, 0.62, voided=1, void_reason="stale_reverted")
        _insert(conn, "mv2", "nba::2099-01-01::v2_vs_w2", "nba", "moneyline", NBA_SRC,
                "live", 1, 0.6, 0.62, voided=1, void_reason="inplay_entry")
        # Sharp-derived spread rung: blend == sharp, never scored.
        _insert(conn, "ms", "nba::2099-01-01::t0_vs_u0::spread::-3.5", "nba", "spread",
                "sharp+spread_pmf", "shadow", 1, 0.5, 0.5)
        conn.commit()

    audit = {a["sector"]: a for a in va.compute_value_audit(weeks=12)}
    nba = audit["nba"]
    assert nba["n"] == 83                 # 80 shadow + 2 live + 1 stale_reverted
    assert nba["n_games"] == 43
    assert nba["n_shadow"] == 80 and nba["n_live"] == 3
    assert nba["n_excluded_not_live_eligible"] + nba["n_excluded_not_model_priced"] == 1
    assert nba["edge_vs_sharp"]["n_clusters"] == 43
    assert nba["verdict"]["tag"] != "insufficient"

    live = {a["sector"]: a for a in va.compute_value_audit(weeks=12, include_shadow=False)}
    assert live["nba"]["n"] == 3
    assert live["nba"]["verdict"]["tag"] == "insufficient"


def test_min_n_counts_games_not_rows(tmp_path, monkeypatch):
    from evmax.agents.cleanup import db as db_module

    monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "predictions.db")
    with db_module.get_connection() as conn:
        # 20 games x 2 sides = 40 rows: enough rows, too few games.
        for g in range(20):
            ev = f"nba::2099-01-01::t{g}_vs_u{g}"
            _insert(conn, f"m{g}a", ev, "nba", "moneyline", NBA_SRC, "shadow", g % 2, 0.55, 0.57)
            _insert(conn, f"m{g}b", ev, "nba", "moneyline", NBA_SRC, "shadow", 1 - g % 2, 0.45, 0.43)
        conn.commit()
    nba = {a["sector"]: a for a in va.compute_value_audit(weeks=12)}["nba"]
    assert nba["n"] == 40 and nba["n_games"] == 20
    assert nba["verdict"]["tag"] == "insufficient"
