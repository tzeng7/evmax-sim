"""Tests for the consolidated integrity sweep (evmax/agents/cleanup/integrity.py).

Pure ``_*_issues`` functions are tested on hand-built rows; ``run_integrity``'s
orchestration + single-alert path is tested with every check runner mocked so
no DB, archive, network or launchctl is involved.
"""
from __future__ import annotations

from datetime import date

from evmax.agents.cleanup import integrity as ig
from evmax.notifications import Notifier

TODAY = date(2026, 9, 5)


def _row(**kw) -> dict:
    base = {
        "sector": "soccer", "event_title": "Brentford vs Sunderland", "yes_team": "brentford",
        "market_id": "kalshi:KXEPLGAME-26SEP05BRESUN-BRE", "ev_pct": 0.03,
        "minutes_to_tipoff": 120, "logged_at": "2026-09-05 14:10:07",
    }
    base.update(kw)
    return base


class TestInplay:
    def test_absurd_ev_is_critical_regardless_of_timing(self):
        issues = ig._inplay_issues([_row(ev_pct=0.349, minutes_to_tipoff=180)])
        assert len(issues) == 1
        assert issues[0]["check"] == "inplay" and issues[0]["severity"] == "critical"
        assert "+35%" in issues[0]["detail"]

    def test_at_tip_with_moderate_ev_is_flagged(self):
        issues = ig._inplay_issues([_row(ev_pct=0.12, minutes_to_tipoff=0)])
        assert len(issues) == 1
        assert "minutes_to_tipoff=0" in issues[0]["detail"]

    def test_at_tip_with_small_ev_and_normal_rows_are_silent(self):
        rows = [
            _row(ev_pct=0.04, minutes_to_tipoff=0),      # T-0 scan, ordinary edge
            _row(ev_pct=0.08, minutes_to_tipoff=90),     # ordinary pre-match row
            _row(ev_pct=0.20, minutes_to_tipoff=None),   # unknown timing, below absurd
        ]
        assert ig._inplay_issues(rows) == []


class TestModelMissing:
    @staticmethod
    def _rows(sector, scan_date, n, missing=(), sources=("elo", "form", "sharp")):
        return [
            {"sector": sector, "scan_date": scan_date, "missing": list(missing),
             "sources": list(sources)}
            for _ in range(n)
        ]

    def test_regime_change_via_diagnostics_is_critical(self):
        rows = (
            self._rows("ncaaf", "2026-08-30", 20, missing=[])
            + self._rows("ncaaf", "2026-09-04", 6, missing=["ncaaf_efficiency_v2"])
            + self._rows("ncaaf", "2026-09-05", 6, missing=["ncaaf_efficiency_v2"])
        )
        issues = ig._model_missing_issues(rows, TODAY)
        assert len(issues) == 1
        assert "ncaaf_efficiency_v2" in issues[0]["detail"]
        assert issues[0]["severity"] == "critical"

    def test_structurally_missing_model_stays_silent(self):
        # h2h missing on 90% of rows in BOTH windows → no regime change.
        rows = (
            self._rows("tennis", "2026-08-30", 20, missing=["tennis_h2h"])
            + self._rows("tennis", "2026-09-05", 10, missing=["tennis_h2h"])
        )
        assert ig._model_missing_issues(rows, TODAY) == []

    def test_fire_rate_drop_via_model_sources(self):
        # Diagnostics never mention the model (the 2026-09-04 surface case),
        # but it vanished from model_sources.
        rows = (
            self._rows("tennis", "2026-08-30", 20,
                       sources=["tennis_surface", "tennis_form", "sharp"])
            + self._rows("tennis", "2026-09-05", 6, sources=["tennis_form", "sharp"])
        )
        issues = ig._model_missing_issues(rows, TODAY)
        assert len(issues) == 1
        assert "tennis_surface" in issues[0]["detail"] and "fired on 100%" in issues[0]["detail"]

    def test_non_model_tokens_never_flag(self):
        rows = (
            self._rows("soccer", "2026-08-30", 20, sources=["elo", "injury", "sharp"])
            + self._rows("soccer", "2026-09-05", 6, sources=["elo", "sharp"])
        )
        assert ig._model_missing_issues(rows, TODAY) == []

    def test_thin_recent_sample_or_no_baseline_is_silent(self):
        thin = (
            self._rows("wnba", "2026-08-30", 20)
            + self._rows("wnba", "2026-09-05", 2, missing=["wnba_efficiency"])
        )
        assert ig._model_missing_issues(thin, TODAY) == []
        no_base = self._rows("nhl", "2026-09-05", 12, missing=["nhl_xg"])
        assert ig._model_missing_issues(no_base, TODAY) == []


class TestMatchRate:
    def test_fetched_but_matched_zero_is_critical(self):
        today = {"ncaaf": {"fetched": 500, "matched": 0}}
        base = {"ncaaf": [{"fetched": 480, "matched": 70}, {"fetched": 510, "matched": 65}]}
        issues = ig._match_rate_issues(today, base)
        assert len(issues) == 1 and issues[0]["severity"] == "critical"
        assert "matched 0" in issues[0]["detail"]

    def test_ratio_collapse_is_warning(self):
        today = {"soccer": {"fetched": 200, "matched": 6}}      # 3%
        base = {"soccer": [{"fetched": 190, "matched": 130}] * 5}  # ~68%
        issues = ig._match_rate_issues(today, base)
        assert len(issues) == 1 and issues[0]["severity"] == "warning"

    def test_no_history_or_offseason_zero_is_silent(self):
        # Brand-new sector: nothing to compare against.
        assert ig._match_rate_issues({"ufc": {"fetched": 30, "matched": 0}}, {}) == []
        # Sector whose history is ALSO zero-matched (genuinely nothing to match).
        base = {"lol": [{"fetched": 10, "matched": 0}] * 3}
        assert ig._match_rate_issues({"lol": {"fetched": 12, "matched": 0}}, base) == []
        # Healthy day.
        base = {"nfl": [{"fetched": 100, "matched": 60}] * 3}
        assert ig._match_rate_issues({"nfl": {"fetched": 110, "matched": 58}}, base) == []

    # --- Pinnacle supply (2026-12-05: a 19:48 PT scan on a game day) ---------

    def test_zero_matched_when_pinnacle_posted_nothing_is_silent(self):
        """ncaaf's last two FBS games were in play and UFC's card was running:
        Kalshi still listed them, Pinnacle had 0 game records. Not a break."""
        today = {
            "ncaaf": {"fetched": 32, "matched": 0, "sharp": 0},
            "ufc": {"fetched": 96, "matched": 0, "sharp": 0},
        }
        base = {
            "ncaaf": [{"fetched": 40, "matched": 20, "sharp": 110}] * 5,
            "ufc": [{"fetched": 50, "matched": 26, "sharp": 14}] * 5,
        }
        assert ig._match_rate_issues(today, base) == []

    def test_zero_matched_with_pinnacle_records_is_still_critical(self):
        today = {"ncaaf": {"fetched": 32, "matched": 0, "sharp": 4}}
        base = {"ncaaf": [{"fetched": 40, "matched": 20, "sharp": 110}] * 5}
        issues = ig._match_rate_issues(today, base)
        assert len(issues) == 1 and issues[0]["severity"] == "critical"

    def test_ratio_collapse_from_thin_pinnacle_supply_is_silent(self):
        """ncaab 232/14,484 matched against 19 Pinnacle records vs ~600 usual."""
        today = {"ncaab": {"fetched": 14484, "matched": 232, "sharp": 19}}
        base = {"ncaab": [{"fetched": 6000, "matched": 1400, "sharp": 600}] * 7}
        assert ig._match_rate_issues(today, base) == []

    def test_ratio_collapse_with_normal_supply_still_warns(self):
        today = {"ncaab": {"fetched": 14484, "matched": 232, "sharp": 580}}
        base = {"ncaab": [{"fetched": 6000, "matched": 1400, "sharp": 600}] * 7}
        issues = ig._match_rate_issues(today, base)
        assert len(issues) == 1 and issues[0]["severity"] == "warning"

    def test_unknown_supply_keeps_venue_only_rule(self):
        """Ledger rows before the sharp_events column: old behaviour."""
        today = {"ncaab": {"fetched": 14484, "matched": 232, "sharp": None}}
        base = {"ncaab": [{"fetched": 6000, "matched": 1400, "sharp": None}] * 7}
        assert len(ig._match_rate_issues(today, base)) == 1


def _days(*triples, start: int = 1) -> list[dict]:
    """(fetched, matched, sharp) per consecutive day from 2026-09-{start}."""
    return [
        {"scan_date": f"2026-09-{start + i:02d}", "fetched": f, "matched": m, "sharp": s}
        for i, (f, m, s) in enumerate(triples)
    ]


class TestZeroMatchStreak:
    """The absolute tripwire: no baseline needed (the UFC short-title break
    predated the ledger, so its 14d median was 0 and the relative check
    stayed silent for weeks)."""

    def test_ufc_shape_is_critical_without_any_baseline(self):
        # Every day in the ledger is a zero — exactly what UFC looked like.
        daily = {"ufc": _days((262, 0, 18), (324, 0, 18), (180, 0, 16), (170, 0, 18))}
        issues = ig._zero_match_streak_issues(daily, {"ufc": "shadow"}, TODAY)
        assert len(issues) == 1
        i = issues[0]
        assert i["check"] == "match_rate" and i["severity"] == "critical"
        assert "ufc (shadow)" in i["detail"] and "last 4 scan days since 2026-09-01" in i["detail"]
        assert "Pinnacle had up to 18" in i["detail"]

    def test_live_sector_is_critical_and_unknown_sharp_counts_as_posted(self):
        daily = {"nfl": _days((200, 0, None), (210, 0, None), (190, 0, None))}
        issues = ig._zero_match_streak_issues(daily, {"nfl": "live"}, TODAY)
        assert len(issues) == 1 and issues[0]["severity"] == "critical"
        assert "count not logged" in issues[0]["detail"]

    def test_disabled_or_unregistered_sector_only_warns(self):
        daily = {
            "worldcup": _days((40, 0, 5), (40, 0, 5), (40, 0, 5)),
            "valorant": _days((10, 0, 3), (10, 0, 3), (10, 0, 3)),
        }
        issues = ig._zero_match_streak_issues(
            daily, {"worldcup": "disabled", "valorant": None}, TODAY,
        )
        assert [i["severity"] for i in issues] == ["warning", "warning"]
        assert "valorant (unregistered)" in issues[0]["detail"]

    def test_pinnacle_posted_nothing_downgrades_to_warning(self):
        # NBA 2026-09: Kalshi lists opening night (Oct 20), Pinnacle has no
        # NBA board yet — also the stale-league-id fingerprint, so still warn.
        daily = {"nba": _days((30, 0, 0), (54, 0, 0), (48, 0, None))}
        issues = ig._zero_match_streak_issues(daily, {"nba": "live"}, TODAY)
        assert len(issues) == 1 and issues[0]["severity"] == "warning"
        assert "check_pinnacle_leagues.py -s nba" in issues[0]["detail"]

    def test_any_match_in_the_window_or_short_history_is_silent(self):
        modes = {"cs2": "shadow", "ufc": "shadow"}
        # cs2: zero, zero, then a matched day — streak broken at the end.
        assert ig._zero_match_streak_issues(
            {"cs2": _days((700, 0, 9), (450, 0, 9), (580, 12, 9))}, modes, TODAY,
        ) == []
        # Only two fetch days so far.
        assert ig._zero_match_streak_issues(
            {"ufc": _days((100, 0, 9), (100, 0, 9))}, modes, TODAY,
        ) == []

    def test_non_fetch_days_do_not_break_or_count_toward_the_streak(self):
        # Off days (fetched 0) between card weeks are skipped, not "healthy".
        daily = {"ufc": _days((100, 0, 9), (0, 0, 0), (120, 0, 9), (0, 0, 0), (90, 0, 9))}
        issues = ig._zero_match_streak_issues(daily, {"ufc": "shadow"}, TODAY)
        assert len(issues) == 1 and issues[0]["severity"] == "critical"
        assert ig._zero_match_streak_issues(
            {"ufc": _days((100, 0, 9), (0, 0, 0), (120, 0, 9))}, {"ufc": "shadow"}, TODAY,
        ) == []

    def test_stale_streak_from_a_finished_season_is_silent(self):
        daily = {"wnba": _days((271, 0, 4), (930, 0, 4), (500, 0, 4), start=1)}
        later = date(2026, 9, 20)
        assert ig._zero_match_streak_issues(daily, {"wnba": "live"}, later) == []

    def test_skip_suppresses_sectors_already_flagged(self):
        daily = {"ufc": _days((100, 0, 9), (100, 0, 9), (100, 0, 9))}
        assert ig._zero_match_streak_issues(
            daily, {"ufc": "shadow"}, TODAY, skip={"ufc"},
        ) == []


class TestCheckMatchRateWiring:
    """check_match_rate over a real (temp) scan_sector_stats ledger."""

    def _ledger(self, tmp_path, monkeypatch, rows):
        import sqlite3

        from evmax.agents.cleanup import db as db_module

        path = tmp_path / "predictions.db"
        monkeypatch.setattr(db_module, "DB_PATH", path)
        with db_module.get_connection() as conn:  # creates schema + migrations
            conn.executemany(
                "INSERT INTO scan_sector_stats (scan_date, source, sector, markets_fetched, "
                "markets_matched, ev_gaps, error, sharp_events) VALUES (?, 'cli', ?, ?, ?, 0, ?, ?)",
                rows,
            )
            conn.commit()
        return sqlite3

    def test_streak_fires_and_relative_check_is_not_duplicated(self, tmp_path, monkeypatch):
        rows = []
        for day in ("2026-09-02", "2026-09-03", "2026-09-04", "2026-09-05"):
            # Two cycles per day; the second predates the sharp_events column.
            rows.append((day, "ufc", 150, 0, None, 18))
            rows.append((day, "ufc", 150, 0, None, None))
            rows.append((day, "nba", 30, 0, None, 0))
            rows.append((day, "soccer", 200, 120, None, 90))
        # soccer: history matched, TODAY zero → the RELATIVE critical owns it.
        rows[-1] = ("2026-09-05", "soccer", 200, 0, None, 90)
        # An errored cycle never counts.
        rows.append(("2026-09-05", "lol", 0, 0, "timed out", None))
        self._ledger(tmp_path, monkeypatch, rows)

        issues = ig.check_match_rate(today=TODAY)
        by_sector = {i["detail"].split(" ", 1)[0].rstrip(":"): i for i in issues}
        assert set(by_sector) == {"ufc", "nba", "soccer"}
        assert by_sector["ufc"]["severity"] == "critical"      # shadow, Pinnacle had 18
        # Per-cycle MAX, NULL cycles ignored — never a sum across cycles.
        assert "Pinnacle had up to 18" in by_sector["ufc"]["detail"]
        assert "up to 150 fetched per scan" in by_sector["ufc"]["detail"]
        assert by_sector["nba"]["severity"] == "warning"       # live, Pinnacle posted 0
        assert by_sector["soccer"]["severity"] == "critical"
        assert "14d median" in by_sector["soccer"]["detail"]   # relative, not the streak
        assert sum(1 for i in issues if i["detail"].startswith("soccer")) == 1

    def test_game_day_evening_scan_is_quiet(self, tmp_path, monkeypatch):
        """The 2026-12-05 ledger shape: daytime baseline, then a late scan where
        Pinnacle has dropped every started game. Nothing may alarm."""
        rows = []
        for day in ("2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"):
            rows.append((day, "ncaaf", 40, 20, None, 110))
            rows.append((day, "ufc", 50, 26, None, 14))
            rows.append((day, "ncaab", 3400, 900, None, 450))
        for _ in range(4):
            rows.append(("2026-12-05", "ncaaf", 8, 0, None, 0))
            rows.append(("2026-12-05", "ufc", 24, 0, None, 0))
            rows.append(("2026-12-05", "ncaab", 3621, 58, None, 19))
        self._ledger(tmp_path, monkeypatch, rows)
        assert ig.check_match_rate(today=date(2026, 12, 5)) == []


class TestPassthroughScaling:
    """The board's 0.5pp passthrough line, scaled by the configured model share."""

    @staticmethod
    def _live(sector, div, venue="kalshi"):
        return {
            "sector": sector, "market_type": "moneyline", "venue": venue, "mode": "live",
            "verdict": "SHARP-PASSTHROUGH", "blend_divergence_pp": div,
            "n_clean_resolved": 6, "clv": {"n": 6},
        }

    def test_nominal_share(self):
        assert abs(ig._nominal_model_share("ncaab", 0.85) - 0.0225) < 1e-9
        # NBA runs the FLB re-blend like every sector since 2026-12-09.
        assert abs(ig._nominal_model_share("nba", 0.85) - 0.0225) < 1e-9
        assert ig._nominal_model_share("lol", 1.0) == 0.0

    def test_low_share_lanes_with_firing_models_are_quiet(self):
        """2026-12-05 live lanes at sharp weight 0.85: 0.15–0.49pp raw divergence
        is ~7–22pp of model-vs-sharp disagreement — models fire, by design."""
        board = [self._live("ncaab", 0.23), self._live("ncaab", 0.19, "polymarket_us"),
                 self._live("ncaaf", 0.17), self._live("nfl", 0.49, "polymarket_us"),
                 self._live("tennis", 0.16), self._live("tennis", 0.15, "polymarket_us")]
        weights = {"ncaab": 0.85, "ncaaf": 0.85, "nfl": 0.85, "tennis": 0.85}
        assert ig._board_issues(board, include_gates=False, sharp_weights=weights) == []

    def test_silent_models_still_warn(self):
        """A live lane whose models went missing reads ~0.02pp: implied <2pp."""
        out = ig._board_issues([self._live("ncaab", 0.02)], include_gates=False,
                               sharp_weights={"ncaab": 0.85})
        assert [i["check"] for i in out] == ["passthrough"]
        assert "2.3% of the blend" in out[0]["detail"]

    def test_high_share_lane_below_half_pp_still_warns(self):
        """At sharp weight 0.40 (36% model share) 0.3pp means the models agree
        with sharp to <1pp — the original passthrough fingerprint."""
        out = ig._board_issues([self._live("wnba", 0.3)], include_gates=False,
                               sharp_weights={"wnba": 0.40})
        assert [i["check"] for i in out] == ["passthrough"]

    def test_sharp_only_sector_without_model_share_warns(self):
        out = ig._board_issues([self._live("lol", 0.01)], include_gates=False,
                               sharp_weights={"lol": 1.0})
        assert [i["check"] for i in out] == ["passthrough"]


class TestSimpleChecks:
    def test_resolution_backlog_threshold(self):
        assert ig._resolution_issues({"tennis": 17, "soccer": 2}) == [
            ig._issue("resolution", "warning", ig._resolution_issues({"tennis": 17})[0]["detail"])
        ]
        assert ig._resolution_issues({"soccer": 4}) == []

    def test_close_capture_coverage_and_archive_age(self):
        cov = {"wnba": {"n": 40, "null": 20}, "nba": {"n": 5, "null": 5}, "nfl": {"n": 30, "null": 3}}
        issues = ig._close_capture_issues(cov, archive_age_h=30.0)
        sectors = [i["detail"].split(":")[0] for i in issues if ": " in i["detail"][:8]]
        assert "wnba" in sectors            # 50% null on n=40
        assert "nba" not in sectors         # n<10 ignored
        assert "nfl" not in sectors         # 10% null fine
        assert any("30h old" in i["detail"] for i in issues)
        assert ig._close_capture_issues({}, archive_age_h=2.0) == []
        assert ig._close_capture_issues({}, archive_age_h=None) == []

    def test_drawdown_floor(self):
        rows = [
            {"sector": "soccer", "n": 21, "wins": 4, "roi": -0.497},
            {"sector": "tennis", "n": 206, "wins": 82, "roi": 0.037},
            {"sector": "wnba", "n": 8, "wins": 1, "roi": -0.8},   # n < 20
        ]
        issues = ig._drawdown_issues(rows)
        assert [i["detail"].split(":")[0] for i in issues] == ["soccer"]

    def test_launchd_parsing(self):
        listing = (
            "PID\tStatus\tLabel\n"
            "-\t0\tcom.evmax.watch-closes\n"
            "35156\t-15\tcom.evmax.discord-bot\n"     # SIGTERM restart — not a failure
            "-\t1\tcom.evmax.heartbeat\n"
            "-\t78\tcom.apple.something\n"            # not ours
        )
        issues = ig._launchd_issues(listing)
        assert len(issues) == 1
        assert "com.evmax.heartbeat" in issues[0]["detail"] and "status 1" in issues[0]["detail"]


class TestArchiveFreshness:
    """check_close_capture reads the newest ids first, the whole table only on doubt."""

    def _run(self, tmp_path, monkeypatch, ages_h, tail_ids=3):
        """Archive one row per age (insertion order), return (issues, full scans)."""
        from datetime import datetime, timedelta, timezone

        from evmax import archiver
        from evmax.agents.cleanup import db as db_module

        monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "predictions.db")
        monkeypatch.setattr(archiver, "DB_PATH", tmp_path / "archive.db")
        monkeypatch.setattr(ig, "_ARCHIVE_TAIL_IDS", tail_ids)
        now = datetime.now(timezone.utc)
        with archiver._get_connection() as conn:
            conn.executemany(
                "INSERT INTO archived_kalshi_markets (session_id, fetched_at, sector, ticker, "
                "market_type, yes_price, no_price) VALUES ('s', ?, 'nba', ?, 'moneyline', 0.5, 0.5)",
                [
                    (a if isinstance(a, str) else (now - timedelta(hours=a)).isoformat(), f"T{i}")
                    for i, a in enumerate(ages_h)
                ],
            )
            conn.commit()

        statements: list[str] = []
        connect = archiver._get_connection

        def traced():
            conn = connect()
            conn.set_trace_callback(statements.append)
            return conn

        monkeypatch.setattr(archiver, "_get_connection", traced)
        issues = ig.check_close_capture()
        reads = [q for q in statements if "MAX(fetched_at)" in q]
        assert reads, "the freshness query never ran"
        return issues, sum("WHERE" not in q for q in reads)

    def test_fresh_tail_skips_the_full_scan(self, tmp_path, monkeypatch):
        assert self._run(tmp_path, monkeypatch, [50, 40, 30, 2, 1]) == ([], 0)

    def test_backfilled_old_tail_does_not_hide_a_fresh_row(self, tmp_path, monkeypatch):
        assert self._run(tmp_path, monkeypatch, [1, 900, 800, 700]) == ([], 1)

    def test_unparseable_tail_falls_back_to_the_full_scan(self, tmp_path, monkeypatch):
        # "!" sorts below any ISO date, so only the tail read returns it.
        assert self._run(tmp_path, monkeypatch, [1, "!", "!", "!"]) == ([], 1)

    def test_stale_archive_reports_the_true_age(self, tmp_path, monkeypatch):
        issues, full_scans = self._run(tmp_path, monkeypatch, [30.2, 900, 800, 700])
        assert full_scans == 1
        assert [i["severity"] for i in issues] == ["warning"]
        assert "30h old (> 24h)" in issues[0]["detail"]

    def test_empty_archive_raises_no_alert(self, tmp_path, monkeypatch):
        assert self._run(tmp_path, monkeypatch, []) == ([], 1)


class TestBoardDerived:
    @staticmethod
    def _brow(verdict, mode="live", div=2.0, clv=None):
        return {
            "sector": "tennis", "market_type": "moneyline", "venue": "kalshi", "mode": mode,
            "verdict": verdict, "blend_divergence_pp": div, "n_clean_resolved": 40,
            "clv": clv or {"n": 40, "mean_clv_pp": -0.4, "frac_positive": 0.4},
        }

    def test_degrading_passthrough_and_gate(self):
        board = [
            self._brow("LIVE-DEGRADING"),
            self._brow("SHARP-PASSTHROUGH", div=0.15),
            self._brow("SHARP-PASSTHROUGH", mode="shadow", div=0.1),   # shadow: no bankroll at risk
            self._brow("PROMOTE-READY", mode="shadow"),
            self._brow("LIVE-HEALTHY"),
        ]
        daily = ig._board_issues(board, include_gates=False)
        assert [i["check"] for i in daily] == ["clv", "passthrough"]
        weekly = ig._board_issues(board, include_gates=True)
        assert [i["check"] for i in weekly] == ["clv", "passthrough", "gate"]
        assert weekly[-1]["severity"] == "info"

    def test_gate_watch_only_speaks_when_cleared(self):
        spec = ig.GATE_WATCHES[0]
        assert ig._gate_watch_issues([(spec, {"n": 20, "clears": False})]) == []
        out = ig._gate_watch_issues([(spec, {"n": 40, "clears": True, "mean_clv_pp": 0.8, "frac_positive": 0.6})])
        assert len(out) == 1 and out[0]["severity"] == "info" and "n=40" in out[0]["detail"]

    def test_nfl_spread_lay_and_take_watches_present(self):
        """NFL spread is a shadow_market_type judged per side — both lay and take
        must be watched, keyed to nfl spread, so promotion evidence surfaces."""
        nfl = [w for w in ig.GATE_WATCHES
               if w["category"] == "nfl" and w["market_type"] == "spread"]
        assert {w["side"] for w in nfl} == {"lay", "take"}
        # regular scan rows, NOT the WNBA anchored-entry laddered stream
        assert all("sources_token" not in w for w in nfl)

    def test_gate_watches_score_only_live_eligible_rows(self, monkeypatch):
        """Every watch is a promotion gate, so clv_stats must drop rows the
        scanner would still demote after a promotion (NFL spread_pmf rungs)."""
        from evmax.cli.commands import shadow

        calls: list[dict] = []

        def _fake(**kw):
            calls.append(kw)
            return {"n": 0, "clears": False}

        monkeypatch.setattr(shadow, "clv_stats", _fake)
        assert ig.check_gate_watches() == []
        assert len(calls) == len(ig.GATE_WATCHES)
        assert all(c["live_eligible_only"] is True for c in calls)
        assert not any(k in c for c in calls for k in ig._WATCH_META_KEYS)

    def test_nfl_watch_hint_is_computed_not_shadow_promote(self, monkeypatch):
        """nfl is a live sector: `shadow promote nfl` refuses it. The hint comes
        from promotion_board.promote_hint and flags that the YAML lane is
        side-blind (promoting LAY also takes TAKE live)."""
        from evmax.agents.cleanup import promotion_board as pb

        seen: list[tuple] = []

        def _hint(sector, market_type=None, venue=None):
            seen.append((sector, market_type, venue))
            return "remove `spread` from `nfl.shadow_market_types`"

        monkeypatch.setattr(pb, "promote_hint", _hint)
        lay = next(w for w in ig.GATE_WATCHES
                   if w["category"] == "nfl" and w["side"] == "lay")
        (issue,) = ig._gate_watch_issues([(lay, {
            "n": 60, "games": 31, "clears": True,
            "mean_clv_pp": 0.5, "frac_positive": 0.6,
        })])
        assert seen == [("nfl", "spread", "kalshi")]
        assert "shadow promote" not in issue["detail"]
        assert "`nfl.shadow_market_types`" in issue["detail"]
        assert "side-blind" in issue["detail"]
        assert "31 games" in issue["detail"]
        assert "--live-eligible" in issue["detail"]

    def test_wnba_anchored_watch_keeps_its_code_change_hint(self):
        wnba = next(w for w in ig.GATE_WATCHES if w["category"] == "wnba")
        (issue,) = ig._gate_watch_issues([(wnba, {
            "n": 40, "clears": True, "mean_clv_pp": 0.8, "frac_positive": 0.6,
        })])
        assert "code change" in issue["detail"]
        assert "shadow promote wnba" not in issue["detail"]


class _FakeNotifier:
    def __init__(self, ok=True):
        self.ok, self.calls = ok, []

    def notify_alert(self, title, message, *, severity="warning"):
        self.calls.append((title, message, severity))
        return self.ok


def _mock_all_checks(monkeypatch, overrides: dict):
    """Make every runner return [] except those in ``overrides``."""
    names = {
        "check_inplay", "check_model_missing", "check_match_rate", "check_fetch_errors",
        "check_resolution",
        "check_close_capture", "check_board", "check_drawdown", "check_launchd",
        "check_calibration", "check_gate_watches",
    }
    for n in names:
        monkeypatch.setattr(ig, n, (lambda _n=n: (lambda **k: overrides.get(_n, [])))())
    monkeypatch.setattr(ig._hb, "check_cadence", lambda **k: overrides.get("check_cadence", []))
    monkeypatch.setattr(ig._hb, "check_seed_states", lambda **k: overrides.get("check_seed_states", []))
    monkeypatch.setattr(ig._hb, "check_pinnacle", lambda **k: overrides.get("check_pinnacle", []))


class TestRunIntegrity:
    def test_clean_run_no_alert(self, monkeypatch):
        _mock_all_checks(monkeypatch, {})
        fake = _FakeNotifier()
        monkeypatch.setattr(Notifier, "from_settings", staticmethod(lambda: fake))
        res = ig.run_integrity(notify=True)
        assert res["ok"] and res["issues"] == [] and not res["notified"]
        assert set(res["ran"]) == set(ig.DAILY_CHECKS) and res["failed"] == []
        assert fake.calls == []

    def test_weekly_adds_checks_and_pinnacle_is_opt_in(self, monkeypatch):
        _mock_all_checks(monkeypatch, {})
        assert "calibration" not in ig.run_integrity()["ran"]
        assert "pinnacle" not in ig.run_integrity()["ran"]
        ran = ig.run_integrity(weekly=True, check_pinnacle=True)["ran"]
        assert {"calibration", "gates", "pinnacle"} <= set(ran)

    def test_one_alert_at_worst_severity_sorted_worst_first(self, monkeypatch):
        _mock_all_checks(monkeypatch, {
            "check_drawdown": [ig._issue("drawdown", "warning", "soccer bleeding")],
            "check_inplay": [ig._issue("inplay", "critical", "brentford in-play")],
            "check_gate_watches": [ig._issue("gate", "info", "wnba lay cleared")],
        })
        fake = _FakeNotifier()
        monkeypatch.setattr(Notifier, "from_settings", staticmethod(lambda: fake))
        res = ig.run_integrity(weekly=True, notify=True)
        assert not res["ok"]
        assert [i["severity"] for i in res["issues"]] == ["critical", "warning", "info"]
        assert len(fake.calls) == 1
        title, message, severity = fake.calls[0]
        assert severity == "critical" and "2 issue(s)" in title and "1 gate clearance" in title
        assert "brentford" in message and "wnba lay" in message
        assert res["notified"]

    def test_info_only_is_still_ok_but_notifies(self, monkeypatch):
        _mock_all_checks(monkeypatch, {"check_gate_watches": [ig._issue("gate", "info", "cleared")]})
        fake = _FakeNotifier()
        monkeypatch.setattr(Notifier, "from_settings", staticmethod(lambda: fake))
        res = ig.run_integrity(weekly=True, notify=True)
        assert res["ok"] and res["notified"] and fake.calls[0][2] == "info"

    def test_crashing_check_is_reported_not_fatal(self, monkeypatch):
        _mock_all_checks(monkeypatch, {"check_drawdown": [ig._issue("drawdown", "warning", "x")]})

        def _boom(**k):
            raise RuntimeError("archive locked")

        monkeypatch.setattr(ig, "check_close_capture", _boom)
        res = ig.run_integrity()
        assert res["failed"] == ["close_capture"]
        assert any("crashed" in i["detail"] for i in res["issues"])
        assert any(i["check"] == "drawdown" for i in res["issues"])

    def test_only_restricts_runners(self, monkeypatch):
        _mock_all_checks(monkeypatch, {})
        res = ig.run_integrity(only={"launchd", "inplay"})
        assert set(res["ran"]) == {"launchd", "inplay"}

    def test_no_notify_without_flag(self, monkeypatch):
        _mock_all_checks(monkeypatch, {"check_inplay": [ig._issue("inplay", "critical", "x")]})
        fake = _FakeNotifier()
        monkeypatch.setattr(Notifier, "from_settings", staticmethod(lambda: fake))
        res = ig.run_integrity()
        assert not res["ok"] and not res["notified"] and fake.calls == []


class TestFetchErrors:
    """fetch_errors — scans that ran on a partial Kalshi fetch (2026-11-20)."""

    def test_pure_rules(self):
        rows = [
            {"sector": "ncaab", "fetch_errors": "kalshi series failed markets:KXNCAAMBGAME events:KXNCAABGAME"},
            {"sector": "ncaab", "fetch_errors": None},
            {"sector": "ncaab", "fetch_errors": "kalshi series failed markets:KXNCAAMBSPREAD,KXNCAAMBGAME"},
            {"sector": "nba", "fetch_errors": None},
        ]
        issues = ig._fetch_error_issues(rows)
        assert len(issues) == 1  # clean nba raises nothing
        i = issues[0]
        assert i["check"] == "fetch_errors" and i["severity"] == "warning"
        assert i["detail"].startswith("ncaab: 2/3 scans")
        assert "markets DROPPED for KXNCAAMBGAME, KXNCAAMBSPREAD" in i["detail"]
        assert "event-title join failed for KXNCAABGAME" in i["detail"]

    def test_no_rows_no_issue(self):
        assert ig._fetch_error_issues([]) == []

    def test_reads_ledger_written_by_log_scan_stats(self, tmp_path, monkeypatch):
        from evmax.agents.cleanup import db as db_module
        from evmax.agents.cleanup.logger import log_scan_stats

        monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "predictions.db")
        log_scan_stats({
            "soccer": {"markets_fetched": 900, "markets_matched": 500, "ev_gaps": 3,
                       "error": None, "sharp_events": 1700,
                       "fetch_errors": "kalshi series failed markets:KXUCLGAME"},
            "nfl": {"markets_fetched": 800, "markets_matched": 400, "ev_gaps": 2,
                    "error": None, "sharp_events": 300},
        }, scan_date=TODAY)
        issues = ig.check_fetch_errors(today=TODAY)
        assert [i["detail"].split(":", 1)[0] for i in issues] == ["soccer"]
        assert "KXUCLGAME" in issues[0]["detail"]

    def test_is_a_daily_check(self):
        assert "fetch_errors" in ig.DAILY_CHECKS


# ---------------------------------------------------------------------------
# cadence — scan schedule slots (heartbeat._scan_schedule_issues)
# ---------------------------------------------------------------------------

from datetime import datetime  # noqa: E402

from evmax.agents.cleanup import heartbeat as hb  # noqa: E402


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _day_cycles(day: str, times=("07:11", "13:08", "15:40")) -> list[datetime]:
    return [_dt(f"{day} {t}:00") for t in times]


class TestScanSchedule:
    def test_three_on_time_scans_pass(self):
        cycles = _day_cycles("2026-12-04") + _day_cycles("2026-12-05")
        assert hb._scan_schedule_issues(cycles, _dt("2026-12-05 20:30")) == []

    def test_only_late_catch_up_scans_warn(self):
        """2026-12-05 replay: the only scans were catch-up runs at 19:48-19:52.

        The old recency check passed (a scan exists today); every slot missed.
        """
        cycles = _day_cycles("2026-12-04") + [
            _dt("2026-12-05 19:48:20"), _dt("2026-12-05 19:50:00"),
            _dt("2026-12-05 19:52:19"),
        ]
        issues = hb._scan_schedule_issues(cycles, _dt("2026-12-05 20:30"))
        assert len(issues) == 1
        i = issues[0]
        assert i["check"] == "scan_schedule" and i["severity"] == "warning"
        assert i["detail"].startswith("3/3 ")
        for slot in ("2026-12-05 07:04", "2026-12-05 13:04", "2026-12-05 15:34"):
            assert slot in i["detail"]

    def test_day_with_no_scans_warns_next_morning(self):
        """2026-12-04 replay: no scans at all; the 06:45 sweep the next morning."""
        issues = hb._scan_schedule_issues(
            _day_cycles("2026-12-03"), _dt("2026-12-05 06:45"),
        )
        assert len(issues) == 1
        assert issues[0]["detail"].startswith("3/3 ")
        assert "2026-12-04 07:04" in issues[0]["detail"]

    def test_short_catch_up_inside_grace_serves_the_slot(self):
        """2026-12-03 replay: the 07:04 slot ran at 08:30 after the lid opened."""
        cycles = [_dt("2026-12-03 08:30:29"), _dt("2026-12-03 13:42:00"),
                  _dt("2026-12-03 16:01:00")]
        assert hb._scan_schedule_issues(cycles, _dt("2026-12-03 20:30")) == []

    def test_partial_day_names_only_the_missed_slot(self):
        cycles = _day_cycles("2026-12-05", times=("07:11", "15:40"))
        issues = hb._scan_schedule_issues(cycles, _dt("2026-12-05 20:30"))
        assert len(issues) == 1
        assert issues[0]["detail"].startswith("1/3 ")
        assert "2026-12-05 13:04" in issues[0]["detail"]
        assert "07:04" not in issues[0]["detail"]

    def test_slot_still_inside_its_window_does_not_alert(self):
        # 08:00: today's 07:04 slot has until 08:34; yesterday was complete.
        issues = hb._scan_schedule_issues(
            _day_cycles("2026-12-04"), _dt("2026-12-05 08:00"),
        )
        assert issues == []

    def test_early_tolerance(self):
        now = _dt("2026-12-05 09:00")
        assert hb._scan_schedule_issues(
            [_dt("2026-12-05 06:55")], now, slots=("07:04",)) == []
        assert len(hb._scan_schedule_issues(
            [_dt("2026-12-05 06:40")], now, slots=("07:04",))) == 1

    def test_lookback_excludes_older_slots(self):
        # Slots on 12-03 fall outside a 24h lookback from 12-05 20:30.
        cycles = _day_cycles("2026-12-04") + _day_cycles("2026-12-05")
        assert hb._scan_schedule_issues(cycles, _dt("2026-12-05 20:30")) == []


class TestCheckCadenceScheduleFromLedger:
    def _write_cycle(self, conn, local: datetime, scan_date: str):
        # scanned_at is stored as UTC text (SQLite datetime('now')).
        from datetime import timezone

        utc = local.astimezone(timezone.utc)  # naive ⇒ read as local time
        conn.execute(
            "INSERT INTO scan_sector_stats (scanned_at, scan_date, source, sector) "
            "VALUES (?, ?, 'cli', 'nba')",
            (utc.strftime("%Y-%m-%d %H:%M:%S"), scan_date),
        )

    def _db(self, tmp_path, monkeypatch):
        from evmax.agents.cleanup import db as db_module

        monkeypatch.setattr(db_module, "DB_PATH", tmp_path / "predictions.db")
        return db_module.get_connection

    def test_late_only_scans_warn_through_check_cadence(self, tmp_path, monkeypatch):
        get_connection = self._db(tmp_path, monkeypatch)
        with get_connection() as conn:
            for t in _day_cycles("2026-12-04"):
                self._write_cycle(conn, t, "2026-12-04")
            self._write_cycle(conn, _dt("2026-12-05 19:48:20"), "2026-12-05")
            conn.commit()
        issues = hb.check_cadence(now=_dt("2026-12-05 20:30"))
        sched = [i for i in issues if i["check"] == "scan_schedule"]
        assert len(sched) == 1 and sched[0]["detail"].startswith("3/3 ")

    def test_on_time_scans_pass_through_check_cadence(self, tmp_path, monkeypatch):
        get_connection = self._db(tmp_path, monkeypatch)
        with get_connection() as conn:
            for day in ("2026-12-04", "2026-12-05"):
                for t in _day_cycles(day):
                    self._write_cycle(conn, t, day)
            conn.commit()
        issues = hb.check_cadence(now=_dt("2026-12-05 20:30"))
        assert not [i for i in issues if i["check"] == "scan_schedule"]

    def test_empty_ledger_has_no_schedule_issue(self, tmp_path, monkeypatch):
        self._db(tmp_path, monkeypatch)
        issues = hb.check_cadence(now=_dt("2026-12-05 20:30"))
        assert not [i for i in issues if i["check"] == "scan_schedule"]
