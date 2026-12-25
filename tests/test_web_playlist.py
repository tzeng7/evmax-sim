"""evmax.web.playlist — the one definition of the dashboard's play list,
shared by /api/scan and the Discord scan feed. Locks in the selection rules
that used to live inline in the FastAPI handlers so neither surface can drift.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta

from evmax.agents.coordinator import CycleResult
from evmax.agents.odds.ev_gap_agent import EVGap
from evmax.web import playlist


def _noon(days: int = 0) -> datetime:
    return (datetime.now().astimezone() + timedelta(days=days)).replace(
        hour=12, minute=0, second=0, microsecond=0,
    )


def _gap(market_id: str, *, ev: float = 0.05, venue: str = "kalshi", kelly: float = 0.02,
         market_type: str = "moneyline", full_blend: bool = True, days: int = 0,
         yes_team: str = "lakers", event_id: str | None = None,
         sector: str = "wnba", league: str | None = None) -> EVGap:
    return EVGap(
        market_id=market_id,
        # Distinct event per market id unless a test wants the SAME bet on two
        # venues (best-execution collapse folds those into one row).
        event_id=event_id or f"nba::2026-07-08::lakers_vs_warriors_{market_id}",
        sector=sector,
        league=league,
        yes_team=yes_team,
        market_type=market_type,
        kalshi_yes_price=0.45,
        sharp_true_prob=0.55,
        blended_true_prob=0.55,
        ev_pct=ev,
        kelly_full=0.10,
        kelly_fraction=kelly,
        match_confidence=0.95,
        volume_usd=1000.0,
        spread_pct=0.02,
        event_title="Lakers vs Warriors",
        event_date=_noon(days),
        full_blend=full_blend,
        venue=venue,
    )


def _cycle(gaps, bankroll: float = 500.0) -> CycleResult:
    r = CycleResult(bankroll=bankroll, kelly_fraction=0.5)
    r.ev_gaps = list(gaps)
    return r


class TestDashboardPlayDicts:
    def test_full_blend_only_ev_desc_and_dict_shape(self):
        rows = playlist.dashboard_play_dicts(
            _cycle([_gap("A", ev=0.03), _gap("B", ev=0.09), _gap("C", ev=0.20, full_blend=False)]), 500.0,
        )
        assert [r["market_id"] for r in rows] == ["B", "A"]
        r = rows[0]
        assert r["display_label"] == "Lakers ML"
        assert r["kalshi_price"] == 0.45 and r["true_prob"] == 0.55
        assert r["ev_pct"] == 9.0 and r["ev_pct_raw"] == 0.09
        assert r["stake"] == 10.0 and r["kelly_pct"] == 2.0
        assert r["event_date"] == date.today().isoformat()
        assert r["venue"] == "kalshi" and r["mode"] == "live"

    def test_live_plays_float_above_higher_ev_shadow_rows(self):
        # A higher-EV shadow/watchlist row (NFL spread → shadow via
        # shadow_market_types) must sit BELOW a lower-EV live bet: the top of
        # the list is what a bettor can actually stake. EV order is preserved
        # WITHIN each mode group (stable sort on the badge alone).
        rows = playlist.dashboard_play_dicts(
            _cycle([
                _gap("SHADOW_HI", sector="nfl", market_type="spread", ev=0.20,
                     yes_team="patriots", event_id="nfl::2026-09-14::sea_vs_ne"),
                _gap("LIVE_LO", ev=0.03),
                _gap("LIVE_HI", ev=0.05),
            ]),
            500.0,
        )
        assert [r["market_id"] for r in rows] == ["LIVE_HI", "LIVE_LO", "SHADOW_HI"]
        assert [r["mode"] for r in rows] == ["live", "live", "shadow"]

    def test_shadow_market_type_gap_shows_would_be_stake(self):
        # An NFL spread gap is shadow via shadow_market_types and keeps its
        # in-memory Kelly. Owner decision 2026-12-08: a shadow row shows the
        # stake it would carry if its lane were live, not $0. The shadow badge
        # (and the disabled pick box) say it is not bankroll.
        row = playlist.gap_to_dict(
            _gap("SPRD", sector="nfl", market_type="spread", kelly=0.02,
                 yes_team="patriots", event_id="nfl::2026-09-09::sea_vs_ne"),
            500.0,
        )
        assert row["mode"] == "shadow"
        assert row["stake"] == 10.0
        assert row["kelly_fraction"] == 0.02
        assert row["shadow_kelly_fraction"] is None

    def test_gate_zeroed_gap_shows_pre_zero_stake(self):
        # The coordinator zeroes kelly_fraction for a venue-/league-shadowed
        # gap (zero_live_kelly) and keeps the pre-zero value. The row shows
        # that would-be stake; kelly_fraction stays 0 so the portfolio ledger
        # and exposure guard still never size it.
        from evmax.agents.odds.ev_gap_agent import zero_live_kelly

        row = playlist.gap_to_dict(zero_live_kelly(_gap("PM", venue="polymarket_us", kelly=0.03)), 500.0)
        assert row["mode"] == "shadow"
        assert row["kelly_fraction"] == 0.0
        assert row["shadow_kelly_fraction"] == 0.03
        assert row["stake"] == 15.0

    def test_cash_cap_note_never_tags_a_shadow_row(self):
        # The cash cap scales live Kelly only; a shadow row's would-be stake is
        # never "capped by cash".
        from evmax.agents.odds.ev_gap_agent import zero_live_kelly

        rows = playlist.dashboard_play_dicts(
            _cycle([_gap("LIVEK", kelly=0.04), zero_live_kelly(_gap("SHK", kelly=0.04))]),
            500.0, cash_by_venue={"kalshi": 5.0},
        )
        by_id = {r["market_id"]: r for r in rows}
        assert by_id["LIVEK"].get("cash_capped") is True
        assert "cash_capped" not in by_id["SHK"]
        assert by_id["SHK"]["stake"] == 20.0

    def test_live_gap_stake_unchanged(self):
        row = playlist.gap_to_dict(_gap("LV", kelly=0.02), 500.0)
        assert row["mode"] == "live" and row["stake"] == 10.0

    def test_firewall_clear_but_zero_kelly_is_shadow_not_live(self):
        # A firewall-clear gap (nba ML on Kalshi) whose Kelly was zeroed
        # UPSTREAM — e.g. the coordinator scoped plays to another venue via the
        # bankroll-venue selection, or the exposure guard crowded the game out —
        # must NOT wear a live badge next to a $0 stake. Badge is shadow so the
        # display is coherent and live-first ordering sinks it below real plays.
        row = playlist.gap_to_dict(_gap("Z", kelly=0.0), 500.0)
        assert row["mode"] == "shadow"
        # No pre-zero Kelly recorded (e.g. exposure guard drop) → nothing to show.
        assert row["stake"] == 0.0
        # The raw fraction is still reported for diagnostics.
        assert row["kelly_fraction"] == 0.0

    def test_soccer_gap_carries_league_and_display(self):
        row = playlist.gap_to_dict(
            _gap("S", sector="soccer", league="epl", event_id="soccer::2026-07-08::a_vs_b"),
            500.0,
        )
        assert row["league"] == "epl"
        assert row["league_display"] == "Premier League"

    def test_diagnostics_and_sharp_only_appended_last(self):
        import json
        g = _gap("D")
        g.model_sources = "sharp"
        g.model_diagnostics = json.dumps(
            {"fired": {}, "gated": {"elo": {"conf": 0.3, "note": "thin"}}, "missing": ["form"]}
        )
        row = playlist.gap_to_dict(g, 500.0)
        assert row["sharp_only"] is True
        assert row["model_diagnostics"]["missing"] == ["form"]
        assert row["model_diagnostics"]["gated"]["elo"]["note"] == "thin"
        keys = list(row)
        assert keys[-3:] == ["venue_options", "model_diagnostics", "sharp_only"]
        assert keys.index("model_sources") < keys.index("venue_options")

    def test_model_row_not_sharp_only_and_bad_json_is_none(self):
        g = _gap("E")
        g.model_sources = "elo+form+sharp"
        g.model_diagnostics = "{not json"
        row = playlist.gap_to_dict(g, 500.0)
        assert row["sharp_only"] is False
        assert row["model_diagnostics"] is None

    def test_non_soccer_gap_has_null_league(self):
        row = playlist.gap_to_dict(_gap("N"), 500.0)
        assert row["league"] is None
        assert row["league_display"] is None

    def test_same_bet_on_two_venues_collapses_to_best_execution_row(self, monkeypatch):
        from evmax.settings import get_settings
        monkeypatch.setattr(get_settings(), "polymarket_us_live", True)
        rows = playlist.dashboard_play_dicts(
            _cycle([
                _gap("K", ev=0.04, venue="kalshi", event_id="nba::2026-07-08::lakers_vs_warriors"),
                _gap("P", ev=0.06, venue="polymarket_us", event_id="nba::2026-07-08::lakers_vs_warriors"),
            ]), 500.0,
        )
        assert len(rows) == 1
        assert rows[0]["market_id"] == "P"
        assert rows[0]["alt_venue"] == "kalshi" and rows[0]["alt_venue_price"] == 0.45
        assert [o["venue"] for o in rows[0]["venue_options"]] == ["polymarket_us", "kalshi"]
        assert rows[0]["venue_options"][0]["venue_options"] is None  # never recurses

    def test_cash_capped_rows_annotated(self):
        # Two live Kalshi legs request 0.05+0.03 = 0.08 * $1000 = $80 > $40 cash
        # → scaled AND tagged with the venue's cash so the UI can explain it.
        rows = playlist.dashboard_play_dicts(
            _cycle([
                _gap("A", ev=0.09, kelly=0.05),
                _gap("B", ev=0.06, kelly=0.03),
            ]),
            1000.0,
            cash_by_venue={"kalshi": 40.0},
        )
        assert all(r.get("cash_capped") for r in rows)
        assert all(r.get("cash_cap_usd") == 40.0 for r in rows)
        # Stakes are the scaled (fundable) amounts, summing to the $40 cash.
        assert round(sum(r["stake"] for r in rows), 2) == 40.0

    def test_uncapped_rows_have_no_cash_flag(self):
        rows = playlist.dashboard_play_dicts(
            _cycle([_gap("A", ev=0.09, kelly=0.02)]), 1000.0,  # $20 < $100
            cash_by_venue={"kalshi": 100.0},
        )
        assert "cash_capped" not in rows[0]

    def test_cash_cap_applied_when_known(self):
        rows = playlist.dashboard_play_dicts(
            _cycle([_gap("A", kelly=0.05), _gap("B", kelly=0.05, yes_team="warriors")]), 1000.0,
            cash_by_venue={"kalshi": 50.0},
        )
        assert sum(r["stake"] for r in rows) <= 50.0 + 1e-6


class TestFilterScanView:
    def _rows(self):
        today = date.today()
        return [
            {"market_id": "A", "event_date": today.isoformat(), "market_type": "moneyline"},
            {"market_id": "B", "event_date": (today + timedelta(days=1)).isoformat(), "market_type": "spread"},
            {"market_id": "C", "event_date": (today + timedelta(days=2)).isoformat(), "market_type": "moneyline"},
            {"market_id": "D", "event_date": today.isoformat(), "market_type": "map_handicap"},
            {"market_id": "E", "event_date": today.isoformat(), "market_type": "player_prop"},
            {"market_id": "F", "event_date": (today - timedelta(days=1)).isoformat(), "market_type": "total"},
        ]

    def test_default_window_is_today_and_tomorrow(self):
        out = playlist.filter_scan_view(self._rows(), placed_mids=set())
        assert [r["market_id"] for r in out] == ["A", "B"]

    def test_explicit_window_and_one_sided_bounds(self):
        rows = self._rows()
        today = date.today()
        d2 = (today + timedelta(days=2)).isoformat()
        assert [r["market_id"] for r in playlist.filter_scan_view(rows, d2, d2, set())] == ["C"]
        assert [r["market_id"] for r in playlist.filter_scan_view(rows, date_from=d2, placed_mids=set())] == ["C"]
        y = (today - timedelta(days=1)).isoformat()
        assert [r["market_id"] for r in playlist.filter_scan_view(rows, date_to=y, placed_mids=set())] == ["F"]

    def test_placed_markets_dropped_and_order_kept(self):
        out = playlist.filter_scan_view(self._rows(), placed_mids={"A"})
        assert [r["market_id"] for r in out] == ["B"]

    def test_placed_lookup_defaults_to_db(self, monkeypatch):
        monkeypatch.setattr(playlist, "placed_market_ids", lambda: {"B"})
        out = playlist.filter_scan_view(self._rows())
        assert [r["market_id"] for r in out] == ["A"]

    def test_default_scan_window(self):
        a, b = playlist.default_scan_window()
        assert a == date.today().isoformat()
        assert b == (date.today() + timedelta(days=1)).isoformat()


class TestAppUsesPlaylist:
    def test_gap_to_dict_alias_is_the_shared_function(self):
        from evmax.web import app as web_app
        assert web_app._gap_to_dict is playlist.gap_to_dict

    def test_run_dashboard_scan_returns_filtered_gaps(self, monkeypatch):
        from evmax.web import app as web_app

        seen = {}

        async def fake_unified(**kw):
            seen.update(kw)
            cycle = _cycle([_gap("A"), _gap("B", days=3)])
            return cycle, playlist.dashboard_play_dicts(cycle, kw["bankroll"]), []

        class _Plan:
            bankroll = 321.0
            source = "manual"
            selected_venues = None
            cash_by_venue = {}

        async def fake_plan(bankroll, venue):
            return _Plan()

        monkeypatch.setattr(web_app, "_run_unified_scan", fake_unified)
        monkeypatch.setattr("evmax.clients.balances.resolve_bankroll_plan", fake_plan)
        monkeypatch.setattr(playlist, "placed_market_ids", lambda: set())

        payload = asyncio.run(web_app.run_dashboard_scan(sectors_str="nba,wnba", bankroll=100, kelly=0.25))
        assert seen["sectors"] == ["nba", "wnba"]
        assert seen["bankroll"] == 321.0 and seen["kelly"] == 0.25
        assert seen["fan_out_portfolio_ids"] == []
        assert [g["market_id"] for g in payload["gaps"]] == ["A"]  # B is outside today+tomorrow
        assert payload["bankroll"] == 321.0 and payload["bankroll_source"] == "manual"
        assert payload["sectors"] == ["nba", "wnba"]

        payload = asyncio.run(web_app.run_dashboard_scan(fan_out_portfolios=False))
        assert seen["fan_out_portfolio_ids"] is None


class TestVenueShadowMarketTypes:
    """NFL totals: shadow on Kalshi (fails its own CLV gate), live on PolyUS."""

    @staticmethod
    def _spec():
        from evmax.categories import CategorySpec, MarketType

        # No season_window: the test must not depend on today's date.
        return CategorySpec(
            key="nfl", display_name="NFL",
            market_types=(MarketType.moneyline, MarketType.total),
            models=("sharp",), mode="live", resolver="none", status="wip",
            shadow_venue_market_types={"kalshi": ("total",)},
        )

    def _row(self, monkeypatch, venue):
        monkeypatch.setattr("evmax.modes.get_category", lambda k: self._spec())
        return playlist.gap_to_dict(
            _gap("TOT", sector="nfl", market_type="total", kelly=0.02, venue=venue,
                 yes_team="over", event_id="nfl::2026-10-04::a_vs_b"),
            500.0,
        )

    def test_kalshi_total_is_shadow_with_would_be_stake(self, monkeypatch):
        row = self._row(monkeypatch, "kalshi")
        assert row["mode"] == "shadow" and row["stake"] == 10.0

    def test_polyus_total_stays_live(self, monkeypatch):
        row = self._row(monkeypatch, "polymarket_us")
        assert row["mode"] == "live" and row["stake"] > 0


# ── tip_time (time-to-tip column) ──────────────────────────────────────────

def test_tip_time_iso_real_start_is_utc_iso():
    from datetime import timezone
    dt = datetime(2026, 10, 21, 23, 30, tzinfo=timezone.utc)
    assert playlist.tip_time_iso(dt) == "2026-10-21T23:30:00Z"


def test_tip_time_iso_none_and_noon_utc_anchor_are_unknown():
    from datetime import timezone
    assert playlist.tip_time_iso(None) is None
    # Kalshi-ticker date anchor (noon UTC) is a date, not a start time.
    assert playlist.tip_time_iso(datetime(2026, 10, 21, 12, 0, tzinfo=timezone.utc)) is None


def test_tip_time_iso_naive_treated_as_utc():
    assert playlist.tip_time_iso(datetime(2026, 10, 21, 19, 5)) == "2026-10-21T19:05:00Z"


def test_gap_to_dict_exposes_tip_time():
    from datetime import timezone
    g = _gap("m1")
    g.event_date = datetime(2026, 10, 21, 23, 30, tzinfo=timezone.utc)
    assert playlist.gap_to_dict(g, 500.0)["tip_time"] == "2026-10-21T23:30:00Z"


def test_open_bets_tip_time_from_row():
    from evmax.web.app import _tip_time_from_row
    assert _tip_time_from_row("2026-10-21 20:00:00", 90) == "2026-10-21T21:30:00Z"
    assert _tip_time_from_row("2026-10-21 20:00:00", 0) is None   # clamped = unknown
    assert _tip_time_from_row(None, 90) is None
    assert _tip_time_from_row("garbage", 90) is None
