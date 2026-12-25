"""Novig venue: public-catalog parsing, book pricing, the price store, the
watch-novig selection/refresh rules, and the cross-venue comparison."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from evmax.agents.cleanup import novig_watch
from evmax.agents.cleanup.resolver import clv_near_tip_ok
from evmax.clients import novig
from evmax.clients.novig import (
    best_bid,
    build_stubs,
    load_latest,
    price_stub,
    save_latest,
    split_event_teams,
    split_novig_id,
)
from evmax.models.market import MarketSource, MarketType, PredictionMarket
from evmax.models.odds import SharpBook, SharpOdds
from evmax.venue_compare import build_comparison, contract_sides, game_title, summarize

START = datetime(2026, 12, 13, 0, 30, tzinfo=timezone.utc)  # 19:30 ET on 12-12
GAME = "nba::2026-12-12::wizards_vs_hornets"
NOW = START - timedelta(hours=3)


def _event(status="OPEN_PREGAME", desc="Charlotte Hornets @ Washington Wizards"):
    return {"eventId": "e1", "description": desc, "league": "NBA", "status": status,
            "startsTs": int(START.timestamp() * 1000)}


def _market(mid, mtype, outcomes, strike=None, status="OPEN"):
    return {"marketId": mid, "eventId": "e1", "marketType": mtype, "strike": strike,
            "status": status, "volume": 1200,
            "outcomes": [{"outcomeId": oid, "name": name, "side": side} for oid, name, side in outcomes]}


ML = _market("m-ml", "MONEY", [("o-h", "WAS", "HOME"), ("o-a", "CHA", "AWAY")])
SPREAD = _market("m-sp", "SPREAD", [("s-h", "WAS +2.5", "HOME"), ("s-a", "CHA -2.5", "AWAY")], "2.5")
TOTAL = _market("m-tt", "TOTAL", [("t-o", "Over 215.5", "OVER"), ("t-u", "Under 215.5", "UNDER")], "215.5")


def _stubs(markets=(ML, SPREAD, TOTAL), events=None):
    return build_stubs("nba", events or [_event()], list(markets))


def _book(bids: dict[str, list[tuple[str, int]]]):
    return {"orders": {oid: [{"orderId": f"{oid}-{i}", "price": p, "qty": q}
                             for i, (p, q) in enumerate(levels)]
                       for oid, levels in bids.items()}}


# ---------------------------------------------------------------- parsing
class TestParsing:
    def test_split_event_teams(self):
        assert split_event_teams("Charlotte Hornets @ Washington Wizards") == (
            "Washington Wizards", "Charlotte Hornets")

    @pytest.mark.parametrize("desc", ["", "A vs B", "A @ B @ C", " @ B"])
    def test_split_event_teams_rejects_unparseable(self, desc):
        assert split_event_teams(desc) is None

    def test_moneyline_emits_one_contract_per_side(self):
        ml = [s for s in _stubs() if s.market.market_type == MarketType.moneyline]
        assert {(s.market.id, s.market.yes_team, s.yes_outcome_id, s.no_outcome_id) for s in ml} == {
            ("novig:m-ml:home", "wizards", "o-h", "o-a"),
            ("novig:m-ml:away", "hornets", "o-a", "o-h"),
        }
        m = ml[0].market
        assert m.source == MarketSource.novig and m.ticker == m.id
        assert (m.team_home, m.team_away, m.event_date) == ("wizards", "hornets", START)

    def test_spread_yes_is_home_at_its_own_handicap(self):
        (sp,) = [s for s in _stubs() if s.market.market_type == MarketType.spread]
        assert (sp.market.yes_team, sp.market.line) == ("wizards", 2.5)
        assert (sp.yes_outcome_id, sp.no_outcome_id) == ("s-h", "s-a")

    def test_spread_name_strike_disagreement_is_dropped(self):
        bad = _market("m-bad", "SPREAD", [("b-h", "WAS -2.5", "HOME"), ("b-a", "CHA +2.5", "AWAY")], "2.5")
        assert not [s for s in _stubs([bad]) if s.market.market_type == MarketType.spread]

    def test_total_yes_is_over(self):
        (tt,) = [s for s in _stubs() if s.market.market_type == MarketType.total]
        assert (tt.market.yes_team, tt.market.line, tt.yes_outcome_id) == ("over", 215.5, "t-o")

    def test_in_game_events_unknown_types_and_closed_markets_skipped(self):
        assert _stubs(events=[_event(status="OPEN_INGAME")]) == []
        props = _market("m-p", "POINTS", [("p-o", "Over 20.5", "OVER"), ("p-u", "Under", "UNDER")], "20.5")
        closed = dict(ML, status="CLOSED")
        assert _stubs([props, closed]) == []

    def test_split_novig_id(self):
        assert split_novig_id("novig:abc:home") == ("abc", "home")
        assert split_novig_id("novig:abc:no") == ("abc", None)
        assert split_novig_id("novig:abc:away:no") == ("abc", "away")
        assert split_novig_id("kalshi:X") == (None, None)


# ---------------------------------------------------------------- pricing
class TestPricing:
    def test_best_bid_takes_highest_level_and_sums_its_qty(self):
        orders = [{"price": "0.40", "qty": 100}, {"price": "0.45", "qty": 300},
                  {"price": "0.45", "qty": 200}, {"price": "bad", "qty": 5}, {"price": "0.5", "qty": 0}]
        assert best_bid(orders) == (0.45, 500.0)
        assert best_bid([]) is None

    def test_taker_price_is_one_minus_the_other_sides_best_bid(self):
        (home,) = [s for s in _stubs() if s.market.id == "novig:m-ml:home"]
        book = _book({"o-h": [("0.475", 1000)], "o-a": [("0.52", 2_000_000)]})
        m = price_stub(home, book)
        assert m.yes_price == pytest.approx(0.48)   # 1 − 0.52 (best Hornets bid)
        assert m.no_price == pytest.approx(0.525)   # 1 − 0.475 (best Wizards bid)
        assert m.yes_bid == pytest.approx(0.475) and m.no_bid == pytest.approx(0.52)
        # 2,000,000 contracts × $0.01 × 0.48
        assert m.yes_ask_depth_usd == pytest.approx(9600.0)

    def test_one_sided_book_is_not_priced(self):
        (home,) = [s for s in _stubs() if s.market.id == "novig:m-ml:home"]
        assert price_stub(home, _book({"o-h": [("0.47", 10)]})) is None
        assert price_stub(home, {}) is None

    def test_price_stubs_fetches_one_book_per_market(self):
        stubs = [s for s in _stubs() if s.market.market_type == MarketType.moneyline]
        calls = []

        class Fake(novig.NovigClient):
            async def get_book(self, market_id):
                calls.append(market_id)
                return _book({"o-h": [("0.47", 10)], "o-a": [("0.51", 10)]})

        priced = asyncio.run(Fake().price_stubs(stubs))
        assert calls == ["m-ml"]
        assert {m.yes_team: m.yes_price for m in priced} == {
            "wizards": pytest.approx(0.49), "hornets": pytest.approx(0.53)}


# ---------------------------------------------------------------- store
class TestStore:
    def _priced(self, fetched_at, start=START, mid="novig:m-ml:home"):
        return PredictionMarket(
            id=mid, ticker=mid, source=MarketSource.novig, sector="nba", yes_price=0.48,
            no_price=0.53, team_home="wizards", team_away="hornets", yes_team="wizards",
            event_date=start, fetched_at=fetched_at,
        )

    def test_save_and_load_respects_max_age_and_start(self):
        now = datetime.now(timezone.utc)
        fresh = self._priced(now - timedelta(seconds=60), start=now + timedelta(hours=2))
        stale = self._priced(now - timedelta(hours=1), start=now + timedelta(hours=2), mid="novig:m2:home")
        save_latest("nba", [fresh, stale])
        assert [m.id for m in load_latest("nba", 900)] == [fresh.id]
        assert len(load_latest("nba", 7200)) == 2

    def test_save_merges_by_id_and_drops_started_games(self):
        now = datetime.now(timezone.utc)
        save_latest("nba", [self._priced(now, start=now + timedelta(hours=2))])
        save_latest("nba", [self._priced(now, start=now - timedelta(minutes=1), mid="novig:old:home")])
        assert [m.id for m in load_latest("nba", 900)] == ["novig:m-ml:home"]

    def test_readonly_mode_never_writes(self, monkeypatch):
        monkeypatch.setenv("EVMAX_DB_READONLY", "1")
        now = datetime.now(timezone.utc)
        save_latest("nba", [self._priced(now, start=now + timedelta(hours=2))])
        assert load_latest("nba", 900) == []

    def test_missing_or_corrupt_store_reads_empty(self):
        assert load_latest("nhl", 900) == []
        path = novig._store_path("nhl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not json")
        assert load_latest("nhl", 900) == []

    def test_odds_agent_reads_the_store(self):
        from evmax.agents.base import AgentRequest
        from evmax.agents.odds.novig_agent import NovigOddsAgent

        now = datetime.now(timezone.utc)
        save_latest("nba", [self._priced(now, start=now + timedelta(hours=2))])
        resp = asyncio.run(NovigOddsAgent().run(AgentRequest(sector="nba", correlation_id="t")))
        assert [m.id for m in resp.data] == ["novig:m-ml:home"]


# ---------------------------------------------------------------- watch-novig rules
def _sharp(event_id, a, b, pa, spread=None, total=None, p_over=None):
    return SharpOdds(
        event_id=event_id, book=SharpBook.pinnacle, sector="nba",
        outcome_a_label=a, outcome_b_label=b, outcome_a_decimal=1 / pa, outcome_b_decimal=1 / (1 - pa),
        true_prob_a=pa, true_prob_b=1 - pa, spread_line=spread, total_line=total,
        true_prob_over=p_over, true_prob_under=None if p_over is None else 1 - p_over,
        event_date=START,
    )


ML_SHARP = _sharp(GAME, "Washington Wizards", "Charlotte Hornets", 0.48)
# Pinnacle's outcome_a lays points: Hornets −2.5 ⇔ Wizards +2.5, the Novig YES contract.
SPREAD_SHARP = _sharp(GAME + "::spread", "Charlotte Hornets", "Washington Wizards", 0.46, spread=-2.5)
TOTAL_SHARP = _sharp(GAME + "::total::215.5", "Over", "Under", 0.5, total=215.5, p_over=0.5)


class TestWatchRules:
    def test_refresh_interval_tightens_toward_start(self):
        assert novig_watch.refresh_interval_secs(0.5) == 300
        assert novig_watch.refresh_interval_secs(10) == 900
        assert novig_watch.refresh_interval_secs(48) == 3600

    def test_select_keeps_direct_pinnacle_prices_only(self):
        sel = novig_watch.select_stubs("nba", _stubs(), [ML_SHARP, SPREAD_SHARP, TOTAL_SHARP])
        assert {s.market.id for s in sel} == {
            "novig:m-ml:home", "novig:m-ml:away", "novig:m-sp", "novig:m-tt"}
        assert {s.market.event_id for s in sel if s.market.market_type == MarketType.moneyline} == {GAME}

    def test_select_rejects_non_exact_rungs(self):
        other_total = _sharp(GAME + "::total::214.5", "Over", "Under", 0.5, total=214.5, p_over=0.5)
        other_spread = _sharp(GAME + "::spread", "Charlotte Hornets", "Washington Wizards", 0.5, spread=-3.5)
        sel = novig_watch.select_stubs("nba", _stubs(), [ML_SHARP, other_spread, other_total])
        assert {s.market.market_type for s in sel} == {MarketType.moneyline}

    def test_moneyline_matched_to_a_spread_record_is_not_selected(self):
        sel = novig_watch.select_stubs("nba", _stubs([ML]), [SPREAD_SHARP])
        assert sel == []

    def test_rungs_capped_per_game_nearest_fifty_fifty_first(self):
        totals = [_market(f"m-t{x}", "TOTAL", [(f"o{x}", f"Over {x}", "OVER"), (f"u{x}", f"Under {x}", "UNDER")], str(x))
                  for x in (211.5, 213.5, 215.5, 217.5, 219.5)]
        sharps = [_sharp(f"{GAME}::total::{x}", "Over", "Under", 0.5, total=x, p_over=0.5 + (x - 215.5) / 40)
                  for x in (211.5, 213.5, 215.5, 217.5, 219.5)]
        sel = novig_watch.select_stubs("nba", _stubs(totals), sharps, max_rungs=3)
        assert sorted(s.market.line for s in sel) == [213.5, 215.5, 217.5]

    def test_due_and_budget(self):
        stubs = _stubs()
        last = {"novig:m-ml:home": NOW - timedelta(seconds=100)}   # 3 h out → 900 s interval
        due = novig_watch.due_stubs(stubs, last, NOW)
        assert "novig:m-ml:home" not in {s.market.id for s in due}
        assert novig_watch.due_stubs(stubs, {}, START + timedelta(minutes=1)) == []   # started
        chosen = novig_watch.take_budget(_stubs(), budget=2)
        # both moneyline sides share ONE book, so budget 2 = the moneyline book + one more
        assert len({s.novig_market_id for s in chosen}) == 2
        assert {"novig:m-ml:home", "novig:m-ml:away"} <= {s.market.id for s in chosen}


class TestTrackedPicks:
    """A logged pick is followed to the start after the main line leaves it."""

    LOGGED = {"novig:m-tt": GAME + "::total::215.5"}

    def test_logged_rung_dropped_by_selection_is_tracked(self):
        moved = _sharp(GAME + "::total::212.5", "Over", "Under", 0.5, total=212.5, p_over=0.5)
        stubs = _stubs()
        selected = novig_watch.select_stubs("nba", stubs, [ML_SHARP, moved])
        assert "novig:m-tt" not in {s.market.id for s in selected}
        tracked = novig_watch.tracked_stubs(stubs, selected, self.LOGGED)
        assert [(s.market.id, s.market.event_id) for s in tracked] == list(self.LOGGED.items())

    def test_selected_pick_is_not_duplicated(self):
        stubs = _stubs()
        selected = novig_watch.select_stubs("nba", stubs, [TOTAL_SHARP])
        assert novig_watch.tracked_stubs(stubs, selected, self.LOGGED) == []

    def test_logged_picks_are_fetched_before_the_budget_runs_out(self):
        chosen = novig_watch.take_budget(_stubs(), budget=1, first=frozenset({"novig:m-tt"}))
        assert [s.market.id for s in chosen] == ["novig:m-tt"]

    def test_open_logged_ids(self, tmp_path, monkeypatch):
        from evmax.agents.cleanup import db

        monkeypatch.setattr(db, "DB_PATH", tmp_path / "predictions.db")
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        rows = [  # market_id, venue, event_date, voided, void_reason, outcome
            ("novig:open:no", "novig", today, 0, None, None),
            ("novig:ml:home", "novig", today, 0, None, None),
            ("novig:reverted", "novig", today, 1, "stale_reverted", None),
            ("novig:cancelled", "novig", today, 1, None, None),
            ("novig:done", "novig", today, 0, None, 1),
            ("novig:old", "novig", "2026-01-01", 0, None, None),
            ("kalshi:K", "kalshi", today, 0, None, None),
        ]
        with db.get_connection() as conn:
            for mid, venue, day, voided, reason, outcome in rows:
                conn.execute(
                    """INSERT INTO ev_predictions (scan_date, market_id, event_id, sector,
                       yes_team, market_type, event_date, ev_pct, kelly_fraction,
                       kalshi_yes_price, sharp_true_prob, blended_true_prob, venue,
                       voided, void_reason)
                       VALUES (?,?,'ev','nba','t','total',?,0.1,0,0.5,0.5,0.5,?,?,?)""",
                    (day, mid, day, venue, voided, reason),
                )
                if outcome is not None:
                    conn.execute(
                        "INSERT INTO ev_outcomes (market_id, event_id, event_date, sector,"
                        " yes_team, outcome) VALUES (?,'ev',?,'nba','t',?)", (mid, day, outcome))
        assert novig_watch.open_logged_ids() == {
            "novig:open": "ev", "novig:ml:home": "ev", "novig:reverted": "ev"}

    def test_db_errors_never_cost_the_sweep(self, monkeypatch):
        def boom():
            raise RuntimeError("locked")

        monkeypatch.setattr("evmax.agents.cleanup.db.get_connection", boom)
        monkeypatch.setattr("evmax.archiver._get_connection", boom)
        assert novig_watch.open_logged_ids() == {}
        assert novig_watch.last_archived(["novig:x"]) == {}

    def test_sweep_archives_the_tracked_pick_but_hides_it_from_the_scan(
        self, tmp_path, monkeypatch,
    ):
        from evmax import archiver

        monkeypatch.setattr(archiver, "DB_PATH", tmp_path / "archive.db")
        monkeypatch.setattr(novig_watch, "open_logged_ids", lambda: self.LOGGED)
        start = datetime.now(timezone.utc) + timedelta(hours=1)
        event = dict(_event(), startsTs=int(start.timestamp() * 1000))

        class FakeNovig:
            books: list[str] = []

            async def get_catalog(self, sector, horizon):
                return [event], [ML, TOTAL]

            async def price_stubs(self, stubs):
                self.books += sorted({s.novig_market_id for s in stubs})
                return [s.market.model_copy(update={
                    "yes_bid": 0.45, "fetched_at": datetime.now(timezone.utc)}) for s in stubs]

        class FakePinnacle:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return None

            async def get_odds(self, sector):
                day = start.astimezone(ZoneInfo("America/New_York")).date()
                return [ML_SHARP.model_copy(update={
                    "event_id": f"nba::{day}::wizards_vs_hornets", "event_date": start})]

        monkeypatch.setattr("evmax.clients.esports_pinnacle.PinnacleGuestClient", FakePinnacle)
        client = FakeNovig()
        stats = asyncio.run(novig_watch.run_sweep(["nba"], novig=client))
        assert stats.sectors["nba"]["tracked"] == 1
        assert {m.id for m in load_latest("nba", 900)} == {"novig:m-ml:home", "novig:m-ml:away"}
        assert "novig:m-tt" in novig_watch.last_archived(["novig:m-tt"])
        # Refreshed on the same schedule: a second sweep right away fetches nothing.
        client.books.clear()
        asyncio.run(novig_watch.run_sweep(["nba"], novig=client))
        assert client.books == []


# ---------------------------------------------------------------- comparison
def _venue(source, mid, mtype, yes_team, yes, no, line=None):
    return PredictionMarket(
        id=mid, ticker=mid, source=source, sector="nba", market_type=mtype, yes_team=yes_team,
        yes_price=yes, no_price=no, line=line, team_home="wizards", team_away="hornets",
        event_date=START,
    )


class TestComparison:
    def test_contract_sides_flip_the_no_side(self):
        m = _venue(MarketSource.kalshi, "k1", MarketType.spread, "hornets", 0.55, 0.47, line=-2.5)
        keys = {k: (label, ask) for k, label, _f, ask in contract_sides(m, 0.54)}
        assert keys[("spread", "hornets", -2.5)] == ("Hornets -2.5", 0.55)
        assert keys[("spread", "wizards", 2.5)] == ("Wizards +2.5", 0.47)

    def test_same_bet_lines_up_across_venues_with_fees(self):
        markets = [
            _venue(MarketSource.kalshi, "kalshi:K-WAS", MarketType.moneyline, "wizards", 0.50, 0.52),
            _venue(MarketSource.polymarket_us, "polymarket_us:p:was", MarketType.moneyline, "wizards", 0.49, 0.53),
            _venue(MarketSource.novig, "novig:m-ml:home", MarketType.moneyline, "wizards", 0.48, 0.525),
        ]
        rows = build_comparison("nba", markets, [ML_SHARP], now=NOW)
        wiz = next(r for r in rows if r.outcome == "Wizards ML")
        assert wiz.event == "Wizards vs Hornets"
        assert wiz.fair == pytest.approx(0.48)
        assert wiz.quotes["kalshi"].cost == pytest.approx(0.50 + 0.07 * 0.25)
        assert wiz.quotes["novig"].cost == pytest.approx(0.48 + 0.03 * 0.48 * 0.52)
        assert wiz.best.venue == "novig"
        hor = next(r for r in rows if r.outcome == "Hornets ML")
        assert hor.fair == pytest.approx(0.52) and set(hor.quotes) == {"kalshi", "polymarket_us", "novig"}
        s = summarize(rows)
        assert s.multi_venue == 2 and s.cheapest.get("novig", 0) >= 1

    def test_started_games_and_spread_records_never_price_a_moneyline(self):
        m = _venue(MarketSource.kalshi, "k", MarketType.moneyline, "wizards", 0.03, 0.98)
        assert build_comparison("nba", [m], [ML_SHARP], now=START + timedelta(minutes=5)) == []
        assert build_comparison("nba", [m], [SPREAD_SHARP], now=NOW) == []

    def test_game_title(self):
        assert game_title("nba::2026-12-12::76ers_vs_magic") == "76ers vs Magic"


def test_novig_rows_may_take_a_near_tip_close():
    assert clv_near_tip_ok(0, "novig:m-ml:home") is True
    assert clv_near_tip_ok(0, "polymarket_us:slug") is True
    assert clv_near_tip_ok(0, "KXNBAGAME-X") is False


@pytest.mark.parametrize("sector", ["ncaab", "ncaaw"])
@pytest.mark.parametrize("novig_name,canonical", [
    ("Southeastern Louisiana", "se louisiana"),
    ("Maryland-Eastern Shore", "maryland eastern shore"),
])
def test_novig_college_spellings_resolve(sector, novig_name, canonical):
    from evmax.matching.engine import MatchingEngine

    assert MatchingEngine().normalizer_for(sector).normalize(novig_name) == canonical
