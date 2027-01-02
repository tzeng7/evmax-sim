"""Pinnacle momentum paper recorder: cache timing, move detection, Novig pricing,
the pre-registered entry rule, closing score and two-look verdict."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from typer.testing import CliRunner

from evmax.agents.cleanup import momentum_watch as mw
from evmax.agents.cleanup.momentum_watch import Contract, Fair, MomentumRecorder, Move
from evmax.clients.novig import build_stubs, price_stub
from evmax.fees import novig_fee_prob
from evmax.models.odds import SharpBook, SharpOdds

NOW = datetime(2026, 12, 30, 20, 0, tzinfo=timezone.utc)
START = NOW + timedelta(hours=4)
GAME = "nba::2026-12-30::wizards_vs_hornets"

EVENT = {"eventId": "e1", "description": "Charlotte Hornets @ Washington Wizards",
         "status": "OPEN_PREGAME", "startsTs": int(START.timestamp() * 1000)}


def _market(mid, mtype, outcomes, strike=None):
    return {"marketId": mid, "eventId": "e1", "marketType": mtype, "strike": strike, "status": "OPEN",
            "outcomes": [{"outcomeId": o, "name": n, "side": s} for o, n, s in outcomes]}


MARKETS = [
    _market("ml", "MONEY", [("h", "WAS", "HOME"), ("a", "CHA", "AWAY")]),
    _market("sp", "SPREAD", [("sh", "WAS +2.5", "HOME"), ("sa", "CHA -2.5", "AWAY")], "2.5"),
    _market("tt", "TOTAL", [("o", "Over 215.5", "OVER"), ("u", "Under 215.5", "UNDER")], "215.5"),
]
STUBS = {s.market.id: s for s in build_stubs("nba", [EVENT], MARKETS)}


def _sharp(suffix="", **kw):
    base = dict(sector="nba", event_id=GAME + suffix, book=SharpBook.pinnacle,
                outcome_a_label="Washington Wizards", outcome_b_label="Charlotte Hornets",
                outcome_a_decimal=2.0, outcome_b_decimal=2.0, true_prob_a=0.5, true_prob_b=0.5,
                margin=0.03, event_date=START)
    return SharpOdds(**{**base, **kw})


def _book(**bids):
    return {"orders": {k: [{"price": p, "qty": q}] for k, (p, q) in bids.items()}}


class TestCacheState:
    def test_age_and_time_left(self):
        as_of, left = mw.cache_state(
            {"Cache-Control": "public, max-age=905, must-revalidate", "Age": "300"}, NOW)
        assert (as_of, left) == (NOW - timedelta(seconds=300), 605)

    def test_missing_or_bad_headers_fall_back(self):
        assert mw.cache_state({}, NOW) == (NOW, 900)
        assert mw.cache_state({"age": "x", "cache-control": "max-age=y"}, NOW) == (NOW, 900)


class TestFairContracts:
    def test_each_side_gets_its_own_probability(self):
        sharp = [
            _sharp(true_prob_a=0.44, true_prob_b=0.56),
            # outcome_a lays the points: Hornets -2.5 covers 53%, so Wizards +2.5 is 47%.
            _sharp("::spread", outcome_a_label="Charlotte Hornets", outcome_b_label="Washington Wizards",
                   true_prob_a=0.53, true_prob_b=0.47, spread_line=-2.5),
            _sharp("::total::215.5", outcome_a_label="over", outcome_b_label="under",
                   true_prob_a=0.0, true_prob_b=0.0, true_prob_over=0.51, true_prob_under=0.49,
                   total_line=215.5),
        ]
        got = {c.id: c.fair_yes for c in mw.fair_contracts("nba", list(STUBS.values()), sharp)}
        assert got == pytest.approx({
            "novig:ml:home": 0.44, "novig:ml:away": 0.56, "novig:sp": 0.47, "novig:tt": 0.51})


class TestFindMoves:
    def _find(self, cid, before, after, gap=15, now=NOW):
        c = Contract(STUBS[cid], after)
        return mw.find_moves([c], {cid: Fair(before, NOW - timedelta(minutes=gap))}, NOW, now)

    def test_rise_is_yes(self):
        (m,) = self._find("novig:ml:home", 0.50, 0.523)
        assert m.side == "yes" and m.size_pp == pytest.approx(2.3)

    def test_total_fall_is_a_rise_in_no(self):
        (m,) = self._find("novig:tt", 0.52, 0.50)
        assert (m.side, m.before, m.after) == ("no", pytest.approx(0.48), pytest.approx(0.50))

    def test_moneyline_fall_is_left_to_the_mirror_contract(self):
        assert self._find("novig:ml:home", 0.52, 0.50) == []

    def test_threshold_is_inclusive(self):
        assert len(self._find("novig:ml:home", 0.50, 0.51)) == 1
        assert self._find("novig:ml:home", 0.50, 0.509) == []

    @pytest.mark.parametrize("gap", [0, 36, -5])
    def test_same_copy_long_gap_or_older_copy_is_not_a_move(self, gap):
        assert self._find("novig:ml:home", 0.50, 0.55, gap=gap) == []

    def test_too_close_to_the_start(self):
        assert self._find("novig:ml:home", 0.50, 0.55, now=START - timedelta(minutes=14)) == []


class TestMovesToLookAt:
    def _move(self, i, size, game, baseline, age_min=20):
        market = STUBS["novig:tt"].market.model_copy(update={"id": f"m{i}", "event_id": f"{game}::total::{i}"})
        stub = type(STUBS["novig:tt"])(f"m{i}", "o", "u", market)
        return Move(Contract(stub, 0.5), "yes", 0.5 - size / 100, 0.5, NOW, NOW, baseline,
                    None if baseline is None else (NOW - timedelta(minutes=age_min)).isoformat())

    def test_usable_baseline_first_and_no_game_hogs_the_budget(self):
        hog = [self._move(i, 9, "g1", None) for i in range(30)]
        good = self._move(99, 1, "g2", 0.5)
        got = mw.moves_to_look_at(hog + [good])
        assert got[0] is good and len(got) == 1 + mw.MAX_BOOKS_PER_GAME

    def test_a_stale_earlier_ask_does_not_outrank_a_usable_one(self):
        stale = [self._move(i, 3, "g1", 0.5, age_min=300) for i in range(3)]
        good = self._move(99, 1, "g1", 0.5)
        assert mw.moves_to_look_at(stale + [good])[0] is good

    def test_total_budget(self):
        assert len(mw.moves_to_look_at([self._move(i, 2, f"g{i}", 0.5) for i in range(50)])) == mw.MAX_BOOKS_PER_POLL


def test_spreads_are_left_out_where_only_the_main_line_is_parsed():
    stubs = [s for s in build_stubs("nhl", [{**EVENT, "description": "Boston Bruins @ Edmonton Oilers"}],
                                    [_market("p", "SPREAD", [("h", "EDM -1.5", "HOME"), ("a", "BOS +1.5", "AWAY")], "-1.5")])]
    sharp = [SharpOdds(sector="nhl", event_id="nhl::2026-12-30::edmonton_oilers_vs_boston_bruins::spread",
                       book=SharpBook.pinnacle, outcome_a_label="Edmonton Oilers", outcome_b_label="Boston Bruins",
                       outcome_a_decimal=2.5, outcome_b_decimal=1.6, true_prob_a=0.4, true_prob_b=0.6,
                       margin=0.03, event_date=START, spread_line=-1.5)]
    assert stubs and mw.fair_contracts("nhl", stubs, sharp) == []


class TestQuote:
    def test_each_side_buys_against_the_other_outcomes_bid(self):
        book = _book(o=(0.48, 20_000), u=(0.49, 10_000))
        assert mw.side_quote(STUBS["novig:tt"], "yes", book) == (0.51, 51.0)
        assert mw.side_quote(STUBS["novig:tt"], "no", book) == (0.52, 104.0)

    def test_yes_side_agrees_with_the_scanner_pricing(self):
        book = _book(h=(0.40, 5_000), a=(0.57, 30_000))
        priced = price_stub(STUBS["novig:ml:home"], book)
        assert mw.side_quote(STUBS["novig:ml:home"], "yes", book) == (
            priced.yes_price, priced.yes_ask_depth_usd)

    def test_empty_side_or_book(self):
        assert mw.side_quote(STUBS["novig:tt"], "yes", _book(o=(0.48, 100))) is None
        assert mw.side_quote(STUBS["novig:tt"], "yes", None) is None

    def test_edge_is_net_of_the_novig_fee(self):
        assert mw.edge_pp(0.53, 0.50) == pytest.approx(3.0 - 0.75)


# -------------------------------------------------------------- recorder loop

class FakePinnacle:
    """Serves one cached moneyline copy; parsing is the real client's."""

    def __init__(self, clock):
        from evmax.clients.esports_pinnacle import PinnacleGuestClient

        self._real, self._clock = PinnacleGuestClient(), clock
        self.price, self.age, self.paths = (100, -110), 0, []
        self._last_response_headers: dict = {}

    async def _get(self, path, params=None):
        self.paths.append(path)
        if path.endswith("/matchups"):
            return [{"id": 7, "type": "matchup", "parentId": None, "league": {"id": 487},
                     "startTime": START.isoformat().replace("+00:00", "Z"),
                     "participants": [{"alignment": "home", "name": "Washington Wizards"},
                                      {"alignment": "away", "name": "Charlotte Hornets"}]},
                    {"id": 8, "type": "matchup", "parentId": None, "league": {"id": 487},
                     "startTime": START.isoformat(), "participants": []}]
        self._last_response_headers = {"cache-control": "max-age=900", "age": str(self.age)}
        home, away = self.price
        return [{"matchupId": 7, "type": "moneyline", "period": 0, "status": "open", "key": "s;0;m",
                 "prices": [{"designation": "home", "price": home}, {"designation": "away", "price": away}]}]

    async def _fetch_matchup_odds(self, m, sector, markets_override=None):
        assert markets_override, "an empty override would trigger one HTTP call per game"
        return await self._real._fetch_matchup_odds(m, sector, markets_override=markets_override)


class FakeNovig:
    def __init__(self):
        self.book, self.calls = _book(h=(0.48, 90_000), a=(0.51, 90_000)), 0

    async def get_catalog(self, sector, horizon):
        return [EVENT], MARKETS

    async def get_book(self, mid):
        self.calls += 1
        return self.book


@pytest.fixture
def rig(tmp_path, monkeypatch):
    clock = {"t": NOW}
    novig, conn = FakeNovig(), mw.connect(tmp_path / "m.db")
    pin = FakePinnacle(clock)
    stored = price_stub(STUBS["novig:ml:home"], novig.book).model_copy(
        update={"fetched_at": NOW - timedelta(minutes=5)})
    monkeypatch.setattr(mw, "_read_store", lambda _p: list(rig_store))
    rig_store = [stored]
    rec = MomentumRecorder(conn, novig, pin, ("nba",), now=lambda: clock["t"])
    rec.store = rig_store
    yield rec, pin, novig, conn, clock
    conn.close()


def _poll(rec):
    return asyncio.run(rec.poll("nba"))


def test_move_is_recorded_looked_at_followed_and_scored(rig):
    rec, pin, novig, conn, clock = rig
    wait, n = _poll(rec)
    assert (n, novig.calls) == (0, 0) and wait == pytest.approx(902)

    clock["t"], pin.price = NOW + timedelta(minutes=15), (-125, 115)   # Wizards steam
    _, n = _poll(rec)
    assert (n, novig.calls) == (1, 1)
    (e,) = mw.entries(conn, clock["t"])
    assert (e.game, e.ask, e.clv_pp, e.started) == (GAME, 0.49, None, False)
    assert e.move_pp > 2 and e.outcome == "wizards ML"

    novig.book = _book(h=(0.52, 90_000), a=(0.44, 90_000))      # Novig catches up
    for step in (2, 3):
        clock["t"] += timedelta(minutes=step)
        asyncio.run(rec.run_follow_ups())
    (e,) = mw.entries(conn, clock["t"])
    assert set(e.later_edges) == {2, 5} and all(v < 0 for v in e.later_edges.values())
    assert len(rec.follow_ups) == 1

    clock["t"], pin.price = START - timedelta(minutes=10), (-120, 110)
    _poll(rec)
    close = conn.execute("SELECT fair_yes FROM fairs WHERE contract_id='novig:ml:home'").fetchone()[0]
    (e,) = mw.entries(conn, START + timedelta(minutes=1))
    assert e.clv_pp == pytest.approx((close - 0.49 - novig_fee_prob(0.49)) * 100)


def test_an_ask_stored_between_the_two_copies_is_not_the_baseline(rig):
    """Novig may already have followed Pinnacle by then (review finding, 2026-12-29)."""
    rec, pin, _novig, conn, clock = rig
    _poll(rec)
    rec.store[0] = rec.store[0].model_copy(
        update={"yes_price": 0.55, "fetched_at": NOW + timedelta(minutes=8)})
    clock["t"], pin.price = NOW + timedelta(minutes=15), (-125, 115)
    _poll(rec)
    row = conn.execute("SELECT baseline_ask, baseline_at FROM moves").fetchone()
    assert tuple(row) == (0.49, (NOW - timedelta(minutes=5)).isoformat())


def test_a_follow_up_missed_during_sleep_is_dropped(rig):
    rec, pin, _novig, conn, clock = rig
    _poll(rec)
    clock["t"], pin.price = NOW + timedelta(minutes=15), (-125, 115)
    _poll(rec)
    clock["t"] += timedelta(hours=2)
    asyncio.run(rec.run_follow_ups())
    assert rec.follow_ups == []
    assert conn.execute("SELECT COUNT(*) FROM looks WHERE minutes_after > 0").fetchone()[0] == 0


def test_an_older_cached_copy_never_overwrites_a_newer_one(rig):
    rec, pin, _novig, conn, clock = rig
    _poll(rec)
    before = conn.execute("SELECT fair_yes, as_of FROM fairs ORDER BY contract_id").fetchall()
    clock["t"], pin.age, pin.price = NOW + timedelta(minutes=1), 600, (-200, 180)
    _, n = _poll(rec)
    assert n == 0
    assert [tuple(r) for r in conn.execute("SELECT fair_yes, as_of FROM fairs ORDER BY contract_id")] == \
        [tuple(r) for r in before]


def test_failed_book_fetch_is_not_recorded_as_an_empty_book(rig):
    rec, pin, novig, conn, clock = rig
    _poll(rec)
    clock["t"], pin.price, novig.book = NOW + timedelta(minutes=15), (-125, 115), None
    _poll(rec)
    assert conn.execute("SELECT COUNT(*) FROM moves").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM looks").fetchone()[0] == 0


# ------------------------------------------------------------- entry rule

def _copy(conn, cid, fair, at, start):
    conn.execute("INSERT INTO fair_history VALUES (?,?,?,?)", (cid, at.isoformat(), fair, start.isoformat()))


def _row(conn, *, game=GAME, side="yes", ask=0.50, depth=500.0, fair=0.53, before=0.51,
         base=0.50, base_min=-20, look=NOW, start=START, close=0.55, close_min=-10, mt="moneyline"):
    cid = f"c-{game}-{conn.execute('SELECT COUNT(*) FROM moves').fetchone()[0]}"
    cur = conn.execute(
        """INSERT INTO moves (sector, game, contract_id, side, market_type, title, outcome, line, start_at,
             fair_before, fair_after, before_as_of, after_as_of, baseline_ask, baseline_at)
           VALUES ('nba',?,?,?,?,'A @ B','x',NULL,?,?,?,?,?,?,?)""",
        (game, cid, side, mt, start.isoformat(), before, fair,
         (look - timedelta(minutes=15)).isoformat(), look.isoformat(), base,
         None if base is None else (look + timedelta(minutes=base_min)).isoformat()))
    conn.execute("INSERT INTO looks VALUES (?,0,?,?,?,?)",
                 (cur.lastrowid, look.isoformat(), ask, depth, mw.edge_pp(fair, ask)))
    if close is not None:
        _copy(conn, cid, close, start + timedelta(minutes=close_min), start)


AFTER = START + timedelta(hours=1)


@pytest.fixture
def conn(tmp_path):
    c = mw.connect(tmp_path / "m.db")
    yield c
    c.close()


class TestEntryRule:
    def test_qualifies_and_scores(self, conn):
        _row(conn)
        (e,) = mw.entries(conn, AFTER)
        assert e.clv_pp == pytest.approx(5.0 - 0.75)

    def test_no_side_scores_against_the_complement(self, conn):
        _row(conn, side="no", mt="total", close=0.45)
        (e,) = mw.entries(conn, AFTER)
        assert e.clv_pp == pytest.approx(5.0 - 0.75)

    @pytest.mark.parametrize("bad", [
        dict(fair=0.5120, before=0.50), dict(before=0.525), dict(depth=49.0),
        dict(look=START - timedelta(minutes=14)),
    ])
    def test_edge_move_depth_and_lead_gates(self, conn, bad):
        _row(conn, **bad)
        assert mw.entries(conn, AFTER) == []

    @pytest.mark.parametrize("bad", [
        dict(base=0.494), dict(base=None), dict(base_min=-46), dict(base_min=-10),
    ])
    def test_unmoved_condition(self, conn, bad):
        """Venue already moved, no earlier price, a stale one, or one stored between the two copies."""
        _row(conn, **bad)
        assert mw.entries(conn, AFTER) == []
        assert len(mw.entries(conn, AFTER, require_unmoved=False)) == 1

    def test_first_qualifying_look_per_game(self, conn):
        _row(conn, ask=0.49, base=0.49, look=NOW + timedelta(minutes=30))
        _row(conn, depth=1.0, look=NOW - timedelta(minutes=30))
        _row(conn, ask=0.50, look=NOW)
        assert [e.ask for e in mw.entries(conn, AFTER)] == [0.50]

    @pytest.mark.parametrize("bad", [dict(close_min=-46), dict(close_min=1), dict(close=None),
                                     dict(look=START - timedelta(minutes=20), close_min=-25)])
    def test_no_valid_close_means_no_score(self, conn, bad):
        _row(conn, **bad)
        (e,) = mw.entries(conn, AFTER)
        assert e.started and e.clv_pp is None

    def test_a_slipped_start_keeps_the_last_copy_before_the_real_start(self, conn):
        _row(conn, close=0.55)
        slipped = START + timedelta(minutes=10)
        _copy(conn, f"c-{GAME}-0", 0.56, START + timedelta(minutes=5), slipped)
        _copy(conn, f"c-{GAME}-0", 0.90, slipped + timedelta(minutes=5), slipped)   # in play
        (e,) = mw.entries(conn, AFTER)
        assert e.clv_pp == pytest.approx(6.0 - 0.75) and e.start_at == slipped.isoformat()

    def test_entries_come_back_in_start_order(self, conn):
        _row(conn, game="late", start=START + timedelta(hours=2))
        _row(conn, game="early", look=NOW + timedelta(minutes=5))
        assert [e.game for e in mw.entries(conn, AFTER)] == ["early", "late"]


class TestVerdict:
    GOOD = [1.0, 0.5]           # mean 0.75, tiny spread
    NOISY = [10.0, -9.0]        # mean 0.5, z well under the bound

    def test_collecting(self):
        assert mw.verdict([])[0] == mw.verdict([1.0])[0] == mw.verdict(self.GOOD * 24)[0] == "COLLECTING"

    def test_first_look(self):
        assert mw.verdict(self.GOOD * 25)[0] == "PASS"
        assert mw.verdict(self.NOISY * 25)[0] == "CONTINUE"
        assert mw.verdict([-1.0] * 50)[0] == "FAIL"

    def test_no_peeking_between_looks(self):
        assert mw.verdict(self.NOISY * 25 + [5.0] * 49)[0] == "CONTINUE"
        assert mw.verdict([-1.0] * 50 + [9.0] * 50)[0] == "FAIL"

    def test_final_look(self):
        assert mw.verdict(self.NOISY * 25 + [5.0] * 50)[0] == "PASS"
        assert mw.verdict(self.NOISY * 60)[0] == "FAIL"


def test_cli_report_and_sector_check(tmp_path):
    from evmax.cli.commands.cleanup import app

    db = tmp_path / "m.db"
    c = mw.connect(db)
    _row(c)
    c.commit()
    c.close()
    run = CliRunner().invoke
    out = run(app, ["watch-momentum", "--report", "--db", str(db)])
    assert out.exit_code == 0 and "COLLECTING" in out.output
    assert run(app, ["watch-momentum", "--report", "--db", str(tmp_path / "none.db")]).exit_code == 1
    assert run(app, ["watch-momentum", "-s", "tennis"]).exit_code == 2
