"""`upcoming_sharp_events` (the watch-closes queue) must return exactly the rows
the old full-table query returned, while reading only idx_sharp_sector_date."""
from __future__ import annotations

import random
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from evmax.archiver import SCHEMA, distinct_sectors, upcoming_sharp_events

# The query watch-closes ran before the index bounds were added.
OLD_QUERY = """SELECT DISTINCT event_id, sector, event_date
               FROM archived_sharp_odds
               WHERE event_date IS NOT NULL
                 AND datetime(event_date) >= datetime(?)
                 AND datetime(event_date) <= datetime(?, ?)"""


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    yield c
    c.close()


def _insert(conn, rows):
    """rows = (event_id, sector, event_date)."""
    conn.executemany(
        """INSERT INTO archived_sharp_odds
           (session_id, fetched_at, book, outcome_a_decimal, outcome_b_decimal,
            true_prob_a, true_prob_b, margin, event_id, sector, event_date)
           VALUES ('s', 't', 'pinnacle', 2, 2, 0.5, 0.5, 0, ?, ?, ?)""",
        rows,
    )


def _old(conn, now, lookahead):
    return [tuple(r) for r in conn.execute(OLD_QUERY, (now, now, f"+{lookahead} minutes"))]


def _new(conn, now, lookahead):
    return [tuple(r) for r in upcoming_sharp_events(conn, lookahead, now=now)]


def _ids(conn, now, lookahead):
    return {r[0] for r in _new(conn, now, lookahead)}


def test_matches_the_old_query_over_mixed_date_strings(conn):
    rng = random.Random(0)
    base = datetime(2026, 12, 24, tzinfo=timezone.utc)
    offsets = [-12, -10, -8, -5, -3.5, 0, 5.5, 9, 12, 14]
    rows = []
    for i in range(6000):
        t = base + timedelta(seconds=rng.randint(-4 * 86400, 6 * 86400))
        text = rng.choice([
            t.isoformat(),
            t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            t.strftime("%Y-%m-%d %H:%M:%S"),
            t.strftime("%Y-%m-%dT%H:%M"),
            t.strftime("%Y-%m-%d"),
            t.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00"),
            t.astimezone(timezone(timedelta(hours=rng.choice(offsets)))).isoformat(),
            rng.choice([None, "", "garbage", "TBD"]),
        ])
        rows.append((f"e{i}", rng.choice(["nba", "tennis", "valorant"]), text))
    _insert(conn, rows)

    matched = 0
    for _ in range(100):
        now = base + timedelta(seconds=rng.randint(-2 * 86400, 3 * 86400))
        now = now.strftime("%Y-%m-%d %H:%M:%S")
        lookahead = rng.choice([5, 45, 60, 1440, 4000])
        old, new = _old(conn, now, lookahead), _new(conn, now, lookahead)
        assert len(new) == len(set(new))
        assert set(new) == set(old), (now, lookahead)
        matched += len(old)
    assert matched > 1000


def test_window_boundaries_are_inclusive(conn):
    _insert(conn, [
        ("before", "nba", "2026-12-24T17:59:59+00:00"),
        ("start", "nba", "2026-12-24T18:00:00+00:00"),
        ("end", "nba", "2026-12-24T18:45:00+00:00"),
        ("after", "nba", "2026-12-24T18:45:01+00:00"),
    ])
    assert _ids(conn, "2026-12-24 18:00:00", 45) == {"start", "end"}


def test_lookahead_crossing_utc_midnight(conn):
    _insert(conn, [
        ("tonight", "nba", "2026-12-24T23:50:00+00:00"),
        ("next_day", "nba", "2026-12-25T00:10:00+00:00"),
        ("too_late", "nba", "2026-12-25T00:31:00+00:00"),
    ])
    assert _ids(conn, "2026-12-24 23:45:00", 45) == {"tonight", "next_day"}


def test_offset_strings_whose_local_date_differs_from_utc(conn):
    """Fails without the one-day padding on the date-string bounds."""
    _insert(conn, [
        ("behind", "nba", "2026-12-23T19:10:00-05:00"),  # 2026-12-24 00:10 UTC
        ("ahead", "tennis", "2026-12-25T10:10:00+10:00"),  # 2026-12-25 00:10 UTC
    ])
    assert _ids(conn, "2026-12-24 00:00:00", 45) == {"behind"}
    # Window ends 2026-12-24 23:59 UTC; the stored local date is the 25th.
    _insert(conn, [("ahead2", "tennis", "2026-12-25T09:50:00+10:00")])
    assert _ids(conn, "2026-12-24 23:14:00", 45) == {"ahead2"}


def test_uncatalogued_sector_is_returned(conn):
    from evmax.categories import all_categories

    assert "not_a_category" not in {c.key for c in all_categories()}
    _insert(conn, [("e", "not_a_category", "2026-12-24T18:10:00+00:00")])
    assert _ids(conn, "2026-12-24 18:00:00", 45) == {"e"}


def test_default_now_is_the_current_time(conn):
    soon = datetime.now(timezone.utc) + timedelta(minutes=20)
    _insert(conn, [
        ("soon", "nba", soon.isoformat()),
        ("later", "nba", (soon + timedelta(hours=3)).isoformat()),
    ])
    assert [r["event_id"] for r in upcoming_sharp_events(conn, 45)] == ["soon"]


def test_empty_table(conn):
    assert distinct_sectors(conn, "archived_sharp_odds") == []
    assert upcoming_sharp_events(conn, 45) == []


@pytest.mark.parametrize("table", ["archived_sharp_odds", "archived_kalshi_markets"])
def test_distinct_sectors_works_on_either_archive_table(conn, table):
    if table == "archived_sharp_odds":
        _insert(conn, [(f"e{i}", s, None) for i, s in enumerate(["wnba", "cs2", "nba", "cs2"])])
    else:
        conn.executemany(
            """INSERT INTO archived_kalshi_markets
               (session_id, fetched_at, sector, ticker, market_type, yes_price, no_price)
               VALUES ('s', 't', ?, ?, 'moneyline', 0.5, 0.5)""",
            [("wnba", "a"), ("cs2", "b"), ("nba", "c"), ("cs2", "d")],
        )
    assert distinct_sectors(conn, table) == ["cs2", "nba", "wnba"]


def test_queries_never_scan_the_table(conn):
    """EXPLAIN the statements the function really runs."""
    _insert(conn, [("e", "nba", "2026-12-24T18:10:00+00:00")])
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    upcoming_sharp_events(conn, 45, now="2026-12-24 18:00:00")
    conn.set_trace_callback(None)

    assert len(seen) == 2
    plans = [
        " | ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + sql))
        for sql in seen
    ]
    sectors_plan, events_plan = plans
    assert "SEARCH archived_sharp_odds" in sectors_plan
    assert "idx_sharp_sector_date (sector=? AND event_date>? AND event_date<?)" in events_plan
    for plan in plans:
        assert "SCAN archived_sharp_odds" not in plan
