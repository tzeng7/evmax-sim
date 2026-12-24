"""`get_unresolved_tickers` (evmax archive resolve) must return exactly the
tickers the old full-table query returned, while reading only indexes."""
from __future__ import annotations

import random
import sqlite3

import pytest

from evmax import archiver
from evmax.archiver import SCHEMA, DataArchiver

DAY = "2026-12-22"

# The query before the sector list was added.
OLD_QUERY = """SELECT DISTINCT k.ticker
               FROM archived_kalshi_markets k
               LEFT JOIN archived_outcomes o ON k.ticker = o.ticker
               WHERE k.event_date = ? AND o.ticker IS NULL"""


@pytest.fixture
def conn(monkeypatch):
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    monkeypatch.setattr(archiver, "_get_connection", lambda: c)
    yield c
    c.close()


def _insert(conn, rows):
    """rows = (sector, ticker, event_date); each row is its own scan session."""
    conn.executemany(
        """INSERT INTO archived_kalshi_markets
           (session_id, fetched_at, market_type, yes_price, no_price, sector, ticker, event_date)
           VALUES (?, 't', 'moneyline', 0.5, 0.5, ?, ?, ?)""",
        [(f"s{i}", *row) for i, row in enumerate(rows)],
    )


def _resolve(conn, tickers):
    conn.executemany(
        "INSERT INTO archived_outcomes (ticker, result, resolved_at) VALUES (?, 1, 't')",
        [(t,) for t in tickers],
    )


def test_matches_the_old_query_on_mixed_data(conn):
    rng = random.Random(0)
    days = ["2026-12-21", DAY, "2026-12-23"]
    dates = [*days, f"{DAY}T00:00:00+00:00", "", None]
    _insert(conn, [
        # Few tickers, many rows: repeated snapshots, some under two sectors.
        (rng.choice(["nba", "tennis", "not_a_category"]), f"T{rng.randint(0, 600)}", rng.choice(dates))
        for _ in range(4000)
    ])
    _resolve(conn, [f"T{i}" for i in range(0, 600, 3)])

    for day in [*days, "2020-01-01"]:
        old = [r[0] for r in conn.execute(OLD_QUERY, (day,))]
        new = DataArchiver().get_unresolved_tickers(day)
        assert len(new) == len(set(new))
        assert set(new) == set(old)
        assert bool(old) == (day in days)


def test_resolved_tickers_are_excluded(conn):
    _insert(conn, [("nba", "OPEN", DAY), ("nba", "DONE", DAY), ("nhl", "OPEN2", DAY)])
    _resolve(conn, ["DONE"])
    assert set(DataArchiver().get_unresolved_tickers(DAY)) == {"OPEN", "OPEN2"}


def test_full_timestamp_event_date_is_not_returned(conn):
    """Pins a known limitation: event_date is compared for equality with the day."""
    _insert(conn, [("nba", "DATE", DAY), ("nba", "TIMESTAMP", f"{DAY}T12:00:00+00:00")])
    assert DataArchiver().get_unresolved_tickers(DAY) == ["DATE"]


def test_empty_table(conn):
    assert DataArchiver().get_unresolved_tickers(DAY) == []


def test_query_never_scans_the_tables(conn):
    """EXPLAIN the statements the method really runs."""
    _insert(conn, [("nba", "A", DAY), ("nhl", "B", DAY)])
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    DataArchiver().get_unresolved_tickers(DAY)
    conn.set_trace_callback(None)

    seen = [sql for sql in seen if sql != "COMMIT"]
    assert len(seen) == 2
    sectors_plan, tickers_plan = (
        " | ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + sql))
        for sql in seen
    )
    assert "SCAN archived_kalshi_markets" not in sectors_plan
    assert "SEARCH k USING INDEX idx_kalshi_sector_date (sector=? AND event_date=?)" in tickers_plan
    assert "SEARCH o USING" in tickers_plan
    assert "SCAN" not in tickers_plan
