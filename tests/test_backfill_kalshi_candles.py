"""Ticker discovery in scripts/backfill_kalshi_candles.py (temp archive only)."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

import evmax.archiver as archiver_mod
from evmax.archiver import DataArchiver

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backfill_kalshi_candles.py"

KX = "KXNFLSPREAD-26DEC20KCBUF-BUF3"
POLY = "polymarket_us:asc-nfl-kc-buf-2026-12-20-pos-3pt5"
NOVIG = "novig:0b1c:home"
TYPES = ("spread", "total")


@pytest.fixture
def backfill(tmp_path, monkeypatch):
    # Importing the script repoints evmax.archiver.DB_PATH at the live archive;
    # restore it straight away, then use a temp DB for the test itself.
    original = archiver_mod.DB_PATH
    try:
        spec = importlib.util.spec_from_file_location("backfill_kalshi_candles", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        archiver_mod.DB_PATH = original
    monkeypatch.setattr(archiver_mod, "DB_PATH", tmp_path / "archive.db")
    monkeypatch.delenv("EVMAX_DB_DIR", raising=False)
    monkeypatch.delenv("EVMAX_DB_READONLY", raising=False)
    return mod


def _archive(session_id: str, *tickers: str) -> None:
    DataArchiver().archive_kalshi_snapshot(
        session_id,
        "nfl",
        [
            {
                "ticker": t,
                "yes_price": 0.5,
                "no_price": 0.52,
                "market_type": "spread",
                "line": -3.5,
                "yes_team": "buffalo bills",
                "event_date": "2026-12-20T12:00:00+00:00",
                "event_id": "nfl::bills_vs_chiefs::2026-12-20",
            }
            for t in tickers
        ],
        fetched_at=datetime(2026, 12, 19, 12, tzinfo=timezone.utc),
    )


def _found(mod, refresh: bool = False) -> list[str]:
    return [r["ticker"] for r in mod.discover_tickers("nfl", TYPES, refresh)]


def test_only_kalshi_tickers_are_discovered(backfill):
    _archive("listings-1", KX, POLY, NOVIG)
    assert _found(backfill) == [KX]
    assert _found(backfill, refresh=True) == [KX]


def test_backfilled_ticker_is_skipped_unless_refresh(backfill):
    _archive("listings-1", KX, POLY)
    _archive("candlebf-1766150000", KX)
    assert _found(backfill) == []
    assert _found(backfill, refresh=True) == [KX]
