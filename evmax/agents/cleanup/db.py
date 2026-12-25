"""SQLite database for prediction logging and outcome tracking.

Schema:
  ev_predictions    — one row per +EV gap found per scan per market
  ev_outcomes       — one row per resolved market (outcome = 1/0)
  prop_observations — one row per prop line seen per scan (all props, not just +EV)
                      used for training the player prop model
  applied_model_games — one row per game already fed into elo/form/poisson/xG state,
                      so a second updater pass over the same date cannot re-apply it
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from evmax.db_location import connect_readonly, readonly_enabled, resolve_db_path

# EVMAX_DB_DIR / EVMAX_DB_READONLY overrides: see evmax/db_location.py.
DB_PATH = resolve_db_path(
    "predictions.db", Path(__file__).resolve().parents[3] / "data" / "predictions.db"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS ev_predictions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at           TEXT    NOT NULL DEFAULT (datetime('now')),
    scan_date           TEXT    NOT NULL,           -- YYYY-MM-DD of the FIRST scan that flagged this market as +EV
    market_id           TEXT    NOT NULL,
    event_id            TEXT    NOT NULL,
    sector              TEXT    NOT NULL,
    yes_team            TEXT    NOT NULL,
    market_type         TEXT    NOT NULL,
    event_title         TEXT,
    event_date          TEXT,                       -- YYYY-MM-DD of the game
    kalshi_yes_price    REAL    NOT NULL,           -- Kalshi implied prob (e.g. 0.42) — frozen at first flag
    sharp_true_prob     REAL    NOT NULL,           -- devigged Pinnacle prob — frozen at first flag
    blended_true_prob   REAL    NOT NULL,           -- final blended prob — frozen at first flag
    ev_pct              REAL    NOT NULL,           -- EV fraction (e.g. 0.07 for 7%) — frozen at first flag
    kelly_fraction      REAL    NOT NULL,
    volume_usd          REAL,
    model_sources       TEXT,
    sharp_weight_used   REAL,                       -- sharp_weight at first-flag time
    bankroll_used       REAL,                       -- bankroll passed to scan (for stake calc)
    line                REAL,                       -- spread/total line (e.g. -8.5)
    voided              INTEGER NOT NULL DEFAULT 0, -- 1=voided (game cancelled/untraceable)
    placed              INTEGER NOT NULL DEFAULT 0, -- 1=user manually placed this bet
    placed_at           TEXT,                       -- ISO timestamp when bet was placed
    placed_price        REAL,                       -- Kalshi ask at time of placement
    placed_stake        REAL,                       -- dollar amount staked
    -- ARCH-11 category mode columns:
    mode                TEXT    NOT NULL DEFAULT 'live',  -- live | shadow | disabled
    captured_yes_price  REAL,                       -- pre-game YES ask at scan time
    model_version       TEXT,                       -- e.g. "nfl_props_v1_qb_only" — lets us expire stale shadow data
    venue               TEXT    NOT NULL DEFAULT 'kalshi',  -- prediction-market venue: kalshi | polymarket_us
    model_diagnostics   TEXT,                       -- JSON why-not diagnostics (fired/gated/missing per model)
    void_reason         TEXT,                       -- why voided: NULL/manual=cancel; 'stale_reverted'=pruner auto-void
    maker_ev_pct        REAL,                       -- EV if opened as a resting limit order (maker fee); >= ev_pct
    maker_fill          INTEGER NOT NULL DEFAULT 0, -- 1=placed as a maker fill (P&L applies the maker fee, not taker)
    league              TEXT,                       -- league inside a multi-league sector (soccer: epl/ucl/mls/...); NULL elsewhere
    order_status        TEXT,                       -- user-logged limit order: NULL | resting | filled | cancelled
    order_price         REAL,                       -- limit price (prob 0-1) the user rested the order at
    order_stake         REAL,                       -- dollar amount of the resting order
    order_at            TEXT,                       -- ISO timestamp the order was logged
    UNIQUE(market_id)
);

CREATE TABLE IF NOT EXISTS prop_observations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at       TEXT NOT NULL DEFAULT (datetime('now')),
    scan_date       TEXT NOT NULL,          -- YYYY-MM-DD when scan ran
    event_date      TEXT,                   -- YYYY-MM-DD of the game
    sector          TEXT NOT NULL,          -- "nba", "nfl"
    player_name     TEXT NOT NULL,
    stat_type       TEXT NOT NULL,          -- "points", "rebounds", "assists", "threes", "steals", "blocks", "pra"
    line            REAL NOT NULL,          -- threshold (e.g. 24.5)
    kalshi_price    REAL,                   -- Kalshi implied probability (0-1)
    sharp_prob      REAL,                   -- sharp/model estimated probability (0-1)
    ev_pct          REAL,                   -- EV at scan time (may be negative — we log all lines)
    l15_games       INTEGER,                -- sample size used for sharp_prob
    market_id       TEXT,
    event_id        TEXT,
    event_title     TEXT,                   -- "LeBron James — LAL vs GSW"
    actual_value    REAL,                   -- filled in after game (e.g. 28.0 for 28 pts)
    outcome         INTEGER,                -- 1=over hit, 0=under, NULL=unresolved
    resolved_at     TEXT,
    -- ARCH-11 category mode columns (same semantics as ev_predictions):
    mode                TEXT NOT NULL DEFAULT 'live',
    captured_yes_price  REAL,
    model_version       TEXT,
    venue               TEXT NOT NULL DEFAULT 'kalshi',
    UNIQUE(market_id, scan_date)
);

CREATE TABLE IF NOT EXISTS ev_outcomes (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id           TEXT    NOT NULL,
    event_id            TEXT    NOT NULL,
    event_date          TEXT    NOT NULL,
    sector              TEXT    NOT NULL,
    yes_team            TEXT    NOT NULL,
    outcome             INTEGER,                    -- 1=YES won, 0=NO won, NULL=pending
    sharp_true_prob     REAL,
    blended_true_prob   REAL,
    pinnacle_close_prob REAL,                       -- Pinnacle true prob captured at close
    resolved_at         TEXT,
    result_source       TEXT,                       -- "espn", "bo3gg", "manual"
    UNIQUE(market_id)
);

CREATE TABLE IF NOT EXISTS applied_model_games (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    applied_at          TEXT    NOT NULL DEFAULT (datetime('now')),
    sector              TEXT    NOT NULL,
    event_date          TEXT    NOT NULL,           -- YYYY-MM-DD game date that was fed
    team_a              TEXT    NOT NULL,           -- canonical slug used as model-state key (home)
    team_b              TEXT    NOT NULL,           -- canonical slug used as model-state key (away)
    UNIQUE(sector, event_date, team_a, team_b)
);

-- One row per (scan cycle, sector): how many venue markets the cycle fetched and
-- how many matched a Pinnacle event. Written by logger.log_scan_stats after every
-- persisted cycle (CLI scan + dashboard/Discord scan). The integrity check's
-- match-rate tripwire reads it: a sector that fetches markets but matches ZERO
-- (the 2026-08 Kalshi pagination truncation, the UCL code-map gap, the tennis
-- title-format break) is otherwise indistinguishable from an off-season.
CREATE TABLE IF NOT EXISTS scan_sector_stats (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    scanned_at          TEXT    NOT NULL DEFAULT (datetime('now')),
    scan_date           TEXT    NOT NULL,           -- YYYY-MM-DD (local scan day)
    source              TEXT    NOT NULL,           -- 'cli' / 'dashboard'
    sector              TEXT    NOT NULL,
    markets_fetched     INTEGER NOT NULL DEFAULT 0,
    markets_matched     INTEGER NOT NULL DEFAULT 0,
    ev_gaps             INTEGER NOT NULL DEFAULT 0,
    error               TEXT,                       -- sector exception text, NULL on success
    sharp_events        INTEGER,                    -- non-prop Pinnacle records the cycle fetched
                                                    -- (NULL on pre-2026-09-22 rows / errored cycles)
    fetch_errors        TEXT                        -- partial fetch: failed Kalshi series prefixes
                                                    -- (sector still ran; NULL = clean / pre-2026-11-20)
);
CREATE INDEX IF NOT EXISTS idx_scan_sector_stats_date ON scan_sector_stats(scan_date, sector);
"""


def _migrate_unique_market_id(conn: sqlite3.Connection) -> None:
    """Rebuild ev_predictions with UNIQUE(market_id) if the legacy composite
    UNIQUE(market_id, scan_date) is still in place.

    Freeze-on-first-insert semantics: each market gets exactly one row, whose
    snapshot fields are set when the pipeline first flags it as +EV. Re-scans
    on later days become no-ops via INSERT OR IGNORE. This makes `scan_date`
    the "first flagged" date, makes CLV `(entry − close)` meaningful, and
    eliminates the multi-scan Brier double-counting class of bugs.

    Idempotent: re-running is a no-op once the new constraint is present.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='ev_predictions'"
    ).fetchone()
    if not row or not row[0]:
        return
    ddl_normalized = " ".join(row[0].split())
    if "UNIQUE(market_id, scan_date)" not in ddl_normalized \
       and "UNIQUE (market_id, scan_date)" not in ddl_normalized:
        return  # already migrated

    # Safety net: dedupe any remaining rows before the constraint change.
    # Keep the row with the strongest claim per market_id:
    #   1. placed = 1 beats placed = 0
    #   2. then oldest scan_date (freeze-on-first-insert semantics)
    #   3. then lowest id (deterministic tiebreak)
    conn.execute(
        """DELETE FROM ev_predictions
           WHERE id NOT IN (
               SELECT id FROM ev_predictions p
               WHERE id = (
                   SELECT id FROM ev_predictions p2
                   WHERE p2.market_id = p.market_id
                   ORDER BY p2.placed DESC, p2.scan_date ASC, p2.id ASC
                   LIMIT 1
               )
           )"""
    )

    conn.executescript("""
        BEGIN;
        ALTER TABLE ev_predictions RENAME TO ev_predictions_old;
        CREATE TABLE ev_predictions (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at           TEXT    NOT NULL DEFAULT (datetime('now')),
            scan_date           TEXT    NOT NULL,
            market_id           TEXT    NOT NULL,
            event_id            TEXT    NOT NULL,
            sector              TEXT    NOT NULL,
            yes_team            TEXT    NOT NULL,
            market_type         TEXT    NOT NULL,
            event_title         TEXT,
            event_date          TEXT,
            kalshi_yes_price    REAL    NOT NULL,
            sharp_true_prob     REAL    NOT NULL,
            blended_true_prob   REAL    NOT NULL,
            ev_pct              REAL    NOT NULL,
            kelly_fraction      REAL    NOT NULL,
            volume_usd          REAL,
            model_sources       TEXT,
            sharp_weight_used   REAL,
            bankroll_used       REAL,
            line                REAL,
            voided              INTEGER NOT NULL DEFAULT 0,
            placed              INTEGER NOT NULL DEFAULT 0,
            placed_at           TEXT,
            placed_price        REAL,
            placed_stake        REAL,
            pinnacle_drift_pct  REAL,
            kalshi_clv_pct      REAL,
            mode                TEXT    NOT NULL DEFAULT 'live',
            captured_yes_price  REAL,
            model_version       TEXT,
            venue               TEXT    NOT NULL DEFAULT 'kalshi',
            model_diagnostics   TEXT,
            minutes_to_tipoff   INTEGER,
            void_reason         TEXT,
            league              TEXT,
            UNIQUE(market_id)
        );
        INSERT INTO ev_predictions (
            id, logged_at, scan_date, market_id, event_id, sector, yes_team,
            market_type, event_title, event_date, kalshi_yes_price,
            sharp_true_prob, blended_true_prob, ev_pct, kelly_fraction,
            volume_usd, model_sources, sharp_weight_used, bankroll_used, line,
            voided, placed, placed_at, placed_price, placed_stake,
            pinnacle_drift_pct, kalshi_clv_pct,
            mode, captured_yes_price, model_version, venue, model_diagnostics,
            minutes_to_tipoff, void_reason, league
        )
        SELECT
            id, logged_at, scan_date, market_id, event_id, sector, yes_team,
            market_type, event_title, event_date, kalshi_yes_price,
            sharp_true_prob, blended_true_prob, ev_pct, kelly_fraction,
            volume_usd, model_sources, sharp_weight_used, bankroll_used, line,
            voided, placed, placed_at, placed_price, placed_stake,
            pinnacle_drift_pct, kalshi_clv_pct,
            mode, captured_yes_price, model_version, venue, model_diagnostics,
            minutes_to_tipoff, void_reason, league
        FROM ev_predictions_old;
        DROP TABLE ev_predictions_old;
        COMMIT;
    """)


def get_connection() -> sqlite3.Connection:
    """Open (and initialize) the predictions database.

    Concurrency: WAL journal mode (set persistently on the DB file) lets
    readers and writers run without blocking each other. A 5-second
    busy_timeout makes writers retry briefly on contention instead of
    failing immediately with "database is locked" — the original
    delete-mode + 0ms-timeout combination produced spurious
    prediction_log_error warnings whenever the dashboard scan ran
    concurrently with a CLI scan.

    With ``EVMAX_DB_READONLY`` set, the connection is read-only and the
    schema/migration/backfill steps below are skipped.
    """
    if readonly_enabled():
        return connect_readonly(DB_PATH)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=5.0)
    conn.row_factory = sqlite3.Row
    # journal_mode is persistent (sticks to the file); busy_timeout is per-
    # connection. Set both on every open — cheap and idempotent.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    # Migrate: add voided column to existing databases that predate it
    for migration in [
        "ALTER TABLE ev_predictions ADD COLUMN voided INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE ev_outcomes ADD COLUMN pinnacle_close_prob REAL",
        "ALTER TABLE ev_predictions ADD COLUMN placed INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE ev_predictions ADD COLUMN placed_at TEXT",
        "ALTER TABLE ev_predictions ADD COLUMN placed_price REAL",
        "ALTER TABLE ev_predictions ADD COLUMN placed_stake REAL",
        "ALTER TABLE ev_predictions ADD COLUMN bankroll_used REAL",
        "ALTER TABLE ev_predictions ADD COLUMN clv_pct REAL",
        # ARCH-11 category mode columns. SQLite does not allow adding a
        # NOT NULL column without a default via ALTER, so we use a
        # DEFAULT here — pre-ARCH-11 rows will backfill as 'live' which
        # matches their implicit prior behavior.
        "ALTER TABLE ev_predictions ADD COLUMN mode TEXT NOT NULL DEFAULT 'live'",
        "ALTER TABLE ev_predictions ADD COLUMN captured_yes_price REAL",
        "ALTER TABLE ev_predictions ADD COLUMN model_version TEXT",
        "ALTER TABLE prop_observations ADD COLUMN mode TEXT NOT NULL DEFAULT 'live'",
        "ALTER TABLE prop_observations ADD COLUMN captured_yes_price REAL",
        "ALTER TABLE prop_observations ADD COLUMN model_version TEXT",
        # 2026-05-10 — rename the old clv_pct to pinnacle_drift_pct (it was
        # measuring Pinnacle's drift, not CLV in the betting sense). The
        # rename only fires if the old column still exists; the ADD COLUMN
        # below is a no-op once the rename has landed. Add kalshi_clv_pct
        # alongside as the new primary edge metric (Kalshi-entry vs
        # Kalshi-T-minus-30-min).
        "ALTER TABLE ev_predictions RENAME COLUMN clv_pct TO pinnacle_drift_pct",
        "ALTER TABLE ev_predictions ADD COLUMN pinnacle_drift_pct REAL",
        "ALTER TABLE ev_predictions ADD COLUMN kalshi_clv_pct REAL",
        # 2026-05-10 — capture minutes-to-tipoff at scan time so CLV can be
        # stratified by scan timing. Late scans (<30 min) are where late-news
        # edge can manifest; early scans (>6h) are dominated by post-scan
        # drift noise regardless of news. Without this column the late_news
        # tag is uninterpretable because scan timing is the dominant variable.
        "ALTER TABLE ev_predictions ADD COLUMN minutes_to_tipoff INTEGER",
        # 2026-07-07 — multi-venue support (Polymarket US alongside Kalshi).
        # Every pre-existing row is a Kalshi row, so the default backfills
        # history correctly. Values are MarketSource strings.
        "ALTER TABLE ev_predictions ADD COLUMN venue TEXT NOT NULL DEFAULT 'kalshi'",
        "ALTER TABLE prop_observations ADD COLUMN venue TEXT NOT NULL DEFAULT 'kalshi'",
        # 2026-07-19 — why-not diagnostics (WS3): JSON blob from the ensemble
        # recording which models fired / were confidence-gated (with the
        # agent's own note) / returned nothing. Lets shadow analysis separate
        # recoverable coverage gaps from correctly-withheld thin matches
        # without re-running predict_pair. NULL on legacy rows and on
        # spread/total/prop rows (blend-priced moneyline family only).
        "ALTER TABLE ev_predictions ADD COLUMN model_diagnostics TEXT",
        # 2026-08-08 — stale-position pruner audit trail. NULL on normal rows
        # and on manual/game-cancel voids; 'stale_reverted' when
        # `cleanup prune-stale` auto-voids a candidate whose edge reverted below
        # the flag threshold. Lets the pruner un-void ONLY its own rows on a
        # line bounce-back (freeze-on-first-insert means a re-scan can't).
        "ALTER TABLE ev_predictions ADD COLUMN void_reason TEXT",
        # 2026-08-09 — maker-fee surfacing. maker_ev_pct = EV if the position is
        # opened as a resting limit order (maker fee) rather than crossing the
        # spread (taker fee); populated on every game-market row. maker_fill = 1
        # when a maker-only shadow row is promoted to a real position via
        # `evmax agents fill`, so the net-of-fee P&L path charges the maker fee.
        "ALTER TABLE ev_predictions ADD COLUMN maker_ev_pct REAL",
        "ALTER TABLE ev_predictions ADD COLUMN maker_fill INTEGER NOT NULL DEFAULT 0",
        # 2026-09-05 — per-league dimension inside the soccer sector
        # (evmax/sectors/soccer_leagues.py). Backfilled below for Kalshi rows.
        "ALTER TABLE ev_predictions ADD COLUMN league TEXT",
        # logged_at is in the base schema; this only reaches hand-built /
        # pre-schema tables. Nullable (ALTER can't add a datetime('now')
        # default): a NULL logged_at makes the forward-only CLV anchor
        # (resolver.clv_not_before) fall back to the plain T-30 proxy.
        "ALTER TABLE ev_predictions ADD COLUMN logged_at TEXT",
        # 2026-09-22 — Pinnacle-side count on the scan ledger, so the
        # integrity zero-match streak can tell "both venues listed the games
        # and nothing matched" (parser/alias break — the UFC short-title
        # incident) from "Pinnacle posted nothing yet" (pre-season / stale
        # league id). NULL on older rows.
        "ALTER TABLE scan_sector_stats ADD COLUMN sharp_events INTEGER",
        # 2026-11-20 — Kalshi series whose fetch failed (429 storm etc.). The
        # sector ran on the rest, so `error` stays NULL; this column lets the
        # integrity sweep see markets that were silently missing.
        "ALTER TABLE scan_sector_stats ADD COLUMN fetch_errors TEXT",
        # 2026-11-19 — limit orders the user logged from the dashboard order
        # ticket (evmax/agents/cleanup/limit_orders.py). Record-only: evmax
        # never places orders; these columns track what the user says rests.
        "ALTER TABLE ev_predictions ADD COLUMN order_status TEXT",
        "ALTER TABLE ev_predictions ADD COLUMN order_price REAL",
        "ALTER TABLE ev_predictions ADD COLUMN order_stake REAL",
        "ALTER TABLE ev_predictions ADD COLUMN order_at TEXT",
    ]:
        try:
            conn.execute(migration)
            conn.commit()
        except Exception:
            pass  # column already exists
    # Table-rebuild migration runs AFTER column-add ALTERs so the new schema
    # and the old table have matching column sets for the INSERT ... SELECT.
    _migrate_unique_market_id(conn)
    backfill_league_column(conn)
    return conn


def backfill_league_column(conn: sqlite3.Connection) -> int:
    """Fill ``ev_predictions.league`` for rows logged before the column existed.

    Kalshi ids carry the league in the ticker series prefix (one prefix UPDATE
    per series); Polymarket US ids carry it as the slug's second dash token
    (``polymarket_us:atc-mls-...``), resolved per row in Python because SQL
    LIKE can't pin the token position (a team code can equal a league slug).
    Rows whose id resolves to no league stay NULL. Idempotent (only NULL rows
    are touched); the cheap pending-check makes the every-connection call a
    single indexed probe once the backfill has run. Returns rows updated.
    """
    from evmax.sectors.soccer_leagues import (
        KALSHI_SERIES_LEAGUE,
        league_for_polymarket_market_id,
    )

    pending = conn.execute(
        "SELECT 1 FROM ev_predictions WHERE league IS NULL AND sector = 'soccer' "
        "AND (market_id LIKE 'kalshi:%' OR market_id LIKE 'polymarket_us:%') LIMIT 1"
    ).fetchone()
    if pending is None:
        return 0
    updated = 0
    for series, league in KALSHI_SERIES_LEAGUE.items():
        cur = conn.execute(
            "UPDATE ev_predictions SET league = ? "
            "WHERE league IS NULL AND sector = 'soccer' AND market_id LIKE ?",
            (league, f"kalshi:{series}-%"),
        )
        updated += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    poly_rows = conn.execute(
        "SELECT id, market_id FROM ev_predictions WHERE league IS NULL "
        "AND sector = 'soccer' AND market_id LIKE 'polymarket_us:%'"
    ).fetchall()
    poly_updates = [
        (lg, row[0])
        for row in poly_rows
        if (lg := league_for_polymarket_market_id(row[1])) is not None
    ]
    if poly_updates:
        conn.executemany("UPDATE ev_predictions SET league = ? WHERE id = ?", poly_updates)
        updated += len(poly_updates)
    conn.commit()
    return updated
