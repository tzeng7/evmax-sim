"""FastAPI dashboard for evmax — tables, profit chart, and action buttons."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from evmax.formatting import format_outcome_label_for_row
from evmax.web.playlist import (
    dashboard_play_dicts,
    filter_scan_view,
    gap_to_dict,
)

ROOT = Path(__file__).resolve().parent.parent.parent
PREDICTIONS_DB = ROOT / "data" / "predictions.db"
SPA_DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="evmax dashboard")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"], allow_methods=["*"], allow_headers=["*"])


# Outcome-label rendering moved to evmax.formatting (single source). Thin
# wrapper kept so existing call sites and tests importing it from here work.
_display_label_for_row = format_outcome_label_for_row


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _conn() -> sqlite3.Connection:
    """Open the predictions DB, running any pending migrations.

    Routes through `evmax.agents.cleanup.db.get_connection()` instead of
    calling `sqlite3.connect()` directly so that ALTER TABLE migrations
    (e.g. the ARCH-11 `mode` / `captured_yes_price` / `model_version`
    columns) run on every process that opens the DB — not just the CLI.
    """
    from evmax.agents.cleanup.db import get_connection

    return get_connection()


def _settled_bets() -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.scan_date, p.event_date, p.sector, p.event_title,
                   p.yes_team, p.market_type, p.kalshi_yes_price,
                   p.blended_true_prob, p.sharp_true_prob, p.ev_pct,
                   p.kelly_fraction, p.bankroll_used, p.model_sources,
                   p.placed, p.placed_stake, p.placed_price, p.line, p.venue,
                   p.maker_fill, o.outcome
            FROM ev_predictions p
            JOIN ev_outcomes o ON p.market_id = o.market_id
            WHERE p.voided = 0 AND o.outcome IS NOT NULL
              AND p.market_type != 'map_handicap'
              AND p.mode = 'live'
            ORDER BY p.event_date ASC, p.id ASC
            """
        ).fetchall()
    out = [dict(r) for r in rows]
    for b in out:
        b["display_label"] = _display_label_for_row(b)
    return out


def _placed_bets() -> list[dict[str, Any]]:
    """Return placed but unresolved bets — always shown regardless of newer scans."""
    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.scan_date, p.event_date, p.sector, p.event_title,
                   p.yes_team, p.market_type, p.kalshi_yes_price,
                   p.blended_true_prob, p.ev_pct, p.kelly_fraction,
                   p.bankroll_used, p.volume_usd, p.model_sources,
                   p.placed, p.placed_stake, p.placed_price, p.market_id, p.line,
                   p.venue, p.maker_fill
            FROM ev_predictions p
            LEFT JOIN ev_outcomes o ON p.market_id = o.market_id
            WHERE p.placed = 1 AND p.voided = 0 AND (o.outcome IS NULL)
              AND p.market_type != 'map_handicap'
              AND p.mode = 'live'
            ORDER BY p.event_date DESC, p.ev_pct DESC
            """
        ).fetchall()
    out = [dict(r) for r in rows]
    for b in out:
        b["display_label"] = _display_label_for_row(b)
    return out


# Started-but-unresolved open positions linger in the panel this many days
# past their event_date before being treated as stale and dropped. Covers the
# game-start → next-resolve-run gap (resolve is daily) plus weekend lag, so a
# scanned-but-unplaced position stays visible through resolution instead of
# silently vanishing at game time. Bounded so permanently-unresolved rows
# (resolution failures, dead markets) can't accumulate into a backlog.
OPEN_STARTED_LOOKBACK_DAYS = 7


def _tip_time_from_row(logged_at: str | None, minutes_to_tipoff: int | None) -> str | None:
    """Reconstruct a row's start time as logged_at (UTC) + minutes_to_tipoff.

    Rows store only a game DAY plus the scan-time minutes to tip. A stored 0 is
    clamped (start unknown or already past), so it yields None, not a tip time.
    """
    if not logged_at or not minutes_to_tipoff or minutes_to_tipoff <= 0:
        return None
    try:
        t = datetime.fromisoformat(str(logged_at).replace("Z", "")).replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return (t + timedelta(minutes=minutes_to_tipoff)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _open_bets() -> list[dict[str, Any]]:
    """Return open (unresolved, unplaced) bets, deduplicated by market_id.

    Surfaces a forward window (games on/after today) PLUS started-but-unresolved
    positions within OPEN_STARTED_LOOKBACK_DAYS. Each row is tagged with a
    ``status``: ``upcoming`` (event today/future, or rare dateless) vs
    ``in_progress`` (game has started but no outcome yet). Previously the panel
    hard-cut at ``event_date >= today``, so a scanned-but-unplaced position
    dropped out at game time and only reappeared once resolved (in Recent
    Settled) — making it look like it had never been an open position even
    though the row was in the DB the whole time. The lookback keeps it visible
    through that gap while still bounding stale, never-resolving rows. The
    window is independent of the scan date range — Open Positions reads the
    persisted DB, not the in-memory scan.
    """
    today = date.today()
    today_str = today.isoformat()
    lookback_str = (today - timedelta(days=OPEN_STARTED_LOOKBACK_DAYS)).isoformat()
    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.scan_date, p.event_date, p.sector, p.event_title,
                   p.yes_team, p.market_type, p.kalshi_yes_price,
                   p.blended_true_prob, p.ev_pct, p.kelly_fraction,
                   p.bankroll_used, p.volume_usd, p.model_sources,
                   p.placed, p.placed_stake, p.market_id, p.line, p.venue,
                   p.maker_fill, p.logged_at, p.minutes_to_tipoff
            FROM ev_predictions p
            INNER JOIN (
                SELECT market_id, MAX(id) AS max_id
                FROM ev_predictions
                WHERE voided = 0 AND mode = 'live'
                GROUP BY market_id
            ) latest ON p.id = latest.max_id
            LEFT JOIN ev_outcomes o ON p.market_id = o.market_id
            WHERE p.voided = 0 AND p.placed = 0 AND (o.outcome IS NULL)
              AND p.market_type != 'map_handicap'
              AND p.mode = 'live'
              AND (p.event_date IS NULL OR p.event_date = '' OR p.event_date >= ?)
            ORDER BY p.event_date DESC, p.ev_pct DESC
            LIMIT 200
            """,
            (lookback_str,),
        ).fetchall()
    out = [dict(r) for r in rows]
    for b in out:
        b["display_label"] = _display_label_for_row(b)
        ev_date = b.get("event_date")
        b["status"] = "in_progress" if (ev_date and ev_date < today_str) else "upcoming"
        b["tip_time"] = _tip_time_from_row(b.pop("logged_at", None), b.pop("minutes_to_tipoff", None))
    return out


def _synth_kelly_fraction(yes_price: float | None, sharp_prob: float | None) -> float:
    """Half-Kelly fraction from (yes_price, sharp_prob), capped at 5%.

    Used for prop bets — prop_observations doesn't store a kelly_fraction since
    nba_props is shadow-mode and was never sized in production. We compute the
    same half-Kelly the live scanner would have applied so the simulation row
    on the dashboard reflects what would have happened if the category had
    been live.
    """
    if not yes_price or not sharp_prob:
        return 0.0
    if yes_price <= 0 or yes_price >= 1:
        return 0.0
    if sharp_prob <= yes_price:
        return 0.0
    b = 1.0 / yes_price - 1.0  # decimal odds - 1
    p = float(sharp_prob)
    f_full = (b * p - (1.0 - p)) / b
    return max(0.0, min(0.05, f_full * 0.5))


def _settled_prop_rows(columns: str) -> list[sqlite3.Row]:
    """Resolved, actionable prop_observations rows with only ``columns`` read.

    Filters:
      - outcome IS NOT NULL (resolved)
      - sharp_prob IS NOT NULL (priced — excludes legacy unmatched rows)
      - ev_pct >= 0.02 (matches the live scanner's actionable threshold; props
        are logged for ALL lines for calibration, but only +EV ones would
        have been bet on)
      - model_version in ANCHOR_MODEL_VERSIONS (anchor-pricing rows only —
        legacy L15-era rows preserved as historical record but excluded from
        the forward-looking simulation view)
    """
    from evmax.portfolios import anchor_version_clause

    version_sql, version_params = anchor_version_clause()
    with _conn() as conn:
        return conn.execute(
            f"""
            SELECT {columns}
            FROM prop_observations
            WHERE outcome IS NOT NULL
              AND sharp_prob IS NOT NULL
              AND ev_pct >= 0.02
              AND {version_sql}
            ORDER BY event_date ASC, id ASC
            """,
            version_params,
        ).fetchall()


def _settled_prop_bets() -> list[dict[str, Any]]:
    """Resolved prop_observations rows, shaped like settled game bets.

    Sector is suffixed with '_props' so the breakdown table splits e.g.
    'nba' (game markets) and 'nba_props'. Half-Kelly stake is synthesized
    from (kalshi_price, sharp_prob) — see _synth_kelly_fraction. Row filters:
    see _settled_prop_rows.
    """
    rows = _settled_prop_rows(
        "id, scan_date, event_date, sector, player_name, stat_type, line, "
        "kalshi_price, sharp_prob, ev_pct, outcome, mode, model_version, event_title"
    )
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        kelly = _synth_kelly_fraction(d.get("kalshi_price"), d.get("sharp_prob"))
        if kelly <= 0:
            continue
        out.append({
            "id": d["id"],
            "scan_date": d["scan_date"],
            "event_date": d["event_date"] or d["scan_date"],
            "sector": f"{d['sector']}_props",
            "event_title": d.get("event_title") or f"{d.get('player_name')} {d.get('stat_type')}",
            "yes_team": d.get("player_name"),
            "market_type": "player_prop",
            "kalshi_yes_price": d["kalshi_price"],
            "blended_true_prob": d["sharp_prob"],
            "sharp_true_prob": d["sharp_prob"],
            "ev_pct": d["ev_pct"],
            "kelly_fraction": kelly,
            "bankroll_used": 250.0,  # standard simulation bankroll
            "model_sources": d.get("model_version") or "",
            "placed": 0,
            "placed_stake": None,
            "placed_price": None,
            "line": d.get("line"),
            "outcome": d["outcome"],
            "display_label": f"{d.get('player_name')} {d.get('line')}+ {d.get('stat_type')}",
        })
    return out


def _settled_prop_bets_for_breakdown() -> list[dict[str, Any]]:
    """_settled_prop_bets with only the keys _sector_breakdown and the
    /api/sectors date filter read.

    The dashboard polls this over every settled prop, so it skips the display
    fields. Same rows in the same order, so the breakdown is identical.
    """
    out: list[dict[str, Any]] = []
    for sector, event_date, scan_date, price, sharp, outcome in _settled_prop_rows(
        "sector, event_date, scan_date, kalshi_price, sharp_prob, outcome"
    ):
        kelly = _synth_kelly_fraction(price, sharp)
        if kelly <= 0:
            continue
        out.append({
            "sector": f"{sector}_props",
            "event_date": event_date or scan_date,
            "kalshi_yes_price": price,
            "kelly_fraction": kelly,
            "bankroll_used": 250.0,  # standard simulation bankroll
            "outcome": outcome,
        })
    return out


def _bet_pnl(bet: dict[str, Any]) -> float:
    from evmax.fees import bet_pnl as _fee_bet_pnl
    from evmax.settings import get_settings

    bankroll = bet.get("bankroll_used") or 250.0
    kelly = bet.get("kelly_fraction") or 0.0
    stake = bet.get("placed_stake") or (bankroll * kelly)
    price = bet.get("placed_price") or bet.get("kalshi_yes_price") or 0.5
    if price <= 0 or price >= 1:
        return 0.0
    # Net of the venue trading fee (flat entry cost, hits win and loss equally)
    # when fees_in_pricing is on — matches how the bet was gated/sized. A maker
    # fill (recorded via `evmax agents fill` or POST /api/fill) is charged the
    # maker fee, not taker.
    fee_venue = (bet.get("venue") or "kalshi") if get_settings().fees_in_pricing else None
    return _fee_bet_pnl(
        stake, price, bet.get("outcome") == 1,
        venue=fee_venue, maker=bool(bet.get("maker_fill")),
    )


def _profit_series(bets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_date: dict[str, float] = {}
    for b in bets:
        pnl = _bet_pnl(b)
        d = b["event_date"] or b["scan_date"]
        by_date[d] = by_date.get(d, 0.0) + pnl
    cum = 0.0
    out = []
    for dt in sorted(by_date.keys()):
        cum += by_date[dt]
        out.append({"date": dt, "daily": round(by_date[dt], 2), "cumulative": round(cum, 2)})
    return out


def _summary_stats(bets: list[dict[str, Any]]) -> dict[str, Any]:
    if not bets:
        return {"total_bets": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                "total_pnl": 0.0, "roi_pct": 0.0, "avg_ev": 0.0, "total_staked": 0.0}
    wins = sum(1 for b in bets if b["outcome"] == 1)
    losses = sum(1 for b in bets if b["outcome"] == 0)
    total_pnl = sum(_bet_pnl(b) for b in bets)
    total_staked = sum(
        (b.get("placed_stake") or (b.get("bankroll_used") or 250.0) * (b.get("kelly_fraction") or 0.0))
        for b in bets
    )
    avg_ev = sum((b.get("ev_pct") or 0.0) for b in bets) / len(bets)
    return {
        "total_bets": len(bets), "wins": wins, "losses": losses,
        "win_rate": round(100.0 * wins / max(wins + losses, 1), 1),
        "total_pnl": round(total_pnl, 2), "total_staked": round(total_staked, 2),
        "roi_pct": round(100.0 * total_pnl / max(total_staked, 0.01), 2),
        "avg_ev": round(100.0 * avg_ev, 2),
    }


def _sector_breakdown(bets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_sector: dict[str, list[dict[str, Any]]] = {}
    for b in bets:
        by_sector.setdefault(b["sector"], []).append(b)
    rows = []
    for sector, bs in by_sector.items():
        wins = sum(1 for b in bs if b["outcome"] == 1)
        pnl = sum(_bet_pnl(b) for b in bs)
        staked = sum(
            (b.get("placed_stake") or (b.get("bankroll_used") or 250.0) * (b.get("kelly_fraction") or 0.0))
            for b in bs
        )
        rows.append({
            "sector": sector, "bets": len(bs), "wins": wins,
            "win_rate": round(100.0 * wins / len(bs), 1),
            "pnl": round(pnl, 2),
            "roi_pct": round(100.0 * pnl / max(staked, 0.01), 2),
        })
    rows.sort(key=lambda r: r["pnl"], reverse=True)
    return rows


# ---------------------------------------------------------------------------
# JSON APIs — consumed by the React SPA in frontend/
# ---------------------------------------------------------------------------

@app.get("/api/dashboard")
def api_dashboard() -> JSONResponse:
    """Return all dashboard data as JSON for the React SPA."""
    settled = _settled_bets()
    settled_props = _settled_prop_bets_for_breakdown()
    open_bets = _open_bets()

    # Game-only series + summary stay unchanged so the existing chart and KPI
    # cards reflect actual placed bets only. The sector breakdown gets BOTH
    # so '{sector}_props' rows appear alongside '{sector}' (simulation view).
    summary_all = _summary_stats(settled)
    series_all = _profit_series(settled)
    sectors_all = _sector_breakdown(settled + settled_props)

    settled_placed = [b for b in settled if b.get("placed")]
    summary_placed = _summary_stats(settled_placed)
    series_placed = _profit_series(settled_placed)

    recent = list(reversed(settled))[:50]
    placed_bets = _placed_bets()

    return JSONResponse({
        "summary_all": summary_all,
        "summary_placed": summary_placed,
        "series_all": series_all,
        "series_placed": series_placed,
        "sectors": sectors_all,
        "placed_bets": placed_bets,
        "unplaced_bets": open_bets,
        "recent": recent,
    })


@app.get("/api/profit")
def api_profit() -> JSONResponse:
    return JSONResponse(_profit_series(_settled_bets()))


@app.get("/api/sectors")
def api_sectors(period: str = Query("all", alias="range")) -> JSONResponse:
    """Sector breakdown filtered by rolling date window.

    range: "1d", "1w", "1m", "1y", or "all" (default).
    """
    days_map = {"1d": 1, "1w": 7, "1m": 30, "1y": 365, "all": 0}
    days = days_map.get(period, 0)
    # Include synthesized prop bets so '{sector}_props' rows appear alongside
    # game sectors in the date-range filtered breakdown too.
    bets = _settled_bets() + _settled_prop_bets_for_breakdown()
    if days > 0:
        cutoff = (date.today() - timedelta(days=days - 1)).isoformat()
        bets = [b for b in bets if (b.get("event_date") or b.get("scan_date") or "") >= cutoff]
    return JSONResponse(_sector_breakdown(bets))


@app.get("/api/eval")
def api_eval(
    sector: str = Query(None),
    market: str = Query(None),
    venue: str = Query(None),
    mode: str = Query(None),
    league: str = Query(None),
    side: str = Query(None),
    sources_token: str = Query(None),
    since: str = Query(None),
    until: str = Query(None),
    population: str = Query("gate"),
    max_staleness_h: float = Query(3.0, ge=0.0),
    group_by: str = Query(""),
) -> Response:
    """Read-only `evmax cleanup eval` (evaluation.run_eval), returned unchanged.

    Params mirror EvalSpec (``market`` = ``market_type``). The body is exactly
    ``evaluation.to_json(result)`` so it is byte-identical to ``--json`` for
    the same DB + spec. Nothing is recomputed here.
    """
    from evmax.agents.cleanup import evaluation as ev

    try:
        spec = ev.EvalSpec(
            sector=sector, market_type=market, venue=venue, mode=mode,
            league=league, side=side, sources_token=sources_token,
            since=since, until=until, population=population,
            max_staleness_h=max_staleness_h,
            group_by=tuple(g.strip() for g in group_by.split(",") if g.strip()),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return Response(ev.to_json(ev.run_eval(spec)), media_type="application/json")


@app.get("/api/promotion-board")
def api_promotion_board(
    days: int = Query(30, ge=1, le=365),
    sector: str = Query(None),
    staleness_h: float = Query(3.0, ge=0.0),
    league: str = Query(None),
    price_bucket: str = Query(None),
) -> JSONResponse:
    """Promotion scoreboard — per (sector, market_type, venue) health rows.

    Same data as `evmax cleanup shadow board`: sample counts, Brier
    blend-vs-sharp, CLV gate status, and blend divergence (the
    sharp-passthrough detector). See promotion_board.compute_promotion_board.
    ``price_bucket`` (0-10 … 90+) restricts every column to one OUR-side
    entry-price bucket — the favorite–longshot lens.
    """
    from evmax.agents.cleanup.price_buckets import validate_bucket
    from evmax.agents.cleanup.promotion_board import compute_promotion_board

    # Validate the label up front so only a bad client input maps to 400; an
    # internal ValueError inside the board still surfaces as a 500.
    try:
        price_bucket = validate_bucket(price_bucket)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    rows = compute_promotion_board(
        days=days,
        staleness_h=staleness_h if staleness_h > 0 else None,
        sector=sector,
        league=league,
        price_bucket=price_bucket,
    )
    return JSONResponse({"days": days, "rows": rows})


_INTEGRITY_TTL_S = 60.0
_integrity_cache: dict[tuple, tuple[float, dict]] = {}


def _integrity_status(result: dict) -> str:
    sevs = {i.get("severity") for i in result.get("issues", [])}
    if "critical" in sevs:
        return "critical"
    if "warning" in sevs or result.get("failed"):
        return "warning"
    return "ok"


def _integrity_sweep(only: frozenset | None, check_pinnacle: bool, weekly: bool) -> dict:
    """Run the read-only sweep (never notifies) and add a per-check rollup."""
    from evmax.agents.cleanup.integrity import run_integrity

    result = run_integrity(
        weekly=weekly,
        check_pinnacle=check_pinnacle,
        notify=False,
        only=set(only) if only else None,
    )
    rank = {"info": 0, "warning": 1, "critical": 2}
    per: dict[str, dict] = {}
    for name in result["ran"]:
        per[name] = {"check": name, "severity": "ok", "issues": []}
    for name in result["failed"]:
        per.setdefault(name, {"check": name, "severity": "ok", "issues": []})
    for i in result["issues"]:
        row = per.setdefault(i["check"], {"check": i["check"], "severity": "ok", "issues": []})
        row["issues"].append({"severity": i["severity"], "detail": i["detail"]})
        if row["severity"] == "ok" or rank.get(i["severity"], 1) > rank.get(row["severity"], -1):
            row["severity"] = i["severity"]
    result["checks"] = list(per.values())
    result["status"] = _integrity_status(result)
    result["generated_at"] = datetime.now(timezone.utc).isoformat()
    return result


@app.get("/api/integrity")
async def api_integrity(
    only: str = Query(None, description="Comma-separated subset of checks"),
    check_pinnacle: bool = Query(False),
    weekly: bool = Query(False),
) -> JSONResponse:
    """Read-only `evmax cleanup integrity` sweep (cached ~60s, never notifies)."""
    import time

    only_set = frozenset(s.strip() for s in only.split(",") if s.strip()) if only else None
    key = (only_set, check_pinnacle, weekly)
    now = time.monotonic()
    hit = _integrity_cache.get(key)
    if hit and now - hit[0] < _INTEGRITY_TTL_S:
        return JSONResponse(hit[1])
    try:
        result = await asyncio.to_thread(_integrity_sweep, only_set, check_pinnacle, weekly)
    except Exception as exc:  # noqa: BLE001 — the chip fails soft on any error
        return JSONResponse({"error": str(exc)}, status_code=500)
    _integrity_cache[key] = (now, result)
    return JSONResponse(result)


@app.get("/api/nfl-projections")
def api_nfl_projections(
    season: int | None = Query(None, description="NFL season (default: latest stored week)"),
    week: int | None = Query(None, description="Week (default: latest stored week)"),
    team: str | None = Query(None, description="Only this team's players (abbreviation)"),
) -> JSONResponse:
    """Stored NFL model projections for one week (evmax.nfl_projections.store).

    Read-only: rows are written by ``evmax project nfl-run`` (scheduled) and
    graded by ``nfl-resolve``. ``weeks`` lists every stored (season, week) for
    the week picker; ``accuracy`` is the season's tracked accuracy.
    """
    from evmax.nfl_projections import store

    try:
        with store.connect() as conn:
            weeks = [{"season": s, "week": w} for s, w in store.stored_weeks(conn)]
            if season is None or week is None:
                latest = store.latest_week(conn)
                if latest is None:
                    return JSONResponse({"season": None, "week": None, "weeks": [], "games": [],
                                         "players": [], "accuracy": None})
                season, week = latest
            games, players = store.week_rows(conn, season, week, team=team)
            accuracy = store.accuracy(conn, season=season)
    except sqlite3.Error as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    for g in games:
        g["model_line"] = store.favorite_line(g["home_team"], g["away_team"], g["proj_margin"])
        g["market_line"] = store.favorite_line(g["home_team"], g["away_team"], g["market_home_margin"])
    return JSONResponse({"season": season, "week": week, "weeks": weeks, "games": games,
                         "players": players, "accuracy": accuracy})


# ---------------------------------------------------------------------------
# Projections tab — sector-agnostic entrypoint (evmax.projections)
# ---------------------------------------------------------------------------

async def _projection_call(fn, *args) -> JSONResponse:
    """Run a projection-engine call in a worker thread and map its errors to HTTP codes.

    Engines are synchronous and CPU-bound (the NFL player model takes ~10 s),
    and some call ``asyncio.run`` themselves, so they never run on the event loop.
    404 unknown sector · 409 not runnable (planned / capability missing) ·
    400 bad option or input · 500 anything else.
    """
    import time

    import structlog

    from evmax.projections.base import ProjectionError
    from evmax.projections.catalog import SectorUnavailable, UnknownSector

    started = time.monotonic()
    try:
        out = await asyncio.to_thread(fn, *args)
        out["elapsed_s"] = round(time.monotonic() - started, 2)
        return JSONResponse(out)  # inside the try: a NaN that slipped through must still map to {error}
    except UnknownSector as e:
        return JSONResponse({"error": f"unknown projection sector {e.args[0]!r}"}, status_code=404)
    except SectorUnavailable as e:
        return JSONResponse({"error": str(e)}, status_code=409)
    except ProjectionError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:  # noqa: BLE001 — surface the failure to the page instead of a bare 500
        structlog.get_logger(__name__).exception("projection_run_failed", fn=getattr(fn, "__name__", str(fn)))
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


async def _json_object(request: Request) -> dict | None:
    """The request's JSON object body ({} without a JSON content type); None if it is not an object."""
    if request.headers.get("content-type") != "application/json":
        return {}
    try:
        body = await request.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


_NOT_AN_OBJECT = {"error": "request body must be a JSON object"}


def _projection_sector(key: str, capability: str | None = None):
    from evmax.projections.catalog import SectorUnavailable, get_catalog

    sector = get_catalog().get(key.lower())
    engine = sector.engine_obj()
    if capability == "stored" and not engine.supports_stored:
        raise SectorUnavailable(f"{sector.label} projections are not stored")
    if capability == "game_run" and not engine.supports_game_run:
        raise SectorUnavailable(f"{sector.label} has no per-game run")
    return sector, engine


@app.get("/api/projections/sectors")
def api_projection_sectors() -> JSONResponse:
    """The Projections-tab catalog (data/projections.yaml): every sector with its
    status, engine options (slate + per-game, sector defaults applied) and capabilities."""
    from evmax.projections.catalog import get_catalog

    return JSONResponse({"sectors": get_catalog().to_dicts()})


@app.get("/api/projections/{sector}/stored")
async def api_projection_stored(sector: str, request: Request) -> JSONResponse:
    """Stored projections for one period (query params come from the period picker)."""
    params = dict(request.query_params)

    def call() -> dict:
        s, engine = _projection_sector(sector, "stored")
        return {"sector": s.key, **engine.stored(s.key, params)}

    return await _projection_call(call)


@app.post("/api/projections/{sector}/run")
async def api_projection_run(sector: str, request: Request) -> JSONResponse:
    """Run the sector's model over its next slate. Body: {"options": {...}} (see /sectors)."""
    from evmax.projections.catalog import resolve_run_options

    body = await _json_object(request)
    if body is None:
        return JSONResponse(_NOT_AN_OBJECT, status_code=400)

    def call() -> dict:
        s, engine = _projection_sector(sector)
        opts = resolve_run_options(s, "slate", body.get("options"))
        return {"sector": s.key, "options": opts, **engine.run_slate(s.key, opts)}

    return await _projection_call(call)


@app.post("/api/projections/{sector}/game")
async def api_projection_game(sector: str, request: Request) -> JSONResponse:
    """Run the deeper model for one game. Body: {"game": <row from a slate>, "options": {...}}."""
    from evmax.projections.base import ProjectionError
    from evmax.projections.catalog import resolve_run_options

    body = await _json_object(request)
    if body is None:
        return JSONResponse(_NOT_AN_OBJECT, status_code=400)

    def call() -> dict:
        s, engine = _projection_sector(sector, "game_run")
        game = body.get("game")
        if not isinstance(game, dict) or not game.get("game_id"):
            raise ProjectionError("body needs the game row ('game' with a game_id)")
        opts = resolve_run_options(s, "game", body.get("options"))
        return {"sector": s.key, "game_id": game["game_id"], "options": opts, **engine.run_game(s.key, game, opts)}

    return await _projection_call(call)


_MLB_PROPS_CALIBRATION = (
    Path(__file__).resolve().parents[2] / "data" / "backtest" / "mlb_props" / "calibration_2025.json"
)


@app.get("/api/mlb-props")
def api_mlb_props() -> JSONResponse:
    """MLB player-prop status: walk-forward backtest calibration + live shadow tally.

    `calibration` is the per-stat Brier (model vs empirical vs base-rate
    baseline) + decile buckets from scripts/backtest_mlb_props.py — the offline
    signal check. `shadow` is the live baseball_props logging tally from
    prop_observations (everything stays shadow until edge-vs-sharp validates).
    """
    calibration: dict[str, Any] = {}
    if _MLB_PROPS_CALIBRATION.exists():
        try:
            calibration = json.loads(_MLB_PROPS_CALIBRATION.read_text())
        except (json.JSONDecodeError, OSError):
            calibration = {}

    shadow: dict[str, Any] = {"by_stat": [], "total": 0, "resolved": 0}
    try:
        with _conn() as conn:
            rows = conn.execute(
                """SELECT stat_type,
                          COUNT(*) AS n,
                          SUM(CASE WHEN outcome IS NOT NULL THEN 1 ELSE 0 END) AS resolved,
                          AVG(CASE WHEN outcome IS NOT NULL
                                   THEN (sharp_prob - outcome) * (sharp_prob - outcome) END) AS brier
                   FROM prop_observations
                   WHERE sector = 'baseball'
                   GROUP BY stat_type
                   ORDER BY n DESC"""
            ).fetchall()
        by_stat = [
            {
                "stat_type": r["stat_type"],
                "n": r["n"],
                "resolved": r["resolved"] or 0,
                "brier": round(r["brier"], 5) if r["brier"] is not None else None,
            }
            for r in rows
        ]
        shadow = {
            "by_stat": by_stat,
            "total": sum(s["n"] for s in by_stat),
            "resolved": sum(s["resolved"] for s in by_stat),
        }
    except sqlite3.Error:
        pass

    return JSONResponse({"calibration": calibration, "shadow": shadow})


@app.get("/api/summary")
def api_summary(days: int = 0, view: str = "all") -> JSONResponse:
    """Summary stats filtered by rolling date window and view.

    days=0 → all-time; otherwise keep bets with event_date >= today - days.
    view=placed → only placed bets.
    """
    bets = _settled_bets()
    if view == "placed":
        bets = [b for b in bets if b.get("placed")]
    if days > 0:
        cutoff = (date.today() - timedelta(days=days - 1)).isoformat()
        bets = [b for b in bets if (b.get("event_date") or b.get("scan_date") or "") >= cutoff]
    return JSONResponse(_summary_stats(bets))


# The per-row scan dict + the play-list selection/filters live in
# evmax.web.playlist (shared with the Discord scan feed so the two surfaces
# render the same rows in the same order). Alias kept so existing call sites
# and tests importing it from here keep working.
_gap_to_dict = gap_to_dict


def _portfolio_gap_category(gap: dict[str, Any]) -> str:
    """Portfolio-matching key for a gap dict. Props use a '_props' suffix even
    though gap['sector'] is the base sector (e.g. 'nba')."""
    if gap.get("market_type") == "player_prop":
        return f"{gap.get('sector') or ''}_props"
    return gap.get("sector") or ""


def _gap_in_scan_window(
    event_date: Any, sector: str, date_from: str, date_to: str
) -> bool:
    """True if a gap's Kalshi game-day falls within the requested scan window.

    Uses ``kalshi_game_day`` — the SAME convention ``log_gaps`` writes to the
    ``ev_predictions.event_date`` column — so the persisted set matches the
    range the user selected exactly (the displayed gap dict's ``event_date``
    uses a local-tz convention, which can differ by a day at TZ edges; the
    persistence boundary must follow what actually lands in the DB).

    Empty range → today+tomorrow, mirroring the scan display default. Dateless
    gaps (rare) are kept so the prior persist-all behavior for them is preserved.
    """
    if event_date is None:
        return True
    from evmax.clients.time_util import kalshi_game_day
    from evmax.categories import persist_window as _persist_window

    day = kalshi_game_day(event_date, sector)

    # Weekly sectors (NFL/NCAAF) declare scan_horizon_days so a daily-window
    # scan still persists a slate that is days out. persist_window only ever
    # widens the END of the range (never moves the start), so an explicit
    # user-selected range that already covers the horizon is unaffected; a
    # daily sector (no horizon) is returned unchanged.
    def _widen(lo: str, hi: str) -> tuple[str, str]:
        try:
            lo_d = date.fromisoformat(lo)
            hi_d = date.fromisoformat(hi)
        except ValueError:
            return lo, hi
        w_lo, w_hi = _persist_window(sector, lo_d, hi_d)
        return w_lo.isoformat(), w_hi.isoformat()

    if date_from and date_to:
        lo, hi = _widen(date_from, date_to)
        return lo <= day <= hi
    if date_from:
        # Open-ended upper bound already admits everything at/after date_from;
        # the horizon can't make it more permissive, so leave it.
        return day >= date_from
    if date_to:
        return day <= date_to
    today_str = date.today().isoformat()
    tomorrow_str = (date.today() + timedelta(days=1)).isoformat()
    lo, hi = _widen(today_str, tomorrow_str)
    if lo == today_str and hi == tomorrow_str:
        return day in (today_str, tomorrow_str)  # daily sector, exact default
    return lo <= day <= hi


async def _run_unified_scan(
    sectors: list[str],
    bankroll: float,
    kelly: float,
    fan_out_portfolio_ids: list[str] | None,
    date_from: str = "",
    date_to: str = "",
    selected_venues: list[str] | None = None,
    cash_by_venue: dict[str, float] | None = None,
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
    """Single shared scan path. Runs the coordinator once, logs game gaps to
    ``ev_predictions``, and (if requested) fans the same gaps out to active
    portfolios via ``log_portfolio_bet``.

    ``fan_out_portfolio_ids``:
      - ``None``  → skip portfolio fan-out entirely
      - ``[]``    → fan out to ALL active portfolios
      - ``[...]`` → fan out only to the listed portfolio ids

    Returns ``(cycle, gap_dicts, portfolio_results)``.
    """
    from evmax.agents.coordinator import AgentCoordinator

    coord = AgentCoordinator(
        sectors=sectors, bankroll=bankroll, kelly_fraction=kelly,
        selected_venues=selected_venues,
    )
    cycle = await coord.run_cycle()

    # Per-sector fetch/match ledger (scan_sector_stats) for the integrity
    # check's match-rate tripwire. Best-effort.
    try:
        from evmax.agents.cleanup.logger import log_scan_stats as _log_scan_stats
        _log_scan_stats(cycle.sector_stats, source="dashboard")
    except Exception:  # noqa: BLE001
        pass

    # Log game-level gaps to ev_predictions so "Pick Selected" can resolve by
    # market_id. Props live in prop_observations via the underlying cycle.
    try:
        from evmax.agents.cleanup.logger import log_gaps as _log_gaps
        # Persist only gaps inside the requested date window. The coordinator
        # cycle surfaces every game Kalshi has listed (days out, incl. series
        # games), but a ranged scan must not dump out-of-range rows into
        # ev_predictions — they'd leak into the dashboard's Open Positions,
        # which reads the persisted DB. The date filter previously applied only
        # to the displayed gap list (see api_scan), so persistence ignored the
        # range entirely. Portfolio fan-out below is intentionally NOT date-
        # bounded (it wants 2-4-days-out series games — see the comment there).
        loggable = [
            g for g in cycle.loggable_gaps()
            if _gap_in_scan_window(g.event_date, g.sector, date_from, date_to)
        ]
        if loggable:
            _log_gaps(
                loggable,
                sharp_weight_used=getattr(coord, "sharp_weight", None),
                bankroll_used=bankroll,
            )
    except Exception as _log_err:
        import structlog
        structlog.get_logger(__name__).warning("web_scan_log_failed", error=str(_log_err))

    # The dashboard scan view + portfolio fan-out show only actionable plays:
    # cycle.plays() drops partial-blend (shadow, $0.00-stake) gaps. They're
    # still logged above via loggable_gaps(). The dashboard deliberately does
    # NOT apply the CLI's min_prob/tiered-EV floor (it shows all ≥2% gaps).
    # GAP 3 (same-bet dual-venue collapse to one best-execution row) and GAP 2
    # (per-venue deployable-cash cap) are applied inside dashboard_play_dicts —
    # the one definition of the play list, shared with the Discord scan feed.
    # View-layer only — both venue rows were persisted above via
    # loggable_gaps(); the ledger fan-out below reduces further,
    # side-agnostically, to one position per game outcome.
    gap_dicts = dashboard_play_dicts(cycle, bankroll, cash_by_venue)

    portfolio_results: list[dict[str, Any]] = []
    if fan_out_portfolio_ids is not None:
        from evmax.portfolios import (
            list_portfolios, log_portfolio_bet, is_excluded_from_portfolio,
            select_best_execution_plays,
        )
        portfolios = list_portfolios(active_only=True)
        if fan_out_portfolio_ids:
            wanted = set(fan_out_portfolio_ids)
            portfolios = [p for p in portfolios if p.id in wanted]

        today_str = date.today().isoformat()

        # Best-execution collapse for the LEDGER only: the same market quoted
        # on both Kalshi and Polymarket US is one portfolio bet, not two. The
        # displayed gap_dicts keep both venue legs.
        fan_out_gaps = select_best_execution_plays(gap_dicts)

        for portfolio in portfolios:
            logged = 0
            for gap in fan_out_gaps:
                if _portfolio_gap_category(gap) not in portfolio.sectors:
                    continue
                if gap.get("market_type") == "map_handicap":
                    continue
                if is_excluded_from_portfolio(gap.get("sector"), gap.get("market_type")):
                    continue
                # No event-date floor: the scanner only emits gaps for games
                # Kalshi has actually listed, so anything that reaches here is
                # a real bettable market — restricting to today+tomorrow would
                # silently drop Finals/series games 2-4 days out.
                gap_for_log = dict(gap)
                gap_for_log["scan_date"] = today_str
                if log_portfolio_bet(
                    portfolio_id=portfolio.id,
                    gap=gap_for_log,
                    bankroll=portfolio.current_bankroll,
                    kelly=portfolio.kelly_fraction,
                ):
                    logged += 1
            portfolio_results.append({
                "portfolio_id": portfolio.id,
                "portfolio_name": portfolio.name,
                "gaps_logged": logged,
            })

    return cycle, gap_dicts, portfolio_results


def _scan_sector_specs() -> list[Any]:
    """Game (non-prop) categories eligible for the dashboard sector pickers.

    Sourced from the category registry (``data/categories.yaml``) so the
    frontend dropdowns and the scan default stay in sync with the one source
    of truth — no hardcoded sector lists. Props are excluded because the scan
    UI hides player-prop gaps, and ``disabled`` categories are dropped because
    nothing persists for them.
    """
    from evmax.categories import all_categories

    return [c for c in all_categories() if not c.is_prop and c.mode != "disabled"]


def _default_scan_sectors() -> str:
    """Comma-joined default sector string for a scan with no explicit sectors."""
    return ",".join(c.key for c in _scan_sector_specs())


@app.get("/api/categories")
async def api_categories() -> JSONResponse:
    """Sector options for the dashboard, sourced from the category registry.

    Keeps the frontend's sector dropdowns driven by ``data/categories.yaml``
    instead of duplicated hardcoded arrays.
    """
    cats = [
        {"key": c.key, "display_name": c.display_name, "mode": c.mode}
        for c in _scan_sector_specs()
    ]
    return JSONResponse({"categories": cats})


@app.get("/api/modes")
def api_modes() -> JSONResponse:
    """Read-only effective mode + reason per (category, market type, venue)."""
    from evmax.mode_report import mode_report

    return JSONResponse(mode_report())


@app.get("/api/balance")
async def api_balance(venue: str = Query("", alias="venue")) -> JSONResponse:
    """Live TOTAL account wealth per venue (cash + open positions), for the
    venue filter to seed the Kelly bankroll.

    ``{"balances": {"kalshi": 512.34, "polymarket_us": null}}`` — a null means
    no credentials / fetch failure, and the UI keeps the manual bankroll for
    that venue rather than sizing against a guess. Read-only; never mutates.
    """
    from evmax.clients.balances import SUPPORTED_VENUES, fetch_all_balances

    targets = [venue.lower()] if venue else list(SUPPORTED_VENUES)
    targets = [v for v in targets if v in SUPPORTED_VENUES]
    if not targets:
        return JSONResponse({"error": f"unknown venue {venue!r}"}, status_code=400)
    balances = await fetch_all_balances(targets)
    return JSONResponse({"balances": balances})


async def run_dashboard_scan(
    sectors_str: str = "",
    bankroll: float = 500.0,
    kelly: float = 0.5,
    date_from: str = "",
    date_to: str = "",
    bankroll_venue: str | None = None,
    fan_out_portfolios: bool = True,
    portfolio_ids: list[str] | None = None,
) -> dict[str, Any]:
    """The dashboard scan, as a plain coroutine: run one cycle, persist, fan out
    to portfolios, and return the ``/api/scan`` payload (``gaps`` is the
    Scan Results table — dashboard_play_dicts + filter_scan_view).

    ``/api/scan`` is a thin JSON wrapper over this; the Discord ``/scan`` slash
    command calls it directly so a scan run from Discord returns exactly the
    rows the React dashboard would show.
    """
    sectors_str = sectors_str or _default_scan_sectors()
    # Venue selection (dashboard dropdown): "" = Manual, "kalshi",
    # "polymarket_us", or "both". Resolves the Kelly base (total wealth of the
    # selected venues), the live-play scoping, and the per-venue deployable cash
    # for the fundability cap — all fail-soft to the manual bankroll. The source
    # is echoed so the UI shows whether real capital or the manual figure was
    # used.
    bankroll_venue = (bankroll_venue or "").strip().lower() or None
    from evmax.clients.balances import resolve_bankroll_plan
    plan = await resolve_bankroll_plan(bankroll, bankroll_venue)
    bankroll = plan.bankroll
    bankroll_source = plan.source

    sectors = [s.strip() for s in sectors_str.split(",") if s.strip()]
    fan_out_arg: list[str] | None = list(portfolio_ids or []) if fan_out_portfolios else None

    cycle, gap_dicts, portfolio_results = await _run_unified_scan(
        sectors=sectors,
        bankroll=bankroll,
        kelly=kelly,
        fan_out_portfolio_ids=fan_out_arg,
        date_from=date_from,
        date_to=date_to,
        selected_venues=plan.selected_venues,
        cash_by_venue=plan.cash_by_venue,
    )

    # Filter for the placement table view: date window (default today +
    # tomorrow), no esports map handicaps, no player props, nothing already
    # placed. Shared with the Discord feed via evmax.web.playlist.
    gaps = filter_scan_view(gap_dicts, date_from, date_to)

    return {
        "gaps": gaps,
        "markets_fetched": cycle.markets_fetched,
        "markets_matched": cycle.markets_matched,
        "sectors": sectors,
        "portfolio_results": portfolio_results,
        "bankroll": round(bankroll, 2),
        "bankroll_source": bankroll_source,
    }


@app.post("/api/scan")
async def api_scan(request: Request) -> JSONResponse:
    """Run a full agent scan and return EV gaps.

    Also fans the scan out to all active portfolios by default so the placement
    table and the portfolio cards are guaranteed to come from the same cycle.
    Set ``fan_out_portfolios: false`` to opt out, or pass ``portfolio_ids`` to
    target a subset.
    """
    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    payload = await run_dashboard_scan(
        sectors_str=body.get("sectors") or "",
        bankroll=float(body.get("bankroll", 500)),
        kelly=float(body.get("kelly", 0.5)),
        date_from=body.get("date_from", ""),
        date_to=body.get("date_to", ""),
        bankroll_venue=body.get("bankroll_venue"),
        fan_out_portfolios=body.get("fan_out_portfolios", True),
        portfolio_ids=body.get("portfolio_ids", []) or [],
    )
    return JSONResponse(payload)


@app.post("/api/verify")
async def api_verify(request: Request) -> JSONResponse:
    """Re-price open candidates at the LIVE ask (read-only; places nothing).

    Body: ``{"market_ids": [...], "bankroll"?, "kelly"?, "min_ev"?, "min_prob"?}``.
    Runs the same engine as ``agents verify`` / ``pick --live``; each result
    carries scan/live ask, delta, scan/live EV, live stake and keep/drop.
    """
    from evmax.web.verify import DEFAULT_MIN_EV, DEFAULT_MIN_PROB, verify_market_ids

    body = await request.json()
    market_ids = [m for m in (body.get("market_ids") or []) if isinstance(m, str) and m]
    if not market_ids:
        return JSONResponse({"error": "No market_ids provided"}, status_code=400)
    if len(market_ids) > 200:
        return JSONResponse({"error": "Too many market_ids (max 200)"}, status_code=400)

    bankroll = body.get("bankroll")
    conn = _conn()
    try:
        payload = await verify_market_ids(
            conn,
            market_ids,
            bankroll=float(bankroll) if bankroll else None,
            kelly=float(body.get("kelly", 0.5)),
            min_ev=float(body.get("min_ev", DEFAULT_MIN_EV)),
            min_prob=float(body.get("min_prob", DEFAULT_MIN_PROB)),
        )
    finally:
        conn.close()
    return JSONResponse(payload)


@app.post("/api/pick")
async def api_pick(request: Request) -> JSONResponse:
    """Mark selected bets as placed in the database.

    Accepts either:
      { "bets": [{"market_id": "...", "fill_price": 0.45, "fill_stake": 12.50}, ...] }
    or legacy:
      { "market_ids": ["..."] }
    """
    body = await request.json()
    bets_list: list[dict] = body.get("bets", [])

    # Legacy fallback: bare market_ids without price/stake
    if not bets_list:
        market_ids = body.get("market_ids", [])
        bets_list = [{"market_id": mid} for mid in market_ids]

    if not bets_list:
        return JSONResponse({"error": "No bets provided"}, status_code=400)

    now_str = datetime.now(timezone.utc).isoformat()
    conn = _conn()
    placed = 0
    skipped: list[dict] = []
    for bet in bets_list:
        mid = bet.get("market_id")
        if not mid:
            skipped.append({"market_id": None, "reason": "missing market_id"})
            continue

        # Diagnose why a market_id might not be pickable. Each branch is a
        # distinct silent-skip this endpoint used to swallow.
        diag = conn.execute(
            "SELECT kalshi_yes_price, kelly_fraction, bankroll_used, voided, mode, placed "
            "FROM ev_predictions WHERE market_id = ? ORDER BY id DESC LIMIT 1",
            (mid,),
        ).fetchone()
        if not diag:
            skipped.append({"market_id": mid, "reason": "not in ev_predictions (try rescanning)"})
            continue
        if diag["placed"] == 1:
            skipped.append({"market_id": mid, "reason": "already placed"})
            continue
        if diag["voided"] == 1:
            skipped.append({"market_id": mid, "reason": "voided (run a fresh scan to un-stick)"})
            continue
        if diag["mode"] != "live":
            skipped.append({"market_id": mid, "reason": f"mode={diag['mode']} (only live is pickable)"})
            continue

        # Use user-provided fill price/stake, fall back to scan defaults
        fill_price = bet.get("fill_price") or diag["kalshi_yes_price"]
        default_stake = round((diag["bankroll_used"] or 500.0) * (diag["kelly_fraction"] or 0.0), 2)
        fill_stake = bet.get("fill_stake") or default_stake

        conn.execute(
            "UPDATE ev_predictions SET placed = 1, placed_at = ?, placed_price = ?, placed_stake = ? WHERE market_id = ?",
            (now_str, fill_price, fill_stake, mid),
        )
        placed += 1
    conn.commit()
    conn.close()
    return JSONResponse({"placed": placed, "skipped": skipped})


@app.post("/api/fill")
async def api_fill(request: Request) -> JSONResponse:
    """Record filled maker limit orders as real placed positions.

    The dashboard counterpart of ``evmax agents fill``. A maker-only play is not
    crossable at the ask, so it persists as ``mode='shadow'`` and ``/api/pick``
    correctly refuses it — picking it would record a taker fill at a price that
    was never +EV. This endpoint is the other half of that workflow: once your
    resting order actually fills, it promotes the row to a live position with
    ``maker_fill=1`` so the P&L charges the maker fee.

    Body::

        { "fills": [{"market_id": "...", "fill_price": 0.47, "fill_stake": 12.5}, ...] }

    ``fill_price`` accepts cents (47) or a fraction (0.47). Rows that cannot be
    filled are reported in ``skipped`` with a reason slug rather than failing the
    whole batch, so one stale selection never discards the rest of the fills.
    """
    from evmax.agents.cleanup.maker_fill import (
        MakerFillError, _as_dict, record_maker_fill,
    )

    body = await request.json()
    fills_list: list[dict] = body.get("fills", [])
    if not fills_list:
        return JSONResponse({"error": "No fills provided"}, status_code=400)

    conn = _conn()
    recorded: list[dict[str, Any]] = []
    skipped: list[dict] = []
    for item in fills_list:
        mid = item.get("market_id")
        try:
            result = record_maker_fill(
                conn, mid, item.get("fill_price"), item.get("fill_stake"),
            )
        except MakerFillError as err:
            skipped.append({"market_id": mid, "reason": str(err)})
            continue
        recorded.append(_as_dict(result))
    conn.commit()
    conn.close()
    return JSONResponse({"filled": len(recorded), "fills": recorded, "skipped": skipped})


@app.get("/api/resting-orders")
def api_resting_orders() -> JSONResponse:
    """Limit orders the user logged as resting (Portfolio → Resting orders).

    RECORD-ONLY: nothing here places or cancels an exchange order. Each row
    carries a kickoff time and a status (``resting`` / ``past_kickoff``);
    ``past_kickoff`` means the user should cancel the order on the exchange.
    Fills go through ``POST /api/fill``; cancels through ``POST /api/orders/cancel``.
    """
    from evmax.agents.cleanup.resting_orders import list_resting_orders

    now = datetime.now(timezone.utc)
    conn = _conn()
    try:
        orders = list_resting_orders(conn, now=now)
    finally:
        conn.close()
    for o in orders:
        o["display_label"] = _display_label_for_row(o)
    return JSONResponse({"now": now.isoformat(), "orders": orders})


@app.get("/api/maker-pilot")
def api_maker_pilot(sector: str = Query("nfl")) -> JSONResponse:
    """Maker-pilot checkpoint readout (shown on the Board page)."""
    from evmax.agents.cleanup.resting_orders import pilot_readout

    conn = _conn()
    try:
        readout = pilot_readout(conn, sector)
    finally:
        conn.close()
    return JSONResponse(readout)


@app.post("/api/orders")
async def api_log_orders(request: Request) -> JSONResponse:
    """Log limit orders the user rested on the exchange by hand (record-only).

    Body: ``{"orders": [{"market_id": "...", "price": 0.25, "stake": 12.5}]}``.
    ``price`` accepts cents or a fraction. Bad rows come back in ``skipped``.
    """
    from evmax.agents.cleanup.limit_orders import LimitOrderError, log_limit_order

    body = await request.json()
    orders: list[dict] = body.get("orders", [])
    if not orders:
        return JSONResponse({"error": "No orders provided"}, status_code=400)
    conn = _conn()
    logged: list[dict[str, Any]] = []
    skipped: list[dict] = []
    try:
        for item in orders:
            mid = item.get("market_id")
            try:
                logged.append(log_limit_order(conn, mid, item.get("price"), item.get("stake")))
            except LimitOrderError as err:
                skipped.append({"market_id": mid, "reason": str(err)})
        conn.commit()
    finally:
        conn.close()
    return JSONResponse({"logged": len(logged), "orders": logged, "skipped": skipped})


@app.post("/api/orders/cancel")
async def api_cancel_orders(request: Request) -> JSONResponse:
    """Mark logged resting orders cancelled. Body: ``{"market_ids": [...]}``."""
    from evmax.agents.cleanup.limit_orders import LimitOrderError, cancel_limit_order

    body = await request.json()
    market_ids: list[str] = body.get("market_ids", [])
    if not market_ids:
        return JSONResponse({"error": "No market_ids provided"}, status_code=400)
    conn = _conn()
    cancelled = 0
    skipped: list[dict] = []
    try:
        for mid in market_ids:
            try:
                cancel_limit_order(conn, mid)
                cancelled += 1
            except LimitOrderError as err:
                skipped.append({"market_id": mid, "reason": str(err)})
        conn.commit()
    finally:
        conn.close()
    return JSONResponse({"cancelled": cancelled, "skipped": skipped})


@app.post("/api/update-placed")
async def api_update_placed(request: Request) -> JSONResponse:
    """Update fill price and stake on already-placed bets."""
    body = await request.json()
    edits: list[dict] = body.get("edits", [])
    if not edits:
        return JSONResponse({"error": "No edits provided"}, status_code=400)

    conn = _conn()
    updated = 0
    for edit in edits:
        mid = edit.get("market_id")
        price = edit.get("fill_price")
        stake = edit.get("fill_stake")
        if not mid:
            continue
        # Partial updates: only set columns the caller provided. If the user
        # only edits stake (odds left blank), price comes through as None and
        # we must not overwrite the existing placed_price with NULL.
        sets, params = [], []
        if price is not None:
            sets.append("placed_price = ?")
            params.append(price)
        if stake is not None:
            sets.append("placed_stake = ?")
            params.append(stake)
        if not sets:
            continue
        params.append(mid)
        cur = conn.execute(
            f"UPDATE ev_predictions SET {', '.join(sets)} WHERE market_id = ? AND placed = 1",
            params,
        )
        if cur.rowcount > 0:
            updated += 1
    conn.commit()
    conn.close()
    return JSONResponse({"updated": updated})


@app.post("/api/unplace")
async def api_unplace(request: Request) -> JSONResponse:
    """Remove placed status from bets (un-pick them)."""
    from evmax.agents.cleanup.limit_orders import restore_order_resting

    body = await request.json()
    market_ids: list[str] = body.get("market_ids", [])
    if not market_ids:
        return JSONResponse({"error": "No market_ids provided"}, status_code=400)

    conn = _conn()
    removed = 0
    for mid in market_ids:
        # Un-placing a maker fill must undo the whole promotion record_maker_fill
        # made, not just the placement:
        #   maker_fill -> 0, because _bet_pnl charges the MAKER fee off this flag.
        #     Leaving it set would price a later TAKER pick at the maker fee.
        #   mode -> 'shadow', because the row only became live as part of that
        #     promotion. A maker-only play is not crossable at the ask, so
        #     leaving it live would make it taker-pickable at a price that was
        #     never +EV.
        # Demoting to shadow is safe even for a row that was already live before
        # its fill: log_gaps upgrades an unplaced shadow row back to live on the
        # next scan that still qualifies it (prediction_upgraded_shadow_to_live).
        cur = conn.execute(
            "UPDATE ev_predictions SET placed = 0, placed_at = NULL, placed_price = NULL, "
            "placed_stake = NULL, mode = CASE WHEN maker_fill = 1 THEN 'shadow' ELSE mode END, "
            "maker_fill = 0 WHERE market_id = ? AND placed = 1",
            (mid,),
        )
        if cur.rowcount > 0:
            removed += 1
            # A filled logged limit order goes back to resting (undo of Filled).
            restore_order_resting(conn, mid)
    conn.commit()
    conn.close()
    return JSONResponse({"removed": removed})


@app.post("/api/resolve")
async def api_resolve(request: Request) -> JSONResponse:
    """Resolve outcomes for a given date (defaults to yesterday).

    Symmetric with ``/api/scan``'s portfolio fan-out: after resolving the
    date's ev_outcomes, this also syncs portfolio bets against those freshly
    resolved outcomes (unless ``sync_portfolios=false``), so the dashboard
    "Resolve" button is one click for both dashboard *and* portfolio outcomes —
    no separate "Sync Outcomes" trip required.
    """
    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    target = body.get("date")
    if target:
        d = date.fromisoformat(target)
    else:
        d = date.today() - timedelta(days=1)
    sync_portfolios = body.get("sync_portfolios", True)

    from evmax.agents.cleanup.resolver import resolve_outcomes_for_date
    result = await resolve_outcomes_for_date(d)

    portfolio_resolved = 0
    if sync_portfolios:
        # sync_portfolio_outcomes() calls asyncio.run() internally, so it
        # cannot run inside this already-running event loop — hand it to a
        # worker thread (same way Starlette runs the sync /sync-outcomes route).
        from starlette.concurrency import run_in_threadpool
        from evmax.portfolios import sync_portfolio_outcomes
        portfolio_resolved = await run_in_threadpool(sync_portfolio_outcomes)

    return JSONResponse({
        "date": d.isoformat(),
        "resolved": result["resolved"],
        "failed": result["failed"],
        "unmatched": result.get("unmatched", [])[:20],
        "portfolio_resolved": portfolio_resolved,
    })


@app.get("/api/portfolios")
def api_portfolios() -> JSONResponse:
    from evmax.portfolios import list_portfolios, get_portfolio_stats_batch
    portfolios = list_portfolios(active_only=True)
    stats = get_portfolio_stats_batch(portfolios)
    return JSONResponse([{**p.to_dict(), **stats[p.id]} for p in portfolios])


@app.post("/api/portfolios")
async def api_create_portfolio(request: Request) -> JSONResponse:
    from evmax.portfolios import create_portfolio
    body = await request.json()
    p = create_portfolio(
        portfolio_id=body["id"],
        name=body["name"],
        sectors=body["sectors"],
        bankroll=float(body["bankroll"]),
        kelly_fraction=float(body.get("kelly_fraction", 0.5)),
        scenario=body.get("scenario", "moderate"),
    )
    return JSONResponse(p.to_dict())


@app.post("/api/portfolios/create-defaults")
def api_create_defaults() -> JSONResponse:
    from evmax.portfolios import create_default_portfolios
    created = create_default_portfolios()
    return JSONResponse({"created": len(created), "portfolios": [p.to_dict() for p in created]})


@app.post("/api/portfolios/create-prop-defaults")
def api_create_prop_defaults() -> JSONResponse:
    """Create prop-only portfolios with simulated bets backfilled from
    prop_observations. Safe to call repeatedly — INSERT OR IGNORE on both
    portfolios and portfolio_bets means existing rows are preserved."""
    from evmax.portfolios import create_prop_portfolios
    created = create_prop_portfolios(backfill=True)
    return JSONResponse({"created": len(created), "portfolios": [p.to_dict() for p in created]})


@app.get("/api/portfolios/{portfolio_id}")
def api_portfolio_detail(portfolio_id: str) -> JSONResponse:
    from evmax.portfolios import (
        DETAIL_BET_COLUMNS, get_portfolio, get_portfolio_bets, get_portfolio_stats,
    )
    p = get_portfolio(portfolio_id)
    if not p:
        return JSONResponse({"error": "Portfolio not found"}, status_code=404)
    stats = get_portfolio_stats(portfolio_id)
    bets = get_portfolio_bets(portfolio_id, columns=DETAIL_BET_COLUMNS)
    return JSONResponse({**p.to_dict(), **stats, "bets": bets})


@app.delete("/api/portfolios/{portfolio_id}")
def api_delete_portfolio(portfolio_id: str) -> JSONResponse:
    from evmax.portfolios import delete_portfolio
    ok = delete_portfolio(portfolio_id)
    return JSONResponse({"deleted": ok})


@app.post("/api/portfolios/scan")
async def api_portfolio_scan(request: Request) -> JSONResponse:
    """Thin alias over ``/api/scan`` for the PortfolioGrid "Scan All" button.
    Runs the same unified scan path so portfolio-card results and the
    placement table always come from the same coordinator cycle.
    """
    from evmax.portfolios import list_portfolios

    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    portfolio_ids: list[str] = body.get("portfolio_ids", [])

    portfolios = list_portfolios(active_only=True)
    if portfolio_ids:
        portfolios = [p for p in portfolios if p.id in portfolio_ids]

    if not portfolios:
        return JSONResponse({"error": "No active portfolios"}, status_code=400)

    # Coordinator scans by base sector — strip the '_props' suffix from
    # portfolio sector keys when telling it what to fetch. The fan-out helper
    # re-derives the '{sector}_props' key when matching gaps to portfolios.
    base_sectors = sorted({
        (s[: -len("_props")] if s.endswith("_props") else s)
        for p in portfolios for s in p.sectors
    })

    cycle, _gap_dicts, portfolio_results = await _run_unified_scan(
        sectors=base_sectors,
        bankroll=500,
        kelly=0.5,
        fan_out_portfolio_ids=[p.id for p in portfolios],
    )

    return JSONResponse({
        "portfolios_scanned": len(portfolios),
        "markets_fetched": cycle.markets_fetched,
        "markets_matched": cycle.markets_matched,
        "results": portfolio_results,
    })


@app.post("/api/portfolios/sync-outcomes")
def api_sync_outcomes() -> JSONResponse:
    from evmax.portfolios import sync_portfolio_outcomes
    count = sync_portfolio_outcomes()
    return JSONResponse({"resolved": count})


@app.post("/api/metrics")
async def api_metrics(request: Request) -> JSONResponse:
    """Return calibration metrics."""
    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    weeks = int(body.get("weeks", 4))

    conn = _conn()
    since = (date.today() - timedelta(weeks=weeks)).isoformat()
    rows = conn.execute(
        """
        SELECT p.sector, p.market_type, p.blended_true_prob, p.sharp_true_prob,
               p.ev_pct, p.kalshi_clv_pct, p.kelly_fraction, p.bankroll_used,
               p.placed_stake, p.placed_price, p.kalshi_yes_price, p.venue, o.outcome
        FROM ev_predictions p
        JOIN ev_outcomes o ON p.market_id = o.market_id
        WHERE p.voided = 0 AND o.outcome IS NOT NULL AND p.event_date >= ?
          AND p.mode = 'live'
        """,
        (since,),
    ).fetchall()
    conn.close()

    if not rows:
        return JSONResponse({"error": "No resolved bets in date range", "weeks": weeks})

    rows = [dict(r) for r in rows]
    n = len(rows)
    brier_model = sum((r["blended_true_prob"] - r["outcome"]) ** 2 for r in rows) / n
    brier_sharp = sum((r["sharp_true_prob"] - r["outcome"]) ** 2 for r in rows) / n
    wins = sum(1 for r in rows if r["outcome"] == 1)

    # Calibration buckets
    buckets: dict[str, dict] = {}
    for r in rows:
        p = r["blended_true_prob"]
        if p < 0.3:
            label = "<30%"
        elif p < 0.5:
            label = "30-50%"
        elif p < 0.7:
            label = "50-70%"
        else:
            label = ">70%"
        if label not in buckets:
            buckets[label] = {"n": 0, "pred_sum": 0.0, "actual_sum": 0}
        buckets[label]["n"] += 1
        buckets[label]["pred_sum"] += p
        buckets[label]["actual_sum"] += r["outcome"]

    calibration = []
    for label in ["<30%", "30-50%", "50-70%", ">70%"]:
        b = buckets.get(label)
        if b and b["n"] > 0:
            calibration.append({
                "bucket": label, "n": b["n"],
                "predicted": round(b["pred_sum"] / b["n"] * 100, 1),
                "actual": round(b["actual_sum"] / b["n"] * 100, 1),
            })

    # Per-sector performance — CLV, EV%, ROI. CLV (kalshi_clv_pct) is already
    # stored in percentage points; ev_pct is a fraction (0.07 → 7%). ROI is
    # realized P&L / staked, same sizing fallback as _sector_breakdown.
    by_sector: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_sector.setdefault(r["sector"] or "?", []).append(r)
    sectors = []
    for sector, bs in by_sector.items():
        wins_s = sum(1 for b in bs if b["outcome"] == 1)
        pnl = sum(_bet_pnl(b) for b in bs)
        staked = sum(
            (b.get("placed_stake") or (b.get("bankroll_used") or 250.0) * (b.get("kelly_fraction") or 0.0))
            for b in bs
        )
        clvs = [b["kalshi_clv_pct"] for b in bs if b["kalshi_clv_pct"] is not None]
        evs = [b["ev_pct"] for b in bs if b["ev_pct"] is not None]
        brier_m = sum((b["blended_true_prob"] - b["outcome"]) ** 2 for b in bs) / len(bs)
        brier_s = sum((b["sharp_true_prob"] - b["outcome"]) ** 2 for b in bs) / len(bs)
        sectors.append({
            "sector": sector,
            "bets": len(bs),
            "win_rate": round(100.0 * wins_s / len(bs), 1),
            "pnl": round(pnl, 2),
            "roi_pct": round(100.0 * pnl / max(staked, 0.01), 2),
            "avg_ev_pct": round(100.0 * sum(evs) / len(evs), 2) if evs else None,
            "avg_clv_pct": round(sum(clvs) / len(clvs), 2) if clvs else None,
            "clv_n": len(clvs),
            "brier_model": round(brier_m, 4),
            "brier_sharp": round(brier_s, 4),
        })
    sectors.sort(key=lambda s: s["pnl"], reverse=True)

    return JSONResponse({
        "weeks": weeks, "n": n, "wins": wins, "win_rate": round(100 * wins / n, 1),
        "brier_model": round(brier_model, 4), "brier_sharp": round(brier_sharp, 4),
        "calibration": calibration,
        "sectors": sectors,
    })


@app.post("/api/arb/scan")
async def api_arb_scan(request: Request) -> JSONResponse:
    """Cross-venue (Kalshi vs Polymarket US) arb scan — mirrors `evmax arb scan`.

    Read-only: fetches both venues' live books per sector and returns every
    complete-outcome basket whose fee-inclusive cost is at most ``max_cost``
    (default 1.02 keeps 2pp near-misses visible; 1.0 = true arbs only).
    Nothing is persisted and no orders are placed. Asks are REST snapshots —
    depth/price must be verified live before acting.
    """
    body = await request.json() if request.headers.get("content-type") == "application/json" else {}
    sectors_str = body.get("sectors") or ""
    max_cost = float(body.get("max_cost", 1.02))
    include_in_play = bool(body.get("include_in_play", False))

    from evmax.arb import fetch_arb_markets, find_arbs
    from evmax.clients.polymarket_us import POLYMARKET_US_LEAGUE_MAP

    # Default matches the CLI: every sector both venues carry. Kalshi-only
    # sectors are still scannable (self-arb baskets only).
    sector_list = (
        [s.strip().lower() for s in sectors_str.split(",") if s.strip()]
        or list(POLYMARKET_US_LEAGUE_MAP)
    )
    pools = await fetch_arb_markets(sector_list)

    arbs = []
    sector_counts = []
    for sector, pool in pools.items():
        n_kalshi = sum(1 for m in pool if m.source.value == "kalshi")
        found = find_arbs(pool, max_net_cost=max_cost, include_in_play=include_in_play)
        arbs.extend(found)
        sector_counts.append({
            "sector": sector,
            "kalshi": n_kalshi,
            "polymarket_us": len(pool) - n_kalshi,
            "baskets": len(found),
        })

    arbs.sort(key=lambda a: a.net_cost)
    return JSONResponse({
        "arbs": [
            {
                "sector": a.sector,
                "event_title": a.event_title,
                "event_date": a.event_date.isoformat() if a.event_date else None,
                "market_desc": a.market_desc,
                "legs": [
                    {
                        "venue": leg.venue,
                        "market_id": leg.market_id,
                        "side": leg.side,
                        "outcome": leg.outcome,
                        "ask": round(leg.ask, 4),
                        "fee": round(leg.fee, 4),
                        "volume_usd": round(leg.volume_usd, 2),
                    }
                    for leg in a.legs
                ],
                "gross_cost": round(a.gross_cost, 4),
                "net_cost": round(a.net_cost, 4),
                "net_edge": round(a.net_edge, 4),
                "cross_venue": a.cross_venue,
                "in_play": a.in_play,
                "min_volume_usd": round(min(leg.volume_usd for leg in a.legs), 2),
            }
            for a in arbs
        ],
        "sectors": sector_counts,
        "max_cost": max_cost,
    })


# ---------------------------------------------------------------------------
# React SPA — must be last so /api/* routes match first
# ---------------------------------------------------------------------------

if (SPA_DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=str(SPA_DIST / "assets")), name="spa-assets")

    @app.get("/", response_class=HTMLResponse)
    def spa_root() -> FileResponse:
        return FileResponse(SPA_DIST / "index.html")

    @app.get("/{path:path}", response_class=HTMLResponse)
    def spa_catchall(path: str) -> FileResponse:
        candidate = SPA_DIST / path
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(SPA_DIST / "index.html")
else:
    @app.get("/", response_class=HTMLResponse)
    def spa_missing() -> HTMLResponse:
        return HTMLResponse(
            "<h1>frontend not built</h1>"
            "<p>Run <code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code>, "
            "then restart <code>evmax dashboard serve</code>.</p>",
            status_code=503,
        )
