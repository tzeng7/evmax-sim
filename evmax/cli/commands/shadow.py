"""Shadow-mode bet inspection and promotion commands.

Registered as `evmax cleanup shadow <subcommand>` via cleanup.py.

Three commands:
  show     — list recent shadow predictions + resolved outcomes
  metrics  — Brier / ROI / win-rate for shadow predictions (per-category)
  promote  — flip a category from `shadow` to `live` in data/categories.yaml

Shadow mode is the ARCH-11 feature that lets the scanner log predictions
for a category without touching the bankroll. It's the validation path
for MODEL-9 (NFL props): run in shadow during the 2026 NFL regular
season, capture pre-game prices at scan time, resolve outcomes via
ESPN boxscore, compare ROI against the Stage 4 backtest number. If the
edge holds, `promote` flips the category to `live` and real bets start.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import typer
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from evmax.models.market import is_prop_event

app = typer.Typer(
    help="Inspect shadow-mode predictions and promote categories to live."
)
console = Console()


_CATEGORIES_YAML = Path(__file__).resolve().parents[3] / "data" / "categories.yaml"


def _format_why(diagnostics_json: Optional[str]) -> str:
    """Compact one-line rendering of a model_diagnostics JSON blob.

    ``missing:elo,form · gated:tennis_surface(0.30)`` — missing means the
    lookup found nothing (player/team absent from state, recoverable by
    seeding); gated means the agent predicted but fell at the confidence
    gate (known but thin).
    """
    if not diagnostics_json:
        return "[dim]—[/dim]"
    import json as _json

    try:
        diag = _json.loads(diagnostics_json)
    except (ValueError, TypeError):
        return "[dim]?[/dim]"
    parts = []
    missing = diag.get("missing") or []
    if missing:
        parts.append("missing:" + ",".join(missing))
    gated = diag.get("gated") or {}
    if gated:
        parts.append(
            "gated:" + ",".join(
                f"{name}({rec.get('conf', '?')})" for name, rec in gated.items()
            )
        )
    return " · ".join(parts) if parts else "[dim]full[/dim]"


# ---------------------------------------------------------------------------
# show
# ---------------------------------------------------------------------------

def _fetch_prop_shadow_rows(
    conn, since: str, category: Optional[str], *, resolved_only: bool, limit: Optional[int] = None
) -> list[dict]:
    """Shadow rows from ``prop_observations`` shaped like the ``ev_predictions``
    columns ``show`` / ``metrics`` read.

    Player props are logged to ``prop_observations``, never ``ev_predictions``
    (`log_prop_observations`), so a ``*_props`` category must be read from here —
    the ev_predictions query is structurally empty for them. ``blended_true_prob``
    carries ``sharp_prob`` (the anchor-derived P(over)): prop rows have no blend.
    Returns [] for a non-prop ``category``.
    """
    where = ["mode = 'shadow'", "scan_date >= ?"]
    params: list = [since]
    if category:
        if not category.endswith("_props"):
            return []
        where.append("sector = ?")
        params.append(category[: -len("_props")])
    if resolved_only:
        where.append("outcome IS NOT NULL")
    sql = f"""
        SELECT scan_date, event_date, sector, event_id, event_title, player_name,
               stat_type, line, captured_yes_price, sharp_prob, ev_pct, outcome
        FROM prop_observations
        WHERE {' AND '.join(where)}
        ORDER BY scan_date DESC, ev_pct DESC
        {f'LIMIT {int(limit)}' if limit else ''}
    """
    out = []
    for r in conn.execute(sql, params).fetchall():
        out.append({
            "scan_date": r["scan_date"], "event_date": r["event_date"],
            "sector": r["sector"], "event_id": r["event_id"],
            "event_title": r["event_title"] or r["player_name"],
            "yes_team": f"{r['player_name']} {r['stat_type']}",
            "market_type": "player_prop", "model_sources": None,
            "line": r["line"], "captured_yes_price": r["captured_yes_price"],
            "blended_true_prob": r["sharp_prob"], "ev_pct": r["ev_pct"],
            "model_diagnostics": None, "kelly_fraction": None, "volume_usd": None,
            "outcome": r["outcome"],
        })
    return out



@app.command("show")
def show(
    days: int = typer.Option(7, "--days", "-d", help="Look back this many days."),
    category: Optional[str] = typer.Option(
        None, "--category", "-c",
        help="Filter by category key (e.g. 'nfl_props'). Default: all.",
    ),
    resolved_only: bool = typer.Option(
        False, "--resolved", help="Only show rows that have a settled outcome."
    ),
    why: bool = typer.Option(
        False, "--why",
        help="Add a Why column from model_diagnostics: which models were "
             "missing (player/team absent from state) or confidence-gated "
             "(known but thin) on each row.",
    ),
    league: Optional[str] = typer.Option(
        None, "--league", "-l",
        help="Restrict to one league inside a multi-league sector (soccer: "
             "epl/laliga/bundesliga/seriea/ligue1/ucl/uel/mls).",
    ),
) -> None:
    """Show recent shadow predictions with model_prob, captured_yes_price,
    resolved outcome (if any), and edge."""
    from evmax.agents.cleanup.db import get_connection

    since = (date.today() - timedelta(days=days)).isoformat()
    where = ["p.mode = 'shadow'", "p.scan_date >= ?"]
    params: list = [since]
    if category:
        # For game categories the sector matches the category key directly;
        # for prop categories the key is `{sector}_props` so we match both.
        if category.endswith("_props"):
            where.append("(p.sector = ? AND p.event_id LIKE '%::prop::%')")
            params.append(category[: -len("_props")])
        else:
            where.append("p.sector = ?")
            params.append(category)
    if league:
        where.append("p.league = ?")
        params.append(league.lower())
    if resolved_only:
        where.append("o.outcome IS NOT NULL")

    sql = f"""
        SELECT p.scan_date, p.event_date, p.sector, p.event_title,
               p.yes_team, p.market_type, p.line,
               p.captured_yes_price, p.blended_true_prob, p.ev_pct,
               p.kelly_fraction, p.model_version, p.model_diagnostics,
               o.outcome
        FROM ev_predictions p
        LEFT JOIN ev_outcomes o ON p.market_id = o.market_id
        WHERE {' AND '.join(where)}
        ORDER BY p.scan_date DESC, p.ev_pct DESC
        LIMIT 200
    """
    with get_connection() as conn:
        if category and category.endswith("_props"):
            rows = _fetch_prop_shadow_rows(
                conn, since, category, resolved_only=resolved_only, limit=200
            )
        else:
            rows = conn.execute(sql, params).fetchall()

    if not rows:
        console.print(
            f"[yellow]No shadow predictions in the last {days} day(s)"
            + (f" for {category}" if category else "")
            + (f" league={league}" if league else "")
            + ".[/yellow]"
        )
        return

    table = Table(
        title=f"Shadow predictions — last {days} days",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=False,
    )
    table.add_column("Scan", width=10)
    table.add_column("Game", width=10)
    table.add_column("Sector", width=8)
    table.add_column("Event", min_width=22, no_wrap=False)
    table.add_column("Bet", width=14)
    table.add_column("Captured", justify="right", width=10)
    table.add_column("Model", justify="right", width=8)
    table.add_column("EV%", justify="right", width=7)
    table.add_column("Outcome", width=10)
    if why:
        table.add_column("Why (missing / gated)", min_width=20, no_wrap=False)

    n_resolved = n_wins = 0
    for r in rows:
        outcome = r["outcome"]
        if outcome is None:
            outcome_str = "[dim]pending[/dim]"
        elif outcome == 1:
            outcome_str = "[green]WIN[/green]"
            n_resolved += 1
            n_wins += 1
        else:
            outcome_str = "[red]LOSS[/red]"
            n_resolved += 1

        captured = r["captured_yes_price"]
        captured_str = f"{captured:.3f}" if captured is not None else "—"
        model_prob = r["blended_true_prob"]
        model_str = f"{model_prob:.3f}" if model_prob is not None else "—"
        ev_pct = r["ev_pct"]
        ev_str = f"{ev_pct*100:+.1f}%" if ev_pct is not None else "—"

        bet_label = r["yes_team"] or ""
        if r["market_type"]:
            bet_label += f" {r['market_type']}"
        if r["line"] is not None:
            bet_label += f" {r['line']:+.1f}"

        row_cells = [
            (r["scan_date"] or "")[-5:],
            (r["event_date"] or "")[-5:] if r["event_date"] else "—",
            r["sector"] or "",
            r["event_title"] or "",
            bet_label.strip(),
            captured_str,
            model_str,
            ev_str,
            outcome_str,
        ]
        if why:
            row_cells.append(_format_why(r["model_diagnostics"]))
        table.add_row(*row_cells)

    console.print(table)
    console.print(
        f"[dim]{len(rows)} rows · "
        f"{n_resolved} resolved · "
        f"{n_wins} wins ({(n_wins/n_resolved*100) if n_resolved else 0:.0f}%)[/dim]"
    )


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


@app.command("metrics")
def metrics(
    days: int = typer.Option(30, "--days", "-d", help="Look back this many days."),
    category: Optional[str] = typer.Option(
        None, "--category", "-c", help="Filter by category key. Default: all shadow categories."
    ),
    include_contaminated: bool = typer.Option(
        False,
        "--include-contaminated",
        help="Include rows produced by a superseded code state (default: excluded). "
        "Off by default so the promotion gate only scores current-code rows.",
    ),
    league: Optional[str] = typer.Option(
        None, "--league", "-l",
        help="Restrict to one league inside a multi-league sector (soccer: "
             "epl/laliga/bundesliga/seriea/ligue1/ucl/uel/mls).",
    ),
) -> None:
    """Compute Brier score, accuracy, and ROI for shadow predictions.

    Used by MODEL-9 validation — compare these numbers against the
    Stage 4 backtest to decide whether a category's edge is real or
    was retrospective leakage.

    By default, rows produced by a superseded code state are excluded (see
    evmax/agents/cleanup/contamination.py) so a contaminated sample can't drive
    a wrong promote decision. The count of excluded rows is reported; pass
    --include-contaminated to score the raw sample instead.
    """
    from evmax.agents.cleanup.contamination import is_contaminated_row
    from evmax.agents.cleanup.db import get_connection

    since = (date.today() - timedelta(days=days)).isoformat()
    where = ["p.mode = 'shadow'", "p.scan_date >= ?", "o.outcome IS NOT NULL"]
    params: list = [since]
    if category:
        if category.endswith("_props"):
            where.append("(p.sector = ? AND p.event_id LIKE '%::prop::%')")
            params.append(category[: -len("_props")])
        else:
            where.append("p.sector = ?")
            params.append(category)
    if league:
        where.append("p.league = ?")
        params.append(league.lower())

    sql = f"""
        SELECT p.sector, p.event_id, p.market_type, p.model_sources, p.line,
               p.logged_at, p.venue, p.league,
               p.captured_yes_price, p.blended_true_prob,
               p.ev_pct, p.kelly_fraction, p.volume_usd, o.outcome
        FROM ev_predictions p
        INNER JOIN ev_outcomes o ON p.market_id = o.market_id
        WHERE {' AND '.join(where)}
    """
    with get_connection() as conn:
        if category and category.endswith("_props"):
            rows = []
        else:
            rows = list(conn.execute(sql, params).fetchall())
        if not league:  # prop rows carry no league
            rows += _fetch_prop_shadow_rows(conn, since, category, resolved_only=True)

    # Drop rows from superseded code states unless explicitly included, and
    # tally how many were excluded per category for transparency.
    excluded_by_category: dict[str, int] = {}
    if not include_contaminated:
        kept = []
        for r in rows:
            if is_contaminated_row(r):
                key = r["sector"] or "unknown"
                if is_prop_event(r["event_id"]):
                    key = f"{key}_props"
                excluded_by_category[key] = excluded_by_category.get(key, 0) + 1
            else:
                kept.append(r)
        rows = kept

    if not rows:
        msg = (
            f"[yellow]No resolved shadow predictions in the last {days} day(s)"
            + (f" for {category}" if category else "")
            + ".[/yellow]"
        )
        console.print(msg)
        if excluded_by_category:
            n_excl = sum(excluded_by_category.values())
            console.print(
                f"[dim]({n_excl} contaminated row(s) excluded — superseded code "
                f"state. Pass --include-contaminated to score them.)[/dim]"
            )
        return

    # Group by category key (game vs prop)
    by_category: dict[str, list] = {}
    for r in rows:
        key = r["sector"] or "unknown"
        if is_prop_event(r["event_id"]):
            key = f"{key}_props"
        by_category.setdefault(key, []).append(r)

    table = Table(
        title=f"Shadow metrics — last {days} days",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    table.add_column("Category", width=14)
    table.add_column("N", justify="right", width=6)
    table.add_column("Excl", justify="right", width=6)
    table.add_column("Accuracy", justify="right", width=10)
    table.add_column("Brier", justify="right", width=9)
    table.add_column("LogLoss", justify="right", width=9)
    table.add_column("ROI (flat)", justify="right", width=11)
    table.add_column("WinRate", justify="right", width=9)

    for cat_key in sorted(by_category.keys()):
        cat_rows = by_category[cat_key]
        n = len(cat_rows)
        hits = sum(1 for r in cat_rows if r["outcome"] == 1)
        predictions = [r["blended_true_prob"] for r in cat_rows]
        outcomes = [r["outcome"] for r in cat_rows]

        brier = sum((p - o) ** 2 for p, o in zip(predictions, outcomes)) / n
        eps = 1e-7
        log_loss = -sum(
            o * math.log(max(eps, min(1 - eps, p))) + (1 - o) * math.log(max(eps, min(1 - eps, 1 - p)))
            for p, o in zip(predictions, outcomes)
        ) / n
        # Directional accuracy — model picks the side it thinks is more likely
        acc = sum(1 for p, o in zip(predictions, outcomes) if (p >= 0.5) == (o == 1)) / n

        # ROI at flat $1/bet using captured_yes_price. Only rows with a
        # captured price participate. Positive if actual outcome (1/0)
        # is the YES side we modelled.
        stake = 0.0
        pnl = 0.0
        wins_roi = 0
        for r in cat_rows:
            price = r["captured_yes_price"]
            if price is None or price <= 0 or price >= 1:
                continue
            # We only "bet" when the model has an edge at ev_threshold >= 2%
            if r["ev_pct"] is None or r["ev_pct"] < 0.02:
                continue
            stake += 1.0
            if r["outcome"] == 1:
                wins_roi += 1
                pnl += (1.0 / price) - 1.0
            else:
                pnl -= 1.0
        roi = pnl / stake if stake > 0 else 0.0
        win_rate = wins_roi / stake if stake > 0 else 0.0

        roi_color = "green" if roi > 0 else "red"
        brier_color = "green" if brier < 0.22 else ("yellow" if brier < 0.25 else "red")

        excl = excluded_by_category.get(cat_key, 0)
        excl_str = f"[yellow]{excl}[/yellow]" if excl else "[dim]0[/dim]"

        table.add_row(
            cat_key,
            str(n),
            excl_str,
            f"{acc * 100:.1f}%",
            f"[{brier_color}]{brier:.4f}[/{brier_color}]",
            f"{log_loss:.4f}",
            f"[{roi_color}]{roi * 100:+.1f}%[/{roi_color}]",
            f"{win_rate * 100:.1f}%",
        )

    # Categories that were *entirely* contaminated have no surviving rows, so
    # they never reach the table above — surface them explicitly so a wiped-out
    # sample doesn't look like "no data."
    for cat_key, n_excl in sorted(excluded_by_category.items()):
        if cat_key not in by_category:
            table.add_row(
                cat_key, "0", f"[yellow]{n_excl}[/yellow]",
                "—", "—", "—", "—", "—",
            )

    console.print(table)
    footer = (
        "[dim]ROI uses captured_yes_price at scan time on rows with EV ≥ 2%. "
        "Compare against the Stage 4 backtest number in TODO.md MODEL-9."
    )
    if excluded_by_category and not include_contaminated:
        n_excl = sum(excluded_by_category.values())
        footer += (
            f"\nExcl = rows from a superseded code state, dropped from scoring "
            f"({n_excl} total). Pass --include-contaminated to score them."
        )
    console.print(footer + "[/dim]")


# ---------------------------------------------------------------------------
# promote
# ---------------------------------------------------------------------------


# Minimum current-code (non-contaminated) resolved rows required before a
# category may be promoted to live. The MODEL-9 / WNBA gates cite n≥75 (ML) or
# ~30 for a model already backtested; we use 30 as a floor that catches the
# "3 clean rows out of 49" baseball case while staying out of the way of a
# genuinely validated category. Override with --force.
MIN_CLEAN_RESOLVED = 30


def _clean_resolved_count(category: str) -> int:
    """Count resolved shadow rows for a category that survive the contamination
    filter — i.e. were produced by the current code state."""
    from evmax.agents.cleanup.contamination import is_contaminated_row
    from evmax.agents.cleanup.db import get_connection

    where = ["p.mode = 'shadow'", "o.outcome IS NOT NULL"]
    params: list = []
    if category.endswith("_props"):
        where.append("(p.sector = ? AND p.event_id LIKE '%::prop::%')")
        params.append(category[: -len("_props")])
    else:
        where.append("p.sector = ?")
        params.append(category)
    sql = f"""
        SELECT p.sector, p.market_type, p.model_sources, p.line,
               p.logged_at, p.venue, p.league
        FROM ev_predictions p
        INNER JOIN ev_outcomes o ON p.market_id = o.market_id
        WHERE {' AND '.join(where)}
    """
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return sum(1 for r in rows if not is_contaminated_row(r))


# ---------------------------------------------------------------------------
# CLV gate — the metric that actually predicts +EV for laddered markets
# ---------------------------------------------------------------------------
# For spreads/totals (and any market where the model trails Kalshi-at-close on
# Brier by construction), Brier is the wrong promotion yardstick: the edge is
# beating the CLOSING price, not out-forecasting the outcome. We gate on
# kalshi_clv_pct = kalshi_close − kalshi_entry (the conventional sharp-bettor
# CLV; pinnacle_drift_pct is positive BY CONSTRUCTION — our own selection rule —
# and is NOT line-aligned for alt-strikes, so it is never used as a gate).
#
# A market "clears" when, on enough current-code resolved bets, the average
# Kalshi entry→close move is positive AND a clear majority moved our way.
MIN_CLV_RESOLVED = 30
CLV_MIN_MEAN_PP = 0.0       # mean kalshi CLV must be ≥ 0 (beat the close)
CLV_MIN_FRAC_POSITIVE = 0.55  # clear majority of bets gained CLV (not a coin flip)


def clv_clears(n: int, mean_clv_pp: float, frac_positive: float) -> bool:
    """Whether a CLV sample passes the promotion gate.

    Needs a big-enough current-code sample, a non-negative mean entry→close move
    (we beat the close on average) AND a clear majority of bets moving our way —
    a small positive mean carried by a few outliers (frac_positive ≈ 0.44) is
    noise, not edge, so it must NOT clear.
    """
    return (
        n >= MIN_CLV_RESOLVED
        and mean_clv_pp >= CLV_MIN_MEAN_PP
        and frac_positive >= CLV_MIN_FRAC_POSITIVE
    )


def game_key(event_id: Optional[str]) -> str:
    """The GAME an event_id belongs to: ``sector::date::matchup``.

    Spread/total/advance/prop rows append ``::spread[::line]`` etc., so a
    single NFL game's alt ladder carries dozens of distinct event_ids (one per
    Pinnacle rung). Counting distinct event_ids reported ~146 "games" for ~25
    real NFL games; a game-level count must strip the market suffix.
    """
    parts = (event_id or "").split("::")
    return "::".join(parts[:3])


def _fetch_clv_rows(
    category: str,
    market_type: Optional[str] = None,
    mode: Optional[str] = None,
    since: Optional[str] = None,
    side: Optional[str] = None,
    venue: Optional[str] = None,
    max_staleness_h: Optional[float] = None,
    sources_token: Optional[str] = None,
    league: Optional[str] = None,
    price_bucket: Optional[str] = None,
    live_eligible_only: bool = False,
    event_since: Optional[str] = None,
) -> tuple[list, int]:
    """Fetch a category's current-code resolved CLV rows.

    Shared row-fetch behind ``clv_stats`` and the ``clv-tiers`` / ``clv-prices``
    segmentations: applies the identical category / market_type / mode / since /
    side / venue / staleness / price-bucket filters and the contamination guard,
    so every CLV lens scores the same row set. Each returned row also carries
    ``event_title`` (tier grouping), the entry-price columns (price bucketing)
    and the blended / sharp probs + outcome (per-bucket calibration). See
    ``clv_stats`` for the per-parameter semantics. Returns
    ``(kept_rows, excluded_stale)``.
    """
    from evmax.agents.cleanup.contamination import is_contaminated_row
    from evmax.agents.cleanup.db import get_connection
    from evmax.agents.cleanup.price_buckets import bucket_for_row, validate_bucket

    price_bucket = validate_bucket(price_bucket)
    where = [
        "p.kalshi_clv_pct IS NOT NULL",
        "o.outcome IS NOT NULL",
        # Cancelled / manually voided rows are not bets (199 carried stored CLV
        # averaging +1.16pp vs +0.17 clean). ``stale_reverted`` voids STAY: they
        # are real scan decisions prune-stale later dropped because the edge
        # reverted — excluding them would bias CLV upward.
        "(COALESCE(p.voided, 0) = 0 OR p.void_reason = 'stale_reverted')",
        # Logged at/after tipoff (minutes_to_tipoff clamps to 0): entered at an
        # in-play price and scored against a pre-tip close that PRECEDES the
        # entry — 55 such rows averaged +5.56pp (e.g. 1c in-play Serie A buys).
        "(p.minutes_to_tipoff IS NULL OR p.minutes_to_tipoff > 0)",
    ]
    params: list = []
    if category.endswith("_props"):
        where.append("(p.sector = ? AND p.event_id LIKE '%::prop::%')")
        params.append(category[: -len("_props")])
    else:
        where.append("p.sector = ?")
        params.append(category)
    if market_type is not None:
        where.append("p.market_type = ?")
        params.append(market_type)
    if mode is not None:
        where.append("p.mode = ?")
        params.append(mode)
    if since is not None:
        where.append("p.scan_date >= ?")
        params.append(since)
    if event_since is not None:
        # Game-date window, matching the promotion board's other columns
        # (``compute_promotion_board`` windows on event_date). Rows with no
        # event_date are kept, exactly as the board keeps them.
        where.append("(p.event_date >= ? OR p.event_date IS NULL)")
        params.append(event_since)
    if side is not None:
        if side not in ("lay", "take"):
            raise ValueError(f"side must be 'lay' or 'take', got {side!r}")
        where.append("p.line < 0" if side == "lay" else "p.line > 0")
    if venue is not None:
        from evmax.categories import KNOWN_VENUES

        if venue not in KNOWN_VENUES:
            raise ValueError(f"venue must be one of {sorted(KNOWN_VENUES)}, got {venue!r}")
        where.append("p.venue = ?")
        params.append(venue)
    if max_staleness_h is not None and max_staleness_h < 0:
        raise ValueError(f"max_staleness_h must be >= 0, got {max_staleness_h!r}")
    if sources_token is not None:
        where.append("p.model_sources LIKE ?")
        params.append(f"%{sources_token}%")
    if league is not None:
        where.append("p.league = ?")
        params.append(league.lower())
    sql = f"""
        SELECT p.sector, p.market_type, p.model_sources, p.line, p.kalshi_clv_pct,
               p.event_id, p.event_title, p.venue, p.placed, p.placed_at,
               p.logged_at, p.market_id, p.league,
               p.kalshi_yes_price, p.placed_price,
               p.blended_true_prob, p.sharp_true_prob,
               o.outcome
        FROM ev_predictions p
        INNER JOIN ev_outcomes o ON p.market_id = o.market_id
        WHERE {' AND '.join(where)}
    """
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    kept = [r for r in rows if not is_contaminated_row(r)]
    if live_eligible_only:
        # Same rule the scanner applies before a row may log live (ev_gap_agent
        # sets full_blend from it; logger/coordinator demote the rest). Runs
        # before the staleness pass so dropped rows cost no archive reads.
        from evmax.agents.odds.ev_gap_agent import has_full_blend

        kept = [
            r for r in kept
            if has_full_blend(r["sector"], r["model_sources"], r["market_type"])
        ]
    if price_bucket is not None:
        # Python-side: the entry price is COALESCE(placed fill, scan ask), the
        # same anchor backfill_clv measured against (resolver.clv_entry_price).
        kept = [r for r in kept if bucket_for_row(r) == price_bucket]

    excluded_stale = 0
    if max_staleness_h is not None:
        from evmax.agents.cleanup.resolver import (
            close_lookup_ticker,
            clv_near_tip_ok,
            clv_not_before,
        )
        from evmax.archiver import DataArchiver

        archiver = DataArchiver()
        fresh = []
        for r in kept:
            # PolyUS is captured only in the last ~30 min, so its rows pass
            # through untouched. Kalshi and Novig are captured from listing on,
            # so their last snapshot can be hours before the start.
            if r["venue"] == "polymarket_us":
                fresh.append(r)
                continue
            ticker, is_no = close_lookup_ticker(r["market_id"])
            if not ticker:
                excluded_stale += 1  # no anchor => untrustworthy close, drop
                continue
            not_before = clv_not_before(r["placed"], r["placed_at"], r["logged_at"])
            # Same snapshot backfill_clv scored: same side, same near-tip rule.
            staleness = archiver.get_kalshi_close_staleness_h(
                ticker, r["event_id"], not_before=not_before,
                side="no" if is_no else "yes",
                near_tip_ok=clv_near_tip_ok(r["placed"], ticker),
            )
            if staleness is None or staleness > max_staleness_h:
                excluded_stale += 1
                continue
            fresh.append(r)
        kept = fresh

    return kept, excluded_stale


def _row_event_id(r) -> Optional[str]:
    try:
        return r["event_id"]
    except (KeyError, IndexError):
        return None


def _aggregate_clv(kept: list, excluded_stale: int = 0) -> dict:
    """Aggregate kept CLV rows into the clv_stats result dict.

    ``n`` counts ROWS; ``games`` counts distinct games (``game_key``). The
    sample-size half of the gate uses ``games``: an alt-spread ladder logs
    5–16 correlated rungs per game, so a rung count of 30 can be one NFL week
    (the 2026-09-14 "CLEARS" was 15 games). Rows without an event_id fall back
    to counting as their own game.
    """
    clvs = [r["kalshi_clv_pct"] for r in kept]
    n = len(clvs)
    if n == 0:
        return {"n": 0, "games": 0, "mean_clv_pp": 0.0, "frac_positive": 0.0,
                "clears": False, "excluded_stale": excluded_stale}
    games = len({game_key(eid) if eid else f"row{i}"
                 for i, eid in enumerate(_row_event_id(r) for r in kept)})
    mean_clv = sum(clvs) / n
    frac_pos = sum(1 for c in clvs if c > 0) / n
    return {
        "n": n,
        "games": games,
        "mean_clv_pp": round(mean_clv, 3),
        "frac_positive": round(frac_pos, 3),
        "clears": clv_clears(games, mean_clv, frac_pos),
        "excluded_stale": excluded_stale,
    }


def clv_stats(
    category: str,
    market_type: Optional[str] = None,
    mode: Optional[str] = None,
    since: Optional[str] = None,
    side: Optional[str] = None,
    venue: Optional[str] = None,
    max_staleness_h: Optional[float] = None,
    sources_token: Optional[str] = None,
    league: Optional[str] = None,
    price_bucket: Optional[str] = None,
    live_eligible_only: bool = False,
    event_since: Optional[str] = None,
) -> dict:
    """Aggregate kalshi_clv_pct for a category's current-code resolved bets.

    Returns {n, mean_clv_pp, frac_positive, clears, excluded_stale}. Filters out
    rows from a superseded code state via the same contamination rules the count
    gate uses, so we never validate retired pricing. `mode=None` scores every
    mode (use to judge a currently-LIVE market type's retention); `mode='shadow'`
    scores the shadow validation set (use before a shadow→live promote). `since`
    (YYYY-MM-DD) excludes older rows — use it to drop a stale-modelling period
    that the contamination rules don't yet flag (e.g. a pricing change with no
    SHA stamp).
    `side` splits laddered markets by the bet's direction relative to the line:
    'lay' = yes_team gives points (line < 0), 'take' = yes_team gets points
    (line > 0). Rows without a line are excluded when side is set. The 2026-07
    WNBA spread audit found the two sides behave as different products — laying
    is ~breakeven CLV while scan-time taking bets buy a NO-side run-up and
    mean-revert — so promotion must be judged per side, not pooled.
    `venue` ('kalshi' / 'polymarket_us' / 'novig') restricts to one exchange. Pooling is
    the default, but the venues sit behind separate shadow firewalls with their
    own promotion criteria — a single thin PolyUS market must not be able to
    flip the sign of a Kalshi-sized sample (2026-07-12 WNBA spread audit: pooled
    lay n=34 read −0.35pp only because one PolyUS row at −18pp dragged a n=33
    Kalshi sample of +0.18pp negative). Judge each venue's CLV on its own book.
    `max_staleness_h` excludes rows whose archived "close" snapshot sits more
    than this many hours before the T-30 target — a watch-closes capture gap,
    not a genuine flat market (2026-07-12 audit: 68% of the exact-zero WNBA
    spread CLV rows had a close snapshot 3-21h stale; those zeros drag
    frac_positive down without measuring real near-tip price action). It
    applies to Kalshi and Novig rows; PolyUS rows are left untouched. Staleness is read from
    archive.db per surviving row, so the filter is off by default (no archive
    access, unchanged behaviour); pass a threshold to activate it.
    `sources_token` keeps only rows whose model_sources contains the token —
    the separation mechanism for strategy sub-streams sharing a category, e.g.
    'anchored_entry' isolates the watch-listings anchored-entry rows from
    historical scan-time rows without --since gymnastics.
    `league` restricts a multi-league sector to one league (soccer: epl/ucl/
    mls/... — ev_predictions.league, evmax/sectors/soccer_leagues.py). The
    sector's edge is venue timing, and the tier sharp_weight / disagreement
    ramp are league policies, so CLV is judged per league before either is
    changed. Rows logged before the column existed are backfilled on open
    (Kalshi ticker prefix / PolyUS slug league token).
    `price_bucket` restricts to rows whose OUR-side entry price (placed fill,
    else scan ask — resolver.clv_entry_price) falls in one bucket of
    ``price_buckets.BUCKET_ORDER`` (0-10 / 10-20 / ... / 90+). The favorite–
    longshot lens: the EV% gate mechanically favors cheap contracts, so CLV and
    calibration are judged per price bucket before any gate change.
    `live_eligible_only` keeps only rows that could log LIVE if their lane were
    promoted: ``ev_gap_agent.has_full_blend(sector, model_sources,
    market_type)`` is True. The scanner demotes every other row to shadow
    whatever the YAML mode says (tennis partial blends, sharp-only
    soccer/ncaaf/nhl moneylines, NFL spread rungs without a ``sharp_ladder``
    price). A promotion gate scored on those rows measures a population that
    can never go live (2026-10-07: 285 of 294 resolved Kalshi NFL spread CLV
    rows were ``spread_pmf``). Off by default; the promotion board and the
    integrity gate watches opt in.
    `event_since` (YYYY-MM-DD) keeps rows whose GAME date is on/after it (rows
    with no event_date are kept). `since` filters on scan date instead. The
    promotion board passes its window here so its CLV gate covers the same
    games as its count and Brier columns.
    """
    kept, excluded_stale = _fetch_clv_rows(
        category, market_type=market_type, mode=mode, since=since,
        side=side, venue=venue, max_staleness_h=max_staleness_h,
        sources_token=sources_token, league=league, price_bucket=price_bucket,
        live_eligible_only=live_eligible_only, event_since=event_since,
    )
    return _aggregate_clv(kept, excluded_stale)


@app.command("clv")
def clv(
    category: str = typer.Argument(..., help="Category key (e.g. 'wnba')."),
    market_type: Optional[str] = typer.Option(
        None, "--market-type", "-m",
        help="Restrict to one market type (moneyline/spread/total).",
    ),
    mode: Optional[str] = typer.Option(
        None, "--mode", help="Restrict to one mode (live/shadow). Default: all."
    ),
    since: Optional[str] = typer.Option(
        None, "--since",
        help="Only score rows scanned on/after YYYY-MM-DD (drop a stale-model period).",
    ),
    side: Optional[str] = typer.Option(
        None, "--side",
        help="Restrict laddered bets by direction: 'lay' (line<0, giving points) "
             "or 'take' (line>0, getting points). Judge spread promotion per side.",
    ),
    venue: Optional[str] = typer.Option(
        None, "--venue",
        help="Restrict to one exchange: 'kalshi', 'polymarket_us' or 'novig'. The venues "
             "have separate shadow firewalls — judge each on its own book so a "
             "thin PolyUS market can't flip a Kalshi-sized sample.",
    ),
    max_staleness_h: Optional[float] = typer.Option(
        None, "--max-staleness-h",
        help="Exclude Kalshi rows whose archived 'close' snapshot is more than "
             "this many hours before the T-30 target (a watch-closes capture "
             "gap, not a flat market). 68%% of exact-zero WNBA spread CLV rows "
             "have a 3-21h stale close that drags frac_positive down.",
    ),
    sources_token: Optional[str] = typer.Option(
        None, "--sources-token",
        help="Keep only rows whose model_sources contains this token — e.g. "
             "'anchored_entry' isolates the watch-listings anchored-entry "
             "stream from historical scan-time rows.",
    ),
    league: Optional[str] = typer.Option(
        None, "--league", "-l",
        help="Restrict to one league inside a multi-league sector (soccer: "
             "epl/laliga/bundesliga/seriea/ligue1/ucl/uel/mls).",
    ),
    price_bucket: Optional[str] = typer.Option(
        None, "--price-bucket",
        help="Restrict to one entry-price bucket of OUR side (0-10, 10-20, 20-35, "
             "35-50, 50-65, 65-80, 80-90, 90+). See `clv-prices` for all at once.",
    ),
    live_eligible: bool = typer.Option(
        False, "--live-eligible",
        help="Keep only rows that could log live if the lane were promoted "
             "(has_full_blend) — the row set `shadow board` and the integrity "
             "gate watches score. E.g. NFL spread keeps only sharp_ladder rungs.",
    ),
) -> None:
    """Report Kalshi CLV (entry→close) — the +EV signal for laddered markets.

    This is the right lens for spreads/totals where the model trails Kalshi-at-
    close on Brier by construction. Positive mean CLV with a clear majority of
    bets moving our way = we are beating the close = genuine edge.
    """
    s = clv_stats(
        category, market_type=market_type, mode=mode, since=since,
        side=side, venue=venue, max_staleness_h=max_staleness_h,
        sources_token=sources_token, league=league, price_bucket=price_bucket,
        live_eligible_only=live_eligible,
    )
    label = f"{category}" + (f" / {market_type}" if market_type else "")
    label += f" [{mode}]" if mode else " [all modes]"
    label += f" since {since}" if since else ""
    label += f" side={side}" if side else ""
    label += f" venue={venue}" if venue else ""
    label += f" league={league}" if league else ""
    label += f" price={price_bucket}" if price_bucket else ""
    label += f" fresh≤{max_staleness_h:g}h" if max_staleness_h is not None else ""
    label += f" sources~{sources_token}" if sources_token else ""
    label += " live-eligible" if live_eligible else ""
    if s["n"] == 0:
        stale_note = ""
        if max_staleness_h is not None and s.get("excluded_stale"):
            stale_note = f" ({s['excluded_stale']} excluded as stale-capture)"
        console.print(
            f"[yellow]No current-code resolved CLV rows for {label}.{stale_note}[/yellow]"
        )
        return
    verdict = "[green]CLEARS[/green]" if s["clears"] else "[red]does NOT clear[/red]"
    stale_line = ""
    if max_staleness_h is not None:
        stale_line = (
            f"\n  excluded (stale close) = {s.get('excluded_stale', 0)} "
            f"(close snapshot > {max_staleness_h:g}h before T-30)"
        )
    console.print(
        f"\n[bold]CLV — {label}[/bold]  (current-code resolved, n={s['n']} rows / "
        f"{s.get('games', s['n'])} games)\n"
        f"  mean kalshi CLV = {s['mean_clv_pp']:+.2f}pp\n"
        f"  % bets with +CLV = {s['frac_positive']*100:.0f}%{stale_line}\n"
        f"  gate: games≥{MIN_CLV_RESOLVED}, mean≥{CLV_MIN_MEAN_PP:+.1f}pp, "
        f"%pos≥{CLV_MIN_FRAC_POSITIVE*100:.0f}%  →  {verdict}"
    )


@app.command("clv-tiers")
def clv_tiers(
    category: str = typer.Argument(
        "ncaaf", help="Category to segment (only 'ncaaf' is tiered)."
    ),
    market_type: Optional[str] = typer.Option(
        None, "--market-type", "-m", help="Restrict to one market type."
    ),
    mode: Optional[str] = typer.Option(
        None, "--mode", help="Restrict to one mode (live/shadow). Default: all."
    ),
    since: Optional[str] = typer.Option(
        None, "--since", help="Only score rows scanned on/after YYYY-MM-DD."
    ),
    venue: Optional[str] = typer.Option(
        None, "--venue",
        help="Restrict to one exchange: 'kalshi', 'polymarket_us' or 'novig'.",
    ),
    max_staleness_h: Optional[float] = typer.Option(
        None, "--max-staleness-h",
        help="Exclude Kalshi rows whose archived close is > this many h before T-30.",
    ),
    sources_token: Optional[str] = typer.Option(
        None, "--sources-token",
        help="Keep only rows whose model_sources contains this token.",
    ),
) -> None:
    """Segment resolved CLV by conference tier — the CFB soft-market edge test.

    Groups a category's current-code resolved CLV rows by matchup tier (G5 = both
    Group-of-Five, cross = one of each, P4 = both Power-4, FCS = a buy game or an
    unmapped team) and reports per-tier CLV against the same promotion gate that
    ``clv`` uses. The thesis is that softer, less-watched G5 games carry more
    entry->close edge than efficiently-priced marquee P4 games; this is where the
    live sample proves or kills it. Only 'ncaaf' carries a conference-tier map.
    """
    if category != "ncaaf":
        console.print(
            "[red]clv-tiers only supports 'ncaaf' — it is the only sector with a "
            "conference-tier map.[/red]"
        )
        raise typer.Exit(1)

    from evmax.sectors.ncaaf_tiers import TIER_ORDER, matchup_tier, split_event_title

    kept, excluded_stale = _fetch_clv_rows(
        category, market_type=market_type, mode=mode, since=since,
        venue=venue, max_staleness_h=max_staleness_h, sources_token=sources_token,
    )

    buckets: dict[str, list] = {tier: [] for tier in TIER_ORDER}
    for r in kept:
        a, b = split_event_title(r["event_title"])
        buckets[matchup_tier(a, b)].append(r)

    label = f"{category}" + (f" / {market_type}" if market_type else "")
    label += f" [{mode}]" if mode else " [all modes]"
    if since:
        label += f" since {since}"
    if venue:
        label += f" venue={venue}"

    total = sum(len(v) for v in buckets.values())
    if total == 0:
        note = ""
        if max_staleness_h is not None and excluded_stale:
            note = f" ({excluded_stale} excluded as stale-capture)"
        console.print(
            f"[yellow]No current-code resolved CLV rows for {label} yet.{note}[/yellow]\n"
            "Tier segmentation is wired and will populate as ncaaf games resolve "
            "with backfilled CLV (watch-closes + backfill_clv over the season)."
        )
        return

    _TIER_DESC = {
        "G5": "G5 · both Group-of-Five (softest)",
        "cross": "cross · P4 vs G5",
        "P4": "P4 · both Power-4 (hardest)",
        "FCS": "FCS · buy game / unmapped",
    }
    table = Table(title=f"NCAAF CLV by conference tier — {label}", box=box.SIMPLE)
    table.add_column("Tier", no_wrap=True)
    table.add_column("Games", justify="right")
    table.add_column("CLV rows", justify="right")
    table.add_column("mean CLV", justify="right")
    table.add_column("% +CLV", justify="right")
    table.add_column("gate", justify="center")
    for tier in TIER_ORDER:
        rows = buckets[tier]
        games = len({game_key(r["event_id"]) for r in rows})
        s = _aggregate_clv(rows)
        if s["n"] == 0:
            table.add_row(_TIER_DESC[tier], str(games), "0", "—", "—", "—")
            continue
        gate = "[green]✓[/green]" if s["clears"] else "[red]✗[/red]"
        table.add_row(
            _TIER_DESC[tier], str(games), str(s["n"]),
            f"{s['mean_clv_pp']:+.2f}pp", f"{s['frac_positive']*100:.0f}%", gate,
        )
    console.print(table)
    console.print(
        f"  gate: games≥{MIN_CLV_RESOLVED}, mean≥{CLV_MIN_MEAN_PP:+.1f}pp, "
        f"%pos≥{CLV_MIN_FRAC_POSITIVE*100:.0f}%  ·  thesis: G5 CLV > P4 CLV"
        + (f"  ·  {excluded_stale} stale-excluded" if excluded_stale else "")
    )


@app.command("clv-prices")
def clv_prices(
    category: str = typer.Argument(..., help="Category key (e.g. 'nfl', 'ncaaf')."),
    market_type: Optional[str] = typer.Option(
        None, "--market-type", "-m", help="Restrict to one market type."
    ),
    mode: Optional[str] = typer.Option(
        None, "--mode", help="Restrict to one mode (live/shadow). Default: all."
    ),
    since: Optional[str] = typer.Option(
        None, "--since", help="Only score rows scanned on/after YYYY-MM-DD."
    ),
    side: Optional[str] = typer.Option(
        None, "--side",
        help="Restrict laddered bets by direction: 'lay' (line<0) or 'take' (line>0).",
    ),
    venue: Optional[str] = typer.Option(
        None, "--venue",
        help="Restrict to one exchange: 'kalshi', 'polymarket_us' or 'novig'.",
    ),
    max_staleness_h: Optional[float] = typer.Option(
        None, "--max-staleness-h",
        help="Exclude Kalshi rows whose archived close is > this many h before T-30.",
    ),
    sources_token: Optional[str] = typer.Option(
        None, "--sources-token",
        help="Keep only rows whose model_sources contains this token.",
    ),
    league: Optional[str] = typer.Option(
        None, "--league", "-l",
        help="Restrict to one league inside a multi-league sector (soccer).",
    ),
) -> None:
    """Segment resolved CLV AND calibration by entry-price bucket — the favorite–
    longshot lens.

    Buckets a category's current-code resolved rows by the price of OUR side at
    entry (placed fill, else scan ask — the exact CLV anchor) and reports, per
    bucket, (a) calibration: realized win rate vs mean blended and sharp prob,
    with blend−realized in pp (positive = the blend over-states the bucket),
    and (b) Kalshi CLV against the same promotion gate ``clv`` uses, plus a z
    so thin buckets read as noise. The EV% gate mechanically favors cheap
    contracts (a +2pp edge is +40% EV at 5c, +2.2% at 90c) and the blend leans
    toward underdogs early-season, so judge any gate or calibration change here,
    per bucket, before making it.
    """
    from evmax.agents.cleanup.price_buckets import (
        BUCKET_DESC,
        BUCKET_ORDER,
        bucket_for_row,
        calibration_summary,
    )
    from evmax.agents.cleanup.value_audit import _clv_stats

    kept, excluded_stale = _fetch_clv_rows(
        category, market_type=market_type, mode=mode, since=since, side=side,
        venue=venue, max_staleness_h=max_staleness_h, sources_token=sources_token,
        league=league,
    )

    buckets: dict[str, list] = {b: [] for b in BUCKET_ORDER}
    for r in kept:
        buckets[bucket_for_row(r)].append(r)

    label = f"{category}" + (f" / {market_type}" if market_type else "")
    label += f" [{mode}]" if mode else " [all modes]"
    label += f" since {since}" if since else ""
    label += f" side={side}" if side else ""
    label += f" venue={venue}" if venue else ""
    label += f" league={league}" if league else ""
    label += f" fresh≤{max_staleness_h:g}h" if max_staleness_h is not None else ""
    label += f" sources~{sources_token}" if sources_token else ""

    total = sum(len(v) for v in buckets.values())
    if total == 0:
        note = ""
        if max_staleness_h is not None and excluded_stale:
            note = f" ({excluded_stale} excluded as stale-capture)"
        console.print(
            f"[yellow]No current-code resolved CLV rows for {label} yet.{note}[/yellow]\n"
            "Price-bucket segmentation is wired and will populate as games resolve "
            "with backfilled CLV (watch-closes + backfill_clv)."
        )
        return

    # Compact: 11 columns must fit an 80-col terminal without Rich ellipsizing
    # the numbers, so cells are unit-free (units live in the headers) and the
    # bucket cell is the short label (descriptions in the legend below).
    table = Table(title=f"CLV + calibration by entry price — {label}", box=box.SIMPLE)
    table.add_column("Bucket", no_wrap=True)
    table.add_column("G", justify="right")        # distinct games
    table.add_column("n", justify="right")        # CLV rows
    table.add_column("win%", justify="right")
    table.add_column("bl%", justify="right")      # mean blended prob
    table.add_column("sh%", justify="right")      # mean sharp prob
    table.add_column("Δpp", justify="right")      # blend − realized, pp
    table.add_column("CLV", justify="right")      # mean kalshi CLV, pp
    table.add_column("+%", justify="right")       # % rows with +CLV
    table.add_column("z", justify="right")
    table.add_column("gate", justify="center")
    for b in BUCKET_ORDER:
        rows = buckets[b]
        if not rows and b == "unknown":
            continue  # only show the unbucketable row when it has members
        short = b if b == "unknown" else f"{b}c"
        games = len({game_key(r["event_id"]) for r in rows})
        s = _aggregate_clv(rows)
        if s["n"] == 0:
            table.add_row(short, str(games), "0", "—", "—", "—", "—", "—", "—", "—", "—")
            continue
        cal = calibration_summary(rows)
        z = (_clv_stats(rows) or {}).get("z", 0.0)
        gate = "[green]✓[/green]" if s["clears"] else "[red]✗[/red]"
        table.add_row(
            short, str(games), str(s["n"]),
            f"{cal['win_rate']*100:.1f}" if cal["win_rate"] is not None else "—",
            f"{cal['mean_blended']*100:.1f}" if cal["mean_blended"] is not None else "—",
            f"{cal['mean_sharp']*100:.1f}" if cal["mean_sharp"] is not None else "—",
            (f"{cal['blend_minus_realized_pp']:+.1f}"
             if cal["blend_minus_realized_pp"] is not None else "—"),
            f"{s['mean_clv_pp']:+.2f}", f"{s['frac_positive']*100:.0f}",
            f"{z:+.1f}", gate,
        )
    console.print(table)
    console.print(
        f"  gate: games≥{MIN_CLV_RESOLVED}, mean≥{CLV_MIN_MEAN_PP:+.1f}pp, "
        f"%pos≥{CLV_MIN_FRAC_POSITIVE*100:.0f}%  ·  Δpp = blend − realized win%; "
        "> 0 means the blend over-states the bucket (favorite–longshot signature "
        "on cheap contracts)  ·  z = CLV mean / se"
        + (f"  ·  {excluded_stale} stale-excluded" if excluded_stale else "")
    )
    console.print(
        "  buckets: " + "; ".join(BUCKET_DESC[b] for b in BUCKET_ORDER if b != "unknown")
    )


@app.command("clv-leagues")
def clv_leagues(
    category: str = typer.Argument(
        "soccer", help="Category to segment (only 'soccer' is multi-league)."
    ),
    market_type: Optional[str] = typer.Option(
        None, "--market-type", "-m", help="Restrict to one market type."
    ),
    mode: Optional[str] = typer.Option(
        None, "--mode", help="Restrict to one mode (live/shadow). Default: all."
    ),
    since: Optional[str] = typer.Option(
        None, "--since", help="Only score rows scanned on/after YYYY-MM-DD."
    ),
    venue: Optional[str] = typer.Option(
        None, "--venue",
        help="Restrict to one exchange: 'kalshi', 'polymarket_us' or 'novig'.",
    ),
    max_staleness_h: Optional[float] = typer.Option(
        None, "--max-staleness-h",
        help="Exclude Kalshi rows whose archived close is > this many h before T-30.",
    ),
    sources_token: Optional[str] = typer.Option(
        None, "--sources-token",
        help="Keep only rows whose model_sources contains this token.",
    ),
) -> None:
    """Segment resolved CLV by league — the per-league promotion lens for soccer.

    The soccer sector prices every league through one blend but applies league
    policy (tier sharp_weight, disagreement ramp — data/soccer_league_tiers.yaml)
    per league, so the CLV those policies produce must be read per league too.
    Uses the identical row set and gate as ``clv``; rows whose id resolves to
    no league land in an 'unknown' bucket.
    """
    if category != "soccer":
        console.print(
            "[red]clv-leagues only supports 'soccer' — it is the only "
            "multi-league sector.[/red]"
        )
        raise typer.Exit(1)

    from evmax.sectors.soccer_leagues import LEAGUE_DISPLAY, SOCCER_LEAGUES

    kept, excluded_stale = _fetch_clv_rows(
        category, market_type=market_type, mode=mode, since=since,
        venue=venue, max_staleness_h=max_staleness_h, sources_token=sources_token,
    )

    order = list(SOCCER_LEAGUES) + ["unknown"]
    buckets: dict[str, list] = {lg: [] for lg in order}
    for r in kept:
        lg = (r["league"] or "unknown") if "league" in r.keys() else "unknown"
        buckets.setdefault(lg, []).append(r)

    label = f"{category}" + (f" / {market_type}" if market_type else "")
    label += f" [{mode}]" if mode else " [all modes]"
    if since:
        label += f" since {since}"
    if venue:
        label += f" venue={venue}"

    total = sum(len(v) for v in buckets.values())
    if total == 0:
        note = ""
        if max_staleness_h is not None and excluded_stale:
            note = f" ({excluded_stale} excluded as stale-capture)"
        console.print(
            f"[yellow]No current-code resolved CLV rows for {label} yet.{note}[/yellow]"
        )
        return

    table = Table(title=f"Soccer CLV by league — {label}", box=box.SIMPLE)
    table.add_column("League", no_wrap=True)
    table.add_column("Games", justify="right")
    table.add_column("CLV rows", justify="right")
    table.add_column("mean CLV", justify="right")
    table.add_column("% +CLV", justify="right")
    table.add_column("gate", justify="center")
    for lg in order:
        rows = buckets.get(lg, [])
        if not rows and lg == "unknown":
            continue
        games = len({game_key(r["event_id"]) for r in rows})
        stats = _aggregate_clv(rows)
        name = LEAGUE_DISPLAY.get(lg, lg)
        if stats["n"] == 0:
            table.add_row(name, str(games), "0", "—", "—", "—")
            continue
        gate = "[green]✓[/green]" if stats["clears"] else "[red]✗[/red]"
        table.add_row(
            name, str(games), str(stats["n"]),
            f"{stats['mean_clv_pp']:+.2f}pp", f"{stats['frac_positive']*100:.0f}%", gate,
        )
    console.print(table)
    console.print(
        f"  gate: games≥{MIN_CLV_RESOLVED}, mean≥{CLV_MIN_MEAN_PP:+.1f}pp, "
        f"%pos≥{CLV_MIN_FRAC_POSITIVE*100:.0f}%  ·  tier policy: data/soccer_league_tiers.yaml"
        + (f"  ·  {excluded_stale} stale-excluded" if excluded_stale else "")
    )


@app.command("promote-league")
def promote_league(
    league: str = typer.Argument(..., help="Soccer league key (e.g. 'ligamx')."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
    force: bool = typer.Option(
        False, "--force",
        help="Promote even if the league's CLV gate does not clear.",
    ),
    max_staleness_h: Optional[float] = typer.Option(
        3.0, "--max-staleness-h",
        help="Stale-close filter for the CLV gate (hours before T-30). 0 disables.",
    ),
) -> None:
    """Lift a league off the soccer `shadow_leagues` list (league-level shadow → live).

    The league-level analogue of `promote`: a league wired into the live
    soccer sector starts on data/soccer_league_tiers.yaml `shadow_leagues`
    and only its OWN resolved CLV bucket (`clv-leagues`) can lift it — the
    same gate `clv` applies (n>=MIN_CLV_RESOLVED, mean>=0, %pos floor).
    """
    from evmax.sectors import soccer_tiers
    from evmax.sectors.soccer_leagues import LEAGUE_DISPLAY, SOCCER_LEAGUES

    lg = league.lower()
    if lg not in SOCCER_LEAGUES:
        console.print(f"[red]Unknown soccer league {league!r}. Known: {', '.join(SOCCER_LEAGUES)}[/red]")
        raise typer.Exit(1)
    if soccer_tiers.league_is_live(lg):
        console.print(f"[yellow]{LEAGUE_DISPLAY.get(lg, lg)} is not on the shadow list — nothing to do.[/yellow]")
        return

    stats = clv_stats(
        "soccer", league=lg, max_staleness_h=max_staleness_h if max_staleness_h else None,
    )
    console.print(
        f"  CLV gate for {LEAGUE_DISPLAY.get(lg, lg)}: n={stats['n']} rows / "
        f"{stats.get('games', stats['n'])} games "
        f"mean={stats['mean_clv_pp']:+.2f}pp %pos={stats['frac_positive']*100:.0f}% "
        + ("[green]clears[/green]" if stats["clears"] else "[red]does NOT clear[/red]")
    )
    if not stats["clears"] and not force:
        console.print("[red]Refusing to promote — pass --force to override.[/red]")
        raise typer.Exit(1)
    if not yes and not typer.confirm(f"Lift {lg} off shadow_leagues (live bankroll on its plays)?"):
        raise typer.Exit(0)

    path = soccer_tiers._CONFIG_PATH
    text = path.read_text()
    new_text, removed = soccer_tiers.remove_shadow_league(text, lg)
    if not removed:
        console.print(f"[red]Could not find `- {lg}` under shadow_leagues in {path}.[/red]")
        raise typer.Exit(1)
    path.write_text(new_text)
    soccer_tiers.reset_cache()
    console.print(f"[green]{LEAGUE_DISPLAY.get(lg, lg)} promoted: removed from shadow_leagues in {path.name}.[/green]")


@app.command("board")
def board(
    days: int = typer.Option(30, "--days", "-d", help="Trailing window on game date."),
    sector: Optional[str] = typer.Option(
        None, "--sector", "-s", help="Restrict to one sector."
    ),
    staleness_h: float = typer.Option(
        3.0, "--staleness-h",
        help="CLV stale-close filter (hours before T-30). 0 disables.",
    ),
    league: Optional[str] = typer.Option(
        None, "--league", "-l",
        help="Restrict to one league inside a multi-league sector (soccer: "
             "epl/laliga/bundesliga/seriea/ligue1/ucl/uel/mls).",
    ),
    price_bucket: Optional[str] = typer.Option(
        None, "--price-bucket",
        help="Restrict every column to rows in one OUR-side entry-price bucket "
             "(0-10 … 90+). Favorite–longshot lens; see `clv-prices`.",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit the board rows as raw JSON (for agents/scripts)."
    ),
) -> None:
    """Promotion scoreboard — per (sector, market type, venue) health.

    One row per group: sample counts, Brier blend-vs-sharp, CLV gate status,
    and blend divergence (mean |blended − sharp| pp) — the sharp-passthrough
    detector. This is the 'which sectors can I rely on' view; also served at
    GET /api/promotion-board on the dashboard.
    """
    from evmax.agents.cleanup.promotion_board import BLOCKER_WINDOW_DAYS, compute_promotion_board

    rows = compute_promotion_board(
        days=days,
        staleness_h=staleness_h if staleness_h > 0 else None,
        sector=sector,
        league=league,
        price_bucket=price_bucket,
    )
    if as_json:
        import json as _json
        import math as _math

        def _finite(v):
            # Strict JSON for agents/jq: NaN / ±inf become null.
            if isinstance(v, float) and not _math.isfinite(v):
                return None
            if isinstance(v, dict):
                return {k: _finite(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [_finite(x) for x in v]
            return v

        console.print_json(_json.dumps(_finite(rows), default=str, allow_nan=False))
        return
    if not rows:
        console.print("[yellow]No prediction rows in the window.[/yellow]")
        return

    table = Table(
        title=f"Promotion board — last {days} days (game date)",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=False,
    )
    _MKT_ABBR = {"moneyline": "ML", "spread": "spr", "total": "tot", "advance": "adv"}
    _VEN_ABBR = {"kalshi": "kal", "polymarket_us": "pmus", "novig": "nov"}

    table.add_column("Sector", width=9)
    table.add_column("Mkt", width=4)
    table.add_column("Ven", width=4)
    table.add_column("Mode", width=6)
    table.add_column("n c/r/l", justify="right", width=14)
    table.add_column("ΔBr/1k", justify="right", width=6)
    table.add_column("CLV mean/%pos(games)", justify="right", width=16)
    table.add_column("Div", justify="right", width=5)
    table.add_column("Gate", width=4)
    table.add_column("Verdict", min_width=15, no_wrap=False)

    for r in rows:
        clv = r["clv"]
        clv_str = (
            f"{clv['mean_clv_pp']:+.2f}/{clv['frac_positive']*100:.0f}%({clv.get('games', clv['n'])}g)"
            if clv["n"] else "—"
        )
        delta = r["brier_delta_per_1000"]
        delta_str = f"{delta:+.1f}" if delta is not None else "—"
        div = r["blend_divergence_pp"]
        if div is None:
            div_str = "—"
        elif r["sharp_passthrough"]:
            div_str = f"[dim]{div:.2f}[/dim]"
        else:
            div_str = f"[green]{div:.2f}[/green]"
        gates = r["gates"]
        gate_str = "".join(
            "[green]✓[/green]" if gates[k]["ok"] else "[red]✗[/red]"
            for k in ("clean_n", "clv_n", "clv_mean", "clv_frac_pos")
        )
        verdict = r["verdict"]
        style = {
            "SHARP-PASSTHROUGH": "red",
            "LIVE-DEGRADING": "red",
            "FAILING-CLV": "yellow",
            "PROMOTE-READY": "green",
            "LIVE-HEALTHY": "green",
        }.get(verdict, "dim")
        verdict_cell = f"[{style}]{verdict}[/{style}]"
        if r.get("n_not_live_eligible"):
            verdict_cell += (
                f"\n[dim]{r['n_not_live_eligible']} clean row(s) not live-eligible[/dim]"
            )
        if r["top_blockers"]:
            verdict_cell += f"\n[dim]{' '.join(r['top_blockers'])}[/dim]"

        table.add_row(
            r["sector"],
            _MKT_ABBR.get(r["market_type"], r["market_type"][:4]),
            _VEN_ABBR.get(r["venue"], r["venue"][:4]),
            (r["mode"] or "?")[:6],
            f"{r['n_clean_resolved']}/{r['n_resolved']}/{r['n_logged']}",
            delta_str,
            clv_str,
            div_str,
            gate_str,
            verdict_cell,
        )

    console.print(table)
    console.print(
        "[dim]Div pp = mean |blended − sharp|; moneyline groups under "
        f"{0.5:.1f}pp are sharp-passthrough (no independent model signal). "
        "Gates: clean-n≥30 · CLV n≥30 · mean≥0 · %pos≥55, scored on "
        "live-eligible rows only (has_full_blend: rows the scanner would still "
        "demote to shadow after a promotion are not counted). Model blockers "
        "(missing/gated) count rows logged in the last "
        f"{BLOCKER_WINDOW_DAYS} days only.[/dim]"
    )
    ready = [r for r in rows if r.get("promote_hint")]
    if ready:
        console.print("\n[bold green]PROMOTE-READY actions:[/bold green]")
        for r in ready:
            console.print(
                f"  {r['sector']} {r['market_type']} [{r['venue']}]: {r['promote_hint']}",
                markup=False,
            )


def _refuse_unreadable_gate(
    gate: str, category: str, err: Exception, force: bool
) -> None:
    """Stop a promotion whose gate could not be evaluated, unless --force.

    A database error is not "no data": treating it as such would skip the gate
    and flip the category to live unchecked.
    """
    color = "yellow" if force else "red"
    console.print(
        f"[{color}]Could not evaluate the {gate} gate for {category}:[/{color}] "
        f"{escape(f'{type(err).__name__}: {err}')}"
    )
    if not force:
        console.print("[dim]Not promoted. Override with --force if intentional.[/dim]")
        raise typer.Exit(1)
    console.print(f"[yellow]--force set — skipping the {gate} gate.[/yellow]")


@app.command("promote")
def promote(
    category: str = typer.Argument(..., help="Category key to promote (e.g. 'nfl_props')."),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the confirmation prompt."
    ),
    force: bool = typer.Option(
        False, "--force",
        help="Promote even if the clean (current-code) resolved sample is below "
        f"the {MIN_CLEAN_RESOLVED}-row floor.",
    ),
) -> None:
    """Flip a category from `shadow` to `live` in data/categories.yaml.

    Uses targeted text replacement to preserve comments and formatting.
    Validates current mode is 'shadow' before flipping — errors out if
    the category is already live or if mode detection fails.

    Refuses to promote when fewer than MIN_CLEAN_RESOLVED resolved rows
    survive the contamination filter (so a sample dominated by superseded
    code — e.g. baseball's 3-clean-of-49 — can't trigger a live flip).
    Override with --force.

    After this command runs:
      - `evmax categories show <category>` reports mode=live
      - Next scan will log the category with mode='live' and apply
        full Kelly sizing against the bankroll
    """
    if not _CATEGORIES_YAML.exists():
        console.print(f"[red]Not found:[/red] {_CATEGORIES_YAML}")
        raise typer.Exit(1)

    text = _CATEGORIES_YAML.read_text()
    new_text, old_mode = _flip_mode_in_yaml(text, category, new_mode="live")
    if old_mode is None:
        console.print(
            f"[red]Could not find a `mode:` line for category {category!r} "
            f"in {_CATEGORIES_YAML}.[/red]"
        )
        raise typer.Exit(1)

    if old_mode == "live":
        console.print(
            f"[yellow]{category} is already in `live` mode. No change.[/yellow]"
        )
        raise typer.Exit(0)

    if old_mode != "shadow":
        console.print(
            f"[red]{category} is currently in `{old_mode}` mode, not `shadow`. "
            f"Refusing to auto-promote — edit data/categories.yaml manually "
            f"if this is intentional.[/red]"
        )
        raise typer.Exit(1)

    # Contamination gate: only promote on a sample that reflects current code.
    try:
        clean_n = _clean_resolved_count(category)
    except Exception as e:  # noqa: BLE001 — an unreadable gate is a failed gate
        _refuse_unreadable_gate("clean-sample", category, e, force)
        clean_n = None
    if clean_n is not None and clean_n < MIN_CLEAN_RESOLVED:
        msg = (
            f"[red]Only {clean_n} current-code resolved row(s) for "
            f"{category} (need ≥ {MIN_CLEAN_RESOLVED}).[/red] "
            f"The rest are from a superseded code state — promoting now would "
            f"validate old code. Accumulate clean shadow data first "
            f"(see `evmax cleanup shadow metrics --category {category}`)."
        )
        if not force:
            console.print(msg)
            console.print("[dim]Override with --force if this is intentional.[/dim]")
            raise typer.Exit(1)
        console.print(msg.replace("[red]", "[yellow]").replace("[/red]", "[/yellow]"))
        console.print("[yellow]--force set — promoting anyway.[/yellow]")

    # CLV gate: for the metric that actually predicts +EV. We only enforce it
    # when CLV has been backfilled for enough shadow rows (n≥MIN_CLV_RESOLVED);
    # categories without CLV data yet (e.g. props pre-resolution) fall through
    # to the count gate alone, unchanged.
    try:
        cstats = clv_stats(category, mode="shadow")
    except Exception as e:  # noqa: BLE001 — an unreadable gate is a failed gate
        _refuse_unreadable_gate("CLV", category, e, force)
        cstats = {"n": 0, "clears": False}
    if cstats["n"] >= MIN_CLV_RESOLVED and not cstats["clears"]:
        cmsg = (
            f"[red]CLV does not clear for {category}:[/red] "
            f"mean={cstats['mean_clv_pp']:+.2f}pp, "
            f"%pos={cstats['frac_positive']*100:.0f}% on n={cstats['n']} rows / "
            f"{cstats.get('games', cstats['n'])} games "
            f"(need games≥{MIN_CLV_RESOLVED}, mean≥{CLV_MIN_MEAN_PP:+.1f}pp & "
            f"%pos≥{CLV_MIN_FRAC_POSITIVE*100:.0f}%). "
            f"Beating the close — not Brier — is the +EV signal; this sample isn't."
        )
        if not force:
            console.print(cmsg)
            console.print(
                f"[dim]Inspect with `evmax cleanup shadow clv {category}`. "
                f"Override with --force if intentional.[/dim]"
            )
            raise typer.Exit(1)
        console.print(cmsg.replace("[red]", "[yellow]").replace("[/red]", "[/yellow]"))
        console.print("[yellow]--force set — promoting despite weak CLV.[/yellow]")

    if not yes:
        console.print(
            f"\nAbout to flip [bold]{category}[/bold] from "
            f"[yellow]shadow[/yellow] → [green]live[/green] in "
            f"{_CATEGORIES_YAML}."
        )
        confirmed = typer.confirm("Proceed?", default=False)
        if not confirmed:
            console.print("Aborted.")
            raise typer.Exit(0)

    _CATEGORIES_YAML.write_text(new_text)

    # Verify by re-validating the registry
    from evmax.categories import reload_registry, validate_registry

    try:
        reload_registry()
        validate_registry()
    except Exception as e:
        console.print(f"[red]❌ Post-promote validation failed:[/red] {e}")
        console.print(
            f"[red]The YAML was updated but is now invalid. "
            f"Please inspect {_CATEGORIES_YAML} and restore manually.[/red]"
        )
        raise typer.Exit(1)

    console.print(
        f"[green]✓ {category} promoted to live.[/green] "
        f"Next scan will log rows with mode='live' and size Kelly against "
        f"bankroll."
    )


def _flip_mode_in_yaml(
    text: str, category: str, new_mode: str
) -> tuple[str, Optional[str]]:
    """Find the `mode:` line under `category:` and replace it with
    `mode: new_mode`. Returns (updated_text, old_mode or None).

    Uses line-based scanning rather than a full YAML parse so comments
    and formatting survive. Expects the shipped YAML format:
      category_key:
        display_name: "..."
        mode: live
        ...
    """
    lines = text.splitlines(keepends=True)
    category_header = f"{category}:"
    in_block = False
    old_mode: Optional[str] = None
    for i, line in enumerate(lines):
        stripped = line.rstrip("\n").rstrip("\r")
        # Category header starts at column 0, no leading whitespace
        if not in_block:
            if stripped == category_header or stripped.startswith(category_header + " "):
                in_block = True
            continue
        # Still in block if indented (at least one space) or blank
        if stripped == "" or line.startswith(" ") or line.startswith("\t"):
            if line.lstrip().startswith("mode:"):
                # Extract existing value
                after = line.split("mode:", 1)[1].strip()
                # Strip trailing comments
                if "#" in after:
                    after = after.split("#", 1)[0].strip()
                old_mode = after.strip()
                # Preserve leading whitespace and trailing newline
                leading = line[: len(line) - len(line.lstrip())]
                trailing = "\n" if line.endswith("\n") else ""
                lines[i] = f"{leading}mode: {new_mode}{trailing}"
                return "".join(lines), old_mode
            continue
        # Dedented back to column 0 — left the category block without
        # finding a mode line
        break
    return text, None
