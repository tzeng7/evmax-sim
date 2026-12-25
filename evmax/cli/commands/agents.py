"""CLI commands for the agent pipeline and model management.

Commands:
  evmax agents scan  — run the agent coordinator for a single cycle and print gaps
  evmax agents seed  — seed Elo / Poisson / Form models from a JSON file
  evmax agents ratings — display current Elo ratings for a sector
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich import box

from evmax.ev.calculator import tiered_min_ev
from evmax.ev.odds_format import cents as _cents
from evmax.formatting import format_outcome_label
from evmax.models.market import is_prop_event, venue_label

# The live re-pricing engine now lives in a testable module shared with
# `evmax cleanup prune-stale`. Re-exported here so existing callers/tests that
# import these names from `evmax.cli.commands.agents` keep working unchanged.
from evmax.agents.cleanup.reprice import (  # noqa: E402,F401
    fetch_polymarket_live_asks,
    polymarket_live_ask,
    reblend_with_fresh_sharp,
    recompute_at_price,
    reprice_rows,
)

app = typer.Typer(no_args_is_help=True)
console = Console()


def _display_label(yes_team: str, market_type: str, line) -> str:
    """Outcome label for a game-market row — delegates to the canonical formatter."""
    return format_outcome_label(yes_team=yes_team, market_type=market_type, line=line)


def select_display_gaps(gaps: list, *, top: int, max_props: int) -> list:
    """Pick which qualifying gaps the scan table prints, preserving the invariant
    that every displayed row that was ALSO persisted as a live bet is visible.

    Game-market gaps are the rows the scanner writes to ``ev_predictions`` as
    ``mode='live'`` (props route to ``prop_observations`` instead). The
    dashboard's Open Positions panel reads those live rows directly, so a game
    play that is logged but hidden behind ``--top`` shows up as a position that
    "never appeared in the scan" — the bug this function guards against.

    Rules:
      - Every game-market gap is shown (``--top`` never truncates them).
      - ``--top`` caps only how many PROP rows fill the space left after the
        game plays; ``--max_props`` still bounds props independently.

    ``gaps`` is assumed already filtered (min_prob / tiered-EV / date / full
    blend) and sorted by EV descending. Order is preserved.
    """
    prop_gaps = [g for g in gaps if g.market_type == "player_prop"]
    game_gaps = [g for g in gaps if g.market_type != "player_prop"]
    prop_room = max(0, top - len(game_gaps))
    return game_gaps + prop_gaps[: min(max_props, prop_room)]


async def _scan_loop(
    coordinator,
    sector_list: list[str],
    min_ev: float,
    min_prob: float,
    top: int,
    bankroll: float,
    kelly: float,
    date_filter,
    sharp_weight: float,
) -> None:
    """Run agent scan continuously with adaptive intervals.

    NOTE: this monitoring loop does NOT persist rows to predictions.db and does
    NOT print the play table — it only reports cycle cadence. The one-shot scan
    path (no --loop) is the only one that logs gaps / scan stats. Use the
    scheduled one-shot scans (ev-scan-*) for the shadow/CLV clock; --loop is a
    live-watch aid only.
    """
    console.print(
        "[yellow]⚠ --loop is a monitoring view only: it does NOT persist rows "
        "or print the play table. Use a one-shot scan for logged plays.[/yellow]"
    )
    cycle = 0
    while True:
        cycle += 1
        console.print(f"\n[dim]--- Cycle #{cycle} ---[/dim]")
        try:
            result = await coordinator.run_cycle()
        except KeyboardInterrupt:
            console.print("\n[yellow]Stopped.[/yellow]")
            return
        except Exception as e:
            console.print(f"[red]Cycle error: {e}[/red]")
            await asyncio.sleep(60)
            continue

        # Compute adaptive interval from EV gaps' event dates
        interval = coordinator.next_scan_interval_seconds(result)

        if interval <= 90:
            interval_label = "[bold red]90s (LIVE)[/bold red]"
        elif interval <= 180:
            interval_label = f"[yellow]{interval}s (<1h to kickoff)[/yellow]"
        elif interval <= 600:
            interval_label = f"[cyan]{interval}s (1–4h to kickoff)[/cyan]"
        else:
            interval_label = f"[dim]{interval}s (>4h / no games)[/dim]"

        console.print(f"[dim]Next scan in[/dim] {interval_label}[dim]. Ctrl+C to stop.[/dim]")
        try:
            await asyncio.sleep(interval)
        except asyncio.CancelledError:
            console.print("\n[yellow]Stopped.[/yellow]")
            return


@app.command("scan")
def scan(
    sectors: Optional[str] = typer.Option(
        None,
        "--sectors",
        "-s",
        help="Comma-separated sector list, e.g. 'nba,soccer'. "
             "Default: every sector in data/categories.yaml that is "
             "currently in season (out-of-season sectors are dropped so "
             "we don't burn API calls on dead leagues). Passing this flag "
             "explicitly bypasses the seasonality gate.",
    ),
    no_models: bool = typer.Option(False, "--no-models", help="Skip model agents (sharp probs only)."),
    no_injuries: bool = typer.Option(False, "--no-injuries", help="Skip injury report agent."),
    sharp_weight: float = typer.Option(0.85, "--sharp-weight", help="Weight for Pinnacle in ensemble blend."),
    bankroll: float = typer.Option(250.0, "--bankroll", "-b", help="Current bankroll in USD."),
    bankroll_venue: Optional[str] = typer.Option(
        None, "--bankroll-venue",
        help="Size against live venue balance(s) instead of --bankroll: "
             "kalshi | polymarket_us | both. 'both' sums the venues' total "
             "wealth and scopes plays to them; a single venue scopes to it. "
             "Each selected venue's stakes are capped at its deployable cash. "
             "Falls back to --bankroll if a balance call fails.",
    ),
    kelly: float = typer.Option(0.5, "--kelly", "-k", help="Kelly fraction (0.5=half, 0.25=quarter)."),
    min_ev: float = typer.Option(0.02, "--min-ev", help="Base minimum EV threshold (scaled up automatically for low-prob bets)."),
    min_prob: float = typer.Option(0.15, "--min-prob", help="Minimum true probability floor. Bets below this are excluded regardless of EV."),
    top: int = typer.Option(25, "--top", "-n", help="Max plays to show."),
    max_props: int = typer.Option(10, "--max-props", help="Max player prop plays to show (prevents prop spam)."),
    date_filter: Optional[str] = typer.Option(
        None, "--date", "-d",
        help="Only show games on this date (YYYY-MM-DD). Shortcut for --date-from X --date-to X.",
    ),
    date_from: Optional[str] = typer.Option(
        None, "--date-from",
        help="Start of date range (YYYY-MM-DD). Defaults to today.",
    ),
    date_to: Optional[str] = typer.Option(
        None, "--date-to",
        help="End of date range (YYYY-MM-DD). Defaults to date-from if omitted.",
    ),
    loop: bool = typer.Option(
        False, "--loop",
        help="Run continuously with smart adaptive scan intervals based on game times.",
    ),
    live_override: Optional[str] = typer.Option(
        None, "--live",
        help="Comma-separated category keys to force into LIVE mode for this run "
             "(e.g. 'nfl_props'). Overrides data/categories.yaml.",
    ),
    shadow_override: Optional[str] = typer.Option(
        None, "--shadow",
        help="Comma-separated category keys to force into SHADOW mode for this run. "
             "Logged with mode='shadow', does NOT touch bankroll.",
    ),
    disabled_override: Optional[str] = typer.Option(
        None, "--disabled",
        help="Comma-separated category keys to force into DISABLED mode for this run. "
             "Scanner skips persistence entirely for these categories.",
    ),
) -> None:
    """Run the full agent pipeline for one cycle and display +EV plays."""
    from evmax.agents.coordinator import AgentCoordinator
    from evmax.settings import get_settings as _get_settings
    from evmax.sectors.registry import ALL_SECTORS
    from evmax.categories import get_category as _get_category

    # Whether the user passed --sectors explicitly. Explicit selection
    # bypasses the seasonality gate so you can test/debug a dormant
    # league without removing its season_window.
    sectors_explicit = sectors is not None

    if sectors_explicit:
        sector_list = [s.strip().lower() for s in sectors.split(",") if s.strip()]
    else:
        # Default: every registered sector in SECTOR_SERIES_MAP. The
        # coordinator will drop out-of-season ones via season_window.
        sector_list = list(ALL_SECTORS)

    # Validate sector names upfront
    invalid = [s for s in sector_list if s not in ALL_SECTORS]
    if invalid:
        console.print(f"[red]Unknown sector(s):[/red] {', '.join(invalid)}")
        console.print(f"[dim]Valid sectors: {', '.join(ALL_SECTORS)}[/dim]")
        raise typer.Exit(1)

    # Print which sectors are being dropped on the default-all path so the
    # user can see why NFL/NCAAB went missing in May. Explicit selection
    # bypasses the gate entirely.
    skipped_off_season: list[str] = []
    if not sectors_explicit:
        kept: list[str] = []
        for s in sector_list:
            try:
                spec = _get_category(s)
            except KeyError:
                kept.append(s)
                continue
            if spec.is_in_season():
                kept.append(s)
            else:
                skipped_off_season.append(s)
        sector_list = kept
        if skipped_off_season:
            console.print(
                f"[dim]Skipping out-of-season sectors: "
                f"{', '.join(skipped_off_season)} "
                f"(pass --sectors {','.join(skipped_off_season)} to force).[/dim]"
            )

    # ARCH-11 category-mode overrides. Compose a single runtime-override
    # dict and install it before any scan output or logging happens so
    # every downstream call to evmax.modes.get_mode sees the right mode.
    mode_overrides: dict[str, str] = {}
    for raw, target_mode in (
        (live_override, "live"),
        (shadow_override, "shadow"),
        (disabled_override, "disabled"),
    ):
        if not raw:
            continue
        for key in (k.strip() for k in raw.split(",") if k.strip()):
            if key in mode_overrides:
                console.print(
                    f"[red]Category {key!r} appears in more than one of "
                    f"--live / --shadow / --disabled.[/red]"
                )
                raise typer.Exit(1)
            mode_overrides[key] = target_mode
    if mode_overrides:
        from evmax.modes import set_runtime_overrides
        set_runtime_overrides(mode_overrides)
        override_summary = ", ".join(
            f"{k}={v}" for k, v in sorted(mode_overrides.items())
        )
        console.print(
            f"[yellow]Mode overrides for this run:[/yellow] {override_summary}"
        )

    # Default path only: do not fetch sectors whose effective mode is disabled
    # (persistence is already dropped for them, so the fetch was pure cost).
    # Runs AFTER the overrides above so `--shadow worldcup` still scans it.
    if not sectors_explicit:
        from evmax.modes import split_disabled_sectors
        sector_list, _skipped_disabled = split_disabled_sectors(sector_list)
        if _skipped_disabled:
            console.print(
                f"[dim]Skipping disabled sectors: {', '.join(_skipped_disabled)} "
                f"(pass --sectors {','.join(_skipped_disabled)} or "
                f"--shadow to force).[/dim]"
            )

    # Warn on missing API keys before spinning up the pipeline
    _missing_keys = _get_settings().warn_missing_keys()
    for _key_warn in _missing_keys:
        console.print(f"[yellow]⚠ Missing:[/yellow] {_key_warn}")

    # Read persisted sharp_weight from model_config.json (overrides CLI default 0.85)
    from evmax.agents.cleanup.metrics import load_config as _load_cfg
    _cfg = _load_cfg()
    if _cfg.get("sharp_weight") and sharp_weight == 0.85:
        sharp_weight = _cfg["sharp_weight"]

    # Venue selection: --bankroll-venue kalshi|polymarket_us|both sizes against
    # the selected venues' LIVE total wealth, scopes live plays to them, and
    # caps each venue's stakes at its deployable cash. Fail-soft to --bankroll.
    _selected_venues: Optional[list[str]] = None
    _cash_by_venue: dict[str, float] = {}
    if bankroll_venue:
        from evmax.clients.balances import resolve_bankroll_plan as _resolve_plan
        _plan = asyncio.run(_resolve_plan(bankroll, bankroll_venue))
        bankroll = _plan.bankroll
        _selected_venues = _plan.selected_venues
        _cash_by_venue = _plan.cash_by_venue
        if _plan.source.startswith("live:"):
            console.print(
                f"[green]Bankroll ${bankroll:,.2f}[/green] "
                f"[dim](live {bankroll_venue} balance)[/dim]"
            )
        else:
            console.print(
                f"[yellow]⚠ {bankroll_venue} balance unavailable — sizing against "
                f"--bankroll ${bankroll:,.2f} instead.[/yellow]"
            )

    coordinator = AgentCoordinator(
        sectors=sector_list,
        enable_models=not no_models,
        sharp_weight=sharp_weight,
        enable_injuries=not no_injuries,
        bankroll=bankroll,
        kelly_fraction=kelly,
        respect_season_window=not sectors_explicit,
        selected_venues=_selected_venues,
    )

    console.print(f"\n[bold cyan]evmax agent scan[/bold cyan] — sectors: {', '.join(sector_list)}\n")

    if loop:
        asyncio.run(_scan_loop(coordinator, sector_list, min_ev, min_prob, top, bankroll, kelly, date_filter, sharp_weight))
        return


    result = asyncio.run(coordinator.run_cycle())

    # Per-sector fetch/match ledger (scan_sector_stats) — feeds the integrity
    # check's match-rate tripwire. Best-effort; never blocks the scan.
    try:
        from evmax.agents.cleanup.logger import log_scan_stats as _log_scan_stats
        _log_scan_stats(result.sector_stats, source="cli")
    except Exception:  # noqa: BLE001
        pass

    # Run maintenance checks after logging
    try:
        from evmax.agents.cleanup.maintenance import run_maintenance, MaintenanceReport
        maint = run_maintenance()
        console.print(f"[dim]  {maint.summary()}[/dim]")
        if maint.errors:
            for issue in maint.errors:
                console.print(f"[red]  [MAINT ERROR][/red] [{issue.check}] {issue.event_id}: {issue.detail}")
                if issue.fix:
                    console.print(f"[dim]               → {issue.fix}[/dim]")
        if maint.warnings:
            for issue in maint.warnings:
                console.print(f"[yellow]  [MAINT WARN][/yellow]  [{issue.check}] {issue.event_id}: {issue.detail}")
                if issue.fix:
                    console.print(f"[dim]               → {issue.fix}[/dim]")
    except Exception as _maint_err:
        console.print(f"[dim yellow]  Warning: maintenance check failed: {_maint_err}[/dim yellow]")

    try:
        from evmax.agents.cleanup.resolver import backfill_clv
        # Recent rows only: `cleanup resolve` (twice daily) runs the full-history
        # pass that late archive backfills depend on.
        clv_result = backfill_clv(since=date.today() - timedelta(days=14))
        if clv_result["updated"]:
            avg = clv_result.get("avg_kalshi_clv", 0.0)
            color = "green" if avg > 0 else "red"
            console.print(
                f"[dim]  CLV backfilled: {clv_result['updated']} bet(s)  "
                f"avg [{color}]{avg:+.1f}pp[/{color}][/dim]"
            )
    except Exception as _clv_err:
        console.print(f"[dim yellow]  Warning: CLV backfill failed: {_clv_err}[/dim yellow]")

    # Parse date range: --date is shortcut for --date-from X --date-to X
    def _parse_date(s: str, label: str) -> date:
        try:
            return datetime.strptime(s, "%Y-%m-%d").date()
        except ValueError:
            console.print(f"[red]Invalid {label} format:[/red] {s!r} — use YYYY-MM-DD")
            raise typer.Exit(1)

    if date_filter:
        range_start = range_end = _parse_date(date_filter, "--date")
    elif date_from or date_to:
        range_start = _parse_date(date_from, "--date-from") if date_from else date.today()
        range_end = _parse_date(date_to, "--date-to") if date_to else range_start
    else:
        # Default: today through the latest date with gaps (show all upcoming)
        range_start = date.today()
        if result.ev_gaps:
            future_dates = sorted({
                (g.event_date.date() if hasattr(g.event_date, "date") else g.event_date)
                for g in result.ev_gaps
                if g.event_date is not None
                and (g.event_date.date() if hasattr(g.event_date, "date") else g.event_date) >= range_start
            })
            range_end = future_dates[-1] if future_dates else range_start
        else:
            range_end = range_start

    if range_start > range_end:
        console.print(f"[red]--date-from ({range_start}) is after --date-to ({range_end})[/red]")
        raise typer.Exit(1)

    def _matches_date(g) -> bool:
        if g.event_date is None:
            return True  # no date info — include by default
        ed = g.event_date.date() if hasattr(g.event_date, "date") else g.event_date
        # Weekly sectors (NFL/NCAAF) declare scan_horizon_days so a daily-slate
        # scan (--date TODAY) still persists a slate that is days out — without
        # it every NFL gap is dropped mid-week (games are Thu/Sun/Mon). Daily
        # sectors have no horizon and keep the exact [range_start, range_end].
        from evmax.categories import persist_window as _persist_window
        g_start, g_end = _persist_window(g.sector, range_start, range_end)
        return g_start <= ed <= g_end

    def _tiered_min_ev(true_prob: float) -> float:
        return tiered_min_ev(true_prob, min_ev=min_ev, min_prob=min_prob)

    # All gaps that pass display filters (no top-N cap yet) — these are what get logged.
    # Logging uses the same date + min_prob + tiered EV as the display so that
    # verify only shows bets the user actually saw (or would have seen) in the scan.
    # A gap qualifies if it clears the tiered floor at the TAKER price (a
    # crossable live play) OR only at the MAKER price (a fill-contingent
    # limit-order play, surfaced tagged MAKER and logged as shadow). Without
    # the maker clause, maker-only gaps are dropped before display and never
    # seen — the exact plays the fee gate hides.
    qualifying_gaps = [
        g for g in result.top_gaps
        if g.blended_true_prob >= min_prob
        and (
            g.ev_pct >= _tiered_min_ev(g.blended_true_prob)
            or (
                getattr(g, "maker_ev_pct", None) is not None
                and g.maker_ev_pct >= _tiered_min_ev(g.blended_true_prob)
            )
        )
        and _matches_date(g)
    ]

    # Exclude events that have already been placed via pick
    try:
        from evmax.agents.cleanup.db import get_connection as _get_conn
        _pconn = _get_conn()
        _placed_rows = _pconn.execute(
            "SELECT DISTINCT event_title FROM ev_predictions "
            "WHERE placed = 1 AND event_date BETWEEN ? AND ? AND mode = 'live'",
            (str(range_start), str(range_end)),
        ).fetchall()
        _pconn.close()
        _placed_events = {r["event_title"] for r in _placed_rows if r["event_title"]}
        if _placed_events:
            qualifying_gaps = [g for g in qualifying_gaps if g.event_title not in _placed_events]
    except Exception:
        pass  # DB unavailable — show all

    # Log every qualifying game-market gap — full- AND partial-blend — to
    # ev_predictions; log_gaps demotes partial-blend gaps (full_blend=False,
    # e.g. tennis sans the full model blend) to mode='shadow' with zero stake.
    # The play table below shows only full-blend gaps (g.full_blend is the same
    # field CycleResult.plays() gates on), so blocked $0.00-stake rows stay off
    # the table entirely.
    loggable_gaps = [g for g in qualifying_gaps if not is_prop_event(g.event_id)]
    qualifying_gaps = [g for g in qualifying_gaps if g.full_blend]
    if loggable_gaps:
        try:
            from evmax.agents.cleanup.logger import log_gaps as _log_gaps
            n_logged = _log_gaps(loggable_gaps, sharp_weight_used=sharp_weight, bankroll_used=bankroll)
            if n_logged:
                console.print(f"[dim]  Logged {n_logged} new prediction(s) to predictions.db[/dim]")
        except Exception as _log_err:
            console.print(f"[bold red]  ERROR: Failed to log predictions to DB: {_log_err}[/bold red]")
            console.print(f"[red]  Plays above were NOT saved — resolve will not find them.[/red]")

    # Log ALL prop lines to prop_observations for calibration data.
    # With _evaluate_prop disabled, no prop EVGaps exist — use raw SharpOdds pairs.
    if result.prop_sharp_pairs:
        try:
            from evmax.agents.cleanup.logger import log_prop_from_sharp as _log_props
            from evmax.portfolios import ANCHOR_MODEL_VERSION
            # Every prop_sharp carries a probability priced from a Pinnacle
            # anchor through prop_pricing. The tag names the pricing version
            # (v2 since 2026-10-09: NFL receiving/rushing yards on the
            # fixed-scale Gamma — see evmax/portfolios.py) so validation can
            # partition rows by the pricing that produced them.
            n_props = _log_props(result.prop_sharp_pairs, model_version=ANCHOR_MODEL_VERSION)
            if n_props:
                console.print(f"[dim]  Logged {n_props} prop line(s) to prop_observations[/dim]")
        except Exception as _log_err:
            console.print(f"[bold red]  ERROR: Failed to log prop lines to DB: {escape(str(_log_err))}[/bold red]")

    # GAP 3: collapse the SAME bet quoted on both venues to one best-execution
    # row (the alternative venue annotated on the Outcome cell) so the scan
    # table can't invite an accidental double. Display-layer only — both venue
    # rows were already persisted via loggable_gaps above.
    from evmax.ev.best_execution import apply_venue_cash_cap, collapse_best_execution
    qualifying_gaps = collapse_best_execution(qualifying_gaps)
    # GAP 2: scale each venue's summed stakes to fit its deployable cash. Runs
    # on the collapsed set (one venue per bet). No-op unless a venue was
    # selected (cash unknown under a manual bankroll).
    if _cash_by_venue:
        qualifying_gaps = apply_venue_cash_cap(qualifying_gaps, bankroll, _cash_by_venue)

    # Enforce per-type cap: at most max_props prop plays, rest are game markets.
    # `--top` must NEVER hide a live game play (it would then appear only in the
    # dashboard's Open Positions, never in the scan table). See select_display_gaps.
    gaps = select_display_gaps(qualifying_gaps, top=top, max_props=max_props)

    # Print injury summary — only for teams involved in the displayed plays
    if result.injury_reports and gaps:
        # Build set of team name fragments from event titles + yes_team
        teams_in_plays: set[str] = set()
        for g in gaps:
            teams_in_plays.add(g.yes_team.lower().strip())
            # event_title format: "Team A vs Team B"
            for part in g.event_title.lower().replace(" vs ", " ").split():
                if len(part) > 3:
                    teams_in_plays.add(part)

        inj_lines = []
        for sector, team_reports in result.injury_reports.items():
            sig = [
                r for r in team_reports.values()
                if r.has_significant_injuries
                and any(t in r.team or r.team in t for t in teams_in_plays)
            ]
            if sig:
                inj_lines.append(f"[bold]{sector.upper()}[/bold]: " + ", ".join(
                    f"{r.team} ({len(r.players)} out/dtd, adj={r.probability_adjustment:+.1%})"
                    for r in sig
                ))
        if inj_lines:
            console.print("\n[bold yellow]Injury Impact:[/bold yellow]")
            for line in inj_lines:
                console.print(f"  {line}")

    if not gaps:
        console.print(f"\n[yellow]No +EV plays found at EV >= {min_ev*100:.0f}% threshold.[/yellow]")
        console.print(f"Scanned {result.markets_fetched} markets, matched {result.markets_matched}.")
        if result.errors:
            console.print(f"[red]Errors:[/red] {', '.join(result.errors)}")
        return

    table = Table(
        title=(
            f"+EV Plays — {len(gaps)} found | {range_start}" + (f" to {range_end}" if range_end != range_start else "") + f" | Bankroll ${bankroll:.0f} | {kelly:.0%} Kelly"
            f" | min prob {min_prob:.0%} | base EV {min_ev:.0%} (tiered)"
        ),
        box=box.ROUNDED,
        show_lines=True,
        expand=False,
    )
    table.add_column("#", style="dim", width=2)
    table.add_column("Sec", style="dim", width=5)
    table.add_column("Ven", style="dim", width=6)
    table.add_column("Event", style="dim", no_wrap=False, max_width=26)
    table.add_column("Outcome", style="bold white", no_wrap=False, max_width=20)
    table.add_column("Ask", justify="right", width=6)
    table.add_column("Fair", justify="right", width=6)
    table.add_column("Edge", justify="right", width=5)
    table.add_column("EV%", justify="right", style="green bold", width=6)
    table.add_column("MkEV%", justify="right", width=6)
    table.add_column("Lim¢", justify="right", width=5)
    table.add_column("Bid¢", justify="right", width=5)
    table.add_column("K%", justify="right", width=6)
    table.add_column("Stake", justify="right", style="cyan bold", width=7)
    table.add_column("N", justify="right", width=3)
    table.add_column("Bk", justify="right", width=2)
    table.add_column("Stm", justify="center", width=5)
    table.add_column("Vol", justify="right", width=8)
    table.add_column("Cf", justify="center", width=4)

    def _gap_logs_shadow(gap) -> bool:
        """True if this gap will be persisted as mode='shadow' (so its stake is
        not real bankroll). Mirrors log_gaps: category-shadow (nfl_props,
        ncaaf), a shadow_market_type (nfl spread/total), and maker-only rows all
        log as shadow. Venue/league shadows have kelly zeroed upstream and are
        caught by the shadow_kelly_fraction check at the call site."""
        if getattr(gap, "maker_only", False):
            return True
        try:
            from evmax.modes import get_mode as _get_mode
            from evmax.agents.cleanup.logger import _gap_category_key as _cat_key
            return _get_mode(_cat_key(gap), gap.market_type) != "live"
        except Exception:  # noqa: BLE001 — display must never crash the scan
            return False

    total_stake = 0.0
    for i, gap in enumerate(gaps, 1):
        # A gap a shadow gate zeroed upstream (venue firewall, league shadow)
        # keeps its pre-zero Kelly in shadow_kelly_fraction.
        logs_shadow = _gap_logs_shadow(gap) or (
            gap.kelly_fraction <= 0 and (getattr(gap, "shadow_kelly_fraction", None) or 0) > 0
        )
        # A shadow row shows its WOULD-BE stake (dimmed) but stakes no
        # bankroll, so "Total at risk" counts live plays only.
        from evmax.agents.odds.ev_gap_agent import display_kelly_fraction
        if getattr(gap, "maker_only", False):
            # Maker-only: the suggested resting-order stake (as the dashboard seeds it).
            stake = round(result.bankroll * min(gap.maker_bid_kelly_fraction or 0.0, 0.05), 2)
        else:
            stake = round(result.bankroll * display_kelly_fraction(gap), 2)
        if not logs_shadow:
            total_stake += stake
        is_prop = gap.market_type == "player_prop"
        # Flag suspiciously high EV on props (likely small sample / model artifact)
        min_vol = getattr(gap, "prop_minutes_volatile", False)
        ev_suspicious = is_prop and (gap.ev_pct > 0.30 or min_vol)
        ev_color = (
            "bold red" if ev_suspicious
            else "bold green" if gap.ev_pct >= 0.10
            else "green" if gap.ev_pct >= 0.05
            else "yellow"
        )
        ask_odds = _cents(gap.kalshi_yes_price)
        fair_odds = _cents(gap.blended_true_prob)
        # Edge in cents: how much cheaper the ask is vs fair value
        # e.g. ask=42¢, fair=48¢ → edge=6¢ — you can pay up to 48¢ and still be +EV
        edge_cents = round((gap.blended_true_prob - gap.kalshi_yes_price) * 100)
        edge_color = "green" if edge_cents >= 3 else "yellow"
        odds_ok = gap.blended_true_prob >= gap.kalshi_yes_price * 1.02
        odds_color = "green" if odds_ok else "red"
        ev_str = f"[{ev_color}]{gap.ev_pct*100:+.1f}%{'?' if ev_suspicious else ''}[/{ev_color}]"
        # Maker-fee EV column. Highlighted when this row is maker-only (clears
        # the floor only as a resting limit order, not crossable at the ask) —
        # those rows also carry a MAKER tag on the Outcome and log as shadow.
        maker_ev = getattr(gap, "maker_ev_pct", None)
        maker_only = getattr(gap, "maker_only", False)
        if maker_ev is None:
            mkev_str = "[dim]—[/dim]"
        else:
            mk_color = "bold magenta" if maker_only else "dim"
            mkev_str = f"[{mk_color}]{maker_ev*100:+.1f}%[/{mk_color}]"
        outcome_cell = gap.display_label[:22]
        if maker_only:
            outcome_cell = f"{outcome_cell} [bold magenta]MAKER[/bold magenta]"
        elif logs_shadow:
            outcome_cell = f"{outcome_cell} [dim yellow]SHADOW[/dim yellow]"
        # GAP 3: same bet also live on the other venue — annotate the cheaper
        # alternative so the collapsed single row still line-shops.
        alt_venue = getattr(gap, "alt_venue", None)
        if alt_venue:
            alt_price = getattr(gap, "alt_venue_price", None)
            price_txt = f" {_cents(alt_price)}" if alt_price is not None else ""
            outcome_cell = f"{outcome_cell} [dim]·also {venue_label(alt_venue)}{price_txt}[/dim]"
        # Limit ¢: rest a maker buy at or below this to stay >= the EV floor.
        maker_limit = getattr(gap, "maker_limit_price", None)
        lim_str = f"[magenta]{_cents(maker_limit)}[/magenta]" if maker_limit is not None else "[dim]—[/dim]"
        # Bid¢: the actionable price to REST a maker buy at (improves the best
        # bid by a tick without crossing) — distinct from Lim¢ (the ceiling).
        maker_bid = getattr(gap, "maker_bid_price", None)
        bid_str = f"[bold magenta]{_cents(maker_bid)}[/bold magenta]" if maker_bid is not None else "[dim]—[/dim]"
        l15_str = str(gap.prop_l15_games) if is_prop and gap.prop_l15_games else "[dim]—[/dim]"
        if min_vol and is_prop:
            l15_str = f"[bold yellow]{l15_str}![/bold yellow]"
        bks = getattr(gap, "book_count", 1)
        bks_str = f"[green]{bks}[/green]" if bks > 1 else f"[dim]{bks}[/dim]"
        # Line velocity / steam flag
        vel_flag = getattr(gap, "velocity_flag", None)
        if vel_flag == "STEAM":
            steam_str = "[bold red]⚡STEAM[/bold red]"
        elif vel_flag == "STALE":
            steam_str = "[dim]STALE[/dim]"
        else:
            steam_str = "[dim]—[/dim]"
        table.add_row(
            str(i),
            gap.sector.upper(),
            venue_label(getattr(gap, "venue", None)),
            gap.event_title[:28],
            outcome_cell,
            f"[{odds_color}]{ask_odds}[/{odds_color}]",
            f"[bold]{fair_odds}[/bold]",
            f"[{edge_color}]{edge_cents:+d}¢[/{edge_color}]",
            ev_str,
            mkev_str,
            lim_str,
            bid_str,
            f"{gap.kelly_fraction*100:.2f}%",
            (f"[dim]${stake:.2f}[/dim]" if logs_shadow else f"${stake:.2f}"),
            l15_str,
            bks_str,
            steam_str,
            f"${gap.volume_usd:,.0f}",
            gap.stars_display,
        )

    console.print(f"\n[bold cyan]evmax agent scan — {', '.join(sector_list).upper()}[/bold cyan]\n")
    console.print(table)
    guard_note = (
        f"  [yellow]⚠ {result.exposure_guard_dropped} play(s) dropped/capped by exposure guard "
        f"(>8% per game)[/yellow]" if result.exposure_guard_dropped else ""
    )
    console.print(
        f"\n  [bold]Total at risk:[/bold] ${total_stake:.2f} / ${bankroll:.0f} "
        f"({total_stake/bankroll*100:.1f}%)  |  "
        f"Matched {result.markets_matched}/{result.markets_fetched} markets"
        + (f"\n{guard_note}" if guard_note else "") + "\n"
    )

    if result.errors:
        console.print(f"[red]Errors:[/red] {', '.join(result.errors)}")


@app.command("verify")
def verify(
    date_filter: Optional[str] = typer.Option(
        None, "--date", "-d",
        help="Check bets logged on this date (YYYY-MM-DD). Defaults to today.",
    ),
    min_ev: float = typer.Option(0.02, "--min-ev", help="Base EV threshold for 'still live' check."),
    min_prob: float = typer.Option(0.15, "--min-prob", help="Minimum true probability floor."),
    bankroll: Optional[float] = typer.Option(None, "--bankroll", "-b", help="Bankroll for stake re-calc (default: value used at scan time)."),
    kelly: float = typer.Option(0.5, "--kelly", "-k", help="Kelly fraction."),
) -> None:
    """Re-fetch live Kalshi ask prices and check which +EV bets are still actionable."""
    from evmax.agents.cleanup.db import get_connection
    from evmax.clients.kalshi import KalshiClient
    from evmax.ev.calculator import calculate_ev, effective_price
    from evmax.ev.sizing import SizingConfig, size_position
    from evmax.settings import get_settings

    if date_filter:
        try:
            target_date = datetime.strptime(date_filter, "%Y-%m-%d").date()
        except ValueError:
            console.print(f"[red]Invalid date format:[/red] {date_filter!r} — use YYYY-MM-DD")
            raise typer.Exit(1)
    else:
        target_date = date.today()

    conn = get_connection()
    rows = conn.execute(
        """
        SELECT p.id, p.market_id, p.event_title, p.yes_team, p.sector,
               p.market_type, p.kalshi_yes_price, p.sharp_true_prob,
               p.blended_true_prob, p.ev_pct, p.kelly_fraction,
               p.volume_usd, p.model_sources, p.line, p.venue, p.bankroll_used
        FROM ev_predictions p
        INNER JOIN (
            SELECT market_id, MAX(scan_date) AS latest_scan
            FROM ev_predictions WHERE voided = 0 AND mode = 'live' GROUP BY market_id
        ) latest ON p.market_id = latest.market_id AND p.scan_date = latest.latest_scan
        LEFT JOIN ev_outcomes o ON p.market_id = o.market_id
        WHERE (p.event_date = ? OR (p.event_date IS NULL AND p.scan_date = ?))
          AND p.voided = 0
          AND p.mode = 'live'
          AND (o.outcome IS NULL OR o.id IS NULL)
        ORDER BY p.ev_pct DESC
        """,
        (str(target_date), str(target_date)),
    ).fetchall()
    conn.close()

    if not rows:
        console.print(f"[yellow]No open (unresolved, non-voided) predictions for games on {target_date}.[/yellow]")
        return

    # Resolve bankroll: CLI override > stored scan value > fallback 250
    stored_bankroll = next((dict(r)["bankroll_used"] for r in rows if dict(r).get("bankroll_used")), None)
    effective_bankroll = bankroll if bankroll is not None else (stored_bankroll or 250.0)

    console.print(f"\n[bold cyan]evmax verify[/bold cyan] — re-checking {len(rows)} bets for games on {target_date} ...\n")

    def _tiered_min_ev(true_prob: float) -> float:
        return tiered_min_ev(true_prob, min_ev=min_ev, min_prob=min_prob)

    # Fetch all live ask prices via WebSocket (one connection for all tickers)
    # with automatic REST fallback for any ticker missed by WS.
    async def _fetch_asks(tickers: list[str]) -> dict[str, Optional[float]]:
        async with KalshiClient() as client:
            return await client.get_market_asks_batch(tickers)

    # NO-side spread bets are stored with `:no` suffix on market_id. Strip
    # the suffix when fetching live Kalshi orderbook (Kalshi doesn't know
    # about it), and remember which rows are NO so we can convert the
    # returned YES ask to a NO ask below.
    raw_market_ids = [dict(r)["market_id"] for r in rows]
    # Kalshi rows refresh over the Kalshi WebSocket; Polymarket US rows refresh
    # over the PolyUS gateway (both venues re-priced at live asks below).
    fetch_tickers = list({
        dict(r)["market_id"].removesuffix(":no")
        for r in rows
        if (dict(r).get("venue") or "kalshi") == "kalshi"
    })
    live_yes_asks = asyncio.run(_fetch_asks(fetch_tickers))

    def _live_ask_for(market_id: str) -> Optional[float]:
        """Return the live ask for the side this row represents (YES or NO).

        For NO rows we lack the live YES bid, so we approximate the NO ask
        as 1 - live_yes_ask. This understates the true NO ask by the
        bid-ask spread, slightly inflating live NO EV — flag in display.
        """
        if market_id.endswith(":no"):
            yes_ask = live_yes_asks.get(market_id.removesuffix(":no"))
            if yes_ask is None:
                return None
            return max(0.0, min(1.0, 1.0 - yes_ask))
        return live_yes_asks.get(market_id)

    live_prices = {mid: _live_ask_for(mid) for mid in raw_market_ids}

    # Overlay live Polymarket US asks (venue-native refresh; PolyUS quotes both
    # sides, so NO rows get an exact ask, not the 1-yes approximation above).
    poly_rows = [dict(r) for r in rows if (dict(r).get("venue")) == "polymarket_us"]
    if poly_rows:
        try:
            live_prices.update(asyncio.run(fetch_polymarket_live_asks(poly_rows)))
        except Exception as poly_err:  # noqa: BLE001 — fall back to scan prices
            console.print(f"[yellow]Polymarket US live fetch failed ({poly_err}); using scan prices for PolyUS rows.[/yellow]\n")

    bankroll = effective_bankroll
    table = Table(
        title=f"Live Price Check — {target_date} | Bankroll ${bankroll:.0f} | {kelly:.0%} Kelly",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Sector", style="dim", width=6)
    table.add_column("Event", style="dim", min_width=20)
    table.add_column("Outcome", style="bold white", min_width=18)
    table.add_column("Scan Ask", justify="right", width=9)
    table.add_column("Live Ask", justify="right", width=9)
    table.add_column("Δ Price", justify="right", width=8)
    table.add_column("True P", justify="right", width=7)
    table.add_column("Scan EV%", justify="right", width=9)
    table.add_column("Live EV%", justify="right", style="bold", width=9)
    table.add_column("Stake $", justify="right", style="cyan", width=8)
    table.add_column("Status", justify="center", width=10)

    still_live = 0
    total_stake = 0.0

    for i, row in enumerate(rows, 1):
        r = dict(row)
        market_id = r["market_id"]
        blended_prob = r["blended_true_prob"]
        scan_ask = r["kalshi_yes_price"]
        live_ask = live_prices.get(market_id)

        if live_ask is None:
            # Settled or fetch error
            table.add_row(
                str(i), r["sector"].upper(),
                (r["event_title"] or "")[:22],
                _display_label(r["yes_team"], r["market_type"], r["line"])[:20],
                f"{scan_ask:.3f}", "—", "—",
                f"{blended_prob:.3f}",
                f"{r['ev_pct']*100:+.1f}%", "—",
                "—", "[dim]settled/err[/dim]",
            )
            continue

        # 99¢ asks = empty orderbook (no real liquidity), skip entirely
        if live_ask >= 0.99:
            table.add_row(
                str(i), r["sector"].upper(),
                (r["event_title"] or "")[:22],
                _display_label(r["yes_team"], r["market_type"], r["line"])[:20],
                f"{scan_ask:.3f}", f"{live_ask:.3f}", "—",
                f"{blended_prob:.3f}",
                "—", "—",
                "—", "[dim]no book[/dim]",
            )
            continue

        # Gate/size at the live ask net of the venue's trading fee (same rule
        # as the scanner — see evmax.ev.calculator.effective_price).
        settings = get_settings()
        fee_venue = (r.get("venue") or "kalshi") if settings.fees_in_pricing else None
        eff_live = effective_price(live_ask, fee_venue)
        live_ev, _ = calculate_ev(eff_live, blended_prob)
        threshold = _tiered_min_ev(blended_prob)
        is_live = live_ev >= threshold and blended_prob >= min_prob

        # Kelly stake at live price
        if is_live:
            payout = 1.0 / eff_live
            k = size_position(
                true_prob=blended_prob,
                payout_decimal=payout,
                edge_pct=live_ev,
                sector=r["sector"],
                price=live_ask,
                spread_pct=0.0,
                base_fraction=kelly,
                max_kelly=settings.max_kelly_fraction,
                config=SizingConfig.from_settings(settings),
            )
            stake = bankroll * k.kelly_fraction
            total_stake += stake
            stake_str = f"${stake:.2f}"
            still_live += 1
        else:
            stake_str = "—"

        price_delta = live_ask - scan_ask
        delta_color = "red" if price_delta > 0.01 else "green" if price_delta < -0.01 else "dim"
        ev_color = "bold green" if is_live and live_ev >= 0.10 else "green" if is_live else "red"
        status = "[green]LIVE[/green]" if is_live else "[red]STALE[/red]"

        table.add_row(
            str(i), r["sector"].upper(),
            (r["event_title"] or "")[:22],
            _display_label(r["yes_team"], r["market_type"], r["line"])[:20],
            f"{scan_ask:.3f}",
            f"[{delta_color}]{live_ask:.3f}[/{delta_color}]",
            f"[{delta_color}]{price_delta:+.3f}[/{delta_color}]",
            f"{blended_prob:.3f}",
            f"{r['ev_pct']*100:+.1f}%",
            f"[{ev_color}]{live_ev*100:+.1f}%[/{ev_color}]",
            stake_str,
            status,
        )

    console.print(table)
    console.print(
        f"\n  [bold]{still_live}[/bold] of {len(rows)} bets still +EV at live prices  |  "
        f"Total stake if all placed: [cyan]${total_stake:.2f}[/cyan]\n"
    )


@app.command("pick")
def pick(
    date_filter: Optional[str] = typer.Option(
        None, "--date", "-d",
        help="Check bets logged on this date (YYYY-MM-DD). Defaults to today.",
    ),
    sectors: Optional[str] = typer.Option(None, "--sectors", "-s", help="Filter by sectors (comma-separated, e.g. 'nba,tennis'). Default: all."),
    min_ev: float = typer.Option(0.02, "--min-ev", help="Base EV threshold for 'still live' check."),
    min_prob: float = typer.Option(0.15, "--min-prob", help="Minimum true probability floor."),
    bankroll: Optional[float] = typer.Option(None, "--bankroll", "-b", help="Bankroll for stake calculation (default: value used at scan time)."),
    bankroll_venue: Optional[str] = typer.Option(
        None, "--bankroll-venue",
        help="Size against live venue balance(s): kalshi | polymarket_us | both. "
             "Caps each venue's stakes at its deployable cash. Falls back to "
             "--bankroll / the scan-time bankroll if a balance call fails.",
    ),
    kelly: float = typer.Option(0.5, "--kelly", "-k", help="Kelly fraction."),
    show_stale: bool = typer.Option(False, "--show-stale", help="Also show bets whose edge has evaporated."),
    live: bool = typer.Option(
        True, "--live/--no-live",
        help="Re-fetch live Kalshi asks and gate/size at the CURRENT price "
             "(default). This is what stops you placing stale scan-time edges "
             "that have already reverted. --no-live uses scan prices (offline).",
    ),
) -> None:
    """Interactively select which +EV bets you're placing. Records placed bets in the database."""
    from evmax.agents.cleanup.db import get_connection
    from evmax.settings import get_settings
    import questionary
    from datetime import datetime as _dt

    if date_filter:
        try:
            target_date = datetime.strptime(date_filter, "%Y-%m-%d").date()
        except ValueError:
            console.print(f"[red]Invalid date format:[/red] {date_filter!r} — use YYYY-MM-DD")
            raise typer.Exit(1)
    else:
        target_date = date.today()

    # Parse sector filter
    sector_filter = None
    if sectors:
        sector_filter = [s.strip().lower() for s in sectors.split(",") if s.strip()]

    conn = get_connection()
    query = """
        SELECT p.id, p.market_id, p.event_id, p.event_title, p.yes_team, p.sector,
               p.market_type, p.kalshi_yes_price, p.sharp_true_prob,
               p.blended_true_prob, p.ev_pct, p.kelly_fraction,
               p.volume_usd, p.model_sources, p.line, p.venue,
               p.placed, p.placed_price, p.placed_stake, p.bankroll_used,
               p.sharp_weight_used
        FROM ev_predictions p
        INNER JOIN (
            SELECT market_id, MAX(scan_date) AS latest_scan
            FROM ev_predictions WHERE voided = 0 AND mode = 'live' GROUP BY market_id
        ) latest ON p.market_id = latest.market_id AND p.scan_date = latest.latest_scan
        LEFT JOIN ev_outcomes o ON p.market_id = o.market_id
        WHERE (p.event_date = ? OR (p.event_date IS NULL AND p.scan_date = ?))
          AND p.voided = 0
          AND p.mode = 'live'
          AND (o.outcome IS NULL OR o.id IS NULL)
        ORDER BY p.ev_pct DESC
    """
    params: list = [str(target_date), str(target_date)]
    all_rows = conn.execute(query, params).fetchall()
    conn.close()

    # Build set of events that have ANY placed bet — exclude all rows for those events
    placed_events: set[str] = set()
    for r in all_rows:
        d = dict(r)
        if d["placed"]:
            # Key by event: sector + event_title (covers different market_ids for same game)
            placed_events.add(f"{d['sector']}::{d['event_title']}")

    rows = [r for r in all_rows if f"{dict(r)['sector']}::{dict(r)['event_title']}" not in placed_events and not dict(r)["placed"]]

    # Deduplicate by event+outcome (same game can have multiple market_ids across scans)
    seen_keys: set[str] = set()
    deduped_rows = []
    for r in rows:
        d = dict(r)
        dedup_key = f"{d['sector']}::{d['event_title']}::{d['yes_team']}::{d['market_type']}::{d.get('line')}"
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            deduped_rows.append(r)
    rows = deduped_rows

    # Apply sector filter
    if sector_filter:
        rows = [r for r in rows if dict(r)["sector"] in sector_filter]

    if not rows:
        console.print(f"[yellow]No open predictions for games on {target_date}.[/yellow]")
        console.print(f"[dim]Tip: scan_date is when the scan ran; --date filters by game date.[/dim]")
        return

    # Resolve bankroll: CLI override > stored scan value > fallback 250
    stored_bankroll = next((dict(r)["bankroll_used"] for r in rows if dict(r).get("bankroll_used")), None)
    bankroll = bankroll if bankroll is not None else (stored_bankroll or 250.0)

    # Venue selection (mirrors scan): --bankroll-venue sizes against live venue
    # balance(s) and caps each selected venue's stakes at its deployable cash.
    # Applied inside reprice_rows so placement respects fundability, not just
    # the scan-time display. No-op (cash unknown) when the flag is absent.
    _cash_by_venue: dict[str, float] = {}
    if bankroll_venue:
        from evmax.clients.balances import resolve_bankroll_plan as _resolve_plan
        _plan = asyncio.run(_resolve_plan(bankroll, bankroll_venue))
        bankroll = _plan.bankroll
        _cash_by_venue = _plan.cash_by_venue
        if _plan.source.startswith("live:"):
            console.print(
                f"[green]Bankroll ${bankroll:,.2f}[/green] "
                f"[dim](live {bankroll_venue} balance)[/dim]"
            )
        else:
            console.print(
                f"[yellow]⚠ {bankroll_venue} balance unavailable — sizing against "
                f"${bankroll:,.2f} instead.[/yellow]"
            )

    console.print(f"\n[bold cyan]evmax pick[/bold cyan] — {len(rows)} bets from scan\n")

    settings = get_settings()

    # Re-price every candidate against the CURRENT market — refresh the venue
    # ask AND re-blend the fair off a freshly re-fetched Pinnacle line, then
    # re-gate/re-size at that price. This is the entry-timing fix: the fattest
    # scan-time edges are the most likely to have reverted by the time you
    # place, so a bet only counts as live if its edge survives to the live
    # price. Extracted into reprice_rows so `cleanup prune-stale` gates stale
    # candidates against the identical rule.
    bets = asyncio.run(reprice_rows(
        [dict(r) for r in rows],
        live=live,
        kelly=kelly,
        bankroll=bankroll,
        min_ev=min_ev,
        min_prob=min_prob,
        fees_in_pricing=settings.fees_in_pricing,
        max_kelly=settings.max_kelly_fraction,
        on_warning=console.print,
        cash_by_venue=_cash_by_venue,
    ))
    # A Kalshi-fetch failure inside reprice_rows collapses the run to scan mode;
    # mirror that into `live` so the title/status branches below reflect what was
    # actually priced.
    if bets:
        live = bets[0]["live_effective"]

    # Show a summary table first
    table = Table(
        title=f"Pick — {target_date} | Bankroll ${bankroll:.0f} | {kelly:.0%} Kelly | {'live asks' if live else 'scan prices (--no-live)'}",
        box=box.ROUNDED,
        show_lines=False,
    )
    table.add_column("#", style="dim", width=3)
    table.add_column("Sector", style="dim", width=6)
    table.add_column("Event", style="dim", min_width=20)
    table.add_column("Outcome", style="bold white", min_width=16)
    table.add_column("Scan", justify="right", width=6)
    table.add_column("Live", justify="right", width=6)
    table.add_column("Δ", justify="right", width=6)
    table.add_column("Fair", justify="right", width=6)
    table.add_column("EV%", justify="right", width=8)
    table.add_column("Stake $", justify="right", style="cyan", width=8)
    table.add_column("Status", justify="center", width=10)

    displayable = [b for b in bets if b["is_live"] or show_stale]

    for i, b in enumerate(displayable, 1):
        ev_color = "bold green" if b["live_ev"] >= 0.10 else "green" if b["is_live"] else "red dim"
        scan_str = _cents(b["scan_ask"]) if b["scan_ask"] else "—"
        live_str = _cents(b["live_ask"]) if b["live_ask"] else "—"
        # Price drift since scan, in cents. A rising YES ask = edge eroding.
        if b["scan_ask"] and b["live_ask"]:
            drift = (b["live_ask"] - b["scan_ask"]) * 100
            drift_color = "red" if drift > 0.5 else "green" if drift < -0.5 else "dim"
            drift_str = f"[{drift_color}]{drift:+.0f}\u00a2[/{drift_color}]"
        else:
            drift_str = "—"
        fair_str = _cents(b["blended_true_prob"]) + ("*" if b.get("pin_is_live") else "")
        if b["is_live"]:
            status = "[green]LIVE[/green]"
        elif live and not b["price_is_live"]:
            status = "[dim]settled/err[/dim]"
        else:
            status = "[red]STALE[/red]"
        table.add_row(
            str(i),
            b["sector"].upper(),
            (b["event_title"] or "")[:22],
            _display_label(b["yes_team"], b["market_type"], b["line"])[:18],
            scan_str,
            live_str,
            drift_str,
            fair_str,
            f"[{ev_color}]{b['live_ev']*100:+.1f}%[/{ev_color}]",
            f"${b['stake']:.2f}",
            status,
        )

    console.print(table)
    if any(b.get("pin_is_live") for b in displayable):
        console.print("[dim]* Fair re-derived from a freshly re-fetched Pinnacle line (moneyline only).[/dim]")

    live_bets = [b for b in displayable if b["is_live"]]
    if not live_bets:
        console.print("\n[yellow]No live bets to select.[/yellow]\n")
        return

    # Build questionary choices — only show live, unplaced bets
    choices = []
    for b in live_bets:
        label = _display_label(b["yes_team"], b["market_type"], b["line"])
        event = (b["event_title"] or b["yes_team"] or "?")[:30]
        ask_odds = _cents(b["live_ask"]) if b["live_ask"] else "?"
        fair_odds = _cents(b["blended_true_prob"])
        choices.append(questionary.Choice(
            title=f"{b['sector'].upper():6s} | {event:30s} | {label:18s} | Ask {ask_odds:>6s}  Fair {fair_odds:>6s}  EV={b['live_ev']*100:+.1f}%  ${b['stake']:.2f}",
            value=b,
            checked=True,  # default: all live bets selected
        ))

    console.print()
    selected = questionary.checkbox(
        "Select the bets you're placing (space to toggle, enter to confirm):",
        choices=choices,
        style=questionary.Style([
            ("checkbox-selected", "fg:cyan bold"),
            ("selected", "fg:cyan"),
            ("pointer", "fg:cyan bold"),
        ]),
    ).ask()

    if selected is None or len(selected) == 0:
        console.print("\n[dim]No bets selected. Nothing recorded.[/dim]\n")
        return

    # Ask for actual fill price and stake per bet
    console.print("\n[bold]For each bet, enter your fill price (¢) and stake. Press Enter to use defaults.[/bold]\n")
    filled_bets = []
    for b in selected:
        label = _display_label(b["yes_team"], b["market_type"], b["line"])
        event = (b["event_title"] or "?")[:35]
        default_odds = _cents(b["live_ask"]) if b["live_ask"] else "N/A"
        default_stake = b["stake"]

        fill_input = questionary.text(
            f"  {event} | {label}\n    Price ¢ [default {default_odds}]:",
            default="",
        ).ask()
        if fill_input is None:
            console.print("\n[dim]Cancelled. Nothing recorded.[/dim]\n")
            return

        stake_input = questionary.text(
            f"    Stake [default ${default_stake:.2f}]:",
            default="",
        ).ask()
        if stake_input is None:
            console.print("\n[dim]Cancelled. Nothing recorded.[/dim]\n")
            return

        # Parse fill price in cents (Kalshi's native unit). Accept "12", "12.7",
        # or "12.7¢" — strip the symbol and clamp to the open (0, 100) range.
        fill_input = fill_input.strip().replace("¢", "").replace("c", "")
        if fill_input:
            try:
                cents_val = float(fill_input)
                if not (0 < cents_val < 100):
                    raise ValueError(f"{cents_val}¢ out of range")
                fill_prob = cents_val / 100.0
                fill_odds_str = _cents(fill_prob)
            except ValueError:
                console.print(f"[yellow]  Invalid price '{fill_input}', using live ask.[/yellow]")
                fill_prob = b["live_ask"]
                fill_odds_str = default_odds
        else:
            fill_prob = b["live_ask"]
            fill_odds_str = default_odds

        # Parse stake
        stake_input = stake_input.strip().replace("$", "")
        if stake_input:
            try:
                fill_stake = float(stake_input)
            except ValueError:
                console.print(f"[yellow]  Invalid stake '{stake_input}', using default.[/yellow]")
                fill_stake = default_stake
        else:
            fill_stake = default_stake

        filled_bets.append({**b, "fill_price": fill_prob, "fill_odds": fill_odds_str, "fill_stake": fill_stake})

    # Write placed records to DB — mark ALL rows for the same market_id
    # (covers re-scans that create duplicate rows for the same market)
    now_str = _dt.now(timezone.utc).isoformat()
    conn = get_connection()
    placed_count = 0
    for b in filled_bets:
        conn.execute(
            """
            UPDATE ev_predictions
            SET placed = 1, placed_at = ?, placed_price = ?, placed_stake = ?
            WHERE market_id = ?
            """,
            (now_str, b["fill_price"], b["fill_stake"], b["market_id"]),
        )
        placed_count += 1
    conn.commit()
    conn.close()

    # Summary
    console.print()
    summary_table = Table(box=box.SIMPLE, show_header=True, title="Placed Bets")
    summary_table.add_column("Event", min_width=24)
    summary_table.add_column("Outcome", width=18)
    summary_table.add_column("Fill ¢", justify="right", width=8)
    summary_table.add_column("Stake", justify="right", width=8)
    for b in filled_bets:
        summary_table.add_row(
            (b["event_title"] or "?")[:30],
            _display_label(b["yes_team"], b["market_type"], b["line"]),
            b["fill_odds"],
            f"${b['fill_stake']:.2f}",
        )
    console.print(summary_table)

    total = sum(b["fill_stake"] for b in filled_bets)
    console.print(f"\n[bold green]Recorded {placed_count} bet(s)[/bold green] — total at risk: [cyan]${total:.2f}[/cyan]\n")


@app.command("fill")
def fill(
    market_id: str = typer.Argument(
        ..., help="market_id of the maker-only (shadow) row whose limit order filled.",
    ),
    price: float = typer.Option(
        ..., "--price", "-p",
        help="Fill price — cents (e.g. 47) or a fraction (e.g. 0.47).",
    ),
    stake: float = typer.Option(
        ..., "--stake", "-s",
        help="Dollar stake = contract notional (contracts × price).",
    ),
) -> None:
    """Record a filled maker limit order as a real placed bet.

    Maker-only plays surface tagged MAKER in `scan` and log as mode='shadow'
    — they are fill-contingent (they need a resting limit order and are not
    crossable at the current ask). When your order actually fills, promote the
    shadow row to a live position with this command:

      placed=1, mode='live', maker_fill=1, placed_price/placed_stake recorded.

    maker_fill=1 tells the net-of-fee P&L to charge the MAKER fee, not the
    taker fee.

    \b
    Example:
      evmax agents fill KXNBA-26MAR21-BOS -p 47 -s 25
    """
    from evmax.agents.cleanup.db import get_connection
    from evmax.agents.cleanup.maker_fill import MakerFillError, record_maker_fill

    conn = get_connection()
    try:
        result = record_maker_fill(conn, market_id, price, stake)
    except MakerFillError as err:
        conn.close()
        # An already-placed or voided row is a no-op the user should notice but
        # not a malformed request, so it reads as a warning, not an error.
        color = "yellow" if err.reason in ("already_placed", "voided") else "red"
        console.print(f"[{color}]{err}[/{color}]")
        raise typer.Exit(1)
    conn.commit()
    conn.close()

    label = _display_label(result.yes_team, result.market_type, result.line)
    t = Table(box=box.SIMPLE, show_header=True, title="Maker Fill Recorded")
    t.add_column("Event", min_width=24)
    t.add_column("Outcome", width=20)
    t.add_column("Fill ¢", justify="right", width=7)
    t.add_column("Stake", justify="right", width=8)
    t.add_column("Maker fee", justify="right", width=10)
    t.add_row(
        (result.event_title or "?")[:30],
        label,
        _cents(result.fill_prob),
        f"${result.stake:.2f}",
        f"${result.maker_fee:.2f}",
    )
    console.print()
    console.print(t)
    if result.prior_mode != "shadow":
        console.print(
            f"[dim]Note: row was mode='{result.prior_mode}', not a shadow maker-only row — "
            "recorded as a maker fill anyway.[/dim]"
        )
    console.print(
        f"\n[bold green]Promoted {market_id} to a live placed maker bet[/bold green] "
        "(maker_fill=1 — P&L uses the maker fee).\n"
    )


@app.command("balance")
def balance(
    venue: Optional[str] = typer.Option(
        None, "--venue", "-v",
        help="Limit to one venue: kalshi | polymarket_us. Default: both.",
    ),
) -> None:
    """Show live TOTAL account wealth per venue (the Kelly bankroll base).

    Total wealth = cash + open-position value: Kalshi balance + portfolio_value
    (GET /portfolio/balance); Polymarket US currentBalance + assetAvailable
    (GET /v1/account/balances). Requires the venue's API key
    material in .env. A venue with no credentials or a fetch error shows
    "n/a" — scan/pick fall back to the manual --bankroll for that venue
    rather than sizing against a guess.

    \b
    Example:
      evmax agents balance
      evmax agents balance --venue kalshi
    """
    from evmax.clients.balances import SUPPORTED_VENUES, fetch_all_balances

    if venue:
        v = venue.lower()
        if v not in SUPPORTED_VENUES:
            console.print(
                f"[red]Unknown venue {venue!r}. Choose from: {', '.join(SUPPORTED_VENUES)}[/red]"
            )
            raise typer.Exit(1)
        targets = [v]
    else:
        targets = list(SUPPORTED_VENUES)

    balances = asyncio.run(fetch_all_balances(targets))

    t = Table(box=box.SIMPLE, show_header=True, title="Live Account Balances")
    t.add_column("Venue", min_width=16)
    t.add_column("Total wealth (USD)", justify="right", width=18)
    for v in targets:
        bal = balances.get(v)
        t.add_row(
            venue_label(v) if v != "polymarket_us" else "Polymarket US",
            f"${bal:,.2f}" if bal is not None else "[dim]n/a[/dim]",
        )
    console.print()
    console.print(t)
    if any(balances.get(v) is None for v in targets):
        console.print(
            "[dim]n/a = no API credentials configured or the balance call "
            "failed; sizing falls back to --bankroll for that venue.[/dim]"
        )


@app.command("resolve")
def resolve(
    target_date: Optional[str] = typer.Option(
        None, "--date", "-d",
        help="Date to resolve outcomes for (YYYY-MM-DD). Defaults to yesterday.",
    ),
) -> None:
    """Resolve yesterday's game outcomes via ESPN and update P&L.

    Alias for: evmax cleanup resolve --date YYYY-MM-DD

    \b
    Example:
      evmax agents resolve              # resolves yesterday
      evmax agents resolve --date 2026-03-21
    """
    from datetime import date as _date, timedelta
    from evmax.agents.cleanup.resolver import resolve_outcomes_for_date

    if target_date:
        try:
            d = _date.fromisoformat(target_date)
        except ValueError:
            console.print(f"[red]Invalid date:[/red] {target_date!r} — use YYYY-MM-DD")
            raise typer.Exit(1)
    else:
        d = _date.today() - timedelta(days=1)

    console.print(f"[cyan]Resolving outcomes for[/cyan] {d.isoformat()} via ESPN...")
    result = asyncio.run(resolve_outcomes_for_date(d))

    console.print(
        f"  [green]Resolved:[/green] {result['resolved']}  "
        f"[yellow]Unmatched:[/yellow] {result['failed']}"
    )
    unmatched = result.get("unmatched", [])
    if unmatched:
        console.print(f"\n  [yellow]Unmatched ({len(unmatched)}):[/yellow]")
        for eid in unmatched[:20]:
            console.print(f"    [dim]{eid}[/dim]")
        if len(unmatched) > 20:
            console.print(f"    [dim]... and {len(unmatched) - 20} more[/dim]")

    if result["resolved"] > 0:
        console.print(
            f"\n  [dim]Run [bold]evmax cleanup show[/bold] to view updated P&L.[/dim]"
        )


@app.command("seed")
def seed(
    model: str = typer.Argument(..., help="Model to seed: elo | form | poisson"),
    sector: str = typer.Option(..., "--sector", "-s", help="Sector, e.g. 'nba'"),
    file: Path = typer.Option(..., "--file", "-f", help="JSON file with seed data"),
) -> None:
    """Seed a model agent with historical data from a JSON file.

    JSON format by model type:

    elo:
      {"ratings": {"lakers": 1550.0, "celtics": 1620.0, ...}}

    form:
      {"results": [
        {"date": "2026-01-15", "home": "lakers", "away": "celtics",
         "score_home": 112, "score_away": 108},
        ...
      ]}

    poisson:
      {
        "league_avg": {"home": 1.55, "away": 1.15},
        "teams": {
          "manchester city": {"attack": 1.42, "defense": 0.65, "games": 28},
          ...
        }
      }
    """
    if not file.exists():
        console.print(f"[red]File not found:[/red] {file}")
        raise typer.Exit(1)

    data = json.loads(file.read_text())

    if model == "elo":
        from evmax.agents.models.elo_agent import EloModelAgent
        agent = EloModelAgent()
        ratings = data.get("ratings", data)  # allow top-level dict too
        agent.seed_ratings(sector, ratings)
        console.print(f"[green]Seeded Elo for {sector}:[/green] {len(ratings)} teams")

    elif model == "form":
        from evmax.agents.models.form_agent import FormModelAgent
        agent = FormModelAgent()
        results = data.get("results", data)
        agent.seed_results(sector, results)
        console.print(f"[green]Seeded Form for {sector}:[/green] {len(results)} results")

    elif model == "poisson":
        from evmax.agents.models.poisson_agent import PoissonModelAgent
        agent = PoissonModelAgent()
        agent.seed_team_stats(
            sector=sector,
            team_stats=data.get("teams", {}),
            league_avg=data.get("league_avg"),
        )
        console.print(f"[green]Seeded Poisson for {sector}:[/green] {len(data.get('teams', {}))} teams")

    else:
        console.print(f"[red]Unknown model:[/red] {model}. Choose: elo | form | poisson")
        raise typer.Exit(1)


@app.command("ratings")
def ratings(
    sector: str = typer.Argument(..., help="Sector, e.g. 'nba'"),
    top: int = typer.Option(20, "--top", "-n", help="Show top N teams by Elo."),
) -> None:
    """Display current Elo ratings for a sector."""
    from evmax.agents.models.elo_agent import EloModelAgent
    agent = EloModelAgent()
    all_r = agent.all_ratings(sector)

    if not all_r:
        console.print(f"[yellow]No Elo ratings found for {sector}.[/yellow] Use [bold]evmax agents seed elo[/bold] to load data.")
        return

    sorted_teams = sorted(all_r.items(), key=lambda x: x[1], reverse=True)[:top]

    table = Table(title=f"Elo Ratings — {sector.upper()}", box=box.SIMPLE)
    table.add_column("Rank", justify="right", style="dim")
    table.add_column("Team", style="bold")
    table.add_column("Elo", justify="right", style="cyan")
    table.add_column("Games", justify="right", style="dim")

    for rank, (team, elo) in enumerate(sorted_teams, 1):
        games = agent._get_count(sector, team)
        table.add_row(str(rank), team.title(), f"{elo:.0f}", str(games))

    console.print(table)


@app.command("update")
def update_result(
    sector: str = typer.Option(..., "--sector", "-s", help="Sector"),
    team_a: str = typer.Option(..., "--home", help="Home / outcome_a team name"),
    team_b: str = typer.Option(..., "--away", help="Away / outcome_b team name"),
    score_a: float = typer.Option(..., "--score-home", help="Final score for home team"),
    score_b: float = typer.Option(..., "--score-away", help="Final score for away team"),
    date: Optional[str] = typer.Option(None, "--date", help="Game date ISO (YYYY-MM-DD)"),
    surface: Optional[str] = typer.Option(None, "--surface", help="Court surface (hard/clay/grass). Required for tennis."),
) -> None:
    """Feed a completed game result into all model agents (updates Elo + Form + Poisson)."""
    if surface and surface.lower() == "indoor":
        console.print(
            "[red]--surface indoor is no longer valid.[/red] "
            "Indoor is a court-condition modifier on hard, not a surface. "
            "Use --surface hard for indoor hard events. See TODO.md MODEL-6 "
            "for the planned court-adjustment factor."
        )
        raise typer.Exit(1)
    from evmax.agents.coordinator import AgentCoordinator
    c = AgentCoordinator(sectors=[sector], enable_models=True, respect_season_window=False)
    c.update_models(team_a, team_b, score_a, score_b, sector, date, surface=surface or "overall")
    console.print(
        f"[green]Updated models:[/green] {team_a} {score_a:.0f} – {score_b:.0f} {team_b} ({sector})"
    )


@app.command("seed-tennis")
def seed_tennis(
    what: str = typer.Argument(..., help="What to seed: rankings | surface"),
    file: Path = typer.Option(..., "--file", "-f", help="JSON file"),
    surface: Optional[str] = typer.Option(None, "--surface", help="Surface for 'surface' seeding: hard/clay/grass"),
) -> None:
    """Seed tennis rankings or surface-specific Elo ratings.

    JSON format for rankings:
      {"sinner": 1, "alcaraz": 2, "djokovic": 3, ...}

    JSON format for surface ratings:
      {"djokovic": 1860.0, "nadal": 1820.0, ...}
    """
    from evmax.agents.models.tennis_model_agent import TennisModelAgent
    import json

    if not file.exists():
        console.print(f"[red]File not found:[/red] {file}")
        raise typer.Exit(1)

    agent = TennisModelAgent()
    data = json.loads(file.read_text())

    if what == "rankings":
        agent.seed_rankings(data)
        console.print(f"[green]Seeded rankings:[/green] {len(data)} players")
    elif what == "surface":
        if not surface:
            console.print("[red]--surface required for surface seeding[/red]")
            raise typer.Exit(1)
        if surface.lower() == "indoor":
            console.print(
                "[red]--surface indoor is no longer valid.[/red] "
                "Indoor is a court-condition modifier on hard, not a surface. "
                "See TODO.md MODEL-6 for the planned court-adjustment factor."
            )
            raise typer.Exit(1)
        agent.seed_surface_ratings(surface, data)
        console.print(f"[green]Seeded {surface} ratings:[/green] {len(data)} players")
    else:
        console.print(f"[red]Unknown:[/red] {what}. Choose: rankings | surface")
        raise typer.Exit(1)
