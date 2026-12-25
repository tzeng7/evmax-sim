"""evmax venues — compare venue prices against Pinnacle and each other."""

from __future__ import annotations

import asyncio
import json
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(no_args_is_help=True)
console = Console()

_VENUES = ("kalshi", "polymarket_us", "novig")


async def _fetch(sector: str, novig_max_age: int):
    """Kalshi + Polymarket US live, Novig from the watch-novig store, Pinnacle live."""
    from evmax.clients.esports_pinnacle import PinnacleGuestClient
    from evmax.clients.kalshi import KalshiClient
    from evmax.clients.novig import load_latest
    from evmax.clients.polymarket_us import PolymarketUSClient

    async def _kalshi():
        async with KalshiClient() as c:
            return await c.get_markets(sector)

    async def _poly():
        async with PolymarketUSClient() as c:
            return await c.get_markets(sector)

    async def _pin():
        async with PinnacleGuestClient() as c:
            return await c.get_odds(sector)

    kal, poly, pin = await asyncio.gather(_kalshi(), _poly(), _pin(), return_exceptions=True)
    errors = {n: str(r) for n, r in (("kalshi", kal), ("polymarket_us", poly), ("pinnacle", pin))
              if isinstance(r, Exception)}
    markets = [m for r in (kal, poly) if not isinstance(r, Exception) for m in r]
    markets += load_latest(sector, novig_max_age)
    sharp = [] if isinstance(pin, Exception) else pin
    return markets, sharp, errors


@app.command("compare")
def compare(
    sectors: str = typer.Option("nba", "--sectors", "-s", help="Comma-separated sectors."),
    top: int = typer.Option(25, "--top", "-n", help="Rows to print per sector (by best edge)."),
    multi_only: bool = typer.Option(
        True, "--multi-only/--all-contracts",
        help="Only contracts quoted on 2+ venues (default).",
    ),
    novig_max_age: int = typer.Option(
        900, "--novig-max-age", help="Oldest Novig snapshot (seconds) to include.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Print raw rows as JSON."),
) -> None:
    """Fee-inclusive cost of each contract on Kalshi, Polymarket US and Novig vs Pinnacle.

    Only contracts Pinnacle prices directly (moneylines, and spread/total rungs
    at a line Pinnacle posts). Cost = ask + the venue's taker fee. Edge =
    Pinnacle fair − cost. Novig prices come from the watch-novig store, so run
    ``evmax cleanup watch-novig`` first (or keep it running). Read-only.
    """
    from evmax.models.market import venue_label
    from evmax.venue_compare import build_comparison, summarize

    chosen = [s.strip().lower() for s in sectors.split(",") if s.strip()]

    async def _all():
        # One event loop for every sector: the venue clients' rate limiters are
        # module-level and must not be re-used across loops.
        return await asyncio.gather(*(_fetch(sec, novig_max_age) for sec in chosen))

    fetched = asyncio.run(_all())
    out_json: list[dict] = []
    for sector, (markets, sharp, errors) in zip(chosen, fetched):
        rows = build_comparison(sector, markets, sharp)
        if multi_only:
            rows = [r for r in rows if len(r.quotes) >= 2]
        rows.sort(key=lambda r: -(r.best_edge_pp or -99))
        if as_json:
            out_json.extend({
                "sector": r.sector, "event": r.event, "outcome": r.outcome,
                "market_type": r.market_type, "pinnacle_fair": round(r.fair, 4),
                "quotes": {v: {"ask": q.ask, "cost": round(q.cost, 4),
                               "edge_pp": round(r.edge_pp(v), 2), "market_id": q.market_id}
                           for v, q in r.quotes.items()},
                "best_venue": r.best.venue, "best_edge_pp": round(r.best_edge_pp, 2),
            } for r in rows)
            continue

        for name, err in errors.items():
            console.print(f"[yellow]{sector}: {name} fetch failed: {err}[/yellow]")
        n_by_venue = {v: sum(1 for m in markets if m.source.value == v) for v in _VENUES}
        console.print(
            f"\n[bold]{sector.upper()}[/bold]  markets fetched: "
            + ", ".join(f"{venue_label(v)} {n}" for v, n in n_by_venue.items())
            + f"  ·  Pinnacle records {len(sharp)}"
        )
        if not rows:
            console.print("[dim]  no contract quoted on 2+ venues and priced directly by Pinnacle[/dim]")
            continue
        t = Table(show_lines=False)
        t.add_column("Event", min_width=24, no_wrap=False)
        t.add_column("Outcome", no_wrap=False)
        t.add_column("Pinnacle", justify="right")
        for v in _VENUES:
            t.add_column(f"{venue_label(v)} cost", justify="right")
        t.add_column("Best", justify="left")
        t.add_column("Edge pp", justify="right")
        for r in rows[:top]:
            best = r.best
            cells = []
            for v in _VENUES:
                q = r.quotes.get(v)
                if q is None:
                    cells.append("—")
                else:
                    c = f"{100 * q.cost:.1f}¢"
                    cells.append(f"[bold]{c}[/bold]" if q is best else c)
            edge = r.best_edge_pp
            t.add_row(r.event, r.outcome, f"{100 * r.fair:.1f}%", *cells,
                      venue_label(best.venue),
                      f"[green]{edge:+.2f}[/green]" if edge > 0 else f"{edge:+.2f}")
        console.print(t)
        s = summarize(rows)
        console.print(
            f"  {s.multi_venue} contracts on 2+ venues. Cheapest: "
            + ", ".join(f"{venue_label(v)} {n}" for v, n in sorted(s.cheapest.items(), key=lambda x: -x[1]))
        )
        console.print(
            "  Mean extra cost vs the cheapest venue: "
            + ", ".join(f"{venue_label(v)} {pp:.2f}pp (n={n})" for v, (n, pp) in s.saving_vs.items())
        )
        console.print(
            "  Contracts priced below Pinnacle fair after fees: "
            + (", ".join(f"{venue_label(v)} {n}" for v, n in s.positive_edge.items()) or "none")
        )
    if as_json:
        print(json.dumps(out_json, indent=2))
