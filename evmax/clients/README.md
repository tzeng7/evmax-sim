# evmax/clients

API clients for external data sources.

## Active clients (used in the live scan pipeline)

### `kalshi.py` — `KalshiClient`
- RSA-signed authentication against the Kalshi REST API
- `get_markets(series_tickers)` — fetches open markets for a list of series tickers
- `get_orderbook(market_ticker)` — WebSocket orderbook snapshot for live price verification
- Rate limiting: `AsyncLimiter(20, 1.0)` from `aiolimiter` (token bucket, 20 req/s, one token per attempt incl. retries); every read is RSA-signed when key material is configured (unsigned reads get Kalshi's ~8 req/s anonymous bucket)
- Used by: `KalshiOddsAgent`

### `esports_pinnacle.py` — `PinnacleGuestClient`
**Despite the filename, this handles ALL sectors — not just esports.**
The file was originally written for esports but was extended to cover every sport.
- No credentials required — uses Pinnacle's public guest API at `guest.api.arcadia.pinnacle.com/0.1`
- `get_odds(sector)` — fetches moneyline, spread, and total odds for any sector
- Sport/league IDs are hardcoded; see the module docstring for the full mapping
- 3-way soccer markets are devigged with `devig_three_way()`
- Used by: `SharpOddsAgent` (scan pipeline) and `evmax project slate` (standalone projections)

### `novig.py` — `NovigClient`
- Novig's public catalog + order-book routes (`api.novig.com/v3/public/...`) — no key, no account
- `get_catalog(sector)` → events + markets; `build_stubs()` turns them into `PredictionMarket`s
  (moneyline per side, spread YES = home at its handicap, total YES = over)
- `get_book(market_id)` / `price_stub()` — every order buys one outcome, so YES ask = 1 − best bid on the other
- The book route allows ~2 req/s, so books are fetched by the `evmax cleanup watch-novig` poller,
  which writes `data/novig/latest_<sector>.json`; `load_latest()` is what the scan reads
- Used by: `NovigOddsAgent` (store only, no network), `evmax venues compare`

### `soft_anchor.py` — stand-in anchor for sectors Pinnacle does not post
- `ncaaw` only (`SOFT_ANCHOR_SECTORS`), used when the sharp fetch returns nothing
- The Odds API when `ODDS_API_KEY` is set, else ESPN's inline DraftKings line
- Shadow-only: rows carry the `soft_anchor` token, which `has_full_blend` rejects

### `mlb_statsapi.py` — `MLBStatsClient`
- Official MLB Stats API (`statsapi.mlb.com`) — free, no credentials
- `probable_starters(date)` — today's probable starters keyed by **stable team id**
  (`MLB_TEAM_NICKNAME`), so multi-word nicknames (Red Sox / White Sox / Blue Jays)
  can't drop out of name matching the way they did against the ESPN scoreboard
- Primary live source for `PitcherModelAgent`; ESPN scoreboard is the fallback
- Module-level `fetch_probable_starters()` adds a 30-min cache and degrades to `{}`
  on error so the agent falls back cleanly
- Structured to add lineups / bullpen (the same schedule endpoint hydrates both)

### `nba_season.py` — NBA season labels (stdlib leaf module)

- `nba_season_label(d)` — the nba_api season for a date ("2026-27"; rolls over
  Jul 1). `nba_espn_season_year(d)` — ESPN's end-year form (2027).
- `season_matches(state_season, game_date)` — the guard every NBA stat agent
  applies: a state stamped for another season, or unstamped, never prices.
- Used by the four NBA stat agents, `nba_stats.py` and `nba_props_cache.py`,
  which all hard-coded "2025-26" until 2026-10-13.

### `nfl_depth_charts.py` — nflverse depth charts → pre-game QB starters

- Feeds `nfl_qb_elo` the QB who will actually start (nflverse depth charts:
  2025+ near-daily `dt` snapshots, ≤2024 weekly `depth_team` rows — both
  schemas normalized to `QbChartRow`) minus any QB the ESPN injury report
  lists Out / IR / Suspension / Doubtful. `current_starters` (the LAST game's
  passer) is only the fallback.
- Primed by `AgentCoordinator._prime_nfl_pregame_starters` before the NFL
  ensemble runs (fetch in a thread, 6h in-process TTL, fail-soft → no
  overrides). `pbp_passer_name` maps "Michael Penix Jr." → "M.Penix" to match
  the `qb_deltas` keys. Gated in `scripts/backtest_nfl_efficiency.py`
  (`nfl_qb_elo_depth` column).

## Seed-time clients (not in the live scan pipeline)

### `tennisabstract.py` — Tennis Abstract scrapers
**Why it exists:** Jeff Sackmann's `tennis_atp` / `tennis_wta` GitHub data repos went offline in 2026,
killing the match-CSV path for the entire tennis model stack. Tennis Abstract (his own site) is still up
and is the replacement source. Three feeds:
- **Elo leaderboards** — `fetch_elo_ratings` / `fetch_elo_page` → `PlayerElo` (overall + hElo/cElo/gElo),
  parsed from `tennisabstract.com/reports/{tour}_elo_ratings.html`. Seeds surface Elo.
- **`matchmx`** — `fetch_matchmx(tour)` → per-match dicts (svpt/1stWon/2ndWon/bpSaved/bpFaced + opponent's,
  surface, ranks, minutes), extracted from the `leadersource*.js` files behind `leaders.cgi`. A drop-in
  for the dead Sackmann match CSVs; unions the top-50/51-100/challenger ranking segments. Seeds
  serve/return, advanced, form, h2h.
- **Winners/errors** — `fetch_winners_errors(tour)` → `{player: {winners, unforced}}` from
  `winners_errors_leaders_{men,women}_last52.html`. The advanced model's UE feature (sparse coverage).

Used by `scripts/seed_tennis_abstract_elo.py` + `scripts/seed_tennis_models.py`; **not** called by any
live agent. Pure-stdlib HTML/JS-array parsing — no extra deps.

## `base.py` — `BaseAPIClient`
Thin async HTTP base class using `httpx.AsyncClient`. Handles retries and shared headers.
All active clients inherit from this.

### `ufc_espn.py` — `UFCESPNClient`
**Why ESPN and not ufcstats.com:** ufcstats.com fronts a JavaScript proof-of-work anti-bot
interstitial (verified 2026-07-11); an automated client can't fetch it without defeating bot
detection, which we don't do. ESPN's public MMA JSON API is the repo-standard fallback family
(same source as `scripts/seed_espn.py`) and carries full UFC cards 2010→present. Three feeds:
- **Monthly scoreboards** — `fetch_month("YYYYMM")` → `FightResult` rows (winner flags,
  finish round/clock, weight class, athlete ids).
- **Method of victory** — `fetch_method(event_id, comp_id)` → the core status object's
  `result` ("submission" / "ko/tko" / "decision" / draw / NC), normalized by `normalize_method`.
- **Fighter bios** — `fetch_athlete(id)` → `FighterBio` (DOB / height / reach / stance).

Known gap: NO per-fight strike/takedown counts, so per-minute volume stats (SLpM/SApM/TD avg)
can't be built from this source. All fetches disk-cache under `data/cache/ufc_espn/` (gitignored).
Used by `scripts/fetch_ufc_history.py` → committed dataset `data/backtest/ufc/*.csv`; **not**
called by any live agent.

## Other clients and data layers

### `polymarket_us.py` — `PolymarketUSClient`
Polymarket US gateway (`gateway.polymarket.us`, public market data, no key). `POLYMARKET_US_LEAGUE_MAP`
maps sectors to league slugs; also serves the settlement endpoint used by venue-aware resolution.
Used by `PolymarketUSOddsAgent`, the arb scanner and `agents pick`/`verify` live re-pricing.

### `balances.py`
Live account-balance fetch (Kalshi + Polymarket US): total wealth (the Kelly base) and deployable
cash. Fail-soft: returns `None` on missing credentials or errors so the scan falls back to `--bankroll`.

### `time_util.py`
Date helpers shared by the market clients: maps UTC commence times onto the ET game day for
US sectors (`_US_SECTORS`, `uses_et_game_day`) so Pinnacle and Kalshi event keys agree.

### Player-prop data layers
- `nba_props_cache.py` — daily NBA player-log cache; the scan reads only sample-size/minutes diagnostics
  (prices come from `ev/prop_pricing.py`).
- `nba_stats.py` — older stats.nba.com L15 prop model (`nba_api`).
- `nfl_props_cache.py` — NFL prop compute layer over `data/backtest/nfl_props/*.parquet` (diagnostics only).
- `baseball_props_cache.py` — MLB Stats API season/team rates, box scores and game logs for `baseball_props`.

### Seed-time model sources
- `cfb_espn.py` — ESPN college-football play-by-play for NCAAF EPA (disk-cached).
- `cfb_fpi.py` — ESPN FPI, the preseason prior for `ncaaf_efficiency_v2` (frozen per season).
- `savant.py` — Baseball Savant expected stats (pitcher xERA) for `pitcher_v2`.
