# Competitive landscape — 2026-11-25

Written by `scripts/opportunity_ledger.py ingest` from the opportunity-scout competitive-analysis agent. Each run overwrites this file; history lives in git.

## Changes since the previous snapshot

New since the last snapshot: mlb-kalshi-bot, poly-kalshi-sports-bot, prop-edge, kalshi-sports-bot (unverified), OddsJam Prediction Insiders, ArbBets, Oddpool. Combos/RFQ is the largest new venue product. Kalshi changelog Aug-Nov 2026: maker fees started Aug 20; combos built only from independent NFL components carry no maker fee; combo quoters filling within 5 s pay the maker fee at 0.5x; tennis and baseball moved to separate exchange shards (Aug 24); orderbook_delta gained update_interval_ms (Nov 5); REST responses now carry X-RateLimit-* headers (Nov 19); new snapshots may have an empty market_id, so key by ticker. Not re-checked this run: Composio arb bot, orangejuicetin MM, poly-maker, pmxt. Unwired-series counts are essentially unchanged (Soccer 1562 to 1564, Hockey 106 to 107).

## Projects and tools

| Name | Type | Approach | Has that evmax lacks | evmax has that it lacks |
|---|---|---|---|---|
| [mmoore07129/mlb-kalshi-bot](https://github.com/mmoore07129/mlb-kalshi-bot) | open-source bot | Trades KXMLBGAME. Pinnacle-led blend with LowVig and BetOnline from The Odds API. XGBoost fallback only when Pinnacle has no line. EV net of fees, with a dispersion-scaled threshold. Watcher amends or cancels resting orders as the ask moves. Flat $20 sizing. | Cross-book dispersion gate; order-amend watcher that cancels on EV decay | Multi-sector coverage, PolyUS venue, CLV and promotion gates, Kelly with an exposure guard, close capture |
| [meloner3/poly-kalshi-sports-bot](https://www.botforkalshi.com/blog/open-source-kalshi-bot-ecosystem) | open-source arb bot (Rust) | Kalshi-Polymarket sports arbitrage. The catalog lists it as the most-starred arb bot (142 stars). | Low-latency Rust execution | Sharp anchor, model blend, fee-aware arb filtering (evmax found that steady-state arbs do not exist) |
| [abudnick8/prop-edge](https://www.botforkalshi.com/blog/open-source-kalshi-bot-ecosystem) | open-source scanner | Scans player props across Kalshi, Polymarket and DraftKings (NFL/NBA/MLB/NHL) and sends confidence-scored alerts | Uses DraftKings as a prop reference | Pinnacle prop anchor with Gamma/NegBin re-lining, settlement-graded calibration |
| [5000neoliobtc/kalshi-sports-bot](https://www.botforkalshi.com/blog/open-source-kalshi-bot-ecosystem) | open-source bot (unverified repo) | Compares Kalshi prices with sportsbook implied probabilities, with injury feeds and line-movement detection | Nothing verified | Most of the stack |
| [OddsJam Prediction Insiders](https://bettoredge.com/post/oddsjam-prediction-insiders-review) | commercial | Tracks prediction-market traders: Polymarket wallets, Kalshi whale prints. Traders need 500+ bets, are ranked on risk-adjusted metrics and grouped into 9 strategy clusters. Signals include confidence and size. 88% of signals are sports. $199-999/month. | Order-flow / informed-trader signal | Price-based fair value. The vendor's own backtest says a 10c entry delay turns the return negative, which suggests the signal is latency-bound. |
| [ArbBets](https://pm.wiki/uk/projects/arbbets) | commercial | Arbitrage and +EV scanner across Polymarket, Kalshi and Opinion | Opinion venue | Models, gates |
| [Oddpool](https://www.oddpool.com/research/kalshi-rfq-market-makers) | analytics / research | Cross-venue odds tracking and microstructure research (Kalshi RFQ maker census) | RFQ and combo visibility | Betting pipeline |
| [ryanfrigo/kalshi-ai-trading-bot](https://github.com/ryanfrigo/kalshi-ai-trading-bot) | open-source bot | Not re-fetched. Search snippet: rests maker orders 1c below the ask on +EV markets. | n/a | Sharp anchor |

## Venue and market gaps

| Market | Venue | Observed activity | Wiring cost |
|---|---|---|---|
| Kalshi combos / parlays (RFQ; football combos in KXMVECROSSCATEGORY0) | kalshi | About 30% of volume, $47.9B since January. Public feed carried about 135 RFQs/s in one sample. | High: authenticated websocket, RFQ lifecycle with a 30 s confirm window, correlation pricing. A read-only recorder is moderate. |
| Polymarket US parlays | polymarket_us | Beta, about $7.4M volume as of Aug 2026 | High; RFQ needs auth and Last Look access |
| Polymarket US college football | polymarket_us | Every game listed (winner, margin, totals); heavy 2026 volume reported | Low: add the league slug to POLYMARKET_US_LEAGUE_MAP plus a name-alias pass |
| KXNFLTEAMFIRSTTD | kalshi | Recently updated series; volume not measured | Moderate: new market type plus a derived anchor |
| NBA season-long (KXNBAWINS, KXNBASEED, KXNBACUPGROUP) | kalshi | Listed; volume not measured. Already in the previous snapshot. | Moderate: season sim from the NBA efficiency stack. Pinnacle futures anchor is sparse in season; capital lockup. |
