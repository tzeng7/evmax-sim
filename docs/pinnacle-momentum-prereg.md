# Pinnacle momentum on Novig: pre-registration

Written 2026-12-29, before the recorder collected any data. Do not edit the
rules below after seeing results; add a dated addendum instead.

## Question

When Pinnacle's price moves toward one side and Novig still offers that side at
its old price, does buying it on Novig beat Pinnacle's closing price after the
Novig taker fee?

## Feed limit (measured 2026-12-29)

Pinnacle's public guest feed is served from a 15-minute cache
(`cache-control: public, max-age=905`) on the sport, league and per-game
routes, with and without the client header evmax sends. The recorder polls each
league once per cache expiry. It does not try to bypass the cache. A move is
therefore seen 0 to 15 minutes late. **A failure here means "not workable on
this feed", not "the idea is false".**

## Data

`evmax cleanup watch-momentum` writes `data/momentum.db`. Paper only: no
account, no orders, no rows in predictions.db or archive.db. Sectors: nba,
ncaab, nhl, nfl, ncaaf. Contracts: Novig moneylines, and spread/total rungs at a
line Pinnacle posts, on the exact same line.

## Primary entry rule

One entry per game: the first look that meets every condition.

1. Pinnacle's devigged probability for that exact contract side rose by at
   least 1.0 percentage point (pp) between two consecutive cached copies at most
   35 minutes apart.
2. Novig had not moved: the ask at the look is at most 0.5pp above the ask
   recorded before the move, and that earlier ask is at most 30 minutes old.
3. Edge after the fee (Pinnacle probability - ask - fee) is at least 0.5pp.
4. At least $50 is offered at that ask.
5. The game starts at least 15 minutes after the look.

## Score

Closing Pinnacle probability of the same contract side - ask - fee, in pp. The
close is the last cached copy before the start, no older than 45 minutes at the
start and newer than the look. Entries with no such close get no score. Games
are the unit; one entry per game makes them independent.

## Decision (two looks only: 50 and 100 scored games)

- **PASS**: mean > 0 with z >= 2.18 (the two-look Pocock bound).
- **FAIL**: at 100 games without a PASS, or at 50 games with mean <= 0.
- **CONTINUE**: 50 games, mean > 0, z < 2.18.
- **COLLECTING**: fewer than 50 games.

Before a PASS is believed, report how many scored entries were still available
2, 5 and 15 minutes later, and the share of qualifying entries that got no close.
A PASS allows a shadow lane. It does not authorize real orders or stakes.

## Secondary, descriptive only

Results by move size, sector and market type; the same rule without condition 2.
