"""Model-only betting test: does the NCAAB possession sim make money on its own?

Bets the standalone production possession sim (no sharp blend) against the
market moneyline whenever the market is cheaper than the sim, with optional
edge thresholds and a confidence gate. Pre-registration, rules and verdict:
docs/model-only-betting-eval.md (fixed before any result was read).

Read-only: reads the ESPN box-score and odds caches, writes nothing except --out.

    uv run python scripts/backtest_ncaab_model_only_betting.py [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from evmax.agents.models._college_efficiency import (
    project_matchup,
    shrink_team_stats,
    simulate_matchup_vectorized,
)
from evmax.agents.models.ncaab_efficiency_agent import MIN_GAMES, SCORE_STDEV, SHRINK_K
from evmax.agents.models.ncaab_possession_sim_agent import (
    AVG_TOV_RATE,
    N_SIMS,
    POSSESSIONS_CLIP,
    PTS_STD,
)
from evmax.ev.devig import american_to_decimal, devig_two_way
from evmax.fees import kalshi_fee_prob
from scripts.backtest_ncaab_efficiency import build_pit_state
from scripts.seed_ncaab_efficiency import load_season_games

ODDS_DIR = _REPO_ROOT / "data" / "backtest" / "line_history" / "_cache" / "ncaab" / "odds"
TRAIN_SEASON = 2023
HOLDOUT_SEASONS = (2024, 2025)
RESEED_DAYS = 7
LAG_DAYS = 1
MAX_OVERROUND = 0.12
MAX_OPEN_CLOSE_SHIFT = 0.30
EDGE_THRESHOLDS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)
CONF_LEVELS = (0.80, 0.90, 0.95)
PRIMARY = ("conf", 0.90, "open", "kalshi")
N_BOOT = 2000


# ---------------------------------------------------------------------------
# Market lines
# ---------------------------------------------------------------------------


def _american(side: dict, when: str) -> Optional[float]:
    ml = (side.get(when) or {}).get("moneyLine")
    if not isinstance(ml, dict):
        return None
    raw = ml.get("american") or ml.get("alternateDisplayValue")
    if raw in (None, ""):
        return None
    s = str(raw).strip().lower()
    if s in ("even", "ev", "pk"):
        return 100.0
    try:
        v = float(s)
    except ValueError:
        return None
    if abs(v) < 100:  # not an American price
        return None
    return v


def parse_moneylines(doc: dict | None) -> Optional[dict]:
    """Open + close home/away decimal odds from the first usable non-live provider."""
    for item in (doc or {}).get("items") or []:
        name = str((item.get("provider") or {}).get("name") or "")
        if "live" in name.lower():
            continue
        h, a = item.get("homeTeamOdds") or {}, item.get("awayTeamOdds") or {}
        vals = {k: _american(s, w) for k, s, w in (
            ("h_open", h, "open"), ("a_open", a, "open"),
            ("h_close", h, "close"), ("a_close", a, "close"),
        )}
        if any(v is None for v in vals.values()):
            continue
        dec = {k: american_to_decimal(int(v)) for k, v in vals.items()}
        out = {"provider": name}
        ok = True
        for when in ("open", "close"):
            dh, da = dec[f"h_{when}"], dec[f"a_{when}"]
            over = 1 / dh + 1 / da - 1
            if not (0.0 <= over <= MAX_OVERROUND):
                ok = False
                break
            ph, _pa, _m = devig_two_way(dh, da, method="power")
            out[when] = {"dec_home": dh, "dec_away": da, "p_home": ph}
        if not ok:
            continue
        if abs(out["open"]["p_home"] - out["close"]["p_home"]) > MAX_OPEN_CLOSE_SHIFT:
            continue
        return out
    return None


def load_moneylines(event_ids: set[str]) -> dict[str, dict]:
    out = {}
    for eid in event_ids:
        f = ODDS_DIR / f"{eid}.json"
        if not f.exists():
            continue
        try:
            got = parse_moneylines(json.loads(f.read_text()))
        except json.JSONDecodeError:
            continue
        if got:
            out[eid] = got
    return out


# ---------------------------------------------------------------------------
# Point-in-time model
# ---------------------------------------------------------------------------


def model_probs(games: list[dict], season: int) -> dict[str, dict]:
    season_start = date(season, 11, 1)
    end = max(date.fromisoformat(g["date"]) for g in games)
    seeds: list[tuple[date, dict]] = []
    d = season_start + timedelta(days=7)
    while d <= end:
        st = build_pit_state(games, cutoff=d, season_start=season_start)
        if st is not None:
            seeds.append((d, st))
        d += timedelta(days=RESEED_DAYS)

    out = {}
    for g in games:
        gd = date.fromisoformat(g["date"])
        usable = [s for cut, s in seeds if cut <= gd - timedelta(days=LAG_DAYS)]
        if not usable:
            continue
        st = usable[-1]
        h = st["teams"].get(g["home"]["id"])
        a = st["teams"].get(g["away"]["id"])
        if not h or not a or h["gp"] < MIN_GAMES or a["gp"] < MIN_GAMES:
            continue
        league = st["league"]
        h = {**h, "tov_pct": h["tov_pct"] or league["league_avg_tov_pct"]}
        a = {**a, "tov_pct": a["tov_pct"] or league["league_avg_tov_pct"]}
        eff = project_matchup(h, a, league, hca_eff=st["hca_eff"],
                              score_stdev=SCORE_STDEV, shrink_k=SHRINK_K)
        sh = shrink_team_stats(h, league, k=SHRINK_K)
        sa = shrink_team_stats(a, league, k=SHRINK_K)
        rng = np.random.default_rng(int(g["event_id"]) & 0xFFFFFFFF)
        sim = simulate_matchup_vectorized(
            sh, sa, league, hca_eff=st["hca_eff"], n_sims=N_SIMS, rng=rng,
            poss_clip=POSSESSIONS_CLIP, pts_std=PTS_STD, avg_tov_rate=AVG_TOV_RATE,
        )
        out[g["event_id"]] = {
            "p_sim": sim["prob_home"],
            "p_eff": eff["prob_home"],
            "home_won": g["home"]["score"] > g["away"]["score"],
            "date": g["date"],
        }
    return out


def build_rows(seasons: list[int]) -> list[dict]:
    rows = []
    for season in seasons:
        games = load_season_games("mens", season, fetch_missing=False)
        games = [g for g in games if g["home"]["score"] != g["away"]["score"]]
        probs = model_probs(games, season)
        lines = load_moneylines(set(probs))
        for eid, m in probs.items():
            ln = lines.get(eid)
            if ln:
                rows.append({"season": season, "event_id": eid, **m, **ln})
        print(f"  season {season}: {len(games)} games, model priced {len(probs)}, "
              f"with usable moneylines {sum(1 for e in probs if e in lines)}", file=sys.stderr)
    return rows


# ---------------------------------------------------------------------------
# Betting simulation
# ---------------------------------------------------------------------------


def side_prices(row: dict, entry: str, pricing: str) -> dict[str, float]:
    """Breakeven price (cost of a $1-payout contract) for each side."""
    ln = row[entry]
    if pricing == "retail":
        return {"home": 1 / ln["dec_home"], "away": 1 / ln["dec_away"]}
    ph = ln["p_home"]
    return {"home": ph + kalshi_fee_prob(ph), "away": (1 - ph) + kalshi_fee_prob(1 - ph)}


def pick_bet(row: dict, entry: str, pricing: str, model: str, min_edge: float) -> Optional[dict]:
    pm = row[model]
    prices = side_prices(row, entry, pricing)
    cands = []
    for side, p_model in (("home", pm), ("away", 1 - pm)):
        price = prices[side]
        edge = p_model - price
        if edge > min_edge or (min_edge > 0 and edge >= min_edge):
            cands.append((edge, side, p_model, price))
    if not cands:
        return None
    edge, side, p_model, price = max(cands)
    won = row["home_won"] if side == "home" else not row["home_won"]
    p_close = row["close"]["p_home"] if side == "home" else 1 - row["close"]["p_home"]
    return {
        "date": row["date"], "season": row["season"], "side": side, "edge": edge,
        "p_model": p_model, "price": price, "won": won,
        "profit": (1 / price - 1) if won else -1.0,
        "clv_pp": 100 * (p_close - price) if entry == "open" else None,
    }


def bootstrap_roi(bets: list[dict], rng: np.random.Generator) -> tuple[float, float]:
    by_date: dict[str, list[float]] = defaultdict(list)
    for b in bets:
        by_date[b["date"]].append(b["profit"])
    keys = list(by_date)
    sums = np.array([sum(by_date[k]) for k in keys])
    cnts = np.array([len(by_date[k]) for k in keys])
    idx = rng.integers(0, len(keys), size=(N_BOOT, len(keys)))
    rois = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(np.percentile(rois, 2.5)), float(np.percentile(rois, 97.5))


def summarize(bets: list[dict], rng: np.random.Generator) -> dict:
    if not bets:
        return {"n": 0}
    n = len(bets)
    roi = sum(b["profit"] for b in bets) / n
    lo, hi = bootstrap_roi(bets, rng) if n >= 20 else (float("nan"), float("nan"))
    clv = [b["clv_pp"] for b in bets if b["clv_pp"] is not None]
    return {
        "n": n, "roi": roi, "roi_lo": lo, "roi_hi": hi,
        "hit": float(np.mean([b["won"] for b in bets])),
        "mean_p_model": float(np.mean([b["p_model"] for b in bets])),
        "mean_price": float(np.mean([b["price"] for b in bets])),
        "mean_edge_pp": 100 * float(np.mean([b["edge"] for b in bets])),
        "clv_pp": float(np.mean(clv)) if clv else None,
        "clv_pos": float(np.mean([c > 0 for c in clv])) if clv else None,
        "per_season": {s: sum(b["profit"] for b in bets if b["season"] == s)
                       / max(1, sum(1 for b in bets if b["season"] == s))
                       for s in sorted({b["season"] for b in bets})},
    }


def brier(rows: list[dict], key) -> float:
    return float(np.mean([(key(r) - r["home_won"]) ** 2 for r in rows]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", choices=("p_sim", "p_eff"), default="p_sim")
    args = ap.parse_args()
    rng = np.random.default_rng(20261208)

    rows = build_rows([TRAIN_SEASON, *HOLDOUT_SEASONS])
    train = [r for r in rows if r["season"] == TRAIN_SEASON]
    hold = [r for r in rows if r["season"] in HOLDOUT_SEASONS]

    sigma = float(np.std([r[args.model] - r["close"]["p_home"] for r in train], ddof=1))
    print(f"\nmodel={args.model}  train games={len(train)}  holdout games={len(hold)}")
    print(f"sigma (SD of model − devigged close, TRAIN) = {100*sigma:.2f}pp")

    print("\nHoldout Brier (lower is better; per 1000 vs close in brackets)")
    b_close = brier(hold, lambda r: r["close"]["p_home"])
    for name, fn in (("sim", lambda r: r["p_sim"]), ("efficiency", lambda r: r["p_eff"]),
                     ("open (devig)", lambda r: r["open"]["p_home"]),
                     ("close (devig)", lambda r: r["close"]["p_home"])):
        b = brier(hold, fn)
        print(f"  {name:<14} {b:.5f}  [{1000*(b-b_close):+.2f}]")

    rules = [("edge", t) for t in EDGE_THRESHOLDS] + [("conf", c) for c in CONF_LEVELS]
    results = {"sigma": sigma, "n_train": len(train), "n_holdout": len(hold), "rules": []}
    for pricing in ("kalshi", "retail"):
        for entry in ("open", "close"):
            print(f"\n=== HOLDOUT  entry={entry.upper()}  pricing={pricing.upper()} ===")
            print(f"  {'rule':<12}{'bets':>6}{'ROI':>8}{'95% CI':>18}{'hit':>7}{'p_model':>9}"
                  f"{'price':>7}{'edge':>7}{'CLV':>7}{'CLV+':>6}  per-season ROI")
            for kind, val in rules:
                thr = val if kind == "edge" else NormalDist().inv_cdf(val) * sigma
                bets = [b for r in hold if (b := pick_bet(r, entry, pricing, args.model, thr))]
                s = summarize(bets, rng)
                label = f"edge≥{100*val:.0f}pp" if kind == "edge" else f"conf {val:.2f}"
                results["rules"].append({"pricing": pricing, "entry": entry, "kind": kind,
                                         "value": val, "threshold": thr, **s})
                if not s["n"]:
                    print(f"  {label:<12}{0:>6}")
                    continue
                clv = f"{s['clv_pp']:+.2f}" if s["clv_pp"] is not None else "—"
                clvp = f"{100*s['clv_pos']:.0f}%" if s["clv_pos"] is not None else "—"
                seas = " ".join(f"{k}:{100*v:+.1f}%" for k, v in s["per_season"].items())
                print(f"  {label:<12}{s['n']:>6}{100*s['roi']:>+7.1f}%"
                      f"  [{100*s['roi_lo']:+6.1f}, {100*s['roi_hi']:+5.1f}]"
                      f"{100*s['hit']:>6.1f}%{100*s['mean_p_model']:>8.1f}%{100*s['mean_price']:>6.1f}%"
                      f"{s['mean_edge_pp']:>6.1f}{clv:>7}{clvp:>6}  {seas}")

    prim = next(r for r in results["rules"] if (r["kind"], r["value"], r["entry"], r["pricing"]) == PRIMARY)
    if prim["n"] >= 200 and prim["roi_lo"] > 0 and all(v > 0 for v in prim["per_season"].values()):
        verdict = "SUPPORTED"
    elif prim.get("n") and prim["roi_hi"] < 0:
        verdict = "REFUTED"
    else:
        verdict = "INCONCLUSIVE"
    results["verdict"] = verdict
    print(f"\nPRIMARY (conf 0.90, OPEN, KALSHI-equivalent): n={prim['n']} "
          f"ROI {100*prim.get('roi', float('nan')):+.1f}% "
          f"[{100*prim.get('roi_lo', float('nan')):+.1f}, {100*prim.get('roi_hi', float('nan')):+.1f}]")
    print(f"VERDICT (pre-registered): {verdict}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
