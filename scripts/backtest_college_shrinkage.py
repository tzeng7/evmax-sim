"""Re-sweep the college efficiency shrinkage (NCAAB / NCAAW) with an early-season check.

Why: the 2026-12-08 NCAAW anchor investigation
(docs/ncaaw-model-anchor-calibration-eval.md) found the live blend's
calibration slope at 1.60 — realized margins ran 1.61x the SHRUNK projected
margin. SHRINK_K=6 pulls a team with 4-8 games 40-60% toward the league
average. The original sweep (scripts/backtest_ncaab_efficiency.py) only tried
k in {6, 10, 14} and scored full-season Brier, where shrinkage barely matters.

This harness:
  * walks each season point-in-time with a weekly reseed (same solver and
    D1 filter as live, via backtest_ncaab_efficiency.build_pit_state);
  * stores each team's RAW adjusted ratings + games played per game, plus its
    END-OF-PRIOR-SEASON adjusted ratings (keyed by ESPN team id), so every
    shrinkage variant is computed offline from the same walk;
  * variants: (A) shrink toward the league average, k in a grid incl. small k;
    (B) shrink toward a regressed prior-season rating
    target = league * (1 + rho * (prior_rel - 1)), the NCAAF v2 ramp idea;
  * scores Brier, a paired z vs the live config, the calibration slope
    (logistic fit of outcome on logit(p)) and the margin slope
    (OLS of realized margin on projected margin), overall and by the smaller
    team's games played.

Pre-registered protocol (fixed before running):
  * choose (variant, k, rho, stdev) by Brier on the FIT season, games where
    both teams have gp >= 4 (the live MIN_GAMES floor);
  * score the frozen choice once on the HOLDOUT season and on the current
    season to date (pure early season);
  * ship only if, on BOTH holdout windows, Brier is better than live
    (k=6 league target, stdev 10.5) with paired z <= -1.64, the early slice
    (min gp 4-8) is not worse, and the calibration slope moves toward 1.

Read-only: reads the ESPN day cache (fetching gaps), writes only its own
walk pickle under data/backtest/college_efficiency/.

Usage:
    python scripts/backtest_college_shrinkage.py --league womens
    python scripts/backtest_college_shrinkage.py --league mens --fit 2024 --holdout 2025 --current 2026
"""

from __future__ import annotations

import argparse
import math
import pickle
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from evmax.agents.models._college_efficiency import (
    simulate_matchup_vectorized,
    smooth_confidence,
)
from evmax.agents.models.form_agent import FormModelAgent
from evmax.backtest.sources.espn_walkforward import _form_predict, _form_update
from scripts.backtest_ncaab_efficiency import POSS_CLIP, CACHE_ROOT, build_pit_state
from scripts.seed_ncaab_efficiency import LEAGUE_CONFIG, load_season_games

LIVE_K = 6.0
LIVE_SD = 10.5
MIN_GAMES = 4

# Live generic Elo constants (evmax/agents/models/elo_agent.py).
ELO_CFG = {"mens": (20.0, 70.0), "womens": (35.0, 80.0)}

LEAGUE_KS = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]
PRIOR_KS = [2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0]
PRIOR_RHOS = [0.5, 0.7, 0.85, 1.0]
STDEVS = [9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5]

GP_BUCKETS = [(4, 6), (7, 10), (11, 15), (16, 99)]


@dataclass
class Rec:
    season: int
    game_date: date
    home_won: bool
    margin: float              # realized home margin
    gp_h: int
    gp_a: int
    raw_h: Optional[dict]      # {"ortg","drtg","pace"} point-in-time, None if absent
    raw_a: Optional[dict]
    league: Optional[dict]     # current point-in-time league avgs
    hca: float
    prior_h: Optional[dict]    # prior-season final ratings, RELATIVE to prior league avg
    prior_a: Optional[dict]
    elo: Optional[float]       # live-config Elo P(home)
    form: Optional[float]


# ---------------------------------------------------------------------------
# Walk
# ---------------------------------------------------------------------------


def _prior_ratings(league: str, season: int) -> dict[str, dict]:
    """End-of-season adjusted ratings for `season`, relative to that season's league avg."""
    games = load_season_games(league, season, fetch_missing=False)
    if not games:
        return {}
    st = build_pit_state(games, cutoff=date(season + 1, 4, 16),
                         season_start=date(season, 11, 1))
    if st is None:
        return {}
    lg = st["league"]
    return {
        tid: {
            "ortg": t["ortg"] / lg["league_avg_ortg"],
            "drtg": t["drtg"] / lg["league_avg_drtg"],
            "pace": t["pace"] / lg["league_avg_pace"],
        }
        for tid, t in st["teams"].items()
    }


def run_walk(league: str, seasons: list[int], reseed_days: int = 7) -> list[Rec]:
    """Walk `seasons` in order. The first season only warms Elo/form (no prior for it)."""
    sector = LEAGUE_CONFIG[league]["sector"]
    k_elo, ha = ELO_CFG[league]
    ratings: dict[str, float] = {}
    form = FormModelAgent()
    form._state = {}
    recs: list[Rec] = []

    for i, season in enumerate(seasons):
        games = load_season_games(league, season, fetch_missing=False)
        record = i > 0
        prior = _prior_ratings(league, season - 1) if record else {}
        print(f"[{league} {season}] {len(games)} games, prior teams={len(prior)}"
              f"{'' if record else ' (warm-up only)'}", flush=True)
        season_start = date(season, 11, 1)
        pit: Optional[dict] = None
        last_seed: Optional[date] = None

        for g in games:
            gd = date.fromisoformat(g["date"])
            h, a = g["home"], g["away"]
            h_id, a_id = h["id"], a["id"]
            home_won = h["score"] > a["score"]

            if record:
                if last_seed is None or (gd - last_seed).days >= reseed_days:
                    pit = build_pit_state(games, cutoff=gd, season_start=season_start)
                    last_seed = gd
                th = pit["teams"].get(h_id) if pit else None
                ta = pit["teams"].get(a_id) if pit else None
                ph, pa = prior.get(h_id), prior.get(a_id)
                if (th or ph) and (ta or pa) and pit is not None:
                    elo_p = None
                    if h_id in ratings or a_id in ratings:
                        eh = ratings.get(h_id, 1500.0) + (0.0 if g["neutral"] else ha)
                        ea = ratings.get(a_id, 1500.0)
                        elo_p = 1.0 / (1.0 + 10 ** ((ea - eh) / 400.0))
                    recs.append(Rec(
                        season=season, game_date=gd, home_won=home_won,
                        margin=float(h["score"] - a["score"]),
                        gp_h=int(th["gp"]) if th else 0,
                        gp_a=int(ta["gp"]) if ta else 0,
                        raw_h={k: th[k] for k in ("ortg", "drtg", "pace", "tov_pct")} if th else None,
                        raw_a={k: ta[k] for k in ("ortg", "drtg", "pace", "tov_pct")} if ta else None,
                        league=dict(pit["league"]), hca=pit["hca_eff"],
                        prior_h=ph, prior_a=pa, elo=elo_p,
                        form=_form_predict(form, sector, h["display"].lower(),
                                           a["display"].lower(), gd),
                    ))

            # updates after prediction
            eh = ratings.get(h_id, 1500.0)
            ea = ratings.get(a_id, 1500.0)
            hadv = 0.0 if g["neutral"] else ha
            exp_h = 1.0 / (1.0 + 10 ** ((ea - (eh + hadv)) / 400.0))
            d = k_elo * ((1.0 if home_won else 0.0) - exp_h)
            ratings[h_id] = eh + d
            ratings[a_id] = ea - d
            _form_update(form, sector, h["display"].lower(), a["display"].lower(), home_won, gd)

    return recs


# ---------------------------------------------------------------------------
# Offline projection
# ---------------------------------------------------------------------------


def _target(lg: dict, prior: Optional[dict], rho: Optional[float]) -> dict:
    """Shrinkage target in absolute units: league avg, or the regressed prior."""
    base = {"ortg": lg["league_avg_ortg"], "drtg": lg["league_avg_drtg"],
            "pace": lg["league_avg_pace"]}
    if rho is None or prior is None:
        return base
    return {k: base[k] * (1.0 + rho * (prior[k] - 1.0)) for k in base}


def _shrunk(raw: Optional[dict], gp: int, target: dict, k: float) -> dict:
    if raw is None or gp <= 0:
        return dict(target)
    w = gp / (gp + k) if (gp + k) > 0 else 1.0
    return {key: w * raw[key] + (1.0 - w) * target[key] for key in target}


def shrunk_pair(r: Rec, k: float, rho: Optional[float]) -> tuple[dict, dict]:
    """Shrunk (ortg, drtg, pace) per side; tov_pct shrunk toward the league (as live)."""
    lg = r.league
    out = []
    for raw, gp, prior in ((r.raw_h, r.gp_h, r.prior_h), (r.raw_a, r.gp_a, r.prior_a)):
        s = _shrunk(raw, gp, _target(lg, prior, rho), k)
        tov = (raw or {}).get("tov_pct")
        lt = lg.get("league_avg_tov_pct", 0.17)
        if tov is not None and gp > 0:
            w = gp / (gp + k) if (gp + k) > 0 else 1.0
            s["tov_pct"] = w * tov + (1.0 - w) * lt
        else:
            s["tov_pct"] = lt
        out.append(s)
    return out[0], out[1]


def sim_prob(r: Rec, k: float, rho: Optional[float], league_key: str) -> float:
    sh, sa = shrunk_pair(r, k, rho)
    rng = np.random.default_rng(abs(hash((r.game_date, r.gp_h, r.gp_a, r.margin))) & 0xFFFFFFFF)
    res = simulate_matchup_vectorized(sh, sa, r.league, hca_eff=r.hca, n_sims=4000,
                                      rng=rng, poss_clip=POSS_CLIP[league_key])
    return res["prob_home"]


def margin(r: Rec, k: float, rho: Optional[float]) -> float:
    lg = r.league
    sh, sa = shrunk_pair(r, k, rho)
    lo, ld = lg["league_avg_ortg"], lg["league_avg_drtg"]
    pace = (sh["pace"] + sa["pace"]) / 2.0
    proj_h = (sh["ortg"] / lo) * (sa["drtg"] / ld) * lo * pace / 100.0
    proj_a = (sa["ortg"] / lo) * (sh["drtg"] / ld) * lo * pace / 100.0
    return proj_h - proj_a + r.hca * pace / 100.0


def _phi(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr
    return ndtr(x)


def probs(m: np.ndarray, sd: float) -> np.ndarray:
    return np.clip(_phi(m / sd), 0.02, 0.98)


def calib_slope(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic regression y ~ a + b*logit(p); returns (b, se_b)."""
    x = np.log(p / (1 - p))
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        eta = X @ beta
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    cov = np.linalg.inv(H)
    return float(beta[1]), float(math.sqrt(cov[1, 1]))


def margin_slope(pred: np.ndarray, actual: np.ndarray) -> float:
    return float((pred @ actual) / (pred @ pred))


def paired(pa: np.ndarray, pb: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Mean Brier diff (a - b) per 1000 and its z."""
    d = (pa - y) ** 2 - (pb - y) ** 2
    se = d.std(ddof=1) / math.sqrt(len(d))
    return 1000 * d.mean(), (d.mean() / se if se > 0 else 0.0)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def variants() -> list[tuple[str, float, Optional[float]]]:
    out = [(f"league k={k:g}", k, None) for k in LEAGUE_KS]
    out += [(f"prior k={k:g} rho={rho:g}", k, rho) for k in PRIOR_KS for rho in PRIOR_RHOS]
    return out


def pool(recs: list[Rec], season: int, min_gp: int = MIN_GAMES,
         max_gp: int = 999) -> list[Rec]:
    return [r for r in recs if r.season == season
            and min_gp <= min(r.gp_h, r.gp_a) <= max_gp
            and r.raw_h is not None and r.raw_a is not None]


def arrays(rs: list[Rec], k: float, rho: Optional[float]):
    m = np.array([margin(r, k, rho) for r in rs])
    y = np.array([1.0 if r.home_won else 0.0 for r in rs])
    act = np.array([r.margin for r in rs])
    return m, y, act


def blend(rs: list[Rec], p_eff: np.ndarray, p_sim: Optional[np.ndarray] = None) -> np.ndarray:
    """Approximate live blend: eff 0.60 + sim 0.20 (each x the confidence ramp),
    elo 0.10, form 0.10 (fixed confidences 0.7 / 0.6). Without p_sim the sim
    weight folds into efficiency.
    """
    out = np.empty(len(rs))
    for i, r in enumerate(rs):
        conf = smooth_confidence(min(r.gp_h, r.gp_a))
        if p_sim is None:
            parts = [(p_eff[i], 0.80 * conf)]
        else:
            parts = [(p_eff[i], 0.60 * conf), (p_sim[i], 0.20 * conf)]
        if r.elo is not None:
            parts.append((r.elo, 0.10 * 0.7))
        if r.form is not None:
            parts.append((r.form, 0.10 * 0.6))
        tw = sum(w for _, w in parts)
        out[i] = sum(p * w for p, w in parts) / tw
    return out


def report(name: str, rs: list[Rec], cfgs: list[tuple[str, float, Optional[float], float]],
           league_key: Optional[str] = None) -> None:
    if len(rs) < 30:
        print(f"\n{name}: n={len(rs)} (too few to score)")
        return
    print(f"\n{name}: n={len(rs)}")
    live = cfgs[0]
    m_live, y, act = arrays(rs, live[1], live[2])
    p_live = probs(m_live, live[3])
    b_live = blend(rs, p_live)
    print(f"  {'config':34s} {'Brier':>7s} {'Δ/1000':>7s} {'z':>6s} {'slope':>11s} "
          f"{'mslope':>6s} {'blendΔ':>7s} {'z':>6s}")
    for label, k, rho, sd in cfgs:
        m, _, _ = arrays(rs, k, rho)
        p = probs(m, sd)
        br = float(((p - y) ** 2).mean())
        d, z = paired(p, p_live, y)
        b, se = calib_slope(p, y)
        ms = margin_slope(m, act)
        bd, bz = paired(blend(rs, p), b_live, y)
        print(f"  {label:34s} {br:7.4f} {d:+7.2f} {z:+6.2f} {b:5.2f}±{se:4.2f} "
              f"{ms:6.2f} {bd:+7.2f} {bz:+6.2f}")
    if league_key is None:
        return
    # Possession sim (shares the shrunk inputs) + the full live-weight blend.
    print(f"  {'  with possession sim':34s} {'simBr':>7s} {'Δ/1000':>7s} {'z':>6s} {'slope':>11s} "
          f"{'':>6s} {'fullΔ':>7s} {'z':>6s}")
    s_live = np.array([sim_prob(r, live[1], live[2], league_key) for r in rs])
    f_live = blend(rs, p_live, s_live)
    for label, k, rho, sd in cfgs:
        m, _, _ = arrays(rs, k, rho)
        p = probs(m, sd)
        sp = s_live if (k, rho) == (live[1], live[2]) else np.array(
            [sim_prob(r, k, rho, league_key) for r in rs])
        sbr = float(((sp - y) ** 2).mean())
        d, z = paired(sp, s_live, y)
        b, se = calib_slope(np.clip(sp, 0.02, 0.98), y)
        fd, fz = paired(blend(rs, p, sp), f_live, y)
        print(f"  {label:34s} {sbr:7.4f} {d:+7.2f} {z:+6.2f} {b:5.2f}±{se:4.2f} "
              f"{'':6s} {fd:+7.2f} {fz:+6.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--league", choices=list(LEAGUE_CONFIG), default="womens")
    ap.add_argument("--fit", type=int, default=2024)
    ap.add_argument("--holdout", type=int, default=2025)
    ap.add_argument("--current", type=int, default=2026)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    seasons = [args.fit - 1, args.fit, args.holdout, args.current]
    cache = CACHE_ROOT / f"{args.league}_shrinkage_walk_{'_'.join(map(str, seasons))}.pkl"
    if cache.exists() and not args.refresh:
        recs: list[Rec] = pickle.loads(cache.read_bytes())
        print(f"[cache] {cache} ({len(recs)} games)")
    else:
        recs = run_walk(args.league, seasons)
        cache.write_bytes(pickle.dumps(recs))
        print(f"[cache] wrote {cache} ({len(recs)} games)")

    # ---- FIT: choose by Brier on gp>=4 -------------------------------------
    fit = pool(recs, args.fit)
    y_fit = np.array([1.0 if r.home_won else 0.0 for r in fit])
    rows = []
    for label, k, rho in variants():
        m = np.array([margin(r, k, rho) for r in fit])
        for sd in STDEVS:
            p = probs(m, sd)
            rows.append((float(((p - y_fit) ** 2).mean()), label, k, rho, sd))
    rows.sort()
    print(f"\nFIT {args.fit} (min gp >= {MIN_GAMES}, n={len(fit)}) — top 12 by Brier")
    for br, label, k, rho, sd in rows[:12]:
        print(f"  {br:.4f}  {label:26s} sd={sd}")
    live_row = next(r for r in rows if r[2] == LIVE_K and r[3] is None and r[4] == LIVE_SD)
    print(f"  live  {live_row[0]:.4f}  league k=6 sd=10.5")
    best_league = next(r for r in rows if r[3] is None)
    best_prior = next(r for r in rows if r[3] is not None)
    best_sd_live_k = min((r for r in rows if r[2] == LIVE_K and r[3] is None), key=lambda r: r[0])

    cfgs = [
        ("LIVE league k=6 sd=10.5", LIVE_K, None, LIVE_SD),
        (f"league k=6 sd={best_sd_live_k[4]} (sd only)", LIVE_K, None, best_sd_live_k[4]),
        (f"BEST {best_league[1]} sd={best_league[4]}", best_league[2], None, best_league[4]),
        (f"BEST {best_prior[1]} sd={best_prior[4]}", best_prior[2], best_prior[3], best_prior[4]),
    ]
    print("\nFrozen configs:", ", ".join(c[0] for c in cfgs[1:]))

    for season, tag in ((args.fit, "FIT"), (args.holdout, "HOLDOUT"), (args.current, "CURRENT")):
        report(f"{tag} {season} all gp>={MIN_GAMES}", pool(recs, season), cfgs, args.league)
        for lo, hi in GP_BUCKETS:
            report(f"{tag} {season} min gp {lo}-{hi}", pool(recs, season, lo, hi), cfgs)

    # Bonus coverage: games the live floor skips (min gp 1-3) priced by the prior variant
    for season in (args.holdout, args.current):
        rs = [r for r in recs if r.season == season and min(r.gp_h, r.gp_a) < MIN_GAMES]
        if rs:
            m, y, _ = arrays(rs, best_prior[2], best_prior[3])
            p = probs(m, best_prior[4])
            b, se = calib_slope(p, y)
            print(f"\nBONUS {season} min gp 0-3 (live floor skips): n={len(rs)} "
                  f"prior-variant Brier={float(((p - y) ** 2).mean()):.4f} slope={b:.2f}±{se:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
