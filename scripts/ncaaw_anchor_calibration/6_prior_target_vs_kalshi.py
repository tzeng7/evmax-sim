"""NCAAW anchor games: live vs prior-target shrinkage blend against the Kalshi mid (read-only).

Usage (repo root): python scripts/ncaaw_anchor_calibration/1_build_rows.py $T/rows.json
                   python scripts/backtest_college_shrinkage.py --league womens
                   python scripts/ncaaw_anchor_calibration/6_prior_target_vs_kalshi.py $T/rows.json
"""
import json, pickle, sys, glob, math
import numpy as np
sys.path.insert(0, "/Users/ktzeng/Projects/evmax")
from evmax.sectors.registry import get_handler
from scripts.backtest_college_shrinkage import margin, probs, sim_prob, blend, calib_slope, paired, Rec
norm = get_handler("ncaaw").normalize_team
recs = pickle.load(open("data/backtest/college_efficiency/womens_shrinkage_walk_2023_2024_2025_2026.pkl","rb"))
idx = {}
for r in recs:
    if r.season == 2026:
        idx.setdefault((r.game_date.isoformat(), r.margin), []).append(r)
games = {}
for f in glob.glob("data/backtest/college_efficiency/womens/2026/*.json"):
    for g in json.load(open(f))["games"]:
        h, a = g["home"], g["away"]
        if h.get("score") is None: continue
        games[(g["date"], frozenset((norm(h["location"]), norm(a["location"]))))] = (norm(h["location"]), float(h["score"]-a["score"]))
rows = [r for r in json.load(open(sys.argv[1])) if r["which"] == "first" and r["mkt"] is not None]
out = []
for row in rows:
    gk = games.get((row["day"], frozenset((row["a"], row["b"]))))
    if not gk: continue
    home, m = gk
    c = idx.get((row["day"], m), [])
    if len(c) != 1: continue
    r = c[0]
    if r.raw_h is None or r.raw_a is None or min(r.gp_h, r.gp_a) < 4: continue
    a_home = row["a"] == home
    out.append((row, r, a_home))
print("matched gp>=4 anchor games with kalshi:", len(out))
y = np.array([o[0]["y"] for o in out], float)
mkt = np.array([o[0]["mkt"] for o in out], float)
live_anchor = np.array([o[0]["p"] for o in out], float)
rs = [o[1] for o in out]
flip = np.array([1.0 if o[2] else 0.0 for o in out])
def to_a(p): return np.where(flip == 1, p, 1 - p)
res = {}
for name, k, rho, sd in [("live k=6 sd=10.5", 6.0, None, 10.5), ("prior k=2 rho=1 sd=13.5", 2.0, 1.0, 13.5)]:
    m = np.array([margin(r, k, rho) for r in rs]); pe = probs(m, sd)
    ps = np.array([sim_prob(r, k, rho, "womens") for r in rs])
    res[name] = to_a(blend(rs, pe, ps))
res["live anchor (archived)"] = live_anchor
mk = np.clip(mkt, .01, .99)
print(f"  {'':28s} Brier   vs Kalshi Δ/1000   z    slope")
print(f"  {'Kalshi mid':28s} {((mk-y)**2).mean():.4f}")
for n, p in res.items():
    p = np.clip(p, .02, .98)
    d, z = paired(p, mk, y); b, se = calib_slope(p, y)
    # incremental info over Kalshi: y ~ logit(mkt) + (logit(p)-logit(mkt))
    lm = np.log(mk/(1-mk)); lp = np.log(p/(1-p))
    X = np.column_stack([np.ones_like(lm), lm, lp - lm]); beta = np.zeros(3)
    for _ in range(50):
        mu = 1/(1+np.exp(-X@beta)); W = mu*(1-mu); H = X.T@(X*W[:,None]); beta += np.linalg.solve(H, X.T@(y-mu))
    se_g = math.sqrt(np.linalg.inv(H)[2,2])
    print(f"  {n:28s} {((p-y)**2).mean():.4f}  {d:+7.2f}  {z:+5.2f}  {b:.2f}±{se:.2f}  gap coef {beta[2]:+.2f}±{se_g:.2f}")
