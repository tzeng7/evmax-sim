import json, math, sys, glob
from evmax.sectors.registry import get_handler
norm = get_handler("ncaaw").normalize_team
rows = json.load(open(sys.argv[1]))
# actual margins (team a perspective)
marg = {}
for f in glob.glob("data/backtest/college_efficiency/womens/*/*.json"):
    for g in json.load(open(f))["games"]:
        h, a = g["home"], g["away"]
        if h.get("score") is None: continue
        marg[(g["date"], norm(h["location"]), norm(a["location"]))] = h["score"] - a["score"]
for r in rows:
    m = marg.get((r["day"], r["a"], r["b"]))
    if m is None:
        m2 = marg.get((r["day"], r["b"], r["a"])); m = -m2 if m2 is not None else None
    r["margin"] = m

def lg(p): p = min(max(p, 1e-4), 1 - 1e-4); return math.log(p / (1 - p))
def fit(xs, ys):
    """logistic y ~ a + b x, Newton; returns a, b, se_b"""
    a = b = 0.0
    for _ in range(60):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-(a + b * x)))
            ga += y - p; gb += (y - p) * x; w = p * (1 - p)
            haa += w; hab += w * x; hbb += w * x * x
        det = haa * hbb - hab * hab
        a += (hbb * ga - hab * gb) / det; b += (haa * gb - hab * ga) / det
    return a, b, (haa / det) ** .5
def brier(ps, ys): return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps)
def ols(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    res = [y - a - b * x for x, y in zip(xs, ys)]
    return a, b, (sum(e * e for e in res) / (n - 2)) ** .5, (sum(e*e for e in res)/(n-2)/sxx) ** .5

R = [r for r in rows if r.get("eff") is not None and r.get("elo") is not None]
Y = [r["y"] for r in R]
print(f"n={len(R)} games (all resolved, point-in-time state)\n")
print(f"{'prob':>14} {'Brier':>7} {'calib slope b':>14} {'(se)':>6}   b>1 = under-confident")
for k in ("p", "eff", "elo"):
    a, b, se = fit([lg(r[k]) for r in R], Y)
    print(f"{ {'p':'logged blend','eff':'efficiency','elo':'elo'}[k]:>14} {brier([r[k] for r in R], Y):7.4f} {b:14.2f} {se:6.2f}")
K = [r for r in R if r["mkt"] is not None]
a, b, se = fit([lg(r["mkt"]) for r in K], [r["y"] for r in K])
print(f"{'kalshi (n=%d)'%len(K):>14} {brier([r['mkt'] for r in K],[r['y'] for r in K]):7.4f} {b:14.2f} {se:6.2f}")
for k in ("p","eff","elo"):
    a, b, se = fit([lg(r[k]) for r in K], [r["y"] for r in K])
    print(f"{k+' same n':>14} {brier([r[k] for r in K],[r['y'] for r in K]):7.4f} {b:14.2f} {se:6.2f}")

M = [r for r in R if r["margin"] is not None]
a, b, s, seb = ols([r["eff_margin"] for r in M], [r["margin"] for r in M])
print(f"\nactual margin = {a:+.2f} + {b:.2f}*eff_margin (se {seb:.2f}), residual sd {s:.1f}  [model SCORE_STDEV 10.5], n={len(M)}")
a0, b0, s0, seb0 = ols([r["eff_margin_noshrink"] for r in M], [r["margin"] for r in M])
print(f"actual margin = {a0:+.2f} + {b0:.2f}*eff_margin_noshrink (se {seb0:.2f}), residual sd {s0:.1f}")
print("implied: correct prob = Phi(b*margin / s) ; model uses Phi(margin/10.5) -> effective scale factor %.2f" % (b * 10.5 / s))

print("\nBy min games played (efficiency state at game time)")
for lo, hi in ((0, 4), (4, 6), (6, 8), (8, 99)):
    s_ = [r for r in M if lo <= r.get("gp", 0) < hi]
    if len(s_) < 20: print(f"  gp {lo}-{hi}: n={len(s_)}"); continue
    a_, b_, sd_, se_ = ols([r["eff_margin"] for r in s_], [r["margin"] for r in s_])
    _, bl, sel = fit([lg(r["p"]) for r in s_], [r["y"] for r in s_])
    print(f"  gp {lo}-{hi}: n={len(s_):>3} margin slope {b_:.2f} (se {se_:.2f}) resid sd {sd_:.1f} | blend calib slope {bl:.2f} (se {sel:.2f})")

# reconstruct the blend: how much of the logged prob does elo vs eff explain?
a, b, s, _ = ols([r["eff"] for r in R], [r["p"] for r in R]); print(f"\nlogged blend vs eff: slope {b:.2f}, resid sd {s:.3f}")
corr = lambda x, y: (sum((a-sum(x)/len(x))*(c-sum(y)/len(y)) for a, c in zip(x, y)) / (len(x)*(sum((a-sum(x)/len(x))**2 for a in x)/len(x))**.5*(sum((c-sum(y)/len(y))**2 for c in y)/len(y))**.5))
print("corr(blend, eff) %.3f  corr(blend, elo) %.3f  corr(eff, elo) %.3f" % (corr([r['p'] for r in R],[r['eff'] for r in R]), corr([r['p'] for r in R],[r['elo'] for r in R]), corr([r['eff'] for r in R],[r['elo'] for r in R])))
