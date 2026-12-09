import json, math, sys, random
rows = json.load(open(sys.argv[1]))
first = [r for r in rows if r["which"] == "first"]
def brier(ps, ys): return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps)
def lg(p): p = min(max(p, 1e-4), 1 - 1e-4); return math.log(p / (1 - p))
def fold(r, key="p"):
    """Orient on the side the MODEL makes the underdog (p<=0.5)."""
    p = r[key]; y = r["y"]; m = r["mkt"]
    if r["p"] > 0.5:
        return dict(p=1 - r["p"], y=1 - y, m=None if m is None else 1 - m, home=1 - r["a_home"])
    return dict(p=r["p"], y=y, m=m, home=r["a_home"])

def calib(rs, title, edges=(0, .1, .2, .3, .4, .5)):
    print(f"\n{title}  n={len(rs)}")
    print(f"{'bucket':>10} {'n':>4} {'model':>6} {'won':>6} {'mkt':>6} {'model-won':>9}")
    for lo, hi in zip(edges, edges[1:]):
        b = [x for x in rs if lo <= x["p"] < hi or (hi == .5 and x["p"] == .5)]
        if not b: continue
        mk = [x["m"] for x in b if x["m"] is not None]
        mp = sum(x["p"] for x in b) / len(b); wr = sum(x["y"] for x in b) / len(b)
        print(f"{lo:.1f}-{hi:.1f} {len(b):>4} {mp:6.3f} {wr:6.3f} {(sum(mk)/len(mk) if mk else float('nan')):6.3f} {100*(mp-wr):+8.1f}pp")
    mp = sum(x["p"] for x in rs) / len(rs); wr = sum(x["y"] for x in rs) / len(rs)
    print(f"{'all dogs':>10} {len(rs):>4} {mp:6.3f} {wr:6.3f} {'':>6} {100*(mp-wr):+8.1f}pp")

F = [fold(r) for r in first]
calib(F, "ALL resolved games: model's underdog, model prob vs realized")
print("Brier model (all, n=%d): %.4f" % (len(first), brier([r["p"] for r in first], [r["y"] for r in first])))

K = [r for r in first if r["mkt"] is not None]
FK = [fold(r) for r in K]
calib(FK, "Games with a Kalshi price")
bm = brier([r["p"] for r in K], [r["y"] for r in K]); bk = brier([r["mkt"] for r in K], [r["y"] for r in K])
# game-level paired diff + bootstrap
d = [(r["p"] - r["y"]) ** 2 - (r["mkt"] - r["y"]) ** 2 for r in K]
mean = sum(d) / len(d); sd = (sum((x - mean) ** 2 for x in d) / (len(d) - 1)) ** .5
print(f"Brier model {bm:.4f} vs Kalshi {bk:.4f}  diff {1000*mean:+.2f}/1000  z {mean/(sd/len(d)**.5):+.2f}  n={len(K)}")

# logistic regression y ~ a + b1*logit(mkt) + b2*(logit(model)-logit(mkt)) via Newton
X = [[1, lg(r["mkt"]), lg(r["p"]) - lg(r["mkt"])] for r in K]; Y = [r["y"] for r in K]
w = [0, 1, 0]
for _ in range(50):
    g = [0] * 3; Hm = [[0] * 3 for _ in range(3)]
    for x, y in zip(X, Y):
        p = 1 / (1 + math.exp(-sum(wi * xi for wi, xi in zip(w, x))))
        for i in range(3):
            g[i] += (y - p) * x[i]
            for j in range(3): Hm[i][j] += p * (1 - p) * x[i] * x[j]
    # solve Hm * step = g
    import copy
    M = [row[:] + [gi] for row, gi in zip(Hm, g)]
    for i in range(3):
        piv = M[i][i]
        for j in range(i, 4): M[i][j] /= piv
        for k in range(3):
            if k != i:
                f = M[k][i]
                for j in range(i, 4): M[k][j] -= f * M[i][j]
    step = [M[i][3] for i in range(3)]
    w = [wi + si for wi, si in zip(w, step)]
inv = M  # not used
# SEs from inverse Hessian
import itertools
def inv3(m):
    a=m; det=(a[0][0]*(a[1][1]*a[2][2]-a[1][2]*a[2][1])-a[0][1]*(a[1][0]*a[2][2]-a[1][2]*a[2][0])+a[0][2]*(a[1][0]*a[2][1]-a[1][1]*a[2][0]))
    c=[[ (a[(j+1)%3][(i+1)%3]*a[(j+2)%3][(i+2)%3]-a[(j+1)%3][(i+2)%3]*a[(j+2)%3][(i+1)%3])/det for j in range(3)] for i in range(3)]
    return c
se = [inv3(Hm)[i][i] ** .5 for i in range(3)]
print(f"logit(y) = {w[0]:+.2f} + {w[1]:.2f}*logit(kalshi) + {w[2]:+.2f}*(logit(model)-logit(kalshi))   se: {se[0]:.2f} {se[1]:.2f} {se[2]:.2f}")
print("  (coef on model-minus-market: 1 = model adds full info, 0 = none, <0 = disagreement points the wrong way)")

# disagreement buckets: model minus market on the model's underdog
print("\nModel's underdog, by (model - Kalshi) disagreement")
for lo, hi in ((-1, -.05), (-.05, 0), (0, .05), (.05, .10), (.10, 1)):
    b = [x for x in FK if lo <= x["p"] - x["m"] < hi]
    if not b: continue
    print(f"  {lo:+.2f}..{hi:+.2f}: n={len(b):>3} model {sum(x['p'] for x in b)/len(b):.3f}  kalshi {sum(x['m'] for x in b)/len(b):.3f}  won {sum(x['y'] for x in b)/len(b):.3f}")

# early vs late
for lab, f in (("Nov 17-24", lambda r: r["day"] <= "2026-11-24"), ("Nov 25-Dec 1", lambda r: "2026-11-25" <= r["day"] <= "2026-12-01"), ("Dec 2+", lambda r: r["day"] >= "2026-12-02")):
    s = [r for r in first if f(r)]
    sk = [r for r in s if r["mkt"] is not None]
    fs = [fold(r) for r in s]
    if not s: continue
    msg = f"{lab:>13}: n={len(s):>3} brier {brier([r['p'] for r in s],[r['y'] for r in s]):.4f}  dog model {sum(x['p'] for x in fs)/len(fs):.3f} won {sum(x['y'] for x in fs)/len(fs):.3f}"
    if sk:
        msg += f" | w/ Kalshi n={len(sk)} model {brier([r['p'] for r in sk],[r['y'] for r in sk]):.4f} kalshi {brier([r['mkt'] for r in sk],[r['y'] for r in sk]):.4f}"
    print(msg)
# home/away of model's dog
for h in (1, 0):
    b = [x for x in F if x["home"] == h]
    print(f"model dog is {'HOME' if h else 'AWAY'}: n={len(b)} model {sum(x['p'] for x in b)/len(b):.3f} won {sum(x['y'] for x in b)/len(b):.3f}")
