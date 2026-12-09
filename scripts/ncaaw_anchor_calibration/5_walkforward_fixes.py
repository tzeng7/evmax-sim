import json, math, sys
from statistics import NormalDist
Phi = NormalDist().cdf
rows = [r for r in json.load(open(sys.argv[1])) if r.get("eff") is not None]
rows.sort(key=lambda r: r["day"])
def lg(p): p = min(max(p, 1e-4), 1 - 1e-4); return math.log(p / (1 - p))
def brier(ps, ys): return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps)
def platt(xs, ys):
    a = b = 0.0
    for _ in range(60):
        ga=gb=haa=hab=hbb=0.0
        for x, y in zip(xs, ys):
            p = 1/(1+math.exp(-(a+b*x))); w=p*(1-p); ga+=y-p; gb+=(y-p)*x; haa+=w; hab+=w*x; hbb+=w*x*x
        det=haa*hbb-hab*hab; a+=(hbb*ga-hab*gb)/det; b+=(haa*gb-hab*ga)/det
    return a, b
# Walk-forward: fit on games BEFORE each test day (min 150 games), score the day. Honest OOS.
days = sorted({r["day"] for r in rows})
def wf(feature, name):
    preds = []
    for d in days:
        tr = [r for r in rows if r["day"] < d]; te = [r for r in rows if r["day"] == d]
        if len(tr) < 150: continue
        a, b = platt([feature(r) for r in tr], [r["y"] for r in tr])
        for r in te: preds.append((r, 1/(1+math.exp(-(a+b*feature(r))))))
    return name, preds
cands = [
    wf(lambda r: lg(r["p"]), "logged blend, Platt"),
    wf(lambda r: lg(r["eff"]), "eff (k=6), Platt"),
] + [wf(lambda r, k=k: r[k], f"eff margin {k}, Platt") for k in ("m_k1", "m_k2", "m_k3", "m_k4", "eff_margin_noshrink")]
base_ids = None
print("Walk-forward (fit on earlier days only), scored on the same games:")
common = None
for name, preds in cands:
    ids = {r["eid"] for r, _ in preds}; common = ids if common is None else common & ids
for name, preds in [("raw logged blend", [(r, r["p"]) for r in rows])] + cands:
    P = [(r, p) for r, p in preds if r["eid"] in common]
    pk = [(r, p) for r, p in P if r["mkt"] is not None]
    d = [(p - r["y"])**2 - (r["mkt"] - r["y"])**2 for r, p in pk]
    m = sum(d)/len(d); sd = (sum((x-m)**2 for x in d)/(len(d)-1))**.5
    dog = [(1-p, 1-r["y"]) if p > .5 else (p, r["y"]) for r, p in P]
    print(f"  {name:32s} n={len(P)} Brier {brier([p for _,p in P],[r['y'] for r,_ in P]):.4f} | dog model {sum(a for a,_ in dog)/len(dog):.3f} won {sum(b for _,b in dog)/len(dog):.3f} | vs Kalshi n={len(pk)}: {1000*m:+.2f}/1000 z {m/(sd/len(d)**.5):+.2f}")
# Does a calibrated model add info over Kalshi?  y ~ logit(k) + c*(logit(model) - logit(k))
name, preds = cands[5]  # m_k2 ... choose the best later
for name, preds in cands:
    pk = [(r, p) for r, p in preds if r["mkt"] is not None and r["eid"] in common]
    xs = [lg(r["mkt"]) for r,_ in pk]; ds = [lg(p) - lg(r["mkt"]) for r, p in pk]; ys = [r["y"] for r,_ in pk]
    # 2-feature logistic with intercept fixed 0 via Newton
    w=[1.0,0.0]
    for _ in range(60):
        g=[0,0];H=[[0,0],[0,0]]
        for x,dd,y in zip(xs,ds,ys):
            p=1/(1+math.exp(-(w[0]*x+w[1]*dd))); v=p*(1-p); f=[x,dd]
            for i in range(2):
                g[i]+=(y-p)*f[i]
                for j in range(2): H[i][j]+=v*f[i]*f[j]
        det=H[0][0]*H[1][1]-H[0][1]**2
        w[0]+=(H[1][1]*g[0]-H[0][1]*g[1])/det; w[1]+=(H[0][0]*g[1]-H[0][1]*g[0])/det
    se=(H[0][0]/det)**.5
    print(f"  info over Kalshi [{name}]: coef on (model - kalshi) {w[1]:+.2f} (se {se:.2f})")
