"""Point-in-time NCAAW model-anchor calibration vs Kalshi on ALL games (read-only)."""
import json, sqlite3, glob, re, math, sys
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from evmax.sectors.registry import get_handler

H = get_handler("ncaaw")
norm = H.normalize_team
ET = timezone(timedelta(hours=-5))
A = sqlite3.connect("file:data/archive.db?mode=ro", uri=True)

# 1. ESPN results keyed by (date, frozenset(canonical teams)) -> winner canonical
res = {}
for f in glob.glob("data/backtest/college_efficiency/womens/*/*.json"):
    d = json.load(open(f))
    for g in d["games"]:
        h, a = g["home"], g["away"]
        if h.get("score") is None or a.get("score") is None or h["score"] == a["score"]:
            continue
        hn, an = norm(h["location"]), norm(a["location"])
        w = hn if h["score"] > a["score"] else an
        res[(g["date"], frozenset((hn, an)))] = (w, hn, g.get("neutral"))

# 2. model snapshots per event: first snapshot fetched on/before event day (ET)
snaps = defaultdict(list)
for fa, eid, la, lb, pa in A.execute(
        "select fetched_at,event_id,outcome_a_label,outcome_b_label,true_prob_a from archived_sharp_odds "
        "where sector='ncaaw' and book='evmax_model' and spread_line is null and total_line is null and true_prob_a is not null"):
    day = eid.split("::")[1]
    t = datetime.fromisoformat(fa)
    if t.astimezone(ET).date().isoformat() > day:
        continue
    snaps[eid].append((t, la, lb, pa))

# 3. Kalshi moneyline snapshots by (date, yes_team)
MON = dict(JAN=1,FEB=2,MAR=3,APR=4,MAY=5,JUN=6,JUL=7,AUG=8,SEP=9,OCT=10,NOV=11,DEC=12)
kal = defaultdict(list)
for fa, tk, yp, np_, yt in A.execute(
        "select fetched_at,ticker,yes_price,no_price,yes_team from archived_kalshi_markets "
        "where sector='ncaaw' and market_type='moneyline' and fetched_at>='2026-11-10'"):
    m = re.match(r"KXNCAAWBGAME-(\d\d)([A-Z]{3})(\d\d)", tk)
    if not m or yp is None or np_ is None:
        continue
    day = f"20{m.group(1)}-{MON[m.group(2)]:02d}-{m.group(3)}"
    bid = 1 - np_
    if yp >= 0.99 or bid <= 0.01 or yp - bid > 0.15:   # skip empty / very wide books
        continue
    kal[(day, norm(yt))].append((datetime.fromisoformat(fa), (yp + bid) / 2, yp))

def near(lst, t):
    best = min(lst, key=lambda x: abs((x[0] - t).total_seconds()), default=None)
    return best if best and abs((best[0] - t).total_seconds()) < 3 * 3600 else None

rows = []
for eid, ss in snaps.items():
    day = eid.split("::")[1]
    ss.sort()
    for which, (t, la, lb, pa) in (("first", ss[0]), ("last", ss[-1])):
        r = res.get((day, frozenset((la, lb))))
        if not r:
            continue
        w, home, neutral = r
        ka, kb = near(kal.get((day, la), []), t), near(kal.get((day, lb), []), t)
        if ka and kb:
            mkt = ka[1] / (ka[1] + kb[1])
        elif ka:
            mkt = ka[1]
        elif kb:
            mkt = 1 - kb[1]
        else:
            mkt = None
        rows.append(dict(eid=eid, which=which, day=day, t=t.isoformat(), a=la, b=lb, p=pa, mkt=mkt,
                         y=int(w == la), a_home=int(home == la), neutral=neutral,
                         ask_a=ka[2] if ka else None, ask_b=kb[2] if kb else None))
json.dump(rows, open(sys.argv[1], "w"), default=str)
first = [r for r in rows if r["which"] == "first"]
print("events with model snaps", len(snaps), "| resolved", len(first), "| with kalshi", sum(r["mkt"] is not None for r in first))
