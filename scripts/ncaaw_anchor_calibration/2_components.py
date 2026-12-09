"""Point-in-time per-component NCAAW probs from git-committed state (read-only)."""
import json, subprocess, sys, math
from datetime import datetime
from evmax.agents.models._college_efficiency import resolve_team, project_matchup
from evmax.agents.models import ncaaw_efficiency_agent as E
from evmax.agents.models.elo_agent import EloModelAgent

def versions(path):
    out = subprocess.run(["git", "log", "--format=%H %cI", "--since=2026-11-01", "--", path],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    vs = []
    for line in out:
        if line.strip():
            sha, ts = line.split()
            vs.append((datetime.fromisoformat(ts).date().isoformat(), sha))
    return sorted(vs)

def load(sha, path):
    return json.loads(subprocess.run(["git", "show", f"{sha}:{path}"], capture_output=True, text=True, check=True).stdout)

def pick(vs, day):  # latest version committed strictly before game day
    c = [v for v in vs if v[0] < day]
    return c[-1][1] if c else None

EP, LP = "data/models/ncaaw_efficiency_state.json", "data/models/elo_state.json"
ev, lv = versions(EP), versions(LP)
cache = {}
def get(sha, path):
    if (sha, path) not in cache: cache[(sha, path)] = load(sha, path)
    return cache[(sha, path)]

elo = EloModelAgent()
rows = [r for r in json.load(open(sys.argv[1])) if r["which"] == "first"]
out = []
for r in rows:
    day, a, b = r["day"], r["a"], r["b"]
    rec = dict(r)
    es = pick(ev, day)
    if es:
        st = get(es, EP); teams = st["teams"]
        sa, sb = resolve_team(teams, a, sector="ncaaw"), resolve_team(teams, b, sector="ncaaw")
        if sa and sb:
            rec["gp"] = min(sa.get("gp", 0), sb.get("gp", 0))
            league = {k: st.get(k) for k in ("league_avg_ortg", "league_avg_drtg", "league_avg_pace")}
            proj = project_matchup(sa, sb, league, hca_eff=st.get("hca_eff", E.HCA_EFF_FALLBACK),
                                   score_stdev=E.SCORE_STDEV, shrink_k=E.SHRINK_K)
            rec["eff_margin"] = proj["margin"]; rec["eff"] = proj["prob_home"]
            # no-shrink margin for comparison
            proj0 = project_matchup(sa, sb, league, hca_eff=st.get("hca_eff", E.HCA_EFF_FALLBACK),
                                    score_stdev=E.SCORE_STDEV, shrink_k=0.0)
            rec["eff_margin_noshrink"] = proj0["margin"]
            for k in (1.0, 2.0, 3.0, 4.0):
                rec[f"m_k{k:g}"] = project_matchup(sa, sb, league, hca_eff=st.get("hca_eff", E.HCA_EFF_FALLBACK),
                                                   score_stdev=E.SCORE_STDEV, shrink_k=k)["margin"]
    ls = pick(lv, day)
    if ls:
        elo._state = get(ls, LP)
        try:
            pa, _, _ = elo._win_probs("ncaaw", a, b, datetime.fromisoformat(day).date())
            rec["elo"] = pa
            rec["elo_n"] = min(elo._get_count("ncaaw", a), elo._get_count("ncaaw", b))
        except Exception as e:
            pass
    out.append(rec)
json.dump(out, open(sys.argv[2], "w"))
print("rows", len(out), "eff", sum("eff" in r for r in out), "elo", sum("elo" in r for r in out),
      "| eff versions", [v[0] for v in ev], "| elo versions", len(lv))
