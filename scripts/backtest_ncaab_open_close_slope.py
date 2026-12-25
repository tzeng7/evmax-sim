"""NCAAB open→close slope test: does the efficiency model predict line movement?

Question. The NCAAB blend sits ~0.2pp from Pinnacle, so the model cannot add
CLV through price. It can add CLV only if it knows where the line is GOING:
an early entry on the model's side of the opening line earns CLV when the
line moves toward the model before the close. The lens is the NCAAF v2 one:

    y = close_home_margin − open_home_margin       (points, + = toward home)
    x = model_home_margin − open_home_margin
    slope b of y on x   (b > 0 ⇒ the line moves toward the model)

Lines. ESPN competition-odds documents cached by scripts/build_line_history.py
(data/backtest/line_history/_cache/ncaab/odds/<event>.json). Each provider row
carries the home team's open and close point spread; the first non-live
provider with both is used. Market home margin = −home handicap.

Model. The production ncaab_efficiency margin (project_matchup, SHRINK_K=6,
estimated HCA applied on every game exactly as live, which has no neutral
flag) from a point-in-time opponent-adjusted state. Seeds are rebuilt every 7
days; a game uses the newest seed whose cutoff is at least LAG days before the
game date, so the model never sees results the opener did not. Both teams need
gp ≥ 4 (the live MIN_GAMES).

Pre-registered verdict (fixed before any result was read):
  CLV-SHAPED   pooled b > 0 with t ≥ 3 at LAG=2, b > 0 in every season, and
               b does not collapse at LAG=3 (b3 ≥ 0.5·b2).
  NO SIGNAL    otherwise.
  Standard errors are clustered by game date. The economic readout (mean
  signed move on the model side, by |x| bucket, in points and in cover-prob pp
  at σ=10.5) is context only and does not change the verdict.

Read-only: reads caches, writes nothing outside --out.

    uv run python scripts/backtest_ncaab_open_close_slope.py [--lags 1,2,3] [--seasons 2023,2024,2025]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from evmax.agents.models._college_efficiency import project_matchup
from evmax.agents.models.ncaab_efficiency_agent import MIN_GAMES, SCORE_STDEV, SHRINK_K
from scripts.backtest_ncaab_efficiency import build_pit_state
from scripts.seed_ncaab_efficiency import load_season_games

ODDS_DIR = _REPO_ROOT / "data" / "backtest" / "line_history" / "_cache" / "ncaab" / "odds"
RESEED_DAYS = 7
PTS_TO_PP = 100.0 * (1.0 / math.sqrt(2 * math.pi)) / SCORE_STDEV  # cover pp per point near a pick'em


# ---------------------------------------------------------------------------
# Lines
# ---------------------------------------------------------------------------


def _num(s) -> Optional[float]:
    if s is None or s == "":
        return None
    if isinstance(s, str):
        s = s.strip().lower()
        if s in ("pk", "even", "ev"):
            return 0.0
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def open_home_handicap(home: dict) -> Optional[float]:
    """Signed opening HOME handicap.

    ESPN's numeric ``pointSpread.value`` is unreliable: unsigned for some
    providers (Betfair, Caesars) and decimal ODDS for ESPN BET (4.75 = 15/4).
    The ``american`` display string carries the line; its sign is not always
    oriented to the home team, so the sign comes from ``open.favorite``.
    """
    op = home.get("open") or {}
    ps = op.get("pointSpread")
    if not isinstance(ps, dict):
        return None
    mag = _num(ps.get("american"))
    if mag is None:
        mag = _num(ps.get("alternateDisplayValue"))
    if mag is None:
        return None
    mag = abs(mag)
    fav = op.get("favorite")
    if mag == 0:
        return 0.0
    if fav is None:
        return None
    return -mag if fav else mag


def parse_open_close(doc: dict | None) -> Optional[tuple[float, float, str]]:
    """(open home handicap, close home handicap, provider) or None.

    Close = the item-level ``spread`` (signed home handicap; the field
    scripts/build_line_history.py uses). Skips live providers, rows missing
    either number, and placeholder lines (|line| > 45). Negative = home favored.
    """
    for item in (doc or {}).get("items") or []:
        name = str((item.get("provider") or {}).get("name") or "")
        if "live" in name.lower():
            continue
        o = open_home_handicap(item.get("homeTeamOdds") or {})
        c = _num(item.get("spread"))
        if o is None or c is None or abs(o) > 45 or abs(c) > 45:
            continue
        if c == 0 and item.get("overUnder") in (None, 0, 0.0):
            continue  # 0/0 placeholder, not a line
        return o, c, name
    return None


def load_lines(event_ids: set[str]) -> dict[str, tuple[float, float, str]]:
    out = {}
    for eid in event_ids:
        f = ODDS_DIR / f"{eid}.json"
        if not f.exists():
            continue
        try:
            got = parse_open_close(json.loads(f.read_text()))
        except json.JSONDecodeError:
            continue
        if got:
            out[eid] = got
    return out


# ---------------------------------------------------------------------------
# Point-in-time model margins
# ---------------------------------------------------------------------------


def model_margins(games: list[dict], season: int, lag: int) -> dict[str, dict]:
    """event_id -> {margin, margin_neutral_aware, neutral, date} for games both teams can price."""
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
        usable = [s for cut, s in seeds if cut <= gd - timedelta(days=lag)]
        if not usable:
            continue
        st = usable[-1]
        h = st["teams"].get(g["home"]["id"])
        a = st["teams"].get(g["away"]["id"])
        if not h or not a or h["gp"] < MIN_GAMES or a["gp"] < MIN_GAMES:
            continue
        proj = project_matchup(h, a, st["league"], hca_eff=st["hca_eff"],
                               score_stdev=SCORE_STDEV, shrink_k=SHRINK_K)
        hca_pts = st["hca_eff"] * proj["pace"] / 100.0
        out[g["event_id"]] = {
            "margin": proj["margin"],
            "margin_neutral_aware": proj["margin"] - (hca_pts if g["neutral"] else 0.0),
            "neutral": g["neutral"],
            "date": g["date"],
        }
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def clustered_ols(y: np.ndarray, X: np.ndarray, groups: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and cluster-robust (CR0, small-sample scaled) SEs."""
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    by: dict[str, list[int]] = defaultdict(list)
    for i, gk in enumerate(groups):
        by[gk].append(i)
    for idx in by.values():
        s = X[idx].T @ resid[idx]
        meat += np.outer(s, s)
    n, k, G = len(y), X.shape[1], len(by)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = scale * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.diag(V))


def slope_report(rows: list[dict], xkey: str) -> dict:
    y = np.array([r["y"] for r in rows])
    x = np.array([r[xkey] for r in rows])
    groups = [r["date"] for r in rows]
    b, se = clustered_ols(y, x[:, None], groups)                     # through origin
    X2 = np.column_stack([np.ones_like(x), x, np.array([r["open_home_margin"] for r in rows])])
    b2, se2 = clustered_ols(y, X2, groups)                           # + intercept + open control
    return {
        "n": len(rows), "dates": len(set(groups)),
        "b": float(b[0]), "t": float(b[0] / se[0]),
        "b_ctrl": float(b2[1]), "t_ctrl": float(b2[1] / se2[1]),
        "b_open": float(b2[2]), "t_open": float(b2[2] / se2[2]),
        "intercept": float(b2[0]),
    }


def economics(rows: list[dict], xkey: str) -> list[dict]:
    """Mean move toward the model's side by |x| bucket (the CLV of entering at the open)."""
    out = []
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 99)):
        sel = [r for r in rows if lo <= abs(r[xkey]) < hi]
        if not sel:
            continue
        mv = np.array([r["y"] * np.sign(r[xkey]) for r in sel])
        out.append({
            "bucket": f"{lo}-{hi if hi < 99 else '+'}", "n": len(sel),
            "move_pts": float(mv.mean()), "se_pts": float(mv.std(ddof=1) / math.sqrt(len(sel))) if len(sel) > 1 else float("nan"),
            "move_pp": float(mv.mean() * PTS_TO_PP),
            "moved_toward_pct": float(100 * np.mean(mv > 0)), "moved_away_pct": float(100 * np.mean(mv < 0)),
        })
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_rows(seasons: list[int], lag: int) -> list[dict]:
    rows = []
    for season in seasons:
        games = load_season_games("mens", season, fetch_missing=False)
        if not games:
            print(f"  ! no cached games for season {season}", file=sys.stderr)
            continue
        margins = model_margins(games, season, lag)
        lines = load_lines(set(margins))
        for eid, m in margins.items():
            ln = lines.get(eid)
            if not ln:
                continue
            o, c, prov = ln
            # Data-quality rule (fixed before any slope was read): a favorite
            # flip with both lines beyond 2 points is almost always a mis-signed
            # opener (+8.5 → −8.5). A mis-signed open inflates x and y together
            # and would fake a positive slope, so drop it.
            if o * c < 0 and abs(o) > 2 and abs(c) > 2:
                continue
            open_m, close_m = -o, -c
            rows.append({
                "season": season, "event_id": eid, "date": m["date"], "neutral": m["neutral"],
                "provider": prov, "open_home_margin": open_m,
                "y": close_m - open_m,
                "x": m["margin"] - open_m,
                "x_na": m["margin_neutral_aware"] - open_m,
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seasons", default="2023,2024,2025",
                    help="start-year labels (2025 = the 2025-26 season)")
    ap.add_argument("--lags", default="1,2,3", help="days between the model's state cutoff and the game")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON dump of the results")
    args = ap.parse_args()
    seasons = [int(s) for s in args.seasons.split(",")]
    lags = [int(s) for s in args.lags.split(",")]

    results: dict = {}
    for lag in lags:
        rows = build_rows(seasons, lag)
        moved = sum(1 for r in rows if r["y"] != 0)
        print(f"\n=== LAG={lag}d  games={len(rows)}  line moved in {moved} ({100*moved/max(len(rows),1):.0f}%)")
        res = {"pooled": slope_report(rows, "x"), "pooled_neutral_aware": slope_report(rows, "x_na"),
               "seasons": {}, "economics": economics(rows, "x")}
        p = res["pooled"]
        print(f"  pooled  b={p['b']:+.4f} t={p['t']:+.2f} | with intercept+open: b={p['b_ctrl']:+.4f} "
              f"t={p['t_ctrl']:+.2f}, open coef {p['b_open']:+.4f} (t {p['t_open']:+.2f})  n={p['n']} dates={p['dates']}")
        trimmed = [r for r in rows if abs(r["y"]) < 6]
        tr = slope_report(trimmed, "x")
        res["pooled_trimmed"] = tr
        print(f"  robustness, |move| < 6 pts only: b={tr['b']:+.4f} t={tr['t']:+.2f}  ctrl b={tr['b_ctrl']:+.4f} "
              f"t={tr['t_ctrl']:+.2f}  n={tr['n']}")
        for prov in sorted({r["provider"] for r in rows}):
            pr = [r for r in rows if r["provider"] == prov]
            if len(pr) >= 300:
                ps = slope_report(pr, "x")
                print(f"  provider {prov:30s} b={ps['b']:+.4f} t={ps['t']:+.2f}  n={ps['n']}")
        q = res["pooled_neutral_aware"]
        print(f"  neutral-aware margin  b={q['b']:+.4f} t={q['t']:+.2f}  ctrl b={q['b_ctrl']:+.4f} t={q['t_ctrl']:+.2f}")
        for s in seasons:
            sr = [r for r in rows if r["season"] == s]
            if len(sr) < 30:
                continue
            ss = slope_report(sr, "x")
            res["seasons"][s] = ss
            print(f"  season {s}-{(s+1)%100:02d}: b={ss['b']:+.4f} t={ss['t']:+.2f}  ctrl b={ss['b_ctrl']:+.4f} "
                  f"t={ss['t_ctrl']:+.2f}  n={ss['n']}")
        print(f"  move toward model side, by |model − open| (1 pt ≈ {PTS_TO_PP:.1f}pp cover prob):")
        for e in res["economics"]:
            print(f"    |x| {e['bucket']:>5}  n={e['n']:5d}  move {e['move_pts']:+.3f} pts "
                  f"(±{e['se_pts']:.3f}) ≈ {e['move_pp']:+.2f}pp  toward {e['moved_toward_pct']:.0f}% / away {e['moved_away_pct']:.0f}%")
        results[lag] = res

    if 2 in results:
        b2 = results[2]["pooled"]
        seas_ok = all(v["b"] > 0 for v in results[2]["seasons"].values()) and results[2]["seasons"]
        lag3_ok = 3 not in results or results[3]["pooled"]["b"] >= 0.5 * b2["b"]
        verdict = "CLV-SHAPED" if (b2["b"] > 0 and b2["t"] >= 3 and seas_ok and lag3_ok) else "NO SIGNAL"
        print(f"\nVERDICT (pre-registered, LAG=2): {verdict}")
        results["verdict"] = verdict
    if args.out:
        args.out.write_text(json.dumps(results, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
