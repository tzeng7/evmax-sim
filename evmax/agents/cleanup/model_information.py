"""Model-information report: does a model's disagreement with Pinnacle help?

The question (2026-12-11). Pinnacle is the better forecaster overall, so the
blend leans on it. A model can still add value if PART of its disagreement
with Pinnacle is information Pinnacle does not have yet. Two tests measure
that part, per sector and per model, on the SAME games:

1. Outcome test. Logistic regression of the result on Pinnacle's price with
   the model's disagreement as the only free term::

       logit P(a wins) = logit(p_ref) + b · (logit(p_model) − logit(p_ref))

   ``b`` is the model's weight in logit space: the blend that uses it is
   ``logit(p*) = (1 − b)·logit(p_ref) + b·logit(p_model)``. ``b = 0`` means
   the disagreement is noise; ``b > 0`` means the model knows something the
   reference price does not. Fitted against two references: Pinnacle at the
   forecast moment (``ref``) and Pinnacle's last pre-start price (``close``).

2. Line-move test. Least squares through the origin of Pinnacle's move after
   the forecast on the same disagreement::

       logit(p_close) − logit(p_ref) = a · (logit(p_model) − logit(p_ref))

   ``a > 0`` means Pinnacle later moves toward the model, so an entry made at
   the forecast moment on the model's side beats the close (CLV-shaped).

Out of sample: games are split into contiguous date blocks; ``b`` is fitted on
every earlier block and scored on the next (forward chaining), so the Brier
gain of the b-weighted blend over Pinnacle is never measured on the games it
was fitted on. Every standard error is clustered by game date.

Pre-registered verdicts (fixed before any result was read):

* outcome: INFORMATION when b > 0 with t ≥ 2 AND the out-of-sample Brier
  change is negative with z ≤ −1.64; HARMFUL when b < 0 with t ≤ −2;
  UNDERPOWERED under ``MIN_GAMES`` games with an outcome; else NO_INFORMATION.
* line move: CLV_SHAPED when a > 0 with t ≥ 3 (the NCAAB open→close
  threshold); AGAINST when a < 0 with t ≤ −3; UNDERPOWERED under
  ``MIN_GAMES``; else NO_SIGNAL.
* recommended model weight = b clipped to [0, 1] when the outcome verdict is
  INFORMATION, else 0 (Pinnacle alone).

Sources. ``load_live_forecasts`` reads ``archived_model_forecasts`` (the scan
archives the models' own probability per game from 2026-12-11), paired with
the SAME session's Pinnacle price as the reference. ``load_harness_forecasts``
reads a walk-forward dump (date, home, away, p_home, home_won) and uses
Pinnacle's opener as the reference. Everything here is read-only.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

MIN_GAMES = 100
OUTCOME_T_MIN = 2.0
OOS_Z_MAX = -1.64
LINE_T_MIN = 3.0
OOS_BLOCKS = 5
_EPS = 1e-4


@dataclass(frozen=True)
class GameObs:
    """One game, oriented on Pinnacle's outcome a."""

    sector: str
    event_id: str
    game_date: str                  # YYYY-MM-DD, the clustering + ordering key
    model_prob: float               # models' P(a)
    ref_prob: float                 # Pinnacle P(a) at the forecast moment
    close_prob: Optional[float]     # Pinnacle P(a), last pre-start snapshot
    outcome: Optional[int] = None   # 1 = outcome a happened


@dataclass
class OutcomeFit:
    n_games: int
    b: Optional[float]
    se: Optional[float]
    t: Optional[float]


@dataclass
class OosResult:
    n_games: int
    brier_delta_per_1000: Optional[float]   # b-blend minus reference; < 0 = better
    z: Optional[float]
    mean_b: Optional[float]


@dataclass
class LineMoveFit:
    n_games: int
    a: Optional[float]
    se: Optional[float]
    t: Optional[float]
    mean_abs_disagreement_pp: Optional[float]


@dataclass
class SectorReport:
    sector: str
    model: str
    source: str
    n_games: int
    n_with_outcome: int
    n_with_close: int
    outcome_vs_ref: OutcomeFit
    outcome_vs_close: OutcomeFit
    oos_vs_ref: OosResult
    line_move: LineMoveFit
    outcome_verdict: str
    line_verdict: str
    recommended_model_weight: float
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


# ── math ─────────────────────────────────────────────────────────────────────

def logit(p: float) -> float:
    p = min(max(float(p), _EPS), 1.0 - _EPS)
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def disagreement(o: GameObs) -> float:
    return logit(o.model_prob) - logit(o.ref_prob)


def fit_outcome_coef(
    rows: list[tuple[float, float, int, str]],
    iters: int = 50,
) -> OutcomeFit:
    """Fit b in ``logit P(y) = offset + b·d``; rows are (offset, d, y, cluster).

    Newton-Raphson on the single parameter; the standard error is the
    cluster-robust sandwich (clusters = game dates).
    """
    n = len(rows)
    if n == 0 or all(abs(d) < 1e-12 for _, d, _, _ in rows):
        return OutcomeFit(n, None, None, None)
    b = 0.0
    for _ in range(iters):
        score = info = 0.0
        for off, d, y, _ in rows:
            p = sigmoid(off + b * d)
            score += d * (y - p)
            info += d * d * p * (1.0 - p)
        if info <= 1e-12:
            return OutcomeFit(n, None, None, None)
        step = score / info
        b += max(min(step, 5.0), -5.0)
        if abs(step) < 1e-10:
            break
    info = 0.0
    by_cluster: dict[str, float] = defaultdict(float)
    for off, d, y, c in rows:
        p = sigmoid(off + b * d)
        info += d * d * p * (1.0 - p)
        by_cluster[c] += d * (y - p)
    meat = sum(v * v for v in by_cluster.values())
    if info <= 1e-12 or len(by_cluster) < 2:
        return OutcomeFit(n, b, None, None)
    g = len(by_cluster)
    se = math.sqrt(meat * g / (g - 1)) / info
    return OutcomeFit(n, b, se, b / se if se > 0 else None)


def _date_blocks(dates: list[str], k: int) -> list[list[str]]:
    uniq = sorted(set(dates))
    if len(uniq) < k:
        return [[d] for d in uniq]
    size = len(uniq) / k
    return [uniq[int(i * size):int((i + 1) * size)] for i in range(k)]


def oos_brier(obs: list[GameObs], k: int = OOS_BLOCKS) -> OosResult:
    """Forward-chained out-of-sample Brier change of the b-blend vs ``ref``.

    Block 1 only trains. Each later block is scored with b fitted on all
    earlier blocks. z is clustered by game date.
    """
    scored = [o for o in obs if o.outcome is not None]
    if not scored:
        return OosResult(0, None, None, None)
    blocks = _date_blocks([o.game_date for o in scored], k)
    deltas_by_date: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    n = 0
    bs: list[float] = []
    for i in range(1, len(blocks)):
        train_dates = {d for blk in blocks[:i] for d in blk}
        test_dates = set(blocks[i])
        train = [(logit(o.ref_prob), disagreement(o), o.outcome, o.game_date)
                 for o in scored if o.game_date in train_dates]
        fit = fit_outcome_coef(train)
        if fit.b is None:
            continue
        bs.append(fit.b)
        for o in scored:
            if o.game_date not in test_dates:
                continue
            p_star = sigmoid(logit(o.ref_prob) + fit.b * disagreement(o))
            deltas_by_date[o.game_date] += (p_star - o.outcome) ** 2 - (o.ref_prob - o.outcome) ** 2
            counts[o.game_date] += 1
            n += 1
    if n == 0:
        return OosResult(0, None, None, None)
    mean = sum(deltas_by_date.values()) / n
    mean_b = sum(bs) / len(bs)
    g = len(deltas_by_date)
    if g < 2:
        return OosResult(n, mean * 1000, None, mean_b)
    # Cluster-robust SE of a mean: per date, (sum of deltas - n_date * mean)^2.
    var = sum((deltas_by_date[d] - counts[d] * mean) ** 2 for d in deltas_by_date)
    se = math.sqrt(var * g / (g - 1)) / n
    z = mean / se if se > 0 else None
    return OosResult(n, mean * 1000, z, mean_b)


def fit_line_move(obs: list[GameObs]) -> LineMoveFit:
    """Slope (through the origin) of Pinnacle's later move on the disagreement."""
    rows = [(disagreement(o), logit(o.close_prob) - logit(o.ref_prob), o.game_date)
            for o in obs if o.close_prob is not None]
    n = len(rows)
    if n == 0:
        return LineMoveFit(0, None, None, None, None)
    mad = sum(abs(o.model_prob - o.ref_prob) for o in obs if o.close_prob is not None) / n * 100
    sxx = sum(x * x for x, _, _ in rows)
    if sxx <= 1e-12:
        return LineMoveFit(n, None, None, None, mad)
    a = sum(x * y for x, y, _ in rows) / sxx
    by_cluster: dict[str, float] = defaultdict(float)
    for x, y, c in rows:
        by_cluster[c] += x * (y - a * x)
    g = len(by_cluster)
    if g < 2:
        return LineMoveFit(n, a, None, None, mad)
    se = math.sqrt(sum(v * v for v in by_cluster.values()) * g / (g - 1)) / sxx
    return LineMoveFit(n, a, se, a / se if se > 0 else None, mad)


def outcome_verdict(n_outcomes: int, fit: OutcomeFit, oos: OosResult) -> str:
    if n_outcomes < MIN_GAMES or fit.b is None or fit.t is None:
        return "UNDERPOWERED"
    if fit.b < 0 and fit.t <= -OUTCOME_T_MIN:
        return "HARMFUL"
    if (fit.b > 0 and fit.t >= OUTCOME_T_MIN and oos.brier_delta_per_1000 is not None
            and oos.brier_delta_per_1000 < 0 and oos.z is not None and oos.z <= OOS_Z_MAX):
        return "INFORMATION"
    return "NO_INFORMATION"


def line_verdict(fit: LineMoveFit) -> str:
    if fit.n_games < MIN_GAMES or fit.a is None or fit.t is None:
        return "UNDERPOWERED"
    if fit.a > 0 and fit.t >= LINE_T_MIN:
        return "CLV_SHAPED"
    if fit.a < 0 and fit.t <= -LINE_T_MIN:
        return "AGAINST"
    return "NO_SIGNAL"


def build_report(obs: list[GameObs], sector: str, model: str, source: str) -> SectorReport:
    with_out = [o for o in obs if o.outcome is not None]
    fit_ref = fit_outcome_coef(
        [(logit(o.ref_prob), disagreement(o), o.outcome, o.game_date) for o in with_out])
    close_rows = [o for o in with_out if o.close_prob is not None]
    fit_close = fit_outcome_coef(
        [(logit(o.close_prob), logit(o.model_prob) - logit(o.close_prob), o.outcome, o.game_date)
         for o in close_rows])
    oos = oos_brier(obs)
    lm = fit_line_move(obs)
    ov = outcome_verdict(len(with_out), fit_ref, oos)
    lv = line_verdict(lm)
    weight = min(max(fit_ref.b or 0.0, 0.0), 1.0) if ov == "INFORMATION" else 0.0
    return SectorReport(
        sector=sector, model=model, source=source,
        n_games=len(obs), n_with_outcome=len(with_out),
        n_with_close=sum(1 for o in obs if o.close_prob is not None),
        outcome_vs_ref=fit_ref, outcome_vs_close=fit_close, oos_vs_ref=oos,
        line_move=lm, outcome_verdict=ov, line_verdict=lv,
        recommended_model_weight=round(weight, 3),
    )


# ── Pinnacle archive ─────────────────────────────────────────────────────────

def _parse_ts(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        from datetime import timezone
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


@dataclass
class PinnacleGame:
    event_id: str
    game_date: str
    team_a: str          # slug team (event id), space-separated
    team_b: str
    label_a: str
    label_b: str
    start: Optional[datetime]
    snaps: list[tuple[datetime, float]]   # (fetched_at, P(a)) pre-start, sorted

    @property
    def opener(self) -> Optional[float]:
        return self.snaps[0][1] if self.snaps else None

    @property
    def close(self) -> Optional[float]:
        return self.snaps[-1][1] if self.snaps else None

    def at(self, t: datetime) -> Optional[float]:
        """Pinnacle's P(a) at time ``t`` (last snapshot at or before t)."""
        best = None
        for ts, p in self.snaps:
            if ts <= t:
                best = p
            else:
                break
        return best


def _event_parts(event_id: str) -> Optional[tuple[str, str, str]]:
    parts = event_id.split("::")
    if len(parts) != 3 or "_vs_" not in parts[2]:
        return None
    a, b = parts[2].split("_vs_", 1)
    return parts[1], a.replace("_", " "), b.replace("_", " ")


def load_pinnacle_games(
    conn: sqlite3.Connection, sector: str, since: str, until: Optional[str] = None,
) -> dict[str, PinnacleGame]:
    """Every Pinnacle game-level (moneyline-style) event in the window.

    Only snapshots fetched before the Pinnacle start time are kept, so the
    opener is the first pre-start price and the close the last one.
    """
    sql = (
        "SELECT event_id, fetched_at, event_date, outcome_a_label, outcome_b_label, true_prob_a "
        "FROM archived_sharp_odds WHERE sector = ? AND book = 'pinnacle' "
        "AND spread_line IS NULL AND total_line IS NULL AND prop_player_name IS NULL "
        "AND true_prob_a > 0 AND true_prob_a < 1 AND event_id >= ? AND event_id < ?"
    )
    lo = f"{sector}::{since}"
    hi = f"{sector}::{until}~" if until else f"{sector}::~"
    games: dict[str, PinnacleGame] = {}
    for eid, fetched, start, la, lb, pa in conn.execute(sql, (sector, lo, hi)):
        parts = _event_parts(eid)
        if parts is None:
            continue
        g = games.get(eid)
        if g is None:
            g = games[eid] = PinnacleGame(
                eid, parts[0], parts[1], parts[2], la or "", lb or "", _parse_ts(start), [])
        ts = _parse_ts(fetched)
        if ts is None or (g.start is not None and ts >= g.start):
            continue
        g.snaps.append((ts, float(pa)))
    for g in games.values():
        g.snaps.sort(key=lambda x: x[0])
    return {k: g for k, g in games.items() if g.snaps}


# ── sources ──────────────────────────────────────────────────────────────────

def load_live_forecasts(
    conn: sqlite3.Connection,
    sector: str,
    since: str,
    until: Optional[str] = None,
    model: str = "blend",
    at: str = "first",
) -> list[tuple[PinnacleGame, float, float, datetime]]:
    """Archived scan forecasts → (game, model P(a), ref P(a), forecast time).

    One forecast per game: the first (``at='first'``) or last pre-start scan.
    The reference is the Pinnacle price the SAME scan saw. ``model='blend'``
    reads the models' combined probability; any other name reads that model
    from ``per_model``.
    """
    games = load_pinnacle_games(conn, sector, since, until)
    sql = (
        "SELECT event_id, fetched_at, sharp_prob_a, model_prob_a, per_model "
        "FROM archived_model_forecasts WHERE sector = ? AND book = 'pinnacle' "
        "AND event_id >= ? AND event_id < ? ORDER BY fetched_at"
    )
    lo = f"{sector}::{since}"
    hi = f"{sector}::{until}~" if until else f"{sector}::~"
    chosen: dict[str, tuple[datetime, float, float]] = {}
    for eid, fetched, sharp_a, model_a, per_model in conn.execute(sql, (sector, lo, hi)):
        g = games.get(eid)
        ts = _parse_ts(fetched)
        if g is None or ts is None or sharp_a is None:
            continue
        if g.start is not None and ts >= g.start:
            continue
        if model == "blend":
            p = model_a
        else:
            try:
                p = (json.loads(per_model) or {}).get(model, [None])[0] if per_model else None
            except (ValueError, TypeError):
                p = None
        if p is None:
            continue
        if at == "first" and eid in chosen:
            continue
        chosen[eid] = (ts, float(p), float(sharp_a))
    return [(games[eid], p, ref, ts) for eid, (ts, p, ref) in chosen.items()]


def _normalizer(sector: str):
    try:
        from evmax.matching.normalizer import NameNormalizer
        return NameNormalizer(sector)
    except Exception:  # noqa: BLE001
        return None


def _norm(name: str, normalizer) -> str:
    s = (name or "").strip().lower()
    if normalizer is not None:
        try:
            s = normalizer.normalize(s)
        except Exception:  # noqa: BLE001
            pass
    return s.replace("_", " ").strip()


def match_harness_records(
    records: Iterable[dict],
    games: dict[str, PinnacleGame],
    sector: str,
) -> tuple[list[GameObs], int]:
    """Join walk-forward records to Pinnacle games; reference = Pinnacle opener.

    A record needs ``date``, ``home``, ``away``, ``p_home`` and optionally
    ``home_won``. The team pair must equal the event's two slug teams after
    the sector's alias normalizer. Same date first; a ±1-day candidate is
    used only when exactly one exists. Returns (observations, unmatched).
    """
    normalizer = _normalizer(sector)
    by_date: dict[str, list[PinnacleGame]] = defaultdict(list)
    for g in games.values():
        by_date[g.game_date].append(g)
    out: list[GameObs] = []
    unmatched = 0
    for r in records:
        if r.get("p_home") is None:
            continue
        home = _norm(r["home"], normalizer)
        away = _norm(r["away"], normalizer)
        d0 = date.fromisoformat(str(r["date"])[:10])
        found: Optional[PinnacleGame] = None
        for delta in (0, 1, -1):
            cands = [g for g in by_date.get((d0 + timedelta(days=delta)).isoformat(), [])
                     if {_norm(g.team_a, normalizer), _norm(g.team_b, normalizer)} == {home, away}]
            if len(cands) == 1:
                found = cands[0]
                break
            if len(cands) > 1:
                break
        if found is None:
            unmatched += 1
            continue
        home_is_a = _norm(found.team_a, normalizer) == home
        p_a = float(r["p_home"]) if home_is_a else 1.0 - float(r["p_home"])
        won = r.get("home_won")
        y = None if won is None else (int(won) if home_is_a else 1 - int(won))
        out.append(GameObs(sector, found.event_id, found.game_date, p_a,
                           found.opener, found.close, y))
    return out, unmatched


def nba_stack_records(path: Path, model: str = "live_full") -> list[dict]:
    """Records from a ``scripts/backtest_nba_stack.py`` results JSON.

    ``model`` is a per-model key (elo, efficiency, …) or a blend key
    (live_full, live_no_stack, generic). Regular-season games only.
    """
    data = json.loads(Path(path).read_text())
    out = []
    for r in data:
        if not r.get("regular_season", True):
            continue
        p = (r.get("blends") or {}).get(model)
        if p is None:
            p = (r.get("probs") or {}).get(model)
        out.append({"date": r["date"], "home": r["home"], "away": r["away"],
                    "p_home": p, "home_won": r.get("home_won")})
    return out


# Live NFL ensemble weights (ensemble_agent.SECTOR_WEIGHT_OVERRIDES["nfl"]);
# qb_elo uses the depth-chart starter, as the live scan does.
NFL_BLEND_WEIGHTS = {"nfl_efficiency": 0.25, "nfl_qb_elo_depth": 0.25, "elo": 0.20, "form": 0.30}


def nfl_efficiency_records(path: Path, model: str = "blend") -> list[dict]:
    """Records from ``scripts/backtest_nfl_efficiency.py --dump-preds``.

    ``model`` is a column (elo, form, nfl_efficiency, nfl_qb_elo,
    nfl_qb_elo_depth) or ``blend``: the live NFL weights over the models that
    fired, renormalized (fixed weights; production also scales by each
    model's confidence, so this is an approximation of the live model side).
    """
    data = json.loads(Path(path).read_text())
    out = []
    for r in data:
        if model == "blend":
            parts = [(w, r.get(k)) for k, w in NFL_BLEND_WEIGHTS.items() if r.get(k) is not None]
            tw = sum(w for w, _ in parts)
            p = sum(w * v for w, v in parts) / tw if tw > 0 else None
        else:
            p = r.get(model)
        out.append({"date": r["game_date"], "home": r["home"], "away": r["away"],
                    "p_home": p, "home_won": None if r.get("home_won") is None else int(r["home_won"])})
    return out


def live_observations(
    forecasts: list[tuple[PinnacleGame, float, float, datetime]],
    outcomes: dict[str, int],
    sector: str,
) -> list[GameObs]:
    return [
        GameObs(sector, g.event_id, g.game_date, p, ref, g.close, outcomes.get(g.event_id))
        for g, p, ref, _ in forecasts
    ]


# ── outcomes for live forecasts (ESPN, production resolver rules) ────────────

def resolve_outcomes_espn(
    sector: str,
    games: list[PinnacleGame],
    cache_path: Optional[Path] = None,
) -> dict[str, int]:
    """P(a)-oriented outcomes for finished games via the production resolver.

    Uses ``resolver.fetch_completed_scores`` + ``resolver._match_espn`` (the
    strict slug→ESPN bijection), so an ambiguous game stays unresolved.
    Results are cached in ``cache_path`` (JSON) so reruns need no network.
    Sectors without ESPN coverage return {}.
    """
    import asyncio

    from evmax.agents.cleanup import resolver

    cache: dict[str, int] = {}
    if cache_path is not None and cache_path.exists():
        try:
            cache = {k: int(v) for k, v in json.loads(cache_path.read_text()).items()}
        except (ValueError, TypeError):
            cache = {}
    today = date.today().isoformat()
    todo = [g for g in games if g.event_id not in cache and g.game_date < today]
    if todo:
        dates = sorted({g.game_date for g in todo})

        async def _scores() -> dict[str, list[dict]]:
            shared: dict = {}
            out: dict[str, list[dict]] = {}
            for d in dates:
                rows: list[dict] = []
                for dd in (d, (date.fromisoformat(d) + timedelta(days=1)).isoformat()):
                    try:
                        rows += await resolver.fetch_completed_scores(
                            sector, date.fromisoformat(dd), cache=shared)
                    except Exception:  # noqa: BLE001 — one bad date never kills the report
                        continue
                out[d] = rows
            return out

        scores = asyncio.run(_scores())
        for g in todo:
            pred = {"event_id": g.event_id, "yes_team": g.label_a or g.team_a,
                    "event_date": g.game_date, "sector": sector, "market_type": "moneyline"}
            try:
                y = resolver._match_espn(pred, scores.get(g.game_date, []))
            except Exception:  # noqa: BLE001
                y = None
            if y is not None:
                cache[g.event_id] = int(y)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, sort_keys=True))
    return {g.event_id: cache[g.event_id] for g in games if g.event_id in cache}
