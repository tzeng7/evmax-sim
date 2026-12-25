"""Pipeline heartbeat — a dead-man's-switch for silent operational failures.

The evmax daily cadence fails *silently*: the Claude-desktop-app scheduled tasks
don't fire while the app is closed, ESPN 403s are swallowed, and a reseed that
403s just freezes model state (the UFC ``evmax-ufc-seed`` regression that stuck
``ufc_rating_state.json`` at 2026-08-01 for ~4 weeks). None of these page anyone
— they only show up as *absent* rows. This module turns absence into a push.

Two robust checks (no fragile per-file introspection):

1. **Cadence recency** (the #1 risk): how long since the last resolve / scan
   wrote to ``predictions.db``. A stale timestamp means the whole cadence
   stopped (app closed, or resolve erroring every run).

2. **Seed-state freshness**: for the seed-maintained states that carry a
   top-level ``last_updated`` stamp and are refreshed by the *weekly* reseed
   (not the daily resolve hook), a stamp older than ``stale_days`` means the
   reseed is silently failing. Only ``ufc_rating`` and ``tennis_surface`` carry
   a top-level stamp today; the elo/form/efficiency states use per-sector stamps
   and are fed daily by the resolve hook, so they're covered by check 1.

Uses the S2 ``Notifier.notify_alert`` primitive so a dead webhook is itself
reported (delivery result is returned), not silently swallowed.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)

_MODELS_DIR = Path(__file__).resolve().parents[3] / "data" / "models"

# Seed-maintained states whose freshness stamp is refreshed by the *weekly*
# reseed (not the daily resolve hook), mapped to the sector whose in-season
# status gates the check.
#
# `stamp_path` locates the timestamp inside the JSON (default ["last_updated"]).
# The NFL / WNBA / NCAAF / pitcher states nest a per-sector `fetched_at` and
# have a NO-OP update() — so a silently failing weekly reseed freezes them and
# is caught by NEITHER the cadence check (resolve keeps running) NOR a
# top-level-stamp check. `max_age_days` overrides the default staleness bound
# per file (a weekly reseed should stamp within ~8 days).
#
# `also` = extra {stamp_path, max_age_days} bounds checked on every run; when
# a spec has them, a missing PRIMARY stamp (a state written before that stamp
# existed) is skipped instead of warned. `season_window` =
# ("MM-DD", "MM-DD") overrides the category's season for a sector whose
# categories.yaml entry has no window but whose reseed is seasonal.
_SEED_STATE_CHECKS: list[dict] = [
    # UFC: `last_updated` is the date of the last fight in the dataset, so it
    # ages through every week without a card even when the weekly reseed ran
    # (2026-11-30: reseed ran, no card since 11-21, flagged 15d stale on
    # 12-05). `seeded_at` (written by every seed since 2026-12-05) dates the
    # reseed itself (8d = weekly). The fight date keeps a bound wider than a
    # normal card gap (the Dec→Jan break runs ~4-5 weeks) and still inside the
    # agent's 60-day staleness guard: it catches a reseed that runs but ingests
    # nothing (the ESPN-403 regression) and covers states without `seeded_at`.
    {"file": "ufc_rating_state.json", "sector": "ufc", "label": "ufc_rating",
     "stamp_path": ["seeded_at"], "max_age_days": 8,
     "also": [{"stamp_path": ["last_updated"], "max_age_days": 35}]},
    {"file": "tennis_surface_state.json", "sector": "tennis", "label": "tennis_surface"},
    {"file": "nfl_efficiency_state.json", "sector": "nfl", "label": "nfl_efficiency",
     "stamp_path": ["nfl", "fetched_at"], "max_age_days": 8},
    {"file": "nfl_qb_elo_state.json", "sector": "nfl", "label": "nfl_qb_elo",
     "stamp_path": ["nfl", "fetched_at"], "max_age_days": 8},
    # wnba has no season_window in categories.yaml (scans are year-round), but
    # its reseed only runs May-Oct: regular season + playoffs (2026 rows run
    # 05-08 → 10-31). Out of window the state is frozen by design.
    {"file": "wnba_efficiency_state.json", "sector": "wnba", "label": "wnba_efficiency",
     "stamp_path": ["fetched_at"], "max_age_days": 8,
     "season_window": ("05-01", "10-31")},
    {"file": "ncaaf_efficiency_state.json", "sector": "ncaaf", "label": "ncaaf_efficiency",
     "stamp_path": ["ncaaf", "fetched_at"], "max_age_days": 8},
    # pitcher_state.json deliberately omitted: it carries no freshness stamp
    # (no fetched_at / last_updated), so it can't be age-checked here.
]


def _in_window(window: tuple[str, str], today: date) -> bool:
    """True when ``today`` falls in the inclusive ("MM-DD", "MM-DD") window
    (wraps the year boundary when end < start, like categories.SeasonWindow)."""
    from evmax.categories import SeasonWindow

    (sm, sd), (em, ed) = (tuple(int(x) for x in w.split("-")) for w in window)
    return SeasonWindow(sm, sd, em, ed).contains(today)


def _resolve_stamp(data: dict, stamp_path: list[str]) -> Optional[str]:
    """Walk a nested key path to the freshness stamp; None if any key is absent."""
    node: object = data
    for key in stamp_path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node if isinstance(node, str) else None


def _age_hours(iso: Optional[str], now: datetime) -> Optional[float]:
    """Hours between an ISO timestamp/date string and ``now`` (naive compare)."""
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(iso.strip().replace("T", " "))
    except (ValueError, AttributeError):
        return None
    if dt.tzinfo is not None:
        dt = dt.replace(tzinfo=None)
    return (now - dt).total_seconds() / 3600.0


def _cadence_issues(
    last_resolve_iso: Optional[str],
    last_scan_date: Optional[str],
    now: datetime,
    max_resolve_age_h: float,
    max_scan_age_days: int,
) -> list[dict]:
    """Pure cadence-recency logic (no DB) so it is unit-testable."""
    issues: list[dict] = []

    if not last_resolve_iso:
        issues.append({"check": "resolve", "severity": "critical",
                       "detail": "no resolved outcomes on record"})
    else:
        age = _age_hours(last_resolve_iso, now)
        if age is not None and age > max_resolve_age_h:
            issues.append({
                "check": "resolve", "severity": "critical",
                "detail": (f"last resolve {age:.0f}h ago (> {max_resolve_age_h:.0f}h) — "
                           "daily cadence may have stopped"),
            })

    if not last_scan_date:
        issues.append({"check": "scan", "severity": "warning",
                       "detail": "no scans on record"})
    else:
        try:
            scan_d = date.fromisoformat(last_scan_date[:10])
        except ValueError:
            return issues
        days_ago = (now.date() - scan_d).days
        if days_ago > max_scan_age_days:
            issues.append({
                "check": "scan", "severity": "warning",
                "detail": (f"last scan {last_scan_date} ({days_ago}d ago > "
                           f"{max_scan_age_days}d) — scans may have stopped"),
            })
    return issues


# Local (PT) start times of the three daily `ev-scan-light-*` Claude scheduled
# tasks (docs/SCHEDULED_RUNS.md "Daily" table: midday 07:04, afternoon 13:04,
# evening 15:34). Keep in step with that table when a task is rescheduled. The
# NFL-season waves are deliberately not listed: they run on some weekdays only,
# and the three daily slots already show whether the scheduler is running.
EXPECTED_SCAN_SLOTS: tuple[str, ...] = ("07:04", "13:04", "15:34")
# A slot counts as served by any scan cycle that starts between
# SCAN_SLOT_EARLY_MIN before the slot and SCAN_SLOT_GRACE_MIN after it. The
# grace covers the app's jitter (up to ~13 min), the scan runtime, and a
# catch-up run soon after a short sleep (2026-12-03: the 07:04 slot ran at
# 08:30 after the lid opened at 08:28). A catch-up run hours later (2026-12-05:
# all three slots ran at 19:48) does NOT serve the slot: those scans miss
# the entry windows the slots exist for.
SCAN_SLOT_EARLY_MIN = 15
SCAN_SLOT_GRACE_MIN = 90
SCAN_SLOT_LOOKBACK_H = 24.0


def _parse_local(ts: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(str(ts).strip().replace("T", " "))
    except ValueError:
        return None
    return dt.replace(tzinfo=None)


def _scan_schedule_issues(
    cycle_times: list[datetime],
    now: datetime,
    slots: tuple[str, ...] = EXPECTED_SCAN_SLOTS,
    early_min: int = SCAN_SLOT_EARLY_MIN,
    grace_min: int = SCAN_SLOT_GRACE_MIN,
    lookback_h: float = SCAN_SLOT_LOOKBACK_H,
) -> list[dict]:
    """Pure scan-schedule logic (no DB) so it is unit-testable.

    ``cycle_times``: local start times of scan cycles (any source). A slot is
    checked only when its deadline (slot + grace) has passed and falls inside
    the last ``lookback_h`` hours, so a slot still inside its window never
    alerts. Returns ONE warning that lists every missed slot.

    The recency check in ``_cadence_issues`` passes on one scan per day, so it
    stayed silent on 2026-12-05, when the only scans were catch-up runs at
    19:48. This check fails a slot that had no scan near its scheduled time.
    """
    from datetime import timedelta

    early = timedelta(minutes=early_min)
    grace = timedelta(minutes=grace_min)
    window_start = now - timedelta(hours=lookback_h)
    missed: list[datetime] = []
    checked = 0
    day = (window_start - grace).date()
    while day <= now.date():
        for slot in slots:
            hh, mm = (int(x) for x in slot.split(":"))
            slot_dt = datetime(day.year, day.month, day.day, hh, mm)
            deadline = slot_dt + grace
            if not (window_start < deadline <= now):
                continue
            checked += 1
            if not any(slot_dt - early <= t <= deadline for t in cycle_times):
                missed.append(slot_dt)
        day += timedelta(days=1)
    if not missed:
        return []
    listed = ", ".join(m.strftime("%Y-%m-%d %H:%M") for m in missed)
    return [{
        "check": "scan_schedule", "severity": "warning",
        "detail": (f"{len(missed)}/{checked} scheduled scan slots in the last "
                   f"{lookback_h:.0f}h had no scan cycle within {grace_min} min: "
                   f"{listed} — the ev-scan-light-* tasks did not run on time "
                   "(Mac asleep or Claude app closed/signed out? see the task's "
                   "run history)"),
    }]


def check_cadence(
    now: Optional[datetime] = None,
    max_resolve_age_h: float = 36.0,
    max_scan_age_days: int = 1,
) -> list[dict]:
    """Read the last resolve/scan recency from predictions.db and flag staleness.

    Also checks the scan SCHEDULE: each expected daily scan slot must have a
    scan cycle near its time (``_scan_schedule_issues``), read from the
    ``scan_sector_stats`` ledger every persisted scan writes.
    """
    now = now or datetime.now()
    from datetime import timedelta

    from evmax.agents.cleanup.db import get_connection

    with get_connection() as conn:
        last_resolve = conn.execute(
            "SELECT MAX(resolved_at) AS m FROM ev_outcomes"
        ).fetchone()["m"]
        last_scan = conn.execute(
            "SELECT MAX(scan_date) AS m FROM ev_predictions"
        ).fetchone()["m"]
        try:
            any_ledger = conn.execute(
                "SELECT 1 FROM scan_sector_stats LIMIT 1"
            ).fetchone()
            since = (now - timedelta(days=3)).date().isoformat()
            # scanned_at is SQLite datetime('now') = UTC; the slots are local.
            # One cycle writes one row per sector with near-equal timestamps;
            # duplicates are harmless to the slot test.
            cycle_rows = conn.execute(
                "SELECT DISTINCT datetime(scanned_at, 'localtime') AS t "
                "FROM scan_sector_stats WHERE scan_date >= ?",
                (since,),
            ).fetchall()
        except Exception as e:  # noqa: BLE001 — ledger may predate this check
            logger.info("heartbeat_scan_ledger_unavailable", error=str(e))
            any_ledger, cycle_rows = None, []
    issues = _cadence_issues(
        last_resolve, last_scan, now, max_resolve_age_h, max_scan_age_days
    )
    if any_ledger:  # an empty ledger (fresh DB) has no schedule to check yet
        cycles = [t for t in (_parse_local(r["t"]) for r in cycle_rows) if t]
        issues += _scan_schedule_issues(cycles, now)
    return issues


def _seed_state_issue(
    label: str,
    last_updated: Optional[str],
    now: datetime,
    stale_days: int,
    in_season: bool,
) -> Optional[dict]:
    """Pure seed-state freshness logic. Off-season states are never flagged."""
    if not in_season:
        return None
    age = _age_hours(last_updated, now)
    if age is None:
        if last_updated is None:
            return {"check": f"state:{label}", "severity": "warning",
                    "detail": f"{label} state has no last_updated stamp"}
        return None
    days = age / 24.0
    if days > stale_days:
        return {
            "check": f"state:{label}", "severity": "warning",
            "detail": (f"{label} state last updated {last_updated} "
                       f"({days:.0f}d ago > {stale_days}d) — weekly reseed may be "
                       "silently failing"),
        }
    return None


def check_seed_states(
    now: Optional[datetime] = None,
    stale_days: int = 10,
    today: Optional[date] = None,
) -> list[dict]:
    """Flag seed-maintained model states whose top-level stamp is stale in-season."""
    now = now or datetime.now()
    today = today or now.date()
    from evmax.categories import is_in_season

    issues: list[dict] = []
    for spec in _SEED_STATE_CHECKS:
        path = _MODELS_DIR / spec["file"]
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue  # missing/unreadable state — not this check's alarm
        if spec.get("season_window"):
            in_season = _in_window(spec["season_window"], today)
        else:
            try:
                in_season = is_in_season(spec["sector"], today)
            except Exception:  # noqa: BLE001 — unknown sector → treat as in-season
                in_season = True
        bounds = [(spec.get("stamp_path", ["last_updated"]),
                   spec.get("max_age_days", stale_days))]
        bounds += [(b["stamp_path"], b.get("max_age_days", stale_days))
                   for b in spec.get("also", [])]
        for i, (stamp_path, max_age) in enumerate(bounds):
            stamp = _resolve_stamp(data, stamp_path)
            if stamp is None and i == 0 and len(bounds) > 1:
                continue  # pre-stamp state: the other bounds still apply
            issue = _seed_state_issue(spec["label"], stamp, now, max_age, in_season)
            if issue:
                issue["detail"] += f" [{'.'.join(stamp_path)}]"
                issues.append(issue)
                break
    return issues


def _pinnacle_issue(probe_result: dict) -> Optional[dict]:
    """Pure decision for a Pinnacle probe result."""
    if probe_result.get("ok"):
        return None
    reason = probe_result.get("reason", "error")
    status = probe_result.get("status")
    return {
        "check": "pinnacle", "severity": "critical",
        "detail": (f"Pinnacle unreachable (reason={reason}, status={status}) — "
                   "the sole sharp anchor is down, no new EV can be discovered"),
    }


def check_pinnacle() -> list[dict]:
    """Probe Pinnacle reachability (one request) and flag it if down.

    Network I/O — opt-in only (keeps the default heartbeat offline/fast).
    """
    import asyncio

    from evmax.clients.esports_pinnacle import PinnacleGuestClient

    async def _run() -> dict:
        async with PinnacleGuestClient() as client:
            return await client.probe()

    try:
        result = asyncio.run(_run())
    except Exception as e:  # noqa: BLE001 — a probe crash is itself the signal
        result = {"ok": False, "status": None, "reason": f"probe_error:{e}"}
    issue = _pinnacle_issue(result)
    return [issue] if issue else []


def run_heartbeat(
    now: Optional[datetime] = None,
    max_resolve_age_h: float = 36.0,
    max_scan_age_days: int = 1,
    state_stale_days: int = 10,
    check_pinnacle_reachability: bool = False,
    notify: bool = False,
) -> dict:
    """Run all checks; if ``notify`` and anything is wrong, push one alert.

    Returns ``{"ok": bool, "issues": [...], "notified": bool}``. Severity is
    ``critical`` when the resolve cadence has stopped or Pinnacle is down, else
    ``warning``. ``check_pinnacle_reachability`` adds a live network probe.
    """
    now = now or datetime.now()
    issues = check_cadence(
        now=now, max_resolve_age_h=max_resolve_age_h, max_scan_age_days=max_scan_age_days
    ) + check_seed_states(now=now, stale_days=state_stale_days)
    if check_pinnacle_reachability:
        issues = issues + check_pinnacle()

    notified = False
    if issues and notify:
        from evmax.notifications import Notifier

        severity = "critical" if any(i["severity"] == "critical" for i in issues) else "warning"
        title = f"{len(issues)} pipeline health issue(s)"
        message = "\n".join(f"• [{i['severity']}] {i['detail']}" for i in issues)
        notified = Notifier.from_settings().notify_alert(title, message, severity=severity)
        logger.info("heartbeat_alert", n=len(issues), severity=severity, notified=notified)

    return {"ok": not issues, "issues": issues, "notified": notified}
