#!/usr/bin/env python3
"""Isolated-worktree git helper for evmax scheduled tasks.

WHY THIS EXISTS
---------------
Every state/code-altering scheduled task (``weekly-seasonal-model-reseed``,
``weekly-tennis-surface-elo-refresh``, ``daily-resolve-and-model-update``,
``daily-evening-resolve``, ``weekly-model-calibration``, ``weekly-drift-audit``,
``biweekly-model-improve-graph``) used to run against the ONE shared checkout at
``/Users/ktzeng/Projects/evmax`` and branch off *local* ``main``. Two failure
modes followed:

1. **Working-tree collision.** A checkout has one checked-out branch and one
   working tree. When two tasks overlapped, task A's ``git switch main`` /
   ``git pull`` yanked the tree out from under task B mid-run — silently
   discarding uncommitted state (the 2026-07-21 collision, the 2026-08-20
   pre-commit stash-timeout loss).
2. **Un-mergeable PRs.** The owned artifacts (``data/models/*.json``,
   ``data/model_config.json``) are whole-file regenerated JSON. Two PRs that
   both rewrite ``elo_state.json`` cannot three-way-merge, and each branched off
   a potentially-stale *local* main. Concurrent PRs deadlock on
   "require up-to-date" branch protection → reads as "won't pass CI/CD".

THE FIX (this helper)
---------------------
* ``open`` — fetch ``origin``, then create an **isolated git worktree** whose
  branch is cut from the **live remote tip** (``origin/main``), never local
  main. Worktrees share the object store (cheap) but have independent working
  trees and HEADs, so parallel runs can never fight over one checked-out
  branch. This is the same isolation the Claude Code harness already uses under
  ``.claude/worktrees/``.
* ``ship`` — stage ONLY the files the task owns (never ``git add -A``), commit
  (``--no-verify`` by default so a slow pre-commit stash cannot swallow another
  task's tree — the repo's hooks are the advisory doc-sync/test-sync reminders,
  which no-op on a JSON-only commit), push, ensure exactly one open PR, then
  remove the worktree.

ROLLING vs DATED BRANCHES
-------------------------
State tasks pass ``--rolling``: all of them accumulate onto ONE long-lived
branch (default ``bot/model-state``) so there is only ever a single open state
PR. Because each task owns a **disjoint** set of files and the branch is always
re-anchored to ``origin/main``, an already-merged PR leaves the branch clean and
the next run rebuilds from live main; an unmerged PR is preserved and the new
task's owned files are added on top. Regenerated state is idempotent, so on any
rebase trouble the safe fallback is simply to re-anchor to ``origin/main`` and
let the seed script reproduce the current-truth file.

Concurrent runs: several state tasks can fire at once (after a delayed wake
on 2026-11-09, four Monday tasks started within minutes). So the default
worktree path is unique per run (``/tmp/evmax-sched/<branch>-<ts>-<pid>``) and a
rolling worktree is checked out on a DETACHED HEAD: a branch can be checked out
in only one worktree, so ``ship`` pushes ``HEAD:refs/heads/<branch>`` instead of
a local branch. The second shipper's lease is rejected, and it rebases its
disjoint-file commit onto the first shipper's push and retries.

Code tasks (drift-audit, model-improve) omit ``--rolling`` and get a fresh dated
branch off ``origin/main`` each run — their diffs are real code that must pass
review + CI on its own, so they should not share a branch. A code change that
fails its gates is thrown away with ``discard`` (worktree + local branch only).

USAGE
-----
    # STEP 0 — open an isolated tree on the live remote tip, print its path
    WT=$(python scripts/sched_worktree.py open --rolling \
            --branch bot/model-state --print-path)
    cd "$WT"
    # ... run seed scripts here; they rewrite the owned files in $WT ...

    # STEP N — ship only the owned files as a single rolling PR, then clean up
    python scripts/sched_worktree.py ship --rolling \
        --branch bot/model-state --worktree "$WT" \
        --title "chore(models): daily state refresh" \
        --body  "Automated model-state reseed." \
        -- data/models/elo_state.json data/models/form_state.json

The helper is deliberately fail-soft on the PR step: if ``gh`` fails, the push
already preserved the work and the branch name is reported so the PR can be
opened by hand. It NEVER runs ``git reset --hard`` / ``git checkout -- .`` /
``git clean`` against the shared checkout — all destructive operations happen
only inside the throwaway worktree it created.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DEFAULT_REPO = Path("/Users/ktzeng/Projects/evmax")
DEFAULT_ROLLING_BRANCH = "bot/model-state"
BASE_BRANCH = "main"


def _run(
    args: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a git/gh command, returning the CompletedProcess.

    ``capture=True`` collects stdout/stderr (text). ``check=True`` raises on a
    non-zero exit. Callers that tolerate failure pass ``check=False`` and read
    ``returncode``.
    """
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        check=check,
        text=True,
        capture_output=capture,
    )


def _git(
    repo: Path,
    *args: str,
    check: bool = True,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    return _run(["git", "-C", str(repo), *args], check=check, capture=capture)


def _log(msg: str) -> None:
    """Progress goes to stderr so ``--print-path`` keeps stdout parseable."""
    print(msg, file=sys.stderr, flush=True)


def _sanitize_branch(branch: str) -> str:
    """Turn a branch name into a filesystem-safe directory component."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", branch).strip("-") or "branch"


# Parent directory of the default per-run worktree paths (tests override it).
SCHED_BASE = Path("/tmp") / "evmax-sched"

# `git fetch` in the shared checkout can lose a ref-lock race when several
# scheduled tasks start at once; retry it this many times.
FETCH_ATTEMPTS = 3


def _default_worktree_path(branch: str) -> Path:
    """A worktree path UNIQUE to this invocation.

    Every state task used to share /tmp/evmax-sched/bot-model-state. On
    2026-11-09 four Monday tasks (seasonal, tennis, NCAAF, college basketball)
    started within minutes of each other after a delayed wake. Each `open`
    force-removed the path the previous one had just created, and the college
    run's `git worktree add` exited 128 on the half-registered path. A
    per-run path (timestamp + pid) means one run can never touch another's tree.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stem = f"{_sanitize_branch(branch)}-{stamp}-{os.getpid()}"
    candidate = SCHED_BASE / stem
    n = 1
    while candidate.exists():
        candidate = SCHED_BASE / f"{stem}-{n}"
        n += 1
    return candidate


LEASE_FILE = "evmax-sched-lease"


def _lease_path(worktree: Path) -> Path | None:
    """Per-worktree file (inside its private git dir) holding the push lease."""
    cp = _git(worktree, "rev-parse", "--absolute-git-dir", check=False)
    if cp.returncode != 0:
        return None
    return Path(cp.stdout.strip()) / LEASE_FILE


def _remote_sha(repo: Path, ref: str) -> str:
    """SHA of ``ref``, or "" when it does not exist (lease = "must not exist")."""
    cp = _git(repo, "rev-parse", "--verify", "--quiet", ref, check=False)
    return cp.stdout.strip() if cp.returncode == 0 else ""


def _fetch_with_retry(repo: Path) -> None:
    for attempt in range(FETCH_ATTEMPTS):
        cp = _git(repo, "fetch", "origin", "--prune", "--quiet", check=False)
        if cp.returncode == 0:
            return
        _log(f"[open] fetch failed (attempt {attempt + 1}/{FETCH_ATTEMPTS}): "
             f"{(cp.stderr or '').strip()}")
        if attempt < FETCH_ATTEMPTS - 1:
            time.sleep(2 + 3 * attempt)
    raise subprocess.CalledProcessError(cp.returncode, cp.args, cp.stdout, cp.stderr)


def _remote_ref_exists(repo: Path, ref: str) -> bool:
    cp = _git(repo, "rev-parse", "--verify", "--quiet", ref, check=False)
    return cp.returncode == 0


def _unmerged_commit_count(repo: Path, branch_ref: str, base_ref: str) -> int:
    """Number of commits on ``branch_ref`` not yet in ``base_ref``."""
    cp = _git(repo, "rev-list", "--count", f"{base_ref}..{branch_ref}", check=False)
    if cp.returncode != 0:
        return 0
    try:
        return int(cp.stdout.strip() or "0")
    except ValueError:
        return 0


def _remove_worktree_if_present(repo: Path, path: Path) -> None:
    """Detach any existing worktree at ``path`` so ``open`` is idempotent."""
    if path.exists():
        _git(repo, "worktree", "remove", "--force", str(path), check=False)
    # Prune stale administrative entries whose directory is already gone.
    _git(repo, "worktree", "prune", check=False)


def cmd_open(args: argparse.Namespace) -> int:
    repo: Path = args.repo
    branch: str = args.branch
    base_remote = f"origin/{BASE_BRANCH}"
    worktree = args.worktree or _default_worktree_path(branch)

    _log(f"[open] fetch origin (repo={repo})")
    _fetch_with_retry(repo)

    if not _remote_ref_exists(repo, base_remote):
        _log(f"[open] FATAL: {base_remote} does not exist after fetch")
        return 2

    # Decide the start point.
    start_point = base_remote
    rebase_after = False
    branch_remote = f"origin/{branch}"
    if args.rolling and _remote_ref_exists(repo, branch_remote):
        unmerged = _unmerged_commit_count(repo, branch_remote, base_remote)
        if unmerged > 0:
            # Preserve another task's not-yet-merged owned files; re-anchor to
            # live main so the eventual PR diff stays against the current tip.
            start_point = branch_remote
            rebase_after = True
            _log(
                f"[open] rolling branch {branch_remote} has {unmerged} unmerged "
                f"commit(s); basing on it and rebasing onto {base_remote}"
            )
        else:
            _log(
                f"[open] rolling branch {branch_remote} fully merged; "
                f"basing fresh on {base_remote}"
            )
    else:
        _log(f"[open] basing branch {branch} on {start_point}")

    if args.worktree:
        # A caller-chosen path: make `open` idempotent on it. The default path
        # is unique per run, so it never needs (or risks) a removal.
        _remove_worktree_if_present(repo, worktree)
    else:
        _git(repo, "worktree", "prune", check=False)
    worktree.parent.mkdir(parents=True, exist_ok=True)

    if args.rolling:
        # DETACHED HEAD: a branch can be checked out in only one worktree, so
        # two state tasks running at once cannot both own a local
        # `bot/model-state`. `ship` pushes HEAD to the remote branch instead.
        add_args = ["worktree", "add", "--quiet", "--detach", str(worktree), start_point]
    else:
        # -B force-creates/resets the LOCAL branch to start_point in the new tree.
        add_args = ["worktree", "add", "--quiet", "-B", branch, str(worktree), start_point]
    cp = _git(repo, *add_args, check=False)
    if cp.returncode != 0:
        # Surface git's own message (the 2026-11-09 failure logged only "128").
        _log(f"[open] FATAL: git {' '.join(add_args)} exited {cp.returncode}:\n"
             f"{(cp.stderr or '').strip()}")
        return 2

    if rebase_after:
        cp = _git(worktree, "rebase", base_remote, check=False)
        if cp.returncode != 0:
            # Regenerated state is idempotent: abort and re-anchor to main; the
            # seed script will reproduce the current-truth file from scratch.
            _log(
                "[open] rebase onto main conflicted; aborting and re-anchoring "
                "to origin/main (regenerated state will be rebuilt fresh)"
            )
            _git(worktree, "rebase", "--abort", check=False)
            _git(worktree, "reset", "--hard", base_remote)

    if args.rolling:
        # Record the remote branch as THIS run saw it. Worktrees share one ref
        # store, so another run's push moves refs/remotes/origin/<branch> for
        # everyone; a bare --force-with-lease would then let a concurrent
        # shipper silently overwrite that push. `ship` leases against this.
        lease_file = _lease_path(worktree)
        if lease_file is not None:
            lease_file.write_text(_remote_sha(repo, branch_remote) + "\n")

    head = _git(worktree, "rev-parse", "--short", "HEAD").stdout.strip()
    _log(f"[open] worktree ready at {worktree} on {branch} @ {head}")

    if args.print_path:
        # The ONLY thing on stdout, so `WT=$(... --print-path)` works.
        print(str(worktree))
    return 0


def _open_pr_number(repo: Path, branch: str) -> str | None:
    cp = _run(
        [
            "gh", "pr", "list",
            "--repo", _repo_slug(repo),
            "--head", branch,
            "--state", "open",
            "--json", "number",
            "--jq", ".[0].number // empty",
        ],
        cwd=repo,
        check=False,
    )
    if cp.returncode != 0:
        return None
    num = cp.stdout.strip()
    return num or None


def _repo_slug(repo: Path) -> str:
    """owner/name for gh --repo, derived from the origin URL."""
    cp = _git(repo, "remote", "get-url", "origin", check=False)
    url = cp.stdout.strip()
    m = re.search(r"[:/]([^/:]+/[^/]+?)(?:\.git)?$", url)
    return m.group(1) if m else ""


def cmd_ship(args: argparse.Namespace) -> int:
    repo: Path = args.repo
    branch: str = args.branch
    worktree: Path = args.worktree
    owned: list[str] = args.files
    base_remote = f"origin/{BASE_BRANCH}"

    if not owned:
        _log("[ship] FATAL: no owned files given after `--`")
        return 2
    if not worktree.exists():
        _log(f"[ship] FATAL: worktree {worktree} does not exist")
        return 2

    # Stage ONLY the owned files that actually changed. Never `git add -A`.
    # `git add` on an unchanged path is a harmless no-op.
    _git(worktree, "add", "--", *owned)
    staged = _git(worktree, "diff", "--cached", "--name-only").stdout.strip()
    if not staged:
        _log("[ship] no owned files changed — nothing to ship")
        if not args.keep_worktree:
            _remove_worktree_if_present(repo, worktree)
        return 0
    _log(f"[ship] staged:\n{staged}")

    commit_args = ["commit", "-m", args.message or args.title]
    if not args.run_hooks:
        commit_args.append("--no-verify")
    _git(worktree, *commit_args)

    # Push. Rolling branches rewrite history (rebased onto main) → force-with-
    # lease + one retry after re-anchoring to the current remote branch.
    rc = _push(worktree, repo, branch, rolling=args.rolling, base_remote=base_remote)
    if rc != 0:
        _log(
            f"[ship] push failed for {branch}; work is committed locally in "
            f"{worktree} — resolve by hand, do NOT delete the worktree"
        )
        return rc

    pr_url = _ensure_pr(args, repo, branch)

    # Auto-merge gate (state PRs only). Runs after the PR exists and BEFORE the
    # worktree is removed, so nothing about a red/pending CI leaves work stranded.
    if getattr(args, "merge_when_green", False) and not args.no_pr and pr_url:
        _merge_when_green(args, repo, branch)

    if not args.keep_worktree:
        _remove_worktree_if_present(repo, worktree)

    if pr_url:
        _log(f"[ship] PR: {pr_url}")
        print(pr_url)
    else:
        _log(f"[ship] pushed {branch}; open the PR manually (gh unavailable)")
        print(branch)
    return 0


def _push(
    worktree: Path,
    repo: Path,
    branch: str,
    *,
    rolling: bool,
    base_remote: str,
) -> int:
    if not rolling:
        cp = _git(worktree, "push", "-u", "origin", branch, check=False, capture=True)
        if cp.returncode != 0:
            _log(cp.stderr.strip())
        return cp.returncode

    # Rolling worktrees are on a detached HEAD (see cmd_open): push HEAD to the
    # remote branch, leasing against the value recorded at `open`.
    refspec = f"HEAD:refs/heads/{branch}"
    lease_file = _lease_path(worktree)
    if lease_file is not None and lease_file.exists():
        lease = f"--force-with-lease=refs/heads/{branch}:{lease_file.read_text().strip()}"
    else:
        # Worktree opened by an older helper: lease on the shared tracking ref.
        lease = f"--force-with-lease=refs/heads/{branch}"
    cp = _git(worktree, "push", lease, "origin", refspec, check=False, capture=True)
    if cp.returncode == 0:
        return 0

    # Another task moved the rolling branch between our open and ship. Re-fetch,
    # rebase our (disjoint-file) commit onto the updated remote branch, retry.
    _log("[ship] force-with-lease rejected; re-fetching and rebasing onto remote branch")
    _git(worktree, "fetch", "origin", "--quiet", check=False)
    branch_remote = f"origin/{branch}"
    if _remote_ref_exists(repo, branch_remote):
        reb = _git(worktree, "rebase", branch_remote, check=False)
        if reb.returncode != 0:
            # Same-file conflict (should not happen for disjoint owners): drop
            # our commit onto the remote branch and re-commit the owned files,
            # which are still present on disk in the worktree.
            _log("[ship] rebase onto remote branch conflicted; re-applying owned files")
            _git(worktree, "rebase", "--abort", check=False)
            _git(worktree, "reset", "--soft", branch_remote, check=False)
            _git(worktree, "commit", "--no-verify", "-m",
                 "chore(models): re-applied rolling state after concurrent push",
                 check=False)
    # Lease against the remote value we just fetched and rebased onto.
    lease = f"--force-with-lease=refs/heads/{branch}:{_remote_sha(repo, branch_remote)}"
    cp2 = _git(worktree, "push", lease, "origin", refspec, check=False, capture=True)
    if cp2.returncode != 0:
        _log(cp2.stderr.strip())
    return cp2.returncode


def _watch_ci(
    repo: Path,
    branch: str,
    *,
    timeout_s: int,
    interval_s: int,
) -> tuple[str, str]:
    """Poll a branch's PR checks until they settle or the timeout elapses.

    Returns ``(bucket, detail)`` where ``bucket`` is one of ``pass`` / ``fail``
    / ``pending`` / ``none`` / ``error``:

    * ``pass``    -- every required check succeeded (or was skipped).
    * ``fail``    -- at least one check failed; ``detail`` names the failed
                    checks and their run URLs.
    * ``pending`` -- still running when the timeout elapsed.
    * ``none``    -- the PR has no checks at all (nothing to gate on).
    * ``error``   -- ``gh`` could not be reached / no PR found.

    Uses ``gh pr checks --json`` (never ``--watch``) so the timeout is ours and
    a hung runner cannot block the scheduled run forever.
    """

    slug = _repo_slug(repo)
    deadline = time.monotonic() + timeout_s
    while True:
        cp = _run(
            ["gh", "pr", "checks", branch, "--repo", slug,
             "--json", "name,bucket,state,link"],
            cwd=repo, check=False,
        )
        # gh exits 8 while checks are pending, 1 on failure, 0 on all-pass; a
        # JSON payload is emitted in every case except a hard error.
        out = cp.stdout.strip()
        if not out:
            err = (cp.stderr or "").strip()
            low = err.lower()
            if "no checks reported" in low or "no pull requests found" in low:
                return "none", err or "no checks reported for the PR"
            if cp.returncode == 0:
                return "none", "no checks reported for the PR"
            return "error", err or f"gh exited {cp.returncode}"
        try:
            import json as _json

            checks = _json.loads(out)
        except ValueError:
            return "error", f"unparseable gh output: {out[:200]}"

        if not checks:
            return "none", "no checks reported for the PR"

        buckets = [c.get("bucket", "") for c in checks]
        failed = [c for c in checks if c.get("bucket") == "fail"]
        pending = [c for c in checks if c.get("bucket") == "pending"]

        if failed:
            detail = "; ".join(
                f"{c.get('name', '?')} ({c.get('link') or c.get('state', '')})"
                for c in failed
            )
            return "fail", detail
        if pending:
            names = ", ".join(c.get("name", "?") for c in pending)
            if time.monotonic() >= deadline:
                return "pending", f"still pending after {timeout_s}s: {names}"
            time.sleep(interval_s)
            continue
        # No failures, nothing pending -> everything passed or skipped.
        if all(b in ("pass", "skipping", "cancel") for b in buckets):
            return "pass", ", ".join(c.get("name", "?") for c in checks)
        # Unknown bucket state -- treat conservatively as pending until timeout.
        if time.monotonic() >= deadline:
            return "pending", f"unresolved buckets after {timeout_s}s: {buckets}"
        time.sleep(interval_s)


def _merge_pr(repo: Path, branch: str, *, method: str = "squash") -> bool:
    """Merge the branch's open PR via ``gh pr merge``. Returns success."""
    cp = _run(
        ["gh", "pr", "merge", branch, "--repo", _repo_slug(repo),
         f"--{method}", "--delete-branch"],
        cwd=repo, check=False,
    )
    if cp.returncode != 0:
        _log(f"[merge] gh pr merge failed:\n{(cp.stderr or '').strip()}")
        return False
    return True


def _merge_when_green(args: argparse.Namespace, repo: Path, branch: str) -> None:
    """Watch CI for ``branch`` and squash-merge its PR only if CI is green.

    Never fails the ship: the push + PR already succeeded, so a red/pending CI
    just leaves the PR open for the next run (or a human) and logs why. This is
    the auto-merge path for idempotent STATE PRs, gated on our own CI poll (the
    repo has no branch protection / required checks, so a bare ``--auto`` merge
    would land before CI even runs).
    """
    bucket, detail = _watch_ci(
        repo, branch, timeout_s=args.ci_timeout, interval_s=args.ci_interval
    )
    if bucket in ("pass", "none"):
        why = "CI green" if bucket == "pass" else "no CI checks to gate on"
        _log(f"[merge] {why} ({detail}); squash-merging {branch}")
        if _merge_pr(repo, branch, method=args.merge_method):
            _log(f"[merge] merged {branch}")
        return
    _log(
        f"[merge] NOT merging {branch}: CI bucket={bucket} ({detail}). PR left open."
    )


def cmd_watch_ci(args: argparse.Namespace) -> int:
    """Standalone CI gate for code-task SKILLs' auto-fix loop.

    Prints the settled bucket on stdout and exits 0=pass, 1=fail, 2=pending,
    3=error/none, so a task can branch on ``$?`` (pass -> merge or done; fail ->
    pull logs, attempt one fix, re-push, re-watch; pending -> report + move on).
    """
    bucket, detail = _watch_ci(
        args.repo, args.branch, timeout_s=args.ci_timeout, interval_s=args.ci_interval
    )
    _log(f"[watch-ci] {args.branch}: {bucket} -- {detail}")
    print(bucket)
    return {"pass": 0, "fail": 1, "pending": 2}.get(bucket, 3)


def _linked_worktrees(repo: Path) -> dict[Path, str | None]:
    """Linked (non-main) worktrees of ``repo`` → their checked-out branch (None if detached)."""
    cp = _git(repo, "worktree", "list", "--porcelain", check=False)
    out: dict[Path, str | None] = {}
    entries = [e for e in (cp.stdout or "").split("\n\n") if e.strip()]
    for entry in entries[1:]:          # the first entry is the main working tree
        path, branch = None, None
        for line in entry.splitlines():
            if line.startswith("worktree "):
                path = Path(line[len("worktree "):]).resolve()
            elif line.startswith("branch refs/heads/"):
                branch = line[len("branch refs/heads/"):]
        if path is not None:
            out[path] = branch
    return out


def cmd_discard(args: argparse.Namespace) -> int:
    """Throw away an unshipped code-task worktree and its LOCAL branch.

    The revert path of the model-improve graph: a change that fails its gates
    lives only in the isolated worktree ``open`` created, so discarding it is
    ``git worktree remove`` plus ``git branch -D`` -- no command ever runs
    against the shared checkout's working tree. Refuses the shared checkout
    itself and the base branch. The remote branch is never touched (a pushed
    branch is reviewable work, not a throwaway).
    """
    repo: Path = args.repo
    branch: str = args.branch
    worktree: Path = args.worktree

    if branch in (BASE_BRANCH, DEFAULT_ROLLING_BRANCH) or args.rolling:
        _log(f"[discard] REFUSED: will not discard {branch!r} (base or rolling branch)")
        return 2
    if worktree.resolve() == repo.resolve():
        _log(f"[discard] REFUSED: {worktree} is the shared checkout, not a worktree")
        return 2

    if worktree.exists():
        # Only a LINKED worktree of this repo, checked out on --branch, may be force-removed:
        # a wrong path from a caller must never delete another session's uncommitted work.
        linked = _linked_worktrees(repo)
        if worktree.resolve() not in linked:
            _log(f"[discard] REFUSED: {worktree} is not a linked worktree of {repo}")
            return 2
        if linked[worktree.resolve()] != branch:
            _log(f"[discard] REFUSED: {worktree} is on {linked[worktree.resolve()]!r}, not {branch!r}")
            return 2
        cp = _git(repo, "worktree", "remove", "--force", str(worktree), check=False)
        if cp.returncode != 0:
            _log(f"[discard] FATAL: git worktree remove exited {cp.returncode}:\n"
                 f"{(cp.stderr or '').strip()}")
            return 2
        _log(f"[discard] removed worktree {worktree}")
    _git(repo, "worktree", "prune", check=False)

    if not args.keep_branch and _remote_ref_exists(repo, f"refs/heads/{branch}"):
        cp = _git(repo, "branch", "-D", branch, check=False)
        if cp.returncode != 0:
            _log(f"[discard] could not delete local branch {branch}: "
                 f"{(cp.stderr or '').strip()}")
            return 2
        _log(f"[discard] deleted local branch {branch}")
    return 0


def _ensure_pr(args: argparse.Namespace, repo: Path, branch: str) -> str | None:
    if args.no_pr:
        _log("[ship] --no-pr: skipping PR creation")
        return None

    existing = _open_pr_number(repo, branch)
    if existing:
        _log(f"[ship] PR #{existing} already open for {branch}; leaving it")
        cp = _run(
            ["gh", "pr", "view", existing, "--repo", _repo_slug(repo),
             "--json", "url", "--jq", ".url"],
            cwd=repo, check=False,
        )
        return cp.stdout.strip() or None

    body = (args.body or "") + (
        "\n\n🤖 Generated with [Claude Code](https://claude.com/claude-code)"
    )
    cp = _run(
        ["gh", "pr", "create",
         "--repo", _repo_slug(repo),
         "--base", BASE_BRANCH,
         "--head", branch,
         "--title", args.title,
         "--body", body],
        cwd=repo, check=False,
    )
    if cp.returncode != 0:
        _log(f"[ship] gh pr create failed:\n{cp.stderr.strip()}")
        return None
    return cp.stdout.strip() or None


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--repo", type=Path, default=DEFAULT_REPO,
                        help="Path to the shared checkout (default: %(default)s)")
    common.add_argument("--branch", default=DEFAULT_ROLLING_BRANCH,
                        help="Branch name (default rolling branch: %(default)s)")
    common.add_argument("--rolling", action="store_true",
                        help="Single long-lived accumulating branch (state tasks). "
                             "Omit for a fresh dated branch off origin/main (code tasks).")

    # Shared CI-polling knobs (ship --merge-when-green and the watch-ci subcommand).
    ci = argparse.ArgumentParser(add_help=False)
    ci.add_argument("--ci-timeout", type=int, default=900,
                    help="Seconds to wait for CI checks to settle (default: %(default)s)")
    ci.add_argument("--ci-interval", type=int, default=15,
                    help="Seconds between CI status polls (default: %(default)s)")

    po = sub.add_parser("open", parents=[common],
                        help="Fetch origin and open an isolated worktree off the live remote tip")
    po.add_argument("--worktree", type=Path, default=None,
                    help="Worktree path (default: a per-run "
                         "/tmp/evmax-sched/<branch>-<timestamp>-<pid>)")
    po.add_argument("--print-path", action="store_true",
                    help="Print the worktree path (and nothing else) on stdout")
    po.set_defaults(func=cmd_open)

    ps = sub.add_parser("ship", parents=[common, ci],
                        help="Stage owned files, commit, push, ensure one PR, remove worktree")
    ps.add_argument("--worktree", type=Path, required=True,
                    help="Worktree path returned by `open --print-path`")
    ps.add_argument("--title", required=True, help="PR title (used on creation only)")
    ps.add_argument("--body", default="", help="PR body (used on creation only)")
    ps.add_argument("--message", default=None,
                    help="Commit message (defaults to --title)")
    ps.add_argument("--run-hooks", action="store_true",
                    help="Run pre-commit hooks (default: --no-verify; use for code tasks)")
    ps.add_argument("--no-pr", action="store_true",
                    help="Push only; do not create/inspect a PR (offline/tests)")
    ps.add_argument("--keep-worktree", action="store_true",
                    help="Do not remove the worktree after shipping")
    ps.add_argument("--merge-when-green", action="store_true",
                    help="After pushing, watch CI and squash-merge the PR only if "
                         "it passes (idempotent STATE PRs). Never merges a code "
                         "task's PR -- leaves those for review.")
    ps.add_argument("--merge-method", default="squash",
                    choices=["squash", "merge", "rebase"],
                    help="Merge method for --merge-when-green (default: %(default)s)")
    ps.add_argument("files", nargs="*",
                    help="Owned files to stage (place after `--`)")
    ps.set_defaults(func=cmd_ship)

    pd = sub.add_parser("discard", parents=[common],
                        help="Remove an unshipped code-task worktree and delete its local "
                             "branch (never the shared checkout, never the remote branch)")
    pd.add_argument("--worktree", type=Path, required=True,
                    help="Worktree path returned by `open --print-path`")
    pd.add_argument("--keep-branch", action="store_true",
                    help="Remove the worktree but keep the local branch")
    pd.set_defaults(func=cmd_discard)

    pw = sub.add_parser("watch-ci", parents=[common, ci],
                        help="Poll a branch's PR checks; print the bucket, exit "
                             "0=pass 1=fail 2=pending 3=error/none (code-task auto-fix gate)")
    pw.set_defaults(func=cmd_watch_ci)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
