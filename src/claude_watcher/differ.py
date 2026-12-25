"""Git diff operations for detecting documentation changes."""

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import structlog

from claude_watcher.llm import redact_url

logger = structlog.get_logger()


@dataclass
class DiffResult:
    """Structured result from a git diff operation."""

    new_pages: list[str] = field(default_factory=list)
    removed_pages: list[str] = field(default_factory=list)
    modified_pages: list[str] = field(default_factory=list)
    raw_diff: str = ""

    @property
    def has_changes(self) -> bool:
        return bool(self.new_pages or self.removed_pages or self.modified_pages)


# `git commit`, `git add` and friends may kick off auto-maintenance (`git gc
# --auto` / `git maintenance run --auto`), which by default DAEMONIZES: git
# forks, the foreground git exits, and the background one is reparented to PID
# 1. subprocess.run reaps the git it started, but never that grandchild — and
# in the container PID 1 was the app, which never calls wait(), so each
# detached maintenance run left a zombie `git` behind (issue #6). Running the
# maintenance in the foreground keeps every git process inside the child we
# wait on. The Dockerfile also ships tini as PID 1 as a backstop.
_GIT_NO_DETACH = ("-c", "gc.autoDetach=false", "-c", "maintenance.autoDetach=false")


def _run_git(
    args: list[str], cwd: Path, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run a git command in the given directory.

    Always `subprocess.run`: it waits on the child on every path, including
    when it raises (CalledProcessError is built after the child is reaped).
    Never swap in a bare Popen here.
    """
    return subprocess.run(
        ["git", *_GIT_NO_DETACH, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=check,
    )


def _ensure_git_repo(snapshots_dir: Path) -> None:
    """Initialize git repo in snapshots dir if it doesn't exist.

    Handles fresh volumes, bind mounts, and first-run scenarios.
    """
    git_dir = snapshots_dir / ".git"
    if not git_dir.exists():
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        _run_git(["init", "-b", "main"], cwd=snapshots_dir)
        # Set local identity so commits work without global git config
        _run_git(["config", "user.name", "claude-watcher"], cwd=snapshots_dir)
        _run_git(
            ["config", "user.email", "claude-watcher@localhost"],
            cwd=snapshots_dir,
        )
        _run_git(
            ["commit", "--allow-empty", "-m", "init"],
            cwd=snapshots_dir,
        )
        logger.info("Initialized git repo in snapshots directory.")


def compute_diff(snapshots_dir: Path) -> DiffResult | None:
    """Compute diff between current snapshots and last committed state.

    Returns None if no changes detected.
    """
    _ensure_git_repo(snapshots_dir)

    # Stage everything so we can diff against HEAD
    _run_git(["add", "-A"], cwd=snapshots_dir)

    # Check for any staged changes
    stat_result = _run_git(
        ["diff", "--cached", "--stat"], cwd=snapshots_dir, check=False
    )
    if not stat_result.stdout.strip():
        logger.info("No changes detected in snapshots.")
        # Unstage
        _run_git(["reset", "HEAD"], cwd=snapshots_dir, check=False)
        return None

    # Get full diff
    diff_result = _run_git(
        ["diff", "--cached", "--no-renames"], cwd=snapshots_dir, check=False
    )

    # Get list of changed files with status. --no-renames: a moved page reads
    # as removed plus new, not an R line whose two tab-separated names break
    # the parse.
    name_status = _run_git(
        ["diff", "--cached", "--no-renames", "--name-status"],
        cwd=snapshots_dir,
        check=False,
    )

    result = DiffResult(raw_diff=diff_result.stdout)

    for line in name_status.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        status, filename = parts
        if status == "A":
            result.new_pages.append(filename)
        elif status == "D":
            result.removed_pages.append(filename)
        elif status.startswith("M"):
            result.modified_pages.append(filename)

    # Unstage — commit happens after successful delivery
    _run_git(["reset", "HEAD"], cwd=snapshots_dir, check=False)

    logger.info(
        "Diff computed.",
        new=len(result.new_pages),
        removed=len(result.removed_pages),
        modified=len(result.modified_pages),
    )
    return result


def _ensure_remote(snapshots_dir: Path, remote_url: str) -> None:
    """Configure the git remote, updating the URL if it changed.

    `remote_url` may carry a token. Git needs it; the logs must never see it.
    """
    result = _run_git(["remote", "get-url", "origin"], cwd=snapshots_dir, check=False)
    if result.returncode != 0:
        _write_remote("add", snapshots_dir, remote_url)
        logger.info("Added git remote.", url=redact_url(remote_url))
    elif result.stdout.strip() != remote_url:
        _write_remote("set-url", snapshots_dir, remote_url)
        logger.info("Updated git remote URL.", url=redact_url(remote_url))


def _write_remote(action: str, snapshots_dir: Path, remote_url: str) -> None:
    """Run `git remote <action> origin <url>`, failing without echoing the URL.

    `check=True` would raise CalledProcessError, whose message is the whole
    command line, token included, and the scheduler logs that traceback.
    """
    result = _run_git(
        ["remote", action, "origin", remote_url], cwd=snapshots_dir, check=False
    )
    if result.returncode != 0:
        reason = result.stderr.strip().replace(remote_url, redact_url(remote_url))
        raise RuntimeError(f"Could not set the git remote: {reason}")


def _build_commit_message(
    scope: str, diff: DiffResult | None, summary: str = ""
) -> str:
    """Build a descriptive commit message from diff metadata and summary."""
    # Subject line: counts
    parts: list[str] = []
    if diff:
        if diff.new_pages:
            parts.append(f"{len(diff.new_pages)} new")
        if diff.modified_pages:
            parts.append(f"{len(diff.modified_pages)} modified")
        if diff.removed_pages:
            parts.append(f"{len(diff.removed_pages)} removed")

    counts = ", ".join(parts) if parts else "update"

    # Extract TL;DR from summary if available
    tldr = ""
    if summary:
        for line in summary.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("tl;dr"):
                # Strip the "TL;DR:" prefix and markdown bold
                tldr = stripped.split(":", 1)[-1].strip().strip("*").strip()
                break
            # First non-empty line as fallback
            if stripped and not tldr:
                tldr = stripped.strip("*").strip()

    subject = f"docs({scope}): {counts}"

    if tldr:
        return subject + "\n\n" + tldr
    return subject


def commit_snapshot(
    snapshots_dir: Path,
    scope: str,
    remote_url: str = "",
    diff: DiffResult | None = None,
    summary: str = "",
) -> None:
    """Commit current snapshot state after successful delivery.

    If remote_url is provided, pushes to the remote after committing.
    """
    _ensure_git_repo(snapshots_dir)
    _run_git(["add", "-A"], cwd=snapshots_dir)

    # Only commit if there are staged changes
    stat = _run_git(["diff", "--cached", "--stat"], cwd=snapshots_dir, check=False)
    if not stat.stdout.strip():
        return

    message = _build_commit_message(scope, diff, summary)
    _run_git(
        ["commit", "-m", message],
        cwd=snapshots_dir,
    )
    logger.info("Committed snapshot.", scope=scope)

    if remote_url:
        _ensure_remote(snapshots_dir, remote_url)
        result = _run_git(
            ["push", "-u", "origin", "main"], cwd=snapshots_dir, check=False
        )
        if result.returncode == 0:
            logger.info("Pushed snapshot to remote.", scope=scope)
        else:
            logger.error(
                "Failed to push snapshot to remote.",
                scope=scope,
                stderr=result.stderr.strip(),
            )
