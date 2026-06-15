"""Single agent entrypoint: dispatch by CI context or print local status."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from rich.console import Console

from historian.agent_config import AgentConfig, load_agent_config
from historian.ai import (
    DailyQuotaExceededError,
    check_drift,
    generate_commit_question,
    summarize_commit,
    _is_daily_quota_error,
)
from historian.config import get_llm_daily_token_budget, get_llm_provider
from historian.digest import (
    HealingCounts,
    compose_digest,
    format_slack_message,
    post_slack_webhook,
    resolve_webhook,
    write_healing_counts,
)
from historian.fdd_healing import apply_drift_healing
from historian.git_extractor import extract_commit
from historian.github_client import (
    GitHubError,
    format_scribe_pr_comment,
    format_scribe_question_comment,
    get_pr_context,
    load_github_event,
    post_pr_comment,
)
from historian.renderer import render_drift_report

console = Console()

PR_MERGE_QUOTA_WARNING = (
    "Scribe: daily token quota reached — this commit will be summarized "
    "at the next release run instead"
)


class AgentMode(str, Enum):
    PR_MERGE = "pr_merge"
    TAG_PUSH = "tag_push"
    LOCAL = "local"


@dataclass(frozen=True)
class AgentContext:
    ci_mode: AgentMode
    repo_slug: str | None = None
    pr_number: int | None = None
    merge_commit_sha: str | None = None
    tag: str | None = None


def detect_agent_context() -> AgentContext:
    """Detect GitHub Actions context for agent dispatch."""
    if os.getenv("GITHUB_ACTIONS") != "true":
        return AgentContext(ci_mode=AgentMode.LOCAL)

    event_name = os.getenv("GITHUB_EVENT_NAME", "").strip()
    github_ref = os.getenv("GITHUB_REF", "").strip()

    if event_name == "pull_request":
        event = load_github_event()
        pull_request = event.get("pull_request")
        if isinstance(pull_request, dict) and pull_request.get("merged") is True:
            number = pull_request.get("number")
            merge_sha = pull_request.get("merge_commit_sha")
            return AgentContext(
                ci_mode=AgentMode.PR_MERGE,
                repo_slug=os.getenv("GITHUB_REPOSITORY", "").strip() or None,
                pr_number=int(number) if isinstance(number, int) else None,
                merge_commit_sha=str(merge_sha) if merge_sha else None,
            )

    if event_name == "push" and github_ref.startswith("refs/tags/"):
        tag = os.getenv("GITHUB_REF_NAME", "").strip() or github_ref.removeprefix("refs/tags/")
        return AgentContext(
            ci_mode=AgentMode.TAG_PUSH,
            tag=tag or None,
        )

    return AgentContext(ci_mode=AgentMode.LOCAL)


def resolve_previous_tag(repo: Path, tag: str) -> str:
    """Return the previous tag before ``tag``, or the root commit."""
    try:
        result = subprocess.run(
            ["git", "describe", "--tags", "--abbrev=0", f"{tag}^"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError:
        result = subprocess.run(
            ["git", "rev-list", "--max-parents=0", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()


def _latest_chapter(repo: Path) -> Path | None:
    chapters_dir = repo / "docs" / "chapters"
    if not chapters_dir.is_dir():
        return None
    chapters = sorted(chapters_dir.glob("*.md"), key=lambda path: path.stat().st_mtime, reverse=True)
    return chapters[0] if chapters else None


def _cached_commit_count(repo: Path) -> int:
    cache_dir = repo / ".historian-cache"
    if not cache_dir.is_dir():
        return 0
    return len(list(cache_dir.glob("*.json")))


def _unanswered_questions(repo: Path) -> list[dict[str, str]]:
    cache_dir = repo / ".historian-cache"
    if not cache_dir.is_dir():
        return []

    pending: list[dict[str, str]] = []
    for cache_file in sorted(cache_dir.glob("*.json")):
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if str(data.get("risk", "")).lower() != "high":
            continue
        if str(data.get("confidence", "")).lower() != "low":
            continue
        if str(data.get("author_answer", "") or "").strip():
            continue
        sha = str(data.get("sha", cache_file.stem))
        pending.append(
            {
                "sha": sha,
                "headline": str(data.get("headline", "Unknown change")),
            }
        )
    return pending


def _quota_status_line(repo: Path) -> str:
    provider = get_llm_provider()
    budget = get_llm_daily_token_budget()
    cached = _cached_commit_count(repo)
    budget_text = f"{budget:,} chars/day" if budget else "off"
    return f"Quota: {provider} provider, budget guard {budget_text}, {cached} cached"


def handle_agent_quota_exceeded(
    ctx: AgentContext,
    repo: Path,
    exc: DailyQuotaExceededError,
) -> None:
    """Handle daily quota exhaustion without failing merged-PR workflows."""
    cached = exc.cached_count if exc.cached_count else _cached_commit_count(repo)

    if ctx.ci_mode == AgentMode.PR_MERGE:
        console.print(f"[yellow]{PR_MERGE_QUOTA_WARNING}[/yellow]")
        return

    if ctx.ci_mode == AgentMode.TAG_PUSH:
        console.print("[red]Scribe: daily token quota reached.[/red]")
        console.print(
            f"{cached} commit(s) already cached; "
            "re-run this job later to resume from cache."
        )
        raise SystemExit(1)

    raise exc


def print_agent_status(repo: Path, agent_config: AgentConfig) -> None:
    """Print a local status report when not running in CI."""
    digest = compose_digest(repo)
    chapter = _latest_chapter(repo)
    unanswered = _unanswered_questions(repo)

    console.print("[bold]Historian agent status[/bold]")
    console.print(f"Mode: [cyan]{agent_config.mode}[/cyan]")
    console.print(
        f"Last chapter: [green]{chapter.name}[/green]"
        if chapter
        else "Last chapter: [dim](none)[/dim]"
    )
    if digest.headline and digest.headline != "Latest release":
        console.print(f"Release headline: {digest.headline}")
    console.print(
        "Drift: "
        f"🟢 {digest.drift.green}  "
        f"🟡 {digest.drift.yellow}  "
        f"🔴 {digest.drift.red}"
    )
    console.print(f"Cached commits: {_cached_commit_count(repo)}")
    console.print(_quota_status_line(repo))
    console.print(f"Unanswered questions: {len(unanswered)}")
    for item in unanswered[:10]:
        console.print(f"  • `{item['sha'][:7]}` {item['headline']}")
    if len(unanswered) > 10:
        console.print(f"  [dim]… and {len(unanswered) - 10} more[/dim]")


def run_record_agent(
    repo: Path,
    agent_config: AgentConfig,
    *,
    sha: str,
    pr_number: int | None,
    repo_slug: str | None,
    commit_cache: bool = True,
    use_cache: bool = True,
) -> None:
    """Record a merge commit, post Scribe comments, and ask if unsure."""
    from historian.cli import (  # noqa: PLC0415 - avoid circular import at module load
        _configure_repo_context,
        _drift_sections_for_record,
        _validate_api_key,
    )

    _validate_api_key()
    _configure_repo_context(repo)

    pr_context = None
    if pr_number is not None:
        if not repo_slug:
            raise ValueError("PR number provided but repo slug is missing.")
        pr_context = get_pr_context(repo_slug, pr_number)

    commit_record = extract_commit(str(repo), sha)
    summary = summarize_commit(commit_record, use_cache=use_cache, pr_context=pr_context)
    cache_file = repo / ".historian-cache" / f"{commit_record.sha}.json"

    console.print(
        f"[green]Cached summary:[/green] {cache_file.resolve()} "
        f"({summary.get('headline', 'ok')})"
    )

    if pr_number is not None and repo_slug:
        drift_sections = _drift_sections_for_record(repo, agent_config, summary)
        post_pr_comment(repo_slug, pr_number, format_scribe_pr_comment(summary, drift_sections=drift_sections))
        console.print(f"[green]Posted Scribe comment[/green] on {repo_slug}#{pr_number}")

        if (
            str(summary.get("risk", "")).lower() == "high"
            and str(summary.get("confidence", "")).lower() == "low"
        ):
            pr_author = str((pr_context or {}).get("author", "")).strip()
            question = generate_commit_question(commit_record, summary)
            post_pr_comment(
                repo_slug,
                pr_number,
                format_scribe_question_comment(pr_author, question, commit_record.sha[:7]),
            )
            console.print(f"[green]Posted Scribe question[/green] on {repo_slug}#{pr_number}")

    if commit_cache:
        if not cache_file.exists():
            raise FileNotFoundError(f"Expected cache file was not written: {cache_file}")
        short = commit_record.sha[:7]
        subprocess.run(
            ["git", "add", "-f", str(cache_file.relative_to(repo))],
            cwd=repo,
            check=True,
        )
        subprocess.run(
            ["git", "commit", "-m", f"historian: cache summary for {short}"],
            cwd=repo,
            check=True,
        )
        console.print("[green]Committed cache file to git.[/green]")


def run_release_agent(
    repo: Path,
    agent_config: AgentConfig,
    *,
    from_ref: str,
    to_ref: str,
    assume_yes: bool = True,
) -> None:
    """Run read, fact-check with healing, and optional Slack digest."""
    from historian.cli import (  # noqa: PLC0415
        _configure_repo_context,
        _resolve_fdd_path,
        _resolve_path_filters,
        _validate_api_key,
        run_read_pipeline,
    )

    _validate_api_key()
    _configure_repo_context(repo)
    path_filters = _resolve_path_filters((), agent_config)
    resolved_doc = _resolve_fdd_path(None, agent_config, repo)

    _, release_summary_md, _ = run_read_pipeline(
        repo,
        from_ref,
        to_ref,
        "HEAD",
        repo,
        use_cache=True,
        path_filters=path_filters,
        assume_yes=assume_yes,
    )

    if resolved_doc.exists():
        design_doc_text = resolved_doc.read_text(encoding="utf-8")
        drift_results = check_drift(design_doc_text, release_summary_md)
        healing_stats = apply_drift_healing(agent_config.mode, resolved_doc, drift_results, repo)
        report_path = render_drift_report(drift_results, repo)
        write_healing_counts(
            repo,
            HealingCounts(
                applied=healing_stats.applied,
                proposed=healing_stats.proposed,
                escalated=healing_stats.escalated,
            ),
        )
        console.print(f"[green]Wrote drift report:[/green] {report_path.resolve()}")
        console.print(
            f"Applied {healing_stats.applied} fixes, "
            f"proposed {healing_stats.proposed}, "
            f"escalated {healing_stats.escalated}."
        )
        if any(item.get("status") == "red" for item in drift_results):
            console.print(
                "[yellow]Drift detected:[/yellow] one or more design sections are contradicted (red)."
            )
    else:
        console.print("[dim]No FDD found — skipping drift check.[/dim]")

    webhook_url = resolve_webhook(None, agent_config.slack_webhook, os.getenv("SLACK_WEBHOOK_URL"))
    if webhook_url:
        message = format_slack_message(compose_digest(repo))
        post_slack_webhook(webhook_url, message)
        console.print("[green]Posted Slack digest.[/green]")
    else:
        console.print("[dim]No Slack webhook configured — skipping digest.[/dim]")


def run_agent(repo: Path, agent_config: AgentConfig, context: AgentContext | None = None) -> None:
    """Dispatch the agent loop based on CI context or print local status."""
    ctx = context or detect_agent_context()

    try:
        if ctx.ci_mode == AgentMode.PR_MERGE:
            if not ctx.merge_commit_sha:
                raise ValueError("Merged PR context detected but merge_commit_sha is missing.")
            run_record_agent(
                repo,
                agent_config,
                sha=ctx.merge_commit_sha,
                pr_number=ctx.pr_number,
                repo_slug=ctx.repo_slug,
            )
            return

        if ctx.ci_mode == AgentMode.TAG_PUSH:
            if not ctx.tag:
                raise ValueError("Tag push context detected but tag name is missing.")
            previous = resolve_previous_tag(repo, ctx.tag)
            console.print(f"[dim]Documenting {previous}..{ctx.tag}[/dim]")
            run_release_agent(repo, agent_config, from_ref=previous, to_ref=ctx.tag)
            return

        print_agent_status(repo, agent_config)
    except DailyQuotaExceededError as exc:
        handle_agent_quota_exceeded(ctx, repo, exc)
    except Exception as exc:
        if _is_daily_quota_error(exc):
            handle_agent_quota_exceeded(
                ctx,
                repo,
                DailyQuotaExceededError(_cached_commit_count(repo), str(exc)),
            )
        raise
