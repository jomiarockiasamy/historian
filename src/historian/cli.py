"""Click CLI entry point for historian."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

import click
import git
from rich.console import Console
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn

from historian import __version__
from historian.agent import detect_agent_context, run_agent
from historian.agent_config import (
    CONFIG_FILENAME,
    AgentConfig,
    MODE_DESCRIPTIONS,
    config_template,
    load_agent_config,
)
from historian.ask import ask_docs
from historian.ai import (
    DailyQuotaExceededError,
    append_author_answer,
    check_drift,
    estimate_run_prompt_usage,
    generate_commit_question,
    generate_module_purpose,
    set_cache_dir,
    summarize_commit,
    summarize_commits,
    summarize_release,
)
from historian.config import get_anthropic_api_key, get_groq_api_key, get_llm_daily_token_budget, get_llm_provider
from historian.digest import (
    HealingCounts,
    SlackWebhookError,
    compose_digest,
    format_slack_message,
    post_slack_webhook,
    resolve_webhook,
    write_healing_counts,
)
from historian.estimate import estimate_use_case, load_module_summaries
from historian.fdd_healing import apply_drift_healing
from historian.git_extractor import extract_commit, extract_commits, list_tags, resolve_ref
from historian.github_client import (
    GitHubError,
    detect_github_actions_pr,
    format_scribe_pr_comment,
    format_scribe_question_comment,
    get_pr_context,
    post_pr_comment,
)
from historian.renderer import (
    render_chapter,
    render_drift_report,
    render_estimate,
    render_fdd,
    render_module_doc,
    render_start_here,
    _safe_ref,
)

console = Console()
stderr_console = Console(stderr=True)

IGNORE_DIRS = frozenset(
    {
        ".git",
        ".historian-cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "docs",
        "node_modules",
        "target",
    }
)
SOURCE_EXTENSIONS = frozenset(
    {
        ".c",
        ".cpp",
        ".cs",
        ".go",
        ".java",
        ".js",
        ".json",
        ".jsp",
        ".jsx",
        ".kt",
        ".mjs",
        ".php",
        ".properties",
        ".py",
        ".rb",
        ".ts",
        ".tsx",
        ".xml",
        ".yaml",
        ".yml",
    }
)


class HistorianError(Exception):
    """User-facing error with a clear message."""


def _fail(message: str) -> None:
    stderr_console.print(f"[red]Error:[/red] {message}")
    raise SystemExit(1)


def _validate_api_key() -> None:
    provider = get_llm_provider()
    if provider == "groq":
        if not get_groq_api_key():
            _fail(
                "GROQ_API_KEY is not set. "
                "Get a free key at https://console.groq.com and add it to .env, "
                "or set LLM_PROVIDER=anthropic to use Anthropic instead."
            )
        return
    if not get_anthropic_api_key():
        _fail(
            "ANTHROPIC_API_KEY is not set. "
            "Add it to your environment or a .env file in the working directory, "
            "or set LLM_PROVIDER=groq to use Groq instead."
        )


def _validate_repo(repo: Path) -> Path:
    repo = repo.resolve()
    if not repo.exists():
        _fail(f"Repository path does not exist: {repo}")
    if not repo.is_dir():
        _fail(f"Repository path is not a directory: {repo}")
    git_dir = repo / ".git"
    if not git_dir.exists():
        _fail(f"Not a git repository (missing .git): {repo}")
    try:
        git.Repo(repo)
    except git.InvalidGitRepositoryError as exc:
        _fail(f"Invalid git repository at {repo}: {exc}")
    return repo


def _resolve_ref_or_fail(repo: Path, ref: str, branch: str) -> str:
    try:
        return resolve_ref(str(repo), ref, branch)
    except ValueError as exc:
        _fail(f"Could not resolve ref {ref!r} on branch {branch!r}: {exc}")


def _default_from_ref(repo: Path) -> str:
    tags = list_tags(str(repo))
    if not tags:
        _fail(
            "No tags found in repository. Specify --from explicitly "
            "(for example: --from HEAD~20)."
        )
    return tags[-1]


def _file_group_stats(commits: list[Any]) -> dict[str, int]:
    stats: dict[str, int] = {}
    for commit in commits:
        for group, files in commit.file_groups.items():
            stats[group] = stats.get(group, 0) + len(files)
    return stats


def _configure_repo_context(repo: Path) -> None:
    set_cache_dir(repo / ".historian-cache")
    os.chdir(repo)


def _confirm_token_budget(
    commits: list[Any],
    *,
    use_cache: bool,
    assume_yes: bool,
) -> None:
    budget = get_llm_daily_token_budget()
    if budget is None:
        return

    usage = estimate_run_prompt_usage(commits, use_cache=use_cache)
    if usage["tokens"] <= budget:
        return

    console.print(
        f"[yellow]Estimated prompt size:[/yellow] ~{usage['tokens']:,} tokens "
        f"({usage['chars']:,} chars from truncated diffs + messages)"
    )
    console.print(
        f"[yellow]Commits in run:[/yellow] {usage['total_commits']} total, "
        f"{usage['cached_in_run']} already cached, {usage['uncached']} need API calls"
    )
    console.print(f"[yellow]Budget (LLM_DAILY_TOKEN_BUDGET):[/yellow] {budget:,} tokens")

    if assume_yes:
        return
    if not click.confirm("Proceed anyway?", default=False):
        _fail("Aborted: estimated prompt size exceeds LLM_DAILY_TOKEN_BUDGET.")


def _load_agent_config_or_fail(repo: Path) -> AgentConfig:
    try:
        return load_agent_config(repo)
    except ValueError as exc:
        _fail(str(exc))
    raise AssertionError("unreachable")


def _resolve_path_filters(
    cli_filters: tuple[str, ...],
    agent_config: AgentConfig,
) -> list[str]:
    if cli_filters:
        return list(cli_filters)
    return list(agent_config.paths)


def _resolve_repo_path(path: Path, repo: Path) -> Path:
    """Resolve a user path relative to the target repo when not absolute."""
    if path.is_absolute():
        return path.resolve()
    return (repo / path).resolve()


def _resolve_fdd_path(
    cli_doc: Path | None,
    agent_config: AgentConfig,
    repo: Path,
) -> Path:
    if cli_doc is not None:
        return _resolve_repo_path(cli_doc, repo)
    return _resolve_repo_path(Path(agent_config.fdd), repo)


def _resolve_pr_target(
    pr_number: int | None,
    repo_slug: str | None,
) -> tuple[int | None, str | None]:
    detected_slug, detected_pr = detect_github_actions_pr()
    resolved_slug = repo_slug or detected_slug
    resolved_pr = pr_number if pr_number is not None else detected_pr
    return resolved_pr, resolved_slug


def _record_release_summary(summary: dict[str, Any]) -> str:
    headline = summary.get("headline", "Change")
    meaning = summary.get("meaning", "")
    return f"# Record\n\n## Narrative\n\n{headline}. {meaning}\n"


def _drift_sections_for_record(
    repo: Path,
    agent_config: AgentConfig,
    summary: dict[str, Any],
) -> list[str]:
    if agent_config.mode == "observer":
        return []

    fdd_path = _resolve_fdd_path(None, agent_config, repo)
    if not fdd_path.exists():
        return []

    drift_results = check_drift(
        fdd_path.read_text(encoding="utf-8"),
        _record_release_summary(summary),
    )
    return [
        str(item.get("heading", ""))
        for item in drift_results
        if str(item.get("status", "")).lower() == "red" and item.get("heading")
    ]


def _section_body(text: str, heading: str) -> str:
    pattern = rf"^##\s+{re.escape(heading)}\s*$"
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        return ""
    start = match.end()
    next_heading = re.search(r"^##\s+", text[start:], flags=re.MULTILINE)
    end = start + next_heading.start() if next_heading else len(text)
    return text[start:end].strip()


def _load_module_purpose_from_doc(module_path: Path) -> dict[str, Any]:
    text = module_path.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+Module:\s+(.+)$", text, flags=re.MULTILINE)
    module_name = title_match.group(1).strip() if title_match else module_path.stem

    purpose = _section_body(text, "Purpose")
    what_it_does = _section_body(text, "What it does") or purpose
    key_files: list[str] = []
    key_files_block = _section_body(text, "Key files")
    for line in key_files_block.splitlines():
        file_match = re.match(r"^-\s+`([^`]+)`", line.strip())
        if file_match:
            key_files.append(file_match.group(1))

    return {
        "module_name": module_name,
        "purpose": purpose or f"The {module_name} module.",
        "what_it_does": what_it_does,
        "key_files": key_files,
    }


def _commits_for_module(
    module_name: str,
    commit_summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    prefix = module_name.replace("\\", "/").rstrip("/") + "/"
    matched: list[dict[str, Any]] = []
    for summary in commit_summaries:
        groups = summary.get("file_groups", {})
        files: list[str] = []
        if isinstance(groups, dict):
            for group_files in groups.values():
                if isinstance(group_files, list):
                    files.extend(str(path) for path in group_files)
        if any(
            file_path.replace("\\", "/").startswith(prefix)
            or file_path.replace("\\", "/") == module_name.replace("\\", "/")
            for file_path in files
        ):
            matched.append(summary)
            continue
        areas = summary.get("affected_areas", [])
        if isinstance(areas, list) and any(
            module_name.lower() in str(area).lower() for area in areas
        ):
            matched.append(summary)
    return matched


def _update_module_docs_from_summaries(
    commit_summaries: list[dict[str, Any]],
    output_dir: Path,
) -> int:
    """Refresh Recent changes in existing module docs after a read run."""
    modules_dir = output_dir / "docs" / "modules"
    if not modules_dir.is_dir():
        return 0

    updated = 0
    for module_path in sorted(modules_dir.glob("*.md")):
        purpose = _load_module_purpose_from_doc(module_path)
        recent = _commits_for_module(purpose["module_name"], commit_summaries)
        if not recent:
            continue
        render_module_doc(
            purpose["module_name"],
            purpose,
            recent,
            output_dir,
        )
        updated += 1
    return updated


def run_read_pipeline(
    repo: Path,
    from_ref: str,
    to_ref: str,
    branch: str,
    output_dir: Path,
    *,
    use_cache: bool = True,
    path_filters: list[str] | None = None,
    assume_yes: bool = False,
) -> tuple[Path, str, list[dict[str, Any]]]:
    """Extract, summarize, and render a release chapter."""
    _validate_api_key()
    _configure_repo_context(repo)

    _resolve_ref_or_fail(repo, from_ref, branch)
    _resolve_ref_or_fail(repo, to_ref, branch)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        extract_task = progress.add_task("Extracting commits...", total=None)
        commits = extract_commits(
            str(repo),
            from_ref,
            to_ref,
            branch,
            path_filters=path_filters or None,
        )
        progress.update(extract_task, description=f"Extracted {len(commits)} commits")

        if path_filters:
            progress.console.print(
                f"[dim]Path filter(s): {', '.join(path_filters)} "
                f"({len(commits)} commit(s) matched)[/dim]"
            )

        meaningful = [commit for commit in commits if not commit.noise]
        skipped = len(commits) - len(meaningful)
        if skipped:
            progress.console.print(
                f"[dim]Filtered {skipped} noise commit(s) (lockfiles, generated, whitespace).[/dim]"
            )

        if not meaningful:
            filter_note = f" matching {path_filters!r}" if path_filters else ""
            _fail(f"No meaningful commits found between {from_ref!r} and {to_ref!r}{filter_note}.")

        _confirm_token_budget(meaningful, use_cache=use_cache, assume_yes=assume_yes)

        summarize_task = progress.add_task(
            f"Summarizing {len(meaningful)} commit(s)...",
            total=None,
        )
        commit_summaries = summarize_commits(meaningful, use_cache=use_cache)
        progress.update(summarize_task, description="Summaries complete")

        release_task = progress.add_task("Writing release narrative...", total=None)
        file_group_stats = _file_group_stats(meaningful)
        release_summary_md = summarize_release(
            commit_summaries,
            from_ref,
            to_ref,
            file_group_stats,
        )
        progress.update(release_task, description="Release narrative ready")

        render_task = progress.add_task("Rendering chapter...", total=None)
        chapter_path = render_chapter(
            release_summary_md,
            commit_summaries,
            from_ref,
            to_ref,
            output_dir,
        )
        progress.update(render_task, description="Chapter rendered")

        module_task = progress.add_task("Updating module docs...", total=None)
        updated_modules = _update_module_docs_from_summaries(commit_summaries, output_dir)
        if updated_modules:
            progress.update(
                module_task,
                description=f"Updated Recent changes in {updated_modules} module doc(s)",
            )
        else:
            progress.update(module_task, description="No module docs to update")

    return chapter_path, release_summary_md, commit_summaries


def _is_source_file(path: Path) -> bool:
    return path.suffix.lower() in SOURCE_EXTENSIONS


def _discover_modules(repo: Path) -> dict[str, list[Path]]:
    modules: dict[str, list[Path]] = {}

    def add_module(name: str, root: Path) -> None:
        files = sorted(
            path
            for path in root.rglob("*")
            if path.is_file()
            and _is_source_file(path)
            and not any(part in IGNORE_DIRS for part in path.parts)
        )
        if files:
            modules[name] = files

    src_root = repo / "src"
    if src_root.is_dir():
        child_dirs = [path for path in src_root.iterdir() if path.is_dir()]
        if child_dirs:
            for child in child_dirs:
                if child.name not in IGNORE_DIRS:
                    add_module(f"src/{child.name}", child)
        else:
            add_module("src", src_root)

    for child in sorted(repo.iterdir()):
        if not child.is_dir() or child.name in IGNORE_DIRS or child.name == "src":
            continue
        add_module(child.name, child)

    return modules


def _read_file_head(path: Path, max_lines: int = 80) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[:max_lines])


def _collect_module_samples(files: list[Path], repo: Path, limit: int = 10) -> dict[str, str]:
    samples: dict[str, str] = {}
    for path in files[:limit]:
        rel = path.relative_to(repo).as_posix()
        samples[rel] = _read_file_head(path)
    return samples


@click.group()
@click.version_option(version=__version__, prog_name="historian")
def main() -> None:
    """Codebase Historian (Scribe) — explore and document your codebase history."""


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.option("--from", "from_ref", default=None, help="Start ref (defaults to latest tag).")
@click.option("--to", "to_ref", default="HEAD", show_default=True)
@click.option("--branch", default="HEAD", show_default=True)
@click.option(
    "--out",
    "output_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output base directory (defaults to repo root).",
)
@click.option(
    "--no-cache",
    is_flag=True,
    help="Re-summarize commits even when a cached summary exists.",
)
@click.option(
    "--path-filter",
    "path_filters",
    multiple=True,
    help="Only include commits that touch files under this path prefix (repeatable).",
)
@click.option(
    "--yes",
    "assume_yes",
    is_flag=True,
    help="Skip token-budget confirmation prompt (for CI).",
)
def read(
    repo_path: Path,
    from_ref: str | None,
    to_ref: str,
    branch: str,
    output_dir: Path | None,
    no_cache: bool,
    path_filters: tuple[str, ...],
    assume_yes: bool,
) -> None:
    """Extract, summarize, and render a release chapter between two refs."""
    try:
        repo = _validate_repo(repo_path)
        agent_config = _load_agent_config_or_fail(repo)
        out = output_dir or repo
        start = from_ref or _default_from_ref(repo)
        effective_filters = _resolve_path_filters(path_filters, agent_config)
        chapter_path, _, _ = run_read_pipeline(
            repo,
            start,
            to_ref,
            branch,
            out,
            use_cache=not no_cache,
            path_filters=effective_filters,
            assume_yes=assume_yes,
        )
        console.print(f"[green]Wrote chapter:[/green] {chapter_path.resolve()}")
    except SystemExit:
        raise
    except DailyQuotaExceededError as exc:
        _fail(str(exc))
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(str(exc))


@main.command("fact-check")
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.option(
    "--doc",
    "doc_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Design doc path (defaults to fdd from .historian.yml or docs/FDD.md).",
)
@click.option("--from", "from_ref", default=None)
@click.option("--to", "to_ref", default="HEAD", show_default=True)
@click.option("--branch", default="HEAD", show_default=True)
@click.option("--out", "output_dir", type=click.Path(path_type=Path), default=None)
@click.option(
    "--no-cache",
    is_flag=True,
    help="Re-summarize commits even when a cached summary exists.",
)
@click.option(
    "--path-filter",
    "path_filters",
    multiple=True,
    help="Only include commits that touch files under this path prefix (repeatable).",
)
@click.option(
    "--yes",
    "assume_yes",
    is_flag=True,
    help="Skip token-budget confirmation prompt (for CI).",
)
def fact_check(
    repo_path: Path,
    doc_path: Path | None,
    from_ref: str | None,
    to_ref: str,
    branch: str,
    output_dir: Path | None,
    no_cache: bool,
    path_filters: tuple[str, ...],
    assume_yes: bool,
) -> None:
    """Compare a design doc against recent changes and render a drift report."""
    try:
        repo = _validate_repo(repo_path)
        agent_config = _load_agent_config_or_fail(repo)
        out = output_dir or repo
        start = from_ref or _default_from_ref(repo)
        resolved_doc = _resolve_fdd_path(doc_path, agent_config, repo)
        effective_filters = _resolve_path_filters(path_filters, agent_config)

        if not resolved_doc.exists():
            _fail(f"Design document not found: {resolved_doc}")
        design_doc_text = resolved_doc.read_text(encoding="utf-8")

        _, release_summary_md, _ = run_read_pipeline(
            repo,
            start,
            to_ref,
            branch,
            out,
            use_cache=not no_cache,
            path_filters=effective_filters,
            assume_yes=assume_yes,
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            drift_task = progress.add_task("Checking design drift...", total=None)
            drift_results = check_drift(design_doc_text, release_summary_md)
            progress.update(drift_task, description="Drift analysis complete")

            heal_task = progress.add_task("Applying drift healing...", total=None)
            healing_stats = apply_drift_healing(
                agent_config.mode,
                resolved_doc,
                drift_results,
                out,
            )
            progress.update(heal_task, description="Drift healing complete")

            report_task = progress.add_task("Rendering drift report...", total=None)
            report_path = render_drift_report(drift_results, out)
            progress.update(report_task, description="Drift report rendered")
            write_healing_counts(
                out,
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
            stderr_console.print(
                "[red]Drift detected:[/red] one or more design sections are contradicted (red)."
            )
            raise SystemExit(1)
    except SystemExit:
        raise
    except DailyQuotaExceededError as exc:
        _fail(str(exc))
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.option("--out", "output_dir", type=click.Path(path_type=Path), default=None)
def bootstrap(repo_path: Path, output_dir: Path | None) -> None:
    """Reverse-engineer module docs and an FDD draft for repos with no documentation."""
    try:
        repo = _validate_repo(repo_path)
        _load_agent_config_or_fail(repo)
        out = output_dir or repo
        _validate_api_key()
        _configure_repo_context(repo)

        modules = _discover_modules(repo)
        if not modules:
            _fail("No source modules discovered in repository.")

        module_docs: list[tuple[str, dict[str, Any]]] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Discovering modules...", total=len(modules))
            for module_name, files in modules.items():
                progress.update(task, description=f"Analyzing module {module_name}...")
                rel_files = [path.relative_to(repo).as_posix() for path in files]
                samples = _collect_module_samples(files, repo)
                purpose = generate_module_purpose(module_name, rel_files, samples)
                render_module_doc(module_name, purpose, [], out)
                module_docs.append((module_name, purpose))
                progress.advance(task)

            fdd_task = progress.add_task("Writing FDD draft...", total=None)
            fdd_path = render_fdd(module_docs, out)
            progress.update(fdd_task, description="FDD draft complete")

        console.print(f"[green]Wrote FDD:[/green] {fdd_path.resolve()}")
        console.print(f"[green]Wrote {len(module_docs)} module doc(s) under[/green] {(out / 'docs' / 'modules').resolve()}")
    except SystemExit:
        raise
    except DailyQuotaExceededError as exc:
        _fail(str(exc))
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
def onboard(repo_path: Path) -> None:
    """Build docs/START_HERE.md from the FDD, module list, and recent chapters."""
    try:
        repo = _validate_repo(repo_path)
        agent_config = _load_agent_config_or_fail(repo)
        docs_dir = repo / "docs"
        fdd_path = _resolve_repo_path(Path(agent_config.fdd), repo)
        if not fdd_path.exists():
            fdd_path = docs_dir / "FDD.md"
        modules_dir = docs_dir / "modules"
        chapters_dir = docs_dir / "chapters"

        module_paths = sorted(modules_dir.glob("*.md")) if modules_dir.exists() else []
        chapter_paths: list[Path] = []
        if chapters_dir.exists():
            chapter_paths = sorted(
                chapters_dir.glob("*.md"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Building START_HERE.md...", total=None)
            start_path = render_start_here(fdd_path, module_paths, chapter_paths, repo)
            progress.update(task, description="START_HERE ready")

        console.print(f"[green]Wrote onboarding doc:[/green] {start_path.resolve()}")
    except SystemExit:
        raise
    except DailyQuotaExceededError as exc:
        _fail(str(exc))
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.option("--sha", required=True, help="Full or short commit SHA to summarize.")
@click.option(
    "--commit/--no-commit",
    default=True,
    help="Git-commit the cache file after summarizing.",
)
@click.option(
    "--no-cache",
    is_flag=True,
    help="Re-summarize even when a cached summary exists.",
)
@click.option("--pr", "pr_number", type=int, default=None, help="Pull request number to comment on.")
@click.option(
    "--repo-slug",
    default=None,
    help="GitHub repo slug owner/name (auto-detected in GitHub Actions).",
)
def record(
    repo_path: Path,
    sha: str,
    commit: bool,
    no_cache: bool,
    pr_number: int | None,
    repo_slug: str | None,
) -> None:
    """Summarize a single commit into the on-disk cache (for CI incremental updates)."""
    try:
        repo = _validate_repo(repo_path)
        agent_config = _load_agent_config_or_fail(repo)
        _validate_api_key()
        _configure_repo_context(repo)

        resolved_pr, resolved_slug = _resolve_pr_target(pr_number, repo_slug)
        pr_context = None
        if resolved_pr is not None:
            if not resolved_slug:
                _fail("PR number provided but repo slug is missing. Pass --repo-slug owner/name.")
            try:
                pr_context = get_pr_context(resolved_slug, resolved_pr)
            except GitHubError as exc:
                _fail(str(exc))

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(f"Recording {sha}...", total=None)
            commit_record = extract_commit(str(repo), sha)
            summary = summarize_commit(
                commit_record,
                use_cache=not no_cache,
                pr_context=pr_context,
            )
            cache_file = repo / ".historian-cache" / f"{commit_record.sha}.json"
            progress.update(task, description="Summary cached")

        console.print(
            f"[green]Cached summary:[/green] {cache_file.resolve()} "
            f"({summary.get('headline', 'ok')})"
        )

        if resolved_pr is not None:
            drift_sections = _drift_sections_for_record(repo, agent_config, summary)
            comment_body = format_scribe_pr_comment(summary, drift_sections=drift_sections)
            try:
                post_pr_comment(resolved_slug, resolved_pr, comment_body)
            except GitHubError as exc:
                _fail(str(exc))
            console.print(
                f"[green]Posted Scribe comment[/green] on {resolved_slug}#{resolved_pr}"
            )

            # TODO(G4+): harvest replies to Scribe question comments and store as author answers.
            if (
                str(summary.get("risk", "")).lower() == "high"
                and str(summary.get("confidence", "")).lower() == "low"
            ):
                pr_author = str((pr_context or {}).get("author", "")).strip()
                question = generate_commit_question(commit_record, summary)
                question_body = format_scribe_question_comment(
                    pr_author,
                    question,
                    commit_record.sha[:7],
                )
                try:
                    post_pr_comment(resolved_slug, resolved_pr, question_body)
                except GitHubError as exc:
                    _fail(str(exc))
                console.print(
                    f"[green]Posted Scribe question[/green] on {resolved_slug}#{resolved_pr}"
                )

        if commit:
            if not cache_file.exists():
                _fail(f"Expected cache file was not written: {cache_file}")
            short = commit_record.sha[:7]
            subprocess.run(
                ["git", "add", "-f", str(cache_file.relative_to(repo))],
                cwd=repo,
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "commit",
                    "-m",
                    f"historian: cache summary for {short}",
                ],
                cwd=repo,
                check=True,
            )
            console.print("[green]Committed cache file to git.[/green]")
    except subprocess.CalledProcessError as exc:
        _fail(f"Git command failed (exit {exc.returncode}).")
    except SystemExit:
        raise
    except DailyQuotaExceededError as exc:
        _fail(str(exc))
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.option("--sha", required=True, help="Full or short commit SHA.")
@click.option("--text", required=True, help="Author's answer about the change intent.")
def answer(repo_path: Path, sha: str, text: str) -> None:
    """Store an author answer on a cached commit summary."""
    try:
        repo = _validate_repo(repo_path)
        _configure_repo_context(repo)
        updated = append_author_answer(sha, text)
        cache_file = repo / ".historian-cache" / f"{updated['sha']}.json"
        console.print(f"[green]Stored author answer[/green] on {cache_file.resolve()}")
    except ValueError as exc:
        _fail(str(exc))
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(str(exc))


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.option(
    "--webhook",
    default=None,
    help="Slack incoming webhook URL (falls back to SLACK_WEBHOOK_URL or .historian.yml).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the digest message instead of posting to Slack.",
)
def digest(repo_path: Path, webhook: str | None, dry_run: bool) -> None:
    """Post a Slack digest from the latest chapter and drift report."""
    try:
        repo = _validate_repo(repo_path)
        agent_config = _load_agent_config_or_fail(repo)
        content = compose_digest(repo)
        message = format_slack_message(content)

        if dry_run:
            console.print(message)
            return

        webhook_url = resolve_webhook(
            webhook,
            agent_config.slack_webhook,
            os.getenv("SLACK_WEBHOOK_URL"),
        )
        if not webhook_url:
            _fail(
                "No Slack webhook configured. Pass --webhook, set SLACK_WEBHOOK_URL, "
                f"or add slack_webhook to {CONFIG_FILENAME}."
            )

        post_slack_webhook(webhook_url, message)
        console.print("[green]Posted Slack digest.[/green]")
    except SlackWebhookError as exc:
        _fail(str(exc))
    except SystemExit:
        raise
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(str(exc))


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.argument("question")
def ask(repo_path: Path, question: str) -> None:
    """Answer a question using FDD, module docs, chapters, and cached summaries."""
    try:
        repo = _validate_repo(repo_path)
        agent_config = _load_agent_config_or_fail(repo)
        _validate_api_key()
        _configure_repo_context(repo)
        fdd_path = _resolve_fdd_path(None, agent_config, repo)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task("Assembling documentation context...", total=None)
            answer_text = ask_docs(question, repo, fdd_path=fdd_path)

        console.print()
        console.print(Markdown(answer_text))
        console.print()
    except SystemExit:
        raise
    except DailyQuotaExceededError as exc:
        _fail(str(exc))
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(str(exc))


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.option("--use-case", "use_case", required=True, help="Proposed feature or change to estimate.")
@click.option(
    "--doc",
    "doc_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Design doc path (defaults to fdd from .historian.yml or docs/FDD.md).",
)
def estimate(repo_path: Path, use_case: str, doc_path: Path | None) -> None:
    """Estimate which modules and FDD sections a use case would affect."""
    try:
        repo = _validate_repo(repo_path)
        agent_config = _load_agent_config_or_fail(repo)
        resolved_doc = _resolve_fdd_path(doc_path, agent_config, repo)

        if not resolved_doc.exists():
            _fail(
                f"Design document not found: {resolved_doc}. "
                "Run `historian bootstrap --repo .` first."
            )

        _validate_api_key()
        fdd_text = resolved_doc.read_text(encoding="utf-8")
        modules = load_module_summaries(repo)
        slug = _safe_ref(use_case)[:80].strip("_") or "use_case"

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task("Estimating impact...", total=None)
            result = estimate_use_case(use_case, fdd_text, modules)
            output_path = render_estimate(use_case, result, repo, slug=slug)

        console.print(f"[green]Wrote estimate:[/green] {output_path.resolve()}")
    except SystemExit:
        raise
    except DailyQuotaExceededError as exc:
        _fail(str(exc))
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(str(exc))


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
def agent(repo_path: Path) -> None:
    """Run the full historian loop for CI context, or print local status."""
    try:
        repo = _validate_repo(repo_path)
        agent_config = _load_agent_config_or_fail(repo)
        context = detect_agent_context()
        if context.ci_mode.value != "local":
            _validate_api_key()
        run_agent(repo, agent_config, context)
    except subprocess.CalledProcessError as exc:
        _fail(f"Git command failed (exit {exc.returncode}).")
    except GitHubError as exc:
        _fail(str(exc))
    except SlackWebhookError as exc:
        _fail(str(exc))
    except ValueError as exc:
        _fail(str(exc))
    except SystemExit:
        raise
    except DailyQuotaExceededError as exc:
        _fail(str(exc))
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(str(exc))


@main.command()
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite an existing .historian.yml.",
)
def init(repo_path: Path, force: bool) -> None:
    """Write a commented .historian.yml agent-config template into the repo."""
    try:
        repo = _validate_repo(repo_path)
        config_path = repo / ".historian.yml"

        if config_path.exists() and not force:
            _fail(
                f"{config_path} already exists. Use --force to overwrite, "
                "or edit the file in place."
            )

        config_path.write_text(config_template(), encoding="utf-8")
        console.print(f"[green]Wrote agent config:[/green] {config_path.resolve()}")
        console.print("")
        console.print("[bold]Autonomy modes[/bold]")
        for mode, description in MODE_DESCRIPTIONS.items():
            console.print(f"  [cyan]{mode}[/cyan] — {description}")
    except SystemExit:
        raise
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(str(exc))


if __name__ == "__main__":
    main()
