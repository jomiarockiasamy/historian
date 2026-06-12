"""Click CLI entry point for historian."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import click
import git
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from historian import __version__
from historian.ai import (
    check_drift,
    generate_module_purpose,
    set_cache_dir,
    summarize_commits,
    summarize_release,
)
from historian.config import get_anthropic_api_key
from historian.git_extractor import extract_commits, list_tags, resolve_ref
from historian.renderer import (
    render_chapter,
    render_drift_report,
    render_fdd,
    render_module_doc,
    render_start_here,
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
    if not get_anthropic_api_key():
        _fail(
            "ANTHROPIC_API_KEY is not set. "
            "Add it to your environment or a .env file in the working directory."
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


def run_read_pipeline(
    repo: Path,
    from_ref: str,
    to_ref: str,
    branch: str,
    output_dir: Path,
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
        commits = extract_commits(str(repo), from_ref, to_ref, branch)
        progress.update(extract_task, description=f"Extracted {len(commits)} commits")

        meaningful = [commit for commit in commits if not commit.noise]
        skipped = len(commits) - len(meaningful)
        if skipped:
            progress.console.print(
                f"[dim]Filtered {skipped} noise commit(s) (lockfiles, generated, whitespace).[/dim]"
            )

        if not meaningful:
            _fail(f"No meaningful commits found between {from_ref!r} and {to_ref!r}.")

        summarize_task = progress.add_task(
            f"Summarizing {len(meaningful)} commit(s)...",
            total=None,
        )
        commit_summaries = summarize_commits(meaningful)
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
def read(
    repo_path: Path,
    from_ref: str | None,
    to_ref: str,
    branch: str,
    output_dir: Path | None,
) -> None:
    """Extract, summarize, and render a release chapter between two refs."""
    try:
        repo = _validate_repo(repo_path)
        out = output_dir or repo
        start = from_ref or _default_from_ref(repo)
        chapter_path, _, _ = run_read_pipeline(repo, start, to_ref, branch, out)
        console.print(f"[green]Wrote chapter:[/green] {chapter_path.resolve()}")
    except SystemExit:
        raise
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(str(exc))


@main.command("fact-check")
@click.option("--repo", "repo_path", type=click.Path(path_type=Path), required=True)
@click.option("--doc", "doc_path", type=click.Path(path_type=Path), required=True)
@click.option("--from", "from_ref", default=None)
@click.option("--to", "to_ref", default="HEAD", show_default=True)
@click.option("--branch", default="HEAD", show_default=True)
@click.option("--out", "output_dir", type=click.Path(path_type=Path), default=None)
def fact_check(
    repo_path: Path,
    doc_path: Path,
    from_ref: str | None,
    to_ref: str,
    branch: str,
    output_dir: Path | None,
) -> None:
    """Compare a design doc against recent changes and render a drift report."""
    try:
        repo = _validate_repo(repo_path)
        out = output_dir or repo
        start = from_ref or _default_from_ref(repo)

        if not doc_path.exists():
            _fail(f"Design document not found: {doc_path}")
        design_doc_text = doc_path.read_text(encoding="utf-8")

        _, release_summary_md, _ = run_read_pipeline(repo, start, to_ref, branch, out)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            drift_task = progress.add_task("Checking design drift...", total=None)
            drift_results = check_drift(design_doc_text, release_summary_md)
            progress.update(drift_task, description="Drift analysis complete")

            report_task = progress.add_task("Rendering drift report...", total=None)
            report_path = render_drift_report(drift_results, out)
            progress.update(report_task, description="Drift report rendered")

        console.print(f"[green]Wrote drift report:[/green] {report_path.resolve()}")

        if any(item.get("status") == "red" for item in drift_results):
            stderr_console.print(
                "[red]Drift detected:[/red] one or more design sections are contradicted (red)."
            )
            raise SystemExit(1)
    except SystemExit:
        raise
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
        docs_dir = repo / "docs"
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
    except HistorianError as exc:
        _fail(str(exc))
    except Exception as exc:  # noqa: BLE001
        _fail(str(exc))


if __name__ == "__main__":
    main()
