"""Git history extraction utilities using GitPython."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import PurePosixPath

import git

MAX_DIFF_CHARS = 6000
TRUNCATION_MARKER = "...truncated..."

LOCKFILES = frozenset({"package-lock.json", "yarn.lock", "poetry.lock"})
GENERATED_DIR_MARKERS = ("dist/", "build/", "target/", "node_modules/")

SHA_PATTERN = re.compile(r"^[0-9a-f]{7,40}$", re.IGNORECASE)
ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}")

EXTENSION_GROUPS: dict[str, tuple[str, ...]] = {
    "java": (".java",),
    "js": (".js", ".jsx", ".mjs", ".cjs"),
    "jsp": (".jsp",),
    "config": (".xml", ".yml", ".yaml", ".properties", ".json"),
    "docs": (".md", ".txt"),
}


@dataclass
class CommitRecord:
    sha: str
    author: str
    date: datetime
    message: str
    files_changed: list[str]
    diff_text: str
    file_groups: dict[str, list[str]] = field(default_factory=dict)
    noise: bool = False


def _open_repo(repo_path: str) -> git.Repo:
    return git.Repo(repo_path)


def _looks_like_iso_date(ref: str) -> bool:
    if ISO_DATE_PATTERN.match(ref):
        return True
    try:
        datetime.fromisoformat(ref.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def resolve_ref(repo_path: str, ref: str, branch: str = "HEAD") -> str:
    """Resolve a tag, branch, SHA, or ISO date to a commit SHA."""
    repo = _open_repo(repo_path)

    if _looks_like_iso_date(ref):
        sha = repo.git.rev_list("-1", f"--before={ref}", branch)
        if not sha:
            raise ValueError(f"No commit found before {ref!r} on {branch}")
        return sha.strip()

    if SHA_PATTERN.match(ref):
        try:
            return repo.commit(ref).hexsha
        except (git.BadName, ValueError):
            pass

    try:
        return repo.commit(ref).hexsha
    except (git.BadName, ValueError) as exc:
        raise ValueError(f"Unknown ref: {ref!r}") from exc


def group_files(paths: list[str]) -> dict[str, list[str]]:
    """Bucket file paths by extension group."""
    groups: dict[str, list[str]] = {
        "java": [],
        "js": [],
        "jsp": [],
        "config": [],
        "docs": [],
        "other": [],
    }

    for path in paths:
        suffix = PurePosixPath(path).suffix.lower()
        matched = False
        for group, extensions in EXTENSION_GROUPS.items():
            if suffix in extensions:
                groups[group].append(path)
                matched = True
                break
        if not matched:
            groups["other"].append(path)

    return {group: files for group, files in groups.items() if files}


def _is_noise_path(path: str) -> bool:
    basename = PurePosixPath(path).name
    if basename in LOCKFILES:
        return True

    normalized = path.replace("\\", "/")
    for marker in GENERATED_DIR_MARKERS:
        if normalized == marker.rstrip("/") or normalized.startswith(marker):
            return True
        if f"/{marker}" in f"/{normalized}/":
            return True
    return False


def _is_whitespace_only_diff(diff_text: str) -> bool:
    if not diff_text.strip():
        return True

    added: list[str] = []
    removed: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
        elif line.startswith("-") and not line.startswith("---"):
            removed.append(line[1:])

    if not added and not removed:
        return True

    def normalize(line: str) -> str:
        return "".join(line.split())

    return sorted(map(normalize, added)) == sorted(map(normalize, removed))


def is_noise(commit: CommitRecord) -> bool:
    """Return True when a commit only touches noise paths or whitespace-only diffs."""
    if commit.files_changed and all(_is_noise_path(path) for path in commit.files_changed):
        return True
    return _is_whitespace_only_diff(commit.diff_text)


def _truncate_diff_per_file(raw_diff: str) -> str:
    if not raw_diff:
        return ""

    parts = re.split(r"(?=^diff --git )", raw_diff, flags=re.MULTILINE)
    truncated_parts: list[str] = []

    for part in parts:
        part = part.strip("\n")
        if not part:
            continue
        if len(part) <= MAX_DIFF_CHARS:
            truncated_parts.append(part)
            continue
        truncated_parts.append(part[:MAX_DIFF_CHARS] + f"\n{TRUNCATION_MARKER}\n")

    return "\n\n".join(truncated_parts)


def _commit_diff(repo: git.Repo, commit: git.Commit) -> tuple[list[str], str]:
    if commit.parents:
        diff_index = commit.parents[0].diff(commit, create_patch=True)
    else:
        diff_index = commit.diff(git.NULL_TREE, create_patch=True)

    files_changed: list[str] = []
    raw_chunks: list[str] = []

    for diff_item in diff_index:
        path = diff_item.b_path or diff_item.a_path
        if path:
            files_changed.append(path)

        if diff_item.diff:
            try:
                raw_chunks.append(diff_item.diff.decode("utf-8", errors="replace"))
            except AttributeError:
                raw_chunks.append(str(diff_item.diff))

    raw_diff = "\n".join(raw_chunks)
    return files_changed, _truncate_diff_per_file(raw_diff)


def _commit_to_record(repo: git.Repo, commit: git.Commit) -> CommitRecord:
    files_changed, diff_text = _commit_diff(repo, commit)
    record = CommitRecord(
        sha=commit.hexsha,
        author=f"{commit.author.name} <{commit.author.email}>",
        date=commit.committed_datetime,
        message=commit.message.strip() if commit.message else "",
        files_changed=files_changed,
        diff_text=diff_text,
        file_groups=group_files(files_changed),
    )
    record.noise = is_noise(record)
    return record


def extract_commit(repo_path: str, sha: str) -> CommitRecord:
    """Return a single commit record by SHA."""
    repo = _open_repo(repo_path)
    try:
        commit = repo.commit(sha)
    except (git.BadName, ValueError) as exc:
        raise ValueError(f"Unknown commit SHA: {sha!r}") from exc
    return _commit_to_record(repo, commit)


def commit_touches_path_filter(
    files_changed: list[str],
    path_filters: list[str],
) -> bool:
    """Return True if any changed file is under one of the path prefixes."""
    if not path_filters:
        return True

    normalized_paths = [path.replace("\\", "/") for path in files_changed]
    for raw_prefix in path_filters:
        prefix = raw_prefix.replace("\\", "/").strip()
        if not prefix:
            continue
        if not prefix.endswith("/"):
            prefix = f"{prefix}/"
        for path in normalized_paths:
            if path == prefix.rstrip("/") or path.startswith(prefix):
                return True
    return False


def extract_commits(
    repo_path: str,
    from_ref: str,
    to_ref: str,
    branch: str = "HEAD",
    path_filters: list[str] | None = None,
) -> list[CommitRecord]:
    """Return commits in from_ref..to_ref range, oldest first, with per-commit diffs."""
    repo = _open_repo(repo_path)
    from_sha = resolve_ref(repo_path, from_ref, branch)
    to_sha = resolve_ref(repo_path, to_ref, branch)

    if from_sha == to_sha:
        records = [_commit_to_record(repo, repo.commit(to_sha))]
    else:
        commits = list(repo.iter_commits(f"{from_sha}..{to_sha}"))
        commits.reverse()
        records = [_commit_to_record(repo, commit) for commit in commits]

    if path_filters:
        records = [
            record
            for record in records
            if commit_touches_path_filter(record.files_changed, path_filters)
        ]

    return records


def list_tags(repo_path: str) -> list[str]:
    """Return tag names sorted by the tagged commit date (oldest first)."""
    repo = _open_repo(repo_path)
    tags_with_dates: list[tuple[str, datetime]] = []

    for tag_ref in repo.tags:
        tags_with_dates.append((tag_ref.name, tag_ref.commit.committed_datetime))

    tags_with_dates.sort(key=lambda item: item[1])
    return [name for name, _ in tags_with_dates]
