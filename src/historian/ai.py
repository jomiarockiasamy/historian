"""AI interpretation layer using the Anthropic Claude API."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import anthropic
from anthropic import AsyncAnthropic, RateLimitError

from historian.config import get_anthropic_api_key
from historian.git_extractor import CommitRecord

MODEL = "claude-sonnet-4-6"
CACHE_DIR = Path(".historian-cache")
MAX_CONCURRENT = 5
MAX_RATE_LIMIT_RETRIES = 5
BASE_BACKOFF_SECONDS = 1.0

JSON_FENCE_PATTERN = re.compile(
    r"^```(?:json)?\s*\n?(.*?)\n?```\s*$",
    re.DOTALL | re.IGNORECASE,
)

GROUP_LABELS: dict[str, str] = {
    "java": "Java changes",
    "js": "JS changes",
    "jsp": "JSP changes",
    "config": "Config",
}

VALID_CHANGE_TYPES = frozenset({"feature", "fix", "refactor", "config", "docs", "other"})
VALID_RISK_LEVELS = frozenset({"low", "medium", "high"})
VALID_DRIFT_STATUSES = frozenset({"green", "yellow", "red"})

_sync_client: anthropic.Anthropic | None = None
_async_client: AsyncAnthropic | None = None


def _get_sync_client() -> anthropic.Anthropic:
    global _sync_client
    if _sync_client is None:
        api_key = get_anthropic_api_key()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _sync_client = anthropic.Anthropic(api_key=api_key)
    return _sync_client


def _get_async_client() -> AsyncAnthropic:
    global _async_client
    if _async_client is None:
        api_key = get_anthropic_api_key()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _async_client = AsyncAnthropic(api_key=api_key)
    return _async_client


def set_cache_dir(cache_dir: str | Path) -> None:
    """Point the commit summary cache at a specific directory."""
    global CACHE_DIR
    CACHE_DIR = Path(cache_dir)


def _cache_path(sha: str) -> Path:
    return CACHE_DIR / f"{sha}.json"


def _read_cache(sha: str) -> dict[str, Any] | None:
    path = _cache_path(sha)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_cache(sha: str, data: dict[str, Any]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(sha).write_text(json.dumps(data, indent=2), encoding="utf-8")


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    match = JSON_FENCE_PATTERN.match(cleaned)
    if match:
        return match.group(1).strip()

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()

    return cleaned


def _parse_json_response(text: str) -> dict[str, Any]:
    return json.loads(_strip_json_fences(text))


def _extract_text(response: Any) -> str:
    parts: list[str] = []
    for block in response.content:
        if block.type == "text":
            parts.append(block.text)
    return "".join(parts)


def _fallback_summary(commit: CommitRecord) -> dict[str, Any]:
    headline = commit.message.splitlines()[0] if commit.message else "Unknown change"
    return {
        "sha": commit.sha,
        "headline": headline,
        "meaning": headline,
        "change_type": "other",
        "risk": "low",
        "affected_areas": [],
        "file_groups": commit.file_groups,
    }


def _normalize_commit_summary(raw: dict[str, Any], commit: CommitRecord) -> dict[str, Any]:
    change_type = str(raw.get("change_type", "other")).lower()
    risk = str(raw.get("risk", "low")).lower()
    affected = raw.get("affected_areas", [])
    if not isinstance(affected, list):
        affected = [str(affected)]

    return {
        "sha": commit.sha,
        "headline": str(raw.get("headline", commit.message.splitlines()[0])),
        "meaning": str(raw.get("meaning", "")),
        "change_type": change_type if change_type in VALID_CHANGE_TYPES else "other",
        "risk": risk if risk in VALID_RISK_LEVELS else "low",
        "affected_areas": [str(area) for area in affected],
        "file_groups": commit.file_groups,
    }


def _commit_prompt(commit: CommitRecord, json_reminder: bool = False) -> str:
    reminder = (
        "\n\nIMPORTANT: Respond with valid JSON only. No markdown fences or commentary."
        if json_reminder
        else ""
    )
    return (
        "Analyze this git commit and respond with STRICT JSON only (no markdown fences).\n"
        "Required keys:\n"
        '- "headline": one sentence describing functional meaning (not line-by-line)\n'
        '- "meaning": 2-4 sentences on behavior change and why it matters\n'
        '- "change_type": one of feature, fix, refactor, config, docs, other\n'
        '- "risk": one of low, medium, high\n'
        '- "affected_areas": list of module/feature names inferred from paths\n'
        f"{reminder}\n\n"
        f"Commit message:\n{commit.message}\n\n"
        f"Files changed:\n{', '.join(commit.files_changed) or '(none)'}\n\n"
        f"Diff:\n{commit.diff_text or '(empty)'}"
    )


async def _call_with_backoff(coro_factory: Any) -> Any:
    delay = BASE_BACKOFF_SECONDS
    for attempt in range(MAX_RATE_LIMIT_RETRIES):
        try:
            return await coro_factory()
        except RateLimitError:
            if attempt == MAX_RATE_LIMIT_RETRIES - 1:
                raise
            await asyncio.sleep(delay)
            delay *= 2


def _call_sync_with_backoff(call_factory: Any) -> Any:
    delay = BASE_BACKOFF_SECONDS
    for attempt in range(MAX_RATE_LIMIT_RETRIES):
        try:
            return call_factory()
        except RateLimitError:
            if attempt == MAX_RATE_LIMIT_RETRIES - 1:
                raise
            import time

            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def _request_commit_summary(commit: CommitRecord, json_reminder: bool = False) -> str:
    client = _get_sync_client()

    def _call() -> Any:
        return client.messages.create(
            model=MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": _commit_prompt(commit, json_reminder)}],
        )

    response = _call_sync_with_backoff(_call)
    return _extract_text(response)


async def _request_commit_summary_async(
    client: AsyncAnthropic,
    commit: CommitRecord,
    json_reminder: bool = False,
) -> str:
    async def _call() -> Any:
        return await client.messages.create(
            model=MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": _commit_prompt(commit, json_reminder)}],
        )

    response = await _call_with_backoff(_call)
    return _extract_text(response)


def _fetch_commit_summary(commit: CommitRecord) -> dict[str, Any]:
    attempts = [
        _request_commit_summary(commit, json_reminder=False),
        _request_commit_summary(commit, json_reminder=True),
    ]
    for text in attempts:
        try:
            return _normalize_commit_summary(_parse_json_response(text), commit)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return _fallback_summary(commit)


async def _fetch_commit_summary_async(
    client: AsyncAnthropic,
    commit: CommitRecord,
) -> dict[str, Any]:
    attempts = [
        await _request_commit_summary_async(client, commit, json_reminder=False),
        await _request_commit_summary_async(client, commit, json_reminder=True),
    ]
    for text in attempts:
        try:
            return _normalize_commit_summary(_parse_json_response(text), commit)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return _fallback_summary(commit)


def summarize_commit(commit: CommitRecord) -> dict[str, Any]:
    """Summarize a single commit, using the on-disk cache when available."""
    cached = _read_cache(commit.sha)
    if cached is not None:
        return cached

    summary = _fetch_commit_summary(commit)
    _write_cache(commit.sha, summary)
    return summary


async def _summarize_commits_batch(commits: list[CommitRecord]) -> list[dict[str, Any]]:
    client = _get_async_client()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    results: list[dict[str, Any] | None] = [None] * len(commits)

    async def _one(index: int, commit: CommitRecord) -> None:
        cached = _read_cache(commit.sha)
        if cached is not None:
            results[index] = cached
            return

        async with semaphore:
            summary = await _fetch_commit_summary_async(client, commit)
            _write_cache(commit.sha, summary)
            results[index] = summary

    await asyncio.gather(*[_one(i, commit) for i, commit in enumerate(commits)])
    return [result for result in results if result is not None]


def summarize_commits(commits: list[CommitRecord]) -> list[dict[str, Any]]:
    """Summarize many commits with polite concurrency and disk caching."""
    if not commits:
        return []
    return asyncio.run(_summarize_commits_batch(commits))


def _short_sha(sha: str) -> str:
    return sha[:7]


def _release_prompt(
    commit_summaries: list[dict[str, Any]],
    from_ref: str,
    to_ref: str,
    file_group_stats: dict[str, Any],
) -> str:
    lines = [
        "Write a release chapter as STRICT JSON only (no markdown fences).",
        'Required keys: "headline" (string), "narrative" (one paragraph string).',
        f"Release range: {from_ref} .. {to_ref}",
        f"File group stats: {json.dumps(file_group_stats)}",
        "Commit summaries:",
    ]
    for summary in commit_summaries:
        lines.append(
            f"- { _short_sha(summary.get('sha', '')) }: "
            f"{summary.get('headline', '')} ({summary.get('change_type', 'other')})"
        )
    return "\n".join(lines)


def summarize_release(
    commit_summaries: list[dict[str, Any]],
    from_ref: str,
    to_ref: str,
    file_group_stats: dict[str, Any],
) -> str:
    """Return a markdown release chapter from precomputed commit summaries."""
    client = _get_sync_client()

    def _call() -> Any:
        return client.messages.create(
            model=MODEL,
            max_tokens=2048,
            messages=[{"role": "user", "content": _release_prompt(
                commit_summaries, from_ref, to_ref, file_group_stats
            )}],
        )

    response = _call_sync_with_backoff(_call)
    try:
        release_json = _parse_json_response(_extract_text(response))
        headline = str(release_json.get("headline", f"Release {from_ref} to {to_ref}"))
        narrative = str(release_json.get("narrative", ""))
    except (json.JSONDecodeError, TypeError, ValueError):
        headline = f"Release {from_ref} to {to_ref}"
        narrative = f"This release spans {len(commit_summaries)} commits."

    sections = [f"# {headline}", "", narrative, ""]

    grouped: dict[str, list[dict[str, Any]]] = {key: [] for key in GROUP_LABELS}
    for summary in commit_summaries:
        groups = summary.get("file_groups", {})
        group_keys: list[str]
        if isinstance(groups, dict):
            group_keys = [key for key, files in groups.items() if files]
        elif isinstance(groups, list):
            group_keys = groups
        else:
            group_keys = []

        for key in group_keys:
            normalized = str(key).lower()
            if normalized in grouped and summary not in grouped[normalized]:
                grouped[normalized].append(summary)

    for group_key, title in GROUP_LABELS.items():
        entries = grouped.get(group_key, [])
        if not entries:
            continue

        sections.extend([f"## {title}", ""])
        seen: set[str] = set()
        for summary in entries:
            sha = summary.get("sha", "")
            if sha in seen:
                continue
            seen.add(sha)
            sections.append(
                f"- `{_short_sha(sha)}` {summary.get('headline', 'Change')}"
            )
        sections.append("")

    return "\n".join(sections).strip() + "\n"


def _split_design_doc(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    matches = list(re.finditer(r"^##\s+(.+)$", text, flags=re.MULTILINE))
    if not matches:
        return [("Overview", text.strip())]

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("Overview", preamble))

    for index, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append((heading, body))

    return sections


def _drift_prompt(sections: list[tuple[str, str]], release_summary_md: str) -> str:
    payload = [{"heading": heading, "body": body} for heading, body in sections]
    return (
        "Compare design-doc sections against the release summary.\n"
        "Respond with STRICT JSON only: a list of objects with keys "
        '"heading", "status" (green|yellow|red), "reason", "evidence_commits" '
        "(list of short SHAs).\n\n"
        f"Design sections:\n{json.dumps(payload, indent=2)}\n\n"
        f"Release summary:\n{release_summary_md}"
    )


def check_drift(design_doc_text: str, release_summary_md: str) -> list[dict[str, Any]]:
    """Classify each design-doc section against a release summary."""
    sections = _split_design_doc(design_doc_text)
    client = _get_sync_client()

    def _call() -> Any:
        return client.messages.create(
            model=MODEL,
            max_tokens=2048,
            messages=[{"role": "user", "content": _drift_prompt(sections, release_summary_md)}],
        )

    response = _call_sync_with_backoff(_call)
    text = _extract_text(response)

    for attempt_text in (text,):
        try:
            parsed = _parse_json_response(attempt_text)
            if isinstance(parsed, dict) and "sections" in parsed:
                parsed = parsed["sections"]
            if not isinstance(parsed, list):
                raise ValueError("expected a JSON list")

            normalized: list[dict[str, Any]] = []
            for item in parsed:
                status = str(item.get("status", "yellow")).lower()
                evidence = item.get("evidence_commits", [])
                if not isinstance(evidence, list):
                    evidence = [str(evidence)]
                normalized.append(
                    {
                        "heading": str(item.get("heading", "")),
                        "status": status if status in VALID_DRIFT_STATUSES else "yellow",
                        "reason": str(item.get("reason", "")),
                        "evidence_commits": [str(sha) for sha in evidence],
                    }
                )
            return normalized
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    return [
        {
            "heading": heading,
            "status": "yellow",
            "reason": "Unable to classify automatically.",
            "evidence_commits": [],
        }
        for heading, _ in sections
    ]


def _module_purpose_prompt(
    module_name: str,
    files: list[str],
    samples: dict[str, str],
) -> str:
    sample_blocks = []
    for path, content in samples.items():
        sample_blocks.append(f"### {path}\n```\n{content}\n```")
    return (
        f"Analyze module '{module_name}' in a codebase.\n"
        "Respond with STRICT JSON only (no markdown fences) with keys:\n"
        '- "purpose": one paragraph on why this module exists\n'
        '- "what_it_does": one paragraph on runtime behavior and responsibilities\n'
        '- "key_files": list of the most important file paths from the module\n\n'
        f"All files in module ({len(files)} total):\n"
        + "\n".join(f"- {path}" for path in files[:100])
        + "\n\nRepresentative file heads:\n"
        + "\n\n".join(sample_blocks)
    )


def generate_module_purpose(
    module_name: str,
    files: list[str],
    samples: dict[str, str],
) -> dict[str, Any]:
    """Ask the model to reverse-engineer module documentation from file samples."""
    client = _get_sync_client()

    def _call() -> Any:
        return client.messages.create(
            model=MODEL,
            max_tokens=1536,
            messages=[
                {
                    "role": "user",
                    "content": _module_purpose_prompt(module_name, files, samples),
                }
            ],
        )

    response = _call_sync_with_backoff(_call)
    text = _extract_text(response)
    for attempt in (text,):
        try:
            parsed = _parse_json_response(attempt)
            key_files = parsed.get("key_files", files[:10])
            if not isinstance(key_files, list):
                key_files = [str(key_files)]
            return {
                "purpose": str(parsed.get("purpose", f"Module {module_name}.")),
                "what_it_does": str(
                    parsed.get("what_it_does", parsed.get("purpose", ""))
                ),
                "key_files": [str(path) for path in key_files],
            }
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    return {
        "purpose": f"The {module_name} module groups related source files.",
        "what_it_does": f"It implements functionality under `{module_name}/`.",
        "key_files": files[:10],
    }
