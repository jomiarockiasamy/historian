"""AI interpretation layer with multi-provider LLM support."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import anthropic
from anthropic import AsyncAnthropic, RateLimitError as AnthropicRateLimitError

from historian.config import (
    get_anthropic_api_key,
    get_groq_api_key,
    get_llm_daily_token_budget,
    get_llm_max_concurrent,
    get_llm_model,
    get_llm_provider,
)
from historian.git_extractor import CommitRecord

try:
    from openai import AsyncOpenAI, OpenAI, RateLimitError as OpenAIRateLimitError
except ImportError:  # pragma: no cover
    AsyncOpenAI = None  # type: ignore[misc, assignment]
    OpenAI = None  # type: ignore[misc, assignment]
    OpenAIRateLimitError = Exception  # type: ignore[misc, assignment]

ANTHROPIC_DEFAULT_MODEL = "claude-sonnet-4-6"
GROQ_DEFAULT_MODEL = "llama-3.3-70b-versatile"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
HISTORIAN_SYSTEM = (
    "You are a precise codebase historian. Follow output format instructions exactly."
)

CACHE_DIR = Path(".historian-cache")
MAX_RATE_LIMIT_RETRIES = 5
BASE_BACKOFF_SECONDS = 1.0
MAX_SHORT_RETRY_SECONDS = 120.0

_RETRY_DELAY_PATTERN = re.compile(
    r"try again in (?:(?:(\d+)m)?(\d+(?:\.\d+)?)s|(\d+(?:\.\d+)?)\s*(?:seconds?|sec))",
    re.IGNORECASE,
)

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
VALID_CONFIDENCE_LEVELS = frozenset({"high", "low"})
VALID_DRIFT_STATUSES = frozenset({"green", "yellow", "red"})

_anthropic_sync: anthropic.Anthropic | None = None
_anthropic_async: AsyncAnthropic | None = None
_groq_sync: Any = None
_groq_async: Any = None


class DailyQuotaExceededError(RuntimeError):
    """Raised when the provider daily token/request quota is exhausted."""

    def __init__(self, cached_count: int, message: str | None = None) -> None:
        self.cached_count = cached_count
        super().__init__(
            message
            or (
                f"Daily token quota reached; re-run tomorrow, "
                f"{cached_count} commit(s) already cached."
            )
        )


def set_cache_dir(cache_dir: str | Path) -> None:
    """Point the commit summary cache at a specific directory."""
    global CACHE_DIR
    CACHE_DIR = Path(cache_dir)


def _reset_clients_for_tests() -> None:
    """Clear cached SDK clients (used by tests)."""
    global _anthropic_sync, _anthropic_async, _groq_sync, _groq_async
    _anthropic_sync = None
    _anthropic_async = None
    _groq_sync = None
    _groq_async = None


def _resolve_model(provider: str | None = None) -> str:
    override = get_llm_model()
    if override:
        return override
    active = provider or get_llm_provider()
    if active == "groq":
        return GROQ_DEFAULT_MODEL
    return ANTHROPIC_DEFAULT_MODEL


def _cached_commit_count() -> int:
    if not CACHE_DIR.exists():
        return 0
    return len(list(CACHE_DIR.glob("*.json")))


PROMPT_OVERHEAD_CHARS = 800


def estimate_commit_prompt_chars(commit: CommitRecord) -> int:
    """Estimate prompt size for one commit summary (truncated diff + message + template)."""
    groups = commit.file_groups or {}
    extra = 0
    if groups.get("jsp"):
        extra += 120
    if groups.get("config"):
        extra += 120
    return (
        len(commit.diff_text or "")
        + len(commit.message or "")
        + PROMPT_OVERHEAD_CHARS
        + extra
    )


def estimate_run_prompt_usage(
    commits: list[CommitRecord],
    *,
    use_cache: bool = True,
) -> dict[str, int]:
    """Estimate total prompt size for summarizing a commit batch."""
    uncached: list[CommitRecord] = []
    cached_in_run = 0
    for commit in commits:
        if use_cache and _read_cache(commit.sha) is not None:
            cached_in_run += 1
        else:
            uncached.append(commit)

    commit_chars = sum(estimate_commit_prompt_chars(commit) for commit in uncached)
    release_chars = 500 + (len(commits) * 100) if commits else 0
    total_chars = commit_chars + release_chars
    return {
        "chars": total_chars,
        "tokens": max(1, total_chars // 4),
        "uncached": len(uncached),
        "cached_in_run": cached_in_run,
        "total_commits": len(commits),
    }


def _get_anthropic_sync() -> anthropic.Anthropic:
    global _anthropic_sync
    if _anthropic_sync is None:
        api_key = get_anthropic_api_key()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _anthropic_sync = anthropic.Anthropic(api_key=api_key)
    return _anthropic_sync


def _get_anthropic_async() -> AsyncAnthropic:
    global _anthropic_async
    if _anthropic_async is None:
        api_key = get_anthropic_api_key()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _anthropic_async = AsyncAnthropic(api_key=api_key)
    return _anthropic_async


def _get_groq_sync() -> Any:
    global _groq_sync
    if OpenAI is None:
        raise RuntimeError("openai package is required for the groq provider")
    if _groq_sync is None:
        api_key = get_groq_api_key()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        _groq_sync = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    return _groq_sync


def _get_groq_async() -> Any:
    global _groq_async
    if AsyncOpenAI is None:
        raise RuntimeError("openai package is required for the groq provider")
    if _groq_async is None:
        api_key = get_groq_api_key()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        _groq_async = AsyncOpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    return _groq_async


def _error_text(exc: BaseException) -> str:
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None:
        parts.append(str(body))
    message = getattr(exc, "message", None)
    if message is not None:
        parts.append(str(message))
    return " ".join(parts).lower()


def _raw_error_text(exc: BaseException) -> str:
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None:
        parts.append(str(body))
    message = getattr(exc, "message", None)
    if message is not None:
        parts.append(str(message))
    return " ".join(parts)


def parse_provider_retry_seconds(exc: BaseException) -> float | None:
    """Parse a provider-suggested retry delay (e.g. Groq ``try again in 45.5s``)."""
    match = _RETRY_DELAY_PATTERN.search(_raw_error_text(exc))
    if not match:
        return None
    minutes = int(match.group(1) or 0)
    seconds = float(match.group(2) or match.group(3) or 0)
    total = minutes * 60 + seconds
    return total if total > 0 else None


def _is_daily_quota_error(exc: BaseException) -> bool:
    message = _error_text(exc)
    daily_markers = (
        "tokens per day",
        "token quota",
        "daily token",
        "daily quota",
        "day quota",
        "per day",
        "quota exceeded for metric",
        "(tpd)",
        " tpd",
    )
    if "daily" in message and "quota" in message:
        return True
    return any(marker in message for marker in daily_markers) and "minute" not in message


def _is_rate_limit_error(exc: BaseException) -> bool:
    if _is_daily_quota_error(exc):
        return False
    return isinstance(exc, (AnthropicRateLimitError, OpenAIRateLimitError))


def _handle_provider_error(exc: BaseException) -> None:
    if _is_daily_quota_error(exc):
        raise DailyQuotaExceededError(_cached_commit_count(), str(exc)) from exc
    raise exc


def _call_sync_with_backoff(call_factory: Callable[[], str]) -> str:
    delay = BASE_BACKOFF_SECONDS
    did_short_retry = False
    for attempt in range(MAX_RATE_LIMIT_RETRIES):
        try:
            return call_factory()
        except Exception as exc:
            if not did_short_retry:
                retry_seconds = parse_provider_retry_seconds(exc)
                if (
                    retry_seconds is not None
                    and 0 < retry_seconds < MAX_SHORT_RETRY_SECONDS
                ):
                    time.sleep(retry_seconds)
                    did_short_retry = True
                    try:
                        return call_factory()
                    except Exception as retry_exc:
                        exc = retry_exc
            if _is_daily_quota_error(exc):
                _handle_provider_error(exc)
            if not _is_rate_limit_error(exc) or attempt == MAX_RATE_LIMIT_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


async def _call_async_with_backoff(coro_factory: Callable[[], Any]) -> str:
    delay = BASE_BACKOFF_SECONDS
    did_short_retry = False
    for attempt in range(MAX_RATE_LIMIT_RETRIES):
        try:
            return await coro_factory()
        except Exception as exc:
            if not did_short_retry:
                retry_seconds = parse_provider_retry_seconds(exc)
                if (
                    retry_seconds is not None
                    and 0 < retry_seconds < MAX_SHORT_RETRY_SECONDS
                ):
                    await asyncio.sleep(retry_seconds)
                    did_short_retry = True
                    try:
                        return await coro_factory()
                    except Exception as retry_exc:
                        exc = retry_exc
            if _is_daily_quota_error(exc):
                _handle_provider_error(exc)
            if not _is_rate_limit_error(exc) or attempt == MAX_RATE_LIMIT_RETRIES - 1:
                raise
            await asyncio.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def _complete_anthropic_sync(
    prompt: str,
    system: str,
    max_tokens: int,
    json_mode: bool,
) -> str:
    del json_mode  # Anthropic uses prompt discipline only
    client = _get_anthropic_sync()
    kwargs: dict[str, Any] = {
        "model": _resolve_model("anthropic"),
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    parts: list[str] = []
    for block in response.content:
        if block.type == "text":
            parts.append(block.text)
    return "".join(parts)


async def _complete_anthropic_async(
    prompt: str,
    system: str,
    max_tokens: int,
    json_mode: bool,
) -> str:
    del json_mode
    client = _get_anthropic_async()
    kwargs: dict[str, Any] = {
        "model": _resolve_model("anthropic"),
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    response = await client.messages.create(**kwargs)
    parts: list[str] = []
    for block in response.content:
        if block.type == "text":
            parts.append(block.text)
    return "".join(parts)


def _complete_groq_sync(
    prompt: str,
    system: str,
    max_tokens: int,
    json_mode: bool,
) -> str:
    client = _get_groq_sync()
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    kwargs: dict[str, Any] = {
        "model": _resolve_model("groq"),
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


async def _complete_groq_async(
    prompt: str,
    system: str,
    max_tokens: int,
    json_mode: bool,
) -> str:
    client = _get_groq_async()
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    kwargs: dict[str, Any] = {
        "model": _resolve_model("groq"),
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = await client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def _complete(
    prompt: str,
    system: str = "",
    max_tokens: int = 1024,
    json_mode: bool = False,
) -> str:
    """Route a completion request to the configured LLM provider."""

    def _call() -> str:
        if get_llm_provider() == "groq":
            return _complete_groq_sync(prompt, system, max_tokens, json_mode)
        return _complete_anthropic_sync(prompt, system, max_tokens, json_mode)

    return _call_sync_with_backoff(_call)


async def _complete_async(
    prompt: str,
    system: str = "",
    max_tokens: int = 1024,
    json_mode: bool = False,
) -> str:
    """Async variant of _complete for batched commit summarization."""

    async def _call() -> str:
        if get_llm_provider() == "groq":
            return await _complete_groq_async(prompt, system, max_tokens, json_mode)
        return await _complete_anthropic_async(prompt, system, max_tokens, json_mode)

    return await _call_async_with_backoff(_call)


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


def _fallback_summary(commit: CommitRecord) -> dict[str, Any]:
    headline = commit.message.splitlines()[0] if commit.message else "Unknown change"
    return {
        "sha": commit.sha,
        "date": commit.date.strftime("%Y-%m-%d"),
        "headline": headline,
        "meaning": headline,
        "change_type": "other",
        "risk": "low",
        "confidence": "low",
        "affected_areas": [],
        "file_groups": commit.file_groups,
    }


def _normalize_commit_summary(raw: dict[str, Any], commit: CommitRecord) -> dict[str, Any]:
    change_type = str(raw.get("change_type", "other")).lower()
    risk = str(raw.get("risk", "low")).lower()
    confidence = str(raw.get("confidence", "high")).lower()
    affected = raw.get("affected_areas", [])
    if not isinstance(affected, list):
        affected = [str(affected)]

    return {
        "sha": commit.sha,
        "date": commit.date.strftime("%Y-%m-%d"),
        "headline": str(raw.get("headline", commit.message.splitlines()[0])),
        "meaning": str(raw.get("meaning", "")),
        "change_type": change_type if change_type in VALID_CHANGE_TYPES else "other",
        "risk": risk if risk in VALID_RISK_LEVELS else "low",
        "confidence": confidence if confidence in VALID_CONFIDENCE_LEVELS else "high",
        "affected_areas": [str(area) for area in affected],
        "file_groups": commit.file_groups,
    }


def _commit_prompt(
    commit: CommitRecord,
    json_reminder: bool = False,
    pr_context: dict[str, Any] | None = None,
) -> str:
    reminder = (
        "\n\nIMPORTANT: Respond with valid JSON only. No markdown fences or commentary."
        if json_reminder
        else ""
    )
    groups = commit.file_groups or {}
    context_lines: list[str] = []
    if groups.get("jsp"):
        context_lines.append(
            "JSP files are server-rendered UI pages; describe changes in terms of "
            "what the user sees or submits."
        )
    if groups.get("config"):
        context_lines.append(
            "Config files control deployment/runtime behavior; say what the setting controls."
        )
    context_block = ""
    if context_lines:
        context_block = "\n".join(context_lines) + "\n\n"

    pr_block = ""
    if pr_context:
        review_comments = pr_context.get("review_comments", [])
        if not isinstance(review_comments, list):
            review_comments = [str(review_comments)]
        review_lines = [f"- {text}" for text in review_comments[:10] if str(text).strip()]
        pr_block = (
            "Pull request context (use this for WHY, not just the diff):\n"
            f"PR title: {pr_context.get('title', '')}\n"
            f"PR description: {pr_context.get('description', '')}\n"
            f"Review discussion:\n"
            f"{chr(10).join(review_lines) if review_lines else '(none)'}\n\n"
        )

    file_groups_text = json.dumps(groups, indent=2) if groups else "{}"
    return (
        "Analyze this git commit and respond with STRICT JSON only (no markdown fences).\n"
        "Required keys:\n"
        '- "headline": one sentence describing functional meaning (not line-by-line)\n'
        '- "meaning": 2-4 sentences on behavior change and why it matters\n'
        '- "change_type": one of feature, fix, refactor, config, docs, other\n'
        '- "risk": one of low, medium, high\n'
        '- "confidence": one of high, low (low when the diff\'s intent is ambiguous or '
        "the commit message contradicts the diff)\n"
        '- "affected_areas": list of module/feature names inferred from paths\n'
        f"{context_block}"
        f"{pr_block}"
        f"{reminder}\n\n"
        f"Commit message:\n{commit.message}\n\n"
        f"Files changed:\n{', '.join(commit.files_changed) or '(none)'}\n\n"
        f"File groups:\n{file_groups_text}\n\n"
        f"Diff:\n{commit.diff_text or '(empty)'}"
    )


def _fetch_commit_summary(
    commit: CommitRecord,
    pr_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    attempts = [
        _complete(
            _commit_prompt(commit, json_reminder=False, pr_context=pr_context),
            HISTORIAN_SYSTEM,
            1024,
            json_mode=True,
        ),
        _complete(
            _commit_prompt(commit, json_reminder=True, pr_context=pr_context),
            HISTORIAN_SYSTEM,
            1024,
            json_mode=True,
        ),
    ]
    for text in attempts:
        try:
            return _normalize_commit_summary(_parse_json_response(text), commit)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return _fallback_summary(commit)


async def _fetch_commit_summary_async(
    commit: CommitRecord,
    pr_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    attempts = [
        await _complete_async(
            _commit_prompt(commit, json_reminder=False, pr_context=pr_context),
            HISTORIAN_SYSTEM,
            1024,
            json_mode=True,
        ),
        await _complete_async(
            _commit_prompt(commit, json_reminder=True, pr_context=pr_context),
            HISTORIAN_SYSTEM,
            1024,
            json_mode=True,
        ),
    ]
    for text in attempts:
        try:
            return _normalize_commit_summary(_parse_json_response(text), commit)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return _fallback_summary(commit)


def _enrich_cached_summary(cached: dict[str, Any], commit: CommitRecord) -> dict[str, Any]:
    enriched = dict(cached)
    if "date" not in enriched:
        enriched["date"] = commit.date.strftime("%Y-%m-%d")
    if "file_groups" not in enriched:
        enriched["file_groups"] = commit.file_groups
    return enriched


def resolve_cached_sha(sha: str) -> str:
    """Resolve a full or short SHA to a cached commit hash."""
    normalized = sha.strip().lower()
    if len(normalized) >= 40:
        if _read_cache(normalized) is not None:
            return normalized

    matches = sorted(CACHE_DIR.glob(f"{normalized}*.json"))
    if len(matches) == 1:
        return matches[0].stem
    if len(matches) > 1:
        raise ValueError(f"Ambiguous SHA prefix {sha!r}; use a longer prefix.")
    raise ValueError(f"No cached summary found for commit {sha!r}.")


def append_author_answer(sha: str, text: str) -> dict[str, Any]:
    """Append an author answer to a commit's cache JSON."""
    full_sha = resolve_cached_sha(sha)
    cached = _read_cache(full_sha)
    if cached is None:
        raise ValueError(f"No cached summary found for commit {sha!r}.")

    updated = dict(cached)
    updated["author_answer"] = text.strip()
    updated["answered_at"] = datetime.now(timezone.utc).isoformat()
    _write_cache(full_sha, updated)
    return updated


def _commit_question_prompt(commit: CommitRecord, summary: dict[str, Any]) -> str:
    return (
        "Write one specific, answerable question about the intent of this git change.\n"
        "The question must be a single sentence, not rhetorical, and something the "
        "author can answer in one or two sentences.\n"
        "Respond with STRICT JSON only: {\"question\": \"...\"}\n\n"
        f"Commit message:\n{commit.message}\n\n"
        f"Headline: {summary.get('headline', '')}\n"
        f"Meaning: {summary.get('meaning', '')}\n\n"
        f"Diff:\n{commit.diff_text or '(empty)'}"
    )


def generate_commit_question(commit: CommitRecord, summary: dict[str, Any]) -> str:
    """Ask the model for one specific question about an ambiguous high-risk commit."""
    attempts = [
        _complete(
            _commit_question_prompt(commit, summary),
            HISTORIAN_SYSTEM,
            256,
            json_mode=True,
        ),
        _complete(
            _commit_question_prompt(commit, summary)
            + "\n\nIMPORTANT: Respond with valid JSON only.",
            HISTORIAN_SYSTEM,
            256,
            json_mode=True,
        ),
    ]
    for text in attempts:
        try:
            parsed = _parse_json_response(text)
            question = str(parsed.get("question", "")).strip()
            if question:
                return question
        except (json.JSONDecodeError, TypeError, ValueError):
            continue

    headline = summary.get("headline", "this change")
    return f"What problem were you solving with {headline}?"


def _preserve_author_fields(
    summary: dict[str, Any],
    existing: dict[str, Any] | None,
) -> dict[str, Any]:
    if not existing:
        return summary
    merged = dict(summary)
    for key in ("author_answer", "answered_at"):
        if key in existing and existing[key]:
            merged[key] = existing[key]
    return merged


def summarize_commit(
    commit: CommitRecord,
    *,
    use_cache: bool = True,
    pr_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize a single commit, using the on-disk cache when available."""
    existing = _read_cache(commit.sha)
    if use_cache and pr_context is None and existing is not None:
        return _enrich_cached_summary(existing, commit)

    summary = _fetch_commit_summary(commit, pr_context=pr_context)
    summary = _preserve_author_fields(summary, existing)
    _write_cache(commit.sha, summary)
    return summary


async def _summarize_commits_batch(
    commits: list[CommitRecord],
    *,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(get_llm_max_concurrent())
    results: list[dict[str, Any] | None] = [None] * len(commits)

    async def _one(index: int, commit: CommitRecord) -> None:
        existing = _read_cache(commit.sha)
        if use_cache and existing is not None:
            results[index] = _enrich_cached_summary(existing, commit)
            return

        async with semaphore:
            summary = await _fetch_commit_summary_async(commit)
            summary = _preserve_author_fields(summary, existing)
            _write_cache(commit.sha, summary)
            results[index] = summary

    await asyncio.gather(*[_one(i, commit) for i, commit in enumerate(commits)])
    return [result for result in results if result is not None]


def summarize_commits(
    commits: list[CommitRecord],
    *,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Summarize many commits with polite concurrency and disk caching."""
    if not commits:
        return []
    return asyncio.run(_summarize_commits_batch(commits, use_cache=use_cache))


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
        line = (
            f"- {_short_sha(summary.get('sha', ''))}: "
            f"{summary.get('headline', '')} ({summary.get('change_type', 'other')}, "
            f"risk {summary.get('risk', 'low')}, confidence {summary.get('confidence', 'high')})"
        )
        author_answer = str(summary.get("author_answer", "") or "").strip()
        if author_answer:
            answered_at = str(summary.get("answered_at", "") or "").strip()
            when = f" (answered {answered_at})" if answered_at else ""
            line += f" Author answer{when}: {author_answer}"
        lines.append(line)
    return "\n".join(lines)


def summarize_release(
    commit_summaries: list[dict[str, Any]],
    from_ref: str,
    to_ref: str,
    file_group_stats: dict[str, Any],
) -> str:
    """Return a markdown release chapter from precomputed commit summaries."""
    prompt = _release_prompt(commit_summaries, from_ref, to_ref, file_group_stats)
    text = _complete(prompt, HISTORIAN_SYSTEM, max_tokens=2048, json_mode=True)

    try:
        release_json = _parse_json_response(text)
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
            sections.append(f"- `{_short_sha(sha)}` {summary.get('headline', 'Change')}")
        sections.append("")

    return "\n".join(sections).strip() + "\n"


def _split_design_doc(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    matches = list(re.finditer(r"^##\s+(.+)$", text, flags=re.MULTILINE))
    if not matches:
        return [("Overview", text.strip())]

    preamble = text[: matches[0].start()].strip()
    first_heading = matches[0].group(1).strip()
    if preamble and first_heading.lower() != "overview":
        sections.append(("Overview", preamble))

    for index, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append((heading, body))

    return sections


def _drift_prompt(
    sections: list[tuple[str, str]],
    release_summary_md: str,
    json_reminder: bool = False,
) -> str:
    payload = [{"heading": heading, "body": body} for heading, body in sections]
    reminder = (
        "\n\nIMPORTANT: Respond with valid JSON only. No markdown fences or commentary."
        if json_reminder
        else ""
    )
    return (
        "Compare each design-doc section against the release summary.\n"
        "Classify drift per section:\n"
        "- green: no contradiction; changes are consistent with or unrelated to the section\n"
        "- yellow: partial overlap, ambiguity, or minor gap needing human review\n"
        "- red: release summary clearly contradicts the section (wrong feature, removed "
        "capability, different technology, etc.)\n\n"
        "Use green or red when clearly applicable. Reserve yellow for genuinely unclear cases.\n"
        "For green sections that need only a minor wording update to stay accurate, and for "
        "all yellow sections, include proposed_text: the rewritten section body (no ## heading) "
        "in the same tone and format as the original. Omit proposed_text for green sections "
        "that need no edit and for all red sections.\n\n"
        "Respond with STRICT JSON only using this schema:\n"
        '{"sections": [{"heading": "<exact heading>", "status": "green|yellow|red", '
        '"reason": "one sentence", "evidence_commits": ["shortsha"], '
        '"proposed_text": "optional rewritten section body"}]}\n'
        "Include one entry per design section. Use 7-character SHAs in evidence_commits.\n"
        f"{reminder}\n\n"
        f"Design sections:\n{json.dumps(payload, indent=2)}\n\n"
        f"Release summary:\n{release_summary_md}"
    )


def _normalize_drift_results(
    parsed: Any,
    sections: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    if isinstance(parsed, dict):
        if "sections" in parsed:
            parsed = parsed["sections"]
        elif "results" in parsed:
            parsed = parsed["results"]
    if not isinstance(parsed, list):
        raise ValueError("expected a JSON list of drift results")

    by_heading = {heading: body for heading, body in sections}
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()

    for item in parsed:
        if not isinstance(item, dict):
            continue
        heading = str(item.get("heading", "")).strip()
        if not heading:
            continue
        status = str(item.get("status", "yellow")).lower()
        evidence = item.get("evidence_commits", [])
        if not isinstance(evidence, list):
            evidence = [str(evidence)]
        normalized.append(
            {
                "heading": heading,
                "status": status if status in VALID_DRIFT_STATUSES else "yellow",
                "reason": str(item.get("reason", "")),
                "evidence_commits": [str(sha) for sha in evidence if str(sha)],
                "proposed_text": str(item.get("proposed_text", "") or "").strip(),
            }
        )
        seen.add(heading)

    for heading in by_heading:
        if heading not in seen:
            normalized.append(
                {
                    "heading": heading,
                    "status": "yellow",
                    "reason": "No classification returned for this section.",
                    "evidence_commits": [],
                    "proposed_text": "",
                }
            )
    return normalized


def check_drift(design_doc_text: str, release_summary_md: str) -> list[dict[str, Any]]:
    """Classify each design-doc section against a release summary."""
    sections = _split_design_doc(design_doc_text)
    attempts = [
        _complete(
            _drift_prompt(sections, release_summary_md, json_reminder=False),
            HISTORIAN_SYSTEM,
            max_tokens=2048,
            json_mode=True,
        ),
        _complete(
            _drift_prompt(sections, release_summary_md, json_reminder=True),
            HISTORIAN_SYSTEM,
            max_tokens=2048,
            json_mode=True,
        ),
    ]

    for text in attempts:
        try:
            return _normalize_drift_results(_parse_json_response(text), sections)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue

    return [
        {
            "heading": heading,
            "status": "yellow",
            "reason": "Unable to classify automatically.",
            "evidence_commits": [],
            "proposed_text": "",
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
    prompt = _module_purpose_prompt(module_name, files, samples)
    text = _complete(prompt, HISTORIAN_SYSTEM, max_tokens=1536, json_mode=True)

    try:
        parsed = _parse_json_response(text)
        key_files = parsed.get("key_files", files[:10])
        if not isinstance(key_files, list):
            key_files = [str(key_files)]
        return {
            "purpose": str(parsed.get("purpose", f"Module {module_name}.")),
            "what_it_does": str(parsed.get("what_it_does", parsed.get("purpose", ""))),
            "key_files": [str(path) for path in key_files],
        }
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    return {
        "purpose": f"The {module_name} module groups related source files.",
        "what_it_does": f"It implements functionality under `{module_name}/`.",
        "key_files": files[:10],
    }
