"""Thin GitHub REST API client for Scribe PR comments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests

API_BASE = "https://api.github.com"
API_VERSION = "2022-11-28"


class GitHubError(RuntimeError):
    """GitHub API request failed."""


def get_github_token() -> str:
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if not token:
        raise GitHubError("GITHUB_TOKEN is not set.")
    return token


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {get_github_token()}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": API_VERSION,
    }


def detect_github_actions_pr() -> tuple[str | None, int | None]:
    """Auto-detect repo slug and PR number from GitHub Actions env."""
    repo_slug = os.getenv("GITHUB_REPOSITORY", "").strip() or None

    explicit = os.getenv("GITHUB_PR_NUMBER", "").strip()
    if explicit.isdigit():
        return repo_slug, int(explicit)

    event_path = os.getenv("GITHUB_EVENT_PATH", "").strip()
    if not event_path:
        return repo_slug, None

    event = load_github_event()
    pull_request = event.get("pull_request")
    if isinstance(pull_request, dict):
        number = pull_request.get("number")
        if isinstance(number, int):
            return repo_slug, number

    return repo_slug, None


def load_github_event() -> dict[str, Any]:
    """Load the GitHub Actions event payload when available."""
    event_path = os.getenv("GITHUB_EVENT_PATH", "").strip()
    if not event_path:
        return {}
    path = Path(event_path)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def get_pr_context(repo_slug: str, pr_number: int) -> dict[str, Any]:
    """Return PR title, description, and review/issue comment texts."""
    pr_url = f"{API_BASE}/repos/{repo_slug}/pulls/{pr_number}"
    response = requests.get(pr_url, headers=_headers(), timeout=30)
    if response.status_code >= 400:
        raise GitHubError(
            f"Failed to fetch PR #{pr_number} from {repo_slug}: "
            f"HTTP {response.status_code} {response.text[:200]}"
        )

    pr = response.json()
    review_comments: list[str] = []

    for endpoint in (
        f"{API_BASE}/repos/{repo_slug}/issues/{pr_number}/comments",
        f"{API_BASE}/repos/{repo_slug}/pulls/{pr_number}/comments",
    ):
        comments_response = requests.get(endpoint, headers=_headers(), timeout=30)
        if comments_response.status_code >= 400:
            continue
        payload = comments_response.json()
        if not isinstance(payload, list):
            continue
        for item in payload:
            body = str(item.get("body", "")).strip()
            if body:
                review_comments.append(body)

    user = pr.get("user") if isinstance(pr.get("user"), dict) else {}
    author = str(user.get("login", "")).strip()

    return {
        "title": str(pr.get("title", "")),
        "description": str(pr.get("body") or ""),
        "review_comments": review_comments,
        "author": author,
    }


def post_pr_comment(repo_slug: str, pr_number: int, body: str) -> None:
    """Post an issue comment on a pull request."""
    url = f"{API_BASE}/repos/{repo_slug}/issues/{pr_number}/comments"
    response = requests.post(
        url,
        headers=_headers(),
        json={"body": body},
        timeout=30,
    )
    if response.status_code >= 400:
        raise GitHubError(
            f"Failed to post PR comment on {repo_slug}#{pr_number}: "
            f"HTTP {response.status_code} {response.text[:200]}"
        )


def format_scribe_pr_comment(
    summary: dict[str, Any],
    *,
    drift_sections: list[str] | None = None,
) -> str:
    """Format a Scribe PR comment (max 6 lines)."""
    areas = summary.get("affected_areas", [])
    if isinstance(areas, list):
        areas_text = ", ".join(str(area) for area in areas) if areas else "—"
    else:
        areas_text = str(areas)

    meaning = str(summary.get("meaning", "")).strip()
    if len(meaning) > 240:
        meaning = meaning[:237].rstrip() + "..."

    lines = [
        "📜 **Scribe** — recorded this change",
        f"**{summary.get('headline', 'Change')}**",
        meaning,
        (
            f"*type: {summary.get('change_type', 'other')} · "
            f"risk: {summary.get('risk', 'low')} · areas: {areas_text}*"
        ),
    ]

    if drift_sections:
        section = drift_sections[0]
        lines.append(
            f"⚠️ This appears to contradict FDD §{section} — "
            "a doc update will be proposed at the next release."
        )

    return "\n".join(lines[:6])


def format_scribe_question_comment(pr_author: str, question: str, short_sha: str) -> str:
    """Format a Scribe follow-up question comment on a PR."""
    mention = pr_author.strip() or "author"
    return (
        f"📜 **Scribe** — question for @{mention}: {question} "
        f'Reply here or run `historian answer --sha {short_sha} --text "..."`.'
    )
