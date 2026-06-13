"""Compose and post Slack release digests from historian docs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

RISK_ORDER = {"high": 0, "medium": 1, "low": 2}
DRIFT_EMOJI = {"green": "🟢", "yellow": "🟡", "red": "🔴"}
COMMIT_ROW_PATTERN = re.compile(
    r"^\|\s*`([0-9a-f]{7,40})`\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|$",
    re.IGNORECASE,
)
DRIFT_ROW_PATTERN = re.compile(
    r"^\|\s*([^|]+?)\s*\|\s*(🟢|🟡|🔴)\s*\|",
)


class SlackWebhookError(RuntimeError):
    """Slack incoming webhook request failed."""


@dataclass(frozen=True)
class CommitHighlight:
    sha: str
    risk: str
    headline: str


@dataclass(frozen=True)
class DriftCounts:
    green: int = 0
    yellow: int = 0
    red: int = 0


@dataclass(frozen=True)
class HealingCounts:
    applied: int = 0
    proposed: int = 0
    escalated: int = 0


@dataclass(frozen=True)
class DigestContent:
    headline: str
    commits: list[CommitHighlight]
    drift: DriftCounts
    healing: HealingCounts | None
    chapter_path: Path | None
    drift_report_path: Path | None


def _latest_file(directory: Path, pattern: str = "*.md") -> Path | None:
    if not directory.is_dir():
        return None
    files = sorted(directory.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _parse_chapter_headline(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return "Latest release"


def _parse_chapter_commits(text: str) -> list[CommitHighlight]:
    commits: list[CommitHighlight] = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("| SHA |"):
            in_table = True
            continue
        if in_table and line.startswith("| ---"):
            continue
        if in_table and line.startswith("|"):
            match = COMMIT_ROW_PATTERN.match(line.strip())
            if match:
                commits.append(
                    CommitHighlight(
                        sha=match.group(1)[:7],
                        risk=match.group(3).strip().lower(),
                        headline=match.group(4).strip(),
                    )
                )
            continue
        if in_table and not line.startswith("|"):
            break
    return commits


def _top_commits_by_risk(commits: list[CommitHighlight], limit: int = 3) -> list[CommitHighlight]:
    ranked = sorted(
        commits,
        key=lambda commit: (
            RISK_ORDER.get(commit.risk, 2),
            commit.headline,
        ),
    )
    return ranked[:limit]


def _parse_drift_counts(text: str) -> DriftCounts:
    counts = DriftCounts()
    for line in text.splitlines():
        match = DRIFT_ROW_PATTERN.match(line.strip())
        if not match:
            continue
        emoji = match.group(2)
        if emoji == "🟢":
            counts = DriftCounts(green=counts.green + 1, yellow=counts.yellow, red=counts.red)
        elif emoji == "🟡":
            counts = DriftCounts(green=counts.green, yellow=counts.yellow + 1, red=counts.red)
        elif emoji == "🔴":
            counts = DriftCounts(green=counts.green, yellow=counts.yellow, red=counts.red + 1)
    return counts


def _load_healing_counts(docs_dir: Path) -> HealingCounts | None:
    healing_path = docs_dir / "drift_healing.json"
    if not healing_path.is_file():
        return None
    try:
        data = json.loads(healing_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return HealingCounts(
        applied=int(data.get("applied", 0)),
        proposed=int(data.get("proposed", 0)),
        escalated=int(data.get("escalated", 0)),
    )


def write_healing_counts(output_dir: Path, healing: HealingCounts) -> Path:
    docs_dir = Path(output_dir) / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    path = docs_dir / "drift_healing.json"
    path.write_text(
        json.dumps(
            {
                "applied": healing.applied,
                "proposed": healing.proposed,
                "escalated": healing.escalated,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def compose_digest(repo: Path) -> DigestContent:
    """Build digest content from the latest chapter and drift report."""
    docs_dir = repo / "docs"
    chapter_path = _latest_file(docs_dir / "chapters")
    drift_path = _latest_file(docs_dir, pattern="drift_report.md")
    if drift_path is None:
        drift_path = docs_dir / "drift_report.md" if (docs_dir / "drift_report.md").is_file() else None

    headline = "Latest release"
    commits: list[CommitHighlight] = []
    if chapter_path and chapter_path.is_file():
        chapter_text = chapter_path.read_text(encoding="utf-8")
        headline = _parse_chapter_headline(chapter_text)
        commits = _top_commits_by_risk(_parse_chapter_commits(chapter_text))

    drift = DriftCounts()
    if drift_path and drift_path.is_file():
        drift = _parse_drift_counts(drift_path.read_text(encoding="utf-8"))

    healing = _load_healing_counts(docs_dir)

    return DigestContent(
        headline=headline,
        commits=commits,
        drift=drift,
        healing=healing,
        chapter_path=chapter_path,
        drift_report_path=drift_path if drift_path and drift_path.is_file() else None,
    )


def format_slack_message(content: DigestContent) -> str:
    lines = [
        "📜 *Historian digest*",
        "",
        f"*Release:* {content.headline}",
        "",
    ]

    if content.commits:
        lines.append("*Top commits:*")
        for commit in content.commits:
            lines.append(f"• ({commit.risk}) `{commit.sha}` {commit.headline}")
        lines.append("")

    lines.append(
        "*Drift:* "
        f"🟢 {content.drift.green}   "
        f"🟡 {content.drift.yellow}   "
        f"🔴 {content.drift.red}"
    )

    if content.healing is not None:
        healing = content.healing
        lines.append(
            "*FDD healing:* "
            f"applied {healing.applied}, "
            f"proposed {healing.proposed}, "
            f"escalated {healing.escalated}"
        )

    return "\n".join(lines).strip()


def post_slack_webhook(webhook_url: str, text: str) -> None:
    """Post a plain-text message to a Slack incoming webhook."""
    response = requests.post(
        webhook_url,
        json={"text": text},
        timeout=30,
    )
    if response.status_code >= 400:
        raise SlackWebhookError(
            f"Slack webhook failed: HTTP {response.status_code} {response.text[:200]}"
        )


def resolve_webhook(
    cli_webhook: str | None,
    config_webhook: str,
    env_webhook: str | None = None,
) -> str:
    for candidate in (cli_webhook, env_webhook, config_webhook):
        value = str(candidate or "").strip()
        if value:
            return value
    return ""
