"""Agent configuration loaded from .historian.yml in the target repo."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_MODES = frozenset({"observer", "editor", "librarian"})
CONFIG_FILENAME = ".historian.yml"

MODE_DESCRIPTIONS: dict[str, str] = {
    "observer": "Report only — never edits docs.",
    "editor": "Auto-fix green drift, propose yellow, escalate red.",
    "librarian": "Maintain the whole doc tree; humans review weekly digests.",
}


@dataclass
class AgentConfig:
    mode: str = "observer"
    paths: list[str] = field(default_factory=list)
    fdd: str = "docs/FDD.md"
    slack_webhook: str = ""


def _validate_mode(mode: str) -> str:
    normalized = mode.strip().lower()
    if normalized not in VALID_MODES:
        valid = ", ".join(sorted(VALID_MODES))
        raise ValueError(
            f"Invalid agent mode {mode!r} in {CONFIG_FILENAME}. "
            f"Expected one of: {valid}."
        )
    return normalized


def _parse_config_data(data: Any) -> AgentConfig:
    if data is None:
        return AgentConfig()
    if not isinstance(data, dict):
        raise ValueError(f"{CONFIG_FILENAME} must be a YAML mapping at the top level.")

    mode = _validate_mode(str(data.get("mode", "observer")))
    raw_paths = data.get("paths", [])
    if raw_paths is None:
        raw_paths = []
    if not isinstance(raw_paths, list):
        raise ValueError(f"{CONFIG_FILENAME}: 'paths' must be a list of path prefixes.")
    paths = [str(path).strip() for path in raw_paths if str(path).strip()]

    fdd = str(data.get("fdd", "docs/FDD.md")).strip() or "docs/FDD.md"
    slack_webhook = str(data.get("slack_webhook", "") or "").strip()

    return AgentConfig(
        mode=mode,
        paths=paths,
        fdd=fdd,
        slack_webhook=slack_webhook,
    )


def load_agent_config(repo_path: str | Path) -> AgentConfig:
    """Load agent config from repo root, or return defaults when absent."""
    config_path = Path(repo_path).resolve() / CONFIG_FILENAME
    if not config_path.exists():
        return AgentConfig()

    raw = config_path.read_text(encoding="utf-8")
    if not raw.strip():
        return AgentConfig()

    data = yaml.safe_load(raw)
    return _parse_config_data(data)


def config_template() -> str:
    """Return a commented .historian.yml template for historian init."""
    return """\
# Historian agent configuration
# https://github.com/jomiarockiasamy/historian

# Autonomy mode:
#   observer  — report only, never edits docs
#   editor    — auto-fix green drift, propose yellow, escalate red
#   librarian — maintain the whole doc tree; humans review weekly digests
mode: observer

# Default path prefixes for read / fact-check (--path-filter overrides)
paths: []
# Example:
# paths:
#   - src/main/
#   - src/main/webapp/

# Default design doc for fact-check (--doc overrides)
fdd: docs/FDD.md

# Optional Slack incoming webhook for weekly digests (Phase 7)
slack_webhook: ""
"""
