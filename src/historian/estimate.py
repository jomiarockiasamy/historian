"""Forward-direction impact estimates from FDD and module docs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from historian.ai import HISTORIAN_SYSTEM, _complete, _parse_json_response

VALID_ESTIMATE_CONFIDENCE = frozenset({"high", "medium", "low"})
DEFAULT_FILE_TYPES = ("java", "js", "jsp", "config")


def _section_body(text: str, heading: str) -> str:
    pattern = rf"^##\s+{re.escape(heading)}\s*$"
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        return ""
    start = match.end()
    next_heading = re.search(r"^##\s+", text[start:], flags=re.MULTILINE)
    end = start + next_heading.start() if next_heading else len(text)
    return text[start:end].strip()


def load_module_summaries(repo: Path) -> list[dict[str, Any]]:
    """Load module name, summaries, and key files from docs/modules/*.md."""
    modules_dir = repo / "docs" / "modules"
    if not modules_dir.is_dir():
        return []

    modules: list[dict[str, Any]] = []
    for module_path in sorted(modules_dir.glob("*.md")):
        text = module_path.read_text(encoding="utf-8")
        title_match = re.search(r"^#\s+Module:\s+(.+)$", text, flags=re.MULTILINE)
        module_name = title_match.group(1).strip() if title_match else module_path.stem
        purpose = _section_body(text, "Purpose")
        what_it_does = _section_body(text, "What it does") or purpose
        key_files: list[str] = []
        for line in _section_body(text, "Key files").splitlines():
            file_match = re.match(r"^-\s+`([^`]+)`", line.strip())
            if file_match:
                key_files.append(file_match.group(1))

        modules.append(
            {
                "module": module_name,
                "purpose": purpose,
                "what_it_does": what_it_does,
                "key_files": key_files,
                "doc_path": str(module_path.relative_to(repo)),
            }
        )
    return modules


def _estimate_prompt(
    use_case: str,
    fdd_text: str,
    modules: list[dict[str, Any]],
    json_reminder: bool = False,
) -> str:
    reminder = (
        "\n\nIMPORTANT: Respond with valid JSON only. No markdown fences or commentary."
        if json_reminder
        else ""
    )
    module_payload = [
        {
            "module": item.get("module"),
            "purpose": item.get("purpose"),
            "what_it_does": item.get("what_it_does"),
            "key_files": item.get("key_files", []),
        }
        for item in modules
    ]
    return (
        "You are planning the impact of a proposed use case on an existing codebase.\n"
        "Use the functional design document and module summaries below.\n"
        "Respond with STRICT JSON only using this schema:\n"
        "{\n"
        '  "affected_modules": [\n'
        '    {"module": "name", "why": "one sentence", "confidence": "high|medium|low"}\n'
        "  ],\n"
        '  "affected_fdd_sections": ["section heading", ...],\n'
        '  "likely_file_types": {\n'
        '    "java": "where Java changes would land",\n'
        '    "js": "...", "jsp": "...", "config": "..."\n'
        "  },\n"
        '  "risks": ["..."],\n'
        '  "open_questions": ["..."]\n'
        "}\n"
        f"{reminder}\n\n"
        f"Use case:\n{use_case.strip()}\n\n"
        f"FDD:\n{fdd_text.strip()}\n\n"
        f"Modules:\n{json.dumps(module_payload, indent=2)}"
    )


def _normalize_estimate(raw: dict[str, Any]) -> dict[str, Any]:
    affected_modules: list[dict[str, str]] = []
    for item in raw.get("affected_modules", []):
        if not isinstance(item, dict):
            continue
        module = str(item.get("module", "")).strip()
        if not module:
            continue
        confidence = str(item.get("confidence", "medium")).lower()
        affected_modules.append(
            {
                "module": module,
                "why": str(item.get("why", "")).strip(),
                "confidence": confidence if confidence in VALID_ESTIMATE_CONFIDENCE else "medium",
            }
        )

    fdd_sections_raw = raw.get("affected_fdd_sections", [])
    if isinstance(fdd_sections_raw, list):
        affected_fdd_sections = [str(section).strip() for section in fdd_sections_raw if str(section).strip()]
    else:
        affected_fdd_sections = [str(fdd_sections_raw).strip()] if str(fdd_sections_raw).strip() else []

    likely_file_types_raw = raw.get("likely_file_types", {})
    likely_file_types: dict[str, str] = {}
    if isinstance(likely_file_types_raw, dict):
        for key, value in likely_file_types_raw.items():
            text = str(value).strip()
            if text:
                likely_file_types[str(key).lower()] = text
    else:
        likely_file_types = {"other": str(likely_file_types_raw).strip()}

    risks_raw = raw.get("risks", [])
    risks = [str(item).strip() for item in risks_raw if str(item).strip()] if isinstance(risks_raw, list) else []

    questions_raw = raw.get("open_questions", [])
    open_questions = (
        [str(item).strip() for item in questions_raw if str(item).strip()]
        if isinstance(questions_raw, list)
        else []
    )

    return {
        "affected_modules": affected_modules,
        "affected_fdd_sections": affected_fdd_sections,
        "likely_file_types": likely_file_types,
        "risks": risks,
        "open_questions": open_questions,
    }


def _fallback_estimate(use_case: str) -> dict[str, Any]:
    return {
        "affected_modules": [],
        "affected_fdd_sections": [],
        "likely_file_types": {},
        "risks": ["Unable to generate an automated estimate for this use case."],
        "open_questions": [f"What is the smallest slice of \"{use_case.strip()}\" to ship first?"],
    }


def estimate_use_case(
    use_case: str,
    fdd_text: str,
    modules: list[dict[str, Any]],
) -> dict[str, Any]:
    """Ask the LLM for a structured impact estimate."""
    attempts = [
        _complete(
            _estimate_prompt(use_case, fdd_text, modules, json_reminder=False),
            HISTORIAN_SYSTEM,
            max_tokens=2048,
            json_mode=True,
        ),
        _complete(
            _estimate_prompt(use_case, fdd_text, modules, json_reminder=True),
            HISTORIAN_SYSTEM,
            max_tokens=2048,
            json_mode=True,
        ),
    ]
    for text in attempts:
        try:
            parsed = _parse_json_response(text)
            if isinstance(parsed, dict):
                return _normalize_estimate(parsed)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return _fallback_estimate(use_case)
