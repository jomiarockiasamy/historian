"""Configuration loading for historian."""

import os

from dotenv import load_dotenv

load_dotenv()

VALID_LLM_PROVIDERS = frozenset({"anthropic", "groq"})


def get_anthropic_api_key() -> str | None:
    """Return the Anthropic API key from environment, or None if unset."""
    return os.getenv("ANTHROPIC_API_KEY")


def get_groq_api_key() -> str | None:
    """Return the Groq API key from environment, or None if unset."""
    return os.getenv("GROQ_API_KEY")


def get_llm_provider() -> str:
    """Return the configured LLM provider (anthropic or groq)."""
    value = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    if value not in VALID_LLM_PROVIDERS:
        return "anthropic"
    return value


def get_llm_model() -> str | None:
    """Optional model override for the active provider."""
    value = os.getenv("LLM_MODEL", "").strip()
    return value or None


def get_llm_max_concurrent() -> int:
    """Return max concurrent LLM requests (default 5)."""
    raw = os.getenv("LLM_MAX_CONCURRENT", "5")
    try:
        return max(1, int(raw))
    except ValueError:
        return 5


def get_llm_daily_token_budget() -> int | None:
    """Return daily token budget guard, or None when disabled (default off)."""
    raw = os.getenv("LLM_DAILY_TOKEN_BUDGET", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    if value <= 0:
        return None
    return value
