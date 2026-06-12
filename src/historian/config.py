"""Configuration loading for historian."""

import os

from dotenv import load_dotenv

load_dotenv()


def get_anthropic_api_key() -> str | None:
    """Return the Anthropic API key from environment, or None if unset."""
    return os.getenv("ANTHROPIC_API_KEY")
