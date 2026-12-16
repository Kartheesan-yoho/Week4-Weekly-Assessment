"""Shared Gemini API client helper for Week 4 Weekly Assessment tasks.

Loads GEMINI_API_KEY and GEMINI_MODEL from a local .env file (or the
Week 4 training environment fallback) without hardcoding any credentials.
Includes lightweight retry logic for transient rate limits.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


def _load_env() -> None:
    """Load environment variables from local .env or sibling training .env."""
    project_root = Path(__file__).resolve().parent
    local_env = project_root / ".env"
    if local_env.exists():
        load_dotenv(local_env, override=False)

    if not os.environ.get("GEMINI_API_KEY"):
        fallback_env = (
            project_root.parent
            / "LLM Fundamentals"
            / "15.12.2026"
            / "Week 4-Day 5_Second Half"
            / ".env"
        )
        if fallback_env.exists():
            load_dotenv(fallback_env, override=False)


_load_env()

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_client() -> genai.Client:
    """Create and return an authenticated Google GenAI client."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and set GEMINI_API_KEY."
        )
    return genai.Client(api_key=api_key)


def generate_text(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    system_instruction: str | None = None,
    temperature: float = 0.0,
    top_p: float | None = None,
    max_output_tokens: int = 1024,
    response_mime_type: str | None = None,
    response_schema: type | None = None,
    max_retries: int = 3,
) -> str:
    """Call Gemini generate_content with optional sampling and structured output settings."""
    client = get_client()

    config_kwargs: dict = {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if top_p is not None:
        config_kwargs["top_p"] = top_p
    if system_instruction is not None:
        config_kwargs["system_instruction"] = system_instruction
    if response_mime_type is not None:
        config_kwargs["response_mime_type"] = response_mime_type
    if response_schema is not None:
        config_kwargs["response_schema"] = response_schema

    config = types.GenerateContentConfig(**config_kwargs)

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            return (response.text or "").strip()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Gemini API call failed after {max_retries} attempts: {last_err}") from last_err
