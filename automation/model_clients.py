"""Provider adapters for report drafting and review models.

The workflow treats model providers as interchangeable at the orchestration
level. Each adapter exposes text generation and structured JSON generation, but
provider-specific request details remain isolated in this module. This makes it
reasonable to change the writer model, reviewer model, or second-reviewer model
through repository variables without rewriting the workflow logic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from common import WorkflowError


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for one model call in the drafting workflow."""

    provider: str
    model: str
    reasoning_effort: str = "medium"
    max_output_tokens: int = 6000


class ModelClient:
    """Dispatch model calls to the configured provider adapter."""

    def generate_text(self, config: ModelConfig, system_prompt: str, user_prompt: str) -> str:
        """Generate plain text from the configured provider."""

        provider = normalize_provider(config.provider)
        if provider == "openai":
            return OpenAIAdapter().generate_text(config, system_prompt, user_prompt)
        if provider == "anthropic":
            return AnthropicAdapter().generate_text(config, system_prompt, user_prompt)
        raise WorkflowError(f"Unsupported model provider: {config.provider!r}")

    def generate_json(self, config: ModelConfig, system_prompt: str, user_prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Generate schema-constrained JSON from the configured provider."""

        provider = normalize_provider(config.provider)
        if provider == "openai":
            return OpenAIAdapter().generate_json(config, system_prompt, user_prompt, schema)
        if provider == "anthropic":
            return AnthropicAdapter().generate_json(config, system_prompt, user_prompt, schema)
        raise WorkflowError(f"Unsupported model provider: {config.provider!r}")


class OpenAIAdapter:
    """Adapter for OpenAI Responses API models."""

    def __init__(self) -> None:
        """Import the SDK lazily so tests can run without installed packages."""

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise WorkflowError("The openai package is required for provider 'openai'.") from exc
        self.client = OpenAI()

    def generate_text(self, config: ModelConfig, system_prompt: str, user_prompt: str) -> str:
        """Call OpenAI for free-form text output."""

        response = self.client.responses.create(
            model=config.model,
            input=[
                {"role": "developer", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            reasoning={"effort": config.reasoning_effort},
            max_output_tokens=config.max_output_tokens,
        )
        return extract_openai_text(response)

    def generate_json(self, config: ModelConfig, system_prompt: str, user_prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Call OpenAI with JSON Schema constrained output."""

        response = self.client.responses.create(
            model=config.model,
            input=[
                {"role": "developer", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            reasoning={"effort": config.reasoning_effort},
            max_output_tokens=config.max_output_tokens,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "report_workflow_output",
                    "strict": True,
                    "schema": schema,
                }
            },
        )
        return parse_json_text(extract_openai_text(response), "OpenAI structured response")


class AnthropicAdapter:
    """Adapter for Anthropic Claude Messages API models."""

    def __init__(self) -> None:
        """Import the SDK lazily so OpenAI-only runs do not need Anthropic loaded."""

        try:
            import anthropic
        except ImportError as exc:
            raise WorkflowError("The anthropic package is required for provider 'anthropic'.") from exc
        self.client = anthropic.Anthropic()

    def generate_text(self, config: ModelConfig, system_prompt: str, user_prompt: str) -> str:
        """Call Anthropic for free-form text output."""

        response = self.client.messages.create(
            model=config.model,
            max_tokens=config.max_output_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return extract_anthropic_text(response)

    def generate_json(self, config: ModelConfig, system_prompt: str, user_prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Call Anthropic with JSON Schema constrained output."""

        response = self.client.messages.create(
            model=config.model,
            max_tokens=config.max_output_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": schema,
                }
            },
        )
        return parse_json_text(extract_anthropic_text(response), "Anthropic structured response")


def normalize_provider(provider: str) -> str:
    """Normalize common provider spellings used in repository variables."""

    normalized = provider.strip().lower()
    if normalized in {"openai", "open-ai", "chatgpt"}:
        return "openai"
    if normalized in {"anthropic", "claude", "fable"}:
        return "anthropic"
    return normalized


def extract_openai_text(response: Any) -> str:
    """Extract output text from an OpenAI response object."""

    status = getattr(response, "status", None)
    if status == "incomplete":
        details = getattr(response, "incomplete_details", None)
        raise WorkflowError(f"OpenAI response was incomplete: {details}")

    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()
    raise WorkflowError("OpenAI response did not contain output text.")


def extract_anthropic_text(response: Any) -> str:
    """Extract concatenated text blocks from an Anthropic response object."""

    content_blocks = getattr(response, "content", None)
    if not isinstance(content_blocks, list):
        raise WorkflowError("Anthropic response did not contain content blocks.")

    text_parts: list[str] = []
    for block in content_blocks:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            text_parts.append(text)

    output_text = "\n".join(text_parts).strip()
    if not output_text:
        raise WorkflowError("Anthropic response did not contain text output.")
    return output_text


def parse_json_text(text: str, context: str) -> dict[str, Any]:
    """Parse a model JSON response and enforce that the root value is an object."""

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise WorkflowError(f"{context} was not valid JSON.") from exc

    if not isinstance(parsed, dict):
        raise WorkflowError(f"{context} must be a JSON object.")
    return parsed
