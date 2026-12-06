"""Anthropic (Claude) implementation of the text half of LLMProvider, using the `anthropic`
SDK (async client). Anthropic has no embeddings API, so embeddings always come from another
provider via CompositeProvider."""

import json
import time

import anthropic
from pydantic import BaseModel

from mara.llm.base import LLMError, LLMResponse, RetryableLLMError
from mara.llm.schema_utils import inline_refs

RETRYABLE_ERRORS = (
    anthropic.RateLimitError,
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
    anthropic.InternalServerError,
)

# Server-side refusal fallback: if a safety classifier declines, the API re-runs the
# request on the model Anthropic recommends for that refusal category, inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_MAX_TOKENS = 16000  # thinking counts against this on current models, so keep headroom


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str,
        effort: str | None = "medium",
        timeout_s: float = 60.0,
        client: anthropic.AsyncAnthropic | None = None,  # injectable for tests
    ) -> None:
        self.model = model
        self.effort = effort
        # max_retries=0: ResilientLLM owns retries, so they are not stacked twice.
        self._client = client or anthropic.AsyncAnthropic(
            api_key=api_key, timeout=timeout_s, max_retries=0
        )

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,  # unused: current Claude models reject sampling params
        max_tokens: int | None = None,
        json_schema: type[BaseModel] | None = None,
    ) -> LLMResponse:
        if json_schema is not None:
            # The caller validates with Pydantic and retries once, so a prompt-level schema is
            # enough and avoids strict structured-output schema rules (additionalProperties etc.).
            schema = json.dumps(inline_refs(json_schema.model_json_schema()))
            prompt = f"{prompt}\n\nReturn ONLY JSON matching this JSON schema:\n{schema}"

        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens or DEFAULT_MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if system:
            kwargs["system"] = system
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}

        start = time.perf_counter()
        try:
            resp = await self._client.beta.messages.create(**kwargs)
        except RETRYABLE_ERRORS as e:
            raise RetryableLLMError(f"anthropic: {e}") from e
        except anthropic.AnthropicError as e:
            raise LLMError(f"anthropic: {e}") from e
        latency_ms = (time.perf_counter() - start) * 1000

        if resp.stop_reason == "refusal":
            raise LLMError(f"anthropic: request declined ({getattr(resp, 'stop_details', None)})")

        text = "".join(b.text for b in resp.content if b.type == "text")
        return LLMResponse(
            text=text,
            model=resp.model or self.model,
            input_tokens=resp.usage.input_tokens if resp.usage else 0,
            output_tokens=resp.usage.output_tokens if resp.usage else 0,
            latency_ms=latency_ms,
        )
