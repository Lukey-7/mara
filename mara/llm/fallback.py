"""FallbackGenerator: try the primary text generator; if it fails, ask the secondary.

Sits inside CompositeProvider, below ResilientLLM, so a primary outage (no credit, auth,
refusal, or a transient error) switches to the secondary straight away instead of
burning the retry budget on a provider that is down. Only errors from both are surfaced."""

import logging

from pydantic import BaseModel

from mara.llm.base import LLMError, LLMResponse, RetryableLLMError
from mara.llm.composite import TextGenerator

logger = logging.getLogger(__name__)


class FallbackGenerator:
    def __init__(self, primary: TextGenerator, secondary: TextGenerator) -> None:
        self.primary, self.secondary = primary, secondary
        # Reported as the primary: it is the configured provider and part of the cache key.
        self.name, self.model = primary.name, primary.model

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_schema: type[BaseModel] | None = None,
    ) -> LLMResponse:
        kwargs = dict(
            system=system, temperature=temperature, max_tokens=max_tokens, json_schema=json_schema
        )
        try:
            return await self.primary.generate(prompt, **kwargs)
        except LLMError as primary_error:
            logger.warning(
                "%s failed, falling back to %s: %s",
                self.primary.name, self.secondary.name, str(primary_error)[:300],
            )  # fmt: skip
            try:
                return await self.secondary.generate(prompt, **kwargs)
            except LLMError as secondary_error:
                error_type = (
                    RetryableLLMError
                    if isinstance(primary_error, RetryableLLMError)
                    or isinstance(secondary_error, RetryableLLMError)
                    else LLMError
                )
                raise error_type(
                    f"{self.primary.name}: {primary_error} | "
                    f"fallback {self.secondary.name}: {secondary_error}"
                ) from secondary_error
