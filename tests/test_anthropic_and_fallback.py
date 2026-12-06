"""Anthropic adapter and provider fallback, tested against stubs: no network, no API keys."""

from types import SimpleNamespace

import anthropic
import httpx
import pytest
from pydantic import BaseModel

from mara.core.config import Settings
from mara.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from mara.llm.base import LLMError, LLMResponse, RetryableLLMError
from mara.llm.factory import build_base_provider, llm_configuration_error
from mara.llm.fallback import FallbackGenerator
from mara.llm.openai_provider import OpenAIProvider


class Plan(BaseModel):
    sub_questions: list[str]


def anthropic_with(create) -> AnthropicProvider:
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    return AnthropicProvider("k", "claude-test", effort="low", client=client)


def message(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        model="claude-test",
        usage=SimpleNamespace(input_tokens=11, output_tokens=5),
    )


async def test_anthropic_request_shape_and_text_extraction():
    sink: list[dict] = []

    async def create(**kwargs):
        sink.append(kwargs)
        return message('{"sub_questions": ["a"]}')

    out = await anthropic_with(create).generate(
        "plan this", system="you plan", temperature=0.2, json_schema=Plan
    )

    kw = sink[0]
    assert kw["system"] == "you plan" and kw["model"] == "claude-test"
    assert kw["output_config"] == {"effort": "low"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert "temperature" not in kw  # current Claude models reject sampling parameters
    assert kw["max_tokens"] > 0
    assert '"sub_questions"' in kw["messages"][0]["content"]  # schema is in the prompt
    assert Plan.model_validate_json(out.text).sub_questions == ["a"]  # thinking block skipped
    assert (out.input_tokens, out.output_tokens) == (11, 5)


async def test_anthropic_refusal_is_an_error():
    async def create(**kwargs):
        return message("", stop_reason="refusal")

    with pytest.raises(LLMError, match="declined"):
        await anthropic_with(create).generate("q")


@pytest.mark.parametrize(
    "status,cls,expected",
    [(429, anthropic.RateLimitError, RetryableLLMError),
     (400, anthropic.BadRequestError, LLMError)],
)  # fmt: skip
async def test_anthropic_errors_are_translated(status, cls, expected):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = cls("boom", response=httpx.Response(status, request=req), body=None)

    async def create(**kwargs):
        raise err

    with pytest.raises(expected) as info:
        await anthropic_with(create).generate("q")
    assert type(info.value) is expected


class Stub:
    def __init__(self, name: str, error: LLMError | None = None) -> None:
        self.name, self.model, self.error, self.calls = name, f"{name}-model", error, 0

    async def generate(self, prompt, **kwargs) -> LLMResponse:
        self.calls += 1
        if self.error:
            raise self.error
        return LLMResponse(text=self.name, model=self.model)


async def test_fallback_uses_primary_when_it_works():
    primary, secondary = Stub("anthropic"), Stub("openai")
    out = await FallbackGenerator(primary, secondary).generate("q")
    assert out.text == "anthropic" and secondary.calls == 0


async def test_fallback_switches_on_any_primary_error():
    primary, secondary = Stub("anthropic", LLMError("no credit")), Stub("openai")
    fb = FallbackGenerator(primary, secondary)
    assert (fb.name, fb.model) == ("anthropic", "anthropic-model")
    assert (await fb.generate("q")).text == "openai"


async def test_fallback_reports_both_errors_and_keeps_retryability():
    primary = Stub("anthropic", RetryableLLMError("overloaded"))
    secondary = Stub("openai", LLMError("bad key"))
    with pytest.raises(RetryableLLMError, match="overloaded.*bad key"):
        await FallbackGenerator(primary, secondary).generate("q")


def settings(**kw) -> Settings:
    kw.setdefault("embedding_provider", "openai")  # never load the local model in unit tests
    return Settings(_env_file=None, **kw)


def test_factory_builds_anthropic_with_openai_fallback():
    p = build_base_provider(
        settings(llm_provider="anthropic", anthropic_api_key="a", openai_api_key="o",
                 llm_fallback_provider="openai")
    )  # fmt: skip
    assert isinstance(p._generator, FallbackGenerator)
    assert isinstance(p._generator.primary, AnthropicProvider)
    assert isinstance(p._generator.secondary, OpenAIProvider)
    assert isinstance(p._embedder, OpenAIProvider)
    assert p.name == "anthropic"


def test_same_vendor_embedder_is_not_the_fallback_wrapper():
    p = build_base_provider(
        settings(llm_provider="openai", openai_api_key="o", anthropic_api_key="a",
                 llm_fallback_provider="anthropic")
    )  # fmt: skip
    assert isinstance(p._generator, FallbackGenerator)
    assert isinstance(p._embedder, OpenAIProvider)


def test_missing_keys_are_reported_clearly():
    assert "ANTHROPIC_API_KEY" in llm_configuration_error(settings(llm_provider="anthropic"))
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_base_provider(
            settings(llm_provider="anthropic", anthropic_api_key="a", openai_api_key=None,
                     embedding_provider="local", llm_fallback_provider="openai")
        )  # fmt: skip
