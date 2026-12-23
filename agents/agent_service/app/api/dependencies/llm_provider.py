"""Shared configured LLM provider dependency for protected workflows."""

from typing import TypeVar

from pydantic import BaseModel

from app.integrations.llm.provider_adapter import OpenAICompatibleProvider
from app.integrations.llm.protocol import LLMProvider, LLMResult


OutputT = TypeVar("OutputT", bound=BaseModel)


class _ConfiguredLLMProvider:
    """Load configured provider settings only when generation is requested."""

    async def generate(
        self,
        prompt: str,
        *,
        response_model: type[OutputT],
        correlation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResult[OutputT]:
        provider = OpenAICompatibleProvider()
        return await provider.generate(
            prompt,
            response_model=response_model,
            correlation_id=correlation_id,
            timeout_seconds=timeout_seconds,
        )


def get_llm_provider() -> LLMProvider:
    """Return the shared provider adapter through its provider-independent port."""

    return _ConfiguredLLMProvider()
