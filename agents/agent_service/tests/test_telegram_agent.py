"""Tests for the isolated Telegram exam request extraction workflow."""

from typing import Any, TypeVar

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.api.dependencies.llm_provider import get_llm_provider
from app.core.correlation import CORRELATION_ID_HEADER
from app.integrations.llm.protocol import LLMResult
from app.main import app
from app.schemas.telegram_agent import TelegramAgentOutput


OutputT = TypeVar("OutputT", bound=BaseModel)
SECRET = "telegram-agent-test-secret"
REQUEST = {
    "message": "برای علی رضایی با شماره 09121234567 آزمون استخدام برنامه‌نویس رو بساز",
    "templates": [
        {"id": 15, "name": "استخدام برنامه‌نویس"},
        {"id": 16, "name": "ارزیابی هوش مصنوعی"},
    ],
}
COMPLETE = {
    "status": "complete",
    "candidate": {
        "first_name": "علی",
        "last_name": "رضایی",
        "phone": "09121234567",
        "email": None,
    },
    "exam_template_id": 15,
    "missing_fields": [],
    "clarification_question": None,
}


class FakeProvider:
    def __init__(self, output: Any):
        self.output = output
        self.calls: list[tuple[str, type[BaseModel], str | None, float | None]] = []

    async def generate(self, prompt, *, response_model, correlation_id=None, timeout_seconds=None):
        self.calls.append((prompt, response_model, correlation_id, timeout_seconds))
        return LLMResult(output=self.output, provider="mock", model="mock-model")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AGENT_SERVICE_SHARED_SECRET", SECRET)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def post(client: TestClient, provider: FakeProvider, output=COMPLETE):
    provider.output = output
    app.dependency_overrides[get_llm_provider] = lambda: provider
    return client.post(
        "/api/v1/workflows/telegram-agent",
        json=REQUEST,
        headers={
            "Authorization": f"AgentService {SECRET}",
            CORRELATION_ID_HEADER: "telegram-agent-correlation",
        },
    )


def test_complete_extraction_returns_allowed_template_and_typed_prompt(client):
    provider = FakeProvider(COMPLETE)
    response = post(client, provider)
    assert response.status_code == 200
    assert response.json() == COMPLETE
    assert provider.calls[0][1] is TelegramAgentOutput
    assert provider.calls[0][2] == "telegram-agent-correlation"
    assert provider.calls[0][3] == 90.0
    assert "استخدام برنامه‌نویس" in provider.calls[0][0]


def test_configured_provider_forwards_telegram_timeout_to_adapter(client, monkeypatch):
    from app.api.dependencies import llm_provider as dependency_module

    captured = {}

    class Adapter:
        async def generate(
            self,
            prompt,
            *,
            response_model,
            correlation_id=None,
            timeout_seconds=None,
        ):
            captured["timeout_seconds"] = timeout_seconds
            captured["correlation_id"] = correlation_id
            return LLMResult(
                output=response_model.model_validate(COMPLETE),
                provider="mock",
                model="mock-model",
            )

    monkeypatch.setattr(dependency_module, "OpenAICompatibleProvider", Adapter)
    response = client.post(
        "/api/v1/workflows/telegram-agent",
        json=REQUEST,
        headers={
            "Authorization": f"AgentService {SECRET}",
            CORRELATION_ID_HEADER: "telegram-agent-correlation",
        },
    )

    assert response.status_code == 200
    assert response.json() == COMPLETE
    assert captured == {
        "timeout_seconds": 90.0,
        "correlation_id": "telegram-agent-correlation",
    }


def test_missing_details_returns_clarification(client):
    incomplete = {
        "status": "needs_clarification",
        "candidate": {"first_name": "علی", "last_name": None, "phone": None, "email": None},
        "exam_template_id": None,
        "missing_fields": ["last_name", "contact"],
        "clarification_question": "نام خانوادگی و شماره تلفن یا ایمیل داوطلب را وارد می‌کنید؟",
    }
    response = post(client, FakeProvider(incomplete), incomplete)
    assert response.status_code == 200
    assert response.json() == incomplete


def test_ambiguous_template_returns_clarification(client):
    ambiguous = {
        "status": "needs_clarification",
        "candidate": {"first_name": "علی", "last_name": "رضایی", "phone": "09121234567", "email": None},
        "exam_template_id": None,
        "missing_fields": ["exam_template_id"],
        "clarification_question": "منظورتان قالب استخدام برنامه‌نویس است یا ارزیابی هوش مصنوعی؟",
    }
    response = post(client, FakeProvider(ambiguous), ambiguous)
    assert response.status_code == 200
    assert response.json() == ambiguous


def test_template_outside_input_is_rejected(client):
    fabricated = {**COMPLETE, "exam_template_id": 999}
    response = post(client, FakeProvider(fabricated), fabricated)
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "999" not in response.text


def test_invalid_request_is_rejected_before_provider_call(client):
    provider = FakeProvider(COMPLETE)
    app.dependency_overrides[get_llm_provider] = lambda: provider
    response = client.post(
        "/api/v1/workflows/telegram-agent",
        json={**REQUEST, "templates": [{"id": 15, "name": "A"}, {"id": 15, "name": "B"}]},
        headers={"Authorization": f"AgentService {SECRET}"},
    )
    assert response.status_code == 422
    assert provider.calls == []
