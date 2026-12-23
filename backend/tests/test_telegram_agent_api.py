"""Telegram Agent Backend endpoint tests."""

import json
import os
from types import SimpleNamespace

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.api.dependencies.agent_client import get_agent_service_client
from app.api.v1 import telegram_assessment as route_module
from app.database.connection import get_db
from app.integrations.agents.agent_client import AgentServiceClient
from app.services.exam_template_question_creation import ExamTemplateAuthorizationError


TELEGRAM_ID = 887766
BOT_SECRET = "telegram-bot-test-secret"
AGENT_SECRET = "backend-agent-service-test-secret"
TEMPLATES = [SimpleNamespace(id=index + 1, name=f"Template {index + 1}") for index in range(120)]
INVITATION = {
    "exam_id": 501,
    "invitation_id": 702,
    "candidate_name": "Ali Rezaei",
    "template_name": "Template 1",
    "invitation_url": "https://assessment.test/exam/inv/real-token",
    "duration_minutes": 25,
    "available_until": "2026-12-18T10:00:00Z",
}
COMPLETE = {
    "status": "complete",
    "candidate": {
        "first_name": "Ali",
        "last_name": "Rezaei",
        "phone": "09121234567",
        "email": None,
    },
    "exam_template_id": 1,
    "missing_fields": [],
    "clarification_question": None,
}
COMPLETE_API = {
    **COMPLETE,
    "exam_template_name": "Template 1",
    "invitation": INVITATION,
}
INCOMPLETE_AGENT = {
    "status": "needs_clarification",
    "candidate": {"first_name": "Ali", "last_name": None, "phone": None, "email": None},
    "exam_template_id": None,
    "missing_fields": ["last_name", "contact"],
    "clarification_question": "نام خانوادگی و شماره تلفن یا ایمیل داوطلب چیست؟",
}
INCOMPLETE_API = {
    **INCOMPLETE_AGENT,
    "exam_template_name": None,
    "invitation": None,
}


@pytest.fixture
def endpoint(monkeypatch):
    captured = {}
    response_body = {**COMPLETE}
    transport_status = {"value": 200}
    redis_values = {}

    class FakeRedis:
        def set(self, key, value, *, ex, nx=False):
            if nx and key in redis_values:
                return None
            redis_values[key] = (value, ex)
            return True

        def delete(self, key):
            return redis_values.pop(key, None) is not None

        def close(self):
            return None

    def agent_transport(request):
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        captured["authorization"] = request.headers.get("authorization")
        captured["correlation_id"] = request.headers.get("x-correlation-id")
        captured["timeout"] = request.extensions.get("timeout")
        return httpx.Response(transport_status["value"], json=response_body)

    agent = AgentServiceClient(
        httpx.MockTransport(agent_transport),
        base_url="http://agent-service.test",
        shared_secret=SecretStr(AGENT_SECRET),
    )
    app = FastAPI()
    app.include_router(route_module.router)
    app.dependency_overrides[get_db] = lambda: object()
    app.dependency_overrides[get_agent_service_client] = lambda: agent

    def resolve(telegram_user_id, db, service_secret):
        assert telegram_user_id == TELEGRAM_ID
        if service_secret != BOT_SECRET:
            raise HTTPException(status_code=401, detail="Invalid authentication credentials")
        return SimpleNamespace(hr_user=SimpleNamespace(id=77), role="HR", session=None)

    calls = []
    invitations = []
    created_names = set()

    def list_templates(db, actor, *, page, page_size):
        assert actor.hr_user.id == 77
        calls.append((page, page_size))
        start = (page - 1) * page_size
        return TEMPLATES[start : start + page_size], len(TEMPLATES)

    monkeypatch.setattr(route_module, "_resolve_hr", resolve)
    monkeypatch.setattr(route_module, "list_exam_templates", list_templates)
    monkeypatch.setattr(route_module, "create_redis_client", lambda _url: FakeRedis())
    monkeypatch.setenv("REDIS_URL", "redis://telegram-test/0")

    def create_invitation(request, *, x_telegram_service_secret, db):
        assert x_telegram_service_secret == BOT_SECRET
        key = (request.first_name, request.last_name, request.exam_template_id)
        if key in created_names:
            raise HTTPException(status_code=409, detail="Candidate assessment could not be created")
        created_names.add(key)
        invitations.append(request)
        return route_module.TelegramCandidateInvitationResponse(**INVITATION)

    monkeypatch.setattr(route_module, "create_telegram_candidate_invitation", create_invitation)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, captured, response_body, calls, invitations, transport_status, redis_values
    app.dependency_overrides.clear()
    import asyncio
    asyncio.run(agent.aclose())


def post(client, *, secret=BOT_SECRET):
    return client.post(
        "/api/v1/telegram/assessment/agent",
        headers={"X-Telegram-Service-Secret": secret},
        json={"telegram_user_id": TELEGRAM_ID, "message": "Create a programming exam for Ali."},
    )


def test_linked_hr_request_sends_all_template_pages_and_returns_complete(endpoint):
    client, captured, response_body, pages, invitations, _transport_status, redis_values = endpoint
    response = post(client)
    assert response.status_code == 200
    assert response.json() == COMPLETE_API
    assert pages == [(1, 100), (2, 100)]
    assert captured["path"] == "/api/v1/workflows/telegram-agent"
    assert captured["authorization"] == f"AgentService {AGENT_SECRET}"
    assert captured["correlation_id"]
    assert captured["timeout"]["read"] == 110.0
    assert captured["body"]["message"] == "Create a programming exam for Ali."
    assert captured["body"]["templates"] == [{"id": item.id, "name": item.name} for item in TEMPLATES]
    assert all(set(item) == {"id", "name"} for item in captured["body"]["templates"])
    assert len(invitations) == 1
    assert invitations[0].first_name == "Ali"
    assert invitations[0].last_name == "Rezaei"
    assert invitations[0].phone == "09121234567"
    assert invitations[0].phone_region == "IR"
    assert invitations[0].exam_template_id == 1
    assert response.json()["invitation"]["invitation_url"] == INVITATION["invitation_url"]
    assert len(redis_values) == 1
    claim_key = next(iter(redis_values))
    assert "Ali" not in claim_key and "Rezaei" not in claim_key


def test_invalid_telegram_service_secret_is_unauthorized_and_skips_agent(endpoint):
    client, captured, _response_body, pages, invitations, _transport_status, _redis_values = endpoint
    response = post(client, secret="wrong")
    assert response.status_code == 401
    assert captured == {}
    assert pages == []
    assert invitations == []


def test_needs_clarification_response_is_preserved(endpoint):
    client, _captured, response_body, _pages, invitations, _transport_status, _redis_values = endpoint
    response_body.clear()
    response_body.update(INCOMPLETE_AGENT)
    response = post(client)
    assert response.status_code == 200
    assert response.json() == INCOMPLETE_API
    assert invitations == []


def test_ambiguous_template_does_not_create_invitation(endpoint):
    client, _captured, response_body, _pages, invitations, _transport_status, _redis_values = endpoint
    response_body.clear()
    response_body.update(
        {
            "status": "needs_clarification",
            "candidate": {"first_name": "Ali", "last_name": "Rezaei", "phone": "09121234567", "email": None},
            "exam_template_id": None,
            "missing_fields": ["exam_template_id"],
            "clarification_question": "کدام قالب آزمون را انتخاب می‌کنید؟",
        }
    )
    response = post(client)
    assert response.status_code == 200
    assert response.json()["status"] == "needs_clarification"
    assert response.json()["clarification_question"] == "کدام قالب آزمون را انتخاب می‌کنید؟"
    assert invitations == []


def test_unapproved_template_id_from_agent_is_rejected(endpoint):
    client, _captured, response_body, _pages, invitations, _transport_status, _redis_values = endpoint
    response_body["exam_template_id"] = 9999
    response = post(client)
    assert response.status_code == 502
    assert response.json()["detail"] == "Telegram Agent returned an invalid response"
    assert invitations == []


def test_template_authorization_failure_does_not_call_agent(endpoint, monkeypatch):
    client, captured, _response_body, _pages, invitations, _transport_status, _redis_values = endpoint

    def forbidden(*_args, **_kwargs):
        raise ExamTemplateAuthorizationError("forbidden")

    monkeypatch.setattr(route_module, "list_exam_templates", forbidden)
    response = post(client)
    assert response.status_code == 401
    assert captured == {}
    assert invitations == []


def test_repeated_complete_request_does_not_create_a_second_invitation(endpoint):
    client, _captured, _response_body, _pages, invitations, _transport_status, _redis_values = endpoint
    first = post(client)
    second = post(client)
    assert first.status_code == 200
    assert first.json()["invitation"]["invitation_url"] == INVITATION["invitation_url"]
    assert second.status_code == 409
    assert len(invitations) == 1


def test_agent_service_failure_does_not_create_invitation(endpoint):
    client, _captured, _response_body, _pages, invitations, transport_status, _redis_values = endpoint
    transport_status["value"] = 503
    response = post(client)
    assert response.status_code == 503
    assert invitations == []
