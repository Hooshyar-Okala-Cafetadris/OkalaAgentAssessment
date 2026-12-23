"""Validated Backend client for Telegram exam request extraction."""

import re
import logging
import time
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, StrictInt, StrictStr, ValidationError, model_validator

from app.core.correlation import (
    correlation_id_fingerprint,
    get_current_correlation_id,
    is_valid_correlation_id,
    new_correlation_id,
)
from app.integrations.agents.agent_client import (
    AgentServiceAuthenticationNotConfiguredError,
    AgentServiceClient,
    AgentServiceHTTPError,
    AgentServiceResponseError,
    AgentServiceTimeoutError,
    AgentServiceUnavailableError,
    _record_agent_service_failure,
)
from app.integrations.agents.telegram_agent_registry import TELEGRAM_AGENT_PATH


logger = logging.getLogger(__name__)
_PHONE_DIGITS = re.compile(r"[0-9۰-۹٠-٩]")
_PHONE_CHARS = re.compile(r"\+?[0-9۰-۹٠-٩ ()-]+\Z")


class TelegramAgentTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: StrictInt = Field(gt=0)
    name: StrictStr = Field(min_length=1, max_length=200)


class TelegramAgentCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    first_name: StrictStr | None
    last_name: StrictStr | None
    phone: StrictStr | None
    email: EmailStr | None

    @model_validator(mode="after")
    def reject_blank_values(self) -> "TelegramAgentCandidate":
        if any(value is not None and not value.strip() for value in (self.first_name, self.last_name, self.phone)):
            raise ValueError("candidate values must not be blank")
        return self


class TelegramAgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: StrictStr = Field(min_length=1, max_length=8000)
    templates: list[TelegramAgentTemplate] = Field(min_length=1, max_length=500)


class TelegramAgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["complete", "needs_clarification"]
    candidate: TelegramAgentCandidate
    exam_template_id: StrictInt | None
    exam_template_name: StrictStr | None = None
    missing_fields: list[Literal["first_name", "last_name", "contact", "exam_template_id"]]
    clarification_question: StrictStr | None

    @model_validator(mode="after")
    def validate_status(self) -> "TelegramAgentResponse":
        if self.status == "complete":
            if (
                not self.candidate.first_name
                or not self.candidate.first_name.strip()
                or not self.candidate.last_name
                or not self.candidate.last_name.strip()
                or not (self.candidate.phone or self.candidate.email)
                or self.exam_template_id is None
                or self.missing_fields
                or self.clarification_question is not None
            ):
                raise ValueError("complete result is missing required values")
        elif (
            not self.missing_fields
            or self.exam_template_id is not None
            or not self.clarification_question
            or not self.clarification_question.strip()
        ):
            raise ValueError("clarification result is incomplete")
        else:
            expected_missing = set()
            if not self.candidate.first_name:
                expected_missing.add("first_name")
            if not self.candidate.last_name:
                expected_missing.add("last_name")
            if not (self.candidate.phone or self.candidate.email):
                expected_missing.add("contact")
            expected_missing.add("exam_template_id")
            if not set(self.missing_fields) <= expected_missing:
                raise ValueError("clarification fields do not match candidate details")
        if self.candidate.phone is not None:
            phone = self.candidate.phone.strip()
            if not _PHONE_CHARS.fullmatch(phone) or not 7 <= len(_PHONE_DIGITS.findall(phone)) <= 15:
                raise ValueError("phone is invalid")
        return self


def _validate_response(body: object, allowed_ids: set[int]) -> TelegramAgentResponse:
    try:
        result = TelegramAgentResponse.model_validate(body)
    except (ValidationError, TypeError, ValueError):
        raise AgentServiceResponseError() from None
    if result.exam_template_id is not None and result.exam_template_id not in allowed_ids:
        raise AgentServiceResponseError()
    return result


async def extract_telegram_agent_request(
    client: AgentServiceClient,
    *,
    message: str,
    templates: list[dict[str, int | str]],
) -> TelegramAgentResponse:
    """Send the user's text and approved template IDs/names through shared auth."""
    try:
        request = TelegramAgentRequest.model_validate({"message": message, "templates": templates})
    except ValidationError:
        raise ValueError("Telegram Agent request is invalid") from None
    correlation_id = get_current_correlation_id()
    if not is_valid_correlation_id(correlation_id):
        correlation_id = new_correlation_id()
    started_at = datetime.now(timezone.utc).isoformat()
    start_clock = time.perf_counter()
    log_context = {
        "operation": "telegram_agent_extraction",
        "correlation_fingerprint": correlation_id_fingerprint(correlation_id),
        "started_at": started_at,
    }
    logger.info("Backend Agent Service workflow started", extra=log_context)
    try:
        response = await client.post_workflow(
            TELEGRAM_AGENT_PATH,
            request.model_dump(mode="json"),
            correlation_id=correlation_id,
            timeout_seconds=110.0,
            _log_operation=False,
        )
        result = _validate_response(response.json(), {item.id for item in request.templates})
    except Exception as exc:
        failure_category = (
            exc.code
            if isinstance(exc, (AgentServiceAuthenticationNotConfiguredError, AgentServiceUnavailableError,
                                AgentServiceTimeoutError, AgentServiceResponseError, AgentServiceHTTPError))
            else "request_failed"
        )
        logger.warning(
            "Backend Agent Service workflow completed",
            extra={**log_context, "completed_at": datetime.now(timezone.utc).isoformat(),
                   "duration_ms": (time.perf_counter() - start_clock) * 1000,
                   "outcome": "failure", "failure_category": failure_category},
        )
        _record_agent_service_failure(failure_category, http_status=getattr(exc, "http_status_code", None))
        if isinstance(exc, (ValueError, TypeError)):
            raise AgentServiceResponseError() from None
        raise
    logger.info(
        "Backend Agent Service workflow completed",
        extra={**log_context, "completed_at": datetime.now(timezone.utc).isoformat(),
               "duration_ms": (time.perf_counter() - start_clock) * 1000, "outcome": "success"},
    )
    return result
