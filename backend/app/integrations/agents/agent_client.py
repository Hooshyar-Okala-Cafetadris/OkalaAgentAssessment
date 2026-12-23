"""Authenticated, reusable HTTP client boundary for the Agent Service."""

import logging
import math
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from pydantic import SecretStr, ValidationError

from app.core.config import (
    DEFAULT_AGENT_SERVICE_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_AGENT_SERVICE_REQUEST_TIMEOUT_SECONDS,
    load_agent_service_timeouts,
)
from app.core.correlation import (
    correlation_id_fingerprint,
    get_current_correlation_id,
    is_valid_correlation_id,
    new_correlation_id,
)
from app.integrations.agents.contracts import (
    AttemptEventSummaryRequest,
    AttemptEventSummaryResponse,
    validate_attempt_event_summary_response,
)
from app.integrations.agents.hr_reporting_contracts import (
    NaturalLanguageReportingInput,
    NaturalLanguageReportingOutput,
    reporting_request_payload,
    validate_natural_language_reporting_output,
)
from app.services.operational_events import record_operational_event


ATTEMPT_EVENT_SUMMARY_PATH = "/api/v1/workflows/attempt-event-summary"
HR_REPORTING_PATH = "/api/v1/workflows/hr-reporting"
ASSISTANT_CHAT_PATH = "/api/v1/workflows/assistant-chat"
AGENT_HEALTH_PATH = "/health"
WORKFLOW_ENDPOINTS = frozenset({ATTEMPT_EVENT_SUMMARY_PATH, HR_REPORTING_PATH, ASSISTANT_CHAT_PATH})
WORKFLOW_OPERATIONS = {
    ATTEMPT_EVENT_SUMMARY_PATH: "attempt_event_summary",
    HR_REPORTING_PATH: "hr_reporting",
    ASSISTANT_CHAT_PATH: "assistant_chat",
}

_WORKFLOW_REGISTRATIONS: dict[str, tuple[frozenset[str], dict[str, str]]] = {}


def register_workflow(
    module_name: str,
    endpoints: frozenset[str],
    operations: dict[str, str],
) -> None:
    """Record a feature module's Agent Service workflow declarations.

    A feature registers only its own workflow paths here, so it never edits the
    shared whitelist above and no central module lists features. The shape is
    validated immediately: a module that declares a malformed or empty
    registration fails at import, exactly as a missing whitelist entry would.
    """

    if (
        not isinstance(module_name, str)
        or not module_name
        or not isinstance(endpoints, frozenset)
        or not endpoints
        or not isinstance(operations, dict)
        or not operations
        or not all(isinstance(path, str) and path.startswith("/api/v1/workflows/") for path in endpoints)
        or not all(
            isinstance(path, str) and isinstance(label, str) and label.strip()
            for path, label in operations.items()
        )
    ):
        raise RuntimeError(f"Invalid workflow registration in {module_name}")
    if module_name in _WORKFLOW_REGISTRATIONS:
        raise RuntimeError(f"Duplicate workflow registration for {module_name}")
    _WORKFLOW_REGISTRATIONS[module_name] = (endpoints, operations)


def workflow_registrations() -> tuple[tuple[frozenset[str], dict[str, str]], ...]:
    """Return each feature's registered ``(endpoints, operations)`` pair."""

    return tuple(_WORKFLOW_REGISTRATIONS.values())


def registered_workflow_modules() -> frozenset[str]:
    """Return the names of feature modules that have registered workflows."""

    return frozenset(_WORKFLOW_REGISTRATIONS)


def allowed_workflow_endpoints() -> frozenset[str]:
    """Every workflow path the shared client may call, core workflows included."""

    endpoints = set(WORKFLOW_ENDPOINTS)
    for feature_endpoints, _feature_operations in workflow_registrations():
        endpoints |= feature_endpoints
    return frozenset(endpoints)


def workflow_operations() -> dict[str, str]:
    """Operation labels for every allowed workflow path, features included."""

    operations = dict(WORKFLOW_OPERATIONS)
    for _feature_endpoints, feature_operations in workflow_registrations():
        operations.update(feature_operations)
    return operations


logger = logging.getLogger(__name__)


class AgentServiceAuthenticationNotConfiguredError(RuntimeError):
    """Raised before transport when Backend has no Agent Service credential."""

    code = "agent_service_auth_not_configured"
    message = "Agent Service authentication is not configured."

    def __init__(self) -> None:
        super().__init__(self.message)


class AgentServiceUnavailableError(RuntimeError):
    """Safe Backend-facing error for Agent Service connection failures."""

    code = "agent_service_unavailable"
    message = "Agent Service is unavailable."

    def __init__(self) -> None:
        super().__init__(self.message)


class AgentServiceTimeoutError(RuntimeError):
    """Safe Backend-facing error for connect or request timeouts."""

    code = "agent_service_timeout"
    message = "Agent Service request timed out."

    def __init__(self) -> None:
        super().__init__(self.message)


class AgentServiceResponseError(RuntimeError):
    """Safe error for malformed or contract-invalid successful responses."""

    code = "agent_service_invalid_response"
    message = "Agent Service returned an invalid response."

    def __init__(self) -> None:
        super().__init__(self.message)


class AgentServiceHTTPError(RuntimeError):
    """Safe representation of an unsuccessful Agent Service HTTP response."""

    _ERRORS = {
        401: ("agent_authentication_failed", "Agent Service authentication failed."),
        502: ("agent_service_bad_gateway", "Agent Service could not complete the request."),
        503: ("agent_service_unavailable", "Agent Service is unavailable."),
        504: ("agent_service_timeout", "Agent Service request timed out."),
    }

    def __init__(self, status_code: int) -> None:
        self.http_status_code = status_code
        self.code, message = self._ERRORS.get(
            status_code,
            ("agent_service_error", "Agent Service could not complete the request."),
        )
        super().__init__(message)


def _record_agent_service_failure(
    failure_category: str,
    *,
    http_status: int | None = None,
) -> None:
    """Record one operational event for a failed Agent Service call.

    Only the fixed failure category and the upstream HTTP status are recorded.
    The request payload, the response body, the shared credential, and the
    exception text are never passed here.
    """

    record_operational_event(
        category="agent_service_error",
        severity="error" if failure_category in {
            "agent_service_unavailable",
            "agent_service_timeout",
            "agent_authentication_failed",
            "agent_service_auth_not_configured",
        } else "warning",
        service="agent_service",
        message=f"Agent Service call failed: {failure_category}",
        http_status=http_status,
        error_type=failure_category,
    )


class AgentServiceClient:
    """Own and reuse one async HTTP client for protected Agent Service calls.

    Use as an async context manager or call ``aclose`` when the owning
    application lifespan ends. Credentials and request/response bodies are
    never logged or copied into exceptions.
    """

    def __init__(
        self,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        base_url: str,
        shared_secret: SecretStr | None,
        connection_timeout_seconds: float = DEFAULT_AGENT_SERVICE_CONNECT_TIMEOUT_SECONDS,
        request_timeout_seconds: float = DEFAULT_AGENT_SERVICE_REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        if (
            not math.isfinite(connection_timeout_seconds)
            or not math.isfinite(request_timeout_seconds)
            or connection_timeout_seconds <= 0
            or request_timeout_seconds <= 0
        ):
            raise ValueError("Agent Service timeouts must be positive")
        self._base_url = base_url.rstrip("/")
        self._shared_secret = shared_secret
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            transport=transport,
            timeout=httpx.Timeout(
                timeout=request_timeout_seconds,
                connect=connection_timeout_seconds,
            ),
        )

    @classmethod
    def from_settings(
        cls,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> "AgentServiceClient":
        """Build the reusable client from centralized Backend settings."""

        from app.core.config import settings

        connect_timeout, request_timeout = load_agent_service_timeouts()
        return cls(
            transport,
            base_url=settings.agent_service_url,
            shared_secret=settings.agent_service_shared_secret,
            connection_timeout_seconds=connect_timeout,
            request_timeout_seconds=request_timeout,
        )

    async def __aenter__(self) -> "AgentServiceClient":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def check_health(self, *, timeout_seconds: float) -> httpx.Response:
        """Call the Agent Service's public ``GET /health`` probe.

        This is the endpoint the Agent Service's own Docker healthcheck uses.
        It is public by contract, so no credential is sent and a missing
        credential is not an error here. The per-call timeout is the health
        bound, not the workflow request timeout, so a hung Agent Service cannot
        hold the health route open.
        """

        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Agent Service health timeout must be positive")
        try:
            return await self._client.get(
                AGENT_HEALTH_PATH,
                timeout=httpx.Timeout(timeout_seconds),
            )
        except httpx.TimeoutException:
            raise AgentServiceTimeoutError() from None
        except httpx.RequestError:
            raise AgentServiceUnavailableError() from None
        except Exception:
            raise AgentServiceUnavailableError() from None

    async def post_workflow(
        self,
        path: str,
        payload: Any,
        *,
        correlation_id: str | None = None,
        timeout_seconds: float | None = None,
        _log_operation: bool = True,
    ) -> httpx.Response:
        """Send JSON to a contract-approved workflow path."""

        if path not in allowed_workflow_endpoints():
            raise ValueError("unsupported Agent Service workflow endpoint")
        if timeout_seconds is not None and (
            not math.isfinite(timeout_seconds) or timeout_seconds <= 0
        ):
            raise ValueError("Agent Service request timeout must be positive")

        secret = self._shared_secret
        if secret is None or not secret.get_secret_value().strip():
            raise AgentServiceAuthenticationNotConfiguredError()

        if not is_valid_correlation_id(correlation_id):
            correlation_id = get_current_correlation_id()
        if not is_valid_correlation_id(correlation_id):
            correlation_id = new_correlation_id()

        start_clock = time.perf_counter()
        log_context = {
            "operation": workflow_operations()[path],
            "correlation_fingerprint": correlation_id_fingerprint(correlation_id),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        if _log_operation:
            logger.info("Backend Agent Service request started", extra=log_context)
        try:
            try:
                headers = {
                    "Authorization": f"AgentService {secret.get_secret_value()}"
                }
                headers["X-Correlation-ID"] = correlation_id
                request_options = {}
                if timeout_seconds is not None:
                    request_options["timeout"] = httpx.Timeout(
                        timeout_seconds,
                        connect=self._client.timeout.connect,
                    )
                response = await self._client.post(
                    path,
                    json=payload,
                    headers=headers,
                    **request_options,
                )
            except httpx.TimeoutException:
                raise AgentServiceTimeoutError() from None
            except httpx.RequestError:
                raise AgentServiceUnavailableError() from None
            except Exception:
                # Custom transport failures can also retain headers or request data.
                raise AgentServiceUnavailableError() from None

            if not 200 <= response.status_code < 300:
                raise AgentServiceHTTPError(response.status_code)
        except Exception as exc:
            failure_category = (
                exc.code
                if isinstance(
                    exc,
                    (
                        AgentServiceAuthenticationNotConfiguredError,
                        AgentServiceUnavailableError,
                        AgentServiceTimeoutError,
                        AgentServiceResponseError,
                        AgentServiceHTTPError,
                    ),
                )
                else "request_failed"
            )
            if _log_operation:
                logger.warning(
                    "Backend Agent Service request completed",
                    extra={
                        **log_context,
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "duration_ms": (time.perf_counter() - start_clock) * 1000,
                        "outcome": "failure",
                        "failure_category": failure_category,
                    },
                )
            if _log_operation:
                _record_agent_service_failure(
                    failure_category,
                    http_status=getattr(exc, "http_status_code", None),
                )
            raise

        if _log_operation:
            logger.info(
                "Backend Agent Service request completed",
                extra={
                    **log_context,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "duration_ms": (time.perf_counter() - start_clock) * 1000,
                    "outcome": "success",
                    "http_status": response.status_code,
                },
            )
        return response

    async def summarize_attempt_events(
        self,
        payload: AttemptEventSummaryRequest,
    ) -> AttemptEventSummaryResponse:
        """Invoke AI-FR-01 using the strict Backend-local wire contract."""

        try:
            request = AttemptEventSummaryRequest.model_validate(payload)
        except ValidationError:
            raise ValueError("Attempt Event Summary request is invalid") from None

        correlation_id = get_current_correlation_id()
        if not is_valid_correlation_id(correlation_id):
            correlation_id = new_correlation_id()
        started_at = datetime.now(timezone.utc).isoformat()
        start_clock = time.perf_counter()
        log_context = {
            "operation": "attempt_event_summary",
            "correlation_fingerprint": correlation_id_fingerprint(correlation_id),
            "started_at": started_at,
        }
        logger.info("Backend Agent Service workflow started", extra=log_context)
        try:
            response = await self.post_workflow(
                ATTEMPT_EVENT_SUMMARY_PATH,
                request.model_dump(mode="json"),
                correlation_id=correlation_id,
                _log_operation=False,
            )
            body = response.json()
            result = validate_attempt_event_summary_response(body, request)
        except Exception as exc:
            failure_category = (
                exc.code
                if isinstance(
                    exc,
                    (
                        AgentServiceAuthenticationNotConfiguredError,
                        AgentServiceUnavailableError,
                        AgentServiceTimeoutError,
                        AgentServiceResponseError,
                        AgentServiceHTTPError,
                    ),
                )
                else "request_failed"
            )
            logger.warning(
                "Backend Agent Service workflow completed",
                extra={
                    **log_context,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "duration_ms": (time.perf_counter() - start_clock) * 1000,
                    "outcome": "failure",
                    "failure_category": failure_category,
                },
            )
            _record_agent_service_failure(
                failure_category,
                http_status=getattr(exc, "http_status_code", None),
            )
            if isinstance(exc, (ValueError, TypeError)):
                raise AgentServiceResponseError() from None
            raise

        logger.info(
            "Backend Agent Service workflow completed",
            extra={
                **log_context,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "duration_ms": (time.perf_counter() - start_clock) * 1000,
                "outcome": "success",
            },
        )
        return result

    async def explain_hr_report(
        self,
        payload: NaturalLanguageReportingInput | dict[str, Any],
    ) -> NaturalLanguageReportingOutput:
        """Invoke AI-FR-04 with only a validated category and Backend result."""

        try:
            request = NaturalLanguageReportingInput.model_validate(payload)
        except ValidationError:
            raise ValueError("HR reporting request is invalid") from None

        correlation_id = get_current_correlation_id()
        if not is_valid_correlation_id(correlation_id):
            correlation_id = new_correlation_id()
        started_at = datetime.now(timezone.utc).isoformat()
        start_clock = time.perf_counter()
        log_context = {
            "operation": "hr_reporting",
            "correlation_fingerprint": correlation_id_fingerprint(correlation_id),
            "started_at": started_at,
        }
        logger.info("Backend Agent Service workflow started", extra=log_context)
        try:
            response = await self.post_workflow(
                HR_REPORTING_PATH,
                reporting_request_payload(request),
                correlation_id=correlation_id,
                _log_operation=False,
            )
            result = validate_natural_language_reporting_output(response.json(), request)
        except Exception as exc:
            failure_category = (
                exc.code
                if isinstance(
                    exc,
                    (
                        AgentServiceAuthenticationNotConfiguredError,
                        AgentServiceUnavailableError,
                        AgentServiceTimeoutError,
                        AgentServiceResponseError,
                        AgentServiceHTTPError,
                    ),
                )
                else "request_failed"
            )
            logger.warning(
                "Backend Agent Service workflow completed",
                extra={
                    **log_context,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "duration_ms": (time.perf_counter() - start_clock) * 1000,
                    "outcome": "failure",
                    "failure_category": failure_category,
                },
            )
            _record_agent_service_failure(
                failure_category,
                http_status=getattr(exc, "http_status_code", None),
            )
            if isinstance(exc, (ValueError, TypeError)):
                raise AgentServiceResponseError() from None
            raise

        logger.info(
            "Backend Agent Service workflow completed",
            extra={
                **log_context,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "duration_ms": (time.perf_counter() - start_clock) * 1000,
                "outcome": "success",
            },
        )
        return result

    async def hr_reporting(
        self,
        payload: NaturalLanguageReportingInput | dict[str, Any],
    ) -> NaturalLanguageReportingOutput:
        """Invoke the existing validated HR reporting workflow.

        ``explain_hr_report`` is the established implementation name. Keep it
        as the single owner of transport, validation, logging and error mapping;
        this operation name provides the corresponding workflow-facing API.
        """

        return await self.explain_hr_report(payload)

    async def chat(self, message: str) -> str:
        """Send one stateless assistant message and validate its answer."""
        if not isinstance(message, str) or not message.strip() or len(message) > 8000:
            raise ValueError("Assistant chat message is invalid")
        correlation_id = get_current_correlation_id()
        if not is_valid_correlation_id(correlation_id):
            correlation_id = new_correlation_id()
        started_at = datetime.now(timezone.utc).isoformat()
        start_clock = time.perf_counter()
        log_context = {
            "operation": "assistant_chat",
            "correlation_fingerprint": correlation_id_fingerprint(correlation_id),
            "started_at": started_at,
        }
        logger.info("Backend Agent Service workflow started", extra=log_context)
        try:
            response = await self.post_workflow(
                ASSISTANT_CHAT_PATH,
                {"message": message},
                correlation_id=correlation_id,
                _log_operation=False,
            )
            body = response.json()
            if (
                not isinstance(body, dict)
                or set(body) != {"answer"}
                or not isinstance(body["answer"], str)
                or not body["answer"].strip()
                or len(body["answer"]) > 16000
            ):
                raise ValueError("Agent Service response failed contract validation")
            answer = body["answer"]
        except Exception as exc:
            failure_category = (
                exc.code
                if isinstance(exc, (AgentServiceAuthenticationNotConfiguredError, AgentServiceUnavailableError, AgentServiceTimeoutError, AgentServiceResponseError, AgentServiceHTTPError))
                else "request_failed"
            )
            logger.warning(
                "Backend Agent Service workflow completed",
                extra={
                    **log_context,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "duration_ms": (time.perf_counter() - start_clock) * 1000,
                    "outcome": "failure",
                    "failure_category": failure_category,
                },
            )
            _record_agent_service_failure(failure_category, http_status=getattr(exc, "http_status_code", None))
            if isinstance(exc, (ValueError, TypeError)):
                raise AgentServiceResponseError() from None
            raise
        logger.info(
            "Backend Agent Service workflow completed",
            extra={
                **log_context,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "duration_ms": (time.perf_counter() - start_clock) * 1000,
                "outcome": "success",
            },
        )
        return answer
