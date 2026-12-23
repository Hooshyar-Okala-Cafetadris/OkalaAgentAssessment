"""Stateless extraction workflow for Telegram exam requests."""

import logging
import time
from datetime import datetime, timezone

from app.core.correlation import correlation_id_fingerprint
from app.core.errors import AgentServiceError
from app.integrations.llm.protocol import LLMProvider
from app.prompts.telegram_agent import build_telegram_agent_prompt
from app.schemas.telegram_agent import TelegramAgentInput, TelegramAgentOutput


logger = logging.getLogger(__name__)


class TelegramAgentOutputInvalidError(ValueError):
    """The extraction output is malformed or selects an unavailable template."""


def validate_telegram_agent_output(
    result: object, source: TelegramAgentInput
) -> TelegramAgentOutput:
    output = TelegramAgentOutput.model_validate(result)
    allowed_ids = {template.id for template in source.templates}
    if output.exam_template_id is not None and output.exam_template_id not in allowed_ids:
        raise TelegramAgentOutputInvalidError("selected template is not in the supplied options")
    if output.status == "complete":
        candidate = output.candidate
        if not candidate.phone and not candidate.email:
            raise TelegramAgentOutputInvalidError("complete output requires contact information")
        if output.exam_template_id is None:
            raise TelegramAgentOutputInvalidError("complete output requires an allowed template")
    return output


async def handle_telegram_agent(
    source: TelegramAgentInput,
    *,
    provider: LLMProvider,
    correlation_id: str,
) -> TelegramAgentOutput:
    started_at = datetime.now(timezone.utc).isoformat()
    start_clock = time.perf_counter()
    log_context: dict[str, str] = {"operation": "telegram_agent_extraction"}
    fingerprint = correlation_id_fingerprint(correlation_id)
    if fingerprint is not None:
        log_context["correlation_fingerprint"] = fingerprint
    logger.info("Agent workflow started", extra={**log_context, "started_at": started_at})
    try:
        result = await provider.generate(
            build_telegram_agent_prompt(source),
            response_model=TelegramAgentOutput,
            correlation_id=correlation_id,
            timeout_seconds=90.0,
        )
        output = validate_telegram_agent_output(result.output, source)
    except Exception as exc:
        failure_category = exc.code if isinstance(exc, AgentServiceError) else "workflow_error"
        logger.warning(
            "Agent workflow completed",
            extra={
                **log_context,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "duration_ms": (time.perf_counter() - start_clock) * 1000,
                "outcome": "failure",
                "failure_category": failure_category,
            },
        )
        raise
    logger.info(
        "Agent workflow completed",
        extra={
            **log_context,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "duration_ms": (time.perf_counter() - start_clock) * 1000,
            "outcome": "success",
            "workflow_status": output.status,
        },
    )
    return output
