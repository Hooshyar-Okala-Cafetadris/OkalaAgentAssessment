"""Protected API endpoint for Telegram exam request extraction."""

from fastapi import APIRouter, Depends, Request

from app.api.dependencies.llm_provider import get_llm_provider
from app.core.correlation import request_correlation_id
from app.integrations.llm.protocol import LLMProvider
from app.schemas.telegram_agent import TelegramAgentInput, TelegramAgentOutput
from app.services.workflows.telegram_agent import handle_telegram_agent


router = APIRouter()


@router.post("/telegram-agent", response_model=TelegramAgentOutput)
async def telegram_agent(
    payload: TelegramAgentInput,
    request: Request,
    provider: LLMProvider = Depends(get_llm_provider),
) -> TelegramAgentOutput:
    return await handle_telegram_agent(
        payload,
        provider=provider,
        correlation_id=request_correlation_id(request),
    )
