"""Telegram Agent workflow registration for the shared Agent client."""

from app.integrations.agents.agent_client import register_workflow

TELEGRAM_AGENT_PATH = "/api/v1/workflows/telegram-agent"
TELEGRAM_AGENT_OPERATION = "telegram_agent_extraction"

register_workflow(
    "app.integrations.agents.telegram_agent_registry",
    frozenset({TELEGRAM_AGENT_PATH}),
    {TELEGRAM_AGENT_PATH: TELEGRAM_AGENT_OPERATION},
)
