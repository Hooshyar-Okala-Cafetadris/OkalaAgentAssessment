"""Protected route group reserved for the approved AI workflow endpoints."""

from fastapi import APIRouter, Depends

from app.api.v1.attempt_event_summary import router as attempt_event_summary_router
from app.api.v1.assistant_chat import router as assistant_chat_router
from app.api.v1.hr_reporting import router as hr_reporting_router
from app.api.v1.question_assistant import router as question_assistant_router
from app.api.v1.telegram_agent import router as telegram_agent_router
from app.core.authentication import require_backend_service_auth


def create_protected_workflow_router() -> APIRouter:
    """Create the single route group for all authenticated workflow endpoints."""

    router = APIRouter(
        prefix="/api/v1/workflows",
        dependencies=[Depends(require_backend_service_auth)],
    )
    router.include_router(attempt_event_summary_router)
    router.include_router(hr_reporting_router)
    router.include_router(assistant_chat_router)
    router.include_router(question_assistant_router)
    router.include_router(telegram_agent_router)
    return router


router = create_protected_workflow_router()
