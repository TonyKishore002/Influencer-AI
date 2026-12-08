from __future__ import annotations

from typing import Optional
import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.core.container import AppContainer
from app.logging import get_logger
from .deps import get_container

logger = get_logger("api.conversations")
router = APIRouter(prefix="/api", tags=["conversations"])


class CreateConversationRequest(BaseModel):
    title: str = "New Conversation"
    project_id: Optional[str] = None


class UpdateConversationRequest(BaseModel):
    title: Optional[str] = None
    project_id: Optional[str] = None


class ChatSendRequest(BaseModel):
    conversation_id: Optional[str] = None
    message: str
    provider_id: Optional[str] = None
    model: Optional[str] = None
    source: str = "text"


@router.get("/conversations")
async def list_conversations(container: AppContainer = Depends(get_container)) -> dict[str, object]:
    sessions = container.conversation_service.list_sessions()
    return {"conversations": [s.model_dump() for s in sessions]}


@router.post("/conversations")
async def create_conversation(
    body: CreateConversationRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    session = container.conversation_service.create_session(
        title=body.title,
        project_id=body.project_id,
    )
    return {"conversation": session.model_dump()}


@router.get("/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    session = container.conversation_service.get_session(conversation_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    messages = container.conversation_service.get_messages(conversation_id)
    return {
        "conversation": session.model_dump(),
        "messages": [m.model_dump() for m in messages],
    }


@router.patch("/conversations/{conversation_id}")
async def update_conversation(
    conversation_id: str,
    body: UpdateConversationRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    updated = container.conversation_service.update_session(
        conversation_id,
        title=body.title,
        project_id=body.project_id,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"conversation": updated.model_dump()}


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    deleted = container.conversation_service.delete_session(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True}


@router.post("/conversations/{conversation_id}/summarize")
async def summarize_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    try:
        updated = await container.conversation_service.summarize_session(
            conversation_id,
            ai_manager=container.ai_manager,
            keep_recent=4,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"conversation": updated.model_dump()}


@router.post("/chat")
async def send_chat(
    body: ChatSendRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    req_id = f"req_{uuid.uuid4().hex[:10]}"
    logger.info("[%s] HTTP POST /api/chat conv=%s source=%s", req_id, body.conversation_id, body.source)
    try:
        task = await container.orchestrator.handle_user_message(
            conversation_id=body.conversation_id,
            user_text=body.message,
            provider_id=body.provider_id,
            model=body.model,
            source=body.source,
            request_id=req_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    conv_id = task.conversation_id or body.conversation_id
    messages = container.conversation_service.get_messages(conv_id) if conv_id else []
    return {
        "request_id": req_id,
        "task": task.model_dump(),
        "conversation_id": conv_id,
        "messages": [m.model_dump() for m in messages[-4:]],
    }


@router.post("/chat/stop")
async def stop_chat(
    conversation_id: Optional[str] = None,
    container: AppContainer = Depends(get_container),
) -> dict[str, object]:
    stopped = await container.orchestrator.stop_active_generation(conversation_id)
    logger.info("HTTP POST /api/chat/stop conv=%s stopped=%s", conversation_id, stopped)
    return {"stopped_task_ids": stopped}
