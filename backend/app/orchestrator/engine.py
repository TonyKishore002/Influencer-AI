from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from typing import Any, Awaitable, Callable, Coroutine, Dict, List, Optional

from app.ai import AIMessage, AIRequest, AIRequestManager, AIToolCall, TokenUsage
from app.conversations import ConversationService
from app.core.exceptions import ProviderNotConfiguredError, ProviderRequestError, TaskCancelledError
from app.database import DatabaseManager
from app.identity import IdentityManager
from app.logging import get_logger
from app.memory import MemoryService
from app.security import PermissionLevel
from app.tasks import PendingApproval, PlanStep, TaskManager, TaskRecord, TaskStatus
from app.tools import ToolExecutionContext, ToolRegistry, ToolResult
from app.voice import VoiceService, VoiceState
from app.database import utc_now_iso

logger = get_logger("orchestrator")

OrchestratorEventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]

_MULTI_STEP_RE = re.compile(
    r"\b(plan|steps|workflow|organize|analyze|list files|read|write note|save note|check my|search memory)\b",
    re.IGNORECASE,
)

_LOCAL_TOOL_INTENT_RE = re.compile(
    r"\b(task|tasks|todo|note|notes|file|files|folder|directory|read|write|save|memory|memories|remember|search|find|lookup|workspace|tool|tools|list)\b",
    re.IGNORECASE,
)


class AgentOrchestrator:
    """Core STAINCY agent orchestration engine coordinating identity, memory, tools, AI, and tasks."""

    MAX_TOOL_ITERATIONS = 6
    MAX_CONSECUTIVE_TOOL_FAILURES = 3
    MAX_IDENTICAL_TOOL_CALLS = 2
    DEFAULT_AGENT_DEADLINE_SECONDS = 180.0

    def __init__(
        self,
        *,
        db: DatabaseManager,
        identity_manager: IdentityManager,
        memory_service: MemoryService,
        conversation_service: ConversationService,
        ai_manager: AIRequestManager,
        tool_registry: ToolRegistry,
        task_manager: TaskManager,
        voice_service: Optional[VoiceService] = None,
        auto_memory_enabled: bool = True,
        memory_retrieval_limit: int = 6,
        memory_min_relevance: float = 0.18,
        request_deadline_seconds: float = DEFAULT_AGENT_DEADLINE_SECONDS,
    ) -> None:
        self.db = db
        self.identity_manager = identity_manager
        self.memory_service = memory_service
        self.conversation_service = conversation_service
        self.ai_manager = ai_manager
        self.tool_registry = tool_registry
        self.task_manager = task_manager
        self.voice_service = voice_service
        self.auto_memory_enabled = auto_memory_enabled
        self.memory_retrieval_limit = memory_retrieval_limit
        self.memory_min_relevance = memory_min_relevance
        self.request_deadline_seconds = max(15.0, float(request_deadline_seconds))
        self._broadcaster: Optional[OrchestratorEventCallback] = None
        self._active_coroutines: Dict[str, asyncio.Task[Any]] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._in_flight_submissions: Dict[tuple[str, str], str] = {}

    def track_background_task(
        self,
        coro: Coroutine[Any, Any, Any],
        *,
        label: str = "background",
    ) -> asyncio.Task[Any]:
        """Retain strong reference to background asyncio.Task and log unexpected unhandled errors."""
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)

        def _done(done_task: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(done_task)
            if done_task.cancelled():
                return
            exc = done_task.exception()
            if exc is not None:
                logger.exception("Unhandled background orchestrator error (%s)", label, exc_info=exc)

        task.add_done_callback(_done)
        return task

    def set_broadcaster(self, broadcaster: OrchestratorEventCallback) -> None:
        self._broadcaster = broadcaster
        self.task_manager.set_broadcaster(broadcaster)

    async def _emit(self, event_name: str, payload: dict[str, Any]) -> None:
        if self._broadcaster is not None:
            try:
                await self._broadcaster(event_name, payload)
            except Exception as exc:
                logger.debug("Event emit skipped (%s)", exc)

    @staticmethod
    def classify_request(text: str) -> str:
        lower = text.lower()
        if any(k in lower for k in ("write a note", "save a note", "create note", "list files", "read file")):
            return "tool_assisted"
        if _MULTI_STEP_RE.search(text) and len(text.split()) >= 10:
            return "multi_step_task"
        return "chat"

    @staticmethod
    def build_plan(task_type: str) -> list[PlanStep]:
        if task_type == "multi_step_task":
            return [
                PlanStep(step_index=0, title="Retrieve context & relevant memories"),
                PlanStep(step_index=1, title="Analyze request & execute permitted tools"),
                PlanStep(step_index=2, title="Synthesize response & evaluate durable memory"),
            ]
        if task_type == "tool_assisted":
            return [
                PlanStep(step_index=0, title="Retrieve context & validate permissions"),
                PlanStep(step_index=1, title="Execute tool workflow & synthesize output"),
            ]
        return [
            PlanStep(step_index=0, title="Retrieve relevant context"),
            PlanStep(step_index=1, title="Reason & respond"),
        ]

    async def handle_user_message(
        self,
        *,
        conversation_id: Optional[str],
        user_text: str,
        provider_id: Optional[str] = None,
        model: Optional[str] = None,
        source: str = "text",
        request_id: Optional[str] = None,
    ) -> TaskRecord:
        req_id = request_id or f"req_{uuid.uuid4().hex[:10]}"
        clean_text = (user_text or "").strip()
        if not clean_text:
            raise ValueError("Message cannot be empty")

        session = (
            self.conversation_service.get_session(conversation_id)
            if conversation_id
            else self.conversation_service.get_or_create_default()
        )
        if session is None:
            session = self.conversation_service.create_session()

        dedup_key = (session.id, clean_text)
        existing_tid = self._in_flight_submissions.get(dedup_key)
        if existing_tid:
            existing_task = self.task_manager.get_task(existing_tid)
            if existing_task is not None and existing_task.status in (
                TaskStatus.RECEIVED,
                TaskStatus.ANALYZING,
                TaskStatus.PLANNING,
                TaskStatus.EXECUTING,
                TaskStatus.RESPONDING,
                TaskStatus.WAITING,
            ):
                logger.info("[%s] Deduplicated concurrent identical submission conv=%s task=%s", req_id, session.id, existing_tid)
                return existing_task

        task_type = self.classify_request(clean_text)
        task: Optional[TaskRecord] = None
        try:
            user_msg = self.conversation_service.add_message(
                session.id,
                role="user",
                content=clean_text,
            )
            task = self.task_manager.create_task(
                user_request=clean_text,
                conversation_id=session.id,
                task_type=task_type,
                checkpoint={
                    "request_id": req_id,
                    "conversation_id": session.id,
                    "user_message_id": user_msg.id,
                    "provider_id": provider_id,
                    "model": model,
                    "source": source,
                },
            )
            self._in_flight_submissions[dedup_key] = task.id
            active_pid, active_mdl = self.ai_manager.registry.get_active_selection()
            logger.info(
                "[%s] Request accepted conv=%s task=%s type=%s source=%s selected_provider=%s selected_model=%s",
                req_id,
                session.id,
                task.id,
                task_type,
                source,
                provider_id or active_pid,
                model or active_mdl,
            )

            await self._emit(
                "chat.message",
                {"conversation_id": session.id, "request_id": req_id, "message": user_msg.model_dump()},
            )
            await self._emit("task.updated", {"task": task.model_dump(), "message": "Task received"})
            return await self.run_task(task.id)
        except Exception as exc:
            logger.exception("[%s] Pre-execution failure conv=%s task=%s", req_id, session.id, task.id if task else None)
            if task is not None:
                failed = await self.task_manager.transition(
                    task.id,
                    TaskStatus.FAILED,
                    message=str(exc),
                    error_message=str(exc),
                    recoverable=False,
                )
                await self._emit(
                    "chat.error",
                    {
                        "conversation_id": session.id,
                        "task_id": task.id,
                        "request_id": req_id,
                        "code": "dispatch_error",
                        "error": str(exc),
                    },
                )
                return failed
            await self._emit(
                "chat.error",
                {
                    "conversation_id": session.id,
                    "request_id": req_id,
                    "code": "dispatch_error",
                    "error": str(exc),
                },
            )
            raise
        finally:
            if task is not None and self._in_flight_submissions.get(dedup_key) == task.id:
                self._in_flight_submissions.pop(dedup_key, None)

    def start_background_message(
        self,
        *,
        conversation_id: Optional[str],
        user_text: str,
        provider_id: Optional[str] = None,
        model: Optional[str] = None,
        source: str = "text",
        request_id: Optional[str] = None,
    ) -> asyncio.Task[TaskRecord]:
        return self.track_background_task(
            self.handle_user_message(
                conversation_id=conversation_id,
                user_text=user_text,
                provider_id=provider_id,
                model=model,
                source=source,
                request_id=request_id,
            ),
            label=f"chat_send:{conversation_id or 'default'}",
        )

    async def resume_task(self, task_id: str) -> TaskRecord:
        task = self.task_manager.get_task(task_id)
        if task is None:
            raise ValueError(f"Unknown task '{task_id}'")
        if task.status in (TaskStatus.COMPLETED, TaskStatus.CANCELLED):
            return task
        self.task_manager.get_cancel_event(task_id).clear()
        return await self.run_task(task_id, resuming=True)

    async def run_task(self, task_id: str, *, resuming: bool = False) -> TaskRecord:
        task = self.task_manager.get_task(task_id)
        if task is None:
            raise ValueError(f"Unknown task '{task_id}'")

        current = asyncio.current_task()
        if current is not None:
            self._active_coroutines[task_id] = current

        checkpoint = dict(task.checkpoint)
        conversation_id = task.conversation_id or checkpoint.get("conversation_id")
        if not conversation_id:
            session = self.conversation_service.get_or_create_default()
            conversation_id = session.id
        else:
            session = self.conversation_service.get_session(conversation_id) or self.conversation_service.get_or_create_default()

        is_voice = checkpoint.get("source") == "voice" and self.voice_service is not None
        responding_emitted = False

        try:
            self._check_cancelled(task_id)

            # ANALYZING
            if is_voice and self.voice_service is not None:
                await self.voice_service.set_state(VoiceState.THINKING)
            await self.task_manager.transition(
                task_id,
                TaskStatus.ANALYZING,
                message="Analyzing request & retrieving relevant context",
                error_message="" if resuming else None,
            )
            self._check_cancelled(task_id)

            # Retrieve bounded relevant memories respecting privacy controls for external AI providers
            privacy_cfg = self.db.get_setting("security.privacy", {})
            share_memories = (
                bool(privacy_cfg.get("share_memories_with_external_ai", True))
                if isinstance(privacy_cfg, dict)
                else True
            )
            share_project = (
                bool(privacy_cfg.get("share_project_context_with_external_ai", True))
                if isinstance(privacy_cfg, dict)
                else True
            )
            target_pid = checkpoint.get("provider_id") or self.ai_manager.registry.get_active_selection()[0]
            target_cfg = self.ai_manager.registry.get_config(target_pid)
            target_is_local = bool(target_cfg and target_cfg.is_local)

            auto_mem_setting = self.db.get_setting("memory.auto_select", self.auto_memory_enabled)
            if target_is_local or share_memories:
                mem_hits = await self.memory_service.retrieve_relevant_context(
                    task.user_request,
                    project_id=session.project_id if (target_is_local or share_project) else None,
                    limit=self.memory_retrieval_limit,
                    min_relevance=self.memory_min_relevance,
                )
                memory_snippets = [
                    f"[{h.memory.category.value}] {h.memory.content}" for h in mem_hits
                ]
            else:
                mem_hits = []
                memory_snippets = []

            # PLANNING
            plan = task.plan if (resuming and task.plan) else self.build_plan(task.task_type)
            if plan:
                plan[0].status = "completed"
            await self.task_manager.transition(
                task_id,
                TaskStatus.PLANNING,
                message="Prepared execution plan",
                plan=plan,
                current_step=1 if len(plan) > 1 else 0,
                checkpoint={
                    **checkpoint,
                    "memories_used": [h.memory.id for h in mem_hits],
                },
            )
            self._check_cancelled(task_id)

            # Compose grounded prompt & context window
            all_tool_specs = self.tool_registry.to_ai_tool_specs()
            include_tools_for_turn = (
                not target_is_local
                or task.task_type != "chat"
                or bool(_LOCAL_TOOL_INTENT_RE.search(task.user_request))
            )
            tool_specs = all_tool_specs if include_tools_for_turn else []
            system_prompt = self.identity_manager.compose_system_prompt(
                session_summary=session.summary if (target_is_local or share_memories) else "",
                relevant_memories=memory_snippets,
                active_project_id=session.project_id if (target_is_local or share_project) else None,
                available_tool_names=[t.name for t in tool_specs],
            )
            history_records = self.conversation_service.get_messages(session.id, limit=100)
            ai_messages, _ = self.conversation_service.context_manager.select_recent_messages(
                history_records
            )
            if not ai_messages or ai_messages[-1].content != task.user_request:
                ai_messages.append(AIMessage(role="user", content=task.user_request))

            # EXECUTING
            if len(plan) > 1:
                plan[1].status = "in_progress"
            await self.task_manager.transition(
                task_id,
                TaskStatus.EXECUTING,
                message="Executing reasoning & permitted tool loop",
                plan=plan,
                current_step=1 if len(plan) > 1 else 0,
            )

            pref_provider = checkpoint.get("provider_id")
            pref_model = checkpoint.get("model") or ""
            prior_completed_tools: dict[str, dict[str, Any]] = dict(
                checkpoint.get("completed_tools_by_sig") or {}
            )
            pinned_provider_id: Optional[str] = (
                checkpoint.get("tool_provider_id") if prior_completed_tools else None
            ) or pref_provider
            pinned_model: str = (
                (checkpoint.get("tool_model") or "") if prior_completed_tools else ""
            ) or pref_model
            fallback_info: Optional[dict[str, str]] = (
                dict(checkpoint["provider_fallback"])
                if isinstance(checkpoint.get("provider_fallback"), dict)
                else None
            )
            turn_tool_sigs: set[str] = set()
            tool_call_counts: dict[str, int] = {}
            consecutive_tool_failures = 0
            executed_tool_records: list[dict[str, Any]] = []
            executed_tool_results: list[dict[str, Any]] = []
            final_text = ""
            used_provider_id = ""
            used_model = ""
            total_usage = TokenUsage()
            req_id = str(checkpoint.get("request_id") or f"req_{uuid.uuid4().hex[:10]}")
            brain_core = getattr(self.ai_manager.registry, "_brain_core", None)
            effective_deadline = self.request_deadline_seconds
            if brain_core is not None:
                effective_deadline = max(
                    effective_deadline,
                    float(brain_core.get_inference_config().total_timeout_seconds) + 20.0,
                )
            agent_deadline = time.monotonic() + effective_deadline

            await self._emit(
                "chat.stream_start",
                {
                    "conversation_id": session.id,
                    "task_id": task_id,
                    "request_id": req_id,
                    "phase": "connecting",
                    "provider_id": pinned_provider_id or target_pid,
                    "model": pinned_model or pref_model,
                },
            )

            for iteration in range(self.MAX_TOOL_ITERATIONS):
                self._check_cancelled(task_id)
                remaining_budget = agent_deadline - time.monotonic()
                if remaining_budget <= 1.0:
                    raise ProviderRequestError(
                        pinned_provider_id or target_pid,
                        f"Request exceeded the {self.request_deadline_seconds:.0f}s overall agent execution deadline.",
                        status_code=504,
                        retryable=False,
                        error_category="timeout",
                    )

                iter_text_parts: list[str] = []
                iter_tool_calls: list[AIToolCall] = []
                iter_provider_steps: list[dict[str, Any]] = []
                marked_responding = False

                allow_turn_fallback = (
                    pinned_provider_id is None
                    and iteration == 0
                    and not executed_tool_records
                    and not prior_completed_tools
                )
                req = AIRequest(
                    model=pinned_model or pref_model,
                    messages=ai_messages,
                    system_prompt=system_prompt,
                    tools=tool_specs,
                    stream=True,
                )

                default_budget = max(
                    self.ai_manager.DEFAULT_TOTAL_REQUEST_BUDGET_SECONDS,
                    float(target_cfg.timeout_seconds) if target_cfg else 0.0,
                    float(brain_core.get_inference_config().total_timeout_seconds) + 15.0 if brain_core else 0.0,
                )
                iter_budget = min(default_budget, remaining_budget)
                await self._emit(
                    "chat.phase",
                    {
                        "conversation_id": session.id,
                        "task_id": task_id,
                        "request_id": req_id,
                        "phase": "generating",
                        "provider_id": pinned_provider_id or target_pid,
                        "model": pinned_model or pref_model,
                    },
                )
                async for pid, mdl, chunk in self.ai_manager.generate_stream(
                    req,
                    provider_id=pinned_provider_id,
                    allow_fallback=allow_turn_fallback,
                    cancel_check=lambda: self.task_manager.is_cancelled(task_id),
                    deadline_seconds=iter_budget,
                    request_id=req_id,
                ):
                    self._check_cancelled(task_id)
                    used_provider_id = pid
                    used_model = mdl
                    if pinned_provider_id is None:
                        pinned_provider_id = pid
                        pinned_model = mdl
                    if chunk.event_type == "provider_fallback":
                        from_cfg = self.ai_manager.registry.get_config(chunk.fallback_from or "")
                        to_cfg = self.ai_manager.registry.get_config(pid)
                        fallback_info = {
                            "from_provider_id": chunk.fallback_from or "",
                            "from_display_name": from_cfg.display_name if from_cfg else (chunk.fallback_from or "Primary provider"),
                            "to_provider_id": pid,
                            "to_display_name": to_cfg.display_name if to_cfg else pid,
                            "to_model": mdl,
                            "reason": chunk.fallback_reason or "",
                        }
                        checkpoint["provider_fallback"] = fallback_info
                        await self._emit(
                            "provider.fallback",
                            {
                                "conversation_id": session.id,
                                "task_id": task_id,
                                "request_id": req_id,
                                **fallback_info,
                            },
                        )
                    elif chunk.event_type == "text_delta" and chunk.text:
                        if not marked_responding:
                            marked_responding = True
                            await self.task_manager.transition(
                                task_id,
                                TaskStatus.RESPONDING,
                                message="Streaming response",
                            )
                        if is_voice and not responding_emitted and self.voice_service is not None:
                            responding_emitted = True
                            await self.voice_service.set_state(VoiceState.RESPONDING)
                        iter_text_parts.append(chunk.text)
                        await self._emit(
                            "chat.delta",
                            {
                                "conversation_id": session.id,
                                "task_id": task_id,
                                "request_id": req_id,
                                "delta": chunk.text,
                                "provider_id": pid,
                                "model": mdl,
                            },
                        )
                    elif chunk.event_type == "tool_call" and chunk.tool_call is not None:
                        iter_tool_calls.append(chunk.tool_call)
                    elif chunk.event_type == "provider_steps" and chunk.provider_steps:
                        iter_provider_steps = chunk.provider_steps
                    elif chunk.event_type == "usage" and chunk.usage is not None:
                        total_usage.input_tokens += chunk.usage.input_tokens
                        total_usage.output_tokens += chunk.usage.output_tokens
                        total_usage.total_tokens += chunk.usage.total_tokens

                iter_text = "".join(iter_text_parts)
                if not iter_tool_calls:
                    final_text = iter_text
                    break

                await self.task_manager.transition(
                    task_id,
                    TaskStatus.EXECUTING,
                    message=f"Executing {len(iter_tool_calls)} tool call(s)",
                )

                # Append assistant tool call step (plus verbatim provider steps like Gemini thought signatures)
                ai_messages.append(
                    AIMessage(
                        role="assistant",
                        content=iter_text,
                        tool_calls=iter_tool_calls,
                        provider_steps=iter_provider_steps,
                    )
                )

                for tc in iter_tool_calls:
                    self._check_cancelled(task_id)
                    tool_def = self.tool_registry.get(tc.name)
                    call_sig = f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, separators=(',', ':'))}"
                    prior_sig_count = tool_call_counts.get(call_sig, 0)
                    tool_call_counts[call_sig] = prior_sig_count + 1
                    is_side_effecting = bool(
                        tool_def is None
                        or tool_def.permission_level != PermissionLevel.READ_ONLY
                        or tool_def.requires_approval
                        or tool_def.is_filesystem_write
                    )

                    if resuming and call_sig in prior_completed_tools:
                        logger.info(
                            "[%s] Reusing recorded tool result for '%s' on task %s resume",
                            req_id,
                            tc.name,
                            task_id,
                        )
                        res = ToolResult.model_validate(prior_completed_tools[call_sig])
                    elif (call_sig in turn_tool_sigs and is_side_effecting) or (prior_sig_count >= self.MAX_IDENTICAL_TOOL_CALLS):
                        logger.warning(
                            "[%s] Blocked duplicate/looping tool call '%s' inside task %s (count=%d)",
                            req_id,
                            tc.name,
                            task_id,
                            prior_sig_count + 1,
                        )
                        res = ToolResult(
                            tool_name=tc.name,
                            success=False,
                            error=(
                                f"Duplicate execution prevented: tool '{tc.name}' with identical "
                                "arguments already executed in this task."
                            ),
                        )
                    else:
                        approved = False
                        if tool_def is not None and self.tool_registry.needs_approval(tool_def):
                            approval = PendingApproval(
                                approval_id=f"apr_{tc.id}",
                                tool_name=tc.name,
                                permission_level=tool_def.permission_level.value,
                                arguments=tc.arguments,
                                reason=f"STAINCY requested permission to execute '{tc.name}'.",
                                requested_at=utc_now_iso(),
                            )
                            approved = await self.task_manager.wait_for_approval(task_id, approval)
                            self._check_cancelled(task_id)
                            await self.task_manager.transition(
                                task_id,
                                TaskStatus.EXECUTING,
                                message=f"Resuming execution after user decision for '{tc.name}'",
                            )

                        await self._emit(
                            "tool.activity",
                            {
                                "conversation_id": session.id,
                                "task_id": task_id,
                                "request_id": req_id,
                                "tool_name": tc.name,
                                "status": "running",
                                "arguments": tc.arguments,
                            },
                        )
                        rem_for_tool = max(2.0, min(25.0, agent_deadline - time.monotonic()))
                        res = await self.tool_registry.execute(
                            tc.name,
                            tc.arguments,
                            ToolExecutionContext(
                                task_id=task_id,
                                conversation_id=session.id,
                                project_id=session.project_id,
                            ),
                            approved=approved,
                            timeout_seconds=rem_for_tool,
                        )
                        turn_tool_sigs.add(call_sig)
                        if res.success:
                            prior_completed_tools[call_sig] = res.model_dump()
                            checkpoint["completed_tools_by_sig"] = prior_completed_tools
                            checkpoint["tool_provider_id"] = used_provider_id or pinned_provider_id
                            checkpoint["tool_model"] = used_model or pinned_model

                    if res.success:
                        consecutive_tool_failures = 0
                    else:
                        consecutive_tool_failures += 1

                    executed_tool_records.append(tc.model_dump())
                    executed_tool_results.append(res.model_dump())
                    await self._emit(
                        "tool.activity",
                        {
                            "conversation_id": session.id,
                            "task_id": task_id,
                            "request_id": req_id,
                            "tool_name": tc.name,
                            "status": "completed" if res.success else "error",
                            "result": res.model_dump(),
                        },
                    )
                    tool_payload = json.dumps(res.output if res.success else {"error": res.error})
                    ai_messages.append(
                        AIMessage(
                            role="tool",
                            content=tool_payload,
                            tool_call_id=tc.id,
                            tool_name=tc.name,
                            is_error=not res.success,
                        )
                    )

                    if consecutive_tool_failures >= self.MAX_CONSECUTIVE_TOOL_FAILURES:
                        logger.warning("[%s] Halting tool loop after %d consecutive tool failures (task=%s)", req_id, consecutive_tool_failures, task_id)
                        final_text = (
                            f"I stopped trying tools after {consecutive_tool_failures} consecutive failures. "
                            f"Latest issue: {res.error or 'Tool execution failed.'}"
                        )
                        break

                if final_text:
                    break

                # Persist completed tool checkpoint before the model continuation turn
                await self.task_manager.transition(
                    task_id,
                    TaskStatus.EXECUTING,
                    message="Continuing reasoning with completed tool output",
                    checkpoint=checkpoint,
                )

            if not final_text:
                final_text = (
                    "I reached the tool-execution step limit for this turn. "
                    "You can ask me to continue from the completed steps."
                )

            self._check_cancelled(task_id)

            # Mark plan completed
            for step in plan:
                step.status = "completed"

            assistant_msg = self.conversation_service.add_message(
                session.id,
                role="assistant",
                content=final_text,
                tool_calls=executed_tool_records,
                tool_results=executed_tool_results,
                task_id=task_id,
                provider_id=used_provider_id,
                model=used_model,
                token_usage=total_usage.model_dump(),
            )

            # Selective memory evaluation & bounded auto-summarization (never blocks completion on failure)
            stored_memory = await self.memory_service.consider_interaction(
                user_message=task.user_request,
                assistant_response=final_text,
                conversation_id=session.id,
                task_id=task_id,
                project_id=session.project_id,
                enabled=bool(auto_mem_setting),
            )
            try:
                await asyncio.wait_for(
                    self.conversation_service.maybe_auto_summarize(
                        session.id,
                        ai_manager=self.ai_manager,
                    ),
                    timeout=15.0,
                )
            except Exception as sum_exc:
                logger.debug("[%s] Background auto-summarization skipped: %s", req_id, sum_exc)

            completed = await self.task_manager.transition(
                task_id,
                TaskStatus.COMPLETED,
                message="Task completed",
                plan=plan,
                current_step=max(0, len(plan) - 1),
                result_text=final_text,
                recoverable=False,
                checkpoint={
                    **checkpoint,
                    "assistant_message_id": assistant_msg.id,
                    "stored_memory_id": stored_memory.id if stored_memory else None,
                    "handled_by_provider_id": used_provider_id,
                    "handled_by_model": used_model,
                    "provider_fallback": fallback_info,
                },
            )
            logger.info("[%s] Task completed task=%s conv=%s provider=%s model=%s", req_id, task_id, session.id, used_provider_id, used_model)
            await self._emit(
                "chat.completed",
                {
                    "conversation_id": session.id,
                    "task_id": task_id,
                    "request_id": req_id,
                    "message": assistant_msg.model_dump(),
                    "memories_retrieved": len(mem_hits),
                    "memory_stored": stored_memory.model_dump() if stored_memory else None,
                    "provider_fallback": fallback_info,
                },
            )
            if (
                is_voice
                and self.voice_service is not None
                and final_text.strip()
                and self.voice_service.get_settings().auto_speak_responses
            ):
                try:
                    await self.voice_service.speak(final_text)
                except Exception as tts_exc:
                    logger.warning("Voice TTS failed after response completion: %s", tts_exc)
            elif is_voice and self.voice_service is not None:
                await self.voice_service.set_state(VoiceState.IDLE)
            return completed

        except TaskCancelledError as exc:
            logger.info("[%s] Task %s cancelled", req_id, task_id)
            if is_voice and self.voice_service is not None:
                await self.voice_service.set_state(VoiceState.INTERRUPTED)
                await self.voice_service.set_state(VoiceState.IDLE)
            failed_or_cancelled = await self.task_manager.cancel_task(task_id, exc.message)
            await self._emit(
                "chat.cancelled",
                {"conversation_id": session.id, "task_id": task_id, "request_id": req_id, "message": exc.message},
            )
            return failed_or_cancelled
        except asyncio.CancelledError:
            logger.info("[%s] Task %s execution coroutine cancelled", req_id, task_id)
            if is_voice and self.voice_service is not None:
                await self.voice_service.set_state(VoiceState.INTERRUPTED)
                await self.voice_service.set_state(VoiceState.IDLE)
            cancelled = await self.task_manager.cancel_task(task_id, "Execution stopped by user")
            await self._emit(
                "chat.cancelled",
                {"conversation_id": session.id, "task_id": task_id, "request_id": req_id, "message": "Execution stopped by user"},
            )
            return cancelled
        except (ProviderNotConfiguredError, ProviderRequestError) as exc:
            logger.warning("[%s] Task %s failed due to AI provider error: %s", req_id, task_id, exc.message)
            if is_voice and self.voice_service is not None:
                await self.voice_service.set_state(VoiceState.ERROR, error=exc.message)
            err_cat = getattr(exc, "error_category", None) or exc.code
            is_recoverable = bool(
                getattr(exc, "retryable", False)
                or "timeout" in str(err_cat).lower()
                or err_cat in ("network", "capacity_unavailable")
            )
            failed = await self.task_manager.transition(
                task_id,
                TaskStatus.FAILED,
                message=exc.message,
                error_message=exc.message,
                recoverable=is_recoverable,
            )
            await self._emit(
                "chat.error",
                {
                    "conversation_id": session.id,
                    "task_id": task_id,
                    "request_id": req_id,
                    "code": exc.code,
                    "error_category": err_cat,
                    "recoverable": is_recoverable,
                    "error": exc.message,
                },
            )
            return failed
        except Exception as exc:
            logger.exception("[%s] Task %s failed unexpectedly", req_id, task_id)
            failed = await self.task_manager.transition(
                task_id,
                TaskStatus.FAILED,
                message=str(exc),
                error_message=str(exc),
                recoverable=False,
            )
            await self._emit(
                "chat.error",
                {
                    "conversation_id": session.id,
                    "task_id": task_id,
                    "request_id": req_id,
                    "code": "internal_error",
                    "error": str(exc),
                },
            )
            return failed
        finally:
            self._active_coroutines.pop(task_id, None)

    def _check_cancelled(self, task_id: str) -> None:
        if self.task_manager.is_cancelled(task_id):
            raise TaskCancelledError(task_id)

    async def stop_active_generation(self, conversation_id: Optional[str] = None) -> list[str]:
        stopped_ids: list[str] = []
        if conversation_id:
            cancelled = await self.task_manager.cancel_active_for_conversation(conversation_id)
            stopped_ids = [t.id for t in cancelled]
        else:
            for tid, coro in list(self._active_coroutines.items()):
                await self.task_manager.cancel_task(tid, "Stopped by user")
                if not coro.done():
                    coro.cancel()
                stopped_ids.append(tid)
        for tid in stopped_ids:
            coro = self._active_coroutines.get(tid)
            if coro and not coro.done():
                coro.cancel()
        return stopped_ids
