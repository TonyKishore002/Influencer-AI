from __future__ import annotations

from dataclasses import dataclass

from app.agent import ProactiveManager
from app.ai import AIRequestManager, ProviderRegistry
from app.brain import BrainCore
from app.config import AppSettings
from app.conversations import ConversationService
from app.database import DatabaseManager
from app.identity import IdentityManager
from app.logging import configure_logging, get_logger
from app.memory import MemoryService
from app.orchestrator import AgentOrchestrator
from app.security import PathSandbox, PermissionManager, PermissionPolicy, SecretStore
from app.tasks import TaskManager
from app.tools import ToolRegistry, register_builtin_tools
from app.voice import VoiceService, VoiceSettings

logger = get_logger("container")


@dataclass
class AppContainer:
    settings: AppSettings
    db: DatabaseManager
    secrets: SecretStore
    permissions: PermissionManager
    sandbox: PathSandbox
    identity_manager: IdentityManager
    memory_service: MemoryService
    brain_core: BrainCore
    provider_registry: ProviderRegistry
    ai_manager: AIRequestManager
    task_manager: TaskManager
    tool_registry: ToolRegistry
    conversation_service: ConversationService
    voice_service: VoiceService
    orchestrator: AgentOrchestrator
    proactive_manager: ProactiveManager
    recovered_task_ids: list[str]
    applied_migrations: list[str]

    @classmethod
    def create(cls, settings: AppSettings, *, prefer_dpapi: bool = True) -> "AppContainer":
        settings.ensure_directories()
        configure_logging(settings.resolved_log_dir(), level=settings.log_level)

        db = DatabaseManager(settings.resolved_db_path())
        applied_migrations = db.initialize()

        secrets = SecretStore(
            db,
            settings.resolved_secret_key_path(),
            prefer_dpapi=prefer_dpapi,
        )
        permissions = PermissionManager(
            db,
            default_policy=PermissionPolicy(
                microphone_enabled=settings.mic_permission_granted,
                camera_enabled=settings.camera_permission_granted,
                screen_access_enabled=settings.screen_permission_granted,
                require_approval_for_writes=settings.require_approval_for_writes,
            ),
        )
        notes_dir = settings.resolved_data_dir() / "notes"
        sandbox = PathSandbox(settings.resolved_permitted_roots(), notes_root=notes_dir)

        identity_manager = IdentityManager(db, settings.identity_path)
        identity_manager.initialize()

        memory_service = MemoryService(db)
        brain_core = BrainCore(db, settings.resolved_brain_root())
        brain_core.initialize()

        provider_registry = ProviderRegistry(
            db,
            secrets,
            default_provider_id=settings.default_provider,
            default_model=settings.default_model,
        )
        provider_registry.attach_brain_core(brain_core)
        provider_registry.initialize()

        ai_manager = AIRequestManager(provider_registry, db)
        task_manager = TaskManager(db)
        recovered = task_manager.recover_interrupted_tasks()

        tool_registry = ToolRegistry(db, permissions)
        register_builtin_tools(
            tool_registry,
            sandbox=sandbox,
            memory_service=memory_service,
            task_manager=task_manager,
            max_file_read_bytes=settings.max_file_read_bytes,
        )

        conversation_service = ConversationService(
            db, max_context_tokens=settings.max_context_tokens
        )
        conversation_service.get_or_create_default()

        voice_service = VoiceService(
            db=db,
            permissions=permissions,
            provider_registry=provider_registry,
            default_settings=VoiceSettings(
                stt_provider=settings.default_stt_provider,
                whisper_model=settings.default_whisper_model,
                tts_provider=settings.default_tts_provider,
                tts_speed=settings.default_tts_speed,
            ),
        )

        orchestrator = AgentOrchestrator(
            db=db,
            identity_manager=identity_manager,
            memory_service=memory_service,
            conversation_service=conversation_service,
            ai_manager=ai_manager,
            tool_registry=tool_registry,
            task_manager=task_manager,
            voice_service=voice_service,
            auto_memory_enabled=settings.auto_memory_selection,
            memory_retrieval_limit=settings.memory_retrieval_limit,
            memory_min_relevance=settings.memory_min_relevance,
        )

        proactive_manager = ProactiveManager(
            db=db,
            task_manager=task_manager,
            workspace_root=settings.workspace_root,
            brain_core=brain_core,
        )

        db.log_activity(
            category="system",
            action="backend_started",
            message=f"STAINCY backend initialized ({len(recovered)} interrupted task(s) recovered)",
        )

        return cls(
            settings=settings,
            db=db,
            secrets=secrets,
            permissions=permissions,
            sandbox=sandbox,
            identity_manager=identity_manager,
            memory_service=memory_service,
            brain_core=brain_core,
            provider_registry=provider_registry,
            ai_manager=ai_manager,
            task_manager=task_manager,
            tool_registry=tool_registry,
            conversation_service=conversation_service,
            voice_service=voice_service,
            orchestrator=orchestrator,
            proactive_manager=proactive_manager,
            recovered_task_ids=[t.id for t in recovered],
            applied_migrations=applied_migrations,
        )

    def shutdown(self) -> None:
        logger.info("Shutting down STAINCY backend container")
        try:
            if self.voice_service.recorder.is_recording:
                self.voice_service.recorder.stop()
            self.voice_service.recorder.stop_playback()
        except Exception:
            pass
        self.db.log_activity(
            category="system",
            action="backend_stopped",
            message="STAINCY backend shut down cleanly",
        )
        self.db.close()
