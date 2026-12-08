from .routes_brain import router as brain_router
from .routes_conversations import router as conversations_router
from .routes_identity import router as identity_router
from .routes_memory import router as memory_router
from .routes_proactive import router as proactive_router
from .routes_providers import router as providers_router
from .routes_system import router as system_router
from .routes_tasks import router as tasks_router
from .routes_tools import router as tools_router
from .routes_voice import router as voice_router

ALL_ROUTERS = [
    system_router,
    identity_router,
    providers_router,
    brain_router,
    conversations_router,
    tasks_router,
    memory_router,
    proactive_router,
    tools_router,
    voice_router,
]

__all__ = ["ALL_ROUTERS"]
