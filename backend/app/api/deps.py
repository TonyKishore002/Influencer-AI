from __future__ import annotations

from fastapi import Request

from app.core.container import AppContainer
from app.websocket import WebSocketManager


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_ws_manager(request: Request) -> WebSocketManager:
    return request.app.state.ws_manager
