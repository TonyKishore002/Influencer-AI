from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    id: str
    display_name: str
    context_window: int = 128000
    supports_streaming: bool = True
    supports_tools: bool = True
    notes: str = ""


class ProviderCapabilities(BaseModel):
    supports_text: bool = True
    supports_streaming: bool = True
    supports_tools: bool = True
    supports_conversation_context: bool = True
    supports_system_prompt: bool = True
    supports_usage_tracking: bool = True


class ProviderConfig(BaseModel):
    id: str
    display_name: str
    provider_type: Literal[
        "gemini",
        "groq",
        "openai",
        "anthropic",
        "openrouter",
        "mistral",
        "cloudflare",
        "openai_compatible",
        "ollama",
        "brain_local",
    ]
    base_url: str = ""
    default_model: str
    available_models: List[ModelSpec] = Field(default_factory=list)
    enabled: bool = True
    is_local: bool = False
    requires_api_key: bool = True
    priority: int = 100
    timeout_seconds: float = 60.0
    max_retries: int = 2
    pricing_summary: str = ""
    privacy_policy: str = ""
    docs_url: str = ""
    extra_config: Dict[str, Any] = Field(default_factory=dict)
    last_test_status: str = "untested"
    last_test_message: str = ""
    last_tested_at: Optional[str] = None
    updated_at: Optional[str] = None


class ProviderPublicStatus(BaseModel):
    id: str
    display_name: str
    provider_type: str
    base_url: str
    default_model: str
    available_models: List[ModelSpec]
    enabled: bool
    is_local: bool
    requires_api_key: bool
    has_api_key: bool
    api_key_source: str = "none"
    masked_api_key: str = ""
    is_configured: bool
    is_active: bool = False
    is_backup: bool = False
    priority: int
    timeout_seconds: float
    max_retries: int
    pricing_summary: str = ""
    privacy_policy: str = ""
    docs_url: str = ""
    account_id: str = ""
    capabilities: ProviderCapabilities = Field(default_factory=ProviderCapabilities)
    health: Dict[str, Any] = Field(default_factory=dict)
    last_error: str = ""
    last_error_at: Optional[str] = None
    last_test_status: str
    last_test_message: str
    last_tested_at: Optional[str] = None


class AIToolSpec(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any]


class AIToolCall(BaseModel):
    id: str
    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    signature: Optional[str] = None


class AIMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: List[AIToolCall] = Field(default_factory=list)
    provider_steps: List[Dict[str, Any]] = Field(default_factory=list)
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    is_error: bool = False


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class AIRequest(BaseModel):
    model: str
    messages: List[AIMessage]
    system_prompt: str = ""
    tools: List[AIToolSpec] = Field(default_factory=list)
    stream: bool = True
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None


class AIStreamChunk(BaseModel):
    event_type: Literal[
        "text_delta",
        "thought_delta",
        "tool_call",
        "provider_steps",
        "provider_fallback",
        "usage",
        "done",
    ]
    text: str = ""
    tool_call: Optional[AIToolCall] = None
    provider_steps: List[Dict[str, Any]] = Field(default_factory=list)
    usage: Optional[TokenUsage] = None
    finish_reason: Optional[str] = None
    interaction_id: Optional[str] = None
    fallback_from: Optional[str] = None
    fallback_reason: Optional[str] = None
    rate_limit_details: Dict[str, Any] = Field(default_factory=dict)


class AIResponse(BaseModel):
    provider_id: str
    model: str
    content: str
    tool_calls: List[AIToolCall] = Field(default_factory=list)
    provider_steps: List[Dict[str, Any]] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: str = "stop"
    interaction_id: Optional[str] = None
    fallback_from: Optional[str] = None
    fallback_reason: Optional[str] = None
    rate_limit_details: Dict[str, Any] = Field(default_factory=dict)


class ConnectionTestResult(BaseModel):
    provider_id: str
    success: bool
    status: Literal["ok", "unconfigured", "auth_error", "unreachable", "error"]
    message: str
    latency_ms: Optional[float] = None
    discovered_models: List[str] = Field(default_factory=list)
    rate_limit_details: Dict[str, Any] = Field(default_factory=dict)
