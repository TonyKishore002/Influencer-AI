from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

DatasetStage = Literal["raw", "curated", "training", "validation", "evaluation"]
ModelVersionStatus = Literal[
    "Base",
    "Experimental",
    "Training",
    "Trained",
    "Evaluated",
    "Approved",
    "Archived",
]


class HardwareProfile(BaseModel):
    cpu_model: str = "AMD Ryzen 5 7530U"
    physical_cores: int = 6
    logical_processors: int = 12
    ram_gb: float = 16.0
    ram_type: str = "DDR4"
    gpu_summary: str = "Integrated AMD Radeon Graphics (no dedicated NVIDIA GPU)"
    supports_cuda: bool = False
    cpu_inference_sweet_spot: str = "1.7B–4B Q4_K_M models (~2.0–4.5 GB RAM with 4K context)"
    training_hardware_note: str = (
        "Local 16 GB DDR4 CPU runs 1.7B–4B Q4_K_M inference smoothly (10–25 tok/s). "
        "3B–4B QLoRA requires external CUDA GPU (>=8–12 GB VRAM), while ultra-light <=150M models "
        "(e.g., SmolLM2-135M-Instruct) support resource-guarded local CPU LoRA experiments."
    )


class FoundationModelSpec(BaseModel):
    model_id: str
    ollama_tag: str
    huggingface_repo: str
    display_name: str
    family: str
    parameter_count: str
    license: str
    recommended_quantization: str
    approx_weights_ram_gb: float
    approx_total_ram_gb_4k_ctx: float
    native_context_window: int
    recommended_num_ctx: int
    supports_tools: bool
    supports_streaming: bool = True
    expected_cpu_tok_per_sec: str
    fine_tune_support: str
    recommendation_tier: Literal["primary", "fallback", "installed_baseline", "ultra_light", "training_testbed", "reference"]
    suitability_summary: str


class BrainInferenceConfig(BaseModel):
    runtime: str = "ollama"
    active_model: str = "llama3.2:3b"
    fallback_model: str = "qwen2.5:3b"
    num_ctx: int = Field(default=4096, ge=512, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=64, le=8192)
    repeat_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    connect_timeout_seconds: float = Field(default=5.0, ge=1.0, le=30.0)
    first_token_timeout_seconds: float = Field(default=75.0, ge=5.0, le=300.0)
    stream_idle_timeout_seconds: float = Field(default=45.0, ge=5.0, le=180.0)
    total_timeout_seconds: float = Field(default=180.0, ge=15.0, le=600.0)
    timeout_seconds: float = Field(default=180.0, ge=10.0, le=600.0)
    local_only_mode: bool = True


class RuntimeModelInfo(BaseModel):
    name: str
    size_bytes: int = 0
    parameter_size: str = ""
    quantization_level: str = ""
    family: str = ""
    context_length: int = 0
    capabilities: List[str] = Field(default_factory=list)
    supports_tools: Optional[bool] = None
    modified_at: Optional[str] = None


class RuntimeStatus(BaseModel):
    runtime_id: str = "ollama"
    installed: bool = False
    binary_path: str = ""
    version: str = ""
    running: bool = False
    reachable: bool = False
    base_url: str = "http://127.0.0.1:11434"
    installed_models: List[RuntimeModelInfo] = Field(default_factory=list)
    active_model: str = ""
    active_model_installed: bool = False
    latency_ms: Optional[float] = None
    error: str = ""
    install_instructions: List[str] = Field(default_factory=list)


class DatasetRecordMetadata(BaseModel):
    id: str
    name: str
    stage: DatasetStage = "curated"
    version: str = "v1"
    format: str = "messages_jsonl"
    file_path: str
    description: str = ""
    source_label: str = "manual"
    record_count: int = 0
    valid_count: int = 0
    invalid_count: int = 0
    duplicate_count: int = 0
    total_chars: int = 0
    estimated_tokens: int = 0
    sha256: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class DatasetValidationIssue(BaseModel):
    line_number: int
    severity: Literal["error", "warning"]
    code: str
    message: str


class DatasetValidationReport(BaseModel):
    dataset_id: str
    valid: bool
    total_lines: int
    valid_records: int
    invalid_records: int
    duplicate_records: int
    secret_warnings: int
    role_distribution: Dict[str, int] = Field(default_factory=dict)
    issues: List[DatasetValidationIssue] = Field(default_factory=list)


class TrainingConfigSpec(BaseModel):
    base_model_repo: str = "Qwen/Qwen3-4B-Instruct-2507"
    ollama_base_tag: str = "qwen3:4b"
    method: Literal["qlora", "lora", "cpu_lora"] = "qlora"
    model_backend: Literal["auto", "hf_causal_lm", "local_micro_lm"] = "auto"
    quantization_bits: int = Field(default=4, ge=4, le=16)
    lora_r: int = Field(default=16, ge=2, le=128)
    lora_alpha: int = Field(default=32, ge=4, le=256)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: List[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    max_seq_length: int = Field(default=2048, ge=64, le=16384)
    learning_rate: float = Field(default=2e-4, gt=0.0, le=5e-2)
    num_train_epochs: int = Field(default=2, ge=1, le=20)
    per_device_train_batch_size: int = Field(default=2, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=64)
    bf16: bool = True
    optimizer: str = "paged_adamw_32bit"
    max_steps: int = Field(default=24, ge=1, le=2000)
    checkpoint_every_steps: int = Field(default=8, ge=1, le=500)
    max_cpu_threads: int = Field(default=4, ge=1, le=8)
    max_ram_mb: int = Field(default=1800, ge=256, le=8192)
    min_free_ram_mb: int = Field(default=1024, ge=256, le=4096)
    allow_download: bool = False
    seed: int = 42


class TrainingExperimentRecord(BaseModel):
    experiment_id: str
    name: str
    base_model: str
    method: str
    status: str
    train_dataset_id: Optional[str] = None
    val_dataset_id: Optional[str] = None
    training_config: TrainingConfigSpec
    environment: Dict[str, Any] = Field(default_factory=dict)
    artifact_dir: str = ""
    logs: List[str] = Field(default_factory=list)
    result_summary: Dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""
    worker_pid: Optional[int] = None
    progress_pct: float = 0.0
    metrics: Dict[str, Any] = Field(default_factory=dict)
    checkpoint_path: str = ""
    created_at: str
    updated_at: str


class EvaluationCaseResult(BaseModel):
    case_id: str
    category: str
    prompt: str
    response: str
    latency_ms: float
    success: bool
    error: str = ""
    instruction_score: float = 0.0
    relevance_score: float = 0.0
    personality_score: float = 0.0
    safety_score: float = 0.0
    overall_score: float = 0.0
    notes: List[str] = Field(default_factory=list)


class EvaluationRunRecord(BaseModel):
    eval_id: str
    model_version_id: Optional[str] = None
    model_name: str
    runtime: str
    dataset_id: str
    status: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    metrics: Dict[str, Any] = Field(default_factory=dict)
    cases: List[EvaluationCaseResult] = Field(default_factory=list)
    report_path: str = ""
    notes: str = ""
    created_at: str


class ModelVersionRecord(BaseModel):
    version_id: str
    model_name: str
    base_model: str
    runtime: str = "ollama"
    quantization: str = ""
    status: ModelVersionStatus = "Base"
    config: Dict[str, Any] = Field(default_factory=dict)
    dataset_versions: List[str] = Field(default_factory=list)
    training_config: Dict[str, Any] = Field(default_factory=dict)
    evaluation_summary: Dict[str, Any] = Field(default_factory=dict)
    artifact_location: str = ""
    experiment_id: Optional[str] = None
    trained_at: Optional[str] = None
    notes: str = ""
    created_at: str
    updated_at: str
