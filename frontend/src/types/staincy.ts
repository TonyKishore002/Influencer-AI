export type ResponseLifecyclePhase =
  | "idle"
  | "submitted"
  | "connecting"
  | "generating"
  | "streaming"
  | "completed"
  | "failed"
  | "cancelled";

export type TaskStatus =
  | "RECEIVED"
  | "ANALYZING"
  | "PLANNING"
  | "EXECUTING"
  | "RESPONDING"
  | "WAITING"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED";

export type VoiceState =
  | "IDLE"
  | "LISTENING"
  | "TRANSCRIBING"
  | "THINKING"
  | "RESPONDING"
  | "SPEAKING"
  | "INTERRUPTED"
  | "ERROR";

export type MemoryCategory =
  | "episodic"
  | "semantic"
  | "user_context"
  | "project"
  | "task"
  | "identity";

export interface PlanStep {
  step_index: number;
  title: string;
  status: string;
  tool_name?: string | null;
  notes?: string;
}

export interface PendingApproval {
  approval_id: string;
  tool_name: string;
  permission_level: string;
  arguments: Record<string, unknown>;
  reason: string;
  requested_at: string;
}

export interface TaskRecord {
  id: string;
  conversation_id?: string | null;
  title: string;
  user_request: string;
  task_type: string;
  status: TaskStatus;
  plan: PlanStep[];
  current_step: number;
  pending_approval?: PendingApproval | null;
  result_text?: string | null;
  error_message?: string | null;
  recoverable: boolean;
  created_at: string;
  updated_at: string;
  completed_at?: string | null;
}

export interface ToolActivityItem {
  tool_name: string;
  status: "running" | "completed" | "error";
  arguments?: Record<string, unknown>;
  result?: {
    success: boolean;
    output?: unknown;
    error?: string | null;
    duration_ms?: number;
  };
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "tool" | "system";
  content: string;
  tool_calls?: Array<Record<string, unknown>>;
  tool_results?: Array<Record<string, unknown>>;
  task_id?: string | null;
  provider_id?: string | null;
  model?: string | null;
  token_usage?: Record<string, number>;
  created_at: string;
}

export interface ConversationSession {
  id: string;
  title: string;
  summary: string;
  project_id?: string | null;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ModelSpec {
  id: string;
  display_name: string;
  context_window: number;
  supports_streaming: boolean;
  supports_tools: boolean;
  notes?: string;
}

export interface ProviderCapabilities {
  supports_text: boolean;
  supports_streaming: boolean;
  supports_tools: boolean;
  supports_conversation_context: boolean;
  supports_system_prompt: boolean;
  supports_usage_tracking: boolean;
}

export interface ProviderHealthRecord {
  provider_id: string;
  status:
    | "healthy"
    | "degraded"
    | "rate_limited"
    | "cooldown"
    | "circuit_open"
    | "unconfigured"
    | "auth_error"
    | "unreachable";
  last_success_at?: string | null;
  last_failure_at?: string | null;
  failure_reason?: string;
  error_category?: string | null;
  http_status?: number | null;
  latency_ms?: number | null;
  consecutive_failures?: number;
  total_requests?: number;
  total_successes?: number;
  total_failures?: number;
  rate_limit_events?: number;
  cooldown_until?: string | null;
  circuit_open?: boolean;
  quota_status?: string;
  quota_reset_at?: string | null;
  rate_limit_details?: Record<string, unknown>;
}

export interface PrivacySettings {
  external_ai_allowed: boolean;
  share_memories_with_external_ai: boolean;
  share_project_context_with_external_ai: boolean;
  redact_secrets_before_send: boolean;
}

export interface ProviderPublicStatus {
  id: string;
  display_name: string;
  provider_type: string;
  base_url: string;
  default_model: string;
  available_models: ModelSpec[];
  enabled: boolean;
  is_local: boolean;
  requires_api_key: boolean;
  has_api_key: boolean;
  api_key_source: string;
  masked_api_key: string;
  is_configured: boolean;
  is_active: boolean;
  is_backup?: boolean;
  timeout_seconds?: number;
  max_retries?: number;
  pricing_summary?: string;
  privacy_policy?: string;
  docs_url?: string;
  account_id?: string;
  capabilities?: ProviderCapabilities;
  health?: ProviderHealthRecord;
  last_error?: string;
  last_error_at?: string | null;
  last_test_status: string;
  last_test_message: string;
  last_tested_at?: string | null;
}

export interface AudioDevice {
  index: number;
  name: string;
  max_input_channels: number;
  max_output_channels: number;
  default_samplerate: number;
  is_default_input: boolean;
  is_default_output: boolean;
}

export interface VoiceSettings {
  stt_provider: string;
  whisper_model: string;
  stt_language: string;
  tts_provider: string;
  tts_voice: string;
  tts_speed: number;
  tts_pitch: number;
  auto_speak_responses: boolean;
  push_to_talk: boolean;
  vad_enabled: boolean;
  vad_silence_ms: number;
  input_device_index: number | null;
  output_device_index: number | null;
  piper_model_path: string;
  wake_word_enabled: boolean;
}

export interface VoiceStatusPayload {
  state: VoiceState;
  audio_level: number;
  last_error?: string | null;
  last_transcript: string;
  stt_available: boolean;
  stt_detail: string;
  tts_available: boolean;
  tts_detail: string;
  settings: VoiceSettings;
}

export interface MemoryRecord {
  id: string;
  category: MemoryCategory;
  title: string;
  content: string;
  summary: string;
  importance: number;
  project_id?: string | null;
  tags: string[];
  subtype?: string;
  approved?: boolean;
  expires_at?: string | null;
  metadata?: Record<string, unknown>;
  access_count: number;
  created_at: string;
  updated_at: string;
}

export interface PermissionPolicy {
  microphone_enabled: boolean;
  camera_enabled: boolean;
  screen_access_enabled: boolean;
  require_approval_for_writes: boolean;
  require_approval_for_external: boolean;
  allow_shell_execution: boolean;
}

export interface ToolPublicInfo {
  name: string;
  description: string;
  permission_level: string;
  requires_approval: boolean;
  enabled: boolean;
}

export function formatProviderDisplayName(providerId?: string | null): string {
  if (!providerId) return "";
  if (providerId === "staincy_brain") return "LOCAL BRAIN";
  return providerId;
}

export interface SystemStatus {
  backend_ready: boolean;
  app_name: string;
  version: string;
  ai: {
    active_provider_id: string;
    active_model: string;
    is_local?: boolean;
    local_only_mode?: boolean;
    configured: boolean;
    provider_display_name: string;
    fallback_enabled: boolean;
    backup_provider_id?: string | null;
    backup_model?: string | null;
    provider_order?: string[];
    health?: ProviderHealthRecord;
    last_error?: string;
    usage_totals: {
      input_tokens?: number;
      output_tokens?: number;
      total_tokens?: number;
      requests?: number;
      successes?: number;
      failures?: number;
      estimated_cost_usd?: number | null;
      by_provider?: Record<
        string,
        {
          input_tokens?: number;
          output_tokens?: number;
          total_tokens?: number;
          requests?: number;
          successes?: number;
          failures?: number;
          estimated_cost_usd?: number | null;
        }
      >;
    };
  };
  voice: {
    state: VoiceState;
    stt_provider: string;
    stt_available: boolean;
    tts_provider: string;
    tts_available: boolean;
  };
  tasks: {
    active_count: number;
    recovered_on_startup: string[];
  };
  memory: {
    total: number;
    by_category: Record<string, number>;
    by_subtype?: Record<string, number>;
    expired_count?: number;
    unapproved_count?: number;
    embedding_model: string;
  };
  tools_count: number;
  permissions: PermissionPolicy;
  websocket_clients: number;
  legacy_cloud_secrets_count?: number;
}

export interface BrainHardwareProfile {
  cpu_model: string;
  physical_cores: number;
  logical_processors: number;
  ram_gb: number;
  ram_type: string;
  gpu_summary: string;
  supports_cuda: boolean;
  cpu_inference_sweet_spot: string;
  training_hardware_note: string;
}

export interface BrainFoundationModelSpec {
  model_id: string;
  ollama_tag: string;
  huggingface_repo: string;
  display_name: string;
  family: string;
  parameter_count: string;
  license: string;
  recommended_quantization: string;
  approx_weights_ram_gb: number;
  approx_total_ram_gb_4k_ctx: number;
  native_context_window: number;
  recommended_num_ctx: number;
  supports_tools: boolean;
  supports_streaming: boolean;
  expected_cpu_tok_per_sec: string;
  fine_tune_support: string;
  recommendation_tier: string;
  suitability_summary: string;
}

export interface BrainRuntimeModelInfo {
  name: string;
  size_bytes: number;
  parameter_size: string;
  quantization_level: string;
  family: string;
  context_length: number;
  capabilities: string[];
  supports_tools?: boolean | null;
  modified_at?: string | null;
}

export interface BrainRuntimeStatus {
  runtime_id: string;
  installed: boolean;
  binary_path: string;
  version: string;
  running: boolean;
  reachable: boolean;
  base_url: string;
  installed_models: BrainRuntimeModelInfo[];
  active_model: string;
  active_model_installed: boolean;
  latency_ms?: number | null;
  error: string;
  install_instructions: string[];
}

export interface BrainInferenceConfig {
  runtime: string;
  active_model: string;
  fallback_model: string;
  num_ctx: number;
  temperature: number;
  top_p: number;
  max_tokens: number;
  repeat_penalty: number;
  connect_timeout_seconds: number;
  first_token_timeout_seconds: number;
  stream_idle_timeout_seconds: number;
  total_timeout_seconds: number;
  timeout_seconds: number;
  local_only_mode: boolean;
}

export interface BrainDatasetMetadata {
  id: string;
  name: string;
  stage: "raw" | "curated" | "training" | "validation" | "evaluation";
  version: string;
  format: string;
  file_path: string;
  description: string;
  source_label: string;
  record_count: number;
  valid_count: number;
  invalid_count: number;
  duplicate_count: number;
  total_chars: number;
  estimated_tokens: number;
  sha256: string;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface BrainDatasetValidationReport {
  dataset_id: string;
  valid: boolean;
  total_lines: number;
  valid_records: number;
  invalid_records: number;
  duplicate_records: number;
  secret_warnings: number;
  role_distribution: Record<string, number>;
  issues: Array<{
    line_number: number;
    severity: "error" | "warning";
    code: string;
    message: string;
  }>;
}

export interface BrainExperimentRecord {
  experiment_id: string;
  name: string;
  base_model: string;
  method: string;
  status: string;
  train_dataset_id?: string | null;
  val_dataset_id?: string | null;
  training_config: Record<string, unknown>;
  artifact_dir: string;
  logs: string[];
  error_message: string;
  worker_pid?: number | null;
  progress_pct?: number;
  metrics?: Record<string, unknown>;
  checkpoint_path?: string;
  created_at: string;
  updated_at: string;
}

export interface ProactiveConfig {
  enabled: boolean;
  paused: boolean;
  interval_seconds: number;
  check_unfinished_tasks: boolean;
  check_training_jobs: boolean;
  check_project_health: boolean;
  quiet_until?: string | null;
}

export interface ProactiveEvent {
  id: string;
  rule_key: string;
  severity: string;
  title: string;
  message: string;
  suggested_action: string;
  payload: Record<string, unknown>;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface BrainEvaluationRun {
  eval_id: string;
  model_version_id?: string | null;
  model_name: string;
  runtime: string;
  dataset_id: string;
  status: string;
  total_cases: number;
  passed_cases: number;
  failed_cases: number;
  metrics: Record<string, unknown>;
  report_path: string;
  notes: string;
  created_at: string;
}

export interface BrainModelVersion {
  version_id: string;
  model_name: string;
  base_model: string;
  runtime: string;
  quantization: string;
  status: "Base" | "Experimental" | "Training" | "Trained" | "Evaluated" | "Approved" | "Archived";
  config: Record<string, unknown>;
  dataset_versions: string[];
  evaluation_summary: Record<string, unknown>;
  artifact_location: string;
  experiment_id?: string | null;
  notes: string;
  created_at: string;
  updated_at: string;
}

export interface BrainOverview {
  version: string;
  workspace_root: string;
  hardware_profile: BrainHardwareProfile;
  config: BrainInferenceConfig;
  local_only_effective: boolean;
  external_ai_allowed: boolean;
  active_provider?: string | null;
  active_provider_model?: string | null;
  active_provider_is_brain: boolean;
  runtime: BrainRuntimeStatus;
  catalog: BrainFoundationModelSpec[];
  datasets: BrainDatasetMetadata[];
  versions: BrainModelVersion[];
  experiments: BrainExperimentRecord[];
  evaluations: BrainEvaluationRun[];
  training_environment: {
    ready_for_local_qlora: boolean;
    ready_for_cpu_lora?: boolean;
    pytorch_lora_builtin?: boolean;
    cpu_lora_candidate?: {
      repo: string;
      license: string;
      cached_locally: boolean;
      estimated_peak_ram_mb: number;
    };
    execution_policy: string;
    recommended_external_gpu: string;
    blocking_reasons: string[];
    host_metrics: Record<string, unknown>;
    packages: Record<string, { installed: boolean; version: string }>;
  };
  inference_stats: {
    total_calls: number;
    succeeded: number;
    total_input_tokens: number;
    total_output_tokens: number;
    avg_latency_ms: number;
  };
  recent_inference_logs: Array<Record<string, unknown>>;
}
