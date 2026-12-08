import type {
  AudioDevice,
  BrainDatasetMetadata,
  BrainDatasetValidationReport,
  BrainEvaluationRun,
  BrainExperimentRecord,
  BrainInferenceConfig,
  BrainModelVersion,
  BrainOverview,
  BrainRuntimeStatus,
  ChatMessage,
  ConversationSession,
  MemoryCategory,
  MemoryRecord,
  PermissionPolicy,
  PrivacySettings,
  ProactiveConfig,
  ProactiveEvent,
  ProviderHealthRecord,
  ProviderPublicStatus,
  SystemStatus,
  TaskRecord,
  ToolPublicInfo,
  VoiceSettings,
  VoiceStatusPayload,
} from "../types/staincy";

export class StaincyApiClient {
  public aiTimeoutMs = 195000;

  constructor(public baseUrl: string) {}

  setAiTimeoutSeconds(totalSeconds: number) {
    if (Number.isFinite(totalSeconds) && totalSeconds >= 15) {
      this.aiTimeoutMs = Math.round((totalSeconds + 15) * 1000);
    }
  }

  private async request<T>(path: string, init?: RequestInit & { timeoutMs?: number }): Promise<T> {
    const { timeoutMs = 45000, ...fetchInit } = init || {};
    const headers: Record<string, string> = {};
    if (fetchInit.body && !(fetchInit.body instanceof FormData)) {
      headers["Content-Type"] = "application/json";
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    if (fetchInit.signal) {
      fetchInit.signal.addEventListener("abort", () => controller.abort(), { once: true });
    }
    try {
      const res = await fetch(`${this.baseUrl}${path}`, {
        ...fetchInit,
        signal: controller.signal,
        headers: {
          ...headers,
          ...(fetchInit.headers || {}),
        },
      });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const data = (await res.json()) as { detail?: string; message?: string };
          detail = data.detail || data.message || detail;
        } catch {
          // Keep HTTP status
        }
        throw new Error(detail);
      }
      return (await res.json()) as T;
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        throw new Error(
          `Request timed out after ${Math.round(timeoutMs / 1000)}s waiting on ${path}.`
        );
      }
      if (err instanceof TypeError) {
        throw new Error(
          `Unable to connect to local STAINCY backend at ${this.baseUrl} (${path}).`
        );
      }
      throw err;
    } finally {
      window.clearTimeout(timer);
    }
  }

  getHealth() {
    return this.request<{ status: string; service: string; version: string }>("/api/health", {
      timeoutMs: 12000,
    });
  }

  getStatus() {
    return this.request<SystemStatus>("/api/status");
  }

  getSettings() {
    return this.request<{
      auto_memory_selection: boolean;
      permissions: PermissionPolicy;
      voice: VoiceSettings;
      ai: {
        active_provider_id: string;
        active_model: string;
        backup_provider_id?: string | null;
        backup_model?: string | null;
        provider_order?: string[];
        fallback_enabled: boolean;
      };
      privacy?: PrivacySettings;
      workspace_root: string;
    }>("/api/settings");
  }

  updateAppSettings(patch: { auto_memory_selection?: boolean }) {
    return this.request("/api/settings", { method: "PATCH", body: JSON.stringify(patch) });
  }

  updatePermissions(patch: Partial<PermissionPolicy>) {
    return this.request<{ permissions: PermissionPolicy }>("/api/settings/permissions", {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
  }

  updatePrivacySettings(patch: Partial<PrivacySettings>) {
    return this.request<{ privacy: PrivacySettings }>("/api/settings/privacy", {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
  }

  getIdentity() {
    return this.request<{ identity: Record<string, unknown>; source_path: string }>("/api/identity");
  }

  updateIdentity(identity: Record<string, unknown>) {
    return this.request<{ identity: Record<string, unknown>; source_path: string }>("/api/identity", {
      method: "PUT",
      body: JSON.stringify(identity),
    });
  }

  reloadIdentity() {
    return this.request<{ identity: Record<string, unknown>; source_path: string }>("/api/identity/reload", {
      method: "POST",
    });
  }

  listProviders() {
    return this.request<{
      active_provider_id: string;
      active_model: string;
      backup_provider_id: string | null;
      backup_model: string | null;
      fallback_enabled: boolean;
      provider_order: string[];
      providers: ProviderPublicStatus[];
    }>("/api/providers");
  }

  getProviderHealth() {
    return this.request<{
      active_provider_id: string;
      active_model: string;
      provider_order: string[];
      health: Record<string, ProviderHealthRecord>;
    }>("/api/providers/health");
  }

  setProviderOrder(order: string[]) {
    return this.request<{
      provider_order: string[];
      providers: ProviderPublicStatus[];
    }>("/api/providers/order", {
      method: "PUT",
      body: JSON.stringify({ order }),
    });
  }

  resetProviderHealth(provider_id: string) {
    return this.request<{
      health: ProviderHealthRecord;
      provider: ProviderPublicStatus;
    }>(`/api/providers/${encodeURIComponent(provider_id)}/reset-health`, {
      method: "POST",
    });
  }

  selectProvider(provider_id: string, model?: string) {
    return this.request("/api/providers/select", {
      method: "POST",
      body: JSON.stringify({ provider_id, model }),
    });
  }

  updateProvider(provider_id: string, patch: Record<string, unknown>) {
    return this.request(`/api/providers/${encodeURIComponent(provider_id)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
  }

  setProviderKey(provider_id: string, api_key: string) {
    return this.request(`/api/providers/${encodeURIComponent(provider_id)}/key`, {
      method: "POST",
      body: JSON.stringify({ api_key }),
    });
  }

  deleteProviderKey(provider_id: string) {
    return this.request(`/api/providers/${encodeURIComponent(provider_id)}/key`, {
      method: "DELETE",
    });
  }

  testProvider(provider_id: string) {
    return this.request<{
      result: { success: boolean; status: string; message: string; latency_ms?: number };
      provider: ProviderPublicStatus;
    }>(`/api/providers/${encodeURIComponent(provider_id)}/test`, {
      method: "POST",
    });
  }

  setFallbackEnabled(enabled: boolean) {
    return this.setFallbackConfig({ enabled });
  }

  setFallbackConfig(patch: {
    enabled?: boolean;
    backup_provider_id?: string;
    backup_model?: string;
  }) {
    return this.request<{
      fallback_enabled: boolean;
      backup_provider_id: string | null;
      backup_model: string | null;
      provider_order?: string[];
      providers: ProviderPublicStatus[];
    }>("/api/providers/fallback", {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
  }

  listConversations() {
    return this.request<{ conversations: ConversationSession[] }>("/api/conversations");
  }

  createConversation(title = "New Conversation") {
    return this.request<{ conversation: ConversationSession }>("/api/conversations", {
      method: "POST",
      body: JSON.stringify({ title }),
    });
  }

  getConversation(conversation_id: string) {
    return this.request<{ conversation: ConversationSession; messages: ChatMessage[] }>(
      `/api/conversations/${encodeURIComponent(conversation_id)}`
    );
  }

  summarizeConversation(conversation_id: string) {
    return this.request<{ conversation: ConversationSession }>(
      `/api/conversations/${encodeURIComponent(conversation_id)}/summarize`,
      { method: "POST" }
    );
  }

  listTasks(conversation_id?: string) {
    const qs = conversation_id ? `?conversation_id=${encodeURIComponent(conversation_id)}` : "";
    return this.request<{ tasks: TaskRecord[] }>(`/api/tasks${qs}`);
  }

  approveTask(task_id: string, approval_id: string, approved: boolean) {
    return this.request<{ task: TaskRecord }>(`/api/tasks/${encodeURIComponent(task_id)}/approve`, {
      method: "POST",
      body: JSON.stringify({ approval_id, approved }),
    });
  }

  cancelTask(task_id: string) {
    return this.request<{ task: TaskRecord }>(`/api/tasks/${encodeURIComponent(task_id)}/cancel`, {
      method: "POST",
    });
  }

  resumeTask(task_id: string, background = false) {
    return this.request<{ task: TaskRecord; dispatched?: boolean }>(
      `/api/tasks/${encodeURIComponent(task_id)}/resume${background ? "?background=true" : ""}`,
      {
        method: "POST",
        timeoutMs: background ? 30000 : 195000,
      }
    );
  }

  sendChat(payload: {
    conversation_id?: string | null;
    message: string;
    provider_id?: string;
    model?: string;
    source?: string;
  }) {
    return this.request<{
      request_id?: string;
      task: TaskRecord;
      conversation_id: string;
      messages: ChatMessage[];
    }>("/api/chat", {
      method: "POST",
      body: JSON.stringify(payload),
      timeoutMs: 195000,
    });
  }

  stopChat(conversation_id?: string | null) {
    const qs = conversation_id ? `?conversation_id=${encodeURIComponent(conversation_id)}` : "";
    return this.request<{ stopped_task_ids: string[] }>(`/api/chat/stop${qs}`, {
      method: "POST",
    });
  }

  listMemories(category?: MemoryCategory) {
    const qs = category ? `?category=${encodeURIComponent(category)}` : "";
    return this.request<{ memories: MemoryRecord[] }>(`/api/memory${qs}`);
  }

  searchMemories(q: string, category?: MemoryCategory) {
    const params = new URLSearchParams({ q });
    if (category) params.set("category", category);
    return this.request<{ results: Array<{ memory: MemoryRecord; score: number }> }>(
      `/api/memory/search?${params.toString()}`
    );
  }

  deleteMemory(memory_id: string) {
    return this.request<{ deleted: boolean }>(`/api/memory/${encodeURIComponent(memory_id)}`, {
      method: "DELETE",
    });
  }

  listTools() {
    return this.request<{ tools: ToolPublicInfo[] }>("/api/tools");
  }

  listLogs(limit = 40) {
    return this.request<{ logs: Array<Record<string, unknown>> }>(`/api/logs?limit=${limit}`);
  }

  getVoiceStatus() {
    return this.request<VoiceStatusPayload>("/api/voice/status");
  }

  listAudioDevices() {
    return this.request<{ devices: AudioDevice[] }>("/api/voice/devices");
  }

  listVoiceProviders() {
    return this.request<{
      stt: Array<{ id: string; available: boolean; detail: string }>;
      tts: Array<{ id: string; available: boolean; detail: string; voices: Array<{ id: string; name: string }> }>;
    }>("/api/voice/providers");
  }

  updateVoiceSettings(patch: Partial<VoiceSettings>) {
    return this.request<{ settings: VoiceSettings; status: VoiceStatusPayload }>("/api/voice/settings", {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
  }

  startBackendListen(conversation_id?: string) {
    return this.request<VoiceStatusPayload>("/api/voice/listen/start", {
      method: "POST",
      body: JSON.stringify({ conversation_id }),
    });
  }

  stopBackendListen(conversation_id?: string) {
    const params = new URLSearchParams({ send_to_chat: "true" });
    if (conversation_id) params.set("conversation_id", conversation_id);
    return this.request<{ transcript: { text: string }; status: VoiceStatusPayload }>(
      `/api/voice/listen/stop?${params.toString()}`,
      { method: "POST", timeoutMs: 120000 }
    );
  }

  transcribeAudioBlob(blob: Blob, filename: string, conversation_id?: string, sendToChat = true) {
    const form = new FormData();
    form.append("file", blob, filename);
    form.append("send_to_chat", String(sendToChat));
    if (conversation_id) form.append("conversation_id", conversation_id);
    return this.request<{
      transcript: { text: string; duration_seconds: number };
      dispatched_to_chat: boolean;
      status: VoiceStatusPayload;
    }>("/api/voice/transcribe", {
      method: "POST",
      body: form,
      timeoutMs: 120000,
    });
  }

  speakText(text: string, returnAudioBase64 = true) {
    return this.request<{
      provider_id: string;
      mode: string;
      audio_base64?: string | null;
      mime_type?: string;
    }>("/api/voice/speak", {
      method: "POST",
      body: JSON.stringify({ text, return_audio_base64: returnAudioBase64 }),
    });
  }

  interruptVoice() {
    return this.request<VoiceStatusPayload>("/api/voice/interrupt", { method: "POST" });
  }

  getBrainOverview(includeRuntime = true) {
    return this.request<BrainOverview>(
      `/api/brain/status?include_runtime=${includeRuntime ? "true" : "false"}`,
      { timeoutMs: 60000 }
    );
  }

  getBrainRuntime() {
    return this.request<{ runtime: BrainRuntimeStatus }>("/api/brain/runtime", {
      timeoutMs: 30000,
    });
  }

  getBrainConfig() {
    return this.request<{
      config: BrainInferenceConfig;
      local_only_effective: boolean;
      external_ai_allowed: boolean;
    }>("/api/brain/config");
  }

  warmupBrainModel(model?: string) {
    return this.request<{ model: string; warmed: boolean; latency_ms: number }>(
      "/api/brain/runtime/warmup",
      {
        method: "POST",
        timeoutMs: 95000,
        body: JSON.stringify({ model }),
      }
    );
  }

  updateBrainConfig(patch: Partial<BrainInferenceConfig> & { activate?: boolean }) {
    return this.request<{
      config: BrainInferenceConfig;
      local_only_effective: boolean;
      external_ai_allowed: boolean;
      active_provider?: string;
      active_provider_model?: string;
      active_provider_is_brain?: boolean;
    }>("/api/brain/config", {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
  }

  activateBrain(model?: string) {
    return this.request<{ active_provider: string; active_model: string; config: BrainInferenceConfig }>(
      "/api/brain/activate",
      {
        method: "POST",
        body: JSON.stringify({ model }),
      }
    );
  }

  pullBrainRuntimeModel(model_name: string, confirm: boolean) {
    return this.request<{ pull: Record<string, unknown> }>("/api/brain/runtime/pull", {
      method: "POST",
      timeoutMs: 600000,
      body: JSON.stringify({ model_name, confirm }),
    });
  }

  importBrainDataset(payload: {
    name: string;
    content: string;
    stage: string;
    input_format?: string;
    description?: string;
    source_label?: string;
    version?: string;
  }) {
    return this.request<{ dataset: BrainDatasetMetadata; validation: BrainDatasetValidationReport }>(
      "/api/brain/datasets/import",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    );
  }

  previewBrainDataset(datasetId: string, limit = 10) {
    return this.request<{
      dataset_id: string;
      total: number;
      records: Array<{ index: number; record: Record<string, unknown> }>;
    }>(`/api/brain/datasets/${encodeURIComponent(datasetId)}/preview?limit=${limit}`);
  }

  validateBrainDataset(datasetId: string) {
    return this.request<{ validation: BrainDatasetValidationReport }>(
      `/api/brain/datasets/${encodeURIComponent(datasetId)}/validate`,
      { method: "POST" }
    );
  }

  splitBrainDataset(datasetId: string) {
    return this.request<{ splits: Record<string, BrainDatasetMetadata> }>(
      `/api/brain/datasets/${encodeURIComponent(datasetId)}/split`,
      { method: "POST", body: JSON.stringify({ train_ratio: 0.7, val_ratio: 0.15, eval_ratio: 0.15, seed: 42 }) }
    );
  }

  bumpBrainDatasetVersion(datasetId: string) {
    return this.request<{ dataset: BrainDatasetMetadata }>(
      `/api/brain/datasets/${encodeURIComponent(datasetId)}/version`,
      { method: "POST", body: JSON.stringify({}) }
    );
  }

  createBrainExperiment(payload: {
    name: string;
    train_dataset_id?: string | null;
    val_dataset_id?: string | null;
    training_config?: Record<string, unknown>;
  }) {
    return this.request<{ experiment: BrainExperimentRecord }>("/api/brain/training/experiments", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  startBrainTrainingGuard(experimentId: string) {
    return this.request<{ experiment: BrainExperimentRecord }>(
      `/api/brain/training/experiments/${encodeURIComponent(experimentId)}/start`,
      { method: "POST" }
    );
  }

  getBrainTrainingExperiment(experimentId: string) {
    return this.request<{ experiment: BrainExperimentRecord }>(
      `/api/brain/training/experiments/${encodeURIComponent(experimentId)}`
    );
  }

  cancelBrainTraining(experimentId: string) {
    return this.request<{ experiment: BrainExperimentRecord }>(
      `/api/brain/training/experiments/${encodeURIComponent(experimentId)}/cancel`,
      { method: "POST" }
    );
  }

  getBrainTrainingLogs(experimentId: string) {
    return this.request<{
      experiment: BrainExperimentRecord;
      progress: Array<Record<string, unknown>>;
      stderr_tail: string;
    }>(`/api/brain/training/experiments/${encodeURIComponent(experimentId)}/logs`);
  }

  correctMemory(memoryId: string, corrected_content: string, title?: string) {
    return this.request<{ memory: MemoryRecord }>(`/api/memory/${encodeURIComponent(memoryId)}/correct`, {
      method: "POST",
      body: JSON.stringify({ corrected_content, title }),
    });
  }

  purgeExpiredMemories() {
    return this.request<{ purged_count: number; stats: Record<string, unknown> }>("/api/memory/purge-expired", {
      method: "POST",
    });
  }

  listLegacyCloudSecrets() {
    return this.request<{ count: number; items: Array<Record<string, unknown>> }>("/api/system/legacy-cloud-secrets");
  }

  purgeLegacyCloudSecrets() {
    return this.request<{ purged: number }>("/api/system/legacy-cloud-secrets", { method: "DELETE" });
  }

  getProactiveConfig() {
    return this.request<{ config: ProactiveConfig }>("/api/agent/proactive/config");
  }

  updateProactiveConfig(patch: Partial<ProactiveConfig>) {
    return this.request<{ config: ProactiveConfig }>("/api/agent/proactive/config", {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
  }

  listProactiveEvents(status?: string) {
    const q = status ? `?status=${encodeURIComponent(status)}` : "";
    return this.request<{ events: ProactiveEvent[] }>(`/api/agent/proactive/events${q}`);
  }

  runProactiveCheck(force = true) {
    return this.request<{ created: ProactiveEvent[]; pending_events: ProactiveEvent[] }>(
      `/api/agent/proactive/check?force=${force ? "true" : "false"}`,
      { method: "POST" }
    );
  }

  acknowledgeProactiveEvent(eventId: string) {
    return this.request<{ event: ProactiveEvent }>(
      `/api/agent/proactive/events/${encodeURIComponent(eventId)}/acknowledge`,
      { method: "POST" }
    );
  }

  dismissProactiveEvent(eventId: string) {
    return this.request<{ event: ProactiveEvent }>(
      `/api/agent/proactive/events/${encodeURIComponent(eventId)}/dismiss`,
      { method: "POST" }
    );
  }

  runBrainEvaluation(payload: {
    dataset_id: string;
    model_name?: string;
    model_version_id?: string;
    max_cases?: number;
  }) {
    return this.request<{ evaluation: BrainEvaluationRun }>("/api/brain/evaluations/run", {
      method: "POST",
      timeoutMs: Math.max(this.aiTimeoutMs, 240000),
      body: JSON.stringify(payload),
    });
  }

  compareBrainEvaluations(evalA: string, evalB: string) {
    return this.request<{
      deltas: Record<string, number>;
      per_case: Array<Record<string, unknown>>;
    }>(
      `/api/brain/evaluations/compare?eval_a=${encodeURIComponent(evalA)}&eval_b=${encodeURIComponent(evalB)}`
    );
  }

  createBrainModelVersion(payload: {
    model_name: string;
    base_model: string;
    status: string;
    notes?: string;
  }) {
    return this.request<{ version: BrainModelVersion }>("/api/brain/versions", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  transitionBrainModelVersionStatus(versionId: string, status: string) {
    return this.request<{ version: BrainModelVersion }>(
      `/api/brain/versions/${encodeURIComponent(versionId)}/status`,
      {
        method: "PATCH",
        body: JSON.stringify({ status }),
      }
    );
  }
}
