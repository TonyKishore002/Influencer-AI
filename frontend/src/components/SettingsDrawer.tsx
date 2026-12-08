import React, { useCallback, useEffect, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  Brain,
  CheckCircle2,
  Cpu,
  Database,
  KeyRound,
  Mic,
  RefreshCw,
  Shield,
  Trash2,
  X,
  XCircle,
} from "lucide-react";
import type { StaincyApiClient } from "../api/client";
import { BrainSettingsTab } from "./BrainSettingsTab";
import type {
  AudioDevice,
  MemoryCategory,
  MemoryRecord,
  PermissionPolicy,
  ProactiveConfig,
  ProactiveEvent,
  ProviderPublicStatus,
  SystemStatus,
  ToolPublicInfo,
  VoiceSettings,
} from "../types/staincy";

interface SettingsDrawerProps {
  open: boolean;
  initialTab?: "ai" | "brain" | "voice" | "memory" | "system";
  api: StaincyApiClient | null;
  backendConnected: boolean;
  systemStatus: SystemStatus | null;
  onClose: () => void;
  onRefreshSystem: () => Promise<void>;
  onRetryBackend: () => Promise<void>;
}

const MEMORY_CATEGORIES: Array<MemoryCategory | "all"> = [
  "all",
  "user_context",
  "project",
  "episodic",
  "semantic",
  "task",
  "identity",
];

export const SettingsDrawer: React.FC<SettingsDrawerProps> = ({
  open,
  initialTab = "ai",
  api,
  backendConnected,
  systemStatus,
  onClose,
  onRefreshSystem,
  onRetryBackend,
}) => {
  const [tab, setTab] = useState<"ai" | "brain" | "voice" | "memory" | "system">(initialTab);
  const [providers, setProviders] = useState<ProviderPublicStatus[]>([]);
  const [providerOrder, setProviderOrder] = useState<string[]>([]);
  const [activeProviderId, setActiveProviderId] = useState("staincy_brain");
  const [activeModel, setActiveModel] = useState("llama3.2:3b");
  const [backupProviderId, setBackupProviderId] = useState("");
  const [backupModel, setBackupModel] = useState("");
  const [customModel, setCustomModel] = useState("");
  const [fallbackEnabled, setFallbackEnabled] = useState(false);
  const [baseUrlInput, setBaseUrlInput] = useState("");
  const [timeoutInput, setTimeoutInput] = useState("180");
  const [maxRetriesInput, setMaxRetriesInput] = useState("2");
  const [aiFeedback, setAiFeedback] = useState<{ ok: boolean; text: string } | null>(null);
  const [testResult, setTestResult] = useState<{
    success: boolean;
    message: string;
    latency_ms?: number;
  } | null>(null);
  const [busy, setBusy] = useState(false);

  const [voiceSettings, setVoiceSettings] = useState<VoiceSettings | null>(null);
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [voiceProviders, setVoiceProviders] = useState<{
    stt: Array<{ id: string; available: boolean; detail: string }>;
    tts: Array<{
      id: string;
      available: boolean;
      detail: string;
      voices: Array<{ id: string; name: string }>;
    }>;
  } | null>(null);

  const [memories, setMemories] = useState<MemoryRecord[]>([]);
  const [memCategory, setMemCategory] = useState<MemoryCategory | "all">("all");
  const [memQuery, setMemQuery] = useState("");
  const [autoMemory, setAutoMemory] = useState(true);

  const [permissions, setPermissions] = useState<PermissionPolicy | null>(null);
  const [proactiveCfg, setProactiveCfg] = useState<ProactiveConfig | null>(null);
  const [proactiveEvents, setProactiveEvents] = useState<ProactiveEvent[]>([]);
  const [tools, setTools] = useState<ToolPublicInfo[]>([]);
  const [logs, setLogs] = useState<Array<Record<string, unknown>>>([]);
  const [identityTone, setIdentityTone] = useState("");
  const [identityData, setIdentityData] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab, open]);

  const loadAiTab = useCallback(async () => {
    if (!api) return;
    const data = await api.listProviders();
    setProviders(data.providers);
    setProviderOrder(data.provider_order || data.providers.map((p) => p.id));
    setActiveProviderId(data.active_provider_id);
    setActiveModel(data.active_model);
    setBackupProviderId(data.backup_provider_id || "");
    setBackupModel(data.backup_model || "");
    setFallbackEnabled(data.fallback_enabled);
    const sel = data.providers.find((p) => p.id === data.active_provider_id);
    setBaseUrlInput(sel?.base_url || "");
    setTimeoutInput(String(sel?.timeout_seconds ?? 180));
    setMaxRetriesInput(String(sel?.max_retries ?? 2));
  }, [api]);

  const loadVoiceTab = useCallback(async () => {
    if (!api) return;
    const [vs, devs, vp] = await Promise.all([
      api.getVoiceStatus(),
      api.listAudioDevices(),
      api.listVoiceProviders(),
    ]);
    setVoiceSettings(vs.settings);
    setDevices(devs.devices);
    setVoiceProviders(vp);
  }, [api]);

  const loadMemoryTab = useCallback(async () => {
    if (!api) return;
    const [appCfg, memRes] = await Promise.all([
      api.getSettings(),
      memQuery.trim()
        ? api.searchMemories(memQuery.trim(), memCategory === "all" ? undefined : memCategory)
        : api.listMemories(memCategory === "all" ? undefined : memCategory),
    ]);
    setAutoMemory(appCfg.auto_memory_selection);
    if ("results" in memRes) {
      setMemories(memRes.results.map((r) => r.memory));
    } else {
      setMemories(memRes.memories);
    }
  }, [api, memCategory, memQuery]);

  const loadSystemTab = useCallback(async () => {
    if (!api) return;
    const [cfg, toolRes, logRes, identRes, proCfgRes, proEvtRes] = await Promise.all([
      api.getSettings(),
      api.listTools(),
      api.listLogs(25),
      api.getIdentity(),
      api.getProactiveConfig(),
      api.listProactiveEvents("pending"),
    ]);
    setPermissions(cfg.permissions);
    setProactiveCfg(proCfgRes.config);
    setProactiveEvents(proEvtRes.events);
    setTools(toolRes.tools);
    setLogs(logRes.logs);
    setIdentityData(identRes.identity);
    const comm = identRes.identity.communication_style as { tone?: string } | undefined;
    setIdentityTone(comm?.tone || "");
  }, [api]);

  useEffect(() => {
    if (!open || !api || !backendConnected) return;
    if (tab === "ai") void loadAiTab();
    if (tab === "voice") void loadVoiceTab();
    if (tab === "memory") void loadMemoryTab();
    if (tab === "system") void loadSystemTab();
  }, [open, tab, api, backendConnected, loadAiTab, loadVoiceTab, loadMemoryTab, loadSystemTab]);

  if (!open) return null;

  const selectedProvider = providers.find((p) => p.id === activeProviderId);
  const backupProviderObj = providers.find((p) => p.id === backupProviderId);

  const handleProviderSelect = async (providerId: string) => {
    if (!api) return;
    setBusy(true);
    setTestResult(null);
    setAiFeedback(null);
    try {
      const target = providers.find((p) => p.id === providerId);
      const nextModel = target?.default_model || "";
      await api.selectProvider(providerId, nextModel);
      setActiveProviderId(providerId);
      setActiveModel(nextModel);
      setBaseUrlInput(target?.base_url || "");
      setTimeoutInput(String(target?.timeout_seconds ?? 180));
      setMaxRetriesInput(String(target?.max_retries ?? 2));
      await loadAiTab();
      await onRefreshSystem();
    } catch (err) {
      setAiFeedback({ ok: false, text: err instanceof Error ? err.message : "Failed to switch provider." });
    } finally {
      setBusy(false);
    }
  };

  const handleModelChange = async (model: string) => {
    if (!api || !model.trim()) return;
    setBusy(true);
    setAiFeedback(null);
    try {
      await api.selectProvider(activeProviderId, model.trim());
      setActiveModel(model.trim());
      setCustomModel("");
      await loadAiTab();
      await onRefreshSystem();
      setAiFeedback({ ok: true, text: `Active model set to ${model.trim()}.` });
    } catch (err) {
      setAiFeedback({ ok: false, text: err instanceof Error ? err.message : "Failed to select model." });
    } finally {
      setBusy(false);
    }
  };

  const handleTestConnection = async () => {
    if (!api) return;
    setBusy(true);
    setTestResult(null);
    setAiFeedback(null);
    try {
      const res = await api.testProvider(activeProviderId);
      setTestResult(res.result);
      await loadAiTab();
      await onRefreshSystem();
    } catch (err) {
      setTestResult({
        success: false,
        message: err instanceof Error ? err.message : "Test failed",
      });
    } finally {
      setBusy(false);
    }
  };

  const handleSaveConfig = async (enabledVal: boolean) => {
    if (!api) return;
    setBusy(true);
    setAiFeedback(null);
    try {
      const parsedTimeout = Number(timeoutInput);
      const parsedRetries = Number(maxRetriesInput);
      const payload: Record<string, unknown> = {
        base_url: baseUrlInput.trim(),
        enabled: enabledVal,
        timeout_seconds: Number.isFinite(parsedTimeout) ? Math.min(600, Math.max(5, parsedTimeout)) : 180,
        max_retries: Number.isFinite(parsedRetries) ? Math.min(5, Math.max(0, Math.round(parsedRetries))) : 2,
      };
      await api.updateProvider(activeProviderId, payload);
      await loadAiTab();
      await onRefreshSystem();
      setAiFeedback({ ok: true, text: "Provider configuration saved." });
    } catch (err) {
      setAiFeedback({ ok: false, text: err instanceof Error ? err.message : "Failed to save configuration." });
    } finally {
      setBusy(false);
    }
  };

  const handleMoveProviderOrder = async (providerId: string, delta: -1 | 1) => {
    if (!api) return;
    const baseList = providerOrder.length > 0 ? [...providerOrder] : providers.map((p) => p.id);
    const idx = baseList.indexOf(providerId);
    const targetIdx = idx + delta;
    if (idx < 0 || targetIdx < 0 || targetIdx >= baseList.length) return;
    const nextOrder = [...baseList];
    const [item] = nextOrder.splice(idx, 1);
    nextOrder.splice(targetIdx, 0, item);
    setBusy(true);
    setAiFeedback(null);
    try {
      const res = await api.setProviderOrder(nextOrder);
      setProviderOrder(res.provider_order);
      setProviders(res.providers);
      await onRefreshSystem();
    } catch (err) {
      setAiFeedback({ ok: false, text: err instanceof Error ? err.message : "Failed to update provider order." });
    } finally {
      setBusy(false);
    }
  };

  const handleResetHealth = async (providerId: string) => {
    if (!api) return;
    setBusy(true);
    setAiFeedback(null);
    try {
      await api.resetProviderHealth(providerId);
      await loadAiTab();
      await onRefreshSystem();
      setAiFeedback({ ok: true, text: `Cleared health cooldown for ${providerId}.` });
    } catch (err) {
      setAiFeedback({ ok: false, text: err instanceof Error ? err.message : "Failed to reset health." });
    } finally {
      setBusy(false);
    }
  };

  const handleUpdateFallback = async (patch: {
    enabled?: boolean;
    backup_provider_id?: string;
    backup_model?: string;
  }) => {
    if (!api) return;
    setBusy(true);
    setAiFeedback(null);
    try {
      const res = await api.setFallbackConfig(patch);
      setFallbackEnabled(res.fallback_enabled);
      setBackupProviderId(res.backup_provider_id || "");
      setBackupModel(res.backup_model || "");
      setProviders(res.providers);
      await onRefreshSystem();
    } catch (err) {
      setAiFeedback({ ok: false, text: err instanceof Error ? err.message : "Failed to update fallback settings." });
    } finally {
      setBusy(false);
    }
  };

  const updateVoicePatch = async (patch: Partial<VoiceSettings>) => {
    if (!api) return;
    const res = await api.updateVoiceSettings(patch);
    setVoiceSettings(res.settings);
    await onRefreshSystem();
  };

  const updatePermPatch = async (patch: Partial<PermissionPolicy>) => {
    if (!api) return;
    const res = await api.updatePermissions(patch);
    setPermissions(res.permissions);
    await onRefreshSystem();
  };

  const activeTtsMeta = voiceProviders?.tts.find((t) => t.id === voiceSettings?.tts_provider);

  return (
    <div className="absolute inset-0 z-30 flex flex-col bg-[#0c111b]/98 backdrop-blur-md">
      <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2">
        <span className="text-[12px] font-semibold tracking-wide text-slate-100">
          STAINCY Settings
        </span>
        <button
          type="button"
          onClick={onClose}
          className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          aria-label="Close settings"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="grid grid-cols-5 border-b border-slate-800 bg-slate-900/60 text-[10.5px]">
        {[
          { id: "ai", label: "AI", icon: KeyRound },
          { id: "brain", label: "Brain", icon: Brain },
          { id: "voice", label: "Voice", icon: Mic },
          { id: "memory", label: "Memory", icon: Database },
          { id: "system", label: "System", icon: Shield },
        ].map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            onClick={() => setTab(id as typeof tab)}
            className={`flex items-center justify-center gap-1 py-2 border-b-2 transition ${
              tab === id
                ? "border-cyan-400 text-cyan-300 bg-slate-800/60 font-medium"
                : "border-transparent text-slate-400 hover:text-slate-200"
            }`}
          >
            <Icon className="h-3.5 w-3.5" />
            {label}
          </button>
        ))}
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3 text-[12px]">
        {!backendConnected && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-950/35 p-2.5 text-[11.5px] text-rose-200 flex items-center justify-between gap-2">
            <span>Backend unreachable at {api?.baseUrl || "127.0.0.1:8765"}</span>
            <button
              type="button"
              onClick={() => void onRetryBackend()}
              className="rounded bg-rose-600/80 px-2 py-1 text-[11px] font-medium text-white hover:bg-rose-500"
            >
              Reconnect
            </button>
          </div>
        )}

        {tab === "brain" && (
          <BrainSettingsTab api={api} onRefreshSystem={onRefreshSystem} />
        )}

        {tab === "ai" && (
          <div className="space-y-2.5">
            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-[11px] text-slate-400">Primary Local Reasoning Runtime</label>
                {selectedProvider && (
                  <span
                    className={`text-[10px] font-medium ${
                      selectedProvider.is_configured
                        ? "text-emerald-400"
                        : "text-amber-300"
                    }`}
                  >
                    {selectedProvider.is_configured ? "Local Ready" : "Disabled"}
                  </span>
                )}
              </div>
              <div className="mb-1.5 rounded-lg border border-cyan-700/50 bg-cyan-950/40 px-2 py-1 text-[10px] text-cyan-200">
                Local-First Architecture (V0.2): STAINCY routes chat & agent tools through your on-device STAINCY Brain / Ollama runtime.
              </div>
              <select
                value={activeProviderId}
                onChange={(e) => void handleProviderSelect(e.target.value)}
                disabled={busy}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100 outline-none focus:border-cyan-500"
              >
                {providers.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.display_name} {p.is_configured ? "✓" : "(disabled)"}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Model</label>
              <select
                value={activeModel}
                onChange={(e) => void handleModelChange(e.target.value)}
                disabled={busy}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100 outline-none focus:border-cyan-500"
              >
                {(selectedProvider?.available_models || []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.display_name} ({m.id})
                  </option>
                ))}
              </select>
              <div className="mt-1.5 flex gap-1.5">
                <input
                  type="text"
                  value={customModel}
                  onChange={(e) => setCustomModel(e.target.value)}
                  placeholder="Or custom model id…"
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11.5px] text-slate-100 placeholder:text-slate-500 outline-none focus:border-cyan-500"
                />
                <button
                  type="button"
                  disabled={!customModel.trim() || busy}
                  onClick={() => void handleModelChange(customModel)}
                  className="rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 px-2.5 py-1 text-[11px] text-slate-200"
                >
                  Use
                </button>
              </div>
              {selectedProvider && (
                <div className="mt-1.5 rounded-lg border border-slate-800/80 bg-slate-950/60 px-2 py-1.5 text-[10px] text-slate-400 space-y-1">
                  <div>
                    Capabilities:{" "}
                    <span className="text-slate-300">
                      Text ✓ · Stream {selectedProvider.capabilities?.supports_streaming ? "✓" : "✕"} · Tools{" "}
                      {selectedProvider.capabilities?.supports_tools ? "✓" : "✕"}
                    </span>
                  </div>
                  {selectedProvider.pricing_summary && (
                    <div className="text-slate-400">{selectedProvider.pricing_summary}</div>
                  )}
                  {selectedProvider.privacy_policy && (
                    <div className="text-slate-500">{selectedProvider.privacy_policy}</div>
                  )}
                  {selectedProvider.health && (
                    <div className="flex flex-wrap items-center justify-between gap-1 pt-1 border-t border-slate-800/70">
                      <span>
                        Health:{" "}
                        <span
                          className={
                            selectedProvider.health.status === "healthy"
                              ? "text-emerald-400 font-medium"
                              : selectedProvider.health.status === "unconfigured"
                              ? "text-slate-400"
                              : "text-amber-300 font-medium"
                          }
                        >
                          {selectedProvider.health.status.replace("_", " ")}
                        </span>
                        {selectedProvider.health.latency_ms !== undefined &&
                        selectedProvider.health.latency_ms !== null
                          ? ` · ${Math.round(selectedProvider.health.latency_ms)} ms`
                          : ""}
                        {selectedProvider.health.quota_status
                          ? ` · ${selectedProvider.health.quota_status}`
                          : " · Quota information unavailable."}
                      </span>
                      {(selectedProvider.health.circuit_open ||
                        Boolean(selectedProvider.health.cooldown_until) ||
                        (selectedProvider.health.consecutive_failures ?? 0) > 0) && (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => void handleResetHealth(selectedProvider.id)}
                          className="rounded bg-slate-800 hover:bg-slate-700 px-1.5 py-0.5 text-[9.5px] text-cyan-300"
                        >
                          Reset Cooldown
                        </button>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-slate-300">Local Runtime Configuration</span>
                <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
                  <span>Enabled</span>
                  <input
                    type="checkbox"
                    checked={selectedProvider?.enabled ?? true}
                    onChange={(e) => void handleSaveConfig(e.target.checked)}
                    className="accent-cyan-500"
                  />
                </label>
              </div>
              <div>
                <label className="block text-[10.5px] text-slate-400 mb-0.5">Endpoint Base URL</label>
                <input
                  type="text"
                  value={baseUrlInput}
                  onChange={(e) => setBaseUrlInput(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 outline-none focus:border-cyan-500"
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10.5px] text-slate-400 mb-0.5">Timeout (s)</label>
                  <input
                    type="number"
                    min={5}
                    max={300}
                    value={timeoutInput}
                    onChange={(e) => setTimeoutInput(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 outline-none focus:border-cyan-500"
                  />
                </div>
                <div>
                  <label className="block text-[10.5px] text-slate-400 mb-0.5">Max Retries (0–5)</label>
                  <input
                    type="number"
                    min={0}
                    max={5}
                    value={maxRetriesInput}
                    onChange={(e) => setMaxRetriesInput(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200 outline-none focus:border-cyan-500"
                  />
                </div>
              </div>
              <div className="flex justify-end">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleSaveConfig(selectedProvider?.enabled ?? true)}
                  className="rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 px-2.5 py-1 text-[11px] text-slate-200"
                >
                  Save Config
                </button>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-2">
              <label className="flex items-center justify-between text-[11.5px] text-slate-200 font-medium">
                <span>Enable safe backup fallback</span>
                <input
                  type="checkbox"
                  checked={fallbackEnabled}
                  disabled={busy}
                  onChange={(e) => void handleUpdateFallback({ enabled: e.target.checked })}
                  className="accent-cyan-500"
                />
              </label>
              <div className="grid grid-cols-1 gap-1.5">
                <div>
                  <label className="block text-[10.5px] text-slate-400 mb-0.5">Backup Provider</label>
                  <select
                    value={backupProviderId}
                    disabled={busy}
                    onChange={(e) => {
                      const nextPid = e.target.value;
                      const nextTarget = providers.find((p) => p.id === nextPid);
                      void handleUpdateFallback({
                        backup_provider_id: nextPid,
                        backup_model: nextTarget?.default_model || "",
                      });
                    }}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-100 outline-none focus:border-cyan-500"
                  >
                    <option value="">Auto (local Brain / Ollama fallback)</option>
                    {providers
                      .filter((p) => p.id !== activeProviderId)
                      .map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.display_name} {p.is_configured ? "✓" : "(unavailable)"}
                        </option>
                      ))}
                  </select>
                </div>
                {backupProviderObj && (
                  <div>
                    <label className="block text-[10.5px] text-slate-400 mb-0.5">Backup Model</label>
                    <select
                      value={backupModel || backupProviderObj.default_model}
                      disabled={busy}
                      onChange={(e) =>
                        void handleUpdateFallback({
                          backup_provider_id: backupProviderId,
                          backup_model: e.target.value,
                        })
                      }
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-100 outline-none focus:border-cyan-500"
                    >
                      {backupProviderObj.available_models.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.display_name} ({m.id})
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>
              <div className="text-[10px] text-slate-400 leading-snug">
                Local-only runtime policy: traffic never leaves this computer for cloud LLMs.
              </div>
              {providers.length > 0 && (
                <div className="pt-1.5 border-t border-slate-800/70 space-y-1">
                  <div className="text-[10.5px] font-medium text-slate-300">
                    Local Runtime Order
                  </div>
                  <div className="space-y-1 max-h-36 overflow-y-auto pr-0.5">
                    {(providerOrder.length > 0 ? providerOrder : providers.map((p) => p.id)).map(
                      (pid, idx, arr) => {
                        const p = providers.find((item) => item.id === pid);
                        if (!p) return null;
                        const statusLabel = p.health?.status || (p.is_configured ? "healthy" : "unconfigured");
                        return (
                          <div
                            key={pid}
                            className="flex items-center justify-between gap-1.5 rounded-md border border-slate-800 bg-slate-950/70 px-2 py-1 text-[10.5px]"
                          >
                            <div className="flex items-center gap-1.5 min-w-0">
                              <span className="text-slate-500 font-mono w-4">{idx + 1}.</span>
                              <span className="truncate text-slate-200">{p.display_name}</span>
                              <span
                                className={`shrink-0 text-[9.5px] ${
                                  !p.is_configured
                                    ? "text-slate-500"
                                    : statusLabel === "healthy"
                                    ? "text-emerald-400"
                                    : "text-amber-300"
                                }`}
                              >
                                {p.is_configured ? statusLabel.replace("_", " ") : "unconfigured"}
                              </span>
                            </div>
                            <div className="flex items-center gap-0.5 shrink-0">
                              <button
                                type="button"
                                disabled={busy || idx === 0}
                                onClick={() => void handleMoveProviderOrder(pid, -1)}
                                className="rounded p-0.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 disabled:opacity-30"
                                title="Move up"
                              >
                                <ArrowUp className="h-3 w-3" />
                              </button>
                              <button
                                type="button"
                                disabled={busy || idx === arr.length - 1}
                                onClick={() => void handleMoveProviderOrder(pid, 1)}
                                className="rounded p-0.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100 disabled:opacity-30"
                                title="Move down"
                              >
                                <ArrowDown className="h-3 w-3" />
                              </button>
                            </div>
                          </div>
                        );
                      }
                    )}
                  </div>
                </div>
              )}
            </div>

            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleTestConnection()}
                className="flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-950/40 hover:bg-cyan-900/50 px-3 py-1.5 text-[11.5px] font-medium text-cyan-200"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
                Test Connection
              </button>
              {selectedProvider?.last_test_status && selectedProvider.last_test_status !== "untested" && (
                <span className="text-[10.5px] text-slate-400">
                  Last test: {selectedProvider.last_test_status}
                </span>
              )}
            </div>

            {selectedProvider?.last_error && !testResult && (
              <div className="rounded-lg border border-rose-500/35 bg-rose-950/25 px-2.5 py-1.5 text-[10.5px] text-rose-200">
                Recent error: {selectedProvider.last_error}
              </div>
            )}

            {aiFeedback && (
              <div
                className={`rounded-lg border px-2.5 py-1.5 text-[11px] ${
                  aiFeedback.ok
                    ? "border-emerald-500/35 bg-emerald-950/25 text-emerald-200"
                    : "border-rose-500/40 bg-rose-950/30 text-rose-200"
                }`}
              >
                {aiFeedback.text}
              </div>
            )}

            {testResult && (
              <div
                className={`rounded-lg border p-2 text-[11px] flex items-start gap-2 ${
                  testResult.success
                    ? "border-emerald-500/40 bg-emerald-950/30 text-emerald-200"
                    : "border-rose-500/40 bg-rose-950/30 text-rose-200"
                }`}
              >
                {testResult.success ? (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 mt-0.5 text-emerald-400" />
                ) : (
                  <XCircle className="h-3.5 w-3.5 shrink-0 mt-0.5 text-rose-400" />
                )}
                <div>
                  <div>{testResult.message}</div>
                  {testResult.latency_ms !== undefined && (
                    <div className="text-[10px] opacity-75">{testResult.latency_ms} ms</div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {tab === "voice" && voiceSettings && (
          <div className="space-y-3">
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Speech Recognition (STT)</label>
              <select
                value={voiceSettings.stt_provider}
                onChange={(e) => void updateVoicePatch({ stt_provider: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100 outline-none"
              >
                {(voiceProviders?.stt || []).map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.id} {s.available ? "✓" : "(unavailable)"}
                  </option>
                ))}
              </select>
            </div>

            {voiceSettings.stt_provider === "faster_whisper" && (
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">Local Whisper Model</label>
                <select
                  value={voiceSettings.whisper_model}
                  onChange={(e) => void updateVoicePatch({ whisper_model: e.target.value })}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100 outline-none"
                >
                  <option value="tiny.en">tiny.en (Fast CPU)</option>
                  <option value="base">base (Multilingual CPU)</option>
                  <option value="small.en">small.en</option>
                </select>
              </div>
            )}

            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Speech Synthesis (TTS)</label>
              <select
                value={voiceSettings.tts_provider}
                onChange={(e) => void updateVoicePatch({ tts_provider: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100 outline-none"
              >
                {(voiceProviders?.tts || []).map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.id} {t.available ? "✓" : "(unavailable)"}
                  </option>
                ))}
              </select>
              {activeTtsMeta && (
                <div className="mt-1 text-[10.5px] text-slate-400">{activeTtsMeta.detail}</div>
              )}
            </div>

            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Voice</label>
              <select
                value={voiceSettings.tts_voice}
                onChange={(e) => void updateVoicePatch({ tts_voice: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100 outline-none"
              >
                <option value="">Default</option>
                {(activeTtsMeta?.voices || []).map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <div className="flex justify-between text-[11px] text-slate-400 mb-1">
                <span>Speaking Speed</span>
                <span>{voiceSettings.tts_speed.toFixed(2)}x</span>
              </div>
              <input
                type="range"
                min={0.65}
                max={1.6}
                step={0.05}
                value={voiceSettings.tts_speed}
                onChange={(e) => void updateVoicePatch({ tts_speed: Number(e.target.value) })}
                className="w-full accent-cyan-500"
              />
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-2">
              <label className="flex items-center justify-between text-[11.5px]">
                <span>Speak voice replies automatically</span>
                <input
                  type="checkbox"
                  checked={voiceSettings.auto_speak_responses}
                  onChange={(e) => void updateVoicePatch({ auto_speak_responses: e.target.checked })}
                  className="accent-cyan-500"
                />
              </label>
              <label className="flex items-center justify-between text-[11.5px]">
                <span>VAD silence auto-stop (backend capture)</span>
                <input
                  type="checkbox"
                  checked={voiceSettings.vad_enabled}
                  onChange={(e) => void updateVoicePatch({ vad_enabled: e.target.checked })}
                  className="accent-cyan-500"
                />
              </label>
            </div>

            <div className="space-y-2">
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">Audio Input Device</label>
                <select
                  value={voiceSettings.input_device_index ?? ""}
                  onChange={(e) =>
                    void updateVoicePatch({
                      input_device_index: e.target.value === "" ? null : Number(e.target.value),
                    })
                  }
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-100"
                >
                  <option value="">System Default</option>
                  {devices
                    .filter((d) => d.max_input_channels > 0)
                    .map((d) => (
                      <option key={d.index} value={d.index}>
                        [{d.index}] {d.name} {d.is_default_input ? "(Default)" : ""}
                      </option>
                    ))}
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">Audio Output Device</label>
                <select
                  value={voiceSettings.output_device_index ?? ""}
                  onChange={(e) =>
                    void updateVoicePatch({
                      output_device_index: e.target.value === "" ? null : Number(e.target.value),
                    })
                  }
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-100"
                >
                  <option value="">System Default</option>
                  {devices
                    .filter((d) => d.max_output_channels > 0)
                    .map((d) => (
                      <option key={d.index} value={d.index}>
                        [{d.index}] {d.name} {d.is_default_output ? "(Default)" : ""}
                      </option>
                    ))}
                </select>
              </div>
            </div>
          </div>
        )}

        {tab === "memory" && (
          <div className="space-y-2.5">
            <label className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 p-2 text-[11.5px]">
              <span>Selective auto-memory from conversations</span>
              <input
                type="checkbox"
                checked={autoMemory}
                onChange={async (e) => {
                  if (!api) return;
                  await api.updateAppSettings({ auto_memory_selection: e.target.checked });
                  setAutoMemory(e.target.checked);
                }}
                className="accent-cyan-500"
              />
            </label>

            <div className="flex gap-1.5">
              <input
                type="text"
                value={memQuery}
                onChange={(e) => setMemQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && void loadMemoryTab()}
                placeholder="Search memories…"
                className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11.5px] text-slate-100 outline-none focus:border-cyan-500"
              />
              <button
                type="button"
                onClick={() => void loadMemoryTab()}
                className="rounded-lg bg-slate-800 hover:bg-slate-700 px-2.5 py-1 text-[11px] text-slate-200"
              >
                Search
              </button>
            </div>

            <div className="flex flex-wrap gap-1">
              {MEMORY_CATEGORIES.map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setMemCategory(cat)}
                  className={`rounded-full px-2 py-0.5 text-[10px] border transition ${
                    memCategory === cat
                      ? "border-cyan-400 bg-cyan-950/60 text-cyan-200"
                      : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {cat}
                </button>
              ))}
              <button
                type="button"
                onClick={async () => {
                  if (!api) return;
                  await api.purgeExpiredMemories();
                  await loadMemoryTab();
                  await onRefreshSystem();
                }}
                className="ml-auto rounded-full px-2 py-0.5 text-[10px] border border-slate-700 bg-slate-900 text-slate-300 hover:border-cyan-500"
                title="Remove memories past their expiration TTL"
              >
                Purge Expired
              </button>
            </div>

            <div className="space-y-1.5">
              {memories.length === 0 ? (
                <div className="text-[11px] text-slate-500 py-4 text-center">
                  No memories in this filter.
                </div>
              ) : (
                memories.map((m) => (
                  <div
                    key={m.id}
                    className="rounded-lg border border-slate-800 bg-slate-900/70 p-2 text-[11px]"
                  >
                    <div className="flex items-center justify-between gap-2 mb-1">
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-mono text-cyan-300">
                        {m.category}
                        {m.subtype ? `/${m.subtype}` : ""} · {m.importance.toFixed(2)}
                        {m.expires_at ? " · ttl" : ""}
                      </span>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={async () => {
                            if (!api) return;
                            const nextText = window.prompt("Correct memory content:", m.content);
                            if (nextText && nextText.trim() && nextText.trim() !== m.content) {
                              await api.correctMemory(m.id, nextText.trim());
                              await loadMemoryTab();
                              await onRefreshSystem();
                            }
                          }}
                          className="text-[10px] text-cyan-300 hover:underline"
                        >
                          Edit
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            if (!api) return;
                            await api.deleteMemory(m.id);
                            await loadMemoryTab();
                            await onRefreshSystem();
                          }}
                          className="text-slate-500 hover:text-rose-400"
                          title="Delete memory"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                    <div className="text-slate-200 leading-snug">{m.content}</div>
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {tab === "system" && (
          <div className="space-y-3">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="font-medium text-slate-200 flex items-center gap-1.5">
                  <Cpu className="h-3.5 w-3.5 text-cyan-400" /> Backend Status
                </span>
                <span className={backendConnected ? "text-emerald-400" : "text-rose-400"}>
                  {backendConnected ? "Connected" : "Offline"}
                </span>
              </div>
              <div className="text-slate-400 font-mono text-[10.5px]">{api?.baseUrl}</div>
              {systemStatus && (
                <div className="space-y-1 text-slate-400">
                  <div>
                    Tokens: {systemStatus.ai.usage_totals.total_tokens ?? 0} · Requests:{" "}
                    {systemStatus.ai.usage_totals.successes ?? 0}/
                    {systemStatus.ai.usage_totals.requests ?? 0} · Memories: {systemStatus.memory.total}
                  </div>
                  <div>
                    Est. Verified Cost:{" "}
                    {systemStatus.ai.usage_totals.estimated_cost_usd !== null &&
                    systemStatus.ai.usage_totals.estimated_cost_usd !== undefined
                      ? `$${Number(systemStatus.ai.usage_totals.estimated_cost_usd).toFixed(5)}`
                      : "Unavailable for active usage"}
                  </div>
                </div>
              )}
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-2 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="font-medium text-slate-200">Local-First Privacy & Legacy Vault</span>
                <span className="rounded bg-emerald-950/60 border border-emerald-700/40 px-1.5 py-0.5 text-[9.5px] text-emerald-300">
                  Strict Local Active
                </span>
              </div>
              <div className="text-[10.5px] text-slate-400">
                Cloud AI chat integrations are removed in V0.2. Inference, memory, voice STT, and experiments stay on-device.
              </div>
              {(systemStatus?.legacy_cloud_secrets_count ?? 0) > 0 && (
                <div className="flex items-center justify-between gap-2 rounded-lg border border-amber-700/40 bg-amber-950/20 px-2 py-1.5 text-[10.5px] text-amber-200">
                  <span>
                    {systemStatus?.legacy_cloud_secrets_count} legacy encrypted cloud key(s) stored (never sent).
                  </span>
                  <button
                    type="button"
                    onClick={async () => {
                      if (!api) return;
                      await api.purgeLegacyCloudSecrets();
                      await onRefreshSystem();
                      setAiFeedback({ ok: true, text: "Purged legacy cloud credentials." });
                    }}
                    className="rounded bg-amber-700/70 hover:bg-amber-600 px-2 py-0.5 text-[10px] text-white shrink-0"
                  >
                    Purge Keys
                  </button>
                </div>
              )}
            </div>

            {proactiveCfg && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-2 text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-slate-200">Proactive Agent Mode</span>
                  <button
                    type="button"
                    onClick={async () => {
                      if (!api) return;
                      const res = await api.runProactiveCheck(true);
                      setProactiveEvents(res.pending_events);
                    }}
                    className="rounded bg-slate-800 hover:bg-slate-700 px-2 py-0.5 text-[10px] text-cyan-300"
                  >
                    Check Now
                  </button>
                </div>
                <label className="flex items-center justify-between">
                  <span>Enable proactive agent notifications</span>
                  <input
                    type="checkbox"
                    checked={proactiveCfg.enabled}
                    onChange={async (e) => {
                      if (!api) return;
                      const res = await api.updateProactiveConfig({ enabled: e.target.checked });
                      setProactiveCfg(res.config);
                    }}
                    className="accent-cyan-500"
                  />
                </label>
                <label className="flex items-center justify-between">
                  <span>Pause proactive checks</span>
                  <input
                    type="checkbox"
                    checked={proactiveCfg.paused}
                    onChange={async (e) => {
                      if (!api) return;
                      const res = await api.updateProactiveConfig({ paused: e.target.checked });
                      setProactiveCfg(res.config);
                    }}
                    className="accent-cyan-500"
                  />
                </label>
                <label className="flex items-center justify-between">
                  <span>Opt-in workspace manifest check</span>
                  <input
                    type="checkbox"
                    checked={proactiveCfg.check_project_health}
                    onChange={async (e) => {
                      if (!api) return;
                      const res = await api.updateProactiveConfig({ check_project_health: e.target.checked });
                      setProactiveCfg(res.config);
                    }}
                    className="accent-cyan-500"
                  />
                </label>
                {proactiveEvents.length > 0 && (
                  <div className="space-y-1 border-t border-slate-800 pt-1.5">
                    {proactiveEvents.slice(0, 3).map((ev) => (
                      <div key={ev.id} className="flex items-center justify-between gap-2 text-[10px] text-slate-300">
                        <span className="truncate">• {ev.title}: {ev.message}</span>
                        <button
                          type="button"
                          onClick={async () => {
                            if (!api) return;
                            await api.dismissProactiveEvent(ev.id);
                            setProactiveEvents((prev) => prev.filter((item) => item.id !== ev.id));
                          }}
                          className="text-slate-400 hover:text-slate-100 shrink-0"
                        >
                          Dismiss
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {permissions && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-2 text-[11.5px]">
                <div className="font-medium text-slate-200">Privacy & Device Permissions</div>
                <label className="flex items-center justify-between">
                  <span>Microphone access</span>
                  <input
                    type="checkbox"
                    checked={permissions.microphone_enabled}
                    onChange={(e) => void updatePermPatch({ microphone_enabled: e.target.checked })}
                    className="accent-cyan-500"
                  />
                </label>
                <label className="flex items-center justify-between">
                  <span>Require approval for file writes</span>
                  <input
                    type="checkbox"
                    checked={permissions.require_approval_for_writes}
                    onChange={(e) =>
                      void updatePermPatch({ require_approval_for_writes: e.target.checked })
                    }
                    className="accent-cyan-500"
                  />
                </label>
                <label className="flex items-center justify-between text-slate-400">
                  <span>Camera permission (optional future)</span>
                  <input
                    type="checkbox"
                    checked={permissions.camera_enabled}
                    onChange={(e) => void updatePermPatch({ camera_enabled: e.target.checked })}
                    className="accent-cyan-500"
                  />
                </label>
                <label className="flex items-center justify-between text-slate-400">
                  <span>Screen access permission (optional future)</span>
                  <input
                    type="checkbox"
                    checked={permissions.screen_access_enabled}
                    onChange={(e) =>
                      void updatePermPatch({ screen_access_enabled: e.target.checked })
                    }
                    className="accent-cyan-500"
                  />
                </label>
              </div>
            )}

            {identityData && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1.5">
                <div className="font-medium text-slate-200 text-[11.5px]">
                  STAINCY Communication Tone
                </div>
                <textarea
                  rows={2}
                  value={identityTone}
                  onChange={(e) => setIdentityTone(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 p-1.5 text-[11px] text-slate-200 outline-none focus:border-cyan-500"
                />
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={async () => {
                      if (!api || !identityData) return;
                      const updated = {
                        ...identityData,
                        communication_style: {
                          ...(identityData.communication_style as Record<string, unknown>),
                          tone: identityTone,
                        },
                      };
                      const res = await api.updateIdentity(updated);
                      setIdentityData(res.identity);
                    }}
                    className="rounded bg-slate-800 hover:bg-slate-700 px-2 py-1 text-[10.5px] text-slate-200"
                  >
                    Save Identity Tone
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      if (!api) return;
                      const res = await api.reloadIdentity();
                      setIdentityData(res.identity);
                      const comm = res.identity.communication_style as { tone?: string } | undefined;
                      setIdentityTone(comm?.tone || "");
                    }}
                    className="rounded bg-slate-900 border border-slate-700 hover:bg-slate-800 px-2 py-1 text-[10.5px] text-slate-300"
                  >
                    Reload YAML
                  </button>
                </div>
              </div>
            )}

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1.5">
              <div className="font-medium text-slate-200 text-[11.5px]">
                Registered Tools ({tools.length})
              </div>
              <div className="space-y-1 max-h-32 overflow-y-auto">
                {tools.map((t) => (
                  <div key={t.name} className="flex items-center justify-between text-[10.5px]">
                    <span className="font-mono text-cyan-300">{t.name}</span>
                    <span className="text-slate-400">
                      {t.permission_level}
                      {t.requires_approval ? " · approval" : ""}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1">
              <div className="font-medium text-slate-200 text-[11.5px]">Recent Activity Logs</div>
              <div className="space-y-1 max-h-32 overflow-y-auto font-mono text-[10px] text-slate-400">
                {logs.map((l, idx) => (
                  <div key={idx} className="truncate">
                    [{String(l.category)}] {String(l.message)}
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
