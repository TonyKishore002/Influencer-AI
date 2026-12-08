import React, { useCallback, useEffect, useState } from "react";
import {
  Brain,
  CheckCircle2,
  Database,
  Download,
  FlaskConical,
  Layers,
  Play,
  RefreshCw,
} from "lucide-react";
import type { StaincyApiClient } from "../api/client";
import type { BrainDatasetValidationReport, BrainOverview } from "../types/staincy";

interface BrainSettingsTabProps {
  api: StaincyApiClient | null;
  onRefreshSystem: () => Promise<void>;
}

type BrainSubTab = "runtime" | "datasets" | "training" | "eval";

export const BrainSettingsTab: React.FC<BrainSettingsTabProps> = ({ api, onRefreshSystem }) => {
  const [subTab, setSubTab] = useState<BrainSubTab>("runtime");
  const [overview, setOverview] = useState<BrainOverview | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ ok: boolean; text: string } | null>(null);

  // Runtime & config draft
  const [modelInput, setModelInput] = useState("");
  const [numCtxInput, setNumCtxInput] = useState("4096");
  const [tempInput, setTempInput] = useState("0.7");
  const [pullTagInput, setPullTagInput] = useState("qwen3:4b");
  const [pullConfirmed, setPullConfirmed] = useState(false);

  // Dataset state
  const [previewData, setPreviewData] = useState<{
    datasetId: string;
    records: Array<{ index: number; record: Record<string, unknown> }>;
  } | null>(null);
  const [valReport, setValReport] = useState<BrainDatasetValidationReport | null>(null);
  const [importName, setImportName] = useState("");
  const [importStage, setImportStage] = useState("curated");
  const [importContent, setImportContent] = useState("");

  // Training prep state
  const [expName, setExpName] = useState("staincy_cpu_lora_v2");
  const [expDatasetId, setExpDatasetId] = useState("staincy_persona_v2_train");
  const [expValDatasetId, setExpValDatasetId] = useState("staincy_persona_v2_val");
  const [expMethod, setExpMethod] = useState<"cpu_lora" | "qlora">("cpu_lora");
  const [expBackend, setExpBackend] = useState<"auto" | "local_micro_lm" | "hf_causal_lm">("auto");
  const [expMaxSteps, setExpMaxSteps] = useState("12");
  const [firstTokenSec, setFirstTokenSec] = useState("75");
  const [idleSec, setIdleSec] = useState("45");
  const [totalSec, setTotalSec] = useState("180");

  // Evaluation & versioning state
  const [evalDatasetId, setEvalDatasetId] = useState("sample_eval_benchmark_v1");
  const [evalModelName, setEvalModelName] = useState("");
  const [newVersionModel, setNewVersionModel] = useState("qwen3:4b");
  const [newVersionBase, setNewVersionBase] = useState("Qwen/Qwen3-4B");
  const [compareIds, setCompareIds] = useState<[string, string]>(["", ""]);
  const [compareOut, setCompareOut] = useState<Record<string, number> | null>(null);

  const loadOverview = useCallback(async () => {
    if (!api) return;
    setLoading(true);
    try {
      const data = await api.getBrainOverview(true);
      setOverview(data);
      setModelInput(data.config.active_model);
      setNumCtxInput(String(data.config.num_ctx));
      setTempInput(String(data.config.temperature));
      setFirstTokenSec(String(data.config.first_token_timeout_seconds ?? 75));
      setIdleSec(String(data.config.stream_idle_timeout_seconds ?? 45));
      setTotalSec(String(data.config.total_timeout_seconds ?? 180));
      api.setAiTimeoutSeconds(Number(data.config.total_timeout_seconds ?? 180));
      setEvalModelName(data.config.active_model);
      if (data.evaluations.length >= 2) {
        setCompareIds((prev) =>
          prev[0] && prev[1] ? prev : [data.evaluations[1].eval_id, data.evaluations[0].eval_id]
        );
      }
    } catch (err) {
      setNotice({ ok: false, text: err instanceof Error ? err.message : "Failed to load STAINCY Brain status." });
    } finally {
      setLoading(false);
    }
  }, [api]);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  const hasActiveExperiment = Boolean(
    overview?.experiments.some((e) =>
      ["initializing", "loading_model", "running", "validating", "cancelling"].includes(e.status)
    )
  );

  useEffect(() => {
    if (!hasActiveExperiment) return;
    const t = window.setInterval(() => {
      void loadOverview();
    }, 2000);
    return () => window.clearInterval(t);
  }, [hasActiveExperiment, loadOverview]);

  const runAction = async (fn: () => Promise<void>) => {
    setBusy(true);
    setNotice(null);
    try {
      await fn();
      await loadOverview();
      await onRefreshSystem();
    } catch (err) {
      setNotice({ ok: false, text: err instanceof Error ? err.message : "Operation failed." });
    } finally {
      setBusy(false);
    }
  };

  if (!overview && loading) {
    return <div className="p-3 text-[11px] text-slate-400">Loading STAINCY Brain V0.2...</div>;
  }
  if (!overview) {
    return (
      <div className="p-3 text-[11px] text-slate-400">
        STAINCY Brain data unavailable. Ensure backend is running.
      </div>
    );
  }

  const installedNames = new Set(overview.runtime.installed_models.map((m) => m.name));

  return (
    <div className="space-y-2.5 text-[11.5px]">
      {/* Header status banner */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-2.5 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Brain className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
            <span className="font-semibold text-slate-100 text-[11.5px]">
              STAINCY Brain v{overview.version}
            </span>
            <span
              className={`rounded-full px-1.5 py-0.5 text-[9.5px] font-medium ${
                overview.runtime.reachable
                  ? "bg-emerald-950/70 text-emerald-300 border border-emerald-700/50"
                  : "bg-amber-950/70 text-amber-300 border border-amber-700/50"
              }`}
            >
              {overview.runtime.reachable ? "Ollama Ready" : "Ollama Offline"}
            </span>
            {overview.local_only_effective && (
              <span className="rounded-full bg-cyan-950/80 border border-cyan-700/50 px-1.5 py-0.5 text-[9.5px] text-cyan-300">
                Local-Only
              </span>
            )}
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={() => void loadOverview()}
            className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            title="Refresh Brain status"
          >
            <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>

        <div className="text-[10px] text-slate-400 flex items-center justify-between">
          <span>
            {overview.hardware_profile.cpu_model} · {overview.hardware_profile.ram_gb} GB{" "}
            {overview.hardware_profile.ram_type} · CPU-only
          </span>
          <span>
            Calls: {overview.inference_stats.total_calls} ({overview.inference_stats.avg_latency_ms}ms)
          </span>
        </div>

        <div
          className={`flex items-center justify-between gap-2 rounded-lg border px-2 py-1 text-[10.5px] ${
            overview.active_provider_is_brain
              ? "border-emerald-700/50 bg-emerald-950/35 text-emerald-200"
              : "border-amber-700/60 bg-amber-950/35 text-amber-200"
          }`}
        >
          <span className="truncate">
            {overview.active_provider_is_brain
              ? `Chat Routing: LOCAL BRAIN / ${overview.active_provider_model || overview.config.active_model}`
              : `Chat Routing: ${overview.active_provider || "gemini"} (Local Brain NOT active)`}
          </span>
          {!overview.active_provider_is_brain && (
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                void runAction(async () => {
                  if (!api) return;
                  await api.activateBrain(modelInput.trim() || undefined);
                  setNotice({
                    ok: true,
                    text: `Chat now routes via LOCAL BRAIN (${modelInput.trim() || overview.config.active_model}).`,
                  });
                })
              }
              className="shrink-0 rounded bg-cyan-600 hover:bg-cyan-500 px-2 py-0.5 text-[10px] font-medium text-slate-950"
            >
              Use Brain in Chat
            </button>
          )}
        </div>

        {notice && (
          <div
            className={`rounded-lg px-2 py-1 text-[10.5px] border ${
              notice.ok
                ? "border-emerald-700/60 bg-emerald-950/40 text-emerald-200"
                : "border-rose-700/60 bg-rose-950/40 text-rose-200"
            }`}
          >
            {notice.text}
          </div>
        )}
      </div>

      {/* Sub-navigation */}
      <div className="grid grid-cols-4 gap-1 rounded-lg bg-slate-900/70 p-1 border border-slate-800">
        {[
          { id: "runtime", label: "Model", icon: Brain },
          { id: "datasets", label: "Data", icon: Database },
          { id: "training", label: "Prep", icon: FlaskConical },
          { id: "eval", label: "Eval", icon: Layers },
        ].map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id as BrainSubTab)}
            className={`flex items-center justify-center gap-1 rounded-md py-1 text-[10.5px] font-medium transition ${
              subTab === id
                ? "bg-cyan-950/70 text-cyan-300 border border-cyan-700/50"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Icon className="h-3 w-3" />
            <span>{label}</span>
          </button>
        ))}
      </div>

      {subTab === "runtime" && (
        <div className="space-y-2.5">
          {/* Active Brain Model & Local-Only Control */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-200">Local Inference Config</span>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void runAction(async () => {
                    if (!api) return;
                    await api.activateBrain(modelInput.trim() || undefined);
                    setNotice({
                      ok: true,
                      text: `Activated STAINCY Brain (${modelInput.trim() || overview.config.active_model}) as chat AI provider.`,
                    });
                  })
                }
                className={`rounded-lg px-2 py-1 text-[10px] font-medium transition ${
                  overview.active_provider_is_brain
                    ? "bg-emerald-950/70 border border-emerald-700/60 text-emerald-300"
                    : "bg-cyan-600 hover:bg-cyan-500 text-slate-950"
                }`}
              >
                {overview.active_provider_is_brain ? "Active in Chat" : "Use Brain in Chat"}
              </button>
            </div>

            <div>
              <label className="block text-[10px] text-slate-400 mb-1">Active Local Model</label>
              <select
                value={modelInput}
                onChange={(e) => setModelInput(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-100 outline-none focus:border-cyan-500"
              >
                {overview.runtime.installed_models.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.name} [Installed · {m.parameter_size || "local"} {m.quantization_level}]
                  </option>
                ))}
                {overview.catalog
                  .filter((c) => !installedNames.has(c.ollama_tag))
                  .map((c) => (
                    <option key={c.ollama_tag} value={c.ollama_tag}>
                      {c.ollama_tag} ({c.display_name} — needs pull)
                    </option>
                  ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <div>
                <label className="block text-[10px] text-slate-400 mb-0.5">Context (`num_ctx`)</label>
                <input
                  type="number"
                  min={512}
                  max={32768}
                  step={512}
                  value={numCtxInput}
                  onChange={(e) => setNumCtxInput(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-100 outline-none"
                />
              </div>
              <div>
                <label className="block text-[10px] text-slate-400 mb-0.5">Temperature</label>
                <input
                  type="number"
                  min={0}
                  max={2}
                  step={0.05}
                  value={tempInput}
                  onChange={(e) => setTempInput(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-100 outline-none"
                />
              </div>
            </div>

            <label className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-2 py-1.5 text-[10.5px]">
              <span>
                Strict Local-Only Mode{" "}
                <span className="text-slate-500">(blocks cloud fallback)</span>
              </span>
              <input
                type="checkbox"
                checked={overview.local_only_effective}
                onChange={(e) =>
                  void runAction(async () => {
                    if (!api) return;
                    const res = await api.updateBrainConfig({
                      local_only_mode: e.target.checked,
                      activate: e.target.checked,
                    });
                    if (e.target.checked && !res.active_provider_is_brain) {
                      await api.activateBrain(modelInput.trim() || undefined);
                    }
                    setNotice({
                      ok: true,
                      text: e.target.checked
                        ? `Strict local-only mode enabled — chat switched to LOCAL BRAIN (${modelInput.trim() || overview.config.active_model}).`
                        : "Cloud AI fallback/providers re-enabled.",
                    });
                  })
                }
                className="accent-cyan-500"
              />
            </label>

            <div className="grid grid-cols-3 gap-1.5 pt-0.5">
              <div>
                <label className="block text-[9.5px] text-slate-400 mb-0.5">1st Tok (s)</label>
                <input
                  value={firstTokenSec}
                  onChange={(e) => setFirstTokenSec(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none"
                />
              </div>
              <div>
                <label className="block text-[9.5px] text-slate-400 mb-0.5">Idle (s)</label>
                <input
                  value={idleSec}
                  onChange={(e) => setIdleSec(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none"
                />
              </div>
              <div>
                <label className="block text-[9.5px] text-slate-400 mb-0.5">Total (s)</label>
                <input
                  value={totalSec}
                  onChange={(e) => setTotalSec(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none"
                />
              </div>
            </div>

            <div className="text-[10px] text-slate-400">
              Free RAM: {String(overview.training_environment.host_metrics?.ram_available_gb ?? "?")} /{" "}
              {String(overview.training_environment.host_metrics?.ram_total_gb ?? "?")} GB · Avg Latency:{" "}
              {overview.inference_stats.avg_latency_ms} ms
            </div>

            <div className="flex flex-wrap gap-1.5">
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void runAction(async () => {
                    if (!api) return;
                    const chosenModel = modelInput.trim() || overview.config.active_model;
                    const cfgRes = await api.updateBrainConfig({
                      active_model: chosenModel,
                      num_ctx: Number(numCtxInput) || 4096,
                      temperature: Number(tempInput) || 0.7,
                      first_token_timeout_seconds: Math.max(5, Number(firstTokenSec) || 75),
                      stream_idle_timeout_seconds: Math.max(5, Number(idleSec) || 45),
                      total_timeout_seconds: Math.max(15, Number(totalSec) || 180),
                      activate: true,
                    });
                    api.setAiTimeoutSeconds(Number(cfgRes.config.total_timeout_seconds || 180));
                    if (!cfgRes.active_provider_is_brain) {
                      await api.activateBrain(chosenModel);
                    }
                    const latestStatus = await api.getStatus();
                    if (latestStatus.ai.active_provider_id !== "staincy_brain") {
                      throw new Error(
                        `Backend remained on '${latestStatus.ai.active_provider_id}' after activation; ensure no stale backend process is running on port 8765.`
                      );
                    }
                    setNotice({
                      ok: true,
                      text: `Saved & activated LOCAL BRAIN / ${latestStatus.ai.active_model} for chat.`,
                    });
                  })
                }
                className="rounded-lg bg-cyan-600 hover:bg-cyan-500 px-2.5 py-1 text-[10.5px] font-medium text-slate-950"
              >
                Save & Activate
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void runAction(async () => {
                    if (!api) return;
                    const res = await api.warmupBrainModel(modelInput.trim() || overview.config.active_model);
                    setNotice({ ok: true, text: `Warmed ${res.model} in ${res.latency_ms} ms.` });
                  })
                }
                className="rounded-lg border border-slate-700 bg-slate-950 hover:bg-slate-800 px-2 py-1 text-[10.5px] text-slate-200"
              >
                Warm Up
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void runAction(async () => {
                    if (!api) return;
                    const res = await api.testProvider("staincy_brain");
                    setNotice({ ok: res.result.success, text: res.result.message });
                  })
                }
                className="rounded-lg border border-slate-700 bg-slate-950 hover:bg-slate-800 px-2.5 py-1 text-[10.5px] text-slate-200"
              >
                Test Runtime
              </button>
            </div>
          </div>

          {/* Installed vs Recommended Catalog + User-Confirmed Pull */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-2">
            <div className="font-medium text-slate-200 text-[11px]">
              Installed Local Models ({overview.runtime.installed_models.length})
            </div>
            {overview.runtime.installed_models.length === 0 ? (
              <div className="text-[10.5px] text-amber-300 space-y-1">
                <div>{overview.runtime.error || "No local Ollama models detected."}</div>
                {overview.runtime.install_instructions.map((step, i) => (
                  <div key={i} className="text-slate-400 text-[10px]">
                    {step}
                  </div>
                ))}
              </div>
            ) : (
              <div className="space-y-1 max-h-28 overflow-y-auto">
                {overview.runtime.installed_models.map((m) => (
                  <div
                    key={m.name}
                    className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-950/60 px-2 py-1 text-[10.5px]"
                  >
                    <div className="min-w-0">
                      <span className="font-mono text-cyan-300">{m.name}</span>
                      <span className="ml-1.5 text-slate-500">
                        {m.parameter_size} {m.quantization_level} ·{" "}
                        {(m.size_bytes / (1024 ** 3)).toFixed(1)} GB
                      </span>
                    </div>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        void runAction(async () => {
                          if (!api) return;
                          await api.activateBrain(m.name);
                          setNotice({ ok: true, text: `Activated LOCAL BRAIN / ${m.name} for chat.` });
                        })
                      }
                      className="text-[10px] text-cyan-300 hover:underline shrink-0"
                    >
                      {overview.active_provider_is_brain && overview.config.active_model === m.name
                        ? "Active"
                        : "Use in Chat"}
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div className="border-t border-slate-800 pt-2 space-y-1.5">
              <div className="text-[10.5px] font-medium text-slate-300">
                User-Confirmed Model Pull (Ollama)
              </div>
              <div className="flex gap-1.5">
                <input
                  value={pullTagInput}
                  onChange={(e) => setPullTagInput(e.target.value)}
                  placeholder="e.g. qwen3:4b or qwen2.5:3b"
                  className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-100 outline-none"
                />
                <button
                  type="button"
                  disabled={busy || !pullConfirmed || !pullTagInput.trim()}
                  onClick={() =>
                    void runAction(async () => {
                      if (!api) return;
                      const res = await api.pullBrainRuntimeModel(pullTagInput.trim(), pullConfirmed);
                      setPullConfirmed(false);
                      setNotice({
                        ok: true,
                        text: `Pulled ${String(res.pull.model || pullTagInput)} (${String(res.pull.status || "done")}).`,
                      });
                    })
                  }
                  className="flex items-center gap-1 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 px-2 py-1 text-[10.5px] text-slate-100"
                >
                  <Download className="h-3 w-3" />
                  Pull
                </button>
              </div>
              <label className="flex items-center gap-1.5 text-[10px] text-slate-400">
                <input
                  type="checkbox"
                  checked={pullConfirmed}
                  onChange={(e) => setPullConfirmed(e.target.checked)}
                  className="accent-cyan-500"
                />
                <span>Confirm download (1.4–2.6 GB open-weight file)</span>
              </label>
            </div>
          </div>
        </div>
      )}

      {subTab === "datasets" && (
        <div className="space-y-2.5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1.5">
            <div className="text-[11px] font-medium text-slate-200">
              Isolated Brain Datasets ({overview.datasets.length})
            </div>
            <div className="text-[10px] text-slate-400">
              Private chat logs, files, and memories are never auto-imported here.
            </div>
            <div className="space-y-1.5 max-h-40 overflow-y-auto">
              {overview.datasets.map((ds) => (
                <div
                  key={ds.id}
                  className="rounded-lg border border-slate-800 bg-slate-950/60 p-2 space-y-1"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-slate-200 truncate">{ds.name}</span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[9.5px] text-cyan-300 shrink-0">
                      {ds.stage} · {ds.version}
                    </span>
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {ds.valid_count}/{ds.record_count} valid · ~{ds.estimated_tokens} tok · {ds.source_label}
                  </div>
                  <div className="flex flex-wrap gap-1 pt-0.5">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        void runAction(async () => {
                          if (!api) return;
                          const prev = await api.previewBrainDataset(ds.id, 5);
                          setPreviewData({ datasetId: ds.id, records: prev.records });
                        })
                      }
                      className="rounded bg-slate-800 hover:bg-slate-700 px-1.5 py-0.5 text-[9.5px] text-slate-200"
                    >
                      Preview
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        void runAction(async () => {
                          if (!api) return;
                          const r = await api.validateBrainDataset(ds.id);
                          setValReport(r.validation);
                          setNotice({
                            ok: r.validation.valid,
                            text: `${ds.id}: ${r.validation.valid_records} valid, ${r.validation.invalid_records} invalid, ${r.validation.duplicate_records} dup, ${r.validation.secret_warnings} secret warnings.`,
                          });
                        })
                      }
                      className="rounded bg-slate-800 hover:bg-slate-700 px-1.5 py-0.5 text-[9.5px] text-slate-200"
                    >
                      Validate
                    </button>
                    {ds.stage === "curated" && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() =>
                          void runAction(async () => {
                            if (!api) return;
                            const res = await api.splitBrainDataset(ds.id);
                            setNotice({
                              ok: true,
                              text: `Created leak-free train/val/eval splits: ${Object.keys(res.splits).join(", ")}.`,
                            });
                          })
                        }
                        className="rounded bg-cyan-950/70 border border-cyan-700/50 px-1.5 py-0.5 text-[9.5px] text-cyan-300"
                      >
                        70/15/15 Split
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        void runAction(async () => {
                          if (!api) return;
                          const bumped = await api.bumpBrainDatasetVersion(ds.id);
                          setNotice({ ok: true, text: `Snapshot created: ${bumped.dataset.id}` });
                        })
                      }
                      className="rounded bg-slate-800 hover:bg-slate-700 px-1.5 py-0.5 text-[9.5px] text-slate-200"
                    >
                      Bump Ver
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {valReport && (
            <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2 text-[10px] space-y-1">
              <div className="font-medium text-slate-200">
                Validation `{valReport.dataset_id}`: {valReport.valid ? "PASS" : "ISSUES FOUND"}
              </div>
              <div className="text-slate-400">
                Lines: {valReport.total_lines} · Valid: {valReport.valid_records} · Secrets:{" "}
                {valReport.secret_warnings}
              </div>
            </div>
          )}

          {previewData && (
            <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-2 space-y-1">
              <div className="flex justify-between text-[10.5px] font-medium text-slate-300">
                <span>Preview ({previewData.datasetId})</span>
                <button
                  type="button"
                  onClick={() => setPreviewData(null)}
                  className="text-slate-400 hover:text-slate-200"
                >
                  Close
                </button>
              </div>
              <div className="max-h-28 overflow-y-auto space-y-1 font-mono text-[9.5px] text-slate-400">
                {previewData.records.map((item) => (
                  <div key={item.index} className="truncate border-b border-slate-900 pb-0.5">
                    #{item.index}: {JSON.stringify(item.record)}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Manual Import */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1.5">
            <div className="text-[11px] font-medium text-slate-200">Import JSONL / Alpaca / ShareGPT</div>
            <div className="grid grid-cols-2 gap-1.5">
              <input
                value={importName}
                onChange={(e) => setImportName(e.target.value)}
                placeholder="Dataset name"
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none"
              />
              <select
                value={importStage}
                onChange={(e) => setImportStage(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none"
              >
                <option value="curated">curated</option>
                <option value="raw">raw</option>
                <option value="training">training</option>
                <option value="validation">validation</option>
                <option value="evaluation">evaluation</option>
              </select>
            </div>
            <textarea
              rows={3}
              value={importContent}
              onChange={(e) => setImportContent(e.target.value)}
              placeholder='{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}'
              className="w-full rounded-lg border border-slate-700 bg-slate-950 p-1.5 font-mono text-[10px] text-slate-200 outline-none"
            />
            <button
              type="button"
              disabled={busy || !importName.trim() || !importContent.trim()}
              onClick={() =>
                void runAction(async () => {
                  if (!api) return;
                  const res = await api.importBrainDataset({
                    name: importName.trim(),
                    content: importContent,
                    stage: importStage,
                  });
                  setImportName("");
                  setImportContent("");
                  setNotice({
                    ok: res.validation.valid,
                    text: `Imported ${res.dataset.id} (${res.validation.valid_records} valid records).`,
                  });
                })
              }
              className="rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 px-2.5 py-1 text-[10.5px] font-medium text-slate-950"
            >
              Import & Validate
            </button>
          </div>
        </div>
      )}

      {subTab === "training" && (
        <div className="space-y-2.5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5 space-y-1">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-200">
              <span>Local Training Worker & Guards</span>
              <span className={overview.training_environment.ready_for_cpu_lora ? "text-emerald-400" : "text-amber-300"}>
                {overview.training_environment.ready_for_cpu_lora ? "CPU LoRA Ready" : "Low RAM / Blocked"}
              </span>
            </div>
            <div className="text-[10px] text-slate-400">
              Free RAM: {String(overview.training_environment.host_metrics?.ram_available_gb ?? "?")} GB · CUDA QLoRA:{" "}
              {String(overview.training_environment.ready_for_local_qlora)} · Tiny CPU Candidate:{" "}
              {overview.training_environment.cpu_lora_candidate?.repo || "SmolLM2-135M"} (
              {overview.training_environment.cpu_lora_candidate?.cached_locally ? "cached" : "not cached"})
            </div>
            {overview.training_environment.blocking_reasons.slice(0, 1).map((r, i) => (
              <div key={i} className="text-[9.5px] text-amber-300/90">
                • {r}
              </div>
            ))}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1.5">
            <div className="text-[11px] font-medium text-slate-200">Create Training Experiment</div>
            <input
              value={expName}
              onChange={(e) => setExpName(e.target.value)}
              placeholder="Experiment name"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none"
            />
            <div className="grid grid-cols-2 gap-1.5">
              <select
                value={expMethod}
                onChange={(e) => setExpMethod(e.target.value as "cpu_lora" | "qlora")}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none"
              >
                <option value="cpu_lora">cpu_lora (Safe CPU Worker)</option>
                <option value="qlora">qlora (External CUDA Recipe)</option>
              </select>
              <select
                value={expBackend}
                onChange={(e) => setExpBackend(e.target.value as "auto" | "local_micro_lm" | "hf_causal_lm")}
                disabled={expMethod !== "cpu_lora"}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none disabled:opacity-40"
              >
                <option value="auto">Auto (HF if cached else Micro LM)</option>
                <option value="hf_causal_lm">HF SmolLM2-135M-Instruct</option>
                <option value="local_micro_lm">Offline Micro LM</option>
              </select>
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              <select
                value={expDatasetId}
                onChange={(e) => setExpDatasetId(e.target.value)}
                className="col-span-2 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10px] text-slate-100 outline-none"
              >
                {overview.datasets
                  .filter((d) => d.stage !== "evaluation")
                  .map((d) => (
                    <option key={d.id} value={d.id}>
                      Train: {d.name}
                    </option>
                  ))}
              </select>
              <input
                value={expMaxSteps}
                onChange={(e) => setExpMaxSteps(e.target.value)}
                placeholder="Steps"
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10px] text-slate-100 outline-none"
              />
            </div>
            <select
              value={expValDatasetId}
              onChange={(e) => setExpValDatasetId(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10px] text-slate-100 outline-none"
            >
              <option value="">Validation: Auto holdout tail</option>
              {overview.datasets
                .filter((d) => d.stage === "validation" && d.id !== expDatasetId)
                .map((d) => (
                  <option key={d.id} value={d.id}>
                    Val: {d.name}
                  </option>
                ))}
            </select>
            <button
              type="button"
              disabled={busy || !expName.trim()}
              onClick={() =>
                void runAction(async () => {
                  if (!api) return;
                  const res = await api.createBrainExperiment({
                    name: expName.trim(),
                    train_dataset_id: expDatasetId || null,
                    val_dataset_id: expValDatasetId || null,
                    training_config:
                      expMethod === "cpu_lora"
                        ? {
                            method: "cpu_lora",
                            model_backend: expBackend,
                            base_model_repo: "HuggingFaceTB/SmolLM2-135M-Instruct",
                            ollama_base_tag: "smollm2:135m",
                            lora_r: 4,
                            lora_alpha: 8,
                            max_seq_length: 128,
                            per_device_train_batch_size: 1,
                            max_steps: Math.max(2, Math.min(200, Number(expMaxSteps) || 12)),
                            checkpoint_every_steps: 4,
                            max_cpu_threads: 4,
                            max_ram_mb: 1800,
                            min_free_ram_mb: 1024,
                          }
                        : { method: "qlora" },
                  });
                  setNotice({
                    ok: true,
                    text: `Prepared ${res.experiment.method} experiment at ${res.experiment.artifact_dir}`,
                  });
                })
              }
              className="rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 px-2.5 py-1 text-[10.5px] font-medium text-slate-950"
            >
              Create Experiment
            </button>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1.5">
            <div className="text-[11px] font-medium text-slate-200">
              Experiments ({overview.experiments.length})
            </div>
            <div className="space-y-1.5 max-h-44 overflow-y-auto">
              {overview.experiments.map((exp) => {
                const isRunning = ["initializing", "loading_model", "running", "validating"].includes(exp.status);
                const pct = Number(exp.progress_pct ?? 0);
                const trainLoss = exp.metrics?.train_loss_end ?? exp.metrics?.train_loss;
                const valLoss = exp.metrics?.val_loss_after ?? exp.metrics?.val_loss;
                const rssMb = exp.metrics?.peak_rss_mb ?? exp.metrics?.rss_mb;
                return (
                  <div
                    key={exp.experiment_id}
                    className="rounded-lg border border-slate-800 bg-slate-950/60 p-2 space-y-1"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-slate-200 truncate">{exp.name}</span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[9.5px] text-amber-300 shrink-0">
                        {exp.status} {pct > 0 ? `(${pct}%)` : ""}
                      </span>
                    </div>
                    {pct > 0 && (
                      <div className="h-1 w-full overflow-hidden rounded bg-slate-800">
                        <div className="h-full bg-cyan-500 transition-all" style={{ width: `${Math.min(100, pct)}%` }} />
                      </div>
                    )}
                    <div className="text-[9.5px] font-mono text-slate-400 truncate">
                      {exp.method} · {exp.checkpoint_path || exp.artifact_dir}
                    </div>
                    {(trainLoss !== undefined || rssMb !== undefined) && (
                      <div className="text-[9.5px] text-cyan-300 font-mono">
                        {trainLoss !== undefined ? `loss=${String(trainLoss)}` : ""}
                        {valLoss !== undefined ? ` · val=${String(valLoss)}` : ""}
                        {rssMb !== undefined ? ` · RSS=${String(rssMb)}MB` : ""}
                      </div>
                    )}
                    <div className="flex gap-1.5">
                      {!isRunning ? (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            void runAction(async () => {
                              if (!api) return;
                              const res = await api.startBrainTrainingGuard(exp.experiment_id);
                              setNotice({
                                ok: ["running", "completed", "ready_for_gpu_job"].includes(res.experiment.status),
                                text:
                                  res.experiment.error_message ||
                                  `Experiment '${exp.name}' status: ${res.experiment.status}`,
                              });
                            })
                          }
                          className="rounded bg-slate-800 hover:bg-slate-700 px-2 py-0.5 text-[9.5px] text-slate-200"
                        >
                          {exp.method === "cpu_lora" ? "Start CPU Worker" : "Verify Guard"}
                        </button>
                      ) : (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            void runAction(async () => {
                              if (!api) return;
                              const res = await api.cancelBrainTraining(exp.experiment_id);
                              setNotice({ ok: true, text: `Stop requested (${res.experiment.status}).` });
                            })
                          }
                          className="rounded bg-rose-700 hover:bg-rose-600 px-2 py-0.5 text-[9.5px] text-white"
                        >
                          Cancel Worker
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {subTab === "eval" && (
        <div className="space-y-2.5">
          {/* Run Reproducible Evaluation */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1.5">
            <div className="text-[11px] font-medium text-slate-200">Run Local Evaluation Suite</div>
            <div className="grid grid-cols-2 gap-1.5">
              <select
                value={evalDatasetId}
                onChange={(e) => setEvalDatasetId(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none"
              >
                {overview.datasets
                  .filter((d) => d.stage !== "training")
                  .map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name}
                    </option>
                  ))}
              </select>
              <input
                value={evalModelName}
                onChange={(e) => setEvalModelName(e.target.value)}
                placeholder="Model tag (e.g. llama3.2:3b)"
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[10.5px] text-slate-100 outline-none"
              />
            </div>
            <button
              type="button"
              disabled={busy || !evalDatasetId}
              onClick={() =>
                void runAction(async () => {
                  if (!api) return;
                  const res = await api.runBrainEvaluation({
                    dataset_id: evalDatasetId,
                    model_name: evalModelName.trim() || undefined,
                  });
                  const ev = res.evaluation;
                  setNotice({
                    ok: ev.status === "completed",
                    text: `Eval ${ev.eval_id} (${ev.status}): ${ev.passed_cases}/${ev.total_cases} passed, avg ${String(
                      ev.metrics.avg_overall_score ?? 0
                    )}.`,
                  });
                })
              }
              className="flex items-center gap-1 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 px-2.5 py-1 text-[10.5px] font-medium text-slate-950"
            >
              <Play className="h-3 w-3" />
              Run Benchmark
            </button>
          </div>

          {/* Past Evaluations & Compare */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1.5">
            <div className="text-[11px] font-medium text-slate-200">
              Evaluation History ({overview.evaluations.length})
            </div>
            <div className="space-y-1 max-h-28 overflow-y-auto">
              {overview.evaluations.map((ev) => (
                <div
                  key={ev.eval_id}
                  className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-2 py-1 text-[10px]"
                >
                  <span className="truncate text-slate-200">
                    {ev.model_name} · {ev.status}
                  </span>
                  <span className="text-cyan-300 font-mono shrink-0">
                    {ev.passed_cases}/{ev.total_cases} ·{" "}
                    {String(ev.metrics.avg_overall_score ?? "0")}
                  </span>
                </div>
              ))}
            </div>

            {overview.evaluations.length >= 2 && (
              <div className="border-t border-slate-800 pt-1.5 space-y-1">
                <div className="flex gap-1 items-center">
                  <select
                    value={compareIds[0]}
                    onChange={(e) => setCompareIds([e.target.value, compareIds[1]])}
                    className="flex-1 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[10px]"
                  >
                    {overview.evaluations.map((ev) => (
                      <option key={ev.eval_id} value={ev.eval_id}>
                        A: {ev.model_name} ({ev.eval_id.slice(-5)})
                      </option>
                    ))}
                  </select>
                  <select
                    value={compareIds[1]}
                    onChange={(e) => setCompareIds([compareIds[0], e.target.value])}
                    className="flex-1 rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[10px]"
                  >
                    {overview.evaluations.map((ev) => (
                      <option key={ev.eval_id} value={ev.eval_id}>
                        B: {ev.model_name} ({ev.eval_id.slice(-5)})
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void runAction(async () => {
                        if (!api || !compareIds[0] || !compareIds[1]) return;
                        const res = await api.compareBrainEvaluations(compareIds[0], compareIds[1]);
                        setCompareOut(res.deltas);
                      })
                    }
                    className="rounded bg-slate-800 hover:bg-slate-700 px-2 py-0.5 text-[9.5px]"
                  >
                    Compare
                  </button>
                </div>
                {compareOut && (
                  <div className="text-[10px] text-cyan-300 font-mono">
                    Delta Score: {compareOut.avg_overall_score} · Pass Rate: {compareOut.pass_rate} ·
                    Latency: {compareOut.avg_latency_ms}ms
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Model Version Registry */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-1.5">
            <div className="text-[11px] font-medium text-slate-200">
              Model Versions ({overview.versions.length})
            </div>
            <div className="space-y-1 max-h-28 overflow-y-auto">
              {overview.versions.map((v) => (
                <div
                  key={v.version_id}
                  className="flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/60 px-2 py-1 text-[10px]"
                >
                  <div className="min-w-0">
                    <span className="font-mono text-slate-100">{v.model_name}</span>
                    <span className="ml-1.5 text-slate-400">({v.status})</span>
                  </div>
                  <div className="flex gap-1 shrink-0">
                    {v.status !== "Approved" && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() =>
                          void runAction(async () => {
                            if (!api) return;
                            await api.transitionBrainModelVersionStatus(v.version_id, "Approved");
                          })
                        }
                        className="rounded bg-emerald-950/70 border border-emerald-700/50 px-1.5 py-0.5 text-[9px] text-emerald-300"
                      >
                        Approve
                      </button>
                    )}
                    {v.status !== "Archived" && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() =>
                          void runAction(async () => {
                            if (!api) return;
                            await api.transitionBrainModelVersionStatus(v.version_id, "Archived");
                          })
                        }
                        className="rounded bg-slate-800 px-1.5 py-0.5 text-[9px] text-slate-300"
                      >
                        Archive
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
            <div className="flex gap-1.5 pt-1">
              <input
                value={newVersionModel}
                onChange={(e) => setNewVersionModel(e.target.value)}
                placeholder="Model tag"
                className="flex-1 rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[10px]"
              />
              <input
                value={newVersionBase}
                onChange={(e) => setNewVersionBase(e.target.value)}
                placeholder="HF base"
                className="flex-1 rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[10px]"
              />
              <button
                type="button"
                disabled={busy || !newVersionModel.trim()}
                onClick={() =>
                  void runAction(async () => {
                    if (!api) return;
                    await api.createBrainModelVersion({
                      model_name: newVersionModel.trim(),
                      base_model: newVersionBase.trim() || newVersionModel.trim(),
                      status: "Experimental",
                    });
                    setNotice({ ok: true, text: `Registered Experimental version ${newVersionModel.trim()}` });
                  })
                }
                className="rounded bg-slate-800 hover:bg-slate-700 px-2 py-0.5 text-[9.5px] text-slate-200"
              >
                <CheckCircle2 className="h-3 w-3 inline mr-0.5" />
                Register
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
