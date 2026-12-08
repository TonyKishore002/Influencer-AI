import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  Brain,
  MessageSquarePlus,
  Mic,
  MicOff,
  Minus,
  Pin,
  Send,
  Settings,
  Square,
  X,
} from "lucide-react";
import { StaincyApiClient } from "./api/client";
import { ConversationArea } from "./components/ConversationArea";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { Waveform } from "./components/Waveform";
import { useVoiceController } from "./hooks/useVoiceController";
import {
  formatProviderDisplayName,
  type ChatMessage,
  type ConversationSession,
  type ProactiveEvent,
  type ResponseLifecyclePhase,
  type SystemStatus,
  type TaskRecord,
  type ToolActivityItem,
  type VoiceState,
} from "./types/staincy";

const VOICE_STATE_LABELS: Record<VoiceState, { label: string; color: string }> = {
  IDLE: { label: "Idle", color: "text-slate-400" },
  LISTENING: { label: "Listening", color: "text-cyan-300" },
  TRANSCRIBING: { label: "Processing", color: "text-sky-300" },
  THINKING: { label: "Processing", color: "text-sky-300" },
  RESPONDING: { label: "Processing", color: "text-sky-300" },
  SPEAKING: { label: "Speaking", color: "text-violet-300" },
  INTERRUPTED: { label: "Interrupted", color: "text-amber-300" },
  ERROR: { label: "Error", color: "text-rose-400" },
};

const TERMINAL_TASK_STATUSES = new Set(["COMPLETED", "FAILED", "CANCELLED"]);

export function App() {
  const [api, setApi] = useState<StaincyApiClient | null>(null);
  const [wsUrl, setWsUrl] = useState("ws://127.0.0.1:8765/ws");
  const [backendConnected, setBackendConnected] = useState(false);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);

  const [sessions, setSessions] = useState<ConversationSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputText, setInputText] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingText, setStreamingText] = useState("");
  const [streamingProvider, setStreamingProvider] = useState<string | null>(null);
  const [responsePhase, setResponsePhase] = useState<ResponseLifecyclePhase>("idle");
  const [liveTools, setLiveTools] = useState<ToolActivityItem[]>([]);
  const [activeTask, setActiveTask] = useState<TaskRecord | null>(null);
  const [recoverableTasks, setRecoverableTasks] = useState<TaskRecord[]>([]);
  const [showTasksPopover, setShowTasksPopover] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [fallbackNotice, setFallbackNotice] = useState<string | null>(null);
  const [failedTaskId, setFailedTaskId] = useState<string | null>(null);

  const [voiceState, setVoiceState] = useState<VoiceState>("IDLE");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<"ai" | "brain" | "voice" | "memory" | "system">("brain");
  const [alwaysOnTop, setAlwaysOnTop] = useState(false);
  const [proactiveEvents, setProactiveEvents] = useState<ProactiveEvent[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const submittingRef = useRef(false);
  const submitStartedAtRef = useRef<number | null>(null);
  const previousTaskIdRef = useRef<string | null>(null);
  const isStreamingRef = useRef(false);
  isStreamingRef.current = isStreaming;
  const activeTaskRef = useRef<TaskRecord | null>(null);
  activeTaskRef.current = activeTask;
  const apiRef = useRef<StaincyApiClient | null>(null);
  apiRef.current = api;
  const activeSessionIdRef = useRef<string | null>(null);
  activeSessionIdRef.current = activeSessionId;

  const clearPendingStreamState = useCallback((nextPhase?: ResponseLifecyclePhase) => {
    submittingRef.current = false;
    submitStartedAtRef.current = null;
    previousTaskIdRef.current = null;
    setIsSubmitting(false);
    setIsStreaming(false);
    setStreamingText("");
    setStreamingProvider(null);
    setLiveTools([]);
    if (nextPhase) {
      setResponsePhase(nextPhase);
    }
  }, []);

  const sendWs = useCallback((type: string, payload: Record<string, unknown> = {}) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type, payload }));
    }
  }, []);

  const voice = useVoiceController({
    api,
    conversationId: activeSessionId,
    voiceState,
    microphoneEnabled: systemStatus?.permissions.microphone_enabled ?? true,
    sendWs,
    onLocalError: (msg) => setErrorBanner(msg),
  });

  const voiceCallbacksRef = useRef({
    applyBackendAudioLevel: voice.applyBackendAudioLevel,
    speakViaClientSpeech: voice.speakViaClientSpeech,
  });
  voiceCallbacksRef.current = {
    applyBackendAudioLevel: voice.applyBackendAudioLevel,
    speakViaClientSpeech: voice.speakViaClientSpeech,
  };

  const applyReconciledTasks = useCallback(
    (tasks: TaskRecord[], chosenId: string | null) => {
      setRecoverableTasks(tasks.filter((t) => t.recoverable && t.status === "WAITING"));
      if (!chosenId) {
        if (activeTaskRef.current && TERMINAL_TASK_STATUSES.has(activeTaskRef.current.status)) {
          return;
        }
        return;
      }

      const convTasks = tasks.filter((t) => t.conversation_id === chosenId);
      const tracked = activeTaskRef.current;
      const relevant =
        (tracked && tracked.conversation_id === chosenId
          ? convTasks.find((t) => t.id === tracked.id)
          : undefined) || convTasks[0];

      if (!relevant) {
        if (tracked && tracked.conversation_id !== chosenId) {
          setActiveTask(null);
          clearPendingStreamState();
        }
        return;
      }

      if (TERMINAL_TASK_STATUSES.has(relevant.status)) {
        if (
          relevant.id === previousTaskIdRef.current &&
          submittingRef.current &&
          submitStartedAtRef.current !== null &&
          Date.now() - submitStartedAtRef.current < 5000
        ) {
          return;
        }
        setActiveTask(relevant);
        const hadPending =
          isStreamingRef.current ||
          submittingRef.current ||
          (tracked !== null && !TERMINAL_TASK_STATUSES.has(tracked.status));
        if (hadPending) {
          clearPendingStreamState();
          if (relevant.status === "FAILED") {
            setErrorBanner(relevant.error_message || "AI request failed.");
            setFailedTaskId(relevant.id);
          } else if (relevant.status === "COMPLETED") {
            setFailedTaskId(null);
          }
        }
      } else {
        setActiveTask(relevant);
        setIsStreaming(relevant.status !== "WAITING");
      }
    },
    [clearPendingStreamState]
  );

  const refreshSystem = useCallback(
    async (clientOverride?: StaincyApiClient) => {
      const client = clientOverride || apiRef.current;
      if (!client) return;
      try {
        const [status, convList, taskList, proList, brainCfg] = await Promise.all([
          client.getStatus(),
          client.listConversations(),
          client.listTasks(),
          client.listProactiveEvents("pending").catch(() => ({ events: [] as ProactiveEvent[] })),
          client.getBrainConfig().catch(() => null),
        ]);
        if (brainCfg?.config?.total_timeout_seconds) {
          client.setAiTimeoutSeconds(Number(brainCfg.config.total_timeout_seconds));
        }
        setSystemStatus(status);
        setProactiveEvents(proList.events || []);
        setBackendConnected(true);
        setBackendError(null);
        setSessions(convList.conversations);

        let chosenId = activeSessionIdRef.current;
        if (!chosenId && convList.conversations.length > 0) {
          chosenId = convList.conversations[0].id;
          setActiveSessionId(chosenId);
        }
        applyReconciledTasks(taskList.tasks, chosenId);
        if (chosenId) {
          const detail = await client.getConversation(chosenId);
          setMessages(detail.messages);
        }
      } catch (err) {
        setBackendConnected(false);
        setBackendError(err instanceof Error ? err.message : "Unable to connect to STAINCY backend");
      }
    },
    [applyReconciledTasks]
  );

  const loadSessionMessages = useCallback(
    async (sessionId: string) => {
      const client = apiRef.current;
      if (!client) return;
      clearPendingStreamState();
      setErrorBanner(null);
      setFallbackNotice(null);
      setFailedTaskId(null);
      setActiveSessionId(sessionId);
      const [detail, taskRes] = await Promise.all([
        client.getConversation(sessionId),
        client.listTasks(sessionId),
      ]);
      setMessages(detail.messages);
      const latest = taskRes.tasks[0] || null;
      setActiveTask(latest);
      if (latest && !TERMINAL_TASK_STATUSES.has(latest.status)) {
        setIsStreaming(latest.status !== "WAITING");
      }
    },
    [clearPendingStreamState]
  );

  // Initialize config ONCE on mount via Electron preload or browser fallback
  useEffect(() => {
    let mounted = true;
    async function init() {
      let baseUrl = "http://127.0.0.1:8765";
      let resolvedWs = "ws://127.0.0.1:8765/ws";
      if (window.staincy) {
        const cfg = await window.staincy.getConfig();
        baseUrl = cfg.backendUrl;
        resolvedWs = cfg.wsUrl;
        const pinned = await window.staincy.getAlwaysOnTop();
        if (mounted) setAlwaysOnTop(pinned);
      }
      if (!mounted) return;
      const client = new StaincyApiClient(baseUrl);
      apiRef.current = client;
      setApi(client);
      setWsUrl(resolvedWs);
      await refreshSystem(client);
    }
    void init();
    return () => {
      mounted = false;
    };
  }, [refreshSystem]);

  // Real-time WebSocket loop with reconnect
  useEffect(() => {
    if (!api) return;
    let disposed = false;
    let reconnectTimer: number | null = null;

    const connect = () => {
      if (disposed) return;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        if (wsRef.current !== ws) return;
        setBackendConnected(true);
        setBackendError(null);
      };

      ws.onmessage = (event) => {
        if (wsRef.current !== ws) return;
        try {
          const msg = JSON.parse(event.data) as { type: string; payload: Record<string, unknown> };
          const { type, payload } = msg;
          const payloadConvId = payload.conversation_id ? String(payload.conversation_id) : "";
          const matchesActiveConv =
            !payloadConvId ||
            !activeSessionIdRef.current ||
            payloadConvId === activeSessionIdRef.current;

          if (type === "system.connected") {
            const v = payload.voice as { state?: VoiceState } | undefined;
            if (v?.state) setVoiceState(v.state);
            void refreshSystem();
          } else if (type === "chat.message") {
            const rec = payload.message as ChatMessage | undefined;
            if (!activeSessionIdRef.current && payloadConvId) {
              setActiveSessionId(payloadConvId);
            }
            if (rec && matchesActiveConv) {
              setMessages((prev) => (prev.some((m) => m.id === rec.id) ? prev : [...prev, rec]));
            }
          } else if (type === "chat.stream_start") {
            if (!matchesActiveConv) return;
            submittingRef.current = false;
            submitStartedAtRef.current = null;
            setIsSubmitting(false);
            setIsStreaming(true);
            setResponsePhase((String(payload.phase || "connecting") as ResponseLifecyclePhase));
            setStreamingText("");
            setStreamingProvider(
              payload.provider_id
                ? `${formatProviderDisplayName(String(payload.provider_id))}${
                    payload.model ? ` / ${String(payload.model)}` : ""
                  }`
                : null
            );
            setLiveTools([]);
            setErrorBanner(null);
            setFallbackNotice(null);
            setFailedTaskId(null);
          } else if (type === "chat.phase") {
            if (!matchesActiveConv) return;
            if (payload.phase) {
              setResponsePhase(String(payload.phase) as ResponseLifecyclePhase);
            }
          } else if (type === "provider.fallback") {
            if (!matchesActiveConv) return;
            const fromName = String(payload.from_display_name || payload.from_provider_id || "Primary provider");
            const toName = String(payload.to_display_name || payload.to_provider_id || "Backup provider");
            const toPid = formatProviderDisplayName(String(payload.to_provider_id || "backup"));
            const toModel = String(payload.to_model || "");
            setStreamingProvider(toModel ? `${toPid} / ${toModel}` : toPid);
            setFallbackNotice(
              `${fromName} is temporarily unavailable. STAINCY switched to ${toName}${
                toModel ? ` (${toModel})` : ""
              }.`
            );
          } else if (type === "chat.delta") {
            if (!matchesActiveConv) return;
            setResponsePhase("streaming");
            if (payload.provider_id) {
              const pid = formatProviderDisplayName(String(payload.provider_id));
              const mdl = payload.model ? String(payload.model) : "";
              setStreamingProvider(mdl ? `${pid} / ${mdl}` : pid);
            }
            setStreamingText((prev) => prev + String(payload.delta || ""));
          } else if (type === "tool.activity") {
            if (!matchesActiveConv) return;
            const item: ToolActivityItem = {
              tool_name: String(payload.tool_name || ""),
              status: (payload.status as ToolActivityItem["status"]) || "running",
              arguments: payload.arguments as Record<string, unknown> | undefined,
              result: payload.result as ToolActivityItem["result"] | undefined,
            };
            setLiveTools((prev) => {
              const idx = prev.findIndex((t) => t.tool_name === item.tool_name && t.status === "running");
              if (idx >= 0 && item.status !== "running") {
                const copy = [...prev];
                copy[idx] = item;
                return copy;
              }
              return [...prev, item];
            });
          } else if (type === "chat.completed") {
            const assistantMsg = payload.message as ChatMessage | undefined;
            if (matchesActiveConv) {
              clearPendingStreamState("completed");
              setFailedTaskId(null);
              if (!payload.provider_fallback) {
                setFallbackNotice(null);
              }
              setActiveTask((prev) =>
                prev && (!payload.task_id || prev.id === String(payload.task_id))
                  ? { ...prev, status: "COMPLETED" }
                  : prev
              );
              if (assistantMsg) {
                setMessages((prev) =>
                  prev.some((m) => m.id === assistantMsg.id) ? prev : [...prev, assistantMsg]
                );
              }
            }
            void refreshSystem();
          } else if (type === "chat.cancelled" || type === "chat.stopped") {
            if (matchesActiveConv) {
              clearPendingStreamState("cancelled");
              setActiveTask((prev) =>
                prev && (!payload.task_id || prev.id === String(payload.task_id))
                  ? { ...prev, status: "CANCELLED" }
                  : prev
              );
            }
            void refreshSystem();
          } else if (type === "chat.error") {
            if (matchesActiveConv) {
              clearPendingStreamState("failed");
              setErrorBanner(String(payload.error || "AI request failed."));
              setFailedTaskId(payload.task_id ? String(payload.task_id) : null);
              setActiveTask((prev) =>
                prev && (!payload.task_id || prev.id === String(payload.task_id))
                  ? { ...prev, status: "FAILED", error_message: String(payload.error || "AI request failed.") }
                  : prev
              );
            }
            void refreshSystem();
          } else if (type === "task.updated") {
            const task = payload.task as TaskRecord | undefined;
            if (task) {
              if (task.id !== previousTaskIdRef.current) {
                previousTaskIdRef.current = null;
              }
              if (!activeSessionIdRef.current && task.conversation_id) {
                setActiveSessionId(task.conversation_id);
              }
              if (!task.conversation_id || !activeSessionIdRef.current || task.conversation_id === activeSessionIdRef.current) {
                setActiveTask(task);
                if (TERMINAL_TASK_STATUSES.has(task.status)) {
                  const nextPhase: ResponseLifecyclePhase =
                    task.status === "COMPLETED"
                      ? "completed"
                      : task.status === "CANCELLED"
                      ? "cancelled"
                      : "failed";
                  clearPendingStreamState(nextPhase);
                  if (task.status === "FAILED" && task.error_message) {
                    setErrorBanner(task.error_message);
                    setFailedTaskId(task.id);
                  }
                }
              }
              if (TERMINAL_TASK_STATUSES.has(task.status)) {
                setRecoverableTasks((prev) => prev.filter((t) => t.id !== task.id));
              }
            }
          } else if (type === "voice.state") {
            const st = payload.state as VoiceState | undefined;
            if (st) setVoiceState(st);
            if (payload.error) setErrorBanner(String(payload.error));
          } else if (type === "voice.audio_level") {
            voiceCallbacksRef.current.applyBackendAudioLevel(Number(payload.level || 0));
          } else if (type === "voice.speak_command") {
            voiceCallbacksRef.current.speakViaClientSpeech({
              text: String(payload.text || ""),
              voice: payload.voice ? String(payload.voice) : undefined,
              speed: payload.speed ? Number(payload.speed) : undefined,
              pitch: payload.pitch ? Number(payload.pitch) : undefined,
            });
          } else if (type === "agent.proactive") {
            const pe = payload as unknown as ProactiveEvent;
            if (pe?.id) {
              setProactiveEvents((prev) => (prev.some((x) => x.id === pe.id) ? prev : [pe, ...prev]));
            }
          } else if (type === "system.brain_runtime") {
            void refreshSystem();
          }
        } catch {
          // Ignore malformed WS payloads
        }
      };

      ws.onclose = () => {
        if (wsRef.current !== ws) return;
        submittingRef.current = false;
        submitStartedAtRef.current = null;
        setIsSubmitting(false);
        setBackendConnected(false);
        if (isStreamingRef.current) {
          void refreshSystem();
        }
        if (!disposed) {
          reconnectTimer = window.setTimeout(connect, 2500);
        }
      };

      ws.onerror = () => {
        if (wsRef.current !== ws) return;
        submittingRef.current = false;
        submitStartedAtRef.current = null;
        setIsSubmitting(false);
        setBackendConnected(false);
      };
    };

    connect();
    return () => {
      disposed = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      const activeWs = wsRef.current;
      wsRef.current = null;
      activeWs?.close();
    };
  }, [api, wsUrl, refreshSystem, clearPendingStreamState]);

  const isTaskActive =
    isSubmitting ||
    isStreaming ||
    (activeTask !== null && !TERMINAL_TASK_STATUSES.has(activeTask.status));

  // Reconcile pending UI state against backend tasks so a dropped WS event never leaves Thinking stuck.
  useEffect(() => {
    if (!api || !isTaskActive) return;
    let cancelled = false;
    let consecutivePollErrors = 0;
    const syncOnce = async () => {
      try {
        const convId = activeSessionIdRef.current;
        const wasPending = isStreamingRef.current || submittingRef.current;
        const taskList = await api.listTasks(convId || undefined);
        if (cancelled) return;
        consecutivePollErrors = 0;
        applyReconciledTasks(taskList.tasks, convId);
        const latest = convId ? taskList.tasks.find((t) => t.conversation_id === convId) : taskList.tasks[0];
        const isStalePreSubmitTask =
          latest !== undefined &&
          latest.id === previousTaskIdRef.current &&
          submitStartedAtRef.current !== null &&
          Date.now() - submitStartedAtRef.current <= 10000;
        if (wasPending && latest && latest.status === "COMPLETED" && convId && latest.id !== previousTaskIdRef.current) {
          const detail = await api.getConversation(convId);
          if (!cancelled) setMessages(detail.messages);
          clearPendingStreamState("completed");
        } else if (
          (!latest || (latest.id === previousTaskIdRef.current && !isStalePreSubmitTask)) &&
          submittingRef.current &&
          submitStartedAtRef.current !== null &&
          Date.now() - submitStartedAtRef.current > 10000
        ) {
          clearPendingStreamState("failed");
          setErrorBanner("Request was not acknowledged by the backend within 10s. Please retry.");
        } else if (
          submittingRef.current &&
          submitStartedAtRef.current !== null &&
          Date.now() - submitStartedAtRef.current > 10000 &&
          (!latest || (TERMINAL_TASK_STATUSES.has(latest.status) && !isStalePreSubmitTask))
        ) {
          clearPendingStreamState(latest?.status === "COMPLETED" ? "completed" : "failed");
        }
      } catch {
        consecutivePollErrors += 1;
        if (
          !cancelled &&
          consecutivePollErrors >= 3 &&
          submitStartedAtRef.current !== null &&
          Date.now() - submitStartedAtRef.current > 15000
        ) {
          clearPendingStreamState("failed");
          setErrorBanner("Lost connection while polling STAINCY backend.");
        }
      }
    };
    const timer = window.setInterval(() => void syncOnce(), 3000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [api, isTaskActive, applyReconciledTasks, clearPendingStreamState]);

  const handleSend = async () => {
    const trimmed = inputText.trim();
    if (!trimmed || submittingRef.current || isStreaming) return;
    if (activeTask && !TERMINAL_TASK_STATUSES.has(activeTask.status)) return;
    if (!backendConnected) {
      setErrorBanner("Backend is disconnected. Click Settings or Reconnect.");
      return;
    }

    previousTaskIdRef.current = activeTaskRef.current?.id || null;
    submittingRef.current = true;
    submitStartedAtRef.current = Date.now();
    setActiveTask(null);
    setIsSubmitting(true);
    setIsStreaming(true);
    setResponsePhase("submitted");
    setStreamingText("");
    setStreamingProvider(null);
    setLiveTools([]);
    setInputText("");
    setErrorBanner(null);
    setFallbackNotice(null);
    setFailedTaskId(null);

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      try {
        sendWs("chat.send", {
          conversation_id: activeSessionId,
          message: trimmed,
          source: "text",
        });
        return;
      } catch {
        // Fall through to HTTP POST /api/chat if WebSocket send fails
      }
    }

    if (api) {
      try {
        const res = await api.sendChat({
          conversation_id: activeSessionId,
          message: trimmed,
          source: "text",
        });
        if (!activeSessionId && res.conversation_id) {
          setActiveSessionId(res.conversation_id);
        }
        setActiveTask(res.task);
        if (res.task.status === "FAILED") {
          setErrorBanner(res.task.error_message || "AI request failed.");
          setFailedTaskId(res.task.id);
        }
        await refreshSystem();
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Failed to send message.");
      } finally {
        clearPendingStreamState();
      }
    } else {
      clearPendingStreamState();
    }
  };

  const handleRetryTask = async (taskId: string) => {
    if (!api || submittingRef.current || isStreaming) return;
    previousTaskIdRef.current = null;
    submittingRef.current = true;
    submitStartedAtRef.current = Date.now();
    setActiveTask(null);
    setIsSubmitting(true);
    setResponsePhase("submitted");
    setErrorBanner(null);
    setFailedTaskId(null);
    setStreamingText("");
    setLiveTools([]);
    setIsStreaming(true);

    if (wsRef.current?.readyState === WebSocket.OPEN) {
      try {
        sendWs("task.resume", { task_id: taskId });
        setResponsePhase("connecting");
        return;
      } catch {
        // Fallback to non-blocking HTTP background resume
      }
    }

    try {
      const res = await api.resumeTask(taskId, true);
      setActiveTask(res.task);
      setResponsePhase("connecting");
      if (res.task.status === "FAILED") {
        setErrorBanner(res.task.error_message || "Retry failed.");
        setFailedTaskId(res.task.id);
        setResponsePhase("failed");
        clearPendingStreamState();
      } else if (res.task.status === "COMPLETED") {
        setResponsePhase("completed");
        clearPendingStreamState();
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Retry failed.");
      setFailedTaskId(taskId);
      setResponsePhase("failed");
      clearPendingStreamState();
    }
  };

  const handleStop = async () => {
    if (isTaskActive) {
      sendWs("chat.stop", { conversation_id: activeSessionId });
      if (api) {
        void api.stopChat(activeSessionId).catch(() => undefined);
      }
      clearPendingStreamState();
      setResponsePhase("cancelled");
      setActiveTask((prev) =>
        prev && !TERMINAL_TASK_STATUSES.has(prev.status)
          ? { ...prev, status: "CANCELLED" }
          : prev
      );
    }
    if (voiceState === "LISTENING" || voiceState === "SPEAKING" || voice.isRecording) {
      await voice.interruptAllVoice();
    }
  };

  const handleRetryBackend = async () => {
    if (window.staincy) {
      await window.staincy.startBackend();
    }
    await refreshSystem();
  };

  const handleNewSession = async () => {
    if (!api) return;
    clearPendingStreamState();
    const res = await api.createConversation("New Conversation");
    setSessions((prev) => [res.conversation, ...prev]);
    setActiveSessionId(res.conversation.id);
    setActiveTask(null);
    setMessages([]);
    setErrorBanner(null);
    setFallbackNotice(null);
    setFailedTaskId(null);
  };

  const voiceBadge = VOICE_STATE_LABELS[voiceState] || VOICE_STATE_LABELS.IDLE;
  const aiConfigured = systemStatus?.ai.configured ?? false;

  return (
    <div className="relative flex h-screen w-screen flex-col overflow-hidden bg-[#0b0f17] text-slate-100 border border-slate-800/90">
      {/* Compact Header */}
      <header className="drag-region flex items-center justify-between border-b border-slate-800/90 bg-[#0e1420] px-3 py-2 select-none">
        <div className="flex items-center gap-2 min-w-0">
          <div
            className={`h-2 w-2 rounded-full shrink-0 ${
              !backendConnected
                ? "bg-rose-500"
                : aiConfigured
                ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]"
                : "bg-amber-400"
            }`}
            title={
              !backendConnected
                ? "Backend disconnected"
                : aiConfigured
                ? "Connected & AI configured"
                : "Backend connected — AI provider not configured"
            }
          />
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className="text-[12.5px] font-semibold tracking-wider text-slate-100">
                STAINCY
              </span>
              <span
                className="truncate text-[10px] text-slate-400"
                title={
                  systemStatus?.ai
                    ? `Active: ${systemStatus.ai.provider_display_name} (${systemStatus.ai.active_model}) · Status: ${
                        systemStatus.ai.health?.status || (aiConfigured ? "ready" : "unconfigured")
                      }${
                        systemStatus.ai.fallback_enabled
                          ? ` · Failover: ${
                              systemStatus.ai.backup_provider_id ||
                              systemStatus.ai.provider_order?.slice(0, 3).join(" → ") ||
                              "auto"
                            }`
                          : ""
                      }`
                    : undefined
                }
              >
                {!backendConnected
                  ? "offline"
                  : aiConfigured
                  ? `${formatProviderDisplayName(systemStatus?.ai.active_provider_id)} / ${
                      systemStatus?.ai.active_model
                    }${systemStatus?.ai.local_only_mode ? " · local-only" : ""}${
                      systemStatus?.ai.health?.status &&
                      !["healthy", "unconfigured"].includes(systemStatus.ai.health.status)
                        ? ` (${systemStatus.ai.health.status.replace("_", " ")})`
                        : ""
                    }`
                  : `${formatProviderDisplayName(systemStatus?.ai.active_provider_id) || "AI"} (unconfigured)`}
              </span>
            </div>
          </div>
        </div>

        <div className="no-drag flex items-center gap-1">
          {/* Small Task Indicator */}
          <button
            type="button"
            onClick={() => setShowTasksPopover((v) => !v)}
            className={`flex items-center gap-1 rounded-md px-1.5 py-1 text-[10px] border transition ${
              activeTask && activeTask.status === "WAITING"
                ? "border-amber-500/50 bg-amber-950/50 text-amber-300"
                : isTaskActive
                ? "border-cyan-500/40 bg-cyan-950/40 text-cyan-300"
                : recoverableTasks.length > 0
                ? "border-amber-500/40 bg-slate-900 text-amber-300"
                : "border-slate-800 bg-slate-900/70 text-slate-400 hover:text-slate-200"
            }`}
            title="Task Activity"
          >
            <Activity className="h-3 w-3" />
            <span>
              {activeTask && !TERMINAL_TASK_STATUSES.has(activeTask.status)
                ? activeTask.status
                : recoverableTasks.length > 0
                ? `${recoverableTasks.length} paused`
                : "Idle"}
            </span>
          </button>

          <button
            type="button"
            onClick={() => {
              setSettingsTab("brain");
              setSettingsOpen(true);
            }}
            className={`rounded-md p-1 transition ${
              systemStatus?.ai.active_provider_id === "staincy_brain"
                ? "text-cyan-300 bg-cyan-950/50 hover:bg-cyan-900/60"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            }`}
            title="STAINCY Brain V0.1"
          >
            <Brain className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={() => {
              setSettingsTab("ai");
              setSettingsOpen(true);
            }}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            title="Settings"
          >
            <Settings className="h-3.5 w-3.5" />
          </button>

          {window.staincy && (
            <>
              <button
                type="button"
                onClick={async () => {
                  const next = await window.staincy!.toggleAlwaysOnTop();
                  setAlwaysOnTop(next);
                }}
                className={`rounded-md p-1 transition ${
                  alwaysOnTop
                    ? "text-cyan-400 bg-cyan-950/40"
                    : "text-slate-400 hover:bg-slate-800 hover:text-slate-100"
                }`}
                title="Pin window on top"
              >
                <Pin className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => void window.staincy!.windowMinimize()}
                className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
                title="Minimize"
              >
                <Minus className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => void window.staincy!.windowClose()}
                className="rounded-md p-1 text-slate-400 hover:bg-rose-900/60 hover:text-rose-200"
                title="Close"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </>
          )}
        </div>
      </header>

      {/* Compact Session Bar + Status Warning */}
      <div className="flex items-center justify-between gap-2 border-b border-slate-800/70 bg-slate-900/40 px-3 py-1.5 text-[11px]">
        <select
          value={activeSessionId || ""}
          onChange={(e) => void loadSessionMessages(e.target.value)}
          className="min-w-0 flex-1 truncate rounded border border-slate-800 bg-slate-950/80 px-2 py-0.5 text-[11px] text-slate-300 outline-none"
        >
          {sessions.map((s) => (
            <option key={s.id} value={s.id}>
              {s.title}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => void handleNewSession()}
          className="flex items-center gap-1 rounded border border-slate-800 bg-slate-900 hover:bg-slate-800 px-1.5 py-0.5 text-[10.5px] text-slate-300"
          title="New conversation"
        >
          <MessageSquarePlus className="h-3 w-3" />
          New
        </button>
      </div>

      {!backendConnected && (
        <div className="flex items-center justify-between gap-2 border-b border-rose-500/30 bg-rose-950/40 px-3 py-1.5 text-[11px] text-rose-200">
          <span className="truncate">{backendError || "Connecting to STAINCY backend…"}</span>
          <button
            type="button"
            onClick={() => void handleRetryBackend()}
            className="shrink-0 rounded bg-rose-600/80 hover:bg-rose-500 px-2 py-0.5 text-[10.5px] font-medium text-white"
          >
            Retry
          </button>
        </div>
      )}

      {backendConnected && !aiConfigured && (
        <div className="flex items-center justify-between gap-2 border-b border-amber-500/30 bg-amber-950/30 px-3 py-1.5 text-[11px] text-amber-200">
          <span className="truncate">Local runtime unavailable ({systemStatus?.ai.provider_display_name}).</span>
          <button
            type="button"
            onClick={() => {
              setSettingsTab("brain");
              setSettingsOpen(true);
            }}
            className="shrink-0 rounded bg-amber-600/75 hover:bg-amber-500 px-2 py-0.5 text-[10.5px] font-medium text-white"
          >
            Brain Settings
          </button>
        </div>
      )}

      {backendConnected && proactiveEvents.length > 0 && (
        <div className="flex items-center justify-between gap-2 border-b border-cyan-800/40 bg-cyan-950/25 px-3 py-1 text-[10.5px] text-cyan-200">
          <span className="truncate">
            <strong className="text-cyan-300">{proactiveEvents[0].title}:</strong> {proactiveEvents[0].message}
          </span>
          <div className="flex items-center gap-1.5 shrink-0">
            {proactiveEvents[0].suggested_action === "resume_task" &&
              typeof proactiveEvents[0].payload?.task_id === "string" && (
                <button
                  type="button"
                  onClick={() => {
                    const ev = proactiveEvents[0];
                    const tid = String(ev.payload.task_id);
                    void api?.acknowledgeProactiveEvent(ev.id).catch(() => undefined);
                    setProactiveEvents((prev) => prev.filter((p) => p.id !== ev.id));
                    void handleRetryTask(tid);
                  }}
                  className="rounded bg-cyan-700 hover:bg-cyan-600 px-1.5 py-0.5 text-[9.5px] text-white"
                >
                  Resume
                </button>
              )}
            {proactiveEvents[0].suggested_action === "open_brain_training" && (
              <button
                type="button"
                onClick={() => {
                  const ev = proactiveEvents[0];
                  void api?.acknowledgeProactiveEvent(ev.id).catch(() => undefined);
                  setProactiveEvents((prev) => prev.filter((p) => p.id !== ev.id));
                  setSettingsTab("brain");
                  setSettingsOpen(true);
                }}
                className="rounded bg-cyan-700 hover:bg-cyan-600 px-1.5 py-0.5 text-[9.5px] text-white"
              >
                Open Brain
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                const ev = proactiveEvents[0];
                void api?.dismissProactiveEvent(ev.id).catch(() => undefined);
                setProactiveEvents((prev) => prev.filter((p) => p.id !== ev.id));
              }}
              className="text-slate-400 hover:text-slate-100"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Compact Task Activity Popover */}
      {showTasksPopover && (
        <div className="border-b border-slate-800 bg-slate-900/95 px-3 py-2 text-[11px] space-y-1.5">
          <div className="flex items-center justify-between text-slate-300 font-medium">
            <span>Task Activity</span>
            <button
              type="button"
              onClick={() => setShowTasksPopover(false)}
              className="text-slate-400 hover:text-slate-200"
            >
              Close
            </button>
          </div>
          {activeTask ? (
            <div className="rounded border border-slate-800 bg-slate-950/80 p-2 space-y-1">
              <div className="flex justify-between">
                <span className="truncate font-medium text-slate-200">{activeTask.title}</span>
                <span className="font-mono text-cyan-300">{activeTask.status}</span>
              </div>
              {activeTask.plan.map((s) => (
                <div key={s.step_index} className="text-[10px] text-slate-400">
                  [{s.status}] {s.title}
                </div>
              ))}
            </div>
          ) : (
            <div className="text-slate-500">No active task right now.</div>
          )}
          {recoverableTasks.length > 0 && (
            <div className="space-y-1 pt-1">
              <div className="text-amber-300 text-[10.5px]">Interrupted tasks from prior session:</div>
              {recoverableTasks.map((t) => (
                <div
                  key={t.id}
                  className="flex items-center justify-between gap-2 rounded border border-amber-500/30 bg-amber-950/20 px-2 py-1"
                >
                  <span className="truncate text-slate-200">{t.title}</span>
                  <div className="flex gap-1 shrink-0">
                      <button
                      type="button"
                      onClick={() => void handleRetryTask(t.id)}
                      className="rounded bg-cyan-700 hover:bg-cyan-600 px-1.5 py-0.5 text-[10px] text-white"
                    >
                      Resume
                    </button>
                    <button
                      type="button"
                      onClick={async () => {
                        if (!api) return;
                        await api.cancelTask(t.id);
                        await refreshSystem();
                      }}
                      className="rounded bg-slate-700 hover:bg-slate-600 px-1.5 py-0.5 text-[10px] text-slate-200"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Conversation Area */}
      <ConversationArea
        messages={messages}
        streamingText={streamingText}
        streamingProvider={streamingProvider}
        isStreaming={isStreaming}
        responsePhase={responsePhase}
        liveTools={liveTools}
        activeTask={activeTask}
        errorBanner={errorBanner}
        fallbackNotice={fallbackNotice}
        failedTaskId={failedTaskId}
        onRetryTask={(tid) => void handleRetryTask(tid)}
        onApproveTool={(tid, aid, approved) => {
          if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
            sendWs("task.approve", { task_id: tid, approval_id: aid, approved });
          } else if (api) {
            void api.approveTask(tid, aid, approved);
          }
        }}
        onOpenAiSettings={() => {
          setSettingsTab("brain");
          setSettingsOpen(true);
        }}
      />

      {/* Voice Interaction & Waveform Area */}
      <div className="border-t border-slate-800/80 bg-[#0d131f] px-3 py-2 space-y-1.5">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onMouseDown={() => void voice.startPushToTalk()}
            onMouseUp={() => void voice.stopPushToTalk()}
            onMouseLeave={() => {
              if (voice.isRecording) void voice.stopPushToTalk();
            }}
            onClick={() => {
              // Keyboard/click toggle accessibility support if not using press-and-hold
            }}
            disabled={!backendConnected}
            title="Hold to speak (Push-to-Talk)"
            className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full border transition select-none ${
              voice.isRecording || voiceState === "LISTENING"
                ? "border-cyan-400 bg-cyan-500/25 text-cyan-200 shadow-[0_0_12px_rgba(34,211,238,0.35)]"
                : "border-slate-700 bg-slate-800/80 text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200 disabled:opacity-40"
            }`}
          >
            {voice.isRecording ? <Mic className="h-4 w-4" /> : <MicOff className="h-4 w-4" />}
          </button>

          <div className="flex-1 min-w-0">
            <Waveform
              voiceState={voiceState}
              audioLevel={voice.audioLevel}
              spectrumBars={voice.spectrumBars}
            />
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <span className={`text-[10.5px] font-medium w-16 text-right ${voiceBadge.color}`}>
              {voiceBadge.label}
            </span>
            <button
              type="button"
              onClick={() => void handleStop()}
              disabled={!isTaskActive && voiceState === "IDLE" && !voice.isRecording}
              title="Stop / Interrupt"
              className="flex h-7 w-7 items-center justify-center rounded-lg border border-slate-700 bg-slate-800/80 text-rose-300 hover:bg-rose-950/60 hover:border-rose-500/50 disabled:opacity-30 transition"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
            </button>
          </div>
        </div>

        {/* Compact Input Bar */}
        <div className="flex items-end gap-1.5">
          <textarea
            rows={1}
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void handleSend();
              }
            }}
            placeholder={
              backendConnected
                ? "Message STAINCY… (hold mic to talk)"
                : "Backend disconnected…"
            }
            className="max-h-24 min-h-[34px] flex-1 resize-none rounded-xl border border-slate-700/80 bg-slate-900/90 px-3 py-1.5 text-[12.5px] text-slate-100 placeholder:text-slate-500 outline-none focus:border-cyan-500/70"
          />
          <button
            type="button"
            onClick={() => void handleSend()}
            disabled={!inputText.trim() || isSubmitting || isTaskActive || !backendConnected}
            title="Send message"
            className="flex h-[34px] w-[34px] shrink-0 items-center justify-center rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-35 text-white transition"
          >
            <Send className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Settings Drawer Overlay */}
      <SettingsDrawer
        open={settingsOpen}
        initialTab={settingsTab}
        api={api}
        backendConnected={backendConnected}
        systemStatus={systemStatus}
        onClose={() => setSettingsOpen(false)}
        onRefreshSystem={() => refreshSystem()}
        onRetryBackend={handleRetryBackend}
      />
    </div>
  );
}

export default App;
