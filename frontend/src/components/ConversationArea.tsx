import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, Check, ChevronDown, ChevronRight, RotateCcw, ShieldAlert, Wrench, X } from "lucide-react";
import {
  formatProviderDisplayName,
  type ChatMessage,
  type ResponseLifecyclePhase,
  type TaskRecord,
  type ToolActivityItem,
} from "../types/staincy";

interface ConversationAreaProps {
  messages: ChatMessage[];
  streamingText: string;
  streamingProvider?: string | null;
  isStreaming: boolean;
  responsePhase?: ResponseLifecyclePhase;
  liveTools: ToolActivityItem[];
  activeTask: TaskRecord | null;
  errorBanner: string | null;
  fallbackNotice?: string | null;
  failedTaskId?: string | null;
  onRetryTask?: (taskId: string) => void;
  onApproveTool: (taskId: string, approvalId: string, approved: boolean) => void;
  onOpenAiSettings: () => void;
}

export const ConversationArea: React.FC<ConversationAreaProps> = ({
  messages,
  streamingText,
  streamingProvider,
  isStreaming,
  responsePhase = "idle",
  liveTools,
  activeTask,
  errorBanner,
  fallbackNotice,
  failedTaskId,
  onRetryTask,
  onApproveTool,
  onOpenAiSettings,
}) => {
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamingText, liveTools.length, activeTask?.pending_approval?.approval_id, errorBanner]);

  const toggleTool = (key: string) => {
    setExpandedTools((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div className="flex-1 overflow-y-auto px-3 py-2.5 space-y-2.5 text-[12.5px] leading-relaxed">
      {messages.length === 0 && !isStreaming && (
        <div className="mt-6 rounded-xl border border-slate-800/80 bg-slate-900/50 p-3.5 text-slate-300">
          <div className="font-medium text-slate-100 mb-1">STAINCY is ready.</div>
          <p className="text-[11.5px] text-slate-400 leading-relaxed">
            Ask a question, plan a project, or hold the microphone button to speak. Context and
            curated memories persist locally in SQLite across restarts.
          </p>
        </div>
      )}

      {messages.map((msg) => {
        const isUser = msg.role === "user";
        const toolCalls = msg.tool_calls || [];
        const toolResults = msg.tool_results || [];
        return (
          <div key={msg.id} className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}>
            {!isUser && toolCalls.length > 0 && (
              <div className="mb-1 w-full max-w-[92%] space-y-1">
                {toolCalls.map((tc, idx) => {
                  const key = `${msg.id}-${idx}`;
                  const res = toolResults[idx] as
                    | { success?: boolean; duration_ms?: number; error?: string; output?: unknown }
                    | undefined;
                  const open = Boolean(expandedTools[key]);
                  return (
                    <div
                      key={key}
                      className="rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1 text-[11px] text-slate-300"
                    >
                      <button
                        type="button"
                        onClick={() => toggleTool(key)}
                        className="flex w-full items-center justify-between gap-2 text-left"
                      >
                        <span className="flex items-center gap-1.5 font-mono text-cyan-300">
                          <Wrench className="h-3 w-3 shrink-0" />
                          {String(tc.name || "tool")}
                        </span>
                        <span className="flex items-center gap-1 text-slate-400">
                          {res?.success === false ? (
                            <span className="text-rose-400">error</span>
                          ) : (
                            <span className="text-emerald-400">
                              ok{res?.duration_ms ? ` · ${res.duration_ms}ms` : ""}
                            </span>
                          )}
                          {open ? (
                            <ChevronDown className="h-3 w-3" />
                          ) : (
                            <ChevronRight className="h-3 w-3" />
                          )}
                        </span>
                      </button>
                      {open && (
                        <pre className="mt-1.5 max-h-28 overflow-auto rounded bg-slate-950/90 p-1.5 text-[10px] text-slate-300">
                          {JSON.stringify({ arguments: tc.arguments, result: res }, null, 2)}
                        </pre>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            <div
              className={`max-w-[88%] rounded-xl px-3 py-2 whitespace-pre-wrap break-words ${
                isUser
                  ? "bg-cyan-500/18 border border-cyan-500/30 text-slate-100"
                  : "bg-slate-800/75 border border-slate-700/60 text-slate-200"
              }`}
            >
              {msg.content}
            </div>
            <span className="mt-0.5 px-1 text-[10px] text-slate-500">
              {isUser
                ? "You"
                : `STAINCY${msg.provider_id ? ` · ${formatProviderDisplayName(msg.provider_id)}` : ""}${
                    msg.model ? ` / ${msg.model}` : ""
                  }`}
            </span>
          </div>
        );
      })}

      {liveTools.length > 0 && (
        <div className="space-y-1">
          {liveTools.map((t, idx) => (
            <div
              key={`${t.tool_name}-${idx}`}
              className="flex items-center justify-between rounded-lg border border-cyan-900/60 bg-cyan-950/30 px-2.5 py-1 text-[11px]"
            >
              <span className="flex items-center gap-1.5 font-mono text-cyan-300">
                <Wrench className="h-3 w-3" />
                {t.tool_name}
              </span>
              <span
                className={
                  t.status === "running"
                    ? "text-amber-300"
                    : t.status === "completed"
                    ? "text-emerald-400"
                    : "text-rose-400"
                }
              >
                {t.status}
              </span>
            </div>
          ))}
        </div>
      )}

      {activeTask?.status === "WAITING" && activeTask.pending_approval && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-2.5 text-[11.5px]">
          <div className="flex items-center gap-1.5 font-medium text-amber-300 mb-1">
            <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
            Permission Requested: <span className="font-mono">{activeTask.pending_approval.tool_name}</span>
          </div>
          <p className="text-slate-300 text-[11px] mb-1.5">{activeTask.pending_approval.reason}</p>
          <pre className="mb-2 max-h-24 overflow-auto rounded bg-slate-950/80 p-1.5 text-[10px] text-slate-300">
            {JSON.stringify(activeTask.pending_approval.arguments, null, 2)}
          </pre>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() =>
                onApproveTool(activeTask.id, activeTask.pending_approval!.approval_id, true)
              }
              className="flex items-center gap-1 rounded-lg bg-emerald-600/80 hover:bg-emerald-500 px-2.5 py-1 text-[11px] font-medium text-white transition"
            >
              <Check className="h-3 w-3" /> Approve
            </button>
            <button
              type="button"
              onClick={() =>
                onApproveTool(activeTask.id, activeTask.pending_approval!.approval_id, false)
              }
              className="flex items-center gap-1 rounded-lg bg-rose-600/80 hover:bg-rose-500 px-2.5 py-1 text-[11px] font-medium text-white transition"
            >
              <X className="h-3 w-3" /> Deny
            </button>
          </div>
        </div>
      )}

      {fallbackNotice && (
        <div className="rounded-lg border border-amber-500/35 bg-amber-950/30 px-2.5 py-1.5 text-[11px] text-amber-200">
          {fallbackNotice}
        </div>
      )}

      {isStreaming && activeTask?.status !== "WAITING" && (
        <div className="flex flex-col items-start">
          <div className="max-w-[88%] rounded-xl border border-cyan-500/25 bg-slate-800/85 px-3 py-2 text-slate-100 whitespace-pre-wrap break-words">
            {streamingText || (
              <span className="text-slate-400 italic">
                {responsePhase === "submitted"
                  ? "Request submitted…"
                  : responsePhase === "connecting"
                  ? "Connecting to local Brain…"
                  : activeTask?.status === "ANALYZING"
                  ? "Analyzing request…"
                  : activeTask?.status === "PLANNING"
                  ? "Planning…"
                  : activeTask?.status === "EXECUTING"
                  ? liveTools.some((t) => t.status === "running")
                    ? "Running tools…"
                    : "Generating with local Brain…"
                  : responsePhase === "generating" || activeTask?.status === "RESPONDING"
                  ? "Generating…"
                  : "Thinking…"}
              </span>
            )}
          </div>
          <span className="mt-0.5 px-1 text-[10px] text-cyan-400">
            STAINCY ·{" "}
            {streamingText
              ? "streaming"
              : responsePhase !== "idle"
              ? responsePhase
              : activeTask?.status?.toLowerCase() || "thinking"}
            {streamingProvider ? ` (${streamingProvider})` : ""}
          </span>
        </div>
      )}

      {errorBanner && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/35 p-2.5 text-[11.5px] text-rose-200">
          <div className="flex items-start gap-2">
            <AlertCircle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
            <div className="flex-1 space-y-1.5">
              <div>{errorBanner}</div>
              <div className="flex items-center gap-3">
                {errorBanner.toLowerCase().includes("not configured") && (
                  <button
                    type="button"
                    onClick={onOpenAiSettings}
                    className="text-[11px] font-medium text-cyan-300 hover:text-cyan-200 underline"
                  >
                    Open Brain & Runtime Settings
                  </button>
                )}
                {failedTaskId && onRetryTask && (
                  <button
                    type="button"
                    onClick={() => onRetryTask(failedTaskId)}
                    className="inline-flex items-center gap-1 rounded-md bg-rose-600/75 hover:bg-rose-500 px-2 py-0.5 text-[11px] font-medium text-white transition"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Retry
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
};
