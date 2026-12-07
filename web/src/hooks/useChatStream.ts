import { useCallback, useEffect, useRef, useState } from "react";
import { stopSessionRun } from "../lib/api";
import { consumeSSEPost, type SSEMessage } from "../lib/sse";
import type {
  ActivityItem,
  ChatMessage,
  HitlInterrupt,
  Preset,
  SessionDetail,
  Telemetry,
  TodoItem,
} from "../types";

interface UseChatStreamOptions {
  setActiveSession: React.Dispatch<React.SetStateAction<SessionDetail | null>>;
  refreshSessions: () => Promise<void>;
}

function makeTempId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function useChatStream({
  setActiveSession,
  refreshSessions,
}: UseChatStreamOptions) {
  const [isStreaming, setIsStreaming] = useState(false);
  const [liveStatus, setLiveStatus] = useState<string>("");
  const [liveStep, setLiveStep] = useState<number>(0);

  const abortRef = useRef<AbortController | null>(null);
  const activeMsgIdRef = useRef<string | null>(null);

  // rAF-batched buffers for 60fps token streaming
  const pendingContentRef = useRef<string>("");
  const pendingThinkingRef = useRef<{ text: string; step?: number }>({ text: "" });
  const rafIdRef = useRef<number | null>(null);

  const cancelRaf = useCallback(() => {
    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
  }, []);

  const flushBuffers = useCallback(() => {
    cancelRaf();
    const contentDelta = pendingContentRef.current;
    const thinkingDelta = pendingThinkingRef.current.text;
    const thinkingStep = pendingThinkingRef.current.step;
    pendingContentRef.current = "";
    pendingThinkingRef.current = { text: "" };

    if (!contentDelta && !thinkingDelta) {
      return;
    }

    const msgId = activeMsgIdRef.current;
    if (!msgId) return;

    setActiveSession((prev) => {
      if (!prev) return prev;
      const idx = prev.messages.findIndex((m) => m.id === msgId);
      if (idx === -1) return prev;

      const msg = prev.messages[idx];
      let nextActivity = msg.activity;

      if (thinkingDelta) {
        const last = msg.activity[msg.activity.length - 1];
        if (last && last.type === "thinking" && last.step === thinkingStep) {
          nextActivity = [
            ...msg.activity.slice(0, -1),
            { ...last, text: last.text + thinkingDelta },
          ];
        } else {
          nextActivity = [
            ...msg.activity,
            {
              id: makeTempId("thinking"),
              type: "thinking",
              step: thinkingStep,
              text: thinkingDelta,
            },
          ];
        }
      }

      const nextMsg: ChatMessage = {
        ...msg,
        content: contentDelta ? msg.content + contentDelta : msg.content,
        activity: nextActivity,
      };
      const nextMessages = [...prev.messages];
      nextMessages[idx] = nextMsg;
      return { ...prev, messages: nextMessages };
    });
  }, [cancelRaf, setActiveSession]);

  const scheduleFlush = useCallback(() => {
    if (rafIdRef.current !== null) return;
    rafIdRef.current = requestAnimationFrame(() => {
      rafIdRef.current = null;
      flushBuffers();
    });
  }, [flushBuffers]);

  useEffect(() => {
    return () => {
      cancelRaf();
      abortRef.current?.abort();
    };
  }, [cancelRaf]);

  const updateAssistantMessage = useCallback(
    (updater: (msg: ChatMessage) => ChatMessage) => {
      const msgId = activeMsgIdRef.current;
      if (!msgId) return;
      setActiveSession((prev) => {
        if (!prev) return prev;
        const idx = prev.messages.findIndex((m) => m.id === msgId);
        if (idx === -1) return prev;
        const nextMessages = [...prev.messages];
        nextMessages[idx] = updater(prev.messages[idx]);
        return { ...prev, messages: nextMessages };
      });
    },
    [setActiveSession],
  );

  const handleSSEEvent = useCallback(
    ({ event, data }: SSEMessage) => {
      if (event === "token") {
        const text = typeof data.text === "string" ? data.text : "";
        if (text) {
          pendingContentRef.current += text;
          scheduleFlush();
        }
        return;
      }

      if (event === "thinking_delta") {
        const text = typeof data.text === "string" ? data.text : "";
        const step = typeof data.step === "number" ? data.step : undefined;
        if (text) {
          pendingThinkingRef.current.text += text;
          pendingThinkingRef.current.step = step;
          if (step) {
            setLiveStep(step);
            setLiveStatus("Думаю");
          }
          scheduleFlush();
        }
        return;
      }

      // Flush buffered tokens before mutating structural timeline state
      flushBuffers();

      if (event === "step") {
        const stepNum = typeof data.step === "number" ? data.step : 0;
        const status = data.status;
        if (stepNum > 0) setLiveStep(stepNum);
        if (status === "started") {
          setLiveStatus("Думаю");
          // Clear transient preamble content from previous tool-calling step
          updateAssistantMessage((m) => ({ ...m, content: "" }));
        } else if (status === "completed") {
          const toolNames = Array.isArray(data.tool_calls)
            ? (data.tool_calls as string[])
            : [];
          if (toolNames.length > 0 && toolNames[0] !== "spawn_subagent") {
            setLiveStatus(`Думаю · ${toolNames[0]}`);
          }
        }
        return;
      }

      if (event === "todo") {
        const items = Array.isArray(data.items) ? (data.items as TodoItem[]) : [];
        const step = typeof data.step === "number" ? data.step : undefined;
        updateAssistantMessage((m) => {
          const existingIdx = m.activity.findIndex((a) => a.type === "todo");
          const nextTodo: ActivityItem = {
            id: "todo-plan",
            type: "todo",
            step,
            items,
          };
          const nextActivity =
            existingIdx >= 0
              ? m.activity.map((a, i) => (i === existingIdx ? nextTodo : a))
              : [...m.activity, nextTodo];
          return { ...m, activity: nextActivity };
        });
        return;
      }

      if (event === "tool_start") {
        const callId = String(data.call_id ?? makeTempId("tool"));
        const name = String(data.name ?? "tool");
        const step = typeof data.step === "number" ? data.step : liveStep;
        const args =
          data.arguments && typeof data.arguments === "object"
            ? (data.arguments as Record<string, unknown>)
            : {};
        setLiveStatus(`Думаю · ${name}`);
        updateAssistantMessage((m) => ({
          ...m,
          activity: [
            ...m.activity,
            {
              id: callId,
              type: "tool",
              call_id: callId,
              name,
              arguments: args,
              status: "running",
              step,
            },
          ],
        }));
        return;
      }

      if (event === "tool_end") {
        const callId = String(data.call_id ?? "");
        const rejected = Boolean(data.rejected);
        const output = typeof data.output === "string" ? data.output : "";
        const durationMs = typeof data.duration_ms === "number" ? data.duration_ms : undefined;
        updateAssistantMessage((m) => {
          const nextActivity = m.activity.map((item) => {
            if (item.type === "tool" && item.call_id === callId) {
              return {
                ...item,
                status: rejected ? ("rejected" as const) : ("done" as const),
                output,
                duration_ms: durationMs,
              };
            }
            return item;
          });
          return { ...m, activity: nextActivity };
        });
        return;
      }

      if (event === "subagent_start") {
        const callId = String(data.call_id ?? makeTempId("subagent"));
        const role = data.role === "verifier" ? "verifier" : "explorer";
        const taskDesc = String(data.task_description ?? "");
        const step = typeof data.step === "number" ? data.step : undefined;
        setLiveStatus("Думаю");
        updateAssistantMessage((m) => ({
          ...m,
          activity: [
            ...m.activity,
            {
              id: callId,
              type: "subagent",
              call_id: callId,
              role,
              task_description: taskDesc,
              status: "running",
              step,
            },
          ],
        }));
        return;
      }

      if (event === "subagent_end") {
        const callId = String(data.call_id ?? "");
        const summary = typeof data.summary === "string" ? data.summary : "";
        const stepsUsed = typeof data.steps_used === "number" ? data.steps_used : undefined;
        const verificationPassed =
          typeof data.verification_passed === "boolean" || data.verification_passed === null
            ? data.verification_passed
            : undefined;
        const durationMs = typeof data.duration_ms === "number" ? data.duration_ms : undefined;
        updateAssistantMessage((m) => {
          const nextActivity = m.activity.map((item) => {
            if (item.type === "subagent" && item.call_id === callId) {
              return {
                ...item,
                status: "done" as const,
                summary,
                steps_used: stepsUsed,
                verification_passed: verificationPassed,
                duration_ms: durationMs,
              };
            }
            return item;
          });
          return { ...m, activity: nextActivity };
        });
        return;
      }

      if (event === "compaction") {
        const count = typeof data.compaction_count === "number" ? data.compaction_count : 1;
        setLiveStatus("Compacting context...");
        updateAssistantMessage((m) => ({
          ...m,
          activity: [
            ...m.activity,
            {
              id: `compaction-${count}-${m.activity.length}`,
              type: "compaction",
              compaction_count: count,
              before_messages:
                typeof data.before_messages === "number" ? data.before_messages : undefined,
              after_messages:
                typeof data.after_messages === "number" ? data.after_messages : undefined,
              step: typeof data.step === "number" ? data.step : undefined,
            },
          ],
        }));
        return;
      }

      if (event === "hitl_interrupt") {
        const interrupt = data as unknown as HitlInterrupt;
        setLiveStatus("Waiting for approval");
        updateAssistantMessage((m) => ({
          ...m,
          status: "waiting_approval",
          pending_interrupt: interrupt,
        }));
        return;
      }

      if (event === "final") {
        const finalContent = typeof data.content === "string" ? data.content : "";
        const telemetry = (data.telemetry as Telemetry | undefined) ?? null;
        const serverActivity = Array.isArray(data.activity)
          ? (data.activity as ActivityItem[])
          : null;
        updateAssistantMessage((m) => ({
          ...m,
          content: finalContent || m.content,
          status: "done",
          telemetry,
          pending_interrupt: null,
          activity: serverActivity ?? m.activity,
        }));
        return;
      }

      if (event === "error") {
        const errMsg = typeof data.message === "string" ? data.message : "Run failed.";
        updateAssistantMessage((m) => ({
          ...m,
          status: "error",
          error: errMsg,
          pending_interrupt: null,
        }));
      }
    },
    [flushBuffers, liveStep, scheduleFlush, updateAssistantMessage],
  );

  const sendTask = useCallback(
    async (
      session: SessionDetail,
      task: string,
      opts: { repoPath?: string; preset?: Preset; hitlEnabled?: boolean },
    ) => {
      if (isStreaming) return;
      const trimmed = task.trim();
      if (!trimmed) return;

      const userMsg: ChatMessage = {
        id: makeTempId("user"),
        role: "user",
        content: trimmed,
        created_at: new Date().toISOString(),
        status: "done",
        activity: [],
      };
      const assistantMsg: ChatMessage = {
        id: makeTempId("assistant"),
        role: "assistant",
        content: "",
        created_at: new Date().toISOString(),
        status: "streaming",
        activity: [],
      };

      activeMsgIdRef.current = assistantMsg.id;
      pendingContentRef.current = "";
      pendingThinkingRef.current = { text: "" };
      setLiveStep(0);
      setLiveStatus("Думаю");
      setIsStreaming(true);

      setActiveSession((prev) => {
        const base = prev && prev.id === session.id ? prev : session;
        const nextTitle =
          base.messages.length === 0
            ? trimmed.length <= 58
              ? trimmed
              : `${trimmed.slice(0, 55).trimEnd()}...`
            : base.title;
        return {
          ...base,
          title: nextTitle,
          repo_path: opts.repoPath ?? base.repo_path,
          preset: opts.preset ?? base.preset,
          hitl_enabled: opts.hitlEnabled ?? base.hitl_enabled,
          messages: [...base.messages, userMsg, assistantMsg],
        };
      });

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        await consumeSSEPost(
          `/api/sessions/${encodeURIComponent(session.id)}/run`,
          {
            task: trimmed,
            repo_path: opts.repoPath,
            preset: opts.preset,
            hitl_enabled: opts.hitlEnabled,
          },
          handleSSEEvent,
          controller.signal,
        );
        flushBuffers();
      } catch (err) {
        flushBuffers();
        if ((err as Error).name !== "AbortError") {
          const message = err instanceof Error ? err.message : "Failed to run task.";
          updateAssistantMessage((m) => ({
            ...m,
            status: "error",
            error: message,
          }));
        }
      } finally {
        abortRef.current = null;
        setIsStreaming(false);
        await refreshSessions();
      }
    },
    [
      flushBuffers,
      handleSSEEvent,
      isStreaming,
      refreshSessions,
      setActiveSession,
      updateAssistantMessage,
    ],
  );

  const resumeInterrupt = useCallback(
    async (sessionId: string, messageId: string, approved: boolean, reason?: string) => {
      if (isStreaming) return;
      activeMsgIdRef.current = messageId;
      pendingContentRef.current = "";
      pendingThinkingRef.current = { text: "" };
      setLiveStatus(approved ? "Resuming execution..." : "Sending rejection...");
      setIsStreaming(true);

      updateAssistantMessage((m) => ({
        ...m,
        status: "streaming",
        pending_interrupt: null,
      }));

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        await consumeSSEPost(
          `/api/sessions/${encodeURIComponent(sessionId)}/resume`,
          { approved, reason: reason?.trim() || null },
          handleSSEEvent,
          controller.signal,
        );
        flushBuffers();
      } catch (err) {
        flushBuffers();
        if ((err as Error).name !== "AbortError") {
          const message = err instanceof Error ? err.message : "Failed to resume run.";
          updateAssistantMessage((m) => ({
            ...m,
            status: "error",
            error: message,
          }));
        }
      } finally {
        abortRef.current = null;
        setIsStreaming(false);
        await refreshSessions();
      }
    },
    [flushBuffers, handleSSEEvent, isStreaming, refreshSessions, updateAssistantMessage],
  );

  const stopRun = useCallback(
    async (sessionId: string) => {
      abortRef.current?.abort();
      cancelRaf();
      pendingContentRef.current = "";
      pendingThinkingRef.current = { text: "" };
      try {
        await stopSessionRun(sessionId);
      } catch {
        // ignore stop errors
      }
      updateAssistantMessage((m) => ({
        ...m,
        status: m.status === "streaming" ? "stopped" : m.status,
        pending_interrupt: null,
      }));
      setIsStreaming(false);
      await refreshSessions();
    },
    [cancelRaf, refreshSessions, updateAssistantMessage],
  );

  return {
    isStreaming,
    liveStatus,
    liveStep,
    sendTask,
    resumeInterrupt,
    stopRun,
  };
}
