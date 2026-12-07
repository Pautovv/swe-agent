import { ArrowDown } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Composer } from "./components/Composer";
import { BrandIcon } from "./components/Icons";
import { MessageItem } from "./components/MessageItem";
import { Sidebar } from "./components/Sidebar";
import { useAutoScroll } from "./hooks/useAutoScroll";
import { useChatStream } from "./hooks/useChatStream";
import {
  createSession,
  deleteSession,
  fetchUiConfig,
  getSession,
  listSessions,
  updateSession,
} from "./lib/api";
import type { Preset, SessionDetail, SessionSummary } from "./types";

export function App() {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSession, setActiveSession] = useState<SessionDetail | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  const [defaultRepoPath, setDefaultRepoPath] = useState("");
  const [serverRecentRepos, setServerRecentRepos] = useState<string[]>([]);
  const [defaultHitl, setDefaultHitl] = useState(true);

  const [draftTask, setDraftTask] = useState("");
  const [draftRepoPath, setDraftRepoPath] = useState("");
  const [draftPreset, setDraftPreset] = useState<Preset>("full");
  const [draftHitl, setDraftHitl] = useState(true);
  const [uiError, setUiError] = useState<string | null>(null);

  const refreshSessions = useCallback(async () => {
    try {
      const list = await listSessions();
      setSessions(list);
    } catch {
      // ignore background refresh failure
    }
  }, []);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const [cfg, list] = await Promise.all([fetchUiConfig(), listSessions()]);
        if (!mounted) return;
        setDefaultRepoPath(cfg.default_repo_path);
        setServerRecentRepos(cfg.recent_repos ?? []);
        setDefaultHitl(cfg.default_hitl);
        setSessions(list);

        if (list.length > 0) {
          const first = await getSession(list[0].id);
          if (!mounted) return;
          setActiveSession(first);
          setDraftRepoPath(first.repo_path);
          setDraftPreset(first.preset);
          setDraftHitl(first.hitl_enabled);
        } else {
          setDraftRepoPath(cfg.default_repo_path);
          setDraftHitl(cfg.default_hitl);
        }
      } catch (err) {
        if (mounted) {
          setUiError(err instanceof Error ? err.message : "Failed to load sessions.");
        }
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  const recentRepos = useMemo(() => {
    const seen = new Set<string>();
    const out: string[] = [];
    for (const s of sessions) {
      const rp = s.repo_path.trim();
      if (rp && !seen.has(rp)) {
        seen.add(rp);
        out.push(rp);
      }
    }
    for (const rp of serverRecentRepos) {
      const trimmed = rp.trim();
      if (trimmed && !seen.has(trimmed)) {
        seen.add(trimmed);
        out.push(trimmed);
      }
    }
    return out;
  }, [serverRecentRepos, sessions]);

  const { isStreaming, liveStatus, sendTask, resumeInterrupt, stopRun } = useChatStream({
    setActiveSession,
    refreshSessions,
  });

  const { containerRef, autoScrollEnabled, handleScroll, scrollToBottom } = useAutoScroll([
    activeSession?.id,
    activeSession?.messages,
  ]);

  const handleNewChat = useCallback(async () => {
    if (isStreaming) return;
    setUiError(null);
    const repo = draftRepoPath.trim() || defaultRepoPath;
    try {
      const created = await createSession({
        repo_path: repo,
        preset: draftPreset,
        hitl_enabled: defaultHitl,
      });
      setActiveSession(created);
      setDraftRepoPath(created.repo_path);
      setDraftPreset(created.preset);
      setDraftHitl(created.hitl_enabled);
      setDraftTask("");
      await refreshSessions();
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Failed to create chat.");
    }
  }, [defaultHitl, defaultRepoPath, draftPreset, draftRepoPath, isStreaming, refreshSessions]);

  const handleSelectSession = useCallback(
    async (sessionId: string) => {
      if (isStreaming || sessionId === activeSession?.id) return;
      setUiError(null);
      try {
        const detail = await getSession(sessionId);
        setActiveSession(detail);
        setDraftRepoPath(detail.repo_path);
        setDraftPreset(detail.preset);
        setDraftHitl(detail.hitl_enabled);
      } catch (err) {
        setUiError(err instanceof Error ? err.message : "Failed to load session.");
      }
    },
    [activeSession?.id, isStreaming],
  );

  const handleDeleteSession = useCallback(
    async (sessionId: string) => {
      if (isStreaming && sessionId === activeSession?.id) {
        await stopRun(sessionId);
      }
      try {
        await deleteSession(sessionId);
        const updatedList = await listSessions();
        setSessions(updatedList);
        if (activeSession?.id === sessionId) {
          if (updatedList.length > 0) {
            const next = await getSession(updatedList[0].id);
            setActiveSession(next);
            setDraftRepoPath(next.repo_path);
            setDraftPreset(next.preset);
            setDraftHitl(next.hitl_enabled);
          } else {
            setActiveSession(null);
            setDraftRepoPath(defaultRepoPath);
            setDraftPreset("full");
            setDraftHitl(defaultHitl);
          }
        }
      } catch (err) {
        setUiError(err instanceof Error ? err.message : "Failed to delete session.");
      }
    },
    [activeSession?.id, defaultHitl, defaultRepoPath, isStreaming, stopRun],
  );

  const handleSubmit = useCallback(async () => {
    const task = draftTask.trim();
    if (!task || isStreaming) return;
    setUiError(null);

    let targetSession = activeSession;
    const repo = draftRepoPath.trim() || defaultRepoPath;
    try {
      if (!targetSession) {
        targetSession = await createSession({
          repo_path: repo,
          preset: draftPreset,
          hitl_enabled: draftHitl,
        });
        setActiveSession(targetSession);
      }
      setDraftTask("");
      await sendTask(targetSession, task, {
        repoPath: targetSession.messages.length === 0 ? repo : undefined,
        preset: draftPreset,
        hitlEnabled: draftHitl,
      });
    } catch (err) {
      setUiError(err instanceof Error ? err.message : "Failed to start task.");
    }
  }, [
    activeSession,
    defaultRepoPath,
    draftHitl,
    draftPreset,
    draftRepoPath,
    draftTask,
    isStreaming,
    sendTask,
  ]);

  const handlePresetChange = useCallback(
    async (nextPreset: Preset) => {
      setDraftPreset(nextPreset);
      if (activeSession && !isStreaming) {
        try {
          const updated = await updateSession(activeSession.id, { preset: nextPreset });
          setActiveSession((prev) => (prev ? { ...prev, preset: updated.preset } : prev));
        } catch {
          // keep local selection
        }
      }
    },
    [activeSession, isStreaming],
  );

  const handleHitlChange = useCallback(
    async (next: boolean) => {
      setDraftHitl(next);
      if (activeSession && !isStreaming) {
        try {
          const updated = await updateSession(activeSession.id, { hitl_enabled: next });
          setActiveSession((prev) =>
            prev ? { ...prev, hitl_enabled: updated.hitl_enabled } : prev,
          );
        } catch {
          // keep local toggle
        }
      }
    },
    [activeSession, isStreaming],
  );

  const messages = activeSession?.messages ?? [];
  const isEmpty = messages.length === 0;
  const waitingApproval = messages.some((m) => m.status === "waiting_approval");

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-white text-[#18181B]">
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSession?.id ?? null}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        onNewChat={handleNewChat}
        onSelectSession={handleSelectSession}
        onDeleteSession={handleDeleteSession}
      />

      <main className="relative flex min-w-0 flex-1 flex-col bg-white">
        {uiError && (
          <div className="mx-auto mt-3 w-full max-w-[760px] px-4">
            <div className="rounded-lg border border-[#FECDCA] bg-[#FEF3F2] px-3 py-2 text-[13px] text-[#B42318]">
              {uiError}
            </div>
          </div>
        )}

        {isEmpty ? (
          <div className="flex flex-1 flex-col items-center justify-center px-6 pb-16">
            <div className="w-full max-w-[720px]">
              <div className="mb-8 flex flex-col items-center text-center">
                <BrandIcon size={28} className="mb-4" />
                <h1 className="text-[28px] font-semibold tracking-tight text-[#18181B]">
                  What should we build today?
                </h1>
              </div>

              <Composer
                task={draftTask}
                onTaskChange={setDraftTask}
                repoPath={draftRepoPath}
                onRepoPathChange={setDraftRepoPath}
                repoEditable={true}
                recentRepos={recentRepos}
                preset={draftPreset}
                onPresetChange={handlePresetChange}
                hitlEnabled={draftHitl}
                onHitlChange={handleHitlChange}
                isStreaming={isStreaming}
                disabled={waitingApproval}
                onSubmit={handleSubmit}
                onStop={() => activeSession && stopRun(activeSession.id)}
              />
            </div>
          </div>
        ) : (
          <>
            <div
              ref={containerRef}
              onScroll={handleScroll}
              className="editorial-scroll flex-1 overflow-y-auto px-6 pt-8 pb-6"
            >
              <div className="mx-auto w-full max-w-[760px] space-y-7">
                {messages.map((msg, idx) => {
                  const isLast = idx === messages.length - 1;
                  return (
                    <MessageItem
                      key={msg.id}
                      message={msg}
                      liveStatus={isLast && isStreaming ? liveStatus : undefined}
                      isBusy={isStreaming}
                      onHitlDecision={(messageId, approved, reason) =>
                        activeSession &&
                        resumeInterrupt(activeSession.id, messageId, approved, reason)
                      }
                    />
                  );
                })}
              </div>
            </div>

            {!autoScrollEnabled && (
              <div className="pointer-events-none absolute right-0 bottom-36 left-0 flex justify-center">
                <button
                  type="button"
                  onClick={() => scrollToBottom("smooth")}
                  title="Scroll to bottom"
                  className="pointer-events-auto flex h-8 w-8 items-center justify-center rounded-full border border-[#E5E5E3] bg-white text-[#71717A] transition-colors hover:border-[#C7C7C3] hover:text-[#18181B]"
                >
                  <ArrowDown className="h-4 w-4" />
                </button>
              </div>
            )}

            <div className="bg-white px-6 pt-2 pb-5">
              <div className="mx-auto w-full max-w-[760px]">
                <Composer
                  task={draftTask}
                  onTaskChange={setDraftTask}
                  repoPath={draftRepoPath}
                  onRepoPathChange={setDraftRepoPath}
                  repoEditable={false}
                  recentRepos={recentRepos}
                  preset={draftPreset}
                  onPresetChange={handlePresetChange}
                  hitlEnabled={draftHitl}
                  onHitlChange={handleHitlChange}
                  isStreaming={isStreaming}
                  disabled={waitingApproval}
                  onSubmit={handleSubmit}
                  onStop={() => activeSession && stopRun(activeSession.id)}
                />
              </div>
            </div>
          </>
        )}
      </main>
    </div>
  );
}

export default App;
