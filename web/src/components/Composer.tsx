import {
  ArrowUp,
  Check,
  ChevronDown,
  Folder,
  FolderOpen,
  Layers,
  Loader2,
  Plus,
  Shield,
  Square,
  X,
  Zap,
} from "lucide-react";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { pickFolder } from "../lib/api";
import type { Preset } from "../types";

interface ComposerProps {
  task: string;
  onTaskChange: (value: string) => void;
  repoPath: string;
  onRepoPathChange: (value: string) => void;
  repoEditable: boolean;
  recentRepos: string[];
  preset: Preset;
  onPresetChange: (preset: Preset) => void;
  hitlEnabled: boolean;
  onHitlChange: (enabled: boolean) => void;
  isStreaming: boolean;
  disabled?: boolean;
  onSubmit: () => void;
  onStop: () => void;
}

type OpenPopover = "folder" | "preset" | "approval" | null;

const PRESET_OPTIONS: { value: Preset; label: string; description: string }[] = [
  {
    value: "full",
    label: "Full",
    description: "Sub-agents, AST map, compaction & verifier",
  },
  {
    value: "context_eng",
    label: "Context Eng",
    description: "AST map, compaction & MCP",
  },
  {
    value: "baseline",
    label: "Baseline",
    description: "Single-loop ReAct without context layer",
  },
];

function repoBasename(repoPath: string): string {
  const cleaned = repoPath.replace(/\/+$/, "");
  if (!cleaned) return "";
  const parts = cleaned.split("/");
  return parts[parts.length - 1] || cleaned;
}

export function Composer({
  task,
  onTaskChange,
  repoPath,
  onRepoPathChange,
  repoEditable,
  recentRepos,
  preset,
  onPresetChange,
  hitlEnabled,
  onHitlChange,
  isStreaming,
  disabled = false,
  onSubmit,
  onStop,
}: ComposerProps) {
  const [openPopover, setOpenPopover] = useState<OpenPopover>(null);
  const [pickingFolder, setPickingFolder] = useState(false);
  const [manualPath, setManualPath] = useState(repoPath);
  const controlsRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setManualPath(repoPath);
  }, [repoPath]);

  useEffect(() => {
    if (!openPopover) return;
    const handleOutside = (e: MouseEvent) => {
      if (controlsRef.current && !controlsRef.current.contains(e.target as Node)) {
        setOpenPopover(null);
      }
    };
    const handleKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") setOpenPopover(null);
    };
    document.addEventListener("mousedown", handleOutside);
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      document.removeEventListener("keydown", handleKey);
    };
  }, [openPopover]);

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!isStreaming && !disabled && task.trim()) {
        onSubmit();
      }
    }
  };

  const handleNativePickFolder = async () => {
    setPickingFolder(true);
    try {
      const res = await pickFolder();
      if (res.path) {
        onRepoPathChange(res.path);
        setManualPath(res.path);
        setOpenPopover(null);
      }
    } catch {
      // keep popover open for manual fallback
    } finally {
      setPickingFolder(false);
    }
  };

  const currentPreset = PRESET_OPTIONS.find((p) => p.value === preset) ?? PRESET_OPTIONS[0];
  const shortRepo = repoBasename(repoPath);

  return (
    <div className="rounded-2xl border border-[#E5E5E3] bg-white px-4 pt-3.5 pb-2.5 transition-colors focus-within:border-[#C7C7C3]">
      <textarea
        rows={2}
        spellCheck={false}
        value={task}
        onChange={(e) => onTaskChange(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="Ask swe-agent to inspect, fix, or refactor..."
        disabled={disabled && !isStreaming}
        className="editorial-scroll max-h-44 w-full resize-none bg-transparent text-[15px] leading-relaxed text-[#18181B] placeholder:text-[#A1A1AA] focus:outline-none"
      />

      <div
        ref={controlsRef}
        className="mt-2.5 flex items-center justify-between gap-2 pt-1.5"
      >
        <div className="flex flex-wrap items-center gap-1.5">
          {/* Folder attachment button / chip */}
          <div className="relative">
            {shortRepo ? (
              <div className="inline-flex items-center rounded-full border border-[#E5E5E3] bg-[#F7F7F6] text-[12px] text-[#18181B] transition-colors hover:bg-[#EFEFEC]">
                <button
                  type="button"
                  disabled={!repoEditable || isStreaming}
                  onClick={() =>
                    repoEditable &&
                    setOpenPopover((p) => (p === "folder" ? null : "folder"))
                  }
                  title={repoPath}
                  className="inline-flex items-center gap-1.5 py-1 pr-1.5 pl-2.5 disabled:cursor-default"
                >
                  <Folder className="h-3.5 w-3.5 shrink-0 text-[#71717A]" />
                  <span className="max-w-[160px] truncate font-mono text-[12px]">
                    {shortRepo}
                  </span>
                </button>
                {repoEditable && !isStreaming && (
                  <button
                    type="button"
                    onClick={() => onRepoPathChange("")}
                    title="Remove folder"
                    className="mr-1 flex h-4 w-4 items-center justify-center rounded-full text-[#71717A] transition-colors hover:bg-[#E0E0DC] hover:text-[#18181B]"
                  >
                    <X className="h-3 w-3" />
                  </button>
                )}
              </div>
            ) : (
              <button
                type="button"
                disabled={!repoEditable || isStreaming}
                onClick={() => setOpenPopover((p) => (p === "folder" ? null : "folder"))}
                title="Attach repository folder"
                className="flex h-7 w-7 items-center justify-center rounded-full border border-[#E5E5E3] bg-white text-[#71717A] transition-colors hover:bg-[#F7F7F6] hover:text-[#18181B] disabled:opacity-50"
              >
                <Plus className="h-4 w-4" />
              </button>
            )}

            {openPopover === "folder" && (
              <div className="absolute bottom-full left-0 z-50 mb-2 w-[340px] rounded-xl border border-zinc-200 bg-white p-2 shadow-lg">
                <button
                  type="button"
                  disabled={pickingFolder}
                  onClick={handleNativePickFolder}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-[13px] font-medium text-[#18181B] transition-colors hover:bg-[#F7F7F6] disabled:opacity-60"
                >
                  {pickingFolder ? (
                    <Loader2 className="h-4 w-4 animate-spin text-[#71717A]" />
                  ) : (
                    <FolderOpen className="h-4 w-4 text-[#71717A]" />
                  )}
                  <span>Select folder...</span>
                </button>

                {recentRepos.length > 0 && (
                  <div className="mt-1.5 border-t border-zinc-100 pt-1.5">
                    <div className="px-2.5 pb-1 text-[11px] font-medium text-[#A1A1AA]">
                      Recent repositories
                    </div>
                    <div className="max-h-36 space-y-0.5 overflow-y-auto">
                      {recentRepos.map((rp) => {
                        const selected = rp === repoPath;
                        return (
                          <button
                            key={rp}
                            type="button"
                            onClick={() => {
                              onRepoPathChange(rp);
                              setOpenPopover(null);
                            }}
                            className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition-colors hover:bg-[#F7F7F6]"
                          >
                            <div className="min-w-0 flex-1">
                              <div className="truncate font-mono text-[12px] font-medium text-[#18181B]">
                                {repoBasename(rp)}
                              </div>
                              <div className="truncate font-mono text-[11px] text-[#71717A]">
                                {rp}
                              </div>
                            </div>
                            {selected && (
                              <Check className="h-3.5 w-3.5 shrink-0 text-[#18181B]" />
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="mt-1.5 border-t border-zinc-100 pt-2">
                  <input
                    type="text"
                    spellCheck={false}
                    value={manualPath}
                    onChange={(e) => {
                      setManualPath(e.target.value);
                      onRepoPathChange(e.target.value);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        onRepoPathChange(manualPath.trim());
                        setOpenPopover(null);
                      }
                    }}
                    placeholder="/path/to/local/repository"
                    className="w-full rounded-lg border border-zinc-200 bg-[#F7F7F6] px-2.5 py-1.5 font-mono text-[12px] text-[#18181B] placeholder:text-[#A1A1AA] focus:border-[#18181B] focus:bg-white focus:outline-none"
                  />
                </div>
              </div>
            )}
          </div>

          {/* Preset selector popover */}
          <div className="relative">
            <button
              type="button"
              disabled={isStreaming}
              onClick={() => setOpenPopover((p) => (p === "preset" ? null : "preset"))}
              className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[12.5px] font-medium text-[#71717A] transition-colors hover:bg-[#F7F7F6] hover:text-[#18181B] disabled:opacity-50"
            >
              <Layers className="h-3.5 w-3.5" />
              <span>{currentPreset.label}</span>
              <ChevronDown className="h-3 w-3 opacity-70" />
            </button>

            {openPopover === "preset" && (
              <div className="absolute bottom-full left-0 z-50 mb-2 w-[285px] rounded-xl border border-zinc-200 bg-white p-1.5 shadow-lg">
                {PRESET_OPTIONS.map((opt) => {
                  const active = opt.value === preset;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => {
                        onPresetChange(opt.value);
                        setOpenPopover(null);
                      }}
                      className="flex w-full items-start justify-between gap-2 rounded-lg px-2.5 py-2 text-left transition-colors hover:bg-[#F7F7F6]"
                    >
                      <div className="min-w-0">
                        <div className="text-[13px] font-medium text-[#18181B]">
                          {opt.label}
                        </div>
                        <div className="mt-0.5 text-[11.5px] leading-snug text-[#71717A]">
                          {opt.description}
                        </div>
                      </div>
                      {active && (
                        <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#18181B]" />
                      )}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Approval mode popover (Ask / Auto) */}
          <div className="relative">
            <button
              type="button"
              disabled={isStreaming}
              onClick={() => setOpenPopover((p) => (p === "approval" ? null : "approval"))}
              className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[12.5px] font-medium text-[#71717A] transition-colors hover:bg-[#F7F7F6] hover:text-[#18181B] disabled:opacity-50"
            >
              {hitlEnabled ? (
                <Shield className="h-3.5 w-3.5" />
              ) : (
                <Zap className="h-3.5 w-3.5" />
              )}
              <span>{hitlEnabled ? "Ask" : "Auto"}</span>
              <ChevronDown className="h-3 w-3 opacity-70" />
            </button>

            {openPopover === "approval" && (
              <div className="absolute bottom-full left-0 z-50 mb-2 w-[260px] rounded-xl border border-zinc-200 bg-white p-1.5 shadow-lg">
                <button
                  type="button"
                  onClick={() => {
                    onHitlChange(true);
                    setOpenPopover(null);
                  }}
                  className="flex w-full items-start justify-between gap-2 rounded-lg px-2.5 py-2 text-left transition-colors hover:bg-[#F7F7F6]"
                >
                  <div className="flex items-start gap-2">
                    <Shield className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#71717A]" />
                    <div>
                      <div className="text-[13px] font-medium text-[#18181B]">Ask</div>
                      <div className="mt-0.5 text-[11.5px] leading-snug text-[#71717A]">
                        Confirm edits &amp; bash commands
                      </div>
                    </div>
                  </div>
                  {hitlEnabled && (
                    <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#18181B]" />
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => {
                    onHitlChange(false);
                    setOpenPopover(null);
                  }}
                  className="flex w-full items-start justify-between gap-2 rounded-lg px-2.5 py-2 text-left transition-colors hover:bg-[#F7F7F6]"
                >
                  <div className="flex items-start gap-2">
                    <Zap className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#71717A]" />
                    <div>
                      <div className="text-[13px] font-medium text-[#18181B]">Auto</div>
                      <div className="mt-0.5 text-[11.5px] leading-snug text-[#71717A]">
                        Autonomous execution without prompts
                      </div>
                    </div>
                  </div>
                  {!hitlEnabled && (
                    <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#18181B]" />
                  )}
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Send / Stop button */}
        <div className="flex items-center">
          {isStreaming ? (
            <button
              type="button"
              onClick={onStop}
              title="Stop run"
              className="flex h-8 w-8 items-center justify-center rounded-full bg-[#18181B] text-white transition-colors hover:bg-[#27272A]"
            >
              <Square className="h-3 w-3 fill-current" />
            </button>
          ) : (
            <button
              type="button"
              onClick={onSubmit}
              disabled={disabled || !task.trim()}
              title="Send"
              className="flex h-8 w-8 items-center justify-center rounded-full bg-[#18181B] text-white transition-colors hover:bg-[#27272A] disabled:bg-[#E5E5E3] disabled:text-[#A1A1AA]"
            >
              <ArrowUp className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
