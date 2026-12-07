import { PanelLeftClose, PanelLeftOpen, SquarePen, Trash2 } from "lucide-react";
import { memo } from "react";
import type { SessionSummary } from "../types";
import { BrandIcon } from "./Icons";

interface SidebarProps {
  sessions: SessionSummary[];
  activeSessionId: string | null;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onNewChat: () => void;
  onSelectSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
}

function repoBasename(repoPath: string): string {
  const cleaned = repoPath.replace(/\/+$/, "");
  if (!cleaned) return "";
  const parts = cleaned.split("/");
  return parts[parts.length - 1] || cleaned;
}

export const Sidebar = memo(function Sidebar({
  sessions,
  activeSessionId,
  collapsed,
  onToggleCollapse,
  onNewChat,
  onSelectSession,
  onDeleteSession,
}: SidebarProps) {
  if (collapsed) {
    return (
      <div className="flex h-full w-12 shrink-0 flex-col items-center border-r border-[#E5E5E3] bg-[#F7F7F6] py-3">
        <button
          type="button"
          onClick={onToggleCollapse}
          title="Expand sidebar"
          className="flex h-8 w-8 items-center justify-center rounded-lg text-[#71717A] transition-colors hover:bg-[#ECECE9] hover:text-[#18181B]"
        >
          <PanelLeftOpen className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={onNewChat}
          title="New chat"
          className="mt-2 flex h-8 w-8 items-center justify-center rounded-lg text-[#71717A] transition-colors hover:bg-[#ECECE9] hover:text-[#18181B]"
        >
          <SquarePen className="h-4 w-4" />
        </button>
      </div>
    );
  }

  return (
    <aside className="flex h-full w-[260px] shrink-0 flex-col border-r border-[#E5E5E3] bg-[#F7F7F6]">
      <div className="flex items-center justify-between px-3.5 pt-3.5 pb-2">
        <div className="flex items-center gap-2">
          <BrandIcon size={20} />
          <span className="text-[14px] font-semibold tracking-tight text-[#18181B]">
            swe-agent
          </span>
        </div>
        <button
          type="button"
          onClick={onToggleCollapse}
          title="Collapse sidebar"
          className="flex h-7 w-7 items-center justify-center rounded-lg text-[#71717A] transition-colors hover:bg-[#ECECE9] hover:text-[#18181B]"
        >
          <PanelLeftClose className="h-4 w-4" />
        </button>
      </div>

      <div className="px-2 pb-2">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-[13.5px] font-medium text-[#18181B] transition-colors hover:bg-[#ECECE9]"
        >
          <SquarePen className="h-4 w-4 text-[#71717A]" />
          <span>New chat</span>
        </button>
      </div>

      <div className="editorial-scroll flex-1 overflow-y-auto px-2 py-1">
        {sessions.length === 0 ? (
          <div className="px-2.5 py-6 text-xs text-[#A1A1AA]">No sessions yet</div>
        ) : (
          <ul className="space-y-0.5">
            {sessions.map((s) => {
              const isActive = s.id === activeSessionId;
              const repoLabel = repoBasename(s.repo_path);
              return (
                <li key={s.id} className="group relative">
                  <button
                    type="button"
                    onClick={() => onSelectSession(s.id)}
                    className={`flex w-full flex-col rounded-lg px-2.5 py-2 pr-8 text-left transition-colors ${
                      isActive
                        ? "bg-[#EAEAE6] text-[#18181B]"
                        : "text-[#18181B] hover:bg-[#EFEFEC]"
                    }`}
                  >
                    <span className="truncate text-[13px] font-medium leading-snug">
                      {s.title}
                    </span>
                    {repoLabel && (
                      <span className="mt-0.5 truncate font-mono text-[11px] text-[#71717A]">
                        {repoLabel}
                      </span>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteSession(s.id);
                    }}
                    title="Delete session"
                    className="absolute top-1/2 right-1.5 flex h-6 w-6 -translate-y-1/2 items-center justify-center rounded-md text-[#A1A1AA] opacity-0 transition-opacity hover:bg-[#E0E0DC] hover:text-[#18181B] group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </aside>
  );
});
