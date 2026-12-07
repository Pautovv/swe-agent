import {
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  FileDiff,
  FileText,
  FolderTree,
  Loader2,
  Plug,
  Terminal,
  Wrench,
} from "lucide-react";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import type {
  ActivityItem,
  MessageStatus,
  SubagentActivity,
  Telemetry,
  ToolActivity,
} from "../types";
import { ExplorerIcon, VerifierIcon } from "./Icons";

interface ActivityBlockProps {
  activity: ActivityItem[];
  status: MessageStatus;
  liveStatus?: string;
  telemetry?: Telemetry | null;
}

function formatDuration(ms?: number): string {
  if (!ms || ms <= 0) return "<1s";
  const secs = Math.round(ms / 1000);
  if (secs < 60) return `${Math.max(secs, 1)}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
}

function summarizeToolArg(name: string, args: Record<string, unknown>): string {
  if (name === "run_bash") {
    const cmd = typeof args.command === "string" ? args.command : "";
    return cmd.length > 72 ? `${cmd.slice(0, 69)}...` : cmd;
  }
  if (name === "smart_read_file" || name === "apply_search_replace") {
    const path = typeof args.path === "string" ? args.path : "";
    if (name === "smart_read_file" && args.start_line && args.end_line) {
      return `${path}:${args.start_line}-${args.end_line}`;
    }
    return path;
  }
  if (name === "ast_repo_map") {
    return typeof args.path === "string" ? args.path : ".";
  }
  if (name === "activate_mcp_server") {
    return typeof args.server_name === "string" ? args.server_name : "";
  }
  if (name === "call_mcp_tool") {
    const srv = typeof args.server_name === "string" ? args.server_name : "";
    const tool = typeof args.tool_name === "string" ? args.tool_name : "";
    return srv && tool ? `${srv}.${tool}` : tool || srv;
  }
  const serialized = JSON.stringify(args);
  if (!serialized || serialized === "{}") return "";
  return serialized.length > 64 ? `${serialized.slice(0, 61)}...` : serialized;
}

function ToolIcon({ name }: { name: string }) {
  const cls = "h-3.5 w-3.5 shrink-0 text-[#71717A]";
  if (name === "ast_repo_map") return <FolderTree className={cls} />;
  if (name === "smart_read_file") return <FileText className={cls} />;
  if (name === "apply_search_replace") return <FileDiff className={cls} />;
  if (name === "run_bash") return <Terminal className={cls} />;
  if (name === "activate_mcp_server" || name === "call_mcp_tool") {
    return <Plug className={cls} />;
  }
  if (name === "finish_task") return <CheckCircle2 className={cls} />;
  return <Wrench className={cls} />;
}

function SubagentRoleIcon({ role }: { role: "explorer" | "verifier" }) {
  return role === "explorer" ? (
    <ExplorerIcon size={16} className="shrink-0" />
  ) : (
    <VerifierIcon size={16} className="shrink-0" />
  );
}

function subagentStatusText(item: SubagentActivity): string {
  if (item.role === "explorer") {
    return item.status === "running"
      ? "Explorer начал работу"
      : "Explorer завершил исследование";
  }
  return item.status === "running"
    ? "Verifier начал работу"
    : "Verifier завершил проверку";
}

function formatGroupTitle(items: SubagentActivity[]): string {
  const uniqueRoles = Array.from(
    new Set(items.map((i) => (i.role === "explorer" ? "Explorer" : "Verifier"))),
  );
  const roleNames =
    uniqueRoles.length === 1
      ? uniqueRoles[0]
      : `${uniqueRoles.slice(0, -1).join(", ")} и ${uniqueRoles[uniqueRoles.length - 1]}`;
  const anyRunning = items.some((i) => i.status === "running");
  if (items.length === 1) {
    return subagentStatusText(items[0]);
  }
  return anyRunning ? `${roleNames} начали работу` : `${roleNames} завершили работу`;
}

const SubagentGroupRow = memo(function SubagentGroupRow({
  items,
}: {
  items: SubagentActivity[];
}) {
  const anyRunning = items.some((i) => i.status === "running");
  const [expanded, setExpanded] = useState<boolean>(anyRunning && items.length > 1);

  const isSingle = items.length === 1;
  const single = items[0];
  const hasExpandable =
    !isSingle || Boolean(single.summary) || Boolean(single.task_description);

  const title = formatGroupTitle(items);

  return (
    <div className="mb-1.5">
      <button
        type="button"
        onClick={() => hasExpandable && setExpanded((v) => !v)}
        className={`inline-flex items-center gap-2 py-0.5 text-[13.5px] transition-colors ${
          anyRunning ? "text-[#18181B]" : "text-[#71717A] hover:text-[#18181B]"
        } ${hasExpandable ? "cursor-pointer" : "cursor-default"}`}
      >
        <span className="inline-flex items-center gap-1">
          {items.map((item) => (
            <SubagentRoleIcon key={item.id} role={item.role} />
          ))}
        </span>
        <span className={anyRunning ? "shimmer-text font-medium" : "font-normal"}>
          {title}
        </span>
        {isSingle &&
          single.role === "verifier" &&
          single.status === "done" &&
          single.verification_passed !== undefined &&
          single.verification_passed !== null && (
            <span
              className={`font-mono text-[11px] ${
                single.verification_passed ? "text-[#067647]" : "text-[#B42318]"
              }`}
            >
              {single.verification_passed ? "pass" : "fail"}
            </span>
          )}
        {hasExpandable &&
          (expanded ? (
            <ChevronDown className="h-3.5 w-3.5 text-[#A1A1AA]" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-[#A1A1AA]" />
          ))}
      </button>

      {expanded && hasExpandable && (
        <div className="mt-1.5 ml-2 space-y-2 border-l border-zinc-200 pl-4">
          {isSingle ? (
            <div className="space-y-1.5 text-[12.5px]">
              {single.task_description && (
                <p className="leading-snug text-[#71717A]">{single.task_description}</p>
              )}
              {single.summary && (
                <pre className="editorial-scroll max-h-48 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-[#F7F7F6] p-2.5 font-mono text-[11.5px] leading-relaxed text-[#3F3F46]">
                  {single.summary}
                </pre>
              )}
            </div>
          ) : (
            items.map((item) => (
              <div key={item.id} className="space-y-1 text-[12.5px]">
                <div className="flex items-center gap-2">
                  <SubagentRoleIcon role={item.role} />
                  <span
                    className={
                      item.status === "running"
                        ? "shimmer-text font-medium"
                        : "font-medium text-[#18181B]"
                    }
                  >
                    {subagentStatusText(item)}
                  </span>
                  {item.role === "verifier" &&
                    item.status === "done" &&
                    item.verification_passed !== undefined &&
                    item.verification_passed !== null && (
                      <span
                        className={`font-mono text-[11px] ${
                          item.verification_passed ? "text-[#067647]" : "text-[#B42318]"
                        }`}
                      >
                        {item.verification_passed ? "pass" : "fail"}
                      </span>
                    )}
                  {item.status === "done" && item.duration_ms !== undefined && (
                    <span className="font-mono text-[11px] text-[#A1A1AA]">
                      {formatDuration(item.duration_ms)}
                    </span>
                  )}
                </div>
                {item.task_description && (
                  <p className="pl-6 leading-snug text-[#71717A]">{item.task_description}</p>
                )}
                {item.summary && (
                  <div className="pl-6">
                    <pre className="editorial-scroll max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-[#F7F7F6] p-2 font-mono text-[11.5px] leading-relaxed text-[#3F3F46]">
                      {item.summary}
                    </pre>
                  </div>
                )}
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
});

const ToolRow = memo(function ToolRow({ item }: { item: ToolActivity }) {
  const [expanded, setExpanded] = useState(false);
  const argSummary = summarizeToolArg(item.name, item.arguments);
  const isPatch = item.name === "apply_search_replace";
  const hasDetails = Boolean(item.output) || isPatch;

  return (
    <div className="py-0.5">
      <button
        type="button"
        onClick={() => hasDetails && setExpanded((v) => !v)}
        className={`flex w-full items-center gap-2 rounded-md px-1.5 py-1 text-left text-[12.5px] transition-colors ${
          hasDetails ? "hover:bg-[#F7F7F6]" : "cursor-default"
        }`}
      >
        <ToolIcon name={item.name} />
        <span className="font-mono font-medium text-[#18181B]">{item.name}</span>
        {argSummary && (
          <span className="min-w-0 flex-1 truncate font-mono text-[11.5px] text-[#71717A]">
            {argSummary}
          </span>
        )}
        <span className="ml-auto flex shrink-0 items-center gap-1.5 font-mono text-[11px] text-[#A1A1AA]">
          {item.status === "running" && (
            <Loader2 className="h-3 w-3 animate-spin text-[#71717A]" />
          )}
          {item.status === "rejected" && (
            <span className="text-[#B42318]">rejected</span>
          )}
          {item.status === "done" && item.duration_ms !== undefined && (
            <span>{Math.round(item.duration_ms)}ms</span>
          )}
          {hasDetails &&
            (expanded ? (
              <ChevronDown className="h-3 w-3" />
            ) : (
              <ChevronRight className="h-3 w-3" />
            ))}
        </span>
      </button>

      {expanded && hasDetails && (
        <div className="mt-1 ml-5 rounded-lg bg-[#F7F7F6] p-2.5">
          {isPatch &&
            typeof item.arguments.search_block === "string" &&
            typeof item.arguments.replace_block === "string" && (
              <div className="mb-2 space-y-1 font-mono text-[11px]">
                <div className="text-[#71717A]">
                  {String(item.arguments.path ?? "")}
                </div>
                <pre className="overflow-x-auto whitespace-pre-wrap rounded bg-[#FEF3F2] px-2 py-1 text-[#912018]">
                  {item.arguments.search_block
                    .split("\n")
                    .map((l) => `- ${l}`)
                    .join("\n")}
                </pre>
                <pre className="overflow-x-auto whitespace-pre-wrap rounded bg-[#ECFDF3] px-2 py-1 text-[#067647]">
                  {item.arguments.replace_block
                    .split("\n")
                    .map((l) => `+ ${l}`)
                    .join("\n")}
                </pre>
              </div>
            )}
          {item.output && (
            <pre className="editorial-scroll max-h-52 overflow-auto whitespace-pre-wrap break-words font-mono text-[11.5px] leading-relaxed text-[#3F3F46]">
              {item.output}
            </pre>
          )}
        </div>
      )}
    </div>
  );
});

export const ActivityBlock = memo(function ActivityBlock({
  activity,
  status,
  liveStatus,
  telemetry,
}: ActivityBlockProps) {
  const isRunning = status === "streaming";
  const [userExpanded, setUserExpanded] = useState<boolean | null>(null);
  const timelineRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!isRunning) {
      setUserExpanded(false);
    } else {
      setUserExpanded(true);
    }
  }, [isRunning]);

  const isOpen = userExpanded ?? isRunning;

  const { subagentGroups, timelineItems } = useMemo(() => {
    const groupsMap = new Map<string, SubagentActivity[]>();
    const groupOrder: string[] = [];
    const rest: ActivityItem[] = [];

    for (const item of activity) {
      if (item.type === "subagent") {
        const key =
          typeof item.step === "number" && item.step > 0
            ? `step-${item.step}`
            : `single-${item.id}`;
        const existing = groupsMap.get(key);
        if (existing) {
          existing.push(item);
        } else {
          groupsMap.set(key, [item]);
          groupOrder.push(key);
        }
      } else {
        rest.push(item);
      }
    }

    return {
      subagentGroups: groupOrder.map((k) => ({ key: k, items: groupsMap.get(k)! })),
      timelineItems: rest,
    };
  }, [activity]);

  useEffect(() => {
    if (isRunning && isOpen && timelineRef.current) {
      timelineRef.current.scrollTop = timelineRef.current.scrollHeight;
    }
  }, [timelineItems, isRunning, isOpen]);

  const summaryLabel = useMemo(() => {
    if (isRunning) {
      const runningTool = [...timelineItems]
        .reverse()
        .find((i): i is ToolActivity => i.type === "tool" && i.status === "running");
      if (runningTool) {
        return `Думаю · ${runningTool.name}`;
      }
      if (liveStatus && liveStatus.startsWith("Думаю")) {
        return liveStatus;
      }
      return "Думаю";
    }
    const stepNumbers = activity
      .map((a) => a.step)
      .filter((s): s is number => typeof s === "number" && s > 0);
    const maxStep =
      telemetry?.steps ?? (stepNumbers.length > 0 ? Math.max(...stepNumbers) : activity.length);
    const totalMs =
      telemetry?.duration_ms ??
      activity.reduce(
        (acc, item) =>
          acc + (item.type === "tool" || item.type === "subagent" ? item.duration_ms ?? 0 : 0),
        0,
      );
    const stepText = maxStep === 1 ? "1 step" : `${maxStep} steps`;
    if (status === "waiting_approval") {
      return `Paused for approval · ${stepText}`;
    }
    if (status === "stopped") {
      return `Stopped · ${stepText}`;
    }
    return `Worked for ${formatDuration(totalMs)} · ${stepText}`;
  }, [activity, isRunning, liveStatus, status, telemetry, timelineItems]);

  if (!isRunning && activity.length === 0) {
    return null;
  }

  return (
    <div className="mb-3">
      {/* Grouped Sub-agents directly above reasoning */}
      {subagentGroups.length > 0 && (
        <div className="mb-1.5 space-y-1">
          {subagentGroups.map((grp) => (
            <SubagentGroupRow key={grp.key} items={grp.items} />
          ))}
        </div>
      )}

      {/* Reasoning & steps row */}
      <button
        type="button"
        onClick={() => setUserExpanded((prev) => !(prev ?? isRunning))}
        className="inline-flex items-center gap-1.5 py-0.5 text-[13.5px] text-[#71717A] transition-colors hover:text-[#18181B]"
      >
        <span className={isRunning ? "shimmer-text font-medium" : "font-normal"}>
          {summaryLabel}
        </span>
        {isOpen ? (
          <ChevronDown className="h-3.5 w-3.5 text-[#A1A1AA]" />
        ) : (
          <ChevronRight className="h-3.5 w-3.5 text-[#A1A1AA]" />
        )}
      </button>

      {isOpen && timelineItems.length > 0 && (
        <div
          ref={timelineRef}
          className="editorial-scroll mt-1.5 ml-2 max-h-[400px] overflow-y-auto border-l border-zinc-200 pl-4"
        >
          <div className="space-y-2 py-0.5">
            {timelineItems.map((item) => {
              if (item.type === "thinking") {
                return (
                  <div
                    key={item.id}
                    className="text-[12.5px] leading-relaxed text-[#71717A]"
                  >
                    <p className="whitespace-pre-wrap break-words">{item.text}</p>
                  </div>
                );
              }

              if (item.type === "todo") {
                return (
                  <div key={item.id} className="py-1">
                    <div className="mb-1 text-[11px] font-medium uppercase tracking-wider text-[#A1A1AA]">
                      Plan
                    </div>
                    <ul className="space-y-1">
                      {item.items.map((todo, idx) => (
                        <li
                          key={`${todo.content}-${idx}`}
                          className="flex items-start gap-2 text-[12.5px] leading-snug"
                        >
                          {todo.status === "done" ? (
                            <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#067647]" />
                          ) : todo.status === "in_progress" ? (
                            <Loader2 className="mt-0.5 h-3.5 w-3.5 shrink-0 animate-spin text-[#18181B]" />
                          ) : (
                            <Circle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#D4D4D8]" />
                          )}
                          <span
                            className={
                              todo.status === "done"
                                ? "text-[#71717A] line-through"
                                : "text-[#18181B]"
                            }
                          >
                            {todo.content}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                );
              }

              if (item.type === "tool") {
                return <ToolRow key={item.id} item={item} />;
              }

              if (item.type === "compaction") {
                return (
                  <div
                    key={item.id}
                    className="flex items-center gap-2 py-1 text-[11px] text-[#A1A1AA]"
                  >
                    <span className="h-px flex-1 bg-zinc-200" />
                    <span className="font-mono">
                      Context compacted (#{item.compaction_count})
                    </span>
                    <span className="h-px flex-1 bg-zinc-200" />
                  </div>
                );
              }

              return null;
            })}
          </div>
        </div>
      )}
    </div>
  );
});
