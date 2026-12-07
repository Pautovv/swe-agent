import { memo } from "react";
import type { ChatMessage } from "../types";
import { ActivityBlock } from "./ActivityBlock";
import { HitlCard } from "./HitlCard";
import { MarkdownRenderer } from "./MarkdownRenderer";

interface MessageItemProps {
  message: ChatMessage;
  liveStatus?: string;
  isBusy?: boolean;
  onHitlDecision: (messageId: string, approved: boolean, reason?: string) => void;
}

function formatTokenCount(tokens: number): string {
  if (tokens >= 1000) {
    return `${(tokens / 1000).toFixed(1)}k tokens`;
  }
  return `${tokens} tokens`;
}

export const MessageItem = memo(function MessageItem({
  message,
  liveStatus,
  isBusy = false,
  onHitlDecision,
}: MessageItemProps) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-2xl bg-[#F4F4F2] px-4 py-2.5 text-[15px] leading-relaxed text-[#18181B]">
          <p className="whitespace-pre-wrap break-words">{message.content}</p>
        </div>
      </div>
    );
  }

  const telemetry = message.telemetry;
  const cachedPct = telemetry ? Math.round(telemetry.cache_hit_rate * 100) : 0;

  return (
    <div className="w-full">
      <ActivityBlock
        activity={message.activity}
        status={message.status}
        liveStatus={liveStatus}
        telemetry={telemetry}
      />

      {message.status === "waiting_approval" && message.pending_interrupt && (
        <HitlCard
          interrupt={message.pending_interrupt}
          disabled={isBusy}
          onDecision={(approved, reason) => onHitlDecision(message.id, approved, reason)}
        />
      )}

      {message.content && <MarkdownRenderer content={message.content} />}

      {message.status === "error" && message.error && (
        <div className="mt-2 rounded-lg border border-[#FECDCA] bg-[#FEF3F2] px-3 py-2 text-[13px] text-[#B42318]">
          {message.error}
        </div>
      )}

      {telemetry && message.status === "done" && (
        <div className="mt-2.5 font-mono text-[11.5px] text-[#A1A1AA]">
          {telemetry.steps} {telemetry.steps === 1 ? "step" : "steps"} ·{" "}
          {formatTokenCount(telemetry.total_tokens)} · {cachedPct}% cached
        </div>
      )}
    </div>
  );
});
