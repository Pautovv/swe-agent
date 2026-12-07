import { FileDiff, ShieldAlert, Terminal } from "lucide-react";
import { useState } from "react";
import type { HitlInterrupt } from "../types";

interface HitlCardProps {
  interrupt: HitlInterrupt;
  disabled?: boolean;
  onDecision: (approved: boolean, reason?: string) => void;
}

export function HitlCard({ interrupt, disabled = false, onDecision }: HitlCardProps) {
  const [reason, setReason] = useState("");
  const [showReason, setShowReason] = useState(false);

  return (
    <div className="my-3 rounded-xl border border-[#E5E5E3] bg-[#F7F7F6] p-4">
      <div className="flex items-center gap-2 text-[13px] font-medium text-[#18181B]">
        <ShieldAlert className="h-4 w-4 text-[#18181B]" />
        <span>Approval required</span>
      </div>
      {interrupt.message && (
        <p className="mt-1 text-[13px] text-[#71717A]">{interrupt.message}</p>
      )}

      <div className="mt-3 space-y-2.5">
        {interrupt.actions.map((action, idx) => {
          const toolName = action.tool ?? "action";
          const args = action.arguments ?? {};
          const isPatch = toolName === "apply_search_replace";
          const isBash = toolName === "run_bash";

          return (
            <div
              key={action.tool_call_id ?? idx}
              className="rounded-lg border border-[#E5E5E7] bg-white p-3"
            >
              <div className="mb-2 flex items-center gap-2 font-mono text-xs font-medium text-[#111113]">
                {isPatch ? (
                  <FileDiff className="h-3.5 w-3.5 text-[#6E6E77]" />
                ) : (
                  <Terminal className="h-3.5 w-3.5 text-[#6E6E77]" />
                )}
                <span>{toolName}</span>
                {isPatch && typeof args.path === "string" && (
                  <span className="font-normal text-[#6E6E77]">{args.path}</span>
                )}
              </div>

              {isBash && typeof args.command === "string" ? (
                <pre className="overflow-x-auto whitespace-pre-wrap rounded bg-[#F7F7F8] px-2.5 py-2 font-mono text-xs text-[#111113]">
                  $ {args.command}
                </pre>
              ) : isPatch &&
                typeof args.search_block === "string" &&
                typeof args.replace_block === "string" ? (
                <div className="space-y-1.5 font-mono text-xs">
                  <pre className="overflow-x-auto whitespace-pre-wrap rounded bg-[#FEF3F2] px-2.5 py-1.5 text-[#912018]">
                    {args.search_block
                      .split("\n")
                      .map((l) => `- ${l}`)
                      .join("\n")}
                  </pre>
                  <pre className="overflow-x-auto whitespace-pre-wrap rounded bg-[#ECFDF3] px-2.5 py-1.5 text-[#067647]">
                    {args.replace_block
                      .split("\n")
                      .map((l) => `+ ${l}`)
                      .join("\n")}
                  </pre>
                </div>
              ) : (
                <pre className="overflow-x-auto whitespace-pre-wrap rounded bg-[#F7F7F8] px-2.5 py-2 font-mono text-xs text-[#3F3F46]">
                  {JSON.stringify(action.arguments ?? action.details ?? action, null, 2)}
                </pre>
              )}
            </div>
          );
        })}
      </div>

      {showReason && (
        <div className="mt-3">
          <input
            type="text"
            spellCheck={false}
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            placeholder="Optional rejection reason sent to the agent..."
            disabled={disabled}
            className="w-full rounded-lg border border-[#E5E5E3] bg-white px-3 py-1.5 text-[13px] text-[#18181B] placeholder:text-[#A1A1AA] focus:border-[#18181B] focus:outline-none"
          />
        </div>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={disabled}
          onClick={() => onDecision(true)}
          className="rounded-lg bg-[#111113] px-3.5 py-1.5 text-[13px] font-medium text-white transition-colors hover:bg-[#27272B] disabled:opacity-50"
        >
          Approve
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={() => onDecision(false, reason)}
          className="rounded-lg border border-[#E5E5E7] bg-white px-3.5 py-1.5 text-[13px] font-medium text-[#111113] transition-colors hover:bg-[#EFEFF2] disabled:opacity-50"
        >
          Reject
        </button>
        {!showReason && (
          <button
            type="button"
            disabled={disabled}
            onClick={() => setShowReason(true)}
            className="ml-auto text-xs text-[#6E6E77] hover:text-[#111113]"
          >
            Add rejection note
          </button>
        )}
      </div>
    </div>
  );
}
