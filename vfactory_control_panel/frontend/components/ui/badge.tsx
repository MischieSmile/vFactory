import { cn } from "@/lib/utils";
import type { JobStatus, ReviewVerdict } from "@/lib/types";
import { CheckCircle, Loader2, XCircle, Clock, Ban, Circle, AlarmClockOff } from "lucide-react";

const JOB_STATUS_CONFIG: Record<string, { style: string; icon?: React.ComponentType<{ className?: string }> }> = {
  queued:    { style: "border-zinc-600/40 bg-zinc-800/50 text-zinc-300", icon: Clock },
  running:   { style: "border-blue-500/40 bg-blue-950/50 text-blue-300", icon: Loader2 },
  finished:  { style: "border-emerald-500/40 bg-emerald-950/50 text-emerald-300", icon: CheckCircle },
  failed:    { style: "border-red-500/40 bg-red-950/50 text-red-300", icon: XCircle },
  cancelled: { style: "border-amber-500/40 bg-amber-950/50 text-amber-300", icon: Ban },
  // Timeout: distinct from cancelled (user action) and failed (process
  // crash) — the runner killed the process because it exceeded its
  // configured timeout. Orange to distinguish from amber "cancelled".
  timeout:   { style: "border-orange-500/40 bg-orange-950/50 text-orange-300", icon: AlarmClockOff },
};

const REVIEW_STYLES: Record<string, string> = {
  promote:      "border-emerald-500/40 bg-emerald-950/50 text-emerald-300",
  keep_testing: "border-blue-500/40 bg-blue-950/50 text-blue-300",
  reject:       "border-red-500/40 bg-red-950/50 text-red-300",
  blocked:      "border-amber-500/40 bg-amber-950/50 text-amber-300",
  pending:      "border-zinc-600/40 bg-zinc-800/50 text-zinc-400",
};

/* Pipeline states simplified to 4 semantic colors */
const PIPELINE_STATE_STYLES: Record<string, string> = {
  created:                "border-zinc-600/40 bg-zinc-800/50 text-zinc-400",
  refs_ingested:          "border-blue-500/40 bg-blue-950/50 text-blue-300",
  master_discovery_done:  "border-blue-500/40 bg-blue-950/50 text-blue-300",
  master_selected:        "border-violet-500/40 bg-violet-950/50 text-violet-300",
  identity_pack_partial:  "border-violet-500/40 bg-violet-950/50 text-violet-300",
  identity_pack_complete: "border-violet-500/40 bg-violet-950/50 text-violet-300",
  dataset_expanded:       "border-amber-500/40 bg-amber-950/50 text-amber-300",
  scored:                 "border-amber-500/40 bg-amber-950/50 text-amber-300",
  reviewed:               "border-emerald-500/40 bg-emerald-950/50 text-emerald-300",
  exported:               "border-emerald-500/40 bg-emerald-950/50 text-emerald-300",
  validated:              "border-emerald-500/40 bg-emerald-950/50 text-emerald-300",
};

interface BadgeProps {
  children: React.ReactNode;
  variant?: "job" | "review" | "pipeline" | "default";
  className?: string;
}

export function Badge({ children, variant = "default", className }: BadgeProps) {
  const base = "inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium";
  const style =
    variant === "default"
      ? "border-zinc-600/40 bg-zinc-800/50 text-zinc-300"
      : "";
  return (
    <span className={cn(base, style, className)}>
      {children}
    </span>
  );
}

export function JobStatusBadge({ status }: { status: string }) {
  const config = JOB_STATUS_CONFIG[status] ?? { style: "border-zinc-600/40 bg-zinc-800/50 text-zinc-400" };
  const Icon = config.icon;
  return (
    <span className={cn(
      "inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-medium",
      config.style
    )}>
      {Icon && (
        <Icon className={cn("h-3 w-3 shrink-0", status === "running" && "animate-spin")} />
      )}
      {status}
    </span>
  );
}

export function ReviewBadge({ verdict }: { verdict: string }) {
  const style = REVIEW_STYLES[verdict] ?? "border-zinc-600/40 bg-zinc-800/50 text-zinc-400";
  return (
    <span className={cn(
      "inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium",
      style
    )}>
      {verdict.replace("_", " ")}
    </span>
  );
}

export function PipelineStateBadge({ state }: { state: string | null | undefined }) {
  if (!state) return <span className="text-muted-foreground/50 text-xs">—</span>;
  const style = PIPELINE_STATE_STYLES[state] ?? "border-zinc-600/40 bg-zinc-800/50 text-zinc-400";
  return (
    <span className={cn(
      "inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-medium",
      style
    )}>
      <Circle className="h-1.5 w-1.5 fill-current" />
      {state.replace(/_/g, " ")}
    </span>
  );
}
