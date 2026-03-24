"use client";

import { cn } from "@/lib/utils";
import { Search, Layers, Database, CheckCircle, Circle } from "lucide-react";
import Link from "next/link";

const STAGES = [
  {
    key: "stage1",
    label: "Discovery",
    description: "Master face candidates",
    icon: Search,
    href: "/stage1",
    completedStates: [
      "master_discovery_done",
      "master_selected",
      "identity_pack_complete",
      "dataset_expanded",
      "scored",
      "reviewed",
      "exported",
      "validated",
    ],
    activeStates: ["refs_ingested", "created"],
  },
  {
    key: "stage2",
    label: "Identity Pack",
    description: "Multi-angle references",
    icon: Layers,
    href: "/stage2",
    completedStates: [
      "identity_pack_complete",
      "dataset_expanded",
      "scored",
      "reviewed",
      "exported",
      "validated",
    ],
    activeStates: ["master_selected"],
  },
  {
    key: "stage3",
    label: "Expansion",
    description: "Training dataset",
    icon: Database,
    href: "/stage3",
    completedStates: ["dataset_expanded", "scored", "reviewed", "exported", "validated"],
    activeStates: ["identity_pack_complete"],
  },
] as const;

function getStageStatus(
  pipelineState: string | null | undefined,
  stage: (typeof STAGES)[number]
): "completed" | "active" | "pending" {
  if (!pipelineState) return "pending";
  if ((stage.completedStates as readonly string[]).includes(pipelineState)) return "completed";
  if ((stage.activeStates as readonly string[]).includes(pipelineState)) return "active";
  return "pending";
}

interface PipelineProgressProps {
  pipelineState: string | null | undefined;
  characterId?: string;
  compact?: boolean;
  className?: string;
}

export function PipelineProgress({
  pipelineState,
  characterId,
  compact = false,
  className,
}: PipelineProgressProps) {
  return (
    <div className={cn("flex items-center gap-1", className)}>
      {STAGES.map((stage, i) => {
        const status = getStageStatus(pipelineState, stage);
        const Icon = stage.icon;
        const href = characterId ? `${stage.href}?char=${characterId}` : stage.href;

        return (
          <div key={stage.key} className="flex items-center">
            {/* Stage node */}
            <Link
              href={href}
              className={cn(
                "group relative flex items-center gap-2 rounded-lg border px-3 py-2 transition-all",
                status === "completed" &&
                  "border-emerald-700/50 bg-emerald-950/30 hover:bg-emerald-950/50",
                status === "active" &&
                  "border-primary/50 bg-primary/10 hover:bg-primary/15 ring-1 ring-primary/20",
                status === "pending" &&
                  "border-border/50 bg-card/50 hover:bg-card opacity-50 hover:opacity-70"
              )}
            >
              {status === "completed" ? (
                <CheckCircle className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
              ) : status === "active" ? (
                <Icon className="h-3.5 w-3.5 shrink-0 text-primary animate-pulse-subtle" />
              ) : (
                <Circle className="h-3.5 w-3.5 shrink-0 text-muted-foreground/50" />
              )}
              {!compact && (
                <div className="min-w-0">
                  <p
                    className={cn(
                      "text-[11px] font-medium leading-tight",
                      status === "completed" && "text-emerald-300",
                      status === "active" && "text-primary",
                      status === "pending" && "text-muted-foreground"
                    )}
                  >
                    {stage.label}
                  </p>
                  <p className="text-[9px] text-muted-foreground leading-tight">
                    {stage.description}
                  </p>
                </div>
              )}
              {compact && (
                <span
                  className={cn(
                    "text-[10px] font-medium",
                    status === "completed" && "text-emerald-300",
                    status === "active" && "text-primary",
                    status === "pending" && "text-muted-foreground"
                  )}
                >
                  {stage.label}
                </span>
              )}
            </Link>

            {/* Connector line */}
            {i < STAGES.length - 1 && (
              <div
                className={cn(
                  "mx-1 h-px w-6",
                  getStageStatus(pipelineState, STAGES[i + 1]) !== "pending"
                    ? "bg-emerald-600/50"
                    : "bg-border/40"
                )}
              />
            )}
          </div>
        );
      })}
    </div>
  );
}
