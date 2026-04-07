"use client";

import { useEffect, useState, useCallback, useRef } from "react";
import Link from "next/link";
import { api } from "@/lib/api";
import type { BootstrapStatus, ActionSpec, OpsJob, ModelEntry } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { JobStatusBadge } from "@/components/ui/badge";
import { LogViewer } from "@/components/ui/log-viewer";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { useToast } from "@/components/ui/toast";
import { SkeletonGrid } from "@/components/ui/skeleton";
import { formatDate, elapsed } from "@/lib/utils";
import {
  CheckCircle, XCircle, AlertCircle, RefreshCw,
  Wrench, ChevronDown, ChevronRight, Terminal, Eye,
  Shield, Play, Square, Cpu, Download, Stethoscope,
  Activity, Server,
} from "lucide-react";

// ── Readiness card ─────────────────────────────────────────────────────────

function ReadinessCard({
  label, ready, blockers, extra,
}: {
  label: string;
  ready: boolean;
  blockers: { name: string; reason: string; install_hint: string }[];
  extra?: string;
}) {
  const [open, setOpen] = useState(!ready);
  return (
    <div className={`rounded-lg border p-3 transition-colors ${
      ready
        ? "border-emerald-800/50 bg-emerald-950/20"
        : "border-red-800/50 bg-red-950/20"
    }`}>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-sm font-medium">
          {ready
            ? <CheckCircle className="h-4 w-4 text-emerald-400" />
            : <XCircle className="h-4 w-4 text-red-400" />
          }
          {label}
        </div>
        {!ready && blockers.length > 0 && (
          <button onClick={() => setOpen((p) => !p)} className="text-[10px] text-muted-foreground hover:text-foreground flex items-center gap-1">
            {blockers.length} blocker{blockers.length !== 1 ? "s" : ""}
            {open ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
          </button>
        )}
      </div>
      {extra && <p className="mt-1 text-[10px] text-muted-foreground">{extra}</p>}
      {!ready && open && blockers.length > 0 && (
        <div className="mt-2 space-y-1.5 border-t border-border/30 pt-2">
          {blockers.map((b, i) => (
            <div key={i} className="text-xs">
              <span className="font-mono text-red-300">{b.name}</span>
              <span className="ml-2 text-muted-foreground">{b.reason}</span>
              {b.install_hint && (
                <code className="ml-2 rounded bg-muted/50 px-1.5 py-0.5 text-[10px] text-amber-400">
                  {b.install_hint}
                </code>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ── ComfyUI status card ──────────────────────────────────────────────────

function ComfyUIStatusCard({
  reachable, onRun, activeJobId, comfyJobId, onComfyJobDone,
}: {
  reachable: boolean;
  onRun: (id: string) => Promise<void>;
  activeJobId: number | null;
  comfyJobId: number | null;
  onComfyJobDone: () => void;
}) {
  const [starting, setStarting] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [confirmStop, setConfirmStop] = useState(false);
  const [comfyJobStatus, setComfyJobStatus] = useState<string>("running");
  const onDoneRef = useRef(onComfyJobDone);
  onDoneRef.current = onComfyJobDone;

  // Poll comfy job status
  useEffect(() => {
    if (!comfyJobId) return;
    let cancelled = false;
    async function poll() {
      try {
        const job = await api.jobs.get(comfyJobId!);
        if (cancelled) return;
        setComfyJobStatus(job.status);
        if (job.status !== "running" && job.status !== "queued") {
          onDoneRef.current();
          return;
        }
      } catch { /* ignore */ }
      if (!cancelled) setTimeout(poll, 3000);
    }
    setComfyJobStatus("running");
    poll();
    return () => { cancelled = true; };
  }, [comfyJobId]);

  async function handleStart() {
    setStarting(true);
    try { await onRun("start-comfyui"); } finally { setStarting(false); }
  }

  async function handleStop() {
    setConfirmStop(false);
    setStopping(true);
    try { await onRun("stop-comfyui"); } finally { setStopping(false); }
  }

  const isComfyJobActive = comfyJobId != null;
  const borderColor = reachable
    ? "border-emerald-800/40"
    : isComfyJobActive ? "border-blue-800/40" : "border-border";
  const bgColor = reachable
    ? "bg-emerald-950/5"
    : isComfyJobActive ? "bg-blue-950/5" : "bg-card";

  return (
    <>
      <Card className={`${borderColor} ${bgColor} overflow-hidden`}>
        <CardContent className="p-0">
          {/* Header row */}
          <div className="flex items-center justify-between px-5 py-4">
            <div className="flex items-center gap-4">
              <div className={`relative flex h-12 w-12 items-center justify-center rounded-xl border ${
                reachable
                  ? "bg-emerald-950/60 border-emerald-700/50"
                  : isComfyJobActive
                    ? "bg-blue-950/60 border-blue-700/50"
                    : "bg-muted/50 border-border"
              }`}>
                <Server className={`h-6 w-6 ${
                  reachable ? "text-emerald-400" : isComfyJobActive ? "text-blue-400" : "text-muted-foreground"
                }`} />
                {reachable && (
                  <span className="absolute -right-0.5 -top-0.5 flex h-3 w-3">
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-40" />
                    <span className="relative inline-flex h-3 w-3 rounded-full bg-emerald-500" />
                  </span>
                )}
              </div>
              <div>
                <div className="flex items-center gap-3">
                  <span className="text-base font-semibold">ComfyUI Server</span>
                  <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                    reachable
                      ? "border-emerald-500/40 bg-emerald-950/50 text-emerald-300"
                      : isComfyJobActive
                        ? "border-blue-500/40 bg-blue-950/50 text-blue-300"
                        : "border-red-500/40 bg-red-950/50 text-red-300"
                  }`}>
                    {reachable ? "Online" : isComfyJobActive ? "Starting..." : "Offline"}
                  </span>
                </div>
                <p className="mt-1 text-xs text-muted-foreground">
                  {reachable
                    ? "Image generation backend is ready on port 8188"
                    : isComfyJobActive
                      ? "ComfyUI is starting up — watch the log below"
                      : "Required for all pipeline stages — start it to begin"
                  }
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {reachable ? (
                <>
                  <a
                    // ComfyUI URL is configurable via NEXT_PUBLIC_COMFYUI_URL env var.
                    // Defaults to http://localhost:8188 for local-dev setups.
                    href={process.env.NEXT_PUBLIC_COMFYUI_URL ?? "http://localhost:8188"}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 rounded-md border border-border bg-muted/50 px-3 py-1.5 text-xs text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
                  >
                    <Eye className="h-3 w-3" />
                    Open UI
                  </a>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => setConfirmStop(true)}
                    loading={stopping}
                    disabled={!!activeJobId}
                  >
                    <Square className="h-3 w-3" />
                    Stop
                  </Button>
                </>
              ) : (
                <Button
                  size="sm"
                  onClick={handleStart}
                  loading={starting}
                  disabled={!!activeJobId || isComfyJobActive}
                  className="px-5"
                >
                  <Play className="h-3.5 w-3.5" />
                  Start ComfyUI
                </Button>
              )}
            </div>
          </div>

          {/* Embedded log when ComfyUI start/stop is running */}
          {isComfyJobActive && (
            <div className="border-t border-border/30 px-5 pb-4 pt-3">
              <div className="flex items-center gap-2 mb-2">
                <Terminal className="h-3 w-3 text-blue-400" />
                <span className="text-[11px] font-medium text-blue-400">Live Output — Job #{comfyJobId}</span>
              </div>
              <LogViewer jobId={comfyJobId} jobStatus={comfyJobStatus} className="[&_.log-viewer]:max-h-[250px]" />
            </div>
          )}
        </CardContent>
      </Card>

      <ConfirmDialog
        open={confirmStop}
        onClose={() => setConfirmStop(false)}
        onConfirm={handleStop}
        title="Stop ComfyUI?"
        description="This will stop the ComfyUI server. Running pipeline jobs that depend on it will fail."
        confirmText="Stop ComfyUI"
        variant="warning"
        loading={stopping}
      />
    </>
  );
}

// ── Action card ───────────────────────────────────────────────────────────

const GROUP_ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  diagnostics: Stethoscope,
  comfyui: Cpu,
  install: Download,
};

function ActionCard({
  action, suggestedId, onRun, activeJobId,
}: {
  action: ActionSpec;
  suggestedId: string;
  onRun: (id: string) => Promise<void>;
  activeJobId: number | null;
}) {
  const [running, setRunning] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const isNext = action.id === suggestedId;
  const hasWarning = !!action.warning;

  function handleClick() {
    if (hasWarning) {
      setConfirm(true);
      return;
    }
    doRun();
  }

  async function doRun() {
    setConfirm(false);
    setRunning(true);
    try { await onRun(action.id); } finally { setRunning(false); }
  }

  return (
    <>
      <div className={`group rounded-lg border p-3 transition-all ${
        isNext ? "border-primary/50 bg-primary/5 shadow-sm shadow-primary/10" : "border-border bg-card hover:border-border/80"
      }`}>
        <div className="flex items-start justify-between gap-3">
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2">
              <p className="text-xs font-medium">{action.label}</p>
              {isNext && (
                <span className="rounded bg-primary/20 px-1.5 py-0.5 text-[9px] font-bold text-primary">
                  NEXT
                </span>
              )}
            </div>
            <p className="mt-0.5 text-[10px] text-muted-foreground leading-relaxed">{action.description}</p>
            {action.warning && (
              <p className="mt-1 flex items-center gap-1 text-[10px] text-amber-400">
                <Shield className="h-3 w-3 shrink-0" />
                {action.warning}
              </p>
            )}
          </div>
          <Button
            size="sm"
            variant={isNext ? "default" : "secondary"}
            onClick={handleClick}
            loading={running}
            disabled={!!activeJobId}
          >
            <Play className="h-3 w-3" />
            Run
          </Button>
        </div>
      </div>

      <ConfirmDialog
        open={confirm}
        onClose={() => setConfirm(false)}
        onConfirm={doRun}
        title={`Run "${action.label}"?`}
        description={action.warning ?? "Are you sure you want to run this action?"}
        confirmText="Confirm & Run"
        variant="warning"
        loading={running}
      />
    </>
  );
}

// ── Action group ─────────────────────────────────────────────────────────

const GROUP_ORDER = ["diagnostics", "comfyui", "install"];
const GROUP_LABELS: Record<string, string> = {
  diagnostics: "Diagnostics",
  comfyui: "ComfyUI",
  install: "Installation",
};

function ActionGroup({
  group, actions, suggestedId, onRun, activeJobId,
}: {
  group: string;
  actions: ActionSpec[];
  suggestedId: string;
  onRun: (id: string) => Promise<void>;
  activeJobId: number | null;
}) {
  const Icon = GROUP_ICONS[group] ?? Wrench;
  // Filter out start/stop-comfyui — they're handled by the status card
  const filtered = actions.filter((a) => a.id !== "start-comfyui" && a.id !== "stop-comfyui");
  if (filtered.length === 0) return null;

  return (
    <div>
      <div className="mb-2 flex items-center gap-2">
        <Icon className="h-3.5 w-3.5 text-muted-foreground" />
        <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
          {GROUP_LABELS[group] ?? group}
        </p>
      </div>
      <div className="grid grid-cols-1 gap-2 lg:grid-cols-2">
        {filtered.map((a) => (
          <ActionCard
            key={a.id}
            action={a}
            suggestedId={suggestedId}
            onRun={onRun}
            activeJobId={activeJobId}
          />
        ))}
      </div>
    </div>
  );
}

// ── Active job panel ──────────────────────────────────────────────────────

function ActiveJobPanel({ jobId, onDone }: { jobId: number; onDone: () => void }) {
  const [job, setJob] = useState<{ status: string; job_type: string; started_at: string | null; finished_at: string | null } | null>(null);
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;

  useEffect(() => {
    let cancelled = false;

    async function poll() {
      try {
        const updated = await api.jobs.get(jobId);
        if (cancelled) return;
        setJob(updated);
        if (updated.status !== "running" && updated.status !== "queued") {
          onDoneRef.current();
          return;
        }
      } catch { /* ignore */ }
      if (!cancelled) {
        setTimeout(poll, 2000);
      }
    }
    poll();

    return () => { cancelled = true; };
  }, [jobId]);

  const jobStatus = job?.status ?? "queued";
  const jobType = job?.job_type ?? "operation";

  return (
    <Card className="border-blue-800/40 bg-blue-950/5">
      <CardHeader>
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-950/50 border border-blue-800/40">
            <Terminal className="h-4 w-4 text-blue-400" />
          </div>
          <div>
            <CardTitle>
              Job #{jobId}
            </CardTitle>
            <p className="text-[11px] text-muted-foreground">{jobType.replace(/_/g, " ")}</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <JobStatusBadge status={jobStatus as any} />
          {job?.started_at && (
            <span className="text-[10px] text-muted-foreground">
              {elapsed(job.started_at, job.finished_at)}
            </span>
          )}
          <Link href={`/jobs?id=${jobId}`}>
            <Button variant="ghost" size="sm">
              <Eye className="mr-1 h-3 w-3" />
              Full view
            </Button>
          </Link>
        </div>
      </CardHeader>
      <CardContent>
        <LogViewer jobId={jobId} jobStatus={jobStatus} />
      </CardContent>
    </Card>
  );
}

// ── Recent jobs ─────────────────────────────────────────────────────────────

function RecentJobsCard({
  jobs, onRefresh, onViewJob,
}: {
  jobs: OpsJob[];
  onRefresh: () => void;
  onViewJob: (job: OpsJob) => void;
}) {
  const [open, setOpen] = useState(false);
  if (jobs.length === 0) return null;
  return (
    <Card>
      <CardHeader>
        <button
          className="flex items-center gap-2 text-sm font-semibold"
          onClick={() => setOpen((p) => !p)}
        >
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          Recent Operations
          <span className="font-normal text-muted-foreground">({jobs.length})</span>
        </button>
        <Button variant="ghost" size="sm" onClick={onRefresh}>
          <RefreshCw className="h-3 w-3" />
        </Button>
      </CardHeader>
      {open && (
        <CardContent>
          <div className="space-y-1">
            {jobs.map((j) => (
              <div key={j.id} className="flex items-center justify-between rounded-md border border-border/40 bg-muted/10 px-3 py-2 text-xs hover:bg-muted/20 transition-colors">
                <div className="flex items-center gap-3">
                  <span className="font-mono text-muted-foreground/60">#{j.id}</span>
                  <span className="font-medium">{j.job_type.replace(/_/g, " ")}</span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-muted-foreground/70">
                    {formatDate(j.finished_at ?? j.started_at ?? j.created_at)}
                  </span>
                  <JobStatusBadge status={j.status as any} />
                  <button
                    onClick={() => onViewJob(j)}
                    className="text-[10px] text-primary hover:underline"
                  >
                    logs
                  </button>
                  <Link
                    href={`/jobs?id=${j.id}`}
                    className="text-[10px] text-muted-foreground hover:text-foreground"
                  >
                    full
                  </Link>
                </div>
              </div>
            ))}
          </div>
        </CardContent>
      )}
    </Card>
  );
}

// ── Optional/research missing ──────────────────────────────────────────────

function OptionalMissingCard({ items }: { items: ModelEntry[] }) {
  const [open, setOpen] = useState(false);
  if (items.length === 0) return null;

  const research = items.filter((e) => e.priority === "research");
  const optional = items.filter((e) => e.priority === "optional");

  return (
    <Card>
      <CardHeader>
        <button className="flex items-center gap-2 text-sm font-semibold" onClick={() => setOpen((p) => !p)}>
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          Optional / Research assets not installed
          <span className="font-normal text-muted-foreground">({items.length})</span>
        </button>
      </CardHeader>
      {open && (
        <CardContent className="space-y-4">
          {optional.length > 0 && (
            <div>
              <p className="mb-1.5 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
                Optional (extra backends, fallbacks)
              </p>
              <div className="space-y-1">
                {optional.map((e) => (
                  <div key={e.rel_path} className="flex items-center gap-2 text-xs text-muted-foreground">
                    <XCircle className="h-3 w-3 shrink-0 text-zinc-600" />
                    <span className="font-mono">{e.name}</span>
                    <span className="text-[10px] text-zinc-600">{e.roles.join(", ")}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
          {research.length > 0 && (
            <div>
              <p className="mb-1.5 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
                Research / Parked (experimental backends)
              </p>
              <div className="space-y-1">
                {research.map((e) => (
                  <div key={e.rel_path} className="flex items-center gap-2 text-xs text-muted-foreground">
                    <XCircle className="h-3 w-3 shrink-0 text-zinc-600" />
                    <span className="font-mono">{e.name}</span>
                    <span className="text-[10px] text-zinc-600">{e.note || e.roles.join(", ")}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </CardContent>
      )}
    </Card>
  );
}

// ── Page ───────────────────────────────────────────────────────────────────

export default function OperationsPage() {
  const [status, setStatus] = useState<BootstrapStatus | null>(null);
  const [actions, setActions] = useState<ActionSpec[]>([]);
  const [recentJobs, setRecentJobs] = useState<OpsJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeJobId, setActiveJobId] = useState<number | null>(null);
  const [comfyJobId, setComfyJobId] = useState<number | null>(null);
  const [viewingJob, setViewingJob] = useState<OpsJob | null>(null);
  const toast = useToast();

  const COMFY_JOB_TYPES = new Set(["start_comfyui", "stop_comfyui"]);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [s, a, j] = await Promise.all([
        api.operations.bootstrapStatus(),
        api.operations.listActions(),
        api.operations.recentJobs(),
      ]);
      setStatus(s);
      setActions(a);
      setRecentJobs(j);

      setActiveJobId((prev) => {
        if (prev) return prev;
        const runningJob = j.find((jj) =>
          (jj.status === "running" || jj.status === "queued") && !COMFY_JOB_TYPES.has(jj.job_type)
        );
        return runningJob?.id ?? null;
      });
      setComfyJobId((prev) => {
        if (prev) return prev;
        const comfyJob = j.find((jj) =>
          (jj.status === "running" || jj.status === "queued") && COMFY_JOB_TYPES.has(jj.job_type)
        );
        return comfyJob?.id ?? null;
      });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  async function handleRun(actionId: string) {
    try {
      const r = await api.operations.runAction(actionId);
      toast.success(`Job #${r.job_id} started — "${r.label}"`);
      if (actionId === "start-comfyui" || actionId === "stop-comfyui") {
        setComfyJobId(r.job_id);
      } else {
        setActiveJobId(r.job_id);
        setViewingJob(null);
      }

      setTimeout(async () => {
        const jobs = await api.operations.recentJobs();
        setRecentJobs(jobs);
      }, 1500);
    } catch (e) {
      toast.error(`Failed to run action: ${e}`);
    }
  }

  const handleJobDone = useCallback(() => {
    toast.info("Operation completed — refreshing status...");
    setActiveJobId(null);
    setTimeout(async () => {
      const [s, j] = await Promise.all([
        api.operations.bootstrapStatus(),
        api.operations.recentJobs(),
      ]);
      setStatus(s);
      setRecentJobs(j);
    }, 1000);
  }, [toast]);

  const handleComfyJobDone = useCallback(() => {
    setComfyJobId(null);
    setTimeout(async () => {
      const [s, j] = await Promise.all([
        api.operations.bootstrapStatus(),
        api.operations.recentJobs(),
      ]);
      setStatus(s);
      setRecentJobs(j);
    }, 2000);
  }, []);

  const suggestedId = status?.next_action ?? "doctor";

  // Group actions
  const groupedActions: Record<string, ActionSpec[]> = {};
  for (const a of actions) {
    const g = a.group || "other";
    if (!groupedActions[g]) groupedActions[g] = [];
    groupedActions[g].push(a);
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-muted/50 border border-border">
            <Wrench className="h-4 w-4 text-muted-foreground" />
          </div>
          <div>
            <h1 className="text-lg font-semibold">Operations</h1>
            <p className="text-xs text-muted-foreground">Bootstrap, install, and runtime health actions</p>
          </div>
        </div>
        <Button variant="outline" size="sm" onClick={load} disabled={loading}>
          <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </Button>
      </div>

      {loading && !status && <SkeletonGrid count={4} />}

      {status && (
        <>
          {/* ComfyUI status — full width */}
          <ComfyUIStatusCard
            reachable={status.comfyui_reachable}
            onRun={handleRun}
            activeJobId={activeJobId}
            comfyJobId={comfyJobId}
            onComfyJobDone={handleComfyJobDone}
          />

          {/* Suggested next action */}
          <div className={`rounded-lg border p-4 ${
            status.next_action === "doctor" && status.stage1.ready
              ? "border-emerald-800/40 bg-emerald-950/5"
              : "border-amber-800/40 bg-amber-950/5"
          }`}>
            <div className="flex items-start gap-3">
              <Activity className={`h-4 w-4 mt-0.5 shrink-0 ${
                status.next_action === "doctor" && status.stage1.ready
                  ? "text-emerald-400"
                  : "text-amber-400"
              }`} />
              <div>
                <p className={`text-[11px] font-semibold uppercase tracking-widest ${
                  status.next_action === "doctor" && status.stage1.ready
                    ? "text-emerald-400"
                    : "text-amber-400"
                }`}>
                  {status.next_action === "doctor" && status.stage1.ready ? "Ready" : "Suggested next step"}
                </p>
                <p className="mt-0.5 text-sm leading-relaxed">{status.next_hint}</p>
              </div>
            </div>
          </div>

          {/* Stage readiness */}
          <div>
            <p className="mb-2 text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
              Pipeline Readiness
            </p>
            <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
              <ReadinessCard
                label="Stage 1 — Discovery"
                ready={status.stage1.ready}
                blockers={status.stage1.blockers}
                extra={!status.comfyui_reachable ? "ComfyUI not reachable" : undefined}
              />
              <ReadinessCard
                label="Stage 2 — Identity Pack"
                ready={status.stage2.ready}
                blockers={status.stage2.blockers}
              />
              <ReadinessCard
                label="Stage 3 — Expansion"
                ready={status.stage3.ready}
                blockers={status.stage3.blockers}
              />
              <ReadinessCard
                label="Candidate Scoring"
                ready={status.scoring.ready}
                blockers={status.scoring.blockers}
                extra="Required for Stage 1 shortlisting"
              />
            </div>
          </div>

          {/* Model summary bar */}
          <div className="flex flex-wrap items-center gap-4 rounded-lg border border-border bg-card px-4 py-3 text-xs">
            <span className="text-muted-foreground">
              Models:{" "}
              <code className={`font-mono ${status.model_summary.models_dir_exists ? "text-foreground" : "text-red-400"}`}>
                {status.model_summary.models_dir}
              </code>
            </span>
            <div className="flex gap-3">
              <span className="flex items-center gap-1.5">
                <span className="inline-block h-2 w-2 rounded-full bg-emerald-500" />
                <span className="text-emerald-400">{status.model_summary.installed} installed</span>
              </span>
              {status.model_summary.missing > 0 && (
                <span className="flex items-center gap-1.5">
                  <span className="inline-block h-2 w-2 rounded-full bg-red-500" />
                  <span className="text-red-400">{status.model_summary.missing} missing</span>
                </span>
              )}
              <span className="text-muted-foreground">
                {status.model_summary.total} total
              </span>
            </div>
            <Link href="/models" className="ml-auto text-primary hover:underline">
              Model Manager
            </Link>
          </div>

          {/* Active job panel */}
          {activeJobId && (
            <ActiveJobPanel jobId={activeJobId} onDone={handleJobDone} />
          )}

          {/* View logs for any job from recent list */}
          {viewingJob && !activeJobId && (
            <Card>
              <CardHeader>
                <div className="flex items-center gap-3">
                  <Terminal className="h-4 w-4 text-muted-foreground" />
                  <CardTitle>
                    Job #{viewingJob.id} — {viewingJob.job_type.replace(/_/g, " ")}
                  </CardTitle>
                </div>
                <div className="flex items-center gap-2">
                  <JobStatusBadge status={viewingJob.status as any} />
                  <Button variant="ghost" size="sm" onClick={() => setViewingJob(null)}>
                    Close
                  </Button>
                </div>
              </CardHeader>
              <CardContent>
                <LogViewer jobId={viewingJob.id} jobStatus={viewingJob.status} />
              </CardContent>
            </Card>
          )}

          {/* Action groups */}
          <div className="space-y-5">
            <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
              Available Actions
            </p>
            {GROUP_ORDER.map((g) =>
              groupedActions[g] ? (
                <ActionGroup
                  key={g}
                  group={g}
                  actions={groupedActions[g]}
                  suggestedId={suggestedId}
                  onRun={handleRun}
                  activeJobId={activeJobId}
                />
              ) : null
            )}
            {/* Any ungrouped actions */}
            {Object.keys(groupedActions)
              .filter((g) => !GROUP_ORDER.includes(g))
              .map((g) => (
                <ActionGroup
                  key={g}
                  group={g}
                  actions={groupedActions[g]}
                  suggestedId={suggestedId}
                  onRun={handleRun}
                  activeJobId={activeJobId}
                />
              ))}
          </div>

          {/* Optional/research missing */}
          <OptionalMissingCard items={status.optional_missing} />
        </>
      )}

      <RecentJobsCard
        jobs={recentJobs}
        onRefresh={() => api.operations.recentJobs().then(setRecentJobs)}
        onViewJob={(j) => { setViewingJob(j); setActiveJobId(null); }}
      />
    </div>
  );
}
