"use client";

import { useEffect, useState, useCallback, useRef } from "react";
import { api } from "@/lib/api";
import type { ModelStatus, ModelEntry, OpsJob } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { JobStatusBadge } from "@/components/ui/badge";
import { LogViewer } from "@/components/ui/log-viewer";
import { useToast } from "@/components/ui/toast";
import { formatDate, elapsed } from "@/lib/utils";
import {
  RefreshCw,
  CheckCircle,
  XCircle,
  HardDrive,
  Download,
  Loader2,
  Terminal,
  Eye,
  AlertTriangle,
} from "lucide-react";

// ── Types ─────────────────────────────────────────────────────────────

type FilterKey = "all" | "required" | "optional" | "research" | "missing" | "installed";
type SortKey = "name" | "priority" | "category" | "size";
type InstallJobType = "install_models" | "install_stylegan3" | "install_single_model";

const INSTALL_JOB_TYPES: ReadonlySet<string> = new Set<string>([
  "install_models",
  "install_stylegan3",
  "install_single_model",
]);

const CATEGORY_LABELS: Record<string, string> = {
  checkpoint: "Checkpoint",
  vae: "VAE",
  instantid: "InstantID",
  insightface: "InsightFace",
  insightface_onnx: "InsightFace ONNX",
  stylegan: "StyleGAN",
  flux_clip: "Flux CLIP",
  flux_t5: "Flux T5",
  flux_vae: "Flux VAE",
};

// ── Helpers ───────────────────────────────────────────────────────────

function priorityBucket(entry: ModelEntry): "required" | "optional" | "research" {
  const p = entry.priority || "";
  if (p.startsWith("required")) return "required";
  if (p === "research") return "research";
  return "optional";
}

function priorityRank(entry: ModelEntry): number {
  const bucket = priorityBucket(entry);
  if (bucket === "required") return 0;
  if (bucket === "optional") return 1;
  return 2;
}

function filterEntries(entries: ModelEntry[], key: FilterKey): ModelEntry[] {
  switch (key) {
    case "all":
      return entries;
    case "required":
      return entries.filter((e) => priorityBucket(e) === "required");
    case "optional":
      return entries.filter((e) => priorityBucket(e) === "optional");
    case "research":
      return entries.filter((e) => priorityBucket(e) === "research");
    case "missing":
      return entries.filter((e) => !e.installed);
    case "installed":
      return entries.filter((e) => e.installed);
  }
}

function sortEntries(entries: ModelEntry[], key: SortKey): ModelEntry[] {
  const copy = [...entries];
  copy.sort((a, b) => {
    switch (key) {
      case "name":
        return a.name.localeCompare(b.name);
      case "priority":
        return priorityRank(a) - priorityRank(b) || a.name.localeCompare(b.name);
      case "category":
        return (a.category || "").localeCompare(b.category || "") || a.name.localeCompare(b.name);
      case "size":
        return (b.size_mb ?? -1) - (a.size_mb ?? -1) || a.name.localeCompare(b.name);
    }
  });
  return copy;
}

function canPerRowInstall(entry: ModelEntry): boolean {
  return !entry.installed && !!entry.source_url && priorityBucket(entry) !== "research";
}

// ── Filter pill bar ───────────────────────────────────────────────────

const FILTER_DEFS: Array<{ key: FilterKey; label: string }> = [
  { key: "missing", label: "Missing only" },
  { key: "required", label: "Required" },
  { key: "optional", label: "Optional" },
  { key: "research", label: "Research" },
  { key: "installed", label: "Installed only" },
  { key: "all", label: "All" },
];

function FilterPills({
  current,
  counts,
  onChange,
}: {
  current: FilterKey;
  counts: Record<FilterKey, number>;
  onChange: (key: FilterKey) => void;
}) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {FILTER_DEFS.map(({ key, label }) => {
        const active = current === key;
        return (
          <button
            key={key}
            onClick={() => onChange(key)}
            className={`rounded-full border px-3 py-1 text-[11px] font-medium transition-colors ${
              active
                ? "border-primary/50 bg-primary/20 text-primary"
                : "border-border bg-card text-muted-foreground hover:text-foreground hover:bg-muted/40"
            }`}
          >
            {label} <span className="ml-1 opacity-70">({counts[key]})</span>
          </button>
        );
      })}
    </div>
  );
}

// ── Install-all buttons ───────────────────────────────────────────────

function InstallAllButton({
  missingCount,
  disabled,
  onClick,
}: {
  missingCount: number;
  disabled: boolean;
  onClick: () => void;
}) {
  if (missingCount === 0) return null;
  return (
    <Button size="sm" onClick={onClick} disabled={disabled}>
      <Download className="mr-1.5 h-3 w-3" />
      Install {missingCount} missing
    </Button>
  );
}

function StyleGAN3Button({
  researchMissingCount,
  disabled,
  onClick,
}: {
  researchMissingCount: number;
  disabled: boolean;
  onClick: () => void;
}) {
  if (researchMissingCount === 0) return null;
  return (
    <Button size="sm" variant="outline" onClick={onClick} disabled={disabled}>
      <Download className="mr-1.5 h-3 w-3" />
      Install StyleGAN3
    </Button>
  );
}

// ── Per-row install button / hint ─────────────────────────────────────

function RowActionCell({
  entry,
  disabled,
  installing,
  onInstall,
}: {
  entry: ModelEntry;
  disabled: boolean;
  installing: boolean;
  onInstall: (relPath: string) => void;
}) {
  if (entry.installed) {
    return <span className="text-[10px] text-muted-foreground/70">installed</span>;
  }
  if (priorityBucket(entry) === "research") {
    return (
      <span className="text-[10px] text-muted-foreground/70" title="Use the Install StyleGAN3 button above">
        bulk only
      </span>
    );
  }
  if (!entry.source_url) {
    return (
      <span className="text-[10px] text-amber-400" title="No source_url configured — edit global.yaml to add one">
        no url
      </span>
    );
  }
  return (
    <button
      onClick={() => onInstall(entry.rel_path)}
      disabled={disabled}
      title={disabled ? "Another install is running" : `Install ${entry.name}`}
      className="inline-flex items-center gap-1 rounded border border-border bg-muted/40 px-2 py-0.5 text-[10px] text-foreground hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50"
    >
      {installing ? (
        <>
          <Loader2 className="h-3 w-3 animate-spin" />
          running
        </>
      ) : (
        <>
          <Download className="h-3 w-3" />
          install
        </>
      )}
    </button>
  );
}

// ── Table row ─────────────────────────────────────────────────────────

function ModelRow({
  entry,
  disabled,
  installing,
  onInstall,
}: {
  entry: ModelEntry;
  disabled: boolean;
  installing: boolean;
  onInstall: (relPath: string) => void;
}) {
  return (
    <tr className="border-b border-border/40 hover:bg-muted/20">
      <td className="py-2 pr-3">
        {entry.installed ? (
          <CheckCircle className="h-3.5 w-3.5 text-emerald-400" />
        ) : (
          <XCircle className="h-3.5 w-3.5 text-red-500/70" />
        )}
      </td>
      <td className="py-2 pr-4">
        <div className="font-mono text-xs text-foreground">{entry.name}</div>
        {entry.note && <div className="text-[10px] text-muted-foreground">{entry.note}</div>}
      </td>
      <td className="py-2 pr-4 text-[10px] text-muted-foreground">
        {CATEGORY_LABELS[entry.category] ?? entry.category}
      </td>
      <td className="py-2 pr-4">
        <PriorityTag entry={entry} />
      </td>
      <td className="py-2 pr-4 text-[10px] text-muted-foreground">
        {entry.size_mb != null ? `${entry.size_mb} MB` : entry.installed ? "?" : "—"}
      </td>
      <td className="py-2 pr-2">
        <RowActionCell
          entry={entry}
          disabled={disabled}
          installing={installing}
          onInstall={onInstall}
        />
      </td>
    </tr>
  );
}

function PriorityTag({ entry }: { entry: ModelEntry }) {
  const bucket = priorityBucket(entry);
  const style =
    bucket === "required"
      ? "border-red-500/40 bg-red-950/30 text-red-300"
      : bucket === "research"
      ? "border-violet-500/40 bg-violet-950/30 text-violet-300"
      : "border-zinc-600/40 bg-zinc-800/50 text-zinc-300";
  return (
    <span className={`rounded border px-1.5 py-0.5 text-[9px] font-medium ${style}`}>
      {bucket}
    </span>
  );
}

// ── Active install panel ──────────────────────────────────────────────

function ActiveInstallPanel({
  jobId,
  onDone,
}: {
  jobId: number;
  onDone: () => void;
}) {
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
      } catch {
        /* ignore */
      }
      if (!cancelled) setTimeout(poll, 2000);
    }
    poll();

    return () => {
      cancelled = true;
    };
  }, [jobId]);

  const jobStatus = job?.status ?? "queued";
  const jobType = job?.job_type ?? "install";

  return (
    <Card className="border-blue-800/40 bg-blue-950/5">
      <CardHeader>
        <div className="flex items-center gap-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-950/50 border border-blue-800/40">
            <Terminal className="h-4 w-4 text-blue-400" />
          </div>
          <div>
            <CardTitle>Install job #{jobId}</CardTitle>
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
        </div>
      </CardHeader>
      <CardContent>
        <LogViewer jobId={jobId} jobStatus={jobStatus} />
      </CardContent>
    </Card>
  );
}

// ── Page ──────────────────────────────────────────────────────────────

export default function ModelsPage() {
  const toast = useToast();
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState<FilterKey>("missing");
  const [sortBy, setSortBy] = useState<SortKey>("priority");
  const [activeJobId, setActiveJobId] = useState<number | null>(null);
  const [activeJobType, setActiveJobType] = useState<InstallJobType | null>(null);
  const [perRowInstalling, setPerRowInstalling] = useState<Set<string>>(new Set());

  // Load models status
  const loadStatus = useCallback(async () => {
    try {
      const next = await api.runtime.modelsStatus();
      setStatus(next);
    } catch (e) {
      toast.error(`Failed to load models status: ${e}`);
    }
  }, [toast]);

  // Detect any in-flight install job on mount (page-mount recovery)
  const detectActiveInstall = useCallback(async () => {
    try {
      const active = await api.jobs.active();
      const inFlight = active.find((j) => INSTALL_JOB_TYPES.has(j.job_type) && (j.status === "running" || j.status === "queued"));
      if (inFlight) {
        setActiveJobId(inFlight.id);
        setActiveJobType(inFlight.job_type as InstallJobType);
      }
    } catch {
      /* ignore — page still works without recovery */
    }
  }, []);

  // Initial mount
  useEffect(() => {
    setLoading(true);
    Promise.all([loadStatus(), detectActiveInstall()]).finally(() => setLoading(false));
  }, [loadStatus, detectActiveInstall]);

  // Background status refresh while install is running (5 s interval)
  useEffect(() => {
    if (activeJobId == null) return;
    let cancelled = false;
    const interval = setInterval(() => {
      if (cancelled) return;
      loadStatus();
    }, 5000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [activeJobId, loadStatus]);

  // Derived lists
  const entries = status?.entries ?? [];
  const filtered = sortEntries(filterEntries(entries, filter), sortBy);

  const counts: Record<FilterKey, number> = {
    all: entries.length,
    required: entries.filter((e) => priorityBucket(e) === "required").length,
    optional: entries.filter((e) => priorityBucket(e) === "optional").length,
    research: entries.filter((e) => priorityBucket(e) === "research").length,
    missing: entries.filter((e) => !e.installed).length,
    installed: entries.filter((e) => e.installed).length,
  };

  const missingCount = counts.missing;
  const researchMissingCount = entries.filter((e) => !e.installed && priorityBucket(e) === "research").length;
  const buttonsDisabled = activeJobId !== null;

  // Action handlers
  async function handleBulkInstall() {
    try {
      const r = await api.operations.runAction("install-models");
      toast.success(`Install job #${r.job_id} started`);
      setActiveJobId(r.job_id);
      setActiveJobType("install_models");
    } catch (e) {
      toast.error(`Install failed: ${e}`);
    }
  }

  async function handleStyleGAN3Install() {
    try {
      const r = await api.operations.runAction("install-stylegan3");
      toast.success(`StyleGAN3 install job #${r.job_id} started`);
      setActiveJobId(r.job_id);
      setActiveJobType("install_stylegan3");
    } catch (e) {
      toast.error(`StyleGAN3 install failed: ${e}`);
    }
  }

  async function handlePerRowInstall(relPath: string) {
    setPerRowInstalling((prev) => {
      const next = new Set(prev);
      next.add(relPath);
      return next;
    });
    try {
      const r = await api.runtime.installModel(relPath);
      toast.success(`Install #${r.job_id} started for ${relPath}`);
      setActiveJobId(r.job_id);
      setActiveJobType("install_single_model");
    } catch (e) {
      toast.error(`Install failed: ${e}`);
      setPerRowInstalling((prev) => {
        const next = new Set(prev);
        next.delete(relPath);
        return next;
      });
    }
  }

  // Called by ActiveInstallPanel when the job transitions out of queued/running
  const handleJobDone = useCallback(() => {
    toast.info("Install finished — refreshing status");
    setActiveJobId(null);
    setActiveJobType(null);
    setPerRowInstalling(new Set());
    loadStatus();
  }, [loadStatus, toast]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <HardDrive className="h-4 w-4 text-muted-foreground" />
          <div>
            <h1 className="text-lg font-semibold">Model Manager</h1>
            <p className="text-xs text-muted-foreground">Configured vs installed runtime assets</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <InstallAllButton
            missingCount={missingCount}
            disabled={buttonsDisabled}
            onClick={handleBulkInstall}
          />
          <StyleGAN3Button
            researchMissingCount={researchMissingCount}
            disabled={buttonsDisabled}
            onClick={handleStyleGAN3Install}
          />
          <Button variant="ghost" size="sm" onClick={loadStatus} disabled={loading || buttonsDisabled}>
            <RefreshCw className={`mr-1.5 h-3 w-3 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </Button>
        </div>
      </div>

      {/* Stat cards */}
      {status && (
        <div className="flex flex-wrap gap-4">
          <div className="rounded border border-border bg-card px-4 py-3 text-xs">
            <p className="text-muted-foreground">Models dir</p>
            <p className="mt-0.5 font-mono text-[11px]">{status.models_dir}</p>
            <p className={`mt-0.5 text-[10px] ${status.models_dir_exists ? "text-emerald-400" : "text-red-400"}`}>
              {status.models_dir_exists ? "exists" : "not found on disk"}
            </p>
          </div>
          <div className="rounded border border-border bg-card px-4 py-3 text-xs">
            <p className="text-muted-foreground">Total configured</p>
            <p className="mt-0.5 text-xl font-bold">{status.total}</p>
          </div>
          <div className="rounded border border-emerald-800/50 bg-emerald-950/20 px-4 py-3 text-xs">
            <p className="text-muted-foreground">Installed</p>
            <p className="mt-0.5 text-xl font-bold text-emerald-400">{status.installed}</p>
          </div>
          <div className="rounded border border-red-800/50 bg-red-950/20 px-4 py-3 text-xs">
            <p className="text-muted-foreground">Missing</p>
            <p className="mt-0.5 text-xl font-bold text-red-400">{status.missing}</p>
          </div>
        </div>
      )}

      {/* Filter pills */}
      {status && (
        <div className="space-y-2">
          <p className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">Filter</p>
          <FilterPills current={filter} counts={counts} onChange={setFilter} />
        </div>
      )}

      {/* Active install panel */}
      {activeJobId != null && (
        <ActiveInstallPanel jobId={activeJobId} onDone={handleJobDone} />
      )}

      {/* Loading / empty / table */}
      {loading && <p className="text-xs text-muted-foreground">Loading…</p>}

      {!loading && status && filtered.length === 0 && (
        <Card>
          <CardContent className="py-10 text-center">
            <p className="text-sm text-muted-foreground">
              No models match the current filter.
            </p>
          </CardContent>
        </Card>
      )}

      {!loading && status && filtered.length > 0 && (
        <Card>
          <CardContent className="pt-6">
            <table className="w-full">
              <thead>
                <tr className="border-b border-border text-left text-[10px] text-muted-foreground">
                  <th className="pb-1.5 pr-3 w-6"></th>
                  <th className="pb-1.5 pr-4">
                    <button onClick={() => setSortBy("name")} className="hover:text-foreground">
                      Name {sortBy === "name" && "↓"}
                    </button>
                  </th>
                  <th className="pb-1.5 pr-4">
                    <button onClick={() => setSortBy("category")} className="hover:text-foreground">
                      Category {sortBy === "category" && "↓"}
                    </button>
                  </th>
                  <th className="pb-1.5 pr-4">
                    <button onClick={() => setSortBy("priority")} className="hover:text-foreground">
                      Priority {sortBy === "priority" && "↓"}
                    </button>
                  </th>
                  <th className="pb-1.5 pr-4">
                    <button onClick={() => setSortBy("size")} className="hover:text-foreground">
                      Size {sortBy === "size" && "↓"}
                    </button>
                  </th>
                  <th className="pb-1.5 pr-2">Action</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((entry) => (
                  <ModelRow
                    key={entry.rel_path}
                    entry={entry}
                    disabled={buttonsDisabled}
                    installing={perRowInstalling.has(entry.rel_path)}
                    onInstall={handlePerRowInstall}
                  />
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
