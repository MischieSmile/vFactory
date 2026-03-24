"use client";

import { useEffect, useState, useCallback } from "react";
import Link from "next/link";
import { api } from "@/lib/api";
import type { Job, RuntimeInfo, DoctorResult, DoctorSection } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { JobStatusBadge } from "@/components/ui/badge";
import { Textarea } from "@/components/ui/input";
import { LogViewer } from "@/components/ui/log-viewer";
import { EmptyState } from "@/components/ui/empty-state";
import { formatDate, elapsed } from "@/lib/utils";
import {
  CheckCircle,
  AlertCircle,
  XCircle,
  RefreshCw,
  Save,
  ChevronDown,
  ChevronRight,
  Terminal,
  Folder,
  Monitor,
  Maximize2,
  Minimize2,
  Eye,
} from "lucide-react";

// ── Live Terminals ──────────────────────────────────────────────────────────

function TerminalCard({ job, expanded, onToggle }: { job: Job; expanded: boolean; onToggle: () => void }) {
  const isRunning = job.status === "running" || job.status === "queued";
  const borderColor = isRunning
    ? "border-blue-800/40"
    : job.status === "finished"
      ? "border-emerald-800/40"
      : "border-red-800/40";

  return (
    <Card className={`${borderColor} overflow-hidden transition-colors`}>
      <div className="flex items-center justify-between px-4 py-2.5 border-b border-border/30">
        <div className="flex items-center gap-3">
          <div className={`flex h-7 w-7 items-center justify-center rounded-md border ${
            isRunning
              ? "bg-blue-950/50 border-blue-700/40"
              : job.status === "finished"
                ? "bg-emerald-950/50 border-emerald-700/40"
                : "bg-red-950/50 border-red-700/40"
          }`}>
            <Terminal className={`h-3.5 w-3.5 ${
              isRunning ? "text-blue-400" : job.status === "finished" ? "text-emerald-400" : "text-red-400"
            }`} />
          </div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs font-semibold text-foreground">
              #{job.id}
            </span>
            <span className="text-xs text-muted-foreground">
              {job.job_type.replace(/_/g, " ")}
            </span>
            {job.character_id && (
              <span className="rounded bg-muted/50 px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
                {job.character_id}
              </span>
            )}
          </div>
          <JobStatusBadge status={job.status} />
          {isRunning && (
            <span className="text-[10px] text-muted-foreground animate-pulse">
              {elapsed(job.started_at, null)}
            </span>
          )}
          {!isRunning && (
            <span className="text-[10px] text-muted-foreground">
              {elapsed(job.started_at, job.finished_at)}
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <Link href={`/jobs?id=${job.id}`}>
            <button className="rounded-md p-1 text-muted-foreground/50 hover:text-foreground transition-colors" title="View in Jobs">
              <Eye className="h-3.5 w-3.5" />
            </button>
          </Link>
          <button
            onClick={onToggle}
            className="rounded-md p-1 text-muted-foreground/50 hover:text-foreground transition-colors"
            title={expanded ? "Collapse" : "Expand"}
          >
            {expanded ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>
      {expanded && (
        <div className="px-4 pb-3 pt-2">
          <div className="mb-2 flex items-center gap-2 text-[10px] text-muted-foreground/60">
            <code className="font-mono break-all">{job.command}</code>
          </div>
          <LogViewer
            jobId={job.id}
            jobStatus={job.status}
            className={isRunning ? "[&_.log-viewer]:max-h-[400px]" : "[&_.log-viewer]:max-h-[300px]"}
          />
        </div>
      )}
    </Card>
  );
}

function LiveTerminalsSection() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);
  const [expandedIds, setExpandedIds] = useState<Set<number>>(new Set());

  const loadJobs = useCallback(async () => {
    try {
      const active = await api.jobs.active();
      setJobs(active);
      // Auto-expand any newly running jobs
      setExpandedIds((prev) => {
        const next = new Set(prev);
        for (const j of active) {
          if (j.status === "running" || j.status === "queued") {
            next.add(j.id);
          }
        }
        return next;
      });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadJobs();
    const iv = setInterval(loadJobs, 5000);
    return () => clearInterval(iv);
  }, [loadJobs]);

  function toggleExpand(id: number) {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  const running = jobs.filter((j) => j.status === "running" || j.status === "queued");
  const recent = jobs.filter((j) => j.status !== "running" && j.status !== "queued");

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Monitor className="h-4 w-4 text-muted-foreground" />
          <h2 className="text-sm font-semibold">Live Terminals</h2>
          {running.length > 0 && (
            <span className="inline-flex items-center gap-1 rounded-full bg-blue-950/50 border border-blue-800/40 px-2 py-0.5 text-[10px] font-semibold text-blue-300">
              <span className="inline-block h-1.5 w-1.5 rounded-full bg-blue-400 animate-pulse" />
              {running.length} active
            </span>
          )}
        </div>
        <Button variant="ghost" size="sm" onClick={loadJobs}>
          <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
        </Button>
      </div>

      {jobs.length === 0 && !loading && (
        <EmptyState
          icon={Terminal}
          title="No active terminals"
          description="Running jobs and recently completed jobs will appear here with live log output."
        />
      )}

      {/* Running jobs first */}
      {running.map((job) => (
        <TerminalCard
          key={job.id}
          job={job}
          expanded={expandedIds.has(job.id)}
          onToggle={() => toggleExpand(job.id)}
        />
      ))}

      {/* Recently finished */}
      {recent.length > 0 && (
        <>
          {running.length > 0 && (
            <p className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground/50 pt-1">
              Recently completed
            </p>
          )}
          {recent.map((job) => (
            <TerminalCard
              key={job.id}
              job={job}
              expanded={expandedIds.has(job.id)}
              onToggle={() => toggleExpand(job.id)}
            />
          ))}
        </>
      )}
    </div>
  );
}

// ── Doctor section display ─────────────────────────────────────────────────

function StatusIcon({ status }: { status: "ok" | "warn" | "fail" }) {
  if (status === "ok")   return <CheckCircle className="h-3.5 w-3.5 shrink-0 text-emerald-400" />;
  if (status === "warn") return <AlertCircle className="h-3.5 w-3.5 shrink-0 text-amber-400" />;
  return <XCircle className="h-3.5 w-3.5 shrink-0 text-red-400" />;
}

function DoctorSectionCard({ section }: { section: DoctorSection }) {
  const [open, setOpen] = useState(true);
  const okCount   = section.items.filter((i) => i.status === "ok").length;
  const warnCount = section.items.filter((i) => i.status === "warn").length;
  const failCount = section.items.filter((i) => i.status === "fail").length;

  const headerColor =
    failCount > 0 ? "border-red-800/60 bg-red-950/20"
    : warnCount > 0 ? "border-amber-800/60 bg-amber-950/20"
    : "border-emerald-800/40 bg-emerald-950/10";

  return (
    <div className={`rounded border ${headerColor}`}>
      <button
        className="flex w-full items-center justify-between px-3 py-2 text-xs"
        onClick={() => setOpen((p) => !p)}
      >
        <div className="flex items-center gap-2 font-semibold">
          {open ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
          {section.name}
        </div>
        <div className="flex items-center gap-2 text-[10px] text-muted-foreground">
          {okCount > 0   && <span className="text-emerald-400">{okCount} ok</span>}
          {warnCount > 0 && <span className="text-amber-400">{warnCount} warn</span>}
          {failCount > 0 && <span className="text-red-400">{failCount} fail</span>}
        </div>
      </button>
      {open && section.items.length > 0 && (
        <div className="border-t border-border/30 px-3 py-2 space-y-1.5">
          {section.items.map((item, i) => (
            <div key={i} className="flex items-start gap-2 text-xs">
              <StatusIcon status={item.status} />
              <div>
                <span className={
                  item.status === "ok" ? "text-foreground"
                  : item.status === "warn" ? "text-amber-300"
                  : "text-red-300"
                }>{item.text}</span>
                {item.hint && (
                  <p className="mt-0.5 text-[10px] text-muted-foreground">{item.hint.trim()}</p>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ── Config editor ──────────────────────────────────────────────────────────

const CONFIG_NAMES = ["global", "generation", "defaults", "scoring", "dataset_expansion"];

function ConfigEditor({ runtimeInfo }: { runtimeInfo: RuntimeInfo | null }) {
  const [selected, setSelected] = useState("global");
  const [content, setContent] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const loadConfig = useCallback(async (name: string) => {
    setLoading(true);
    setDirty(false);
    setMsg(null);
    try {
      const r = await api.runtime.getConfig(name);
      setContent(r.content);
    } catch (e) {
      setContent("");
      setMsg({ ok: false, text: `Failed to load: ${e}` });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { loadConfig(selected); }, [selected, loadConfig]);

  async function handleSave() {
    setSaving(true);
    setMsg(null);
    try {
      await api.runtime.saveConfig(selected, content);
      setDirty(false);
      setMsg({ ok: true, text: "Saved." });
      setTimeout(() => setMsg(null), 3000);
    } catch (e) {
      setMsg({ ok: false, text: `Save failed: ${e}` });
    } finally {
      setSaving(false);
    }
  }

  const configMeta = runtimeInfo?.configs.find((c) => c.name === selected);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Config Editor</CardTitle>
        <div className="flex items-center gap-2">
          <select
            value={selected}
            onChange={(e) => setSelected(e.target.value)}
            className="rounded border border-border bg-muted px-2 py-1 text-xs"
          >
            {CONFIG_NAMES.map((n) => (
              <option key={n} value={n}>{n}.yaml</option>
            ))}
          </select>
          <Button size="sm" onClick={handleSave} loading={saving} disabled={!dirty || loading}>
            <Save className="mr-1.5 h-3 w-3" />
            Save
          </Button>
          <Button variant="ghost" size="sm" onClick={() => loadConfig(selected)} disabled={loading}>
            <RefreshCw className="h-3 w-3" />
          </Button>
        </div>
      </CardHeader>
      <CardContent className="space-y-2">
        <div className="flex items-center gap-3 text-[11px] text-muted-foreground">
          {configMeta && (
            <>
              <span className="font-mono">{configMeta.filename}</span>
              {configMeta.exists ? (
                <span className="text-emerald-400">{(configMeta.size_bytes / 1024).toFixed(1)} KB</span>
              ) : (
                <span className="text-red-400">File not found on disk</span>
              )}
            </>
          )}
          {dirty && <span className="text-amber-400">• unsaved changes</span>}
        </div>
        {msg && (
          <p className={`text-xs ${msg.ok ? "text-emerald-400" : "text-red-400"}`}>{msg.text}</p>
        )}
        {loading ? (
          <p className="py-4 text-xs text-muted-foreground">Loading...</p>
        ) : (
          <Textarea
            value={content}
            onChange={(e) => { setContent(e.target.value); setDirty(true); }}
            rows={28}
            className="font-mono text-[11px]"
            spellCheck={false}
          />
        )}
      </CardContent>
    </Card>
  );
}

// ── Doctor panel ───────────────────────────────────────────────────────────

function DoctorPanel() {
  const [result, setResult] = useState<DoctorResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [running, setRunning] = useState(false);
  const [showRaw, setShowRaw] = useState(false);
  const [runMsg, setRunMsg] = useState<string | null>(null);

  const loadLatest = useCallback(async () => {
    setLoading(true);
    try {
      const r = await api.runtime.doctorLatest();
      setResult(r);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { loadLatest(); }, [loadLatest]);

  async function handleRun() {
    setRunning(true);
    setRunMsg(null);
    try {
      const r = await api.runtime.runDoctor();
      setRunMsg(`Doctor job #${r.job_id} started — reload in ~30s to see results`);
      setTimeout(() => {
        loadLatest();
        setRunMsg(null);
      }, 35000);
    } catch (e) {
      setRunMsg(`Error: ${e}`);
    } finally {
      setRunning(false);
    }
  }

  const job = result?.job;
  const sections = result?.sections ?? [];
  const totalOk   = sections.flatMap((s) => s.items).filter((i) => i.status === "ok").length;
  const totalWarn = sections.flatMap((s) => s.items).filter((i) => i.status === "warn").length;
  const totalFail = sections.flatMap((s) => s.items).filter((i) => i.status === "fail").length;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Doctor Diagnosis</CardTitle>
        <div className="flex items-center gap-2">
          <Button size="sm" onClick={handleRun} loading={running}>
            <Terminal className="mr-1.5 h-3 w-3" />
            Run Doctor
          </Button>
          <Button variant="ghost" size="sm" onClick={loadLatest} disabled={loading}>
            <RefreshCw className="h-3 w-3" />
          </Button>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        {runMsg && <p className="text-xs text-amber-400">{runMsg}</p>}

        {loading && <p className="text-xs text-muted-foreground">Loading...</p>}

        {!loading && !result?.found && (
          <p className="text-xs text-muted-foreground">No doctor run found. Click Run Doctor to start.</p>
        )}

        {result?.found && job && (
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <span className="text-muted-foreground">
              Job #{job.id} — finished {formatDate(job.finished_at)}
            </span>
            <span className={
              job.exit_code === 0 ? "text-emerald-400"
              : job.status === "running" ? "text-amber-400"
              : "text-red-400"
            }>
              {job.status === "running" ? "running"
               : job.exit_code === 0 ? "passed"
               : `exit ${job.exit_code ?? "?"}`}
            </span>
            {sections.length > 0 && (
              <span className="text-muted-foreground">
                <span className="text-emerald-400">{totalOk} ok</span>{" "}
                <span className="text-amber-400">{totalWarn} warn</span>{" "}
                <span className="text-red-400">{totalFail} fail</span>
              </span>
            )}
          </div>
        )}

        {sections.length > 0 && (
          <div className="space-y-2">
            {sections.map((sec, i) => (
              <DoctorSectionCard key={i} section={sec} />
            ))}
          </div>
        )}

        {result?.raw_output && (
          <div>
            <button
              className="flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground"
              onClick={() => setShowRaw((p) => !p)}
            >
              {showRaw ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
              Raw output
            </button>
            {showRaw && (
              <pre className="mt-2 max-h-96 overflow-auto rounded border border-border bg-muted/30 p-3 text-[10px] text-muted-foreground whitespace-pre-wrap">
                {result.raw_output}
              </pre>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

// ── Runtime info panel ─────────────────────────────────────────────────────

function RuntimeInfoPanel({ info }: { info: RuntimeInfo | null; loading: boolean }) {
  if (!info) return null;

  function Row({ label, value, ok }: { label: string; value: string; ok?: boolean }) {
    return (
      <div className="flex items-start justify-between gap-4 text-xs">
        <span className="text-muted-foreground shrink-0">{label}</span>
        <span className={`font-mono text-right break-all ${ok === false ? "text-red-400" : ok === true ? "text-emerald-400" : ""}`}>
          {value}
        </span>
      </div>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Runtime Root</CardTitle>
      </CardHeader>
      <CardContent className="space-y-2">
        <Row label="path" value={info.runtime_root} ok={info.runtime_root_exists} />
        <Row label="configs" value={info.configs_path} ok={info.configs_path_exists} />
        <Row label="characters" value={info.characters_path} ok={info.characters_path_exists} />
        <Row label="vfactory cmd" value={info.vfactory_cmd} />
        <div className="mt-3 flex flex-wrap gap-2">
          {info.configs.map((c) => (
            <span
              key={c.name}
              className={`rounded border px-2 py-0.5 text-[10px] font-mono ${
                c.exists
                  ? "border-emerald-800/50 bg-emerald-950/20 text-emerald-400"
                  : "border-red-800/50 bg-red-950/20 text-red-400"
              }`}
            >
              {c.filename}
            </span>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

// ── Page ───────────────────────────────────────────────────────────────────

export default function RuntimePage() {
  const [info, setInfo] = useState<RuntimeInfo | null>(null);
  const [infoLoading, setInfoLoading] = useState(true);

  useEffect(() => {
    api.runtime.info()
      .then(setInfo)
      .finally(() => setInfoLoading(false));
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-muted/50 border border-border">
          <Folder className="h-4 w-4 text-muted-foreground" />
        </div>
        <div>
          <h1 className="text-lg font-semibold">Runtime Console</h1>
          <p className="text-xs text-muted-foreground">Live terminals, configuration, and diagnostics</p>
        </div>
      </div>

      {/* Live terminals — always visible at the top */}
      <LiveTerminalsSection />

      <RuntimeInfoPanel info={info} loading={infoLoading} />

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <ConfigEditor runtimeInfo={info} />
        <DoctorPanel />
      </div>
    </div>
  );
}
