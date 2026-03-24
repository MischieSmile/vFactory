"use client";

import { useEffect, useState, useCallback, Suspense } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import { api } from "@/lib/api";
import type { Job } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/input";
import { JobStatusBadge, ReviewBadge } from "@/components/ui/badge";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { formatDate, elapsed } from "@/lib/utils";
import { useToast } from "@/components/ui/toast";
import { RefreshCw, XCircle, ListOrdered, Trash2, FileX2 } from "lucide-react";
import { LogViewer } from "@/components/ui/log-viewer";
import { EmptyState } from "@/components/ui/empty-state";
import { SkeletonTable } from "@/components/ui/skeleton";
import Link from "next/link";

function JobsInner() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedJob, setSelectedJob] = useState<Job | null>(null);
  const [filterType, setFilterType] = useState(searchParams.get("job_type") ?? "");
  const [filterStatus, setFilterStatus] = useState(searchParams.get("status") ?? "");
  const [cancelTarget, setCancelTarget] = useState<Job | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [cleanLogsOpen, setCleanLogsOpen] = useState(false);
  const [cleaningLogs, setCleaningLogs] = useState(false);
  const [cleanJobsOpen, setCleanJobsOpen] = useState(false);
  const [cleaningJobs, setCleaningJobs] = useState(false);
  const toast = useToast();

  // Sync filters to URL
  useEffect(() => {
    const params = new URLSearchParams();
    if (filterType) params.set("job_type", filterType);
    if (filterStatus) params.set("status", filterStatus);
    const id = searchParams.get("id");
    if (id) params.set("id", id);
    const qs = params.toString();
    router.replace(`/jobs${qs ? "?" + qs : ""}`, { scroll: false });
  }, [filterType, filterStatus, router, searchParams]);

  const loadJobs = useCallback(async () => {
    try {
      const j = await api.jobs.list({
        limit: 100,
        job_type: filterType || undefined,
        status: filterStatus || undefined,
      });
      setJobs(j);
      // Auto-select job from URL param
      const urlId = searchParams.get("id");
      if (urlId && !selectedJob) {
        const match = j.find((job) => job.id === Number(urlId));
        if (match) setSelectedJob(match);
      }
    } finally {
      setLoading(false);
    }
  }, [filterType, filterStatus, searchParams, selectedJob]);

  useEffect(() => {
    loadJobs();
    const iv = setInterval(loadJobs, 5000);
    return () => clearInterval(iv);
  }, [loadJobs]);

  async function handleCancel() {
    if (!cancelTarget) return;
    setCancelling(true);
    try {
      await api.jobs.cancel(cancelTarget.id);
      await loadJobs();
    } finally {
      setCancelling(false);
      setCancelTarget(null);
    }
  }

  async function handleCleanLogs() {
    setCleaningLogs(true);
    try {
      const result = await api.jobs.cleanLogs();
      toast.success(`Cleaned ${result.deleted} log file${result.deleted !== 1 ? "s" : ""}`);
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : String(e));
    } finally {
      setCleaningLogs(false);
      setCleanLogsOpen(false);
    }
  }

  async function handleCleanOldJobs() {
    setCleaningJobs(true);
    try {
      const result = await api.jobs.cleanOld(0);
      toast.success(
        `Removed ${result.deleted_jobs} old job${result.deleted_jobs !== 1 ? "s" : ""}, ${result.deleted_logs} log${result.deleted_logs !== 1 ? "s" : ""}`
      );
      await loadJobs();
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : String(e));
    } finally {
      setCleaningJobs(false);
      setCleanJobsOpen(false);
    }
  }

  const JOB_TYPES = Array.from(new Set(jobs.map((j) => j.job_type)));

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Jobs</h1>
          <p className="mt-0.5 text-sm text-muted-foreground">
            {jobs.length > 0 ? `${jobs.length} jobs` : "Pipeline job history"}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => setCleanLogsOpen(true)}>
            <FileX2 className="h-3.5 w-3.5" />
            Clean Logs
          </Button>
          <Button variant="outline" size="sm" onClick={() => setCleanJobsOpen(true)}>
            <Trash2 className="h-3.5 w-3.5" />
            Clean Old Jobs
          </Button>
          <Button variant="outline" size="sm" onClick={loadJobs}>
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </Button>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-3">
        <Select
          className="w-48"
          value={filterType}
          onChange={(e) => setFilterType(e.target.value)}
        >
          <option value="">All types</option>
          {JOB_TYPES.map((t) => <option key={t} value={t}>{t}</option>)}
        </Select>
        <Select
          className="w-40"
          value={filterStatus}
          onChange={(e) => setFilterStatus(e.target.value)}
        >
          <option value="">All statuses</option>
          {["queued", "running", "finished", "failed", "cancelled"].map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </Select>
        {(filterType || filterStatus) && (
          <Button
            variant="ghost"
            size="sm"
            onClick={() => { setFilterType(""); setFilterStatus(""); }}
          >
            Clear filters
          </Button>
        )}
      </div>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {/* Job table */}
        <Card className="xl:col-span-1 overflow-hidden">
          <CardContent className="p-0">
            {loading && jobs.length === 0 ? (
              <div className="p-5">
                <SkeletonTable rows={6} cols={5} />
              </div>
            ) : jobs.length === 0 ? (
              <EmptyState
                icon={ListOrdered}
                title="No jobs found"
                description={filterType || filterStatus ? "Try adjusting your filters." : "Jobs appear here when you run pipeline stages."}
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-[13px]">
                  <thead>
                    <tr className="border-b border-border text-left">
                      <th className="px-4 py-3 text-xs font-medium text-muted-foreground">#</th>
                      <th className="px-4 py-3 text-xs font-medium text-muted-foreground">Type</th>
                      <th className="px-4 py-3 text-xs font-medium text-muted-foreground hidden md:table-cell">Character</th>
                      <th className="px-4 py-3 text-xs font-medium text-muted-foreground">Status</th>
                      <th className="px-4 py-3 text-xs font-medium text-muted-foreground hidden lg:table-cell">Duration</th>
                      <th className="px-4 py-3 text-xs font-medium text-muted-foreground hidden lg:table-cell">Created</th>
                      <th className="px-4 py-3 text-xs font-medium text-muted-foreground w-10" />
                    </tr>
                  </thead>
                  <tbody>
                    {jobs.map((job, i) => (
                      <tr
                        key={job.id}
                        className={`border-b border-border/30 cursor-pointer transition-colors ${
                          selectedJob?.id === job.id
                            ? "bg-primary/8 border-l-2 border-l-primary"
                            : i % 2 === 1 ? "bg-muted/10 hover:bg-accent/20" : "hover:bg-accent/20"
                        }`}
                        onClick={() => setSelectedJob(job)}
                      >
                        <td className="px-4 py-2.5 font-mono font-medium text-primary">{job.id}</td>
                        <td className="px-4 py-2.5">
                          <span className="rounded bg-muted/50 px-1.5 py-0.5 font-mono text-xs text-muted-foreground">
                            {job.job_type}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 hidden md:table-cell">
                          {job.character_id ? (
                            <Link href={`/characters/${job.character_id}`} className="hover:text-primary" onClick={(e) => e.stopPropagation()}>
                              {job.character_id}
                            </Link>
                          ) : (
                            <span className="text-muted-foreground/40">—</span>
                          )}
                        </td>
                        <td className="px-4 py-2.5"><JobStatusBadge status={job.status} /></td>
                        <td className="px-4 py-2.5 text-muted-foreground hidden lg:table-cell">{elapsed(job.started_at, job.finished_at)}</td>
                        <td className="px-4 py-2.5 text-muted-foreground/70 hidden lg:table-cell">{formatDate(job.created_at)}</td>
                        <td className="px-4 py-2.5" onClick={(e) => e.stopPropagation()}>
                          {(job.status === "queued" || job.status === "running") && (
                            <button
                              onClick={() => setCancelTarget(job)}
                              className="rounded-md p-1 text-muted-foreground hover:text-red-400 hover:bg-red-950/30 transition-colors"
                              title="Cancel job"
                            >
                              <XCircle className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Log viewer */}
        {selectedJob && (
          <Card className="xl:col-span-1 animate-fade-in">
            <CardHeader>
              <div>
                <CardTitle>
                  Job #{selectedJob.id}
                </CardTitle>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  {selectedJob.job_type}
                  {selectedJob.character_id && ` / ${selectedJob.character_id}`}
                </p>
              </div>
              <JobStatusBadge status={selectedJob.status} />
            </CardHeader>
            <CardContent>
              <div className="mb-4 space-y-2 text-xs">
                <div className="rounded-lg bg-muted/30 p-3 space-y-1.5">
                  <div className="flex gap-2 text-muted-foreground">
                    <span className="shrink-0 font-medium">CMD</span>
                    <code className="font-mono text-[11px] text-foreground/70 break-all">{selectedJob.command}</code>
                  </div>
                  {selectedJob.output_path && (
                    <div className="flex gap-2 text-muted-foreground">
                      <span className="shrink-0 font-medium">OUT</span>
                      <code className="font-mono text-[11px] text-foreground/70 break-all">{selectedJob.output_path}</code>
                    </div>
                  )}
                </div>
              </div>
              <LogViewer jobId={selectedJob.id} jobStatus={selectedJob.status} />
            </CardContent>
          </Card>
        )}
      </div>

      {/* Cancel confirmation */}
      <ConfirmDialog
        open={!!cancelTarget}
        onClose={() => setCancelTarget(null)}
        onConfirm={handleCancel}
        title={`Cancel job #${cancelTarget?.id}?`}
        description="This will terminate the running process. Any partial output will be preserved."
        confirmText="Cancel Job"
        variant="warning"
        loading={cancelling}
      />

      {/* Clean logs confirmation */}
      <ConfirmDialog
        open={cleanLogsOpen}
        onClose={() => setCleanLogsOpen(false)}
        onConfirm={handleCleanLogs}
        title="Clean log files?"
        description="This will delete all log files for finished, failed, and cancelled jobs. Running job logs are not affected."
        confirmText="Clean Logs"
        variant="warning"
        loading={cleaningLogs}
      />

      {/* Clean old jobs confirmation */}
      <ConfirmDialog
        open={cleanJobsOpen}
        onClose={() => setCleanJobsOpen(false)}
        onConfirm={handleCleanOldJobs}
        title="Clean old job records?"
        description="This will delete old finished/failed/cancelled job records and their logs, keeping the 50 most recent. Running and queued jobs are not affected."
        confirmText="Clean Old Jobs"
        variant="destructive"
        loading={cleaningJobs}
      />
    </div>
  );
}

export default function JobsPage() {
  return (
    <Suspense fallback={<div className="p-4"><SkeletonTable rows={8} cols={5} /></div>}>
      <JobsInner />
    </Suspense>
  );
}
