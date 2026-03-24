"use client";

import { useEffect, useState, useCallback } from "react";
import { api } from "@/lib/api";
import type { SystemStatus, Job } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { JobStatusBadge } from "@/components/ui/badge";
import { EmptyState } from "@/components/ui/empty-state";
import { formatDate, elapsed } from "@/lib/utils";
import {
  CheckCircle, XCircle, AlertCircle, RefreshCw,
  Users, Zap, Activity, Stethoscope, Search, ClipboardCheck, ListOrdered,
} from "lucide-react";
import { useToast } from "@/components/ui/toast";
import { SkeletonGrid, SkeletonTable } from "@/components/ui/skeleton";
import Link from "next/link";

function StatusIndicator({ ok, label }: { ok: boolean; label: string }) {
  return (
    <div className="flex items-center gap-2.5">
      {ok ? (
        <div className="flex h-6 w-6 items-center justify-center rounded-full bg-emerald-500/10">
          <CheckCircle className="h-3.5 w-3.5 text-emerald-500" />
        </div>
      ) : (
        <div className="flex h-6 w-6 items-center justify-center rounded-full bg-red-500/10">
          <XCircle className="h-3.5 w-3.5 text-red-500" />
        </div>
      )}
      <span className={`text-[13px] ${ok ? "text-foreground" : "text-red-400"}`}>{label}</span>
    </div>
  );
}

function StatCard({
  title,
  value,
  subtitle,
  icon: Icon,
  href,
  accent,
}: {
  title: string;
  value: string | number;
  subtitle: string;
  icon: React.ComponentType<{ className?: string }>;
  href: string;
  accent?: string;
}) {
  return (
    <Link href={href} className="group">
      <Card className="transition-all hover:border-primary/30 hover:shadow-md">
        <div className="flex items-start justify-between">
          <div>
            <p className="text-xs font-medium text-muted-foreground">{title}</p>
            <p className={`mt-1 text-2xl font-bold ${accent ?? "text-foreground"}`}>{value}</p>
            <p className="mt-0.5 text-[11px] text-muted-foreground/70">{subtitle}</p>
          </div>
          <div className="rounded-lg bg-primary/8 p-2.5 text-primary/60 transition-colors group-hover:bg-primary/12 group-hover:text-primary">
            <Icon className="h-5 w-5" />
          </div>
        </div>
      </Card>
    </Link>
  );
}

export default function DashboardPage() {
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loading, setLoading] = useState(true);
  const [doctorLoading, setDoctorLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const toast = useToast();

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [s, j] = await Promise.all([
        api.system.status(),
        api.jobs.list({ limit: 8 }),
      ]);
      setStatus(s);
      setJobs(j);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
    const interval = setInterval(refresh, 10_000);
    return () => clearInterval(interval);
  }, [refresh]);

  async function handleDoctor() {
    setDoctorLoading(true);
    try {
      const res = await api.system.runDoctor();
      toast.success(`Doctor job started — job #${res.job_id}`);
    } finally {
      setDoctorLoading(false);
      refresh();
    }
  }

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Dashboard</h1>
          <p className="mt-0.5 text-sm text-muted-foreground">Runtime overview and quick actions</p>
        </div>
        <Button variant="outline" size="sm" onClick={refresh}>
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </Button>
      </div>

      {/* Error banner */}
      {error && (
        <div className="flex items-center gap-3 rounded-lg border border-red-800/50 bg-red-950/50 px-4 py-3">
          <AlertCircle className="h-4 w-4 shrink-0 text-red-400" />
          <div>
            <p className="text-sm font-medium text-red-300">Backend unreachable</p>
            <p className="text-xs text-red-400/70">Check that the backend server is running on the configured port.</p>
          </div>
        </div>
      )}

      {/* Loading state */}
      {loading && !status && <SkeletonGrid count={4} />}

      {/* Stat cards */}
      {status && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <StatCard
            title="Characters"
            value={status.character_count}
            subtitle="identities initialized"
            icon={Users}
            href="/characters"
          />
          <StatCard
            title="Active Jobs"
            value={status.active_jobs}
            subtitle="currently running"
            icon={Activity}
            href="/jobs?status=running"
            accent={status.active_jobs > 0 ? "text-primary" : undefined}
          />

          {/* System health */}
          <Card>
            <CardHeader>
              <CardTitle>System Health</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2.5">
              <StatusIndicator ok={status.comfyui_reachable} label="ComfyUI" />
              <StatusIndicator ok={status.runtime_root_exists} label="Runtime root" />
              <StatusIndicator ok={status.characters_dir_exists} label="Characters dir" />
            </CardContent>
          </Card>

          {/* Quick actions */}
          <Card>
            <CardHeader>
              <CardTitle>Quick Actions</CardTitle>
            </CardHeader>
            <CardContent className="space-y-1.5">
              <Button
                variant="outline"
                size="sm"
                className="w-full justify-start"
                onClick={handleDoctor}
                loading={doctorLoading}
              >
                <Stethoscope className="h-3.5 w-3.5" />
                Run Doctor
              </Button>
              <Link href="/stage1" className="block">
                <Button variant="ghost" size="sm" className="w-full justify-start">
                  <Search className="h-3.5 w-3.5" />
                  Stage 1 Discovery
                </Button>
              </Link>
              <Link href="/review" className="block">
                <Button variant="ghost" size="sm" className="w-full justify-start">
                  <ClipboardCheck className="h-3.5 w-3.5" />
                  Review Center
                </Button>
              </Link>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Recent jobs */}
      <Card>
        <CardHeader>
          <CardTitle>Recent Jobs</CardTitle>
          <Link href="/jobs">
            <Button variant="ghost" size="sm">
              <ListOrdered className="h-3.5 w-3.5" />
              All Jobs
            </Button>
          </Link>
        </CardHeader>
        <CardContent>
          {jobs.length === 0 && loading ? (
            <SkeletonTable rows={4} cols={5} />
          ) : jobs.length === 0 ? (
            <EmptyState
              icon={ListOrdered}
              title="No jobs yet"
              description="Jobs will appear here once you start running pipeline stages."
            />
          ) : (
            <div className="overflow-x-auto -mx-5">
              <table className="w-full text-[13px]">
                <thead>
                  <tr className="border-b border-border text-left">
                    <th className="pb-3 pl-5 pr-4 text-xs font-medium text-muted-foreground">#</th>
                    <th className="pb-3 pr-4 text-xs font-medium text-muted-foreground">Type</th>
                    <th className="pb-3 pr-4 text-xs font-medium text-muted-foreground hidden sm:table-cell">Character</th>
                    <th className="pb-3 pr-4 text-xs font-medium text-muted-foreground">Status</th>
                    <th className="pb-3 pr-4 text-xs font-medium text-muted-foreground hidden md:table-cell">Duration</th>
                    <th className="pb-3 pr-5 text-xs font-medium text-muted-foreground hidden lg:table-cell">Created</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.map((job, i) => (
                    <tr
                      key={job.id}
                      className={`border-b border-border/30 transition-colors hover:bg-accent/20 ${
                        i % 2 === 0 ? "" : "bg-muted/10"
                      }`}
                    >
                      <td className="py-2.5 pl-5 pr-4">
                        <Link href={`/jobs?id=${job.id}`} className="font-medium text-primary hover:underline">
                          {job.id}
                        </Link>
                      </td>
                      <td className="py-2.5 pr-4">
                        <span className="rounded bg-muted/50 px-1.5 py-0.5 font-mono text-xs text-muted-foreground">
                          {job.job_type}
                        </span>
                      </td>
                      <td className="py-2.5 pr-4 hidden sm:table-cell">
                        {job.character_id ? (
                          <Link href={`/characters/${job.character_id}`} className="text-foreground hover:text-primary">
                            {job.character_id}
                          </Link>
                        ) : (
                          <span className="text-muted-foreground/50">—</span>
                        )}
                      </td>
                      <td className="py-2.5 pr-4">
                        <JobStatusBadge status={job.status} />
                      </td>
                      <td className="py-2.5 pr-4 text-muted-foreground hidden md:table-cell">
                        {elapsed(job.started_at, job.finished_at)}
                      </td>
                      <td className="py-2.5 pr-5 text-muted-foreground/70 hidden lg:table-cell">
                        {formatDate(job.created_at)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
