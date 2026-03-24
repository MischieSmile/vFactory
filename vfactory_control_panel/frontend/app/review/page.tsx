"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { Job, Review, ArtifactImage } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/input";
import { JobStatusBadge, ReviewBadge } from "@/components/ui/badge";
import { GroupedGallery } from "@/components/ui/image-gallery";
import { formatDate } from "@/lib/utils";
import { RefreshCw, CheckCircle, XCircle, FlaskConical, AlertTriangle } from "lucide-react";
import { useToast } from "@/components/ui/toast";

const VERDICTS = [
  { value: "promote",      label: "Promote Candidate", icon: CheckCircle,  color: "text-emerald-400" },
  { value: "keep_testing", label: "Keep Testing",      icon: FlaskConical, color: "text-blue-400" },
  { value: "reject",       label: "Reject Visually",   icon: XCircle,      color: "text-red-400" },
  { value: "blocked",      label: "Blocked",           icon: AlertTriangle, color: "text-amber-400" },
] as const;

export default function ReviewPage() {
  const [pendingJobs, setPendingJobs] = useState<Job[]>([]);
  const [reviews, setReviews] = useState<Review[]>([]);
  const [selectedJob, setSelectedJob] = useState<Job | null>(null);
  const [verdict, setVerdict] = useState("");
  const [notes, setNotes] = useState("");
  const [summary, setSummary] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState(false);
  const toast = useToast();

  // Artifact state for selected job
  const [artifactGroups, setArtifactGroups] = useState<Record<string, ArtifactImage[]>>({});
  const [artifactsLoading, setArtifactsLoading] = useState(false);

  async function load() {
    const [pending, revs] = await Promise.all([
      api.reviews.pendingJobs(),
      api.reviews.list(),
    ]);
    setPendingJobs(pending as Job[]);
    setReviews(revs);
  }

  useEffect(() => { load(); }, []);

  function selectJob(job: Job) {
    setSelectedJob(job);
    setVerdict("");
    setNotes("");
    setSummary("");
    setSubmitted(false);
    setArtifactGroups({});

    if (job.output_path) {
      setArtifactsLoading(true);
      api.jobs.artifacts(job.id)
        .then((r) => setArtifactGroups(r.groups ?? {}))
        .catch(() => {})
        .finally(() => setArtifactsLoading(false));
    }
  }

  async function handleSubmit() {
    if (!selectedJob || !verdict) return;
    setSubmitting(true);
    try {
      await api.reviews.submit({
        job_id: selectedJob.id,
        verdict,
        notes: notes || undefined,
        summary: summary || undefined,
      });
      setSubmitted(true);
      setTimeout(() => {
        setSelectedJob(null);
        load();
      }, 1000);
    } catch (e) {
      toast.error(`${e}`);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-lg font-semibold">Review Center</h1>
          <p className="text-xs text-muted-foreground">Human verdict for completed jobs</p>
        </div>
        <Button variant="ghost" size="sm" onClick={load}>
          <RefreshCw className="mr-1.5 h-3 w-3" />
          Refresh
        </Button>
      </div>

      <div className="grid grid-cols-3 gap-4">
        {/* Pending jobs */}
        <div className="col-span-1 space-y-2">
          <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
            Pending Review ({pendingJobs.length})
          </p>
          {pendingJobs.length === 0 ? (
            <div className="rounded border border-border bg-card p-6 text-center">
              <CheckCircle className="mx-auto mb-2 h-5 w-5 text-emerald-500/50" />
              <p className="text-xs text-muted-foreground">All caught up</p>
              <p className="mt-0.5 text-[10px] text-muted-foreground/60">No jobs pending review</p>
            </div>
          ) : (
            pendingJobs.map((job) => (
              <button
                key={job.id}
                onClick={() => selectJob(job)}
                className={`w-full rounded border text-left p-3 text-xs transition-colors ${
                  selectedJob?.id === job.id
                    ? "border-primary bg-primary/10"
                    : "border-border bg-card hover:bg-accent/30"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-muted-foreground">#{job.id}</span>
                  <JobStatusBadge status={job.status} />
                </div>
                <p className="mt-1 font-medium">{job.job_type}</p>
                {job.character_id && (
                  <p className="text-muted-foreground">{job.character_id}</p>
                )}
                <p className="mt-1 text-muted-foreground text-[11px]">
                  Finished: {formatDate(job.finished_at)}
                </p>
              </button>
            ))
          )}
        </div>

        {/* Review panel */}
        <div className="col-span-2">
          {!selectedJob ? (
            <Card className="flex h-full items-center justify-center">
              <p className="text-xs text-muted-foreground">Select a job to review</p>
            </Card>
          ) : (
            <Card>
              <CardHeader>
                <CardTitle>
                  Job #{selectedJob.id} — {selectedJob.job_type}
                  {selectedJob.character_id && ` / ${selectedJob.character_id}`}
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                {selectedJob.output_path && (
                  <div className="rounded border border-border bg-muted/30 p-2 text-[11px] text-muted-foreground">
                    <span className="font-medium">Output: </span>
                    <code>{selectedJob.output_path}</code>
                  </div>
                )}

                {/* Artifact gallery */}
                {artifactsLoading && (
                  <p className="text-xs text-muted-foreground">Loading artifacts…</p>
                )}
                {!artifactsLoading && Object.keys(artifactGroups).length > 0 && (
                  <div>
                    <p className="mb-2 text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
                      Output Artifacts
                    </p>
                    <GroupedGallery groups={artifactGroups} />
                  </div>
                )}
                {!artifactsLoading && selectedJob.output_path && Object.keys(artifactGroups).length === 0 && (
                  <p className="text-xs text-muted-foreground">No image artifacts found in output directory.</p>
                )}

                {/* Verdict selector */}
                <div>
                  <p className="mb-2 text-[11px] text-muted-foreground uppercase tracking-widest font-semibold">
                    Verdict *
                  </p>
                  <div className="grid grid-cols-2 gap-2">
                    {VERDICTS.map(({ value, label, icon: Icon, color }) => (
                      <button
                        key={value}
                        onClick={() => setVerdict(value)}
                        className={`flex items-center gap-2 rounded border px-3 py-2.5 text-xs text-left transition-colors ${
                          verdict === value
                            ? "border-primary bg-primary/10 text-foreground"
                            : "border-border bg-card hover:bg-accent/30 text-muted-foreground"
                        }`}
                      >
                        <Icon className={`h-3.5 w-3.5 shrink-0 ${color}`} />
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <label className="mb-1 block text-[11px] text-muted-foreground">Notes</label>
                  <Textarea
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                    placeholder="Observations, issues, what to try next…"
                    rows={3}
                  />
                </div>

                <div>
                  <label className="mb-1 block text-[11px] text-muted-foreground">Summary</label>
                  <Textarea
                    value={summary}
                    onChange={(e) => setSummary(e.target.value)}
                    placeholder="One-line summary for the record…"
                    rows={2}
                  />
                </div>

                {submitted ? (
                  <div className="flex items-center gap-2 rounded bg-emerald-900/30 p-3 text-xs text-emerald-400">
                    <CheckCircle className="h-4 w-4" />
                    Review submitted successfully
                  </div>
                ) : (
                  <Button
                    className="w-full"
                    onClick={handleSubmit}
                    loading={submitting}
                    disabled={!verdict}
                  >
                    Submit Review
                  </Button>
                )}
              </CardContent>
            </Card>
          )}
        </div>
      </div>

      {/* Review history */}
      {reviews.length > 0 && (
        <Card>
          <CardHeader><CardTitle>Review History</CardTitle></CardHeader>
          <CardContent>
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-border text-left text-muted-foreground">
                  <th className="pb-2 pr-4 font-medium">Job</th>
                  <th className="pb-2 pr-4 font-medium">Reviewer</th>
                  <th className="pb-2 pr-4 font-medium">Verdict</th>
                  <th className="pb-2 pr-4 font-medium">Notes</th>
                  <th className="pb-2 font-medium">Date</th>
                </tr>
              </thead>
              <tbody>
                {reviews.map((r) => (
                  <tr key={r.id} className="border-b border-border/50">
                    <td className="py-2 pr-4 font-mono text-muted-foreground">#{r.job_id}</td>
                    <td className="py-2 pr-4">{r.reviewer}</td>
                    <td className="py-2 pr-4"><ReviewBadge verdict={r.verdict} /></td>
                    <td className="py-2 pr-4 text-muted-foreground max-w-xs truncate">{r.notes ?? "—"}</td>
                    <td className="py-2 text-muted-foreground">{formatDate(r.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
