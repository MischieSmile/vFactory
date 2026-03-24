"use client";

import { useEffect, useState, useCallback, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { api } from "@/lib/api";
import type { Character, Job, ArtifactImage } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input, Select } from "@/components/ui/input";
import { JobStatusBadge } from "@/components/ui/badge";
import { ArtifactGallery } from "@/components/ui/image-gallery";
import { elapsed } from "@/lib/utils";
import { useToast } from "@/components/ui/toast";
import { RefreshCw } from "lucide-react";
import Link from "next/link";

function Stage2Inner() {
  const searchParams = useSearchParams();
  const initMode = searchParams.get("mode") === "compare" ? "compare" : "build";

  const [chars, setChars] = useState<Character[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [charId, setCharId] = useState(searchParams.get("char") ?? "");
  const [mode, setMode] = useState<"build" | "compare">(initMode);
  const [backends, setBackends] = useState("");
  const [angles, setAngles] = useState("");
  const [loading, setLoading] = useState(false);
  const toast = useToast();

  // Results state
  const [resultsChar, setResultsChar] = useState(searchParams.get("char") ?? "");
  const [artifacts, setArtifacts] = useState<ArtifactImage[]>([]);
  const [resultsLoading, setResultsLoading] = useState(false);
  const [resultsCounts, setResultsCounts] = useState<{ canonical: number; compare: number } | null>(null);

  const loadJobs = useCallback(() => {
    api.jobs.list({ limit: 20 }).then((j) =>
      setJobs(j.filter((x) => x.job_type.startsWith("stage2")))
    );
  }, []);

  useEffect(() => {
    api.characters.list().then(setChars);
    loadJobs();
  }, [loadJobs]);

  const loadResults = useCallback(async () => {
    if (!resultsChar) return;
    setResultsLoading(true);
    try {
      const [res, arts] = await Promise.all([
        api.stage2.results(resultsChar),
        api.characters.artifacts(resultsChar, "stage2"),
      ]);
      setResultsCounts({ canonical: res.canonical.count, compare: res.compare.count });
      setArtifacts(arts.artifacts);
    } catch {
      setArtifacts([]);
      setResultsCounts(null);
    } finally {
      setResultsLoading(false);
    }
  }, [resultsChar]);

  useEffect(() => {
    if (resultsChar) loadResults();
  }, [resultsChar, loadResults]);

  async function handleRun() {
    setLoading(true);
    try {
      if (mode === "build") {
        const res = await api.stage2.run({ character_id: charId });
        toast.success(`Stage 2 build started — job #${res.job_id}`);
      } else {
        const res = await api.stage2.compare({
          character_id: charId,
          backends: backends || undefined,
          angles: angles || undefined,
        });
        toast.success(`Stage 2 compare started — job #${res.job_id}`);
      }
      loadJobs();
      setResultsChar(charId);
    } catch (e) {
      toast.error(`${e}`);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Stage 2 — Identity Pack</h1>
        <p className="text-xs text-muted-foreground">Generate multi-angle identity reference pack</p>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <Card>
          <CardHeader>
            <CardTitle>Run Controls</CardTitle>
            <div className="flex gap-1">
              <Button
                variant={mode === "build" ? "default" : "secondary"}
                size="sm"
                onClick={() => setMode("build")}
              >
                Build Pack
              </Button>
              <Button
                variant={mode === "compare" ? "default" : "secondary"}
                size="sm"
                onClick={() => setMode("compare")}
              >
                Compare Backends
              </Button>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            <div>
              <label className="mb-1 block text-[11px] text-muted-foreground">Character *</label>
              <Select value={charId} onChange={(e) => setCharId(e.target.value)}>
                <option value="">Select character…</option>
                {chars.map((c) => (
                  <option key={c.id} value={c.id}>{c.id}</option>
                ))}
              </Select>
            </div>

            {mode === "compare" && (
              <>
                <div>
                  <label className="mb-1 block text-[11px] text-muted-foreground">
                    Backends (comma-separated, blank = all)
                  </label>
                  <Input
                    value={backends}
                    onChange={(e) => setBackends(e.target.value)}
                    placeholder="instantid_sdxl,pulid_flux"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-muted-foreground">
                    Angles (comma-separated, blank = all)
                  </label>
                  <Input
                    value={angles}
                    onChange={(e) => setAngles(e.target.value)}
                    placeholder="front,3quarter_left,profile_right"
                  />
                </div>
              </>
            )}

            {mode === "build" && (
              <div className="rounded border border-border bg-muted/30 p-3 text-xs text-muted-foreground">
                Builds the canonical multi-angle identity pack for the selected character.
                Requires master face to be selected first (Stage 1 complete).
              </div>
            )}

            <Button
              className="w-full"
              onClick={handleRun}
              loading={loading}
              disabled={!charId}
            >
              {mode === "build" ? "Build Identity Pack" : "Run Backend Compare"}
            </Button>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Recent Stage 2 Jobs</CardTitle>
            <Link href="/jobs" className="text-xs text-primary hover:underline">All →</Link>
          </CardHeader>
          <CardContent>
            {jobs.length === 0 ? (
              <p className="text-xs text-muted-foreground">No jobs yet.</p>
            ) : (
              <div className="space-y-2">
                {jobs.map((job) => (
                  <div key={job.id} className="flex items-center justify-between rounded border border-border/50 bg-muted/30 px-3 py-2 text-xs">
                    <div>
                      <span className="font-mono text-muted-foreground">#{job.id}</span>
                      <span className="ml-2 text-muted-foreground">{job.job_type}</span>
                      <span className="ml-2">{job.character_id ?? "—"}</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-muted-foreground">{elapsed(job.started_at, job.finished_at)}</span>
                      <JobStatusBadge status={job.status} />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      {/* Results gallery */}
      <Card>
        <CardHeader>
          <CardTitle>Stage 2 Results</CardTitle>
          <div className="flex items-center gap-2">
            <Select
              className="w-48"
              value={resultsChar}
              onChange={(e) => setResultsChar(e.target.value)}
            >
              <option value="">Select character…</option>
              {chars.map((c) => <option key={c.id} value={c.id}>{c.id}</option>)}
            </Select>
            <Button variant="secondary" size="sm" onClick={loadResults} loading={resultsLoading} disabled={!resultsChar}>
              <RefreshCw className="mr-1.5 h-3 w-3" />
              Reload
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          {!resultsChar && (
            <p className="py-4 text-xs text-muted-foreground">Select a character to view identity pack results.</p>
          )}
          {resultsChar && resultsLoading && (
            <p className="py-4 text-xs text-muted-foreground">Loading…</p>
          )}
          {resultsChar && !resultsLoading && artifacts.length === 0 && (
            <p className="py-4 text-xs text-muted-foreground">
              No identity pack images found. Run Stage 2 first.
            </p>
          )}
          {artifacts.length > 0 && (
            <div className="space-y-3">
              {resultsCounts && (
                <div className="flex gap-4 text-xs text-muted-foreground">
                  <span>Canonical: <span className="text-foreground">{resultsCounts.canonical}</span> images</span>
                  <span>Compare: <span className="text-foreground">{resultsCounts.compare}</span> images</span>
                </div>
              )}
              <ArtifactGallery images={artifacts} columns={5} />
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

export default function Stage2Page() {
  return (
    <Suspense fallback={<p className="p-4 text-xs text-muted-foreground">Loading…</p>}>
      <Stage2Inner />
    </Suspense>
  );
}
