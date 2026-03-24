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
import { RefreshCw } from "lucide-react";
import { useToast } from "@/components/ui/toast";
import Link from "next/link";

function Stage3Inner() {
  const searchParams = useSearchParams();
  const [chars, setChars] = useState<Character[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [charId, setCharId] = useState(searchParams.get("char") ?? "");
  const [mini, setMini] = useState(false);
  const [maxSamples, setMaxSamples] = useState("");
  const [profiles, setProfiles] = useState("");
  const [preset, setPreset] = useState("");
  const [checkpoint, setCheckpoint] = useState("");
  const [loading, setLoading] = useState<string | null>(null);
  const toast = useToast();

  // Results
  const [resultsChar, setResultsChar] = useState(searchParams.get("char") ?? "");
  const [artifacts, setArtifacts] = useState<ArtifactImage[]>([]);
  const [resultsLoading, setResultsLoading] = useState(false);
  const [resultsCounts, setResultsCounts] = useState<{ expansion: number; exported: number } | null>(null);

  const loadJobs = useCallback(() => {
    api.jobs.list({ limit: 20 }).then((j) =>
      setJobs(j.filter((x) => x.job_type.startsWith("stage3")))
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
        api.stage3.results(resultsChar),
        api.characters.artifacts(resultsChar, "stage3"),
      ]);
      setResultsCounts({ expansion: res.expansion.count, exported: res.exported.count });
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

  async function run(action: "expand" | "score" | "export") {
    setLoading(action);
    try {
      let res: { job_id: number; status: string; command: string };
      if (action === "expand") {
        res = await api.stage3.run({
          character_id: charId,
          mini,
          max_samples: maxSamples && !isNaN(Number(maxSamples)) ? parseInt(maxSamples, 10) : undefined,
          profiles: profiles || undefined,
          preset: preset || undefined,
          checkpoint: checkpoint || undefined,
        });
      } else if (action === "score") {
        res = await api.stage3.score({ character_id: charId });
      } else {
        res = await api.stage3.export({ character_id: charId });
      }
      toast.success(`Stage 3 ${action} started — job #${res.job_id}`);
      loadJobs();
      setResultsChar(charId);
    } catch (e) {
      toast.error(`${e}`);
    } finally {
      setLoading(null);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Stage 3 — Dataset Expansion</h1>
        <p className="text-xs text-muted-foreground">Generate training images, score, and export dataset</p>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <div className="space-y-4">
          <Card>
            <CardHeader><CardTitle>Expansion Settings</CardTitle></CardHeader>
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
              {/* Quick presets */}
              <div>
                <label className="mb-1.5 block text-[11px] text-muted-foreground">Preset</label>
                <div className="grid grid-cols-3 gap-1.5">
                  <button
                    className={`rounded border px-2 py-1.5 text-[10px] font-medium transition-colors ${
                      mini && maxSamples === "4"
                        ? "border-primary bg-primary/10 text-primary"
                        : "border-border bg-card text-muted-foreground hover:bg-accent"
                    }`}
                    onClick={() => { setMini(true); setMaxSamples("4"); }}
                  >
                    Quick Test
                    <span className="block text-[9px] font-normal opacity-70">4 samples</span>
                  </button>
                  <button
                    className={`rounded border px-2 py-1.5 text-[10px] font-medium transition-colors ${
                      !mini && maxSamples === "20"
                        ? "border-primary bg-primary/10 text-primary"
                        : "border-border bg-card text-muted-foreground hover:bg-accent"
                    }`}
                    onClick={() => { setMini(false); setMaxSamples("20"); }}
                  >
                    Light Run
                    <span className="block text-[9px] font-normal opacity-70">20 samples</span>
                  </button>
                  <button
                    className={`rounded border px-2 py-1.5 text-[10px] font-medium transition-colors ${
                      !mini && maxSamples === ""
                        ? "border-primary bg-primary/10 text-primary"
                        : "border-border bg-card text-muted-foreground hover:bg-accent"
                    }`}
                    onClick={() => { setMini(false); setMaxSamples(""); }}
                  >
                    Full Run
                    <span className="block text-[9px] font-normal opacity-70">all profiles</span>
                  </button>
                </div>
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Max samples</label>
                <Input
                  type="number"
                  value={maxSamples}
                  onChange={(e) => setMaxSamples(e.target.value)}
                  placeholder="blank = config default"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Profiles (comma-separated)</label>
                <Input
                  value={profiles}
                  onChange={(e) => setProfiles(e.target.value)}
                  placeholder="blank = all profiles"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Preset</label>
                <Input value={preset} onChange={(e) => setPreset(e.target.value)} placeholder="optional" />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Checkpoint override</label>
                <Input value={checkpoint} onChange={(e) => setCheckpoint(e.target.value)} placeholder="optional" />
              </div>
              <label className="flex items-center gap-1.5 text-xs cursor-pointer">
                <input type="checkbox" checked={mini} onChange={(e) => setMini(e.target.checked)} />
                <span>Mini batch (debug)</span>
              </label>
            </CardContent>
          </Card>

          <Card>
            <CardHeader><CardTitle>Actions</CardTitle></CardHeader>
            <CardContent className="space-y-2">
              <Button className="w-full" onClick={() => run("expand")} loading={loading === "expand"} disabled={!charId}>
                Run Dataset Expansion
              </Button>
              <Button variant="secondary" className="w-full" onClick={() => run("score")} loading={loading === "score"} disabled={!charId}>
                Score Images
              </Button>
              <Button variant="secondary" className="w-full" onClick={() => run("export")} loading={loading === "export"} disabled={!charId}>
                Export Dataset
              </Button>
              <p className="text-[11px] text-muted-foreground">
                Note: Review step is handled in <Link href="/review" className="text-primary hover:underline">Review Center</Link>.
              </p>
            </CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader>
            <CardTitle>Recent Stage 3 Jobs</CardTitle>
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
          <CardTitle>Stage 3 Results</CardTitle>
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
            <p className="py-4 text-xs text-muted-foreground">Select a character to view expansion results.</p>
          )}
          {resultsChar && resultsLoading && (
            <p className="py-4 text-xs text-muted-foreground">Loading…</p>
          )}
          {resultsChar && !resultsLoading && artifacts.length === 0 && (
            <p className="py-4 text-xs text-muted-foreground">
              No expansion images found. Run Stage 3 first.
            </p>
          )}
          {artifacts.length > 0 && (
            <div className="space-y-3">
              {resultsCounts && (
                <div className="flex gap-4 text-xs text-muted-foreground">
                  <span>Expanded: <span className="text-foreground">{resultsCounts.expansion}</span> images</span>
                  <span>Exported: <span className="text-foreground">{resultsCounts.exported}</span> images</span>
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

export default function Stage3Page() {
  return (
    <Suspense fallback={<p className="p-4 text-xs text-muted-foreground">Loading…</p>}>
      <Stage3Inner />
    </Suspense>
  );
}
