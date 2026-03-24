"use client";

import { useEffect, useState, Suspense, useCallback } from "react";
import { useSearchParams } from "next/navigation";
import { api } from "@/lib/api";
import type { Character, Job, ArtifactImage } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input, Select } from "@/components/ui/input";
import { JobStatusBadge } from "@/components/ui/badge";
import { ImageGallery } from "@/components/ui/image-gallery";
import { elapsed, formatDate, assetUrl } from "@/lib/utils";
import { RefreshCw, CheckCircle, AlertCircle } from "lucide-react";
import { useToast } from "@/components/ui/toast";
import Link from "next/link";

const BACKENDS = ["", "sdxl_discovery", "flux_discovery", "stylegan_ffhq"];
const MODES = ["", "single", "diversity_first", "description_first", "hybrid"];

function Stage1Inner() {
  const searchParams = useSearchParams();

  const [chars, setChars] = useState<Character[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [runLoading, setRunLoading] = useState(false);

  // Run form
  const [form, setForm] = useState({
    character_id: searchParams.get("char") ?? "",
    count: "0",
    shortlist_count: "0",
    backend: "",
    mode: "",
    checkpoint: "",
    seed: "0",
    mini: false,
    with_preview: false,
  });

  // Results section
  const [resultsChar, setResultsChar] = useState(searchParams.get("char") ?? "");
  const [candidates, setCandidates] = useState<ArtifactImage[]>([]);
  const [masterFace, setMasterFace] = useState<ArtifactImage | null>(null);
  const [manifestSummary, setManifestSummary] = useState<Record<string, string | null> | null>(null);
  const [resultsLoading, setResultsLoading] = useState(false);
  const [selectMsg, setSelectMsg] = useState<string | null>(null);
  const toast = useToast();

  function setField(k: string, v: string | boolean) {
    setForm((p) => ({ ...p, [k]: v }));
  }

  const loadJobs = useCallback(async () => {
    const j = await api.jobs.list({ job_type: "stage1_discovery", limit: 20 });
    setJobs(j);
  }, []);

  useEffect(() => {
    api.characters.list().then(setChars);
    loadJobs();
  }, [loadJobs]);

  async function handleRun() {
    setRunLoading(true);
    try {
      const res = await api.stage1.run({
        character_id: form.character_id,
        count: parseInt(form.count) || 0,
        shortlist_count: parseInt(form.shortlist_count) || 0,
        backend: form.backend,
        mode: form.mode,
        checkpoint: form.checkpoint,
        seed: parseInt(form.seed) || 0,
        mini: form.mini,
        with_preview: form.with_preview,
      });
      setSelectMsg(`Job #${res.job_id} started`);
      setTimeout(() => setSelectMsg(null), 3000);
      loadJobs();
      // Auto-set results to this character
      setResultsChar(form.character_id);
    } catch (e) {
      toast.error(`${e}`);
    } finally {
      setRunLoading(false);
    }
  }

  async function loadResults() {
    if (!resultsChar) return;
    setResultsLoading(true);
    setSelectMsg(null);
    try {
      const res = await api.stage1.candidates(resultsChar);
      setCandidates(res.candidates);
      setMasterFace(res.master_face);
      setManifestSummary(res.manifest_summary);
    } finally {
      setResultsLoading(false);
    }
  }

  useEffect(() => {
    if (resultsChar) loadResults();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resultsChar]);

  async function handleSelectMaster(img: ArtifactImage) {
    if (!resultsChar) return;
    try {
      await api.stage1.selectMaster({ character_id: resultsChar, filename: img.name });
      setSelectMsg(`Master face selected: ${img.name}`);
      loadResults();
    } catch (e) {
      toast.error(`${e}`);
    }
  }

  const shortlistedCount = candidates.filter((c) => c.shortlisted).length;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Stage 1 — Discovery</h1>
        <p className="text-xs text-muted-foreground">Generate identity-discovery candidates</p>
      </div>

      {/* Run + Recent jobs */}
      <div className="grid grid-cols-2 gap-4">
        <Card>
          <CardHeader><CardTitle>Run Controls</CardTitle></CardHeader>
          <CardContent className="space-y-3">
            <div>
              <label className="mb-1 block text-[11px] text-muted-foreground">Character *</label>
              <Select value={form.character_id} onChange={(e) => setField("character_id", e.target.value)}>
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
                    form.mini && form.count === "4"
                      ? "border-primary bg-primary/10 text-primary"
                      : "border-border bg-card text-muted-foreground hover:bg-accent"
                  }`}
                  onClick={() => { setField("mini", true); setField("count", "4"); setField("shortlist_count", "2"); }}
                >
                  Quick Test
                  <span className="block text-[9px] font-normal opacity-70">4 images</span>
                </button>
                <button
                  className={`rounded border px-2 py-1.5 text-[10px] font-medium transition-colors ${
                    !form.mini && form.count === "12"
                      ? "border-primary bg-primary/10 text-primary"
                      : "border-border bg-card text-muted-foreground hover:bg-accent"
                  }`}
                  onClick={() => { setField("mini", false); setField("count", "12"); setField("shortlist_count", "4"); }}
                >
                  Light Run
                  <span className="block text-[9px] font-normal opacity-70">12 images</span>
                </button>
                <button
                  className={`rounded border px-2 py-1.5 text-[10px] font-medium transition-colors ${
                    !form.mini && form.count === "0"
                      ? "border-primary bg-primary/10 text-primary"
                      : "border-border bg-card text-muted-foreground hover:bg-accent"
                  }`}
                  onClick={() => { setField("mini", false); setField("count", "0"); setField("shortlist_count", "0"); }}
                >
                  Full Run
                  <span className="block text-[9px] font-normal opacity-70">64 images (cfg)</span>
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Sample count (0=cfg default)</label>
                <Input type="number" value={form.count} onChange={(e) => setField("count", e.target.value)} min={0} />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Shortlist (0=cfg default)</label>
                <Input type="number" value={form.shortlist_count} onChange={(e) => setField("shortlist_count", e.target.value)} min={0} />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Backend</label>
                <Select value={form.backend} onChange={(e) => setField("backend", e.target.value)}>
                  {BACKENDS.map((b) => <option key={b} value={b}>{b || "(config default)"}</option>)}
                </Select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Mode</label>
                <Select value={form.mode} onChange={(e) => setField("mode", e.target.value)}>
                  {MODES.map((m) => <option key={m} value={m}>{m || "(config default)"}</option>)}
                </Select>
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Checkpoint override</label>
                <Input value={form.checkpoint} onChange={(e) => setField("checkpoint", e.target.value)} placeholder="config default" />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">Seed (0=auto)</label>
                <Input type="number" value={form.seed} onChange={(e) => setField("seed", e.target.value)} />
              </div>
            </div>
            <div className="flex items-center gap-4 text-xs">
              <label className="flex cursor-pointer items-center gap-1.5">
                <input type="checkbox" checked={form.mini} onChange={(e) => setField("mini", e.target.checked)} />
                <span>Mini batch (separate output dir)</span>
              </label>
              <label className="flex cursor-pointer items-center gap-1.5">
                <input type="checkbox" checked={form.with_preview} onChange={(e) => setField("with_preview", e.target.checked)} />
                <span>With preview</span>
              </label>
            </div>
            <Button className="w-full" onClick={handleRun} loading={runLoading} disabled={!form.character_id}>
              {form.mini ? "Run Quick Discovery" : `Run Stage 1 Discovery (${form.count === "0" ? "64" : form.count} images)`}
            </Button>
            {selectMsg && (
              <p className="text-xs text-emerald-400">{selectMsg}</p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Recent Stage 1 Jobs</CardTitle>
            <div className="flex gap-2">
              <Button variant="ghost" size="sm" onClick={loadJobs}>
                <RefreshCw className="h-3 w-3" />
              </Button>
              <Link href="/jobs?job_type=stage1_discovery" className="text-xs text-primary hover:underline">All →</Link>
            </div>
          </CardHeader>
          <CardContent>
            {jobs.length === 0 ? (
              <p className="text-xs text-muted-foreground">No jobs yet.</p>
            ) : (
              <div className="space-y-2">
                {jobs.map((job) => (
                  <div key={job.id} className="flex items-center justify-between rounded border border-border/50 bg-muted/30 px-3 py-2 text-xs">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-muted-foreground">#{job.id}</span>
                      <span>{job.character_id ?? "—"}</span>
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

      {/* Results / gallery */}
      <Card>
        <CardHeader>
          <CardTitle>Stage 1 Results</CardTitle>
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
            <p className="py-4 text-xs text-muted-foreground">Select a character above to view candidates.</p>
          )}

          {resultsChar && resultsLoading && (
            <p className="py-4 text-xs text-muted-foreground">Loading…</p>
          )}

          {resultsChar && !resultsLoading && candidates.length === 0 && (
            <p className="py-4 text-xs text-muted-foreground">
              No candidates found. Run Stage 1 first.
            </p>
          )}

          {candidates.length > 0 && (
            <div className="space-y-5">
              {/* Manifest summary */}
              {manifestSummary && (
                <div className="flex flex-wrap gap-3 rounded border border-border bg-muted/30 p-3 text-[11px]">
                  {Object.entries(manifestSummary).filter(([, v]) => v).map(([k, v]) => (
                    <span key={k} className="text-muted-foreground">
                      <span className="text-foreground">{k.replace(/_/g, " ")}</span>: {v}
                    </span>
                  ))}
                </div>
              )}

              {/* Master face banner */}
              {masterFace && (
                <div className="flex items-center gap-4 rounded border border-emerald-700 bg-emerald-950/30 p-3">
                  <img
                    src={assetUrl(masterFace.url)}
                    alt="master"
                    className="h-16 w-16 rounded object-cover"
                  />
                  <div>
                    <div className="flex items-center gap-2">
                      <CheckCircle className="h-4 w-4 text-emerald-400" />
                      <span className="text-sm font-medium text-emerald-300">Master face selected</span>
                    </div>
                    <p className="mt-0.5 font-mono text-xs text-muted-foreground">{masterFace.name}</p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      Ready to run <Link href={`/stage2?char=${resultsChar}`} className="text-primary hover:underline">Stage 2 →</Link>
                    </p>
                  </div>
                </div>
              )}

              {!masterFace && (
                <div className="flex items-center gap-2 rounded border border-amber-800 bg-amber-950/30 p-3 text-xs text-amber-300">
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  No master face selected yet. Click "Select as Master" on a candidate below.
                </div>
              )}

              {/* Stats */}
              <div className="flex items-center gap-4 text-xs text-muted-foreground">
                <span>{candidates.length} candidates</span>
                {shortlistedCount > 0 && (
                  <span className="text-indigo-400">{shortlistedCount} shortlisted ★</span>
                )}
              </div>

              {/* Gallery */}
              <ImageGallery
                images={candidates}
                onSelectMaster={handleSelectMaster}
                columns={5}
              />
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

export default function Stage1Page() {
  return (
    <Suspense fallback={<p className="p-4 text-xs text-muted-foreground">Loading…</p>}>
      <Stage1Inner />
    </Suspense>
  );
}
