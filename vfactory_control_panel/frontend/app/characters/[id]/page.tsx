"use client";

import { useEffect, useState } from "react";
import { useParams } from "next/navigation";
import Link from "next/link";
import { api } from "@/lib/api";
import type { Character, ArtifactImage } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { PipelineStateBadge } from "@/components/ui/badge";
import { ArtifactGallery } from "@/components/ui/image-gallery";
import { Textarea } from "@/components/ui/input";
import { assetUrl } from "@/lib/utils";
import { ChevronLeft, ChevronDown, ChevronRight, Save, CheckCircle, AlertCircle } from "lucide-react";
import { PipelineProgress } from "@/components/ui/pipeline-progress";

export default function CharacterDetailPage() {
  const { id } = useParams<{ id: string }>();
  const [char, setChar] = useState<Character | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [edit, setEdit] = useState({ description: "", checkpoint: "", trigger_token: "" });
  const [saved, setSaved] = useState(false);

  const [masterFace, setMasterFace] = useState<ArtifactImage | null>(null);
  const [candidates, setCandidates] = useState<ArtifactImage[]>([]);

  // Raw YAML editor
  const [rawOpen, setRawOpen] = useState(false);
  const [rawContent, setRawContent] = useState("");
  const [rawDirty, setRawDirty] = useState(false);
  const [rawSaving, setRawSaving] = useState(false);
  const [rawMsg, setRawMsg] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    if (!id) return;
    api.characters.get(id).then((c) => {
      setChar(c);
      setEdit({
        description: c.description ?? "",
        checkpoint: c.checkpoint ?? "",
        trigger_token: c.trigger_token ?? "",
      });
    }).finally(() => setLoading(false));

    api.characters.masterFace(id).then((r) => setMasterFace(r.master_face));
    api.stage1.candidates(id).then((r) => setCandidates(r.candidates.slice(0, 6))).catch(() => {});
    api.characters.configRaw(id).then((r) => setRawContent(r.content)).catch(() => {});
  }, [id]);

  async function handleSave() {
    setSaving(true);
    try {
      const updated = await api.characters.update(id, {
        description: edit.description || undefined,
        checkpoint: edit.checkpoint || undefined,
        trigger_token: edit.trigger_token || undefined,
      });
      setChar(updated);
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } finally {
      setSaving(false);
    }
  }

  async function handleRawSave() {
    setRawSaving(true);
    setRawMsg(null);
    try {
      await api.characters.saveConfigRaw(id, rawContent);
      setRawDirty(false);
      setRawMsg({ ok: true, text: "Saved." });
      // Reload structured fields
      api.characters.get(id).then((c) => {
        setChar(c);
        setEdit({ description: c.description ?? "", checkpoint: c.checkpoint ?? "", trigger_token: c.trigger_token ?? "" });
      });
      setTimeout(() => setRawMsg(null), 3000);
    } catch (e) {
      setRawMsg({ ok: false, text: `Save failed: ${e}` });
    } finally {
      setRawSaving(false);
    }
  }

  if (loading) return <p className="text-xs text-muted-foreground">Loading…</p>;
  if (!char) return <p className="text-sm text-red-400">Character not found.</p>;

  const dirs = char.dirs ?? {};

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <Link href="/characters" className="text-muted-foreground hover:text-foreground">
          <ChevronLeft className="h-4 w-4" />
        </Link>
        <div>
          <h1 className="text-lg font-semibold font-mono">{char.id}</h1>
          <p className="text-xs text-muted-foreground">Character detail</p>
        </div>
        <div className="ml-auto">
          <PipelineStateBadge state={char.pipeline_state} />
        </div>
      </div>

      {/* Pipeline progress */}
      <PipelineProgress
        pipelineState={char.pipeline_state}
        characterId={char.id}
      />

      {/* Master face */}
      {masterFace ? (
        <div className="flex items-center gap-4 rounded border border-emerald-700 bg-emerald-950/30 p-3">
          <img
            src={assetUrl(masterFace.url)}
            alt="master"
            className="h-20 w-20 rounded object-cover shrink-0"
          />
          <div>
            <div className="flex items-center gap-2">
              <CheckCircle className="h-4 w-4 text-emerald-400" />
              <span className="text-sm font-medium text-emerald-300">Master face selected</span>
            </div>
            <p className="mt-0.5 font-mono text-xs text-muted-foreground">{masterFace.name}</p>
            <div className="mt-2 flex gap-2">
              <Link href={`/stage1?char=${id}`}>
                <Button variant="secondary" size="sm">View Stage 1</Button>
              </Link>
              <Link href={`/stage2?char=${id}`}>
                <Button size="sm">Run Stage 2 →</Button>
              </Link>
            </div>
          </div>
        </div>
      ) : (
        <div className="flex items-center gap-3 rounded border border-amber-800 bg-amber-950/30 p-3 text-xs text-amber-300">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>No master face selected. </span>
          <Link href={`/stage1?char=${id}`} className="text-primary hover:underline">
            Run Stage 1 →
          </Link>
        </div>
      )}

      {/* Stage 1 candidate mini-gallery */}
      {candidates.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Stage 1 Candidates (top 6)</CardTitle>
            <Link href={`/stage1?char=${id}`} className="text-xs text-primary hover:underline">
              View all →
            </Link>
          </CardHeader>
          <CardContent>
            <ArtifactGallery images={candidates} columns={6} />
          </CardContent>
        </Card>
      )}

      <div className="grid grid-cols-2 gap-4">
        {/* Artifact directories */}
        <Card>
          <CardHeader><CardTitle>Artifact Directories</CardTitle></CardHeader>
          <CardContent className="space-y-1.5">
            {Object.entries(dirs).map(([key, info]) => (
              <div key={key} className="flex items-center justify-between text-xs">
                <span className="text-muted-foreground">{key.replace(/_/g, " ")}</span>
                <span className={info.exists ? "text-foreground" : "text-zinc-600"}>
                  {info.exists ? `${info.image_count} imgs` : "not found"}
                </span>
              </div>
            ))}
            {Object.keys(dirs).length === 0 && (
              <p className="text-xs text-muted-foreground">No directories tracked.</p>
            )}
          </CardContent>
        </Card>

        {/* Editable config */}
        <Card>
          <CardHeader>
            <CardTitle>Config</CardTitle>
            <div className="flex items-center gap-2">
              {saved && <span className="text-xs text-emerald-400">Saved</span>}
              <Button size="sm" onClick={handleSave} loading={saving}>
                <Save className="mr-1.5 h-3 w-3" />
                Save
              </Button>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            <div>
              <label className="mb-1 block text-[11px] text-muted-foreground">Description</label>
              <Input
                value={edit.description}
                onChange={(e) => setEdit((p) => ({ ...p, description: e.target.value }))}
                placeholder="Character description…"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-muted-foreground">Active Checkpoint</label>
              <Input
                value={edit.checkpoint}
                onChange={(e) => setEdit((p) => ({ ...p, checkpoint: e.target.value }))}
                placeholder="e.g. RealVisXL_V5.0_fp16.safetensors"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] text-muted-foreground">Trigger Token</label>
              <Input
                value={edit.trigger_token}
                onChange={(e) => setEdit((p) => ({ ...p, trigger_token: e.target.value }))}
                placeholder="LoRA trigger token…"
              />
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Quick actions */}
      <Card>
        <CardHeader><CardTitle>Quick Launch</CardTitle></CardHeader>
        <CardContent className="flex flex-wrap gap-2">
          <Link href={`/stage1?char=${id}`}>
            <Button variant="secondary" size="sm">Stage 1 Discovery</Button>
          </Link>
          <Link href={`/stage2?char=${id}`}>
            <Button variant="secondary" size="sm">Stage 2 Identity Pack</Button>
          </Link>
          <Link href={`/stage2?char=${id}&mode=compare`}>
            <Button variant="secondary" size="sm">Stage 2 Compare</Button>
          </Link>
          <Link href={`/stage3?char=${id}`}>
            <Button variant="secondary" size="sm">Stage 3 Expansion</Button>
          </Link>
          <Link href={`/review`}>
            <Button variant="secondary" size="sm">Review Center</Button>
          </Link>
        </CardContent>
      </Card>

      {/* Raw YAML editor */}
      <Card>
        <CardHeader>
          <button
            className="flex items-center gap-2 text-sm font-semibold"
            onClick={() => setRawOpen((p) => !p)}
          >
            {rawOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            Raw character.yaml
            {rawDirty && <span className="text-[10px] font-normal text-amber-400">• unsaved</span>}
          </button>
          {rawOpen && (
            <div className="flex items-center gap-2">
              {rawMsg && (
                <span className={`text-xs ${rawMsg.ok ? "text-emerald-400" : "text-red-400"}`}>
                  {rawMsg.text}
                </span>
              )}
              <Button size="sm" onClick={handleRawSave} loading={rawSaving} disabled={!rawDirty}>
                <Save className="mr-1.5 h-3 w-3" />
                Save
              </Button>
            </div>
          )}
        </CardHeader>
        {rawOpen && (
          <CardContent>
            <Textarea
              value={rawContent}
              onChange={(e) => { setRawContent(e.target.value); setRawDirty(true); }}
              rows={20}
              className="font-mono text-[11px]"
              spellCheck={false}
            />
          </CardContent>
        )}
      </Card>
    </div>
  );
}
