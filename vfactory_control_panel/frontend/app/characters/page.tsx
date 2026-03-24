"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { api } from "@/lib/api";
import type { Character } from "@/lib/types";
import { PipelineStateBadge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input, Textarea, Label } from "@/components/ui/input";
import { Dialog, DialogBody, DialogFooter } from "@/components/ui/dialog";
import { SkeletonTable } from "@/components/ui/skeleton";
import { EmptyState } from "@/components/ui/empty-state";
import { PipelineProgress } from "@/components/ui/pipeline-progress";
import { useToast } from "@/components/ui/toast";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import {
  RefreshCw, ChevronRight, Users, Plus, Trash2,
} from "lucide-react";

function CreateCharacterDialog({
  open,
  onCreated,
  onClose,
}: {
  open: boolean;
  onCreated: (char: Character) => void;
  onClose: () => void;
}) {
  const [charId, setCharId] = useState("");
  const [description, setDescription] = useState("");
  const [triggerToken, setTriggerToken] = useState("");
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const toast = useToast();

  function handleIdChange(val: string) {
    const cleaned = val.toLowerCase().replace(/[^a-z0-9_-]/g, "_").slice(0, 64);
    setCharId(cleaned);
    if (!triggerToken || triggerToken === charId) {
      setTriggerToken(cleaned);
    }
  }

  async function handleCreate() {
    if (!charId.trim()) return;
    setCreating(true);
    setError(null);
    try {
      const char = await api.characters.create({
        char_id: charId.trim(),
        description: description.trim() || undefined,
        trigger_token: triggerToken.trim() || undefined,
      });
      toast.success(`Character "${charId}" created`);
      onCreated(char);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      if (msg.includes("409")) {
        setError(`Character "${charId}" already exists.`);
      } else {
        setError(msg);
      }
    } finally {
      setCreating(false);
    }
  }

  return (
    <Dialog open={open} onClose={onClose} title="New Character" description="Create a new identity for the generation pipeline">
      <DialogBody className="space-y-4">
        <div>
          <Label htmlFor="new-char-id">Character ID *</Label>
          <Input
            id="new-char-id"
            value={charId}
            onChange={(e) => handleIdChange(e.target.value)}
            placeholder="e.g. alice, subject_01, face_john"
            autoFocus
          />
          <p className="mt-1.5 text-[11px] text-muted-foreground/60">
            Lowercase alphanumeric, hyphens, underscores. Used as directory name.
          </p>
        </div>

        <div>
          <Label htmlFor="new-char-desc">Description</Label>
          <Textarea
            id="new-char-desc"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="A 25-year-old woman with light brown hair, green eyes, and freckles..."
            rows={3}
          />
          <p className="mt-1.5 text-[11px] text-muted-foreground/60">
            Physical features used for Stage 1 discovery prompt generation.
          </p>
        </div>

        <div>
          <Label htmlFor="new-char-trigger">Trigger Token</Label>
          <Input
            id="new-char-trigger"
            value={triggerToken}
            onChange={(e) => setTriggerToken(e.target.value)}
            placeholder="Auto-generated from ID"
          />
          <p className="mt-1.5 text-[11px] text-muted-foreground/60">
            LoRA trigger token for training. Defaults to character ID.
          </p>
        </div>

        {error && (
          <div className="rounded-lg border border-red-800/50 bg-red-950/40 px-3 py-2.5 text-xs text-red-300">
            {error}
          </div>
        )}
      </DialogBody>
      <DialogFooter>
        <Button variant="ghost" size="sm" onClick={onClose}>
          Cancel
        </Button>
        <Button size="sm" onClick={handleCreate} loading={creating} disabled={!charId.trim()}>
          <Plus className="h-3.5 w-3.5" />
          Create Character
        </Button>
      </DialogFooter>
    </Dialog>
  );
}

function CharacterRow({ char, onDelete }: { char: Character; onDelete: (char: Character) => void }) {
  return (
    <div className="group flex items-center gap-4 rounded-lg border border-border bg-card p-4 shadow-sm transition-all hover:bg-accent/20 hover:border-primary/30 hover:shadow-md">
      <Link href={`/characters/${char.id}`} className="flex-1 min-w-0">
        <div className="flex items-center gap-3 flex-wrap">
          <span className="font-mono text-sm font-semibold text-foreground">{char.id}</span>
          <PipelineStateBadge state={char.pipeline_state} />
        </div>
        {char.description && (
          <p className="mt-1.5 truncate text-[13px] text-muted-foreground">
            {char.description}
          </p>
        )}
        <div className="mt-2.5">
          <PipelineProgress pipelineState={char.pipeline_state} characterId={char.id} compact />
        </div>
      </Link>
      <div className="flex items-center gap-3 shrink-0">
        {char.checkpoint && (
          <span className="hidden xl:inline-block max-w-[200px] truncate rounded-md bg-muted/50 px-2 py-0.5 font-mono text-[10px] text-muted-foreground">
            {char.checkpoint}
          </span>
        )}
        <button
          onClick={(e) => { e.preventDefault(); e.stopPropagation(); onDelete(char); }}
          className="rounded-md p-1.5 text-muted-foreground/40 hover:text-red-400 hover:bg-red-950/30 transition-colors opacity-0 group-hover:opacity-100"
          title="Delete character"
        >
          <Trash2 className="h-3.5 w-3.5" />
        </button>
        <Link href={`/characters/${char.id}`}>
          <ChevronRight className="h-4 w-4 text-muted-foreground/40 transition-all group-hover:text-primary group-hover:translate-x-0.5" />
        </Link>
      </div>
    </div>
  );
}

export default function CharactersPage() {
  const [chars, setChars] = useState<Character[]>([]);
  const [loading, setLoading] = useState(true);
  const [showCreate, setShowCreate] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<Character | null>(null);
  const [deleting, setDeleting] = useState(false);
  const toast = useToast();

  const load = useCallback(async () => {
    setLoading(true);
    try {
      setChars(await api.characters.list());
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  function handleCreated(char: Character) {
    setShowCreate(false);
    setChars((prev) => [char, ...prev]);
  }

  async function handleDelete() {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      await api.characters.delete(deleteTarget.id);
      toast.success(`Character "${deleteTarget.id}" deleted`);
      setChars((prev) => prev.filter((c) => c.id !== deleteTarget.id));
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error(msg);
    } finally {
      setDeleting(false);
      setDeleteTarget(null);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Characters</h1>
          <p className="mt-0.5 text-sm text-muted-foreground">
            {chars.length > 0
              ? `${chars.length} character${chars.length !== 1 ? "s" : ""} initialized`
              : "Manage synthetic identity characters"}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={load}>
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </Button>
          <Button size="sm" onClick={() => setShowCreate(true)}>
            <Plus className="h-3.5 w-3.5" />
            New Character
          </Button>
        </div>
      </div>

      {loading ? (
        <SkeletonTable rows={5} cols={4} />
      ) : chars.length === 0 ? (
        <EmptyState
          icon={Users}
          title="No characters yet"
          description="Create your first character to start the identity generation pipeline."
          action={
            <Button size="sm" onClick={() => setShowCreate(true)}>
              <Plus className="h-3.5 w-3.5" />
              Create First Character
            </Button>
          }
        />
      ) : (
        <div className="space-y-2">
          {chars.map((c) => (
            <CharacterRow key={c.id} char={c} onDelete={setDeleteTarget} />
          ))}
        </div>
      )}

      <CreateCharacterDialog
        open={showCreate}
        onCreated={handleCreated}
        onClose={() => setShowCreate(false)}
      />

      <ConfirmDialog
        open={!!deleteTarget}
        onClose={() => setDeleteTarget(null)}
        onConfirm={handleDelete}
        title={`Delete "${deleteTarget?.id}"?`}
        description="This will permanently delete the character directory and all generated artifacts. This cannot be undone."
        confirmText="Delete Character"
        variant="destructive"
        loading={deleting}
      />
    </div>
  );
}
