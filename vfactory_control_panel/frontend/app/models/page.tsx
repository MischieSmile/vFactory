"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { ModelStatus, ModelEntry } from "@/lib/types";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { RefreshCw, CheckCircle, XCircle, HardDrive } from "lucide-react";

const CATEGORY_LABELS: Record<string, string> = {
  checkpoint:        "Checkpoints",
  vae:               "VAE",
  instantid:         "InstantID",
  insightface:       "InsightFace",
  insightface_onnx:  "InsightFace ONNX (antelopev2)",
  stylegan:          "StyleGAN3",
  flux_clip:         "Flux — CLIP",
  flux_t5:           "Flux — T5",
  flux_vae:          "Flux — VAE",
};

const CATEGORY_ORDER = [
  "checkpoint", "vae", "flux_clip", "flux_t5", "flux_vae",
  "instantid", "insightface", "insightface_onnx", "stylegan",
];

function TagBadge({ tag }: { tag: string }) {
  const colors: Record<string, string> = {
    active:       "bg-emerald-900/40 text-emerald-300 border-emerald-800/50",
    default:      "bg-blue-900/40 text-blue-300 border-blue-800/50",
    fallback:     "bg-zinc-800 text-zinc-400 border-zinc-700",
    optional:     "bg-zinc-800 text-zinc-500 border-zinc-700",
    ab_test:      "bg-indigo-900/40 text-indigo-300 border-indigo-800/50",
    unconfigured: "bg-amber-900/40 text-amber-300 border-amber-800/50",
    installed:    "bg-zinc-800 text-zinc-400 border-zinc-700",
  };
  return (
    <span className={`rounded border px-1.5 py-0.5 text-[9px] font-medium ${colors[tag] ?? "bg-zinc-800 text-zinc-400 border-zinc-700"}`}>
      {tag}
    </span>
  );
}

function ModelRow({ entry }: { entry: ModelEntry }) {
  return (
    <tr className="border-b border-border/40 hover:bg-muted/20">
      <td className="py-2 pr-3">
        {entry.installed
          ? <CheckCircle className="h-3.5 w-3.5 text-emerald-400" />
          : <XCircle className="h-3.5 w-3.5 text-red-500/70" />
        }
      </td>
      <td className="py-2 pr-4">
        <div className="font-mono text-xs text-foreground">{entry.name}</div>
        {entry.note && (
          <div className="text-[10px] text-muted-foreground">{entry.note}</div>
        )}
      </td>
      <td className="py-2 pr-4 font-mono text-[10px] text-muted-foreground">
        {entry.rel_path}
      </td>
      <td className="py-2 pr-4 text-[10px] text-muted-foreground">
        {entry.size_mb != null ? `${entry.size_mb} MB` : entry.installed ? "?" : "—"}
      </td>
      <td className="py-2 pr-4">
        <div className="flex flex-wrap gap-1">
          {entry.tags.map((t) => <TagBadge key={t} tag={t} />)}
        </div>
      </td>
      <td className="py-2 text-[10px] text-muted-foreground max-w-[180px]">
        <div className="truncate" title={entry.roles.join(", ")}>
          {entry.roles.join(", ") || "—"}
        </div>
      </td>
    </tr>
  );
}

function CategorySection({ category, entries }: { category: string; entries: ModelEntry[] }) {
  const installedCount = entries.filter((e) => e.installed).length;
  const label = CATEGORY_LABELS[category] ?? category;

  return (
    <div>
      <div className="mb-2 flex items-center gap-3">
        <h3 className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
          {label}
        </h3>
        <span className="text-[10px] text-muted-foreground">
          <span className={installedCount === entries.length ? "text-emerald-400" : "text-amber-400"}>
            {installedCount}/{entries.length}
          </span> installed
        </span>
      </div>
      <table className="w-full">
        <thead>
          <tr className="border-b border-border text-left text-[10px] text-muted-foreground">
            <th className="pb-1.5 pr-3 w-6"></th>
            <th className="pb-1.5 pr-4">Name</th>
            <th className="pb-1.5 pr-4">Path</th>
            <th className="pb-1.5 pr-4">Size</th>
            <th className="pb-1.5 pr-4">Tags</th>
            <th className="pb-1.5">Roles</th>
          </tr>
        </thead>
        <tbody>
          {entries.map((e) => <ModelRow key={e.rel_path} entry={e} />)}
        </tbody>
      </table>
    </div>
  );
}

export default function ModelsPage() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [loading, setLoading] = useState(true);

  async function load() {
    setLoading(true);
    try {
      setStatus(await api.runtime.modelsStatus());
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { load(); }, []);

  // Group entries by category in display order
  const grouped: Record<string, ModelEntry[]> = {};
  for (const entry of status?.entries ?? []) {
    (grouped[entry.category] ??= []).push(entry);
  }
  const orderedCategories = [
    ...CATEGORY_ORDER.filter((c) => grouped[c]),
    ...Object.keys(grouped).filter((c) => !CATEGORY_ORDER.includes(c)),
  ];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <HardDrive className="h-4 w-4 text-muted-foreground" />
          <div>
            <h1 className="text-lg font-semibold">Model Manager</h1>
            <p className="text-xs text-muted-foreground">Configured vs installed runtime assets</p>
          </div>
        </div>
        <Button variant="ghost" size="sm" onClick={load} disabled={loading}>
          <RefreshCw className={`mr-1.5 h-3 w-3 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </Button>
      </div>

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

      {loading && <p className="text-xs text-muted-foreground">Loading…</p>}

      {!loading && status && orderedCategories.length > 0 && (
        <Card>
          <CardContent className="space-y-8 pt-6">
            {orderedCategories.map((cat) => (
              <CategorySection key={cat} category={cat} entries={grouped[cat]} />
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
