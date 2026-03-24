"use client";

import { useState } from "react";
import { X, Maximize2, Star, CheckCircle } from "lucide-react";
import { cn, assetUrl } from "@/lib/utils";
import { Button } from "./button";
import type { ArtifactImage } from "@/lib/types";

// ── Lightbox ──────────────────────────────────────────────────────────

function Lightbox({
  image,
  onClose,
}: {
  image: ArtifactImage;
  onClose: () => void;
}) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/90"
      onClick={onClose}
    >
      <button
        className="absolute right-4 top-4 rounded bg-zinc-800 p-1.5 text-zinc-300 hover:bg-zinc-700"
        onClick={onClose}
      >
        <X className="h-5 w-5" />
      </button>
      <div className="flex max-h-[90vh] max-w-[90vw] flex-col items-center gap-3" onClick={(e) => e.stopPropagation()}>
        <img
          src={assetUrl(image.url)}
          alt={image.name}
          className="max-h-[80vh] max-w-[85vw] rounded object-contain shadow-2xl"
        />
        <div className="flex items-center gap-3 text-xs text-zinc-400">
          <span className="font-mono">{image.name}</span>
          {image.shortlisted && (
            <span className="flex items-center gap-1 rounded bg-emerald-900/60 px-2 py-0.5 text-emerald-300">
              <Star className="h-3 w-3" /> shortlisted
            </span>
          )}
          {image.backend && (
            <span className="rounded bg-zinc-800 px-2 py-0.5">{image.backend}</span>
          )}
          {image.quality_score != null && (
            <span className="rounded bg-zinc-800 px-2 py-0.5">
              q={image.quality_score.toFixed(2)}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

// ── Candidate card ────────────────────────────────────────────────────

function CandidateCard({
  image,
  onEnlarge,
  onSelectMaster,
  selectingName,
}: {
  image: ArtifactImage;
  onEnlarge: () => void;
  onSelectMaster?: (img: ArtifactImage) => void;
  selectingName?: string | null;
}) {
  const isSelecting = selectingName === image.name;
  return (
    <div
      className={cn(
        "group relative flex flex-col overflow-hidden rounded border transition-colors",
        image.is_master
          ? "border-emerald-500 bg-emerald-950/30"
          : "border-border bg-card hover:border-zinc-500"
      )}
    >
      {/* Master badge */}
      {image.is_master && (
        <div className="absolute left-1.5 top-1.5 z-10 flex items-center gap-1 rounded bg-emerald-600 px-1.5 py-0.5 text-[10px] font-bold text-white">
          <CheckCircle className="h-3 w-3" /> MASTER
        </div>
      )}
      {/* Shortlist badge */}
      {image.shortlisted && !image.is_master && (
        <div className="absolute left-1.5 top-1.5 z-10 rounded bg-indigo-700 px-1.5 py-0.5 text-[10px] font-medium text-indigo-100">
          ★ SL
        </div>
      )}

      {/* Thumbnail */}
      <div
        className="relative cursor-pointer overflow-hidden bg-black/20"
        style={{ paddingBottom: "100%", position: "relative" }}
        onClick={onEnlarge}
      >
        <img
          src={assetUrl(image.url)}
          alt={image.name}
          loading="lazy"
          className="absolute inset-0 h-full w-full object-cover transition-transform duration-150 group-hover:scale-105"
        />
        <div className="absolute inset-0 flex items-center justify-center bg-black/0 opacity-0 transition-opacity group-hover:bg-black/30 group-hover:opacity-100">
          <Maximize2 className="h-6 w-6 text-white drop-shadow" />
        </div>
      </div>

      {/* Metadata */}
      <div className="flex flex-col gap-1 px-2 py-1.5">
        <p className="truncate font-mono text-[10px] text-muted-foreground" title={image.name}>
          {image.name}
        </p>
        <div className="flex flex-wrap gap-1">
          {image.quality_score != null && (
            <span className="rounded bg-muted px-1 py-0.5 text-[9px] text-muted-foreground">
              q={image.quality_score.toFixed(2)}
            </span>
          )}
          {image.backend && (
            <span className="rounded bg-muted px-1 py-0.5 text-[9px] text-muted-foreground">
              {image.backend}
            </span>
          )}
          {image.cluster_id != null && (
            <span className="rounded bg-muted px-1 py-0.5 text-[9px] text-muted-foreground">
              c{image.cluster_id}
            </span>
          )}
        </div>
        {onSelectMaster && !image.is_master && (
          <Button
            variant="secondary"
            size="sm"
            className="mt-1 h-6 w-full text-[10px]"
            onClick={() => onSelectMaster(image)}
            loading={isSelecting}
            disabled={!!selectingName}
          >
            Select as Master
          </Button>
        )}
      </div>
    </div>
  );
}

// ── Main gallery ──────────────────────────────────────────────────────

interface ImageGalleryProps {
  images: ArtifactImage[];
  onSelectMaster?: (img: ArtifactImage) => Promise<void>;
  className?: string;
  columns?: number;
}

export function ImageGallery({
  images,
  onSelectMaster,
  className,
  columns = 4,
}: ImageGalleryProps) {
  const [lightbox, setLightbox] = useState<ArtifactImage | null>(null);
  const [selectingName, setSelectingName] = useState<string | null>(null);

  async function handleSelectMaster(img: ArtifactImage) {
    if (!onSelectMaster) return;
    setSelectingName(img.name);
    try {
      await onSelectMaster(img);
    } finally {
      setSelectingName(null);
    }
  }

  if (images.length === 0) {
    return (
      <div className={cn("py-8 text-center text-xs text-muted-foreground", className)}>
        No images found.
      </div>
    );
  }

  const gridClass: Record<number, string> = {
    3: "grid-cols-3",
    4: "grid-cols-2 sm:grid-cols-3 xl:grid-cols-4",
    5: "grid-cols-2 sm:grid-cols-4 xl:grid-cols-5",
    6: "grid-cols-3 sm:grid-cols-4 xl:grid-cols-6",
  };

  return (
    <>
      <div className={cn(`grid gap-2 ${gridClass[columns] ?? "grid-cols-4"}`, className)}>
        {images.map((img) => (
          <CandidateCard
            key={img.path}
            image={img}
            onEnlarge={() => setLightbox(img)}
            onSelectMaster={onSelectMaster ? handleSelectMaster : undefined}
            selectingName={selectingName}
          />
        ))}
      </div>
      {lightbox && <Lightbox image={lightbox} onClose={() => setLightbox(null)} />}
    </>
  );
}

// ── Simple read-only gallery (no select-master) ────────────────────────

export function ArtifactGallery({
  images,
  columns = 4,
  className,
}: {
  images: ArtifactImage[];
  columns?: number;
  className?: string;
}) {
  return <ImageGallery images={images} columns={columns} className={className} />;
}

// ── Grouped gallery ────────────────────────────────────────────────────

export function GroupedGallery({
  groups,
  className,
}: {
  groups: Record<string, ArtifactImage[]>;
  className?: string;
}) {
  const [lightbox, setLightbox] = useState<ArtifactImage | null>(null);

  const sortedGroups = Object.entries(groups).sort(([a], [b]) => a.localeCompare(b));

  if (sortedGroups.length === 0) {
    return (
      <div className="py-8 text-center text-xs text-muted-foreground">No images found.</div>
    );
  }

  return (
    <>
      <div className={cn("space-y-6", className)}>
        {sortedGroups.map(([group, imgs]) => (
          <div key={group}>
            <h4 className="mb-2 text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
              {group === "_root" ? "Root" : group}
              <span className="ml-2 font-normal">({imgs.length})</span>
            </h4>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 xl:grid-cols-5">
              {imgs.map((img) => (
                <div
                  key={img.path}
                  className="group relative cursor-pointer overflow-hidden rounded border border-border bg-card"
                  onClick={() => setLightbox(img)}
                >
                  <div style={{ paddingBottom: "100%", position: "relative" }}>
                    <img
                      src={assetUrl(img.url)}
                      alt={img.name}
                      loading="lazy"
                      className="absolute inset-0 h-full w-full object-cover transition-transform group-hover:scale-105"
                    />
                  </div>
                  <p className="truncate px-1.5 py-1 font-mono text-[9px] text-muted-foreground">
                    {img.name}
                  </p>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
      {lightbox && <Lightbox image={lightbox} onClose={() => setLightbox(null)} />}
    </>
  );
}
