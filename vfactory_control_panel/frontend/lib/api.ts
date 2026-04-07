import type { Character, Job, Review, SystemStatus, CheckpointEntry, DoctorResult, RuntimeInfo, ConfigFile, ModelStatus, BootstrapStatus, ActionSpec, OpsJob } from "./types";

const API_BASE =
  (typeof process !== "undefined" ? process.env.NEXT_PUBLIC_API_URL : undefined) ??
  "http://localhost:7860";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 60_000);
  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "unknown error");
      // Sanitize error: strip file paths that may leak server internals
      const safeText = text.replace(/\/[\w./-]+/g, "[path]").slice(0, 500);
      throw new Error(`${res.status} ${res.statusText}: ${safeText}`);
    }
    return res.json() as Promise<T>;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(`Request to ${path} timed out after 60s`);
    }
    throw err;
  } finally {
    clearTimeout(timeout);
  }
}

export const api = {
  system: {
    status: () => req<SystemStatus>("/api/system/status"),
    models: () => req<{ checkpoints: CheckpointEntry[] }>("/api/system/models"),
    generationConfig: () => req<Record<string, unknown>>("/api/system/generation-config"),
    runDoctor: () => req<{ job_id: number; status: string }>("/api/system/doctor/run", { method: "POST" }),
  },

  characters: {
    list: () => req<Character[]>("/api/characters"),
    create: (data: { char_id: string; description?: string; trigger_token?: string }) =>
      req<Character>("/api/characters", { method: "POST", body: JSON.stringify(data) }),
    get: (id: string) => req<Character>(`/api/characters/${id}`),
    update: (id: string, data: Partial<Character>) =>
      req<Character>(`/api/characters/${id}`, {
        method: "PATCH",
        body: JSON.stringify(data),
      }),
    delete: (id: string) =>
      req<{ deleted: boolean; character_id: string }>(`/api/characters/${id}`, { method: "DELETE" }),
    masterFace: (id: string) =>
      req<{ character_id: string; master_face: import("./types").ArtifactImage | null }>(
        `/api/characters/${id}/master-face`
      ),
    artifacts: (id: string, stage: string) =>
      req<{ stage: string; character_id: string; count: number; artifacts: import("./types").ArtifactImage[] }>(
        `/api/characters/${id}/artifacts/${stage}`
      ),
    configRaw: (id: string) =>
      req<{ character_id: string; content: string }>(`/api/characters/${id}/config/raw`),
    saveConfigRaw: (id: string, content: string) =>
      req<{ success: boolean; character_id: string }>(`/api/characters/${id}/config/raw`, {
        method: "PUT",
        body: JSON.stringify({ content }),
      }),
  },

  jobs: {
    list: (params?: { limit?: number; character_id?: string; job_type?: string; status?: string }) => {
      const q = new URLSearchParams(
        Object.fromEntries(
          Object.entries(params ?? {}).filter(([, v]) => v != null).map(([k, v]) => [k, String(v)])
        )
      ).toString();
      return req<Job[]>(`/api/jobs${q ? "?" + q : ""}`);
    },
    get: (id: number) => req<Job>(`/api/jobs/${id}`),
    logs: (id: number) => req<{ job_id: number; logs: string }>(`/api/jobs/${id}/logs`),
    cancel: (id: number) => req<{ cancelled: boolean }>(`/api/jobs/${id}/cancel`, { method: "POST" }),
    active: () => req<Job[]>("/api/jobs/active"),
    artifacts: (id: number) =>
      req<{
        job_id: number;
        output_path: string;
        artifacts: import("./types").ArtifactImage[];
        groups: Record<string, import("./types").ArtifactImage[]>;
        count: number;
      }>(`/api/jobs/${id}/artifacts`),
    cleanLogs: () =>
      req<{ deleted: number; skipped: number; total: number }>("/api/jobs/clean-logs", { method: "POST" }),
    cleanOld: (keep?: number) =>
      req<{ deleted_jobs: number; deleted_logs: number; deleted_reviews: number }>(
        `/api/jobs/clean-old${keep != null ? `?keep=${keep}` : ""}`,
        { method: "POST" }
      ),
  },

  stage1: {
    run: (data: {
      character_id: string;
      count?: number;
      shortlist_count?: number;
      backend?: string;
      mode?: string;
      checkpoint?: string;
      seed?: number;
      mini?: boolean;
      with_preview?: boolean;
    }) => req<{ job_id: number; status: string; command: string }>("/api/stage1/run", { method: "POST", body: JSON.stringify(data) }),
    selectMaster: (data: { character_id: string; filename: string }) =>
      req<{ success: boolean; character_id: string; filename: string }>("/api/stage1/select-master", {
        method: "POST",
        body: JSON.stringify(data),
      }),
    candidates: (charId: string) =>
      req<{
        character_id: string;
        count: number;
        candidates: import("./types").ArtifactImage[];
        master_face: import("./types").ArtifactImage | null;
        manifest_summary: Record<string, string | null> | null;
      }>(`/api/stage1/candidates/${charId}`),
    results: (charId: string) =>
      req<{
        character_id: string;
        count: number;
        artifacts: import("./types").ArtifactImage[];
        master_face: import("./types").ArtifactImage | null;
      }>(`/api/stage1/results/${charId}`),
  },

  stage2: {
    run: (data: { character_id: string }) =>
      req<{ job_id: number; status: string; command: string }>("/api/stage2/run", { method: "POST", body: JSON.stringify(data) }),
    compare: (data: { character_id: string; backends?: string; angles?: string }) =>
      req<{ job_id: number; status: string; command: string }>("/api/stage2/compare", { method: "POST", body: JSON.stringify(data) }),
    results: (charId: string) =>
      req<{
        character_id: string;
        canonical: { count: number; paths: string[] };
        compare: { count: number; paths: string[] };
      }>(`/api/stage2/results/${charId}`),
  },

  stage3: {
    run: (data: {
      character_id: string;
      mini?: boolean;
      max_samples?: number;
      profiles?: string;
      preset?: string;
      checkpoint?: string;
    }) => req<{ job_id: number; status: string; command: string }>("/api/stage3/run", { method: "POST", body: JSON.stringify(data) }),
    score: (data: { character_id: string }) =>
      req<{ job_id: number; status: string; command: string }>("/api/stage3/score", { method: "POST", body: JSON.stringify(data) }),
    export: (data: { character_id: string }) =>
      req<{ job_id: number; status: string; command: string }>("/api/stage3/export", { method: "POST", body: JSON.stringify(data) }),
    results: (charId: string) =>
      req<{
        character_id: string;
        expansion: { count: number; paths: string[] };
        exported: { count: number; paths: string[] };
      }>(`/api/stage3/results/${charId}`),
  },

  runtime: {
    info: () => req<RuntimeInfo>("/api/runtime/info"),
    configs: () => req<ConfigFile[]>("/api/runtime/configs"),
    getConfig: (name: string) =>
      req<{ name: string; filename: string; content: string }>(`/api/runtime/configs/${name}`),
    saveConfig: (name: string, content: string) =>
      req<{ success: boolean; name: string }>(`/api/runtime/configs/${name}`, {
        method: "PUT",
        body: JSON.stringify({ content }),
      }),
    doctorLatest: () => req<DoctorResult>("/api/system/doctor/latest"),
    runDoctor: () => req<{ job_id: number; status: string }>("/api/system/doctor/run", { method: "POST" }),
    modelsStatus: () => req<ModelStatus>("/api/runtime/models/status"),
    installModel: (relPath: string) =>
      req<{ job_id: number; status: string }>("/api/runtime/models/install", {
        method: "POST",
        body: JSON.stringify({ rel_path: relPath }),
      }),
  },

  operations: {
    bootstrapStatus: () => req<BootstrapStatus>("/api/operations/bootstrap/status"),
    listActions: () => req<ActionSpec[]>("/api/operations/actions"),
    runAction: (id: string) =>
      req<{ job_id: number; status: string; action: string; label: string; command: string }>(
        `/api/operations/actions/${id}`, { method: "POST" }
      ),
    recentJobs: () => req<OpsJob[]>("/api/operations/jobs/recent"),
  },

  reviews: {
    list: () => req<Review[]>("/api/reviews"),
    pendingJobs: () => req<Job[]>("/api/reviews/pending-jobs"),
    getForJob: (jobId: number) => req<Review>(`/api/reviews/${jobId}`),
    submit: (data: {
      job_id: number;
      verdict: string;
      reviewer?: string;
      notes?: string;
      summary?: string;
    }) => req<Review>("/api/reviews", { method: "POST", body: JSON.stringify(data) }),
  },
};
