export type JobStatus = "queued" | "running" | "finished" | "failed" | "cancelled" | "timeout";
export type ReviewVerdict = "promote" | "keep_testing" | "reject" | "blocked" | "pending";

export interface ArtifactImage {
  path: string;
  url: string;
  name: string;
  stem?: string;
  // Stage 1 specific
  is_master?: boolean;
  shortlisted?: boolean;
  cluster_id?: number | null;
  face_score?: number | null;
  quality_score?: number | null;
  backend?: string | null;
  // Grouped gallery
  group?: string;
  rel?: string;
}

export interface Job {
  id: number;
  job_type: string;
  character_id: string | null;
  status: JobStatus;
  command: string;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  log_path: string | null;
  output_path: string | null;
  review_status: string;
  exit_code: number | null;
}

export interface Character {
  id: string;
  description: string | null;
  pipeline_state: string | null;
  checkpoint: string | null;
  created_at: string | null;
  trigger_token?: string | null;
  config_raw?: Record<string, unknown>;
  dirs?: Record<string, { path: string; exists: boolean; image_count: number }>;
}

export interface SystemStatus {
  comfyui_reachable: boolean;
  runtime_root_exists: boolean;
  characters_dir_exists: boolean;
  character_count: number;
  active_jobs: number;
}

export interface Review {
  id: number;
  job_id: number;
  reviewer: string;
  verdict: ReviewVerdict;
  notes: string | null;
  summary: string | null;
  created_at: string | null;
}

export interface CheckpointEntry {
  role: string;
  name: string;
}

export interface ConfigFile {
  name: string;
  filename: string;
  exists: boolean;
  size_bytes: number;
}

export interface RuntimeInfo {
  runtime_root: string;
  runtime_root_exists: boolean;
  configs_path: string;
  configs_path_exists: boolean;
  characters_path: string;
  characters_path_exists: boolean;
  vfactory_cmd: string;
  configs: ConfigFile[];
}

export interface DoctorCheckItem {
  status: "ok" | "warn" | "fail";
  text: string;
  hint?: string;
}

export interface DoctorSection {
  name: string;
  items: DoctorCheckItem[];
  summary_line: string | null;
}

export interface BootstrapBlocker {
  name: string;
  reason: string;
  install_hint: string;
}

export interface StageReadiness {
  ready: boolean;
  blockers: BootstrapBlocker[];
}

export interface BootstrapStatus {
  comfyui_reachable: boolean;
  stage1: StageReadiness;
  stage2: StageReadiness;
  stage3: StageReadiness;
  scoring: StageReadiness;
  optional_missing: ModelEntry[];
  next_action: string;
  next_hint: string;
  model_summary: {
    total: number;
    installed: number;
    missing: number;
    models_dir: string;
    models_dir_exists: boolean;
  };
}

export interface ActionSpec {
  id: string;
  label: string;
  description: string;
  warning: string | null;
  group: string;
}

export interface OpsJob {
  id: number;
  job_type: string;
  status: string;
  exit_code: number | null;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  log_path: string | null;
}

export interface ModelEntry {
  name: string;
  category: string;
  rel_path: string;
  installed: boolean;
  size_mb: number | null;
  roles: string[];
  tags: string[];
  source_url: string;
  note: string;
  priority: string;
}

export interface ModelStatus {
  models_dir: string;
  models_dir_exists: boolean;
  total: number;
  installed: number;
  missing: number;
  entries: ModelEntry[];
}

export interface DoctorResult {
  found: boolean;
  job: {
    id: number;
    status: string;
    exit_code: number | null;
    started_at: string | null;
    finished_at: string | null;
  } | null;
  raw_output: string | null;
  sections: DoctorSection[];
}
