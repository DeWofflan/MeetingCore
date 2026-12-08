export type CheckStatus = "ok" | "warn" | "error";

export interface GpuInfo {
  detected: boolean;
  name: string | null;
  total_vram_mb: number | null;
  free_vram_mb: number | null;
  driver_version: string | null;
}

export interface HardwareProfile {
  tier_level: number;
  tier_id: "gpu_none" | "gpu_mid_sequential" | "gpu_high";
  tier_label: string;
  sequential_loading: boolean;
  recommended_whisper: string;
  whisper_alternatives: string[];
  compute_type: string;
  execution_mode: string;
  system_ram_total_mb: number;
  system_ram_available_mb: number;
  gpu: GpuInfo;
  notes: string;
}

export interface PreflightCheckItem {
  id: string;
  label: string;
  status: CheckStatus;
  summary: string;
  detail: string | null;
  remediation: string | null;
}

export interface PreflightReport {
  status: CheckStatus;
  timestamp_utc: string;
  checks: PreflightCheckItem[];
  hardware: HardwareProfile;
  recommendations: string[];
}

export type SourceType = "live_dual_track" | "uploaded_file";

export type JobStatus =
  | "RECORDING"
  | "PAUSED"
  | "QUEUED"
  | "PROCESSING_AUDIO"
  | "READY_FOR_AGENT"
  | "ANALYZING"
  | "STAGING_READY"
  | "CANCELLED"
  | "FAILED";

export interface Job {
  id: string;
  title: string;
  source_type: SourceType;
  status: JobStatus;
  audio_dir: string | null;
  mic_path: string | null;
  loopback_path: string | null;
  merged_path: string | null;
  duration_sec: number;
  progress: number;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface AudioDeviceInfo {
  index: number;
  name: string;
  kind: "microphone" | "loopback";
  channels: number;
  default_sample_rate: number;
  host_api: string;
  is_default: boolean;
}

export interface AudioDevicesResponse {
  backend_available: boolean;
  microphones: AudioDeviceInfo[];
  loopbacks: AudioDeviceInfo[];
  error: string | null;
}

export interface RecorderStatus {
  state: "idle" | "recording" | "paused";
  job_id: string | null;
  title: string | null;
  mic_device_index: number | null;
  loopback_device_index: number | null;
  elapsed_sec: number;
  mic_chunks: number;
  loopback_chunks: number;
  error: string | null;
}

export interface SpeakerProfile {
  id: string;
  name: string;
  embedding_file: string;
  sample_duration_sec: number;
  sample_count: number;
  created_at: string;
  updated_at: string;
}

export interface TranscriptSegment {
  start: number;
  end: number;
  timestamp_str: string;
  speaker: string;
  confidence: number;
  channel: string;
  text: string;
}

export interface TranscriptDocument {
  job_id: string;
  language: string;
  duration_sec: number;
  hardware_tier: string;
  model_used: string;
  segments: TranscriptSegment[];
}
