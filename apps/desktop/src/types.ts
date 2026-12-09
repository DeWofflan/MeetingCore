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
  active_stt_mode?: string;
  active_stt_provider?: string;
  active_stt_model?: string;
  active_stt_engine?: string;
  active_stt_summary?: string;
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

export interface AudioAppInfo {
  pid: number;
  process_name: string;
  display_name: string;
  window_title: string;
  is_known_comm_app: boolean;
}

export interface AudioApplicationsResponse {
  process_loopback_supported: boolean;
  apps: AudioAppInfo[];
  error: string | null;
}

export interface RecorderStatus {
  state: "idle" | "recording" | "paused";
  job_id: string | null;
  title: string | null;
  mic_device_index: number | null;
  loopback_device_index: number | null;
  capture_mode?: "process_loopback" | "device_loopback" | "mic_only" | "idle";
  target_process_id?: number | null;
  target_process_name?: string | null;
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

export interface SpeakerCandidate {
  candidate_id: string;
  source_speaker: string;
  suggested_name: string;
  confidence_label: "high" | "medium" | "low";
  evidence_type: "self_intro" | "address_response" | "context";
  evidence_timestamp: string;
  evidence_quote: string;
  acoustic_clean_seconds: number;
  acoustic_consistency: number;
  conflict_with_profile: string | null;
  acoustic_ready: boolean;
  status: "pending" | "approved" | "rejected";
}

export interface RematchMatchItem {
  job_id: string;
  title: string;
  matched_speaker: string;
  similarity: number;
  turn_count: number;
}

export interface RematchAllResponse {
  speaker_name: string;
  dry_run: boolean;
  matched_jobs_count: number;
  updated_jobs_count: number;
  matches: RematchMatchItem[];
}

export interface SpeakerHistoryHighlight {
  turn_id: string;
  start: number;
  timestamp_range: string;
  text: string;
}

export interface SpeakerHistoryMeeting {
  job_id: string;
  title: string;
  created_at: string;
  duration_sec: number;
  speaker_duration_sec: number;
  turn_count: number;
  highlights: SpeakerHistoryHighlight[];
}

export interface SpeakerHistoryResponse {
  speaker_name: string;
  total_meetings: number;
  total_duration_sec: number;
  total_turns: number;
  meetings: SpeakerHistoryMeeting[];
}

export interface TranscriptWord {
  word: string;
  start: number;
  end: number;
}

export interface TranscriptCorrection {
  original: string;
  corrected: string;
  reason: string;
}

export interface TranscriptSegment {
  start: number;
  end: number;
  timestamp_str: string;
  speaker: string;
  confidence: number;
  channel: string;
  text: string;
  words?: TranscriptWord[];
}

export interface TurnSubSegment {
  start: number;
  end: number;
  text: string;
  words?: TranscriptWord[];
}

export interface TranscriptTurn {
  turn_id: string;
  start: number;
  end: number;
  timestamp_range: string;
  speaker: string;
  avg_confidence: number;
  channel: string;
  raw_text: string;
  text: string;
  corrections: TranscriptCorrection[];
  segments?: TurnSubSegment[];
}

export interface TranscriptDocument {
  job_id: string;
  language: string;
  duration_sec: number;
  hardware_tier: string;
  model_used: string;
  stt_mode?: string;
  stt_provider?: string;
  stt_engine_used?: string;
  stt_fallback_used?: boolean;
  stt_fallback_reason?: string | null;
  fallback_reason?: string | null;
  repaired?: boolean;
  segments: TranscriptSegment[];
  turns?: TranscriptTurn[];
}

export type GapSeverity = "low" | "medium" | "high" | "critical";
export type GapCategory =
  | "missing_owner"
  | "missing_deadline"
  | "unresolved_conflict"
  | "ambiguous_decision"
  | "missing_context";

export interface GapItem {
  category: GapCategory;
  severity: GapSeverity;
  description: string;
  evidence_timestamp: string | null;
  suggested_question: string;
  related_agenda_id: string | null;
}

export interface SelfAuditCheck {
  criterion: string;
  passed: boolean;
  details: string;
}

export interface SelfAuditResult {
  passed: boolean;
  checked_against_transcript: boolean;
  checked_against_approved_context: boolean;
  checks: SelfAuditCheck[];
  gaps: GapItem[];
  contradictions: string[];
  warnings: string[];
  revised_notes: string | null;
}

export interface StagingAnalysisPayload {
  job_id: string;
  summary_md: string;
  tasks_md: string;
  gaps_md: string;
  gaps: GapItem[];
  self_audit: SelfAuditResult | null;
  files: Record<string, string>;
}

export interface PromotionResult {
  job_id: string;
  promoted_files: string[];
  destination_dir: string;
  git_committed: boolean;
  git_commit_sha: string | null;
  git_message: string | null;
}

export interface VaultConfig {
  vault_path: string;
  auto_git_commit: boolean;
  zones: string[];
}

export type SttMode = "local" | "remote_api";
export type SttProvider = "groq" | "cloudflare" | "openai_compatible" | "gemini";

export interface SttSettings {
  mode: SttMode;
  provider: SttProvider;
  model: string;
  base_url: string | null;
  account_id: string | null;
  language: string;
  vocabulary_prompt: string;
  fallback_to_local: boolean;
  room_acoustics_mode?: boolean;
  has_runtime_key?: boolean;
}

export type ByokProvider =
  | "groq"
  | "gemini"
  | "nvidia_nim"
  | "openai_compatible"
  | "ollama";

export interface ByokSettings {
  provider: ByokProvider;
  model: string;
  baseUrl: string;
  /** Held strictly in React memory for the active session; never persisted. */
  apiKey: string;
}

export interface RemoteInfo {
  lan_ip: string;
  port: number;
  remote_url: string;
  ws_url: string;
  remote_pin: string;
}

export interface BookmarkItem {
  id: string;
  job_id: string;
  timestamp_sec: number;
  timestamp_str: string;
  label: string;
  note: string;
  source: "desktop" | "remote";
  created_at: string;
}

export type ThemeMode = "charcoal" | "paper";

export type ToastTone = "info" | "success" | "error";

export interface ToastMessage {
  id: string;
  text: string;
  tone: ToastTone;
}

export type CopilotInsightCategory =
  | "perspective"
  | "contradiction"
  | "blind_spot"
  | "risk"
  | "question";

export type CopilotQuickAction =
  | "answer_last_question"
  | "alternative_view"
  | "clarify_decision";

export interface LiveTranscriptLine {
  id: string;
  timestamp_sec: number;
  timestamp_str: string;
  channel_label: "Sen" | "Karşı Taraf";
  text: string;
  detected_intro_name?: string | null;
}

export interface CopilotInsight {
  id: string;
  timestamp_sec: number;
  timestamp_str: string;
  category: CopilotInsightCategory;
  title: string;
  body: string;
  suggested_question: string;
  created_at: string;
}

export interface CopilotAnswer {
  id: string;
  timestamp_sec: number;
  timestamp_str: string;
  question: string;
  quick_action?: CopilotQuickAction | null;
  answer: string;
  created_at: string;
}

export interface CopilotConfig {
  enabled: boolean;
  proactive_enabled: boolean;
  pulse_interval_sec: 45 | 60 | 90;
}

export interface CopilotState {
  config: CopilotConfig;
  active_job_id: string | null;
  stt_status: string;
  stt_provider?: string;
  has_stt_key?: boolean;
  rolling_summary: string;
  live_lines: LiveTranscriptLine[];
  insights: CopilotInsight[];
  answers: CopilotAnswer[];
}

export interface CopilotNotesDocument {
  job_id: string;
  rolling_summary: string;
  insights: CopilotInsight[];
  answers: CopilotAnswer[];
  updated_at: string;
}
