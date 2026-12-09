import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { byokSecretKey, getSecret, isTauriRuntime } from "../keychain";
import LiveCopilotPanel from "./LiveCopilotPanel";
import type {
  AudioApplicationsResponse,
  AudioDevicesResponse,
  ByokSettings,
  CopilotNotesDocument,
  Job,
  JobStatus,
  RecorderStatus,
  RematchAllResponse,
  SpeakerCandidate,
  ToastTone,
  TranscriptCorrection,
  TranscriptDocument,
  TranscriptTurn,
} from "../types";

interface RecordQueueTabProps {
  engineUrl: string;
  connected: boolean;
  byokSettings: ByokSettings;
  onNotify: (text: string, tone?: ToastTone) => void;
  onRecordingStateChange: (recording: boolean) => void;
  onJobsUpdated: (jobs: Job[]) => void;
  pendingOpenJob?: { jobId: string; speakerFilter?: string } | null;
  onConsumedPendingOpenJob?: () => void;
}

const ACCEPTED_AUDIO = ".wav,.mp3,.m4a,.ogg,.flac";

const MINERAL_SPEAKER_COLORS = [
  "#7A9E8E", // adaçayı
  "#C9975B", // hardal / okre
  "#8B8FA8", // barut grisi
  "#C47864", // kil
  "#9D8298", // soluk erik
  "#7896A6", // taş mavisi
];

function speakerColor(name: string): string {
  let hash = 0;
  for (let i = 0; i < name.length; i += 1) {
    hash = (hash * 31 + name.charCodeAt(i)) >>> 0;
  }
  return MINERAL_SPEAKER_COLORS[hash % MINERAL_SPEAKER_COLORS.length];
}

function formatDuration(totalSec: number): string {
  const safe = Math.max(0, Math.floor(totalSec));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
}

function formatShortTime(sec: number): string {
  const safe = Math.max(0, Math.floor(sec));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
}

function humanStatusLabel(status: JobStatus): string {
  switch (status) {
    case "RECORDING":
      return "Kaydediliyor";
    case "PAUSED":
      return "Duraklatıldı";
    case "QUEUED":
      return "Sırada";
    case "PROCESSING_AUDIO":
      return "İşleniyor";
    case "READY_FOR_AGENT":
      return "Analize Hazır";
    case "ANALYZING":
      return "Analiz Ediliyor";
    case "STAGING_READY":
      return "Onay Bekliyor";
    case "CANCELLED":
      return "İptal Edildi";
    case "FAILED":
      return "Hata";
  }
}

function humanStatusClass(status: JobStatus): string {
  switch (status) {
    case "READY_FOR_AGENT":
    case "STAGING_READY":
      return "status-text-sage";
    case "RECORDING":
    case "FAILED":
      return "status-text-live";
    case "PROCESSING_AUDIO":
    case "ANALYZING":
    case "QUEUED":
    case "PAUSED":
      return "status-text-ochre";
    case "CANCELLED":
      return "status-text-muted";
  }
}

function channelHumanLabel(channel: string): string {
  if (channel === "room_mic") return "Mikrofon";
  if (channel === "remote_loopback") return "Sistem Sesi";
  return "Karma";
}

async function readErrorMessage(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string };
    if (data.detail) return data.detail;
  } catch {
    // Fallback
  }
  return `HTTP ${res.status}`;
}

function highlightText(
  text: string,
  corrections: TranscriptCorrection[],
  showRaw: boolean,
  searchQuery: string,
) {
  const renderSearch = (chunk: string, keyPrefix: string) => {
    const q = searchQuery.trim();
    if (!q) return chunk;
    const escaped = q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const parts = chunk.split(new RegExp(`(${escaped})`, "gi"));
    return parts.map((part, i) =>
      part.toLowerCase() === q.toLowerCase() ? (
        <mark key={`${keyPrefix}-m-${i}`} className="search-mark">
          {part}
        </mark>
      ) : (
        <span key={`${keyPrefix}-t-${i}`}>{part}</span>
      ),
    );
  };

  if (showRaw || !corrections || corrections.length === 0) {
    return renderSearch(text, "plain");
  }

  // Locate non-overlapping corrected spans in the repaired text
  type Span = { start: number; end: number; corr: TranscriptCorrection };
  const spans: Span[] = [];
  const lower = text.toLowerCase();

  for (const corr of corrections) {
    const needle = corr.corrected.trim();
    if (!needle) continue;
    const idx = lower.indexOf(needle.toLowerCase());
    if (idx === -1) continue;
    const end = idx + needle.length;
    const overlaps = spans.some((s) => !(end <= s.start || idx >= s.end));
    if (!overlaps) {
      spans.push({ start: idx, end, corr });
    }
  }

  if (spans.length === 0) {
    return renderSearch(text, "plain");
  }

  spans.sort((a, b) => a.start - b.start);
  const nodes: React.ReactNode[] = [];
  let cursor = 0;

  spans.forEach((sp, i) => {
    if (sp.start > cursor) {
      nodes.push(
        <span key={`pre-${i}`}>{renderSearch(text.slice(cursor, sp.start), `pre-${i}`)}</span>,
      );
    }
    const matchedSlice = text.slice(sp.start, sp.end);
    nodes.push(
      <span key={`corr-${i}`} className="repaired-span">
        {renderSearch(matchedSlice, `corr-${i}`)}
        <span className="repaired-tooltip" role="tooltip">
          <span className="repaired-tooltip-raw">Ham kayıt: &ldquo;{sp.corr.original}&rdquo;</span>
          {sp.corr.reason && (
            <span className="repaired-tooltip-reason">{sp.corr.reason}</span>
          )}
        </span>
      </span>,
    );
    cursor = sp.end;
  });

  if (cursor < text.length) {
    nodes.push(<span key="tail">{renderSearch(text.slice(cursor), "tail")}</span>);
  }
  return nodes;
}

export default function RecordQueueTab({
  engineUrl,
  connected,
  byokSettings,
  onNotify,
  onRecordingStateChange,
  onJobsUpdated,
  pendingOpenJob,
  onConsumedPendingOpenJob,
}: RecordQueueTabProps) {
  const [devices, setDevices] = useState<AudioDevicesResponse | null>(null);
  const [audioApps, setAudioApps] = useState<AudioApplicationsResponse | null>(null);
  const [selectedMic, setSelectedMic] = useState<string>("");
  const [selectedLoopback, setSelectedLoopback] = useState<string>("");
  const [channel2Mode, setChannel2Mode] = useState<"device" | "app">("device");
  const [selectedAppPid, setSelectedAppPid] = useState<string>("");
  const [meetingTitle, setMeetingTitle] = useState<string>("");
  const [autoEnqueue, setAutoEnqueue] = useState<boolean>(true);
  const [sourceDrawerOpen, setSourceDrawerOpen] = useState<boolean>(false);

  const [recorder, setRecorder] = useState<RecorderStatus>({
    state: "idle",
    job_id: null,
    title: null,
    mic_device_index: null,
    loopback_device_index: null,
    elapsed_sec: 0,
    mic_chunks: 0,
    loopback_chunks: 0,
    error: null,
  });
  const [jobs, setJobs] = useState<Job[]>([]);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [uploading, setUploading] = useState<boolean>(false);
  const [dragActive, setDragActive] = useState<boolean>(false);

  // Full-stage Reading View state
  const [readingJob, setReadingJob] = useState<Job | null>(null);
  const [transcript, setTranscript] = useState<TranscriptDocument | null>(null);
  const [loadingTranscript, setLoadingTranscript] = useState<boolean>(false);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [showRawText, setShowRawText] = useState<boolean>(false);
  const [showTechTrace, setShowTechTrace] = useState<boolean>(false);
  const [repairing, setRepairing] = useState<boolean>(false);
  const [rematching, setRematching] = useState<boolean>(false);
  const [reprocessing, setReprocessing] = useState<boolean>(false);
  const [rematchMenuOpen, setRematchMenuOpen] = useState<boolean>(false);

  // Per-speaker filter, Spot Mode, Speaker Clip & Identity Candidates state
  const [selectedSpeaker, setSelectedSpeaker] = useState<string | null>(null);
  const [speakerFilterMode, setSpeakerFilterMode] = useState<"only" | "spot">("only");
  const [candidates, setCandidates] = useState<SpeakerCandidate[]>([]);
  const [detectingIdentities, setDetectingIdentities] = useState<boolean>(false);
  const [actingCandidateId, setActingCandidateId] = useState<string | null>(null);
  const [pastMatchPrompt, setPastMatchPrompt] = useState<{
    speakerName: string;
    count: number;
  } | null>(null);
  const [batchRematching, setBatchRematching] = useState<boolean>(false);
  const [enrollingFromJob, setEnrollingFromJob] = useState<boolean>(false);
  const [enrollNameDraft, setEnrollNameDraft] = useState<string>("");
  const [showEnrollPrompt, setShowEnrollPrompt] = useState<boolean>(false);
  const [playingClipSpeaker, setPlayingClipSpeaker] = useState<string | null>(null);
  const clipAudioRef = useRef<HTMLAudioElement | null>(null);

  // Live Co-Pilot split panel & saved meeting Co-Pilot notes drawer
  const [copilotOpen, setCopilotOpen] = useState<boolean>(false);
  const [jobCopilotNotes, setJobCopilotNotes] = useState<CopilotNotesDocument | null>(null);
  const [notesDrawerOpen, setNotesDrawerOpen] = useState<boolean>(false);

  // Seamless Sticky Audio & 60 FPS Sync state
  const [waveformPeaks, setWaveformPeaks] = useState<number[]>([]);
  const [audioDuration, setAudioDuration] = useState<number>(0);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isScrubbing, setIsScrubbing] = useState<boolean>(false);
  const [playbackRate, setPlaybackRate] = useState<1 | 1.25 | 1.5>(1);
  const [syncFollow, setSyncFollow] = useState<boolean>(true);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const waveformRef = useRef<HTMLDivElement | null>(null);
  const lastManualScrollAtRef = useRef<number>(0);
  const lastScrolledKeyRef = useRef<string>("");
  const activeElementRef = useRef<HTMLElement | null>(null);
  const rematchMenuRef = useRef<HTMLDivElement | null>(null);

  // Inline speaker rename state
  const [editingSpeaker, setEditingSpeaker] = useState<string | null>(null);
  const [speakerDraft, setSpeakerDraft] = useState<string>("");
  const [renamingSpeaker, setRenamingSpeaker] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadDevices = useCallback(async () => {
    if (!engineUrl) return;
    try {
      const [devRes, appsRes] = await Promise.all([
        fetch(`${engineUrl}/api/audio/devices`, { cache: "no-store" }),
        fetch(`${engineUrl}/api/recorder/audio-apps`, { cache: "no-store" }).catch(() => null),
      ]);
      if (!devRes.ok) throw new Error(await readErrorMessage(devRes));
      const data = (await devRes.json()) as AudioDevicesResponse;
      setDevices(data);

      setSelectedMic((prev) => {
        if (prev !== "") return prev;
        const def = data.microphones.find((d) => d.is_default) ?? data.microphones[0];
        return def ? String(def.index) : "none";
      });
      setSelectedLoopback((prev) => {
        if (prev !== "") return prev;
        const def = data.loopbacks.find((d) => d.is_default) ?? data.loopbacks[0];
        return def ? String(def.index) : "none";
      });

      if (appsRes && appsRes.ok) {
        const appsData = (await appsRes.json()) as AudioApplicationsResponse;
        setAudioApps(appsData);
        setSelectedAppPid((prev) => {
          if (prev && appsData.apps.some((a) => String(a.pid) === prev)) return prev;
          return appsData.apps[0] ? String(appsData.apps[0].pid) : "";
        });
      }
    } catch (err) {
      onNotify(
        err instanceof Error ? `Ses cihazları alınamadı: ${err.message}` : "Ses cihazları alınamadı.",
        "error",
      );
    }
  }, [engineUrl, onNotify]);

  const refreshState = useCallback(async () => {
    if (!engineUrl) return;
    try {
      const [recRes, jobsRes] = await Promise.all([
        fetch(`${engineUrl}/api/recorder/status`, { cache: "no-store" }),
        fetch(`${engineUrl}/api/jobs`, { cache: "no-store" }),
      ]);
      if (recRes.ok) {
        const recData = (await recRes.json()) as RecorderStatus;
        setRecorder(recData);
        onRecordingStateChange(recData.state === "recording");
      }
      if (jobsRes.ok) {
        const jobList = (await jobsRes.json()) as Job[];
        setJobs(jobList);
        onJobsUpdated(jobList);
      }
    } catch {
      // Offline handled by system indicator
    }
  }, [engineUrl, onJobsUpdated, onRecordingStateChange]);

  useEffect(() => {
    if (!connected || !engineUrl) return;
    void loadDevices();
    void refreshState();
  }, [connected, engineUrl, loadDevices, refreshState]);

  useEffect(() => {
    if (!connected || !engineUrl) return;
    const isActive =
      recorder.state !== "idle" ||
      jobs.some((j) => j.status === "QUEUED" || j.status === "PROCESSING_AUDIO");
    const timer = window.setInterval(() => {
      void refreshState();
    }, isActive ? 800 : 3000);
    return () => window.clearInterval(timer);
  }, [connected, engineUrl, recorder.state, jobs, refreshState]);

  const openReadingView = useCallback(
    async (job: Job, initialSpeakerFilter?: string) => {
      if (!engineUrl) return;
      setReadingJob(job);
      setTranscript(null);
      setWaveformPeaks([]);
      setCandidates([]);
      setJobCopilotNotes(null);
      setNotesDrawerOpen(false);
      setPastMatchPrompt(null);
      setShowEnrollPrompt(false);
      setPlayingClipSpeaker(null);
      setAudioDuration(job.duration_sec || 0);
      setCurrentTime(0);
      setIsPlaying(false);
      setSearchQuery("");
      setShowRawText(false);
      setEditingSpeaker(null);
      setSelectedSpeaker(initialSpeakerFilter ?? null);
      setSpeakerFilterMode("only");
      setRematchMenuOpen(false);
      lastScrolledKeyRef.current = "";
      setLoadingTranscript(true);
      try {
        const [tRes, wRes, cRes, nRes] = await Promise.all([
          fetch(`${engineUrl}/api/jobs/${job.id}/transcript`, { cache: "no-store" }),
          fetch(`${engineUrl}/api/jobs/${job.id}/waveform?buckets=140`, { cache: "no-store" }).catch(
            () => null,
          ),
          fetch(`${engineUrl}/api/jobs/${job.id}/candidates`, { cache: "no-store" }).catch(
            () => null,
          ),
          fetch(`${engineUrl}/api/jobs/${job.id}/copilot-notes`, { cache: "no-store" }).catch(
            () => null,
          ),
        ]);
        if (!tRes.ok) throw new Error(await readErrorMessage(tRes));
        const tData = (await tRes.json()) as TranscriptDocument;
        setTranscript(tData);
        if (tData.duration_sec > 0) {
          setAudioDuration(tData.duration_sec);
        }
        if (wRes && wRes.ok) {
          const wData = (await wRes.json()) as { duration_sec: number; peaks: number[] };
          setWaveformPeaks(wData.peaks ?? []);
          if (wData.duration_sec > 0) {
            setAudioDuration(wData.duration_sec);
          }
        }
        if (cRes && cRes.ok) {
          setCandidates((await cRes.json()) as SpeakerCandidate[]);
        }
        if (nRes && nRes.ok) {
          setJobCopilotNotes((await nRes.json()) as CopilotNotesDocument);
        }
      } catch (err) {
        onNotify(err instanceof Error ? err.message : "Transkript yüklenemedi.", "error");
        setReadingJob(null);
      } finally {
        setLoadingTranscript(false);
      }
    },
    [engineUrl, onNotify],
  );

  // Deep-link jump from VoiceprintsTab (Speaker Archive -> Meeting Reading View filtered to speaker)
  useEffect(() => {
    if (!pendingOpenJob || !jobs.length) return;
    const match = jobs.find((j) => j.id === pendingOpenJob.jobId);
    if (match) {
      void openReadingView(match, pendingOpenJob.speakerFilter);
      onConsumedPendingOpenJob?.();
    }
  }, [pendingOpenJob, jobs, openReadingView, onConsumedPendingOpenJob]);

  // 60 FPS smooth playhead animation loop while audio is playing (cleaned up on pause)
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    const tick = () => {
      if (audioRef.current) {
        setCurrentTime(audioRef.current.currentTime);
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying]);

  // Apply playbackRate whenever audio element or speed changes
  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate, readingJob?.id]);

  // Close rematch dropdown when clicking outside
  useEffect(() => {
    if (!rematchMenuOpen) return;
    const onDocClick = (ev: MouseEvent) => {
      if (rematchMenuRef.current && !rematchMenuRef.current.contains(ev.target as Node)) {
        setRematchMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [rematchMenuOpen]);

  // Track manual scroll gestures so auto-scroll pauses for 3s when user explores freely
  useEffect(() => {
    if (!readingJob) return;
    const markManualScroll = () => {
      lastManualScrollAtRef.current = Date.now();
    };
    window.addEventListener("wheel", markManualScroll, { passive: true });
    window.addEventListener("touchmove", markManualScroll, { passive: true });
    return () => {
      window.removeEventListener("wheel", markManualScroll);
      window.removeEventListener("touchmove", markManualScroll);
    };
  }, [readingJob]);

  const cyclePlaybackRate = () => {
    setPlaybackRate((prev) => (prev === 1 ? 1.25 : prev === 1.25 ? 1.5 : 1));
  };

  const togglePlayback = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play();
    } else {
      el.pause();
    }
  };

  const seekToTime = (sec: number, autoPlay = false) => {
    const el = audioRef.current;
    const maxDur = el && Number.isFinite(el.duration) && el.duration > 0 ? el.duration : audioDuration;
    const clamped = Math.max(0, Math.min(maxDur || sec, sec));
    setCurrentTime(clamped);
    if (el) {
      el.currentTime = clamped;
      if (autoPlay && el.paused) {
        void el.play();
      }
    }
  };

  const seekFromPointer = (clientX: number) => {
    const container = waveformRef.current;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const maxDur =
      audioRef.current && Number.isFinite(audioRef.current.duration) && audioRef.current.duration > 0
        ? audioRef.current.duration
        : audioDuration;
    if (maxDur > 0) {
      seekToTime(ratio * maxDur);
    }
  };

  const handleStartRecording = async () => {
    setBusyAction("start");
    try {
      const micIndex = selectedMic && selectedMic !== "none" ? Number(selectedMic) : null;
      const loopbackIndex =
        selectedLoopback && selectedLoopback !== "none" ? Number(selectedLoopback) : null;
      const useAppCapture = channel2Mode === "app" && Boolean(selectedAppPid);
      const selectedAppObj = useAppCapture
        ? audioApps?.apps.find((a) => String(a.pid) === selectedAppPid) ?? null
        : null;

      if (micIndex === null && loopbackIndex === null && !selectedAppObj) {
        throw new Error("En az bir ses kaynağı seçin.");
      }

      const res = await fetch(`${engineUrl}/api/recorder/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: meetingTitle.trim() || null,
          mic_device_index: micIndex,
          loopback_device_index: loopbackIndex,
          target_process_id: selectedAppObj ? selectedAppObj.pid : null,
          target_process_name: selectedAppObj ? selectedAppObj.display_name : null,
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const data = (await res.json()) as { recorder?: RecorderStatus };
      setSourceDrawerOpen(false);
      if (data.recorder?.capture_mode === "process_loopback" && selectedAppObj) {
        onNotify(`Kayıt başlatıldı (Uygulama Sesi: ${selectedAppObj.display_name}).`, "success");
      } else {
        onNotify("Kayıt başlatıldı.", "success");
      }
      await refreshState();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Kayıt başlatılamadı.", "error");
    } finally {
      setBusyAction(null);
    }
  };

  const handlePauseOrResume = async () => {
    const endpoint = recorder.state === "recording" ? "pause" : "resume";
    setBusyAction(endpoint);
    try {
      const res = await fetch(`${engineUrl}/api/recorder/${endpoint}`, { method: "POST" });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      await refreshState();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Kayıt durumu güncellenemedi.", "error");
    } finally {
      setBusyAction(null);
    }
  };

  const handleStopRecording = async () => {
    setBusyAction("stop");
    try {
      const res = await fetch(`${engineUrl}/api/recorder/stop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auto_enqueue: autoEnqueue }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      setMeetingTitle("");
      onNotify(
        autoEnqueue ? "Kayıt tamamlandı ve işlenmek üzere sıraya alındı." : "Kayıt kaydedildi.",
        "success",
      );
      await refreshState();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Kayıt sonlandırılamadı.", "error");
    } finally {
      setBusyAction(null);
    }
  };

  const handleBookmark = async (label: string) => {
    try {
      const res = await fetch(`${engineUrl}/api/recorder/bookmark`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label, note: "" }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      onNotify(`Yer imi eklendi: ${label} (${formatDuration(recorder.elapsed_sec)})`, "info");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Yer imi eklenemedi.", "error");
    }
  };

  const uploadFile = async (file: File) => {
    setUploading(true);
    try {
      const formData = new FormData();
      formData.append("file", file);
      if (meetingTitle.trim()) {
        formData.append("title", meetingTitle.trim());
      }
      formData.append("auto_enqueue", "true");

      const res = await fetch(`${engineUrl}/api/jobs/upload`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const created = (await res.json()) as Job;
      setMeetingTitle("");
      onNotify(`"${created.title}" yüklendi ve işleniyor.`, "success");
      await refreshState();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Dosya yüklenemedi.", "error");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleJobAction = async (jobId: string, action: "enqueue" | "cancel" | "delete") => {
    setBusyAction(`${action}:${jobId}`);
    try {
      const url =
        action === "delete"
          ? `${engineUrl}/api/jobs/${jobId}`
          : `${engineUrl}/api/jobs/${jobId}/${action}`;
      const res = await fetch(url, { method: action === "delete" ? "DELETE" : "POST" });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      await refreshState();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "İşlem başarısız oldu.", "error");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRenameSpeaker = async (oldName: string) => {
    const next = speakerDraft.trim();
    if (!readingJob || !next || next === oldName) {
      setEditingSpeaker(null);
      return;
    }
    setRenamingSpeaker(true);
    try {
      const res = await fetch(`${engineUrl}/api/jobs/${readingJob.id}/speakers`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ old_name: oldName, new_name: next }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const updated = (await res.json()) as TranscriptDocument;
      setTranscript(updated);
      setEditingSpeaker(null);
      onNotify(`"${oldName}" → "${next}" olarak güncellendi.`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Konuşmacı adı değiştirilemedi.", "error");
    } finally {
      setRenamingSpeaker(false);
    }
  };

  const handleContextualRepair = async () => {
    if (!readingJob || !engineUrl) return;
    setRepairing(true);
    try {
      const provider = byokSettings.provider;
      const modelName = byokSettings.model.trim() || (provider === "ollama" ? "llama3.1" : "llama-3.3-70b-versatile");
      const baseUrl = byokSettings.baseUrl.trim() || null;

      let resolvedKey: string | null = byokSettings.apiKey.trim() || null;
      if (!resolvedKey && provider !== "ollama" && isTauriRuntime()) {
        try {
          const saved = await getSecret(byokSecretKey(provider));
          if (saved && saved.trim()) resolvedKey = saved.trim();
        } catch {
          // Engine RAM store will also be checked
        }
      }

      // Verify key presence before firing repair request when a cloud provider is active
      if (!resolvedKey && provider !== "ollama") {
        const isLocalEndpoint =
          provider === "openai_compatible" &&
          Boolean(baseUrl && /127\.0\.0\.1|localhost|0\.0\.0\.0/i.test(baseUrl));
        if (!isLocalEndpoint) {
          let engineHasKey = false;
          try {
            const statusRes = await fetch(`${engineUrl}/api/settings/runtime-secrets/status`, {
              cache: "no-store",
            });
            if (statusRes.ok) {
              const statusData = (await statusRes.json()) as {
                llm_providers_loaded?: string[];
              };
              engineHasKey = Boolean(statusData.llm_providers_loaded?.includes(provider));
            }
          } catch {
            // Let backend perform final validation if status check fails
          }
          if (!engineHasKey) {
            onNotify(
              `Seçili sağlayıcı (${provider}) için API anahtarı tanımlı değil. Ayarlar → Analiz & LLM bölümünden anahtar ekleyin.`,
              "error",
            );
            return;
          }
        }
      }

      const res = await fetch(`${engineUrl}/api/jobs/${readingJob.id}/repair`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider,
          model: modelName,
          base_url: baseUrl,
          api_key: resolvedKey,
          temperature: 0.1,
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const updated = (await res.json()) as TranscriptDocument;
      setTranscript(updated);
      setShowRawText(false);
      const fixCount = (updated.turns ?? []).reduce(
        (acc, t) => acc + (t.corrections?.length ?? 0),
        0,
      );
      onNotify(`Bağlamsal onarım tamamlandı (${fixCount} düzeltme).`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Bağlamsal onarım başarısız.", "error");
    } finally {
      setRepairing(false);
    }
  };

  const handleRematchSpeakers = async () => {
    if (!readingJob || !engineUrl) return;
    setRematching(true);
    setRematchMenuOpen(false);
    try {
      const res = await fetch(`${engineUrl}/api/jobs/${readingJob.id}/rematch`, {
        method: "POST",
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const updated = (await res.json()) as TranscriptDocument;
      setTranscript(updated);
      setSelectedSpeaker(null);
      onNotify("Konuşmacılar güncel ses profilleriyle yeniden eşleştirildi.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Yeniden eşleştirme başarısız oldu.", "error");
    } finally {
      setRematching(false);
    }
  };

  const handleReprocessJob = async () => {
    if (!readingJob || !engineUrl) return;
    setReprocessing(true);
    setRematchMenuOpen(false);
    try {
      const res = await fetch(`${engineUrl}/api/jobs/${readingJob.id}/reprocess`, {
        method: "POST",
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      if (audioRef.current) audioRef.current.pause();
      setIsPlaying(false);
      setReadingJob(null);
      setTranscript(null);
      onNotify("Kayıt ham ses üzerinden baştan taranmak üzere sıraya alındı.", "info");
      await refreshState();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Baştan tarama başlatılamadı.", "error");
    } finally {
      setReprocessing(false);
    }
  };

  const handleDetectIdentities = async () => {
    if (!readingJob || !engineUrl) return;
    setDetectingIdentities(true);
    try {
      let resolvedKey: string | null = byokSettings.apiKey.trim() || null;
      if (!resolvedKey && byokSettings.provider !== "ollama" && isTauriRuntime()) {
        try {
          const saved = await getSecret(byokSecretKey(byokSettings.provider));
          if (saved && saved.trim()) resolvedKey = saved.trim();
        } catch {
          // Optional LLM layer
        }
      }

      const res = await fetch(`${engineUrl}/api/jobs/${readingJob.id}/detect-identities`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          use_llm: byokSettings.provider === "ollama" || Boolean(resolvedKey),
          provider: byokSettings.provider,
          model: byokSettings.model.trim() || "llama-3.3-70b-versatile",
          base_url: byokSettings.baseUrl.trim() || null,
          api_key: resolvedKey,
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const list = (await res.json()) as SpeakerCandidate[];
      setCandidates(list);
      const pendingCount = list.filter((c) => c.status === "pending").length;
      if (pendingCount > 0) {
        onNotify(`${pendingCount} aday konuşmacı eşleşmesi tespit edildi.`, "success");
      } else {
        onNotify("Sohbette yeni konuşmacı ismi kanıtı bulunamadı.", "info");
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "İsim tespiti başarısız oldu.", "error");
    } finally {
      setDetectingIdentities(false);
    }
  };

  const handleApproveCandidate = async (cand: SpeakerCandidate, renameOnly: boolean) => {
    if (!readingJob || !engineUrl) return;
    setActingCandidateId(cand.candidate_id);
    try {
      const res = await fetch(
        `${engineUrl}/api/jobs/${readingJob.id}/candidates/${cand.candidate_id}/approve`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ rename_only: renameOnly }),
        },
      );
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const data = (await res.json()) as {
        candidate: SpeakerCandidate;
        transcript: TranscriptDocument;
        matching_past_jobs_count: number;
      };
      setTranscript(data.transcript);
      setCandidates((prev) =>
        prev.map((item) => (item.candidate_id === cand.candidate_id ? data.candidate : item)),
      );
      onNotify(
        renameOnly
          ? `"${cand.source_speaker}" bu toplantıda "${cand.suggested_name}" olarak adlandırıldı.`
          : `"${cand.suggested_name}" ses profili kaydedildi ve toplantı güncellendi.`,
        "success",
      );
      if (!renameOnly && data.matching_past_jobs_count > 0) {
        setPastMatchPrompt({
          speakerName: cand.suggested_name,
          count: data.matching_past_jobs_count,
        });
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Aday onaylanamadı.", "error");
    } finally {
      setActingCandidateId(null);
    }
  };

  const handleRejectCandidate = async (cand: SpeakerCandidate) => {
    if (!readingJob || !engineUrl) return;
    setActingCandidateId(cand.candidate_id);
    try {
      const res = await fetch(
        `${engineUrl}/api/jobs/${readingJob.id}/candidates/${cand.candidate_id}/reject`,
        { method: "POST" },
      );
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const updated = (await res.json()) as SpeakerCandidate;
      setCandidates((prev) =>
        prev.map((item) => (item.candidate_id === cand.candidate_id ? updated : item)),
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Aday yoksayılamadı.", "error");
    } finally {
      setActingCandidateId(null);
    }
  };

  const handleBatchRematchSpeaker = async (speakerName: string) => {
    if (!engineUrl) return;
    setBatchRematching(true);
    try {
      const res = await fetch(
        `${engineUrl}/api/speakers/${encodeURIComponent(speakerName)}/rematch-all`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dry_run: false }),
        },
      );
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const data = (await res.json()) as RematchAllResponse;
      setPastMatchPrompt(null);
      onNotify(
        `Geçmiş ${data.updated_jobs_count} toplantı "${speakerName}" ile güncellendi.`,
        "success",
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Toplu güncelleme başarısız oldu.", "error");
    } finally {
      setBatchRematching(false);
    }
  };

  const handlePlaySpeakerClip = (speakerName: string) => {
    if (!readingJob || !engineUrl) return;
    if (playingClipSpeaker === speakerName && clipAudioRef.current) {
      clipAudioRef.current.pause();
      setPlayingClipSpeaker(null);
      return;
    }
    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
    }
    const url = `${engineUrl}/api/jobs/${readingJob.id}/speakers/${encodeURIComponent(speakerName)}/audio`;
    if (clipAudioRef.current) {
      clipAudioRef.current.src = url;
      setPlayingClipSpeaker(speakerName);
      void clipAudioRef.current.play().catch(() => {
        setPlayingClipSpeaker(null);
        onNotify("Konuşmacı ses kesiti oynatılamadı.", "error");
      });
    }
  };

  const handleEnrollSpeakerFromJob = async (sourceSpeaker: string, targetName: string) => {
    const cleanTarget = targetName.trim();
    if (!readingJob || !engineUrl || !cleanTarget) return;
    setEnrollingFromJob(true);
    try {
      const res = await fetch(`${engineUrl}/api/speakers/enroll-from-job`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: readingJob.id,
          source_speaker: sourceSpeaker,
          target_name: cleanTarget,
          mode: "create_or_reinforce",
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      setShowEnrollPrompt(false);
      // Reload updated transcript if speaker was renamed
      const tRes = await fetch(`${engineUrl}/api/jobs/${readingJob.id}/transcript`, {
        cache: "no-store",
      });
      if (tRes.ok) {
        setTranscript((await tRes.json()) as TranscriptDocument);
      }
      setSelectedSpeaker(cleanTarget);
      onNotify(`"${cleanTarget}" ses profili toplantı sesiyle kaydedildi/güçlendirildi.`, "success");

      // Check past jobs for matches (dry_run)
      try {
        const prevRes = await fetch(
          `${engineUrl}/api/speakers/${encodeURIComponent(cleanTarget)}/rematch-all`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ dry_run: true }),
          },
        );
        if (prevRes.ok) {
          const prevData = (await prevRes.json()) as RematchAllResponse;
          if (prevData.matched_jobs_count > 0) {
            setPastMatchPrompt({ speakerName: cleanTarget, count: prevData.matched_jobs_count });
          }
        }
      } catch {
        // Non-fatal
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Ses profiline eklenemedi.", "error");
    } finally {
      setEnrollingFromJob(false);
    }
  };

  const turns: TranscriptTurn[] = useMemo(() => {
    if (!transcript) return [];
    if (transcript.turns && transcript.turns.length > 0) {
      return transcript.turns;
    }
    return transcript.segments.map((seg, idx) => ({
      turn_id: `turn_${String(idx + 1).padStart(3, "0")}`,
      start: seg.start,
      end: seg.end,
      timestamp_range: formatShortTime(seg.start),
      speaker: seg.speaker,
      avg_confidence: seg.confidence,
      channel: seg.channel,
      raw_text: seg.text,
      text: seg.text,
      corrections: [],
      segments: [
        {
          start: seg.start,
          end: seg.end,
          text: seg.text,
          words: seg.words ?? [],
        },
      ],
    }));
  }, [transcript]);

  // Per-speaker total speaking duration for filter chips
  const speakerStats = useMemo(() => {
    const map = new Map<string, number>();
    for (const t of turns) {
      const dur = Math.max(0, t.end - t.start);
      map.set(t.speaker, (map.get(t.speaker) ?? 0) + dur);
    }
    return Array.from(map.entries()).map(([name, durationSec]) => ({
      name,
      durationSec,
      color: speakerColor(name),
    }));
  }, [turns]);

  const filteredTurns = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return turns.filter((t) => {
      if (selectedSpeaker && speakerFilterMode === "only" && t.speaker !== selectedSpeaker) {
        return false;
      }
      if (!q) return true;
      const body = (showRawText ? t.raw_text : t.text).toLowerCase();
      return body.includes(q) || t.speaker.toLowerCase().includes(q);
    });
  }, [turns, searchQuery, showRawText, selectedSpeaker, speakerFilterMode]);

  // Deterministic active turn + sub-segment + word matching with <2.0s silence anti-flicker hold
  const activeSync = useMemo(() => {
    if (!isPlaying && currentTime <= 0.001) {
      return { turnId: null as string | null, subIdx: -1, wordIdx: -1 };
    }
    let exactTurnId: string | null = null;
    let exactSubIdx = -1;
    let exactSpan = Number.POSITIVE_INFINITY;
    let exactWordIdx = -1;

    let holdTurnId: string | null = null;
    let holdSubIdx = -1;
    let holdGap = Number.POSITIVE_INFINITY;

    for (const turn of turns) {
      const subs =
        turn.segments && turn.segments.length > 0
          ? turn.segments
          : [{ start: turn.start, end: turn.end, text: turn.text, words: [] }];

      for (let sIdx = 0; sIdx < subs.length; sIdx += 1) {
        const sub = subs[sIdx];
        if (currentTime >= sub.start && currentTime <= sub.end) {
          const span = Math.max(0.01, sub.end - sub.start);
          if (span < exactSpan) {
            exactSpan = span;
            exactTurnId = turn.turn_id;
            exactSubIdx = sIdx;
            // Match word inside sub-segment if word timestamps exist
            exactWordIdx = -1;
            const words = sub.words ?? [];
            if (words.length > 0) {
              for (let wIdx = 0; wIdx < words.length; wIdx += 1) {
                const w = words[wIdx];
                if (currentTime >= w.start && currentTime <= w.end) {
                  exactWordIdx = wIdx;
                  break;
                }
                if (currentTime > w.end && currentTime - w.end < 0.5) {
                  exactWordIdx = wIdx;
                }
              }
            }
          }
        } else if (currentTime > sub.end) {
          const gap = currentTime - sub.end;
          if (gap < 2.0 && gap < holdGap) {
            holdGap = gap;
            holdTurnId = turn.turn_id;
            holdSubIdx = sIdx;
          }
        }
      }
    }

    if (exactTurnId !== null) {
      return { turnId: exactTurnId, subIdx: exactSubIdx, wordIdx: exactWordIdx };
    }
    if (holdTurnId !== null) {
      return { turnId: holdTurnId, subIdx: holdSubIdx, wordIdx: -1 };
    }
    return { turnId: null as string | null, subIdx: -1, wordIdx: -1 };
  }, [turns, currentTime, isPlaying]);

  // Smart auto-scroll: only when active sub-segment changes, syncFollow is ON, and no manual scroll in last 3s
  useEffect(() => {
    if (!isPlaying || !syncFollow || !activeSync.turnId) return;
    const key = `${activeSync.turnId}:${activeSync.subIdx}`;
    if (key === lastScrolledKeyRef.current) return;
    if (Date.now() - lastManualScrollAtRef.current < 3000) return;

    lastScrolledKeyRef.current = key;
    if (activeElementRef.current) {
      activeElementRef.current.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
    }
  }, [activeSync.turnId, activeSync.subIdx, isPlaying, syncFollow]);

  const handleCopyTranscript = async () => {
    const sourceTurns =
      selectedSpeaker && speakerFilterMode === "only" ? filteredTurns : turns;
    if (!sourceTurns.length) return;
    const text = sourceTurns
      .map(
        (t) =>
          `[${formatShortTime(t.start)}] ${t.speaker}: ${showRawText ? t.raw_text : t.text}`,
      )
      .join("\n\n");
    try {
      await navigator.clipboard.writeText(text);
      onNotify(
        selectedSpeaker && speakerFilterMode === "only"
          ? `${selectedSpeaker} konuşmaları panoya kopyalandı.`
          : "Transkript panoya kopyalandı.",
        "success",
      );
    } catch {
      onNotify("Kopyalama başarısız oldu.", "error");
    }
  };

  // Map each waveform bar to the mineral color of the speaker active at that timestamp
  const barColors = useMemo(() => {
    const count = waveformPeaks.length;
    if (count === 0) return [];
    const totalDur = Math.max(audioDuration, transcript?.duration_sec ?? 0, 0.1);
    return waveformPeaks.map((_, idx) => {
      const barTime = ((idx + 0.5) / count) * totalDur;
      const match = turns.find((t) => barTime >= t.start && barTime <= t.end);
      return match ? speakerColor(match.speaker) : null;
    });
  }, [waveformPeaks, audioDuration, transcript?.duration_sec, turns]);

  // ── Full-Stage Reading View ──────────────────────────────────────────────
  if (readingJob) {
    const isRepaired = Boolean(transcript?.repaired);
    const totalCorrections = turns.reduce((acc, t) => acc + (t.corrections?.length ?? 0), 0);
    const effectiveDuration = Math.max(audioDuration, transcript?.duration_sec ?? 0, 0.1);
    const playheadPct = Math.max(0, Math.min(100, (currentTime / effectiveDuration) * 100));

    return (
      <div className="stage-container-wide">
        <audio
          ref={audioRef}
          src={`${engineUrl}/api/jobs/${readingJob.id}/audio`}
          preload="metadata"
          onPlay={() => setIsPlaying(true)}
          onPause={() => setIsPlaying(false)}
          onEnded={() => setIsPlaying(false)}
          onLoadedMetadata={(e) => {
            const dur = e.currentTarget.duration;
            if (Number.isFinite(dur) && dur > 0) setAudioDuration(dur);
          }}
          onTimeUpdate={(e) => {
            if (!isScrubbing) setCurrentTime(e.currentTarget.currentTime);
          }}
        />

        <audio
          ref={clipAudioRef}
          preload="none"
          onEnded={() => setPlayingClipSpeaker(null)}
          onError={() => setPlayingClipSpeaker(null)}
        />

        <header className="reader-topbar">
          <div className="reader-topbar-row">
            <div className="btn-row">
              <button
                type="button"
                className="btn-ghost"
                onClick={() => {
                  if (audioRef.current) audioRef.current.pause();
                  setIsPlaying(false);
                  setReadingJob(null);
                  setTranscript(null);
                }}
              >
                ← Toplantılar
              </button>
              <h1 className="editorial-heading" style={{ fontSize: 22 }}>
                {readingJob.title}
              </h1>
              {transcript && (
                <span className="mono-num" style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
                  {formatDuration(transcript.duration_sec)}
                </span>
              )}
              {transcript && (transcript.stt_engine_used || transcript.model_used) && (
                <span className="stt-engine-pill" title="Dökümde kullanılan STT motoru">
                  {transcript.stt_engine_used ||
                    `${transcript.stt_provider || "local"}/${transcript.model_used}`}
                </span>
              )}
              {transcript?.stt_fallback_used && (
                <span className="status-text status-text-ochre">Yerel Yedek Motor</span>
              )}
            </div>

            <div className="btn-row">
              <div className="split-action-wrap" ref={rematchMenuRef}>
                <button
                  type="button"
                  className="btn-secondary split-action-main"
                  disabled={rematching || reprocessing || loadingTranscript}
                  onClick={() => void handleRematchSpeakers()}
                  title="Kayıtlı ses vektörlerini güncel profillerle anında eşleştir"
                >
                  {rematching ? "Eşleştiriliyor..." : "Yeniden Eşleştir"}
                </button>
                <button
                  type="button"
                  className="btn-secondary split-action-caret"
                  disabled={rematching || reprocessing || loadingTranscript}
                  aria-label="Yeniden tarama seçenekleri"
                  onClick={() => setRematchMenuOpen((v) => !v)}
                >
                  ▾
                </button>
                {rematchMenuOpen && (
                  <div className="dropdown-menu" role="menu">
                    <button
                      type="button"
                      className="dropdown-item"
                      role="menuitem"
                      disabled={rematching}
                      onClick={() => void handleRematchSpeakers()}
                    >
                      <span>Hızlı Yeniden Eşleştir</span>
                      <span className="dropdown-item-sub">
                        Anında · Sadece konuşmacı profillerini günceller
                      </span>
                    </button>
                    <button
                      type="button"
                      className="dropdown-item"
                      role="menuitem"
                      disabled={reprocessing}
                      onClick={() => void handleReprocessJob()}
                    >
                      <span>Baştan Tara</span>
                      <span className="dropdown-item-sub">
                        Ham sesten yeniden döküm ve ayrıştırma başlatır
                      </span>
                    </button>
                  </div>
                )}
              </div>

              {jobCopilotNotes &&
                jobCopilotNotes.insights.length + jobCopilotNotes.answers.length > 0 && (
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => setNotesDrawerOpen(true)}
                  >
                    Asistan Notları (
                    {jobCopilotNotes.insights.length + jobCopilotNotes.answers.length})
                  </button>
                )}

              <button
                type="button"
                className="btn-secondary"
                disabled={detectingIdentities || loadingTranscript}
                onClick={() => void handleDetectIdentities()}
                title="Sohbet bağlamından bilinmeyen konuşmacı isimlerini tespit et"
              >
                {detectingIdentities ? "Taranıyor..." : "İsimleri Tespit Et"}
              </button>

              <button
                type="button"
                className="btn-secondary"
                disabled={repairing || loadingTranscript}
                onClick={() => void handleContextualRepair()}
              >
                {repairing
                  ? "Onarılıyor..."
                  : isRepaired
                    ? `Yeniden Onar (${totalCorrections})`
                    : "Bağlamla Düzelt"}
              </button>
              <button
                type="button"
                className="btn-ghost"
                disabled={!turns.length}
                onClick={() => void handleCopyTranscript()}
              >
                Kopyala
              </button>
            </div>
          </div>

          {/* Seamless Sticky Synchronized Audio Player & Speaker-Colored Waveform */}
          <div className="waveform-strip">
            <button
              type="button"
              className={`play-circle-btn ${isPlaying ? "play-circle-btn-live" : ""}`}
              onClick={togglePlayback}
              aria-label={isPlaying ? "Duraklat" : "Oynat"}
              title={isPlaying ? "Duraklat" : "Kaydı Oynat"}
            >
              {isPlaying ? "❚❚" : "▶"}
            </button>

            <span className="waveform-time">{formatDuration(currentTime)}</span>

            {waveformPeaks.length > 0 ? (
              <div
                ref={waveformRef}
                className="waveform-canvas"
                role="slider"
                aria-label="Ses kaydı zaman çizelgesi"
                aria-valuemin={0}
                aria-valuemax={Math.round(effectiveDuration)}
                aria-valuenow={Math.round(currentTime)}
                onPointerDown={(e) => {
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setIsScrubbing(true);
                  seekFromPointer(e.clientX);
                }}
                onPointerMove={(e) => {
                  if (isScrubbing) seekFromPointer(e.clientX);
                }}
                onPointerUp={(e) => {
                  if (isScrubbing) {
                    setIsScrubbing(false);
                    e.currentTarget.releasePointerCapture(e.pointerId);
                  }
                }}
              >
                {waveformPeaks.map((peak, idx) => {
                  const barPct = ((idx + 0.5) / waveformPeaks.length) * 100;
                  const passed = barPct <= playheadPct;
                  const fill = barColors[idx] ?? "var(--border-strong)";
                  return (
                    <span
                      key={idx}
                      className="waveform-bar"
                      style={{
                        height: `${Math.max(12, Math.round(peak * 100))}%`,
                        backgroundColor: fill,
                        opacity: passed ? 0.96 : 0.34,
                      }}
                    />
                  );
                })}
                <span
                  className={`waveform-playhead ${isPlaying ? "waveform-playhead-live" : ""}`}
                  style={{ left: `${playheadPct}%` }}
                />
              </div>
            ) : (
              <div
                ref={waveformRef}
                className="waveform-fallback-track"
                role="slider"
                aria-label="Ses kaydı zaman çizelgesi"
                aria-valuemin={0}
                aria-valuemax={Math.round(effectiveDuration)}
                aria-valuenow={Math.round(currentTime)}
                onClick={(e) => seekFromPointer(e.clientX)}
              >
                <div className="waveform-fallback-fill" style={{ width: `${playheadPct}%` }} />
              </div>
            )}

            <span className="waveform-time" style={{ textAlign: "right" }}>
              {formatDuration(effectiveDuration)}
            </span>

            <button
              type="button"
              className="player-ctrl-btn"
              onClick={cyclePlaybackRate}
              title="Oynatma hızını değiştir"
            >
              {playbackRate}x
            </button>

            <button
              type="button"
              className={`player-ctrl-btn ${syncFollow ? "player-ctrl-btn-active" : ""}`}
              onClick={() => setSyncFollow((v) => !v)}
              title="Oynatma sırasında aktif cümleyi otomatik takip et"
            >
              Senkron Takip: {syncFollow ? "Açık" : "Kapalı"}
            </button>
          </div>

          {/* Per-Speaker Filter Chips, Spot Mode & Clean Clip / Profile Actions */}
          {speakerStats.length > 0 && (
            <div className="speaker-filter-bar">
              <div className="speaker-chips" role="group" aria-label="Konuşmacı filtresi">
                {speakerStats.length > 1 && (
                  <button
                    type="button"
                    className={`speaker-chip ${selectedSpeaker === null ? "speaker-chip-active" : ""}`}
                    onClick={() => {
                      setSelectedSpeaker(null);
                      setShowEnrollPrompt(false);
                    }}
                  >
                    <span>Tümü</span>
                  </button>
                )}
                {speakerStats.map((sp) => (
                  <button
                    key={sp.name}
                    type="button"
                    className={`speaker-chip ${selectedSpeaker === sp.name ? "speaker-chip-active" : ""}`}
                    onClick={() => {
                      setShowEnrollPrompt(false);
                      setSelectedSpeaker((prev) => (prev === sp.name ? null : sp.name));
                    }}
                  >
                    <span className="speaker-chip-dot" style={{ backgroundColor: sp.color }} />
                    <span>{sp.name}</span>
                    <span className="speaker-chip-dur">{formatDuration(sp.durationSec)}</span>
                  </button>
                ))}
              </div>

              {selectedSpeaker && (
                <div className="btn-row">
                  <button
                    type="button"
                    className="player-ctrl-btn"
                    onClick={() => handlePlaySpeakerClip(selectedSpeaker)}
                    title="Bu konuşmacının çakışmasız temiz ses kesitini dinle"
                  >
                    {playingClipSpeaker === selectedSpeaker ? "■ Durdur" : "▶ Sesini Dinle"}
                  </button>

                  {showEnrollPrompt ? (
                    <form
                      className="turn-speaker-edit"
                      style={{ marginBottom: 0 }}
                      onSubmit={(e) => {
                        e.preventDefault();
                        void handleEnrollSpeakerFromJob(selectedSpeaker, enrollNameDraft);
                      }}
                    >
                      <input
                        type="text"
                        className="turn-speaker-input"
                        autoFocus
                        placeholder="Profil adı..."
                        value={enrollNameDraft}
                        disabled={enrollingFromJob}
                        onChange={(e) => setEnrollNameDraft(e.target.value)}
                      />
                      <button
                        type="submit"
                        className="btn-primary"
                        style={{ padding: "4px 9px", fontSize: 11.5 }}
                        disabled={enrollingFromJob || !enrollNameDraft.trim()}
                      >
                        {enrollingFromJob ? "Kaydediliyor..." : "Kaydet"}
                      </button>
                      <button
                        type="button"
                        className="btn-ghost"
                        style={{ padding: "4px 7px", fontSize: 11.5 }}
                        onClick={() => setShowEnrollPrompt(false)}
                      >
                        Vazgeç
                      </button>
                    </form>
                  ) : (
                    <button
                      type="button"
                      className="player-ctrl-btn"
                      disabled={enrollingFromJob}
                      onClick={() => {
                        const isUnknown = /^(?:konuşmacı|speaker)\s+\d+$/i.test(selectedSpeaker);
                        if (isUnknown) {
                          setEnrollNameDraft("");
                          setShowEnrollPrompt(true);
                        } else {
                          void handleEnrollSpeakerFromJob(selectedSpeaker, selectedSpeaker);
                        }
                      }}
                      title="Bu konuşmacının toplantıdaki sesini profiline ekle veya güçlendir"
                    >
                      {enrollingFromJob ? "Ekleniyor..." : "+ Ses Profiline Ekle / Güçlendir"}
                    </button>
                  )}

                  {speakerStats.length > 1 && (
                    <div className="segmented-toggle" role="group" aria-label="Filtre görünüm modu">
                      <button
                        type="button"
                        className={speakerFilterMode === "only" ? "active" : ""}
                        onClick={() => setSpeakerFilterMode("only")}
                      >
                        Sadece Bu Kişi
                      </button>
                      <button
                        type="button"
                        className={speakerFilterMode === "spot" ? "active" : ""}
                        onClick={() => setSpeakerFilterMode("spot")}
                      >
                        Spot Modu
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <div className="reader-tools-row">
            <input
              type="search"
              className="reader-search"
              placeholder="Metinde veya konuşmacıda ara..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />

            <div className="btn-row">
              {isRepaired && (
                <div className="segmented-toggle" role="group" aria-label="Metin görünümü">
                  <button
                    type="button"
                    className={!showRawText ? "active" : ""}
                    onClick={() => setShowRawText(false)}
                  >
                    Temiz
                  </button>
                  <button
                    type="button"
                    className={showRawText ? "active" : ""}
                    onClick={() => setShowRawText(true)}
                  >
                    Ham
                  </button>
                </div>
              )}

              <label className="checkbox-line" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                <input
                  type="checkbox"
                  checked={showTechTrace}
                  onChange={(e) => setShowTechTrace(e.target.checked)}
                />
                <span>Teknik İz</span>
              </label>
            </div>
          </div>
        </header>

        <div className={`reader-body ${isPlaying ? "reader-playing" : ""}`}>
          {/* Quiet Batch Past-Meeting Rematch Banner */}
          {pastMatchPrompt && (
            <div className="batch-rematch-strip" style={{ width: "100%", maxWidth: "72ch" }}>
              <span>
                Geçmiş <strong>{pastMatchPrompt.count}</strong> toplantıda{" "}
                <strong>{pastMatchPrompt.speakerName}</strong> ile eşleşen bilinmeyen sesler bulundu.
              </span>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn-sage"
                  style={{ padding: "5px 11px", fontSize: 12 }}
                  disabled={batchRematching}
                  onClick={() => void handleBatchRematchSpeaker(pastMatchPrompt.speakerName)}
                >
                  {batchRematching ? "Güncelleniyor..." : "Tümünü Güncelle"}
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  style={{ padding: "5px 8px", fontSize: 12 }}
                  onClick={() => setPastMatchPrompt(null)}
                >
                  Kapat
                </button>
              </div>
            </div>
          )}

          {/* Editorial Candidate Profile Suggestion Strip */}
          {candidates.some((c) => c.status === "pending") && (
            <section className="candidate-strip" aria-label="Aday konuşmacı önerileri">
              <p className="section-label">Aday Konuşmacı Eşleşmeleri</p>
              {candidates
                .filter((c) => c.status === "pending")
                .map((cand) => {
                  const busy = actingCandidateId === cand.candidate_id;
                  const consistencyPct = Math.round((cand.acoustic_consistency || 0) * 100);
                  return (
                    <div key={cand.candidate_id} className="candidate-row">
                      <div className="candidate-info">
                        <div className="candidate-headline">
                          <strong>
                            {cand.source_speaker} → {cand.suggested_name}
                          </strong>
                          <span className="mono-num" style={{ fontSize: 11.5, color: "var(--ink-faint)" }}>
                            {cand.evidence_timestamp}
                          </span>
                          {!cand.acoustic_ready && (
                            <span className="status-text status-text-ochre">
                              {cand.conflict_with_profile
                                ? `Çakışma: ${cand.conflict_with_profile}`
                                : cand.acoustic_clean_seconds < 15
                                  ? "Kısa ses (<15 sn)"
                                  : "Düşük tutarlılık"}
                            </span>
                          )}
                        </div>
                        {cand.evidence_quote && (
                          <span className="candidate-quote">&ldquo;{cand.evidence_quote}&rdquo;</span>
                        )}
                        <div className="candidate-metrics">
                          <span>{cand.acoustic_clean_seconds.toFixed(1)} sn temiz ses</span>
                          <span>·</span>
                          <span>%{consistencyPct} tutarlılık</span>
                        </div>
                      </div>

                      <div className="btn-row">
                        <button
                          type="button"
                          className="btn-primary"
                          style={{ padding: "5px 10px", fontSize: 12 }}
                          disabled={busy}
                          onClick={() => void handleApproveCandidate(cand, false)}
                        >
                          Onayla ve Profili Kaydet
                        </button>
                        <button
                          type="button"
                          className="btn-secondary"
                          style={{ padding: "5px 10px", fontSize: 12 }}
                          disabled={busy}
                          onClick={() => void handleApproveCandidate(cand, true)}
                        >
                          Sadece Bu Toplantıda Adlandır
                        </button>
                        <button
                          type="button"
                          className="btn-ghost"
                          style={{ padding: "5px 8px", fontSize: 12 }}
                          disabled={busy}
                          onClick={() => void handleRejectCandidate(cand)}
                        >
                          Yoksay
                        </button>
                      </div>
                    </div>
                  );
                })}
            </section>
          )}

          {loadingTranscript ? (
            <div className="empty-note">
              <div className="spinner-sm" style={{ margin: "0 auto 10px" }} />
              Transkript açılıyor...
            </div>
          ) : filteredTurns.length === 0 ? (
            <div className="empty-note">
              {searchQuery
                ? "Arama ölçütüne uyan konuşma bulunamadı."
                : "Bu kayıtta konuşma metni bulunmuyor."}
            </div>
          ) : (
            <div className="reader-column">
              {filteredTurns.map((turn) => {
                const color = speakerColor(turn.speaker);
                const isEditing = editingSpeaker === turn.speaker;
                const displayText = showRawText ? turn.raw_text : turn.text;
                const isTurnActive = activeSync.turnId === turn.turn_id;
                const isDimmed =
                  selectedSpeaker !== null &&
                  speakerFilterMode === "spot" &&
                  turn.speaker !== selectedSpeaker;

                const hasSubSegments =
                  !showRawText && !turn.corrections?.length
                    ? Boolean(turn.segments && turn.segments.length > 0)
                    : showRawText && Boolean(turn.segments && turn.segments.length > 0);

                // Render sub-segments (with click-to-seek and zero-layout-shift active highlighting)
                let paragraphContent: React.ReactNode;
                if (hasSubSegments && turn.segments && turn.segments.length > 0 && !searchQuery.trim()) {
                  paragraphContent = turn.segments.map((sub, sIdx) => {
                    const isSubActive = isTurnActive && activeSync.subIdx === sIdx;
                    const subWords = sub.words ?? [];
                    const showWordHighlight = isSubActive && isPlaying && subWords.length > 0;
                    return (
                      <span
                        key={`${turn.turn_id}-s-${sIdx}`}
                        ref={isSubActive ? activeElementRef : undefined}
                        className={`subseg-span ${isSubActive ? "subseg-span-active" : ""} ${showWordHighlight ? "subseg-span-has-words" : ""}`}
                        title={`${formatShortTime(sub.start)} — Dinlemek için tıklayın`}
                        onClick={() => seekToTime(sub.start, true)}
                      >
                        {showWordHighlight
                          ? subWords.map((w, wIdx) => (
                              <span key={`${turn.turn_id}-s-${sIdx}-w-${wIdx}`}>
                                <span
                                  className={
                                    activeSync.wordIdx === wIdx ? "word-span-active" : undefined
                                  }
                                >
                                  {w.word}
                                </span>
                                {wIdx < subWords.length - 1 ? " " : ""}
                              </span>
                            ))
                          : sub.text}
                        {sIdx < (turn.segments?.length ?? 0) - 1 ? " " : ""}
                      </span>
                    );
                  });
                } else {
                  paragraphContent = (
                    <span
                      ref={isTurnActive ? activeElementRef : undefined}
                      className={`subseg-span ${isTurnActive ? "subseg-span-active" : ""}`}
                      onClick={() => seekToTime(turn.start, true)}
                    >
                      {highlightText(displayText, turn.corrections, showRawText, searchQuery)}
                    </span>
                  );
                }

                return (
                  <article
                    key={turn.turn_id}
                    className={`turn-block ${isTurnActive ? "turn-block-active" : ""} ${isDimmed ? "turn-block-dimmed" : ""}`}
                  >
                    <div className="turn-gutter">
                      <button
                        type="button"
                        className="turn-time-btn"
                        title="Kaydı bu andan oynat"
                        onClick={() => seekToTime(turn.start, true)}
                      >
                        {formatShortTime(turn.start)}
                      </button>
                      {showTechTrace && (
                        <span className="turn-trace">
                          {channelHumanLabel(turn.channel)}
                          {turn.avg_confidence > 0
                            ? `\n%${Math.round(turn.avg_confidence * 100)}`
                            : ""}
                        </span>
                      )}
                    </div>

                    <div className="turn-bar" style={{ backgroundColor: color }} />

                    <div className="turn-content">
                      {isEditing ? (
                        <form
                          className="turn-speaker-edit"
                          onSubmit={(e) => {
                            e.preventDefault();
                            void handleRenameSpeaker(turn.speaker);
                          }}
                        >
                          <input
                            type="text"
                            className="turn-speaker-input"
                            autoFocus
                            value={speakerDraft}
                            disabled={renamingSpeaker}
                            onChange={(e) => setSpeakerDraft(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Escape") setEditingSpeaker(null);
                            }}
                          />
                          <button
                            type="submit"
                            className="btn-primary"
                            style={{ padding: "4px 9px", fontSize: 11.5 }}
                            disabled={renamingSpeaker}
                          >
                            Kaydet
                          </button>
                          <button
                            type="button"
                            className="btn-ghost"
                            style={{ padding: "4px 8px", fontSize: 11.5 }}
                            onClick={() => setEditingSpeaker(null)}
                          >
                            Vazgeç
                          </button>
                        </form>
                      ) : (
                        <button
                          type="button"
                          className="turn-speaker-btn"
                          style={{ color }}
                          title="Konuşmacıyı yeniden adlandırmak için tıklayın"
                          onClick={() => {
                            setEditingSpeaker(turn.speaker);
                            setSpeakerDraft(turn.speaker);
                          }}
                        >
                          {turn.speaker}
                        </button>
                      )}

                      <p className="turn-paragraph">{paragraphContent}</p>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>

        {/* Saved Meeting Co-Pilot Notes Slide-Over Drawer */}
        {notesDrawerOpen && jobCopilotNotes && (
          <div
            className="drawer-backdrop"
            onClick={() => setNotesDrawerOpen(false)}
            role="dialog"
            aria-modal="true"
            aria-label="Asistan Notları"
          >
            <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
              <div className="drawer-head">
                <h2 className="editorial-heading" style={{ fontSize: 20 }}>
                  Asistan Notları
                </h2>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setNotesDrawerOpen(false)}
                >
                  Kapat
                </button>
              </div>

              {jobCopilotNotes.insights.map((ins) => (
                <article key={ins.id} className="copilot-card">
                  <div className="copilot-card-meta">
                    <span className="status-text status-text-sage">{ins.category}</span>
                    <span className="mono-num" style={{ fontSize: 11, color: "var(--ink-faint)" }}>
                      {ins.timestamp_str}
                    </span>
                  </div>
                  <strong className="copilot-card-title">{ins.title}</strong>
                  <p className="copilot-card-body">{ins.body}</p>
                  {ins.suggested_question && (
                    <p className="copilot-card-question">Soru: {ins.suggested_question}</p>
                  )}
                </article>
              ))}

              {jobCopilotNotes.answers.map((ans) => (
                <article key={ans.id} className="copilot-card copilot-card-answer">
                  <div className="copilot-card-meta">
                    <span className="status-text status-text-muted">Soru &amp; Yanıt</span>
                    <span className="mono-num" style={{ fontSize: 11, color: "var(--ink-faint)" }}>
                      {ans.timestamp_str}
                    </span>
                  </div>
                  <strong className="copilot-card-title">{ans.question}</strong>
                  <p className="copilot-card-body" style={{ whiteSpace: "pre-wrap" }}>
                    {ans.answer}
                  </p>
                </article>
              ))}
            </div>
          </div>
        )}
      </div>
    );
  }

  // ── Studio Home: Console + Meeting Ledger ────────────────────────────────
  const isRecording = recorder.state === "recording";
  const isPaused = recorder.state === "paused";
  const isIdle = recorder.state === "idle";

  return (
    <div
      className={`studio-with-copilot ${dragActive ? "ledger-drop-active" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragActive(true);
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragActive(false);
        const file = e.dataTransfer.files?.[0];
        if (file) void uploadFile(file);
      }}
    >
      <div className="studio-main-pane">
      {/* Top Studio Console */}
      <section className="studio-console">
        <div className="studio-console-row">
          <div className="studio-title-wrap">
            <input
              type="text"
              className="studio-title-input"
              value={meetingTitle}
              onChange={(e) => setMeetingTitle(e.target.value)}
              placeholder="Adsız toplantı..."
              disabled={!isIdle}
            />
            <button
              type="button"
              className="btn-ghost"
              onClick={() => setSourceDrawerOpen((v) => !v)}
              disabled={!connected || !isIdle}
              title="Ses kaynaklarını seç"
            >
              Ses Kaynağı {sourceDrawerOpen ? "▴" : "▾"}
            </button>
          </div>

          <div className="studio-controls-right">
            <button
              type="button"
              className={copilotOpen ? "btn-secondary" : "btn-ghost"}
              onClick={() => setCopilotOpen((v) => !v)}
              title="Canlı dinleyen ve anlık yanıt veren asistan panelini aç/kapat"
            >
              Canlı Asistan
            </button>

            <span className={`studio-timer ${isRecording ? "studio-timer-live" : ""}`}>
              {formatDuration(recorder.elapsed_sec)}
            </span>

            {isIdle ? (
              <>
                <button
                  type="button"
                  className="btn-primary"
                  disabled={!connected || busyAction !== null}
                  onClick={() => void handleStartRecording()}
                >
                  {busyAction === "start" ? "Başlatılıyor..." : "Kaydı Başlat"}
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept={ACCEPTED_AUDIO}
                  className="hidden-input"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void uploadFile(file);
                  }}
                />
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={!connected || uploading}
                  onClick={() => fileInputRef.current?.click()}
                >
                  {uploading ? "Yükleniyor..." : "Ses Yükle"}
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={busyAction !== null}
                  onClick={() => void handlePauseOrResume()}
                >
                  {isRecording ? "Duraklat" : "Devam Et"}
                </button>
                <button
                  type="button"
                  className="btn-live"
                  disabled={busyAction !== null}
                  onClick={() => void handleStopRecording()}
                >
                  {busyAction === "stop" ? "Kaydediliyor..." : "Bitir"}
                </button>
              </>
            )}
          </div>
        </div>

        {/* Collapsible Audio Source Drawer */}
        {sourceDrawerOpen && isIdle && (
          <div className="source-drawer">
            <div className="source-field">
              <label>Oda Mikrofonu</label>
              <select
                className="studio-select"
                value={selectedMic}
                onChange={(e) => setSelectedMic(e.target.value)}
                disabled={!devices?.backend_available}
              >
                <option value="none">Kapalı</option>
                {devices?.microphones.map((dev) => (
                  <option key={dev.index} value={String(dev.index)}>
                    {dev.name} {dev.is_default ? "(Varsayılan)" : ""}
                  </option>
                ))}
              </select>
            </div>

            <div className="source-field">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                }}
              >
                <label>Kanal 2 (Karşı Taraf Sesi)</label>
                <div className="segmented-toggle" role="group" aria-label="Kanal 2 yakalama modu">
                  <button
                    type="button"
                    className={channel2Mode === "device" ? "active" : ""}
                    onClick={() => setChannel2Mode("device")}
                  >
                    Tüm Sistem Sesi
                  </button>
                  <button
                    type="button"
                    className={channel2Mode === "app" ? "active" : ""}
                    onClick={() => setChannel2Mode("app")}
                  >
                    Uygulama Sesi
                  </button>
                </div>
              </div>

              {channel2Mode === "device" ? (
                <select
                  className="studio-select"
                  value={selectedLoopback}
                  onChange={(e) => setSelectedLoopback(e.target.value)}
                  disabled={!devices?.backend_available}
                >
                  <option value="none">Kapalı</option>
                  {devices?.loopbacks.map((dev) => (
                    <option key={dev.index} value={String(dev.index)}>
                      {dev.name} {dev.is_default ? "(Varsayılan)" : ""}
                    </option>
                  ))}
                </select>
              ) : (
                <select
                  className="studio-select"
                  value={selectedAppPid}
                  onChange={(e) => setSelectedAppPid(e.target.value)}
                >
                  <option value="">
                    {audioApps?.apps.length
                      ? "Uygulama seçin (Discord / Meet / WhatsApp)..."
                      : "Aktif ses uygulaması bulunamadı (Sistem sesine düşer)"}
                  </option>
                  {audioApps?.apps.map((app) => (
                    <option key={app.pid} value={String(app.pid)}>
                      {app.display_name}
                      {app.window_title ? ` — ${app.window_title}` : ""} (PID {app.pid})
                    </option>
                  ))}
                </select>
              )}
            </div>

            <label className="checkbox-line" style={{ paddingBottom: 8 }}>
              <input
                type="checkbox"
                checked={autoEnqueue}
                onChange={(e) => setAutoEnqueue(e.target.checked)}
              />
              <span>Bitince otomatik döküm başlat</span>
            </label>

            <button
              type="button"
              className="btn-ghost"
              onClick={() => void loadDevices()}
            >
              Yenile
            </button>
          </div>
        )}

        {/* Live One-Tap Bookmark Strip while recording/paused */}
        {!isIdle && (
          <div className="bookmark-strip">
            <div className="btn-row">
              <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                {isPaused ? "Kayıt duraklatıldı" : "Canlı kayıt sürüyor"} · Anlık yer imi:
              </span>
              {recorder.capture_mode && recorder.capture_mode !== "idle" && (
                <span className="capture-mode-tag">
                  {recorder.capture_mode === "process_loopback"
                    ? `Uygulama Sesi${recorder.target_process_name ? ` · ${recorder.target_process_name}` : ""}`
                    : recorder.capture_mode === "device_loopback"
                      ? "Sistem Sesi (Loopback)"
                      : "Sadece Mikrofon"}
                </span>
              )}
            </div>
            <div className="btn-row">
              <button
                type="button"
                className="bookmark-pill"
                onClick={() => void handleBookmark("Karar")}
              >
                + Karar
              </button>
              <button
                type="button"
                className="bookmark-pill"
                onClick={() => void handleBookmark("Soru")}
              >
                + Soru
              </button>
              <button
                type="button"
                className="bookmark-pill"
                onClick={() => void handleBookmark("Önemli")}
              >
                + Önemli An
              </button>
            </div>
          </div>
        )}
      </section>

      {/* Meeting Ledger */}
      <section className="ledger-wrap">
        <div className="ledger-header">
          <p className="section-label">Toplantı Defteri ({jobs.length})</p>
          <span style={{ fontSize: 12, color: "var(--ink-faint)" }}>
            Ses dosyasını doğrudan buraya sürükleyip bırakabilirsiniz
          </span>
        </div>

        {jobs.length === 0 ? (
          <div className="empty-note">
            Henüz kayıt yok. Yukarıdan canlı kayıt başlatın veya bir ses dosyası sürükleyin.
          </div>
        ) : (
          <div className="ledger-list">
            {jobs.map((job) => {
              const canRead =
                job.status === "READY_FOR_AGENT" || job.status === "STAGING_READY";
              const canEnqueue =
                job.status === "PAUSED" ||
                job.status === "CANCELLED" ||
                job.status === "FAILED";
              const canCancel =
                job.status === "QUEUED" ||
                job.status === "PROCESSING_AUDIO" ||
                job.status === "ANALYZING";
              const canDelete =
                job.status !== "RECORDING" && job.status !== "PROCESSING_AUDIO";
              const showProgress =
                job.status === "QUEUED" ||
                job.status === "PROCESSING_AUDIO" ||
                job.status === "ANALYZING";

              return (
                <article
                  key={job.id}
                  className={`ledger-row ${canRead ? "ledger-row-clickable" : ""}`}
                  onClick={() => {
                    if (canRead) void openReadingView(job);
                  }}
                >
                  <div className="ledger-row-main">
                    <h2 className="ledger-title">{job.title}</h2>
                    <div className="ledger-meta">
                      <span>
                        {new Date(job.created_at).toLocaleDateString("tr-TR", {
                          day: "2-digit",
                          month: "short",
                          hour: "2-digit",
                          minute: "2-digit",
                        })}
                      </span>
                      <span>·</span>
                      <span className="mono-num">{formatDuration(job.duration_sec)}</span>
                      <span>·</span>
                      <span>
                        {job.source_type === "live_dual_track" ? "Canlı Kayıt" : "Yüklenen Ses"}
                      </span>
                      {job.error_message && (
                        <span style={{ color: "var(--accent-live)" }}>· {job.error_message}</span>
                      )}
                    </div>
                  </div>

                  <div className="btn-row" onClick={(e) => e.stopPropagation()}>
                    {showProgress && (
                      <div className="ledger-progress-line" title={`%${job.progress}`}>
                        <div
                          className="ledger-progress-fill"
                          style={{ width: `${job.progress}%` }}
                        />
                      </div>
                    )}

                    <span className={`status-text ${humanStatusClass(job.status)}`}>
                      {humanStatusLabel(job.status)}
                    </span>

                    {canEnqueue && (
                      <button
                        type="button"
                        className="btn-secondary"
                        disabled={busyAction !== null}
                        onClick={() => void handleJobAction(job.id, "enqueue")}
                      >
                        İşle
                      </button>
                    )}
                    {canCancel && (
                      <button
                        type="button"
                        className="btn-ghost"
                        disabled={busyAction !== null}
                        onClick={() => void handleJobAction(job.id, "cancel")}
                      >
                        Durdur
                      </button>
                    )}
                    {canDelete && (
                      <button
                        type="button"
                        className="btn-ghost"
                        disabled={busyAction !== null}
                        onClick={() => void handleJobAction(job.id, "delete")}
                      >
                        Sil
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>
      </div>

      {copilotOpen && (
        <LiveCopilotPanel
          engineUrl={engineUrl}
          connected={connected}
          isRecording={isRecording}
          byokSettings={byokSettings}
          onNotify={onNotify}
          onClose={() => setCopilotOpen(false)}
        />
      )}
    </div>
  );
}
