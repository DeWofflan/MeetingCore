import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { byokSecretKey, getSecret, isTauriRuntime } from "../keychain";
import type {
  AudioDevicesResponse,
  ByokSettings,
  Job,
  JobStatus,
  RecorderStatus,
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
}: RecordQueueTabProps) {
  const [devices, setDevices] = useState<AudioDevicesResponse | null>(null);
  const [selectedMic, setSelectedMic] = useState<string>("");
  const [selectedLoopback, setSelectedLoopback] = useState<string>("");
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

  // Per-speaker filter & Spot Mode state
  const [selectedSpeaker, setSelectedSpeaker] = useState<string | null>(null);
  const [speakerFilterMode, setSpeakerFilterMode] = useState<"only" | "spot">("only");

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
      const res = await fetch(`${engineUrl}/api/audio/devices`, { cache: "no-store" });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const data = (await res.json()) as AudioDevicesResponse;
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

  const openReadingView = async (job: Job) => {
    if (!engineUrl) return;
    setReadingJob(job);
    setTranscript(null);
    setWaveformPeaks([]);
    setAudioDuration(job.duration_sec || 0);
    setCurrentTime(0);
    setIsPlaying(false);
    setSearchQuery("");
    setShowRawText(false);
    setEditingSpeaker(null);
    setSelectedSpeaker(null);
    setSpeakerFilterMode("only");
    setRematchMenuOpen(false);
    lastScrolledKeyRef.current = "";
    setLoadingTranscript(true);
    try {
      const [tRes, wRes] = await Promise.all([
        fetch(`${engineUrl}/api/jobs/${job.id}/transcript`, { cache: "no-store" }),
        fetch(`${engineUrl}/api/jobs/${job.id}/waveform?buckets=140`, { cache: "no-store" }).catch(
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
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Transkript yüklenemedi.", "error");
      setReadingJob(null);
    } finally {
      setLoadingTranscript(false);
    }
  };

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
      if (micIndex === null && loopbackIndex === null) {
        throw new Error("En az bir ses kaynağı seçin.");
      }

      const res = await fetch(`${engineUrl}/api/recorder/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: meetingTitle.trim() || null,
          mic_device_index: micIndex,
          loopback_device_index: loopbackIndex,
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      setSourceDrawerOpen(false);
      onNotify("Kayıt başlatıldı.", "success");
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
      let resolvedKey: string | null = byokSettings.apiKey.trim() || null;
      if (!resolvedKey && byokSettings.provider !== "ollama" && isTauriRuntime()) {
        try {
          const saved = await getSecret(byokSecretKey(byokSettings.provider));
          if (saved && saved.trim()) resolvedKey = saved.trim();
        } catch {
          // Engine RAM store will also be checked
        }
      }

      const res = await fetch(`${engineUrl}/api/jobs/${readingJob.id}/repair`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: byokSettings.provider,
          model: byokSettings.model.trim() || "llama-3.3-70b-versatile",
          base_url: byokSettings.baseUrl.trim() || null,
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

          {/* Per-Speaker Filter Chips & Spot Mode Bar */}
          {speakerStats.length > 1 && (
            <div className="speaker-filter-bar">
              <div className="speaker-chips" role="group" aria-label="Konuşmacı filtresi">
                <button
                  type="button"
                  className={`speaker-chip ${selectedSpeaker === null ? "speaker-chip-active" : ""}`}
                  onClick={() => setSelectedSpeaker(null)}
                >
                  <span>Tümü</span>
                </button>
                {speakerStats.map((sp) => (
                  <button
                    key={sp.name}
                    type="button"
                    className={`speaker-chip ${selectedSpeaker === sp.name ? "speaker-chip-active" : ""}`}
                    onClick={() =>
                      setSelectedSpeaker((prev) => (prev === sp.name ? null : sp.name))
                    }
                  >
                    <span className="speaker-chip-dot" style={{ backgroundColor: sp.color }} />
                    <span>{sp.name}</span>
                    <span className="speaker-chip-dur">{formatDuration(sp.durationSec)}</span>
                  </button>
                ))}
              </div>

              {selectedSpeaker && (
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
                        className={`subseg-span ${isSubActive ? "subseg-span-active" : ""}`}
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
      </div>
    );
  }

  // ── Studio Home: Console + Meeting Ledger ────────────────────────────────
  const isRecording = recorder.state === "recording";
  const isPaused = recorder.state === "paused";
  const isIdle = recorder.state === "idle";

  return (
    <div
      className={`stage-container-wide ${dragActive ? "ledger-drop-active" : ""}`}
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
              <label>Sistem Sesi (Loopback)</label>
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
            <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
              {isPaused ? "Kayıt duraklatıldı" : "Canlı kayıt sürüyor"} · Anlık yer imi:
            </span>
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
  );
}
