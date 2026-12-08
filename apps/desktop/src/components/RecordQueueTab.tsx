import { useCallback, useEffect, useRef, useState } from "react";
import type {
  AudioDevicesResponse,
  Job,
  JobStatus,
  RecorderStatus,
  TranscriptDocument,
} from "../types";

interface RecordQueueTabProps {
  engineUrl: string;
  connected: boolean;
}

const ACCEPTED_AUDIO = ".wav,.mp3,.m4a,.ogg,.flac";

function formatDuration(totalSec: number): string {
  const safe = Math.max(0, Math.floor(totalSec));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return hrs > 0 ? `${pad(hrs)}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
}

function jobStatusLabel(status: JobStatus): string {
  switch (status) {
    case "RECORDING":
      return "KAYITTA";
    case "PAUSED":
      return "DURAKLATILDI";
    case "QUEUED":
      return "KUYRUKTA";
    case "PROCESSING_AUDIO":
      return "İŞLENİYOR";
    case "READY_FOR_AGENT":
      return "ANALİZE HAZIR";
    case "ANALYZING":
      return "ANALİZ EDİLİYOR";
    case "STAGING_READY":
      return "TASLAK HAZIR";
    case "CANCELLED":
      return "İPTAL EDİLDİ";
    case "FAILED":
      return "HATA";
  }
}

function jobStatusTone(status: JobStatus): string {
  switch (status) {
    case "READY_FOR_AGENT":
    case "STAGING_READY":
      return "badge-ok";
    case "RECORDING":
    case "PROCESSING_AUDIO":
    case "ANALYZING":
      return "badge-info";
    case "QUEUED":
    case "PAUSED":
      return "badge-warn";
    case "CANCELLED":
      return "badge-muted";
    case "FAILED":
      return "badge-error";
  }
}

async function readErrorMessage(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string };
    if (data.detail) {
      return data.detail;
    }
  } catch {
    // Fallback to HTTP status text
  }
  return `HTTP ${res.status}`;
}

export default function RecordQueueTab({
  engineUrl,
  connected,
}: RecordQueueTabProps) {
  const [devices, setDevices] = useState<AudioDevicesResponse | null>(null);
  const [selectedMic, setSelectedMic] = useState<string>("");
  const [selectedLoopback, setSelectedLoopback] = useState<string>("");
  const [meetingTitle, setMeetingTitle] = useState<string>("");
  const [autoEnqueue, setAutoEnqueue] = useState<boolean>(true);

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
  const [feedbackError, setFeedbackError] = useState<string | null>(null);
  const [feedbackInfo, setFeedbackInfo] = useState<string | null>(null);

  const [previewJob, setPreviewJob] = useState<Job | null>(null);
  const [previewTranscript, setPreviewTranscript] = useState<TranscriptDocument | null>(null);
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const openTranscriptPreview = async (job: Job) => {
    if (!engineUrl) return;
    setPreviewJob(job);
    setPreviewTranscript(null);
    setPreviewError(null);
    setPreviewLoading(true);
    try {
      const res = await fetch(`${engineUrl}/api/jobs/${job.id}/transcript`, {
        cache: "no-store",
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      setPreviewTranscript((await res.json()) as TranscriptDocument);
    } catch (err) {
      setPreviewError(
        err instanceof Error ? err.message : "Transkript yüklenemedi.",
      );
    } finally {
      setPreviewLoading(false);
    }
  };

  const closeTranscriptPreview = () => {
    setPreviewJob(null);
    setPreviewTranscript(null);
    setPreviewError(null);
  };

  const loadDevices = useCallback(async () => {
    if (!engineUrl) return;
    try {
      const res = await fetch(`${engineUrl}/api/audio/devices`, {
        cache: "no-store",
      });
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
      setFeedbackError(
        err instanceof Error ? `Ses cihazları alınamadı: ${err.message}` : "Ses cihazları alınamadı.",
      );
    }
  }, [engineUrl]);

  const refreshState = useCallback(async () => {
    if (!engineUrl) return;
    try {
      const [recRes, jobsRes] = await Promise.all([
        fetch(`${engineUrl}/api/recorder/status`, { cache: "no-store" }),
        fetch(`${engineUrl}/api/jobs`, { cache: "no-store" }),
      ]);
      if (recRes.ok) {
        setRecorder((await recRes.json()) as RecorderStatus);
      }
      if (jobsRes.ok) {
        setJobs((await jobsRes.json()) as Job[]);
      }
    } catch {
      // Connection banner in parent header already reflects offline state
    }
  }, [engineUrl]);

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
    const intervalMs = isActive ? 800 : 2500;
    const timer = window.setInterval(() => {
      void refreshState();
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [connected, engineUrl, recorder.state, jobs, refreshState]);

  const handleStartRecording = async () => {
    setFeedbackError(null);
    setFeedbackInfo(null);
    setBusyAction("start");
    try {
      const micIndex = selectedMic && selectedMic !== "none" ? Number(selectedMic) : null;
      const loopbackIndex =
        selectedLoopback && selectedLoopback !== "none" ? Number(selectedLoopback) : null;

      if (micIndex === null && loopbackIndex === null) {
        throw new Error("En az bir ses kaynağı (Mikrofon veya Sistem Sesi) seçin.");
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
      setFeedbackInfo("Çift kanal kayıt başlatıldı.");
      await refreshState();
    } catch (err) {
      setFeedbackError(err instanceof Error ? err.message : "Kayıt başlatılamadı.");
    } finally {
      setBusyAction(null);
    }
  };

  const handlePauseOrResume = async () => {
    setFeedbackError(null);
    const endpoint = recorder.state === "recording" ? "pause" : "resume";
    setBusyAction(endpoint);
    try {
      const res = await fetch(`${engineUrl}/api/recorder/${endpoint}`, {
        method: "POST",
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      await refreshState();
    } catch (err) {
      setFeedbackError(err instanceof Error ? err.message : "Kayıt durumu güncellenemedi.");
    } finally {
      setBusyAction(null);
    }
  };

  const handleStopRecording = async () => {
    setFeedbackError(null);
    setFeedbackInfo(null);
    setBusyAction("stop");
    try {
      const res = await fetch(`${engineUrl}/api/recorder/stop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auto_enqueue: autoEnqueue }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      setMeetingTitle("");
      setFeedbackInfo(
        autoEnqueue
          ? "Kayıt birleştirildi ve iş kuyruğuna alındı."
          : "Kayıt birleştirildi ve duraklatılmış olarak kaydedildi.",
      );
      await refreshState();
    } catch (err) {
      setFeedbackError(err instanceof Error ? err.message : "Kayıt sonlandırılamadı.");
    } finally {
      setBusyAction(null);
    }
  };

  const uploadFile = async (file: File) => {
    setFeedbackError(null);
    setFeedbackInfo(null);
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
      setFeedbackInfo(`"${created.title}" yüklendi (16 kHz mono) ve kuyruğa eklendi.`);
      await refreshState();
    } catch (err) {
      setFeedbackError(err instanceof Error ? err.message : "Dosya yüklenemedi.");
    } finally {
      setUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleJobAction = async (
    jobId: string,
    action: "enqueue" | "cancel" | "delete",
  ) => {
    setFeedbackError(null);
    setBusyAction(`${action}:${jobId}`);
    try {
      const url =
        action === "delete"
          ? `${engineUrl}/api/jobs/${jobId}`
          : `${engineUrl}/api/jobs/${jobId}/${action}`;
      const res = await fetch(url, {
        method: action === "delete" ? "DELETE" : "POST",
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      await refreshState();
    } catch (err) {
      setFeedbackError(err instanceof Error ? err.message : "İşlem başarısız oldu.");
    } finally {
      setBusyAction(null);
    }
  };

  const isRecording = recorder.state === "recording";
  const isPaused = recorder.state === "paused";
  const isIdle = recorder.state === "idle";

  return (
    <main className="content">
      {feedbackError && (
        <section className="banner banner-error">
          <strong>Hata:</strong> {feedbackError}
        </section>
      )}
      {feedbackInfo && (
        <section className="banner banner-info">{feedbackInfo}</section>
      )}

      <section className="two-col-grid">
        <article className="panel">
          <div className="panel-header">
            <div>
              <h2>Çift Kanal Canlı Ses Kaydı</h2>
              <p className="muted">
                Mikrofon (Kanal 1) + WASAPI Loopback (Kanal 2) parçalı kayıt
              </p>
            </div>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => void loadDevices()}
              disabled={!connected || !isIdle}
            >
              Cihazları Yenile
            </button>
          </div>

          <div className="form-grid">
            <label className="field">
              <span>Toplantı Başlığı (Opsiyonel)</span>
              <input
                type="text"
                value={meetingTitle}
                onChange={(e) => setMeetingTitle(e.target.value)}
                placeholder="Örn. Haftalık Sprint Değerlendirmesi"
                disabled={!isIdle}
              />
            </label>

            <label className="field">
              <span>Mikrofon (Kanal 1)</span>
              <select
                value={selectedMic}
                onChange={(e) => setSelectedMic(e.target.value)}
                disabled={!isIdle || !devices?.backend_available}
              >
                <option value="none">Devre Dışı</option>
                {devices?.microphones.map((dev) => (
                  <option key={dev.index} value={String(dev.index)}>
                    {dev.name} {dev.is_default ? "(Varsayılan)" : ""}
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Sistem Sesi / WASAPI Loopback (Kanal 2)</span>
              <select
                value={selectedLoopback}
                onChange={(e) => setSelectedLoopback(e.target.value)}
                disabled={!isIdle || !devices?.backend_available}
              >
                <option value="none">Devre Dışı</option>
                {devices?.loopbacks.map((dev) => (
                  <option key={dev.index} value={String(dev.index)}>
                    {dev.name} {dev.is_default ? "(Varsayılan)" : ""}
                  </option>
                ))}
              </select>
            </label>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={autoEnqueue}
                onChange={(e) => setAutoEnqueue(e.target.checked)}
              />
              <span>Kayıt bitince otomatik iş kuyruğuna ekle</span>
            </label>
          </div>

          <div className="recorder-bar">
            <div className="timer-block">
              <span
                className={`rec-dot ${
                  isRecording ? "rec-dot-live" : isPaused ? "rec-dot-paused" : ""
                }`}
              />
              <span className="timer-value">{formatDuration(recorder.elapsed_sec)}</span>
              <span className="muted">
                {isIdle
                  ? "Hazır"
                  : isRecording
                    ? `Kaydediliyor · Parça: M:${recorder.mic_chunks} / L:${recorder.loopback_chunks}`
                    : "Duraklatıldı"}
              </span>
            </div>

            <div className="btn-group">
              {isIdle ? (
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() => void handleStartRecording()}
                  disabled={!connected || busyAction !== null}
                >
                  {busyAction === "start" ? "Başlatılıyor..." : "Kaydı Başlat"}
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => void handlePauseOrResume()}
                    disabled={busyAction !== null}
                  >
                    {isRecording ? "Duraklat" : "Devam Et"}
                  </button>
                  <button
                    type="button"
                    className="btn-danger"
                    onClick={() => void handleStopRecording()}
                    disabled={busyAction !== null}
                  >
                    {busyAction === "stop" ? "Birleştiriliyor..." : "Kaydı Bitir"}
                  </button>
                </>
              )}
            </div>
          </div>
        </article>

        <article className="panel">
          <div className="panel-header">
            <div>
              <h2>Harici Ses Dosyası Yükle</h2>
              <p className="muted">
                Desteklenen formatlar: .wav, .mp3, .m4a, .ogg, .flac
              </p>
            </div>
          </div>

          <div
            className={`upload-dropzone ${dragActive ? "upload-dropzone-active" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const file = e.dataTransfer.files?.[0];
              if (file) {
                void uploadFile(file);
              }
            }}
          >
            <p className="upload-title">
              {uploading
                ? "Dosya yükleniyor ve 16 kHz mono WAV'a dönüştürülüyor..."
                : "Ses dosyasını buraya sürükleyip bırakın"}
            </p>
            <p className="muted">veya bilgisayarınızdan bir dosya seçin</p>
            <input
              ref={fileInputRef}
              type="file"
              accept={ACCEPTED_AUDIO}
              className="hidden-input"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) {
                  void uploadFile(file);
                }
              }}
            />
            <button
              type="button"
              className="btn-primary"
              disabled={!connected || uploading}
              onClick={() => fileInputRef.current?.click()}
            >
              {uploading ? "Yükleniyor..." : "Ses Dosyası Seç"}
            </button>
          </div>
        </article>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2>İş Kuyruğu ({jobs.length})</h2>
            <p className="muted">
              SQLite kalıcı iş kuyruğu — işler sırayla işlenir ve durdurulsa bile ham ses korunur
            </p>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => void refreshState()}
            disabled={!connected}
          >
            Yenile
          </button>
        </div>

        {jobs.length === 0 ? (
          <div className="empty-state">
            Henüz kayıtlı iş yok. Canlı kayıt başlatın veya harici bir ses dosyası yükleyin.
          </div>
        ) : (
          <div className="job-list">
            {jobs.map((job) => {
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
              const canViewTranscript =
                job.status === "READY_FOR_AGENT" || job.status === "STAGING_READY";

              return (
                <article
                  key={job.id}
                  className={`job-item ${canViewTranscript ? "job-item-clickable" : ""}`}
                  onClick={() => {
                    if (canViewTranscript) {
                      void openTranscriptPreview(job);
                    }
                  }}
                >
                  <div className="job-top">
                    <div>
                      <div className="job-title-row">
                        <h3>{job.title}</h3>
                        <span className={`badge ${jobStatusTone(job.status)}`}>
                          {jobStatusLabel(job.status)}
                        </span>
                      </div>
                      <p className="muted">
                        {job.source_type === "live_dual_track"
                          ? "Çift Kanal Kayıt"
                          : "Yüklenen Dosya"}{" "}
                        · Süre: {formatDuration(job.duration_sec)} ·{" "}
                        {new Date(job.created_at).toLocaleString("tr-TR")}
                      </p>
                    </div>

                    <div
                      className="btn-group"
                      onClick={(e) => e.stopPropagation()}
                    >
                      {canViewTranscript && (
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => void openTranscriptPreview(job)}
                        >
                          Transkripti Gör
                        </button>
                      )}
                      {canEnqueue && (
                        <button
                          type="button"
                          className="btn-primary"
                          disabled={busyAction !== null}
                          onClick={() => void handleJobAction(job.id, "enqueue")}
                        >
                          Analizi Başlat
                        </button>
                      )}
                      {canCancel && (
                        <button
                          type="button"
                          className="btn-danger"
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
                  </div>

                  <div className="progress-row">
                    <div className="progress-track">
                      <div
                        className={`progress-fill ${
                          job.status === "FAILED"
                            ? "progress-fill-error"
                            : job.status === "CANCELLED"
                              ? "progress-fill-muted"
                              : ""
                        }`}
                        style={{ width: `${job.progress}%` }}
                      />
                    </div>
                    <span className="progress-label">{job.progress}%</span>
                  </div>

                  {job.error_message && (
                    <p className="job-error">{job.error_message}</p>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </section>

      {previewJob && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Transkript Önizleme"
          onClick={closeTranscriptPreview}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <h2>{previewJob.title}</h2>
                {previewTranscript && (
                  <p className="muted">
                    Dil: {previewTranscript.language.toUpperCase()} · Süre:{" "}
                    {formatDuration(previewTranscript.duration_sec)} · Model:{" "}
                    {previewTranscript.model_used} ({previewTranscript.hardware_tier}) ·{" "}
                    {previewTranscript.segments.length} segment
                  </p>
                )}
              </div>
              <button
                type="button"
                className="btn-ghost"
                onClick={closeTranscriptPreview}
              >
                Kapat
              </button>
            </div>

            <div className="modal-body">
              {previewLoading && (
                <div className="loading-card">
                  <div className="spinner" />
                  <p>Transkript yükleniyor...</p>
                </div>
              )}

              {previewError && (
                <div className="banner banner-error">
                  <strong>Hata:</strong> {previewError}
                </div>
              )}

              {previewTranscript && previewTranscript.segments.length === 0 && (
                <div className="empty-state">
                  Bu kayıtta konuşma segmenti tespit edilmedi.
                </div>
              )}

              {previewTranscript && previewTranscript.segments.length > 0 && (
                <div className="transcript-list">
                  {previewTranscript.segments.map((seg, idx) => (
                    <div key={`${seg.start}-${idx}`} className="transcript-row">
                      <div className="transcript-meta">
                        <span className="ts-chip">{seg.timestamp_str}</span>
                        <span className="speaker-chip">{seg.speaker}</span>
                        <span className="muted">
                          {seg.channel}
                          {seg.confidence > 0
                            ? ` · %${Math.round(seg.confidence * 100)}`
                            : ""}
                        </span>
                      </div>
                      <p className="transcript-text">{seg.text}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </main>
  );
}
