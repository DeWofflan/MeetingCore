import { useCallback, useEffect, useRef, useState } from "react";
import type { SpeakerProfile, ToastTone } from "../types";

interface VoiceprintsTabProps {
  engineUrl: string;
  connected: boolean;
  onNotify: (text: string, tone?: ToastTone) => void;
}

const ACCEPTED_AUDIO = ".wav,.mp3,.m4a,.ogg,.flac";

async function readErrorMessage(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string };
    if (data.detail) return data.detail;
  } catch {
    // Fallback
  }
  return `HTTP ${res.status}`;
}

/** Downsample Float32 PCM chunks to 16 kHz mono PCM-16 WAV Blob. */
function encodeMonoWav16k(chunks: Float32Array[], inputSampleRate: number): Blob {
  const totalLength = chunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  const targetRate = 16000;
  const ratio = inputSampleRate / targetRate;
  const outLength = Math.max(1, Math.floor(merged.length / ratio));
  const resampled = new Int16Array(outLength);
  for (let i = 0; i < outLength; i += 1) {
    const srcIdx = Math.min(merged.length - 1, Math.floor(i * ratio));
    const sample = Math.max(-1, Math.min(1, merged[srcIdx]));
    resampled[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
  }

  const dataBytes = resampled.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (pos: number, str: string) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(pos + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  let byteOffset = 44;
  for (let i = 0; i < resampled.length; i += 1) {
    view.setInt16(byteOffset, resampled[i], true);
    byteOffset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

export default function VoiceprintsTab({
  engineUrl,
  connected,
  onNotify,
}: VoiceprintsTabProps) {
  const [profiles, setProfiles] = useState<SpeakerProfile[]>([]);
  const [speakerName, setSpeakerName] = useState<string>("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState<boolean>(false);
  const [enrolling, setEnrolling] = useState<boolean>(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // Direct live microphone voiceprint capture
  const [liveRecording, setLiveRecording] = useState<boolean>(false);
  const [liveSeconds, setLiveSeconds] = useState<number>(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const pcmChunksRef = useRef<Float32Array[]>([]);
  const timerRef = useRef<number | null>(null);

  const loadProfiles = useCallback(async () => {
    if (!engineUrl) return;
    try {
      const res = await fetch(`${engineUrl}/api/speakers`, { cache: "no-store" });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      setProfiles((await res.json()) as SpeakerProfile[]);
    } catch (err) {
      onNotify(
        err instanceof Error ? `Ses profilleri alınamadı: ${err.message}` : "Ses profilleri alınamadı.",
        "error",
      );
    }
  }, [engineUrl, onNotify]);

  useEffect(() => {
    if (!connected || !engineUrl) return;
    void loadProfiles();
  }, [connected, engineUrl, loadProfiles]);

  const cleanupLiveCapture = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close();
      audioCtxRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => cleanupLiveCapture();
  }, [cleanupLiveCapture]);

  const submitEnrollmentFile = async (name: string, file: File) => {
    setEnrolling(true);
    try {
      const formData = new FormData();
      formData.append("name", name);
      formData.append("file", file);

      const res = await fetch(`${engineUrl}/api/speakers/enroll`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const created = (await res.json()) as SpeakerProfile;
      onNotify(
        `"${created.name}" ses profili kaydedildi (${created.sample_duration_sec.toFixed(1)} sn).`,
        "success",
      );
      setSpeakerName("");
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      await loadProfiles();
    } catch (err) {
      onNotify(
        err instanceof Error ? `Profil oluşturulamadı: ${err.message}` : "Profil oluşturulamadı.",
        "error",
      );
    } finally {
      setEnrolling(false);
    }
  };

  const handleEnrollSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = speakerName.trim();
    if (!trimmed) {
      onNotify("Lütfen konuşmacı adını girin.", "error");
      return;
    }
    if (!selectedFile) {
      onNotify("Lütfen bir ses dosyası bırakın veya mikrofondan kaydedin.", "error");
      return;
    }
    await submitEnrollmentFile(trimmed, selectedFile);
  };

  const handleStartLiveCapture = async () => {
    const trimmed = speakerName.trim();
    if (!trimmed) {
      onNotify("Mikrofonla kaydetmeden önce konuşmacı adını yazın.", "error");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);

      pcmChunksRef.current = [];
      processor.onaudioprocess = (ev) => {
        const channelData = ev.inputBuffer.getChannelData(0);
        pcmChunksRef.current.push(new Float32Array(channelData));
      };

      source.connect(processor);
      processor.connect(ctx.destination);

      mediaStreamRef.current = stream;
      audioCtxRef.current = ctx;
      processorRef.current = processor;

      setLiveSeconds(0);
      setLiveRecording(true);
      timerRef.current = window.setInterval(() => {
        setLiveSeconds((s) => s + 1);
      }, 1000);
    } catch {
      onNotify("Mikrofon erişimi alınamadı. Ses dosyası sürükleyerek profil ekleyebilirsiniz.", "error");
    }
  };

  const handleStopLiveCapture = async () => {
    const sampleRate = audioCtxRef.current?.sampleRate ?? 48000;
    const chunks = pcmChunksRef.current;
    const trimmed = speakerName.trim();

    cleanupLiveCapture();
    setLiveRecording(false);

    if (!chunks.length || liveSeconds < 2) {
      onNotify("Kayıt çok kısa. En az 15–30 saniye konuşmanız önerilir.", "error");
      return;
    }

    const wavBlob = encodeMonoWav16k(chunks, sampleRate);
    const wavFile = new File([wavBlob], `${trimmed.toLowerCase().replace(/\s+/g, "_")}.wav`, {
      type: "audio/wav",
    });
    await submitEnrollmentFile(trimmed, wavFile);
  };

  const handleDelete = async (profile: SpeakerProfile) => {
    setDeletingId(profile.id);
    try {
      const res = await fetch(`${engineUrl}/api/speakers/${profile.id}`, { method: "DELETE" });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      onNotify(`"${profile.name}" ses profili silindi.`, "info");
      await loadProfiles();
    } catch (err) {
      onNotify(
        err instanceof Error ? `Profil silinemedi: ${err.message}` : "Profil silinemedi.",
        "error",
      );
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="stage-container">
      <h1 className="editorial-heading">Ses Profilleri</h1>
      <p className="editorial-subheading">
        Ekip üyelerinin 15–30 saniyelik konuşma örneklerini ekleyin; toplantı kayıtlarında konuşmacılar
        otomatik olarak tanınır.
      </p>

      <div className="voice-grid">
        {/* Left: New Profile Form (Live Mic + Custom Dropzone) */}
        <section>
          <p className="section-label" style={{ marginBottom: 14 }}>
            Yeni Ses Profili
          </p>

          <form className="form-stack" onSubmit={(e) => void handleEnrollSubmit(e)}>
            <div className="field-group">
              <label className="field-label">Konuşmacı Adı</label>
              <input
                type="text"
                className="studio-input"
                value={speakerName}
                onChange={(e) => setSpeakerName(e.target.value)}
                placeholder="Örn. Deniz"
                disabled={enrolling || liveRecording}
              />
            </div>

            {/* Live Microphone Enrollment */}
            <div className="hairline-card">
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 12,
                }}
              >
                <div>
                  <strong style={{ fontSize: 13.5 }}>Mikrofondan Canlı Kaydet</strong>
                  <p style={{ margin: "3px 0 0", fontSize: 12, color: "var(--ink-muted)" }}>
                    {liveRecording
                      ? `Kaydediliyor (${liveSeconds} sn) — 15–30 saniye doğal konuşun`
                      : "Doğrudan mikrofondan 15–30 saniye okuyarak profil oluşturun"}
                  </p>
                </div>

                {!liveRecording ? (
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={!connected || enrolling}
                    onClick={() => void handleStartLiveCapture()}
                  >
                    Kayda Başla
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-live"
                    onClick={() => void handleStopLiveCapture()}
                  >
                    Bitir ve Oluştur
                  </button>
                )}
              </div>
            </div>

            {/* Custom Styled Dropzone (No raw browser file input UI) */}
            <div
              className={`custom-dropzone ${dragActive ? "custom-dropzone-active" : ""}`}
              onClick={() => {
                if (!enrolling && !liveRecording) fileInputRef.current?.click();
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                const file = e.dataTransfer.files?.[0];
                if (file) setSelectedFile(file);
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept={ACCEPTED_AUDIO}
                className="hidden-input"
                disabled={enrolling || liveRecording}
                onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
              />
              {selectedFile ? (
                <div>
                  <strong style={{ fontSize: 13.5 }}>{selectedFile.name}</strong>
                  <p style={{ margin: "4px 0 0", fontSize: 12, color: "var(--ink-muted)" }}>
                    {(selectedFile.size / 1024).toFixed(0)} KB · Değiştirmek için tıklayın veya
                    yeni dosya bırakın
                  </p>
                </div>
              ) : (
                <div>
                  <strong style={{ fontSize: 13.5 }}>Ses Dosyası Sürükle veya Seç</strong>
                  <p style={{ margin: "4px 0 0", fontSize: 12, color: "var(--ink-muted)" }}>
                    WAV, MP3, M4A, OGG veya FLAC (15–60 saniye önerilir)
                  </p>
                </div>
              )}
            </div>

            {selectedFile && (
              <div className="btn-row">
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={!connected || enrolling || liveRecording}
                >
                  {enrolling ? "Profil Oluşturuluyor..." : "Ses Profilini Kaydet"}
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => {
                    setSelectedFile(null);
                    if (fileInputRef.current) fileInputRef.current.value = "";
                  }}
                >
                  Temizle
                </button>
              </div>
            )}
          </form>
        </section>

        {/* Right: Enrolled Profiles List */}
        <section>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 14,
            }}
          >
            <p className="section-label">Kayıtlı Profiller ({profiles.length})</p>
            <button
              type="button"
              className="btn-ghost"
              style={{ padding: "3px 8px", fontSize: 12 }}
              onClick={() => void loadProfiles()}
            >
              Yenile
            </button>
          </div>

          {profiles.length === 0 ? (
            <div className="empty-note">
              Henüz kayıtlı ses profili yok. Eşleşmeyen konuşmacılar toplantılarda otomatik olarak
              Konuşmacı 1, Konuşmacı 2 şeklinde gruplanır.
            </div>
          ) : (
            <div>
              {profiles.map((profile) => (
                <article key={profile.id} className="voice-row">
                  <div>
                    <strong style={{ fontSize: 14.5 }}>{profile.name}</strong>
                    <p style={{ margin: "3px 0 0", fontSize: 12, color: "var(--ink-muted)" }}>
                      {profile.sample_count} örnek ·{" "}
                      <span className="mono-num">{profile.sample_duration_sec.toFixed(1)} sn</span>
                    </p>
                  </div>
                  <button
                    type="button"
                    className="btn-ghost"
                    disabled={deletingId !== null}
                    onClick={() => void handleDelete(profile)}
                  >
                    {deletingId === profile.id ? "Siliniyor..." : "Sil"}
                  </button>
                </article>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
