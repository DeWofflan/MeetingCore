import { useCallback, useEffect, useRef, useState } from "react";
import type { SpeakerProfile } from "../types";

interface VoiceprintsTabProps {
  engineUrl: string;
  connected: boolean;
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

export default function VoiceprintsTab({
  engineUrl,
  connected,
}: VoiceprintsTabProps) {
  const [profiles, setProfiles] = useState<SpeakerProfile[]>([]);
  const [speakerName, setSpeakerName] = useState<string>("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [enrolling, setEnrolling] = useState<boolean>(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadProfiles = useCallback(async () => {
    if (!engineUrl) return;
    try {
      const res = await fetch(`${engineUrl}/api/speakers`, { cache: "no-store" });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      setProfiles((await res.json()) as SpeakerProfile[]);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? `Ses profilleri alınamadı: ${err.message}` : "Ses profilleri alınamadı.",
      );
    }
  }, [engineUrl]);

  useEffect(() => {
    if (!connected || !engineUrl) return;
    void loadProfiles();
  }, [connected, engineUrl, loadProfiles]);

  const handleEnroll = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMessage(null);
    setInfoMessage(null);

    const trimmedName = speakerName.trim();
    if (!trimmedName) {
      setErrorMessage("Lütfen ekip üyesinin adını girin.");
      return;
    }
    if (!selectedFile) {
      setErrorMessage("Lütfen 15–60 saniyelik bir ses örneği dosyası seçin.");
      return;
    }

    setEnrolling(true);
    try {
      const formData = new FormData();
      formData.append("name", trimmedName);
      formData.append("file", selectedFile);

      const res = await fetch(`${engineUrl}/api/speakers/enroll`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const created = (await res.json()) as SpeakerProfile;
      setInfoMessage(
        `"${created.name}" ses profili kaydedildi (${created.sample_count} örnek, ${created.sample_duration_sec.toFixed(1)} sn).`,
      );
      setSpeakerName("");
      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      await loadProfiles();
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? `Profil oluşturulamadı: ${err.message}` : "Profil oluşturulamadı.",
      );
    } finally {
      setEnrolling(false);
    }
  };

  const handleDelete = async (profile: SpeakerProfile) => {
    setErrorMessage(null);
    setInfoMessage(null);
    setDeletingId(profile.id);
    try {
      const res = await fetch(`${engineUrl}/api/speakers/${profile.id}`, {
        method: "DELETE",
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      setInfoMessage(`"${profile.name}" ses profili silindi.`);
      await loadProfiles();
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? `Profil silinemedi: ${err.message}` : "Profil silinemedi.",
      );
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <main className="content">
      {errorMessage && (
        <section className="banner banner-error">
          <strong>Hata:</strong> {errorMessage}
        </section>
      )}
      {infoMessage && (
        <section className="banner banner-info">{infoMessage}</section>
      )}

      <section className="two-col-grid">
        <article className="panel">
          <div className="panel-header">
            <div>
              <h2>Yeni Ses Profili Ekle (Voiceprint)</h2>
              <p className="muted">
                15–60 saniyelik temiz konuşma kaydı ile ECAPA-TDNN ses vektörü oluşturur
              </p>
            </div>
          </div>

          <form className="form-grid" onSubmit={(e) => void handleEnroll(e)}>
            <label className="field">
              <span>Ekip Üyesi Adı</span>
              <input
                type="text"
                value={speakerName}
                onChange={(e) => setSpeakerName(e.target.value)}
                placeholder="Örn. Ayşe Yılmaz"
                disabled={enrolling}
              />
            </label>

            <label className="field">
              <span>Ses Örneği (.wav, .mp3, .m4a, .ogg, .flac)</span>
              <input
                ref={fileInputRef}
                type="file"
                accept={ACCEPTED_AUDIO}
                disabled={enrolling}
                onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
              />
            </label>

            {selectedFile && (
              <p className="muted">
                Seçilen dosya: <strong>{selectedFile.name}</strong> (
                {(selectedFile.size / 1024).toFixed(0)} KB)
              </p>
            )}

            <div className="btn-group">
              <button
                type="submit"
                className="btn-primary"
                disabled={!connected || enrolling}
              >
                {enrolling ? "Vektör Çıkarılıyor..." : "Ses Profilini Kaydet"}
              </button>
            </div>
          </form>
        </article>

        <article className="panel">
          <div className="panel-header">
            <div>
              <h2>Kayıtlı Ses Profilleri ({profiles.length})</h2>
              <p className="muted">
                Toplantı segmentleri Cosine Similarity ile bu profillerle eşleştirilir
              </p>
            </div>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => void loadProfiles()}
              disabled={!connected}
            >
              Yenile
            </button>
          </div>

          {profiles.length === 0 ? (
            <div className="empty-state">
              Henüz kayıtlı ses profili yok. Eşleştirilemeyen konuşmacılar otomatik olarak
              &ldquo;Konuşmacı 1&rdquo;, &ldquo;Konuşmacı 2&rdquo; şeklinde gruplanır.
            </div>
          ) : (
            <div className="speaker-list">
              {profiles.map((profile) => (
                <article key={profile.id} className="speaker-item">
                  <div>
                    <div className="job-title-row">
                      <h3>{profile.name}</h3>
                      <span className="badge badge-ok">{profile.sample_count} örnek</span>
                    </div>
                    <p className="muted">
                      Toplam süre: {profile.sample_duration_sec.toFixed(1)} sn · Güncelleme:{" "}
                      {new Date(profile.updated_at).toLocaleString("tr-TR")}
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
        </article>
      </section>
    </main>
  );
}
