import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import RecordQueueTab from "./components/RecordQueueTab";
import SettingsRemoteTab from "./components/SettingsRemoteTab";
import StagingReviewTab from "./components/StagingReviewTab";
import VoiceprintsTab from "./components/VoiceprintsTab";
import type { ByokSettings, CheckStatus, PreflightReport } from "./types";

const DEFAULT_ENGINE_URL = "http://127.0.0.1:8765";

type ActiveTab =
  | "preflight"
  | "record-queue"
  | "staging-review"
  | "voiceprints"
  | "settings";

function statusLabel(status: CheckStatus): string {
  switch (status) {
    case "ok":
      return "OK";
    case "warn":
      return "UYARI";
    case "error":
      return "HATA";
  }
}

async function resolveEngineUrl(): Promise<string> {
  try {
    const url = await invoke<string>("get_engine_url");
    if (url && url.startsWith("http")) {
      return url;
    }
  } catch {
    // Fallback when running frontend standalone in browser dev mode
  }
  return DEFAULT_ENGINE_URL;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("record-queue");
  const [engineUrl, setEngineUrl] = useState<string>("");
  const [connected, setConnected] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [report, setReport] = useState<PreflightReport | null>(null);
  const [byokSettings, setByokSettings] = useState<ByokSettings>({
    provider: "ollama",
    model: "llama3.1",
    baseUrl: "http://127.0.0.1:11434",
    apiKey: "",
  });

  const runPreflight = useCallback(
    async (targetUrl?: string) => {
      setLoading(true);
      setErrorMessage(null);

      const baseUrl = targetUrl ?? (engineUrl || (await resolveEngineUrl()));
      if (!engineUrl) {
        setEngineUrl(baseUrl);
      }

      const maxAttempts = targetUrl ? 1 : 20;
      for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
        try {
          const res = await fetch(`${baseUrl}/api/preflight`, {
            cache: "no-store",
          });
          if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
          }
          const data = (await res.json()) as PreflightReport;
          setReport(data);
          setConnected(true);
          setLoading(false);
          return;
        } catch (err) {
          if (attempt === maxAttempts) {
            setConnected(false);
            setLoading(false);
            setErrorMessage(
              err instanceof Error
                ? `Çekirdek motora bağlanılamadı (${baseUrl}): ${err.message}`
                : `Çekirdek motora bağlanılamadı (${baseUrl}).`,
            );
            return;
          }
          await new Promise((resolve) => setTimeout(resolve, 400));
        }
      }
    },
    [engineUrl],
  );

  useEffect(() => {
    void runPreflight();
  }, [runPreflight]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">MEETINGCORE · FAZ 3</p>
          <h1>
            {activeTab === "preflight"
              ? "Preflight Self-Check & Sistem Durumu"
              : activeTab === "voiceprints"
                ? "Ses Profilleri (Voiceprints)"
                : activeTab === "staging-review"
                  ? "Taslak & Gap Onay İncelemesi"
                  : activeTab === "settings"
                    ? "Ayarlar & Mobil LAN Kumanda"
                    : "Kayıt & İş Kuyruğu"}
          </h1>
        </div>
        <div className="topbar-actions">
          <span className={`pill ${connected ? "pill-ok" : "pill-warn"}`}>
            {connected ? `Motor Bağlı (${engineUrl})` : "Motor Bekleniyor..."}
          </span>
          {activeTab === "preflight" && (
            <button
              type="button"
              className="btn-primary"
              onClick={() => void runPreflight(engineUrl || undefined)}
              disabled={loading}
            >
              {loading ? "Denetleniyor..." : "Yeniden Denetle"}
            </button>
          )}
        </div>
      </header>

      <nav className="tab-bar" aria-label="Ana sekmeler">
        <button
          type="button"
          className={`tab-btn ${activeTab === "record-queue" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("record-queue")}
        >
          Kayıt &amp; Kuyruk
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "staging-review" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("staging-review")}
        >
          Taslak &amp; Onay
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "voiceprints" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("voiceprints")}
        >
          Ses Profilleri
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "settings" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("settings")}
        >
          Ayarlar &amp; Mobil Kumanda
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === "preflight" ? "tab-btn-active" : ""}`}
          onClick={() => setActiveTab("preflight")}
        >
          Sistem Durumu
        </button>
      </nav>

      {errorMessage && (
        <section className="banner banner-error">
          <strong>Bağlantı Hatası:</strong> {errorMessage}
        </section>
      )}

      {activeTab === "record-queue" ? (
        <RecordQueueTab engineUrl={engineUrl} connected={connected} />
      ) : activeTab === "staging-review" ? (
        <StagingReviewTab
          engineUrl={engineUrl}
          connected={connected}
          byokSettings={byokSettings}
          onOpenSettings={() => setActiveTab("settings")}
        />
      ) : activeTab === "voiceprints" ? (
        <VoiceprintsTab engineUrl={engineUrl} connected={connected} />
      ) : activeTab === "settings" ? (
        <SettingsRemoteTab
          engineUrl={engineUrl}
          connected={connected}
          byokSettings={byokSettings}
          onChangeByokSettings={setByokSettings}
        />
      ) : (
        <>
          {!report && !errorMessage && (
            <section className="loading-card">
              <div className="spinner" />
              <p>Python çekirdek motoru başlatılıyor ve sistem öz-denetimi yapılıyor...</p>
            </section>
          )}

          {report && (
            <main className="content">
              <section className="summary-strip">
                <div className="summary-left">
                  <span className={`badge badge-${report.status}`}>
                    GENEL DURUM: {statusLabel(report.status)}
                  </span>
                  <span className="muted">
                    Son denetim: {new Date(report.timestamp_utc).toLocaleTimeString("tr-TR")}
                  </span>
                </div>
                <div className="summary-right">
                  <span className="tier-chip">{report.hardware.tier_label}</span>
                  <span className="muted">
                    Ardışık Yükleme:{" "}
                    <strong>{report.hardware.sequential_loading ? "Zorunlu" : "Kapalı"}</strong>
                  </span>
                </div>
              </section>

              <section className="cards-grid">
                {report.checks.map((item) => (
                  <article key={item.id} className={`card card-${item.status}`}>
                    <div className="card-header">
                      <h2>{item.label}</h2>
                      <span className={`badge badge-${item.status}`}>
                        {statusLabel(item.status)}
                      </span>
                    </div>
                    <p className="card-summary">{item.summary}</p>
                    {item.detail && <p className="card-detail">{item.detail}</p>}
                    {item.remediation && (
                      <p className="card-remediation">Öneri: {item.remediation}</p>
                    )}
                  </article>
                ))}
              </section>

              <section className="hardware-panel">
                <h2>Donanım Profilleyici (HardwareProfiler)</h2>
                <div className="hw-grid">
                  <div>
                    <span className="hw-label">GPU</span>
                    <strong>{report.hardware.gpu.name ?? "Tespit Edilmedi (CPU)"}</strong>
                  </div>
                  <div>
                    <span className="hw-label">VRAM (Boş / Toplam)</span>
                    <strong>
                      {report.hardware.gpu.detected
                        ? `${report.hardware.gpu.free_vram_mb ?? 0} MB / ${report.hardware.gpu.total_vram_mb ?? 0} MB`
                        : "Yok"}
                    </strong>
                  </div>
                  <div>
                    <span className="hw-label">Sistem RAM (Boş / Toplam)</span>
                    <strong>
                      {Math.round(report.hardware.system_ram_available_mb / 1024)} GB /{" "}
                      {Math.round(report.hardware.system_ram_total_mb / 1024)} GB
                    </strong>
                  </div>
                  <div>
                    <span className="hw-label">Önerilen Whisper Profili</span>
                    <strong>
                      {report.hardware.recommended_whisper} ({report.hardware.compute_type})
                    </strong>
                  </div>
                </div>
                <p className="hw-notes">{report.hardware.notes}</p>
              </section>
            </main>
          )}
        </>
      )}
    </div>
  );
}
