import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import RecordQueueTab from "./components/RecordQueueTab";
import SettingsRemoteTab from "./components/SettingsRemoteTab";
import StagingReviewTab from "./components/StagingReviewTab";
import VoiceprintsTab from "./components/VoiceprintsTab";
import { syncAllKeychainSecretsToEngine } from "./keychain";
import type {
  ByokSettings,
  CheckStatus,
  Job,
  PreflightReport,
  RemoteInfo,
  ThemeMode,
  ToastMessage,
  ToastTone,
} from "./types";

const DEFAULT_ENGINE_URL = "http://127.0.0.1:8765";

type ActiveView = "studio" | "review" | "voices" | "settings";

async function resolveEngineUrl(ensureRunning = false): Promise<string> {
  try {
    const cmd = ensureRunning ? "ensure_engine_running" : "get_engine_url";
    const url = await invoke<string>(cmd);
    if (url && url.startsWith("http")) return url;
  } catch {
    // Browser dev fallback
  }
  return DEFAULT_ENGINE_URL;
}

async function probeHealth(baseUrl: string, timeoutMs = 2000): Promise<boolean> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${baseUrl}/health`, {
      cache: "no-store",
      signal: controller.signal,
    });
    return res.ok;
  } catch {
    return false;
  } finally {
    window.clearTimeout(timer);
  }
}

function checkDotClass(status: CheckStatus | undefined, connected: boolean): string {
  if (!connected) return "status-dot-error";
  if (status === "error") return "status-dot-error";
  if (status === "warn") return "status-dot-warn";
  return "status-dot-ok";
}

export default function App() {
  const [activeView, setActiveView] = useState<ActiveView>("studio");
  const [theme, setTheme] = useState<ThemeMode>(() => {
    try {
      const saved = window.localStorage.getItem("mc_theme");
      return saved === "paper" ? "paper" : "charcoal";
    } catch {
      return "charcoal";
    }
  });

  const [engineUrl, setEngineUrl] = useState<string>("");
  const [connected, setConnected] = useState<boolean>(false);
  const [loadingPreflight, setLoadingPreflight] = useState<boolean>(true);
  const [report, setReport] = useState<PreflightReport | null>(null);
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [pendingReviewCount, setPendingReviewCount] = useState<number>(0);
  const [pendingOpenJob, setPendingOpenJob] = useState<{
    jobId: string;
    speakerFilter?: string;
  } | null>(null);

  // Slide-over Drawers
  const [systemDrawerOpen, setSystemDrawerOpen] = useState<boolean>(false);
  const [remoteDrawerOpen, setRemoteDrawerOpen] = useState<boolean>(false);
  const [remoteInfo, setRemoteInfo] = useState<RemoteInfo | null>(null);
  const [rotatingPin, setRotatingPin] = useState<boolean>(false);

  // Bottom-right quiet Toast stack
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const [byokSettings, setByokSettings] = useState<ByokSettings>(() => {
    try {
      const raw = window.localStorage.getItem("mc_byok_profile");
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<ByokSettings>;
        if (parsed.provider && parsed.model) {
          return {
            provider: parsed.provider,
            model: parsed.model,
            baseUrl: parsed.baseUrl ?? "",
            apiKey: "",
          };
        }
      }
    } catch {
      // Ignore storage errors
    }
    return {
      provider: "groq",
      model: "llama-3.3-70b-versatile",
      baseUrl: "https://api.groq.com/openai/v1",
      apiKey: "",
    };
  });

  // Persist non-secret BYOK profile (provider/model/baseUrl only; apiKey is NEVER stored)
  useEffect(() => {
    try {
      window.localStorage.setItem(
        "mc_byok_profile",
        JSON.stringify({
          provider: byokSettings.provider,
          model: byokSettings.model,
          baseUrl: byokSettings.baseUrl,
        }),
      );
    } catch {
      // Ignore storage failures
    }
  }, [byokSettings.provider, byokSettings.model, byokSettings.baseUrl]);

  const engineUrlRef = useRef<string>("");
  const bootstrappingRef = useRef<boolean>(false);

  const notify = useCallback((text: string, tone: ToastTone = "info") => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-3), { id, text, tone }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((item) => item.id !== id));
    }, tone === "error" ? 5500 : 3500);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("mc_theme", theme);
    } catch {
      // Ignore storage failures
    }
  }, [theme]);

  const fetchPreflightReport = useCallback(async (baseUrl: string) => {
    setLoadingPreflight(true);
    try {
      const res = await fetch(`${baseUrl}/api/preflight`, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setReport((await res.json()) as PreflightReport);
    } catch {
      // Non-fatal
    } finally {
      setLoadingPreflight(false);
    }
  }, []);

  const fetchRemoteInfo = useCallback(async (baseUrl: string) => {
    try {
      const res = await fetch(`${baseUrl}/api/remote/info`, { cache: "no-store" });
      if (res.ok) {
        setRemoteInfo((await res.json()) as RemoteInfo);
      }
    } catch {
      // Non-fatal
    }
  }, []);

  const bootstrapEngine = useCallback(
    async (options?: { forceRestart?: boolean; silent?: boolean }) => {
      if (bootstrappingRef.current) return;
      bootstrappingRef.current = true;
      setLoadingPreflight(true);

      try {
        let baseUrl = engineUrlRef.current;
        if (options?.forceRestart) {
          try {
            const restartedUrl = await invoke<string>("restart_engine");
            if (restartedUrl && restartedUrl.startsWith("http")) {
              baseUrl = restartedUrl;
            }
          } catch {
            // Browser dev fallback
          }
        }
        if (!baseUrl) {
          baseUrl = await resolveEngineUrl(true);
        }
        if (engineUrlRef.current !== baseUrl) {
          engineUrlRef.current = baseUrl;
          setEngineUrl(baseUrl);
        }

        let healthy = false;
        const maxAttempts = options?.silent ? 5 : 40;
        for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
          if (await probeHealth(baseUrl, 1800)) {
            healthy = true;
            break;
          }
          // After ~5 seconds, ask Tauri sidecar supervisor to revive engine if it exited
          if (!options?.silent && attempt === 12) {
            const revivedUrl = await resolveEngineUrl(true);
            if (revivedUrl && revivedUrl !== baseUrl) {
              baseUrl = revivedUrl;
              engineUrlRef.current = baseUrl;
              setEngineUrl(baseUrl);
            }
          }
          if (attempt < maxAttempts) {
            await new Promise((resolve) => setTimeout(resolve, 450));
          }
        }

        if (!healthy) {
          setConnected(false);
          setLoadingPreflight(false);
          if (!options?.silent) {
            notify(
              "Çekirdek motor henüz yanıt vermedi; arka planda otomatik yeniden bağlanılıyor...",
              "error",
            );
          }
          return;
        }

        setConnected(true);
        // Sync OS Keychain keys strictly into Python RAM before preflight so STT status is exact
        await syncAllKeychainSecretsToEngine(baseUrl);
        await Promise.all([fetchPreflightReport(baseUrl), fetchRemoteInfo(baseUrl)]);
      } finally {
        bootstrappingRef.current = false;
      }
    },
    [fetchPreflightReport, fetchRemoteInfo, notify],
  );

  useEffect(() => {
    void bootstrapEngine();
  }, [bootstrapEngine]);

  // Permanent auto-reconnect when offline + lightweight health watchdog when connected
  useEffect(() => {
    const intervalMs = connected ? 12000 : 3500;
    const timer = window.setInterval(() => {
      if (bootstrappingRef.current) return;
      const baseUrl = engineUrlRef.current;
      if (!connected) {
        void bootstrapEngine({ silent: true });
        return;
      }
      if (!baseUrl) return;
      void (async () => {
        const ok = await probeHealth(baseUrl, 2500);
        if (!ok) {
          setConnected(false);
          void bootstrapEngine({ silent: true });
        }
      })();
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [connected, bootstrapEngine]);

  const handleJobsUpdated = useCallback((jobs: Job[]) => {
    const count = jobs.filter((j) => j.status === "STAGING_READY").length;
    setPendingReviewCount(count);
  }, []);

  const handleRotatePin = async () => {
    if (!engineUrl) return;
    setRotatingPin(true);
    try {
      const res = await fetch(`${engineUrl}/api/remote/rotate-pin`, { method: "POST" });
      if (res.ok) {
        setRemoteInfo((await res.json()) as RemoteInfo);
        notify("Yeni mobil kumanda PIN kodu üretildi.", "success");
      }
    } catch {
      notify("PIN yenilenemedi.", "error");
    } finally {
      setRotatingPin(false);
    }
  };

  const copyValue = async (val: string, label: string) => {
    try {
      await navigator.clipboard.writeText(val);
      notify(`${label} kopyalandı.`, "success");
    } catch {
      notify(`${label} kopyalanamadı.`, "error");
    }
  };

  return (
    <div className="studio-layout">
      {/* 216px Boxless Thin Left Rail */}
      <aside className="left-rail">
        <div className="rail-top">
          <div className="brand-mark">
            <span className={`studio-dot ${isRecording ? "studio-dot-live" : ""}`} />
            <span className="brand-word">MeetingCore</span>
          </div>

          <nav className="rail-nav" aria-label="Ana gezinme">
            <button
              type="button"
              className={`rail-item ${activeView === "studio" ? "rail-item-active" : ""}`}
              onClick={() => setActiveView("studio")}
            >
              <span>Stüdyo</span>
            </button>

            <button
              type="button"
              className={`rail-item ${activeView === "review" ? "rail-item-active" : ""}`}
              onClick={() => setActiveView("review")}
            >
              <span>İnceleme</span>
              {pendingReviewCount > 0 && (
                <span className="rail-badge">{pendingReviewCount}</span>
              )}
            </button>

            <button
              type="button"
              className={`rail-item ${activeView === "voices" ? "rail-item-active" : ""}`}
              onClick={() => setActiveView("voices")}
            >
              <span>Sesler</span>
            </button>

            <button
              type="button"
              className={`rail-item ${activeView === "settings" ? "rail-item-active" : ""}`}
              onClick={() => setActiveView("settings")}
            >
              <span>Ayarlar</span>
            </button>
          </nav>
        </div>

        {/* Bottom Compact Utility Row */}
        <div className="rail-bottom">
          <button
            type="button"
            className="rail-util-btn"
            onClick={() => setTheme((t) => (t === "charcoal" ? "paper" : "charcoal"))}
          >
            <span>Tema</span>
            <span className="rail-util-meta">{theme === "charcoal" ? "Kömür" : "Kâğıt"}</span>
          </button>

          <button
            type="button"
            className="rail-util-btn"
            onClick={() => {
              setRemoteDrawerOpen(true);
              if (engineUrl) void fetchRemoteInfo(engineUrl);
            }}
          >
            <span>Mobil Kumanda</span>
            <span className="rail-util-meta mono-num">{remoteInfo?.remote_pin ?? "···"}</span>
          </button>

          <button
            type="button"
            className="rail-util-btn"
            onClick={() => {
              setSystemDrawerOpen(true);
              if (engineUrl) void fetchPreflightReport(engineUrl);
            }}
          >
            <span className="rail-util-left">
              <span className={`status-dot ${checkDotClass(report?.status, connected)}`} />
              <span>Sistem</span>
            </span>
            <span className="rail-util-meta">
              {connected ? (report?.active_stt_mode === "remote_api" ? "Bulut" : "Yerel") : "Çevrimdışı"}
            </span>
          </button>
        </div>
      </aside>

      {/* Main Content Stage */}
      <main className="main-stage">
        {activeView === "studio" && (
          <RecordQueueTab
            engineUrl={engineUrl}
            connected={connected}
            byokSettings={byokSettings}
            onNotify={notify}
            onRecordingStateChange={setIsRecording}
            onJobsUpdated={handleJobsUpdated}
            pendingOpenJob={pendingOpenJob}
            onConsumedPendingOpenJob={() => setPendingOpenJob(null)}
          />
        )}

        {activeView === "review" && (
          <StagingReviewTab
            engineUrl={engineUrl}
            connected={connected}
            byokSettings={byokSettings}
            onOpenSettings={() => setActiveView("settings")}
            onNotify={notify}
          />
        )}

        {activeView === "voices" && (
          <VoiceprintsTab
            engineUrl={engineUrl}
            connected={connected}
            onNotify={notify}
            onOpenMeetingForSpeaker={(jobId, speakerName) => {
              setPendingOpenJob({ jobId, speakerFilter: speakerName });
              setActiveView("studio");
            }}
          />
        )}

        {activeView === "settings" && (
          <SettingsRemoteTab
            engineUrl={engineUrl}
            connected={connected}
            byokSettings={byokSettings}
            onChangeByokSettings={setByokSettings}
            onNotify={notify}
            onSettingsChanged={() => {
              if (engineUrl) void fetchPreflightReport(engineUrl);
            }}
          />
        )}
      </main>

      {/* Slide-Over Drawer: Mobile Remote (LAN URL + PIN) */}
      {remoteDrawerOpen && (
        <div
          className="drawer-backdrop"
          onClick={() => setRemoteDrawerOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label="Mobil Kumanda"
        >
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-head">
              <h2 className="editorial-heading" style={{ fontSize: 20 }}>
                Mobil Kumanda
              </h2>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setRemoteDrawerOpen(false)}
              >
                Kapat
              </button>
            </div>

            <p style={{ margin: 0, fontSize: 13, color: "var(--ink-muted)", lineHeight: 1.55 }}>
              Aynı Wi-Fi ağındaki telefonunuzun tarayıcısından aşağıdaki adresi açıp 6 haneli PIN
              kodunu girerek kaydı yönetebilir ve canlı yer imi bırakabilirsiniz.
            </p>

            {!remoteInfo ? (
              <div className="empty-note">Bağlantı bilgisi hazırlanıyor...</div>
            ) : (
              <>
                <div className="hairline-card">
                  <p className="section-label">Oturum PIN Kodu</p>
                  <div className="pin-display">{remoteInfo.remote_pin}</div>
                  <div className="btn-row" style={{ marginTop: 10 }}>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => void copyValue(remoteInfo.remote_pin, "PIN")}
                    >
                      PIN Kopyala
                    </button>
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={rotatingPin}
                      onClick={() => void handleRotatePin()}
                    >
                      {rotatingPin ? "Yenileniyor..." : "Yeni PIN Üret"}
                    </button>
                  </div>
                </div>

                <div className="hairline-card">
                  <p className="section-label" style={{ marginBottom: 8 }}>
                    Yerel Ağ Adresi
                  </p>
                  <div
                    className="mono-num"
                    style={{
                      fontSize: 13,
                      wordBreak: "break-all",
                      marginBottom: 12,
                      color: "var(--ink)",
                    }}
                  >
                    {remoteInfo.remote_url}
                  </div>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => void copyValue(remoteInfo.remote_url, "Bağlantı adresi")}
                  >
                    Adresi Kopyala
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* Slide-Over Drawer: System Preflight & Hardware */}
      {systemDrawerOpen && (
        <div
          className="drawer-backdrop"
          onClick={() => setSystemDrawerOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label="Sistem ve Donanım"
        >
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-head">
              <h2 className="editorial-heading" style={{ fontSize: 20 }}>
                Sistem &amp; Donanım
              </h2>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn-secondary"
                  disabled={loadingPreflight}
                  onClick={() => {
                    if (connected && engineUrl) {
                      void fetchPreflightReport(engineUrl);
                    } else {
                      void bootstrapEngine({ forceRestart: true });
                    }
                  }}
                >
                  {loadingPreflight
                    ? "Denetleniyor..."
                    : connected
                      ? "Yenile"
                      : "Motoru Başlat"}
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setSystemDrawerOpen(false)}
                >
                  Kapat
                </button>
              </div>
            </div>

            {!report ? (
              <div className="empty-note">Sistem raporu yükleniyor...</div>
            ) : (
              <>
                <div className="hairline-card">
                  <p className="section-label" style={{ marginBottom: 6 }}>
                    Aktif Ses-Metin Motoru
                  </p>
                  <strong style={{ fontSize: 14 }}>
                    {report.active_stt_summary || `${report.active_stt_provider} · ${report.active_stt_model}`}
                  </strong>
                  <p style={{ margin: "6px 0 0", fontSize: 12.5, color: "var(--ink-muted)" }}>
                    {report.hardware.gpu.detected
                      ? `${report.hardware.gpu.name} · ${report.hardware.gpu.free_vram_mb ?? 0} / ${report.hardware.gpu.total_vram_mb ?? 0} MB VRAM`
                      : "GPU tespit edilmedi (CPU modu)"}
                  </p>
                </div>

                <div>
                  {report.checks.map((item) => (
                    <div key={item.id} className="check-row">
                      <div className="check-row-top">
                        <strong style={{ fontSize: 13 }}>{item.label}</strong>
                        <span
                          className={`status-text ${
                            item.status === "ok"
                              ? "status-text-sage"
                              : item.status === "warn"
                                ? "status-text-ochre"
                                : "status-text-live"
                          }`}
                        >
                          {item.status === "ok"
                            ? "Hazır"
                            : item.status === "warn"
                              ? "Uyarı"
                              : "Hata"}
                        </span>
                      </div>
                      <span style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
                        {item.summary}
                      </span>
                      {item.remediation && (
                        <span style={{ fontSize: 12, color: "var(--accent-ochre)" }}>
                          {item.remediation}
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* Quiet Bottom-Right Toast Stack */}
      {toasts.length > 0 && (
        <div className="toast-stack" aria-live="polite">
          {toasts.map((t) => (
            <div key={t.id} className={`toast-item toast-item-${t.tone}`}>
              <span>{t.text}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
