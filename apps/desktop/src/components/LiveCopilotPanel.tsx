import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { byokSecretKey, getSecret, isTauriRuntime } from "../keychain";
import type {
  ByokSettings,
  CopilotAnswer,
  CopilotConfig,
  CopilotInsight,
  CopilotInsightCategory,
  CopilotQuickAction,
  CopilotState,
  LiveTranscriptLine,
  ToastTone,
} from "../types";

interface LiveCopilotPanelProps {
  engineUrl: string;
  connected: boolean;
  isRecording: boolean;
  byokSettings: ByokSettings;
  onNotify: (text: string, tone?: ToastTone) => void;
  onClose: () => void;
}

function categoryLabel(cat: CopilotInsightCategory): string {
  switch (cat) {
    case "perspective":
      return "Farklı Açı";
    case "contradiction":
      return "Çelişki";
    case "blind_spot":
      return "Kör Nokta";
    case "risk":
      return "Risk";
    case "question":
      return "Soru";
  }
}

function categoryClass(cat: CopilotInsightCategory): string {
  if (cat === "contradiction" || cat === "risk") return "status-text-live";
  if (cat === "blind_spot") return "status-text-ochre";
  return "status-text-sage";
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

export default function LiveCopilotPanel({
  engineUrl,
  connected,
  isRecording,
  byokSettings,
  onNotify,
  onClose,
}: LiveCopilotPanelProps) {
  const [subTab, setSubTab] = useState<"assistant" | "stream">("assistant");
  const [config, setConfig] = useState<CopilotConfig>({
    enabled: false,
    proactive_enabled: true,
    pulse_interval_sec: 60,
  });
  const [sttStatus, setSttStatus] = useState<string>("idle");
  const [sttProvider, setSttProvider] = useState<string>("local");
  const [hasSttKey, setHasSttKey] = useState<boolean>(false);
  const [liveLines, setLiveLines] = useState<LiveTranscriptLine[]>([]);
  const [insights, setInsights] = useState<CopilotInsight[]>([]);
  const [answers, setAnswers] = useState<CopilotAnswer[]>([]);
  const [questionInput, setQuestionInput] = useState<string>("");
  const [asking, setAsking] = useState<boolean>(false);
  const [pulsing, setPulsing] = useState<boolean>(false);

  const feedEndRef = useRef<HTMLDivElement | null>(null);

  const resolveLlmKey = useCallback(async (): Promise<string | null> => {
    const inMem = byokSettings.apiKey.trim();
    if (inMem) return inMem;
    if (byokSettings.provider !== "ollama" && isTauriRuntime()) {
      try {
        const saved = await getSecret(byokSecretKey(byokSettings.provider));
        if (saved && saved.trim()) return saved.trim();
      } catch {
        // Engine RAM store fallback
      }
    }
    return null;
  }, [byokSettings.apiKey, byokSettings.provider]);

  const loadState = useCallback(async () => {
    if (!engineUrl || !connected) return;
    try {
      const res = await fetch(`${engineUrl}/api/copilot/state`, { cache: "no-store" });
      if (!res.ok) return;
      const data = (await res.json()) as CopilotState;
      setConfig(data.config);
      setSttStatus(data.stt_status);
      setSttProvider(data.stt_provider ?? "local");
      setHasSttKey(Boolean(data.has_stt_key));
      setLiveLines(data.live_lines ?? []);
      setInsights(data.insights ?? []);
      setAnswers(data.answers ?? []);
    } catch {
      // Non-fatal
    }
  }, [engineUrl, connected]);

  useEffect(() => {
    void loadState();
  }, [loadState]);

  // Localhost-only WebSocket connection for instant live feed & Co-Pilot updates
  useEffect(() => {
    if (!engineUrl || !connected) return;
    const wsUrl = engineUrl.replace(/^http/i, "ws") + "/ws/copilot";
    let ws: WebSocket | null = null;
    try {
      ws = new WebSocket(wsUrl);
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data)) as { event?: string; data?: unknown };
          if (msg.event === "live_transcript" && msg.data) {
            const line = msg.data as LiveTranscriptLine;
            setLiveLines((prev) => [...prev.slice(-49), line]);
          } else if (msg.event === "copilot_insight" && msg.data) {
            const ins = msg.data as CopilotInsight;
            setInsights((prev) =>
              prev.some((i) => i.id === ins.id) ? prev : [...prev, ins],
            );
          } else if (msg.event === "copilot_answer" && msg.data) {
            const ans = msg.data as CopilotAnswer;
            setAnswers((prev) =>
              prev.some((a) => a.id === ans.id) ? prev : [...prev, ans],
            );
          } else if (msg.event === "copilot_status" && msg.data) {
            const st = msg.data as Partial<CopilotState>;
            if (st.config) setConfig(st.config);
            if (typeof st.stt_status === "string") setSttStatus(st.stt_status);
          }
        } catch {
          // Ignore malformed frame
        }
      };
    } catch {
      // Non-fatal
    }
    return () => {
      if (ws && ws.readyState <= WebSocket.OPEN) {
        ws.close();
      }
    };
  }, [engineUrl, connected]);

  // Auto-scroll live transcript feed
  useEffect(() => {
    if (subTab === "stream") {
      feedEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [liveLines.length, subTab]);

  const updateConfig = async (patch: Partial<CopilotConfig>) => {
    if (!engineUrl) return;
    try {
      const res = await fetch(`${engineUrl}/api/copilot/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const next = (await res.json()) as CopilotConfig;
      setConfig(next);
      void loadState();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Asistan ayarı güncellenemedi.", "error");
    }
  };

  const triggerPulse = useCallback(
    async (force: boolean) => {
      if (!engineUrl || !connected || pulsing) return;
      setPulsing(true);
      try {
        const key = await resolveLlmKey();
        const res = await fetch(`${engineUrl}/api/copilot/pulse`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            force,
            provider: byokSettings.provider,
            model: byokSettings.model.trim() || "llama-3.3-70b-versatile",
            base_url: byokSettings.baseUrl.trim() || null,
            api_key: key,
          }),
        });
        if (!res.ok) {
          if (force) throw new Error(await readErrorMessage(res));
          return;
        }
        const data = (await res.json()) as { skipped: boolean; insight?: CopilotInsight | null };
        if (data.insight) {
          setInsights((prev) =>
            prev.some((i) => i.id === data.insight!.id) ? prev : [...prev, data.insight!],
          );
        } else if (force) {
          onNotify("Şu an yeni bir çelişki veya kritik bakış açısı tespit edilmedi.", "info");
        }
      } catch (err) {
        if (force) {
          onNotify(err instanceof Error ? err.message : "Proaktif nabız çalıştırılamadı.", "error");
        }
      } finally {
        setPulsing(false);
      }
    },
    [engineUrl, connected, pulsing, resolveLlmKey, byokSettings, onNotify],
  );

  // Automatic Proactive Pulse scheduler during active live recording
  useEffect(() => {
    if (!connected || !isRecording || !config.enabled || !config.proactive_enabled) return;
    const ms = (config.pulse_interval_sec || 60) * 1000;
    const timer = window.setInterval(() => {
      void triggerPulse(false);
    }, ms);
    return () => window.clearInterval(timer);
  }, [connected, isRecording, config.enabled, config.proactive_enabled, config.pulse_interval_sec, triggerPulse]);

  const handleAsk = async (opts: { question?: string; quickAction?: CopilotQuickAction }) => {
    if (!engineUrl || !connected) return;
    const q = (opts.question ?? questionInput).trim();
    if (!q && !opts.quickAction) return;
    setAsking(true);
    try {
      const key = await resolveLlmKey();
      const res = await fetch(`${engineUrl}/api/copilot/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q || null,
          quick_action: opts.quickAction ?? null,
          provider: byokSettings.provider,
          model: byokSettings.model.trim() || "llama-3.3-70b-versatile",
          base_url: byokSettings.baseUrl.trim() || null,
          api_key: key,
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const ans = (await res.json()) as CopilotAnswer;
      setAnswers((prev) => (prev.some((a) => a.id === ans.id) ? prev : [...prev, ans]));
      if (!opts.quickAction) setQuestionInput("");
      setSubTab("assistant");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Asistan yanıtı alınamadı.", "error");
    } finally {
      setAsking(false);
    }
  };

  const handleBookmarkCard = async (label: string, note: string) => {
    if (!engineUrl || !isRecording) {
      onNotify("Yer imi yalnızca canlı kayıt sırasında eklenebilir.", "info");
      return;
    }
    try {
      const res = await fetch(`${engineUrl}/api/recorder/bookmark`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label, note: note.slice(0, 180) }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      onNotify("İçgörü yer imi olarak işaretlendi.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Yer imi eklenemedi.", "error");
    }
  };

  // Merge insights and answers chronologically for the Assistant feed
  const combinedFeed = useMemo(() => {
    const items: Array<
      | { kind: "insight"; created_at: string; data: CopilotInsight }
      | { kind: "answer"; created_at: string; data: CopilotAnswer }
    > = [
      ...insights.map((data) => ({ kind: "insight" as const, created_at: data.created_at, data })),
      ...answers.map((data) => ({ kind: "answer" as const, created_at: data.created_at, data })),
    ];
    items.sort((a, b) => a.created_at.localeCompare(b.created_at));
    return items;
  }, [insights, answers]);

  const statusText = !config.enabled
    ? "Kapalı"
    : !hasSttKey || sttStatus === "key_required"
      ? "Anahtar Gerekli"
      : isRecording
        ? `Dinliyor · ${sttProvider}`
        : "Hazır";

  return (
    <aside className="copilot-pane" aria-label="Canlı Asistan">
      <div className="copilot-head">
        <div className="copilot-head-top">
          <div className="btn-row" style={{ gap: 8 }}>
            <strong style={{ fontFamily: "var(--font-serif)", fontSize: 16 }}>
              Canlı Asistan
            </strong>
            <span
              className={`status-text ${
                !config.enabled
                  ? "status-text-muted"
                  : !hasSttKey
                    ? "status-text-ochre"
                    : "status-text-sage"
              }`}
            >
              {statusText}
            </span>
          </div>
          <button type="button" className="btn-ghost" onClick={onClose} style={{ padding: "3px 7px" }}>
            ×
          </button>
        </div>

        <div className="copilot-controls-row">
          <label className="checkbox-line" style={{ fontSize: 12 }}>
            <input
              type="checkbox"
              checked={config.enabled}
              disabled={!connected}
              onChange={(e) => void updateConfig({ enabled: e.target.checked })}
            />
            <span>Dinlemeyi Aç</span>
          </label>

          <select
            className="copilot-select"
            aria-label="Proaktif nabız aralığı"
            disabled={!connected || !config.enabled}
            value={config.proactive_enabled ? String(config.pulse_interval_sec) : "off"}
            onChange={(e) => {
              const val = e.target.value;
              if (val === "off") {
                void updateConfig({ proactive_enabled: false });
              } else {
                void updateConfig({
                  proactive_enabled: true,
                  pulse_interval_sec: Number(val) as 45 | 60 | 90,
                });
              }
            }}
          >
            <option value="45">Proaktif: 45 sn</option>
            <option value="60">Proaktif: 60 sn</option>
            <option value="90">Proaktif: 90 sn</option>
            <option value="off">Proaktif: Kapalı</option>
          </select>
        </div>

        <div className="subtab-bar" style={{ marginBottom: 0, gap: 16 }}>
          <button
            type="button"
            className={`subtab-btn ${subTab === "assistant" ? "subtab-btn-active" : ""}`}
            style={{ padding: "7px 2px", fontSize: 12.5 }}
            onClick={() => setSubTab("assistant")}
          >
            Asistan ({combinedFeed.length})
          </button>
          <button
            type="button"
            className={`subtab-btn ${subTab === "stream" ? "subtab-btn-active" : ""}`}
            style={{ padding: "7px 2px", fontSize: 12.5 }}
            onClick={() => setSubTab("stream")}
          >
            Canlı Akış ({liveLines.length})
          </button>
        </div>
      </div>

      {config.enabled && !hasSttKey && (
        <div className="copilot-hint-bar">
          Canlı dinleme için Ayarlar → Ses &amp; STT bölümünden bulut STT anahtarı tanımlayın (0 VRAM).
        </div>
      )}

      {subTab === "assistant" ? (
        <>
          <div className="copilot-feed">
            {combinedFeed.length === 0 ? (
              <div className="empty-note" style={{ padding: "28px 8px", fontSize: 12.5 }}>
                Kayıt başladığında önemli çelişkiler, riskler ve farklı bakış açıları burada
                belirir. Aşağıdan anlık soru da sorabilirsiniz.
              </div>
            ) : (
              combinedFeed.map((item) =>
                item.kind === "insight" ? (
                  <article key={item.data.id} className="copilot-card">
                    <div className="copilot-card-meta">
                      <span className={`status-text ${categoryClass(item.data.category)}`}>
                        {categoryLabel(item.data.category)}
                      </span>
                      <span className="mono-num" style={{ fontSize: 11, color: "var(--ink-faint)" }}>
                        {item.data.timestamp_str}
                      </span>
                    </div>
                    <strong className="copilot-card-title">{item.data.title}</strong>
                    <p className="copilot-card-body">{item.data.body}</p>
                    {item.data.suggested_question && (
                      <p className="copilot-card-question">
                        Soru önerisi: {item.data.suggested_question}
                      </p>
                    )}
                    {isRecording && (
                      <button
                        type="button"
                        className="btn-ghost"
                        style={{ padding: "3px 6px", fontSize: 11.5, alignSelf: "flex-start" }}
                        onClick={() =>
                          void handleBookmarkCard(
                            categoryLabel(item.data.category),
                            `${item.data.title}: ${item.data.body}`,
                          )
                        }
                      >
                        + Yer İmi Olarak İşaretle
                      </button>
                    )}
                  </article>
                ) : (
                  <article key={item.data.id} className="copilot-card copilot-card-answer">
                    <div className="copilot-card-meta">
                      <span className="status-text status-text-muted">Yanıt</span>
                      <span className="mono-num" style={{ fontSize: 11, color: "var(--ink-faint)" }}>
                        {item.data.timestamp_str}
                      </span>
                    </div>
                    <strong className="copilot-card-title">{item.data.question}</strong>
                    <p className="copilot-card-body" style={{ whiteSpace: "pre-wrap" }}>
                      {item.data.answer}
                    </p>
                    {isRecording && (
                      <button
                        type="button"
                        className="btn-ghost"
                        style={{ padding: "3px 6px", fontSize: 11.5, alignSelf: "flex-start" }}
                        onClick={() =>
                          void handleBookmarkCard("Asistan Notu", `${item.data.question}: ${item.data.answer}`)
                        }
                      >
                        + Yer İmi Olarak İşaretle
                      </button>
                    )}
                  </article>
                ),
              )
            )}
          </div>

          <div className="copilot-footer">
            <div className="copilot-quick-row">
              <button
                type="button"
                className="bookmark-pill"
                disabled={!connected || asking}
                onClick={() => void handleAsk({ quickAction: "answer_last_question" })}
              >
                Son Soruyu Yanıtla
              </button>
              <button
                type="button"
                className="bookmark-pill"
                disabled={!connected || asking}
                onClick={() => void handleAsk({ quickAction: "alternative_view" })}
              >
                Farklı Açı
              </button>
              <button
                type="button"
                className="bookmark-pill"
                disabled={!connected || asking}
                onClick={() => void handleAsk({ quickAction: "clarify_decision" })}
              >
                Eksikleri Yakala
              </button>
            </div>

            <form
              className="copilot-input-bar"
              onSubmit={(e) => {
                e.preventDefault();
                void handleAsk({});
              }}
            >
              <input
                type="text"
                className="copilot-input"
                placeholder={asking ? "Yanıt hazırlanıyor..." : "Toplantı hakkında sor... (Enter)"}
                value={questionInput}
                disabled={!connected || asking}
                onChange={(e) => setQuestionInput(e.target.value)}
              />
              <button
                type="submit"
                className="btn-ghost"
                disabled={!connected || asking || !questionInput.trim()}
                style={{ padding: "5px 9px", fontSize: 12 }}
              >
                Sor
              </button>
            </form>
          </div>
        </>
      ) : (
        <div className="copilot-feed">
          {liveLines.length === 0 ? (
            <div className="empty-note" style={{ padding: "28px 8px", fontSize: 12.5 }}>
              Canlı dinleme aktif olduğunda konuşma satırları burada akacaktır.
            </div>
          ) : (
            liveLines.map((ln) => (
              <div key={ln.id} className="live-feed-line">
                <div className="live-feed-head">
                  <strong
                    style={{
                      fontSize: 12,
                      color:
                        ln.channel_label === "Sen" ? "var(--accent-sage)" : "var(--accent-ochre)",
                    }}
                  >
                    {ln.channel_label}
                  </strong>
                  <span className="mono-num" style={{ fontSize: 11, color: "var(--ink-faint)" }}>
                    {ln.timestamp_str}
                  </span>
                </div>
                <p style={{ margin: "2px 0 0", fontSize: 13, lineHeight: 1.5, color: "var(--ink-reading)" }}>
                  {ln.text}
                </p>
                {ln.detected_intro_name && (
                  <span style={{ fontSize: 11, color: "var(--accent-ochre)" }}>
                    İsim ipucu: {ln.detected_intro_name}
                  </span>
                )}
              </div>
            ))
          )}
          <div ref={feedEndRef} />
        </div>
      )}
    </aside>
  );
}
