import { useCallback, useEffect, useState } from "react";
import { byokSecretKey, getSecret, isTauriRuntime } from "../keychain";
import type {
  ByokSettings,
  GapCategory,
  GapSeverity,
  Job,
  PromotionResult,
  StagingAnalysisPayload,
  ToastTone,
} from "../types";

interface StagingReviewTabProps {
  engineUrl: string;
  connected: boolean;
  byokSettings: ByokSettings;
  onOpenSettings: () => void;
  onNotify: (text: string, tone?: ToastTone) => void;
}

type ReviewSubTab = "summary" | "tasks" | "gaps";

function severityLabel(severity: GapSeverity): string {
  switch (severity) {
    case "critical":
      return "Kritik";
    case "high":
      return "Yüksek";
    case "medium":
      return "Orta";
    case "low":
      return "Düşük";
  }
}

function categoryLabel(category: GapCategory): string {
  switch (category) {
    case "missing_owner":
      return "Sorumlu Eksik";
    case "missing_deadline":
      return "Tarih Eksik";
    case "unresolved_conflict":
      return "Çözülmemiş Çelişki";
    case "ambiguous_decision":
      return "Muğlak Karar";
    case "missing_context":
      return "Eksik Bağlam";
  }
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

export default function StagingReviewTab({
  engineUrl,
  connected,
  byokSettings,
  onOpenSettings,
  onNotify,
}: StagingReviewTabProps) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [subTab, setSubTab] = useState<ReviewSubTab>("summary");

  const [staging, setStaging] = useState<StagingAnalysisPayload | null>(null);
  const [loadingStaging, setLoadingStaging] = useState<boolean>(false);
  const [analyzingId, setAnalyzingId] = useState<string | null>(null);
  const [approving, setApproving] = useState<boolean>(false);
  const [commitMessage, setCommitMessage] = useState<string>("");
  const [promotionResult, setPromotionResult] = useState<PromotionResult | null>(null);

  const fetchReviewJobs = useCallback(async () => {
    if (!engineUrl || !connected) return;
    try {
      const res = await fetch(`${engineUrl}/api/jobs`, { cache: "no-store" });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const allJobs = (await res.json()) as Job[];
      const filtered = allJobs.filter(
        (j) =>
          j.status === "READY_FOR_AGENT" ||
          j.status === "ANALYZING" ||
          j.status === "STAGING_READY",
      );
      setJobs(filtered);
      setSelectedJobId((prev) => {
        if (prev && filtered.some((j) => j.id === prev)) return prev;
        return filtered[0]?.id ?? null;
      });
    } catch (err) {
      onNotify(
        err instanceof Error ? err.message : "İnceleme listesi alınamadı.",
        "error",
      );
    }
  }, [engineUrl, connected, onNotify]);

  const selectedJob = jobs.find((j) => j.id === selectedJobId) ?? null;

  const fetchStaging = useCallback(
    async (jobId: string) => {
      if (!engineUrl || !connected) return;
      setLoadingStaging(true);
      try {
        const res = await fetch(`${engineUrl}/api/jobs/${jobId}/staging`, {
          cache: "no-store",
        });
        if (!res.ok) throw new Error(await readErrorMessage(res));
        setStaging((await res.json()) as StagingAnalysisPayload);
      } catch (err) {
        setStaging(null);
        onNotify(
          err instanceof Error ? err.message : "Taslak dosyaları okunamadı.",
          "error",
        );
      } finally {
        setLoadingStaging(false);
      }
    },
    [engineUrl, connected, onNotify],
  );

  useEffect(() => {
    void fetchReviewJobs();
  }, [fetchReviewJobs]);

  useEffect(() => {
    if (!connected) return;
    const hasAnalyzing = jobs.some((j) => j.status === "ANALYZING");
    const timer = window.setInterval(
      () => void fetchReviewJobs(),
      hasAnalyzing ? 2500 : 6000,
    );
    return () => window.clearInterval(timer);
  }, [connected, jobs, fetchReviewJobs]);

  useEffect(() => {
    setPromotionResult(null);
    setCommitMessage("");
    if (selectedJob && selectedJob.status === "STAGING_READY") {
      void fetchStaging(selectedJob.id);
    } else {
      setStaging(null);
    }
  }, [selectedJob?.id, selectedJob?.status, fetchStaging]);

  const handleRunByok = async (job: Job) => {
    if (!engineUrl) return;
    setAnalyzingId(job.id);
    try {
      let resolvedApiKey: string | null = byokSettings.apiKey.trim() || null;
      if (!resolvedApiKey && byokSettings.provider !== "ollama" && isTauriRuntime()) {
        try {
          const stored = await getSecret(byokSecretKey(byokSettings.provider));
          if (stored && stored.trim()) resolvedApiKey = stored.trim();
        } catch {
          // Engine RAM store fallback
        }
      }

      const res = await fetch(`${engineUrl}/api/jobs/${job.id}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: byokSettings.provider,
          model: byokSettings.model.trim() || "llama-3.3-70b-versatile",
          base_url: byokSettings.baseUrl.trim() || null,
          api_key: resolvedApiKey,
          temperature: 0.1,
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      onNotify("İki geçişli analiz başlatıldı.", "info");
      await fetchReviewJobs();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Analiz başlatılamadı.", "error");
    } finally {
      setAnalyzingId(null);
    }
  };

  const handleApprove = async () => {
    if (!engineUrl || !selectedJob) return;
    setApproving(true);
    try {
      const res = await fetch(`${engineUrl}/api/jobs/${selectedJob.id}/approve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          commit_message: commitMessage.trim() || null,
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const result = (await res.json()) as PromotionResult;
      setPromotionResult(result);
      onNotify(
        `${result.promoted_files.length} belge onaylandı ve ana bilgi tabanına aktarıldı.`,
        "success",
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Onaylama başarısız oldu.", "error");
    } finally {
      setApproving(false);
    }
  };

  return (
    <div className="review-split">
      {/* Left Thin Meeting List */}
      <aside className="review-sidebar">
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: 8,
            padding: "0 4px",
          }}
        >
          <p className="section-label">İnceleme ({jobs.length})</p>
          <button
            type="button"
            className="btn-ghost"
            style={{ padding: "3px 7px", fontSize: 11.5 }}
            onClick={() => void fetchReviewJobs()}
          >
            Yenile
          </button>
        </div>

        {jobs.length === 0 ? (
          <div className="empty-note" style={{ padding: "24px 8px" }}>
            Onay veya analiz bekleyen toplantı yok.
          </div>
        ) : (
          jobs.map((job) => {
            const active = job.id === selectedJobId;
            const statusText =
              job.status === "STAGING_READY"
                ? "Onay Bekliyor"
                : job.status === "ANALYZING"
                  ? "Analiz Ediliyor"
                  : "Analize Hazır";
            return (
              <button
                key={job.id}
                type="button"
                className={`review-item ${active ? "review-item-active" : ""}`}
                onClick={() => setSelectedJobId(job.id)}
              >
                <span className="review-item-title">{job.title}</span>
                <span className="review-item-sub">
                  {statusText} · {Math.round(job.duration_sec / 60)} dk
                </span>
              </button>
            );
          })
        )}
      </aside>

      {/* Right Wide Editorial Reading Canvas */}
      <section className="review-canvas">
        {!selectedJob ? (
          <div className="empty-note">İncelemek için soldan bir toplantı seçin.</div>
        ) : selectedJob.status === "READY_FOR_AGENT" ? (
          <div style={{ maxWidth: 640 }}>
            <h1 className="editorial-heading">{selectedJob.title}</h1>
            <p className="editorial-subheading">
              Ses dökümü tamamlandı. Harici bir MCP istemcisi ile analiz gönderebilir veya
              yapılandırılmış dil modeliyle doğrudan iki geçişli taslak oluşturabilirsiniz.
            </p>

            <div className="hairline-card" style={{ marginTop: 24 }}>
              <p style={{ margin: "0 0 6px", fontSize: 13.5, fontWeight: 600 }}>
                Seçili Model: {byokSettings.provider} · {byokSettings.model}
              </p>
              <p style={{ margin: "0 0 16px", fontSize: 12.5, color: "var(--ink-muted)" }}>
                İki geçişli analiz önce yapısal özet ve görevleri çıkarır, ardından eksik ve
                çelişkileri denetler.
              </p>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn-primary"
                  disabled={analyzingId === selectedJob.id}
                  onClick={() => void handleRunByok(selectedJob)}
                >
                  {analyzingId === selectedJob.id ? "Başlatılıyor..." : "Taslak Oluştur"}
                </button>
                <button type="button" className="btn-secondary" onClick={onOpenSettings}>
                  Model Ayarları
                </button>
              </div>
            </div>
          </div>
        ) : selectedJob.status === "ANALYZING" ? (
          <div className="empty-note" style={{ textAlign: "left", maxWidth: 520 }}>
            <div className="spinner-sm" style={{ marginBottom: 12 }} />
            <h2 className="editorial-heading" style={{ fontSize: 20 }}>
              {selectedJob.title} inceleniyor...
            </h2>
            <p className="editorial-subheading">
              Taslak çıkarımı ve öz-denetim tamamlandığında belgeler otomatik olarak açılacaktır.
            </p>
          </div>
        ) : loadingStaging ? (
          <div className="empty-note">Taslak belgeleri yükleniyor...</div>
        ) : !staging ? (
          <div className="empty-note">Bu toplantı için taslak içeriği bulunamadı.</div>
        ) : (
          <div>
            <div className="review-canvas-head">
              <div>
                <h1 className="editorial-heading">{selectedJob.title}</h1>
                <p className="editorial-subheading">
                  Taslak incelemesi ·{" "}
                  {staging.gaps.length === 0
                    ? "Açık nokta tespit edilmedi"
                    : `${staging.gaps.length} açık nokta inceleme bekliyor`}
                </p>
              </div>

              <div className="btn-row">
                <input
                  type="text"
                  className="reader-search"
                  style={{ width: 200 }}
                  placeholder="İsteğe bağlı onay notu..."
                  value={commitMessage}
                  onChange={(e) => setCommitMessage(e.target.value)}
                />
                <button
                  type="button"
                  className="btn-sage"
                  disabled={approving}
                  onClick={() => void handleApprove()}
                >
                  {approving ? "Aktarılıyor..." : "Onayla ve Ana Dokümana Aktar"}
                </button>
              </div>
            </div>

            {promotionResult && (
              <div className="hairline-card" style={{ marginBottom: 20, borderColor: "var(--accent-sage)" }}>
                <strong style={{ color: "var(--accent-sage)", fontSize: 13 }}>
                  Onaylandı ve Ana Bilgi Tabanına Aktarıldı
                </strong>
                <p style={{ margin: "6px 0 0", fontSize: 12.5, color: "var(--ink-muted)" }}>
                  {promotionResult.promoted_files.length} dosya aktarıldı
                  {promotionResult.git_committed && promotionResult.git_commit_sha
                    ? ` · Git kaydı: ${promotionResult.git_commit_sha.slice(0, 8)}`
                    : ""}
                </p>
              </div>
            )}

            <nav className="subtab-bar" aria-label="Taslak bölümleri">
              <button
                type="button"
                className={`subtab-btn ${subTab === "summary" ? "subtab-btn-active" : ""}`}
                onClick={() => setSubTab("summary")}
              >
                Özet
              </button>
              <button
                type="button"
                className={`subtab-btn ${subTab === "tasks" ? "subtab-btn-active" : ""}`}
                onClick={() => setSubTab("tasks")}
              >
                Görevler
              </button>
              <button
                type="button"
                className={`subtab-btn ${subTab === "gaps" ? "subtab-btn-active" : ""}`}
                onClick={() => setSubTab("gaps")}
              >
                Eksikler &amp; Denetim ({staging.gaps.length})
              </button>
            </nav>

            {subTab === "summary" && (
              <pre className="prose-doc">{staging.summary_md || "Özet içeriği boş."}</pre>
            )}

            {subTab === "tasks" && (
              <pre className="prose-doc">{staging.tasks_md || "Görev listesi boş."}</pre>
            )}

            {subTab === "gaps" && (
              <div>
                {staging.gaps.length === 0 ? (
                  <p className="editorial-subheading">
                    Bu toplantıda eksik veya çelişkili bir madde tespit edilmedi.
                  </p>
                ) : (
                  staging.gaps.map((gap, idx) => (
                    <article
                      key={`${gap.category}-${idx}`}
                      className={`gap-block gap-block-${gap.severity}`}
                    >
                      <div className="btn-row" style={{ marginBottom: 6 }}>
                        <span
                          className={`status-text ${
                            gap.severity === "critical" || gap.severity === "high"
                              ? "status-text-live"
                              : gap.severity === "medium"
                                ? "status-text-ochre"
                                : "status-text-sage"
                          }`}
                        >
                          {severityLabel(gap.severity)}
                        </span>
                        <span style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                          {categoryLabel(gap.category)}
                        </span>
                        {gap.evidence_timestamp && (
                          <span className="mono-num" style={{ fontSize: 12, color: "var(--ink-faint)" }}>
                            {gap.evidence_timestamp}
                          </span>
                        )}
                      </div>
                      <p style={{ margin: 0, fontSize: 14.5, lineHeight: 1.6 }}>
                        {gap.description}
                      </p>
                      <p className="gap-question-line">
                        <strong style={{ color: "var(--accent-ochre)" }}>Önerilen Soru:</strong>{" "}
                        {gap.suggested_question}
                      </p>
                    </article>
                  ))
                )}

                {staging.self_audit && staging.self_audit.checks.length > 0 && (
                  <div style={{ marginTop: 28, maxWidth: "70ch" }}>
                    <p className="section-label" style={{ marginBottom: 12 }}>
                      Öz-Denetim Kontrolü ({staging.self_audit.passed ? "Geçti" : "Uyarı Var"})
                    </p>
                    {staging.self_audit.checks.map((chk, i) => (
                      <div key={i} className="check-row">
                        <div className="check-row-top">
                          <strong style={{ fontSize: 13 }}>{chk.criterion}</strong>
                          <span
                            className={`status-text ${
                              chk.passed ? "status-text-sage" : "status-text-live"
                            }`}
                          >
                            {chk.passed ? "Uygun" : "Eksik"}
                          </span>
                        </div>
                        <span style={{ fontSize: 12.5, color: "var(--ink-muted)" }}>
                          {chk.details}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
