import { useCallback, useEffect, useState } from "react";
import { byokSecretKey, getSecret, isTauriRuntime } from "../keychain";
import type {
  ByokSettings,
  GapCategory,
  GapSeverity,
  Job,
  PromotionResult,
  StagingAnalysisPayload,
} from "../types";

interface StagingReviewTabProps {
  engineUrl: string;
  connected: boolean;
  byokSettings: ByokSettings;
  onOpenSettings: () => void;
}

function severityLabel(severity: GapSeverity): string {
  switch (severity) {
    case "critical":
      return "KRİTİK";
    case "high":
      return "YÜKSEK";
    case "medium":
      return "ORTA";
    case "low":
      return "DÜŞÜK";
  }
}

function severityClass(severity: GapSeverity): string {
  switch (severity) {
    case "critical":
    case "high":
      return "badge-error";
    case "medium":
      return "badge-warn";
    case "low":
      return "badge-info";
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
    if (data.detail) {
      return data.detail;
    }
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
}: StagingReviewTabProps) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [loadingJobs, setLoadingJobs] = useState<boolean>(false);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);

  const [staging, setStaging] = useState<StagingAnalysisPayload | null>(null);
  const [loadingStaging, setLoadingStaging] = useState<boolean>(false);

  const [analyzingId, setAnalyzingId] = useState<string | null>(null);
  const [approving, setApproving] = useState<boolean>(false);
  const [commitMessage, setCommitMessage] = useState<string>("");
  const [promotionResult, setPromotionResult] = useState<PromotionResult | null>(null);

  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);

  const fetchReviewJobs = useCallback(async () => {
    if (!engineUrl || !connected) return;
    setLoadingJobs(true);
    try {
      const res = await fetch(`${engineUrl}/api/jobs`, { cache: "no-store" });
      if (!res.ok) {
        throw new Error(await readErrorMessage(res));
      }
      const allJobs = (await res.json()) as Job[];
      const filtered = allJobs.filter(
        (j) =>
          j.status === "READY_FOR_AGENT" ||
          j.status === "ANALYZING" ||
          j.status === "STAGING_READY",
      );
      setJobs(filtered);
      setSelectedJobId((prev) => {
        if (prev && filtered.some((j) => j.id === prev)) {
          return prev;
        }
        return filtered[0]?.id ?? null;
      });
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Taslak iş listesi alınamadı.",
      );
    } finally {
      setLoadingJobs(false);
    }
  }, [engineUrl, connected]);

  const selectedJob = jobs.find((j) => j.id === selectedJobId) ?? null;

  const fetchStaging = useCallback(
    async (jobId: string) => {
      if (!engineUrl || !connected) return;
      setLoadingStaging(true);
      setErrorMessage(null);
      try {
        const res = await fetch(`${engineUrl}/api/jobs/${jobId}/staging`, {
          cache: "no-store",
        });
        if (!res.ok) {
          throw new Error(await readErrorMessage(res));
        }
        const data = (await res.json()) as StagingAnalysisPayload;
        setStaging(data);
      } catch (err) {
        setStaging(null);
        setErrorMessage(
          err instanceof Error ? err.message : "Taslak dosyaları okunamadı.",
        );
      } finally {
        setLoadingStaging(false);
      }
    },
    [engineUrl, connected],
  );

  useEffect(() => {
    void fetchReviewJobs();
  }, [fetchReviewJobs]);

  useEffect(() => {
    if (!connected) return;
    const hasAnalyzing = jobs.some((j) => j.status === "ANALYZING");
    const intervalMs = hasAnalyzing ? 2500 : 6000;
    const timer = window.setInterval(() => {
      void fetchReviewJobs();
    }, intervalMs);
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
    setErrorMessage(null);
    setInfoMessage(null);
    try {
      let resolvedApiKey: string | null = byokSettings.apiKey.trim() || null;
      if (!resolvedApiKey && byokSettings.provider !== "ollama" && isTauriRuntime()) {
        try {
          const stored = await getSecret(byokSecretKey(byokSettings.provider));
          if (stored && stored.trim()) {
            resolvedApiKey = stored.trim();
          }
        } catch {
          // Fallback to null if keychain is unavailable
        }
      }

      const res = await fetch(`${engineUrl}/api/jobs/${job.id}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: byokSettings.provider,
          model: byokSettings.model.trim() || "llama3.1",
          base_url: byokSettings.baseUrl.trim() || null,
          api_key: resolvedApiKey,
          temperature: 0.1,
        }),
      });
      if (!res.ok) {
        throw new Error(await readErrorMessage(res));
      }
      setInfoMessage(
        `BYOK / Yerel LLM analizi başlatıldı (${byokSettings.provider} / ${byokSettings.model}).`,
      );
      await fetchReviewJobs();
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "BYOK analizi başlatılamadı.",
      );
    } finally {
      setAnalyzingId(null);
    }
  };

  const handleApprove = async () => {
    if (!engineUrl || !selectedJob) return;
    setApproving(true);
    setErrorMessage(null);
    setInfoMessage(null);
    try {
      const res = await fetch(`${engineUrl}/api/jobs/${selectedJob.id}/approve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          commit_message: commitMessage.trim() || null,
        }),
      });
      if (!res.ok) {
        throw new Error(await readErrorMessage(res));
      }
      const result = (await res.json()) as PromotionResult;
      setPromotionResult(result);
      setInfoMessage(
        `${result.promoted_files.length} dosya 03_Approved bölgesine terfi ettirildi.`,
      );
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Onaylama ve terfi işlemi başarısız oldu.",
      );
    } finally {
      setApproving(false);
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
        <section className="banner banner-info">
          <strong>Bilgi:</strong> {infoMessage}
        </section>
      )}

      <section className="panel" style={{ marginBottom: 18 }}>
        <div className="panel-header">
          <div>
            <h2>Analize Hazır &amp; Taslak İşler</h2>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              <code>READY_FOR_AGENT</code> ve <code>STAGING_READY</code> durumundaki toplantıları
              inceleyin, açıkları denetleyin ve insan onayı ile <code>03_Approved</code> bölgesine
              terfi ettirin.
            </p>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => void fetchReviewJobs()}
            disabled={!connected || loadingJobs}
          >
            {loadingJobs ? "Yenileniyor..." : "Listeyi Yenile"}
          </button>
        </div>

        {jobs.length === 0 ? (
          <div className="empty-state">
            Şu anda analiz veya taslak onayı bekleyen iş bulunmuyor. Ses işleme tamamlandığında
            işler burada listelenir.
          </div>
        ) : (
          <div className="review-job-strip">
            {jobs.map((job) => {
              const active = job.id === selectedJobId;
              const badgeClass =
                job.status === "STAGING_READY"
                  ? "badge-ok"
                  : job.status === "ANALYZING"
                    ? "badge-info"
                    : "badge-warn";
              const label =
                job.status === "STAGING_READY"
                  ? "TASLAK HAZIR"
                  : job.status === "ANALYZING"
                    ? "ANALİZ EDİLİYOR"
                    : "MCP / BYOK BEKLİYOR";
              return (
                <button
                  key={job.id}
                  type="button"
                  className={`review-job-chip ${active ? "review-job-chip-active" : ""}`}
                  onClick={() => setSelectedJobId(job.id)}
                >
                  <div className="review-job-chip-top">
                    <strong>{job.title}</strong>
                    <span className={`badge ${badgeClass}`}>{label}</span>
                  </div>
                  <span className="muted">
                    {job.id} · {Math.round(job.duration_sec)} sn
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {selectedJob && selectedJob.status === "READY_FOR_AGENT" && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2>{selectedJob.title}</h2>
              <p className="muted" style={{ margin: "4px 0 0" }}>
                Transkript üretildi ve <strong>MCP ile analiz bekleniyor</strong>. Harici MCP
                istemcisi üzerinden analiz gönderebilir veya opsiyonel BYOK / Yerel LLM ile hemen
                taslak oluşturabilirsiniz.
              </p>
            </div>
            <span className="badge badge-warn">READY_FOR_AGENT</span>
          </div>

          <div className="byok-action-box">
            <div>
              <p className="card-summary" style={{ marginBottom: 4 }}>
                Aktif BYOK / Yerel LLM Profili:{" "}
                <strong>
                  {byokSettings.provider} · {byokSettings.model}
                </strong>
              </p>
              <p className="card-detail">
                Uç nokta: {byokSettings.baseUrl || "Varsayılan"} · API Anahtarı:{" "}
                {byokSettings.provider === "ollama"
                  ? "Ollama için gerekmez"
                  : isTauriRuntime()
                    ? "OS Keychain üzerinden yönetiliyor"
                    : byokSettings.apiKey
                      ? "Oturum belleğinde ayarlı"
                      : "Ayarlı değil"}
              </p>
            </div>
            <div className="btn-group">
              <button type="button" className="btn-secondary" onClick={onOpenSettings}>
                BYOK Ayarları
              </button>
              <button
                type="button"
                className="btn-primary"
                disabled={analyzingId === selectedJob.id}
                onClick={() => void handleRunByok(selectedJob)}
              >
                {analyzingId === selectedJob.id
                  ? "Analiz Başlatılıyor..."
                  : "BYOK / Yerel LLM ile Analiz Et"}
              </button>
            </div>
          </div>
        </section>
      )}

      {selectedJob && selectedJob.status === "ANALYZING" && (
        <section className="loading-card">
          <div className="spinner" />
          <div>
            <strong>{selectedJob.title} analiz ediliyor...</strong>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              İki geçişli analiz (Taslak Çıkarımı → Öz-Denetim &amp; Gap Analizi) tamamlandığında
              taslak otomatik olarak yüklenecektir.
            </p>
          </div>
        </section>
      )}

      {selectedJob && selectedJob.status === "STAGING_READY" && (
        <section className="stack-gap">
          {loadingStaging && (
            <section className="loading-card">
              <div className="spinner" />
              <p>02_Staging taslak çıktıları yükleniyor...</p>
            </section>
          )}

          {staging && (
            <>
              <div className="staging-three-pane">
                <article className="panel staging-pane">
                  <div className="panel-header">
                    <h2>Özet (summary.md)</h2>
                    <span className="badge badge-info">02_Staging</span>
                  </div>
                  <pre className="markdown-pre">{staging.summary_md || "Özet içeriği boş."}</pre>
                </article>

                <article className="panel staging-pane">
                  <div className="panel-header">
                    <h2>Görevler (tasks.md)</h2>
                    <span className="badge badge-info">Aksiyonlar</span>
                  </div>
                  <pre className="markdown-pre">{staging.tasks_md || "Görev içeriği boş."}</pre>
                </article>

                <article className="panel staging-pane">
                  <div className="panel-header">
                    <h2>Eksikler &amp; Öz-Denetim</h2>
                    {staging.self_audit && (
                      <span
                        className={`badge ${staging.self_audit.passed ? "badge-ok" : "badge-warn"}`}
                      >
                        {staging.self_audit.passed ? "ÖZ-DENETİM GEÇTİ" : "UYARI VAR"}
                      </span>
                    )}
                  </div>

                  {staging.gaps.length === 0 ? (
                    <div className="empty-state">Tespit edilen açık (gap) bulunmadı.</div>
                  ) : (
                    <div className="gap-list">
                      {staging.gaps.map((gap, idx) => (
                        <div key={`${gap.category}-${idx}`} className="gap-card">
                          <div className="gap-card-top">
                            <span className={`badge ${severityClass(gap.severity)}`}>
                              {severityLabel(gap.severity)}
                            </span>
                            <span className="badge badge-muted">
                              {categoryLabel(gap.category)}
                            </span>
                            {gap.evidence_timestamp && (
                              <span className="ts-chip">{gap.evidence_timestamp}</span>
                            )}
                          </div>
                          <p className="gap-desc">{gap.description}</p>
                          <p className="gap-question">
                            <strong>Önerilen Soru:</strong> {gap.suggested_question}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}

                  {staging.self_audit && (
                    <div className="audit-box">
                      <h3>Öz-Denetim (Self-Audit)</h3>
                      {staging.self_audit.checks.length > 0 && (
                        <ul className="audit-checks">
                          {staging.self_audit.checks.map((chk, i) => (
                            <li key={`${chk.criterion}-${i}`}>
                              <span className={`badge ${chk.passed ? "badge-ok" : "badge-error"}`}>
                                {chk.passed ? "OK" : "FAIL"}
                              </span>
                              <span>
                                <strong>{chk.criterion}:</strong> {chk.details}
                              </span>
                            </li>
                          ))}
                        </ul>
                      )}
                      {staging.self_audit.warnings.length > 0 && (
                        <div className="audit-notes">
                          <strong>Uyarılar:</strong>
                          <ul>
                            {staging.self_audit.warnings.map((w, i) => (
                              <li key={i}>{w}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {staging.self_audit.contradictions.length > 0 && (
                        <div className="audit-notes">
                          <strong>Çelişkiler:</strong>
                          <ul>
                            {staging.self_audit.contradictions.map((c, i) => (
                              <li key={i}>{c}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}
                </article>
              </div>

              <section className="panel approval-bar">
                <div className="approval-bar-left">
                  <h2>İnsan Onayı ve Terfi (02_Staging → 03_Approved)</h2>
                  <p className="muted" style={{ margin: "4px 0 0" }}>
                    Onayladığınızda taslak dosyaları <code>03_Approved/</code> klasörüne kopyalanır
                    ve Vault ayarlarında açıksa yerel Git commit oluşturulur.
                  </p>
                </div>
                <div className="approval-controls">
                  <input
                    type="text"
                    className="approval-input"
                    placeholder="Opsiyonel Git commit mesajı..."
                    value={commitMessage}
                    onChange={(e) => setCommitMessage(e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn-approve"
                    disabled={approving}
                    onClick={() => void handleApprove()}
                  >
                    {approving
                      ? "Terfi Ettiriliyor..."
                      : "Onayla ve 03_Approved'a Terfi Ettir"}
                  </button>
                </div>

                {promotionResult && (
                  <div className="promotion-result">
                    <div className="row-between-wrap">
                      <span className="badge badge-ok">TERFİ TAMAMLANDI</span>
                      {promotionResult.git_committed && promotionResult.git_commit_sha && (
                        <span className="ts-chip">
                          Git Commit: {promotionResult.git_commit_sha.slice(0, 10)}
                        </span>
                      )}
                    </div>
                    <p className="card-detail" style={{ marginTop: 8 }}>
                      Hedef Klasör: <code>{promotionResult.destination_dir}</code>
                    </p>
                    <ul className="promoted-file-list">
                      {promotionResult.promoted_files.map((fp) => (
                        <li key={fp}>
                          <code>{fp}</code>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </section>
            </>
          )}
        </section>
      )}
    </main>
  );
}
