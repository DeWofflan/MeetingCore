import { useCallback, useEffect, useState } from "react";
import {
  byokSecretKey,
  deleteSecret,
  getSecret,
  isTauriRuntime,
  saveSecret,
} from "../keychain";
import type { ByokProvider, ByokSettings, RemoteInfo, VaultConfig } from "../types";

interface SettingsRemoteTabProps {
  engineUrl: string;
  connected: boolean;
  byokSettings: ByokSettings;
  onChangeByokSettings: (next: ByokSettings) => void;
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

export default function SettingsRemoteTab({
  engineUrl,
  connected,
  byokSettings,
  onChangeByokSettings,
}: SettingsRemoteTabProps) {
  const [vaultConfig, setVaultConfig] = useState<VaultConfig | null>(null);
  const [vaultPathInput, setVaultPathInput] = useState<string>("");
  const [autoGitCommit, setAutoGitCommit] = useState<boolean>(true);
  const [savingVault, setSavingVault] = useState<boolean>(false);

  const [remoteInfo, setRemoteInfo] = useState<RemoteInfo | null>(null);
  const [rotatingPin, setRotatingPin] = useState<boolean>(false);

  const [keychainAvailable] = useState<boolean>(() => isTauriRuntime());
  const [hasSavedKey, setHasSavedKey] = useState<boolean>(false);
  const [keychainInput, setKeychainInput] = useState<string>("");
  const [keychainBusy, setKeychainBusy] = useState<boolean>(false);

  const [feedbackError, setFeedbackError] = useState<string | null>(null);
  const [feedbackInfo, setFeedbackInfo] = useState<string | null>(null);

  const refreshKeychainStatus = useCallback(
    async (provider: ByokProvider) => {
      if (!keychainAvailable || provider === "ollama") {
        setHasSavedKey(false);
        return;
      }
      try {
        const existing = await getSecret(byokSecretKey(provider));
        setHasSavedKey(Boolean(existing && existing.length > 0));
      } catch {
        setHasSavedKey(false);
      }
    },
    [keychainAvailable],
  );

  useEffect(() => {
    void refreshKeychainStatus(byokSettings.provider);
  }, [byokSettings.provider, refreshKeychainStatus]);

  const loadSettingsData = useCallback(async () => {
    if (!engineUrl || !connected) return;
    setFeedbackError(null);
    try {
      const [vaultRes, remoteRes] = await Promise.all([
        fetch(`${engineUrl}/api/vault/config`, { cache: "no-store" }),
        fetch(`${engineUrl}/api/remote/info`, { cache: "no-store" }),
      ]);
      if (vaultRes.ok) {
        const vData = (await vaultRes.json()) as VaultConfig;
        setVaultConfig(vData);
        setVaultPathInput(vData.vault_path);
        setAutoGitCommit(vData.auto_git_commit);
      }
      if (remoteRes.ok) {
        const rData = (await remoteRes.json()) as RemoteInfo;
        setRemoteInfo(rData);
      }
    } catch (err) {
      setFeedbackError(
        err instanceof Error ? err.message : "Ayarlar yüklenemedi.",
      );
    }
  }, [engineUrl, connected]);

  useEffect(() => {
    void loadSettingsData();
  }, [loadSettingsData]);

  const handleSaveVault = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!engineUrl || !vaultPathInput.trim()) return;
    setSavingVault(true);
    setFeedbackError(null);
    setFeedbackInfo(null);
    try {
      const res = await fetch(`${engineUrl}/api/vault/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          vault_path: vaultPathInput.trim(),
          auto_git_commit: autoGitCommit,
        }),
      });
      if (!res.ok) {
        throw new Error(await readErrorMessage(res));
      }
      const updated = (await res.json()) as VaultConfig;
      setVaultConfig(updated);
      setVaultPathInput(updated.vault_path);
      setAutoGitCommit(updated.auto_git_commit);
      setFeedbackInfo("3 bölgeli Vault yapılandırması kaydedildi.");
    } catch (err) {
      setFeedbackError(
        err instanceof Error ? err.message : "Vault yapılandırması kaydedilemedi.",
      );
    } finally {
      setSavingVault(false);
    }
  };

  const handleRotatePin = async () => {
    if (!engineUrl) return;
    setRotatingPin(true);
    setFeedbackError(null);
    setFeedbackInfo(null);
    try {
      const res = await fetch(`${engineUrl}/api/remote/rotate-pin`, {
        method: "POST",
      });
      if (!res.ok) {
        throw new Error(await readErrorMessage(res));
      }
      const updated = (await res.json()) as RemoteInfo;
      setRemoteInfo(updated);
      setFeedbackInfo("Yeni 6 haneli LAN PIN üretildi. Eski PIN geçersiz kılındı.");
    } catch (err) {
      setFeedbackError(
        err instanceof Error ? err.message : "PIN yenilenemedi.",
      );
    } finally {
      setRotatingPin(false);
    }
  };

  const copyText = async (value: string, label: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setFeedbackInfo(`${label} panoya kopyalandı.`);
    } catch {
      setFeedbackError(`${label} kopyalanamadı.`);
    }
  };

  const handleProviderChange = (provider: ByokProvider) => {
    const defaultModel =
      provider === "ollama"
        ? "llama3.1"
        : provider === "gemini"
          ? "gemini-2.5-flash"
          : "gpt-4o-mini";
    const defaultBaseUrl =
      provider === "ollama"
        ? "http://127.0.0.1:11434"
        : provider === "openai_compatible"
          ? "https://api.openai.com/v1"
          : "";
    setKeychainInput("");
    onChangeByokSettings({
      ...byokSettings,
      provider,
      model: defaultModel,
      baseUrl: defaultBaseUrl,
      apiKey: keychainAvailable ? "" : byokSettings.apiKey,
    });
  };

  const handleSaveSecretToKeychain = async () => {
    const trimmed = keychainInput.trim();
    if (!trimmed) {
      setFeedbackError("Kasaya kaydetmek için önce bir API anahtarı girin.");
      return;
    }
    setKeychainBusy(true);
    setFeedbackError(null);
    setFeedbackInfo(null);
    try {
      await saveSecret(byokSecretKey(byokSettings.provider), trimmed);
      setKeychainInput("");
      setHasSavedKey(true);
      onChangeByokSettings({ ...byokSettings, apiKey: "" });
      setFeedbackInfo(
        "API anahtarı işletim sistemi kasasına (OS Keychain) şifreli olarak kaydedildi.",
      );
    } catch (err) {
      setFeedbackError(
        err instanceof Error ? err.message : "API anahtarı kasaya kaydedilemedi.",
      );
    } finally {
      setKeychainBusy(false);
    }
  };

  const handleDeleteSecretFromKeychain = async () => {
    setKeychainBusy(true);
    setFeedbackError(null);
    setFeedbackInfo(null);
    try {
      await deleteSecret(byokSecretKey(byokSettings.provider));
      setKeychainInput("");
      setHasSavedKey(false);
      onChangeByokSettings({ ...byokSettings, apiKey: "" });
      setFeedbackInfo("Kayıtlı API anahtarı işletim sistemi kasasından silindi.");
    } catch (err) {
      setFeedbackError(
        err instanceof Error ? err.message : "API anahtarı kasadan silinemedi.",
      );
    } finally {
      setKeychainBusy(false);
    }
  };

  return (
    <main className="content">
      {feedbackError && (
        <section className="banner banner-error">
          <strong>Hata:</strong> {feedbackError}
        </section>
      )}
      {feedbackInfo && (
        <section className="banner banner-info">
          <strong>Bilgi:</strong> {feedbackInfo}
        </section>
      )}

      <div className="two-col-grid">
        {/* 3 Bölgeli Vault Ayarları */}
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2>3 Bölgeli Vault Ayarları</h2>
              <p className="muted" style={{ margin: "4px 0 0" }}>
                Obsidian / yerel bilgi tabanı yolu (<code>01_Inbox</code>,{" "}
                <code>02_Staging</code>, <code>03_Approved</code>)
              </p>
            </div>
            <span className="badge badge-ok">Aktif</span>
          </div>

          <form className="form-grid" onSubmit={(e) => void handleSaveVault(e)}>
            <label className="field">
              <span>Vault Kök Dizini</span>
              <input
                type="text"
                value={vaultPathInput}
                onChange={(e) => setVaultPathInput(e.target.value)}
                placeholder="C:\Users\...\Vault"
                required
              />
            </label>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={autoGitCommit}
                onChange={(e) => setAutoGitCommit(e.target.checked)}
              />
              <span>03_Approved terfisi sonrası otomatik yerel Git commit yap</span>
            </label>

            {vaultConfig && (
              <p className="card-detail">
                Bölgeler: {vaultConfig.zones.join(" → ")}
              </p>
            )}

            <div className="btn-group">
              <button
                type="submit"
                className="btn-primary"
                disabled={!connected || savingVault}
              >
                {savingVault ? "Kaydediliyor..." : "Vault Ayarlarını Kaydet"}
              </button>
            </div>
          </form>
        </section>

        {/* Mobil LAN Kumanda Kartı */}
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2>Mobil LAN Kumanda (PWA)</h2>
              <p className="muted" style={{ margin: "4px 0 0" }}>
                Aynı Wi-Fi ağındaki telefondan kayıt kontrolü, canlı yer imi ve ses gönderimi.
              </p>
            </div>
            <span className="badge badge-info">PIN Korumalı</span>
          </div>

          {!remoteInfo ? (
            <div className="empty-state">LAN bağlantı bilgisi bekleniyor...</div>
          ) : (
            <div className="form-grid">
              <div className="remote-url-box">
                <span className="hw-label">Mobil Tarayıcı Adresi (LAN URL)</span>
                <div className="remote-url-row">
                  <code className="remote-url-text">{remoteInfo.remote_url}</code>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => void copyText(remoteInfo.remote_url, "LAN URL")}
                  >
                    Kopyala
                  </button>
                </div>
              </div>

              <div className="remote-pin-box">
                <div>
                  <span className="hw-label">6 Haneli Oturum PIN'i</span>
                  <div className="remote-pin-code">{remoteInfo.remote_pin}</div>
                </div>
                <div className="btn-group">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => void copyText(remoteInfo.remote_pin, "PIN")}
                  >
                    PIN Kopyala
                  </button>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={rotatingPin}
                    onClick={() => void handleRotatePin()}
                  >
                    {rotatingPin ? "Yenileniyor..." : "PIN Yenile"}
                  </button>
                </div>
              </div>

              <p className="card-detail">
                Yerel IP: <strong>{remoteInfo.lan_ip}</strong> · Port:{" "}
                <strong>{remoteInfo.port}</strong> · Telefondan yukarıdaki adresi açıp 6 haneli
                PIN'i girin.
              </p>
            </div>
          )}
        </section>
      </div>

      {/* BYOK / Yerel LLM Ayarları */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2>BYOK / Yerel LLM Ayarları (Opsiyonel)</h2>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Harici MCP istemcisi yerine doğrudan tek tıkla iki geçişli analiz çalıştırmak için
              kullanılır.{" "}
              {keychainAvailable
                ? "API anahtarı Windows Credential Manager (OS Keychain) içinde şifreli saklanır; asla düz metin dosyaya veya tarayıcı deposuna yazılmaz."
                : "Tarayıcı önizleme modunda API anahtarı yalnızca bu oturumun belleğinde tutulur; diske veya localStorage'a yazılmaz."}
            </p>
          </div>
          {keychainAvailable ? (
            <span className={`badge ${hasSavedKey ? "badge-ok" : "badge-info"}`}>
              {byokSettings.provider === "ollama"
                ? "Anahtar Gerekmez"
                : hasSavedKey
                  ? "Kayıtlı Anahtar Var"
                  : "OS Keychain Hazır"}
            </span>
          ) : (
            <span className="badge badge-muted">Bellek İçi Anahtar</span>
          )}
        </div>

        <div className="byok-grid">
          <label className="field">
            <span>Sağlayıcı (Provider)</span>
            <select
              value={byokSettings.provider}
              onChange={(e) => handleProviderChange(e.target.value as ByokProvider)}
            >
              <option value="ollama">Yerel Ollama (Anahtar Gerekmez)</option>
              <option value="openai_compatible">OpenAI Uyumlu API</option>
              <option value="gemini">Google Gemini API</option>
            </select>
          </label>

          <label className="field">
            <span>Model Adı</span>
            <input
              type="text"
              value={byokSettings.model}
              onChange={(e) =>
                onChangeByokSettings({ ...byokSettings, model: e.target.value })
              }
              placeholder="llama3.1 / gpt-4o-mini / gemini-2.5-flash"
            />
          </label>

          <label className="field">
            <span>Uç Nokta Adresi (Base URL)</span>
            <input
              type="text"
              value={byokSettings.baseUrl}
              onChange={(e) =>
                onChangeByokSettings({ ...byokSettings, baseUrl: e.target.value })
              }
              placeholder="http://127.0.0.1:11434"
            />
          </label>

          <label className="field">
            <span>
              {keychainAvailable
                ? "API Anahtarı (OS Keychain)"
                : "API Anahtarı (Yalnızca Oturum Belleği)"}
            </span>
            {keychainAvailable ? (
              <input
                type="password"
                autoComplete="off"
                disabled={byokSettings.provider === "ollama" || keychainBusy}
                value={keychainInput}
                onChange={(e) => setKeychainInput(e.target.value)}
                placeholder={
                  byokSettings.provider === "ollama"
                    ? "Yerel Ollama için anahtar gerekmez"
                    : hasSavedKey
                      ? "Kasada kayıtlı anahtar var (değiştirmek için yenisini girin)"
                      : "sk-... veya API anahtarınız"
                }
              />
            ) : (
              <input
                type="password"
                autoComplete="off"
                value={byokSettings.apiKey}
                onChange={(e) =>
                  onChangeByokSettings({ ...byokSettings, apiKey: e.target.value })
                }
                placeholder={
                  byokSettings.provider === "ollama"
                    ? "Yerel Ollama için boş bırakın"
                    : "sk-... veya API anahtarınız"
                }
              />
            )}
          </label>
        </div>

        {keychainAvailable && byokSettings.provider !== "ollama" && (
          <div className="btn-group" style={{ marginTop: 12 }}>
            <button
              type="button"
              className="btn-primary"
              disabled={keychainBusy || !keychainInput.trim()}
              onClick={() => void handleSaveSecretToKeychain()}
            >
              {keychainBusy ? "İşleniyor..." : "Kasaya Kaydet"}
            </button>
            <button
              type="button"
              className="btn-secondary"
              disabled={keychainBusy || !hasSavedKey}
              onClick={() => void handleDeleteSecretFromKeychain()}
            >
              Kasadan Sil
            </button>
          </div>
        )}
      </section>
    </main>
  );
}
