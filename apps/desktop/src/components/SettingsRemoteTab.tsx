import { useCallback, useEffect, useState } from "react";
import {
  byokSecretKey,
  deleteSecret,
  getSecret,
  isTauriRuntime,
  saveSecret,
  sttSecretKey,
  syncAllKeychainSecretsToEngine,
} from "../keychain";
import type {
  ByokProvider,
  ByokSettings,
  SttProvider,
  SttSettings,
  ToastTone,
  VaultConfig,
} from "../types";

interface SettingsRemoteTabProps {
  engineUrl: string;
  connected: boolean;
  byokSettings: ByokSettings;
  onChangeByokSettings: (next: ByokSettings) => void;
  onNotify: (text: string, tone?: ToastTone) => void;
  onSettingsChanged?: () => void;
}

type SettingsSubTab = "stt" | "llm" | "vault";

const STT_PRESETS: Record<SttProvider, { label: string; model: string; baseUrl: string }> = {
  groq: {
    label: "Groq Whisper (Hızlı & Ücretsiz Katman)",
    model: "whisper-large-v3-turbo",
    baseUrl: "https://api.groq.com/openai/v1/audio/transcriptions",
  },
  cloudflare: {
    label: "Cloudflare Workers AI",
    model: "@cf/openai/whisper",
    baseUrl: "",
  },
  gemini: {
    label: "Google AI Studio (Gemini)",
    model: "gemini-3.8-flash",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta",
  },
  openai_compatible: {
    label: "OpenAI Uyumlu Özel Uç Nokta",
    model: "whisper-1",
    baseUrl: "https://api.openai.com/v1/audio/transcriptions",
  },
};

const LLM_PRESETS: Record<ByokProvider, { label: string; model: string; baseUrl: string }> = {
  groq: {
    label: "Groq LLM",
    model: "llama-3.3-70b-versatile",
    baseUrl: "https://api.groq.com/openai/v1",
  },
  gemini: {
    label: "Google AI Studio (Gemini)",
    model: "gemini-3.8-flash",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta",
  },
  nvidia_nim: {
    label: "NVIDIA NIM",
    model: "meta/llama-3.3-70b-instruct",
    baseUrl: "https://integrate.api.nvidia.com/v1",
  },
  openai_compatible: {
    label: "OpenAI Uyumlu API",
    model: "gpt-4o-mini",
    baseUrl: "https://api.openai.com/v1",
  },
  ollama: {
    label: "Yerel Ollama (Anahtar Gerekmez)",
    model: "llama3.1",
    baseUrl: "http://127.0.0.1:11434",
  },
};

async function readErrorMessage(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: string };
    if (data.detail) return data.detail;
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
  onNotify,
  onSettingsChanged,
}: SettingsRemoteTabProps) {
  const [subTab, setSubTab] = useState<SettingsSubTab>("stt");
  const [keychainAvailable] = useState<boolean>(() => isTauriRuntime());

  // STT Settings state
  const [stt, setStt] = useState<SttSettings>({
    mode: "local",
    provider: "groq",
    model: "whisper-large-v3-turbo",
    base_url: null,
    account_id: null,
    language: "tr",
    vocabulary_prompt: "",
    fallback_to_local: true,
    room_acoustics_mode: true,
    has_runtime_key: false,
  });
  const [sttKeyInput, setSttKeyInput] = useState<string>("");
  const [hasSavedSttKey, setHasSavedSttKey] = useState<boolean>(false);
  const [savingStt, setSavingStt] = useState<boolean>(false);

  // LLM Keychain state
  const [llmKeyInput, setLlmKeyInput] = useState<string>("");
  const [hasSavedLlmKey, setHasSavedLlmKey] = useState<boolean>(false);
  const [keychainBusy, setKeychainBusy] = useState<boolean>(false);

  // Vault state
  const [vaultConfig, setVaultConfig] = useState<VaultConfig | null>(null);
  const [vaultPathInput, setVaultPathInput] = useState<string>("");
  const [autoGitCommit, setAutoGitCommit] = useState<boolean>(true);
  const [savingVault, setSavingVault] = useState<boolean>(false);

  const loadSettings = useCallback(async () => {
    if (!engineUrl || !connected) return;
    try {
      const [sttRes, vaultRes] = await Promise.all([
        fetch(`${engineUrl}/api/settings/stt`, { cache: "no-store" }),
        fetch(`${engineUrl}/api/vault/config`, { cache: "no-store" }),
      ]);
      if (sttRes.ok) {
        const sData = (await sttRes.json()) as SttSettings;
        setStt(sData);
        if (sData.has_runtime_key) setHasSavedSttKey(true);
      }
      if (vaultRes.ok) {
        const vData = (await vaultRes.json()) as VaultConfig;
        setVaultConfig(vData);
        setVaultPathInput(vData.vault_path);
        setAutoGitCommit(vData.auto_git_commit);
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Ayarlar yüklenemedi.", "error");
    }
  }, [engineUrl, connected, onNotify]);

  useEffect(() => {
    void loadSettings();
  }, [loadSettings]);

  const refreshSttKeyStatus = useCallback(
    async (provider: SttProvider) => {
      if (!keychainAvailable) return;
      try {
        const existing = await getSecret(sttSecretKey(provider));
        setHasSavedSttKey(Boolean(existing && existing.trim().length > 0));
      } catch {
        setHasSavedSttKey(false);
      }
    },
    [keychainAvailable],
  );

  const refreshLlmKeyStatus = useCallback(
    async (provider: ByokProvider) => {
      if (!keychainAvailable || provider === "ollama") {
        setHasSavedLlmKey(false);
        return;
      }
      try {
        const existing = await getSecret(byokSecretKey(provider));
        setHasSavedLlmKey(Boolean(existing && existing.trim().length > 0));
      } catch {
        setHasSavedLlmKey(false);
      }
    },
    [keychainAvailable],
  );

  useEffect(() => {
    void refreshSttKeyStatus(stt.provider);
  }, [stt.provider, refreshSttKeyStatus]);

  useEffect(() => {
    void refreshLlmKeyStatus(byokSettings.provider);
  }, [byokSettings.provider, refreshLlmKeyStatus]);

  const handleSaveSttSettings = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!engineUrl) return;
    setSavingStt(true);
    try {
      let nextMode = stt.mode;
      const trimmedKey = sttKeyInput.trim();
      if (trimmedKey) {
        if (keychainAvailable) {
          await saveSecret(sttSecretKey(stt.provider), trimmedKey);
        }
        await fetch(`${engineUrl}/api/settings/runtime-secrets`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ stt_keys: { [stt.provider]: trimmedKey } }),
        });
        setSttKeyInput("");
        setHasSavedSttKey(true);
        nextMode = "remote_api";
      }

      const res = await fetch(`${engineUrl}/api/settings/stt`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: nextMode,
          provider: stt.provider,
          model: stt.model.trim() || STT_PRESETS[stt.provider].model,
          base_url: stt.base_url?.trim() || null,
          account_id: stt.account_id?.trim() || null,
          language: stt.language.trim() || "tr",
          vocabulary_prompt: stt.vocabulary_prompt,
          fallback_to_local: stt.fallback_to_local,
          room_acoustics_mode: stt.room_acoustics_mode ?? true,
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const saved = (await res.json()) as SttSettings;
      setStt(saved);
      onSettingsChanged?.();
      onNotify("Ses & STT ayarları kaydedildi.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "STT ayarları kaydedilemedi.", "error");
    } finally {
      setSavingStt(false);
    }
  };

  const handleDeleteSttKey = async () => {
    setKeychainBusy(true);
    try {
      if (keychainAvailable) {
        await deleteSecret(sttSecretKey(stt.provider));
      }
      await fetch(`${engineUrl}/api/settings/runtime-secrets`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ stt_keys: { [stt.provider]: null } }),
      });
      setHasSavedSttKey(false);
      setSttKeyInput("");
      onSettingsChanged?.();
      onNotify("Bulut STT anahtarı silindi.", "info");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Anahtar silinemedi.", "error");
    } finally {
      setKeychainBusy(false);
    }
  };

  const handleLlmProviderChange = (provider: ByokProvider) => {
    const preset = LLM_PRESETS[provider];
    setLlmKeyInput("");
    onChangeByokSettings({
      ...byokSettings,
      provider,
      model: preset.model,
      baseUrl: preset.baseUrl,
      apiKey: keychainAvailable ? "" : byokSettings.apiKey,
    });
  };

  const handleSaveLlmKey = async () => {
    const trimmed = llmKeyInput.trim();
    if (!trimmed) {
      onNotify("Kaydetmek için önce bir API anahtarı girin.", "error");
      return;
    }
    setKeychainBusy(true);
    try {
      if (keychainAvailable) {
        await saveSecret(byokSecretKey(byokSettings.provider), trimmed);
      }
      if (engineUrl) {
        await fetch(`${engineUrl}/api/settings/runtime-secrets`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ llm_keys: { [byokSettings.provider]: trimmed } }),
        });
      }
      setLlmKeyInput("");
      setHasSavedLlmKey(true);
      onChangeByokSettings({ ...byokSettings, apiKey: "" });
      if (engineUrl && keychainAvailable) {
        await syncAllKeychainSecretsToEngine(engineUrl);
      }
      onNotify("LLM anahtarı güvenle kaydedildi.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Anahtar kaydedilemedi.", "error");
    } finally {
      setKeychainBusy(false);
    }
  };

  const handleDeleteLlmKey = async () => {
    setKeychainBusy(true);
    try {
      if (keychainAvailable) {
        await deleteSecret(byokSecretKey(byokSettings.provider));
      }
      if (engineUrl) {
        await fetch(`${engineUrl}/api/settings/runtime-secrets`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ llm_keys: { [byokSettings.provider]: null } }),
        });
      }
      setHasSavedLlmKey(false);
      setLlmKeyInput("");
      onChangeByokSettings({ ...byokSettings, apiKey: "" });
      onNotify("LLM anahtarı silindi.", "info");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Anahtar silinemedi.", "error");
    } finally {
      setKeychainBusy(false);
    }
  };

  const handleSaveVault = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!engineUrl || !vaultPathInput.trim()) return;
    setSavingVault(true);
    try {
      const res = await fetch(`${engineUrl}/api/vault/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          vault_path: vaultPathInput.trim(),
          auto_git_commit: autoGitCommit,
        }),
      });
      if (!res.ok) throw new Error(await readErrorMessage(res));
      const updated = (await res.json()) as VaultConfig;
      setVaultConfig(updated);
      setVaultPathInput(updated.vault_path);
      setAutoGitCommit(updated.auto_git_commit);
      onNotify("Bilgi tabanı ayarları kaydedildi.", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Bilgi tabanı kaydedilemedi.", "error");
    } finally {
      setSavingVault(false);
    }
  };

  return (
    <div className="stage-container">
      <h1 className="editorial-heading">Ayarlar</h1>
      <p className="editorial-subheading">
        Ses döküm motoru, bağlamsal onarım/analiz dil modeli ve bilgi tabanı yapılandırması.
      </p>

      <nav className="subtab-bar" style={{ marginTop: 22 }} aria-label="Ayar sekmeleri">
        <button
          type="button"
          className={`subtab-btn ${subTab === "stt" ? "subtab-btn-active" : ""}`}
          onClick={() => setSubTab("stt")}
        >
          Ses &amp; STT
        </button>
        <button
          type="button"
          className={`subtab-btn ${subTab === "llm" ? "subtab-btn-active" : ""}`}
          onClick={() => setSubTab("llm")}
        >
          Analiz &amp; LLM
        </button>
        <button
          type="button"
          className={`subtab-btn ${subTab === "vault" ? "subtab-btn-active" : ""}`}
          onClick={() => setSubTab("vault")}
        >
          Bilgi Tabanı (Vault &amp; Git)
        </button>
      </nav>

      {/* Sub-tab 1: Ses & STT */}
      {subTab === "stt" && (
        <form className="form-stack" onSubmit={(e) => void handleSaveSttSettings(e)}>
          <div className="field-group">
            <label className="field-label">Döküm Modu</label>
            <div className="segmented-toggle" style={{ alignSelf: "flex-start" }}>
              <button
                type="button"
                className={stt.mode === "local" ? "active" : ""}
                onClick={() => setStt({ ...stt, mode: "local" })}
              >
                Yerel Motor
              </button>
              <button
                type="button"
                className={stt.mode === "remote_api" ? "active" : ""}
                onClick={() => setStt({ ...stt, mode: "remote_api" })}
              >
                Hibrit Bulut STT
              </button>
            </div>
          </div>

          {stt.mode === "remote_api" && (
            <>
              <div className="field-group">
                <label className="field-label">Bulut Sağlayıcı</label>
                <select
                  className="studio-select"
                  value={stt.provider}
                  onChange={(e) => {
                    const nextProv = e.target.value as SttProvider;
                    setSttKeyInput("");
                    setStt({
                      ...stt,
                      provider: nextProv,
                      model: STT_PRESETS[nextProv].model,
                      base_url:
                        nextProv === "openai_compatible"
                          ? STT_PRESETS[nextProv].baseUrl
                          : null,
                    });
                  }}
                >
                  {(Object.keys(STT_PRESETS) as SttProvider[]).map((prov) => (
                    <option key={prov} value={prov}>
                      {STT_PRESETS[prov].label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-group">
                <label className="field-label">Model</label>
                <input
                  type="text"
                  className="studio-input"
                  value={stt.model}
                  onChange={(e) => setStt({ ...stt, model: e.target.value })}
                  placeholder={STT_PRESETS[stt.provider].model}
                />
              </div>

              {stt.provider === "cloudflare" && (
                <div className="field-group">
                  <label className="field-label">Cloudflare Account ID</label>
                  <input
                    type="text"
                    className="studio-input"
                    value={stt.account_id ?? ""}
                    onChange={(e) => setStt({ ...stt, account_id: e.target.value })}
                    placeholder="32 karakterlik hesap kimliği"
                  />
                </div>
              )}

              {stt.provider === "openai_compatible" && (
                <div className="field-group">
                  <label className="field-label">Özel Uç Nokta Adresi (Base URL)</label>
                  <input
                    type="text"
                    className="studio-input"
                    value={stt.base_url ?? ""}
                    onChange={(e) => setStt({ ...stt, base_url: e.target.value })}
                    placeholder="https://api.openai.com/v1/audio/transcriptions"
                  />
                </div>
              )}

              <div className="field-group">
                <label className="field-label">
                  API Anahtarı{" "}
                  <span style={{ color: hasSavedSttKey ? "var(--accent-sage)" : "var(--ink-faint)" }}>
                    ({hasSavedSttKey ? "Kasada kayıtlı" : "Kayıtlı değil"})
                  </span>
                </label>
                <input
                  type="password"
                  autoComplete="off"
                  className="studio-input"
                  value={sttKeyInput}
                  onChange={(e) => setSttKeyInput(e.target.value)}
                  placeholder={
                    hasSavedSttKey
                      ? "Değiştirmek için yeni anahtar girin (asla diske düz metin yazılmaz)"
                      : "gsk_... veya sağlayıcı API anahtarınız"
                  }
                />
              </div>

              <label className="checkbox-line">
                <input
                  type="checkbox"
                  checked={stt.fallback_to_local}
                  onChange={(e) => setStt({ ...stt, fallback_to_local: e.target.checked })}
                />
                <span>Ağ veya kota hatasında otomatik yerel motora düş</span>
              </label>
            </>
          )}

          <div className="field-group">
            <label className="checkbox-line">
              <input
                type="checkbox"
                checked={stt.room_acoustics_mode ?? true}
                onChange={(e) => setStt({ ...stt, room_acoustics_mode: e.target.checked })}
              />
              <span>Oda Modu (Uzak/Çoklu Mikrofon)</span>
            </label>
            <span style={{ fontSize: 12, color: "var(--ink-faint)" }}>
              Yankılı veya uzak oda mikrofonlarında aynı konuşmacının birden fazla kişiye
              bölünmesini önler.
            </span>
          </div>

          <div className="field-group">
            <label className="field-label">Özel Terim Sözlüğü (Virgülle ayrılmış)</label>
            <textarea
              className="studio-textarea"
              value={stt.vocabulary_prompt}
              onChange={(e) => setStt({ ...stt, vocabulary_prompt: e.target.value })}
              placeholder="Örn. MeetingCore, Sprint, Q3 Bütçe, Deniz, Zeynep, FastAPI..."
            />
            <span style={{ fontSize: 12, color: "var(--ink-faint)" }}>
              Hem bulut STT hem yerel Whisper başlangıç ipucu hem de bağlamsal onarım için
              kullanılır.
            </span>
          </div>

          <div className="btn-row">
            <button type="submit" className="btn-primary" disabled={!connected || savingStt}>
              {savingStt ? "Kaydediliyor..." : "Ses & STT Ayarlarını Kaydet"}
            </button>
            {stt.mode === "remote_api" && hasSavedSttKey && (
              <button
                type="button"
                className="btn-ghost"
                disabled={keychainBusy}
                onClick={() => void handleDeleteSttKey()}
              >
                Kayıtlı Anahtarı Sil
              </button>
            )}
          </div>
        </form>
      )}

      {/* Sub-tab 2: Analiz & LLM */}
      {subTab === "llm" && (
        <div className="form-stack">
          <div className="field-group">
            <label className="field-label">Dil Modeli Sağlayıcısı</label>
            <select
              className="studio-select"
              value={byokSettings.provider}
              onChange={(e) => handleLlmProviderChange(e.target.value as ByokProvider)}
            >
              {(Object.keys(LLM_PRESETS) as ByokProvider[]).map((prov) => (
                <option key={prov} value={prov}>
                  {LLM_PRESETS[prov].label}
                </option>
              ))}
            </select>
          </div>

          <div className="field-group">
            <label className="field-label">Model Adı</label>
            <input
              type="text"
              className="studio-input"
              value={byokSettings.model}
              onChange={(e) =>
                onChangeByokSettings({ ...byokSettings, model: e.target.value })
              }
              placeholder={LLM_PRESETS[byokSettings.provider].model}
            />
            {byokSettings.provider === "gemini" && (
              <div className="btn-row" style={{ marginTop: 4 }}>
                <button
                  type="button"
                  className="bookmark-pill"
                  onClick={() =>
                    onChangeByokSettings({ ...byokSettings, model: "gemini-3.8-flash" })
                  }
                >
                  gemini-3.8-flash
                </button>
                <button
                  type="button"
                  className="bookmark-pill"
                  onClick={() =>
                    onChangeByokSettings({ ...byokSettings, model: "gemini-3.5-flash-lite" })
                  }
                >
                  gemini-3.5-flash-lite
                </button>
              </div>
            )}
          </div>

          <div className="field-group">
            <label className="field-label">Uç Nokta Adresi (Base URL)</label>
            <input
              type="text"
              className="studio-input"
              value={byokSettings.baseUrl}
              onChange={(e) =>
                onChangeByokSettings({ ...byokSettings, baseUrl: e.target.value })
              }
              placeholder={LLM_PRESETS[byokSettings.provider].baseUrl}
            />
          </div>

          {byokSettings.provider !== "ollama" && (
            <div className="field-group">
              <label className="field-label">
                API Anahtarı{" "}
                <span
                  style={{
                    color: hasSavedLlmKey ? "var(--accent-sage)" : "var(--ink-faint)",
                  }}
                >
                  (
                  {keychainAvailable
                    ? hasSavedLlmKey
                      ? "OS Keychain kasasında kayıtlı"
                      : "Kayıtlı değil"
                    : "Yalnızca oturum belleğinde"}
                  )
                </span>
              </label>
              <input
                type="password"
                autoComplete="off"
                className="studio-input"
                value={keychainAvailable ? llmKeyInput : byokSettings.apiKey}
                onChange={(e) => {
                  if (keychainAvailable) {
                    setLlmKeyInput(e.target.value);
                  } else {
                    onChangeByokSettings({ ...byokSettings, apiKey: e.target.value });
                  }
                }}
                placeholder={
                  hasSavedLlmKey
                    ? "Değiştirmek için yeni anahtar girin"
                    : "API anahtarınızı girin"
                }
              />

              {keychainAvailable && (
                <div className="btn-row" style={{ marginTop: 6 }}>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={keychainBusy || !llmKeyInput.trim()}
                    onClick={() => void handleSaveLlmKey()}
                  >
                    {keychainBusy ? "Kaydediliyor..." : "Kasaya Kaydet"}
                  </button>
                  {hasSavedLlmKey && (
                    <button
                      type="button"
                      className="btn-ghost"
                      disabled={keychainBusy}
                      onClick={() => void handleDeleteLlmKey()}
                    >
                      Kasadan Sil
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Sub-tab 3: Bilgi Tabanı (Vault & Git) */}
      {subTab === "vault" && (
        <form className="form-stack" onSubmit={(e) => void handleSaveVault(e)}>
          <div className="field-group">
            <label className="field-label">Bilgi Tabanı Kök Klasörü</label>
            <input
              type="text"
              className="studio-input"
              value={vaultPathInput}
              onChange={(e) => setVaultPathInput(e.target.value)}
              placeholder="C:\Users\...\Vault"
              required
            />
            {vaultConfig && (
              <span style={{ fontSize: 12, color: "var(--ink-faint)" }}>
                Bölgeler: {vaultConfig.zones.join(" → ")}
              </span>
            )}
          </div>

          <label className="checkbox-line">
            <input
              type="checkbox"
              checked={autoGitCommit}
              onChange={(e) => setAutoGitCommit(e.target.checked)}
            />
            <span>Onaylanan belgeleri yerel Git deposuna otomatik kaydet</span>
          </label>

          <div className="btn-row">
            <button type="submit" className="btn-primary" disabled={!connected || savingVault}>
              {savingVault ? "Kaydediliyor..." : "Bilgi Tabanı Ayarlarını Kaydet"}
            </button>
          </div>
        </form>
      )}
    </div>
  );
}
