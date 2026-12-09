import { invoke } from "@tauri-apps/api/core";
import type { ByokProvider, SttProvider } from "./types";

export const ALL_STT_PROVIDERS: SttProvider[] = [
  "groq",
  "cloudflare",
  "openai_compatible",
  "gemini",
];

export const ALL_BYOK_PROVIDERS: ByokProvider[] = [
  "groq",
  "gemini",
  "nvidia_nim",
  "openai_compatible",
];

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function byokSecretKey(provider: ByokProvider): string {
  return `byok_api_key_${provider}`;
}

export function sttSecretKey(provider: SttProvider): string {
  return `stt_api_key_${provider}`;
}

export async function saveSecret(key: string, value: string): Promise<void> {
  await invoke<void>("save_secret", { key, value });
}

export async function getSecret(key: string): Promise<string | null> {
  return invoke<string | null>("get_secret", { key });
}

export async function deleteSecret(key: string): Promise<void> {
  await invoke<void>("delete_secret", { key });
}

/**
 * Read all saved STT and LLM keys from OS Keychain and push them strictly into
 * the local Python engine's in-memory RuntimeSecretsStore.
 */
export async function syncAllKeychainSecretsToEngine(engineUrl: string): Promise<void> {
  if (!engineUrl || !isTauriRuntime()) {
    return;
  }

  const sttKeys: Record<string, string | null> = {};
  const llmKeys: Record<string, string | null> = {};

  await Promise.all([
    ...ALL_STT_PROVIDERS.map(async (provider) => {
      try {
        const val = await getSecret(sttSecretKey(provider));
        if (val && val.trim()) {
          sttKeys[provider] = val.trim();
        }
      } catch {
        // Ignore unavailable entry
      }
    }),
    ...ALL_BYOK_PROVIDERS.map(async (provider) => {
      try {
        const val = await getSecret(byokSecretKey(provider));
        if (val && val.trim()) {
          llmKeys[provider] = val.trim();
        }
      } catch {
        // Ignore unavailable entry
      }
    }),
  ]);

  if (Object.keys(sttKeys).length === 0 && Object.keys(llmKeys).length === 0) {
    return;
  }

  try {
    await fetch(`${engineUrl}/api/settings/runtime-secrets`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stt_keys: sttKeys, llm_keys: llmKeys }),
    });
  } catch {
    // Non-fatal if engine is still starting
  }
}
