import { invoke } from "@tauri-apps/api/core";
import type { ByokProvider } from "./types";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function byokSecretKey(provider: ByokProvider): string {
  return `byok_api_key_${provider}`;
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
