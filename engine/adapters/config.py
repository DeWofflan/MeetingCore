"""Local workspace configuration store for the 3-zone vault path."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from engine.adapters.obsidian_git import ObsidianGitAdapter


class VaultConfig(BaseModel):
    """Persisted configuration for the local 3-zone knowledge vault."""

    vault_path: str
    auto_git_commit: bool = True
    zones: list[str] = Field(
        default_factory=lambda: ["01_Inbox", "02_Staging", "03_Approved"]
    )


class VaultConfigStore:
    """Reads and writes vault configuration in workspace_data/config.json."""

    def __init__(self, workspace_dir: Path | str) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.config_path = self.workspace_dir / "config.json"
        self.default_vault_dir = self.workspace_dir / "vault"

    def load(self) -> VaultConfig:
        """Load vault config or initialize default workspace_data/vault/."""
        raw: dict = {}
        if self.config_path.exists():
            try:
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw = loaded
            except (OSError, json.JSONDecodeError):
                raw = {}

        vault_path_str = str(raw.get("vault_path") or self.default_vault_dir)
        auto_git_commit = bool(raw.get("auto_git_commit", True))
        vault_path = Path(vault_path_str).expanduser().resolve()

        # Ensure default/configured vault zones exist
        ObsidianGitAdapter(vault_path, auto_init_zones=True)

        return VaultConfig(
            vault_path=str(vault_path),
            auto_git_commit=auto_git_commit,
        )

    def save(
        self,
        *,
        vault_path: str | Path,
        auto_git_commit: bool = True,
    ) -> VaultConfig:
        """Persist updated vault settings to workspace_data/config.json."""
        resolved = Path(vault_path).expanduser().resolve()
        ObsidianGitAdapter(resolved, auto_init_zones=True)

        existing: dict = {}
        if self.config_path.exists():
            try:
                loaded = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, json.JSONDecodeError):
                existing = {}

        existing["vault_path"] = str(resolved)
        existing["auto_git_commit"] = bool(auto_git_commit)

        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(existing, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return VaultConfig(
            vault_path=str(resolved),
            auto_git_commit=bool(auto_git_commit),
        )

    def get_adapter(self) -> ObsidianGitAdapter:
        """Instantiate an ObsidianGitAdapter for the configured vault path."""
        cfg = self.load()
        return ObsidianGitAdapter(cfg.vault_path, auto_init_zones=True)
