"""Three-zone local Obsidian + Git adapter enforcing strict write boundaries."""

from __future__ import annotations

import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from engine.adapters.ports import (
    ArtifactSinkPort,
    ArtifactWriteResult,
    ContextDocument,
    ContextSourcePort,
    GitCommitEntry,
    PromotionResult,
    VaultZone,
    ZoneSecurityError,
)

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?", re.DOTALL)
_READABLE_EXTENSIONS = {".md", ".markdown", ".txt", ".json", ".yaml", ".yml"}


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter if present, returning (metadata, body)."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    try:
        parsed = yaml.safe_load(match.group(1))
        meta = parsed if isinstance(parsed, dict) else {}
    except yaml.YAMLError:
        meta = {}
    return meta, text[match.end() :]


def _mark_frontmatter_approved(text: str, approved_at: str) -> str:
    """Update status: draft to status: approved in YAML frontmatter when present."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return text
    try:
        parsed = yaml.safe_load(match.group(1))
        if not isinstance(parsed, dict):
            return text
        parsed["status"] = "approved"
        parsed["approved_at"] = approved_at
        dumped = yaml.safe_dump(parsed, allow_unicode=True, sort_keys=False).strip()
        body = text[match.end() :]
        return f"---\n{dumped}\n---\n{body}"
    except yaml.YAMLError:
        return text


class ObsidianGitAdapter(ContextSourcePort, ArtifactSinkPort):
    """Local Obsidian vault + optional Git adapter with strict three-zone isolation.

    Zones:
        - ``01_Inbox/``: Read-only input/discussion notes (writes forbidden).
        - ``02_Staging/``: The ONLY zone where automated analysis may write drafts.
        - ``03_Approved/``: Human-approved documentation (direct writes forbidden;
          populated exclusively via ``approve_and_promote``).
    """

    READABLE_ZONES: frozenset[str] = frozenset(
        {VaultZone.INBOX.value, VaultZone.APPROVED.value, VaultZone.STAGING.value}
    )
    WRITABLE_ZONES: frozenset[str] = frozenset({VaultZone.STAGING.value})

    def __init__(self, vault_root: Path | str, *, auto_init_zones: bool = True) -> None:
        self.vault_root = Path(vault_root).resolve()
        if auto_init_zones:
            self.ensure_zones()

    def ensure_zones(self) -> None:
        """Create the three zone directories if they do not yet exist."""
        self.vault_root.mkdir(parents=True, exist_ok=True)
        for zone in VaultZone:
            (self.vault_root / zone.value).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_zone(zone: str) -> VaultZone:
        try:
            return VaultZone(zone)
        except ValueError as exc:
            valid = ", ".join(z.value for z in VaultZone)
            raise ZoneSecurityError(
                f"Geçersiz vault bölgesi '{zone}'. Geçerli bölgeler: {valid}"
            ) from exc

    @staticmethod
    def _validate_relative_path(relative_path: str) -> Path:
        if not relative_path or "\x00" in relative_path:
            raise ZoneSecurityError("Boş veya geçersiz dosya yolu.")
        normalized = relative_path.replace("\\", "/")
        candidate = Path(normalized)
        if candidate.is_absolute() or normalized.startswith("/") or ":" in normalized:
            raise ZoneSecurityError(
                f"Mutlak yol veya sürücü harfi yasaktır: '{relative_path}'"
            )
        for part in candidate.parts:
            if part in {"..", "."} or part.strip() == "":
                raise ZoneSecurityError(
                    f"Path traversal ('..') veya geçersiz yol segmenti reddedildi: '{relative_path}'"
                )
        return candidate

    @staticmethod
    def _validate_job_id(job_id: str) -> str:
        cleaned = (job_id or "").strip()
        if (
            not cleaned
            or ".." in cleaned
            or "/" in cleaned
            or "\\" in cleaned
            or not _SAFE_SEGMENT_RE.match(cleaned)
        ):
            raise ZoneSecurityError(f"Geçersiz job_id formatı: '{job_id}'")
        return cleaned

    def _resolve_within_zone(self, zone: VaultZone, relative_path: str) -> Path:
        rel = self._validate_relative_path(relative_path)
        zone_root = (self.vault_root / zone.value).resolve()
        target = (zone_root / rel).resolve()
        try:
            target.relative_to(zone_root)
        except ValueError as exc:
            raise ZoneSecurityError(
                f"Hedef yol '{relative_path}' izin verilen '{zone.value}' bölgesi dışına çıkıyor."
            ) from exc
        return target

    # --- Guarded generic write entry point (blocks 01_Inbox & 03_Approved) ---

    def write_to_zone(
        self,
        zone: str,
        relative_path: str,
        content: str,
    ) -> ArtifactWriteResult:
        """Write to a zone only if it is 02_Staging; blocks 01_Inbox and 03_Approved."""
        validated_zone = self._validate_zone(zone)
        if validated_zone.value not in self.WRITABLE_ZONES:
            raise ZoneSecurityError(
                f"'{validated_zone.value}' bölgesine doğrudan yazma yasaktır. "
                f"Ajan ve analiz çıktıları yalnızca '{VaultZone.STAGING.value}' bölgesine yazılabilir."
            )
        target = self._resolve_within_zone(validated_zone, relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = content.encode("utf-8")
        target.write_bytes(encoded)
        rel_posix = target.relative_to(self.vault_root / validated_zone.value).as_posix()
        return ArtifactWriteResult(
            zone=validated_zone.value,
            relative_path=rel_posix,
            full_path=str(target),
            bytes_written=len(encoded),
        )

    # --- ContextSourcePort implementation ---

    def list_documents(self, zone: str = VaultZone.APPROVED.value) -> list[str]:
        validated_zone = self._validate_zone(zone)
        zone_root = (self.vault_root / validated_zone.value).resolve()
        if not zone_root.exists():
            return []
        paths: list[str] = []
        for path in sorted(zone_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in _READABLE_EXTENSIONS:
                paths.append(path.relative_to(zone_root).as_posix())
        return paths

    def read_context(
        self,
        zone: str = VaultZone.APPROVED.value,
        query: str | None = None,
        max_items: int = 20,
    ) -> list[ContextDocument]:
        validated_zone = self._validate_zone(zone)
        zone_root = (self.vault_root / validated_zone.value).resolve()
        if not zone_root.exists():
            return []

        query_lower = query.strip().lower() if query and query.strip() else None
        docs: list[ContextDocument] = []

        for rel_path in self.list_documents(zone=validated_zone.value):
            full_path = self._resolve_within_zone(validated_zone, rel_path)
            try:
                raw_text = full_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            if query_lower is not None:
                if query_lower not in raw_text.lower() and query_lower not in rel_path.lower():
                    continue

            frontmatter, _ = _parse_frontmatter(raw_text)
            title = str(frontmatter.get("title") or full_path.stem)
            mtime = datetime.fromtimestamp(
                full_path.stat().st_mtime, tz=timezone.utc
            ).isoformat()
            docs.append(
                ContextDocument(
                    zone=validated_zone.value,
                    relative_path=rel_path,
                    title=title,
                    content=raw_text,
                    frontmatter=frontmatter,
                    updated_at=mtime,
                )
            )
            if len(docs) >= max(1, max_items):
                break

        return docs

    # --- ArtifactSinkPort implementation ---

    def write_staging(
        self,
        job_id: str,
        relative_path: str,
        content: str,
    ) -> ArtifactWriteResult:
        safe_job_id = self._validate_job_id(job_id)
        validated_rel = self._validate_relative_path(relative_path)
        combined = f"{safe_job_id}/{validated_rel.as_posix()}"
        return self.write_to_zone(VaultZone.STAGING.value, combined, content)

    def read_staging(self, job_id: str) -> dict[str, str]:
        safe_job_id = self._validate_job_id(job_id)
        staging_dir = self._resolve_within_zone(VaultZone.STAGING, safe_job_id)
        if not staging_dir.exists() or not staging_dir.is_dir():
            return {}
        files: dict[str, str] = {}
        for path in sorted(staging_dir.rglob("*")):
            if path.is_file():
                rel = path.relative_to(staging_dir).as_posix()
                try:
                    files[rel] = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
        return files

    def approve_and_promote(
        self,
        job_id: str,
        *,
        commit_message: str | None = None,
        auto_git_commit: bool = True,
    ) -> PromotionResult:
        safe_job_id = self._validate_job_id(job_id)
        staging_dir = self._resolve_within_zone(VaultZone.STAGING, safe_job_id)
        if not staging_dir.exists() or not staging_dir.is_dir():
            raise FileNotFoundError(
                f"Onaylanacak staging çıktısı bulunamadı: 02_Staging/{safe_job_id}"
            )

        staged_files = [p for p in sorted(staging_dir.rglob("*")) if p.is_file()]
        if not staged_files:
            raise FileNotFoundError(
                f"Staging dizini boş, terfi ettirilecek dosya yok: 02_Staging/{safe_job_id}"
            )

        approved_dir = self._resolve_within_zone(VaultZone.APPROVED, safe_job_id)
        approved_dir.mkdir(parents=True, exist_ok=True)
        approved_at = datetime.now(timezone.utc).isoformat()
        promoted_rel_paths: list[str] = []

        for src in staged_files:
            rel = src.relative_to(staging_dir).as_posix()
            dst = self._resolve_within_zone(VaultZone.APPROVED, f"{safe_job_id}/{rel}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix.lower() in {".md", ".markdown"}:
                content = src.read_text(encoding="utf-8")
                updated = _mark_frontmatter_approved(content, approved_at)
                dst.write_text(updated, encoding="utf-8")
            else:
                shutil.copy2(src, dst)
            promoted_rel_paths.append(
                dst.relative_to(self.vault_root).as_posix()
            )

        git_committed = False
        git_sha: str | None = None
        git_msg: str | None = None

        if auto_git_commit and self._is_git_repo():
            msg = commit_message or f"Approve meeting artifacts for {safe_job_id}"
            git_committed, git_sha, git_msg = self._git_add_and_commit(
                promoted_rel_paths, msg
            )

        return PromotionResult(
            job_id=safe_job_id,
            promoted_files=promoted_rel_paths,
            destination_dir=str(approved_dir),
            git_committed=git_committed,
            git_commit_sha=git_sha,
            git_message=git_msg,
        )

    def get_git_history(self, limit: int = 10) -> list[GitCommitEntry]:
        if not self._is_git_repo():
            return []
        result = self._run_git(
            [
                "log",
                f"-n{max(1, limit)}",
                "--pretty=format:%H%x1f%aI%x1f%an%x1f%s",
            ]
        )
        if result is None or result.returncode != 0 or not result.stdout.strip():
            return []
        entries: list[GitCommitEntry] = []
        for line in result.stdout.strip().splitlines():
            parts = line.split("\x1f")
            if len(parts) == 4:
                entries.append(
                    GitCommitEntry(
                        sha=parts[0],
                        date=parts[1],
                        author=parts[2],
                        message=parts[3],
                    )
                )
        return entries

    # --- Local Git CLI helpers ---

    def _run_git(self, args: list[str]) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=str(self.vault_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=20,
            )
        except (FileNotFoundError, OSError, subprocess.SubprocessError):
            return None

    def _is_git_repo(self) -> bool:
        result = self._run_git(["rev-parse", "--is-inside-work-tree"])
        return bool(result and result.returncode == 0 and result.stdout.strip() == "true")

    def _git_add_and_commit(
        self,
        relative_paths: list[str],
        message: str,
    ) -> tuple[bool, str | None, str | None]:
        add_res = self._run_git(["add", "--", *relative_paths])
        if add_res is None or add_res.returncode != 0:
            return False, None, None

        status_res = self._run_git(["diff", "--cached", "--quiet"])
        if status_res is not None and status_res.returncode == 0:
            # Nothing staged changed; report latest HEAD without failing.
            head_res = self._run_git(["rev-parse", "HEAD"])
            sha = head_res.stdout.strip() if head_res and head_res.returncode == 0 else None
            return False, sha, "Değişiklik yok (zaten güncel)."

        commit_cmd: list[str] = []
        name_check = self._run_git(["config", "user.name"])
        email_check = self._run_git(["config", "user.email"])
        if not name_check or not name_check.stdout.strip():
            commit_cmd.extend(["-c", "user.name=MeetingCore"])
        if not email_check or not email_check.stdout.strip():
            commit_cmd.extend(["-c", "user.email=meetingcore@local"])
        commit_cmd.extend(["commit", "-m", message])

        commit_res = self._run_git(commit_cmd)
        if commit_res is None or commit_res.returncode != 0:
            return False, None, None

        head_res = self._run_git(["rev-parse", "HEAD"])
        sha = head_res.stdout.strip() if head_res and head_res.returncode == 0 else None
        return True, sha, message
