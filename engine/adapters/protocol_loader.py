"""Protocol loader combining public core-protocol.md with optional local domain-profile.md."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel


class ProtocolBundle(BaseModel):
    """Combined analysis protocol instructions for MCP clients and BYOK runners."""

    core_protocol: str
    domain_profile: str | None = None
    has_domain_profile: bool = False
    combined_instructions: str
    core_path: str
    domain_path: str | None = None


class ProtocolLoader:
    """Loads and merges MeetingCore analysis protocol documents."""

    def __init__(self, protocols_dir: Path | str | None = None) -> None:
        if protocols_dir is None:
            project_root = Path(__file__).resolve().parents[2]
            self.protocols_dir = project_root / "protocols"
        else:
            self.protocols_dir = Path(protocols_dir)

    def load(self) -> ProtocolBundle:
        """Read core-protocol.md and merge local domain-profile.md when present."""
        core_file = self.protocols_dir / "core-protocol.md"
        if not core_file.exists():
            raise FileNotFoundError(
                f"Çekirdek analiz protokolü bulunamadı: {core_file}"
            )

        core_text = core_file.read_text(encoding="utf-8").strip()
        domain_file = self.protocols_dir / "domain-profile.md"

        domain_text: str | None = None
        has_domain = False
        domain_path_str: str | None = None

        if domain_file.exists() and domain_file.is_file():
            raw_domain = domain_file.read_text(encoding="utf-8").strip()
            if raw_domain:
                domain_text = raw_domain
                has_domain = True
                domain_path_str = str(domain_file)

        if has_domain and domain_text is not None:
            combined = (
                f"{core_text}\n\n"
                "---\n\n"
                "<!-- LOCAL DOMAIN PROFILE -->\n\n"
                f"{domain_text}\n"
            )
        else:
            combined = f"{core_text}\n"

        return ProtocolBundle(
            core_protocol=core_text,
            domain_profile=domain_text,
            has_domain_profile=has_domain,
            combined_instructions=combined,
            core_path=str(core_file),
            domain_path=domain_path_str,
        )
