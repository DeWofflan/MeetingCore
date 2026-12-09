"""Phase 2 tests: 3-zone Obsidian/Git adapter, ProtocolLoader, MCP server, BYOK runner, and API."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from engine.adapters.obsidian_git import ObsidianGitAdapter
from engine.adapters.ports import VaultZone, ZoneSecurityError
from engine.adapters.protocol_loader import ProtocolLoader
from engine.analysis.byok_runner import ByokConfig, ByokConfigurationError, ByokRunner
from engine.analysis.schemas import GapItem, SelfAuditCheck, SelfAuditResult
from engine.api.main import create_app
from engine.mcp.server import MeetingCoreMcpService, create_mcp_server
from engine.queue.models import JobStatus
from engine.queue.store import JobStore


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@local"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )


def _seed_job_with_transcript(
    workspace_dir: Path,
    job_id: str = "job_phase2_01",
    title: str = "Sprint Planlama",
) -> JobStore:
    store = JobStore(db_path=workspace_dir / "meetingcore.db")
    store.create_job(
        job_id=job_id,
        title=title,
        source_type="uploaded_file",
        status=JobStatus.READY_FOR_AGENT,
        duration_sec=95.0,
        progress=100,
    )
    transcript_dir = workspace_dir / "jobs" / job_id
    transcript_dir.mkdir(parents=True, exist_ok=True)
    transcript_payload = {
        "job_id": job_id,
        "language": "tr",
        "duration_sec": 95.0,
        "segments": [
            {
                "start": 12.0,
                "end": 20.5,
                "speaker": "Deniz",
                "text": "API v2 geçişini cuma günü tamamlayalım.",
            },
            {
                "start": 45.0,
                "end": 53.0,
                "speaker": "Ece",
                "text": "Önbellek temizleme işine sonra bakalım, kimin yapacağı net değil.",
            },
        ],
    }
    (transcript_dir / "transcript.json").write_text(
        json.dumps(transcript_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return store


# ---------------------------------------------------------------------------
# 1. Three-Zone Security & Obsidian + Git Promotion Tests
# ---------------------------------------------------------------------------


def test_obsidian_git_three_zone_security_and_git_promotion(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir()
    _init_git_repo(vault_dir)

    adapter = ObsidianGitAdapter(vault_dir, auto_init_zones=True)
    assert (vault_dir / "01_Inbox").is_dir()
    assert (vault_dir / "02_Staging").is_dir()
    assert (vault_dir / "03_Approved").is_dir()

    # Direct writes to 01_Inbox and 03_Approved must be rejected
    with pytest.raises(ZoneSecurityError):
        adapter.write_to_zone(VaultZone.INBOX.value, "note.md", "blocked")

    with pytest.raises(ZoneSecurityError):
        adapter.write_to_zone(VaultZone.APPROVED.value, "decision.md", "blocked")

    # Path traversal attempts must be rejected
    with pytest.raises(ZoneSecurityError):
        adapter.write_staging("job_01", "../03_Approved/escape.md", "blocked")

    with pytest.raises(ZoneSecurityError):
        adapter.write_staging("../03_Approved", "escape.md", "blocked")

    with pytest.raises(ZoneSecurityError):
        adapter.write_to_zone(VaultZone.STAGING.value, "../../escape.md", "blocked")

    # Valid staging write succeeds
    draft_md = "---\nstatus: draft\ntitle: Test Summary\n---\n\n# Summary\n- Decision [00:12]\n"
    write_res = adapter.write_staging("job_01", "summary.md", draft_md)
    assert write_res.zone == "02_Staging"
    assert (vault_dir / "02_Staging" / "job_01" / "summary.md").exists()
    assert not (vault_dir / "03_Approved" / "job_01" / "summary.md").exists()

    # Human-approved promotion copies to 03_Approved and creates a local Git commit
    promo = adapter.approve_and_promote(
        "job_01",
        commit_message="Approve job_01 summary",
        auto_git_commit=True,
    )
    assert promo.job_id == "job_01"
    assert "03_Approved/job_01/summary.md" in promo.promoted_files
    assert promo.git_committed is True
    assert promo.git_commit_sha is not None

    approved_text = (vault_dir / "03_Approved" / "job_01" / "summary.md").read_text(
        encoding="utf-8"
    )
    assert "status: approved" in approved_text

    history = adapter.get_git_history(limit=5)
    assert len(history) >= 1
    assert history[0].message == "Approve job_01 summary"


def test_obsidian_git_promotion_without_git_repo_skips_cleanly(tmp_path: Path) -> None:
    vault_dir = tmp_path / "plain_vault"
    adapter = ObsidianGitAdapter(vault_dir, auto_init_zones=True)
    adapter.write_staging("job_plain", "summary.md", "# Draft\n")

    promo = adapter.approve_and_promote("job_plain", auto_git_commit=True)
    assert promo.git_committed is False
    assert (vault_dir / "03_Approved" / "job_plain" / "summary.md").exists()
    assert adapter.get_git_history() == []


# ---------------------------------------------------------------------------
# 2. ProtocolLoader Tests
# ---------------------------------------------------------------------------


def test_protocol_loader_works_without_and_with_domain_profile(tmp_path: Path) -> None:
    proto_dir = tmp_path / "protocols"
    proto_dir.mkdir()
    (proto_dir / "core-protocol.md").write_text(
        "# Core Protocol\nAlways require [MM:SS] timestamps.\n",
        encoding="utf-8",
    )

    loader = ProtocolLoader(proto_dir)
    bundle_core_only = loader.load()
    assert bundle_core_only.has_domain_profile is False
    assert bundle_core_only.domain_profile is None
    assert "Core Protocol" in bundle_core_only.combined_instructions

    # Add optional local domain-profile.md
    (proto_dir / "domain-profile.md").write_text(
        "# Domain Profile\nTrack release blockers.\n",
        encoding="utf-8",
    )
    bundle_merged = loader.load()
    assert bundle_merged.has_domain_profile is True
    assert bundle_merged.domain_profile is not None
    assert "Core Protocol" in bundle_merged.combined_instructions
    assert "Track release blockers." in bundle_merged.combined_instructions


# ---------------------------------------------------------------------------
# 3. MCP Server & Tools End-to-End Tests
# ---------------------------------------------------------------------------


def test_mcp_tools_end_to_end_and_no_approved_write_tool(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    vault = tmp_path / "vault"
    proto_dir = tmp_path / "protocols"
    proto_dir.mkdir()
    (proto_dir / "core-protocol.md").write_text("# Core Rules\n", encoding="utf-8")

    _seed_job_with_transcript(workspace, job_id="job_mcp_01", title="Mimari Toplantı")

    # Seed an approved context doc to verify read_vault_context
    adapter = ObsidianGitAdapter(vault, auto_init_zones=True)
    (vault / "03_Approved" / "adr-01.md").write_text(
        "---\ntitle: ADR-01\n---\nAPI v2 zorunludur.\n",
        encoding="utf-8",
    )

    # Verify registered FastMCP server tools have no direct 03_Approved write tool
    mcp_server = create_mcp_server(
        workspace_dir=workspace,
        protocols_dir=proto_dir,
        vault_root=vault,
    )
    registered_tools = {t.name for t in mcp_server._tool_manager.list_tools()}
    assert registered_tools == {
        "list_ready_jobs",
        "get_job_transcript",
        "get_analysis_protocol",
        "read_vault_context",
        "submit_repaired_transcript",
        "submit_speaker_candidates",
        "submit_staging_analysis",
    }

    service = MeetingCoreMcpService(
        workspace_dir=workspace,
        protocols_dir=proto_dir,
        vault_root=vault,
    )

    ready_jobs = service.list_ready_jobs()
    assert len(ready_jobs) == 1
    assert ready_jobs[0]["id"] == "job_mcp_01"
    assert ready_jobs[0]["status"] == "READY_FOR_AGENT"

    transcript = service.get_job_transcript("job_mcp_01")
    assert "[00:12] Deniz:" in transcript["formatted_transcript"]
    assert "[00:45] Ece:" in transcript["formatted_transcript"]

    protocol = service.get_analysis_protocol()
    assert "Core Rules" in protocol["instructions"]

    ctx_docs = service.read_vault_context(zone="03_Approved", query="API v2")
    assert len(ctx_docs) == 1
    assert ctx_docs[0]["title"] == "ADR-01"

    # Reading 02_Staging via read_vault_context is restricted to 01_Inbox / 03_Approved
    with pytest.raises(ZoneSecurityError):
        service.read_vault_context(zone="02_Staging")

    gaps = [
        GapItem(
            category="missing_owner",
            severity="high",
            description="Önbellek temizleme görevinin sahibi belirlenmedi.",
            evidence_timestamp="[00:45]",
            suggested_question="Önbellek temizleme görevini kim üstlenecek?",
        )
    ]
    audit = SelfAuditResult(
        passed=True,
        checks=[
            SelfAuditCheck(
                criterion="Kanıt Kontrolü",
                passed=True,
                details="Tüm maddeler [MM:SS] kanıtına sahip.",
            )
        ],
        gaps=gaps,
    )

    submit_res = service.submit_staging_analysis(
        job_id="job_mcp_01",
        summary_md="# Özet\n- API v2 cuma günü bitecek [00:12] (Deniz)\n",
        tasks_md="# Görevler\n- [ ] @Deniz — API v2 geçişini tamamla [00:12]\n",
        gaps_json=json.dumps([g.model_dump() for g in gaps], ensure_ascii=False),
        self_audit_json=audit.model_dump_json(),
    )
    assert submit_res["status"] == "STAGING_READY"
    assert submit_res["zone"] == "02_Staging"
    assert (vault / "02_Staging" / "job_mcp_01" / "summary.md").exists()
    assert (vault / "02_Staging" / "job_mcp_01" / "tasks.md").exists()
    assert (vault / "02_Staging" / "job_mcp_01" / "gaps.md").exists()
    assert not (vault / "03_Approved" / "job_mcp_01").exists()

    # Job status updated in SQLite
    updated_job = service.job_store.get_job("job_mcp_01")
    assert updated_job is not None
    assert updated_job.status == JobStatus.STAGING_READY


# ---------------------------------------------------------------------------
# 4. ByokRunner Two-Pass Mock HTTP Test
# ---------------------------------------------------------------------------


def test_byok_runner_two_pass_mock_http() -> None:
    calls: list[dict] = []

    pass1_response = {
        "meeting_id": "job_byok_01",
        "title": "Haftalık Senkron",
        "date": "2026-12-08",
        "participants": ["Deniz", "Ece"],
        "executive_summary": "API v2 ve önbellek temizliği konuşuldu.",
        "decisions": [
            {
                "agenda_id": "AG-01",
                "title": "API v2 Geçişi",
                "decision": "Cuma günü tamamlanacak.",
                "status": "RESOLVED",
                "speaker": "Deniz",
                "source_timestamp": "[00:12]",
            },
            {
                "agenda_id": "AG-02",
                "title": "Önbellek Temizliği",
                "decision": "Sonra bakılacak.",
                "status": "OPEN_ENDED",
                "speaker": "Ece",
                "source_timestamp": "[00:45]",
            },
        ],
        "action_items": [
            {
                "owner": "TBD",
                "task": "Önbellek temizleme planını hazırla",
                "deadline": None,
                "priority": "high",
                "source_timestamp": "[00:45]",
            }
        ],
        "open_questions": ["Önbellek temizliğini kim yapacak?"],
    }

    pass2_response = {
        "passed": True,
        "checked_against_transcript": True,
        "checked_against_approved_context": True,
        "checks": [
            {
                "criterion": "Kanıt Kontrolü",
                "passed": True,
                "details": "Tüm kararlar zaman damgalı.",
            }
        ],
        "gaps": [
            {
                "category": "missing_owner",
                "severity": "high",
                "description": "Önbellek temizleme görevinin sahibi TBD bırakılmış.",
                "evidence_timestamp": "[00:45]",
                "suggested_question": "Bu görevi hangi ekip üyesi üstlenecek?",
                "related_agenda_id": "AG-02",
            },
            {
                "category": "ambiguous_decision",
                "severity": "medium",
                "description": "AG-02 'sonra bakalım' şeklinde muğlak bırakıldı.",
                "evidence_timestamp": "[00:45]",
                "suggested_question": "AG-02 için net bir karar tarihi belirleyelim mi?",
                "related_agenda_id": "AG-02",
            },
        ],
        "contradictions": [],
        "warnings": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append({"url": str(request.url), "body": body})
        content = (
            json.dumps(pass1_response, ensure_ascii=False)
            if len(calls) == 1
            else json.dumps(pass2_response, ensure_ascii=False)
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as mock_client:
        runner = ByokRunner(
            config=ByokConfig(
                provider="openai_compatible",
                model="gpt-4o-mini",
                base_url="https://api.example.test/v1",
                api_key="sk-test-ephemeral",
            ),
            http_client=mock_client,
        )
        output = runner.run_two_pass(
            job_id="job_byok_01",
            title="Haftalık Senkron",
            transcript_text="[00:12] Deniz: API v2 cuma bitecek.\n[00:45] Ece: Önbellek işine sonra bakalım.",
            protocol_text="# Core Protocol",
            approved_context="ADR-01: API v2 zorunludur.",
        )

    assert len(calls) == 2
    assert output.summary.meeting_id == "job_byok_01"
    assert len(output.summary.decisions) == 2
    assert output.self_audit.passed is True
    assert len(output.gaps) == 2
    assert {g.category for g in output.gaps} == {"missing_owner", "ambiguous_decision"}

    # Missing API key on remote provider must raise ByokConfigurationError
    bad_runner = ByokRunner(
        config=ByokConfig(
            provider="gemini",
            model="gemini-2.0-flash",
            api_key=None,
        )
    )
    with pytest.raises(ByokConfigurationError):
        bad_runner.run_two_pass(
            job_id="job_x",
            title="X",
            transcript_text="[00:01] A: Hi",
            protocol_text="Proto",
        )


# ---------------------------------------------------------------------------
# 5. FastAPI Vault Config, Staging Read, and Approve Endpoints Test
# ---------------------------------------------------------------------------


def test_fastapi_vault_staging_and_approve_flow(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    custom_vault = tmp_path / "my_vault"
    custom_vault.mkdir()
    _init_git_repo(custom_vault)

    app = create_app(workspace_dir=workspace, start_worker=False)
    with TestClient(app) as client:
        # Default vault config initializes workspace/vault
        resp_default = client.get("/api/vault/config")
        assert resp_default.status_code == 200
        assert Path(resp_default.json()["vault_path"]).name == "vault"

        # Update vault config to custom git vault
        resp_set = client.post(
            "/api/vault/config",
            json={"vault_path": str(custom_vault), "auto_git_commit": True},
        )
        assert resp_set.status_code == 200
        assert Path(resp_set.json()["vault_path"]) == custom_vault.resolve()

        # Seed a job and submit staging via MCP service
        _seed_job_with_transcript(workspace, job_id="job_api_01", title="API Test")
        mcp_service = MeetingCoreMcpService(workspace_dir=workspace)
        mcp_service.submit_staging_analysis(
            job_id="job_api_01",
            summary_md="# API Test Özeti\n- Karar [00:12]\n",
            tasks_md="# Görevler\n- [ ] @Deniz — Test [00:12]\n",
            gaps_json="[]",
            self_audit_json=json.dumps({"passed": True, "checks": [], "gaps": []}),
        )

        # Read staging via FastAPI
        resp_staging = client.get("/api/jobs/job_api_01/staging")
        assert resp_staging.status_code == 200
        staging_data = resp_staging.json()
        assert staging_data["job_id"] == "job_api_01"
        assert "API Test Özeti" in staging_data["summary_md"]
        assert staging_data["self_audit"]["passed"] is True

        # Promote via human approval endpoint
        resp_approve = client.post(
            "/api/jobs/job_api_01/approve",
            json={"commit_message": "Approve job_api_01"},
        )
        assert resp_approve.status_code == 200
        promo = resp_approve.json()
        assert promo["git_committed"] is True
        assert "03_Approved/job_api_01/summary.md" in promo["promoted_files"]
        assert (custom_vault / "03_Approved" / "job_api_01" / "summary.md").exists()
