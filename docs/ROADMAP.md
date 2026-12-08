# MeetingCore — Geliştirme ve Doğrulama Yol Haritası

Her faz, kendi doğrulama testi başarıyla geçmeden bir sonraki faza geçilmeyecek şekilde kademeli olarak yürütülür.

---

## Faz 0 — Depo, İskelet ve Mimari/Protokol Belgeleri
- [x] Git deposu (`main` dalı) ve modüler klasör iskeletinin oluşturulması.
- [x] `.gitignore` kurallarının tanımlanması (yerel veri, ses kayıtları, ortam değişkenleri ve özel profillerin korunması).
- [x] Public dokümantasyon (`README.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`) ve analiz protokollerinin (`protocols/core-protocol.md`, `protocols/domain-profile.example.md`) yazılması.
- [x] **Doğrulama Testi:** Commit öncesi öz-denetim (*self-audit*) ile gizlilik sınırlarının, `.gitignore` kapsamının ve doküman tutarlılığının doğrulanması.

---

## Faz 0.5 — Geliştirme Ortamı, Tauri/Python Sidecar ve Preflight Dikey Dilimi
- [x] Geliştirme ortamı kurulumu ve sürüm doğrulaması:
  - Python `3.11` veya `3.12`
  - Node.js LTS
  - Rust (`rustup`) + Visual Studio C++ Build Tools (Windows)
  - `FFmpeg` (PATH erişimi)
  - NVIDIA CUDA / cuDNN (GPU mevcutsa)
- [x] Tauri v2 + React/TypeScript masaüstü kabuğunun başlatılması ve Python FastAPI *sidecar* sürecini otomatik açıp temiz biçimde kapatması.
- [x] `Preflight Self-Check` ve `HardwareProfiler` modüllerinin temel uçtan uca entegrasyonu.
- [x] **Doğrulama Testi:** Tauri penceresi açıldığında Python motoru yanıt verir, `Preflight Self-Check` (Python/FFmpeg/CUDA/VRAM/izinler) ve `HardwareProfiler` profilini (ör. `Seviye 1 — 4 GB VRAM / Ardışık Yükleme`) arayüze basar; pencere kapatıldığında hiçbir yetim Python süreci kalmaz.

---

## Faz 1 — Çift Kanal Ses Kaydı, İş Kuyruğu ve Ardışık Ses Motoru
- [x] Çift kanallı canlı ses kaydı (Oda Mikrofonu + WASAPI Loopback) ve veri kaybına dayanıklı parçalı (*chunked*) disk kaydı.
- [x] Harici ses dosyası (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`) yükleme ve kuyruğa ekleme ucu.
- [x] SQLite kalıcı iş kuyruğu (`RECORDING` -> `PAUSED` -> `QUEUED` -> `PROCESSING_AUDIO` -> `READY_FOR_AGENT` -> `ANALYZING` -> `STAGING_READY` / `CANCELLED`) ve güvenli durdurma mekanizması.
- [x] Ekip üyesi ses profili kaydetme (*Voiceprint Enrollment*).
- [x] Ardışık yüklemeli ses işleme hattı: `Silero VAD` (CPU) -> `WhisperX / faster-whisper` (GPU + bellek temizliği) -> `ECAPA-TDNN` konuşmacı eşleştirme (GPU + bellek temizliği).
- [x] **Doğrulama Testi:** 2 dakikalık örnek bir Türkçe konuşma kaydının 4 GB VRAM sınırını aşmadan işlenip en az iki konuşmacıyı doğru isimle etiketleyen `transcript.json` üretmesi; işlem ortasında "Durdur" komutunun alt süreci temiz kapatıp ham ses dosyasını koruması.

---

## Faz 2 — Hexagonal Adaptörler, MCP Sunucusu, BYOK Runner ve Verifier Testi
- [x] Soyut `ContextSourcePort` / `ArtifactSinkPort` (`SourceAdapter` / `SinkAdapter`) sözleşmelerinin tanımlanması.
- [x] İlk adaptör uygulaması: 3 bölgeli yerel Obsidian + Git (`01_Inbox` -> `02_Staging` -> `03_Approved`) bağlantısı ve path traversal güvenlik sınırı.
- [x] MCP (Model Context Protocol) stdio sunucu araçları (`list_ready_jobs`, `get_job_transcript`, `get_analysis_protocol`, `read_vault_context`, `submit_staging_analysis`).
- [x] Opsiyonel BYOK API / Yerel LLM iki geçişli analiz çalıştırıcısı (`engine/analysis/byok_runner.py`).
- [x] `protocols/core-protocol.md` uyumlu *Gap Analysis* ve öz-sorgulama (*SelfAuditResult*) şemaları, `StagingWriter` ve FastAPI analiz/onay uçları (`engine/api/routes_analysis.py`).
- [x] **Doğrulama Testi:** 3 bölge güvenlik/path traversal testi, `ProtocolLoader` testi, MCP uçtan uca `02_Staging` akışı, `ByokRunner` iki geçişli mock HTTP testi ve insan onaylı `03_Approved` + yerel Git commit terfi testinin geçmesi.

---

## Faz 3 — Masaüstü Kontrol Paneli, Taslak/Gap Onayı ve Yerel Ağ (LAN) Mobil PWA Kumanda
- [x] Masaüstü kayıt, kuyruk, ses profili, *Preflight*, Taslak & Gap onay inceleme (`02_Staging` → `03_Approved`) ve Vault/BYOK ayar ekranları.
- [x] PIN korumalı yerel ağda çalışan `/remote` mobil PWA kumanda arayüzü (WebSocket `/ws/status` gerçek zamanlı senkronizasyon ve mobil ses yükleme).
- [x] Kayıt sırasında canlı yer imi (*Bookmark / Chapter Marker*) ekleme ve `bookmarks.json` üretimi.
- [x] **Doğrulama Testi:** PIN doğrulama ve rotasyon testi, canlı yer imi (`bookmarks.json`) yazma/okuma ve MCP entegrasyon testi, `/ws/status` WebSocket durum yayını testi ve `/remote` PWA sunum testinin geçmesi.

---

## Faz 4 — Üretim Paketleme, OS Keychain ve Yeni Platform Adaptörleri
- [ ] Tauri v2 üretim derlemesi ve kurulum paketi oluşturma.
- [ ] OS Keychain (*Windows Credential Manager / macOS Keychain / Linux Secret Service*) üzerinden şifreli BYOK anahtar yönetimi.
- [ ] Yeni `SourceAdapter` / `SinkAdapter` eklentileri: Discord, Slack, Notion ve Jira entegrasyonları.
- [ ] **Doğrulama Testi:** Paketlenmiş uygulamanın temiz ortamda kurulup açılması, anahtarın işletim sistemi kasasında güvenli saklanması ve yeni bir adaptörün çekirdek motor koduna dokunulmadan devreye alınabilmesi.
