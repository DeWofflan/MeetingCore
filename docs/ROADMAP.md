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

## Faz 4 — LAN Güvenlik Sertleştirmesi, OS Keychain, Sistem Tepsisi ve Üretim Paketleme
- [x] `LocalhostOnlyMiddleware` ile LAN güvenlik sertleştirmesi (LAN üzerinden yalnızca PIN korumalı `/remote`, `/remote/*`, `/api/remote/*` ve `/ws/status` erişimi; tüm masaüstü/yönetim uçlarına `403 Forbidden`).
- [x] OS Keychain (*Windows Credential Manager*) üzerinden şifreli BYOK API anahtar yönetimi (`save_secret`, `get_secret`, `delete_secret` Tauri komutları ve tarayıcı modu bellek içi fallback).
- [x] Tauri v2 yerleşik Sistem Tepsisi (*System Tray*: Göster/Gizle ve Çıkış) ile Job Object + sidecar temiz kapanış güvencesi.
- [x] Tauri v2 üretim `.exe` derlemesi (`apps/desktop/src-tauri/target/release/meetingcore-desktop.exe`) ve kurulum/MCP dokümantasyonu (`README.md`).
- [x] **Doğrulama Testi:** `test_phase4_security.py` LAN izolasyon testleri, tüm `pytest` test paketi, `npm run build` ve `cargo build --release` doğrulamasının hatasız geçmesi.

---

## Faz 5 (v0.5 – v0.5.2) — Editoryal Stüdyo, Hibrit Bulut STT ve Akustik İyileştirmeler
- [x] Kömür & Kâğıt editoryal stüdyo arayüzü, 60 FPS senkron oynatma (aktif konuşma bloğu büyütme + terakota kelime alt çizgisi) ve konuşmacı renkli dalga formu.
- [x] Hibrit Bulut STT (`Groq`, `Cloudflare`, `Gemini`, `OpenAI-uyumlu`) + otomatik yerel `faster-whisper` yedekleme + özel terim sözlüğü ve dayanıklı parçalı Bağlamsal Onarım (`/api/jobs/{id}/repair`).
- [x] Uzak/kısık oda mikrofonları için `afftdn` + yumuşak `dynaudnorm` ön işleme, global `scipy` hiyerarşik kümeleme, yetim küme konsolidasyonu, Oda Modu ve sıfır maliyetli `embeddings.npz` yeniden eşleştirme (`/rematch`).

---

## Faz 6 (v0.6) — Uygulama Bazlı Ses Yakalama, Sohbetten Aday Profil Öğrenme ve Kişi Arşivi
- [x] Windows WASAPI **Process Loopback** ile izole uygulama sesi yakalama (`Discord`, `WhatsApp`, `Chrome/Meet`, `Zoom`, `Teams`) ve desteklenmeyen ortamda cihaz Loopback'e otomatik düşüş.
- [x] Kişi bazlı çakışmasız temiz ses kesiti üretimi (`GET /api/jobs/{id}/speakers/{name}/audio`) ve toplantıdan ses profili oluşturma / güçlendirme (`POST /api/speakers/enroll-from-job`).
- [x] İki katmanlı sohbetten isim çıkarımı (deterministik Türkçe kurallar + 3. şahıs koruması + bağlamsal LLM/MCP), 3 kriterli Akustik Baraj ve insan onaylı aday profil akışı (`candidates.json`).
- [x] Sıfır VRAM toplu geçmiş tarama (`POST /api/speakers/{name}/rematch-all`) ve toplantılar arası kişi arşivi (`GET /api/speakers/{name}/history`).

---

## Faz 7 (v0.7) — Canlı Dinleyen ve Sohbete Anlık Katılan Co-Pilot Asistan
- [x] Non-blocking taşma korumalı `LiveAudioTap` ve enerji eşikli konuşma parçalayıcı (sessizlikte kota koruması, 0 VRAM bulut canlı döküm).
- [x] İki katmanlı kayan bellek (kısa bellek + sıkıştırılmış uzun bellek özeti) ve salt-okunur `03_Approved` bilgi tabanı bağlamı.
- [x] Gürültü engelli (`{"skip": true}`) **Proaktif Nabız** (farklı bakış açısı, çelişki, kör nokta, risk) ve anlık Soru-Cevap / hızlı aksiyonlar (`Son Soruyu Yanıtla`, `Farklı Açı`, `Eksikleri Yakala`).
- [x] Yalnızca `localhost` erişimine açık `/api/copilot/*` ve `/ws/copilot` uçları, `copilot_notes.json` kalıcılığı, MCP `get_job_transcript` entegrasyonu ve Editoryal Stüdyo yan paneli + toplantı sonrası Asistan Notları çekmecesi.

> *Not:* İlerleyen sürümlerde çekirdek motor koduna dokunulmadan ek `ContextSourcePort` / `ArtifactSinkPort` adaptör eklentileri (Discord, Slack, Notion, Jira) eklenebilir.
