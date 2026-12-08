# MeetingCore

**MeetingCore**, yerel öncelikli (*local-first*), modüler, çift kanallı ses kaydı ve konuşmacı profili (*voiceprint*) destekli bir toplantı analizi, açık tespiti (*Gap Analysis*) ve görev dağıtım platformudur.

Toplantı öncesi ham ekip notlarını bağımlılık sırasına göre yapısal bir gündem kontratına dönüştürür; toplantı sırasında veya sonrasında ses kayıtlarını yerel donanımda konuşmacı bazlı metne döker; ardından standart protokoller üzerinden kararları, görevleri, yeni fikirleri ve **atlanan / ucu açık bırakılan / çelişen** noktaları zaman damgalı kanıtlarıyla taslak olarak raporlar.

---

## Temel Özellikler

- **Çift Kanallı Yerel Kayıt ve Harici Ses Desteği:** Canlı toplantılarda oda mikrofonu ve sistem sesini (WASAPI Loopback) parçalı (*chunked*) olarak diske kaydeder; ayrıca harici ses dosyalarının (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`) aynı işleme hattına aktarılmasını destekler.
- **Konuşmacı Profili (*Voiceprint*) Eşleştirme:** `Silero VAD` -> `faster-whisper` -> `ECAPA-TDNN` hattı ile konuşmacıları kayıtlı ekip üyesi isimleriyle eşleştirir.
- **Donanıma Duyarlı Dinamik VRAM Profilleyici (4 GB VRAM Ardışık Yükleme):** Açılışta GPU/CUDA/VRAM ve sistem RAM kaynaklarını tarar (`HardwareProfiler`). 4–6 GB VRAM'li cihazlarda ağır ses modellerini aynı anda bellekte tutmaz; her aşama sonunda modeli bellekten silip (`gc.collect()` + `torch.cuda.empty_cache()`) **ardışık yükleme** (*sequential loading*) ile kararlı çalışır.
- **Hexagonal Adaptör Mimarisi ve 3 Bölgeli Vault:** Çekirdek motor hiçbir harici aracı doğrudan bilmez. Tüm okumalar `ContextSourcePort`, tüm yazmalar `ArtifactSinkPort` sözleşmeleri üzerinden yapılır. Yerel Obsidian + Git adaptörü 3 güvenli bölge kullanır:
  - `01_Inbox/` — Toplantı öncesi ham notlar ve gündem kaynakları (salt okunur bağlam)
  - `02_Staging/` — Analiz sonrası üretilen taslak raporlar (`summary.md`, `tasks.md`, `gaps.json`, `self_audit.json`, `status: draft`)
  - `03_Approved/` — Yalnızca insan onayıyla terfi ettirilen nihai dokümanlar (isteğe bağlı otomatik yerel Git commit)
- **Çift Bilişsel Motor (MCP + BYOK / Yerel LLM):**
  - **MCP Sunucusu (Birincil):** Bekleyen işleri, gündem kontratlarını ve kişi etiketli transkriptleri standart **MCP (Model Context Protocol) İstemcileri / AI Ajanları** ile `stdio` üzerinden paylaşır.
  - **BYOK / Yerel LLM Çalıştırıcısı (Opsiyonel):** Ollama, OpenAI uyumlu API veya Gemini API ile aynı protokol dosyaları üzerinden iki geçişli analiz yürütür. API anahtarları **OS Keychain** (*Windows Credential Manager*) kasasında şifreli saklanır.
- **Masaüstü Kontrol Paneli, Sistem Tepsisi ve PIN Korumalı LAN Mobil PWA:**
  - Tauri v2 + React/TypeScript masaüstü uygulaması, Sistem Tepsisi (*System Tray* — Göster/Gizle & Çıkış) ve Windows Job Object ile yetim Python süreci bırakmadan temiz kapanır.
  - Aynı ağdaki mobil cihazlar için PIN korumalı `/remote` PWA kumandası ve `/ws/status` WebSocket canlı durum yayını sunar.
  - `LocalhostOnlyMiddleware` ile LAN üzerinden yalnızca `/remote`, `/remote/*`, `/api/remote/*` (PIN korumalı) ve `/ws/status` (PIN korumalı) uçlarına izin verilir; tüm masaüstü/yönetim uçları (`403 Forbidden`) yerel makineyle sınırlandırılır.

---

## Mimari Özet

```text
MeetingCore
├── apps/desktop/              # Tauri v2 + React/TS masaüstü kabuğu (OS Keychain + System Tray)
├── engine/
│   ├── api/                   # FastAPI yerel HTTP & WebSocket uçları, Preflight ve LAN güvenliği
│   ├── audio/                 # Çift kanal kayıt, VAD, STT, Voiceprint ardışık hattı ve yer imleri
│   ├── queue/                 # SQLite kalıcı iş kuyruğu ve güvenli durdurma mekanizması
│   ├── adapters/              # Hexagonal portlar ve 3 bölgeli Obsidian+Git adaptörü
│   ├── analysis/              # Gap Analysis / SelfAudit şemaları, StagingWriter ve BYOK Runner
│   ├── mcp/                   # Standart stdio MCP sunucusu (5 araç)
│   ├── static/remote/         # PIN korumalı LAN mobil PWA arayüzü (/remote)
│   ├── tests/                 # Pytest otomatik doğrulama testleri
│   ├── requirements-base.txt  # Çekirdek API, kayıt, kuyruk ve MCP bağımlılıkları
│   └── requirements-ai.txt    # Yerel VAD, STT (faster-whisper) ve Voiceprint bağımlılıkları
├── docs/                      # Mimari anayasa ve geliştirme yol haritası
└── protocols/                 # Sabit analiz protokolü ve özelleştirilebilir alan profili şablonu
```

---

## Kurulum ve Çalıştırma

### Ön Gereksinimler
- **Python 3.11 / 3.12**
- **FFmpeg** (`PATH` üzerinde erişilebilir)
- **Node.js LTS** ve **Rust (`rustup`)** *(masaüstü uygulamasını kaynaktan derlemek için)*
- **NVIDIA CUDA / cuDNN** *(opsiyonel — GPU yoksa otomatik olarak CPU profili seçilir)*

### 1. Python Çekirdek Motoru Kurulumu (`.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Temel motor (FastAPI, SQLite kuyruk, ses kaydı, MCP sunucusu)
pip install -r engine/requirements-base.txt

# Yerel ses işleme modelleri (Silero VAD, faster-whisper, ECAPA-TDNN)
pip install -r engine/requirements-ai.txt
```

### 2. Masaüstü Uygulamasını Çalıştırma veya Üretim `.exe` Derleme

```powershell
cd apps/desktop
npm install

# Geliştirme modunda çalıştır
npm run tauri dev

# Üretim .exe derlemesi (tek çalıştırılabilir dosya)
npm run build
cd src-tauri
cargo build --release
# Çıktı: apps/desktop/src-tauri/target/release/meetingcore-desktop.exe
```

### 3. Testleri Çalıştırma

```powershell
.\.venv\Scripts\python.exe -m pytest
```

---

## Standart `stdio` MCP Sunucusu Yapılandırması

Herhangi bir standart **MCP (Model Context Protocol)** istemcisinde `engine.mcp.server` modülünü aşağıdaki JSON şemasıyla bağlayabilirsiniz:

```json
{
  "mcpServers": {
    "meetingcore": {
      "command": "C:/path/to/MeetingCore/.venv/Scripts/python.exe",
      "args": ["-m", "engine.mcp.server"],
      "cwd": "C:/path/to/MeetingCore",
      "env": {
        "MEETINGCORE_WORKSPACE_DIR": "C:/path/to/MeetingCore/workspace_data"
      }
    }
  }
}
```

Sunulan MCP araçları:
1. `list_ready_jobs` — `READY_FOR_AGENT` durumundaki analiz bekleyen toplantıları listeler.
2. `get_job_transcript` — Konuşmacı etiketli transkripti ve varsa canlı yer imlerini (`bookmarks.json`) döndürür.
3. `get_analysis_protocol` — `protocols/core-protocol.md` ve varsa yerel `protocols/domain-profile.md` içeriğini döndürür.
4. `read_vault_context` — `01_Inbox/` ve `03_Approved/` bölgelerinden salt okunur bağlam dosyalarını okur.
5. `submit_staging_analysis` — Doğrulanmış analiz çıktısını yalnızca `02_Staging/` bölgesine `status: draft` olarak yazar.

---

## Kullanım Notları

- **3 Bölgeli Vault Akışı:** Ayarlar sekmesinden Vault kök klasörünü tanımlayın. Otomatik veya MCP tabanlı tüm analizler yalnızca `02_Staging/` altına yazılır. **Taslak & Onay** sekmesinde özet, görevler, açıklar (*Gap Analysis*) ve öz-denetim (*Self-Audit*) sonuçlarını inceledikten sonra tek tıkla `03_Approved/` bölgesine terfi ettirebilirsiniz.
- **LAN Mobil Kumanda (PIN Akışı):** **Ayarlar & Mobil Kumanda** sekmesinde gösterilen `http://<LAN_IP>:<PORT>/remote` adresini aynı Wi-Fi ağındaki telefonunuzdan açın ve 6 haneli oturum PIN'ini girin. PIN'i istediğiniz zaman yenileyerek eski oturumları anında geçersiz kılabilirsiniz.
- **4 GB VRAM Ardışık Yükleme:** 4–6 GB VRAM'li GPU'larda motor otomatik olarak **Seviye 1** profiline geçer; `Silero VAD` (CPU) → `faster-whisper` (GPU + VRAM temizliği) → `ECAPA-TDNN` (GPU + VRAM temizliği) sırasıyla çalışır.

---

## Dokümantasyon ve Protokoller

- **Sistem Mimarisi:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Katman sorumlulukları, `HardwareProfiler` seviyeleri, 3 katmanlı öz-denetim mimarisi ve güvenlik sınırları.
- **Yol Haritası:** [docs/ROADMAP.md](docs/ROADMAP.md) — Faz 0'dan Faz 4'e geliştirme aşamaları ve her fazın doğrulama testleri.
- **Sabit Analiz Protokolü:** [protocols/core-protocol.md](protocols/core-protocol.md) — Gündem kontratı (`AG-XX`), kanıt zorunluluğu (`[DD:SS]`), durum makinesi ve zorunlu *Verifier* öz-sorgulama adımı.
- **Alan Profili Şablonu:** [protocols/domain-profile.example.md](protocols/domain-profile.example.md) — Ekibinize özel roller, klasör bölgeleri ve sözlük tanımlamak için `protocols/domain-profile.md` olarak kopyalayıp özelleştirin (yerel `domain-profile.md` dosyası `.gitignore` kapsamındadır).

---

## Proje Durumu

**Faz 0 – Faz 4 tamamlandı.** Masaüstü üretim `.exe` derlemesi, OS Keychain (Windows Credential Manager), Sistem Tepsisi (*System Tray*), LAN güvenlik sertleştirmesi (`LocalhostOnlyMiddleware`), MCP sunucusu, BYOK Runner ve 3 bölgeli Vault onay akışı tam olarak çalışır durumdadır. Ayrıntılı ilerleme için [docs/ROADMAP.md](docs/ROADMAP.md) belgesine göz atabilirsiniz.
