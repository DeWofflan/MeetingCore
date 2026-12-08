# MeetingCore

**MeetingCore**, yerel öncelikli (*local-first*), modüler, çift kanallı ses kaydı ve konuşmacı profili (*voiceprint*) destekli bir toplantı analizi, açık tespiti (*Gap Analysis*) ve görev dağıtım platformudur.

Toplantı öncesi ham ekip notlarını bağımlılık sırasına göre yapısal bir gündem kontratına dönüştürür; toplantı sırasında veya sonrasında ses kayıtlarını yerel donanımda konuşmacı bazlı metne döker; ardından standart protokoller üzerinden kararları, görevleri, yeni fikirleri ve **atlanan / ucu açık bırakılan / çelişen** noktaları zaman damgalı kanıtlarıyla taslak olarak raporlar.

---

## Temel Özellikler

- **Çift Kanallı Yerel Kayıt ve Harici Ses Desteği:** Canlı toplantılarda oda mikrofonu ve sistem sesini (WASAPI Loopback) parçalı (*chunked*) olarak diske kaydeder; ayrıca harici ses dosyalarının (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`) aynı işleme hattına aktarılmasını destekler.
- **Konuşmacı Profili (*Voiceprint*) Eşleştirme:** `Silero VAD` -> `WhisperX / faster-whisper` -> `ECAPA-TDNN` hattı ile konuşmacıları yalnızca anonim etiketlerle değil, kayıtlı ekip üyesi isimleriyle eşleştirir.
- **Donanıma Duyarlı Dinamik VRAM Profilleyici:** Açılışta GPU/CUDA/VRAM ve sistem RAM kaynaklarını tarar (`HardwareProfiler`). 4–6 GB VRAM'li cihazlarda ağır ses modellerini aynı anda bellekte tutmaz; **ardışık yükleme** (*sequential loading*) ve bellek temizleme ile kararlı çalışır.
- **Hexagonal Adaptör Mimarisi:** Çekirdek motor hiçbir harici aracı doğrudan bilmez. Tüm okumalar `SourceAdapter`, tüm yazmalar `SinkAdapter` sözleşmeleri üzerinden yapılır (ilk hedef: 3 bölgeli Obsidian + Git; devamında Discord, Slack, Notion, Jira).
- **Çift Bilişsel Motor (MCP + BYOK / Yerel LLM):**
  - **MCP Sunucusu (Birincil):** Bekleyen işleri, gündem kontratlarını ve kişi etiketli transkriptleri standart **MCP (Model Context Protocol) İstemcileri / AI Ajanları** ile paylaşır.
  - **BYOK / Yerel LLM Çalıştırıcısı (Opsiyonel):** Harici bir MCP istemcisi kullanmayan ekipler için aynı protokol dosyaları üzerinden API veya yerel LLM ile doğrudan analiz yürütür.
- **Masaüstü Kontrol Paneli + LAN Mobil PWA Kumanda:** Tauri v2 + React/TypeScript masaüstü kabuğu, aynı arayüzün basitleştirilmiş `/remote` rotasını yerel ağda (LAN) mobil PWA kumanda olarak sunar (kayıt başlatma/duraklatma ve canlı *Chapter Marker* zaman damgalama).
- **Kendini Test Eden Öz-Denetim (*Preflight & Verifier*) Mimarisi:** Açılışta ortam ve donanım öz-denetimi (*Preflight Self-Check*), analiz çıktısı yazılmadan önce zorunlu öz-sorgulama (*Verifier / Critic*) ve faz bazlı doğrulama testleri ile çalışır.
- **Güvenli 3 Bölgeli Yazma Politikası:** Ne çekirdek motor ne de bilişsel katman kesinleşmiş ana doküman bölgesine (`main` dalı veya onaylı klasör) doğrudan yazabilir. Tüm çıktılar yalnızca taslak (`status: draft`) olarak `_staging/` alanına bırakılır.

---

## Mimari Özet

```text
MeetingCore
├── apps/desktop/          # Tauri v2 + React/TS masaüstü kabuğu & LAN /remote PWA
├── engine/
│   ├── api/               # FastAPI yerel HTTP & WebSocket uçları + Preflight Self-Check
│   ├── audio/             # Çift kanal kayıt, VAD, STT ve Voiceprint ardışık hattı
│   ├── queue/             # SQLite kalıcı iş kuyruğu ve güvenli durdurma mekanizması
│   ├── adapters/          # Hexagonal SourceAdapter / SinkAdapter (Obsidian+Git vb.)
│   ├── mcp_server/        # MCP (Model Context Protocol) sunucu araçları
│   └── runners/           # Opsiyonel BYOK API / Yerel LLM analiz çalıştırıcısı
├── docs/                  # Mimari anayasa ve geliştirme yol haritası
└── protocols/             # Sabit analiz protokolü ve özelleştirilebilir alan profili şablonu
```

---

## Dokümantasyon ve Protokoller

- **Sistem Mimarisi:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Katman sorumlulukları, `HardwareProfiler` seviyeleri, 3 katmanlı öz-denetim mimarisi ve güvenlik sınırları.
- **Yol Haritası:** [docs/ROADMAP.md](docs/ROADMAP.md) — Faz 0'dan Faz 4'e geliştirme aşamaları ve her fazın zorunlu doğrulama testleri.
- **Sabit Analiz Protokolü:** [protocols/core-protocol.md](protocols/core-protocol.md) — Gündem kontratı (`AG-XX`), kanıt zorunluluğu (`[DD:SS]`), durum makinesi ve zorunlu *Verifier* öz-sorgulama adımı.
- **Alan Profili Şablonu:** [protocols/domain-profile.example.md](protocols/domain-profile.example.md) — Ekibinize özel roller, klasör bölgeleri ve sözlük tanımlamak için `protocols/domain-profile.md` olarak kopyalayıp özelleştirin (yerel `domain-profile.md` dosyası `.gitignore` kapsamındadır).

---

## Proje Durumu

Proje **Faz 0 (Mimari, Protokoller ve Klasör İskeleti)** aşamasındadır. Güncel ilerleme ve sıradaki adımlar için [docs/ROADMAP.md](docs/ROADMAP.md) belgesine göz atabilirsiniz.
