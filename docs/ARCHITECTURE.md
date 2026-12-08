# MeetingCore — Sistem Mimari Anayasası

Bu belge, MeetingCore projesinin değişmez teknik sınırlarını, katman sorumluluklarını, donanım yönetimi kurallarını ve güvenlik ilkelerini tanımlar. Tüm çekirdek modüller, adaptörler ve entegre MCP istemcileri bu mimariye uymak zorundadır.

---

## 1. Temel İlke: Deterministik Motor + Bilişsel İşçi

MeetingCore, sorumlulukları kesin çizgilerle ayrılmış iki ana katmandan oluşur:

- **Deterministik Çekirdek Motor (`engine/` — Python + FastAPI + SQLite + MCP):**
  Çift kanallı ses kaydı, harici ses yükleme, sessizlik kırpma (VAD), konuşmacı ayrıştırma, ses profili (*voiceprint*) eşleştirme, metne döküm (STT), iş kuyruğu yönetimi, ortam öz-denetimi ve adaptör iletişiminden sorumludur. Bilişsel analiz, yorumlama veya özetleme yapmaz.
- **Bilişsel İşçi (MCP Clients / AI Agents veya Opsiyonel BYOK Runner):**
  Gündem çıkarma, konu dışı sohbet temizliği, açık tespiti (*Gap Analysis*), öz-sorgulama (*Verifier*) ve taslak rapor üretimi bu katmanda yürütülür. Her analiz öncesi `protocols/core-protocol.md` ve varsa yerel `protocols/domain-profile.md` dosyalarını okumak zorundadır.

---

## 2. Katmanlı Mimari (Tauri v2 + Python Sidecar)

### 2.1 Masaüstü Kabuğu (`apps/desktop/` — Tauri v2 + React/TypeScript)
- Pencere ve sistem tepsisi (*System Tray*) yönetimini sağlar.
- BYOK API anahtarlarını işletim sisteminin yerel anahtarlığında (*Windows Credential Manager*, *macOS Keychain*, *Linux Secret Service*) şifreli olarak saklar.
- Açılışta Python çekirdek motorunu yan süreç (*sidecar*) olarak başlatır; kapanışta tüm alt süreçleri ve aktif ses kayıt kanallarını yetim süreç bırakmadan güvenli biçimde sonlandırır.
- Aynı arayüzün sadeleştirilmiş `/remote` rotası yerel ağda (LAN) mobil PWA kumanda olarak servis edilir (kayıt başlatma/duraklatma/durdurma ve canlı gündem zaman damgası / *Chapter Marker*).

### 2.2 Çekirdek Motor (`engine/` — Python + FastAPI + SQLite + MCP)
- **API ve Yaşam Döngüsü (`engine/api/`):**
  Masaüstü kabuğu ve `/remote` LAN PWA istemcisi için yerel HTTP ve WebSocket uçlarını sunar. Açılışta *Preflight Self-Check* raporunu üretir.
- **Ses Kayıt ve İşleme Hattı (`engine/audio/`):**
  - Canlı toplantılarda çift kanallı kayıt: Kanal 1 (Oda Mikrofonu) + Kanal 2 (Sistem Sesi / WASAPI Loopback). Veri kaybını önlemek için kayıtlar diske parçalı (*chunked*) yazılır.
  - Harici ses dosyalarının (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`) sürükle-bırak ile yüklenip aynı işleme hattından geçirilmesi desteklenir.
  - İşleme sırası: `Silero VAD` -> `WhisperX / faster-whisper` -> `ECAPA-TDNN` ses profili eşleştirme.
  - Ses vektörü (*voiceprint*) çıkarımı ham veya hafif filtrelenmiş sesten; STT ise gürültüsü temizlenmiş sesten yapılır.
- **İş Kuyruğu (`engine/queue/`):**
  - SQLite tabanlı kalıcı durum makinesi:
    `RECORDING` -> `PAUSED` -> `QUEUED` -> `PROCESSING_AUDIO` -> `READY_FOR_AGENT` -> `ANALYZING` -> `STAGING_READY` / `CANCELLED`.
  - Birden fazla kayıt sıraya alınabilir. Aktif işleme durdurulduğunda alt süreç temiz biçimde sonlandırılır ve ham ses dosyası korunur.
- **Adaptör Katmanı (`engine/adapters/`):**
  Dış sistemlerle (Obsidian/Git, Discord, Slack, Notion, Jira vb.) iletişimi soyut `SourceAdapter` ve `SinkAdapter` sözleşmeleri üzerinden yürütür.
- **Bilişsel Köprü (`engine/mcp_server/` ve `engine/runners/`):**
  - **MCP Sunucusu (Birincil):** Standart Model Context Protocol (MCP) araçları üzerinden bekleyen işleri, gündem kontratlarını ve konuşmacı etiketli transkriptleri harici MCP istemcilerine / AI ajanlarına sunar.
  - **BYOK / Yerel LLM Çalıştırıcısı (Opsiyonel):** Harici bir MCP istemcisi kullanmayan veya tek tık analiz isteyen kullanıcılar için aynı protokol dosyalarını okuyarak analizi doğrudan yürütür.

---

## 3. Donanım Profilleyici (`HardwareProfiler`) ve VRAM Yönetimi

Çekirdek motor, açılışta CUDA kullanılabilirliğini, boş VRAM miktarını ve sistem RAM kapasitesini tarar (`HardwareProfiler`) ve çalışma profilini otomatik seçer:

- **Seviye 0 (CPU / Bulut — GPU Yok veya Yetersiz):**
  CPU üzerinde `faster-whisper (small, int8)` profili veya BYOK bulut STT API seçeneği önerilir.
- **Seviye 1 (4–6 GB VRAM — Ardışık Yükleme Zorunlu):**
  1. `Silero VAD` CPU üzerinde çalışarak sessiz aralıkları temizler.
  2. `faster-whisper` (`medium` veya `large-v3-turbo`, `int8`) GPU'ya yüklenir; metne döküm tamamlandığında model bellekten silinir ve bellek temizlenir (`gc.collect()` + `torch.cuda.empty_cache()`).
  3. `pyannote` / `ECAPA-TDNN` boşalan VRAM'e yüklenir; konuşmacı eşleştirmesi tamamlandığında bellek yeniden temizlenir.
  - *Değişmez Kural:* Seviye 1 profilinde birden fazla ağır ses modeli aynı anda VRAM'de tutulamaz.
- **Seviye 2 (8 GB+ VRAM):**
  `faster-whisper (large-v3, float16)` ve daha yüksek yığın (*batch*) boyutu ile çalışır.

---

## 4. Kendini Test Eden ve Sorgulayan 3 Katmanlı Sistem

MeetingCore, sessiz hataları ve halüsinasyonları engellemek için üç bağımsız öz-denetim katmanı içerir:

### a) Preflight Self-Check (Açılış Öz-Denetimi)
Uygulama ve Python sidecar motoru başlatıldığında çalışma ortamı otomatik olarak doğrulanır:
- Python sürümü, FFmpeg erişilebilirliği, ses giriş/çıkış (loopback) cihaz izinleri,
- CUDA/cuDNN durumu, boş VRAM ölçümü ve atanan `HardwareProfiler` seviyesi,
- SQLite kuyruk bütünlüğü ve adaptör klasör okuma/yazma izinleri.
Eksik veya hatalı bileşen varsa kullanıcıya net, eyleme dönüştürülebilir bir tanı raporu gösterilir.

### b) Analiz Öz-Sorgulama Döngüsü (Verifier / Critic)
Bilişsel işçi (MCP istemcisi veya BYOK çalıştırıcısı), ürettiği toplantı raporunu `_staging/` alanına yazmadan önce `protocols/core-protocol.md` içinde tanımlanan zorunlu 4 kriterli öz-denetimden geçirir:
1. Her karar, görev ve uyarıda `[DD:SS]` zaman damgası ve konuşmacı kanıtı var mı?
2. `agenda.json` içindeki tüm `AG-XX` maddeleri istisnasız bir duruma (`RESOLVED`, `OPEN_ENDED`, `SKIPPED`, `CONFLICTED`) atandı mı?
3. Muğlak ifadeler ("sonra bakarız", "düşünelim") yanlışlıkla `RESOLVED` olarak işaretlenmiş mi?
4. Ana bölgeye doğrudan yazma girişimi var mı?

Tutarsızlık tespit edilirse rapor yazılmadan önce düzeltilir; düzeltilemeyen belirsizlikler `[ÖZ-DENETİM UYARISI]` etiketiyle görünür kılınır.

### c) Geliştirme Faz Doğrulama Testleri
Her geliştirme fazı (`docs/ROADMAP.md`), kendi somut kabul ve doğrulama testini başarıyla geçmeden tamamlanmış sayılmaz ve bir sonraki faza geçilmez.

---

## 5. Değişmez Güvenlik ve Modülerlik Sınırları

1. **Hexagonal Adaptör İzolasyonu:** Çekirdek motor (`engine/api`, `engine/audio`, `engine/queue`) hiçbir harici aracı (Obsidian, Git, Discord, Slack, Notion, Jira) doğrudan tanımaz ve içe aktarmaz. Tüm dış etkileşimler `engine/adapters/` altındaki `SourceAdapter` ve `SinkAdapter` arayüzleri üzerinden gerçekleşir.
2. **Ana Bölgeye Doğrudan Yazma Yasağı:** Ne çekirdek motor ne adaptörler ne de bilişsel katman kesinleşmiş ana bölgeye (`main` dalı veya onaylı doküman klasörü) doğrudan yazamaz. Tüm çıktılar yalnızca ara/onay bölgesine (`_staging/` veya `staging/meeting-...` dalı) `status: draft` etiketiyle bırakılır.
3. **Anahtar Gizliliği:** BYOK API anahtarları düz metin yapılandırma dosyalarına, log çıktısına veya istemci durumuna kalıcı olarak yazılamaz; OS Keychain'e kaydedildikten sonra arayüze tam metin olarak geri döndürülemez.
