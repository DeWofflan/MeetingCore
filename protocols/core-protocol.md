# MeetingCore — Sabit Analiz Protokolü (Core Protocol)

Bu belge alan ve sektörden bağımsız sabit analiz kurallarını tanımlar. Tüm MCP (Model Context Protocol) istemcileri, AI ajanları ve opsiyonel BYOK çalıştırıcıları her toplantı öncesi ve sonrası işlemde önce bu belgeyi, ardından varsa yerel `protocols/domain-profile.md` belgesini okumak zorundadır.

---

## Aşama 1: Toplantı Öncesi Gündem Kontratı (Pre-Meeting)

**Girdi:** Ortak bölgeden (*SourceAdapter*) toplanan ham notlar, fikirler ve mesajlar (`inbox`).

**Kurallar:**
1. Her bağımsız konuya değişmez bir kimlik ata: `AG-01`, `AG-02`, `AG-03`...
2. Aynı konuya değinen veya birbirini tekrar eden mesajları tek bir gündem maddesi altında birleştir; orijinal yazar ve kaynak referanslarını koru.
3. Maddeler arasındaki **bağımlılık (ön koşul)** ilişkilerini analiz et. Karar verilmeden diğer maddelerin tartışılamayacağı temel maddeleri üst sıraya yerleştir.
4. Her madde için net bir "Toplantıda Cevaplanması Gereken Soru" (`decision_question`) yaz.

**Zorunlu Çıktılar:**
- `agenda.md`: Ekibin toplantı sırasında takip edeceği okunabilir gündem metni.
- `agenda.json`: Aşama 3 denetimi için makine okunur yapısal kontrat:
  - `id` (`AG-XX`)
  - `title`
  - `category`
  - `priority`
  - `depends_on` (`[]`)
  - `source_refs` (`[]`)
  - `decision_question`

---

## Aşama 3: Toplantı Sonrası Analiz ve Açık Tespiti (Post-Meeting)

**Girdi:** Konuşmacı etiketli `transcript.json`, varsa `markers.json`, `agenda.json` ve yerel `domain-profile.md`.

### 1. Gürültü ve Konu Dışı Temizliği
- Selamlaşmalar, mikrofon/bağlantı sorunları, konu dışı sohbetler ve tekrar eden dolgu cümleleri analiz dışı bırakılır.

### 2. Kanıt Zorunluluğu (Grounding Rule)
- Rapordaki her karar, görev, yeni fikir ve açık uyarısı mutlaka transkriptteki **zaman damgasını (`[DD:SS]`)** ve **konuşmacı adını** taşımalıdır.
- Transkriptte açık karşılığı olmayan hiçbir çıkarım kesin karar olarak yazılamaz; varsayım veya yorum gerekiyorsa `[DOĞRULAMA GEREKLİ]` etiketiyle açıkça işaretlenir.

### 3. Gündem Durum Makinesi (Gap Analysis)
`agenda.json` içindeki her `AG-XX` maddesi aşağıdaki 4 durumdan tam olarak biriyle etiketlenir:
- `RESOLVED`: Net bir sonuca ulaşıldı; belirsizlik veya eksik sorumlu kalmadı.
- `OPEN_ENDED`: Konuşuldu ancak "sonra bakalım", "bir düşünelim", "belki öyle yaparız" gibi muğlak ifadelerle kapatıldı veya sorumlu/kriter belirsiz.
- `SKIPPED`: Gündemde yer almasına rağmen toplantıda hiç konuşulmadı.
- `CONFLICTED`: Mevcut bir kararla veya aynı toplantıda alınan başka bir kararla çelişiyor.

### 4. Standart Geçici Şema (Taslak Rapor Formatı)
Çıktı yalnızca ara/onay bölgesine (`_staging/`) yazılır ve aşağıdaki YAML ön bilgisini (frontmatter) ile 5 sabit bölüm sırasını korur:

```yaml
---
status: draft
meeting_id: "YYYY-MM-DD-01"
date: "YYYY-MM-DD"
participants: []
agenda_ref: "agenda.json"
open_items_count: 0
skipped_items_count: 0
conflicted_items_count: 0
---
```

1. **Eksik, Ucu Açık ve Çelişen Noktalar (Öncelikli Uyarı)**
   - Her `OPEN_ENDED`, `SKIPPED` ve `CONFLICTED` madde; `AG-XX` kimliği, nedeni ve varsa `[DD:SS]` + konuşmacı kanıtıyla listelenir.
2. **Alınan Kararlar**
   - `AG-XX` kimliği, net karar metni, kararın kapsamı ve `[DD:SS]` + konuşmacı kanıtı.
3. **Görev Dağılımı / Yapılacaklar Listesi**
   - Standart kontrol listesi formatı: `- [ ] @Kişi — Somut görev tanımı [DD:SS]`
4. **Yeni Fikirler**
   - Gündemde olmayıp toplantı sırasında ortaya çıkan yeni öneriler ve `[DD:SS]` + konuşmacı kanıtı.
5. **Kişi Bazlı Katkılar**
   - Her katılımcının toplantıdaki ana önerileri, üstlendiği kararlar ve aldığı görevlerin özeti.

---

## 5. Zorunlu Öz-Sorgulama (Verifier / Critic) Adımı

Üretilen taslak rapor `_staging/` alanına yazılmadan önce bilişsel işçi kendi çıktısını aşağıdaki 4 kritere göre denetlemek zorundadır:

1. **Kanıt Kontrolü:** Rapordaki her karar, görev, yeni fikir ve uyarı maddesinde geçerli bir `[DD:SS]` zaman damgası ve konuşmacı bilgisi bulunuyor mu?
2. **Tam Kapsam Kontrolü:** `agenda.json` içindeki tüm `AG-XX` maddeleri istisnasız biçimde `RESOLVED`, `OPEN_ENDED`, `SKIPPED` veya `CONFLICTED` durumlarından tam olarak birine atandı mı? Frontmatter sayaçları (`open_items_count`, `skipped_items_count`, `conflicted_items_count`) rapor gövdesiyle birebir uyuşuyor mu?
3. **Sahte Kesinlik Kontrolü:** Muğlak ifadelerle ("sonra bakarız", "deneyelim", "belki", net sorumlu yok) kapanan herhangi bir madde yanlışlıkla `RESOLVED` olarak işaretlenmiş mi?
4. **Yazma Sınırı Kontrolü:** Çıktı hedefi yalnızca ara/onay bölgesi (`_staging/` veya `staging/meeting-...` dalı) ile sınırlı mı? Kesinleşmiş ana bölgeye (`main` dalı veya onaylı doküman klasörü) herhangi bir yazma girişimi var mı?

**Eylem Kuralı:**
- İlk 3 kriterde tespit edilen hatalar çıktı yazılmadan önce doğrudan düzeltilir; transkriptten kesinleştirilemeyen noktalar `[ÖZ-DENETİM UYARISI]` etiketiyle rapora eklenir.
- 4. kriter ihlal ediliyorsa yazma işlemi derhal durdurulur ve hedef yalnızca `_staging/` alanına yönlendirilir.
