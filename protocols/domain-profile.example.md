# Alan ve Ekip Profili Şablonu (Domain Profile Example)

Bu dosya, MeetingCore'u kendi ekibinize ve çalışma alanınıza uyarlamak için kullanılan nötr şablondur.
Kullanmak için bu dosyayı aynı klasörde `domain-profile.md` adıyla kopyalayıp düzenleyin.
(`protocols/domain-profile.md` dosyası `.gitignore` içindedir ve Git deposuna gönderilmez.)

---

## 1. Proje Bağlamı
- **Proje / Ekip Adı:** `[Ekip veya Proje Adı]`
- **Çalışma Alanı:** `[Örn: Ürün Geliştirme / Yazılım Mühendisliği / Araştırma / Operasyon]`
- **Ekip Büyüklüğü:** `[Örn: 4–8 kişi]`
- **Çalışma Dili:** `[Örn: Türkçe — teknik terimler İngilizce geçebilir]`

---

## 2. Ekip Üyeleri ve Roller
*(İlk kurulumda gerçek isimler, kullanıcı etiketleri ve ses profili ID'leri ile doldurulur)*
- `@Uye1` — `[Rol: örn. Ürün / Proje Yönetimi]`
- `@Uye2` — `[Rol: örn. Teknik Mimari / Geliştirme]`
- `@Uye3` — `[Rol: örn. Tasarım / Kullanıcı Deneyimi]`
- `@Uye4` — `[Rol: örn. Kalite / Test / Operasyon]`

---

## 3. Depo ve 3 Bölgeli Yapı (Obsidian + Git Örneği)
- **Kaynak Bölge (Ortak / Tartışma):** `01_Inbox_Notes/` *(Okuma yetkisi: Açık)*
- **Hedef Bölge (Ara / Onay / Staging):** `02_Staging_Drafts/` *(Yazma yetkisi: Yalnızca `status: draft` taslaklar)*
- **Ana Bölge (Kesinleşmiş Dokümanlar):** `03_Approved_Docs/` *(Yazma yetkisi: **YASAK** — yalnızca insan onayı sonrası birleştirme)*
- **Git Staging Dalı Deseni:** `staging/meeting-YYYY-MM-DD`

---

## 4. Alan Bazlı Kategoriler ve Önceliklendirme Kuralları
Gündem maddelerini gruplarken ve bağımlılık sırası kurarken şu öncelik sırasını gözet:
1. **Temel Kararlar ve Strateji:** Diğer tüm başlıkları etkileyen ön koşul kararlar.
2. **Süreç, Mimari ve Kapsam:** Temel kararlara bağlı alt sistem ve iş kuralları.
3. **Tasarım ve İçerik:** Kapsam netleştikten sonra detaylandırılacak başlıklar.
4. **Takvim, Kaynak ve Görev Dağılımı:** İş planı, sorumluluklar ve teslim tarihleri.

---

## 5. Özel Sözlük (STT Düzeltme İpuçları)
Transkriptte yanlış yazılma ihtimali yüksek ekip veya sektör terimleri bağlama göre düzeltilir (orijinal anlam bozulmadan):
- `[Terim 1]`, `[Terim 2]`, `[Terim 3]`
- Genel teknik terimler: *Roadmap, Sprint, Backlog, Staging, Merge, Branch, Release, Milestone.*
