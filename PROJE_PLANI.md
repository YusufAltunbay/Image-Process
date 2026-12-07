# Görüntülerde Mahremiyet Koruma: Mozaikleme ve Bulanıklaştırma Algoritmaları

**Ekip:** Yusuf & Ersin
**Ders:** Görüntü İşleme, Bitirme Projesi

## 1. Projenin amacı

Proje, görüntü ve videolardaki hassas bölgeleri otomatik olarak bulup anonimleştiren bir sistem geliştirmeyi hedefliyor. Hassas bölgeler yüzler, plakalar ve isterseniz metinlerdir. Anonimleştirme mozaik ve bulanıklaştırma yöntemleriyle yapılacak. Sonunda bu yöntemler hem mahremiyet hem görüntü kalitesi açısından karşılaştırılacak.

**Akademik katkı:** Yöntemlerin ne kadar koruduğu ölçülecek. Bulanıklaştırılmış bir yüz, bir yüz tanıma modeli tarafından hâlâ tanınabiliyor mu, sorusuna sayısal cevap aranacak. Projeyi sıradan bir uygulamadan ayıran kısım bu.

## 2. Sistemin bölümleri

```
Girdi (resim/video/webcam)
   → [A] Tespit: yüz (Haar, DNN/YOLO), plaka, metin (OCR)
   → [B] Anonimleştirme: mozaik, Gauss, ortalama, medyan, hareket bulanıklığı,
         uyarlanabilir (yüz boyutuna göre çekirdek), eliptik maske, kenar yumuşatma
   → [C] Değerlendirme: yeniden tanıma oranı, PSNR/SSIM (kutu içi), sızıntı kontrolü, FPS
   → [D] Arayüz: Streamlit veya PyQt, yöntem ve şiddet seçimi
```

**Teknolojiler:** Python, OpenCV, NumPy, scikit-image, `face_recognition` veya DeepFace (saldırı testi için), Streamlit, Git/GitHub.

## 3. Görev dağılımı

| Alan | Yusuf | Ersin |
|---|---|---|
| Ana sorumluluk | Tespit modülü ve video akışı | Anonimleştirme algoritmaları |
| Detay | Haar ve DNN yüz tespiti, plaka tespiti, takip (tracker), video ve webcam | Mozaik, filtreler, uyarlanabilir ve maskeli yöntemler. Filtreler hazır fonksiyonlarla ve **elle (konvolüsyon)** yazılacak |
| Değerlendirme | Tespit başarısı (precision/recall), FPS | Yeniden tanıma saldırısı, PSNR/SSIM |
| Ortak | Arayüz, rapor, sunum, demo videosu | Arayüz, rapor, sunum, demo videosu |

İki modül arasındaki bağlantı tek bir fonksiyon imzası: `anonymize(img, boxes, method, strength, **kwargs)`. İlk hafta bu birlikte sabitlenecek. Böylece paralel çalışırken kimse diğerini beklemez.

**Sözleşme ayrıntıları (uygulamada sabitlenenler):**
- `boxes`: `(x, y, w, h)` listesi, piksel, sol-üst köşe. Görüntü dışına taşan kutular kırpılır, girdi görüntü değiştirilmez.
- `strength`: mozaikte blok boyutu, filtrelerde çekirdek boyutu (çift verilirse +1), `adaptive` yönteminde kutunun kısa kenarına oran.
- Ortak seçenekler: `expand` (kutuyu oransal büyütme), `shape` (`rect`/`ellipse`), `feather` (yalnızca **dışa** doğru kenar yumuşatma, şeklin içi her zaman tam anonim), `impl` (`cv`/`manual`).
- **Kutu genişletme tek yerde yapılır:** tespit tarafı (`VideoAnonymizer(expand=0.2)`). `anonymize()` çağrısına ayrıca `expand` verilmez; verilirse kutu iki kez büyür. Deneylerde ölçüm betiği aynı değeri kullanır.
- Yöntemler: `mosaic`, `gaussian`, `mean`, `median`, `motion`, `shuffle`, `adaptive` (kayıt: `anonymize.METHODS`).

## 4. Yol haritası (12 hafta)

| Hafta | Aşama | Yusuf | Ersin | Teslim |
|---|---|---|---|---|
| 1 | Hazırlık | Literatür (tespit), GitHub reposu | Literatür (anonimleştirme, re-identification) | Proje önerisi, arayüz sözleşmesi |
| 2 | Veri | WIDER Face / LFW alt kümesi, plaka görüntüleri | Test seti (yaklaşık 200 yüz, kimlik etiketli) | Veri seti klasörü |
| 3–4 | Temel modüller | Haar ile DNN yüz tespiti | Mozaik, Gauss, ortalama, medyan (elle ve OpenCV) | Resim üzerinde çalışan v0.1 |
| 5 | Birleştirme | Çoklu yüz, kutu genişletme | Eliptik maske, kenar yumuşatma | v0.2 demo |
| 6–7 | Gelişmiş özellikler | Plaka tespiti, video ve takip | Uyarlanabilir şiddet, hareket bulanıklığı, piksel karıştırma | Video desteği |
| 8 | Ara rapor | — | — | **Ara sunum** |
| 9–10 | Deneyler | Tespit metrikleri, FPS ölçümleri | Yeniden tanıma saldırısı, şiddete göre PSNR/SSIM grafikleri | Sonuç tabloları |
| 11 | Arayüz | Streamlit (yükleme ve webcam) | Parametre panelleri, önce/sonra görünümü | Son ürün |
| 12 | Kapanış | Rapor, sunum, demo videosu | Rapor, sunum, demo videosu | **Final teslimi** |

## 5. Deney tasarımı

- **Değişkenler:** yöntem (mozaik, Gauss vb.) ve şiddet (blok boyutu 4–32, çekirdek boyutu 5–51). Blok ve çekirdek boyutları birebir karşılaştırılabilir değildir; bu yüzden eğriler yöntem başına çizilir, yöntemleri karşılaştıran ortak eksen kutu içi SSIM'dir.
- **Ölçümler:**
  - Yeniden tanıma oranı (rank-1/rank-5): düşük olması iyi. Galeri = her kimliğin ilk görüntüsü (orijinal), sorgu = kalan görüntüler (anonimleştirilmiş). Kimlik başına en az 2 görüntü gerekir. Eşit skorlar rastgele sıralanmış sayılır, gömme hatası saldırının başarısızlığı sayılıp `n_failed` ile raporlanır.
  - `relative` = anonimleştirilmiş rank-1 / anonimleştirmesiz rank-1 (taban çizgisi). Taban çizgisi şansın en fazla 2 katıysa oran anlamsızdır (NaN + uyarı).
  - **SSIM/PSNR kutu İÇİNDE** ölçülür (yüksek = görüntü daha az bozulur). Kutu dışını ölçmek anlamsızdır (dokunulmayan piksel => SSIM=1); kutu dışı yalnızca **sızıntı kontrolü** (`leak_px`) olarak doğrulanır ve her zaman 0 olmalıdır (yumuşatma payı dahil).
  - FPS (anonimleştirme süresi `ms` olarak ayrıca ölçülür).
- **Beklenen bulgu:** Küçük bloklu mozaik ve zayıf bulanıklaştırma, tanıma modellerine karşı yetersiz kalabilir. Sonuçlar bir "güvenli eşik" önerisiyle verilecek.
- **Güvenli eşik tanımı:** `relative` ≤ belirlenen sınır (varsayılan 0.1) olan ve ondan büyük **tüm** şiddetlerde de bu şartı sağlayan en küçük şiddet. Tek seferlik şans dalgalanması güvenli sayılmaz.
- **Saldırgan modeli:** Birincil saldırı hazır bir yüz tanıma modelidir (SFace veya DeepFace/ArcFace). Ek, zaman kalırsa: bulanık/mozaikli yüzlerle ince ayar yapılmış bir saldırgan (daha güçlü tehdit modeli). Hazır modelin başarısızlığı tek başına mutlak güvenlik garantisi değildir; raporda bu sınırlama belirtilecek.
- **İki ayrı deney:** (a) gerçek (etiketli) kutularla yeniden tanıma, (b) tespitçinin bulduğu kutularla. Kaçırılan yüzün etkisi yöntemin etkisiyle karışmasın diye ayrı raporlanır.
- **Grafikler:** şiddete göre tanıma oranı eğrisi, gizlilik–kalite dengesi (kutu içi SSIM'e karşı tanıma), yöntemleri karşılaştıran tablo, görsel örnek ızgarası. Hepsi `scripts/run_experiments.py` ile üretilir.

## 6. Repo yapısı

```
Image-Process/
├── detection/        (Yusuf) tespit, takip, video
├── anonymize/        (Ersin) core, mosaic, filters, motion, shuffle, adaptive
├── evaluation/       metrics, sweep, reid (Ersin), detection_metrics (Yusuf), plots
├── scripts/          run_experiments.py, download_models.py
├── run_video.py      komut satırından video/webcam
├── app.py            Streamlit arayüzü (mantık: ui/support.py)
├── data/  models/  results/  report/
├── tests/
└── requirements.txt
```

## 7. Riskler ve önlemler

- **Yan profil veya küçük yüzler tespit edilemeyebilir.** DNN tabanlı tespitçi kullanılacak ve kutular %20 genişletilecek.
- **Video kare kare işlenirse yavaş olabilir.** Tespit her N karede bir yapılacak, aradaki karelerde takipçi kullanılacak.
- **Zaman yetmeyebilir.** Plaka ve metin tespiti opsiyonel. Asıl hedef yüz anonimleştirmesi ve değerlendirme.

## 8. Çalışma düzeni

- Haftada bir kısa toplantı ve GitHub Issues üzerinden görev takibi.
- Her modül kendi branch'inde geliştirilecek, birleştirmeden önce diğer kişi inceleyecek.
- Rapor ortak bir Overleaf veya Google Docs belgesinde yazılacak.

## 9. Durum (Aralık 2026)

| Alan | Durum |
|---|---|
| Anonimleştirme yöntemleri (mozaik, Gauss, ortalama, medyan, hareket, karıştırma, uyarlanabilir), eliptik maske, dışa yumuşatma | Tamam, testli |
| Tespit (Haar, YuNet), takip, video/webcam, tespit metrikleri | Tamam (Yusuf) |
| Kalite metrikleri, sızıntı kontrolü, yeniden tanıma saldırısı, güvenli eşik, grafikler, deney betiği | Tamam; yalnızca sentetik veri ve basit referans modelle denendi |
| Gerçek yeniden tanıma ölçümü (SFace + LFW, 200 kişi, 1.497 sorgu) | Tamam (Yusuf), bulgular: `results/experiments_lfw/BULGULAR.md`. Açık: elips + yumuşatma ve etiketli (gerçek) kutularla ölçüm, bulanık yüzlerle eğitilmiş saldırgan |
| Streamlit arayüzü (`app.py`): yöntem/şiddet paneli, önce/sonra (yan yana ve anlık kaydırıcı), canlı kamera, kutu düzenleme, metrikler, video | Tamam, testli |
| Rapor, sunum, demo videosu | Yapılacak |
