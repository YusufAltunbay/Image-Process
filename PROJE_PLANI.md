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
   → [C] Değerlendirme: yeniden tanıma oranı, PSNR/SSIM, FPS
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

İki modül arasındaki bağlantı tek bir fonksiyon imzası: `anonymize(img, boxes, method, strength)`. İlk hafta bu birlikte sabitlenecek. Böylece paralel çalışırken kimse diğerini beklemez.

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

- **Değişkenler:** yöntem (mozaik, Gauss vb.) ve şiddet (blok boyutu 4–32, çekirdek boyutu 5–51).
- **Ölçümler:**
  - Yeniden tanıma oranı: düşük olması iyi.
  - SSIM (bölge dışında): yüksek olması iyi.
  - FPS.
- **Beklenen bulgu:** Küçük bloklu mozaik ve zayıf bulanıklaştırma, tanıma modellerine karşı yetersiz kalabilir. Sonuçlar bir "güvenli eşik" önerisiyle verilecek.
- **Grafikler:** şiddete göre tanıma oranı eğrisi, yöntemleri karşılaştıran tablo, görsel örnek ızgarası.

## 6. Repo yapısı

```
privacy-protect/
├── detection/      (Yusuf)
├── anonymize/      (Ersin)
├── evaluation/
├── app.py          (Streamlit)
├── data/  results/  report/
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
