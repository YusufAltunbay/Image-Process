# Ekran tespiti ölçümü (COCO 2017 doğrulama)

Model yolov8s, giriş 960 px. 503 fotoğraf, 781 ekranlı cihaz. Bulundu: kutular en az 0.5 IoU örtüşüyor. Ortalama 117 ms/fotoğraf.

| Eşik | Bulunan cihaz | Precision | Fazladan kutu | İlgisiz fotoğrafta kutu |
|---|---|---|---|---|
| 0.15 | 561/781 (%71.8) | 0.699 | 242 | 35/300 |
| 0.25 (kullanılan) | 532/781 (%68.1) | 0.773 | 156 | 24/300 |
| 0.35 | 509/781 (%65.2) | 0.824 | 109 | 17/300 |
| 0.5 | 462/781 (%59.2) | 0.873 | 67 | 10/300 |

Kullanılan eşikte (0.25) türe ve boyuta göre:

| Grup | Bulunan | Oran |
|---|---|---|
| dizüstü | 176/231 | %76.2 |
| televizyon / monitör | 213/288 | %74.0 |
| telefon | 143/262 | %54.6 |
| küçük (<32 px) | 37/119 | %31.1 |
| orta (32-96 px) | 150/243 | %61.7 |
| büyük (>96 px) | 345/419 | %82.3 |

Modelin bulduğu ama "çok yassı/uzun" diye elenen gerçek cihaz: 6.

## Sınırlar

- COCO cihazın tamamını etiketler. Sansürlenen bölgenin ekrana ne kadar oturduğu burada ölçülmedi.
- Model COCO'nun eğitim bölümünde eğitildi; bu fotoğrafları görmedi ama türü tanıdık. Başka fotoğraflarda sonuç daha düşük olabilir.
- COCO'da tablet sınıfı ve ekranın açık olup olmadığı bilgisi yok.
- İlgisiz fotoğraflar WIDER Face'ten rastgele seçildi ve etiketsizdir; birkaçında gerçek ekran olabilir.
