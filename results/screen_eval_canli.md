# Ekran tespiti ölçümü (COCO 2017 doğrulama)

Model yolov8s, giriş 640 px. 503 fotoğraf, 781 ekranlı cihaz. Bulundu: kutular en az 0.5 IoU örtüşüyor. Ortalama 62 ms/fotoğraf.

| Eşik | Bulunan cihaz | Precision | Fazladan kutu | İlgisiz fotoğrafta kutu |
|---|---|---|---|---|
| 0.25 (kullanılan) | 512/781 (%65.6) | 0.799 | 129 | 18/300 |

Kullanılan eşikte (0.25) türe ve boyuta göre:

| Grup | Bulunan | Oran |
|---|---|---|
| dizüstü | 175/231 | %75.8 |
| televizyon / monitör | 210/288 | %72.9 |
| telefon | 127/262 | %48.5 |
| küçük (<32 px) | 23/119 | %19.3 |
| orta (32-96 px) | 142/243 | %58.4 |
| büyük (>96 px) | 347/419 | %82.8 |

Modelin bulduğu ama "çok yassı/uzun" diye elenen gerçek cihaz: 8.

## Sınırlar

- COCO cihazın tamamını etiketler. Sansürlenen bölgenin ekrana ne kadar oturduğu burada ölçülmedi.
- Model COCO'nun eğitim bölümünde eğitildi; bu fotoğrafları görmedi ama türü tanıdık. Başka fotoğraflarda sonuç daha düşük olabilir.
- COCO'da tablet sınıfı ve ekranın açık olup olmadığı bilgisi yok.
- İlgisiz fotoğraflar WIDER Face'ten rastgele seçildi ve etiketsizdir; birkaçında gerçek ekran olabilir.
