# Ekran tespiti ölçümü (COCO 2017 doğrulama)

503 fotoğraf, 781 ekranlı cihaz. Bulundu: kutular en az 0.5 IoU örtüşüyor. Ortalama 45 ms/fotoğraf.

| Eşik | Bulunan cihaz | Precision | Fazladan kutu | İlgisiz fotoğrafta kutu |
|---|---|---|---|---|
| 0.15 | 463/781 (%59.3) | 0.721 | 179 | 22/300 |
| 0.25 (kullanılan) | 432/781 (%55.3) | 0.807 | 103 | 11/300 |
| 0.35 | 415/781 (%53.1) | 0.847 | 75 | 10/300 |
| 0.5 | 366/781 (%46.9) | 0.913 | 35 | 6/300 |

Kullanılan eşikte (0.25) türe ve boyuta göre:

| Grup | Bulunan | Oran |
|---|---|---|
| dizüstü | 154/231 | %66.7 |
| televizyon / monitör | 181/288 | %62.8 |
| telefon | 97/262 | %37.0 |
| küçük (<32 px) | 10/119 | %8.4 |
| orta (32-96 px) | 107/243 | %44.0 |
| büyük (>96 px) | 315/419 | %75.2 |

Modelin bulduğu ama "çok yassı/uzun" diye elenen gerçek cihaz: 2.

## Sınırlar

- COCO cihazın tamamını etiketler. Sansürlenen bölgenin ekrana ne kadar oturduğu burada ölçülmedi.
- Model COCO'nun eğitim bölümünde eğitildi; bu fotoğrafları görmedi ama türü tanıdık. Başka fotoğraflarda sonuç daha düşük olabilir.
- COCO'da tablet sınıfı ve ekranın açık olup olmadığı bilgisi yok.
- İlgisiz fotoğraflar WIDER Face'ten rastgele seçildi ve etiketsizdir; birkaçında gerçek ekran olabilir.
