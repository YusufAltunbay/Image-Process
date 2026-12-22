# YuNet güven eşiği taraması (WIDER Face val, 3226 resim, 32982 yüz)

| Eşik | Precision | Recall | F1 | Küçük (<32) | Orta (32-96) | Büyük (>96) |
|---|---|---|---|---|---|---|
| 0.3 | 0.546 | 0.758 | 0.634 | 0.673 | 0.879 | 0.930 |
| 0.45 | 0.733 | 0.720 | 0.726 | 0.624 | 0.858 | 0.918 |
| 0.6 | 0.860 | 0.666 | 0.751 | 0.550 | 0.833 | 0.904 |
| 0.75 | 0.954 | 0.549 | 0.697 | 0.389 | 0.782 | 0.872 |

Mahremiyet için kaçırılan yüz (FN) yanlış alarmdan (FP) daha maliyetlidir:
FP sadece fazladan bir bölgeyi mozaikler, FN ise bir yüzü açıkta bırakır.

Büyük yüz geçişiyle (600 px üstü yüzler için ikinci arama) ölçüldü. Dört eşik aynı anda çalıştırıldığı için
dosyalardaki FPS değerleri tek başına çalışmadakinden düşüktür.
