# YuNet güven eşiği taraması (WIDER Face val, 3226 resim, 32982 yüz)

| Eşik | Precision | Recall | F1 | Küçük (<32) | Orta (32-96) | Büyük (>96) |
|---|---|---|---|---|---|---|
| 0.3 | 0.545 | 0.757 | 0.634 | 0.673 | 0.879 | 0.927 |
| 0.45 | 0.732 | 0.719 | 0.726 | 0.624 | 0.858 | 0.913 |
| 0.6 | 0.860 | 0.666 | 0.750 | 0.550 | 0.833 | 0.900 |
| 0.75 | 0.954 | 0.548 | 0.696 | 0.388 | 0.782 | 0.864 |

Mahremiyet için kaçırılan yüz (FN) yanlış alarmdan (FP) daha maliyetlidir:
FP sadece fazladan bir bölgeyi mozaikler, FN ise bir yüzü açıkta bırakır.
