# Tespit değerlendirmesi: yunet-fine

WIDER Face val, 3226 resim, 32982 yüz (IoU >= 0.5, <10px yüzler yok sayıldı)

| Metrik | Değer |
|---|---|
| Precision | 0.687 |
| Recall | 0.759 |
| F1 | 0.721 |
| FPS | 9.8 |

| Yüz boyutu | Bulunan / Toplam | Recall |
|---|---|---|
| kucuk (<32px) | 13835 / 20201 | 0.685 |
| orta (32-96px) | 8509 / 9833 | 0.865 |
| buyuk (>96px) | 2705 / 2948 | 0.918 |
