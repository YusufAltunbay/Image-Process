# Görüntülerde Mahremiyet Koruma

Görüntülerdeki hassas bölgeleri (yüz, plaka) mozaik ve bulanıklaştırmayla anonimleştirir.
Ayrıntılı plan: [PROJE_PLANI.md](PROJE_PLANI.md).

## Kurulum

```
pip install -r requirements.txt
pytest -q
```

## Anonimleştirme modülü (`anonymize/`)

Ortak arayüz (detection modülü bununla bağlanır):

```python
from anonymize import anonymize

out = anonymize(img, boxes, method="gaussian", strength=15, expand=0.2, impl="manual")
```

- `img`: NumPy dizisi, gri (H×W) veya renkli (H×W×C). Girdi değiştirilmez, kopya döner.
- `boxes`: `(x, y, w, h)` listesi, piksel, sol-üst köşe. Görüntü dışına taşanlar kırpılır.
- `strength`: mozaikte blok boyutu, filtrelerde çekirdek boyutu (çift verilirse +1 ile tek yapılır).
- `expand`: kutuyu oransal genişletir (0.2 = %20). Genişletme yalnızca burada yapılmalı, detection tarafında tekrar yapılmamalı.
- `shape`: `"rect"` (varsayılan) veya `"ellipse"` (kutuya içten teğet elips maske).
- `feather`: kenar yumuşatma, 0–1 (yarım kenara oranla; 0 = sert kenar). Yumuşatma içeri doğru geçer, kutu dışına taşmaz.
- `impl` (filtreler): `"cv"` OpenCV, `"manual"` NumPy ile elle yazılmış.

| Yöntem | Açıklama | Durum |
|---|---|---|
| `mosaic` | Blok ortalaması (elle, vektörel) | ✅ |
| `gaussian` | Gauss bulanıklaştırma, `cv` + `manual` | ✅ |
| `mean` | Ortalama (kutu) filtresi, `cv` + `manual` | ✅ |
| `median` | Medyan filtresi, `cv` + `manual` | ✅ |
| Eliptik maske (`shape`), kenar yumuşatma (`feather`) | Tüm yöntemlerde çalışır | ✅ |
| Uyarlanabilir şiddet, hareket bulanıklığı, piksel karıştırma | | ⏳ |

Notlar:
- Filtreler yalnızca kutunun kendi pikselleriyle çalışır; kutu dışından piksel sızmaz.
- `manual` Gauss, OpenCV ile en fazla ±1–2 seviye farklıdır (k≤7 için OpenCV'nin sabit çekirdekleri kullanılır); `manual` median OpenCV ile birebir aynıdır.
- `manual` median büyük çekirdekte yavaştır (200×200 bölge, k=51: ~3 sn); FPS ölçümü için `impl="cv"` kullanın.
- `impl="cv"` median, uint8 dışı görüntüde k>5 ise otomatik `manual`'a düşer.
- Elips köşeleri ve yumuşatılmış kenar pikselleri orijinali kısmen korur. Yüzü tam kapatmak için `expand` ile kutuyu büyütün (örn. 0.2–0.3); mahremiyet ölçümlerinde bu ayarı sabit tutun.
