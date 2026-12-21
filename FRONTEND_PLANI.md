# Frontend planı

Dal: `feature/frontend`. Durum: ekranların hepsi ve kişi seçme tamam, sırada sunum provası.

## 1. Amaç

Sunumda hocanın önünde tek ekranda şu akış çalışsın: fotoğrafı bırak → bulunan yüz, plaka ve ekranları gör →
istemediğinin sansürünü kaldır → bu ayarın gerçekten koruyup korumadığını gör → indir.

## 2. Bugünkü arayüzün (`app.py`, Streamlit) sınırları

- Bulunan kutular fotoğrafın üstünde seçilemiyor, x/y/w/h sayılarından oluşan bir tablodan düzenleniyor.
- Kutunun yüz mü, plaka mı, ekran mı olduğu görünmüyor (`CombinedDetector` türü atıyor).
- Her ayar değişikliğinde bütün sayfa betiği baştan çalışıyor.
- LFW deneyinde bulduğumuz güvenli eşikler arayüzde hiç yer almıyor; kullanıcı işe yaramayan bir ayarı
  (örn. Gauss) uyarı görmeden seçebiliyor.
- Yaklaşık 10 ayar aynı anda açık; ilk kez gören için kalabalık.

## 3. Teknoloji önerisi

**FastAPI + düz HTML/CSS/JavaScript** (npm, derleme adımı ve CDN yok).

| Seçenek | Artı | Eksi |
|---|---|---|
| Streamlit'i güzelleştirmek | En az iş | Fotoğraf üstünde kutu seçme/çizme için özel bileşen gerekir, görünüm sınırlı |
| **FastAPI + düz JS (öneri)** | Tam kontrol, Python kodu aynen kullanılır, tek komutla açılır | Arayüzü sıfırdan yazıyoruz |
| FastAPI + React | Büyük projede düzenli | Node ve derleme adımı; bu boyutta gereksiz, Ersin'in de kurması gerekir |

Yeni bağımlılıklar: `fastapi`, `uvicorn` (testler için `httpx`). `app.py` yeni arayüz onun yaptığı her şeyi yapana
kadar durur; sunumda yedek olur. Ersin de bu sırada onun üstünde çalışmaya devam edebilir.

## 4. Ekranlar

**Fotoğraf** (ana ekran)

```
┌───────────────────────────────────────────────┬──────────────────────┐
│  Fotoğraf   Video   Canlı kamera   Sonuçlar   │                      │
├───────────────────────────────────────────────┤  Ne sansürlensin?    │
│                                               │  [x] Yüz (4)         │
│            fotoğraf                           │  [x] Plaka (1)       │
│     kutular üstünde, türüne göre renkli       │  [ ] Ekran (0)       │
│     tıkla: sansürü kaldır / geri koy          │                      │
│     sürükle: elle yeni kutu çiz               │  Yöntem  [Mozaik v]  │
│                                               │  Şiddet  ----o-----  │
│     önce/sonra kaydırıcısı                    │  Koruma: yeterli     │
│                                               │  > Gelişmiş          │
│                                               │  [ İndir ]           │
└───────────────────────────────────────────────┴──────────────────────┘
```

- **Koruma göstergesi:** değerleri `results/experiments_lfw/` ölçümlerinden gelir (mozaik ≥ 12 px, ortalama ≥ 31,
  medyan ≥ 41, karıştırma ≥ 24; Gauss ve hareket bulanıklığı denenen hiçbir şiddette güvenli değil).
  - Eşikler yaklaşık 146 px'lik yüz kutusunda ölçüldü. Gösterge bu yüzden kutu boyutuna oranlanır ve bunun
    bir tahmin olduğu yazılır.
  - Yalnızca yüz için gösterilir; plaka ve ekranda böyle bir ölçümümüz yok.
- **Gelişmiş** altında: kutu genişletme, şekil, kenar yumuşatma, elle/OpenCV gerçekleme, açı, tohum, kalite metrikleri.

**Video:** aynı ekranda açılır. Bir kare önizleme olarak gösterilir, ayar onda denenir; ardından işleme (ilerleme ve
iptal), senkron önce/sonra oynatıcı ve indirme.

**Canlı kamera:** aynı ekranda yalnızca sansürlü görüntü; özgünü "Karşılaştır" seçilince gelir. FPS ve kutu sayısı.

**Sonuçlar:** yeniden tanıma eğrileri, gizlilik–kalite grafiği, tespit başarıları. Sunumda rapordan ayrı bir
dosya açmaya gerek kalmaz.

## 5. Sunucu uçları

| Uç | İş |
|---|---|
| `POST /api/images` | Fotoğrafı alır, `image_id` döner (yalnızca bellekte, son birkaç görüntü) |
| `POST /api/images/{id}/detect` | `[{id, kind, x, y, w, h}]`, `kind`: `face`, `plate`, `screen` |
| `POST /api/images/{id}/render` | Kutular + yöntem + şiddet → sansürlü görüntü ve metrikler |
| `POST /api/videos`, `GET /api/videos/{id}` | Videoyu arka planda işler; ilerleme ve sonuç |
| `POST /api/live`, `GET /api/live/{id}/frame`, `DELETE /api/live/{id}` | Kamerayı açma/ayar değiştirme, sıradaki kare, kapatma |
| `GET /api/results` | Sonuçlar ekranının verisi, `results/` dosyalarından |
| `GET /api/config` | Yöntemler, aralıklar (`SPECS`), güvenli eşikler |

Tespit fotoğraf başına bir kez çalışır (plaka ~0,3 sn); şiddet değişince yalnızca `render` çağrılır.
İş mantığı `ui/support.py`'dan aynen kullanılır, kopyalanmaz.

**Gizlilik:** sunucu yalnızca `localhost`'u dinler, dışarıdan yazı tipi/betik yüklenmez, fotoğraflar diske yazılmaz,
videonun geçici dosyaları iş bitince silinir.

## 6. Ersin'le ortak nokta: kişi seçerek sansür (bağlandı)

Ersin'in `detection/identity.py` kodu (PR #12) `web/people.py` üzerinden kullanılır. Sağ paneldeki "Kim açık kalsın?"
bölümünden referans fotoğraf eklenir. Fotoğrafta tanınan yüzün kutusu açık gelir ve tıklanarak yine kapatılabilir;
video ve canlı kamerada tanınan yüz doğrudan atlanır. Tanıma hata verirse bütün yüzler kapalı kalır.

| Uç | İş |
|---|---|
| `GET/POST/PUT /api/people`, `DELETE /api/people/{id}` | Kişileri listeleme, ekleme, eşik ve "hepsi aynı kişi" ayarı, silme |
| `POST /api/images/{id}/match` | Fotoğrafta tanınan yüz kutuları |

## 7. Adımlar

Her adım ayrı commit, sonunda çalışan bir şey olur.

1. Sunucu iskeleti: `web/server.py`, tür bilgisi dönen tespit, `render`, testler.
2. Fotoğraf ekranı: yükleme, kutular, yöntem ve şiddet, indirme.
3. Kutuya tıklayarak aç/kapat, elle kutu çizme, önce/sonra kaydırıcısı.
4. Koruma göstergesi ve gelişmiş ayarlar.
5. Video ekranı.
6. Canlı kamera.
7. Sonuçlar ekranı.
8. Ersin'in kişi seçme özelliğini bağlama (tamam), sunum provası, README.

Vakit daralırsa 1–4 tek başına sunulabilir; video ve kamera için `app.py` kullanılır.

## 8. Açık konular

- Ekran sansürünün modeli `models/yolov8n.onnx` depoda yok; `scripts/export_yolo.py` ile üretiliyor. Dosya yoksa
  arayüzde "Ekran" seçeneği kapalı görünür ve nedeni yazar.
