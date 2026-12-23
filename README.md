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
- `feather`: kenar yumuşatma, kutunun kısa kenarına oranla (0.1 = %10; 0 = sert kenar). Yumuşatma yalnızca **dışarı** doğrudur: şeklin içi tamamen anonim kalır (yüz pikselleri açığa çıkmaz), kutunun etrafında `feather × kısa kenar` kadar bir geçiş payı değişir (`anonymize.core.affected_rect`).
- `blocks` (yalnızca `mosaic`): verilirse blok boyutu her kutu için uyarlanır (uzun kenarda ≈ `blocks` blok); `strength` yok sayılır. `min_block` en küçük blok boyutu.
- `impl` (filtreler): `"cv"` OpenCV, `"manual"` NumPy ile elle yazılmış.

| Yöntem | Açıklama | Durum |
|---|---|---|
| `mosaic` | Blok ortalaması (elle, vektörel); sabit blok (`strength`) veya yüz başına blok sayısı (`blocks`) | ✅ |
| `gaussian` | Gauss bulanıklaştırma, `cv` + `manual` | ✅ |
| `mean` | Ortalama (kutu) filtresi, `cv` + `manual` | ✅ |
| `median` | Medyan filtresi, `cv` + `manual` | ✅ |
| Eliptik maske (`shape`), kenar yumuşatma (`feather`) | Tüm yöntemlerde çalışır | ✅ |
| `motion` | Hareket bulanıklığı; `strength`=uzunluk, `angle`=derece (0 yatay, 90 dikey), `cv` + `manual` | ✅ |
| `shuffle` | Blok içi piksel karıştırma; `strength`=blok, `seed` | ✅ |
| `adaptive` | Kutu boyutuna göre şiddet: `strength`=kısa kenara oran (0.2 = %20), `base`=altta yatan yöntem | ✅ |

Notlar:
- Filtreler yalnızca kutunun kendi pikselleriyle çalışır; kutu dışından piksel sızmaz.
- `manual` Gauss, OpenCV ile en fazla ±1–2 seviye farklıdır (k≤7 için OpenCV'nin sabit çekirdekleri kullanılır); `manual` median OpenCV ile birebir aynıdır.
- `manual` median büyük çekirdekte yavaştır (200×200 bölge, k=51: ~3 sn); FPS ölçümü için `impl="cv"` kullanın.
- `impl="cv"` median, uint8 dışı görüntüde k>5 ise otomatik `manual`'a düşer.
- Elips köşeleri orijinal kalır. Kutular sırayla uygulanır ve **çakışan kutularda hiçbir kutu öncekinin anonimleştirdiği pikselleri orijinale döndürmez** (`adaptive` dahil). Yüzü tam kapatmak için `expand` ile kutuyu büyütün (örn. 0.2–0.3); mahremiyet ölçümlerinde bu ayarı sabit tutun.
- `adaptive` örneği: `anonymize(img, boxes, "adaptive", 0.2, base="gaussian", shape="ellipse", feather=0.3, expand=0.2)`. Her kutu orijinal görüntüden ayrı hesaplanır; çakışmada sonraki kutu üste yazılır.
- `shuffle` vektörel çalışır; aynı `seed` aynı sonucu verir ama sürümler arasında aynı permütasyon garanti edilmez. Arayüzler ve `run_video.py` tohumu varsayılan olarak rastgele seçer. Bloktaki piksel değerlerini korur ve seed bilinirse geri alınabilir; mahremiyet iddiası için tek başına kullanmayın.
- `manual` hareket bulanıklığı yavaştır (1080p, 400×400 kutu, k=31: ~1.4 sn); gerçek zamanlı için `impl="cv"`.

## Değerlendirme modülü (`evaluation/`)

```python
from evaluation import run_sweep, summarize, box_metrics

df = run_sweep([(img, boxes), ...], expand=0.2)   # yöntem x şiddet taraması (DEFAULT_GRID)
summarize(df)                                      # yöntem/şiddet başına ortalama
box_metrics(orig, anon, boxes, expand=0.2)         # tek görüntü için metrikler
```

| Sütun | Anlamı |
|---|---|
| `psnr_in`, `ssim_in` | **Kutu içinde** orijinal ile anonimleştirilmiş arasındaki PSNR/SSIM. Düşük = daha çok bilgi kaybı |
| `ssim_full` | Tüm görüntü SSIM'i (yardımcı) |
| `leak_px` | Kutu **dışında** değişen piksel sayısı; her zaman 0 olmalı |
| `ms` | Yalnızca anonimleştirme süresi |

Notlar:
- SSIM'i yalnızca kutu dışında ölçmek anlamsızdır (dokunulmayan piksel => 1.0); bu yüzden kalite kutu içinde, kutu dışı ise sızıntı kontrolü olarak ölçülür.
- `expand` ve `feather` değerlerini anonimleştirmede kullandığınızla aynı verin (`box_metrics(..., expand, feather)`; `run_sweep` bunu kendisi yapar), aksi halde `leak_px` > 0 görünür.
- Değişmemiş kutunun PSNR'ı 100 dB sayılır (ortalamada görünür kalsın diye). Kısa kenarı <3 piksel olan kutu için SSIM `nan`'dır ve ortalamaya girmez.
- `run_sweep(..., extra_metrics=[f])`: `f(orig, anon, boxes) -> dict` ile yeniden tanıma gibi ek metrikler eklenir.

### Yeniden tanıma saldırısı (`evaluation/reid.py`)

Saldırgan, kimlikleri bilinen **anonimleştirilmemiş** bir galeriye sahip; anonimleştirilmiş yüzü galeriyle eşleştirmeye çalışır. Rank-1 ne kadar düşükse yöntem o kadar korur.

```python
from evaluation import ReidAttack, load_identity_folder, reid_sweep, safe_threshold, DEFAULT_GRID
from evaluation import deepface_embedder          # pip install deepface  (veya sface_embedder(onnx_yolu))

samples = load_identity_folder("data/lfw", min_images=2, max_identities=100)   # data/<kimlik>/*.jpg
attack = ReidAttack(samples, deepface_embedder("ArcFace"))
df = reid_sweep(attack, DEFAULT_GRID, expand=0.2)   # rank1, rank5, baseline_rank1, relative, chance
safe_threshold(df, max_relative=0.1)                # yöntem başına "güvenli eşik"
```

- Galeri = her kimliğin ilk görüntüsü (orijinal), sorgu = kalan görüntüler (anonimleştirilmiş). Kimlik başına ≥2 görüntü gerekir; tek görüntülük kimlikler çeldirici olarak galeride kalır.
- Sorgu, **orijinal kutu** üzerinden kırpılır (`expand` kırpmayı değiştirmez).
- Gömme modeli takılabilir: `f(yüz_BGR_uint8) -> vektör`. `pixel_embedder()` yalnızca test içindir, gerçek yüz tanıma modeli değildir (Gauss ve hareket bulanıklığına karşı bunu "korumasız" gösterir). Gerçek sonuçlar için DeepFace/ArcFace veya SFace kullanın.
- Eşit skorlar rastgele sıralanmış varsayılır (şansı şişirmez). Gömme hata verirse veya sonlu değilse sorgu başarısız sayılır; `n_failed` sütununu raporlayın.
- `relative = rank1 / baseline_rank1`. Taban çizgisi şansın ≤2 katıysa `relative` NaN olur ve uyarı verilir.
- `safe_threshold`: relative ≤ eşik olan ve ondan büyük **tüm** şiddetlerde de sağlanan en küçük şiddet; bulunamazsa NaN.
- Veri setinde aynı görüntünün hem galeride hem sorguda bulunmadığından (kopya dosya) emin olun, aksi halde baseline yapay yükselir.

## Tespit ve video (`detection/`, `run_video.py`)

Yusuf'un modülü: Haar ve YuNet yüz tespiti, takip, video/webcam akışı, tespit metrikleri (`evaluation/detection_metrics.py`). Modeller `models/` altında, `python scripts/download_models.py` ile yeniden indirilir.

- **Kutu genişletme tek yerde:** `detection.boxes.prepare_boxes` kutuları %20 genişletir (`VideoAnonymizer(expand=0.2)`). Bu yüzden `anonymize(...)` çağrısında `expand` verilmez (varsayılan 0); ikisi birlikte verilirse kutu iki kez büyür.
- `run_video.py`: `--blocks` yalnızca `mosaic` yöntemine iletilir; `--shape` ve `--feather` tüm yöntemlerde çalışır (`--method gaussian --strength 15` gibi).
- **Açık bilgisayar / ekran sansürü (YOLO):** `detection/yolo.py`, COCO YOLOv8s'i `onnxruntime` ile çalıştırıp `laptop`, `tv` (monitörler) ve `cell phone` (telefon, çoğu tablet) kutularını bulur. Cihazın tamamı değil **yalnızca ekran bölgesi** sansürlenir (`screen_only=True`, `detection/screen.py`): kutu şekline ve sınıfa dayalı basit kurallar kullanılır (karşıdan görünen dizüstü: klavyenin üst kenarına kadar; klavye görünmüyorsa veya dizüstü yandansa tamamı; monitör: üst %90, telefon: tamamı; dikey duran `tv` kutusu tablet sayılıp tamamen sansürlenir; ekranı görüntüden ayrıca bulmak gerçek fotoğraflarda güvenilir çıkmadığı için denenip bırakıldı); çok yassı/uzun kutular (monitör ayağı, kaide, klavye; en-boy oranı > 3.2) atılır. Yüzle birlikte kullanmak için `get_detector("yunet+plate+screen")` (`screen` = bu YOLO tespitçisi; `plate` Yusuf'un YOLOv9 plaka modeli), `run_video.py --screens` veya arayüzde "Açık bilgisayar / ekranları da sansürle" kutusu. Model bir kez üretilir: `pip install ultralytics onnx` ve `python scripts/export_yolo.py` (→ `models/yolov8s.onnx`, 45 MB, `.gitignore`'dadır: repoya girmez, herkes kendi üretir; fotoğraf ve videoda 960 piksel girişle ~120 ms, canlı kamerada 640 pikselle (`screen-fast`) ~60 ms/kare CPU; dosya yoksa eski `yolov8n.onnx` kullanılır; ultralytics AGPL-3.0'dır, yalnızca bu dışa aktarma için gerekir). Model yoksa arayüzde kutu devre dışıdır. Güven eşiği 0.25 (kaçırmamak için). Sınırlar: COCO'da `tablet` sınıfı yok; tabletler `cell phone`/`laptop`/`tv` olarak bulunduğunda yakalanır, bulunamazsa kaçar. Kapalı ekranlar ve arkası dönük cihazlar sansürlenmez (aşağıya bakın). Duvar projeksiyonları ve COCO'nun tanımadığı ekranlar kaçabilir.
- **Küçük yüzler:** fotoğraflarda (`yunet-fine`) görüntü 2 kat büyütülüp uzaktaki yüzler de aranır. WIDER'da 32 px'ten küçük yüzlerin bulunma oranı %62'den %68'e çıkar, precision 0.733'ten 0.687'ye iner (`results/detection_eval_yunet-fine.md`). Video ve canlı kamera hız için `yunet` kullanır.
- **Video dosyalarında** kareler bir sonraki tespite kadar bekletilir; yeni bulunan yüz aradaki karelerde geriye doğru da kapatılır (`detection/video.py`). Web arayüzünde plaka ve ekran modelleri görüntü sakinken üç tespitte bir çalışır; görüntü değişince ya da takip zayıflayınca hemen çalışır.
- **Yalnızca açık ekranlar** (`detection/screen_state.py`)**:** bulunan cihazın ekranı bize dönük ve açık değilse sansürlenmez. Karar, YOLO'nun iç özelliklerini okuyan küçük bir sınıflandırıcınındır (`models/screen_on.npz`, eğitim ve ölçüm: `scripts/train_screen_state.py`). Çapraz doğrulamada açık ekranların %98'i sansürlenmeye devam ediyor, kapalı / arkası dönük / yanlış bulunan cihazların %87'si ayıklanıyor (`results/screen_state_eval.md`); emin olunamayan sansürlenir. Daha önce üretilmiş `yolov8s.onnx` için `python scripts/export_yolo.py` yeniden çalıştırılmalıdır; eski dosyada bu ayrım yapılmaz, hepsi sansürlenir.
- **Ekran ölçümü** (`scripts/download_coco_screens.py`, `scripts/eval_screens.py`, sonuç `results/screen_eval.md`)**:** COCO 2017 doğrulama setinin 503 fotoğrafındaki 781 cihazın %68'i bulunuyor (eski `yolov8n` ile %55). 96 px'ten büyüklerde oran %82, 32 px'ten küçüklerde %31; telefonda %55. Canlı kamera ayarında toplam %66 (`screen_eval_canli.md`). Ekran sansürüne tek başına güvenmeyin, kaçanları elle kutu çizerek kapatın. Fotoğraflar `data/coco/` altına iner (yaklaşık 90 MB) ve repoya girmez.
- Model dosyaları yolu `Masaüstü` gibi ASCII dışı karakter içerse bile yüklenir (`detection/paths.py`; OpenCV Windows'ta bu yolları okuyamaz).

## Kişi hariç tutma: "beni sansürleme, kalan herkesi sansürle" (`detection/identity.py`)

Referans fotoğraf(lar)dan SFace gömmesi alınır; her yüz referansla karşılaştırılır ve eşleşen yüz sansür listesinden çıkarılır, kalan herkes sansürlenir. YuNet yüz tespitçisi ve `models/face_recognition_sface_2021dec.onnx` gerekir (Haar desteklenmez: landmark vermez). Her şey yerelde, bellekte yapılır; referans fotoğraf diske yazılmaz.

```python
from detection import get_detector
from detection.identity import FaceMatcher, exempt_detector
det = get_detector("yunet+plate")                      # yüz + plaka (+screen de olur)
matcher = FaceMatcher(det.detectors[0])
matcher.add_reference(ben_img, person=0)           # kişi 0
matcher.add_reference(arkadas_img, person=1)       # kişi 1 (aynı kişinin ikinci fotoğrafı: aynı person numarası)
det = exempt_detector(det, matcher)                    # YuNet parçası kişi hariç tutan sürümle değişir
```

- **Birden çok kişi:** her kişi için en iyi eşleşen yüz açık bırakılır (`max_per_person=1`); bir yüz en fazla bir kişiye sayılır, aynı kişiye birden çok yüz eşleşirse yalnızca en iyisi açık kalır (fazlası şüphelidir). Arayüzde ve `run_video.py --exempt A.jpg B.jpg`'de varsayılan: **her fotoğraf ayrı bir kişi**, hepsi açık bırakılır; aynı kişinin birden çok fotoğrafı için "Hepsi aynı kişi" / `--exempt-same-person` (tanımayı sağlamlaştırır, en fazla 1 yüz açık kalır).
- **Arayüz:** sol panelde "Kişiyi hariç tut": referans fotoğraf(lar) yüklenir (her biri için "referans yüz alındı / yüz bulunamadı / çok küçük" mesajı), eşleşme eşiği ayarlanır. Görüntüde referans kişi turuncu çerçeve ve benzerlik etiketiyle açık bırakılır (etiket yalnızca ekranda; indirilen PNG temiz), "Yüz benzerlikleri" tablosu eşik ayarı içindir. Canlı kamera ve videoda da çalışır. Kişi hariç tutma yalnızca YuNet yüz tespitçisiyle (Yüz + plaka / Yüz) kullanılabilir.
- **Komut satırı:** `python run_video.py --source in.mp4 --output out.mp4 --exempt ben.jpg [ben2.jpg ...] [--exempt-threshold 0.40]` (canlı kamera için `--source 0 --show`).
- **Komşu kutu:** sansürlenen komşu yüzün genişletilmiş kutusu referans kişinin yüzüne taşarsa o kısım sansürlenir; komşuyu açıkta bırakmamak için kutu küçültülmez (kutu genişletmeyi azaltın).
- **Mahremiyet yönü:** yanlış kabul (bir yabancıyı açık bırakmak) yanlış redden (kullanıcıyı sansürlemek) çok daha kötüdür; belirsiz her durum **sansürlenir** (eşleşmeyen, hizalanamayan, gömmesi alınamayan yüz; varsayılan olarak en iyi eşleşmeden fazlası).
- **Eşik:** kosinüs benzerliği 0.40 (OpenCV'nin önerdiği 0.363'ün biraz üstü). Videoda poz değişince kullanıcı kısa süre sansürlenmesin diye iki eşikli karar: bir önceki tespitte açık bırakılmış yüzle örtüşen yüz 0.8×eşikle açık kalır. Bağımsız görüntüler arasında `analyze(img, reset=True)`.
- **Boyut kapıları:** yabancı çiftleri 15-23 px'lik küçük yüzlerde 0.40-0.57 benzerlik verdi (gerçek yanlış kabul ihtimali); bu yüzden 48 px'ten dar aday yüz **asla** açık bırakılmaz, 64 px'ten küçük veya düşük güvenli referans reddedilir. Eldeki 17 gerçek yüzde (>= 40 px) yabancı benzerliği <= 0.31 kaldı.
- **LFW ölçümü** (`scripts/eval_exempt_lfw.py`)**:** 500 kişinin ikişer farklı fotoğrafında 0.40 eşikle kişi %97.0 tanınıyor, yabancı çiftlerin %0.019'u (yaklaşık 5000'de 1) karışıyor; 0.45'te %95.6 ve %0.002. LFW yüzleri büyük ve çoğu önden; zor pozda tanınma daha düşüktür.
- **Sınırlar:** boyut kapılarının ölçümü küçük bir kümeyle (5-6 ayrı kimlik) ve aynı kişinin başka bir fotoğrafı olmadan yapıldı; kabaca bir tahmindir, resmî doğruluk değildir. Profil, ±30°'den fazla dönük, gözleri kapalı veya bulanık yüzde kullanıcı kolayca reddedilir (yani sansürlenir; kabul edilebilir yön). Biyometrik veridir: yalnızca kendi (veya rızası olan) kişinin fotoğrafını referans olarak kullanın.

## Deneyler ve grafikler (`scripts/run_experiments.py`, `evaluation/plots.py`)

```
python scripts/run_experiments.py --demo --quick                       # sentetik veriyle boru hattını dene
python scripts/run_experiments.py --data data/lfw --embedder sface --sface-model models/face_recognition_sface_2021dec.onnx \
       --expand 0.2 --shape ellipse --feather 0.15                     # gerçek ölçüm
```

`--out` (varsayılan `results/experiments/`) içine yazılanlar:

| Dosya | İçerik |
|---|---|
| `quality.csv`, `quality_summary.csv` | Görüntü başına / ortalama PSNR, SSIM (kutu içi), süre, `leak_px` (0 olmak zorunda; betik değilse durur) |
| `reid.csv` | Yeniden tanıma: rank-1/5, taban çizgisi, `relative`, `n_failed` |
| `safe_threshold.csv` | Yöntem başına güvenli eşik (`--max-relative`, varsayılan 0.1) |
| `reid_informed.csv`, `safe_threshold_informed.csv` | `--informed`: yöntemi bilen saldırgan (galerisini de aynı yöntemle sansürler) |
| `curves_rank1.png`, `curves_ssim.png` | Şiddete göre eğriler (yöntem başına panel; blok ve çekirdek boyutları aynı eksende karıştırılmaz) |
| `tradeoff.png` | Gizlilik–kalite dengesi: x = kutu içi SSIM, y = rank-1 (sağ-alt en iyi) |
| `grid.png` | Görsel örnek ızgarası (satır = yöntem, sütun = şiddet) |
| `results.md` | Tüm tabloların ve grafiklerin tek sayfa özeti |

- `--expand`, tespit modülündekiyle (`VideoAnonymizer(expand=0.2)`) aynı olmalı.
- `--demo`/`pixel` embedder sonuçları gerçek bir yüz tanıma modelini temsil etmez; `results.md` bunu belirtir.
- SFace modeli: [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (`face_recognition_sface_2021dec.onnx`).
- Grafik renkleri yönteme sabit bağlıdır (mosaic mavi, gaussian turuncu, ...), doğrulanmış bir paletten gelir; renk körlüğü için her yöntemin kendi işareti ve doğrudan etiketi vardır.

## Web arayüzü (`web/`)

```
python -m web          # http://localhost:8000
```

Yeni arayüz (FastAPI + düz HTML/JS, derleme adımı yok); plan: [FRONTEND_PLANI.md](FRONTEND_PLANI.md). Fotoğraf, video
ve canlı kamera aynı ekranda açılır.

- Bulunan yüz, plaka ve ekranlar fotoğrafın üstünde türüne göre renkli kutuyla gösterilir. Kutuya tıklamak sansürü
  kaldırır veya geri koyar; sürüklemek elle yeni kutu çizer.
- **Koruma göstergesi** (`ui/protection.py`): seçilen ayarı LFW deneyinin güvenli eşikleriyle (iki saldırganın sıkı olanı) karşılaştırır. Eşikler
  146 px'lik yüz kutusunda ölçüldüğü için şiddet kutu boyutuna oranlanır; sonuç bir tahmindir ve yalnızca yüz içindir.
- Fotoğraflar yalnızca bellekte tutulur (son 8 tanesi), diske yazılmaz; sunucu yalnızca `localhost`'u dinler.
- **Canlı kamera:** görüntü sunucuda sansürlenip gelir, kaydedilmez. Özgün görüntü yalnızca "Karşılaştır" veya "Özgün"
  seçilince gönderilir. Sekme kapanınca kamera 5 saniye içinde kapanır. Yüz her karede
  aranır; plaka (`plate-fast`) ve ekran modelleri arka planda çalışır, kutuları aradaki karelerde takip edilir.
- **Sonuçlar:** sağ üstteki düğme; yeniden tanıma, kalite, tespit ve kişi tanıma ölçümleri. Sayılar `results/`
  dosyalarından okunur, deney yeniden çalıştırılınca sunucuyu yeniden başlatmak yeter.
- **Kişiyi açık bırakma:** "Kişi ekle" ile referans fotoğraf verilir; o kişi fotoğrafta, videoda ve canlı kamerada
  kapatılmaz (`detection/identity.py`). Fotoğraf saklanmaz, yalnızca yüz gömmesi ve küçük yüz resmi bellekte durur.
  Canlıda yüz her karede aranır; yüzler yerinden oynamadıkça tanıma 5 karede bir yenilenir.
- **Video:** önce bir kare önizleme olarak açılır, ayar onda denenir. İşleme arka planda sürer, iptal edilebilir. Videolar
  geçici klasörde durur, yeni video açılınca (son 2 tanesi kalır) ve sunucu Ctrl+C ile kapanınca silinir
  (zorla kapatılırsa bir günden eski kalıntılar sonraki açılışta silinir). Ses varsayılan olarak eklenmez, istenirse eklenir (ffmpeg gerekir);
  tarayıcıda oynatmak için `ffmpeg` gerekir.

## Arayüz (`app.py`, Streamlit)

```
streamlit run app.py
```

- **Parametre paneli (sol):** yöntem, şiddet (yönteme göre blok/çekirdek/uzunluk/oran), gerçekleme (OpenCV veya elle), açı, tohum, mozaikte yüz başına blok sayısı, kutu genişletme, şekil (dikdörtgen/elips), kenar yumuşatma, tespitçi (YuNet/Haar).
- **Görüntü bölümü:** kaynak olarak örnek görüntü, dosya yükleme veya **canlı kamera**.
  - Önce/sonra yan yana ve kutuları gösteren görünüm. **Kaydırıcı** karşılaştırması tarayıcıda çalışır (sol sansürsüz, sağ sansürlü) ve sürüklerken anında güncellenir, bırakmayı beklemez.
  - Tespit edilen kutular tabloda düzenlenebilir, satır eklenebilir (tespit kaçırırsa elle girin). Kutu sayısı, süre, kutu içi PSNR/SSIM ve sızıntı (0 olmalı) gösterilir; sonuç PNG olarak indirilir.
- **Canlı kamera:** "Kamera (canlı)" seçip **Kamerayı başlat**'ı açın; fotoğraf çekmeden solda sansürsüz, sağda sansürlü canlı görüntü akar (FPS ve kutu sayısı altında yazar). Kaynak kutusuna kamera indeksi (`0`), bir video dosyası yolu veya akış URL'si yazılabilir. Kamera, uygulamanın çalıştığı bilgisayardan okunur (sunucu yalnızca `localhost`'ta dinler), görüntü kaydedilmez. Yan panelde bir ayarı değiştirmek canlı akışı yeni ayarla yeniden başlatır; Görüntü/Video bölümü değişince kamera kapanır.
- **Video bölümü:** yükle, "Videoyu işle" (tespit her N karede bir + takip), sonucu oynat ve indir. `ffmpeg` kuruluysa çıktı tarayıcıların oynatabildiği H.264'e çevrilir; yoksa mp4v kalır (indirip açın).
- Arayüz dışında komut satırından webcam: `python run_video.py --source 0 --show`.
- Kutu genişletme yalnızca arayüzdeki ayarla uygulanır (tespit kutularına); anonimleştirme çağrısına ayrıca verilmez.
- Yüz görüntüleri işlendiği için `.streamlit/config.toml` sunucuyu yalnızca `localhost`'ta dinletir ve kullanım istatistiğini kapatır.
- Elle (NumPy) median/adaptive büyük görüntüde yavaştır (12 MP'de onlarca saniye); günlük kullanımda OpenCV gerçeklemesini seçin.

### Bilinen sınırlamalar
- `shape="ellipse"` iken `box_metrics(..., shape="ellipse")` kaliteyi yalnızca elips içinde ölçer (köşeler dokunulmadığı için dikdörtgen ölçüm yapay yüksek çıkar); `run_sweep` ve arayüz bunu kendisi iletir.
- OpenCV 4.13'te `cv2.GaussianBlur`, çok küçük bölgelerde (yükseklik ≲ 20 px, 5×5 çekirdek) çok iş parçacıklı çalışırken bit düzeyinde belirleyici değildir (aynı girdi 13 seviyeye kadar farklı çıktı verebilir; `cv2.setNumThreads(1)` ile kaybolur). Gerçek yüz kutularını etkilemez; tam yeniden üretilebilirlik gerekiyorsa `impl="manual"` kullanın.
- `adaptive` her kutuda görüntü kopyası alır; çok sayıda kutu ve çok büyük görüntüde (düzinelerce kutu, onlarca MP) yavaşlayabilir.
- `run_video.py` artık `--strength` (ondalık), `--base`, `--angle`, `--seed`, `--impl` ve `--expand` seçeneklerini destekler (örn. `--method adaptive --strength 0.2 --base mosaic`).
