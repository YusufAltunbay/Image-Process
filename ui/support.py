"""Streamlit arayüzünün mantığı (Streamlit'ten bağımsız, test edilebilir)."""
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

from anonymize import METHODS, anonymize
from anonymize.params import FILTERS, call_args  # noqa: F401 (yeniden dışa aktarım)
from detection.boxes import prepare_boxes
from detection.video import VideoAnonymizer, process_video
from evaluation.metrics import box_metrics

BASES = ("mosaic", "gaussian", "mean", "median", "motion", "shuffle")


@dataclass(frozen=True)
class Spec:
    label: str
    strength_label: str
    lo: float
    hi: float
    step: float
    default: float
    help: str = ""


SPECS = {
    "mosaic": Spec("Mozaik", "Blok boyutu (px)", 2, 64, 1, 16, "Küçük blok = detay korunur (zayıf gizleme)."),
    "gaussian": Spec("Gauss bulanıklığı", "Çekirdek boyutu (px)", 3, 101, 2, 31, "Çekirdek tek sayıdır."),
    "mean": Spec("Ortalama (kutu) filtresi", "Çekirdek boyutu (px)", 3, 101, 2, 31),
    "median": Spec("Medyan filtresi", "Çekirdek boyutu (px)", 3, 101, 2, 31, "Elle (manual) gerçekleme büyük çekirdekte yavaştır."),
    "motion": Spec("Hareket bulanıklığı", "Çizgi uzunluğu (px)", 3, 101, 2, 31),
    "shuffle": Spec("Piksel karıştırma", "Blok boyutu (px)", 2, 64, 1, 8,
                    "Bloktaki piksel değerleri korunur; tek başına güçlü mahremiyet sağlamaz."),
    "adaptive": Spec("Uyarlanabilir (yüz boyutuna göre)", "Kısa kenara oran", 0.05, 0.6, 0.01, 0.2,
                     "Her kutu için şiddet = oran × kısa kenar; büyük yüz büyük çekirdek alır."),
}
assert set(SPECS) == set(METHODS), "SPECS ve anonymize.METHODS uyumsuz"


def decode_image(data: bytes):
    """Bayt dizisinden BGR (3 kanal) görüntü; çözülemezse None."""
    if not data:
        return None
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_png(img) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("PNG kodlanamadı")
    return buf.tobytes()


def clean_boxes(rows, shape_hw):
    """Tablodan gelen (x, y, w, h) satırlarını int'e çevirir; geçersiz/boş/NaN satırları atar."""
    out = []
    for r in rows:
        try:
            x, y, w, h = (int(round(float(v))) for v in r)
        except (TypeError, ValueError):
            continue
        if w > 0 and h > 0:
            out.append((x, y, w, h))
    return out


def final_boxes(raw_boxes, shape_hw, expand):
    """Ham kutuları birleştirir, genişletir ve kırpar. Kutu genişletme SADECE burada yapılır;
    anonymize() çağrısına ayrıca expand verilmez (çift genişleme olmasın)."""
    h, w = shape_hw
    return prepare_boxes(clean_boxes(raw_boxes, shape_hw), w, h, expand)


def run(img, boxes, method, strength, **opts):
    """Anonimleştirir ve ölçer. boxes: final_boxes çıktısı (zaten genişletilmiş).
    Döner: {"out", "ms", "psnr_in", "ssim_in", "ssim_full", "leak_px"}."""
    s, kw = call_args(method, strength, **opts)
    t0 = time.perf_counter()
    out = anonymize(img, boxes, method, s, **kw)
    ms = (time.perf_counter() - t0) * 1000
    m = box_metrics(img, out, boxes, 0.0, kw["feather"], full_ssim=False, shape=kw["shape"]) if boxes else \
        {"psnr_in": float("nan"), "ssim_in": float("nan"), "ssim_full": float("nan"), "leak_px": 0}
    return {"out": out, "ms": ms, **m}


def draw_boxes(img, boxes, color=(60, 200, 60)):
    out = img.copy()
    t = max(2, round(max(img.shape[:2]) / 400))
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, t)
    return out


def make_matcher(blobs, same_person=False):
    """Referans fotoğraf baytlarından [(ad, bayt)] FaceMatcher kurar. (matcher | None, [(düzey, mesaj)]).

    same_person=False (varsayılan): her fotoğraf AYRI bir kişidir, hepsi açık bırakılır (her kişi için en iyi
    eşleşen yüz). same_person=True: tüm fotoğraflar aynı kişinin (tanımayı sağlamlaştırır); en fazla 1 yüz açık kalır.
    Fotoğraflar yalnızca bellekte işlenir, diske yazılmaz. Okunamayan/yüzsüz/çok küçük referans mesajla atlanır.
    """
    from detection.identity import FaceMatcher
    from detection.yunet import YuNetFaceDetector
    notes = []
    matcher = FaceMatcher(YuNetFaceDetector())
    for fname, blob in blobs:
        img = decode_image(blob)
        if img is None:
            notes.append(("error", f"{fname}: görüntü okunamadı."))
            continue
        person = 0 if same_person else len(matcher.people)
        try:
            n, _ = matcher.add_reference(img, person)
        except ValueError as e:
            notes.append(("error", f"{fname}: {e}"))
            continue
        who = f" (kişi {person + 1})" if not same_person and len(blobs) > 1 else ""
        notes.append(("warning", f"{fname}: {n} yüz bulundu, en büyüğü referans alındı{who}.") if n > 1
                     else ("success", f"{fname}: referans yüz alındı{who}."))
    return (matcher if matcher.refs else None), notes


def draw_exempt(img, items, color=(0, 140, 255), label="acik"):
    """Açık bırakılan (sansürlenmeyen) yüzleri turuncu (BGR) çerçeve + benzerlik etiketiyle çizer. items: [(kutu, benzerlik[, kişi no])].

    Etiket ASCII: cv2.putText Hershey fontu Türkçe karakterleri (ç, ı...) çizemez ve '?' basar."""
    out = img.copy()
    t = max(2, round(max(img.shape[:2]) / 400))
    scale = max(0.5, max(img.shape[:2]) / 900)
    for item in items:                       # (kutu, benzerlik) veya (kutu, benzerlik, etiket eki, örn. kişi no)
        (x, y, w, h), sim = item[0], item[1]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, t)
        txt = f"{label} {item[2]} {sim:.2f}" if len(item) > 2 and item[2] else f"{label} {sim:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, t // 2))
        ty = y - 6 if y - th - 10 > 0 else y + h + th + 8
        cv2.rectangle(out, (x, ty - th - 4), (x + tw + 6, ty + 4), color, -1)
        cv2.putText(out, txt, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(1, t // 2), cv2.LINE_AA)
    return out


def anonymize_video(src, dst, detector, method, strength, detect_every=5, expand=0.2, tracker="template",
                    on_frame=None, slow_detector=None, **opts):
    """Videoyu işleyip dst'ye yazar. tracker: 'template' | 'mil' | 'yok'. İstatistik döner (frames, fps, ...).
    slow_detector: daha seyrek çalışacak yavaş tespitçi (plaka, ekran).
    on_frame(): her karede çağrılır (ilerleme); istisna fırlatırsa işlem durur.
    Kutu genişletme VideoAnonymizer'da yapılır (anonymize'a expand verilmez)."""
    s, kw = call_args(method, strength, **opts)

    def process(frame, boxes):
        if on_frame:
            on_frame()
        return anonymize(frame, boxes, method, s, **kw)
    va = VideoAnonymizer(detector, process,
                         detect_every=detect_every, expand=expand, use_tracker=tracker != "yok",
                         tracker="template" if tracker == "yok" else tracker, slow_detector=slow_detector)
    return process_video(str(src), str(dst), va)


def reencode_h264(src, dst, audio_from=None) -> bool:
    """ffmpeg varsa videoyu tarayıcıların oynatabildiği H.264'e çevirir (OpenCV mp4v yazar, tarayıcı oynatmaz).
    audio_from: verilirse o dosyanın sesi (varsa) eklenir; verilmezse çıktı sessizdir.
    Başarılıysa True; ffmpeg yoksa/başarısızsa False (dst yazılmaz)."""
    exe = shutil.which("ffmpeg")
    if not exe:
        return False
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src),
           *(["-i", str(audio_from), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac"] if audio_from else ["-an"]),
           "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",  # yuv420p tek sayılı boyutu kabul etmez
           "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(dst)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)
    except (subprocess.SubprocessError, OSError):
        return False
    return True


def has_audio(path) -> bool:
    """Dosyada ses izi var mı? ffmpeg yoksa False."""
    exe = shutil.which("ffmpeg")
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "-hide_banner", "-i", str(path)], capture_output=True, timeout=60)
    except (subprocess.SubprocessError, OSError):
        return False
    return b"Audio:" in r.stderr


def parse_camera_source(text):
    """'0' -> 0 (kamera indeksi); başka bir şey (dosya yolu, rtsp:// URL) olduğu gibi döner."""
    t = str(text).strip()
    return int(t) if t.isdigit() else t


def camera_frames(source=0, mirror=False, max_width=960, max_frames=None):
    """Kameradan (veya video dosyasından/URL'den) kare üreten üreteç. Bitince/kapatılınca kamerayı bırakır.
    max_width'ten geniş kareler orantılı küçültülür (canlı işleme hızı için). Açılamazsa OSError."""
    cap = None
    if isinstance(source, int) and sys.platform == "win32":  # varsayılan arka uç (MSMF) kamerayı çok geç açabiliyor
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise OSError(f"Kamera/video açılamadı: {source}")
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # gecikmeyi azalt
        n = 0
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if max_width and w > max_width:
                frame = cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
            yield cv2.flip(frame, 1) if mirror else frame
            n += 1
    finally:
        cap.release()
