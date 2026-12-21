"""Kişi hariç tutma: "beni sansürleme, kalan herkesi sansürle".

Referans fotoğraf(lar)dan SFace gömmesi alınır; her tespit edilen yüz bununla karşılaştırılır ve eşleşen
yüz sansür listesinden çıkarılır. Birden çok kişi tanımlanabilir (her kişi için en iyi eşleşen yüz açık kalır). Her şey yerelde, bellekte yapılır: referans fotoğraf diske yazılmaz.

Mahremiyet yönü: yanlış kabul (bir yabancıyı açık bırakmak) yanlış redden (kullanıcıyı sansürlemek) çok
daha kötüdür. Bu yüzden belirsiz her durum SANSÜRLENİR: eşleşmeyen, hizalanamayan, gömmesi alınamayan,
tanıma hatası veren yüzler ve (varsayılan olarak) en iyi eşleşmeden fazlası.

Boyut kapıları (gerçek yabancı çiftleri 15-23 px'lik küçük yüzlerde 0.40-0.57 benzerlik verdi): ADAY yüz
`min_face` pikselden küçükse asla açık bırakılmaz; REFERANS yüz `MIN_REF_FACE` pikselden küçük ya da düşük
skorluysa reddedilir. Büyük (>= 40 px) yüzlerde yabancı benzerliği ölçümlerde <= 0.31 kaldı.

Eşik: kosinüs benzerliği. OpenCV'nin SFace için önerdiği 0.363'ün biraz üstü (0.40) varsayılandır.
Videoda kullanıcı poz değiştirince benzerlik düşüp yüz kısa süre sansürlenmesin diye iki eşikli (histerezis)
karar kullanılır: bir önceki tespitte açık bırakılmış yüzle örtüşen yüz, daha düşük "tutma" eşiğiyle
(`keep_ratio` × eşik) açık kalır.
"""
from pathlib import Path

import cv2
import numpy as np

from .base import Box, Detector
from .boxes import iou
from .paths import cv_safe_path
from .yunet import YuNetFaceDetector

DEFAULT_SFACE = Path(__file__).resolve().parent.parent / "models" / "face_recognition_sface_2021dec.onnx"
DEFAULT_THRESHOLD = 0.40
DEFAULT_KEEP_RATIO = 0.8
DEFAULT_MIN_FACE = 48      # bundan dar aday yüz hiçbir zaman açık bırakılmaz (px)
MIN_REF_FACE = 64          # referans yüz genişliği en az (px)
MIN_REF_SCORE = 0.7        # referans yüz tespit skoru en az


def _unit(v) -> np.ndarray | None:
    v = np.asarray(v, dtype=np.float64).ravel()
    n = np.linalg.norm(v)
    return v / n if np.isfinite(n) and n > 1e-12 and np.isfinite(v).all() else None


class FaceMatcher:
    """Referans yüzleri tutar. Her referans bir KİŞİYE (person) aittir: aynı kişinin birden çok fotoğrafı aynı
    `person` numarasıyla eklenir (tanımayı sağlamlaştırır), farklı kişiler farklı numarayla eklenir."""

    def __init__(self, face_detector: YuNetFaceDetector, sface_path: str | Path = DEFAULT_SFACE):
        sface_path = Path(sface_path)
        if not sface_path.exists():
            raise FileNotFoundError(f"SFace modeli bulunamadı: {sface_path}. scripts/download_models.py çalıştırın.")
        self.detector = face_detector
        self.recognizer = cv2.FaceRecognizerSF.create(cv_safe_path(sface_path), "")
        self.refs: list[np.ndarray] = []
        self.owner: list[int] = []          # refs[i] hangi kişiye ait

    @property
    def people(self) -> list[int]:
        return sorted(set(self.owner))

    def embed(self, img: np.ndarray, row: np.ndarray) -> np.ndarray | None:
        """Hizalanmış yüzün birim gömmesi; alınamazsa None (çağıran bunu 'eşleşmedi' sayar)."""
        try:
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img[..., :3]
            return _unit(self.recognizer.feature(self.recognizer.alignCrop(bgr, row)))
        except cv2.error:
            return None

    def add_reference(self, img: np.ndarray, person: int = 0) -> tuple[int, int]:
        """Referans fotoğraftaki EN BÜYÜK yüzü `person` numaralı kişiye ekler.

        (bulunan yüz sayısı, eklenen yüzün kutu alanı) döner. Yüz bulunamazsa/çok küçükse/net değilse ValueError.
        Birden çok yüz varsa en büyüğü alınır (arayüz bunu kullanıcıya söyler).
        """
        rows = self.detector.detect_rows(img)
        if not rows:
            raise ValueError("Referans fotoğrafta yüz bulunamadı.")
        row = max(rows, key=lambda r: float(r[2]) * float(r[3]))
        if min(float(row[2]), float(row[3])) < MIN_REF_FACE:
            raise ValueError(f"Referans yüz çok küçük ({int(min(row[2], row[3]))} px); en az {MIN_REF_FACE} px olmalı. "
                             "Yüzün daha yakın/büyük olduğu bir fotoğraf yükleyin.")
        if float(row[14]) < MIN_REF_SCORE:
            raise ValueError("Referans yüz net değil (düşük tespit güveni); daha net, önden çekilmiş bir fotoğraf yükleyin.")
        e = self.embed(img, row)
        if e is None:
            raise ValueError("Referans yüzden gömme alınamadı (yüz çok küçük veya bozuk).")
        self.refs.append(e)
        self.owner.append(int(person))
        return len(rows), int(float(row[2]) * float(row[3]))

    def similarities(self, emb: np.ndarray | None) -> dict[int, float]:
        """Kişi -> o kişinin referanslarına en iyi kosinüs benzerliği. Gömme yoksa -1."""
        out = {p: -1.0 for p in self.people}
        if emb is None:
            return out
        for r, p in zip(self.refs, self.owner):
            out[p] = max(out[p], float(r @ emb))
        return out

    def similarity(self, emb: np.ndarray | None) -> float:
        """Tüm referanslara en iyi kosinüs benzerliği; referans yok ya da gömme yoksa -1."""
        return max(self.similarities(emb).values(), default=-1.0)


class ExemptFaceDetector(Detector):
    """YuNet yüz tespitçisini sarar; referans kişi(ler)le eşleşen yüzler DÖNMEZ (sansürlenmez).

    Her kişi için en fazla `max_per_person` (varsayılan 1) yüz açık bırakılır; bir yüz en fazla bir kişiye
    sayılır. Aynı kişiye birden çok yüz eşleşirse yalnızca en iyisi açık kalır (fazlası şüphelidir).
    """

    name = "yunet-exempt"

    def __init__(self, face_detector: YuNetFaceDetector, matcher: FaceMatcher, threshold: float = DEFAULT_THRESHOLD,
                 keep_ratio: float = DEFAULT_KEEP_RATIO, max_per_person: int | None = 1, min_face: int = DEFAULT_MIN_FACE):
        self.face_detector = face_detector
        self.matcher = matcher
        self.threshold = threshold
        self.keep_ratio = keep_ratio
        self.max_per_person = max_per_person
        self.min_face = min_face
        self._prev_exempt: list[tuple[Box, int]] = []     # (kutu, kişi)
        self.last: dict = {"censor": [], "exempt": [], "exempt_people": [], "faces": []}

    def reset(self):
        """Videoda yeni bir klibe geçerken önceki karar belleğini temizler."""
        self._prev_exempt = []

    def analyze(self, img: np.ndarray, reset: bool = False) -> dict:
        """{'censor': [kutu], 'exempt': [(kutu, benzerlik)], 'exempt_people': [kişi],
        'faces': [(kutu, benzerlik, 'açık'|'sansür', kişi|None)]}.

        reset=True: önceki karar belleğini (histerezis) temizler; bağımsız tek görüntüler için kullanın.
        """
        if reset:
            self.reset()
        h, w = img.shape[:2]
        cands = []                                  # (kutu, {kişi: benzerlik})
        for row in self.face_detector.detect_rows(img):
            box = YuNetFaceDetector.row_box(row, w, h)
            if box is None:
                continue
            cands.append((box, self.matcher.similarities(self.matcher.embed(img, row))))
        keep_thr = self.threshold * self.keep_ratio
        pairs = []                                  # (benzerlik, yüz, kişi): eşiği geçen adaylar
        for fi, (box, sims) in enumerate(cands):
            if min(box[2], box[3]) < self.min_face:      # çok küçük yüz: güvenilmez benzerlik, her zaman sansürle
                continue
            for person, s in sims.items():
                was = any(pp == person and iou(box, pb) > 0.3 for pb, pp in self._prev_exempt)
                if s >= self.threshold or (was and s >= keep_thr):
                    pairs.append((s, fi, person))
        pairs.sort(key=lambda t: -t[0])
        taken: dict[int, tuple[int, float]] = {}    # yüz -> (kişi, benzerlik)
        count: dict[int, int] = {}
        for s, fi, person in pairs:                 # en yüksek benzerlikten başlayıp açgözlü eşleme
            if fi in taken or (self.max_per_person is not None and count.get(person, 0) >= self.max_per_person):
                continue
            taken[fi] = (person, s)
            count[person] = count.get(person, 0) + 1
        order = sorted(taken)
        exempt = [(cands[i][0], taken[i][1]) for i in order]
        people = [taken[i][0] for i in order]
        censor = [b for i, (b, _) in enumerate(cands) if i not in taken]
        self._prev_exempt = [(cands[i][0], taken[i][0]) for i in order]
        faces = []
        for i, (b, sims) in enumerate(cands):
            if i in taken:
                faces.append((b, taken[i][1], "açık", taken[i][0]))
            else:
                faces.append((b, max(sims.values(), default=-1.0), "sansür", None))
        self.last = {"censor": censor, "exempt": exempt, "exempt_people": people, "faces": faces}
        return self.last

    def detect(self, img: np.ndarray) -> list[Box]:
        return self.analyze(img)["censor"]


def exempt_detector(detector: Detector, matcher: FaceMatcher, **kwargs) -> Detector:
    """Ağaçtaki (CombinedDetector içindeki) YuNet yüz tespitçisini ExemptFaceDetector ile değiştirir.

    Plaka/ekran tespitçilerine dokunulmaz. YuNet yoksa ValueError (Haar landmark vermez, tanıma yapılamaz).
    """
    from .plate import CombinedDetector
    if isinstance(detector, YuNetFaceDetector):
        return ExemptFaceDetector(detector, matcher, **kwargs)
    if isinstance(detector, CombinedDetector):
        parts = [exempt_detector(d, matcher, **kwargs) if _has_yunet(d) else d for d in detector.detectors]
        if not any(_has_yunet(d) for d in detector.detectors):
            raise ValueError("Kişi hariç tutma için YuNet yüz tespitçisi gerekir.")
        return CombinedDetector(*parts)
    raise ValueError("Kişi hariç tutma için YuNet yüz tespitçisi gerekir.")


def _has_yunet(d: Detector) -> bool:
    from .plate import CombinedDetector
    return isinstance(d, YuNetFaceDetector) or (isinstance(d, CombinedDetector) and any(_has_yunet(x) for x in d.detectors))


def find_exempt(detector: Detector) -> ExemptFaceDetector | None:
    """Ağaçtaki ExemptFaceDetector'ı (varsa) döndürür; arayüz etiketleri için."""
    if isinstance(detector, ExemptFaceDetector):
        return detector
    for d in getattr(detector, "detectors", ()):
        r = find_exempt(d)
        if r is not None:
            return r
    return None
