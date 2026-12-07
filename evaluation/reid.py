"""Yeniden tanıma (re-identification) saldırısı.

Senaryo: saldırgan, kimlikleri bilinen bir galeriye (anonimleştirilmemiş yüzler) sahip.
Anonimleştirilmiş bir yüzü galeriye karşı eşleştirmeye çalışır. Rank-1 başarısı ne kadar
düşükse anonimleştirme o kadar iyi korur. "Yöntem + şiddet güvenli mi?" sorusu buradan cevaplanır.

Yüz gömme modeli (embedder) takılabilir: f(yüz_görüntüsü_BGR_uint8) -> 1B vektör.
"""
import os
import warnings

import cv2
import numpy as np
import pandas as pd

from anonymize import anonymize
from anonymize.core import clip_box


# --------------------------------------------------------------------------- veri
def load_identity_folder(root, min_images=1, max_identities=None, box_fn=None,
                         extensions=(".jpg", ".jpeg", ".png", ".bmp")):
    """root/<kimlik>/*.jpg yapısını okur. [(img, box, identity), ...] döner.

    box_fn(img) -> (x, y, w, h). Verilmezse görüntünün ortasındaki %50'lik kare alınır
    (LFW gibi hizalı yüz veri setleri için kabaca uygundur; gerçek kutu için tespitçi verin).
    Türkçe karakterli yollar için cv2.imdecode kullanılır.
    """
    samples = []
    ids = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    for ident in ids:
        files = sorted(f for f in os.listdir(os.path.join(root, ident)) if f.lower().endswith(extensions))
        if len(files) < min_images:
            continue
        if max_identities is not None and len({s[2] for s in samples}) >= max_identities:
            break
        for f in files:
            img = cv2.imdecode(np.fromfile(os.path.join(root, ident, f), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            box = box_fn(img) if box_fn else (w // 4, h // 4, w // 2, h // 2)
            samples.append((img, tuple(box), ident))
    return samples


def crop_face(img, box):
    x1, y1, x2, y2 = clip_box(box, img.shape)
    return img[y1:y2, x1:x2]


# --------------------------------------------------------------------------- gömme modelleri
def pixel_embedder(size=32):
    """Çok basit referans: gri, küçültülmüş, ortalaması çıkarılmış piksel vektörü.
    Gerçek bir yüz tanıma modeli DEĞİLDİR; yalnızca testler ve hızlı denemeler için."""
    def embed(face):
        g = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY) if face.ndim == 3 else face
        v = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
        return v - v.mean()
    return embed


def deepface_embedder(model_name="ArcFace"):
    """DeepFace gömme modeli (pip install deepface). Yüz zaten kırpılmış olduğundan tespit atlanır."""
    from deepface import DeepFace  # tembel import: kurulu olmayabilir

    def embed(face):
        r = DeepFace.represent(face, model_name=model_name, detector_backend="skip", enforce_detection=False)
        return np.asarray(r[0]["embedding"], dtype=np.float64)
    return embed


def sface_embedder(model_path):
    """OpenCV SFace (ONNX dosyası: face_recognition_sface_2021dec.onnx, OpenCV Zoo'dan indirilir)."""
    rec = cv2.FaceRecognizerSF.create(model_path, "")

    def embed(face):
        return rec.feature(cv2.resize(face, (112, 112))).ravel().astype(np.float64)
    return embed


# --------------------------------------------------------------------------- saldırı
def _unit(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v)


def _topk_prob(sims, true_idx, k):
    """Gerçek kimliğin ilk k içinde olma olasılığı; eşit skorlarda rastgele sıralama varsayılır."""
    t = sims[true_idx]
    greater = int((sims > t + 1e-12).sum())
    equal = int((np.abs(sims - t) <= 1e-12).sum())          # kendisi dahil
    return float(np.clip((k - greater) / equal, 0.0, 1.0))


class ReidAttack:
    """Galeri = her kimliğin ilk görüntüsü (orijinal). Sorgular = kalan görüntüler (anonimleştirilmiş).

    Tek görüntülük kimlikler yalnızca galerideki "çeldirici" olarak kalır.
    """

    def __init__(self, samples, embed):
        self.embed = embed
        first = {}
        self.probes = []
        for img, box, ident in samples:
            if ident not in first:
                first[ident] = (img, box)
            else:
                self.probes.append((img, box, ident))
        if not self.probes:
            raise ValueError("Her kimlik için ilk görüntü galeriye gider; sorgu için en az bir kimlikte ≥2 görüntü gerekir")
        self.ids = list(first)
        self.gallery = np.stack([_unit(embed(crop_face(img, box))) for img, box in first.values()])

    @property
    def chance(self):
        return 1.0 / len(self.ids)

    def evaluate(self, method=None, strength=16, **kwargs):
        """method=None -> anonimleştirmesiz taban çizgisi. Döner: rank1, rank5, n_probes, n_failed."""
        hits1, hits5, failed = [], [], 0
        for img, box, ident in self.probes:
            probe = img if method is None else anonymize(img, [box], method, strength, **kwargs)
            try:
                raw = np.asarray(self.embed(crop_face(probe, box)), dtype=np.float64)
                if not np.isfinite(raw).all():
                    raise ValueError("gömme sonlu değil")
                e = _unit(raw)
            except Exception:
                failed += 1
                hits1.append(0.0); hits5.append(0.0)   # tanıyamadı = saldırı başarısız
                continue
            sims = self.gallery @ e
            t = self.ids.index(ident)
            hits1.append(_topk_prob(sims, t, 1))
            hits5.append(_topk_prob(sims, t, 5))
        return {"rank1": float(np.mean(hits1)), "rank5": float(np.mean(hits5)),
                "n_probes": len(self.probes), "n_failed": failed}


def reid_sweep(attack: ReidAttack, grid, expand=0.0, method_kwargs=None) -> pd.DataFrame:
    """grid: {yöntem: [şiddetler]} (bkz. evaluation.sweep.DEFAULT_GRID).

    Sütunlar: method, strength, rank1, rank5, baseline_rank1, relative (= rank1/baseline), chance.
    relative ~ 1: yöntem korumuyor. relative ~ chance/baseline: tanıma şansa düşmüş.
    Taban çizgisi şansın en fazla 2 katıysa (model/veri bu yüzleri zaten tanıyamıyor) oran anlamsızdır:
    relative NaN olur ve uyarı verilir.
    """
    method_kwargs = method_kwargs or {}
    base = attack.evaluate()
    weak_base = base["rank1"] <= 2 * attack.chance
    if weak_base:
        warnings.warn(f"Taban çizgisi rank1={base['rank1']:.2f} şansa ({attack.chance:.2f}) çok yakın: "
                      "gömme modeli anonimleştirilmemiş yüzleri de tanıyamıyor, relative NaN olacak.")
    rows = []
    for method, strengths in grid.items():
        for s in strengths:
            kw = dict(method_kwargs.get(method, {}))
            kw.setdefault("expand", expand)
            r = attack.evaluate(method, s, **kw)
            rows.append({"method": method, "strength": s, **r, "baseline_rank1": base["rank1"],
                         "relative": float("nan") if weak_base else r["rank1"] / base["rank1"],
                         "chance": attack.chance})
    return pd.DataFrame(rows)


def safe_threshold(df: pd.DataFrame, max_relative=0.1) -> pd.DataFrame:
    """Her yöntem için "güvenli eşik": relative <= max_relative olan ve ondan büyük TÜM şiddetlerde
    de bu şart sağlanan en küçük şiddet. (Tek seferlik şans dalgalanması güvenli sayılmaz.)
    Eşik bulunamazsa veya relative NaN ise strength NaN olur. Şiddetin büyüdükçe korumanın arttığı
    (mozaik blok, çekirdek boyutu vb.) varsayılır."""
    out = []
    for method, g in df.groupby("method", sort=False):
        g = g.sort_values("strength")
        ok = (g["relative"] <= max_relative).to_numpy()          # NaN -> False
        suffix_ok = np.logical_and.accumulate(ok[::-1])[::-1]
        pick = g[suffix_ok]
        out.append({"method": method, "safe_strength": pick["strength"].iloc[0] if len(pick) else float("nan"),
                    "relative_at_safe": pick["relative"].iloc[0] if len(pick) else float("nan")})
    return pd.DataFrame(out)
