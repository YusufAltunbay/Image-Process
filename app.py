"""Mahremiyet koruma arayüzü.  Çalıştır:  streamlit run app.py"""
import hashlib
import shutil
import tempfile
import time
from contextlib import closing
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from anonymize import anonymize
from detection import get_detector
from detection.identity import DEFAULT_SFACE, DEFAULT_THRESHOLD, exempt_detector, find_exempt
from detection.video import VideoAnonymizer
from ui.compare import compare_html
from detection.yolo import screen_model
from ui.support import (BASES, FILTERS, SPECS, anonymize_video, call_args, camera_frames, decode_image, draw_boxes,
                        encode_png, final_boxes, parse_camera_source, reencode_h264, run)
from ui.support import draw_exempt, make_matcher

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Mahremiyet Koruma", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner=False)
def load_detector(name, ekey="", _exempt=None):
    """ekey: kişi hariç tutma anahtarı (referans özeti + eşik); _exempt: {'matcher', 'thr'} (önbellek anahtarına girmez)."""
    det = get_detector(name)
    if _exempt:
        det = exempt_detector(det, _exempt["matcher"], threshold=_exempt["thr"])
    return det


@st.cache_data(show_spinner=False, max_entries=8)
def detect_cached(key, det_name, ekey, _img, _exempt=None):
    """(sansürlenecek kutular, yüz bilgisi) — görüntü özeti + tespitçi anahtarıyla önbellekli, widget değişiminde tekrarlanmaz.

    Yüz bilgisi: [(kutu, benzerlik, 'açık'|'sansür')]; kişi hariç tutma kapalıysa boş.
    """
    det = load_detector(det_name.replace("yunet", "yunet-fine"), ekey, _exempt)  # fotoğrafta küçük yüzler de aranır
    ex = find_exempt(det)
    if ex:
        ex.reset()                    # bağımsız görüntü: önceki görüntünün karar belleği etkisiz
    boxes = det.detect(_img)
    return boxes, (list(ex.last["faces"]) if ex else [])


@st.cache_resource(show_spinner=False)
def build_matcher(ref_key, same_person, _blobs):
    return make_matcher(_blobs, same_person)


def bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ kenar çubuğu: parametreler
with st.sidebar:
    st.header("Parametreler")
    method = st.selectbox("Yöntem", list(SPECS), format_func=lambda m: SPECS[m].label)
    spec = SPECS[method]
    strength = st.slider(spec.strength_label, spec.lo, spec.hi, spec.default, spec.step, help=spec.help or None)

    opts = {}
    base = "gaussian"
    if method == "adaptive":
        base = st.selectbox("Altta yatan yöntem", BASES, index=BASES.index("gaussian"), format_func=lambda m: SPECS[m].label)
    target = base if method == "adaptive" else method
    if method == "mosaic":
        if st.checkbox("Yüz başına blok sayısı (uyarlanabilir)", help="Her yüzün uzun kenarında yaklaşık bu kadar blok olur; blok boyutu yok sayılır."):
            opts["blocks"] = st.slider("Blok sayısı", 2, 32, 8)
    if target in FILTERS or target == "motion":
        opts["impl"] = "manual" if st.radio("Gerçekleme", ["OpenCV", "Elle (NumPy)"], horizontal=True) != "OpenCV" else "cv"
    if target == "motion":
        opts["angle"] = st.slider("Açı (°)", 0, 180, 0, help="0 = yatay, 90 = dikey")
    if target == "shuffle":
        opts["seed"] = st.number_input("Tohum (boş = rastgele)", 0, 10**6, None,
                                       help="Tohumu bilen biri karıştırmayı geri alabilir. Yalnızca sonucu tekrarlamak için gir.")

    st.subheader("Bölge")
    expand = st.slider("Kutu genişletme", 0.0, 0.6, 0.2, 0.05, help="Tespit kutusunu oransal büyütür. Yalnızca burada uygulanır.")
    shape = st.radio("Şekil", ["rect", "ellipse"], format_func=lambda s: "Dikdörtgen" if s == "rect" else "Elips", horizontal=True)
    feather = st.slider("Kenar yumuşatma", 0.0, 0.5, 0.0, 0.05, help="Yalnızca dışa doğrudur; şeklin içi tam anonim kalır.")
    if shape == "ellipse" and feather == 0:
        st.caption("Elips köşeleri orijinal kalır; tam kapatmak için kutu genişletmeyi artırın.")

    st.subheader("Tespit")
    DETECTORS = {"yunet+plate": "Yüz + plaka", "yunet": "Yüz (YuNet)", "plate": "Yalnızca plaka",
                 "plate-classic": "Yalnızca plaka (klasik yöntem)", "haar": "Yüz (Haar)"}
    det_name = st.selectbox("Tespitçi", list(DETECTORS), format_func=DETECTORS.get,
                            help="YuNet yan profil ve küçük yüzlerde daha başarılıdır. Plaka: eğitilmiş YOLOv9 modeli. "
                                 "Klasik yöntem model kullanmaz ama gerçek fotoğraflarda çok daha zayıftır.")
    screens = st.checkbox("Açık bilgisayar / ekranları da sansürle", value=False, disabled=screen_model() is None,
                          help="YOLO ile dizüstü (laptop) ve monitör/TV kutularını bulur. "
                               "Kapalı ekranlar ve arkası dönük cihazlar sansürlenmez; emin olunamayan sansürlenir.")
    if screen_model() is None:
        st.caption("Ekran tespiti için `models/yolov8s.onnx` gerekir: `python scripts/export_yolo.py`")
    det_id = det_name + ("+screen" if screens else "")

    st.subheader("Kişiyi hariç tut")
    ref_files = st.file_uploader("Referans fotoğraf(lar): bu kişi sansürlenmez", type=["jpg", "jpeg", "png", "webp"],
                                 accept_multiple_files=True, key="ref_files",
                                 help="Kendi (veya rızası olan birinin) net, önden çekilmiş yüz fotoğrafı. Kalan herkes sansürlenir. "
                                      "Fotoğraf yalnızca bellekte işlenir, diske yazılmaz. Birden çok fotoğraf tanımayı sağlamlaştırır.")
    same_person = False
    if len(ref_files) > 1:
        same_person = st.radio("Birden çok fotoğraf", ["Her fotoğraf ayrı bir kişi", "Hepsi aynı kişi"], key="ref_mode",
                               help="Ayrı kişi: her kişi için en iyi eşleşen yüz açık bırakılır (birkaç kişiyi birden hariç tutmak için). "
                                    "Aynı kişi: fotoğraflar tanımayı sağlamlaştırır, en fazla 1 yüz açık kalır.") == "Hepsi aynı kişi"
    exempt_thr = st.slider("Eşleşme eşiği", 0.30, 0.70, DEFAULT_THRESHOLD, 0.01,
                           help="Kosinüs benzerliği. Yükselirse daha temkinli olur: yabancıyı açık bırakma riski azalır, "
                                "referans kişi daha sık sansürlenir. Önerilen: 0.40.")
    exempt = None
    if ref_files:
        if "yunet" not in det_name:
            st.warning("Kişi hariç tutma yalnızca YuNet yüz tespitçisiyle çalışır; yukarıdan 'Yüz + plaka' veya 'Yüz (YuNet)' seçin.")
        elif not DEFAULT_SFACE.exists():
            st.error("SFace modeli yok: `python scripts/download_models.py`")
        else:
            blobs = tuple((f.name, f.getvalue()) for f in ref_files)
            rkey = hashlib.md5(b"".join(hashlib.md5(b).digest() for _, b in blobs)).hexdigest()[:12] + ("s" if same_person else "d")
            matcher, notes = build_matcher(rkey, same_person, blobs)
            for level, msg in notes:
                getattr(st, level)(msg)
            if matcher is not None:
                exempt = {"matcher": matcher, "thr": exempt_thr, "key": f"{rkey}:{exempt_thr:.2f}"}
                st.caption("Referans yüz en az 64 px olmalı. Eşiğin altında kalan, 48 px'ten küçük veya belirsiz her yüz sansürlenir.")
    ekey = exempt["key"] if exempt else ""

st.title("🛡️ Görüntülerde mahremiyet koruma")
# Sekme yerine seçim düğmesi: bölüm değişince Streamlit betiği yeniden çalıştırır, canlı kamera döngüsü durur
# (st.tabs istemci tarafında geçer; kamera gizli sekmede açık kalırdı).
view = st.radio("Bölüm", ["Görüntü", "Video"], horizontal=True, label_visibility="collapsed", key="view")

# ------------------------------------------------------------------ video sekmesi
if view == "Video":
    st.write("Videoyu seçili yöntem ve parametrelerle işler (tespit her N karede bir, aradaki karelerde takip).")
    vc = st.columns(3)
    detect_every = vc[0].slider("Tespit aralığı (kare)", 1, 30, 5)
    tracker = vc[1].selectbox("Takipçi", ["template", "mil", "yok"], help="csrt/kcf OpenCV contrib gerektirir.")
    vup = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
    if vup and st.button("Videoyu işle", type="primary"):
        tmp = Path(tempfile.mkdtemp(prefix="privacy_vid_"))
        try:
            src, dst, web = tmp / ("in" + Path(vup.name).suffix), tmp / "out.mp4", tmp / "web.mp4"
            src.write_bytes(vup.getvalue())
            with st.spinner("İşleniyor..."):
                vid_det = load_detector(det_id, ekey, exempt)
                if find_exempt(vid_det):
                    find_exempt(vid_det).reset()
                stats = anonymize_video(src, dst, vid_det, method, strength, detect_every=detect_every,
                                        expand=expand, tracker=tracker, shape=shape, feather=feather, base=base, **opts)
                if stats["frames"] == 0:
                    raise OSError("Videoda okunabilir kare yok.")
                h264 = reencode_h264(dst, web)
            st.success(f"{stats['frames']} kare, {stats['fps']:.1f} FPS")
            out_bytes = (web if h264 else dst).read_bytes()
            st.video(out_bytes)
            if not h264:
                st.caption("ffmpeg bulunamadı: çıktı mp4v kodeğinde, tarayıcı oynatmayabilir; indirip açın.")
            st.download_button("Videoyu indir", out_bytes, file_name="anonim.mp4", mime="video/mp4")
        except (OSError, ValueError) as e:
            st.error(f"Video işlenemedi: {e}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

# ------------------------------------------------------------------ görüntü sekmesi
else:
    source = st.radio("Kaynak", ["Örnek görüntü", "Dosya yükle", "Kamera (canlı)"], horizontal=True)
    data, name = None, ""
    if source == "Örnek görüntü":
        samples = {p.name: p for p in sorted((ROOT / "data").glob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")}
        if samples:
            pick = samples[st.selectbox("Örnek", list(samples))]
            data, name = pick.read_bytes(), pick.name
        else:
            st.info("`data/` klasöründe örnek görüntü yok; dosya yükleyin.")
    elif source == "Dosya yükle":
        up = st.file_uploader("Görüntü", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if up:
            data, name = up.getvalue(), up.name
    else:
        cc = st.columns([2, 1, 1, 1])
        cam_src = cc[0].text_input("Kamera (indeks veya dosya yolu/URL)", "0",
                                   help="0 = ilk kamera. Kamera, uygulamanın çalıştığı bilgisayardan okunur; görüntü kaydedilmez.")
        cam_every = cc[1].slider("Tespit aralığı (kare)", 1, 15, 3, help="Aradaki karelerde kutular takip edilir.")
        mirror = cc[2].checkbox("Ayna görünümü", True)
        cam_on = cc[3].toggle("Kamerayı başlat", key="cam_on")

    img = decode_image(data) if data else None
    live = source == "Kamera (canlı)"
    if source == "Dosya yükle" and not data:
        st.info("Bir görüntü yükleyin.")
    elif data is not None and img is None:
        st.error("Görüntü okunamadı (bozuk veya boş dosya).")
    if img is not None:
        H, W = img.shape[:2]
        key = hashlib.md5(data).hexdigest()[:10]
        try:
            raw, faces_info = detect_cached(key, det_id, ekey, img, exempt)
        except Exception as e:  # model yok, OpenCV sürümü uyumsuz vb.
            st.warning(f"Tespitçi çalışmadı ({e}). Kutuları elle girin.")
            raw, faces_info = [], []
        multi = exempt is not None and len(exempt["matcher"].people) > 1
        kept = [(b, s, str(p + 1) if multi else "") for b, s, st_, p in faces_info if st_ == "açık"]   # açık bırakılan yüzler

        with st.expander(f"Tespit edilen kutular ({len(raw)}) — düzenleyebilir, satır ekleyebilirsiniz", expanded=not raw):
            df = st.data_editor(pd.DataFrame(raw, columns=["x", "y", "w", "h"]), num_rows="dynamic",
                                key=f"boxes_{key}_{det_id}_{ekey}", width="stretch")
        if exempt:
            if kept:
                st.success(f"{len(kept)} yüz referans kişiyle eşleşti ve açık bırakıldı (benzerlik "
                           f"{max(s for _, s, _ in kept):.2f}).")
            elif faces_info:
                st.info("Referans kişi bu görüntüde bulunamadı: tüm yüzler sansürlendi.")
            if faces_info:
                with st.expander("Yüz benzerlikleri (eşik ayarı için)"):
                    st.dataframe(pd.DataFrame([{"x": b[0], "y": b[1], "genişlik": b[2], "benzerlik": round(float(s), 3),
                                                "karar": d, "kişi": "" if p is None else str(p + 1)}
                                               for b, s, d, p in faces_info]), width="stretch", hide_index=True)
        boxes = final_boxes(df.values.tolist(), (H, W), expand)

        if not boxes:
            st.info("Anonimleştirilecek kutu yok. Tespit edilemediyse yukarıdaki tabloya (x, y, w, h) ekleyin.")
        slow = opts.get("impl") == "manual" and (target in ("median",) or method == "adaptive")
        with st.spinner("Elle (NumPy) gerçekleme büyük görüntüde yavaş olabilir..." if slow else "İşleniyor..."):
            res = run(img, boxes, method, strength, shape=shape, feather=feather, base=base, **opts)

        shown = draw_exempt(res["out"], kept) if kept else res["out"]   # etiket yalnızca ekranda; indirilen PNG temiz
        t1, t2, t3 = st.tabs(["Yan yana", "Kaydırıcı", "Kutular"])
        with t1:
            a, b = st.columns(2)
            a.image(bgr2rgb(img), caption="Önce", width="stretch")
            b.image(bgr2rgb(shown), caption="Sonra", width="stretch")
        with t2:
            st.html(compare_html(img, shown), unsafe_allow_javascript=True)
            st.caption("Çubuğu sürükleyin: sol sansürsüz, sağ sansürlü (sürüklerken anında güncellenir).")
        with t3:
            boxed = draw_boxes(img, boxes)
            if kept:
                boxed = draw_exempt(boxed, kept)
            st.image(bgr2rgb(boxed), caption="Anonimleştirilen bölgeler (yeşil, genişletme uygulanmış)"
                     + ("; açık bırakılan kişi (turuncu)" if kept else ""), width="stretch")

        c = st.columns(5)
        c[0].metric("Kutu sayısı", len(boxes))
        c[1].metric("Süre", f"{res['ms']:.1f} ms")
        c[2].metric("PSNR (kutu içi)", "-" if res["psnr_in"] != res["psnr_in"] else f"{res['psnr_in']:.1f} dB",
                    help="Düşük = kutu içi görüntü daha çok değişti. Değişmemiş kutu 100 dB sayılır.")
        c[3].metric("SSIM (kutu içi)", "-" if res["ssim_in"] != res["ssim_in"] else f"{res['ssim_in']:.2f}",
                    help="Düşük = kutu içi benzerlik azaldı (daha güçlü gizleme, daha çok bilgi kaybı).")
        c[4].metric("Sızıntı (px)", res["leak_px"], help="Kutu ve yumuşatma payı dışında değişen piksel sayısı; 0 olmalı.")
        if res["leak_px"]:
            st.error("Kutu dışında piksel değişti!")
        st.download_button("Sonucu indir (PNG)", encode_png(res["out"]), file_name=f"anonim_{Path(name).stem}.png", mime="image/png")

    if live:
        if not cam_on:
            st.info("Başlatmak için **Kamerayı başlat**'ı açın: solda sansürsüz, sağda sansürlü canlı görüntü. "
                    "Görüntü bu bilgisayardaki kameradan okunur, kaydedilmez.")
        else:
            s_l, kw_l = call_args(method, strength, shape=shape, feather=feather, base=base, **opts)
            live_det = {"plate": "plate-fast", "yunet+plate": "yunet+plate-fast"}.get(det_name, det_name) + ("+screen-fast" if screens else "")
            live_detector = load_detector(live_det, ekey, exempt)
            live_ex = find_exempt(live_detector)
            if live_ex:
                live_ex.reset()
            va = VideoAnonymizer(live_detector, lambda f, b: anonymize(f, b, method, s_l, **kw_l),
                                 detect_every=cam_every, expand=expand, tracker="template")
            cl, cr = st.columns(2)
            cl.caption("Sansürsüz")
            cr.caption("Sansürlü")
            lph, rph, info = cl.empty(), cr.empty(), st.empty()
            n, t_last = 0, time.perf_counter()
            try:
                with closing(camera_frames(parse_camera_source(cam_src), mirror)) as frames:
                    for frame in frames:  # bir widget değişince Streamlit betiği keser; kamera finally ile bırakılır
                        out = va.process(frame)
                        if live_ex and live_ex.last["exempt"]:
                            tags = [str(p + 1) if len(live_ex.matcher.people) > 1 else "" for p in live_ex.last["exempt_people"]]
                            out = draw_exempt(out, [(b, s, t) for (b, s), t in zip(live_ex.last["exempt"], tags)])
                        lph.image(frame, channels="BGR", output_format="JPEG", width="stretch")
                        rph.image(out, channels="BGR", output_format="JPEG", width="stretch")
                        n += 1
                        if n % 10 == 0:
                            now = time.perf_counter()
                            info.caption(f"{10 / (now - t_last):.1f} FPS · {len(va.boxes)} kutu")
                            t_last = now
                st.info("Kamera akışı bitti.")
            except OSError as e:
                st.error(f"{e}. Başka bir uygulama kamerayı kullanıyor olabilir veya indeks yanlış.")
