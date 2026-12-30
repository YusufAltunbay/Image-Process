import cv2
import numpy as np
import pytest

from evaluation import ReidAttack, load_identity_folder, pixel_embedder, reid_sweep, safe_threshold
from evaluation.reid import _topk_prob

RNG = np.random.default_rng(4)


def make_samples(n_ids=12, per_id=3, size=96):
    """Her kimlik: kendine özgü düşük frekanslı desen + küçük gürültü. Yüz kutusu görüntünün ortası."""
    out = []
    for i in range(n_ids):
        base = cv2.resize(RNG.integers(0, 256, (6, 6, 3), dtype=np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)
        for _ in range(per_id):
            noisy = np.clip(base.astype(int) + RNG.integers(-12, 13, base.shape), 0, 255).astype(np.uint8)
            out.append((noisy, (16, 16, 64, 64), f"id{i}"))
    return out


SAMPLES = make_samples()


def test_baseline_high_and_chance():
    a = ReidAttack(SAMPLES, pixel_embedder())
    r = a.evaluate()
    assert r["rank1"] >= 0.95 and r["n_failed"] == 0 and r["n_probes"] == 24
    assert a.chance == pytest.approx(1 / 12)


def test_strong_anonymization_drops_to_chance_and_monotonic():
    a = ReidAttack(SAMPLES, pixel_embedder())
    weak = a.evaluate("mosaic", 4)["rank1"]
    full = a.evaluate("mosaic", 64)["rank1"]          # tüm yüz tek renk => bilgi yok
    assert full == pytest.approx(a.chance, abs=0.1)
    assert weak > full
    g = [a.evaluate("gaussian", k)["rank1"] for k in (3, 15, 61)]
    assert g[0] >= g[2]


def test_ties_do_not_inflate_success():
    sims = np.zeros(10)
    assert _topk_prob(sims, 3, 1) == pytest.approx(0.1)
    assert _topk_prob(sims, 3, 5) == pytest.approx(0.5)
    sims = np.array([0.9, 0.5, 0.1]); assert _topk_prob(sims, 0, 1) == 1.0 and _topk_prob(sims, 2, 1) == 0.0


def test_failed_embedding_counts_as_miss():
    calls = {"n": 0}

    def flaky(face):
        calls["n"] += 1
        if calls["n"] > 12:
            raise RuntimeError("yüz bulunamadı")
        return pixel_embedder()(face)
    r = ReidAttack(SAMPLES, flaky).evaluate()
    assert r["n_failed"] == 24 and r["rank1"] == 0.0


def test_needs_probes():
    with pytest.raises(ValueError):
        ReidAttack([SAMPLES[0], SAMPLES[3]], pixel_embedder())     # farklı kimlikler, sorgu yok


def test_singletons_are_distractors_only():
    a = ReidAttack(SAMPLES + [(SAMPLES[0][0], SAMPLES[0][1], "tek")], pixel_embedder())
    assert len(a.ids) == 13 and len(a.probes) == 24


def test_sweep_columns_threshold_and_kwargs():
    a = ReidAttack(SAMPLES, pixel_embedder())
    df = reid_sweep(a, {"mosaic": [4, 16, 64], "gaussian": [5, 61]}, expand=0.0,
                    method_kwargs={"gaussian": {"shape": "ellipse"}})
    assert len(df) == 5 and {"rank1", "rank5", "relative", "baseline_rank1", "chance"} <= set(df.columns)
    assert (df.rank5 >= df.rank1 - 1e-9).all()
    th = safe_threshold(df, max_relative=0.2)
    m = th[th.method == "mosaic"].iloc[0]
    assert m.safe_strength == 64
    assert np.isnan(safe_threshold(df, max_relative=-1).safe_strength).all()


def test_expand_is_honored():
    a = ReidAttack(SAMPLES, pixel_embedder())
    assert a.evaluate("mosaic", 8, expand=0.3)["rank1"] <= a.evaluate("mosaic", 8)["rank1"] + 1e-9


def test_load_identity_folder_unicode_path(tmp_path):
    root = tmp_path / "Masaüstü" / "veri"
    for ident, n in (("ayşe", 3), ("tek", 1)):
        d = root / ident; d.mkdir(parents=True)
        for j in range(n):
            ok, buf = cv2.imencode(".png", SAMPLES[j][0]); buf.tofile(str(d / f"{j}.png"))
    (root / "ayşe" / "notimage.txt").write_text("x")
    s = load_identity_folder(str(root))
    assert len(s) == 4 and s[0][1] == (24, 24, 48, 48)
    assert len(load_identity_folder(str(root), min_images=2)) == 3
    assert len(load_identity_folder(str(root), max_identities=1)) == 3
    assert load_identity_folder(str(root), box_fn=lambda im: (0, 0, 10, 10))[0][1] == (0, 0, 10, 10)


def test_safe_threshold_requires_all_larger_strengths_safe():
    import pandas as pd
    df = pd.DataFrame({"method": ["m"] * 4, "strength": [10, 20, 30, 40], "relative": [0.9, 0.05, 0.5, 0.02]})
    th = safe_threshold(df, 0.1).iloc[0]
    assert th.safe_strength == 40                      # 10 değil: 20'de güvenli ama 30'da bozuluyor
    df["relative"] = [0.9, 0.5, 0.05, 0.02]
    assert safe_threshold(df, 0.1).iloc[0].safe_strength == 30


def test_weak_baseline_warns_and_gives_nan():
    rng = np.random.default_rng(9)
    s = [(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8), (16, 16, 64, 64), f"id{i // 3}") for i in range(30)]
    a = ReidAttack(s, pixel_embedder())                # bağımsız gürültü: tanıma şans düzeyinde
    with pytest.warns(UserWarning):
        df = reid_sweep(a, {"mosaic": [8]})
    assert np.isnan(df.relative).all() and np.isnan(safe_threshold(df).safe_strength).all()


def test_non_finite_embedding_counts_as_failure():
    n = {"i": 0}

    def bad(face):
        n["i"] += 1
        return np.full(4, np.inf) if n["i"] > 12 else pixel_embedder()(face)
    r = ReidAttack(SAMPLES, bad).evaluate()
    assert r["n_failed"] == 24 and r["rank1"] == 0.0


def test_full_image_embedder_gets_original_as_reference():
    """full_image embedder: sorguda anonimleştirilmiş görüntü + orijinal referans verilir."""
    calls = []

    def embed(img, box, ref):
        calls.append(img is ref)
        x, y, w, h = box
        return pixel_embedder()(img[y:y + h, x:x + w])
    embed.full_image = True
    a = ReidAttack(SAMPLES, embed)
    assert all(calls)              # galeri: görüntü = referans
    calls.clear()
    a.evaluate("mosaic", 8)
    assert calls and not any(calls)  # sorgu: anonim görüntü != orijinal referans


def test_informed_attacker_anonymizes_gallery_too():
    from scripts.run_experiments import demo_samples
    attack = ReidAttack(demo_samples(n_ids=12), pixel_embedder())
    plain, informed = attack.evaluate("mosaic", 24), attack.evaluate("mosaic", 24, informed=True)
    assert informed["rank1"] >= plain["rank1"] and informed["n_failed"] == 0
    assert attack.evaluate(informed=True) == attack.evaluate()              # sansür yoksa fark yok
    gallery = attack.gallery.copy()
    attack.evaluate("gaussian", 31, informed=True)
    assert (attack.gallery == gallery).all()                                # sonraki ölçümü bozmaz


def test_informed_attacker_does_not_know_shuffle_seed(monkeypatch):
    import evaluation.reid as reid
    from scripts.run_experiments import demo_samples
    seeds, real = [], reid.anonymize
    monkeypatch.setattr(reid, "anonymize", lambda *a, **k: seeds.append(k.get("seed")) or real(*a, **k))
    attack = ReidAttack(demo_samples(n_ids=4), pixel_embedder())
    attack.evaluate("shuffle", 8, informed=True)
    assert len(set(seeds[:4])) == 1 and len(set(seeds)) == 1 + len(attack.probes)
