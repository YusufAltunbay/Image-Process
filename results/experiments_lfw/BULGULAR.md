# LFW yeniden tanıma deneyi: ana bulgular

**Kurulum:** LFW'den rastgele 200 kişi (`--seed 0`, en az 2 görüntü), 1.697 görüntü, 1.497 sorgu.
Saldırgan: hizalanmış SFace (YuNet yüz noktaları + `alignCrop`). Noktalar orijinal görüntüden
alınır (saldırganın yüzün yerini tam bildiği en kötü durum). Yüz kutusu YuNet ile bulunup %20 genişletildi.
Genişletilmiş kutunun uzun kenarı medyan ≈ **146 px**. Şiddetler piksel cinsindendir, bu boyuta göre okunmalı.

- **Taban çizgisi:** anonimleştirmesiz rank-1 = 0.999 (şans = 0.005). Saldırgan çok güçlü, ölçüm anlamlı.
- **Güvenli eşik** (relative ≤ 0.1 ve daha büyük tüm şiddetlerde):

| Yöntem | Güvenli şiddet | Kutu başına yaklaşık | O şiddette kutu içi SSIM |
|---|---|---|---|
| mosaic | blok 12 px | ~12 blok | 0.43 |
| mean | çekirdek 31 | | 0.42 |
| median | çekirdek 41 | | 0.44 |
| shuffle | blok 24 | | 0.11 |
| gaussian | **yok** (k=51'de bile rank-1 0.28) | | |
| motion | **yok** (k=51'de rank-1 0.18) | | |

## Yorum
1. **Göze bulanık görünen yüz, makine için tanınabilir olabilir.** Gauss k=31 görüntüyü belirgin
   bozuyor (SSIM 0.60) ama yüzlerin %87'si hâlâ doğru kişiyle eşleşiyor. Gauss ve hareket bulanıklığı
   denenen hiçbir şiddette güvenli değil.
2. **En iyi gizlilik–kalite dengesi mozaik ve medyanda** (`tradeoff.png`): güvenli eşikte ikisi de
   kutu içi SSIM ≈ 0.43–0.44 bırakıyor, ortalama filtre biraz geride (0.42). Mozaik 4 px işe yaramıyor
   (rank-1 0.98), 8 px'te 0.18, 12 px'ten itibaren şans düzeyine yakın. Hız: ortalama filtre ~0.15 ms, mozaik ~0.4 ms, medyan ve Gauss daha yavaş.
3. **Video varsayılanı (`--blocks 8`) güvenli bölgede:** 146 px kutuda 8 blok ≈ 18 px blok,
   güvenli eşiğin (12 px ≈ 12 blok) üstünde. 12 bloktan fazlası (daha ince mozaik) önerilmez.
4. **Shuffle en kötü denge:** korumak için görüntüyü en çok bozan yöntem. Ayrıca seed bilinirse geri alınabilir.

## Yöntemi bilen saldırgan

Yukarıdaki saldırgan sansürlü yüzü sansürsüz galeriyle karşılaştırır. Daha güçlü saldırgan yöntemi ve şiddeti bilir,
galerisini de aynı şekilde sansürler (`--informed`, `reid_informed.csv`). Karıştırmanın rastgele tohumunu bilemez.

| Yöntem | Şiddet | rank-1, sansürsüz galeri | rank-1, yöntemi bilen | İki saldırıda güvenli eşik |
|---|---|---|---|---|
| mosaic | 12 | 0.012 | 0.030 | 12 px |
| mean | 31 | 0.049 | 0.135 |  |
| mean | 41 | 0.028 | 0.081 | 41 |
| median | 41 | 0.027 | 0.117 |  |
| median | 51 | 0.020 | 0.083 | 51 |
| shuffle | 24 | 0.053 | 0.047 | 24 px |
| gaussian | 51 | 0.283 | 0.259 | **yok** |
| motion | 51 | 0.178 | 0.184 | **yok** |

- Ortalama ve medyan filtresinin güvenli eşiği yükseliyor (31 → 41 ve 41 → 51). Mozaik ve karıştırmada eşik değişmiyor.
- Bu eşiklerde kutu içi SSIM: mozaik 0.43, medyan 0.41, ortalama 0.39. En iyi denge artık tek başına mozaikte.
- Uygulamadaki koruma tahmini iki saldırının sıkı olanını kullanır (`ui/protection.py`).

## Sınırlamalar
- Hazır bir modelin tanıyamaması mutlak güvenlik değildir: bulanık yüzlerle eğitilmiş bir saldırgan daha başarılı olabilir.
- Tek veri seti (LFW, ünlüler, çoğunlukla önden), tek saldırgan modeli.
- Bu deney etiketli değil, YuNet'in bulduğu kutularla yapıldı. Gömme hatası 0: tüm görüntülerde hizalama noktaları bulundu.
- Varsayılan ayarlar: dikdörtgen maske, yumuşatma yok. Elips + yumuşatma ayrıca ölçülmedi.
