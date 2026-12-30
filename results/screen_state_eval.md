# Açık ekran ayrımı

Ekran modelinin COCO 2017 doğrulama setinde bulduğu cihazlar (yanlış kutular dahil) elle etiketlendi. 266 açık, 268 kapalı / arkası dönük / ekran olmayan; kararsız kalınan 71 cihaz ölçüme alınmadı. 8 parçalı çapraz doğrulama, eşik 0.33.

| Ayar | Açık ekran sansürlendi | Kapalı/arkası dönük ayıklandı |
|---|---|---|
| fotoğraf ve video (960 px) | 260/266 (%97.7) | 233/268 (%86.9) |
| canlı kamera (640 px) | 255/266 (%95.9) | 231/268 (%86.2) |

| Tür (960 px) | Açık ekran sansürlendi | Kapalı/arkası dönük ayıklandı |
|---|---|---|
| dizüstü | 90/95 (%94.7) | 86/104 (%82.7) |
| televizyon / monitör | 145/145 (%100.0) | 65/76 (%85.5) |
| telefon | 25/26 (%96.2) | 82/88 (%93.2) |

| Eşik (960 px) | Açık ekran sansürlendi | Kapalı/arkası dönük ayıklandı |
|---|---|---|
| 0.1 | 262/266 (%98.5) | 181/268 (%67.5) |
| 0.2 | 262/266 (%98.5) | 215/268 (%80.2) |
| 0.33 | 260/266 (%97.7) | 233/268 (%86.9) |
| 0.5 | 249/266 (%93.6) | 245/268 (%91.4) |
| 0.65 | 239/266 (%89.8) | 251/268 (%93.7) |

## Sınırlar

- Oranlar yalnızca bulunan cihazlar içindir; hiç bulunmayan ekranlar için results/screen_eval.md'ye bakın.
- Etiketleri tek kişi, küçük kesitlere bakarak verdi. Eşik de bu veride seçildi; başka fotoğraflarda sonuç biraz farklı olabilir.
- Model girişinde 40 px'ten küçük cihazlarda karar verilmez, hepsi sansürlenir.
