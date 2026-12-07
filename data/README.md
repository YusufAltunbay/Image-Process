# Veri ve model kaynakları

## data/
| Dosya | Kaynak | Not |
|---|---|---|
| `lena.jpg` | OpenCV örnek verisi (`samples/data/lena.jpg`) | Klasik test görüntüsü |
| `messi5.jpg` | OpenCV örnek verisi (`samples/data/messi5.jpg`) | Küçük/hareketli yüz testi |
| `test_pan.mp4` | `lena.jpg`'den üretildi (60 kare yatay kaydırma) | Takip testi için sentetik video |

## models/
| Dosya | Kaynak | Lisans |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | [opencv_zoo / YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `face_recognition_sface_2021dec.onnx` | [opencv_zoo / SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache-2.0 |
| `haarcascade_frontalface_default.xml` | [OpenCV 4.x data/haarcascades](https://github.com/opencv/opencv/tree/4.x/data/haarcascades) | Intel License (OpenCV) |

Modeller `python scripts/download_models.py` ile yeniden indirilebilir.

## results/
Deney çıktıları (mozaik karşılaştırmaları, işlenmiş videolar). Kod ile yeniden üretilebilir.
