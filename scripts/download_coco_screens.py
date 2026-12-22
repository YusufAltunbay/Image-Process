"""COCO 2017 doğrulama setinden yalnızca ekran içeren fotoğrafları ve etiketleri indirir (data/coco, repoya girmez).

Kullanım: python scripts/download_coco_screens.py [--dry-run]
Etiketler 253 MB'lık arşivin tamamı indirilmeden, yalnızca gereken dosya okunarak alınır.
Etiketler CC BY 4.0'dır; fotoğraflar Flickr kullanıcılarınındır, yeniden yayımlamayın.
"""
import argparse
import io
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.coco import load_screens  # noqa: E402

BASE = "http://images.cocodataset.org"
ANNOTATIONS = f"{BASE}/annotations/annotations_trainval2017.zip"
MEMBER = "annotations/instances_val2017.json"


class RemoteFile(io.RawIOBase):
    """HTTP Range ile okunan dosya; zipfile yalnızca gereken baytları ister."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206:
                raise OSError("Sunucu parçalı indirmeyi desteklemiyor")
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _save(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".part")   # yarım kalan indirme tamamlanmış sanılmasın
    tmp.write_bytes(data)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data" / "coco"))
    p.add_argument("--dry-run", action="store_true", help="etiketi indirir, fotoğraf sayısını yazar, fotoğraf indirmez")
    a = p.parse_args()
    out = Path(a.out)
    (out / "val2017").mkdir(parents=True, exist_ok=True)
    ann = out / "instances_val2017.json"
    if not ann.exists():
        with zipfile.ZipFile(io.BufferedReader(RemoteFile(ANNOTATIONS), 1 << 20)) as z:
            print(f"etiket: {z.getinfo(MEMBER).compress_size / 1e6:.1f} MB indiriliyor")
            _save(ann, z.read(MEMBER))
    names = [i.name for i in load_screens(ann)]
    todo = [n for n in names if not (out / "val2017" / n).exists()]
    print(f"{len(names)} fotoğraf, {len(todo)} tanesi indirilecek")
    if a.dry_run:
        return

    def get(name):
        with urllib.request.urlopen(f"{BASE}/val2017/{name}", timeout=60) as r:
            data = r.read()
        _save(out / "val2017" / name, data)
        return len(data)
    with ThreadPoolExecutor(8) as ex:
        print(f"{sum(ex.map(get, todo)) / 1e6:.1f} MB fotoğraf indirildi")


if __name__ == "__main__":
    main()
