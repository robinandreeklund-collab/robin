"""Lägger in familjen för ansiktsigenkänning: klipper ut ansikten ur foton till twin/private/personer/<namn>/.

  python lagg_in_personer.py BILD namn1 [namn2 ...]

Namnen anges i ordning från vänster till höger i bilden (ett namn per ansikte). Ett namn för en bild med flera
ansikten tar det största ansiktet. Allt stannar i twin/private/ (gitignorerat). Röstservern läser mapparna vid start.
"""
import sys
from pathlib import Path

from facenet_pytorch import MTCNN
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent / "private" / "personer"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    img_path, names = Path(sys.argv[1]), [n.lower() for n in sys.argv[2:]]
    img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    boxes, probs = MTCNN(keep_all=True, device="cuda").detect(img)
    faces = [(b, p) for b, p in zip(boxes if boxes is not None else [], probs if probs is not None else []) if p > 0.95]
    if not faces:
        print(f"{img_path.name}: inget ansikte hittades")
        return
    if len(names) == 1:
        faces = [max(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]))]
    else:
        faces.sort(key=lambda f: f[0][0])  # vänster till höger
        if len(faces) != len(names):
            print(f"{img_path.name}: hittade {len(faces)} ansikten men fick {len(names)} namn, hoppar över")
            return
    for (box, p), name in zip(faces, names):
        x1, y1, x2, y2 = box
        m = 0.35 * (x2 - x1)  # marginal runt ansiktet
        crop = img.crop((max(0, x1 - m), max(0, y1 - m), min(img.width, x2 + m), min(img.height, y2 + m)))
        out = ROOT / name
        out.mkdir(parents=True, exist_ok=True)
        dest = out / f"{img_path.stem}_{int(x1)}.jpg"
        crop.save(dest, quality=92)
        print(f"{img_path.name}: {name} ({p:.2f}) -> {dest.relative_to(ROOT.parent.parent)}")


if __name__ == "__main__":
    main()
