#!/usr/bin/env python3
"""Draw the YOLO labels of a few random images so you can check boxes by eye.

    python training\\preview_labels.py --out C:\\data\\yolo_smoke --n 8
Writes annotated copies to <out>\\_preview\\ (originals are not touched). Works for detect and segment labels."""
import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

COLOURS = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4"]


def label_box(parts, W, H):
    """One label line -> pixel box (x1, y1, x2, y2). 5 numbers = YOLO box; more = polygon, use its bounds."""
    v = [float(x) for x in parts[1:]]
    if len(v) == 4:
        cx, cy, w, h = v
        return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)
    xs, ys = v[0::2], v[1::2]
    return (min(xs) * W, min(ys) * H, max(xs) * W, max(ys) * H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    names = json.load(open(out / "manifest.json", encoding="utf-8"))["classes"]
    imgs = sorted((out / "images" / a.split).glob("*.*"))
    random.Random(a.seed).shuffle(imgs)
    dest = out / "_preview"
    dest.mkdir(exist_ok=True)
    for p in imgs[:a.n]:
        im = Image.open(p).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        for line in (out / "labels" / a.split / (p.stem + ".txt")).read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(parts[0])
            box = label_box(parts, W, H)
            col = COLOURS[c % len(COLOURS)]
            d.rectangle(box, outline=col, width=3)
            d.text((box[0] + 3, box[1] + 3), names[c], fill=col)
        im.save(dest / (p.stem + ".jpg"), quality=92)
    print(f"wrote {min(a.n, len(imgs))} previews to {dest}")


if __name__ == "__main__":
    main()
