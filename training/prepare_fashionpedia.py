#!/usr/bin/env python3
"""Convert Fashionpedia (COCO-style JSON from CVDF) into an Ultralytics YOLO dataset.

    python training/prepare_fashionpedia.py --root C:\\data\\fashionpedia --out C:\\data\\stylelens_yolo
    python training/prepare_fashionpedia.py --root ... --out ... --limit 300 --test-size 30   # quick smoke test

What it does (every decision is counted and written to manifest.json):
  * keeps the 27 whole-garment / accessory classes; the 19 garment-part classes (sleeve, collar, zipper...) are dropped
  * drops crowd annotations, degenerate boxes (< --min-px), unreadable images, images whose size disagrees with the
    JSON, and images with an EXIF rotation (OpenCV would rotate them and misalign the boxes)
  * removes exact/near-exact duplicate images (64-bit dHash) so train/val/test cannot share a picture
  * splits: official validation set -> val; a seeded random hold-out from the official train set -> test
    (the public test split has no annotations); the rest -> train
  * writes splits.csv with image id, split, licence id and source URL for provenance

Only the standard library and Pillow are required. The training JSON is ~500 MB and takes roughly 3-6 GB of RAM to parse.
Fashionpedia annotations are CC BY 4.0; the images are NOT owned by Fashionpedia and keep their original terms
(Flickr, Unsplash, Pexels...). Do not redistribute the images.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

SCRIPT_VERSION = "1.0"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
PART_NAMES = {"hood", "collar", "lapel", "epaulette", "sleeve", "pocket", "neckline", "buckle", "zipper", "applique",
              "bead", "bow", "flower", "fringe", "ribbon", "rivet", "ruffle", "sequin", "tassel"}
LICENCE_NOTE = ("Annotations and ontology: CC BY 4.0 (Jia et al., ECCV 2020). Images are not owned by Fashionpedia "
                "and remain under the terms of their original sources; use is the user's responsibility.")


# ----------------------------------------------------------------------------- pure helpers (unit-tested)
def main_class_names(categories):
    """[(category_id, name)] for whole garments/accessories, in the file's own order (part classes removed)."""
    return [(c["id"], c["name"]) for c in categories if c["name"] not in PART_NAMES]


def coco_bbox_to_yolo(bbox, img_w, img_h, min_px=2.0):
    """COCO [x, y, w, h] in pixels -> YOLO (cx, cy, w, h) normalised to [0, 1]; clipped to the image.
    Returns None if the clipped box is narrower or shorter than min_px."""
    x, y, w, h = bbox
    x1, y1 = max(0.0, float(x)), max(0.0, float(y))
    x2, y2 = min(float(img_w), float(x) + float(w)), min(float(img_h), float(y) + float(h))
    bw, bh = x2 - x1, y2 - y1
    if bw < min_px or bh < min_px:
        return None
    return ((x1 + x2) / 2 / img_w, (y1 + y2) / 2 / img_h, bw / img_w, bh / img_h)


def _poly_area(flat):
    xs, ys = flat[0::2], flat[1::2]
    return abs(sum(xs[i] * ys[(i + 1) % len(xs)] - xs[(i + 1) % len(xs)] * ys[i] for i in range(len(xs)))) / 2


def polygon_to_yolo(seg, img_w, img_h):
    """COCO polygon segmentation -> flat normalised YOLO-seg list using the instance's largest polygon.
    RLE (dict) segmentations and degenerate polygons return None. (Multi-part instances lose their smaller parts.)"""
    if not isinstance(seg, list) or not seg:
        return None
    polys = [p for p in seg if isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0]
    if not polys:
        return None
    best = max(polys, key=_poly_area)
    if _poly_area(best) <= 0:
        return None
    out = []
    for i in range(0, len(best), 2):
        out += [min(1.0, max(0.0, best[i] / img_w)), min(1.0, max(0.0, best[i + 1] / img_h))]
    return out


def dhash(img, size=8):
    """64-bit difference hash; identical or re-encoded/resized copies of a picture share it."""
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = list(g.tobytes())  # mode L: one byte per pixel; getdata() is deprecated
    bits = 0
    for r in range(size):
        for c in range(size):
            bits = (bits << 1) | (1 if px[r * (size + 1) + c] > px[r * (size + 1) + c + 1] else 0)
    return bits


def dedupe(val_items, train_items, drops):
    """Official-val images win; a train image that matches any kept image is dropped."""
    seen, kv, kt = set(), [], []
    for it in val_items:
        if it["dhash"] in seen:
            drops["duplicate_image"] += 1
            continue
        seen.add(it["dhash"]); kv.append(it)
    for it in train_items:
        if it["dhash"] in seen:
            drops["duplicate_image"] += 1
            continue
        seen.add(it["dhash"]); kt.append(it)
    return kv, kt


def split_train_test(items, test_size, seed):
    if test_size >= len(items):
        raise ValueError(f"test_size={test_size} must be smaller than the {len(items)} usable training images")
    items = sorted(items, key=lambda x: x["image_id"])
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    test_idx = set(idx[:test_size])
    test = [items[i] for i in sorted(test_idx)]
    train = [it for i, it in enumerate(items) if i not in test_idx]
    return train, test


# ----------------------------------------------------------------------------- pipeline
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def index_images(root):
    idx, dup = {}, 0
    for p in Path(root).rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            if p.name in idx:
                dup += 1
                continue
            idx[p.name] = p
    return idx, dup


def collect(coco, path_index, cat_to_class, limit, min_px, drops, label):
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    images = sorted(coco["images"], key=lambda i: i["id"])
    if limit:
        images = images[:limit]
    items, t0 = [], time.time()
    for n, im in enumerate(images, 1):
        if n % 2000 == 0:
            print(f"  [{label}] {n}/{len(images)} images checked ({time.time() - t0:.0f}s)", flush=True)
        path = path_index.get(im["file_name"])
        if path is None:
            drops["missing_file"] += 1
            continue
        try:
            with Image.open(path) as pil:
                pil.load()
                w, h = pil.size
                exif_rot = pil.getexif().get(0x0112, 1) != 1
                hsh = dhash(pil)
        except Exception:
            drops["corrupt_image"] += 1
            continue
        if exif_rot:
            drops["exif_rotated"] += 1
            continue
        if (w, h) != (im["width"], im["height"]):
            drops["size_mismatch_with_json"] += 1
            continue
        rows, polys = [], []
        for a in by_img.get(im["id"], []):
            if a.get("iscrowd", 0):
                drops["crowd_annotation"] += 1
                continue
            if a["category_id"] not in cat_to_class:
                drops["part_class_annotation"] += 1
                continue
            box = coco_bbox_to_yolo(a["bbox"], w, h, min_px)
            if box is None:
                drops["degenerate_box"] += 1
                continue
            cls = cat_to_class[a["category_id"]]
            rows.append((cls,) + box)
            poly = polygon_to_yolo(a.get("segmentation"), w, h)
            if poly is not None:
                polys.append((cls, poly))
        if not rows:
            drops["image_without_valid_boxes"] += 1
            continue
        items.append({"image_id": im["id"], "file_name": im["file_name"], "path": path, "w": w, "h": h, "dhash": hsh,
                      "rows": rows, "polys": polys, "license": im.get("license"), "url": im.get("original_url", "")})
    return items


def place(src, dst, mode):
    if dst.exists():
        return
    if mode == "link":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_split(items, split, out, task, mode):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for it in items:
        place(it["path"], out / "images" / split / it["file_name"], mode)
        if task == "segment":
            lines = [f"{c} " + " ".join(f"{v:.6f}" for v in p) for c, p in it["polys"]]
        else:
            lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in it["rows"]]
        (out / "labels" / split / (Path(it["file_name"]).stem + ".txt")).write_text("\n".join(lines) + "\n")


def convert(root, out, task="detect", test_size=2000, seed=42, limit=0, min_px=2.0, mode="link"):
    root, out = Path(root), Path(out)
    ann = {"train": root / "instances_attributes_train2020.json", "val": root / "instances_attributes_val2020.json"}
    for p in ann.values():
        if not p.exists():
            raise FileNotFoundError(f"missing {p}")
    print("indexing image files ...", flush=True)
    path_index, dup_names = index_images(root)
    print(f"  {len(path_index)} image files found")
    drops = Counter()
    print("reading validation annotations ...", flush=True)
    val_coco = json.load(open(ann["val"], encoding="utf-8"))
    classes = main_class_names(val_coco["categories"])
    cat_to_class = {cid: i for i, (cid, _) in enumerate(classes)}
    names = [n for _, n in classes]
    val_items = collect(val_coco, path_index, cat_to_class, limit, min_px, drops, "val")
    licences = val_coco.get("licenses", [])
    del val_coco
    print("reading training annotations (large; needs several GB of RAM) ...", flush=True)
    tr_coco = json.load(open(ann["train"], encoding="utf-8"))
    if [c["name"] for c in tr_coco["categories"] if c["name"] not in PART_NAMES] != names:
        raise ValueError("train and val category lists differ; refusing to continue")
    train_items = collect(tr_coco, path_index, cat_to_class, limit, min_px, drops, "train")
    del tr_coco
    val_items, train_items = dedupe(val_items, train_items, drops)
    train_items, test_items = split_train_test(train_items, test_size, seed)
    splits = {"train": train_items, "val": val_items, "test": test_items}
    for s, items in splits.items():
        print(f"writing {s}: {len(items)} images", flush=True)
        write_split(items, s, out, task, mode)

    (out / "data.yaml").write_text(
        f"path: {json.dumps(str(out.resolve()))}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(names)), encoding="utf-8")
    with open(out / "splits.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "file_name", "split", "license_id", "original_url", "dhash"])
        for s, items in splits.items():
            for it in items:
                wr.writerow([it["image_id"], it["file_name"], s, it["license"], it["url"], f"{it['dhash']:016x}"])
    manifest = {
        "script": "prepare_fashionpedia.py", "script_version": SCRIPT_VERSION, "task": task, "seed": seed,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "limit": limit, "min_box_px": min_px,
        "classes": names, "num_classes": len(names), "dropped_part_classes": sorted(PART_NAMES),
        "source_files": {k: {"name": p.name, "sha256": sha256_file(p)} for k, p in ann.items()},
        "split_policy": "official val -> val; seeded hold-out from official train -> test; remainder -> train. "
                        "Duplicates removed by 64-bit dHash (official val has priority).",
        "images": {s: len(v) for s, v in splits.items()},
        "boxes": {s: sum(len(i["rows"]) for i in v) for s, v in splits.items()},
        "class_counts": {s: dict(Counter(names[r[0]] for i in v for r in i["rows"])) for s, v in splits.items()},
        "dropped": dict(drops), "duplicate_filenames_in_zips": dup_names, "licences_in_json": licences,
        "licence_note": LICENCE_NOTE,
        "limitations": ["dHash catches identical/re-encoded copies, not different photos of the same scene",
                        "multi-part masks keep only the largest polygon in segment mode",
                        "no group information exists, so same-photographer images may fall in different splits"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with the two JSON files and the extracted images")
    ap.add_argument("--out", required=True, help="output YOLO dataset folder (outside the git repo)")
    ap.add_argument("--task", choices=["detect", "segment"], default="detect")
    ap.add_argument("--test-size", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images of each source (smoke test)")
    ap.add_argument("--min-px", type=float, default=2.0)
    ap.add_argument("--mode", choices=["link", "copy"], default="link", help="hard-link images (saves disk) or copy")
    a = ap.parse_args()
    m = convert(a.root, a.out, a.task, a.test_size, a.seed, a.limit, a.min_px, a.mode)
    print("\nDONE. images:", m["images"], "| boxes:", m["boxes"])
    print("dropped:", m["dropped"])
    print("data.yaml ->", Path(a.out) / "data.yaml")


if __name__ == "__main__":
    sys.exit(main())
