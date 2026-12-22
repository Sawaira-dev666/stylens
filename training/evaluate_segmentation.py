#!/usr/bin/env python3
"""Score the GrabCut garment masks against Fashionpedia's ground-truth masks (runs on CPU, no GPU needed).

    python training\\evaluate_segmentation.py --root C:\\data\\fashionpedia --n-images 300

For each ground-truth garment (the 27 whole-garment classes, not parts) in a seeded sample of the official VALIDATION
images, the mask is computed exactly as the app does (512 px letterbox, GrabCut inside the box) and compared with the
ground-truth polygon mask. The same numbers are computed for the trivial baseline "the whole box is the garment", so you
can see whether GrabCut adds anything. Writes backend/reports/segmentation/segmentation_eval.json (read by the Model
Report page). Nothing here is tuned on this sample: the GrabCut settings are fixed in backend/ml/segment.py."""
import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from prepare_fashionpedia import PART_NAMES, index_images  # noqa: E402
from ml import segment as seg  # noqa: E402
from ml.preprocess import letterbox  # noqa: E402

MIN_SUPPORT = 30


def gt_mask(segmentation, scale, pad, size=512):
    """Ground-truth polygons (original pixels) -> 0/1 mask in letterbox space. RLE/crowd annotations give None."""
    if not isinstance(segmentation, list):
        return None
    m = np.zeros((size, size), np.uint8)
    for poly in segmentation:
        if len(poly) >= 6:
            pts = (np.array(poly, float).reshape(-1, 2) * scale + np.array(pad)).round().astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
    return m if m.any() else None


def _mean(rows, key):
    return round(statistics.fmean(r[key] for r in rows), 4) if rows else None


def summarise(rows):
    """rows: [{class, method, ms, gc: scores, box: scores}] -> report sections."""
    def block(which):
        s = [r[which] for r in rows]
        ious = [x["iou"] for x in s]
        return {"mean_iou": _mean(s, "iou"), "median_iou": round(statistics.median(ious), 4) if ious else None,
                "mean_dice": _mean(s, "dice"), "mean_precision": _mean(s, "precision"), "mean_recall": _mean(s, "recall"),
                "mean_pixel_accuracy_in_box": _mean(s, "pixel_accuracy_in_box"),
                "share_iou_ge_0_5": round(sum(i >= 0.5 for i in ious) / len(ious), 4) if ious else None}
    by = defaultdict(list)
    for r in rows:
        by[r["class"]].append(r)
    per_class = sorted(({"class": c, "instances": len(v), "grabcut_iou": round(statistics.fmean(x["gc"]["iou"] for x in v), 4),
                         "box_iou": round(statistics.fmean(x["box"]["iou"] for x in v), 4), "reliable": len(v) >= MIN_SUPPORT}
                        for c, v in by.items()), key=lambda r: -r["instances"])
    ms = sorted(r["ms"] for r in rows)
    lat = ({"median": round(statistics.median(ms), 1), "mean": round(statistics.fmean(ms), 1),
            "p95": round(ms[min(len(ms) - 1, max(0, int(np.ceil(0.95 * len(ms))) - 1))], 1)} if ms else None)
    return {"grabcut": block("gc"), "box_baseline": block("box"), "per_class": per_class,
            "fallback_rate": round(sum(r["method"] == "box" for r in rows) / len(rows), 4) if rows else None,
            "win_rate_vs_box": round(sum(r["gc"]["iou"] > r["box"]["iou"] for r in rows) / len(rows), 4) if rows else None,
            "latency_ms_per_mask": lat}


def evaluate(root, n_images=300, seed=42, min_px=16, size=512):
    root = Path(root)
    coco = json.load(open(root / "instances_attributes_val2020.json", encoding="utf-8"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    main = {cid for cid, n in names.items() if n not in PART_NAMES}
    path_index, _ = index_images(root)
    by_img = defaultdict(list)
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    images = sorted(coco["images"], key=lambda i: i["id"])
    random.Random(seed).shuffle(images)
    images = images[:n_images]
    rows, skipped = [], Counter()
    for k, im in enumerate(images, 1):
        if k % 50 == 0:
            print(f"  {k}/{len(images)} images, {len(rows)} garments scored", flush=True)
        path = path_index.get(im["file_name"])
        bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR) if path else None
        if bgr is None:
            skipped["image_missing_or_unreadable"] += 1
            continue
        lb, scale, pad = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), size)
        for a in by_img.get(im["id"], []):
            if a.get("iscrowd") or a["category_id"] not in main:
                continue
            gt = gt_mask(a.get("segmentation"), scale, pad, size)
            if gt is None:
                skipped["no_polygon_mask"] += 1
                continue
            x, y, w, h = a["bbox"]
            box = (x * scale + pad[0], y * scale + pad[1], (x + w) * scale + pad[0], (y + h) * scale + pad[1])
            if box[2] - box[0] < min_px or box[3] - box[1] < min_px:
                skipped["box_smaller_than_%dpx" % min_px] += 1
                continue
            t = time.perf_counter()
            pred, method = seg.grabcut_mask(lb, box)
            ms = (time.perf_counter() - t) * 1000
            roi = [max(0, int(box[0])), max(0, int(box[1])), min(size, int(box[2])), min(size, int(box[3]))]
            rows.append({"class": names[a["category_id"]], "method": method, "ms": ms,
                         "gc": seg.mask_scores(pred, gt, roi), "box": seg.mask_scores(seg.box_mask(lb.shape, box), gt, roi)})
    out = {
        "method": "GrabCut inside the box (classical, not deep learning)",
        "dataset": "Fashionpedia official validation split, seeded random sample of images",
        "n_images_sampled": len(images), "n_instances": len(rows), "seed": seed, "image_size": size,
        "parameters": {"max_side": seg.MAX_SIDE, "iterations": seg.ITERATIONS, "margin": seg.MARGIN,
                       "min_fill": seg.MIN_FILL, "max_fill": seg.MAX_FILL, "min_box_px": min_px},
        "skipped": dict(skipped), "environment": {"opencv": cv2.__version__, "python": sys.version.split()[0]},
        "notes": ["ground-truth boxes are the input, so the score isolates mask quality from detection; with the detector's own "
                  "boxes (looser, sometimes missing) real results would be lower",
                  "GrabCut settings were fixed before this evaluation and not tuned on it",
                  "the ground truth is Fashionpedia's polygon masks (holes are not represented)",
                  "pixel accuracy is measured inside the box only; over the whole image background would dominate it",
                  f"per-class scores with fewer than {MIN_SUPPORT} instances are unreliable",
                  "when GrabCut fails its sanity check the mask is the plain box, and those cases are included in the GrabCut score"],
    }
    out.update(summarise(rows))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with instances_attributes_val2020.json and the extracted images")
    ap.add_argument("--n-images", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(HERE.parent / "backend" / "reports" / "segmentation" / "segmentation_eval.json"))
    a = ap.parse_args()
    res = evaluate(a.root, a.n_images, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    g, b = res["grabcut"], res["box_baseline"]
    print("\n=== SEGMENTATION EVALUATION (ground-truth boxes as input) ===")
    print(f"instances: {res['n_instances']} from {res['n_images_sampled']} validation images | skipped: {res['skipped']}")
    print(f"{'method':22s}{'mean IoU':>10s}{'Dice':>8s}{'precision':>11s}{'recall':>9s}{'IoU>=0.5':>10s}")
    for label, m in (("GrabCut", g), ("whole box (baseline)", b)):
        print(f"{label:22s}{m['mean_iou']:>10.3f}{m['mean_dice']:>8.3f}{m['mean_precision']:>11.3f}{m['mean_recall']:>9.3f}{m['share_iou_ge_0_5']:>10.3f}")
    print(f"GrabCut beats the plain box on {res['win_rate_vs_box']:.1%} of garments; fell back to the box on {res['fallback_rate']:.1%}")
    print(f"time per mask on this CPU (ms): {res['latency_ms_per_mask']}")
    print("per class (mean IoU GrabCut / box, examples; * = fewer than 30, unreliable):")
    for r in res["per_class"]:
        print(f"  {r['class'][:34]:34s} {r['grabcut_iou']:.3f} / {r['box_iou']:.3f}  n={r['instances']}{'' if r['reliable'] else ' *'}")
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
