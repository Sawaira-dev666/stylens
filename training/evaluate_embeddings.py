#!/usr/bin/env python3
"""Evaluate garment embeddings as a retrieval system (CPU is fine).

    pip install open_clip_torch            # once, in the backend environment
    python training\\evaluate_embeddings.py --root C:\\data\\fashionpedia --n-garments 3000

Every garment crop (ground-truth box, 5% padding, padded to a square) is embedded by each model; each garment is then used as
a query against all the others. A returned garment is RELEVANT when it has the same Fashionpedia category. Reports
precision/recall/MAP/NDCG at K, MRR, per-class precision with example counts, embedding time per image and search time.
Compared: OpenAI CLIP ViT-B/32, OpenCLIP ViT-B/32 (LAION-2B), a colour-histogram baseline and random vectors (chance).
Writes backend/reports/embeddings/embedding_eval.json (read by the Model Report page).

What this measures: whether visually similar garments tend to share a category. It does NOT measure fine-grained fashion
similarity (style, fit, pattern), which would need labelled similar pairs."""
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
from ml.embeddings import ClipEmbedder, ColourHistogramEmbedder, EmbeddingUnavailable, RandomEmbedder, crop_garment  # noqa: E402
from ml.retrieval_metrics import evaluate_retrieval, time_search  # noqa: E402

MIN_SUPPORT = 30


def collect_crops(root, n_garments, seed, min_px, pad):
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
    crops, labels, skipped = [], [], Counter()
    for im in images:
        if len(crops) >= n_garments:
            break
        path = path_index.get(im["file_name"])
        bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR) if path else None
        if bgr is None:
            skipped["image_missing_or_unreadable"] += 1
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for a in by_img.get(im["id"], []):
            if len(crops) >= n_garments:
                break
            if a.get("iscrowd") or a["category_id"] not in main:
                continue
            x, y, w, h = a["bbox"]
            if w < min_px or h < min_px:
                skipped[f"box_smaller_than_{min_px}px"] += 1
                continue
            try:
                crops.append(crop_garment(rgb, (x, y, x + w, y + h), pad=pad))
            except ValueError:
                skipped["empty_crop"] += 1
                continue
            labels.append(names[a["category_id"]])
    return crops, labels, dict(skipped)


def _latency(values):
    s = sorted(values)
    return {"median_ms": round(statistics.median(s), 1), "mean_ms": round(statistics.fmean(s), 1),
            "p95_ms": round(s[min(len(s) - 1, max(0, int(np.ceil(0.95 * len(s))) - 1))], 1), "n": len(s)}


def run_model(spec, crops, labels, batch1_n=50):
    e = spec["embedder"]
    entry = {"key": spec["key"], "display": spec["display"], "kind": spec["kind"], "deep_learning": bool(e.deep_learning)}
    try:
        e.embed(crops[:2])                                         # load / download once, excluded from the timings
        if hasattr(e, "info"):
            entry["model_info"] = e.info()
        t = time.perf_counter()
        emb = e.embed(crops)
        entry["embed_ms_per_image_batched"] = round((time.perf_counter() - t) / len(crops) * 1000, 2)
        singles = []
        for c in crops[3 : 3 + batch1_n]:
            t = time.perf_counter()
            e.embed([c])
            singles.append((time.perf_counter() - t) * 1000)
        if singles:
            entry["embed_batch1"] = _latency(singles)
    except EmbeddingUnavailable as exc:
        entry["error"] = str(exc)
        return entry
    entry["dim"] = int(emb.shape[1])
    entry["metrics"] = evaluate_retrieval(emb, labels)
    entry["search"] = time_search(emb)
    return entry


def evaluate(root, specs, n_garments=3000, seed=42, min_px=32, pad=0.05):
    crops, labels, skipped = collect_crops(root, n_garments, seed, min_px, pad)
    if len(crops) < 10:
        raise ValueError(f"only {len(crops)} usable garments found")
    cc = Counter(labels)
    models = []
    for s in specs:
        print(f"  evaluating {s['display']} on {len(crops)} garments ...", flush=True)
        models.append(run_model(s, crops, labels))
    env = {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__}
    try:
        import torch
        env["torch"] = torch.__version__
        import open_clip
        env["open_clip"] = getattr(open_clip, "__version__", "unknown")
    except ImportError:
        pass
    return {
        "dataset": "Fashionpedia official validation split, seeded random sample of garments", "n_garments": len(crops),
        "n_classes": len(cc), "class_counts": dict(cc), "seed": seed, "min_box_px": min_px, "crop_padding": pad,
        "relevance": "a returned garment is relevant when it has the same Fashionpedia category as the query",
        "skipped": skipped, "models": models, "environment": env,
        "notes": ["measures whether visually similar garments tend to share a category; it is not a fine-grained fashion-similarity "
                  "benchmark (style, fit and pattern are not labelled)",
                  "crops come from ground-truth boxes (the app uses detected boxes and masks), padded to a square",
                  "the OpenCLIP and CLIP models are pretrained and were not fine-tuned on fashion data",
                  "the colour-histogram baseline ignores pure white pixels (used as padding); random vectors show chance",
                  f"per-class scores with fewer than {MIN_SUPPORT} garments are unreliable; for a class with fewer than 11 garments even a "
                  "perfect ranking cannot reach P@10 = 1",
                  "embedding time is on this computer's CPU; batch-1 time is what a single query costs"],
    }


def default_specs(keys):
    all_specs = {
        "openclip_laion2b": {"key": "openclip_laion2b", "display": "OpenCLIP ViT-B/32 (LAION-2B)", "kind": "pretrained",
                             "embedder": ClipEmbedder("ViT-B-32", "laion2b_s34b_b79k")},
        "clip_openai": {"key": "clip_openai", "display": "CLIP ViT-B/32 (OpenAI)", "kind": "pretrained",
                        "embedder": ClipEmbedder("ViT-B-32", "openai")},
        "colour_histogram": {"key": "colour_histogram", "display": "Colour histogram (baseline)", "kind": "baseline",
                             "embedder": ColourHistogramEmbedder()},
        "random_chance": {"key": "random_chance", "display": "Random vectors (chance)", "kind": "baseline",
                          "embedder": RandomEmbedder()},
    }
    return [all_specs[k] for k in keys]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--n-garments", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="openclip_laion2b,clip_openai,colour_histogram,random_chance")
    ap.add_argument("--out", default=str(HERE.parent / "backend" / "reports" / "embeddings" / "embedding_eval.json"))
    a = ap.parse_args()
    res = evaluate(a.root, default_specs(a.models.split(",")), a.n_garments, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== EMBEDDING RETRIEVAL ({res['n_garments']} garments, {res['n_classes']} classes) ===")
    print(f"{'model':34s}{'P@1':>7s}{'P@5':>7s}{'P@10':>7s}{'MRR':>7s}{'NDCG@10':>9s}{'ms/img (batch 1)':>18s}")
    for m in res["models"]:
        if "error" in m:
            print(f"{m['display'][:33]:34s}  NOT EVALUATED: {m['error']}")
            continue
        q = m["metrics"]
        b1 = m.get("embed_batch1", {}).get("median_ms", "-")
        print(f"{m['display'][:33]:34s}{q['P@1']:>7.3f}{q['P@5']:>7.3f}{q['P@10']:>7.3f}{q['MRR']:>7.3f}{q['NDCG@10']:>9.3f}{b1:>18}")
    print(f"chance precision (a random ranking): {res['models'][0]['metrics']['chance_precision']:.3f}" if "metrics" in res["models"][0] else "")
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
