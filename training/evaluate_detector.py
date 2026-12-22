#!/usr/bin/env python3
"""Evaluate trained detector weights on THIS computer (CPU is fine) and write eval_summary.json.

    python training\\evaluate_detector.py --weights C:\\data\\runs\\det_yolov8n\\weights\\best.pt --data C:\\data\\stylelens_yolo\\data.yaml

Reports, for the val and test splits: precision, recall, F1, mAP50, mAP50-95 and per-class mAP50-95 together with how
many examples each class has (scores for classes with fewer than 30 examples are flagged as unreliable). Also measures
single-image CPU latency (mean / median / P95 / FPS) end to end through Ultralytics, model size and checksum.
Nothing is estimated: every number comes from this run."""
import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_detector as td  # noqa: E402  (reuses metrics_from_val, dataset_info, environment, sha256_file)

MIN_SUPPORT = 30


def latency_stats(ms):
    s = sorted(ms)
    n = len(s)
    pct = lambda p: s[min(n - 1, max(0, math.ceil(p / 100 * n) - 1))]
    med = statistics.median(s)
    return {"n_images": n, "mean_ms": round(statistics.fmean(s), 2), "median_ms": round(med, 2),
            "p95_ms": round(pct(95), 2), "max_ms": round(s[-1], 2), "fps_from_median": round(1000 / med, 2)}


def per_class_table(metrics, class_counts):
    """Join per-class mAP with the number of examples; flag classes too rare to judge."""
    rows = []
    for name, m in (metrics.get("per_class_mAP50_95") or {}).items():
        n = class_counts.get(name, 0)
        rows.append({"class": name, "instances": n, "mAP50_95": round(m, 4) if n else None, "reliable": n >= MIN_SUPPORT})
    return sorted(rows, key=lambda r: -r["instances"])


def benchmark_latency(model, image_paths, n, conf, imgsz):
    import cv2
    paths = list(image_paths)
    random.Random(0).shuffle(paths)
    paths = paths[:n]
    imgs = [cv2.imread(str(p)) for p in paths]                 # BGR, like the app after conversion
    for im in imgs[:3]:                                        # warm-up, not timed
        model.predict(im, imgsz=imgsz, conf=conf, device="cpu", verbose=False)
    times = []
    for im in imgs:
        t = time.perf_counter()
        model.predict(im, imgsz=imgsz, conf=conf, device="cpu", verbose=False)
        times.append((time.perf_counter() - t) * 1000)
    return latency_stats(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--latency-images", type=int, default=100)
    ap.add_argument("--latency-conf", type=float, default=0.25, help="confidence used by the app")
    ap.add_argument("--out", default=None, help="folder for eval_summary.json (default: next to the weights)")
    a = ap.parse_args()
    from ultralytics import YOLO

    w = Path(a.weights)
    out = Path(a.out) if a.out else w.parent.parent / "eval_cpu"
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(w))
    names = [model.names[i] for i in sorted(model.names)]
    info = td.dataset_info(a.data)
    counts = (info.get("manifest") or {}).get("class_counts", {})
    evals = {}
    for split in ("val", "test"):
        m = model.val(data=a.data, split=split, imgsz=a.imgsz, batch=a.batch, workers=0, device="cpu",
                      plots=(split == "test"), project=str(out), name=f"eval_{split}", exist_ok=True)
        e = td.metrics_from_val(m, names)
        e["per_class"] = per_class_table(e, counts.get(split, {}))
        evals[split] = e
    test_dir = Path(a.data).parent / "images" / "test"
    lat = benchmark_latency(model, sorted(test_dir.glob("*.*")), a.latency_images, a.latency_conf, a.imgsz)
    summary = {
        "weights": {"path": str(w), "size_mb": round(w.stat().st_size / 1e6, 2), "sha256": td.sha256_file(w)},
        "environment": td.environment(), "dataset": info, "evaluation": evals,
        "cpu_latency_batch1_end_to_end": lat,
        "notes": ["val was also used by Ultralytics to pick best.pt during training, so val is slightly optimistic; "
                  "test is a held-out split the training never saw",
                  f"per-class scores for classes with < {MIN_SUPPORT} examples in the split are unreliable",
                  "latency = Ultralytics preprocess + inference + NMS on one image at a time on this CPU, "
                  "image already decoded; it excludes the StyleLens colour and text stages"],
    }
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EVALUATION ON THIS CPU ===")
    for s, e in evals.items():
        print(f"{s:5s} P={e['precision']:.3f} R={e['recall']:.3f} F1={e['f1_from_mean_p_r']:.3f} "
              f"mAP50={e['mAP50']:.3f} mAP50-95={e['mAP50_95']:.3f}")
    print(f"test per-class (mAP50-95, examples; * = fewer than {MIN_SUPPORT} examples, unreliable):")
    for r in evals["test"]["per_class"]:
        print(f"  {r['class'][:40]:40s} {r['mAP50_95'] if r['mAP50_95'] is not None else '-':>8}  n={r['instances']}{'' if r['reliable'] else ' *'}")
    print(f"latency batch=1: {lat}")
    print("saved ->", out / "eval_summary.json")


if __name__ == "__main__":
    main()
