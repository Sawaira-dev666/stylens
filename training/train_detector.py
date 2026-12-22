#!/usr/bin/env python3
"""Fine-tune a YOLOv8 detector on the converted Fashionpedia dataset, evaluate on val AND test, and write a
traceable train_summary.json (args, hardware, library versions, dataset manifest, metrics, weights checksum).

    python training/train_detector.py --data /content/stylelens_yolo/data.yaml --model yolov8n.pt --epochs 30
    python training/train_detector.py --data ... --epochs 3 --fraction 0.05 --name pilot      # quick pipeline check
    python training/train_detector.py --data ... --resume /path/to/run/weights/last.pt        # after a disconnect

Designed for a free Colab/Kaggle GPU (see notebooks/stylelens_detector_colab.ipynb). The older yolo_finetune.py is kept
as the original baseline. Speed numbers are measured on the TRAINING device, not on the StyleLens CPU.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

SCRIPT_VERSION = "1.0"


def f1_from(p, r):
    return 0.0 if (p + r) == 0 else 2 * p * r / (p + r)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def metrics_from_val(m, names):
    """Turn an Ultralytics DetMetrics object into plain, JSON-safe numbers.
    precision/recall are class-means at the confidence that maximises F1; F1 is derived from those two means.
    Classes with no instances in a split get the overall mean from Ultralytics, so read per-class values together
    with the instance counts that the summary stores from the dataset manifest."""
    box = m.box
    out = {"precision": float(box.mp), "recall": float(box.mr), "mAP50": float(box.map50), "mAP50_95": float(box.map)}
    out["f1_from_mean_p_r"] = f1_from(out["precision"], out["recall"])
    maps = [float(x) for x in box.maps]
    if len(maps) == len(names):
        out["per_class_mAP50_95"] = dict(zip(names, maps))
    out["speed_ms_per_image_on_training_device"] = {k: float(v) for k, v in dict(m.speed).items()}
    return out


def dataset_info(data_yaml):
    mf = Path(data_yaml).parent / "manifest.json"
    if not mf.exists():
        return {"manifest": None}
    m = json.load(open(mf, encoding="utf-8"))
    keep = ("script_version", "created_utc", "seed", "classes", "images", "boxes", "class_counts", "dropped",
            "source_files", "split_policy", "licence_note", "limit")
    return {"manifest": {k: m.get(k) for k in keep}, "manifest_sha256": sha256_file(mf)}


def environment():
    env = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        env["torch"] = None
    try:
        import ultralytics
        env["ultralytics"] = ultralytics.__version__
    except Exception:
        env["ultralytics"] = None
    return env


def status_label(fraction, epochs):
    if fraction < 1.0:
        return f"Fine-tuned PILOT (trained on {fraction:.0%} of the training images for {epochs} epochs); evaluated on val and test"
    return f"Fine-tuned (trained on Colab/Kaggle, {epochs} epochs); evaluated on val and test"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data.yaml produced by prepare_fashionpedia.py")
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n.pt (primary) or yolov8s.pt (comparison E1)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of training images to use (pilot runs)")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--project", default="runs", help="output folder (use a Google Drive path on Colab)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", default=None, help="path to last.pt of an interrupted run")
    a = ap.parse_args()
    a.name = a.name or "det_" + Path(a.model).stem

    from ultralytics import YOLO  # imported late so the helpers above can be unit-tested without it

    t0, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    model = YOLO(a.resume if a.resume else a.model)  # COCO-pretrained start (transfer learning)
    if a.resume:
        model.train(resume=True)
    else:
        model.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, workers=a.workers,
                    fraction=a.fraction, patience=a.patience, seed=a.seed, project=a.project, name=a.name,
                    exist_ok=True, optimizer="AdamW", lr0=0.001, cos_lr=True, weight_decay=0.0005, mosaic=1.0,
                    fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, scale=0.5, translate=0.1, plots=True)
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    train_seconds = time.time() - t0

    best_model = YOLO(str(best))
    names = [best_model.names[i] for i in sorted(best_model.names)]
    evals = {}
    for split in ("val", "test"):
        m = best_model.val(data=a.data, split=split, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                           plots=(split == "test"), project=str(save_dir), name=f"eval_{split}", exist_ok=True)
        evals[split] = metrics_from_val(m, names)

    summary = {
        "script": "train_detector.py", "script_version": SCRIPT_VERSION, "started_utc": started,
        "train_seconds_including_setup": round(train_seconds, 1), "args": vars(a),
        "status": status_label(a.fraction, a.epochs), "environment": environment(), "dataset": dataset_info(a.data),
        "weights": {"path": str(best), "size_mb": round(best.stat().st_size / 1e6, 2), "sha256": sha256_file(best)},
        "evaluation": evals,
        "notes": ["speed is measured on the training GPU, not on a StyleLens CPU; benchmark locally before quoting latency",
                  "test = seeded hold-out from the official train split; val = official validation split",
                  "results.csv in the run folder holds the per-epoch training curves"],
    }
    (save_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for s, e in evals.items():
        print(f"{s:5s} P={e['precision']:.3f} R={e['recall']:.3f} F1={e['f1_from_mean_p_r']:.3f} "
              f"mAP50={e['mAP50']:.3f} mAP50-95={e['mAP50_95']:.3f}")
    print("weights ->", best)
    print("summary ->", save_dir / "train_summary.json")


if __name__ == "__main__":
    main()
