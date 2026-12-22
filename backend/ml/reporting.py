"""Model registry and evaluation-report loading for the Model Report page.

Everything shown comes from files that real runs produced (Ultralytics results.csv and evaluate_detector.py's
eval_summary.json). Nothing here computes or invents a metric; when a file is missing the report says so.
Pure Python (no FastAPI) so it can be unit-tested on its own."""
import csv
import json
from pathlib import Path

CURVE_COLUMNS = {
    "epoch": "epoch", "train/box_loss": "train_box_loss", "train/cls_loss": "train_cls_loss",
    "train/dfl_loss": "train_dfl_loss", "val/box_loss": "val_box_loss", "val/cls_loss": "val_cls_loss",
    "val/dfl_loss": "val_dfl_loss", "metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "mAP50", "metrics/mAP50-95(B)": "mAP50_95", "lr/pg0": "lr",
}
ENV_KEYS = ("device", "torch", "ultralytics", "python", "cuda_available")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_training_curve(path):
    """Per-epoch rows from an Ultralytics results.csv (header names may carry padding spaces)."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = {k.strip(): v for k, v in raw.items() if k}
            out = {dst: _num(row[src]) for src, dst in CURVE_COLUMNS.items() if src in row}
            if out.get("epoch") is not None:
                rows.append(out)
    return rows


def best_epoch(rows):
    scored = [r for r in rows if r.get("mAP50_95") is not None]
    return int(max(scored, key=lambda r: r["mAP50_95"])["epoch"]) if scored else None


def load_eval_summary(path):
    """eval_summary.json without local file paths or OS details."""
    path = Path(path)
    if not path.exists():
        return None
    d = json.load(open(path, encoding="utf-8"))
    d.get("weights", {}).pop("path", None)
    d["environment"] = {k: v for k, v in (d.get("environment") or {}).items() if k in ENV_KEYS}
    return d


def build_report(report_dir):
    report_dir = Path(report_dir)
    curve = load_training_curve(report_dir / "results.csv")
    ev = load_eval_summary(report_dir / "eval_summary.json")
    missing = [n for n, ok in (("results.csv", bool(curve)), ("eval_summary.json", ev is not None)) if not ok]
    return {
        "available": not missing, "missing_files": missing,
        "how_to_fill": "Copy results.csv and eval_summary.json from your detector run into backend/reports/detector/",
        "epochs_completed": len(curve), "best_epoch": best_epoch(curve), "training_curve": curve, "evaluation": ev,
    }


def load_seg_report(report_dir):
    """segmentation_eval.json written by training/evaluate_segmentation.py (None sections when it has not been run)."""
    path = Path(report_dir) / "segmentation_eval.json"
    ev = json.load(open(path, encoding="utf-8")) if path.exists() else None
    return {"available": ev is not None, "evaluation": ev,
            "how_to_fill": "Run training/evaluate_segmentation.py; it writes backend/reports/segmentation/segmentation_eval.json"}


def load_embedding_report(report_dir):
    """embedding_eval.json written by training/evaluate_embeddings.py."""
    path = Path(report_dir) / "embedding_eval.json"
    ev = json.load(open(path, encoding="utf-8")) if path.exists() else None
    return {"available": ev is not None, "evaluation": ev,
            "how_to_fill": "Run training/evaluate_embeddings.py; it writes backend/reports/embeddings/embedding_eval.json"}


def _embeddings_entry(emb_report):
    base = {"id": "embeddings", "name": "Visual search / embeddings", "deep_learning": True}
    ev = (emb_report or {}).get("evaluation")
    if not ev:
        return {**base, "model": "OpenCLIP / CLIP ViT-B/32 (pretrained)", "state": "unevaluated",
                "status": "Embedding code and an evaluation script exist; not yet evaluated, and no search page yet."}
    ok = [m for m in ev["models"] if "metrics" in m]
    deep = [m for m in ok if m["kind"] == "pretrained"]
    if not deep:
        errs = "; ".join(m.get("error", "?") for m in ev["models"] if "error" in m) or "no deep model was evaluated"
        return {**base, "model": "OpenCLIP / CLIP ViT-B/32 (pretrained)", "state": "unevaluated",
                "status": f"Evaluation ran but no pretrained model could be used ({errs})."}
    best = max(deep, key=lambda m: m["metrics"]["P@10"])
    hist = next((m for m in ok if m["key"] == "colour_histogram"), None)
    text = (f"Pretrained embeddings (not fine-tuned). Category-level retrieval on {ev['n_garments']} Fashionpedia validation garments: "
            f"P@10 {best['metrics']['P@10']:.2f} for {best['display']}")
    if hist:
        text += f", {hist['metrics']['P@10']:.2f} for a colour histogram"
    text += f", {best['metrics']['chance_precision']:.2f} for chance. No search page yet."
    return {**base, "model": ", ".join(m["display"] for m in deep), "state": "pretrained", "status": text}


def _segmentation_entry(seg_mode, seg_report):
    base = {"id": "segmentation", "name": "Garment segmentation", "deep_learning": False}
    off = seg_mode == "off"
    text = ("Switched off in this running app (SEGMENTATION=off): no masks are drawn and colour is read from the box. "
            "The classical GrabCut method (not deep learning) is implemented. " if off else
            "Classical GrabCut inside each detected box (not deep learning). The mask is also used to read each garment's "
            "colour from garment pixels only.")
    ev = (seg_report or {}).get("evaluation")
    if ev:
        g, b = ev["grabcut"], ev["box_baseline"]
        text += (f"Evaluated" if off else " Evaluated") + (f" on {ev['n_instances']} Fashionpedia validation garments with ground-truth "
                 f"boxes as input: mean IoU {g['mean_iou']:.2f}, against {b['mean_iou']:.2f} for simply taking the whole box.")
    else:
        text += "Not yet evaluated." if off else " Not yet evaluated."
    return {**base, "model": "GrabCut (OpenCV)", "state": "disabled" if off else "classical", "status": text}


def registry(detector_mode, report, seg_report=None, seg_mode="grabcut", emb_report=None):
    """One honest status entry per StyleLens module, including the ones that do not exist."""
    done = report["epochs_completed"]
    if detector_mode == "yolov8":
        if report["evaluation"]:
            det = ("Fine-tuned (YOLOv8n, COCO-pretrained start, trained on Fashionpedia on a Colab GPU; "
                   f"{done} epochs completed) - evaluated on held-out validation and test sets", "evaluated")
        else:
            det = ("Fine-tuned weights loaded - not yet evaluated (no eval_summary.json found)", "unevaluated")
    else:
        det = ("Demo mode: no trained weights loaded; boxes come from a GrabCut heuristic with fixed placeholder "
               "confidences", "demo")
    return [
        {"id": "detector", "name": "Garment detection", "model": "YOLOv8n", "status": det[0], "state": det[1],
         "deep_learning": True},
        {"id": "colour", "name": "Colour extraction", "model": "LAB k-means + CIEDE2000 naming", "deep_learning": False,
         "state": "classical", "status": "Classical algorithm, not deep learning. Not evaluated against ground-truth "
         "colour labels. " + ("The colour is read from the garment's GrabCut mask pixels; if no usable mask exists it falls back to the "
         "centre of the box, where background and skin can leak in." if seg_mode != "off" else
         "The colour is read from the whole box, so background and skin can leak in.")},
        {"id": "stylist", "name": "Styling advice", "model": "Rule-based templates", "deep_learning": False,
         "state": "rule-based", "status": "Deterministic rule-based text, not a neural model. FLAN-T5 LoRA training "
         "scripts exist in training/, but no language model was trained or evaluated."},
        _segmentation_entry(seg_mode, seg_report),
        {"id": "attributes", "name": "Attribute recognition", "model": "-", "deep_learning": True,
         "state": "not-implemented", "status": "Not implemented."},
        _embeddings_entry(emb_report),
        {"id": "compatibility", "name": "Outfit compatibility", "model": "-", "deep_learning": True,
         "state": "not-implemented", "status": "Not implemented (no compatibility dataset was used)."},
        {"id": "recommendations", "name": "Personalised recommendations", "model": "-", "deep_learning": False,
         "state": "not-implemented", "status": "Not implemented."},
    ]
