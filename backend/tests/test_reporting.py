"""Model Report data loading: real-file parsing, privacy, and honest 'missing' behaviour."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ml.reporting import best_epoch, build_report, load_eval_summary, load_training_curve, registry  # noqa: E402

# Ultralytics writes padded header names; reproduce that
HEADER = ("                  epoch,         train/box_loss,         train/cls_loss,         train/dfl_loss,"
          "   metrics/precision(B),      metrics/recall(B),       metrics/mAP50(B),    metrics/mAP50-95(B),"
          "           val/box_loss,           val/cls_loss,           val/dfl_loss,                 lr/pg0")


def _csv(tmp_path):
    (tmp_path / "results.csv").write_text(
        HEADER + "\n"
        "                     1,                1.148,                1.747,                1.235,        0.501,        0.182,          0.2,        0.138,        1.1,        1.7,        1.2,    0.0007\n"
        "                     2,                1.086,                1.454,                1.181,        0.533,         0.34,        0.363,        0.254,        1.0,        1.4,        1.1,    0.0009\n"
        "                     3,                1.057,                1.374,                1.164,        0.587,        0.343,        0.363,        0.241,        1.0,        1.3,        1.1,    0.0009\n")


def _eval(tmp_path):
    json.dump({"weights": {"path": r"C:\data\runs\x\best.pt", "size_mb": 31.8, "sha256": "ab"},
               "environment": {"device": "cpu", "torch": "2", "platform": "Windows-11-secret-host", "python": "3.14"},
               "evaluation": {"val": {"mAP50_95": 0.451}, "test": {"mAP50_95": 0.462}},
               "cpu_latency_batch1_end_to_end": {"median_ms": 56.03}}, open(tmp_path / "eval_summary.json", "w"))


def test_curve_parses_padded_ultralytics_headers(tmp_path):
    _csv(tmp_path)
    rows = load_training_curve(tmp_path / "results.csv")
    assert [r["epoch"] for r in rows] == [1.0, 2.0, 3.0]
    assert rows[1]["mAP50_95"] == 0.254 and rows[0]["train_box_loss"] == 1.148 and rows[2]["val_dfl_loss"] == 1.1
    assert best_epoch(rows) == 2


def test_eval_summary_hides_paths_and_platform(tmp_path):
    _eval(tmp_path)
    d = load_eval_summary(tmp_path / "eval_summary.json")
    assert "path" not in d["weights"] and d["weights"]["size_mb"] == 31.8
    assert "platform" not in d["environment"] and d["environment"]["device"] == "cpu"
    assert "C:\\" not in json.dumps(d) and "secret-host" not in json.dumps(d)


def test_report_is_honest_when_files_are_missing(tmp_path):
    r = build_report(tmp_path)
    assert r["available"] is False and set(r["missing_files"]) == {"results.csv", "eval_summary.json"}
    assert r["training_curve"] == [] and r["evaluation"] is None and r["epochs_completed"] == 0
    _csv(tmp_path); _eval(tmp_path)
    r = build_report(tmp_path)
    assert r["available"] is True and r["epochs_completed"] == 3 and r["best_epoch"] == 2


def test_registry_never_overclaims(tmp_path):
    empty = build_report(tmp_path)
    demo = {m["id"]: m for m in registry("demo", empty)}
    assert demo["detector"]["state"] == "demo"
    assert demo["detector"]["status"].startswith("Demo")
    unev = {m["id"]: m for m in registry("yolov8", empty)}
    assert unev["detector"]["state"] == "unevaluated"
    _csv(tmp_path); _eval(tmp_path)
    ok = {m["id"]: m for m in registry("yolov8", build_report(tmp_path))}
    assert ok["detector"]["state"] == "evaluated" and "3 epochs completed" in ok["detector"]["status"]
    for mid in ("attributes", "compatibility", "recommendations"):
        assert ok[mid]["state"] == "not-implemented"
    assert ok["colour"]["deep_learning"] is False and ok["stylist"]["deep_learning"] is False


def test_segmentation_entry_is_honest(tmp_path):
    from ml.reporting import load_seg_report
    rep = build_report(tmp_path)
    none_yet = {m["id"]: m for m in registry("yolov8", rep, load_seg_report(tmp_path), "grabcut")}["segmentation"]
    assert none_yet["state"] == "classical" and none_yet["deep_learning"] is False and "Not yet evaluated" in none_yet["status"]
    json.dump({"n_instances": 120, "grabcut": {"mean_iou": 0.62}, "box_baseline": {"mean_iou": 0.55}},
              open(tmp_path / "segmentation_eval.json", "w"))
    evald = {m["id"]: m for m in registry("yolov8", rep, load_seg_report(tmp_path), "grabcut")}["segmentation"]
    assert "mean IoU 0.62" in evald["status"] and "0.55" in evald["status"] and "not deep learning" in evald["status"]
    off = {m["id"]: m for m in registry("yolov8", rep, load_seg_report(tmp_path), "off")}["segmentation"]
    assert off["state"] == "disabled" and "Switched off" in off["status"] and "not deep learning" in off["status"]
    assert "mean IoU 0.62" in off["status"]                      # the evaluation still exists and is still reported
    assert "Not yet evaluated" in {m["id"]: m for m in registry("yolov8", rep, None, "off")}["segmentation"]["status"]


def test_embeddings_entry_is_honest(tmp_path):
    from ml.reporting import load_embedding_report
    rep = build_report(tmp_path)
    none_yet = {m["id"]: m for m in registry("yolov8", rep, None, "grabcut", load_embedding_report(tmp_path))}["embeddings"]
    assert none_yet["state"] == "unevaluated" and "not yet evaluated" in none_yet["status"]
    models = [{"key": "openclip_laion2b", "display": "OpenCLIP", "kind": "pretrained", "metrics": {"P@10": 0.71, "chance_precision": 0.06}},
              {"key": "clip_openai", "display": "CLIP", "kind": "pretrained", "error": "no network"},
              {"key": "colour_histogram", "display": "Colour histogram", "kind": "baseline", "metrics": {"P@10": 0.31, "chance_precision": 0.06}}]
    json.dump({"n_garments": 3000, "models": models}, open(tmp_path / "embedding_eval.json", "w"))
    done = {m["id"]: m for m in registry("yolov8", rep, None, "grabcut", load_embedding_report(tmp_path))}["embeddings"]
    assert done["state"] == "pretrained" and "not fine-tuned" in done["status"]
    assert "P@10 0.71 for OpenCLIP" in done["status"] and "0.31 for a colour histogram" in done["status"] and "0.06 for chance" in done["status"]
    json.dump({"n_garments": 3000, "models": [models[1]]}, open(tmp_path / "embedding_eval.json", "w"))
    failed = {m["id"]: m for m in registry("yolov8", rep, None, "grabcut", load_embedding_report(tmp_path))}["embeddings"]
    assert failed["state"] == "unevaluated" and "no network" in failed["status"]
