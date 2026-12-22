"""Tests for the pure helpers in training/train_detector.py (Ultralytics itself is not needed)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
import train_detector as td  # noqa: E402


def test_f1():
    assert td.f1_from(0.5, 0.5) == 0.5
    assert abs(td.f1_from(0.8, 0.4) - 0.5333333) < 1e-6
    assert td.f1_from(0, 0) == 0.0


def test_metrics_from_val_is_json_safe_and_complete():
    fake = SimpleNamespace(box=SimpleNamespace(mp=0.6, mr=0.4, map50=0.5, map=0.3, maps=[0.1, 0.5]),
                           speed={"preprocess": 0.5, "inference": 3.2, "postprocess": 1.0})
    out = td.metrics_from_val(fake, ["shirt", "shoe"])
    json.dumps(out)                                                       # must serialise
    assert out["mAP50_95"] == 0.3 and out["per_class_mAP50_95"] == {"shirt": 0.1, "shoe": 0.5}
    assert abs(out["f1_from_mean_p_r"] - 0.48) < 1e-9
    assert out["speed_ms_per_image_on_training_device"]["inference"] == 3.2
    mismatch = td.metrics_from_val(fake, ["only_one"])                    # class-count mismatch: no misleading names
    assert "per_class_mAP50_95" not in mismatch


def test_status_label_marks_pilots():
    assert "PILOT" in td.status_label(0.05, 3)
    assert "PILOT" not in td.status_label(1.0, 30)


def test_dataset_info_reads_manifest(tmp_path):
    (tmp_path / "data.yaml").write_text("x")
    assert td.dataset_info(tmp_path / "data.yaml") == {"manifest": None}
    (tmp_path / "manifest.json").write_text(json.dumps({"classes": ["a"], "images": {"train": 1}, "seed": 42}))
    info = td.dataset_info(tmp_path / "data.yaml")
    assert info["manifest"]["classes"] == ["a"] and len(info["manifest_sha256"]) == 64


def test_latency_stats_and_support_flags():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
    import evaluate_detector as ev
    s = ev.latency_stats(list(range(1, 101)))          # 1..100 ms
    assert s["median_ms"] == 50.5 and s["p95_ms"] == 95 and s["max_ms"] == 100 and s["n_images"] == 100
    assert s["fps_from_median"] == round(1000 / 50.5, 2)
    rows = ev.per_class_table({"per_class_mAP50_95": {"shoe": 0.4, "umbrella": 0.0}}, {"shoe": 2000, "umbrella": 1})
    assert rows[0]["class"] == "shoe" and rows[0]["reliable"] is True
    assert rows[1]["class"] == "umbrella" and rows[1]["reliable"] is False
