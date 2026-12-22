"""GrabCut garment masks: mask code, mask-based colour, pipeline fields, and the evaluation script (synthetic data)."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

from ml.colours import dominant_colour, nearest_name  # noqa: E402
from ml.segment import box_mask, grabcut_mask, mask_scores, mask_to_polygon  # noqa: E402


def _scene(bg=(120, 130, 150), fg=(200, 40, 50), axes=(70, 150)):
    img = np.full((512, 512, 3), bg, np.uint8)
    gt = np.zeros((512, 512), np.uint8)
    cv2.ellipse(img, (256, 300), axes, 0, 0, 360, fg, -1)
    cv2.ellipse(gt, (256, 300), axes, 0, 0, 360, 1, -1)
    return img, gt


def test_grabcut_beats_whole_box_on_a_clean_scene():
    img, gt = _scene()
    box = (170, 130, 340, 470)
    mask, method = grabcut_mask(img, box)
    assert method == "grabcut" and mask.shape == (512, 512) and set(np.unique(mask)) <= {0, 1}
    gc, bx = mask_scores(mask, gt, box), mask_scores(box_mask(img.shape, box), gt, box)
    assert gc["iou"] > 0.9 and gc["iou"] > bx["iou"] + 0.2
    assert 0.9 < gc["dice"] <= 1.0 and 0 <= gc["pixel_accuracy_in_box"] <= 1


def test_tiny_or_empty_boxes_fall_back_to_the_box():
    img, _ = _scene()
    for box in [(10, 10, 14, 14), (50, 50, 50, 200), (-30, -30, 5, 5)]:
        m, method = grabcut_mask(img, box)
        assert method == "box" and m.shape == (512, 512)


def test_mask_scores_edge_cases():
    z = np.zeros((20, 20), np.uint8)
    assert mask_scores(z, z)["iou"] == 1.0                      # both empty: perfect agreement
    a = z.copy(); a[:10] = 1
    s = mask_scores(a, z)
    assert s["iou"] == 0.0 and s["precision"] == 0.0 and s["recall"] == 0.0
    b = z.copy(); b[:5] = 1
    s = mask_scores(b, a)                                        # b is the top half of a
    assert abs(s["iou"] - 0.5) < 1e-9 and s["precision"] == 1.0 and s["recall"] == 0.5 and abs(s["dice"] - 2 / 3) < 1e-9


def test_polygon_is_bounded_and_simple():
    img, gt = _scene()
    poly = mask_to_polygon(gt)
    assert 3 <= len(poly) <= 80 and poly.min() >= 0 and poly.max() < 512
    assert len(mask_to_polygon(np.zeros((9, 9), np.uint8))) == 0


def test_colour_comes_from_the_garment_not_the_background():
    # small blue garment on a red background, inside a loose box: the box centre is mostly red
    img, gt = _scene(bg=(200, 40, 40), fg=(30, 60, 170), axes=(30, 60))
    box = (156, 200, 356, 400)
    garment = nearest_name((30, 60, 170))
    assert nearest_name((200, 40, 40)) != garment
    mask, method = grabcut_mask(img, box)
    assert method == "grabcut"
    assert dominant_colour(img, box, mask=mask)["name"] == garment
    assert dominant_colour(img, box)["name"] != garment         # without the mask the background wins: that is the bug fixed
    assert dominant_colour(img, box, mask=np.zeros((512, 512), np.uint8))["name"] != "unknown"   # empty mask: old path


def _fake_detector():
    class Fake:
        mode = "yolov8"

        def detect(self, im):
            return [{"label": "dress", "category": "dress", "confidence": .9, "box": (170, 130, 340, 470)}]
    return Fake()


def test_pipeline_emits_polygon_method_and_stage_timing():
    from ml.pipeline import Pipeline
    img, _ = _scene()
    p = Pipeline(); p.detector = _fake_detector(); p.segmentation = "grabcut"
    r = p.run(img, "casual")
    d = r["detections"][0]
    assert d["mask_method"] == "grabcut" and len(d["polygon"]) >= 3
    assert all(0 <= x <= 1 and 0 <= y <= 1 for x, y in d["polygon"])
    assert r["latency_ms"]["segmentation"] > 0 and "colour" in r["latency_ms"]
    assert abs(r["latency_ms"]["total"] - sum(r["latency_ms"][k] for k in ("preprocess", "detection", "segmentation", "colour", "generation"))) < 2.0
    p.segmentation = "off"
    r = p.run(img, "casual")
    assert r["detections"][0]["polygon"] == [] and r["detections"][0]["mask_method"] is None and r["latency_ms"]["segmentation"] < 1.0


def test_demo_mode_never_runs_segmentation():
    from ml.pipeline import Pipeline
    p = Pipeline(); p.detector = _fake_detector(); p.detector.mode = "demo"; p.segmentation = "grabcut"
    r = p.run(_scene()[0], "casual")
    assert r["detections"][0]["polygon"] == [] and r["detections"][0]["mask_method"] is None


def test_evaluation_script_on_a_synthetic_dataset(tmp_path):
    import evaluate_segmentation as ev
    (tmp_path / "images" / "val").mkdir(parents=True)
    img, gt = _scene()
    cv2.imwrite(str(tmp_path / "images" / "val" / "a.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    ring = cv2.ellipse2Poly((256, 300), (70, 150), 0, 0, 360, 10)
    coco = {"info": {}, "licenses": [], "attributes": [],
            "categories": [{"id": 1, "name": "dress"}, {"id": 2, "name": "sleeve"}],
            "images": [{"id": 1, "file_name": "a.jpg", "width": 512, "height": 512}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [186, 150, 140, 300], "iscrowd": 0,
                 "segmentation": [ring.flatten().astype(float).tolist()]},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [186, 150, 40, 40], "iscrowd": 0,          # part class: ignored
                 "segmentation": [[186, 150, 226, 150, 226, 190]]},
                {"id": 3, "image_id": 1, "category_id": 1, "bbox": [0, 0, 100, 100], "iscrowd": 1, "segmentation": {"counts": "x", "size": [512, 512]}}]}
    json.dump(coco, open(tmp_path / "instances_attributes_val2020.json", "w"))
    res = ev.evaluate(tmp_path, n_images=5, seed=1)
    json.dumps(res)                                              # must serialise
    assert res["n_instances"] == 1 and res["per_class"][0]["class"] == "dress" and res["per_class"][0]["reliable"] is False
    assert res["grabcut"]["mean_iou"] > res["box_baseline"]["mean_iou"] + 0.15 and res["win_rate_vs_box"] == 1.0
    assert res["fallback_rate"] == 0.0 and res["latency_ms_per_mask"]["median"] > 0
    assert any("tuned" in n for n in res["notes"])
