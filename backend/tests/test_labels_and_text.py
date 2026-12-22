"""Regression tests for defects found in the Phase 1 audit. Pure-Python: no API server or ML weights needed."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ml.detector import categorize  # noqa: E402
from ml.generator import rule_advice  # noqa: E402

DEEPFASHION2 = {
    "short sleeve top": "top", "long sleeve top": "top", "short sleeve outwear": "outerwear",
    "long sleeve outwear": "outerwear", "vest": "top", "sling": "top", "shorts": "bottom", "trousers": "bottom",
    "skirt": "bottom", "short sleeve dress": "dress", "long sleeve dress": "dress", "vest dress": "dress",
    "sling dress": "dress",
}


def test_deepfashion2_classes_map_correctly():
    for label, expected in DEEPFASHION2.items():
        assert categorize(label) == expected, label


def test_fashionpedia_style_labels():
    assert categorize("shirt, blouse") == "top"
    assert categorize("top, t-shirt, sweatshirt") == "top"
    assert categorize("tights, stockings") == "legwear"
    assert categorize("bag, wallet") == "accessory"
    assert categorize("headband, head covering, hair accessory") == "accessory"
    assert categorize("jumpsuit") == "dress"


def test_unknown_label_is_other_not_top():
    assert categorize("spaceship") == "other"


def _items():
    return [{"category": "top", "label": "shirt", "colour": "navy"},
            {"category": "bottom", "label": "trousers", "colour": "grey"}]


def test_indefinite_article():
    assert "For an office setting" in rule_advice(_items(), "office")
    assert "For a casual setting" in rule_advice(_items(), "casual")
    assert "a office" not in rule_advice(_items(), "office")


def test_pipeline_feeds_trained_detector_unenhanced_image():
    from ml.pipeline import Pipeline

    class Spy:
        mode = "yolov8"
        seen = None

        def detect(self, img):
            Spy.seen = img
            return []

    p = Pipeline()
    p.detector = Spy()
    img = np.random.randint(0, 255, (300, 200, 3), np.uint8)
    p.run(img)
    from ml.preprocess import letterbox
    assert np.array_equal(Spy.seen, letterbox(img, 512)[0])  # un-enhanced, exactly as in training
