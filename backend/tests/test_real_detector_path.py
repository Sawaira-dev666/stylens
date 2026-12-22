"""Behaviour that only matters once real YOLO weights are loaded (checked with a fake model; no weights needed)."""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ml.detector import Detector  # noqa: E402
from ml.generator import rule_advice  # noqa: E402
from ml.summarise import display_name, summarise_items  # noqa: E402


class FakeModel:
    def __init__(self):
        self.seen = None

    def predict(self, arr, **kw):
        self.seen = arr
        box = SimpleNamespace(cls=0, conf=0.9, xyxy=[SimpleNamespace(tolist=lambda: [1, 2, 3, 4])])
        return [SimpleNamespace(boxes=[box], names={0: "shoe"})]


def test_detector_hands_bgr_to_ultralytics():
    d = Detector(weights="/nonexistent")
    d.model, d.mode = FakeModel(), "yolov8"
    rgb = np.zeros((4, 4, 3), np.uint8)
    rgb[..., 0] = 200                       # pure "red" in RGB
    out = d.detect(rgb)
    assert d.model.seen[0, 0].tolist() == [0, 0, 200]   # red must now sit in the BGR blue slot
    assert out[0]["label"] == "shoe" and out[0]["category"] == "shoes"


def test_conf_env_override(monkeypatch=None):
    os.environ["YOLO_CONF"] = "0.4"
    try:
        assert Detector(weights="/nonexistent").conf == 0.4
    finally:
        del os.environ["YOLO_CONF"]
    assert Detector(weights="/nonexistent").conf == 0.25


ITEMS = [
    {"label": "dress", "category": "dress", "colour": "pink", "confidence": .9},
    {"label": "shoe", "category": "shoes", "colour": "black", "confidence": .8},
    {"label": "shoe", "category": "shoes", "colour": "grey", "confidence": .7},
    {"label": "bag, wallet", "category": "accessory", "colour": "tan", "confidence": .6},
    {"label": "belt", "category": "accessory", "colour": "tan", "confidence": .4},
]


def test_summarise_dedupes_and_names():
    assert display_name("headband, head covering, hair accessory") == "headband"
    s = summarise_items(ITEMS)
    assert [i["label"] for i in s] == ["dress", "shoe", "bag", "belt"]
    shoe = next(i for i in s if i["label"] == "shoe")
    assert shoe["colour"] == "black" and shoe["count"] == 2     # highest-confidence box wins, count kept
    assert len(ITEMS) == 5                                      # input list is not modified


def test_advice_reads_naturally_and_skips_present_accessories():
    text = rule_advice(summarise_items(ITEMS), "party")
    assert "black shoe, black shoe" not in text and "bag, wallet" not in text
    assert "tan bag" in text
    for seed in range(40):                                      # whatever the random pick, never suggest a belt/bag we saw
        t = rule_advice(summarise_items(ITEMS), "party", seed=seed + 1).split("As an accessory, try ")[1]
        assert "belt" not in t and "bag" not in t and "tote" not in t


def test_warm_up_runs_one_inference():
    d = Detector(weights="/nonexistent")
    calls = []
    d.model = SimpleNamespace(predict=lambda *a, **k: calls.append(a[0].shape))
    d._warm_up()
    assert calls == [(512, 512, 3)]


def test_palette_names_for_shades_seen_in_real_photos():
    from ml.colours import is_neutral, nearest_name
    assert nearest_name((86, 121, 137)) == "denim blue"
    assert nearest_name((48, 66, 88)) == "slate blue"          # was "charcoal"; not "denim", which is a fabric
    assert nearest_name((54, 57, 63)) == "charcoal"            # real charcoal must stay charcoal
    assert nearest_name((232, 185, 160)) == "peach"            # was "beige"
    assert is_neutral("slate blue") and not is_neutral("peach")


def _patch(colour_rgb, skin_rgb, skin_share, n=400):
    """40x10 'photo' patch: skin_share of the pixels are skin-coloured, the rest colour_rgb."""
    px = np.empty((n, 3), np.uint8)
    cut = int(n * skin_share)
    px[:cut], px[cut:] = skin_rgb, colour_rgb
    np.random.default_rng(1).shuffle(px)
    return px.reshape(10, 40, 3)


def test_skin_filter_for_small_items():
    from ml.colours import dominant_colour, skin_mask
    full = (0, 0, 40, 10)
    skin = (190, 140, 110)
    assert skin_mask(np.array([skin, (232, 185, 160), (110, 75, 55)], np.uint8)).all()          # light..dark skin
    assert not skin_mask(np.array([(18, 18, 20), (22, 30, 55), (240, 240, 240), (110, 105, 95)], np.uint8)).any()
    assert dominant_colour(_patch((18, 18, 20), skin, 0.3), full, centre_frac=1.0, exclude_skin=True)["name"] == "black"
    assert dominant_colour(_patch((18, 18, 20), skin, 0.8), full, centre_frac=1.0, exclude_skin=True)["name"] == "unknown"
    assert dominant_colour(_patch(skin, skin, 1.0), full, centre_frac=1.0, exclude_skin=True)["name"] == "unknown"
    # without the flag the old behaviour is unchanged (skin can win)
    assert dominant_colour(_patch((18, 18, 20), skin, 0.8), full, centre_frac=1.0)["name"] != "unknown"


def test_pipeline_unknown_colour_and_names_flow_to_api_and_text():
    from ml.pipeline import Pipeline
    img = np.zeros((512, 512, 3), np.uint8)
    img[:] = (20, 40, 110)                       # a blue garment everywhere...
    img[40:90, 200:300] = (190, 140, 110)        # ...except a skin-coloured patch where the "glasses" box sits

    class Fake:
        mode = "yolov8"

        def detect(self, im):
            mk = lambda l, c, box: {"label": l, "category": c, "confidence": .9, "box": box}
            return [mk("top, t-shirt, sweatshirt", "top", (0, 120, 512, 500)), mk("glasses", "accessory", (200, 40, 300, 90))]

    p = Pipeline()
    p.detector = Fake()
    r = p.run(img, "casual")
    by = {d["label"]: d for d in r["detections"]}
    assert by["top, t-shirt, sweatshirt"]["name"] == "top" and by["glasses"]["name"] == "glasses"
    assert by["glasses"]["colour"] == "unknown" and by["glasses"]["hex"] == "#00000000"
    assert by["top, t-shirt, sweatshirt"]["colour"] != "unknown"
    assert "glasses" not in r["advice"] and "unknown" not in r["advice"]       # unreadable colour never reaches the text
