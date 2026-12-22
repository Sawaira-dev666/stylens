"""Garment detector.

* Real mode: a fine-tuned YOLOv8n checkpoint (weights/best.pt) via Ultralytics.
* Demo mode: if no trained weights exist, a GrabCut-based heuristic splits the detected
  person/object into top / bottom / footwear regions so the whole app is runnable
  end-to-end. Demo boxes are NOT learned detections and the API reports mode="demo".
"""
import os
import re

import cv2
import numpy as np

# Map DeepFashion2 / Fashionpedia style labels to coarse categories used by the language stage.
# Matching is done on whole words (plurals folded), never on substrings, and sleeve-length phrases are
# removed first. Substring matching used to send DeepFashion2's "short sleeve top" to "bottom" because it
# contains the word "short".
CATEGORY_KEYWORDS = [
    ("dress", {"dress", "jumpsuit", "romper"}),
    ("outerwear", {"outwear", "outerwear", "jacket", "coat", "blazer", "cardigan", "hoodie", "cape", "parka"}),
    ("bottom", {"trouser", "pant", "jean", "short", "skirt", "legging"}),
    ("shoes", {"shoe", "sneaker", "boot", "sandal", "heel", "loafer"}),
    ("legwear", {"sock", "tight", "stocking"}),
    ("accessory", {"bag", "wallet", "hat", "cap", "scarf", "belt", "glasse", "glass", "sunglasse", "tie", "watch",
                   "glove", "umbrella", "headband", "hair", "head", "jewelry", "jewellery", "necklace", "bracelet"}),
    ("top", {"top", "shirt", "tee", "t", "sweater", "sweatshirt", "vest", "sling", "blouse", "tank", "polo"}),
]
_SLEEVE_PHRASES = re.compile(r"\b(short|long|three quarter|3/4)\s+sleeve[sd]?\b|\bsleeveless\b")


def categorize(label: str) -> str:
    """Map a detector class name to a coarse category; returns "other" when nothing matches
    (previously unknown labels were silently called "top")."""
    l = _SLEEVE_PHRASES.sub(" ", label.lower())
    words = re.findall(r"[a-z]+", l)
    folded = {w for w in words} | {w[:-1] for w in words if w.endswith("s") and len(w) > 2}
    for cat, kws in CATEGORY_KEYWORDS:
        if folded & kws:
            return cat
    return "other"


class Detector:
    def __init__(self, weights: str | None = None, conf: float | None = None, iou: float = 0.5):
        # confidence threshold for the app (evaluation uses ~0.001 to trace full precision-recall curves)
        self.conf = float(os.getenv("YOLO_CONF", "0.25")) if conf is None else conf
        self.iou = iou
        self.model = None
        self.mode = "demo"
        weights = weights or os.getenv("YOLO_WEIGHTS", "weights/best.pt")
        if weights and os.path.exists(weights):
            try:
                from ultralytics import YOLO  # optional heavy dependency

                self.model = YOLO(weights)
                self.mode = "yolov8"
                self._warm_up()
            except Exception as exc:  # pragma: no cover
                print(f"[detector] could not load YOLO weights ({exc}); falling back to demo mode")

    def _warm_up(self):
        """One throwaway inference at start-up. The first call pays one-off costs (lazy initialisation, thread pools);
        without this the first user scan took ~7 s while later scans took ~0.1 s."""
        try:
            self.model.predict(np.zeros((512, 512, 3), np.uint8), imgsz=512, conf=self.conf, iou=self.iou, verbose=False)
        except Exception as exc:  # pragma: no cover
            print(f"[detector] warm-up failed ({exc}); first scan will be slower")

    def detect(self, img_rgb_512: np.ndarray):
        """Returns list of {label, category, confidence, box=(x1,y1,x2,y2) in input pixels}."""
        if self.model is not None:
            # Ultralytics treats NumPy arrays as BGR (OpenCV convention); our pipeline holds RGB.
            bgr = np.ascontiguousarray(img_rgb_512[..., ::-1])
            res = self.model.predict(bgr, imgsz=img_rgb_512.shape[0], conf=self.conf, iou=self.iou, verbose=False)[0]
            out = []
            for b in res.boxes:
                label = res.names[int(b.cls)]
                out.append({"label": label, "category": categorize(label), "confidence": float(b.conf),
                            "box": tuple(float(v) for v in b.xyxy[0].tolist())})
            return out
        return self._demo(img_rgb_512)

    def _demo(self, img):
        size = img.shape[0]
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        mask = np.zeros(img.shape[:2], np.uint8)
        m = int(size * 0.06)
        rect = (m, m, size - 2 * m, size - 2 * m)
        try:
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            cv2.grabCut(bgr, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
            fg = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            ys, xs = np.where(fg > 0)
            x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
            if (x2 - x1) * (y2 - y1) < 0.12 * size * size:
                raise ValueError("foreground too small")
        except Exception:
            x1, y1, x2, y2 = size * 0.2, size * 0.08, size * 0.8, size * 0.94
        w, h = x2 - x1, y2 - y1
        # shrink to the central body column so arms/background contaminate less
        bx1, bx2 = x1 + w * 0.12, x2 - w * 0.12
        regions = [
            ("top", "top", 0.20, 0.55, 0.78),
            ("trousers", "bottom", 0.55, 0.90, 0.70),
            ("shoes", "shoes", 0.90, 1.00, 0.55),
        ]
        out = []
        for label, cat, a, b, conf in regions:
            out.append({"label": label, "category": cat, "confidence": conf,
                        "box": (float(bx1), float(y1 + h * a), float(bx2), float(y1 + h * b))})
        return out
