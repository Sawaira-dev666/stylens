"""End-to-end pipeline: preprocess -> detect -> colour -> generate, with per-stage latency."""
import os
import time

import cv2
import numpy as np

from .colours import dominant_colour
from .summarise import SKIN_ADJACENT, display_name
from .detector import Detector
from .generator import OCCASIONS, StyleGenerator
from .preprocess import preprocess
from .segment import grabcut_mask, mask_to_polygon
from .summarise import summarise_items


class Pipeline:
    def __init__(self):
        self.detector = Detector()
        self.generator = StyleGenerator()
        # "grabcut" (classical, default) or "off". Masks are only computed for a trained detector, never for demo boxes.
        self.segmentation = os.getenv("SEGMENTATION", "grabcut").lower()
        self.max_segments = int(os.getenv("MAX_SEGMENTS", "8"))

    @staticmethod
    def decode(data: bytes) -> np.ndarray:
        arr = np.frombuffer(data, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("File is not a decodable image")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def run(self, img_rgb: np.ndarray, occasion: str = "casual") -> dict:
        occasion = occasion if occasion in OCCASIONS else "casual"
        H, W = img_rgb.shape[:2]
        t0 = time.perf_counter()
        pre = preprocess(img_rgb)
        t1 = time.perf_counter()
        # The GrabCut demo heuristic benefits from CLAHE. A trained YOLO model, however, was fine-tuned on
        # un-enhanced images (training/yolo_finetune.py applies no CLAHE), so it must see the same distribution.
        det_input = pre["enhanced"] if self.detector.mode == "demo" else pre["letterboxed"]
        dets = self.detector.detect(det_input)
        t2 = time.perf_counter()
        scale, (px, py), size = pre["scale"], pre["pad"], pre["size"]
        masks = [None] * len(dets)
        if self.segmentation == "grabcut" and self.detector.mode != "demo":
            for i in sorted(range(len(dets)), key=lambda j: -dets[j]["confidence"])[: self.max_segments]:
                masks[i] = grabcut_mask(pre["letterboxed"], dets[i]["box"])      # (mask, "grabcut" | "box")
        tseg = time.perf_counter()
        items = []
        for d, seg in zip(dets, masks):
            x1, y1, x2, y2 = d["box"]
            m, method = seg if seg else (None, None)
            use = m if method == "grabcut" else None          # a plain-box fallback adds nothing: use the old colour path
            col = dominant_colour(pre["letterboxed"], (x1, y1, x2, y2), exclude_skin=display_name(d["label"]) in SKIN_ADJACENT, mask=use)
            poly = []
            if use is not None:
                pts = mask_to_polygon(use)
                poly = [[round(min(1.0, max(0.0, (float(a) - px) / scale / W)), 4), round(min(1.0, max(0.0, (float(b) - py) / scale / H)), 4)] for a, b in pts]
            # map letterbox pixels back to normalised original-image coordinates
            nx1, ny1 = max(0.0, (x1 - px) / scale / W), max(0.0, (y1 - py) / scale / H)
            nx2, ny2 = min(1.0, (x2 - px) / scale / W), min(1.0, (y2 - py) / scale / H)
            items.append({
                "label": d["label"], "category": d["category"], "confidence": round(d["confidence"], 3),
                "box": [round(nx1, 4), round(ny1, 4), round(nx2 - nx1, 4), round(ny2 - ny1, 4)],
                "name": display_name(d["label"]), "colour": col["name"], "hex": col["hex"],
                "polygon": poly, "mask_method": method,
            })
        t3 = time.perf_counter()
        advice, engine, prompt = self.generator.generate(summarise_items(items), occasion)
        t4 = time.perf_counter()
        ms = lambda a, b: round((b - a) * 1000, 1)
        return {
            "detections": items,
            "colours": [{"item": i["label"], "name": i["colour"], "hex": i["hex"]} for i in items],
            "advice": advice, "engine": engine, "mode": self.detector.mode, "prompt": prompt,
            "occasion": occasion, "width": W, "height": H,
            "latency_ms": {"preprocess": ms(t0, t1), "detection": ms(t1, t2), "segmentation": ms(t2, tseg), "colour": ms(tseg, t3),
                           "generation": ms(t3, t4), "total": ms(t0, t4)},
        }
