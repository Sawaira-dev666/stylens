"""Garment masks inside detected boxes.

Method: OpenCV GrabCut (an iterated graph-cut over colour models), initialised with the detection box.
This is a CLASSICAL algorithm, not deep learning. It is evaluated against Fashionpedia's ground-truth masks by
training/evaluate_segmentation.py, always next to the trivial baseline "the whole box is the garment".

Known weaknesses (visible in the evaluation): garments whose colour matches the background, and garments that fill
their box, where the box itself is already a good mask."""
import cv2
import numpy as np

MAX_SIDE = 192          # the crop is shrunk to this size before GrabCut, for speed
ITERATIONS = 3
MARGIN = 0.05           # GrabCut sees a small border around the box
MIN_FILL, MAX_FILL = 0.08, 0.97   # a mask covering <8% or >97% of its box is treated as a failed segmentation


def _clip_box(box, W, H):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    return max(0, x1), max(0, y1), min(W, x2), min(H, y2)


def box_mask(shape, box):
    """The trivial baseline: every pixel of the box is garment."""
    H, W = shape[:2]
    x1, y1, x2, y2 = _clip_box(box, W, H)
    m = np.zeros((H, W), np.uint8)
    m[y1:y2, x1:x2] = 1
    return m


def _largest_parts(fg, keep_ratio=0.15):
    """Drop speckles: keep connected components that are at least keep_ratio of the largest one."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 2:
        return fg
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= keep_ratio * areas.max()]
    return np.isin(labels, keep).astype(np.uint8)


def grabcut_mask(img_rgb, box, max_side=MAX_SIDE, iters=ITERATIONS, margin=MARGIN):
    """Returns (mask, method). mask is a full-image uint8 array of 0/1; method is "grabcut", or "box" when GrabCut
    was not possible or failed the sanity check (the mask is then the plain box)."""
    H, W = img_rgb.shape[:2]
    x1, y1, x2, y2 = _clip_box(box, W, H)
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return box_mask(img_rgb.shape, (x1, y1, x2, y2)), "box"
    mx, my = int(bw * margin), int(bh * margin)
    cx1, cy1, cx2, cy2 = max(0, x1 - mx), max(0, y1 - my), min(W, x2 + mx), min(H, y2 + my)
    crop = img_rgb[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    s = min(1.0, max_side / max(ch, cw))
    small = cv2.resize(crop, (max(3, int(cw * s)), max(3, int(ch * s))), interpolation=cv2.INTER_AREA) if s < 1 else crop
    sh, sw = small.shape[:2]
    rx, ry = min(sw - 2, max(0, int((x1 - cx1) * s))), min(sh - 2, max(0, int((y1 - cy1) * s)))
    rw, rh = max(2, min(sw - rx, int(bw * s))), max(2, min(sh - ry, int(bh * s)))
    state = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), state, (rx, ry, rw, rh), bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return box_mask(img_rgb.shape, (x1, y1, x2, y2)), "box"
    fg = ((state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.resize(fg, (cw, ch), interpolation=cv2.INTER_NEAREST)
    fg = _largest_parts(fg)
    full = np.zeros((H, W), np.uint8)
    full[cy1:cy2, cx1:cx2] = fg
    fill = float(full.sum()) / max(1, bw * bh)
    if not (MIN_FILL <= fill <= MAX_FILL):
        return box_mask(img_rgb.shape, (x1, y1, x2, y2)), "box"
    return full, "grabcut"


def mask_to_polygon(mask, eps_frac=0.008, max_points=80):
    """Outline of the largest blob as an (N, 2) int array of x, y pixel coordinates ([] if the mask is empty)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros((0, 2), int)
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    eps = eps_frac * peri
    approx = cv2.approxPolyDP(c, eps, True)
    while len(approx) > max_points:
        eps *= 1.3
        approx = cv2.approxPolyDP(c, eps, True)
    return approx.reshape(-1, 2)


def mask_scores(pred, gt, roi=None):
    """IoU, Dice, precision, recall of boolean masks over the whole image, and pixel accuracy inside roi
    (x1, y1, x2, y2) when given (over the whole image the background would dominate accuracy)."""
    p, g = pred.astype(bool), gt.astype(bool)
    inter = float((p & g).sum())
    union = float((p | g).sum())
    ps, gs = float(p.sum()), float(g.sum())
    out = {"iou": inter / union if union else 1.0,
           "dice": 2 * inter / (ps + gs) if (ps + gs) else 1.0,
           "precision": inter / ps if ps else 0.0,
           "recall": inter / gs if gs else 0.0}
    if roi is not None:
        x1, y1, x2, y2 = [int(v) for v in roi]
        pr, gr = p[y1:y2, x1:x2], g[y1:y2, x1:x2]
        out["pixel_accuracy_in_box"] = float((pr == gr).mean()) if pr.size else 0.0
    return out
