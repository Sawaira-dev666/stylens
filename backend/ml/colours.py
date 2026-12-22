"""Dominant colour extraction: centre crop -> LAB -> k-means (k=3) -> nearest named colour by CIEDE2000."""
import colorsys

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from sklearn.cluster import KMeans

# name: (R, G, B)
PALETTE = {
    "black": (20, 20, 22), "charcoal": (54, 57, 63), "grey": (128, 128, 128), "light grey": (200, 200, 204),
    "white": (245, 245, 245), "cream": (245, 235, 210), "beige": (214, 190, 150), "tan": (190, 150, 100),
    "camel": (193, 154, 107), "brown": (101, 67, 43), "navy": (24, 38, 82), "royal blue": (40, 80, 190),
    "light blue": (150, 190, 230), "denim blue": (70, 105, 150), "teal": (0, 128, 128),
    "olive": (107, 112, 50), "forest green": (34, 85, 50), "sage": (160, 180, 150), "mint": (170, 225, 200),
    "yellow": (240, 210, 50), "mustard": (210, 160, 30), "orange": (235, 125, 35), "rust": (170, 80, 40),
    "red": (200, 30, 40), "burgundy": (110, 20, 40), "pink": (240, 160, 190), "hot pink": (230, 50, 130),
    "purple": (110, 50, 150), "lavender": (190, 170, 220),
    # added after real-photo checks: peach/blush kaftans fell to beige/tan and shaded denim fell to charcoal
    "peach": (238, 188, 160), "blush": (232, 196, 196), "coral": (240, 120, 100), "dusty rose": (190, 130, 140),
    "khaki": (190, 175, 120), "slate blue": (48, 66, 88),
}
NEUTRALS = {"black", "charcoal", "grey", "light grey", "white", "cream", "beige", "tan", "camel", "brown", "navy", "denim blue", "slate blue", "khaki"}
_NAMES = list(PALETTE)
_LAB = rgb2lab(np.array([PALETTE[n] for n in _NAMES], dtype=np.uint8).reshape(-1, 1, 3) / 255.0).reshape(-1, 3)


def hue_of(name: str) -> float:
    r, g, b = (c / 255 for c in PALETTE[name])
    return colorsys.rgb_to_hsv(r, g, b)[0] * 360


def is_neutral(name: str) -> bool:
    return name in NEUTRALS


def nearest_name(rgb) -> str:
    lab = rgb2lab(np.array(rgb, dtype=np.uint8).reshape(1, 1, 3) / 255.0).reshape(1, 3)
    d = deltaE_ciede2000(np.repeat(lab, len(_NAMES), axis=0), _LAB)
    return _NAMES[int(np.argmin(d))]


UNKNOWN = {"name": "unknown", "hex": "#00000000"}
MIN_NON_SKIN = 0.4


def skin_mask(px: np.ndarray) -> np.ndarray:
    """Classic YCrCb skin test for an (N, 3) RGB array; True where a pixel looks like skin. It flags light to dark skin
    tones (and brown leather), and leaves black, navy, white and grey alone."""
    ycc = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
    return (ycc[:, 1] >= 133) & (ycc[:, 1] <= 173) & (ycc[:, 2] >= 77) & (ycc[:, 2] <= 127)


def _mask_pixels(img_rgb, box, mask):
    """RGB pixels of the garment mask inside the box (None if the mask is missing or too small to trust)."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    sub = mask[y1:y2, x1:x2].astype(np.uint8)
    reg = img_rgb[y1:y2, x1:x2]
    if sub.size == 0 or sub.shape != reg.shape[:2]:
        return None
    eroded = cv2.erode(sub, np.ones((3, 3), np.uint8), iterations=1)   # drop blended edge pixels
    sel = reg[eroded.astype(bool)] if eroded.sum() >= 50 else reg[sub.astype(bool)]
    if len(sel) < 25:
        return None
    return sel[:: max(1, len(sel) // 2500)]


def dominant_colour(img_rgb: np.ndarray, box, centre_frac: float = 0.6, k: int = 3, seed: int = 42,
                    exclude_skin: bool = False, mask=None):
    """box = (x1, y1, x2, y2) in pixel coordinates of img_rgb.
    exclude_skin: for small items that sit on skin (glasses, watch...). Skin-like pixels are ignored; if fewer than
    40% of the pixels remain the colour is reported as "unknown" instead of guessing."""
    px = _mask_pixels(img_rgb, box, mask) if mask is not None else None
    if px is None:   # no usable mask: central part of the box, as before
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        hw, hh = max(2, int(w * centre_frac / 2)), max(2, int(h * centre_frac / 2))
        crop = img_rgb[max(0, cy - hh) : cy + hh, max(0, cx - hw) : cx + hw]
        if crop.size == 0:
            crop = img_rgb[max(0, y1) : y2, max(0, x1) : x2]
        if crop.size == 0:
            return {"name": "grey", "hex": "#808080"}
        step = max(1, int(np.sqrt(crop.shape[0] * crop.shape[1] / 2500)))
        px = crop[::step, ::step].reshape(-1, 3)
    if exclude_skin:
        keep = px[~skin_mask(px)]
        if len(keep) < max(25, MIN_NON_SKIN * len(px)):
            return dict(UNKNOWN)
        px = keep
    lab = rgb2lab(px.reshape(-1, 1, 3).astype(np.uint8) / 255.0).reshape(-1, 3)
    kk = min(k, len(np.unique(px, axis=0)))
    if kk < 2:
        rgb = tuple(int(v) for v in px[0])
    else:
        km = KMeans(n_clusters=kk, n_init=3, random_state=seed).fit(lab)
        biggest = int(np.argmax(np.bincount(km.labels_)))
        members = px[km.labels_ == biggest]
        rgb = tuple(int(v) for v in np.median(members, axis=0))
    return {"name": nearest_name(rgb), "hex": "#%02x%02x%02x" % rgb}
