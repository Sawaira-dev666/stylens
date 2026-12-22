"""Image preprocessing: letterbox resize + LAB-CLAHE (identical at train and inference time)."""
import cv2
import numpy as np

PAD_GREY = (114, 114, 114)


def letterbox(img_rgb: np.ndarray, size: int = 512):
    """Scale to fit `size` x `size` preserving aspect ratio, pad with neutral grey.

    Returns (padded_image, scale, (pad_x, pad_y)).
    """
    h, w = img_rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), PAD_GREY, dtype=np.uint8)
    out[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return out, scale, (pad_x, pad_y)


def clahe_lab(img_rgb: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """CLAHE on the L channel only, so colour information is preserved (no grayscale)."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def preprocess(img_rgb: np.ndarray, size: int = 512, use_clahe: bool = True):
    """Returns dict with the letterboxed original (for colour measurement) and the enhanced
    image (for detection), plus the geometry needed to map boxes back."""
    boxed, scale, pad = letterbox(img_rgb, size)
    enhanced = clahe_lab(boxed) if use_clahe else boxed
    return {"letterboxed": boxed, "enhanced": enhanced, "scale": scale, "pad": pad, "size": size}
