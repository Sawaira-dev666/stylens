"""Garment image embeddings (Module 4).

f_theta(I) = z in R^d: a neural network maps a garment crop to a vector, and cosine similarity between vectors measures
visual similarity. Models used here are PRETRAINED (OpenAI CLIP and OpenCLIP ViT-B/32), not fine-tuned on fashion data.
Visual similarity is not outfit compatibility: two similar-looking dresses are similar, not necessarily a good outfit.

Two non-deep baselines are included so that results can be compared honestly: a colour histogram and random vectors."""
import time

import cv2
import numpy as np


class EmbeddingUnavailable(RuntimeError):
    """The embedding model cannot be used (library missing, weights not downloadable...)."""


def l2_normalise(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def square_pad(img_rgb, fill=(255, 255, 255)):
    """Pad to a square so that CLIP's centre-crop does not cut the top and bottom off a tall garment."""
    h, w = img_rgb.shape[:2]
    s = max(h, w)
    out = np.full((s, s, 3), fill, np.uint8)
    y, x = (s - h) // 2, (s - w) // 2
    out[y : y + h, x : x + w] = img_rgb
    return out


def crop_garment(img_rgb, box, mask=None, pad=0.05, square=True, fill=(255, 255, 255)):
    """Crop a detected garment (box = x1, y1, x2, y2 in pixels), optionally blanking everything outside its mask."""
    H, W = img_rgb.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    cx1, cy1, cx2, cy2 = int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(W, x2 + px)), int(min(H, y2 + py))
    crop = img_rgb[cy1:cy2, cx1:cx2].copy()
    if crop.size == 0:
        raise ValueError("empty crop")
    if mask is not None:
        crop[~mask[cy1:cy2, cx1:cx2].astype(bool)] = fill
    return square_pad(crop, fill) if square else crop


class ClipEmbedder:
    """OpenCLIP/CLIP image tower. Weights are downloaded once from the official Hugging Face repositories."""
    deep_learning = True

    def __init__(self, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k", device="cpu", batch_size=16):
        self.model_name, self.pretrained, self.device, self.batch_size = model_name, pretrained, device, batch_size
        self.name = f"{model_name}/{pretrained}"
        self._model = self._preprocess = None
        self.load_seconds = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import open_clip
            import torch  # noqa: F401
        except ImportError as exc:
            raise EmbeddingUnavailable("open_clip is not installed: run `pip install open_clip_torch` in the backend environment") from exc
        t = time.perf_counter()
        try:
            model, _, pre = open_clip.create_model_and_transforms(self.model_name, pretrained=self.pretrained, device=self.device)
        except Exception as exc:  # download problems, unknown model name...
            raise EmbeddingUnavailable(f"could not load {self.name}: {exc}") from exc
        model.eval()
        self._model, self._preprocess, self.load_seconds = model, pre, round(time.perf_counter() - t, 1)

    def info(self):
        self._load()
        import torch
        return {"model": self.model_name, "pretrained": self.pretrained, "device": self.device, "torch": torch.__version__,
                "image_tower_parameters": int(sum(p.numel() for p in self._model.visual.parameters())),
                "load_seconds": self.load_seconds}

    def embed(self, images):
        """images: list of RGB uint8 arrays -> (N, d) L2-normalised float32."""
        self._load()
        import torch
        from PIL import Image
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), self.batch_size):
                batch = torch.stack([self._preprocess(Image.fromarray(im)) for im in images[i : i + self.batch_size]]).to(self.device)
                out.append(self._model.encode_image(batch).float().cpu().numpy())
        return l2_normalise(np.concatenate(out))


class ColourHistogramEmbedder:
    """Non-deep baseline: a 8x4x4 HSV colour histogram (square-rooted, so cosine similarity is the Bhattacharyya
    coefficient). Pure white pixels are ignored because they are used as padding."""
    name, deep_learning = "colour_histogram", False

    def embed(self, images):
        vecs = []
        for im in images:
            keep = ~np.all(im >= 254, axis=2)
            if keep.sum() < 10:
                keep = np.ones(im.shape[:2], bool)
            hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
            h = cv2.calcHist([hsv], [0, 1, 2], keep.astype(np.uint8) * 255, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
            vecs.append(np.sqrt(h / max(h.sum(), 1e-9)))
        return l2_normalise(np.stack(vecs))


class RandomEmbedder:
    """Chance baseline: random vectors. Its precision shows what a ranking that knows nothing would score."""
    name, deep_learning = "random_chance", False

    def __init__(self, dim=64, seed=0):
        self.dim, self.rng = dim, np.random.default_rng(seed)

    def embed(self, images):
        return l2_normalise(self.rng.normal(size=(len(images), self.dim)))
