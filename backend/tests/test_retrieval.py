"""Embedding module: ranking metrics (checked against a naive reference), crops, baselines, evaluation script."""
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

from ml.embeddings import (ClipEmbedder, ColourHistogramEmbedder, EmbeddingUnavailable, RandomEmbedder,  # noqa: E402
                           crop_garment, l2_normalise, square_pad)
from ml.retrieval_metrics import evaluate_retrieval, time_search  # noqa: E402


def _reference(emb, labels, ks):
    """Slow, obvious implementation: loops, no vectorisation."""
    n = len(labels)
    sims = [[float(np.dot(emb[i], emb[j])) for j in range(n)] for i in range(n)]
    res = {f"{m}@{k}": [] for m in ("P", "R", "MAP", "NDCG") for k in ks}
    rr = []
    for i in range(n):
        others = sorted((j for j in range(n) if j != i), key=lambda j: (-sims[i][j], j))
        rel = [1 if labels[j] == labels[i] else 0 for j in others]
        R = sum(rel)
        if R == 0:
            continue
        rr.append(1.0 / (rel.index(1) + 1))
        for k in ks:
            top = rel[:k]
            res[f"P@{k}"].append(sum(top) / k)
            res[f"R@{k}"].append(sum(top) / R)
            hits, s = 0, 0.0
            for j, r in enumerate(top, 1):
                if r:
                    hits += 1
                    s += hits / j
            res[f"MAP@{k}"].append(s / min(k, R))
            dcg = sum(r / math.log2(j + 1) for j, r in enumerate(top, 1))
            idcg = sum(1 / math.log2(j + 1) for j in range(1, min(k, R) + 1))
            res[f"NDCG@{k}"].append(dcg / idcg)
    out = {k: float(np.mean(v)) for k, v in res.items()}
    out["MRR"] = float(np.mean(rr))
    return out


def test_metrics_match_a_naive_reference_implementation():
    rng = np.random.default_rng(3)
    emb = l2_normalise(rng.normal(size=(60, 8)) + np.repeat(np.eye(8)[:4] * 1.5, 15, axis=0))   # weak class structure
    labels = np.repeat(["a", "b", "c", "d"], 15)
    got = evaluate_retrieval(emb, labels, ks=(1, 5, 10))
    want = _reference(emb, labels, (1, 5, 10))
    for k, v in want.items():
        assert abs(got[k] - v) < 1e-9, (k, got[k], v)
    assert got["n_queries"] == 60 and got["n_queries_without_relevant_item"] == 0


def test_perfect_and_chance_rankings():
    centres = np.eye(4)
    emb = l2_normalise(np.repeat(centres, 10, axis=0) + 0.01 * np.random.default_rng(0).normal(size=(40, 4)))
    labels = np.repeat(list("abcd"), 10)
    perfect = evaluate_retrieval(emb, labels)
    assert perfect["P@1"] == perfect["P@5"] == 1.0 and perfect["MRR"] == 1.0 and abs(perfect["NDCG@10"] - 1.0) < 1e-9
    assert abs(perfect["P@10"] - 0.9) < 1e-9          # each query has only 9 OTHER relevant items, so even a perfect ranking caps P@10 at 0.9
    assert perfect["R@10"] == 1.0 and abs(perfect["MAP@10"] - 1.0) < 1e-9
    rnd = evaluate_retrieval(RandomEmbedder(seed=1).embed([None] * 400), np.tile(list("abcd"), 100))
    assert abs(rnd["P@10"] - rnd["chance_precision"]) < 0.06 and abs(rnd["chance_precision"] - 99 / 399) < 0.01


def test_items_without_a_relevant_neighbour_are_left_out():
    emb = l2_normalise(np.random.default_rng(0).normal(size=(6, 4)))
    r = evaluate_retrieval(emb, ["a", "a", "a", "b", "b", "lonely"], ks=(1, 3))
    assert r["n_queries"] == 5 and r["n_queries_without_relevant_item"] == 1
    assert "lonely" not in r["per_class"] and r["per_class"]["a"]["n"] == 3


def test_search_timing_has_the_expected_fields():
    t = time_search(l2_normalise(np.random.default_rng(0).normal(size=(200, 16))), n_queries=20)
    assert t["gallery_size"] == 200 and t["median_ms"] >= 0 and t["p95_ms"] >= t["median_ms"]


def test_crops_are_square_padded_and_masked():
    img = np.zeros((300, 200, 3), np.uint8)
    img[100:200, 50:100] = (200, 0, 0)                        # tall red garment, 50 wide x 100 high
    c = crop_garment(img, (50, 100, 100, 200), pad=0.0)
    assert c.shape == (100, 100, 3) and c[50, 50].tolist() == [200, 0, 0]       # square, garment centred
    assert c[50, 5].tolist() == [255, 255, 255]                                  # white padding on the short sides
    mask = np.zeros((300, 200), np.uint8)
    mask[100:150, 50:100] = 1                                                    # only the upper half is garment
    m = crop_garment(img, (50, 100, 100, 200), mask=mask, pad=0.0, square=False)
    assert m.shape == (100, 50, 3) and m[10, 10].tolist() == [200, 0, 0] and m[90, 10].tolist() == [255, 255, 255]
    assert square_pad(np.zeros((10, 30, 3), np.uint8)).shape == (30, 30, 3)
    try:
        crop_garment(img, (500, 500, 600, 600))
        assert False, "an empty crop must raise"
    except ValueError:
        pass


def test_colour_histogram_separates_colours_and_ignores_padding():
    red = np.full((40, 40, 3), (200, 30, 30), np.uint8)
    red2 = np.full((40, 40, 3), (205, 35, 28), np.uint8)
    blue = np.full((40, 40, 3), (30, 40, 200), np.uint8)
    e = ColourHistogramEmbedder().embed([red, red2, blue, square_pad(red[:, :10])])
    assert e.shape[1] == 128 and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-5)
    assert e[0] @ e[1] > 0.95 > e[0] @ e[2]
    assert e[0] @ e[3] > 0.95                              # a red strip padded with white still looks red
    assert not ColourHistogramEmbedder.deep_learning


def test_clip_embedder_reports_a_missing_library_clearly():
    saved = sys.modules.get("open_clip")
    sys.modules["open_clip"] = None                        # makes `import open_clip` raise ImportError
    try:
        try:
            ClipEmbedder().embed([np.zeros((8, 8, 3), np.uint8)])
            assert False, "must raise"
        except EmbeddingUnavailable as exc:
            assert "pip install open_clip_torch" in str(exc)
    finally:
        if saved is None:
            sys.modules.pop("open_clip", None)
        else:
            sys.modules["open_clip"] = saved


class _Broken:
    deep_learning = True

    def embed(self, images):
        raise EmbeddingUnavailable("no weights")


def test_evaluation_script_on_a_synthetic_dataset(tmp_path):
    import evaluate_embeddings as ev
    (tmp_path / "images" / "val").mkdir(parents=True)
    cats = [{"id": 1, "name": "dress"}, {"id": 2, "name": "shoe"}, {"id": 3, "name": "sleeve"}]
    images, anns, aid = [], [], 0
    for i in range(1, 13):                                   # 12 images, each with a red dress and a blue shoe
        img = np.full((200, 200, 3), 235, np.uint8)
        img[20:120, 20:90] = (200, 30, 30)
        img[130:180, 100:190] = (30, 40, 200)
        cv2.imwrite(str(tmp_path / "images" / "val" / f"{i}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        images.append({"id": i, "file_name": f"{i}.jpg", "width": 200, "height": 200})
        for cat, box in ((1, [20, 20, 70, 100]), (2, [100, 130, 90, 50]), (3, [20, 20, 40, 40])):   # sleeve = part class, ignored
            aid += 1
            anns.append({"id": aid, "image_id": i, "category_id": cat, "bbox": box, "iscrowd": 0, "segmentation": []})
    json.dump({"info": {}, "licenses": [], "attributes": [], "categories": cats, "images": images, "annotations": anns},
              open(tmp_path / "instances_attributes_val2020.json", "w"))
    specs = [{"key": "colour_histogram", "display": "hist", "kind": "baseline", "embedder": ColourHistogramEmbedder()},
             {"key": "random_chance", "display": "rand", "kind": "baseline", "embedder": RandomEmbedder()},
             {"key": "broken", "display": "broken", "kind": "pretrained", "embedder": _Broken()}]
    res = ev.evaluate(tmp_path, specs, n_garments=24, seed=1, min_px=8)
    json.dumps(res)
    assert res["n_garments"] == 24 and res["n_classes"] == 2 and res["class_counts"] == {"dress": 12, "shoe": 12}
    by = {m["key"]: m for m in res["models"]}
    assert by["colour_histogram"]["metrics"]["P@10"] > 0.95 and by["colour_histogram"]["dim"] == 128
    assert abs(by["random_chance"]["metrics"]["P@10"] - by["random_chance"]["metrics"]["chance_precision"]) < 0.2
    assert by["broken"]["error"] == "no weights" and "metrics" not in by["broken"]       # a failing model is recorded, not fatal
    assert by["colour_histogram"]["embed_batch1"]["n"] > 0 and by["colour_histogram"]["search"]["gallery_size"] == 24
