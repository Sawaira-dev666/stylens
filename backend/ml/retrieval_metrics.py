"""Ranking metrics for embedding-based retrieval (pure NumPy, unit-tested).

Setting: every item is used once as a query against all the other items. An item is RELEVANT to a query when it has the
same label. Items are ranked by cosine similarity (embeddings must be L2-normalised). Queries with no other item of their
label cannot be scored and are left out (their number is reported)."""
import time

import numpy as np


def evaluate_retrieval(emb, labels, ks=(1, 5, 10)):
    emb = np.asarray(emb, np.float32)
    labels = np.asarray(labels)
    n = len(labels)
    if n < 3:
        raise ValueError("need at least 3 items")
    ks = [k for k in ks if k <= n - 1]
    kmax = max(ks)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)                                  # an item is never its own neighbour
    order = np.argsort(-sim, axis=1, kind="stable")[:, : n - 1]     # ties are broken by index
    rel = labels[order] == labels[:, None]                          # (n, n-1) relevance of each ranked item
    n_rel = rel.sum(1)
    valid = n_rel > 0
    out = {"n_items": int(n), "n_queries": int(valid.sum()), "n_queries_without_relevant_item": int((~valid).sum()), "ks": ks}
    rv, nr = rel[valid], n_rel[valid]
    first = rv.argmax(1) + 1                                        # rank of the first relevant item
    out["MRR"] = float((1.0 / first).mean())
    disc = 1.0 / np.log2(np.arange(2, kmax + 2))
    cumdisc = np.cumsum(disc)
    for k in ks:
        top = rv[:, :k]
        hits = top.sum(1)
        out[f"P@{k}"] = float((hits / k).mean())
        out[f"R@{k}"] = float((hits / nr).mean())
        prec_j = np.cumsum(top, 1) / np.arange(1, k + 1)
        out[f"MAP@{k}"] = float(((prec_j * top).sum(1) / np.minimum(k, nr)).mean())
        dcg = (top * disc[:k]).sum(1)
        out[f"NDCG@{k}"] = float((dcg / cumdisc[np.minimum(k, nr) - 1]).mean())
    out["chance_precision"] = float((nr / (n - 1)).mean())         # expected P@K of a random ranking
    k10 = 10 if 10 in ks else ks[-1]
    p = rel[:, :k10].sum(1) / k10
    per = {}
    for c in np.unique(labels):
        m = (labels == c) & valid
        if m.any():
            per[str(c)] = {"n": int(m.sum()), f"P@{k10}": float(p[m].mean())}
    out["per_class"] = per
    out["per_class_k"] = k10
    return out


def time_search(emb, k=10, n_queries=200, seed=0):
    """Median/mean/P95 milliseconds for one brute-force top-k search over the whole gallery."""
    emb = np.asarray(emb, np.float32)
    idx = np.random.default_rng(seed).integers(0, len(emb), min(n_queries, len(emb)))
    k = min(k, len(emb) - 1)
    ts = []
    for i in idx:
        t = time.perf_counter()
        s = emb @ emb[i]
        np.argpartition(-s, k)[:k]
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {"median_ms": round(float(np.median(ts)), 3), "mean_ms": round(float(np.mean(ts)), 3),
            "p95_ms": round(ts[min(len(ts) - 1, int(np.ceil(0.95 * len(ts))) - 1)], 3), "gallery_size": int(len(emb))}
