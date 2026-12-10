"""
Active learning: rank unlabeled (or unreviewed) images so that the most useful
ones are annotated first.

Input is the output of a batch-prediction job (predictions per image, plus
optional embeddings). Strategies:

* least_confidence  — images whose most confident prediction is weakest
* uncertainty       — many predictions close to the decision threshold (binary entropy)
* disagreement      — two models disagree (1 - matched-box fraction)
* rare_class        — predictions of classes that are rare in the training data
* hard_examples     — images the model got wrong in an evaluation (lowest per-image F1)
* diversity         — k-center greedy over embeddings, to avoid picking near-duplicates

Strategies can be combined with weights; a diversity pass can run after
scoring. Predictions handed to the annotation tool stay *proposals* until a
person reviews them.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

STRATEGIES = ("least_confidence", "uncertainty", "disagreement", "rare_class", "hard_examples", "diversity")


def _entropy(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def score_least_confidence(preds: List[Dict[str, Any]], low_conf: float = 0.05) -> float:
    confs = [p.get("confidence") or 0.0 for p in preds if (p.get("confidence") or 0) >= low_conf]
    if not confs:
        return 1.0  # nothing confidently found: maybe missed objects
    return 1.0 - max(confs) if len(confs) == 1 else 1.0 - float(np.mean(sorted(confs)[: max(1, len(confs) // 2)]))


def score_uncertainty(preds: List[Dict[str, Any]], low_conf: float = 0.05) -> float:
    confs = [p.get("confidence") or 0.0 for p in preds if (p.get("confidence") or 0) >= low_conf]
    if not confs:
        return 0.5
    ent = [_entropy(c) for c in confs]
    return float(np.mean(ent) * (1 - 1 / (1 + len(ent))))  # more uncertain boxes -> higher


def score_disagreement(a: List[Dict[str, Any]], b: List[Dict[str, Any]], iou_thr: float = 0.5,
                       conf: float = 0.25) -> float:
    a = [p for p in a if (p.get("confidence") or 0) >= conf]
    b = [p for p in b if (p.get("confidence") or 0) >= conf]
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    from .evaluation.metrics import box_iou
    A = np.array([p["bbox"] for p in a], dtype=float).reshape(-1, 4)   # xywh, as box_iou expects
    B = np.array([p["bbox"] for p in b], dtype=float).reshape(-1, 4)
    iou = box_iou(A, B)
    matched, used = 0, set()
    for i in np.argsort(-iou.max(1)):
        j = int(np.argmax(iou[i]))
        if iou[i, j] >= iou_thr and j not in used and a[i].get("class_name") == b[j].get("class_name"):
            used.add(j)
            matched += 1
    return 1.0 - 2 * matched / (len(a) + len(b))


def score_rare_class(preds: List[Dict[str, Any]], class_counts: Dict[str, int], conf: float = 0.1) -> float:
    if not class_counts:
        return 0.0
    total = sum(class_counts.values()) or 1
    best = 0.0
    for p in preds:
        if (p.get("confidence") or 0) < conf:
            continue
        freq = class_counts.get(p.get("class_name"), 0) / total
        best = max(best, (1 - freq) * (p.get("confidence") or 0))
    return best


def k_center_greedy(emb: np.ndarray, k: int, already: Optional[Sequence[int]] = None) -> List[int]:
    """Pick k indices maximising coverage (each pick is the point farthest from the chosen set)."""
    n = len(emb)
    if n == 0 or k <= 0:
        return []
    chosen = list(already or [])
    if chosen:
        d = np.min(np.linalg.norm(emb[:, None, :] - emb[None, chosen, :], axis=2), axis=1)
    else:
        first = int(np.argmax(np.linalg.norm(emb - emb.mean(0), axis=1)))
        chosen = [first]
        d = np.linalg.norm(emb - emb[first], axis=1)
    picks = [] if already else [chosen[0]]
    while len(picks) < min(k, n):
        i = int(np.argmax(d))
        if d[i] <= 0:
            break
        picks.append(i)
        d = np.minimum(d, np.linalg.norm(emb - emb[i], axis=1))
    return picks


def rank(results: List[Dict[str, Any]], weights: Dict[str, float], budget: int = 50,
         second: Optional[List[Dict[str, Any]]] = None, class_counts: Optional[Dict[str, int]] = None,
         hard_scores: Optional[Dict[str, float]] = None, embeddings: Optional[Dict[str, List[float]]] = None,
         diversity_pool: float = 3.0, exclude: Optional[set] = None) -> List[Dict[str, Any]]:
    """
    results: [{path, predictions}] from a prediction job.
    weights: strategy -> weight (diversity weight > 0 turns on the k-center pass).
    Returns the top `budget` images: [{path, score, components, n_predictions}] best first.
    """
    second_by = {r["path"]: r["predictions"] for r in (second or [])}
    exclude = exclude or set()
    rows = []
    for r in results:
        if r["path"] in exclude:
            continue
        preds = r.get("predictions") or []
        comp = {}
        if weights.get("least_confidence"):
            comp["least_confidence"] = score_least_confidence(preds)
        if weights.get("uncertainty"):
            comp["uncertainty"] = score_uncertainty(preds)
        if weights.get("disagreement") and r["path"] in second_by:
            comp["disagreement"] = score_disagreement(preds, second_by[r["path"]])
        if weights.get("rare_class"):
            comp["rare_class"] = score_rare_class(preds, class_counts or {})
        if weights.get("hard_examples") and hard_scores is not None:
            comp["hard_examples"] = hard_scores.get(r["path"], 0.0)
        wsum = sum(weights.get(k, 0) for k in comp) or 1.0
        score = sum(weights.get(k, 0) * v for k, v in comp.items()) / wsum
        rows.append({"path": r["path"], "score": float(score), "components": comp, "n_predictions": len(preds)})
    rows.sort(key=lambda x: -x["score"])
    if weights.get("diversity") and embeddings:
        pool = [x for x in rows[: max(budget, int(budget * diversity_pool))] if x["path"] in embeddings]
        if pool:
            emb = np.array([embeddings[x["path"]] for x in pool], dtype=np.float32)
            picks = k_center_greedy(emb, budget)
            chosen = [pool[i] for i in picks]
            for x in chosen:
                x["components"]["diversity"] = 1.0
            return chosen
    return rows[:budget]


def hard_example_scores(details: Dict[str, Any]) -> Dict[str, float]:
    """Image path -> hardness in [0, 1) from an evaluation's details.json (more errors = harder).

    Class-aware evaluations record per-image errors (false positives / negatives / wrong class);
    SAM 2 evaluations record per-object 1-click IoU, used as 1 - mean IoU."""
    out = {}
    for im in details.get("images", []):
        if not im.get("path"):
            continue
        if "errors" in im or details.get("kind") == "class_aware":
            n = (im.get("errors") or {}).get("n_errors", 0)
            out[im["path"]] = n / (n + 2.0)
        elif im.get("instances"):
            out[im["path"]] = 1.0 - float(np.mean([i.get("iou_1pt", 1.0) for i in im["instances"]]))
    return out


def class_counts_from_version(ws, version_id: str) -> Dict[str, int]:
    ver = ws.db.get("dataset_versions", version_id)
    if not ver:
        return {}
    stats = ver.get("stats") or {}
    names = stats.get("class_names", [])
    per = (stats.get("splits", {}).get("train", {}) or {}).get("per_class") or stats.get("instances_per_class", [])
    return {n: int(c) for n, c in zip(names, per)}
