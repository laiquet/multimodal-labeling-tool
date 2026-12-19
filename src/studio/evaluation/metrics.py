"""
COCO-style evaluation for class-aware detectors and instance segmenters.

Implements the COCO protocol: per class, detections sorted by score are
greedily matched to the unmatched ground truth with the highest IoU at each
threshold in 0.50:0.05:0.95; AP is the 101-point interpolated area under the
precision envelope. Size buckets (small < 32^2 <= medium < 96^2 <= large)
follow COCO: ground truth outside the bucket is ignored, as are unmatched
detections whose area is outside it.

Also computed: precision / recall / F1 at an operating confidence, the F1 vs
confidence curve (best threshold), PR curves, a confusion matrix with a
background row/column, per-image false positives / negatives (for the error
viewer) and, for masks, per-class IoU / Dice of the class unions, matched
instance IoU and boundary IoU.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
RECALL_POINTS = np.linspace(0, 1, 101)
AREA_RANGES = {"all": (0, 1e10), "small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e10)}


@dataclass
class GT:
    cls: int
    box: Tuple[float, float, float, float]      # x, y, w, h
    area: float
    mask: Optional[np.ndarray] = None
    id: str = ""
    kps: Optional[np.ndarray] = None            # (K, 3) x, y, visibility (pose)


@dataclass
class Det:
    cls: int
    box: Tuple[float, float, float, float]
    score: float
    area: float
    mask: Optional[np.ndarray] = None
    kps: Optional[np.ndarray] = None            # (K, 2+) predicted x, y (pose)


@dataclass
class ImageEval:
    image_id: str
    gts: List[GT] = field(default_factory=list)
    dets: List[Det] = field(default_factory=list)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix for xywh boxes, shape (len(a), len(b))."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ax0, ay0, ax1, ay1 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx0, by0, bx1, by1 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax1[:, None], bx1[None]) - np.maximum(ax0[:, None], bx0[None]), 0, None)
    ih = np.clip(np.minimum(ay1[:, None], by1[None]) - np.maximum(ay0[:, None], by0[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


# COCO person keypoint sigmas; other skeletons use equal sigmas 1/K (as Ultralytics does)
COCO_KPT_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10.0
OKS_AREA_FACTOR = 0.53  # box area -> object area, as Ultralytics uses for OKS


def kpt_sigmas(k: int) -> np.ndarray:
    return COCO_KPT_SIGMAS if k == 17 else np.ones(k) / k


def oks_matrix(dets: Sequence["Det"], gts: Sequence["GT"], sigmas: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Object keypoint similarity, shape (len(dets), len(gts)): the COCO formula
    exp(-d^2 / (2 * area * (2 sigma)^2)) averaged over the ground truth's labelled
    keypoints, with area = 0.53 * box area (Ultralytics' OKS). A ground truth with
    no labelled keypoints scores 0 against everything.
    """
    out = np.zeros((len(dets), len(gts)))
    if not len(dets) or not len(gts):
        return out
    for j, g in enumerate(gts):
        gk = np.asarray(g.kps, float) if g.kps is not None else np.zeros((0, 3))
        vis = gk[:, 2] > 0 if len(gk) else np.zeros(0, bool)
        if not vis.any():
            continue
        s = kpt_sigmas(len(gk)) if sigmas is None else np.asarray(sigmas, float)
        var = (2 * s) ** 2
        area = OKS_AREA_FACTOR * g.box[2] * g.box[3] + np.spacing(1)
        for i, d in enumerate(dets):
            if d.kps is None or len(d.kps) != len(gk):
                continue
            dk = np.asarray(d.kps, float)[:, :2]
            d2 = ((dk - gk[:, :2]) ** 2).sum(1)
            out[i, j] = float(np.exp(-d2[vis] / (2 * area * var[vis])).mean())
    return out


def keypoint_errors(images: Sequence["ImageEval"], conf: float, oks_thr: float = 0.5,
                    pck_frac: float = 0.1) -> Dict[str, Any]:
    """
    Landmark accuracy on matched instances: each ground truth is matched to the
    unmatched detection (score >= conf, same class) with the highest OKS (>= oks_thr).
    Per keypoint: mean pixel error and PCK (share of labelled keypoints within
    pck_frac x the longer side of the ground-truth box). Unmatched ground truth
    counts as missed.
    """
    errors: Dict[int, List[float]] = {}
    hits: Dict[int, List[bool]] = {}
    matched = missed = 0
    for im in images:
        dets = [d for d in im.dets if d.score >= conf]
        for c in {g.cls for g in im.gts}:
            g_c = [g for g in im.gts if g.cls == c and g.kps is not None]
            d_c = sorted((d for d in dets if d.cls == c), key=lambda d: -d.score)
            oks = oks_matrix(d_c, g_c)
            used_d = set()
            for j in np.argsort(-oks.max(0)) if oks.size else range(len(g_c)):
                best, bi = oks_thr, -1
                for i in range(len(d_c)):
                    if i not in used_d and oks[i, j] >= best:
                        best, bi = oks[i, j], i
                if bi < 0:
                    missed += 1
                    continue
                used_d.add(bi)
                matched += 1
                g, d = g_c[j], d_c[bi]
                scale = max(g.box[2], g.box[3]) or 1.0
                for k, (gx, gy, gv) in enumerate(np.asarray(g.kps, float)):
                    if gv <= 0:
                        continue
                    e = float(np.hypot(d.kps[k][0] - gx, d.kps[k][1] - gy))
                    errors.setdefault(k, []).append(e)
                    hits.setdefault(k, []).append(e <= pck_frac * scale)
    k_max = max(errors) + 1 if errors else 0
    per_err = [float(np.mean(errors[k])) if errors.get(k) else None for k in range(k_max)]
    per_pck = [float(np.mean(hits[k])) if hits.get(k) else None for k in range(k_max)]
    all_e = [e for v in errors.values() for e in v]
    all_h = [h for v in hits.values() for h in v]
    return {"kp_mean_error_px": float(np.mean(all_e)) if all_e else float("nan"),
            "kp_median_error_px": float(np.median(all_e)) if all_e else float("nan"),
            f"kp_pck{pck_frac:g}": float(np.mean(all_h)) if all_h else float("nan"),
            "kp_per_keypoint_error_px": per_err, "kp_per_keypoint_pck": per_pck,
            "kp_matched_instances": matched, "kp_missed_instances": missed}


def mask_iou_matrix(a: Sequence[np.ndarray], b: Sequence[np.ndarray]) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    A = np.stack([np.asarray(m, bool).ravel() for m in a]).astype(np.float32)
    B = np.stack([np.asarray(m, bool).ravel() for m in b]).astype(np.float32)
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def boundary_iou(a: np.ndarray, b: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Boundary IoU (Cheng et al., 2021): IoU of the mask boundary bands."""
    import cv2
    h, w = a.shape
    d = max(1, int(round(dilation_ratio * np.sqrt(h * h + w * w))))
    k = np.ones((3, 3), np.uint8)

    def band(m):
        m = m.astype(np.uint8)
        padded = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        eroded = cv2.erode(padded, k, iterations=d)[1:-1, 1:-1]
        return (m - eroded) > 0

    ba, bb = band(a), band(b)
    union = np.logical_or(ba, bb).sum()
    return float(np.logical_and(ba, bb).sum() / union) if union else 1.0


def _ap(tp: np.ndarray, fp: np.ndarray, n_gt: int) -> Tuple[float, np.ndarray, np.ndarray]:
    if n_gt == 0:
        return float("nan"), np.array([]), np.array([])
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    recall = tpc / n_gt
    precision = tpc / np.maximum(tpc + fpc, 1e-12)
    # precision envelope
    env = precision.copy()
    for i in range(len(env) - 2, -1, -1):
        env[i] = max(env[i], env[i + 1])
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    q = np.array([env[i] if i < len(env) else 0.0 for i in idx])
    return float(q.mean()), recall, precision


def _match_image(gts: List[GT], dets: List[Det], ious: np.ndarray, thr: float, area_rng) -> Tuple:
    """COCO greedy matching for one image/class. Returns (det_tp, det_ignore, n_gt_counted, det->gt index)."""
    lo, hi = area_rng
    g_ignore = np.array([not (lo <= g.area < hi) for g in gts], bool)
    g_order = np.argsort(g_ignore, kind="stable")      # non-ignored GT first
    d_order = np.argsort([-d.score for d in dets], kind="stable")
    g_matched = np.zeros(len(gts), bool)
    tp = np.zeros(len(dets), bool)
    ign = np.zeros(len(dets), bool)
    match = np.full(len(dets), -1)
    for di in d_order:
        best, best_iou = -1, min(thr, 1 - 1e-10)
        for gi in g_order:
            if g_matched[gi]:
                continue
            if best > -1 and not g_ignore[best] and g_ignore[gi]:
                break  # already matched a real GT; don't switch to an ignored one
            if ious[di, gi] < best_iou:
                continue
            best_iou, best = ious[di, gi], gi
        if best > -1:
            g_matched[best] = True
            match[di] = best
            tp[di] = not g_ignore[best]
            ign[di] = g_ignore[best]
        else:
            ign[di] = not (lo <= dets[di].area < hi)
    return tp, ign, int((~g_ignore).sum()), match


def _nanmean_rows(a: np.ndarray) -> np.ndarray:
    if not a.size:
        return np.array([])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=1)


def coco_ap(images: Sequence[ImageEval], num_classes: int, use_masks: bool = False,
            area: str = "all", max_dets: int = 100, use_kps: bool = False) -> Dict[str, Any]:
    """AP per class and IoU threshold. Returns mAP50, mAP75, mAP50_95, per-class AP and PR curves at 0.5.

    use_kps: keypoint AP, matching by OKS instead of IoU (COCO keypoint protocol, thresholds 0.50:0.95).

    COCO protocol: at most `max_dets` highest-scoring detections per image and class (pycocotools default 100)."""
    rng = AREA_RANGES[area]
    ap = np.full((num_classes, len(IOU_THRESHOLDS)), np.nan)
    pr_curves: Dict[int, Dict[str, list]] = {}
    for c in range(num_classes):
        per_image = []
        for im in images:
            g = [x for x in im.gts if x.cls == c]
            d = sorted((x for x in im.dets if x.cls == c), key=lambda x: -x.score)[:max_dets]
            if not g and not d:
                continue
            if use_kps:
                ious = oks_matrix(d, g)
            elif use_masks:
                ious = mask_iou_matrix([x.mask for x in d], [x.mask for x in g])
            else:
                ious = box_iou(np.array([x.box for x in d]).reshape(-1, 4), np.array([x.box for x in g]).reshape(-1, 4))
            per_image.append((g, d, ious))
        for ti, thr in enumerate(IOU_THRESHOLDS):
            scores, tps, igns, n_gt = [], [], [], 0
            for g, d, ious in per_image:
                tp, ign, ng, _ = _match_image(g, d, ious, thr, rng)
                n_gt += ng
                scores.extend(x.score for x in d)
                tps.extend(tp.tolist())
                igns.extend(ign.tolist())
            if n_gt == 0:
                continue
            order = np.argsort(-np.array(scores), kind="stable")
            tp_arr = np.array(tps, bool)[order]
            ign_arr = np.array(igns, bool)[order]
            keep = ~ign_arr
            tp_k = tp_arr[keep].astype(float)
            fp_k = (~tp_arr[keep]).astype(float)
            ap[c, ti], rec, prec = _ap(tp_k, fp_k, n_gt)
            if ti == 0 and area == "all":
                pr_curves[c] = {"recall": rec[:: max(1, len(rec) // 200)].tolist(),
                                "precision": prec[:: max(1, len(prec) // 200)].tolist()}
    with np.errstate(all="ignore"):
        per_class_5095 = _nanmean_rows(ap)
    valid = ~np.isnan(ap[:, 0]) if ap.size else np.array([], bool)
    out = {
        "mAP50": float(np.nanmean(ap[:, 0])) if valid.any() else float("nan"),
        "mAP75": float(np.nanmean(ap[:, 5])) if valid.any() else float("nan"),
        "mAP50_95": float(np.nanmean(ap)) if valid.any() else float("nan"),
        "per_class_AP50": [None if np.isnan(v) else float(v) for v in ap[:, 0]],
        "per_class_AP50_95": [None if np.isnan(v) else float(v) for v in per_class_5095],
        "pr_curves": pr_curves,
    }
    return out


def operating_point(images: Sequence[ImageEval], num_classes: int, conf: float, iou_thr: float = 0.5,
                    use_masks: bool = False) -> Dict[str, Any]:
    """P / R / F1 per class at a confidence threshold, confusion matrix, per-image errors."""
    tp = np.zeros(num_classes)
    fp = np.zeros(num_classes)
    fn = np.zeros(num_classes)
    conf_mat = np.zeros((num_classes + 1, num_classes + 1), dtype=int)   # rows = GT (last = background)
    errors = []
    matched_ious = []
    boundary = []
    for im in images:
        dets = [d for d in im.dets if d.score >= conf]
        gts = im.gts
        if use_masks:
            ious = mask_iou_matrix([d.mask for d in dets], [g.mask for g in gts])
        else:
            ious = box_iou(np.array([d.box for d in dets]).reshape(-1, 4), np.array([g.box for g in gts]).reshape(-1, 4))
        # class-agnostic greedy matching for the confusion matrix and error lists
        order = np.argsort([-d.score for d in dets], kind="stable")
        g_used = np.zeros(len(gts), bool)
        d_match = np.full(len(dets), -1)
        for di in order:
            if len(gts) == 0:
                break
            cand = np.where(~g_used, ious[di], -1)
            # prefer a same-class match, otherwise the best overlap of any class
            same = np.where(np.array([g.cls for g in gts]) == dets[di].cls, cand, -1)
            gi = int(np.argmax(same)) if same.max() >= iou_thr else int(np.argmax(cand))
            if cand[gi] >= iou_thr:
                g_used[gi] = True
                d_match[di] = gi
        im_fp, im_fn, im_wrong = [], [], []
        for di, d in enumerate(dets):
            gi = d_match[di]
            if gi < 0:
                fp[d.cls] += 1
                conf_mat[num_classes, d.cls] += 1
                im_fp.append(di)
            else:
                g = gts[gi]
                conf_mat[g.cls, d.cls] += 1
                if g.cls == d.cls:
                    tp[d.cls] += 1
                    matched_ious.append(float(ious[di, gi]))
                    if use_masks and d.mask is not None and g.mask is not None:
                        boundary.append(boundary_iou(d.mask, g.mask))
                else:
                    fp[d.cls] += 1
                    fn[g.cls] += 1
                    im_wrong.append((di, gi))
        for gi, g in enumerate(gts):
            if not g_used[gi]:
                fn[g.cls] += 1
                conf_mat[g.cls, num_classes] += 1
                im_fn.append(gi)
        if im_fp or im_fn or im_wrong:
            errors.append({"image_id": im.image_id, "false_positives": im_fp, "false_negatives": im_fn,
                           "wrong_class": im_wrong, "n_errors": len(im_fp) + len(im_fn) + len(im_wrong)})
    with np.errstate(all="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        r = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        f1 = np.where((p + r) > 0, 2 * p * r / (p + r), np.nan)
    P = tp.sum() / max(tp.sum() + fp.sum(), 1e-12)
    R = tp.sum() / max(tp.sum() + fn.sum(), 1e-12)
    errors.sort(key=lambda e: -e["n_errors"])
    return {
        "conf": conf, "iou": iou_thr,
        "precision": float(P), "recall": float(R), "f1": float(2 * P * R / (P + R)) if P + R > 0 else 0.0,
        "per_class_precision": [None if np.isnan(v) else float(v) for v in p],
        "per_class_recall": [None if np.isnan(v) else float(v) for v in r],
        "per_class_f1": [None if np.isnan(v) else float(v) for v in f1],
        "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()),
        "confusion_matrix": conf_mat.tolist(),
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else float("nan"),
        "boundary_iou": float(np.mean(boundary)) if boundary else float("nan"),
        "errors": errors,
    }


def f1_curve(images: Sequence[ImageEval], num_classes: int, use_masks: bool = False,
             steps: int = 41) -> Dict[str, Any]:
    thr = np.linspace(0.0, 0.95, steps)
    f1s, ps, rs = [], [], []
    for t in thr:
        op = operating_point(images, num_classes, float(t), 0.5, use_masks)
        f1s.append(op["f1"])
        ps.append(op["precision"])
        rs.append(op["recall"])
    best = int(np.argmax(f1s)) if f1s else 0
    return {"conf": thr.tolist(), "f1": f1s, "precision": ps, "recall": rs, "best_conf": float(thr[best]),
            "best_f1": float(f1s[best]) if f1s else 0.0}


def semantic_scores(images: Sequence[ImageEval], num_classes: int, conf: float, shape_of) -> Dict[str, Any]:
    """Per-class IoU and Dice of the class-union masks (pixels counted over the whole split)."""
    inter = np.zeros(num_classes)
    union = np.zeros(num_classes)
    psum = np.zeros(num_classes)
    gsum = np.zeros(num_classes)
    for im in images:
        h, w = shape_of(im.image_id)
        for c in range(num_classes):
            g = np.zeros((h, w), bool)
            p = np.zeros((h, w), bool)
            for x in im.gts:
                if x.cls == c and x.mask is not None:
                    g |= x.mask.astype(bool)
            for x in im.dets:
                if x.cls == c and x.score >= conf and x.mask is not None:
                    p |= x.mask.astype(bool)
            inter[c] += np.logical_and(g, p).sum()
            union[c] += np.logical_or(g, p).sum()
            psum[c] += p.sum()
            gsum[c] += g.sum()
    with np.errstate(all="ignore"):
        iou = np.where(union > 0, inter / union, np.nan)
        dice = np.where(psum + gsum > 0, 2 * inter / (psum + gsum), np.nan)
    present = gsum > 0
    return {"per_class_iou": [None if np.isnan(v) else float(v) for v in iou],
            "per_class_dice": [None if np.isnan(v) else float(v) for v in dice],
            "mean_iou": float(np.nanmean(iou[present])) if present.any() else float("nan"),
            "mean_dice": float(np.nanmean(dice[present])) if present.any() else float("nan")}
