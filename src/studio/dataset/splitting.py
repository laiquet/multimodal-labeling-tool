"""
Train / validation / test splitting with leakage prevention.

Splitting is done over *groups*, never single images, so related images end
up in the same split:
- exact duplicates (same image_id) always share a group;
- near-duplicates (perceptual hash clusters) share a group when requested;
- a group key can be derived from the file name with a regular expression
  (e.g. session or camera ids), from the parent folder, or from the object
  track ids (adjacent video frames that show the same object);
- manual assignments win over everything and are applied to whole groups.

Methods: "random", "stratified" (greedy multi-label stratification over
groups so every class is represented in each split as evenly as possible),
"group" (random over the explicit groups) and "manual".

An existing test split can be frozen (keep_test): its images stay in test and
nothing else is added to it, so the independent test set is never reshuffled
into training or tuning data when a new version is created.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .manifest import DatasetManifest, SPLITS

METHODS = ("random", "stratified", "group", "manual")
GROUP_BY = ("none", "regex", "folder", "track")


@dataclass
class SplitConfig:
    ratios: Sequence[float] = (0.7, 0.2, 0.1)    # train, val, test
    seed: int = 42
    method: str = "stratified"
    group_by: str = "none"
    group_regex: str = ""                         # first capture group (or whole match) = group key
    near_duplicate_groups: List[List[str]] = field(default_factory=list)
    manual: Dict[str, str] = field(default_factory=dict)   # image_id -> split
    keep_test: Dict[str, str] = field(default_factory=dict)  # image_id -> "test" from a previous version

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ratios"] = list(self.ratios)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SplitConfig":
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def validate(self) -> List[str]:
        errors = []
        if len(self.ratios) != 3 or any(r < 0 for r in self.ratios) or sum(self.ratios) <= 0:
            errors.append("ratios must be three non-negative numbers (train, val, test)")
        if self.method not in METHODS:
            errors.append(f"method must be one of {METHODS}")
        if self.group_by not in GROUP_BY:
            errors.append(f"group_by must be one of {GROUP_BY}")
        if self.group_by == "regex":
            try:
                re.compile(self.group_regex)
            except re.error as e:
                errors.append(f"invalid group regex: {e}")
        for k, v in self.manual.items():
            if v not in SPLITS:
                errors.append(f"manual split for {k} must be train/val/test")
                break
        return errors


def _group_keys(manifest: DatasetManifest, cfg: SplitConfig) -> Dict[str, str]:
    """image_id -> group key."""
    parent = {im.image_id: im.image_id for im in manifest.images}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    buckets: Dict[str, List[str]] = defaultdict(list)
    for im in manifest.images:
        key = None
        if cfg.group_by == "regex" and cfg.group_regex:
            m = re.search(cfg.group_regex, im.file_name)
            if m:
                key = m.group(1) if m.groups() else m.group(0)
        elif cfg.group_by == "folder":
            key = str(Path(im.source_path).parent)
        elif cfg.group_by == "track":
            tracks = sorted({i.track_id for i in im.instances if i.track_id is not None})
            for t in tracks:
                buckets[f"track:{t}"].append(im.image_id)
        if im.group:
            key = key or im.group
        if key is not None:
            buckets[f"key:{key}"].append(im.image_id)
    for members in buckets.values():
        for m in members[1:]:
            union(members[0], m)
    for group in cfg.near_duplicate_groups:
        group = [g for g in group if g in parent]
        for g in group[1:]:
            union(group[0], g)
    return {iid: find(iid) for iid in parent}


def _targets(n: int, ratios: Sequence[float]) -> List[int]:
    total = float(sum(ratios))
    exact = [n * r / total for r in ratios]
    counts = [int(e) for e in exact]
    for i in sorted(range(3), key=lambda k: exact[k] - counts[k], reverse=True)[: n - sum(counts)]:
        counts[i] += 1
    # every split with a non-zero ratio gets at least one unit when possible
    for i, r in enumerate(ratios):
        if r > 0 and counts[i] == 0:
            donor = max(range(3), key=lambda k: counts[k])
            if counts[donor] > 1:
                counts[donor] -= 1
                counts[i] += 1
    return counts


def assign_splits(manifest: DatasetManifest, cfg: SplitConfig) -> Dict[str, str]:
    """Compute image_id -> split and write it into the manifest images. Returns the mapping."""
    errors = cfg.validate()
    if errors:
        raise ValueError("; ".join(errors))
    rng = random.Random(cfg.seed)
    group_of = _group_keys(manifest, cfg)
    groups: Dict[str, List[str]] = defaultdict(list)
    for im in manifest.images:
        if im.image_id not in groups[group_of[im.image_id]]:
            groups[group_of[im.image_id]].append(im.image_id)

    fixed: Dict[str, str] = {}
    # 1. frozen test images, then manual choices, propagated to their whole group
    for source in (cfg.keep_test, cfg.manual):
        for image_id, split in source.items():
            g = group_of.get(image_id)
            if g is not None and g not in fixed:
                fixed[g] = split
    free_groups = [g for g in groups if g not in fixed]
    free_groups.sort()
    rng.shuffle(free_groups)

    # Test is frozen when keep_test is given: no new images go into it
    ratios = list(cfg.ratios)
    if cfg.keep_test:
        ratios[2] = 0.0
    if cfg.method == "manual":
        # Anything not assigned manually goes to train
        result_groups = {g: "train" for g in free_groups}
    elif cfg.method == "stratified":
        result_groups = _stratified(manifest, groups, free_groups, ratios, rng, fixed)
    else:  # random / group: random over groups, balanced by image count
        result_groups = _by_count(groups, free_groups, ratios, fixed)
    result_groups.update(fixed)

    mapping = {}
    for g, members in groups.items():
        for image_id in members:
            mapping[image_id] = result_groups[g]
    for im in manifest.images:
        im.split = mapping[im.image_id]
        im.group = group_of[im.image_id] if group_of[im.image_id] != im.image_id else im.group
    manifest.split_config = cfg.to_dict()
    return mapping


def _by_count(groups, free_groups, ratios, fixed) -> Dict[str, str]:
    n_total = sum(len(groups[g]) for g in groups)
    targets = _targets(n_total, ratios)
    have = [0, 0, 0]
    for g, s in fixed.items():
        have[SPLITS.index(s)] += len(groups[g])
    out = {}
    for g in free_groups:
        deficit = [targets[i] - have[i] if ratios[i] > 0 else float("-inf") for i in range(3)]
        k = max(range(3), key=lambda i: deficit[i])
        out[g] = SPLITS[k]
        have[k] += len(groups[g])
    return out


def _stratified(manifest, groups, free_groups, ratios, rng, fixed) -> Dict[str, str]:
    """Greedy iterative stratification over groups using per-class instance counts."""
    by_id = {im.image_id: im for im in manifest.images}
    n_cls = max(1, len(manifest.classes))
    ratio_sum = float(sum(ratios)) or 1.0
    frac = [r / ratio_sum for r in ratios]

    def counts_of(g):
        c = [0] * n_cls
        for iid in groups[g]:
            for inst in by_id[iid].instances:
                if 0 <= inst.class_index < n_cls:
                    c[inst.class_index] += 1
        return c

    gcounts = {g: counts_of(g) for g in groups}
    total_cls = [sum(gcounts[g][k] for g in groups) for k in range(n_cls)]
    total_img = sum(len(groups[g]) for g in groups)
    have_cls = [[0] * n_cls for _ in range(3)]
    have_img = [0, 0, 0]
    for g, s in fixed.items():
        i = SPLITS.index(s)
        have_img[i] += len(groups[g])
        for k in range(n_cls):
            have_cls[i][k] += gcounts[g][k]

    # Rarest classes first (classic iterative stratification), ties random
    def rarity(g):
        present = [k for k in range(n_cls) if gcounts[g][k]]
        if not present:
            return (float("inf"), 0)
        return (min(total_cls[k] for k in present), -sum(gcounts[g]))

    order = sorted(free_groups, key=lambda g: (rarity(g), rng.random()))
    out = {}
    for g in order:
        best, best_score = None, None
        for i in range(3):
            if frac[i] <= 0:
                continue
            # how far below its target each split is, for this group's classes and for image count
            score = 0.0
            for k in range(n_cls):
                if gcounts[g][k]:
                    score += (frac[i] * total_cls[k] - have_cls[i][k]) / max(total_cls[k], 1)
            score += (frac[i] * total_img - have_img[i]) / max(total_img, 1)
            if best_score is None or score > best_score:
                best, best_score = i, score
        out[g] = SPLITS[best]
        have_img[best] += len(groups[g])
        for k in range(n_cls):
            have_cls[best][k] += gcounts[g][k]
    return out


def split_summary(manifest: DatasetManifest) -> Dict[str, Dict]:
    out = {s: {"images": 0, "instances": 0, "per_class": [0] * len(manifest.classes)} for s in SPLITS}
    out["unassigned"] = {"images": 0, "instances": 0, "per_class": [0] * len(manifest.classes)}
    for im in manifest.images:
        s = im.split if im.split in SPLITS else "unassigned"
        out[s]["images"] += 1
        out[s]["instances"] += len(im.instances)
        for inst in im.instances:
            if 0 <= inst.class_index < len(manifest.classes):
                out[s]["per_class"][inst.class_index] += 1
    return out


def leakage_check(manifest: DatasetManifest) -> List[str]:
    """Problems where related images ended up in different splits."""
    problems = []
    by_group: Dict[str, set] = defaultdict(set)
    by_image: Dict[str, set] = defaultdict(set)
    for im in manifest.images:
        by_image[im.image_id].add(im.split)
        if im.group:
            by_group[im.group].add(im.split)
    for iid, splits in by_image.items():
        if len(splits) > 1:
            problems.append(f"identical image {iid[:10]} appears in {sorted(splits)}")
    for g, splits in by_group.items():
        if len(splits) > 1:
            problems.append(f"group {g[:30]} spans {sorted(splits)}")
    return problems
