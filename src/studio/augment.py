"""
Augmentation: Albumentations catalog, pipeline validation, construction and
preview with label overlays.

A pipeline config is JSON:

    {"ops": [{"op": "RandomBrightnessContrast", "enabled": true, "p": 0.5,
              "params": {"brightness_limit": [-0.2, 0.2]}}, ...],
     "native": {"fliplr": 0.5, "mosaic": 1.0, ...}}      # model-native (YOLO) settings

Rules
- Which annotation types a transform updates is read from Albumentations
  itself (the transform's _targets): pixel-level transforms only change the
  image; spatial transforms must support boxes / masks / keypoints for the
  dataset's labels or they are not offered.
- Transforms the model already does natively are not offered twice: for YOLO,
  flips, rotation / translation / scale / shear / perspective and HSV are done
  by Ultralytics' own pipeline (they're configured in "native"), so the
  equivalent Albumentations transforms are hidden. Partial overlaps (e.g.
  ColorJitter with native HSV) are allowed but reported as warnings.
- Augmentation is applied to training data only. Validation and test data
  get deterministic preprocessing (resize / letterbox) — enforced by the
  trainers, not by this config.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

GEOMETRIC, PHOTOMETRIC, NOISE, ENVIRONMENT = "geometric", "photometric", "noise", "environmental"
CATEGORY_LABELS = {GEOMETRIC: "Geometric", PHOTOMETRIC: "Photometric", NOISE: "Noise & degradation",
                   ENVIRONMENT: "Environmental"}

# Label types a dataset can carry
LBL_BOX, LBL_MASK, LBL_KEYPOINT = "bbox", "mask", "keypoints"


@dataclass
class AugParam:
    name: str
    label: str
    type: str                 # float | int | range | int_range | choice | bool
    default: Any
    min: Optional[float] = None
    max: Optional[float] = None
    choices: Optional[Sequence[Any]] = None
    help: str = ""


@dataclass
class AugOp:
    id: str                   # Albumentations class name
    label: str
    category: str
    params: List[AugParam] = field(default_factory=list)
    default_p: float = 0.5
    help: str = ""
    native_equivalent: Dict[str, str] = field(default_factory=dict)  # adapter -> native param(s) it duplicates
    native_overlap: Dict[str, str] = field(default_factory=dict)     # adapter -> partial overlap note
    fixed: Dict[str, Any] = field(default_factory=dict)              # constructor args not exposed
    size_from_imgsz: bool = False                                    # needs output size = training size

    def targets(self) -> set:
        import albumentations as A
        cls = getattr(A, self.id)
        names = {t.name for t in getattr(cls, "_targets", ())} if isinstance(getattr(cls, "_targets", None), tuple) \
            else {getattr(cls, "_targets").name}
        out = set()
        if "BBOXES" in names:
            out.add(LBL_BOX)
        if "MASK" in names:
            out.add(LBL_MASK)
        if "KEYPOINTS" in names:
            out.add(LBL_KEYPOINT)
        return out

    @property
    def spatial(self) -> bool:
        return bool(self.targets())


def _r(name, label, lo, hi, dmin, dmax, help=""):
    return AugParam(name, label, "range", [lo, hi], dmin, dmax, help=help)


BORDER = {"border_mode": 0, "fill": 114, "fill_mask": 0}

CATALOG: List[AugOp] = [
    # Geometric -----------------------------------------------------------------
    AugOp("HorizontalFlip", "Horizontal flip", GEOMETRIC, [], 0.5, "Mirror left-right.",
          native_equivalent={"yolo": "fliplr"}),
    AugOp("VerticalFlip", "Vertical flip", GEOMETRIC, [], 0.5, "Mirror top-bottom.",
          native_equivalent={"yolo": "flipud"}),
    AugOp("Rotate", "Rotation", GEOMETRIC, [_r("limit", "Angle (deg)", -15, 15, -180, 180)], 0.5,
          "Rotate by a random angle; borders filled.", native_equivalent={"yolo": "degrees"}, fixed=BORDER),
    AugOp("Affine", "Affine (scale / translate / rotate / shear)", GEOMETRIC, [
        _r("scale", "Scale", 0.9, 1.1, 0.1, 4.0),
        _r("translate_percent", "Translate (fraction)", -0.1, 0.1, -0.5, 0.5),
        _r("rotate", "Rotate (deg)", -10, 10, -180, 180),
        _r("shear", "Shear (deg)", -5, 5, -45, 45)], 0.5, "Random affine transform.",
          native_equivalent={"yolo": "degrees/translate/scale/shear"}, fixed=BORDER),
    AugOp("Perspective", "Perspective", GEOMETRIC, [_r("scale", "Distortion", 0.02, 0.06, 0.0, 0.3)], 0.3,
          "Random four-point perspective warp.", native_equivalent={"yolo": "perspective"},
          fixed={"border_mode": 0, "fill": 114, "fill_mask": 0}),
    AugOp("ElasticTransform", "Elastic", GEOMETRIC, [
        AugParam("alpha", "Strength", "float", 30.0, 0.0, 500.0),
        AugParam("sigma", "Smoothness", "float", 6.0, 1.0, 100.0)], 0.2,
          "Smooth random displacement field (good for organic shapes).", fixed={"border_mode": 0}),
    AugOp("GridDistortion", "Grid distortion", GEOMETRIC, [
        AugParam("num_steps", "Grid steps", "int", 5, 1, 20),
        _r("distort_limit", "Distortion", -0.3, 0.3, -1.0, 1.0)], 0.2, "Piecewise grid warp.",
          fixed={"border_mode": 0}),
    AugOp("OpticalDistortion", "Optical (lens) distortion", GEOMETRIC, [
        _r("distort_limit", "Distortion", -0.05, 0.05, -1.0, 1.0)], 0.2, "Barrel / pincushion lens distortion.",
          fixed={"border_mode": 0}),
    AugOp("RandomResizedCrop", "Random resized crop", GEOMETRIC, [
        _r("scale", "Area fraction", 0.5, 1.0, 0.05, 1.0),
        _r("ratio", "Aspect ratio", 0.75, 1.333, 0.2, 5.0)], 0.3,
          "Crop a random region and resize it back to the training size.", size_from_imgsz=True),
    AugOp("RandomScale", "Random scale", GEOMETRIC, [_r("scale_limit", "Scale change", -0.1, 0.1, -0.9, 2.0)], 0.3,
          "Resize by a random factor (keeps the aspect ratio).", native_equivalent={"yolo": "scale"}),
    # Photometric ---------------------------------------------------------------
    AugOp("RandomBrightnessContrast", "Brightness / contrast", PHOTOMETRIC, [
        _r("brightness_limit", "Brightness", -0.2, 0.2, -1.0, 1.0),
        _r("contrast_limit", "Contrast", -0.2, 0.2, -1.0, 1.0)], 0.5,
          native_overlap={"yolo": "overlaps the native HSV value (brightness) jitter"}),
    AugOp("RandomGamma", "Gamma", PHOTOMETRIC, [AugParam("gamma_limit", "Gamma (x100)", "int_range", [80, 120], 1, 400)],
          0.3),
    AugOp("HueSaturationValue", "Hue / saturation / value", PHOTOMETRIC, [
        _r("hue_shift_limit", "Hue shift", -20, 20, -180, 180),
        _r("sat_shift_limit", "Saturation shift", -30, 30, -255, 255),
        _r("val_shift_limit", "Value shift", -20, 20, -255, 255)], 0.5,
          native_equivalent={"yolo": "hsv_h/hsv_s/hsv_v"}),
    AugOp("RGBShift", "RGB shift", PHOTOMETRIC, [
        _r("r_shift_limit", "Red", -20, 20, -255, 255), _r("g_shift_limit", "Green", -20, 20, -255, 255),
        _r("b_shift_limit", "Blue", -20, 20, -255, 255)], 0.3),
    AugOp("ColorJitter", "Color jitter", PHOTOMETRIC, [
        _r("brightness", "Brightness", 0.8, 1.2, 0.0, 3.0), _r("contrast", "Contrast", 0.8, 1.2, 0.0, 3.0),
        _r("saturation", "Saturation", 0.8, 1.2, 0.0, 3.0), _r("hue", "Hue", -0.05, 0.05, -0.5, 0.5)], 0.3,
          native_overlap={"yolo": "overlaps the native HSV jitter"}),
    AugOp("CLAHE", "CLAHE (local contrast)", PHOTOMETRIC, [
        _r("clip_limit", "Clip limit", 1.0, 4.0, 1.0, 40.0)], 0.1),
    AugOp("ToGray", "Grayscale", PHOTOMETRIC, [], 0.05, fixed={"num_output_channels": 3}),
    AugOp("PlanckianJitter", "Color temperature", PHOTOMETRIC, [
        AugParam("mode", "Mode", "choice", "blackbody", choices=["blackbody", "cied"])], 0.2,
          "Shift white balance along the Planckian locus."),
    # Noise & degradation --------------------------------------------------------
    AugOp("GaussNoise", "Gaussian noise", NOISE, [_r("std_range", "Std (fraction of max)", 0.02, 0.1, 0.0, 1.0)], 0.2),
    AugOp("ISONoise", "ISO (sensor) noise", NOISE, [
        _r("color_shift", "Color shift", 0.01, 0.05, 0.0, 1.0), _r("intensity", "Intensity", 0.1, 0.5, 0.0, 2.0)], 0.2),
    AugOp("MotionBlur", "Motion blur", NOISE, [AugParam("blur_limit", "Kernel size", "int_range", [3, 7], 3, 51)], 0.2),
    AugOp("GaussianBlur", "Gaussian blur", NOISE, [_r("sigma_limit", "Sigma", 0.5, 2.0, 0.1, 10.0)], 0.2),
    AugOp("Defocus", "Defocus blur", NOISE, [AugParam("radius", "Radius", "int_range", [3, 6], 1, 30)], 0.1),
    AugOp("ImageCompression", "JPEG compression", NOISE, [
        AugParam("quality_range", "Quality", "int_range", [60, 95], 1, 100)], 0.3),
    AugOp("Downscale", "Downscale (low resolution)", NOISE, [_r("scale_range", "Scale", 0.5, 0.9, 0.05, 0.99)], 0.1),
    AugOp("Sharpen", "Sharpen", NOISE, [_r("alpha", "Strength", 0.1, 0.3, 0.0, 1.0)], 0.1),
    AugOp("CoarseDropout", "Coarse dropout (cutout)", NOISE, [
        AugParam("num_holes_range", "Holes", "int_range", [1, 4], 1, 50),
        _r("hole_height_range", "Hole height (fraction)", 0.05, 0.15, 0.01, 0.9),
        _r("hole_width_range", "Hole width (fraction)", 0.05, 0.15, 0.01, 0.9)], 0.2,
          "Blank out random rectangles (labels are kept; masks unchanged)."),
    # Environmental ----------------------------------------------------------------
    AugOp("RandomShadow", "Shadows", ENVIRONMENT, [AugParam("num_shadows_limit", "Shadows", "int_range", [1, 2], 1, 10)],
          0.1),
    AugOp("RandomFog", "Fog", ENVIRONMENT, [_r("fog_coef_range", "Density", 0.1, 0.3, 0.0, 1.0)], 0.1),
    AugOp("RandomRain", "Rain", ENVIRONMENT, [AugParam("blur_value", "Blur", "int", 3, 1, 15)], 0.1,
          fixed={"brightness_coefficient": 0.9}),
    AugOp("RandomSunFlare", "Sun flare", ENVIRONMENT, [AugParam("src_radius", "Radius (px)", "int", 100, 10, 1000)],
          0.05),
    AugOp("Illumination", "Illumination change", ENVIRONMENT, [
        AugParam("mode", "Pattern", "choice", "linear", choices=["linear", "corner", "gaussian"]),
        _r("intensity_range", "Intensity", 0.01, 0.2, 0.0, 1.0)], 0.2),
]

CATALOG_BY_ID = {op.id: op for op in CATALOG}


def available_ops(adapter: str, label_types: Sequence[str]) -> List[Tuple[AugOp, str]]:
    """
    Every catalog op with its availability for this adapter and label types:
    "" = available, otherwise the reason it isn't offered.
    """
    out = []
    for op in CATALOG:
        reason = ""
        if adapter in op.native_equivalent:
            reason = f"done natively by the model (native setting: {op.native_equivalent[adapter]})"
        elif op.spatial:
            missing = [t for t in label_types if t not in op.targets()]
            if missing:
                reason = f"does not transform {', '.join(missing)} labels"
        out.append((op, reason))
    return out


def _coerce_param(p: AugParam, v: Any) -> Tuple[Any, Optional[str]]:
    try:
        if p.type in ("range", "int_range"):
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                return None, f"{p.name}: expected [min, max]"
            lo, hi = (int(v[0]), int(v[1])) if p.type == "int_range" else (float(v[0]), float(v[1]))
            if lo > hi:
                return None, f"{p.name}: min {lo} is greater than max {hi}"
            if (p.min is not None and lo < p.min) or (p.max is not None and hi > p.max):
                return None, f"{p.name}: must lie within [{p.min}, {p.max}]"
            return [lo, hi], None
        if p.type == "float":
            f = float(v)
        elif p.type == "int":
            f = int(v)
        elif p.type == "choice":
            if v not in (p.choices or []):
                return None, f"{p.name}: must be one of {p.choices}"
            return v, None
        elif p.type == "bool":
            return bool(v), None
        else:
            return None, f"{p.name}: unknown type"
        if (p.min is not None and f < p.min) or (p.max is not None and f > p.max):
            return None, f"{p.name}: must lie within [{p.min}, {p.max}]"
        return f, None
    except (TypeError, ValueError):
        return None, f"{p.name}: invalid value {v!r}"


def validate_pipeline(config: Dict[str, Any], adapter: str, label_types: Sequence[str],
                      native_values: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """(clean config, errors, warnings). Unknown ops/params and incompatible ops are errors."""
    errors, warnings = [], []
    if not isinstance(config, dict):
        return {"ops": [], "native": {}}, ["augmentation config must be a mapping"], []
    extra = set(config) - {"ops", "native"}
    if extra:
        errors.append(f"unknown augmentation keys: {sorted(extra)}")
    avail = {op.id: reason for op, reason in available_ops(adapter, label_types)}
    clean_ops = []
    for i, entry in enumerate(config.get("ops") or []):
        if not isinstance(entry, dict) or "op" not in entry:
            errors.append(f"ops[{i}]: expected a mapping with 'op'")
            continue
        op = CATALOG_BY_ID.get(entry["op"])
        if op is None:
            errors.append(f"ops[{i}]: unknown transform {entry['op']!r}")
            continue
        if avail.get(op.id):
            if entry.get("enabled", True):
                errors.append(f"{op.label}: {avail[op.id]}")
            continue
        extra_keys = set(entry) - {"op", "enabled", "p", "params"}
        if extra_keys:
            errors.append(f"{op.label}: unknown keys {sorted(extra_keys)}")
        try:
            p = float(entry.get("p", op.default_p))
        except (TypeError, ValueError):
            errors.append(f"{op.label}: probability must be a number")
            continue
        if not 0.0 <= p <= 1.0:
            errors.append(f"{op.label}: probability must be between 0 and 1")
        params = {}
        given = entry.get("params") or {}
        known = {ap.name: ap for ap in op.params}
        for k, v in given.items():
            if k not in known:
                errors.append(f"{op.label}: unknown parameter {k!r}")
                continue
            cv, err = _coerce_param(known[k], v)
            if err:
                errors.append(f"{op.label}: {err}")
            else:
                params[k] = cv
        for ap in op.params:
            params.setdefault(ap.name, copy.deepcopy(ap.default))
        if adapter in op.native_overlap and entry.get("enabled", True):
            warnings.append(f"{op.label}: {op.native_overlap[adapter]}")
        clean_ops.append({"op": op.id, "enabled": bool(entry.get("enabled", True)), "p": p, "params": params})
    clean = {"ops": clean_ops, "native": dict(config.get("native") or {})}
    if not errors:
        try:
            build_transforms(clean, imgsz=640)
        except Exception as e:  # Albumentations' own validation
            errors.append(f"Albumentations rejected the pipeline: {e}")
    return clean, errors, warnings


def build_transforms(config: Dict[str, Any], imgsz: int = 640) -> list:
    """Albumentations transform objects for the enabled ops, in order."""
    import albumentations as A
    out = []
    for entry in config.get("ops") or []:
        if not entry.get("enabled", True):
            continue
        op = CATALOG_BY_ID[entry["op"]]
        kwargs = dict(op.fixed)
        for k, v in (entry.get("params") or {}).items():
            kwargs[k] = tuple(v) if isinstance(v, list) else v
        if op.size_from_imgsz:
            kwargs["size"] = (imgsz, imgsz)
        out.append(getattr(A, op.id)(p=float(entry.get("p", op.default_p)), **kwargs))
    return out


def native_preview_transforms(native: Dict[str, Any]) -> list:
    """
    Albumentations approximations of YOLO's native geometric / HSV
    augmentation, used ONLY for the preview (training uses Ultralytics' own
    implementation). Mosaic, MixUp, CutMix and Copy-Paste combine several
    images and are not previewed.
    """
    import albumentations as A
    t = []
    if native.get("fliplr", 0) > 0:
        t.append(A.HorizontalFlip(p=float(native["fliplr"])))
    if native.get("flipud", 0) > 0:
        t.append(A.VerticalFlip(p=float(native["flipud"])))
    deg, tr, sc, sh = (float(native.get(k, 0) or 0) for k in ("degrees", "translate", "scale", "shear"))
    if deg or tr or sc or sh:
        t.append(A.Affine(rotate=(-deg, deg), translate_percent=(-tr, tr), scale=(max(0.05, 1 - sc), 1 + sc),
                          shear=(-sh, sh), border_mode=0, fill=114, fill_mask=0, p=1.0))
    if float(native.get("perspective", 0) or 0) > 0:
        t.append(A.Perspective(scale=(0, min(0.3, float(native["perspective"]) * 100)), fill=114, p=1.0))
    h, s, v = (float(native.get(k, 0) or 0) for k in ("hsv_h", "hsv_s", "hsv_v"))
    if h or s or v:
        t.append(A.HueSaturationValue(hue_shift_limit=int(h * 180), sat_shift_limit=int(s * 255),
                                      val_shift_limit=int(v * 255), p=1.0))
    return t


@dataclass
class PreviewResult:
    image: np.ndarray                      # RGB uint8
    boxes: List[Tuple[int, List[float]]]   # (class index, [x0, y0, x1, y1])
    masks: List[Tuple[int, np.ndarray]]    # (class index, binary mask)
    keypoints: List[Tuple[float, float]]
    dropped: int = 0
    applied: List[str] = field(default_factory=list)


def preview(image_rgb: np.ndarray, instances: Sequence, config: Dict[str, Any], seed: int = 0,
            imgsz: Optional[int] = None, include_native: bool = True, prompt_points: Sequence = ()) -> PreviewResult:
    """
    Apply the pipeline to one image with its instances (manifest Instances)
    and return the augmented image with transformed boxes, masks and prompt
    points so the UI can overlay them. Objects that leave the image are
    counted in `dropped`.
    """
    import albumentations as A
    from .dataset.masks import polygon_to_mask, bbox_to_mask
    h, w = image_rgb.shape[:2]
    transforms = (native_preview_transforms(config.get("native") or {}) if include_native else []) + \
        build_transforms(config, imgsz=imgsz or max(h, w))
    boxes, labels, masks, mask_labels = [], [], [], []
    for k, inst in enumerate(instances):
        x, y, bw, bh = inst.bbox
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        boxes.append([x0, y0, x1, y1])
        labels.append(k)
        if inst.polygon:
            masks.append(polygon_to_mask(inst.polygon, h, w))
        else:
            masks.append(bbox_to_mask(inst.bbox, h, w))
        mask_labels.append(inst.class_index)
    kp = [tuple(p) for p in prompt_points]
    import warnings
    with warnings.catch_warnings():
        # Pixel-only pipelines legitimately leave the box/keypoint processors idle
        warnings.filterwarnings("ignore", message="Got processor for")
        compose = A.Compose(transforms, bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"],
                                                                 min_visibility=0.1, clip=True),
                            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False), seed=seed)
        out = compose(image=image_rgb, bboxes=np.array(boxes, dtype=np.float32).reshape(-1, 4), labels=labels,
                      masks=masks if masks else [np.zeros((h, w), np.uint8)],
                      keypoints=np.array(kp, np.float32).reshape(-1, 2))
    kept = [int(i) for i in out["labels"]]
    out_masks = out["masks"] if masks else []
    res_boxes = [(instances[i].class_index, [float(v) for v in b]) for i, b in zip(kept, out["bboxes"])]
    res_masks = [(mask_labels[j], np.asarray(m)) for j, m in enumerate(out_masks) if np.asarray(m).any()]
    applied = [type(t).__name__ for t in transforms]
    return PreviewResult(image=out["image"], boxes=res_boxes, masks=res_masks,
                         keypoints=[tuple(map(float, p)) for p in out["keypoints"]],
                         dropped=len(boxes) - len(kept), applied=applied)


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

def _ops(*entries):
    return [{"op": o, "enabled": True, "p": p, "params": params} for o, p, params in entries]


AUG_PRESETS: Dict[str, Dict[str, Any]] = {
    "none": {"label": "None (no extra augmentation)", "ops": []},
    "light": {"label": "Light (photometric only)", "ops": _ops(
        ("RandomBrightnessContrast", 0.3, {}), ("GaussianBlur", 0.05, {}), ("CLAHE", 0.05, {}), ("ToGray", 0.02, {}))},
    "standard": {"label": "Standard", "ops": _ops(
        ("RandomBrightnessContrast", 0.4, {}), ("RandomGamma", 0.2, {}), ("GaussNoise", 0.1, {}),
        ("MotionBlur", 0.1, {}), ("ImageCompression", 0.2, {}), ("CLAHE", 0.05, {}), ("ToGray", 0.02, {}))},
    "strong": {"label": "Strong (robustness)", "ops": _ops(
        ("RandomBrightnessContrast", 0.5, {"brightness_limit": [-0.3, 0.3], "contrast_limit": [-0.3, 0.3]}),
        ("RandomGamma", 0.3, {}), ("ISONoise", 0.2, {}), ("GaussNoise", 0.2, {}), ("MotionBlur", 0.2, {}),
        ("Defocus", 0.1, {}), ("ImageCompression", 0.3, {}), ("Downscale", 0.1, {}),
        ("CoarseDropout", 0.2, {}), ("RandomShadow", 0.1, {}), ("Illumination", 0.2, {}))},
    "outdoor": {"label": "Outdoor / weather", "ops": _ops(
        ("RandomBrightnessContrast", 0.4, {}), ("RandomShadow", 0.2, {}), ("RandomFog", 0.1, {}),
        ("RandomRain", 0.1, {}), ("RandomSunFlare", 0.05, {}), ("PlanckianJitter", 0.2, {}))},
    "microscopy": {"label": "Microscopy / lab imaging", "ops": _ops(
        ("RandomBrightnessContrast", 0.4, {}), ("RandomGamma", 0.3, {}), ("GaussNoise", 0.2, {}),
        ("Defocus", 0.1, {}), ("ElasticTransform", 0.1, {}), ("CLAHE", 0.1, {}))},
    # The official SAM 2.1 fine-tuning transforms, expressed with Albumentations
    "sam2_official": {"label": "SAM 2.1 official fine-tuning set", "ops": _ops(
        ("HorizontalFlip", 0.5, {}),
        ("Affine", 1.0, {"rotate": [-25, 25], "shear": [-20, 20], "scale": [1.0, 1.0],
                         "translate_percent": [0.0, 0.0]}),
        ("ColorJitter", 1.0, {"brightness": [0.9, 1.1], "contrast": [0.97, 1.03], "saturation": [0.97, 1.03],
                              "hue": [0.0, 0.0]}),
        ("ToGray", 0.05, {}))},
}


def preset_config(name: str, adapter: str, label_types: Sequence[str], native: Optional[Dict] = None) -> Dict:
    """A preset filtered to the ops available for this adapter / label types."""
    preset = AUG_PRESETS.get(name, AUG_PRESETS["standard"])
    avail = {op.id: reason for op, reason in available_ops(adapter, label_types)}
    ops = [copy.deepcopy(o) for o in preset["ops"] if not avail.get(o["op"])]
    return {"ops": ops, "native": dict(native or {})}
