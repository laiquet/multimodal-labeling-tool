"""
Hyperparameter schemas.

Every adapter describes its parameters with Param objects: label, tooltip,
default, valid range or choices, group, basic/advanced, and which tasks it
applies to. The UI form is generated from the schema; validation is strict:
unknown keys and values of the wrong type or out of range are errors, never
silently ignored.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

INT, FLOAT, BOOL, CHOICE, STR, INT_LIST = "int", "float", "bool", "choice", "str", "int_list"

GROUPS = {
    "general": "General",
    "optimization": "Optimization",
    "loss": "Loss",
    "augment_native": "Model-native augmentation",
    "sam2": "SAM 2 fine-tuning",
    "prompts": "Prompt sampling",
    "runtime": "Runtime",
}


@dataclass
class Param:
    name: str
    label: str
    type: str
    default: Any
    help: str = ""
    group: str = "general"
    advanced: bool = True
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[Sequence[Any]] = None
    choice_labels: Optional[Sequence[str]] = None
    tasks: Optional[Sequence[str]] = None   # None = every task of the adapter
    nullable: bool = False                  # None allowed (means "off / automatic")
    unit: str = ""
    decimals: int = 4
    compat: str = ""                        # human-readable compatibility note

    def applies_to(self, task: str) -> bool:
        return self.tasks is None or task in self.tasks

    def describe_range(self) -> str:
        if self.type == CHOICE:
            return "one of: " + ", ".join(str(c) for c in self.choices or [])
        if self.type in (INT, FLOAT):
            lo = "-inf" if self.min is None else self.min
            hi = "inf" if self.max is None else self.max
            return f"{lo} .. {hi}"
        if self.type == BOOL:
            return "true / false"
        if self.type == INT_LIST:
            return "list of integers"
        return "text"

    def tooltip(self) -> str:
        parts = [self.help] if self.help else []
        parts.append(f"Default: {self.default!r}. Allowed: {self.describe_range()}.")
        if self.nullable:
            parts.append("Empty = automatic / off.")
        if self.compat:
            parts.append(self.compat)
        return "\n".join(parts)

    def coerce(self, value: Any) -> Tuple[Any, Optional[str]]:
        """(clean value, error message or None)."""
        if value is None or (isinstance(value, str) and value.strip() == "" and self.type != STR):
            if self.nullable:
                return None, None
            return None, f"{self.name}: a value is required"
        t = self.type
        try:
            if t == BOOL:
                if isinstance(value, bool):
                    v = value
                elif isinstance(value, str) and value.lower() in ("true", "false", "yes", "no", "1", "0"):
                    v = value.lower() in ("true", "yes", "1")
                elif isinstance(value, (int, float)) and value in (0, 1):
                    v = bool(value)
                else:
                    return None, f"{self.name}: expected true/false, got {value!r}"
            elif t == INT:
                if isinstance(value, bool):
                    return None, f"{self.name}: expected an integer, got {value!r}"
                f = float(value)
                if not f.is_integer():
                    return None, f"{self.name}: expected an integer, got {value!r}"
                v = int(f)
            elif t == FLOAT:
                if isinstance(value, bool):
                    return None, f"{self.name}: expected a number, got {value!r}"
                v = float(value)
                if v != v or v in (float("inf"), float("-inf")):
                    return None, f"{self.name}: must be a finite number"
            elif t == CHOICE:
                if value not in (self.choices or []):
                    # accept string forms of non-string choices (e.g. "640")
                    match = [c for c in (self.choices or []) if str(c) == str(value)]
                    if not match:
                        return None, f"{self.name}: {value!r} is not one of {list(self.choices or [])}"
                    value = match[0]
                v = value
            elif t == STR:
                v = str(value)
            elif t == INT_LIST:
                if isinstance(value, str):
                    value = [p for p in value.replace(",", " ").split() if p]
                if not isinstance(value, (list, tuple)):
                    return None, f"{self.name}: expected a list of integers"
                v = [int(x) for x in value]
            else:
                return None, f"{self.name}: unknown parameter type {t}"
        except (TypeError, ValueError):
            return None, f"{self.name}: invalid value {value!r} for type {t}"
        if t in (INT, FLOAT):
            if self.min is not None and v < self.min:
                return None, f"{self.name}: {v} is below the minimum {self.min}"
            if self.max is not None and v > self.max:
                return None, f"{self.name}: {v} is above the maximum {self.max}"
        return v, None


@dataclass
class ParamSchema:
    params: List[Param] = field(default_factory=list)

    def for_task(self, task: str) -> "ParamSchema":
        return ParamSchema([p for p in self.params if p.applies_to(task)])

    def get(self, name: str) -> Optional[Param]:
        for p in self.params:
            if p.name == name:
                return p
        return None

    def names(self) -> List[str]:
        return [p.name for p in self.params]

    def defaults(self) -> Dict[str, Any]:
        return {p.name: copy.deepcopy(p.default) for p in self.params}

    def groups(self) -> Dict[str, List[Param]]:
        out: Dict[str, List[Param]] = {}
        for p in self.params:
            out.setdefault(p.group, []).append(p)
        return out

    def validate(self, config: Dict[str, Any], fill_defaults: bool = True) -> Tuple[Dict[str, Any], List[str]]:
        """Strict validation: (clean config, errors). Unknown keys are errors."""
        errors: List[str] = []
        clean: Dict[str, Any] = self.defaults() if fill_defaults else {}
        known = {p.name: p for p in self.params}
        for key, value in (config or {}).items():
            p = known.get(key)
            if p is None:
                errors.append(f"{key}: not a supported parameter for this model/task")
                continue
            v, err = p.coerce(value)
            if err:
                errors.append(err)
            else:
                clean[key] = v
        return clean, errors

    def diff_from_defaults(self, config: Dict[str, Any]) -> Dict[str, Any]:
        d = self.defaults()
        return {k: v for k, v in config.items() if k in d and d[k] != v}

    def to_json_schema(self) -> Dict[str, Any]:
        """JSON Schema (draft 2020-12) for editors and external validation."""
        props = {}
        for p in self.params:
            s: Dict[str, Any] = {"title": p.label, "description": p.help, "default": p.default}
            if p.type == INT:
                s["type"] = "integer"
            elif p.type == FLOAT:
                s["type"] = "number"
            elif p.type == BOOL:
                s["type"] = "boolean"
            elif p.type == CHOICE:
                s["enum"] = list(p.choices or [])
            elif p.type == STR:
                s["type"] = "string"
            elif p.type == INT_LIST:
                s["type"] = "array"
                s["items"] = {"type": "integer"}
            if p.min is not None:
                s["minimum"] = p.min
            if p.max is not None:
                s["maximum"] = p.max
            if p.nullable and "type" in s:
                s["type"] = [s["type"], "null"]
            props[p.name] = s
        return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
                "properties": props, "additionalProperties": False}


def dump_config(config: Dict[str, Any], fmt: str = "yaml") -> str:
    if fmt == "json":
        return json.dumps(config, indent=2, default=str)
    import yaml
    return yaml.safe_dump(config, sort_keys=False, default_flow_style=None)


def parse_config(text: str) -> Dict[str, Any]:
    """Parse YAML or JSON config text (safe loader). Raises ValueError on bad structure."""
    from .safety import parse_config_text
    data = parse_config_text(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("The configuration must be a mapping of parameter names to values")
    return data


def full_config_document(adapter: str, task: str, variant: str, params: Dict[str, Any],
                         augment: Dict[str, Any]) -> Dict[str, Any]:
    """The document exported/imported by the YAML/JSON editor."""
    return {"adapter": adapter, "task": task, "model": variant, "params": params, "augmentation": augment}


def split_config_document(doc: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """(header, params, augmentation) from a full config document, or a bare params mapping."""
    if not isinstance(doc, dict):
        raise ValueError("Expected a mapping")
    if "params" in doc or "augmentation" in doc:
        allowed = {"adapter", "task", "model", "params", "augmentation"}
        extra = set(doc) - allowed
        if extra:
            raise ValueError(f"Unknown top-level keys: {sorted(extra)}")
        header = {k: doc[k] for k in ("adapter", "task", "model") if k in doc}
        params = doc.get("params") or {}
        aug = doc.get("augmentation") or {}
        if not isinstance(params, dict) or not isinstance(aug, dict):
            raise ValueError("'params' and 'augmentation' must be mappings")
        return header, params, aug
    return {}, doc, {}
