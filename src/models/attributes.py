"""
Typed per-class attributes (e.g. occluded: yes/no, side: left/right,
quality: 1-5) and the name of the person annotating.
"""
from dataclasses import dataclass, field
from typing import Any, List, Optional

KINDS = ("bool", "choice", "int", "float", "text")


@dataclass
class AttributeDef:
    """One attribute a class's annotations can carry."""
    name: str
    kind: str = "text"                       # one of KINDS
    choices: List[str] = field(default_factory=list)  # for "choice"
    default: Any = None
    required: bool = False                   # Check Labels reports annotations without a value

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Unknown attribute type {self.kind!r} (use one of {', '.join(KINDS)})")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"Attribute {self.name!r}: a choice attribute needs choices")
        if self.default is not None:
            self.default = self.coerce(self.default)

    def coerce(self, value: Any) -> Any:
        """Value converted to this attribute's type. Raises ValueError when it doesn't fit."""
        if value is None or value == "":
            return None
        if self.kind == "bool":
            if isinstance(value, str):
                v = value.strip().lower()
                if v in ("1", "true", "yes", "y", "on"):
                    return True
                if v in ("0", "false", "no", "n", "off"):
                    return False
                raise ValueError(f"{self.name}: {value!r} is not yes/no")
            return bool(value)
        if self.kind == "int":
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(f"{self.name}: {value!r} is not a whole number")
            return int(value)
        if self.kind == "float":
            return float(value)
        if self.kind == "choice":
            value = str(value)
            if value not in self.choices:
                raise ValueError(f"{self.name}: {value!r} is not one of {', '.join(self.choices)}")
            return value
        return str(value)

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "choices": list(self.choices),
                "default": self.default, "required": self.required}

    @classmethod
    def from_dict(cls, data: dict) -> "AttributeDef":
        return cls(name=data["name"], kind=data.get("kind", "text"), choices=list(data.get("choices") or []),
                   default=data.get("default"), required=bool(data.get("required", False)))


def default_values(defs: List[AttributeDef]) -> dict:
    """Attribute values a new annotation of a class starts with."""
    return {d.name: d.default for d in defs if d.default is not None}


# -- who is annotating ------------------------------------------------------
# Set by the app (Edit → Annotator Name); new annotations record it in created_by.
_current_annotator = ""


def set_current_annotator(name: Optional[str]):
    global _current_annotator
    _current_annotator = (name or "").strip()


def current_annotator() -> str:
    return _current_annotator
