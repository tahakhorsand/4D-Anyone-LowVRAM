from __future__ import annotations

import re
from pathlib import Path

from fdanyone.errors import ConfigurationError

PITCH_PRESETS = ((15,), (15, 0), (30, 15, 0), (30, 15, 0, -15), (45, 30, 15, 0, -15))
MAX_LAYERS = len(PITCH_PRESETS)
_ASSETS = Path(__file__).with_name("assets")
SLIDER_HTML = (_ASSETS / "slider.html").read_text(encoding="utf-8")
SLIDER_JS = (_ASSETS / "slider.js").read_text(encoding="utf-8")
PITCHES_HTML = (_ASSETS / "pitches.html").read_text(encoding="utf-8")
PITCHES_JS = (_ASSETS / "pitches.js").read_text(encoding="utf-8")

def view_counts(num_layers: int) -> tuple[int, ...]:
    return tuple(range(1, 49))

def validate_view_count(views, num_layers):
    if not 1 <= num_layers <= MAX_LAYERS:
        raise ConfigurationError(f"No. Layers must be between 1 and {MAX_LAYERS}.")
    if not 1 <= int(views) <= 48:
        raise ConfigurationError("Views Per Layer must be between 1 and 48.")

def gpu_model(name: str) -> str:

    name = re.sub(r"\b(NVIDIA|GeForce|Tesla|Quadro)\s*", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\bRTX\s+(?=A\d)", "", name, flags=re.IGNORECASE)
    name = re.sub(r"-(?:SXM\d*|PCIE)-", " ", name, flags=re.IGNORECASE)
    name = re.sub(r"\s+HBM\w*\b", "", name, flags=re.IGNORECASE)
    return name.strip()

def describe_gpus(models: dict[int, str]) -> str:

    groups = {}
    for index, name in models.items():
        groups.setdefault(name, []).append(str(index))
    if not groups:
        return "No CUDA GPUs Available"
    if len(groups) == 1:
        return next(iter(groups))
    return "\n".join(f"{', '.join(indices)} · {name}" for name, indices in groups.items())
