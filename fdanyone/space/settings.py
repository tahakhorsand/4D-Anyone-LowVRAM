from __future__ import annotations

import inspect
import math
from pathlib import Path

from fdanyone.errors import ConfigurationError
from fdanyone.views import ViewPlan, resolve_view_plan

def complete_options(options: dict) -> dict:
    from inference import inference

    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(inference).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }
    return {**defaults, **options}

def options_view_plan(options: dict) -> ViewPlan:
    return resolve_view_plan(
        external_reference_count=len(options["reference_video_paths"] or []),
        views_per_layer=options["views_per_layer"],
        layer_pitches=options["layer_pitches"],
        start_yaw=options["start_yaw"],
        yaw_span=options["yaw_span"],
        enable_rcp=options["enable_rcp"],
        enable_tcr=options["enable_tcr"],
        layers=options.get("layer_configs"),
    )

def validate_options(options: dict) -> None:
    from fdanyone.video import validate_clip_options

    options = complete_options(options)
    options_view_plan(options)
    fps = options["target_fps"]
    validate_clip_options(start_time=options["start_time"], fps=None if str(fps).lower() == "auto" else fps)

def make_options(video, views, pitches, start_yaw, yaw_span, turbo, start_time, *, layer_configs=None) -> dict:
    from fdanyone.video import validate_clip_options

    if not video or not Path(video).is_file():
        raise ConfigurationError("The source video is unavailable. Check --video_path.")
    validate_clip_options(start_time=start_time, fps=None)
    return {
        "video_path": str(Path(video).resolve()),
        **layout_options(views, pitches, start_yaw, yaw_span, layer_configs=layer_configs),
        "enable_turbo": bool(turbo),
        "start_time": float(start_time),
    }

def layout_options(views, pitches, start_yaw, yaw_span, *, layer_configs=None) -> dict:
    if layer_configs is not None:
        plan = resolve_view_plan(layers=layer_configs)
        return {
            "views_per_layer": plan.views_per_layer,
            "layer_pitches": list(plan.layer_pitches),
            "start_yaw": plan.start_yaw,
            "yaw_span": plan.yaw_span,
            "layer_configs": [
                {
                    "pitch": layer.pitch,
                    "views": layer.views,
                    "start_yaw": layer.start_yaw,
                    "yaw_span": layer.yaw_span,
                }
                for layer in plan.resolved_layers
            ],
        }
    values = {"views_per_layer": views, "start_yaw": start_yaw, "yaw_span": yaw_span}
    for name, value in values.items():
        if value is None or not math.isfinite(float(value)) or int(value) != float(value):
            raise ConfigurationError(f"{name} must be an integer.")
    values = {name: int(value) for name, value in values.items()}
    values["layer_pitches"] = pitches
    resolve_view_plan(**values)
    return values
