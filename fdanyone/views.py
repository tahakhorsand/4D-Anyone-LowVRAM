from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fdanyone.config import CAMERA
from fdanyone.errors import ConfigurationError

VIEWS_PER_GROUP = 6
MIN_PITCH = -15
MAX_PITCH = 45

RCP_CAMERA_ORDER = (4, 9, 14, 19, 0, 12)
RCP_FILL_PRIORITY = (12, 19, 4)

@dataclass(frozen=True)
class LayerSpec:
    pitch: int
    views: int
    start_yaw: int
    yaw_span: int

@dataclass(frozen=True)
class TargetView:

    camera_id: int
    layer_index: int
    pitch: int
    yaw: float

@dataclass(frozen=True)
class ViewPlan:

    views_per_layer: int
    layer_pitches: tuple[int, ...]
    start_yaw: int
    yaw_span: int
    enable_rcp: bool
    enable_tcr: bool
    external_reference_count: int = 0
    layers: tuple[LayerSpec, ...] | None = None

    @property
    def resolved_layers(self) -> tuple[LayerSpec, ...]:
        if self.layers is not None:
            return self.layers
        return tuple(
            LayerSpec(
                pitch=pitch,
                views=self.views_per_layer,
                start_yaw=self.start_yaw,
                yaw_span=self.yaw_span,
            )
            for pitch in self.layer_pitches
        )

    @property
    def target_packed_views(self) -> int:
        return 2 if self.enable_rcp or self.external_reference_count else 1

    @property
    def num_layers(self) -> int:
        return len(self.resolved_layers)

    @property
    def num_target_views(self) -> int:
        return sum(layer.views for layer in self.resolved_layers)

    @property
    def num_groups(self) -> int:
        return max(1, (self.num_target_views + VIEWS_PER_GROUP - 1) // VIEWS_PER_GROUP)

    @property
    def target_views(self) -> tuple[TargetView, ...]:
        views: list[TargetView] = []
        camera_id = 0
        for layer_index, layer in enumerate(self.resolved_layers):
            step = layer.yaw_span / layer.views
            for view_index in range(layer.views):
                views.append(
                    TargetView(
                        camera_id=camera_id,
                        layer_index=layer_index,
                        pitch=layer.pitch,
                        yaw=layer.start_yaw + view_index * step,
                    )
                )
                camera_id += 1
        return tuple(views)

    @property
    def front_camera_ids(self) -> tuple[int, ...]:
        return tuple(view.camera_id for view in self.target_views if abs(view.yaw % 360.0) < 1e-8)

    @property
    def rcp_camera_ids(self) -> tuple[int, ...]:
        return RCP_CAMERA_ORDER if self.enable_rcp else ()

    @property
    def rcp_reference_indices(self) -> tuple[int, ...]:

        if not self.enable_rcp:
            return ()
        if not self.external_reference_count:
            return tuple(range(4))
        cameras = RCP_FILL_PRIORITY[: 4 - self.external_reference_count]
        return tuple(RCP_CAMERA_ORDER.index(camera) for camera in cameras)

    @property
    def is_canonical_target_ring(self) -> bool:
        return (
            self.layers is None
            and self.views_per_layer == CAMERA.count
            and self.layer_pitches == (int(CAMERA.pitch_degrees),)
            and self.start_yaw == 0
            and self.yaw_span == 360
        )

    def to_dict(self) -> dict[str, object]:
        payload = {
            "views_per_layer": self.views_per_layer,
            "layer_pitches": list(self.layer_pitches),
            "start_yaw": self.start_yaw,
            "yaw_span": self.yaw_span,
            "enable_rcp": self.enable_rcp,
            "enable_tcr": self.enable_tcr,
            **({"external_reference_count": self.external_reference_count} if self.external_reference_count else {}),
        }
        if self.layers is not None:
            payload["layers"] = [
                {
                    "pitch": layer.pitch,
                    "views": layer.views,
                    "start_yaw": layer.start_yaw,
                    "yaw_span": layer.yaw_span,
                }
                for layer in self.layers
            ]
        return payload

    @classmethod
    def from_dict(cls, value: object) -> ViewPlan:
        if not isinstance(value, dict):
            raise ConfigurationError("View plan must be a JSON object.")
        try:
            return resolve_view_plan(
                views_per_layer=value["views_per_layer"],
                layer_pitches=value["layer_pitches"],
                start_yaw=value["start_yaw"],
                yaw_span=value["yaw_span"],
                enable_rcp=value["enable_rcp"],
                enable_tcr=value["enable_tcr"],
                external_reference_count=value.get("external_reference_count", 0),
                layers=value.get("layers"),
            )
        except KeyError as exc:
            raise ConfigurationError(f"View plan is missing {exc.args[0]!r}.") from None

def _integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer, got {value!r}.")
    return value

def _layer_pitches(value: object) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ConfigurationError("layer_pitches must be a non-empty list of integer degrees.")
    pitches = tuple(_integer("Each layer pitch", pitch) for pitch in value)
    if len(set(pitches)) != len(pitches):
        raise ConfigurationError(f"layer_pitches must not contain duplicates, got {list(pitches)}.")
    invalid = [pitch for pitch in pitches if not MIN_PITCH <= pitch <= MAX_PITCH]
    if invalid:
        raise ConfigurationError(
            f"Each layer pitch must be between {MIN_PITCH} and {MAX_PITCH} degrees, got {invalid}."
        )
    return pitches

def _normalize_layers(value: object) -> tuple[LayerSpec, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ConfigurationError("layers must be a non-empty list.")
    specs: list[LayerSpec] = []
    for item in value:
        if isinstance(item, LayerSpec):
            pitch = _integer("Layer pitch", item.pitch)
            views = _integer("Layer views", item.views)
            start_yaw = _integer("Layer start_yaw", item.start_yaw)
            yaw_span = _integer("Layer yaw_span", item.yaw_span)
        elif isinstance(item, dict):
            pitch = _integer("Layer pitch", item.get("pitch"))
            views = _integer("Layer views", item.get("views"))
            start_yaw = _integer("Layer start_yaw", item.get("start_yaw"))
            yaw_span = _integer("Layer yaw_span", item.get("yaw_span"))
        else:
            raise ConfigurationError("Each layer must be a configuration object.")
        if not MIN_PITCH <= pitch <= MAX_PITCH:
            raise ConfigurationError(f"Layer pitch must be between {MIN_PITCH} and {MAX_PITCH} degrees, got {pitch}.")
        if not 1 <= views <= 48:
            raise ConfigurationError(f"Layer views must be between 1 and 48, got {views}.")
        start_yaw = (start_yaw + 180) % 360 - 180
        if not 0 < yaw_span <= 360:
            raise ConfigurationError(f"Layer yaw_span must be between 1 and 360 degrees, got {yaw_span}.")
        specs.append(LayerSpec(pitch=pitch, views=views, start_yaw=start_yaw, yaw_span=yaw_span))
    pitches = [spec.pitch for spec in specs]
    if len(set(pitches)) != len(pitches):
        raise ConfigurationError(f"layer_pitches must not contain duplicates, got {pitches}.")
    return tuple(specs)

def resolve_view_plan(
    *,
    views_per_layer: int = 24,
    layer_pitches: Sequence[int] = (15,),
    start_yaw: int = 0,
    yaw_span: int = 360,
    enable_rcp: bool = True,
    enable_tcr: bool = True,
    external_reference_count: int = 0,
    layers: Sequence[dict | LayerSpec] | None = None,
) -> ViewPlan:
    if layers is not None:
        resolved_layers = _normalize_layers(layers)
        pitches = tuple(layer.pitch for layer in resolved_layers)
        views_per_layer = resolved_layers[0].views
        start_yaw = resolved_layers[0].start_yaw
        yaw_span = resolved_layers[0].yaw_span
        total_views = sum(layer.views for layer in resolved_layers)
        uniform = all(
            layer.views == views_per_layer and layer.start_yaw == start_yaw and layer.yaw_span == yaw_span
            for layer in resolved_layers
        )
        stored_layers = None if uniform else resolved_layers
    else:
        views_per_layer = _integer("views_per_layer", views_per_layer)
        if views_per_layer <= 0:
            raise ConfigurationError(f"views_per_layer must be positive, got {views_per_layer}.")
        pitches = _layer_pitches(layer_pitches)
        start_yaw = _integer("start_yaw", start_yaw)
        start_yaw = (start_yaw + 180) % 360 - 180
        yaw_span = _integer("yaw_span", yaw_span)
        if not 0 < yaw_span <= 360:
            raise ConfigurationError(f"yaw_span must be between 1 and 360 degrees, got {yaw_span}.")
        total_views = views_per_layer * len(pitches)
        stored_layers = None
    if total_views <= 0:
        raise ConfigurationError("At least 1 target view is required.")
    if not isinstance(enable_rcp, bool):
        raise ConfigurationError(f"enable_rcp must be True or False, got {enable_rcp!r}.")
    if not isinstance(enable_tcr, bool):
        raise ConfigurationError(f"enable_tcr must be True or False, got {enable_tcr!r}.")

    external_reference_count = _integer("external_reference_count", external_reference_count)
    if not 0 <= external_reference_count <= 4:
        raise ConfigurationError("external_reference_count must be between 0 and 4.")
    if external_reference_count:
        rcp_active = external_reference_count < 4
    else:
        rcp_active = enable_rcp and total_views > VIEWS_PER_GROUP
    return ViewPlan(
        views_per_layer=views_per_layer,
        layer_pitches=pitches,
        start_yaw=start_yaw,
        yaw_span=yaw_span,
        enable_rcp=rcp_active,
        enable_tcr=enable_tcr,
        external_reference_count=external_reference_count,
        layers=stored_layers,
    )
