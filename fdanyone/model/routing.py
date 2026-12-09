from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from fdanyone.views import VIEWS_PER_GROUP

if TYPE_CHECKING:
    from fdanyone.views import ViewPlan

CameraOrder = tuple[int, ...]
CameraGroup = tuple[int, ...]
StepGroups = tuple[CameraGroup, ...]
Routes = tuple[StepGroups, ...]

def denoising_camera_order(view_plan: ViewPlan) -> CameraOrder:
    layers = view_plan.resolved_layers
    num_layers = len(layers)
    total_views = sum(layer.views for layer in layers)
    if total_views <= 0 or num_layers <= 0:
        raise ValueError("A denoising camera order requires a non-empty resolved view plan.")
    if len(set(view_plan.layer_pitches)) != num_layers:
        raise ValueError("A denoising camera order requires distinct pitch layers.")
    if num_layers == 1:
        return tuple(range(layers[0].views))

    uniform = all(
        layer.views == layers[0].views
        and layer.start_yaw == layers[0].start_yaw
        and layer.yaw_span == layers[0].yaw_span
        for layer in layers
    )
    layers_by_pitch = tuple(sorted(range(num_layers), key=lambda idx: layers[idx].pitch))

    if uniform and not (layers[0].views > 1 and layers[0].views % 2 and num_layers % 2):
        views_per_layer = layers[0].views
        if views_per_layer == 1:
            return layers_by_pitch
        transpose = views_per_layer % 2 == 1
        rows, columns = (views_per_layer, num_layers) if transpose else (num_layers, views_per_layer)

        def camera_id(row: int, column: int) -> int:
            pitch_rank, yaw_index = (column, row) if transpose else (row, column)
            return layers_by_pitch[pitch_rank] * views_per_layer + yaw_index

        order = [camera_id(row, 0) for row in range(rows)]
        for column in range(1, columns):
            row_order = range(rows - 1, 0, -1) if column % 2 else range(1, rows)
            order.extend(camera_id(row, column) for row in row_order)
        order.extend(camera_id(0, column) for column in range(columns - 1, 0, -1))
        return tuple(order)

    offsets = []
    running = 0
    for layer in layers:
        offsets.append(running)
        running += layer.views
    order = []
    for pitch_rank, layer_index in enumerate(layers_by_pitch):
        base = offsets[layer_index]
        count = layers[layer_index].views
        indices = range(count - 1, -1, -1) if pitch_rank % 2 else range(count)
        order.extend(base + idx for idx in indices)
    return tuple(order)

def cyclic_groups(
    camera_order: Sequence[int],
    group_size: int,
    offset: int = 0,
) -> StepGroups:
    order = tuple(camera_order)
    num_views = len(order)
    if num_views <= 0 or group_size <= 0:
        raise ValueError(f"{num_views} cameras require positive group_size={group_size}.")
    shifted = tuple(order[(offset + index) % num_views] for index in range(num_views))
    if num_views <= group_size:
        return (shifted,)
    if num_views % group_size == 0:
        return tuple(shifted[start : start + group_size] for start in range(0, num_views, group_size))
    num_groups = (num_views + group_size - 1) // group_size
    base, extra = divmod(num_views, num_groups)
    groups = []
    cursor = 0
    for idx in range(num_groups):
        size = base + (1 if idx < extra else 0)
        groups.append(shifted[cursor : cursor + size])
        cursor += size
    return tuple(groups)

def routing_steps(
    *,
    view_plan: ViewPlan,
    num_steps: int,
    tcr_stride: int = 1,
    freeze_after_one_cycle: bool = False,
) -> Routes:
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
    if tcr_stride <= 0:
        raise ValueError(f"tcr_stride must be positive, got {tcr_stride}.")
    camera_order = denoising_camera_order(view_plan)
    group_limit = min(VIEWS_PER_GROUP, len(camera_order))

    def step_offset(step_index: int) -> int:
        if not view_plan.enable_tcr:
            return 0
        offset = step_index * tcr_stride
        if freeze_after_one_cycle and offset >= group_limit:
            return 0
        return offset

    return tuple(
        cyclic_groups(
            camera_order,
            group_limit,
            step_offset(step_index),
        )
        for step_index in range(num_steps)
    )

def validate_routes(routes: Routes, num_views: int) -> None:
    if num_views <= 0:
        raise ValueError(f"Target denoising requires a positive camera count, got {num_views}.")
    if not routes:
        raise ValueError("Target denoising requires at least one routing step.")
    if not routes[0] or not routes[0][0]:
        raise ValueError("Target denoising requires non-empty camera groups.")

    num_groups = len(routes[0])
    expected_ids = list(range(num_views))
    for step_index, groups in enumerate(routes):
        if len(groups) != num_groups:
            raise ValueError(f"Routing step {step_index} has {len(groups)} groups; every step must have {num_groups}.")
        if any(not 1 <= len(group) <= VIEWS_PER_GROUP for group in groups):
            raise ValueError(f"Routing step {step_index} contains camera groups outside 1..{VIEWS_PER_GROUP}.")
        camera_ids = sorted(camera_id for group in groups for camera_id in group)
        if camera_ids != expected_ids:
            raise ValueError(
                f"Routing step {step_index} is not a disjoint partition of cameras 0..{num_views - 1}: {groups}."
            )
