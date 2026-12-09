import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint, load_render_model, perceptual_identity, save_checkpoint, save_render_model
from .data import write_json
from .densification import Topology
from .initialization import initialize
from .loader import Sampler, batches
from .losses import Objective, composite, ssim
from .optimizer import GaussianAdam
from .rasterizer import Camera, accumulate_statistics, render
from .settings import check_settings, training_identity

def make_camera(camera, settings, device):
    return Camera(
        camera,
        device,
        far=settings["far"],
        image_scale=settings["image_scale"],
        near=settings["near"],
        space_scale=settings["space_scale"],
    )

def make_optimizer(model, settings):
    return GaussianAdam(
        model,
        dc_lr=settings["dc_lr"],
        opacity_lr=settings["opacity_lr"],
        rotation_lr=settings["rotation_lr"],
        scale_lr=settings["scale_lr"],
        sh_lr=settings["sh_lr"],
        time_lr=settings["time_lr"],
        xyz_lr=settings["xyz_lr"],
    )

def make_topology(settings, spatial_scale, duration, interval):
    return Topology(
        spatial_scale,
        duration,
        interval,
        densify_every=settings["densify_every"],
        densify_from=settings["densify_from"],
        densify_until=settings["densify_until"],
        discard_opacity=settings["discard_opacity"],
        gradient_threshold=settings["gradient_threshold"],
        lr_steps=settings["lr_steps"],
        marginal_threshold=settings["marginal_threshold"],
        max_scene_scale=settings["max_scene_scale"],
        min_gradient=settings["min_gradient"],
        min_opacity=settings["min_opacity"],
        min_screen_radius=settings["min_screen_radius"],
        opacity_reset_every=settings["opacity_reset_every"],
        opacity_reset_radius=settings["opacity_reset_radius"],
        prune_until=settings["prune_until"],
        sh_degree=settings["sh_degree"],
        sh_every=settings["sh_every"],
        sh_gradient_threshold=settings["sh_gradient_threshold"],
        size_threshold=settings["size_threshold"],
        view_dependent_ratio=settings["view_dependent_ratio"],
        xyz_lr=settings["xyz_lr"],
        xyz_lr_final=settings["xyz_lr_final"],
    )

def make_objective(settings, device):
    return Objective(
        device,
        background_color=settings["background_color"],
        l1_weight=settings["l1_weight"],
        mask_weight=settings["mask_weight"],
        perceptual_compute_dtype=settings["perceptual_compute_dtype"],
        perceptual_include_rgb=settings["perceptual_include_rgb"],
        perceptual_start_step=settings["perceptual_start_step"],
        perceptual_weight=settings["perceptual_weight"],
        perceptual_weights=settings["perceptual_weights"],
        seed=settings["seed"],
        ssim_weight=settings["ssim_weight"],
    )

def _project_box_2d(camera, box_min, box_max):
    x0, y0, z0 = box_min
    x1, y1, z1 = box_max
    corners = camera.clip.new_tensor(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ]
    )
    hom = torch.cat((corners, torch.ones_like(corners[:, :1])), -1) @ camera.clip.T
    if (hom[:, 3] <= 1e-4).any():
        return None
    ndc = hom[:, :3] / hom[:, 3:]
    xs = (ndc[:, 0] + 1.0) * 0.5 * camera.width
    ys = (ndc[:, 1] + 1.0) * 0.5 * camera.height
    px0 = max(0, min(camera.width, int(math.floor(float(xs.min().item())))))
    px1 = max(0, min(camera.width, int(math.ceil(float(xs.max().item())))))
    py0 = max(0, min(camera.height, int(math.floor(float(ys.min().item())))))
    py1 = max(0, min(camera.height, int(math.ceil(float(ys.max().item())))))
    if px1 - px0 < 16 or py1 - py0 < 16:
        return None
    return px0, py0, px1, py1

def _compute_spatial_tile_masks(model, overlap):
    y = model.xyz[:, 1].detach()
    q_lo = torch.quantile(y, 0.05)
    q_hi = torch.quantile(y, 0.95)
    mid = 0.5 * (q_lo + q_hi)
    margin = overlap * (q_hi - q_lo)
    tile0 = y <= (mid + margin)
    tile1 = y >= (mid - margin)
    if not tile0.any():
        tile0 = torch.ones_like(tile0)
    if not tile1.any():
        tile1 = torch.ones_like(tile1)
    return tile0, tile1

def initialize_model(training_data, points, settings, device):
    return initialize(
        training_data,
        points,
        device,
        point_fraction=settings["point_fraction"],
        initial_opacity=settings["initial_opacity"],
        initial_scale=settings["initial_scale"],
        initial_span=settings["initial_span"],
        marginal_threshold=settings["marginal_threshold"],
        sh_degree=settings["sh_degree"],
        space_scale=settings["space_scale"],
    )

def train(
    training_data, points, output, settings, device="cuda", resume=False, stop_after=None, *, restore=check_settings
):
    settings = restore(settings)
    if training_data.image_scale != settings["image_scale"]:
        raise ValueError("Training data and configured image_scale differ")
    if stop_after is not None and stop_after <= 0:
        raise ValueError("--stop-after must be positive")
    if torch.device(device).type != "cuda":
        raise ValueError("Training requires a CUDA GPU")
    output = Path(output)
    sizes = {
        (int(c["height"] * settings["image_scale"]), int(c["width"] * settings["image_scale"]))
        for c in training_data.cameras
    }
    if len(sizes) != 1:
        raise ValueError("Batched training requires equal camera image sizes")

    if (
        settings["perceptual_weight"]
        and settings["perceptual_start_step"] < settings["steps"]
        and min(next(iter(sizes))) < 16
    ):
        raise ValueError("VGG loss requires training images at least 16 pixels high and wide; increase image_scale")
    fingerprint = training_data.fingerprint()
    carve_record = points.metadata
    if carve_record["scene"] != fingerprint:
        raise ValueError("Carved points do not match the training data inputs")
    if (
        not np.allclose(carve_record["bounds"], settings["bounds"])
        or carve_record["voxel_size"] != settings["voxel_size"]
    ):
        raise ValueError("Carve settings differ from the training configuration")
    checkpoint = output / "checkpoints/latest.pt"
    render_checkpoint = checkpoint.with_suffix(".npz")
    if (checkpoint.exists() or render_checkpoint.exists()) and not resume:
        raise FileExistsError("A checkpoint exists; use --resume or a new output")
    if resume and not checkpoint.exists() and not render_checkpoint.exists():
        raise FileNotFoundError("No checkpoint to resume")
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed(settings["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    spatial_scale = float(
        np.min(np.subtract(settings["bounds"][1], settings["bounds"][0])) / settings["space_scale"] / 2
    )
    topology = make_topology(settings, spatial_scale, training_data.duration, 1 / float(training_data.fps))
    raw_mask_box = os.environ.get("FDANYONE_MASK_BOX", "").strip()
    if raw_mask_box:
        coords = [float(x) for x in raw_mask_box.split(",")]
        if len(coords) == 6:
            s = float(settings["space_scale"])
            topology.set_mask_box(
                (min(coords[0], coords[3]) / s, min(coords[1], coords[4]) / s, min(coords[2], coords[5]) / s),
                (max(coords[0], coords[3]) / s, max(coords[1], coords[4]) / s, max(coords[2], coords[5]) / s),
            )
    raw_focus_box = os.environ.get("FDANYONE_FOCUS_BOX", "").strip()
    focus_steps = max(100, int(os.environ.get("FDANYONE_FOCUS_STEPS", "5000") or 5000))
    if raw_focus_box:
        fcoords = [float(x) for x in raw_focus_box.split(",")]
        if len(fcoords) == 6:
            s = float(settings["space_scale"])
            topology.set_focus_box(
                (min(fcoords[0], fcoords[3]) / s, min(fcoords[1], fcoords[4]) / s, min(fcoords[2], fcoords[5]) / s),
                (max(fcoords[0], fcoords[3]) / s, max(fcoords[1], fcoords[4]) / s, max(fcoords[2], fcoords[5]) / s),
            )
    spatial_tiles = int(os.environ.get("FDANYONE_SPATIAL_TILES", "1") or 1)
    spatial_overlap = max(0.05, min(0.45, float(os.environ.get("FDANYONE_SPATIAL_OVERLAP", "0.25") or 0.25)))
    space_aware_every = max(10, int(os.environ.get("FDANYONE_SPACE_AWARE_EVERY", "50") or 50))
    space_aware_steps = 5
    raw_window = os.environ.get("FDANYONE_FRAME_WINDOW", "").strip()
    frame_window = None
    if raw_window:
        wparts = [int(x) for x in raw_window.split(",")]
        if len(wparts) == 2 and 0 <= wparts[0] < wparts[1] <= len(training_data.frames):
            frame_window = (wparts[0], wparts[1])
    sampler_size = (
        len(training_data.cameras) * (frame_window[1] - frame_window[0])
        if frame_window is not None
        else len(training_data)
    )
    sampler = Sampler(sampler_size, settings["seed"])
    weights_identity = perceptual_identity(settings["perceptual_weights"] if settings["perceptual_weight"] else None)
    objective = make_objective(settings, device)
    start_step = 0
    if resume:
        if checkpoint.exists():
            payload, model = load_checkpoint(checkpoint, device)
            if payload["scene_fingerprint"] != fingerprint:
                raise ValueError("Resume requires identical training data")
            optimizer = make_optimizer(model, settings)
            optimizer.load_state_dict(payload["optimizer"])
            for name, value in payload["statistics"].items():
                setattr(model, name, value.to(device))
            topology.sh_threshold = payload["sh_threshold"]
            sampler.restore(payload["sampler"])
            torch.set_rng_state(payload["rng"].cpu())
            torch.cuda.set_rng_state(payload["cuda_rng"].cpu(), device)
            start_step = payload["step"]
            if objective.background_generator is not None:
                state = payload.get("background_rng")
                if state is not None:
                    objective.background_generator.set_state(state.cpu())
            del payload
        else:
            payload, model = load_render_model(render_checkpoint, device)
            optimizer = make_optimizer(model, settings)
            start_step = int(payload["step"])
            del payload
    else:
        model = initialize_model(training_data, points, settings, device)
        optimizer = make_optimizer(model, settings)
        if frame_window is not None:
            dt_pad = 2.0 / float(training_data.fps)
            t_lo = float(training_data.times[frame_window[0]]) - dt_pad
            t_hi = float(training_data.times[frame_window[1] - 1]) + dt_pad
            in_time = (model.time[:, 0] >= t_lo) & (model.time[:, 0] <= t_hi)
            if in_time.any() and not in_time.all():
                optimizer.resize(model, in_time)
                model.reset_statistics()
    outside_init = topology._outside_mask_box(model.xyz)
    if outside_init is not None and outside_init.any():
        if outside_init.all():
            raise ValueError("Mask box excludes all Gaussians; widen the box bounds.")
        optimizer.resize(model, ~outside_init)
        model.reset_statistics()
    log_path = output / "train.jsonl"
    if log_path.exists():
        lines = []
        for line in log_path.read_text().splitlines():
            try:
                if json.loads(line)["step"] <= start_step:
                    lines.append(line)
            except (ValueError, KeyError):
                break
        temporary = log_path.with_suffix(".tmp")
        temporary.write_text("".join(line + "\n" for line in lines))
        temporary.replace(log_path)
    write_json(output / "config.json", settings)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    preview_every = int(os.environ.get("FDANYONE_LIVE_PREVIEW_EVERY", "0") or 0)
    preview_target = os.environ.get("FDANYONE_PREVIEW_TARGET", "").strip()
    end_step = settings["steps"] if stop_after is None else min(settings["steps"], start_step + stop_after)
    if topology.focus_box is not None and resume:
        end_step = max(end_step, start_step + focus_steps)
        topology.prune_until = max(topology.prune_until, end_step)
    if end_step <= start_step:
        return checkpoint
    cameras = [make_camera(camera, settings, device) for camera in training_data.cameras]
    spatial_tile_masks = _compute_spatial_tile_masks(model, spatial_overlap) if (spatial_tiles == 2 and topology.focus_box is None) else None
    last_spatial_phase = None
    with (output / "train.jsonl").open("a") as log:
        for step, (pixels, indices) in enumerate(
            batches(
                training_data,
                sampler,
                start_step,
                end_step,
                device,
                batch_size=settings["batch_size"],
                loader_workers=settings["loader_workers"],
                seed=settings["seed"],
                frame_window=frame_window,
            ),
            start_step,
        ):
            if spatial_tile_masks is not None:
                half = space_aware_every + space_aware_steps
                pos_in_cycle = step % (2 * half)
                if pos_in_cycle < space_aware_every:
                    phase = "tile0"
                elif pos_in_cycle < half:
                    phase = "global0"
                elif pos_in_cycle < half + space_aware_every:
                    phase = "tile1"
                else:
                    phase = "global1"
                if phase != last_spatial_phase:
                    last_spatial_phase = phase
                    if phase == "tile0":
                        topology.set_spatial_tile_mask(spatial_tile_masks[0])
                    elif phase == "tile1":
                        topology.set_spatial_tile_mask(spatial_tile_masks[1])
                    else:
                        topology.set_spatial_tile_mask(None)
                    gc.collect()
                    torch.cuda.empty_cache()
            optimizer.zero_grad(set_to_none=True)
            images, alphas, metadata = [], [], []
            focus_crops = []
            for batch_pos, index in enumerate(indices):
                camera_idx, frame_idx = divmod(index, len(training_data.frames))
                image, alpha, meta = render(
                    model,
                    cameras[camera_idx],
                    float(training_data.times[frame_idx]),
                    marginal_threshold=settings["marginal_threshold"],
                )
                images.append(image)
                alphas.append(alpha)
                metadata.append(meta)
                if topology.focus_box is not None:
                    crop = _project_box_2d(cameras[camera_idx], topology.focus_box[0], topology.focus_box[1])
                    if crop is not None:
                        focus_crops.append((batch_pos, crop))
            stacked_images = torch.stack(images)
            stacked_alphas = torch.stack(alphas)
            loss, terms = objective(stacked_images, stacked_alphas, pixels[:, :3], pixels[:, 3:], step=step)
            if focus_crops:
                crop_losses = []
                for b_idx, (px0, py0, px1, py1) in focus_crops:
                    pred_c = stacked_images[b_idx : b_idx + 1, :, py0:py1, px0:px1]
                    tgt_c = pixels[b_idx : b_idx + 1, :3, py0:py1, px0:px1]
                    if objective.background_generator is not None:
                        pred_c = composite(pred_c, stacked_alphas[b_idx : b_idx + 1, :, py0:py1, px0:px1], 0.0)
                        tgt_c = composite(tgt_c, pixels[b_idx : b_idx + 1, 3:, py0:py1, px0:px1], 0.0)
                    c_l1 = (pred_c - tgt_c).abs().mean()
                    c_ssim = 1.0 - ssim(pred_c, tgt_c)
                    crop_losses.append(0.4 * c_l1 + 0.1 * c_ssim)
                loss = loss + torch.stack(crop_losses).mean()
            if len(training_data.cameras) < 6:
                sparse_reg = 0.001 * (stacked_alphas * (1.0 - stacked_alphas)).mean()
                loss = loss + sparse_reg
            loss.backward()
            changed, counts = topology.update(model, optimizer, step)
            optimizer.step()
            topology.refresh_sh_threshold(model)
            if not changed and 0 < step <= settings["prune_until"]:
                accumulate_statistics(model, metadata)
            if changed:
                if spatial_tiles == 2 and topology.focus_box is None:
                    spatial_tile_masks = _compute_spatial_tile_masks(model, spatial_overlap)
                    if last_spatial_phase == "tile0":
                        topology.set_spatial_tile_mask(spatial_tile_masks[0])
                    elif last_spatial_phase == "tile1":
                        topology.set_spatial_tile_mask(spatial_tile_masks[1])
                torch.cuda.empty_cache()
            if step % settings["log_every"] == 0 or step + 1 == end_step:
                with torch.no_grad():
                    fg_mse = ((stacked_images - pixels[:, :3]) * pixels[:, 3:]).square().mean().item()
                    psnr = float(min(60.0, 10.0 * math.log10(1.0 / max(fg_mse, 1e-10))))
                record = {name: float(value.detach()) for name, value in {**terms, "loss": loss}.items()}
                if not all(math.isfinite(value) for value in record.values()):
                    raise RuntimeError(f"Nonfinite loss at step {step}")
                record.update(
                    step=step + 1,
                    points=len(model),
                    degree=model.degree,
                    psnr=psnr,
                    seconds=time.monotonic() - started,
                    peak_memory_bytes=torch.cuda.max_memory_allocated(device),
                    **counts,
                )
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)
            if preview_every > 0 and (step == start_step or (step + 1) % preview_every == 0 or step + 1 == end_step):
                preview_payload = dict(
                    step=step + 1,
                    degree=model.degree,
                    cameras=training_data.cameras,
                    times=training_data.times.tolist(),
                    fps=str(training_data.fps),
                    config=settings,
                    model={k: v.detach().cpu() for k, v in model.tensors().items()},
                )
                save_render_model(checkpoint.with_name("preview.npz"), preview_payload, compress=False)
                if preview_target:
                    save_render_model(Path(preview_target), preview_payload, compress=False)
            del stacked_images, stacked_alphas, images, alphas, metadata, loss, terms
            if changed or (step + 1) % 250 == 0:
                gc.collect()
                torch.cuda.empty_cache()
            retain = step + 1 in settings["checkpoint_steps"]
            if (step + 1) % settings["save_every"] == 0 or step + 1 == end_step or retain:
                background_rng = (
                    objective.background_generator.get_state() if objective.background_generator is not None else None
                )
                save_checkpoint(
                    checkpoint,
                    model,
                    optimizer,
                    topology,
                    sampler,
                    training_data,
                    settings,
                    step + 1,
                    fingerprint,
                    background_rng,
                    weights_identity,
                )
                if retain:

                    for suffix in (".pt", ".npz"):
                        saved = checkpoint.with_name(f"step-{step + 1:06d}{suffix}")
                        if saved.exists():
                            saved.unlink()
                        saved.hardlink_to(checkpoint.with_suffix(suffix))
    return checkpoint
