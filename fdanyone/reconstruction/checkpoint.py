import json
import os
from pathlib import Path

import numpy as np
import torch

from fdanyone.io import sha256_file

from .gaussian import Gaussians

RENDER_DTYPES = {name: np.float32 if name in ("xyz", "time", "time_scale") else np.float16 for name in Gaussians.names}

def perceptual_identity(weights):
    if weights is None:
        return None
    return sha256_file(weights)

def save_checkpoint(
    path,
    model,
    optimizer,
    topology,
    sampler,
    training_data,
    settings,
    step,
    fingerprint,
    background_rng=None,
    weights_identity=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        format=1,
        weights_identity=weights_identity,
        step=step,
        model={k: v.cpu() for k, v in model.tensors().items()},
        degree=model.degree,
        config=settings,
        cameras=training_data.cameras,
        times=training_data.times.tolist(),
        fps=str(training_data.fps),
        scene_fingerprint=fingerprint,
        optimizer=optimizer.state_dict(),
        statistics={name: getattr(model, name).cpu() for name in ("gradient_sum", "observations", "radius")},
        sh_threshold=topology.sh_threshold,
        sampler=sampler.state_dict(),
        rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(model.xyz.device),
        background_rng=background_rng,
    )

    save_render_model(path.with_suffix(".npz"), payload)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)

def load_checkpoint(path, device="cuda"):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("format") != 1:
        raise ValueError("Unsupported reconstruction checkpoint")
    model = Gaussians({k: v.to(device) for k, v in payload["model"].items()}, payload["degree"])
    if not len(model) or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Checkpoint has empty/nonfinite Gaussians")
    return payload, model

def render_config(saved):

    fields = ("image_scale", "space_scale", "near", "far", "marginal_threshold")
    missing = set(fields) - saved.keys()
    if missing:
        raise ValueError(f"Checkpoint lacks rendering settings: {sorted(missing)}")
    return {key: saved[key] for key in fields}

def save_render_model(path, payload, *, compress=True):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Render models use .npz")
    metadata = {key: payload[key] for key in ("step", "degree", "cameras", "times", "fps")}
    metadata.update(format="4dgs-render/1", config=render_config(payload["config"]))
    encoded = np.frombuffer(json.dumps(metadata, allow_nan=False).encode("utf-8"), dtype=np.uint8)
    arrays = {}
    for name, dtype in RENDER_DTYPES.items():
        with np.errstate(over="ignore", invalid="ignore"):
            array = payload["model"][name].detach().numpy().astype(dtype, copy=False)
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite render parameter after storage conversion: {name}")
        arrays[name] = array
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    saver = np.savez_compressed if compress else np.savez
    with temporary.open("wb") as stream:
        saver(stream, metadata=encoded, **arrays)
    os.replace(temporary, path)

def load_render_model(path, device="cuda"):

    if Path(path).suffix != ".npz":
        raise ValueError("Rendering requires a .npz model, not a training .pt checkpoint")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {*Gaussians.names, "metadata"}:
            raise ValueError("Render model has unexpected or missing arrays")
        encoded = archive["metadata"]
        if encoded.dtype != np.uint8 or encoded.ndim != 1:
            raise ValueError("Render metadata must be UTF-8 JSON bytes")
        metadata = json.loads(encoded.tobytes().decode("utf-8"))
        if metadata.get("format") != "4dgs-render/1":
            raise ValueError("Unsupported render model format")
        if set(metadata) != {"format", "step", "degree", "cameras", "times", "fps", "config"}:
            raise ValueError("Render model has unexpected or missing metadata")
        degree = metadata["degree"]
        if type(degree) is not int or not 0 <= degree <= 3:
            raise ValueError("Invalid spherical-harmonic degree")
        tensors = {}
        xyz = archive["xyz"]
        count = xyz.shape[0] if xyz.ndim == 2 else 0
        shapes = dict(xyz=(3,), time=(1,), scale=(3,), time_scale=(1,), left=(4,), right=(4,), opacity=(1,), dc=(1, 3))
        for name in Gaussians.names:
            array = xyz if name == "xyz" else archive[name]
            shape = shapes.get(name)
            valid = (
                array.shape == (count, *shape)
                if shape
                else (
                    array.ndim == 3
                    and array.shape[0] == count
                    and array.shape[1] >= (degree + 1) ** 2 - 1
                    and array.shape[2] == 3
                )
            )
            if (
                not count
                or array.dtype not in (np.float32, RENDER_DTYPES[name])
                or not valid
                or not np.isfinite(array).all()
            ):
                raise ValueError(f"Invalid render model array: {name}")
            tensors[name] = torch.from_numpy(array).to(device)
    render_config(metadata["config"])
    return metadata, Gaussians(tensors, degree)

def _rotation_matrix_to_quaternion(matrices):
    trace = matrices[:, 0, 0] + matrices[:, 1, 1] + matrices[:, 2, 2]
    quats = matrices.new_zeros((matrices.shape[0], 4))
    pos = trace > 0
    if pos.any():
        s = torch.sqrt((trace[pos] + 1.0).clamp_min(1e-12)) * 2.0
        quats[pos, 0] = 0.25 * s
        quats[pos, 1] = (matrices[pos, 2, 1] - matrices[pos, 1, 2]) / s
        quats[pos, 2] = (matrices[pos, 0, 2] - matrices[pos, 2, 0]) / s
        quats[pos, 3] = (matrices[pos, 1, 0] - matrices[pos, 0, 1]) / s
    rem = ~pos
    if rem.any():
        m = matrices[rem]
        q = quats[rem]
        c0 = (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
        c1 = (~c0) & (m[:, 1, 1] > m[:, 2, 2])
        c2 = (~c0) & (~c1)
        if c0.any():
            s = torch.sqrt((1.0 + m[c0, 0, 0] - m[c0, 1, 1] - m[c0, 2, 2]).clamp_min(1e-12)) * 2.0
            q[c0, 0] = (m[c0, 2, 1] - m[c0, 1, 2]) / s
            q[c0, 1] = 0.25 * s
            q[c0, 2] = (m[c0, 0, 1] + m[c0, 1, 0]) / s
            q[c0, 3] = (m[c0, 0, 2] + m[c0, 2, 0]) / s
        if c1.any():
            s = torch.sqrt((1.0 + m[c1, 1, 1] - m[c1, 0, 0] - m[c1, 2, 2]).clamp_min(1e-12)) * 2.0
            q[c1, 0] = (m[c1, 0, 2] - m[c1, 2, 0]) / s
            q[c1, 1] = (m[c1, 0, 1] + m[c1, 1, 0]) / s
            q[c1, 2] = 0.25 * s
            q[c1, 3] = (m[c1, 1, 2] + m[c1, 2, 1]) / s
        if c2.any():
            s = torch.sqrt((1.0 + m[c2, 2, 2] - m[c2, 0, 0] - m[c2, 1, 1]).clamp_min(1e-12)) * 2.0
            q[c2, 0] = (m[c2, 1, 0] - m[c2, 0, 1]) / s
            q[c2, 1] = (m[c2, 0, 2] + m[c2, 2, 0]) / s
            q[c2, 2] = (m[c2, 1, 2] + m[c2, 2, 1]) / s
            q[c2, 3] = 0.25 * s
        quats[rem] = q
    return torch.nn.functional.normalize(quats, dim=-1)

@torch.no_grad()
def export_ply(model_path, output_path, frame_index=0, device="cpu"):
    payload, model = load_render_model(model_path, device=device)
    model.eval()
    config = render_config(payload["config"])
    times = payload["times"]
    idx = max(0, min(len(times) - 1, int(frame_index)))
    time_value = float(times[idx])
    spatial, velocity, variance = model.covariance(packed=False)
    dt = time_value - model.time
    marginal = torch.exp(-0.5 * dt.square() / variance)
    indices = torch.where(marginal[:, 0] > config["marginal_threshold"])[0]
    if not len(indices):
        raise ValueError(f"No active Gaussians at frame {idx}")
    xyz = (model.xyz[indices] + velocity[indices] * dt[indices]).cpu().numpy().astype(np.float32)
    opacity_prob = (model.opacity[indices].sigmoid() * marginal[indices, :1]).clamp(1e-6, 1.0 - 1e-6)
    opacity = torch.logit(opacity_prob).cpu().numpy().astype(np.float32)
    eigvals, eigvecs = torch.linalg.eigh(spatial[indices].float())
    det = torch.linalg.det(eigvecs)
    flip = det < 0
    if flip.any():
        eigvecs = eigvecs.clone()
        eigvecs[flip, :, 0] *= -1.0
    scales = (0.5 * torch.log(eigvals.clamp_min(1e-12))).cpu().numpy().astype(np.float32)
    rotations = _rotation_matrix_to_quaternion(eigvecs).cpu().numpy().astype(np.float32)
    dc = model.dc[indices].reshape(len(indices), 3).cpu().numpy().astype(np.float32)
    sh_count = (payload["degree"] + 1) ** 2 - 1
    if sh_count > 0:
        sh = model.sh[indices, :sh_count].transpose(1, 2).reshape(len(indices), sh_count * 3).cpu().numpy().astype(np.float32)
    else:
        sh = np.zeros((len(indices), 0), dtype=np.float32)
    normals = np.zeros_like(xyz, dtype=np.float32)
    rest_names = [f"f_rest_{i}" for i in range(sh.shape[1])]
    names = [
        "x", "y", "z", "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2",
        *rest_names,
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ]
    dtype = np.dtype([(name, "<f4") for name in names])
    vertices = np.empty(len(indices), dtype=dtype)
    packed = np.concatenate([xyz, normals, dc, sh, opacity, scales, rotations], axis=1)
    for col, name in enumerate(names):
        vertices[name] = packed[:, col]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(indices)}\n"
        + "".join(f"property float {name}\n" for name in names)
        + "end_header\n"
    ).encode("ascii")
    temporary = output_path.with_name(output_path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(header)
        vertices.tofile(stream)
    os.replace(temporary, output_path)
    return output_path
