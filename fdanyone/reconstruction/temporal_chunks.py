from fractions import Fraction
from pathlib import Path

import torch

from .checkpoint import load_render_model, save_render_model
from .gaussian import Gaussians

def plan_temporal_chunks(num_frames: int, chunk_frames: int = 30, overlap_frames: int = 6) -> list[dict]:
    total = max(1, int(num_frames))
    size = max(1, int(chunk_frames))
    overlap = max(0, int(overlap_frames))
    chunks = []
    idx = 0
    for start in range(0, total, size):
        end = min(total, start + size)
        pad_start = max(0, start - overlap)
        pad_end = min(total, end + overlap)
        chunks.append(
            {
                "index": idx,
                "core_start": start,
                "core_end": end,
                "pad_start": pad_start,
                "pad_end": pad_end,
            }
        )
        idx += 1
    return chunks

def merge_temporal_checkpoints(chunk_npz_paths, chunk_plans, fps, output_npz_path):
    rate = float(Fraction(str(fps)))
    merged_tensors = {name: [] for name in Gaussians.names}
    base_meta = None
    max_degree = 0
    total_steps = 0
    max_sh_cols = 0
    loaded = []
    for path, plan in zip(chunk_npz_paths, chunk_plans, strict=True):
        meta, model = load_render_model(Path(path), device="cpu")
        if base_meta is None:
            base_meta = meta
        max_degree = max(max_degree, int(meta["degree"]))
        total_steps += int(meta["step"])
        max_sh_cols = max(max_sh_cols, int(model.sh.shape[1]))
        is_first = plan["index"] == 0
        is_last = plan["index"] == len(chunk_plans) - 1
        t_lo = float("-inf") if is_first else (float(plan["core_start"]) - 0.5) / rate
        t_hi = float("inf") if is_last else (float(plan["core_end"]) - 0.5) / rate
        times = model.time[:, 0]
        keep = (times >= t_lo) & (times < t_hi)
        if not keep.any():
            keep = torch.ones(len(model), dtype=torch.bool)
        loaded.append((model, keep))
    for model, keep in loaded:
        tensors = model.tensors()
        for name in Gaussians.names:
            part = tensors[name][keep].detach().cpu()
            if name == "sh" and part.shape[1] < max_sh_cols:
                pad = torch.zeros((part.shape[0], max_sh_cols - part.shape[1], 3), dtype=part.dtype)
                part = torch.cat((part, pad), dim=1)
            merged_tensors[name].append(part)
    combined = {name: torch.cat(parts, dim=0) for name, parts in merged_tensors.items()}
    payload = {
        "step": total_steps,
        "degree": max_degree,
        "cameras": base_meta["cameras"],
        "times": base_meta["times"],
        "fps": base_meta["fps"],
        "config": base_meta["config"],
        "model": combined,
    }
    output_npz_path = Path(output_npz_path)
    save_render_model(output_npz_path, payload, compress=True)
    return output_npz_path
