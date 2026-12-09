from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fdanyone.assets import CHECKPOINT, PREQUANTIZED_CHECKPOINTS, TURBO_LORA_SHA256, resolve_turbo_lora
from fdanyone.model.loader import POSE_ENCODER_PREFIX, _load_dit
from fdanyone.model.quantize import Int8Linear, NF4Linear, NVFP4Linear, Q4KMLinear
from fdanyone.model.turbo_lora import fuse_turbo_lora

def _load_pose_encoder_raw(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith(POSE_ENCODER_PREFIX):
                tensors[key] = f.get_tensor(key)
    return tensors

def _export_mode(
    dit: nn.Module,
    pose_tensors: dict[str, torch.Tensor],
    mode: str,
    out_path: Path,
    device: str,
) -> None:
    factory = {
        "int8": Int8Linear.from_linear,
        "nvfp4": NVFP4Linear.from_linear,
        "nf4": NF4Linear.from_linear,
        "q4_k_m": Q4KMLinear.from_linear,
    }[mode]
    out_tensors: dict[str, torch.Tensor] = {k: v.contiguous() for k, v in pose_tensors.items()}
    for name, child in dit.named_children():
        if name == "blocks":
            continue
        for k, v in child.state_dict().items():
            out_tensors[f"{name}.{k}"] = v.detach().to("cpu").contiguous()

    for b_idx, block in enumerate(dit.blocks):
        linear_prefixes: set[str] = set()
        for mname, mod in block.named_modules():
            if isinstance(mod, nn.Linear):
                linear_prefixes.add(mname)
                tmp_lin = nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None, device="cpu", dtype=torch.float32)
                tmp_lin.weight.data.copy_(mod.weight.data.float())
                if mod.bias is not None:
                    tmp_lin.bias.data.copy_(mod.bias.data.float())
                if device.startswith("cuda") and torch.cuda.is_available():
                    tmp_lin = tmp_lin.to(device)
                qmod = factory(tmp_lin)
                for qk, qv in qmod.state_dict().items():
                    if qk == "codebook":
                        continue
                    out_tensors[f"blocks.{b_idx}.{mname}.{qk}"] = qv.detach().to("cpu").contiguous()
                del tmp_lin, qmod
        for pname, param in block.named_parameters():
            parent = pname.rsplit(".", 1)[0] if "." in pname else ""
            if parent in linear_prefixes:
                continue
            out_tensors[f"blocks.{b_idx}.{pname}"] = param.detach().to("cpu").contiguous()
        for bname, buf in block.named_buffers():
            parent = bname.rsplit(".", 1)[0] if "." in bname else ""
            if parent in linear_prefixes:
                continue
            out_tensors[f"blocks.{b_idx}.{bname}"] = buf.detach().to("cpu").contiguous()

    metadata = {
        "4danyone.quantization": mode,
        "4danyone.turbo_lora_fused": "true",
        "4danyone.turbo_lora_sha256": TURBO_LORA_SHA256,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    save_file(out_tensors, str(tmp_path), metadata=metadata)
    os.replace(tmp_path, out_path)
    del out_tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize 4DAnyone Turbo checkpoint")
    parser.add_argument(
        "--mode",
        nargs="+",
        default=["all"],
        choices=["int8", "nvfp4", "q4_k_m", "nf4", "all"],
        help="Quantization format(s) to build",
    )
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()

    modes = ["int8", "q4_k_m", "nvfp4"] if "all" in args.mode else list(dict.fromkeys(args.mode))
    model_dir = args.model_dir
    base_path = model_dir / CHECKPOINT
    if not base_path.is_file():
        print(f"error: Base checkpoint not found at {base_path}", file=sys.stderr)
        raise SystemExit(1)

    turbo_path = resolve_turbo_lora(model_dir)
    pose_tensors = _load_pose_encoder_raw(base_path)
    dit, _ = _load_dit(base_path, "sdpa")
    dit.to(dtype=torch.bfloat16)
    fuse_turbo_lora(dit, turbo_path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    for mode in modes:
        out_path = model_dir / PREQUANTIZED_CHECKPOINTS[mode]
        print(f"Converting {mode} -> {out_path} ...", flush=True)
        _export_mode(dit, pose_tensors, mode, out_path, device)
        size_gb = out_path.stat().st_size / (1024**3)
        print(f"Done {mode}: {size_gb:.2f} GB", flush=True)

if __name__ == "__main__":
    main()
