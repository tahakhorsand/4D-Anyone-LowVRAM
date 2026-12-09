from __future__ import annotations

import gc

import torch
from torch import nn
from torch.nn import functional as F

from fdanyone.errors import ConfigurationError

QUANTIZATION_MODES = ("none", "int8", "nvfp4", "nf4", "q4_k_m")

_NVFP4_LEVELS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_NF4_LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

def validate_quantization(mode: str) -> str:
    value = str(mode or "none").strip().lower()
    if value not in QUANTIZATION_MODES:
        raise ConfigurationError(f"Unsupported quantization mode {mode!r}; expected one of {QUANTIZATION_MODES}.")
    return value

class Int8Linear(nn.Module):
    def __init__(self, out_features: int, in_features: int, qweight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> Int8Linear:
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        qweight = (w / scale).round().clamp(-127, 127).to(torch.int8)
        bias = linear.bias.detach().to(torch.bfloat16) if linear.bias is not None else None
        return cls(linear.out_features, linear.in_features, qweight, scale.to(torch.float16), bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(dtype=x.dtype) * self.scale.to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

class NF4Linear(nn.Module):
    def __init__(
        self,
        out_features: int,
        in_features: int,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        bias: torch.Tensor | None,
    ):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.block_size = block_size
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        self.register_buffer("codebook", torch.tensor(_NF4_LEVELS, dtype=torch.float32), persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, block_size: int = 64) -> NF4Linear:
        flat = linear.weight.detach().float().reshape(-1)
        pad = (-flat.numel()) % block_size
        if pad:
            flat = F.pad(flat, (0, pad))
        blocks = flat.reshape(-1, block_size)
        absmax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        norm = blocks / absmax
        codebook = torch.tensor(_NF4_LEVELS, dtype=torch.float32, device=norm.device)
        indices = torch.empty(blocks.shape, dtype=torch.uint8, device=norm.device)
        chunk = 16384
        for start in range(0, blocks.shape[0], chunk):
            end = min(blocks.shape[0], start + chunk)
            dist = (norm[start:end].unsqueeze(-1) - codebook).abs()
            indices[start:end] = dist.argmin(dim=-1).to(torch.uint8)
        packed = (indices[:, 0::2] & 0x0F) | ((indices[:, 1::2] & 0x0F) << 4)
        bias = linear.bias.detach().to(torch.bfloat16) if linear.bias is not None else None
        return cls(linear.out_features, linear.in_features, packed.contiguous(), absmax.to(torch.float16), block_size, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = (self.qweight & 0x0F).int()
        high = ((self.qweight >> 4) & 0x0F).int()
        idx = torch.stack((low, high), dim=-1).reshape(self.qweight.shape[0], self.block_size)
        table = self.codebook.to(device=x.device, dtype=x.dtype)
        w = table[idx] * self.scale.to(dtype=x.dtype)
        w = w.reshape(-1)[: self.out_features * self.in_features].reshape(self.out_features, self.in_features)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

class Q4KMLinear(nn.Module):
    def __init__(
        self,
        out_features: int,
        in_features: int,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        mins: torch.Tensor,
        block_size: int,
        bias: torch.Tensor | None,
    ):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.block_size = block_size
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("mins", mins)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, block_size: int = 32) -> Q4KMLinear:
        flat = linear.weight.detach().float().reshape(-1)
        pad = (-flat.numel()) % block_size
        if pad:
            flat = F.pad(flat, (0, pad))
        blocks = flat.reshape(-1, block_size)
        w_min = blocks.amin(dim=1, keepdim=True)
        w_max = blocks.amax(dim=1, keepdim=True)
        scales = (w_max - w_min).clamp_min(1e-8) / 15.0
        q = ((blocks - w_min) / scales).round().clamp(0, 15).to(torch.uint8)
        packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)
        bias = linear.bias.detach().to(torch.bfloat16) if linear.bias is not None else None
        return cls(
            linear.out_features,
            linear.in_features,
            packed.contiguous(),
            scales.to(torch.float16),
            w_min.to(torch.float16),
            block_size,
            bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = self.qweight & 0x0F
        high = (self.qweight >> 4) & 0x0F
        q = torch.stack((low, high), dim=-1).reshape(self.qweight.shape[0], self.block_size).to(dtype=x.dtype)
        w = q * self.scales.to(dtype=x.dtype) + self.mins.to(dtype=x.dtype)
        w = w.reshape(-1)[: self.out_features * self.in_features].reshape(self.out_features, self.in_features)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

class NVFP4Linear(nn.Module):
    def __init__(
        self,
        out_features: int,
        in_features: int,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        bias: torch.Tensor | None,
    ):
        super().__init__()
        self.out_features = out_features
        self.in_features = in_features
        self.block_size = block_size
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        self.register_buffer("codebook", torch.tensor(_NVFP4_LEVELS, dtype=torch.float32), persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, block_size: int = 16) -> NVFP4Linear:
        flat = linear.weight.detach().float().reshape(-1)
        pad = (-flat.numel()) % block_size
        if pad:
            flat = F.pad(flat, (0, pad))
        blocks = flat.reshape(-1, block_size)
        scale = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 6.0
        norm = blocks / scale
        codebook = torch.tensor(_NVFP4_LEVELS, dtype=torch.float32, device=norm.device)
        indices = torch.empty(blocks.shape, dtype=torch.uint8, device=norm.device)
        chunk = 16384
        for start in range(0, blocks.shape[0], chunk):
            end = min(blocks.shape[0], start + chunk)
            dist = (norm[start:end].unsqueeze(-1) - codebook).abs()
            indices[start:end] = dist.argmin(dim=-1).to(torch.uint8)
        packed = (indices[:, 0::2] & 0x0F) | ((indices[:, 1::2] & 0x0F) << 4)
        bias = linear.bias.detach().to(torch.bfloat16) if linear.bias is not None else None
        return cls(linear.out_features, linear.in_features, packed.contiguous(), scale.to(torch.float16), block_size, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = (self.qweight & 0x0F).int()
        high = ((self.qweight >> 4) & 0x0F).int()
        idx = torch.stack((low, high), dim=-1).reshape(self.qweight.shape[0], self.block_size)
        table = self.codebook.to(device=x.device, dtype=x.dtype)
        w = table[idx] * self.scale.to(dtype=x.dtype)
        w = w.reshape(-1)[: self.out_features * self.in_features].reshape(self.out_features, self.in_features)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

def quantize_module(module: nn.Module, mode: str) -> nn.Module:
    mode = validate_quantization(mode)
    if mode == "none":
        return module
    factory = {
        "int8": Int8Linear.from_linear,
        "nvfp4": NVFP4Linear.from_linear,
        "nf4": NF4Linear.from_linear,
        "q4_k_m": Q4KMLinear.from_linear,
    }[mode]
    targets = getattr(module, "blocks", module)
    for parent in targets.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, factory(child))
                del child
    gc.collect()
    return module

def prepare_quantized_module(module: nn.Module, mode: str, state_dict: dict[str, torch.Tensor]) -> nn.Module:
    mode = validate_quantization(mode)
    if mode == "none":
        return module
    targets = getattr(module, "blocks", module)
    prefix_root = "blocks." if hasattr(module, "blocks") else ""

    def _walk(mod: nn.Module, prefix: str) -> None:
        for name, child in list(mod.named_children()):
            full = f"{prefix}{name}"
            if isinstance(child, nn.Linear) and f"{full}.qweight" in state_dict:
                qw = state_dict[f"{full}.qweight"]
                bias = state_dict.get(f"{full}.bias")
                b_empty = torch.empty_like(bias, device="meta") if bias is not None else None
                if mode == "int8":
                    rep = Int8Linear(
                        child.out_features,
                        child.in_features,
                        torch.empty_like(qw, device="meta"),
                        torch.empty_like(state_dict[f"{full}.scale"], device="meta"),
                        b_empty,
                    )
                elif mode == "nvfp4":
                    rep = NVFP4Linear(
                        child.out_features,
                        child.in_features,
                        torch.empty_like(qw, device="meta"),
                        torch.empty_like(state_dict[f"{full}.scale"], device="meta"),
                        16,
                        b_empty,
                    )
                    rep.codebook = torch.tensor(_NVFP4_LEVELS, dtype=torch.float32, device="cpu")
                elif mode == "nf4":
                    rep = NF4Linear(
                        child.out_features,
                        child.in_features,
                        torch.empty_like(qw, device="meta"),
                        torch.empty_like(state_dict[f"{full}.scale"], device="meta"),
                        64,
                        b_empty,
                    )
                    rep.codebook = torch.tensor(_NF4_LEVELS, dtype=torch.float32, device="cpu")
                else:
                    rep = Q4KMLinear(
                        child.out_features,
                        child.in_features,
                        torch.empty_like(qw, device="meta"),
                        torch.empty_like(state_dict[f"{full}.scales"], device="meta"),
                        torch.empty_like(state_dict[f"{full}.mins"], device="meta"),
                        32,
                        b_empty,
                    )
                setattr(mod, name, rep)
            else:
                _walk(child, f"{full}.")

    _walk(targets, prefix_root)
    return module
