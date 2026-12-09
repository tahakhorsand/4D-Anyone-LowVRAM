from __future__ import annotations

import torch
from torch import nn

class BlockOffloader:
    def __init__(self, model: nn.Module, device: str | torch.device) -> None:
        self.model = model
        self.device = torch.device(device)
        self.blocks = list(model.blocks)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.copy_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self.cpu_state: list[list[tuple[nn.Module, str, bool, torch.Tensor]]] = []
        self._prepare()

    def _pin(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "cpu":
            tensor = tensor.detach().to("cpu")
        if self.is_cuda and not tensor.is_pinned():
            try:
                tensor = tensor.pin_memory()
            except RuntimeError:
                pass
        return tensor

    def _prepare(self) -> None:
        for name, child in self.model.named_children():
            if name != "blocks":
                child.to(self.device)
        for block in self.blocks:
            entries: list[tuple[nn.Module, str, bool, torch.Tensor]] = []
            for mod in block.modules():
                for pname, param in list(mod._parameters.items()):
                    if param is not None:
                        pinned = self._pin(param.data)
                        param.data = pinned
                        entries.append((mod, pname, True, pinned))
                for bname, buf in list(mod._buffers.items()):
                    if buf is not None:
                        pinned = self._pin(buf.data)
                        buf.data = pinned
                        entries.append((mod, bname, False, pinned))
            self.cpu_state.append(entries)

    def _move_block_to_device(self, idx: int) -> list[torch.Tensor]:
        gpu_tensors: list[torch.Tensor] = []
        entries = self.cpu_state[idx]
        if self.is_cuda and self.copy_stream is not None:
            with torch.cuda.stream(self.copy_stream):
                for mod, attr, is_param, cpu_t in entries:
                    gpu_t = cpu_t.to(self.device, non_blocking=True)
                    if is_param:
                        mod._parameters[attr].data = gpu_t
                    else:
                        mod._buffers[attr].data = gpu_t
                    gpu_tensors.append(gpu_t)
        else:
            for mod, attr, is_param, cpu_t in entries:
                gpu_t = cpu_t.to(self.device)
                if is_param:
                    mod._parameters[attr].data = gpu_t
                else:
                    mod._buffers[attr].data = gpu_t
                gpu_tensors.append(gpu_t)
        return gpu_tensors

    def _release_block(self, idx: int, gpu_tensors: list[torch.Tensor]) -> None:
        for mod, attr, is_param, cpu_t in self.cpu_state[idx]:
            if is_param:
                mod._parameters[attr].data = cpu_t
            else:
                mod._buffers[attr].data = cpu_t
        gpu_tensors.clear()

    def run_blocks(self, x, context, time_modulation, spatial_freqs, multiview_freqs, shape):
        if not self.blocks:
            return x
        compute_stream = torch.cuda.current_stream(self.device) if self.is_cuda else None
        current_gpu = self._move_block_to_device(0)
        current_event = self.copy_stream.record_event() if self.is_cuda and self.copy_stream is not None else None
        prev_gpu = None
        prev_compute_event = None
        for idx, block in enumerate(self.blocks):
            if self.is_cuda and current_event is not None and compute_stream is not None:
                compute_stream.wait_event(current_event)
            if self.is_cuda and prev_compute_event is not None:
                prev_compute_event.synchronize()
            if prev_gpu is not None:
                prev_gpu.clear()
                prev_gpu = None
            next_gpu = None
            next_event = None
            if idx + 1 < len(self.blocks):
                next_gpu = self._move_block_to_device(idx + 1)
                if self.is_cuda and self.copy_stream is not None:
                    next_event = self.copy_stream.record_event()
            x = block(x, context, time_modulation, spatial_freqs, multiview_freqs, shape)
            if self.is_cuda and compute_stream is not None:
                prev_compute_event = compute_stream.record_event()
                prev_gpu = current_gpu
                for mod, attr, is_param, cpu_t in self.cpu_state[idx]:
                    if is_param:
                        mod._parameters[attr].data = cpu_t
                    else:
                        mod._buffers[attr].data = cpu_t
            else:
                self._release_block(idx, current_gpu)
            current_gpu = next_gpu
            current_event = next_event
            if self.is_cuda and (idx + 1) % 8 == 0 and torch.cuda.memory_reserved(self.device) > int(3.5 * 1024**3):
                if prev_compute_event is not None:
                    prev_compute_event.synchronize()
                if prev_gpu is not None:
                    prev_gpu.clear()
                    prev_gpu = None
                torch.cuda.empty_cache()
        if self.is_cuda and prev_compute_event is not None:
            prev_compute_event.synchronize()
        if prev_gpu is not None:
            prev_gpu.clear()
        return x

def enable_block_offload(model: nn.Module, device: str | torch.device) -> BlockOffloader:
    offloader = BlockOffloader(model, device)
    model._block_offloader = offloader
    return offloader
