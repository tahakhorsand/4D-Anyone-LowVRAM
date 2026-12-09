from typing import Optional, Union

import torch

Device = Union[str, torch.device]

def make_device(device: Device) -> torch.device:

    device = torch.device(device) if isinstance(device, str) else device
    if device.type == "cuda" and device.index is None:

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    return device

def get_device(x, device: Optional[Device] = None) -> torch.device:

    if device is not None:
        return make_device(device)

    if torch.is_tensor(x):
        return x.device

    return torch.device("cpu")
