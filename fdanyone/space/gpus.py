from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

def _nvidia_smi_fast_path() -> list[str] | None:

    cuda_order = os.environ.get("CUDA_DEVICE_ORDER", "").strip().upper()
    if cuda_order and cuda_order != "PCI_BUS_ID":

        return None
    nvidia_visible = os.environ.get("NVIDIA_VISIBLE_DEVICES")
    if nvidia_visible is not None and nvidia_visible.strip().lower() != "all":
        if nvidia_visible.strip().lower() in {"", "-1", "none", "void"}:
            return []
        return None

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected_indices: list[int] | None = None
    if visible is not None:
        tokens = [token.strip() for token in visible.split(",") if token.strip()]
        if not tokens or any(token.lower() in {"-1", "none", "void"} for token in tokens):
            return []
        if not all(token.isdigit() for token in tokens):

            return None
        selected_indices = [int(token) for token in tokens]

    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    names = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not names:
        return None
    if selected_indices is not None:
        if len(names) > 1 and not cuda_order:

            return None
        return [names[i] for i in selected_indices if i < len(names)]
    if len(names) > 1 and not cuda_order:
        return None
    return names

def available_gpus() -> list[str]:

    try:
        fast = _nvidia_smi_fast_path()
        if fast is not None:
            return fast
    except Exception:
        pass

    try:
        result = subprocess.run(
            [sys.executable, "-m", "fdanyone.space.gpus"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        return json.loads(result.stdout)
    except Exception:
        return []

def main() -> None:
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        names = []
    else:
        names = (
            [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        )
    print(json.dumps(names))

if __name__ == "__main__":
    main()
