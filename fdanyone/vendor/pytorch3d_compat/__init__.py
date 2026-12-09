from __future__ import annotations

import importlib
import importlib.util
import sys

def install_if_needed() -> bool:

    if importlib.util.find_spec("pytorch3d") is not None:
        return False

    root = sys.modules[__name__]
    transforms = importlib.import_module(f"{__name__}.transforms")
    ops = importlib.import_module(f"{__name__}.ops")
    knn = importlib.import_module(f"{__name__}.ops.knn")
    sys.modules.update(
        {
            "pytorch3d": root,
            "pytorch3d.transforms": transforms,
            "pytorch3d.ops": ops,
            "pytorch3d.ops.knn": knn,
        }
    )
    return True

__all__ = ["install_if_needed"]
