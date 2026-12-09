from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

from fdanyone.device import select_cuda_device
from fdanyone.motion.gvhmr import run_gvhmr
from fdanyone.video import load_canonical_working_clip

def main(request_path: str) -> None:
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    request = json.loads(Path(request_path).read_text())
    device, _ = select_cuda_device(request["device"])
    clip = load_canonical_working_clip(request["working_video"], request["clip_metadata"])
    common = {
        "clip": clip,
        "working_video": request["working_video"],
        "output_dir": request["output_dir"],
        "device": device,
    }
    result = run_gvhmr(gvhmr_root=request["gvhmr_root"], **common)
    result.save(request["result_dir"])

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m fdanyone.motion.worker REQUEST.json")
    try:
        main(sys.argv[1])
    except BaseException as exc:
        traceback.print_exc(file=sys.stdout)
        traceback.print_exc(file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        sys.exit(1)
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
