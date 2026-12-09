from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "python_runtime"
CUDA_PORTABLE = RUNTIME / "cuda_12_8"


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> int:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=merged_env)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def pip_install(args: list[str], env: dict[str, str] | None = None) -> None:
    run_cmd([sys.executable, "-m", "pip", "install", "--no-warn-script-location", *args], env=env)


def install_requirements_filtered(req_file: Path, skip_prefixes: tuple[str, ...]) -> None:
    if not req_file.is_file():
        return
    pkgs: list[str] = []
    for raw in req_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        if any(low.startswith(p) for p in skip_prefixes):
            continue
        pkgs.append(line)
    if pkgs:
        pip_install(pkgs)


def setup_portable_cuda_128() -> dict[str, str]:
    nvcc = CUDA_PORTABLE / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
    if not nvcc.is_file():
        print("[3/5] Installing minimal portable CUDA 12.8 toolchain (~100 MB) into python_runtime/cuda_12_8...")
        wheel_dir = ROOT / ".cache" / "cuda_wheels"
        wheel_dir.mkdir(parents=True, exist_ok=True)
        pip_install([
            "nvidia-cuda-nvcc-cu12==12.8.*",
            "nvidia-cuda-runtime-cu12==12.8.*",
            "nvidia-cublas-cu12==12.8.*",
            "--target",
            str(CUDA_PORTABLE / "_site"),
            "--upgrade",
        ])
        site_nvidia = CUDA_PORTABLE / "_site" / "nvidia"
        if site_nvidia.is_dir():
            for sub in ("cuda_nvcc", "cuda_runtime", "cublas"):
                src = site_nvidia / sub
                if not src.is_dir():
                    continue
                for folder in ("bin", "include", "lib", "nvvm"):
                    s_dir = src / folder
                    if s_dir.is_dir():
                        d_dir = CUDA_PORTABLE / folder
                        shutil.copytree(s_dir, d_dir, dirs_exist_ok=True)
        shutil.rmtree(CUDA_PORTABLE / "_site", ignore_errors=True)
    env = {
        "CUDA_HOME": str(CUDA_PORTABLE),
        "CUDA_PATH": str(CUDA_PORTABLE),
        "PATH": f"{CUDA_PORTABLE / 'bin'}{os.pathsep}{RUNTIME / 'Scripts'}{os.pathsep}{os.environ.get('PATH', '')}",
    }
    return env


def detect_gpu_profile() -> tuple[str, float, int]:
    try:
        import torch

        if not torch.cuda.is_available():
            return ("CPU (No CUDA GPU detected)", 0.0, 0)
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        return (props.name, vram_gb, props.major)
    except Exception:
        return ("Unknown GPU", 0.0, 0)


def recommend_model(name: str, vram_gb: float, major: int) -> tuple[str, str]:
    if vram_gb >= 22.0:
        return ("none", "Original BF16 (24GB+ VRAM)")
    if vram_gb >= 12.0:
        return ("int8", "INT8 Turbo (16GB VRAM)")
    is_blackwell = major >= 10 or "rtx 50" in name.lower() or "blackwell" in name.lower()
    if is_blackwell:
        return ("nvfp4", "NVFP4 Turbo (8GB VRAM, RTX 50-series / Blackwell+)")
    return ("q4_k_m", "Q4_K_M Turbo (8GB VRAM, RTX 40-series and older)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Portable installer for 4D-Anyone-LowVRAM")
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument("--download-models", action="store_true")
    args = parser.parse_args()

    print("[1/5] Preparing packaging tools and submodules...")
    pip_install(["--upgrade", "pip", "setuptools", "wheel", "packaging", "ninja"])
    if (ROOT / ".git").exists():
        run_cmd(["git", "submodule", "update", "--init", "third_party/GVHMR"], check=False)

    print("[2/5] Installing PyTorch CUDA 12.8 and core dependencies...")
    pip_install([
        "torch==2.7.0",
        "torchvision==0.22.0",
        "--index-url",
        "https://download.pytorch.org/whl/cu128",
    ])
    install_requirements_filtered(ROOT / "requirements.txt", ("torch", "torchvision"))
    install_requirements_filtered(ROOT / "requirements-gui.txt", ())

    cuda_env = setup_portable_cuda_128()
    print("[4/5] Installing 4DGS dependencies and building gsplat / 4DGS CUDA kernels...")
    install_requirements_filtered(ROOT / "requirements-4dgs.txt", ("gsplat",))
    run_cmd([
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-build-isolation",
        "gsplat @ git+https://github.com/nerfstudio-project/gsplat.git@937e29912570c372bed6747a5c9bf85fed877bae",
    ], env=cuda_env, check=False)

    run_cmd([
        sys.executable,
        "-c",
        "from fdanyone.reconstruction.kernels import extension; extension()",
    ], env=cuda_env, check=False)

    print("")
    print("[5/5] Environment installation complete! Now it is time for the heavy model files.")
    if args.non_interactive:
        do_download = args.download_models
    else:
        print("  [1] Download heavy models automatically via script (Recommended)")
        print("  [2] I will download the models manually (finish installation here)")
        choice = input("Select option (1/2): ").strip()
        do_download = choice == "1"

    if not do_download:
        print("")
        print("Setup finished! Place downloaded models inside models/4danyone/, models/gvhmr/, models/birefnet/, and models/body_models/smplx/.")
        print("Whenever you are ready to build quantized 8GB/16GB checkpoints, run quantize_models.bat.")
        return

    run_cmd([sys.executable, str(ROOT / "scripts" / "download_model.py")])
    run_cmd([sys.executable, str(ROOT / "scripts" / "download_example.py")], check=False)
    print("Note: SMPL-X requires manual download/registration if not already cached. Running download_smplx.py...")
    run_cmd([sys.executable, str(ROOT / "scripts" / "download_smplx.py")], check=False)

    gpu_name, vram_gb, major = detect_gpu_profile()
    rec_mode, rec_label = recommend_model(gpu_name, vram_gb, major)
    print("")
    print(f"Detected GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB")
    print(f"Recommended Model Profile: {rec_label}")
    print("")
    print("Choose which model format to prepare for generation:")
    print("  [1] Original BF16 (24GB+ VRAM)")
    print("  [2] INT8 Turbo   (16GB VRAM)")
    print("  [3] NVFP4 Turbo  (8GB VRAM - RTX 50-series / Blackwell+)")
    print("  [4] Q4_K_M Turbo (8GB VRAM - RTX 40-series and older)")
    print("  [5] Skip quantization for now")
    q_choice = input("Select option (1-5): ").strip()
    mode_map = {"2": "int8", "3": "nvfp4", "4": "q4_k_m"}
    if q_choice in mode_map:
        run_cmd([sys.executable, str(ROOT / "scripts" / "quantize_model.py"), "--mode", mode_map[q_choice]])
    elif q_choice == "1":
        print("Using Original BF16 checkpoint without quantization.")
    else:
        print("Skipped quantization. You can run quantize_models.bat anytime.")


if __name__ == "__main__":
    main()
