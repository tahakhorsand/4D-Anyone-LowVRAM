---
name: 4danyone-lowvram
description: Complete installation, architecture, quantization, inference, and 4DGS training guide for 4D-Anyone-LowVRAM (8GB VRAM + 24-32GB RAM portable Windows edition).
---

# 4D-Anyone-LowVRAM Agent Skill

Use this skill when installing, configuring, quantizing, running, or troubleshooting **4D-Anyone-LowVRAM** on Windows (especially 8 GB VRAM GPUs with 24–32 GB system RAM, 32 GB recommended).

## 1. Hardware & Model Profiles

| Profile | Target VRAM | GPU Generation | Checkpoint Filename (`models/4danyone/`) |
| :--- | :--- | :--- | :--- |
| **BF16 (Original)** | 24 GB+ | Any CUDA GPU | `model.safetensors` |
| **INT8 (Turbo)** | 16 GB | Any CUDA GPU | `model-turbo-int8.safetensors` |
| **NVFP4 (Turbo)** | **8 GB** | **NVIDIA RTX 50-series (Blackwell, SM >= 10.0)** | `model-turbo-nvfp4.safetensors` |
| **Q4_K_M (Turbo)** | **8 GB** | **NVIDIA RTX 40-series and older (SM < 10.0)** | `model-turbo-q4_k_m.safetensors` |

System RAM requirement for 8 GB VRAM mode: **24–32 GB RAM** (**32 GB recommended**) for `BlockOffloader`, `Cross-View CPU`, and 4DGS `RAM Pixel Cache`.

## 2. Project Layout (100% Portable)

- `install.bat` + `scripts/install_portable.py` — Bootstraps standalone Python 3.11 into `python_runtime/`, installs PyTorch 2.7.0+cu128, GUI/4DGS requirements, minimal portable CUDA 12.8 (`python_runtime/cuda_12_8/`, ~100 MB), compiles `gsplat` and `fdanyone_4dgs_kernels.pyd`, optionally downloads heavy models, detects GPU VRAM/generation, and quantizes models.
- `quantize_models.bat` + `scripts/quantize_model.py` — Standalone interactive or CLI (`--mode int8|nvfp4|q4_k_m|nf4|all`) quantizer.
- `run_gui.bat` / `app.py` — Launches the 4DAnyone Space Web GUI on `http://127.0.0.1:7861`.
- `inference.py` & `reconstruct.py` — CLI entrypoints for multi-view generation and 4DGS training.
- `fdanyone/` — Core library:
  - `model/offload.py` — `BlockOffloader` (block-by-block CPU-GPU streaming with CUDA stream prefetch).
  - `model/quantize.py` — `Int8Linear`, `NVFP4Linear`, `Q4KMLinear`, `NF4Linear`.
  - `vendor/diffsynth/models/wan_video_dit.py` — Token-chunked FFN and view-by-view `patchify` / `head`.
  - `foreground.py` — BiRefNet segmentation locked to `batch_size=1` for low-VRAM safety.
  - `reconstruction/` — 4DGS training pipeline, `Tile Training`, `Focus / Refine`, `Mask Box`, `Turbo Training`, `temporal_chunks.py`, `viewer/`.
  - `space/` — Gradio 6.20 Web GUI (`ui.py`, `form.py`, `jobs.py`, `system_monitor.py`, `assets/`).
- `third_party/GVHMR` — Motion recovery submodule.
- `python_runtime/` — Self-contained Python + CUDA 12.8 runtime (ignored by git).
- `models/` — Model weights (`4danyone/`, `gvhmr/`, `birefnet/`, `body_models/smplx/`, `perceptual/`).
- `.cache/` — Local HuggingFace, Torch, and Pip caches (kept inside the repo folder).

## 3. Automated Agent Installation Procedure

When a user asks you to install **4D-Anyone-LowVRAM**, execute these steps from the repository root:

1. **Bootstrap & Install Environment (Non-Interactive):**
   - Run `install.bat --non-interactive` (or `install.bat --non-interactive --download-models` if the user wants automatic model download).
   - Never require a system-wide 3.5 GB CUDA Toolkit install; `scripts/install_portable.py` installs minimal CUDA 12.8 (~100 MB) directly into `python_runtime/cuda_12_8/`.
   - Ensure `python_runtime/python.exe` is used for all subsequent commands.
2. **Download Heavy Models (if not already present):**
   - Run `python_runtime\python.exe scripts\download_model.py`
   - Run `python_runtime\python.exe scripts\download_example.py`
   - Run `python_runtime\python.exe scripts\download_smplx.py` (inform the user if SMPL-X requires manual placement in `models/body_models/smplx/SMPLX_NEUTRAL.npz`).
3. **Detect GPU & Quantize for User Hardware:**
   - Query GPU name, compute capability (`major`), and VRAM via `torch.cuda.get_device_properties(0)`.
   - Choose mode:
     - `VRAM >= 22 GB`: skip quantization (use BF16).
     - `12 GB <= VRAM < 22 GB`: `python_runtime\python.exe scripts\quantize_model.py --mode int8`
     - `VRAM < 12 GB` and `major >= 10` (RTX 50+): `python_runtime\python.exe scripts\quantize_model.py --mode nvfp4`
     - `VRAM < 12 GB` and `major < 10` (RTX 40 and older): `python_runtime\python.exe scripts\quantize_model.py --mode q4_k_m`
4. **Verify Installation:**
   - Run `python_runtime\python.exe tests\test_advanced_tiling.py`
   - Run `python_runtime\python.exe tests\test_maturity_upgrades.py`
   - Launch GUI with `run_gui.bat` (`http://127.0.0.1:7861`).

## 4. Key Runtime & UI Behaviors

- **8 GB VRAM Settings:** Enable `CPU Offload (8GB)`, `Tiled VAE`, and select `NVFP4 (Turbo)` (RTX 50+) or `Q4_K_M (Turbo)` (RTX 40 and older). Enable `Cross-View CPU` if running high frame counts or tight VRAM headroom.
- **Missing Quantized Model in UI:** Selecting a quantized mode whose `.safetensors` file is missing displays an inline prompt in the UI offering a 1-click **Build Model Now** button backed by `scripts/quantize_model.py`.
- **4DGS Training UI:** Includes presets (`Low VRAM 8GB`, `Fast`, `Balanced`, `HQ`), `Tile Training`, `Focus / Refine`, `Mask Box`, `Turbo Training`, `4DGS Live Viewport`, live Loss/PSNR chart, and `.PLY` export.

## 5. Troubleshooting

- **`nvcc` or `gsplat` build error on Windows:** Ensure `CUDA_HOME` and `CUDA_PATH` point to `python_runtime\cuda_12_8` and `fdanyone/reconstruction/kernels.py` finds `python_runtime\cuda_12_8\bin`.
- **BiRefNet OOM on 8 GB:** Confirm `FOREGROUND.batch_size` is `1` in `fdanyone/config.py`.
- **Out of System RAM:** Close background browsers/apps or ensure at least 24 GB RAM + Windows pagefile (32 GB RAM recommended).
