# 4D-Anyone-LowVRAM

**Run 4DAnyone multi-view human video generation and 4D Gaussian Splatting (4DGS) training on 8 GB VRAM GPUs** (with **24–32 GB System RAM**; **32 GB recommended**).

`4D-Anyone-LowVRAM` is a heavily engineered, portable Windows-ready fork of [ant-research/4DAnyone](https://github.com/ant-research/4DAnyone), built over a full month of intensive optimization, bug fixing, VRAM leak elimination, and UI expansion so creators with consumer 8 GB–16 GB GPUs can generate multi-view videos and train 4D Gaussian Splats locally without OOM crashes.

---

## Hardware & Model Profiles

| Profile | Required VRAM | System RAM | Target GPUs | Checkpoint |
| :--- | :--- | :--- | :--- | :--- |
| **BF16 (Original)** | 24 GB+ | 16–32 GB | RTX 3090 / 4090 / 5090 / A6000 | `model.safetensors` |
| **INT8 (Turbo)** | 16 GB | 24–32 GB | RTX 4060 Ti 16GB / 4080 / 5070 Ti | `model-turbo-int8.safetensors` |
| **NVFP4 (Turbo)** | **8 GB** | **24–32 GB** (32 GB rec.) | **RTX 50-series (Blackwell+)** | `model-turbo-nvfp4.safetensors` |
| **Q4_K_M (Turbo)** | **8 GB** | **24–32 GB** (32 GB rec.) | **RTX 40-series & older** | `model-turbo-q4_k_m.safetensors` |

---

## Fixed Bugs & Windows VRAM Leaks

The upstream repository was not tuned for Windows WDDM memory management or low-VRAM cards and frequently spiked to **24–30 GB VRAM**. This fork resolves:

- **Windows 24–30 GB VRAM Spikes:** Eliminated unchunked multi-view tensor allocations, added aggressive `gc.collect()` / `torch.cuda.empty_cache()` boundaries between motion recovery, segmentation, DiT inference, and VAE decoding.
- **BiRefNet Foreground OOM:** Fixed `FOREGROUND.batch_size` defaulting too high on large video clips by locking safe low-VRAM batching (`batch_size=1`), preventing sudden 8 GB+ spikes before DiT even starts.
- **Quantized Linear Indexing Bugs:** Fixed `NF4Linear` / `NVFP4Linear` `.int()` codebook indexing and dequantization paths for stable FP4/NF4/Q4_K_M inference.
- **Portable CUDA 12.8 Requirement:** Upstream 4DGS kernel compilation failed unless a full ~3.5 GB CUDA Toolkit was installed globally. This fork uses a self-contained **~100 MB portable CUDA 12.8** toolchain inside `python_runtime/cuda_12_8/`.
- **Process & Job Lifecycle Leaks:** Fixed lingering worker VRAM after `Stop Live`, project/shot switching, and `Resume` runs with changed model options.

---

## Speed & Memory Optimization Techniques

### Multi-View Video Generation
- **Block-by-Block CPU Offload (`BlockOffloader`):** Streams DiT transformer blocks between CPU RAM and GPU VRAM with asynchronous CUDA stream prefetching.
- **Cross-View CPU Offload:** Keeps multi-view activations and K/V tensors in system RAM so only one view executes on GPU at a time with 0% quality loss.
- **Token-Chunked FFN & View-by-View `patchify` / `head`:** Breaks peak activation memory during 5B DiT forward passes.
- **Tiled VAE Decoding (`32x20` / `16x10`):** Prevents VAE decode OOM on high-resolution frames.
- **Pre-Quantized Turbo-Fused Checkpoints (`INT8`, `NVFP4`, `Q4_K_M`):** Fuses `Wan22_TI2V_5B_Turbo_lora` ahead of time for fast 4-step generation under 8 GB VRAM.

### 4DGS Training
- **Tile Training & Spatial Chunking (`temporal_chunks.py`):** Trains Gaussian splats over spatial/temporal tiles with bounded peak VRAM.
- **RAM Pixel Cache:** Caches decoded training frames in system RAM instead of VRAM.
- **Pre-Compiled Portable 4DGS CUDA Kernels:** Zero-config kernel loading via `fdanyone_4dgs_kernels.pyd`.

---

## Exclusive UI & 4DGS Features (Not in Upstream)

Upstream 4DAnyone provides no Web UI for 4DGS training. `4D-Anyone-LowVRAM` includes a redesigned studio workspace:

- **Dedicated `4DGS Training` Tab:** Full interactive training directly inside the GUI.
- **Smart Presets:** One-click `Low VRAM (8GB)`, `Fast`, `Balanced`, and `HQ` profiles.
- **Tile Training, Focus / Refine & Turbo Training:** Faster convergence and sharper human detail on tight VRAM budgets.
- **3D Mask Box Controls:** Interactive spatial bounding box (`xmin..zmax`) to isolate the subject and suppress background floaters.
- **4DGS Live Viewport & Real-Time Metrics:** Live rendered preview, Loss/PSNR telemetry chart, and floating **Hardware Monitor** (VRAM, GPU Load, System RAM, CPU).
- **One-Click `.PLY` Export:** Export trained Gaussians directly from the UI.
- **Smart Missing-Model Prompt:** Selecting `INT8`, `NVFP4`, or `Q4_K_M` when the file is missing prompts you inline with a **Build Model Now** button.
- **Collapsible `Data` Panel & Drag-and-Drop `Source` Input.**

---

## Installation

### Recommended: AI Agent + Skill (Zero-Hassle Setup)

Give your AI coding agent the included skill file:
- [`.agents/skills/4danyone-lowvram/SKILL.md`](.agents/skills/4danyone-lowvram/SKILL.md)

Your agent will automatically read the exact portable architecture, set up `python_runtime/`, install the ~100 MB portable CUDA 12.8 toolchain, download models, detect your GPU VRAM and generation, and quantize the optimal checkpoint for your hardware.

### Alternative: One-Click Portable Installer Script (No AI Agent Needed)

1. Clone this repository:
   ```bash
   git clone https://github.com/tahakhorsand/4D-Anyone-LowVRAM.git
   cd 4D-Anyone-LowVRAM
   ```
2. Run **`install.bat`**:
   - Bootstraps standalone Python 3.11 inside `python_runtime/` (completely portable — nothing touches your global Python or system CUDA).
   - Installs PyTorch CUDA 12.8, dependencies, minimal portable CUDA 12.8 (~100 MB), `gsplat`, and 4DGS CUDA kernels.
   - At the end of environment setup, asks whether you want the script to download the heavy model files or download them manually.
   - If downloaded by the script, automatically detects your **GPU generation & VRAM** and lets you choose between **Original BF16 (24 GB+)**, **INT8 (16 GB)**, **NVFP4 (8 GB — RTX 50+)**, or **Q4_K_M (8 GB — RTX 40 & older)** and builds it immediately.
3. If you downloaded the base models manually later, run **`quantize_models.bat`** anytime to build `INT8`, `NVFP4`, or `Q4_K_M` checkpoints.
4. Launch the Web GUI:
   ```bat
   run_gui.bat
   ```
   Open `http://127.0.0.1:7861` in your browser.

---

## Credits & License

- Built on top of [ant-research/4DAnyone](https://github.com/ant-research/4DAnyone) — see [LICENSE](LICENSE) and [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).
- Integrates [GVHMR](https://github.com/zju3dv/GVHMR), [BiRefNet](https://github.com/ZhengPeng7/BiRefNet), [Wan2.2](https://github.com/Wan-Video/Wan2.2), [SMPL-X](https://smpl-x.is.tue.mpg.de/), and [gsplat](https://github.com/nerfstudio-project/gsplat).
