from __future__ import annotations

import sys

from fdanyone.attention import validate_attention_backend
from fdanyone.device import configure_inference_cuda_allocator, has_low_memory_gpu
from fdanyone.errors import FourDAnyoneError

def inference(
    video_path: str,
    output_dir: str | None = None,
    views_per_layer: int = 24,
    layer_pitches: list[int] = [15],
    start_yaw: int = 0,
    yaw_span: int = 360,
    enable_rcp: bool = True,
    enable_tcr: bool = True,
    enable_turbo: bool = True,
    model_dir: str = "models",
    checkpoint_path: str | None = None,
    mhr70_regressor_path: str | None = None,
    gvhmr_root: str = "third_party/GVHMR",
    gpu_ids: list[int] | None = None,
    attention_backend: str = "auto",
    target_fps: str | int | float = "auto",
    start_time: float = 0.0,
    seed: int = 42,
    reference_video_paths: list[str] | None = None,
    layer_configs: list[dict] | None = None,
    quantization: str = "none",
    tiled_vae: bool = True,
    cpu_offload: bool = False,
    cross_view_offload: bool = False,
) -> dict:

    validate_attention_backend(attention_backend)
    low_memory = has_low_memory_gpu(gpu_ids)
    configure_inference_cuda_allocator(use_expandable_segments=low_memory)
    if attention_backend == "auto" and low_memory:
        attention_backend = "sdpa"

    from fdanyone.pipeline import run_pipeline

    return run_pipeline(
        video_path=video_path,
        reference_video_paths=reference_video_paths,
        layer_configs=layer_configs,
        output_dir=output_dir,
        views_per_layer=views_per_layer,
        layer_pitches=layer_pitches,
        start_yaw=start_yaw,
        yaw_span=yaw_span,
        enable_rcp=enable_rcp,
        enable_tcr=enable_tcr,
        enable_turbo=enable_turbo,
        model_dir=model_dir,
        checkpoint_path=checkpoint_path,
        mhr70_regressor_path=mhr70_regressor_path,
        gvhmr_root=gvhmr_root,
        gpu_ids=gpu_ids,
        attention_backend=attention_backend,
        target_fps=target_fps,
        start_time=start_time,
        seed=seed,
        quantization=quantization,
        tiled_vae=tiled_vae,
        cpu_offload=cpu_offload,
        cross_view_offload=cross_view_offload,
    )

def main() -> None:

    configure_inference_cuda_allocator()
    from fire import Fire

    try:
        Fire(inference)
    except FourDAnyoneError as exc:
        message = " ".join(line.strip() for line in str(exc).splitlines())
        print(f"error: {message}", file=sys.stderr)
        raise SystemExit(1) from None

if __name__ == "__main__":
    main()
