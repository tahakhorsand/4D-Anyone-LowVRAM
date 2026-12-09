from __future__ import annotations

import os
import signal
import sys

from fdanyone.attention import validate_attention_backend
from fdanyone.cli import check_arguments
from fdanyone.errors import ConfigurationError, FourDAnyoneError
from fdanyone.inputs import normalize_reference_paths, validate_input_files
from fdanyone.space.task import SpaceConfig, repository_path, resolve_task

def launch(
    video_path: str | None = None,
    output_dir: str | None = None,
    model_dir: str = "models",
    gvhmr_root: str = "third_party/GVHMR",
    cache_dir: str = ".cache/space",
    gpu_ids: list[int] | None = None,
    attention_backend: str = "auto",
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    reference_video_paths: list[str] | None = None,
) -> None:

    validate_attention_backend(attention_backend)
    if isinstance(server_port, bool) or not isinstance(server_port, int) or not 1 <= server_port <= 65535:
        raise ConfigurationError("server_port must be an integer from 1 to 65535.")
    video_path, output_dir = resolve_task(video_path, output_dir)
    references = normalize_reference_paths(reference_video_paths, base_dir=repository_path("."))
    if references:
        if video_path is None:
            raise ConfigurationError("Open saved tasks with --output_dir only; their references are saved already.")
        validate_input_files(video_path, references)
    config = SpaceConfig(
        output_dir=output_dir,
        cache_dir=repository_path(cache_dir).resolve(),
        model_dir=repository_path(model_dir).resolve(),
        gvhmr_root=repository_path(gvhmr_root).resolve(),
        gpu_ids=tuple(gpu_ids) if gpu_ids is not None else None,
        attention_backend=attention_backend,
        video_path=video_path,
        reference_video_paths=references,
    )
    _serve(config, server_name=server_name, server_port=server_port)

def _serve(config: SpaceConfig, *, server_name: str, server_port: int) -> None:
    cache_dir = config.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("GRADIO_TEMP_DIR", str(cache_dir / "gradio"))
    try:
        from fdanyone.space.server import create_app
        from fdanyone.web import serve
    except ImportError as exc:
        raise SystemExit(
            f"GUI dependency unavailable: {exc}. Install requirements.txt and requirements-gui.txt."
        ) from exc

    def shutdown(_signum, _frame):
        raise SystemExit(0)

    previous_sigterm = signal.signal(signal.SIGTERM, shutdown)
    try:
        print(f"Output Directory: {config.output_dir}", flush=True)
        app = create_app(config, server_name=server_name, server_port=server_port)
        serve(app, host=server_name, port=server_port, open_browser=os.environ.get("FDANYONE_OPEN_BROWSER", "1") != "0")
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)

def main() -> None:
    from fire import Fire

    try:
        args = sys.argv[1:]
        if any(arg in ("--help", "-h") for arg in args):
            args = ["--help"]
        else:
            check_arguments(launch, args)
        Fire(launch, command=args)
    except KeyboardInterrupt:
        pass
    except FourDAnyoneError as exc:
        message = " ".join(line.strip() for line in str(exc).splitlines())
        print(f"error: {message}", file=sys.stderr)
        raise SystemExit(1) from None

if __name__ == "__main__":
    main()
