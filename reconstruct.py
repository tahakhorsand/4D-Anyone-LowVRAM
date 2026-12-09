import inspect
import sys

from fire import Fire

from fdanyone.cli import check_arguments
from fdanyone.errors import ConfigurationError
from fdanyone.reconstruction.settings import DEFAULTS
from fdanyone.reconstruction.viewer.shared import view

def reconstruct(data_dir, output_dir, *, resume=True, model_dir=None, masks=None, device="cuda", **training):

    if type(resume) is not bool:
        raise ValueError("resume must be True or False")
    if unknown := training.keys() - DEFAULTS.keys():
        raise TypeError(f"Unknown training options: {sorted(unknown)}")
    from fdanyone.reconstruction.pipeline import run

    return run(str(data_dir), str(output_dir), training, resume=resume, model_dir=model_dir, masks=masks, device=device)

_signature = inspect.signature(reconstruct)
reconstruct.__signature__ = _signature.replace(
    parameters=[
        *(p for p in _signature.parameters.values() if p.kind != p.VAR_KEYWORD),
        *(inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=value) for name, value in DEFAULTS.items()),
    ]
)

def render(model, output, *, trajectory="orbit360", time=None, anchor=0, background="black", fps=None, device="cuda"):

    from fdanyone.reconstruction.render import render_video

    render_video(str(model), str(output), trajectory, device, time, anchor, background=background, fps=fps)

def main():
    commands = {"render": render, "view": view}
    args = sys.argv[1:]
    function = commands[args.pop(0)] if args and args[0] in commands else reconstruct
    if any(arg in ("--help", "-h") for arg in args):
        args = ["--help"]
    else:
        if any(arg in ("-", "--") for arg in args):
            raise SystemExit("Command chaining is not supported. See --help.")
        check_arguments(function, args)
    Fire(
        function, command=args, name="reconstruct.py" + (" " + function.__name__ if function is not reconstruct else "")
    )

if __name__ == "__main__":
    try:
        main()
    except ConfigurationError as exc:
        raise SystemExit(f"error: {exc}") from None
