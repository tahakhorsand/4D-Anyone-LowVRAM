from __future__ import annotations

import html

import gradio as gr

from fdanyone.assets import PREQUANTIZED_CHECKPOINTS, resolve_prequantized_checkpoint
from fdanyone.device import has_8gb_gpu, validate_gpu_ids
from fdanyone.inputs import normalize_reference_paths, validate_input_files
from fdanyone.space.controls import (
    MAX_LAYERS,
    PITCH_PRESETS,
    PITCHES_HTML,
    PITCHES_JS,
    SLIDER_HTML,
    SLIDER_JS,
    describe_gpus,
    gpu_model,
    validate_view_count,
    view_counts,
)
from fdanyone.space.gpus import available_gpus
from fdanyone.space.help import option_label
from fdanyone.space.settings import complete_options, layout_options, make_options, options_view_plan, validate_options
from fdanyone.space.source import ClipTiming
from fdanyone.space.task import SavedTask, SpaceConfig
from fdanyone.views import MAX_PITCH, MIN_PITCH

ATTENTION_LABELS = {
    "auto": "Auto",
    "sdpa": "SDPA",
    "flash_attn_3": "Flash Attention 3",
    "sageattention": "SageAttention",
}
QUANTIZATION_LABELS = {
    "none": "None (BF16 · Full)",
    "int8": "INT8 (Turbo)",
    "nvfp4": "NVFP4 (Turbo)",
    "q4_k_m": "Q4_K_M (Turbo)",
}

def missing_quant_message(model_dir, qmode: str) -> tuple[bool, str]:
    mode = str(qmode or "none").strip().lower()
    if mode not in PREQUANTIZED_CHECKPOINTS:
        return False, ""
    if resolve_prequantized_checkpoint(model_dir, mode) is not None:
        return False, ""
    rel = PREQUANTIZED_CHECKPOINTS[mode]
    label = QUANTIZATION_LABELS.get(mode, mode.upper())
    return (
        True,
        f"You do not have the pre-quantized **{label}** model (`models/{rel}`). Build it now via script?",
    )


def _extract_file_paths(raw) -> list[str]:
    if not raw:
        return []
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    paths = []
    for item in items:
        if isinstance(item, dict):
            path = item.get("path")
        else:
            path = getattr(item, "path", item)
        if path and str(path).strip():
            paths.append(str(path))
    return paths

class InferenceForm:
    def __init__(self, config: SpaceConfig):
        self.config = config
        models = available_gpus()
        self.gpus = list(range(len(models)))
        self.gpu_description = describe_gpus({index: gpu_model(name) for index, name in enumerate(models)})
        timing = ClipTiming.read(config.video_path) if config.video_path else None
        self.start_max = timing.start_max("auto") if timing else 0
        self.defaults = complete_options(
            dict(
                views_per_layer=6,
                enable_rcp=len(config.reference_video_paths) < 4,
                reference_video_paths=[str(path) for path in config.reference_video_paths] or None,
                gpu_ids=config.gpu_ids,
                attention_backend=config.attention_backend,
                cpu_offload=has_8gb_gpu(config.gpu_ids),
            )
        )
        self.defaults["layer_configs"] = [
            {
                "pitch": int(pitch),
                "views": int(self.defaults["views_per_layer"]),
                "start_yaw": int(self.defaults["start_yaw"]),
                "yaw_span": int(self.defaults["yaw_span"]),
            }
            for pitch in self.defaults["layer_pitches"]
        ]
        self.fields = {}

    def refresh_timing(self) -> None:
        timing = ClipTiming.read(self.config.video_path) if self.config.video_path else None
        self.start_max = timing.start_max("auto") if timing else 0

    def slider(self, name, label, elem_id, **props):
        self.fields[name] = gr.HTML(
            value=self.defaults[name],
            label=label,
            label_html=option_label(label),
            input_id=f"{elem_id}-input",
            interactive=True,
            html_template=SLIDER_HTML,
            js_on_load=SLIDER_JS,
            apply_default_css=False,
            elem_id=elem_id,
            **props,
        )
        return self.fields[name]

    def clip_control(self):
        self.slider(
            "start_time",
            "Clip Start",
            "clip-start",
            minimum=0,
            maximum=self.start_max,
            step=0.01,
            precision=2,
            minimum_decimals=1,
            suffix=" s",
            commit_on_change=True,
        )
        self.saved_clip = gr.HTML("", visible=False, elem_id="saved-clip-start")

    def parameters(self):
        self.note = gr.Markdown("", elem_id="parameter-note")
        self.saved = gr.HTML("", visible=False, elem_id="saved-parameters")
        with gr.Column(min_width=0, elem_id="settings-grid") as self.panel:
            with gr.Column(min_width=0, elem_classes="settings-section"):
                gr.HTML(
                    '<div class="section-heading"><h3>Camera Layout</h3>'
                    '<output class="camera-view-count" aria-live="polite">6 views in total</output></div>',
                    elem_id="camera-heading",
                )
                self.fields["layer_configs"] = gr.HTML(
                    value=self.defaults["layer_configs"],
                    min_pitch=MIN_PITCH,
                    max_pitch=MAX_PITCH,
                    max_layers=MAX_LAYERS,
                    pitch_presets=[list(pitches) for pitches in PITCH_PRESETS],
                    pitch_label=option_label("Pitches"),
                    views_label=option_label("Views Per Layer"),
                    start_yaw_label=option_label("Start Yaw"),
                    yaw_span_label=option_label("Yaw Span"),
                    interactive=True,
                    html_template=PITCHES_HTML.replace("{{layers_label}}", option_label("No. Layers")),
                    js_on_load=PITCHES_JS,
                    apply_default_css=False,
                    elem_id="camera-pitches",
                )
            with gr.Column(min_width=0, elem_classes="settings-section"):
                gr.Markdown("### Model")
                with gr.Row(elem_classes="option-row"):
                    gr.HTML(option_label("Attention"), min_width=0)
                    self.fields["attention_backend"] = gr.Dropdown(
                        [(label, value) for value, label in ATTENTION_LABELS.items()],
                        value=self.config.attention_backend,
                        label="Attention",
                        show_label=False,
                        min_width=0,
                        elem_id="attention-backend",
                    )
                with gr.Row(elem_classes="option-row"):
                    gr.HTML(option_label("Quantization"), min_width=0)
                    self.fields["quantization"] = gr.Dropdown(
                        [(label, value) for value, label in QUANTIZATION_LABELS.items()],
                        value=self.defaults.get("quantization", "none"),
                        label="Quantization",
                        show_label=False,
                        min_width=0,
                        elem_id="quantization-mode",
                    )
                init_missing, init_missing_msg = missing_quant_message(
                    self.config.model_dir, self.defaults.get("quantization", "none")
                )
                with gr.Group(visible=init_missing, elem_id="quant-missing-box") as self.quant_missing_box:
                    self.quant_missing_msg = gr.Markdown(init_missing_msg, elem_id="quant-missing-msg")
                    with gr.Row(elem_id="quant-missing-actions"):
                        self.quant_build_btn = gr.Button("Build Model Now", variant="primary", size="sm")
                        self.quant_dismiss_btn = gr.Button("Not Now", size="sm")
                with gr.Row(elem_classes="option-row"):
                    gr.HTML(option_label("CPU Offload (8GB)"), min_width=0)
                    self.fields["cpu_offload"] = gr.Checkbox(
                        value=self.defaults.get("cpu_offload", False),
                        label="CPU Offload (8GB)",
                        show_label=False,
                        min_width=0,
                        elem_id="cpu-offload",
                        elem_classes="model-toggle",
                    )
                with gr.Row(elem_classes="option-row"):
                    gr.HTML(option_label("Cross-View CPU"), min_width=0)
                    self.fields["cross_view_offload"] = gr.Checkbox(
                        value=self.defaults.get("cross_view_offload", False),
                        label="Cross-View CPU",
                        show_label=False,
                        min_width=0,
                        elem_id="cross-view-offload",
                        elem_classes="model-toggle",
                    )
                gr.HTML(
                    '<p class="option-subnote">Keeps multi-view activations &amp; K/V in CPU RAM so only 1 view runs on GPU at a time (0% quality loss, slower). Optional for extreme low-VRAM.</p>',
                    min_width=0,
                )
                for name, label in [("turbo", "Turbo Model"), ("rcp", "RCP"), ("tcr", "TCR")]:
                    with gr.Row(elem_classes="option-row"):
                        gr.HTML(option_label(label), min_width=0)
                        self.fields[f"enable_{name}"] = gr.Checkbox(
                            value=self.defaults[f"enable_{name}"],
                            label=label,
                            show_label=False,
                            min_width=0,
                            elem_id=f"enable-{name}",
                            elem_classes="model-toggle",
                        )
                with gr.Row(elem_classes="option-row"):
                    gr.HTML(option_label("Tiled VAE"), min_width=0)
                    self.fields["tiled_vae"] = gr.Checkbox(
                        value=self.defaults.get("tiled_vae", True),
                        label="Tiled VAE",
                        show_label=False,
                        min_width=0,
                        elem_id="tiled-vae",
                        elem_classes="model-toggle",
                    )
            with gr.Column(min_width=0, elem_classes="settings-section"):
                gr.HTML(
                    '<div class="section-heading"><h3>'
                    + option_label("Reference Videos")
                    + "</h3></div>",
                    elem_id="reference-heading",
                )
                self.fields["reference_video_paths"] = gr.File(
                    value=self.defaults["reference_video_paths"],
                    label="Reference Videos (0–4)",
                    file_count="multiple",
                    file_types=["video"],
                    show_label=False,
                    elem_id="reference-videos",
                )
            with gr.Column(min_width=0, elem_classes="settings-section"):
                gr.HTML(
                    '<div class="section-heading"><h3>'
                    + option_label("GPUs")
                    + '</h3><span class="gpu-description">'
                    + html.escape(self.gpu_description)
                    + "</span></div>",
                    elem_id="gpu-heading",
                )
                self.fields["gpu_ids"] = gr.CheckboxGroup(
                    choices=[(str(index), index) for index in self.gpus],
                    value=self.gpus if self.config.gpu_ids is None else list(self.config.gpu_ids),
                    label="GPUs",
                    show_label=False,
                    elem_id="gpu-selection",
                )

    @property
    def inputs(self):
        return list(self.fields.values())

    @property
    def outputs(self):
        return [self.saved_clip, self.note, self.saved, self.panel, *self.inputs]

    def decode(self, values) -> dict:
        return dict(zip(self.fields, values, strict=True))

    def values(self, task: SavedTask | None) -> dict:
        options = task.options if task else self.defaults
        refs = _extract_file_paths(options.get("reference_video_paths"))
        layer_configs = options.get("layer_configs")
        if not layer_configs:
            layer_configs = [
                {
                    "pitch": int(pitch),
                    "views": int(options["views_per_layer"]),
                    "start_yaw": int(options["start_yaw"]),
                    "yaw_span": int(options["yaw_span"]),
                }
                for pitch in options["layer_pitches"]
            ]
        return {
            **{name: options.get(name, self.defaults.get(name)) for name in self.fields if name != "layer_configs"},
            "layer_configs": layer_configs,
            "reference_video_paths": refs or None,
            "gpu_ids": list(self.gpus if options["gpu_ids"] is None else options["gpu_ids"]),
        }

    @staticmethod
    def layout(values, *, editable=False) -> dict:
        layers = values["layer_configs"]
        if editable:
            layers = sorted(layers, key=lambda layer: int(layer["pitch"]), reverse=True)
        return layout_options(None, None, None, None, layer_configs=layers)

    def options(self, values) -> dict:
        layout = self.layout(values, editable=True)
        validate_gpu_ids(values["gpu_ids"], len(self.gpus))
        qmode = str(values.get("quantization", "none"))
        turbo_locked = resolve_prequantized_checkpoint(self.config.model_dir, qmode) is not None
        options = make_options(
            str(self.config.video_path),
            layout["views_per_layer"],
            layout["layer_pitches"],
            layout["start_yaw"],
            layout["yaw_span"],
            True if turbo_locked else values["enable_turbo"],
            min(values["start_time"], self.start_max),
            layer_configs=layout["layer_configs"],
        )
        refs = normalize_reference_paths(_extract_file_paths(values.get("reference_video_paths")))
        validate_input_files(self.config.video_path, refs)
        options.update(
            gpu_ids=None if values["gpu_ids"] == self.gpus else values["gpu_ids"],
            reference_video_paths=[str(path) for path in refs] or None,
            target_fps="auto",
            **{name: values[name] for name in ("enable_rcp", "enable_tcr", "attention_backend", "quantization", "cpu_offload", "cross_view_offload", "tiled_vae")},
            model_dir=str(self.config.model_dir),
            gvhmr_root=str(self.config.gvhmr_root),
        )
        validate_options(options)
        return options

    def update(self, task: SavedTask | None, values: dict, *, running: bool = False) -> dict:
        completed = task is not None and task.complete
        detail = task.error if task else ""
        if task and not task.complete and task.source is None:
            detail = "Original Source Video Unavailable Or Changed"
        if task and not task.complete and not task.references_available:
            detail = "Original Reference Videos Unavailable Or Changed"
        updates = {
            self.note: gr.update(value=html.escape(detail), visible=bool(detail)),
            self.panel: gr.update(visible=not completed),
            self.saved: gr.update(value=self.summary(task) if completed else "", visible=completed),
            self.saved_clip: gr.update(
                value='<dl class="clip-summary">'
                + saved_row("Clip Start", f"{float(values['start_time'])} s")
                + "</dl>",
                visible=task is not None,
            ),
            **self.field_updates(
                values,
                interactive=(task is None) and not running,
                model_interactive=(not completed) and not running,
            ),
        }
        updates[self.fields["start_time"]]["visible"] = task is None
        return updates

    def field_updates(self, values: dict, *, interactive: bool, model_interactive: bool | None = None) -> dict:
        if model_interactive is None:
            model_interactive = interactive
        model_fields = {
            "attention_backend",
            "quantization",
            "cpu_offload",
            "cross_view_offload",
            "enable_turbo",
            "enable_rcp",
            "enable_tcr",
            "tiled_vae",
        }
        props = {
            name: {
                **(component.props if isinstance(component, gr.HTML) else {}),
                "value": values[name],
                "interactive": model_interactive if name in model_fields else interactive,
            }
            for name, component in self.fields.items()
        }
        has_refs = bool(_extract_file_paths(values.get("reference_video_paths")))
        props["reference_video_paths"] = {
            "value": _extract_file_paths(values.get("reference_video_paths")) or None,
            "interactive": interactive,
        }
        props["enable_rcp"]["interactive"] = model_interactive and not has_refs
        qmode = str(values.get("quantization", "none"))
        if resolve_prequantized_checkpoint(self.config.model_dir, qmode) is not None:
            props["enable_turbo"]["value"] = True
            props["enable_turbo"]["interactive"] = False
        props["start_time"].update(
            maximum=max(self.start_max, values["start_time"]),
            interactive=interactive and self.start_max > 0,
        )
        choices = sorted(set(self.gpus) | set(values["gpu_ids"])) if not interactive else self.gpus
        props["gpu_ids"]["choices"] = [(str(index), index) for index in choices]
        return {component: gr.update(**props[name]) for name, component in self.fields.items()}

    def summary(self, task: SavedTask) -> str:
        options = task.options
        pitches = options["layer_pitches"]
        gpu_ids = options["gpu_ids"]
        if gpu_ids is None:
            if not self.gpus:
                gpu_names = "Unavailable"
            elif len(self.gpus) == 1:
                gpu_names = f"All Available · Device {self.gpus[0]} ({self.gpu_description})"
            else:
                gpu_names = f"All Available · Devices {', '.join(map(str, self.gpus))} ({self.gpu_description})"
        else:
            gpu_names = ", ".join(f"Device {gid}" for gid in gpu_ids)
        layer_configs = options.get("layer_configs")
        if layer_configs:
            camera = [("No. Layers", len(layer_configs))]
            for idx, layer in enumerate(layer_configs, 1):
                camera.append(
                    (
                        f"Layer {idx}",
                        f"{layer['pitch']}° · {layer['views']} views · {layer['start_yaw']}°..+{layer['yaw_span']}°",
                    )
                )
            total = sum(int(layer["views"]) for layer in layer_configs)
        else:
            camera = [
                ("No. Layers", len(pitches)),
                ("Pitches", ", ".join(f"{pitch}°" for pitch in pitches)),
                ("Views Per Layer", options["views_per_layer"]),
                ("Start Yaw", f"{options['start_yaw']}°"),
                ("Yaw Span", f"{options['yaw_span']}°"),
            ]
            total = options["views_per_layer"] * len(pitches)
        model = [
            ("Attention", ATTENTION_LABELS[options["attention_backend"]]),
            ("Quantization", QUANTIZATION_LABELS.get(options.get("quantization", "none"), "None (BF16 · Full)")),
            ("CPU Offload (8GB)", "On" if options.get("cpu_offload") else "Off"),
            ("Cross-View CPU", "On" if options.get("cross_view_offload") else "Off"),
            ("Turbo Model", "On" if options["enable_turbo"] else "Off"),
            ("RCP", "On" if options_view_plan(options).enable_rcp else "Off"),
            ("TCR", "On" if options["enable_tcr"] else "Off"),
        ]
        references = options["reference_video_paths"] or []
        model.append(("Input Videos", 1 + len(references)))
        for index, path in enumerate(references):
            model.append((f"Reference {index + 1}", path))
        return (
            '<section class="saved-section"><div class="section-heading"><h3>Camera Layout</h3>'
            f'<span class="camera-view-count">{total} views in total</span></div><dl>'
            + "".join(saved_row(*row) for row in camera)
            + '</dl></section><section class="saved-section"><div class="section-heading"><h3>Model</h3></div><dl>'
            + "".join(saved_row(*row) for row in model)
            + '</dl></section><section class="saved-section"><div class="section-heading"><h3>'
            + option_label("GPUs", context="saved")
            + "</h3>"
            + '<span class="gpu-description">'
            + html.escape(self.gpu_description)
            + '</span></div><div class="saved-gpus" data-parameter="GPUs">'
            + html.escape(gpu_names or "Unavailable")
            + "</div></section>"
        )

def saved_row(label, value):
    return (
        f'<div class="saved-option" data-parameter="{label}"><dt>'
        + option_label(label, context="saved")
        + f"</dt><dd>{html.escape(str(value))}</dd></div>"
    )
