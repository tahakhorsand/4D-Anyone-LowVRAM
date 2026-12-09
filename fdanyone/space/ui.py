from __future__ import annotations

import html
import subprocess
import sys
import threading
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path

import gradio as gr

from fdanyone.assets import resolve_prequantized_checkpoint
from fdanyone.device import has_8gb_gpu
from fdanyone.errors import FourDAnyoneError
from fdanyone.space.display import DISPLAY_HTML, DISPLAY_JS
from fdanyone.space.form import InferenceForm, _extract_file_paths, missing_quant_message
from fdanyone.space.help import HELP_JS, option_label
from fdanyone.space.jobs import FINISHED, JobManager
from fdanyone.space.monitor import MONITOR_HTML, MONITOR_JS, preparing_monitor
from fdanyone.space.system_monitor import get_live_metrics_dict, SYS_MONITOR_HTML, SYS_MONITOR_JS
from fdanyone.space.previews import motion_available, prepare_preview
from fdanyone.space.task import path_label
from fdanyone.space.viewer import export_layout_update, scene_info
from fdanyone.space.web_assets import display_payload, prepare_web_assets

ERRORS = (FourDAnyoneError, OSError, ValueError, TypeError, KeyError)
ASSETS = Path(__file__).with_name("assets")

@dataclass
class Session:
    signature: list | None = None
    preview: str | None = None
    scene: dict | None = None
    motion_requested: bool = False
    submitting: bool = False
    console: str | None = None
    dgs_log: str | None = None
    dgs_render: str | None = None
    dgs_status_text: str | None = None
    dgs_prog_html: str | None = None
    dgs_viewer_suppressed: bool = False
    dgs_synced_project: str | None = None
    viewport_mode: str = "scene"

class _LiveConfig:
    def __init__(self, manager: JobManager):
        self._manager = manager

    def __getattr__(self, name: str):
        return getattr(self._manager.config, name)

def build_space(manager: JobManager) -> gr.Blocks:
    config = _LiveConfig(manager)
    form = InferenceForm(config)
    assets = prepare_web_assets(config.cache_dir)
    with gr.Blocks(title="4DAnyone Space", analytics_enabled=False) as space:
        session = gr.State(Session())
        timer = gr.Timer(1)
        hw_timer = gr.Timer(1)
        dgs_timer = gr.Timer(1.5)
        with gr.Row(elem_id="space-workspace"):
            with gr.Column(min_width=0, elem_id="viewer-pane"):
                viewport_mode = gr.Radio(
                    choices=[("3D Scene & Cameras", "scene"), ("4DGS Live Viewport", "dgs")],
                    value="scene",
                    label="Viewport",
                    show_label=False,
                    min_width=0,
                    elem_id="viewport-mode",
                    interactive=True,
                )
                viewer = gr.HTML(
                    value=None,
                    assets=assets,
                    html_template=DISPLAY_HTML,
                    js_on_load=DISPLAY_JS,
                    apply_default_css=False,
                    elem_id="space-viewer",
                )
                dgs_viewport = gr.HTML(
                    value="",
                    visible=False,
                    apply_default_css=False,
                    elem_id="dgs-live-viewport",
                )
            with gr.Column(min_width=0, elem_id="space-sidebar"):
                gr.Markdown("# 4DAnyone Space", elem_id="space-heading")
                with gr.Column(min_width=0, elem_id="task-panel"):
                    gr.HTML(
                        '<div class="data-header-row"><h3>Data</h3>'
                        '<button type="button" id="data-collapse-btn" aria-expanded="true" title="Collapse / Expand Data">▾</button></div>',
                        elem_id="data-heading",
                    )
                    with gr.Column(min_width=0, elem_id="task-panel-body"):
                        with gr.Row(elem_classes="option-row task-picker-row"):
                            gr.HTML('<span class="option-label">Project</span>', min_width=0)
                            project_selector = gr.Dropdown(
                                choices=manager.list_projects(),
                                value=manager.current_project_key(),
                                label="Project",
                                show_label=False,
                                min_width=0,
                                elem_id="project-selector",
                                interactive=True,
                            )
                        with gr.Row(elem_classes="option-row name-action-row"):
                            gr.HTML('<span class="option-label">Project Name</span>', min_width=0)
                            with gr.Row(elem_classes="name-action-controls"):
                                project_name_input = gr.Textbox(
                                    value="" if manager.current_project_key() == "__standalone__" else manager.current_project_key(),
                                    placeholder="Project name...",
                                    lines=1,
                                    max_lines=1,
                                    show_label=False,
                                    min_width=0,
                                    elem_id="project-name-input",
                                )
                                create_project_btn = gr.Button("New", size="sm", min_width=0, elem_classes="compact-action-btn")
                                rename_project_btn = gr.Button("Rename", size="sm", min_width=0, elem_classes="compact-action-btn")
                        with gr.Row(elem_classes="option-row task-picker-row"):
                            gr.HTML('<span class="option-label">Shot</span>', min_width=0)
                            task_selector = gr.Dropdown(
                                choices=manager.list_shots(),
                                value=manager.current_shot_key(),
                                label="Shot",
                                show_label=False,
                                min_width=0,
                                elem_id="task-selector",
                                interactive=True,
                            )
                        with gr.Row(elem_classes="option-row name-action-row"):
                            gr.HTML('<span class="option-label">Shot Name</span>', min_width=0)
                            with gr.Row(elem_classes="name-action-controls"):
                                shot_name_input = gr.Textbox(
                                    value=manager.config.output_dir.name,
                                    placeholder="Shot name...",
                                    lines=1,
                                    max_lines=1,
                                    show_label=False,
                                    min_width=0,
                                    elem_id="shot-name-input",
                                )
                                new_shot_btn = gr.Button("New", size="sm", min_width=0, elem_classes="compact-action-btn")
                                rename_shot_btn = gr.Button("Rename", size="sm", min_width=0, elem_classes="compact-action-btn")
                        with gr.Row(visible=False, elem_classes="option-row task-picker-row"):
                            gr.HTML('<span class="option-label">Source</span>', min_width=0)
                            source_selector = gr.Dropdown(
                                choices=manager.available_source_videos(),
                                value=str(manager.config.video_path) if manager.config.video_path else None,
                                label="Source Video",
                                show_label=False,
                                min_width=0,
                                elem_id="source-selector",
                                interactive=True,
                                visible=False,
                            )
                        source_upload = gr.File(
                            value=None,
                            label="Source Video",
                            file_count="single",
                            file_types=["video"],
                            show_label=False,
                            elem_id="source-upload-btn",
                        )
                        task_info = gr.HTML("", js_on_load=HELP_JS, elem_id="task-info")
                        form.clip_control()
                sidebar_mode = gr.Radio(
                    choices=[("Inference", "inference"), ("4DGS Training", "dgs")],
                    value="inference",
                    label="Mode",
                    show_label=False,
                    min_width=0,
                    elem_id="sidebar-mode",
                    interactive=True,
                )
                with gr.Column(min_width=0, elem_id="space-controls"):
                    with gr.Column(min_width=0, visible=True, elem_id="inference-tab") as inference_tab:
                        with gr.Column(min_width=0, elem_id="parameters-scroll"):
                            form.parameters()
                        with gr.Column(min_width=0, elem_id="execution-area"):
                            scene_status = gr.Markdown("", elem_id="scene-status")
                            status = gr.Markdown("", elem_id="run-status")
                            run_monitor = gr.HTML(
                                value=None,
                                html_template=MONITOR_HTML,
                                js_on_load=MONITOR_JS,
                                apply_default_css=False,
                                elem_id="run-monitor",
                            )
                            with gr.Row(elem_id="run-actions"):
                                run = gr.Button(
                                    "Run Inference",
                                    variant="primary",
                                    interactive=False,
                                    min_width=0,
                                    elem_id="run-inference",
                                )
                                stop = gr.Button(
                                    "Stop",
                                    interactive=False,
                                    visible=False,
                                    elem_id="stop-inference",
                                    min_width=60,
                                    scale=0,
                                )
                                delete = gr.HTML(
                                    value=None,
                                    html_template=(ASSETS / "delete.html").read_text(encoding="utf-8"),
                                    js_on_load=(ASSETS / "delete.js").read_text(encoding="utf-8"),
                                    apply_default_css=False,
                                    visible=False,
                                    min_width=0,
                                    scale=0,
                                    elem_id="delete-output",
                                )
                            log_download = gr.DownloadButton("Run Log", visible=False, size="sm", min_width=0)
                    with gr.Column(min_width=0, visible=True, elem_id="dgs-tab", elem_classes=["settings-section", "tab-hidden"]) as dgs_tab:
                        gr.Markdown("### 4DGS Reconstruction & Viewer", elem_id="dgs-heading")
                        dgs_status = gr.Markdown("Complete inference to enable 4DGS reconstruction.", elem_id="dgs-status")
                        dgs_progress_card = gr.HTML("", visible=False, elem_id="dgs-progress-card")
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Preset</span>', min_width=0)
                            dgs_preset = gr.Dropdown(
                                choices=[
                                    ("Custom", "custom"),
                                    ("8GB Low-VRAM (20k · 0.5×)", "low_vram"),
                                    ("Fast Draft (15k · 0.5×)", "fast"),
                                    ("Balanced (40k · 0.75×)", "balanced"),
                                    ("High Quality (100k · 1.0×)", "hq"),
                                ],
                                value="low_vram" if has_8gb_gpu(config.gpu_ids) else "hq",
                                label="Preset",
                                show_label=False,
                                min_width=0,
                            )
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Steps</span>', min_width=0)
                            dgs_steps = gr.Number(value=100000, precision=0, minimum=100, step=1000, label="Steps", show_label=False, min_width=0)
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Batch Size</span>', min_width=0)
                            dgs_batch_size = gr.Dropdown(choices=[1, 2, 4, 6, 8], value=1, label="Batch Size", show_label=False, min_width=0)
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Image Scale</span>', min_width=0)
                            dgs_image_scale = gr.Dropdown(choices=[("0.25×", 0.25), ("0.5×", 0.5), ("0.75×", 0.75), ("1.0×", 1.0)], value=1.0, label="Image Scale", show_label=False, min_width=0)
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">VGG Weight</span>', min_width=0)
                            dgs_perceptual_weight = gr.Dropdown(choices=[("0.0 (Off)", 0.0), ("0.25", 0.25), ("0.5", 0.5), ("1.0", 1.0)], value=0.5, label="VGG Weight", show_label=False, min_width=0)
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Background</span>', min_width=0)
                            dgs_background = gr.Dropdown(choices=[("Random", "random"), ("Black", "black")], value="random", label="Background", show_label=False, min_width=0)
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">8GB Low-VRAM</span>', min_width=0)
                            dgs_low_vram = gr.Checkbox(value=has_8gb_gpu(config.gpu_ids), label="8GB Low-VRAM", show_label=False, min_width=0, elem_classes="model-toggle")
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Resume</span>', min_width=0)
                            dgs_resume = gr.Checkbox(value=True, label="Resume", show_label=False, min_width=0, elem_classes="model-toggle")
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Mask Box</span>', min_width=0)
                            dgs_mask_box = gr.Checkbox(value=False, label="Mask Box", show_label=False, min_width=0, elem_id="dgs-mask-box-toggle", elem_classes="model-toggle")
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Focus / Refine</span>', min_width=0)
                            dgs_focus_box = gr.Checkbox(value=False, label="Focus / Refine", show_label=False, min_width=0, elem_id="dgs-focus-box-toggle", elem_classes="model-toggle")
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Refine Steps</span>', min_width=0)
                            dgs_focus_steps = gr.Number(value=5000, precision=0, minimum=200, step=500, label="Refine Steps", show_label=False, min_width=0)
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Turbo Training</span>', min_width=0)
                            dgs_turbo_train = gr.Checkbox(value=False, label="Turbo Training", show_label=False, min_width=0, elem_classes="model-toggle")
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Max Gaussians</span>', min_width=0)
                            dgs_max_gaussians = gr.Number(value=450000 if has_8gb_gpu(config.gpu_ids) else 1500000, precision=0, minimum=50000, step=100000, label="Max Gaussians", show_label=False, min_width=0)
                        with gr.Column(min_width=0, visible=True, elem_id="dgs-mask-box-panel", elem_classes="tab-hidden") as dgs_mask_box_panel:
                            with gr.Row(elem_classes="option-row"):
                                gr.HTML('<span class="option-label">Box X (Min/Max)</span>', min_width=0)
                                with gr.Row(elem_classes="dgs-xy-grid"):
                                    dgs_box_xmin = gr.Number(value=-0.7, precision=2, step=0.1, show_label=False, min_width=0)
                                    dgs_box_xmax = gr.Number(value=0.7, precision=2, step=0.1, show_label=False, min_width=0)
                            with gr.Row(elem_classes="option-row"):
                                gr.HTML('<span class="option-label">Box Y (Min/Max)</span>', min_width=0)
                                with gr.Row(elem_classes="dgs-xy-grid"):
                                    dgs_box_ymin = gr.Number(value=-0.1, precision=2, step=0.1, show_label=False, min_width=0)
                                    dgs_box_ymax = gr.Number(value=1.9, precision=2, step=0.1, show_label=False, min_width=0)
                            with gr.Row(elem_classes="option-row"):
                                gr.HTML('<span class="option-label">Box Z (Min/Max)</span>', min_width=0)
                                with gr.Row(elem_classes="dgs-xy-grid"):
                                    dgs_box_zmin = gr.Number(value=-0.7, precision=2, step=0.1, show_label=False, min_width=0)
                                    dgs_box_zmax = gr.Number(value=0.7, precision=2, step=0.1, show_label=False, min_width=0)
                        with gr.Row(elem_id="dgs-actions"):
                            dgs_train_btn = gr.Button("Train 4DGS", variant="primary", interactive=False, min_width=0)
                            dgs_stop_btn = gr.Button("Stop 4DGS", interactive=False, visible=False, min_width=0)
                        with gr.Row(elem_id="dgs-viewer-actions"):
                            dgs_view_btn = gr.Button("Show Live", interactive=False, min_width=0)
                            dgs_stop_view_btn = gr.Button("Stop Live", interactive=False, visible=False, min_width=0)
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Render Traj</span>', min_width=0)
                            dgs_render_traj = gr.Dropdown(choices=[("Orbit 360°", "orbit360"), ("Orbit 180°", "orbit180"), ("Dataset", "dataset")], value="orbit360", label="Trajectory", show_label=False, min_width=0)
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">Render BG</span>', min_width=0)
                            dgs_render_bg = gr.Dropdown(choices=[("Black", "black"), ("Gray", "gray"), ("White", "white")], value="black", label="Render Background", show_label=False, min_width=0)
                        with gr.Row(elem_classes="option-row"):
                            gr.HTML('<span class="option-label">PLY Frame</span>', min_width=0)
                            dgs_ply_frame = gr.Number(value=0, precision=0, minimum=0, step=1, label="PLY Frame", show_label=False, min_width=0)
                        with gr.Row(elem_id="dgs-export-actions"):
                            dgs_render_btn = gr.Button("Render Video", interactive=False, min_width=0)
                            dgs_ply_btn = gr.Button("Export .PLY", interactive=False, min_width=0)
                            dgs_delete_btn = gr.Button("Delete 4DGS", interactive=False, min_width=0)
                        dgs_ply_file = gr.DownloadButton("Download .PLY", visible=False, size="sm", min_width=0, elem_id="dgs-ply-download")
                        dgs_log = gr.Textbox(
                            label="4DGS Log",
                            lines=6,
                            max_lines=10,
                            interactive=False,
                            visible=False,
                            autoscroll=True,
                            elem_id="dgs-log",
                        )
                        dgs_video = gr.Video(label="4DGS Orbit Render", interactive=False, visible=False, elem_id="dgs-video")

        system_monitor = gr.HTML(
            value=get_live_metrics_dict,
            html_template=SYS_MONITOR_HTML,
            js_on_load=SYS_MONITOR_JS,
            apply_default_css=False,
            elem_id="floating-system-monitor",
        )

        outputs = [
            session,
            timer,
            task_info,
            run,
            stop,
            delete,
            status,
            run_monitor,
            log_download,
            scene_status,
            viewer,
            *form.outputs,
        ]

        def skip():
            return {component: gr.skip() for component in outputs}

        def controls(record, values):
            job = manager.current_job()
            active = job is not None and job.state not in FINISHED
            action = "Inference Running" if active else "Run Inference"
            if not active and record:
                action = "Completed" if record.complete else "Resume Inference"
            source = record.options["video_path"] if record else config.video_path
            summary = (
                '<dl class="task-paths">'
                + "".join(
                    f'<div class="task-path"><dt>{option_label(label)}</dt><dd>'
                    f'<code tabindex="0" aria-label="{label} Path" '
                    f'title="{html.escape(str(path) if path else "None", quote=True)}">'
                    f"{html.escape(path_label(path) if path else 'None selected')}</code></dd></div>"
                    for label, path in [("Source", source), ("Output", config.output_dir)]
                )
                + "</dl>"
            )
            return {
                **form.update(record, values, running=active),
                task_info: summary,
                run: gr.update(
                    value=action,
                    interactive=not active and bool(record.resumable if record else (source is not None and source.is_file())),
                ),
                stop: gr.update(value="Stop", interactive=active, visible=active),
                delete: gr.update(
                    value={"key": manager.deletion_key(), "output": path_label(config.output_dir)}
                    if record and not record.complete and not active
                    else None,
                    visible=bool(record and not record.complete and not active),
                ),
            }

        def show_recording(tab, path):
            tab.scene = info = scene_info(path)
            return {
                session: tab,
                viewer: display_payload(path, info),
                scene_status: "",
                timer: gr.update(active=not info["target_count"]),
            }

        def show_monitor(tab, payload):
            if payload is None:
                tab.console = None
                return {session: tab, run_monitor: None}
            previous, tab.console = tab.console, payload["log"]
            if tab.console == previous:
                payload = {key: value for key, value in payload.items() if key != "log"}
            return {session: tab, run_monitor: payload}

        def request_preview(tab, record, values):
            if record is None and config.video_path is None:
                return {
                    session: tab,
                    scene_status: "",
                    viewer: {"empty": True, "message": "Select a project/shot or upload a source video to begin."},
                    timer: gr.update(active=False),
                }
            tab.motion_requested = record is not None and motion_available(config.output_dir)
            tab.preview = manager.previews.submit(
                tab.preview,
                prepare_preview,
                config,
                record,
                form.layout(values, editable=record is None),
                values["start_time"],
                tab.motion_requested,
            )
            return {
                session: tab,
                scene_status: "Preparing Preview…",
                timer: gr.update(active=True),
            }

        def initialize(tab):
            record = manager.record()
            values = form.values(record)
            tab.signature = manager.signature()
            return {
                **controls(record, values),
                **show_monitor(tab, manager.monitor(record)),
                **request_preview(tab, record, values),
            }

        def reset_task(tab):
            tab.scene = None
            return {
                **initialize(tab),
                viewer: None,
                status: "",
                log_download: gr.update(value=None, visible=False),
            }

        def delete_run(confirmation, tab, *raw_values):
            try:
                manager.delete_output(confirmation["key"])
                return reset_task(tab)
            except ERRORS as exc:
                record = manager.record()
                return {
                    **controls(record, form.values(record) if record else form.decode(raw_values)),
                    status: f"Cannot Delete Output: {html.escape(str(exc))}",
                }

        def start_run(tab, *raw_values):
            values = form.decode(raw_values)
            tab.submitting = True
            try:
                yield {
                    **form.field_updates(values, interactive=False),
                    run: gr.update(value="Starting Inference", interactive=False),
                    delete: gr.update(value=None, visible=False),
                    **show_monitor(tab, preparing_monitor()),
                    status: "",
                }
                record = manager.record()
                job = manager.resume(overrides=values) if record else manager.submit(form.options(values))
                record = manager.record()
                tab.signature = None
                updates = {
                    **controls(record, form.values(record)),
                    **show_monitor(tab, manager.snapshot(job.token)["monitor"]),
                    status: "",
                    log_download: gr.update(visible=False),
                }
            except (*ERRORS, ImportError) as exc:
                record = manager.record()
                updates = {
                    **controls(record, form.values(record) if record else values),
                    **show_monitor(tab, manager.monitor(record)),
                    status: f"Cannot Start: {html.escape(str(exc))}",
                }
            finally:
                tab.submitting = False
            yield updates

        def change_layout(tab, *raw_values):
            if manager.record():
                return skip()
            values = form.decode(raw_values)
            try:
                layout = form.layout(values, editable=True)
                if tab.scene is None or tab.preview:
                    return request_preview(tab, None, values)
                path, tab.scene = export_layout_update(tab.scene, config.cache_dir / "viewer", layout)
                return {session: tab, viewer: display_payload(path, tab.scene, layout_only=True), scene_status: ""}
            except ERRORS as exc:
                return {scene_status: f"Camera Layout: {html.escape(str(exc))}"}

        def change_start(tab, *raw_values):
            if manager.record():
                return skip()
            values = form.decode(raw_values)
            try:
                selected = float(values["start_time"])
                values["start_time"] = min(max(0, selected), form.start_max)
                updates = request_preview(tab, None, values)

                if selected != values["start_time"]:
                    field = form.fields["start_time"]
                    updates[field] = form.field_updates(values, interactive=True)[field]
                return updates
            except ERRORS as exc:
                return {scene_status: f"Clip Start: {html.escape(str(exc))}"}

        def follow_task(tab, *raw_values):
            with manager.lock:
                if tab.submitting:
                    return skip()
                updates = {session: tab}
                job = manager.current_job()
                signature = manager.signature()
                if job is None and tab.signature != signature:
                    return reset_task(tab)
                if job and (job.state not in FINISHED or signature != tab.signature):
                    snapshot = manager.snapshot(job.token)
                    updates.update(show_monitor(tab, snapshot["monitor"]))
                    if signature != tab.signature:
                        record = manager.record()
                        updates.update(controls(record, form.values(record) if record else form.decode(raw_values)))
                        tab.signature = signature
                        if snapshot["state"] in FINISHED:
                            raw_msg = str(snapshot.get("message", ""))
                            err_text = raw_msg if raw_msg.startswith("Failed:") else f"Failed: {raw_msg}"
                            updates[status] = (
                                f"<span style='color:#ef4444;font-weight:600;'>{html.escape(err_text)}</span>"
                                if snapshot["state"] == "failed"
                                else ""
                            )
                            if snapshot["state"] == "failed" and (job.directory / "inference.log").is_file():
                                updates[log_download] = gr.update(
                                    value=str(job.directory / "inference.log"), visible=True
                                )
                            manager.previews.discard(tab.preview)
                            tab.preview = None
                            if record:
                                updates.update(request_preview(tab, record, form.values(record)))
                    if (
                        snapshot["state"] == "running"
                        and not tab.motion_requested
                        and motion_available(config.output_dir)
                    ):
                        record = manager.record()
                        updates.update(request_preview(tab, record, form.values(record)))
                try:
                    ready = manager.previews.take(tab.preview)
                    if ready:
                        updates.update(show_recording(tab, ready))
                        tab.preview = None
                except CancelledError:
                    tab.preview = None
                except Exception as exc:
                    tab.preview = None
                    updates[scene_status] = f"Preview Unavailable: {html.escape(str(exc))}"
                return updates

        dgs_outputs = [
            session,
            dgs_status,
            dgs_progress_card,
            dgs_train_btn,
            dgs_stop_btn,
            dgs_view_btn,
            dgs_stop_view_btn,
            dgs_render_btn,
            dgs_ply_btn,
            dgs_delete_btn,
            dgs_ply_file,
            dgs_log,
            dgs_video,
            dgs_viewport,
            viewport_mode,
            dgs_preset,
            dgs_steps,
            dgs_batch_size,
            dgs_image_scale,
            dgs_perceptual_weight,
            dgs_background,
        ]

        def _dgs_progress_html(snap: dict, target_steps: int) -> str:
            history = snap.get("history") or []
            if not history:
                return ""
            latest = history[-1]
            step = int(latest.get("step") or 0)
            cfg = snap.get("dgs_config") or {}
            total = max(1, int(cfg.get("steps") or target_steps or 100000))
            pct = max(0.0, min(100.0, 100.0 * step / total))
            eta_text = ""
            if len(history) >= 2:
                first = history[0]
                dt = float(latest.get("seconds", 0) or 0) - float(first.get("seconds", 0) or 0)
                ds = step - int(first.get("step") or 0)
                if dt > 0 and ds > 0 and step < total:
                    rem_s = int((total - step) * (dt / ds))
                    mins, secs = divmod(rem_s, 60)
                    hrs, mins = divmod(mins, 60)
                    eta_text = f" · ETA {hrs:d}h {mins:02d}m" if hrs else f" · ETA {mins:d}m {secs:02d}s"
            losses = [float(r["loss"]) for r in history if r.get("loss") is not None]
            svg = ""
            if len(losses) >= 2:
                lo, hi = min(losses), max(losses)
                span = max(hi - lo, 1e-6)
                pts = " ".join(
                    f"{(i / (len(losses) - 1)) * 100:.1f},{28.0 - ((val - lo) / span) * 24.0:.1f}"
                    for i, val in enumerate(losses)
                )
                svg = (
                    '<svg class="dgs-sparkline" viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">'
                    f'<polyline fill="none" stroke="#3274d8" stroke-width="1.8" points="{pts}" />'
                    "</svg>"
                )
            psnr = latest.get("psnr")
            psnr_html = f"<span>PSNR {psnr:.2f} dB</span>" if psnr is not None else ""
            return (
                '<div class="dgs-progress-box">'
                f'<div class="dgs-progress-meta"><span>{step:,} / {total:,} ({pct:.1f}%){eta_text}</span>{psnr_html}</div>'
                f'<div class="dgs-progress-rail"><div class="dgs-progress-fill" style="width:{pct:.2f}%"></div></div>'
                f"{svg}"
                "</div>"
            )

        def _dgs_viewport_html(snap: dict) -> str:
            if snap["viewer_running"] and snap["viewer_url"]:
                url = html.escape(snap["viewer_url"], quote=True)
                return f'<iframe id="dgs-live-iframe" src="{url}" allow="fullscreen" title="4DGS Live Viewport"></iframe>'
            if manager.gsplat_available() is False:
                detail = "4DGS rendering requires gsplat (CUDA Toolkit 12.8 matching PyTorch 2.7+cu128)."
            elif snap["running"] and not snap["has_model"]:
                detail = "Training started — waiting for step 1 Gaussian snapshot to open live preview automatically..."
            elif snap["has_model"]:
                detail = 'Checkpoint ready. Click "Show Live" in the 4DGS Training tab to render interactive Gaussians here.'
            elif snap["inference_complete"]:
                detail = 'Ready to reconstruct. Click "Train 4DGS" to start training and see Gaussians appear live here.'
            else:
                detail = "Complete inference first, then start 4DGS training to view Gaussians live inside this viewport."
            progress = f'<p class="dgs-placeholder-progress">{html.escape(snap["progress"])}</p>' if snap["progress"] else ""
            return (
                '<div class="dgs-viewport-placeholder">'
                '<h2>4DGS Live Viewport</h2>'
                f'<p>{html.escape(detail)}</p>'
                f'{progress}'
                '</div>'
            )

        def dgs_updates(
            tab,
            error_msg: str | None = None,
            *,
            force: bool = False,
            target_mode: str | None = None,
            current_vp_mode: str | None = None,
            ply_path: str | None = None,
        ):
            snap = manager.dgs_snapshot()
            active_mode = target_mode or current_vp_mode or getattr(tab, "viewport_mode", "scene")
            suppressed = getattr(tab, "dgs_viewer_suppressed", False)
            if (
                active_mode == "dgs"
                and snap["has_model"]
                and not snap["viewer_running"]
                and not suppressed
                and manager.gsplat_available()
                and not error_msg
            ):
                try:
                    manager.start_viewer()
                    snap = manager.dgs_snapshot()
                except (*ERRORS, RuntimeError) as exc:
                    error_msg = str(exc)

            lines = []
            if error_msg:
                lines.append(f"<span style='color:#ef4444;font-weight:600;'>{html.escape(error_msg)}</span>")
            elif snap["message"]:
                lines.append(html.escape(snap["message"]))
            elif not snap["inference_complete"]:
                lines.append("Complete inference first to enable 4DGS reconstruction.")
            elif snap["has_model"]:
                lines.append("4DGS checkpoint ready for live viewing.")
            else:
                lines.append("Inference complete. Ready to reconstruct 4DGS.")
            if snap["progress"]:
                lines.append(html.escape(snap["progress"]))

            log_text = snap["log"] or ""
            if not force and log_text == tab.dgs_log:
                log_update = gr.skip()
            else:
                tab.dgs_log = log_text
                log_update = gr.update(value=log_text, visible=bool(log_text or snap["running"]))

            render_path = snap["render_video"]
            if not force and render_path == tab.dgs_render:
                video_update = gr.skip()
            else:
                tab.dgs_render = render_path
                video_update = gr.update(value=render_path, visible=bool(render_path))

            tab.viewport_mode = active_mode
            show_dgs = active_mode == "dgs"
            vp_html = _dgs_viewport_html(snap)
            if not force and vp_html == getattr(tab, "dgs_vp_html", None):
                dgs_vp_update = gr.update(visible=show_dgs)
            else:
                tab.dgs_vp_html = vp_html
                dgs_vp_update = gr.update(value=vp_html, visible=show_dgs)

            cfg = snap.get("dgs_config")
            cfg_updates = {
                dgs_preset: gr.skip(),
                dgs_steps: gr.skip(),
                dgs_batch_size: gr.skip(),
                dgs_image_scale: gr.skip(),
                dgs_perceptual_weight: gr.skip(),
                dgs_background: gr.skip(),
            }
            if tab.dgs_synced_project != snap["output_dir"]:
                tab.dgs_synced_project = snap["output_dir"]
                if cfg:
                    cfg_updates = {
                        dgs_preset: "custom",
                        dgs_steps: int(cfg.get("steps", 100000)),
                        dgs_batch_size: int(cfg.get("batch_size", 1)),
                        dgs_image_scale: float(cfg.get("image_scale", 1.0)),
                        dgs_perceptual_weight: float(cfg.get("perceptual_weight", 0.5)),
                        dgs_background: str(cfg.get("background_color", "random")),
                    }

            prog_html = _dgs_progress_html(snap, int((cfg or {}).get("steps", 100000)))
            ply_update = gr.update(value=ply_path, visible=True) if ply_path else gr.skip()
            status_text = "  \n".join(lines)
            if not force and status_text == tab.dgs_status_text:
                status_update = gr.skip()
            else:
                tab.dgs_status_text = status_text
                status_update = status_text
            if not force and prog_html == tab.dgs_prog_html:
                prog_update = gr.skip()
            else:
                tab.dgs_prog_html = prog_html
                prog_update = gr.update(value=prog_html, visible=bool(prog_html))

            return {
                session: tab,
                dgs_status: status_update,
                dgs_progress_card: prog_update,
                dgs_train_btn: gr.update(
                    value="4DGS Running" if snap["running"] else ("Resume / Retrain 4DGS" if snap["has_model"] else "Train 4DGS"),
                    interactive=snap["inference_complete"] and not snap["running"],
                ),
                dgs_stop_btn: gr.update(interactive=snap["running"], visible=snap["running"]),
                dgs_view_btn: gr.update(interactive=snap["has_model"] and manager.gsplat_available()),
                dgs_stop_view_btn: gr.update(interactive=snap["viewer_running"], visible=snap["viewer_running"]),
                dgs_render_btn: gr.update(interactive=snap["has_model"] and not snap["running"] and manager.gsplat_available()),
                dgs_ply_btn: gr.update(interactive=snap["has_model"]),
                dgs_delete_btn: gr.update(interactive=(snap["has_model"] or bool(snap["log"])) and not snap["running"]),
                dgs_ply_file: ply_update,
                dgs_log: log_update,
                dgs_video: video_update,
                dgs_viewport: dgs_vp_update,
                viewport_mode: gr.update(value=active_mode) if target_mode is not None else gr.skip(),
                **cfg_updates,
            }

        def change_references(raw_refs):
            if manager.record():
                return {form.fields["enable_rcp"]: gr.skip(), status: gr.skip()}
            refs = _extract_file_paths(raw_refs)
            if len(refs) > 4:
                return {
                    form.fields["enable_rcp"]: gr.update(interactive=True),
                    status: html.escape("Provide at most 4 reference videos."),
                }
            if len(refs) >= 4:
                return {form.fields["enable_rcp"]: gr.update(value=False, interactive=False), status: ""}
            if len(refs) >= 1:
                return {form.fields["enable_rcp"]: gr.update(value=True, interactive=False), status: ""}
            return {form.fields["enable_rcp"]: gr.update(interactive=True), status: ""}

        def change_quantization(qmode):
            if manager.record():
                return gr.skip(), gr.skip(), gr.skip()
            has_prequant = resolve_prequantized_checkpoint(config.model_dir, qmode) is not None
            turbo_upd = gr.update(value=True, interactive=False) if has_prequant else gr.update(interactive=True)
            missing, msg = missing_quant_message(config.model_dir, qmode)
            return turbo_upd, gr.update(visible=missing), gr.update(value=msg)

        def build_missing_quant_model(qmode):
            mode = str(qmode or "none").strip().lower()
            if mode not in ("int8", "nvfp4", "q4_k_m", "nf4"):
                yield gr.update(visible=False), gr.update(value=""), gr.skip()
                return
            script_path = Path(__file__).resolve().parents[2] / "scripts" / "quantize_model.py"
            yield (
                gr.update(visible=True),
                gr.update(value=f"Building **{mode.upper()}** quantized model in `models/4danyone/`... Please wait."),
                gr.skip(),
            )
            proc = subprocess.Popen(
                [sys.executable, str(script_path), "--mode", mode, "--model-dir", str(config.model_dir)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            last_lines: list[str] = []
            if proc.stdout is not None:
                for raw in proc.stdout:
                    line = raw.strip()
                    if line:
                        last_lines.append(line)
                        last_lines = last_lines[-4:]
                        yield (
                            gr.update(visible=True),
                            gr.update(value=f"Building **{mode.upper()}**...\n\n`" + " | ".join(last_lines) + "`"),
                            gr.skip(),
                        )
            rc = proc.wait()
            if rc == 0 and resolve_prequantized_checkpoint(config.model_dir, mode) is not None:
                yield (
                    gr.update(visible=True),
                    gr.update(value=f"**{mode.upper()}** model built successfully and is ready to use!"),
                    gr.update(value=True, interactive=False),
                )
            else:
                tail = " | ".join(last_lines) if last_lines else f"exit code {rc}"
                yield (
                    gr.update(visible=True),
                    gr.update(value=f"Build failed ({tail}). Ensure `models/4danyone/model.safetensors` is present."),
                    gr.skip(),
                )

        def dismiss_missing_quant():
            return gr.update(visible=False)

        def on_dgs_preset(preset):
            presets = {
                "low_vram": (20000, 1, 0.5, 0.0, 450000),
                "fast": (15000, 1, 0.5, 0.0, 800000),
                "balanced": (40000, 1, 0.75, 0.25, 1200000),
                "hq": (100000, 1, 1.0, 0.5, 1500000),
            }
            if preset not in presets:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
            steps, batch, scale, vgg, max_pts = presets[preset]
            return steps, batch, scale, vgg, max_pts

        def on_dgs_train(
            tab,
            steps,
            batch_size,
            image_scale,
            perceptual_weight,
            background_color,
            resume,
            mask_enabled=False,
            focus_enabled=False,
            focus_steps=5000,
            turbo_enabled=False,
            max_gaussians=1500000,
            xmin=-0.7,
            ymin=-0.1,
            zmin=-0.7,
            xmax=0.7,
            ymax=1.9,
            zmax=0.7,
        ):
            try:
                tab.dgs_viewer_suppressed = False
                coords = (float(xmin), float(ymin), float(zmin), float(xmax), float(ymax), float(zmax))
                box = coords if mask_enabled else None
                fbox = coords if focus_enabled else None
                manager.start_reconstruct(
                    steps=int(steps),
                    batch_size=int(batch_size),
                    image_scale=float(image_scale),
                    perceptual_weight=float(perceptual_weight),
                    background_color=str(background_color),
                    resume=bool(resume),
                    mask_box=box,
                    focus_box=fbox,
                    focus_steps=int(focus_steps or 5000),
                    temporal_chunk_frames=30 if turbo_enabled else 0,
                    temporal_overlap=6 if turbo_enabled else 0,
                    spatial_tiles=2 if turbo_enabled else 1,
                    max_gaussians=int(max_gaussians or 1500000),
                )
                return dgs_updates(tab, force=True, target_mode="dgs")
            except (*ERRORS, RuntimeError) as exc:
                return dgs_updates(tab, error_msg=str(exc), force=True)

        def on_dgs_stop(tab):
            manager.stop_reconstruct()
            return dgs_updates(tab, force=True)

        def on_dgs_view(tab):
            try:
                tab.dgs_viewer_suppressed = False
                manager.start_viewer()
                return dgs_updates(tab, force=True, target_mode="dgs")
            except (*ERRORS, RuntimeError) as exc:
                return dgs_updates(tab, error_msg=str(exc), force=True, target_mode="dgs")

        def on_dgs_stop_view(tab):
            tab.dgs_viewer_suppressed = True
            manager.stop_viewer()
            return dgs_updates(tab, force=True)

        def on_dgs_render(tab, trajectory, background):
            try:
                manager.start_render_video(kind=str(trajectory), background=str(background))
                return dgs_updates(tab, force=True)
            except (*ERRORS, RuntimeError) as exc:
                return dgs_updates(tab, error_msg=str(exc), force=True)

        def on_dgs_ply(tab, frame_index):
            try:
                ply_path = manager.export_ply_frame(int(frame_index or 0))
                return dgs_updates(tab, force=True, ply_path=str(ply_path))
            except (*ERRORS, RuntimeError) as exc:
                return dgs_updates(tab, error_msg=str(exc), force=True)

        def on_dgs_delete(tab):
            try:
                tab.dgs_viewer_suppressed = True
                manager.delete_dgs_output()
                tab.dgs_synced_project = None
                return dgs_updates(tab, force=True)
            except (*ERRORS, RuntimeError) as exc:
                return dgs_updates(tab, error_msg=str(exc), force=True)

        def on_viewport_mode(mode, tab):
            tab.viewport_mode = mode
            if mode == "dgs":
                tab.dgs_viewer_suppressed = False
                snap = manager.dgs_snapshot()
                if snap["has_model"] and not snap["viewer_running"] and manager.gsplat_available():
                    threading.Thread(target=manager.start_viewer, daemon=True).start()
                return {
                    session: tab,
                    dgs_viewport: gr.update(visible=True),
                }
            return {
                session: tab,
                dgs_viewport: gr.update(visible=False),
            }

        def _project_sync_outputs(tab, new_cfg, *, proj_key=None):
            pk = proj_key or manager.current_project_key()
            sk = manager.current_shot_key()
            return (
                tab,
                gr.update(choices=manager.list_projects(), value=pk),
                "" if pk == "__standalone__" else pk,
                gr.update(choices=manager.list_shots(pk), value=sk),
                new_cfg.output_dir.name,
                gr.update(choices=manager.available_source_videos(), value=str(new_cfg.video_path) if new_cfg.video_path else None),
                "",
                gr.update(value="scene"),
                gr.update(value="", visible=False),
            )

        def on_select_project_group(project_key, tab):
            try:
                shots = manager.list_shots(project_key)
                first_existing = next((val for _, val in shots if val != "__new__"), "__new__")
                new_cfg = manager.switch_task(first_existing, project_key=project_key)
                form.refresh_timing()
                fresh = Session()
                fresh.viewport_mode = "scene"
                return _project_sync_outputs(fresh, new_cfg, proj_key=project_key)
            except (*ERRORS, RuntimeError) as exc:
                return (
                    tab,
                    gr.update(choices=manager.list_projects()),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    html.escape(str(exc)),
                    gr.skip(),
                    gr.skip(),
                )

        def on_create_project(project_name, tab):
            try:
                created = manager.create_project(project_name)
                new_cfg = manager.switch_task("__new__", project_key=created)
                form.refresh_timing()
                fresh = Session()
                fresh.viewport_mode = "scene"
                return _project_sync_outputs(fresh, new_cfg, proj_key=created)
            except (*ERRORS, RuntimeError) as exc:
                return (
                    tab,
                    gr.update(choices=manager.list_projects()),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    html.escape(str(exc)),
                    gr.skip(),
                    gr.skip(),
                )

        def on_rename_project(project_key, new_name, tab):
            try:
                renamed = manager.rename_project(project_key, new_name)
                fresh = Session()
                fresh.viewport_mode = "scene"
                return _project_sync_outputs(fresh, manager.config, proj_key=renamed)
            except (*ERRORS, RuntimeError) as exc:
                return (
                    tab,
                    gr.update(choices=manager.list_projects()),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    html.escape(str(exc)),
                    gr.skip(),
                    gr.skip(),
                )

        def on_select_project(selection, project_key, tab):
            try:
                new_cfg = manager.switch_task(selection, project_key=project_key)
                form.refresh_timing()
                fresh = Session()
                fresh.viewport_mode = "scene"
                return _project_sync_outputs(fresh, new_cfg, proj_key=project_key)
            except (*ERRORS, RuntimeError) as exc:
                return (
                    tab,
                    gr.skip(),
                    gr.skip(),
                    gr.update(choices=manager.list_shots(project_key)),
                    gr.skip(),
                    gr.skip(),
                    html.escape(str(exc)),
                    gr.skip(),
                    gr.skip(),
                )

        def on_new_shot(project_key, shot_name, source_path, tab):
            try:
                new_cfg = manager.switch_task("__new__", source_video=source_path, project_key=project_key, shot_name=shot_name)
                form.refresh_timing()
                fresh = Session()
                fresh.viewport_mode = "scene"
                return _project_sync_outputs(fresh, new_cfg, proj_key=project_key)
            except (*ERRORS, RuntimeError) as exc:
                return (
                    tab,
                    gr.skip(),
                    gr.skip(),
                    gr.update(choices=manager.list_shots(project_key)),
                    gr.skip(),
                    gr.skip(),
                    html.escape(str(exc)),
                    gr.skip(),
                    gr.skip(),
                )

        def on_rename_shot(new_name, tab):
            try:
                new_cfg = manager.rename_shot(new_name)
                fresh = Session()
                fresh.viewport_mode = "scene"
                return _project_sync_outputs(fresh, new_cfg)
            except (*ERRORS, RuntimeError) as exc:
                return (
                    tab,
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    html.escape(str(exc)),
                    gr.skip(),
                    gr.skip(),
                )

        def on_select_source(source_path, project_key, shot_name, tab):
            if not source_path:
                return (tab, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
            try:
                new_cfg = manager.switch_task("__new__", source_video=source_path, project_key=project_key, shot_name=shot_name)
                form.refresh_timing()
                fresh = Session()
                fresh.viewport_mode = "scene"
                return _project_sync_outputs(fresh, new_cfg, proj_key=project_key)
            except (*ERRORS, RuntimeError) as exc:
                return (
                    tab,
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.update(value=str(manager.config.video_path) if manager.config.video_path else None),
                    html.escape(str(exc)),
                    gr.skip(),
                    gr.skip(),
                )

        def on_upload_source(file_obj, project_key, shot_name, tab):
            path = getattr(file_obj, "path", file_obj)
            if isinstance(file_obj, dict):
                path = file_obj.get("path")
            return on_select_source(str(path) if path else None, project_key, shot_name, tab)

        def poll_dgs(tab, current_vp_mode="scene"):
            return dgs_updates(tab, current_vp_mode=current_vp_mode)

        sidebar_mode.change(
            None,
            [sidebar_mode],
            None,
            js="""(mode) => {
                const inf = document.getElementById('inference-tab');
                const dgs = document.getElementById('dgs-tab');
                if (inf && dgs) {
                    inf.classList.toggle('tab-hidden', mode !== 'inference');
                    dgs.classList.toggle('tab-hidden', mode !== 'dgs');
                }
            }""",
            queue=False,
            show_progress="hidden",
            api_name=False,
        )

        def cancel_run():
            job = manager.current_job()
            message = manager.cancel(job.token if job else None)
            return {status: html.escape(str(message)), stop: gr.update(value="Stopping…", interactive=False)}

        events = dict(outputs=outputs, concurrency_id="space-controls", concurrency_limit=1, show_progress="hidden")
        space.load(initialize, session, **events)
        gr.on(
            [form.fields["layer_configs"].input],
            change_layout,
            [session, *form.inputs],
            trigger_mode="always_last",
            **events,
        )
        form.fields["start_time"].input(
            change_start,
            [session, *form.inputs],
            trigger_mode="always_last",
            **events,
        )
        form.fields["reference_video_paths"].change(
            change_references,
            [form.fields["reference_video_paths"]],
            outputs=[form.fields["enable_rcp"], status],
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        form.fields["quantization"].change(
            change_quantization,
            [form.fields["quantization"]],
            outputs=[form.fields["enable_turbo"], form.quant_missing_box, form.quant_missing_msg],
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        form.quant_build_btn.click(
            build_missing_quant_model,
            [form.fields["quantization"]],
            outputs=[form.quant_missing_box, form.quant_missing_msg, form.fields["enable_turbo"]],
            show_progress="hidden",
            api_name=False,
        )
        form.quant_dismiss_btn.click(
            dismiss_missing_quant,
            None,
            outputs=[form.quant_missing_box],
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        sidebar_mode.change(
            None,
            [sidebar_mode],
            None,
            js="""(mode) => {
                const inf = document.getElementById('inference-tab');
                const dgs = document.getElementById('dgs-tab');
                if (inf && dgs) {
                    inf.classList.toggle('tab-hidden', mode !== 'inference');
                    dgs.classList.toggle('tab-hidden', mode !== 'dgs');
                }
            }""",
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        nav_outputs = [
            session,
            project_selector,
            project_name_input,
            task_selector,
            shot_name_input,
            source_selector,
            status,
            viewport_mode,
            dgs_viewport,
        ]
        project_selector.change(
            on_select_project_group,
            [project_selector, session],
            outputs=nav_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        ).then(initialize, session, **events).then(
            poll_dgs, [session, viewport_mode], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False
        )
        create_project_btn.click(
            on_create_project,
            [project_name_input, session],
            outputs=nav_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        ).then(initialize, session, **events).then(
            poll_dgs, [session, viewport_mode], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False
        )
        rename_project_btn.click(
            on_rename_project,
            [project_selector, project_name_input, session],
            outputs=nav_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        ).then(initialize, session, **events).then(
            poll_dgs, [session, viewport_mode], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False
        )
        task_selector.change(
            on_select_project,
            [task_selector, project_selector, session],
            outputs=nav_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        ).then(initialize, session, **events).then(
            poll_dgs, [session, viewport_mode], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False
        )
        new_shot_btn.click(
            on_new_shot,
            [project_selector, shot_name_input, source_selector, session],
            outputs=nav_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        ).then(initialize, session, **events).then(
            poll_dgs, [session, viewport_mode], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False
        )
        rename_shot_btn.click(
            on_rename_shot,
            [shot_name_input, session],
            outputs=nav_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        ).then(initialize, session, **events).then(
            poll_dgs, [session, viewport_mode], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False
        )
        source_selector.change(
            on_select_source,
            [source_selector, project_selector, shot_name_input, session],
            outputs=nav_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        ).then(initialize, session, **events).then(
            poll_dgs, [session, viewport_mode], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False
        )
        source_upload.upload(
            on_upload_source,
            [source_upload, project_selector, shot_name_input, session],
            outputs=nav_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        ).then(initialize, session, **events).then(
            poll_dgs, [session, viewport_mode], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False
        )
        viewport_mode.change(
            on_viewport_mode,
            [viewport_mode, session],
            outputs=[session, dgs_viewport],
            js="""(mode, tab) => {
                const vp = document.getElementById('dgs-live-viewport');
                if (vp) vp.style.display = mode === 'dgs' ? 'block' : 'none';
                return [mode, tab];
            }""",
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        run.click(start_run, [session, *form.inputs], api_name="run", **events)
        stop.click(cancel_run, outputs=outputs, queue=False, api_name="stop")
        delete.click(delete_run, [delete, session, *form.inputs], api_name=False, **events)
        dgs_preset.change(
            on_dgs_preset,
            [dgs_preset],
            outputs=[dgs_steps, dgs_batch_size, dgs_image_scale, dgs_perceptual_weight, dgs_max_gaussians],
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        dgs_train_btn.click(
            on_dgs_train,
            [
                session,
                dgs_steps,
                dgs_batch_size,
                dgs_image_scale,
                dgs_perceptual_weight,
                dgs_background,
                dgs_resume,
                dgs_mask_box,
                dgs_focus_box,
                dgs_focus_steps,
                dgs_turbo_train,
                dgs_max_gaussians,
                dgs_box_xmin,
                dgs_box_ymin,
                dgs_box_zmin,
                dgs_box_xmax,
                dgs_box_ymax,
                dgs_box_zmax,
            ],
            outputs=dgs_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        dgs_stop_btn.click(on_dgs_stop, [session], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False)
        dgs_view_btn.click(on_dgs_view, [session], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False)
        dgs_stop_view_btn.click(on_dgs_stop_view, [session], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False)
        dgs_render_btn.click(
            on_dgs_render,
            [session, dgs_render_traj, dgs_render_bg],
            outputs=dgs_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        dgs_ply_btn.click(
            on_dgs_ply,
            [session, dgs_ply_frame],
            outputs=dgs_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        dgs_delete_btn.click(on_dgs_delete, [session], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False)
        timer.tick(
            follow_task,
            [session, *form.inputs],
            outputs=outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        hw_timer.tick(
            get_live_metrics_dict,
            outputs=system_monitor,
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        dgs_timer.tick(
            poll_dgs,
            [session, viewport_mode],
            outputs=dgs_outputs,
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        space.load(poll_dgs, [session, viewport_mode], outputs=dgs_outputs, queue=False, show_progress="hidden", api_name=False)
        space.load(
            None,
            None,
            None,
            js="""() => {
                if (window.__dgsLogAutoscrollInit) return;
                window.__dgsLogAutoscrollInit = true;
                let follow = true;
                let lastVal = "";
                let bound = null;
                let boundCollapseBtn = null;
                let lastBoxSig = "";
                let boundIframe = null;
                let boundSourceDrop = null;
                let dgsTabScroll = 0;
                let boundDgsTab = null;
                function readBoxState() {
                    const cb = document.querySelector('#dgs-mask-box-toggle input[type="checkbox"]');
                    const fcb = document.querySelector('#dgs-focus-box-toggle input[type="checkbox"]');
                    const maskEnabled = !!(cb && cb.checked);
                    const focusEnabled = !!(fcb && fcb.checked);
                    const enabled = maskEnabled || focusEnabled;
                    const mode = focusEnabled ? 'focus' : 'mask';
                    const nums = [...document.querySelectorAll('#dgs-mask-box-panel input[type="number"]')];
                    const v = nums.map(el => Number(el.value));
                    const bounds = v.length === 6 && v.every(Number.isFinite) ? [v[0], v[2], v[4], v[1], v[3], v[5]] : [-0.7, -0.1, -0.7, 0.7, 1.9, 0.7];
                    return { enabled, mode, bounds };
                }
                function pushBoxToIframe(force) {
                    const iframe = document.getElementById('dgs-live-iframe');
                    if (!iframe || !iframe.contentWindow) return;
                    const st = readBoxState();
                    const sig = JSON.stringify(st);
                    if (force || sig !== lastBoxSig) {
                        lastBoxSig = sig;
                        iframe.contentWindow.postMessage({ type: 'mask_box_sync', enabled: st.enabled, mode: st.mode, bounds: st.bounds }, '*');
                    }
                }
                window.addEventListener('message', event => {
                    const msg = event.data;
                    if (!msg || msg.type !== 'mask_box_update' || !Array.isArray(msg.bounds) || msg.bounds.length !== 6) return;
                    const nums = [...document.querySelectorAll('#dgs-mask-box-panel input[type="number"]')];
                    if (nums.length !== 6) return;
                    const mapped = [msg.bounds[0], msg.bounds[3], msg.bounds[1], msg.bounds[4], msg.bounds[2], msg.bounds[5]];
                    for (let i = 0; i < 6; i++) {
                        const val = String(Number(mapped[i]).toFixed(2));
                        if (nums[i].value !== val) {
                            nums[i].value = val;
                            nums[i].dispatchEvent(new Event('input', { bubbles: true }));
                            nums[i].dispatchEvent(new Event('change', { bubbles: true }));
                        }
                    }
                    lastBoxSig = JSON.stringify({ enabled: true, bounds: msg.bounds.map(Number) });
                });
                function sync() {
                    const iframe = document.getElementById('dgs-live-iframe');
                    if (iframe && iframe !== boundIframe) {
                        boundIframe = iframe;
                        iframe.addEventListener('load', () => pushBoxToIframe(true));
                        setTimeout(() => pushBoxToIframe(true), 400);
                    }
                    pushBoxToIframe(false);
                    const uploadEl = document.getElementById('source-upload-btn');
                    if (uploadEl && uploadEl !== boundSourceDrop) {
                        boundSourceDrop = uploadEl;
                        const dropTargets = [uploadEl, document.getElementById('source-selector')].filter(Boolean);
                        for (const target of dropTargets) {
                            target.addEventListener('dragenter', e => {
                                e.preventDefault();
                                uploadEl.classList.add('drag-over');
                            });
                            target.addEventListener('dragover', e => {
                                e.preventDefault();
                                uploadEl.classList.add('drag-over');
                            });
                            target.addEventListener('dragleave', e => {
                                if (!target.contains(e.relatedTarget)) {
                                    uploadEl.classList.remove('drag-over');
                                }
                            });
                            target.addEventListener('drop', e => {
                                e.preventDefault();
                                uploadEl.classList.remove('drag-over');
                                const files = e.dataTransfer && e.dataTransfer.files;
                                if (!files || !files.length) return;
                                const input = uploadEl.querySelector('input[type="file"]');
                                if (!input) return;
                                const dt = new DataTransfer();
                                dt.items.add(files[0]);
                                input.files = dt.files;
                                input.dispatchEvent(new Event('change', { bubbles: true }));
                            });
                        }
                    }
                    const btn = document.getElementById('data-collapse-btn');
                    const panel = document.getElementById('task-panel');
                    if (btn && panel && btn !== boundCollapseBtn) {
                        boundCollapseBtn = btn;
                        const saved = localStorage.getItem('4danyone_data_collapsed') === '1';
                        panel.classList.toggle('collapsed', saved);
                        btn.setAttribute('aria-expanded', String(!saved));
                        btn.textContent = saved ? '▸' : '▾';
                        btn.addEventListener('click', () => {
                            const collapsed = panel.classList.toggle('collapsed');
                            btn.setAttribute('aria-expanded', String(!collapsed));
                            btn.textContent = collapsed ? '▸' : '▾';
                            localStorage.setItem('4danyone_data_collapsed', collapsed ? '1' : '0');
                        });
                    }
                    const dgsTab = document.getElementById('dgs-tab');
                    if (dgsTab) {
                        if (dgsTab !== boundDgsTab) {
                            boundDgsTab = dgsTab;
                            dgsTab.addEventListener('scroll', () => {
                                dgsTabScroll = dgsTab.scrollTop;
                            }, { passive: true });
                        } else if (dgsTabScroll > 20 && dgsTab.scrollTop === 0) {
                            dgsTab.scrollTop = dgsTabScroll;
                        }
                    }
                    const ta = document.querySelector('#dgs-log textarea');
                    if (!ta) return;
                    if (ta !== bound) {
                        bound = ta;
                        follow = true;
                        lastVal = ta.value || "";
                        ta.addEventListener('scroll', () => {
                            follow = ta.scrollHeight - ta.scrollTop - ta.clientHeight < 40;
                        });
                        ta.scrollTop = ta.scrollHeight;
                    }
                    const val = ta.value || "";
                    if (val !== lastVal) {
                        lastVal = val;
                        if (follow) {
                            ta.scrollTop = ta.scrollHeight;
                            requestAnimationFrame(() => {
                                if (follow) ta.scrollTop = ta.scrollHeight;
                            });
                        }
                    }
                }
                setInterval(sync, 300);
            }""",
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
    return space
