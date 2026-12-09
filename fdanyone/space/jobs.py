from __future__ import annotations

import codecs
import concurrent.futures
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

from fdanyone.errors import ConfigurationError, FourDAnyoneError
from fdanyone.io import lock_output, remove_tree, resolve_output_path, sha256_file
from fdanyone.output_directory import OutputDirectory
from fdanyone.run_request import REQUEST_FILE, read_run_request, save_run_request
from fdanyone.space.monitor import RunMonitor
from fdanyone.space.previews import PreviewLoader
from fdanyone.space.settings import complete_options
from fdanyone.space.source import probe_input
from fdanyone.space.task import SavedTask, SpaceConfig, ensure_new_output, read_task, saved_request, source_matches

FINISHED = {"complete", "failed", "cancelled"}
REPOSITORY = Path(__file__).resolve().parents[2]

@dataclass
class Job:
    token: str
    directory: Path
    output_dir: Path
    options: dict
    state: str = "queued"
    message: str = "Preparing Inference"
    started: float = field(default_factory=time.monotonic)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    future: concurrent.futures.Future | None = None
    finished: float | None = None
    monitor: RunMonitor = field(default_factory=RunMonitor)

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise concurrent.futures.CancelledError

def stop_process_group(process: subprocess.Popen, grace_seconds: float = 3.0) -> None:
    if os.name != "posix":
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        with suppress(OSError):
            process.kill()
        process.wait()
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            process.wait()
            return
        time.sleep(0.05)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()

def _find_open_port(start_port: int = 7862, max_tries: int = 30) -> int:
    for candidate in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
                return candidate
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])

class JobManager:

    def __init__(self, config: SpaceConfig):
        if config.video_path is None and (config.output_dir / REQUEST_FILE).is_file():
            options = saved_request(config.output_dir)["options"]
            config = replace(
                config,
                video_path=Path(options["video_path"]),
                reference_video_paths=tuple(Path(path) for path in options.get("reference_video_paths") or ()),
            )
        self.config = config
        self.revision = 0
        self.job: Job | None = None
        self.lock = threading.RLock()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self.closed = False
        self.previews = PreviewLoader()
        self._dgs_lock = threading.RLock()
        self._dgs_proc: subprocess.Popen | None = None
        self._dgs_cancel = threading.Event()
        self._dgs_state = "idle"
        self._dgs_message = ""
        self._dgs_thread: threading.Thread | None = None
        self._viewer_proc: subprocess.Popen | None = None
        self._viewer_url: str | None = None
        self._dgs_started_ns: int = 0

    def current_job(self) -> Job | None:
        with self.lock:
            return self.job

    def record(self) -> SavedTask | None:
        with self.lock:
            directory = self.config.output_dir
            if not (directory / REQUEST_FILE).exists():
                return None
            return read_task(directory, self.config.cache_dir)

    def signature(self) -> list:
        with self.lock:
            return [self.revision, self.job.state if self.job else None]

    def deletion_key(self) -> list:
        with self.lock:
            return [self.revision, sha256_file(self.config.output_dir / REQUEST_FILE)]

    def delete_output(self, expected: list) -> None:

        with self.lock:
            if self.closed or self.job and self.job.state not in FINISHED:
                raise ConfigurationError("Wait for inference to stop before deleting its output.")
            output = resolve_output_path(self.config.output_dir)
            if output != self.config.output_dir or output.is_symlink() or not output.is_dir():
                raise ConfigurationError("The output directory changed. Reload the Space before deleting it.")
            with lock_output(output):
                if expected != self.deletion_key():
                    raise ConfigurationError("The task changed. Review its current state before deleting output.")
                record = self.record()
                if record is None or record.complete:
                    raise ConfigurationError("Only unfinished task output can be deleted in the Space.")
                protected = [
                    REPOSITORY,
                    self.config.video_path,
                    *self.config.reference_video_paths,
                    *(Path(path) for path in record.options["reference_video_paths"] or []),
                    self.config.cache_dir,
                    self.config.model_dir,
                    self.config.gvhmr_root,
                    *(
                        Path(record.options[key])
                        for key in ("video_path", "model_dir", "gvhmr_root", "checkpoint_path", "mhr70_regressor_path")
                        if record.options.get(key)
                    ),
                ]
                if any(path.resolve().is_relative_to(output) for path in protected):
                    raise ConfigurationError(
                        "Cannot delete an output folder containing input videos, models, code or cache."
                    )
                self.previews.discard_all(wait=True)
                remove_tree(output)
                self.job = None
                self.revision += 1

    def resume(self, overrides: dict | None = None) -> Job:
        with self.lock:
            record = self.record()
            if record and record.complete:
                raise ConfigurationError("This result is complete.")
            if not record or not record.resumable:
                raise ConfigurationError("Cannot resume: the saved settings or original source video are unavailable.")
            options = dict(record.options)
            if overrides:
                for key in (
                    "attention_backend",
                    "quantization",
                    "cpu_offload",
                    "cross_view_offload",
                    "enable_turbo",
                    "enable_rcp",
                    "enable_tcr",
                    "tiled_vae",
                ):
                    if key in overrides and overrides[key] is not None:
                        options[key] = overrides[key]
            return self.submit(options, resume=True)

    def submit(self, options: dict, *, resume: bool = False) -> Job:
        from fdanyone.assets import SMPLX_MODEL

        options = complete_options(
            {
                "model_dir": str(self.config.model_dir),
                "gvhmr_root": str(self.config.gvhmr_root),
                "gpu_ids": self.config.gpu_ids,
                "attention_backend": self.config.attention_backend,
                **options,
            }
        )
        model_dir = Path(options["model_dir"]).expanduser().resolve()
        gvhmr_root = Path(options["gvhmr_root"]).expanduser().resolve()
        if not (model_dir / SMPLX_MODEL).is_file():
            raise ConfigurationError(
                "SMPL-X is not installed. Run python scripts/download_smplx.py "
                "in the terminal with the same model directory, then try again."
            )
        source = Path(options["video_path"]).resolve()
        probe_input(source, options["start_time"], options["target_fps"])
        with self.lock:
            if self.closed:
                raise ConfigurationError("The Space is shutting down.")
            current = self.current_job()
            if current and current.state not in FINISHED:
                raise ConfigurationError("This task already has an active inference run.")
            output_dir = resolve_output_path(self.config.output_dir)
            output_dir.parent.mkdir(parents=True, exist_ok=True)
            with lock_output(output_dir):
                if not resume:
                    ensure_new_output(output_dir)
                else:
                    OutputDirectory(output_dir).validate_available()
                previous = read_run_request(output_dir)
                if previous and not source_matches(source, previous["source"], self.config.cache_dir):
                    raise ConfigurationError("The source video differs from the saved request.")
                token = uuid.uuid4().hex
                directory = self.config.cache_dir / "jobs" / token
                directory.mkdir(parents=True)
                gpu_ids = options["gpu_ids"]
                payload = {
                    **options,
                    "video_path": str(source),
                    "output_dir": str(output_dir),
                    "model_dir": str(model_dir),
                    "gvhmr_root": str(gvhmr_root),
                    "gpu_ids": list(gpu_ids) if gpu_ids is not None else None,
                }
                save_run_request(output_dir, payload, space_job=str(directory))

                (directory / "request.json").write_text(json.dumps(payload) + "\n")
            job = Job(token, directory, output_dir, payload)
            self.job = job
            self.revision += 1
            job.future = self.executor.submit(self._run, job)
            return job

    def get(self, token: str) -> Job:
        with self.lock:
            if self.job is None or self.job.token != token:
                raise ConfigurationError("This run is no longer available. Start a new run.")
            return self.job

    def cancel(self, token: str | None) -> str:
        if not token:
            return "No active run."
        with self.lock:
            job = self.get(token)
            if job.state in FINISHED:
                return job.message
            job.cancel_event.set()
            if job.future is not None and job.future.cancel():
                job.state, job.message = "cancelled", "Stopped. Resume inference or delete the saved output."
                job.finished = time.monotonic()
            else:
                job.message = "Stopping the inference workers…"
            return job.message

    def snapshot(self, token: str) -> dict:
        with self.lock:
            job = self.get(token)
            elapsed = (job.finished or time.monotonic()) - job.started
            return {
                "state": job.state,
                "message": job.message,
                "elapsed": elapsed,
                "output_dir": job.output_dir,
                "monitor": job.monitor.payload(
                    token=token,
                    name=job.output_dir.name,
                    state=job.state,
                    message=job.message,
                    elapsed=elapsed,
                    log_path=job.directory / "inference.log",
                    stopping=job.cancel_event.is_set(),
                ),
            }

    def monitor(self, record: SavedTask | None) -> dict | None:

        with self.lock:
            job = self.current_job()
            if job is not None:
                return self.snapshot(job.token)["monitor"]
        if not record or record.log_dir is None:
            return None
        directory = record.log_dir.resolve()
        if not directory.is_relative_to((self.config.cache_dir / "jobs").resolve()):
            return None
        try:
            request = json.loads((directory / "request.json").read_text())
            if Path(request["output_dir"]).resolve() != record.directory.resolve():
                return None
            if not (directory / "inference.log").is_file():
                return None
            status = json.loads((directory / "status.json").read_text())
        except (OSError, ValueError, KeyError):
            return None
        monitor = RunMonitor()
        monitor.status(status)
        state = "complete" if record.complete else "failed" if status.get("error") else "cancelled"
        return monitor.payload(
            token=directory.name,
            name=record.directory.name,
            state=state,
            message=status.get("message", ""),
            elapsed=status.get("summary", {}).get("total_pipeline_elapsed_seconds"),
            log_path=directory / "inference.log",
        )

    def _update(self, job: Job, **fields) -> None:
        with self.lock:
            for name, value in fields.items():
                setattr(job, name, value)
            if fields.get("state") in FINISHED and job.finished is None:
                job.finished = time.monotonic()

    def _status(self, job: Job, status: dict) -> None:
        with self.lock:
            job.message = status["message"]
            job.monitor.status(status)

    def _command(self, request: Path) -> list[str]:
        return [sys.executable, "-u", "-m", "fdanyone.space.worker", str(request)]

    def _run(self, job: Job) -> None:
        process = None
        try:
            job.check_cancelled()
            request = job.directory / "request.json"
            self._update(job, state="running", message="Starting inference")
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(REPOSITORY)
            environment.pop("PYTHONHOME", None)

            environment.setdefault("OMP_NUM_THREADS", "8")
            environment["PYTHONUNBUFFERED"] = "1"
            environment["PYTHONIOENCODING"] = "utf-8"
            with (job.directory / "inference.log").open("w", encoding="utf-8", newline="") as log:
                process = subprocess.Popen(
                    self._command(request),
                    cwd=REPOSITORY,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    bufsize=0,
                    start_new_session=True,
                )
                stdout_fd = process.stdout.fileno()

                def _stream():
                    decoder = codecs.getincrementaldecoder("utf-8")("replace")
                    try:
                        while True:
                            raw = os.read(stdout_fd, 4096)
                            if not raw:
                                break
                            text = decoder.decode(raw, final=False)
                            if not text:
                                continue
                            try:
                                log.write(text)
                                log.flush()
                            except Exception:
                                pass
                            try:
                                sys.stdout.write(text)
                                sys.stdout.flush()
                            except Exception:
                                pass
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            with suppress(Exception):
                                log.write(tail)
                                log.flush()
                            with suppress(Exception):
                                sys.stdout.write(tail)
                                sys.stdout.flush()
                    except Exception:
                        pass

                stream_thread = threading.Thread(target=_stream, daemon=True)
                stream_thread.start()

                try:
                    while process.poll() is None:
                        job.check_cancelled()
                        try:
                            status = json.loads((job.directory / "status.json").read_text())
                        except (OSError, ValueError):
                            pass
                        else:
                            self._status(job, status)
                        job.cancel_event.wait(0.3)
                finally:
                    if process.poll() is None:
                        stop_process_group(process)
                    stream_thread.join(timeout=5.0)
                    with suppress(Exception):
                        process.stdout.close()
            job.check_cancelled()
            if process.returncode:

                stop_process_group(process)
                try:
                    status = json.loads((job.directory / "status.json").read_text())
                except (OSError, ValueError, KeyError):
                    status = {}
                if status.get("error") and status.get("message"):
                    message = status["message"]
                else:
                    message = f"Inference exited with code {process.returncode}. See the run log."
                    if status.get("message"):
                        message += f" Last stage: {status['message']}."
                raise FourDAnyoneError(message)
            from fdanyone.space.viewer import read_result

            read_result(job.output_dir)
            job.check_cancelled()
            self._update(job, state="complete", message="Complete")
        except concurrent.futures.CancelledError:
            if process is not None:
                stop_process_group(process)
            self._update(job, state="cancelled", message="Stopped. Resume inference or delete the saved output.")
        except Exception as exc:
            if process is not None and process.poll() is None:
                stop_process_group(process)
            self._update(job, state="failed", message=f"Failed: {exc}")

    def gsplat_available(self) -> bool:
        return importlib.util.find_spec("gsplat") is not None

    @property
    def dgs_output_dir(self) -> Path:
        return self.config.output_dir / "4dgs"

    @property
    def dgs_preview_checkpoint(self) -> Path | None:
        checkpoints = self.dgs_output_dir / "checkpoints"
        candidates = [path for name in ("latest.npz", "preview.npz") if (path := checkpoints / name).is_file()]
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime_ns)

    def _safe_name(self, raw: str, fallback: str = "item") -> str:
        cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (raw or "").strip())
        cleaned = cleaned.strip(". ")
        if not cleaned or cleaned in (".", ".."):
            return fallback
        return cleaned[:80]

    def _outputs_root(self) -> Path:
        root = REPOSITORY / "outputs"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _is_run_dir(self, path: Path) -> bool:
        return (path / REQUEST_FILE).is_file() or (path / "metadata.json").is_file()

    def _is_project_dir(self, path: Path) -> bool:
        if not path.is_dir() or path.name.startswith(".") or path.name == "space":
            return False
        if (path / ".4danyone-project.json").is_file():
            return True
        if self._is_run_dir(path):
            return False
        return any(child.is_dir() and not child.name.startswith(".") for child in path.iterdir())

    def current_project_key(self) -> str:
        root = self._outputs_root().resolve()
        out = self.config.output_dir.resolve()
        if out.is_relative_to(root):
            rel = out.relative_to(root)
            if len(rel.parts) >= 2:
                return rel.parts[0]
        return "__standalone__"

    def current_shot_key(self) -> str:
        root = self._outputs_root().resolve()
        out = self.config.output_dir.resolve()
        if out.exists() and out.is_relative_to(root):
            return out.relative_to(root).as_posix()
        if out.exists() and self._is_run_dir(out):
            return out.name
        return "__new__"

    def list_projects(self) -> list[tuple[str, str]]:
        root = self._outputs_root()
        choices: list[tuple[str, str]] = [("Standalone Runs", "__standalone__")]
        projects = [p for p in root.iterdir() if self._is_project_dir(p)]
        projects.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for proj in projects:
            shots = [c for c in proj.iterdir() if c.is_dir() and not c.name.startswith(".")]
            choices.append((f"{proj.name} ({len(shots)} shots)", proj.name))
        return choices

    def _shot_badge_label(self, path: Path) -> str:
        badges = []
        task = None
        with suppress(Exception):
            task = read_task(path, self.config.cache_dir)
        if task and task.complete:
            views = task.options.get("views_per_layer", 0) * len(task.options.get("layer_pitches", []))
            if task.options.get("layer_configs"):
                views = sum(int(layer["views"]) for layer in task.options["layer_configs"])
            badges.append(f"Complete · {views}v")
        elif (path / "metadata.json").is_file():
            badges.append("Complete")
        elif (path / ".4danyone-request.json").is_file():
            badges.append("Saved Config")
        else:
            badges.append("Empty")
        dgs_dir = path / "4dgs"
        if (dgs_dir / "render" / "rgb.mp4").is_file():
            badges.append("4DGS Done")
        elif (dgs_dir / "checkpoints" / "latest.npz").is_file() or (dgs_dir / "checkpoints" / "preview.npz").is_file():
            badges.append("4DGS Live")
        return f"{path.name} ({' · '.join(badges)})"

    def list_shots(self, project_key: str | None = None) -> list[tuple[str, str]]:
        root = self._outputs_root()
        key = project_key or self.current_project_key()
        choices: list[tuple[str, str]] = [("New Shot (Next Timestamp)", "__new__")]
        if key == "__standalone__":
            entries = [
                p
                for p in root.iterdir()
                if p.is_dir() and not p.name.startswith(".") and p.name != "space" and not self._is_project_dir(p)
            ]
        else:
            proj_dir = root / key
            entries = (
                [p for p in proj_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
                if proj_dir.is_dir()
                else []
            )
        entries.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
        seen_current = False
        for path in entries:
            if path.resolve() == self.config.output_dir.resolve():
                seen_current = True
            rel = path.relative_to(root).as_posix()
            choices.append((self._shot_badge_label(path), rel))
        if not seen_current and self.current_project_key() == key:
            choices.insert(1, (f"{self.config.output_dir.name} (Current · New)", "__new__"))
        return choices

    def list_outputs(self) -> list[tuple[str, str]]:
        return self.list_shots(self.current_project_key())

    def create_project(self, project_name: str) -> str:
        safe = self._safe_name(project_name, fallback="")
        if not safe:
            raise ConfigurationError("Enter a valid project name.")
        proj_dir = self._outputs_root() / safe
        if self._is_run_dir(proj_dir):
            raise ConfigurationError("A standalone run with that name already exists.")
        proj_dir.mkdir(parents=True, exist_ok=True)
        marker = proj_dir / ".4danyone-project.json"
        if not marker.exists():
            marker.write_text(json.dumps({"name": safe}) + "\n", encoding="utf-8")
        return safe

    def _rewrite_saved_output_dir(self, run_dir: Path) -> None:
        req_file = run_dir / REQUEST_FILE
        if not req_file.is_file():
            return
        with suppress(OSError, ValueError, KeyError):
            payload = json.loads(req_file.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("options"), dict):
                payload["options"]["output_dir"] = str(run_dir)
                req_file.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            job_dir = payload.get("space_job") if isinstance(payload, dict) else None
            if job_dir:
                jreq = Path(job_dir) / "request.json"
                if jreq.is_file():
                    jdata = json.loads(jreq.read_text(encoding="utf-8"))
                    if isinstance(jdata, dict):
                        jdata["output_dir"] = str(run_dir)
                        jreq.write_text(json.dumps(jdata) + "\n", encoding="utf-8")

    def rename_project(self, project_key: str, new_name: str) -> str:
        with self.lock:
            if self.job and self.job.state not in FINISHED:
                raise ConfigurationError("Stop running inference before renaming the project.")
        with self._dgs_lock:
            if self._dgs_state == "running":
                raise ConfigurationError("Stop 4DGS training before renaming the project.")
        if not project_key or project_key == "__standalone__":
            raise ConfigurationError("Select a named project to rename.")
        safe = self._safe_name(new_name, fallback="")
        if not safe:
            raise ConfigurationError("Enter a valid project name.")
        root = self._outputs_root()
        old_dir = (root / project_key).resolve()
        new_dir = (root / safe).resolve()
        if not old_dir.is_dir():
            raise ConfigurationError("Project folder does not exist.")
        if old_dir == new_dir:
            return safe
        if new_dir.exists():
            raise ConfigurationError(f"Project '{safe}' already exists.")
        self.stop_viewer()
        old_dir.rename(new_dir)
        marker = new_dir / ".4danyone-project.json"
        if marker.is_file():
            marker.write_text(json.dumps({"name": safe}) + "\n", encoding="utf-8")
        for child in new_dir.iterdir():
            if child.is_dir() and self._is_run_dir(child):
                self._rewrite_saved_output_dir(child)
        with self.lock:
            if self.config.output_dir.resolve().is_relative_to(old_dir):
                rel = self.config.output_dir.resolve().relative_to(old_dir)
                self.config = replace(self.config, output_dir=new_dir / rel)
                self.revision += 1
        return safe

    def rename_shot(self, new_name: str) -> SpaceConfig:
        with self.lock:
            if self.job and self.job.state not in FINISHED:
                raise ConfigurationError("Stop running inference before renaming the shot.")
        with self._dgs_lock:
            if self._dgs_state == "running":
                raise ConfigurationError("Stop 4DGS training before renaming the shot.")
        safe = self._safe_name(new_name, fallback="")
        if not safe:
            raise ConfigurationError("Enter a valid shot name.")
        old_dir = self.config.output_dir.resolve()
        new_dir = (old_dir.parent / safe).resolve()
        if old_dir == new_dir:
            return self.config
        if new_dir.exists():
            raise ConfigurationError(f"Shot '{safe}' already exists.")
        self.stop_viewer()
        if old_dir.exists():
            old_dir.rename(new_dir)
            self._rewrite_saved_output_dir(new_dir)
        new_cfg = replace(self.config, output_dir=new_dir)
        with self.lock:
            self.config = new_cfg
            self.revision += 1
        return new_cfg

    def available_source_videos(self) -> list[tuple[str, str]]:
        candidates: list[Path] = []
        for folder in (REPOSITORY / "data" / "source", REPOSITORY / "data", REPOSITORY / "examples"):
            if folder.is_dir():
                for ext in ("*.mp4", "*.mkv", "*.mov", "*.avi", "*.webm"):
                    candidates.extend(folder.glob(ext))
        seen: set[Path] = set()
        items: list[tuple[str, str]] = []
        for path in [self.config.video_path, *sorted(candidates)]:
            if not path:
                continue
            resolved = Path(path).resolve()
            if resolved in seen or not resolved.is_file():
                continue
            seen.add(resolved)
            try:
                label = str(resolved.relative_to(REPOSITORY).as_posix())
            except ValueError:
                label = f"{resolved.name} ({resolved})"
            items.append((label, str(resolved)))
        return items

    def switch_task(
        self,
        selection: str,
        source_video: str | None = None,
        *,
        project_key: str | None = None,
        shot_name: str | None = None,
    ) -> SpaceConfig:
        from fdanyone.space.task import ensure_example_video, resolve_task

        with self.lock:
            if self.job and self.job.state not in FINISHED:
                raise ConfigurationError("Stop the running inference before switching projects.")
        with self._dgs_lock:
            if self._dgs_state == "running":
                raise ConfigurationError("Stop 4DGS training before switching projects.")
        self.stop_viewer()
        root = self._outputs_root().resolve()
        active_project = project_key if project_key is not None else self.current_project_key()
        if selection == "__new__" or not selection:
            selected_video = Path(source_video).expanduser().resolve() if source_video else self.config.video_path
            if selected_video is None:
                raise ConfigurationError("Choose a source video before starting a new shot.")
            source, default_dest = resolve_task(selected_video, None)
            if active_project and active_project != "__standalone__":
                proj_dir = (root / self._safe_name(active_project)).resolve()
                proj_dir.mkdir(parents=True, exist_ok=True)
                marker = proj_dir / ".4danyone-project.json"
                if not marker.exists():
                    marker.write_text(json.dumps({"name": proj_dir.name}) + "\n", encoding="utf-8")
                stem = self._safe_name(shot_name, fallback=default_dest.name) if shot_name else default_dest.name
                destination = resolve_output_path(proj_dir / stem)
                ensure_new_output(destination)
                ensure_example_video(source)
            elif shot_name and shot_name.strip():
                stem = self._safe_name(shot_name, fallback=default_dest.name)
                destination = resolve_output_path(root / stem)
                ensure_new_output(destination)
                ensure_example_video(source)
            else:
                destination = default_dest
            video_arg = source
            ref_paths = ()
        else:
            output_target = (root / selection).resolve()
            if not output_target.is_relative_to(root):
                raise ConfigurationError("Invalid shot path.")
            source, destination = resolve_task(None, output_target)
            saved = None
            with suppress(Exception):
                saved = read_task(destination, self.config.cache_dir)
            if source_video:
                video_arg = Path(source_video).expanduser().resolve()
            elif saved is not None and saved.source is not None:
                video_arg = saved.source
            else:
                video_arg = self.config.video_path
            if saved is not None and saved.options.get("reference_video_paths"):
                ref_paths = tuple(Path(p).expanduser().resolve() for p in saved.options["reference_video_paths"])
            else:
                ref_paths = ()
        new_config = SpaceConfig(
            output_dir=destination,
            cache_dir=self.config.cache_dir,
            model_dir=self.config.model_dir,
            gvhmr_root=self.config.gvhmr_root,
            gpu_ids=self.config.gpu_ids,
            attention_backend=self.config.attention_backend,
            video_path=video_arg,
            reference_video_paths=ref_paths,
        )
        with self.lock:
            self.job = None
            self.config = new_config
            self.revision += 1
        with self._dgs_lock:
            self._dgs_state = "idle"
            self._dgs_message = ""
        return new_config

    @property
    def dgs_log_path(self) -> Path:
        root = self._outputs_root().resolve()
        out = self.config.output_dir.resolve()
        slug = re.sub(r"[^\w-]", "_", out.relative_to(root).as_posix()) if out.is_relative_to(root) else out.name
        return self.config.cache_dir / "4dgs_logs" / f"{slug}.log"

    def _read_dgs_log_tail(self, max_lines: int = 80) -> str:
        path = self.dgs_log_path
        if not path.is_file():
            return ""
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                return "".join(deque(handle, maxlen=max_lines)).strip()
        except OSError:
            return ""

    def _read_dgs_progress(self) -> str:
        history = self.read_dgs_history(limit=1)
        if not history:
            return ""
        row = history[-1]
        step = row.get("step")
        loss = row.get("loss")
        points = row.get("points")
        psnr = row.get("psnr")
        if step is not None and loss is not None and points is not None:
            psnr_part = f" · PSNR {psnr:.2f} dB" if psnr is not None else ""
            return f"Step {step:,} · Loss {loss:.4f}{psnr_part} · {points:,} Gaussians"
        return ""

    def read_dgs_config(self) -> dict | None:
        path = self.dgs_output_dir / "config.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def read_dgs_history(self, limit: int = 80) -> list[dict]:
        jsonl = self.dgs_output_dir / "train.jsonl"
        if not jsonl.is_file():
            return []
        try:
            with jsonl.open("r", encoding="utf-8", errors="replace") as handle:
                last_lines = deque(handle, maxlen=limit)
            rows = []
            for line in last_lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        rows.append(row)
                except ValueError:
                    continue
            return rows
        except OSError:
            return []

    def dgs_snapshot(self) -> dict:
        record = self.record()
        inference_complete = bool(record and record.complete)
        dgs_dir = self.dgs_output_dir
        has_model = self.dgs_preview_checkpoint is not None
        if has_model and getattr(self, "_dgs_started_ns", 0) > 0:
            ckpt = self.dgs_preview_checkpoint
            if ckpt is not None and ckpt.stat().st_mtime_ns < self._dgs_started_ns:
                has_model = False
        render_mp4 = dgs_dir / "render" / "rgb.mp4"
        has_render = render_mp4.is_file()
        with self._dgs_lock:
            if self._viewer_proc is not None and self._viewer_proc.poll() is not None:
                self._viewer_proc = None
                self._viewer_url = None
            viewer_url = self._viewer_url
            viewer_running = self._viewer_proc is not None
            state = self._dgs_state
            message = self._dgs_message
        return {
            "inference_complete": inference_complete,
            "state": state,
            "running": state == "running",
            "message": message,
            "progress": self._read_dgs_progress(),
            "history": self.read_dgs_history(),
            "dgs_config": self.read_dgs_config(),
            "has_model": has_model,
            "render_video": str(render_mp4) if has_render else None,
            "viewer_running": viewer_running,
            "viewer_url": viewer_url,
            "log": self._read_dgs_log_tail(),
            "output_dir": str(dgs_dir),
        }

    def start_reconstruct(
        self,
        *,
        steps: int,
        batch_size: int,
        image_scale: float,
        perceptual_weight: float,
        background_color: str,
        resume: bool,
        mask_box: tuple[float, float, float, float, float, float] | None = None,
        focus_box: tuple[float, float, float, float, float, float] | None = None,
        focus_steps: int = 5000,
        temporal_chunk_frames: int = 0,
        temporal_overlap: int = 6,
        spatial_tiles: int = 1,
        max_gaussians: int | None = None,
    ) -> None:
        with self.lock:
            if self.closed:
                raise ConfigurationError("The Space is shutting down.")
            current = self.current_job()
            if current and current.state not in FINISHED:
                raise ConfigurationError("Wait for inference to finish before starting 4DGS reconstruction.")
            record = self.record()
            if not record or not record.complete:
                raise ConfigurationError("Complete inference first so camera poses and videos are ready for 4DGS.")
        if importlib.util.find_spec("gsplat") is None:
            raise ConfigurationError(
                "gsplat is not installed in python_runtime (building gsplat requires CUDA Toolkit 12.8 matching PyTorch 2.7+cu128)."
            )
        if focus_box is not None:
            resume = True
        if not resume:
            self.stop_viewer()
        with self._dgs_lock:
            if self._dgs_state == "running":
                raise ConfigurationError("4DGS reconstruction is already running.")
            self._dgs_cancel.clear()
            self._dgs_state = "running"
            self._dgs_message = "Starting 4DGS reconstruction..."
            self._dgs_started_ns = 0 if resume else time.time_ns()
            log_path = self.dgs_log_path
            log_path.parent.mkdir(parents=True, exist_ok=True)
            steps_int = max(100, int(steps))
            perceptual_start = int(steps_int * 3 // 4)
            cmd = [
                sys.executable,
                "-u",
                str(REPOSITORY / "reconstruct.py"),
                "--data_dir",
                str(self.config.output_dir),
                "--output_dir",
                str(self.dgs_output_dir),
                "--model_dir",
                str(self.config.model_dir),
                "--steps",
                str(steps_int),
                "--batch_size",
                str(max(1, int(batch_size))),
                "--image_scale",
                str(float(image_scale)),
                "--perceptual_weight",
                str(float(perceptual_weight)),
                "--perceptual_start_step",
                str(perceptual_start),
                "--background_color",
                str(background_color),
                "--resume",
                "True" if resume else "False",
            ]

            def _worker():
                proc = None
                try:
                    env = os.environ.copy()
                    env["PYTHONPATH"] = str(REPOSITORY)
                    env["PYTHONUNBUFFERED"] = "1"
                    env["PYTHONIOENCODING"] = "utf-8"
                    env["FDANYONE_PARENT_PID"] = str(os.getpid())
                    env["FDANYONE_LIVE_PREVIEW_EVERY"] = "250"
                    if mask_box is not None:
                        env["FDANYONE_MASK_BOX"] = ",".join(str(float(v)) for v in mask_box)
                    else:
                        env.pop("FDANYONE_MASK_BOX", None)
                    if focus_box is not None:
                        env["FDANYONE_FOCUS_BOX"] = ",".join(str(float(v)) for v in focus_box)
                        env["FDANYONE_FOCUS_STEPS"] = str(max(100, int(focus_steps)))
                    else:
                        env.pop("FDANYONE_FOCUS_BOX", None)
                        env.pop("FDANYONE_FOCUS_STEPS", None)
                    if int(temporal_chunk_frames) > 0:
                        env["FDANYONE_TEMPORAL_CHUNK_FRAMES"] = str(int(temporal_chunk_frames))
                        env["FDANYONE_TEMPORAL_OVERLAP"] = str(max(0, int(temporal_overlap)))
                    else:
                        env.pop("FDANYONE_TEMPORAL_CHUNK_FRAMES", None)
                        env.pop("FDANYONE_TEMPORAL_OVERLAP", None)
                    if int(spatial_tiles) == 2:
                        env["FDANYONE_SPATIAL_TILES"] = "2"
                        env["FDANYONE_OFFLOAD_ADAM"] = "1"
                    else:
                        env.pop("FDANYONE_SPATIAL_TILES", None)
                        env.pop("FDANYONE_OFFLOAD_ADAM", None)
                    if max_gaussians is not None and int(max_gaussians) > 0:
                        cap = int(max_gaussians)
                        env["FDANYONE_MAX_GAUSSIANS"] = str(cap)
                        env["FDANYONE_IMPORTANCE_TARGET"] = str(max(10000, int(cap * 0.85)))
                    elif int(spatial_tiles) == 2:
                        env["FDANYONE_MAX_GAUSSIANS"] = "1200000"
                        env["FDANYONE_IMPORTANCE_TARGET"] = "900000"
                    else:
                        env.pop("FDANYONE_MAX_GAUSSIANS", None)
                        env.pop("FDANYONE_IMPORTANCE_TARGET", None)
                    env.pop("PYTHONHOME", None)
                    popen_kwargs = {}
                    if os.name == "nt":
                        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                    else:
                        popen_kwargs["start_new_session"] = True
                    with log_path.open("w", encoding="utf-8", newline="") as log:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=REPOSITORY,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            bufsize=0,
                            **popen_kwargs,
                        )
                        with self._dgs_lock:
                            self._dgs_proc = proc
                        stdout_fd = proc.stdout.fileno()

                        def _stream():
                            decoder = codecs.getincrementaldecoder("utf-8")("replace")
                            try:
                                while True:
                                    raw = os.read(stdout_fd, 4096)
                                    if not raw:
                                        break
                                    text = decoder.decode(raw, final=False)
                                    if not text:
                                        continue
                                    with suppress(Exception):
                                        log.write(text)
                                        log.flush()
                                    with suppress(Exception):
                                        sys.stdout.write(text)
                                        sys.stdout.flush()
                                tail = decoder.decode(b"", final=True)
                                if tail:
                                    with suppress(Exception):
                                        log.write(tail)
                                        log.flush()
                                    with suppress(Exception):
                                        sys.stdout.write(tail)
                                        sys.stdout.flush()
                            except Exception:
                                pass

                        reader = threading.Thread(target=_stream, daemon=True)
                        reader.start()
                        try:
                            while proc.poll() is None:
                                if self._dgs_cancel.is_set():
                                    stop_process_group(proc)
                                    break
                                self._dgs_cancel.wait(0.3)
                        finally:
                            if proc.poll() is None:
                                stop_process_group(proc)
                            reader.join(timeout=5.0)
                            with suppress(Exception):
                                proc.stdout.close()
                    with self._dgs_lock:
                        self._dgs_proc = None
                        if self._dgs_cancel.is_set():
                            self._dgs_state = "cancelled"
                            self._dgs_message = "4DGS reconstruction stopped."
                        elif proc is not None and proc.returncode == 0:
                            self._dgs_state = "complete"
                            self._dgs_message = "4DGS reconstruction complete."
                        else:
                            code = proc.returncode if proc is not None else -1
                            self._dgs_state = "failed"
                            self._dgs_message = f"4DGS exited with code {code}."
                except Exception as exc:
                    with self._dgs_lock:
                        self._dgs_proc = None
                        self._dgs_state = "failed"
                        self._dgs_message = f"4DGS failed: {exc}"

            self._dgs_thread = threading.Thread(target=_worker, daemon=True)
            self._dgs_thread.start()

    def stop_reconstruct(self) -> None:
        with self._dgs_lock:
            self._dgs_cancel.set()
            proc = self._dgs_proc
        if proc is not None and proc.poll() is None:
            stop_process_group(proc)

    def start_viewer(self, preferred_port: int = 7862, *, open_external: bool = False) -> str:
        lock = self.__dict__.setdefault("_viewer_start_lock", threading.Lock())
        with lock:
            return self._start_viewer_locked(preferred_port=preferred_port, open_external=open_external)

    def _start_viewer_locked(self, preferred_port: int = 7862, *, open_external: bool = False) -> str:
        model_path = self.dgs_preview_checkpoint
        if model_path is None:
            raise ConfigurationError("No 4DGS checkpoint found yet. Start 4DGS training first (first preview saves at step 1).")
        if importlib.util.find_spec("gsplat") is None:
            raise ConfigurationError(
                "4DGS viewer requires gsplat (and CUDA Toolkit 12.8 matching PyTorch 2.7+cu128)."
            )
        self.stop_viewer()
        port = _find_open_port(preferred_port)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPOSITORY)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["FDANYONE_PARENT_PID"] = str(os.getpid())
        env.pop("PYTHONHOME", None)
        viewer_kwargs = {}
        if os.name == "nt":
            viewer_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            viewer_kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(REPOSITORY / "reconstruct.py"),
                "view",
                "--model",
                str(model_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--watch",
                "True",
            ],
            cwd=REPOSITORY,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **viewer_kwargs,
        )
        deadline = time.monotonic() + 45.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                output = proc.stdout.read() if proc.stdout else ""
                with suppress(Exception):
                    proc.stdout.close()
                raise FourDAnyoneError(f"4DGS viewer failed to start: {output.strip()[:300]}")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.3)
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    ready = True
                    break
            time.sleep(0.2)
        if not ready:
            stop_process_group(proc)
            with suppress(Exception):
                proc.stdout.close()
            raise FourDAnyoneError("4DGS viewer timed out starting.")

        def _drain_viewer():
            try:
                if proc.stdout:
                    for _ in proc.stdout:
                        pass
            except Exception:
                pass
            finally:
                with suppress(Exception):
                    if proc.stdout:
                        proc.stdout.close()

        threading.Thread(target=_drain_viewer, daemon=True).start()
        url = f"http://127.0.0.1:{port}/"
        with self._dgs_lock:
            self._viewer_proc = proc
            self._viewer_url = url
        if open_external and os.environ.get("FDANYONE_OPEN_BROWSER", "1") != "0":
            webbrowser.open(url)
        return url

    def stop_viewer(self) -> None:
        with self._dgs_lock:
            proc = self._viewer_proc
            self._viewer_proc = None
            self._viewer_url = None
        if proc is not None and proc.poll() is None:
            stop_process_group(proc)

    def export_ply_frame(self, frame_index: int = 0) -> Path:
        from fdanyone.reconstruction.checkpoint import export_ply

        model_path = self.dgs_preview_checkpoint
        if model_path is None:
            raise ConfigurationError("No 4DGS checkpoint found yet.")
        idx = max(0, int(frame_index))
        out_path = self.dgs_output_dir / "exports" / f"frame-{idx:06d}.ply"
        return export_ply(model_path, out_path, frame_index=idx, device="cpu")

    def start_render_video(self, *, kind: str = "orbit360", background: str = "black") -> None:
        model_path = self.dgs_preview_checkpoint
        if model_path is None:
            raise ConfigurationError("No 4DGS checkpoint found yet.")
        if importlib.util.find_spec("gsplat") is None:
            raise ConfigurationError("gsplat is not installed in python_runtime.")
        with self._dgs_lock:
            if self._dgs_state == "running":
                raise ConfigurationError("4DGS training or rendering is already running.")
            self._dgs_cancel.clear()
            self._dgs_state = "running"
            self._dgs_message = f"Rendering {kind} video..."
            render_dir = self.dgs_output_dir / "render"
            if render_dir.exists():
                remove_tree(render_dir)
            cmd = [
                sys.executable,
                "-u",
                str(REPOSITORY / "reconstruct.py"),
                "render",
                "--model",
                str(model_path),
                "--output",
                str(render_dir),
                "--trajectory",
                str(kind),
                "--background",
                str(background),
            ]
            log_path = self.dgs_log_path
            log_path.parent.mkdir(parents=True, exist_ok=True)

            def _render_worker():
                proc = None
                try:
                    env = os.environ.copy()
                    env["PYTHONPATH"] = str(REPOSITORY)
                    env["PYTHONUNBUFFERED"] = "1"
                    env["PYTHONIOENCODING"] = "utf-8"
                    env.pop("PYTHONHOME", None)
                    popen_kwargs = {}
                    if os.name == "nt":
                        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                    else:
                        popen_kwargs["start_new_session"] = True
                    with log_path.open("w", encoding="utf-8", newline="") as log:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=REPOSITORY,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            bufsize=0,
                            **popen_kwargs,
                        )
                        with self._dgs_lock:
                            self._dgs_proc = proc
                        stdout_fd = proc.stdout.fileno()
                        decoder = codecs.getincrementaldecoder("utf-8")("replace")
                        while True:
                            raw = os.read(stdout_fd, 4096)
                            if not raw:
                                break
                            text = decoder.decode(raw, final=False)
                            if text:
                                with suppress(Exception):
                                    log.write(text)
                                    log.flush()
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            with suppress(Exception):
                                log.write(tail)
                                log.flush()
                        proc.wait()
                    with self._dgs_lock:
                        self._dgs_proc = None
                        if self._dgs_cancel.is_set():
                            self._dgs_state = "cancelled"
                            self._dgs_message = "4DGS video render stopped."
                        elif proc is not None and proc.returncode == 0:
                            self._dgs_state = "complete"
                            self._dgs_message = "4DGS video render complete."
                        else:
                            code = proc.returncode if proc is not None else -1
                            self._dgs_state = "failed"
                            self._dgs_message = f"4DGS render exited with code {code}."
                except Exception as exc:
                    with self._dgs_lock:
                        self._dgs_proc = None
                        self._dgs_state = "failed"
                        self._dgs_message = f"4DGS render failed: {exc}"

            self._dgs_thread = threading.Thread(target=_render_worker, daemon=True)
            self._dgs_thread.start()

    def delete_dgs_output(self) -> None:
        with self._dgs_lock:
            if self._dgs_state == "running":
                raise ConfigurationError("Stop 4DGS before deleting its output.")
        self.stop_viewer()
        dgs_dir = self.dgs_output_dir
        if dgs_dir.exists():
            remove_tree(dgs_dir)
        with self._dgs_lock:
            self._dgs_state = "idle"
            self._dgs_message = ""

    def close(self) -> None:
        with self.lock:
            self.closed = True
            if self.job:
                self.cancel(self.job.token)
        self.stop_reconstruct()
        self.stop_viewer()
        self.previews.close()
        self.executor.shutdown(wait=True, cancel_futures=True)
