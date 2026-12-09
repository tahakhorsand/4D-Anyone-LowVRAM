import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from fdanyone.reconstruction.checkpoint import export_ply, save_render_model
from fdanyone.reconstruction.data import TrainingData
from fdanyone.space.jobs import JobManager
from fdanyone.space.task import SpaceConfig
from fdanyone.space.ui import Session

def test_export_ply_binary_format(tmp_path):
    model_path = tmp_path / "latest.npz"
    ply_path = tmp_path / "out.ply"
    count = 4
    payload = {
        "step": 100,
        "degree": 1,
        "cameras": [],
        "times": [0.0, 0.04],
        "fps": "25",
        "config": {
            "image_scale": 1.0,
            "space_scale": 0.1,
            "near": 0.2,
            "far": 20.0,
            "marginal_threshold": 0.05,
        },
        "model": {
            "xyz": torch.zeros((count, 3), dtype=torch.float32),
            "time": torch.zeros((count, 1), dtype=torch.float32),
            "scale": torch.full((count, 3), -2.0, dtype=torch.float32),
            "time_scale": torch.full((count, 1), -1.0, dtype=torch.float32),
            "left": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * count, dtype=torch.float32),
            "right": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * count, dtype=torch.float32),
            "opacity": torch.zeros((count, 1), dtype=torch.float32),
            "dc": torch.zeros((count, 1, 3), dtype=torch.float32),
            "sh": torch.zeros((count, 3, 3), dtype=torch.float32),
        },
    }
    save_render_model(model_path, payload, compress=False)
    written = export_ply(model_path, ply_path, frame_index=0, device="cpu")
    raw = written.read_bytes()
    header_end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:header_end].decode("ascii")
    assert "format binary_little_endian 1.0" in header
    assert f"element vertex {count}" in header
    assert "property float rot_3" in header
    body = np.frombuffer(raw[header_end:], dtype=np.float32)
    assert body.size == count * (3 + 3 + 3 + 9 + 1 + 3 + 4)
    assert np.isfinite(body).all()

def test_training_data_pixel_cache(tmp_path):
    import cv2

    root = tmp_path / "data"
    (root / "images" / "00").mkdir(parents=True)
    (root / "fmasks" / "00").mkdir(parents=True)
    img = np.full((16, 16, 3), 120, dtype=np.uint8)
    mask = np.full((16, 16), 255, dtype=np.uint8)
    cv2.imwrite(str(root / "images" / "00" / "000000.jpg"), img)
    cv2.imwrite(str(root / "fmasks" / "00" / "000000.png"), mask)
    (root / "metadata.json").write_text(json.dumps({"fps": "25", "frames": ["000000"], "source_identity": "abc"}))
    cam = {
        "camera_model": "OPENCV",
        "cameras": [
            {
                "camera_id": 0,
                "K": [[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]],
                "camera_to_world": np.eye(4).tolist(),
                "image_height": 16,
                "image_width": 16,
            }
        ],
    }
    (root / "cameras.json").write_text(json.dumps(cam))
    td = TrainingData(root, image_scale=1.0)
    assert td.cached_pixels is True
    first = td.pixels(0)
    second = td.pixels(0)
    assert first is second
    assert first.shape == (4, 16, 16)

def test_dgs_config_and_history_readers(tmp_path):
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"0")
    out = tmp_path / "run1"
    dgs = out / "4dgs"
    dgs.mkdir(parents=True)
    (dgs / "config.json").write_text(json.dumps({"steps": 40000, "batch_size": 2, "image_scale": 0.75}))
    (dgs / "train.jsonl").write_text(
        json.dumps({"step": 100, "loss": 0.05, "psnr": 22.5, "points": 1000, "seconds": 1.0}) + "\n"
        + json.dumps({"step": 200, "loss": 0.03, "psnr": 25.1, "points": 1500, "seconds": 2.0}) + "\n"
    )
    cfg = SpaceConfig(
        output_dir=out,
        cache_dir=tmp_path / "cache",
        model_dir=tmp_path / "models",
        gvhmr_root=tmp_path / "gvhmr",
        gpu_ids=(0,),
        attention_backend="auto",
        video_path=video,
        reference_video_paths=(),
    )
    mgr = JobManager(cfg)
    try:
        loaded = mgr.read_dgs_config()
        assert loaded is not None and loaded["steps"] == 40000
        hist = mgr.read_dgs_history()
        assert len(hist) == 2 and hist[-1]["psnr"] == 25.1
        prog = mgr._read_dgs_progress()
        assert "PSNR 25.10 dB" in prog
    finally:
        mgr.close()

def test_session_viewer_suppression_flag():
    tab = Session()
    assert tab.dgs_viewer_suppressed is False
    tab.dgs_viewer_suppressed = True
    assert tab.dgs_viewer_suppressed is True
