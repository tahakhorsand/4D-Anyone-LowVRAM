import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from fdanyone.reconstruction.carve import carve
from fdanyone.reconstruction.checkpoint import load_render_model, save_render_model
from fdanyone.reconstruction.data import TrainingData
from fdanyone.reconstruction.densification import Topology
from fdanyone.reconstruction.gaussian import Gaussians
from fdanyone.reconstruction.initialization import InitialPoints
from fdanyone.reconstruction.optimizer import GaussianAdam
from fdanyone.reconstruction.settings import training_settings
from fdanyone.reconstruction.temporal_chunks import merge_temporal_checkpoints, plan_temporal_chunks
from fdanyone.reconstruction.train import train
from fdanyone.space.jobs import JobManager
from fdanyone.space.task import SpaceConfig
from fdanyone.space.ui import build_space

def _make_topo():
    return Topology(
        1.0,
        1.0,
        0.04,
        densify_every=100,
        densify_from=500,
        densify_until=5000,
        discard_opacity=1e-4,
        gradient_threshold=2e-4,
        lr_steps=10000,
        marginal_threshold=0.05,
        max_scene_scale=10000.0,
        min_gradient=0.0,
        min_opacity=0.005,
        min_screen_radius=-1e-6,
        opacity_reset_every=15000,
        opacity_reset_radius=1.5,
        prune_until=10000,
        sh_degree=0,
        sh_every=1000,
        sh_gradient_threshold=1e-6,
        size_threshold=0.01,
        view_dependent_ratio=0.15,
        xyz_lr=1e-4,
        xyz_lr_final=1e-5,
    )

def test_phase1_focus_box_gradient_and_prune_protection():
    xyz = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=torch.float32)
    model = Gaussians(
        {
            "xyz": xyz,
            "time": torch.zeros((2, 1)),
            "scale": torch.full((2, 3), -2.0),
            "time_scale": torch.full((2, 1), -1.0),
            "left": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
            "right": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
            "opacity": torch.tensor([[0.0], [-10.0]]),
            "dc": torch.zeros((2, 1, 3)),
            "sh": torch.zeros((2, 3, 3)),
        },
        degree=0,
    )
    opt = GaussianAdam(
        model,
        dc_lr=1e-3,
        opacity_lr=1e-3,
        rotation_lr=1e-3,
        scale_lr=1e-3,
        sh_lr=1e-3,
        time_lr=1e-3,
        xyz_lr=1e-3,
    )
    topo = _make_topo()
    topo.set_focus_box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    for name in model.names:
        p = getattr(model, name)
        p.grad = torch.ones_like(p)
    topo.mask_inactive_gradients(model)
    assert float(model.xyz.grad[0].abs().sum()) > 0.0
    assert float(model.xyz.grad[1].abs().sum()) == 0.0
    pruned = topo.prune(model, opt)
    assert pruned == 0 and len(model) == 2

def test_phase2_temporal_plan_and_merge(tmp_path):
    plans = plan_temporal_chunks(90, chunk_frames=30, overlap_frames=6)
    assert len(plans) == 3
    assert plans[0]["core_start"] == 0 and plans[0]["core_end"] == 30
    assert plans[0]["pad_start"] == 0 and plans[0]["pad_end"] == 36
    assert plans[1]["pad_start"] == 24 and plans[1]["pad_end"] == 66
    assert plans[2]["pad_start"] == 54 and plans[2]["pad_end"] == 90

    fps = "25"
    times = (np.arange(90) / 25.0).tolist()
    paths = []
    for idx, t_vals in enumerate([[0.1, 1.4], [1.0, 1.8, 2.6], [2.2, 3.1]]):
        p = tmp_path / f"chunk_{idx}.npz"
        n = len(t_vals)
        save_render_model(
            p,
            {
                "step": 100,
                "degree": 1,
                "cameras": [],
                "times": times,
                "fps": fps,
                "config": {
                    "image_scale": 1.0,
                    "space_scale": 0.1,
                    "near": 0.2,
                    "far": 20.0,
                    "marginal_threshold": 0.05,
                },
                "model": {
                    "xyz": torch.zeros((n, 3)),
                    "time": torch.tensor(t_vals, dtype=torch.float32)[:, None],
                    "scale": torch.full((n, 3), -2.0),
                    "time_scale": torch.full((n, 1), -1.0),
                    "left": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n),
                    "right": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n),
                    "opacity": torch.zeros((n, 1)),
                    "dc": torch.zeros((n, 1, 3)),
                    "sh": torch.zeros((n, 3, 3)),
                },
            },
            compress=False,
        )
        paths.append(p)
    merged = tmp_path / "merged.npz"
    merge_temporal_checkpoints(paths, plans, fps, merged)
    meta, model = load_render_model(merged, device="cpu")
    assert meta["step"] == 300
    assert len(model) == 3

def test_phase3_cuda_spatial_tiles_and_focus_refine(tmp_path):
    data_dir = tmp_path / "data"
    for cam in ("00", "01"):
        (data_dir / "images" / cam).mkdir(parents=True)
        (data_dir / "fmasks" / cam).mkdir(parents=True)
        img = np.full((64, 64, 3), 180, dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.circle(mask, (32, 32), 18, 255, -1)
        for f in ("000000", "000001"):
            cv2.imwrite(str(data_dir / "images" / cam / f"{f}.jpg"), img)
            cv2.imwrite(str(data_dir / "fmasks" / cam / f"{f}.png"), mask)
    (data_dir / "metadata.json").write_text(json.dumps({"fps": "25", "frames": ["000000", "000001"], "source_identity": "test"}))
    cams = []
    for cid, tx in [(0, 0.0), (1, 1.0)]:
        w2c = np.eye(4)
        w2c[0, 3] = tx
        w2c[2, 3] = 3.0
        cams.append(
            {
                "camera_id": cid,
                "K": [[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]],
                "camera_to_world": np.linalg.inv(w2c).tolist(),
                "image_height": 64,
                "image_width": 64,
            }
        )
    (data_dir / "cameras.json").write_text(json.dumps({"camera_model": "OPENCV", "cameras": cams}))
    td = TrainingData(data_dir, image_scale=1.0)
    init_dir = tmp_path / "init"
    carve(td, init_dir, "cuda", bounds=((-3, -3, -3), (3, 3, 3)), voxel_size=0.1, carve_chunk=100000)
    pts = InitialPoints(init_dir)
    out_dir = tmp_path / "out"
    settings = training_settings(
        {
            "steps": 40,
            "voxel_size": 0.1,
            "batch_size": 1,
            "perceptual_weight": 0.0,
            "log_every": 20,
            "save_every": 40,
            "densify_from": 10,
            "densify_every": 10,
        }
    )
    prev_tiles = os.environ.get("FDANYONE_SPATIAL_TILES")
    prev_every = os.environ.get("FDANYONE_SPACE_AWARE_EVERY")
    prev_focus = os.environ.get("FDANYONE_FOCUS_BOX")
    prev_fsteps = os.environ.get("FDANYONE_FOCUS_STEPS")
    try:
        os.environ["FDANYONE_SPATIAL_TILES"] = "2"
        os.environ["FDANYONE_SPACE_AWARE_EVERY"] = "10"
        ckpt = train(td, pts, out_dir, settings, "cuda", resume=False)
        assert ckpt.exists()
        os.environ.pop("FDANYONE_SPATIAL_TILES", None)
        os.environ["FDANYONE_FOCUS_BOX"] = "-1.5,-1.5,-1.5,1.5,1.5,1.5"
        os.environ["FDANYONE_FOCUS_STEPS"] = "20"
        ckpt2 = train(td, pts, out_dir, settings, "cuda", resume=True)
        assert ckpt2.exists()
    finally:
        for key, val in [
            ("FDANYONE_SPATIAL_TILES", prev_tiles),
            ("FDANYONE_SPACE_AWARE_EVERY", prev_every),
            ("FDANYONE_FOCUS_BOX", prev_focus),
            ("FDANYONE_FOCUS_STEPS", prev_fsteps),
        ]:
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

def test_ui_build_with_advanced_tiling(tmp_path):
    vid = tmp_path / "v.mp4"
    vid.write_bytes(b"0")
    cfg = SpaceConfig(
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        model_dir=tmp_path / "models",
        gvhmr_root=tmp_path / "gvhmr",
        gpu_ids=(0,),
        attention_backend="auto",
        video_path=vid,
        reference_video_paths=(),
    )
    mgr = JobManager(cfg)
    try:
        app = build_space(mgr)
        assert app is not None
    finally:
        mgr.close()
