import json
import types
import numpy as np
import torch

from src.gaussian.object_discovery import _write_ply
from src.gaussian.trainer import (
    TrainedObjectScene,
    load_tagged_point_cloud,
    make_rasterizer_settings,
)


def test_selection_mask_and_isolate_tensors():
    g = types.SimpleNamespace(
        _xyz=torch.arange(15, dtype=torch.float32).reshape(5, 3),
        _scaling=torch.zeros((5, 3), dtype=torch.float32),
        _rotation=torch.zeros((5, 4), dtype=torch.float32),
        _opacity=torch.zeros((5, 1), dtype=torch.float32),
        _features_dc=torch.zeros((5, 1, 3), dtype=torch.float32),
        _features_rest=torch.zeros((5, 15, 3), dtype=torch.float32),
    )
    obj_ids = torch.tensor([0, 0, 1, -1, -1], dtype=torch.int32)
    trained = TrainedObjectScene(gaussians=g, object_ids=obj_ids, scene=None, train_time_s=1.0, peak_vram_gb=1.0)

    # Only object 0
    xyz_0 = trained.isolate_tensors(object_ids_to_keep=[0], include_background=False)[0]
    assert xyz_0.shape == (2, 3)

    # Object 1 + background
    xyz_1_bg = trained.isolate_tensors(object_ids_to_keep=[1], include_background=True)[0]
    assert xyz_1_bg.shape == (3, 3)

    # All foreground objects, no background
    xyz_fg = trained.isolate_tensors(object_ids_to_keep=None, include_background=False)[0]
    assert xyz_fg.shape == (3, 3)

    # Full scene
    xyz_all = trained.isolate_tensors(object_ids_to_keep=None, include_background=True)[0]
    assert xyz_all.shape == (5, 3)


def test_load_tagged_point_cloud(tmp_path):
    obj0_ply = str(tmp_path / "seed_obj_0_cup.ply")
    bg_ply = str(tmp_path / "seed_background.ply")
    _write_ply(obj0_ply, np.ones((4, 3), dtype=np.float32), np.full((4, 3), 0.5))
    _write_ply(bg_ply, np.zeros((6, 3), dtype=np.float32), np.full((6, 3), 0.2))

    with open(tmp_path / "discovery.json", "w") as f:
        json.dump(
            {
                "background_ply_path": bg_ply,
                "objects": [{"obj_id": 0, "seed_ply_path": obj0_ply}],
            },
            f,
        )

    pcd, obj_ids, _ = load_tagged_point_cloud(str(tmp_path))
    assert len(pcd.points) == 10
    assert (obj_ids[:4] == 0).all()
    assert (obj_ids[4:] == -1).all()


def test_make_rasterizer_settings():
    cam = types.SimpleNamespace(
        image_width=800,
        image_height=600,
        FoVx=1.0,
        FoVy=0.8,
        znear=0.01,
        zfar=100.0,
        world_view_transform=torch.eye(4, dtype=torch.float32),
        camera_center=torch.zeros(3, dtype=torch.float32),
    )
    s = make_rasterizer_settings(cam, active_sh_bases=16, bg_color=torch.zeros(3))
    assert s.width == 800 and s.height == 600
    assert s.center_x == 400.0 and s.center_y == 300.0
    assert s.active_sh_bases == 16
