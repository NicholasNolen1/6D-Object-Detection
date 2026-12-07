"""
COLMAP scene loading utilities with 2D-3D track visibility for Point-Cloud-First 3DGS.
"""

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
import os
import numpy as np

from src.gaussian import ensure_og3dgs_on_path

ensure_og3dgs_on_path()

from scene.colmap_loader import (  # noqa: E402
    read_extrinsics_binary,
    read_extrinsics_text,
    read_intrinsics_binary,
    read_intrinsics_text,
    read_next_bytes,
    qvec2rotmat,
)


@dataclass
class ColmapPointCloudTracks:
    """COLMAP sparse 3D points paired with per-point RGB and observing image IDs."""
    xyz: np.ndarray            # (N, 3) float64
    rgb: np.ndarray            # (N, 3) float64 in [0, 1]
    image_id_sets: List[Set[int]]  # length N: set of COLMAP image_ids observing each point


def read_points3d_binary_with_tracks(path: str) -> ColmapPointCloudTracks:
    """Reads COLMAP points3D.bin including each 3D point's observing image_id track."""
    xyz_list = []
    rgb_list = []
    track_sets: List[Set[int]] = []

    with open(path, "rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            prop = read_next_bytes(fid, 43, "QdddBBBd")
            xyz_list.append(prop[1:4])
            rgb_list.append([c / 255.0 for c in prop[4:7]])
            track_len = read_next_bytes(fid, 8, "Q")[0]
            track_elems = read_next_bytes(fid, 8 * track_len, "ii" * track_len)
            track_sets.append(set(track_elems[0::2]))

    return ColmapPointCloudTracks(
        xyz=np.asarray(xyz_list, dtype=np.float64),
        rgb=np.asarray(rgb_list, dtype=np.float64),
        image_id_sets=track_sets,
    )


def load_colmap_raw(scene_dir: str) -> Tuple[dict, dict, ColmapPointCloudTracks]:
    """Loads raw COLMAP extrinsics, intrinsics, and tracked 3D point cloud."""
    sparse_dir = os.path.join(scene_dir, "sparse", "0")
    if not os.path.isdir(sparse_dir):
        sparse_dir = os.path.join(scene_dir, "sparse")

    extr_bin = os.path.join(sparse_dir, "images.bin")
    extr_txt = os.path.join(sparse_dir, "images.txt")
    intr_bin = os.path.join(sparse_dir, "cameras.bin")
    intr_txt = os.path.join(sparse_dir, "cameras.txt")
    pts_bin = os.path.join(sparse_dir, "points3D.bin")

    extrinsics = read_extrinsics_binary(extr_bin) if os.path.exists(extr_bin) else read_extrinsics_text(extr_txt)
    intrinsics = read_intrinsics_binary(intr_bin) if os.path.exists(intr_bin) else read_intrinsics_text(intr_txt)

    if os.path.exists(pts_bin):
        tracks = read_points3d_binary_with_tracks(pts_bin)
    else:
        raise FileNotFoundError(f"Expected points3D.bin in '{sparse_dir}'")

    return extrinsics, intrinsics, tracks


def get_camera_pinhole_params(cam) -> Tuple[float, float, float, float]:
    """Extracts (fx, fy, cx, cy) from a COLMAP camera struct."""
    model = cam.model
    params = cam.params
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = float(params[0])
        cx, cy = float(params[1]), float(params[2])
    elif model in ("PINHOLE", "OPENCV", "FULL_OPENCV"):
        fx, fy = float(params[0]), float(params[1])
        cx, cy = float(params[2]), float(params[3])
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model}")
    return fx, fy, cx, cy


def project_points_to_colmap_image(
    xyz: np.ndarray,
    extr,
    cam,
    image_width: int,
    image_height: int,
    z_min: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Projects 3D world points into a COLMAP image frame.
    Returns (u, v, z, valid_mask).
    """
    R = qvec2rotmat(extr.qvec)
    t = np.asarray(extr.tvec, dtype=np.float64)
    p_cam = (R @ xyz.T) + t[:, None]
    z = p_cam[2]

    fx, fy, cx, cy = get_camera_pinhole_params(cam)
    # Scale intrinsics if image dimensions differ from COLMAP camera width/height
    sx = float(image_width) / float(cam.width)
    sy = float(image_height) / float(cam.height)
    fx, cx = fx * sx, cx * sx
    fy, cy = fy * sy, cy * sy

    in_front = np.isfinite(z) & (z > z_min)
    u_f = np.full(z.shape, -1.0, dtype=np.float64)
    v_f = np.full(z.shape, -1.0, dtype=np.float64)
    if np.any(in_front):
        u_f[in_front] = np.round(fx * p_cam[0, in_front] / z[in_front] + cx)
        v_f[in_front] = np.round(fy * p_cam[1, in_front] / z[in_front] + cy)

    valid = (
        in_front
        & np.isfinite(u_f)
        & np.isfinite(v_f)
        & (u_f >= 0)
        & (u_f < image_width)
        & (v_f >= 0)
        & (v_f < image_height)
    )
    u = np.where(valid, u_f, 0).astype(np.int32)
    v = np.where(valid, v_f, 0).astype(np.int32)
    return u, v, z, valid
