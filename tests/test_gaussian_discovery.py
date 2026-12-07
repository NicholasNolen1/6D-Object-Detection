import types
import warnings
import zipfile
import numpy as np
import open3d as o3d

from src.detection.detector import DetectionResult
from src.gaussian.colmap_utils import project_points_to_colmap_image
from src.gaussian.object_discovery import (
    _cluster_covisibility,
    _cluster_dbscan_bounded,
    _pack_detection,
    _unpack_mask,
    _write_npy_to_zip,
)


def test_pack_unpack_roundtrip():
    mask = np.zeros((101, 137), dtype=np.uint8)
    mask[10:40, 20:80] = 1
    det = DetectionResult(mask=mask, box=[20.0, 10.0, 80.0, 40.0], class_name="truck", class_id=7, conf=0.9)
    packed = _pack_detection(det)
    unpacked = _unpack_mask(packed)
    assert unpacked.dtype == bool
    assert unpacked.shape == (101, 137)
    assert np.array_equal(unpacked, mask > 0)


def test_cluster_dbscan_bounded_large_cloud():
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=[0.0, 0.0, 0.0], scale=0.2, size=(4000, 3))
    c2 = rng.normal(loc=[5.0, 0.0, 0.0], scale=0.2, size=(4000, 3))
    pts = np.vstack([c1, c2])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    labels = _cluster_dbscan_bounded(pcd, eps_dbscan=0.5, min_cluster_points=80, max_dbscan_points=2000)
    assert labels.shape == (8000,)
    unique = set(labels[labels >= 0].tolist())
    assert len(unique) == 2
    assert len(set(labels[:4000])) == 1
    assert len(set(labels[4000:])) == 1
    assert labels[0] != labels[4000]


def test_streaming_npz_roundtrip(tmp_path):
    npz_path = tmp_path / "masks_cache.npz"
    arr_a = np.eye(32, dtype=np.uint8)
    arr_b = np.zeros((32, 32), dtype=np.uint8)
    arr_b[5:10, 5:10] = 1

    with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
        _write_npy_to_zip(zf, "000001.jpg__obj_0", arr_a)
        _write_npy_to_zip(zf, "000001.jpg__occ_0", arr_b)

    with np.load(npz_path) as data:
        assert set(data.files) == {"000001.jpg__obj_0", "000001.jpg__occ_0"}
        assert np.array_equal(data["000001.jpg__obj_0"], arr_a)
        assert np.array_equal(data["000001.jpg__occ_0"], arr_b)


def test_project_points_behind_camera_no_overflow_warning():
    extr = types.SimpleNamespace(
        qvec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        tvec=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )
    cam = types.SimpleNamespace(
        model="PINHOLE",
        width=640,
        height=480,
        params=np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float64),
    )
    xyz = np.array(
        [
            [0.0, 0.0, 2.0],          # valid center
            [1e6, 1e6, -1.0],         # behind camera, huge x/y -> would overflow int32 if divided by 1e-6
            [0.0, 0.0, 0.0],          # on camera plane
            [np.nan, 0.0, 2.0],       # NaN point
        ],
        dtype=np.float64,
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        u, v, z, valid = project_points_to_colmap_image(xyz, extr, cam, 640, 480)
    assert len(rec) == 0
    assert valid.tolist() == [True, False, False, False]
    assert (u[0], v[0]) == (320, 240)


def test_cluster_covisibility_separates_touching_objects():
    rng = np.random.default_rng(7)
    # Two touching 3D clusters (no spatial gap!)
    pts_a = rng.uniform(low=[0.0, 0.0, 0.0], high=[1.0, 1.0, 1.0], size=(200, 3))
    pts_b = rng.uniform(low=[1.0, 0.0, 0.0], high=[2.0, 1.0, 1.0], size=(200, 3))
    pts = np.vstack([pts_a, pts_b])

    # In 5 training views, cluster A consistently hits mask 0 and cluster B hits mask 1
    inst_mat = np.zeros((400, 5), dtype=np.int16)
    inst_mat[:200, :] = 0
    inst_mat[200:, :] = 1

    labels = _cluster_covisibility(pts, inst_mat, eps=0.5, k_neighbors=15, min_agree_ratio=0.5)
    assert len(set(labels[:200].tolist())) == 1
    assert len(set(labels[200:].tolist())) == 1
    assert labels[0] != labels[200]
