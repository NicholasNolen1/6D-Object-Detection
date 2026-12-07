"""
Unit tests for src.detection (YOLODetector, DetectionResult, classify_point_cloud_from_masks).
"""

import numpy as np
import pytest

from src.detection.detector import DetectionResult, YOLODetector
from src.detection.classifier import (
    SegmentedObject,
    classify_point_cloud_from_masks,
    render_mask_overlays,
)


def test_detection_result_dataclass():
    mask = np.ones((100, 100), dtype=np.uint8)
    box = [10.0, 10.0, 50.0, 50.0]
    det = DetectionResult(mask=mask, box=box, class_name="cup", class_id=41, conf=0.88)

    assert det.class_name == "cup"
    assert det.conf == 0.88
    assert det.box == [10.0, 10.0, 50.0, 50.0]
    assert det.mask.shape == (100, 100)


def test_yolo_fallback_regions():
    regions = YOLODetector.fallback_regions((480, 640))
    assert len(regions) >= 1
    assert regions[0].class_name == "center_object"
    assert regions[0].mask.shape == (480, 640)
    assert regions[0].mask.sum() > 0


def test_classify_point_cloud_from_masks():
    # Create 300 3D points
    np.random.seed(42)
    pts_3d = np.random.uniform(-0.5, 0.5, size=(300, 3)).astype(np.float32)
    pts_3d[:, 2] += 1.0  # Depth around 1.0m
    colors_3d = np.ones((300, 3), dtype=np.float32)

    # Point to pixel map
    pt2px = np.zeros((300, 2), dtype=int)
    # First 100 points land in region [50:150, 50:150] (Object 1)
    pt2px[:100, 0] = np.random.randint(50, 150, size=100)
    pt2px[:100, 1] = np.random.randint(50, 150, size=100)

    # Second 100 points land in region [200:300, 200:300] (Object 2)
    pt2px[100:200, 0] = np.random.randint(200, 300, size=100)
    pt2px[100:200, 1] = np.random.randint(200, 300, size=100)

    # Last 100 points land in background
    pt2px[200:, 0] = np.random.randint(400, 500, size=100)
    pt2px[200:, 1] = np.random.randint(400, 500, size=100)

    valid_proj = np.ones(300, dtype=bool)

    # Define 2 detection masks
    mask1 = np.zeros((480, 640), dtype=np.uint8)
    mask1[50:150, 50:150] = 1

    mask2 = np.zeros((480, 640), dtype=np.uint8)
    mask2[200:300, 200:300] = 1

    detections = [
        DetectionResult(mask=mask1, box=[50.0, 50.0, 150.0, 150.0], class_name="bottle", class_id=39, conf=0.9),
        DetectionResult(mask=mask2, box=[200.0, 200.0, 300.0, 300.0], class_name="can", class_id=40, conf=0.85),
    ]

    segmented, labels = classify_point_cloud_from_masks(
        pts_3d, colors_3d, pt2px, valid_proj, detections, min_points=50,
        erode_mask=False, depth_gate_window=None, use_clustering=False, exclude_hand=False
    )

    assert len(segmented) == 2
    assert segmented[0].class_name == "bottle"
    assert len(segmented[0].point_indices) == 100
    assert segmented[0].num_points >= 80
    assert segmented[1].class_name == "can"
    assert len(segmented[1].point_indices) == 100
    assert segmented[1].num_points >= 80

    assert np.all(labels[:100] == 1)
    assert np.all(labels[100:200] == 2)
    assert np.all(labels[200:] == 0)


def test_hand_occlusion_and_depth_gating():
    # 100 object points (red/can color) at Z ~ 0.9m and 50 hand points at Z ~ 0.9m
    np.random.seed(42)
    can_pts = np.random.normal(loc=[0, 0, 0.9], scale=0.01, size=(100, 3)).astype(np.float32)
    hand_pts = np.random.normal(loc=[0, 0, 0.9], scale=0.01, size=(50, 3)).astype(np.float32)
    pts_3d = np.vstack([can_pts, hand_pts])

    colors_can = np.full((100, 3), [0.9, 0.1, 0.1], dtype=np.float32)
    colors_hand = np.full((50, 3), [0.8, 0.6, 0.5], dtype=np.float32)
    colors_3d = np.vstack([colors_can, colors_hand])

    pt2px = np.full((150, 2), 100, dtype=int)
    valid_proj = np.ones(150, dtype=bool)

    # 100 can points land on right side of mask (u=120, v=100)
    # 50 hand points land on left side of mask (u=95, v=100)
    pt2px[:100] = [120, 100]
    pt2px[100:] = [95, 100]

    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[80:120, 90:130] = 1
    detections = [DetectionResult(mask=mask, box=[90.0, 80.0, 130.0, 120.0], class_name="can", class_id=40, conf=1.0)]

    # Explicit hand mask covering the hand region (x=90..102)
    hand_mask = np.zeros((480, 640), dtype=np.uint8)
    hand_mask[80:120, 90:102] = 1

    segmented, _ = classify_point_cloud_from_masks(
        pts_3d, colors_3d, pt2px, valid_proj, detections, min_points=50,
        hand_mask=hand_mask, exclude_hand=True, erode_mask=False, depth_gate_window=0.08, use_clustering=False
    )

    assert len(segmented) == 1
    # Hand points were excised, keeping only can points (<= 100)
    assert segmented[0].num_points >= 80
    assert len(segmented[0].point_indices) == 100


def test_hand_mask_preserves_untouched_object():
    # Verify that an object untouched by hand (e.g. red soup can, brown box) is 100% preserved
    pts_3d = np.random.normal(loc=[0, 0, 0.9], scale=0.01, size=(100, 3)).astype(np.float32)
    colors_3d = np.full((100, 3), [0.9, 0.1, 0.1], dtype=np.float32)
    pt2px = np.full((100, 2), 100, dtype=int)
    valid_proj = np.ones(100, dtype=bool)

    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[90:110, 90:110] = 1
    detections = [DetectionResult(mask=mask, box=[90.0, 90.0, 110.0, 110.0], class_name="can", class_id=40, conf=1.0)]

    # Hand mask somewhere else in the image (x=300..350)
    hand_mask = np.zeros((480, 640), dtype=np.uint8)
    hand_mask[300:350, 300:350] = 1

    segmented, _ = classify_point_cloud_from_masks(
        pts_3d, colors_3d, pt2px, valid_proj, detections, min_points=50,
        hand_mask=hand_mask, exclude_hand=True, erode_mask=False, depth_gate_window=0.08, use_clustering=False
    )

    assert len(segmented) == 1
    # Untouched object was NOT morphed or stripped
    assert len(segmented[0].point_indices) == 100
    assert segmented[0].num_points >= 80


def test_render_mask_overlays():
    color_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[50:100, 50:100] = 1

    obj = SegmentedObject(
        class_name="cup",
        class_id=41,
        conf=0.95,
        box=[50.0, 50.0, 100.0, 100.0],
        mask_2d=mask,
        pcd=None,
        num_points=120,
        point_indices=np.arange(120)
    )

    vis = render_mask_overlays(color_bgr, [obj])
    assert vis.shape == (480, 640, 3)
    # The overlay region must not be completely black
    assert vis[75, 75].sum() > 0
