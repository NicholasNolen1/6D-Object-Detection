"""
3D Point Cloud Classifier: Classifies individual 3D points from 2D projected masks.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import open3d as o3d
import cv2

from src.detection.detector import DetectionResult
from src.geometry.pointcloud import points_to_open3d, filter_outliers

# Distinct RGB colors for visual instance rendering
INSTANCE_COLORS = [
    [0.90, 0.20, 0.20],  # Red
    [0.20, 0.70, 0.30],  # Green
    [0.20, 0.40, 0.90],  # Blue
    [0.90, 0.75, 0.10],  # Yellow
    [0.70, 0.20, 0.85],  # Purple
    [0.10, 0.80, 0.85],  # Cyan
    [0.95, 0.50, 0.10],  # Orange
    [0.85, 0.30, 0.50],  # Pink
]


@dataclass
class SegmentedObject:
    """Represents a 3D object point cloud isolated and classified from the scene."""
    class_name: str
    class_id: int
    conf: float
    box: List[float]
    mask_2d: np.ndarray
    pcd: o3d.geometry.PointCloud
    num_points: int
    point_indices: np.ndarray
    gt_name: Optional[str] = None


def classify_point_cloud_from_masks(
    pts_3d: np.ndarray,
    colors_3d: Optional[np.ndarray],
    point_to_pixel_map: np.ndarray,
    valid_proj: np.ndarray,
    detections: List[DetectionResult],
    min_points: int = 50,
    color_bgr: Optional[np.ndarray] = None,
    hand_mask: Optional[np.ndarray] = None,
    exclude_hand: bool = True,
    erode_mask: bool = True,
    depth_gate_window: Optional[float] = 0.08,
    use_clustering: bool = True
) -> Tuple[List[SegmentedObject], np.ndarray]:
    """
    Stage 4: Classifies the individual points of the 3D Point Cloud using 2D projected masks.
    Includes:
      1. Hand/Manipulator Exclusion: Strips occluding human hands/fingers without morphing
         or hollowing out rigid objects (e.g. preserves red soup can labels and brown boxes).
         Leaves clean cutouts where fingers touched the object.
      2. Boundary Erosion: Strips flying depth-edge pixels at silhouette boundaries.
      3. Metric Depth-Gating: Rejects background table/wall surfaces within the 2D bounding silhouette.
      4. Contiguous 3D Clustering: Keeps the primary connected body to eliminate detached floaters.

    Math:
      Point p_i in P belongs to Object k <=> Mask_k(u_i, v_i) == 1 and not Hand(u_i, v_i) and |Z_i - Z_med| < delta_Z
    """
    point_labels = np.zeros(len(pts_3d), dtype=int)
    segmented_instances: List[SegmentedObject] = []

    if len(pts_3d) == 0:
        return segmented_instances, point_labels

    u = point_to_pixel_map[:, 0]
    v = point_to_pixel_map[:, 1]

    # Pre-process hand/manipulator mask if supplied
    hand_dilated = None
    if exclude_hand and hand_mask is not None and (hand_mask > 0).any():
        hand_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        hand_dilated = cv2.dilate((hand_mask > 0).astype(np.uint8), hand_kernel) > 0

    # Calibrated skin map if color_bgr is supplied and no explicit hand_mask was passed
    skin_raw = None
    if exclude_hand and hand_dilated is None and color_bgr is not None:
        r = color_bgr[:, :, 2].astype(int)
        g = color_bgr[:, :, 1].astype(int)
        b = color_bgr[:, :, 0].astype(int)
        # Calibrated human skin tone (distinguishes skin from pure saturated red or dark cardboard)
        skin_raw = (r > 60) & (g > 35) & (b > 20) & (r > g) & (g > b) & ((r - g) >= 12) & ((r - g) <= 80)

    for inst_idx, det in enumerate(detections):
        mask_2d = det.mask
        inst_id = inst_idx + 1
        mh, mw = mask_2d.shape[:2]

        # 1. Morphological boundary erosion to strip flying edge pixels
        if erode_mask and mask_2d.sum() > 200:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            eval_mask = cv2.erode(mask_2d, kernel, iterations=1)
        else:
            eval_mask = mask_2d.copy()

        # 2. Subtract hand/finger pixels from the object mask without morphing the object
        if hand_dilated is not None:
            # Only subtract where the manipulator actually touches/overlaps this object
            if ((hand_dilated > 0) & (eval_mask > 0)).any():
                eval_mask = (eval_mask > 0) & (~hand_dilated)
        elif skin_raw is not None:
            # Check if an external hand/arm enters this object mask from outside the boundary
            kernel_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            outside_ring = cv2.dilate(eval_mask.astype(np.uint8), kernel_ring) - eval_mask.astype(np.uint8)
            outside_skin = (outside_ring > 0) & skin_raw
            if outside_skin.sum() > 40:
                # An external hand is entering the object! Find connected skin component inside object
                num_labels, labels = cv2.connectedComponents((skin_raw | (outside_skin > 0)).astype(np.uint8))
                overlap_labels = set(np.unique(labels[outside_skin]))
                overlap_labels.discard(0)
                if overlap_labels:
                    hand_in_obj = np.isin(labels, list(overlap_labels))
                    hand_in_obj_dil = cv2.dilate(hand_in_obj.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    eval_mask = (eval_mask > 0) & (hand_in_obj_dil == 0)

        # 3. Evaluate 2D projection membership
        is_point_in_mask = np.zeros(len(pts_3d), dtype=bool)
        in_bounds = valid_proj & (v >= 0) & (v < mh) & (u >= 0) & (u < mw)
        is_point_in_mask[in_bounds] = eval_mask[v[in_bounds], u[in_bounds]] > 0

        # 4. Metric depth-gating: filter out background surfaces (table/wall) caught inside 2D mask
        if depth_gate_window is not None and np.count_nonzero(is_point_in_mask) > 20:
            cand_z = pts_3d[is_point_in_mask, 2]
            z_med = np.median(cand_z)
            within_depth = np.abs(cand_z - z_med) <= depth_gate_window
            mask_indices = np.where(is_point_in_mask)[0]
            is_point_in_mask[mask_indices[~within_depth]] = False

        # Assign instance label to point
        point_labels[is_point_in_mask] = inst_id

        obj_pts = pts_3d[is_point_in_mask]
        obj_colors = colors_3d[is_point_in_mask] if colors_3d is not None else None

        if len(obj_pts) >= min_points:
            obj_pcd = points_to_open3d(obj_pts, obj_colors)

            # 5. Connected 3D clustering: retain only the primary contiguous body
            if use_clustering and len(obj_pcd.points) > 30:
                labels = np.array(obj_pcd.cluster_dbscan(eps=0.025, min_points=15))
                if len(labels) > 0 and labels.max() >= 0:
                    ul, uc = np.unique(labels[labels >= 0], return_counts=True)
                    obj_pcd = obj_pcd.select_by_index(np.where(labels == ul[np.argmax(uc)])[0])

            # 6. Statistical Outlier Removal
            obj_pcd = filter_outliers(obj_pcd, nb_neighbors=25, std_ratio=1.5)

            segmented_instances.append(SegmentedObject(
                class_name=det.class_name,
                class_id=det.class_id,
                conf=det.conf,
                box=det.box,
                mask_2d=mask_2d,
                pcd=obj_pcd,
                num_points=len(obj_pcd.points),
                point_indices=np.where(is_point_in_mask)[0]
            ))

    return segmented_instances, point_labels


def render_mask_overlays(
    color_bgr: np.ndarray,
    instances: List[SegmentedObject]
) -> np.ndarray:
    """
    Creates an alpha-blended visual overlay showing all isolated 2D masks,
    bounding boxes, and 3D point counts for inspection.
    """
    vis_img = color_bgr.copy()
    overlay = np.zeros_like(color_bgr, dtype=np.uint8)

    for i, inst in enumerate(instances):
        color_rgb = INSTANCE_COLORS[i % len(INSTANCE_COLORS)]
        color_bgr_inst = (int(color_rgb[2] * 255), int(color_rgb[1] * 255), int(color_rgb[0] * 255))

        mask = inst.mask_2d > 0
        overlay[mask] = color_bgr_inst

        x1, y1, x2, y2 = [int(val) for val in inst.box]
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color_bgr_inst, 2)
        lbl = f"[{i}] {inst.class_name} ({inst.num_points} pts, conf={inst.conf:.2f})"
        cv2.putText(vis_img, lbl, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis_img, lbl, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_bgr_inst, 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.45, vis_img, 0.55, 0, vis_img)
    return vis_img
