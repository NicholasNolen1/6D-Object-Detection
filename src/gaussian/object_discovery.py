"""
Point-Cloud-First Multi-View 3D Object Discovery on Static COLMAP Scenes.

Workflow:
  1. Load COLMAP cameras, images, and 3D points with 2D-3D visibility tracks.
  2. Run 2D instance segmentation (YOLOv8-Seg) on camera views.
  3. Project 3D points into training views (restricted to unoccluded COLMAP tracks)
     and accumulate per-class mask votes.
  4. Cluster clean 3D object cores via DBSCAN + outlier removal, then expand
     within each object's 3D bounding box across multi-view masks.
  5. Re-project each 3D object cluster into every view to assign consistent
     cross-view instance IDs and depth-ordered occluder masks.
"""

from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Set, Tuple
import json
import os
import zipfile
import cv2
import numpy as np
import open3d as o3d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from src.detection.detector import DetectionResult, YOLODetector
from src.gaussian.colmap_utils import (
    ColmapPointCloudTracks,
    load_colmap_raw,
    project_points_to_colmap_image,
)
from src.gaussian import ensure_og3dgs_on_path

ensure_og3dgs_on_path()
from utils.graphics_utils import BasicPointCloud  # noqa: E402
from scene.dataset_readers import fetchPly, storePly  # noqa: E402


@dataclass
class DiscoveredObject:
    """Metadata and 3D seed cloud summary for a discovered scene object."""
    obj_id: int
    class_name: str
    num_seed_points: int
    centroid: List[float]
    bbox_min: List[float]
    bbox_max: List[float]
    extent_radius: float
    seed_ply_path: str
    train_view_names: List[str]
    test_view_names: List[str]


@dataclass
class SceneDiscoveryResult:
    """Complete output of multi-view 3D object discovery."""
    scene_dir: str
    output_dir: str
    objects: List[DiscoveredObject]
    background_ply_path: str
    masks_cache_path: str
    test_image_names: List[str]
    train_image_names: List[str]


@dataclass
class _CompactDetection:
    """Bit-packed 2D detection mask to keep multi-view mask storage small in RAM."""
    class_name: str
    packed_mask: np.ndarray
    shape: Tuple[int, int]


def _pack_detection(det: DetectionResult) -> _CompactDetection:
    m_bool = det.mask > 0
    return _CompactDetection(
        class_name=det.class_name,
        packed_mask=np.packbits(m_bool.ravel()),
        shape=m_bool.shape[:2],
    )


def _unpack_mask(det: _CompactDetection) -> np.ndarray:
    h, w = det.shape
    return np.unpackbits(det.packed_mask, count=h * w).reshape(h, w).view(bool)


def _write_npy_to_zip(zf: zipfile.ZipFile, key: str, arr: np.ndarray) -> None:
    with zf.open(f"{key}.npy", "w", force_zip64=True) as f:
        np.lib.format.write_array(f, arr, allow_pickle=False)


def _cluster_dbscan_bounded(
    pcd_clean: o3d.geometry.PointCloud,
    eps_dbscan: float,
    min_cluster_points: int,
    max_dbscan_points: int = 5000,
) -> np.ndarray:
    """
    Runs DBSCAN directly on small clouds, or voxel-downsamples large clouds and
    propagates cluster labels back via nearest-neighbor lookup to bound RAM and time.
    """
    n_clean = len(pcd_clean.points)
    min_pts = max(20, min_cluster_points // 4)
    if n_clean <= max_dbscan_points:
        return np.asarray(
            pcd_clean.cluster_dbscan(eps=eps_dbscan, min_points=min_pts),
            dtype=np.int32,
        )

    max_voxel = max(eps_dbscan * 0.5, 0.01)
    voxel_size = min(max(eps_dbscan * 0.2, 0.01), max_voxel)
    pcd_ds = pcd_clean.voxel_down_sample(voxel_size=voxel_size)
    while len(pcd_ds.points) > max_dbscan_points * 3 and voxel_size * 2.0 <= max_voxel:
        voxel_size *= 2.0
        pcd_ds = pcd_clean.voxel_down_sample(voxel_size=voxel_size)

    ds_pts = np.asarray(pcd_ds.points)
    if len(ds_pts) == 0:
        return np.full(n_clean, -1, dtype=np.int32)

    scale = len(ds_pts) / float(n_clean)
    ds_min_pts = max(3, int(round(min_pts * scale)))
    ds_labels = np.asarray(
        pcd_ds.cluster_dbscan(eps=eps_dbscan, min_points=ds_min_pts),
        dtype=np.int32,
    )

    clean_pts = np.asarray(pcd_clean.points)
    dists, nn_idx = cKDTree(ds_pts).query(clean_pts, k=1, workers=-1)
    labels = ds_labels[nn_idx]
    labels[dists > eps_dbscan] = -1
    return labels


DEFAULT_SURFACE_IGNORE_CLASSES: Set[str] = {
    "person", "mat", "floor", "wall", "ceiling", "countertop", "tablecloth",
    "rug", "carpet", "ground", "road", "sidewalk", "sky", "dining table",
}


def _cluster_covisibility(
    pts: np.ndarray,
    inst_mat: np.ndarray,
    eps: float,
    k_neighbors: int = 20,
    min_agree_ratio: float = 0.65,
    n_iters: int = 15,
) -> np.ndarray:
    """
    Clusters 3D foreground points using a sparse k-NN spatial graph weighted by
    multi-view 2D instance mask co-visibility and solved via vectorized weighted
    label propagation (immune to single-linkage boundary bridges).
    """
    n = len(pts)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    k = min(k_neighbors, n)
    dists, nbrs = cKDTree(pts).query(pts, k=k, distance_upper_bound=eps, workers=-1)
    if k == 1:
        return np.arange(n, dtype=np.int32)

    nbr_idx = nbrs.astype(np.int32)
    nbr_w = np.zeros((n, k), dtype=np.float32)

    src_all = np.repeat(np.arange(n, dtype=np.int32), k - 1)
    dst_all = nbr_idx[:, 1:].ravel()
    d_all = dists[:, 1:].ravel()
    valid_edge = (dst_all < n) & np.isfinite(d_all) & (src_all != dst_all)

    s_valid = src_all[valid_edge]
    d_valid = dst_all[valid_edge]
    w_valid = np.zeros(len(s_valid), dtype=np.float32)

    chunk = 50000
    for start in range(0, len(s_valid), chunk):
        s = s_valid[start : start + chunk]
        d = d_valid[start : start + chunk]
        ms = inst_mat[s]
        md = inst_mat[d]
        both = (ms >= 0) & (md >= 0)
        both_cnt = both.sum(axis=1).astype(np.float32)
        same_cnt = ((ms == md) & both).sum(axis=1).astype(np.float32)
        diff_cnt = both_cnt - same_cnt
        agree = (both_cnt >= 2) & (same_cnt >= min_agree_ratio * both_cnt)
        w_valid[start : start + chunk] = np.where(agree, np.maximum(same_cnt - 2.0 * diff_cnt, 0.0), 0.0)

    edge_weights = np.zeros(len(src_all), dtype=np.float32)
    edge_weights[valid_edge] = w_valid
    nbr_w[:, 1:] = edge_weights.reshape(n, k - 1)

    # Identify interior core nodes where >= 70% of spatial neighbors co-vary in the same 2D masks
    spatial_deg = ((nbr_idx[:, 1:] < n) & np.isfinite(dists[:, 1:]) & (nbr_idx[:, 1:] != np.arange(n)[:, None])).sum(axis=1)
    agree_deg = (nbr_w[:, 1:] > 0).sum(axis=1)
    is_core = (spatial_deg > 0) & (agree_deg >= 0.70 * spatial_deg)

    # Connected components strictly among core nodes along positive-weight edges (immune to boundary bridges)
    keep_core_edge = (w_valid > 0) & is_core[s_valid] & is_core[d_valid]
    if not np.any(keep_core_edge):
        keep_core_edge = w_valid > 0

    if not np.any(keep_core_edge):
        return np.arange(n, dtype=np.int32)

    ks = s_valid[keep_core_edge]
    kd = d_valid[keep_core_edge]
    rows = np.concatenate([ks, kd])
    cols = np.concatenate([kd, ks])
    adj = csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    labels = labels.astype(np.int32)

    # Re-attach non-core boundary nodes to their highest-weight core neighbor's cluster
    non_core = np.where(~is_core)[0]
    if len(non_core) > 0:
        nc_nbrs = nbr_idx[non_core, 1:]
        nc_w = nbr_w[non_core, 1:]
        valid_nc = (nc_nbrs < n) & is_core[np.minimum(nc_nbrs, n - 1)] & (nc_w > 0)
        masked_w = np.where(valid_nc, nc_w, -1.0)
        best_col = np.argmax(masked_w, axis=1)
        best_w = masked_w[np.arange(len(non_core)), best_col]
        has_match = best_w > 0
        labels[non_core[has_match]] = labels[nc_nbrs[non_core[has_match] * 0 + np.arange(len(non_core))[has_match], best_col[has_match]]]

    return labels


def _compute_obb_or_aabb_extent(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    centroid = pts.mean(axis=0)
    radius = float(np.linalg.norm(pts - centroid, axis=1).max()) if len(pts) > 0 else 0.5
    return centroid, bmin, bmax, max(radius, 0.05)


def _write_ply(path: str, xyz: np.ndarray, rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rgb_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    storePly(path, xyz.astype(np.float32), rgb_u8)


def discover_scene_objects(
    scene_dir: str,
    output_dir: str,
    yolo_weights: str = "yolov8n-seg.pt",
    conf_thresh: float = 0.25,
    target_classes: Optional[List[str]] = None,
    min_tracked_obs: int = 2,
    min_vote_ratio: float = 0.50,
    min_cluster_points: int = 80,
    max_objects: int = 8,
    llffhold: int = 8,
    ignore_classes: Optional[Set[str]] = None,
    images_subdir: str = "images",
    class_agnostic: Optional[bool] = None,
) -> SceneDiscoveryResult:
    """
    Runs Point-Cloud-First 3D object discovery on a static COLMAP scene.

    Training/test split follows standard 3DGS `--eval` (sorted names, every `llffhold`th
    image held out for evaluation). Only training views vote on 3D object geometry;
    test-view detections are cached solely for per-object masked evaluation metrics.
    """
    os.makedirs(output_dir, exist_ok=True)
    if class_agnostic is None:
        w_lower = os.path.basename(yolo_weights).lower()
        class_agnostic = ("-pf" in w_lower) or ("fastsam" in w_lower) or ("sam" in w_lower)
    if ignore_classes is not None:
        ignore_set = ignore_classes
    else:
        ignore_set = DEFAULT_SURFACE_IGNORE_CLASSES if class_agnostic else {"person"}
    target_set = set(target_classes) if target_classes else None

    extrinsics, intrinsics, tracks = load_colmap_raw(scene_dir)
    images_dir = os.path.join(scene_dir, images_subdir)

    sorted_extr = sorted(extrinsics.items(), key=lambda kv: kv[1].name)
    test_names = {kv[1].name for idx, kv in enumerate(sorted_extr) if llffhold > 0 and idx % llffhold == 0}
    train_extr = [(k, v) for k, v in sorted_extr if v.name not in test_names]
    test_extr = [(k, v) for k, v in sorted_extr if v.name in test_names]

    detector = YOLODetector(yolo_weights)

    # 1. Run 2D instance segmentation across all views (train for voting, test for eval masks)
    print(f"[Discovery] Running {yolo_weights} on {len(sorted_extr)} images ({len(train_extr)} train, {len(test_extr)} test)...")
    all_detections: Dict[str, List[_CompactDetection]] = {}
    img_sizes: Dict[str, Tuple[int, int]] = {}

    keep_classes = (target_set | ignore_set) if target_set is not None else None
    for img_id, im in sorted_extr:
        img_path = os.path.join(images_dir, im.name)
        bgr = cv2.imread(img_path)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image '{img_path}'")
        h, w = bgr.shape[:2]
        img_sizes[im.name] = (w, h)
        dets = detector.detect(bgr, conf_thresh=conf_thresh, filter_background=False, min_pixels=100)
        if keep_classes is not None:
            dets = [d for d in dets if d.class_name in keep_classes]
        all_detections[im.name] = [_pack_detection(d) for d in dets]

    # 2. Track-aware 3D point voting across TRAINING views only
    n_pts = len(tracks.xyz)
    tracked_obs = np.zeros(n_pts, dtype=np.int32)
    class_votes: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_pts, dtype=np.int32))

    # Build fast lookup from image_id -> list of point indices observed in that image
    img_to_pt_indices: Dict[int, List[int]] = defaultdict(list)
    for pt_idx, img_set in enumerate(tracks.image_id_sets):
        for iid in img_set:
            img_to_pt_indices[iid].append(pt_idx)

    for img_id, im in train_extr:
        pt_list = img_to_pt_indices.get(img_id)
        if not pt_list:
            continue
        pt_arr = np.asarray(pt_list, dtype=np.int64)
        cam = intrinsics[im.camera_id]
        w, h = img_sizes[im.name]

        u, v, z, valid = project_points_to_colmap_image(tracks.xyz[pt_arr], im, cam, w, h)
        vis_idx = pt_arr[valid]
        if len(vis_idx) == 0:
            continue
        tracked_obs[vis_idx] += 1
        u_vis = u[valid]
        v_vis = v[valid]

        # Union masks per class (or across all fg classes when class_agnostic) so each point gets <= 1 vote per frame
        cls_masks: Dict[str, np.ndarray] = {}
        for det in all_detections[im.name]:
            if det.class_name in ignore_set:
                continue
            if target_set is not None and det.class_name not in target_set:
                continue
            m = _unpack_mask(det)
            if class_agnostic and m.mean() > 0.45:
                continue
            key = "__fg__" if class_agnostic else det.class_name
            cls_masks[key] = m if key not in cls_masks else (cls_masks[key] | m)

        for cname, mask_bool in cls_masks.items():
            hits = mask_bool[v_vis, u_vis]
            class_votes[cname][vis_idx[hits]] += 1

    # 3. Cluster clean 3D core points into distinct object instances
    if n_pts >= 20:
        q_low, q_high = np.percentile(tracks.xyz, [5.0, 95.0], axis=0)
        scene_diag = float(np.linalg.norm(q_high - q_low))
    else:
        scene_diag = float(np.linalg.norm(tracks.xyz.max(axis=0) - tracks.xyz.min(axis=0))) if n_pts > 0 else 1.0
    eps_dbscan = max(scene_diag * 0.025, 0.05)

    candidate_objects: List[Tuple[str, np.ndarray]] = []  # (class_name, point_indices)
    assigned_mask = np.zeros(n_pts, dtype=bool)

    if class_agnostic:
        # Pool all foreground votes (<= 1 per frame via "__fg__"), then separate by 3D track co-visibility
        total_fg_votes = class_votes.get("__fg__", np.zeros(n_pts, dtype=np.int32))
        ratio = total_fg_votes / np.maximum(tracked_obs, 1)
        fg_idx = np.where((tracked_obs >= min_tracked_obs) & (ratio >= min_vote_ratio))[0]
        if len(fg_idx) >= min_cluster_points:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(tracks.xyz[fg_idx])
            pcd_clean, inlier_local = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            fg_clean = fg_idx[np.asarray(inlier_local, dtype=np.int64)]
            if len(fg_clean) >= min_cluster_points:
                # Build compact per-view instance ID matrix ONLY for fg_clean
                inst_mat = np.full((len(fg_clean), len(train_extr)), -1, dtype=np.int16)
                fg_global_to_local = np.full(n_pts, -1, dtype=np.int32)
                fg_global_to_local[fg_clean] = np.arange(len(fg_clean), dtype=np.int32)
                fg_inst_names: Dict[Tuple[int, int], str] = {}

                for v_col, (img_id, im) in enumerate(train_extr):
                    pt_list = img_to_pt_indices.get(img_id)
                    if not pt_list:
                        continue
                    pt_arr = np.asarray(pt_list, dtype=np.int64)
                    local_arr = fg_global_to_local[pt_arr]
                    keep_fg = local_arr >= 0
                    if not np.any(keep_fg):
                        continue
                    pt_fg = pt_arr[keep_fg]
                    loc_fg = local_arr[keep_fg]

                    cam = intrinsics[im.camera_id]
                    w, h = img_sizes[im.name]
                    u, v, z, valid = project_points_to_colmap_image(tracks.xyz[pt_fg], im, cam, w, h)
                    if not np.any(valid):
                        continue
                    u_v, v_v, loc_v = u[valid], v[valid], loc_fg[valid]

                    # Paint smaller masks over larger masks; skip giant background-like masks (>45% frame)
                    unpacked = []
                    for d in all_detections[im.name]:
                        if d.class_name in ignore_set or (target_set is not None and d.class_name not in target_set):
                            continue
                        m_b = _unpack_mask(d)
                        if m_b.mean() <= 0.45:
                            unpacked.append((m_b, d.class_name))
                    unpacked.sort(key=lambda x: -int(x[0].sum()))
                    inst_map = np.full((h, w), -1, dtype=np.int16)
                    for d_id, (m_b, d_cname) in enumerate(unpacked):
                        inst_map[m_b] = d_id
                        fg_inst_names[(v_col, d_id)] = d_cname
                    inst_mat[loc_v, v_col] = inst_map[v_v, u_v]

                labels = _cluster_covisibility(tracks.xyz[fg_clean], inst_mat, eps=eps_dbscan)
                unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
                for lbl, cnt in sorted(zip(unique_labels, counts), key=lambda x: -x[1]):
                    if cnt < min_cluster_points:
                        continue
                    loc_c = np.where(labels == lbl)[0]
                    # Pick most frequent class_name among 2D masks hit by this cluster
                    name_counts: Dict[str, int] = defaultdict(int)
                    sub_mat = inst_mat[loc_c]
                    for v_col in range(sub_mat.shape[1]):
                        ids = sub_mat[:, v_col]
                        for d_id in ids[ids >= 0]:
                            name_counts[fg_inst_names[(v_col, int(d_id))]] += 1
                    dom_name = max(name_counts.items(), key=lambda kv: kv[1])[0] if name_counts else "object"
                    candidate_objects.append((dom_name, fg_clean[loc_c]))
    else:
        for cname, votes in sorted(class_votes.items(), key=lambda kv: -int(kv[1].sum())):
            ratio = votes / np.maximum(tracked_obs, 1)
            fg_idx = np.where((tracked_obs >= min_tracked_obs) & (ratio >= min_vote_ratio) & (~assigned_mask))[0]
            if len(fg_idx) < min_cluster_points:
                continue

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(tracks.xyz[fg_idx])
            pcd_clean, inlier_local = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            fg_clean = fg_idx[np.asarray(inlier_local, dtype=np.int64)]
            if len(fg_clean) < min_cluster_points:
                continue

            labels = _cluster_dbscan_bounded(pcd_clean, eps_dbscan, min_cluster_points)
            unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
            for lbl, cnt in sorted(zip(unique_labels, counts), key=lambda x: -x[1]):
                if cnt < min_cluster_points:
                    continue
                cluster_pts = fg_clean[labels == lbl]
                candidate_objects.append((cname, cluster_pts))

    # Keep top `max_objects` largest 3D clusters
    candidate_objects.sort(key=lambda x: -len(x[1]))
    candidate_objects = candidate_objects[:max_objects]

    # 4. Expand each 3D object seed cloud within its padded 3D bounding box using multi-view projection
    #    (picks up valid COLMAP points whose tracks didn't hit min_tracked_obs during voting)
    final_obj_indices: List[Tuple[str, np.ndarray]] = []
    for cname, core_idx in candidate_objects:
        core_unassigned = core_idx[~assigned_mask[core_idx]]
        if len(core_unassigned) == 0:
            continue
        core_pts = tracks.xyz[core_unassigned]
        c_min = core_pts.min(axis=0)
        c_max = core_pts.max(axis=0)
        pad = np.maximum((c_max - c_min) * 0.08, 0.02)
        in_box = np.all((tracks.xyz >= (c_min - pad)) & (tracks.xyz <= (c_max + pad)), axis=1)
        # Require majority votes if observed, or belong to core; never steal points already assigned
        if class_agnostic:
            ratio = class_votes.get("__fg__", np.zeros(n_pts, dtype=np.int32)) / np.maximum(tracked_obs, 1)
        else:
            ratio = class_votes[cname] / np.maximum(tracked_obs, 1)
        expanded = np.where(in_box & (~assigned_mask) & ((tracked_obs == 0) | (ratio >= 0.45)))[0]
        merged = np.unique(np.concatenate([core_unassigned, expanded]))
        final_obj_indices.append((cname, merged))
        assigned_mask[merged] = True

    # 5. Associate 2D masks in all views to consistent 3D object IDs and compute occluder masks
    masks_cache_path = os.path.join(output_dir, "masks_cache.npz")
    obj_train_views: List[List[str]] = [[] for _ in final_obj_indices]
    obj_test_views: List[List[str]] = [[] for _ in final_obj_indices]

    with zipfile.ZipFile(
        masks_cache_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as zf:
        for img_id, im in sorted_extr:
            cam = intrinsics[im.camera_id]
            w, h = img_sizes[im.name]
            dets = all_detections.pop(im.name)
            is_test = im.name in test_names

            # Project each 3D object's points to find visible depth & 2D support
            obj_proj_uvz: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for _, pt_idx in final_obj_indices:
                u, v, z, valid = project_points_to_colmap_image(tracks.xyz[pt_idx], im, cam, w, h)
                obj_proj_uvz.append((u[valid], v[valid], z[valid]))

            # Match each 2D detection to best 3D object instance of matching class
            per_obj_mask = [np.zeros((h, w), dtype=np.uint8) for _ in final_obj_indices]
            per_obj_depth = [np.inf for _ in final_obj_indices]
            hand_or_person = np.zeros((h, w), dtype=np.uint8)

            for det in dets:
                m_bool = _unpack_mask(det)
                if det.class_name in ignore_set:
                    hand_or_person = np.maximum(hand_or_person, m_bool.astype(np.uint8))
                    continue
                best_obj = -1
                best_hits = 0
                best_med_z = np.inf
                for obj_idx, (cname, _) in enumerate(final_obj_indices):
                    if not class_agnostic and det.class_name != cname:
                        continue
                    u, v, z = obj_proj_uvz[obj_idx]
                    if len(u) == 0:
                        continue
                    hits_mask = m_bool[v, u]
                    n_hits = int(hits_mask.sum())
                    if n_hits > best_hits and n_hits >= max(10, int(0.02 * len(u))):
                        best_hits = n_hits
                        best_obj = obj_idx
                        best_med_z = float(np.median(z[hits_mask]))
                if best_obj >= 0:
                    per_obj_mask[best_obj] = np.maximum(per_obj_mask[best_obj], m_bool.astype(np.uint8))
                    per_obj_depth[best_obj] = min(per_obj_depth[best_obj], best_med_z)

            # Stream per-object mask & depth-ordered occluder mask directly into masks_cache.npz
            fg_union = np.zeros((h, w), dtype=np.uint8)
            for obj_idx in range(len(final_obj_indices)):
                m_k = per_obj_mask[obj_idx]
                if m_k.sum() > 0:
                    fg_union = np.maximum(fg_union, m_k)
                    if is_test:
                        obj_test_views[obj_idx].append(im.name)
                    else:
                        obj_train_views[obj_idx].append(im.name)

                # Occluders = person/hand + other foreground objects closer to camera
                occ_k = hand_or_person.copy()
                for other_idx in range(len(final_obj_indices)):
                    if other_idx == obj_idx:
                        continue
                    if per_obj_mask[other_idx].sum() > 0 and per_obj_depth[other_idx] < per_obj_depth[obj_idx]:
                        occ_k = np.maximum(occ_k, per_obj_mask[other_idx])

                _write_npy_to_zip(zf, f"{im.name}__obj_{obj_idx}", m_k)
                _write_npy_to_zip(zf, f"{im.name}__occ_{obj_idx}", occ_k)

            _write_npy_to_zip(zf, f"{im.name}__fg_union", fg_union)
            _write_npy_to_zip(zf, f"{im.name}__person", hand_or_person)

    # 6. Save per-object seed PLYs and background PLY
    discovered_objs: List[DiscoveredObject] = []
    for obj_idx, (cname, pt_idx) in enumerate(final_obj_indices):
        pts = tracks.xyz[pt_idx]
        cols = tracks.rgb[pt_idx]
        centroid, bmin, bmax, radius = _compute_obb_or_aabb_extent(pts)
        ply_path = os.path.join(output_dir, f"seed_obj_{obj_idx}_{cname.replace(' ', '_')}.ply")
        _write_ply(ply_path, pts, cols)

        discovered_objs.append(
            DiscoveredObject(
                obj_id=obj_idx,
                class_name=cname,
                num_seed_points=int(len(pts)),
                centroid=centroid.tolist(),
                bbox_min=bmin.tolist(),
                bbox_max=bmax.tolist(),
                extent_radius=radius,
                seed_ply_path=ply_path,
                train_view_names=obj_train_views[obj_idx],
                test_view_names=obj_test_views[obj_idx],
            )
        )
        print(
            f"[Discovery] Object {obj_idx} [{cname}]: {len(pts)} seed pts, "
            f"radius={radius:.2f}, train_views={len(obj_train_views[obj_idx])}, "
            f"test_views={len(obj_test_views[obj_idx])}"
        )

    bg_idx = np.where(~assigned_mask)[0]
    bg_ply_path = os.path.join(output_dir, "seed_background.ply")
    _write_ply(bg_ply_path, tracks.xyz[bg_idx], tracks.rgb[bg_idx])
    print(f"[Discovery] Background: {len(bg_idx)} seed pts -> {bg_ply_path}")

    result = SceneDiscoveryResult(
        scene_dir=scene_dir,
        output_dir=output_dir,
        objects=discovered_objs,
        background_ply_path=bg_ply_path,
        masks_cache_path=masks_cache_path,
        test_image_names=[v.name for _, v in test_extr],
        train_image_names=[v.name for _, v in train_extr],
    )

    meta_path = os.path.join(output_dir, "discovery.json")
    with open(meta_path, "w") as f:
        json.dump(
            {
                "scene_dir": result.scene_dir,
                "output_dir": result.output_dir,
                "background_ply_path": result.background_ply_path,
                "masks_cache_path": result.masks_cache_path,
                "train_image_names": result.train_image_names,
                "test_image_names": result.test_image_names,
                "objects": [asdict(o) for o in result.objects],
            },
            f,
            indent=2,
        )

    return result
