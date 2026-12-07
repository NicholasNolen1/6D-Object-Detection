"""
Single-Pass Object-Aware FasterGS Trainer and Scene Isolator.

Trains a unified GaussianModel with per-Gaussian `object_id` tags (`>= 0` for
discovered objects, `-1` for background) using FasterGSCudaBackend (`diff_rasterize`,
`FusedAdam`, and optional `update_pruning_scores`), and supports isolating/rendering
any object or subset of objects from the trained model.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
import math
import os
from random import randint
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.gaussian import ensure_fastergs_on_path, ensure_og3dgs_on_path

ensure_og3dgs_on_path()
ensure_fastergs_on_path()

from arguments import ModelParams, OptimizationParams  # noqa: E402
from scene import GaussianModel, Scene  # noqa: E402
from scene.dataset_readers import fetchPly  # noqa: E402
from utils.general_utils import build_rotation  # noqa: E402
from utils.graphics_utils import BasicPointCloud  # noqa: E402
from utils.loss_utils import l1_loss, ssim  # noqa: E402
from FasterGSCudaBackend.torch_bindings.adam import FusedAdam  # noqa: E402
from FasterGSCudaBackend.torch_bindings.rasterization import (  # noqa: E402
    RasterizerSettings,
    diff_rasterize,
    update_pruning_scores,
)


@dataclass
class TrainingBudgetConfig:
    """Hyperparameters controlling object-aware densification and budget pruning."""
    iterations: int = 7000
    budget: Optional[int] = None
    fg_grad_thresh: float = 0.00018
    bg_grad_thresh: float = 0.00025
    bg_densify_until: Optional[int] = None
    min_opacity: float = 0.005
    fg_score_mult: float = 1.5
    use_contribution_pruning: bool = True
    sh_degree: int = 3


@dataclass
class TrainedObjectScene:
    """Trained object-tagged 3DGS scene supporting per-object isolation and rendering."""
    gaussians: GaussianModel
    object_ids: torch.Tensor
    scene: Scene
    train_time_s: float
    peak_vram_gb: float

    def selection_mask(
        self,
        object_ids_to_keep: Optional[Sequence[int]] = None,
        include_background: bool = True,
    ) -> torch.Tensor:
        """Returns a boolean mask over Gaussians for the requested object subset."""
        if object_ids_to_keep is None and include_background:
            return torch.ones(self.object_ids.shape[0], dtype=torch.bool, device=self.object_ids.device)
        mask = torch.zeros(self.object_ids.shape[0], dtype=torch.bool, device=self.object_ids.device)
        if object_ids_to_keep is not None:
            for oid in object_ids_to_keep:
                mask |= (self.object_ids == int(oid))
        else:
            mask |= (self.object_ids >= 0)
        if include_background:
            mask |= (self.object_ids < 0)
        return mask

    def isolate_tensors(
        self,
        object_ids_to_keep: Optional[Sequence[int]] = None,
        include_background: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns Gaussian parameter tensors filtered to the requested object collection."""
        mask = self.selection_mask(object_ids_to_keep, include_background=include_background)
        return (
            self.gaussians._xyz[mask],
            self.gaussians._scaling[mask],
            self.gaussians._rotation[mask],
            self.gaussians._opacity[mask],
            self.gaussians._features_dc[mask],
            self.gaussians._features_rest[mask],
        )

    @torch.no_grad()
    def render(
        self,
        cam,
        object_ids_to_keep: Optional[Sequence[int]] = None,
        include_background: bool = True,
        bg_color: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Renders a view using only the selected object/background Gaussians."""
        bg = bg_color if bg_color is not None else torch.zeros(3, dtype=torch.float32, device="cuda")
        xyz, scaling, rotation, opacity, f_dc, f_rest = self.isolate_tensors(
            object_ids_to_keep=object_ids_to_keep,
            include_background=include_background,
        )
        sh_bases = (self.gaussians.active_sh_degree + 1) ** 2
        settings = make_rasterizer_settings(cam, sh_bases, bg)
        return torch.clamp(
            diff_rasterize(
                xyz, scaling, rotation, opacity, f_dc, f_rest,
                torch.empty(0, device="cuda"), settings,
            ),
            0.0,
            1.0,
        )

    def save_ply(
        self,
        path: str,
        object_ids_to_keep: Optional[Sequence[int]] = None,
        include_background: bool = True,
    ) -> float:
        """Saves the full or isolated Gaussian collection to a binary PLY and returns size in MB."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if object_ids_to_keep is None and include_background:
            self.gaussians.save_ply(path)
        else:
            from plyfile import PlyData, PlyElement
            mask = self.selection_mask(object_ids_to_keep, include_background=include_background)
            xyz = self.gaussians._xyz[mask].detach().cpu().numpy()
            normals = np.zeros_like(xyz)
            f_dc = self.gaussians._features_dc[mask].detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            f_rest = self.gaussians._features_rest[mask].detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            opacities = self.gaussians._opacity[mask].detach().cpu().numpy()
            scale = self.gaussians._scaling[mask].detach().cpu().numpy()
            rotation = self.gaussians._rotation[mask].detach().cpu().numpy()
            attrs = self.gaussians.construct_list_of_attributes()
            dtype_full = [(a, "f4") for a in attrs]
            elements = np.empty(xyz.shape[0], dtype=dtype_full)
            elements[:] = list(map(tuple, np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)))
            PlyData([PlyElement.describe(elements, "vertex")]).write(path)
        return os.path.getsize(path) / (1024 ** 2)


def make_rasterizer_settings(cam, active_sh_bases: int, bg_color: torch.Tensor) -> RasterizerSettings:
    """Converts a 3DGS Camera into FasterGSCudaBackend RasterizerSettings."""
    w, h = cam.image_width, cam.image_height
    fx = w / (2.0 * math.tan(cam.FoVx * 0.5))
    fy = h / (2.0 * math.tan(cam.FoVy * 0.5))
    return RasterizerSettings(
        w2c=cam.world_view_transform.T.contiguous(),
        cam_position=cam.camera_center,
        bg_color=bg_color,
        active_sh_bases=active_sh_bases,
        width=w,
        height=h,
        focal_x=fx,
        focal_y=fy,
        center_x=w * 0.5,
        center_y=h * 0.5,
        near_plane=cam.znear,
        far_plane=cam.zfar,
        proper_antialiasing=False,
    )


def load_tagged_point_cloud(discovery_dir: str) -> Tuple[BasicPointCloud, torch.Tensor, dict]:
    """Loads per-object and background seed PLYs into one BasicPointCloud + object_id tensor."""
    with open(os.path.join(discovery_dir, "discovery.json")) as f:
        meta = json.load(f)

    xyz_all, rgb_all, obj_ids_all = [], [], []
    for obj in meta["objects"]:
        oid = int(obj["obj_id"])
        pcd = fetchPly(obj["seed_ply_path"])
        xyz_all.append(pcd.points)
        rgb_all.append(pcd.colors)
        obj_ids_all.append(np.full(len(pcd.points), oid, dtype=np.int32))

    bg_pcd = fetchPly(meta["background_ply_path"])
    xyz_all.append(bg_pcd.points)
    rgb_all.append(bg_pcd.colors)
    obj_ids_all.append(np.full(len(bg_pcd.points), -1, dtype=np.int32))

    xyz = np.concatenate(xyz_all, axis=0)
    rgb = np.concatenate(rgb_all, axis=0)
    obj_ids = torch.from_numpy(np.concatenate(obj_ids_all, axis=0)).cuda()
    return BasicPointCloud(points=xyz, colors=rgb, normals=np.zeros_like(xyz)), obj_ids, meta


def compute_contribution_scores(g: GaussianModel, train_cams: list, bg: torch.Tensor) -> torch.Tensor:
    """Computes per-Gaussian pixel-rendering contribution scores across training views."""
    scores = torch.zeros(g._xyz.shape[0], device="cuda", dtype=torch.float32)
    sh_bases = (g.active_sh_degree + 1) ** 2
    with torch.inference_mode():
        for cam in train_cams:
            update_pruning_scores(
                scores=scores,
                means=g._xyz,
                scales=g._scaling,
                rotations=g._rotation,
                opacities=g._opacity,
                sh_coefficients_0=g._features_dc,
                sh_coefficients_rest=g._features_rest,
                rasterizer_settings=make_rasterizer_settings(cam, sh_bases, bg),
            )
    return scores


def object_aware_densify_and_prune(
    g: GaussianModel,
    densify_info: torch.Tensor,
    obj_ids: torch.Tensor,
    train_cams: list,
    bg: torch.Tensor,
    extent: float,
    cfg: TrainingBudgetConfig,
    allow_bg_densify: bool = True,
) -> torch.Tensor:
    """Densifies and prunes Gaussians while propagating `object_id` tags."""
    g.tmp_radii = torch.zeros(g._xyz.shape[0], dtype=torch.int32, device="cuda")
    grads = densify_info[1] / densify_info[0].clamp_min(1.0)
    is_fg = obj_ids >= 0
    thresh = torch.where(is_fg, cfg.fg_grad_thresh, cfg.bg_grad_thresh)
    high_grad = grads >= thresh
    if not allow_bg_densify:
        high_grad = high_grad & is_fg

    scales_max = torch.max(g.get_scaling, dim=1).values
    is_small = scales_max <= g.percent_dense * extent
    clone_mask = high_grad & is_small
    split_mask = high_grad & (~is_small)

    new_parts, new_ids = {}, []
    if clone_mask.any():
        new_parts["clone"] = (
            g._xyz[clone_mask], g._features_dc[clone_mask], g._features_rest[clone_mask],
            g._opacity[clone_mask], g._scaling[clone_mask], g._rotation[clone_mask],
        )
        new_ids.append(obj_ids[clone_mask])

    if split_mask.any():
        N = 2
        stds = g.get_scaling[split_mask].repeat(N, 1)
        samples = torch.normal(mean=torch.zeros((stds.size(0), 3), device="cuda"), std=stds)
        rots = build_rotation(g._rotation[split_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + g.get_xyz[split_mask].repeat(N, 1)
        new_scaling = g.scaling_inverse_activation(g.get_scaling[split_mask].repeat(N, 1) / (0.8 * N))
        new_parts["split"] = (
            new_xyz, g._features_dc[split_mask].repeat(N, 1, 1), g._features_rest[split_mask].repeat(N, 1, 1),
            g._opacity[split_mask].repeat(N, 1), new_scaling, g._rotation[split_mask].repeat(N, 1),
        )
        new_ids.append(obj_ids[split_mask].repeat(N))

    if new_ids:
        cat_vals = [torch.cat([new_parts[k][i] for k in new_parts], dim=0) for i in range(6)]
        g.densification_postfix(*cat_vals, torch.zeros(cat_vals[0].shape[0], device="cuda"))
        obj_ids = torch.cat([obj_ids] + new_ids, dim=0)
        ext_split = torch.cat([split_mask, torch.zeros(cat_vals[0].shape[0], dtype=torch.bool, device="cuda")], dim=0)
    else:
        ext_split = split_mask

    prune_mask = (g.get_opacity < cfg.min_opacity).squeeze() | ext_split | (g.get_scaling.max(dim=1).values > 0.1 * extent)

    if cfg.budget is not None:
        keep_count = int((~prune_mask).sum().item())
        if keep_count > cfg.budget:
            excess = keep_count - cfg.budget
            alive_idx = torch.where(~prune_mask)[0]
            if cfg.use_contribution_pruning:
                contrib = compute_contribution_scores(g, train_cams, bg)
                score = contrib[alive_idx]
                if cfg.fg_score_mult != 1.0:
                    score = score * torch.where(obj_ids[alive_idx] >= 0, cfg.fg_score_mult, 1.0)
            else:
                score = g.get_opacity[alive_idx].squeeze()
                if cfg.fg_score_mult != 1.0:
                    score = score + 0.15 * (obj_ids[alive_idx] >= 0).float()
            _, drop_order = torch.topk(score, k=excess, largest=False)
            prune_mask[alive_idx[drop_order]] = True

    g.prune_points(prune_mask)
    return obj_ids[~prune_mask]


def train_object_aware_fastergs(
    scene_dir: str,
    discovery_dir: str,
    output_dir: str,
    images_subdir: str = "images",
    cfg: Optional[TrainingBudgetConfig] = None,
    llffhold: int = 8,
) -> TrainedObjectScene:
    """Trains a single-pass object-tagged FasterGS model on a COLMAP scene."""
    if cfg is None:
        cfg = TrainingBudgetConfig()
    os.makedirs(output_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    pcd, init_obj_ids, _ = load_tagged_point_cloud(discovery_dir)
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    args = parser.parse_args([
        "-s", scene_dir,
        "-i", images_subdir,
        "-m", output_dir,
        "--eval",
        "--iterations", str(cfg.iterations),
    ])
    dataset = lp.extract(args)
    opt = op.extract(args)

    g = GaussianModel(cfg.sh_degree, "default")
    scene = Scene(dataset, g)
    train_cams = scene.getTrainCameras().copy()
    g.create_from_pcd(pcd, train_cams, scene.cameras_extent)
    g.training_setup(opt)
    g.optimizer = FusedAdam(g.optimizer.param_groups, lr=0.0, eps=1e-15)

    obj_ids = init_obj_ids.clone()
    densify_info = torch.zeros((2, g._xyz.shape[0]), dtype=torch.float32, device="cuda")
    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    bg_cutoff = cfg.bg_densify_until if cfg.bg_densify_until is not None else opt.densify_until_iter
    stack = train_cams.copy()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for it in range(1, cfg.iterations + 1):
        g.update_learning_rate(it)
        if it % 1000 == 0:
            g.oneupSHdegree()
        if not stack:
            stack = train_cams.copy()
        cam = stack.pop(randint(0, len(stack) - 1))

        if densify_info.shape[1] != g._xyz.shape[0]:
            densify_info = torch.zeros((2, g._xyz.shape[0]), dtype=torch.float32, device="cuda")

        settings = make_rasterizer_settings(cam, (g.active_sh_degree + 1) ** 2, bg)
        img = diff_rasterize(
            g._xyz, g._scaling, g._rotation, g._opacity, g._features_dc, g._features_rest,
            densify_info if it < opt.densify_until_iter else torch.empty(0, device="cuda"),
            settings,
        )
        gt = cam.original_image.cuda()
        loss = (1.0 - opt.lambda_dssim) * l1_loss(img, gt) + opt.lambda_dssim * (1.0 - ssim(img, gt))
        loss.backward()

        with torch.no_grad():
            if it < opt.densify_until_iter:
                if it > opt.densify_from_iter and it % opt.densification_interval == 0:
                    obj_ids = object_aware_densify_and_prune(
                        g=g, densify_info=densify_info, obj_ids=obj_ids, train_cams=train_cams, bg=bg,
                        extent=scene.cameras_extent, cfg=cfg, allow_bg_densify=(it <= bg_cutoff),
                    )
                    densify_info = torch.zeros((2, g._xyz.shape[0]), dtype=torch.float32, device="cuda")
                if it % opt.opacity_reset_interval == 0:
                    g.reset_opacity()
            g.optimizer.step()
            g.optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return TrainedObjectScene(
        gaussians=g,
        object_ids=obj_ids,
        scene=scene,
        train_time_s=train_time_s,
        peak_vram_gb=peak_vram_gb,
    )


@torch.no_grad()
def evaluate_test_views(trained: TrainedObjectScene, lpips_fn=None) -> Dict[str, float]:
    """Evaluates full-scene PSNR, SSIM, MS-SSIM, and optional LPIPS across all held-out test views."""
    from pytorch_msssim import ms_ssim

    test_cams = trained.scene.getTestCameras()
    bg = torch.zeros(3, dtype=torch.float32, device="cuda")
    psnrs, ssims, msssims, lpipss = [], [], [], []

    for cam in test_cams:
        img = trained.render(cam, bg_color=bg)
        gt = torch.clamp(cam.original_image.cuda(), 0.0, 1.0)
        mse = ((img - gt) ** 2).mean().item()
        psnrs.append(-10.0 * math.log10(max(mse, 1e-10)))
        ssims.append(ssim(img, gt).item())
        msssims.append(ms_ssim(img.unsqueeze(0), gt.unsqueeze(0), data_range=1.0).item())
        if lpips_fn is not None:
            lpipss.append(lpips_fn(img.unsqueeze(0) * 2.0 - 1.0, gt.unsqueeze(0) * 2.0 - 1.0).item())

    out = {
        "num_test_views": len(test_cams),
        "total_gaussians": int(trained.gaussians._xyz.shape[0]),
        "fg_gaussians": int((trained.object_ids >= 0).sum().item()),
        "bg_gaussians": int((trained.object_ids < 0).sum().item()),
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "ms_ssim": float(np.mean(msssims)),
    }
    if lpipss:
        out["lpips"] = float(np.mean(lpipss))
    return out
