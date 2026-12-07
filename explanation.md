# Object-Aware 3D Gaussian Splatting: Method, Implementation & Results

## 1. Overview & Motivation

Standard 3D Gaussian Splatting (3DGS) allocates Gaussians uniformly across a scene without distinguishing discrete foreground objects from background surfaces. Under tight Gaussian budgets (or VRAM limits), uniform pruning deletes fine semi-transparent object geometry (such as leaves, spokes, and thin edges) alongside redundant background splats.

Our pipeline combines **Point-Cloud-First 3D Object Discovery** with a **Single-Pass `object_id`-Tagged FasterGS Trainer**:

1. **Stage 1 — 3D Object Discovery (`src/gaussian/object_discovery.py`):**
   - Uses COLMAP SfM camera poses and 2D–3D visibility tracks (`src/gaussian/colmap_utils.py`) paired with 2D instance segmentation (`src/detection/detector.py`, supporting closed-set `YOLO`, prompt-free `YOLOE-PF`, and `FastSAM`).
   - For prompt-free / class-agnostic detectors (`yoloe-26m-seg-pf.pt`), foreground points are separated using a **sparse $k$-NN 3D track co-visibility graph** (`_cluster_covisibility`: core-node agreement $\ge 70\%$ + boundary re-attachment) and surface-class filtering (`DEFAULT_SURFACE_IGNORE_CLASSES`) so touching objects do not merge across single-edge bridges.
   - Outputs disjoint per-object seed clouds (`seed_obj_*.ply`), `seed_background.ply`, and `masks_cache.npz` (streamed directly to zip with bit-packed intermediate masks and bounded voxel-downsampled DBSCAN to keep discovery under ~3.1 GB RAM).

2. **Stage 2 — Single-Pass `object_id`-Tagged FasterGS (`src/gaussian/trainer.py`):**
   - Instead of training $K+1$ separate models sequentially on masked crops (which adds loop overhead and causes background overlap on missed-detection views), all discovered `seed_obj_*.ply` (`object_id >= 0`) and `seed_background.ply` (`object_id == -1`) points are trained **together in a single FasterGS pass** (`FasterGSCudaBackend.diff_rasterize` + `FusedAdam`).
   - `object_id` tags are propagated across every clone, split, and prune step, preserving **compositional per-object isolation** (`isolate_tensors()`, `render()`, `save_ply()`) with zero extra training loops.
   - **Object-aware budget emphasis:**
     - **Lower densification threshold on tracked objects:** `fg_grad_thresh = 0.00018` (`object_id >= 0`) vs. `bg_grad_thresh = 0.00025` (`object_id == -1`).
     - **Contribution-based pruning priority:** When total Gaussians exceed a target budget (`250k`, `450k`, `700k`, `900k`), `update_pruning_scores` (Speedy-Splat pixel-contribution scoring) is weighted by **`1.5×`** for tracked objects (`fg_score_mult = 1.5`), steering the fixed Gaussian budget onto object geometry.

---

## 2. Borrowed vs. Custom Components

| Component | Source / Reference | Role in This Repo | How Our Use Differs |
| :--- | :--- | :--- | :--- |
| `Scene`, `GaussianModel`, `colmap_loader.py`, `l1_loss`, `ssim`, `simple-knn` | `third_party/gaussian-splatting` (Kerbl et al., 2023) | Baseline Vanilla 3DGS (`train.py`) & Gaussian parameter/COLMAP container | Extended `GaussianModel` training loop with `object_id` propagation and budget-capped pruning |
| `FasterGSCudaBackend` (`diff_rasterize`, `FusedAdam`, `update_pruning_scores`) | `third_party/faster-gaussian-splatting` (Hahlbohm et al., 2026) | Fast CUDA rasterizer, fused Adam, and Speedy-Splat contribution scoring | Extracted only the CUDA backend (avoiding `NeRFICG` framework coupling) and added `1.5×` foreground score weighting |
| `YOLO`, `YOLOE`, `FastSAM` | `ultralytics` (`8.4.217`) | 2D instance segmentation (`yolo26m-seg.pt`, `yoloe-26m-seg-pf.pt`) | Paired with 3D COLMAP track voting and sparse $k$-NN co-visibility clustering |
| `object_discovery.py`, `colmap_utils.py`, `trainer.py` | **Custom (this repo)** | Track-aware 3D discovery, co-visibility clustering, `object_id`-tagged trainer, object isolator | — |

---

## 3. Multi-Scene Results (`Mip-NeRF 360`, `images_4`, `7,000` iters, RTX 5070 12 GB)

Evaluated across **`bonsai`** (`37` test views), **`kitchen`** (`35` test views), and **`garden`** (`24` test views) using `yoloe-26m-seg-pf.pt` object tags and contribution-based pruning (`update_pruning_scores`), comparing **Uniform Speedy (`uniform_speedy`)** vs. **Object-Aware Speedy (`obj_aware_speedy`)**.

### 3-Scene Average (`bonsai` + `kitchen` + `garden`)

| Budget | Variant | Avg `.ply` Size | Avg Time | Avg Gaussians (`fg`) | Avg PSNR ↑ | Avg SSIM ↑ | Avg MS-SSIM ↑ | Avg LPIPS ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **250k** | `uniform_speedy` | `59.1 MB` | `58.19s` | `250,000` (`14.2k`) | `24.51` | `0.7890` | `0.8837` | `0.3048` |
| **250k** | `obj_aware_speedy` | `59.1 MB` | **`56.94s`** | `250,000` (`19.9k`) | **`25.57`** | **`0.8119`** | **`0.9043`** | **`0.2836`** |
| **450k** | `uniform_speedy` | `106.4 MB` | `67.14s` | `450,000` (`26.8k`) | `26.95` | `0.8522` | `0.9341` | `0.2322` |
| **450k** | `obj_aware_speedy` | `106.4 MB` | **`65.37s`** | `450,000` (`39.7k`) | **`27.21`** | **`0.8599`** | **`0.9394`** | **`0.2249`** |
| **700k** | `uniform_speedy` | `165.6 MB` | `75.58s` | `700,000` (`43.9k`) | `27.60` | `0.8736` | `0.9462` | `0.2036` |
| **700k** | `obj_aware_speedy` | `165.4 MB` | **`71.29s`** | `699,181` (`65.3k`) | **`27.85`** | **`0.8763`** | **`0.9491`** | **`0.2016`** |
| **900k** | `uniform_speedy` | `212.6 MB` | `79.12s` | `898,945` (`57.6k`) | `27.82` | `0.8804` | `0.9497` | `0.1920` |
| **900k** | `obj_aware_speedy` | `207.5 MB` | **`71.46s`** | `877,174` (`88.6k`) | **`28.05`** | **`0.8821`** | **`0.9522`** | **`0.1919`** |

*(Standard binary float32 3DGS `.ply` uses `248 bytes/Gaussian` $\approx 236.5\text{ MB}$ per 1M Gaussians.)*

### Per-Scene & Averaged BD-Rate (`obj_aware_speedy` vs. `uniform_speedy`)
*(Piecewise-linear integration in $\log_{10}(\text{Gaussians})$; negative = fewer Gaussians needed at equal quality.)*

| Scene | BD-Rate (PSNR) | BD-Rate (SSIM) | BD-Rate (MS-SSIM) | BD-Rate (LPIPS) |
| :--- | :---: | :---: | :---: | :---: |
| **`bonsai`** (`37` test views) | `-21.29%` | `-22.77%` | `-21.82%` | `-14.46%` |
| **`kitchen`** (`35` test views) | `-10.55%` | `-8.93%` | `-7.13%` | `-8.11%` |
| **`garden`** (`24` test views) | `-18.14%` | `-10.41%` | `-16.29%` | `-7.06%` |
| **3-Scene Average** | **`-16.01%`** | **`-12.81%`** | **`-15.05%`** | **`-9.39%`** |

Full per-run metrics are stored in [`results/multiscene_speedy_results.json`](results/multiscene_speedy_results.json).

---

## 4. Visual Side-by-Side Comparisons (`bonsai`, `DSCF5749.JPG`)

Comparisons of `Uniform` vs. `YOLO26m-COCO` vs. `YOLOE-PF CoVis` vs. `Ground Truth` (under FasterGS opacity-budgeted training):

- **250k:** ![250k comparison](results/renders/sbs4_250k.png)
- **450k:** ![450k comparison](results/renders/sbs4_450k.png)
- **700k:** ![700k comparison](results/renders/sbs4_700k.png)
- **900k:** ![900k comparison](results/renders/sbs4_900k.png)

---

## 5. Quick Usage & Tests

```bash
# Run full unit test suite (31 tests)
.venv/bin/pytest -v
```

```python
from src.gaussian.object_discovery import discover_scene_objects
from src.gaussian.trainer import TrainingBudgetConfig, train_object_aware_fastergs

# 1. Discover disjoint 3D object seed clouds + background
discover_scene_objects(
    scene_dir="data/mipnerf360/bonsai",
    output_dir="outputs/discovery_bonsai_pf",
    yolo_weights="yoloe-26m-seg-pf.pt",
    images_subdir="images_4",
)

# 2. Single-pass object-aware FasterGS training
trained = train_object_aware_fastergs(
    scene_dir="data/mipnerf360/bonsai",
    discovery_dir="outputs/discovery_bonsai_pf",
    output_dir="outputs/bonsai_450k",
    images_subdir="images_4",
    cfg=TrainingBudgetConfig(budget=450_000),
)

# 3. Isolate and export a specific object
trained.save_ply("outputs/bonsai_450k/obj_0.ply", object_ids_to_keep=[0], include_background=False)
```
