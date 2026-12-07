"""
Object-Specific 3D Gaussian Splatting & Multi-View Scene Composition Module.

Integrates the Point-Cloud-First object discovery paradigm with the official
3D Gaussian Splatting rasterizer and model representations.
"""

import os
import sys


def ensure_og3dgs_on_path() -> str:
    """Adds third_party/gaussian-splatting and its compiled submodules to sys.path."""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    og3dgs_dir = os.path.join(repo_root, "third_party", "gaussian-splatting")
    knn_dir = os.path.join(og3dgs_dir, "submodules", "simple-knn")
    rast_dir = os.path.join(og3dgs_dir, "submodules", "diff-gaussian-rasterization")

    for p in (rast_dir, knn_dir, og3dgs_dir):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    return og3dgs_dir


def ensure_fastergs_on_path() -> str:
    """Adds third_party/faster-gaussian-splatting/FasterGSCudaBackend to sys.path."""
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    backend_parent = os.path.join(repo_root, "third_party", "faster-gaussian-splatting", "FasterGSCudaBackend")
    if os.path.isdir(backend_parent) and backend_parent not in sys.path:
        sys.path.insert(0, backend_parent)
    return backend_parent
