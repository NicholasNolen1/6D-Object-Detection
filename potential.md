# Potential Features & Future Research Ideas

## 1. Generative AI 3D Inpainting / Surface Completion for Manipulator Cutouts
* **Concept:** When human hands or robot grippers hold and manipulate objects in real-world RGB-D video, fingers inevitably occlude parts of the object surface.
* **Our Strict Stance:** During tracking and reconstruction, hand/gripper regions are strictly excised ($M_{\text{obj}} \setminus M_{\text{hand}}$) to prevent hand geometry from morphing or warping the rigid object into a bumpy shape.
* **Potential Post-Processing Step:**
  * Once the genuine rigid canonical point cloud or 3D Gaussian Splat model is reconstructed with cutouts from finger occlusions, an optional Generative AI 3D diffusion / inpainting model (e.g., Shap-E, Point-E, TripoSR, or 3D Gaussian inpainting) could be run **strictly as an optional post-processing step**.
  * **Rule:** Clearly mark and separate the empirically observed surface points from the generative infilled surface points so that ground truth evaluation is never contaminated by hallucinations.

## 2. Dynamic 3D Gaussian Splatting (3DGS) Optimization
* Implement differentiable 3D Gaussian rasterization directly on the clean, hand-excised canonical seed points.
* Optimize Gaussian opacities, scales, and spherical harmonics against real multi-view RGB frames to produce photorealistic real-time novel-view rendering.

## 3. Dedicated Hand Pose & Contact Estimation (MANO Model)
* Jointly track the 3D hand (e.g. using HaMeR / MANO) and the 6D object pose to explicitly model hand-object contact surfaces and physics-based grasping constraints.
