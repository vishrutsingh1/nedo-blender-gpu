# NeDO Cloth (GPU) for Blender — v0.2.0

Runs NVIDIA / Dalian University of Technology's **Neural Deformable Optimizer (NeDO)** inside Blender,
on an NVIDIA GPU via NVIDIA Warp (CUDA), or on any CPU (incl. Apple Silicon) via a NumPy network.

## Features
- Official NeDO Warp kernels (energies, contact, penetration-free DAT); network matches the official
  PyTorch network to ~2e-6 on GPU and CPU paths (`tests/test_network.py`).
- Cloth, **soft bodies** (automatic voxel tetrahedralization, official Stable Neo-Hookean energy),
  **sewing** (loose edges), **wind**, **tearing** (optional tear map), **plasticity**.
- **Per-object fabric presets** and **painted maps** (stiffness, bending, density, tear) via vertex groups;
  "Keep modelled curvature" for pre-shaped garments.
- Animated / armature colliders, open meshes such as floors.
- Non-destructive PC2 cache ("NeDO Cache" Mesh Cache modifier) + **Bake to Shape Keys**.
- Substeps follow the 300 Hz training rate; self-collision + DAT on by default.

## Use
View3D > Sidebar > **NeDO GPU**. Install GPU Backend once, mark meshes Cloth / Soft / Collider, Simulate (Esc stops).
Independent integration; not affiliated with NVIDIA. Upstream: https://github.com/zhojyu/nedo (Apache-2.0).
