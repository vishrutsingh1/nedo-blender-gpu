# Changelog

## 0.2.1
- Pause / Resume and Stop buttons while a simulation runs (no CPU use while paused; scrub the
  timeline to inspect frames simulated so far, then resume).

## 0.2.0
- Soft bodies (automatic voxel tetrahedralization, Stable Neo-Hookean), sewing (loose edges), wind,
  tearing with an optional tear map, and plasticity.
- Per-object fabric presets; painted stiffness, bending, density and tear maps.
- Bake to Shape Keys.
- Fast CPU path (NumPy network, about 18× faster than Warp CPU kernels).
- CUDA graph capture of the network (about 3.7× faster per frame on GPU).
- Warp CUDA-12 build, so drivers from 12.x onward work.
- Operators renamed to `nedo_gpu.*`, sidebar tab renamed to "NeDO GPU" (no clash with other NeDO add-ons).
- Fixes: GPU stall when torn pieces over-stretch, leftover edges of torn faces, Compare-node sockets
  on Blender 5.3, cache-modifier axis setting.

## 0.1.0
- First release: NeDO cloth on CUDA via Warp, self-collision with DAT, animated colliders,
  non-destructive PC2 cache, demo scenes.
