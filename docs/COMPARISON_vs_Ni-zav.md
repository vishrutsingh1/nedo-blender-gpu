# NeDO Cloth (GPU) v0.2.0 vs Ni-zav nedo-blender v1.4.0 — measured head-to-head

Machine: Windows 11, Intel i7-13650HX, NVIDIA RTX 4060 Laptop (8 GB), Blender 5.3.0. Date: 2026-12-08.
Same scenes built by script for both engines, same fabric (density 0.2, tri_ke 10, tri_ka 20, bending 1e-3,
friction 0.6), 24 fps, frames 1–72. Metrics on final world positions:
- inside_ball / below_floor: vertices penetrating the sphere / floor colliders
- tri_intersections: intersecting triangle pairs (Blender BVH overlap, pairs sharing a vertex ignored)
- max_stretch: largest edge length / rest length

## Drape (1,681-vertex cloth onto sphere + floor)
| Engine / settings | s per frame | frame 72: intersections | inside ball | below floor | max stretch |
|---|---|---|---|---|---|
| **Ours** (GPU, 12 substeps × 10 iters, self-collision + DAT) | **0.24** | **2** (both 1 hop apart*) | 0 | 0 | 1.08 |
| Ni-zav defaults (NumPy CPU, 4 × 6, self-collision off) | 7.04 | 108–113 (95 are ≥2 hops apart) | 0 | 0 | 1.08 |
| Ni-zav matched to ours (12 × 10, self-collision on) | ~90 | not finished (would take ~1.8 h) | – | – | – |

## Two layers (1,681 + 961 vertices, second cloth falls onto the first)
| Engine / settings | s per frame | intersections | between layers | below floor | max stretch |
|---|---|---|---|---|---|
| **Ours** (frame 72) | **0.28** | **12** (all 1 hop apart*) | **0** | 0 | 1.08 |
| Ni-zav defaults (frame 24) | 24.9 | 9,642 | – | 16 (min z −19.9 m) | **1,046 (exploded)** |

\* "1 hop apart": triangles separated by a single vertex hop in a tight fold. NeDO's official topological
contact filter (filter_rings = 2) deliberately excludes these pairs, so DAT does not guard them; this is
upstream behaviour, not a defect of this port.

## Summary
- Speed: ours is ~30× faster than Ni-zav's defaults and ~380× faster at equal settings on this Windows/NVIDIA PC
  (Ni-zav has no GPU path and ships a native library only for Apple Silicon).
- Quality: ours had 0 penetrations of colliders and 0 between cloth layers; Ni-zav's defaults left ~100
  self-intersections in a single drape and diverged (exploded) in the two-layer test.
- Not measured: Ni-zav on macOS with its Accelerate library; our CPU path on macOS (not tested on a Mac).
- Feature parity: both now have soft bodies, sewing, wind, tearing, plasticity, painted maps, per-object presets,
  PC2 + shape-key baking. Ni-zav additionally has a "Joint Body DAT" option and soft-body vertex-group
  material maps; ours additionally has tear maps and GPU execution.
