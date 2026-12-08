# NeDO Cloth (GPU) for Blender

Run **NeDO (Neural Deformable Optimizer)** cloth and soft-body simulation inside Blender, on an NVIDIA GPU.

NeDO is a small learned solver (~110K parameters) from Dalian University of Technology and NVIDIA
([paper](https://zhoujingyu.com/nedo.pdf), [code](https://github.com/zhojyu/nedo)). The official code
needs Linux, PyTorch and Triton. This add-on runs it inside Blender on **Windows and Linux**, using
[NVIDIA Warp](https://github.com/NVIDIA/warp) for CUDA, with a NumPy fallback for CPUs (including Macs, untested).

> Independent community project. Not affiliated with or endorsed by NVIDIA or Dalian University of Technology.

## Features

- **Faithful to the official solver.** NeDO's own Warp kernels for cloth energies, contact and
  penetration-free DAT are vendored, and the network is re-implemented for Warp (GPU) and NumPy (CPU).
  Both match the official PyTorch network to about 2e-6 relative error (`tests/test_network.py`).
- **Settings that match training.** Substeps follow NeDO's 300 Hz training rate automatically.
  Self-collision and DAT are on by default.
- **Cloth, soft bodies** (any closed mesh is tetrahedralized automatically), **sewing** (loose edges),
  **wind**, **tearing** (with an optional painted tear map) and **plasticity**.
- **Per-object fabric presets** (silk, cotton, denim, leather and more) and **painted vertex-group maps**
  for stiffness, bending, density and tearing.
- **Colliders:** animated or armature-deformed meshes, plus open meshes such as floors.
- **Non-destructive.** Results stream into a PC2 point cache read by a "NeDO Cache" Mesh Cache modifier.
  Your mesh is never modified, and modifiers such as Subdivision stack on top.
  **Bake to Shape Keys** makes a self-contained .blend.
- Seven ready-made demo scenes.

## Requirements

- Blender **4.2 or newer** (tested on 5.3)
- For full speed: an **NVIDIA GPU** with a recent driver (CUDA 12.x or 13.x driver), Windows or Linux
- Without an NVIDIA GPU it falls back to the CPU, which is much slower

## Install

1. Download `nedo_cloth-<version>.zip` from the [Releases](../../releases) page. Don't unzip it.
2. Drag the zip into the Blender window (or *Edit → Preferences → Get Extensions → ⌄ → Install from Disk*).
3. In the 3D viewport press **N** and open the **NeDO GPU** tab.
4. Click **Install GPU Backend**. This downloads NVIDIA Warp 1.18 (~150 MB) into the add-on's own folder,
   with no admin rights needed and no changes to your system Python. Restart Blender if it asks.
5. The panel should now show your GPU's name.

## Quick start

1. In the NeDO GPU tab, open **Demo Scenes** and click **Drape on sphere**.
2. Click **Simulate** (Esc stops). The first run compiles GPU kernels, which takes a few seconds once per session.
3. Press **Space** to play it back.

**With your own objects:** select a mesh, then click **Cloth**, **Soft** or **Collider**. Optionally pick a
**Pin group** (a vertex group) for cloth, set the frame range and click **Simulate**. Work in real-world
meters. Use **Clear Cache** to remove a result, or **Bake to Shape Keys** to store it inside the .blend.

## Performance (RTX 4060 Laptop GPU, Windows 11, Blender 5.3)

| Scene | Vertices | Time per frame (24 fps, 12 substeps × 10 iterations) |
|---|---|---|
| Drape on sphere | 1,681 | 0.24 s |
| Two cloth layers | 2,642 | 0.28 s |
| Two layers, demo resolution | 4,045 | 0.33 s |

A head-to-head comparison with another community add-on is in [`docs/COMPARISON_vs_Ni-zav.md`](docs/COMPARISON_vs_Ni-zav.md).

## Known limitations

- Fabric materials are per object, not per face. Painted maps scale them per vertex.
- Soft bodies use a voxel tetrahedral mesh, so the collision surface is slightly blocky at low resolution.
- Tearing hides torn faces with a Geometry Nodes modifier. Vertices are not split.
- Self-intersections between triangles one vertex hop apart in very tight folds are not prevented.
  This is NeDO's own topological contact filter.
- The CPU path is not tested on macOS. The GPU path needs NVIDIA (Warp has no AMD or Apple GPU backend).

## Tests

```bash
pip install warp-lang==1.18.0 numpy torch pyyaml scipy trimesh
git clone https://github.com/zhojyu/nedo ../nedo     # reference implementation for the parity test
python tests/test_network.py     # Warp and NumPy networks vs the official PyTorch network
python tests/test_drape.py 24 90 # cloth drape on a sphere (CPU)
python tests/test_features.py    # soft body, sewing, wind, tearing, plasticity (CPU)
```

## Credits and license

- **NeDO**: Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen.
  The kernels and pretrained weights are Apache-2.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- DAT and contact kernels were adapted by the NeDO authors from [Newton](https://github.com/newton-physics/newton) (Apache-2.0).
- NVIDIA Warp is installed separately at runtime from PyPI or NVIDIA's GitHub releases.
- This add-on is licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)), as is usual for Blender add-ons.
  Bundled Apache-2.0 components keep their own license.

If you use NeDO in research, please cite the original paper:

```bibtex
@misc{zhou2026nedo,
  author = {Zhou, Jingyu and Zhou, Chenyang and Cao, Junjie and Macklin, Miles and Chen, Anka He},
  title = {{Neural Deformable Optimizer}},
  year = {2026},
  url = {https://zhoujingyu.com/nedo.pdf},
}
```
