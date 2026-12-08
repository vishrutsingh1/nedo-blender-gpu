# Third-party notices

## NeDO: Neural Deformable Optimizer
- Source: https://github.com/zhojyu/nedo
- Authors: Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen (Dalian University of Technology, NVIDIA)
- License: Apache License 2.0 (full text: `nedo_cloth/LICENSE_NEDO_APACHE2.txt`)
- Used in this project:
  - `nedo_cloth/core/vendor/*.py`: Warp kernels from `nedo/energy/` and `nedo/collision/`, with the PyTorch
    glue removed. The logic is unchanged.
  - `nedo_cloth/core/extra_kernels.py`: per-tet Stable Neo-Hookean gradient adapted from `nedo/energy/tet.py`;
    bending with rest angles adapted from `nedo/energy/kernels.py`.
  - `nedo_cloth/core/network_wp.py`, `network_np.py`: re-implementations of `nedo/nn/network.py`.
  - `nedo_cloth/core/model.py`: adapted from `nedo/model.py` and `nedo/collision/topology.py`.
  - `nedo_cloth/weights/nedo_2026_12_05.npz`: the official checkpoint `checkpoints/2026-12-05.pt`
    (SHA-256 2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f), converted to NumPy `.npz`
    by `tests/convert_weights.py`, with no change to the values.
- Note from the NeDO README: the pretrained checkpoint was trained on data from HOOD, ContourCraft and
  VTO-Dataset. Those datasets have their own terms; check them if you plan commercial use.

## Newton
- Source: https://github.com/newton-physics/newton
- License: Apache License 2.0
- The DAT (Divide and Truncate) and separator kernels in `nedo_cloth/core/vendor/dat_kernels.py` and
  `separators.py` were adapted by the NeDO authors from Newton.

## NVIDIA Warp (not bundled)
- Source: https://github.com/NVIDIA/warp
- License: Apache License 2.0
- Downloaded at runtime by the "Install GPU Backend" button into the add-on's user folder.
