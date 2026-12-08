# Audit: Ni-zav/nedo-blender (commit 17b5920, 2026-12-08)

Found by reading the code. I did not run its code.

1. **No GPU path.** The solver is a NumPy re-implementation. The only native library it ships is
   `libnedo_core_arm64.dylib` (Apple Silicon). On Windows and Linux it falls back to pure NumPy, and the
   self-collision search (`detect_self_contacts_numpy`) loops over every triangle in Python.
2. **Runs the network outside its training regime.** NeDO was trained at dt = 1/300 s, and the official
   examples use 5-40 iterations. Ni-zav's defaults are 4 substeps per frame (dt ≈ 1/96 s at 24 fps) and 6 iterations.
3. **Self-collision is off by default** (`enable_self_collision` default False), even though penetration-free
   contact is NeDO's headline feature.
4. **Destructive.** It writes simulated positions into `obj.data.vertices` and reads the cloth from the
   original mesh, ignoring the modifier stack. A crash or a missing reset leaves the mesh deformed.
5. **Not an exact copy of the network.** It uses a tanh-approximated GELU where torch.nn.GELU is erf-exact,
   and about 6,000 lines of the official GPU code were rewritten by hand in NumPy (the repo has 3 commits).
6. **Smaller issues.** Its bake writes one shape key per frame (heavy), its manifest says GPL-3.0 while its
   README says Apache-2.0, and it hasn't been tested on Blender 5.3.

## What nedo_cloth does instead

- The official NeDO Warp kernels (energies, contact, DAT) are vendored. The network is ported to Warp kernels
  and checked against the official PyTorch network (max relative error ~2e-6, see `tests/test_network.py`).
- It runs on CUDA on Windows and Linux through NVIDIA Warp, with no PyTorch, Triton or conda.
- Substeps come from a 300 Hz rate, iterations default to 10, and self-collision and DAT are on.
- Results stream to PC2 caches that a Mesh Cache modifier ("NeDO Cache") reads, so meshes are never modified.
- Colliders can be animated or rigged with an armature. Open meshes such as floors work, using
  winding-based normals.
