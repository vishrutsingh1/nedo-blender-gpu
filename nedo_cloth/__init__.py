"""NeDO Cloth (GPU): NVIDIA's Neural Deformable Optimizer cloth solver for Blender, on CUDA via NVIDIA Warp.

Independent integration, not affiliated with NVIDIA or Dalian University of Technology.
Solver kernels and pretrained weights: https://github.com/zhojyu/nedo (Apache-2.0).
"""
from . import deps, ops, props, ui


def register():
    deps.add_site_path()
    props.register()
    ops.register()
    ui.register()


def unregister():
    ui.unregister()
    ops.unregister()
    props.unregister()
