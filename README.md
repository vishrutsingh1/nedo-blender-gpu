# NeDO Blender GPU

Fast neural cloth and soft-body simulation in Blender, powered by NVIDIA's
[NeDO](https://github.com/zhojyu/nedo) (Neural Deformable Optimizer) and running on your NVIDIA GPU.

> Community project, not affiliated with NVIDIA.

## Features

- Cloth, soft bodies, sewing, wind, tearing and plasticity
- Self-collision that keeps cloth from passing through itself
- Animated and rigged colliders
- Fabric presets and painted vertex-group maps
- Non-destructive cache, with optional baking to shape keys
- Ready-made demo scenes

## Requirements

- Blender 4.2 or newer
- An NVIDIA GPU (Windows or Linux) for full speed. Other computers fall back to a much slower CPU mode.

## Install

1. Download the latest `nedo_cloth-x.y.z.zip` from [Releases](https://github.com/vishrutsingh1/nedo-blender-gpu/releases). Don't unzip it.
2. Drag the zip into Blender's window and confirm the install.
3. In the 3D viewport, press **N** and open the **NeDO GPU** tab.
4. Click **Install GPU Backend**. This downloads NVIDIA Warp (about 150 MB) once.

## Usage

1. Select a mesh and click **Cloth**, **Soft** or **Collider**.
2. Click **Simulate**. **Pause**, **Resume** and **Stop** appear while it runs.
3. Press **Space** to play the result back.

To try it quickly, open **Demo Scenes** in the panel and pick one.

## License

GPL-3.0-or-later. NeDO's kernels and pretrained weights are Apache-2.0; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
