"""Simulation session: gathers NeDO objects from the scene, steps the Warp solver frame by frame,
and streams results into PC2 caches read by a Mesh Cache modifier (non-destructive)."""
from __future__ import annotations

import os
import time

import bpy
import numpy as np

from . import bridge

WEIGHTS = os.path.join(os.path.dirname(__file__), "weights", "nedo_2026_12_05.npz")


def warp_status():
    try:
        import warp as wp
        wp.config.quiet = True
        wp.init()
        if wp.is_cuda_available():
            dev = wp.get_device("cuda:0")
            return True, f"Warp {wp.__version__} · {dev.name}"
        return True, f"Warp {wp.__version__} · CPU (NumPy network)"
    except Exception as exc:  # pragma: no cover - shown in UI
        return False, f"Warp unavailable: {exc}"


def _lerp_map(obj, group, factor, n):
    w = bridge.group_weights(obj, group, n)
    return 1.0 + (factor - 1.0) * w


class Entry:
    def __init__(self, obj, kind, offset, n_sim, local_rest):
        self.name = obj.name
        self.kind = kind            # CLOTH | SOFTBODY
        self.offset = offset        # into solver vertex array
        self.n_sim = n_sim          # solver vertices owned
        self.local_rest = local_rest  # render-mesh local coords
        self.writer = None
        self.tri_poly = None
        self.face_offset = 0
        self.embed = None           # (tet_ids, weights, tets_local) for soft bodies
        self.pin_local = None       # local coords of solver nodes (for pin targets)


class SimSession:
    def __init__(self, context):
        from .core.model import ClothPart, SoftPart, build_model, embed_points, voxel_tetrahedralize
        from .core.solver_wp import NedoWarpSolver, SimParams, pick_device

        scene = context.scene
        s = scene.nedo
        self.scene = scene
        self.frame_start, self.frame_end = scene.frame_start, scene.frame_end
        scene.frame_set(self.frame_start)
        depsgraph = context.evaluated_depsgraph_get()
        objs = [o for o in scene.objects if o.type == "MESH" and o.visible_get()]
        cloths = [o for o in objs if o.nedo.role == "CLOTH"]
        softs = [o for o in objs if o.nedo.role == "SOFTBODY"]
        colliders = [o for o in objs if o.nedo.role == "COLLIDER"]
        if not cloths and not softs:
            raise RuntimeError("No visible mesh has the NeDO role 'Cloth' or 'Soft body'")

        self.entries = []
        cloth_parts, soft_parts = [], []
        offset, face_offset = 0, 0
        for obj in cloths:
            p = obj.nedo
            local = bridge.mesh_local_coords(obj.data)
            tris = bridge.mesh_triangles(obj.data)
            if len(tris) == 0:
                raise RuntimeError(f"'{obj.name}' has no faces")
            n = len(local)
            world = bridge.transform(local, bridge.mat_np(obj.matrix_world))
            stiff = _lerp_map(obj, p.stiff_group, p.stiff_factor, n)
            cloth_parts.append(ClothPart(
                rest=bridge.to_y_up(world), faces=tris,
                pinned=bridge.pin_mask(obj, p.pin_group, n),
                density=p.density * _lerp_map(obj, p.density_group, p.density_factor, n),
                tri_ke=p.tri_ke * stiff, tri_ka=p.tri_ka * stiff,
                edge_ke=p.edge_ke * _lerp_map(obj, p.bend_group, p.bend_factor, n),
                sew=bridge.loose_edges(obj.data, tris), keep_rest_angles=p.keep_shape,
                tearable=(bridge.group_weights(obj, p.tear_group, n) > 0.5) if p.tear_group else None))
            e = Entry(obj, "CLOTH", offset, n, local)
            e.pin_local = local
            e.tri_poly = bridge.triangle_polygons(obj.data)
            e.face_offset = face_offset
            self.entries.append(e)
            offset += n
            face_offset += len(tris)
        for obj in softs:
            p = obj.nedo
            local = bridge.mesh_local_coords(obj.data)
            tris = bridge.mesh_triangles(obj.data)
            mw = bridge.mat_np(obj.matrix_world)
            world = bridge.transform(local, mw)
            inside = bridge.inside_function(world, tris)
            nodes_w, tets = voxel_tetrahedralize(inside, world.min(0), world.max(0), p.soft_resolution)
            tet_ids, weights = embed_points(world, nodes_w, tets)
            pins_render = bridge.pin_mask(obj, p.pin_group, len(local))
            node_pins = np.zeros(len(nodes_w), bool)
            if pins_render.any():
                node_pins[np.unique(tets[tet_ids[pins_render]])] = True
            soft_parts.append(SoftPart(bridge.to_y_up(nodes_w), tets, node_pins, p.soft_density, p.young, p.poisson))
            e = Entry(obj, "SOFTBODY", None, len(nodes_w), local)
            e.embed = (tet_ids, weights, tets)
            e.pin_local = bridge.transform(nodes_w, np.linalg.inv(mw))
            self.entries.append(e)
        for e in self.entries:            # soft nodes follow all cloth vertices in the solver
            if e.kind == "SOFTBODY":
                e.offset = offset
                offset += e.n_sim
        self.n = offset
        self.model = build_model(cloth_parts, soft_parts, filter_rings=2)

        fps = scene.render.fps / scene.render.fps_base
        self.substeps = max(1, int(round(s.substep_rate / fps)))
        wind = np.array(s.wind_dir, dtype=np.float32)
        norm = float(np.linalg.norm(wind))
        wind = bridge.to_y_up(wind / norm * s.wind_speed) if norm > 0 else np.zeros(3, np.float32)
        params = SimParams(
            friction=s.friction, cloth_friction=s.cloth_friction,
            dt=1.0 / (fps * self.substeps), gravity=s.gravity, damping_rate=s.damping,
            body_contact_radius=s.body_contact_radius, body_contact_stiffness=s.body_contact_stiffness,
            cloth_contact_radius=s.cloth_contact_radius, cloth_contact_stiffness=s.cloth_contact_stiffness,
            iterations=s.iterations, self_collision=s.self_collision, dat=s.dat, query_radius=s.query_radius,
            wind=tuple(float(c) for c in wind), wind_drag=s.wind_drag if s.wind_speed > 0 else 0.0,
            sew_stiffness=s.sew_stiffness, tearing=s.tearing, tear_threshold=s.tear_threshold,
            plasticity=s.plasticity, yield_strain=s.yield_strain, yield_angle=s.yield_angle,
            plastic_rate=s.plastic_rate,
        )
        device = pick_device(s.device)
        if s.device == "CUDA" and not device.is_cuda:
            raise RuntimeError("CUDA requested but no NVIDIA GPU/driver is visible to Warp")
        self.solver = NedoWarpSolver(self.model, params, WEIGHTS, device=device)
        s.device_name = device.name if device.is_cuda else "CPU (NumPy network)"
        s.substeps_used = self.substeps

        self.collider_names, self.collider_prev = [], []
        for obj in colliders:
            v, t = bridge.evaluated_world_mesh(obj, depsgraph)
            if len(t) == 0:
                continue
            vy = bridge.to_y_up(v)
            self.solver.add_collider(vy, t)
            self.collider_names.append(obj.name)
            self.collider_prev.append(vy)

        folder = bridge.cache_dir(scene)
        samples = self.frame_end - self.frame_start + 1
        for e in self.entries:
            obj = scene.objects[e.name]
            path = os.path.join(folder, f"nedo_{bridge.safe_name(e.name)}.pc2")
            e.writer = bridge.PC2Writer(path, e.local_rest, self.frame_start, samples)
            bridge.attach_cache_modifier(obj, path, self.frame_start)
            bridge.remove_tear(obj)
        self.pin_prev = self._pin_world()
        self.frame = self.frame_start
        self.t_start = time.perf_counter()
        self._torn_seen = 0

    def _pin_world(self):
        out = np.zeros((self.n, 3), dtype=np.float32)
        for e in self.entries:
            obj = self.scene.objects[e.name]
            out[e.offset:e.offset + e.n_sim] = bridge.to_y_up(bridge.transform(e.pin_local, bridge.mat_np(obj.matrix_world)))
        return out

    @property
    def done(self):
        return self.frame >= self.frame_end

    def step_frame(self, context):
        t0 = time.perf_counter()
        scene = self.scene
        nxt = self.frame + 1
        scene.frame_set(nxt)
        depsgraph = context.evaluated_depsgraph_get()
        for k, name in enumerate(self.collider_names):
            v, _ = bridge.evaluated_world_mesh(scene.objects.get(name), depsgraph)
            vy = bridge.to_y_up(v)
            if vy.shape != self.collider_prev[k].shape:
                raise RuntimeError(f"Collider '{name}' changed vertex count during the animation")
            self.solver.colliders.set_frame(k, self.collider_prev[k], vy)
            self.collider_prev[k] = vy
        pin_next = self._pin_world()
        S = self.substeps
        for sub in range(S):
            a0, a1 = sub / S, (sub + 1) / S
            self.solver.step(self.pin_prev + a1 * (pin_next - self.pin_prev), (a0, a1), frame=nxt)
        self.pin_prev = pin_next
        x = self.solver.positions()
        if not np.isfinite(x).all():
            raise RuntimeError("Simulation became unstable (non-finite positions). Try more iterations or a higher substep rate.")
        world = bridge.to_z_up(x)
        sample = nxt - self.frame_start
        torn = self.solver.torn() if self.solver.p.tearing else None
        for e in self.entries:
            obj = scene.objects[e.name]
            inv = np.linalg.inv(bridge.mat_np(obj.matrix_world))
            sim = world[e.offset:e.offset + e.n_sim]
            if e.kind == "SOFTBODY":
                tet_ids, w, tets = e.embed
                pts = (sim[tets[tet_ids]] * w[..., None]).sum(1)
            else:
                pts = sim
            e.writer.write(sample, bridge.transform(pts, inv))
            if torn is not None and e.kind == "CLOTH":
                tf = torn[e.face_offset:e.face_offset + len(e.tri_poly)]
                if (tf >= 0).any():
                    poly = np.full(len(obj.data.polygons), -1, np.int32)
                    hit = tf >= 0
                    # a polygon disappears when its first triangle tears
                    order = np.argsort(tf[hit])
                    pids, frames = e.tri_poly[hit][order], tf[hit][order]
                    poly[pids[::-1]] = frames[::-1]
                    bridge.write_torn_frames(obj, poly)
            obj.update_tag()
        self.frame = nxt
        s = scene.nedo
        s.last_frame_ms = (time.perf_counter() - t0) * 1000.0
        st = self.solver.stats
        s.contacts = f"{st['vt']} vertex-face · {st['ee']} edge-edge"
