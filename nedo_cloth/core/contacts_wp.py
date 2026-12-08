"""GPU contact queries for nedo_cloth (NVIDIA Warp).

* Self/inter-cloth candidate detection (vertex-triangle and edge-edge pairs within the query
  radius, with NeDO's topological ring filter) using Warp hash grids instead of the official
  Triton kernels, so it runs on Windows as well as Linux.
* Collider contact planes from animated Blender meshes using Warp BVH meshes. Normals come from
  the triangle winding (mesh_query_point_sign_normal), so open meshes such as ground planes work.
"""
from __future__ import annotations

import numpy as np
import warp as wp

from .vendor.body_funcs import triangle_closest_point

wp.set_module_options({"enable_backward": False})


@wp.func
def _is_near(u: int, w: int, row_ptr: wp.array[wp.int32], cols: wp.array[wp.int32]):
    for e in range(row_ptr[u], row_ptr[u + 1]):
        if cols[e] == w:
            return True
    return False


@wp.kernel
def _edge_midpoints(x: wp.array[wp.vec3], edges: wp.array2d[wp.int32], mids: wp.array[wp.vec3],
                    half: wp.array[float], cap: float, stats: wp.array[float]):
    e = wp.tid()
    a = x[edges[e, 0]]
    b = x[edges[e, 1]]
    mids[e] = 0.5 * (a + b)
    h = 0.5 * wp.length(b - a)
    if h > cap or not wp.isfinite(h):
        half[e] = -1.0  # torn / wildly over-stretched edge: excluded from contact search
        return
    half[e] = h
    wp.atomic_max(stats, 0, h)


@wp.kernel
def _detect_vt(grid: wp.uint64, x: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
               active: wp.array[wp.int32], max_r: float,
               near_ptr: wp.array[wp.int32], near_cols: wp.array[wp.int32], radius: float,
               cap: int, out_v: wp.array[wp.int32], out_f: wp.array[wp.int32], count: wp.array[wp.int32]):
    f = wp.tid()
    if active[f] == 0:
        return
    i0, i1, i2 = faces[f, 0], faces[f, 1], faces[f, 2]
    a, b, c = x[i0], x[i1], x[i2]
    lo = wp.min(a, wp.min(b, c))
    hi = wp.max(a, wp.max(b, c))
    center = 0.5 * (lo + hi)
    r = wp.max(wp.length(a - center), wp.max(wp.length(b - center), wp.length(c - center)))
    if r > max_r or not wp.isfinite(r):
        return
    reach = r + radius
    query = wp.hash_grid_query(grid, center, reach)
    v = int(0)
    while wp.hash_grid_query_next(query, v):
        if v == i0 or v == i1 or v == i2:
            continue
        p = x[v]
        if wp.length_sq(p - center) > reach * reach:
            continue
        closest, _bary = triangle_closest_point(a, b, c, p)
        if wp.length(p - closest) >= radius:
            continue
        if _is_near(v, i0, near_ptr, near_cols) or _is_near(v, i1, near_ptr, near_cols) or _is_near(v, i2, near_ptr, near_cols):
            continue
        slot = wp.atomic_add(count, 0, 1)
        if slot < cap:
            out_v[slot] = v
            out_f[slot] = f


@wp.kernel
def _detect_ee(grid: wp.uint64, x: wp.array[wp.vec3], edges: wp.array2d[wp.int32],
               mids: wp.array[wp.vec3], half: wp.array[float], stats: wp.array[float],
               near_ptr: wp.array[wp.int32], near_cols: wp.array[wp.int32], radius: float, edge_eps: float,
               cap: int, out_a: wp.array[wp.int32], out_b: wp.array[wp.int32], count: wp.array[wp.int32]):
    ea = wp.tid()
    if half[ea] < 0.0:
        return
    a0, a1 = edges[ea, 0], edges[ea, 1]
    pa0, pa1 = x[a0], x[a1]
    reach = half[ea] + stats[0] + radius
    query = wp.hash_grid_query(grid, mids[ea], reach)
    eb = int(0)
    while wp.hash_grid_query_next(query, eb):
        if eb <= ea or half[eb] < 0.0:
            continue
        b0, b1 = edges[eb, 0], edges[eb, 1]
        lim = half[ea] + half[eb] + radius
        if wp.length_sq(mids[eb] - mids[ea]) > lim * lim:
            continue
        pb0, pb1 = x[b0], x[b1]
        st = wp.closest_point_edge_edge(pa0, pa1, pb0, pb1, edge_eps)
        sep = (pa0 + st[0] * (pa1 - pa0)) - (pb0 + st[1] * (pb1 - pb0))
        if wp.length(sep) >= radius:
            continue
        if (_is_near(a0, b0, near_ptr, near_cols) or _is_near(a0, b1, near_ptr, near_cols)
                or _is_near(a1, b0, near_ptr, near_cols) or _is_near(a1, b1, near_ptr, near_cols)):
            continue
        slot = wp.atomic_add(count, 0, 1)
        if slot < cap:
            out_a[slot] = ea
            out_b[slot] = eb


class SelfContactDetector:
    def __init__(self, model, device, edge_eps=1e-5):
        self.device = device
        self.n = len(model.rest)
        self.faces = wp.array(model.faces, dtype=wp.int32, device=device)
        self.edges = wp.array(model.edges, dtype=wp.int32, device=device)
        self.near_ptr = wp.array(model.near_row_ptr, dtype=wp.int32, device=device)
        self.near_cols = wp.array(model.near_cols, dtype=wp.int32, device=device)
        self.edge_eps = edge_eps
        self.vgrid = wp.HashGrid(128, 128, 128, device=device)
        self.egrid = wp.HashGrid(128, 128, 128, device=device)
        self.vgrid.reserve(self.n)
        self.egrid.reserve(len(model.edges))
        self.mids = wp.zeros(len(model.edges), dtype=wp.vec3, device=device)
        self.half = wp.zeros(len(model.edges), dtype=float, device=device)
        self.stats = wp.zeros(1, dtype=float, device=device)
        self.count = wp.zeros(1, dtype=wp.int32, device=device)
        lens = np.linalg.norm(model.rest[model.edges[:, 1]] - model.rest[model.edges[:, 0]], axis=1) if len(model.edges) else np.array([0.01])
        mean_edge = float(lens.mean())
        # Primitives stretched beyond 4x the longest rest edge are torn/degenerate: skip them so a
        # single query can never sweep a huge region (which stalls the GPU).
        self.half_cap = 2.0 * float(lens.max())
        self.face_cap = 4.0 * float(lens.max())
        self.all_active = wp.ones(len(model.faces), dtype=wp.int32, device=device)
        self.cell_hint = max(mean_edge, 1e-4)
        self.vt_cap = max(1024, 16 * self.n)
        self.ee_cap = max(1024, 16 * len(model.edges))
        self._alloc()

    def _alloc(self):
        d = self.device
        self.vt_v = wp.zeros(self.vt_cap, dtype=wp.int32, device=d)
        self.vt_f = wp.zeros(self.vt_cap, dtype=wp.int32, device=d)
        self.ee_a = wp.zeros(self.ee_cap, dtype=wp.int32, device=d)
        self.ee_b = wp.zeros(self.ee_cap, dtype=wp.int32, device=d)

    def detect(self, x, radius, active=None):
        """Returns (vt_v, vt_f, ee_a, ee_b) device arrays sliced to the found counts."""
        d = self.device
        active = self.all_active if active is None else active
        cell = max(radius, self.cell_hint)
        self.vgrid.build(points=x, radius=cell)
        while True:
            self.count.zero_()
            wp.launch(_detect_vt, len(self.faces), inputs=[self.vgrid.id, x, self.faces, active, self.face_cap, self.near_ptr,
                      self.near_cols, radius, self.vt_cap, self.vt_v, self.vt_f, self.count], device=d)
            nvt = int(self.count.numpy()[0])
            if nvt <= self.vt_cap:
                break
            self.vt_cap = int(nvt * 1.5) + 1024
            self.vt_v = wp.zeros(self.vt_cap, dtype=wp.int32, device=d)
            self.vt_f = wp.zeros(self.vt_cap, dtype=wp.int32, device=d)
        self.stats.zero_()
        wp.launch(_edge_midpoints, len(self.edges), inputs=[x, self.edges, self.mids, self.half, self.half_cap, self.stats], device=d)
        self.egrid.build(points=self.mids, radius=cell)
        while True:
            self.count.zero_()
            wp.launch(_detect_ee, len(self.edges), inputs=[self.egrid.id, x, self.edges, self.mids, self.half,
                      self.stats, self.near_ptr, self.near_cols, radius, self.edge_eps, self.ee_cap,
                      self.ee_a, self.ee_b, self.count], device=d)
            nee = int(self.count.numpy()[0])
            if nee <= self.ee_cap:
                break
            self.ee_cap = int(nee * 1.5) + 1024
            self.ee_a = wp.zeros(self.ee_cap, dtype=wp.int32, device=d)
            self.ee_b = wp.zeros(self.ee_cap, dtype=wp.int32, device=d)
        return self.vt_v[:nvt], self.vt_f[:nvt], self.ee_a[:nee], self.ee_b[:nee]


# ----------------------------------------------------------------------------- colliders

@wp.struct
class BodyShape:
    mesh: wp.uint64
    faces: wp.array2d[wp.int32]
    current: wp.array[wp.vec3]
    next: wp.array[wp.vec3]
    lo: wp.vec3
    hi: wp.vec3


@wp.kernel
def _lerp_points(a: wp.array[wp.vec3], b: wp.array[wp.vec3], t: float, out: wp.array[wp.vec3]):
    i = wp.tid()
    out[i] = a[i] + t * (b[i] - a[i])


@wp.kernel
def _body_planes(x: wp.array[wp.vec3], shapes: wp.array[BodyShape], cull: float, max_dist: float,
                 points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3]):
    i, k = wp.tid()
    pt = x[i]
    s = shapes[k]
    up = wp.vec3(0.0, 1.0, 0.0)
    lo = s.lo - wp.vec3(cull)
    hi = s.hi + wp.vec3(cull)
    if pt[0] < lo[0] or pt[1] < lo[1] or pt[2] < lo[2] or pt[0] > hi[0] or pt[1] > hi[1] or pt[2] > hi[2]:
        points[i, k] = pt - 1.0e8 * up
        motion[i, k] = wp.vec3(0.0)
        normals[i, k] = up
        return
    q = wp.mesh_query_point_sign_normal(s.mesh, pt, max_dist)
    if not q.result:
        points[i, k] = pt - 1.0e8 * up
        motion[i, k] = wp.vec3(0.0)
        normals[i, k] = up
        return
    a, b, c = s.faces[q.face, 0], s.faces[q.face, 1], s.faces[q.face, 2]
    pa, pb, pc = s.next[a], s.next[b], s.next[c]
    u, v = q.u, q.v
    w = 1.0 - u - v
    closest = u * pa + v * pb + w * pc
    rel = pt - closest
    length = wp.length(rel)
    n = wp.vec3(0.0)
    if length > 1.0e-7:
        n = q.sign * (rel / length)
    else:
        n = wp.normalize(wp.cross(pb - pa, pc - pa))
    points[i, k] = closest
    motion[i, k] = (pa - s.current[a]) * u + (pb - s.current[b]) * v + (pc - s.current[c]) * w
    normals[i, k] = n


class ColliderSet:
    """Animated collider meshes: per frame upload start/end poses, interpolate per substep on device."""

    def __init__(self, device):
        self.device = device
        self.items = []  # dicts: faces, start, end, current, next, mesh
        self.shapes = None

    def add(self, verts_start: np.ndarray, faces: np.ndarray):
        d = self.device
        start = wp.array(verts_start.astype(np.float32), dtype=wp.vec3, device=d)
        item = {
            "faces": wp.array(faces.astype(np.int32), dtype=wp.int32, device=d),
            "faces_flat": wp.array(faces.astype(np.int32).ravel(), dtype=wp.int32, device=d),
            "start": start,
            "end": wp.clone(start),
            "current": wp.clone(start),
            "next": wp.clone(start),
            "lo": verts_start.min(0), "hi": verts_start.max(0),
            "frame_lo": verts_start.min(0), "frame_hi": verts_start.max(0),
        }
        item["mesh"] = wp.Mesh(points=item["next"], indices=item["faces_flat"])
        self.items.append(item)

    def __len__(self):
        return len(self.items)

    def set_frame(self, index, verts_start: np.ndarray, verts_end: np.ndarray):
        it = self.items[index]
        it["start"].assign(verts_start.astype(np.float32))
        it["end"].assign(verts_end.astype(np.float32))
        it["frame_lo"] = np.minimum(verts_start.min(0), verts_end.min(0))
        it["frame_hi"] = np.maximum(verts_start.max(0), verts_end.max(0))

    def set_substep(self, t0: float, t1: float):
        d = self.device
        shapes = []
        for it in self.items:
            n = it["start"].shape[0]
            wp.launch(_lerp_points, n, inputs=[it["start"], it["end"], t0, it["current"]], device=d)
            wp.launch(_lerp_points, n, inputs=[it["start"], it["end"], t1, it["next"]], device=d)
            it["mesh"].refit()
            s = BodyShape()
            s.mesh = it["mesh"].id
            s.faces = it["faces"]
            s.current = it["current"]
            s.next = it["next"]
            s.lo = wp.vec3(*it["frame_lo"].tolist())
            s.hi = wp.vec3(*it["frame_hi"].tolist())
            shapes.append(s)
        self.shapes = wp.array(shapes, dtype=BodyShape, device=d) if shapes else None

    def planes(self, x, cull, points, motion, normals):
        if not self.items:
            return
        wp.launch(_body_planes, (x.shape[0], len(self.items)),
                  inputs=[x, self.shapes, cull, 1.0e6, points, motion, normals], device=self.device)
