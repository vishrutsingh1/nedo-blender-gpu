"""NeDO time stepper on NVIDIA Warp (CUDA or CPU), following nedo/solver/solver.py (non-graph path).

Each substep: predict (adaptive initialization) -> penetration-free DAT projection of the initial
guess -> `iterations` x [energy gradient -> learned optimizer update -> pin constraint -> DAT
truncation] -> velocity update -> plasticity / tearing. Coordinates are Y-up meters.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time

import numpy as np
import warp as wp

from . import extra_kernels as xk
from .contacts_wp import ColliderSet, SelfContactDetector
from .model import Model
from .network_np import NumpyLearnedOptimizer
from .network_wp import WarpLearnedOptimizer
from .vendor import dat_kernels as dk
from .vendor import energy_kernels as ek

wp.set_module_options({"enable_backward": False})


@dataclass
class SimParams:
    friction: float = 0.6
    cloth_friction: float = 0.6
    dt: float = 1.0 / 300.0
    gravity: float = 9.81
    damping_rate: float = 0.0
    body_contact_radius: float = 0.005
    body_contact_stiffness: float = 2000.0
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01
    iterations: int = 10
    self_collision: bool = True
    dat: bool = True
    query_radius: float = 0.008
    dat_gamma: float = 0.85
    reuse_contacts: bool = True
    edge_eps: float = 1e-5
    collider_cull: float = 0.05
    # extras
    wind: tuple = (0.0, 0.0, 0.0)      # m/s, Y-up
    wind_drag: float = 0.0             # kg/m^3-ish pressure coefficient
    sew_stiffness: float = 50.0
    tearing: bool = False
    tear_threshold: float = 1.6        # edge stretch ratio
    plasticity: bool = False
    yield_strain: float = 0.08
    yield_angle: float = 0.6           # radians
    plastic_rate: float = 0.05


@wp.kernel
def _predict(x: wp.array[wp.vec3], v: wp.array[wp.vec3], v_prev: wp.array[wp.vec3],
             vel_scale: float, dt: float, gravity_step: float,
             pinned: wp.array[wp.int32], pin_targets: wp.array[wp.vec3],
             inertial: wp.array[wp.vec3], target: wp.array[wp.vec3]):
    i = wp.tid()
    vi = v[i]
    inert = x[i] + vel_scale * vi
    dy = wp.clamp((v_prev[i][1] - vi[1]) * dt, 0.0, gravity_step)
    tgt = wp.vec3(inert[0], inert[1] - dy, inert[2])
    if pinned[i] != 0:
        inert = pin_targets[i]
        tgt = pin_targets[i]
    inertial[i] = inert
    target[i] = tgt


@wp.kernel
def _add_constrain(candidate: wp.array[wp.vec3], update: wp.array[wp.vec3], pinned: wp.array[wp.int32],
                   pin_targets: wp.array[wp.vec3], out: wp.array[wp.vec3]):
    i = wp.tid()
    p = candidate[i] + update[i]
    if pinned[i] != 0:
        p = pin_targets[i]
    out[i] = p


@wp.kernel
def _realized(proposal: wp.array[wp.vec3], candidate: wp.array[wp.vec3], last_update: wp.array[wp.vec3]):
    i = wp.tid()
    last_update[i] = proposal[i] - candidate[i]


@wp.kernel
def _finish(x: wp.array[wp.vec3], candidate: wp.array[wp.vec3], v: wp.array[wp.vec3], v_prev: wp.array[wp.vec3],
            inv_dt: float, max_speed: float):
    i = wp.tid()
    v_prev[i] = v[i]
    vel = (candidate[i] - x[i]) * inv_dt
    s = wp.length(vel)
    if not wp.isfinite(s):
        vel = wp.vec3(0.0)
    elif s > max_speed:
        vel = vel * (max_speed / s)
    v[i] = vel
    x[i] = candidate[i]


def load_weights(path):
    data = np.load(path, allow_pickle=False)
    cfg = json.loads(bytes(data["__config__"]).decode()) if "__config__" in data.files else {}
    weights = {k: np.asarray(data[k], dtype=np.float32) for k in data.files if k != "__config__"}
    return weights, cfg


def pick_device(prefer: str = "AUTO"):
    wp.init()
    if prefer in ("AUTO", "CUDA") and wp.is_cuda_available():
        return wp.get_device("cuda:0")
    return wp.get_device("cpu")


class NedoWarpSolver:
    def __init__(self, model: Model, params: SimParams, weights_path: str, device=None):
        self.model = model
        self.p = params
        self.device = wp.get_device(device) if device is not None else pick_device()
        d = self.device
        n = len(model.rest)
        self.n = n
        weights, cfg = load_weights(weights_path)
        self.net = WarpLearnedOptimizer(weights, cfg, d) if d.is_cuda else NumpyLearnedOptimizer(weights, cfg)
        A = lambda a, dt=float: wp.array(np.ascontiguousarray(a), dtype=dt, device=d)
        self.faces = A(model.faces, wp.int32)
        self.edges = A(model.edges, wp.int32)
        self.hinges = A(model.hinges.reshape(-1, 4), wp.int32)
        self.hinge_faces = A(model.hinge_faces.reshape(-1, 2), wp.int32)
        self.hinge_weight = A(model.hinge_weight)
        self.hinge_rest = A(model.hinge_rest)
        self.dm = A(model.dm)
        self.dm_inv = A(model.dm_inverse)
        self.area = A(model.face_area)
        self.face_mu, self.face_bulk, self.face_slope = A(model.face_mu), A(model.face_bulk), A(model.face_slope)
        self.mass = A(model.vertex_mass)
        self.active = wp.ones(len(model.faces), dtype=wp.int32, device=d)
        self.torn_frame = wp.full(len(model.faces), -1, dtype=wp.int32, device=d)
        self.tearable = A(model.face_tearable if model.face_tearable is not None else np.ones(len(model.faces), np.int32), wp.int32)
        self.sew = A(model.sew.reshape(-1, 2), wp.int32)
        self.tets = A(model.tets.reshape(-1, 4), wp.int32)
        self.tet_dm_inv = wp.array(np.ascontiguousarray(model.tet_dm_inverse.reshape(-1, 3, 3)), dtype=wp.mat33, device=d)
        self.tet_vol, self.tet_mu, self.tet_lam = A(model.tet_volume), A(model.tet_mu), A(model.tet_lam)
        self.pinned = A(model.pinned.astype(np.int32), wp.int32)
        self.free_count = int((~model.pinned).sum())
        self.row_ptr = A(model.graph_row_ptr, wp.int32)
        self.neighbors = A(model.graph_neighbors, wp.int32)

        z = lambda: wp.zeros(n, dtype=wp.vec3, device=d)
        self.rest = wp.array(model.rest, dtype=wp.vec3, device=d)
        self.x = wp.array(model.rest, dtype=wp.vec3, device=d)
        self.v, self.v_prev = z(), z()
        self.candidate, self.inertial, self.target = z(), z(), z()
        self.grad, self.update, self.proposal, self.scratch = z(), z(), z(), z()
        self.pin_targets = wp.clone(self.x)
        self.last_grad, self.last_update = z(), z()
        v0 = math.log(self.net.initial_scale)
        self.log_scale = wp.array([wp.vec3(v0, v0, v0)], dtype=wp.vec3, device=d)
        self.disp = z()
        self.vert_bounds = wp.zeros((n, 2), dtype=wp.vec3, device=d)
        self.fractions = wp.zeros(n, dtype=float, device=d)
        self.face_bounds = wp.zeros((len(model.faces), 2), dtype=wp.vec3, device=d)
        self.edge_bounds = wp.zeros((len(model.edges), 2), dtype=wp.vec3, device=d)
        self.refresh = wp.zeros(1, dtype=wp.int32, device=d)
        self.empty_counts = wp.zeros(0, dtype=int, device=d)
        self.face_spheres = wp.zeros(len(model.faces), dtype=wp.vec4, device=d)
        self.edge_spheres = wp.zeros(len(model.edges), dtype=wp.vec4, device=d)
        self.empty_i32 = wp.zeros(0, dtype=wp.int32, device=d)
        self.detector = SelfContactDetector(model, d, params.edge_eps)
        self.snapshot_ref = wp.clone(self.x)
        self.pairs = None
        self.colliders = ColliderSet(d)
        self._alloc_body()
        self.substep_index = 0
        self.stats = {"detections": 0, "vt": 0, "ee": 0, "step_ms": 0.0, "torn": 0}

    def _alloc_body(self):
        shape = (self.n, len(self.colliders))
        self.body_points = wp.zeros(shape, dtype=wp.vec3, device=self.device)
        self.body_motion = wp.zeros(shape, dtype=wp.vec3, device=self.device)
        self.body_normals = wp.zeros(shape, dtype=wp.vec3, device=self.device)

    def add_collider(self, verts: np.ndarray, faces: np.ndarray):
        self.colliders.add(verts, faces)
        self._alloc_body()

    # ------------------------------------------------------------------ contacts
    def _detect(self, ref):
        p = self.p
        wp.copy(self.snapshot_ref, ref)
        if p.self_collision and p.query_radius > 0:
            self.pairs = self.detector.detect(ref, p.query_radius, self.active)
            self.stats["vt"] = self.pairs[0].shape[0]
            self.stats["ee"] = self.pairs[2].shape[0]
        else:
            e = self.empty_i32
            self.pairs = (e, e, e, e)
        self.stats["detections"] += 1

    def _project(self, proposed, current, out):
        d, p = self.device, self.p
        vt_v, vt_f, ee_a, ee_b = self.pairs
        wp.launch(dk._init_projection, self.n, inputs=[proposed, current, self.disp, self.vert_bounds,
                                                        self.fractions, self.refresh], device=d)
        nvt, nee = vt_v.shape[0], ee_a.shape[0]
        if nvt or nee:
            wp.launch(dk._build_prim_bounds, max(len(self.model.faces), len(self.model.edges)),
                      inputs=[current, self.disp, self.faces, self.edges, self.face_bounds, self.edge_bounds], device=d)
            if nvt:
                wp.launch(dk._vt_truncate, nvt, inputs=[current, self.disp, self.vert_bounds, self.face_bounds,
                          self.faces, vt_v, vt_f, self.empty_counts, nvt, p.dat_gamma, self.fractions], device=d)
            if nee:
                wp.launch(dk._ee_truncate, nee, inputs=[current, self.disp, self.edge_bounds, self.edges, ee_a, ee_b,
                          self.empty_counts, nee, p.dat_gamma, self.fractions], device=d)
        radius = p.dat_gamma * p.query_radius * 0.5
        wp.launch(dk._apply_truncation, self.n, inputs=[self.snapshot_ref, current, self.disp, self.fractions,
                  radius, out, radius * (1.0 - 1e-6), -1, self.refresh], device=d)
        return bool(self.refresh.numpy()[0])

    def _truncate_into(self, proposed, current, out):
        if not (self.p.dat and self.p.self_collision):
            wp.copy(out, proposed)
            return
        if self._project(proposed, current, out):
            self._detect(out)

    # ------------------------------------------------------------------ energy
    def _gradient(self, x):
        d, p, m = self.device, self.p, self.model
        eps = p.friction_eps * p.dt
        wp.launch(ek.vertex_gradient, self.n, inputs=[x, self.inertial, self.x, self.mass, p.dt, p.gravity,
                  self.body_points, self.body_motion, self.body_normals, p.body_contact_radius,
                  p.body_contact_stiffness, p.friction, eps, self.grad], device=d)
        count = max(len(m.faces), len(m.hinges))
        if count:
            wp.launch(xk.elasticity_gradient_v, count, inputs=[x, self.faces, self.dm_inv, self.area, self.face_mu,
                      self.face_bulk, self.face_slope, self.active, self.hinges, self.hinge_faces, self.hinge_weight,
                      self.hinge_rest, self.grad], device=d)
        if len(m.tets):
            wp.launch(xk.tet_gradient, len(m.tets), inputs=[x, self.tets, self.tet_dm_inv, self.tet_vol,
                      self.tet_mu, self.tet_lam, self.grad], device=d)
        if len(m.sew) and p.sew_stiffness > 0:
            wp.launch(xk.sew_gradient, len(m.sew), inputs=[x, self.sew, p.sew_stiffness, self.grad], device=d)
        if p.wind_drag > 0 and m.cloth_faces:
            wp.launch(xk.wind_gradient, m.cloth_faces, inputs=[x, self.x, self.faces, self.area, self.active,
                      wp.vec3(*p.wind), p.wind_drag, 1.0 / p.dt, self.grad], device=d)
        if self.pairs is None or p.cloth_contact_stiffness == 0.0 or not p.self_collision:
            return
        vt_v, vt_f, ee_a, ee_b = self.pairs
        nvt, nee = vt_v.shape[0], ee_a.shape[0]
        if nvt or nee:
            wp.launch(ek.build_primitive_spheres, max(len(m.faces), len(m.edges)),
                      inputs=[x, self.faces, self.edges, self.face_spheres, self.edge_spheres], device=d)
        if nvt:
            wp.launch(ek.cloth_vt_gradient, nvt, inputs=[x, self.x, self.faces, self.face_spheres, vt_v, vt_f,
                      p.cloth_contact_radius, p.cloth_contact_stiffness, p.cloth_friction, eps,
                      self.empty_counts, nvt, self.grad], device=d)
        if nee:
            wp.launch(ek.cloth_ee_gradient, nee, inputs=[x, self.x, self.edges, self.edge_spheres, ee_a, ee_b,
                      p.cloth_contact_radius, p.cloth_contact_stiffness, p.cloth_friction, eps, p.edge_eps,
                      self.empty_counts, nee, self.grad], device=d)

    def _network(self):
        if self.device.is_cuda:
            self.net.forward(self.grad, self.last_grad, self.last_update, self.log_scale, self.pinned,
                             self.free_count, self.row_ptr, self.neighbors, self.update)
        else:
            self.net.forward(self.grad.numpy(), self.last_grad.numpy(), self.last_update.numpy(),
                             self.log_scale.numpy(), self.pinned.numpy(), self.free_count,
                             self.row_ptr.numpy(), self.neighbors.numpy(), self.update.numpy())

    # ------------------------------------------------------------------ stepping
    def step(self, pin_targets: np.ndarray | None = None, collider_t=(0.0, 1.0), frame: int = 0):
        d, p = self.device, self.p
        t0 = time.perf_counter()
        if pin_targets is not None:
            self.pin_targets.assign(pin_targets.astype(np.float32))
        if len(self.colliders):
            self.colliders.set_substep(*collider_t)
            self.colliders.planes(self.x, p.collider_cull, self.body_points, self.body_motion, self.body_normals)
        damping = math.exp(-p.damping_rate * p.dt) if p.damping_rate else 1.0
        wp.launch(_predict, self.n, inputs=[self.x, self.v, self.v_prev, p.dt * damping, p.dt,
                  p.gravity * p.dt * p.dt, self.pinned, self.pin_targets, self.inertial, self.target], device=d)
        if p.dat and p.self_collision:
            if not p.reuse_contacts or self.pairs is None:
                self._detect(self.x)
            wp.copy(self.candidate, self.x)
            for _ in range(8):
                refresh = self._project(self.target, self.candidate, self.scratch)
                wp.copy(self.candidate, self.scratch)
                if not refresh:
                    break
                self._detect(self.candidate)
        else:
            if p.self_collision:
                self._detect(self.target)
            wp.copy(self.candidate, self.target)
        for _ in range(p.iterations):
            self._gradient(self.candidate)
            self._network()
            wp.launch(_add_constrain, self.n, inputs=[self.candidate, self.update, self.pinned, self.pin_targets,
                      self.scratch], device=d)
            self._truncate_into(self.scratch, self.candidate, self.proposal)
            wp.launch(_realized, self.n, inputs=[self.proposal, self.candidate, self.last_update], device=d)
            wp.copy(self.candidate, self.proposal)
        wp.launch(_finish, self.n, inputs=[self.x, self.candidate, self.v, self.v_prev, 1.0 / p.dt, 50.0], device=d)
        m = self.model
        if p.tearing and m.cloth_faces:
            wp.launch(xk.tear_faces, m.cloth_faces, inputs=[self.x, self.rest, self.faces, self.area,
                      self.tearable, p.tear_threshold, frame, self.active, self.torn_frame], device=d)
        if p.plasticity and m.cloth_faces:
            rate = p.plastic_rate
            wp.launch(xk.plastic_faces, m.cloth_faces, inputs=[self.x, self.faces, self.area, self.dm, self.dm_inv,
                      p.yield_strain, rate], device=d)
            if len(m.hinges):
                wp.launch(xk.plastic_hinges, len(m.hinges), inputs=[self.x, self.hinges, self.hinge_rest,
                          p.yield_angle, rate], device=d)
        if not p.reuse_contacts:
            self.pairs = None
        self.substep_index += 1
        self.stats["step_ms"] = (time.perf_counter() - t0) * 1000.0

    def positions(self) -> np.ndarray:
        return self.x.numpy()

    def torn(self) -> np.ndarray:
        return self.torn_frame.numpy()
