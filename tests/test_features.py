import sys, time, numpy as np, warp as wp
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nedo_cloth")); wp.config.quiet = True
from core.model import ClothPart, SoftPart, build_model, voxel_tetrahedralize, embed_points
from core.solver_wp import NedoWarpSolver, SimParams
W = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "nedo_cloth/weights/nedo_2026_12_05.npz")
def grid(nx, size, y, z0=0.0):
    xs = np.linspace(-size/2, size/2, nx); X, Z = np.meshgrid(xs, xs)
    v = np.stack([X.ravel(), np.full(nx*nx, y), Z.ravel() + z0], 1)
    f = []
    for r in range(nx-1):
        for c in range(nx-1):
            i = r*nx+c; f += [(i, i+nx, i+1), (i+1, i+nx, i+nx+1)]
    return v.astype(np.float32), np.array(f, np.int32)
def cloth(v, f, pinned=None, sew=None, ke=10.0):
    n = len(v)
    return ClothPart(v, f, np.zeros(n, bool) if pinned is None else pinned, np.full(n, .2), np.full(n, ke),
                     np.full(n, 2*ke), np.full(n, 1e-3), sew)
floor_v = np.array([[-2,0,-2],[2,0,-2],[2,0,2],[-2,0,2]],np.float32); floor_f = np.array([[0,2,1],[0,3,2]],np.int32)
def run(sol, steps, label, frame_every=1):
    sol.add_collider(floor_v, floor_f); sol.colliders.set_frame(0, floor_v, floor_v)
    t = time.time()
    for s in range(steps): sol.step(frame=s)
    x = sol.positions()
    print(f"[{label}] {steps} steps {time.time()-t:.1f}s finite={np.isfinite(x).all()} y=({x[:,1].min():.3f},{x[:,1].max():.3f})")
    return x

# 1. soft body: voxel cube 0.3 m dropped from 0.5
half = 0.15
inside = lambda p: (np.abs(p - np.array([0, 0.5, 0])) <= half).all(1)
nodes, tets = voxel_tetrahedralize(inside, [-half, 0.35, -half], [half, 0.65, half], 5)
print("tets", len(tets), "nodes", len(nodes))
m = build_model([], [SoftPart(nodes, tets, np.zeros(len(nodes), bool), 1000.0, 1e5, 0.4)])
sol = NedoWarpSolver(m, SimParams(iterations=15, dt=1/300), W, "cpu")
x = run(sol, 150, "soft body")
print("  soft volume ratio", (np.ptp(x, 0)).round(3), "rest", np.ptp(nodes, 0).round(3))

# 2. sewing: two panels side by side, sew facing edges
v1, f1 = grid(10, 0.3, 0.5); v2, f2 = grid(10, 0.3, 0.5); v2[:, 0] += 0.4
v = np.concatenate([v1, v2]); f = np.concatenate([f1, f2 + len(v1)])
right = np.where(np.isclose(v1[:, 0], 0.15))[0]; left = np.where(np.isclose(v2[:, 0], -0.15 + 0.4))[0] + len(v1)
order = lambda ids: ids[np.argsort(v[ids, 2])]
sew = np.stack([order(right), order(left)], 1)
pinned = np.zeros(len(v), bool); pinned[np.isclose(v[:, 2], -0.15)] = True
m = build_model([cloth(v, f, pinned, sew)])
sol = NedoWarpSolver(m, SimParams(iterations=10, sew_stiffness=50.0), W, "cpu")
x = run(sol, 150, "sewing")
print("  seam gap mean (m)", np.linalg.norm(x[sew[:,0]] - x[sew[:,1]], axis=1).mean().round(4), "start", 0.1)

# 3. wind: pinned flag, wind +X
v, f = grid(14, 0.5, 0.8); v = v[:, [0, 2, 1]].copy(); v[:, 1] += 0.8   # vertical sheet in XY? make it in YZ plane
v = np.stack([np.zeros(len(v)), v[:, 1], v[:, 0]], 1).astype(np.float32)
pinned = np.isclose(v[:, 2], v[:, 2].min())
m = build_model([cloth(v, f, pinned)])
sol = NedoWarpSolver(m, SimParams(iterations=10, wind=(4.0, 0.0, 0.0), wind_drag=1.2), W, "cpu")
x = run(sol, 150, "wind")
print("  mean x displacement (m)", x[:, 0].mean().round(3))

# 4. tearing: pinned at two opposite ends, pins pulled apart
v, f = grid(16, 0.4, 0.6)
left_p = np.isclose(v[:, 0], -0.2); right_p = np.isclose(v[:, 0], 0.2)
m = build_model([cloth(v, f, left_p | right_p)])
sol = NedoWarpSolver(m, SimParams(iterations=10, tearing=True, tear_threshold=1.5, self_collision=False), W, "cpu")
sol.add_collider(floor_v, floor_f); sol.colliders.set_frame(0, floor_v, floor_v)
tgt = v.copy()
for s in range(150):
    tgt[left_p, 0] -= 0.003; tgt[right_p, 0] += 0.003
    sol.step(tgt, frame=s)
torn = (sol.torn() >= 0).sum()
print(f"[tearing] torn faces {torn} of {len(f)} finite={np.isfinite(sol.positions()).all()}")

# 5. plasticity: drape with plasticity, check rest shapes changed
v, f = grid(14, 0.4, 0.3)
m = build_model([cloth(v, f)])
sol = NedoWarpSolver(m, SimParams(iterations=10, plasticity=True, yield_angle=0.3, plastic_rate=0.2), W, "cpu")
x = run(sol, 120, "plasticity")
print("  max rest-angle change", np.abs(sol.hinge_rest.numpy()).max().round(3))
