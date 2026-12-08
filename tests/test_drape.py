import sys, time, numpy as np, warp as wp
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "nedo_cloth"))
wp.config.quiet = True
from core.model import build_cloth_model
from core.solver_wp import NedoWarpSolver, SimParams
def grid(nx, size, y):
    xs = np.linspace(-size/2, size/2, nx)
    X, Z = np.meshgrid(xs, xs)
    v = np.stack([X.ravel(), np.full(nx*nx, y), Z.ravel()], 1)
    f = []
    for r in range(nx-1):
        for c in range(nx-1):
            i = r*nx+c
            f += [(i, i+nx, i+1), (i+1, i+nx, i+nx+1)]
    return v.astype(np.float32), np.array(f, np.int32)
def uv_sphere(r, seg=24, rings=16):
    v=[]; f=[]
    for i in range(rings+1):
        th=np.pi*i/rings
        for j in range(seg):
            ph=2*np.pi*j/seg
            v.append((r*np.sin(th)*np.cos(ph), r*np.cos(th), r*np.sin(th)*np.sin(ph)))
    for i in range(rings):
        for j in range(seg):
            a=i*seg+j; b=i*seg+(j+1)%seg; c=a+seg; d=b+seg
            f += [(a,b,c),(b,d,c)]   # outward winding checked below
    return np.array(v,np.float32), np.array(f,np.int32)
nx = int(sys.argv[1]) if len(sys.argv)>1 else 30
v, f = grid(nx, 1.0, 0.6)
t=time.time(); model = build_cloth_model(v, f); print("model", round(time.time()-t,3),"s verts",len(v))
p = SimParams(iterations=10)
sol = NedoWarpSolver(model, p, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "nedo_cloth/weights/nedo_2026_12_05.npz"), device=wp.get_device("cpu"))
sv, sf = uv_sphere(0.3)
# make winding outward: check one face normal against centroid direction
tri = sv[sf]; nrm = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]); cen = tri.mean(1)
bad = (nrm*cen).sum(1) < 0
sf[bad] = sf[bad][:, [0,2,1]]
sol.add_collider(sv, sf)
gv = np.array([[-2,-0.31,-2],[2,-0.31,-2],[2,-0.31,2],[-2,-0.31,2]],np.float32)
gf = np.array([[0,2,1],[0,3,2]],np.int32)   # normal +Y
tri=gv[gf]; print("ground normal", np.cross(tri[0,1]-tri[0,0], tri[0,2]-tri[0,0]))
sol.add_collider(gv, gf)
for k in range(len(sol.colliders)):
    vv = sol.colliders.items[k]["start"].numpy(); sol.colliders.set_frame(k, vv, vv)
steps = int(sys.argv[2]) if len(sys.argv)>2 else 150
t=time.time()
for s in range(steps):
    sol.step()
    if s % 30 == 0 or s == steps-1:
        x = sol.positions()
        r = np.linalg.norm(x, axis=1)
        print(f"step {s:4d} y[min,mean]=({x[:,1].min():.3f},{x[:,1].mean():.3f}) min|x| from sphere center={r.min():.4f} "
              f"vt={sol.stats['vt']} ee={sol.stats['ee']} dets={sol.stats['detections']} {sol.stats['step_ms']:.0f}ms finite={np.isfinite(x).all()}")
print("total", round(time.time()-t,1), "s")
e = model.edges; x = sol.positions()
ratio = np.linalg.norm(x[e[:,1]]-x[e[:,0]],axis=1)/np.linalg.norm(v[e[:,1]]-v[e[:,0]],axis=1)
print("edge stretch ratio min/max", ratio.min().round(3), ratio.max().round(3))
np.save("/tmp/drape.npy", x)
