import sys, json, math
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
import numpy as np, torch, warp as wp
# Reference: an official NeDO checkout (https://github.com/zhojyu/nedo) next to this repo, or $NEDO_OFFICIAL.
sys.path.insert(0, os.environ.get("NEDO_OFFICIAL", str(ROOT.parent / "nedo")))
sys.path.insert(0, str(ROOT / "nedo_cloth"))
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.state import History
from core.network_wp import WarpLearnedOptimizer
wp.config.quiet = True; wp.init()
data = np.load(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "nedo_cloth/weights/nedo_2026_12_05.npz"))
cfg = json.loads(bytes(data["__config__"]).decode())
W = {k: data[k] for k in data.files if k != "__config__"}
net = LearnedOptimizer(**cfg); net.load_state_dict({k: torch.from_numpy(v) for k, v in W.items()}); net.eval()
# grid mesh graph
nx = 12; n = nx * nx
edges = []
for r in range(nx):
    for c in range(nx):
        i = r * nx + c
        if c + 1 < nx: edges.append((i, i + 1))
        if r + 1 < nx: edges.append((i, i + nx))
        if c + 1 < nx and r + 1 < nx: edges.append((i, i + nx + 1))
E = torch.tensor(edges).T
loops = torch.arange(n).expand(2, -1)
graph = MeshGraph.build(torch.cat((E, E.flip(0), loops), 1), n)
rng = np.random.default_rng(0)
pinned = torch.zeros(n, dtype=torch.bool); pinned[:nx] = True
hist = History(torch.from_numpy(rng.normal(size=(1, n, 3)).astype(np.float32)) * 3,
               torch.from_numpy(rng.normal(size=(1, n, 3)).astype(np.float32)) * 1e-3,
               torch.full((1, 1, 3), math.log(1e-4)))
wnet = WarpLearnedOptimizer(W, cfg, "cpu")
row_ptr = wp.array(graph.row_ptr.numpy().astype(np.int32), dtype=wp.int32)
nbr = wp.array(graph.neighbors.numpy().astype(np.int32), dtype=wp.int32)
lg = wp.array(hist.last_gradient[0].numpy(), dtype=wp.vec3); lu = wp.array(hist.last_update[0].numpy(), dtype=wp.vec3)
ls = wp.array(hist.log_scale[0].numpy(), dtype=wp.vec3)
pin_wp = wp.array(pinned.numpy().astype(np.int32), dtype=wp.int32)
upd = wp.zeros(n, dtype=wp.vec3)
for step in range(3):
    g = torch.from_numpy(rng.normal(size=(1, n, 3)).astype(np.float32)) * (10 ** step)
    with torch.no_grad():
        u_ref, hist = net(gradient=g, history=hist, pinned=pinned, graph=graph)
    wnet.forward(wp.array(g[0].numpy(), dtype=wp.vec3), lg, lu, ls, pin_wp, int((~pinned).sum()), row_ptr, nbr, upd)
    lu.assign(upd)  # in this unit test the realized update == network update
    u = upd.numpy()
    rel = np.abs(u - u_ref[0].numpy()).max() / np.abs(u_ref[0].numpy()).max()
    print(f"step {step}: max rel err update {rel:.2e}  log_scale ref {hist.log_scale.flatten().numpy()} warp {ls.numpy().flatten()}")
    assert rel < 1e-4
print("NETWORK PARITY OK")

# NumPy CPU path parity
from core.network_np import NumpyLearnedOptimizer
net2 = LearnedOptimizer(**cfg); net2.load_state_dict({k: torch.from_numpy(v) for k, v in W.items()}); net2.eval()
hist2 = History(torch.zeros(1, n, 3), torch.zeros(1, n, 3), torch.full((1, 1, 3), math.log(1e-4)))
npn = NumpyLearnedOptimizer(W, cfg)
lg2, lu2 = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
ls2 = np.full((1, 3), math.log(1e-4), np.float32); up2 = np.zeros((n, 3), np.float32)
for step in range(3):
    g = torch.from_numpy(rng.normal(size=(1, n, 3)).astype(np.float32))
    with torch.no_grad():
        u_ref, hist2 = net2(gradient=g, history=hist2, pinned=pinned, graph=graph)
    npn.forward(g[0].numpy(), lg2, lu2, ls2, pinned.numpy().astype(np.int32), int((~pinned).sum()),
                graph.row_ptr.numpy(), graph.neighbors.numpy(), up2)
    lu2[:] = up2
    rel = np.abs(up2 - u_ref[0].numpy()).max() / np.abs(u_ref[0].numpy()).max()
    print(f"numpy step {step}: rel err {rel:.2e}"); assert rel < 1e-4
print("NUMPY PARITY OK")
