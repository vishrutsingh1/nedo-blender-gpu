"""Rest-state precomputation in NumPy (extends nedo/model.py ModelBuilder/TetModelBuilder, Apache-2.0).

A model is assembled from *parts*: cloth sheets (triangles) and soft bodies (tetrahedra). Materials are
per vertex (object preset x painted vertex-group weights) and resolved to faces / hinges / tets.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ClothPart:
    rest: np.ndarray                 # (n,3) Y-up world
    faces: np.ndarray                # (f,3) local indices
    pinned: np.ndarray               # (n,) bool
    density: np.ndarray              # (n,) kg/m^2
    tri_ke: np.ndarray               # (n,)
    tri_ka: np.ndarray               # (n,)
    edge_ke: np.ndarray              # (n,)
    sew: np.ndarray = None           # (s,2) local vertex pairs pulled together
    keep_rest_angles: bool = False   # bend toward the modelled shape instead of flat
    tearable: np.ndarray = None      # (n,) bool: faces whose corners are all tearable may tear


@dataclass
class SoftPart:
    rest: np.ndarray                 # (n,3) tet nodes, Y-up world
    tets: np.ndarray                 # (t,4)
    pinned: np.ndarray
    density: float                   # kg/m^3
    young: float
    poisson: float


@dataclass
class Model:
    rest: np.ndarray
    faces: np.ndarray
    edges: np.ndarray
    hinges: np.ndarray
    hinge_faces: np.ndarray
    hinge_weight: np.ndarray
    hinge_rest: np.ndarray
    dm: np.ndarray                   # (F,2,2) rest shape (for plasticity)
    dm_inverse: np.ndarray
    face_area: np.ndarray            # 0 for soft-body surface faces
    face_mu: np.ndarray
    face_bulk: np.ndarray
    face_slope: np.ndarray
    vertex_mass: np.ndarray
    pinned: np.ndarray
    near_row_ptr: np.ndarray
    near_cols: np.ndarray
    graph_row_ptr: np.ndarray
    graph_neighbors: np.ndarray
    sew: np.ndarray
    tets: np.ndarray
    tet_dm_inverse: np.ndarray
    tet_volume: np.ndarray
    tet_mu: np.ndarray
    tet_lam: np.ndarray
    face_tearable: np.ndarray = None
    cloth_faces: int = 0             # faces [0, cloth_faces) are cloth
    skipped_hinges: int = 0
    info: dict = field(default_factory=dict)


def mesh_topology(faces: np.ndarray):
    adjacent: dict[tuple[int, int], list[int]] = {}
    for face_id, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            adjacent.setdefault((u, v) if u < v else (v, u), []).append(face_id)
    edges = np.array(sorted(adjacent), dtype=np.int32).reshape(-1, 2)
    hinges, shared, skipped = [], [], 0
    for edge, pair in adjacent.items():
        if len(pair) == 2:
            hinges.append(pair)
            shared.append(edge)
        elif len(pair) > 2:
            skipped += 1
    return edges, np.array(hinges, dtype=np.int64).reshape(-1, 2), np.array(shared, dtype=np.int64).reshape(-1, 2), skipped


def _csr_from_pairs(rows, cols, n):
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    order = np.lexsort((cols, rows))
    rows, cols = rows[order], cols[order]
    keep = np.ones(len(rows), dtype=bool)
    keep[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    rows, cols = rows[keep], cols[keep]
    counts = np.bincount(rows, minlength=n)
    row_ptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(counts, out=row_ptr[1:])
    return row_ptr, cols.astype(np.int32)


def near_sets(edges: np.ndarray, n: int, rings: int):
    """Vertices within (rings-1) edge hops (incl. self), as in topology.contact_filter_keys."""
    loops = np.arange(n)
    adj_ptr, adj_cols = _csr_from_pairs(np.concatenate([edges[:, 0], edges[:, 1], loops]),
                                        np.concatenate([edges[:, 1], edges[:, 0], loops]), n)
    deg = np.diff(adj_ptr)
    rows, cols = loops.copy(), loops.copy()
    for _ in range(max(rings - 1, 0)):
        counts = deg[cols]
        total = int(counts.sum())
        starts = np.repeat(adj_ptr[cols], counts)
        offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        rows = np.repeat(rows, counts)
        cols = adj_cols[starts + offsets].astype(np.int64)
        ptr, c = _csr_from_pairs(rows, cols, n)
        rows = np.repeat(np.arange(n), np.diff(ptr))
        cols = c.astype(np.int64)
    return _csr_from_pairs(rows, cols, n)


def _dihedral(rest, hinges):
    x0, x1, x2, x3 = (rest[hinges[:, k]].astype(np.float64) for k in range(4))
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    n1, n2, e = np.cross(a, b), np.cross(c, d), x3 - x2
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-12)
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-12)
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    cos = (n1 * n2).sum(1)
    sin = (e * np.cross(n1, n2)).sum(1)
    return np.arctan2(sin, cos)


def stretching_coefficients(ke, ka):
    bulk = ka + ke
    slope = (bulk * (1e-10 - 1.0) - ke) / 2e-10
    return bulk, slope


def lame(young, poisson, shift=True):
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    return mu, (lam + mu if shift else lam)


def build_model(cloths: list[ClothPart], softs: list[SoftPart] = (), filter_rings: int = 2) -> Model:
    rest_l, faces_l, pinned_l, mass_l = [], [], [], []
    ke_v, ka_v, bend_v, sew_l, keep_l, tear_l = [], [], [], [], [], []
    graph_extra = []
    offset = 0
    for c in cloths:
        rest_l.append(np.asarray(c.rest, np.float32))
        faces_l.append(np.asarray(c.faces, np.int64) + offset)
        pinned_l.append(np.asarray(c.pinned, bool))
        ke_v.append(c.tri_ke)
        ka_v.append(c.tri_ka)
        bend_v.append(c.edge_ke)
        if c.sew is not None and len(c.sew):
            sew_l.append(np.asarray(c.sew, np.int64) + offset)
        keep_l.append(np.full(len(c.rest), c.keep_rest_angles))
        tear_l.append(np.ones(len(c.rest), bool) if c.tearable is None else np.asarray(c.tearable, bool))
        offset += len(c.rest)
    n_cloth = offset
    cloth_faces = np.concatenate(faces_l) if faces_l else np.zeros((0, 3), np.int64)

    tets_l, tet_mu_l, tet_lam_l, soft_faces_l, tet_density_l = [], [], [], [], []
    for s in softs:
        rest_l.append(np.asarray(s.rest, np.float32))
        pinned_l.append(np.asarray(s.pinned, bool))
        t = np.asarray(s.tets, np.int64) + offset
        tets_l.append(t)
        mu, lam = lame(s.young, s.poisson)
        tet_mu_l.append(np.full(len(t), mu))
        tet_lam_l.append(np.full(len(t), lam))
        tet_density_l.append(np.full(len(t), s.density))
        f = t[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
        key = np.sort(f, axis=1)
        _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        soft_faces_l.append(f[counts[inv.ravel()] == 1])
        tv = np.concatenate([t[:, [a, b]] for a in range(4) for b in range(a + 1, 4)])
        graph_extra.append(np.unique(np.sort(tv, axis=1), axis=0))
        offset += len(s.rest)

    rest = np.concatenate(rest_l).astype(np.float32)
    n = len(rest)
    pinned = np.concatenate(pinned_l)
    soft_faces = np.concatenate(soft_faces_l) if soft_faces_l else np.zeros((0, 3), np.int64)
    faces = np.concatenate([cloth_faces, soft_faces]).astype(np.int32)
    nf_cloth = len(cloth_faces)

    # cloth in-plane rest shape
    tri = rest[faces].astype(np.float64)
    first, second = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross = np.cross(first, second)
    area2 = np.linalg.norm(cross, axis=1)
    if (area2[:nf_cloth] <= 2e-12).any():
        raise ValueError(f"{int((area2[:nf_cloth] <= 2e-12).sum())} zero-area triangles: run Merge by Distance first")
    safe = np.maximum(area2, 1e-30)
    b0 = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-30)
    b1 = np.cross(cross / safe[:, None], b0)
    b1 /= np.maximum(np.linalg.norm(b1, axis=1, keepdims=True), 1e-30)
    dm = np.stack((b0, b1), axis=1) @ np.stack((first, second), axis=-1)
    dm[nf_cloth:] = np.eye(2)
    dm_inv = np.linalg.inv(dm)
    area = 0.5 * area2
    area[nf_cloth:] = 0.0

    mass = np.zeros(n, np.float64)
    if n_cloth:
        dens = np.concatenate([c.density for c in cloths]).astype(np.float64)
        va = np.zeros(n, np.float64)
        for k in range(3):
            np.add.at(va, faces[:nf_cloth, k], area[:nf_cloth] / 3.0)
        mass[:n_cloth] = va[:n_cloth] * dens
        kev = np.concatenate(ke_v)[faces[:nf_cloth]].mean(1)
        kav = np.concatenate(ka_v)[faces[:nf_cloth]].mean(1)
    else:
        kev = kav = np.zeros(0)
    face_mu = np.zeros(len(faces)); face_mu[:nf_cloth] = kev
    face_ka = np.zeros(len(faces)); face_ka[:nf_cloth] = kav
    bulk, slope = stretching_coefficients(face_mu, face_ka)

    tets = np.concatenate(tets_l).astype(np.int32) if tets_l else np.zeros((0, 4), np.int32)
    if len(tets):
        corners = rest[tets].astype(np.float64)
        tdm = np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))
        vol = np.linalg.det(tdm) / 6.0
        flip = vol < 0
        if flip.any():
            tets[flip] = tets[flip][:, [0, 2, 1, 3]]
            corners = rest[tets].astype(np.float64)
            tdm = np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))
            vol = np.linalg.det(tdm) / 6.0
        tet_dm_inv = np.linalg.inv(tdm)
        tmass = vol * np.concatenate(tet_density_l) / 4.0
        for k in range(4):
            np.add.at(mass, tets[:, k], tmass)
        tet_mu, tet_lam = np.concatenate(tet_mu_l), np.concatenate(tet_lam_l)
    else:
        tet_dm_inv = np.zeros((0, 3, 3)); vol = np.zeros(0); tet_mu = tet_lam = np.zeros(0)
    if (mass <= 0).any():
        mass[mass <= 0] = max(mass[mass > 0].min() if (mass > 0).any() else 1e-4, 1e-6)

    edges, face_pairs, shared, skipped = mesh_topology(faces)
    cloth_pair = (face_pairs < nf_cloth).all(1) if len(face_pairs) else np.zeros(0, bool)
    face_pairs, shared = face_pairs[cloth_pair], shared[cloth_pair]
    if len(face_pairs):
        hf = faces[face_pairs]
        mask = (hf != shared[:, None, :1]) & (hf != shared[:, None, 1:])
        opposite = hf[mask].reshape(-1, 2)
        hinges = np.concatenate((opposite, shared), axis=1).astype(np.int32)
        hinge_len = np.linalg.norm(rest[shared[:, 1]] - rest[shared[:, 0]], axis=1)
        bendv = np.concatenate(bend_v)
        hinge_weight = hinge_len * bendv[shared].mean(1)
        keep = np.concatenate(keep_l)[shared].all(1)
        hinge_rest = np.where(keep, _dihedral(rest, hinges), 0.0)
    else:
        hinges = np.zeros((0, 4), np.int32); face_pairs = np.zeros((0, 2), np.int64)
        hinge_weight = hinge_rest = np.zeros(0)

    face_tearable = np.zeros(len(faces), np.int32)
    if tear_l:
        face_tearable[:nf_cloth] = np.concatenate(tear_l)[faces[:nf_cloth]].all(1)
    sew = np.concatenate(sew_l).astype(np.int32) if sew_l else np.zeros((0, 2), np.int32)
    filter_edges = np.concatenate([edges, sew]) if len(sew) else edges
    near_ptr, near_cols = near_sets(filter_edges, n, filter_rings)
    g_edges = np.concatenate([edges.astype(np.int64)] + graph_extra) if graph_extra else edges.astype(np.int64)
    loops = np.arange(n)
    g_ptr, g_nbr = _csr_from_pairs(np.concatenate([g_edges[:, 1], g_edges[:, 0], loops]),
                                   np.concatenate([g_edges[:, 0], g_edges[:, 1], loops]), n)
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    return Model(
        rest=rest, faces=faces, edges=edges, hinges=hinges, hinge_faces=face_pairs.astype(np.int32),
        hinge_weight=f32(hinge_weight), hinge_rest=f32(hinge_rest),
        dm=f32(dm), dm_inverse=f32(dm_inv), face_area=f32(area),
        face_mu=f32(face_mu), face_bulk=f32(bulk), face_slope=f32(slope), vertex_mass=f32(mass),
        pinned=pinned, near_row_ptr=near_ptr, near_cols=near_cols, graph_row_ptr=g_ptr, graph_neighbors=g_nbr,
        sew=sew, tets=tets, tet_dm_inverse=f32(tet_dm_inv), tet_volume=f32(vol), tet_mu=f32(tet_mu),
        tet_lam=f32(tet_lam), face_tearable=face_tearable, cloth_faces=nf_cloth, skipped_hinges=skipped,
    )


def build_cloth_model(rest, faces, pinned=None, filter_rings=2, density=0.2, tri_ke=10.0, tri_ka=20.0, edge_ke=1e-3):
    """Convenience: single uniform cloth (used by tests)."""
    n = len(rest)
    part = ClothPart(rest=rest, faces=faces, pinned=np.zeros(n, bool) if pinned is None else pinned,
                     density=np.full(n, density), tri_ke=np.full(n, tri_ke), tri_ka=np.full(n, tri_ka),
                     edge_ke=np.full(n, edge_ke))
    return build_model([part], filter_rings=filter_rings)


# ----------------------------------------------------------------------------- soft-body meshing

def voxel_tetrahedralize(inside_fn, lo, hi, resolution):
    """Tetrahedralize a closed volume on a regular grid (6 tets per cube, Kuhn split).

    inside_fn(points (k,3)) -> bool (k,): keeps cubes whose centre or corners are inside, so the
    tet mesh encloses the surface. Returns nodes (n,3), tets (t,4).
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    size = (hi - lo).max() / max(resolution, 1)
    dims = np.maximum(np.ceil((hi - lo) / size).astype(int), 1) + 1
    lo = lo - 0.5 * size
    ii, jj, kk = np.meshgrid(*[np.arange(d) for d in dims], indexing="ij")
    cells = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], 1)
    centres = lo + (cells + 0.5) * size
    keep = inside_fn(centres)
    corners_off = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    for off in corners_off:
        keep |= inside_fn(lo + (cells + off) * size)
    cells = cells[keep]
    if len(cells) == 0:
        raise ValueError("Soft body: no volume found (is the mesh closed with outward normals?)")
    # unique corner nodes
    corner_ids = cells[:, None, :] + corners_off[None]
    flat = corner_ids.reshape(-1, 3)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 8)
    nodes = lo + uniq * size
    # Kuhn subdivision of the cube (vertices indexed by bit pattern x*4+y*2+z)
    paths = [(0, 4, 6, 7), (0, 4, 5, 7), (0, 2, 6, 7), (0, 2, 3, 7), (0, 1, 5, 7), (0, 1, 3, 7)]
    tets = np.concatenate([inv[:, list(p)] for p in paths])
    return nodes.astype(np.float32), tets.astype(np.int32)


def embed_points(points, nodes, tets):
    """Barycentric embedding of render vertices into the tet mesh (nearest tet by centroid, then exact)."""
    corners = nodes[tets].astype(np.float64)
    cent = corners.mean(1)
    T = np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1))
    Tinv = np.linalg.inv(T)
    tet_ids = np.empty(len(points), np.int64)
    weights = np.empty((len(points), 4), np.float64)
    # coarse candidate search by centroid distance in chunks
    k = min(16, len(tets))
    for s in range(0, len(points), 2048):
        p = points[s:s + 2048].astype(np.float64)
        d2 = ((p[:, None, :] - cent[None]) ** 2).sum(-1) if len(tets) < 20000 else None
        if d2 is None:
            # large meshes: grid-free fallback via partial sort over chunks of tets
            d2 = np.full((len(p), len(tets)), np.inf)
            for t0 in range(0, len(tets), 20000):
                d2[:, t0:t0 + 20000] = ((p[:, None, :] - cent[None, t0:t0 + 20000]) ** 2).sum(-1)
        cand = np.argpartition(d2, k - 1, axis=1)[:, :k]
        rel = p[:, None, :] - corners[cand, 0]
        lam = np.einsum("pkij,pkj->pki", Tinv[cand], rel)
        bary = np.concatenate([1.0 - lam.sum(-1, keepdims=True), lam], -1)
        score = bary.min(-1)  # largest min-weight = most inside
        best = score.argmax(1)
        tet_ids[s:s + 2048] = cand[np.arange(len(p)), best]
        weights[s:s + 2048] = bary[np.arange(len(p)), best]
    return tet_ids.astype(np.int32), weights.astype(np.float32)
