"""Blender <-> solver data plumbing: mesh extraction, coordinate frames, PC2 point caches."""
from __future__ import annotations

import os
import struct
import tempfile

import bpy
import numpy as np

CACHE_MOD_NAME = "NeDO Cache"


# Blender is Z-up, NeDO kernels are Y-up (gravity acts on -Y).
def to_y_up(p: np.ndarray) -> np.ndarray:
    out = np.empty_like(p, dtype=np.float32)
    out[..., 0] = p[..., 0]
    out[..., 1] = p[..., 2]
    out[..., 2] = -p[..., 1]
    return out


def to_z_up(p: np.ndarray) -> np.ndarray:
    out = np.empty_like(p, dtype=np.float32)
    out[..., 0] = p[..., 0]
    out[..., 1] = -p[..., 2]
    out[..., 2] = p[..., 1]
    return out


def mat_np(m) -> np.ndarray:
    return np.array(m, dtype=np.float64)


def transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return (points @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)


def mesh_local_coords(mesh) -> np.ndarray:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def mesh_triangles(mesh) -> np.ndarray:
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape(-1, 3)


def pin_mask(obj, group_name: str, n: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    if not group_name or group_name not in obj.vertex_groups:
        return mask
    gi = obj.vertex_groups[group_name].index
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == gi and g.weight > 0.5:
                mask[v.index] = True
                break
    return mask


def evaluated_world_mesh(obj, depsgraph):
    """World-space (Z-up) vertices and triangles of the evaluated object (modifiers, armatures)."""
    eo = obj.evaluated_get(depsgraph)
    mesh = eo.to_mesh()
    try:
        verts = transform(mesh_local_coords(mesh), mat_np(eo.matrix_world))
        tris = mesh_triangles(mesh)
    finally:
        eo.to_mesh_clear()
    return verts, tris


# ----------------------------------------------------------------------------- cache files

def cache_dir(scene) -> str:
    custom = scene.nedo.cache_dir
    if custom:
        path = bpy.path.abspath(custom)
    elif bpy.data.filepath:
        path = bpy.path.abspath("//nedo_cache")
    else:
        path = os.path.join(tempfile.gettempdir(), "nedo_cache")
    os.makedirs(path, exist_ok=True)
    return path


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


class PC2Writer:
    HEADER = struct.Struct("<12siiffi")

    def __init__(self, path: str, rest_local: np.ndarray, start_frame: int, samples: int):
        self.path = path
        self.n = len(rest_local)
        self.samples = samples
        with open(path, "wb") as f:
            f.write(self.HEADER.pack(b"POINTCACHE2\0", 1, self.n, float(start_frame), 1.0, samples))
            block = np.ascontiguousarray(rest_local, dtype="<f4").tobytes()
            for _ in range(samples):
                f.write(block)

    def write(self, sample: int, local: np.ndarray):
        if not (0 <= sample < self.samples):
            return
        with open(self.path, "r+b") as f:
            f.seek(self.HEADER.size + sample * self.n * 12)
            f.write(np.ascontiguousarray(local, dtype="<f4").tobytes())


def attach_cache_modifier(obj, path: str, frame_start: int):
    mod = obj.modifiers.get(CACHE_MOD_NAME)
    if mod is None:
        mod = obj.modifiers.new(CACHE_MOD_NAME, "MESH_CACHE")
    mod.cache_format = "PC2"
    mod.filepath = path
    mod.frame_start = float(frame_start)
    mod.frame_scale = 1.0
    mod.play_mode = "SCENE"
    mod.time_mode = "FRAME"
    mod.deform_mode = "OVERWRITE"
    mod.interpolation = "LINEAR"
    mod.forward_axis = "POS_Y"
    mod.up_axis = "POS_Z"
    mod.flip_axis = (False, False, False)
    # Keep the cache first so later modifiers (Subdivision, Solidify...) stack on the simulation.
    idx = list(obj.modifiers).index(mod)
    if idx != 0:
        with bpy.context.temp_override(object=obj):
            bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
    return mod


def remove_cache_modifier(obj):
    mod = obj.modifiers.get(CACHE_MOD_NAME)
    if mod is not None:
        path = bpy.path.abspath(mod.filepath)
        obj.modifiers.remove(mod)
        try:
            if path and os.path.basename(path).startswith("nedo_") and os.path.exists(path):
                os.remove(path)
        except OSError:
            pass


# ----------------------------------------------------------------------------- materials & topology

def group_weights(obj, group_name: str, n: int) -> np.ndarray:
    w = np.zeros(n, dtype=np.float32)
    if not group_name or group_name not in obj.vertex_groups:
        return w
    gi = obj.vertex_groups[group_name].index
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == gi:
                w[v.index] = g.weight
                break
    return w


def loose_edges(mesh, tris: np.ndarray) -> np.ndarray:
    """Edges that belong to no face: Blender's convention for sewing threads."""
    ev = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", ev)
    ev = np.sort(ev.reshape(-1, 2), axis=1)
    if len(tris) == 0:
        return ev
    fe = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    face_keys = set(map(tuple, fe.tolist()))
    keep = np.array([tuple(e) not in face_keys for e in ev.tolist()], dtype=bool)
    return ev[keep]


def inside_function(world_verts: np.ndarray, tris: np.ndarray):
    """Point-in-closed-mesh test via the nearest surface point's normal (needs outward normals)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([Vector(p) for p in world_verts.tolist()], tris.tolist())

    def inside(points: np.ndarray) -> np.ndarray:
        out = np.zeros(len(points), dtype=bool)
        for i, p in enumerate(points.tolist()):
            loc, nrm, _idx, _d = bvh.find_nearest(Vector(p))
            if loc is not None:
                out[i] = (Vector(p) - loc).dot(nrm) < 0.0
        return out
    return inside


# ----------------------------------------------------------------------------- tearing display

TEAR_MOD_NAME = "NeDO Tear"
TEAR_ATTR = "nedo_torn_frame"


def _ab(compare_node):
    """The A/B float inputs of a Compare node (socket layout differs across Blender versions)."""
    socks = [sk for sk in compare_node.inputs if sk.enabled and sk.type == "VALUE"]
    if len(socks) < 2:
        socks = [sk for sk in compare_node.inputs if sk.type == "VALUE"]
    return socks[0], socks[1]


def tear_node_group():
    name = "NeDO Tear v2"
    ng = bpy.data.node_groups.get(name)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = ng.nodes
    gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    attr = n.new("GeometryNodeInputNamedAttribute")
    attr.data_type = "INT"
    attr.inputs["Name"].default_value = TEAR_ATTR
    time = n.new("GeometryNodeInputSceneTime")
    ge = n.new("FunctionNodeCompare"); ge.data_type = "FLOAT"; ge.operation = "GREATER_EQUAL"
    le = n.new("FunctionNodeCompare"); le.data_type = "FLOAT"; le.operation = "LESS_EQUAL"
    ge_a, ge_b = _ab(ge)
    le_a, le_b = _ab(le)
    ge_b.default_value = 0.0
    both = n.new("FunctionNodeBooleanMath"); both.operation = "AND"
    delete = n.new("GeometryNodeDeleteGeometry"); delete.domain = "FACE"; delete.mode = "ALL"
    L = ng.links
    L.new(attr.outputs["Attribute"], ge_a)
    L.new(attr.outputs["Attribute"], le_a)
    L.new(time.outputs["Frame"], le_b)
    L.new(ge.outputs[0], both.inputs[0])
    L.new(le.outputs[0], both.inputs[1])
    L.new(gin.outputs[0], delete.inputs["Geometry"])
    L.new(both.outputs[0], delete.inputs["Selection"])
    L.new(delete.outputs[0], gout.inputs[0])
    return ng


def write_torn_frames(obj, torn_poly: np.ndarray):
    mesh = obj.data
    attr = mesh.attributes.get(TEAR_ATTR)
    if attr is None:
        attr = mesh.attributes.new(TEAR_ATTR, "INT", "FACE")
    attr.data.foreach_set("value", torn_poly.astype(np.int32))
    mesh.update()
    mod = obj.modifiers.get(TEAR_MOD_NAME)
    if mod is None:
        mod = obj.modifiers.new(TEAR_MOD_NAME, "NODES")
    if mod.node_group is None or mod.node_group.name != "NeDO Tear v2":
        mod.node_group = tear_node_group()


def remove_tear(obj):
    mod = obj.modifiers.get(TEAR_MOD_NAME)
    if mod is not None:
        obj.modifiers.remove(mod)
    if obj.type == "MESH" and obj.data.attributes.get(TEAR_ATTR) is not None:
        obj.data.attributes.remove(obj.data.attributes[TEAR_ATTR])


def triangle_polygons(mesh) -> np.ndarray:
    mesh.calc_loop_triangles()
    poly = np.empty(len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", poly)
    return poly


# ----------------------------------------------------------------------------- shape-key bake

def read_pc2(path: str):
    with open(path, "rb") as f:
        head = PC2Writer.HEADER.unpack(f.read(PC2Writer.HEADER.size))
        n, start, samples = head[2], head[3], head[5]
        data = np.frombuffer(f.read(), dtype="<f4")[: samples * n * 3].reshape(samples, n, 3)
    return int(start), data


def bake_shape_keys(obj, step: int = 1):
    mod = obj.modifiers.get(CACHE_MOD_NAME)
    if mod is None:
        return 0
    start, data = read_pc2(bpy.path.abspath(mod.filepath))
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    for kb in list(obj.data.shape_keys.key_blocks):
        if kb.name.startswith("NeDO_"):
            obj.shape_key_remove(kb)
    frames = list(range(0, len(data), step))
    keys = []
    for s in frames:
        kb = obj.shape_key_add(name=f"NeDO_{start + s:04d}", from_mix=False)
        kb.data.foreach_set("co", np.ascontiguousarray(data[s]).ravel())
        keys.append((start + s, kb))
    for idx, (frame, kb) in enumerate(keys):
        prev_f = keys[idx - 1][0] if idx else None
        next_f = keys[idx + 1][0] if idx + 1 < len(keys) else None
        for f, val in ((prev_f, 0.0), (frame, 1.0), (next_f, 0.0)):
            if f is not None:
                kb.value = val
                kb.keyframe_insert("value", frame=f)
        kb.value = 0.0
    obj.modifiers.remove(mod)
    return len(keys)
