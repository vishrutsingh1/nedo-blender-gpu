import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
                       PointerProperty, StringProperty)

# density kg/m^2, tri_ke, tri_ka (N/m), edge_ke bending
PRESETS = {
    "NEDO": ("NeDO default", 0.20, 10.0, 20.0, 1e-3),
    "GARMENT": ("Garment (official two-layer)", 0.25, 15.0, 25.0, 5e-4),
    "SILK": ("Silk", 0.10, 6.0, 12.0, 1e-4),
    "COTTON": ("Cotton", 0.20, 12.0, 24.0, 1.5e-3),
    "DENIM": ("Denim", 0.40, 40.0, 60.0, 6e-3),
    "LEATHER": ("Leather", 0.60, 80.0, 120.0, 2e-2),
    "RUBBER": ("Rubber sheet", 0.80, 30.0, 300.0, 5e-3),
}
SOFT_PRESETS = {
    "JELLY": ("Soft jelly", 1000.0, 2e4, 0.45),
    "SQUISHY": ("Squishy (official ball)", 1000.0, 1e5, 0.4),
    "RUBBER": ("Rubber", 1100.0, 1e6, 0.45),
}


def _apply_preset(self, context):
    if self.preset in PRESETS:
        _, d, ke, ka, eke = PRESETS[self.preset]
        self["density"], self["tri_ke"], self["tri_ka"], self["edge_ke"] = d, ke, ka, eke


def _apply_soft_preset(self, context):
    if self.soft_preset in SOFT_PRESETS:
        _, d, e, nu = SOFT_PRESETS[self.soft_preset]
        self["soft_density"], self["young"], self["poisson"] = d, e, nu


class NedoSceneProps(bpy.types.PropertyGroup):
    device: EnumProperty(name="Device", items=[
        ("AUTO", "Auto (GPU if available)", ""),
        ("CUDA", "NVIDIA GPU (CUDA)", ""),
        ("CPU", "CPU (NumPy network)", ""),
    ], default="AUTO")
    friction: FloatProperty(name="Collider friction", default=0.6, min=0.0, max=2.0)
    cloth_friction: FloatProperty(name="Cloth friction", default=0.6, min=0.0, max=2.0)
    gravity: FloatProperty(name="Gravity (m/s²)", default=9.81, min=-50.0, max=50.0)
    damping: FloatProperty(name="Air damping", default=0.0, min=0.0, max=20.0)
    substep_rate: IntProperty(name="Substep rate (Hz)", default=300, min=60, max=1200,
                              description="NeDO was trained at 300 steps per second; substeps per frame are derived from this")
    iterations: IntProperty(name="Iterations", default=10, min=1, max=60,
                            description="Learned optimizer iterations per substep (official examples use 5-40)")
    self_collision: BoolProperty(name="Self & cloth-cloth collision", default=True)
    dat: BoolProperty(name="Penetration-free (DAT)", default=True,
                      description="Divide-and-Truncate: guarantees cloth never passes through itself")
    query_radius: FloatProperty(name="Contact search radius", default=0.008, min=0.001, max=0.1, precision=4, unit="LENGTH")
    cloth_contact_radius: FloatProperty(name="Cloth thickness", default=0.002, min=0.0002, max=0.05, precision=4, unit="LENGTH")
    cloth_contact_stiffness: FloatProperty(name="Cloth contact stiffness", default=1000.0, min=0.0, max=100000.0)
    body_contact_radius: FloatProperty(name="Collider offset", default=0.005, min=0.0005, max=0.1, precision=4, unit="LENGTH")
    body_contact_stiffness: FloatProperty(name="Collider stiffness", default=2000.0, min=0.0, max=100000.0)
    # forces & effects
    wind_dir: FloatVectorProperty(name="Wind direction", size=3, default=(1.0, 0.0, 0.0), subtype="DIRECTION")
    wind_speed: FloatProperty(name="Wind speed (m/s)", default=0.0, min=0.0, max=60.0)
    wind_drag: FloatProperty(name="Air drag", default=1.2, min=0.0, max=20.0)
    sew_stiffness: FloatProperty(name="Sewing stiffness", default=50.0, min=0.0, max=5000.0,
                                 description="Loose edges in a cloth mesh are sewing threads pulled to zero length")
    tearing: BoolProperty(name="Tearing", default=False)
    tear_threshold: FloatProperty(name="Tear at stretch", default=1.6, min=1.05, max=5.0)
    plasticity: BoolProperty(name="Plasticity", default=False, description="Cloth keeps wrinkles and creases")
    yield_strain: FloatProperty(name="Yield strain", default=0.08, min=0.0, max=1.0)
    yield_angle: FloatProperty(name="Yield bend", default=0.6, min=0.0, max=3.14, subtype="ANGLE")
    plastic_rate: FloatProperty(name="Plastic rate", default=0.05, min=0.0, max=1.0)
    cache_dir: StringProperty(name="Cache folder", subtype="DIR_PATH", default="",
                              description="Empty: //nedo_cache next to the .blend (or the temp folder if unsaved)")

    status: StringProperty(default="")
    device_name: StringProperty(default="")
    last_frame_ms: FloatProperty(default=0.0)
    substeps_used: IntProperty(default=0)
    contacts: StringProperty(default="")


class NedoObjectProps(bpy.types.PropertyGroup):
    role: EnumProperty(name="NeDO role", items=[
        ("NONE", "None", ""),
        ("CLOTH", "Cloth", "Simulated thin shell"),
        ("SOFTBODY", "Soft body", "Simulated volume (closed mesh), tetrahedralized automatically"),
        ("COLLIDER", "Collider", "Animated/deforming obstacle (any mesh; open meshes like floors work)"),
    ], default="NONE")
    pin_group: StringProperty(name="Pin group", default="",
                              description="Vertex group (weight > 0.5) pinned to the object's animated transform")
    # cloth material (per object)
    preset: EnumProperty(name="Fabric", update=_apply_preset, default="NEDO",
                         items=[(k, v[0], "") for k, v in PRESETS.items()] + [("CUSTOM", "Custom", "")])
    density: FloatProperty(name="Density (kg/m²)", default=0.2, min=0.01, max=5.0)
    tri_ke: FloatProperty(name="Stretch stiffness", default=10.0, min=0.1, max=5000.0)
    tri_ka: FloatProperty(name="Area stiffness", default=20.0, min=0.1, max=5000.0)
    edge_ke: FloatProperty(name="Bending", default=1e-3, min=0.0, max=1.0, precision=5)
    keep_shape: BoolProperty(name="Keep modelled curvature", default=False,
                             description="Bend toward the mesh's modelled shape (pre-shaped garments) instead of flat")
    stiff_group: StringProperty(name="Stiffness map", default="")
    stiff_factor: FloatProperty(name="Painted ×", default=5.0, min=0.01, max=100.0,
                                description="Stiffness multiplier where the map weight is 1 (lerps from 1×)")
    bend_group: StringProperty(name="Bending map", default="")
    bend_factor: FloatProperty(name="Painted ×", default=10.0, min=0.0, max=1000.0)
    tear_group: StringProperty(name="Tear map", default="",
                               description="If set, only faces painted in this vertex group (weight > 0.5) can tear")
    density_group: StringProperty(name="Density map", default="")
    density_factor: FloatProperty(name="Painted ×", default=3.0, min=0.01, max=100.0)
    # soft body
    soft_preset: EnumProperty(name="Material", update=_apply_soft_preset, default="SQUISHY",
                              items=[(k, v[0], "") for k, v in SOFT_PRESETS.items()] + [("CUSTOM", "Custom", "")])
    soft_density: FloatProperty(name="Density (kg/m³)", default=1000.0, min=1.0, max=20000.0)
    young: FloatProperty(name="Young's modulus (Pa)", default=1e5, min=100.0, max=1e9)
    poisson: FloatProperty(name="Poisson ratio", default=0.4, min=0.0, max=0.49)
    soft_resolution: IntProperty(name="Tet resolution", default=10, min=3, max=40,
                                 description="Voxels across the longest side")


CLASSES = (NedoSceneProps, NedoObjectProps)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.nedo = PointerProperty(type=NedoSceneProps)
    bpy.types.Object.nedo = PointerProperty(type=NedoObjectProps)


def unregister():
    del bpy.types.Object.nedo
    del bpy.types.Scene.nedo
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
