import bpy


class NEDO_PT_main(bpy.types.Panel):
    bl_label = "NeDO Cloth (GPU)"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO GPU"

    def draw(self, context):
        layout = self.layout
        s = context.scene.nedo
        from . import deps
        box = layout.box()
        if not deps.warp_installed():
            box.label(text="NVIDIA Warp not installed", icon="ERROR")
            box.operator("nedo_gpu.install_backend", icon="IMPORT")
            return
        row = box.row()
        row.label(text=s.device_name or "Device not checked", icon="MEMORY")
        row.operator("nedo_gpu.check_gpu", text="", icon="FILE_REFRESH")
        box.prop(s, "device", text="")

        obj = context.active_object
        col = layout.column(align=True)
        col.label(text="Selected objects:")
        row = col.row(align=True)
        row.operator("nedo_gpu.set_role", text="Cloth", icon="MOD_CLOTH").role = "CLOTH"
        row.operator("nedo_gpu.set_role", text="Soft", icon="MOD_SOFT").role = "SOFTBODY"
        row.operator("nedo_gpu.set_role", text="Collider", icon="MOD_PHYSICS").role = "COLLIDER"
        row.operator("nedo_gpu.set_role", text="", icon="X").role = "NONE"
        if obj and obj.type == "MESH":
            layout.label(text=f"{obj.name}: {obj.nedo.role.title()}")
            if obj.nedo.role in ("CLOTH", "SOFTBODY"):
                layout.prop_search(obj.nedo, "pin_group", obj, "vertex_groups", icon="PINNED")

        layout.separator()
        from . import ops
        big = layout.row(align=True)
        big.scale_y = 1.6
        if ops.is_running():
            if ops.is_paused():
                big.operator("nedo_gpu.pause", text="Resume", icon="PLAY")
            else:
                big.operator("nedo_gpu.pause", text="Pause", icon="PAUSE")
            big.operator("nedo_gpu.stop", text="Stop", icon="CANCEL")
        else:
            big.operator("nedo_gpu.simulate", icon="PLAY")
        row = layout.row(align=True)
        row.operator("nedo_gpu.clear_cache", icon="TRASH")
        row.operator("nedo_gpu.bake_shape_keys", icon="SHAPEKEY_DATA")
        if s.status:
            layout.label(text=s.status, icon="INFO")
        if s.substeps_used:
            layout.label(text=f"{s.substeps_used} substeps/frame · {s.contacts}")


class NEDO_PT_fabric(bpy.types.Panel):
    bl_label = "Active Object Material"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO GPU"
    bl_parent_id = "NEDO_PT_main"

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == "MESH" and o.nedo.role in ("CLOTH", "SOFTBODY")

    def draw(self, context):
        obj = context.active_object
        p = obj.nedo
        layout = self.layout
        if p.role == "SOFTBODY":
            layout.prop(p, "soft_preset")
            col = layout.column(align=True)
            for k in ("soft_density", "young", "poisson", "soft_resolution"):
                col.prop(p, k)
            return
        layout.prop(p, "preset")
        col = layout.column(align=True)
        for k in ("density", "tri_ke", "tri_ka", "edge_ke"):
            col.prop(p, k)
        layout.prop(p, "keep_shape")
        layout.label(text="Painted maps (vertex groups):")
        for grp, fac in (("stiff_group", "stiff_factor"), ("bend_group", "bend_factor"), ("density_group", "density_factor")):
            row = layout.row(align=True)
            row.prop_search(p, grp, obj, "vertex_groups")
            row.prop(p, fac)
        layout.prop_search(p, "tear_group", obj, "vertex_groups")


class NEDO_PT_forces(bpy.types.Panel):
    bl_label = "Wind, Sewing, Tearing, Plasticity"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO GPU"
    bl_parent_id = "NEDO_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.nedo
        col = self.layout.column(align=True)
        col.prop(s, "wind_speed")
        col.prop(s, "wind_dir")
        col.prop(s, "wind_drag")
        col.separator()
        col.prop(s, "sew_stiffness")
        col.label(text="Loose edges in a cloth mesh are sewn together", icon="INFO")
        col.separator()
        col.prop(s, "tearing")
        sub = col.column(align=True); sub.active = s.tearing
        sub.prop(s, "tear_threshold")
        col.separator()
        col.prop(s, "plasticity")
        sub = col.column(align=True); sub.active = s.plasticity
        for k in ("yield_strain", "yield_angle", "plastic_rate"):
            sub.prop(s, k)


class NEDO_PT_solver(bpy.types.Panel):
    bl_label = "Solver & Collisions"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO GPU"
    bl_parent_id = "NEDO_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.nedo
        col = self.layout.column(align=True)
        for p in ("substep_rate", "iterations", "gravity", "damping", "friction", "cloth_friction"):
            col.prop(s, p)
        col.separator()
        col.prop(s, "self_collision")
        sub = col.column(align=True)
        sub.active = s.self_collision
        for p in ("dat", "query_radius", "cloth_contact_radius", "cloth_contact_stiffness"):
            sub.prop(s, p)
        col.separator()
        col.prop(s, "body_contact_radius")
        col.prop(s, "body_contact_stiffness")
        col.separator()
        col.prop(s, "cache_dir")


class NEDO_PT_demo(bpy.types.Panel):
    bl_label = "Demo Scenes"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO GPU"
    bl_parent_id = "NEDO_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        col = self.layout.column(align=True)
        col.operator("nedo_gpu.demo", text="Drape on sphere").kind = "DRAPE"
        col.operator("nedo_gpu.demo", text="Two layers").kind = "LAYERS"
        col.operator("nedo_gpu.demo", text="Curtain + moving ball").kind = "CURTAIN"
        col.operator("nedo_gpu.demo", text="Flag in wind").kind = "FLAG"
        col.operator("nedo_gpu.demo", text="Tearing sheet").kind = "TEAR"
        col.operator("nedo_gpu.demo", text="Soft bodies").kind = "SOFT"
        col.operator("nedo_gpu.demo", text="Painted stiffness").kind = "STIFF"


CLASSES = (NEDO_PT_main, NEDO_PT_fabric, NEDO_PT_forces, NEDO_PT_solver, NEDO_PT_demo)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
