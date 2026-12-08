import math
import traceback

import bpy

from . import bridge

_SESSION = {"sim": None, "timer": None, "paused": False, "stop": False}


def _add_timer(context):
    wm = context.window_manager
    if _SESSION["timer"] is None:
        _SESSION["timer"] = wm.event_timer_add(0.001, window=context.window)


def _remove_timer(context):
    if _SESSION["timer"] is not None:
        context.window_manager.event_timer_remove(_SESSION["timer"])
        _SESSION["timer"] = None


def _redraw(context):
    for area in context.screen.areas:
        if area.type in {"VIEW_3D", "PROPERTIES"}:
            area.tag_redraw()


class NEDO_OT_set_role(bpy.types.Operator):
    bl_idname = "nedo_gpu.set_role"
    bl_label = "Set NeDO Role"
    bl_description = "Set the NeDO role of the selected mesh objects"
    bl_options = {"REGISTER", "UNDO"}
    role: bpy.props.StringProperty(default="CLOTH")

    def execute(self, context):
        count = 0
        for obj in context.selected_objects:
            if obj.type == "MESH":
                obj.nedo.role = self.role
                if self.role not in ("CLOTH", "SOFTBODY"):
                    bridge.remove_cache_modifier(obj)
                    bridge.remove_tear(obj)
                count += 1
        self.report({"INFO"}, f"{count} object(s) set to {self.role.title()}")
        return {"FINISHED"}


class NEDO_OT_simulate(bpy.types.Operator):
    bl_idname = "nedo_gpu.simulate"
    bl_label = "Simulate"
    bl_description = "Simulate all NeDO objects over the scene frame range (Pause/Stop in the panel, or Esc)"

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _SESSION["sim"] is None

    def invoke(self, context, event):
        from . import deps
        if not deps.warp_installed():
            self.report({"ERROR"}, "Install the GPU backend first (NeDO GPU panel)")
            return {"CANCELLED"}
        from .session import SimSession
        context.scene.nedo.status = "Compiling GPU kernels (first run only)..."
        try:
            _SESSION["sim"] = SimSession(context)
        except Exception as exc:
            traceback.print_exc()
            context.scene.nedo.status = f"Error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        wm = context.window_manager
        _SESSION["paused"] = False
        _SESSION["stop"] = False
        _add_timer(context)
        wm.modal_handler_add(self)
        sim = _SESSION["sim"]
        wm.progress_begin(sim.frame_start, sim.frame_end)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        sim = _SESSION["sim"]
        if _SESSION["stop"] or (event.type == "ESC" and event.value == "PRESS"):
            return self._finish(context, f"Stopped at frame {sim.frame}")
        if event.type != "TIMER" or _SESSION["paused"]:
            return {"PASS_THROUGH"}
        try:
            sim.step_frame(context)
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return self._finish(context, f"Error at frame {sim.frame}: {exc}")
        s = context.scene.nedo
        total = sim.frame_end - sim.frame_start
        s.status = f"Frame {sim.frame}/{sim.frame_end}  ·  {s.last_frame_ms:.0f} ms/frame"
        context.window_manager.progress_update(sim.frame)
        if context.area:
            context.area.tag_redraw()
        for area in context.screen.areas:
            if area.type in {"VIEW_3D", "PROPERTIES"}:
                area.tag_redraw()
        if sim.done:
            import time
            secs = time.perf_counter() - sim.t_start
            return self._finish(context, f"Done: {total} frames in {secs:.1f} s ({secs / max(total, 1):.2f} s/frame)")
        return {"RUNNING_MODAL"}

    def _finish(self, context, message):
        wm = context.window_manager
        _remove_timer(context)
        wm.progress_end()
        sim = _SESSION["sim"]
        _SESSION.update(sim=None, paused=False, stop=False)
        context.scene.nedo.status = message
        if sim is not None:
            context.scene.frame_set(sim.frame_start)
        _redraw(context)
        self.report({"INFO"}, message)
        return {"FINISHED"}


class NEDO_OT_pause(bpy.types.Operator):
    bl_idname = "nedo_gpu.pause"
    bl_label = "Pause / Resume"
    bl_description = ("Pause the running simulation (scrub the timeline to inspect simulated frames), "
                      "or resume it from where it stopped")

    @classmethod
    def poll(cls, context):
        return _SESSION["sim"] is not None

    def execute(self, context):
        sim = _SESSION["sim"]
        s = context.scene.nedo
        if _SESSION["paused"]:
            _SESSION["paused"] = False
            _add_timer(context)
            s.status = f"Resumed at frame {sim.frame}"
        else:
            _SESSION["paused"] = True
            _remove_timer(context)  # no CPU spinning while paused
            s.status = f"Paused at frame {sim.frame}/{sim.frame_end}"
        _redraw(context)
        return {"FINISHED"}


class NEDO_OT_stop(bpy.types.Operator):
    bl_idname = "nedo_gpu.stop"
    bl_label = "Stop"
    bl_description = "Stop the simulation; frames simulated so far stay in the cache"

    @classmethod
    def poll(cls, context):
        return _SESSION["sim"] is not None

    def execute(self, context):
        _SESSION["stop"] = True
        _SESSION["paused"] = False
        _add_timer(context)  # wake the simulation loop so it can finish
        return {"FINISHED"}


def is_running():
    return _SESSION["sim"] is not None


def is_paused():
    return _SESSION["paused"]


class NEDO_OT_clear(bpy.types.Operator):
    bl_idname = "nedo_gpu.clear_cache"
    bl_label = "Clear Cache"
    bl_description = "Remove the NeDO cache modifier and files from all cloth objects (the meshes were never modified)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        for obj in context.scene.objects:
            if obj.type == "MESH":
                bridge.remove_cache_modifier(obj)
                bridge.remove_tear(obj)
        context.scene.nedo.status = "Cache cleared"
        return {"FINISHED"}


class NEDO_OT_install_backend(bpy.types.Operator):
    bl_idname = "nedo_gpu.install_backend"
    bl_label = "Install GPU Backend"
    bl_description = "Download NVIDIA Warp (warp-lang 1.18.0, ~135 MB) from PyPI into this add-on's own folder"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        from . import deps
        context.scene.nedo.status = "Installing NVIDIA Warp..."
        ok, log = deps.install_warp()
        print(log)
        if not ok:
            context.scene.nedo.status = "Warp install failed (see System Console)"
            self.report({"ERROR"}, "Warp install failed; see System Console")
            return {"CANCELLED"}
        from .session import warp_status
        ok, msg = warp_status()
        context.scene.nedo.device_name = msg
        context.scene.nedo.status = "GPU backend installed"
        return {"FINISHED"}


class NEDO_OT_bake_shape_keys(bpy.types.Operator):
    bl_idname = "nedo_gpu.bake_shape_keys"
    bl_label = "Bake to Shape Keys"
    bl_description = ("Convert the NeDO cache of selected objects into keyframed shape keys "
                      "(self-contained .blend, no external cache file)")
    bl_options = {"REGISTER", "UNDO"}
    step: bpy.props.IntProperty(name="Every Nth frame", default=1, min=1, max=50)

    def execute(self, context):
        total = 0
        for obj in context.selected_objects:
            if obj.type == "MESH":
                total += bridge.bake_shape_keys(obj, self.step)
        if not total:
            self.report({"WARNING"}, "Select simulated objects that have a NeDO cache")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Baked {total} shape keys")
        return {"FINISHED"}


class NEDO_OT_check_gpu(bpy.types.Operator):
    bl_idname = "nedo_gpu.check_gpu"
    bl_label = "Check GPU"
    bl_description = "Initialize NVIDIA Warp and report the compute device"

    def execute(self, context):
        from .session import warp_status
        ok, msg = warp_status()
        context.scene.nedo.device_name = msg
        self.report({"INFO"} if ok else {"ERROR"}, msg)
        return {"FINISHED"}


def _grid(name, size, cuts, location, collection):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    _move(obj, collection)
    return obj


def _move(obj, collection):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)


def _material(name, color):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    if hasattr(mat, "use_nodes"):
        try:
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (*color, 1.0)
                if "Sheen Weight" in bsdf.inputs:
                    bsdf.inputs["Sheen Weight"].default_value = 0.6
        except Exception:
            pass
    return mat


class NEDO_OT_demo(bpy.types.Operator):
    bl_idname = "nedo_gpu.demo"
    bl_label = "Add Demo Scene"
    bl_description = "Build a ready-to-simulate NeDO test scene"
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(items=[
        ("DRAPE", "Drape on sphere", "Cloth falls on a sphere and the floor"),
        ("LAYERS", "Two layers", "Two cloths stack and slide over each other (cloth-cloth contact)"),
        ("CURTAIN", "Curtain + moving ball", "Pinned curtain pushed by an animated sphere"),
        ("FLAG", "Flag in wind", "Pinned flag with wind"),
        ("TEAR", "Tearing sheet", "Sheet pulled apart by two animated pinned bars"),
        ("SOFT", "Soft bodies", "Jelly cube and squishy ball dropped on a ramp, with cloth"),
        ("STIFF", "Painted stiffness", "Two cloths: uniform vs painted stiff band, plus denim preset"),
    ], default="DRAPE")
    resolution: bpy.props.IntProperty(name="Cloth resolution", default=60, min=8, max=250)

    def execute(self, context):
        scene = context.scene
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        col = bpy.data.collections.new(f"NeDO Demo ({self.kind.title()})")
        scene.collection.children.link(col)
        scene.frame_start, scene.frame_end = 1, 120
        res = self.resolution
        floor = _grid("NeDO Floor", 6.0, 2, (0, 0, 0), col)
        floor.nedo.role = "COLLIDER"
        floor.data.materials.append(_material("NeDO Floor", (0.18, 0.18, 0.2)))
        cloth_mat = _material("NeDO Fabric", (0.75, 0.22, 0.2))
        cloth_mat2 = _material("NeDO Fabric 2", (0.2, 0.4, 0.75))

        if self.kind in ("DRAPE", "LAYERS"):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0, 0, 0.4), segments=48, ring_count=24)
            ball = context.active_object
            ball.name = "NeDO Ball"
            _move(ball, col)
            ball.nedo.role = "COLLIDER"
            bpy.ops.object.shade_smooth()
            cloth = _grid("NeDO Cloth", 1.2, res, (0, 0, 1.0), col)
            cloth.nedo.role = "CLOTH"
            cloth.data.materials.append(cloth_mat)
            if self.kind == "LAYERS":
                top = _grid("NeDO Cloth Top", 0.9, max(8, int(res * 0.75)), (0.08, 0.05, 1.12), col)
                top.rotation_euler.z = math.radians(30)
                top.nedo.role = "CLOTH"
                top.data.materials.append(cloth_mat2)
        elif self.kind == "FLAG":
            bpy.ops.mesh.primitive_cylinder_add(radius=0.02, depth=2.0, location=(-0.62, 0, 1.0))
            pole = context.active_object
            pole.name = "NeDO Pole"
            _move(pole, col)
            flag = _grid("NeDO Flag", 1.2, res, (0, 0, 1.5), col)
            flag.scale.y = 0.6
            flag.rotation_euler.x = math.radians(90)
            bpy.context.view_layer.update()
            bpy.ops.object.select_all(action="DESELECT")
            flag.select_set(True)
            bpy.context.view_layer.objects.active = flag
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            flag.nedo.role = "CLOTH"
            flag.nedo.preset = "SILK"
            flag.data.materials.append(cloth_mat2)
            vg = flag.vertex_groups.new(name="pin")
            vg.add([v.index for v in flag.data.vertices if v.co.x < -0.59], 1.0, "REPLACE")
            flag.nedo.pin_group = "pin"
            scene.nedo.wind_dir = (1.0, 0.3, 0.0)
            scene.nedo.wind_speed = 6.0
        elif self.kind == "TEAR":
            sheet = _grid("NeDO Tear Sheet", 1.0, res, (0, 0, 0.8), col)
            sheet.rotation_euler.x = math.radians(90)
            sheet.nedo.role = "CLOTH"
            sheet.nedo.preset = "SILK"
            sheet.data.materials.append(cloth_mat)
            vg = sheet.vertex_groups.new(name="pin")
            vg.add([v.index for v in sheet.data.vertices if abs(v.co.x) > 0.49], 1.0, "REPLACE")
            sheet.nedo.pin_group = "pin"
            weak = sheet.vertex_groups.new(name="tear_here")
            weak.add([v.index for v in sheet.data.vertices if abs(v.co.x) < 0.05], 1.0, "REPLACE")
            sheet.nedo.tear_group = "tear_here"
            # animate the pins apart by scaling the object along X
            sheet.keyframe_insert("scale", frame=10)
            sheet.scale.x = 2.2
            sheet.keyframe_insert("scale", frame=90)
            scene.nedo.tearing = True
            scene.nedo.tear_threshold = 1.35
        elif self.kind == "SOFT":
            bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0, 0, 0.35))
            ramp = context.active_object
            ramp.name = "NeDO Ramp"
            ramp.rotation_euler.y = math.radians(-20)
            _move(ramp, col)
            ramp.nedo.role = "COLLIDER"
            bpy.ops.mesh.primitive_cube_add(size=0.3, location=(-0.4, 0.25, 1.1))
            cube = context.active_object
            cube.name = "NeDO Jelly Cube"
            cube.rotation_euler = (0.4, 0.3, 0.2)
            _move(cube, col)
            cube.nedo.role = "SOFTBODY"
            cube.nedo.soft_preset = "JELLY"
            cube.data.materials.append(_material("NeDO Jelly", (0.2, 0.75, 0.35)))
            bpy.ops.object.modifier_add(type="SUBSURF")
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.18, location=(-0.3, -0.3, 1.3), segments=32, ring_count=16)
            ball = context.active_object
            ball.name = "NeDO Squishy Ball"
            _move(ball, col)
            ball.nedo.role = "SOFTBODY"
            ball.nedo.soft_preset = "SQUISHY"
            bpy.ops.object.shade_smooth()
            ball.data.materials.append(_material("NeDO Squishy", (0.9, 0.6, 0.15)))
            cloth = _grid("NeDO Cloth", 0.8, res, (0.45, 0, 0.9), col)
            cloth.nedo.role = "CLOTH"
            cloth.nedo.preset = "COTTON"
            cloth.data.materials.append(cloth_mat)
        elif self.kind == "STIFF":
            bpy.ops.mesh.primitive_cylinder_add(radius=0.15, depth=1.0, location=(0, 0, 0.4))
            bar = context.active_object
            bar.name = "NeDO Bar"
            bar.rotation_euler.x = math.radians(90)
            _move(bar, col)
            bar.nedo.role = "COLLIDER"
            bpy.ops.object.shade_smooth()
            for name, y, painted, mat in (("NeDO Uniform", -0.26, False, cloth_mat), ("NeDO Painted", 0.26, True, cloth_mat2)):
                c = _grid(name, 0.45, res, (0, y, 0.75), col)
                c.nedo.role = "CLOTH"
                c.data.materials.append(mat)
                if painted:
                    vg = c.vertex_groups.new(name="stiff_band")
                    vg.add([v.index for v in c.data.vertices if abs(v.co.y) < 0.06], 1.0, "REPLACE")
                    c.nedo.bend_group = "stiff_band"
                    c.nedo.bend_factor = 200.0
                    c.nedo.stiff_group = "stiff_band"
                    c.nedo.stiff_factor = 5.0
        else:  # CURTAIN
            cloth = _grid("NeDO Curtain", 1.4, res, (0, 0, 1.0), col)
            cloth.rotation_euler.x = math.radians(90)
            cloth.location.z = 0.85
            cloth.nedo.role = "CLOTH"
            cloth.data.materials.append(cloth_mat)
            vg = cloth.vertex_groups.new(name="pin")
            top = [v.index for v in cloth.data.vertices if v.co.y > 0.69]
            vg.add(top, 1.0, "REPLACE")
            cloth.nedo.pin_group = "pin"
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.22, location=(0, -1.0, 0.7), segments=40, ring_count=20)
            ball = context.active_object
            ball.name = "NeDO Pusher"
            _move(ball, col)
            ball.nedo.role = "COLLIDER"
            bpy.ops.object.shade_smooth()
            ball.keyframe_insert("location", frame=10)
            ball.location.y = 0.6
            ball.keyframe_insert("location", frame=70)
            ball.location.y = -1.0
            ball.keyframe_insert("location", frame=115)
        for obj in col.objects:
            obj.select_set(False)
            if obj.nedo.role == "CLOTH":
                obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
                obj.data.update()
        scene.frame_set(1)
        scene.nedo.status = "Demo ready: press Simulate"
        return {"FINISHED"}


CLASSES = (NEDO_OT_bake_shape_keys, NEDO_OT_install_backend, NEDO_OT_set_role, NEDO_OT_simulate, NEDO_OT_pause, NEDO_OT_stop, NEDO_OT_clear, NEDO_OT_check_gpu, NEDO_OT_demo)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
