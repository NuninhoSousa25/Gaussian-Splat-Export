# SPDX-License-Identifier: GPL-3.0-or-later
"""Import / export operators, menus and file handlers."""

import os
import time
import traceback

import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import FileHandler, Operator, OperatorFileListElement
from bpy_extras.io_utils import (ExportHelper, ImportHelper, axis_conversion, orientation_helper,
                                 poll_file_object_drop)
from mathutils import Matrix

from . import ply_io, sog_io, splat_data
from .splat_data import SplatData


def _version_string():
    path = os.path.join(os.path.dirname(__file__), "blender_manifest.toml")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("version"):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return ""


GENERATOR = ("Gaussian Splat Export %s (Blender %s)" % (_version_string(), bpy.app.version_string)).strip()

_SH_ITEMS = (
    ("KEEP", "Keep", "Write all the SH bands the splats have"),
    ("0", "0 (base color only)", "No view-dependent color. Smallest file"),
    ("1", "1", "First SH band"),
    ("2", "2", "Two SH bands"),
    ("3", "3 (full)", "All three SH bands"),
)


def _size_text(path):
    try:
        size = os.path.getsize(path)
    except OSError:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return ("%.0f %s" % (size, unit)) if unit == "B" else ("%.1f %s" % (size, unit))
        size /= 1024.0


def _candidate_objects(context, use_selection, collection_name):
    if collection_name:
        coll = bpy.data.collections.get(collection_name)
        if coll is None:
            raise ValueError("Collection '%s' not found" % collection_name)
        objs = list(coll.all_objects)
    elif use_selection:
        objs = list(context.selected_objects)
    else:
        objs = [ob for ob in context.view_layer.objects if ob.visible_get()]
    return [ob for ob in objs if ob.type in {"POINTCLOUD", "MESH"}]


def gather_splats(context, objects, apply_modifiers=True, apply_transform=True, global_matrix=None):
    """Merge the splats of objects into one SplatData, in export space."""
    if global_matrix is None:
        global_matrix = Matrix.Identity(4)
    for ob in objects:
        if ob.mode == "EDIT":
            ob.update_from_editmode()
    depsgraph = context.evaluated_depsgraph_get()
    parts = []
    used = []
    for ob in objects:
        if apply_modifiers:
            ob_eval = ob.evaluated_get(depsgraph)
            found = splat_data.evaluated_splats(ob_eval)
            world = ob_eval.matrix_world
        else:
            found = [splat_data.from_geometry(ob.data)] if splat_data.has_splat_attributes(ob.data) else []
            world = ob.matrix_world
        if not found:
            continue
        matrix = global_matrix @ (world if apply_transform else Matrix.Identity(4))
        m = np.array(matrix, dtype=np.float64)
        parts.extend(s.transformed(m) for s in found)
        used.append(ob)
    return SplatData.concatenate(parts), used


class _ExportSplatBase(ExportHelper):
    use_selection: BoolProperty(
        name="Selected Only",
        description="Export only the selected splat objects. Otherwise all visible ones",
        default=True,
    )
    collection: StringProperty(
        name="Source Collection",
        description="Export the splats of this collection (used by Collection Exporters)",
        default="",
    )
    apply_transform: BoolProperty(
        name="Apply Transform",
        description="Bake each object's location, rotation and scale into the splats. "
                    "Turn off to keep the splats as they are in the object's own space",
        default=True,
    )
    global_scale: FloatProperty(name="Scale", min=0.0001, max=10000.0, soft_min=0.01, soft_max=100.0,
                                default=1.0)
    apply_modifiers: BoolProperty(
        name="Apply Modifiers",
        description="Export the result of modifiers such as Geometry Nodes",
        default=True,
    )
    sh_degree: EnumProperty(
        name="SH Bands",
        description="Spherical harmonics bands to write (view-dependent color, like reflections and sheen). "
                    "Fewer bands make a smaller file",
        items=_SH_ITEMS,
        default="KEEP",
    )

    def _global_matrix(self):
        conv = axis_conversion(to_forward=self.axis_forward, to_up=self.axis_up).to_4x4()
        return conv @ Matrix.Scale(self.global_scale, 4)

    def _collect(self, context):
        objects = _candidate_objects(context, self.use_selection, self.collection)
        splats, used = gather_splats(context, objects, self.apply_modifiers, self.apply_transform,
                                     self._global_matrix())
        if not used or len(splats) == 0:
            if not used:
                where = "in the collection" if self.collection else ("selected" if self.use_selection else "visible")
                raise ValueError("No Gaussian splat objects %s. A splat is a Point Cloud with rotation, "
                                 "scale and radiance:base attributes (as the PLY importer makes it)" % where)
            raise ValueError("The splat objects have no points to export")
        splats, dropped = splats.finite_only()
        if dropped:
            self.report({"WARNING"}, "Skipped %d splat%s with invalid (NaN or infinite) values" % (
                dropped, "" if dropped == 1 else "s"))
            if len(splats) == 0:
                raise ValueError("All splats have invalid values")
        if self.sh_degree != "KEEP":
            splats = splats.with_degree(int(self.sh_degree))
        return splats, used

    def _fail(self, ex, what):
        """Report an export error. Expected errors as they are, anything else with its type and
        the full traceback in the system console."""
        if isinstance(ex, (ValueError, OSError)):
            self.report({"ERROR"}, str(ex))
        else:
            traceback.print_exc()
            self.report({"ERROR"}, "%s export failed: %s: %s (details in the system console)" % (
                what, type(ex).__name__, ex))
        return {"CANCELLED"}

    def draw_common(self, context, first=None, data_extra=None):
        """Include, Transform and Data panels. first(layout) draws format panels above them,
        data_extra(body) adds rows to the Data panel."""
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        if first:
            first(layout)
        header, body = layout.panel("GS_export_include", default_closed=False)
        header.label(text="Include")
        if body:
            if not self.collection:
                body.prop(self, "use_selection")
            else:
                body.label(text="Collection: " + self.collection)
        header, body = layout.panel("GS_export_transform", default_closed=False)
        header.label(text="Transform")
        if body:
            body.prop(self, "apply_transform")
            body.prop(self, "global_scale")
            body.prop(self, "axis_forward")
            body.prop(self, "axis_up")
        header, body = layout.panel("GS_export_data", default_closed=False)
        header.label(text="Data")
        if body:
            body.prop(self, "apply_modifiers")
            if data_extra:
                data_extra(body)


@orientation_helper(axis_forward="Y", axis_up="Z")
class EXPORT_SCENE_OT_gaussian_splat_ply(Operator, _ExportSplatBase):
    """Export Gaussian splats as a standard 3DGS .ply file"""
    bl_idname = "export_scene.gaussian_splat_ply"
    bl_label = "Export Gaussian Splat PLY"
    bl_options = {"PRESET"}

    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply", options={"HIDDEN"})

    use_normals: BoolProperty(
        name="Write Normals",
        description="Add zero nx, ny, nz columns like the original 3DGS training code. "
                    "Only for old tools that need them; adds 12 bytes per splat",
        default=False,
    )

    def draw(self, context):
        def data_extra(body):
            body.prop(self, "sh_degree")
            body.prop(self, "use_normals")
        self.draw_common(context, data_extra=data_extra)

    def execute(self, context):
        t0 = time.perf_counter()
        try:
            splats, used = self._collect(context)
            ply_io.write_ply(self.filepath, splats, normals=self.use_normals, comment="Generated by " + GENERATOR)
        except Exception as ex:
            return self._fail(ex, "PLY")
        self.report({"INFO"}, "Exported %d splats from %d object%s, SH degree %d, %s, %.1f s" % (
            len(splats), len(used), "" if len(used) == 1 else "s", splats.degree,
            _size_text(self.filepath), time.perf_counter() - t0))
        return {"FINISHED"}


@orientation_helper(axis_forward="Y", axis_up="Z")
class EXPORT_SCENE_OT_gaussian_splat_sog(Operator, _ExportSplatBase):
    """Export Gaussian splats as a PlayCanvas SOG file (compressed, for the web)"""
    bl_idname = "export_scene.gaussian_splat_sog"
    bl_label = "Export Gaussian Splat SOG"
    bl_options = {"PRESET"}

    filename_ext = ".sog"
    filter_glob: StringProperty(default="*.sog", options={"HIDDEN"})

    bundle: BoolProperty(
        name="Single File",
        description="Write one .sog file. Otherwise a folder with meta.json and the WebP images",
        default=True,
    )
    iterations: IntProperty(
        name="Iterations",
        description="k-means passes that build the shared SH color palette (as in SuperSplat). "
                    "More is slightly more accurate and slower. Not used with 0 SH bands",
        min=1, max=50, default=10,
    )

    def draw(self, context):
        def first(layout):
            header, body = layout.panel("GS_export_sog", default_closed=False)
            header.label(text="SOG")
            if body:
                body.prop(self, "sh_degree")
                row = body.row()
                row.active = self.sh_degree != "0"
                row.prop(self, "iterations")
                body.prop(self, "bundle")
        self.draw_common(context, first=first)

    def execute(self, context):
        t0 = time.perf_counter()
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            splats, used = self._collect(context)
            out = sog_io.write_sog(self.filepath, splats, bundle=self.bundle, iterations=self.iterations,
                                   generator=GENERATOR,
                                   progress=lambda f: wm.progress_update(int(100 * f)))
        except Exception as ex:
            return self._fail(ex, "SOG")
        finally:
            wm.progress_end()
        self.report({"INFO"}, "Exported %d splats from %d object%s, SH degree %d, %s, %.1f s" % (
            len(splats), len(used), "" if len(used) == 1 else "s", splats.degree,
            _size_text(out) if self.bundle else os.path.dirname(out), time.perf_counter() - t0))
        return {"FINISHED"}


@orientation_helper(axis_forward="Y", axis_up="Z")
class IMPORT_SCENE_OT_gaussian_splat(Operator, ImportHelper):
    """Import Gaussian splats from .sog, SuperSplat .compressed.ply, or .ply with linear opacity (other .ply files use Blender's importer)"""
    bl_idname = "import_scene.gaussian_splat"
    bl_label = "Import Gaussian Splat"
    bl_options = {"REGISTER", "UNDO", "PRESET"}

    filename_ext = ".sog"
    filter_glob: StringProperty(default="*.sog;*.ply;*.json", options={"HIDDEN"})
    files: CollectionProperty(type=OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})
    global_scale: FloatProperty(name="Scale", min=0.0001, max=10000.0, soft_min=0.01, soft_max=100.0,
                                default=1.0)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "global_scale")
        layout.prop(self, "axis_forward")
        layout.prop(self, "axis_up")

    def invoke(self, context, event):
        return self.invoke_popup(context)

    def _paths(self):
        if self.files and self.directory:
            paths = [os.path.join(self.directory, f.name) for f in self.files if f.name]
            if paths:
                return paths
        return [self.filepath]

    def execute(self, context):
        conv = axis_conversion(from_forward=self.axis_forward, from_up=self.axis_up).to_4x4()
        matrix = conv @ Matrix.Scale(self.global_scale, 4)
        imported = []
        for path in self._paths():
            t0 = time.perf_counter()
            name = os.path.basename(path)
            try:
                if name.lower().endswith(".ply"):
                    if not ply_io.needs_own_reader(path):
                        # A standard splat PLY: Blender 5.3 reads it natively. The axis and scale
                        # go on the object, like for SOG, so the splat data stays as in the file.
                        if bpy.ops.wm.ply_import(filepath=path) != {"FINISHED"}:
                            raise ValueError("Blender's PLY importer failed")
                        for ob in context.selected_objects:
                            ob.matrix_world = matrix @ ob.matrix_world
                            imported.append(ob)
                        continue
                    # .compressed.ply, or an `opacity_linear` PLY that Blender reads as a mesh.
                    notes = []
                    splats = ply_io.read_splats(path, notes)
                    for note in notes:
                        self.report({"WARNING"}, "%s: %s" % (name, note))
                    stem = name[:-4]
                    if stem.lower().endswith(".compressed"):
                        stem = stem[:-11]
                else:
                    notes = []
                    splats = sog_io.read_sog(path, notes)
                    for note in notes:
                        self.report({"WARNING"}, "%s: %s" % (name, note))
                    stem = os.path.splitext(name)[0]
                    if stem.lower() == "meta":
                        stem = os.path.basename(os.path.dirname(os.path.abspath(path))) or stem
            except (ValueError, OSError, KeyError, RuntimeError) as ex:
                self.report({"ERROR"}, "%s: %s" % (name, ex))
                continue
            pc = splat_data.new_pointcloud(stem, splats)
            ob = bpy.data.objects.new(stem, pc)
            ob.matrix_world = matrix
            context.collection.objects.link(ob)
            imported.append(ob)
            print("Gaussian splat import of '%s': %d splats, SH degree %d, %.2f s" % (
                name, len(splats), splats.degree, time.perf_counter() - t0))
        if not imported:
            return {"CANCELLED"}
        context.view_layer.update()
        names = {ob.name for ob in imported}
        for ob in context.view_layer.objects:
            ob.select_set(ob.name in names)
        context.view_layer.objects.active = imported[-1]
        return {"FINISHED"}


class IO_FH_gaussian_splat_sog(FileHandler):
    bl_idname = "IO_FH_gaussian_splat_sog"
    bl_label = "Gaussian Splat (SOG)"
    bl_import_operator = "import_scene.gaussian_splat"
    bl_export_operator = "export_scene.gaussian_splat_sog"
    bl_file_extensions = ".sog"

    @classmethod
    def poll_drop(cls, context):
        return poll_file_object_drop(context)


class IO_FH_gaussian_splat_ply(FileHandler):
    """Export only: lets Collection Exporters write splat PLY files. No poll_drop, so .ply drops
    still go to Blender's own importer."""
    bl_idname = "IO_FH_gaussian_splat_ply"
    bl_label = "Gaussian Splat (PLY)"
    bl_export_operator = "export_scene.gaussian_splat_ply"
    bl_file_extensions = ".ply"


def menu_import(self, context):
    self.layout.operator(IMPORT_SCENE_OT_gaussian_splat.bl_idname, text="Gaussian Splat (.sog, .compressed.ply)")


def menu_export(self, context):
    self.layout.operator(EXPORT_SCENE_OT_gaussian_splat_ply.bl_idname, text="Gaussian Splat (.ply)")
    self.layout.operator(EXPORT_SCENE_OT_gaussian_splat_sog.bl_idname, text="Gaussian Splat (.sog)")


classes = (
    EXPORT_SCENE_OT_gaussian_splat_ply,
    EXPORT_SCENE_OT_gaussian_splat_sog,
    IMPORT_SCENE_OT_gaussian_splat,
    IO_FH_gaussian_splat_sog,
    IO_FH_gaussian_splat_ply,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu_import)
    bpy.types.TOPBAR_MT_file_export.append(menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
