"""Reload Scripts check of the installed extension (run with BLENDER_USER_RESOURCES pointing at a temp
folder where the zip is installed and enabled, see CLAUDE.md):

blender -b --python tests/test_reload.py -- <synthetic.ply> <out dir>

Runs what Blender's Reload Scripts runs (bpy.utils.load_scripts(reload_scripts=True)) twice and checks that
every module of the add-on was reloaded, the operators were registered again, and export / import work.
"""
import os
import sys

import addon_utils
import bpy

ply, out = sys.argv[sys.argv.index("--") + 1:][:2]
pkg = [m.__name__ for m in addon_utils.modules() if m.__name__.endswith("gaussian_splat_export")][0]
names = ("splat_math", "splat_data", "ply_io", "quantize", "sog_io", "operators")
ok = True


def snapshot():
    # A function from each module: reloading re-runs the module, which makes new function objects.
    picks = {"splat_math": "quat_normalize", "splat_data": "from_geometry", "ply_io": "read_splats",
             "quantize": "kmeans", "sog_io": "encode", "operators": "gather_splats"}
    return {n: getattr(sys.modules[pkg + "." + n], picks[n]) for n in names}


bpy.ops.wm.ply_import(filepath=ply)
splat_name = bpy.context.selected_objects[0].name
for round_ in (1, 2):
    before = snapshot()
    op_before = bpy.types.EXPORT_SCENE_OT_gaussian_splat_sog
    # What Reload Scripts runs. bpy.ops.script.reload() only flags a reload in background mode.
    bpy.utils.load_scripts(reload_scripts=True)
    r = {"FINISHED"}
    after = snapshot()
    reloaded = [n for n in names if after[n] is not before[n]]
    op_after = getattr(bpy.types, "EXPORT_SCENE_OT_gaussian_splat_sog", None)
    # After a reload, the package's names must point at the reloaded modules (what the pattern is for).
    pkg_mod = sys.modules[pkg]
    bound = all(getattr(pkg_mod, n) is sys.modules[pkg + "." + n] for n in names)
    obj = bpy.data.objects[splat_name]
    for o in bpy.context.view_layer.objects:
        o.select_set(o == obj)
    sog = os.path.join(out, "reload_%d.sog" % round_)
    r_exp = bpy.ops.export_scene.gaussian_splat_sog(filepath=sog)
    r_imp = bpy.ops.import_scene.gaussian_splat(filepath=sog)
    r_ply = bpy.ops.export_scene.gaussian_splat_ply(filepath=os.path.join(out, "reload_%d.ply" % round_))
    good = (r == {"FINISHED"} and len(reloaded) == len(names) and bound and op_after is not None
            and op_after is not op_before and r_exp == r_imp == r_ply == {"FINISHED"})
    ok = ok and good
    print("RELOAD %d %s: reloaded %s, names bound %s, operator re-registered %s, export/import %s %s %s" % (
        round_, "PASS" if good else "FAIL", reloaded, bound, op_after is not op_before, r_exp, r_imp, r_ply))
print("RELOAD TEST", "PASS" if ok else "FAIL")
