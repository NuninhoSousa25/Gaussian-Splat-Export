"""Smoke test of the installed extension (run with BLENDER_USER_RESOURCES pointing at a temp folder):

blender -b --factory-startup --command extension install-file -r user_default --enable <zip>
blender -b --python tests/test_installed.py -- <synthetic.ply> <out dir> [more .sog files to import]
"""
import os
import sys

import addon_utils
import bpy

ply, out = sys.argv[sys.argv.index("--") + 1:][:2]
mods = [m.__name__ for m in addon_utils.modules() if m.__name__.endswith("gaussian_splat_export")]
print("INSTALLED", mods, [m for m in mods if addon_utils.check(m)[1]])
assert hasattr(bpy.ops.export_scene, "gaussian_splat_ply")
ops_mod = sys.modules[mods[0] + ".operators"]
print("MENUS HOOKED", ops_mod.menu_export in bpy.types.TOPBAR_MT_file_export.draw._draw_funcs,
      ops_mod.menu_import in bpy.types.TOPBAR_MT_file_import.draw._draw_funcs)
print("FILE HANDLERS", [c.bl_idname for c in bpy.types.FileHandler.__subclasses__() if "gaussian" in c.bl_idname])

bpy.ops.wm.ply_import(filepath=ply)
ob = bpy.context.selected_objects[0]
ob.rotation_euler = (0.5, 0, 0)
r1 = bpy.ops.export_scene.gaussian_splat_ply(filepath=os.path.join(out, "installed.ply"))
r2 = bpy.ops.export_scene.gaussian_splat_sog(filepath=os.path.join(out, "installed.sog"))
r3 = bpy.ops.import_scene.gaussian_splat(filepath=os.path.join(out, "installed.sog"))
print("OPS", r1, r2, r3, os.path.getsize(os.path.join(out, "installed.ply")), os.path.getsize(os.path.join(out, "installed.sog")))
mod = sys.modules[mods[0] + ".operators"]
print("GENERATOR", mod.GENERATOR)
bpy.ops.preferences.addon_disable(module=mods[0])
print("DISABLED OK", not hasattr(bpy.types, "EXPORT_SCENE_OT_gaussian_splat_ply"))
bpy.ops.preferences.addon_enable(module=mods[0])
print("RE-ENABLED OK", hasattr(bpy.ops.export_scene, "gaussian_splat_ply"))
extra = sys.argv[sys.argv.index("--") + 1:][2:]
for path in extra:  # e.g. a SOG v3 file
    r = bpy.ops.import_scene.gaussian_splat(filepath=path)
    print("EXTRA SOG", os.path.basename(path), r, len(bpy.context.selected_objects[0].data.points))
