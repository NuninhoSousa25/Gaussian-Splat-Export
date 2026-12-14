"""Headless tests for the Gaussian Splat Export extension, run inside Blender 5.3:

blender -b --factory-startup --disable-autoexec --python tests/test_blender.py -- <out_dir> [real]

Writes test files to out_dir. With 'real', also runs the checks on real splat files from other tools
(set GSE_REAL_DIR and GSE_BIG_PLYS, see section 7).
"""
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import gaussian_splat_export as gse  # noqa: E402
from gaussian_splat_export import ply_io, sog_io, splat_data, splat_math  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
OUT = args[0]
REAL = "real" in args
os.makedirs(OUT, exist_ok=True)
gse.register()

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))


# ---------------------------------------------------------------------------------------------
# helpers

def synthetic(n, degree, seed=0):
    rng = np.random.default_rng(seed)
    k = splat_math.SH_COEFFS[degree]
    return {
        "xyz": rng.normal(size=(n, 3)) * 3.0,
        "dc": rng.normal(size=(n, 3)) * 0.8,
        "rest": rng.normal(size=(n, 3 * k)) * 0.15,
        "opacity": rng.normal(size=(n, 1)) * 2.0,
        "scale": rng.normal(size=(n, 3)) * 0.8 - 4.5,
        "rot": rng.normal(size=(n, 4)),
    }


def write_raw_ply(path, d, shuffle_props=False):
    n = len(d["xyz"])
    k3 = d["rest"].shape[1]
    cols = [("x", d["xyz"][:, 0]), ("y", d["xyz"][:, 1]), ("z", d["xyz"][:, 2])]
    cols += [("f_dc_%d" % i, d["dc"][:, i]) for i in range(3)]
    cols += [("f_rest_%d" % i, d["rest"][:, i]) for i in range(k3)]
    cols += [("opacity", d["opacity"][:, 0])]
    cols += [("scale_%d" % i, d["scale"][:, i]) for i in range(3)]
    cols += [("rot_%d" % i, d["rot"][:, i]) for i in range(4)]
    if shuffle_props:
        cols = cols[::-1]
    data = np.stack([c for _, c in cols], axis=1).astype("<f4")
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n).encode())
        f.write("".join("property float %s\n" % name for name, _ in cols).encode())
        f.write(b"end_header\n")
        f.write(data.tobytes())


def raw_columns(path):
    v = ply_io.read_ply(path)["vertex"]
    return {name: v[name].astype(np.float64) for name in v.dtype.names}


def native_import(path):
    bpy.ops.wm.ply_import(filepath=path)
    return bpy.context.selected_objects[0]


def select_only(*obs):
    for ob in bpy.context.view_layer.objects:
        ob.select_set(ob in obs)
    bpy.context.view_layer.objects.active = obs[0]


def splats_of(ob):
    return splat_data.from_geometry(ob.data)


def covariance(rot, scale):
    r = splat_math.quat_to_mat(splat_math.quat_normalize(rot.astype(np.float64)))
    m = r * scale.astype(np.float64)[:, None, :]
    return m @ m.transpose(0, 2, 1)


def sh_color(sh, d):
    """Sum of the higher SH bands for directions d (n, 3) per splat. sh (n, k, 3)."""
    out = np.zeros((len(d), 3))
    for band, sl in ((1, slice(0, 3)), (2, slice(3, 8)), (3, slice(8, 15))):
        if sl.start >= sh.shape[1]:
            break
        y = splat_math.sh_basis(d, band)  # (n, 2l+1)
        out += np.einsum("nm,nmc->nc", y, sh[:, sl, :].astype(np.float64))
    return out


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    gse.unregister()
    gse.register()


# ---------------------------------------------------------------------------------------------
# 1. Identity round trip: file -> Blender's PLY import -> our PLY export == file

for degree in (3, 2, 1, 0):
    reset()
    d = synthetic(5000, degree, seed=degree)
    src = os.path.join(OUT, "synthetic_d%d.ply" % degree)
    write_raw_ply(src, d, shuffle_props=(degree == 2))
    ob = native_import(src)
    select_only(ob)
    dst = os.path.join(OUT, "roundtrip_d%d.ply" % degree)
    r = bpy.ops.export_scene.gaussian_splat_ply(filepath=dst, use_selection=True)
    c = raw_columns(dst)
    xyz = np.stack([c["x"], c["y"], c["z"]], 1)
    dc = np.stack([c["f_dc_%d" % i] for i in range(3)], 1)
    k3 = d["rest"].shape[1]
    rest = np.stack([c["f_rest_%d" % i] for i in range(k3)], 1) if k3 else np.zeros((5000, 0))
    sc = np.stack([c["scale_%d" % i] for i in range(3)], 1)
    rot = np.stack([c["rot_%d" % i] for i in range(4)], 1)
    rot_ref = d["rot"] / np.linalg.norm(d["rot"], axis=1, keepdims=True)
    rot_err = np.abs(np.abs(np.sum(rot * rot_ref, 1)) - 1).max()
    ok = (r == {"FINISHED"} and np.array_equal(xyz.astype(np.float32), d["xyz"].astype(np.float32))
          and np.array_equal(dc.astype(np.float32), d["dc"].astype(np.float32))
          and np.array_equal(rest.astype(np.float32), d["rest"].astype(np.float32))
          and np.abs(c["opacity"] - d["opacity"][:, 0]).max() < 2e-4
          and np.abs(sc - d["scale"]).max() < 2e-5 and rot_err < 1e-6
          and "nx" not in c and len(c["x"]) == 5000)
    check("identity round trip, SH degree %d" % degree, ok,
          "opacity err %.1e, log-scale err %.1e, rot err %.1e" % (
              np.abs(c["opacity"] - d["opacity"][:, 0]).max(), np.abs(sc - d["scale"]).max(), rot_err))
    # The exported file also re-imports in Blender to the same attributes.
    ob2 = native_import(dst)
    a, b = splats_of(ob), splats_of(ob2)
    check("re-import of export matches, SH degree %d" % degree,
          np.array_equal(a.position, b.position) and np.allclose(a.base, b.base, atol=1e-6)
          and np.array_equal(a.sh, b.sh) and np.allclose(a.scale, b.scale, rtol=1e-5)
          and np.allclose(np.abs(np.sum(a.rotation * b.rotation, 1)), 1, atol=1e-6))
    # No normals: the export is exactly as big as the source file (same properties, 4 bytes each).
    hdr = len(b"comment Generated by %s\n" % gse.operators.GENERATOR.encode())
    check("export size equals source size, SH degree %d" % degree,
          os.path.getsize(dst) == os.path.getsize(src) + hdr,
          "%d vs %d + %d header" % (os.path.getsize(dst), os.path.getsize(src), hdr))
    select_only(ob)
    dst_n = os.path.join(OUT, "roundtrip_normals_d%d.ply" % degree)
    bpy.ops.export_scene.gaussian_splat_ply(filepath=dst_n, use_selection=True, use_normals=True)
    cn = raw_columns(dst_n)
    check("Write Normals adds zero nx, ny, nz, SH degree %d" % degree,
          all(name in cn and not cn[name].any() for name in ("nx", "ny", "nz"))
          and os.path.getsize(dst_n) == os.path.getsize(dst) + 5000 * 12 + len("property float nx\n") * 3)


# ---------------------------------------------------------------------------------------------
# 2-4. Transforms are baked into positions, splat shapes and SH lighting

def transform_case(label, loc, rot_euler, scale, parent=None):
    reset()
    d = synthetic(4000, 3, seed=7)
    src = os.path.join(OUT, "synthetic_t.ply")
    write_raw_ply(src, d)
    ob = native_import(src)
    before = splats_of(ob)
    ob.location = loc
    ob.rotation_euler = rot_euler
    ob.scale = scale
    if parent is not None:
        empty = bpy.data.objects.new("parent", None)
        bpy.context.collection.objects.link(empty)
        empty.location, empty.rotation_euler, empty.scale = parent
        ob.parent = empty
    bpy.context.view_layer.update()
    m = np.array(ob.matrix_world, dtype=np.float64)
    select_only(ob)
    dst = os.path.join(OUT, "transform_%s.ply" % label.replace(" ", "_"))
    bpy.ops.export_scene.gaussian_splat_ply(filepath=dst, use_selection=True)
    after = ply_io.read_splats(dst)

    a = m[:3, :3]
    pos_exp = before.position.astype(np.float64) @ a.T + m[:3, 3]
    pos_err = np.abs(after.position - pos_exp).max() / np.abs(pos_exp).max()
    cov_exp = a @ covariance(before.rotation, before.scale) @ a.T
    cov_got = covariance(after.rotation, after.scale)
    cov_err = np.abs(cov_got - cov_exp).max() / np.abs(cov_exp).max()
    w, _, vt = np.linalg.svd(a)
    u = w @ vt
    rng = np.random.default_rng(3)
    dirs = rng.normal(size=(len(before), 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    col_new = sh_color(after.sh, dirs)
    col_old = sh_color(before.sh, dirs @ u)  # old color seen from u^T d
    sh_err = np.abs(col_new - col_old).max() / np.abs(col_old).max()
    base_ok = np.allclose(after.base, before.base, atol=2e-6)
    check("transform %s" % label, pos_err < 1e-6 and cov_err < 1e-4 and sh_err < 1e-5 and base_ok,
          "pos %.1e, covariance %.1e, SH color %.1e" % (pos_err, cov_err, sh_err))


transform_case("rotate+move+uniform scale", (1.5, -2.0, 0.3), (0.3, -1.2, 2.0), (1.7, 1.7, 1.7))
transform_case("mirror", (0, 0, 0), (0.5, 0.1, -0.7), (-1.3, 1.3, 1.3))
transform_case("non-uniform scale", (0.2, 0, 1), (0.9, 0.4, -0.2), (2.0, 0.5, 1.0))
transform_case("parented", (1, 2, 3), (0.1, 0.2, 0.3), (1, 1, 1), parent=((0, 0, 5), (1.5708, 0, 0), (2, 2, 2)))

# Axis conversion on export: forward -Z / up Y is a rotation, handled like any transform.
reset()
d = synthetic(2000, 3, seed=9)
src = os.path.join(OUT, "synthetic_axis.ply")
write_raw_ply(src, d)
bpy.ops.import_scene.gaussian_splat(filepath=src, axis_forward="-Z", axis_up="Y")
ob = bpy.context.selected_objects[0]
bpy.ops.wm.ply_import(filepath=src, forward_axis="NEGATIVE_Z", up_axis="Y")
nat = bpy.context.selected_objects[0]
check("import axis matrix matches Blender's PLY importer",
      np.allclose(np.array(ob.matrix_world), np.array(nat.matrix_world), atol=1e-6))
select_only(ob)
dst = os.path.join(OUT, "axis_back.ply")
bpy.ops.export_scene.gaussian_splat_ply(filepath=dst, use_selection=True, axis_forward="-Z", axis_up="Y")
back = ply_io.read_splats(dst)
orig = ply_io.read_splats(src)
check("import with -Z/Y axes then export with -Z/Y gives the original file",
      np.abs(back.position - orig.position).max() < 1e-5 and np.abs(back.sh - orig.sh).max() < 1e-5
      and np.allclose(np.abs(np.sum(back.rotation * orig.rotation, 1)), 1, atol=1e-5))

# apply_transform off keeps the file space
select_only(ob)
ob.rotation_euler = (0.4, 0.5, 0.6)
dst = os.path.join(OUT, "no_transform.ply")
bpy.ops.export_scene.gaussian_splat_ply(filepath=dst, use_selection=True, apply_transform=False)
check("Apply Object Transform off keeps the splats as stored",
      np.abs(ply_io.read_splats(dst).position - orig.position).max() < 1e-6)


# ---------------------------------------------------------------------------------------------
# 5. Deleting splats: Geometry Nodes and Edit Mode; merging objects; SH degree option

reset()
d = synthetic(6000, 3, seed=11)
src = os.path.join(OUT, "synthetic_del.ply")
write_raw_ply(src, d)
ob = native_import(src)
tree = bpy.data.node_groups.new("crop", "GeometryNodeTree")
tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
gin = tree.nodes.new("NodeGroupInput")
gout = tree.nodes.new("NodeGroupOutput")
pos = tree.nodes.new("GeometryNodeInputPosition")
sep = tree.nodes.new("ShaderNodeSeparateXYZ")
cmp_ = tree.nodes.new("FunctionNodeCompare")
cmp_.data_type = "FLOAT"
cmp_.operation = "GREATER_THAN"
cmp_.inputs["B"].default_value = 0.0
dele = tree.nodes.new("GeometryNodeDeleteGeometry")
dele.domain = "POINT"
tree.links.new(pos.outputs[0], sep.inputs[0])
tree.links.new(sep.outputs["X"], cmp_.inputs["A"])
tree.links.new(gin.outputs[0], dele.inputs["Geometry"])
tree.links.new(cmp_.outputs[0], dele.inputs["Selection"])
tree.links.new(dele.outputs[0], gout.inputs[0])
mod = ob.modifiers.new("crop", "NODES")
mod.node_group = tree
select_only(ob)
dst = os.path.join(OUT, "gn_crop.ply")
bpy.ops.export_scene.gaussian_splat_ply(filepath=dst, use_selection=True)
got = ply_io.read_splats(dst)
keep = d["xyz"][:, 0].astype(np.float32) <= 0
check("Geometry Nodes delete is exported", len(got) == keep.sum()
      and np.array_equal(got.position, d["xyz"][keep].astype(np.float32)), "%d of 6000 kept" % len(got))
dst2 = os.path.join(OUT, "gn_off.ply")
bpy.ops.export_scene.gaussian_splat_ply(filepath=dst2, use_selection=True, apply_modifiers=False)
check("Apply Modifiers off exports the original points", len(ply_io.read_splats(dst2)) == 6000)
ob.modifiers.remove(mod)

edit_ok = None
try:
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.pointcloud.select_all(action="DESELECT")
    selection = ob.data.attributes.get(".selection") or ob.data.attributes.new(".selection", "BOOLEAN", "POINT")
    sel = (d["xyz"][:, 1] > 1.0)
    selection.data.foreach_set("value", sel)
    ob.data.update_tag()
    bpy.ops.pointcloud.delete()
    dst = os.path.join(OUT, "edit_delete.ply")
    bpy.ops.export_scene.gaussian_splat_ply(filepath=dst, use_selection=True)  # still in Edit Mode
    bpy.ops.object.mode_set(mode="OBJECT")
    edit_ok = len(ply_io.read_splats(dst)) == int((~sel).sum())
    check("Edit Mode delete is exported (exported while still in Edit Mode)", edit_ok,
          "%d of 6000 kept" % len(ply_io.read_splats(dst)))
except RuntimeError as ex:
    print("SKIP  Edit Mode delete (needs a UI context here): %s" % ex)

# Merge two objects with different SH degrees, and the SH degree option.
d1 = synthetic(1000, 1, seed=21)
p1 = os.path.join(OUT, "merge_a.ply")
write_raw_ply(p1, d1)
ob_a = native_import(p1)
ob_b = native_import(src)
select_only(ob_a, ob_b)
dst = os.path.join(OUT, "merged.ply")
bpy.ops.export_scene.gaussian_splat_ply(filepath=dst, use_selection=True)
merged = ply_io.read_splats(dst)
check("two objects merge into one file (SH padded to degree 3)",
      len(merged) == 1000 + len(splats_of(ob_b)) and merged.degree == 3)
dst = os.path.join(OUT, "merged_d0.ply")
bpy.ops.export_scene.gaussian_splat_ply(filepath=dst, use_selection=True, sh_degree="0")
c = raw_columns(dst)
check("SH Degree 0 writes no f_rest", not any(k.startswith("f_rest") for k in c))
select_only(ob_a)
ob_a.select_set(False)
r = None
try:
    r = bpy.ops.export_scene.gaussian_splat_ply(filepath=os.path.join(OUT, "none.ply"), use_selection=True)
except RuntimeError as ex:
    r = str(ex)
check("nothing selected gives a clear error", isinstance(r, str) and "No Gaussian splat objects" in r)

# Collection exporter path
coll = bpy.data.collections.new("splats")
bpy.context.scene.collection.children.link(coll)
coll.objects.link(ob_a)
dst = os.path.join(OUT, "collection.ply")
bpy.ops.export_scene.gaussian_splat_ply(filepath=dst, collection="splats")
check("collection export", len(ply_io.read_splats(dst)) == 1000)


# ---------------------------------------------------------------------------------------------
# 6. SOG: export, import, and compare

def compare(a, b, label, perm=None):
    """Error stats of b against reference a (same order unless perm maps b->a)."""
    if perm is not None:
        a = splat_data.SplatData(a.position[perm], a.rotation[perm], a.scale[perm], a.base[perm], a.sh[perm])
    ext = np.abs(a.position).max()
    pos = np.abs(a.position - b.position).max(axis=1)
    dot = np.abs(np.sum(splat_math.quat_normalize(a.rotation.astype(np.float64))
                        * splat_math.quat_normalize(b.rotation.astype(np.float64)), 1))
    ang = np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))
    srel = np.abs(np.log(b.scale / a.scale))
    dc = np.abs(a.base[:, :3] - b.base[:, :3]) * splat_math.SH_C0
    op = np.abs(a.base[:, 3] - b.base[:, 3])
    shr = np.sqrt(np.mean((a.sh - b.sh) ** 2)) if a.sh.shape[1] and b.sh.shape[1] else 0.0
    stats = {
        "pos_p99": np.percentile(pos, 99) / ext, "rot_p99_deg": np.percentile(ang, 99),
        "scale_p99": np.percentile(srel, 99), "color_p99": np.percentile(dc, 99),
        "opacity_max": op.max(), "opacity_p999": np.percentile(op, 99.9), "sh_rms": shr,
    }
    print("   %-34s pos %.1e  rot %.2f deg  scale %.3f  color %.4f  opacity p99.9 %.4f  SH rms %.4f" % (
        label, stats["pos_p99"], stats["rot_p99_deg"], stats["scale_p99"], stats["color_p99"],
        stats["opacity_p999"], stats["sh_rms"]))
    return stats


reset()
d = synthetic(20000, 3, seed=31)
src = os.path.join(OUT, "synthetic_sog.ply")
write_raw_ply(src, d)
ob = native_import(src)
ref = splats_of(ob)
select_only(ob)
t = time.perf_counter()
sog = os.path.join(OUT, "synthetic.sog")
r = bpy.ops.export_scene.gaussian_splat_sog(filepath=sog, use_selection=True)
print("   SOG export of 20000 splats: %.2f s, %d bytes" % (time.perf_counter() - t, os.path.getsize(sog)))
bpy.ops.import_scene.gaussian_splat(filepath=sog)
ob_sog = bpy.context.selected_objects[0]
back = splats_of(ob_sog)
# SOG reorders splats (Morton order): match by position.
from mathutils.kdtree import KDTree  # noqa: E402


def match(ref_pos, pos):
    tree = KDTree(len(ref_pos))
    for i, p in enumerate(ref_pos):
        tree.insert(p, i)
    tree.balance()
    return np.array([tree.find(p)[1] for p in pos])


perm = match(ref.position, back.position)
s = compare(ref, back, "ours: synthetic 20k, SH 3", perm)
check("SOG round trip, synthetic", r == {"FINISHED"} and len(back) == 20000
      and len(np.unique(perm)) == 20000 and s["pos_p99"] < 1e-4 and s["rot_p99_deg"] < 1.0
      and s["scale_p99"] < 0.05 and s["color_p99"] < 0.01 and s["opacity_max"] <= 0.5 / 255 + 1e-6)

nat_names = {(a.name, a.data_type, a.domain) for a in ob.data.attributes}
our_names = {(a.name, a.data_type, a.domain) for a in ob_sog.data.attributes}
check("imported SOG object looks like a native splat import",
      ob_sog.type == "POINTCLOUD" and ob_sog.data.type == "GAUSSIAN_SPLAT" and nat_names == our_names,
      str(sorted(nat_names ^ our_names)))

folder_path = os.path.join(OUT, "synthetic_folder.sog")
bpy.ops.export_scene.gaussian_splat_sog(filepath=folder_path, use_selection=True, bundle=False)
meta_path = os.path.join(OUT, "synthetic_folder", "meta.json")
bpy.ops.import_scene.gaussian_splat(filepath=meta_path)
back2 = splats_of(bpy.context.selected_objects[0])
check("SOG folder export + meta.json import", os.path.exists(meta_path) and len(back2) == 20000
      and np.allclose(np.sort(back2.position[:, 0]), np.sort(back.position[:, 0])))

# SH degree 0 SOG (no shN) and a tiny one
reset()
d = synthetic(37, 0, seed=41)
src = os.path.join(OUT, "tiny.ply")
write_raw_ply(src, d)
ob = native_import(src)
select_only(ob)
sog = os.path.join(OUT, "tiny.sog")
bpy.ops.export_scene.gaussian_splat_sog(filepath=sog, use_selection=True)
bpy.ops.import_scene.gaussian_splat(filepath=sog)
check("tiny SOG without SH", len(splats_of(bpy.context.selected_objects[0])) == 37)
# Drag and drop passes directory + files (several files at once possible), not filepath.
before = set(bpy.data.objects.keys())
r = bpy.ops.import_scene.gaussian_splat(directory=OUT, files=[{"name": "synthetic.sog"}, {"name": "tiny.sog"}])
new = [bpy.data.objects[n] for n in set(bpy.data.objects.keys()) - before]
check("drop-style import of two .sog files", r == {"FINISHED"}
      and sorted(len(splats_of(ob)) for ob in new) == [37, 20000]
      and all(ob.select_get() for ob in new))
check("Blender writes lossless WebP",
      all(sog_io.webp_kind(os.path.join(OUT, "synthetic_folder", f)) == "lossless"
          for f in os.listdir(os.path.join(OUT, "synthetic_folder")) if f.endswith(".webp")))

# Splats with NaN values (e.g. from node edits) are skipped, and meta.json stays valid JSON.
reset()
d = synthetic(500, 1, seed=51)
d["xyz"][7] = np.nan
d["dc"][9, 1] = np.inf
src = os.path.join(OUT, "nan.ply")
write_raw_ply(src, d)
ob = native_import(src)
select_only(ob)
sog = os.path.join(OUT, "nan.sog")
r_sog = bpy.ops.export_scene.gaussian_splat_sog(filepath=sog, use_selection=True)
import json  # noqa: E402
import zipfile  # noqa: E402
with zipfile.ZipFile(sog) as z:
    meta_ok = json.loads(z.read("meta.json"), parse_constant=lambda c: 1 / 0)["count"] == 498
r_ply = bpy.ops.export_scene.gaussian_splat_ply(filepath=os.path.join(OUT, "nan_out.ply"), use_selection=True)
check("NaN / inf splats are skipped", r_sog == {"FINISHED"} and meta_ok and r_ply == {"FINISHED"}
      and len(ply_io.read_splats(os.path.join(OUT, "nan_out.ply"))) == 498)


# ---------------------------------------------------------------------------------------------
# 6b. SOG version 3 (splat-transform 3.11+, SuperSplat 3.8+)

# Rotation exp map: identity is exact, and 200k random rotations stay within the 1.2 deg max
# splat-transform measured (their 2M-sample max is 1.20 deg).
rng = np.random.default_rng(61)
qs = rng.normal(size=(200000, 4))
qs /= np.linalg.norm(qs, axis=1, keepdims=True)
qs[0] = (1, 0, 0, 0)
qs[1] = (-1, 0, 0, 0)
qb = sog_io.quat_to_expmap_bytes(qs)
qd = sog_io.expmap_bytes_to_quat(qb)
ang = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(qs * qd, 1)), 0, 1)))
check("v3 rotation exp map: identity exact, max error < 1.25 deg",
      tuple(qb[0]) == (128, 128, 128) and tuple(qb[1]) == (128, 128, 128)
      and np.allclose(qd[0], (1, 0, 0, 0)) and ang.max() < 1.25, "max %.3f deg, rms %.3f" % (
          ang.max(), np.sqrt(np.mean(ang ** 2))))
ob_ = sog_io.opacity_to_byte_v3(np.array([0.0, -1.0, 1.0, 1e-6, 0.25, 2.0]))
check("v3 opacity byte: 0 -> 0, 1 -> 204, (b/204)^2",
      list(ob_) == [0, 0, 204, 0, 102, 255] and sog_io.byte_to_opacity_v3(204) == 1.0
      and abs(sog_io.byte_to_opacity_v3(255) - 1.5625) < 1e-12)

# Operator round trip with Version 3, on the same synthetic scene as the v2 test.
reset()
d = synthetic(20000, 3, seed=31)
src = os.path.join(OUT, "synthetic_sog.ply")
write_raw_ply(src, d)
ob = native_import(src)
ref = splats_of(ob)
select_only(ob)
sog3 = os.path.join(OUT, "synthetic_v3.sog")
# The add-on writes v2; its v3 encoder makes the v3 test file (export space = PLY space here).
sog_io.write_sog(sog3, ref, version=3)
with zipfile.ZipFile(sog3) as z:
    meta3 = json.loads(z.read("meta.json"))
r_imp = bpy.ops.import_scene.gaussian_splat(filepath=sog3)
back3 = splats_of(bpy.context.selected_objects[0])
perm3 = match(ref.position, back3.position)
s3 = compare(ref, back3, "v3 file: synthetic 20k, SH 3", perm3)
a_ref = ref.base[perm3, 3].astype(np.float64)
op_ok = np.all(np.abs(a_ref - back3.base[:, 3]) <= np.sqrt(a_ref) / 204 + 1e-5)
dq = np.abs(np.sum(splat_math.quat_normalize(ref.rotation[perm3].astype(np.float64))
                   * splat_math.quat_normalize(back3.rotation.astype(np.float64)), 1))
rot_max = np.degrees(2 * np.arccos(np.clip(dq, 0, 1))).max()
check("SOG v3 import, synthetic", r_imp == {"FINISHED"} and meta3["version"] == 3
      and "opacity" not in meta3 and len(back3) == 20000 and len(np.unique(perm3)) == 20000
      and s3["pos_p99"] < 1e-4 and rot_max < 1.25 and s3["scale_p99"] < 0.05
      and s3["color_p99"] < 0.01 and op_ok, "rot max %.2f deg" % rot_max)
check("SOG export writes version 2", meta_ok and json.loads(zipfile.ZipFile(sog).read("meta.json"))["version"] == 2)


def fake_sog(version, n, bands, labels, count, opacity_bytes, extra=None):
    """A v2/v3 meta plus in-memory images, for decoder edge cases without WebP files."""
    w, h = sog_io.texture_size(n)

    def tex(fill=None):
        t = np.zeros((w * h, 4), np.uint8)
        t[:, 3] = 255
        if fill is not None:
            t[:n] = fill
        return t.reshape(h, w, 4)

    k = (0, 3, 8, 15, 24)[bands]
    sh0 = np.zeros((n, 4), np.uint8)
    sh0[:, 3] = opacity_bytes
    quats = np.full((n, 4), 128, np.uint8)
    quats[:, 3] = 255
    lab = np.zeros((n, 4), np.uint8)
    lab[:, 0], lab[:, 1], lab[:, 2], lab[:, 3] = labels & 255, (labels >> 8) & 255, labels >> 16, 255
    rows = -(-count // 64)
    cent = np.zeros((rows, 64 * k, 4), np.uint8)
    # palette entry e, coefficient c, channel j -> codebook index (e + 3 c + j) % 256
    e = np.arange(rows * 64)[:, None, None]
    c = np.arange(k)[None, :, None]
    j = np.arange(3)[None, None, :]
    cent[:, :, :3] = ((e + 3 * c + j) % 256).astype(np.uint8).reshape(rows, 64 * k, 3)
    cent[:, :, 3] = 255
    images = {"means_l.webp": tex(), "means_u.webp": tex(), "scales.webp": tex(), "quats.webp": tex(quats),
              "sh0.webp": tex(sh0), "c.webp": cent, "l.webp": tex(lab)}
    meta = {"version": version, "count": n,
            "means": {"mins": [0, 0, 0], "maxs": [1, 1, 1], "files": ["means_l.webp", "means_u.webp"]},
            "scales": {"codebook": [None] + list(np.linspace(-5, 0, 255)), "files": ["scales.webp"]},
            "quats": {"files": ["quats.webp"]},
            "sh0": {"codebook": list(np.linspace(-1, 1, 256)), "files": ["sh0.webp"]},
            "shN": {"count": count, "bands": bands, "codebook": list(np.linspace(-0.5, 0.5, 256)),
                    "files": ["c.webp", "l.webp"]}}
    meta.update(extra or {})
    return meta, images.__getitem__


labels = np.array([0, 65535, 70000, 70001, 5])
meta_e, load_e = fake_sog(3, 5, 4, labels, 70001, np.array([0, 102, 204, 230, 255]),
                          {"blind": [{"files": ["b.webp"], "fields": [{"name": "depth", "type": "unorm8"}]}],
                           "model": "antialiased", "opacity": {"max": 1.5625}})
notes = []
dec = sog_io.decode(meta_e, load_e, notes)
cbn = np.linspace(-0.5, 0.5, 256)
want = np.zeros((5, 15, 3))
for i, e in enumerate(labels):
    if e < 70001:
        for c in range(15):
            want[i, c] = cbn[(e + 3 * c + np.arange(3)) % 256]
check("v3 decode: 24-bit labels, 4 bands cut to 3, opacity clamped, notes",
      dec.degree == 3 and np.allclose(dec.sh, want) and np.allclose(dec.base[:, 3], [0, 0.25, 1, 1, 1])
      and np.allclose(dec.rotation, (1, 0, 0, 0)) and np.all(np.isfinite(dec.scale)) and dec.scale.min() > 0
      and len(notes) == 5 and any("band 4" in t for t in notes) and any("above 1" in t for t in notes)
      and any("depth" in t for t in notes) and any("palette" in t for t in notes), "; ".join(notes))
meta_e, load_e = fake_sog(2, 3, 1, np.array([0, 1, 2]), 3, np.array([0, 128, 255]))
dec = sog_io.decode(meta_e, load_e)
check("v2 decode via the same path (labels 16-bit, opacity / 255)",
      dec.degree == 1 and np.allclose(dec.base[:, 3], [0, 128 / 255, 1]))
errors = []
for bad in ({"version": 4}, {"version": None}):
    meta_e, load_e = fake_sog(3, 3, 1, np.array([0, 1, 2]), 3, np.array([0, 128, 255]))
    meta_e.update(bad)
    if bad["version"] is None:
        del meta_e["version"]
    try:
        sog_io.decode(meta_e, load_e)
    except ValueError as ex:
        errors.append(str(ex))
check("unknown SOG versions give a clear error", len(errors) == 2 and "versions 2 and 3" in errors[0]
      and "version 1" in errors[1], " | ".join(errors))

# splat-transform 3.11+ PLY with `opacity_linear` (and here a 4th SH band): Blender 5.3.1 imports it
# as a plain mesh, so File > Import > Gaussian Splat reads it itself.
reset()
d = synthetic(300, 3, seed=71)
k4 = np.random.default_rng(72).normal(size=(300, 72)) * 0.1
for c in range(3):  # channel-major f_rest: bands 1-3 of each channel = the degree-3 data
    k4[:, c * 24:c * 24 + 15] = d["rest"][:, c * 15:(c + 1) * 15]
d["rest"] = k4
lin = 1.0 / (1.0 + np.exp(-d["opacity"]))
lin[:5] = 1.3
d["opacity"] = lin
src = os.path.join(OUT, "opacity_linear.ply")
write_raw_ply(src, d)
with open(src, "rb") as f:
    raw = f.read()
head, body = raw.split(b"end_header\n", 1)
with open(src, "wb") as f:
    f.write(head.replace(b"property float opacity\n", b"property float opacity_linear\n") + b"end_header\n" + body)
before = set(bpy.data.objects.keys())
r = bpy.ops.import_scene.gaussian_splat(filepath=src)
new = [bpy.data.objects[n] for n in set(bpy.data.objects.keys()) - before]
got = splats_of(new[0]) if len(new) == 1 else None
want_rest = d["rest"].reshape(300, 3, 24)[:, :, :15].transpose(0, 2, 1)
check("opacity_linear PLY imports as a splat (opacity clamped, band 4 dropped)",
      r == {"FINISHED"} and got is not None and new[0].type == "POINTCLOUD"
      and new[0].data.type == "GAUSSIAN_SPLAT" and got.degree == 3
      and np.allclose(got.base[:, 3], np.minimum(lin[:, 0], 1.0), atol=1e-6)
      and np.allclose(got.sh, want_rest, atol=1e-6) and np.allclose(got.position, d["xyz"], atol=1e-6))


# ---------------------------------------------------------------------------------------------
# 7. Real files made by other tools (only with 'real' and these environment variables set):
#    GSE_REAL_DIR  folder with gd2.ply, gd2_converted.sog, gd2_converted.compressed.ply, girl2.splat.ply,
#                  girl2.splat_converted.sog (splat-transform / SuperSplat outputs of the same scans)
#    GSE_BIG_PLYS  big splat .ply files for the speed checks, separated by os.pathsep (";" on Windows)

M = os.environ.get("GSE_REAL_DIR", "")
if REAL and not os.path.isdir(M):
    check("'real' needs GSE_REAL_DIR set to the folder of real splat files", False, repr(M))
    REAL = False
if REAL:
    for ply_name, sog_name in (("gd2.ply", "gd2_converted.sog"), ("girl2.splat.ply", "girl2.splat_converted.sog")):
        reset()
        t = time.perf_counter()
        ob = native_import(os.path.join(M, ply_name))
        ref = splats_of(ob)
        print("   native import %s: %d splats, %.2f s" % (ply_name, len(ref), time.perf_counter() - t))
        t = time.perf_counter()
        bpy.ops.import_scene.gaussian_splat(filepath=os.path.join(M, sog_name))
        theirs = splats_of(bpy.context.selected_objects[0])
        print("   our import of %s (splat-transform): %.2f s" % (sog_name, time.perf_counter() - t))
        perm = match(ref.position, theirs.position)
        s_theirs = compare(ref, theirs, "splat-transform SOG, read by us", perm)
        check("reading a splat-transform SOG (%s)" % sog_name, len(theirs) == len(ref)
              and s_theirs["pos_p99"] < 1e-4 and s_theirs["rot_p99_deg"] < 1.5 and s_theirs["color_p99"] < 0.02)

        select_only(ob)
        out = os.path.join(OUT, "ours_" + sog_name)
        t = time.perf_counter()
        bpy.ops.export_scene.gaussian_splat_sog(filepath=out, use_selection=True)
        print("   our SOG export: %.2f s, %.1f MB (theirs %.1f MB)" % (
            time.perf_counter() - t, os.path.getsize(out) / 2**20, os.path.getsize(os.path.join(M, sog_name)) / 2**20))
        bpy.ops.import_scene.gaussian_splat(filepath=out)
        ours = splats_of(bpy.context.selected_objects[0])
        perm = match(ref.position, ours.position)
        s_ours = compare(ref, ours, "our SOG, read by us", perm)
        check("our SOG quality is close to splat-transform's (%s)" % ply_name,
              s_ours["pos_p99"] <= 2 * s_theirs["pos_p99"] + 1e-6 and s_ours["color_p99"] <= 1.5 * s_theirs["color_p99"]
              and s_ours["sh_rms"] <= 1.25 * s_theirs["sh_rms"] and s_ours["rot_p99_deg"] <= 1.5 * s_theirs["rot_p99_deg"])

    reset()
    ob = native_import(os.path.join(M, "gd2.ply"))
    ref = splats_of(ob)
    t = time.perf_counter()
    bpy.ops.import_scene.gaussian_splat(filepath=os.path.join(M, "gd2_converted.compressed.ply"))
    comp = splats_of(bpy.context.selected_objects[0])
    print("   compressed.ply import: %d splats, %.2f s" % (len(comp), time.perf_counter() - t))
    if len(comp) == len(ref):
        perm = match(ref.position, comp.position)
        s = compare(ref, comp, "compressed.ply, read by us", perm)
        check("reading SuperSplat .compressed.ply", s["pos_p99"] < 1e-3 and s["color_p99"] < 0.02
              and s["rot_p99_deg"] < 1.5 and s["opacity_p999"] < 0.01)
    else:
        check("reading SuperSplat .compressed.ply", len(comp) > 0 and np.isfinite(comp.position).all(),
              "%d splats (source has %d)" % (len(comp), len(ref)))

    # Speed on bigger scenes
    for name in [p for p in os.environ.get("GSE_BIG_PLYS", "").split(os.pathsep) if p]:
        reset()
        t = time.perf_counter()
        ob = native_import(name)
        n = len(ob.data.attributes["position"].data)
        print("   %s: %d splats, SH %d, import %.1f s" % (os.path.basename(name), n, splats_of(ob).degree,
                                                         time.perf_counter() - t))
        ob.rotation_euler = (1.0, 0.2, 0.3)
        select_only(ob)
        t = time.perf_counter()
        bpy.ops.export_scene.gaussian_splat_ply(filepath=os.path.join(OUT, "big.ply"), use_selection=True)
        t_ply = time.perf_counter() - t
        t = time.perf_counter()
        bpy.ops.export_scene.gaussian_splat_sog(filepath=os.path.join(OUT, "big.sog"), use_selection=True)
        t_sog = time.perf_counter() - t
        print("   rotated export: PLY %.1f s, SOG %.1f s (%.1f MB)" % (t_ply, t_sog, os.path.getsize(os.path.join(OUT, "big.sog")) / 2**20))
        check("big export %s" % os.path.basename(name), len(ply_io.read_splats(os.path.join(OUT, "big.ply"))) == n)

failed = [n for n, ok in results if not ok]
print("\n%d passed, %d failed" % (len(results) - len(failed), len(failed)))
for n in failed:
    print("FAILED:", n)
