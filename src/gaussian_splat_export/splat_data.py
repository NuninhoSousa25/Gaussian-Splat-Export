# SPDX-License-Identifier: GPL-3.0-or-later
"""Splat arrays, and moving them in and out of Blender's native Gaussian splat point clouds.

Blender 5.3 stores a splat as a Point Cloud (type 'GAUSSIAN_SPLAT') with these point attributes:
    position        FLOAT_VECTOR  location
    rotation        QUATERNION    (w, x, y, z)
    scale           FLOAT_VECTOR  linear size (the PLY file stores log size)
    radiance:base   FLOAT4        SH DC r, g, b and linear opacity (the PLY file stores logit opacity)
    radiance:sh_N   FLOAT_VECTOR  higher SH coefficient N for r, g, b (N = 0..2, 0..7 or 0..14)
"""

import numpy as np

from . import splat_math

REQUIRED = ("position", "rotation", "scale", "radiance:base")
_WIDTH = {"FLOAT": 1, "FLOAT2": 2, "FLOAT_VECTOR": 3, "FLOAT4": 4, "QUATERNION": 4,
          "FLOAT_COLOR": 4, "BYTE_COLOR": 4}


class SplatData:
    """Gaussian splats as numpy arrays in Blender's convention (linear scale and opacity)."""

    def __init__(self, position, rotation, scale, base, sh=None):
        n = len(position)
        self.position = np.ascontiguousarray(position, dtype=np.float32).reshape(n, 3)
        self.rotation = np.ascontiguousarray(rotation, dtype=np.float32).reshape(n, 4)
        self.scale = np.ascontiguousarray(scale, dtype=np.float32).reshape(n, 3)
        self.base = np.ascontiguousarray(base, dtype=np.float32).reshape(n, 4)
        if sh is None:
            sh = np.zeros((n, 0, 3), np.float32)
        sh = np.asarray(sh, dtype=np.float32)
        if sh.ndim != 3:
            sh = sh.reshape(n, sh.size // (3 * n) if n else 0, 3)
        self.sh = np.ascontiguousarray(sh)
        splat_math.sh_degree_from_coeffs(self.sh.shape[1])

    def __len__(self):
        return len(self.position)

    @property
    def degree(self):
        return splat_math.sh_degree_from_coeffs(self.sh.shape[1])

    def with_degree(self, degree):
        """Copy with the SH degree cut down or padded with zeros."""
        k = splat_math.SH_COEFFS[degree]
        cur = self.sh.shape[1]
        if k == cur:
            return self
        if k < cur:
            sh = self.sh[:, :k]
        else:
            sh = np.zeros((len(self), k, 3), np.float32)
            sh[:, :cur] = self.sh
        return SplatData(self.position, self.rotation, self.scale, self.base, sh)

    def finite_only(self):
        """Copy without splats that have NaN or infinite values (e.g. from node edits), and the
        number of splats dropped. NaN would make the SOG meta.json invalid JSON."""
        n = len(self)
        ok = (np.isfinite(self.position).all(axis=1) & np.isfinite(self.rotation).all(axis=1)
              & np.isfinite(self.scale).all(axis=1) & np.isfinite(self.base).all(axis=1))
        if self.sh.shape[1]:
            ok &= np.isfinite(self.sh.reshape(n, -1)).all(axis=1)
        dropped = n - int(np.count_nonzero(ok))
        if not dropped:
            return self, 0
        return SplatData(self.position[ok], self.rotation[ok], self.scale[ok], self.base[ok], self.sh[ok]), dropped

    def transformed(self, matrix):
        pos, rot, scale, sh = splat_math.bake_transform(
            self.position, self.rotation, self.scale, self.sh, matrix)
        return SplatData(pos, rot, scale, self.base, sh)

    @staticmethod
    def concatenate(parts):
        parts = [p for p in parts if len(p)]
        if not parts:
            return SplatData(np.zeros((0, 3)), np.zeros((0, 4)), np.zeros((0, 3)), np.zeros((0, 4)))
        if len(parts) == 1:
            return parts[0]
        degree = max(p.degree for p in parts)
        parts = [p.with_degree(degree) for p in parts]
        return SplatData(
            np.concatenate([p.position for p in parts]),
            np.concatenate([p.rotation for p in parts]),
            np.concatenate([p.scale for p in parts]),
            np.concatenate([p.base for p in parts]),
            np.concatenate([p.sh for p in parts]),
        )


# ---------------------------------------------------------------------------------------------
# Blender side

def _read_attribute(attributes, name, n):
    attr = attributes.get(name)
    if attr is None or attr.domain != "POINT":
        return None
    width = _WIDTH.get(attr.data_type)
    if width is None:
        return None
    arr = np.empty(n * width, np.float32)
    for key in ("vector", "value", "color"):
        try:
            attr.data.foreach_get(key, arr)
            return arr.reshape(n, width)
        except (AttributeError, TypeError, RuntimeError):
            continue
    return None


def has_splat_attributes(geometry):
    attrs = getattr(geometry, "attributes", None)
    return attrs is not None and all(attrs.get(name) is not None for name in REQUIRED)


def _point_count(geometry):
    attr = geometry.attributes.get("position")
    return len(attr.data) if attr is not None else 0


def from_geometry(geometry):
    """Read splats from a PointCloud or Mesh datablock that carries the splat attributes."""
    attrs = geometry.attributes
    n = _point_count(geometry)
    position = _read_attribute(attrs, "position", n)
    rotation = _read_attribute(attrs, "rotation", n)
    scale = _read_attribute(attrs, "scale", n)
    base = _read_attribute(attrs, "radiance:base", n)
    if position is None or rotation is None or scale is None or base is None:
        raise ValueError("'%s' is missing Gaussian splat attributes" % geometry.name)
    if rotation.shape[1] != 4 or scale.shape[1] != 3 or base.shape[1] != 4:
        raise ValueError("'%s' has splat attributes of an unexpected type" % geometry.name)

    rest = []
    while True:
        a = _read_attribute(attrs, "radiance:sh_%d" % len(rest), n)
        if a is None or a.shape[1] != 3:
            break
        rest.append(a)
    # Only complete SH bands are valid.
    k = max(c for c in splat_math.SH_COEFFS if c <= len(rest))
    sh = np.stack(rest[:k], axis=1) if k else np.zeros((n, 0, 3), np.float32)
    return SplatData(position, rotation, scale, base, sh)


def evaluated_splats(obj_eval):
    """SplatData from an evaluated object's point cloud and mesh results (modifiers applied).

    The datablocks of a GeometrySet only live as long as the set, so they are read here.
    """
    try:
        geo = obj_eval.evaluated_geometry()
    except (AttributeError, RuntimeError):
        geo = None
    if geo is None:
        data = obj_eval.data
        return [from_geometry(data)] if data is not None and has_splat_attributes(data) else []
    found = []
    for g in (geo.pointcloud, geo.mesh):
        if g is not None and has_splat_attributes(g):
            found.append(from_geometry(g))
    return found


def is_splat_object(obj):
    return obj.type in {"POINTCLOUD", "MESH"} and has_splat_attributes(obj.data)


def new_pointcloud(name, splats):
    """Create a native Blender Gaussian splat Point Cloud from SplatData."""
    import bpy

    pc = bpy.data.pointclouds.new(name)
    pc.resize(len(splats))
    pc.type = "GAUSSIAN_SPLAT"

    def put(attr_name, data_type, values, key):
        attr = pc.attributes.get(attr_name)
        if attr is None:
            attr = pc.attributes.new(attr_name, data_type, "POINT")
        attr.data.foreach_set(key, np.ascontiguousarray(values, np.float32).ravel())

    put("position", "FLOAT_VECTOR", splats.position, "vector")
    put("radiance:base", "FLOAT4", splats.base, "vector")
    put("scale", "FLOAT_VECTOR", splats.scale, "vector")
    put("rotation", "QUATERNION", splat_math.quat_normalize(splats.rotation), "value")
    for i in range(splats.sh.shape[1]):
        put("radiance:sh_%d" % i, "FLOAT_VECTOR", splats.sh[:, i], "vector")
    # A new point cloud may come with a default radius attribute; native splat imports have none.
    radius = pc.attributes.get("radius")
    if radius is not None:
        pc.attributes.remove(radius)
    return pc
