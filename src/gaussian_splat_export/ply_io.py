# SPDX-License-Identifier: GPL-3.0-or-later
"""Standard 3DGS .ply writing, and reading of binary .ply (standard and SuperSplat compressed)."""

import numpy as np

from . import splat_math
from .splat_data import SplatData

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


# ---------------------------------------------------------------------------------------------
# Writing

def standard_property_names(degree, normals=False):
    names = ["x", "y", "z"]
    if normals:
        names += ["nx", "ny", "nz"]
    names += ["f_dc_0", "f_dc_1", "f_dc_2"]
    names += ["f_rest_%d" % i for i in range(3 * splat_math.SH_COEFFS[degree])]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    return names


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p))


def to_standard_columns(splats, normals=False):
    """(n, columns) float32 array in the INRIA 3DGS property order (normals only if asked)."""
    n = len(splats)
    k = splats.sh.shape[1]
    cols = [splats.position]
    if normals:
        cols.append(np.zeros((n, 3), np.float32))
    cols.append(splats.base[:, :3])
    if k:
        # f_rest is channel-major: all red coefficients, then green, then blue.
        cols.append(splats.sh.transpose(0, 2, 1).reshape(n, 3 * k))
    cols.append(logit(splats.base[:, 3]).astype(np.float32)[:, None])
    cols.append(np.log(np.maximum(splats.scale.astype(np.float64), 1e-30)).astype(np.float32))
    cols.append(splat_math.quat_normalize(splats.rotation))
    return np.concatenate(cols, axis=1).astype("<f4")


def write_ply(filepath, splats, normals=False, comment=None, chunk=262144):
    """Write a standard 3DGS .ply. Normals (always zero for splats) are off by default, like
    SuperSplat and splat-transform: they add 12 bytes per splat and no viewer reads them."""
    names = standard_property_names(splats.degree, normals)
    header = ["ply", "format binary_little_endian 1.0"]
    if comment:
        header.append("comment " + comment)
    header.append("element vertex %d" % len(splats))
    header += ["property float " + name for name in names]
    header.append("end_header")
    with open(filepath, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        for i in range(0, len(splats), chunk):
            part = SplatData(splats.position[i:i + chunk], splats.rotation[i:i + chunk],
                             splats.scale[i:i + chunk], splats.base[i:i + chunk], splats.sh[i:i + chunk])
            f.write(to_standard_columns(part, normals).tobytes())


# ---------------------------------------------------------------------------------------------
# Reading

def _parse_header(f):
    """Read a PLY header from an open binary file. Returns (format, [(element, count, [(prop, type)])])."""
    if f.readline().strip() != b"ply":
        raise ValueError("Not a PLY file")
    fmt = None
    elements = []
    while True:
        line = f.readline()
        if not line:
            raise ValueError("PLY header has no end_header")
        words = line.decode("ascii", "replace").split()
        if not words:
            continue
        if words[0] == "format":
            fmt = words[1]
        elif words[0] == "element":
            elements.append((words[1], int(words[2]), []))
        elif words[0] == "property":
            if not elements:
                raise ValueError("PLY property before any element")
            if words[1] == "list":
                elements[-1][2].append((words[-1], None))
                continue
            if words[1] not in _PLY_TYPES:
                raise ValueError("Unknown PLY type '%s'" % words[1])
            elements[-1][2].append((words[2], _PLY_TYPES[words[1]]))
        elif words[0] == "end_header":
            break
    return fmt, elements


def is_compressed_file(filepath):
    """True for a SuperSplat / PlayCanvas .compressed.ply (checks the header only)."""
    with open(filepath, "rb") as f:
        _, elements = _parse_header(f)
    props = {name: [p for p, _ in plist] for name, _, plist in elements}
    return "min_x" in props.get("chunk", ()) and "packed_position" in props.get("vertex", ())


def needs_own_reader(filepath):
    """True for splat PLYs Blender 5.3's importer can't read as splats (header only): SuperSplat
    .compressed.ply, and splat-transform 3.11+ files with `opacity_linear` (true opacity, written
    when some opacity is above 1) instead of the `opacity` logit, which Blender imports as a mesh."""
    with open(filepath, "rb") as f:
        _, elements = _parse_header(f)
    props = {name: [p for p, _ in plist] for name, _, plist in elements}
    vertex = props.get("vertex", ())
    compressed = "min_x" in props.get("chunk", ()) and "packed_position" in vertex
    return compressed or ("opacity_linear" in vertex and "opacity" not in vertex)


def read_ply(filepath):
    """Read a binary .ply into {element name: structured numpy array}, in file order."""
    with open(filepath, "rb") as f:
        fmt, elements = _parse_header(f)
        if any(t is None for _, _, props in elements for _, t in props):
            raise ValueError("PLY list properties are not supported for splats")
        if fmt == "binary_little_endian":
            order = "<"
        elif fmt == "binary_big_endian":
            order = ">"
        else:
            raise ValueError("Only binary PLY files are supported (format is '%s')" % fmt)
        result = {}
        for name, count, props in elements:
            dtype = np.dtype([(p, order + t) for p, t in props])
            data = np.fromfile(f, dtype=dtype, count=count)
            if len(data) != count:
                raise ValueError("PLY file is truncated in element '%s'" % name)
            result[name] = data
    return result


def is_compressed(elements):
    chunk = elements.get("chunk")
    vertex = elements.get("vertex")
    return (chunk is not None and vertex is not None
            and "packed_position" in vertex.dtype.names and "min_x" in chunk.dtype.names)


def _unorm(v, bits):
    m = (1 << bits) - 1
    return (v & m).astype(np.float64) / m


def _unpack_111011(v):
    return np.stack((_unorm(v >> 21, 11), _unorm(v >> 11, 10), _unorm(v, 11)), axis=1)


def splats_from_compressed(elements):
    """Decode SuperSplat / PlayCanvas .compressed.ply data."""
    chunk = elements["chunk"]
    vertex = elements["vertex"]
    n = len(vertex)
    ci = np.arange(n) // 256
    if len(chunk) * 256 < n:
        raise ValueError("Compressed PLY has too few chunks")

    def lerp(prefix, suffixes, t):
        lo = np.stack([chunk["min_" + prefix + s].astype(np.float64)[ci] for s in suffixes], axis=1)
        hi = np.stack([chunk["max_" + prefix + s].astype(np.float64)[ci] for s in suffixes], axis=1)
        return lo * (1.0 - t) + hi * t

    pp = vertex["packed_position"].astype(np.uint32)
    pr = vertex["packed_rotation"].astype(np.uint32)
    ps = vertex["packed_scale"].astype(np.uint32)
    pcol = vertex["packed_color"].astype(np.uint32)

    position = lerp("", ("x", "y", "z"), _unpack_111011(pp))
    log_scale = lerp("scale_", ("x", "y", "z"), _unpack_111011(ps))

    norm = 1.0 / (np.sqrt(2.0) * 0.5)
    abc = np.stack(((_unorm(pr >> 20, 10) - 0.5) * norm,
                    (_unorm(pr >> 10, 10) - 0.5) * norm,
                    (_unorm(pr, 10) - 0.5) * norm), axis=1)
    largest = np.sqrt(np.maximum(0.0, 1.0 - np.sum(abc * abc, axis=1)))
    which = (pr >> 30).astype(np.int64)
    rotation = np.empty((n, 4))
    for w in range(4):
        sel = which == w
        others = [i for i in range(4) if i != w]
        rotation[sel, w] = largest[sel]
        rotation[np.ix_(sel, others)] = abc[sel]

    rgba = np.stack((_unorm(pcol >> 24, 8), _unorm(pcol >> 16, 8), _unorm(pcol >> 8, 8), _unorm(pcol, 8)), axis=1)
    if "min_r" in chunk.dtype.names:
        color = lerp("", ("r", "g", "b"), rgba[:, :3])
    else:
        color = rgba[:, :3]
    base = np.empty((n, 4))
    base[:, :3] = (color - 0.5) / splat_math.SH_C0
    base[:, 3] = rgba[:, 3]

    sh = None
    sh_elem = elements.get("sh")
    if sh_elem is not None:
        names = [p for p in sh_elem.dtype.names if p.startswith("f_rest_")]
        names.sort(key=lambda s: int(s[7:]))
        raw = np.stack([sh_elem[p] for p in names], axis=1).astype(np.float64)
        v = np.where(raw == 0, 0.0, np.where(raw == 255, 1.0, (raw + 0.5) / 256.0))
        v = (v - 0.5) * 8.0
        k = len(names) // 3
        splat_math.sh_degree_from_coeffs(k)
        sh = v.reshape(n, 3, k).transpose(0, 2, 1)

    return SplatData(position, rotation, np.exp(log_scale), base, sh)


def splats_from_standard(elements, notes=None):
    """Decode a standard (INRIA layout, any property order) 3DGS .ply. Opacity is the `opacity`
    logit or splat-transform's `opacity_linear` (true opacity, may be above 1)."""
    if notes is None:
        notes = []
    v = elements.get("vertex")
    if v is None:
        raise ValueError("PLY file has no vertex element")
    names = set(v.dtype.names)
    opacity_name = "opacity" if "opacity" in names or "opacity_linear" not in names else "opacity_linear"
    need = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", opacity_name,
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    missing = [p for p in need if p not in names]
    if missing:
        raise ValueError("Not a Gaussian splat PLY (missing %s)" % ", ".join(missing))

    def cols(props):
        return np.stack([v[p].astype(np.float64) for p in props], axis=1)

    base = np.empty((len(v), 4))
    base[:, :3] = cols(["f_dc_0", "f_dc_1", "f_dc_2"])
    if opacity_name == "opacity":
        base[:, 3] = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    else:
        a = v["opacity_linear"].astype(np.float64)
        above = int(np.count_nonzero(a > 1.0))
        if above:
            notes.append("%d splat%s with opacity above 1 (up to %.2f) set to 1" % (
                above, "" if above == 1 else "s", float(a.max())))
        base[:, 3] = np.clip(a, 0.0, 1.0)
    rest = sorted((p for p in names if p.startswith("f_rest_")), key=lambda s: int(s[7:]))
    sh = None
    if rest:
        k = len(rest) // 3
        keep = k
        if k == 24:  # a 4th SH band (gsplat, SPZ v4, SOG v3 sources)
            keep = 15
            notes.append("SH band 4 dropped (Blender's splats go up to band 3)")
        splat_math.sh_degree_from_coeffs(keep)
        sh = cols(rest[:3 * k]).reshape(len(v), 3, k)[:, :, :keep].transpose(0, 2, 1)
    return SplatData(cols(["x", "y", "z"]), splat_math.quat_normalize(cols(["rot_0", "rot_1", "rot_2", "rot_3"])),
                     np.exp(cols(["scale_0", "scale_1", "scale_2"])), base, sh)


def read_splats(filepath, notes=None):
    """Read a compressed or standard splat .ply. notes, a list, gets a line for each thing dropped."""
    elements = read_ply(filepath)
    if is_compressed(elements):
        return splats_from_compressed(elements)
    return splats_from_standard(elements, notes)
