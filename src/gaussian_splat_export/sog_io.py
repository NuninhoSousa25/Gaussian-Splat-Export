# SPDX-License-Identifier: GPL-3.0-or-later
"""PlayCanvas SOG (versions 2 and 3) writing and reading.

A SOG is a meta.json plus lossless WebP images, either in a folder or zipped into one .sog file.
Spec: https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/
WebP files are written and read through Blender's own image code (quality 100 = lossless).

Version 3 (splat-transform 3.11+, SuperSplat 3.8+, PlayCanvas engine 2.24+) keeps the v2 files and
changes three encodings, ported from splat-transform's quat-expmap.ts, opacity.ts and write-sog.ts:
  quats.webp  RGB = 24-bit exponential map of the rotation, A = 255 (v2: smallest three + mode)
  sh0.webp    A = round(204 * sqrt(opacity)), opacity = (A / 204)^2, up to 1.5625 (v2: A / 255)
  shN_labels  24-bit label in RGB (v2: 16-bit in RG), and up to 4 SH bands
It also adds optional `opacity`, `blind`, `extras` and `comments` keys.

Export writes version 2 on purpose. Every v3 reader also reads v2, and for Blender's splats
(opacity <= 1, at most 3 SH bands) v2 with rounding is the more precise one: over 1M random
rotations RMS 0.36 deg (v3 0.62), opacity mean error 0.0010 (v3 0.0016, finer only below ~0.012).
v3's gains are opacity above 1, a 4th SH band, blind data and palettes above 65536 entries.
The v3 encoder stays for the tests of the v3 reader.
"""

import json
import math
import os
import shutil
import tempfile
import zipfile

import numpy as np

from . import quantize, splat_math
from .splat_data import SplatData

_SQRT2 = math.sqrt(2.0)
_FILES = {
    "means": ["means_l.webp", "means_u.webp"],
    "scales": ["scales.webp"],
    "quats": ["quats.webp"],
    "sh0": ["sh0.webp"],
    "shN": ["shN_centroids.webp", "shN_labels.webp"],
}


def _log_t(v):
    return np.sign(v) * np.log1p(np.abs(v))


def _inv_log_t(v):
    return np.sign(v) * np.expm1(np.abs(v))


VERSIONS = (2, 3)
_HALF_PI = math.pi / 2.0
_OPACITY_MAX_V3 = (255.0 / 204.0) ** 2


def quat_to_expmap_bytes(rot):
    """(n, 4) quaternions (w, x, y, z), any length and sign, to (n, 3) uint8: the v3 rotation."""
    q = np.asarray(rot, np.float64)
    length = np.linalg.norm(q, axis=1)
    ok = length > 0
    s = np.where(q[:, 0] < 0, -1.0, 1.0) / np.where(ok, length, 1.0)
    q = q * s[:, None]
    v = q[:, 1:]
    sv = np.linalg.norm(v, axis=1)
    small = sv <= 1e-12
    k = np.where(small, 1.0 / _HALF_PI, np.arctan2(sv, q[:, 0]) / np.where(small, 1.0, sv) / _HALF_PI)
    out = np.clip(np.round(v * k[:, None] * 127.0 + 128.0), 0, 255).astype(np.uint8)
    out[~ok] = 128
    return out


def expmap_bytes_to_quat(b):
    """(n, 3) uint8 v3 rotation bytes to (n, 4) unit quaternions (w, x, y, z)."""
    p = (np.asarray(b, np.float64) - 128.0) / 127.0
    r = np.linalg.norm(p, axis=1)
    t = _HALF_PI * r
    small = r <= 1e-12
    k = np.where(small, _HALF_PI, np.sin(t) / np.where(small, 1.0, r))
    return np.concatenate([np.cos(t)[:, None], p * k[:, None]], axis=1)


def opacity_to_byte_v3(a):
    a = np.asarray(a, np.float64)
    return np.where(a > 0, np.minimum(255.0, np.round(np.sqrt(np.maximum(a, 0.0)) * 204.0)), 0).astype(np.uint8)


def byte_to_opacity_v3(b):
    return (np.asarray(b, np.float64) / 204.0) ** 2


def palette_size(n):
    """SH palette size used by PlayCanvas splat-transform for n splats."""
    return int(max(1, min(64, 2.0 ** math.floor(math.log2(max(n, 1) / 1024.0))) * 1024))


def texture_size(n):
    w = int(math.ceil(math.sqrt(n) / 4.0) * 4)
    h = int(math.ceil(n / w / 4.0) * 4)
    return w, h


# ---------------------------------------------------------------------------------------------
# Encoding

def encode(splats, iterations=10, generator="", progress=None, version=2):
    """SplatData to (meta dict, {filename: (h, w, 4) uint8 image, row 0 at the top})."""
    if version not in VERSIONS:
        raise ValueError("SOG version %s is not supported (2 or 3)" % version)
    v3 = version == 3
    n = len(splats)
    if n == 0:
        raise ValueError("Nothing to export")
    w, h = texture_size(n)
    if w > 16383 or h > 16383:
        raise ValueError("Too many splats for one SOG file (%d)" % n)

    order = quantize.morton_order(splats.position)
    pos = splats.position[order].astype(np.float64)
    rot = splat_math.quat_normalize(splats.rotation[order].astype(np.float64))
    scale = splats.scale[order].astype(np.float64)
    base = splats.base[order].astype(np.float64)
    sh = splats.sh[order]

    def texture():
        return np.zeros((w * h, 4), np.uint8)

    images = {}

    # Positions: symmetric log, 16 bits per axis split over two images.
    lt = _log_t(pos)
    mins = lt.min(axis=0)
    maxs = lt.max(axis=0)
    span = np.where(maxs > mins, maxs - mins, 1.0)
    q = np.clip(np.round((lt - mins) / span * 65535.0), 0, 65535).astype(np.uint32)
    lo, hi = texture(), texture()
    lo[:n, :3] = q & 0xFF
    hi[:n, :3] = q >> 8
    lo[:n, 3] = hi[:n, 3] = 255
    images["means_l.webp"], images["means_u.webp"] = lo, hi

    tq = texture()
    if v3:
        # Rotations: 24-bit exponential map, alpha opaque.
        tq[:n, :3] = quat_to_expmap_bytes(rot)
        tq[:n, 3] = 255
    else:
        # Rotations: smallest three components, the largest one made positive and dropped.
        largest = np.argmax(np.abs(rot), axis=1)
        sign = np.where(rot[np.arange(n), largest] < 0, -1.0, 1.0)
        keep = np.ones((n, 4), bool)
        keep[np.arange(n), largest] = False
        kept = (rot * (sign * _SQRT2)[:, None])[keep].reshape(n, 3)
        tq[:n, :3] = np.clip(np.round(255.0 * (kept * 0.5 + 0.5)), 0, 255).astype(np.uint8)
        tq[:n, 3] = 252 + largest
    images["quats.webp"] = tq

    # Scales: one 256-entry codebook of log sizes for all three axes.
    scale_cb, scale_lab = quantize.quantize_1d(np.log(np.maximum(scale, 1e-30)))
    ts = texture()
    ts[:n, :3] = scale_lab
    ts[:n, 3] = 255
    images["scales.webp"] = ts

    # Base color (SH DC) codebook, opacity in alpha (v2 linear, v3 square root). Blender's
    # opacity never goes above 1, so v3 files from here have no `opacity.max`.
    dc_cb, dc_lab = quantize.quantize_1d(base[:, :3])
    t0 = texture()
    t0[:n, :3] = dc_lab
    opacity = np.clip(base[:, 3], 0.0, 1.0)
    if v3:
        t0[:n, 3] = opacity_to_byte_v3(opacity)
    else:
        t0[:n, 3] = np.round(opacity * 255.0).astype(np.uint8)
    images["sh0.webp"] = t0

    meta = {
        "version": version,
        "asset": {"generator": generator},
        "count": n,
        "means": {"mins": mins.tolist(), "maxs": maxs.tolist(), "files": _FILES["means"]},
        "scales": {"codebook": scale_cb.tolist(), "files": _FILES["scales"]},
        "quats": {"files": _FILES["quats"]},
        "sh0": {"codebook": dc_cb.tolist(), "files": _FILES["sh0"]},
    }

    # Higher SH: a palette of shared coefficient sets (k-means) and a label per splat (16-bit in
    # R, G; v3 labels may use B as well, always 0 here because the palette has at most 65536 entries).
    k = sh.shape[1]
    if k:
        x = sh.transpose(0, 2, 1).reshape(n, 3 * k)  # channel-major, like f_rest
        centroids, labels = quantize.kmeans(x, palette_size(n), iterations, progress=progress)
        m = len(centroids)
        cb, cl = quantize.quantize_1d(centroids)
        rows = int(math.ceil(m / 64.0))
        tc = np.zeros((rows * 64 * k, 4), np.uint8)
        tc[:m * k, 0] = cl[:, 0:k].reshape(-1)
        tc[:m * k, 1] = cl[:, k:2 * k].reshape(-1)
        tc[:m * k, 2] = cl[:, 2 * k:3 * k].reshape(-1)
        tc[:m * k, 3] = 255
        images["shN_centroids.webp"] = tc.reshape(rows, 64 * k, 4)
        tl = texture()
        tl[:n, 0] = labels & 0xFF
        tl[:n, 1] = labels >> 8
        tl[:n, 3] = 255
        images["shN_labels.webp"] = tl
        meta["shN"] = {"count": m, "bands": splats.degree, "codebook": cb.tolist(), "files": _FILES["shN"]}

    for name, img in images.items():
        if img.ndim == 2:
            images[name] = img.reshape(h, w, 4)
    return meta, images


def _set_data_colorspace(img):
    """Mark an image as raw data. "Non-Color" is the name in Blender's default OCIO config;
    is_data also works with custom configs (ACES and others) where that name may not exist."""
    try:
        img.colorspace_settings.name = "Non-Color"
    except (TypeError, ValueError):
        img.colorspace_settings.is_data = True


def webp_kind(path):
    """'lossless', 'lossy', or None when the file is not a WebP image."""
    try:
        with open(path, "rb") as f:
            data = f.read(4096)
    except OSError:
        return None
    if len(data) < 16 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    pos = 12
    while pos + 8 <= len(data):
        fourcc = data[pos:pos + 4]
        if fourcc == b"VP8L":
            return "lossless"
        if fourcc == b"VP8 ":
            return "lossy"
        size = int.from_bytes(data[pos + 4:pos + 8], "little")
        pos += 8 + size + (size & 1)
    return None


def save_webp(path, rgba):
    """Write an (h, w, 4) uint8 image (row 0 at the top) as lossless WebP with Blender."""
    import bpy

    h, w = rgba.shape[:2]
    name = os.path.basename(path)
    img = bpy.data.images.new("_gs_export_tmp", w, h, alpha=True, float_buffer=False)
    try:
        _set_data_colorspace(img)
        img.alpha_mode = "STRAIGHT"
        # Blender images start at the bottom row.
        img.pixels.foreach_set(rgba[::-1].reshape(-1).astype(np.float32) / 255.0)
        img.file_format = "WEBP"
        img.filepath_raw = path
        # Quality 100 makes Blender's WebP writer lossless (VP8L).
        img.save(filepath=path, quality=100)
    except RuntimeError as ex:
        raise RuntimeError("Blender could not write the WebP image '%s': %s" % (name, ex)) from ex
    finally:
        bpy.data.images.remove(img)
    kind = webp_kind(path)
    if kind is None:
        raise RuntimeError("Blender did not write a valid WebP image for '%s'" % name)
    if kind != "lossless":
        raise RuntimeError("Blender wrote '%s' as lossy WebP, which would damage the splats. "
                           "SOG needs lossless WebP" % name)


def write_sog(filepath, splats, bundle=True, iterations=10, generator="", progress=None, version=2):
    """Write a .sog bundle, or a folder (named after filepath) with meta.json and the images.

    Returns the path written (the .sog file or the meta.json).
    """
    meta, images = encode(splats, iterations, generator, progress, version)
    tmp = tempfile.mkdtemp(prefix="gs_sog_")
    try:
        for name, img in images.items():
            save_webp(os.path.join(tmp, name), img)
        try:
            meta_bytes = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except ValueError as ex:
            raise ValueError("The splats have invalid (NaN or infinite) values") from ex
        if bundle:
            with zipfile.ZipFile(filepath, "w", zipfile.ZIP_STORED) as z:
                z.writestr("meta.json", meta_bytes)
                for name in images:
                    z.write(os.path.join(tmp, name), name)
            return filepath
        folder = os.path.splitext(filepath)[0]
        os.makedirs(folder, exist_ok=True)
        for name in images:
            shutil.copyfile(os.path.join(tmp, name), os.path.join(folder, name))
        meta_path = os.path.join(folder, "meta.json")
        with open(meta_path, "wb") as f:
            f.write(meta_bytes)
        return meta_path
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------------------------
# Decoding

def load_webp(path):
    """Read an image as (h, w, 4) uint8 with row 0 at the top, using Blender."""
    import bpy

    img = bpy.data.images.load(path, check_existing=False)
    try:
        _set_data_colorspace(img)
        img.alpha_mode = "STRAIGHT"
        w, h = img.size
        if w == 0 or h == 0:
            raise ValueError("Could not read image '%s'" % os.path.basename(path))
        buf = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(buf)
        return np.round(buf * 255.0).astype(np.uint8).reshape(h, w, 4)[::-1]
    finally:
        bpy.data.images.remove(img)


_SH_COEFFS_BY_BANDS = (0, 3, 8, 15, 24)


def _codebook(values, null):
    """A 256-entry codebook as float64. JSON has no infinities: JavaScript writes them as null."""
    cb = np.asarray([null if v is None else v for v in values], np.float64)
    if len(cb) < 256:
        cb = np.concatenate([cb, np.full(256 - len(cb), cb[-1] if len(cb) else 0.0)])
    return cb


def decode(meta, load, notes=None):
    """Meta dict plus load(filename) -> (h, w, 4) uint8 image, to SplatData.

    notes, a list, gets a line for each thing Blender can't hold (a 4th SH band, opacity above 1,
    blind data) or draws differently (anti-aliased and 2DGS scenes).
    """
    if notes is None:
        notes = []
    version = meta.get("version")
    if version not in VERSIONS:
        if version is None:
            raise ValueError("This is an old SOG version 1 file. Re-save it with a current SuperSplat "
                             "or splat-transform to get version 2 or 3")
        raise ValueError("SOG version %s is newer than this add-on can read (versions 2 and 3)" % version)
    v3 = version == 3
    n = int(meta["count"])

    def flat(name):
        img = load(name)
        px = img.reshape(-1, 4)
        if len(px) < n:
            raise ValueError("Image '%s' is smaller than the splat count" % name)
        return px[:n], img.shape[1]

    lo, _ = flat(meta["means"]["files"][0])
    hi, _ = flat(meta["means"]["files"][1])
    q = (hi[:, :3].astype(np.float64) * 256.0 + lo[:, :3]) / 65535.0
    mins = np.asarray(meta["means"]["mins"], np.float64)
    maxs = np.asarray(meta["means"]["maxs"], np.float64)
    position = _inv_log_t(mins + (maxs - mins) * q)

    tq, _ = flat(meta["quats"]["files"][0])
    if v3:
        rotation = expmap_bytes_to_quat(tq[:, :3])
    else:
        kept = (tq[:, :3].astype(np.float64) / 255.0 - 0.5) * _SQRT2
        tag = tq[:, 3].astype(np.int64)
        mode = np.clip(tag - 252, 0, 3)
        largest = np.sqrt(np.maximum(0.0, 1.0 - np.sum(kept * kept, axis=1)))
        rotation = np.empty((n, 4))
        keep = np.ones((n, 4), bool)
        keep[np.arange(n), mode] = False
        rotation[keep] = kept.reshape(-1)
        rotation[np.arange(n), mode] = largest
        # A texel without a valid mode tag is the identity, as in splat-transform.
        rotation[tag < 252] = (1.0, 0.0, 0.0, 0.0)

    ts, _ = flat(meta["scales"]["files"][0])
    # A null log scale is -Infinity written by JavaScript (the flat axis of a 2DGS splat). It gets
    # a tiny finite size, so the covariance stays invertible in Blender and on export.
    scale = np.exp(_codebook(meta["scales"]["codebook"], math.log(1e-7))[ts[:, :3]])

    t0, _ = flat(meta["sh0"]["files"][0])
    base = np.empty((n, 4))
    base[:, :3] = _codebook(meta["sh0"]["codebook"], 0.0)[t0[:, :3]]
    if v3:
        opacity = byte_to_opacity_v3(t0[:, 3])
        above = int(np.count_nonzero(opacity > 1.0))
        if above:
            # SOG v3 can store opacity up to 1.5625 (merged LOD splats). Blender's splats stop at 1;
            # the spec says a renderer without the over-unity profile clamps.
            notes.append("%d splat%s with opacity above 1 (up to %.2f) set to 1" % (
                above, "" if above == 1 else "s", float(opacity.max())))
            opacity = np.minimum(opacity, 1.0)
        base[:, 3] = opacity
    else:
        base[:, 3] = t0[:, 3] / 255.0

    sh = None
    shn = meta.get("shN")
    bands = int(shn.get("bands", 0)) if shn else 0
    if bands > (4 if v3 else 3) or bands < 0:
        raise ValueError("The SOG file has %d SH bands, which version %d does not allow" % (bands, version))
    if bands:
        k_file = _SH_COEFFS_BY_BANDS[bands]
        keep_bands = min(bands, 3)
        k = splat_math.SH_COEFFS[keep_bands]
        if keep_bands < bands:
            notes.append("SH band 4 dropped (Blender's splats go up to band 3)")
        cb = _codebook(shn["codebook"], 0.0)
        cimg = load(shn["files"][0])
        cw = cimg.shape[1]
        count = int(shn.get("count", cimg.shape[0] * 64))
        if cw != 64 * k_file:
            raise ValueError("SH palette image is %d pixels wide, expected %d for %d bands" % (
                cw, 64 * k_file, bands))
        cpx = cimg.reshape(-1, 4)
        tl, _ = flat(shn["files"][1])
        label = tl[:, 0].astype(np.int64) + 256 * tl[:, 1].astype(np.int64)
        if v3:
            label += 65536 * tl[:, 2].astype(np.int64)
        idx = ((label // 64) * cw + (label % 64) * k_file)[:, None] + np.arange(k)[None, :]
        # Labels past the palette get no view-dependent color, as in splat-transform.
        valid = (label < count) & (idx[:, -1] < len(cpx))
        sh = np.zeros((n, k, 3))
        sh[valid] = cb[cpx[idx[valid], :3]]  # (n, k, 3)
        bad = n - int(np.count_nonzero(valid))
        if bad:
            notes.append("%d splat%s point past the SH palette and got no view-dependent color" % (
                bad, "" if bad == 1 else "s"))

    if v3 and meta.get("blind"):
        fields = [f.get("name", "?") for t in meta["blind"] for f in t.get("fields", [])]
        notes.append("Extra per-splat data not imported: %s" % ", ".join(fields))
    model = meta.get("model")
    if model == "antialiased":
        notes.append("Made for anti-aliased rendering: Blender draws it as plain splats, "
                     "small splats may look a little stronger")
    elif model == "2dgs":
        notes.append("A 2D Gaussian splat scene: Blender draws its flat splats as very thin 3D splats")

    return SplatData(position, rotation, scale, base, sh)


def read_sog(filepath, notes=None):
    """Read a .sog bundle, a meta.json, or a folder that holds a meta.json.

    notes: optional list that gets a line for each thing that was dropped or clamped (see decode).
    """
    tmp = tempfile.mkdtemp(prefix="gs_sog_")
    try:
        if os.path.isdir(filepath):
            filepath = os.path.join(filepath, "meta.json")
        if zipfile.is_zipfile(filepath):
            with zipfile.ZipFile(filepath) as z:
                members = {os.path.basename(m): m for m in z.namelist() if not m.endswith("/")}
                if "meta.json" not in members:
                    raise ValueError("No meta.json inside the .sog file")
                meta = json.loads(z.read(members["meta.json"]).decode("utf-8"))

                def load(name):
                    member = members.get(os.path.basename(name))
                    if member is None:
                        raise ValueError("'%s' is missing from the .sog file" % name)
                    out = os.path.join(tmp, os.path.basename(name))
                    with open(out, "wb") as f:
                        f.write(z.read(member))
                    return load_webp(out)

                return decode(meta, load, notes)
        with open(filepath, "rb") as f:
            meta = json.loads(f.read().decode("utf-8"))
        folder = os.path.dirname(os.path.abspath(filepath))
        return decode(meta, lambda name: load_webp(os.path.join(folder, name)), notes)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
