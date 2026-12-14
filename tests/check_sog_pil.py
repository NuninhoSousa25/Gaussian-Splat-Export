"""Independent SOG check, outside Blender: decode a .sog with Pillow, straight from the spec, and
compare it with the standard .ply it was made from.

python tests/check_sog_pil.py <file.sog> <source.ply>
"""
import io
import json
import sys
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

SH_C0 = 0.28209479177387814


def read_ply(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply"
        names, n = [], 0
        while True:
            w = f.readline().decode().split()
            if w[0] == "element":
                n = int(w[2])
            elif w[0] == "property":
                assert w[1] == "float"
                names.append(w[2])
            elif w[0] == "end_header":
                break
        data = np.fromfile(f, dtype="<f4", count=n * len(names)).reshape(n, len(names))
    return {name: data[:, i].astype(np.float64) for i, name in enumerate(names)}


def decode(path):
    z = zipfile.ZipFile(path)
    meta = json.loads(z.read("meta.json"))
    version = meta["version"]
    assert version in (2, 3), version
    n = meta["count"]

    def img(name):
        im = Image.open(io.BytesIO(z.read(name)))
        assert im.format == "WEBP" and im.mode == "RGBA", (im.format, im.mode)
        return np.asarray(im).reshape(-1, 4)  # row-major, row 0 = top of the image

    lo, hi = img("means_l.webp")[:n], img("means_u.webp")[:n]
    q = (hi[:, :3].astype(np.float64) * 256 + lo[:, :3]) / 65535
    mins, maxs = np.array(meta["means"]["mins"]), np.array(meta["means"]["maxs"])
    v = mins + (maxs - mins) * q
    pos = np.sign(v) * (np.exp(np.abs(v)) - 1)

    tq = img("quats.webp")[:n]
    rot = np.zeros((n, 4))
    if version == 3:
        # Spec 3.2: p = (b - 128) / 127, theta = pi/2 |p|, q = (cos theta, sin theta p / |p|)
        assert np.all(tq[:, 3] == 255)
        for i in range(n):
            p = (tq[i, :3] - 128.0) / 127.0
            r = np.linalg.norm(p)
            rot[i, 0] = np.cos(np.pi / 2 * r)
            rot[i, 1:] = p * (np.sin(np.pi / 2 * r) / r if r > 0 else 0.0)
    else:
        assert np.all((tq[:, 3] >= 252) & (tq[:, 3] <= 255))
        abc = (tq[:, :3] / 255.0 - 0.5) * 2 / np.sqrt(2)
        for i in range(n):
            mode = tq[i, 3] - 252
            others = [j for j in range(4) if j != mode]
            rot[i, others] = abc[i]
            rot[i, mode] = np.sqrt(max(0.0, 1 - np.sum(abc[i] ** 2)))

    scale = np.exp(np.array(meta["scales"]["codebook"])[img("scales.webp")[:n, :3]])
    t0 = img("sh0.webp")[:n]
    dc = np.array(meta["sh0"]["codebook"])[t0[:, :3]]
    opacity = (t0[:, 3] / 204.0) ** 2 if version == 3 else t0[:, 3] / 255.0
    sh = None
    if "shN" in meta:
        k = [0, 3, 8, 15, 24][meta["shN"]["bands"]]
        cb = np.array(meta["shN"]["codebook"])
        cent = Image.open(io.BytesIO(z.read("shN_centroids.webp")))
        assert cent.width == 64 * k
        cent = np.asarray(cent)
        lab = img("shN_labels.webp")[:n]
        label = lab[:, 0].astype(np.int64) + 256 * lab[:, 1]
        if version == 3:
            label += 65536 * lab[:, 2].astype(np.int64)
        assert label.max() < meta["shN"]["count"]
        sh = np.zeros((n, k, 3))
        for c in range(k):
            texel = cent[label // 64, (label % 64) * k + c]
            sh[:, c] = cb[texel[:, :3]]
    return pos, rot, scale, dc, opacity, sh


sog_path, ply_path = sys.argv[1], sys.argv[2]
pos, rot, scale, dc, opacity, sh = decode(sog_path)
src = read_ply(ply_path)
spos = np.stack([src["x"], src["y"], src["z"]], 1)
dist, idx = cKDTree(spos).query(pos)
ext = np.abs(spos).max()
srot = np.stack([src["rot_%d" % i] for i in range(4)], 1)
srot /= np.linalg.norm(srot, axis=1, keepdims=True)
ang = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(rot * srot[idx], 1)), 0, 1)))
sscale = np.exp(np.stack([src["scale_%d" % i] for i in range(3)], 1))[idx]
sdc = np.stack([src["f_dc_%d" % i] for i in range(3)], 1)[idx]
sop = 1 / (1 + np.exp(-src["opacity"]))[idx]
print("splats %d, unique matches %d" % (len(pos), len(np.unique(idx))))
print("position p99 %.1e of extent, rotation p99 %.2f deg, scale p99 %.3f (log), color p99 %.4f, opacity max %.4f" % (
    np.percentile(dist, 99) / ext, np.percentile(ang, 99), np.percentile(np.abs(np.log(scale / sscale)), 99),
    np.percentile(np.abs(dc - sdc) * SH_C0, 99), np.abs(opacity - sop).max()))
ok = len(np.unique(idx)) == len(pos) and np.percentile(dist, 99) / ext < 1e-4 and np.percentile(ang, 99) < 1.5
if sh is not None:
    k = sh.shape[1]
    rest = np.stack([src["f_rest_%d" % i] for i in range(3 * k)], 1)[idx].reshape(-1, 3, k).transpose(0, 2, 1)
    rms = np.sqrt(np.mean((sh - rest) ** 2))
    print("SH rms error %.4f (SH rms value %.4f)" % (rms, np.sqrt(np.mean(rest ** 2))))
    # 8-bit SH codebooks can't go much below ~0.006 rms on scenes with faint SH.
    ok = ok and rms < max(0.5 * np.sqrt(np.mean(rest ** 2)), 0.01)
# v3 opacity steps are 2 sqrt(a) / 204 wide: at most half a step off (+ float32 noise)
op_bound = np.sqrt(sop) / 204 + 1e-5 if json.loads(zipfile.ZipFile(sog_path).read("meta.json"))["version"] == 3 else 0.5 / 255 + 1e-5
ok = ok and np.all(np.abs(opacity - sop) <= op_bound)
print("PASS" if ok else "FAIL", "independent Pillow decode of", sog_path)
