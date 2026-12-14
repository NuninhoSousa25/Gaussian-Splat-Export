"""Time each stage of SOG encoding. Run inside Blender:
blender -b --factory-startup --disable-autoexec --python tests/profile_sog.py -- <some splat .ply>
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from gaussian_splat_export import ply_io, quantize, sog_io  # noqa: E402

path = sys.argv[sys.argv.index("--") + 1]
t = time.perf_counter()
s = ply_io.read_splats(path)
print("read %d splats SH %d: %.2f s" % (len(s), s.degree, time.perf_counter() - t))

t = time.perf_counter()
quantize.morton_order(s.position)
print("morton %.2f s" % (time.perf_counter() - t))
t = time.perf_counter()
quantize.quantize_1d(np.log(s.scale))
print("quantize_1d scales %.2f s" % (time.perf_counter() - t))
if s.degree:
    x = s.sh.transpose(0, 2, 1).reshape(len(s), -1)
    k = sog_io.palette_size(len(s))
    t = time.perf_counter()
    c, lab = quantize.kmeans(x, k, 10)
    err = np.sqrt(np.mean((x - c[lab]) ** 2))
    print("kmeans k=%d -> %d centroids: %.2f s, rms %.4f" % (k, len(c), time.perf_counter() - t, err))
t = time.perf_counter()
meta, images = sog_io.encode(s)
print("encode total %.2f s" % (time.perf_counter() - t))
t = time.perf_counter()
tmp = os.path.join(os.environ.get("TEMP", "."), "gs_prof")
os.makedirs(tmp, exist_ok=True)
for name, img in images.items():
    sog_io.save_webp(os.path.join(tmp, name), img)
print("webp save %.2f s" % (time.perf_counter() - t))
