# SPDX-License-Identifier: GPL-3.0-or-later
"""Codebooks, k-means and Morton ordering for SOG export (numpy only)."""

import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np


def quantize_1d(values, k=256, alpha=0.5, bins=1024):
    """Fit a k-entry codebook to all values (any shape). Returns (codebook (k,), labels uint8 same shape).

    Optimal 1D k-means (dynamic programming) over a histogram that blends quantile and uniform
    bins, weighted by sqrt(count) so rare extreme values still get entries (same idea as
    PlayCanvas splat-transform).
    """
    v = np.asarray(values, dtype=np.float64)
    shape = v.shape
    flat = v.ravel()
    finite = np.sort(flat[np.isfinite(flat)])
    n = len(finite)
    if n == 0:
        return np.zeros(k, np.float32), np.zeros(shape, np.uint8)
    vmin, vmax = finite[0], finite[-1]
    if vmax - vmin < 1e-20:
        return np.full(k, vmin, np.float32), np.zeros(shape, np.uint8)

    h = min(bins, n)
    rng = vmax - vmin
    iqr = finite[int(n * 0.75)] - finite[int(n * 0.25)]
    beta = min(0.999, max(0.5, 1.0 - iqr / rng))
    pos = beta * (np.arange(n) / n) + (1.0 - beta) * ((finite - vmin) / rng)
    b = np.minimum(h - 1, np.floor(h * pos).astype(np.int64))
    counts = np.bincount(b, minlength=h).astype(np.float64)
    sums = np.bincount(b, weights=finite, minlength=h)
    empty = counts == 0
    centers = np.where(empty, vmin + (np.arange(h) + 0.5) / h * rng, sums / np.maximum(counts, 1))
    w = np.where(empty, 0.0, counts ** alpha)

    pw = np.concatenate(([0.0], np.cumsum(w)))
    pwx = np.concatenate(([0.0], np.cumsum(w * centers)))
    pwxx = np.concatenate(([0.0], np.cumsum(w * centers * centers)))

    # cost_t[j, s] = weighted squared error of one cluster over bins s+1 .. j (valid for s < j).
    # Rows are the end bin, so each DP step reduces along contiguous memory.
    j_idx = np.arange(h)[:, None]
    s_idx = np.arange(h)[None, :]
    a = np.minimum(s_idx + 1, h - 1)
    ww = pw[j_idx + 1] - pw[a]
    wx = pwx[j_idx + 1] - pwx[a]
    wxx = pwxx[j_idx + 1] - pwxx[a]
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = np.where(ww > 0, wxx - wx * wx / ww, 0.0)
    cost_t = np.where(s_idx < j_idx, np.maximum(cost, 0.0), np.inf).astype(np.float32)
    del cost, ww, wx, wxx, a

    def range_mean(lo, hi):
        wsum = pw[hi + 1] - pw[lo]
        if wsum <= 0:
            return 0.5 * (centers[lo] + centers[hi])
        return (pwx[hi + 1] - pwx[lo]) / wsum

    kk = int(min(k, np.count_nonzero(~empty)))
    first = pwxx[1:] - pwx[1:] ** 2 / np.where(pw[1:] > 0, pw[1:], 1.0)
    dp = np.where(pw[1:] > 0, np.maximum(first, 0.0), 0.0).astype(np.float32)
    splits = []
    for m in range(2, kk + 1):
        # m clusters ending at bin j >= m-1; the last one starts after split s >= m-2.
        lo = m - 2
        sub = cost_t[m - 1:, lo:] + dp[None, lo:]
        arg = np.argmin(sub, axis=1)
        new = np.full(h, np.inf, np.float32)
        new[m - 1:] = sub[np.arange(len(arg)), arg]
        split = np.zeros(h, np.int64)
        split[m - 1:] = arg + lo
        splits.append(split)
        dp = new

    cb = np.empty(kk)
    j = h - 1
    for m in range(kk, 0, -1):
        s = splits[m - 2][j] if m > 1 else -1
        cb[m - 1] = range_mean(s + 1, j)
        j = s
    cb.sort()

    codebook = np.empty(k)
    codebook[:kk] = cb
    codebook[kk:] = cb[-1]
    labels = nearest_1d(flat, codebook).reshape(shape)
    return codebook.astype(np.float32), labels


def nearest_1d(values, codebook):
    """Index of the nearest entry of a sorted codebook, as uint8."""
    cb = np.asarray(codebook, dtype=np.float64)
    mid = 0.5 * (cb[:-1] + cb[1:])
    v = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=cb[-1], neginf=cb[0])
    idx = np.searchsorted(mid, v)
    # Padded codebooks repeat the last value: keep the first of equal entries.
    first = np.searchsorted(cb, cb[idx], side="left")
    return first.astype(np.uint8)


def _workers():
    return max(1, min(8, os.cpu_count() or 1))


def _assign(x, c, chunk=8192, pool=None):
    """Nearest centroid per row. Blender's numpy has no optimized BLAS: einsum is faster than
    matmul there, and a thread pool spreads big inputs over the CPU cores."""
    c2 = np.einsum("ij,ij->i", c, c)

    def part(i):
        return np.argmin(c2[None, :] - 2.0 * np.einsum("nd,kd->nk", x[i:i + chunk], c), axis=1)

    starts = range(0, len(x), chunk)
    if pool is not None and len(x) > 2 * chunk:
        return np.concatenate(list(pool.map(part, starts)))
    if len(x) <= chunk:
        return part(0)
    return np.concatenate([part(i) for i in starts])


def _lloyd(x, k, iterations, rng, train_limit=None, pool=None):
    """Flat k-means. Returns (centroids (k, d), labels (n,))."""
    n = len(x)
    if n <= k:
        return x.copy(), np.arange(n)
    train = x
    if train_limit and n > train_limit:
        train = x[rng.choice(n, train_limit, replace=False)]
    c = train[rng.choice(len(train), k, replace=False)].copy()
    for _ in range(iterations):
        lab = _assign(train, c, pool=pool)
        order = np.argsort(lab, kind="stable")
        sl = lab[order]
        starts = np.flatnonzero(np.concatenate(([True], sl[1:] != sl[:-1])))
        used = sl[starts]
        counts = np.diff(np.append(starts, len(sl)))
        sums = np.add.reduceat(train[order].astype(np.float64), starts, axis=0)
        c[used] = (sums / counts[:, None]).astype(c.dtype)
        if len(used) < k:
            dead = np.setdiff1d(np.arange(k), used)
            c[dead] = train[rng.choice(len(train), len(dead), replace=False)]
    return c, _assign(x, c, pool=pool)


_LEAF = 256


def _split(x, idx, kk, iterations, rng, pool=None):
    """Split rows idx into about kk/_LEAF groups. Returns [(member indices, centroid share)]."""
    m = len(idx)
    k1 = int(min(_LEAF, max(2, math.ceil(kk / _LEAF))))
    _, lab = _lloyd(x[idx], k1, iterations, rng, train_limit=max(20000, 64 * k1), pool=pool)
    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(k1 + 1))
    sizes = np.diff(bounds)
    # Every non-empty group gets at least one centroid and the total never exceeds kk.
    nonempty = np.count_nonzero(sizes)
    share = np.where(sizes > 0, np.floor((kk - nonempty) * sizes / m).astype(np.int64) + 1, 0)
    share = np.minimum(share, sizes)
    return [(idx[order[bounds[g]:bounds[g + 1]]], int(share[g])) for g in range(k1) if sizes[g]]


def _solve(x, idx, kk, iterations, rng):
    """Cluster rows idx into at most kk centroids. Returns [(member indices, centroids, local labels)]."""
    if len(idx) <= kk:
        return [(idx, x[idx], np.arange(len(idx)))]
    if kk <= _LEAF:
        c, lab = _lloyd(x[idx], kk, iterations, rng, train_limit=max(20000, 64 * kk))
        return [(idx, c, lab)]
    out = []
    for sub, share in _split(x, idx, kk, iterations, rng):
        out.extend(_solve(x, sub, share, iterations, rng))
    return out


def kmeans(x, k, iterations=10, progress=None, seed=0):
    """Cluster rows of x (n, d) into at most k centroids. Returns (centroids (m, d), labels (n,)).

    Hierarchical k-means: split into about k/256 groups, give each group a share of the k
    centroids proportional to its size, and repeat inside groups until a share is <= 256.
    Much faster than flat k-means with a large k on the CPU, with similar error. The groups
    are clustered in parallel threads.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = len(x)
    if n <= k:
        return x.copy(), np.arange(n)
    rng = np.random.default_rng(seed)
    with ThreadPoolExecutor(_workers()) as pool:
        if k <= _LEAF:
            return _lloyd(x, k, iterations, rng, train_limit=max(20000, 64 * k), pool=pool)
        groups = _split(x, np.arange(n), k, iterations, rng, pool=pool)
        futures = [pool.submit(_solve, x, sub, share, iterations, np.random.default_rng([seed, g]))
                   for g, (sub, share) in enumerate(groups)]
        done = 0
        for _ in as_completed(futures):
            done += 1
            if progress:
                progress(done / len(futures))
        parts = [p for f in futures for p in f.result()]

    labels = np.empty(n, np.int64)
    centroids = []
    offset = 0
    for idx, c, lab in parts:
        labels[idx] = offset + lab
        centroids.append(c)
        offset += len(c)
    return np.concatenate(centroids), labels


def _spread_bits(v):
    v = v.astype(np.uint64) & np.uint64(0x1FFFFF)
    v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    v = (v | (v << np.uint64(2))) & np.uint64(0x1249249249249249)
    return v


def morton_order(position):
    """Indices that sort points along a 3D Morton (Z-order) curve."""
    p = np.asarray(position, dtype=np.float64)
    if len(p) == 0:
        return np.zeros(0, np.int64)
    lo = p.min(axis=0)
    span = p.max(axis=0) - lo
    span[span == 0] = 1.0
    q = np.clip(((p - lo) / span) * 2097151.0, 0, 2097151).astype(np.uint64)
    code = _spread_bits(q[:, 0]) | (_spread_bits(q[:, 1]) << np.uint64(1)) | (_spread_bits(q[:, 2]) << np.uint64(2))
    return np.argsort(code, kind="stable")
