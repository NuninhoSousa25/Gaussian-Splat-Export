# SPDX-License-Identifier: GPL-3.0-or-later
"""Quaternion, spherical harmonics and transform math for Gaussian splats (numpy only)."""

import numpy as np

SH_C0 = 0.28209479177387814

# Real SH basis used by 3D Gaussian Splatting (and by Blender's splat attributes).
_C1 = 0.4886025119029199
_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
       -0.4570457994644658, 1.445305721320277, -0.5900435899266435)

# Coefficients per color channel, excluding the DC term, for SH degree 0..3.
SH_COEFFS = (0, 3, 8, 15)
# Slice of each band inside the 15 rest coefficients.
_BANDS = ((1, slice(0, 3)), (2, slice(3, 8)), (3, slice(8, 15)))


def sh_degree_from_coeffs(k):
    if k not in SH_COEFFS:
        raise ValueError("Unexpected number of SH coefficients: %d" % k)
    return SH_COEFFS.index(k)


def sh_basis(d, band):
    """Evaluate the real SH basis of one band for unit directions d (n, 3)."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    if band == 1:
        return np.stack((-_C1 * y, _C1 * z, -_C1 * x), axis=1)
    xx, yy, zz = x * x, y * y, z * z
    if band == 2:
        return np.stack((
            _C2[0] * x * y,
            _C2[1] * y * z,
            _C2[2] * (2.0 * zz - xx - yy),
            _C2[3] * x * z,
            _C2[4] * (xx - yy),
        ), axis=1)
    if band == 3:
        return np.stack((
            _C3[0] * y * (3.0 * xx - yy),
            _C3[1] * x * y * z,
            _C3[2] * y * (4.0 * zz - xx - yy),
            _C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            _C3[4] * x * (4.0 * zz - xx - yy),
            _C3[5] * z * (xx - yy),
            _C3[6] * x * (xx - 3.0 * yy),
        ), axis=1)
    raise ValueError(band)


def sh_band_matrices(u):
    """Matrices that rotate SH coefficients by the orthogonal 3x3 matrix u.

    After the rotation, the color seen from direction d equals the old color seen from u^T d.
    Works for reflections too (det(u) = -1).
    """
    rng = np.random.default_rng(1234)
    d = rng.normal(size=(96, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    mats = {}
    for band, _ in _BANDS:
        y_new = sh_basis(d, band)
        y_old = sh_basis(d @ u, band)  # rows are (u^T d_i)^T
        mats[band] = np.linalg.lstsq(y_new, y_old, rcond=None)[0]
    return mats


def rotate_sh(sh, u):
    """Rotate SH rest coefficients sh (n, k, 3) by the orthogonal matrix u."""
    k = sh.shape[1]
    if k == 0:
        return sh
    mats = sh_band_matrices(u)
    # Coefficient-major copy so each step is a contiguous multiply-add (Blender's numpy has no
    # fast BLAS, and this beats einsum several times over).
    src = np.ascontiguousarray(np.asarray(sh, np.float32).transpose(1, 0, 2))  # (k, n, 3)
    dst = np.empty_like(src)
    tmp = np.empty_like(src[0])
    for band, sl in _BANDS:
        if sl.start >= k:
            break
        m = mats[band]
        for i in range(m.shape[0]):
            acc = dst[sl.start + i]
            acc.fill(0.0)
            for j in range(m.shape[1]):
                w = float(m[i, j])
                if abs(w) > 1e-12:
                    np.multiply(src[sl.start + j], np.float32(w), out=tmp)
                    acc += tmp
    return dst.transpose(1, 0, 2)


def quat_normalize(q):
    n = np.linalg.norm(q, axis=1, keepdims=True)
    n[n == 0.0] = 1.0
    return q / n


def quat_mul(a, b):
    """Hamilton product, quaternions as (w, x, y, z). a may be a single quaternion."""
    a = np.broadcast_to(a, b.shape)
    aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), axis=1)


def quat_to_mat(q):
    """(n, 4) unit quaternions (w, x, y, z) to (n, 3, 3) rotation matrices."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = np.empty((len(q), 3, 3), dtype=q.dtype)
    m[:, 0, 0] = 1 - 2 * (y * y + z * z)
    m[:, 0, 1] = 2 * (x * y - w * z)
    m[:, 0, 2] = 2 * (x * z + w * y)
    m[:, 1, 0] = 2 * (x * y + w * z)
    m[:, 1, 1] = 1 - 2 * (x * x + z * z)
    m[:, 1, 2] = 2 * (y * z - w * x)
    m[:, 2, 0] = 2 * (x * z - w * y)
    m[:, 2, 1] = 2 * (y * z + w * x)
    m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def mat_to_quat(m):
    """(n, 3, 3) rotation matrices to (n, 4) unit quaternions (w, x, y, z), w >= 0."""
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    mags = np.stack((
        1 + m00 + m11 + m22,
        1 + m00 - m11 - m22,
        1 - m00 + m11 - m22,
        1 - m00 - m11 + m22,
    ), axis=1)
    case = np.argmax(mags, axis=1)
    s = 0.5 * np.sqrt(np.maximum(mags[np.arange(len(m)), case], 1e-30))
    f = 0.25 / s
    q = np.empty((len(m), 4), dtype=np.float64)
    c = case == 0
    q[c] = np.stack((s[c], (m21 - m12)[c] * f[c], (m02 - m20)[c] * f[c], (m10 - m01)[c] * f[c]), axis=1)
    c = case == 1
    q[c] = np.stack(((m21 - m12)[c] * f[c], s[c], (m01 + m10)[c] * f[c], (m02 + m20)[c] * f[c]), axis=1)
    c = case == 2
    q[c] = np.stack(((m02 - m20)[c] * f[c], (m01 + m10)[c] * f[c], s[c], (m12 + m21)[c] * f[c]), axis=1)
    c = case == 3
    q[c] = np.stack(((m10 - m01)[c] * f[c], (m02 + m20)[c] * f[c], (m12 + m21)[c] * f[c], s[c]), axis=1)
    q = quat_normalize(q)
    q[q[:, 0] < 0] *= -1.0
    return q


def bake_transform(position, rotation, scale, sh, matrix, chunk=262144):
    """Apply a 4x4 matrix to splats. Returns new (position, rotation, scale, sh) arrays.

    position (n, 3), rotation (n, 4) w-first, scale (n, 3) linear, sh (n, k, 3).
    Rotation + uniform scale (+ mirroring) takes a fast exact path. Non-uniform scale or shear
    transforms each splat's covariance and re-fits rotation and scale to it. SH lighting is
    rotated with the rotation part of the matrix.
    """
    mat = np.asarray(matrix, dtype=np.float64)
    a = mat[:3, :3]
    t = mat[:3, 3]
    if np.allclose(a, np.eye(3), rtol=0, atol=1e-12) and not np.any(t):
        return position, rotation, scale, sh

    det = np.linalg.det(a)
    if abs(det) < 1e-30:
        raise ValueError("The transform has zero scale on at least one axis")

    new_pos = (position.astype(np.float64) @ a.T + t).astype(np.float32)

    w, sv, vt = np.linalg.svd(a)
    u = w @ vt  # rotation part (orthogonal, may include a mirror)

    if sv.max() - sv.min() <= 1e-6 * sv.max():
        k = float(sv.mean())
        r = u if det > 0 else -u  # a point mirror leaves an ellipsoid unchanged
        q_r = mat_to_quat(r[None])[0]
        new_rot = quat_mul(q_r, quat_normalize(rotation.astype(np.float64)))
        new_rot[new_rot[:, 0] < 0] *= -1.0
        new_rot = new_rot.astype(np.float32)
        new_scale = (scale.astype(np.float64) * k).astype(np.float32)
    else:
        n = len(position)
        new_rot = np.empty((n, 4), np.float32)
        new_scale = np.empty((n, 3), np.float32)
        for i in range(0, n, chunk):
            q = quat_normalize(rotation[i:i + chunk].astype(np.float64))
            m = quat_to_mat(q) * scale[i:i + chunk].astype(np.float64)[:, None, :]  # R diag(s)
            m = a @ m
            cov = m @ m.transpose(0, 2, 1)
            evals, evecs = np.linalg.eigh(cov)
            flip = np.linalg.det(evecs) < 0
            evecs[flip, :, 0] *= -1.0
            new_rot[i:i + chunk] = mat_to_quat(evecs)
            new_scale[i:i + chunk] = np.sqrt(np.maximum(evals, 0.0))

    new_sh = rotate_sh(sh, u) if sh.shape[1] else sh
    return new_pos, new_rot, new_scale, new_sh
