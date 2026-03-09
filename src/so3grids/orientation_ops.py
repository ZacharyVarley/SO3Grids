"""
Pure NumPy orientation conversion utilities.
Quaternions use (w, x, y, z) convention.
"""

import numpy as np


def qu_std(qu: np.ndarray) -> np.ndarray:
    """Standardize unit quaternion to have non-negative real part."""
    out = np.where(qu[..., 0:1] >= 0, qu, -qu)
    return np.ascontiguousarray(out)


def qu_norm(qu: np.ndarray) -> np.ndarray:
    """Normalize quaternions to unit norm."""
    n = np.linalg.norm(qu, axis=-1, keepdims=True)
    n = np.maximum(n, 1e-12)
    return qu / n


def qu_prod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion multiplication (w, x, y, z). Broadcasting supported."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    out = np.stack([ow, ox, oy, oz], axis=-1)
    return qu_std(out)


def om2qu(matrix: np.ndarray) -> np.ndarray:
    """Convert rotation matrices (..., 3, 3) to quaternions (..., 4)."""
    shape = matrix.shape[:-2]
    m = matrix.reshape(-1, 3, 3).astype(np.float64)
    m00, m11, m22 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    m01, m02, m12 = m[:, 0, 1], m[:, 0, 2], m[:, 1, 2]
    m20, m21, m10 = m[:, 2, 0], m[:, 2, 1], m[:, 1, 0]

    mask_A = m22 < 0
    mask_B = m00 > m11
    mask_C = m00 < -m11
    branch_1 = mask_A & mask_B
    branch_2 = mask_A & ~mask_B
    branch_3 = ~mask_A & mask_C
    branch_4 = ~mask_A & ~mask_C

    t1 = np.maximum(1 + m00 - m11 - m22, 1e-18)
    t2 = np.maximum(1 - m00 + m11 - m22, 1e-18)
    t3 = np.maximum(1 - m00 - m11 + m22, 1e-18)
    t4 = np.maximum(1 + m00 + m11 + m22, 1e-18)
    r1 = 0.5 / np.sqrt(t1)
    r2 = 0.5 / np.sqrt(t2)
    r3 = 0.5 / np.sqrt(t3)
    r4 = 0.5 / np.sqrt(t4)

    qu = np.empty((m.shape[0], 4), dtype=np.float64)
    qu[branch_1, 0] = (m12 - m21)[branch_1] * r1[branch_1]
    qu[branch_1, 1] = t1[branch_1] * r1[branch_1]
    qu[branch_1, 2] = (m01 + m10)[branch_1] * r1[branch_1]
    qu[branch_1, 3] = (m20 + m02)[branch_1] * r1[branch_1]

    qu[branch_2, 0] = (m20 - m02)[branch_2] * r2[branch_2]
    qu[branch_2, 1] = (m01 + m10)[branch_2] * r2[branch_2]
    qu[branch_2, 2] = t2[branch_2] * r2[branch_2]
    qu[branch_2, 3] = (m12 + m21)[branch_2] * r2[branch_2]

    qu[branch_3, 0] = (m01 - m10)[branch_3] * r3[branch_3]
    qu[branch_3, 1] = (m20 + m02)[branch_3] * r3[branch_3]
    qu[branch_3, 2] = (m12 + m21)[branch_3] * r3[branch_3]
    qu[branch_3, 3] = t3[branch_3] * r3[branch_3]

    qu[branch_4, 0] = t4[branch_4] * r4[branch_4]
    qu[branch_4, 1] = (m12 - m21)[branch_4] * r4[branch_4]
    qu[branch_4, 2] = (m20 - m02)[branch_4] * r4[branch_4]
    qu[branch_4, 3] = (m01 - m10)[branch_4] * r4[branch_4]

    qu[:, 0] = np.abs(qu[:, 0])
    qu[:, 1] = np.copysign(qu[:, 1], m21 - m12)
    qu[:, 2] = np.copysign(qu[:, 2], m02 - m20)
    qu[:, 3] = np.copysign(qu[:, 3], m10 - m01)

    return qu.reshape(shape + (4,))


def cu2ho(cu: np.ndarray) -> np.ndarray:
    """Cubochoric to homochoric vector conversion."""
    cu = np.asarray(cu, dtype=np.float64)
    indices = np.argsort(np.abs(cu), axis=-1)
    sorted_cu = np.take_along_axis(cu, indices, axis=-1)
    s, m, b = sorted_cu[..., 0], sorted_cu[..., 1], sorted_cu[..., 2]

    m_safe = np.maximum(np.abs(m), 1e-15)
    b_safe = np.maximum(np.abs(b), 1e-15)
    trig_arg = s * np.pi / (12.0 * m_safe)
    trig_arg = np.where(np.isfinite(trig_arg), trig_arg, 0)

    cos_t = np.cos(trig_arg)
    denom = cos_t - np.sqrt(2)
    denom = np.where(np.abs(denom) < 1e-14, 1e-14 * np.sign(denom), denom)
    denom2 = np.sqrt(np.maximum(-cos_t + np.sqrt(2), 1e-14))

    factor_xy = (
        2 ** (1 / 12)
        * 3 ** (1 / 3)
        * m_safe
        * np.sqrt(
            np.maximum(
                (4 * b_safe**2 * (cos_t - np.sqrt(2))
                 + np.sqrt(2) * m_safe**2 * (-2 * np.sqrt(2) * cos_t + 3))
                / denom,
                1e-30,
            )
        )
        / (np.pi ** (1 / 3) * b_safe * denom2)
    )
    factor_xy = np.where(np.isfinite(factor_xy), factor_xy, 0)

    x_s3 = factor_xy * np.sin(trig_arg)
    y_s3 = factor_xy * 2**-0.5 * (np.sqrt(2) * cos_t - 1)
    z_s3 = (
        2 * 6 ** (1 / 3) * b_safe**2 * (cos_t - np.sqrt(2))
        + 2 ** (5 / 6)
        * 3 ** (1 / 3)
        * m_safe**2
        * (-2 * np.sqrt(2) * cos_t + 3)
    ) / (2 * np.pi ** (1 / 3) * b_safe * denom)
    z_s3 = np.where(np.isfinite(z_s3), z_s3, 0)

    ho_sorted = np.stack([x_s3, y_s3, z_s3], axis=-1)
    ho = np.empty_like(cu)
    np.put_along_axis(ho, indices, ho_sorted, axis=-1)
    ho = np.where(np.isfinite(ho), ho, 0)
    ho = np.copysign(ho, cu)
    return ho


def ho2cu(ho: np.ndarray) -> np.ndarray:
    """Homochoric to cubochoric vector conversion."""
    ho = np.asarray(ho, dtype=np.float64)
    indices = np.argsort(np.abs(ho), axis=-1)
    sorted_ho = np.take_along_axis(ho, indices, axis=-1)
    x_s3, y_s3, z_s3 = np.abs(sorted_ho[..., 0]), np.abs(sorted_ho[..., 1]), np.abs(sorted_ho[..., 2])

    r_s = np.linalg.norm(ho, axis=-1)
    r_s = np.maximum(r_s, 1e-15)
    z_s3 = np.maximum(z_s3, 1e-15)
    prefactor_xy = np.sqrt(2 * r_s / (r_s + z_s3))
    x_s2 = x_s3 * prefactor_xy
    y_s2 = y_s3 * prefactor_xy
    z_s2 = 0.5 * np.pi * np.sqrt(1 / 6) * r_s

    inner = np.sqrt(x_s2**2 + y_s2 * (np.sqrt(x_s2**2 + 2 * y_s2**2) + 2 * y_s2))
    prefactor_xy_s2 = (np.pi / 6) ** 0.5 * inner / np.sqrt(2)
    prefactor_xy_s2 = np.maximum(prefactor_xy_s2, 1e-15)

    arg = (x_s2**2 + y_s2 * np.sqrt(x_s2**2 + 2 * y_s2**2)) / (np.sqrt(2) * (x_s2**2 + y_s2**2 + 1e-15))
    arg = np.clip(arg, -1.0, 1.0)
    x_s1 = (prefactor_xy_s2 * 12.0 * np.sign(x_s2) / np.pi) * np.arccos(arg)
    y_s1 = prefactor_xy_s2 * np.sign(y_s2)

    cu_sorted = np.stack([x_s1, y_s1, z_s2], axis=-1)
    cu = np.empty_like(ho)
    np.put_along_axis(cu, indices, cu_sorted, axis=-1)
    cu /= (np.pi / 6) ** (1 / 6)
    cu = np.copysign(cu, ho)
    cu = np.where(np.isfinite(cu), cu, 0)
    return cu


def ho2ax(ho: np.ndarray) -> np.ndarray:
    """Homochoric to axis-angle (x, y, z, angle)."""
    ho = np.asarray(ho, dtype=np.float64)
    ho_norm_sq = np.sum(ho**2, axis=-1)
    fit = np.array([
        1.0, -0.5, -0.025, -0.00391, -8.93e-4, 3.12e-5,
        -4.40e-4, 3.97e-4, -2.64e-4, 9.12e-5, -1.49e-5,
    ], dtype=np.float64)
    s = np.polyval(fit[::-1], ho_norm_sq)
    w = 2.0 * np.arccos(np.clip(s, -1.0, 1.0))
    unit = ho / np.maximum(np.sqrt(ho_norm_sq)[..., None], 1e-12)
    ax = np.concatenate([unit, w[..., None]], axis=-1)
    ax[ho_norm_sq < 1e-6] = [0, 0, 1, 0]
    return ax


def ax2qu(ax: np.ndarray) -> np.ndarray:
    """Axis-angle to quaternion."""
    cos_half = np.cos(ax[..., 3] / 2.0)
    sin_half = np.sin(ax[..., 3] / 2.0)
    return np.stack([
        cos_half,
        ax[..., 0] * sin_half,
        ax[..., 1] * sin_half,
        ax[..., 2] * sin_half,
    ], axis=-1)


def ho2qu(ho: np.ndarray) -> np.ndarray:
    """Homochoric to quaternion."""
    return ax2qu(ho2ax(ho))


def qu2ho(qu: np.ndarray) -> np.ndarray:
    """Quaternion to homochoric."""
    qu = np.asarray(qu, dtype=np.float64)
    angle = 2 * np.arccos(np.clip(qu[..., 0], -1.0, 1.0))
    v = qu[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.maximum(n, 1e-12)
    return v / n * (3.0 * (angle - np.sin(angle)) / 4.0) ** (1 / 3)


def cu2qu(cu: np.ndarray) -> np.ndarray:
    """Cubochoric to quaternion."""
    return ho2qu(cu2ho(cu))


def rf2qu(rf: np.ndarray) -> np.ndarray:
    """Rodrigues-Frank vector to quaternion."""
    n = np.linalg.norm(rf, axis=-1, keepdims=True)
    w = 1.0 / np.sqrt(1.0 + n**2)
    return np.concatenate([w, rf * w], axis=-1)
