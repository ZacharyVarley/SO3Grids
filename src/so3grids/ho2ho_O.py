"""
ho2ho_O: Homochoric ball → O-FZ homochoric (fitted KR map).
Cube source → homochoric ball → O-FZ.
Pure NumPy port of mappings/ho2hoFZ_O.py.
"""

import math
import numpy as np

from .orientation_ops import ho2qu, qu_std, qu_norm

H_MAX = (3.0 * math.pi / 4.0) ** (1.0 / 3.0)
PHI_LO_O = 0.25 * math.pi
PHI_HI_O = 0.50 * math.pi
C_TOT_O_SECTOR = (math.pi * math.pi) / 384.0
EPS = 1e-15
_KAPPA = math.sqrt(2.0) - 1.0
U_BREAK = 0.5667905347333297

_A_L = np.array([0.972852840588069, 0.19114256303868526, -0.07200597429184963,
                 0.0019036882372386453, -6.90762808742289e-05, -3.541269544600796e-05,
                 1.2802239724117446e-06, -4.353221441400241e-08, -5.969310864624526e-09])
_B_L = np.array([1.0, 0.003306117640028675, -0.08447285894067914, 0.010338177449608622,
                 -0.0007327163426372906, -4.420643674300553e-06, 3.672842561317652e-06,
                 -3.147154560490602e-07, 1.105314525177379e-08])
_A_R = np.array([1.3707109341917165, 0.1947432679225177, 0.007269980754321227,
                 0.0007151827313080849, -5.174273157437798e-05, -5.3091738401265805e-06,
                 -1.659001355271721e-07, 2.8004315443311014e-09, 3.284693250980296e-10])
_B_R = np.array([1.0, -0.0017419236794533773, 0.002750778936592661, 0.0007074471694800329,
                 -6.934266776154665e-05, -7.729908914691581e-07])

_GL16_X = np.array([-0.9894009349916499, -0.9445750230732326, -0.8656312023878317,
                    -0.7554044083550031, -0.6178762444026437, -0.4580167776572274,
                    -0.2816035507792589, -0.09501250983763744, 0.09501250983763744,
                    0.2816035507792589, 0.4580167776572274, 0.6178762444026437,
                    0.7554044083550031, 0.8656312023878317, 0.9445750230732326,
                    0.9894009349916499])
_GL16_W = np.array([0.027152459411754095, 0.06225352393864789, 0.09515851168249278,
                    0.12462897125553387, 0.14959598881657673, 0.16915651939500254,
                    0.1826034150449236, 0.1894506104550685, 0.1894506104550685,
                    0.1826034150449236, 0.16915651939500254, 0.14959598881657673,
                    0.12462897125553387, 0.09515851168249278, 0.06225352393864789,
                    0.027152459411754095])


def _cheb_T_value(coeffs: np.ndarray, t: np.ndarray) -> np.ndarray:
    n = len(coeffs) - 1
    if n < 0:
        return np.zeros_like(t)
    if n == 0:
        return np.full_like(t, coeffs[0])
    b1, b2 = np.zeros_like(t), np.zeros_like(t)
    for k in range(n, 0, -1):
        b0 = 2.0 * t * b1 - b2 + coeffs[k]
        b2, b1 = b1, b0
    return t * b1 - b2 + coeffs[0]


def _cheb_T_value_deriv(coeffs: np.ndarray, t: np.ndarray):
    f = _cheb_T_value(coeffs, t)
    n = len(coeffs) - 1
    if n <= 0:
        return f, np.zeros_like(t)
    c = np.array([(j + 1) * coeffs[j + 1] for j in range(n)])
    U0 = np.ones_like(t)
    if n == 1:
        return f, c[0] * U0
    U1 = 2.0 * t
    d = c[0] * U0 + c[1] * U1
    Ukm2, Ukm1 = U0, U1
    for j in range(2, n):
        Uk = 2.0 * t * Ukm1 - Ukm2
        d = d + c[j] * Uk
        Ukm2, Ukm1 = Ukm1, Uk
    return f, d


def _gl16_scalar(func, a: float, b: float) -> float:
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    xa = half * _GL16_X + mid
    return np.sum(func(xa) * half * _GL16_W)


def _rho3_from_c(c: np.ndarray) -> np.ndarray:
    c = np.maximum(c, EPS)
    return 1.5 * (np.arctan(1.0 / c) - c / (1.0 + c * c))


def _theta_max_O(phi: np.ndarray) -> np.ndarray:
    return np.arctan(1.0 / np.maximum(np.sin(phi), EPS))


def _theta_switch_O(phi: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.cos(phi) + np.sin(phi), EPS)
    return np.arctan(np.sqrt(2.0) / denom)


def _c_O_components(theta: np.ndarray, phi: np.ndarray):
    c_max = (1.0 / _KAPPA) * np.cos(theta)
    c_sum = np.cos(theta) + np.sin(theta) * (np.cos(phi) + np.sin(phi))
    return c_max, c_sum


def _C_src_phi_O(phi: np.ndarray) -> np.ndarray:
    """Source azimuthal CDF: integral of (1 - cos(theta_max(psi))) from phi_lo to phi."""
    def A_src(psi):
        thh = _theta_max_O(psi)
        return 1.0 - np.cos(thh)
    out = np.empty_like(phi)
    for i in range(phi.size):
        out.flat[i] = _gl16_scalar(A_src, PHI_LO_O, float(phi.flat[i]))
    return out


def _phi_and_dphi_du_from_pade(u: np.ndarray):
    u = np.clip(u, 0.0, 1.0)
    use_left = u <= U_BREAK
    phi = np.empty_like(u)
    dphi_du = np.empty_like(u)
    if np.any(use_left):
        uu = u[use_left]
        t = 2.0 * (uu - 0.0) / (U_BREAK - 0.0) - 1.0
        P, dPdt = _cheb_T_value_deriv(_A_L, t)
        d = _B_L.copy()
        d[0] = 0.0
        Q0, dQdt = _cheb_T_value_deriv(d, t)
        Q = 1.0 + Q0
        phi[use_left] = P / Q
        dphi_du[use_left] = np.maximum((2.0 / U_BREAK) * (dPdt * Q - P * dQdt) / (Q * Q), EPS)
    if np.any(~use_left):
        uu = u[~use_left]
        t = 2.0 * (uu - U_BREAK) / (1.0 - U_BREAK) - 1.0
        P, dPdt = _cheb_T_value_deriv(_A_R, t)
        d = _B_R.copy()
        d[0] = 0.0
        Q0, dQdt = _cheb_T_value_deriv(d, t)
        Q = 1.0 + Q0
        phi[~use_left] = P / Q
        dphi_du[~use_left] = np.maximum((2.0 / (1.0 - U_BREAK)) * (dPdt * Q - P * dQdt) / (Q * Q), EPS)
    phi = np.clip(phi, PHI_LO_O, PHI_HI_O)
    return phi, dphi_du


def _G_tar_O(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Target polar CDF G(theta'; phi')."""
    ths = _theta_switch_O(phi)
    thh = _theta_max_O(phi)

    def f_pc(th):
        cmax = (1.0 / _KAPPA) * np.cos(th)
        return _rho3_from_c(cmax) * np.sin(th)

    G = np.empty_like(theta)
    only_pc = ths >= thh
    if np.any(only_pc):
        th_vals = theta[only_pc]
        G[only_pc] = np.array([_gl16_scalar(f_pc, 0.0, float(th)) for th in th_vals])
    mask = ~only_pc
    if np.any(mask):
        thp = theta[mask]
        ths_loc = ths[mask]
        phi_loc = phi[mask]
        trig_phi = np.cos(phi_loc) + np.sin(phi_loc)
        pc_branch = thp <= ths_loc
        sum_branch = ~pc_branch
        G_loc = np.empty_like(thp)
        if np.any(pc_branch):
            G_loc[pc_branch] = np.array([_gl16_scalar(f_pc, 0.0, float(th)) for th in thp[pc_branch]])
        if np.any(sum_branch):
            thp2 = thp[sum_branch]
            ths2 = ths_loc[sum_branch]
            G_loc[sum_branch] = np.array([
                _gl16_scalar(f_pc, 0.0, float(ths2[i]))
                + _gl16_scalar(
                    lambda t: _rho3_from_c(np.cos(t) + np.sin(t) * trig_phi[i]) * np.sin(t),
                    float(ths2[i]), float(thp2[i]))
                for i in range(len(thp2))
            ])
        G[mask] = G_loc
    return G


def ho2ho_O(ho: np.ndarray, newton_iters: int = 8) -> np.ndarray:
    """Map homochoric ball → O-FZ homochoric (fitted KR)."""
    ho = np.asarray(ho, dtype=np.float64).copy()
    sgn = np.sign(ho)
    sgn[sgn == 0] = 1.0
    v = np.abs(ho)
    idxs = np.argsort(v, axis=-1)
    v_sorted = np.take_along_axis(v, idxs, axis=-1)
    x, y, z = v_sorted[..., 0], v_sorted[..., 1], v_sorted[..., 2]
    r = np.linalg.norm(v_sorted, axis=-1)
    r_safe = np.maximum(r, np.finfo(float).tiny)
    ct = np.where(r > 0, np.clip(z / r_safe, -1.0, 1.0), 1.0)
    th = np.arccos(ct)
    ph = np.arctan2(y, x)

    C_hi = _C_src_phi_O(np.array([PHI_HI_O]))[0]
    u_src = np.clip(_C_src_phi_O(ph) / C_hi, 0.0, 1.0)
    ph_p, dphi_du = _phi_and_dphi_du_from_pade(u_src)
    A_tar = np.maximum(C_TOT_O_SECTOR / dphi_du, EPS)

    th_hi_src = _theta_max_O(ph)
    denom = np.maximum(1.0 - np.cos(th_hi_src), 1e-12)
    y_src = np.clip((1.0 - np.cos(th)) / denom, 0.0, 1.0)

    th_hi_tar = _theta_max_O(ph_p)
    th_p = np.arccos(np.clip(1.0 - y_src * (1.0 - np.cos(th_hi_tar)), -1.0, 1.0))

    for _ in range(newton_iters):
        th_p = np.clip(th_p, 0.0, th_hi_tar)
        Gn = np.clip(_G_tar_O(th_p, ph_p) / A_tar, 0.0, 1.0)
        cmax, csum = _c_O_components(th_p, ph_p)
        c_act = np.maximum(np.maximum(cmax, csum), EPS)
        fn = np.maximum(_rho3_from_c(c_act) * np.sin(th_p) / A_tar, EPS)
        step = (Gn - y_src) / fn
        th_new = th_p - step
        big = np.abs(step) > 0.25
        th_new = np.where(big, 0.75 * th_p + 0.25 * th_new, th_new)
        th_new = np.clip(th_new, 0.0, th_hi_tar)
        if np.max(np.abs(th_new - th_p)) < 1e-12:
            th_p = th_new
            break
        th_p = th_new

    cmax, csum = _c_O_components(th_p, ph_p)
    rho = np.maximum(_rho3_from_c(np.maximum(cmax, csum)), 0.0) ** (1.0 / 3.0)
    r_p = rho * (r / H_MAX)
    st, ct = np.sin(th_p), np.cos(th_p)
    cp, sp = np.cos(ph_p), np.sin(ph_p)
    mapped_sorted = np.stack([r_p * st * cp, r_p * st * sp, r_p * ct], axis=-1)
    inv_idx = np.empty_like(idxs)
    np.put_along_axis(inv_idx, idxs, np.arange(3), axis=-1)
    mapped = np.take_along_axis(mapped_sorted, inv_idx, axis=-1)
    return mapped * sgn
