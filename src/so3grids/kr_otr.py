"""
SPOT: Symmetry Packing Orientation Transport.
FCC lattice over a truncated cube, Knothe-Rosenblatt mapped to O-FZ.
Pure NumPy port of ho2hoFZ_O_FCC.
"""

import math
import numpy as np

from .orientation_ops import ho2qu, qu_std, qu_norm
from .grids import cubochoric_fcc_grid, CU_MAX

SQRT2 = math.sqrt(2.0)
_KAPPA = SQRT2 - 1.0
PHI_LO_O = 0.25 * math.pi
PHI_HI_O = 0.50 * math.pi
C_TOT_O_SECTOR = (math.pi * math.pi) / 384.0
EPS = 1e-15
_BETA0 = SQRT2

_C_LEFT = np.array(
    [
        [
            0.047453237051852566,
            -0.006331582702629438,
            0.000637878399962668,
            -2.3307077034889083e-05,
            3.6996838279462817e-06,
            -8.304101202704694e-08,
            2.000914132342378e-08,
            -2.727698494495133e-10,
            1.0430832870903331e-10,
        ],
        [
            -0.024116600775404777,
            0.020197403368641856,
            -0.003159595738665028,
            0.00012617224069805778,
            -3.491410882567933e-05,
            4.952831545926557e-07,
            -2.793244230778757e-07,
            7.936744764801877e-10,
            -1.92994132067333e-09,
        ],
        [
            -0.12864277576489147,
            -0.014595855267684619,
            0.0045782036275230364,
            -0.00012866265386118545,
            0.00013888432803812773,
            1.0004787575397213e-06,
            1.7784706360515206e-06,
            2.8746272824600837e-08,
            1.662381141008372e-08,
        ],
        [
            0.06854997628429998,
            0.0028392812545379484,
            0.0004759872037685191,
            -0.0004916146983315775,
            -0.0003072167117727139,
            -1.8773917645268276e-05,
            -7.011647766920342e-06,
            -3.564048173898984e-07,
            -1.0958513325162026e-07,
        ],
        [
            -0.018281130109020313,
            -0.019741744302077636,
            -0.006854479041325471,
            0.001454092116748199,
            0.00044201275143979156,
            8.541945600733342e-05,
            2.0151561240631631e-05,
            1.6188675924648987e-06,
            2.0596481011159467e-07,
        ],
    ]
)

_A_L = np.array(
    [
        0.972852840588069,
        0.19114256303868526,
        -0.07200597429184963,
        0.0019036882372386453,
        -6.90762808742289e-05,
        -3.541269544600796e-05,
        1.2802239724117446e-06,
        -4.353221441400241e-08,
        -5.969310864624526e-09,
    ]
)
_B_L = np.array(
    [
        1.0,
        0.003306117640028675,
        -0.08447285894067914,
        0.010338177449608622,
        -0.0007327163426372906,
        -4.420643674300553e-06,
        3.672842561317652e-06,
        -3.147154560490602e-07,
        1.105314525177379e-08,
    ]
)
_A_R = np.array(
    [
        1.3707109341917165,
        0.1947432679225177,
        0.007269980754321227,
        0.0007151827313080849,
        -5.174273157437798e-05,
        -5.3091738401265805e-06,
        -1.659001355271721e-07,
        2.8004315443311014e-09,
        3.284693250980296e-10,
    ]
)
_B_R = np.array(
    [
        1.0,
        -0.0017419236794533773,
        0.002750778936592661,
        0.0007074471694800329,
        -6.934266776154665e-05,
        -7.729908914691581e-07,
    ]
)
_U_BREAK = 0.5667905347333297

_GL16_X = np.array(
    [
        -0.9894009349916499,
        -0.9445750230732326,
        -0.8656312023878317,
        -0.7554044083550031,
        -0.6178762444026437,
        -0.4580167776572274,
        -0.2816035507792589,
        -0.09501250983763744,
        0.09501250983763744,
        0.2816035507792589,
        0.4580167776572274,
        0.6178762444026437,
        0.7554044083550031,
        0.8656312023878317,
        0.9445750230732326,
        0.9894009349916499,
    ]
)
_GL16_W = np.array(
    [
        0.027152459411754095,
        0.06225352393864789,
        0.09515851168249278,
        0.12462897125553387,
        0.14959598881657673,
        0.16915651939500254,
        0.1826034150449236,
        0.1894506104550685,
        0.1894506104550685,
        0.1826034150449236,
        0.16915651939500254,
        0.14959598881657673,
        0.12462897125553387,
        0.09515851168249278,
        0.06225352393864789,
        0.027152459411754095,
    ]
)


def _nearest_odd_int(x: float) -> int:
    k = int(round((x - 1.0) / 2.0))
    cand0 = 2 * k + 1
    cand1 = cand0 + 2 if x >= cand0 else cand0 - 2
    return cand0 if abs(cand0 - x) <= abs(cand1 - x) else cand1


def beta_fcc(h: int) -> float:
    x = (1.0 + SQRT2) * (h + 0.5)
    m = _nearest_odd_int(x)
    return m / (h + 0.5) - 1.0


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


def _gl16_integrate_scalar(func, a: float, b: float) -> float:
    """Gauss-Legendre 16-point quadrature on [a, b]."""
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    xa = half * _GL16_X + mid
    wa = half * _GL16_W
    return np.sum(func(xa) * wa)


def _rho3_from_c(c: np.ndarray) -> np.ndarray:
    c = np.maximum(c, EPS)
    return 1.5 * (np.arctan(1.0 / c) - c / (1.0 + c * c))


def _R_from_c(c: np.ndarray) -> np.ndarray:
    return np.maximum(_rho3_from_c(c), 0.0) ** (1.0 / 3.0)


def _theta_max_O(phi: np.ndarray) -> np.ndarray:
    return np.arctan(1.0 / np.maximum(np.sin(phi), EPS))


def _theta_switch_O(phi: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.cos(phi) + np.sin(phi), EPS)
    return np.atan2(SQRT2, denom)


def _c_O_components(theta: np.ndarray, phi: np.ndarray):
    c_max = (1.0 / _KAPPA) * np.cos(theta)
    c_sum = np.cos(theta) + np.sin(theta) * (np.cos(phi) + np.sin(phi))
    return c_max, c_sum


def _phi_break_src(beta: np.ndarray) -> np.ndarray:
    return np.atan2(1.0, beta - 1.0)


def _c_total_src(beta: np.ndarray) -> np.ndarray:
    return 0.5 - ((2.0 - beta) ** 3) / 12.0


def _u_break_src(beta: np.ndarray) -> np.ndarray:
    ctot = _c_total_src(beta)
    return (ctot - 0.5 * (beta - 1.0)) / np.maximum(ctot, EPS)


def _left_t_from_phi(phi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    phib = _phi_break_src(beta)
    return 2.0 * (phi - PHI_LO_O) / np.maximum(phib - PHI_LO_O, EPS) - 1.0


def _w_left_src(phi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    delta = beta - _BETA0
    t = np.clip(_left_t_from_phi(phi, beta), -1.0, 1.0)
    T = [np.ones_like(t)]
    if _C_LEFT.shape[1] > 1:
        T.append(t)
        for _ in range(1, _C_LEFT.shape[1] - 1):
            T.append(2.0 * t * T[-1] - T[-2])
    poly = np.zeros_like(t)
    delta_pow = np.ones_like(t)
    for k in range(_C_LEFT.shape[0]):
        s = sum(_C_LEFT[k, j] * T[j] for j in range(_C_LEFT.shape[1]))
        poly = poly + delta_pow * s
        delta_pow = delta_pow * delta
    w = 0.5 * (1.0 + t) + (1.0 - t * t) * poly
    return np.clip(w, 0.0, 1.0)


def _w_right_src(phi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.clip(
        1.0 - np.cos(phi) / (np.maximum(np.sin(phi), EPS) * (beta - 1.0)), 0.0, 1.0
    )


def _u_src_tc_fcc(phi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    phib = _phi_break_src(beta)
    ub = _u_break_src(beta)
    u = np.empty_like(phi)
    left = phi <= phib
    u[left] = ub[left] * _w_left_src(phi[left], beta[left])
    wr = _w_right_src(phi[~left], beta[~left])
    u[~left] = ub[~left] + (1.0 - ub[~left]) * wr
    return np.clip(u, 0.0, 1.0)


def _theta_switch_src(phi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    sphi = np.maximum(np.cos(phi) + np.sin(phi), EPS)
    return np.arctan(beta / sphi)


def _F_sum_src(tan_theta: np.ndarray, sphi: np.ndarray) -> np.ndarray:
    q = 1.0 + sphi * tan_theta
    return (-1.0 / q + 0.5 / (q * q)) / (sphi * sphi)


def _R_src_tc_unit(theta: np.ndarray, phi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    sphi = np.cos(phi) + np.sin(phi)
    r_cube = 1.0 / np.maximum(np.cos(theta), EPS)
    r_cut = (1.0 + beta) / np.maximum(np.cos(theta) + np.sin(theta) * sphi, EPS)
    return np.minimum(r_cube, r_cut)


def _A_src_tc_unit(phi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    ths = _theta_switch_src(phi, beta)
    thh = _theta_max_O(phi)
    tmax = np.tan(thh)
    ts = np.tan(ths)
    sphi = np.maximum(np.cos(phi) + np.sin(phi), EPS)
    only_cube = ths >= thh
    A = np.empty_like(phi)
    A[only_cube] = 0.5 * tmax[only_cube] * tmax[only_cube]
    mask = ~only_cube
    A1 = 0.5 * ts[mask] * ts[mask]
    A2 = ((1.0 + beta[mask]) ** 3) * (
        _F_sum_src(tmax[mask], sphi[mask]) - _F_sum_src(ts[mask], sphi[mask])
    )
    A[mask] = A1 + A2
    return np.maximum(A, EPS)


def _G_src_tc_unit(theta: np.ndarray, phi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    ths = _theta_switch_src(phi, beta)
    sphi = np.maximum(np.cos(phi) + np.sin(phi), EPS)
    G = np.empty_like(theta)
    cube = theta <= ths
    G[cube] = 0.5 * np.tan(theta[cube]) ** 2
    mask = ~cube
    ts = np.tan(ths[mask])
    tt = np.tan(theta[mask])
    G1 = 0.5 * ts * ts
    G2 = ((1.0 + beta[mask]) ** 3) * (
        _F_sum_src(tt, sphi[mask]) - _F_sum_src(ts, sphi[mask])
    )
    G[mask] = G1 + G2
    return np.maximum(G, 0.0)


def _u_to_t_piece(u: np.ndarray, u0: float, u1: float) -> np.ndarray:
    return 2.0 * (u - u0) / (u1 - u0) - 1.0


def _phi_and_dphi_du_from_pade_piece(u: np.ndarray):
    u = np.clip(u, 0.0, 1.0)
    use_left = u <= _U_BREAK
    phi = np.empty_like(u)
    dphi_du = np.empty_like(u)
    if np.any(use_left):
        uu = u[use_left]
        t = _u_to_t_piece(uu, 0.0, _U_BREAK)
        P, dPdt = _cheb_T_value_deriv(_A_L, t)
        d = _B_L.copy()
        d[0] = 0.0
        Q0, dQdt = _cheb_T_value_deriv(d, t)
        Q = 1.0 + Q0
        phi[use_left] = P / Q
        dphi_du[use_left] = np.maximum(
            (2.0 / _U_BREAK) * (dPdt * Q - P * dQdt) / (Q * Q), EPS
        )
    if np.any(~use_left):
        uu = u[~use_left]
        t = _u_to_t_piece(uu, _U_BREAK, 1.0)
        P, dPdt = _cheb_T_value_deriv(_A_R, t)
        d = _B_R.copy()
        d[0] = 0.0
        Q0, dQdt = _cheb_T_value_deriv(d, t)
        Q = 1.0 + Q0
        phi[~use_left] = P / Q
        dphi_du[~use_left] = np.maximum(
            (2.0 / (1.0 - _U_BREAK)) * (dPdt * Q - P * dQdt) / (Q * Q), EPS
        )
    phi = np.clip(phi, PHI_LO_O, PHI_HI_O)
    return phi, dphi_du


def _f_pc(th: np.ndarray) -> np.ndarray:
    cmax = (1.0 / _KAPPA) * np.cos(th)
    return _rho3_from_c(cmax) * np.sin(th)


def _G_tar_O(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    ths = _theta_switch_O(phi)
    thh = _theta_max_O(phi)

    G = np.empty_like(theta)
    only_pc = ths >= thh
    if np.any(only_pc):
        th_vals = theta[only_pc]
        G[only_pc] = np.array(
            [_gl16_integrate_scalar(_f_pc, 0.0, float(th)) for th in th_vals]
        )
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
            G_loc[pc_branch] = np.array(
                [_gl16_integrate_scalar(_f_pc, 0.0, float(th)) for th in thp[pc_branch]]
            )
        if np.any(sum_branch):
            thp2 = thp[sum_branch]
            ths2 = ths_loc[sum_branch]
            G_loc[sum_branch] = np.array(
                [
                    _gl16_integrate_scalar(_f_pc, 0.0, float(ths2[i]))
                    + _gl16_integrate_scalar(
                        lambda t: _rho3_from_c(np.cos(t) + np.sin(t) * trig_phi[i])
                        * np.sin(t),
                        float(ths2[i]),
                        float(thp2[i]),
                    )
                    for i in range(len(thp2))
                ]
            )
        G[mask] = G_loc
    return G


def _cu2ho_O_FCC(cu: np.ndarray, h: int, newton_iters: int = 8) -> np.ndarray:
    beta = beta_fcc(h)
    v0 = cu.astype(np.float64).copy()
    sgn = np.sign(v0)
    sgn[sgn == 0] = 1.0
    v = np.abs(v0)
    idxs = np.argsort(v, axis=-1)
    v_sorted = np.take_along_axis(v, idxs, axis=-1)
    x, y, z = v_sorted[..., 0], v_sorted[..., 1], v_sorted[..., 2]
    r = np.linalg.norm(v_sorted, axis=-1)
    r_safe = np.maximum(r, np.finfo(float).tiny)
    ct = np.where(r > 0, np.clip(z / r_safe, -1.0, 1.0), 1.0)
    th = np.arccos(ct)
    ph = np.arctan2(y, x)
    beta_full = np.full_like(ph, beta)
    u_src = _u_src_tc_fcc(ph, beta_full)
    ph_p, dphi_du = _phi_and_dphi_du_from_pade_piece(u_src)
    A_tar = np.maximum(C_TOT_O_SECTOR / dphi_du, EPS)
    A_src = _A_src_tc_unit(ph, beta_full)
    G_src = _G_src_tc_unit(th, ph, beta_full)
    y_src = np.clip(G_src / A_src, 0.0, 1.0)
    th_hi_tar = _theta_max_O(ph_p)
    th_p = np.arccos(np.clip(1.0 - y_src * (1.0 - np.cos(th_hi_tar)), -1.0, 1.0))
    for _ in range(newton_iters):
        th_p = np.clip(th_p, 0.0, th_hi_tar)
        G = _G_tar_O(th_p, ph_p)
        Gn = np.clip(G / A_tar, 0.0, 1.0)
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
    R_src_phys = CU_MAX * _R_src_tc_unit(th, ph, beta_full)
    cmax, csum = _c_O_components(th_p, ph_p)
    rho = _R_from_c(np.maximum(cmax, csum))
    r_p = rho * (r / np.maximum(R_src_phys, EPS))
    st, ct = np.sin(th_p), np.cos(th_p)
    cp, sp = np.cos(ph_p), np.sin(ph_p)
    mapped_sorted = np.stack([r_p * st * cp, r_p * st * sp, r_p * ct], axis=-1)
    inv_idx = np.empty_like(idxs)
    np.put_along_axis(inv_idx, idxs, np.arange(3), axis=-1)
    mapped = np.take_along_axis(mapped_sorted, inv_idx, axis=-1)
    mapped = mapped * sgn
    return mapped


def kr_grid_spot(h: int) -> np.ndarray:
    """SPOT grid: FCC truncated cube -> O-FZ quaternions."""
    cu = cubochoric_fcc_grid(h)
    beta = beta_fcc(h)
    tau = CU_MAX * (1.0 + beta)
    keep = np.sum(np.abs(cu), axis=-1) <= (tau + 1e-12)
    cu_tc = cu[keep]
    ho = _cu2ho_O_FCC(cu_tc, h)
    qu = qu_std(qu_norm(ho2qu(ho)))
    return qu
