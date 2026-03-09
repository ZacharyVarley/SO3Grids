"""
Riesz energy E3 and covering radius for SO(3) grids.
Uses torch+pykeops for E3 when available (pip install so3grids[gpu]), else NumPy fallback.
"""

import math
import numpy as np
from scipy.spatial import ConvexHull

from .orientation_ops import qu_prod, qu_std, qu_norm

# Try torch+pykeops for fast E3 (works on CPU or GPU)
_PYKEOPS_AVAILABLE = False
try:
    import torch
    from pykeops.torch import LazyTensor
    _PYKEOPS_AVAILABLE = True
except ImportError:
    pass

# Laue group elements (quaternions w,x,y,z). laue_id 1 = identity only, 11 = O (24 elements)
R2 = 1.0 / math.sqrt(2.0)
LAUE_O = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [R2, 0.0, 0.0, R2],
    [R2, 0.0, 0.0, -R2],
    [0.0, R2, R2, 0.0],
    [0.0, -R2, R2, 0.0],
    [0.5, 0.5, -0.5, 0.5],
    [0.5, 0.5, 0.5, -0.5],
    [0.5, 0.5, -0.5, -0.5],
    [0.5, -0.5, -0.5, -0.5],
    [0.5, -0.5, 0.5, 0.5],
    [0.5, -0.5, 0.5, -0.5],
    [0.5, -0.5, -0.5, 0.5],
    [0.5, 0.5, 0.5, 0.5],
    [R2, R2, 0.0, 0.0],
    [R2, -R2, 0.0, 0.0],
    [R2, 0.0, R2, 0.0],
    [R2, 0.0, -R2, 0.0],
    [0.0, R2, 0.0, R2],
    [0.0, -R2, 0.0, R2],
    [0.0, 0.0, R2, R2],
    [0.0, 0.0, -R2, R2],
], dtype=np.float64)

LAUE_C1 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)


def laue_elements(laue_id: int) -> np.ndarray:
    """Return Laue group elements (identity first)."""
    if laue_id == 1:
        return LAUE_C1
    if laue_id == 11:
        return LAUE_O
    raise ValueError(f"laue_id {laue_id} not supported (use 1 or 11)")


def optimal_constants_S3(N_eff: int):
    """First-order asymptotics on S³. Returns (E1_opt, E2_opt, E3_opt)."""
    E1_opt = 8.0 * N_eff * N_eff / (3.0 * math.pi)
    E2_opt = float(N_eff * N_eff)
    E3_opt = (2.0 * N_eff * N_eff * math.log(max(N_eff, 2))) / (3.0 * math.pi)
    return float(E1_opt), float(E2_opt), float(E3_opt)


def _qu_prod_torch(a, b):
    """Torch quaternion product (w,x,y,z) for E3 path only."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    out = torch.stack([ow, ox, oy, oz], dim=-1)
    return torch.where(out[..., 0:1] >= 0, out, -out)


def _riesz_E3_pykeops(q: np.ndarray, laue_id: int, eps: float = 1e-7) -> float:
    """Fast E3 via pykeops (CPU or GPU). q is numpy, returns float."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_t = torch.from_numpy(np.asarray(q, dtype=np.float64)).to(device)
    q_t = q_t / q_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    q_t = torch.where(q_t[..., 0:1] >= 0, q_t, -q_t)
    ops_np = laue_elements(laue_id)
    ops = torch.from_numpy(ops_np).to(device=device, dtype=torch.float64)
    ops = ops / ops.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    N = q_t.shape[0]
    G = ops.shape[0]
    factor = 2.0 * float(G)
    k3 = 2.0 ** (-1.5)
    q32 = q_t.to(torch.float32)
    ops32 = ops.to(torch.float32)

    Xi = LazyTensor(q32[:, None, :])
    idx = torch.arange(N, device=device, dtype=torch.float32)
    I, J = LazyTensor(idx[:, None, None]), LazyTensor(idx[None, :, None])
    ondiag = 1.0 - ((I - J).abs() > 0)

    S3 = None
    for h_idx in range(G):
        Yh = _qu_prod_torch(q32, ops32[h_idx])
        YH = LazyTensor(Yh[None, :, :])
        c = (Xi * YH).sum(dim=2)
        A = (1.0 - c).relu() + eps
        B = (1.0 + c).relu() + eps
        invA_sqrtA = 1.0 / (A * A.sqrt())
        invB_sqrtB = 1.0 / (B * B.sqrt())
        m_plus = (1.0 - ondiag) if h_idx == 0 else 1.0
        t3 = k3 * (m_plus * invA_sqrtA + invB_sqrtB)
        S3 = t3 if S3 is None else (S3 + t3)

    E3 = float((factor * S3.sum(dim=1).sum()).item())
    return E3


def riesz_energy_E3(q: np.ndarray, laue_id: int, eps: float = 1e-9) -> float:
    """
    Riesz s=3 energy over Laue group orbit.
    q: (N, 4) unit quaternions in FZ.
    laue_id: 1 (SO3) or 11 (O-FZ).
    Uses torch+pykeops when available (pip install so3grids[gpu]), else NumPy.
    """
    if _PYKEOPS_AVAILABLE:
        return _riesz_E3_pykeops(q, laue_id, eps=1e-7)

    q = np.asarray(q, dtype=np.float64)
    q = qu_norm(qu_std(q))
    N = q.shape[0]
    ops = laue_elements(laue_id)
    G = ops.shape[0]
    factor = 2.0 * float(G)
    k3 = 2.0 ** (-1.5)

    E3_total = 0.0
    for h_idx in range(G):
        op = ops[h_idx]
        Yh = qu_prod(q, op[None, :])
        c = np.dot(q, Yh.T)
        A = np.maximum(1.0 - c, eps)
        B = np.maximum(1.0 + c, eps)
        invA_sqrtA = 1.0 / (A * np.sqrt(A))
        invB_sqrtB = 1.0 / (B * np.sqrt(B))
        if h_idx == 0:
            np.fill_diagonal(invA_sqrtA, 0.0)
        t3 = k3 * (invA_sqrtA + invB_sqrtB)
        E3_total += np.sum(t3)

    return float(factor * E3_total)


def covering_radius_star_deg(N: int) -> float:
    """Asymptotic optimal covering radius (degrees) for N points on SO(3)."""
    Nfp = float(N)
    out = (
        1.889832101454757e00 * Nfp ** (-1.0 / 3)
        + 5.739307635124498e-01 * Nfp ** (-1.0)
        + 5.810692175392054e-01 * Nfp ** (-5.0 / 3)
        + 8.597894141163933e-01 * Nfp ** (-7.0 / 3)
        + 1.490131881944242e00 * Nfp ** (-3.0)
        + 2.791922498626377e00 * Nfp ** (-11.0 / 3)
        + 5.481645765756285e00 * Nfp ** (-13.0 / 3)
        + 1.112163594341394e01 * Nfp ** (-5.0)
    )
    return out * (180.0 / math.pi)


def covering_radius(
    quats_fz: np.ndarray,
    laue_id: int,
    qhull_options: str = "QJ",
) -> float:
    """
    Covering radius (radians) via convex hull of full orbit + antipodes.
    Naive but correct for moderate N.
    """
    q = qu_norm(qu_std(np.asarray(quats_fz, dtype=np.float64)))
    N_core = q.shape[0]
    ops = laue_elements(laue_id)

    imgs = [qu_norm(qu_prod(q, op[None, :])) for op in ops]
    P = np.vstack(imgs)
    P = np.vstack([P, -P])
    P = qu_norm(P)

    hull = ConvexHull(P, qhull_options=qhull_options)
    eq = hull.equations
    n = eq[:, :4]
    b = eq[:, 4]
    h = np.abs(b) / np.maximum(np.linalg.norm(n, axis=1), 1e-18)
    h = np.clip(h, 0.0, 1.0)
    simplices = hull.simplices
    keep = np.any(simplices < N_core, axis=1)
    theta_facets = np.arccos(h[keep])
    return float(np.max(theta_facets))
