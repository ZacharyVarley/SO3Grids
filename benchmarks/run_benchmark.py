#!/usr/bin/env python3
"""
SO3Grids benchmark: compare E3 and θ/θ*−1 across methods.

Methods:
  - Cubochoric (primitive cubic)
  - HArDiSh
  - Fibonacci (reject w<0)
  - Fibonacci (all + canonicalize)
  - FCC KR (cube → homochoric → ho2ho_O → O-FZ)
  - SPOT (Symmetry Packing Orientation Transport)

Output: benchmark_results.png with (a) E3/E3* vs N_S³, (b) θ/θ*−1 vs N_S³
"""

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
import matplotlib.pyplot as plt

from so3grids import (
    grid_cubochoric,
    grid_hardish,
    grid_fibonacci_reject,
    grid_fibonacci_all,
    grid_fcc_kr,
    grid_spot,
    grid_hopf,
    riesz_energy_E3,
    optimal_constants_S3,
    covering_radius,
    covering_radius_star_deg,
)

# N_eff = 2 * G * N_fz. For laue_id=1: G=1. For laue_id=11: G=24.
CARD_O = 24

cmap = plt.get_cmap("tab10")


def method_slug(name: str) -> str:
    """Stable filesystem-friendly method name."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "method"


def cache_key(param_name: str, param_value: int) -> str:
    """Stable key for one parameter value."""
    return f"{param_name}_{param_value}"


def grid_cache_path(
    cache_root: Path, method_name: str, param_name: str, param_value: int
) -> Path:
    """Return grid cache path for one method/parameter pair."""
    method_dir = method_slug(method_name)
    stem = cache_key(param_name, param_value)
    return cache_root / "grids" / method_dir / f"{stem}.csv"


def metrics_cache_path(cache_root: Path, method_name: str) -> Path:
    """Return aggregated metrics JSON path for one method."""
    return cache_root / "metrics" / f"{method_slug(method_name)}.json"


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_grid_cache(path: Path, q: np.ndarray) -> None:
    ensure_parent_dir(path)
    np.savetxt(path, np.asarray(q, dtype=np.float64), delimiter=",")


def load_grid_cache(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",")


def save_metrics_cache(path: Path, payload: dict) -> None:
    ensure_parent_dir(path)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_metrics_cache(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def empty_metrics_store(method_name: str) -> dict:
    """Default aggregated metrics container for one method."""
    return {"method": method_name, "entries": {}}


def load_method_metrics(cache_root: Path, method_name: str) -> tuple[Path, dict]:
    """Load one method's aggregated metric cache, if present."""
    path = metrics_cache_path(cache_root, method_name)
    if not path.exists():
        return path, empty_metrics_store(method_name)
    payload = load_metrics_cache(path)
    payload.setdefault("method", method_name)
    payload.setdefault("entries", {})
    return path, payload


def metric_payload(
    method_name: str,
    param_name: str,
    param_value: int,
    laue_id: int,
    n_fz: int,
    n_eff: int,
    grid_path: Path,
    cache_root: Path,
    e3_ratio: float | None = None,
    theta_deg: float | None = None,
    theta_star: float | None = None,
    cr_excess: float | None = None,
    skipped: bool = False,
    reason: str | None = None,
) -> dict:
    """JSON-serializable record for one cached benchmark point."""
    payload = {
        "method": method_name,
        "param_name": param_name,
        "param_value": int(param_value),
        "laue_id": int(laue_id),
        "n_fz": int(n_fz),
        "n_eff": int(n_eff),
        "grid_path": str(grid_path.relative_to(cache_root.parent)),
        "skipped": bool(skipped),
    }
    if reason is not None:
        payload["reason"] = reason
    if e3_ratio is not None:
        payload["e3_ratio"] = float(e3_ratio)
    if theta_deg is not None:
        payload["theta_deg"] = float(theta_deg)
    if theta_star is not None:
        payload["theta_star"] = float(theta_star)
    if cr_excess is not None:
        payload["cr_excess"] = float(cr_excess)
    return payload


def load_or_compute_grid(
    method_name: str,
    get_grid,
    param_name: str,
    param_value: int,
    cache_root: Path,
    refresh_grid: bool,
) -> tuple[np.ndarray, Path]:
    """Load cached grid when available, otherwise compute and save it."""
    grid_path = grid_cache_path(cache_root, method_name, param_name, param_value)
    if grid_path.exists() and not refresh_grid:
        return load_grid_cache(grid_path), grid_path
    q = get_grid(param_value)
    save_grid_cache(grid_path, q)
    return q, grid_path


def n_eff_so3(n: int) -> int:
    """Effective SO(3) size for laue_id=1 (antipodes only)."""
    return 2 * n


def n_eff_o(n: int) -> int:
    """Effective SO(3) size for O-FZ (antipodes + 24-fold)."""
    return 2 * CARD_O * n


def run_method(
    name: str,
    get_grid,
    get_n_eff,
    laue_id: int,
    param_name: str,
    param_values,
    cache_root: Path,
    refresh_grid: bool = False,
    refresh_metrics: bool = False,
):
    """Run a method over parameters with grid/metric caching."""
    results = []
    metrics_path, metrics_store = load_method_metrics(cache_root, name)
    for p in param_values:
        key = cache_key(param_name, p)
        grid_path = grid_cache_path(cache_root, name, param_name, p)
        payload = metrics_store["entries"].get(key)

        if payload is not None and not refresh_metrics:
            if refresh_grid or not grid_path.exists():
                try:
                    _, _ = load_or_compute_grid(
                        name, get_grid, param_name, p, cache_root, refresh_grid
                    )
                except Exception as e:
                    print(f"  {name} {param_name}={p}: {e}")
                    continue
            if payload.get("skipped", False):
                print(
                    f"  {name} {param_name}={p}: cached skip ({payload.get('reason', 'n/a')})"
                )
                continue
            results.append(payload)
            print(f"  {name} {param_name}={p}: loaded cached metrics")
            continue

        try:
            q, grid_path = load_or_compute_grid(
                name, get_grid, param_name, p, cache_root, refresh_grid
            )
        except Exception as e:
            print(f"  {name} {param_name}={p}: {e}")
            continue

        n_fz = int(q.shape[0])
        n_eff = get_n_eff(n_fz)
        if n_fz < 30:
            metrics_store["entries"][key] = metric_payload(
                name,
                param_name,
                p,
                laue_id,
                n_fz,
                n_eff,
                grid_path,
                cache_root,
                skipped=True,
                reason="n_fz_below_30",
            )
            save_metrics_cache(metrics_path, metrics_store)
            print(f"  {name} {param_name}={p}: skipped (n_fz < 30)")
            continue

        try:
            E3 = riesz_energy_E3(q, laue_id)
        except Exception as e:
            print(f"  {name} E3 {param_name}={p}: {e}")
            continue
        _, _, E3o = optimal_constants_S3(n_eff)
        e3_ratio = E3 / E3o if E3o else float("nan")
        try:
            theta_rad = covering_radius(q, laue_id)
        except Exception as e:
            print(f"  {name} CR {param_name}={p}: {e}")
            theta_rad = float("nan")
        theta_deg = theta_rad * 180.0 / math.pi
        theta_star = covering_radius_star_deg(n_eff)
        cr_excess = (theta_deg / theta_star - 1.0) if theta_star > 0 else float("nan")
        payload = metric_payload(
            name,
            param_name,
            p,
            laue_id,
            n_fz,
            n_eff,
            grid_path,
            cache_root,
            e3_ratio=e3_ratio,
            theta_deg=theta_deg,
            theta_star=theta_star,
            cr_excess=cr_excess,
        )
        metrics_store["entries"][key] = payload
        save_metrics_cache(metrics_path, metrics_store)
        results.append(payload)
        print(f"  {name} {param_name}={p}: computed and cached")
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "benchmark_cache",
        help="Root directory for cached grids and metric JSON files.",
    )
    parser.add_argument(
        "--refresh-grid",
        action="store_true",
        help="Recompute grids even if cached grid files exist.",
    )
    parser.add_argument(
        "--refresh-metrics",
        action="store_true",
        help="Recompute metrics even if cached JSON files exist.",
    )
    parser.add_argument(
        "--refresh-all",
        action="store_true",
        help="Recompute both grids and metrics.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cache_root = args.cache_dir.resolve()
    refresh_grid = args.refresh_grid or args.refresh_all
    refresh_metrics = args.refresh_metrics or args.refresh_all

    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    default_list = [
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
        65536,
        131072,
        262144,
        524288,
    ]

    configs = [
        ("Hopf", lambda n: grid_hopf(n), n_eff_so3, 1, "n", default_list),
        ("HArDiSh", lambda n: grid_hardish(n), n_eff_so3, 1, "n", default_list),
        (
            "Cubochoric",
            lambda h: grid_cubochoric(h),
            n_eff_so3,
            1,
            "h",
            list(range(4, 40, 1)),
        ),
        (
            "super-Fibonacci",
            lambda n: grid_fibonacci_all(n),
            n_eff_so3,
            1,
            "n",
            default_list,
        ),
        ("FCC KR", lambda h: grid_fcc_kr(h), n_eff_o, 11, "h", list(range(1, 18))),
        ("SPOT", lambda h: grid_spot(h), n_eff_o, 11, "h", list(range(1, 19))),
    ]

    data = {}
    for name, get_grid, get_n_eff, laue_id, param_name, params in configs:
        print(f"Running {name}...")
        data[name] = run_method(
            name,
            get_grid,
            get_n_eff,
            laue_id,
            param_name,
            params,
            cache_root,
            refresh_grid=refresh_grid,
            refresh_metrics=refresh_metrics,
        )
        print(f"  {len(data[name])} points")

    # Conventional matplotlib-style palette (tab10-inspired)
    palette = {
        "Cubochoric": "#7f7f7f",
        "HArDiSh": "#1f77b4",
        "super-Fibonacci": "#2ca02c",
        "FCC KR": "#d62728",
        "SPOT": "#9467bd",
        "Hopf": "#8c564b",
    }
    markers = {
        "Cubochoric": "o",
        "HArDiSh": "o",
        "super-Fibonacci": "o",
        "FCC KR": "o",
        "SPOT": "o",
        "Hopf": "o",
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    ax1 = axes[0]
    for i, (name, lst) in enumerate(data.items()):
        if not lst:
            continue
        ns = np.array([m["n_eff"] for m in lst])
        e3 = np.array([m["e3_ratio"] for m in lst])
        ok = np.isfinite(e3) & (e3 > 0)
        if not ok.any():
            continue
        order = np.argsort(ns[ok])
        ax1.plot(
            ns[ok][order],
            e3[ok][order],
            color=cmap(i),
            marker=markers.get(name, "o"),
            markersize=6,
            linestyle="-",
            label=name,
            lw=1.5,
        )
    ax1.set_xlabel(r"$N_{\mathrm{S}^3}$", fontsize=11)
    ax1.set_ylabel(r"$E_3\,/\,E_3^{\,*}$", fontsize=11)
    ax1.set_xscale("log")
    # ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.text(
        0.02,
        0.98,
        "(a)",
        transform=ax1.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )

    ax2 = axes[1]
    for i, (name, lst) in enumerate(data.items()):
        if not lst:
            continue
        ns = np.array([m["n_eff"] for m in lst])
        cr = np.array([m["cr_excess"] for m in lst])
        ok = np.isfinite(cr)
        if not ok.any():
            continue
        order = np.argsort(ns[ok])
        ax2.plot(
            ns[ok][order],
            cr[ok][order],
            color=cmap(i),
            marker=markers.get(name, "o"),
            markersize=6,
            linestyle="-",
            label=name,
            lw=1.5,
        )
    ax2.axhline(0.0, color="k", linestyle=":", lw=1, alpha=0.7)
    ax2.set_xlabel(r"$N_{\mathrm{S}^3}$", fontsize=11)
    ax2.set_ylabel(r"$\theta/\theta^{\,*}-1$", fontsize=11)
    ax2.set_xscale("log")
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.text(
        0.02,
        0.98,
        "(b)",
        transform=ax2.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )

    plt.tight_layout()
    out = Path(__file__).resolve().parents[1] / "benchmark_results.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.savefig(
        str(out).replace(".png", ".pdf"), bbox_inches="tight", facecolor="white"
    )
    print(f"\nSaved {out} and benchmark_results.pdf")
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()
