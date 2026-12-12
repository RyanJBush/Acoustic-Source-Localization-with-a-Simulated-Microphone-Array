"""Array geometry, pair ordering, propagation delays and the plane-wave (far-field) model.

Conventions (verified numerically in Milestone 0B, enforced by tests/test_geometry.py):

* Units: metres, seconds; azimuth in degrees, counter-clockwise from the array +x axis, in [0, 360).
* Pair order: itertools.combinations(range(4), 2) -> (1,2),(1,3),(1,4),(2,3),(2,4),(3,4) (1-based).
* TDOA: tau_ij = t_i - t_j.  Positive => microphone i receives the wavefront LATER than j.
* Simulators use exact spherical distances r_i = ||s - m_i||, t_i = r_i / c.
* Estimators use the plane-wave model tau_ij = -(m_i - m_j)^T u / c, u = unit vector array-centre -> source.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

C_NOMINAL = 343.0  # m/s
FS = 16000  # Hz

#: Approved microphone coordinates relative to the array centre (array frame), metres.
MIC_XY = np.array([[-0.04, 0.04], [0.04, 0.04], [0.04, -0.04], [-0.04, -0.04]])
PAIRS: tuple[tuple[int, int], ...] = tuple(itertools.combinations(range(4), 2))


def pair_matrix(mic_xy: np.ndarray = MIC_XY, pairs=PAIRS) -> np.ndarray:
    """Rows (m_i - m_j)^T for each pair; shape (n_pairs, 2)."""
    return np.array([mic_xy[i] - mic_xy[j] for i, j in pairs], dtype=float)


def pair_spacings(mic_xy: np.ndarray = MIC_XY, pairs=PAIRS) -> np.ndarray:
    return np.linalg.norm(pair_matrix(mic_xy, pairs), axis=1)


def max_tdoa_s(mic_xy: np.ndarray = MIC_XY, pairs=PAIRS, c: float = C_NOMINAL) -> np.ndarray:
    """Physical bound |tau_ij| <= d_ij / c (strict for finite source distance)."""
    return pair_spacings(mic_xy, pairs) / c


def unit_vector(az_deg: float) -> np.ndarray:
    a = math.radians(az_deg)
    return np.array([math.cos(a), math.sin(a)])


def wrap_deg(a):
    return np.mod(a, 360.0)


def circular_error_deg(a, b):
    """Absolute circular difference in degrees, in [0, 180]."""
    d = np.mod(np.asarray(a, float) - np.asarray(b, float) + 180.0, 360.0) - 180.0
    return np.abs(d)


def arrival_times(src_xyz: np.ndarray, mic_xyz: np.ndarray, c: float = C_NOMINAL) -> np.ndarray:
    """Exact spherical-wave arrival times t_i = ||s - m_i|| / c; mic_xyz shape (M, D)."""
    return np.linalg.norm(np.asarray(mic_xyz) - np.asarray(src_xyz), axis=1) / c


def exact_tdoa(src_xyz, mic_xyz, pairs=PAIRS, c: float = C_NOMINAL) -> np.ndarray:
    t = arrival_times(src_xyz, mic_xyz, c)
    return np.array([t[i] - t[j] for i, j in pairs])


def farfield_tdoa(az_deg: float, mic_xy: np.ndarray = MIC_XY, pairs=PAIRS, c: float = C_NOMINAL) -> np.ndarray:
    return -(pair_matrix(mic_xy, pairs) @ unit_vector(az_deg)) / c


def rotation_2d(psi_deg: float) -> np.ndarray:
    p = math.radians(psi_deg)
    return np.array([[math.cos(p), -math.sin(p)], [math.sin(p), math.cos(p)]])


def array_world_positions(center_xyz, psi_deg: float, mic_xy: np.ndarray = MIC_XY) -> np.ndarray:
    """World coordinates (M, 3) of a horizontal array rotated by psi about the vertical axis."""
    center_xyz = np.asarray(center_xyz, float)
    xy = (rotation_2d(psi_deg) @ mic_xy.T).T + center_xyz[:2]
    return np.column_stack([xy, np.full(len(mic_xy), center_xyz[2])])


class LeastSquaresDirection:
    """Plane-wave least squares: minimise ||A(-u) - c*tau||, i.e. u_hat = -pinv(A) c tau.

    u_hat is NOT normalised; its norm is reported as a diagnostic only (never used to reject).
    A numerically undefined direction (||u_hat|| <= undefined_tol, or non-finite) is invalid,
    so it can never silently become a 0-degree prediction via atan2(0, 0).
    """

    def __init__(self, mic_xy: np.ndarray = MIC_XY, pairs=PAIRS, c: float = C_NOMINAL,
                 undefined_tol: float = 1e-9, weak_norm: float = 0.2):
        self.A = pair_matrix(mic_xy, pairs)
        sv = np.linalg.svd(self.A, compute_uv=False)
        if sv.size < 2 or sv[-1] <= 1e-12 * max(sv[0], 1e-300):
            raise ValueError(f"degenerate array geometry: singular values {sv}")
        self.pinv = np.linalg.pinv(self.A)
        self.c = c
        self.undefined_tol = undefined_tol
        self.weak_norm = weak_norm
        self.singular_values = sv

    def solve(self, tau_s: np.ndarray) -> dict:
        tau_s = np.asarray(tau_s, float)
        out = {"valid": False, "azimuth_deg": float("nan"), "flags": [], "u_norm": float("nan"),
               "residual_rel": float("nan")}
        if tau_s.shape != (self.A.shape[0],) or not np.all(np.isfinite(tau_s)):
            out["flags"].append("nonfinite_tdoa")
            return out
        b = self.c * tau_s
        u = -(self.pinv @ b)
        n = float(np.linalg.norm(u))
        out["u_norm"] = n
        bn = float(np.linalg.norm(b))
        out["residual_rel"] = float(np.linalg.norm(self.A @ (-u) - b) / bn) if bn > 0 else float("nan")
        if not np.isfinite(n) or n <= self.undefined_tol:
            out["flags"].append("undefined_direction")
            return out
        if n < self.weak_norm:
            out["flags"].append("weak_direction")
        out["azimuth_deg"] = float(wrap_deg(math.degrees(math.atan2(u[1], u[0]))))
        out["valid"] = True
        return out
