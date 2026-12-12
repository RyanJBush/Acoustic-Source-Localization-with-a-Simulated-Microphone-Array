"""Localisation methods (all established; none novel).

A  "cc"     : band-masked ordinary cross-correlation -> constrained pairwise TDOA -> plane-wave LS
B  "gcc"    : GCC-PHAT (Knapp & Carter 1976)           -> same TDOA search      -> same LS
C  "srp"    : frequency-domain SRP-PHAT (DiBiase 2000/2001), exact fractional steering, 1-deg grid,
              circular parabolic refinement
D  "oracle" : exact spherical TDOA -> same LS (idealised diagnostic, NOT a deployable competitor)

Common front end (every deployable method recomputes it, so timing is fair):
    X_m = rfft(x_m, nfft=16384)  (linear correlation: nfft >= 2N-1 for N=8000)
    band bins K = {k : 300 <= f_k <= 1400 Hz}  (1,126 bins); all other bins are discarded (mask = 0)
    Phi_ij[k] = X_i[k] conj(X_j[k]),  pairs in geometry.PAIRS order
Band-limited correlation at any (fractional) lag tau (samples):
    r_ij(tau) = sum_{k in K} Re{ Phi_ij[k] exp(+j 2 pi f_k tau / fs) }
which peaks at tau = +tau_ij*fs for x_i(t) = x_j(t - tau_ij)  (positive => i later).
PHAT: Phi / (|Phi| + eps), eps = eps_rel * max_k |Phi_ij[k]| per pair (zero-energy bins -> 0).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .geometry import C_NOMINAL, FS, MIC_XY, PAIRS, LeastSquaresDirection, max_tdoa_s, pair_matrix, wrap_deg

METHODS = ("cc", "gcc", "srp")


@dataclass
class Estimate:
    method: str
    valid: bool
    azimuth_deg: float = float("nan")
    flags: list = field(default_factory=list)
    tdoa_s: np.ndarray | None = None
    diag: dict = field(default_factory=dict)


class FrontEnd:
    def __init__(self, fs: int = FS, nfft: int = 16384, band=(300.0, 1400.0), n_obs: int = 8000):
        if nfft < 2 * n_obs - 1:
            raise ValueError("nfft too small for linear correlation")
        self.fs, self.nfft, self.band, self.n_obs = fs, nfft, band, n_obs
        f = np.fft.rfftfreq(nfft, 1.0 / fs)
        self.k = np.nonzero((f >= band[0]) & (f <= band[1]))[0]
        self.f = f[self.k]

    def band_spectra(self, x: np.ndarray) -> np.ndarray:
        return np.fft.rfft(x, self.nfft, axis=-1)[:, self.k]

    @staticmethod
    def cross_spectra(Xb: np.ndarray, pairs=PAIRS) -> np.ndarray:
        return np.stack([Xb[i] * np.conj(Xb[j]) for i, j in pairs])


def phat_weight(phi: np.ndarray, eps_rel: float = 1e-6) -> np.ndarray:
    mag = np.abs(phi)
    scale = mag.max(axis=-1, keepdims=True)
    out = np.zeros_like(phi)
    ok = scale[..., 0] > 0
    out[ok] = phi[ok] / (mag[ok] + eps_rel * scale[ok])
    return out


def validate_input(x: np.ndarray, n_mics: int, fe: FrontEnd) -> list[str]:
    """Common validity screen, identical for all deployable methods. Returns invalid flags (empty = OK)."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] != n_mics or x.shape[1] != fe.n_obs:
        return ["bad_shape"]
    if not np.all(np.isfinite(x)):
        return ["nonfinite_input"]
    if not np.any(x):
        return ["silence"]
    return []


class ConstrainedPairDelay:
    """Highest-scoring physically feasible delay of a band-limited correlation, per pair.

    Feasible interval: |tau| <= L_p = d_p fs / c (samples).  Procedure:
      1. evaluate r(tau) exactly on integer lags -K..K, K = ceil(L_p) + guard (guard samples only
         support interpolation; they are never selectable on their own);
      2. interior candidates: integer local maxima refined by 3-point parabolic interpolation,
         kept only if the refined delay lies inside [-L_p, L_p];
      3. boundary candidates: tau = -L_p and +L_p;
      4. score every candidate EXACTLY with r(tau) and return the arg-max (first in ascending-lag
         order on exact ties).  An infeasible peak is therefore never "clipped" to the boundary:
         the boundary wins only if r(+-L_p) itself is the largest feasible value.
    """

    def __init__(self, freqs_hz: np.ndarray, fs: int = FS, mic_xy=MIC_XY, pairs=PAIRS, c: float = C_NOMINAL,
                 guard: int = 2):
        self.fs = fs
        self.f = np.asarray(freqs_hz, float)
        self.L = max_tdoa_s(mic_xy, pairs, c) * fs
        self.lags = []
        self.E = []
        for Lp in self.L:
            K = int(math.ceil(Lp)) + guard
            lags = np.arange(-K, K + 1, dtype=float)
            self.lags.append(lags)
            self.E.append(np.exp(2j * np.pi * np.outer(lags, self.f) / fs))

    def corr_at(self, phi_p: np.ndarray, tau_samples) -> np.ndarray:
        tau = np.atleast_1d(np.asarray(tau_samples, float))
        return (np.exp(2j * np.pi * np.outer(tau, self.f) / self.fs) @ phi_p).real

    def estimate_pair(self, p: int, phi_p: np.ndarray) -> tuple[float, dict]:
        lags, Lp = self.lags[p], self.L[p]
        if not np.any(phi_p):  # no in-band cross energy: delay undefined (never a default lag)
            return float("nan"), {"at_boundary": False, "integer_peak_infeasible": False,
                                  "n_candidates": 0, "score": float("nan"), "no_energy": True}
        r = (self.E[p] @ phi_p).real
        cands = []
        for i in range(1, r.size - 1):
            if r[i] >= r[i - 1] and r[i] > r[i + 1]:
                den = r[i - 1] - 2 * r[i] + r[i + 1]
                d = 0.5 * (r[i - 1] - r[i + 1]) / den if den < 0 else 0.0
                tau = lags[i] + min(max(d, -0.5), 0.5)
                if -Lp <= tau <= Lp:
                    cands.append(tau)
        cands = np.array(sorted(set(cands + [-Lp, Lp])))
        sc = self.corr_at(phi_p, cands)
        j = int(np.argmax(sc))
        best = float(cands[j])
        i_glob = int(np.argmax(r))
        diag = {
            "at_boundary": bool(abs(abs(best) - Lp) < 1e-12),
            "integer_peak_infeasible": bool(abs(lags[i_glob]) > Lp),
            "n_candidates": int(cands.size),
            "score": float(sc[j]),
        }
        return best, diag

    def estimate(self, phi: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        out = [self.estimate_pair(p, phi[p]) for p in range(phi.shape[0])]
        return np.array([o[0] for o in out]) / self.fs, [o[1] for o in out]


class SRPPHAT:
    """Frequency-domain SRP-PHAT on a fixed azimuth grid with exact fractional steering.

    P(theta) = sum_p sum_{k in K} Re{ PhiPHAT_p[k] exp(+j 2 pi f_k tau_p(theta)) },
    tau_p(theta) = -(m_i - m_j)^T u(theta) / c   (same sign convention and pair order as LS).
    The steering table (n_pairs, n_grid, n_bins) complex128 is built once and reused.
    Refinement: 3-point parabolic fit on the circular grid (neighbours wrap 359 <-> 0).
    Invalid if the objective is numerically flat; ties -> lowest grid index (flagged).
    """

    def __init__(self, freqs_hz, fs: int = FS, mic_xy=MIC_XY, pairs=PAIRS, c: float = C_NOMINAL,
                 grid_step_deg: float = 1.0, flat_rel_tol: float = 1e-10, tie_rel_tol: float = 1e-12):
        t0 = time.perf_counter()
        self.grid = np.arange(0.0, 360.0, grid_step_deg)
        self.step = grid_step_deg
        u = np.stack([np.cos(np.radians(self.grid)), np.sin(np.radians(self.grid))])  # (2, G)
        self.tau = -(pair_matrix(mic_xy, pairs) @ u) / c  # (P, G) seconds
        f = np.asarray(freqs_hz, float)
        self.W = np.exp(2j * np.pi * self.tau[:, :, None] * f[None, None, :])  # (P, G, K)
        self.init_s = time.perf_counter() - t0
        self.table_bytes = self.W.nbytes
        self.flat_rel_tol, self.tie_rel_tol = flat_rel_tol, tie_rel_tol

    def scores(self, phi_phat: np.ndarray) -> np.ndarray:
        P = np.zeros(self.grid.size)
        for p in range(phi_phat.shape[0]):
            P += (self.W[p] @ phi_phat[p]).real
        return P

    def estimate_from_phat(self, phi_phat: np.ndarray) -> tuple[bool, float, list, dict]:
        P = self.scores(phi_phat)
        scale = float(np.abs(phi_phat).sum())
        if not np.all(np.isfinite(P)):
            return False, float("nan"), ["nonfinite_objective"], {}
        span = float(P.max() - P.min())
        if scale == 0.0 or span <= self.flat_rel_tol * scale:
            return False, float("nan"), ["flat_objective"], {"span": span, "scale": scale}
        G = P.size
        m = int(np.argmax(P))
        flags = []
        tied = np.nonzero(P >= P[m] - self.tie_rel_tol * scale)[0]
        n_tied = int(tied.size)
        if n_tied > 1:
            # Exact (numerical) ties.  Separate tied maxima => direction undefined (invalid, mirrors the
            # LS 'undefined_direction' rule).  One contiguous circular plateau => its centre (deterministic).
            gaps = np.diff(np.r_[tied, tied[0] + G])
            if np.count_nonzero(gaps > 1) > 1:
                return False, float("nan"), ["ambiguous_tie"], {"n_tied": n_tied, "tied_idx": tied.tolist()}
            start = int(tied[(int(np.argmax(gaps)) + 1) % n_tied]) if np.any(gaps > 1) else int(tied[0])
            m = (start + (n_tied - 1) // 2) % G
            flags.append("tie_plateau")
        y0, y1, y2 = P[(m - 1) % G], P[m], P[(m + 1) % G]
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        d = min(max(d, -0.5), 0.5)
        az = float(wrap_deg(self.grid[m] + d * self.step))
        return True, az, flags, {"grid_index": m, "peak_score": float(y1), "span": span, "n_tied": n_tied}


class Localizer:
    """Bundles the shared, deterministic configuration of all methods."""

    def __init__(self, fs: int = FS, nfft: int = 16384, band=(300.0, 1400.0), n_obs: int = 8000,
                 mic_xy=MIC_XY, pairs=PAIRS, c: float = C_NOMINAL, phat_eps_rel: float = 1e-6):
        self.fe = FrontEnd(fs, nfft, band, n_obs)
        self.pairs = pairs
        self.n_mics = len(mic_xy)
        self.phat_eps_rel = phat_eps_rel
        self.delay = ConstrainedPairDelay(self.fe.f, fs, mic_xy, pairs, c)
        self.ls = LeastSquaresDirection(mic_xy, pairs, c)
        self.srp = SRPPHAT(self.fe.f, fs, mic_xy, pairs, c)

    def _phi(self, x):
        return self.fe.cross_spectra(self.fe.band_spectra(x), self.pairs)

    def _tdoa_ls(self, method: str, phi: np.ndarray) -> Estimate:
        if not np.any(phi):
            return Estimate(method, False, flags=["no_inband_energy"])
        tau, pdiag = self.delay.estimate(phi)
        sol = self.ls.solve(tau)
        flags = list(sol["flags"])
        if any(d["at_boundary"] for d in pdiag):
            flags.append("tdoa_at_boundary")
        return Estimate(method, sol["valid"], sol["azimuth_deg"], flags, tau,
                        {"u_norm": sol["u_norm"], "ls_residual_rel": sol["residual_rel"], "pairs": pdiag})

    def estimate(self, method: str, x: np.ndarray) -> Estimate:
        bad = validate_input(x, self.n_mics, self.fe)
        if bad:
            return Estimate(method, False, flags=bad)
        phi = self._phi(x)
        if method == "cc":
            return self._tdoa_ls("cc", phi)
        if method == "gcc":
            return self._tdoa_ls("gcc", phat_weight(phi, self.phat_eps_rel))
        if method == "srp":
            pp = phat_weight(phi, self.phat_eps_rel)
            if not np.any(pp):
                return Estimate("srp", False, flags=["no_inband_energy"])
            ok, az, flags, d = self.srp.estimate_from_phat(pp)
            return Estimate("srp", ok, az, flags, None, d)
        raise ValueError(method)

    def oracle(self, tdoa_exact_s: np.ndarray) -> Estimate:
        sol = self.ls.solve(tdoa_exact_s)
        return Estimate("oracle", sol["valid"], sol["azimuth_deg"], sol["flags"], np.asarray(tdoa_exact_s),
                        {"u_norm": sol["u_norm"]})
