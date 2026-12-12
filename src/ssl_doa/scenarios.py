"""Development scenario generation (deterministic, seed-namespaced, geometrically validated).

Group g (one room per group; geometry constant across acoustic conditions):
  room  stream : room dims, array centre (x, y, z), array rotation psi
  direction    : common random offset in [0, 60) deg; 6 array-frame azimuths offset + 60k;
                 per-direction source distance in [1.5, 2.5] m (rejection for wall clearance)
  source_type  : balanced permutation of 3 'flat' + 3 'colored' sources across the 6 directions
  source       : waveform per (group, direction), shared by all acoustic/SNR conditions
  noise        : unit white noise per (group, direction, acoustic condition), scaled per SNR
Only the 'dev' split may be generated without a freeze authorization (see ssl_doa.freeze).
"""
from __future__ import annotations

import numpy as np

from . import geometry as G
from .signals import make_rng

LOCKED_SPLITS = {"val", "heldout"}


def make_group(root_seed: int, split: str, group: int, cfg: dict) -> dict:
    # Split lock: dev always; val needs a valid Freeze 1 authorization; heldout also Freeze 2
    # (ssl_doa.freeze).  No configuration key can bypass this; checked before any random draw.
    from .freeze import require_frozen_config, require_split_authorized
    require_split_authorized(split)
    require_frozen_config(split, cfg)            # val/heldout: supplied config must equal the frozen one
    if split != "dev" and int(root_seed) != int(cfg["root_seed"]):
        raise PermissionError("root seed differs from the frozen configuration")
    rc = cfg["room"]
    rr = make_rng(root_seed, split, "room", group)
    rd = make_rng(root_seed, split, "direction", group)
    wall = rc["source_wall_clearance_m"]
    for attempt in range(1000):
        dims = np.array([rr.uniform(*rc["length_m"]), rr.uniform(*rc["width_m"]), rr.uniform(*rc["height_m"])])
        m = rc["array_wall_clearance_m"]
        center = np.array([rr.uniform(m, dims[0] - m), rr.uniform(m, dims[1] - m), rr.uniform(*rc["array_height_m"])])
        psi = float(rr.uniform(0.0, 360.0))
        offset = float(rd.uniform(0.0, 60.0))
        az = [(offset + 60.0 * k) % 360.0 for k in range(cfg["n_directions"])]
        dist, ok = [], True
        for a in az:
            for _ in range(50):
                r = float(rd.uniform(*cfg["source_distance_m"]))
                p = center[:2] + r * G.unit_vector(a + psi)
                if np.all(p >= wall) and np.all(p <= dims[:2] - wall):
                    dist.append(r)
                    break
            else:
                ok = False
                break
        if ok:
            break
    else:
        raise RuntimeError("could not place a valid group geometry")
    types = list(make_rng(root_seed, split, "source_type", group).permutation(
        ["flat"] * (cfg["n_directions"] // 2) + ["colored"] * (cfg["n_directions"] - cfg["n_directions"] // 2)))
    mics = G.array_world_positions(center, psi)
    sources = [np.r_[center[:2] + r * G.unit_vector(a + psi), center[2]] for a, r in zip(az, dist)]
    return {"split": split, "group": group, "root_seed": root_seed, "geometry_attempts": attempt + 1,
            "dims": dims.tolist(), "array_center": center.tolist(), "array_rotation_deg": psi,
            "direction_offset_deg": offset, "azimuth_array_deg": az, "distance_m": dist,
            "source_kind": [str(t) for t in types], "mic_xyz": mics.tolist(),
            "source_xyz": [s.tolist() for s in sources]}


def validate_group(gr: dict, cfg: dict) -> list[str]:
    """Independent geometric checks (used by tests and at run time)."""
    errs = []
    dims = np.array(gr["dims"])
    for s, r, a in zip(gr["source_xyz"], gr["distance_m"], gr["azimuth_array_deg"]):
        s = np.array(s)
        if not (cfg["source_distance_m"][0] <= r <= cfg["source_distance_m"][1]):
            errs.append("distance")
        if np.any(s[:2] < cfg["room"]["source_wall_clearance_m"] - 1e-12) or \
                np.any(s[:2] > dims[:2] - cfg["room"]["source_wall_clearance_m"] + 1e-12):
            errs.append("source_wall")
        c = np.array(gr["array_center"])
        if abs(np.linalg.norm(s[:2] - c[:2]) - r) > 1e-9 or abs(s[2] - c[2]) > 1e-12:
            errs.append("placement")
        # true azimuth in the array frame recovered from world coordinates
        world = np.degrees(np.arctan2(s[1] - c[1], s[0] - c[0]))
        if G.circular_error_deg(world - gr["array_rotation_deg"], a) > 1e-9:
            errs.append("azimuth")
    for mxyz in gr["mic_xyz"]:
        if np.any(np.array(mxyz) <= 0) or np.any(np.array(mxyz) >= dims):
            errs.append("mic_outside")
    return errs
