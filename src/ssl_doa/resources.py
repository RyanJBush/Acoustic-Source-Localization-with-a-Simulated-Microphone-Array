"""Approved resource policy (Milestone 2A) -- single source of truth.

  * New high-order room simulations (max order > LOW_ORDER_MAX) start only if available physical
    RAM >= MIN_AVAILABLE_START_GIB.
  * Stop if available RAM < RAM_FLOOR_GIB or process-tree RSS > RSS_LIMIT_GIB.
  * Deterministic order escalation is permitted up to MAX_ORDER (72); anything higher needs explicit
    written authorization (pilot diagnostics only, via --authorize-above-72 "<reference>").

Every entry point that can simulate rooms (CLI `run`, scripts/bench.py, scripts/room_order_pilot.py)
calls `enforce_start` and starts a `Watchdog`, so no command can silently contradict the policy,
whether or not it is wrapped by scripts/run_monitored.py.  Limits may be made stricter, never looser.
"""
from __future__ import annotations

import os
import sys
import threading
import time

import psutil

LOW_ORDER_MAX = 33
MIN_AVAILABLE_START_GIB = 2.0
RAM_FLOOR_GIB = 1.0
RSS_LIMIT_GIB = 1.0
MAX_ORDER = 72
POLL_S = 0.1
EXIT_CODE_RESOURCE = 4


class ResourceGateError(RuntimeError):
    pass


def available_gib() -> float:
    return psutil.virtual_memory().available / 2**30


def tree_rss_bytes(proc: psutil.Process) -> int:
    total = 0
    for q in [proc] + proc.children(recursive=True):
        try:
            total += q.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def check_limits(ram_floor_gib: float, rss_limit_gib: float, min_start_gib: float | None = None) -> None:
    """Reject any limit looser than the approved policy."""
    if ram_floor_gib < RAM_FLOOR_GIB:
        raise ResourceGateError(f"ram floor {ram_floor_gib} GiB is looser than policy {RAM_FLOOR_GIB} GiB")
    if rss_limit_gib > RSS_LIMIT_GIB:
        raise ResourceGateError(f"RSS limit {rss_limit_gib} GiB is looser than policy {RSS_LIMIT_GIB} GiB")
    if min_start_gib is not None and min_start_gib < MIN_AVAILABLE_START_GIB:
        raise ResourceGateError(f"start threshold {min_start_gib} GiB is looser than policy {MIN_AVAILABLE_START_GIB} GiB")


def check_order_cap(max_order_cap: int, authorization: str | None = None) -> None:
    if int(max_order_cap) > MAX_ORDER and not authorization:
        raise ResourceGateError(f"max order {max_order_cap} exceeds policy maximum {MAX_ORDER}; "
                                "explicit written authorization is required")


def config_max_order(cfg: dict) -> int:
    orders = [int(cfg.get("max_order_cap", 0))] + [int(v) for v in cfg.get("room_order", {}).values()]
    return max(orders) if any(a != "free" for a in cfg.get("acoustic", [])) else 0


def check_before_rir(order: int) -> float:
    """Gate applied immediately before EVERY RIR computation (incl. calibration iterations and order
    escalation): refuse below the 1 GiB emergency floor at any order, and refuse a high-order
    (> LOW_ORDER_MAX) computation below the 2 GiB start threshold."""
    avail = available_gib()
    if avail < RAM_FLOOR_GIB:
        raise ResourceGateError(f"available RAM {avail:.2f} GiB below emergency floor {RAM_FLOOR_GIB} GiB")
    if int(order) > LOW_ORDER_MAX and avail < MIN_AVAILABLE_START_GIB:
        raise ResourceGateError(f"high-order RIR (order {order}) needs >= {MIN_AVAILABLE_START_GIB} GiB available; "
                                f"have {avail:.2f} GiB")
    return avail


def enforce_start(max_order: int, min_start_gib: float = MIN_AVAILABLE_START_GIB) -> float:
    """Refuse to start a high-order simulation when available RAM is below the start threshold."""
    check_limits(RAM_FLOOR_GIB, RSS_LIMIT_GIB, min_start_gib)
    avail = available_gib()
    if max_order > LOW_ORDER_MAX and avail < min_start_gib:
        raise ResourceGateError(f"high-order run (max order {max_order}) needs >= {min_start_gib} GiB available; "
                                f"have {avail:.2f} GiB")
    return avail


class Watchdog:
    """Background thread that terminates THIS process (and its children) on a policy breach.

    Reads memory counters only (no tracing), every POLL_S seconds, so timing interference is small;
    the latency benchmark still reports its own numbers with the watchdog documented as running."""

    def __init__(self, ram_floor_gib: float = RAM_FLOOR_GIB, rss_limit_gib: float = RSS_LIMIT_GIB):
        check_limits(ram_floor_gib, rss_limit_gib)
        self.ram_floor, self.rss_limit = ram_floor_gib, rss_limit_gib
        self.peak_rss_gib, self.min_avail_gib = 0.0, float("inf")
        self._stop = threading.Event()
        self._proc = psutil.Process()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            rss = tree_rss_bytes(self._proc) / 2**30
            avail = available_gib()
            self.peak_rss_gib, self.min_avail_gib = max(self.peak_rss_gib, rss), min(self.min_avail_gib, avail)
            if rss > self.rss_limit or avail < self.ram_floor:
                sys.stderr.write(f"RESOURCE POLICY STOP: tree RSS {rss:.2f} GiB, available {avail:.2f} GiB\n")
                sys.stderr.flush()
                for q in self._proc.children(recursive=True):
                    try:
                        q.kill()
                    except psutil.NoSuchProcess:
                        pass
                os._exit(EXIT_CODE_RESOURCE)
            time.sleep(POLL_S)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=1.0)
        return False

    def record(self) -> dict:
        return {"peak_tree_rss_mib": self.peak_rss_gib * 1024, "min_available_gib": self.min_avail_gib,
                "policy": {"min_available_start_gib": MIN_AVAILABLE_START_GIB, "ram_floor_gib": self.ram_floor,
                           "rss_limit_gib": self.rss_limit, "max_order": MAX_ORDER}}
