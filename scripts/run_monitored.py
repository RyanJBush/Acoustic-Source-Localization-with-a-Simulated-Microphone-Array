"""Run a command under the Milestone 1 resource monitor.

Polls the process tree every 100 ms. Kills it if available system RAM < --ram-floor-gib or
tree RSS > --rss-limit-gib. Writes the monitor record to --monitor-out.
Usage: python scripts/run_monitored.py --monitor-out results/dev/monitor.json -- <cmd...>
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import psutil

ap = argparse.ArgumentParser()
ap.add_argument("--monitor-out", required=True)
ap.add_argument("--ram-floor-gib", type=float, default=1.0)
ap.add_argument("--rss-limit-gib", type=float, default=1.0)
ap.add_argument("--min-start-gib", type=float, default=2.0,
                help="refuse to start below this available RAM (policy minimum 2.0; the wrapper cannot know the order)")
ap.add_argument("cmd", nargs=argparse.REMAINDER)
a = ap.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ssl_doa.resources import check_limits  # noqa: E402
check_limits(a.ram_floor_gib, a.rss_limit_gib, a.min_start_gib)
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
t0 = time.perf_counter()
avail0 = psutil.virtual_memory().available / 2**30
cmd_as_given = list(cmd)
if avail0 < a.min_start_gib:
    rec = {"cmd": cmd_as_given, "returncode": None, "refused": True, "available_gib_start": avail0,
           "limits": {"min_start_gib": a.min_start_gib, "ram_floor_gib": a.ram_floor_gib, "rss_limit_gib": a.rss_limit_gib}}
    Path(a.monitor_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.monitor_out).write_text(json.dumps(rec, indent=1))
    print("MONITOR REFUSED", json.dumps(rec))
    sys.exit(3)
if Path(cmd[0]).exists():
    cmd[0] = str(Path(cmd[0]).resolve())   # Windows CreateProcess does not resolve relative forward-slash paths
p = subprocess.Popen(cmd)
ps = psutil.Process(p.pid)
peak, min_avail, killed = 0.0, avail0, None
while p.poll() is None:
    rss = 0
    try:
        for q in [ps] + ps.children(recursive=True):
            try:
                rss += q.memory_info().rss
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        break
    peak = max(peak, rss / 2**30)
    min_avail = min(min_avail, psutil.virtual_memory().available / 2**30)
    if peak > a.rss_limit_gib or min_avail < a.ram_floor_gib:
        killed = f"peak_rss={peak:.2f}GiB min_available={min_avail:.2f}GiB"
        for q in ps.children(recursive=True):
            q.kill()
        p.kill()
        break
    time.sleep(0.1)
rc = p.wait()
rec = {"cmd": cmd_as_given, "returncode": rc, "wall_s": time.perf_counter() - t0, "available_gib_start": avail0,
       "min_available_gib": min_avail, "peak_tree_rss_mib": peak * 1024, "killed": killed,
       "limits": {"min_start_gib": a.min_start_gib, "ram_floor_gib": a.ram_floor_gib, "rss_limit_gib": a.rss_limit_gib}}
Path(a.monitor_out).parent.mkdir(parents=True, exist_ok=True)
Path(a.monitor_out).write_text(json.dumps(rec, indent=1))
print("MONITOR", json.dumps(rec))
sys.exit(rc if killed is None else 4)
