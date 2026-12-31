"""R27 (GPU-A): one JSON line of training health, for the Mac-side monitor (ops/r27_monitor.sh).

    R27=/data/halo/diag/r27 python r27_health.py
Everything the monitor needs to tell "training is fine" from "something is wrong": driver and share server alive,
heartbeat age, the newest training iteration and the age of its log, GPU occupancy, replay records so far, the
driver's failure lines, disk headroom and the driver state.
"""
import glob
import json
import os
import re
import subprocess
import time

R27 = os.environ.get("R27", "/data/halo/diag/r27")
PORT1 = os.environ.get("R27_PORT1", "18775")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def as_int(text, default=0):
    try:
        return int(text)
    except (TypeError, ValueError):
        return default


logs = sorted(glob.glob(f"{R27}/logs/ddp_node0_*.log") + glob.glob(f"{R27}/logs/single_*.log"),
              key=os.path.getmtime)
newest = logs[-1] if logs else ""
iteration = ""
if newest:
    line = re.sub(r"\x1b\[[0-9;]*m", "", sh(f"grep -a 'Learning iteration' {newest} | tail -n 1"))
    m = re.search(r"(\d+)/(\d+)", line)
    iteration = m.group(0) if m else ""
hb = sh(f"cat {R27}/share/ctrl/heartbeat")
print(json.dumps({
    "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "driver": as_int(sh("pgrep -f r27_driver.s[h] | wc -l")),
    "share_server": as_int(sh(f"ss -ltn | grep -c ':{PORT1} '")),
    "hb_age": int(time.time()) - (as_int(hb) if hb else 0),
    "iteration": iteration,
    "log_age": int(time.time() - os.path.getmtime(newest)) if newest and os.path.exists(newest) else -1,
    "gpu": sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | head -1"),
    "evals": len([f for f in os.listdir(f"{R27}/eval") if re.fullmatch(r"it\d+\.json", f)]),
    "fails": as_int(sh(f"grep -c 'failure [2-9] in a row\\|did not arm\\|does not answer\\|stopping node 0' {R27}/driver.log")),
    "disk_root_gb": as_int(sh("df --output=avail -B1G / | tail -1")),
    "disk_data_gb": as_int(sh("df --output=avail -B1G /data | tail -1")),
    "state": sh(f"cat {R27}/driver_state.json").replace("\n", " "),
    "stop": os.path.exists(f"{R27}/STOP"),
}))
