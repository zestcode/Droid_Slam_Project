"""T-010: run the official external/DROID-SLAM/demo.py once (own fresh process) for one TUM sequence.

Only the 5 data / IO flags the ticket allows are passed; every algorithm parameter keeps the demo default.
cwd = external/DROID-SLAM (demo.py appends "droid_slam" to sys.path). Writes run.json, stdout.log, stderr.log.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\Robotics\DroidSLAM")
DROID = ROOT / "external" / "DROID-SLAM"
PY = r"D:\Softeware\miniconda\envs\droid\python.exe"


def main():
    seq = sys.argv[1]
    out = ROOT / "results" / "T-010" / f"{seq}_r0"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(DROID / "demo.py"),
           f"--imagedir={ROOT / 'data' / 'tum' / seq / 'rgb'}",
           f"--calib={ROOT / 'configs' / 'T-010_tum_fr1.txt'}",
           f"--weights={ROOT / 'data' / 'weights' / 'droid.pth'}",
           "--disable_vis",
           f"--reconstruction_path={out / 'reconstruction.pth'}"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    t0 = time.time()
    with open(out / "stdout.log", "w", encoding="utf-8") as fo, open(out / "stderr.log", "w", encoding="utf-8") as fe:
        p = subprocess.run(cmd, cwd=str(DROID), env=env, stdout=fo, stderr=fe)
    wall = time.time() - t0
    err = (out / "stderr.log").read_text(encoding="utf-8", errors="replace")
    if p.returncode == 0 and (out / "reconstruction.pth").exists():
        status = "ok"
    elif "out of memory" in err.lower():
        status = "oom"
    else:
        status = "failed"
    rec = {"seq": seq, "cmd": cmd, "cwd": str(DROID), "status": status, "exit_code": p.returncode,
           "wall_s": round(wall, 2)}
    if status != "ok":
        rec["error"] = err.strip().splitlines()[-20:]
    with open(out / "run.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(f"{seq}: status={status} exit={p.returncode} wall_s={wall:.1f}", flush=True)
    sys.exit(0 if status == "ok" else 1)


if __name__ == "__main__":
    main()
