"""T-007 input check: counts in ba.jsonl and state/*.npz of results/T-004/probe_r0 (read-only)."""
import json, glob, os, sys
import numpy as np
ROOT = r"D:\Robotics\DroidSLAM"
P = os.path.join(ROOT, "results", "T-004", "probe_r0", "probe")
n = 0; phases = {}
with open(os.path.join(P, "ba.jsonl"), encoding="utf-8") as f:
    first = None
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line); n += 1
        if first is None:
            first = r
        ph = r.get("phase"); phases[ph] = phases.get(ph, 0) + 1
print("ba.jsonl records:", n, "phases:", phases)
print("first record keys:", sorted(first.keys()) if first else None)
for fn in sorted(glob.glob(os.path.join(P, "state", "*.npz"))):
    z = np.load(fn, allow_pickle=False)
    print(os.path.basename(fn), {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
print("dense files:", len(glob.glob(os.path.join(P, "dense", "*.npz"))))
for fn in ["graph.jsonl", "events.jsonl"]:
    with open(os.path.join(P, fn), encoding="utf-8") as f:
        print(fn, "lines:", sum(1 for _ in f))
