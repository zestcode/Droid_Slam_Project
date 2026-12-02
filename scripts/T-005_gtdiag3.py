"""T-005 diagnostic 3: search quaternion column permutation / conjugation of the DROID GT file vs original EuRoC GT."""
import sys, itertools
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "droid_probe"))
import gt
SEQ = sys.argv[1] if len(sys.argv) > 1 else "V1_01_easy"
ts_d, p_d, q_d = gt.read_gt_file(gt.GT_DIR / f"{SEQ}.txt")
orig = {}
with open(ROOT / "data" / "euroc" / SEQ / "mav0" / "state_groundtruth_estimate0" / "data.csv") as f:
    for line in f:
        if line.startswith("#"): continue
        c = line.strip().split(",")
        orig[int(c[0])] = (np.array(c[1:4], float), np.array(c[4:8], float))
T_BC0 = gt.read_sensor_T_BS(ROOT / "data" / "euroc" / SEQ / "mav0" / "cam0" / "sensor.yaml")
idx = [k for k, t in enumerate(ts_d) if int(t) in orig][::25]
frames = {"body S": np.eye(3), "cam0": T_BC0[:3, :3]}
out = []
for perm in itertools.permutations(range(4)):
    for conj in (False, True):
        for fn, Rx in frames.items():
            errs = []
            for k in idx:
                pb, qb = orig[int(ts_d[k])]
                R_true = gt.quat_wxyz_to_R(qb) @ Rx                  # frame -> world
                q = q_d[k][list(perm)]                                # file columns reordered into w x y z
                R = gt.quat_wxyz_to_R(q)
                if conj: R = R.T
                errs.append(gt.rotation_angle_deg(R.T @ R_true))
            out.append((np.median(errs), np.max(errs), perm, conj, fn))
out.sort(key=lambda r: r[0])
print(f"{SEQ}: best candidates (file columns [c4 c5 c6 c7] -> w x y z = columns perm):")
for r in out[:6]:
    print(f"  median {r[0]:8.4f} deg  max {r[1]:8.4f}  perm={r[2]} conj={r[3]} frame={r[4]}")
