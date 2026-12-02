"""T-005 diagnostic 2: what frame / quaternion order does external/DROID-SLAM/data/euroc_groundtruth/<seq>.txt hold?
Compare with the original EuRoC state_groundtruth_estimate0/data.csv (IMU body S, q_RS_w first) at equal timestamps."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "droid_probe"))
import gt
SEQ = sys.argv[1] if len(sys.argv) > 1 else "V1_01_easy"
ts_d, p_d, q_d = gt.read_gt_file(gt.GT_DIR / f"{SEQ}.txt")       # columns 4:8 as written in the file
orig = {}
with open(ROOT / "data" / "euroc" / SEQ / "mav0" / "state_groundtruth_estimate0" / "data.csv") as f:
    for line in f:
        if line.startswith("#"): continue
        c = line.strip().split(",")
        orig[int(c[0])] = (np.array(c[1:4], float), np.array(c[4:8], float))
T_BC0 = gt.read_sensor_T_BS(ROOT / "data" / "euroc" / SEQ / "mav0" / "cam0" / "sensor.yaml")
idx = [k for k, t in enumerate(ts_d) if int(t) in orig]
print(f"{SEQ}: DROID GT rows {len(ts_d)}, with exact timestamp in original csv: {len(idx)}")
res = {}
cands = {
    "file=wxyz (spec)": lambda q: q,
    "file=xyzw (TUM)": lambda q: np.array([q[3], q[0], q[1], q[2]]),
}
frames = {
    "body S": np.eye(4),
    "cam0 (T_WB T_BC0)": T_BC0,
    "rect cam (T_WB T_BC0 R_l^T)": T_BC0 @ gt.make_T(gt.R_L.T, np.zeros(3)),
}
dp = {fn: [] for fn in frames}
dr = {(cn, fn): [] for cn in cands for fn in frames}
for k in idx[::10]:
    pb, qb = orig[int(ts_d[k])]
    T_WB = gt.make_T(gt.quat_wxyz_to_R(qb), pb)
    for fn, X in frames.items():
        T = T_WB @ X
        dp[fn].append(np.linalg.norm(T[:3, 3] - p_d[k]))
        for cn, conv in cands.items():
            Rf = gt.quat_wxyz_to_R(conv(q_d[k]))
            dr[(cn, fn)].append(gt.rotation_angle_deg(Rf.T @ T[:3, :3]))
for fn in frames:
    print(f"  position: DROID file vs {fn:30s} median {1000*np.median(dp[fn]):8.2f} mm  max {1000*np.max(dp[fn]):8.2f} mm")
for (cn, fn), v in dr.items():
    print(f"  rotation: DROID file read as {cn:18s} vs {fn:30s} median {np.median(v):8.3f} deg  max {np.max(v):8.3f}")
