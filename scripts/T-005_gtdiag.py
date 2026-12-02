"""T-005 diagnostic: is the GT pose chain consistent with the SLAM keyframe rotations? (CPU, read-only)
Angle of relative rotation is invariant to conjugation (extrinsics), so it isolates timing / quaternion parsing."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "droid_probe"))
import gt
PROBE = ROOT / "results" / "T-004" / "probe_r0" / "probe"
SEQ = "V1_01_easy"
z = np.load(PROBE / "state" / "frontend_end.npz")
fid, Tcw = z["fid"].astype(int), z["T_cw"].astype(np.float64)
R_cw = gt.quat_wxyz_to_R(np.concatenate([Tcw[:, 6:7], Tcw[:, 3:6]], 1))
g = gt.EurocGT(SEQ)
ns = g.image_ns
gts = {int(t): k for k, t in enumerate(g.ts)}

def Rgt_body(f, order="wxyz", shift=0):
    t = ns[f + shift] if 0 <= f + shift < len(ns) else None
    if t is None or t not in gts: return None
    q = g.q[gts[t]]
    if order == "xyzw":  # treat columns as qx qy qz qw
        q = np.array([q[3], q[0], q[1], q[2]])
    return gt.quat_wxyz_to_R(q)

pairs = [(k, k + 1) for k in range(len(fid) - 1)]
for order in ("wxyz", "xyzw"):
    for shift in (-4, -2, -1, 0, 1, 2, 4):
        d = []
        for a, b in pairs:
            Ra, Rb = Rgt_body(fid[a], order, shift), Rgt_body(fid[b], order, shift)
            if Ra is None or Rb is None: continue
            ang_gt = gt.rotation_angle_deg(Ra.T @ Rb)            # body rotation angle (conjugation invariant)
            ang_est = gt.rotation_angle_deg(R_cw[b] @ R_cw[a].T)
            d.append(ang_est - ang_gt)
        d = np.array(d)
        print(f"order={order} shift={shift:+d}: n={len(d)} median|dAngle|={np.median(np.abs(d)):.3f} deg  mean dAngle={d.mean():+.3f}")
# best-fit constant rotation X with R_est_rel = X^T Rgt_rel X (hand-eye on rotations), via quaternion averaging
def rel(f0, f1):
    Ra, Rb = Rgt_body(f0), Rgt_body(f1)
    return None if Ra is None or Rb is None else Ra.T @ Rb   # body a -> body b expressed in a: R_wa^T R_wb
A, B = [], []
for a, b in pairs:
    Rg = rel(fid[a], fid[b])
    if Rg is None: continue
    Re = R_cw[b] @ R_cw[a].T   # camera a -> camera b (X_b = Re X_a); camera rel rotation R_ca^w... 
    A.append(Rg); B.append(Re)
# camera-frame relative rotation from GT with extrinsic R_bc: R_ji(cam) = (R_wb_j R_bc)^T (R_wb_i R_bc) = R_bc^T R_wb_j^T R_wb_i R_bc
# rotation part of the hand-eye: solve R_bc from axes: axis_cam = R_bc^T axis_body_inverse ... use Kabsch on rotation axes
def axis(R):
    w = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    return w / (np.linalg.norm(w) + 1e-12), gt.rotation_angle_deg(R)
P, Q = [], []
for Rg, Re in zip(A, B):
    # GT camera-frame rel rotation (i->j, X_j = R X_i) without extrinsic: R_wb_j^T R_wb_i = Rg^T
    ag, angg = axis(Rg.T); ae, ange = axis(Re)
    if angg > 2.0 and ange > 2.0:
        P.append(ag); Q.append(ae)
P, Q = np.array(P), np.array(Q)
H = P.T @ Q
U, S, Vt = np.linalg.svd(H)
D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
Rfit = Vt.T @ D @ U.T     # Q ~ Rfit P  ->  axis_cam = Rfit axis_body  ->  R_bc = Rfit^T
R_bc_fit = Rfit.T
print("n axes", len(P), "residual axis angle median deg:",
      np.degrees(np.median(np.arccos(np.clip(np.sum((P @ Rfit.T) * Q, 1), -1, 1)))))
np.set_printoptions(precision=4, suppress=True)
print("fitted R_BC (body->? camera rotation, columns = camera axes in body):\n", R_bc_fit)
print("T_BC0 rotation from sensor.yaml:\n", g.T_BC0_file[:3, :3])
print("T_BC0 * R_l^T:\n", g.T_BC0_file[:3, :3] @ gt.R_L.T)
Rrel = g.T_BC0_file[:3, :3].T @ R_bc_fit
print("angle between fitted and yaml (R_l ignored):", gt.rotation_angle_deg(Rrel), "deg")
# vicon0 extrinsic, if present
yv = ROOT / "data" / "euroc" / SEQ / "mav0" / "vicon0" / "sensor.yaml"
if yv.exists():
    Tv = gt.read_sensor_T_BS(yv)
    print("vicon0 T_BS rotation:\n", Tv[:3, :3])
    for name, Rc in (("T_BV^-1 T_BC0", Tv[:3, :3].T @ g.T_BC0_file[:3, :3]),):
        print(name, "angle to fit:", gt.rotation_angle_deg(Rc.T @ R_bc_fit))
