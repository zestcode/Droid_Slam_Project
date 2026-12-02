"""T-007 shared helpers: read-only loaders and geometry for the T-004 probe_r0 dump (V1_01_easy, L1).

Read-only on results/T-004 and results/T-005. Conventions (research/probe_spec.md v1 + errata v1.1, T-004/T-005/T-006 notes):
- poses in the dump are world->camera T_cw, lietorch layout [tx ty tz qx qy qz qw]; camera centre C = -R_cw^T t_cw;
- fid = image index (sorted cam0 list); GT txt rows sampled at image timestamps; exact integer-ns matching;
- GT positions for ATE = file columns x y z (cam0 centre = rectified-left centre); GT rotations for RPE come from
  tools/droid_probe/gt.py (default convention droid_cam0, rectified left camera, i.e. the camera DROID sees);
- kf_init.npz: entries with removed == False are the final keyframes (same fids as frontend_end.npz);
- filler graphs (gid fill<b>) use image indices as fids, may contain [f, f] edges and are not sorted.

Loaded by scripts/T-007_analyze.py and scripts/T-007_figures.py via importlib (the file name contains a hyphen).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ = "V1_01_easy"
RUN = ROOT / "results" / "T-004" / "probe_r0"
PROBE = RUN / "probe"
T005 = ROOT / "results" / "T-005"
OUT = ROOT / "results" / "T-007"
TD = ROOT / "research" / "tickets" / "T-007"
FIG = TD / "figures"
STAGES = ["kf_init", "frontend_end", "backend1_end", "backend2_end", "full"]
PHASES = ["init", "frontend", "backend1", "backend2", "filler"]
PAPER_REF = {"full_m": 0.037, "odometry_m": 0.103}
GT_WORSE_RATIO = 1.05          # ticket: mean rotation RPE rises by more than 5 %  -> ba_gt_worse
GAP_FACTOR = 2.0               # ticket: fid gap > 2 x median keyframe interval   -> motion_filter_gap
PCTL = 10                      # ticket: below the 10th percentile                -> low_confidence / few_edges

sys.path.insert(0, str(ROOT / "tools" / "droid_probe"))
import gt  # noqa: E402  (T-005 GT tool, default convention droid_cam0)


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_state(tag):
    return dict(np.load(PROBE / "state" / f"{tag}.npz"))


# ---------------------------------------------------------------- rotations / poses
def quat_xyzw_to_R(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def R_to_quat_xyzw(R):
    """Rotation matrices (...,3,3) -> quaternions [qx qy qz qw] with qw >= 0."""
    R = np.asarray(R, float)
    sh = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    out = np.empty((len(Rf), 4))
    for k, M in enumerate(Rf):
        q = gt.R_to_quat_wxyz(M)  # w x y z
        out[k] = [q[1], q[2], q[3], q[0]]
    return out.reshape(sh + (4,))


def Tcw_split(T_cw):
    """lietorch [t, q_xyzw] world->camera -> (R_cw (N,3,3), t_cw (N,3))."""
    T = np.asarray(T_cw, float).reshape(-1, 7)
    return quat_xyzw_to_R(T[:, 3:7]), T[:, :3]


def cam_centers(T_cw):
    R, t = Tcw_split(T_cw)
    return -np.einsum("nji,nj->ni", R, t)


def R_wc_of(T_cw):
    R, _ = Tcw_split(T_cw)
    return np.swapaxes(R, -1, -2)


def rot_angle_deg(R):
    R = np.asarray(R, float)
    c = (np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


# ---------------------------------------------------------------- SO3 / SE3 (lietorch conventions)
def so3_log(R):
    R = np.asarray(R, float)
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-8:
        return 0.5 * w
    return th / (2 * np.sin(th)) * w


def so3_exp(phi):
    th = np.linalg.norm(phi)
    K = gt.skew(phi)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * (K @ K)


def so3_left_jacobian(phi):
    th = np.linalg.norm(phi)
    K = gt.skew(phi)
    if th < 1e-8:
        return np.eye(3) + 0.5 * K + K @ K / 6.0
    return np.eye(3) + (1 - np.cos(th)) / th ** 2 * K + (th - np.sin(th)) / th ** 3 * (K @ K)


def se3_pow(R, t, a):
    """(R, t)^a along the SE3 geodesic: exp(a * log(T)) with lietorch's [tau, phi] tangent."""
    phi = so3_log(R)
    tau = np.linalg.solve(so3_left_jacobian(phi), t)
    phi_a, tau_a = a * phi, a * tau
    return so3_exp(phi_a), so3_left_jacobian(phi_a) @ tau_a


# ---------------------------------------------------------------- alignment
def umeyama_sim3(est, ref):
    """Sim(3) (s, R, t) minimising |ref - (s R est + t)|^2 (same model as evo align=True, correct_scale=True)."""
    est = np.asarray(est, float)
    ref = np.asarray(ref, float)
    mu_e, mu_r = est.mean(0), ref.mean(0)
    E, Rf = est - mu_e, ref - mu_r
    C = Rf.T @ E / len(est)
    U, D, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_e = (E ** 2).sum() / len(est)
    s = np.trace(np.diag(D) @ S) / var_e
    t = mu_r - s * R @ mu_e
    return float(s), R, t


def apply_sim3(s, R, t, X):
    return s * (np.asarray(X, float) @ R.T) + t


# ---------------------------------------------------------------- GT
class GT:
    """Exact-ns GT lookups for fids: positions (file x y z) and rectified-left camera rotations (gt.py droid_cam0)."""

    def __init__(self, seq=SEQ):
        self.g = gt.EurocGT(seq)  # default convention droid_cam0
        self.image_ns = self.g.image_ns
        self.ns_to_row = {int(v): k for k, v in enumerate(self.g.ts)}
        self.n_images = len(self.image_ns)
        self._Twc = {}

    def has(self, fid):
        return int(self.image_ns[int(fid)]) in self.ns_to_row

    def pos(self, fid):
        return self.g.p[self.ns_to_row[int(self.image_ns[int(fid)])]]

    def T_wc(self, fid):
        fid = int(fid)
        if fid not in self._Twc:
            self._Twc[fid] = self.g.T_wc_fid(fid)
        return self._Twc[fid]


def keyframe_ate(G, fids, T_cw):
    """Sim(3) ATE of camera centres vs GT positions (exact ns match). Returns dict with per-pose errors."""
    C = cam_centers(T_cw)
    fids = np.asarray(fids).astype(int)
    m = np.array([G.has(f) for f in fids])
    est = C[m]
    ref = np.array([G.pos(f) for f in fids[m]])
    s, R, t = umeyama_sim3(est, ref)
    al = apply_sim3(s, R, t, est)
    err = np.linalg.norm(ref - al, axis=1)
    return {"rmse": float(np.sqrt((err ** 2).mean())), "n": int(m.sum()), "fid": fids[m], "err": err,
            "aligned": al, "ref": ref, "s": s, "R": R, "t": t, "mask": m}


def evo_ate(est_tum, seq=SEQ):
    """ATE exactly like the official test_euroc.py (evo APE translation part, Sim3)."""
    from evo.core import sync
    from evo.core.metrics import PoseRelation
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface
    import evo.main_ape as main_ape
    gt_txt = ROOT / "external" / "DROID-SLAM" / "data" / "euroc_groundtruth" / f"{seq}.txt"
    ref = file_interface.read_tum_trajectory_file(str(gt_txt))
    ref = PoseTrajectory3D(positions_xyz=ref.positions_xyz, orientations_quat_wxyz=ref.orientations_quat_wxyz,
                           timestamps=ref.timestamps / 1e9)
    est = file_interface.read_tum_trajectory_file(str(est_tum))
    ref, est = sync.associate_trajectories(ref, est)
    res = main_ape.ape(ref, est, pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
    return float(res.stats["rmse"]), len(ref.timestamps)


def read_tum_ns(p):
    """traj_est.tum -> (ns int64 [N], xyz [N,3], q_xyzw [N,4]); timestamps parsed as text (9 decimals) -> exact ns."""
    ns, xyz, q = [], [], []
    with open(p, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            c = s.split()
            a, _, b = c[0].partition(".")
            ns.append(int(a) * 10 ** 9 + int((b + "000000000")[:9]))
            xyz.append([float(v) for v in c[1:4]])
            q.append([float(v) for v in c[4:8]])
    return np.array(ns, np.int64), np.array(xyz, float), np.array(q, float)


def wmedian(v, w):
    v = np.asarray(v, float).ravel()
    w = np.asarray(w, float).ravel()
    if len(v) == 0:
        return float("nan")
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, 0.5 * cw[-1])])
