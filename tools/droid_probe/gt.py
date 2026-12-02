"""Ground-truth camera poses and epipolar geometry for EuRoC (research/probe_spec.md v1, section 3).

numpy only (no torch, no CUDA). Written for T-005, reused by T-007.

Conventions
-----------
- GT file ``external/DROID-SLAM/data/euroc_groundtruth/<seq>.txt``: ``timestamp[ns] x y z q1 q2 q3 q4``.
  VERIFIED CONTENT (T-005, see results/T-005/diag/gtdiag2.log, gtdiag3.log): compared with the original EuRoC IMU GT
  ``mav0/state_groundtruth_estimate0/data.csv`` (T_WB, q_RS_w first) at equal timestamps, on V1_01_easy and MH_01_easy,
  the file holds the **cam0 pose**: ``x y z`` = cam0 centre in world = (T_WB T_BC0) translation (0.00 mm), and the four
  quaternion columns, read in **w x y z** order, are the **inverse** rotation R_C0W (world -> cam0) (0.0000 deg).
  So   T_WC0 = [quat_wxyz(q)^T | p]   and   T_WB = T_WC0 T_BC0^-1   (``convention="droid_cam0"``, default).
  This differs from research/probe_spec.md v1 section 3, which describes the file as the body pose T_WB with a
  Hamilton w x y z quaternion; that literal reading is kept as ``convention="spec_v1_body"`` (for diagnostics only:
  it applies T_BC0 twice and inverts the rotation). evo's TUM reader (x y z w) is wrong for this file as well.
- Timestamps are integer nanoseconds (parsed from the text, never via float).
- fid = index into the sorted cam0 image list (the ``t`` passed to ``droid.track``; tracking uses stride 2).
- Rectified left camera (the camera DROID-SLAM sees):  ``T_W_Crect = T_WB @ T_BC0 @ [R_l^T | 0]`` (spec chain).
  T_BC0 = ``T_BS`` of ``mav0/cam0/sensor.yaml`` (cam0 -> body). R_l = left rectification rotation of the official
  ``evaluation_scripts/test_euroc.py``; ``cv2.initUndistortRectifyMap(K_l, d_l, R_l, P_l)`` gives X_rect = R_l X_cam0.
- Interpolation to an image timestamp: linear in translation, slerp in rotation of the body pose between the two
  bracketing GT samples. (The DROID-SLAM GT txt is sampled at image timestamps, so image queries hit a sample exactly.)
  Outside the GT range, or across a gap larger than ``max_gap_ns``, the pose is NaN and ``ok`` is False.
  (V1_01_easy: GT covers images 21..2890; fids 0..20 and 2891..2911 have no GT.)
- Negative control (T-005): ``EurocGT(seq, use_extrinsics=False)`` replaces T_BC0 by the identity in the chain above
  (T_WB itself is unchanged).
- Poses are 4x4 float64 matrices, camera -> world (T_wc). ``relative_pose(T_wc_i, T_wc_j)`` returns T_ji with
  X_j = T_ji X_i (camera i -> camera j), the convention of DROID-SLAM edge (i, j).

API
---
    import sys; sys.path.insert(0, r"D:/Robotics/DroidSLAM/tools/droid_probe"); import gt
    g = gt.EurocGT("V1_01_easy")             # or gt.EurocGT.from_files(gt_txt, sensor_yaml, image_ns)
    T_wc = g.T_wc_ns(ns)                     # (4,4) rectified left camera -> world at image timestamp ns (NaN if none)
    T_wb = g.T_wb_ns(ns)                     # (4,4) IMU body -> world
    T_wc = g.T_wc_fid(fid)                   # same, by frame id
    T_wc, ok = g.T_wc_fids(fids)             # (N,4,4), (N,) bool
    T_ji = gt.relative_pose(T_wc_i, T_wc_j)  # X_j = T_ji X_i
    K8 = gt.K_from_intrinsics(gt.intrinsics_net())   # video.intrinsics (1/8 scale, net px) -> 3x3
    F = gt.fundamental(T_ji, K8)             # p_j^T F p_i = 0 (homogeneous pixels)
    d = gt.epipolar_distance(F, p_i, p_j)    # distance of p_j to the line F p_i, in the pixel unit of K
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GT_DIR = ROOT / "external" / "DROID-SLAM" / "data" / "euroc_groundtruth"
EUROC_DIR = ROOT / "data" / "euroc"

# ---- official evaluation_scripts/test_euroc.py, left camera (unchanged values) ----
K_L = np.array([458.654, 0.0, 367.215, 0.0, 457.296, 248.375, 0.0, 0.0, 1.0]).reshape(3, 3)
D_L = np.array([-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05, 0.0])
R_L = np.array([
    0.999966347530033, -0.001422739138722922, 0.008079580483432283,
    0.001365741834644127, 0.9999741760894847, 0.007055629199258132,
    -0.008089410156878961, -0.007044357138835809, 0.9999424675829176]).reshape(3, 3)
P_L = np.array([435.2046959714599, 0, 367.4517211914062, 0, 0, 435.2046959714599, 252.2008514404297, 0,
                0, 0, 1, 0], dtype=float).reshape(3, 4)
INTRINSICS_RECT = (435.2046959714599, 435.2046959714599, 367.4517211914062, 252.2008514404297)  # fx fy cx cy, 752x480
HW_RAW = (480, 752)
IMAGE_SIZE = (320, 512)


def intrinsics_input(image_size=IMAGE_SIZE):
    """[fx, fy, cx, cy] of the resized network input (in px), scaled exactly like test_euroc.py."""
    fx, fy, cx, cy = INTRINSICS_RECT
    sx, sy = image_size[1] / HW_RAW[1], image_size[0] / HW_RAW[0]
    return np.array([fx * sx, fy * sy, cx * sx, cy * sy], float)


def intrinsics_net(image_size=IMAGE_SIZE):
    """[fx, fy, cx, cy] at 1/8 scale (net px) = what DROID-SLAM stores in video.intrinsics."""
    return intrinsics_input(image_size) / 8.0


def K_from_intrinsics(intr):
    fx, fy, cx, cy = [float(v) for v in np.asarray(intr, float).reshape(4)]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


# ---- rotations ----
def quat_wxyz_to_R(q):
    """Unit quaternion(s) [qw qx qy qz] -> rotation matrix (..., 3, 3)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def R_to_quat_wxyz(R):
    """Rotation matrix (3,3) -> unit quaternion [qw qx qy qz] with qw >= 0."""
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q, float)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def axis_angle_to_R(axis, angle_rad):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = skew(a)
    return np.eye(3) + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * (K @ K)


def rotation_angle_deg(R):
    c = (np.trace(np.asarray(R, float)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def slerp(q0, q1, a):
    """Spherical interpolation of unit quaternions (wxyz), a in [0, 1]."""
    q0 = np.asarray(q0, float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def skew(t):
    t = np.asarray(t, float).reshape(3)
    return np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]])


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, float).reshape(3)
    return T


def inv_T(T):
    """Inverse of rigid transform(s) (..., 4, 4)."""
    T = np.asarray(T, float)
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Ti = np.zeros_like(T)
    Rt = np.swapaxes(R, -1, -2)
    Ti[..., :3, :3] = Rt
    Ti[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, t)
    Ti[..., 3, 3] = 1.0
    return Ti


# ---- file readers ----
def read_gt_file(path):
    """EuRoC GT txt -> (ts_ns int64 [N], p [N,3], q_wxyz [N,4]); columns: ts[ns] x y z qw qx qy qz."""
    ts, p, q = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            c = s.replace(",", " ").split()
            ts.append(int(c[0].split(".")[0]))
            p.append([float(v) for v in c[1:4]])
            q.append([float(v) for v in c[4:8]])  # qw qx qy qz
    ts = np.array(ts, np.int64)
    o = np.argsort(ts, kind="stable")
    return ts[o], np.array(p, float)[o], np.array(q, float)[o]


def read_sensor_T_BS(yaml_path):
    """4x4 T_BS (sensor -> body) from a EuRoC sensor.yaml (parsed without a yaml dependency)."""
    txt = Path(yaml_path).read_text(encoding="utf-8")
    k = txt.index("T_BS")
    k = txt.index("data", k)
    a, b = txt.index("[", k), txt.index("]", k)
    vals = [float(v) for v in txt[a + 1:b].replace("\n", " ").split(",") if v.strip()]
    T = np.array(vals, float).reshape(4, 4)
    return T


def image_ns_list(seq, euroc_dir=EUROC_DIR):
    """Sorted cam0 image timestamps [ns]; list index = fid."""
    d = Path(euroc_dir) / seq / "mav0" / "cam0" / "data"
    return [int(p.stem) for p in sorted(d.glob("*.png"))]


# ---- GT poses ----
CONVENTIONS = ("droid_cam0", "spec_v1_body")


class EurocGT:
    """GT pose of the rectified left camera of a EuRoC sequence (see module docstring)."""

    def __init__(self, seq=None, use_extrinsics=True, max_gap_ns=100_000_000, gt_path=None, sensor_yaml=None,
                 image_ns=None, R_l=None, euroc_dir=EUROC_DIR, convention="droid_cam0"):
        if convention not in CONVENTIONS:
            raise ValueError(f"convention must be one of {CONVENTIONS}")
        if gt_path is None:
            gt_path = GT_DIR / f"{seq}.txt"
        if sensor_yaml is None:
            sensor_yaml = Path(euroc_dir) / seq / "mav0" / "cam0" / "sensor.yaml"
        if image_ns is None and seq is not None:
            image_ns = image_ns_list(seq, euroc_dir)
        self.seq = seq
        self.gt_path = str(gt_path)
        self.convention = convention
        self.ts, self.p, self.q = read_gt_file(gt_path)  # raw file columns (q = the 4 quaternion columns, as written)
        self.T_BC0_file = read_sensor_T_BS(sensor_yaml)
        R_file = quat_wxyz_to_R(self.q)  # (N,3,3)
        if convention == "droid_cam0":
            T_wc0 = np.tile(np.eye(4), (len(self.ts), 1, 1))
            T_wc0[:, :3, :3] = np.swapaxes(R_file, -1, -2)  # file rotation is world -> cam0
            T_wc0[:, :3, 3] = self.p  # cam0 centre in world
            T_wb = T_wc0 @ inv_T(self.T_BC0_file)
        else:  # literal probe_spec v1 section 3: file = body pose, Hamilton w x y z
            T_wb = np.tile(np.eye(4), (len(self.ts), 1, 1))
            T_wb[:, :3, :3] = R_file
            T_wb[:, :3, 3] = self.p
        self.T_wb_samples = T_wb
        self.p_b = T_wb[:, :3, 3].copy()
        self.q_b = np.stack([R_to_quat_wxyz(R) for R in T_wb[:, :3, :3]]) if len(T_wb) else np.zeros((0, 4))
        self.use_extrinsics = bool(use_extrinsics)
        self.T_BC = self.T_BC0_file.copy() if use_extrinsics else np.eye(4)
        self.R_l = R_L.copy() if R_l is None else np.asarray(R_l, float)
        self.T_C0_Crect = make_T(self.R_l.T, np.zeros(3))  # rectified -> original cam0
        self.T_B_Crect = self.T_BC @ self.T_C0_Crect
        self.max_gap_ns = int(max_gap_ns)
        self.image_ns = None if image_ns is None else [int(v) for v in image_ns]

    @classmethod
    def from_files(cls, gt_path, sensor_yaml, image_ns=None, **kw):
        return cls(seq=None, gt_path=gt_path, sensor_yaml=sensor_yaml, image_ns=image_ns, **kw)

    def T_wb_ns(self, ns):
        """(4,4) IMU body -> world at timestamp ns (int); NaN matrix if not covered by GT."""
        ns = int(ns)
        k = int(np.searchsorted(self.ts, ns))
        if k < len(self.ts) and self.ts[k] == ns:
            return self.T_wb_samples[k].copy()
        if k == 0 or k >= len(self.ts) or self.ts[k] - self.ts[k - 1] > self.max_gap_ns:
            return np.full((4, 4), np.nan)
        t0, t1 = int(self.ts[k - 1]), int(self.ts[k])
        a = (ns - t0) / float(t1 - t0)
        p = (1 - a) * self.p_b[k - 1] + a * self.p_b[k]
        q = slerp(self.q_b[k - 1], self.q_b[k], a)
        return make_T(quat_wxyz_to_R(q), p)

    def T_wc_ns(self, ns):
        """(4,4) rectified left camera -> world at timestamp ns; NaN if not covered by GT."""
        return self.T_wb_ns(ns) @ self.T_B_Crect

    def ns_of_fid(self, fid):
        if self.image_ns is None:
            raise ValueError("image timestamps unknown (pass seq or image_ns)")
        return self.image_ns[int(fid)]

    def T_wc_fid(self, fid):
        return self.T_wc_ns(self.ns_of_fid(fid))

    def T_wb_fid(self, fid):
        return self.T_wb_ns(self.ns_of_fid(fid))

    def T_wc_fids(self, fids):
        fids = np.asarray(fids).reshape(-1)
        T = np.stack([self.T_wc_fid(f) for f in fids]) if len(fids) else np.zeros((0, 4, 4))
        ok = np.isfinite(T).all(axis=(1, 2))
        return T, ok

    def has_gt_fid(self, fid):
        return bool(np.isfinite(self.T_wc_fid(fid)).all())


def write_droid_gt_row(ns, T_wb, T_BC0):
    """One GT text row in the verified DROID-SLAM file convention (for tests): cam0 centre + world->cam0 quaternion."""
    T_wc0 = np.asarray(T_wb, float) @ np.asarray(T_BC0, float)
    q = R_to_quat_wxyz(T_wc0[:3, :3].T)
    p = T_wc0[:3, 3]
    return f"{int(ns)}.0000000000 {p[0]:.10f} {p[1]:.10f} {p[2]:.10f} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} {q[3]:.12f}"


# ---- epipolar geometry ----
def relative_pose(T_wc_i, T_wc_j):
    """T_ji = T_wc_j^-1 T_wc_i (camera i -> camera j); works batched (..., 4, 4)."""
    return inv_T(T_wc_j) @ np.asarray(T_wc_i, float)


def essential(T_ji):
    T_ji = np.asarray(T_ji, float)
    return skew(T_ji[:3, 3]) @ T_ji[:3, :3]


def fundamental(T_ji, K):
    """F with p_j^T F p_i = 0 (homogeneous pixel coords of the same K in both views)."""
    Ki = np.linalg.inv(np.asarray(K, float))
    return Ki.T @ essential(T_ji) @ Ki


def epipolar_distance(F, p_i, p_j):
    """Distance of p_j [...,2] to the epipolar line F [p_i; 1] (p_i [...,2], broadcastable); unit = pixel unit of K."""
    F = np.asarray(F, float)
    p_i = np.asarray(p_i, float)
    p_j = np.asarray(p_j, float)
    l = p_i[..., 0:1] * F[:, 0] + p_i[..., 1:2] * F[:, 1] + F[:, 2]  # [..., 3]
    num = np.abs(l[..., 0] * p_j[..., 0] + l[..., 1] * p_j[..., 1] + l[..., 2])
    den = np.sqrt(l[..., 0] ** 2 + l[..., 1] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


def project(K, T_cw, X_w):
    """Pinhole projection of world points X_w [N,3] into a camera with world->camera T_cw. Returns (uv [N,2], z [N])."""
    Xc = (np.asarray(T_cw, float)[:3, :3] @ np.asarray(X_w, float).T).T + np.asarray(T_cw, float)[:3, 3]
    z = Xc[:, 2]
    uv = (np.asarray(K, float) @ (Xc / z[:, None]).T).T[:, :2]
    return uv, z
