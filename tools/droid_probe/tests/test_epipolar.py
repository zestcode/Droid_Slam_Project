"""Synthetic unit test for tools/droid_probe/gt.py (T-005). Independent of real data; exit code 0 iff all checks pass.

Checks
  1. random 3D points + known relative poses -> true correspondences have epipolar distance < 1e-6 net px
  2. the same correspondences with a 1 deg rotation perturbation in F -> median distance > 0.1 net px
  3. GT reader on constructed files: quaternion columns parsed in w x y z order, in the verified DROID-SLAM file
     convention (cam0 centre + world->cam0 rotation; T_WB = T_WC0 T_BC0^-1), integer-ns timestamps, sensor.yaml T_BS;
     the misreadings (x y z w order, and the literal probe_spec v1 "body pose" reading) are detected
  4. composition T_W_Crect = T_WB T_BC0 [R_l^T | 0] against an independent projection chain, end to end through
     EurocGT (constructed files): correct extrinsics -> < 1e-6 net px, negative control (T_BC0 := I) -> > 0.1 net px
  5. interpolation: slerp / linear midpoint of the body pose, out-of-range -> NaN, fid -> ns mapping
Quaternion -> matrix in the constructed data uses this file's own formula (q v q*), not gt.py.
Run:  python tools/droid_probe/tests/test_epipolar.py   (numpy only, CPU)
"""
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("droid_probe_gt", HERE.parent / "gt.py")
gt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gt)

K8 = gt.K_from_intrinsics(gt.intrinsics_net())  # 1/8-scale intrinsics of the 320x512 input (40x64 grid)
H8, W8 = 40, 64
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)


# ---- independent quaternion helpers (Hamilton, w x y z) ----
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def R_of_q(q):
    """Rotation matrix whose columns are q e_k q* (independent of gt.quat_wxyz_to_R)."""
    q = np.asarray(q, float) / np.linalg.norm(q)
    qc = q * np.array([1, -1, -1, -1])
    cols = [qmul(qmul(q, np.r_[0.0, e]), qc)[1:] for e in np.eye(3)]
    return np.stack(cols, 1)


def random_unit_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def T_of(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def random_rotation(rng, max_deg):
    return gt.axis_angle_to_R(rng.normal(size=3), np.radians(rng.uniform(0, max_deg)))


def synth_pair(rng, n=400):
    """Points seen by camera i (inside the 40x64 grid, depth 1..8 m) and camera j; returns p_i, p_j, T_ji."""
    for _ in range(100):
        R = random_rotation(rng, 25.0)
        t = rng.normal(size=3)
        t *= rng.uniform(0.05, 0.5) / np.linalg.norm(t)
        T_ji = gt.make_T(R, t)
        u = rng.uniform(0, W8 - 1, n)
        v = rng.uniform(0, H8 - 1, n)
        z = rng.uniform(1.0, 8.0, n)
        Xi = (np.linalg.inv(K8) @ np.stack([u, v, np.ones(n)])).T * z[:, None]
        p_j, zj = gt.project(K8, T_ji, Xi)  # T_ji maps camera i points to camera j (world := camera i)
        ok = zj > 0.1
        if ok.sum() > n // 2:
            return np.stack([u, v], 1)[ok], p_j[ok], T_ji
    raise RuntimeError("could not build a synthetic pair")


def test_true_correspondences_and_perturbation():
    rng = np.random.default_rng(0)
    dmax, meds, pooled_d = 0.0, [], []
    for _ in range(30):
        p_i, p_j, T_ji = synth_pair(rng)
        d = gt.epipolar_distance(gt.fundamental(T_ji, K8), p_i, p_j)
        dmax = max(dmax, float(np.max(d)))
        Rp = gt.axis_angle_to_R(rng.normal(size=3), np.radians(1.0)) @ T_ji[:3, :3]
        dp = gt.epipolar_distance(gt.fundamental(gt.make_T(Rp, T_ji[:3, 3]), K8), p_i, p_j)
        meds.append(float(np.median(dp)))
        pooled_d.append(dp)
    check("true correspondences: epipolar distance < 1e-6 net px (30 random poses)", dmax < 1e-6, f"max={dmax:.2e}")
    pooled = float(np.median(np.concatenate(pooled_d)))
    check("1 deg rotation perturbation: median distance > 0.1 net px", pooled > 0.1,
          f"pooled median={pooled:.3f}; per-pose medians min={min(meds):.3f} max={max(meds):.3f}")
    # distance is a point-line distance in pixels: scale of F must not matter, and swapping roles uses F^T
    p_i, p_j, T_ji = synth_pair(rng)
    F = gt.fundamental(T_ji, K8)
    d1 = gt.epipolar_distance(F, p_i, p_j)
    d2 = gt.epipolar_distance(7.3 * F, p_i, p_j)
    d3 = gt.epipolar_distance(F.T, p_j, p_i)
    check("F scale invariance and F^T for the reverse direction", np.allclose(d1, d2) and np.max(d3) < 1e-6)
    # a known offset perpendicular to the epipolar line is recovered exactly
    l = F @ np.array([p_i[0, 0], p_i[0, 1], 1.0])
    nrm = l[:2] / np.linalg.norm(l[:2])
    d4 = gt.epipolar_distance(F, p_i[:1], p_j[:1] + 0.37 * nrm)
    check("perpendicular offset of 0.37 px is measured as 0.37 px", abs(float(d4[0]) - 0.37) < 1e-6, f"{float(d4[0]):.6f}")


HEADER = "#timestamp [ns] p_RS_R_x [m] p_RS_R_y [m] p_RS_R_z [m] q_RS_w [] q_RS_x [] q_RS_y [] q_RS_z []\n"


def droid_row(ns, q_c0w, p_wc0):
    """A GT text row in the DROID-SLAM file convention: cam0 centre in world, then world->cam0 quaternion (w x y z)."""
    p, q = p_wc0, q_c0w
    return f"{ns}.0000000000 {p[0]:.10f} {p[1]:.10f} {p[2]:.10f} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} {q[3]:.12f}\n"


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write(HEADER)
        f.writelines(lines)


def write_sensor_yaml(path, T):
    d = ", ".join(f"{v:.12f}" for v in T.reshape(-1))
    with open(path, "w", encoding="utf-8") as f:
        f.write("# General sensor definitions.\nsensor_type: camera\ncomment: synthetic\n\n"
                "# Sensor extrinsics wrt. the body-frame.\nT_BS:\n  cols: 4\n  rows: 4\n"
                f"  data: [{d}]\n\nrate_hz: 20\nresolution: [752, 480]\n")


# EuRoC-like extrinsics (cam0 ~90 deg about z w.r.t. the IMU, a few cm lever arm)
T_BC0_EUROC = np.array([[0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975],
                        [0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768],
                        [-0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949],
                        [0.0, 0.0, 0.0, 1.0]])


def test_gt_reader(tmp):
    rng = np.random.default_rng(1)
    t0 = 1403715274312143104  # > 2^53: must survive parsing as an exact integer
    yp = os.path.join(tmp, "sensor.yaml")
    write_sensor_yaml(yp, T_BC0_EUROC)
    check("sensor.yaml T_BS parsed", np.allclose(gt.read_sensor_T_BS(yp), T_BC0_EUROC, atol=1e-11))
    rows, T_wb_true, ns = [], [], []
    for k in range(6):
        q_c0w = random_unit_quat(rng)
        p_wc0 = rng.normal(size=3)
        T_wc0 = T_of(R_of_q(q_c0w).T, p_wc0)
        T_wb_true.append(T_wc0 @ np.linalg.inv(T_BC0_EUROC))
        ns.append(t0 + k * 50_000_000 + (k % 2) * 128)
        rows.append(droid_row(ns[-1], q_c0w, p_wc0))
    gtp = os.path.join(tmp, "gt.txt")
    write_lines(gtp, rows)
    ts, _, _ = gt.read_gt_file(gtp)
    check("GT timestamps parsed as exact integer ns", [int(v) for v in ts] == ns)
    g = gt.EurocGT.from_files(gtp, yp)
    err_t = max(np.linalg.norm(g.T_wb_ns(ns[k])[:3, 3] - T_wb_true[k][:3, 3]) for k in range(6))
    err_r = max(np.abs(g.T_wb_ns(ns[k])[:3, :3] - T_wb_true[k][:3, :3]).max() for k in range(6))
    check("DROID convention decoded: T_WB = T_WC0 T_BC0^-1 recovered (w x y z columns, world->cam0 rotation)",
          err_t < 1e-8 and err_r < 1e-9, f"max dt={err_t:.1e} m, max |dR_ij|={err_r:.1e}")
    T_wr = [T_wb_true[k] @ T_BC0_EUROC @ T_of(gt.R_L.T, np.zeros(3)) for k in range(6)]
    err_c = max(np.abs(g.T_wc_ns(ns[k]) - T_wr[k]).max() for k in range(6))
    check("T_wc_ns = T_WB T_BC0 [R_l^T | 0] (rectified left camera)", err_c < 1e-8, f"max abs {err_c:.1e}")
    # misreadings must be detected (the test is discriminative)
    g_lit = gt.EurocGT.from_files(gtp, yp, convention="spec_v1_body")
    lit = min(gt.rotation_angle_deg(g_lit.T_wb_ns(ns[k])[:3, :3].T @ T_wb_true[k][:3, :3]) for k in range(6))
    check("literal probe_spec v1 reading (file = body pose) differs (> 1 deg)", lit > 1.0, f"min {lit:.1f} deg")
    _, _, qcols = gt.read_gt_file(gtp)
    mis = min(gt.rotation_angle_deg(R_of_q(np.roll(qcols[k], 1)) @ R_of_q(qcols[k]).T) for k in range(6))
    check("x y z w misread of the quaternion columns differs (> 1 deg)", mis > 1.0, f"min {mis:.1f} deg")
    # a known camera yaw of +90 deg (R_WC0 = Rz(+90)) is written as q_c0w = [cos45, 0, 0, -sin45]; must map x -> y
    gtp2 = os.path.join(tmp, "gt_yaw.txt")
    write_lines(gtp2, [droid_row(t0, np.array([np.cos(np.pi / 4), 0, 0, -np.sin(np.pi / 4)]), np.zeros(3))])
    yp_id = os.path.join(tmp, "sensor_id.yaml")
    write_sensor_yaml(yp_id, np.eye(4))
    g2 = gt.EurocGT.from_files(gtp2, yp_id, R_l=np.eye(3))
    check("constructed camera yaw +90 deg (w x y z columns) maps x -> y",
          np.allclose(g2.T_wc_ns(t0)[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-9))


def test_composition_end_to_end(tmp):
    rng = np.random.default_rng(2)
    t0 = 1403715274312143104
    R_l = random_rotation(rng, 2.0)  # small rectification rotation like EuRoC
    # two camera poses 50 ms apart (~8 deg, ~0.3 m), written in the DROID file convention
    q0 = random_unit_quat(rng)
    dq = np.r_[np.cos(np.radians(4.0)), np.sin(np.radians(4.0)) * rng.normal(size=3) / np.sqrt(3)]
    dq /= np.linalg.norm(dq)
    q1 = qmul(dq, q0)
    pc = [rng.normal(size=3)]
    pc.append(pc[0] + 0.3 * rng.normal(size=3) / np.sqrt(3))
    T_wc0 = [T_of(R_of_q(q0).T, pc[0]), T_of(R_of_q(q1).T, pc[1])]
    T_wb = [T @ np.linalg.inv(T_BC0_EUROC) for T in T_wc0]
    gtp = os.path.join(tmp, "gt2.txt")
    write_lines(gtp, [droid_row(t0, q0, pc[0]), droid_row(t0 + 50_000_000, q1, pc[1])])
    yp = os.path.join(tmp, "sensor2.yaml")
    write_sensor_yaml(yp, T_BC0_EUROC)
    img_ns = [t0, t0 + 50_000_000]
    g = gt.EurocGT.from_files(gtp, yp, image_ns=img_ns, R_l=R_l)
    gneg = gt.EurocGT.from_files(gtp, yp, image_ns=img_ns, R_l=R_l, use_extrinsics=False)

    def world_to_rect(k, Xw):  # independent chain: world -> body -> cam0 -> rectified (X_rect = R_l X_cam0)
        Rb, pb = T_wb[k][:3, :3], T_wb[k][:3, 3]
        Xb = (Rb.T @ (Xw - pb).T).T
        Xc0 = (T_BC0_EUROC[:3, :3].T @ (Xb - T_BC0_EUROC[:3, 3]).T).T
        return (R_l @ Xc0.T).T

    Tw0 = g.T_wc_fid(0)
    check("T_W_Crect equals T_WB T_BC0 [R_l^T|0]",
          np.allclose(Tw0, T_wb[0] @ T_BC0_EUROC @ T_of(R_l.T, np.zeros(3)), atol=1e-8))
    n = 500
    u, v, z = rng.uniform(0, W8 - 1, n), rng.uniform(0, H8 - 1, n), rng.uniform(1.0, 6.0, n)
    Xr0 = (np.linalg.inv(K8) @ np.stack([u, v, np.ones(n)])).T * z[:, None]
    Xw = (Tw0[:3, :3] @ Xr0.T).T + Tw0[:3, 3]
    check("independent chain reproduces camera-0 points", np.allclose(world_to_rect(0, Xw), Xr0, atol=1e-7))
    X1 = world_to_rect(1, Xw)
    ok = X1[:, 2] > 0.1
    p_i = np.stack([u, v], 1)[ok]
    p_j = (K8 @ (X1[ok] / X1[ok, 2:3]).T).T[:, :2]
    T_ji = gt.relative_pose(g.T_wc_fid(0), g.T_wc_fid(1))
    d = gt.epipolar_distance(gt.fundamental(T_ji, K8), p_i, p_j)
    check("end-to-end EurocGT (correct T_BC0): distance < 1e-6 net px", float(np.max(d)) < 1e-6, f"max={np.max(d):.2e}")
    Tn = gt.relative_pose(gneg.T_wc_fid(0), gneg.T_wc_fid(1))
    dn = gt.epipolar_distance(gt.fundamental(Tn, K8), p_i, p_j)
    check("negative control (T_BC0 := I): median distance > 0.1 net px", float(np.median(dn)) > 0.1,
          f"median={np.median(dn):.3f}")
    # interpolation of the body pose
    tm = t0 + 25_000_000
    Tm = g.T_wb_ns(tm)
    ang_total = gt.rotation_angle_deg(T_wb[0][:3, :3].T @ T_wb[1][:3, :3])
    ang_half = gt.rotation_angle_deg(T_wb[0][:3, :3].T @ Tm[:3, :3])
    check("slerp midpoint has half the rotation angle", abs(ang_half - ang_total / 2) < 1e-6,
          f"{ang_half:.6f} vs {ang_total / 2:.6f}")
    check("linear midpoint translation", np.allclose(Tm[:3, 3], 0.5 * (T_wb[0][:3, 3] + T_wb[1][:3, 3]), atol=1e-8))
    check("outside the GT range -> NaN / has_gt False",
          np.isnan(g.T_wc_ns(t0 - 1)).all() and np.isnan(g.T_wc_ns(t0 + 50_000_001)).all())
    _, okf = g.T_wc_fids([0, 1])
    check("fid -> ns mapping and T_wc_fids", okf.all() and np.allclose(g.T_wc_fid(1), g.T_wc_ns(img_ns[1])))


def main():
    test_true_correspondences_and_perturbation()
    with tempfile.TemporaryDirectory() as tmp:
        test_gt_reader(tmp)
        test_composition_end_to_end(tmp)
    n, k = len(RESULTS), sum(RESULTS)
    print(f"test_epipolar: {'ALL PASS' if k == n else 'FAIL'} {k}/{n}")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
