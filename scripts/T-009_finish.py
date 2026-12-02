"""T-009: metrics.json + figures/index.html. CPU only. Usage: python scripts/T-009_finish.py"""
import html
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = "T-009"
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
OUT = ROOT / "results" / T
PROBE = ROOT / "results" / "T-004" / "probe_r0" / "probe"
DISPATCH_EPOCH = 1796226957 - 20 * 60  # dispatch.json deadline_epoch - wall_min


def quat_xyzw_to_R(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def main():
    info = json.loads((OUT / "map_info.json").read_text(encoding="utf-8"))
    f1 = json.loads((FIG / "F1_framework.json").read_text(encoding="utf-8"))
    z = np.load(OUT / "map_points.npz")
    b2 = np.load(PROBE / "state" / "backend2_end.npz")
    kf = {int(f): k for k, f in enumerate(b2["fid"])}
    k = np.array([kf[int(f)] for f in z["fid"]])
    v, u = z["v"].astype(int), z["u"].astype(int)
    d = b2["disp"].astype(np.float64)[k, v, u]
    fx, fy, cx, cy = b2["intrinsics"].astype(np.float64)
    Tc = b2["T_cw"].astype(np.float64)[k]
    Xc = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones(len(u))], 1) / d[:, None]
    Xw = np.einsum("nji,nj->ni", quat_xyzw_to_R(Tc[:, 3:7]), Xc - Tc[:, :3])
    rel = np.abs(Xw - z["xyz"].astype(np.float64)).max(1) / (1 + np.abs(Xw).max(1))
    tum = np.loadtxt(ROOT / "results" / "T-004" / "probe_r0" / "traj_est.tum", comments="#")
    traj_diff = float(np.abs(np.load(OUT / "map_traj.npz")["xyz"] - tum[:, 1:4]).max())
    n_fig = sum((FIG / f).exists() for f in ["F1_framework.png", "F2_slam_map.png"])
    elapsed = round((time.time() - DISPATCH_EPOCH) / 60.0, 1)
    m = {
        "ticket": T, "method": "droid_slam_mono",
        "eval_cmd": "python scripts/T-009_map.py (official visualizer iproj + depth_filter on backend2_end); "
                    "python scripts/T-009_framework.py; python scripts/T-009_finish.py",
        "runs": [{"condition": "probe_r0", "run": 0, "status": "ok", "dir": "results/T-004/probe_r0"}],
        "summary": {
            "n_figures_ok": int(n_fig), "n_points": int(info["n_points"]), "n_keyframes": int(info["n_keyframes"]),
            "filter_thresh": info["filter_thresh"], "preproc_n_checked": int(info["preproc_n_checked"]),
            "preproc_max_mean_abs_diff": info["preproc_max_mean_abs_diff"],
            "rederive_max_rel_all_points": float(rel.max()), "traj_max_abs_diff_m": traj_diff,
            "mask_frac_of_all_pixels": round(info["n_points"] / (info["n_keyframes_state"] * 40 * 64), 4),
            "n_points_rendered": int(info["n_rendered"]), "n_frames_saved": int(info["n_frames_saved"]),
            "panels": f1["numbers"]["panels"],
            "panel2_new_edges": f1["numbers"]["panel2_new_edges"],
            "panel4_removed_edges": f1["numbers"]["panel4_removed_edges"],
            "panel4_removed_kf": len(f1["numbers"]["panel4_removed_kf"]),
            "panel5_long_pairs": f1["numbers"]["panel5_long_pairs"],
            "panel5_short_pairs": f1["numbers"]["panel5_short_pairs"],
            "elapsed_min": elapsed,
        },
    }
    (TD / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    caps = [("F1_framework.png", "DROID-SLAM as operations on the frame graph: initialize, add a keyframe with new "
             "edges (red), repeat dense BA (halo = pose update), slide the window (x = removed edges), then a "
             "global BA over all keyframes (orange = long-range edges)."),
            ("F2_slam_map.png", "EuRoC V1_01 monocular: camera trajectory (red), keyframe cameras (blue) and the "
             "dense point cloud filtered exactly like the official DROID-SLAM visualizer.")]
    body = "".join(f'<figure><img src="{f}" style="max-width:100%"><figcaption>{html.escape(t)}</figcaption>'
                   f"</figure>\n" for f, t in caps)
    (FIG / "index.html").write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>T-009</title></head>"
                                    f"<body><h1>T-009 figures</h1>\n{body}</body></html>\n", encoding="utf-8")
    print(json.dumps(m["summary"]))


if __name__ == "__main__":
    main()
