"""T-009 F2: Figure-1-style SLAM map (trajectory + dense points) from the T-004 probe_r0 export.
Read-only on results/T-004. Point cloud exactly as external/DROID-SLAM/droid_slam/visualization.py l.99-114.
Writes results/T-009/{frames/,map_points.npz,map.ply,map_traj.npz} and research/tickets/T-009/figures/F2_slam_map.*
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "droid_probe"))
import gt  # noqa: E402
import droid_backends  # noqa: E402
from lietorch import SE3  # noqa: E402

T = "T-009"
SEQ = "V1_01_easy"
RUN = ROOT / "results" / "T-004" / "probe_r0"
PROBE = RUN / "probe"
OUT = ROOT / "results" / T
FIG = ROOT / "research" / "tickets" / T / "figures"
FILTER_THRESH = 0.005

# ---- copied from scripts/T-005_figures.py (official image_stream preprocessing) ----
IMG_NS = gt.image_ns_list(SEQ)
_MAP = cv2.initUndistortRectifyMap(gt.K_L, gt.D_L, gt.R_L, gt.P_L[:3, :3], (752, 480), cv2.CV_32F)


def load_input_image(fid):
    """Network input of frame fid as RGB uint8 [320,512,3], rebuilt like test_euroc.image_stream (remap + bilinear)."""
    p = ROOT / "data" / "euroc" / SEQ / "mav0" / "cam0" / "data" / f"{IMG_NS[int(fid)]}.png"
    im = cv2.remap(cv2.imread(str(p)), _MAP[0], _MAP[1], interpolation=cv2.INTER_LINEAR)
    im = cv2.resize(im, (512, 320), interpolation=cv2.INTER_LINEAR)
    return im[:, :, ::-1].copy()


# ---- copied from scripts/T-007_lib.py ----
def quat_xyzw_to_R(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def load_state(tag):
    return dict(np.load(PROBE / "state" / f"{tag}.npz"))


def cam_centers(T_cw):
    T_ = np.asarray(T_cw, float).reshape(-1, 7)
    R, t = quat_xyzw_to_R(T_[:, 3:7]), T_[:, :3]
    return -np.einsum("nji,nj->ni", R, t)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frames").mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    s = load_state("backend2_end")
    for k in ["fid", "T_cw", "disp", "intrinsics"]:
        if k not in s:
            raise SystemExit(f"missing_variable {k} in backend2_end.npz")
    fids = s["fid"].astype(int)
    N = len(fids)
    print("backend2_end keys", sorted(s), "N", N, "disp", s["disp"].shape, s["disp"].dtype, "intr", s["intrinsics"])

    # ---- frames: every backend2_end keyframe + every frame with an exported image ----
    dense_fids = sorted(int(p.stem.split("_")[1]) for p in (PROBE / "dense").glob("feat_*.npz"))
    imgs = {}
    for f in sorted(set(fids.tolist()) | set(dense_fids)):
        im = load_input_image(f)
        imgs[f] = im
        cv2.imwrite(str(OUT / "frames" / f"{f:06d}.png"), im[:, :, ::-1])  # stored as RGB PNG
    diffs = []
    for f in dense_fids:
        z = np.load(PROBE / "dense" / f"feat_{f:06d}.npz")
        a = imgs[f].astype(np.float64).mean(-1)
        b = z["image"].astype(np.float64).mean(0)
        diffs.append(float(np.abs(a - b).mean()))
    print("preproc check n", len(diffs), "max mean abs diff", max(diffs) if diffs else None)

    # ---- official visualizer point cloud (visualization.py l.99-114) ----
    dev = "cuda"
    poses = torch.from_numpy(s["T_cw"].astype(np.float32)).to(dev).contiguous()
    disps = torch.from_numpy(s["disp"].astype(np.float32)).to(dev).contiguous()
    intr = torch.from_numpy(s["intrinsics"].astype(np.float32).reshape(-1)[:4]).to(dev).contiguous()
    ix = torch.arange(N, device=dev, dtype=torch.long)
    points = droid_backends.iproj(SE3(poses).inv().data, disps, intr).cpu()
    thresh = FILTER_THRESH * torch.ones_like(disps.mean(dim=[1, 2]))
    count = droid_backends.depth_filter(poses, disps, intr, ix, thresh).cpu()
    disps_c = disps.cpu()
    masks = ((count >= 2) & (disps_c > .5 * disps_c.mean(dim=[1, 2], keepdim=True)))
    print("points", tuple(points.shape), "count", tuple(count.shape), "mask frac", float(masks.float().mean()))

    m = masks.numpy()
    kk, vv, uu = np.nonzero(m)
    xyz = points.numpy()[kk, vv, uu].astype(np.float32)
    rgb = np.stack([imgs[int(fids[k])][3::8, 3::8][v, u] for k, v, u in zip(kk, vv, uu)]).astype(np.uint8) \
        if len(kk) else np.zeros((0, 3), np.uint8)
    cnt = count.numpy()[kk, vv, uu]
    # float64 re-check of the mask (acceptance uses float64 means)
    d64 = s["disp"].astype(np.float64)
    ok64 = d64[kk, vv, uu] > 0.5 * d64.mean(axis=(1, 2))[kk]
    print("float64 mask re-check failures", int((~ok64).sum()))
    np.savez_compressed(OUT / "map_points.npz", xyz=xyz, rgb=rgb, fid=fids[kk].astype(np.int32),
                        v=vv.astype(np.int16), u=uu.astype(np.int16), count=cnt.astype(np.int32),
                        filter_thresh=np.float64(FILTER_THRESH))
    n = len(xyz)
    with open(OUT / "map.ply", "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
                .encode("ascii"))
        rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        f.write(rec.tobytes())
    tum = np.loadtxt(RUN / "traj_est.tum", comments="#")
    traj = tum[:, 1:4].copy()
    np.savez(OUT / "map_traj.npz", xyz=traj)
    print("n_points", n, "n_keyframes", len(np.unique(fids[kk])), "traj", traj.shape)

    # ---- render ----
    def P(a):  # world (first camera: x right, y down, z forward) -> plot (x, z, -y): z-up for viewing
        a = np.asarray(a)
        return a[..., 0], a[..., 2], -a[..., 1]

    rng = np.random.default_rng(0)
    sel = np.arange(n) if n <= 300000 else rng.choice(n, 300000, replace=False)
    X, Y, Z = P(xyz[sel].astype(np.float64))
    lo = np.percentile(np.stack([X, Y, Z], 1), 1, axis=0)
    hi = np.percentile(np.stack([X, Y, Z], 1), 99, axis=0)
    tx, ty, tz = P(traj)
    lo = np.minimum(lo, [tx.min(), ty.min(), tz.min()])
    hi = np.maximum(hi, [tx.max(), ty.max(), tz.max()])
    pad = 0.03 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    inb = (X >= lo[0]) & (X <= hi[0]) & (Y >= lo[1]) & (Y <= hi[1]) & (Z >= lo[2]) & (Z <= hi[2])

    fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
    ax = fig.add_axes([0.0, 0.0, 1.0, 0.94], projection="3d")
    ax.scatter(X[inb], Y[inb], Z[inb], c=rgb[sel][inb] / 255.0, s=0.3, marker=".", linewidths=0,
               depthshade=False, rasterized=True)
    ax.plot(tx, ty, tz, color="#d62728", lw=1.6, zorder=5)
    R = quat_xyzw_to_R(s["T_cw"][:, 3:7].astype(np.float64))
    C = cam_centers(s["T_cw"])
    sc = 0.035 * float(np.max(hi - lo))
    corners = np.array([[-0.8, -0.5, 1.0], [0.8, -0.5, 1.0], [0.8, 0.5, 1.0], [-0.8, 0.5, 1.0]]) * sc
    for k in range(0, N, 10):
        cw = corners @ R[k] + C[k]  # R^T Xc + C (row form)
        loop = [C[k], cw[0], cw[1], C[k], cw[2], cw[3], C[k], cw[0], cw[1], cw[2], cw[3], cw[0]]
        lx, ly, lz = P(np.array(loop))
        ax.plot(lx, ly, lz, color="#1f4fd6", lw=0.8, zorder=6)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo))
    ax.view_init(elev=38, azim=-62)
    ax.set_axis_off()
    fig.text(0.5, 0.955, "EuRoC V1_01 · monocular", ha="center", va="center", fontsize=16)
    fig.savefig(FIG / "F2_slam_map.png", dpi=150)
    plt.close(fig)
    side = {"title": "EuRoC V1_01 · monocular: DROID-SLAM camera trajectory and dense map",
            "data_sources": ["results/T-004/probe_r0/probe/state/backend2_end.npz",
                             "results/T-004/probe_r0/traj_est.tum", "results/T-009/map_points.npz",
                             "results/T-009/map.ply", "results/T-009/map_traj.npz"],
            "numbers": {"n_points": int(n), "n_keyframes": int(len(np.unique(fids[kk]))),
                        "filter_thresh": FILTER_THRESH}}
    (FIG / "F2_slam_map.json").write_text(json.dumps(side, indent=2), encoding="utf-8")
    info = {"n_points": int(n), "n_keyframes": int(len(np.unique(fids[kk]))), "n_keyframes_state": int(N),
            "filter_thresh": FILTER_THRESH, "preproc_n_checked": len(diffs),
            "preproc_max_mean_abs_diff": max(diffs) if diffs else None, "mask64_failures": int((~ok64).sum()),
            "n_frames_saved": len(imgs), "n_rendered": int(inb.sum())}
    (OUT / "map_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
