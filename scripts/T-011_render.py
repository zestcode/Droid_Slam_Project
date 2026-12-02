"""T-011 (copied from T-010_render.py; changes: sequence, official calib/tum3.txt, misc/renderoption.json,
one create_camera_actor(False, scale=0.02) every 3rd keyframe, viewpoint outside the trajectory loop looking at the
point-cloud median, azimuth along the 2nd principal direction of the trajectory, 5-95% framing, extra views at
+120 / +240 deg).

Colour point cloud + Figure-1-style capture from a demo.py reconstruction.

Re-implements external/DROID-SLAM/view_reconstruction.py lines 16-56 (filter_thresh 0.005, filter_count 3 = its
command-line default), then captures the Open3D Visualizer scene (points + one create_camera_actor(False) per keyframe)
to a 1920x1080 PNG (visible=False first; visible=True only if that capture is blank).

usage: python scripts/T-010_render.py <seq> [--visible]
"""
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\Robotics\DroidSLAM")
DROID = ROOT / "external" / "DROID-SLAM"
sys.path.insert(0, str(DROID))                 # droid_backends*.pyd
sys.path.append(str(DROID / "droid_slam"))     # same as view_reconstruction.py: sys.path.append("droid_slam")

import droid_backends  # noqa: E402
import open3d as o3d  # noqa: E402
from lietorch import SE3  # noqa: E402
from visualization import create_camera_actor  # noqa: E402

T = "T-011"
OUT = ROOT / "results" / T
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
INTV = TD / "intervention"
FILTER_THRESH = 0.005   # view_reconstruction.py default
FILTER_COUNT = 3        # view_reconstruction.py command-line default (--filter_count)
W, H = 1920, 1080
NAMES = {"rgbd_dataset_freiburg3_long_office_household": ("F1_fr3_long_office", "fr3_long_office",
                                                         "TUM fr3/long_office_household \u00b7 monocular")}
OFFICIAL_CALIB = DROID / "calib" / "tum3.txt"
RENDER_JSON = DROID / "misc" / "renderoption.json"
CAM_EVERY, CAM_SCALE = 3, 0.02
AZIMUTHS = {"": 0.0, "_b": 120.0, "_c": 240.0}


def colourfulness(img):
    """mean |R-G| + mean |G-B| of uint8 BGR images [N,3,H,W] (same measure as the acceptance check)."""
    return float(np.abs(img[:, 2].astype(np.int32) - img[:, 1]).mean() + np.abs(img[:, 1].astype(np.int32) - img[:, 0]).mean())


def extract(seq):
    """view_reconstruction.py lines 17-37, keeping per-point (keyframe, v, u, count)."""
    blob = torch.load(OUT / f"{seq}_r0" / "reconstruction.pth")
    images = blob["images"].cuda()[..., ::2, ::2]
    disps = blob["disps"].cuda()[..., ::2, ::2]
    poses = blob["poses"].cuda()
    intrinsics = 4 * blob["intrinsics"].cuda()
    disps = disps.contiguous()

    index = torch.arange(len(images), device="cuda")
    thresh = FILTER_THRESH * torch.ones_like(disps.mean(dim=[1, 2]))
    points = droid_backends.iproj(SE3(poses).inv().data, disps, intrinsics[0])
    colors = images[:, [2, 1, 0]].permute(0, 2, 3, 1)          # uint8 RGB (official divides by 255 for Open3D)
    counts = droid_backends.depth_filter(poses, disps, intrinsics[0], index, thresh)
    mask = (counts >= FILTER_COUNT) & (disps > .25 * disps.mean())

    # borderline check only (not used for the mask): same mask with a float64 mean
    d64 = disps.double()
    mask64 = (counts >= FILTER_COUNT) & (d64 > .25 * d64.mean())
    n_mask_diff_fp64 = int((mask != mask64).sum())

    nz = torch.nonzero(mask)                                   # row-major, same order as points[mask]
    xyz = points[mask]
    assert torch.equal(xyz, points[nz[:, 0], nz[:, 1], nz[:, 2]])
    pts = {
        "xyz": xyz.cpu().numpy().astype(np.float32),
        "rgb": colors[mask].cpu().numpy().astype(np.uint8),
        "idx": nz[:, 0].cpu().numpy().astype(np.int32),
        "v": nz[:, 1].cpu().numpy().astype(np.int32),
        "u": nz[:, 2].cpu().numpy().astype(np.int32),
        "count": counts[mask].cpu().numpy().astype(np.int32),
        "filter_thresh": np.float64(FILTER_THRESH),
        "filter_count": np.int32(FILTER_COUNT),
    }
    pose_mats = SE3(poses).inv().matrix().cpu().numpy()       # camera -> world, as view_reconstruction.py
    info = {
        "keys": sorted(blob.keys()),
        "shapes": {k: list(v.shape) for k, v in blob.items()},
        "dtypes": {k: str(v.dtype) for k, v in blob.items()},
        "n_keyframes": int(len(blob["images"])),
        "tstamps_first_last": [float(blob["tstamps"][0]), float(blob["tstamps"][-1])],
        "intrinsics_kf0_x4": [float(x) for x in intrinsics[0].cpu()],
        "colourfulness": round(colourfulness(blob["images"].numpy()), 3),
        "disp_mean_grid2": float(disps.mean()),
        "n_grid_points": int(disps.numel()),
        "n_points": int(mask.sum()),
        "n_mask_diff_if_fp64_mean": n_mask_diff_fp64,
    }
    return blob, pts, pose_mats, info


def evidence_panel(seq, blob, short):
    """3 keyframes (first / middle / last): colour image | upsampled disparity. No text."""
    import cv2
    imgs = blob["images"].numpy()
    disps = blob["disps"].numpy()
    n = len(imgs)
    rows = []
    for k in [0, n // 2, n - 1]:
        im = imgs[k].transpose(1, 2, 0)[::2, ::2]               # BGR for cv2
        d = disps[k][::2, ::2]
        dn = np.clip(d / max(np.percentile(d, 98), 1e-6), 0, 1)
        dc = cv2.applyColorMap((dn * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        rows.append(np.concatenate([im, dc], 1))
    cv2.imwrite(str(INTV / f"recon_3kf_{short}.png"), np.concatenate(rows, 0))


def rot_about(axis, v, deg):
    a = np.deg2rad(deg)
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (axis @ v) * (1 - np.cos(a))


def view_extrinsic(xyz, pose_mats, elev_deg, azim_deg=0.0, vfov_deg=45.0, fill=0.88):
    """Eye outside the trajectory loop, looking at the point-cloud median; horizontal direction along the trajectory's
    2nd principal direction (rotated by azim_deg about up); distance so the 5-95% box of the points fills the frame."""
    centre = np.median(xyz.astype(np.float64), 0)
    rng = np.random.default_rng(0)
    sub = xyz[rng.choice(len(xyz), size=min(len(xyz), 200000), replace=False)].astype(np.float64)
    lo, hi = np.percentile(sub, 5, 0), np.percentile(sub, 95, 0)
    sub = sub[np.all((sub >= lo) & (sub <= hi), 1)]
    up = -pose_mats[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    cams = pose_mats[:, :3, 3].astype(np.float64)
    ch = (cams - centre) - np.outer((cams - centre) @ up, up)               # trajectory in the horizontal plane
    ev, evec = np.linalg.eigh(np.cov(ch.T))
    fh = evec[:, -2] - up * (evec[:, -2] @ up)                              # 2nd principal direction (horizontal)
    fh /= np.linalg.norm(fh)
    fh = rot_about(up, fh, azim_deg)
    fh /= np.linalg.norm(fh)
    el = np.deg2rad(elev_deg)
    dvec = -fh * np.cos(el) + up * np.sin(el)                               # lookat -> eye
    z = -dvec
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    f = (H / 2) / np.tan(np.deg2rad(vfov_deg) / 2)
    ext = np.max(hi - lo)
    m_out = float(np.max(ch @ (-fh)))                                       # furthest camera towards the eye side
    D = max(0.1 * ext, 1.1 * m_out / np.cos(el))                            # eye outside the trajectory loop
    for _ in range(200):
        eye = centre + D * dvec
        pc = (sub - eye) @ R.T
        front = pc[:, 2] > 1e-6
        u = f * pc[:, 0] / np.where(front, pc[:, 2], 1) + W / 2
        v = f * pc[:, 1] / np.where(front, pc[:, 2], 1) + H / 2
        inside = front & (np.abs(u - W / 2) <= fill * W / 2) & (np.abs(v - H / 2) <= fill * H / 2)
        if inside.mean() >= 0.98:
            break
        D *= 1.05
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = -R @ eye
    return E, f, {"centre": centre.tolist(), "eye": eye.tolist(), "up": up.tolist(), "elev_deg": elev_deg,
                  "azim_deg": azim_deg, "traj_pca_eigvals": ev.tolist(), "vfov_deg": vfov_deg, "distance": float(D),
                  "eye_outside_traj": bool(D * np.cos(el) > m_out), "inside_frac": float(inside.mean()),
                  "frame_percentiles": [5, 95]}


def capture(pts, pose_mats, E, f, out_png, visible):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts["xyz"].astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(pts["rgb"].astype(np.float64) / 255.0)
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=T, width=W, height=H, visible=visible)
    vis.get_render_option().load_from_json(str(RENDER_JSON))     # official misc/renderoption.json (white, point 2)
    vis.add_geometry(pcd)
    for i in range(0, len(pose_mats), CAM_EVERY):
        cam_actor = create_camera_actor(False, scale=CAM_SCALE)
        cam_actor.transform(pose_mats[i])
        vis.add_geometry(cam_actor)
    ctr = vis.get_view_control()
    prm = ctr.convert_to_pinhole_camera_parameters()
    prm.intrinsic.set_intrinsics(W, H, f, f, W / 2 - 0.5, H / 2 - 0.5)
    prm.extrinsic = E
    ok = ctr.convert_from_pinhole_camera_parameters(prm, allow_arbitrary=True)
    for _ in range(3):
        vis.poll_events()
        vis.update_renderer()
    vis.capture_screen_image(str(out_png), do_render=True)
    vis.destroy_window()
    return bool(ok)


def is_blank(png):
    from PIL import Image
    a = np.asarray(Image.open(png).convert("RGB")).astype(np.int32)
    nonwhite = (a.sum(2) < 3 * 250).mean()
    return bool(nonwhite < 0.005 or a.max() < 5), float(nonwhite), list(Image.open(png).size)


def add_title(png, title):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(png).convert("RGB")
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 40)
    dr.text((32, 22), title, fill=(30, 30, 30), font=font)
    im.save(png, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("--visible", action="store_true", help="force visible=True")
    ap.add_argument("--elev", type=float, default=35.0)
    a = ap.parse_args()
    seq = a.seq
    stem, short, title = NAMES[seq]
    FIG.mkdir(parents=True, exist_ok=True)
    INTV.mkdir(parents=True, exist_ok=True)

    blob, pts, pose_mats, info = extract(seq)
    np.savez_compressed(OUT / f"{seq}_points.npz", **pts)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts["xyz"].astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(pts["rgb"].astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(str(OUT / f"{seq}.ply"), pcd)

    # setup / reconstruction evidence
    run = json.loads((OUT / f"{seq}_r0" / "run.json").read_text(encoding="utf-8"))
    flags = sorted({x.split("=")[0] for x in run["cmd"] if x.startswith("--")})
    tree = ast.parse((DROID / "demo.py").read_text(encoding="utf-8"))
    defaults = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args:
            a0 = node.args[0]
            if isinstance(a0, ast.Constant) and str(a0.value).startswith("--"):
                for kw in node.keywords:
                    if kw.arg == "default":
                        defaults[a0.value[2:]] = ast.literal_eval(kw.value)
    calib_path = [x.split("=", 1)[1] for x in run["cmd"] if x.startswith("--calib=")][0]
    calib = np.loadtxt(calib_path).ravel().tolist()
    official = np.loadtxt(OFFICIAL_CALIB).ravel().tolist()
    evidence_panel(seq, blob, short)

    views, tried = {}, {}
    for suf, az in AZIMUTHS.items():
        png = FIG / f"{stem}{suf}.png"
        E, f, view = view_extrinsic(pts["xyz"], pose_mats, a.elev, az)
        views[png.name] = view
        tried[png.name] = []
        for visible in ([True] if a.visible else [False, True]):
            ok = capture(pts, pose_mats, E, f, png, visible)
            blank, nonwhite, size = is_blank(png)
            tried[png.name].append({"visible": visible, "view_set_ok": ok, "blank": blank,
                                    "nonwhite_frac": round(nonwhite, 4), "size": size})
            print(f"{seq}{suf}: capture visible={visible} blank={blank} nonwhite={nonwhite:.4f} size={size}", flush=True)
            if not blank:
                break
        add_title(png, title)

    rec = {"seq": seq, "run_status": run["status"], "flags_passed": flags,
           "demo_defaults_used": {k: v for k, v in defaults.items() if "--" + k not in flags},
           "calib_path": calib_path, "calib_file": calib,
           "calib_equals_official_tum3": bool(len(calib) == len(official)
                                              and np.allclose(calib, official, atol=1e-12, rtol=0)),
           "render_option_json": str(RENDER_JSON), "camera_actor": {"every": CAM_EVERY, "scale": CAM_SCALE, "g": False},
           "reconstruction": info, "filter": {"thresh": FILTER_THRESH, "count_min": FILTER_COUNT,
                                              "disp_min": "0.25 x disps.mean()"},
           "views": views, "captures": tried}
    (INTV / f"recon_check_{short}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    for suf, az in AZIMUTHS.items():
        png = FIG / f"{stem}{suf}.png"
        sidecar = {"title": title,
                   "data_sources": [f"results/T-011/{seq}_r0/reconstruction.pth", f"results/T-011/{seq}_points.npz",
                                    "scripts/T-011_render.py"],
                   "numbers": {"seq": seq, "n_points": int(len(pts["xyz"])), "n_keyframes": info["n_keyframes"],
                               "filter_thresh": FILTER_THRESH, "filter_count": FILTER_COUNT, "azim_deg": az}}
        png.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    print(json.dumps({"seq": seq, "n_points": sidecar["numbers"]["n_points"], "n_keyframes": info["n_keyframes"],
                      "colourfulness": info["colourfulness"], "n_mask_diff_if_fp64_mean": info["n_mask_diff_if_fp64_mean"],
                      "views": views, "captures": tried}), flush=True)


if __name__ == "__main__":
    main()
