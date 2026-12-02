"""EuRoC runner for the original DROID-SLAM (T-001).

Same algorithm path and defaults as the official external/DROID-SLAM/evaluation_scripts/test_euroc.py:
synchronous Droid, tracking with stride 2, terminate() fills all frames with stride 1, image size 320x512.
No algorithm parameter is overridden at run time; the 13 algorithm defaults below are copied verbatim.

Additions (bookkeeping only, see research/probe_spec.md section 1):
  --seq / --out / --probe {off,L0,L1} / --stereo
  --probe L0/L1 installs the read-only recorder tools/droid_probe (T-004, research/probe_spec.md v1) and writes
  <out>/probe/; --probe off (default) runs exactly the T-001 code path and writes no probe/ directory.
  run.json (incl. vram_total_mb and per-phase memory mem_phases), traj_est.tum, ate.json.
Per-phase memory is measured by wrapping methods at run time (read-only: memory statistics and counters only):
  frontend = the Droid.track loop, backend1/backend2 = DroidBackend.__call__ (1st/2nd call),
  filler = PoseTrajectoryFiller.__call__; n_kf / n_edges of each backend are read inside FactorGraph.update_lowmem
  (after the backend graph is built).
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DROID_DIR = ROOT / "external" / "DROID-SLAM"
sys.path.insert(0, str(DROID_DIR / "droid_slam"))
sys.path.insert(0, str(DROID_DIR / "evaluation_scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from test_euroc import image_stream  # noqa: E402  (official image generator, unchanged)
from droid import Droid  # noqa: E402
from droid_backend import DroidBackend  # noqa: E402
from trajectory_filler import PoseTrajectoryFiller  # noqa: E402
from factor_graph import FactorGraph  # noqa: E402

PHASES = ["frontend", "backend1", "backend2", "filler"]
MB = 2.0 ** 20


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_head(path):
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(path), capture_output=True,
                              text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


class MemPhases:
    """Per-phase CUDA memory statistics. Only reads torch.cuda statistics and graph/video counters."""

    def __init__(self):
        self.data = {}
        self.current = None
        self.n_backend = 0
        self._t0 = None

    def begin(self, name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.current = name
        self._t0 = time.time()
        self.data[name] = {}

    def end(self):
        if self.current is None:
            return
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        d = self.data[self.current]
        d["peak_alloc_mb"] = torch.cuda.max_memory_allocated() / MB
        d["peak_reserved_mb"] = torch.cuda.max_memory_reserved() / MB
        d["wall_s"] = time.time() - self._t0
        self.current = None


MEM = MemPhases()


def install_wrappers():
    orig_backend = DroidBackend.__call__
    orig_filler = PoseTrajectoryFiller.__call__
    orig_lowmem = FactorGraph.update_lowmem

    def backend_call(self, *a, **k):
        MEM.n_backend += 1
        MEM.begin(f"backend{MEM.n_backend}")
        try:
            return orig_backend(self, *a, **k)
        finally:
            MEM.end()

    def filler_call(self, *a, **k):
        MEM.begin("filler")
        try:
            return orig_filler(self, *a, **k)
        finally:
            MEM.end()

    def update_lowmem(self, *a, **k):
        ph = MEM.current
        if ph is not None and ph.startswith("backend") and "n_edges" not in MEM.data[ph]:
            MEM.data[ph]["n_edges"] = int(self.ii.shape[0])
            MEM.data[ph]["n_kf"] = int(self.video.counter.value)
        return orig_lowmem(self, *a, **k)

    DroidBackend.__call__ = backend_call
    PoseTrajectoryFiller.__call__ = filler_call
    FactorGraph.update_lowmem = update_lowmem


def image_ns(datapath):
    d = Path(datapath) / "mav0" / "cam0" / "data"
    return [int(p.stem) for p in sorted(d.glob("*.png"))]


def write_tum(path, ns_list, traj):
    """traj: [N,7] T_wc in lietorch order [tx ty tz qx qy qz qw]; TUM: t tx ty tz qx qy qz qw (t in s, 9 decimals)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# timestamp[s] tx ty tz qx qy qz qw  (T_wc, DROID-SLAM mono, Sim3-ambiguous scale)\n")
        for ns, p in zip(ns_list, traj):
            f.write(f"{ns // 10**9}.{ns % 10**9:09d} " + " ".join(f"{v:.9f}" for v in p) + "\n")


def evo_ate(est_tum, gt_file):
    """evo APE, translation part, align=True, correct_scale=True (Sim3), same association as test_euroc.py
    (evo.core.sync.associate_trajectories). GT timestamps [ns] converted to seconds to match traj_est.tum.
    evo 1.38 dropped the est_name kwarg that the official script passes, so it is not passed here."""
    import copy
    from evo.core import sync
    from evo.core.metrics import PoseRelation
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface
    import evo.main_ape as main_ape
    ref = file_interface.read_tum_trajectory_file(str(gt_file))
    ref = PoseTrajectory3D(positions_xyz=ref.positions_xyz, orientations_quat_wxyz=ref.orientations_quat_wxyz,
                           timestamps=ref.timestamps / 1e9)
    est = file_interface.read_tum_trajectory_file(str(est_tum))
    ref, est = sync.associate_trajectories(ref, est)
    est_copy = copy.deepcopy(est)
    res = main_ape.ape(ref, est, pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
    r, t, s = est_copy.align(ref, correct_scale=True)
    st = res.stats
    return {"ate_rmse_m": float(st["rmse"]), "ate_mean_m": float(st["mean"]), "ate_median_m": float(st["median"]),
            "ate_max_m": float(st["max"]), "n_matched": int(len(ref.timestamps)),
            "sim3": {"s": float(s), "R": np.asarray(r).tolist(), "t": np.asarray(t).tolist()}}


def is_oom(e):
    if isinstance(e, getattr(torch, "OutOfMemoryError", ())) or isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(e).lower()


def main():
    parser = argparse.ArgumentParser()
    # --- official test_euroc.py arguments (defaults copied verbatim) ---
    parser.add_argument("--datapath", help="path to euroc sequence")
    parser.add_argument("--gt", help="path to gt file")
    parser.add_argument("--weights", default="droid.pth")
    parser.add_argument("--buffer", type=int, default=512)
    parser.add_argument("--image_size", default=[320,512])
    parser.add_argument("--disable_vis", action="store_true")
    parser.add_argument("--stereo", action="store_true")

    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--filter_thresh", type=float, default=2.4)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--keyframe_thresh", type=float, default=3.0)
    parser.add_argument("--frontend_thresh", type=float, default=17.5)
    parser.add_argument("--frontend_window", type=int, default=20)
    parser.add_argument("--frontend_radius", type=int, default=2)
    parser.add_argument("--frontend_nms", type=int, default=1)

    parser.add_argument("--backend_thresh", type=float, default=24.0)
    parser.add_argument("--backend_radius", type=int, default=2)
    parser.add_argument("--backend_nms", type=int, default=2)

    parser.add_argument("--upsample", action="store_true")
    parser.add_argument("--asynchronous", action="store_true")
    parser.add_argument("--frontend_device", type=str, default="cuda")
    parser.add_argument("--backend_device", type=str, default="cuda")
    # --- runner additions (no algorithm effect) ---
    parser.add_argument("--seq", help="EuRoC sequence name; sets --datapath data/euroc/<seq> and --gt if not given")
    parser.add_argument("--out", required=True, help="run directory results/T-xxx/<cond>_r<k>")
    parser.add_argument("--probe", choices=["off", "L0", "L1"], default="off")
    args = parser.parse_args()

    if args.asynchronous:
        raise SystemExit("run_euroc.py only supports the synchronous Droid (probe_spec section 0)")
    args.disable_vis = True  # official evaluation is run with --disable_vis; no algorithm effect
    if args.seq and not args.datapath:
        args.datapath = str(ROOT / "data" / "euroc" / args.seq)
    seq = args.seq or Path(args.datapath).name
    if args.seq and not args.gt:
        args.gt = str(DROID_DIR / "data" / "euroc_groundtruth" / f"{seq}.txt")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd = ROOT / "external" / "patches"
    # T-008: GPU memory already in use at run start (total - free, MB; bookkeeping only, no algorithm effect)
    free_b, total_b = torch.cuda.mem_get_info()
    info = {
        "seq": seq, "mode": "stereo" if args.stereo else "mono", "probe": args.probe, "args": vars(args),
        "droid_commit": git_head(DROID_DIR),
        "patch_sha256": {"droid": sha256(pd / "droid-slam.patch"), "lietorch": sha256(pd / "lietorch.patch")},
        "weights_sha256": sha256(args.weights), "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "vram_total_mb": torch.cuda.mem_get_info()[1] / MB,
        "gpu_used_mb_before": (total_b - free_b) / MB,
        "wall_s": None, "track_s": None, "terminate_s": None, "peak_gpu_mem_mb": None,
        "n_frames_in": None, "n_keyframes_final": None, "n_poses_out": None,
        "status": "running", "error": None, "mem_phases": {},
    }

    def dump():
        info["mem_phases"] = MEM.data
        peaks = [v["peak_alloc_mb"] for v in MEM.data.values() if "peak_alloc_mb" in v]
        info["peak_gpu_mem_mb"] = max(peaks) if peaks else None
        with open(out / "run.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1)

    dump()
    print("Running evaluation on {}".format(args.datapath))
    print(args)
    install_wrappers()
    probe = None
    if args.probe != "off":
        sys.path.insert(0, str(ROOT / "tools"))
        import droid_probe  # noqa: E402
        probe = droid_probe.install(out / "probe", level=args.probe, args=args)
    t_start = time.time()
    try:
        droid = Droid(args)
        images = image_stream(args.datapath, stereo=args.stereo, stride=1)
        frames = images[::2]
        info["n_frames_in"] = len(frames)

        # run with stride 2
        MEM.begin("frontend")
        t0 = time.time()
        for (t, image, intrinsics) in tqdm(frames, desc=seq, mininterval=10.0):
            droid.track(t, image, intrinsics=intrinsics)
        MEM.end()
        info["track_s"] = time.time() - t0

        # fill in missing poses with stride 1
        t0 = time.time()
        traj_est = droid.terminate(images)
        info["terminate_s"] = time.time() - t0
        info["n_keyframes_final"] = int(droid.video.counter.value)
        info["n_poses_out"] = int(traj_est.shape[0])

        ns = image_ns(args.datapath)
        assert len(ns) == traj_est.shape[0], (len(ns), traj_est.shape)
        write_tum(out / "traj_est.tum", ns, traj_est)
        ate = evo_ate(out / "traj_est.tum", args.gt)
        with open(out / "ate.json", "w", encoding="utf-8") as f:
            json.dump(ate, f, indent=1)
        print(f"ATE rmse {ate['ate_rmse_m']:.4f} m  (n_matched {ate['n_matched']})")
        info["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        MEM.end()
        traceback.print_exc()
        info["status"] = "oom" if is_oom(e) else "failed"
        info["error"] = f"{type(e).__name__}: {e}"[:2000]
    if probe is not None:
        try:
            info["probe_meta"] = probe.close(status=info["status"])
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            info["status"] = "failed"
            info["error"] = (info["error"] or "") + f" | probe.close: {type(e).__name__}: {e}"
    info["wall_s"] = time.time() - t_start
    dump()
    for p in PHASES:
        if p in MEM.data:
            print(p, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in MEM.data[p].items()})
    print("status", info["status"], "vram_total_mb", round(info["vram_total_mb"], 1))


if __name__ == "__main__":
    main()
