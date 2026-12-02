"""[T-001] Summarize the 6 runs: metrics.json, figures, trajectory plots, input frames (CPU only)."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))
from _common import PAPER_EUROC_MONO, GT_DIR, EUROC  # noqa: E402

T = "T-001"
SEQS = ["V1_02_medium", "V2_03_difficult", "V1_03_difficult", "V2_01_easy", "V2_02_medium", "V1_01_easy"]
PHASES = ["frontend", "backend1", "backend2", "filler"]
CAP_EDGES = 16 * 496 + 2
MH01_FRAMES_IN = 1841
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
INT = TD / "intervention"
FIG.mkdir(parents=True, exist_ok=True)
INT.mkdir(parents=True, exist_ok=True)


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def peak(mp):
    return max(mp[p]["peak_reserved_mb"] for p in PHASES)


runs, info = [], {}
for s in SEQS:
    d = ROOT / "results" / T / f"{s}_r0"
    j = load(d / "run.json") if (d / "run.json").exists() else {"status": "failed", "error": "no run.json"}
    info[s] = j
    r = {"condition": s, "run": 0, "status": j.get("status"), "dir": f"results/{T}/{s}_r0",
         "ate_rmse_m": None, "peak_reserved_mb": None, "error": j.get("error")}
    mp = j.get("mem_phases", {})
    if all(p in mp and "peak_reserved_mb" in mp[p] for p in PHASES):
        r["peak_reserved_mb"] = peak(mp)
    elif mp:
        r["peak_reserved_mb"] = max(v.get("peak_reserved_mb", 0) for v in mp.values())
    if j.get("status") == "ok":
        a = load(d / "ate.json")
        r["ate_rmse_m"] = a["ate_rmse_m"]
        r["n_kf"] = mp["backend1"]["n_kf"]
        r["backend_edges"] = mp["backend1"]["n_edges"]
        r["n_frames_in"] = j["n_frames_in"]
        r["wall_s"] = j["wall_s"]
    runs.append(r)

ok = [s for s in SEQS if info[s].get("status") == "ok"]
vram = info[ok[0]]["vram_total_mb"] if ok else next(
    (info[s]["vram_total_mb"] for s in SEQS if "vram_total_mb" in info[s]), None)
limit = 0.9 * vram
summary = {"vram_total_mb": vram, "limit_mb": limit, "n_ok": len(ok),
           "n_failed": sum(info[s].get("status") != "ok" for s in SEQS)}
for s in ok:
    j = info[s]
    mp = j["mem_phases"]
    a = load(ROOT / "results" / T / f"{s}_r0" / "ate.json")
    summary[s] = {"peak_reserved_mb": peak(mp), "n_kf": mp["backend1"]["n_kf"],
                  "backend_edges": mp["backend1"]["n_edges"], "ate_rmse_m": a["ate_rmse_m"],
                  "paper_ate_m": PAPER_EUROC_MONO[s], "frac_of_vram": peak(mp) / vram,
                  "peak_phase": max(PHASES, key=lambda p: mp[p]["peak_reserved_mb"]),
                  "phase_peak_reserved_mb": {p: mp[p]["peak_reserved_mb"] for p in PHASES},
                  "backend_peak_reserved_mb": max(mp["backend1"]["peak_reserved_mb"], mp["backend2"]["peak_reserved_mb"]),
                  "n_frames_in": j["n_frames_in"], "n_keyframes_final": j["n_keyframes_final"],
                  "ate_over_paper": a["ate_rmse_m"] / PAPER_EUROC_MONO[s], "wall_s": j["wall_s"]}
for s in SEQS:
    if s not in ok:
        summary[s] = {"status": info[s].get("status"), "error": info[s].get("error"),
                      "paper_ate_m": PAPER_EUROC_MONO[s]}

if len(ok) >= 3:
    E = np.array([summary[s]["backend_edges"] for s in ok], float)
    F = np.array([summary[s]["n_frames_in"] for s in ok], float)
    M = np.array([summary[s]["backend_peak_reserved_mb"] for s in ok], float)
    b, a = np.polyfit(E, M, 1)
    bf, af = np.polyfit(F, M, 1)
    pred_cap = a + b * CAP_EDGES
    pred_mh = af + bf * MH01_FRAMES_IN
    summary.update({"fit_edges_a_mb": float(a), "fit_edges_b_mb_per_edge": float(b), "cap_edges": CAP_EDGES,
                    "predicted_peak_at_cap_mb": float(pred_cap),
                    "predicted_frac_of_vram_at_cap": float(pred_cap / vram),
                    "fit_frames_a_mb": float(af), "fit_frames_b_mb_per_frame": float(bf),
                    "mh01_frames_in": MH01_FRAMES_IN, "predicted_peak_mh01_mb": float(pred_mh)})
    summary["max_peak_reserved_mb"] = max(summary[s]["peak_reserved_mb"] for s in ok)
    summary["max_frac_of_vram"] = summary["max_peak_reserved_mb"] / vram
    summary["max_frontend_peak_reserved_mb"] = max(summary[s]["phase_peak_reserved_mb"]["frontend"] for s in ok)
    summary["max_backend_peak_reserved_mb"] = max(summary[s]["backend_peak_reserved_mb"] for s in ok)
    summary["mean_ate_m"] = float(np.mean([summary[s]["ate_rmse_m"] for s in ok]))
    summary["mean_paper_ate_m"] = float(np.mean([PAPER_EUROC_MONO[s] for s in ok]))

# verdict (ticket criteria)
sh = info["V1_02_medium"]
short_bad = sh.get("status") in ("oom", "timeout") or (sh.get("status") == "ok" and peak(sh["mem_phases"]) > limit)
all_fit = len(ok) == len(SEQS) and all(summary[s]["peak_reserved_mb"] <= limit for s in ok)
pc = summary.get("predicted_peak_at_cap_mb")
verdict = "refute" if short_bad else ("support" if all_fit and pc is not None and pc <= limit else "inconclusive")
summary["verdict"] = verdict

metrics = {"ticket": T, "method": "droid_slam_mono",
           "eval_cmd": "python scripts/run_euroc.py --seq <seq> --weights data/weights/droid.pth --disable_vis "
                       "--out results/T-001/<seq>_r0 (official defaults; evo APE translation, Sim3); "
                       "summary: python scripts/T-001_eval.py",
           "runs": runs, "summary": summary}
with open(TD / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=1)
print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)}, indent=1))

# ---------- figures ----------
if len(ok) >= 3:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(E, M, c="C0", zorder=3, label="real runs (backend peak reserved)")
    for s, e, m in zip(ok, E, M):
        ax.annotate(s, (e, m), fontsize=7, xytext=(3, 3), textcoords="offset points")
    xs = np.linspace(0, CAP_EDGES * 1.05, 50)
    ax.plot(xs, a + b * xs, "C0--", label=f"fit: {a:.0f} + {b:.3f}*edges MB")
    ax.axhline(vram, color="k", lw=1, label=f"VRAM total {vram:.0f} MB")
    ax.axhline(limit, color="r", lw=1, ls=":", label=f"90% limit {limit:.0f} MB")
    ax.axvline(CAP_EDGES, color="gray", lw=1, ls="-.", label=f"cap {CAP_EDGES} edges")
    ax.scatter([CAP_EDGES], [pred_cap], marker="x", c="C3", zorder=4, label=f"predicted at cap {pred_cap:.0f} MB")
    ax.set_xlabel("backend1 edges")
    ax.set_ylabel("peak reserved [MB]")
    ax.set_title("T-001 backend peak reserved vs backend edges (official config)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "mem_vs_edges.png", dpi=120)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
w = 0.2
for k, p in enumerate(PHASES):
    vals = [info[s].get("mem_phases", {}).get(p, {}).get("peak_reserved_mb", np.nan) for s in SEQS]
    ax.bar(np.arange(len(SEQS)) + (k - 1.5) * w, vals, w, label=p)
ax.axhline(vram, color="k", lw=1, label="VRAM total")
ax.axhline(limit, color="r", lw=1, ls=":", label="90% limit")
ax.set_xticks(np.arange(len(SEQS)))
ax.set_xticklabels([f"{s}\n({info[s].get('status')})" for s in SEQS], fontsize=7)
ax.set_ylabel("peak reserved [MB]")
ax.set_title("T-001 peak reserved per phase")
ax.legend(fontsize=7, ncol=3)
fig.tight_layout()
fig.savefig(FIG / "mem_phases.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
loc = [summary[s]["ate_rmse_m"] if s in ok else np.nan for s in SEQS]
pap = [PAPER_EUROC_MONO[s] for s in SEQS]
ax.bar(np.arange(len(SEQS)) - 0.2, loc, 0.4, label="local (1 run)")
ax.bar(np.arange(len(SEQS)) + 0.2, pap, 0.4, label="paper (mono)")
ax.set_xticks(np.arange(len(SEQS)))
ax.set_xticklabels(SEQS, fontsize=7)
ax.set_ylabel("ATE RMSE [m] (Sim3)")
ax.set_title("T-001 local ATE vs paper")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "ate_vs_paper.png", dpi=120)
plt.close(fig)

# ---------- trajectory top views (Sim3-aligned, same association as ate.json) ----------
from evo.core import sync  # noqa: E402
from evo.core.trajectory import PoseTrajectory3D  # noqa: E402
from evo.tools import file_interface  # noqa: E402

for s in ok:
    ref = file_interface.read_tum_trajectory_file(str(GT_DIR / f"{s}.txt"))
    ref = PoseTrajectory3D(positions_xyz=ref.positions_xyz, orientations_quat_wxyz=ref.orientations_quat_wxyz,
                           timestamps=ref.timestamps / 1e9)
    est = file_interface.read_tum_trajectory_file(str(ROOT / "results" / T / f"{s}_r0" / "traj_est.tum"))
    ref, est = sync.associate_trajectories(ref, est)
    est = copy.deepcopy(est)
    est.align(ref, correct_scale=True)
    P, Q = ref.positions_xyz, est.positions_xyz
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(P[:, 0], P[:, 1], "k-", lw=1, label="GT")
    ax.plot(Q[:, 0], Q[:, 1], "C1-", lw=1, label="DROID (Sim3 aligned)")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{s}  ATE {summary[s]['ate_rmse_m']:.3f} m")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(INT / f"traj_{s}.png", dpi=110)
    plt.close(fig)

# ---------- network input frames (V1_02_medium: first, middle, last tracked frame) ----------
sys.path.insert(0, str(ROOT / "external" / "DROID-SLAM" / "droid_slam"))
sys.path.insert(0, str(ROOT / "external" / "DROID-SLAM" / "evaluation_scripts"))
from test_euroc import image_stream  # noqa: E402

frames = image_stream(str(EUROC / "V1_02_medium"), stereo=False, stride=2)  # == images[::2] of the run
for idx in [0, len(frames) // 2, len(frames) - 1]:
    t, img, intr = frames[idx]
    im = img[0].permute(1, 2, 0).numpy()[:, :, ::-1] / 255.0  # BGR -> RGB for display
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.imshow(np.clip(im, 0, 1))
    ax.set_title(f"V1_02_medium fid {t}  input {img.shape[2]}x{img.shape[3]}  "
                 f"K=[{', '.join(f'{v:.1f}' for v in intr.tolist())}]", fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(INT / f"input_f{t:04d}.png", dpi=100)
    plt.close(fig)
print("verdict", verdict)
