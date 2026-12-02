"""[T-008] Summarize the 5 MH runs: metrics.json, figures, Sim3-aligned trajectory top views (CPU only)."""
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
from _common import PAPER_EUROC_MONO, GT_DIR  # noqa: E402

T = "T-008"
SEQS = ["MH_04_difficult", "MH_05_difficult", "MH_03_medium", "MH_02_easy", "MH_01_easy"]  # fewest frames first
PHASES = ["frontend", "backend1", "backend2", "filler"]
FIT_A, FIT_B = 3465.9, 1.328  # T-001 fit: backend peak reserved ~ a + b * backend1 edges [MB]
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
    mp = j.get("mem_phases", {})
    r = {"condition": s, "run": 0, "status": j.get("status"), "dir": f"results/{T}/{s}_r0",
         "ate_rmse_m": None, "peak_reserved_mb": None, "gpu_used_mb_before": j.get("gpu_used_mb_before"),
         "error": j.get("error")}
    if all(p in mp and "peak_reserved_mb" in mp[p] for p in PHASES):
        r["peak_reserved_mb"] = peak(mp)
    elif mp:
        vals = [v["peak_reserved_mb"] for v in mp.values() if "peak_reserved_mb" in v]
        r["peak_reserved_mb_partial"] = max(vals) if vals else None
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
           "n_failed": sum(info[s].get("status") != "ok" for s in SEQS),
           "t001_fit_a_mb": FIT_A, "t001_fit_b_mb_per_edge": FIT_B}
for s in ok:
    j = info[s]
    mp = j["mem_phases"]
    a = load(ROOT / "results" / T / f"{s}_r0" / "ate.json")
    E = mp["backend1"]["n_edges"]
    pred = FIT_A + FIT_B * E
    be_peak = max(mp["backend1"]["peak_reserved_mb"], mp["backend2"]["peak_reserved_mb"])
    summary[s] = {"peak_reserved_mb": peak(mp), "n_kf": mp["backend1"]["n_kf"], "backend_edges": E,
                  "ate_rmse_m": a["ate_rmse_m"], "paper_ate_m": PAPER_EUROC_MONO[s],
                  "frac_of_vram": peak(mp) / vram, "t001_fit_pred_mb": pred,
                  "backend_peak_reserved_mb": be_peak, "fit_resid_mb": be_peak - pred,
                  "peak_phase": max(PHASES, key=lambda p: mp[p]["peak_reserved_mb"]),
                  "phase_peak_reserved_mb": {p: mp[p]["peak_reserved_mb"] for p in PHASES},
                  "phase_peak_alloc_mb": {p: mp[p]["peak_alloc_mb"] for p in PHASES},
                  "backend2_n_kf": mp["backend2"]["n_kf"], "backend2_edges": mp["backend2"]["n_edges"],
                  "n_frames_in": j["n_frames_in"], "n_keyframes_final": j["n_keyframes_final"],
                  "n_poses_out": j["n_poses_out"], "gpu_used_mb_before": j.get("gpu_used_mb_before"),
                  "ate_over_paper": a["ate_rmse_m"] / PAPER_EUROC_MONO[s], "wall_s": j["wall_s"]}
for s in SEQS:
    if s not in ok:
        mp = info[s].get("mem_phases", {})
        vals = [v["peak_reserved_mb"] for v in mp.values() if "peak_reserved_mb" in v]
        summary[s] = {"status": info[s].get("status"), "error": info[s].get("error"),
                      "paper_ate_m": PAPER_EUROC_MONO[s], "gpu_used_mb_before": info[s].get("gpu_used_mb_before"),
                      "peak_reserved_mb_partial": max(vals) if vals else None,
                      "phases_done": [p for p in PHASES if "peak_reserved_mb" in mp.get(p, {})]}

# all 11 EuRoC sequences: T-001 (6 V) + T-008 (5 MH, ok runs only)
t1 = load(ROOT / "research" / "tickets" / "T-001" / "metrics.json")["summary"]
t1_seqs = [q for q in t1 if isinstance(t1.get(q), dict) and "peak_reserved_mb" in t1[q]]
all_peaks = {q: t1[q]["peak_reserved_mb"] for q in t1_seqs}
all_peaks.update({q: summary[q]["peak_reserved_mb"] for q in ok})
summary["all11_n_measured"] = len(all_peaks)
summary["all11_max_peak_mb"] = max(all_peaks.values())
summary["all11_max_peak_seq"] = max(all_peaks, key=all_peaks.get)
summary["all11_max_frac_of_vram"] = summary["all11_max_peak_mb"] / vram
summary["all11_n_over_limit"] = int(sum(v > limit for v in all_peaks.values()))
summary["all11_over_limit_seqs"] = [q for q, v in all_peaks.items() if v > limit]
if ok:
    summary["mh_max_peak_mb"] = max(summary[q]["peak_reserved_mb"] for q in ok)
    summary["mh_max_frac_of_vram"] = summary["mh_max_peak_mb"] / vram
    res = [summary[q]["fit_resid_mb"] for q in ok]
    summary["mh_fit_resid_min_mb"] = min(res)
    summary["mh_fit_resid_max_mb"] = max(res)
    summary["mh_fit_mean_abs_resid_mb"] = float(np.mean(np.abs(res)))
    t1_res = [t1[q]["backend_peak_reserved_mb"] - (FIT_A + FIT_B * t1[q]["backend_edges"]) for q in t1_seqs]
    summary["t001_fit_mean_abs_resid_mb"] = float(np.mean(np.abs(t1_res)))
    summary["mh_mean_ate_m"] = float(np.mean([summary[q]["ate_rmse_m"] for q in ok]))
    summary["mh_mean_paper_ate_m"] = float(np.mean([PAPER_EUROC_MONO[q] for q in ok]))

# verdict (ticket criteria)
bad = [q for q in SEQS if info[q].get("status") in ("oom", "timeout")
       or (info[q].get("status") == "ok" and summary[q]["peak_reserved_mb"] > limit)]
verdict = "refute" if bad else ("support" if len(ok) == len(SEQS) else "inconclusive")
summary["verdict"] = verdict
summary["verdict_bad_seqs"] = bad

metrics = {"ticket": T, "method": "droid_slam_mono",
           "eval_cmd": "python scripts/run_euroc.py --seq <seq> --weights data/weights/droid.pth --disable_vis "
                       "--probe off --out results/T-008/<seq>_r0 (official defaults; evo APE translation, Sim3); "
                       "summary: python scripts/T-008_eval.py",
           "runs": runs, "summary": summary}
with open(TD / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=1)
print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)}, indent=1))
for q in SEQS:
    print(q, json.dumps({k: v for k, v in summary[q].items() if not isinstance(v, dict)}))

# ---------- figure: memory vs backend edges, all 11 sequences ----------
fig, ax = plt.subplots(figsize=(7.5, 5))
E1 = np.array([t1[q]["backend_edges"] for q in t1_seqs], float)
M1 = np.array([t1[q]["backend_peak_reserved_mb"] for q in t1_seqs], float)
P1 = np.array([t1[q]["peak_reserved_mb"] for q in t1_seqs], float)
ax.scatter(E1, M1, c="C0", zorder=3, label="T-001 V seqs: backend peak reserved")
for q, e, m in zip(t1_seqs, E1, M1):
    ax.annotate(q, (e, m), fontsize=6, xytext=(3, -8), textcoords="offset points", color="C0")
xmax = 6000.0
if ok:
    E2 = np.array([summary[q]["backend_edges"] for q in ok], float)
    M2 = np.array([summary[q]["backend_peak_reserved_mb"] for q in ok], float)
    P2 = np.array([summary[q]["peak_reserved_mb"] for q in ok], float)
    ax.scatter(E2, M2, c="C3", marker="s", zorder=3, label="T-008 MH seqs: backend peak reserved")
    for q, e, m in zip(ok, E2, M2):
        ax.annotate(q, (e, m), fontsize=6, xytext=(3, 3), textcoords="offset points", color="C3")
    xmax = max(xmax, float(E2.max()) * 1.08)
    sel = P2 > M2
    if sel.any():
        ax.scatter(E2[sel], P2[sel], facecolors="none", edgecolors="C3", marker="s", zorder=3,
                   label="T-008 overall peak (frontend higher)")
sel = P1 > M1
if sel.any():
    ax.scatter(E1[sel], P1[sel], facecolors="none", edgecolors="C0", zorder=3, label="T-001 overall peak (frontend higher)")
xs = np.linspace(0, xmax, 50)
ax.plot(xs, FIT_A + FIT_B * xs, "C0--", label=f"T-001 fit: {FIT_A:.1f} + {FIT_B:.3f}*edges MB")
ax.axhline(vram, color="k", lw=1, label=f"VRAM total {vram:.0f} MB")
ax.axhline(limit, color="r", lw=1, ls=":", label=f"90% limit {limit:.0f} MB")
ax.set_xlabel("backend1 edges")
ax.set_ylabel("peak reserved [MB]")
ax.set_title("EuRoC (11 seqs) peak reserved vs backend edges, official config, 12 GB")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "mem_vs_edges_all11.png", dpi=120)
plt.close(fig)

# ---------- figure: per-phase peaks of the 5 MH runs ----------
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
ax.set_title("T-008 peak reserved per phase (MH, official config)")
ax.legend(fontsize=7, ncol=3)
fig.tight_layout()
fig.savefig(FIG / "mem_phases.png", dpi=120)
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
print("verdict", verdict)
