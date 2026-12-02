"""[T-003] Evaluation: metrics.json + per-sequence median-run top views + ATE-vs-paper figure.

Reads results/T-003/<seq>_r<k>/{run.json, ate.json, traj_est.tum} written by scripts/run_euroc.py.
- runs: all 33 planned (seq, run) pairs, status ok / failed / oom (job timeout = VRAM spill -> "oom", timeout=true;
  a run without a final status counts as "failed"). ate_rmse_m copied from ate.json (evo APE, translation, Sim3).
  Each ok run is also recomputed independently with evo (same association / alignment as test_euroc.py).
- summary: per sequence median / min / max / spread / n_ok / n_failed / paper / ratio / pass flag of the support
  criterion (median <= max(2x paper, paper + 0.02 m)); _all: mean of the 11 medians, paper mean 0.022, ratio, verdict.
- intervention/traj_<seq>.png: top view (x-y) of the median run, Sim3-aligned estimate vs GT.
- figures/ate_vs_paper.png: 3 runs + median per sequence vs paper value.
Usage: python scripts/T-003_eval.py [--scratch DIR]   (--scratch: write everything to DIR instead of the ticket folder,
for testing on partial results).
"""
import argparse
import ast
import copy
import json
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = "T-003"
RES = ROOT / "results" / T
DROID = ROOT / "external" / "DROID-SLAM"
GT_DIR = DROID / "data" / "euroc_groundtruth"
SEQS = ["MH_01_easy", "MH_02_easy", "MH_03_medium", "MH_04_difficult", "MH_05_difficult",
        "V1_01_easy", "V1_02_medium", "V1_03_difficult", "V2_01_easy", "V2_02_medium", "V2_03_difficult"]
PAPER = dict(zip(SEQS, [0.013, 0.014, 0.022, 0.043, 0.043, 0.037, 0.012, 0.020, 0.017, 0.013, 0.014]))
PAPER_MEAN = 0.022
RUNS = 3
SUPPORT_MEAN = 0.033   # 1.5 x paper mean (ticket)
REFUTE_MEAN = 0.044    # 2 x paper mean (ticket)
KEYS = ["buffer", "image_size", "beta", "filter_thresh", "warmup", "keyframe_thresh", "frontend_thresh",
        "frontend_window", "frontend_radius", "frontend_nms", "backend_thresh", "backend_radius", "backend_nms"]
EVAL_CMD = ("python scripts/run_euroc.py --seq <seq> --weights data/weights/droid.pth --disable_vis --probe off "
            "--out results/T-003/<seq>_r<k>  (evo APE translation_part, align=True, correct_scale=True = Sim3, "
            "association as test_euroc.py); summary/figures: python scripts/T-003_eval.py")


def official_defaults():
    d = {}
    tree = ast.parse((DROID / "evaluation_scripts" / "test_euroc.py").read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args:
            a0 = n.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value.startswith("--"):
                for kw in n.keywords:
                    if kw.arg == "default":
                        try:
                            d[a0.value[2:]] = ast.literal_eval(kw.value)
                        except ValueError:
                            d[a0.value[2:]] = ast.unparse(kw.value)
    return d


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def evo_aligned(est_tum, seq):
    """Same as run_euroc.evo_ate / acceptance evo_ate: returns (rmse, ref_xyz, est_xyz_aligned, n_matched)."""
    from evo.core import sync
    from evo.core.metrics import PoseRelation
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface
    import evo.main_ape as main_ape
    ref = file_interface.read_tum_trajectory_file(str(GT_DIR / f"{seq}.txt"))
    ref = PoseTrajectory3D(positions_xyz=ref.positions_xyz, orientations_quat_wxyz=ref.orientations_quat_wxyz,
                           timestamps=ref.timestamps / 1e9)
    est = file_interface.read_tum_trajectory_file(str(est_tum))
    ref, est = sync.associate_trajectories(ref, est)
    est_al = copy.deepcopy(est)
    res = main_ape.ape(ref, est, pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
    est_al.align(ref, correct_scale=True)
    return float(res.stats["rmse"]), np.asarray(ref.positions_xyz), np.asarray(est_al.positions_xyz), len(ref.timestamps)


def n_images(seq):
    return len(list((ROOT / "data" / "euroc" / seq / "mav0" / "cam0" / "data").glob("*.png")))


def collect_runs(defaults):
    runs = []
    for s in SEQS:
        n_img = n_images(s)
        for k in range(RUNS):
            d = RES / f"{s}_r{k}"
            e = {"condition": s, "run": k, "status": "failed", "ate_rmse_m": None,
                 "dir": f"results/{T}/{s}_r{k}"}
            rj = d / "run.json"
            if not rj.exists():
                e["error"] = "run not executed (no run.json)"
                runs.append(e)
                continue
            j = load_json(rj)
            st = j.get("status")
            e["run_json_status"] = st
            e["error"] = j.get("error")
            e["wall_s"] = j.get("wall_s")
            mp = j.get("mem_phases") or {}
            res_ = [v.get("peak_reserved_mb") for v in mp.values() if v.get("peak_reserved_mb") is not None]
            e["peak_reserved_mb"] = max(res_) if res_ else None
            e["peak_gpu_mem_mb"] = j.get("peak_gpu_mem_mb")
            e["vram_total_mb"] = j.get("vram_total_mb")
            e["n_keyframes_final"] = j.get("n_keyframes_final")
            e["official_defaults"] = (j.get("mode") == "mono" and j.get("probe") == "off" and
                                      all((j.get("args") or {}).get(x) == defaults.get(x) for x in KEYS))
            if st == "ok" and (d / "ate.json").exists() and (d / "traj_est.tum").exists():
                a = load_json(d / "ate.json")
                e["status"] = "ok"
                e["ate_rmse_m"] = float(a["ate_rmse_m"])
                e["ate_median_m"] = a.get("ate_median_m")
                e["ate_max_m"] = a.get("ate_max_m")
                e["sim3_scale"] = (a.get("sim3") or {}).get("s")
                tr = np.loadtxt(d / "traj_est.tum", comments="#").reshape(-1, 8)
                e["n_poses"] = int(tr.shape[0])
                e["n_images"] = n_img
                e["traj_complete_finite"] = bool(tr.shape[0] == n_img and np.isfinite(tr).all())
                rm, _, _, nm = evo_aligned(d / "traj_est.tum", s)
                e["ate_recompute_m"] = rm
                e["n_matched"] = nm
            elif st == "oom":
                e["status"] = "oom"
            elif st == "timeout":
                e["status"] = "oom"
                e["timeout"] = True
            elif st == "ok":
                e["status"] = "failed"
                e["error"] = "run.json says ok but ate.json / traj_est.tum missing"
            else:
                e["status"] = "failed"
                if st == "running":
                    e["error"] = "run did not write a final status (process killed?)"
            runs.append(e)
    return runs


def median_run(oks):
    """oks: list of (run, ate). Run whose ATE is the median (odd n) or closest to it (even n, tie -> lower ATE)."""
    med = float(np.median([a for _, a in oks]))
    return min(oks, key=lambda x: (abs(x[1] - med), x[1]))[0]


def summarize(runs):
    summ = {}
    meds = {}
    for s in SEQS:
        rs = [r for r in runs if r["condition"] == s]
        oks = [(r["run"], r["ate_rmse_m"]) for r in rs if r["status"] == "ok"]
        p = PAPER[s]
        thr = max(2 * p, p + 0.02)
        e = {"n_ok": len(oks), "n_failed": len(rs) - len(oks),
             "n_oom": sum(r["status"] == "oom" for r in rs), "paper_ate_m": p, "threshold_m": thr}
        if oks:
            a = [x for _, x in oks]
            med = float(np.median(a))
            meds[s] = med
            e.update({"median_ate_rmse_m": med, "min_m": float(min(a)), "max_m": float(max(a)),
                      "spread_m": float(max(a) - min(a)), "rel_spread": float(max(a) - min(a)) / med,
                      "ratio_to_paper": med / p,
                      "median_minus_paper_m": med - p, "pass_criterion": bool(med <= thr),
                      "median_run": median_run(oks), "ate_runs_m": {f"r{k}": x for k, x in oks}})
        else:
            e.update({"median_ate_rmse_m": None, "min_m": None, "max_m": None, "spread_m": None,
                      "ratio_to_paper": None, "pass_criterion": False, "median_run": None, "ate_runs_m": {}})
        e["ge2_runs_failed"] = bool(e["n_failed"] >= 2)
        summ[s] = e

    all_have = len(meds) == len(SEQS)
    mm = float(np.mean(list(meds.values()))) if all_have else None
    passed = [s for s in SEQS if summ[s]["pass_criterion"]]
    ge2 = [s for s in SEQS if summ[s]["ge2_runs_failed"]]
    ok_runs = [r for r in runs if r["status"] == "ok"]
    if len(passed) == len(SEQS) and mm is not None and mm <= SUPPORT_MEAN:
        verdict = "support"
    elif (mm is not None and mm > REFUTE_MEAN) or ge2:
        verdict = "refute"
    else:
        verdict = "inconclusive"
    ratios = {s: summ[s]["ratio_to_paper"] for s in SEQS if summ[s]["ratio_to_paper"] is not None}
    spreads = {s: summ[s]["spread_m"] for s in SEQS if summ[s]["spread_m"] is not None}
    rel_spreads = {s: summ[s]["rel_spread"] for s in SEQS if summ[s].get("rel_spread") is not None}
    walls = [r["wall_s"] for r in runs if isinstance(r.get("wall_s"), (int, float))]
    peaks = [r["peak_reserved_mb"] for r in runs if isinstance(r.get("peak_reserved_mb"), (int, float))]
    peak_run = max((r for r in runs if isinstance(r.get("peak_reserved_mb"), (int, float))),
                   key=lambda r: r["peak_reserved_mb"], default=None)
    paper_plain_mean = float(np.mean([PAPER[s] for s in SEQS]))  # arithmetic mean of the 11 table values
    allx = {
        "mean_of_medians_m": mm, "paper_mean_m": PAPER_MEAN,
        "ratio": (mm / PAPER_MEAN) if mm is not None else None,
        "support_mean_limit_m": SUPPORT_MEAN, "refute_mean_limit_m": REFUTE_MEAN,
        "mean_le_support_limit": (mm is not None and mm <= SUPPORT_MEAN),
        "mean_gt_refute_limit": (mm is not None and mm > REFUTE_MEAN),
        "n_seq_pass_criterion": len(passed), "n_seq": len(SEQS),
        "seq_pass_criterion": passed, "seq_fail_criterion": [s for s in SEQS if s not in passed],
        "seq_ge2_runs_failed": ge2,
        "n_runs_planned": len(runs), "n_runs_ok": len(ok_runs),
        "n_runs_failed": sum(r["status"] == "failed" for r in runs),
        "n_runs_oom": sum(r["status"] == "oom" for r in runs),
        "verdict": verdict,
        "max_ratio_seq": max(ratios, key=ratios.get) if ratios else None,
        "max_ratio": max(ratios.values()) if ratios else None,
        "min_ratio_seq": min(ratios, key=ratios.get) if ratios else None,
        "min_ratio": min(ratios.values()) if ratios else None,
        "n_seq_median_below_paper": sum(1 for s in meds if meds[s] < PAPER[s]),
        "n_seq_median_above_paper": sum(1 for s in meds if meds[s] > PAPER[s]),
        "max_spread_seq": max(spreads, key=spreads.get) if spreads else None,
        "max_spread_m": max(spreads.values()) if spreads else None,
        "max_rel_spread_seq": max(rel_spreads, key=rel_spreads.get) if rel_spreads else None,
        "max_rel_spread": max(rel_spreads.values()) if rel_spreads else None,
        "max_rel_spread_pct": 100 * max(rel_spreads.values()) if rel_spreads else None,
        "paper_mean_of_11_table_values_m": paper_plain_mean,
        "ratio_to_mean_of_11_table_values": (mm / paper_plain_mean) if mm is not None else None,
        "total_wall_s": float(sum(walls)) if walls else None,
        "total_wall_min": float(sum(walls)) / 60 if walls else None,
        "min_run_wall_s": float(min(walls)) if walls else None,
        "max_run_wall_s": float(max(walls)) if walls else None,
        "max_peak_reserved_mb": float(max(peaks)) if peaks else None,
        "max_peak_reserved_run": f"{peak_run['condition']}_r{peak_run['run']}" if peak_run else None,
        "max_peak_reserved_frac_of_vram": (peak_run["peak_reserved_mb"] / peak_run["vram_total_mb"])
        if peak_run and peak_run.get("vram_total_mb") else None,
        "max_abs_ate_recompute_diff_m": max((abs(r["ate_recompute_m"] - r["ate_rmse_m"]) for r in ok_runs),
                                             default=None),
        "all_ok_runs_official_defaults": all(r.get("official_defaults") for r in ok_runs),
        "all_ok_runs_traj_complete_finite": all(r.get("traj_complete_finite") for r in ok_runs),
    }
    summ["_all"] = allx
    return summ


def plot_traj(seq, k, summ_s, out_png):
    d = RES / f"{seq}_r{k}"
    rm, ref, est, nm = evo_aligned(d / "traj_est.tum", seq)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=110)
    ax.plot(ref[:, 0], ref[:, 1], color="0.25", lw=1.4, label="ground truth")
    ax.plot(est[:, 0], est[:, 1], color="tab:red", lw=1.0, alpha=0.9, label=f"DROID-SLAM mono r{k} (Sim3-aligned)")
    ax.plot(ref[0, 0], ref[0, 1], "o", color="tab:green", ms=6, label="start")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    n_ok = summ_s["n_ok"]
    ax.set_title(f"{seq}: median run r{k} of {n_ok} ok (top view)\n"
                 f"ATE RMSE {rm:.4f} m | paper {PAPER[seq]:.3f} m | ratio {rm / PAPER[seq]:.2f} | n={nm}",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_ate_vs_paper(runs, summ, out_png):
    x = np.arange(len(SEQS))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=110)
    pap = [PAPER[s] for s in SEQS]
    med = [summ[s]["median_ate_rmse_m"] if summ[s]["median_ate_rmse_m"] is not None else 0.0 for s in SEQS]
    ax.bar(x - w / 2, pap, w, color="tab:blue", alpha=0.55, label="paper (Table 3)")
    ax.bar(x + w / 2, med, w, color="tab:orange", alpha=0.55, label="local median of 3 runs")
    first = True
    for i, s in enumerate(SEQS):
        rs = sorted([r for r in runs if r["condition"] == s], key=lambda r: r["run"])
        bad = []
        for j, r in enumerate(rs):
            xx = x[i] + w / 2 + (j - 1) * 0.08
            if r["status"] == "ok":
                ax.plot(xx, r["ate_rmse_m"], "o", color="k", ms=4, label="local run" if first else None)
                first = False
            else:
                ax.plot(xx, 0.0, "x", color="red", ms=7, mew=2)
                bad.append(f"r{r['run']}:{r['status']}")
        if bad:
            ax.annotate("\n".join(bad), (x[i] + w / 2, 0.0), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=6, color="red")
        thr = summ[s]["threshold_m"]
        ax.hlines(thr, x[i] - 0.45, x[i] + 0.45, colors="tab:red", linestyles="--", lw=1,
                  label="per-sequence support limit max(2x paper, paper+0.02)" if i == 0 else None)
        if summ[s]["ratio_to_paper"] is not None:
            top = max([med[i]] + [r["ate_rmse_m"] for r in rs if r["status"] == "ok"])
            ax.annotate(f"x{summ[s]['ratio_to_paper']:.2f}", (x[i] + w / 2, top), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=7)
    # average group
    xa = len(SEQS) + 0.4
    allx = summ["_all"]
    ax.bar(xa - w / 2, PAPER_MEAN, w, color="tab:blue", alpha=0.85)
    if allx["mean_of_medians_m"] is not None:
        ax.bar(xa + w / 2, allx["mean_of_medians_m"], w, color="tab:orange", alpha=0.85)
        ax.annotate(f"x{allx['ratio']:.2f}", (xa + w / 2, allx["mean_of_medians_m"]), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=7)
    ax.hlines([SUPPORT_MEAN], xa - 0.45, xa + 0.45, colors="tab:green", linestyles=":", lw=1.5,
              label="mean support limit 0.033 (1.5x)")
    ax.hlines([REFUTE_MEAN], xa - 0.45, xa + 0.45, colors="purple", linestyles=":", lw=1.5,
              label="mean refute limit 0.044 (2x)")
    ax.set_xticks(list(x) + [xa])
    ax.set_xticklabels([s.replace("_easy", "").replace("_medium", "").replace("_difficult", "") for s in SEQS]
                       + ["mean"], fontsize=9)
    ax.set_ylabel("ATE RMSE [m] (Sim3-aligned, translation)")
    mm = allx["mean_of_medians_m"]
    ax.set_title("EuRoC monocular: local DROID-SLAM (3 runs each, dots; bar = median) vs paper Table 3"
                 + (f"\nmean of 11 medians {mm:.4f} m vs paper 0.022 m; verdict by ticket criteria: {allx['verdict']}"
                    if mm is not None else ""), fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    ax.set_ylim(0, max([summ[s]["threshold_m"] for s in SEQS] + [REFUTE_MEAN]
                       + [r["ate_rmse_m"] for r in runs if r["status"] == "ok"]) * 1.18)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=None)
    a = ap.parse_args()
    td = Path(a.scratch) if a.scratch else ROOT / "research" / "tickets" / T
    (td / "intervention").mkdir(parents=True, exist_ok=True)
    (td / "figures").mkdir(parents=True, exist_ok=True)
    runs = collect_runs(official_defaults())
    summ = summarize(runs)
    m = {"ticket": T, "method": "droid_slam_mono", "eval_cmd": EVAL_CMD, "runs": runs, "summary": summ}
    txt = json.dumps(m, indent=1, allow_nan=False)
    (td / "metrics.json").write_text(txt + "\n", encoding="utf-8")
    for s in SEQS:
        k = summ[s]["median_run"]
        if k is not None:
            plot_traj(s, k, summ[s], td / "intervention" / f"traj_{s}.png")
    plot_ate_vs_paper(runs, summ, td / "figures" / "ate_vs_paper.png")
    allx = summ["_all"]
    print(f"{'seq':16s} {'n_ok':>4s} {'median':>8s} {'min':>8s} {'max':>8s} {'paper':>6s} {'ratio':>6s} {'thr':>6s} pass")
    for s in SEQS:
        e = summ[s]
        f = lambda v, n=4: "   -   " if v is None else f"{v:.{n}f}"
        print(f"{s:16s} {e['n_ok']:4d} {f(e['median_ate_rmse_m']):>8s} {f(e['min_m']):>8s} {f(e['max_m']):>8s} "
              f"{e['paper_ate_m']:6.3f} {f(e['ratio_to_paper'], 2):>6s} {e['threshold_m']:6.3f} {e['pass_criterion']}")
    print("mean_of_medians", allx["mean_of_medians_m"], "ratio", allx["ratio"], "verdict", allx["verdict"],
          "runs ok/failed/oom", allx["n_runs_ok"], allx["n_runs_failed"], allx["n_runs_oom"],
          "max recompute diff", allx["max_abs_ate_recompute_diff_m"])


if __name__ == "__main__":
    main()
