"""T-005: epipolar error of the network-corrected correspondences p* (target) against GT, plus motion-filter / update
statistics, from the T-004 L1 dump results/T-004/probe_r0 (V1_01_easy). CPU only, read-only on the dump.

Outputs
  results/T-005/epipolar/<call:06d>.npz : ii, jj, dist_pos [E,40,64], dist_neg [E,40,64], weight [E,40,64,2],
                                          valid_edge [E], baseline_m [E]  (+ extras: is_inactive, has_gt, ...)
  results/T-005/analysis.json           : summary + breakdowns + GT sanity check
  research/tickets/T-005/metrics.json
Statistic (same as tests/acceptance/check_T-005.py): pixel weight = mean of the 2 weight components; keep weight > 0.5,
finite distances and valid_edge; weighted median = first value where the cumulative weight reaches half the total.
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "droid_probe"))
import gt  # noqa: E402

T = "T-005"
SEQ = "V1_01_easy"
RUN = ROOT / "results" / "T-004" / "probe_r0"
PROBE = RUN / "probe"
OUT = ROOT / "results" / T
EPI = OUT / "epipolar"
TD = ROOT / "research" / "tickets" / T
BASELINE_MIN_M = 0.02
W_THRESH = 0.5


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def wmedian(v, w):
    o = np.argsort(v)
    v, w = v[o], w[o]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, 0.5 * cw[-1])])


def compute_epipolar(K8, g, gneg, save=True):
    """dist_pos / dist_neg for every edge and pixel of every L1 upd file. save=False: in-memory diagnostic only."""
    if save:
        EPI.mkdir(parents=True, exist_ok=True)
    files = sorted((PROBE / "dense").glob("upd_*.npz"))
    kept = {"pos": [], "neg": [], "w": []}
    cache_p, cache_n = {}, {}

    def pose(fid, which):
        c, gg = (cache_p, g) if which == "pos" else (cache_n, gneg)
        if fid not in c:
            c[fid] = gg.T_wc_fid(fid)
        return c[fid]

    rows = []
    for f in files:
        u = np.load(f)
        call = int(f.stem.split("_")[1])
        ii, jj = u["ii"].astype(np.int64), u["jj"].astype(np.int64)
        coords0 = u["coords0"].astype(np.float64)
        target = u["target"].astype(np.float64)
        E = len(ii)
        assert np.allclose(coords0[0, 1], [1, 0]) and np.allclose(coords0[1, 0], [0, 1]), "coords0 layout"
        dpos = np.full((E,) + coords0.shape[:2], np.nan)
        dneg = np.full_like(dpos, np.nan)
        base = np.full(E, np.nan)
        base_neg = np.full(E, np.nan)
        has_gt = np.zeros(E, bool)
        for e in range(E):
            Ti, Tj = pose(int(ii[e]), "pos"), pose(int(jj[e]), "pos")
            if not (np.isfinite(Ti).all() and np.isfinite(Tj).all()):
                continue
            has_gt[e] = True
            Tji = gt.relative_pose(Ti, Tj)
            base[e] = np.linalg.norm(Tji[:3, 3])
            dpos[e] = gt.epipolar_distance(gt.fundamental(Tji, K8), coords0, target[e])
            Tn = gt.relative_pose(pose(int(ii[e]), "neg"), pose(int(jj[e]), "neg"))
            base_neg[e] = np.linalg.norm(Tn[:3, 3])
            dneg[e] = gt.epipolar_distance(gt.fundamental(Tn, K8), coords0, target[e])
        valid = has_gt & (base >= BASELINE_MIN_M)
        dpos32, dneg32 = dpos.astype(np.float32), dneg.astype(np.float32)
        w = u["weight"].astype(np.float32).mean(-1)
        keep = (w > W_THRESH) & np.isfinite(dpos32) & np.isfinite(dneg32) & valid[:, None, None]
        kept["pos"].append(dpos32[keep]); kept["neg"].append(dneg32[keep]); kept["w"].append(w[keep])
        rows.append(dict(call=call, phase=str(u["phase"]), step=int(u["step"]), iter=int(u["iter"]), E=E,
                         n_valid=int(valid.sum()), n_nogt=int((~has_gt).sum()),
                         n_short=int((has_gt & (base < BASELINE_MIN_M)).sum())))
        if not save:
            continue
        out = EPI / f"{call:06d}.npz"
        np.savez_compressed(
            out, ii=ii, jj=jj, dist_pos=dpos.astype(np.float32), dist_neg=dneg.astype(np.float32),
            weight=u["weight"].astype(np.float32), valid_edge=valid, baseline_m=base,
            baseline_neg_m=base_neg, has_gt=has_gt, is_inactive=u["is_inactive"], call=np.int64(call),
            phase=u["phase"], step=u["step"], iter=u["iter"], n_edges_total=u["n_edges_total"],
            gt_convention=np.str_(g.convention))
    vp, vn, ww = (np.concatenate(kept[k]) for k in ("pos", "neg", "w"))
    mp, mn = wmedian(vp, ww), wmedian(vn, ww)
    return rows, dict(median_pos=mp, median_neg=mn, ratio=mn / mp, n_pixels=int(len(vp)))


def epi_stats(files, select=None):
    """Exactly the acceptance recompute; `select(z) -> bool mask [E]` optionally restricts edges (breakdowns)."""
    vp, vn, ww = [], [], []
    for f in files:
        z = np.load(f)
        w = z["weight"].mean(-1)
        keep = (w > W_THRESH) & np.isfinite(z["dist_pos"]) & np.isfinite(z["dist_neg"])
        keep &= z["valid_edge"][:, None, None] if "valid_edge" in z else True
        if select is not None:
            keep &= select(z)[:, None, None]
        vp.append(z["dist_pos"][keep]); vn.append(z["dist_neg"][keep]); ww.append(w[keep])
    vp, vn, ww = map(np.concatenate, (vp, vn, ww))
    if len(vp) == 0:
        return None
    mp, mn = wmedian(vp, ww), wmedian(vn, ww)
    return dict(median_pos=mp, median_neg=mn, ratio=mn / mp, n_pixels=int(len(vp)),
                mean_pos=float(np.average(vp, weights=ww)), p90_pos=float(np.percentile(vp, 90)),
                frac_pos_le_0p5=float(np.average(vp <= 0.5, weights=ww)))


def gt_sanity(g, gneg):
    """Relative rotation between consecutive frontend keyframes: SLAM (frontend_end) vs GT (pos / neg control)."""
    z = np.load(PROBE / "state" / "frontend_end.npz")
    fid, Tcw = z["fid"], z["T_cw"].astype(np.float64)
    R_cw = gt.quat_wxyz_to_R(np.concatenate([Tcw[:, 6:7], Tcw[:, 3:6]], 1))  # lietorch [t, qx qy qz qw]
    errs = {"pos": [], "neg": []}
    for k in range(len(fid) - 1):
        a, b = int(fid[k]), int(fid[k + 1])
        R_ji_est = R_cw[k + 1] @ R_cw[k].T  # camera k -> camera k+1
        for name, gg in (("pos", g), ("neg", gneg)):
            Ti, Tj = gg.T_wc_fid(a), gg.T_wc_fid(b)
            if not (np.isfinite(Ti).all() and np.isfinite(Tj).all()):
                continue
            R_ji_gt = gt.relative_pose(Ti, Tj)[:3, :3]
            if gt.rotation_angle_deg(R_ji_gt) < 1.0:  # axis ill-defined for tiny rotations
                continue
            errs[name].append(gt.rotation_angle_deg(R_ji_est.T @ R_ji_gt))
    return {k: dict(median_deg=float(np.median(v)), n=len(v)) for k, v in errs.items()}


def gt_vs_euroc_csv(g):
    """Body pose from gt.py vs the original EuRoC state_groundtruth_estimate0/data.csv (q_RS_w first) at equal ns."""
    csv = ROOT / "data" / "euroc" / SEQ / "mav0" / "state_groundtruth_estimate0" / "data.csv"
    orig = {}
    with open(csv, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            c = line.strip().split(",")
            orig[int(c[0])] = (np.array(c[1:4], float), np.array(c[4:8], float))
    dp, dr = [], []
    for k, t in enumerate(g.ts):
        if int(t) not in orig:
            continue
        pb, qb = orig[int(t)]
        T = g.T_wb_samples[k]
        dp.append(np.linalg.norm(T[:3, 3] - pb))
        dr.append(gt.rotation_angle_deg(T[:3, :3].T @ gt.quat_wxyz_to_R(qb)))
    return dict(n=len(dp), max_mm=1000 * float(np.max(dp)), median_mm=1000 * float(np.median(dp)),
                max_deg=float(np.max(dr)), median_deg=float(np.median(dr)))


def events_stats():
    ev = read_jsonl(PROBE / "events.jsonl")
    fin = [e for e in ev if e["type"] == "frame_in"]
    acc = sum(bool(e["accepted"]) for e in fin) / len(fin)
    flows = np.array([e["flow_mean"] for e in fin if e["flow_mean"] is not None], float)
    steps = defaultdict(list)
    for e in ev:
        if e["type"] == "update" and e["phase"] == "frontend":
            steps[e["step"]].append((e["iter"], e["delta_mean"]))
    dec = [sorted(v)[-1][1] < sorted(v)[0][1] for v in steps.values() if len(v) >= 2]
    thr = sorted({e["thresh"] for e in fin})
    kfr = [e for e in ev if e["type"] == "kf_remove"]
    return dict(mf_accept_rate=float(acc), mf_flow_median=float(np.median(flows)), mf_thresh=float(thr[0]),
                mf_thresh_values=thr, n_frame_in=len(fin), n_accepted=int(sum(bool(e["accepted"]) for e in fin)),
                upd_delta_decrease_frac=float(np.mean(dec)), n_frontend_steps=len(dec),
                n_kf_remove=len(kfr), kf_remove_thresh=sorted({e["thresh"] for e in kfr}))


def main():
    t0 = time.time()
    st = np.load(PROBE / "state" / "frontend_end.npz")
    intr_video = st["intrinsics"].astype(np.float64)
    intr_ref = gt.intrinsics_net()
    print("video intrinsics (1/8):", intr_video, " test_euroc-derived:", intr_ref,
          " max abs diff:", float(np.max(np.abs(intr_video - intr_ref))))
    assert np.max(np.abs(intr_video - intr_ref)) < 1e-4
    K8 = gt.K_from_intrinsics(intr_video)
    g = gt.EurocGT(SEQ)                                   # verified file convention (droid_cam0)
    gneg = gt.EurocGT(SEQ, use_extrinsics=False)
    g_lit = gt.EurocGT(SEQ, convention="spec_v1_body")   # literal probe_spec v1 section 3 reading (diagnostic)
    g_lit_neg = gt.EurocGT(SEQ, convention="spec_v1_body", use_extrinsics=False)
    csvchk = {"droid_cam0": gt_vs_euroc_csv(g), "spec_v1_body": gt_vs_euroc_csv(g_lit)}
    print("GT body pose vs original EuRoC csv:", csvchk)
    ns = g.image_ns
    in_range = [t for t in ns if g.ts[0] <= t <= g.ts[-1]]
    exact = np.isin(np.array(in_range, np.int64), g.ts).mean()
    no_gt_fids = [k for k, t in enumerate(ns) if not (g.ts[0] <= t <= g.ts[-1])]
    print(f"images {len(ns)}, GT rows {len(g.ts)}, images inside GT range {len(in_range)} (exact ns match {exact:.4f}),"
          f" fids without GT: {no_gt_fids[:3]}..{no_gt_fids[-3:]} ({len(no_gt_fids)})")
    san = gt_sanity(g, gneg)
    san_lit = gt_sanity(g_lit, g_lit_neg)
    print("GT sanity (relative rotation SLAM vs GT, consecutive keyframes):", san, " literal spec reading:", san_lit)

    _, lit = compute_epipolar(K8, g_lit, g_lit_neg, save=False)
    print("diagnostic, literal spec reading:", lit)
    rows, mem = compute_epipolar(K8, g, gneg, save=True)
    files = sorted(EPI.glob("*.npz"))
    allst = epi_stats(files)
    print("epipolar all:", allst)
    assert abs(allst["median_pos"] - mem["median_pos"]) < 1e-6 and allst["n_pixels"] == mem["n_pixels"]

    brk = {}
    for ph in ("init", "frontend", "backend1", "backend2"):
        brk[f"phase={ph}"] = epi_stats(files, lambda z, ph=ph: np.full(len(z["ii"]), str(z["phase"]) == ph))
    brk["active_edges"] = epi_stats(files, lambda z: ~z["is_inactive"])
    brk["inactive_edges"] = epi_stats(files, lambda z: z["is_inactive"])
    brk["frontend_iter0"] = epi_stats(files, lambda z: np.full(len(z["ii"]), str(z["phase"]) == "frontend"
                                                               and int(z["iter"]) == 0))
    last_iter = defaultdict(int)
    for r in rows:
        if r["phase"] == "frontend":
            last_iter[r["step"]] = max(last_iter[r["step"]], r["iter"])
    brk["frontend_last_iter"] = epi_stats(files, lambda z: np.full(len(z["ii"]), str(z["phase"]) == "frontend" and
                                                                   int(z["iter"]) == last_iter[int(z["step"])]))
    for k, v in brk.items():
        print("  breakdown", k, v)

    evs = events_stats()
    n_edges_total = sum(r["E"] for r in rows)
    n_valid = sum(r["n_valid"] for r in rows)
    n_short = sum(r["n_short"] for r in rows)
    n_nogt = sum(r["n_nogt"] for r in rows)
    ut, ut_line = None, ""
    try:
        import subprocess
        p = subprocess.run([sys.executable, str(ROOT / "tools" / "droid_probe" / "tests" / "test_epipolar.py")],
                           capture_output=True, text=True, timeout=600, cwd=str(ROOT))
        ut = p.returncode == 0
        ut_line = p.stdout.strip().splitlines()[-1]
        print(ut_line)
    except Exception as e:  # noqa: BLE001
        print("unit test run failed:", e)
    mp, mn = allst["median_pos"], allst["median_neg"]
    if mp <= 0.5 and mn / mp >= 3 and ut:
        verdict = "support"
    elif mp >= 2.0 or mn / mp < 1.5 or not ut:
        verdict = "refute"
    else:
        verdict = "inconclusive"
    summary = {
        "mf_accept_rate": evs["mf_accept_rate"], "mf_flow_median": evs["mf_flow_median"], "mf_thresh": evs["mf_thresh"],
        "upd_delta_decrease_frac": evs["upd_delta_decrease_frac"],
        "epi_pos_median_netpx": mp, "epi_neg_median_netpx": mn, "epi_ratio": mn / mp,
        "n_pixels_epi": allst["n_pixels"], "n_edges_epi": int(n_valid), "n_edges_skipped_baseline": int(n_short),
        "n_edges_skipped_nogt": int(n_nogt), "n_edges_total": int(n_edges_total), "n_upd_files": len(rows),
        "n_frame_in": evs["n_frame_in"], "n_accepted": evs["n_accepted"], "n_frontend_steps": evs["n_frontend_steps"],
        "n_kf_remove": evs["n_kf_remove"],
        "epi_pos_mean_netpx": allst["mean_pos"], "epi_pos_frac_le_0p5": allst["frac_pos_le_0p5"],
        "unit_test_pass": bool(ut), "unit_test_result": ut_line, "verdict": verdict,
        "crit_support_pos_max_netpx": 0.5, "crit_support_ratio_min": 3.0, "crit_refute_pos_min_netpx": 2.0,
        "crit_refute_ratio_max": 1.5, "baseline_min_m": BASELINE_MIN_M, "weight_thresh": W_THRESH,
        "epi_pos_p90_netpx": allst["p90_pos"],
        "gt_convention": g.convention,
        "gtcheck_body_vs_euroc_csv_max_mm": csvchk["droid_cam0"]["max_mm"],
        "gtcheck_body_vs_euroc_csv_max_deg": csvchk["droid_cam0"]["max_deg"],
        "gtcheck_body_vs_euroc_csv_n": csvchk["droid_cam0"]["n"],
        "gtcheck_relrot_err_deg_median_pos": san["pos"]["median_deg"],
        "gtcheck_relrot_err_deg_median_neg": san["neg"]["median_deg"], "gtcheck_n_pairs": san["pos"]["n"],
        "diag_specliteral_epi_pos_median_netpx": lit["median_pos"],
        "diag_specliteral_epi_neg_median_netpx": lit["median_neg"],
        "diag_specliteral_epi_ratio": lit["ratio"], "diag_specliteral_n_pixels": lit["n_pixels"],
        "diag_specliteral_body_vs_euroc_csv_median_mm": csvchk["spec_v1_body"]["median_mm"],
        "diag_specliteral_body_vs_euroc_csv_median_deg": csvchk["spec_v1_body"]["median_deg"],
        "diag_specliteral_relrot_err_deg_median": san_lit["pos"]["median_deg"],
        "epi_breakdown": {k: (None if v is None else {kk: v[kk] for kk in ("median_pos", "median_neg", "ratio",
                                                                         "n_pixels")}) for k, v in brk.items()},
    }
    ate = json.load(open(RUN / "ate.json", encoding="utf-8"))
    metrics = {
        "ticket": T, "method": "droid_slam_mono",
        "eval_cmd": "python scripts/T-005_analyze.py (epipolar distance of p* to GT epipolar lines, K8 = video intrinsics,"
                    " weight>0.5, weighted median; reads results/T-004/probe_r0, writes results/T-005/epipolar)",
        "runs": [{"condition": "probe_r0", "run": 0, "status": "ok", "dir": "results/T-004/probe_r0",
                  "epi_dir": "results/T-005/epipolar", "ate_rmse_m": ate.get("ate_rmse_m")}],
        "summary": summary,
    }
    TD.mkdir(parents=True, exist_ok=True)
    with open(TD / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    with open(OUT / "analysis.json", "w", encoding="utf-8") as f:
        json.dump(dict(summary=summary, events=evs, epi_all=allst, breakdown=brk, gt_sanity=san,
                       gt_sanity_specliteral=san_lit, gt_vs_euroc_csv=csvchk, diag_specliteral=lit, per_call=rows,
                       intrinsics_video=intr_video.tolist(), no_gt_fids=no_gt_fids, wall_s=time.time() - t0),
                  f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "epi_breakdown"}, indent=1))
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
