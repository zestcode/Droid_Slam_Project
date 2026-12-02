"""T-007 analysis: BA before/after corrections + stage-wise error budget of T-004 probe_r0 (V1_01_easy, L1).

Read-only on results/T-004/probe_r0 and results/T-005. CPU only (numpy + evo). Writes
  results/T-007/analysis.json, results/T-007/cache.npz        (details for the figures)
  research/tickets/T-007/metrics.json, research/tickets/T-007/error_budget.csv
"""
import csv
import importlib.util
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("t007lib", Path(__file__).with_name("T-007_lib.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def r6(x):
    return None if x is None else float(x)


def ba_residuals(ba):
    dec = np.array([b["resid_w_after"] < b["resid_w_before"] for b in ba])
    out = {"ba_resid_decrease_frac": float(dec.mean()), "n_ba_calls": int(len(ba)), "n_ba_resid_decrease": int(dec.sum())}
    detail = {}
    for ph in L.PHASES:
        sel = [b for b in ba if b["phase"] == ph]
        d = np.array([b["resid_w_after"] < b["resid_w_before"] for b in sel])
        out[f"ba_resid_decrease_frac_{ph}"] = float(d.mean())
        rb = np.array([b["resid_w_before"] for b in sel])
        ra = np.array([b["resid_w_after"] for b in sel])
        detail[ph] = {"n": int(len(sel)), "n_decrease": int(d.sum()),
                      "resid_w_before_median": float(np.median(rb)), "resid_w_after_median": float(np.median(ra)),
                      "after_over_before_median": float(np.median(ra / rb))}
    bad = [{"call": b["call"], "phase": b["phase"], "step": b["step"], "iter": b["iter"],
            "resid_w_before": b["resid_w_before"], "resid_w_after": b["resid_w_after"]} for b, k in zip(ba, dec) if not k]
    return out, detail, bad


def stage_ates(G):
    ki = L.load_state("kf_init")
    keep = ~ki["removed"].astype(bool)
    snaps = {"kf_init": (ki["fid"][keep], ki["T_cw_init"][keep])}
    for t in ["frontend_end", "backend1_end", "backend2_end"]:
        z = L.load_state(t)
        snaps[t] = (z["fid"], z["T_cw"])
    res = {t: L.keyframe_ate(G, *snaps[t]) for t in snaps}
    return snaps, res, int(keep.sum()), int(len(keep))


def full_errors(G):
    """Per-frame Sim3-aligned errors of traj_est.tum (exact ns match); evo value = official ATE."""
    tum = L.RUN / "traj_est.tum"
    ate_evo, n_evo = L.evo_ate(tum)
    ns, xyz, q = L.read_tum_ns(tum)
    fid_of_ns = {int(v): k for k, v in enumerate(G.image_ns)}
    fids = np.array([fid_of_ns[int(v)] for v in ns])
    m = np.array([G.has(f) for f in fids])
    ref = np.array([G.pos(f) for f in fids[m]])
    s, R, t = L.umeyama_sim3(xyz[m], ref)
    al = L.apply_sim3(s, R, t, xyz[m])
    err = np.linalg.norm(ref - al, axis=1)
    return {"ate_evo": ate_evo, "n_evo": n_evo, "rmse_own": float(np.sqrt((err ** 2).mean())), "n": int(m.sum()),
            "fid": fids[m], "err": err, "aligned": al, "ref": ref, "s": s, "R": R, "t": t,
            "fid_all": fids, "xyz": xyz, "q": q, "ns": ns}


def recon_check(G, full):
    """fill.npz T_cw_final -> traj_est.tum (positions and rotations); plus diagnostic: backend2_end -> T_cw_interp."""
    fill = L.load_state("fill")
    be2 = L.load_state("backend2_end")
    out = {}
    out["fill_fids_equal_traj_rows"] = bool(np.array_equal(fill["fid"], full["fid_all"]))
    C = L.cam_centers(fill["T_cw_final"])
    dpos = np.abs(C - full["xyz"])
    out["recon_max_abs_pos_diff"] = float(dpos.max())
    out["recon_allclose_1e-4"] = bool(np.allclose(C, full["xyz"], atol=1e-4))
    R_tr = L.quat_xyzw_to_R(full["q"])
    R_fi = L.R_wc_of(fill["T_cw_final"])
    out["recon_max_rot_diff_deg"] = float(L.rot_angle_deg(np.swapaxes(R_tr, -1, -2) @ R_fi).max())
    # diagnostic: linear SE3 interpolation of the backend2_end keyframe poses (PoseTrajectoryFiller.__fill)
    ts = be2["fid"].astype(float)
    Rk, tk = L.Tcw_split(be2["T_cw"])
    N = len(ts)
    Ri, ti = L.Tcw_split(fill["T_cw_interp"])
    dts, drs = [], []
    for k, f in enumerate(fill["fid"]):
        i0 = int((ts <= f).sum()) - 1
        i1 = i0 + 1 if i0 < N - 1 else i0
        a = (f - ts[i0]) / (ts[i1] - ts[i0] + 1e-3)
        Rd = Rk[i1] @ Rk[i0].T
        td = tk[i1] - Rd @ tk[i0]
        Ra, ta = L.se3_pow(Rd, td, a)
        Rg, tg = Ra @ Rk[i0], Ra @ tk[i0] + ta
        dts.append(float(np.abs(tg - ti[k]).max()))
        dr = L.rot_angle_deg(Rg.T @ Ri[k])
        drs.append(float(dr))
    dts, drs = np.array(dts), np.array(drs)
    inr = fill["fid"] <= ts[-1]   # frames up to the last keyframe (after it: t1 == t0, dt = 1e-3 in the filler)
    out["diag_interp_from_be2_max_abs_t_diff"] = float(dts[inr].max())
    out["diag_interp_from_be2_max_rot_diff_deg"] = float(drs[inr].max())
    out["diag_interp_after_last_kf_max_abs_t_diff"] = float(dts[~inr].max())
    out["diag_interp_after_last_kf_max_rot_diff_deg"] = float(drs[~inr].max())
    out["diag_interp_n_after_last_kf"] = int((~inr).sum())
    # diagnostic: how far the motion-only BA moved the filled poses (current = backend2 scale units)
    Cf, Ci = L.cam_centers(fill["T_cw_final"]), L.cam_centers(fill["T_cw_interp"])
    out["diag_fill_ba_center_shift_median"] = float(np.median(np.linalg.norm(Cf - Ci, axis=1)))
    return out, fill


def ba_gt_effect(G, ba_by_call):
    """Mean rotation RPE of adjacent keyframe pairs in the BA window, before vs after, for every BA call whose full
    before/after poses are in the dump (dense/ba_<call>.npz; ba.jsonl itself only stores |dpose|)."""
    rows = []
    for p in sorted((L.PROBE / "dense").glob("ba_*.npz")):
        c = int(p.stem.split("_")[1])
        z = np.load(p)
        fids = z["kf_window"].astype(int)
        o = np.argsort(fids, kind="stable")
        fids = fids[o]
        Rb = L.R_wc_of(z["T_cw_before"])[o]
        Ra = L.R_wc_of(z["T_cw_after"])[o]
        eb, ea = [], []
        for k in range(len(fids) - 1):
            fa, fb = fids[k], fids[k + 1]
            if not (G.has(fa) and G.has(fb)):
                continue
            Ta, Tb = G.T_wc(fa), G.T_wc(fb)
            Rg = Tb[:3, :3].T @ Ta[:3, :3]
            eb.append(L.rot_angle_deg(Rg.T @ (Rb[k + 1].T @ Rb[k])))
            ea.append(L.rot_angle_deg(Rg.T @ (Ra[k + 1].T @ Ra[k])))
        b = ba_by_call[c]
        r = {"call": c, "phase": b["phase"], "step": b["step"], "iter": b["iter"], "n_window": int(len(fids)),
             "fid_min": int(fids.min()), "fid_max": int(fids.max()), "n_pairs": len(eb),
             "window_fids": fids.tolist()}
        if eb:
            mb, ma = float(np.mean(eb)), float(np.mean(ea))
            r.update({"rpe_rot_before_deg": mb, "rpe_rot_after_deg": ma, "ratio": ma / mb if mb > 0 else float("nan"),
                      "ba_gt_worse": bool(ma > L.GT_WORSE_RATIO * mb)})
        else:
            r.update({"rpe_rot_before_deg": None, "rpe_rot_after_deg": None, "ratio": None, "ba_gt_worse": None})
        rows.append(r)
    return rows


def kf_last_frontend_ba(rows, kf_fids):
    """For each keyframe: the last gid=fe BA call in which it is an endpoint of an active edge -> (#edges, mean weight)."""
    last = {}
    life = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["call"]):
        if r["gid"] != "fe":
            continue
        cnt, sw = defaultdict(int), defaultdict(float)
        for e, w in zip(r["active"], r["weight_mean"]):
            for f in set(e):
                cnt[f] += 1
                sw[f] += w
        for f in cnt:
            last[f] = (r["call"], r["phase"], r["step"], cnt[f], sw[f] / cnt[f])
            life[f].append((cnt[f], sw[f] / cnt[f]))
    out = {}
    for f in kf_fids:
        f = int(f)
        c, ph, st, n, w = last[f]
        lf = np.array(life[f], float)
        out[f] = {"call": c, "phase": ph, "step": st, "n_edges": n, "conf": w,
                  "life_n_calls": int(len(lf)), "life_n_edges_median": float(np.median(lf[:, 0])),
                  "life_conf_median": float(np.median(lf[:, 1]))}
    return out


def epipolar_samples():
    """T-005 epipolar outputs (read-only): per edge weighted median of dist_pos over pixels with mean weight > 0.5."""
    E = defaultdict(list)
    per_call = []
    for p in sorted((L.T005 / "epipolar").glob("*.npz")):
        z = np.load(p)
        c, ph = int(z["call"]), str(z["phase"])
        w = z["weight"].mean(-1)
        d = z["dist_pos"]
        vv, ww, used = [], [], []
        for e in range(len(z["ii"])):
            if not bool(z["valid_edge"][e]):
                continue
            m = (w[e] > 0.5) & np.isfinite(d[e])
            if m.sum() == 0:
                continue
            E["call"].append(c)
            E["phase"].append(ph)
            E["fid_i"].append(int(z["ii"][e]))
            E["fid_j"].append(int(z["jj"][e]))
            E["wmed"].append(L.wmedian(d[e][m], w[e][m]))
            E["npix"].append(int(m.sum()))
            vv.append(d[e][m])
            ww.append(w[e][m])
            used += [int(z["ii"][e]), int(z["jj"][e])]
        if vv:
            per_call.append({"call": c, "phase": ph, "wmed": L.wmedian(np.concatenate(vv), np.concatenate(ww)),
                             "fid_min": int(min(used)), "fid_max": int(max(used))})
    return {k: np.array(v) for k, v in E.items()}, per_call


def main():
    t_start = time.time()
    L.OUT.mkdir(parents=True, exist_ok=True)
    L.TD.mkdir(parents=True, exist_ok=True)
    G = L.GT()
    ba = L.read_jsonl(L.PROBE / "ba.jsonl")
    rows = L.read_jsonl(L.PROBE / "graph.jsonl")
    events = L.read_jsonl(L.PROBE / "events.jsonl")
    ba_by_call = {b["call"]: b for b in ba}
    ate_json = json.load(open(L.RUN / "ate.json", encoding="utf-8"))

    # ---- 1. BA residuals
    res_sum, res_detail, res_bad = ba_residuals(ba)
    print("BA residual decrease:", res_sum)

    # ---- 2. stage ATE
    snaps, st, n_keep, n_kf_init_all = stage_ates(G)
    full = full_errors(G)
    ate = {t: st[t]["rmse"] for t in st}
    ate["full"] = full["ate_evo"]
    npos = {t: st[t]["n"] for t in st}
    npos["full"] = full["n_evo"]
    print("stage ATE:", {k: round(v, 6) for k, v in ate.items()}, "n:", npos)
    print("full: evo", full["ate_evo"], "own", full["rmse_own"], "ate.json", ate_json["ate_rmse_m"])

    # ---- 3. reconstruction
    rec, fill = recon_check(G, full)
    print("recon:", rec)

    # ---- 4. BA GT effect
    gte = ba_gt_effect(G, ba_by_call)
    ev = [r for r in gte if r["ba_gt_worse"] is not None]
    n_worse = sum(r["ba_gt_worse"] for r in ev)
    gt_by_phase = {}
    for ph in L.PHASES:
        e = [r for r in ev if r["phase"] == ph]
        if e:
            gt_by_phase[ph] = {"n": len(e), "n_worse": int(sum(r["ba_gt_worse"] for r in e)),
                               "frac": float(np.mean([r["ba_gt_worse"] for r in e])),
                               "rpe_before_median_deg": float(np.median([r["rpe_rot_before_deg"] for r in e])),
                               "rpe_after_median_deg": float(np.median([r["rpe_rot_after_deg"] for r in e]))}
    print("BA GT effect: evaluated", len(ev), "of", len(gte), "dense calls; worse", n_worse, gt_by_phase)

    # ---- 5. keyframe stats (last frontend BA)
    kf = snaps["frontend_end"][0].astype(int)
    kst = kf_last_frontend_ba(rows, kf)
    kn = np.array([kst[int(f)]["n_edges"] for f in kf], float)
    kc = np.array([kst[int(f)]["conf"] for f in kf], float)
    kl_n = np.array([kst[int(f)]["life_n_edges_median"] for f in kf], float)
    kl_c = np.array([kst[int(f)]["life_conf_median"] for f in kf], float)
    p10_edges = float(np.percentile(kn, L.PCTL))
    p10_conf = float(np.percentile(kc, L.PCTL))
    kf_int = np.diff(kf)
    med_int = float(np.median(kf_int))
    print("kf interval median", med_int, "p10 edges", p10_edges, "p10 conf", p10_conf)

    # ---- 6. top-10 error frames + flags
    order = np.argsort(-full["err"], kind="stable")[:10]
    top = []
    for k in order:
        f = int(full["fid"][k])
        nk = int(kf[np.argmin(np.abs(kf - f))])          # nearest final keyframe (ties -> earlier fid)
        ka = int(kf[kf <= f].max())
        later = kf[kf > f]
        kb = int(later.min()) if len(later) else int(G.n_images)  # after the last keyframe: open gap to sequence end
        gap = kb - ka
        calls = [r for r in ev if nk in r["window_fids"]]
        nw = int(sum(r["ba_gt_worse"] for r in calls))
        flags = {"motion_filter_gap": bool(gap > L.GAP_FACTOR * med_int),
                 "low_confidence": bool(kst[nk]["conf"] < p10_conf),
                 "ba_gt_worse": bool(len(calls) > 0 and nw > len(calls) / 2),
                 "few_edges": bool(kst[nk]["n_edges"] < p10_edges)}
        kerr = {t: float(st[t]["err"][np.where(st[t]["fid"] == nk)[0][0]]) for t in st if nk in set(st[t]["fid"].tolist())}
        top.append({"fid": f, "err_m": float(full["err"][k]), "flags": flags, "nearest_kf_stage_err_m": kerr,
                    "nearest_kf": nk, "bracket_kf": [ka, kb if len(later) else None], "gap": int(gap),
                    "kf_last_fe_call": kst[nk]["call"], "kf_n_edges": int(kst[nk]["n_edges"]),
                    "kf_conf": float(kst[nk]["conf"]), "n_ba_calls_with_gt": len(calls), "n_ba_gt_worse": nw})
    for x in top:
        print("top", x["fid"], round(x["err_m"], 5), x["flags"], "nk", x["nearest_kf"], "gap", x["gap"],
              "edges", x["kf_n_edges"], "conf", round(x["kf_conf"], 3), "gtcalls", x["n_ba_calls_with_gt"], x["n_ba_gt_worse"])

    # ---- 7. backend correction (frontend_end -> backend2_end, Sim3-aligned snapshots)
    fe_T, be2_T = snaps["frontend_end"][1], snaps["backend2_end"][1]
    C_fe, C_be2 = L.cam_centers(fe_T), L.cam_centers(be2_T)
    s_a, R_a, t_a = L.umeyama_sim3(C_fe, C_be2)
    d_tr_units = np.linalg.norm(L.apply_sim3(s_a, R_a, t_a, C_fe) - C_be2, axis=1)
    d_tr_m = d_tr_units * st["backend2_end"]["s"]
    d_rot = L.rot_angle_deg(np.swapaxes(L.R_wc_of(be2_T), -1, -2) @ (R_a @ L.R_wc_of(fe_T)))

    # ---- 8. diagnostic: full trajectory (own Sim3) evaluated only at keyframe fids
    kfset = set(int(f) for f in kf)
    at_kf = np.array([int(f) in kfset for f in full["fid"]])
    diag_full_at_kf = float(np.sqrt((full["err"][at_kf] ** 2).mean()))
    diag_full_non_kf = float(np.sqrt((full["err"][~at_kf] ** 2).mean()))

    # ---- 9. T-005 epipolar samples, motion filter, heatmap data
    epi_e, epi_c = epipolar_samples()
    fin = [e for e in events if e["type"] == "frame_in"]
    mf_fid = np.array([e["fid"] for e in fin])
    mf_flow = np.array([np.nan if e["flow_mean"] is None else e["flow_mean"] for e in fin], float)
    mf_acc = np.array([bool(e["accepted"]) for e in fin])
    mf_thr = float(fin[1]["thresh"])
    fe_ba = [b for b in ba if b.get("gid", "fe") == "fe" and b["phase"] in ("init", "frontend")]
    hm_fids = np.array(sorted({int(d[0]) for b in fe_ba for d in b["dpose"]}))
    col = {f: k for k, f in enumerate(hm_fids)}
    hm = np.full((len(fe_ba), len(hm_fids)), np.nan, np.float32)
    hm_rot = np.full((len(fe_ba), len(hm_fids)), np.nan, np.float32)
    for r, b in enumerate(fe_ba):
        for f, dt, dr in b["dpose"]:
            hm[r, col[int(f)]] = dt
            hm_rot[r, col[int(f)]] = dr
    ki = L.load_state("kf_init")
    removed_fids = set(int(f) for f in ki["fid"][ki["removed"].astype(bool)])

    # ---- verdict (ticket criteria)
    f_dec = res_sum["ba_resid_decrease_frac"]
    recon = rec["recon_allclose_1e-4"]
    CRIT_SUP, CRIT_REF, CRIT_TOL = 0.95, 0.80, 1e-4   # ticket support / refute thresholds; recon tolerance
    verdict = ("support" if (f_dec >= CRIT_SUP and recon) else
               ("refute" if (f_dec < CRIT_REF or not recon) else "inconclusive"))

    summary = dict(res_sum)
    summary.update({
        "ate_kf_init_m": ate["kf_init"], "ate_frontend_end_m": ate["frontend_end"],
        "ate_backend1_end_m": ate["backend1_end"], "ate_backend2_end_m": ate["backend2_end"], "ate_full_m": ate["full"],
        "n_poses": npos,
        "backend_reduction_frac": 1.0 - ate["backend2_end"] / ate["frontend_end"],
        "filler_delta_m": ate["full"] - ate["backend2_end"],
        "frontend_vs_kf_init_delta_m": ate["frontend_end"] - ate["kf_init"],
        "ate_drop_frontend_m": ate["kf_init"] - ate["frontend_end"],
        "ate_drop_backend1_m": ate["frontend_end"] - ate["backend1_end"],
        "ate_drop_backend2_m": ate["backend1_end"] - ate["backend2_end"],
        "top_error_err_min_m": float(min(x["err_m"] for x in top)),
        "top_error_err_max_m": float(max(x["err_m"] for x in top)),
        "top_error_worst_nearest_kf": int(top[0]["nearest_kf"]),
        "top_error_worst_nearest_kf_err_frontend_end_m": top[0]["nearest_kf_stage_err_m"]["frontend_end"],
        "top_error_worst_nearest_kf_err_backend2_end_m": top[0]["nearest_kf_stage_err_m"]["backend2_end"],
        "backend1_delta_m": ate["backend1_end"] - ate["frontend_end"],
        "backend2_delta_m": ate["backend2_end"] - ate["backend1_end"],
        "ate_full_over_paper_full": ate["full"] / L.PAPER_REF["full_m"],
        "ate_frontend_end_over_paper_odometry": ate["frontend_end"] / L.PAPER_REF["odometry_m"],
        "ba_gt_worse_frac": float(n_worse / len(ev)) if ev else None,
        "ba_gt_n_calls": len(ev), "ba_gt_n_worse": int(n_worse), "ba_gt_n_dense_calls": len(gte),
        "ba_gt_by_phase": gt_by_phase,
        "top_error_frames": top,
        "paper_ref": dict(L.PAPER_REF),
        "recon_ok": bool(recon),
        "recon_max_abs_pos_diff": rec["recon_max_abs_pos_diff"],
        "recon_max_rot_diff_deg": rec["recon_max_rot_diff_deg"],
        "diag_interp_from_be2_max_abs_t_diff": rec["diag_interp_from_be2_max_abs_t_diff"],
        "diag_interp_from_be2_max_rot_diff_deg": rec["diag_interp_from_be2_max_rot_diff_deg"],
        "diag_interp_after_last_kf_max_abs_t_diff": rec["diag_interp_after_last_kf_max_abs_t_diff"],
        "diag_interp_after_last_kf_max_rot_diff_deg": rec["diag_interp_after_last_kf_max_rot_diff_deg"],
        "diag_interp_n_after_last_kf": rec["diag_interp_n_after_last_kf"],
        "kf_last_n_edges_eq2_frac": float(np.mean(kn == 2)),
        "kf_last_conf_lt_0p01_frac": float(np.mean(kc < 0.01)),
        "kf_last_conf_median": float(np.median(kc)),
        "kf_life_n_edges_median_median": float(np.median(kl_n)),
        "kf_life_conf_median_median": float(np.median(kl_c)),
        "kf_interval_median_fid": med_int, "kf_gap_threshold_fid": L.GAP_FACTOR * med_int,
        "kf_n_edges_p10": p10_edges, "kf_conf_p10": p10_conf,
        "n_kf_final": int(len(kf)), "n_kf_init_entries": n_kf_init_all, "n_kf_init_kept": n_keep,
        "ate_full_m_ate_json": float(ate_json["ate_rmse_m"]),
        "ate_full_own_umeyama_m": full["rmse_own"],
        "sim3_scale": {t: float(st[t]["s"]) for t in st} | {"full": float(full["s"])},
        "backend_corr_trans_m_median": float(np.median(d_tr_m)), "backend_corr_trans_m_max": float(d_tr_m.max()),
        "backend_corr_rot_deg_median": float(np.median(d_rot)), "backend_corr_rot_deg_max": float(d_rot.max()),
        "diag_full_at_kf_rmse_m": diag_full_at_kf, "diag_full_non_kf_rmse_m": diag_full_non_kf,
        "n_ba_resid_not_decrease": len(res_bad),
        "verdict": verdict,
        "crit_support_decrease_frac_min": CRIT_SUP, "crit_refute_decrease_frac_max": CRIT_REF,
        "crit_recon_tol": CRIT_TOL, "ba_gt_worse_ratio_threshold": L.GT_WORSE_RATIO,
        "criteria": {"support": "ba_resid_decrease_frac >= 0.95 and recon (<= 1e-4)",
                     "refute": "ba_resid_decrease_frac < 0.80 or not recon"},
    })
    metrics = {
        "ticket": "T-007",
        "method": "droid_slam_mono",
        "eval_cmd": ("python scripts/T-007_analyze.py (read-only on results/T-004/probe_r0; stage ATE = Umeyama Sim3 of "
                     "keyframe camera centres vs GT positions, exact ns match; full = evo APE translation_part, "
                     "align=True, correct_scale=True)"),
        "runs": [{"condition": "probe_r0", "run": 0, "status": "ok", "ate_rmse_m": ate["full"],
                  "dir": "results/T-004/probe_r0"}],
        "summary": summary,
    }
    with open(L.TD / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    with open(L.TD / "error_budget.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "ate_rmse_m", "delta_from_prev_m", "n_poses"])
        prev = None
        for t in L.STAGES:
            w.writerow([t, f"{ate[t]:.9f}", "" if prev is None else f"{ate[t] - prev:.9f}", npos[t]])
            prev = ate[t]

    analysis = {"summary": summary, "ba_resid_by_phase": res_detail, "ba_resid_not_decreasing": res_bad,
                "recon": rec, "ba_gt_effect": gte, "kf_stats": {str(k): v for k, v in kst.items()},
                "epipolar_per_call": epi_c, "mf_thresh": mf_thr,
                "stage_sim3": {t: {"s": float(st[t]["s"]), "R": st[t]["R"].tolist(), "t": st[t]["t"].tolist(), "n": st[t]["n"]}
                               for t in st} | {"full": {"s": full["s"], "R": full["R"].tolist(), "t": full["t"].tolist(),
                                                        "n": full["n"]}},
                "wall_s": time.time() - t_start}
    with open(L.OUT / "analysis.json", "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=1)
    cache = {"full_fid": full["fid"], "full_err": full["err"], "full_aligned": full["aligned"], "full_ref": full["ref"],
             "gt_p": G.g.p, "gt_ts": G.g.ts,
             "kf_fid": kf, "kf_n_edges": kn, "kf_conf": kc, "kf_life_n_edges": kl_n, "kf_life_conf": kl_c,
             "bc_trans_m": d_tr_m, "bc_rot_deg": d_rot,
             "mf_fid": mf_fid, "mf_flow": mf_flow, "mf_acc": mf_acc,
             "hm": hm, "hm_rot": hm_rot, "hm_fids": hm_fids, "hm_calls": np.array([b["call"] for b in fe_ba]),
             "hm_phase_init": np.array([b["phase"] == "init" for b in fe_ba]),
             "hm_removed": np.array([int(f) in removed_fids for f in hm_fids]),
             "top_fid": np.array([x["fid"] for x in top]), "top_err": np.array([x["err_m"] for x in top])}
    for t in st:
        cache[f"st_{t}_fid"] = st[t]["fid"]
        cache[f"st_{t}_err"] = st[t]["err"]
        cache[f"st_{t}_aligned"] = st[t]["aligned"]
        cache[f"st_{t}_ref"] = st[t]["ref"]
    for k, v in epi_e.items():
        cache[f"epi_{k}"] = v
    np.savez_compressed(L.OUT / "cache.npz", **cache)
    print("verdict:", verdict, "wall_s %.1f" % (time.time() - t_start))


if __name__ == "__main__":
    main()
