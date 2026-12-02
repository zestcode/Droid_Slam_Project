"""T-007 figures (research/tickets/T-007/figures/) from results/T-007/{analysis.json, cache.npz} and the T-004 dump.

Read-only on results/T-004 and results/T-005. CPU only (matplotlib Agg). Figure text is English (no CJK fonts needed);
the Chinese explanations are in figures/index.html (written by scripts/T-007_index.py).
"""
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

_spec = importlib.util.spec_from_file_location("t007lib", Path(__file__).with_name("T-007_lib.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

PH_COL = {"init": "#9467bd", "frontend": "#1f77b4", "backend1": "#d62728", "backend2": "#ff7f0e", "filler": "#2ca02c"}
ST_COL = {"kf_init": "#7f7f7f", "frontend_end": "#1f77b4", "backend1_end": "#d62728", "backend2_end": "#ff7f0e",
          "full": "#2ca02c"}
DPI = 110
B3_CALLS = [0, 1192, 1929, 1947]


def save(fig, name):
    L.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(L.FIG / name, dpi=DPI)
    plt.close(fig)
    print("wrote", name)


def fig_b1(ba, bad_calls):
    rb = np.array([b["resid_w_before"] for b in ba])
    ra = np.array([b["resid_w_after"] for b in ba])
    ph = np.array([b["phase"] for b in ba])
    call = np.array([b["call"] for b in ba])
    # scatter
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for p in L.PHASES:
        m = ph == p
        ax.scatter(rb[m], ra[m], s=8 if p in ("frontend", "filler") else 30, alpha=0.6, c=PH_COL[p],
                   label=f"{p} (n={m.sum()}, decrease {np.mean(ra[m] < rb[m]):.4f})", edgecolors="none")
    lo, hi = min(rb.min(), ra.min()) * 0.8, max(rb.max(), ra.max()) * 1.2
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="after = before")
    mb = np.isin(call, bad_calls)
    ax.scatter(rb[mb], ra[mb], s=80, facecolors="none", edgecolors="k", lw=1.5,
               label=f"not decreasing: calls {', '.join(str(c) for c in call[mb])}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("resid_w_before [net px]")
    ax.set_ylabel("resid_w_after [net px]")
    ax.set_title(f"B1 weighted BA residual before vs after (all {len(ba)} BA calls)\n"
                 f"decrease fraction {np.mean(ra < rb):.4f}")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    save(fig, "B1_resid_scatter.png")
    # timeline
    fig, axs = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    ax = axs[0]
    ax.plot(call, rb, ".", ms=2.5, c="#bbbbbb", label="before")
    for p in L.PHASES:
        m = ph == p
        ax.plot(call[m], ra[m], ".", ms=2.5, c=PH_COL[p], label=f"after ({p})")
    ax.set_yscale("log")
    ax.set_ylabel("resid_w [net px]")
    ax.legend(fontsize=8, ncol=6, loc="upper right", markerscale=4)
    ax.grid(alpha=0.3, which="both")
    ax.set_title("B1 weighted BA residual before (grey) / after (colour by phase) vs BA call id")
    for p in L.PHASES:
        m = np.where(ph == p)[0]
        for a in axs:
            a.axvspan(call[m].min() - 0.5, call[m].max() + 0.5, color=PH_COL[p], alpha=0.06)
    ax = axs[1]
    ax.plot(call, ra / rb, ".", ms=2.5, c="k")
    ax.axhline(1.0, c="r", lw=1)
    ax.set_ylabel("after / before")
    ax.set_xlabel("BA call id (global, probe_spec 'call')")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    save(fig, "B1_resid_timeline.png")


def fid_edges(f):
    f = np.asarray(f, float)
    mid = (f[1:] + f[:-1]) / 2
    return np.concatenate([[f[0] - 1], mid, [f[-1] + 1]])


def fig_b2(C, A):
    hm = C["hm"]
    fids = C["hm_fids"]
    calls = C["hm_calls"]
    fig, ax = plt.subplots(figsize=(15, 9))
    v = hm[np.isfinite(hm) & (hm > 0)]
    norm = LogNorm(vmin=max(np.percentile(v, 0.5), 1e-7), vmax=v.max())
    y = np.arange(len(calls) + 1) - 0.5
    pm = ax.pcolormesh(fid_edges(fids), y, np.ma.masked_invalid(np.where(hm > 0, hm, np.nan)), norm=norm,
                       cmap="magma", rasterized=True, shading="flat")
    cb = fig.colorbar(pm, ax=ax, pad=0.01)
    cb.set_label("|translation of T_after T_before^-1| (frontend scale units, log)")
    n_init = int(C["hm_phase_init"].sum())
    ax.axhline(n_init - 0.5, c="c", lw=1)
    ax.text(fids[-1], n_init + 5, "  init above / frontend below", color="c", fontsize=8, va="top", ha="right")
    rm = C["hm_removed"]
    ax.scatter(fids[rm], np.full(rm.sum(), -8), marker="|", s=20, c="r", label="removed later (kf_remove)")
    ax.scatter(fids[~rm], np.full((~rm).sum(), -8), marker="|", s=20, c="g", label="kept (final keyframe)")
    ax.set_ylim(len(calls) - 0.5, -15)
    yt = np.linspace(0, len(calls) - 1, 9).astype(int)
    ax.set_yticks(yt)
    ax.set_yticklabels([str(calls[k]) for k in yt])
    ax.set_xlabel("keyframe fid")
    ax.set_ylabel("BA call id (gid fe: init + frontend)")
    ax.set_title(f"B2 per-call pose correction in the frontend (rows {len(calls)} BA calls, columns {len(fids)} keyframes "
                 f"incl. later removed; empty = not in BA window)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "B2_pose_correction_heatmap.png")
    # backend correction
    kf = C["kf_fid"]
    fig, axs = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True)
    s = A["summary"]
    axs[0].plot(kf, C["bc_trans_m"] * 100, ".-", ms=3, lw=0.8, c="#d62728")
    axs[0].set_ylabel("translation change [cm]")
    axs[0].set_title("B2 per-keyframe pose change frontend_end -> backend2_end (frontend_end Sim3-aligned onto "
                     "backend2_end; metres via backend2_end->GT scale)\n"
                     f"median {s['backend_corr_trans_m_median'] * 100:.2f} cm, max {s['backend_corr_trans_m_max'] * 100:.2f} cm; "
                     f"rotation median {s['backend_corr_rot_deg_median']:.3f} deg, max {s['backend_corr_rot_deg_max']:.3f} deg",
                     fontsize=10)
    axs[1].plot(kf, C["bc_rot_deg"], ".-", ms=3, lw=0.8, c="#1f77b4")
    axs[1].set_ylabel("rotation change [deg]")
    axs[1].set_xlabel("keyframe fid")
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "B2_backend_correction.png")


def fig_b3(ba_by_call):
    for c in B3_CALLS:
        p = L.PROBE / "dense" / f"ba_{c:06d}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        fids = z["kf_window"].astype(int)
        have_img = [k for k, f in enumerate(fids) if (L.PROBE / "dense" / f"feat_{f:06d}.npz").exists()]
        if len(fids) <= 4:
            pick = list(range(len(fids)))
        else:
            pick = list(have_img[:2]) if len(fids) < 20 else list(have_img[::max(1, len(have_img) // 3)][:3])
            for k in np.linspace(0, len(fids) - 1, 4).astype(int):
                if len(pick) >= 4:
                    break
                if k not in pick:
                    pick.append(int(k))
            pick = sorted(pick)[:4]
        b = ba_by_call[c]
        use_img = any((L.PROBE / "dense" / f"feat_{fids[k]:06d}.npz").exists() for k in pick)
        o = 1 if use_img else 0
        fig, axs = plt.subplots(len(pick), 3 + o, figsize=(4 * (3 + o), 2.6 * len(pick) + 0.8), squeeze=False)
        for r, k in enumerate(pick):
            f = fids[k]
            d0, d1 = z["disp_before"][k].astype(float), z["disp_after"][k].astype(float)
            rel = np.abs(d1 - d0) / np.maximum(np.abs(d0), 1e-9)
            fp = L.PROBE / "dense" / f"feat_{f:06d}.npz"
            if use_img:
                if fp.exists():
                    img = np.load(fp)["image"][::-1].transpose(1, 2, 0)  # BGR -> RGB
                    axs[r, 0].imshow(img)
                else:
                    axs[r, 0].text(0.5, 0.5, "no image in dump\n(feat only for kf index % 10 == 0)", ha="center",
                                   va="center", fontsize=8, transform=axs[r, 0].transAxes)
            axs[r, 0].set_ylabel(f"fid {f}")
            vmin, vmax = np.percentile(np.concatenate([d0.ravel(), d1.ravel()]), [1, 99])
            im = axs[r, o].imshow(d0, cmap="viridis", vmin=vmin, vmax=vmax)
            axs[r, o + 1].imshow(d1, cmap="viridis", vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=axs[r, o:o + 2], fraction=0.02, pad=0.01).set_label("inverse depth")
            vr = max(np.percentile(rel, 99), 1e-6)
            im2 = axs[r, o + 2].imshow(rel, cmap="inferno", vmin=0, vmax=vr)
            fig.colorbar(im2, ax=axs[r, o + 2], fraction=0.04, pad=0.01).set_label("|d_after-d_before|/d_before")
            axs[r, o + 2].set_xlabel(f"median {np.median(rel):.4f}", fontsize=8)
            for a in axs[r]:
                a.set_xticks([])
                a.set_yticks([])
        heads = (["image (320x512)"] if use_img else []) + ["disp before BA (40x64)", "disp after BA", "relative change"]
        for a, t in zip(axs[0], heads):
            a.set_title(t, fontsize=10)
        fig.suptitle(f"B3 call {c} ({b['phase']}, step {b['step']}, iter {b['iter']}, window {len(fids)} keyframes "
                     f"{fids.min()}..{fids.max()}); ddisp_rel_p50 (ba.jsonl) = {b['ddisp_rel_p50']:.4f}", fontsize=11)
        save(fig, f"B3_disp_change_call{c:06d}.png")


def fig_b4(C, A):
    s = A["summary"]
    gp = C["gt_p"]
    ate = {t: s[f"ate_{t}_m"] for t in L.STAGES}
    for t in L.STAGES:
        if t == "full":
            al, err, n = C["full_aligned"], C["full_err"], len(C["full_err"])
        else:
            al, err, n = C[f"st_{t}_aligned"], C[f"st_{t}_err"], len(C[f"st_{t}_err"])
        fig, ax = plt.subplots(figsize=(8.5, 7.5))
        ax.plot(gp[:, 0], gp[:, 1], "-", c="#999999", lw=1.2, label="GT (cam0 centre)")
        ax.plot(al[:, 0], al[:, 1], "-", c=ST_COL[t], lw=0.6, alpha=0.6)
        sc = ax.scatter(al[:, 0], al[:, 1], c=err * 100, s=6 if t == "full" else 14, cmap="jet",
                        vmin=0, vmax=max(np.percentile(err * 100, 99), 1e-3), zorder=3)
        fig.colorbar(sc, ax=ax, fraction=0.04).set_label("per-pose error after Sim3 [cm]")
        ax.set_aspect("equal")
        ax.set_xlabel("x [m] (GT world)")
        ax.set_ylabel("y [m] (GT world)")
        ax.set_title(f"B4 stage {t}: top view, Sim3-aligned to GT\nATE {ate[t]:.4f} m over {n} poses"
                     + (" (evo, = ate.json)" if t == "full" else " (keyframes, Umeyama)"))
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        save(fig, f"B4_stage_traj_{t}.png")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(L.STAGES))
    bars = ax.bar(x, [ate[t] for t in L.STAGES], color=[ST_COL[t] for t in L.STAGES])
    for b_, t in zip(bars, L.STAGES):
        ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height(), f"{ate[t]:.4f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(L.PAPER_REF["full_m"], c="k", ls="--", lw=1, label=f"paper V101 full SLAM {L.PAPER_REF['full_m']} m")
    ax.axhline(L.PAPER_REF["odometry_m"], c="m", ls=":", lw=1.5,
               label=f"paper V101 frontend only (odometry) {L.PAPER_REF['odometry_m']} m")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n(n={s['n_poses'][t]})" for t in L.STAGES])
    ax.set_ylabel("ATE RMSE [m] (Sim3)")
    ax.set_title("B4 ATE per stage (keyframe stages: Umeyama Sim3, exact ns; full: evo APE)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save(fig, "B4_stage_ate.png")


def fig_b5_budget(A):
    s = A["summary"]
    ate = [s[f"ate_{t}_m"] for t in L.STAGES]
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(L.STAGES))
    ax.bar(0, ate[0], color=ST_COL["kf_init"], width=0.6)
    ax.text(0, ate[0], f"{ate[0]:.4f}", ha="center", va="bottom", fontsize=9)
    for k in range(1, len(L.STAGES)):
        d = ate[k] - ate[k - 1]
        ax.bar(k, d, bottom=ate[k - 1], color="#2ca02c" if d < 0 else "#d62728", width=0.6,
               edgecolor="k", lw=0.5)
        ax.plot([k - 1 + 0.3, k - 0.3], [ate[k - 1], ate[k - 1]], "k:", lw=0.8)
        ax.text(k, max(ate[k], ate[k - 1]), f"{d:+.4f}\n-> {ate[k]:.4f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(L.PAPER_REF["full_m"], c="k", ls="--", lw=1, label=f"paper full SLAM {L.PAPER_REF['full_m']} m")
    ax.axhline(L.PAPER_REF["odometry_m"], c="m", ls=":", lw=1.5, label=f"paper frontend only {L.PAPER_REF['odometry_m']} m")
    ax.set_xticks(x)
    ax.set_xticklabels(["kf_init\n(motion-model prior)", "frontend_end\n(frontend BA)", "backend1_end\n(global BA, 7 it)",
                        "backend2_end\n(global BA, 12 it)", "full\n(filler, all frames)"])
    ax.set_ylabel("ATE RMSE [m]")
    ax.set_ylim(0, ate[0] * 1.15)
    ax.set_title("B5 error budget (waterfall): green = stage reduces ATE, red = stage increases ATE\n"
                 f"backend_reduction_frac = {s['backend_reduction_frac']:.4f}, filler_delta_m = {s['filler_delta_m']:+.5f}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save(fig, "B5_error_budget.png")


def fig_b5_timeline(C, A):
    s = A["summary"]
    top = C["top_fid"]
    fig, axs = plt.subplots(5, 1, figsize=(16, 15), sharex=True,
                            gridspec_kw={"height_ratios": [2.2, 1.2, 1.2, 1.2, 1.2]})
    # row 1: errors
    ax = axs[0]
    ax.plot(C["full_fid"], C["full_err"] * 100, "-", c=ST_COL["full"], lw=1, label=f"full (all frames), ATE {s['ate_full_m']:.4f} m")
    for t in ["kf_init", "frontend_end", "backend1_end", "backend2_end"]:
        ax.plot(C[f"st_{t}_fid"], C[f"st_{t}_err"] * 100, ".-" if t != "kf_init" else ".", ms=3, lw=0.6,
                c=ST_COL[t], alpha=0.85, label=f"{t} keyframes, ATE {s[f'ate_{t}_m']:.4f} m")
    ax.scatter(top, C["top_err"] * 100, marker="v", s=40, c="k", zorder=5, label="top-10 error frames (full)")
    ax.set_yscale("log")
    ax.set_ylabel("error after Sim3 [cm]")
    ax.legend(fontsize=7.5, ncol=3, loc="upper left")
    ax.set_title("B5 error timeline (x = fid). Each stage is Sim3-aligned to GT on its own.")
    # row 2: motion filter
    ax = axs[1]
    acc = C["mf_acc"]
    ax.plot(C["mf_fid"][~acc], C["mf_flow"][~acc], ".", ms=2, c="#aaaaaa", label="rejected")
    ax.plot(C["mf_fid"][acc], C["mf_flow"][acc], ".", ms=3, c="#1f77b4", label="accepted (kf_add)")
    ax.axhline(A["mf_thresh"], c="r", lw=1, label=f"thresh {A['mf_thresh']}")
    kf = C["kf_fid"]
    ax.plot(kf, np.full(len(kf), 0.02), "|", c="g", ms=8, label="final keyframes")
    ax.set_yscale("log")
    ax.set_ylabel("motion filter\nflow_mean [net px]")
    ax.legend(fontsize=7.5, ncol=4, loc="upper left")
    # row 3: edges / confidence
    ax = axs[2]
    ax.plot(kf, C["kf_life_n_edges"], "-", c="#bbbbbb", lw=1, label="median #active edges over the keyframe's fe life")
    ax.plot(kf, C["kf_n_edges"], "o", ms=3, c="#1f77b4", label="#active edges at its last fe BA (few_edges input)")
    ax.axhline(s["kf_n_edges_p10"], c="#1f77b4", ls=":", lw=1)
    ax.set_ylabel("#active edges")
    ax2 = ax.twinx()
    ax2.plot(kf, C["kf_life_conf"], "-", c="#f5b041", lw=1, label="median weight_mean over life")
    ax2.plot(kf, C["kf_conf"], "s", ms=3, c="#d35400", label="mean weight_mean at last fe BA (low_confidence input)")
    ax2.axhline(s["kf_conf_p10"], c="#d35400", ls=":", lw=1)
    ax2.set_ylabel("confidence")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=2, loc="upper left")
    # row 4: BA GT effect
    ax = axs[3]
    for r in A["ba_gt_effect"]:
        if r["ratio"] is None:
            continue
        col = PH_COL[r["phase"]]
        ax.plot([r["fid_min"], r["fid_max"]], [r["ratio"], r["ratio"]], "-", c=col, lw=1.5 if r["phase"] != "frontend" else 1,
                alpha=0.8)
        ax.plot((r["fid_min"] + r["fid_max"]) / 2, r["ratio"], "o", ms=3 if r["phase"] == "frontend" else 6, c=col,
                mec="k" if r["ba_gt_worse"] else col)
    ax.axhline(L.GT_WORSE_RATIO, c="r", ls="--", lw=1, label="ba_gt_worse threshold (x1.05)")
    ax.axhline(1.0, c="k", lw=0.6)
    for p in ["init", "frontend", "backend1", "backend2"]:
        ax.plot([], [], "-o", c=PH_COL[p], label=p)
    ax.set_yscale("log")
    ax.set_ylabel("rot RPE after / before\n(adjacent kf pairs)")
    ax.legend(fontsize=7.5, ncol=6, loc="lower left")
    ax.set_title(f"BA GT effect on the {s['ba_gt_n_calls']} BA calls with full before/after poses in dense/ "
                 f"(segment = BA window fid range); ba_gt_worse_frac = {s['ba_gt_worse_frac']:.3f}", fontsize=9)
    # row 5: epipolar samples (T-005)
    ax = axs[4]
    ph = C["epi_phase"]
    m = np.isin(ph, ["init", "frontend"])
    xm = (C["epi_fid_i"][m] + C["epi_fid_j"][m]) / 2
    ax.plot(xm, C["epi_wmed"][m], ".", ms=2, c="#555555", alpha=0.4, label="per edge (init/frontend), weighted median")
    for r in A["epipolar_per_call"]:
        if r["phase"] in ("init", "frontend"):
            ax.plot([r["fid_min"], r["fid_max"]], [r["wmed"], r["wmed"]], "-", c=PH_COL[r["phase"]], lw=1.5)
    ax.plot([], [], "-", c=PH_COL["frontend"], lw=1.5, label="per sampled call (edge fid range)")
    ax.set_yscale("log")
    ax.set_ylabel("T-005 epipolar dist\n[net px]")
    ax.set_xlabel("fid (image index)")
    ax.legend(fontsize=7.5, loc="upper left")
    for a in axs:
        a.grid(alpha=0.3, which="both")
        a.axvspan(top.min() - 3, top.max() + 3, color="k", alpha=0.08)
    axs[-1].set_xlim(0, 2912)
    fig.tight_layout()
    save(fig, "B5_error_timeline.png")


def main():
    A = json.load(open(L.OUT / "analysis.json", encoding="utf-8"))
    C = dict(np.load(L.OUT / "cache.npz"))
    ba = L.read_jsonl(L.PROBE / "ba.jsonl")
    ba_by_call = {b["call"]: b for b in ba}
    fig_b1(ba, [r["call"] for r in A["ba_resid_not_decreasing"]])
    fig_b2(C, A)
    fig_b3(ba_by_call)
    fig_b4(C, A)
    fig_b5_budget(A)
    fig_b5_timeline(C, A)


if __name__ == "__main__":
    main()
