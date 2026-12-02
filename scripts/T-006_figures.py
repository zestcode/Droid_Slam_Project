"""T-006 static figures from the T-004 probe_r0 dump (CPU only).

G1_graph_<tag>.png (7) + G1_graph_anim.gif, G2_adjacency_<tag>.png, G2_edge_lifetime.png, G3_keyframe_timeline.png,
G5_graph_stats.png -> research/tickets/T-006/figures/.
Usage: python scripts/T-006_figures.py [--only g1,gif,g2,life,g3,g5] [--gif-every 4]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t006lib", HERE / "T-006_lib.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

AGE_CMAP = plt.get_cmap("viridis")
W_CMAP = plt.get_cmap("viridis")
NEW_C = "#e31a1c"
INAC_C = "#8c8c8c"
WIN_C = "#1f78b4"
W_REF = 0.8                      # weight_mean that maps to the thickest line / top of the colour scale
REASON_C = {"age": "#1f77b4", "max_factors": "#ff7f0e", "kf_removed": "#d62728", "bad": "#9467bd",
            "init_warmup": "#2ca02c", "alive_at_end": "#000000"}
FATE_C = {"rejected": "#b0b0b0", "kf_removed": "#d62728", "kf_kept": "#2ca02c"}


def lw_of(w, scale=1.0):
    return scale * (0.35 + 2.4 * min(max(float(w), 0.0) / W_REF, 1.0))


def arcs(edges, n=36):
    th = np.linspace(0.0, np.pi, n)
    segs = []
    for i, j in edges:
        c, rx = 0.5 * (i + j), 0.5 * abs(j - i)
        s = 1.0 if i < j else -1.0
        segs.append(np.column_stack([c - np.cos(th) * rx, s * rx * np.sin(th)]))
    return segs


class Fig:
    def __init__(self):
        self.d = L.Dump()
        self.fid_max = max(e["fid"] for e in self.d.events if e["type"] == "frame_in")
        self.age_max = max(max(r["age"]) if r["age"] else 0 for r in self.d.rows if r["gid"] == "fe")
        self.age_norm = Normalize(0, self.age_max)
        L.FIG.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------------------------------ G1 arc diagrams
    def zoom_range(self, r, pad=0.05, min_w=60):
        xs = [f for e in r["active"] for f in e] + [f for e in r["inactive_used"] for f in e] + list(self.d.window_fids(r))
        lo, hi = min(xs), max(xs)
        w = max(hi - lo, min_w)
        return lo - pad * w, hi + pad * w

    def draw(self, ax, k, xlim, dense=False, label_nodes=False, node_s=10):
        d = self.d
        r, info = d.rows[k], d.row_info[k]
        act, age, wm, new = r["active"], r["age"], r["weight_mean"], info["new"]
        inact = r["inactive_used"]
        w0, w1 = d.window_fids(r)
        ax.axvspan(w0, w1, color=WIN_C, alpha=0.13, lw=0, zorder=0)
        a_sc, l_sc = (0.30, 0.55) if dense else (0.9, 1.0)
        if inact:
            ax.add_collection(LineCollection(arcs(inact), colors=INAC_C, linewidths=0.7, alpha=0.75 if not dense else 0.3,
                                             zorder=1))
        old = [m for m in range(len(act)) if not new[m]]
        nw = [m for m in range(len(act)) if new[m]]
        if old:
            ax.add_collection(LineCollection(arcs([act[m] for m in old]),
                                             colors=AGE_CMAP(self.age_norm(np.array([age[m] for m in old]))),
                                             linewidths=[lw_of(wm[m], l_sc) for m in old], alpha=a_sc, zorder=2))
        if nw:
            ax.add_collection(LineCollection(arcs([act[m] for m in nw]), colors=NEW_C,
                                             linewidths=[lw_of(wm[m], l_sc) for m in nw], alpha=a_sc, zorder=3))
        kf = np.asarray(r["kf"])
        inwin = (kf >= w0) & (kf <= w1)
        ax.scatter(kf[~inwin], np.zeros((~inwin).sum()), s=node_s, c="k", zorder=4, lw=0)
        ax.scatter(kf[inwin], np.zeros(inwin.sum()), s=node_s * 1.6, c=WIN_C, zorder=5, lw=0.4, edgecolors="k")
        ex = [e for e in act + inact if xlim[0] <= min(e) and max(e) <= xlim[1]]
        rmax = max([0.5 * abs(i - j) for i, j in ex] + [1.0])
        ax.set_xlim(*xlim)
        ax.set_ylim(-1.12 * rmax, 1.12 * rmax)
        ax.axhline(0, color="k", lw=0.4, zorder=0)
        ax.set_yticks([])
        ax.text(0.003, 0.97, "i<j", transform=ax.transAxes, fontsize=7, va="top", color="0.35")
        ax.text(0.003, 0.03, "i>j", transform=ax.transAxes, fontsize=7, va="bottom", color="0.35")
        if label_nodes:
            vis = [f for f in kf if xlim[0] <= f <= xlim[1]]
            if len(vis) <= 48:
                ax.set_xticks(vis)
                ax.set_xticklabels([str(f) for f in vis], rotation=90, fontsize=6.5)
        return r

    def legend_handles(self):
        return [Line2D([0], [0], color=NEW_C, lw=2, label="new in this unit (same step / whole graph build)"),
                Line2D([0], [0], color=INAC_C, lw=1.5, label="inactive edge used in this BA"),
                Patch(color=WIN_C, alpha=0.25, label="BA window [t0, t1) (blue nodes)"),
                Line2D([0], [0], color="0.3", lw=0.5, label="line width ~ weight_mean")]

    def title(self, tag, k):
        r, info = self.d.rows[k], self.d.row_info[k]
        w0, w1 = self.d.window_fids(r)
        return (f"{tag}: call {r['call']} | gid {r['gid']} ({r['phase']}) step {r['step']} iter {r['iter']} | "
                f"active {len(r['active'])} (new {sum(info['new'])}) | inactive used {len(r['inactive_used'])} | "
                f"kf {len(r['kf'])} | window [t0,t1)=[{r['t0']},{r['t1']}) = fid {w0}..{w1}")

    def g1(self):
        d = self.d
        for tag in L.TAGS:
            k = d.tag_row[tag]
            r = d.rows[k]
            dense = r["gid"] in ("be1", "be2")
            full = (-30, self.fid_max + 30)
            if dense:
                fig, ax = plt.subplots(1, 1, figsize=(15, 7.5))
                axes = [ax]
                self.draw(ax, k, full, dense=True, node_s=8)
                ax.set_xlabel("keyframe fid (input image index = time)")
            else:
                fig, axes = plt.subplots(2, 1, figsize=(15, 8.5), gridspec_kw=dict(height_ratios=[1, 2.2]))
                self.draw(axes[0], k, full, node_s=6)
                axes[0].set_title("overview: whole sequence", fontsize=9, loc="left")
                z = self.zoom_range(r)
                self.draw(axes[1], k, z, label_nodes=True, node_s=16)
                axes[1].set_title(f"zoom: fid {z[0]:.0f} .. {z[1]:.0f}", fontsize=9, loc="left")
                axes[1].set_xlabel("keyframe fid (input image index = time)")
                axes[0].axvspan(z[0], z[1], facecolor="none", edgecolor="0.4", ls="--", lw=0.8)
            sm = plt.cm.ScalarMappable(cmap=AGE_CMAP, norm=self.age_norm)
            fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.01, label="edge age (BA calls since added)")
            axes[0].legend(handles=self.legend_handles(), loc="upper left", fontsize=7.5, framealpha=0.85)
            if dense:
                sp = d.spans(r)
                axes[0].text(0.99, 0.97, f"edges with kf-index span > {L.LONG_RANGE_SPAN}: {(sp > L.LONG_RANGE_SPAN).sum()} "
                             f"of {len(sp)}; all edges were built at backend start, so all are 'new' (red)",
                             transform=axes[0].transAxes, ha="right", va="top", fontsize=8,
                             bbox=dict(fc="white", ec="0.7", alpha=0.85))
            fig.suptitle(self.title(tag, k), fontsize=9.5)
            fig.savefig(L.FIG / f"G1_graph_{tag}.png", dpi=110)
            plt.close(fig)
            print("wrote", f"G1_graph_{tag}.png")

    def gif(self, every=4):
        d = self.d
        steps = sorted(d.fe_last_row_of_step)
        sel = steps[::every]
        if sel[-1] != steps[-1]:
            sel.append(steps[-1])
        fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), dpi=72, gridspec_kw=dict(height_ratios=[1, 2.2]))
        sm = plt.cm.ScalarMappable(cmap=AGE_CMAP, norm=self.age_norm)
        fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.01, label="edge age")
        frames = []
        full = (-30, self.fid_max + 30)
        for s in sel:
            k = d.fe_last_row_of_step[s]
            r = d.rows[k]
            for ax in axes:
                ax.cla()
            self.draw(axes[0], k, full, node_s=4)
            z = self.zoom_range(r, min_w=150)
            self.draw(axes[1], k, z, node_s=12)
            axes[0].axvspan(z[0], z[1], facecolor="none", edgecolor="0.4", ls="--", lw=0.8)
            axes[1].set_xlabel("keyframe fid")
            w0, w1 = d.window_fids(r)
            fig.suptitle(f"frontend step {s}/{steps[-1]} (call {r['call']}): active {len(r['active'])} "
                         f"(red = new {sum(d.row_info[k]['new'])}), inactive used {len(r['inactive_used'])}, "
                         f"window fid {w0}..{w1}, kf {len(r['kf'])}", fontsize=9)
            fig.canvas.draw()
            a = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            frames.append(Image.fromarray(a).convert("P", palette=Image.Palette.ADAPTIVE, colors=64))
        plt.close(fig)
        out = L.FIG / "G1_graph_anim.gif"
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=140, loop=0, optimize=True)
        print("wrote", out.name, len(frames), "frames", f"{out.stat().st_size / 2**20:.1f} MB")

    # ------------------------------------------------------------------------------------------ G2 adjacency
    def adj_panel(self, ax, r, a=0, b=None, tick_n=14):
        kf = r["kf"]
        n = len(kf)
        b = n if b is None else b
        pos = {f: q for q, f in enumerate(kf)}
        M = np.full((n, n), np.nan)
        I = np.full((n, n), np.nan)
        for (i, j), w in zip(r["active"], r["weight_mean"]):
            M[pos[i], pos[j]] = w
        for i, j in r["inactive_used"]:
            I[pos[i], pos[j]] = 1.0
        ext = (a - 0.5, b - 0.5, b - 0.5, a - 0.5)
        ax.imshow(I[a:b, a:b], cmap=ListedColormap(["#c8c8c8"]), interpolation="nearest", extent=ext)
        im = ax.imshow(M[a:b, a:b], cmap=W_CMAP, vmin=0, vmax=W_REF, interpolation="nearest", extent=ext)
        step = max(1, (b - a) // tick_n)
        t = list(range(a, b, step))
        ax.set_xticks(t)
        ax.set_xticklabels([f"{kf[q]}" for q in t], rotation=90, fontsize=7)
        ax.set_yticks(t)
        ax.set_yticklabels([f"{kf[q]}" for q in t], fontsize=7)
        ax.set_xlabel("j (target keyframe; tick = fid, cell = kf index)")
        ax.set_ylabel("i (source keyframe)")
        ax.set_facecolor("white")
        return im

    def g2(self):
        d = self.d
        for tag in ["init", "fe50", "frontend_end", "be1", "be2"]:
            k = d.tag_row[tag]
            r = d.rows[k]
            dense = r["gid"] in ("be1", "be2")
            fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
            im = self.adj_panel(axes[0], r)
            axes[0].set_title(f"all {len(r['kf'])} keyframes in the buffer", fontsize=9)
            if dense:
                sp = d.spans(r)
                axes[1].hist(sp, bins=np.arange(0, sp.max() + 6, 5), color="0.35")
                axes[1].axvline(L.LONG_RANGE_SPAN + 0.5, color=NEW_C, ls="--",
                                label=f"span > {L.LONG_RANGE_SPAN}: {(sp > L.LONG_RANGE_SPAN).sum()} of {len(sp)} edges")
                axes[1].set_yscale("log")
                axes[1].set_xlabel("edge span |kf index(i) - kf index(j)|")
                axes[1].set_ylabel("edges")
                axes[1].legend(fontsize=8)
                axes[1].set_title("edge span distribution", fontsize=9)
            else:
                pos = {f: q for q, f in enumerate(r["kf"])}
                ps = [pos[f] for e in r["active"] + r["inactive_used"] for f in e]
                a, b = max(min(ps) - 1, 0), min(max(ps) + 2, len(r["kf"]))
                self.adj_panel(axes[1], r, a, b, tick_n=40)
                axes[1].set_title(f"zoom: kf index {a}..{b - 1} (all edges)", fontsize=9)
            cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
            cb.set_label("weight_mean of the active edge (grey cell = inactive edge used in BA)")
            fig.suptitle(f"G2 adjacency, {self.title(tag, k)}", fontsize=9)
            fig.savefig(L.FIG / f"G2_adjacency_{tag}.png", dpi=120)
            plt.close(fig)
            print("wrote", f"G2_adjacency_{tag}.png")

    # ------------------------------------------------------------------------------------------ G2 edge lifetime
    def life(self):
        d = self.d
        inst = sorted(d.fe_edges, key=lambda x: (x["add_x"], x["edge"]))
        end_row = d.rows[d.tag_row["frontend_end"]]
        end_x = d.xcoord(end_row["ev"] + 1, d.tag_steps["frontend_end"])
        fig = plt.figure(figsize=(15, 10))
        gs = fig.add_gridspec(2, 2, width_ratios=[2.6, 1], height_ratios=[1.25, 1], hspace=0.32, wspace=0.18)
        ax = fig.add_subplot(gs[0, 0])
        axz = fig.add_subplot(gs[1, 0])
        segs, cols = [], []
        for y, x in enumerate(inst):
            x1 = x["rm_x"] if x["rm_x"] is not None else end_x
            x1 = max(x1, x["add_x"] + 0.25)       # keep zero-length bars visible
            segs.append([(x["add_x"], y), (x1, y)])
            cols.append(REASON_C[x["reason"]])
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.8))
        ax.set_xlim(-1.5, end_x + 2)
        ax.set_ylim(-20, len(inst) + 20)
        ax.set_xlabel("frontend step (fraction = position among the BA calls of that step; init = -1)")
        ax.set_ylabel("frontend-graph edge (sorted by time added)")
        cnt = {rs: sum(x["reason"] == rs for x in inst) for rs in REASON_C}
        ax.legend(handles=[Line2D([0], [0], color=REASON_C[rs], lw=3, label=f"{rs}: {cnt[rs]}") for rs in REASON_C],
                  title="end of edge (removal reason)", loc="upper left", fontsize=8)
        ax.set_title(f"all {len(inst)} edges of gid fe: bar from the step it was added to the step it was removed",
                     fontsize=9)
        z0, z1 = 250, 258                        # zoom: edges added in frontend steps [250, 258)
        ys = [y for y, x in enumerate(inst) if z0 <= x["add_x"] < z1]
        axz.add_collection(LineCollection([segs[y] for y in ys], colors=[cols[y] for y in ys], linewidths=1.5))
        for y in ys:
            e = inst[y]["edge"]
            axz.text(segs[y][1][0] + 0.05, y, f"{e[0]}>{e[1]}", fontsize=5.5, va="center", color="0.3")
        axz.set_xlim(z0 - 0.5, z1 + 8)
        axz.set_ylim(min(ys) - 2, max(ys) + 2)
        axz.set_xticks(range(z0, z1 + 8))
        axz.tick_params(axis="x", labelsize=7)
        axz.grid(axis="x", color="0.85", lw=0.5)
        axz.set_xlabel("frontend step")
        axz.set_ylabel("edge (sorted by time added)")
        axz.set_title(f"zoom: the {len(ys)} edges added in steps {z0}..{z1 - 1} (label = fid_i>fid_j)", fontsize=9)
        ax.axvspan(z0, z1, color="0.5", alpha=0.25, lw=0)
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 1])
        for rs in REASON_C:
            xs = [x for x in inst if x["reason"] == rs]
            if not xs:
                continue
            lt = [((x["rm_x"] if x["rm_x"] is not None else end_x) - x["add_x"]) for x in xs]
            ax2.hist(lt, bins=np.arange(0, 9, 0.25), histtype="step", color=REASON_C[rs], lw=1.4, label=rs)
            ax3.hist([x["n_ba"] for x in xs], bins=np.arange(0, 28, 1), histtype="step", color=REASON_C[rs], lw=1.4)
        ax2.set_yscale("log")
        ax2.set_xlabel("lifetime [frontend steps]")
        ax2.set_ylabel("edges")
        ax2.legend(fontsize=7)
        ax3.set_yscale("log")
        ax3.set_xlabel("lifetime [BA calls the edge was active in]")
        ax3.set_ylabel("edges")
        ax3.axvline(20.5, color="0.3", ls=":", lw=1)
        ax3.text(20.7, ax3.get_ylim()[1] * 0.5, "max_age = 20", fontsize=7, color="0.3")
        fig.suptitle("G2 edge lifetime (frontend graph, V1_01_easy probe_r0)", fontsize=10)
        fig.savefig(L.FIG / "G2_edge_lifetime.png", dpi=110)
        plt.close(fig)
        print("wrote G2_edge_lifetime.png")

    # ------------------------------------------------------------------------------------------ G3 keyframe timeline
    def g3(self):
        fr = self.d.frames
        fig, axes = plt.subplots(3, 1, figsize=(15, 8.8), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.6, 1.6]))
        lanes = {"rejected": 0, "kf_removed": 1, "kf_kept": 2}
        labels = {"rejected": "rejected by motion filter", "kf_removed": "keyframe, later removed", "kf_kept": "keyframe, kept"}
        cnt = {f: sum(x["fate"] == f for x in fr) for f in lanes}
        for f, y in lanes.items():
            xs = [x["fid"] for x in fr if x["fate"] == f]
            axes[0].vlines(xs, y - 0.4, y + 0.4, color=FATE_C[f], lw=0.6)
        axes[0].set_yticks(list(lanes.values()))
        axes[0].set_yticklabels([f"{labels[f]} ({cnt[f]})" for f in lanes], fontsize=8)
        axes[0].set_ylim(-0.6, 2.6)
        axes[0].set_title(f"fate of each of the {len(fr)} input frames (tracking stride 2)", fontsize=9, loc="left")
        for f in lanes:
            xs = [(x["fid"], x["flow_mean"]) for x in fr if x["fate"] == f and x["flow_mean"] is not None]
            if xs:
                a = np.array(xs)
                axes[1].scatter(a[:, 0], a[:, 1], s=5 if f == "rejected" else 9, c=FATE_C[f], label=labels[f], lw=0)
        th = fr[0]["thresh"]
        axes[1].axhline(th, color="k", ls="--", lw=0.9, label=f"filter_thresh = {th}")
        axes[1].set_yscale("log")
        axes[1].set_ylabel("motion filter flow_mean [net px]")
        axes[1].legend(fontsize=7.5, loc="upper right", markerscale=2)
        rm = [x for x in fr if x["dist"] is not None]
        a = np.array([(x["fid"], x["dist"]) for x in rm])
        axes[2].scatter(a[:, 0], a[:, 1], s=12, c=FATE_C["kf_removed"], marker="x", lw=0.8,
                        label=f"removed keyframe: dist at removal ({len(rm)})")
        thr = rm[0]["rm_thresh"]
        axes[2].axhline(thr, color="k", ls="--", lw=0.9, label=f"2 * keyframe_thresh = {thr} (remove if dist < it)")
        kept = [x["fid"] for x in fr if x["fate"] == "kf_kept"]
        axes[2].vlines(kept, 0, 0.35, color=FATE_C["kf_kept"], lw=0.6, label="kept keyframes (tick)")
        axes[2].set_ylim(0, thr * 1.12)
        axes[2].set_ylabel("video.distance at removal check")
        axes[2].set_xlabel("fid (input image index)")
        axes[2].legend(fontsize=7.5, loc="lower right")
        fig.suptitle(f"G3 keyframe timeline: {len(fr)} frames in, {cnt['kf_kept'] + cnt['kf_removed']} accepted, "
                     f"{cnt['kf_removed']} removed, {cnt['kf_kept']} keyframes at frontend end", fontsize=10)
        fig.tight_layout()
        fig.savefig(L.FIG / "G3_keyframe_timeline.png", dpi=110)
        plt.close(fig)
        print("wrote G3_keyframe_timeline.png")

    # ------------------------------------------------------------------------------------------ G5 graph stats
    def g5(self):
        d = self.d
        xs, na, ni, ns, win, smean, smax, amax, nkf = [], [], [], [], [], [], [], [], []
        for k, r in enumerate(d.rows):
            if r["gid"] != "fe":
                continue
            s = -1 if r["phase"] == "init" else r["step"]
            xs.append(d.xcoord(r["ev"], s))
            na.append(len(r["active"]))
            ni.append(len(r["inactive_used"]))
            ns.append(d.row_info[k]["n_inac_store"])
            win.append(r["t1"] - r["t0"])
            sp = d.spans(r)
            smean.append(sp.mean())
            smax.append(sp.max())
            amax.append(max(r["age"]) if r["age"] else 0)
            nkf.append(len({f for e in r["active"] for f in e}))
        xs = np.array(xs)
        fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True)
        axes[0].plot(xs, na, lw=0.7, color="#1f77b4", label="active edges")
        axes[0].plot(xs, ni, lw=0.7, color=INAC_C, label="inactive edges used in BA")
        axes[0].axhline(48, color="#ff7f0e", lw=0.8, ls="--", label="max_factors = 48")
        axes[0].set_ylabel("edges")
        axes[0].set_ylim(0, max(max(na), max(ni)) * 1.35)
        tw = axes[0].twinx()
        tw.plot(xs, [v if v is not None else np.nan for v in ns], lw=0.9, color="#7f7f7f", ls=":")
        tw.set_ylabel("inactive store size (right axis)", fontsize=8, color="#555555")
        tw.tick_params(axis="y", labelsize=7, colors="#555555")
        h = axes[0].get_legend_handles_labels()[0] + [Line2D([0], [0], color="#7f7f7f", ls=":", lw=1.0)]
        lab = axes[0].get_legend_handles_labels()[1] + ["inactive store, right axis (reconstructed: edge_rm store=True "
                                                         "minus edges of removed keyframes)"]
        axes[0].legend(h, lab, fontsize=7.5, loc="upper left", ncol=2)
        axes[1].plot(xs, win, lw=0.7, color=WIN_C, label="BA window size t1 - t0 [keyframes]")
        axes[1].plot(xs, nkf, lw=0.7, color="#2ca02c", label="keyframes touched by active edges")
        axes[1].set_ylabel("keyframes")
        axes[1].legend(fontsize=7.5, loc="upper right")
        axes[2].plot(xs, smean, lw=0.7, color="#9467bd", label="mean span (active edges)")
        axes[2].plot(xs, smax, lw=0.7, color="#d62728", label="max span (active edges)")
        axes[2].set_ylabel("|kf index(i) - kf index(j)|")
        axes[2].legend(fontsize=7.5, loc="upper right")
        axes[3].plot(xs, amax, lw=0.7, color="#8c564b", label="max edge age in the BA call")
        axes[3].axhline(20, color="0.3", ls=":", lw=0.8, label="max_age = 20 (removed when age > 20 at step start)")
        axes[3].set_ylabel("age [BA calls]")
        axes[3].set_xlabel("frontend step (fraction = BA call within the step; -1..0 = init)")
        axes[3].legend(fontsize=7.5, loc="lower center")
        for ax in axes:
            for t in ["fe25", "fe50", "fe75", "frontend_end"]:
                ax.axvline(d.tag_steps[t] + 0.5, color="0.5", lw=0.6, ls="--")
        for t in ["fe25", "fe50", "fe75", "frontend_end"]:
            axes[3].text(d.tag_steps[t] + 1, 1.0, t, fontsize=7, color="0.35")
        fig.suptitle(f"G5 frontend graph statistics per BA call ({len(xs)} BA calls of gid fe, 1 point each)", fontsize=10)
        fig.tight_layout()
        fig.savefig(L.FIG / "G5_graph_stats.png", dpi=110)
        plt.close(fig)
        print("wrote G5_graph_stats.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="g1,gif,g2,life,g3,g5")
    ap.add_argument("--gif-every", type=int, default=4)
    a = ap.parse_args()
    F = Fig()
    for part in a.only.split(","):
        if part == "gif":
            F.gif(a.gif_every)
        else:
            getattr(F, part)()
    return 0


if __name__ == "__main__":
    sys.exit(main())
