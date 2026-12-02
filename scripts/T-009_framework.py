"""T-009 F1: frame-graph framework figure (5 panels) from the T-004 probe_r0 export. CPU only, read-only on results/T-004.
Panel calls are fixed by the ticket. Writes research/tickets/T-009/figures/F1_framework.{png,json}.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "droid_probe"))
import gt  # noqa: E402

T = "T-009"
SEQ = "V1_01_easy"
PROBE = ROOT / "results" / "T-004" / "probe_r0" / "probe"
FIG = ROOT / "research" / "tickets" / T / "figures"
DPI = 150

# ---- copied from scripts/T-005_figures.py ----
IMG_NS = gt.image_ns_list(SEQ)
_MAP = cv2.initUndistortRectifyMap(gt.K_L, gt.D_L, gt.R_L, gt.P_L[:3, :3], (752, 480), cv2.CV_32F)


def load_input_image(fid):
    p = ROOT / "data" / "euroc" / SEQ / "mav0" / "cam0" / "data" / f"{IMG_NS[int(fid)]}.png"
    im = cv2.remap(cv2.imread(str(p)), _MAP[0], _MAP[1], interpolation=cv2.INTER_LINEAR)
    im = cv2.resize(im, (512, 320), interpolation=cv2.INTER_LINEAR)
    return im[:, :, ::-1].copy()


# ---- copied from scripts/T-006_figures.py / T-007_lib.py ----
W_REF = 0.8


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


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_TH = {}


def thumb(fid, w):
    key = (int(fid), w)
    if key not in _TH:
        _TH[key] = cv2.resize(load_input_image(fid), (w, int(round(w * 320 / 512))), interpolation=cv2.INTER_AREA)
    return _TH[key]


def put_thumb(ax, x, y, fid, w, edge=None, z=4, **kw):
    ob = OffsetImage(thumb(fid, w), zoom=72.0 / DPI)
    ab = AnnotationBbox(ob, (x, y), frameon=edge is not None, pad=0.0,
                        bboxprops=dict(edgecolor=edge or "none", lw=2.0), zorder=z, **kw)
    ax.add_artist(ab)


def undirected(active, weights=None):
    d = {}
    for k, (i, j) in enumerate(active):
        a, b = min(i, j), max(i, j)
        w = weights[k] if weights is not None and k < len(weights) and weights[k] is not None else W_REF / 2
        d.setdefault((a, b), []).append(float(w))
    return {e: float(np.mean(v)) for e, v in d.items()}


EDGE_C, NEW_C, RM_C, HALO_C, LONG_C = "#8a8a8a", "#e31a1c", "#e31a1c", "#ff9f1c", "#e6550d"


def chain_panel(ax, title, kf, active, weights, new_edges=(), removed_edges=(), removed_kf=(), halo=None,
                new_node=None, extra_kf=()):
    fids = sorted(set(int(f) for f in kf) | set(int(f) for f in extra_kf))
    n = len(fids)
    off = max(n - 10, 0)
    pos = {f: r - off for r, f in enumerate(fids)}
    ax.set_xlim(-1.6, 9.6)
    ax.set_ylim(-0.7, 5.0)
    ax.set_axis_off()
    ax.set_title(title, fontsize=13, pad=4)
    und = undirected(active, weights)
    newu = {(min(i, j), max(i, j)) for i, j in new_edges}
    rmu = {(min(i, j), max(i, j)) for i, j in removed_edges}
    base = [e for e in und if e not in newu and e[0] in pos and e[1] in pos and max(pos[e[0]], pos[e[1]]) >= 0]
    if base:
        ax.add_collection(LineCollection(arcs([(pos[a], pos[b]) for a, b in base]), colors=EDGE_C,
                                         linewidths=[lw_of(und[e], 0.6) for e in base], alpha=0.8, zorder=1))
    nw = [e for e in und if e in newu and e[0] in pos and e[1] in pos]
    if nw:
        ax.add_collection(LineCollection(arcs([(pos[a], pos[b]) for a, b in nw]), colors=NEW_C, linewidths=1.8,
                                         zorder=2))
    rm = [e for e in rmu if e[0] in pos and e[1] in pos and max(pos[e[0]], pos[e[1]]) >= 0]
    if rm:
        ax.add_collection(LineCollection(arcs([(pos[a], pos[b]) for a, b in rm]), colors="#bdbdbd",
                                         linewidths=0.9, linestyles="--", zorder=1))
        ax.scatter([0.5 * (pos[a] + pos[b]) for a, b in rm], [0.5 * abs(pos[b] - pos[a]) for a, b in rm],
                   marker="x", s=36, c=RM_C, linewidths=1.6, zorder=5)
    vis = [f for f in fids if pos[f] >= 0]
    if halo:
        hm = max(halo.values()) if halo else 1.0
        hv = [f for f in vis if f in halo]
        ax.scatter([pos[f] for f in hv], [0.0] * len(hv), s=[(17 + 30 * halo[f] / hm) ** 2 for f in hv],
                   c=HALO_C, alpha=0.45, linewidths=0, zorder=3)
    for f in vis:
        put_thumb(ax, pos[f], 0.0, f, 34, edge=NEW_C if f == new_node else None)
    for f in removed_kf:
        if f in pos and pos[f] >= 0:
            ax.scatter([pos[f]], [0.0], marker="x", s=160, c=RM_C, linewidths=2.5, zorder=6)
    if off > 0:
        ax.text(-1.05, 0.0, "…", ha="center", va="center", fontsize=16, zorder=6)


def backend_panel(ax, title, kf, active):
    fids = sorted(int(f) for f in kf)
    pos = {f: r for r, f in enumerate(fids)}
    und = undirected(active)
    edges = [(pos[a], pos[b]) for a, b in und if a in pos and b in pos]
    short = [e for e in edges if abs(e[1] - e[0]) <= 20]
    long_ = [e for e in edges if abs(e[1] - e[0]) > 20]
    top = 0.5 * max(abs(b - a) for a, b in edges) * 1.05
    ax.set_xlim(-2, len(fids) + 1)
    ax.set_ylim(-0.25 * top, top)
    ax.set_axis_off()
    ax.set_title(title, fontsize=13, pad=4)
    ax.add_collection(LineCollection(arcs(short), colors=EDGE_C, linewidths=0.35, alpha=0.5, zorder=1))
    ax.add_collection(LineCollection(arcs(long_), colors=LONG_C, linewidths=0.6, alpha=0.75, zorder=2))
    ax.scatter(range(len(fids)), [0.0] * len(fids), s=5, c="k", linewidths=0, zorder=3)
    for r in np.linspace(0, len(fids) - 1, 8).round().astype(int):
        put_thumb(ax, r, 0.0, fids[r], 92, xybox=(0, -6), boxcoords="offset points", box_alignment=(0.5, 1.0))
    return len(short), len(long_)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    g = read_jsonl(PROBE / "graph.jsonl")
    ev = read_jsonl(PROBE / "events.jsonl")
    ba = {b["call"]: b for b in read_jsonl(PROBE / "ba.jsonl")}
    c1 = [r for r in g if r["phase"] == "init"][-1]
    f200 = [r for r in g if r["phase"] == "frontend" and r["step"] == 200]
    c2, c3 = f200[0], f200[-1]
    c4 = [r for r in g if r["phase"] == "frontend" and r["step"] == 201][0]
    c5 = [r for r in g if r["gid"] == "be1"][0]
    prev2 = [r for r in g if r["call"] < c2["call"]][-1]

    def between(a, b, types, gid=None):
        return [e for e in ev if a["ev"] < e["ev"] < b["ev"] and e["type"] in types and (gid is None or e.get("gid") == gid)]

    new_e = [tuple(x) for e in between(prev2, c2, {"edge_add"}, "fe") for x in e["edges"]]
    rm_e = [tuple(x) for e in between(c3, c4, {"edge_rm"}) for x in e["edges"]]
    rm_kf = [int(e["fid"]) for e in between(c3, c4, {"kf_remove"})]
    halo = {int(f): float(dt) for f, dt, _ in ba[c3["call"]]["dpose"]}
    print("calls", c1["call"], c2["call"], c3["call"], c4["call"], c5["call"], "new", len(new_e), "rm", len(rm_e),
          "rm_kf", rm_kf, "halo", len(halo))

    fig = plt.figure(figsize=(12.8, 7.2), dpi=DPI)
    L, Rr, gap = 0.02, 0.98, 0.025
    w = (Rr - L - 3 * gap) / 4
    axs = [fig.add_axes([L + k * (w + gap), 0.47, w, 0.38]) for k in range(4)]
    wt = lambda r: r.get("weight_mean")  # noqa: E731
    chain_panel(axs[0], "Initialize", c1["kf"], c1["active"], wt(c1))
    chain_panel(axs[1], "Add keyframe", c2["kf"], c2["active"], wt(c2), new_edges=new_e, new_node=max(c2["kf"]))
    chain_panel(axs[2], "Dense BA (repeat)", c3["kf"], c3["active"], wt(c3), halo=halo)
    chain_panel(axs[3], "Slide window", c4["kf"], c4["active"], wt(c4), removed_edges=rm_e, removed_kf=rm_kf,
                extra_kf=rm_kf)
    ax5 = fig.add_axes([L, 0.04, Rr - L, 0.33])
    n_short, n_long = backend_panel(ax5, "Backend: global BA", c5["kf"], c5["active"])
    cx = lambda k: L + k * (w + gap) + 0.5 * w  # noqa: E731
    fig.patches.append(FancyArrowPatch((cx(3), 0.905), (cx(1), 0.905), transform=fig.transFigure,
                                       connectionstyle="arc3,rad=0.08", arrowstyle="-|>", mutation_scale=16,
                                       lw=1.6, color="#333333"))
    fig.text(cx(2), 0.968, "repeat for every new keyframe", ha="center", va="center", fontsize=12, style="italic")
    fig.savefig(FIG / "F1_framework.png", dpi=DPI)
    plt.close(fig)
    names = ["Initialize", "Add keyframe", "Dense BA (repeat)", "Slide window", "Backend: global BA"]
    panels = [{"name": nm, "call": int(r["call"]), "n_kf": len(r["kf"]), "n_edges": len(r["active"])}
              for nm, r in zip(names, [c1, c2, c3, c4, c5])]
    side = {"title": "DROID-SLAM on the frame graph: initialize, add keyframe, dense BA, slide window, global BA",
            "data_sources": ["results/T-004/probe_r0/probe/graph.jsonl", "results/T-004/probe_r0/probe/events.jsonl",
                             "results/T-004/probe_r0/probe/ba.jsonl"],
            "numbers": {"panels": panels, "panel2_new_edges": len(new_e), "panel4_removed_edges": len(rm_e),
                        "panel4_removed_kf": rm_kf, "panel5_short_pairs": n_short, "panel5_long_pairs": n_long,
                        "long_edge_span_gt_kf": 20}}
    (FIG / "F1_framework.json").write_text(json.dumps(side, indent=2), encoding="utf-8")
    print(json.dumps(side["numbers"]))


if __name__ == "__main__":
    main()
