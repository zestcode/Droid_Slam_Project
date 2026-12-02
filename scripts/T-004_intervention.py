"""[T-004] Verification evidence from the short-segment probe run (CPU only):
intervention/event_counts.json (event counts per type, + per formal probe run when available) and
intervention/graph_sample.png (frame graph of one BA call: nodes = keyframe fids, edges = active edges)."""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = "T-004"
TD = ROOT / "research" / "tickets" / T
SHORT = ROOT / "results" / T / "unittest_V1_01_easy_200_L1"


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def counts(probe_dir):
    ev = read_jsonl(probe_dir / "events.jsonl")
    c = Counter(e["type"] for e in ev)
    out = {"by_type": dict(sorted(c.items())), "n_events": len(ev)}
    out["edge_rm_by_reason"] = dict(Counter(e["reason"] for e in ev if e["type"] == "edge_rm"))
    out["edge_add_by_source"] = dict(Counter(e["source"] for e in ev if e["type"] == "edge_add"))
    out["update_by_phase"] = dict(Counter(e["phase"] for e in ev if e["type"] == "update"))
    out["frame_in_accepted"] = sum(bool(e["accepted"]) for e in ev if e["type"] == "frame_in")
    out["n_graph_rows"] = sum(1 for _ in open(probe_dir / "graph.jsonl", encoding="utf-8"))
    out["n_ba_rows"] = sum(1 for _ in open(probe_dir / "ba.jsonl", encoding="utf-8"))
    ro = json.loads((probe_dir / "readonly.json").read_text(encoding="utf-8"))
    out["readonly"] = {"n_callbacks": ro["n_callbacks"], "n_mismatch": ro["n_mismatch"]}
    out["dense_files"] = {p: len(list((probe_dir / "dense").glob(p + "_*.npz"))) for p in ("feat", "upd", "corr", "ba")}
    return out


def draw(ax, row, title):
    kf = row["kf"]
    xs = {f: i for i, f in enumerate(kf)}
    ax.scatter(range(len(kf)), np.zeros(len(kf)), s=28, c="k", zorder=3)
    for i, f in enumerate(kf):
        ax.text(i, -0.12, str(f), rotation=90, ha="center", va="top", fontsize=6)
    w = np.array(row["weight_mean"]) if row["weight_mean"] else np.zeros(len(row["active"]))
    cmap = plt.get_cmap("viridis")
    for (a, b), wm in zip(row["active"], w):
        xa, xb = xs[a], xs[b]
        mid, wd = (xa + xb) / 2, abs(xb - xa)
        up = xa < xb
        ax.add_patch(Arc((mid, 0), wd, wd * 0.5, theta1=0 if up else 180, theta2=180 if up else 360,
                         color=cmap(min(max(wm / max(w.max(), 1e-9), 0), 1)), lw=1.0))
    for a, b in row["inactive_used"]:
        if a in xs and b in xs:
            xa, xb = xs[a], xs[b]
            mid, wd = (xa + xb) / 2, abs(xb - xa)
            ax.add_patch(Arc((mid, 0), wd, wd * 0.5, theta1=0 if xa < xb else 180, theta2=180 if xa < xb else 360,
                             color="0.6", lw=0.8, ls="--"))
    span = max(len(kf) - 1, 1)
    ax.set_xlim(-1, len(kf))
    ax.set_ylim(-span * 0.3, span * 0.3)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_title(title, fontsize=9)


def main():
    out = {"short_segment": {"run_dir": str(SHORT.relative_to(ROOT)).replace("\\", "/"),
                             "note": "V1_01_easy first 200 images, --probe L1 (unit-test fixture)",
                             **counts(SHORT / "probe")}}
    for k in range(5):
        p = ROOT / "results" / T / f"probe_r{k}" / "probe"
        if (p / "readonly.json").exists():
            out[f"probe_r{k}"] = counts(p)
    (TD / "intervention").mkdir(parents=True, exist_ok=True)
    (TD / "intervention" / "event_counts.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    rows = read_jsonl(SHORT / "probe" / "graph.jsonl")
    fe = [r for r in rows if r["gid"] == "fe" and r["phase"] == "frontend"]
    be = [r for r in rows if r["gid"] == "be1"]
    r1 = fe[-1]
    r2 = be[0]
    fig, axs = plt.subplots(2, 1, figsize=(11, 8))
    draw(axs[0], r1, f"frontend graph (gid fe), BA call {r1['call']}, step {r1['step']}, iter {r1['iter']}: "
                     f"{len(r1['kf'])} keyframes, {len(r1['active'])} active edges (color = mean weight), "
                     f"{len(r1['inactive_used'])} inactive used (dashed)")
    draw(axs[1], r2, f"backend1 graph (gid be1), BA call {r2['call']}, iteration {r2['iter']}: "
                     f"{len(r2['kf'])} keyframes, {len(r2['active'])} active edges")
    fig.suptitle("T-004 short segment (V1_01_easy, first 200 images, probe L1): frame graph from graph.jsonl\n"
                 "nodes = keyframe fid (buffer order), arcs above: i<j, below: i>j", fontsize=10)
    fig.tight_layout()
    fig.savefig(TD / "intervention" / "graph_sample.png", dpi=130)
    print(json.dumps(out["short_segment"]["by_type"]), r1["call"], r2["call"])


if __name__ == "__main__":
    main()
