"""T-006: 4 frame-graph invariants + graph statistics on the T-004 probe_r0 dump.

Writes research/tickets/T-006/metrics.json and results/T-006/analysis.json (details: offending calls, key moments,
edge lifetimes, frame fates, extra consistency diagnostics). CPU only, read-only on results/T-004.
"""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t006lib", HERE / "T-006_lib.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def rnd(x, k=4):
    return None if x is None else float(round(float(x), k))


def stats(a):
    a = np.asarray(a, float)
    if a.size == 0:
        return dict(n=0)
    return dict(n=int(a.size), min=rnd(a.min()), median=rnd(np.median(a)), mean=rnd(a.mean()), max=rnd(a.max()))


def main():
    d = L.Dump()
    rows = d.rows
    inv = d.invariant_counts()

    # ---- graph statistics -------------------------------------------------------------------------------------
    fe = [r for r in rows if r["gid"] == "fe"]                       # init + frontend rows (same set as acceptance)
    fe_front = [r for r in fe if r["phase"] == "frontend"]
    n_act = np.array([len(r["active"]) for r in fe])
    fe_max_age = int(max(max(r["age"]) if r["age"] else 0 for r in fe))
    be1, be2 = rows[d.tag_row["be1"]], rows[d.tag_row["be2"]]
    sp1, sp2 = d.spans(be1), d.spans(be2)
    n_kf_removed = int(sum(e["type"] == "kf_remove" for e in d.events))
    n_kf_final = int(len(d.frontend_end["fid"]))

    # ---- key moments --------------------------------------------------------------------------------------------
    tags = {}
    for t in L.TAGS:
        k = d.tag_row[t]
        r = rows[k]
        w0, w1 = d.window_fids(r)
        sp = d.spans(r)
        tags[t] = dict(call=r["call"], gid=r["gid"], phase=r["phase"], step=r["step"], iter=r["iter"],
                       t0=r["t0"], t1=r["t1"], window_fid=[w0, w1], n_kf=len(r["kf"]), n_active=len(r["active"]),
                       n_new=int(sum(d.row_info[k]["new"])), n_inactive_used=len(r["inactive_used"]),
                       max_age=int(max(r["age"]) if r["age"] else 0), span_max=int(sp.max()) if sp.size else 0,
                       n_long_range=int((sp > L.LONG_RANGE_SPAN).sum()))

    # ---- frontend edge lifetimes ----------------------------------------------------------------------------------
    inst = d.fe_edges
    by_reason = Counter(x["reason"] for x in inst)
    life = {}
    for rs in L.FE_REASONS + ["alive_at_end"]:
        xs = [x for x in inst if x["reason"] == rs]
        if rs == "alive_at_end":
            end_x = d.xcoord(rows[d.tag_row["frontend_end"]]["ev"] + 1, d.tag_steps["frontend_end"])
            lt = [end_x - x["add_x"] for x in xs]
        else:
            lt = [x["rm_x"] - x["add_x"] for x in xs]
        life[rs] = dict(n_edges=len(xs), lifetime_steps=stats(lt), n_ba=stats([x["n_ba"] for x in xs]))
    src = Counter(x["source"] for x in inst)

    # ---- per-row frontend structure ---------------------------------------------------------------------------------
    win = np.array([r["t1"] - r["t0"] for r in fe_front])
    nin = np.array([len(r["inactive_used"]) for r in fe_front])
    spm = [d.spans(r) for r in fe_front]
    span_mean = np.array([s.mean() for s in spm])
    span_max = np.array([s.max() for s in spm])

    # ---- input frames -----------------------------------------------------------------------------------------------
    fr = d.frames
    fates = Counter(x["fate"] for x in fr)
    dist = [x["dist"] for x in fr if x["dist"] is not None]
    kept = sorted(x["fid"] for x in fr if x["fate"] == "kf_kept")
    kept_matches_state = kept == sorted(int(f) for f in d.frontend_end["fid"])
    kfi_removed = int(np.sum(d.kf_init["removed"])) if "removed" in d.kf_init else None

    ri = d.row_info
    diag = dict(
        add_already_live=int(d.diag["add_already_live"]),
        rm_not_live=int(d.diag["rm_not_live"]),
        n_fe_rows_inactive_selection_mismatch=int(sum(x["inac_sel_ok"] is False for x in ri)),
        n_rows_inactive_endpoint_violation=int(sum(not x["inac_endpoint_ok"] for x in ri)),
        n_duplicate_edge_entries=inv["n_duplicate_edge_entries"],
        n_rows_order_checked=inv["n_rows_order_checked"],
        n_fill_rows_kf_unsorted=inv["n_fill_rows_kf_unsorted"],
        kept_keyframes_match_frontend_end=bool(kept_matches_state),
        n_fill_rows_kf_duplicate_fid=int(sum(str(r["gid"]).startswith("fill") and len(set(r["kf"])) < len(r["kf"])
                                             for r in rows)),
        n_fill_rows_self_edge=int(sum(str(r["gid"]).startswith("fill") and any(i == j for i, j in r["active"])
                                      for r in rows)),
        n_nonfill_rows_kf_duplicate_fid=int(sum(not str(r["gid"]).startswith("fill") and len(set(r["kf"])) < len(r["kf"])
                                                for r in rows)),
        kf_init_n_removed=kfi_removed,
    )

    ok = (inv["n_replay_mismatch"] == 0 and inv["n_endpoint_violation"] == 0 and inv["n_duplicate_edges"] == 0
          and inv["n_kf_order_violation"] == 0)
    verdict = "support" if ok else "refute"

    summary = {
        "n_rows_checked": inv["n_rows_checked"],
        "n_replay_mismatch": inv["n_replay_mismatch"],
        "n_endpoint_violation": inv["n_endpoint_violation"],
        "n_duplicate_edges": inv["n_duplicate_edges"],
        "n_kf_order_violation": inv["n_kf_order_violation"],
        "fe_max_active_edges": int(n_act.max()),
        "fe_median_active_edges": rnd(np.median(n_act)),
        "fe_max_age": fe_max_age,
        "be1_n_edges": len(be1["active"]),
        "be2_n_edges": len(be2["active"]),
        "be1_n_long_range_edges": int((sp1 > L.LONG_RANGE_SPAN).sum()),
        "n_kf_removed": n_kf_removed,
        "n_kf_final": n_kf_final,
        "verdict": verdict,
        "detail": {
            "note": ("invariant counts are numbers of graph.jsonl rows with >=1 violation (same definition as the "
                     "acceptance script); fe_* use all gid=fe rows (init + frontend); be*_n_edges = first BA row of "
                     "that backend; long range = kf index span > 20; fe25/50/75 step = floor(q * n_fe_steps)"),
            "n_rows_by_gid_kind": inv["n_rows_by_gid_kind"],
            "n_fe_steps": d.n_fe_steps,
            "tag_steps": d.tag_steps,
            "tags": tags,
            "be1_long_range_fraction": rnd((sp1 > L.LONG_RANGE_SPAN).mean()),
            "be2_n_long_range_edges": int((sp2 > L.LONG_RANGE_SPAN).sum()),
            "be1_span_max": int(sp1.max()),
            "be2_span_max": int(sp2.max()),
            "be1_n_kf": len(be1["kf"]),
            "fe_frontend_rows": len(fe_front),
            "fe_frontend_median_active_edges": rnd(np.median([len(r["active"]) for r in fe_front])),
            "fe_frontend_max_active_edges": int(max(len(r["active"]) for r in fe_front)),
            "fe_init_n_active_edges": int(len(rows[d.tag_row["init"]]["active"])),
            "fe_frontend_inactive_store": stats([d.row_info[k]["n_inac_store"] for k, r in enumerate(rows)
                                                 if r["gid"] == "fe" and r["phase"] == "frontend"]),
            "fe_frontend_inactive_used": stats(nin),
            "fe_frontend_window_size_kf": stats(win),
            "fe_frontend_span_mean": stats(span_mean),
            "fe_frontend_span_max": stats(span_max),
            "fe_edges_added": len(inst),
            "fe_edges_by_source": dict(src),
            "fe_edges_by_end_reason": {k: int(by_reason.get(k, 0)) for k in L.FE_REASONS + ["alive_at_end"]},
            "fe_edge_lifetime": life,
            "frames": dict(n_frames_in=len(fr), n_rejected=fates["rejected"], n_kf_kept=fates["kf_kept"],
                           n_kf_removed=fates["kf_removed"], n_accepted=fates["kf_kept"] + fates["kf_removed"],
                           flow_thresh=fr[0]["thresh"],
                           kf_remove_thresh=next((x["rm_thresh"] for x in fr if x["rm_thresh"] is not None), None),
                           kf_remove_dist=stats(dist)),
            "diagnostics": diag,
        },
    }
    metrics = {
        "ticket": "T-006",
        "method": "droid_slam_mono",
        "eval_cmd": ("python scripts/T-006_analyze.py (replay / endpoint / duplicate / kf-order invariants over every "
                     "row of results/T-004/probe_r0/probe/graph.jsonl; analysis only, no SLAM run)"),
        "runs": [{"condition": "probe_r0", "run": 0, "status": "ok", "dir": "results/T-004/probe_r0",
                  "n_rows_checked": inv["n_rows_checked"]}],
        "summary": summary,
    }
    L.TD.mkdir(parents=True, exist_ok=True)
    L.OUT.mkdir(parents=True, exist_ok=True)
    with open(L.TD / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1, ensure_ascii=False)
    analysis = dict(invariants=inv, summary=summary, diag_raw=dict(d.diag))
    with open(L.OUT / "analysis.json", "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "detail"}, indent=1))
    print("diagnostics", json.dumps(diag))
    print("tags", json.dumps({t: (v["call"], v["step"], v["n_active"], v["n_new"], v["n_inactive_used"]) for t, v in tags.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
