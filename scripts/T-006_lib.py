"""T-006 shared loader: frame-graph structure of the T-004 probe_r0 dump (V1_01_easy, L1).

Read-only on results/T-004. Conventions follow research/probe_spec.md v1 plus the T-004 export notes:
- outside a frontend `_update`, `step` = index of the most recent `_update`; `iter` = BA call index inside the unit
  (backend graph rows use step = backend iteration);
- gids: fe (init + frontend), be1, be2, fill<b>; filler graphs use image indices as fids and may contain [f, f] edges;
- kf lists are in buffer order; filler graphs append non-keyframes after the keyframes (not sorted by design).

Loaded by the other scripts/T-006_*.py via importlib (the file name contains a hyphen).
"""
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "results" / "T-004" / "probe_r0" / "probe"
OUT = ROOT / "results" / "T-006"
TD = ROOT / "research" / "tickets" / "T-006"
FIG = TD / "figures"
TAGS = ["init", "fe25", "fe50", "fe75", "frontend_end", "be1", "be2"]
TAG_Q = {"fe25": 0.25, "fe50": 0.50, "fe75": 0.75}
LONG_RANGE_SPAN = 20          # ticket: be1_n_long_range_edges = kf index span > 20
FE_REASONS = ["age", "max_factors", "kf_removed", "bad", "init_warmup"]


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def unit_of(gid, phase, step):
    """Unit in which an edge counts as 'new': one frontend _update (or the whole init) for fe; the whole graph otherwise."""
    if gid == "fe":
        return ("fe", phase if phase == "init" else "frontend", -1 if phase == "init" else step)
    return (gid,)


class Dump:
    def __init__(self, probe=PROBE):
        self.probe = Path(probe)
        self.events = sorted(read_jsonl(self.probe / "events.jsonl"), key=lambda e: e["ev"])
        self.rows = sorted(read_jsonl(self.probe / "graph.jsonl"), key=lambda r: r["ev"])
        self.ev_by_id = {e["ev"]: e for e in self.events}
        st = self.probe / "state"
        self.frontend_end = dict(np.load(st / "frontend_end.npz"))
        self.kf_init = dict(np.load(st / "kf_init.npz"))
        self._xcoord_setup()
        self._replay()
        self._edge_instances()
        self._tags()
        self._frames()

    # ------------------------------------------------------------------ continuous frontend time
    def _xcoord_setup(self):
        """x(ev) = step + (#fe BA calls of that step before ev) / (#fe BA calls of that step); init = step -1."""
        per_step = defaultdict(list)
        for e in self.events:
            if e["type"] == "update" and e.get("gid") == "fe":
                s = -1 if e["phase"] == "init" else e["step"]
                per_step[s].append(e["ev"])
        self.fe_step_updates = {s: sorted(v) for s, v in per_step.items()}
        self.n_fe_steps = len([s for s in per_step if s >= 0])

    def xcoord(self, ev, step):
        u = self.fe_step_updates.get(step)
        if not u:
            return float(step)
        k = int(np.searchsorted(u, ev))   # updates with ev' < ev
        return step + k / len(u)

    # ------------------------------------------------------------------ replay + invariants
    def _replay(self):
        live = defaultdict(dict)          # gid -> {edge: (add_ev, unit)}
        inac = set()                      # reconstructed inactive store of the fe graph
        self.diag = Counter()
        self.row_info = []
        i = 0
        ev = self.events
        for r in self.rows:
            while i < len(ev) and ev[i]["ev"] < r["ev"]:
                e = ev[i]
                t = e["type"]
                if t == "edge_add":
                    g = e["gid"]
                    u = unit_of(g, e["phase"], e["step"])
                    for x in e["edges"]:
                        x = tuple(x)
                        if x in live[g]:
                            self.diag["add_already_live"] += 1
                        live[g][x] = (e["ev"], u)
                elif t == "edge_rm":
                    g = e["gid"]
                    for x in e["edges"]:
                        x = tuple(x)
                        if x not in live[g]:
                            self.diag["rm_not_live"] += 1
                        live[g].pop(x, None)
                        if g == "fe" and e.get("store"):
                            inac.add(x)
                elif t == "kf_remove":
                    f = e["fid"]
                    inac = {x for x in inac if f not in x}
                i += 1
            g = r["gid"]
            act = [tuple(x) for x in r["active"]]
            sact = set(act)
            replay_ok = (sact == set(live[g].keys())) and len(sact) == len(act)
            kfset = set(r["kf"])
            endpoint_ok = {f for x in act for f in x} <= kfset
            dup = len(act) - len(sact)
            kf = np.asarray(r["kf"])
            is_fill = str(g).startswith("fill")
            order_checked = (len(kf) > 1) and not is_fill
            order_ok = bool(np.all(np.diff(kf) > 0)) if order_checked else True
            fill_unsorted = is_fill and len(kf) > 1 and not bool(np.all(np.diff(kf) > 0))
            u_row = unit_of(g, r["phase"], r["step"])
            new = [live[g].get(x, (None, None))[1] == u_row for x in act]
            inact = [tuple(x) for x in r["inactive_used"]]
            inac_endpoint_ok = {f for x in inact for f in x} <= kfset
            inac_sel_ok = None
            if g == "fe":
                pos = {f: k for k, f in enumerate(r["kf"])}
                lim = r["t0"] - 3
                sel = {x for x in inac if x[0] in pos and x[1] in pos and pos[x[0]] >= lim and pos[x[1]] >= lim}
                inac_sel_ok = (sel == set(inact)) and len(set(inact)) == len(inact)
            self.row_info.append(dict(replay_ok=replay_ok, endpoint_ok=endpoint_ok, dup=dup, order_checked=order_checked,
                                      order_ok=order_ok, fill_unsorted=fill_unsorted, new=new,
                                      inac_endpoint_ok=inac_endpoint_ok, inac_sel_ok=inac_sel_ok,
                                      n_inac_store=len(inac) if g == "fe" else None))

    def invariant_counts(self):
        ri = self.row_info
        bad_replay = [r["call"] for r, x in zip(self.rows, ri) if not x["replay_ok"]]
        bad_endp = [r["call"] for r, x in zip(self.rows, ri) if not x["endpoint_ok"]]
        bad_dup = [r["call"] for r, x in zip(self.rows, ri) if x["dup"]]
        bad_order = [r["call"] for r, x in zip(self.rows, ri) if not x["order_ok"]]
        return dict(
            n_rows_checked=len(self.rows),
            n_replay_mismatch=len(bad_replay),
            n_endpoint_violation=len(bad_endp),
            n_duplicate_edges=len(bad_dup),
            n_kf_order_violation=len(bad_order),
            calls=dict(replay=bad_replay[:50], endpoint=bad_endp[:50], duplicate=bad_dup[:50], order=bad_order[:50]),
            n_duplicate_edge_entries=int(sum(x["dup"] for x in ri)),
            n_rows_order_checked=int(sum(x["order_checked"] for x in ri)),
            n_fill_rows_kf_unsorted=int(sum(x["fill_unsorted"] for x in ri)),
            n_rows_by_gid_kind=dict(Counter("fill" if str(r["gid"]).startswith("fill") else r["gid"] for r in self.rows)),
        )

    # ------------------------------------------------------------------ frontend edge instances (lifetimes)
    def _edge_instances(self):
        open_ = {}
        inst = []
        for e in self.events:
            if e.get("gid") != "fe" or e["type"] not in ("edge_add", "edge_rm"):
                continue
            s = -1 if e["phase"] == "init" else e["step"]
            x = self.xcoord(e["ev"], s)
            if e["type"] == "edge_add":
                for ed in e["edges"]:
                    ed = tuple(ed)
                    d = dict(edge=ed, add_ev=e["ev"], add_step=s, add_x=x, source=e.get("source"),
                             rm_ev=None, rm_step=None, rm_x=None, reason="alive_at_end", store=None)
                    open_[ed] = d
                    inst.append(d)
            else:
                for ed in e["edges"]:
                    d = open_.pop(tuple(ed), None)
                    if d is not None:
                        d.update(rm_ev=e["ev"], rm_step=s, rm_x=x, reason=e["reason"], store=e.get("store"))
        # number of fe BA rows each instance took part in (active)
        idx = {}
        for k, d in enumerate(inst):
            idx.setdefault(d["edge"], []).append(k)
        nba = np.zeros(len(inst), int)
        for r in self.rows:
            if r["gid"] != "fe":
                continue
            for ed in r["active"]:
                ks = idx[tuple(ed)]
                k = ks[-1] if len(ks) == 1 else next(k for k in ks if inst[k]["add_ev"] < r["ev"] and
                                                     (inst[k]["rm_ev"] is None or inst[k]["rm_ev"] > r["ev"]))
                nba[k] += 1
        for k, d in enumerate(inst):
            d["n_ba"] = int(nba[k])
        self.fe_edges = inst

    # ------------------------------------------------------------------ key moments
    def _tags(self):
        rows = self.rows
        last = {}
        for k, r in enumerate(rows):
            if r["gid"] == "fe" and r["phase"] == "frontend":
                last[r["step"]] = k
        steps = sorted(last)
        n = len(steps)
        tags = {}
        tags["init"] = max(k for k, r in enumerate(rows) if r["phase"] == "init")
        self.tag_steps = {}
        for t, q in TAG_Q.items():
            s = steps[int(np.floor(q * n))]
            self.tag_steps[t] = s
            tags[t] = last[s]
        tags["frontend_end"] = last[steps[-1]]
        self.tag_steps["frontend_end"] = steps[-1]
        tags["be1"] = next(k for k, r in enumerate(rows) if r["gid"] == "be1")
        tags["be2"] = next(k for k, r in enumerate(rows) if r["gid"] == "be2")
        self.tag_row = tags
        self.fe_last_row_of_step = last

    # ------------------------------------------------------------------ input frames
    def _frames(self):
        fin = [e for e in self.events if e["type"] == "frame_in"]
        rem = {e["fid"]: e for e in self.events if e["type"] == "kf_remove"}
        add = {e["fid"]: e for e in self.events if e["type"] == "kf_add"}
        fr = []
        for e in fin:
            f = e["fid"]
            if not e["accepted"]:
                fate = "rejected"
            elif f in rem:
                fate = "kf_removed"
            else:
                fate = "kf_kept"
            fr.append(dict(fid=f, flow_mean=e["flow_mean"], thresh=e["thresh"], accepted=e["accepted"], fate=fate,
                           dist=rem[f]["dist"] if f in rem else None, rm_thresh=rem[f]["thresh"] if f in rem else None,
                           rm_step=rem[f]["step"] if f in rem else None, kf_added=f in add))
        self.frames = fr

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def spans(r):
        pos = {f: k for k, f in enumerate(r["kf"])}
        return np.array([abs(pos[i] - pos[j]) for i, j in r["active"]], int)

    @staticmethod
    def window_fids(r):
        kf = r["kf"]
        t0 = min(max(r["t0"], 0), len(kf) - 1)
        t1 = min(max(r["t1"], 1), len(kf))
        return kf[t0], kf[t1 - 1]
