"""Read-only probe for the synchronous DROID-SLAM pipeline (probe_spec v1, T-004).

All instrumentation wraps methods on the official classes at run time. Every recording callback only reads state
(.detach().clone().cpu() copies, pure functions such as DepthVideo.reproject) and is bracketed by a read-only guard
that fingerprints video.poses/disps/tstamp/intrinsics[:N] (bitwise copy compare for poses and disps) and the current
FactorGraph tensors (sum + 61 sampled elements, bitwise) before and after the callback -> readonly.json.

Conventions (in addition to probe_spec section 0):
- `step` outside a `_update` call in the frontend stage = index of the most recent `_update` started (-1 before the
  first one); in the backend, step = BA iteration index inside update_lowmem, -1 outside the BA loop;
  in the filler, step = batch index.
- `iter` = index of the BA call inside the current unit (one `_update`, `_initialize`, one update_lowmem, one fill batch).
- frame_in is emitted after MotionFilter.track returns; the kf_add of an accepted frame follows right after it.
- Filler graphs (gid fill<b>) connect keyframes with temporary filler slots; their fids are image indices, so an
  edge can be [f, f] (keyframe f -> filler copy of image f). The `fill` event lists the batch fids and anchors.
"""
import json
import os
import queue
import threading
import time
import weakref
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

SPEC_VERSION = "v1"
K_SAMPLES = 61
BACKEND_MAX_EDGES = 64


# ----------------------------------------------------------------------------------------------- small helpers
def _np(x):
    return x.detach().cpu().numpy()


def _quat_xyzw_to_R(q):
    q = np.asarray(q, np.float64).reshape(-1, 4)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1)
    return R.reshape(-1, 3, 3)


def _dpose(Tb, Ta):
    """T_after * T_before^-1 for lietorch [tx ty tz qx qy qz qw] arrays -> (|t|, angle_deg) per row."""
    Rb, Ra = _quat_xyzw_to_R(Tb[:, 3:]), _quat_xyzw_to_R(Ta[:, 3:])
    Rd = np.einsum("nij,nkj->nik", Ra, Rb)
    td = Ta[:, :3].astype(np.float64) - np.einsum("nij,nj->ni", Rd, Tb[:, :3].astype(np.float64))
    c = np.clip((np.trace(Rd, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    return np.linalg.norm(td, axis=1), np.degrees(np.arccos(c))


class _Writer(threading.Thread):
    """Background npz writer (CPU arrays only, no GPU access)."""

    def __init__(self, maxsize=24):
        super().__init__(daemon=True)
        self.q = queue.Queue(maxsize=maxsize)
        self.errors = []
        self.n_files = 0
        self.start()

    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                break
            path, arrays = item
            try:
                tmp = str(path) + ".part"
                with open(tmp, "wb") as f:
                    np.savez(f, **arrays)
                os.replace(tmp, path)
                self.n_files += 1
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"{path}: {e!r}")
            finally:
                self.q.task_done()

    def put(self, path, arrays):
        self.q.put((path, arrays))

    def close(self):
        self.q.put(None)
        self.join()


# ----------------------------------------------------------------------------------------------- probe
class Probe:
    def __init__(self, out_dir, level="L1", keyframe_thresh=3.0, strict=True):
        assert level in ("L0", "L1")
        self.out = Path(out_dir)
        (self.out / "state").mkdir(parents=True, exist_ok=True)
        self.level = level
        self.dense = level == "L1"
        if self.dense:
            (self.out / "dense").mkdir(parents=True, exist_ok=True)
        self.keyframe_thresh = float(keyframe_thresh)
        self.strict = strict
        self.f_ev = open(self.out / "events.jsonl", "w", encoding="utf-8")
        self.f_graph = open(self.out / "graph.jsonl", "w", encoding="utf-8")
        self.f_ba = open(self.out / "ba.jsonl", "w", encoding="utf-8")
        self.writer = _Writer() if self.dense else None
        self.closed = False
        # pipeline position
        self.ev = -1
        self.phase = "frontend"
        self.step = -1
        self.iter = 0
        self.n_update = 0
        self.n_backend = 0
        self.fill_batch = -1
        self.call = -1
        # context
        self.ctx = []              # stack of (kind, payload): ("graph", g) / ("reason", r) / ("src", s)
        self.addf_stack = []       # per add_factors call: {"removed": n}
        self.gids = weakref.WeakKeyDictionary()
        self.gid_used = set()
        self.last_graph = None
        self.video = None
        self.in_mf = False
        self.in_update = False
        self.mf_flow = None
        self.dist_last = None
        self.rmkf_edges = None
        self.pending_kfadd = []
        self.want_corr = False
        self.corr_cap = None
        self.pending_dense = None
        # collected arrays
        self.kf_init = []          # (fid, T_cw[7])
        self.removed_fids = set()
        self.fill_fid, self.fill_interp, self.fill_final = [], [], []
        # bookkeeping
        self.counts = Counter()
        self.ro = {"n_callbacks": 0, "n_mismatch": 0, "mismatch_events": [], "by_callback": Counter()}
        self.ro_tensors = set()
        self.checks = Counter()    # internal consistency counters (should all stay 0)
        self.dense_files = Counter()
        self.t_probe = 0.0

    # ------------------------------------------------------------------ read-only guard
    def _fp1(self, x):
        flat = x.reshape(-1)
        n = flat.numel()
        if n == 0:
            return torch.zeros(1, dtype=torch.float64, device=x.device)
        idx = (torch.arange(K_SAMPLES, device=x.device, dtype=torch.int64) * (n - 1)) // (K_SAMPLES - 1)
        if x.dtype in (torch.float16, torch.bfloat16):
            s = flat.sum(dtype=torch.float32)
        else:
            s = flat.sum()
        return torch.cat([s.reshape(1).double(), flat[idx].double()])

    def _state(self, g):
        v = self.video
        if v is None:
            return None
        N = int(v.counter.value)
        tens = [("video.poses", v.poses[:N]), ("video.disps", v.disps[:N]), ("video.tstamp", v.tstamp[:N]),
                ("video.intrinsics", v.intrinsics[:N])]
        if g is not None:
            for name in ("ii", "jj", "age", "target", "weight", "net", "inp", "ii_inac", "jj_inac",
                         "target_inac", "weight_inac", "damping"):
                x = getattr(g, name, None)
                if torch.is_tensor(x):
                    tens.append(("graph." + name, x))
        meta = (N, tuple((n, tuple(x.shape), str(x.dtype)) for n, x in tens), bytes(torch.cuda.get_rng_state().numpy()))
        fpv = torch.cat([self._fp1(x) for _, x in tens])
        exact = (v.poses[:N].clone(), v.disps[:N].clone())
        for n, _ in tens:
            self.ro_tensors.add(n)
        return meta, fpv, exact

    @staticmethod
    def _same(s0, s1):
        if s0 is None or s1 is None:
            return s0 is None and s1 is None
        if s0[0] != s1[0] or s0[1].shape != s1[1].shape:
            return False
        d = (s0[1].view(torch.int64) != s1[1].view(torch.int64)).any()
        for a, b in zip(s0[2], s1[2]):
            if a.shape != b.shape:
                return False
            d = d | (a.view(torch.int32) != b.view(torch.int32)).any()
        return not bool(d.item())

    @contextmanager
    def cb(self, name, graph=None):
        """Bracket one recording callback with the read-only guard (no official code runs inside)."""
        t0 = time.time()
        g = graph if graph is not None else self.cur_graph()
        with torch.no_grad():
            s0 = self._state(g)
            yield
            s1 = self._state(g)
            same = self._same(s0, s1)
        self.ro["n_callbacks"] += 1
        self.ro["by_callback"][name] += 1
        if not same:
            self.ro["n_mismatch"] += 1
            if len(self.ro["mismatch_events"]) < 100:
                self.ro["mismatch_events"].append({"callback": name, "ev": self.ev, "phase": self.phase,
                                                   "step": self.step})
        self.t_probe += time.time() - t0

    # ------------------------------------------------------------------ bookkeeping helpers
    def cur_graph(self):
        for k, p in reversed(self.ctx):
            if k == "graph":
                return p
        return self.last_graph() if self.last_graph is not None else None

    def ctx_value(self, kind, default=None):
        for k, p in reversed(self.ctx):
            if k == kind:
                return p
        return default

    def gid(self, g):
        gid = self.gids.get(g)
        if gid is None:
            if self.phase in ("init", "frontend"):
                base = "fe"
            elif self.phase.startswith("backend"):
                base = "be" + self.phase[len("backend"):]
            elif self.phase == "filler":
                base = f"fill{self.fill_batch}"
            else:
                base = "g_" + self.phase
            gid, k = base, 1
            while gid in self.gid_used:
                k += 1
                gid = f"{base}_{k}"
            self.gid_used.add(gid)
            self.gids[g] = gid
        self.last_graph = weakref.ref(g)
        return gid

    def fids_all(self, v=None):
        v = v if v is not None else self.video
        N = int(v.counter.value)
        return np.rint(_np(v.tstamp[:N]).astype(np.float64)).astype(np.int64)

    @staticmethod
    def edge_fids(ii, jj, fids):
        ii = _np(ii).reshape(-1).astype(np.int64)
        jj = _np(jj).reshape(-1).astype(np.int64)
        return [[int(fids[i]), int(fids[j])] for i, j in zip(ii, jj)]

    def emit(self, type_, **kw):
        self.ev += 1
        d = {"ev": self.ev, "type": type_, "phase": self.phase, "step": self.step}
        d.update(kw)
        self.f_ev.write(json.dumps(d, separators=(",", ":")) + "\n")
        self.counts[type_] += 1
        return self.ev

    def save_npz(self, path, arrays, sync=False):
        if sync or self.writer is None:
            tmp = str(path) + ".part"
            with open(tmp, "wb") as f:
                np.savez(f, **arrays)
            os.replace(tmp, path)
        else:
            self.writer.put(path, arrays)

    def snapshot(self, tag):
        v = self.video
        N = int(v.counter.value)
        arrays = {"fid": self.fids_all(v), "T_cw": _np(v.poses[:N]).astype(np.float32),
                  "disp": _np(v.disps[:N]).astype(np.float16), "intrinsics": _np(v.intrinsics[0]).astype(np.float32)}
        self.save_npz(self.out / "state" / f"{tag}.npz", arrays, sync=True)
        self.emit("stage", tag=tag)

    # ------------------------------------------------------------------ BA recording
    @staticmethod
    def _resid_stats(r, w):
        """r, w: [E,ht,wd,2] float32 -> (resid_w, resid_p50) as GPU scalars."""
        num = (w * r * r).sum()
        den = w.sum()
        rw = torch.sqrt(num / den)
        nrm = r.norm(dim=-1).reshape(-1)
        if nrm.numel() <= (1 << 24) - 1:
            p50 = torch.quantile(nrm, 0.5)
        else:
            p50 = nrm.median()
        return rw, p50

    def dense_mode(self, it):
        if not self.dense:
            return None
        if self.phase == "frontend":
            return "now" if self.step % 20 == 0 else None
        if self.phase == "init" or self.phase.startswith("backend"):
            return "now" if it == 0 else "pending"
        return None

    def ba_pre(self, v, g, target, weight, eta, ii, jj, t0, t1, itrs, motion_only, call, it):
        fids = self.fids_all(v)
        t1e = int(t1) if t1 is not None else int(max(ii.max().item(), jj.max().item()) + 1)
        t0e = int(t0)
        n_act = int(g.ii.shape[0]) if g is not None else int(ii.shape[0])
        n_inac = int(ii.shape[0]) - n_act
        if g is not None and n_act > 0:
            if not (torch.equal(ii[n_inac:], g.ii) and torch.equal(jj[n_inac:], g.jj)):
                self.checks["ba_edges_not_inactive_plus_active"] += 1
        with torch.autocast("cuda", enabled=False):
            coords, _ = v.reproject(ii, jj)
            c1 = coords[0]
            tgt = target.permute(0, 2, 3, 1)
            wgt = weight.permute(0, 2, 3, 1)
            r = tgt - c1
            rw, p50 = self._resid_stats(r, wgt)
            ra, wa = r[n_inac:], wgt[n_inac:]
            if n_act > 0:
                delta_mean = ra.norm(dim=-1).mean()
                weight_mean = wa.mean()
                w_edge = wa.mean(dim=(1, 2, 3))
            else:
                delta_mean = weight_mean = torch.zeros((), device=r.device)
                w_edge = torch.zeros(0, device=r.device)
        sc = _np(torch.stack([rw, p50, delta_mean.float(), weight_mean.float()]).double())
        gid = self.gids.get(g) if g is not None else None
        ev = self.emit("update", gid=gid, call=call, iter=it, n_active=n_act, n_inactive_used=n_inac, t0=t0e,
                       t1=t1e, delta_mean=float(sc[2]), weight_mean=float(sc[3]))
        row = {"call": call, "ev": ev, "gid": gid, "phase": self.phase, "step": self.step, "iter": it,
               "t0": t0e, "t1": t1e,
               "active": self.edge_fids(g.ii, g.jj, fids) if g is not None else [],
               "age": [int(a) for a in _np(g.age)] if g is not None else [],
               "inactive_used": self.edge_fids(ii[:n_inac], jj[:n_inac], fids),
               "kf": [int(f) for f in fids],
               "weight_mean": [float(x) for x in _np(w_edge)]}
        self.f_graph.write(json.dumps(row, separators=(",", ":")) + "\n")
        pre = {"call": call, "it": it, "t0": t0e, "t1": t1e, "itrs": int(itrs), "motion_only": bool(motion_only),
               "ii": ii, "jj": jj, "tgt": tgt, "wgt": wgt, "n_inac": n_inac, "fids": fids,
               "resid_w_before": float(sc[0]), "resid_p50_before": float(sc[1]),
               "T_before": _np(v.poses[t0e:t1e]).astype(np.float32).copy(),
               "d_before": _np(v.disps[t0e:t1e]).astype(np.float32).copy()}
        if self.phase == "filler" and it == 0:
            self.fill_interp.append(pre["T_before"].copy())
        mode = self.dense_mode(it)
        pre["mode"] = mode
        if mode is not None:
            E = int(ii.shape[0]) if not self.phase.startswith("backend") else min(int(ii.shape[0]), BACKEND_MAX_EDGES)
            uq = torch.unique(ii)
            pre["E"] = E
            pre["upd"] = {
                "ii": np.array([fids[i] for i in _np(ii[:E])], np.int64),
                "jj": np.array([fids[j] for j in _np(jj[:E])], np.int64),
                "is_inactive": (np.arange(E) < n_inac),
                "coords0": _np(g.coords0).astype(np.float32) if g is not None else np.zeros((0,), np.float32),
                "coords1": _np(c1[:E]).astype(np.float32), "target": _np(tgt[:E]).astype(np.float32),
                "delta": _np(r[:E]).astype(np.float32), "weight": _np(wgt[:E]).astype(np.float32),
                "damping": _np(eta).astype(np.float32), "damping_fid": np.array([fids[i] for i in _np(uq)], np.int64),
                "disp_before": _np(v.disps[uq]).astype(np.float32), "n_edges_total": np.int64(ii.shape[0]),
                "phase": np.array(self.phase), "step": np.int64(self.step), "iter": np.int64(it)}
            pre["resid_before_dense"] = _np(r[:E]).astype(np.float32)
            if self.corr_cap is not None:
                pre["corr"] = self.corr_cap
        self.corr_cap = None
        return pre

    def ba_post(self, v, pre):
        ii, jj, t0e, t1e = pre["ii"], pre["jj"], pre["t0"], pre["t1"]
        with torch.autocast("cuda", enabled=False):
            coords, _ = v.reproject(ii, jj)
            r2 = pre["tgt"] - coords[0]
            rw, p50 = self._resid_stats(r2, pre["wgt"])
        sc = _np(torch.stack([rw, p50]).double())
        Ta = _np(v.poses[t0e:t1e]).astype(np.float32)
        da = _np(v.disps[t0e:t1e]).astype(np.float32)
        fids = pre["fids"]
        win = [int(f) for f in fids[t0e:t1e]]
        if len(win):
            dt, dr = _dpose(pre["T_before"], Ta)
            db = pre["d_before"]
            ddisp = float(np.median(np.abs(da - db) / db))
        else:
            dt, dr, ddisp = [], [], None
        row = {"call": pre["call"], "gid": self.gids.get(self.cur_graph()) if self.cur_graph() is not None else None,
               "phase": self.phase, "step": self.step, "iter": pre["it"], "t0": t0e, "t1": t1e,
               "itrs": pre["itrs"], "motion_only": pre["motion_only"], "n_edges": int(ii.shape[0]),
               "n_inactive": pre["n_inac"], "resid_w_before": pre["resid_w_before"], "resid_w_after": float(sc[0]),
               "resid_p50_before": pre["resid_p50_before"], "resid_p50_after": float(sc[1]),
               "kf_window": win,
               "dpose": [[f, float(a), float(b)] for f, a, b in zip(win, dt, dr)],
               "ddisp_rel_p50": ddisp}
        self.f_ba.write(json.dumps(row, separators=(",", ":")) + "\n")
        mode = pre.get("mode")
        if mode is None:
            return
        E = pre["E"]
        item = {"call": pre["call"], "upd": pre["upd"],
                "ba": {"kf_window": np.array(win, np.int64), "T_cw_before": pre["T_before"], "T_cw_after": Ta,
                       "disp_before": pre["d_before"], "disp_after": da,
                       "ii": pre["upd"]["ii"], "jj": pre["upd"]["jj"],
                       "resid_before": pre["resid_before_dense"], "resid_after": _np(r2[:E]).astype(np.float32)}}
        if "corr" in pre:
            corr, cii, cjj = pre["corr"]
            item["corr"] = {"corr": corr, "ii": cii, "jj": cjj}
        if mode == "now":
            self.write_dense(item)
        else:
            self.pending_dense = item

    def write_dense(self, item):
        c = item["call"]
        d = self.out / "dense"
        self.save_npz(d / f"upd_{c:06d}.npz", item["upd"])
        self.save_npz(d / f"ba_{c:06d}.npz", item["ba"])
        self.dense_files["upd"] += 1
        self.dense_files["ba"] += 1
        if "corr" in item:
            self.save_npz(d / f"corr_{c:06d}.npz", item["corr"])
            self.dense_files["corr"] += 1

    def flush_pending_dense(self):
        if self.pending_dense is not None:
            self.write_dense(self.pending_dense)
            self.pending_dense = None

    # ------------------------------------------------------------------ close
    def close(self, status=None):
        if self.closed:
            return
        self.closed = True
        self.flush_pending_dense()
        if self.kf_init:
            f = np.array([a for a, _ in self.kf_init], np.int64)
            self.save_npz(self.out / "state" / "kf_init.npz",
                          {"fid": f, "T_cw_init": np.stack([b for _, b in self.kf_init]).astype(np.float32),
                           "removed": np.array([int(x) in self.removed_fids for x in f])}, sync=True)
        if self.fill_final:
            self.save_npz(self.out / "state" / "fill.npz",
                          {"fid": np.array(self.fill_fid, np.int64),
                           "T_cw_interp": np.concatenate(self.fill_interp).astype(np.float32),
                           "T_cw_final": np.concatenate(self.fill_final).astype(np.float32)}, sync=True)
        for f in (self.f_ev, self.f_graph, self.f_ba):
            f.close()
        werr = []
        if self.writer is not None:
            self.writer.close()
            werr = self.writer.errors
        ro = dict(self.ro)
        ro["by_callback"] = dict(ro["by_callback"])
        ro["tensors"] = sorted(self.ro_tensors) + ["cuda_rng_state"]
        ro["method"] = ("per callback, before vs after: bitwise copy compare of video.poses[:N], video.disps[:N]; "
                        "sum + 61 evenly spaced elements (bitwise) of video.poses/disps/tstamp/intrinsics[:N] and of "
                        "the current FactorGraph ii/jj/age/target/weight/net/inp/*_inac/damping; N and shapes; "
                        "CUDA RNG state")
        with open(self.out / "readonly.json", "w", encoding="utf-8") as f:
            json.dump(ro, f, indent=1)
        meta = {"spec_version": SPEC_VERSION, "level": self.level, "event_counts": dict(self.counts),
                "n_ba_calls": self.call + 1, "n_frontend_updates": self.n_update, "n_fill_batches": self.fill_batch + 1,
                "dense_files": dict(self.dense_files), "internal_checks": dict(self.checks),
                "writer_errors": werr, "probe_callback_s": self.t_probe, "run_status": status,
                "gids": sorted(self.gid_used)}
        with open(self.out / "probe_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        return meta


# ----------------------------------------------------------------------------------------------- install
_ORIG = {}


def _wrap(cls, name, make):
    orig = cls.__dict__[name]
    _ORIG[(cls, name)] = orig
    setattr(cls, name, make(orig))


def install(out_dir, level="L1", args=None, strict=True):
    """Wrap the official classes (call before Droid(args)). Returns the Probe; call probe.close() at the end."""
    import depth_video
    import droid
    import droid_backend
    import droid_frontend
    import droid_net
    import factor_graph
    import motion_filter
    import trajectory_filler

    P = Probe(out_dir, level=level, keyframe_thresh=getattr(args, "keyframe_thresh", 3.0), strict=strict)
    DV, FG = depth_video.DepthVideo, factor_graph.FactorGraph
    MF, FE = motion_filter.MotionFilter, droid_frontend.DroidFrontend
    BE, TF = droid_backend.DroidBackend, trajectory_filler.PoseTrajectoryFiller
    UM, DR = droid_net.UpdateModule, droid.Droid

    # --- DepthVideo
    def m_dv_init(orig):
        def f(self, *a, **k):
            orig(self, *a, **k)
            P.video = self
        return f

    def m_append(orig):
        def f(self, *item):
            kf = int(self.counter.value)
            r = orig(self, *item)
            with P.cb("kf_add"):
                fid = int(item[0])
                e = {"fid": fid, "kf": kf}
                if P.in_mf:
                    P.pending_kfadd.append(e)
                else:
                    P.emit("kf_add", **e)
                P.kf_init.append((fid, _np(self.poses[kf]).astype(np.float32).copy()))
                if P.dense and kf % 10 == 0:
                    P.save_npz(P.out / "dense" / f"feat_{fid:06d}.npz",
                               {"image": _np(self.images[kf]).astype(np.uint8), "image_channel_order": np.array("BGR"),
                                "fmap": _np(self.fmaps[kf, 0]).astype(np.float16),
                                "net": _np(self.nets[kf]).astype(np.float16),
                                "inp": _np(self.inps[kf]).astype(np.float16),
                                "kf": np.int64(kf), "fid": np.int64(fid)})
                    P.dense_files["feat"] += 1
            return r
        return f

    def m_distance(orig):
        def f(self, *a, **k):
            d = orig(self, *a, **k)
            if P.in_update and torch.is_tensor(d) and d.numel() == 1:
                P.dist_last = d
            return d
        return f

    def m_normalize(orig):
        def f(self, *a, **k):
            with P.cb("normalize"):
                s = float(self.disps[:self.counter.value].mean().item())
                P.emit("normalize", scale=s)
            return orig(self, *a, **k)
        return f

    def m_ba(orig):
        def f(self, target, weight, eta, ii, jj, t0=1, t1=None, itrs=2, lm=1e-4, ep=0.1, motion_only=False):
            g = P.cur_graph()
            P.call += 1
            it = P.iter
            P.iter += 1
            if P.phase.startswith("backend"):
                P.step = it
            with P.cb("ba_pre", g):
                pre = P.ba_pre(self, g, target, weight, eta, ii, jj, t0, t1, itrs, motion_only, P.call, it)
            r = orig(self, target, weight, eta, ii, jj, t0, t1, itrs, lm, ep, motion_only)
            with P.cb("ba_post", g):
                P.ba_post(self, pre)
            return r
        return f

    _wrap(DV, "__init__", m_dv_init)
    _wrap(DV, "append", m_append)
    _wrap(DV, "distance", m_distance)
    _wrap(DV, "normalize", m_normalize)
    _wrap(DV, "ba", m_ba)

    # --- MotionFilter / UpdateModule
    def m_mf_track(orig):
        def f(self, tstamp, *a, **k):
            n0 = int(P.video.counter.value)
            P.in_mf, P.mf_flow, P.pending_kfadd = True, None, []
            try:
                r = orig(self, tstamp, *a, **k)
            finally:
                P.in_mf = False
            with P.cb("frame_in"):
                accepted = int(P.video.counter.value) > n0
                flow = P.mf_flow
                if flow is not None and (flow > self.thresh) != accepted:
                    P.checks["frame_in_flow_vs_accepted"] += 1
                if flow is None and n0 > 0:
                    P.checks["frame_in_missing_flow"] += 1
                P.emit("frame_in", fid=int(tstamp), flow_mean=flow, thresh=float(self.thresh), accepted=bool(accepted))
                if len(P.pending_kfadd) != int(accepted):
                    P.checks["kf_add_vs_accepted"] += 1
                for e in P.pending_kfadd:
                    P.emit("kf_add", **e)
                P.pending_kfadd = []
            return r
        return f

    def m_um_forward(orig):
        def f(self, net, inp, corr, *a, **k):
            if not P.in_mf and P.want_corr and P.corr_cap is None:
                ii = a[1] if len(a) > 1 else k.get("ii")
                jj = a[2] if len(a) > 2 else k.get("jj")
                if ii is not None:
                    with P.cb("corr"):
                        fids = P.fids_all()
                        P.corr_cap = (_np(corr[0, :4]).astype(np.float16),
                                      np.array([fids[i] for i in _np(ii[:4])], np.int64),
                                      np.array([fids[j] for j in _np(jj[:4])], np.int64))
            out = orig(self, net, inp, corr, *a, **k)
            if P.in_mf:
                # same expression, same (autocast) context as MotionFilter.track
                with P.cb("mf_flow"):
                    P.mf_flow = float(out[1].norm(dim=-1).mean().item())
            return out
        return f

    _wrap(MF, "track", m_mf_track)
    _wrap(UM, "forward", m_um_forward)

    # --- FactorGraph
    def m_add_factors(orig):
        def f(self, ii, jj, remove=False):
            P.gid(self)
            n0 = int(self.ii.shape[0])
            frame = {"removed": 0}
            P.ctx += [("graph", self), ("reason", "max_factors")]
            P.addf_stack.append(frame)
            try:
                r = orig(self, ii, jj, remove)
            finally:
                P.ctx.pop()
                P.ctx.pop()
                P.addf_stack.pop()
            k = int(self.ii.shape[0]) - (n0 - frame["removed"])
            if k > 0:
                with P.cb("edge_add", self):
                    fids = P.fids_all()
                    src = P.ctx_value("src", "filler" if P.phase == "filler" else "direct")
                    P.emit("edge_add", gid=P.gid(self), edges=P.edge_fids(self.ii[-k:], self.jj[-k:], fids),
                           source=src)
            return r
        return f

    def m_rm_factors(orig):
        def f(self, mask, store=False):
            reason = P.ctx_value("reason", "unknown")
            with P.cb("edge_rm", self):
                if reason == "kf_removed" and P.rmkf_edges is not None:
                    edges = P.rmkf_edges
                    if int(torch.as_tensor(mask).sum().item()) != len(edges):
                        P.checks["kf_removed_edge_count"] += 1
                else:
                    edges = P.edge_fids(self.ii[mask], self.jj[mask], P.fids_all())
                if edges:
                    P.emit("edge_rm", gid=P.gid(self), edges=edges, reason=reason, store=bool(store))
            if P.addf_stack and reason == "max_factors":
                P.addf_stack[-1]["removed"] += len(edges)
            return orig(self, mask, store)
        return f

    def m_rm_keyframe(orig):
        def f(self, ix):
            with P.cb("kf_remove", self):
                fids = P.fids_all()
                m = (self.ii == ix) | (self.jj == ix)
                edges = P.edge_fids(self.ii[m], self.jj[m], fids)
                dist = float(P.dist_last.item()) if (P.dist_last is not None and P.in_update) else None
                P.emit("kf_remove", fid=int(fids[ix]), kf=int(ix), dist=dist, thresh=2.0 * P.keyframe_thresh)
                P.removed_fids.add(int(fids[ix]))
            P.rmkf_edges = edges
            P.ctx += [("graph", self), ("reason", "kf_removed")]
            try:
                return orig(self, ix)
            finally:
                P.ctx.pop()
                P.ctx.pop()
                P.rmkf_edges = None
        return f

    def m_ctx(tag_kind, tag_val):
        def make(orig):
            def f(self, *a, **k):
                P.gid(self)
                P.ctx += [("graph", self), (tag_kind, tag_val)]
                try:
                    return orig(self, *a, **k)
                finally:
                    P.ctx.pop()
                    P.ctx.pop()
            return f
        return make

    def m_update(orig):
        def f(self, *a, **k):
            P.gid(self)
            P.ctx.append(("graph", self))
            P.want_corr = P.dense and (P.phase == "init" or (P.phase == "frontend" and P.step % 20 == 0))
            try:
                return orig(self, *a, **k)
            finally:
                P.ctx.pop()
                P.want_corr = False
        return f

    def m_update_lowmem(orig):
        def f(self, *a, **k):
            steps = k.get("steps", a[5] if len(a) > 5 else 8)
            P.gid(self)
            if P.phase.startswith("backend"):
                with P.cb("backend", self):
                    P.emit("backend", gid=P.gid(self), steps=int(steps), n_edges=int(self.ii.shape[0]))
                    P.snapshot(f"{P.phase}_pre")
            P.ctx.append(("graph", self))
            P.want_corr = P.dense
            P.iter = 0
            try:
                r = orig(self, *a, **k)
            finally:
                P.ctx.pop()
                P.want_corr = False
            P.flush_pending_dense()
            P.step = -1
            return r
        return f

    _wrap(FG, "add_factors", m_add_factors)
    _wrap(FG, "rm_factors", m_rm_factors)
    _wrap(FG, "rm_keyframe", m_rm_keyframe)
    _wrap(FG, "filter_edges", m_ctx("reason", "bad"))
    _wrap(FG, "clear_edges", m_ctx("reason", "clear"))
    _wrap(FG, "add_neighborhood_factors", m_ctx("src", "neighborhood"))
    _wrap(FG, "add_proximity_factors", m_ctx("src", "proximity"))
    _wrap(FG, "update", m_update)
    _wrap(FG, "update_lowmem", m_update_lowmem)

    # --- frontend
    def m_initialize(orig):
        def f(self, *a, **k):
            P.phase, P.step, P.iter = "init", -1, 0
            P.ctx.append(("reason", "init_warmup"))
            try:
                r = orig(self, *a, **k)
            finally:
                P.ctx.pop()
            P.flush_pending_dense()
            with P.cb("stage"):
                P.snapshot("init_done")
            P.phase = "frontend"
            return r
        return f

    def m_fe_update(orig):
        def f(self, *a, **k):
            P.phase, P.step, P.iter = "frontend", P.n_update, 0
            P.n_update += 1
            P.keyframe_thresh = float(self.keyframe_thresh)
            P.ctx.append(("reason", "age"))
            P.in_update, P.dist_last = True, None
            try:
                return orig(self, *a, **k)
            finally:
                P.ctx.pop()
                P.in_update, P.dist_last = False, None
        return f

    _wrap(FE, "_initialize", m_initialize)
    _wrap(FE, "_update", m_fe_update)

    # --- terminate / backend / filler
    def m_terminate(orig):
        def f(self, *a, **k):
            with P.cb("stage"):
                P.snapshot("frontend_end")
            return orig(self, *a, **k)
        return f

    def m_backend(orig):
        def f(self, *a, **k):
            P.n_backend += 1
            P.phase, P.step, P.iter = f"backend{P.n_backend}", -1, 0
            r = orig(self, *a, **k)
            P.step = -1
            with P.cb("stage"):
                P.snapshot(f"{P.phase}_end")
            return r
        return f

    def m_filler_call(orig):
        def f(self, *a, **k):
            P.phase, P.step, P.fill_batch = "filler", -1, -1
            return orig(self, *a, **k)
        return f

    def m_fill(orig):
        def f(self, tstamps, images, intrinsics):
            P.fill_batch += 1
            P.step, P.iter = P.fill_batch, 0
            with P.cb("fill"):
                v = self.video
                N = int(v.counter.value)
                ts = _np(v.tstamp[:N])
                kf = np.rint(ts.astype(np.float64)).astype(np.int64)
                anchors = []
                for t in tstamps:
                    t0 = int((ts <= t).sum()) - 1
                    t1 = t0 + 1 if t0 < N - 1 else t0
                    anchors.append([int(kf[t0]), int(kf[t1])])
                P.emit("fill", batch=P.fill_batch, fids=[int(t) for t in tstamps], anchor_fids=anchors)
            ret = orig(self, tstamps, images, intrinsics)
            with P.cb("fill_post"):
                P.fill_fid.extend(int(t) for t in tstamps)
                P.fill_final.append(_np(ret[0].data).astype(np.float32).copy())
            return ret
        return f

    _wrap(DR, "terminate", m_terminate)
    _wrap(BE, "__call__", m_backend)
    _wrap(TF, "__call__", m_filler_call)
    _wrap(TF, "_PoseTrajectoryFiller__fill", m_fill)
    return P
