"""T-005 figures: frontend intermediate quantities from the T-004 L1 dump (V1_01_easy) + epipolar error maps.
CPU only, read-only on results/T-004. Writes research/tickets/T-005/figures/*.png and index.html.
Run after scripts/T-005_analyze.py (needs results/T-005/epipolar/*.npz and research/tickets/T-005/metrics.json).
"""
import html
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import hsv_to_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "droid_probe"))
import gt  # noqa: E402

T = "T-005"
SEQ = "V1_01_easy"
PROBE = ROOT / "results" / "T-004" / "probe_r0" / "probe"
DENSE = PROBE / "dense"
EPI = ROOT / "results" / T / "epipolar"
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
DPI = 90
CAPTIONS = []  # (file, title, text)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def save(fig, name, title, text):
    fig.savefig(FIG / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    CAPTIONS.append((name, title, text))
    log("saved", name, f"{(FIG / name).stat().st_size / 1024:.0f} KB")


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------- input images ----------------
IMG_NS = gt.image_ns_list(SEQ)
_MAP = cv2.initUndistortRectifyMap(gt.K_L, gt.D_L, gt.R_L, gt.P_L[:3, :3], (752, 480), cv2.CV_32F)


def load_input_image(fid):
    """Network input of frame fid as RGB uint8 [320,512,3], rebuilt like test_euroc.image_stream (remap + bilinear)."""
    p = ROOT / "data" / "euroc" / SEQ / "mav0" / "cam0" / "data" / f"{IMG_NS[int(fid)]}.png"
    im = cv2.remap(cv2.imread(str(p)), _MAP[0], _MAP[1], interpolation=cv2.INTER_LINEAR)
    im = cv2.resize(im, (512, 320), interpolation=cv2.INTER_LINEAR)
    return im[:, :, ::-1].copy()


def feat_image_rgb(z):
    im = np.transpose(z["image"], (1, 2, 0))
    return im[:, :, ::-1].copy() if str(z["image_channel_order"]).upper() == "BGR" else im


def flow_rgb(flow, maxmag):
    """flow [H,W,2] -> RGB, hue = direction, value = |flow| / maxmag (clipped)."""
    ang = (np.arctan2(flow[..., 1], flow[..., 0]) + np.pi) / (2 * np.pi)
    mag = np.clip(np.linalg.norm(flow, axis=-1) / max(maxmag, 1e-9), 0, 1)
    return hsv_to_rgb(np.stack([ang, np.ones_like(ang), mag], -1))


def wheel(ax):
    y, x = np.mgrid[-1:1:101j, -1:1:101j]
    rgb = flow_rgb(np.stack([x, y], -1), 1.0)
    rgb[np.hypot(x, y) > 1] = 1
    ax.imshow(rgb, extent=[-1, 1, 1, -1])
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("color wheel\n(x right, y down)", fontsize=7)


def wmedian(v, w):
    o = np.argsort(v)
    v, w = v[o], w[o]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, 0.5 * cw[-1])])


# ---------------- F1 ----------------
def fig_F1(feat_files):
    K_in = gt.intrinsics_input()
    K8 = gt.intrinsics_net()
    sel = [feat_files[i] for i in np.linspace(0, len(feat_files) - 1, 4).round().astype(int)]
    # check: rebuilt input image vs the image stored by the probe
    z0 = np.load(sel[0])
    diff = np.abs(load_input_image(int(z0["fid"])).astype(int) - feat_image_rgb(z0).astype(int))
    log(f"F1 check: rebuilt input vs probe image fid {int(z0['fid'])}: mean |diff| {diff.mean():.3f}, "
        f"p99 {np.percentile(diff, 99):.1f} (uint8 levels)")
    for f in sel:
        z = np.load(f)
        fid, kf = int(z["fid"]), int(z["kf"])
        im = feat_image_rgb(z)
        fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
        ax = axs[0]
        ax.imshow(im)
        for x in range(0, 513, 8):
            ax.axvline(x - 0.5, color="w", lw=0.3, alpha=0.35)
        for y in range(0, 321, 8):
            ax.axhline(y - 0.5, color="w", lw=0.3, alpha=0.35)
        ax.plot(K_in[2], K_in[3], "r+", ms=14, mew=2)
        ax.set_title(f"fid {fid} (kf {kf} when added), t = {IMG_NS[fid]} ns: network input 320x512, BGR->RGB for display",
                     fontsize=9)
        ax.text(4, 312, f"K_in = [fx {K_in[0]:.2f}, fy {K_in[1]:.2f}, cx {K_in[2]:.2f}, cy {K_in[3]:.2f}] px\n"
                        f"K8 = K_in/8 = [{K8[0]:.3f}, {K8[1]:.3f}, {K8[2]:.3f}, {K8[3]:.3f}] net px\n"
                        f"grid: 40 x 64 cells of 8 x 8 px (white lines); red + = principal point",
                fontsize=8, color="k", va="bottom", bbox=dict(fc="w", alpha=0.8, lw=0))
        ax.set_xlim(-0.5, 511.5); ax.set_ylim(319.5, -0.5)
        # zoom around the principal point, with net-px cell indices
        ax = axs[1]
        cx, cy = K_in[2], K_in[3]
        x0, y0 = int(cx // 8 * 8 - 48), int(cy // 8 * 8 - 32)
        ax.imshow(im, interpolation="nearest")
        for x in range(x0, x0 + 97, 8):
            ax.axvline(x - 0.5, color="y", lw=0.8)
        for y in range(y0, y0 + 65, 8):
            ax.axhline(y - 0.5, color="y", lw=0.8)
        for gx in range(x0 // 8, (x0 + 96) // 8):
            for gy in range(y0 // 8, (y0 + 64) // 8):
                if (gx + gy) % 2 == 0:
                    ax.text(gx * 8 + 3.5, gy * 8 + 3.5, f"{gx},{gy}", fontsize=5, color="c", ha="center", va="center")
        ax.plot(cx, cy, "r+", ms=16, mew=2)
        ax.set_xlim(x0 - 0.5, x0 + 95.5); ax.set_ylim(y0 + 63.5, y0 - 0.5)
        ax.set_title("zoom: 1/8 grid cells labelled (u,v) in net px; principal point (cx8, cy8) = "
                     f"({K8[2]:.2f}, {K8[3]:.2f})", fontsize=8)
        save(fig, f"F1_input_f{fid:06d}.png", f"F1 input frame fid {fid}",
             f"送进网络的输入帧（fid {fid}，加入时 kf {kf}）：按 test_euroc.py 的 R_l / P_l 矫正、双线性缩放到 320×512。"
             f"白线是 1/8 网格（40×64 个 8×8 像素格），红十字是主点。文字框给出输入分辨率内参 K_in 和 1/8 内参 K8 = K_in/8"
             f"（与 video.intrinsics 一致）。右图放大主点附近，格子标注网格坐标 (u,v)（net px）。")


# ---------------- F2 ----------------
def joint_pca(stack):
    """stack [N,128,40,64] -> (components [3,128], mean [128], explained ratio [3])."""
    X = stack.transpose(0, 2, 3, 1).reshape(-1, stack.shape[1]).astype(np.float64)
    mu = X.mean(0)
    C = np.cov((X - mu).T)
    ev, V = np.linalg.eigh(C)
    o = np.argsort(ev)[::-1]
    ev, V = ev[o], V[:, o]
    return V[:, :3].T, mu, ev[:3] / ev.sum()


def pca_rgb(feat, comp, mu, lo, hi):
    Y = np.einsum("kc,chw->hwk", comp, feat.astype(np.float64) - mu[:, None, None])
    return np.clip((Y - lo) / (hi - lo), 0, 1)


def pca_scale(stack, comp, mu):
    Y = np.einsum("kc,nchw->nhwk", comp, stack.astype(np.float64) - mu[None, :, None, None]).reshape(-1, 3)
    return np.percentile(Y, 1, axis=0), np.percentile(Y, 99, axis=0)


def fig_F2(feat_files):
    zs = [np.load(f) for f in feat_files]
    fids = [int(z["fid"]) for z in zs]
    stacks = {k: np.stack([z[k].astype(np.float32) for z in zs]) for k in ("fmap", "net", "inp")}
    pcas = {}
    for k, s in stacks.items():
        comp, mu, evr = joint_pca(s)
        lo, hi = pca_scale(s, comp, mu)
        nrm = np.linalg.norm(s, axis=1)
        pcas[k] = dict(comp=comp, mu=mu, evr=evr, lo=lo, hi=hi, nlo=np.percentile(nrm, 1), nhi=np.percentile(nrm, 99))
        log(f"F2 PCA {k}: joint fit on {len(zs)} keyframes x 2560 px, explained ratio {np.round(evr, 3).tolist()}")
    sel = np.linspace(0, len(zs) - 1, 6).round().astype(int)
    ext = [-0.5, 511.5, 319.5, -0.5]
    for i in sel:
        z, fid = zs[i], fids[i]
        im = feat_image_rgb(z)
        P = pcas["fmap"]
        fig, axs = plt.subplots(1, 3, figsize=(16, 3.9))
        axs[0].imshow(im); axs[0].set_title(f"input fid {fid}", fontsize=9)
        axs[1].imshow(pca_rgb(z["fmap"], P["comp"], P["mu"], P["lo"], P["hi"]), extent=ext, interpolation="nearest")
        axs[1].set_title(f"fnet (fmap, 128-d) PCA->RGB, joint PCA over {len(zs)} keyframes\n"
                         f"explained {P['evr'][0]:.2f}/{P['evr'][1]:.2f}/{P['evr'][2]:.2f}", fontsize=9)
        h = axs[2].imshow(np.linalg.norm(z["fmap"].astype(np.float32), axis=0), extent=ext, cmap="magma",
                          vmin=P["nlo"], vmax=P["nhi"], interpolation="nearest")
        axs[2].set_title("fmap L2 norm per pixel (shared color scale)", fontsize=9)
        plt.colorbar(h, ax=axs[2], fraction=0.03)
        for a in axs:
            a.set_xticks([]); a.set_yticks([])
        save(fig, f"F2_feat_pca_f{fid:06d}.png", f"F2 fnet features fid {fid}",
             f"fid {fid} 的 fnet 特征（fmap，128 维，40×64）。中图：在全部 {len(zs)} 个采样关键帧（kf 序号 % 10 == 0）上联合拟合的 PCA，"
             f"前三个主成分映射成 RGB（每个分量按全体像素的 1%/99% 分位归一化，所以不同帧颜色可比）。右图：逐像素特征范数，"
             f"色标在所有帧之间共用。")
        Pn, Pi = pcas["net"], pcas["inp"]
        fig, axs = plt.subplots(2, 3, figsize=(16, 7.6))
        axs[0, 0].imshow(im); axs[0, 0].set_title(f"input fid {fid}", fontsize=9)
        axs[0, 1].imshow(pca_rgb(z["net"], Pn["comp"], Pn["mu"], Pn["lo"], Pn["hi"]), extent=ext, interpolation="nearest")
        axs[0, 1].set_title(f"cnet 'net' (hidden state init, tanh) PCA->RGB\nexplained "
                            f"{Pn['evr'][0]:.2f}/{Pn['evr'][1]:.2f}/{Pn['evr'][2]:.2f}", fontsize=9)
        axs[0, 2].imshow(pca_rgb(z["inp"], Pi["comp"], Pi["mu"], Pi["lo"], Pi["hi"]), extent=ext, interpolation="nearest")
        axs[0, 2].set_title(f"cnet 'inp' (context, relu) PCA->RGB\nexplained "
                            f"{Pi['evr'][0]:.2f}/{Pi['evr'][1]:.2f}/{Pi['evr'][2]:.2f}", fontsize=9)
        ax = axs[1, 0]
        xs = np.arange(3)
        for j, (k, c) in enumerate((("fmap", "C0"), ("net", "C1"), ("inp", "C2"))):
            ax.bar(xs + 0.27 * (j - 1), pcas[k]["evr"], width=0.27, color=c, label=k)
        ax.set_xticks(xs); ax.set_xticklabels(["PC1", "PC2", "PC3"]); ax.legend(fontsize=8)
        ax.set_title("explained variance ratio of the joint PCAs", fontsize=9)
        for col, (k, P) in zip((1, 2), (("net", Pn), ("inp", Pi))):
            h = axs[1, col].imshow(np.linalg.norm(z[k].astype(np.float32), axis=0), extent=ext, cmap="magma",
                                   vmin=P["nlo"], vmax=P["nhi"], interpolation="nearest")
            axs[1, col].set_title(f"{k} L2 norm per pixel (shared color scale)", fontsize=9)
            plt.colorbar(h, ax=axs[1, col], fraction=0.03)
        for a in list(axs[0]) + [axs[1, 1], axs[1, 2]]:
            a.set_xticks([]); a.set_yticks([])
        save(fig, f"F2_ctx_pca_f{fid:06d}.png", f"F2 cnet features fid {fid}",
             f"fid {fid} 的 cnet 输出：net（GRU 隐状态初值，tanh）和 inp（上下文特征，relu），各自在全部采样关键帧上联合拟合 PCA 后"
             f"映射成 RGB（颜色跨帧可比）；下排是逐像素范数（共用色标）和三组 PCA 的解释方差比例。")


# ---------------- F3 ----------------
def fig_F3(ev, summ):
    fin = [e for e in ev if e["type"] == "frame_in"]
    kfr = [e for e in ev if e["type"] == "kf_remove"]
    thr = fin[0]["thresh"]
    fid = np.array([e["fid"] for e in fin])
    fl = np.array([np.nan if e["flow_mean"] is None else e["flow_mean"] for e in fin], float)
    acc = np.array([bool(e["accepted"]) for e in fin])
    mism = int(np.sum((fl > thr) != acc) - np.isnan(fl).sum())
    log(f"F3: {len(fin)} frames, accepted {acc.sum()}, (flow>thresh) vs accepted mismatches (excl. first frame): {mism}")
    fig, axs = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ax = axs[0]
    ax.scatter(fid[~acc], fl[~acc], s=5, c="0.6", marker="x", lw=0.6, label=f"rejected ({(~acc).sum()})")
    ax.scatter(fid[acc], fl[acc], s=9, c="tab:green", label=f"accepted -> new keyframe ({acc.sum()})")
    ax.axhline(thr, color="r", ls="--", lw=1.2, label=f"thresh = {thr}")
    ax.set_yscale("log")
    ax.set_ylabel("flow_mean (net px)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"MotionFilter: mean flow of each input frame (stride 2) vs threshold; accept rate "
                 f"{summ['mf_accept_rate']:.4f}, median flow {summ['mf_flow_median']:.3f} net px", fontsize=10)
    for e in kfr:
        ax.axvline(e["fid"], color="tab:purple", lw=0.3, alpha=0.25)
    ax = axs[1]
    kf_fid = np.array([e["fid"] for e in kfr])
    dist = np.array([e["dist"] for e in kfr])
    kth = kfr[0]["thresh"] if kfr else np.nan
    ax.scatter(kf_fid, dist, s=10, c="tab:purple", label=f"kf_remove events ({len(kfr)})")
    ax.axhline(kth, color="r", ls="--", lw=1.2, label=f"2 x keyframe_thresh = {kth}")
    ax.set_xlabel("fid (input frame id)")
    ax.set_ylabel("video.distance")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("frontend keyframe removal: distance between kf t1-3 and t1-2 at removal (removed when dist < thresh); "
                 "purple lines above mark the removed fids", fontsize=10)
    save(fig, "F3_motion_filter.png", "F3 motion filter and keyframe removal",
         f"上图：每个输入帧（stride 2，共 {len(fin)} 帧）的 flow_mean（MotionFilter 里 delta 范数的均值，对数轴）与阈值 {thr}；"
         f"绿点 = 接收（成为新关键帧），灰叉 = 拒绝。接收率 {summ['mf_accept_rate']:.4f}，光流中位数 {summ['mf_flow_median']:.3f} net px。"
         f"下图：前端删除关键帧的事件（{len(kfr)} 次），纵轴是删除时 video.distance 的值，红线是 2×keyframe_thresh = {kth}；"
         f"上图的紫色竖线标出被删除的 fid。")


# ---------------- F4 ----------------
def corr_window(c, level, ordering):
    v = c[level * 49:(level + 1) * 49]
    return v.reshape(7, 7).T if ordering == "x_major" else v.reshape(7, 7)


def corr_ordering_check(calls):
    """Which 7x7 flattening matches the update operator's delta? Pearson correlation between the sub-pixel centroid of
    the level-0 window (3x3 around the centre) and delta x / delta y, over confident pixels of the stored corr edges."""
    cen = {"x_major": [], "y_major": []}
    dl = []
    for call in calls:
        cz, uz = np.load(DENSE / f"corr_{call:06d}.npz"), np.load(DENSE / f"upd_{call:06d}.npz")
        for k in range(4):
            m = np.where((uz["ii"] == cz["ii"][k]) & (uz["jj"] == cz["jj"][k]) & ~uz["is_inactive"])[0]
            if len(m) == 0:
                continue
            e = m[0]
            w = uz["weight"][e].mean(-1)
            ys, xs = np.where(w > 0.5)
            c = cz["corr"][k][:49].astype(np.float32)[:, ys, xs]  # level 0, [49, n]
            dl.append(uz["delta"][e][ys, xs])
            for o in cen:
                win = c.reshape(7, 7, -1).transpose(1, 0, 2) if o == "x_major" else c.reshape(7, 7, -1)  # [iy, ix, n]
                sub = win[2:5, 2:5]
                sub = sub - sub.min(axis=(0, 1), keepdims=True)
                tot = sub.sum(axis=(0, 1)) + 1e-9
                off = np.array([-1.0, 0.0, 1.0])
                cx = (sub * off[None, :, None]).sum(axis=(0, 1)) / tot
                cy = (sub * off[:, None, None]).sum(axis=(0, 1)) / tot
                cen[o].append(np.stack([cx, cy], 1))
    dl = np.concatenate(dl)
    res = {}
    for o in cen:
        cc = np.concatenate(cen[o])
        rx = float(np.corrcoef(cc[:, 0], dl[:, 0])[0, 1])
        ry = float(np.corrcoef(cc[:, 1], dl[:, 1])[0, 1])
        res[o] = dict(r_x=round(rx, 3), r_y=round(ry, 3), n=int(len(cc)))
    log("F4 corr layout check (corr. of level-0 window centroid with delta, confident pixels):", res)
    return max(res, key=lambda o: res[o]["r_x"] + res[o]["r_y"])


def fig_F4(calls, ordering):
    for call in calls:
        cz, uz = np.load(DENSE / f"corr_{call:06d}.npz"), np.load(DENSE / f"upd_{call:06d}.npz")
        best = None
        for k in range(4):
            m = np.where((uz["ii"] == cz["ii"][k]) & (uz["jj"] == cz["jj"][k]) & ~uz["is_inactive"])[0]
            if len(m):
                w = uz["weight"][m[0]].mean(-1)
                sc = float(np.sum(w > 0.5))
                if best is None or sc > best[0]:
                    best = (sc, k, m[0])
        _, k, e = best
        fi, fj = int(cz["ii"][k]), int(cz["jj"][k])
        w = uz["weight"][e].mean(-1)
        c1, d = uz["coords1"][e], uz["delta"][e]
        rng = np.random.default_rng(call)
        hi = np.argwhere(w > np.percentile(w, 97))
        inb = (c1[..., 0] >= 3) & (c1[..., 0] <= 60) & (c1[..., 1] >= 3) & (c1[..., 1] <= 36)
        lo = np.argwhere((w <= np.percentile(w[inb], 10)) & inb)
        q = [tuple(hi[i]) for i in rng.choice(len(hi), 3, replace=False)] + \
            [tuple(lo[i]) for i in rng.choice(len(lo), 3, replace=False)]
        fig = plt.figure(figsize=(14, 17))
        gs = fig.add_gridspec(8, 4, height_ratios=[2.2, 0.15] + [1] * 6, hspace=0.45, top=0.965)
        ai, aj = fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[0, 2:])
        ai.imshow(load_input_image(fi)); aj.imshow(load_input_image(fj))
        for n, (y, x) in enumerate(q):
            col = "lime" if n < 3 else "red"
            ai.plot(8 * x + 3.5, 8 * y + 3.5, "o", mfc="none", mec=col, ms=9, mew=2)
            ai.text(8 * x + 8, 8 * y, str(n), color=col, fontsize=10, weight="bold")
            px, py = c1[y, x]
            tx, ty = px + d[y, x, 0], py + d[y, x, 1]
            aj.plot(8 * px + 3.5, 8 * py + 3.5, "+", color=col, ms=10, mew=2)
            aj.plot(8 * tx + 3.5, 8 * ty + 3.5, "x", color="c", ms=8, mew=2)
            aj.text(8 * px + 8, 8 * py, str(n), color=col, fontsize=10, weight="bold")
        ai.set_title(f"frame i = fid {fi}: query pixels (green 0-2 high w, red 3-5 low w)", fontsize=9)
        aj.set_title(f"frame j = fid {fj}: + lookup centre coords1, cyan x = coords1 + delta", fontsize=9)
        for a in (ai, aj):
            a.set_xticks([]); a.set_yticks([])
            a.set_xlim(-0.5, 511.5); a.set_ylim(319.5, -0.5)
        for n, (y, x) in enumerate(q):
            cvec = cz["corr"][k][:, y, x].astype(np.float32)
            wins = [corr_window(cvec, l, ordering) for l in range(4)]
            vmin, vmax = min(wn.min() for wn in wins), max(wn.max() for wn in wins)
            for l in range(4):
                ax = fig.add_subplot(gs[2 + n, l])
                ax.imshow(wins[l], cmap="viridis", vmin=vmin, vmax=vmax, extent=[-3.5, 3.5, 3.5, -3.5])
                ax.plot(0, 0, "w+", ms=8, mew=1.5)
                dx, dy = d[y, x] / 2 ** l
                if abs(dx) <= 3.5 and abs(dy) <= 3.5:
                    ax.plot(dx, dy, "rx", ms=8, mew=2)
                ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3]); ax.tick_params(labelsize=6)
                if l == 0:
                    ax.set_ylabel(f"#{n} ({'high' if n < 3 else 'low'})\nw={w[y, x]:.2f}\npx ({x},{y})", fontsize=8)
                if n == 0:
                    ax.set_title(f"level {l} (1/{8 * 2 ** l} res), 7x7 window", fontsize=9)
        phase, step, it = str(uz["phase"]), int(uz["step"]), int(uz["iter"])
        fig.suptitle(f"F4 correlation lookup, BA call {call} ({phase} step {step} iter {it}), edge {fi} -> {fj}: "
                     f"4-level pyramid x 7x7 window around coords1 (white +); red x = delta / 2^level", fontsize=10, y=0.995)
        save(fig, f"F4_corr_c{call:06d}.png", f"F4 correlation windows call {call}",
             f"BA 调用 {call}（{phase} step {step} iter {it}）里边 {fi}→{fj} 的相关特征（corr npz 是该步第一次调用更新算子时前 4 条边）。"
             f"上排：帧 i 上选的查询像素（绿 = 置信度最高的 3%；红 = 查找位置在帧 j 内部的像素里置信度最低的 10%；各随机取 3 个）；帧 j 上的 + 是查找中心 coords1"
             f"（当前位姿和深度下的重投影），青色 x 是网络修正后的 p* = coords1 + delta。下面每行是一个查询像素在 4 层金字塔上的 7×7 "
             f"相关窗口（同一行共用色标），白 + 是窗口中心，红 x 是 delta/2^level。窗口的展开顺序（{ordering}）由数据确定："
             f"高置信度像素的 0 层峰值方向与 delta 方向一致的比例更高（见 figures.log）。")


# ---------------- F5 ----------------
def fig_F5_update(steps):
    upd_files = sorted(DENSE.glob("upd_*.npz"))
    by_step = defaultdict(list)
    for f in upd_files:
        z = np.load(f)
        if str(z["phase"]) == "frontend":
            by_step[int(z["step"])].append((int(z["iter"]), f))
    for step in steps:
        its = sorted(by_step[step])
        zs = [np.load(f) for _, f in its]
        z0 = zs[0]
        act = np.where(~z0["is_inactive"])[0]
        dm = np.array([np.linalg.norm(z0["delta"][e], axis=-1).mean() for e in act])
        e = int(act[np.argmax(dm)])
        fi, fj = int(z0["ii"][e]), int(z0["jj"][e])
        for z in zs[1:]:
            assert int(z["ii"][e]) == fi and int(z["jj"][e]) == fj
        flows = [z["coords1"][e] - z["coords0"] for z in zs]
        fmax = max(np.percentile(np.linalg.norm(f, axis=-1), 99) for f in flows)
        dmax = max(np.percentile(np.linalg.norm(z["delta"][e], axis=-1), 99) for z in zs)
        damp_all = [z["damping"][list(z["damping_fid"]).index(fi)] for z in zs]
        disp_all = [z["disp_before"][list(z["damping_fid"]).index(fi)] for z in zs]
        dlo, dhi = np.percentile(np.concatenate([d.ravel() for d in damp_all]), [1, 99])
        plo, phi = np.percentile(np.concatenate([d.ravel() for d in disp_all]), [1, 99])
        n = len(zs)
        fig, axs = plt.subplots(n, 5, figsize=(19, 2.75 * n + 0.6))
        for r, (z, (it, f)) in enumerate(zip(zs, its)):
            w = z["weight"][e].mean(-1)
            dl = z["delta"][e]
            axs[r, 0].imshow(flow_rgb(flows[r], fmax), interpolation="nearest")
            dmax_r = max(float(np.percentile(np.linalg.norm(dl, axis=-1), 99)), 1e-3)
            axs[r, 1].imshow(flow_rgb(dl, dmax_r), interpolation="nearest")
            h2 = axs[r, 2].imshow(w, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            h3 = axs[r, 3].imshow(np.log10(damp_all[r]), cmap="cividis", vmin=np.log10(dlo), vmax=np.log10(dhi),
                                  interpolation="nearest")
            h4 = axs[r, 4].imshow(disp_all[r], cmap="plasma", vmin=plo, vmax=phi, interpolation="nearest")
            call = int(f.stem.split("_")[1])
            axs[r, 0].set_ylabel(f"iter {it}\ncall {call}", fontsize=9)
            axs[r, 0].set_title(f"flow coords1-coords0 (max {fmax:.1f} net px)" if r == 0 else
                                f"|flow| mean {np.linalg.norm(flows[r], axis=-1).mean():.2f}", fontsize=8)
            axs[r, 1].set_title(f"delta (row max {dmax_r:.2f}); mean |delta| {np.linalg.norm(dl, axis=-1).mean():.3f}",
                                fontsize=8)
            axs[r, 2].set_title(f"confidence w (mean of 2); mean {w.mean():.3f}", fontsize=8)
            axs[r, 3].set_title(f"damping eta of frame {fi} (log10)", fontsize=8)
            axs[r, 4].set_title(f"inverse depth (disp) of frame {fi} before BA", fontsize=8)
            for a in axs[r]:
                a.set_xticks([]); a.set_yticks([])
            if r == 0:
                for h, a in ((h2, axs[r, 2]), (h3, axs[r, 3]), (h4, axs[r, 4])):
                    plt.colorbar(h, ax=a, fraction=0.03)
        wax = fig.add_axes([0.005, 0.92, 0.05, 0.06])
        wheel(wax)
        fig.suptitle(f"F5 update operator within frontend step {step}: edge {fi} -> {fj} (active edge with the largest "
                     f"mean |delta| at iter 0), {n} iterations (= BA calls)", fontsize=11)
        save(fig, f"F5_update_step{step:03d}.png", f"F5 update iterations step {step}",
             f"前端 step {step} 内的 {n} 次迭代（每次 = 一次更新算子 + 一次 BA），边 {fi}→{fj}（iter 0 时平均 |delta| 最大的活动边）。"
             f"列：光流 coords1−coords0（色轮：色相 = 方向，亮度 = 幅值，各行共用最大值）、修正量 delta（同样的色轮，每行按本行 99% 分位归一化）、"
             f"置信度 w（weight 两个分量的均值）、帧 {fi} 的阻尼 eta（实际传给 BA 的 0.2·damping+EP，log10）、帧 {fi} 在 BA 前的逆深度。")


def fig_F5_convergence(ev, summ):
    steps = defaultdict(list)
    for e in ev:
        if e["type"] == "update" and e["phase"] == "frontend":
            steps[e["step"]].append((e["iter"], e["delta_mean"], e["weight_mean"]))
    maxit = max(len(v) for v in steps.values())
    D = np.full((len(steps), maxit), np.nan)
    W = np.full_like(D, np.nan)
    for r, v in enumerate(steps.values()):
        for it, dm, wm in sorted(v):
            D[r, it], W[r, it] = dm, wm
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, M, name in ((axs[0], D, "delta_mean (net px)"), (axs[1], W, "weight_mean")):
        x = np.arange(maxit)
        n = np.sum(np.isfinite(M), 0)
        med = np.nanmedian(M, 0)
        q1, q3 = np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0)
        rng = np.random.default_rng(0)
        for r in rng.choice(len(M), min(40, len(M)), replace=False):
            ax.plot(x, M[r], color="0.75", lw=0.5)
        ax.fill_between(x, q1, q3, color="tab:blue", alpha=0.3, label="IQR (25-75%)")
        ax.plot(x, med, "o-", color="tab:blue", label="median over steps")
        for xi, ni in zip(x, n):
            ax.text(xi, med[xi], f" n={ni}", fontsize=7, va="bottom")
        ax.set_xticks(x)
        ax.set_xlabel("iteration in the step (3 + 2 if the keyframe is kept)")
        ax.set_ylabel(name)
        ax.legend(fontsize=8)
        if M is D:
            ax.set_yscale("log")
    axs[0].set_title(f"delta_mean per iteration, {len(steps)} frontend steps (gray: 40 random steps); "
                     f"last < first in {summ['upd_delta_decrease_frac']:.4f} of steps", fontsize=9)
    axs[1].set_title("weight_mean per iteration", fontsize=9)
    save(fig, "F5_convergence.png", "F5 convergence of the update operator",
         f"所有 {len(steps)} 个前端 step 内，delta_mean（更新算子修正量的平均幅值，对数轴）和 weight_mean 随迭代次数的变化：蓝线是各 step 的中位数，"
         f"蓝带是 IQR，灰线是随机 40 个 step。每个 step 先跑 iters1 = 3 次；关键帧保留时再跑 iters2 = 2 次，所以 iter 3、4 的样本只来自"
         f"保留关键帧的 step（n 标在点旁）。最后一次 delta_mean 小于第一次的 step 比例 = {summ['upd_delta_decrease_frac']:.4f}。")


# ---------------- F6 ----------------
def fig_F6_maps(summ):
    files = sorted(EPI.glob("*.npz"))
    meta = []
    for f in files:
        z = np.load(f)
        meta.append((f, str(z["phase"]), int(z["step"]), int(z["iter"])))
    picks = []
    want = [("frontend", False, 160), ("frontend", True, 320), ("init", False, -1), ("backend2", False, None)]
    for ph, inactive, step in want:
        cand = [m for m in meta if m[1] == ph and (step is None or m[2] == step)]
        if not cand:
            continue
        f = cand[-1][0]
        z = np.load(f)
        ok = np.where(z["valid_edge"] & (z["is_inactive"] == inactive))[0]
        if len(ok) == 0:
            continue
        w = z["weight"].mean(-1)
        score = [(np.sum(w[e] > 0.5) * min(z["baseline_m"][e], 0.3), e) for e in ok]
        picks.append((f, max(score)[1], inactive))
    for f, e, inactive in picks:
        z = np.load(f)
        call = int(z["call"])
        fi, fj = int(z["ii"][e]), int(z["jj"][e])
        w = z["weight"][e].mean(-1)
        dp, dn = z["dist_pos"][e], z["dist_neg"][e]
        m = w > 0.5
        mp = wmedian(dp[m], w[m]) if m.any() else np.nan
        mn = wmedian(dn[m], w[m]) if m.any() else np.nan
        im = load_input_image(fi)
        ext = [-0.5, 511.5, 319.5, -0.5]
        fig, axs = plt.subplots(1, 3, figsize=(18, 4.3))
        for ax, dist, vmax, name in ((axs[0], dp, 2.0, "dist_pos (correct extrinsics)"),
                                     (axs[1], dn, 10.0, "dist_neg (negative control, T_BC0 = I)")):
            ax.imshow(im)
            ov = np.ma.array(dist, mask=~m)
            h = ax.imshow(ov, cmap="turbo", vmin=0, vmax=vmax, alpha=0.6, extent=ext, interpolation="nearest")
            plt.colorbar(h, ax=ax, fraction=0.03, label="net px")
            ax.set_title(f"{name}; pixels with w > 0.5 only\nweighted median {mp if ax is axs[0] else mn:.3f} net px",
                         fontsize=9)
        h = axs[2].imshow(w, cmap="viridis", vmin=0, vmax=1, extent=ext, interpolation="nearest")
        plt.colorbar(h, ax=axs[2], fraction=0.03)
        axs[2].set_title("confidence w (mean of 2 components)", fontsize=9)
        for a in axs:
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"F6 epipolar error of p*: BA call {call} ({str(z['phase'])} step {int(z['step'])} iter "
                     f"{int(z['iter'])}), {'inactive' if inactive else 'active'} edge {fi} -> {fj}, GT baseline "
                     f"{z['baseline_m'][e]:.3f} m; overlaid on frame i", fontsize=10)
        save(fig, f"F6_epipolar_map_c{call:06d}_e{e:03d}.png", f"F6 epipolar map call {call} edge {fi}->{fj}",
             f"BA 调用 {call}（{str(z['phase'])} step {int(z['step'])}）的{'非活动' if inactive else '活动'}边 {fi}→{fj}"
             f"（GT 基线 {z['baseline_m'][e]:.3f} m）。左：网络修正后的对应点 p* 到 GT 对极线的距离 dist_pos（正确外参），"
             f"按像素 p_i 画在帧 {fi} 的输入图上，只显示权重 > 0.5 的像素，色标 0–2 net px；中：阴性对照 dist_neg（T_BC0 换成单位阵），"
             f"色标 0–10 net px；右：置信度 w。标题里是这条边的加权中位数。")


def fig_F6_hist(summ):
    files = sorted(EPI.glob("*.npz"))
    vp, vn, ww = [], [], []
    for f in files:
        z = np.load(f)
        w = z["weight"].mean(-1)
        keep = (w > 0.5) & np.isfinite(z["dist_pos"]) & np.isfinite(z["dist_neg"]) & z["valid_edge"][:, None, None]
        vp.append(z["dist_pos"][keep]); vn.append(z["dist_neg"][keep]); ww.append(w[keep])
    vp, vn, ww = map(np.concatenate, (vp, vn, ww))
    bins = np.logspace(-4, 2.5, 140)
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.8))
    ax = axs[0]
    wn = ww.astype(np.float64) / ww.sum()
    ax.hist(np.clip(vp, 1e-4, None), bins=bins, weights=wn, histtype="stepfilled", alpha=0.5,
            color="tab:blue", label="dist_pos (correct extrinsics)")
    ax.hist(np.clip(vn, 1e-4, None), bins=bins, weights=wn, histtype="stepfilled", alpha=0.5,
            color="tab:red", label="dist_neg (T_BC0 = I)")
    ax.set_xscale("log")
    for v, c, ls, lab in ((summ["epi_pos_median_netpx"], "tab:blue", "-", "weighted median pos"),
                          (summ["epi_neg_median_netpx"], "tab:red", "-", "weighted median neg"),
                          (0.5, "k", ":", "support threshold 0.5"), (2.0, "k", "--", "refute threshold 2.0")):
        ax.axvline(v, color=c, ls=ls, lw=1.3, label=f"{lab} ({v:.3f})")
    ax.set_xlabel("epipolar distance (net px)")
    ax.set_ylabel("fraction of total weight per log-spaced bin")
    ax.legend(fontsize=7)
    ax.set_title(f"weighted histograms over {summ['n_pixels_epi']} pixels (w > 0.5, {summ['n_edges_epi']} valid edges "
                 f"in {summ['n_upd_files']} upd calls)", fontsize=9)
    ax = axs[1]
    for v, c, lab in ((vp, "tab:blue", "dist_pos"), (vn, "tab:red", "dist_neg")):
        o = np.argsort(v)
        cw = np.cumsum(ww[o].astype(np.float64))
        idx = np.r_[np.arange(0, len(o), 50), len(o) - 1]
        ax.plot(v[o][idx], (cw / cw[-1])[idx], color=c, label=lab)
    ax.set_xscale("log")
    ax.axhline(0.5, color="0.5", lw=0.8)
    ax.axvline(0.5, color="k", ls=":", lw=1)
    ax.axvline(2.0, color="k", ls="--", lw=1)
    ax.set_xlim(1e-3, 3e2)
    ax.set_xlabel("epipolar distance (net px)")
    ax.set_ylabel("weighted CDF")
    ax.legend(fontsize=8)
    ax.set_title(f"weighted CDF; ratio of medians neg/pos = {summ['epi_ratio']:.2f}", fontsize=9)
    save(fig, "F6_epipolar_hist.png", "F6 epipolar error histograms",
         f"所有 L1 采样 upd 调用（{summ['n_upd_files']} 个）里有效边（GT 基线 ≥ 0.02 m 且两帧都有 GT）上、权重 > 0.5 的像素"
         f"（共 {summ['n_pixels_epi']} 个），dist_pos（蓝）与阴性对照 dist_neg（红）的加权直方图（左，对数横轴）和加权累计分布（右）。"
         f"竖线：两者的加权中位数（{summ['epi_pos_median_netpx']:.3f} / {summ['epi_neg_median_netpx']:.3f} net px），以及判据阈值 "
         f"0.5 和 2.0 net px。")


def write_index(summ):
    order = ["F1", "F2_feat", "F2_ctx", "F3", "F4", "F5_update", "F5_conv", "F6_epipolar_map", "F6_epipolar_hist"]

    def key(c):
        n = c[0]
        for i, p in enumerate(order):
            if n.startswith(p.replace("F5_conv", "F5_convergence")):
                return (i, n)
        return (99, n)

    parts = ["<!DOCTYPE html><html lang='zh'><head><meta charset='utf-8'><title>T-005 figures</title>",
             "<style>body{font-family:sans-serif;max-width:1500px;margin:auto} img{max-width:100%;border:1px solid #ccc}"
             " .fig{margin-bottom:36px} p{line-height:1.5}</style></head><body>",
             "<h1>T-005（前端中间量可视化与对极误差）图表说明</h1>",
             "<p>数据：T-004 的 L1 导出 results/T-004/probe_r0（V1_01_easy，单目，probe L1）。图都由 scripts/T-005_figures.py 生成；"
             "对极误差来自 scripts/T-005_analyze.py 写出的 results/T-005/epipolar/*.npz。net px = 1/8 分辨率网格上的像素。</p>",
             f"<p>GT 读取：DROID-SLAM 自带的 GT txt 实际存的是 cam0 位姿（位置 = 相机中心，四元数列按 w x y z 读是世界→cam0 的旋转），"
             f"不是 probe_spec v1 第 3 节说的 IMU 机体位姿；gt.py 按实测约定解析后再按规范的链 T_WB·T_BC0·[R_l^T|0] 得到矫正左目相机位姿"
             f"（与 EuRoC 原始 IMU 真值对比，位置最大差 {summ['gtcheck_body_vs_euroc_csv_max_mm']:.2e} mm）。</p>",
             f"<p>汇总：dist_pos 加权中位数 {summ['epi_pos_median_netpx']:.3f} net px，dist_neg {summ['epi_neg_median_netpx']:.3f} net px，"
             f"比值 {summ['epi_ratio']:.2f}；运动滤波接收率 {summ['mf_accept_rate']:.4f}；delta 下降比例 {summ['upd_delta_decrease_frac']:.4f}。"
             f"另见 <a href=\"figures.log\">figures.log</a>。</p>"]
    for name, title, text in sorted(CAPTIONS, key=key):
        parts.append(f"<div class='fig'><h3>{html.escape(title)}</h3><p>{html.escape(text)}</p>"
                     f"<a href=\"{name}\"><img src=\"{name}\" loading=\"lazy\"></a></div>")
    parts.append("</body></html>")
    (FIG / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    summ = json.load(open(TD / "metrics.json", encoding="utf-8"))["summary"]
    ev = read_jsonl(PROBE / "events.jsonl")
    feat_files = sorted(DENSE.glob("feat_*.npz"))
    fig_F1(feat_files)
    fig_F2(feat_files)
    fig_F3(ev, summ)
    corr_calls = [600, 1192]
    ordering = corr_ordering_check([16, 88, 158, 230, 302, 374, 446, 600, 746, 1192, 1506])
    fig_F4(corr_calls, ordering)
    fig_F5_update([160, 200, 320])
    fig_F5_convergence(ev, summ)
    fig_F6_maps(summ)
    fig_F6_hist(summ)
    (FIG / "figures.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    write_index(summ)
    tot = sum(p.stat().st_size for p in TD.rglob("*") if p.is_file())
    print(f"ticket folder size {tot / 2 ** 20:.1f} MB")


if __name__ == "__main__":
    main()
