"""[T-002] Collect per-sequence status into research/tickets/T-002/metrics.json and draw contact sheets
(first / middle / last frame; EuRoC cam0+cam1, TUM rgb+depth) into research/tickets/T-002/intervention/<seq>.jpg.
usage: python -I scripts/T-002_eval.py"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TD = ROOT / "research" / "tickets" / "T-002"
STATUS = ROOT / "results" / "T-002" / "status"
MH = ["MH_01_easy", "MH_02_easy", "MH_03_medium", "MH_04_difficult", "MH_05_difficult"]
TUMS = [f"rgbd_dataset_freiburg1_{s}" for s in ["360", "desk", "desk2", "floor", "plant", "room", "rpy", "teddy", "xyz"]]
W = 320  # tile width


def list_from_txt(d, kind):
    """Image paths in the order listed by data.csv (EuRoC) or rgb.txt/depth.txt (TUM)."""
    if kind.startswith("cam"):
        lines = (d / kind / "data.csv").read_text(encoding="utf-8").splitlines()
        return [d / kind / "data" / ln.split(",")[1].strip() for ln in lines if ln.strip() and not ln.startswith("#")]
    lines = (d / f"{kind}.txt").read_text(encoding="utf-8").splitlines()
    return [d / ln.split()[1] for ln in lines if ln.strip() and not ln.startswith("#")]


def tile(p, depth=False):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        im = np.zeros((240, 320, 3), np.uint8)
        cv2.putText(im, "UNREADABLE", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    elif depth:
        m = np.clip(im.astype(np.float32) / 5000.0 / 5.0, 0, 1)  # TUM depth: 5000 units per meter, 0..5 m
        im = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        im[np.asarray(cv2.imread(str(p), cv2.IMREAD_UNCHANGED)) == 0] = 0
    elif im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    h = int(round(im.shape[0] * W / im.shape[1]))
    im = cv2.resize(im, (W, h), interpolation=cv2.INTER_AREA)
    cv2.putText(im, p.name, (4, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    return im


def sheet(seq):
    if seq.startswith("MH_"):
        d, kinds = ROOT / "data" / "euroc" / seq / "mav0", ["cam0", "cam1"]
    else:
        d, kinds = ROOT / "data" / "tum" / seq, ["rgb", "depth"]
    rows = []
    for k in kinds:
        ps = list_from_txt(d, k)
        idx = [0, len(ps) // 2, len(ps) - 1]
        row = np.hstack([tile(ps[i], depth=(k == "depth")) for i in idx])
        lab = np.zeros((22, row.shape[1], 3), np.uint8)
        cv2.putText(lab, f"{seq} {k}  frames {idx[0]}/{idx[1]}/{idx[2]} of {len(ps)}", (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.vstack([lab, row]))
    out = TD / "intervention" / f"{seq}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    runs = []
    for k, seq in enumerate(MH + TUMS):
        p = STATUS / f"{seq}.json"
        st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"status": "failed", "error": "no status file"}
        r = {"condition": "download", "run": k, "seq": seq, "status": st.get("status", "failed"),
             "n_images": st.get("n_images"), "bytes": st.get("bytes"), "source_url": st.get("source_url"),
             "attempts": st.get("attempts"), "chunk_retries": st.get("chunk_retries"), "checks": st.get("checks", {}),
             "download_s": round(st["t_end"] - st["t_start"], 1) if "t_end" in st else None}
        for key in ["n_cam0", "rows_cam0", "n_cam1", "rows_cam1", "n_rgb", "rows_rgb", "n_depth", "rows_depth", "gt_rows",
                    "expected_crc32", "final_url", "error", "attempt_errors"]:
            if key in st:
                r[key] = st[key]
        r["dir"] = f"data/euroc/{seq}" if seq.startswith("MH_") else f"data/tum/{seq}"
        runs.append(r)
        if r["status"] == "ok":
            sheet(seq)
    ok = [r for r in runs if r["status"] == "ok"]
    m = {"ticket": "T-002", "method": "download_integrity",
         "eval_cmd": "bash scripts/T-002_job.sh (python -I scripts/T-002_fetch.py <seq>) ; python -I scripts/T-002_eval.py",
         "runs": runs,
         "summary": {"n_ok": len(ok), "n_failed": len(runs) - len(ok),
                     "total_bytes": int(sum(r["bytes"] or 0 for r in runs)),
                     "total_gb": round(sum(r["bytes"] or 0 for r in runs) / 1e9, 2),
                     "n_images_total": int(sum(r["n_images"] or 0 for r in ok)),
                     "n_sequences_ok": len(ok),
                     "n_redownloaded": sum((r["attempts"] or 0) >= 2 for r in runs),
                     "redownloaded_seqs": [r["seq"] for r in runs if (r["attempts"] or 0) >= 2]}}
    (TD / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(m["summary"]))
    for r in runs:
        print(r["seq"], r["status"], r["n_images"], r["bytes"], r.get("download_s"))


if __name__ == "__main__":
    main()
