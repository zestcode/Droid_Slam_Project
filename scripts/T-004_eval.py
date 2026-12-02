"""[T-004] Collect the 10 formal runs into research/tickets/T-004/metrics.json (CPU only).
ATE from each run's ate.json (written by scripts/run_euroc.py: evo APE translation, Sim3, as test_euroc.py),
IQR = numpy default percentile 75 - 25. Replay mismatches are counted with the independent replay in
tools/droid_probe/tests/test_replay.py."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "droid_probe" / "tests"))
from test_replay import replay  # noqa: E402

T = "T-004"
TD = ROOT / "research" / "tickets" / T
RES = ROOT / "results" / T
MB = 2.0 ** 20


def dsize(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def main():
    runs = []
    for k in range(5):
        for c in ("base", "probe"):
            d = RES / f"{c}_r{k}"
            r = {"condition": c, "run": k, "dir": f"results/{T}/{c}_r{k}"}
            j = json.loads((d / "run.json").read_text(encoding="utf-8")) if (d / "run.json").exists() else {}
            st = j.get("status", "failed")
            r["status"] = st if st in ("ok", "failed", "oom") else "failed"
            r["error"] = j.get("error") if st != "ok" else None
            r["probe"] = j.get("probe")
            r["wall_s"] = j.get("wall_s")
            r["n_keyframes_final"] = j.get("n_keyframes_final")
            r["peak_gpu_mem_mb"] = j.get("peak_gpu_mem_mb")
            mp = j.get("mem_phases", {})
            r["peak_reserved_mb"] = max([v.get("peak_reserved_mb", 0) for v in mp.values()], default=None)
            r["ate_rmse_m"] = None
            if r["status"] == "ok" and (d / "ate.json").exists():
                r["ate_rmse_m"] = json.loads((d / "ate.json").read_text(encoding="utf-8"))["ate_rmse_m"]
            if c == "probe" and (d / "probe").exists():
                p = d / "probe"
                r["dump_mb"] = dsize(p) / MB
                r["dump_l0_mb"] = (dsize(p) - dsize(p / "dense")) / MB
                ro = json.loads((p / "readonly.json").read_text(encoding="utf-8")) if (p / "readonly.json").exists() else {}
                r["readonly_mismatch"] = ro.get("n_mismatch")
                r["readonly_callbacks"] = ro.get("n_callbacks")
                try:
                    _, rows, bad, oob = replay(p)
                    r["replay_mismatch"] = len(bad)
                    r["replay_rows"] = len(rows)
                    r["replay_endpoint_not_kf"] = len(oob)
                except Exception as e:  # noqa: BLE001
                    r["replay_mismatch"] = None
                    r["replay_error"] = f"{type(e).__name__}: {e}"
                meta = json.loads((p / "probe_meta.json").read_text(encoding="utf-8")) if (p / "probe_meta.json").exists() else {}
                r["probe_internal_checks"] = meta.get("internal_checks")
                r["probe_callback_s"] = meta.get("probe_callback_s")
            runs.append(r)

    summ = {}
    for c in ("base", "probe"):
        ok = [r for r in runs if r["condition"] == c and r["status"] == "ok"]
        a = np.array([r["ate_rmse_m"] for r in ok], float)
        s = {"n_ok": len(ok), "n_failed": 5 - len(ok)}
        if len(a):
            s.update({"median_ate_rmse_m": float(np.median(a)),
                      "iqr_m": float(np.percentile(a, 75) - np.percentile(a, 25)),
                      "min_m": float(a.min()), "max_m": float(a.max()),
                      "median_n_keyframes": float(np.median([r["n_keyframes_final"] for r in ok])),
                      "median_wall_s": float(np.median([r["wall_s"] for r in ok])),
                      "median_peak_reserved_mb": float(np.median([r["peak_reserved_mb"] for r in ok]))})
        summ[c] = s
    pr = [r for r in runs if r["condition"] == "probe"]
    summ["readonly_mismatch_total"] = int(sum(r.get("readonly_mismatch") or 0 for r in pr))
    summ["replay_mismatch_total"] = int(sum(r.get("replay_mismatch") or 0 for r in pr))
    summ["readonly_callbacks_total"] = int(sum(r.get("readonly_callbacks") or 0 for r in pr))
    dumps = [r["dump_mb"] for r in pr if r.get("dump_mb") is not None]
    if dumps:
        summ["median_dump_mb"] = float(np.median(dumps))
        summ["max_dump_l0_mb"] = float(max(r["dump_l0_mb"] for r in pr if r.get("dump_l0_mb") is not None))
    b, p = summ["base"], summ["probe"]
    if "median_ate_rmse_m" in b and "median_ate_rmse_m" in p:
        diff = p["median_ate_rmse_m"] - b["median_ate_rmse_m"]
        summ["diff_median_m"] = float(diff)
        summ["abs_diff_median_m"] = float(abs(diff))
        summ["abs_diff_over_iqr_base"] = float(abs(diff) / b["iqr_m"]) if b["iqr_m"] > 0 else None
        summ["wall_ratio_probe_over_base"] = float(p["median_wall_s"] / b["median_wall_s"])
        iqr = b["iqr_m"]
        ro0, rp0 = summ["readonly_mismatch_total"] == 0, summ["replay_mismatch_total"] == 0
        if abs(diff) <= iqr and b["n_ok"] == 5 and p["n_ok"] == 5 and ro0 and rp0:
            v = "support"
        elif abs(diff) > 3 * iqr or p["n_failed"] > b["n_failed"] or not ro0:
            v = "refute"
        else:
            v = "inconclusive"
        summ["verdict"] = v
        um = 1e6
        summ["in_um"] = {"diff_median_um": diff * um, "abs_diff_median_um": abs(diff) * um,
                         "iqr_base_um": b["iqr_m"] * um, "iqr_probe_um": p["iqr_m"] * um,
                         "three_iqr_base_um": 3 * b["iqr_m"] * um,
                         "range_base_um": (b["max_m"] - b["min_m"]) * um,
                         "range_probe_um": (p["max_m"] - p["min_m"]) * um}
    m = {"ticket": T, "method": "droid_slam_mono",
         "eval_cmd": "python scripts/run_euroc.py --seq V1_01_easy --weights data/weights/droid.pth --disable_vis "
                     "--probe {off|L1} --out results/T-004/<cond>_r<k> (evo APE translation, align=True, "
                     "correct_scale=True / Sim3); python scripts/T-004_eval.py",
         "seq": "V1_01_easy", "conditions": {"base": "--probe off", "probe": "--probe L1"},
         "runs": runs, "summary": summ}
    (TD / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
