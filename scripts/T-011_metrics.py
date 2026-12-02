"""T-011 (copied from T-010_metrics.py; one sequence, official calib/tum3.txt, main figure + 2 alternative azimuths):
metrics.json + figures/index.html from run.json, sidecars and intervention/recon_check_*.json."""
import json
import time
from pathlib import Path

from PIL import Image

ROOT = Path(r"D:\Robotics\DroidSLAM")
T = "T-011"
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
OUT = ROOT / "results" / T
WALL_MIN = 10
SEQS = {"rgbd_dataset_freiburg3_long_office_household": ("F1_fr3_long_office", "fr3_long_office")}
CAPTIONS = {
    "": "Official demo.py on TUM fr3/long_office_household (monocular, default parameters): colour point cloud kept by "
        "the view_reconstruction.py depth filter; blue frustums mark every 3rd keyframe of the loop around the two desks.",
    "_b": "Alternative view, azimuth +120 deg.",
    "_c": "Alternative view, azimuth +240 deg.",
}


def main():
    dispatch = json.loads((TD / "dispatch.json").read_text(encoding="utf-8-sig"))
    t0 = dispatch["deadline_epoch"] - WALL_MIN * 60
    runs, summary, n_fig, n_alt = [], {}, 0, 0
    for seq, (stem, short) in SEQS.items():
        rj = json.loads((OUT / f"{seq}_r0" / "run.json").read_text(encoding="utf-8"))
        runs.append({"condition": seq, "run": 0, "status": rj["status"], "exit_code": rj["exit_code"],
                     "wall_s": rj["wall_s"], "dir": f"results/T-011/{seq}_r0"})
        chk = json.loads((TD / "intervention" / f"recon_check_{short}.json").read_text(encoding="utf-8"))
        for suf in ["", "_b", "_c"]:
            png = FIG / f"{stem}{suf}.png"
            ok = png.exists() and not chk["captures"][png.name][-1]["blank"]
            if ok:
                with Image.open(png) as im:
                    ok = im.size == (1920, 1080)
            if suf == "":
                n_fig += int(ok)
            else:
                n_alt += int(ok)
        side = json.loads((FIG / f"{stem}.json").read_text(encoding="utf-8"))
        summary[seq] = {"n_points": side["numbers"]["n_points"], "n_keyframes": side["numbers"]["n_keyframes"],
                        "colourfulness": chk["reconstruction"]["colourfulness"]}
    summary = {"n_figures_ok": n_fig, "n_alt_figures_ok": n_alt, **summary,
               "colourfulness_def": "mean |R-G| + mean |G-B| over all keyframe images in reconstruction.pth (uint8, 0-255)",
               "elapsed_min": round((time.time() - t0) / 60.0, 1)}
    m = {"ticket": T, "method": "droid_slam_mono (official external/DROID-SLAM/demo.py, default parameters)",
         "eval_cmd": "cd external/DROID-SLAM; python demo.py --imagedir=<abs rgb dir> --calib=<abs external/DROID-SLAM/"
                     "calib/tum3.txt> --weights=<abs data/weights/droid.pth> --disable_vis --reconstruction_path=<abs "
                     "results/T-011/<seq>_r0/reconstruction.pth>; then python scripts/T-011_render.py <seq> "
                     "(view_reconstruction.py filter thresh 0.005, count >= 3, disp > 0.25 x mean; Open3D capture with "
                     "misc/renderoption.json). No ATE evaluation.",
         "runs": runs, "summary": summary}
    (TD / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    body = []
    for seq, (stem, short) in SEQS.items():
        for suf in ["", "_b", "_c"]:
            body.append(f'<figure>\n  <img src="{stem}{suf}.png" alt="{short}{suf}" style="max-width:100%">\n'
                        f'  <figcaption>{CAPTIONS[suf]}</figcaption>\n</figure>')
    html = ("<!DOCTYPE html>\n<html lang=\"en\">\n<head><meta charset=\"utf-8\"><title>T-011 colour reconstruction"
            "</title></head>\n<body>\n<h1>T-011: colour reconstruction (TUM fr3/long_office_household, official demo.py)"
            "</h1>\n" + "\n".join(body) + "\n</body>\n</html>\n")
    (FIG / "index.html").write_text(html, encoding="utf-8")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
