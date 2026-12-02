"""T-010: metrics.json + figures/index.html from run.json files, sidecars and intervention/recon_check_*.json."""
import json
import time
from pathlib import Path

from PIL import Image

ROOT = Path(r"D:\Robotics\DroidSLAM")
T = "T-010"
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
OUT = ROOT / "results" / T
SEQS = {"rgbd_dataset_freiburg1_desk": ("F1_fr1_desk", "fr1_desk"),
        "rgbd_dataset_freiburg1_room": ("F2_fr1_room", "fr1_room")}
CAPTIONS = {
    "rgbd_dataset_freiburg1_desk": "Official demo.py on TUM fr1/desk (monocular, default parameters): colour point cloud "
                                   "kept by the view_reconstruction.py depth filter, blue frustums are the keyframes.",
    "rgbd_dataset_freiburg1_room": "Official demo.py on TUM fr1/room (monocular, default parameters): the keyframe "
                                   "frustums trace the loop through the office room around the dense desk area.",
}


def main():
    dispatch = json.loads((TD / "dispatch.json").read_text(encoding="utf-8-sig"))
    t0 = dispatch["deadline_epoch"] - 31 * 60
    runs, summary, n_fig = [], {}, 0
    for seq, (stem, short) in SEQS.items():
        rj = json.loads((OUT / f"{seq}_r0" / "run.json").read_text(encoding="utf-8"))
        runs.append({"condition": seq, "run": 0, "status": rj["status"], "exit_code": rj["exit_code"],
                     "wall_s": rj["wall_s"], "dir": f"results/T-010/{seq}_r0"})
        png = FIG / f"{stem}.png"
        chk = json.loads((TD / "intervention" / f"recon_check_{short}.json").read_text(encoding="utf-8"))
        side = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
        ok = png.exists() and not chk["captures"][-1]["blank"]
        if ok:
            with Image.open(png) as im:
                ok = im.size == (1920, 1080)
        n_fig += int(ok)
        summary[seq] = {"n_points": side["numbers"]["n_points"], "n_keyframes": side["numbers"]["n_keyframes"],
                        "colourfulness": chk["reconstruction"]["colourfulness"]}
    summary = {"n_figures_ok": n_fig, **summary,
               "colourfulness_def": "mean |R-G| + mean |G-B| over all keyframe images in reconstruction.pth (uint8, 0-255)",
               "elapsed_min": round((time.time() - t0) / 60.0, 1)}
    m = {"ticket": T, "method": "droid_slam_mono (official external/DROID-SLAM/demo.py, default parameters)",
         "eval_cmd": "cd external/DROID-SLAM; python demo.py --imagedir=<abs rgb dir> --calib=<abs configs/T-010_tum_fr1.txt> "
                     "--weights=<abs data/weights/droid.pth> --disable_vis --reconstruction_path=<abs results/T-010/<seq>_r0/"
                     "reconstruction.pth>; then python scripts/T-010_render.py <seq> (view_reconstruction.py filter "
                     "thresh 0.005, count >= 3, disp > 0.25 x mean; Open3D capture). No ATE evaluation.",
         "runs": runs, "summary": summary}
    (TD / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")

    body = []
    for seq, (stem, short) in SEQS.items():
        body.append(f'<figure>\n  <img src="{stem}.png" alt="{short}" style="max-width:100%">\n'
                    f'  <figcaption>{CAPTIONS[seq]}</figcaption>\n</figure>')
    html = ("<!DOCTYPE html>\n<html lang=\"en\">\n<head><meta charset=\"utf-8\"><title>T-010 colour reconstructions"
            "</title></head>\n<body>\n<h1>T-010: colour reconstructions (TUM fr1, official demo.py)</h1>\n"
            + "\n".join(body) + "\n</body>\n</html>\n")
    (FIG / "index.html").write_text(html, encoding="utf-8")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
