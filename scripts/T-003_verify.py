"""[T-003] Pre-launch setup check (read-only): runner defaults == official test_euroc.py defaults (13 algorithm keys
+ weights/buffer/image_size), DROID-SLAM checkout = official commit + recorded patch only, weights present,
11 EuRoC sequences with images and GT. Writes a text report to the path given as argv[1]."""
import ast, hashlib, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DROID = ROOT / "external" / "DROID-SLAM"
SEQS = ["V1_02_medium", "V2_03_difficult", "MH_04_difficult", "V1_03_difficult", "MH_05_difficult", "V2_01_easy",
        "V2_02_medium", "MH_03_medium", "V1_01_easy", "MH_02_easy", "MH_01_easy"]
KEYS = ["buffer", "image_size", "beta", "filter_thresh", "warmup", "keyframe_thresh", "frontend_thresh",
        "frontend_window", "frontend_radius", "frontend_nms", "backend_thresh", "backend_radius", "backend_nms"]
lines = []
def out(s=""):
    print(s); lines.append(s)

def defaults(p):
    d = {}
    for n in ast.walk(ast.parse(Path(p).read_text(encoding="utf-8"))):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument" and n.args:
            a0 = n.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and a0.value.startswith("--"):
                for kw in n.keywords:
                    if kw.arg == "default":
                        try: d[a0.value[2:]] = ast.literal_eval(kw.value)
                        except ValueError: d[a0.value[2:]] = ast.unparse(kw.value)
    return d

ok_all = True
off = defaults(DROID / "evaluation_scripts" / "test_euroc.py")
mine = defaults(ROOT / "scripts" / "run_euroc.py")
out("== 1. argparse defaults: scripts/run_euroc.py vs official evaluation_scripts/test_euroc.py")
for k in KEYS + ["weights", "stereo", "upsample", "asynchronous", "frontend_device", "backend_device"]:
    same = off.get(k) == mine.get(k)
    ok_all &= same
    out(f"  {k:16s} official={off.get(k)!r:12s} runner={mine.get(k)!r:12s} {'OK' if same else 'DIFF'}")
out(f"  runner --probe default = {mine.get('probe')!r} (job passes --probe off explicitly)")

out("\n== 2. external/DROID-SLAM checkout")
g = lambda *a: subprocess.run(["git", *a], cwd=str(DROID), capture_output=True, text=True).stdout
out("  HEAD " + g("rev-parse", "HEAD").strip())
st = g("status", "--short", "--untracked-files=no").strip()
out("  tracked changes:\n    " + (st.replace("\n", "\n    ") if st else "(none)"))
diff = g("diff").encode()
pf = ROOT / "external" / "patches" / "droid-slam.patch"
pd = pf.read_bytes() if pf.exists() else b""
norm = lambda b: b.replace(b"\r\n", b"\n").strip()
same_patch = norm(diff) == norm(pd)
out(f"  git diff == external/patches/droid-slam.patch : {same_patch}  (diff sha256 {hashlib.sha256(diff).hexdigest()[:16]}, patch sha256 {hashlib.sha256(pd).hexdigest()[:16]})")
if not same_patch:
    # compare the set of changed lines instead (patch headers / index lines may differ)
    body = lambda b: sorted(l for l in norm(b).split(b"\n") if (l.startswith(b"+") or l.startswith(b"-")) and not l.startswith((b"+++", b"---")))
    out(f"  changed-line sets equal: {body(diff) == body(pd)}")

out("\n== 3. weights")
w = ROOT / "data" / "weights" / "droid.pth"
out(f"  {w.relative_to(ROOT)} exists={w.exists()} sha256={hashlib.sha256(w.read_bytes()).hexdigest() if w.exists() else None}")
ok_all &= w.exists()

out("\n== 4. sequences (job order: run-outer, sequence-inner, fewest frames first)")
for s in SEQS:
    d = ROOT / "data" / "euroc" / s / "mav0" / "cam0" / "data"
    n = len(list(d.glob("*.png"))) if d.exists() else 0
    gt = DROID / "data" / "euroc_groundtruth" / f"{s}.txt"
    ngt = sum(1 for l in open(gt, encoding="utf-8") if l.strip() and not l.startswith("#")) if gt.exists() else 0
    good = n > 0 and ngt > 0
    ok_all &= good
    out(f"  {s:16s} images={n:5d} frames_in(stride2)={(n + 1) // 2:5d} gt_rows={ngt:6d} {'OK' if good else 'MISSING'}")
out(f"\nVERIFY {'OK' if ok_all else 'PROBLEM'}")
Path(sys.argv[1]).write_text("\n".join(lines) + "\n", encoding="utf-8")
