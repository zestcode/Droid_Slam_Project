"""Run scripts/run_euroc.py on the first N images of a EuRoC sequence (default V1_01_easy, 200 images) with a probe.

Usage: python tools/droid_probe/tests/short_run.py <out_dir> [--n 200] [--probe L1] [--seq V1_01_easy]
Only the image list is truncated (same official image_stream, same defaults); this is a test fixture, not a condition.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--probe", default="L1")
    ap.add_argument("--seq", default="V1_01_easy")
    a = ap.parse_args()
    import run_euroc as R
    _is, _ns = R.image_stream, R.image_ns
    R.image_stream = lambda *x, **k: _is(*x, **k)[:a.n]
    R.image_ns = lambda *x, **k: _ns(*x, **k)[:a.n]
    sys.argv = ["run_euroc.py", "--seq", a.seq, "--weights", str(ROOT / "data/weights/droid.pth"),
                "--disable_vis", "--probe", a.probe, "--out", a.out]
    R.main()


if __name__ == "__main__":
    main()
