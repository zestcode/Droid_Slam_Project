"""[T-001] smoke test of scripts/run_euroc.py on the first 300 images of V1_02_medium (setup check only, not a condition)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_euroc as R
N = 300
_is, _ns = R.image_stream, R.image_ns
R.image_stream = lambda *a, **k: _is(*a, **k)[:N]
R.image_ns = lambda *a, **k: _ns(*a, **k)[:N]
sys.argv = ["run_euroc.py", "--seq", "V1_02_medium", "--weights", str(R.ROOT / "data/weights/droid.pth"),
            "--disable_vis", "--out", sys.argv[1]]
R.main()
