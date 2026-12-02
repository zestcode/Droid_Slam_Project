"""T-004 environment/import check for tools/droid_probe (no GPU compute beyond device query)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "DROID-SLAM" / "droid_slam"))
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
import droid, depth_video, factor_graph, motion_filter, droid_frontend, droid_backend, trajectory_filler  # noqa
import droid_backends, lietorch  # noqa
print("imports ok")
