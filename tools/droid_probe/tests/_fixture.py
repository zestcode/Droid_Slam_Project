"""Shared fixture: a probe run on the first 200 images of V1_01_easy (L1). Re-used if it already exists."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable
DEFAULT_DIR = ROOT / "results" / "T-004" / "unittest_V1_01_easy_200_L1"


def run_dir():
    d = Path(os.environ.get("DROID_PROBE_TEST_DIR", str(DEFAULT_DIR)))
    if not (d / "run.json").exists() or json.loads((d / "run.json").read_text())["status"] != "ok":
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "stdout.log", "w", encoding="utf-8") as f:
            subprocess.run([PY, str(Path(__file__).with_name("short_run.py")), str(d), "--n", "200", "--probe", "L1"],
                           cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, check=False)
    return d


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]
