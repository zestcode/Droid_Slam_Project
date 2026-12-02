"""test_readonly: L1 probe on V1_01_easy first 200 images -> readonly.json has callbacks > 0 and mismatch == 0.
Run: python tools/droid_probe/tests/test_readonly.py   (or with pytest if available)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fixture import run_dir  # noqa: E402


def test_readonly():
    d = run_dir()
    run = json.loads((d / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "ok", run.get("error")
    assert run["probe"] == "L1"
    ro = json.loads((d / "probe" / "readonly.json").read_text(encoding="utf-8"))
    assert ro["n_callbacks"] > 0, ro
    assert ro["n_mismatch"] == 0, ro["mismatch_events"][:5]
    meta = json.loads((d / "probe" / "probe_meta.json").read_text(encoding="utf-8"))
    assert all(v == 0 for v in meta["internal_checks"].values()), meta["internal_checks"]
    assert not meta["writer_errors"], meta["writer_errors"][:3]
    print(f"test_readonly OK: n_callbacks={ro['n_callbacks']} n_mismatch={ro['n_mismatch']} "
          f"internal_checks={meta['internal_checks']}")
    return ro


if __name__ == "__main__":
    test_readonly()
