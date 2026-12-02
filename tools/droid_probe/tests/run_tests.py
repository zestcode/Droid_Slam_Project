"""Run all droid_probe unit tests (no pytest in the env). Exit code 0 iff all pass."""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_readonly  # noqa: E402
import test_replay  # noqa: E402

fails = 0
for name, fn in [("test_readonly", test_readonly.test_readonly), ("test_replay", test_replay.test_replay)]:
    try:
        fn()
        print(f"PASS {name}")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"FAIL {name}")
        fails += 1
print("ALL PASS" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
