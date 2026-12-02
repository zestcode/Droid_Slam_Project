"""[T-008] Mark a run killed by the 20-min timeout: set status=timeout in its run.json (written at start by run_euroc.py)."""
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); p = d / "run.json"
j = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"seq": d.name.rsplit("_r", 1)[0], "mode": "mono", "probe": "off", "args": {}}
j["status"] = "timeout"
j["error"] = f"killed by job timeout after {sys.argv[2]} s"
p.write_text(json.dumps(j, indent=1), encoding="utf-8")
