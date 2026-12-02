"""[T-004] Mark a run killed by the job timeout: status=failed (invariant 4: ok/failed/oom), error says timeout."""
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); p = d / "run.json"
j = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"seq": "V1_01_easy", "mode": "mono", "args": {}}
j["status"] = "failed"
j["error"] = f"timeout: killed by job timeout after {sys.argv[2]} s"
p.write_text(json.dumps(j, indent=1), encoding="utf-8")
