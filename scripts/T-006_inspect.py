"""T-006: quick inspection of the T-004 probe dump (counts graph rows per gid, event types)."""
import json, collections, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "results", "T-004", "probe_r0", "probe")
OUT = os.path.join(ROOT, "results", "T-006", "inspect.json")

gid_rows = collections.Counter()
phase_rows = collections.Counter()
with open(os.path.join(P, "graph.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        g = r["gid"]
        gid_rows["fill*" if g.startswith("fill") else g] += 1
        phase_rows[r["phase"]] += 1
ev_types = collections.Counter()
rm_reasons = collections.Counter()
with open(os.path.join(P, "events.jsonl")) as f:
    for line in f:
        e = json.loads(line)
        ev_types[e["type"]] += 1
        if e["type"] == "edge_rm":
            rm_reasons[e.get("reason")] += 1
res = {"graph_rows_per_gid": dict(gid_rows), "graph_rows_per_phase": dict(phase_rows),
       "event_types": dict(ev_types), "edge_rm_reasons": dict(rm_reasons)}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
