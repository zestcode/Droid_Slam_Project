"""T-005: list the contents of the T-004 L1 dump (read-only). CPU only."""
import os, sys, json, glob, collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE = os.path.join(ROOT, "results", "T-004", "probe_r0", "probe")

def main():
    print("probe dir:", PROBE)
    for f in sorted(os.listdir(PROBE)):
        p = os.path.join(PROBE, f)
        print("  ", f, os.path.getsize(p) if os.path.isfile(p) else "<dir>")
    meta = os.path.join(PROBE, "probe_meta.json")
    if os.path.exists(meta):
        print("probe_meta:", open(meta).read()[:3000])
    dense = os.path.join(PROBE, "dense")
    kinds = collections.defaultdict(list)
    for f in sorted(os.listdir(dense)):
        kinds[f.split("_")[0]].append(f)
    for k, fl in kinds.items():
        print(f"dense kind {k}: {len(fl)} files, first {fl[:3]}, last {fl[-3:]}")
        for f in (fl[0], fl[-1]):
            z = np.load(os.path.join(dense, f))
            print("   ", f, {kk: (z[kk].shape, str(z[kk].dtype)) for kk in z.files})
    st = os.path.join(PROBE, "state")
    for f in sorted(os.listdir(st)):
        z = np.load(os.path.join(st, f))
        print("state", f, {kk: (z[kk].shape, str(z[kk].dtype)) for kk in z.files})
    cnt = collections.Counter()
    first = {}
    with open(os.path.join(PROBE, "events.jsonl")) as fh:
        for line in fh:
            e = json.loads(line)
            cnt[(e["type"], e.get("phase"))] += 1
            if e["type"] not in first:
                first[e["type"]] = e
    for k, v in sorted(cnt.items(), key=lambda x: str(x[0])):
        print("event", k, v)
    for t, e in first.items():
        s = json.dumps(e)
        print("first", t, s[:400])

if __name__ == "__main__":
    main()
