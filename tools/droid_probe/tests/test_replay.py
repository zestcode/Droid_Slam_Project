"""test_replay: replay edge_add / edge_rm per gid from events.jsonl and compare with every graph.jsonl row
(independent implementation, same rule as probe_spec 2.1). Also: endpoints are keyframes of the row, rows == update
events == ba.jsonl rows, ev strictly increasing.
Run: python tools/droid_probe/tests/test_replay.py   (or with pytest if available)."""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fixture import read_jsonl, run_dir  # noqa: E402


def replay(probe_dir):
    events = read_jsonl(Path(probe_dir) / "events.jsonl")
    rows = read_jsonl(Path(probe_dir) / "graph.jsonl")
    evs = [e["ev"] for e in events]
    assert all(b > a for a, b in zip(evs, evs[1:])), "ev not strictly increasing"
    live = defaultdict(set)
    bad, oob = [], []
    k = 0
    for r in sorted(rows, key=lambda x: x["ev"]):
        while k < len(events) and events[k]["ev"] < r["ev"]:
            e = events[k]
            if e["type"] == "edge_add":
                for x in e["edges"]:
                    assert tuple(x) not in live[e["gid"]], ("duplicate add", e["ev"], x)
                    live[e["gid"]].add(tuple(x))
            elif e["type"] == "edge_rm":
                for x in e["edges"]:
                    assert tuple(x) in live[e["gid"]], ("remove of non-live edge", e["ev"], x)
                    live[e["gid"]].discard(tuple(x))
            k += 1
        act = [tuple(x) for x in r["active"]]
        if len(set(act)) != len(act) or set(act) != live[r["gid"]]:
            bad.append(r["call"])
        if not {f for e in act for f in e} <= set(r["kf"]):
            oob.append(r["call"])
    return events, rows, bad, oob


def test_replay():
    d = run_dir() / "probe"
    events, rows, bad, oob = replay(d)
    ba = read_jsonl(d / "ba.jsonl")
    n_upd = sum(e["type"] == "update" for e in events)
    assert len(rows) > 0
    assert not bad, f"replay mismatch at calls {bad[:10]}"
    assert not oob, f"edge endpoint not a keyframe at calls {oob[:10]}"
    assert len(rows) == n_upd == len(ba), (len(rows), n_upd, len(ba))
    print(f"test_replay OK: {len(rows)} graph rows replayed, 0 mismatches, gids={sorted({r['gid'] for r in rows})[:6]}...")
    return len(rows), bad


if __name__ == "__main__":
    test_replay()
