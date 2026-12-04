"""First divergent stage between identical probed steps. usage: diff.py r0.jsonl [T]"""
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
T = int(sys.argv[2]) if len(sys.argv) > 2 else 27
print("steps:", [(r["T"], r["ids"][:3], r["pos"][:3]) for r in recs])
real = [r for r in recs if r["T"] == T and r["pos"][:3] == [0, 1, 2]]
print("matching real steps:", len(real))
base = real[0]
for k, r in enumerate(real[1:], 1):
    print("== run 0 vs run %d: ids equal %s, ids_after equal %s, qsl %s / %s" % (
        k, r["ids"] == base["ids"], r.get("ids_after") == base.get("ids_after"), base.get("qsl", [])[:3], r.get("qsl", [])[:3]))
    shown = 0
    for (n0, c0), (n1, c1) in zip(base["s"], r["s"]):
        assert n0 == n1, (n0, n1)
        if c0 != c1:
            rows = [i for i, (a, b) in enumerate(zip(c0, c1)) if a != b]
            print("   DIFF %-60s rows %s" % (n0, rows if len(rows) < 30 else "%d rows" % len(rows)))
            shown += 1
            if shown >= 12:
                break
    if shown == 0:
        print("   identical in all %d stages" % len(base["s"]))
