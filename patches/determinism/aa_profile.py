#!/usr/bin/env python3
"""Compare two `bench/logprob_ref.py record` dumps of the *same* server.

  python3 aa_profile.py A.json B.json

Prints per-text mean/p50/p99 |dlogprob|, the *signed* mean (a systematic shift
means the two passes compare different positions; symmetric noise means
numerics), and a per-position profile that shows where along each text the
divergence starts -- the discriminator between a chunk/AR effect (steps at
chunk boundaries), a late-sequence effect, and a first-token kernel.
"""

import json
import statistics as st
import sys


def main(fa, fb):
    a = json.load(open(fa))["texts"]
    b = json.load(open(fb))["texts"]
    print(f"{'text':16s} {'n':>5s} {'mean|d|':>8s} {'signed':>8s} {'p50':>7s} "
          f"{'p90':>7s} {'p99':>7s} {'max':>6s} {'neg%':>5s}")
    for k in a:
        la, lb = a[k]["logprobs"], b[k]["logprobs"]
        n = min(len(la), len(lb))
        d = [lb[i] - la[i] for i in range(n)]
        ad = sorted(abs(x) for x in d)
        print(f"{k[:16]:16s} {n:5d} {st.mean(abs(x) for x in d):8.4f} "
              f"{st.mean(d):+8.4f} {ad[len(ad)//2]:7.4f} "
              f"{ad[int(.9*(n-1))]:7.4f} {ad[int(.99*(n-1))]:7.4f} {ad[-1]:6.3f} "
              f"{100*sum(1 for x in d if x < 0)/n:5.1f}")

    # per-position profile of every text, in 256-token buckets
    for k in a:
        la, lb = a[k]["logprobs"], b[k]["logprobs"]
        n = min(len(la), len(lb))
        if n < 32:
            continue
        d = [abs(lb[i] - la[i]) for i in range(n)]
        exact = sum(1 for x in d if x == 0.0)
        parts = []
        for lo in range(0, n, 256):
            c = d[lo:lo + 256]
            parts.append(f"{lo}:{st.mean(c):.4f}/{sum(1 for x in c if x == 0.0)*100//len(c)}%exact")
        print(f"{k[:16]:16s} {parts}  total_exact={100*exact//n}%")

    # first 16 positions of the longest text, verbatim
    k = max(a, key=lambda k: len(a[k]["logprobs"]))
    la, lb = a[k]["logprobs"], b[k]["logprobs"]
    print(f"\n{k}: first 16 |d| = "
          f"{[round(abs(lb[i]-la[i]), 4) for i in range(min(16, len(la), len(lb)))]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
