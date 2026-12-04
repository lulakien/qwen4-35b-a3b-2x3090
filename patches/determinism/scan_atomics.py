#!/usr/bin/env python3
"""Scan the sm_86 SASS of vLLM's prebuilt CUDA extension libraries for atomics.

Every `ATOM*`/`RED*` instruction is reported with its owning kernel and, when
the instruction targets global memory, the width/op. Float atomics on global
memory are the classic run-to-run nondeterminism source (split-K reductions):
their summation order follows thread-block scheduling.

  python3 scan_atomics.py [--arch sm_86] [lib ...]

Defaults to the two libraries that carry Qwen4's custom ops. Run inside the
vLLM image (needs cuobjdump).
"""

import argparse
import glob
import json
import re
import subprocess
import sys

DEFAULT_LIBS = [
    "/usr/local/lib/python3.14/dist-packages/vllm/_C_stable_libtorch.abi3.so",
    "/usr/local/lib/python3.14/dist-packages/vllm/_moe_C_stable_libtorch.abi3.so",
]

# SASS lines look like:
#   /*0120*/                   ATOMG.E.ADD.F32.FTZ.RN R4, [R2.64], R4 ;
# Kernel headers:  Function : _ZN2at6native...
FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
ATOM_RE = re.compile(r"\b(ATOM|ATOMG|RED|REDG)(\.[A-Z0-9._]+)?\b")


def scan(path, arch):
    cmd = ["cuobjdump", "-sass", "-arch", arch, path]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1 << 20)
    func = None
    kernels = {}
    current = None
    for line in p.stdout:
        m = FUNC_RE.match(line)
        if m:
            func = m.group(1)
            kernels.setdefault(func, set())
            continue
        if func is None:
            continue
        m = ATOM_RE.search(line)
        if m:
            instr = m.group(0)
            kernels[func].add(instr)
    p.wait()
    if p.returncode != 0:
        err = p.stderr.read()[-400:]
        raise RuntimeError(f"cuobjdump failed on {path}: {err}")
    return {k: sorted(v) for k, v in kernels.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_86")
    ap.add_argument("--json", default=None)
    ap.add_argument("libs", nargs="*", default=None)
    a = ap.parse_args()
    libs = a.libs or DEFAULT_LIBS
    out = {}
    for lib in libs:
        libs_glob = glob.glob(lib) or [lib]
        for path in libs_glob:
            hits = scan(path, a.arch)
            out[path] = hits
            print(f"# {path}: {len(hits)} kernels with atomics", file=sys.stderr)
            for k in sorted(hits):
                print(json.dumps({"lib": path.rsplit("/", 1)[-1], "kernel": k,
                                  "atomics": hits[k]}))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
