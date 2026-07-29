#!/usr/bin/env python3
"""Wrapper around `zig cc` that translates GNU-ld `-l:libfoo.so.N` exact-name
linking (unsupported by zig's lld) into an absolute path, so Triton's runtime
kernel build works without a system gcc."""
import os, sys, subprocess, glob

ZIG = os.environ["ZIG_BIN"]
SEARCH = ["/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/usr/local/cuda-12.5/compat"]
mode = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("cc", "c++") else "cc"
args = sys.argv[2:] if (len(sys.argv) > 1 and sys.argv[1] in ("cc", "c++")) else sys.argv[1:]
# collect -L dirs to search too
ldirs = list(SEARCH)
for a in args:
    if a.startswith("-L"):
        ldirs.append(a[2:])

out = []
for a in args:
    if a.startswith("-l:"):
        name = a[3:]
        found = None
        for d in ldirs:
            p = os.path.join(d, name)
            if os.path.exists(p):
                found = os.path.realpath(p)
                break
        if found:
            out.append(found)
            continue
    out.append(a)

cmd = [ZIG, mode] + out
sys.exit(subprocess.call(cmd))
