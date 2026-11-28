#!/usr/bin/env python3
"""Compile one gen_ir.py microbenchmark under several ds_read2_b64 policies
and time them against each other on the current GPU.

DO NOT MERGE: benchmark support for the ds_read2_b64 gating prototype.

  mb_run.py --gen "--pattern direct --sp 16 --d 512 --mfma 8 --n 8" \
            --policies base,gate,never,ps_gate --waves 1,2,4,8

Policies (flags passed to llc from --llvm-bin, which must be a build of this
branch):
  base    -mattr=-slow-ds-read2-b64: pair every candidate (upstream behavior)
  gate    -mattr=+slow-ds-read2-b64: this patch (default on gfx950)
  never   gate with both guards off: never form ds_read2_b64
  ps_<p>  policy <p>, then every remaining read2_b64 split into two b64 loads
          in the final asm (postsplit.py); emulates a post-RA decompose pass
The first policy is the baseline for the reported ratios.

Output: one JSON line per wave count. 'ratio' is wall-time ratio; 'wave_ratio'
is the per-wave cycle-counter ratio (use it when there are <= 2 waves/SIMD,
where wall time includes launch overhead).
"""
import argparse
import ctypes
import json
import os
import random
import re
import shlex
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hiprt  # noqa: E402

_GATE = ["-mattr=+slow-ds-read2-b64"]
POLICIES = {
    "base": ["-mattr=-slow-ds-read2-b64"],
    "gate": _GATE,
    "never": _GATE + ["-amdgpu-ds-read2-b64-keep-pressure-pct=0",
                      "-amdgpu-ds-read2-b64-keep-occupancy-margin=0"],
}
OUT_CYC_OFFSET = 32 << 20  # per-wave cycle counts live after the data output


def align_loop_heads(s):
    """Put backedge targets on 64-byte boundaries. At 1-2 waves/SIMD gfx950
    shows +-20% swings from instruction-fetch alignment otherwise."""
    txt = s.splitlines()
    labels = {m.group(1): i for i, l in enumerate(txt) for m in [re.match(r"^(\.LBB[0-9_]+):", l)] if m}
    heads = set()
    for i, l in enumerate(txt):
        m = re.match(r"^\s+s_c?branch\w*\s+(\.LBB[0-9_]+)", l)
        if m and m.group(1) in labels and labels[m.group(1)] < i:
            heads.add(m.group(1))
    out = []
    for l in txt:
        m = re.match(r"^(\.LBB[0-9_]+):", l)
        if m and m.group(1) in heads:
            out.append("\t.p2align\t6")
        out.append(l)
    return "\n".join(out) + "\n"


def loop_stats(s):
    """Counts inside the measured loop: the backedge-delimited region with the
    most LDS reads (the other loop only fills LDS); the whole function for
    straight-line (--noloop) kernels."""
    lines = s.splitlines()
    labels = {m.group(1): i for i, l in enumerate(lines) for m in [re.match(r"^(\.LBB[0-9_]+):", l)] if m}
    opsof = lambda b: [m.group(1) for l in b for m in [re.match(r"^\s+([a-z_][a-z0-9_]*)", l)] if m]
    isread = lambda o: o.startswith(("ds_read", "ds_load"))
    best = opsof(lines)
    loops = []
    for i, l in enumerate(lines):
        m = re.match(r"^\s+s_c?branch\w*\s+(\.LBB[0-9_]+)", l)
        if m and m.group(1) in labels and labels[m.group(1)] < i:
            loops.append(opsof(lines[labels[m.group(1)]:i + 1]))
    if loops:
        top = max(loops, key=lambda o: sum(map(isread, o)))
        if any(map(isread, top)):
            best = top
    ops = best
    cnt = lambda *names: sum(o in names for o in ops)
    meta = lambda k: (lambda m: int(m.group(1)) if m else None)(re.search(rf";\s+{k}:\s+(\d+)", s))
    return dict(r2=cnt("ds_read2_b64", "ds_read2st64_b64", "ds_load_2addr_b64", "ds_load_2addr_stride64_b64"),
                b64=cnt("ds_read_b64", "ds_load_b64"), b128=cnt("ds_read_b128", "ds_load_b128"),
                n=len(ops), vgpr=meta("NumVgprs"), agpr=meta("NumAgprs"), occ=meta("Occupancy"))


def compile_ir(llvm, mcpu, ll, policy, outdir, extra, align):
    post = policy.startswith("ps_")
    flags = POLICIES[policy[3:] if post else policy] + list(extra)
    s, o, h = (os.path.join(outdir, policy + x) for x in (".s", ".o", ".hsaco"))
    subprocess.run([os.path.join(llvm, "llc"), "-O3", "-mtriple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}", *flags, ll, "-o", s],
                   check=True)
    if post:
        subprocess.run([sys.executable, os.path.join(HERE, "postsplit.py"), s, s], check=True, stderr=subprocess.DEVNULL)
    text = open(s).read()
    if align:
        text = align_loop_heads(text)
        open(s, "w").write(text)
    subprocess.run([os.path.join(llvm, "llvm-mc"), "-triple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}", "-filetype=obj", s, "-o", o],
                   check=True)
    subprocess.run([os.path.join(llvm, "ld.lld"), "-shared", o, "-o", h], check=True)
    return h, loop_stats(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="arguments for gen_ir.py (without --arch/-o)")
    ap.add_argument("--policies", default="base,gate,never,ps_gate")
    ap.add_argument("--waves", default="1,2,4,8", help="workgroups (256 threads) per CU")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--rounds", type=int, default=11)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--mcpu", default="", help="default: the device's gfx target")
    ap.add_argument("--llvm-bin", default=os.environ.get("LLVM_BIN", os.path.join(HERE, "..", "build", "bin")))
    ap.add_argument("--llc-extra", default="")
    ap.add_argument("--no-align-loops", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--compile-only", action="store_true", help="print loop stats per policy, no GPU needed")
    a = ap.parse_args()
    pols = a.policies.split(",")
    hip = None if a.compile_only else hiprt.Hip(a.device)
    mcpu = a.mcpu
    if not mcpu:
        if hip is None:
            sys.exit("--mcpu is required with --compile-only")
        p = ctypes.create_string_buffer(16384)
        hip.check(hip.lib.hipGetDevicePropertiesR0600(p, a.device) if hasattr(hip.lib, "hipGetDevicePropertiesR0600")
                  else hip.lib.hipGetDeviceProperties(p, a.device), "props")
        m = re.search(rb"gfx[0-9a-f]+", p.raw)
        mcpu = m.group(0).decode()
    arch = "gfx1250" if mcpu.startswith("gfx12") else ("gfx942" if mcpu in ("gfx940", "gfx941", "gfx942") else "gfx950")
    td = tempfile.mkdtemp(prefix="mb_")
    ll = os.path.join(td, "k.ll")
    subprocess.run([sys.executable, os.path.join(HERE, "gen_ir.py"), *shlex.split(a.gen), "--arch", arch, "-o", ll],
                   check=True, stdout=subprocess.DEVNULL)
    hs, stats = [], {}
    for p in pols:
        h, st = compile_ir(a.llvm_bin, mcpu, ll, p, td, shlex.split(a.llc_extra), not a.no_align_loops)
        hs.append(h)
        stats[p] = st
    if a.compile_only:
        print(json.dumps(dict(tag=a.tag, gen=a.gen, mcpu=mcpu, stats=stats)))
        return
    ncu, ws = hip.num_cus(), hip.warp_size()
    waves = [int(x) for x in a.waves.split(",")]
    wpb = 256 // ws
    out = hip.malloc(OUT_CYC_OFFSET + ncu * max(waves) * wpb * 8)
    inp = hip.malloc(4096 * 4)
    hip.memset(inp, 1, 4096 * 4)
    funcs = [hip.load(open(h, "rb").read(), "k") for h in hs]
    e0, e1 = hip.event(), hip.event()
    for w in waves:
        grid = ncu * w
        args = [ctypes.c_void_p(out), ctypes.c_void_p(inp), ctypes.c_int(a.iters)]
        times = [[] for _ in funcs]
        wcyc = [[] for _ in funcs]
        order = list(range(len(funcs)))
        rng = random.Random(7)
        for f in funcs:
            hip.launch(f, grid, 256, args)
        hip.sync()
        nw = grid * wpb
        buf = (ctypes.c_uint64 * nw)()
        for _ in range(a.rounds):
            rng.shuffle(order)
            for vi in order:
                hip.record(e0)
                hip.launch(funcs[vi], grid, 256, args)
                hip.record(e1)
                times[vi].append(hip.elapsed(e0, e1))
                hip.d2h(buf, out + OUT_CYC_OFFSET, nw * 8)
                wc = sorted(buf)
                wcyc[vi].append(wc[len(wc) // 2] / a.iters)
        res = {}
        for i, p in enumerate(pols):
            res[p] = dict(ms=statistics.median(times[i]),
                          ratio=statistics.median(t / b for t, b in zip(times[i], times[0])),
                          wave_cyc_per_iter=statistics.median(wcyc[i]),
                          wave_ratio=statistics.median(x / y for x, y in zip(wcyc[i], wcyc[0])),
                          **stats[p])
        print(json.dumps(dict(tag=a.tag, gen=a.gen, mcpu=mcpu, ncu=ncu, wave=ws, waves=w, iters=a.iters, res=res)),
              flush=True)


if __name__ == "__main__":
    main()
