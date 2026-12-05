#!/usr/bin/env python3
"""Emulate a post-RA pass that splits every ds_read2_b64 / ds_read2st64_b64
(gfx12: ds_load_2addr_b64 / ds_load_2addr_stride64_b64) into two b64 loads
writing the same physical registers. Only used to measure what a decompose
pass would add on top of the gate (policies prefixed with ps_).

DO NOT MERGE: benchmark support for the ds_read2_b64 gating prototype.

  postsplit.py in.s out.s

Safety:
- Registers are unchanged, so no RA or scheduling effect.
- LDS returns in order: one extra younger LDS op only makes later
  lgkmcnt(N) / s_wait_dscnt N waits stricter, never weaker.
- If the address register overlaps the first destination half, the high
  half is issued first.
- Splits whose byte offset exceeds 16 bits are skipped.
"""
import re
import sys

PAT = re.compile(r"^(\s*)(ds_read2(st64)?_b64|ds_load_2addr(_stride64)?_b64)\s+([av])\[(\d+):(\d+)\],\s*([av])(\d+)((?:\s+offset[01]:\d+)*)(.*)$")


def split_line(l):
    m = PAT.match(l)
    if not m:
        return None
    ind, opc, st64a, st64b, k, lo, hi, ak, areg, offs, rest = m.groups()
    st64 = st64a or st64b
    single = "ds_load_b64" if opc.startswith("ds_load") else "ds_read_b64"
    lo, hi, areg = int(lo), int(hi), int(areg)
    o = {"offset0": 0, "offset1": 0}
    for kv in re.findall(r"(offset[01]):(\d+)", offs):
        o[kv[0]] = int(kv[1])
    mul = 512 if st64 else 8
    b0, b1 = o["offset0"] * mul, o["offset1"] * mul
    if b0 > 65535 or b1 > 65535:
        return None
    rest = rest.split(";")[0].rstrip()  # drop trailing comment
    l0 = f"{ind}{single} {k}[{lo}:{lo + 1}], {ak}{areg}" + (f" offset:{b0}" if b0 else "") + rest
    l1 = f"{ind}{single} {k}[{lo + 2}:{lo + 3}], {ak}{areg}" + (f" offset:{b1}" if b1 else "") + rest
    if ak == "v" and k == "v" and lo <= areg <= lo + 1:
        return [l1, l0]
    return [l0, l1]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    out, n, skipped = [], 0, 0
    for l in open(src).read().splitlines():
        s = split_line(l)
        if s is None:
            if re.match(r"^\s*(ds_read2(st64)?_b64|ds_load_2addr(_stride64)?_b64)", l):
                skipped += 1
            out.append(l)
        else:
            out.extend(s)
            n += 1
    open(dst, "w").write("\n".join(out) + "\n")
    print(f"split {n} skipped {skipped}", file=sys.stderr)


if __name__ == "__main__":
    main()
