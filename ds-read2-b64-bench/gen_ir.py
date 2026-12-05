#!/usr/bin/env python3
"""Generate LLVM IR microbenchmarks that expose ds_read2_b64 pairing decisions.

DO NOT MERGE: benchmark support for the ds_read2_b64 gating prototype.

Each kernel: fill LDS, then a loop of LDS loads + consumers. Patterns:

  fp6     <6 x i32> loads feeding
          mfma.scale.f32.16x16x128.f8f6f4 v6i32 -> LSO pairs tails of two
          different operands (cross_tuple, the doc's MXFP6 pattern).
  same    MFMA bf16 operand <4 x i32> = concat of two 8B loads D bytes apart
          (pairing them is copy-free: same_tuple).
  cross   MFMA bf16 operands where adjacent-offset 8B loads belong to
          different operands (cross_tuple without b128 heads).
  direct  8B loads consumed by VALU (v_perm/xor chains), no tuple.

Knobs: --sp (operand spacing bytes, controls whether a base add is needed),
--n (operands / pairs per iteration), --valu (VALU ops per consumed half),
--mfma (MFMAs per iteration for direct, to model MFMA-dense loops),
--barrier (s_barrier per iteration), --lanestride.

Targets (--arch):
  gfx950   original setup: bf16 16x16x32 MFMA, scaled f8f6f4 MFMA for fp6.
  gfx942   bf16 16x16x16 (1k) MFMA for the MFMA-only work in 'direct'; the
           16-byte operand patterns (same/cross/fp6) use the asm consumer.
  gfx1250  wave32, WMMA f32 16x16x32 bf16 for 'direct'; same/cross/fp6 use
           the asm consumer.
--consumer asm replaces every matrix op on a loaded operand by an inline asm
statement that takes the operand in one register tuple (like an MFMA would)
and ties the accumulator. It keeps the tuple constraints that make pairing
copy-free or not, without needing a matching matrix instruction.
"""
import argparse
from math import gcd


ACC = {"gfx950": "<4 x float>", "gfx942": "<4 x float>", "gfx1250": "<8 x float>"}


def hdr(lds_bytes):
    return f"""target triple = "amdgcn-amd-amdhsa"
@lds = internal addrspace(3) global [{lds_bytes} x i8] poison, align 32
declare i32 @llvm.amdgcn.workitem.id.x()
declare i32 @llvm.amdgcn.workgroup.id.x()
declare void @llvm.amdgcn.s.barrier()
declare i64 @llvm.readcyclecounter()
declare i32 @llvm.amdgcn.perm(i32, i32, i32)
declare <4 x float> @llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4.v6i32.v6i32(<6 x i32>, <6 x i32>, <4 x float>, i32, i32, i32, i32, i32, i32)
declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16(<8 x bfloat>, <8 x bfloat>, <4 x float>, i32, i32, i32)
declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16>, <4 x i16>, <4 x float>, i32, i32, i32)
declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.bf16.v8f32.v16bf16(<16 x bfloat>, <16 x bfloat>, i16, <8 x float>, i1, i1)
"""


def asm_mma(dst, ty_op, a, b, acc_ty, acc):
    """Matrix-op stand-in: operands in register tuples, accumulator tied."""
    return (f'  {dst} = call {acc_ty} asm "; mma $0, $1, $2", "=v,v,v,0"'
            f"({ty_op} {a}, {ty_op} {b}, {acc_ty} {acc})")


def mma_on_acc(arch, k, src, acc_ty):
    """MFMA/WMMA whose operands come from another accumulator (no LDS data)."""
    if arch == "gfx950":
        return [f"  %mo{k} = bitcast <4 x float> {src} to <8 x bfloat>",
                f"  %acc{k}.n = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16(<8 x bfloat> %mo{k}, <8 x bfloat> %mo{k}, <4 x float> %acc{k}, i32 0, i32 0, i32 0)"]
    if arch == "gfx942":
        return [f"  %mh{k} = shufflevector <4 x float> {src}, <4 x float> poison, <2 x i32> <i32 0, i32 1>",
                f"  %mo{k} = bitcast <2 x float> %mh{k} to <4 x i16>",
                f"  %acc{k}.n = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16> %mo{k}, <4 x i16> %mo{k}, <4 x float> %acc{k}, i32 0, i32 0, i32 0)"]
    return [f"  %mo{k} = bitcast <8 x float> {src} to <16 x bfloat>",
            f"  %acc{k}.n = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.bf16.v8f32.v16bf16(<16 x bfloat> %mo{k}, <16 x bfloat> %mo{k}, i16 0, <8 x float> %acc{k}, i1 false, i1 false)"]


def gen(a):
    L = []
    acc_ty = ACC[a.arch]
    ws = a.wave or (32 if a.arch == "gfx1250" else 64)
    use_asm = a.consumer == "asm" or (a.consumer == "auto" and a.arch != "gfx950")
    nacc = 0
    lanestride = a.lanestride
    if a.pattern == "fp6":
        nops = 2 * a.n
        span = nops * a.sp + 64
    elif a.pattern in ("same", "cross"):
        nops = 2 * a.n
        span = nops * a.sp + a.d + 64
    else:
        nops = a.n
        span = a.n * a.sp + a.d + 64
    half = 64 * lanestride + span
    half = (half + 255) // 256 * 256
    lds_bytes = 2 * half
    nw = lds_bytes // 4
    L.append(hdr(lds_bytes))
    L.append("define amdgpu_kernel void @k(ptr addrspace(1) %out, ptr addrspace(1) %in, i32 %iters) #0 {")
    L.append("entry:")
    L.append("  %tid = call i32 @llvm.amdgcn.workitem.id.x()")
    L.append("  %bid = call i32 @llvm.amdgcn.workgroup.id.x()")
    L.append("  br label %init")
    L.append("init:")
    L.append("  %i = phi i32 [ %tid, %entry ], [ %i.n, %init ]")
    L.append("  %gi = and i32 %i, 4095")
    L.append("  %gp = getelementptr i32, ptr addrspace(1) %in, i32 %gi")
    L.append("  %gv = load i32, ptr addrspace(1) %gp, align 4")
    L.append("  %gv2 = add i32 %gv, %i")
    L.append("  %lp = getelementptr i32, ptr addrspace(3) @lds, i32 %i")
    L.append("  store i32 %gv2, ptr addrspace(3) %lp, align 4")
    L.append("  %i.n = add i32 %i, 256")
    L.append(f"  %ic = icmp ult i32 %i.n, {nw}")
    L.append("  br i1 %ic, label %init, label %pre")
    L.append("pre:")
    L.append('  fence syncscope("workgroup") release')
    L.append("  call void @llvm.amdgcn.s.barrier()")
    L.append('  fence syncscope("workgroup") acquire')
    L.append(f"  %lane = and i32 %tid, {ws - 1}")
    L.append(f"  %loff = mul i32 %lane, {lanestride}")
    L.append("  %base = getelementptr i8, ptr addrspace(3) @lds, i32 %loff")
    L.append("  %t0 = call i64 @llvm.readcyclecounter()")
    L.append("  br label %loop")
    L.append("loop:")
    if a.noloop:
        L.append("  %it = add i32 0, 0")
    else:
        L.append("  %it = phi i32 [ 0, %pre ], [ %it.n, %loop ]")
    body = []
    # Double-buffered base: loop-variant address keeps loads in the loop.
    body.append("  %par = and i32 %it, 1")
    body.append(f"  %boff = mul i32 %par, {half}")
    body.append("  %bb = getelementptr i8, ptr addrspace(3) %base, i32 %boff")
    phis = []
    if a.pattern == "fp6":
        # operand j at base + j*sp, 32B slot, use 24 bytes
        align = gcd(32, lanestride, a.sp)
        for j in range(nops):
            body.append(f"  %p{j} = getelementptr i8, ptr addrspace(3) %bb, i32 {j * a.sp}")
            body.append(f"  %o{j} = load <6 x i32>, ptr addrspace(3) %p{j}, align {align}")
        for m in range(a.n):
            for n in range(a.n):
                k = nacc
                phis.append((f"%acc{k}", acc_ty, "zeroinitializer"))
                if use_asm:
                    body.append(asm_mma(f"%acc{k}.n", "<6 x i32>", f"%o{m}", f"%o{a.n + n}", acc_ty, f"%acc{k}"))
                else:
                    body.append(f"  %acc{k}.n = call <4 x float> @llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4.v6i32.v6i32(<6 x i32> %o{m}, <6 x i32> %o{a.n + n}, <4 x float> %acc{k}, i32 2, i32 2, i32 0, i32 127, i32 0, i32 127)")
                nacc += 1
    elif a.pattern in ("same", "cross"):
        # Each bf16 MFMA operand is two 8B pieces.  same: pieces at
        # j*sp and j*sp + d (pairing adjacent-offset loads pairs halves of the
        # same operand when d < sp).  cross: pieces at j*8 and j*8 + d, so the
        # offset-sorted neighbours belong to different operands.
        for j in range(nops):
            if a.pattern == "same":
                o0, o1 = j * a.sp, j * a.sp + a.d
            else:
                o0, o1 = j * 8 * 2, j * 8 * 2 + a.d
            body.append(f"  %pa{j} = getelementptr i8, ptr addrspace(3) %bb, i32 {o0}")
            body.append(f"  %pb{j} = getelementptr i8, ptr addrspace(3) %bb, i32 {o1}")
            body.append(f"  %la{j} = load <2 x i32>, ptr addrspace(3) %pa{j}, align 8")
            body.append(f"  %lb{j} = load <2 x i32>, ptr addrspace(3) %pb{j}, align 8")
            body.append(f"  %c{j} = shufflevector <2 x i32> %la{j}, <2 x i32> %lb{j}, <4 x i32> <i32 0, i32 1, i32 2, i32 3>")
            body.append(f"  %o{j} = bitcast <4 x i32> %c{j} to <8 x bfloat>")
        for m in range(a.n):
            for n in range(a.n):
                k = nacc
                phis.append((f"%acc{k}", acc_ty, "zeroinitializer"))
                if use_asm:
                    body.append(asm_mma(f"%acc{k}.n", "<4 x i32>", f"%c{m}", f"%c{a.n + n}", acc_ty, f"%acc{k}"))
                else:
                    body.append(f"  %acc{k}.n = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16(<8 x bfloat> %o{m}, <8 x bfloat> %o{a.n + n}, <4 x float> %acc{k}, i32 0, i32 0, i32 0)")
                nacc += 1
    else:  # direct
        for j in range(a.n):
            o0, o1 = j * a.sp, j * a.sp + a.d
            body.append(f"  %pa{j} = getelementptr i8, ptr addrspace(3) %bb, i32 {o0}")
            body.append(f"  %pb{j} = getelementptr i8, ptr addrspace(3) %bb, i32 {o1}")
            body.append(f"  %la{j} = load <2 x i32>, ptr addrspace(3) %pa{j}, align 8")
            body.append(f"  %lb{j} = load <2 x i32>, ptr addrspace(3) %pb{j}, align 8")
            body.append(f"  %la{j}x = extractelement <2 x i32> %la{j}, i32 0")
            body.append(f"  %la{j}y = extractelement <2 x i32> %la{j}, i32 1")
            body.append(f"  %lb{j}x = extractelement <2 x i32> %lb{j}, i32 0")
            body.append(f"  %lb{j}y = extractelement <2 x i32> %lb{j}, i32 1")
            # consumer chain: v_perm the halves together, then a VALU chain
            phis.append((f"%v{j}", "i32", "0"))
            body.append(f"  %q{j}a = call i32 @llvm.amdgcn.perm(i32 %la{j}x, i32 %lb{j}x, i32 84148994)")
            body.append(f"  %q{j}b = call i32 @llvm.amdgcn.perm(i32 %la{j}y, i32 %lb{j}y, i32 117835012)")
            prev = f"%q{j}a"
            for c in range(a.valu):
                body.append(f"  %r{j}_{c} = mul i32 {prev}, {2 * c + 3}")
                prev = f"%r{j}_{c}"
            body.append(f"  %s{j} = xor i32 {prev}, %q{j}b")
            body.append(f"  %v{j}.n = add i32 %v{j}, %s{j}")
        for k in range(a.mfma):
            phis.append((f"%acc{k}", acc_ty, "zeroinitializer"))
            src = f"%acc{(k + 1) % a.mfma}" if a.mfma > 1 else f"%acc{k}"
            body += mma_on_acc(a.arch, k, src, acc_ty)
        nacc = a.mfma
    for nm, ty, init in phis:
        if a.noloop:
            L.append(f"  {nm} = select i1 true, {ty} {init}, {ty} {init}")
        else:
            L.append(f"  {nm} = phi {ty} [ {init}, %pre ], [ {nm}.n, %loop ]")
    L += body
    if a.barrier:
        L.append("  call void @llvm.amdgcn.s.barrier()")
    if a.noloop:
        L.append("  br label %exit")
    else:
        L.append("  %it.n = add i32 %it, 1")
        L.append("  %lc = icmp slt i32 %it.n, %iters")
        L.append("  br i1 %lc, label %loop, label %exit")
    L.append("exit:")
    L.append("  %t1 = call i64 @llvm.readcyclecounter()")
    L.append("  %dt = sub i64 %t1, %t0")
    L.append(f"  %wv = lshr i32 %tid, {ws.bit_length() - 1}")
    L.append(f"  %bw = mul i32 %bid, {256 // ws}")
    L.append("  %wi = add i32 %bw, %wv")
    L.append("  %cbase = getelementptr i8, ptr addrspace(1) %out, i64 33554432")
    L.append("  %cp = getelementptr i64, ptr addrspace(1) %cbase, i32 %wi")
    L.append("  %islane0 = icmp eq i32 %lane, 0")
    L.append("  br i1 %islane0, label %wr, label %fin")
    L.append("wr:")
    L.append("  store i64 %dt, ptr addrspace(1) %cp, align 8")
    L.append("  br label %fin")
    L.append("fin:")
    L.append("  %g = mul i32 %bid, 256")
    L.append("  %gt = add i32 %g, %tid")
    red = None
    for nm, ty, _ in phis:
        if ty == "i32":
            v = f"{nm}.n"
            body_red = f"{nm}.f"
            L.append(f"  {body_red} = uitofp i32 {v} to float")
            red = body_red if red is None else (L.append(f"  {nm}.r = fadd float {red}, {body_red}") or f"{nm}.r")
        else:
            v = f"{nm}.n"
            L.append(f"  {nm}.e = extractelement {ty} {v}, i32 0")
            red = f"{nm}.e" if red is None else (L.append(f"  {nm}.r = fadd float {red}, {nm}.e") or f"{nm}.r")
    L.append("  %op = getelementptr float, ptr addrspace(1) %out, i32 %gt")
    L.append(f"  store float {red}, ptr addrspace(1) %op, align 4")
    L.append("  ret void")
    L.append("}")
    wpe = f' "amdgpu-waves-per-eu"="{a.wpe}"' if a.wpe else ""
    L.append(f'attributes #0 = {{ "amdgpu-flat-work-group-size"="1,256"{wpe} }}')
    return "\n".join(L) + "\n", lds_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", required=True, choices=["fp6", "same", "cross", "direct"])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--sp", type=int, default=512)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--valu", type=int, default=0)
    ap.add_argument("--mfma", type=int, default=0)
    ap.add_argument("--barrier", type=int, default=0)
    ap.add_argument("--lanestride", type=int, default=8)
    ap.add_argument("--wpe", default="")
    ap.add_argument("--noloop", action="store_true", help="straight-line: loads execute once, outside any loop")
    ap.add_argument("--arch", default="gfx950", choices=sorted(ACC))
    ap.add_argument("--wave", type=int, default=0, help="wavefront size (default: 32 for gfx1250, else 64)")
    ap.add_argument("--consumer", default="auto", choices=["auto", "mfma", "asm"],
                    help="matrix op on loaded operands: auto = MFMA on gfx950, asm elsewhere")
    ap.add_argument("-o", required=True)
    a = ap.parse_args()
    ir, lds = gen(a)
    open(a.o, "w").write(ir)
    print(lds)


if __name__ == "__main__":
    main()
