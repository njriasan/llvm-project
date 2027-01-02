; RUN: split-file %s %t
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/kernel-argument.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa -global-isel < %t/kernel-argument.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/wide-ptrtoint.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/aggregate.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/memcpy.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/mixed-use.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/bad-structured-gep.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/wide-index.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/cast-out.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/partword-atomic.ll 2>&1 | FileCheck %s --check-prefix=PARTWORD
; RUN: llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/dead-partword.ll
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/byval.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/sret.ll 2>&1 | FileCheck %s
; RUN: not opt -S -mtriple=amdgpu9.42-amd-amdhsa -passes=amdgpu-lower-buffer-fat-pointers < %t/inline-asm.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/invoke.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/global9.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/fptr9.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/call-byval.ll 2>&1 | FileCheck %s
; RUN: llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/unemitted.ll

; What the remapping and the lowering don't cover should keep saying
; so instead of asserting in instruction selection. The mixed case
; matters as much as the plain ones, since lowering the load and
; leaving the vector behind would crash just the same.

; PARTWORD: unsupported buffer strided pointer (address space 9) operation
; CHECK: unsupported buffer strided pointer (address space 9) operation

;--- kernel-argument.ll
define amdgpu_kernel void @kernel_strided(ptr addrspace(9) %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  %q = getelementptr i8, ptr addrspace(9) %p, i32 4
  store i32 %v, ptr addrspace(9) %q, align 4
  ret void
}

;--- wide-ptrtoint.ll
define i64 @wide_ptrtoint(ptr addrspace(8) inreg %rsrc, i32 %index) {
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9) %p, i32 %index)
  %v = load i32, ptr addrspace(9) %q, align 4
  %n = ptrtoint ptr addrspace(9) %q to i64
  %e = zext i32 %v to i64
  %s = add i64 %n, %e
  ret i64 %s
}
declare ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9), i32)

;--- aggregate.ll
define i32 @aggregate_strided(ptr addrspace(8) inreg %rsrc, i32 %index) {
  %slot = alloca { ptr addrspace(9), i32 }, align 32, addrspace(5)
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9) %p, i32 %index)
  %a = insertvalue { ptr addrspace(9), i32 } poison, ptr addrspace(9) %q, 0
  store { ptr addrspace(9), i32 } %a, ptr addrspace(5) %slot, align 32
  %m = load { ptr addrspace(9), i32 }, ptr addrspace(5) %slot, align 32
  %t = extractvalue { ptr addrspace(9), i32 } %m, 0
  %v = load i32, ptr addrspace(9) %t, align 4
  ret i32 %v
}
declare ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9), i32)

;--- memcpy.ll
define void @memcpy_strided(ptr addrspace(8) inreg %rsrc, ptr addrspace(1) %dst, i32 %index) {
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) (ptr addrspace(9), ...) @llvm.structured.gep.p9(ptr addrspace(9) elementtype([0 x target("amdgpu.stridemark")]) %p, i32 %index)
  call void @llvm.memcpy.p1.p9.i64(ptr addrspace(1) %dst, ptr addrspace(9) %q, i64 16, i1 false)
  ret void
}
declare ptr addrspace(9) @llvm.structured.gep.p9(ptr addrspace(9), ...)
declare void @llvm.memcpy.p1.p9.i64(ptr addrspace(1), ptr addrspace(9), i64, i1)

;--- mixed-use.ll
define i32 @load_and_vector(ptr addrspace(8) inreg %rsrc, i32 %index, <2 x ptr addrspace(9)> %ps) {
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9) %p, i32 %index)
  %v = load i32, ptr addrspace(9) %q, align 4
  %t = extractelement <2 x ptr addrspace(9)> %ps, i32 0
  %w = load i32, ptr addrspace(9) %t, align 4
  %s = add i32 %v, %w
  ret i32 %s
}
declare ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9), i32)

;--- bad-structured-gep.ll
define i32 @not_stridemark(ptr addrspace(8) inreg %rsrc, i32 %index) {
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) (ptr addrspace(9), ...) @llvm.structured.gep.p9(ptr addrspace(9) elementtype([0 x i32]) %p, i32 %index)
  %v = load i32, ptr addrspace(9) %q, align 4
  ret i32 %v
}
declare ptr addrspace(9) @llvm.structured.gep.p9(ptr addrspace(9), ...)

;--- wide-index.ll
define i32 @wide_index(ptr addrspace(8) inreg %rsrc, i64 %index) {
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) (ptr addrspace(9), ...) @llvm.structured.gep.p9(ptr addrspace(9) elementtype([0 x target("amdgpu.stridemark")]) %p, i64 %index)
  %v = load i32, ptr addrspace(9) %q, align 4
  ret i32 %v
}
declare ptr addrspace(9) @llvm.structured.gep.p9(ptr addrspace(9), ...)


;--- cast-out.ll
define i32 @cast_out(ptr addrspace(8) inreg %r) {
  %p = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %g = addrspacecast ptr addrspace(9) %p to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %g, align 4
  ret i32 %v
}

;--- unemitted.ll
@strided_in_data = addrspace(1) global ptr addrspace(9) null

define available_externally i32 @available(ptr addrspace(9) %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}

define available_externally void @available_unsupported(ptr addrspace(9) %p, ptr addrspace(1) %d) {
  call void @llvm.memcpy.p1.p9.i64(ptr addrspace(1) %d, ptr addrspace(9) %p, i64 16, i1 false)
  ret void
}
declare void @llvm.memcpy.p1.p9.i64(ptr addrspace(1), ptr addrspace(9), i64, i1)

define private i32 @dead_private(ptr addrspace(9) %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}

define i32 @ignored_and_dead(ptr addrspace(9) %p, ptr addrspace(8) inreg %r) {
  %q = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %s = getelementptr i8, ptr addrspace(9) %q, i32 4
  ret i32 0
}

;--- partword-atomic.ll
; Widening this to a dword could cross a record boundary, and masking
; the offset doesn't align the base or the stride.
define i8 @partword(ptr addrspace(8) inreg %rsrc, i32 %index, i8 %v) {
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9) %p, i32 %index)
  %x = atomicrmw add ptr addrspace(9) %q, i8 %v syncscope("agent") monotonic, align 1
  ret i8 %x
}
declare ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9), i32)

;--- dead-partword.ll
define i32 @f(ptr addrspace(8) inreg %r) {
entry:
  ret i32 0
dead:
  %p = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %x = atomicrmw add ptr addrspace(9) %p, i8 1 syncscope("agent") monotonic, align 1
  %y = zext i8 %x to i32
  ret i32 %y
}

;--- byval.ll
; The element type doesn't appear in the function type, so this needs
; asking directly.
define i32 @byval_strided(ptr addrspace(5) byval(ptr addrspace(9)) %a) {
  ret i32 0
}

;--- sret.ll
define void @sret_strided(ptr addrspace(5) sret(ptr addrspace(9)) %a) {
  ret void
}

;--- inline-asm.ll
; Through llc this dies in uniformity analysis before the lowering
; runs, so the RUN above exercises the pass directly.
define i32 @asm_strided(ptr addrspace(9) %p) {
  %v = call i32 asm "", "=r,0"(ptr addrspace(9) %p)
  ret i32 %v
}

;--- invoke.ll
declare i32 @ext(ptr addrspace(9))
declare i32 @__gxx_personality_v0(...)
define i32 @invoke_strided(ptr addrspace(9) %p) personality ptr @__gxx_personality_v0 {
  %v = invoke i32 @ext(ptr addrspace(9) %p) to label %ok unwind label %lp
ok:
  ret i32 %v
lp:
  %l = landingpad { ptr, i32 } cleanup
  ret i32 0
}

;--- global9.ll
@g = addrspace(9) global i32 0
define i32 @global_strided() {
  %v = load i32, ptr addrspace(9) @g, align 4
  ret i32 %v
}

;--- fptr9.ll
define i32 @fptr_strided(ptr addrspace(9) %p) {
  %v = call addrspace(9) i32 %p()
  ret i32 %v
}

;--- call-byval.ll
declare void @ext(ptr addrspace(5) byval(ptr addrspace(9)))
define void @f(ptr addrspace(5) %a) {
  call void @ext(ptr addrspace(5) byval(ptr addrspace(9)) %a)
  ret void
}
