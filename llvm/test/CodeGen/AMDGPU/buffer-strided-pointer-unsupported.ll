; RUN: split-file %s %t
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/argument.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa -global-isel < %t/argument.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/atomic.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/phi.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/memcpy.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/mixed-use.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/bad-structured-gep.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/wide-index.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/compare.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/cast-out.ll 2>&1 | FileCheck %s
; RUN: llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/unemitted.ll

; Non-atomic loads and stores through locally built strided
; pointers get lowered; the rest should keep saying so instead of
; asserting in instruction selection. The mixed case matters as
; much as the plain ones, since lowering the load and leaving the
; comparison behind would crash just the same.

; CHECK: unsupported buffer strided pointer (address space 9) operation

;--- argument.ll
define i32 @load_strided(ptr addrspace(9) inreg %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}

;--- atomic.ll
define i32 @atomic_strided(ptr addrspace(8) inreg %rsrc, i32 %index) {
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) (ptr addrspace(9), ...) @llvm.structured.gep.p9(ptr addrspace(9) elementtype([0 x target("amdgpu.stridemark")]) %p, i32 %index)
  %v = atomicrmw add ptr addrspace(9) %q, i32 1 monotonic, align 4
  ret i32 %v
}
declare ptr addrspace(9) @llvm.structured.gep.p9(ptr addrspace(9), ...)

;--- phi.ll
define i32 @phi_strided(ptr addrspace(8) inreg %rsrc, i32 %index, i1 %c) {
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) (ptr addrspace(9), ...) @llvm.structured.gep.p9(ptr addrspace(9) elementtype([0 x target("amdgpu.stridemark")]) %p, i32 %index)
  br i1 %c, label %a, label %b
a:
  br label %e
b:
  %s = getelementptr i8, ptr addrspace(9) %q, i32 4
  br label %e
e:
  %t = phi ptr addrspace(9) [ %q, %a ], [ %s, %b ]
  %v = load i32, ptr addrspace(9) %t, align 4
  ret i32 %v
}
declare ptr addrspace(9) @llvm.structured.gep.p9(ptr addrspace(9), ...)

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
define i32 @load_and_compare(ptr addrspace(8) inreg %rsrc, i32 %index) {
  %p = addrspacecast ptr addrspace(8) %rsrc to ptr addrspace(9)
  %q = call ptr addrspace(9) (ptr addrspace(9), ...) @llvm.structured.gep.p9(ptr addrspace(9) elementtype([0 x target("amdgpu.stridemark")]) %p, i32 %index)
  %v = load i32, ptr addrspace(9) %q, align 4
  %c = icmp eq ptr addrspace(9) %q, null
  %e = zext i1 %c to i32
  %s = add i32 %v, %e
  ret i32 %s
}
declare ptr addrspace(9) @llvm.structured.gep.p9(ptr addrspace(9), ...)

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

;--- compare.ll
define i1 @compare_strided(ptr addrspace(8) inreg %r) {
  %p = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %c = icmp eq ptr addrspace(9) %p, null
  ret i1 %c
}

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

define private i32 @dead_private(ptr addrspace(9) %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}

define i32 @ignored_and_dead(ptr addrspace(9) %p, ptr addrspace(8) inreg %r) {
  %q = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %s = getelementptr i8, ptr addrspace(9) %q, i32 4
  ret i32 0
}
