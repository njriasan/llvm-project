; RUN: split-file %s %t
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/kernel-argument.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel < %t/kernel-argument.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/wide-ptrtoint.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/aggregate.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/memcpy.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/mixed-use.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/bad-structured-gep.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/wide-index.ll 2>&1 | FileCheck %s --check-prefix=CHECK

; What the remapping and the lowering don't cover should keep saying
; so instead of asserting in instruction selection. The mixed case
; matters as much as the plain ones, since lowering the load and
; leaving the vector behind would crash just the same.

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
