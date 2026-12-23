; RUN: split-file %s %t
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/argument.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel < %t/argument.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/wide-ptrtoint.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/phi.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/memcpy.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/mixed-use.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/bad-structured-gep.ll 2>&1 | FileCheck %s --check-prefix=CHECK
; RUN: not llc -mtriple=amdgpu9.42-amd-amdhsa < %t/wide-index.ll 2>&1 | FileCheck %s --check-prefix=CHECK

; Loads, stores and atomics through locally built strided pointers
; get lowered; the rest should keep saying so instead of
; asserting in instruction selection. The mixed case matters as
; much as the plain ones, since lowering the load and leaving the
; comparison behind would crash just the same.

; CHECK: unsupported buffer strided pointer (address space 9) operation

;--- argument.ll
define i32 @load_strided(ptr addrspace(9) inreg %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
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
