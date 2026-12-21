; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel < %s | FileCheck %s
; Load-only metadata must not move onto the buffer intrinsic call.
; CHECK-LABEL: f:
; CHECK: buffer_load_dword
define i32 @f(ptr addrspace(8) inreg %r, i32 %i) {
  %p = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %q = call ptr addrspace(9) (ptr addrspace(9), ...) @llvm.structured.gep.p9(ptr addrspace(9) elementtype([0 x target("amdgpu.stridemark", 16)]) %p, i32 %i)
  %v = load i32, ptr addrspace(9) %q, align 4, !noundef !{}
  ret i32 %v
}
declare ptr addrspace(9) @llvm.structured.gep.p9(ptr addrspace(9), ...)
