; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -global-isel < %s | FileCheck %s
; A pending flat load may be VMEM, so the monotonic atomic after it keeps
; its own single-access wait even when an earlier atomic had one.
; CHECK-LABEL: f:
; CHECK: global_atomic_min_num_f32
; CHECK: flat_load_b32
; CHECK: s_wait_xcnt 0x0
; CHECK: global_atomic_add_f32
define float @f(ptr addrspace(1) %p, ptr %q, ptr addrspace(1) %r, float %v) {
  %x = call float @llvm.amdgcn.global.atomic.fmin.num.f32.p1.f32(ptr addrspace(1) %p, float %v)
  %a = load float, ptr %q, align 4
  %y = atomicrmw fadd ptr addrspace(1) %r, float %v monotonic, align 4
  %s = fadd float %a, %x
  %t = fadd float %s, %y
  ret float %t
}
declare float @llvm.amdgcn.global.atomic.fmin.num.f32.p1.f32(ptr addrspace(1), float)
