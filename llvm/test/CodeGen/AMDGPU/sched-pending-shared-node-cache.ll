; REQUIRES: asserts
; RUN: llc -mtriple=amdgpu9.50 -misched-limit=1 -verify-misched < %s | FileCheck %s

; The call copy is the only top-available node and also sits in the bottom
; pending queue. Scheduling it from the bottom reorders the top queue, so the
; cached top candidate has to go; keeping it trips the re-pick assertion.

; CHECK-LABEL: f:
; CHECK: s_endpgm

declare void @c(i32)
define amdgpu_kernel void @f(i32 %x) nounwind {
  call void @c(i32 %x)
  ret void
}
