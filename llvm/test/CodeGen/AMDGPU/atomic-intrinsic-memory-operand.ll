; RUN: llc -mtriple=amdgpu12.00-amd-amdhsa -stop-after=amdgpu-isel < %s | FileCheck %s -check-prefixes=SDAG
; RUN: llc -mtriple=amdgpu12.00-amd-amdhsa -global-isel -stop-after=instruction-select < %s | FileCheck %s -check-prefixes=GISEL

; The ordered add shares the min/max memory-operand case, but no target
; that selects it needs a single-access wait, so the operand itself is
; what this pins.

define i64 @ordered_add(ptr addrspace(1) %p, i64 %v) {
  ; SDAG-LABEL: name: ordered_add
  ; SDAG: GLOBAL_ATOMIC_ORDERED_ADD_B64_RTN {{.*}} :: (dereferenceable load store syncscope("singlethread") monotonic (s64) on %ir.p, addrspace 1)
  ; GISEL-LABEL: name: ordered_add
  ; GISEL: GLOBAL_ATOMIC_ORDERED_ADD_B64_RTN {{.*}} :: (dereferenceable load store syncscope("singlethread") monotonic (i64) on %ir.p, addrspace 1)
  %x = call i64 @llvm.amdgcn.global.atomic.ordered.add.b64(ptr addrspace(1) %p, i64 %v)
  ret i64 %x
}

declare i64 @llvm.amdgcn.global.atomic.ordered.add.b64(ptr addrspace(1), i64)
