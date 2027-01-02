; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -stop-after=amdgpu-isel < %s | FileCheck %s -check-prefixes=SDAG
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -global-isel -stop-after=instruction-select < %s | FileCheck %s -check-prefixes=GISEL

; Baseline checks: the comments state the intended end state, while the
; checks pin today's output so a fix shows up as a check diff.

; Image atomics are atomic accesses, not volatile ones. The ordered memory
; operand is what machine passes and the memory legalizer key off, so that's
; all these checks pin; the copies around the instruction aren't the point.

define i32 @image_add(i32 %data, i32 %s, <8 x i32> inreg %rsrc) {
  ; SDAG-LABEL: name: image_add
  ; SDAG: IMAGE_ATOMIC_ADD_V1_V1_gfx11 {{.*}} :: (dereferenceable load store syncscope("singlethread") monotonic (s32), addrspace 8)
  ; GISEL-LABEL: name: image_add
  ; GISEL: IMAGE_ATOMIC_ADD_V1_V1_gfx11 {{.*}} :: (dereferenceable load store syncscope("singlethread") monotonic (i32), addrspace 8)
  %v = call i32 @llvm.amdgcn.image.atomic.add.1d.i32.i32(i32 %data, i32 %s, <8 x i32> %rsrc, i32 0, i32 0)
  ret i32 %v
}

define i32 @image_cmpswap(i32 %cmp, i32 %swap, i32 %s, <8 x i32> inreg %rsrc) {
  ; SDAG-LABEL: name: image_cmpswap
  ; SDAG: IMAGE_ATOMIC_CMPSWAP_V2_V1_gfx11 {{.*}} :: (dereferenceable load store syncscope("singlethread") monotonic (s32), addrspace 8)
  ; GISEL-LABEL: name: image_cmpswap
  ; GISEL: IMAGE_ATOMIC_CMPSWAP_V2_V1_gfx11 {{.*}} :: (dereferenceable load store syncscope("singlethread") monotonic (i32), addrspace 8)
  %v = call i32 @llvm.amdgcn.image.atomic.cmpswap.1d.i32.i32(i32 %cmp, i32 %swap, i32 %s, <8 x i32> %rsrc, i32 0, i32 0)
  ret i32 %v
}

; Selection picks the no-return form when the result dies, and the operand
; has to survive that.
define void @image_add_noret(i32 %data, i32 %s, <8 x i32> inreg %rsrc) {
  ; SDAG-LABEL: name: image_add_noret
  ; SDAG: IMAGE_ATOMIC_ADD_NORTN_V1_V1_gfx11 {{.*}} :: (dereferenceable load store syncscope("singlethread") monotonic (s32), addrspace 8)
  ; GISEL-LABEL: name: image_add_noret
  ; GISEL: IMAGE_ATOMIC_ADD_NORTN_V1_V1_gfx11 {{.*}} :: (dereferenceable load store syncscope("singlethread") monotonic (i32), addrspace 8)
  %v = call i32 @llvm.amdgcn.image.atomic.add.1d.i32.i32(i32 %data, i32 %s, <8 x i32> %rsrc, i32 0, i32 0)
  ret void
}

declare i32 @llvm.amdgcn.image.atomic.add.1d.i32.i32(i32, i32, <8 x i32>, i32, i32)
declare i32 @llvm.amdgcn.image.atomic.cmpswap.1d.i32.i32(i32, i32, i32, <8 x i32>, i32, i32)
