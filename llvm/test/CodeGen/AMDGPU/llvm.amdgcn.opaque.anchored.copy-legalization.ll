; RUN: llc -mtriple=amdgpu7.00 -global-isel=0 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu7.00 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s

; The anchored copy shares the plain copy's SelectionDAG legalization, so
; a one-element vector and a 16-bit type without 16-bit instructions both
; reach a whole-register pseudo.

define i16 @i16(i16 %x) {
; CHECK-LABEL: i16:
; CHECK: ; kill: def $vgpr0 killed $vgpr0 killed $exec
  %y = call i16 @llvm.amdgcn.opaque.anchored.copy.i16(i16 %x)
  %z = add i16 %y, 1
  ret i16 %z
}

define <1 x i32> @v1i32(<1 x i32> %x) {
; CHECK-LABEL: v1i32:
; CHECK: ; kill: def $vgpr0 killed $vgpr0 killed $exec
  %y = call <1 x i32> @llvm.amdgcn.opaque.anchored.copy.v1i32(<1 x i32> %x)
  ret <1 x i32> %y
}

define <4 x half> @v4f16(<4 x half> %x) {
; CHECK-LABEL: v4f16:
; CHECK: ; kill:
  %y = call <4 x half> @llvm.amdgcn.opaque.anchored.copy.v4f16(<4 x half> %x)
  ret <4 x half> %y
}

declare i16 @llvm.amdgcn.opaque.anchored.copy.i16(i16)
declare <1 x i32> @llvm.amdgcn.opaque.anchored.copy.v1i32(<1 x i32>)
declare <4 x half> @llvm.amdgcn.opaque.anchored.copy.v4f16(<4 x half>)
