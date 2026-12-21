; RUN: llc -mtriple=amdgpu9.50 -global-isel=0 -verify-machineinstrs < %s | FileCheck %s --implicit-check-not=v_fma
; RUN: llc -mtriple=amdgpu9.50 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --implicit-check-not=v_fma
; RUN: llc -mtriple=amdgpu6.00 -global-isel=0 -verify-machineinstrs < %s | FileCheck %s --implicit-check-not=v_fma
; RUN: llc -mtriple=amdgpu6.00 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --implicit-check-not=v_fma
; RUN: llc -mtriple=amdgpu12.50 -global-isel=1 -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --implicit-check-not=v_fma

; The fence accepts any floating-point vector Clang can write. Odd vectors
; have no register class and wide ones need more than one register, so
; GlobalISel pads or splits the fence instead of rebuilding the source type
; around it, which used to cycle in the legalizer. A scalar half fence on
; gfx6 reaches integer promotion after soft promotion.

define <3 x half> @v3f16(<3 x half> %a, <3 x half> %b, <3 x half> %c) {
; CHECK-LABEL: v3f16:
; CHECK: ;ARITH_FENCE
  %m = fmul reassoc contract <3 x half> %a, %b
  %f = call <3 x half> @llvm.arithmetic.fence.v3f16(<3 x half> %m)
  %r = fadd reassoc contract <3 x half> %f, %c
  ret <3 x half> %r
}

define <13 x float> @v13f32(<13 x float> %a, <13 x float> %b) {
; CHECK-LABEL: v13f32:
; CHECK: ;ARITH_FENCE
  %m = fmul <13 x float> %a, %b
  %f = call <13 x float> @llvm.arithmetic.fence.v13f32(<13 x float> %m)
  ret <13 x float> %f
}

define <17 x float> @v17f32(<17 x float> %a, <17 x float> %b) {
; CHECK-LABEL: v17f32:
; CHECK: ;ARITH_FENCE
  %m = fmul <17 x float> %a, %b
  %f = call <17 x float> @llvm.arithmetic.fence.v17f32(<17 x float> %m)
  ret <17 x float> %f
}

define <7 x double> @v7f64(<7 x double> %a, <7 x double> %b) {
; CHECK-LABEL: v7f64:
; CHECK: ;ARITH_FENCE
  %m = fmul <7 x double> %a, %b
  %f = call <7 x double> @llvm.arithmetic.fence.v7f64(<7 x double> %m)
  ret <7 x double> %f
}

define <32 x half> @v32f16(<32 x half> %a) {
; CHECK-LABEL: v32f16:
; CHECK: ;ARITH_FENCE
  %f = call <32 x half> @llvm.arithmetic.fence.v32f16(<32 x half> %a)
  ret <32 x half> %f
}

define half @f16(half %a, half %b, half %c) {
; CHECK-LABEL: f16:
; CHECK: ;ARITH_FENCE
  %m = fmul reassoc contract half %a, %b
  %f = call half @llvm.arithmetic.fence.f16(half %m)
  %r = fadd reassoc contract half %f, %c
  ret half %r
}

declare <3 x half> @llvm.arithmetic.fence.v3f16(<3 x half>)
declare <13 x float> @llvm.arithmetic.fence.v13f32(<13 x float>)
declare <17 x float> @llvm.arithmetic.fence.v17f32(<17 x float>)
declare <7 x double> @llvm.arithmetic.fence.v7f64(<7 x double>)
declare <32 x half> @llvm.arithmetic.fence.v32f16(<32 x half>)
declare half @llvm.arithmetic.fence.f16(half)
