; RUN: not llvm-as %s --disable-output 2>&1 | FileCheck %s

target datalayout = "e-p8:128:128"
target triple = "amdgcn-amd-amdhsa"

; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.anchored.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.anchored.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar


define i1 @i1(i1 %x) {
  %y = call i1 @llvm.amdgcn.opaque.copy.i1(i1 %x)
  ret i1 %y
}

define i8 @i8(i8 %x) {
  %y = call i8 @llvm.amdgcn.opaque.copy.i8(i8 %x)
  ret i8 %y
}

define i128 @i128(i128 %x) {
  %y = call i128 @llvm.amdgcn.opaque.copy.i128(i128 %x)
  ret i128 %y
}

; Bitcast this to <4 x i32> first.
define ptr addrspace(8) @buffer_ptr(ptr addrspace(8) %x) {
  %y = call ptr addrspace(8) @llvm.amdgcn.opaque.copy.p8(ptr addrspace(8) %x)
  ret ptr addrspace(8) %y
}

define <6 x i32> @v6i32(<6 x i32> %x) {
  %y = call <6 x i32> @llvm.amdgcn.opaque.copy.v6i32(<6 x i32> %x)
  ret <6 x i32> %y
}

define <2 x ptr addrspace(1)> @v2p1(<2 x ptr addrspace(1)> %x) {
  %y = call <2 x ptr addrspace(1)> @llvm.amdgcn.opaque.copy.v2p1(<2 x ptr addrspace(1)> %x)
  ret <2 x ptr addrspace(1)> %y
}

; The anchored copy shares the check, and names itself in the diagnostic.
define i1 @anchored_i1(i1 %x) {
  %y = call i1 @llvm.amdgcn.opaque.anchored.copy.i1(i1 %x)
  ret i1 %y
}

define ptr addrspace(8) @anchored_buffer_ptr(ptr addrspace(8) %x) {
  %y = call ptr addrspace(8) @llvm.amdgcn.opaque.anchored.copy.p8(ptr addrspace(8) %x)
  ret ptr addrspace(8) %y
}

declare i1 @llvm.amdgcn.opaque.copy.i1(i1)
declare i8 @llvm.amdgcn.opaque.copy.i8(i8)
declare i128 @llvm.amdgcn.opaque.copy.i128(i128)
declare ptr addrspace(8) @llvm.amdgcn.opaque.copy.p8(ptr addrspace(8))
declare <6 x i32> @llvm.amdgcn.opaque.copy.v6i32(<6 x i32>)
declare <2 x ptr addrspace(1)> @llvm.amdgcn.opaque.copy.v2p1(<2 x ptr addrspace(1)>)

define <6 x i16> @v6i16(<6 x i16> %x) {
  %y = call <6 x i16> @llvm.amdgcn.opaque.copy.v6i16(<6 x i16> %x)
  ret <6 x i16> %y
}

declare <6 x i16> @llvm.amdgcn.opaque.copy.v6i16(<6 x i16>)
declare i1 @llvm.amdgcn.opaque.anchored.copy.i1(i1)
declare ptr addrspace(8) @llvm.amdgcn.opaque.anchored.copy.p8(ptr addrspace(8))
