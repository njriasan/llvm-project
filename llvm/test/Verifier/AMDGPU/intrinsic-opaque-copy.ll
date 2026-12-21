; RUN: not llvm-as %s --disable-output 2>&1 | FileCheck %s

target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256-p8:128:128-p9:192:256-p10:128:128-p11:128:128-p12:64:64-p13:64:64-p14:64:64-p15:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9:10:11:12:13:14:15"
target triple = "amdgcn-amd-amdhsa"

; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.anchored.copy requires a 16, 32 or 64 bit scalar
; CHECK: llvm.amdgcn.opaque.anchored.copy requires a 16, 32 or 64 bit scalar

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
declare i1 @llvm.amdgcn.opaque.anchored.copy.i1(i1)
declare ptr addrspace(8) @llvm.amdgcn.opaque.anchored.copy.p8(ptr addrspace(8))
