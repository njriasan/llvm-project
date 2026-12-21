; RUN: opt -S -passes=gvn < %s | FileCheck %s

target triple = "amdgpu9.42-amd-amdhsa"

; A robust access can be larger than the object behind the descriptor,
; so alias analysis has to know add.index returns a pointer into the
; same buffer. Otherwise GVN reuses the first load across the store.
@g = internal addrspace(1) global [1 x i32] zeroinitializer

define i64 @f(i32 %i, i32 %v, i32 inreg %flags) {
; CHECK-LABEL: define i64 @f(
; CHECK: %before = load <4 x i32>, ptr addrspace(9) %q
; CHECK: store i32 %v, ptr addrspace(1) @g
; CHECK: %after = load <4 x i32>, ptr addrspace(9) %q
  %p = call ptr addrspace(9) @llvm.amdgcn.make.buffer.rsrc.p9.p1.i32(ptr addrspace(1) @g, i16 4, i32 1, i32 %flags)
  %q = call ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9) %p, i32 %i)
  %before = load <4 x i32>, ptr addrspace(9) %q, align 4
  store i32 %v, ptr addrspace(1) @g, align 4
  %after = load <4 x i32>, ptr addrspace(9) %q, align 4
  %a = extractelement <4 x i32> %before, i32 0
  %b = extractelement <4 x i32> %after, i32 0
  %a64 = zext i32 %a to i64
  %b64 = zext i32 %b to i64
  %s = shl i64 %b64, 32
  %r = or i64 %s, %a64
  ret i64 %r
}

declare ptr addrspace(9) @llvm.amdgcn.buffer.strided.add.index(ptr addrspace(9), i32)
declare ptr addrspace(9) @llvm.amdgcn.make.buffer.rsrc.p9.p1.i32(ptr addrspace(1), i16, i32, i32)

!llvm.module.flags = !{!0}
!0 = !{i32 7, !"amdgpu.buffer.oob.mode", i32 2}
