; RUN: not llvm-as %s --disable-output 2>&1 | FileCheck %s

target triple = "amdgcn-amd-amdhsa"

; The ranges are the counter field widths. A count outside its field used
; to wrap in a combined wait, and all ones erased the wait entirely.

; CHECK: immarg value 64 for arg 0 out of range [0,64)
; CHECK: immarg value 64 for arg 0 out of range [0,64)
; CHECK: immarg value 64 for arg 0 out of range [0,64)
; CHECK: immarg value 32 for arg 0 out of range [0,32)
; CHECK: immarg value 64 for arg 0 out of range [0,64)
; CHECK: immarg value 8 for arg 0 out of range [0,8)
; CHECK: immarg value 8 for arg 0 out of range [0,8)
; CHECK: immarg value -1 for arg 0 out of range [0,64)
define void @f() {
  call void @llvm.amdgcn.s.wait.loadcnt(i16 64)
  call void @llvm.amdgcn.s.wait.storecnt(i16 64)
  call void @llvm.amdgcn.s.wait.dscnt(i16 64)
  call void @llvm.amdgcn.s.wait.kmcnt(i16 32)
  call void @llvm.amdgcn.s.wait.samplecnt(i16 64)
  call void @llvm.amdgcn.s.wait.bvhcnt(i16 8)
  call void @llvm.amdgcn.s.wait.expcnt(i16 8)
  call void @llvm.amdgcn.s.wait.loadcnt(i16 -1)
  ret void
}

declare void @llvm.amdgcn.s.wait.loadcnt(i16)
declare void @llvm.amdgcn.s.wait.storecnt(i16)
declare void @llvm.amdgcn.s.wait.dscnt(i16)
declare void @llvm.amdgcn.s.wait.kmcnt(i16)
declare void @llvm.amdgcn.s.wait.samplecnt(i16)
declare void @llvm.amdgcn.s.wait.bvhcnt(i16)
declare void @llvm.amdgcn.s.wait.expcnt(i16)
