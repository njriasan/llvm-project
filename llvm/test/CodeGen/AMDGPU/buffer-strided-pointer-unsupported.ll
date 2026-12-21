; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %s 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa -global-isel < %s 2>&1 | FileCheck %s

; Buffer strided pointers don't have a lowering yet. The backend should
; say that instead of asserting in instruction selection.

; CHECK: buffer strided pointers (address space 9) are not supported yet

define i32 @load_strided(ptr addrspace(9) inreg %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}
