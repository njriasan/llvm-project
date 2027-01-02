; RUN: split-file %s %t
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/load.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa -global-isel < %t/load.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/compare.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/cast-out.ll 2>&1 | FileCheck %s
; RUN: llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/unemitted.ll
; RUN: not llc -filetype=null -O0 -mtriple=amdgpu9.42-amd-amdhsa < %t/dead.ll 2>&1 | FileCheck %s
; RUN: not llc -filetype=null -mtriple=amdgpu9.42-amd-amdhsa < %t/ae-callee.ll 2>&1 | FileCheck %s

; Buffer strided pointers don't have a lowering yet. The backend should
; say that instead of asserting in instruction selection, whatever the
; live use is, while functions and chains that never reach selection
; keep compiling.

; CHECK: buffer strided pointers (address space 9) are not supported yet

;--- load.ll
define i32 @load_strided(ptr addrspace(9) inreg %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}

;--- compare.ll
define i1 @compare_strided(ptr addrspace(8) inreg %r) {
  %p = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %c = icmp eq ptr addrspace(9) %p, null
  ret i1 %c
}

;--- cast-out.ll
define i32 @cast_out(ptr addrspace(8) inreg %r) {
  %p = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %g = addrspacecast ptr addrspace(9) %p to ptr addrspace(1)
  %v = load i32, ptr addrspace(1) %g, align 4
  ret i32 %v
}

;--- unemitted.ll
@strided_in_data = addrspace(1) global ptr addrspace(9) null

define available_externally i32 @available(ptr addrspace(9) %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}

define private i32 @dead_private(ptr addrspace(9) %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}

define internal i32 @dead_internal(ptr addrspace(9) %p) {
  %v = load i32, ptr addrspace(9) %p, align 4
  ret i32 %v
}

define i32 @ignored_and_dead(ptr addrspace(9) %p, ptr addrspace(8) inreg %r) {
  %q = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %s = getelementptr i8, ptr addrspace(9) %q, i32 4
  ret i32 0
}

;--- dead.ll
define i32 @f(ptr addrspace(8) inreg %r) {
  %q = addrspacecast ptr addrspace(8) %r to ptr addrspace(9)
  %s = getelementptr i8, ptr addrspace(9) %q, i32 4
  ret i32 0
}

;--- ae-callee.ll
define internal i32 @f(ptr addrspace(9) %p) {
  %v = load i32, ptr addrspace(9) %p
  ret i32 %v
}
define available_externally i32 @h(ptr addrspace(9) %p) {
  %v = call i32 @f(ptr addrspace(9) %p)
  ret i32 %v
}
