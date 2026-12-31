; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1310 -mattr=-vopd -global-isel=0 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx1310 -mattr=-vopd -global-isel=1 -verify-machineinstrs < %s | FileCheck %s
; RUN: not llc -mtriple=amdgpu9.50-amd-amdhsa -global-isel=0 -filetype=null < %s 2>&1 | FileCheck --check-prefix=ERR %s
; RUN: not llc -mtriple=amdgpu9.50-amd-amdhsa -global-isel=1 -filetype=null < %s 2>&1 | FileCheck --check-prefix=ERR %s

declare void @llvm.amdgcn.s.sleep.var(i32)

; CHECK-LABEL: sleep:
; CHECK: s_sleep_var 10
; ERR: error: {{.*}}in function @sleep void (): llvm.amdgcn.s.sleep.var requires target feature 'gfx12-insts'
define amdgpu_kernel void @sleep() {
  call void @llvm.amdgcn.s.sleep.var(i32 10)
  ret void
}
