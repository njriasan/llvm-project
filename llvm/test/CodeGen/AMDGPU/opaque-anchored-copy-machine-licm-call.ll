; RUN: llc -mtriple=amdgpu9.50 -O2 -global-isel=0 -stop-after=early-machinelicm -simplify-mir -o - %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.50 -O2 -global-isel=1 -global-isel-abort=1 -stop-after=early-machinelicm -simplify-mir -o - %s | FileCheck %s

; A call passes its argument and result in physical registers, so the add
; feeding the call is only in the anchored closure if machine LICM follows
; those registers. The unrelated loop increment constant still hoists to
; the entry block, which keeps the physical-register walk honest: following
; a call must not anchor the whole loop.

target triple = "amdgcn-amd-amdhsa"
declare i32 @callee(i32)

define i32 @f(i32 %a, i32 %b, i32 %n) {
; CHECK-LABEL: name: f
; CHECK: .entry:
; CHECK: S_MOV_B32 1
; CHECK: .loop:
; CHECK: V_ADD_U32_e64
; CHECK: $vgpr0 = COPY
; CHECK: SI_CALL {{.*}}implicit $vgpr0{{.*}}implicit-def $vgpr0
; CHECK: OPAQUE_ANCHORED_COPY
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %acc1, %loop ]
  %x = add i32 %a, %b
  %y = call i32 @callee(i32 %x)
  %p = call i32 @llvm.amdgcn.opaque.anchored.copy.i32(i32 %y)
  %acc1 = add i32 %acc, %p
  %i1 = add i32 %i, 1
  %cmp = icmp ult i32 %i1, %n
  br i1 %cmp, label %loop, label %exit
exit:
  ret i32 %acc1
}

declare i32 @llvm.amdgcn.opaque.anchored.copy.i32(i32)
