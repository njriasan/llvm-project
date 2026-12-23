; RUN: llc -mtriple=amdgpu9.50 -global-isel=0 -O2 -stop-after=early-machinelicm < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.50 -global-isel=1 -O2 -stop-after=early-machinelicm < %s | FileCheck %s

; Machine LICM won't touch an instruction with an unmodeled side effect, so
; the pseudo instruction is still in the loop body here. The invariant add
; feeding it is fair game and has been hoisted into the entry block, which
; matches what the IR-level LICM test shows.

; CHECK-LABEL: name: licm
; CHECK:       {{bb.[0-9]+.entry:}}
; CHECK:         V_ADD_U32
; CHECK-NOT:     OPAQUE_COPY
; CHECK:       {{bb.[0-9]+.loop:}}
; CHECK:         OPAQUE_COPY
; CHECK:       {{bb.[0-9]+.exit:}}
define i32 @licm(i32 %a, i32 %b, i32 %n) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %acc1, %loop ]
  %inv = add i32 %a, %b
  %pin = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %inv)
  %acc1 = add i32 %acc, %pin
  %i1 = add i32 %i, 1
  %c = icmp ult i32 %i1, %n
  br i1 %c, label %loop, label %exit
exit:
  ret i32 %acc1
}

declare i32 @llvm.amdgcn.opaque.copy.i32(i32)
