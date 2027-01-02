; RUN: opt -S -passes=licm < %s | FileCheck %s

target triple = "amdgcn-amd-amdhsa"

; The copy stays in the loop; its invariant producer hoists, exactly as it
; would above an empty inline-assembly pin.
define i32 @pin_stays_in_loop(i32 %a, i32 %b, i32 %n) {
; CHECK-LABEL: @pin_stays_in_loop(
; CHECK:       entry:
; CHECK-NEXT:    %inv = add i32 %a, %b
; CHECK-NEXT:    br label %loop
; CHECK:       loop:
; CHECK:         %pin = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %inv)
; CHECK-NEXT:    %acc1 = add i32 %acc, %pin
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
