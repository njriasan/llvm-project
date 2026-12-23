; RUN: opt -passes=licm -disable-output -pass-remarks-missed=licm -mtriple=amdgpu < %s 2>&1 | FileCheck %s
;
; A refused hoist says what the limit was and where the estimate stood.

; CHECK: remark: {{.*}}not hoisting add: it would take the estimate of live registers past the limit 4 (estimate 5 before hoisting)
; CHECK-NOT: remark:
define i32 @refused(i32 %a, i32 %n) "amdgpu-licm-register-pressure-limit"="4" {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %next, %loop ]
  %x = add i32 %a, 1
  %next = add i32 %acc, %x
  %inc = add i32 %i, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %loop, label %exit
exit:
  ret i32 %next
}
