; RUN: opt -passes=licm -disable-output -pass-remarks-missed=licm -mtriple=amdgpu < %s 2>&1 | FileCheck %s
;
; Everything the budget refuses says what the limit was and where the
; estimate stood, whether it is an ordinary hoist, an insertelement past
; another insertelement, or a reciprocal. An insertelement the transform
; would not have taken anyway has not been refused by anything, so it gets
; no remark: @insert_not_a_match sits between two functions that do.

; CHECK: remark: {{.*}}not hoisting add: it would take the estimate of live registers past the limit 4 (estimate 5 before hoisting)
; CHECK-NEXT: remark: {{.*}}not hoisting insertelement: it would take the estimate of live registers past the limit 12 (estimate 11 before hoisting)
; CHECK-NEXT: remark: {{.*}}not hoisting a reciprocal for fdiv: it would take the estimate of live registers past the limit 5 (estimate 5 before hoisting)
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

; The insertelement past insertelement case from register-pressure-limit.ll.
define i32 @insert_past_insert(i32 %a, i32 %n) "amdgpu-licm-register-pressure-limit"="12" {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %vacc = phi <4 x i32> [ zeroinitializer, %entry ], [ %vnext, %loop ]
  %inner = insertelement <4 x i32> poison, i32 %i, i32 0
  %outer = insertelement <4 x i32> %inner, i32 %a, i32 1
  %vnext = add <4 x i32> %vacc, %outer
  %inc = add i32 %i, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %loop, label %exit
exit:
  %elt = extractelement <4 x i32> %vnext, i32 0
  ret i32 %elt
}

; The inserted element is variant here, so there is no transform to refuse.
define i32 @insert_not_a_match(i32 %a, i32 %n) "amdgpu-licm-register-pressure-limit"="12" {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %vacc = phi <4 x i32> [ zeroinitializer, %entry ], [ %vnext, %loop ]
  %inner = insertelement <4 x i32> poison, i32 %i, i32 0
  %outer = insertelement <4 x i32> %inner, i32 %i, i32 1
  %vnext = add <4 x i32> %vacc, %outer
  %inc = add i32 %i, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %loop, label %exit
exit:
  %elt = extractelement <4 x i32> %vnext, i32 0
  ret i32 %elt
}

; The reciprocal case from register-pressure-limit.ll.
define float @reciprocal(float %x, i32 %n) "amdgpu-licm-register-pressure-limit"="5" {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi float [ 0.000000e+00, %entry ], [ %next, %loop ]
  %d = fdiv arcp float %acc, %x
  %next = fadd float %d, 1.000000e+00
  %inc = add i32 %i, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %loop, label %exit
exit:
  ret float %next
}
