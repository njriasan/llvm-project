; RUN: opt -disable-output -passes='print<scalar-evolution>,slsr,print<scalar-evolution>' < %s 2>&1 | FileCheck %s

; The checks are written by hand: update_analyze_test_checks.py cannot check
; two outputs of print<scalar-evolution> for one function.

declare void @sink(i8)

; Reusing %m0 for %m1 requires dropping nsw from %b, after which %b can be
; 128 and %o is only correct as a wrapping addition. %e is then 0 for x = 127,
; so SCEV must not keep the range it computed from the original %o.
define i8 @plain_or_range_through_vector(i8 %x, i8 %s) {
; CHECK-LABEL: Classifying expressions for: @plain_or_range_through_vector
; CHECK: %e = extractelement
; CHECK-NEXT: -->  %e U: [-128,0) S: [-128,0)
; CHECK-LABEL: Classifying expressions for: @plain_or_range_through_vector
; CHECK: %b = add i8 %a, 1
; CHECK: %o = add i8 %b, -128
; CHECK: %e = extractelement
; CHECK-NEXT: -->  %e U: full-set S: full-set
  %a = and i8 %x, 127
  %b = add nsw i8 %a, 1
  %o = or i8 %b, -128
  %v = insertelement <2 x i8> zeroinitializer, i8 %o, i32 0
  %e = extractelement <2 x i8> %v, i32 0
  call void @sink(i8 %e)
  %m0 = mul i8 %o, %s
  call void @sink(i8 %m0)
  %bp = add i8 %a, 1
  %op = add i8 %bp, -128
  %m1 = mul i8 %op, %s
  ret i8 %m1
}

; No basis annotation goes away here. The candidate's own nsw does, because
; %m1 becomes %m0 + 2, and that reaches -128 for x = 63. Preserving SCEV
; whenever the drop list was empty kept the range computed from the nsw.
define i8 @candidate_nsw_range(i8 %x) {
; CHECK-LABEL: Classifying expressions for: @candidate_nsw_range
; CHECK: %e = extractelement
; CHECK-NEXT: -->  %e U: [0,127) S: [0,127)
; CHECK-LABEL: Classifying expressions for: @candidate_nsw_range
; CHECK: %m1 = add i8 %m0, 2
; CHECK: %e = extractelement
; CHECK-NEXT: -->  %e U: [0,-1) S: [-128,127)
  %a = and i8 %x, 63
  %b0 = add i8 %a, 0
  %m0 = mul i8 %b0, 2
  call void @sink(i8 %m0)
  %b1 = add i8 %a, 1
  %m1 = mul nsw i8 %b1, 2
  %v = insertelement <2 x i8> zeroinitializer, i8 %m1, i32 0
  %e = extractelement <2 x i8> %v, i32 0
  call void @sink(i8 %e)
  ret i8 %m1
}
