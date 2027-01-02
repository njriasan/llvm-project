; RUN: llc %s -o - | FileCheck %s
; RUN: llc %s -filetype=obj -o %t

; CFGuardLongjmp deliberately doesn't look through aliases yet; see the
; FIXME in CFGuardLongjmp.cpp for the symbol naming, post-instruction
; symbol, and tail-call defects that make doing so unsafe. These checks
; pin that exclusion, not a correct longjmp table. Fixing those defects
; should replace them with positive checks for the alias call.

target triple = "x86_64-pc-windows-msvc"

@env = dso_local global [256 x i8] zeroinitializer, align 16
@__security_cookie = external global i64

declare i32 @_setjmp(ptr) returns_twice

define i32 @my_setjmp(ptr %buf) returns_twice {
  %r = call i32 @_setjmp(ptr %buf)
  ret i32 %r
}
@setjmp_alias = alias i32 (ptr), ptr @my_setjmp

define i32 @via_alias() {
; CHECK-LABEL: via_alias:
; CHECK:       callq setjmp_alias
; CHECK-NOT:   $cfgsj_
; CHECK:       retq
  %r = call i32 @setjmp_alias(ptr @env)
  ret i32 %r
}

; The direct call opens the pass's gate, so the operand scan gets its own
; chance to recognize the alias here.
define i32 @mixed() {
; CHECK-LABEL: mixed:
; CHECK:       callq my_setjmp
; CHECK-NEXT:  $cfgsj_mixed0:
; CHECK:       callq setjmp_alias
; CHECK-NOT:   $cfgsj_
; CHECK:       retq
  %a = call i32 @my_setjmp(ptr @env)
  %r = call i32 @setjmp_alias(ptr @env)
  %s = add i32 %a, %r
  ret i32 %s
}

; The gate needs its own check: this synthesized cookie check is a direct
; returns_twice call in machine code, so the scan registers it as soon as
; the alias call opens the gate.
declare void @__security_check_cookie(i64) returns_twice
declare void @use(ptr)

define i32 @gate_only() #0 {
; CHECK-LABEL: gate_only:
; CHECK:       callq setjmp_alias
; CHECK-NOT:   $cfgsj_
; CHECK:       callq __security_check_cookie
; CHECK-NOT:   $cfgsj_
  %a = alloca [64 x i8], align 16
  %r = call i32 @setjmp_alias(ptr @env)
  call void @use(ptr %a)
  ret i32 %r
}

; CHECK:       .section .gljmp$y,"dr"
; CHECK:       .symidx $cfgsj_my_setjmp0
; CHECK:       .symidx $cfgsj_mixed0

attributes #0 = { sspstrong }

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"cfguard", i32 2}
