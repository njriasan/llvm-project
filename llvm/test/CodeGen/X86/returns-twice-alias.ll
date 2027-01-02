; RUN: llc -mtriple=x86_64-unknown-linux-gnu -stop-after=x86-isel %s -o - | FileCheck %s
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -global-isel -stop-after=ir-translator %s -o - | FileCheck %s

; SelectionDAG has its own scan for exposesReturnsTwice, while GlobalISel
; uses Function::callsFunctionThatReturnsTwice(). Both have to see through
; an alias to the defined returns_twice function.

declare i32 @setjmp(ptr) returns_twice

define i32 @my_setjmp(ptr %buf) returns_twice {
  %r = call i32 @setjmp(ptr %buf)
  ret i32 %r
}
@setjmp_alias = alias i32 (ptr), ptr @my_setjmp

define i32 @plain_def(ptr %buf) {
  ret i32 0
}
@plain_alias = alias i32 (ptr), ptr @plain_def

define i32 @via_alias(ptr %buf) {
; CHECK-LABEL: name:            via_alias
; CHECK:       exposesReturnsTwice: true
  %r = call i32 @setjmp_alias(ptr %buf)
  ret i32 %r
}

define i32 @via_plain_alias(ptr %buf) {
; CHECK-LABEL: name:            via_plain_alias
; CHECK:       exposesReturnsTwice: false
  %r = call i32 @plain_alias(ptr %buf)
  ret i32 %r
}
