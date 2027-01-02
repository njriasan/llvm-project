; RUN: opt < %s -passes=tailcallelim -verify-dom-info -S | FileCheck %s

; Test that we don't tail call in a functions that calls returns_twice
; functions.

declare void @bar()

; CHECK: foo1
; CHECK-NOT: tail call void @bar()

define void @foo1(ptr %x) {
bb:
  %tmp75 = tail call i32 @setjmp(ptr %x)
  call void @bar()
  ret void
}

declare i32 @setjmp(ptr) returns_twice

; CHECK: foo2
; CHECK-NOT: tail call void @bar()

define void @foo2(ptr %x) {
bb:
  %tmp75 = tail call i32 @zed2(ptr %x)
  call void @bar()
  ret void
}
declare i32 @zed2(ptr) returns_twice

; An alias cannot carry function attributes, so the returns_twice attribute
; is only visible on the defined aliasee. A weak alias and an alias chain
; count as well: the visible definition is one possible resolution.

define i32 @my_setjmp(ptr %x) returns_twice {
  %r = call i32 @setjmp(ptr %x)
  ret i32 %r
}
@setjmp_alias = alias i32 (ptr), ptr @my_setjmp
@setjmp_weak_alias = weak alias i32 (ptr), ptr @my_setjmp
@setjmp_alias_chain = alias i32 (ptr), ptr @setjmp_alias

define void @foo_alias(ptr %x) {
; CHECK-LABEL: define void @foo_alias(
; CHECK-NOT: tail call
; CHECK: ret void
  %r = call i32 @setjmp_alias(ptr %x)
  call void @bar()
  ret void
}

define void @foo_weak_alias(ptr %x) {
; CHECK-LABEL: define void @foo_weak_alias(
; CHECK-NOT: tail call
; CHECK: ret void
  %r = call i32 @setjmp_weak_alias(ptr %x)
  call void @bar()
  ret void
}

define void @foo_alias_chain(ptr %x) {
; CHECK-LABEL: define void @foo_alias_chain(
; CHECK-NOT: tail call
; CHECK: ret void
  %r = call i32 @setjmp_alias_chain(ptr %x)
  call void @bar()
  ret void
}

declare i32 @__gxx_personality_v0(...)

define void @foo_invoke_alias(ptr %x) personality ptr @__gxx_personality_v0 {
; CHECK-LABEL: define void @foo_invoke_alias(
; CHECK-NOT: tail call
; CHECK: ret void
  %r = invoke i32 @setjmp_alias(ptr %x) to label %cont unwind label %lpad
cont:
  call void @bar()
  ret void
lpad:
  %lp = landingpad { ptr, i32 } cleanup
  ret void
}

; stripPointerCastsAndAliases also looks through a 'returned' call.
define ptr @identity(ptr returned %p) {
  ret ptr %p
}

define void @foo_returned_alias(ptr %x) {
; CHECK-LABEL: define void @foo_returned_alias(
; CHECK-NOT: tail call
; CHECK: ret void
  %p = call ptr @identity(ptr @setjmp_alias)
  %r = call i32 %p(ptr %x)
  call void @bar()
  ret void
}

; An alias of a plain function and an ifunc are not returns_twice calls.
; The ifunc attribute would have to be on the call site, since the resolver
; is not the callee.
define void @plain_def(ptr %x) {
  ret void
}
@plain_alias = alias void (ptr), ptr @plain_def
define ptr @setjmp_resolver() {
  ret ptr @my_setjmp
}
@setjmp_ifunc = ifunc i32 (ptr), ptr @setjmp_resolver

define void @foo_plain_alias(ptr %x) {
; CHECK-LABEL: define void @foo_plain_alias(
; CHECK: tail call void @bar()
  call void @plain_alias(ptr %x)
  call void @bar()
  ret void
}

define void @foo_ifunc(ptr %x) {
; CHECK-LABEL: define void @foo_ifunc(
; CHECK: tail call void @bar()
  %r = call i32 @setjmp_ifunc(ptr %x)
  call void @bar()
  ret void
}
