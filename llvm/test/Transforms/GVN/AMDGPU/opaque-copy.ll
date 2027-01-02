; RUN: opt -S -passes='gvn,instcombine,dce' < %s | FileCheck %s

target triple = "amdgcn-amd-amdhsa"

; Two copies of one value aren't one copy. If these were commoned, the
; subtraction would fold to zero and both pins would go away.
define i32 @copies_are_not_commoned(i32 %x) {
; CHECK-LABEL: @copies_are_not_commoned(
; CHECK-NEXT:    %a = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %x)
; CHECK-NEXT:    %b = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %x)
; CHECK-NEXT:    %c = sub i32 %a, %b
; CHECK-NEXT:    ret i32 %c
  %a = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %x)
  %b = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %x)
  %c = sub i32 %a, %b
  ret i32 %c
}

; Nothing is known about the result, so a mask that's redundant on the
; operand still has to be applied to the copy.
define i32 @result_is_opaque(i32 %x) {
; CHECK-LABEL: @result_is_opaque(
; CHECK-NEXT:    %a = and i32 %x, 255
; CHECK-NEXT:    %p = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %a)
; CHECK-NEXT:    %b = and i32 %p, 255
; CHECK-NEXT:    ret i32 %b
  %a = and i32 %x, 255
  %p = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %a)
  %b = and i32 %p, 255
  ret i32 %b
}

define i32 @unused_copy_survives(i32 %x) {
; CHECK-LABEL: @unused_copy_survives(
; CHECK-NEXT:    %a = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %x)
; CHECK-NEXT:    ret i32 0
  %a = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %x)
  ret i32 0
}

; The copy does not order real memory, so the second load is redundant.
define i32 @load_across_copy(i32 %x, ptr addrspace(1) %p) {
; CHECK-LABEL: @load_across_copy(
; CHECK-NEXT:    %a = load i32, ptr addrspace(1) %p, align 4
; CHECK-NEXT:    %y = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %x)
; CHECK-NEXT:    %c = shl i32 %a, 1
; CHECK-NEXT:    %d = add i32 %c, %y
; CHECK-NEXT:    ret i32 %d
  %a = load i32, ptr addrspace(1) %p
  %y = call i32 @llvm.amdgcn.opaque.copy.i32(i32 %x)
  %b = load i32, ptr addrspace(1) %p
  %c = add i32 %a, %b
  %d = add i32 %c, %y
  ret i32 %d
}

declare i32 @llvm.amdgcn.opaque.copy.i32(i32)
