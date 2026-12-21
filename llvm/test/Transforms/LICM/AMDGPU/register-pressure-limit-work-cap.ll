; RUN: opt -passes=licm -S -mtriple=amdgpu -licm-register-pressure-max-block-values=1 < %s | FileCheck %s --check-prefixes=CAPPED,COMMON
; RUN: opt -passes=licm -S -mtriple=amdgpu -licm-register-pressure-max-block-values=0 < %s | FileCheck %s --check-prefixes=UNCAPPED,COMMON
; RUN: opt -passes=licm -disable-output -mtriple=amdgpu -licm-register-pressure-max-block-values=1 -pass-remarks-missed=licm < %s 2>&1 | FileCheck %s --check-prefix=REMARK
;
; Estimating a loop costs at most its blocks times the values that can be
; live across one of its block boundaries, and LICM estimates containing
; loops separately. A loop past the cap on that product gets no budget at
; all, so a cap of one here turns the limit off completely: the add the
; budget would have refused hoists, reassociation runs, and a remark says
; why the limit did nothing. A cap of zero never turns a loop down, which is
; the same loop with the budget applied as usual.
;
; REMARK: remark: {{.*}}not applying the register pressure limit 4 to this loop: it has too many blocks and live values to estimate within the work cap 1
; REMARK-NOT: remark:
;
; COMMON-LABEL: define i32 @f(
; CAPPED:        entry:
; CAPPED-NEXT:     %x = add i32 %a, 1
; CAPPED-NEXT:     %invariant.op = add i32 %a, %b
; CAPPED-NEXT:     %invariant.op1 = add i32 %invariant.op, %x
; CAPPED-NEXT:     br label %loop
; CAPPED:        loop:
; CAPPED:          %u.reass = add i32 %acc, %invariant.op1
; UNCAPPED:      entry:
; UNCAPPED-NEXT:   br label %loop
; UNCAPPED:      loop:
; UNCAPPED:        %x = add i32 %a, 1
; UNCAPPED-NEXT:   %t = add i32 %acc, %a
; UNCAPPED-NEXT:   %s = add i32 %t, %b
; UNCAPPED-NEXT:   %u = add i32 %s, %x
define i32 @f(i32 %a, i32 %b, i32 %n) "amdgpu-licm-register-pressure-limit"="4" {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %u, %loop ]
  %x = add i32 %a, 1
  %t = add i32 %acc, %a
  %s = add i32 %t, %b
  %u = add i32 %s, %x
  %inc = add i32 %i, 1
  %cmp = icmp slt i32 %inc, %n
  br i1 %cmp, label %loop, label %exit
exit:
  ret i32 %u
}
