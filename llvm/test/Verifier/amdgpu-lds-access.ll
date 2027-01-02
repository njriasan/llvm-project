; RUN: not llvm-as -disable-output %s 2>&1 | FileCheck %s

define void @valid(ptr addrspace(3) %p) {
  %a = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !0
  store i32 %a, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !3
  ret void
}

declare void @f()

define void @invalid(ptr addrspace(3) %p, ptr addrspace(1) %global, i32 %x) {
; CHECK: !amdgpu.lds.access is only valid on loads and stores
  %a = add i32 %x, 1, !amdgpu.lds.access !0
; CHECK: !amdgpu.lds.access must have four operands (lanes, waves, pad, swz)
  %b = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !10
; CHECK: !amdgpu.lds.access operands must be tuples
  %c = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !11
; CHECK: !amdgpu.lds.access tuple elements must be i32 constants
  %d = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !12
; CHECK: !amdgpu.lds.access lanes must hold a constant and 5 or 6 bases
  %e = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !14
; CHECK: !amdgpu.lds.access pad must hold (shift, pad) pairs
  %f = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !15
; CHECK: !amdgpu.lds.access swz must hold (mask, base, shift) triples
  %g = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !16
; CHECK: !amdgpu.lds.access swz entry out of range
  %h = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !17
; CHECK: !amdgpu.lds.access is only valid in the local address space
  %i = load i32, ptr addrspace(1) %global, align 4, !amdgpu.lds.access !0
; CHECK: !amdgpu.lds.access waves must hold at most 5 bases
  %j = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !18
; CHECK: !amdgpu.lds.access pad entry out of range
  %k = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !20
; CHECK: !amdgpu.lds.access pad entry out of range
  %l = load i32, ptr addrspace(3) %p, align 4, !amdgpu.lds.access !21
; CHECK: !amdgpu.lds.access is only valid on loads and stores
  call void @f() #0, !amdgpu.lds.access !0
  ret void
}

!0 = !{!1, !2, !2, !2}
!1 = !{i32 0, i32 8, i32 16, i32 32, i32 64, i32 128, i32 256}
!2 = !{}
; Padding, a swizzle and two wave bases; wave32 lanes (5 bases).
!3 = !{!4, !5, !6, !7}
!4 = !{i32 0, i32 8, i32 16, i32 32, i32 64, i32 128}
!5 = !{i32 0, i32 4096}
!6 = !{i32 10, i32 4}
!7 = !{i32 3, i32 4, i32 3}

!10 = !{!1, !2, !2}
!11 = !{!1, !2, !2, i32 0}
!12 = !{!13, !2, !2, !2}
!13 = !{i32 0, i64 8, i32 16, i32 32, i32 64, i32 128, i32 256}
!14 = !{!2, !2, !2, !2}
!15 = !{!1, !2, !{i32 10}, !2}
!16 = !{!1, !2, !2, !{i32 3, i32 4}}
!17 = !{!1, !2, !2, !{i32 3, i32 20, i32 10}}
!18 = !{!1, !19, !2, !2}
!19 = !{i32 0, i32 0, i32 0, i32 0, i32 0, i32 0}
!20 = !{!1, !2, !{i32 32, i32 4}, !2}
!21 = !{!1, !2, !{i32 10, i32 -1}, !2}
attributes #0 = { nounwind }
