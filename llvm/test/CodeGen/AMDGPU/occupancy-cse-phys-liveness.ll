; RUN: llc -mtriple=amdgpu9.50 -O2 -amdgpu-occupancy-cse -verify-machineinstrs < %s | FileCheck %s

; The merged scalar adds carry dead $scc definitions, and SCC's regunit
; range is already cached by this point in a real pipeline. Removing a
; duplicate has to drop that cache, or the verifier finds a value number
; at a slot no instruction owns.

; CHECK-LABEL: extra_and:
; CHECK: s_endpgm

define amdgpu_kernel void @extra_and(ptr addrspace(1) %arg, i32 %arg2, i32 %arg3) nounwind {
bb:
  br label %bb4
bb4:
  %tmp = phi i32 [ 0, %bb ], [ %tmp13, %bb4 ]
  %tmp5 = phi i32 [ 0, %bb ], [ %tmp13, %bb4 ]
  %tmp6 = phi i32 [ 0, %bb ], [ %tmp15, %bb4 ]
  %tmp7 = phi i32 [ 0, %bb ], [ %tmp15, %bb4 ]
  %tmp8 = and i32 %tmp7, 16777215
  %tmp9 = and i32 %tmp6, 16777215
  %tmp10 = and i32 %tmp5, 16777215
  %tmp11 = and i32 %tmp, 16777215
  %tmp12 = mul i32 %tmp8, %tmp11
  %tmp13 = add i32 %arg2, %tmp12
  %tmp14 = mul i32 %tmp9, %tmp11
  %tmp15 = add i32 %arg3, %tmp14
  %tmp16 = add nuw nsw i32 %tmp13, %tmp15
  %tmp17 = icmp eq i32 %tmp16, 8
  br i1 %tmp17, label %bb18, label %bb4
bb18:
  store i32 %tmp16, ptr addrspace(1) %arg
  ret void
}
