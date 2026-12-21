; RUN: llc -mtriple=amdgpu12.50 -mattr=-needs-lds-flush-for-async-lds-access,-no-mtype-nc < %s | FileCheck -check-prefixes=CHECK,ELIDE %s
; RUN: llc -global-isel -mtriple=amdgpu12.50 -mattr=-needs-lds-flush-for-async-lds-access,-no-mtype-nc < %s | FileCheck -check-prefixes=CHECK,ELIDE %s
; RUN: llc -misched-prera-direction=topdown -mtriple=amdgpu12.50 -mattr=-needs-lds-flush-for-async-lds-access,-no-mtype-nc < %s | FileCheck -check-prefixes=CHECK,ELIDE %s
; RUN: llc -misched-prera-direction=bottomup -mtriple=amdgpu12.50 -mattr=-needs-lds-flush-for-async-lds-access,-no-mtype-nc < %s | FileCheck -check-prefixes=CHECK,ELIDE %s
; RUN: llc -amdgpu-use-ssa-machine-scheduler -mtriple=amdgpu12.50 -mattr=-needs-lds-flush-for-async-lds-access,-no-mtype-nc < %s | FileCheck -check-prefixes=CHECK,ELIDE %s
; RUN: llc -amdgpu-sched-strategy=max-memory-clause -mtriple=amdgpu12.50 -mattr=-needs-lds-flush-for-async-lds-access,-no-mtype-nc < %s | FileCheck -check-prefixes=CHECK,ELIDE %s
; RUN: llc -O0 -mtriple=amdgpu12.50 -mattr=-needs-lds-flush-for-async-lds-access,-no-mtype-nc < %s | FileCheck %s

; The checks here are about order across selectors and schedulers, not
; about allocation, which differs between them.
;
; SIMemoryLegalizer runs in addPreEmitPass, after every scheduling pass, so
; global_wb doesn't exist while anything is being scheduled. What scheduling
; could break is the order of the soft wait against the transfer before it,
; the ordinary accesses around it and the ATOMIC_FENCE after it, because the
; legalizer expands the fence in place and the whole release sequence lands
; where the fence stands. The soft wait and the fence both carry unmodeled
; side effects, which makes each of them a barrier in the schedule DAG, and
; the soft wait also has the hard wait's memory flags and TENSORcnt operands.

declare void @llvm.amdgcn.tensor.store.from.lds(<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32)
declare void @llvm.amdgcn.tensor.release()

define amdgpu_kernel void @order(<4 x i32> inreg %a, <8 x i32> inreg %b, ptr addrspace(1) %p, ptr addrspace(1) %q, ptr addrspace(1) %r, ptr addrspace(1) %s) {
; CHECK-LABEL: order:
; CHECK:         tensor_store_from_lds
; CHECK:         global_store_b32
; CHECK:         global_load_b32
; CHECK-NOT:     global_wb
; CHECK:         s_wait_tensorcnt 0x0
; CHECK:         global_wb scope:SCOPE_DEV
; CHECK:         global_load_b32
; CHECK:         global_store_b32
; CHECK:         s_endpgm
  call void @llvm.amdgcn.tensor.store.from.lds(<4 x i32> %a, <8 x i32> %b, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  store i32 1, ptr addrspace(1) %p
  %x = load i32, ptr addrspace(1) %q
  call void @llvm.amdgcn.tensor.release()
  fence syncscope("agent") release
  %y = load i32, ptr addrspace(1) %r
  %z = add i32 %x, %y
  store i32 %z, ptr addrspace(1) %s
  ret void
}

; Both selectors select the soft wait, so both let SIInsertWaitcnts drop
; it when nothing is in flight. At -O0 that pass doesn't simplify soft waits
; at all, so the -O0 run checks order only.
define amdgpu_kernel void @no_traffic() {
; ELIDE-LABEL: no_traffic:
; ELIDE-NOT:     s_wait_tensorcnt
; ELIDE:         global_wb scope:SCOPE_DEV
; ELIDE-NOT:     s_wait_tensorcnt
; ELIDE:         s_endpgm
  call void @llvm.amdgcn.tensor.release()
  fence syncscope("agent") release
  ret void
}
