; RUN: llc -mtriple=amdgpu12.01-amd-amdhsa < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.01-amd-amdhsa -global-isel < %s | FileCheck %s

; A pending load must drain before a system scope store. The load's only
; use is in a conditional successor, so nothing else forces the wait.

; CHECK-LABEL: atomic_buffer_store_system:
; CHECK: global_load_b32
; CHECK: s_wait_loadcnt 0x0
; CHECK-NEXT: s_wait_storecnt 0x0
; CHECK-NEXT: buffer_store_b32 {{.*}} scope:SCOPE_SYS{{$}}
define void @atomic_buffer_store_system(ptr addrspace(8) inreg %ptr, ptr addrspace(1) %g, i32 %v, i1 %c) {
  %x = load i32, ptr addrspace(1) %g, align 4
  call void @llvm.amdgcn.raw.ptr.atomic.buffer.store.i32(i32 %v, ptr addrspace(8) %ptr, i32 0, i32 0, i32 24)
  br i1 %c, label %t, label %e
t:
  store i32 %x, ptr addrspace(1) %g, align 4
  br label %e
e:
  ret void
}

; CHECK-LABEL: atomic_global_store_system:
; CHECK: global_load_b32
; CHECK: s_wait_loadcnt 0x0
; CHECK-NEXT: s_wait_storecnt 0x0
; CHECK: global_store_b32 {{.*}} scope:SCOPE_SYS{{$}}
define void @atomic_global_store_system(ptr addrspace(1) %p, ptr addrspace(1) %g, i32 %v, i1 %c) {
  %x = load i32, ptr addrspace(1) %g, align 4
  store atomic i32 %v, ptr addrspace(1) %p monotonic, align 4
  br i1 %c, label %t, label %e
t:
  store i32 %x, ptr addrspace(1) %g, align 4
  br label %e
e:
  ret void
}

declare void @llvm.amdgcn.raw.ptr.atomic.buffer.store.i32(i32, ptr addrspace(8), i32, i32, i32 immarg)
