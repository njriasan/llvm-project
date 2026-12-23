// RUN: %clang_cc1 -cl-std=CL2.0 -O0 -triple amdgpu12.50-unknown-unknown -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,GFX1250
// RUN: %clang_cc1 -cl-std=CL2.0 -O0 -triple amdgpu12.00-unknown-unknown -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,GFX1200

// REQUIRES: amdgpu-registered-target

// The gfx12 waits were only reachable from inline assembly before this,
// which meant the waitcnt pass couldn't see them. The graphics counters in
// the second half exist on gfx1200 and not on gfx1250, so they're guarded
// by the same features the backend predicates use.

// CHECK-LABEL: @compute_waits(
// CHECK: call void @llvm.amdgcn.s.wait.loadcnt(i16 0)
// CHECK: call void @llvm.amdgcn.s.wait.dscnt(i16 1)
// CHECK: call void @llvm.amdgcn.s.wait.storecnt(i16 0)
// CHECK: call void @llvm.amdgcn.s.wait.kmcnt(i16 0)
void compute_waits(void) {
  __builtin_amdgcn_s_wait_loadcnt(0);
  __builtin_amdgcn_s_wait_dscnt(1);
  __builtin_amdgcn_s_wait_storecnt(0);
  __builtin_amdgcn_s_wait_kmcnt(0);
}

#if __has_builtin(__builtin_amdgcn_s_wait_samplecnt)
// GFX1200-LABEL: @graphics_waits(
// GFX1200: call void @llvm.amdgcn.s.wait.samplecnt(i16 0)
// GFX1200: call void @llvm.amdgcn.s.wait.bvhcnt(i16 0)
// GFX1200: call void @llvm.amdgcn.s.wait.expcnt(i16 0)
void graphics_waits(void) {
  __builtin_amdgcn_s_wait_samplecnt(0);
  __builtin_amdgcn_s_wait_bvhcnt(0);
  __builtin_amdgcn_s_wait_expcnt(0);
}
#endif

// GFX1250-NOT: graphics_waits
