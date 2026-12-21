// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu12.50-unknown-unknown -DGRAPHICS -verify=gfx -emit-llvm -o - %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu9.50-unknown-unknown -DGRAPHICS -verify=gfx -emit-llvm -o - %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu9.50-unknown-unknown -DCOMPUTE -verify=cmp -emit-llvm -o - %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu12.50-unknown-unknown -DNON_CONSTANT -verify=nc -emit-llvm -o - %s

// REQUIRES: amdgpu-registered-target

// Each case gets its own run because codegen stops at the first function it
// can't emit, and the feature errors come from codegen rather than Sema.

#ifdef NON_CONSTANT
void non_constant(int n) {
  __builtin_amdgcn_s_wait_loadcnt(n); // nc-error {{argument to '__builtin_amdgcn_s_wait_loadcnt' must be a constant integer}}
}
#endif

#ifdef COMPUTE
void compute_waits(void) {
  __builtin_amdgcn_s_wait_loadcnt(0); // cmp-error {{'__builtin_amdgcn_s_wait_loadcnt' needs target feature gfx12-insts}}
}
#endif

#ifdef GRAPHICS
void graphics_waits(void) {
  __builtin_amdgcn_s_wait_samplecnt(0); // gfx-error {{'__builtin_amdgcn_s_wait_samplecnt' needs target feature gfx12-insts,image-insts}}
  __builtin_amdgcn_s_wait_bvhcnt(0); // gfx-error {{'__builtin_amdgcn_s_wait_bvhcnt' needs target feature gfx12-insts,image-insts,(bvh-ray-tracing-insts|bvh-dual-bvh-8-insts)}}
  __builtin_amdgcn_s_wait_expcnt(0); // gfx-error {{'__builtin_amdgcn_s_wait_expcnt' needs target feature gfx12-insts,export-insts}}
}
#endif
