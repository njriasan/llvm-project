// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu12.50-unknown-unknown -DGRAPHICS -verify=gfx -verify-directives -emit-llvm -o - %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu9.50-unknown-unknown -DGRAPHICS -verify=gfx -verify-directives -emit-llvm -o - %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu9.50-unknown-unknown -DCOMPUTE -verify=cmp -verify-directives -emit-llvm -o - %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu12.50-unknown-unknown -DNON_CONSTANT -verify=nc -verify-directives -emit-llvm -o - %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu12.50-unknown-unknown -DRANGE -verify=range -verify-directives -emit-llvm -o - %s
// RUN: %clang_cc1 -cl-std=CL2.0 -triple amdgpu12.00-unknown-unknown -DGRAPHICS_RANGE -verify=grange -verify-directives -emit-llvm -o - %s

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

#ifdef RANGE
// Each range is the counter's encodable field. A count outside it used to
// wrap in a combined wait, and 65535 erased the hard wait entirely.
void range_waits(void) {
  __builtin_amdgcn_s_wait_loadcnt(63);
  __builtin_amdgcn_s_wait_loadcnt(64); // range-error {{argument value 64 is outside the valid range [0, 63]}}
  __builtin_amdgcn_s_wait_storecnt(64); // range-error {{argument value 64 is outside the valid range [0, 63]}}
  __builtin_amdgcn_s_wait_dscnt(64); // range-error {{argument value 64 is outside the valid range [0, 63]}}
  __builtin_amdgcn_s_wait_kmcnt(31);
  __builtin_amdgcn_s_wait_kmcnt(32); // range-error {{argument value 32 is outside the valid range [0, 31]}}
  __builtin_amdgcn_s_wait_loadcnt(65535); // range-error {{argument value 65535 is outside the valid range [0, 63]}}
  __builtin_amdgcn_s_wait_loadcnt(-1); // range-error {{argument value 65535 is outside the valid range [0, 63]}}
}
#endif

#ifdef GRAPHICS_RANGE
void graphics_range_waits(void) {
  __builtin_amdgcn_s_wait_samplecnt(64); // grange-error {{argument value 64 is outside the valid range [0, 63]}}
  __builtin_amdgcn_s_wait_bvhcnt(7);
  __builtin_amdgcn_s_wait_bvhcnt(8); // grange-error {{argument value 8 is outside the valid range [0, 7]}}
  __builtin_amdgcn_s_wait_expcnt(8); // grange-error {{argument value 8 is outside the valid range [0, 7]}}
}
#endif
