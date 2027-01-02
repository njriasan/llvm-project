// RUN: %clang_cc1 -triple amdgpu9.50-amd-amdhsa -O2 -S -o - -mllvm -global-isel=1 -mllvm -global-isel-abort=1 -fprotect-parens -ffast-math %s | FileCheck %s
// RUN: %clang_cc1 -triple amdgpu6.00-amd-amdhsa -O2 -S -o - -mllvm -global-isel=0 -fprotect-parens -ffast-math %s | FileCheck %s

// REQUIRES: amdgpu-registered-target

// Protect-parens needs no explicit fence to reach these: an odd half vector
// failed GlobalISel legalization, a 13-wide float vector cycled in it, and
// a scalar half crashed SelectionDAG on gfx6.

typedef _Float16 T __attribute__((ext_vector_type(3)));
// CHECK-LABEL: f:
// CHECK: ;ARITH_FENCE
T f(T a, T b, T c) { return (a * b) + c; }

typedef float U __attribute__((ext_vector_type(13)));
// CHECK-LABEL: g:
// CHECK: ;ARITH_FENCE
U g(U a, U b) { return __arithmetic_fence(a * b); }

// CHECK-LABEL: h:
// CHECK: ;ARITH_FENCE
_Float16 h(_Float16 a, _Float16 b, _Float16 c) { return (a * b) + c; }
