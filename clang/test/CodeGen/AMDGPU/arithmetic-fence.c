// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx950 -emit-llvm -mreassociate -ffp-contract=fast -o - %s | FileCheck %s --check-prefixes=CHECK,NP
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx950 -emit-llvm -mreassociate -fprotect-parens -ffp-contract=fast -o - %s | FileCheck %s --check-prefixes=CHECK,PP
// Without reassociation there's nothing to fence against, so the intrinsic
// isn't emitted. That's the same behaviour as on x86 and AArch64.
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx950 -emit-llvm -fprotect-parens -o - %s | FileCheck %s --check-prefix=NOFENCE --implicit-check-not=llvm.arithmetic.fence

// AMDGPU used to reject __arithmetic_fence and -fprotect-parens outright,
// although the backend already knew what to do with the intrinsic in
// SelectionDAG.

// CHECK-LABEL: define {{.*}}@fenced_fma(
// CHECK: %mul = fmul reassoc contract float
// CHECK-NEXT: call reassoc contract float @llvm.arithmetic.fence.f32(float %mul)
// CHECK: fadd reassoc contract float
float fenced_fma(float a, float b, float c) {
  return __arithmetic_fence(a * b) + c;
}

// CHECK-LABEL: define {{.*}}@parens(
// CHECK: %mul = fmul reassoc contract float
// PP: call reassoc contract float @llvm.arithmetic.fence.f32(float %mul)
// NP-NOT: llvm.arithmetic.fence
// NP: fadd reassoc contract float
float parens(float a, float b, float c) {
  return (a * b) + c;
}

// CHECK-LABEL: define {{.*}}@fenced_double(
// CHECK: call reassoc contract double @llvm.arithmetic.fence.f64
double fenced_double(double a, double b) {
  return __arithmetic_fence(a + b);
}

typedef float f4 __attribute__((vector_size(16)));
// CHECK-LABEL: define {{.*}}@fenced_vector(
// CHECK: call reassoc contract <4 x float> @llvm.arithmetic.fence.v4f32
f4 fenced_vector(f4 a, f4 b) {
  return __arithmetic_fence(a + b);
}

// NOFENCE-LABEL: define {{.*}}@fenced_fma(
