// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

// expected-error @below {{rocdl.flat_work_group_size must match rocdl.reqd_work_group_size}}
llvm.func @reqd_work_group_size_flat_work_group_size_mismatch()
    attributes {rocdl.kernel,
      rocdl.flat_work_group_size = "16,128",
      rocdl.reqd_work_group_size = array<i32: 32, 2, 1>} {
  llvm.return
}

// -----

// expected-error @below {{rocdl.max_flat_work_group_size must match rocdl.reqd_work_group_size}}
llvm.func @reqd_work_group_size_max_flat_work_group_size_mismatch()
    attributes {rocdl.kernel,
      rocdl.max_flat_work_group_size = 128 : index,
      rocdl.reqd_work_group_size = array<i32: 32, 2, 1>} {
  llvm.return
}

// -----

llvm.func @rocdl_deprecated_ignore_denormal_mode(%ptr: !llvm.ptr<1>, %data: f32) {
  // expected-warning @below {{rocdl.ignore_denormal_mode is deprecated; use ignore_denormal_mode on llvm.atomicrmw instead}}
  llvm.atomicrmw fadd %ptr, %data monotonic {rocdl.ignore_denormal_mode} : !llvm.ptr<1>, f32
  llvm.return
}

// -----

llvm.func @lds_access_wrong_arity(%ptr: !llvm.ptr<3>) -> i32 {
  // expected-error @below {{rocdl.lds_access must be an array of four i32 arrays}}
  %0 = llvm.load %ptr {rocdl.lds_access = [array<i32: 0>, array<i32>]} : !llvm.ptr<3> -> i32
  llvm.return %0 : i32
}

// -----

llvm.func @lds_access_wrong_element(%ptr: !llvm.ptr<3>) -> i32 {
  // expected-error @below {{rocdl.lds_access must be an array of four i32 arrays}}
  %0 = llvm.load %ptr {rocdl.lds_access = [array<i32: 0, 8, 16, 32, 64, 128, 256>, array<i32>, array<i32>, 1 : i32]} : !llvm.ptr<3> -> i32
  llvm.return %0 : i32
}

// -----

llvm.func @lds_access_wrong_lanes(%ptr: !llvm.ptr<3>) -> i32 {
  // expected-error @below {{rocdl.lds_access needs 6 or 7 lane values, at most 5 wave bases, (shift, pad) pairs and (mask, base, shift) triples}}
  %0 = llvm.load %ptr {rocdl.lds_access = [array<i32: 0>, array<i32>, array<i32>, array<i32>]} : !llvm.ptr<3> -> i32
  llvm.return %0 : i32
}

// -----

llvm.func @lds_access_bad_swizzle(%ptr: !llvm.ptr<3>) -> i32 {
  // expected-error @below {{rocdl.lds_access swizzle out of range}}
  %0 = llvm.load %ptr {rocdl.lds_access = [array<i32: 0, 8, 16, 32, 64, 128, 256>, array<i32>, array<i32>, array<i32: 3, 20, 10>]} : !llvm.ptr<3> -> i32
  llvm.return %0 : i32
}

// -----

llvm.func @lds_access_wrong_address_space(%ptr: !llvm.ptr<1>) -> i32 {
  // expected-error @below {{rocdl.lds_access is only valid in the local address space}}
  %0 = llvm.load %ptr {rocdl.lds_access = [array<i32: 0, 8, 16, 32, 64, 128, 256>, array<i32>, array<i32>, array<i32>]} : !llvm.ptr<1> -> i32
  llvm.return %0 : i32
}

// -----

llvm.func @lds_access_wrong_op(%x: i32) -> i32 {
  // expected-error @below {{rocdl.lds_access is only supported on llvm.load and llvm.store}}
  %0 = llvm.add %x, %x {rocdl.lds_access = [array<i32: 0, 8, 16, 32, 64, 128, 256>, array<i32>, array<i32>, array<i32>]} : i32
  llvm.return %0 : i32
}

// -----

llvm.func @lds_access_bad_pad(%ptr: !llvm.ptr<3>) -> i32 {
  // expected-error @below {{rocdl.lds_access pad out of range}}
  %0 = llvm.load %ptr {rocdl.lds_access = [array<i32: 0, 8, 16, 32, 64, 128, 256>, array<i32>, array<i32: 32, 4>, array<i32>]} : !llvm.ptr<3> -> i32
  llvm.return %0 : i32
}
