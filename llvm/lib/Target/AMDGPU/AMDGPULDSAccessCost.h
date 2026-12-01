//===- AMDGPULDSAccessCost.h - LDS bank-conflict cost from annotations ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// Cost estimates for DS reads that carry an !amdgpu.lds.access annotation
/// (see AMDGPUUsage.md for the annotation itself). The per-subtarget family
/// laws turn its lane offsets into the LDS pipeline cycles of the final
/// instruction, which the sched model uses as the instruction's LDS
/// occupancy. Without an annotation the cost is unknown and callers keep
/// the default sched model.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPULDSACCESSCOST_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPULDSACCESSCOST_H

namespace llvm {

class MachineInstr;

namespace AMDGPU {

/// LDS pipeline cycles of the DS read \p MI, or 0 if \p MI has no usable
/// annotation. SISchedule.td defines one WriteLDSAnnotated* write for every
/// value the gfx950 laws can produce. Only the gfx950 sched model queries it.
unsigned getAnnotatedDSReadCycles(const MachineInstr &MI);

} // namespace AMDGPU
} // namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPULDSACCESSCOST_H
