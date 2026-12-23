//===- AMDGPULDSAccessCost.h - LDS bank-conflict cost from annotations ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Cost estimates for DS reads that carry an !amdgpu.lds.access annotation.
///
/// The annotation gives each lane's byte offset relative to a wave-uniform,
/// dword-aligned base:
///
///   off_w(t) = Z(P(X_w(t)))
///   X_w(t)   = c ^ (^_{bit i of t} b_i) ^ (^_{bit j of w} g_j)
///   P(x)     = x + sum_k ((x >> s_k) << p_k)
///   Z(x)     = sigma_{r-1}(... sigma_0(x)),
///   sigma(x) = x ^ ((x & ((2^m - 1) << (b + h))) >> h)
///
/// encoded as !{!{c, b_0, ..., b_{n-1}}, !{g_0, ...}, !{s_0, p_0, ...},
/// !{m_0, b_0, h_0, ...}}. From it, the per-subtarget family laws give the
/// LDS pipeline cycles of the final instruction, which the sched model uses as
/// the instruction's LDS occupancy. Without an annotation the cost is unknown
/// and callers keep the default sched model.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPULDSACCESSCOST_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPULDSACCESSCOST_H

#include "llvm/ADT/SmallVector.h"
#include <array>
#include <cstdint>
#include <optional>
#include <utility>

namespace llvm {

class MachineInstr;
class MDNode;

namespace AMDGPU {

/// Decoded !amdgpu.lds.access payload.
struct LDSLaneAccess {
  uint32_t Const = 0;
  SmallVector<uint32_t, 6> LaneBases;
  SmallVector<uint32_t, 4> WaveBases;
  SmallVector<std::pair<uint32_t, uint32_t>, 2> Pad;
  SmallVector<std::array<uint32_t, 3>, 2> Swz;

  /// Decode \p MD, or return std::nullopt if it is malformed.
  static std::optional<LDSLaneAccess> decode(const MDNode *MD);

  /// Byte offset of lane \p Lane of wave \p Wave relative to the base.
  uint32_t getOffset(unsigned Lane, unsigned Wave) const;
};

/// DS read families with a measured cycle law.
enum class DSReadFamily { None, B32, U8, B64, B128, Read2B64 };

DSReadFamily getDSReadFamily(unsigned Opcode);

struct DSCost {
  /// LDS pipeline cycles of one wave instruction (sum of group multiples).
  unsigned Cycles = 0;
  /// Cycles of the same instruction without bank conflicts.
  unsigned BaseCycles = 0;
};

/// Cost of a \p Family read whose lanes follow \p Access under the measured
/// gfx950 laws, as the maximum over all wave classes. Returns std::nullopt
/// when the family has no law or the annotation is not for wave64.
std::optional<DSCost> computeGFX950DSReadCost(DSReadFamily Family,
                                              const LDSLaneAccess &Access);

/// Range of getAnnotatedDSReadCycles results; SISchedule.td defines one
/// WriteLDSAnnotated* write per value. 2 is a conflict-free b32/b64 and 64 the
/// range WriteLDS documents; costlier reads are clamped to it.
constexpr unsigned MinAnnotatedDSReadCycles = 2;
constexpr unsigned MaxAnnotatedDSReadCycles = 64;

/// Returns the !amdgpu.lds.access node shared by every memory operand of
/// \p MI, or nullptr if there is none or the operands disagree.
const MDNode *getLDSAccessAnnotation(const MachineInstr &MI);

/// LDS occupancy of the DS read \p MI: its LDS pipeline cycles, clamped
/// to MaxAnnotatedDSReadCycles, or 0 if \p MI has no usable annotation. Only
/// the gfx950 sched model queries it. Results are cached per (annotation,
/// opcode) in the function's SIMachineFunctionInfo.
unsigned getAnnotatedDSReadCycles(const MachineInstr &MI);

} // namespace AMDGPU
} // namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPULDSACCESSCOST_H
