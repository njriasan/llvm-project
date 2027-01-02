//===- AMDGPULDSAccessCost.cpp - LDS bank-conflict cost from annotations --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPULDSAccessCost.h"
#include "MCTargetDesc/AMDGPUMCTargetDesc.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Metadata.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/Support/MathExtras.h"
#include <array>
#include <cstdint>
#include <optional>
#include <utility>

using namespace llvm;
using namespace llvm::AMDGPU;

namespace {

// The annotation may describe a wave32 workgroup, but gfx950 executes wave64,
// so its consumer only has to consider sixteen waves.
constexpr unsigned MaxWaveBases = 5;
constexpr unsigned MaxGFX950WaveBases = 4;
// Bound the work a single annotation can make the scheduler do. A layout
// needs a handful of padding and swizzle terms; anything beyond this falls
// back to the default cost model.
constexpr unsigned MaxPadTerms = 16;
constexpr unsigned MaxSwizzleTerms = 16;

/// Decoded !amdgpu.lds.access payload.
struct LDSLaneAccess {
  uint32_t Const = 0;
  SmallVector<uint32_t, 6> LaneBases;
  SmallVector<uint32_t, 5> WaveBases;
  SmallVector<std::pair<uint32_t, uint32_t>, 2> Pad;
  SmallVector<std::array<uint32_t, 3>, 2> Swz;

  /// Decode \p MD, or return std::nullopt if it is malformed. MIR input does
  /// not go through the IR verifier, so this repeats its shape checks.
  static std::optional<LDSLaneAccess> decode(const MDNode *MD);

  /// Byte offset of lane \p Lane of wave \p Wave relative to the base.
  uint32_t getOffset(unsigned Lane, unsigned Wave) const;
};

/// DS read families with a measured cycle law.
enum class DSReadFamily { None, B32, U8, B64, B128, Read2B64 };

} // end anonymous namespace

static bool decodeTuple(const Metadata *MD, SmallVectorImpl<uint32_t> &Out) {
  const MDTuple *T = dyn_cast_or_null<MDTuple>(MD);
  if (!T)
    return false;
  for (const MDOperand &Op : T->operands()) {
    const ConstantInt *CI = mdconst::dyn_extract_or_null<ConstantInt>(Op);
    if (!CI || CI->getBitWidth() != 32)
      return false;
    Out.push_back(static_cast<uint32_t>(CI->getZExtValue()));
  }
  return true;
}

std::optional<LDSLaneAccess> LDSLaneAccess::decode(const MDNode *MD) {
  if (!MD || MD->getNumOperands() != 4)
    return std::nullopt;
  SmallVector<uint32_t, 8> Lanes, Waves, Pad, Swz;
  if (!decodeTuple(MD->getOperand(0), Lanes) ||
      !decodeTuple(MD->getOperand(1), Waves) ||
      !decodeTuple(MD->getOperand(2), Pad) ||
      !decodeTuple(MD->getOperand(3), Swz))
    return std::nullopt;
  if ((Lanes.size() != 6 && Lanes.size() != 7) || Pad.size() % 2 ||
      Pad.size() / 2 > MaxPadTerms || Swz.size() % 3 ||
      Swz.size() / 3 > MaxSwizzleTerms || Waves.size() > MaxWaveBases)
    return std::nullopt;

  LDSLaneAccess A;
  A.Const = Lanes[0];
  A.LaneBases.append(std::next(Lanes.begin()), Lanes.end());
  A.WaveBases.append(Waves.begin(), Waves.end());
  for (unsigned I = 0; I < Pad.size(); I += 2) {
    if (Pad[I] >= 32 || Pad[I + 1] >= 32)
      return std::nullopt;
    A.Pad.push_back({Pad[I], Pad[I + 1]});
  }
  for (unsigned I = 0; I < Swz.size(); I += 3) {
    uint32_t M = Swz[I], B = Swz[I + 1], H = Swz[I + 2];
    if (M < 1 || uint64_t(M) + B + H > 32)
      return std::nullopt;
    A.Swz.push_back({M, B, H});
  }
  return A;
}

uint32_t LDSLaneAccess::getOffset(unsigned Lane, unsigned Wave) const {
  uint32_t X = Const;
  for (auto [I, B] : enumerate(LaneBases))
    if (Lane >> I & 1)
      X ^= B;
  for (auto [J, G] : enumerate(WaveBases))
    if (Wave >> J & 1)
      X ^= G;
  uint32_t P = X;
  for (auto [S, Pd] : Pad)
    P += (X >> S) << Pd;
  for (const auto &[M, B, H] : Swz) {
    uint32_t Mask = maskTrailingOnes<uint32_t>(M) << (B + H);
    P ^= (P & Mask) >> H;
  }
  return P;
}

static DSReadFamily getDSReadFamily(unsigned Opcode) {
  switch (Opcode) {
  case AMDGPU::DS_READ_B32:
  case AMDGPU::DS_READ_B32_gfx9:
    return DSReadFamily::B32;
  case AMDGPU::DS_READ_U8:
  case AMDGPU::DS_READ_U8_gfx9:
    return DSReadFamily::U8;
  case AMDGPU::DS_READ_B64:
  case AMDGPU::DS_READ_B64_gfx9:
    return DSReadFamily::B64;
  case AMDGPU::DS_READ_B128:
  case AMDGPU::DS_READ_B128_gfx9:
    return DSReadFamily::B128;
  case AMDGPU::DS_READ2_B64:
  case AMDGPU::DS_READ2_B64_gfx9:
  case AMDGPU::DS_READ2ST64_B64:
  case AMDGPU::DS_READ2ST64_B64_gfx9:
    return DSReadFamily::Read2B64;
  default:
    return DSReadFamily::None;
  }
}

namespace {

/// One measured family law: how lanes form groups, how many banks a group
/// sees, and how many dwords each lane reads. Cycles = sum over groups of the
/// group's conflict multiple (the largest number of distinct dwords sharing a
/// bank), times NumPasses for read2 (both halves share one vaddr, so they
/// differ by a uniform shift and cost the same).
struct FamilyLaw {
  unsigned NumBanks;
  unsigned DwordsPerLane;
  unsigned NumPasses;
  unsigned (*GroupOf)(unsigned Lane);
  unsigned NumGroups;
};

} // end anonymous namespace

static unsigned seq32(unsigned Lane) { return Lane / 32; }
static unsigned seq16(unsigned Lane) { return Lane / 16; }
static unsigned b128Coset(unsigned Lane) {
  unsigned T234 = ((Lane >> 2) ^ (Lane >> 3) ^ (Lane >> 4)) & 1;
  return T234 | (((Lane >> 5) & 1) << 1);
}

/// gfx950 laws.
static const FamilyLaw *getGFX950Law(DSReadFamily F) {
  static const FamilyLaw B32{32, 1, 1, seq32, 2};
  static const FamilyLaw B64{64, 2, 1, seq32, 2};
  static const FamilyLaw B128{64, 4, 1, b128Coset, 4};
  static const FamilyLaw Read2B64{32, 2, 2, seq16, 4};
  switch (F) {
  case DSReadFamily::B32:
  case DSReadFamily::U8:
    return &B32;
  case DSReadFamily::B64:
    return &B64;
  case DSReadFamily::B128:
    return &B128;
  case DSReadFamily::Read2B64:
    return &Read2B64;
  case DSReadFamily::None:
    return nullptr;
  }
  llvm_unreachable("unknown DS read family");
}

static unsigned computeCycles(const FamilyLaw &Law, const LDSLaneAccess &A,
                              unsigned Wave) {
  constexpr unsigned NumLanes = 64;
  constexpr unsigned MaxGroups = 4;
  SmallVector<uint32_t, 128> Dwords[MaxGroups];
  for (unsigned Lane = 0; Lane != NumLanes; ++Lane) {
    // The laws enumerate the dwords of a naturally aligned access, and an omitted XOR offset only permutes conflicts for one.
    if (A.getOffset(Lane, Wave) % (Law.DwordsPerLane * 4))
      return 0;
    uint32_t Dw = A.getOffset(Lane, Wave) / 4;
    for (unsigned K = 0; K != Law.DwordsPerLane; ++K)
      Dwords[Law.GroupOf(Lane)].push_back(Dw + K);
  }
  unsigned Cycles = 0;
  for (unsigned G = 0; G != Law.NumGroups; ++G) {
    SmallVectorImpl<uint32_t> &D = Dwords[G];
    llvm::sort(D);
    D.erase(llvm::unique(D), D.end());
    unsigned PerBank[64] = {};
    unsigned Max = 0;
    for (uint32_t Dw : D)
      Max = std::max(Max, ++PerBank[Dw % Law.NumBanks]);
    Cycles += Max;
  }
  return Cycles * Law.NumPasses;
}

static unsigned computeGFX950DSReadCycles(DSReadFamily Family,
                                          const LDSLaneAccess &A) {
  const FamilyLaw *Law = getGFX950Law(Family);
  // gfx950 is wave64 only.
  if (!Law || A.LaneBases.size() != 6)
    return 0;

  unsigned Cycles = 0;
  unsigned NumWaveBases =
      std::min<unsigned>(A.WaveBases.size(), MaxGFX950WaveBases);
  for (unsigned W = 0, E = 1u << NumWaveBases; W != E; ++W) {
    unsigned WaveCycles = computeCycles(*Law, A, W);
    if (!WaveCycles)
      return 0;
    Cycles = std::max(Cycles, WaveCycles);
  }
  return Cycles;
}

static const MDNode *getLDSAccessAnnotation(const MachineInstr &MI) {
  if (MI.memoperands_empty())
    return nullptr;
  const MDNode *MD = (*MI.memoperands_begin())->getLDSAccess();
  for (const MachineMemOperand *MMO : MI.memoperands())
    if (MMO->getLDSAccess() != MD ||
        MMO->getAddrSpace() != AMDGPUAS::LOCAL_ADDRESS)
      return nullptr;
  return MD;
}

unsigned AMDGPU::getAnnotatedDSReadCycles(const MachineInstr &MI) {
  DSReadFamily Family = getDSReadFamily(MI.getOpcode());
  if (Family == DSReadFamily::None)
    return 0;
  const MDNode *MD = getLDSAccessAnnotation(MI);
  if (!MD)
    return 0;

  const MachineFunction &MF = *MI.getMF();
  DenseMap<std::pair<const MDNode *, unsigned>, unsigned> &Cache =
      MF.getInfo<SIMachineFunctionInfo>()->getLDSAccessCyclesCache();
  auto [It, Inserted] = Cache.try_emplace({MD, llvm::to_underlying(Family)}, 0);
  if (!Inserted)
    return It->second;

  std::optional<LDSLaneAccess> A = LDSLaneAccess::decode(MD);
  if (!A)
    return 0;
  It->second = computeGFX950DSReadCycles(Family, *A);
  return It->second;
}
