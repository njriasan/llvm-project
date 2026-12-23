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
#include "llvm/Support/MathExtras.h"

using namespace llvm;
using namespace llvm::AMDGPU;

/// A workgroup holds at most 1024 lanes, i.e. 16 wave64 waves.
static constexpr unsigned MaxWaveBases = 4;

static bool decodeTuple(const Metadata *MD, SmallVectorImpl<uint32_t> &Out) {
  const auto *T = dyn_cast_or_null<MDTuple>(MD);
  if (!T)
    return false;
  for (const MDOperand &Op : T->operands()) {
    auto *CI = mdconst::dyn_extract_or_null<ConstantInt>(Op);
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
  if (Lanes.empty() || Pad.size() % 2 || Swz.size() % 3 ||
      Waves.size() > MaxWaveBases)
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

DSReadFamily AMDGPU::getDSReadFamily(unsigned Opcode) {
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
  /// Lane group key.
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

/// gfx950 laws (v13). Single-wave dependent-latency measurements on MI350
/// (s_memtime, conflict-free and 2- to 64-way conflicted patterns) add one
/// shader clock of load-to-use latency per extra cycle these laws predict.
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

std::optional<DSCost> AMDGPU::computeGFX950DSReadCost(DSReadFamily Family,
                                                      const LDSLaneAccess &A) {
  const FamilyLaw *Law = getGFX950Law(Family);
  // gfx950 is wave64 only.
  if (!Law || A.LaneBases.size() != 6)
    return std::nullopt;

  DSCost Cost;
  Cost.BaseCycles = Law->NumGroups * Law->NumPasses;
  for (unsigned W = 0, E = 1u << A.WaveBases.size(); W != E; ++W)
    Cost.Cycles = std::max(Cost.Cycles, computeCycles(*Law, A, W));
  return Cost;
}

const MDNode *AMDGPU::getLDSAccessAnnotation(const MachineInstr &MI) {
  if (MI.memoperands_empty())
    return nullptr;
  const MDNode *MD = (*MI.memoperands_begin())->getLDSAccess();
  for (const MachineMemOperand *MMO : drop_begin(MI.memoperands()))
    if (MMO->getLDSAccess() != MD)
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
  auto &Cache = MF.getInfo<SIMachineFunctionInfo>()->getLDSAccessCyclesCache();
  auto [It, Inserted] = Cache.try_emplace({MD, MI.getOpcode()}, 0);
  if (!Inserted)
    return It->second;

  std::optional<LDSLaneAccess> A = LDSLaneAccess::decode(MD);
  if (!A)
    return 0;
  std::optional<DSCost> Cost = computeGFX950DSReadCost(Family, *A);
  if (!Cost)
    return 0;
  // Only a conflicted read2 can exceed the cap.
  assert(Cost->Cycles >= MinAnnotatedDSReadCycles &&
         "no WriteLDSAnnotated* write for this cycle count");
  It->second = std::min(Cost->Cycles, MaxAnnotatedDSReadCycles);
  return It->second;
}
