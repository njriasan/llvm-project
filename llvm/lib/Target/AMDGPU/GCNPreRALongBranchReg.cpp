//===-- GCNPreRALongBranchReg.cpp ----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// \file
// \brief Pass to estimate pre RA branch size and reserve a pair of SGPRs if
// there is a long branch. Branch size at this point is difficult to track since
// we have no idea what spills will be inserted later on. We assume at least
// 8 bytes per instruction, and more where the instruction is already known
// to be larger, as inline asm usually is. Tuning of what is considered
// "long" is handled through the amdgpu-long-branch-factor cl argument, which
// sets LongBranchFactor.
//===----------------------------------------------------------------------===//
#include "GCNPreRALongBranchReg.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-pre-ra-long-branch-reg"

namespace {

class GCNPreRALongBranchReg {

  struct BasicBlockInfo {
    // Offset - Distance from the beginning of the function to the beginning
    // of this basic block.
    uint64_t Offset = 0;
    // Size - Size of the basic block in bytes
    uint64_t Size = 0;
  };
  void generateBlockInfo(MachineFunction &MF,
                         SmallVectorImpl<BasicBlockInfo> &BlockInfo,
                         const SIInstrInfo *TII);

public:
  GCNPreRALongBranchReg() = default;
  bool run(MachineFunction &MF);
};

class GCNPreRALongBranchRegLegacy : public MachineFunctionPass {
public:
  static char ID;
  GCNPreRALongBranchRegLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    return GCNPreRALongBranchReg().run(MF);
  }

  StringRef getPassName() const override {
    return "AMDGPU Pre-RA Long Branch Reg";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};
} // End anonymous namespace.

char GCNPreRALongBranchRegLegacy::ID = 0;

INITIALIZE_PASS(GCNPreRALongBranchRegLegacy, DEBUG_TYPE,
                "AMDGPU Pre-RA Long Branch Reg", false, false)

char &llvm::GCNPreRALongBranchRegID = GCNPreRALongBranchRegLegacy::ID;

static uint64_t getEstimatedInstSize(const MachineInstr &MI,
                                     const SIInstrInfo *TII) {
  if (MI.isMetaInstruction())
    return 0;
  if (MI.isBundle()) {
    // getInstBundleSize wouldn't apply the guards below to the members.
    uint64_t Size = 0;
    MachineBasicBlock::const_instr_iterator I = MI.getIterator();
    MachineBasicBlock::const_instr_iterator E = MI.getParent()->instr_end();
    while (++I != E && I->isInsideBundle())
      Size += getEstimatedInstSize(*I, TII);
    return Size;
  }
  // Later passes can still grow the code, so keep the old 8 bytes per
  // instruction as a floor. An instruction that is already larger, above
  // all inline asm, counts for what branch relaxation will measure.
  // getInstSizeInBytes asserts on soft waitcnts and on pseudos with no
  // encoding on this subtarget, so those keep the floor.
  unsigned Opcode = MI.getOpcode();
  if (SIInstrInfo::getNonSoftWaitcntOpcode(Opcode) != Opcode)
    return 8;
  if (!MI.isInlineAsm() && TII->pseudoToMCOpcode(Opcode) == -1)
    return 8;
  return std::max<uint64_t>(8, TII->getInstSizeInBytes(MI));
}

void GCNPreRALongBranchReg::generateBlockInfo(
    MachineFunction &MF, SmallVectorImpl<BasicBlockInfo> &BlockInfo,
    const SIInstrInfo *TII) {

  BlockInfo.resize(MF.getNumBlockIDs());

  for (const MachineBasicBlock &MBB : MF) {
    uint64_t Size = 0;
    for (const MachineInstr &MI : MBB)
      Size += getEstimatedInstSize(MI, TII);
    BlockInfo[MBB.getNumber()].Size = Size;
  }
  uint64_t PrevNum = (&MF)->begin()->getNumber();
  for (auto &MBB :
       make_range(std::next(MachineFunction::iterator((&MF)->begin())),
                  (&MF)->end())) {
    uint64_t Num = MBB.getNumber();
    uint64_t Offset = BlockInfo[PrevNum].Offset + BlockInfo[PrevNum].Size;
    // Alignment padding counts towards a branch distance, the same way
    // branch relaxation accounts for it.
    const Align Alignment = MBB.getAlignment();
    const Align ParentAlign = MF.getAlignment();
    Offset = alignTo(Offset, Alignment);
    if (Alignment > ParentAlign)
      Offset += Alignment.value() - ParentAlign.value();
    BlockInfo[Num].Offset = Offset;
    PrevNum = Num;
  }
}

bool GCNPreRALongBranchReg::run(MachineFunction &MF) {
  const GCNSubtarget &STM = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo *TII = STM.getInstrInfo();
  const SIRegisterInfo *TRI = STM.getRegisterInfo();
  SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();
  MachineRegisterInfo &MRI = MF.getRegInfo();

  // For now, reserve highest available SGPR pair. After RA,
  // shift down to a lower unused pair of SGPRs
  // If all registers are used, then findUnusedRegister will return
  // AMDGPU::NoRegister.
  constexpr bool ReserveHighestRegister = true;
  Register LongBranchReservedReg = TRI->findUnusedRegister(
      MRI, &AMDGPU::SGPR_64RegClass, MF, ReserveHighestRegister);
  if (!LongBranchReservedReg)
    return false;

  // Approximate code size and offsets of each basic block
  SmallVector<BasicBlockInfo, 16> BlockInfo;
  generateBlockInfo(MF, BlockInfo, TII);

  for (const MachineBasicBlock &MBB : MF) {
    const BasicBlockInfo &SrcInfo = BlockInfo[MBB.getNumber()];
    // isBranchOffsetInRange takes the distance from the branch itself, so
    // work back from the end of the block over its terminators.
    uint64_t TerminatorsSize = 0;
    for (const MachineInstr &MI : MBB.terminators())
      TerminatorsSize += getEstimatedInstSize(MI, TII);
    int64_t BranchOffset = SrcInfo.Offset + SrcInfo.Size - TerminatorsSize;
    for (const MachineInstr &MI : MBB.terminators()) {
      uint64_t Size = getEstimatedInstSize(MI, TII);
      // Branch relaxation also needs the registers for an out of range
      // conditional branch, which it turns into a long unconditional one.
      // Control-flow pseudos count as conditional branches, but relaxation
      // can't relax them and isBranchOffsetInRange only takes SOPP and SOPK.
      // A debug branch can also carry an immediate target rather than a
      // block, and relaxation leaves those alone too.
      if ((MI.isConditionalBranch() || MI.isUnconditionalBranch()) &&
          (SIInstrInfo::isSOPP(MI) || SIInstrInfo::isSOPK(MI)) &&
          MI.getOperand(0).isMBB()) {
        MachineBasicBlock *DestBB = TII->getBranchDestBlock(MI);
        int64_t DestOffset = BlockInfo[DestBB->getNumber()].Offset;
        int64_t BlockDistance = static_cast<int64_t>(
            STM.getCLOpts().long_branch_factor * (DestOffset - BranchOffset));
        // If the distance falls outside the threshold assume it is a long
        // branch and we need to reserve the registers
        if (!TII->isBranchOffsetInRange(MI.getOpcode(), BlockDistance)) {
          MFI->setLongBranchReservedReg(LongBranchReservedReg);
          return true;
        }
      }
      BranchOffset += Size;
    }
  }
  return false;
}

PreservedAnalyses
GCNPreRALongBranchRegPass::run(MachineFunction &MF,
                               MachineFunctionAnalysisManager &MFAM) {
  GCNPreRALongBranchReg().run(MF);
  return PreservedAnalyses::all();
}
