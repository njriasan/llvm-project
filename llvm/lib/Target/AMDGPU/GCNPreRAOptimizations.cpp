//===-- GCNPreRAOptimizations.cpp -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// This pass combines split register tuple initialization into a single pseudo:
///
///   undef %0.sub1:sreg_64 = S_MOV_B32 1
///   %0.sub0:sreg_64 = S_MOV_B32 2
/// =>
///   %0:sreg_64 = S_MOV_B64_IMM_PSEUDO 0x200000001
///
/// This is to allow rematerialization of a value instead of spilling. It is
/// supposed to be done after register coalescer to allow it to do its job and
/// before actual register allocation to allow rematerialization.
///
/// Right now the pass only handles 64 bit SGPRs with immediate initializers,
/// although the same shall be possible with other register classes and
/// instructions if necessary.
///
/// With -amdgpu-occupancy-cse, the pass also merges identical instructions that
/// MachineCSE kept apart, typically cheap ones whose earlier copy is not in an
/// immediate predecessor. MachineCSE runs before scheduling and cannot know
/// whether extending a live range costs occupancy or spills. Here the schedule
/// and the function's occupancy are final, so a merge is kept only if the
/// register pressure of every block whose live registers grow still fits the
/// budget of that occupancy, less a reserve of VGPRs for the allocator to
/// honor the anti-hints computed afterwards.
///
/// This pass also adds register allocation hints to COPY.
/// The hints will be post-processed by SIRegisterInfo::getRegAllocationHints.
/// When using True16, we often see COPY moving a 16-bit value between a VGPR_32
/// and a VGPR_16. If we use the VGPR_16 that corresponds to the lo16 bits of
/// the VGPR_32, the COPY can be completely eliminated.
///
//===----------------------------------------------------------------------===//

#include "GCNPreRAOptimizations.h"
#include "AMDGPU.h"
#include "GCNPreRAAntiHints.h"
#include "GCNRegPressure.h"
#include "GCNSubtarget.h"
#include "MCTargetDesc/AMDGPUMCTargetDesc.h"
#include "SIInstrInfo.h"
#include "SIMachineFunctionInfo.h"
#include "SIRegisterInfo.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/Register.h"
#include "llvm/CodeGen/TargetSchedule.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-pre-ra-optimizations"

STATISTIC(NumOccupancyCSE, "Number of instructions merged within the "
                           "occupancy register budget");
STATISTIC(NumOccupancyCSERejected,
          "Number of merges rolled back for exceeding the occupancy budget");

namespace {

class GCNPreRAOptimizationsImpl {
private:
  const SIInstrInfo *TII;
  const SIRegisterInfo *TRI;
  MachineRegisterInfo *MRI;
  LiveIntervals *LIS;
  MachineLoopInfo *MLI;
  TargetSchedModel SchedModel;

  bool processReg(Register Reg);

  // Occupancy-budgeted CSE.
  bool isOccupancyCSECandidate(const MachineInstr &MI) const;
  bool haveSameOperandValues(const MachineInstr &Keep,
                             const MachineInstr &Dup) const;
  bool isSafeAcrossLoopExit(const MachineInstr &Keep,
                            const MachineInstr &Dup) const;
  bool execUnchangedBetween(const MachineInstr &Keep,
                            const MachineInstr &Dup) const;
  GCNRegPressure getBlockMaxPressure(const MachineBasicBlock &MBB) const;
  DenseMap<const MachineInstr *, GCNRegPressure>
  getBlockPressureProfile(const MachineBasicBlock &MBB) const;
  bool fitsBudget(const GCNRegPressure &RP) const;
  bool blockFitsBudget(const MachineBasicBlock &MBB) const;
  bool tryMergeWithinBudget(MachineInstr &Keep, ArrayRef<MachineInstr *> Dups);
  bool cseWithinOccupancyBudget(MachineFunction &MF);

  const GCNSubtarget *ST = nullptr;
  const MachineFunction *CurMF = nullptr;
  unsigned BudgetOccupancy = 0;
  unsigned VGPRReserve = 0;
  bool ModeIsWritten = false;
  bool HasRegMask = false;
  bool HasSrcState = false;
  SmallPtrSet<const MachineBasicBlock *, 8> BlocksWithInlineAsmBr;
  SmallPtrSet<const MachineBasicBlock *, 8> BlocksWritingExec;
  DenseMap<const MachineBasicBlock *,
           DenseMap<const MachineInstr *, GCNRegPressure>>
      Profiles;
  void hintTrue16Copy(const MachineInstr &MI);
  bool optimizeBVHStack(MachineInstr &MI);

public:
  GCNPreRAOptimizationsImpl(LiveIntervals *LS, MachineLoopInfo *LI = nullptr)
      : LIS(LS), MLI(LI) {}
  bool run(MachineFunction &MF);
};

class GCNPreRAOptimizationsLegacy : public MachineFunctionPass {
public:
  static char ID;

  GCNPreRAOptimizationsLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override {
    return "AMDGPU Pre-RA optimizations";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.addRequired<MachineLoopInfoWrapperPass>();
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};
} // End anonymous namespace.

INITIALIZE_PASS_BEGIN(GCNPreRAOptimizationsLegacy, DEBUG_TYPE,
                      "AMDGPU Pre-RA optimizations", false, false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineLoopInfoWrapperPass)
INITIALIZE_PASS_END(GCNPreRAOptimizationsLegacy, DEBUG_TYPE,
                    "Pre-RA optimizations", false, false)

char GCNPreRAOptimizationsLegacy::ID = 0;

char &llvm::GCNPreRAOptimizationsID = GCNPreRAOptimizationsLegacy::ID;

bool GCNPreRAOptimizationsImpl::processReg(Register Reg) {
  MachineInstr *Def0 = nullptr;
  MachineInstr *Def1 = nullptr;
  uint64_t Init = 0;
  bool Changed = false;
  SmallSet<Register, 32> ModifiedRegs;
  bool IsAGPRDst = TRI->isAGPRClass(MRI->getRegClass(Reg));

  for (MachineInstr &I : MRI->def_instructions(Reg)) {
    switch (I.getOpcode()) {
    default:
      return false;
    case AMDGPU::V_ACCVGPR_WRITE_B32_e64:
      break;
    case AMDGPU::COPY: {
      // Some subtargets cannot do an AGPR to AGPR copy directly, and need an
      // intermdiate temporary VGPR register. Try to find the defining
      // accvgpr_write to avoid temporary registers.

      if (!IsAGPRDst)
        return false;

      Register SrcReg = I.getOperand(1).getReg();

      if (!SrcReg.isVirtual())
        break;

      // Check if source of copy is from another AGPR.
      bool IsAGPRSrc = TRI->isAGPRClass(MRI->getRegClass(SrcReg));
      if (!IsAGPRSrc)
        break;

      // def_instructions() does not look at subregs so it may give us a
      // different instruction that defines the same vreg but different subreg
      // so we have to manually check subreg.
      Register SrcSubReg = I.getOperand(1).getSubReg();
      for (auto &Def : MRI->def_instructions(SrcReg)) {
        if (SrcSubReg != Def.getOperand(0).getSubReg())
          continue;

        if (Def.getOpcode() == AMDGPU::V_ACCVGPR_WRITE_B32_e64) {
          const MachineOperand &DefSrcMO = Def.getOperand(1);

          // Immediates are not an issue and can be propagated in
          // postrapseudos pass. Only handle cases where defining
          // accvgpr_write source is a vreg.
          if (DefSrcMO.isReg() && DefSrcMO.getReg().isVirtual()) {
            // Propagate source reg of accvgpr write to this copy instruction
            I.getOperand(1).setReg(DefSrcMO.getReg());
            I.getOperand(1).setSubReg(DefSrcMO.getSubReg());

            // Reg uses were changed, collect unique set of registers to update
            // live intervals at the end.
            ModifiedRegs.insert(DefSrcMO.getReg());
            ModifiedRegs.insert(SrcReg);

            Changed = true;
          }

          // Found the defining accvgpr_write, stop looking any further.
          break;
        }
      }
      break;
    }
    case AMDGPU::S_MOV_B32:
      if (I.getOperand(0).getReg() != Reg || !I.getOperand(1).isImm() ||
          I.getNumOperands() != 2)
        return false;

      switch (I.getOperand(0).getSubReg()) {
      default:
        return false;
      case AMDGPU::sub0:
        if (Def0)
          return false;
        Def0 = &I;
        Init |= Lo_32(I.getOperand(1).getImm());
        break;
      case AMDGPU::sub1:
        if (Def1)
          return false;
        Def1 = &I;
        Init |= static_cast<uint64_t>(I.getOperand(1).getImm()) << 32;
        break;
      }
      break;
    }
  }

  // For AGPR reg, check if live intervals need to be updated.
  if (IsAGPRDst) {
    if (Changed) {
      for (Register RegToUpdate : ModifiedRegs) {
        LIS->removeInterval(RegToUpdate);
        LIS->createAndComputeVirtRegInterval(RegToUpdate);
      }
    }

    return Changed;
  }

  // For SGPR reg, check if we can combine instructions.
  if (!Def0 || !Def1 || Def0->getParent() != Def1->getParent())
    return Changed;

  LLVM_DEBUG(dbgs() << "Combining:\n  " << *Def0 << "  " << *Def1
                    << "    =>\n");

  if (SlotIndex::isEarlierInstr(LIS->getInstructionIndex(*Def1),
                                LIS->getInstructionIndex(*Def0)))
    std::swap(Def0, Def1);

  LIS->RemoveMachineInstrFromMaps(*Def0);
  LIS->RemoveMachineInstrFromMaps(*Def1);
  auto NewI = BuildMI(*Def0->getParent(), *Def0, Def0->getDebugLoc(),
                      TII->get(AMDGPU::S_MOV_B64_IMM_PSEUDO), Reg)
                  .addImm(Init);

  Def0->eraseFromParent();
  Def1->eraseFromParent();
  LIS->InsertMachineInstrInMaps(*NewI);
  LIS->removeInterval(Reg);
  LIS->createAndComputeVirtRegInterval(Reg);

  LLVM_DEBUG(dbgs() << "  " << *NewI);

  return true;
}

bool GCNPreRAOptimizationsLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  LiveIntervals *LIS = &getAnalysis<LiveIntervalsWrapperPass>().getLIS();
  MachineLoopInfo *MLI = &getAnalysis<MachineLoopInfoWrapperPass>().getLI();
  return GCNPreRAOptimizationsImpl(LIS, MLI).run(MF);
}

PreservedAnalyses
GCNPreRAOptimizationsPass::run(MachineFunction &MF,
                               MachineFunctionAnalysisManager &MFAM) {
  LiveIntervals *LIS = &MFAM.getResult<LiveIntervalsAnalysis>(MF);
  // Loop info is only for the opt-in CSE; don't compute it otherwise.
  MachineLoopInfo *MLI =
      MF.getSubtarget<GCNSubtarget>().getCLOpts().occupancy_cse
          ? &MFAM.getResult<MachineLoopAnalysis>(MF)
          : nullptr;
  GCNPreRAOptimizationsImpl(LIS, MLI).run(MF);
  return PreservedAnalyses::all();
}

void GCNPreRAOptimizationsImpl::hintTrue16Copy(const MachineInstr &MI) {
  Register Dst = MI.getOperand(0).getReg();
  Register Src = MI.getOperand(1).getReg();
  const TargetRegisterClass *DstRC = TRI->getRegClassForReg(*MRI, Dst);
  bool IsDst16Bit = AMDGPU::VGPR_16RegClass.hasSubClassEq(DstRC);
  if (Dst.isVirtual() && IsDst16Bit && Src.isPhysical() &&
      TRI->getRegClassForReg(*MRI, Src) == &AMDGPU::VGPR_32RegClass)
    MRI->setRegAllocationHint(Dst, 0, TRI->getSubReg(Src, AMDGPU::lo16));
  if (Src.isVirtual() && MRI->getRegClass(Src) == &AMDGPU::VGPR_16RegClass &&
      Dst.isPhysical() && DstRC == &AMDGPU::VGPR_32RegClass)
    MRI->setRegAllocationHint(Src, 0, TRI->getSubReg(Dst, AMDGPU::lo16));
  if (!Dst.isVirtual() || !Src.isVirtual())
    return;
  if (MRI->getRegClass(Dst) == &AMDGPU::VGPR_32RegClass &&
      MRI->getRegClass(Src) == &AMDGPU::VGPR_16RegClass) {
    MRI->setRegAllocationHint(Dst, AMDGPURI::Size32, Src);
    MRI->setRegAllocationHint(Src, AMDGPURI::Size16, Dst);
  }
  if (IsDst16Bit && MRI->getRegClass(Src) == &AMDGPU::VGPR_32RegClass)
    MRI->setRegAllocationHint(Dst, AMDGPURI::Size16, Src);
}

bool GCNPreRAOptimizationsImpl::optimizeBVHStack(MachineInstr &MI) {
  SmallVector<Register, 2> UseRegs;

  // Find BVH sources for this DS_BVH_STACK instruction.
  auto CheckUse = [&](MachineOperand &Use) {
    Register Reg = Use.getReg();
    for (const MachineInstr &Src : MRI->def_instructions(Reg)) {
      if (!SIInstrInfo::isImage(Src))
        continue;
      const AMDGPU::MIMGInfo *Info = AMDGPU::getMIMGInfo(Src.getOpcode());
      const AMDGPU::MIMGBaseOpcodeInfo *BaseInfo =
          AMDGPU::getMIMGBaseOpcodeInfo(Info->BaseOpcode);
      if (!BaseInfo->BVH)
        continue;
      UseRegs.push_back(Reg);
      break;
    }
  };
  CheckUse(*TII->getNamedOperand(MI, AMDGPU::OpName::data0));
  CheckUse(*TII->getNamedOperand(MI, AMDGPU::OpName::data1));

  if (UseRegs.empty())
    return false;

  // Add implicit uses for entire BVH source registers.
  // This avoids partial reallocation of register which could
  // introduce a premature s_wait_bvhcnt.
  for (Register Reg : UseRegs) {
    MI.addOperand(MachineOperand::CreateReg(Reg, false, true));
    LIS->removeInterval(Reg);
    LIS->createAndComputeVirtRegInterval(Reg);
  }
  LLVM_DEBUG(dbgs() << "Added implicit uses to: " << MI);

  return true;
}

bool GCNPreRAOptimizationsImpl::run(MachineFunction &MF) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  TII = ST.getInstrInfo();
  MRI = &MF.getRegInfo();
  TRI = ST.getRegisterInfo();

  bool Changed = false;

  // Merge before computing anti-hints so that they see the final code.
  if (ST.getCLOpts().occupancy_cse)
    Changed |= cseWithinOccupancyBudget(MF);

  // Anti-hints only steer register allocation, so they do not count as a
  // modification of the function.
  if (ST.getCLOpts().anti_hints) {
    SchedModel.init(&ST);
    AMDGPU::HazardContext HCtx{TII, TRI, MRI, LIS, &ST, &SchedModel};
    AMDGPU::applyAntiHintRules(MF, HCtx);
  }

  for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
    Register Reg = Register::index2VirtReg(I);
    if (!LIS->hasInterval(Reg))
      continue;
    const TargetRegisterClass *RC = MRI->getRegClass(Reg);
    if ((RC->getSizeInBits() != 64 || !TRI->isSGPRClass(RC)) &&
        (ST.hasGFX90AInsts() || !TRI->isAGPRClass(RC)))
      continue;

    Changed |= processReg(Reg);
  }

  const bool HasBVHStack = ST.hasBVHDualAndBVH8Insts();
  const bool HasRealTrue16 = ST.useRealTrue16Insts();

  if (!HasRealTrue16 && !HasBVHStack)
    return Changed;

  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      // Add RA hints to improve True16 COPY elimination.
      if (HasRealTrue16 && MI.getOpcode() == AMDGPU::COPY) {
        hintTrue16Copy(MI);
        continue;
      }
      // Add implicit uses to avoid early wait on intersect ray instructions.
      if (HasBVHStack &&
          (MI.getOpcode() == AMDGPU::DS_BVH_STACK_RTN_B32 ||
           MI.getOpcode() == AMDGPU::DS_BVH_STACK_PUSH8_POP1_RTN_B32 ||
           MI.getOpcode() == AMDGPU::DS_BVH_STACK_PUSH8_POP2_RTN_B64)) {
        Changed |= optimizeBVHStack(MI);
        continue;
      }
    }
  }

  return Changed;
}

bool GCNPreRAOptimizationsImpl::isOccupancyCSECandidate(
    const MachineInstr &MI) const {
  if (MI.isDebugInstr() || MI.isPHI() || MI.isCopyLike() ||
      MI.isImplicitDef() || MI.isTerminator() || MI.isCall() ||
      MI.isInlineAsm() || MI.isBundled() || MI.mayLoadOrStore() ||
      MI.hasUnmodeledSideEffects() || MI.isConvergent() ||
      MI.mayRaiseFPException() || MI.getNumExplicitDefs() != 1)
    return false;

  const MachineOperand &Def = MI.getOperand(0);
  if (!Def.isReg() || !Def.getReg().isVirtual() || Def.getSubReg() ||
      !MRI->hasOneDef(Def.getReg()))
    return false;
  // Merging a dead value buys nothing, and a duplicate whose only use is
  // undef brings no live use with it.
  if (none_of(MRI->use_operands(Def.getReg()),
              [](const MachineOperand &MO) {
                return !MO.isDebug() && !MO.isUndef();
              }) ||
      any_of(MRI->use_operands(Def.getReg()),
             [](const MachineOperand &MO) { return MO.isTied(); }))
    return false;
  // These queries have no operands to compare, yet a kill between two of
  // them changes the live-lane mask SIWholeQuadMode lowers them to.
  if (MI.getOpcode() == AMDGPU::SI_PS_LIVE ||
      MI.getOpcode() == AMDGPU::SI_LIVE_MASK)
    return false;

  for (const MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.getReg() || &MO == &Def)
      continue;
    if (MO.isTied())
      return false;
    // Instruction identity ignores the undef flag, so an undef use here
    // could replace a real use in the duplicate.
    if (MO.isUse() && MO.isUndef())
      return false;
    Register Reg = MO.getReg();
    if (MO.isDef()) {
      // Only dead implicit physical defs (e.g. SCC) may go away with MI, and
      // not even those when a $src_* report may read the state they set.
      if (Reg.isVirtual() || !MO.isDead() || HasSrcState)
        return false;
      continue;
    }
    if (Reg.isVirtual())
      continue;
    if (Reg == AMDGPU::EXEC) {
      // EXEC may only be the implicit mask of a per-lane result. A mask
      // result such as V_CMP, or an explicit read, takes EXEC as a value.
      if (!MO.isImplicit() || !TRI->hasVGPRs(MRI->getRegClass(Def.getReg())))
        return false;
      continue;
    }
    // A call's register mask clobbers physical registers without defining
    // them, so none of them is constant in a function that has one.
    if (HasRegMask)
      return false;
    // isConstantPhysReg only says nothing defines the register, which is
    // also true of $m0 and the $src_* state reports. MODE below is the one
    // physical value this pass tracks for itself.
    if (Reg == AMDGPU::MODE && !ModeIsWritten)
      continue;
    return false;
  }
  return true;
}

// Whether every virtual register operand of Keep and Dup reads the same value.
bool GCNPreRAOptimizationsImpl::haveSameOperandValues(
    const MachineInstr &Keep, const MachineInstr &Dup) const {
  SlotIndex KeepIdx = LIS->getInstructionIndex(Keep);
  SlotIndex DupIdx = LIS->getInstructionIndex(Dup);
  for (const MachineOperand &MO : Keep.uses()) {
    if (!MO.isReg() || !MO.getReg().isVirtual())
      continue;
    const LiveInterval &LI = LIS->getInterval(MO.getReg());
    const VNInfo *KeepVN = LI.Query(KeepIdx).valueIn();
    if (!KeepVN || KeepVN != LI.Query(DupIdx).valueIn())
      return false;
  }
  return true;
}

// A lane leaves a loop with a divergent exit while others keep iterating, and
// a VALU result keeps, per lane, the value of that lane's last iteration. Dup
// after the loop computes the same value only if Keep's operands do not change
// inside the loop; a uniform operand updated by later iterations would not.
bool GCNPreRAOptimizationsImpl::isSafeAcrossLoopExit(
    const MachineInstr &Keep, const MachineInstr &Dup) const {
  if (!Keep.readsRegister(AMDGPU::EXEC, TRI))
    return true;
  const MachineLoop *Outer = nullptr;
  for (const MachineLoop *L = MLI->getLoopFor(Keep.getParent());
       L && !L->contains(Dup.getParent()); L = L->getParentLoop())
    Outer = L;
  if (!Outer)
    return true;
  SlotIndex KeepIdx = LIS->getInstructionIndex(Keep);
  for (const MachineOperand &MO : Keep.uses()) {
    if (!MO.isReg() || !MO.getReg().isVirtual())
      continue;
    const VNInfo *VN = LIS->getInterval(MO.getReg()).Query(KeepIdx).valueIn();
    if (!VN || Outer->contains(LIS->getMBBFromIndex(VN->def)))
      return false;
  }
  return true;
}

// Whether no path from Keep to Dup writes EXEC. Structured control flow
// narrows and restores the mask in terminators and join blocks alike, and a
// write on one arm of a diamond dominates neither instruction, so the only
// simple sound rule is to leave a merge alone when EXEC may have changed.
bool GCNPreRAOptimizationsImpl::execUnchangedBetween(
    const MachineInstr &Keep, const MachineInstr &Dup) const {
  auto WritesExecBetween = [&](MachineBasicBlock::const_iterator Begin,
                               MachineBasicBlock::const_iterator End) {
    for (; Begin != End; ++Begin)
      if (Begin->modifiesRegister(AMDGPU::EXEC, TRI))
        return true;
    return false;
  };
  if (Keep.getParent() == Dup.getParent())
    return !WritesExecBetween(std::next(Keep.getIterator()), Dup.getIterator());
  if (WritesExecBetween(std::next(Keep.getIterator()),
                        Keep.getParent()->end()) ||
      WritesExecBetween(Dup.getParent()->begin(), Dup.getIterator()))
    return false;
  // Keep dominates Dup, so walking predecessors back to Keep's block visits
  // exactly the blocks that can run between them, loop bodies included.
  SmallPtrSet<const MachineBasicBlock *, 16> Visited;
  SmallVector<const MachineBasicBlock *, 8> Worklist(
      Dup.getParent()->pred_begin(), Dup.getParent()->pred_end());
  while (!Worklist.empty()) {
    const MachineBasicBlock *MBB = Worklist.pop_back_val();
    if (MBB == Dup.getParent()) {
      // A cycle returns to Dup without passing Keep, so the tail of Dup's
      // own block also runs between the two.
      if (WritesExecBetween(std::next(Dup.getIterator()), MBB->end()))
        return false;
      continue;
    }
    if (MBB == Keep.getParent() || !Visited.insert(MBB).second)
      continue;
    if (BlocksWritingExec.contains(MBB))
      return false;
    Worklist.append(MBB->pred_begin(), MBB->pred_end());
  }
  return true;
}

GCNRegPressure GCNPreRAOptimizationsImpl::getBlockMaxPressure(
    const MachineBasicBlock &MBB) const {
  auto NonDbg = make_filter_range(
      MBB, [](const MachineInstr &MI) { return !MI.isDebugInstr(); });
  if (NonDbg.begin() == NonDbg.end())
    return GCNRegPressure();
  GCNUpwardRPTracker RPT(*LIS);
  RPT.reset(MBB.back());
  for (const MachineInstr &MI : reverse(MBB)) {
    if (!MI.isDebugInstr())
      RPT.recede(MI);
  }
  return RPT.getMaxPressure();
}

// Register pressure after each instruction of MBB, plus the block's live-ins
// under the null key.
DenseMap<const MachineInstr *, GCNRegPressure>
GCNPreRAOptimizationsImpl::getBlockPressureProfile(
    const MachineBasicBlock &MBB) const {
  DenseMap<const MachineInstr *, GCNRegPressure> Profile;
  auto NonDbg = make_filter_range(
      MBB, [](const MachineInstr &MI) { return !MI.isDebugInstr(); });
  if (NonDbg.begin() == NonDbg.end())
    return Profile;
  GCNUpwardRPTracker RPT(*LIS);
  RPT.reset(MBB.back());
  for (const MachineInstr &MI : reverse(MBB)) {
    if (MI.isDebugInstr())
      continue;
    Profile[&MI] = RPT.getPressure();
    RPT.recede(MI);
  }
  Profile[nullptr] = RPT.getPressure();
  return Profile;
}

static bool rpNotGreater(const GCNRegPressure &New, const GCNRegPressure &Old) {
  return New.getSGPRNum() <= Old.getSGPRNum() &&
         New.getArchVGPRNum() <= Old.getArchVGPRNum() &&
         New.getAGPRNum() <= Old.getAGPRNum() &&
         New.getVGPRNum(true) <= Old.getVGPRNum(true);
}

bool GCNPreRAOptimizationsImpl::fitsBudget(const GCNRegPressure &RP) const {
  const MachineFunction &MF = *CurMF;
  GCNRPTarget Target(BudgetOccupancy, MF, RP);
  if (!Target.satisfied())
    return false;
  bool Unified = ST->hasGFX90AInsts();
  return uint64_t(RP.getArchVGPRNum()) + VGPRReserve <= Target.getMaxVGPRs() &&
         (!Unified || uint64_t(RP.getVGPRNum(true)) + VGPRReserve <=
                          ST->getMaxNumVGPRs(BudgetOccupancy,
                                             MF.getInfo<SIMachineFunctionInfo>()
                                                 ->getDynamicVGPRBlockSize()));
}

// The instantaneous pressure undercounts what the allocator needs when live
// intervals fragment the register file, so also require the greedy allocation
// estimate that the scheduler's live interval stage uses to fit.
bool GCNPreRAOptimizationsImpl::blockFitsBudget(
    const MachineBasicBlock &MBB) const {
  if (!fitsBudget(getBlockMaxPressure(MBB)))
    return false;
  if (MBB.empty())
    return true;
  GCNRPTracker::LiveRegSet LiveIns =
      getLiveRegs(LIS->getMBBStartIdx(&MBB), *LIS, *MRI);
  unsigned GreedyVGPRs = estimateGreedyVGPRPressure(MBB.begin(), MBB.end(),
                                                    LiveIns, *LIS, *MRI, *TRI);
  GCNRPTarget Target(BudgetOccupancy, *CurMF, GCNRegPressure());
  return uint64_t(GreedyVGPRs) + VGPRReserve <= Target.getMaxVGPRs();
}

// Replace each of Dups with Keep's value, then roll all of them back unless
// every block where Keep's live range grows still fits the occupancy budget,
// or has no higher pressure at any point than before (as when the operands of
// Dups now die earlier).
bool GCNPreRAOptimizationsImpl::tryMergeWithinBudget(
    MachineInstr &Keep, ArrayRef<MachineInstr *> Dups) {
  Register KeepReg = Keep.getOperand(0).getReg();
  const TargetRegisterClass *RC = MRI->getRegClass(KeepReg);

  struct Removed {
    MachineInstr *MI;
    MachineBasicBlock *MBB;
    MachineBasicBlock::iterator InsertPt;
    Register Reg;
    SmallVector<MachineOperand *, 8> Uses;
  };
  SmallVector<Removed, 4> Merged;
  SmallVector<Register, 8> Regs = {KeepReg};
  for (MachineInstr *Dup : Dups) {
    Register DupReg = Dup->getOperand(0).getReg();
    if (MRI->getRegClass(DupReg) != RC)
      return false;
    Removed R{Dup, Dup->getParent(), std::next(Dup->getIterator()), DupReg, {}};
    for (MachineOperand &MO : MRI->use_operands(DupReg))
      R.Uses.push_back(&MO);
    Merged.push_back(std::move(R));
    Regs.push_back(DupReg);
    for (const MachineOperand &MO : Dup->uses())
      if (MO.isReg() && MO.getReg().isVirtual() &&
          !is_contained(Regs, MO.getReg()))
        Regs.push_back(MO.getReg());
  }

  SmallVector<Register, 8> PhysRegs;
  for (Removed &R : Merged)
    for (const MachineOperand &MO : R.MI->operands())
      if (MO.isReg() && MO.getReg().isPhysical() &&
          !is_contained(PhysRegs, MO.getReg()))
        PhysRegs.push_back(MO.getReg());
  auto RecomputeAll = [&]() {
    // A removed duplicate can carry dead physical defs or uses whose cached
    // regunit ranges still name its slot.
    for (Register Reg : PhysRegs)
      LIS->removeAllRegUnitsForPhysReg(Reg.asMCReg());
    for (Register Reg : Regs) {
      if (LIS->hasInterval(Reg))
        LIS->removeInterval(Reg);
      if (!MRI->reg_nodbg_empty(Reg))
        LIS->createAndComputeVirtRegInterval(Reg);
    }
  };

  LiveRange OldKeepRange(LIS->getInterval(KeepReg));
  for (Removed &R : Merged) {
    LIS->RemoveMachineInstrFromMaps(*R.MI);
    R.MBB->remove(R.MI);
    for (MachineOperand *MO : R.Uses) {
      MO->setReg(KeepReg);
      MO->setIsKill(false);
    }
  }
  RecomputeAll();

  // Live registers only grow where Keep's live range was extended.
  bool Fits = true;
  SmallPtrSet<const MachineBasicBlock *, 8> Checked;
  for (const LiveRange::Segment &S : LIS->getInterval(KeepReg)) {
    for (SlotIndex Idx = S.start; Fits && Idx < S.end;) {
      const MachineBasicBlock *MBB = LIS->getMBBFromIndex(Idx);
      SlotIndex End = LIS->getMBBEndIdx(MBB);
      const LiveRange::Segment *Old = OldKeepRange.getSegmentContaining(Idx);
      bool Grows = !Old || Old->end < std::min(End, S.end);
      // The pressure model does not see registers clobbered by calls. A loop
      // that contains none of Dups gains a live value but saves nothing; even
      // within budget, that can keep a loop-carried value from sharing its
      // register, and the copy then waits early on loads still in flight.
      const MachineLoop *L = Grows ? MLI->getLoopFor(MBB) : nullptr;
      if (Grows &&
          (any_of(*MBB, [](const MachineInstr &MI) { return MI.isCall(); }) ||
           (L && none_of(Merged, [&](const Removed &R) {
              return L->contains(R.MBB);
            })))) {
        Fits = false;
        break;
      }
      if (Grows && Checked.insert(MBB).second && !blockFitsBudget(*MBB)) {
        const DenseMap<const MachineInstr *, GCNRegPressure> &OldProfile =
            Profiles[MBB];
        Fits = all_of(getBlockPressureProfile(*MBB), [&](const auto &P) {
          auto It = OldProfile.find(P.first);
          return It != OldProfile.end() && rpNotGreater(P.second, It->second);
        });
      }
      Idx = End;
    }
  }

  if (!Fits) {
    for (Removed &R : reverse(Merged)) {
      R.MBB->insert(R.InsertPt, R.MI);
      LIS->InsertMachineInstrInMaps(*R.MI);
      for (MachineOperand *MO : R.Uses)
        MO->setReg(R.Reg);
    }
    RecomputeAll();
    ++NumOccupancyCSERejected;
    return false;
  }

  MRI->clearKillFlags(KeepReg);
  Keep.clearRegisterDeads(KeepReg);
  for (Removed &R : Merged) {
    // Identity ignores MIFlags. Keep only the flags every merged
    // instruction carries, as MachineCSE does; doing this only once the
    // merge stands leaves a rolled-back Keep untouched.
    Keep.setFlags(Keep.intersectFlagsWith(*R.MI));
    LLVM_DEBUG(dbgs() << "Occupancy CSE: " << printReg(R.Reg) << " -> "
                      << printReg(KeepReg) << " in "
                      << printMBBReference(*R.MBB) << '\n');
    R.MBB->getParent()->deleteMachineInstr(R.MI);
    ++NumOccupancyCSE;
  }
  // Pressure may have dropped anywhere the removed operands were live.
  for (auto &[MBB, Profile] : Profiles)
    Profile = getBlockPressureProfile(*MBB);
  return true;
}

bool GCNPreRAOptimizationsImpl::cseWithinOccupancyBudget(MachineFunction &MF) {
  ST = &MF.getSubtarget<GCNSubtarget>();
  CurMF = &MF;
  const SIMachineFunctionInfo &MFI = *MF.getInfo<SIMachineFunctionInfo>();
  // The scheduler has settled on this occupancy; never trade it away.
  BudgetOccupancy = MFI.getOccupancy();
  VGPRReserve = ST->getCLOpts().occupancy_cse_vgpr_reserve;

  ModeIsWritten = false;
  HasRegMask = false;
  HasSrcState = false;
  BlocksWritingExec.clear();
  BlocksWithInlineAsmBr.clear();
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB.instrs()) {
      if (MI.modifiesRegister(AMDGPU::MODE, TRI))
        ModeIsWritten = true;
      if (MI.modifiesRegister(AMDGPU::EXEC, TRI))
        BlocksWritingExec.insert(&MBB);
      if (MI.getOpcode() == TargetOpcode::INLINEASM_BR)
        BlocksWithInlineAsmBr.insert(&MBB);
      HasRegMask |= any_of(MI.operands(), [](const MachineOperand &MO) {
        return MO.isRegMask();
      });
      HasSrcState |= any_of(MI.operands(), [this](const MachineOperand &MO) {
        return MO.isReg() && MO.getReg().isPhysical() &&
               (TRI->regsOverlap(MO.getReg(), AMDGPU::SRC_SCC) ||
                TRI->regsOverlap(MO.getReg(), AMDGPU::SRC_VCCZ) ||
                TRI->regsOverlap(MO.getReg(), AMDGPU::SRC_EXECZ));
      });
    }
  }

  Profiles.clear();

  MachineDominatorTree &MDT = LIS->getDomTree();
  bool Changed = false;
  for (unsigned Round = 0; Round < 4; ++Round) {
    // Program order, not hash order: which merge runs first decides which
    // one gets the remaining budget.
    MapVector<MachineInstr *, SmallVector<MachineInstr *, 2>,
              DenseMap<MachineInstr *, unsigned, MachineInstrExpressionTrait>>
        Groups;
    for (MachineBasicBlock *MBB : depth_first(&MF))
      for (MachineInstr &MI : *MBB)
        if (isOccupancyCSECandidate(MI))
          Groups[&MI].push_back(&MI);

    if (Profiles.empty()) {
      if (none_of(Groups, [](const auto &G) { return G.second.size() >= 2; }))
        break;
      for (const MachineBasicBlock &MBB : MF)
        Profiles[&MBB] = getBlockPressureProfile(MBB);
    }

    // Merge every duplicate that an instruction dominates at once, so that
    // their shared operands can die; if that does not fit, merge them one at
    // a time, deepest loop first.
    SmallPtrSet<MachineInstr *, 16> Done;
    bool Progress = false;
    for (auto &[Key, Insts] : Groups) {
      if (Insts.size() < 2)
        continue;
      for (MachineInstr *Keep : Insts) {
        if (Done.contains(Keep))
          continue;
        SmallVector<MachineInstr *, 4> Dups;
        for (MachineInstr *Dup : Insts) {
          if (Dup == Keep || Done.contains(Dup) || !MDT.dominates(Keep, Dup) ||
              !haveSameOperandValues(*Keep, *Dup) ||
              !isSafeAcrossLoopExit(*Keep, *Dup))
            continue;
          // An INLINEASM_BR in Keep's block can branch past Keep to a block
          // Keep dominates, so only its own block may reuse it.
          if (Keep->getParent() != Dup->getParent() &&
              BlocksWithInlineAsmBr.contains(Keep->getParent()))
            continue;
          if (Dup->readsRegister(AMDGPU::EXEC, TRI) &&
              !BlocksWritingExec.empty() && !execUnchangedBetween(*Keep, *Dup))
            continue;
          Dups.push_back(Dup);
        }
        if (Dups.empty())
          continue;
        if (tryMergeWithinBudget(*Keep, Dups)) {
          Done.insert_range(Dups);
          Progress = true;
          continue;
        }
        if (Dups.size() == 1)
          continue;
        stable_sort(Dups, [&](MachineInstr *A, MachineInstr *B) {
          return MLI->getLoopDepth(A->getParent()) >
                 MLI->getLoopDepth(B->getParent());
        });
        for (MachineInstr *Dup : Dups) {
          if (tryMergeWithinBudget(*Keep, Dup)) {
            Done.insert(Dup);
            Progress = true;
          }
        }
      }
    }
    Changed |= Progress;
    if (!Progress)
      break;
  }
  return Changed;
}
