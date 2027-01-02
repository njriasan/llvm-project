//===-- AMDGPUPreRAHazardRecognizer.cpp - Mitigate hazards pre-RA ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Implements hazard workarounds before register allocation for the type of
/// workarounds which need to introduce new registers.
//===----------------------------------------------------------------------===//
//

#include "AMDGPUPreRAHazardRecognizer.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/InitializePasses.h"

#define DEBUG_TYPE "amdgpu-pre-ra-hazard-recognizer"

using namespace llvm;

namespace {

class AMDGPUPreRAHazardRecognizer {
  MachineRegisterInfo *MRI;
  const GCNSubtarget *ST;
  const SIInstrInfo *TII;
  LiveIntervals *LIS;
  MachineDominatorTree *MDT;
  Register ScratchVGPR;
  bool TgSplit = false;

  void createScratchVGPR(MachineFunction &MF);
  bool handleAsyncLDSLoadStore(MachineInstr &MI);
  bool mayLeavePendingLDSStore(const MachineInstr &MI) const;
  SmallPtrSet<MachineInstr *, 16>
  findAsyncLDSAccessesNeedingFlush(MachineFunction &MF) const;

public:
  AMDGPUPreRAHazardRecognizer() = default;
  bool run(MachineFunction &MF, LiveIntervals &Intervals);
};

class AMDGPUPreRAHazardRecognizerLegacy : public MachineFunctionPass {

public:
  static char ID;

  AMDGPUPreRAHazardRecognizerLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override {
    return "AMDGPU PreRA Hazard Recognizer";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.addPreserved<MachineRegisterClassInfoWrapperPass>();
    AU.addPreserved<MachineDominatorTreeWrapperPass>();
    AU.addPreserved<SlotIndexesWrapperPass>();
    AU.addPreserved<LiveIntervalsWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // End anonymous namespace.

INITIALIZE_PASS_BEGIN(AMDGPUPreRAHazardRecognizerLegacy, DEBUG_TYPE,
                      "AMDGPU PreRA Hazard Recognizer", false, false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_END(AMDGPUPreRAHazardRecognizerLegacy, DEBUG_TYPE,
                    "AMDGPU PreRA Hazard Recognizer", false, false)

char AMDGPUPreRAHazardRecognizerLegacy::ID = 0;

char &llvm::AMDGPUPreRAHazardRecognizerLegacyID =
    AMDGPUPreRAHazardRecognizerLegacy::ID;

FunctionPass *llvm::createAMDGPUPreRAHazardRecognizerLegacyPass() {
  return new AMDGPUPreRAHazardRecognizerLegacy();
}

static bool isAsyncLDSLoadStore(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  default:
    return false;
  case AMDGPU::TENSOR_STORE_FROM_LDS_d4:
  case AMDGPU::TENSOR_STORE_FROM_LDS_d2:
  case AMDGPU::TENSOR_LOAD_TO_LDS_d4:
  case AMDGPU::TENSOR_LOAD_TO_LDS_d2:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B8:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B32:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B64:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B128:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B8_SADDR:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B32_SADDR:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B64_SADDR:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B128_SADDR:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B8:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B32:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B64:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B128:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B8_SADDR:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B32_SADDR:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B64_SADDR:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B128_SADDR:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B8:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B32:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B64:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B128:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B8_SADDR:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B32_SADDR:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B64_SADDR:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B128_SADDR:
    return true;
  }
}

static void updateMDT(MachineBasicBlock *MBB, MachineBasicBlock *SplitBB,
                      MachineDominatorTree *MDT) {
  if (!MDT || SplitBB == MBB)
    return;
  using DomTreeT = DomTreeBase<MachineBasicBlock>;
  SmallVector<DomTreeT::UpdateType, 16> DTUpdates;
  for (MachineBasicBlock *Succ : SplitBB->successors()) {
    DTUpdates.push_back({DomTreeT::Insert, SplitBB, Succ});
    DTUpdates.push_back({DomTreeT::Delete, MBB, Succ});
  }
  DTUpdates.push_back({DomTreeT::Insert, MBB, SplitBB});
  MDT->applyUpdates(DTUpdates);
}

bool AMDGPUPreRAHazardRecognizer::handleAsyncLDSLoadStore(MachineInstr &MI) {
  if (!ST->hasNeedsLDSFlushForAsyncLDSAccess() || !isAsyncLDSLoadStore(MI))
    return false;

  assert(ST->isWave32());

  MachineBasicBlock *MBB = MI.getParent();
  MachineBasicBlock *OrB = MBB;
  MachineFunction *MF = MBB->getParent();
  // Save EXEC at every flush. A call or inline assembly since the last
  // one may have narrowed it, and restoring a stale mask would
  // resurrect lanes that were killed in between.
  Register SavedExec = MRI->createVirtualRegister(&AMDGPU::SReg_32RegClass);
  MachineInstr &SaveExecInst =
      *BuildMI(*MBB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), SavedExec)
           .addReg(AMDGPU::EXEC_LO);
  OrB = MBB->splitAt(SaveExecInst, true, LIS);
  updateMDT(MBB, OrB, MDT);
  LIS->InsertMachineInstrInMaps(SaveExecInst);

  MachineInstr &InitExec =
      *BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), AMDGPU::EXEC_LO)
           .addImm(63);

  if (!ScratchVGPR)
    createScratchVGPR(*MF);

  // The masked move preserves the scratch register's inactive lanes. Model
  // that as a tied use so all the definitions belong to one live interval.
  auto InitScratch =
      BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::V_MOV_B32_e32), ScratchVGPR)
          .addImm(0)
          .addReg(ScratchVGPR, RegState::Implicit);
  InitScratch->tieOperands(0, InitScratch->getNumOperands() - 1);

  LLVMContext &Ctx = MF->getFunction().getContext();
  Type *PtrTy = PointerType::get(Ctx, AMDGPUAS::LOCAL_ADDRESS);
  MachineMemOperand *MMO = MF->getMachineMemOperand(
      MachinePointerInfo(ConstantPointerNull::get(PtrTy), 0),
      MachineMemOperand::MOLoad | MachineMemOperand::MOStore, 4, Align(4),
      MMOMetadata(), SyncScope::SingleThread, AtomicOrdering::Monotonic);
  BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::DS_OR_B32_gfx9))
      .addReg(ScratchVGPR)
      .addReg(ScratchVGPR)
      .addImm(0)
      .addImm(0)
      .addMemOperand(MMO);

  BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), AMDGPU::EXEC_LO)
      .addReg(SavedExec);
  finalizeBundle(*OrB, InitExec.getIterator(), MI.getIterator());

  MachineInstr &Wait =
      *BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::S_WAIT_DSCNT)).addImm(0);
  MachineBasicBlock *After = OrB->splitAt(Wait, true, LIS);
  updateMDT(OrB, After, MDT);

  LIS->InsertMachineInstrRangeInMaps(getBundleStart(InitExec.getIterator()),
                                     OrB->end());
  LIS->createAndComputeVirtRegInterval(SavedExec);
  LIS->removeAllRegUnitsForPhysReg(AMDGPU::EXEC);

  return true;
}

void AMDGPUPreRAHazardRecognizer::createScratchVGPR(MachineFunction &MF) {
  ScratchVGPR = MRI->createVirtualRegister(&AMDGPU::VGPR_32RegClass);
  MF.getInfo<SIMachineFunctionInfo>()->setFlag(
      ScratchVGPR, AMDGPU::VirtRegFlag::LDS_FLUSH_SCRATCH);
  MF.getProperties().resetIsSSA();
  MF.getProperties().resetNoVRegs();

  MachineBasicBlock &Entry = MF.front();
  MachineBasicBlock::iterator InsertPt = Entry.getFirstNonPHI();
  // Give the WWM preallocator an entry def to reserve before per-lane VGPR
  // allocation. Each flush initializes the scratch VGPR under its own EXEC.
  MachineInstr &ScratchDef = *BuildMI(
      Entry, InsertPt, {}, TII->get(TargetOpcode::IMPLICIT_DEF), ScratchVGPR);
  LIS->InsertMachineInstrInMaps(ScratchDef);
}

bool AMDGPUPreRAHazardRecognizer::mayLeavePendingLDSStore(
    const MachineInstr &MI) const {
  // Anything the analysis can't see through counts as an LDS store,
  // including synchronous LDS DMA. The async accesses this pass handles
  // are the exception, and the caller checks for them first.
  if (MI.isCall() || MI.isInlineAsm() || MI.isBundle())
    return true;
  if (SIInstrInfo::isLDSDMA(MI))
    return true;
  if (MI.mayStore() &&
      (SIInstrInfo::isDS(MI) ||
       (SIInstrInfo::isFLAT(MI) && TII->mayAccessLDSThroughFlat(MI, TgSplit))))
    return true;

  // Synchronization sets the state rather than clearing it: a barrier
  // isn't a flush, and it's where another wave's stores become this
  // wave's problem. Fences, atomics, monitor loads and volatile or
  // ordered accesses get the same treatment.
  // isBarrier doesn't list every barrier encoding, and polling a
  // barrier's state is synchronization just as waiting on it is.
  switch (MI.getOpcode()) {
  case AMDGPU::S_GET_BARRIER_STATE_IMM:
  case AMDGPU::S_GET_BARRIER_STATE_M0:
  case AMDGPU::S_BARRIER_JOIN_M0:
  case AMDGPU::S_WAKEUP_BARRIER_IMM:
  case AMDGPU::S_WAKEUP_BARRIER_M0:
  case AMDGPU::S_MONITOR_SLEEP:
  case AMDGPU::ATOMIC_FENCE:
    return true;
  default:
    break;
  }
  // The cluster barrier's state arrives through a sendmsg, not
  // s_get_barrier_state.
  if ((MI.getOpcode() == AMDGPU::S_SENDMSG_RTN_B32 ||
       MI.getOpcode() == AMDGPU::S_SENDMSG_RTN_B64) &&
      (MI.getOperand(1).getImm() & AMDGPU::SendMsg::ID_MASK_GFX11Plus_) ==
          AMDGPU::SendMsg::ID_RTN_GET_CLUSTER_BARRIER_STATE)
    return true;
  if (TII->isBarrier(MI.getOpcode()) || SIInstrInfo::isAtomic(MI) ||
      SIInstrInfo::isLoadMonitor(MI.getOpcode()))
    return true;
  return any_of(MI.memoperands(), [](const MachineMemOperand *MMO) {
    return MMO->isVolatile() ||
           MMO->getSuccessOrdering() != AtomicOrdering::NotAtomic;
  });
}

SmallPtrSet<MachineInstr *, 16>
AMDGPUPreRAHazardRecognizer::findAsyncLDSAccessesNeedingFlush(
    MachineFunction &MF) const {
  // Forward may-analysis: the state is "a store, or synchronization
  // that could publish another wave's store, may have happened since
  // the last flush". An async access clears it, because this pass
  // flushes in front of it exactly when the state is set. Merging is
  // a plain or, and loops fall out of the fixpoint.
  //
  // Every function starts dirty, kernels included.
  //
  // TODO: Scheduling after this pass can still move an LDS store that
  // alias analysis calls disjoint in front of an async access this
  // analysis found clean. The erratum has no aliasing exception, and
  // per-thread disjointness isn't wave-level disjointness, so the
  // scheduler needs a dependency between LDS stores and async LDS
  // accesses before the flushes this pass skips are all safe to skip.
  DenseMap<MachineBasicBlock *, bool> PendingAtEntry;
  SmallVector<MachineBasicBlock *, 16> Worklist;
  MachineBasicBlock &Entry = MF.front();
  PendingAtEntry[&Entry] = true;
  Worklist.push_back(&Entry);

  auto Transfer = [&](MachineBasicBlock &MBB, bool Pending,
                      SmallPtrSet<MachineInstr *, 16> *Flushes) {
    for (MachineInstr &MI : MBB) {
      if (isAsyncLDSLoadStore(MI)) {
        if (Pending && Flushes)
          Flushes->insert(&MI);
        Pending = false;
      } else if (mayLeavePendingLDSStore(MI)) {
        Pending = true;
      }
    }
    return Pending;
  };

  DenseMap<MachineBasicBlock *, bool> PendingAtExit;
  while (!Worklist.empty()) {
    MachineBasicBlock *MBB = Worklist.pop_back_val();
    bool Pending = Transfer(*MBB, PendingAtEntry[MBB], nullptr);
    auto [It, Inserted] = PendingAtExit.try_emplace(MBB, Pending);
    if (!Inserted && It->second == Pending)
      continue;
    It->second = Pending;
    for (MachineBasicBlock *Succ : MBB->successors()) {
      auto [SIt, SInserted] = PendingAtEntry.try_emplace(Succ, Pending);
      if (SInserted || (Pending && !SIt->second)) {
        SIt->second = SIt->second || Pending;
        Worklist.push_back(Succ);
      }
    }
  }

  SmallPtrSet<MachineInstr *, 16> Flushes;
  for (auto &[MBB, Pending] : PendingAtEntry)
    Transfer(*MBB, Pending, &Flushes);
  return Flushes;
}

bool AMDGPUPreRAHazardRecognizer::run(MachineFunction &MF,
                                      LiveIntervals &Intervals) {
  ST = &MF.getSubtarget<GCNSubtarget>();

  // At the moment below w/a is the only one handled by the pass.
  if (!ST->hasNeedsLDSFlushForAsyncLDSAccess())
    return false;

  MRI = &MF.getRegInfo();
  TII = ST->getInstrInfo();
  TgSplit =
      ST->hasTgSplitSupport() && AMDGPU::isTgSplitEnabled(MF.getFunction());
  LIS = &Intervals;
  MDT = &Intervals.getDomTree();

  // Decide every flush before inserting any of them, since insertion
  // splits blocks and the flush itself contains a DS atomic.
  SmallPtrSet<MachineInstr *, 16> NeedsFlush =
      findAsyncLDSAccessesNeedingFlush(MF);
  if (NeedsFlush.empty())
    return false;
  bool Changed = false;

  for (MachineFunction::iterator BI = MF.begin(), BE = MF.end(); BI != BE;
       ++BI) {
    MachineBasicBlock *MBB = &*BI;
    if (!MDT->isReachableFromEntry(MBB))
      continue;
    for (MachineBasicBlock::iterator I = MBB->begin(), E = MBB->end(); I != E;
         ++I) {
      if (NeedsFlush.contains(&*I) && handleAsyncLDSLoadStore(*I)) {
        Changed = true;
        // We have split the current block, I points to the old instruction in
        // the new block. Fix the iterators.
        MBB = I->getParent();
        E = MBB->end();
        BI = MBB->getIterator();
        continue;
      }
    }
  }

  if (ScratchVGPR)
    LIS->createAndComputeVirtRegInterval(ScratchVGPR).markNotSpillable();

  return Changed;
}

bool AMDGPUPreRAHazardRecognizerLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  return AMDGPUPreRAHazardRecognizer().run(
      MF, getAnalysis<LiveIntervalsWrapperPass>().getLIS());
}

PreservedAnalyses
AMDGPUPreRAHazardRecognizerPass::run(MachineFunction &MF,
                                     MachineFunctionAnalysisManager &MFAM) {
  if (!AMDGPUPreRAHazardRecognizer().run(
          MF, MFAM.getResult<LiveIntervalsAnalysis>(MF)))
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserve<MachineRegisterClassAnalysis>();
  PA.preserve<MachineDominatorTreeAnalysis>();
  PA.preserve<SlotIndexesAnalysis>();
  PA.preserve<LiveIntervalsAnalysis>();
  return PA;
}
