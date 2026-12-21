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

  void createScratchVGPR(MachineFunction &MF);
  bool handleAsyncLDSLoadStore(MachineInstr &MI, Register &SavedExec);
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

bool AMDGPUPreRAHazardRecognizer::handleAsyncLDSLoadStore(MachineInstr &MI,
                                                          Register &SavedExec) {
  if (!ST->hasNeedsLDSFlushForAsyncLDSAccess() || !isAsyncLDSLoadStore(MI))
    return false;

  assert(ST->isWave32());

  MachineBasicBlock *MBB = MI.getParent();
  MachineBasicBlock *OrB = MBB;
  MachineFunction *MF = MBB->getParent();
  if (!SavedExec) {
    SavedExec = MRI->createVirtualRegister(&AMDGPU::SReg_32RegClass);
    MachineInstr &SaveExecInst =
        *BuildMI(*MBB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), SavedExec)
             .addReg(AMDGPU::EXEC_LO);
    OrB = MBB->splitAt(SaveExecInst, true, LIS);
    updateMDT(MBB, OrB, MDT);
    LIS->InsertMachineInstrInMaps(SaveExecInst);
  } else
    LIS->removeInterval(SavedExec);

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
  // The erratum needs the flush between a ds_store or flat_store to
  // LDS and an async access to LDS. Anything the analysis can't see
  // through counts as such a store, including synchronous LDS DMA:
  // only the async and tensor accesses this pass handles are known not
  // to leave a pending store behind, since each of them is preceded
  // by a flush whenever one could be pending.
  if (MI.isCall() || MI.isInlineAsm() || MI.isBundle())
    return true;
  if (SIInstrInfo::isLDSDMA(MI))
    return true;
  if (MI.mayStore() && (SIInstrInfo::isDS(MI) ||
                        (SIInstrInfo::isFLAT(MI) &&
                         TII->mayAccessLDSThroughFlat(MI, /*TgSplit=*/false))))
    return true;

  // A barrier doesn't clear the state, it sets it. The reported
  // failure is a tensor store copying stale LDS after ds_store,
  // s_wait_dscnt 0 and a barrier, so the barrier plainly isn't a
  // flush. Worse, it's where another wave's stores become this
  // wave's problem: waves that stored before the barrier may not
  // have executed any flush this wave can rely on, and this
  // function-local analysis can't tell which wave it is. The same
  // goes for the other ways waves synchronize without a barrier, so
  // fences, atomics, monitor loads and volatile accesses all set
  // the state too. A flag poll between two copy runs therefore
  // keeps its flush.
  if (TII->isBarrier(MI.getOpcode()) ||
      MI.getOpcode() == AMDGPU::ATOMIC_FENCE || SIInstrInfo::isAtomic(MI) ||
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
  // Forward may-analysis over the whole function. The state is "an
  // LDS store, or a synchronization point that could publish another
  // wave's store, may have happened since the last flush". An async
  // access clears the state, because this pass puts a flush in front
  // of it exactly when the state is set, so a run of copies with no
  // LDS store among them flushes at most once.
  //
  // Merging is a plain or, which is what makes conditional producers
  // work: if a store sits on a wave-id branch, the state is still set
  // at the join, and a flush inside a branch doesn't clear the paths
  // that skipped it. Loops fall out of the fixpoint, so a store at
  // the bottom of a loop forces the flush at the top on the next
  // iteration.
  //
  // Entry state depends on who can have run before. A kernel starts
  // with a workgroup's LDS untouched, but a device function can be
  // called right after its caller stored to LDS, and shader stages
  // aren't obviously clean either, so only kernels start clear.
  //
  // Scheduling after this pass doesn't invalidate the result. Block
  // boundaries aren't crossed, calls, asm, barriers and ordered
  // accesses keep their order, and an LDS store can only move across
  // an async access when alias analysis proves the two touch
  // disjoint LDS, which is a store the access can't observe. Tensor
  // transfers carry no memory operands here, so nothing reorders
  // across them at all.
  DenseMap<MachineBasicBlock *, bool> PendingAtEntry;
  SmallVector<MachineBasicBlock *, 16> Worklist;
  MachineBasicBlock &Entry = MF.front();
  PendingAtEntry[&Entry] = !AMDGPU::isKernel(MF.getFunction());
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
    Register SavedExec;
    for (MachineBasicBlock::iterator I = MBB->begin(), E = MBB->end(); I != E;
         ++I) {
      if (NeedsFlush.contains(&*I) && handleAsyncLDSLoadStore(*I, SavedExec)) {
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
