//===- GCNIterativeScheduler.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the class GCNIterativeScheduler.
///
//===----------------------------------------------------------------------===//

#include "GCNIterativeScheduler.h"
#include "AMDGPUIGroupLP.h"
#include "GCNSchedStrategy.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/CodeGen/RegisterPressure.h"

using namespace llvm;

#define DEBUG_TYPE "machine-scheduler"

namespace llvm {

std::vector<const SUnit *> makeMinRegSchedule(ArrayRef<const SUnit *> TopRoots,
                                              const ScheduleDAG &DAG);

std::vector<const SUnit *> makeGCNILPScheduler(ArrayRef<const SUnit *> BotRoots,
                                               const ScheduleDAG &DAG);
} // namespace llvm

// shim accessors for different order containers
static inline MachineInstr *getMachineInstr(MachineInstr *MI) {
  return MI;
}
static inline MachineInstr *getMachineInstr(const SUnit *SU) {
  return SU->getInstr();
}
static inline MachineInstr *getMachineInstr(const SUnit &SU) {
  return SU.getInstr();
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
LLVM_DUMP_METHOD
static void printRegion(raw_ostream &OS,
                        MachineBasicBlock::iterator Begin,
                        MachineBasicBlock::iterator End,
                        const LiveIntervals *LIS,
                        unsigned MaxInstNum =
                          std::numeric_limits<unsigned>::max()) {
  auto *BB = Begin->getParent();
  OS << BB->getParent()->getName() << ":" << printMBBReference(*BB) << ' '
     << BB->getName() << ":\n";
  auto I = Begin;
  MaxInstNum = std::max(MaxInstNum, 1u);
  for (; I != End && MaxInstNum; ++I, --MaxInstNum) {
    if (!I->isDebugOrPseudoInstr() && LIS)
      OS << LIS->getInstructionIndex(*I);
    OS << '\t' << *I;
  }
  if (I != End) {
    OS << "\t...\n";
    I = std::prev(End);
    if (!I->isDebugOrPseudoInstr() && LIS)
      OS << LIS->getInstructionIndex(*I);
    OS << '\t' << *I;
  }
  if (End != BB->end()) { // print boundary inst if present
    OS << "----\n";
    if (LIS && !End->isDebugOrPseudoInstr())
      OS << LIS->getInstructionIndex(*End) << '\t';
    OS << *End;
  }
}

LLVM_DUMP_METHOD
static void printLivenessInfo(raw_ostream &OS,
                              MachineBasicBlock::iterator Begin,
                              MachineBasicBlock::iterator End,
                              const LiveIntervals *LIS) {
  auto *const BB = Begin->getParent();
  const auto &MRI = BB->getParent()->getRegInfo();

  const GCNRPTracker::LiveRegSet LiveIns =
      getLiveRegsBefore(*skipDebugInstructionsForward(Begin, BB->end()), *LIS);
  OS << "LIn RP: " << print(getRegPressure(MRI, LiveIns));

  MachineBasicBlock::iterator BottomMI =
      End == BB->end() ? std::prev(End) : End;
  BottomMI = skipDebugInstructionsBackward(BottomMI, Begin);
  const auto LiveOuts = getLiveRegsAfter(*BottomMI, *LIS);
  OS << "LOt RP: " << print(getRegPressure(MRI, LiveOuts));
}

LLVM_DUMP_METHOD
void GCNIterativeScheduler::printRegions(raw_ostream &OS) const {
  const auto &ST = MF.getSubtarget<GCNSubtarget>();
  for (auto *const R : Regions) {
    OS << "Region to schedule ";
    printRegion(OS, R->Begin, R->End, LIS, 1);
    printLivenessInfo(OS, R->Begin, R->End, LIS);
    OS << "Max RP: " << print(getMaxPressure(*R).Pressure, &ST);
  }
}

LLVM_DUMP_METHOD
void GCNIterativeScheduler::printSchedResult(raw_ostream &OS, const Region *R,
                                             const RegionPressure &RP) const {
  OS << "\nAfter scheduling ";
  printRegion(OS, R->Begin, R->End, LIS);
  printSchedRP(OS, getMaxPressure(*R).Pressure, RP.Pressure);
  OS << '\n';
}

LLVM_DUMP_METHOD
void GCNIterativeScheduler::printSchedRP(raw_ostream &OS,
                                         const GCNRegPressure &Before,
                                         const GCNRegPressure &After) const {
  const auto &ST = MF.getSubtarget<GCNSubtarget>();
  OS << "RP before: " << print(Before, &ST)
     << "RP after:  " << print(After, &ST);
}
#endif

void GCNIterativeScheduler::swapIGLPMutations(const Region &R, bool IsReentry) {
  bool HasIGLPInstrs = false;
  const SIInstrInfo *SII = static_cast<const SIInstrInfo *>(TII);
  for (MachineBasicBlock::iterator I = R.Begin; I != R.End; I++) {
    if (SII->isIGLPMutationOnly(I->getOpcode())) {
      HasIGLPInstrs = true;
      break;
    }
  }

  // An IGLP region gets that mutation alone, but only for its own DAG.
  // Restoring the original list first keeps load and store clustering for
  // every other region, including ones a later pass revisits after an
  // earlier pass reached an IGLP region.
  if (IGLPMutationsSwapped) {
    Mutations.clear();
    Mutations.swap(SavedMutations);
    IGLPMutationsSwapped = false;
  }
  if (HasIGLPInstrs) {
    SavedMutations.swap(Mutations);
    IGLPMutationsSwapped = true;
    auto SchedPhase = IsReentry ? AMDGPU::SchedulingPhase::PreRAReentry
                                : AMDGPU::SchedulingPhase::Initial;

    addMutation(createIGroupLPDAGMutation(SchedPhase));
  }
}

// DAG builder helper
class GCNIterativeScheduler::BuildDAG {
  GCNIterativeScheduler &Sch;
  SmallVector<SUnit *, 8> TopRoots;

  SmallVector<SUnit*, 8> BotRoots;
public:
  BuildDAG(const Region &R, GCNIterativeScheduler &_Sch, bool IsReentry = false)
      : Sch(_Sch) {
    auto *BB = R.Begin->getParent();
    Sch.BaseClass::startBlock(BB);
    Sch.BaseClass::enterRegion(BB, R.Begin, R.End, R.NumRegionInstrs);
    Sch.swapIGLPMutations(R, IsReentry);
    Sch.buildSchedGraph(Sch.AA, nullptr, nullptr, nullptr,
                        /*TrackLaneMask*/true);
    Sch.postProcessDAG();
    Sch.Topo.InitDAGTopologicalSorting();
    Sch.findRootsAndBiasEdges(TopRoots, BotRoots);
  }

  ~BuildDAG() {
    Sch.BaseClass::exitRegion();
    Sch.BaseClass::finishBlock();
  }

  ArrayRef<const SUnit *> getTopRoots() const {
    return TopRoots;
  }
  ArrayRef<SUnit*> getBottomRoots() const {
    return BotRoots;
  }
};

class GCNIterativeScheduler::OverrideLegacyStrategy {
  GCNIterativeScheduler &Sch;
  Region &Rgn;
  std::unique_ptr<MachineSchedStrategy> SaveSchedImpl;
  RegionPressure SaveMaxRP;

public:
  OverrideLegacyStrategy(Region &R, MachineSchedStrategy &OverrideStrategy,
                         GCNIterativeScheduler &_Sch)
      : Sch(_Sch), Rgn(R), SaveSchedImpl(std::move(_Sch.SchedImpl)),
        SaveMaxRP(_Sch.getMaxPressure(R)) {
    Sch.SchedImpl.reset(&OverrideStrategy);
    auto *BB = R.Begin->getParent();
    Sch.BaseClass::startBlock(BB);
    Sch.BaseClass::enterRegion(BB, R.Begin, R.End, R.NumRegionInstrs);
  }

  ~OverrideLegacyStrategy() {
    Sch.BaseClass::exitRegion();
    Sch.BaseClass::finishBlock();
    Sch.SchedImpl.release();
    Sch.SchedImpl = std::move(SaveSchedImpl);
  }

  void schedule() {
    assert(Sch.RegionBegin == Rgn.Begin && Sch.RegionEnd == Rgn.End);
    LLVM_DEBUG(dbgs() << "\nScheduling ";
               printRegion(dbgs(), Rgn.Begin, Rgn.End, Sch.LIS, 2));
    Sch.BaseClass::schedule();

    // Unfortunately placeDebugValues incorrectly modifies RegionEnd, restore
    Sch.RegionEnd = Rgn.End;
    //assert(Rgn.End == Sch.RegionEnd);
    Rgn.Begin = Sch.RegionBegin;
    // The caller measures the new schedule and records its pressure, so the
    // region's entry keeps describing the order it actually has.
  }

  void restoreOrder() {
    assert(Sch.RegionBegin == Rgn.Begin && Sch.RegionEnd == Rgn.End);
    // DAG SUnits are stored using original region's order
    // so just use SUnits as the restoring schedule
    Sch.scheduleRegion(Rgn, Sch.SUnits, SaveMaxRP);
  }
};

namespace {

// just a stub to make base class happy
class SchedStrategyStub : public MachineSchedStrategy {
public:
  bool shouldTrackPressure() const override { return false; }
  bool shouldTrackLaneMasks() const override { return false; }
  void initialize(ScheduleDAGMI *DAG) override {}
  SUnit *pickNode(bool &IsTopNode) override { return nullptr; }
  void schedNode(SUnit *SU, bool IsTopNode) override {}
  void releaseTopNode(SUnit *SU) override {}
  void releaseBottomNode(SUnit *SU) override {}
};

} // end anonymous namespace

GCNIterativeScheduler::GCNIterativeScheduler(MachineSchedContext *C,
                                             StrategyKind S)
    : BaseClass(C, std::make_unique<SchedStrategyStub>()), Context(C),
      Strategy(S), FunctionPressure(MF) {}

void GCNIterativeScheduler::trackPeaks(
    GCNUpwardRPTracker &Tracker, RegionPressure::PointPeaks &Peaks) const {
  unsigned MaxArchVGPRs, MaxAGPRs;
  std::tie(MaxArchVGPRs, MaxAGPRs) = FunctionPressure.getMaxVectorRegs();
  bool BankAVGPRs = FunctionPressure.shouldBankAVGPRs();
  auto Update = [&Peaks, MaxArchVGPRs, MaxAGPRs,
                 BankAVGPRs](const GCNRegPressure &RP) {
    // Banked, but not fitted or clamped: a rigid peak past its bank has to
    // stay visible to the excess test.
    auto [Arch, AGPR] = BankAVGPRs
                            ? RP.getBankedVGPRNum(MaxArchVGPRs, MaxAGPRs)
                            : std::pair(RP.getArchVGPRNum(), RP.getAGPRNum());
    Peaks.SGPRs = std::max(Peaks.SGPRs, RP.getSGPRNum());
    Peaks.ArchVGPRs = std::max(Peaks.ArchVGPRs, Arch);
    Peaks.AGPRs = std::max(Peaks.AGPRs, AGPR);
  };
  // reset() doesn't pass the live-out pressure to the callback.
  Update(Tracker.getPressure());
  Tracker.setPressureCallback(Update);
}

// returns max pressure for a region
GCNIterativeScheduler::RegionPressure GCNIterativeScheduler::getRegionPressure(
    MachineBasicBlock::iterator Begin, MachineBasicBlock::iterator End,
    const GCNRPTracker::LiveRegSet &LiveOuts) const {
  // For the purpose of pressure tracking bottom inst of the region should
  // be also processed. End is either BB end, BB terminator inst or sched
  // boundary inst.
  MachineBasicBlock::iterator BBEnd = Begin->getParent()->end();
  MachineBasicBlock::iterator BottomMI = End == BBEnd ? std::prev(End) : End;

  GCNUpwardRPTracker RPTracker(*LIS);
  RegionPressure::PointPeaks Peaks;
  RPTracker.reset(MRI, LiveOuts);
  trackPeaks(RPTracker, Peaks);
  for (MachineBasicBlock::iterator I = BottomMI; I != Begin; --I)
    RPTracker.recede(*I);

  RPTracker.recede(*Begin);

#ifdef EXPENSIVE_CHECKS
  // isValid() scans every virtual register in the function, and this now
  // runs for every region rather than only the ones large enough to schedule.
  assert(RPTracker.isValid() || (dbgs() << "Tracked region ",
                                 printRegion(dbgs(), Begin, End, LIS), false));
#endif
  return {RPTracker.getMaxPressureAndReset(), Peaks};
}

void GCNIterativeScheduler::computeRegionPressures() {
  // PHIs, calls, and consecutive boundaries can belong to no scheduling
  // region, but everything live there still needs ranges. Add each
  // uncovered range as an entry nobody schedules.
  DenseSet<const MachineInstr *> Covered;
  for (const auto &[Begin, End] : RegionBounds) {
    MachineBasicBlock::iterator BBEnd = Begin->getParent()->end();
    MachineBasicBlock::iterator BottomMI = End == BBEnd ? std::prev(End) : End;
    for (MachineBasicBlock::iterator I = Begin;; ++I) {
      Covered.insert(&*I);
      if (I == BottomMI)
        break;
    }
  }
  for (MachineBasicBlock &MBB : MF) {
    if (!VisitedBlocks.count(&MBB))
      continue;
    MachineBasicBlock::iterator I = MBB.begin();
    while (I != MBB.end()) {
      if (Covered.count(&*I)) {
        ++I;
        continue;
      }
      MachineBasicBlock::iterator Begin = I, Last = I;
      bool HasNonDebug = false;
      while (I != MBB.end() && !Covered.count(&*I)) {
        HasNonDebug |= !I->isDebugOrPseudoInstr();
        Last = I;
        ++I;
      }
      if (HasNonDebug)
        RegionBounds.emplace_back(Begin, Last);
    }
  }

  df_iterator_default_set<MachineBasicBlock *> Reachable;
  if (!MF.empty())
    for (MachineBasicBlock *MBB : depth_first_ext(&MF, Reachable))
      (void)MBB;
  ReachableRegions.resize(RegionBounds.size());
  for (unsigned I = 0, E = RegionBounds.size(); I != E; ++I)
    if (Reachable.count(RegionBounds[I].first->getParent()))
      ReachableRegions.set(I);

  std::vector<MachineInstr *> BottomMIs;
  BottomMIs.reserve(RegionBounds.size());
  for (const auto &[Begin, End] : RegionBounds) {
    MachineBasicBlock::iterator BBEnd = Begin->getParent()->end();
    MachineBasicBlock::iterator BottomMI = End == BBEnd ? std::prev(End) : End;
    BottomMI = skipDebugInstructionsBackward(BottomMI, Begin);
    BottomMIs.push_back(&*BottomMI);
  }

  if (RegionBounds.empty())
    return;
  DenseMap<MachineInstr *, GCNRPTracker::LiveRegSet> LiveRegMap =
      getLiveRegMap(BottomMIs, /*After=*/true, *LIS);
  RegionPressures.reserve(RegionBounds.size());
  RegionLiveOuts.reserve(RegionBounds.size());
  for (unsigned I = 0, E = RegionBounds.size(); I != E; ++I) {
    // A region with nothing live after it has no entry in the map.
    RegionLiveOuts.push_back(LiveRegMap.lookup(BottomMIs[I]));
    RegionPressures.push_back(getRegionPressure(
        RegionBounds[I].first, RegionBounds[I].second, RegionLiveOuts[I]));
  }
  RegionBounds.clear();
}

// returns max pressure for a tentative schedule
template <typename Range>
GCNIterativeScheduler::RegionPressure
GCNIterativeScheduler::getSchedulePressure(const Region &R,
                                           Range &&Schedule) const {
  MachineBasicBlock::iterator BBEnd = R.Begin->getParent()->end();
  GCNUpwardRPTracker RPTracker(*LIS);
  RegionPressure::PointPeaks Peaks;
  RPTracker.reset(MRI, RegionLiveOuts[R.PressureIdx]);
  trackPeaks(RPTracker, Peaks);
  if (R.End != BBEnd)
    // R.End points to the boundary instruction but the
    // schedule doesn't include it
    RPTracker.recede(*R.End);
  for (auto I = Schedule.end(), B = Schedule.begin(); I != B;) {
    RPTracker.recede(*getMachineInstr(*--I));
  }
  return {RPTracker.getMaxPressureAndReset(), Peaks};
}

void GCNIterativeScheduler::enterRegion(MachineBasicBlock *BB, // overridden
                                        MachineBasicBlock::iterator Begin,
                                        MachineBasicBlock::iterator End,
                                        unsigned NumRegionInstrs) {
  BaseClass::enterRegion(BB, Begin, End, NumRegionInstrs);
  // Even a region too small to schedule gets a pressure, because the
  // registers live across it need ranges.
  unsigned PressureIdx = RegionBounds.size();
  RegionBounds.emplace_back(Begin, End);
  if (NumRegionInstrs > 2) {
    Regions.push_back(new (Alloc.Allocate()) Region{Begin, End, NumRegionInstrs,
                                                    PressureIdx, nullptr});
  }
}

void GCNIterativeScheduler::startBlock(MachineBasicBlock *BB) {
  VisitedBlocks.insert(BB);
  BaseClass::startBlock(BB);
}

void GCNIterativeScheduler::schedule() { // overridden
  // do nothing: finalizeSchedule() does the work once all regions are known.
  LLVM_DEBUG(printLivenessInfo(dbgs(), RegionBegin, RegionEnd, LIS);
             dbgs() << '\n';);
}

void GCNIterativeScheduler::finalizeSchedule() { // overridden
  computeRegionPressures();
  if (RegionPressures.empty())
    return;
  if (!Regions.empty()) {
    switch (Strategy) {
    case SCHEDULE_MINREGONLY:
      scheduleMinReg();
      break;
    case SCHEDULE_MINREGFORCED:
      scheduleMinReg(true);
      break;
    case SCHEDULE_LEGACYMAXOCCUPANCY:
      scheduleLegacyMaxOccupancy();
      break;
    case SCHEDULE_ILP:
      scheduleILP();
      break;
    }
  }
  // Record occupancy here for every mode, from the schedules the regions
  // ended up with. The modes only choose schedules, and minimum-register
  // scheduling computes no occupancy of its own.
  SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();
  MFI->limitOccupancy(FunctionPressure.getOccupancy(
      getReachableFunctionPressure(RegionPressures), MFI->getOccupancy()));
}

GCNFunctionPressure::Ranges GCNIterativeScheduler::getReachableFunctionPressure(
    ArrayRef<RegionPressure> Pressures, bool ClampToAllocatable) const {
  SmallVector<GCNRegPressure> Reachable;
  Reachable.reserve(Pressures.size());
  for (unsigned I : ReachableRegions.set_bits())
    Reachable.push_back(Pressures[I].Pressure);
  return FunctionPressure.getRanges(Reachable, ClampToAllocatable);
}

unsigned
GCNIterativeScheduler::getPressureOccupancy(ArrayRef<RegionPressure> Pressures,
                                            unsigned MaxOccupancy) const {
  return FunctionPressure.getOccupancy(
      getReachableFunctionPressure(Pressures, /*ClampToAllocatable=*/false),
      MaxOccupancy);
}

GCNFunctionPressure::Ranges
GCNIterativeScheduler::getPressureWith(std::vector<RegionPressure> &Pressures,
                                       const Region &R,
                                       const RegionPressure &RP) const {
  RegionPressure &Entry = Pressures[R.PressureIdx];
  RegionPressure Saved = Entry;
  Entry = RP;
  GCNFunctionPressure::Ranges Pressure =
      getReachableFunctionPressure(Pressures, /*ClampToAllocatable=*/false);
  Entry = Saved;
  return Pressure;
}

bool GCNIterativeScheduler::hasNoMoreRegionExcess(
    ArrayRef<RegionPressure> Pressures, const Region &R,
    const RegionPressure &Candidate) const {
  // The fold moves a rigid peak that doesn't fit its bank to the other
  // bank, but another block may leave no unused range there, and then the
  // overflow goes to memory. So a schedule can't push any kind further
  // past its allocatable count, at any point, than the order it replaces.
  // Whole-wave lanes stay reserved everywhere, including for unreachable
  // code the allocator still allocates, so both sides charge every lane.
  const RegionPressure &Baseline = Pressures[R.PressureIdx];
  unsigned BaselineSGPRs = 0, CandidateSGPRs = 0;
  for (unsigned I = 0, E = Pressures.size(); I != E; ++I) {
    BaselineSGPRs = std::max(BaselineSGPRs, Pressures[I].Peaks.SGPRs);
    CandidateSGPRs =
        std::max(CandidateSGPRs, I == R.PressureIdx ? Candidate.Peaks.SGPRs
                                                    : Pressures[I].Peaks.SGPRs);
  }
  auto [MaxArchVGPRs, MaxAGPRs] = FunctionPressure.getMaxVectorRegs();
  unsigned MaxSGPRs = FunctionPressure.getMaxSGPRs();
  auto Over = [](unsigned N, unsigned Limit) {
    return N > Limit ? N - Limit : 0;
  };
  unsigned BaselineLanes = FunctionPressure.getSGPRSpillLanes(BaselineSGPRs);
  unsigned CandidateLanes =
      CandidateSGPRs == BaselineSGPRs
          ? BaselineLanes
          : FunctionPressure.getSGPRSpillLanes(CandidateSGPRs);
  return Over(Candidate.Peaks.SGPRs, MaxSGPRs) <=
             Over(Baseline.Peaks.SGPRs, MaxSGPRs) &&
         Over(Candidate.Peaks.ArchVGPRs + CandidateLanes, MaxArchVGPRs) <=
             Over(Baseline.Peaks.ArchVGPRs + BaselineLanes, MaxArchVGPRs) &&
         Over(Candidate.Peaks.AGPRs, MaxAGPRs) <=
             Over(Baseline.Peaks.AGPRs, MaxAGPRs);
}

bool GCNIterativeScheduler::hasNoMoreExcess(
    const GCNFunctionPressure::Ranges &Candidate,
    const GCNFunctionPressure::Ranges &Baseline, unsigned TargetOcc) const {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIMachineFunctionInfo &MFI = *MF.getInfo<SIMachineFunctionInfo>();
  auto Excess = [](unsigned NumRegs, unsigned Budget) {
    return NumRegs > Budget ? NumRegs - Budget : 0;
  };

  // A target budget on its own isn't the spill limit. Separate bank peaks
  // can pull the target down until its SGPR budget sits well past
  // "amdgpu-num-sgpr", and a register-count attribute can do the same to
  // the vector budgets, so measure excess against whichever is smaller.
  // One wave stands in for a zero target, whose budgets don't exist.
  TargetOcc = std::max(TargetOcc, 1u);
  unsigned SGPRBudget = std::min(ST.getMaxNumSGPRs(MF, TargetOcc),
                                 FunctionPressure.getMaxSGPRs());
  if (Excess(Candidate.SGPRs, SGPRBudget) > Excess(Baseline.SGPRs, SGPRBudget))
    return false;

  unsigned VGPRBudget =
      ST.getMaxNumVGPRs(TargetOcc, MFI.getDynamicVGPRBlockSize());
  auto [MaxArchVGPRs, MaxAGPRs] = FunctionPressure.getMaxVectorRegs();
  if (ST.hasGFX90AInsts()) {
    VGPRBudget = std::min(VGPRBudget, MaxArchVGPRs + MaxAGPRs);
    return Excess(Candidate.getNumVGPRs(/*UnifiedVGPRFile=*/true),
                  VGPRBudget) <=
           Excess(Baseline.getNumVGPRs(/*UnifiedVGPRFile=*/true), VGPRBudget);
  }
  // Separate files can spill independently, and the larger bank would hide
  // new excess in the smaller one.
  unsigned ArchBudget = std::min(VGPRBudget, MaxArchVGPRs);
  unsigned AGPRBudget = std::min(VGPRBudget, MaxAGPRs);
  return Excess(Candidate.ArchVGPRs, ArchBudget) <=
             Excess(Baseline.ArchVGPRs, ArchBudget) &&
         Excess(Candidate.AGPRs, AGPRBudget) <=
             Excess(Baseline.AGPRs, AGPRBudget);
}

unsigned GCNIterativeScheduler::getClampedOccupancy(
    ArrayRef<RegionPressure> Pressures) const {
  return FunctionPressure.getOccupancy(getReachableFunctionPressure(Pressures),
                                       std::numeric_limits<unsigned>::max());
}

std::optional<GCNIterativeScheduler::TargetFit>
GCNIterativeScheduler::fitsTargetOccupancy(
    std::vector<RegionPressure> &Pressures, const Region &R,
    const RegionPressure &RP, unsigned TargetOcc,
    const GCNFunctionPressure::Ranges &Baseline,
    unsigned BaselineClampedOccupancy) const {
  if (!hasNoMoreRegionExcess(Pressures, R, RP))
    return std::nullopt;
  if (!ReachableRegions.test(R.PressureIdx)) {
    // Unreachable pressure isn't in the recorded fold, but register
    // allocation still allocates unreachable code alongside the rest.
    // Judging the region alone would let it spend ranges the reachable
    // banks already need, so fold every entry and don't let the whole
    // allocation spill further than the order it already has.
    auto FoldAll = [&]() {
      SmallVector<GCNRegPressure> All;
      All.reserve(Pressures.size());
      for (const RegionPressure &P : Pressures)
        All.push_back(P.Pressure);
      return FunctionPressure.getRanges(All, /*ClampToAllocatable=*/false);
    };
    GCNFunctionPressure::Ranges AllBaseline = FoldAll();
    RegionPressure Saved = Pressures[R.PressureIdx];
    Pressures[R.PressureIdx] = RP;
    GCNFunctionPressure::Ranges AllCandidate = FoldAll();
    Pressures[R.PressureIdx] = Saved;
    if (!hasNoMoreExcess(AllCandidate, AllBaseline, TargetOcc))
      return std::nullopt;
    return TargetFit{Baseline, BaselineClampedOccupancy};
  }
  unsigned ClampedOccupancy = BaselineClampedOccupancy;
  if (RP != Pressures[R.PressureIdx]) {
    // Pressure the allocator will spill in one file shouldn't create slack
    // in another. The unclamped target can sit well below the occupancy the
    // clamped ranges reach, so also require the candidate to keep that.
    RegionPressure Saved = Pressures[R.PressureIdx];
    Pressures[R.PressureIdx] = RP;
    ClampedOccupancy = getClampedOccupancy(Pressures);
    Pressures[R.PressureIdx] = Saved;
    if (ClampedOccupancy <
        std::min(BaselineClampedOccupancy,
                 MF.getInfo<SIMachineFunctionInfo>()->getMinAllowedOccupancy()))
      return std::nullopt;
  }
  GCNFunctionPressure::Ranges Candidate =
      RP == Pressures[R.PressureIdx] ? Baseline
                                     : getPressureWith(Pressures, R, RP);
  if (FunctionPressure.getOccupancy(Candidate, TargetOcc) < TargetOcc ||
      !hasNoMoreExcess(Candidate, Baseline, TargetOcc))
    return std::nullopt;
  return TargetFit{Candidate, ClampedOccupancy};
}

// Detach schedule from SUnits and interleave it with debug values.
// Returned schedule becomes independent of DAG state.
std::vector<MachineInstr*>
GCNIterativeScheduler::detachSchedule(ScheduleRef Schedule) const {
  std::vector<MachineInstr*> Res;
  Res.reserve(Schedule.size() * 2);

  if (FirstDbgValue)
    Res.push_back(FirstDbgValue);

  const auto DbgB = DbgValues.begin(), DbgE = DbgValues.end();
  for (const auto *SU : Schedule) {
    Res.push_back(SU->getInstr());
    const auto &D = std::find_if(DbgB, DbgE, [SU](decltype(*DbgB) &P) {
      return P.second == SU->getInstr();
    });
    if (D != DbgE)
      Res.push_back(D->first);
  }
  return Res;
}

void GCNIterativeScheduler::setBestSchedule(Region &R, ScheduleRef Schedule,
                                            const RegionPressure &MaxRP) {
  R.BestSchedule.reset(new TentativeSchedule{detachSchedule(Schedule), MaxRP});
}

void GCNIterativeScheduler::scheduleBest(Region &R) {
  assert(R.BestSchedule.get() && "No schedule specified");
  scheduleRegion(R, R.BestSchedule->Schedule, R.BestSchedule->MaxPressure);
  R.BestSchedule.reset();
}

void GCNIterativeScheduler::restoreRegionLivenessFlags(const Region &R) {
  for (MachineBasicBlock::iterator I = R.Begin; I != R.End; ++I) {
    if (!I->isDebugInstr())
      RegisterOperands::restoreLivenessFlags(*I, *TRI, MRI, *LIS);
  }
}

// minimal required region scheduler, works for ranges of SUnits*,
// SUnits or MachineIntrs*
template <typename Range>
void GCNIterativeScheduler::scheduleRegion(Region &R, Range &&Schedule,
                                           const RegionPressure &MaxRP) {
  assert(RegionBegin == R.Begin && RegionEnd == R.End);
  assert(LIS != nullptr);
#ifndef NDEBUG
  const auto SchedMaxRP = getSchedulePressure(R, Schedule);
#endif
  auto *BB = R.Begin->getParent();
  auto Top = R.Begin;
  for (const auto &I : Schedule) {
    auto MI = getMachineInstr(I);

    MachineBasicBlock::iterator MII = MI->getIterator();
    if (MII != Top) {
      bool NonDebugReordered =
          !MI->isDebugInstr() && skipDebugInstructionsForward(Top, MII) != MII;
      BB->splice(Top, BB, MII);
      if (NonDebugReordered)
        LIS->handleMove(*MI, true);
    }
    if (!MI->isDebugInstr())
      RegisterOperands::restoreLivenessFlags(*MI, *TRI, MRI, *LIS);
    Top = std::next(MII);
  }
  RegionBegin = getMachineInstr(Schedule.front());

  // Schedule consisting of MachineInstr* is considered 'detached'
  // and already interleaved with debug values
  if (!std::is_same_v<decltype(*Schedule.begin()), MachineInstr*>) {
    placeDebugValues();
    // Unfortunately placeDebugValues incorrectly modifies RegionEnd, restore
    // assert(R.End == RegionEnd);
    RegionEnd = R.End;
  }

  R.Begin = RegionBegin;
  getMaxPressure(R) = MaxRP;

#ifndef NDEBUG
  const auto RegionMaxRP = getRegionPressure(R);
  const auto &ST = MF.getSubtarget<GCNSubtarget>();
#endif
  assert((SchedMaxRP == RegionMaxRP && SchedMaxRP == MaxRP) ||
         (dbgs() << "Max RP mismatch!!!\n"
                    "RP for schedule (calculated): "
                 << print(SchedMaxRP.Pressure, &ST)
                 << "RP for schedule (reported): " << print(MaxRP.Pressure, &ST)
                 << "RP after scheduling: " << print(RegionMaxRP.Pressure, &ST),
          false));
}

// Sort recorded regions by pressure - highest at the front
void GCNIterativeScheduler::sortRegionsByPressure(unsigned TargetOcc) {
  llvm::sort(Regions, [this, TargetOcc](const Region *R1, const Region *R2) {
    return getMaxPressure(*R2).less(MF, getMaxPressure(*R1), TargetOcc);
  });
}

///////////////////////////////////////////////////////////////////////////////
// Legacy MaxOccupancy Strategy

// Tries to increase occupancy with minimum-register schedules, most
// demanding region first. A schedule it keeps becomes the BestSchedule and
// goes into PlannedPressures, a mix the function could actually have.
// Returns the occupancy that mix allows.
unsigned GCNIterativeScheduler::tryMaximizeOccupancy(
    unsigned TargetOcc, std::vector<RegionPressure> &PlannedPressures) {
  // TODO: assert Regions are sorted descending by pressure
  GCNFunctionPressure::Ranges PlannedPressure = getReachableFunctionPressure(
      PlannedPressures, /*ClampToAllocatable=*/false);
  const unsigned Occ =
      FunctionPressure.getOccupancy(PlannedPressure, TargetOcc);
  LLVM_DEBUG(dbgs() << "Trying to improve occupancy, target = " << TargetOcc
                    << ", current = " << Occ << '\n');

  unsigned NewOcc = Occ;
  for (auto *R : Regions) {
    // Always build the DAG to add mutations, even for a region we don't try:
    // the legacy passes that follow treat these regions as a reentry.
    BuildDAG DAG(*R, *this);

    if (NewOcc >= TargetOcc || PlannedPressures[R->PressureIdx].empty())
      continue;

    LLVM_DEBUG(printRegion(dbgs(), R->Begin, R->End, LIS, 3);
               printLivenessInfo(dbgs(), R->Begin, R->End, LIS));

    std::vector<const SUnit *> MinSchedule =
        makeMinRegSchedule(DAG.getTopRoots(), *this);
    RegionPressure MaxRP = getSchedulePressure(*R, MinSchedule);
    LLVM_DEBUG(dbgs() << "Occupancy improvement attempt:\n";
               printSchedRP(dbgs(), PlannedPressures[R->PressureIdx].Pressure,
                            MaxRP.Pressure));

    // Keep a schedule that gains a wave, or lowers this region without
    // costing one: two regions can hold the same peak, so neither reduction
    // shows up until both have happened. The fold also catches a bank trade
    // that helps the function while looking worse alone. This is greedy, so
    // a combination needing several such trades can still go unfound.
    if (MaxRP == PlannedPressures[R->PressureIdx])
      continue;
    GCNFunctionPressure::Ranges Candidate =
        getPressureWith(PlannedPressures, *R, MaxRP);
    unsigned CandidateOcc = FunctionPressure.getOccupancy(Candidate, TargetOcc);
    // less() judges the region alone and, at an occupancy tie, only the
    // file it calls important. An SGPR-only reduction can therefore look
    // like no improvement, so a candidate no worse at any peak also counts.
    const RegionPressure::PointPeaks &OldPeaks =
        PlannedPressures[R->PressureIdx].Peaks;
    bool LowersRegion =
        MaxRP.less(MF, PlannedPressures[R->PressureIdx], TargetOcc) ||
        (MaxRP.Peaks.SGPRs <= OldPeaks.SGPRs &&
         MaxRP.Peaks.ArchVGPRs <= OldPeaks.ArchVGPRs &&
         MaxRP.Peaks.AGPRs <= OldPeaks.AGPRs && !(MaxRP.Peaks == OldPeaks));
    // Hold a partial gain to the budgets of the waves it reaches, not the
    // target it didn't claim: trading VGPRs for SGPRs that still fit those
    // waves is the improvement this loop exists to find.
    if (!hasNoMoreRegionExcess(PlannedPressures, *R, MaxRP) ||
        !hasNoMoreExcess(Candidate, PlannedPressure,
                         std::max(CandidateOcc, NewOcc)) ||
        CandidateOcc < NewOcc || (CandidateOcc == NewOcc && !LowersRegion))
      continue;

    PlannedPressures[R->PressureIdx] = MaxRP;
    PlannedPressure = Candidate;
    NewOcc = CandidateOcc;
    setBestSchedule(*R, MinSchedule, MaxRP);
  }
  LLVM_DEBUG(dbgs() << "New occupancy = " << NewOcc
                    << ", prev occupancy = " << Occ << '\n');
  return NewOcc;
}

void GCNIterativeScheduler::scheduleLegacyMaxOccupancy() {
  SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();
  unsigned TgtOcc = MFI->getMinAllowedOccupancy();

  sortRegionsByPressure(TgtOcc);

  // Judge legacy schedules against the planned mix, not the regions as
  // they stand, because kept best schedules aren't installed yet. Otherwise
  // a later region's unremoved peak makes a good schedule look like a miss,
  // and an early one can spend slack a later best schedule needs.
  std::vector<RegionPressure> PlannedPressures = RegionPressures;
  unsigned Occ = getPressureOccupancy(PlannedPressures, TgtOcc);

  bool IsReentry = false;
  if (Occ < TgtOcc) {
    Occ = tryMaximizeOccupancy(TgtOcc, PlannedPressures);
    IsReentry = true;
  }

  // This is really weird but for some magic scheduling regions twice
  // gives performance improvement
  const int NumPasses = Occ < TgtOcc ? 2 : 1;

  TgtOcc = Occ;
  LLVM_DEBUG(dbgs() << "Scheduling using default scheduler, "
                       "target occupancy = "
                    << TgtOcc << '\n');
  GCNMaxOccupancySchedStrategy LStrgy(Context, /*IsLegacyScheduler=*/true);

  for (int I = 0; I < NumPasses; ++I) {
    // The first pass installed a schedule for every region, so from here the
    // planned mix is simply what the function has.
    if (I > 0)
      PlannedPressures = RegionPressures;
    GCNFunctionPressure::Ranges PlannedPressure = getReachableFunctionPressure(
        PlannedPressures, /*ClampToAllocatable=*/false);
    unsigned PlannedClampedOccupancy = getClampedOccupancy(PlannedPressures);
    // running first pass with TargetOccupancy = 0 mimics previous scheduling
    // approach and is a performance magic. The strategy's critical limits
    // know nothing about the room the rest of the function leaves, so the
    // test below is what decides whether a schedule fits.
    LStrgy.setTargetOccupancy(I == 0 ? 0 : TgtOcc);
    for (auto *R : Regions) {
      OverrideLegacyStrategy Ovr(*R, LStrgy, *this);
      IsReentry |= I > 0;
      swapIGLPMutations(*R, IsReentry);
      const RegionPressure Before = getMaxPressure(*R);
      Ovr.schedule();
      RegionPressure RP = getRegionPressure(*R);
      getMaxPressure(*R) = RP;
      LLVM_DEBUG(printSchedRP(dbgs(), Before.Pressure, RP.Pressure));

      if (std::optional<TargetFit> Candidate =
              fitsTargetOccupancy(PlannedPressures, *R, RP, TgtOcc,
                                  PlannedPressure, PlannedClampedOccupancy)) {
        PlannedPressures[R->PressureIdx] = RP;
        PlannedPressure = Candidate->Ranges;
        PlannedClampedOccupancy = Candidate->ClampedOccupancy;
        continue;
      }

      // Either fallback has the pressure the planned mix holds, or a best
      // schedule from the first pass that fits the mix as it now stands.
      LLVM_DEBUG(dbgs() << "Didn't fit into target occupancy O" << TgtOcc);
      std::optional<TargetFit> Best;
      if (R->BestSchedule.get())
        Best = fitsTargetOccupancy(PlannedPressures, *R,
                                   R->BestSchedule->MaxPressure, TgtOcc,
                                   PlannedPressure, PlannedClampedOccupancy);
      if (Best) {
        LLVM_DEBUG(dbgs() << ", scheduling minimal register\n");
        scheduleBest(*R);
        PlannedPressures[R->PressureIdx] = getMaxPressure(*R);
        PlannedPressure = Best->Ranges;
        PlannedClampedOccupancy = Best->ClampedOccupancy;
      } else {
        LLVM_DEBUG(dbgs() << ", restoring\n");
        Ovr.restoreOrder();
        // No claim about this region on its own survives a function-level
        // target. Its restored pressure needn't reach TgtOcc when converted
        // alone, and reaching it alone wouldn't show that the function does.
        assert(getMaxPressure(*R) == PlannedPressures[R->PressureIdx] &&
               "restored schedule isn't the one the planned mix holds");
      }
    }
    assert(getPressureOccupancy(RegionPressures, TgtOcc) >= TgtOcc &&
           "legacy pass lost the target occupancy");
  }
}

///////////////////////////////////////////////////////////////////////////////
// Minimal Register Strategy

void GCNIterativeScheduler::scheduleMinReg(bool force) {
  const SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();
  const unsigned TgtOcc = MFI->getOccupancy();
  sortRegionsByPressure(TgtOcc);

  RegionPressure MaxPressure = getMaxPressure(*Regions.front());
  for (auto *R : Regions) {
    if (!force && getMaxPressure(*R).less(MF, MaxPressure, TgtOcc))
      break;

    BuildDAG DAG(*R, *this);
    const std::vector<const SUnit *> MinSchedule =
        makeMinRegSchedule(DAG.getTopRoots(), *this);

    const RegionPressure RP = getSchedulePressure(*R, MinSchedule);
    LLVM_DEBUG(if (getMaxPressure(*R).less(MF, RP, TgtOcc)) {
      dbgs() << "\nWarning: Pressure becomes worse after minreg!";
      printSchedRP(dbgs(), getMaxPressure(*R).Pressure, RP.Pressure);
    });

    if (!force && MaxPressure.less(MF, RP, TgtOcc))
      break;

    scheduleRegion(*R, MinSchedule, RP);
    LLVM_DEBUG(printSchedResult(dbgs(), R, RP));

    MaxPressure = RP;
  }
}

///////////////////////////////////////////////////////////////////////////////
// ILP scheduler port

void GCNIterativeScheduler::scheduleILP() {
  SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();
  unsigned TgtOcc = MFI->getMinAllowedOccupancy();

  sortRegionsByPressure(TgtOcc);
  // The target is what the function already reaches; there's no
  // minimum-register attempt here to raise it.
  TgtOcc = getPressureOccupancy(RegionPressures, TgtOcc);
  LLVM_DEBUG(dbgs() << "Scheduling using default scheduler, "
                       "target occupancy = "
                    << TgtOcc << '\n');

  GCNFunctionPressure::Ranges CurrentPressure = getReachableFunctionPressure(
      RegionPressures, /*ClampToAllocatable=*/false);
  unsigned ClampedOccupancy = getClampedOccupancy(RegionPressures);
  for (auto *R : Regions) {
    BuildDAG DAG(*R, *this);
    std::vector<const SUnit *> ILPSchedule =
        makeGCNILPScheduler(DAG.getBottomRoots(), *this);

    RegionPressure RP = getSchedulePressure(*R, ILPSchedule);
    LLVM_DEBUG(printSchedRP(dbgs(), getMaxPressure(*R).Pressure, RP.Pressure));

    // Accepting schedules one region at a time keeps RegionPressures
    // describing the function as it stands, so a later region is judged
    // against the peaks the earlier ones actually left. A rejected region
    // keeps its original order and its original pressure.
    if (std::optional<TargetFit> Candidate =
            fitsTargetOccupancy(RegionPressures, *R, RP, TgtOcc,
                                CurrentPressure, ClampedOccupancy)) {
      CurrentPressure = Candidate->Ranges;
      ClampedOccupancy = Candidate->ClampedOccupancy;
      scheduleRegion(*R, ILPSchedule, RP);
      LLVM_DEBUG(printSchedResult(dbgs(), R, RP));
    } else {
      LLVM_DEBUG(dbgs() << "Didn't fit into target occupancy O" << TgtOcc
                        << ", restoring\n");
      restoreRegionLivenessFlags(*R);
    }
  }
  assert(getPressureOccupancy(RegionPressures, TgtOcc) >= TgtOcc &&
         "ILP scheduling lost the target occupancy");
}
