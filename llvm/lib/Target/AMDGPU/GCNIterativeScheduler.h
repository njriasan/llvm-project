//===- GCNIterativeScheduler.h - GCN Scheduler ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file defines the class GCNIterativeScheduler, which uses an iterative
/// approach to find a best schedule for GCN architecture. It basically makes
/// use of various lightweight schedules, scores them, chooses best one based on
/// their scores, and finally implements the chosen one.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_GCNITERATIVESCHEDULER_H
#define LLVM_LIB_TARGET_AMDGPU_GCNITERATIVESCHEDULER_H

#include "GCNRegPressure.h"
#include "llvm/CodeGen/MachineScheduler.h"
#include <optional>

namespace llvm {

class MachineInstr;
class SUnit;
class raw_ostream;

class GCNIterativeScheduler : public ScheduleDAGMILive {
  using BaseClass = ScheduleDAGMILive;

public:
  enum StrategyKind {
    SCHEDULE_MINREGONLY,
    SCHEDULE_MINREGFORCED,
    SCHEDULE_LEGACYMAXOCCUPANCY,
    SCHEDULE_ILP
  };

  GCNIterativeScheduler(MachineSchedContext *C,
                        StrategyKind S);

  void schedule() override;

  void startBlock(MachineBasicBlock *BB) override;

  void enterRegion(MachineBasicBlock *BB,
                   MachineBasicBlock::iterator Begin,
                   MachineBasicBlock::iterator End,
                   unsigned RegionInstrs) override;

  void finalizeSchedule() override;

protected:
  using ScheduleRef = ArrayRef<const SUnit *>;

  /// A region's maximum pressure, plus the worst SGPR and banked ArchVGPR
  /// and AGPR count at any program point. GCNRegPressure keeps the ArchVGPR
  /// and flexible components from the point with the largest sum, so a
  /// flexible peak in it can hide a rigid peak elsewhere.
  struct RegionPressure {
    GCNRegPressure Pressure;
    struct PointPeaks {
      unsigned SGPRs = 0;
      unsigned ArchVGPRs = 0;
      unsigned AGPRs = 0;
      bool operator==(const PointPeaks &O) const {
        return SGPRs == O.SGPRs && ArchVGPRs == O.ArchVGPRs && AGPRs == O.AGPRs;
      }
    } Peaks;
    bool empty() const { return Pressure.empty(); }
    bool
    less(const MachineFunction &MF, const RegionPressure &O,
         unsigned MaxOccupancy = std::numeric_limits<unsigned>::max()) const {
      return Pressure.less(MF, O.Pressure, MaxOccupancy);
    }
    bool operator==(const RegionPressure &O) const {
      return Pressure == O.Pressure && Peaks == O.Peaks;
    }
    bool operator!=(const RegionPressure &O) const { return !(*this == O); }
  };

  struct TentativeSchedule {
    std::vector<MachineInstr *> Schedule;
    RegionPressure MaxPressure;
  };

  struct Region {
    // Fields except for BestSchedule are supposed to reflect current IR state
    // `const` fields are to emphasize they shouldn't change for any schedule.
    MachineBasicBlock::iterator Begin;
    // End is either a boundary instruction or end of basic block
    const MachineBasicBlock::iterator End;
    const unsigned NumRegionInstrs;
    // Index into RegionPressures, which holds the pressure of the schedule
    // the region currently has.
    const unsigned PressureIdx;

    // best schedule for the region so far (not scheduled yet)
    std::unique_ptr<TentativeSchedule> BestSchedule;
  };

  SpecificBumpPtrAllocator<Region> Alloc;
  // The regions large enough to schedule, in the order the current mode
  // wants them.
  std::vector<Region *> Regions;
  // The current pressure of every scheduling region and uncovered range.
  // One too small to schedule has an entry here and no Region, because its
  // peaks still need register ranges.
  std::vector<RegionPressure> RegionPressures;
  // Bounds in the same order, until finalizeSchedule() turns them into
  // pressures. Waiting lets one getLiveRegMap() call find every live-out,
  // instead of scanning every virtual register per region.
  std::vector<
      std::pair<MachineBasicBlock::iterator, MachineBasicBlock::iterator>>
      RegionBounds;
  // Registers live after each bottom instruction. Reordering doesn't change
  // what's live across a boundary, so tentative schedules reuse these.
  std::vector<GCNRPTracker::LiveRegSet> RegionLiveOuts;
  // Entries in reachable blocks. Unreachable blocks still get scheduled,
  // but their pressure can't limit the occupancy of code that runs.
  BitVector ReachableRegions;
  // Blocks the driver actually gave us. Uncovered ranges come only from
  // these, so -misched-only-func and -misched-only-block still exclude what
  // they say they exclude.
  SmallPtrSet<MachineBasicBlock *, 8> VisitedBlocks;

  MachineSchedContext *Context;
  const StrategyKind Strategy;
  GCNFunctionPressure FunctionPressure;

  std::vector<std::unique_ptr<ScheduleDAGMutation>> SavedMutations;
  bool IGLPMutationsSwapped = false;

  class BuildDAG;
  class OverrideLegacyStrategy;

  template <typename Range>
  RegionPressure getSchedulePressure(const Region &R, Range &&Schedule) const;

  RegionPressure
  getRegionPressure(MachineBasicBlock::iterator Begin,
                    MachineBasicBlock::iterator End,
                    const GCNRPTracker::LiveRegSet &LiveOuts) const;

  RegionPressure getRegionPressure(const Region &R) const {
    return getRegionPressure(R.Begin, R.End, RegionLiveOuts[R.PressureIdx]);
  }

  void computeRegionPressures();

  // Makes \p Tracker record its worst SGPR and banked vector counts in
  // \p Peaks, including the pressure it was reset with.
  void trackPeaks(GCNUpwardRPTracker &Tracker,
                  RegionPressure::PointPeaks &Peaks) const;

  RegionPressure &getMaxPressure(Region &R) {
    return RegionPressures[R.PressureIdx];
  }
  const RegionPressure &getMaxPressure(const Region &R) const {
    return RegionPressures[R.PressureIdx];
  }

  /// \returns the occupancy \p Pressures allows for the whole function,
  /// capped by \p MaxOccupancy. Pressure past the allocatable counts isn't
  /// clamped away, because scheduling decisions need to see it.
  unsigned getPressureOccupancy(ArrayRef<RegionPressure> Pressures,
                                unsigned MaxOccupancy) const;

  /// \returns the model's ranges for the reachable entries of
  /// \p Pressures, which is indexed like RegionPressures.
  GCNFunctionPressure::Ranges
  getReachableFunctionPressure(ArrayRef<RegionPressure> Pressures,
                               bool ClampToAllocatable = true) const;

  /// \returns the unclamped register ranges for \p Pressures with \p R's
  /// entry replaced by \p RP. \p Pressures is unchanged on return.
  GCNFunctionPressure::Ranges
  getPressureWith(std::vector<RegionPressure> &Pressures, const Region &R,
                  const RegionPressure &RP) const;

  bool hasNoMoreRegionExcess(ArrayRef<RegionPressure> Pressures,
                             const Region &R,
                             const RegionPressure &Candidate) const;
  /// Whether \p Candidate spills no further past \p TargetOcc's register
  /// budgets than \p Baseline already does, in SGPRs and in each vector
  /// range the target has.
  bool hasNoMoreExcess(const GCNFunctionPressure::Ranges &Candidate,
                       const GCNFunctionPressure::Ranges &Baseline,
                       unsigned TargetOcc) const;

  /// \returns the combined ranges if giving \p R pressure \p RP still lets
  /// the function reach \p TargetOcc without spilling further than
  /// \p Baseline, the ranges for \p Pressures as they stand. Fitting a
  /// wave's budget in one region doesn't show the function fits, because the
  /// other bank's peak may sit elsewhere. Waves alone aren't enough either,
  /// since the conversion floors at one wave.
  struct TargetFit {
    GCNFunctionPressure::Ranges Ranges;
    // Clamped occupancy of the fitted mix, which the caller keeps so the
    // next candidate doesn't fold the baseline again.
    unsigned ClampedOccupancy;
  };
  std::optional<TargetFit>
  fitsTargetOccupancy(std::vector<RegionPressure> &Pressures, const Region &R,
                      const RegionPressure &RP, unsigned TargetOcc,
                      const GCNFunctionPressure::Ranges &Baseline,
                      unsigned BaselineClampedOccupancy) const;
  unsigned getClampedOccupancy(ArrayRef<RegionPressure> Pressures) const;

  void swapIGLPMutations(const Region &R, bool IsReentry);
  void setBestSchedule(Region &R, ScheduleRef Schedule,
                       const RegionPressure &MaxRP);

  void scheduleBest(Region &R);
  // Restore dead and read-undef liveness flags for all instructions in the
  // region.
  void restoreRegionLivenessFlags(const Region &R);

  std::vector<MachineInstr*> detachSchedule(ScheduleRef Schedule) const;

  void sortRegionsByPressure(unsigned TargetOcc);

  template <typename Range>
  void scheduleRegion(Region &R, Range &&Schedule, const RegionPressure &MaxRP);

  unsigned tryMaximizeOccupancy(unsigned TargetOcc,
                                std::vector<RegionPressure> &PlannedPressures);

  void scheduleLegacyMaxOccupancy();
  void scheduleMinReg(bool force = false);
  void scheduleILP();

  void printRegions(raw_ostream &OS) const;
  void printSchedResult(raw_ostream &OS, const Region *R,
                        const RegionPressure &RP) const;
  void printSchedRP(raw_ostream &OS, const GCNRegPressure &Before,
                    const GCNRegPressure &After) const;
};

} // end namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_GCNITERATIVESCHEDULER_H
