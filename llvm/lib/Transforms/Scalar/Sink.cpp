//===-- Sink.cpp - Code Sinking -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass moves instructions into successor blocks, when possible, so that
// they aren't executed on paths where their results aren't needed.
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Scalar/Sink.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/CycleAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Scalar.h"
using namespace llvm;

#define DEBUG_TYPE "sink"

STATISTIC(NumSunk, "Number of instructions sunk");
STATISTIC(NumSinkIter, "Number of sinking iterations");

static cl::opt<unsigned> SinkMaxUsesToScan(
    "sink-max-uses-to-scan", cl::init(32), cl::Hidden,
    cl::desc("Maximum number of uses of an operand to scan when checking "
             "whether sinking into a postdominator extends its live range"));

/// Return true if \p I carries dereferenceability facts that only have to hold
/// where it is: dereferenceable metadata, dereferenceable call results, or call
/// arguments that must be dereferenceable at the call (dereferenceable, byval,
/// byref).
static bool hasDereferenceableFacts(const Instruction *I) {
  if (I->hasMetadata(LLVMContext::MD_dereferenceable) ||
      I->hasMetadata(LLVMContext::MD_dereferenceable_or_null))
    return true;
  auto *CB = dyn_cast<CallBase>(I);
  if (!CB)
    return false;
  if (CB->getRetDereferenceableBytes() ||
      CB->getRetDereferenceableOrNullBytes())
    return true;
  for (unsigned ArgNo = 0, E = CB->arg_size(); ArgNo != E; ++ArgNo)
    if (CB->paramHasAttr(ArgNo, Attribute::Dereferenceable) ||
        CB->paramHasAttr(ArgNo, Attribute::DereferenceableOrNull) ||
        CB->paramHasAttr(ArgNo, Attribute::ByVal) ||
        CB->paramHasAttr(ArgNo, Attribute::ByRef))
      return true;
  return false;
}

static bool isSafeToMove(Instruction *Inst, AliasAnalysis &AA,
                         SmallPtrSetImpl<Instruction *> &Stores,
                         bool ManipulatesStack, bool MayFreeMemory) {

  if (Inst->mayWriteToMemory()) {
    Stores.insert(Inst);
    return false;
  }

  // Don't sink static alloca instructions.  CodeGen assumes allocas outside the
  // entry block are dynamically sized stack objects. Don't sink dynamic allocas
  // in a function that manipulates the stack otherwise either: moving one past
  // a stacksave lets the matching stackrestore free it, an inalloca or
  // preallocated argument must be the most recent stack allocation at its
  // call, and a setjmp would allocate it again on its second return.
  if (AllocaInst *AI = dyn_cast<AllocaInst>(Inst))
    if (AI->isStaticAlloca() || ManipulatesStack)
      return false;

  // Like a dynamic alloca, a freeze makes a new choice each time it runs, and a
  // load may read memory that changed in between, so a setjmp would let its
  // second return see a different value.
  if ((isa<FreezeInst>(Inst) || Inst->mayReadFromMemory()) && ManipulatesStack)
    return false;

  // A presplit coroutine can resume on another thread after a suspend point,
  // so even a call that does not access memory, such as
  // llvm.threadlocal.address, may give a different result after one. LICM
  // makes the same exception.
  if (isa<CallBase>(Inst) && Inst->getFunction()->isPresplitCoroutine())
    return false;

  // Dereferenceability facts only have to hold where the instruction is, so
  // moving it past a free could make them false.
  if (MayFreeMemory && hasDereferenceableFacts(Inst))
    return false;

  if (LoadInst *L = dyn_cast<LoadInst>(Inst)) {
    MemoryLocation Loc = MemoryLocation::get(L);
    for (Instruction *S : Stores)
      if (isModSet(AA.getModRefInfo(S, Loc)))
        return false;
  }

  if (Inst->isTerminator() || isa<PHINode>(Inst) || Inst->isEHPad() ||
      Inst->mayThrow() || !Inst->willReturn())
    return false;

  if (auto *Call = dyn_cast<CallBase>(Inst)) {
    // Convergent operations cannot be made control-dependent on additional
    // values.
    if (Call->isConvergent())
      return false;

    for (Instruction *S : Stores)
      if (isModSet(AA.getModRefInfo(S, Call)))
        return false;
  }

  return true;
}

/// IsAcceptableTarget - Return true if it is possible to sink the instruction
/// in the specified basic block.
static bool IsAcceptableTarget(Instruction *Inst, BasicBlock *SuccToSinkTo,
                               DominatorTree &DT, LoopInfo &LI, CycleInfo &CI,
                               bool MayFreeMemory) {
  assert(Inst && "Instruction to be sunk is null");
  assert(SuccToSinkTo && "Candidate sink target is null");

  // It's never legal to sink an instruction into an EH-pad block.
  if (SuccToSinkTo->isEHPad())
    return false;

  // If the block has multiple predecessors, this would introduce computation
  // on different code paths.  We could split the critical edge, but for now we
  // just punt.
  // FIXME: Split critical edges if not backedges.
  if (SuccToSinkTo->getUniquePredecessor() != Inst->getParent()) {
    // We cannot sink a load across a critical edge - there may be stores in
    // other code paths. An invariant load is only invariant while its memory
    // is dereferenceable, so it cannot cross either if that memory may be
    // freed on another path.
    if (Inst->mayReadFromMemory() &&
        (!Inst->hasMetadata(LLVMContext::MD_invariant_load) || MayFreeMemory))
      return false;

    // Don't sink instructions into a loop.
    Loop *succ = LI.getLoopFor(SuccToSinkTo);
    Loop *cur = LI.getLoopFor(Inst->getParent());
    if (succ != nullptr && succ != cur)
      return false;

    // LoopInfo does not describe irreducible cycles. Moving Inst into a cycle
    // that does not contain its block would execute it on every trip, which
    // is wrong for an alloca or a freeze.
    if (CycleRef C = CI.getCycle(SuccToSinkTo);
        C && !CI.contains(C, Inst->getParent()))
      return false;
  }

  return true;
}

/// Return true if \p Op is live into \p Dest because of a use other than
/// \p Inst, i.e. such a use can be reached from \p Dest without executing the
/// definition of \p Op again. Conservatively returns true if \p Op has too many
/// uses to scan.
static bool isLiveInto(Value *Op, Instruction *Inst, BasicBlock *Dest,
                       DominatorTree &DT, LoopInfo &LI) {
  BasicBlock *DefBlock = nullptr;
  if (auto *I = dyn_cast<Instruction>(Op))
    DefBlock = I->getParent();
  if (Op->hasNUsesOrMore(SinkMaxUsesToScan + 1))
    return true;
  SmallPtrSet<const BasicBlock *, 8> UseBlocks;
  for (Use &U : Op->uses()) {
    auto *User = cast<Instruction>(U.getUser());
    if (User == Inst)
      continue;
    BasicBlock *UseBlock = User->getParent();
    // PHI nodes use the operand in the predecessor block.
    if (auto *PN = dyn_cast<PHINode>(User))
      UseBlock = PN->getIncomingBlock(U);
    // Reaching a use in the defining block means passing the definition first,
    // since that block dominates Dest.
    if (UseBlock == DefBlock || !DT.isReachableFromEntry(UseBlock))
      continue;
    if (DT.dominates(Dest, UseBlock))
      return true;
    UseBlocks.insert(UseBlock);
  }
  if (UseBlocks.empty())
    return false;
  SmallVector<BasicBlock *, 1> Worklist = {Dest};
  SmallPtrSet<BasicBlock *, 1> ExclusionSet;
  if (DefBlock)
    ExclusionSet.insert(DefBlock);
  return isManyPotentiallyReachableFromMany(Worklist, UseBlocks, &ExclusionSet,
                                            &DT, &LI);
}

/// If \p I reads a fixed element or member of a vector or aggregate, return
/// that vector or aggregate.
static Value *getExtractedAggregate(Instruction *I) {
  if (auto *EE = dyn_cast<ExtractElementInst>(I))
    return isa<ConstantInt>(EE->getIndexOperand()) ? EE->getVectorOperand()
                                                   : nullptr;
  if (auto *EV = dyn_cast<ExtractValueInst>(I))
    return EV->getAggregateOperand();
  return nullptr;
}

/// Return true if every reachable use of \p I is in a block dominated by
/// \p Dest.
static bool isOnlyUsedBelow(Instruction *I, BasicBlock *Dest,
                            DominatorTree &DT) {
  return all_of(I->uses(), [&](Use &U) {
    auto *User = cast<Instruction>(U.getUser());
    BasicBlock *UseBlock = User->getParent();
    if (auto *PN = dyn_cast<PHINode>(User))
      UseBlock = PN->getIncomingBlock(U);
    return !DT.isReachableFromEntry(UseBlock) || DT.dominates(Dest, UseBlock);
  });
}

/// Return true if sinking \p Inst into \p Dest would keep more bits live than
/// it frees: the operands that are not otherwise live into \p Dest would have
/// their live ranges extended, while only the result's live range shrinks.
/// With \p UI, only divergent values are counted, since uniform values are the
/// same for all threads and do not add to per-thread register pressure.
static bool increasesLiveBits(Instruction *Inst, BasicBlock *Dest,
                              DominatorTree &DT, LoopInfo &LI,
                              const UniformityInfo *UI) {
  // On targets with divergent branches, an i1 is a lane mask or predicate, not
  // a per-thread register, so the bit counts below do not measure what keeping
  // it live costs. Holding it out of Dest keeps the mask live across the
  // region, and keeps the instructions computing it from following it into
  // Dest in later iterations.
  if (UI && Inst->getType()->isIntOrIntVectorTy(1))
    return false;

  const DataLayout &DL = Inst->getDataLayout();
  auto SizeInBits = [&](const Value *V) -> uint64_t {
    if (!V->getType()->isSized())
      return 0;
    return DL.getTypeSizeInBits(V->getType()).getKnownMinValue();
  };
  // A value that is uniform at its definition is still divergent where it is
  // used outside of a cycle with a divergent exit, so check the uses.
  auto IsDivergentUse = [&](const Use &U) {
    return !UI || UI->isDivergentAtUse(U);
  };
  uint64_t FreedBits =
      any_of(Inst->uses(), IsDivergentUse) ? SizeInBits(Inst) : 0;
  // An extract keeps the whole value it reads from live, so each extract on its
  // own would be charged for all of it. If the other extracts of that value in
  // this block are also only used below Dest, they can follow Inst once the
  // value is live into Dest, so count their results as freed too.
  Value *Agg = getExtractedAggregate(Inst);
  if (Agg && isa<Instruction, Argument>(Agg) &&
      !Agg->hasNUsesOrMore(SinkMaxUsesToScan + 1)) {
    for (User *U : Agg->users()) {
      auto *Sibling = cast<Instruction>(U);
      if (Sibling != Inst && Sibling->getParent() == Inst->getParent() &&
          getExtractedAggregate(Sibling) == Agg &&
          any_of(Sibling->uses(), IsDivergentUse) &&
          isOnlyUsedBelow(Sibling, Dest, DT))
        FreedBits += SizeInBits(Sibling);
    }
  }
  uint64_t ExtendedBits = 0;
  SmallPtrSet<Value *, 4> Seen;
  for (Use &U : Inst->operands()) {
    Value *Op = U.get();
    if (!isa<Instruction, Argument>(Op) || !Seen.insert(Op).second)
      continue;
    uint64_t Bits = SizeInBits(Op);
    if (Bits && IsDivergentUse(U) && !isLiveInto(Op, Inst, Dest, DT, LI)) {
      ExtendedBits += Bits;
      if (ExtendedBits > FreedBits)
        return true;
    }
  }
  return false;
}

/// SinkInstruction - Determine whether it is safe to sink the specified machine
/// instruction out of its current block into a successor.
static bool SinkInstruction(Instruction *Inst,
                            SmallPtrSetImpl<Instruction *> &Stores,
                            DominatorTree &DT, LoopInfo &LI, CycleInfo &CI,
                            AAResults &AA, PostDominatorTree *PDT,
                            const UniformityInfo *UI, bool ManipulatesStack,
                            bool MayFreeMemory) {

  // Check if it's safe to move the instruction.
  if (!isSafeToMove(Inst, AA, Stores, ManipulatesStack, MayFreeMemory))
    return false;

  // FIXME: This should include support for sinking instructions within the
  // block they are currently in to shorten the live ranges.  We often get
  // instructions sunk into the top of a large block, but it would be better to
  // also sink them down before their first use in the block.  This xform has to
  // be careful not to *increase* register pressure though, e.g. sinking
  // "x = y + z" down if it kills y and z would increase the live ranges of y
  // and z and only shrink the live range of x.

  // SuccToSinkTo - This is the successor to sink this instruction to, once we
  // decide.
  BasicBlock *SuccToSinkTo = nullptr;

  // Find the nearest common dominator of all users as the candidate.
  BasicBlock *BB = Inst->getParent();
  for (Use &U : Inst->uses()) {
    Instruction *UseInst = cast<Instruction>(U.getUser());
    BasicBlock *UseBlock = UseInst->getParent();
    if (PHINode *PN = dyn_cast<PHINode>(UseInst)) {
      // PHI nodes use the operand in the predecessor block, not the block with
      // the PHI.
      unsigned Num = PHINode::getIncomingValueNumForOperand(U.getOperandNo());
      UseBlock = PN->getIncomingBlock(Num);
    }
    // Don't worry about dead users.
    if (!DT.isReachableFromEntry(UseBlock))
      continue;

    if (SuccToSinkTo)
      SuccToSinkTo = DT.findNearestCommonDominator(SuccToSinkTo, UseBlock);
    else
      SuccToSinkTo = UseBlock;
  }

  if (SuccToSinkTo) {
    // The nearest common dominator may be in a parent loop of BB, which may not
    // be beneficial. Find an ancestor.
    while (SuccToSinkTo != BB &&
           !IsAcceptableTarget(Inst, SuccToSinkTo, DT, LI, CI, MayFreeMemory))
      SuccToSinkTo = DT.getNode(SuccToSinkTo)->getIDom()->getBlock();
    if (SuccToSinkTo == BB)
      SuccToSinkTo = nullptr;
  }

  // If we couldn't find a block to sink to, ignore this instruction.
  if (!SuccToSinkTo)
    return false;

  // If SuccToSinkTo postdominates BB, it executes whenever BB does, so sinking
  // saves no execution. Don't sink if that would keep more values live across
  // the region than it frees. Each step is checked on its own, so this misses
  // cases where later iterations would carry Inst on into a conditional block.
  if (PDT && PDT->dominates(SuccToSinkTo, BB) &&
      increasesLiveBits(Inst, SuccToSinkTo, DT, LI, UI)) {
    LLVM_DEBUG(dbgs() << "Not sinking into postdominator" << *Inst << "\n");
    return false;
  }

  LLVM_DEBUG(dbgs() << "Sink" << *Inst << " (";
             Inst->getParent()->printAsOperand(dbgs(), false); dbgs() << " -> ";
             SuccToSinkTo->printAsOperand(dbgs(), false); dbgs() << ")\n");

  // The current location of Inst dominates all uses, thus it must dominate
  // SuccToSinkTo, which is on the IDom chain between the nearest common
  // dominator to all uses and the current location.
  assert(DT.dominates(BB, SuccToSinkTo) &&
         "SuccToSinkTo must be dominated by current Inst location!");

  // Move the instruction.
  Inst->moveBefore(SuccToSinkTo->getFirstInsertionPt());
  return true;
}

static bool ProcessBlock(BasicBlock &BB, DominatorTree &DT, LoopInfo &LI,
                         CycleInfo &CI, AAResults &AA, PostDominatorTree *PDT,
                         const UniformityInfo *UI, bool ManipulatesStack,
                         bool MayFreeMemory) {
  // Don't bother sinking code out of unreachable blocks. In addition to being
  // unprofitable, it can also lead to infinite looping, because in an
  // unreachable loop there may be nowhere to stop.
  if (!DT.isReachableFromEntry(&BB)) return false;

  bool MadeChange = false;

  // Walk the basic block bottom-up.  Remember if we saw a store.
  BasicBlock::iterator I = BB.end();
  --I;
  bool ProcessedBegin = false;
  SmallPtrSet<Instruction *, 8> Stores;
  do {
    Instruction *Inst = &*I; // The instruction to sink.

    // Predecrement I (if it's not begin) so that it isn't invalidated by
    // sinking.
    ProcessedBegin = I == BB.begin();
    if (!ProcessedBegin)
      --I;

    if (isa<PseudoProbeInst>(Inst))
      continue;

    if (SinkInstruction(Inst, Stores, DT, LI, CI, AA, PDT, UI, ManipulatesStack,
                        MayFreeMemory)) {
      ++NumSunk;
      MadeChange = true;
    }

    // If we just processed the first instruction in the block, we're done.
  } while (!ProcessedBegin);

  return MadeChange;
}

static bool iterativelySinkInstructions(Function &F, DominatorTree &DT,
                                        LoopInfo &LI, CycleInfo &CI,
                                        AAResults &AA, PostDominatorTree *PDT,
                                        const UniformityInfo *UI) {
  bool MadeChange, EverMadeChange = false;
  bool ManipulatesStack =
      F.callsFunctionThatReturnsTwice() ||
      any_of(instructions(F), [](Instruction &I) {
        if (auto *AI = dyn_cast<AllocaInst>(&I))
          return AI->isUsedWithInAlloca();
        auto *CB = dyn_cast<CallBase>(&I);
        if (!CB)
          return false;
        if (CB->hasInAllocaArgument() ||
            CB->getOperandBundle(LLVMContext::OB_preallocated))
          return true;
        switch (CB->getIntrinsicID()) {
        case Intrinsic::stackrestore:
        case Intrinsic::call_preallocated_setup:
        case Intrinsic::call_preallocated_teardown:
        case Intrinsic::eh_sjlj_setjmp:
          return true;
        default:
          return false;
        }
      });
  // An invariant load is only invariant while its memory is dereferenceable;
  // see IsAcceptableTarget. Besides the stack manipulation above, a call
  // without nofree may free memory, lifetime.end ends the lifetime of a stack
  // object, and a call, atomic or fence that synchronizes with another thread
  // or a signal handler can let it free the memory (nofree only covers frees
  // before the call returns). A catchret or cleanupret runs the personality
  // routine, which may destroy the exception object.
  bool MayFreeMemory =
      ManipulatesStack || any_of(instructions(F), [](Instruction &I) {
        auto *CB = dyn_cast<CallBase>(&I);
        if (!CB)
          return isa<FenceInst, CatchReturnInst, CleanupReturnInst>(I) ||
                 I.maySynchronize();
        if (CB->getIntrinsicID() == Intrinsic::lifetime_end)
          return true;
        return !CB->onlyReadsMemory() && (!CB->hasFnAttr(Attribute::NoFree) ||
                                          !CB->hasFnAttr(Attribute::NoSync));
      });

  do {
    MadeChange = false;
    LLVM_DEBUG(dbgs() << "Sinking iteration " << NumSinkIter << "\n");
    // Process all basic blocks.
    for (BasicBlock &I : F)
      MadeChange |= ProcessBlock(I, DT, LI, CI, AA, PDT, UI, ManipulatesStack,
                                 MayFreeMemory);
    EverMadeChange |= MadeChange;
    NumSinkIter++;
  } while (MadeChange);

  return EverMadeChange;
}

PreservedAnalyses SinkingPass::run(Function &F, FunctionAnalysisManager &AM) {
  auto &DT = AM.getResult<DominatorTreeAnalysis>(F);
  auto &LI = AM.getResult<LoopAnalysis>(F);
  auto &CI = AM.getResult<CycleAnalysis>(F);
  auto &AA = AM.getResult<AAManager>(F);
  PostDominatorTree *PDT = nullptr;
  const UniformityInfo *UI = nullptr;
  if (AvoidPostDominators) {
    PDT = &AM.getResult<PostDominatorTreeAnalysis>(F);
    if (AM.getResult<TargetIRAnalysis>(F).hasBranchDivergence(&F))
      UI = &AM.getResult<UniformityInfoAnalysis>(F);
  }

  if (!iterativelySinkInstructions(F, DT, LI, CI, AA, PDT, UI))
    return PreservedAnalyses::all();

  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

void SinkingPass::printPipeline(
    raw_ostream &OS, function_ref<StringRef(StringRef)> MapClassName2PassName) {
  static_cast<PassInfoMixin<SinkingPass> *>(this)->printPipeline(
      OS, MapClassName2PassName);
  if (AvoidPostDominators)
    OS << "<avoid-post-dominators>";
}

namespace {
  class SinkingLegacyPass : public FunctionPass {
    bool AvoidPostDominators;

  public:
    static char ID; // Pass identification
    SinkingLegacyPass(bool AvoidPostDominators = false)
        : FunctionPass(ID), AvoidPostDominators(AvoidPostDominators) {
      initializeSinkingLegacyPassPass(*PassRegistry::getPassRegistry());
    }

    bool runOnFunction(Function &F) override {
      auto &DT = getAnalysis<DominatorTreeWrapperPass>().getDomTree();
      auto &LI = getAnalysis<LoopInfoWrapperPass>().getLoopInfo();
      auto &CI = getAnalysis<CycleInfoWrapperPass>().getResult();
      auto &AA = getAnalysis<AAResultsWrapperPass>().getAAResults();
      PostDominatorTree *PDT = nullptr;
      const UniformityInfo *UI = nullptr;
      if (AvoidPostDominators) {
        PDT = &getAnalysis<PostDominatorTreeWrapperPass>().getPostDomTree();
        if (getAnalysis<TargetTransformInfoWrapperPass>()
                .getTTI(F)
                .hasBranchDivergence(&F))
          UI = &getAnalysis<UniformityInfoWrapperPass>().getUniformityInfo();
      }

      return iterativelySinkInstructions(F, DT, LI, CI, AA, PDT, UI);
    }

    void getAnalysisUsage(AnalysisUsage &AU) const override {
      AU.setPreservesCFG();
      FunctionPass::getAnalysisUsage(AU);
      AU.addRequired<AAResultsWrapperPass>();
      AU.addRequired<DominatorTreeWrapperPass>();
      AU.addRequired<LoopInfoWrapperPass>();
      AU.addRequired<CycleInfoWrapperPass>();
      if (AvoidPostDominators) {
        AU.addRequired<PostDominatorTreeWrapperPass>();
        AU.addRequired<TargetTransformInfoWrapperPass>();
        AU.addRequired<UniformityInfoWrapperPass>();
      }
    }
  };
} // end anonymous namespace

char SinkingLegacyPass::ID = 0;
INITIALIZE_PASS_BEGIN(SinkingLegacyPass, "sink", "Code sinking", false, false)
INITIALIZE_PASS_DEPENDENCY(LoopInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(CycleInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(DominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(AAResultsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(PostDominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(TargetTransformInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(UniformityInfoWrapperPass)
INITIALIZE_PASS_END(SinkingLegacyPass, "sink", "Code sinking", false, false)

FunctionPass *llvm::createSinkingPass(bool AvoidPostDominators) {
  return new SinkingLegacyPass(AvoidPostDominators);
}
