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
#include "ScalarOptions.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/CycleAnalysis.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/UniformityAnalysis.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Statepoint.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Scalar.h"
using namespace llvm;

#define DEBUG_TYPE "sink"

STATISTIC(NumSunk, "Number of instructions sunk");
STATISTIC(NumSinkIter, "Number of sinking iterations");

/// Function-wide facts that restrict which instructions may move, collected
/// in one scan before sinking starts. Asking where the manipulating
/// instruction sits would be more precise, but the scan is linear and the
/// functions that manipulate the stack are rare.
struct SinkingFacts {
  /// The function calls stackrestore or stackaddress, a tail call, a call
  /// that can return twice, register-clobbering inline asm, or a
  /// preallocated intrinsic, or it has an inalloca allocation or call.
  bool ManipulatesStack = false;
  /// The function calls a function that can return twice, such as setjmp or
  /// llvm.eh.sjlj.setjmp.
  bool ReturnsTwice = false;
  /// Something in the function may free memory or end a lifetime, or may
  /// synchronize with another thread or a signal handler, or run a
  /// personality routine.
  bool MayFreeMemory = false;
};

/// Return the function \p CB actually calls, looking through a statepoint
/// or patchpoint and stripping aliases, or null if it can't be resolved.
/// Attribute lookup does none of that on its own.
static const Function *getResolvedCallee(const CallBase *CB) {
  const Value *Callee = CB->getCalledOperand();
  if (auto *SP = dyn_cast<GCStatepointInst>(CB))
    Callee = SP->getActualCalledOperand();
  else if (CB->getIntrinsicID() == Intrinsic::experimental_patchpoint ||
           CB->getIntrinsicID() == Intrinsic::experimental_patchpoint_void)
    Callee = CB->getArgOperand(2);
  return dyn_cast<Function>(Callee->stripPointerCastsAndAliases());
}

/// Return true if \p CB can return twice. A statepoint or patchpoint can
/// hide an ordinary setjmp, since the rewrite leaves returns_twice on the
/// declaration.
static bool canReturnTwice(const CallBase *CB) {
  if (CB->hasFnAttr(Attribute::ReturnsTwice) ||
      CB->getIntrinsicID() == Intrinsic::eh_sjlj_setjmp)
    return true;
  const Function *F = getResolvedCallee(CB);
  return F && F->hasFnAttribute(Attribute::ReturnsTwice);
}

/// Return true if \p CB is inline asm naming an explicit register, as an
/// input, an output, or a clobber. A target-independent pass can't tell
/// which register is the stack pointer, and asm that adjusts it is stack
/// manipulation in the literal sense.
static bool isInlineAsmNamingRegister(const CallBase *CB) {
  auto *IA = dyn_cast<InlineAsm>(CB->getCalledOperand());
  if (!IA)
    return false;
  for (const auto &C : IA->ParseConstraints())
    for (const auto &Code : C.Codes)
      if (StringRef(Code).starts_with("{") && Code != "{memory}" &&
          Code != "{cc}" && Code != "{dirflag}" && Code != "{fpsr}")
        return true;
  return false;
}

/// Return true if \p I carries dereferenceability facts that only have to
/// hold where it is.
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
  const Function *F = getResolvedCallee(CB);
  if (F && (F->getAttributes().hasRetAttr(Attribute::Dereferenceable) ||
            F->getAttributes().hasRetAttr(Attribute::DereferenceableOrNull)))
    return true;
  // An unresolved callee may require its pointer arguments to be
  // dereferenceable on entry, whatever the call site says.
  if (!F && !isa<InlineAsm>(CB->getCalledOperand()))
    return true;
  // sret is missing on purpose: such a call returns void, so nothing uses
  // its result and sinking never finds a destination for it.
  for (unsigned ArgNo = 0, E = CB->arg_size(); ArgNo != E; ++ArgNo) {
    auto Has = [&](Attribute::AttrKind K) {
      return CB->paramHasAttr(ArgNo, K) ||
             (F && ArgNo < F->arg_size() &&
              F->getAttributes().hasParamAttr(ArgNo, K));
    };
    if (Has(Attribute::Dereferenceable) ||
        Has(Attribute::DereferenceableOrNull) || Has(Attribute::ByVal) ||
        Has(Attribute::ByRef) || Has(Attribute::InAlloca) ||
        Has(Attribute::Preallocated) || Has(Attribute::StructRet))
      return true;
  }
  // A call through a mismatched type can hide a callee parameter from the
  // loop above, so scan the callee's own parameters too.
  if (F)
    for (unsigned ArgNo = 0, E = F->arg_size(); ArgNo != E; ++ArgNo)
      if (F->getAttributes().hasParamAttr(ArgNo, Attribute::Dereferenceable) ||
          F->getAttributes().hasParamAttr(ArgNo,
                                          Attribute::DereferenceableOrNull) ||
          F->getAttributes().hasParamAttr(ArgNo, Attribute::ByVal) ||
          F->getAttributes().hasParamAttr(ArgNo, Attribute::ByRef) ||
          F->getAttributes().hasParamAttr(ArgNo, Attribute::InAlloca) ||
          F->getAttributes().hasParamAttr(ArgNo, Attribute::Preallocated) ||
          F->getAttributes().hasParamAttr(ArgNo, Attribute::StructRet))
        return true;
  return false;
}

/// Return true if some parameter of \p CB carries \p Kind.
/// hasInAllocaArgument() only looks at the last argument.
static bool hasParamAttr(const CallBase *CB, Attribute::AttrKind Kind) {
  for (unsigned I = 0, E = CB->arg_size(); I != E; ++I)
    if (CB->paramHasAttr(I, Kind))
      return true;
  return false;
}

/// Return true if the memory an invariant load reads may stop being
/// dereferenceable. Kernel arguments are the common case the other way: they
/// come from a nofreeobj segment pointer through an inbounds GEP.
static bool invariantLoadMayBeFreed(const Instruction *I) {
  auto *LI = dyn_cast<LoadInst>(I);
  if (!LI)
    return true;
  const Value *Ptr = LI->getPointerOperand()->stripInBoundsOffsets();
  // canBeFreed() answers false for an alloca, since loading one outside its
  // lifetime isn't undefined, but lifetime.end still ends the invariance.
  if (isa<AllocaInst>(Ptr))
    return true;
  // canBeFreed() also trusts every constant, but a nonzero integer constant
  // can name memory allocated outside LLVM. Only globals get the exemption.
  if (isa<GlobalVariable, Function>(Ptr))
    return false;
  if (isa<Constant>(Ptr))
    return true;
  // canBeFreed() also trusts arguments of a nofree or readonly function,
  // readonly arguments, and anything in a GC address space. None of those
  // stops a peer from freeing the object or a lifetime from ending, so only
  // the object's own promises count here.
  if (auto *A = dyn_cast<Argument>(Ptr))
    return !(A->hasPointeeInMemoryValueAttr() ||
             A->hasAttribute(Attribute::NoFreeObj) ||
             (A->hasNoFreeAttr() && A->hasNoAliasAttr()));
  if (auto *ITP = dyn_cast<IntToPtrInst>(Ptr);
      ITP && ITP->hasMetadata(LLVMContext::MD_nofreeobj))
    return false;
  if (auto *CB = dyn_cast<CallBase>(Ptr);
      CB && CB->hasRetAttr(Attribute::NoFreeObj))
    return false;
  return true;
}

/// Return true if \p I may free memory or end a lifetime, or may
/// synchronize with another thread, a signal handler, or a peer execution,
/// or run a personality routine. Entering a handler counts as much as
/// leaving one, since the personality can construct the catch object with
/// user code, and maySynchronize() misses singlethread fences.
static bool isConvergentCall(const CallBase *CB) {
  if (CB->isConvergent())
    return true;
  const Function *F = getResolvedCallee(CB);
  return F && F->hasFnAttribute(Attribute::Convergent);
}

static bool mayFreeOrSynchronize(const Instruction *I) {
  if (isa<FenceInst, CatchReturnInst, CleanupReturnInst>(I) || I->isEHPad())
    return true;
  auto *CB = dyn_cast<CallBase>(I);
  if (!CB)
    return I->maySynchronize();
  if (CB->getIntrinsicID() == Intrinsic::lifetime_end ||
      CB->getIntrinsicID() == Intrinsic::lifetime_start)
    return true;
  // A clobbering bundle is part of the call, not the callee, so only
  // call-site nofree and nosync can promise that it won't free anything or
  // hand the pointer to a peer that does.
  if (CB->hasClobberingOperandBundles() &&
      (!CB->getAttributes().hasFnAttr(Attribute::NoFree) ||
       !CB->getAttributes().hasFnAttr(Attribute::NoSync)))
    return true;
  // Convergent synchronization happens outside the memory model, so it
  // doesn't show up in memory effects: a cooperative acquire load only reads
  // memory, and group-sync barriers carry nofree and nosync. A plain call
  // that only reads memory stays exempt, since alias analysis assumes
  // frontends don't mean synchronization by readonly.
  if (isConvergentCall(CB))
    return true;
  return !CB->onlyReadsMemory() && (!CB->hasFnAttr(Attribute::NoFree) ||
                                    !CB->hasFnAttr(Attribute::NoSync));
}
static bool isSafeToMove(Instruction *Inst, AliasAnalysis &AA,
                         SmallPtrSetImpl<Instruction *> &Stores,
                         bool SuffixMayFree, const SinkingFacts &Facts) {

  // Stores holds only writers, because alias analysis can't be asked about
  // a cleanupret or a bare fence. SuffixMayFree carries the wider question.
  if (Inst->mayWriteToMemory()) {
    Stores.insert(Inst);
    return false;
  }

  // Don't sink static alloca instructions.  CodeGen assumes allocas outside the
  // entry block are dynamically sized stack objects. A dynamic alloca also
  // stays put if the function manipulates the stack: a stackrestore could free
  // it, an inalloca or preallocated argument must be the most recent allocation
  // at its call, and a setjmp would allocate it again on its second return.
  if (AllocaInst *AI = dyn_cast<AllocaInst>(Inst))
    if (AI->isStaticAlloca() || Facts.ManipulatesStack)
      return false;

  // A freeze makes a new choice each time it runs, so a setjmp's second
  // return could see a different value. Stack manipulation on its own is no
  // reason to hold one back.
  if (isa<FreezeInst>(Inst) && Facts.ReturnsTwice)
    return false;

  // A memory read can see changed memory on a setjmp's second return, and
  // an invariant load's memory may be freed by a stackrestore or by the call
  // that takes an inalloca argument.
  if (Inst->mayReadFromMemory() && Facts.ManipulatesStack)
    return false;

  // Dereferenceability facts only have to hold where they are, so they don't
  // cross a stackrestore or a tail call's frame teardown either.
  if (Facts.ManipulatesStack && hasDereferenceableFacts(Inst))
    return false;

  // The asm that set the fact doesn't move either.
  if (auto *CB = dyn_cast<CallBase>(Inst); CB && isInlineAsmNamingRegister(CB))
    return false;

  // A byval copy reads memory, but it belongs to the caller and doesn't show
  // up in the callee's memory effects, so alias analysis can't protect it
  // from a store or a stackrestore on another path.
  if (auto *CB = dyn_cast<CallBase>(Inst);
      CB && hasParamAttr(CB, Attribute::ByVal))
    return false;

  // The returns-twice call itself doesn't move either, or it could cross the
  // very instructions the scan just held in place.
  if (auto *CB = dyn_cast<CallBase>(Inst); CB && canReturnTwice(CB))
    return false;

  // An ordinary callee may freeze a value or read the stack, so it doesn't
  // cross a second return either.
  if (Facts.ReturnsTwice)
    if (auto *CB = dyn_cast<CallBase>(Inst);
        CB && CB->getIntrinsicID() == Intrinsic::not_intrinsic &&
        !isa<InlineAsm>(CB->getCalledOperand()))
      return false;

  // An inalloca or preallocated call must stay with its stack setup: the
  // allocation has to be the most recent one still live when the call runs,
  // and this pass gives no such promise about the blocks in between.
  if (auto *CB = dyn_cast<CallBase>(Inst))
    if (hasParamAttr(CB, Attribute::InAlloca) ||
        CB->getOperandBundle(LLVMContext::OB_preallocated))
      return false;

  // A presplit coroutine can resume on another thread after a suspend point,
  // so even a call that does not access memory, such as
  // llvm.threadlocal.address, may give a different result after one. LICM
  // makes the same exception.
  if (isa<CallBase>(Inst) && Inst->getFunction()->isPresplitCoroutine())
    return false;

  // Sinking steps one block at a time, so the critical-edge check alone
  // doesn't stop an invariant load from crossing a possible free in a
  // unique-predecessor chain, where alias analysis may call the release
  // store noalias.
  if (Inst->hasMetadata(LLVMContext::MD_invariant_load) &&
      invariantLoadMayBeFreed(Inst) && SuffixMayFree)
    return false;

  // Moving an instruction with dereferenceability facts past a free could
  // make those facts false.
  if (Facts.MayFreeMemory && hasDereferenceableFacts(Inst))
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
    if (isConvergentCall(Call))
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
                               const SinkingFacts &Facts) {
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
    // is dereferenceable, so it cannot cross if that memory may be freed.
    if (Inst->mayReadFromMemory() &&
        (!Inst->hasMetadata(LLVMContext::MD_invariant_load) ||
         (Facts.MayFreeMemory && invariantLoadMayBeFreed(Inst))))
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
  const ScalarOptions &CLOpts = getScalarOptions(Inst->getContext());
  if (Op->hasNUsesOrMore(CLOpts.sink_max_uses_to_scan + 1))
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
/// that vector or aggregate. Scalable vectors don't count, since their size
/// in bits is only a minimum, and neither does an index outside the vector,
/// whose result is poison whatever the vector holds.
static Value *getExtractedAggregate(Instruction *I) {
  if (auto *EE = dyn_cast<ExtractElementInst>(I)) {
    auto *VT = dyn_cast<FixedVectorType>(EE->getVectorOperandType());
    auto *Idx = dyn_cast<ConstantInt>(EE->getIndexOperand());
    if (!VT || !Idx || Idx->isNegative() || Idx->uge(VT->getNumElements()))
      return nullptr;
    return EE->getVectorOperand();
  }
  if (auto *EV = dyn_cast<ExtractValueInst>(I))
    return EV->getAggregateOperand();
  return nullptr;
}

/// Return the nearest common dominator of the reachable uses of \p Inst,
/// which is where sinking would try to put it, or null if it has none.
static BasicBlock *getNearestCommonDominatorOfUses(Instruction *Inst,
                                                   DominatorTree &DT) {
  BasicBlock *Dest = nullptr;
  for (Use &U : Inst->uses()) {
    auto *User = cast<Instruction>(U.getUser());
    BasicBlock *UseBlock = User->getParent();
    // PHI nodes use the operand in the predecessor block, not the block with
    // the PHI.
    if (auto *PN = dyn_cast<PHINode>(User))
      UseBlock = PN->getIncomingBlock(U);
    if (!DT.isReachableFromEntry(UseBlock))
      continue;
    Dest = Dest ? DT.findNearestCommonDominator(Dest, UseBlock) : UseBlock;
  }
  return Dest;
}

/// Return true if sinking \p Inst into \p Dest would keep more bits live than
/// it frees: the operands that are not otherwise live into \p Dest would have
/// their live ranges extended, while only the result's live range shrinks.
/// With \p UI, only divergent values are counted, since uniform values are the
/// same for all threads and do not add to per-thread register pressure.
static bool increasesLiveBits(Instruction *Inst, BasicBlock *Dest,
                              DominatorTree &DT, LoopInfo &LI,
                              const UniformityInfo *UI) {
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
  // On targets with divergent branches a divergent i1 is a lane mask or
  // predicate, so bit counts do not measure what keeping it live costs.
  // Holding it out of Dest also keeps the instructions computing it from
  // following it there. A load or a call doesn't get the exemption: moving
  // one is a question about memory and side effects, not about masks, and
  // the safety checks above are not the place to re-litigate it here.
  if (UI && Inst->getType()->isIntOrIntVectorTy(1) &&
      !Inst->mayReadOrWriteMemory() && !isa<CallBase>(Inst) &&
      any_of(Inst->uses(), IsDivergentUse))
    return false;

  uint64_t FreedBits =
      any_of(Inst->uses(), IsDivergentUse) ? SizeInBits(Inst) : 0;
  // On its own an extract is charged for the whole value it reads. A sibling
  // extract in this block whose own destination is Dest can follow once the
  // value is live there, so count its result as freed too. A sibling used
  // farther down doesn't count: sinking sends it to its own postdominator,
  // where this check rejects it, and the value would stay live alongside it.
  // The instruction itself gets the same limits as a sibling, since a clamped
  // destination or an unscanned use list would let it credit a sibling that
  // couldn't credit it back, and visit order would decide the outcome.
  Value *Agg = getExtractedAggregate(Inst);
  const ScalarOptions &CLOpts = getScalarOptions(Inst->getContext());
  if (Agg && isa<Instruction, Argument>(Agg) &&
      !Agg->getType()->isScalableTy() &&
      !Agg->hasNUsesOrMore(CLOpts.sink_max_uses_to_scan + 1) &&
      !Inst->hasNUsesOrMore(CLOpts.sink_max_uses_to_scan + 1) &&
      getNearestCommonDominatorOfUses(Inst, DT) == Dest) {
    for (User *U : Agg->users()) {
      auto *Sibling = cast<Instruction>(U);
      if (Sibling != Inst && Sibling->getParent() == Inst->getParent() &&
          getExtractedAggregate(Sibling) == Agg &&
          !Sibling->hasNUsesOrMore(CLOpts.sink_max_uses_to_scan + 1) &&
          any_of(Sibling->uses(), IsDivergentUse) &&
          getNearestCommonDominatorOfUses(Sibling, DT) == Dest)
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
                            const UniformityInfo *UI, bool SuffixMayFree,
                            const SinkingFacts &Facts) {

  // Check if it's safe to move the instruction.
  if (!isSafeToMove(Inst, AA, Stores, SuffixMayFree, Facts))
    return false;

  // FIXME: This should include support for sinking instructions within the
  // block they are currently in to shorten the live ranges.  We often get
  // instructions sunk into the top of a large block, but it would be better to
  // also sink them down before their first use in the block.  This xform has to
  // be careful not to *increase* register pressure though, e.g. sinking
  // "x = y + z" down if it kills y and z would increase the live ranges of y
  // and z and only shrink the live range of x.

  BasicBlock *BB = Inst->getParent();
  BasicBlock *SuccToSinkTo = getNearestCommonDominatorOfUses(Inst, DT);
  if (SuccToSinkTo) {
    // The nearest common dominator may be in a parent loop of BB, which may not
    // be beneficial. Find an ancestor.
    while (SuccToSinkTo != BB &&
           !IsAcceptableTarget(Inst, SuccToSinkTo, DT, LI, CI, Facts))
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
                         const UniformityInfo *UI, const SinkingFacts &Facts) {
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
  bool SuffixMayFree = false;
  do {
    Instruction *Inst = &*I; // The instruction to sink.

    // Predecrement I (if it's not begin) so that it isn't invalidated by
    // sinking.
    ProcessedBegin = I == BB.begin();
    if (!ProcessedBegin)
      --I;

    if (isa<PseudoProbeInst>(Inst))
      continue;

    if (SinkInstruction(Inst, Stores, DT, LI, CI, AA, PDT, UI, SuffixMayFree,
                        Facts)) {
      ++NumSunk;
      MadeChange = true;
    }
    SuffixMayFree |= mayFreeOrSynchronize(Inst);

    // If we just processed the first instruction in the block, we're done.
  } while (!ProcessedBegin);

  return MadeChange;
}

static bool iterativelySinkInstructions(Function &F, DominatorTree &DT,
                                        LoopInfo &LI, CycleInfo &CI,
                                        AAResults &AA, PostDominatorTree *PDT,
                                        const UniformityInfo *UI) {
  bool MadeChange, EverMadeChange = false;
  SinkingFacts Facts;
  for (Instruction &I : instructions(F)) {
    if (auto *AI = dyn_cast<AllocaInst>(&I)) {
      Facts.ManipulatesStack |= AI->isUsedWithInAlloca();
      continue;
    }
    auto *CB = dyn_cast<CallBase>(&I);
    if (!CB) {
      Facts.MayFreeMemory |= mayFreeOrSynchronize(&I);
      continue;
    }
    // callsFunctionThatReturnsTwice() would rescan the function for this.
    if (canReturnTwice(CB))
      Facts.ReturnsTwice = Facts.ManipulatesStack = true;
    if (hasParamAttr(CB, Attribute::InAlloca) ||
        CB->getOperandBundle(LLVMContext::OB_preallocated))
      Facts.ManipulatesStack = true;
    // A tail call tears the frame down before the callee runs, and inline
    // asm clobbering a register may adjust the stack pointer itself.
    if (auto *CI = dyn_cast<CallInst>(CB);
        CI && CI->isTailCall() &&
        CI->getIntrinsicID() == Intrinsic::not_intrinsic &&
        !isa<InlineAsm>(CI->getCalledOperand()))
      Facts.ManipulatesStack = true;
    if (isInlineAsmNamingRegister(CB))
      Facts.ManipulatesStack = true;
    Facts.MayFreeMemory |= mayFreeOrSynchronize(CB);
    switch (CB->getIntrinsicID()) {
    case Intrinsic::read_register:
    case Intrinsic::read_volatile_register:
    case Intrinsic::write_register:
    case Intrinsic::stacksave:
    case Intrinsic::stackaddress:
    case Intrinsic::stackrestore:
    case Intrinsic::call_preallocated_setup:
    case Intrinsic::call_preallocated_teardown:
      Facts.ManipulatesStack = true;
      break;
    default:
      break;
    }
  }
  Facts.MayFreeMemory |= Facts.ManipulatesStack;

  do {
    MadeChange = false;
    LLVM_DEBUG(dbgs() << "Sinking iteration " << NumSinkIter << "\n");
    // Process all basic blocks.
    for (BasicBlock &I : F)
      MadeChange |= ProcessBlock(I, DT, LI, CI, AA, PDT, UI, Facts);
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
