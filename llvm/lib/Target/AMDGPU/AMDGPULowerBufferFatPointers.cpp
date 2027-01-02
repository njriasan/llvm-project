//===-- AMDGPULowerBufferFatPointers.cpp ---------------------------=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass lowers operations on buffer fat pointers (addrspace 7) to
// operations on buffer resources (addrspace 8) and is needed for correct
// codegen. It also lowers buffer strided pointers (addrspace 9),
// which share the contents legalizer and the atomic ordering but keep
// a lowering of their own; see the comment where that lives.
//
// # Background
//
// Address space 7 (the buffer fat pointer) is a 160-bit pointer that consists
// of a 128-bit buffer descriptor and a 32-bit offset into that descriptor.
// The buffer resource part needs to be it needs to be a "raw" buffer resource
// (it must have a stride of 0 and bounds checks must be in raw buffer mode
// or disabled).
//
// When these requirements are met, a buffer resource can be treated as a
// typical (though quite wide) pointer that follows typical LLVM pointer
// semantics. This allows the frontend to reason about such buffers (which are
// often encountered in the context of SPIR-V kernels).
//
// However, because of their non-power-of-2 size, these fat pointers cannot be
// present during translation to MIR (though this restriction may be lifted
// during the transition to GlobalISel). Therefore, this pass is needed in order
// to correctly implement these fat pointers.
//
// The resource intrinsics take the resource part (the address space 8 pointer)
// and the offset part (the 32-bit integer) as separate arguments. In addition,
// many users of these buffers manipulate the offset while leaving the resource
// part alone. For these reasons, we want to typically separate the resource
// and offset parts into separate variables, but combine them together when
// encountering cases where this is required, such as by inserting these values
// into aggretates or moving them to memory.
//
// Therefore, at a high level, `ptr addrspace(7) %x` becomes `ptr addrspace(8)
// %x.rsrc` and `i32 %x.off`, which will be combined into `{ptr addrspace(8),
// i32} %x = {%x.rsrc, %x.off}` if needed. Similarly, `vector<Nxp7>` becomes
// `{vector<Nxp8>, vector<Nxi32 >}` and its component parts.
//
// # Implementation
//
// This pass proceeds in three main phases:
//
// ## Rewriting loads and stores of p7 and memcpy()-like handling
//
// The first phase is to rewrite away all loads and stors of `ptr addrspace(7)`,
// including aggregates containing such pointers, to ones that use `i160`. This
// is handled by `StoreFatPtrsAsIntsAndExpandMemcpyVisitor` , which visits
// loads, stores, and allocas and, if the loaded or stored type contains `ptr
// addrspace(7)`, rewrites it to use i160, `ptrtoint`ing before stores and
// `inttoptr`ing after loads. Vectors of pointers work the same way. Since i160
// and p7 differ in size and alignment, aggregates are split into one access per
// leaf, and allocas and GEPs use byte offsets and sizes from the original type.
//
// Such a transformation allows the later phases of the pass to not need
// to handle buffer fat pointers moving to and from memory, where we load
// have to handle the incompatibility between a `{Nxp8, Nxi32}` representation
// and `Nxi60` directly. Instead, that transposing action (where the vectors
// of resources and vectors of offsets are concatentated before being stored to
// memory) are handled through implementing `inttoptr` and `ptrtoint` only.
//
// Atomics operations on `ptr addrspace(7)` values are not supported, as the
// hardware does not include a 160-bit atomic.
//
// In order to save on O(N) work and to ensure that the contents type
// legalizer correctly splits up wide loads, also unconditionally lower
// memcpy-like intrinsics into loops here.
//
// ## Buffer contents type legalization
//
// The underlying buffer intrinsics only support types up to 128 bits long,
// and don't support complex types. If buffer operations were
// standard pointer operations that could be represented as MIR-level loads,
// this would be handled by the various legalization schemes in instruction
// selection. However, because we have to do the conversion from `load` and
// `store` to intrinsics at LLVM IR level, we must perform that legalization
// ourselves.
//
// This involves a combination of
// - Converting arrays to vectors where possible
// - Otherwise, splitting loads and stores of aggregates into loads/stores of
//   each component.
// - Zero-extending things to fill a whole number of bytes
// - Casting values of types that don't neatly correspond to supported machine
// value
//   (for example, an i96 or i256) into ones that would work (
//    like <3 x i32> and <8 x i32>, respectively)
// - Splitting values that are too long (such as aforementioned <8 x i32>) into
//   multiple operations.
//
// ## Type remapping
//
// We use a `ValueMapper` to mangle uses of [vectors of] buffer fat pointers
// to the corresponding struct type, which has a resource part and an offset
// part.
//
// This uses a `BufferFatPtrToStructTypeMap` and a `FatPtrConstMaterializer`
// to, usually by way of `setType`ing values. Constants are handled here
// because there isn't a good way to fix them up later.
//
// This has the downside of leaving the IR in an invalid state (for example,
// the instruction `getelementptr {ptr addrspace(8), i32} %p, ...` will exist),
// but all such invalid states will be resolved by the third phase.
//
// Functions that don't take buffer fat pointers are modified in place. Those
// that do take such pointers have their basic blocks moved to a new function
// with arguments that are {ptr addrspace(8), i32} arguments and return values.
// This phase also records intrinsics so that they can be remangled or deleted
// later.
//
// ## Splitting pointer structs
//
// The meat of this pass consists of defining semantics for operations that
// produce or consume [vectors of] buffer fat pointers in terms of their
// resource and offset parts. This is accomplished throgh the `SplitPtrStructs`
// visitor.
//
// In the first pass through each function that is being lowered, the splitter
// inserts new instructions to implement the split-structures behavior, which is
// needed for correctness and performance. It records a list of "split users",
// instructions that are being replaced by operations on the resource and offset
// parts.
//
// Split users do not necessarily need to produce parts themselves (
// a `load float, ptr addrspace(7)` does not, for example), but, if they do not
// generate fat buffer pointers, they must RAUW in their replacement
// instructions during the initial visit.
//
// When these new instructions are created, they use the split parts recorded
// for their initial arguments in order to generate their replacements, creating
// a parallel set of instructions that does not refer to the original fat
// pointer values but instead to their resource and offset components.
//
// Instructions, such as `extractvalue`, that produce buffer fat pointers from
// sources that do not have split parts, have such parts generated using
// `extractvalue`. This is also the initial handling of PHI nodes, which
// are then cleaned up.
//
// ### Conditionals
//
// PHI nodes are initially given resource parts via `extractvalue`. However,
// this is not an efficient rewrite of such nodes, as, in most cases, the
// resource part in a conditional or loop remains constant throughout the loop
// and only the offset varies. Failing to optimize away these constant resources
// would cause additional registers to be sent around loops and might lead to
// waterfall loops being generated for buffer operations due to the
// "non-uniform" resource argument.
//
// Therefore, after all instructions have been visited, the pointer splitter
// post-processes all encountered conditionals. Given a PHI node or select,
// getPossibleRsrcRoots() collects all values that the resource parts of that
// conditional's input could come from as well as collecting all conditional
// instructions encountered during the search. If, after filtering out the
// initial node itself, the set of encountered conditionals is a subset of the
// potential roots and there is a single potential resource that isn't in the
// conditional set, that value is the only possible value the resource argument
// could have throughout the control flow.
//
// If that condition is met, then a PHI node can have its resource part changed
// to the singleton value and then be replaced by a PHI on the offsets.
// Otherwise, each PHI node is split into two, one for the resource part and one
// for the offset part, which replace the temporary `extractvalue` instructions
// that were added during the first pass.
//
// Similar logic applies to `select`, where
// `%z = select i1 %cond, %cond, ptr addrspace(7) %x, ptr addrspace(7) %y`
// can be split into `%z.rsrc = %x.rsrc` and
// `%z.off = select i1 %cond, ptr i32 %x.off, i32 %y.off`
// if both `%x` and `%y` have the same resource part, but two `select`
// operations will be needed if they do not.
//
// ### Final processing
//
// After conditionals have been cleaned up, the IR for each function is
// rewritten to remove all the old instructions that have been split up.
//
// Any instruction that used to produce a buffer fat pointer (and therefore now
// produces a resource-and-offset struct after type remapping) is
// replaced as follows:
// 1. All debug value annotations are cloned to reflect that the resource part
//    and offset parts are computed separately and constitute different
//    fragments of the underlying source language variable.
// 2. All uses that were themselves split are replaced by a `poison` of the
//    struct type, as they will themselves be erased soon. This rule, combined
//    with debug handling, should leave the use lists of split instructions
//    empty in almost all cases.
// 3. If a user of the original struct-valued result remains, the structure
//    needed for the new types to work is constructed out of the newly-defined
//    parts, and the original instruction is replaced by this structure
//    before being erased. Instructions requiring this construction include
//    `ret` and `insertvalue`.
//
// # Consequences
//
// This pass does not alter the CFG.
//
// Alias analysis information will become coarser, as the LLVM alias analyzer
// cannot handle the buffer intrinsics. Specifically, while we can determine
// that the following two loads do not alias:
// ```
//   %y = getelementptr i32, ptr addrspace(7) %x, i32 1
//   %a = load i32, ptr addrspace(7) %x
//   %b = load i32, ptr addrspace(7) %y
// ```
// we cannot (except through some code that runs during scheduling) determine
// that the rewritten loads below do not alias.
// ```
//   %y.off = add i32 %x.off, 1
//   %a = call @llvm.amdgcn.raw.ptr.buffer.load(ptr addrspace(8) %x.rsrc, i32
//     %x.off, ...)
//   %b = call @llvm.amdgcn.raw.ptr.buffer.load(ptr addrspace(8)
//     %x.rsrc, i32 %y.off, ...)
// ```
// However, existing alias information is preserved.
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "AMDGPUMemoryUtils.h"
#include "AMDGPUTargetMachine.h"
#include "GCNSubtarget.h"
#include "SIDefines.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/InstSimplifyFolder.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/Utils/Local.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/AttributeMask.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/InstVisitor.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/MemoryModelRelaxationAnnotations.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/AtomicOrdering.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LowerMemIntrinsics.h"
#include "llvm/Transforms/Utils/MetadataUtils.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#define DEBUG_TYPE "amdgpu-lower-buffer-fat-pointers"

using namespace llvm;

using GetTTIFn = function_ref<const TargetTransformInfo *(Function &)>;
using GetSEFn = function_ref<ScalarEvolution *(Function &)>;

static constexpr unsigned BufferOffsetWidth = 32;

namespace {
/// Recursively replace instances of ptr addrspace(7) and vector<Nxptr
/// addrspace(7)> with some other type as defined by the relevant subclass.
class BufferFatPtrTypeLoweringBase : public ValueMapTypeRemapper {
  DenseMap<Type *, Type *> Map;

  Type *remapTypeImpl(Type *Ty);

protected:
  virtual Type *remapScalar(PointerType *PT) = 0;
  virtual Type *remapVector(VectorType *VT) = 0;

  const DataLayout &DL;
  unsigned AddrSpace;

public:
  BufferFatPtrTypeLoweringBase(
      const DataLayout &DL, unsigned AddrSpace = AMDGPUAS::BUFFER_FAT_POINTER)
      : DL(DL), AddrSpace(AddrSpace) {}
  Type *remapType(Type *SrcTy) override;
  void clear() { Map.clear(); }
};

/// Remap ptr addrspace(7) to i160 and vector<Nxptr addrspace(7)> to
/// vector<Nxi60> in order to correctly handling loading/storing these values
/// from memory.
class BufferFatPtrToIntTypeMap : public BufferFatPtrTypeLoweringBase {
  using BufferFatPtrTypeLoweringBase::BufferFatPtrTypeLoweringBase;

protected:
  Type *remapScalar(PointerType *PT) override { return DL.getIntPtrType(PT); }
  Type *remapVector(VectorType *VT) override { return DL.getIntPtrType(VT); }
};

/// Remap ptr addrspace(7) to {ptr addrspace(8), i32} (the resource and offset
/// parts of the pointer) so that we can easily rewrite operations on these
/// values that aren't loading them from or storing them to memory.
class BufferFatPtrToStructTypeMap : public BufferFatPtrTypeLoweringBase {
  using BufferFatPtrTypeLoweringBase::BufferFatPtrTypeLoweringBase;

protected:
  Type *remapScalar(PointerType *PT) override;
  Type *remapVector(VectorType *VT) override;
};

/// Remap ptr addrspace(9) to {ptr addrspace(8), i32, i32}: the
/// descriptor, then the byte offset, then the record index.  That order
/// is a register and calling convention choice, not a memory layout;
/// strided pointers in memory still get a diagnostic, so nothing here
/// says where the components sit in bytes.
class BufferStridedPtrToStructTypeMap : public BufferFatPtrTypeLoweringBase {
public:
  BufferStridedPtrToStructTypeMap(const DataLayout &DL)
      : BufferFatPtrTypeLoweringBase(DL, AMDGPUAS::BUFFER_STRIDED_POINTER) {}

protected:
  Type *remapScalar(PointerType *PT) override;
  Type *remapVector(VectorType *VT) override;
};
} // namespace

// This code is adapted from the type remapper in lib/Linker/IRMover.cpp
Type *BufferFatPtrTypeLoweringBase::remapTypeImpl(Type *Ty) {
  Type **Entry = &Map[Ty];
  if (*Entry)
    return *Entry;
  if (auto *PT = dyn_cast<PointerType>(Ty)) {
    if (PT->getAddressSpace() == AddrSpace) {
      return *Entry = remapScalar(PT);
    }
  }
  if (auto *VT = dyn_cast<VectorType>(Ty)) {
    auto *PT = dyn_cast<PointerType>(VT->getElementType());
    if (PT && PT->getAddressSpace() == AddrSpace) {
      return *Entry = remapVector(VT);
    }
    return *Entry = Ty;
  }
  // Whether the type is one that is structurally uniqued - that is, if it is
  // not a named struct (the only kind of type where multiple structurally
  // identical types that have a distinct `Type*`)
  StructType *TyAsStruct = dyn_cast<StructType>(Ty);
  bool IsUniqued = !TyAsStruct || TyAsStruct->isLiteral();
  // Base case for ints, floats, opaque pointers, and so on, which don't
  // require recursion.
  if (Ty->getNumContainedTypes() == 0 && IsUniqued)
    return *Entry = Ty;
  bool Changed = false;
  SmallVector<Type *> ElementTypes(Ty->getNumContainedTypes(), nullptr);
  for (unsigned int I = 0, E = Ty->getNumContainedTypes(); I < E; ++I) {
    Type *OldElem = Ty->getContainedType(I);
    Type *NewElem = remapTypeImpl(OldElem);
    ElementTypes[I] = NewElem;
    Changed |= (OldElem != NewElem);
  }
  // Recursive calls to remapTypeImpl() may have invalidated pointer.
  Entry = &Map[Ty];
  if (!Changed) {
    return *Entry = Ty;
  }
  if (auto *ArrTy = dyn_cast<ArrayType>(Ty))
    return *Entry = ArrayType::get(ElementTypes[0], ArrTy->getNumElements());
  if (auto *FnTy = dyn_cast<FunctionType>(Ty))
    return *Entry = FunctionType::get(ElementTypes[0],
                                      ArrayRef(ElementTypes).slice(1),
                                      FnTy->isVarArg());
  if (auto *STy = dyn_cast<StructType>(Ty)) {
    // Genuine opaque types don't have a remapping.
    if (STy->isOpaque())
      return *Entry = Ty;
    bool IsPacked = STy->isPacked();
    if (IsUniqued)
      return *Entry = StructType::get(Ty->getContext(), ElementTypes, IsPacked);
    SmallString<16> Name(STy->getName());
    STy->setName("");
    return *Entry = StructType::create(Ty->getContext(), ElementTypes, Name,
                                       IsPacked);
  }
  if (auto *TETy = dyn_cast<TargetExtType>(Ty))
    return *Entry = TargetExtType::get(Ty->getContext(), TETy->getName(),
                                       ElementTypes, TETy->int_params());
  llvm_unreachable("Unknown type of type that contains elements");
}

Type *BufferFatPtrTypeLoweringBase::remapType(Type *SrcTy) {
  return remapTypeImpl(SrcTy);
}

Type *BufferFatPtrToStructTypeMap::remapScalar(PointerType *PT) {
  LLVMContext &Ctx = PT->getContext();
  return StructType::get(PointerType::get(Ctx, AMDGPUAS::BUFFER_RESOURCE),
                         IntegerType::get(Ctx, BufferOffsetWidth));
}

Type *BufferFatPtrToStructTypeMap::remapVector(VectorType *VT) {
  ElementCount EC = VT->getElementCount();
  LLVMContext &Ctx = VT->getContext();
  Type *RsrcVec =
      VectorType::get(PointerType::get(Ctx, AMDGPUAS::BUFFER_RESOURCE), EC);
  Type *OffVec = VectorType::get(IntegerType::get(Ctx, BufferOffsetWidth), EC);
  return StructType::get(RsrcVec, OffVec);
}

Type *BufferStridedPtrToStructTypeMap::remapScalar(PointerType *PT) {
  LLVMContext &Ctx = PT->getContext();
  return StructType::get(PointerType::get(Ctx, AMDGPUAS::BUFFER_RESOURCE),
                         IntegerType::get(Ctx, BufferOffsetWidth),
                         IntegerType::get(Ctx, BufferOffsetWidth));
}

Type *BufferStridedPtrToStructTypeMap::remapVector(VectorType *VT) {
  // Vectors of strided pointers get a diagnostic before the remapping
  // runs.  This only has to change the type, so that a vector in a
  // signature doesn't look like a signature with nothing to do.
  ElementCount EC = VT->getElementCount();
  LLVMContext &Ctx = VT->getContext();
  Type *RsrcVec =
      VectorType::get(PointerType::get(Ctx, AMDGPUAS::BUFFER_RESOURCE), EC);
  Type *IntVec = VectorType::get(IntegerType::get(Ctx, BufferOffsetWidth), EC);
  return StructType::get(RsrcVec, IntVec, IntVec);
}

static bool containsBufferStridedPtr(Type *Ty,
                                     SmallPtrSetImpl<Type *> &Seen) {
  if (!Seen.insert(Ty).second)
    return false;
  if (auto *PT = dyn_cast<PointerType>(Ty))
    return PT->getAddressSpace() == AMDGPUAS::BUFFER_STRIDED_POINTER;
  return any_of(Ty->subtypes(), [&](Type *Sub) {
    return containsBufferStridedPtr(Sub, Seen);
  });
}

static bool containsBufferStridedPtr(Type *Ty) {
  SmallPtrSet<Type *, 16> Seen;
  return containsBufferStridedPtr(Ty, Seen);
}

static bool mentionsBufferStridedPtr(Value *V, SmallPtrSetImpl<Value *> &Seen) {
  if (!Seen.insert(V).second)
    return false;
  if (containsBufferStridedPtr(V->getType()))
    return true;
  if (auto *C = dyn_cast<Constant>(V))
    return any_of(C->operands(), [&](const Use &U) {
      return mentionsBufferStridedPtr(U.get(), Seen);
    });
  return false;
}

static bool mentionsBufferStridedPtr(Instruction &I) {
  SmallPtrSet<Value *, 16> Seen;
  return containsBufferStridedPtr(I.getType()) ||
         any_of(I.operands(), [&](const Use &U) {
           return mentionsBufferStridedPtr(U.get(), Seen);
         });
}

// Selection walks every instruction left in a reachable block, including
// dead chains at -O0 or under optnone, so semantic liveness isn't the test.
// Earlier passes removing a dead chain is what lets it compile.
static bool hasLiveBufferStridedUse(Function &F) {
  if ((F.getCallingConv() == CallingConv::AMDGPU_KERNEL ||
       F.getCallingConv() == CallingConv::SPIR_KERNEL) &&
      containsBufferStridedPtr(F.getFunctionType()))
    return true;
  for (BasicBlock *BB : depth_first(&F))
    for (Instruction &I : *BB)
      if (!isa<DbgInfoIntrinsic>(I) && mentionsBufferStridedPtr(I))
        return true;
  return false;
}

// Load-only metadata can't move to an intrinsic call. The verifier rejects
// it there, so translate noundef to a return attribute and drop the rest.
static void copyMemoryMetadata(CallInst *Call, Instruction &I) {
  Call->copyMetadata(I);
  for (unsigned Kind : {LLVMContext::MD_noundef, LLVMContext::MD_nonnull,
                        LLVMContext::MD_align, LLVMContext::MD_dereferenceable,
                        LLVMContext::MD_dereferenceable_or_null,
                        LLVMContext::MD_invariant_group, LLVMContext::MD_captures})
    Call->setMetadata(Kind, nullptr);
  // !invariant.load may only sit on a load or a readonly intrinsic,
  // and the atomic buffer load isn't readonly.
  if (!Call->onlyReadsMemory())
    Call->setMetadata(LLVMContext::MD_invariant_load, nullptr);
  // !range bounds are typed for the access, so they can't follow a
  // vector load that's become an integer call.
  if (Call->getType() != I.getType())
    Call->setMetadata(LLVMContext::MD_range, nullptr);
  if (I.hasMetadata(LLVMContext::MD_noundef) && !Call->getType()->isVoidTy())
    Call->addRetAttr(Attribute::NoUndef);
}

static bool isBufferFatPtrOrVector(Type *Ty) {
  if (auto *PT = dyn_cast<PointerType>(Ty->getScalarType()))
    return PT->getAddressSpace() == AMDGPUAS::BUFFER_FAT_POINTER;
  return false;
}

// True if the type is {ptr addrspace(8), i32} or a struct containing vectors of
// those types. Used to quickly skip instructions we don't need to process.
static bool isSplitFatPtr(Type *Ty) {
  auto *ST = dyn_cast<StructType>(Ty);
  if (!ST)
    return false;
  if (!ST->isLiteral() || ST->getNumElements() != 2)
    return false;
  auto *MaybeRsrc =
      dyn_cast<PointerType>(ST->getElementType(0)->getScalarType());
  auto *MaybeOff =
      dyn_cast<IntegerType>(ST->getElementType(1)->getScalarType());
  return MaybeRsrc && MaybeOff &&
         MaybeRsrc->getAddressSpace() == AMDGPUAS::BUFFER_RESOURCE &&
         MaybeOff->getBitWidth() == BufferOffsetWidth;
}

// True if the result type or any argument types are buffer fat pointers.
static bool isBufferFatPtrConst(Constant *C) {
  Type *T = C->getType();
  return isBufferFatPtrOrVector(T) || any_of(C->operands(), [](const Use &U) {
           return isBufferFatPtrOrVector(U.get()->getType());
         });
}

namespace {
/// Convert [vectors of] buffer fat pointers to integers when they are read from
/// or stored to memory. This ensures that these pointers will have the same
/// memory layout as before they are lowered, even though they will no longer
/// have their previous layout in registers/in the program (they'll be broken
/// down into resource and offset parts). This has the downside of imposing
/// marshalling costs when reading or storing these values, but since placing
/// such pointers into memory is an uncommon operation at best, we feel that
/// this cost is acceptable for better performance in the common case.
class StoreFatPtrsAsIntsAndExpandMemcpyVisitor
    : public InstVisitor<StoreFatPtrsAsIntsAndExpandMemcpyVisitor, bool> {
  BufferFatPtrToIntTypeMap *TypeMap;

  IRBuilder<InstSimplifyFolder> IRB;

  const DataLayout &DL;

  // Used for memcpy() lowering.
  const TargetTransformInfo *TTI;
  ScalarEvolution *SE;

  Value *applyOffset(Value *Ptr, uint64_t Off);
  // Visits each maximal subtree of `Ty` that is fat-ptr-free or is itself a
  // [vector of] fat pointer(s), at its offset in `Ty`'s original layout.
  void forEachAggLeaf(
      Type *Ty, SmallVectorImpl<unsigned> &AggIdxs, uint64_t Off,
      const Twine &Name,
      function_ref<void(Type *LeafTy, Type *IntLeafTy, ArrayRef<unsigned> Idxs,
                        uint64_t Off, const Twine &Name)>
          Visit);

public:
  StoreFatPtrsAsIntsAndExpandMemcpyVisitor(BufferFatPtrToIntTypeMap *TypeMap,
                                           Module &M)
      : TypeMap(TypeMap), IRB(M, InstSimplifyFolder(M.getDataLayout())),
        DL(M.getDataLayout()) {}
  bool processFunction(Function &F, const TargetTransformInfo *TTI,
                       ScalarEvolution *SE);

  bool visitInstruction(Instruction &I) { return false; }
  bool visitAllocaInst(AllocaInst &I);
  bool visitLoadInst(LoadInst &LI);
  bool visitStoreInst(StoreInst &SI);
  bool visitGetElementPtrInst(GetElementPtrInst &I);

  bool visitMemCpyInst(MemCpyInst &MCI);
  bool visitMemMoveInst(MemMoveInst &MMI);
  bool visitMemSetInst(MemSetInst &MSI);
  bool visitMemSetPatternInst(MemSetPatternInst &MSPI);
};
} // namespace

Value *StoreFatPtrsAsIntsAndExpandMemcpyVisitor::applyOffset(Value *Ptr,
                                                             uint64_t Off) {
  // The InstSimplifyFolder gives back `Ptr` itself when `Off` is 0.
  return IRB.CreatePtrAddWithUnsignedOffset(
      Ptr, Off, Ptr->getName() + ".off." + Twine(Off),
      GEPNoWrapFlags::noUnsignedWrap());
}

void StoreFatPtrsAsIntsAndExpandMemcpyVisitor::forEachAggLeaf(
    Type *Ty, SmallVectorImpl<unsigned> &AggIdxs, uint64_t Off,
    const Twine &Name,
    function_ref<void(Type *LeafTy, Type *IntLeafTy, ArrayRef<unsigned> Idxs,
                      uint64_t Off, const Twine &Name)>
        Visit) {
  Type *IntTy = TypeMap->remapType(Ty);
  if (isBufferFatPtrOrVector(Ty) || Ty == IntTy) {
    // Zero-sized leaves ({} or [0 x T]) access no bytes; skip them.
    if (DL.getTypeStoreSize(Ty) != 0)
      Visit(Ty, IntTy, AggIdxs, Off, Name);
    return;
  }
  auto Recurse = [&](unsigned I, Type *ElemTy, uint64_t ElemOff) {
    AggIdxs.push_back(I);
    forEachAggLeaf(ElemTy, AggIdxs, Off + ElemOff, Name + "." + Twine(I),
                   Visit);
    AggIdxs.pop_back();
  };
  if (auto *ST = dyn_cast<StructType>(Ty)) {
    const StructLayout *Layout = DL.getStructLayout(ST);
    for (auto [I, ElemTy, ElemOff] :
         enumerate(ST->elements(), Layout->getMemberOffsets()))
      Recurse(I, ElemTy, ElemOff.getFixedValue());
    return;
  }
  auto *AT = cast<ArrayType>(Ty);
  Type *ElemTy = AT->getElementType();
  uint64_t Stride = DL.getTypeAllocSize(ElemTy).getFixedValue();
  for (unsigned I : seq<unsigned>(AT->getNumElements()))
    Recurse(I, ElemTy, I * Stride);
}

bool StoreFatPtrsAsIntsAndExpandMemcpyVisitor::processFunction(
    Function &F, const TargetTransformInfo *TTI, ScalarEvolution *SE) {
  this->TTI = TTI;
  this->SE = SE;
  bool Changed = false;
  // Process memcpy-like instructions after the main iteration because they can
  // invalidate iterators.
  SmallVector<WeakTrackingVH> CanBecomeLoops;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    if (isa<MemTransferInst, MemSetInst, MemSetPatternInst>(I))
      CanBecomeLoops.push_back(&I);
    else
      Changed |= visit(I);
  }
  for (WeakTrackingVH VH : make_early_inc_range(CanBecomeLoops)) {
    Changed |= visit(cast<Instruction>(VH));
  }
  this->TTI = nullptr;
  this->SE = nullptr;
  return Changed;
}

bool StoreFatPtrsAsIntsAndExpandMemcpyVisitor::visitAllocaInst(AllocaInst &I) {
  Type *Ty = I.getAllocatedType();
  Type *NewTy = TypeMap->remapType(Ty);
  if (Ty == NewTy)
    return false;
  // i160 is smaller than ptr addrspace(7) (24 bytes vs. 32); fall back to a
  // byte array of the original size so sizes computed from Ty stay in bounds.
  TypeSize AllocSize = DL.getTypeAllocSize(Ty);
  if (AllocSize.isFixed() && DL.getTypeAllocSize(NewTy) != AllocSize)
    NewTy = ArrayType::get(IRB.getInt8Ty(), AllocSize.getFixedValue());
  I.setAllocatedType(NewTy);
  return true;
}

bool StoreFatPtrsAsIntsAndExpandMemcpyVisitor::visitGetElementPtrInst(
    GetElementPtrInst &I) {
  Type *Ty = I.getSourceElementType();
  if (Ty == TypeMap->remapType(Ty) && !containsBufferStridedPtr(Ty))
    return false;
  // Lower to a byte offset now, before remapping changes p7's layout (see file
  // header). The strided struct is a register shape rather than a byte
  // layout, so a GEP through a type containing one needs the same
  // treatment even when the GEP itself is in another address space.
  IRB.SetInsertPoint(&I);
  Value *Off = emitGEPOffset(&IRB, DL, &I);
  Value *NewGEP = IRB.CreatePtrAdd(I.getPointerOperand(), Off, I.getName(),
                                   I.getNoWrapFlags());
  I.replaceAllUsesWith(NewGEP);
  I.eraseFromParent();
  return true;
}

bool StoreFatPtrsAsIntsAndExpandMemcpyVisitor::visitLoadInst(LoadInst &LI) {
  Type *Ty = LI.getType();
  Type *IntTy = TypeMap->remapType(Ty);
  if (Ty == IntTy)
    return false;

  IRB.SetInsertPoint(&LI);
  if (!isBufferFatPtrOrVector(Ty)) {
    // i160 has the same 20-byte store size as p7, so loading each leaf at
    // its original-layout offset accesses the same bytes as the unlowered load.
    Value *Agg = PoisonValue::get(Ty);
    AAMDNodes AATags = LI.getAAMetadata();
    SmallVector<unsigned> AggIdxs;
    forEachAggLeaf(
        Ty, AggIdxs, 0, LI.getName(),
        [&](Type *LeafTy, Type *IntLeafTy, ArrayRef<unsigned> Idxs,
            uint64_t Off, const Twine &Name) {
          Value *Ptr = applyOffset(LI.getPointerOperand(), Off);
          LoadInst *NewLI = IRB.CreateAlignedLoad(
              IntLeafTy, Ptr, commonAlignment(LI.getAlign(), Off), Name);
          NewLI->setVolatile(LI.isVolatile());
          copyMetadataForLoad(*NewLI, LI);
          NewLI->setAAMetadata(AATags.adjustForAccess(Off, IntLeafTy, DL));
          Value *V = NewLI;
          if (LeafTy != IntLeafTy)
            V = IRB.CreateIntToPtr(NewLI, LeafTy, Name + ".ptr");
          Agg = IRB.CreateInsertValue(Agg, V, Idxs, Name + ".agg");
        });
    LI.replaceAllUsesWith(Agg);
    LI.eraseFromParent();
    return true;
  }
  auto *NLI = cast<LoadInst>(LI.clone());
  NLI->mutateType(IntTy);
  NLI = IRB.Insert(NLI);
  NLI->takeName(&LI);

  Value *CastBack = IRB.CreateIntToPtr(NLI, Ty, NLI->getName() + ".ptr");
  LI.replaceAllUsesWith(CastBack);
  LI.eraseFromParent();
  return true;
}

bool StoreFatPtrsAsIntsAndExpandMemcpyVisitor::visitStoreInst(StoreInst &SI) {
  Value *V = SI.getValueOperand();
  Type *Ty = V->getType();
  Type *IntTy = TypeMap->remapType(Ty);
  if (Ty == IntTy)
    return false;

  IRB.SetInsertPoint(&SI);
  if (!isBufferFatPtrOrVector(Ty)) {
    // Store each leaf at its byte offset in the original layout; see
    // visitLoadInst.
    AAMDNodes AATags = SI.getAAMetadata();
    SmallVector<unsigned> AggIdxs;
    forEachAggLeaf(
        Ty, AggIdxs, 0, V->getName(),
        [&](Type *LeafTy, Type *IntLeafTy, ArrayRef<unsigned> Idxs,
            uint64_t Off, const Twine &Name) {
          Value *Leaf = IRB.CreateExtractValue(V, Idxs, Name);
          if (LeafTy != IntLeafTy)
            Leaf = IRB.CreatePtrToInt(Leaf, IntLeafTy, Name + ".int");
          auto *NewSI = cast<StoreInst>(SI.clone());
          NewSI->setAlignment(commonAlignment(SI.getAlign(), Off));
          NewSI->setOperand(0, Leaf);
          NewSI->setOperand(1, applyOffset(SI.getPointerOperand(), Off));
          // Each leaf covers only part of the original assignment.
          NewSI->setMetadata(LLVMContext::MD_DIAssignID, nullptr);
          IRB.Insert(NewSI);
          NewSI->setAAMetadata(AATags.adjustForAccess(Off, IntLeafTy, DL));
        });
    SI.eraseFromParent();
    return true;
  }
  Value *IntV = IRB.CreatePtrToInt(V, IntTy, V->getName() + ".int");
  for (auto *Dbg : at::getDVRAssignmentMarkers(&SI))
    Dbg->setRawLocation(ValueAsMetadata::get(IntV));

  SI.setOperand(0, IntV);
  return true;
}

bool StoreFatPtrsAsIntsAndExpandMemcpyVisitor::visitMemCpyInst(
    MemCpyInst &MCI) {
  // TODO: Allow memcpy.p7.p3 as a synonym for the direct-to-LDS copy, which'll
  // need loop expansion here.
  if (MCI.getSourceAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER &&
      MCI.getDestAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER)
    return false;
  llvm::expandMemCpyAsLoop(&MCI, *TTI, SE);
  MCI.eraseFromParent();
  return true;
}

bool StoreFatPtrsAsIntsAndExpandMemcpyVisitor::visitMemMoveInst(
    MemMoveInst &MMI) {
  if (MMI.getSourceAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER &&
      MMI.getDestAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER)
    return false;
  reportFatalUsageError(
      "memmove() on buffer descriptors is not implemented because pointer "
      "comparison on buffer descriptors isn't implemented\n");
}

bool StoreFatPtrsAsIntsAndExpandMemcpyVisitor::visitMemSetInst(
    MemSetInst &MSI) {
  if (MSI.getDestAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER)
    return false;
  llvm::expandMemSetAsLoop(&MSI, *TTI);
  MSI.eraseFromParent();
  return true;
}

bool StoreFatPtrsAsIntsAndExpandMemcpyVisitor::visitMemSetPatternInst(
    MemSetPatternInst &MSPI) {
  if (MSPI.getDestAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER)
    return false;
  llvm::expandMemSetPatternAsLoop(&MSPI, *TTI);
  MSPI.eraseFromParent();
  return true;
}

namespace {
/// Convert loads/stores of types that the buffer intrinsics can't handle into
/// one ore more such loads/stores that consist of legal types.
///
/// Do this by
/// 1. Recursing into structs (and arrays that don't share a memory layout with
/// vectors) since the intrinsics can't handle complex types.
/// 2. Converting arrays of non-aggregate, byte-sized types into their
/// corresponding vectors
/// 3. Bitcasting unsupported types, namely overly-long scalars and byte
/// vectors, into vectors of supported types.
/// 4. Splitting up excessively long reads/writes into multiple operations.
///
/// Note that this doesn't handle complex data strucures, but, in the future,
/// the aggregate load splitter from SROA could be refactored to allow for that
/// case.
///
/// Note that, if we can prove that the initial value of the pointer offset is 0
/// and that the load/store won't wrap from the left or won't have bounds checks
/// that straddle a word boundary, we can emit some of the strict bounds
/// checking pessimizations even in strict OOB mode, and we attempt to do so.
class LegalizeBufferContentTypesVisitor
    : public InstVisitor<LegalizeBufferContentTypesVisitor, bool> {
  friend class InstVisitor<LegalizeBufferContentTypesVisitor, bool>;

  IRBuilder<InstSimplifyFolder> IRB;

  const DataLayout &DL;

  ScalarEvolution *SE = nullptr;

  // Map base (non-GEP'd) pointers to the number of records they have, if known.
  // If a pointer is known to have a starting offset of 0 but it wasn't known to
  // have a number of records (ex. it was `addrspacecast` from a buffer
  // resource), it will be present in this map, but the key will be null.
  // Otherwise, there will be no map entry.
  ValueToValueMapTy ZeroBasePointerToNumRecords;

  // Subtarget info, needed for determining what cache control bits to set.
  const TargetMachine *TM;
  const GCNSubtarget *ST = nullptr;

  /// If T is [N x U], where U is a scalar type, return the vector type
  /// <N x U>, otherwise, return T.
  Type *scalarArrayTypeAsVector(Type *MaybeArrayType);
  Value *arrayToVector(Value *V, Type *TargetType, const Twine &Name);
  Value *vectorToArray(Value *V, Type *OrigType, const Twine &Name);

  /// Analyze how a given buffer access could be out of bounds. Used to optimize
  /// the strict splitting used in strict bounds checking mode.
  struct OobProperties {
    // Offset is far enough from all-1s that we won't get wrapping around to 0.
    bool NoWrapFromMax = false;
    // Offset is either entirely in-bounds or entirely out of bounds.
    bool NoPartialOOB = false;

    OobProperties() = delete;
    // Needed for some Clangs.
    OobProperties(bool NoWrapFromMax, bool NoPartialOOB)
        : NoWrapFromMax(NoWrapFromMax), NoPartialOOB(NoPartialOOB) {}
  };
  OobProperties analyzeOobProperties(Value *Ptr, Type *Ty, uint64_t ByteOffset);

  /// Break up the loads of a struct into the loads of its components

  /// Convert a vector or scalar type that can't be operated on by buffer
  /// intrinsics to one that would be legal through bitcasts and/or truncation.
  /// Uses the wider of i32, i16, or i8 where possible, clamping to the maximum
  /// allowed width under the alignment rules and subtarget flags.
  Type *legalNonAggregateForMemOp(Type *T, uint64_t MaxWidth);
  Value *makeLegalNonAggregate(Value *V, Type *TargetType, const Twine &Name);
  Value *makeIllegalNonAggregate(Value *V, Type *OrigType, const Twine &Name);

  struct VecSlice {
    uint64_t Index = 0;
    uint64_t Length = 0;
    VecSlice() = delete;
    // Needed for some Clangs
    VecSlice(uint64_t Index, uint64_t Length) : Index(Index), Length(Length) {}
  };
  /// Return the [index, length] pairs into which `T` needs to be cut to form
  /// legal buffer load or store operations. Clears `Slices`. Creates an empty
  /// `Slices` for non-vector inputs and creates one slice if no slicing will be
  /// needed. No slice may be larger than `MaxWidth`.
  void getVecSlices(Type *T, uint64_t MaxWidth,
                    SmallVectorImpl<VecSlice> &Slices);

  Value *extractSlice(Value *Vec, VecSlice S, const Twine &Name);
  Value *insertSlice(Value *Whole, Value *Part, VecSlice S, const Twine &Name);

  /// In most cases, return `LegalType`. However, when given an input that would
  /// normally be a legal type for the buffer intrinsics to return but that
  /// isn't hooked up through SelectionDAG, return a type of the same width that
  /// can be used with the relevant intrinsics. Specifically, handle the cases:
  /// - <1 x T> => T for all T
  /// - <N x i8> <=> i16, i32, 2xi32, 4xi32 (as needed)
  /// - <N x T> where T is under 32 bits and the total size is 96 bits <=> <3 x
  /// i32>
  Type *intrinsicTypeFor(Type *LegalType);

  bool visitLoadImpl(LoadInst &OrigLI, Type *PartType,
                     SmallVectorImpl<uint32_t> &AggIdxs, uint64_t AggByteOffset,
                     Value *&Result, const Twine &Name);
  /// Return value is (Changed, ModifiedInPlace)
  std::pair<bool, bool> visitStoreImpl(StoreInst &OrigSI, Type *PartType,
                                       SmallVectorImpl<uint32_t> &AggIdxs,
                                       uint64_t AggByteOffset,
                                       const Twine &Name);

  bool visitInstruction(Instruction &I) { return false; }
  bool visitLoadInst(LoadInst &LI);
  bool visitStoreInst(StoreInst &SI);

  // Record base pointer data and num_records (if known).
  bool visitIntrinsicInst(IntrinsicInst &II);
  bool visitAddrSpaceCastInst(AddrSpaceCastInst &ASCI);

public:
  LegalizeBufferContentTypesVisitor(Module &M, const TargetMachine *TM)
      : IRB(M, InstSimplifyFolder(M.getDataLayout())), DL(M.getDataLayout()),
        TM(TM) {}
  bool processFunction(Function &F, ScalarEvolution *SE);
};
} // namespace

Type *LegalizeBufferContentTypesVisitor::scalarArrayTypeAsVector(Type *T) {
  ArrayType *AT = dyn_cast<ArrayType>(T);
  if (!AT)
    return T;
  Type *ET = AT->getElementType();
  if (!ET->isSingleValueType() || isa<VectorType>(ET))
    reportFatalUsageError("loading non-scalar arrays from buffer fat pointers "
                          "should have recursed");
  if (!DL.typeSizeEqualsStoreSize(AT))
    reportFatalUsageError(
        "loading padded arrays from buffer fat pinters should have recursed");
  return FixedVectorType::get(ET, AT->getNumElements());
}

Value *LegalizeBufferContentTypesVisitor::arrayToVector(Value *V,
                                                        Type *TargetType,
                                                        const Twine &Name) {
  Value *VectorRes = PoisonValue::get(TargetType);
  auto *VT = cast<FixedVectorType>(TargetType);
  unsigned EC = VT->getNumElements();
  for (auto I : iota_range<unsigned>(0, EC, /*Inclusive=*/false)) {
    Value *Elem = IRB.CreateExtractValue(V, I, Name + ".elem." + Twine(I));
    VectorRes = IRB.CreateInsertElement(VectorRes, Elem, I,
                                        Name + ".as.vec." + Twine(I));
  }
  return VectorRes;
}

Value *LegalizeBufferContentTypesVisitor::vectorToArray(Value *V,
                                                        Type *OrigType,
                                                        const Twine &Name) {
  Value *ArrayRes = PoisonValue::get(OrigType);
  ArrayType *AT = cast<ArrayType>(OrigType);
  unsigned EC = AT->getNumElements();
  for (auto I : iota_range<unsigned>(0, EC, /*Inclusive=*/false)) {
    Value *Elem = IRB.CreateExtractElement(V, I, Name + ".elem." + Twine(I));
    ArrayRes = IRB.CreateInsertValue(ArrayRes, Elem, I,
                                     Name + ".as.array." + Twine(I));
  }
  return ArrayRes;
}

LegalizeBufferContentTypesVisitor::OobProperties
LegalizeBufferContentTypesVisitor::analyzeOobProperties(Value *Ptr, Type *Ty,
                                                        uint64_t ByteOffset) {
  OobProperties Result(false, false);

  if (ST->hasRelaxedBufferOOBMode())
    return OobProperties(true, true);

  // The analysis below compares a byte offset against num_records. That
  // field counts records, not bytes, for a strided pointer, and the
  // relevant bound for the offset is the stride in the descriptor, which
  // usually isn't known here. Keep the strict splitting.
  if (Ptr->getType()->getPointerAddressSpace() ==
      AMDGPUAS::BUFFER_STRIDED_POINTER)
    return Result;

  if (!SE)
    return Result;
  if (!SE->isSCEVable(Ptr->getType()))
    return Result;
  const SCEV *PtrOp = SE->getSCEV(Ptr);
  if (ByteOffset > 0)
    PtrOp = SE->getAddExpr(PtrOp, SE->getConstant(IRB.getInt32(ByteOffset)));
  const auto *PtrBase = dyn_cast<SCEVUnknown>(SE->getPointerBase(PtrOp));
  if (!PtrBase)
    return Result;
  Value *PtrBaseVal = PtrBase->getValue();
  // We don't know if the offset field started at 0, so there's no safe analysis
  // we can do. If it weren't for the fact that nuw / inbounds / ... are
  // properties of the pointer, we might be able to use hem, but loads where the
  // address computation for sub-parts of the loaded type wraps the address
  // space are explicitly in scope here so there's not much we can do inside
  // functions that can't "see" the fat pointer creation.
  auto NumRecordsIfKnown = ZeroBasePointerToNumRecords.find(PtrBaseVal);
  if (NumRecordsIfKnown == ZeroBasePointerToNumRecords.end())
    return Result;

  unsigned TypeSize = DL.getTypeStoreSize(Ty).getKnownMinValue();
  const SCEV *PtrDiff = SE->getMinusSCEV(PtrOp, PtrBase);
  APInt MaxNoWrapOffset = APInt::getAllOnes(BufferOffsetWidth) - TypeSize;
  if (SE->isKnownNonNegative(PtrDiff) ||
      SE->getUnsignedRangeMax(PtrDiff).ule(MaxNoWrapOffset))
    Result.NoWrapFromMax = true;

  // If we know that the pointer is zero-based but not what its upper bound is,
  // we'll need to split up underaligned loads of small types.
  if (!NumRecordsIfKnown->second)
    return Result;
  const SCEV *NumRecords = SE->getSCEV(NumRecordsIfKnown->second);

  // We'll normalize all bounds to the num_records width on the hardware.
  std::optional<unsigned> MaybeNumRecordsWidth =
      ST->getBufferResourceNumRecordsWidth();
  if (!MaybeNumRecordsWidth)
    return Result;
  unsigned NumRecordsWidth = *MaybeNumRecordsWidth;
  Type *NumRecordsTy = IRB.getIntNTy(NumRecordsWidth);
  // Compare in i64 so wraparound is visible as a negative.
  Type *CompareTy = IRB.getInt64Ty();
  const SCEV *Bound = SE->getNoopOrZeroExtend(
      SE->getTruncateOrZeroExtend(NumRecords, NumRecordsTy), CompareTy);

  // All-1s is (per ISA or as a consequence of the bounds check rules, depending
  // on architecture) no bounds check.
  if (Bound == SE->getConstant(APInt::getMaxValue(NumRecordsWidth)
                                   .zext(CompareTy->getIntegerBitWidth())))
    Result.NoPartialOOB = true;

  const SCEV *BoundsDiff =
      SE->getMinusSCEV(Bound, SE->getNoopOrZeroExtend(PtrDiff, CompareTy));

  if (SE->getSignedRangeMin(BoundsDiff).sge(TypeSize) ||
      SE->isKnownNonPositive(BoundsDiff))
    Result.NoPartialOOB = true;
  return Result;
}

Type *LegalizeBufferContentTypesVisitor::legalNonAggregateForMemOp(
    Type *T, uint64_t MaxWidth) {
  TypeSize Size = DL.getTypeStoreSizeInBits(T);
  // Implicitly zero-extend to the next byte if needed.
  if (!DL.typeSizeEqualsStoreSize(T))
    T = IRB.getIntNTy(Size.getFixedValue());
  Type *ElemTy = T->getScalarType();
  if (isa<PointerType, ScalableVectorType>(ElemTy)) {
    // Pointers are always big enough, and we'll let scalable vectors through to
    // fail in codegen.
    return T;
  }
  unsigned ElemSize = DL.getTypeSizeInBits(ElemTy).getFixedValue();
  if (isPowerOf2_32(ElemSize) && ElemSize >= 16 && ElemSize <= MaxWidth) {
    // [vectors of] anything that's 16/32/64/128 bits can be cast and split into
    // legal buffer operations, except that we might need to cut them into
    // smaller values if we're not allowed to do unaligned vector loads.
    return T;
  }
  Type *BestVectorElemType = nullptr;
  if (Size.isKnownMultipleOf(32) && MaxWidth >= 32)
    BestVectorElemType = IRB.getInt32Ty();
  else if (Size.isKnownMultipleOf(16) && MaxWidth >= 16)
    BestVectorElemType = IRB.getInt16Ty();
  else
    BestVectorElemType = IRB.getInt8Ty();
  unsigned NumCastElems =
      Size.getFixedValue() / BestVectorElemType->getIntegerBitWidth();
  if (NumCastElems == 1)
    return BestVectorElemType;
  return FixedVectorType::get(BestVectorElemType, NumCastElems);
}

Value *LegalizeBufferContentTypesVisitor::makeLegalNonAggregate(
    Value *V, Type *TargetType, const Twine &Name) {
  Type *SourceType = V->getType();
  TypeSize SourceSize = DL.getTypeSizeInBits(SourceType);
  TypeSize TargetSize = DL.getTypeSizeInBits(TargetType);
  if (SourceSize != TargetSize) {
    Type *ShortScalarTy = IRB.getIntNTy(SourceSize.getFixedValue());
    Type *ByteScalarTy = IRB.getIntNTy(TargetSize.getFixedValue());
    Value *AsScalar = IRB.CreateBitCast(V, ShortScalarTy, Name + ".as.scalar");
    Value *Zext = IRB.CreateZExt(AsScalar, ByteScalarTy, Name + ".zext");
    V = Zext;
    SourceType = ByteScalarTy;
  }
  return IRB.CreateBitCast(V, TargetType, Name + ".legal");
}

Value *LegalizeBufferContentTypesVisitor::makeIllegalNonAggregate(
    Value *V, Type *OrigType, const Twine &Name) {
  Type *LegalType = V->getType();
  TypeSize LegalSize = DL.getTypeSizeInBits(LegalType);
  TypeSize OrigSize = DL.getTypeSizeInBits(OrigType);
  if (LegalSize != OrigSize) {
    Type *ShortScalarTy = IRB.getIntNTy(OrigSize.getFixedValue());
    Type *ByteScalarTy = IRB.getIntNTy(LegalSize.getFixedValue());
    Value *AsScalar = IRB.CreateBitCast(V, ByteScalarTy, Name + ".bytes.cast");
    Value *Trunc = IRB.CreateTrunc(AsScalar, ShortScalarTy, Name + ".trunc");
    return IRB.CreateBitCast(Trunc, OrigType, Name + ".orig");
  }
  return IRB.CreateBitCast(V, OrigType, Name + ".real.ty");
}

Type *LegalizeBufferContentTypesVisitor::intrinsicTypeFor(Type *LegalType) {
  auto *VT = dyn_cast<FixedVectorType>(LegalType);
  if (!VT)
    return LegalType;
  Type *ET = VT->getElementType();
  // Explicitly return the element type of 1-element vectors because the
  // underlying intrinsics don't like <1 x T> even though it's a synonym for T.
  if (VT->getNumElements() == 1)
    return ET;
  if (DL.getTypeSizeInBits(LegalType) == 96 && DL.getTypeSizeInBits(ET) < 32)
    return FixedVectorType::get(IRB.getInt32Ty(), 3);
  if (ET->isIntegerTy(8)) {
    switch (VT->getNumElements()) {
    default:
      return LegalType; // Let it crash later
    case 1:
      return IRB.getInt8Ty();
    case 2:
      return IRB.getInt16Ty();
    case 4:
      return IRB.getInt32Ty();
    case 8:
      return FixedVectorType::get(IRB.getInt32Ty(), 2);
    case 16:
      return FixedVectorType::get(IRB.getInt32Ty(), 4);
    }
  }
  return LegalType;
}

void LegalizeBufferContentTypesVisitor::getVecSlices(
    Type *T, uint64_t MaxWidth, SmallVectorImpl<VecSlice> &Slices) {
  Slices.clear();
  auto *VT = dyn_cast<FixedVectorType>(T);
  if (!VT)
    return;

  uint64_t ElemBitWidth =
      DL.getTypeSizeInBits(VT->getElementType()).getFixedValue();

  uint64_t ElemsPer4Words = 128 / ElemBitWidth;
  uint64_t ElemsPer2Words = ElemsPer4Words / 2;
  uint64_t ElemsPerWord = ElemsPer2Words / 2;
  uint64_t ElemsPerShort = ElemsPerWord / 2;
  uint64_t ElemsPerByte = ElemsPerShort / 2;
  // If the elements evenly pack into 32-bit words, we can use 3-word stores,
  // such as for <6 x bfloat> or <3 x i32>, but we can't dot his for, for
  // example, <3 x i64>, since that's not slicing.
  uint64_t ElemsPer3Words = ElemsPerWord * 3;

  uint64_t TotalElems = VT->getNumElements();
  uint64_t Index = 0;
  auto TrySlice = [&](unsigned MaybeLen, unsigned Width) {
    if (MaybeLen > 0 && Width <= MaxWidth && Index + MaybeLen <= TotalElems) {
      VecSlice Slice{/*Index=*/Index, /*Length=*/MaybeLen};
      Slices.push_back(Slice);
      Index += MaybeLen;
      return true;
    }
    return false;
  };
  while (Index < TotalElems) {
    if (TrySlice(ElemsPer4Words, 128) || TrySlice(ElemsPer3Words, 96) ||
        TrySlice(ElemsPer2Words, 64) || TrySlice(ElemsPerWord, 32) ||
        TrySlice(ElemsPerShort, 16) || TrySlice(ElemsPerByte, 8))
      continue;
    // A vector of pointers can't be cut below one pointer, however
    // narrow the alignment wants the accesses to be, and scalars
    // aren't split for strict bounds checking anyway. Take one at a
    // time rather than looping here forever.
    Slices.push_back(VecSlice{/*Index=*/Index, /*Length=*/1});
    ++Index;
  }
}

Value *LegalizeBufferContentTypesVisitor::extractSlice(Value *Vec, VecSlice S,
                                                       const Twine &Name) {
  auto *VecVT = dyn_cast<FixedVectorType>(Vec->getType());
  if (!VecVT)
    return Vec;
  if (S.Length == VecVT->getNumElements() && S.Index == 0)
    return Vec;
  if (S.Length == 1)
    return IRB.CreateExtractElement(Vec, S.Index,
                                    Name + ".slice." + Twine(S.Index));
  SmallVector<int> Mask = llvm::to_vector(
      llvm::iota_range<int>(S.Index, S.Index + S.Length, /*Inclusive=*/false));
  return IRB.CreateShuffleVector(Vec, Mask, Name + ".slice." + Twine(S.Index));
}

Value *LegalizeBufferContentTypesVisitor::insertSlice(Value *Whole, Value *Part,
                                                      VecSlice S,
                                                      const Twine &Name) {
  auto *WholeVT = dyn_cast<FixedVectorType>(Whole->getType());
  if (!WholeVT)
    return Part;
  if (S.Length == WholeVT->getNumElements() && S.Index == 0)
    return Part;
  if (S.Length == 1) {
    return IRB.CreateInsertElement(Whole, Part, S.Index,
                                   Name + ".slice." + Twine(S.Index));
  }
  int NumElems = cast<FixedVectorType>(Whole->getType())->getNumElements();

  // Extend the slice with poisons to make the main shufflevector happy.
  SmallVector<int> ExtPartMask(NumElems, -1);
  for (auto [I, E] : llvm::enumerate(
           MutableArrayRef<int>(ExtPartMask).take_front(S.Length))) {
    E = I;
  }
  Value *ExtPart = IRB.CreateShuffleVector(Part, ExtPartMask,
                                           Name + ".ext." + Twine(S.Index));

  SmallVector<int> Mask =
      llvm::to_vector(llvm::iota_range<int>(0, NumElems, /*Inclusive=*/false));
  for (auto [I, E] :
       llvm::enumerate(MutableArrayRef<int>(Mask).slice(S.Index, S.Length)))
    E = I + NumElems;
  return IRB.CreateShuffleVector(Whole, ExtPart, Mask,
                                 Name + ".parts." + Twine(S.Index));
}

bool LegalizeBufferContentTypesVisitor::visitLoadImpl(
    LoadInst &OrigLI, Type *PartType, SmallVectorImpl<uint32_t> &AggIdxs,
    uint64_t AggByteOff, Value *&Result, const Twine &Name) {
  if (auto *ST = dyn_cast<StructType>(PartType)) {
    const StructLayout *Layout = DL.getStructLayout(ST);
    bool Changed = false;
    for (auto [I, ElemTy, Offset] :
         llvm::enumerate(ST->elements(), Layout->getMemberOffsets())) {
      AggIdxs.push_back(I);
      Changed |= visitLoadImpl(OrigLI, ElemTy, AggIdxs,
                               AggByteOff + Offset.getFixedValue(), Result,
                               Name + "." + Twine(I));
      AggIdxs.pop_back();
    }
    return Changed;
  }
  if (auto *AT = dyn_cast<ArrayType>(PartType)) {
    Type *ElemTy = AT->getElementType();
    if (!ElemTy->isSingleValueType() || !DL.typeSizeEqualsStoreSize(ElemTy) ||
        ElemTy->isVectorTy()) {
      TypeSize ElemAllocSize = DL.getTypeAllocSize(ElemTy);
      bool Changed = false;
      for (auto I : llvm::iota_range<uint32_t>(0, AT->getNumElements(),
                                               /*Inclusive=*/false)) {
        AggIdxs.push_back(I);
        Changed |= visitLoadImpl(OrigLI, ElemTy, AggIdxs,
                                 AggByteOff + I * ElemAllocSize.getFixedValue(),
                                 Result, Name + Twine(I));
        AggIdxs.pop_back();
      }
      return Changed;
    }
  }

  // Typical case

  Align PartAlign = commonAlignment(OrigLI.getAlign(), AggByteOff);
  Type *ArrayAsVecType = scalarArrayTypeAsVector(PartType);
  OobProperties OobProps =
      analyzeOobProperties(OrigLI.getPointerOperand(), PartType, AggByteOff);
  uint64_t MaxWidth = ST->getMaxBufferIntrinsicWidth(
      DL, ArrayAsVecType, PartAlign, OobProps.NoWrapFromMax,
      OobProps.NoPartialOOB);
  Type *LegalType = legalNonAggregateForMemOp(ArrayAsVecType, MaxWidth);

  SmallVector<VecSlice> Slices;
  getVecSlices(LegalType, MaxWidth, Slices);
  bool HasSlices = Slices.size() > 1;
  bool IsAggPart = !AggIdxs.empty();
  Value *LoadsRes;
  if (!HasSlices && !IsAggPart) {
    Type *LoadableType = intrinsicTypeFor(LegalType);
    if (LoadableType == PartType)
      return false;

    IRB.SetInsertPoint(&OrigLI);
    auto *NLI = cast<LoadInst>(OrigLI.clone());
    NLI->mutateType(LoadableType);
    NLI = IRB.Insert(NLI);
    NLI->setName(Name + ".loadable");

    LoadsRes = IRB.CreateBitCast(NLI, LegalType, Name + ".from.loadable");
  } else {
    IRB.SetInsertPoint(&OrigLI);
    LoadsRes = PoisonValue::get(LegalType);
    Value *OrigPtr = OrigLI.getPointerOperand();
    // If we're needing to spill something into more than one load, its legal
    // type will be a vector (ex. an i256 load will have LegalType = <8 x i32>).
    // But if we're already a scalar (which can happen if we're splitting up a
    // struct), the element type will be the legal type itself.
    Type *ElemType = LegalType->getScalarType();
    unsigned ElemBytes = DL.getTypeStoreSize(ElemType);
    AAMDNodes AANodes = OrigLI.getAAMetadata();
    if (IsAggPart && Slices.empty())
      Slices.push_back(VecSlice{/*Index=*/0, /*Length=*/1});
    for (VecSlice S : Slices) {
      Type *SliceType =
          S.Length != 1 ? FixedVectorType::get(ElemType, S.Length) : ElemType;
      int64_t ByteOffset = AggByteOff + S.Index * ElemBytes;
      // You can't reasonably expect loads to wrap around the edge of memory.
      Value *NewPtr = IRB.CreateGEP(
          IRB.getInt8Ty(), OrigLI.getPointerOperand(), IRB.getInt32(ByteOffset),
          OrigPtr->getName() + ".off.ptr." + Twine(ByteOffset),
          ST->hasRelaxedBufferOOBMode() ? GEPNoWrapFlags::noUnsignedWrap()
                                        : GEPNoWrapFlags::none());
      Type *LoadableType = intrinsicTypeFor(SliceType);
      LoadInst *NewLI = IRB.CreateAlignedLoad(
          LoadableType, NewPtr, commonAlignment(OrigLI.getAlign(), ByteOffset),
          Name + ".off." + Twine(ByteOffset));
      copyMetadataForLoad(*NewLI, OrigLI);
      NewLI->setAAMetadata(
          AANodes.adjustForAccess(ByteOffset, LoadableType, DL));
      NewLI->setAtomic(OrigLI.getOrdering(), OrigLI.getSyncScopeID());
      NewLI->setVolatile(OrigLI.isVolatile());
      Value *Loaded = IRB.CreateBitCast(NewLI, SliceType,
                                        NewLI->getName() + ".from.loadable");
      LoadsRes = insertSlice(LoadsRes, Loaded, S, Name);
    }
  }
  if (LegalType != ArrayAsVecType)
    LoadsRes = makeIllegalNonAggregate(LoadsRes, ArrayAsVecType, Name);
  if (ArrayAsVecType != PartType)
    LoadsRes = vectorToArray(LoadsRes, PartType, Name);

  if (IsAggPart)
    Result = IRB.CreateInsertValue(Result, LoadsRes, AggIdxs, Name);
  else
    Result = LoadsRes;
  return true;
}

bool LegalizeBufferContentTypesVisitor::visitLoadInst(LoadInst &LI) {
  // An atomic has to stay one access.  Splitting an underaligned or
  // subword vector the way a plain load is split would keep the
  // bounds-check behavior and lose the atomicity, so the strided
  // lowering bitcasts those to an integer instead.
  if (LI.getPointerAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER &&
      !(LI.getPointerAddressSpace() == AMDGPUAS::BUFFER_STRIDED_POINTER &&
        !LI.isAtomic()))
    return false;

  SmallVector<uint32_t> AggIdxs;
  Type *OrigType = LI.getType();
  Value *Result = PoisonValue::get(OrigType);
  bool Changed = visitLoadImpl(LI, OrigType, AggIdxs, 0, Result, LI.getName());
  if (!Changed)
    return false;
  Result->takeName(&LI);
  LI.replaceAllUsesWith(Result);
  LI.eraseFromParent();
  return Changed;
}

std::pair<bool, bool> LegalizeBufferContentTypesVisitor::visitStoreImpl(
    StoreInst &OrigSI, Type *PartType, SmallVectorImpl<uint32_t> &AggIdxs,
    uint64_t AggByteOff, const Twine &Name) {
  if (auto *ST = dyn_cast<StructType>(PartType)) {
    const StructLayout *Layout = DL.getStructLayout(ST);
    bool Changed = false;
    for (auto [I, ElemTy, Offset] :
         llvm::enumerate(ST->elements(), Layout->getMemberOffsets())) {
      AggIdxs.push_back(I);
      Changed |= visitStoreImpl(OrigSI, ElemTy, AggIdxs,
                                AggByteOff + Offset.getFixedValue(),
                                Name + "." + Twine(I))
                     .first;
      AggIdxs.pop_back();
    }
    return std::make_pair(Changed, /*ModifiedInPlace=*/false);
  }
  if (auto *AT = dyn_cast<ArrayType>(PartType)) {
    Type *ElemTy = AT->getElementType();
    if (!ElemTy->isSingleValueType() || !DL.typeSizeEqualsStoreSize(ElemTy) ||
        ElemTy->isVectorTy()) {
      TypeSize ElemAllocSize = DL.getTypeAllocSize(ElemTy);
      bool Changed = false;
      for (auto I : llvm::iota_range<uint32_t>(0, AT->getNumElements(),
                                               /*Inclusive=*/false)) {
        AggIdxs.push_back(I);
        Changed |=
            visitStoreImpl(OrigSI, ElemTy, AggIdxs,
                           AggByteOff + I * ElemAllocSize.getFixedValue(),
                           Name + Twine(I))
                .first;
        AggIdxs.pop_back();
      }
      return std::make_pair(Changed, /*ModifiedInPlace=*/false);
    }
  }

  Value *OrigData = OrigSI.getValueOperand();
  Value *NewData = OrigData;

  bool IsAggPart = !AggIdxs.empty();
  if (IsAggPart)
    NewData = IRB.CreateExtractValue(NewData, AggIdxs, Name);

  Type *ArrayAsVecType = scalarArrayTypeAsVector(PartType);
  if (ArrayAsVecType != PartType) {
    NewData = arrayToVector(NewData, ArrayAsVecType, Name);
  }

  Align PartAlign = commonAlignment(OrigSI.getAlign(), AggByteOff);
  OobProperties OobProps =
      analyzeOobProperties(OrigSI.getPointerOperand(), PartType, AggByteOff);
  uint64_t MaxWidth = ST->getMaxBufferIntrinsicWidth(
      DL, ArrayAsVecType, PartAlign, OobProps.NoWrapFromMax,
      OobProps.NoPartialOOB);
  Type *LegalType = legalNonAggregateForMemOp(ArrayAsVecType, MaxWidth);
  if (LegalType != ArrayAsVecType) {
    NewData = makeLegalNonAggregate(NewData, LegalType, Name);
  }

  SmallVector<VecSlice> Slices;
  getVecSlices(LegalType, MaxWidth, Slices);
  bool NeedToSplit = Slices.size() > 1 || IsAggPart;
  if (!NeedToSplit) {
    Type *StorableType = intrinsicTypeFor(LegalType);
    if (StorableType == PartType)
      return std::make_pair(/*Changed=*/false, /*ModifiedInPlace=*/false);
    NewData = IRB.CreateBitCast(NewData, StorableType, Name + ".storable");
    OrigSI.setOperand(0, NewData);
    return std::make_pair(/*Changed=*/true, /*ModifiedInPlace=*/true);
  }

  Value *OrigPtr = OrigSI.getPointerOperand();
  Type *ElemType = LegalType->getScalarType();
  if (IsAggPart && Slices.empty())
    Slices.push_back(VecSlice{/*Index=*/0, /*Length=*/1});
  unsigned ElemBytes = DL.getTypeStoreSize(ElemType);
  AAMDNodes AANodes = OrigSI.getAAMetadata();
  for (VecSlice S : Slices) {
    Type *SliceType =
        S.Length != 1 ? FixedVectorType::get(ElemType, S.Length) : ElemType;
    int64_t ByteOffset = AggByteOff + S.Index * ElemBytes;
    Value *NewPtr = IRB.CreateGEP(
        IRB.getInt8Ty(), OrigPtr, IRB.getInt32(ByteOffset),
        OrigPtr->getName() + ".part." + Twine(S.Index),
        ST->hasRelaxedBufferOOBMode() ? GEPNoWrapFlags::noUnsignedWrap()
                                      : GEPNoWrapFlags::none());
    Value *DataSlice = extractSlice(NewData, S, Name);
    Type *StorableType = intrinsicTypeFor(SliceType);
    DataSlice = IRB.CreateBitCast(DataSlice, StorableType,
                                  DataSlice->getName() + ".storable");
    auto *NewSI = cast<StoreInst>(OrigSI.clone());
    NewSI->setAlignment(commonAlignment(OrigSI.getAlign(), ByteOffset));
    IRB.Insert(NewSI);
    NewSI->setOperand(0, DataSlice);
    NewSI->setOperand(1, NewPtr);
    NewSI->setAAMetadata(AANodes.adjustForAccess(ByteOffset, StorableType, DL));
  }
  return std::make_pair(/*Changed=*/true, /*ModifiedInPlace=*/false);
}

bool LegalizeBufferContentTypesVisitor::visitStoreInst(StoreInst &SI) {
  if (SI.getPointerAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER &&
      !(SI.getPointerAddressSpace() == AMDGPUAS::BUFFER_STRIDED_POINTER &&
        !SI.isAtomic()))
    return false;
  IRB.SetInsertPoint(&SI);
  SmallVector<uint32_t> AggIdxs;
  Value *OrigData = SI.getValueOperand();
  auto [Changed, ModifiedInPlace] =
      visitStoreImpl(SI, OrigData->getType(), AggIdxs, 0, OrigData->getName());
  if (Changed && !ModifiedInPlace)
    SI.eraseFromParent();
  return Changed;
}

bool LegalizeBufferContentTypesVisitor::visitAddrSpaceCastInst(
    AddrSpaceCastInst &AI) {
  if (AI.getSrcAddressSpace() != AMDGPUAS::BUFFER_RESOURCE ||
      AI.getDestAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER)
    return false;
  Value *Src = AI.getPointerOperand();
  auto Record = ZeroBasePointerToNumRecords.find(Src);
  if (Record != ZeroBasePointerToNumRecords.end())
    ZeroBasePointerToNumRecords.insert({&AI, Record->second});
  else
    ZeroBasePointerToNumRecords.insert({&AI, nullptr});
  return false;
}

bool LegalizeBufferContentTypesVisitor::visitIntrinsicInst(IntrinsicInst &II) {
  if (II.getIntrinsicID() != Intrinsic::amdgcn_make_buffer_rsrc)
    return false;
  // See analyzeOobProperties: num_records isn't a byte extent here.
  if (II.getType()->getPointerAddressSpace() ==
      AMDGPUAS::BUFFER_STRIDED_POINTER)
    return false;
  ZeroBasePointerToNumRecords.insert({&II, II.getOperand(2)});
  return false;
}

bool LegalizeBufferContentTypesVisitor::processFunction(Function &F,
                                                        ScalarEvolution *SE) {
  this->SE = SE;
  ST = &TM->getSubtarget<GCNSubtarget>(F);
  bool Changed = false;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    Changed |= visit(I);
  }
  ZeroBasePointerToNumRecords.clear();
  this->SE = nullptr;
  return Changed;
}

// Ordering for an atomic that becomes a buffer intrinsic, shared by
// both buffer address spaces: the cache policy scopes the access, and
// fences around it carry the ordering.

static unsigned getBufferAtomicCachePolicy(const GCNSubtarget *ST,
                                           Instruction *I,
                                           AMDGPU::SIAtomicMemOp Op,
                                           AtomicOrdering Order,
                                           SyncScope::ID SSID) {
  if (!isStrongerThanUnordered(Order))
    return 0;

  Function *F = I->getFunction();
  auto Scope = AMDGPU::getSIAtomicScope(F->getContext(), SSID);
  if (!Scope) {
    F->getContext().diagnose(DiagnosticInfoUnsupported(
        *F, "unsupported atomic synchronization scope", I->getDebugLoc()));
    return 0;
  }
  bool CanDemote = ST->isSingleWavefrontWorkgroup(*F) &&
                   F->hasFnAttribute("amdgpu-no-lds-dma");
  AMDGPU::SIAtomicScope Normalized = AMDGPU::normalizeAtomicScope(
      *ST, std::get<0>(*Scope), AMDGPU::SIAtomicAddrSpace::GLOBAL, CanDemote);
  bool TgSplit = ST->hasTgSplitSupport() && AMDGPU::isTgSplitEnabled(*F);
  return AMDGPU::applyAtomicCachePolicy(0, *ST, TgSplit, Op, Normalized,
                                        AMDGPU::SIAtomicAddrSpace::GLOBAL);
}

static void insertBufferMemOpFence(IRBuilder<InstSimplifyFolder> &IRB,
                                   Instruction *I, AtomicOrdering Order,
                                   SyncScope::ID SSID, bool IsAVNone = false,
                                   StringRef FenceWait = "") {
  FenceInst *Fence = IRB.CreateFence(Order, SSID);

  // The fence stands in for the ordering of the access, so it needs the
  // access's availability/visibility relaxation. It doesn't get the rest of
  // the access's MMRA tags: the memory legalizer ignores
  // amdgpu-synchronize-as on a direct access, and copying it here would
  // narrow the fence beyond what the source asked for.
  SmallVector<MMRAMetadata::TagT, 2> Tags;
  if (IsAVNone || MMRAMetadata(*I).hasTag("amdgcn-av", "none"))
    Tags.push_back({"amdgcn-av", "none"});

  // A one-as access only synchronizes the address space it accesses, which
  // for a buffer pointer is global. The fence has no pointer of its own, so
  // name that address space explicitly.
  if (auto Scope = AMDGPU::getSIAtomicScope(I->getContext(), SSID)) {
    auto [_, IsCrossAddressSpace] = *Scope;
    if (!IsCrossAddressSpace)
      Tags.push_back({"amdgpu-synchronize-as", "global"});
  }

  if (!FenceWait.empty())
    Tags.push_back({"amdgpu-fence-wait", FenceWait});

  if (!Tags.empty())
    MMRAMetadata::appendTags(*Fence, Tags);
}

static void insertPreBufferMemOpFence(IRBuilder<InstSimplifyFolder> &IRB,
                                      Instruction *I, AtomicOrdering Order,
                                      SyncScope::ID SSID) {
  switch (Order) {
  case AtomicOrdering::Release:
  case AtomicOrdering::AcquireRelease:
    insertBufferMemOpFence(IRB, I, AtomicOrdering::Release, SSID);
    break;
  case AtomicOrdering::SequentiallyConsistent:
    // A seq_cst load only needs earlier accesses to complete before it
    // reads. It doesn't make anything available, so its release fence
    // carries the AV-none relaxation even when the load doesn't. That
    // matches the wait SIMemoryLegalizer inserts before a direct load.
    insertBufferMemOpFence(IRB, I, AtomicOrdering::Release, SSID,
                           /*IsAVNone=*/isa<LoadInst>(I));
    break;
  default:
    break;
  }
}

static void insertPostBufferMemOpFence(IRBuilder<InstSimplifyFolder> &IRB,
                                       Instruction *I, AtomicOrdering Order,
                                       SyncScope::ID SSID) {
  // The fence pairs with this one access, but only some accesses have a
  // counter that can't change later. A load always returns a value, and an
  // RMW or cmpxchg whose result is already unused can't become returning.
  // A used RMW result can still die during selection, though, so that fence
  // asks the legalizer to resolve the counter from the selected access.
  StringRef FenceWait;
  if (isa<LoadInst>(I))
    FenceWait = "load";
  else if (isa<AtomicRMWInst>(I) || isa<AtomicCmpXchgInst>(I))
    FenceWait = I->use_empty() ? "store" : "paired";
  switch (Order) {
  case AtomicOrdering::Acquire:
  case AtomicOrdering::AcquireRelease:
    insertBufferMemOpFence(IRB, I, AtomicOrdering::Acquire, SSID, false,
                           FenceWait);
    break;
  case AtomicOrdering::SequentiallyConsistent:
    // A seq_cst store releases and then stops. The legalizer inserts no
    // acquire after a direct one, so don't invent one here.
    if (!isa<StoreInst>(I))
      insertBufferMemOpFence(IRB, I, AtomicOrdering::Acquire, SSID, false,
                             FenceWait);
    break;
  default:
    break;
  }
}

// The buffer atomic for an atomicrmw, or not_intrinsic when AtomicExpand
// should have turned the operation into something else first.
static Intrinsic::ID getBufferAtomicRMWIntrinsic(AtomicRMWInst::BinOp Op,
                                                 bool IsStruct) {
#define BUFFER_RMW(Name)                                                       \
  (IsStruct ? Intrinsic::amdgcn_struct_ptr_buffer_atomic_##Name                \
            : Intrinsic::amdgcn_raw_ptr_buffer_atomic_##Name)
  switch (Op) {
  case AtomicRMWInst::Xchg:
    return BUFFER_RMW(swap);
  case AtomicRMWInst::Add:
    return BUFFER_RMW(add);
  case AtomicRMWInst::Sub:
    return BUFFER_RMW(sub);
  case AtomicRMWInst::And:
    return BUFFER_RMW(and);
  case AtomicRMWInst::Or:
    return BUFFER_RMW(or);
  case AtomicRMWInst::Xor:
    return BUFFER_RMW(xor);
  case AtomicRMWInst::Max:
    return BUFFER_RMW(smax);
  case AtomicRMWInst::Min:
    return BUFFER_RMW(smin);
  case AtomicRMWInst::UMax:
    return BUFFER_RMW(umax);
  case AtomicRMWInst::UMin:
    return BUFFER_RMW(umin);
  case AtomicRMWInst::UIncWrap:
    return BUFFER_RMW(inc);
  case AtomicRMWInst::UDecWrap:
    return BUFFER_RMW(dec);
  case AtomicRMWInst::FAdd:
    return BUFFER_RMW(fadd);
  case AtomicRMWInst::FMax:
    return BUFFER_RMW(fmax);
  case AtomicRMWInst::FMin:
    return BUFFER_RMW(fmin);
  case AtomicRMWInst::USubCond:
    return BUFFER_RMW(cond_sub_u32);
  case AtomicRMWInst::USubSat:
    return BUFFER_RMW(sub_clamp_u32);
  default:
    return Intrinsic::not_intrinsic;
  }
#undef BUFFER_RMW
}

//===----------------------------------------------------------------------===//
// Buffer strided pointers (address space 9)
//
// A strided pointer is a descriptor, a 32-bit byte offset and a
// 32-bit record index. It becomes {ptr addrspace(8), i32, i32} in
// signatures and aggregates, and then the scalar pointers get split
// into their components. This isn't the addrspace(7) code below,
// because this lowering checks a function whole before it touches it
// and diagnoses what it doesn't understand; keeping the check means
// keeping a plan of which instructions were strided pointers before
// the remapping turned them into a struct a frontend could have
// written itself.
//
// A pointer comes from an addrspacecast from a buffer resource, from
// llvm.amdgcn.make.buffer.rsrc, or from a signature, an aggregate or a
// call. The access becomes the structured buffer intrinsic, with the
// index in vindex and the offset in voffset, so the hardware does the
// record bounds checking and the offset never carries into the index.
//
// Memory is the line this doesn't cross. The struct above is a register
// and calling convention shape, not a byte layout, so a strided pointer
// in memory, an entry point argument, a byval argument, a vector of
// them, a memory intrinsic and a wide integer conversion still get a
// diagnostic.
//===----------------------------------------------------------------------===//

[[noreturn]] static void reportUnsupportedStridedPtr() {
  reportFatalUsageError(
      "unsupported buffer strided pointer (address space 9) operation; "
      "strided pointers in memory, entry point signatures and vectors "
      "aren't supported yet");
}

static bool isBufferStridedPtr(Type *Ty) {
  auto *PT = dyn_cast<PointerType>(Ty);
  return PT && PT->getAddressSpace() == AMDGPUAS::BUFFER_STRIDED_POINTER;
}

static bool containsBufferStridedPtrVector(Type *Ty,
                                           SmallPtrSetImpl<Type *> &Seen) {
  if (!Seen.insert(Ty).second)
    return false;
  if (auto *VT = dyn_cast<VectorType>(Ty))
    return isBufferStridedPtr(VT->getElementType());
  return any_of(Ty->subtypes(), [&](Type *Sub) {
    return containsBufferStridedPtrVector(Sub, Seen);
  });
}

static bool containsBufferStridedPtrVector(Type *Ty) {
  SmallPtrSet<Type *, 16> Seen;
  return containsBufferStridedPtrVector(Ty, Seen);
}

// What the type remapping turned ptr addrspace(9) into.  A frontend can
// write this struct itself, so the shape alone doesn't prove a value was
// a strided pointer; the lowering only asks about values in positions
// the pre-remapping check already accepted as one.
static bool isSplitStridedPtr(Type *Ty) {
  auto *ST = dyn_cast<StructType>(Ty);
  if (!ST || !ST->isLiteral() || ST->getNumElements() != 3)
    return false;
  auto *Rsrc = dyn_cast<PointerType>(ST->getElementType(0));
  return Rsrc && Rsrc->getAddressSpace() == AMDGPUAS::BUFFER_RESOURCE &&
         ST->getElementType(1)->isIntegerTy(32) &&
         ST->getElementType(2)->isIntegerTy(32);
}

namespace {
/// Null, poison and undef are the only strided pointer constants with a
/// meaning here.  Constant expressions have already become instructions,
/// and an aggregate constant reaches this one leaf at a time.
class StridedPtrConstMaterializer final : public ValueMaterializer {
  BufferStridedPtrToStructTypeMap *TypeMap;

public:
  StridedPtrConstMaterializer(BufferStridedPtrToStructTypeMap *TypeMap)
      : TypeMap(TypeMap) {}
  Value *materialize(Value *V) override {
    auto *C = dyn_cast<Constant>(V);
    if (!C || !isBufferStridedPtr(C->getType()))
      return nullptr;
    auto *NewTy = cast<StructType>(TypeMap->remapType(C->getType()));
    if (C->isNullValue())
      return ConstantAggregateZero::getNullValue(NewTy);
    if (isa<PoisonValue>(C))
      return ConstantStruct::get(NewTy,
                                 {PoisonValue::get(NewTy->getElementType(0)),
                                  PoisonValue::get(NewTy->getElementType(1)),
                                  PoisonValue::get(NewTy->getElementType(2))});
    if (isa<UndefValue>(C))
      return ConstantStruct::get(NewTy,
                                 {UndefValue::get(NewTy->getElementType(0)),
                                  UndefValue::get(NewTy->getElementType(1)),
                                  UndefValue::get(NewTy->getElementType(2))});
    // Anything else -- a global, an inttoptr -- was diagnosed wherever
    // an instruction could use it. Metadata can still carry one, and
    // the mapper needs something type-correct rather than a leaf whose
    // type no longer matches its aggregate.
    return PoisonValue::get(NewTy);
  }
};
} // namespace

// A byval, sret, inalloca or preallocated argument arrives in memory,
// and its element type doesn't appear in the function type at all.
static bool hasStridedMemoryParams(AttributeList Attrs, unsigned NumParams) {
  for (unsigned I = 0; I < NumParams; ++I)
    for (Type *Ty :
         {Attrs.getParamByValType(I), Attrs.getParamStructRetType(I),
          Attrs.getParamInAllocaType(I), Attrs.getParamPreallocatedType(I),
          Attrs.getParamByRefType(I),
          Attrs.getParamElementType(I)})
      if (Ty && containsBufferStridedPtr(Ty))
        return true;
  return false;
}

static bool mentionsStridedGlobal(Value *V, SmallPtrSetImpl<Value *> &Seen) {
  if (!Seen.insert(V).second)
    return false;
  if (auto *C = dyn_cast<Constant>(V);
      C && isBufferStridedPtr(C->getType()) && !C->isNullValue() &&
      !isa<PoisonValue, UndefValue>(C) && !isa<ConstantExpr>(C))
    return true;
  if (auto *CE = dyn_cast<ConstantExpr>(V);
      CE && isBufferStridedPtr(CE->getType()) &&
      CE->getOpcode() == Instruction::IntToPtr)
    return true;
  if (auto *C = dyn_cast<Constant>(V))
    return any_of(C->operands(), [&](const Use &U) {
      return mentionsStridedGlobal(U.get(), Seen);
    });
  return false;
}

// A strided type can hide in a call-site memory attribute or an alloca,
// where no operand or signature mentions it.
static bool hasLiveStridedMemoryUse(Function &F) {
  for (BasicBlock *BB : depth_first(&F))
    for (Instruction &I : *BB) {
      if (auto *CB = dyn_cast<CallBase>(&I);
          CB && hasStridedMemoryParams(CB->getAttributes(), CB->arg_size()))
        return true;
      if (auto *AI = dyn_cast<AllocaInst>(&I);
          AI && containsBufferStridedPtr(AI->getAllocatedType()))
        return true;
    }
  return false;
}

static bool hasStridedInterface(Function &F) {
  return containsBufferStridedPtr(F.getFunctionType()) ||
         hasStridedMemoryParams(F.getAttributes(), F.arg_size());
}

// The remapping only decides a register and calling convention shape.
// An entry point's arguments arrive in memory, and so does a byval one,
// so both would need the byte layout nobody has decided yet.
static void diagnoseUnsupportedStridedInterface(Function &F) {
  if (hasStridedMemoryParams(F.getAttributes(), F.arg_size()))
    reportUnsupportedStridedPtr();
  if (!containsBufferStridedPtr(F.getFunctionType()))
    return;
  if (containsBufferStridedPtrVector(F.getFunctionType()) ||
      AMDGPU::isEntryFunctionCC(F.getCallingConv()))
    reportUnsupportedStridedPtr();
}

// The contents legalizer above assumes fixed sizes, as it does for
// addrspace(7). Say so first rather than asserting inside it.
static void diagnoseUnlegalizableStridedContents(Function &F) {
  std::function<bool(Type *)> Bad = [&](Type *Ty) {
    if (auto *AT = dyn_cast<ArrayType>(Ty); AT && AT->getNumElements() == 0)
      return true;
    if (isa<ScalableVectorType, TargetExtType>(Ty) || Ty->isTokenTy() ||
        Ty->isVoidTy() || Ty->isLabelTy() || Ty->isMetadataTy())
      return true;
    return any_of(Ty->subtypes(), Bad);
  };
  for (Instruction &I : instructions(F)) {
    Type *Ty = nullptr;
    if (auto *LI = dyn_cast<LoadInst>(&I);
        LI && !LI->isAtomic() &&
        isBufferStridedPtr(LI->getPointerOperandType()))
      Ty = LI->getType();
    else if (auto *SI = dyn_cast<StoreInst>(&I);
             SI && !SI->isAtomic() &&
             isBufferStridedPtr(SI->getPointerOperandType()))
      Ty = SI->getValueOperand()->getType();
    if (Ty && Bad(Ty))
      reportUnsupportedStridedPtr();
  }
}

namespace {
struct StridedPtrParts {
  Value *Rsrc = nullptr;
  Value *Off = nullptr;
  Value *Idx = nullptr;
};

class LowerBufferStridedPointers {
  IRBuilder<InstSimplifyFolder> IRB;
  const DataLayout &DL;
  const TargetMachine *TM;
  const GCNSubtarget *ST = nullptr;
  DenseMap<Value *, StridedPtrParts> Parts;
  SmallVector<PHINode *> ComponentPhis;

  static bool isStridemarkGEP(StructuredGEPInst &I);
  bool isSupportedAccessType(Type *Ty);
  bool isSupportedAtomicType(Type *Ty, Align Alignment);
  bool isSupportedAtomicRMW(AtomicRMWInst &I);
  bool isSupportedInstruction(Instruction &I);
  std::optional<StridedPtrParts> getParts(Value *V);

public:
  // What one function needs, worked out before the type remapping
  // mutates it.  Instruction pointers survive that remapping, so this
  // is also how the lowering knows which struct-typed instructions used
  // to be strided pointers and which ones a frontend wrote itself.
  struct Plan {
    SmallVector<Instruction *> Originals;
    SmallVector<Instruction *> Chain;
  };

  LowerBufferStridedPointers(Module &M, const TargetMachine *TM)
      : IRB(M, InstSimplifyFolder(M.getDataLayout())), DL(M.getDataLayout()),
        TM(TM) {}
  Plan prepareFunction(Function &F);
  bool processFunction(Function &F, Plan &P);
};
} // namespace

bool LowerBufferStridedPointers::isStridemarkGEP(StructuredGEPInst &I) {
  if (!isBufferStridedPtr(I.getType()) ||
      !isBufferStridedPtr(I.getPointerOperand()->getType()))
    return false;
  // No indices at all is the identity, whatever the element type says.
  if (I.getNumIndices() == 0)
    return true;
  if (I.getNumIndices() != 1 ||
      !I.getIndexOperand(0)->getType()->isIntegerTy(32))
    return false;
  auto *AT = dyn_cast<ArrayType>(I.getBaseType());
  if (!AT)
    return false;
  auto *Mark = dyn_cast<TargetExtType>(AT->getElementType());
  // The optional parameter records the stride when the frontend knows
  // it. The descriptor carries the same stride and the instruction
  // reads it from there, so the marker doesn't change the lowering,
  // and a stride of zero still wants the index field used.
  return Mark && Mark->getName() == "amdgpu.stridemark";
}

bool LowerBufferStridedPointers::isSupportedAccessType(Type *Ty) {
  // This runs after the contents legalizer, so anything it couldn't
  // turn into a scalar or a fixed vector of at most 128 bits, and
  // anything carrying a buffer pointer of our own, has no structured
  // buffer intrinsic to become.
  if (containsBufferStridedPtr(Ty))
    return false;
  TypeSize Size = DL.getTypeSizeInBits(Ty);
  if (!Size.isFixed() || Size.getFixedValue() == 0 ||
      Size.getFixedValue() > 128)
    return false;
  if (auto *VT = dyn_cast<FixedVectorType>(Ty))
    Ty = VT->getElementType();
  if (auto *PT = dyn_cast<PointerType>(Ty))
    return PT->getAddressSpace() != AMDGPUAS::BUFFER_FAT_POINTER;
  if (Ty->isIntegerTy())
    return true;
  // fp128 has no buffer pattern in either selector; the legalizer
  // turns the other odd floating point types into integers first.
  return Ty->isFloatingPointTy() && !Ty->isFP128Ty() && !Ty->isPPC_FP128Ty();
}

bool LowerBufferStridedPointers::isSupportedAtomicType(Type *Ty,
                                                       Align Alignment) {
  // AtomicExpand has already had its say by the time this runs in a real
  // pipeline: it widens partword operations and turns the operations the
  // hardware can't do at a given scope into cmpxchg loops. This check
  // only covers the shape a buffer intrinsic can take, so a direct run
  // of this pass can still emit a form AtomicExpand would have expanded
  // for the subtarget.
  if (!Ty->isSingleValueType() || containsBufferStridedPtr(Ty))
    return false;
  if (auto *VT = dyn_cast<VectorType>(Ty);
      VT &&
      (!isa<FixedVectorType>(VT) || isa<PointerType>(VT->getElementType())))
    return false;
  TypeSize Size = DL.getTypeSizeInBits(Ty);
  if (!Size.isFixed())
    return false;
  uint64_t Bits = Size.getFixedValue();
  return (Bits == 8 || Bits == 16 || Bits == 32 || Bits == 64) &&
         Alignment.value() >= Bits / 8;
}

bool LowerBufferStridedPointers::isSupportedAtomicRMW(AtomicRMWInst &I) {
  Type *Ty = I.getType();
  if (!isSupportedAtomicType(Ty, I.getAlign()) ||
      getBufferAtomicRMWIntrinsic(I.getOperation(), /*IsStruct=*/true) ==
          Intrinsic::not_intrinsic)
    return false;
  auto IsInt = [&](unsigned Bits) { return Ty->isIntegerTy(Bits); };
  auto IsV2F16 = [&] {
    auto *VT = dyn_cast<FixedVectorType>(Ty);
    return VT && VT->getNumElements() == 2 &&
           (VT->getElementType()->isHalfTy() ||
            VT->getElementType()->isBFloatTy());
  };
  switch (I.getOperation()) {
  case AtomicRMWInst::Xchg:
    // A swap only moves bits, so every 32- or 64-bit type fits,
    // vectors included. AtomicExpand keeps legal vector xchgs native
    // here, unlike addrspace(7), where it expands them.
    return DL.getTypeSizeInBits(Ty) == 32 || DL.getTypeSizeInBits(Ty) == 64;
  case AtomicRMWInst::FAdd:
    return Ty->isFloatTy() || Ty->isDoubleTy() || IsV2F16();
  case AtomicRMWInst::FMax:
  case AtomicRMWInst::FMin:
    return Ty->isFloatTy() || Ty->isDoubleTy();
  case AtomicRMWInst::USubCond:
  case AtomicRMWInst::USubSat:
    return IsInt(32);
  default:
    return IsInt(32) || IsInt(64);
  }
}

bool LowerBufferStridedPointers::isSupportedInstruction(Instruction &I) {
  // Memory is where the remapping would have to commit to a byte
  // layout, and an alloca doesn't mention the pointer in its own type
  // or operands, so it has to be asked directly.
  if (auto *AI = dyn_cast<AllocaInst>(&I);
      AI && containsBufferStridedPtr(AI->getAllocatedType()))
    return false;
  if (auto *CB = dyn_cast<CallBase>(&I);
      CB && hasStridedMemoryParams(CB->getAttributes(), CB->arg_size()))
    return false;
  // A global in address space 9 has no components to split, and the
  // materializer would leave it alone for selection to trip over.
  {
    SmallPtrSet<Value *, 16> Seen;
    if (any_of(I.operands(), [&](const Use &U) {
          return mentionsStridedGlobal(U.get(), Seen);
        }))
      return false;
  }
  if (!mentionsBufferStridedPtr(I))
    return true;
  if (containsBufferStridedPtrVector(I.getType()) ||
      any_of(I.operands(), [](const Use &U) {
        return containsBufferStridedPtrVector(U.get()->getType());
      }))
    return false;
  if (isa<DbgInfoIntrinsic>(I))
    return true;
  if (auto *Cast = dyn_cast<AddrSpaceCastInst>(&I)) {
    Value *Src = Cast->getPointerOperand();
    auto *C = dyn_cast<Constant>(Src);
    return isBufferStridedPtr(Cast->getType()) &&
           !isa<VectorType>(Src->getType()) &&
           (Cast->getSrcAddressSpace() == AMDGPUAS::BUFFER_RESOURCE ||
            (C && (C->isNullValue() || isa<PoisonValue, UndefValue>(C))));
  }
  if (auto *GEP = dyn_cast<GetElementPtrInst>(&I))
    return isBufferStridedPtr(GEP->getType()) &&
           isBufferStridedPtr(GEP->getPointerOperand()->getType());
  if (auto *SGEP = dyn_cast<StructuredGEPInst>(&I))
    return isStridemarkGEP(*SGEP);
  // The intrinsic's type fixes both pointers and the i32 index.
  if (auto *II = dyn_cast<IntrinsicInst>(&I);
      II && II->getIntrinsicID() == Intrinsic::amdgcn_buffer_strided_add_index)
    return true;
  if (auto *II = dyn_cast<IntrinsicInst>(&I);
      II && II->getIntrinsicID() == Intrinsic::amdgcn_make_buffer_rsrc) {
    Type *BaseTy = II->getArgOperand(0)->getType();
    return isBufferStridedPtr(II->getType()) &&
           !containsBufferStridedPtr(BaseTy) && !isBufferFatPtrOrVector(BaseTy);
  }
  if (auto *II = dyn_cast<IntrinsicInst>(&I);
      II && II->getIntrinsicID() == Intrinsic::ptrmask)
    return isBufferStridedPtr(II->getType());
  if (auto *PI = dyn_cast<PtrToIntInst>(&I))
    // Anything wider would have to say where the descriptor and the
    // index sit.
    return isBufferStridedPtr(PI->getPointerOperand()->getType()) &&
           PI->getType()->isIntegerTy() &&
           PI->getType()->getIntegerBitWidth() <= 32;
  // Aggregates in registers are the remapping's business: it rewrites
  // the type and these instructions stay, with a struct where the
  // pointer was.  Only a scalar phi, select or freeze gets split into
  // components, since that's where a descriptor would otherwise go
  // around a loop for no reason.
  if (isa<PHINode, SelectInst, FreezeInst, InsertValueInst, ExtractValueInst>(
          I))
    return true;
  if (isa<ReturnInst>(I))
    return true;
  if (auto *CI = dyn_cast<CallInst>(&I)) {
    // Inline asm constraints have no way to name the split struct.
    if (isa<IntrinsicInst>(CI) || CI->isInlineAsm() ||
        isBufferStridedPtr(CI->getCalledOperand()->getType()) ||
        CI->getOperandBundle(LLVMContext::OB_clang_arc_attachedcall))
      return false;
    FunctionType *FTy = CI->getFunctionType();
    // A strided pointer in the variadic part has no declared type for
    // the remapping to agree on with the callee.
    if (FTy->isVarArg())
      for (unsigned Idx = FTy->getNumParams(), E = CI->arg_size(); Idx < E;
           ++Idx)
        if (containsBufferStridedPtr(CI->getArgOperand(Idx)->getType()))
          return false;
    return true;
  }
  if (auto *Cmp = dyn_cast<ICmpInst>(&I))
    return isBufferStridedPtr(Cmp->getOperand(0)->getType());
  if (auto *PA = dyn_cast<PtrToAddrInst>(&I))
    return isBufferStridedPtr(PA->getPointerOperand()->getType());
  if (auto *LI = dyn_cast<LoadInst>(&I))
    return isBufferStridedPtr(LI->getPointerOperandType()) &&
           (LI->isAtomic()
                ? isSupportedAtomicType(LI->getType(), LI->getAlign())
                : isSupportedAccessType(LI->getType()));
  if (auto *SI = dyn_cast<StoreInst>(&I)) {
    Type *Ty = SI->getValueOperand()->getType();
    return isBufferStridedPtr(SI->getPointerOperandType()) &&
           (SI->isAtomic() ? isSupportedAtomicType(Ty, SI->getAlign())
                           : isSupportedAccessType(Ty));
  }
  if (auto *AI = dyn_cast<AtomicRMWInst>(&I))
    return isBufferStridedPtr(AI->getPointerOperand()->getType()) &&
           isSupportedAtomicRMW(*AI);
  if (auto *AI = dyn_cast<AtomicCmpXchgInst>(&I)) {
    Type *Ty = AI->getNewValOperand()->getType();
    TypeSize Size = DL.getTypeSizeInBits(Ty);
    return isBufferStridedPtr(AI->getPointerOperand()->getType()) &&
           isSupportedAtomicType(Ty, AI->getAlign()) &&
           (Ty->isIntegerTy() || isa<PointerType>(Ty)) && Size.isFixed() &&
           (Size.getFixedValue() == 32 || Size.getFixedValue() == 64);
  }
  return false;
}

std::optional<StridedPtrParts> LowerBufferStridedPointers::getParts(Value *V) {
  using namespace llvm::PatternMatch;
  auto Found = Parts.find(V);
  if (Found != Parts.end())
    return Found->second;

  StridedPtrParts Result;
  if (auto *C = dyn_cast<Constant>(V)) {
    // Null, poison and undef came through the remapping as a struct
    // whose components keep the flavor of the whole pointer, so a phi
    // that merges poison on one edge has a poison descriptor, offset
    // and index on that edge.
    if (!isSplitStridedPtr(C->getType()))
      return std::nullopt;
    Result = {C->getAggregateElement(0u), C->getAggregateElement(1u),
              C->getAggregateElement(2u)};
    if (!Result.Rsrc || !Result.Off || !Result.Idx)
      return std::nullopt;
    return Parts[V] = Result;
  }
  if (auto *A = dyn_cast<Argument>(V)) {
    if (!isSplitStridedPtr(A->getType()))
      return std::nullopt;
    IRB.SetInsertPointPastAllocas(A->getParent());
    IRB.SetCurrentDebugLocation(DebugLoc());
    Result = {IRB.CreateExtractValue(V, 0, V->getName() + ".rsrc"),
              IRB.CreateExtractValue(V, 1, V->getName() + ".off"),
              IRB.CreateExtractValue(V, 2, V->getName() + ".idx")};
    return Parts[V] = Result;
  }
  auto *I = dyn_cast<Instruction>(V);
  if (!I)
    return std::nullopt;

  // New instructions go at the definition they come from, so a part
  // computed for one access also dominates every other access through
  // the same pointer.
  IRB.SetInsertPoint(I);

  if (auto *Cast = dyn_cast<AddrSpaceCastInst>(I)) {
    Value *Src = Cast->getPointerOperand();
    if (auto *C = dyn_cast<Constant>(Src);
        C && Cast->getSrcAddressSpace() != AMDGPUAS::BUFFER_RESOURCE) {
      Type *RsrcTy = IRB.getPtrTy(AMDGPUAS::BUFFER_RESOURCE);
      if (C->isNullValue())
        Result = {ConstantPointerNull::get(cast<PointerType>(RsrcTy)),
                  IRB.getInt32(0), IRB.getInt32(0)};
      else if (isa<PoisonValue>(C))
        Result = {PoisonValue::get(RsrcTy), PoisonValue::get(IRB.getInt32Ty()),
                  PoisonValue::get(IRB.getInt32Ty())};
      else
        Result = {UndefValue::get(RsrcTy), UndefValue::get(IRB.getInt32Ty()),
                  UndefValue::get(IRB.getInt32Ty())};
    } else
      Result = {Src, IRB.getInt32(0), IRB.getInt32(0)};
  } else if (auto *II = dyn_cast<IntrinsicInst>(I);
             II && II->getIntrinsicID() == Intrinsic::amdgcn_make_buffer_rsrc) {
    Value *Base = II->getArgOperand(0);
    Value *NumRecords = II->getArgOperand(2);
    Value *Rsrc = IRB.CreateIntrinsic(
        Intrinsic::amdgcn_make_buffer_rsrc,
        {IRB.getPtrTy(AMDGPUAS::BUFFER_RESOURCE), Base->getType(),
         NumRecords->getType()},
        {Base, II->getArgOperand(1), NumRecords, II->getArgOperand(3)}, {},
        I->getName() + ".rsrc");
    cast<Instruction>(Rsrc)->copyMetadata(*I);
    Result = {Rsrc, IRB.getInt32(0), IRB.getInt32(0)};
  } else if (auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
    std::optional<StridedPtrParts> Base = getParts(GEP->getPointerOperand());
    if (!Base)
      return std::nullopt;
    // A cycle through a phi can bring the recursion back to this
    // value, in which case the inner call already cached its parts.
    // Building a second set would duplicate a freeze, whose uses have
    // to agree.
    if (auto Found = Parts.find(V); Found != Parts.end())
      return Found->second;
    Result = *Base;
    // getParts moved the insertion point to the base definition.
    IRB.SetInsertPoint(I);
    // emitGEPOffset wants a pointer-typed GEP, and the remapping has
    // already turned this one into a struct.  The addrspace(7)
    // lowering borrows the same trick.
    Type *StructTy = GEP->getType();
    GEP->mutateType(IRB.getPtrTy(AMDGPUAS::BUFFER_STRIDED_POINTER));
    Value *OffAccum = emitGEPOffset(&IRB, DL, GEP);
    GEP->mutateType(StructTy);
    if (!match(OffAccum, m_Zero())) {
      bool HasNonNegativeOff = false;
      if (auto *CI = dyn_cast<ConstantInt>(OffAccum))
        HasNonNegativeOff = !CI->isNegative();
      // The offset wraps on its own, exactly as it does for
      // addrspace(7); it doesn't borrow from or carry into the index.
      if (match(Result.Off, m_Zero())) {
        Result.Off = OffAccum;
      } else {
        Result.Off = IRB.CreateAdd(
            Result.Off, OffAccum, I->getName() + ".off",
            /*hasNUW=*/GEP->hasNoUnsignedWrap() ||
                (GEP->hasNoUnsignedSignedWrap() && HasNonNegativeOff),
            /*hasNSW=*/false);
        if (auto *NewOff = dyn_cast<Instruction>(Result.Off))
          NewOff->copyMetadata(*I);
      }
    }
  } else if (isa<StructuredGEPInst>(I) ||
             (isa<IntrinsicInst>(I) &&
              cast<IntrinsicInst>(I)->getIntrinsicID() ==
                  Intrinsic::amdgcn_buffer_strided_add_index)) {
    Value *Ptr;
    Value *Index;
    if (auto *SGEP = dyn_cast<StructuredGEPInst>(I)) {
      Ptr = SGEP->getPointerOperand();
      Index =
          SGEP->getNumIndices() ? SGEP->getIndexOperand(0) : IRB.getInt32(0);
    } else {
      Ptr = cast<IntrinsicInst>(I)->getArgOperand(0);
      Index = cast<IntrinsicInst>(I)->getArgOperand(1);
    }
    std::optional<StridedPtrParts> Base = getParts(Ptr);
    if (!Base)
      return std::nullopt;
    if (auto Found = Parts.find(V); Found != Parts.end())
      return Found->second;
    Result = *Base;
    IRB.SetInsertPoint(I);
    // No wrap flags: add.index promises nothing about bounds, and the
    // structured.gep rule is a property of the source IR.
    if (!match(Index, m_Zero()))
      Result.Idx =
          match(Result.Idx, m_Zero())
              ? Index
              : IRB.CreateAdd(Result.Idx, Index, I->getName() + ".idx");
  } else if (auto *PHI = dyn_cast<PHINode>(I)) {
    // Put the component phis in the map before asking for any incoming
    // value.  A loop's incoming pointer is usually built from the phi
    // itself, and that recursion has to stop somewhere.
    unsigned NumIncoming = PHI->getNumIncomingValues();
    auto *RsrcPHI = IRB.CreatePHI(IRB.getPtrTy(AMDGPUAS::BUFFER_RESOURCE),
                                  NumIncoming, I->getName() + ".rsrc");
    auto *OffPHI =
        IRB.CreatePHI(IRB.getInt32Ty(), NumIncoming, I->getName() + ".off");
    auto *IdxPHI =
        IRB.CreatePHI(IRB.getInt32Ty(), NumIncoming, I->getName() + ".idx");
    Result = {RsrcPHI, OffPHI, IdxPHI};
    Parts[V] = Result;
    ComponentPhis.append({RsrcPHI, OffPHI, IdxPHI});
    for (auto [In, BB] : llvm::zip(PHI->incoming_values(), PHI->blocks())) {
      std::optional<StridedPtrParts> InParts = getParts(In);
      if (!InParts)
        return std::nullopt;
      RsrcPHI->addIncoming(InParts->Rsrc, BB);
      OffPHI->addIncoming(InParts->Off, BB);
      IdxPHI->addIncoming(InParts->Idx, BB);
    }
    return Result;
  } else if (auto *SI = dyn_cast<SelectInst>(I)) {
    std::optional<StridedPtrParts> True = getParts(SI->getTrueValue());
    std::optional<StridedPtrParts> False = getParts(SI->getFalseValue());
    if (!True || !False)
      return std::nullopt;
    if (auto Found = Parts.find(V); Found != Parts.end())
      return Found->second;
    IRB.SetInsertPoint(I);
    // Freeze the condition once. Separate uses of an undef condition
    // needn't agree, and the folder would happily pick a different arm
    // per component.
    Value *Cond = IRB.CreateFreeze(SI->getCondition(), I->getName() + ".cond");
    // The builder folds a select whose arms agree, which is the common
    // case for the descriptor: both arms came from the same resource and
    // only the index or offset moved.
    Result = {IRB.CreateSelect(Cond, True->Rsrc, False->Rsrc,
                               I->getName() + ".rsrc", I),
              IRB.CreateSelect(Cond, True->Off, False->Off,
                               I->getName() + ".off", I),
              IRB.CreateSelect(Cond, True->Idx, False->Idx,
                               I->getName() + ".idx", I)};
  } else if (auto *FI = dyn_cast<FreezeInst>(I)) {
    std::optional<StridedPtrParts> Base = getParts(FI->getOperand(0));
    if (!Base)
      return std::nullopt;
    if (auto Found = Parts.find(V); Found != Parts.end())
      return Found->second;
    IRB.SetInsertPoint(I);
    Result = {IRB.CreateFreeze(Base->Rsrc, I->getName() + ".rsrc"),
              IRB.CreateFreeze(Base->Off, I->getName() + ".off"),
              IRB.CreateFreeze(Base->Idx, I->getName() + ".idx")};
  } else if (auto *II = dyn_cast<IntrinsicInst>(I);
             II && II->getIntrinsicID() == Intrinsic::ptrmask) {
    std::optional<StridedPtrParts> Base = getParts(II->getArgOperand(0));
    if (!Base)
      return std::nullopt;
    if (auto Found = Parts.find(V); Found != Parts.end())
      return Found->second;
    Result = *Base;
    IRB.SetInsertPoint(I);
    // ptrmask only reaches the address bits, which are the offset.
    Result.Off =
        IRB.CreateAnd(Result.Off, II->getArgOperand(1), I->getName() + ".off");
  } else if (isa<ExtractValueInst, CallInst>(I) &&
             isSplitStridedPtr(I->getType())) {
    // A pointer that came out of an aggregate or back from a call is
    // already a struct, and the instruction that made it stays.  Its
    // parts are just its fields, taken after it rather than before.
    auto InsertPoint = I->getInsertionPointAfterDef();
    if (!InsertPoint)
      return std::nullopt;
    IRB.SetInsertPoint(*InsertPoint);
    IRB.SetCurrentDebugLocation(I->getDebugLoc());
    Result = {IRB.CreateExtractValue(V, 0, I->getName() + ".rsrc"),
              IRB.CreateExtractValue(V, 1, I->getName() + ".off"),
              IRB.CreateExtractValue(V, 2, I->getName() + ".idx")};
  } else {
    return std::nullopt;
  }
  return Parts[V] = Result;
}

LowerBufferStridedPointers::Plan
LowerBufferStridedPointers::prepareFunction(Function &F) {
  // emitGEPOffset works in the index type, and the components below
  // are 32 bits each, so a data layout that says otherwise isn't one
  // we can lower.
  if (DL.getIndexSizeInBits(AMDGPUAS::BUFFER_STRIDED_POINTER) != 32)
    reportUnsupportedStridedPtr();
  diagnoseUnsupportedStridedInterface(F);

  // Check the whole function before touching it, and before the type
  // remapping turns every strided pointer into a struct a frontend
  // could have written itself.  Lowering the access we understand and
  // leaving something else on the same pointer behind would trade a
  // clean diagnostic for an assertion in instruction selection.
  Plan P;
  append_range(P.Originals, llvm::make_pointer_range(instructions(F)));
  for (Instruction *I : P.Originals) {
    if (!isSupportedInstruction(*I))
      reportUnsupportedStridedPtr();
    // The chain is the scalar pointers this lowering replaces.  A call
    // that returns one and an extractvalue that takes one out of an
    // aggregate aren't in it: both stay, as structs, and their parts
    // are their fields.
    bool IsChain = isBufferStridedPtr(I->getType()) &&
                   (isa<AddrSpaceCastInst, GetElementPtrInst, PHINode,
                        SelectInst, FreezeInst>(I) ||
                    isa<IntrinsicInst>(I));
    if (IsChain ||
        (isa<DbgInfoIntrinsic>(I) && any_of(I->operands(), [](const Use &U) {
           return containsBufferStridedPtr(U.get()->getType());
         })))
      P.Chain.push_back(I);
  }
  return P;
}

bool LowerBufferStridedPointers::processFunction(Function &F, Plan &P) {
  SmallVector<Instruction *> &Originals = P.Originals;
  SmallVector<Instruction *> &Chain = P.Chain;

  // The remapping rewrites typed attributes but leaves nonnull and
  // friends on what are now structs at call sites.
  for (Instruction *I : Originals)
    if (auto *CB = dyn_cast<CallBase>(I)) {
      AttributeList Attrs = CB->getAttributes();
      SmallVector<AttributeSet> ArgAttrs;
      for (unsigned Idx = 0; Idx < CB->arg_size(); ++Idx) {
        AttributeSet A = Attrs.getParamAttrs(Idx);
        A = A.removeAttributes(F.getContext(),
                               AttributeFuncs::typeIncompatible(
                                   CB->getArgOperand(Idx)->getType(), A));
        ArgAttrs.push_back(AttributeFuncs::dropRetOnlyCaptureComponents(
            F.getContext(), A, CB->getType()));
      }
      AttributeSet Ret = Attrs.getRetAttrs();
      Ret = Ret.removeAttributes(
          F.getContext(), AttributeFuncs::typeIncompatible(CB->getType(), Ret));
      CB->setAttributes(
          AttributeList::get(F.getContext(), Attrs.getFnAttrs(), Ret, ArgAttrs));
    }

  ST = &TM->getSubtarget<GCNSubtarget>(F);
  bool Changed = false;
  for (Instruction *I : Originals) {
    if (auto *Cmp = dyn_cast<ICmpInst>(I);
        Cmp && isSplitStridedPtr(Cmp->getOperand(0)->getType())) {
      std::optional<StridedPtrParts> Lhs = getParts(Cmp->getOperand(0));
      std::optional<StridedPtrParts> Rhs = getParts(Cmp->getOperand(1));
      if (!Lhs || !Rhs)
        reportUnsupportedStridedPtr();
      IRB.SetInsertPoint(I);
      // icmp compares the address bits, which are the offset. Two
      // records at the same offset therefore compare equal.
      Value *Res = IRB.CreateICmp(Cmp->getPredicate(), Lhs->Off, Rhs->Off,
                                  Cmp->getName(), Cmp->hasSameSign());
      // No metadata copy, for the same reason as the cast below: the
      // folder can hand back an existing instruction.
      I->replaceAllUsesWith(Res);
      I->eraseFromParent();
      Changed = true;
      continue;
    }
    if (isa<PtrToIntInst, PtrToAddrInst>(I) &&
        isSplitStridedPtr(cast<CastInst>(I)->getOperand(0)->getType())) {
      std::optional<StridedPtrParts> MaybeParts =
          getParts(cast<CastInst>(I)->getOperand(0));
      if (!MaybeParts)
        reportUnsupportedStridedPtr();
      IRB.SetInsertPoint(I);
      Value *Res = IRB.CreateIntCast(MaybeParts->Off, I->getType(),
                                     /*isSigned=*/false, I->getName());
      // No metadata copy: the folder can hand back the offset or an
      // ancestor of it, and that instruction's metadata isn't ours.
      I->replaceAllUsesWith(Res);
      I->eraseFromParent();
      Changed = true;
      continue;
    }

    Value *Ptr = nullptr;
    Value *Data = nullptr;
    Value *Cmp = nullptr;
    Type *Ty = nullptr;
    Align Alignment(1);
    bool IsVolatile = false;
    AtomicOrdering Order = AtomicOrdering::NotAtomic;
    SyncScope::ID SSID = SyncScope::SingleThread;
    Intrinsic::ID IID = Intrinsic::not_intrinsic;
    AMDGPU::SIAtomicMemOp MemOp = AMDGPU::SIAtomicMemOp::LOAD;
    if (auto *LI = dyn_cast<LoadInst>(I)) {
      Ptr = LI->getPointerOperand();
      Ty = LI->getType();
      Alignment = LI->getAlign();
      IsVolatile = LI->isVolatile();
      Order = LI->getOrdering();
      SSID = LI->getSyncScopeID();
      MemOp = AMDGPU::SIAtomicMemOp::LOAD;
      IID = LI->isAtomic() ? Intrinsic::amdgcn_struct_ptr_atomic_buffer_load
                           : Intrinsic::amdgcn_struct_ptr_buffer_load;
    } else if (auto *SI = dyn_cast<StoreInst>(I)) {
      Ptr = SI->getPointerOperand();
      Data = SI->getValueOperand();
      Ty = Data->getType();
      Alignment = SI->getAlign();
      IsVolatile = SI->isVolatile();
      Order = SI->getOrdering();
      SSID = SI->getSyncScopeID();
      MemOp = AMDGPU::SIAtomicMemOp::STORE;
      IID = SI->isAtomic() ? Intrinsic::amdgcn_struct_ptr_atomic_buffer_store
                           : Intrinsic::amdgcn_struct_ptr_buffer_store;
    } else if (auto *AI = dyn_cast<AtomicRMWInst>(I)) {
      Ptr = AI->getPointerOperand();
      Data = AI->getValOperand();
      Ty = Data->getType();
      Alignment = AI->getAlign();
      IsVolatile = AI->isVolatile();
      Order = AI->getOrdering();
      SSID = AI->getSyncScopeID();
      MemOp = AMDGPU::SIAtomicMemOp::RMW;
      IID = getBufferAtomicRMWIntrinsic(AI->getOperation(), /*IsStruct=*/true);
    } else if (auto *AI = dyn_cast<AtomicCmpXchgInst>(I)) {
      Ptr = AI->getPointerOperand();
      Data = AI->getNewValOperand();
      Cmp = AI->getCompareOperand();
      Ty = Data->getType();
      Alignment = AI->getAlign();
      IsVolatile = AI->isVolatile();
      Order = AI->getMergedOrdering();
      SSID = AI->getSyncScopeID();
      MemOp = AMDGPU::SIAtomicMemOp::RMW;
      IID = Intrinsic::amdgcn_struct_ptr_buffer_atomic_cmpswap;
    } else {
      continue;
    }
    if (!isSplitStridedPtr(Ptr->getType()))
      continue;
    std::optional<StridedPtrParts> MaybeParts = getParts(Ptr);
    if (!MaybeParts)
      reportUnsupportedStridedPtr();

    IRB.SetInsertPoint(I);

    // The contents legalizer never saw an atomic, so its type may not
    // be one a buffer intrinsic takes. Vectors and pointers go through
    // as an integer of the same width.
    Type *IntrTy = Ty;
    if (Order != AtomicOrdering::NotAtomic) {
      auto *RMW = dyn_cast<AtomicRMWInst>(I);
      // A swap only moves bits, and neither selector has a 64-bit
      // floating-point buffer swap.
      bool KeepFP = RMW ? AtomicRMWInst::isFPOperation(RMW->getOperation())
                        : Ty->isFloatingPointTy();
      if (!Ty->isIntegerTy() && !KeepFP)
        IntrTy = IRB.getIntNTy(DL.getTypeSizeInBits(Ty).getFixedValue());
      if (Cmp)
        IntrTy = IRB.getIntNTy(DL.getTypeSizeInBits(Ty).getFixedValue());
    }
    auto ToIntr = [&](Value *V) -> Value * {
      if (!V || V->getType() == IntrTy)
        return V;
      if (isa<PointerType>(V->getType()))
        return IRB.CreatePtrToInt(V, IntrTy, V->getName() + ".int");
      return IRB.CreateBitCast(V, IntrTy, V->getName() + ".int");
    };
    auto FromIntr = [&](Value *V) -> Value * {
      if (Ty == IntrTy)
        return V;
      if (isa<PointerType>(Ty))
        return IRB.CreateIntToPtr(V, Ty, I->getName());
      return IRB.CreateBitCast(V, Ty, I->getName());
    };

    SmallVector<Value *, 7> Args;
    if (Data)
      Args.push_back(ToIntr(Data));
    Value *CmpIntr = nullptr;
    if (Cmp) {
      CmpIntr = ToIntr(Cmp);
      Args.push_back(CmpIntr);
    }
    unsigned RsrcArg = Args.size();
    Args.push_back(MaybeParts->Rsrc);
    Args.push_back(MaybeParts->Idx);
    Args.push_back(MaybeParts->Off);
    // soffset stays zero for the same reason it does for
    // addrspace(7): the whole offset belongs in the bounds check,
    // and we don't know which part of it is uniform.
    Args.push_back(IRB.getInt32(0));
    uint32_t Aux = getBufferAtomicCachePolicy(ST, I, MemOp, Order, SSID);
    if (Cmp && I->getMetadata(LLVMContext::MD_nontemporal))
      Aux |= AMDGPU::CPol::SLC;
    if (IsVolatile)
      Aux |= AMDGPU::CPol::VOLATILE;
    Args.push_back(IRB.getInt32(Aux));

    insertPreBufferMemOpFence(IRB, I, Order, SSID);
    CallInst *Call = IRB.CreateIntrinsicWithoutFolding(IID, IntrTy, Args);
    copyMemoryMetadata(Call, *I);
    // Alignment on a strided pointer already constrains the base, the
    // offset and the stride, which is what the intrinsic wants too.
    Call->addParamAttr(RsrcArg,
                       Attribute::getWithAlignment(F.getContext(), Alignment));
    insertPostBufferMemOpFence(IRB, I, Order, SSID);

    if (isa<StoreInst>(I)) {
      Call->takeName(I);
    } else if (Cmp) {
      // A weak cmpxchg may use the strong instruction; it just fails
      // less often than it was allowed to.
      Value *Res = PoisonValue::get(I->getType());
      Res = IRB.CreateInsertValue(Res, FromIntr(Call), 0);
      Value *Succeeded = IRB.CreateICmpEQ(Call, CmpIntr);
      Res = IRB.CreateInsertValue(Res, Succeeded, 1);
      Res->takeName(I);
      I->replaceAllUsesWith(Res);
    } else {
      Value *Res = FromIntr(Call);
      if (Res == Call)
        Call->takeName(I);
      I->replaceAllUsesWith(Res);
    }
    I->eraseFromParent();
    Changed = true;
  }

  // A pointer that goes into an aggregate, an argument or a return
  // needs to be a struct again.  Build that struct where the pointer
  // was defined, so it dominates every such use, and leave the uses
  // inside the chain alone: they're about to be erased, and a phi's
  // incoming values in particular shouldn't grow insertvalues on the
  // back edge.
  DenseSet<Instruction *> ChainSet(Chain.begin(), Chain.end());
  for (Instruction *I : Chain) {
    SmallVector<Use *> Outside;
    for (Use &U : I->uses())
      if (!ChainSet.contains(cast<Instruction>(U.getUser())))
        Outside.push_back(&U);
    if (Outside.empty() || I->getType()->isVoidTy())
      continue;
    auto MaybeParts = getParts(I);
    if (!MaybeParts)
      reportUnsupportedStridedPtr();
    auto InsertPoint = I->getInsertionPointAfterDef();
    if (!InsertPoint)
      reportUnsupportedStridedPtr();
    IRB.SetInsertPoint(*InsertPoint);
    IRB.SetCurrentDebugLocation(I->getDebugLoc());
    Value *Struct = PoisonValue::get(I->getType());
    Struct = IRB.CreateInsertValue(Struct, MaybeParts->Rsrc, 0);
    Struct = IRB.CreateInsertValue(Struct, MaybeParts->Off, 1);
    Struct = IRB.CreateInsertValue(Struct, MaybeParts->Idx, 2, I->getName());
    for (Use *U : Outside)
      U->set(Struct);
    Changed = true;
  }

  // A descriptor that never changes around a loop still got a phi
  // above, because the recursion needed somewhere to stop.  Leaving it
  // would send a descriptor around the loop and can make the access
  // look non-uniform enough to want a waterfall, so take out the phis
  // that only merge one value with themselves.  Repeating matters for
  // nested loops, where the inner phi has to go before the outer one
  // looks trivial. This isn't the full root analysis addrspace(7)
  // does: mutually recursive phis that agree on a descriptor without
  // either one being trivial on its own keep theirs.
  // Removing a phi can only make the component phis that used it
  // trivial, so a worklist avoids rescanning every phi per loop level.
  DenseSet<PHINode *> LivePhis(ComponentPhis.begin(), ComponentPhis.end());
  SmallVector<PHINode *> PhiWorklist(ComponentPhis);
  while (!PhiWorklist.empty()) {
    PHINode *PHI = PhiWorklist.pop_back_val();
    // hasConstantValue assumes an incoming value; a block with no
    // predecessors doesn't give it one.
    if (!LivePhis.contains(PHI) || PHI->getNumIncomingValues() == 0)
      continue;
    Value *V = PHI->hasConstantValue();
    if (!V)
      continue;
    for (User *U : PHI->users())
      if (auto *UserPHI = dyn_cast<PHINode>(U);
          UserPHI && LivePhis.contains(UserPHI))
        PhiWorklist.push_back(UserPHI);
    LivePhis.erase(PHI);
    PHI->replaceAllUsesWith(V);
    PHI->eraseFromParent();
  }

  // The pointers themselves have no users left outside the chain, and
  // selection can't cope with even a dead one.  A loop phi and the
  // pointer built from it still use each other, though, so there's no
  // leaf to start from: check that nothing outside the chain is left,
  // then break the cycles with poison.  Debug intrinsics on a strided
  // pointer go with it; we don't describe the components as fragments
  // the way addrspace(7) does.
  for (Instruction *I : Chain)
    for (User *U : I->users())
      assert(ChainSet.contains(cast<Instruction>(U)) &&
             "a strided pointer user survived the lowering");
  for (Instruction *I : Chain)
    if (!I->getType()->isVoidTy())
      I->replaceAllUsesWith(PoisonValue::get(I->getType()));
  for (Instruction *I : Chain)
    I->eraseFromParent();
  ComponentPhis.clear();
  Parts.clear();
  return Changed;
}

/// Return the ptr addrspace(8) and i32 (resource and offset parts) in a lowered
/// buffer fat pointer constant.
static std::pair<Constant *, Constant *>
splitLoweredFatBufferConst(Constant *C) {
  assert(isSplitFatPtr(C->getType()) && "Not a split fat buffer pointer");
  return std::make_pair(C->getAggregateElement(0u), C->getAggregateElement(1u));
}

namespace {
/// Handle the remapping of ptr addrspace(7) constants.
class FatPtrConstMaterializer final : public ValueMaterializer {
  BufferFatPtrToStructTypeMap *TypeMap;
  // An internal mapper that is used to recurse into the arguments of constants.
  // While the documentation for `ValueMapper` specifies not to use it
  // recursively, examination of the logic in mapValue() shows that it can
  // safely be used recursively when handling constants, like it does in its own
  // logic.
  ValueMapper InternalMapper;

  Constant *materializeBufferFatPtrConst(Constant *C);

public:
  // UnderlyingMap is the value map this materializer will be filling.
  FatPtrConstMaterializer(BufferFatPtrToStructTypeMap *TypeMap,
                          ValueToValueMapTy &UnderlyingMap)
      : TypeMap(TypeMap),
        InternalMapper(UnderlyingMap, RF_None, TypeMap, this) {}
  ~FatPtrConstMaterializer() = default;

  Value *materialize(Value *V) override;
};
} // namespace

Constant *FatPtrConstMaterializer::materializeBufferFatPtrConst(Constant *C) {
  Type *SrcTy = C->getType();
  auto *NewTy = dyn_cast<StructType>(TypeMap->remapType(SrcTy));
  if (C->isNullValue())
    return ConstantAggregateZero::getNullValue(NewTy);
  if (isa<PoisonValue>(C)) {
    return ConstantStruct::get(NewTy,
                               {PoisonValue::get(NewTy->getElementType(0)),
                                PoisonValue::get(NewTy->getElementType(1))});
  }
  if (isa<UndefValue>(C)) {
    return ConstantStruct::get(NewTy,
                               {UndefValue::get(NewTy->getElementType(0)),
                                UndefValue::get(NewTy->getElementType(1))});
  }

  if (auto *VC = dyn_cast<ConstantVector>(C)) {
    if (Constant *S = VC->getSplatValue()) {
      Constant *NewS = InternalMapper.mapConstant(*S);
      if (!NewS)
        return nullptr;
      auto [Rsrc, Off] = splitLoweredFatBufferConst(NewS);
      auto EC = VC->getType()->getElementCount();
      return ConstantStruct::get(NewTy, {ConstantVector::getSplat(EC, Rsrc),
                                         ConstantVector::getSplat(EC, Off)});
    }
    SmallVector<Constant *> Rsrcs;
    SmallVector<Constant *> Offs;
    for (Value *Op : VC->operand_values()) {
      auto *NewOp = dyn_cast_or_null<Constant>(InternalMapper.mapValue(*Op));
      if (!NewOp)
        return nullptr;
      auto [Rsrc, Off] = splitLoweredFatBufferConst(NewOp);
      Rsrcs.push_back(Rsrc);
      Offs.push_back(Off);
    }
    Constant *RsrcVec = ConstantVector::get(Rsrcs);
    Constant *OffVec = ConstantVector::get(Offs);
    return ConstantStruct::get(NewTy, {RsrcVec, OffVec});
  }

  if (isa<GlobalValue>(C))
    reportFatalUsageError("global values containing ptr addrspace(7) (buffer "
                          "fat pointer) values are not supported");

  if (isa<ConstantExpr>(C))
    reportFatalUsageError(
        "constant exprs containing ptr addrspace(7) (buffer "
        "fat pointer) values should have been expanded earlier");

  return nullptr;
}

Value *FatPtrConstMaterializer::materialize(Value *V) {
  Constant *C = dyn_cast<Constant>(V);
  if (!C)
    return nullptr;
  // Structs and other types that happen to contain fat pointers get remapped
  // by the mapValue() logic.
  if (!isBufferFatPtrConst(C))
    return nullptr;
  return materializeBufferFatPtrConst(C);
}

using PtrParts = std::pair<Value *, Value *>;
namespace {
// The visitor returns the resource and offset parts for an instruction if they
// can be computed, or (nullptr, nullptr) for cases that don't have a meaningful
// value mapping.
class SplitPtrStructs : public InstVisitor<SplitPtrStructs, PtrParts> {
  ValueToValueMapTy RsrcParts;
  ValueToValueMapTy OffParts;

  // Track instructions that have been rewritten into a user of the component
  // parts of their ptr addrspace(7) input. Instructions that produced
  // ptr addrspace(7) parts should **not** be RAUW'd before being added to this
  // set, as that replacement will be handled in a post-visit step. However,
  // instructions that yield values that aren't fat pointers (ex. ptrtoint)
  // should RAUW themselves with new instructions that use the split parts
  // of their arguments during processing.
  DenseSet<Instruction *> SplitUsers;

  // Nodes that need a second look once we've computed the parts for all other
  // instructions to see if, for example, we really need to phi on the resource
  // part.
  SmallVector<Instruction *> Conditionals;
  // Temporary instructions produced while lowering conditionals that should be
  // killed.
  SmallVector<Instruction *> ConditionalTemps;

  // Subtarget info, needed for determining what cache control bits to set.
  const TargetMachine *TM;
  const GCNSubtarget *ST = nullptr;

  IRBuilder<InstSimplifyFolder> IRB;

  // Copy metadata between instructions if applicable.
  void copyMetadata(Value *Dest, Value *Src);

  // Get the resource and offset parts of the value V, inserting appropriate
  // extractvalue calls if needed.
  PtrParts getPtrParts(Value *V);

  // Given an instruction that could produce multiple resource parts (a PHI or
  // select), collect the set of possible instructions that could have provided
  // its resource parts  that it could have (the `Roots`) and the set of
  // conditional instructions visited during the search (`Seen`). If, after
  // removing the root of the search from `Seen` and `Roots`, `Seen` is a subset
  // of `Roots` and `Roots - Seen` contains one element, the resource part of
  // that element can replace the resource part of all other elements in `Seen`.
  void getPossibleRsrcRoots(Instruction *I, SmallPtrSetImpl<Value *> &Roots,
                            SmallPtrSetImpl<Value *> &Seen);
  void processConditionals();

  // If an instruction hav been split into resource and offset parts,
  // delete that instruction. If any of its uses have not themselves been split
  // into parts (for example, an insertvalue), construct the structure
  // that the type rewrites declared should be produced by the dying instruction
  // and use that.
  // Also, kill the temporary extractvalue operations produced by the two-stage
  // lowering of PHIs and conditionals.
  void killAndReplaceSplitInstructions(SmallVectorImpl<Instruction *> &Origs);

  void setAlign(CallInst *Intr, Align A, unsigned RsrcArgIdx);
  Value *handleMemoryInst(Instruction *I, Value *Arg, Value *Ptr, Type *Ty,
                          Align Alignment, AtomicOrdering Order,
                          bool IsVolatile, SyncScope::ID SSID);

public:
  SplitPtrStructs(Module &M, const TargetMachine *TM)
      : TM(TM), IRB(M, InstSimplifyFolder(M.getDataLayout())) {}

  void processFunction(Function &F);

  PtrParts visitInstruction(Instruction &I);
  PtrParts visitLoadInst(LoadInst &LI);
  PtrParts visitStoreInst(StoreInst &SI);
  PtrParts visitAtomicRMWInst(AtomicRMWInst &AI);
  PtrParts visitAtomicCmpXchgInst(AtomicCmpXchgInst &AI);
  PtrParts visitGetElementPtrInst(GetElementPtrInst &GEP);

  PtrParts visitPtrToAddrInst(PtrToAddrInst &PA);
  PtrParts visitPtrToIntInst(PtrToIntInst &PI);
  PtrParts visitIntToPtrInst(IntToPtrInst &IP);
  PtrParts visitAddrSpaceCastInst(AddrSpaceCastInst &I);
  PtrParts visitICmpInst(ICmpInst &Cmp);
  PtrParts visitFreezeInst(FreezeInst &I);

  PtrParts visitExtractElementInst(ExtractElementInst &I);
  PtrParts visitInsertElementInst(InsertElementInst &I);
  PtrParts visitShuffleVectorInst(ShuffleVectorInst &I);

  PtrParts visitPHINode(PHINode &PHI);
  PtrParts visitSelectInst(SelectInst &SI);

  PtrParts visitIntrinsicInst(IntrinsicInst &II);
};
} // namespace

void SplitPtrStructs::copyMetadata(Value *Dest, Value *Src) {
  auto *DestI = dyn_cast<Instruction>(Dest);
  auto *SrcI = dyn_cast<Instruction>(Src);

  if (!DestI || !SrcI)
    return;

  if (auto *Call = dyn_cast<CallInst>(DestI))
    copyMemoryMetadata(Call, *SrcI);
  else
    DestI->copyMetadata(*SrcI);
}

PtrParts SplitPtrStructs::getPtrParts(Value *V) {
  assert(isSplitFatPtr(V->getType()) && "it's not meaningful to get the parts "
                                        "of something that wasn't rewritten");
  auto *RsrcEntry = &RsrcParts[V];
  auto *OffEntry = &OffParts[V];
  if (*RsrcEntry && *OffEntry)
    return {*RsrcEntry, *OffEntry};

  if (auto *C = dyn_cast<Constant>(V)) {
    auto [Rsrc, Off] = splitLoweredFatBufferConst(C);
    return {*RsrcEntry = Rsrc, *OffEntry = Off};
  }

  IRBuilder<InstSimplifyFolder>::InsertPointGuard Guard(IRB);
  if (auto *I = dyn_cast<Instruction>(V)) {
    LLVM_DEBUG(dbgs() << "Recursing to split parts of " << *I << "\n");
    auto [Rsrc, Off] = visit(*I);
    if (Rsrc && Off)
      return {*RsrcEntry = Rsrc, *OffEntry = Off};
    // We'll be creating the new values after the relevant instruction.
    // This instruction generates a value and so isn't a terminator.
    IRB.SetInsertPoint(*I->getInsertionPointAfterDef());
    IRB.SetCurrentDebugLocation(I->getDebugLoc());
  } else if (auto *A = dyn_cast<Argument>(V)) {
    IRB.SetInsertPointPastAllocas(A->getParent());
    IRB.SetCurrentDebugLocation(DebugLoc());
  }
  Value *Rsrc = IRB.CreateExtractValue(V, 0, V->getName() + ".rsrc");
  Value *Off = IRB.CreateExtractValue(V, 1, V->getName() + ".off");
  return {*RsrcEntry = Rsrc, *OffEntry = Off};
}

/// Returns the instruction that defines the resource part of the value V.
/// Note that this is not getUnderlyingObject(), since that looks through
/// operations like ptrmask which might modify the resource part.
///
/// We can limit ourselves to just looking through GEPs followed by looking
/// through addrspacecasts because only those two operations preserve the
/// resource part, and because operations on an `addrspace(8)` (which is the
/// legal input to this addrspacecast) would produce a different resource part.
static Value *rsrcPartRoot(Value *V) {
  while (auto *GEP = dyn_cast<GEPOperator>(V))
    V = GEP->getPointerOperand();
  while (auto *ASC = dyn_cast<AddrSpaceCastOperator>(V))
    V = ASC->getPointerOperand();
  return V;
}

void SplitPtrStructs::getPossibleRsrcRoots(Instruction *I,
                                           SmallPtrSetImpl<Value *> &Roots,
                                           SmallPtrSetImpl<Value *> &Seen) {
  if (auto *PHI = dyn_cast<PHINode>(I)) {
    if (!Seen.insert(I).second)
      return;
    for (Value *In : PHI->incoming_values()) {
      In = rsrcPartRoot(In);
      Roots.insert(In);
      if (isa<PHINode, SelectInst>(In))
        getPossibleRsrcRoots(cast<Instruction>(In), Roots, Seen);
    }
  } else if (auto *SI = dyn_cast<SelectInst>(I)) {
    if (!Seen.insert(SI).second)
      return;
    Value *TrueVal = rsrcPartRoot(SI->getTrueValue());
    Value *FalseVal = rsrcPartRoot(SI->getFalseValue());
    Roots.insert(TrueVal);
    Roots.insert(FalseVal);
    if (isa<PHINode, SelectInst>(TrueVal))
      getPossibleRsrcRoots(cast<Instruction>(TrueVal), Roots, Seen);
    if (isa<PHINode, SelectInst>(FalseVal))
      getPossibleRsrcRoots(cast<Instruction>(FalseVal), Roots, Seen);
  } else {
    llvm_unreachable("getPossibleRsrcParts() only works on phi and select");
  }
}

void SplitPtrStructs::processConditionals() {
  SmallDenseMap<Value *, Value *> FoundRsrcs;
  SmallPtrSet<Value *, 4> Roots;
  SmallPtrSet<Value *, 4> Seen;
  for (Instruction *I : Conditionals) {
    // These have to exist by now because we've visited these nodes.
    Value *Rsrc = RsrcParts[I];
    Value *Off = OffParts[I];
    assert(Rsrc && Off && "must have visited conditionals by now");

    std::optional<Value *> MaybeRsrc;
    auto MaybeFoundRsrc = FoundRsrcs.find(I);
    if (MaybeFoundRsrc != FoundRsrcs.end()) {
      MaybeRsrc = MaybeFoundRsrc->second;
    } else {
      IRBuilder<InstSimplifyFolder>::InsertPointGuard Guard(IRB);
      Roots.clear();
      Seen.clear();
      getPossibleRsrcRoots(I, Roots, Seen);
      LLVM_DEBUG(dbgs() << "Processing conditional: " << *I << "\n");
#ifndef NDEBUG
      for (Value *V : Roots)
        LLVM_DEBUG(dbgs() << "Root: " << *V << "\n");
      for (Value *V : Seen)
        LLVM_DEBUG(dbgs() << "Seen: " << *V << "\n");
#endif
      // If we are our own possible root, then we shouldn't block our
      // replacement with a valid incoming value.
      Roots.erase(I);
      // We don't want to block the optimization for conditionals that don't
      // refer to themselves but did see themselves during the traversal.
      Seen.erase(I);

      if (set_is_subset(Seen, Roots)) {
        auto Diff = set_difference(Roots, Seen);
        if (Diff.size() == 1) {
          Value *RootVal = *Diff.begin();
          // Handle the case where previous loops already looked through
          // an addrspacecast.
          if (isSplitFatPtr(RootVal->getType()))
            MaybeRsrc = getPtrParts(RootVal).first;
          else
            MaybeRsrc = RootVal;
        }
      }
    }

    if (auto *PHI = dyn_cast<PHINode>(I)) {
      Value *NewRsrc;
      StructType *PHITy = cast<StructType>(PHI->getType());
      IRB.SetInsertPoint(*PHI->getInsertionPointAfterDef());
      IRB.SetCurrentDebugLocation(PHI->getDebugLoc());
      if (MaybeRsrc) {
        NewRsrc = *MaybeRsrc;
      } else {
        Type *RsrcTy = PHITy->getElementType(0);
        auto *RsrcPHI = IRB.CreatePHI(RsrcTy, PHI->getNumIncomingValues());
        RsrcPHI->takeName(Rsrc);
        for (auto [V, BB] : llvm::zip(PHI->incoming_values(), PHI->blocks())) {
          Value *VRsrc = getPtrParts(V).first;
          RsrcPHI->addIncoming(VRsrc, BB);
        }
        copyMetadata(RsrcPHI, PHI);
        NewRsrc = RsrcPHI;
      }

      Type *OffTy = PHITy->getElementType(1);
      auto *NewOff = IRB.CreatePHI(OffTy, PHI->getNumIncomingValues());
      NewOff->takeName(Off);
      for (auto [V, BB] : llvm::zip(PHI->incoming_values(), PHI->blocks())) {
        assert(OffParts.count(V) && "An offset part had to be created by now");
        Value *VOff = getPtrParts(V).second;
        NewOff->addIncoming(VOff, BB);
      }
      copyMetadata(NewOff, PHI);

      // Note: We don't eraseFromParent() the temporaries because we don't want
      // to put the corrections maps in an inconstent state. That'll be handed
      // during the rest of the killing. Also, `ValueToValueMapTy` guarantees
      // that references in that map will be updated as well.
      // Note that if the temporary instruction got `InstSimplify`'d away, it
      // might be something like a block argument.
      if (auto *RsrcInst = dyn_cast<Instruction>(Rsrc)) {
        ConditionalTemps.push_back(RsrcInst);
        RsrcInst->replaceAllUsesWith(NewRsrc);
      }
      if (auto *OffInst = dyn_cast<Instruction>(Off)) {
        ConditionalTemps.push_back(OffInst);
        OffInst->replaceAllUsesWith(NewOff);
      }

      // Save on recomputing the cycle traversals in known-root cases.
      if (MaybeRsrc)
        for (Value *V : Seen)
          FoundRsrcs[V] = NewRsrc;
    } else if (isa<SelectInst>(I)) {
      if (MaybeRsrc) {
        if (auto *RsrcInst = dyn_cast<Instruction>(Rsrc)) {
          // Guard against conditionals that were already folded away.
          if (RsrcInst != *MaybeRsrc) {
            ConditionalTemps.push_back(RsrcInst);
            RsrcInst->replaceAllUsesWith(*MaybeRsrc);
          }
        }
        for (Value *V : Seen)
          FoundRsrcs[V] = *MaybeRsrc;
      }
    } else {
      llvm_unreachable("Only PHIs and selects go in the conditionals list");
    }
  }
}

void SplitPtrStructs::killAndReplaceSplitInstructions(
    SmallVectorImpl<Instruction *> &Origs) {
  for (Instruction *I : ConditionalTemps)
    I->eraseFromParent();

  for (Instruction *I : Origs) {
    if (!SplitUsers.contains(I))
      continue;

    SmallVector<DbgVariableRecord *> Dbgs;
    findDbgValues(I, Dbgs);
    for (DbgVariableRecord *Dbg : Dbgs) {
      auto &DL = I->getDataLayout();
      assert(isSplitFatPtr(I->getType()) &&
             "We should've RAUW'd away loads, stores, etc. at this point");
      DbgVariableRecord *OffDbg = Dbg->clone();
      auto [Rsrc, Off] = getPtrParts(I);

      int64_t RsrcSz = DL.getTypeSizeInBits(Rsrc->getType());
      int64_t OffSz = DL.getTypeSizeInBits(Off->getType());

      std::optional<DIExpression *> RsrcExpr =
          DIExpression::createFragmentExpression(Dbg->getExpression(), 0,
                                                 RsrcSz);
      std::optional<DIExpression *> OffExpr =
          DIExpression::createFragmentExpression(Dbg->getExpression(), RsrcSz,
                                                 OffSz);
      if (OffExpr) {
        OffDbg->setExpression(*OffExpr);
        OffDbg->replaceVariableLocationOp(I, Off);
        OffDbg->insertBefore(Dbg);
      } else {
        OffDbg->eraseFromParent();
      }
      if (RsrcExpr) {
        Dbg->setExpression(*RsrcExpr);
        Dbg->replaceVariableLocationOp(I, Rsrc);
      } else {
        Dbg->replaceVariableLocationOp(I, PoisonValue::get(I->getType()));
      }
    }

    Value *Poison = PoisonValue::get(I->getType());
    I->replaceUsesWithIf(Poison, [&](const Use &U) -> bool {
      if (const auto *UI = dyn_cast<Instruction>(U.getUser()))
        return SplitUsers.contains(UI);
      return false;
    });

    if (I->use_empty()) {
      I->eraseFromParent();
      continue;
    }
    IRB.SetInsertPoint(*I->getInsertionPointAfterDef());
    IRB.SetCurrentDebugLocation(I->getDebugLoc());
    auto [Rsrc, Off] = getPtrParts(I);
    Value *Struct = PoisonValue::get(I->getType());
    Struct = IRB.CreateInsertValue(Struct, Rsrc, 0);
    Struct = IRB.CreateInsertValue(Struct, Off, 1);
    copyMetadata(Struct, I);
    Struct->takeName(I);
    I->replaceAllUsesWith(Struct);
    I->eraseFromParent();
  }
}

void SplitPtrStructs::setAlign(CallInst *Intr, Align A, unsigned RsrcArgIdx) {
  LLVMContext &Ctx = Intr->getContext();
  Intr->addParamAttr(RsrcArgIdx, Attribute::getWithAlignment(Ctx, A));
}

Value *SplitPtrStructs::handleMemoryInst(Instruction *I, Value *Arg, Value *Ptr,
                                         Type *Ty, Align Alignment,
                                         AtomicOrdering Order, bool IsVolatile,
                                         SyncScope::ID SSID) {
  IRB.SetInsertPoint(I);

  auto [Rsrc, Off] = getPtrParts(Ptr);
  SmallVector<Value *, 5> Args;
  if (Arg)
    Args.push_back(Arg);
  Args.push_back(Rsrc);
  Args.push_back(Off);
  insertPreBufferMemOpFence(IRB, I, Order, SSID);
  // soffset is always 0 for these cases, where we always want any offset to be
  // part of bounds checking and we don't know which parts of the GEPs is
  // uniform.
  Args.push_back(IRB.getInt32(0));

  uint32_t Aux = 0;
  if (isa<LoadInst>(I))
    Aux |= getBufferAtomicCachePolicy(ST, I, AMDGPU::SIAtomicMemOp::LOAD, Order,
                                      SSID);
  else if (isa<StoreInst>(I))
    Aux |= getBufferAtomicCachePolicy(ST, I, AMDGPU::SIAtomicMemOp::STORE,
                                      Order, SSID);
  else if (isa<AtomicRMWInst>(I))
    Aux |= getBufferAtomicCachePolicy(ST, I, AMDGPU::SIAtomicMemOp::RMW, Order,
                                      SSID);
  // The memory legalizer gives a volatile atomic the atomic treatment, not
  // the plain-volatile one: the access keeps its own scope and hints
  // instead of being promoted to system scope with a following wait. The
  // ordered memory operand on the atomic intrinsic is what keeps machine
  // passes from moving, merging, or dropping it.
  if (IsVolatile && Order == AtomicOrdering::NotAtomic)
    Aux |= AMDGPU::CPol::VOLATILE;
  Args.push_back(IRB.getInt32(Aux));

  Intrinsic::ID IID = Intrinsic::not_intrinsic;
  if (isa<LoadInst>(I))
    IID = Order == AtomicOrdering::NotAtomic
              ? Intrinsic::amdgcn_raw_ptr_buffer_load
              : Intrinsic::amdgcn_raw_ptr_atomic_buffer_load;
  else if (isa<StoreInst>(I))
    IID = Order == AtomicOrdering::NotAtomic
              ? Intrinsic::amdgcn_raw_ptr_buffer_store
              : Intrinsic::amdgcn_raw_ptr_atomic_buffer_store;
  else if (auto *RMW = dyn_cast<AtomicRMWInst>(I)) {
    IID = getBufferAtomicRMWIntrinsic(RMW->getOperation(),
                                      /*IsStruct=*/false);
    if (IID == Intrinsic::not_intrinsic)
      reportFatalUsageError("atomic operation not supported for buffer "
                            "resources and should've been expanded away");
  }
  CallInst *Call = IRB.CreateIntrinsicWithoutFolding(IID, Ty, Args);
  copyMetadata(Call, I);
  setAlign(Call, Alignment, Arg ? 1 : 0);
  Call->takeName(I);

  insertPostBufferMemOpFence(IRB, I, Order, SSID);
  // The "no moving p7 directly" rewrites ensure that this load or store won't
  // itself need to be split into parts.
  SplitUsers.insert(I);
  I->replaceAllUsesWith(Call);
  return Call;
}

PtrParts SplitPtrStructs::visitInstruction(Instruction &I) {
  return {nullptr, nullptr};
}

PtrParts SplitPtrStructs::visitLoadInst(LoadInst &LI) {
  if (!isSplitFatPtr(LI.getPointerOperandType()))
    return {nullptr, nullptr};
  handleMemoryInst(&LI, nullptr, LI.getPointerOperand(), LI.getType(),
                   LI.getAlign(), LI.getOrdering(), LI.isVolatile(),
                   LI.getSyncScopeID());
  return {nullptr, nullptr};
}

PtrParts SplitPtrStructs::visitStoreInst(StoreInst &SI) {
  if (!isSplitFatPtr(SI.getPointerOperandType()))
    return {nullptr, nullptr};
  Value *Arg = SI.getValueOperand();
  handleMemoryInst(&SI, Arg, SI.getPointerOperand(), Arg->getType(),
                   SI.getAlign(), SI.getOrdering(), SI.isVolatile(),
                   SI.getSyncScopeID());
  return {nullptr, nullptr};
}

PtrParts SplitPtrStructs::visitAtomicRMWInst(AtomicRMWInst &AI) {
  if (!isSplitFatPtr(AI.getPointerOperand()->getType()))
    return {nullptr, nullptr};
  Value *Arg = AI.getValOperand();
  handleMemoryInst(&AI, Arg, AI.getPointerOperand(), Arg->getType(),
                   AI.getAlign(), AI.getOrdering(), AI.isVolatile(),
                   AI.getSyncScopeID());
  return {nullptr, nullptr};
}

// Unlike load, store, and RMW, cmpxchg needs special handling to account
// for the boolean argument.
PtrParts SplitPtrStructs::visitAtomicCmpXchgInst(AtomicCmpXchgInst &AI) {
  Value *Ptr = AI.getPointerOperand();
  if (!isSplitFatPtr(Ptr->getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&AI);

  Type *Ty = AI.getNewValOperand()->getType();
  AtomicOrdering Order = AI.getMergedOrdering();
  SyncScope::ID SSID = AI.getSyncScopeID();
  bool IsNonTemporal = AI.getMetadata(LLVMContext::MD_nontemporal);

  auto [Rsrc, Off] = getPtrParts(Ptr);
  insertPreBufferMemOpFence(IRB, &AI, Order, SSID);

  uint32_t Aux = getBufferAtomicCachePolicy(ST, &AI, AMDGPU::SIAtomicMemOp::RMW,
                                            Order, SSID);
  if (IsNonTemporal)
    Aux |= AMDGPU::CPol::SLC;
  CallInst *Call = IRB.CreateIntrinsicWithoutFolding(
      Intrinsic::amdgcn_raw_ptr_buffer_atomic_cmpswap, Ty,
      {AI.getNewValOperand(), AI.getCompareOperand(), Rsrc, Off,
       IRB.getInt32(0), IRB.getInt32(Aux)});
  copyMetadata(Call, &AI);
  setAlign(Call, AI.getAlign(), 2);
  Call->takeName(&AI);
  insertPostBufferMemOpFence(IRB, &AI, Order, SSID);

  Value *Res = PoisonValue::get(AI.getType());
  Res = IRB.CreateInsertValue(Res, Call, 0);
  Value *Succeeded = IRB.CreateICmpEQ(Call, AI.getCompareOperand());
  Res = IRB.CreateInsertValue(Res, Succeeded, 1);
  SplitUsers.insert(&AI);
  AI.replaceAllUsesWith(Res);
  return {nullptr, nullptr};
}

PtrParts SplitPtrStructs::visitGetElementPtrInst(GetElementPtrInst &GEP) {
  using namespace llvm::PatternMatch;
  Value *Ptr = GEP.getPointerOperand();
  if (!isSplitFatPtr(Ptr->getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&GEP);

  auto [Rsrc, Off] = getPtrParts(Ptr);
  const DataLayout &DL = GEP.getDataLayout();
  bool IsNUW = GEP.hasNoUnsignedWrap();
  bool IsNUSW = GEP.hasNoUnsignedSignedWrap();

  StructType *ResTy = cast<StructType>(GEP.getType());
  Type *ResRsrcTy = ResTy->getElementType(0);
  VectorType *ResRsrcVecTy = dyn_cast<VectorType>(ResRsrcTy);
  bool BroadcastsPtr = ResRsrcVecTy && !isa<VectorType>(Off->getType());

  // In order to call emitGEPOffset() and thus not have to reimplement it,
  // we need the GEP result to have ptr addrspace(7) type.
  Type *FatPtrTy =
      ResRsrcTy->getWithNewType(IRB.getPtrTy(AMDGPUAS::BUFFER_FAT_POINTER));
  GEP.mutateType(FatPtrTy);
  Value *OffAccum = emitGEPOffset(&IRB, DL, &GEP);
  GEP.mutateType(ResTy);

  if (BroadcastsPtr) {
    Rsrc = IRB.CreateVectorSplat(ResRsrcVecTy->getElementCount(), Rsrc,
                                 Rsrc->getName());
    Off = IRB.CreateVectorSplat(ResRsrcVecTy->getElementCount(), Off,
                                Off->getName());
  }
  if (match(OffAccum, m_Zero())) { // Constant-zero offset
    SplitUsers.insert(&GEP);
    return {Rsrc, Off};
  }

  bool HasNonNegativeOff = false;
  if (auto *CI = dyn_cast<ConstantInt>(OffAccum)) {
    HasNonNegativeOff = !CI->isNegative();
  }
  Value *NewOff;
  if (match(Off, m_Zero())) {
    NewOff = OffAccum;
  } else {
    NewOff = IRB.CreateAdd(Off, OffAccum, "",
                           /*hasNUW=*/IsNUW || (IsNUSW && HasNonNegativeOff),
                           /*hasNSW=*/false);
  }
  copyMetadata(NewOff, &GEP);
  NewOff->takeName(&GEP);
  SplitUsers.insert(&GEP);
  return {Rsrc, NewOff};
}

PtrParts SplitPtrStructs::visitPtrToIntInst(PtrToIntInst &PI) {
  Value *Ptr = PI.getPointerOperand();
  if (!isSplitFatPtr(Ptr->getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&PI);

  Type *ResTy = PI.getType();
  unsigned Width = ResTy->getScalarSizeInBits();

  auto [Rsrc, Off] = getPtrParts(Ptr);
  const DataLayout &DL = PI.getDataLayout();
  unsigned FatPtrWidth = DL.getPointerSizeInBits(AMDGPUAS::BUFFER_FAT_POINTER);

  Value *Res;
  if (Width <= BufferOffsetWidth) {
    Res = IRB.CreateIntCast(Off, ResTy, /*isSigned=*/false,
                            PI.getName() + ".off");
  } else {
    Value *RsrcInt = IRB.CreatePtrToInt(Rsrc, ResTy, PI.getName() + ".rsrc");
    Value *Shl = IRB.CreateShl(
        RsrcInt,
        ConstantExpr::getIntegerValue(ResTy, APInt(Width, BufferOffsetWidth)),
        "", Width >= FatPtrWidth, Width > FatPtrWidth);
    Value *OffCast = IRB.CreateIntCast(Off, ResTy, /*isSigned=*/false,
                                       PI.getName() + ".off");
    Res = IRB.CreateOr(Shl, OffCast);
  }

  copyMetadata(Res, &PI);
  Res->takeName(&PI);
  SplitUsers.insert(&PI);
  PI.replaceAllUsesWith(Res);
  return {nullptr, nullptr};
}

PtrParts SplitPtrStructs::visitPtrToAddrInst(PtrToAddrInst &PA) {
  Value *Ptr = PA.getPointerOperand();
  if (!isSplitFatPtr(Ptr->getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&PA);

  auto [Rsrc, Off] = getPtrParts(Ptr);
  Value *Res = IRB.CreateIntCast(Off, PA.getType(), /*isSigned=*/false);
  copyMetadata(Res, &PA);
  Res->takeName(&PA);
  SplitUsers.insert(&PA);
  PA.replaceAllUsesWith(Res);
  return {nullptr, nullptr};
}

PtrParts SplitPtrStructs::visitIntToPtrInst(IntToPtrInst &IP) {
  if (!isSplitFatPtr(IP.getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&IP);
  const DataLayout &DL = IP.getDataLayout();
  unsigned RsrcPtrWidth = DL.getPointerSizeInBits(AMDGPUAS::BUFFER_RESOURCE);
  Value *Int = IP.getOperand(0);
  Type *IntTy = Int->getType();
  Type *RsrcIntTy = IntTy->getWithNewBitWidth(RsrcPtrWidth);
  unsigned Width = IntTy->getScalarSizeInBits();

  auto *RetTy = cast<StructType>(IP.getType());
  Type *RsrcTy = RetTy->getElementType(0);
  Type *OffTy = RetTy->getElementType(1);
  // inttoptr zero-extends, so narrow inputs contribute nothing to the resource
  // part.
  Value *RsrcInt;
  if (Width <= BufferOffsetWidth) {
    RsrcInt = Constant::getNullValue(RsrcIntTy);
  } else {
    Value *RsrcPart =
        IRB.CreateLShr(Int, ConstantInt::get(IntTy, BufferOffsetWidth));
    RsrcInt = IRB.CreateIntCast(RsrcPart, RsrcIntTy, /*isSigned=*/false);
  }
  Value *Rsrc = IRB.CreateIntToPtr(RsrcInt, RsrcTy, IP.getName() + ".rsrc");
  Value *Off =
      IRB.CreateIntCast(Int, OffTy, /*IsSigned=*/false, IP.getName() + ".off");

  copyMetadata(Rsrc, &IP);
  SplitUsers.insert(&IP);
  return {Rsrc, Off};
}

PtrParts SplitPtrStructs::visitAddrSpaceCastInst(AddrSpaceCastInst &I) {
  // TODO(krzysz00): handle casts from ptr addrspace(7) to global pointers
  // by computing the effective address.
  if (!isSplitFatPtr(I.getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&I);
  Value *In = I.getPointerOperand();
  // No-op casts preserve parts
  if (In->getType() == I.getType()) {
    auto [Rsrc, Off] = getPtrParts(In);
    SplitUsers.insert(&I);
    return {Rsrc, Off};
  }

  auto *ResTy = cast<StructType>(I.getType());
  Type *RsrcTy = ResTy->getElementType(0);
  Type *OffTy = ResTy->getElementType(1);
  Value *ZeroOff = Constant::getNullValue(OffTy);

  // Special case for null pointers, undef, and poison, which can be created by
  // address space propagation.
  auto *InConst = dyn_cast<Constant>(In);
  if (InConst && InConst->isNullValue()) {
    Value *NullRsrc = Constant::getNullValue(RsrcTy);
    SplitUsers.insert(&I);
    return {NullRsrc, ZeroOff};
  }
  if (isa<PoisonValue>(In)) {
    Value *PoisonRsrc = PoisonValue::get(RsrcTy);
    Value *PoisonOff = PoisonValue::get(OffTy);
    SplitUsers.insert(&I);
    return {PoisonRsrc, PoisonOff};
  }
  if (isa<UndefValue>(In)) {
    Value *UndefRsrc = UndefValue::get(RsrcTy);
    Value *UndefOff = UndefValue::get(OffTy);
    SplitUsers.insert(&I);
    return {UndefRsrc, UndefOff};
  }

  if (I.getSrcAddressSpace() != AMDGPUAS::BUFFER_RESOURCE)
    reportFatalUsageError(
        "only buffer resources (addrspace 8) and null/poison pointers can be "
        "cast to buffer fat pointers (addrspace 7)");
  SplitUsers.insert(&I);
  return {In, ZeroOff};
}

PtrParts SplitPtrStructs::visitICmpInst(ICmpInst &Cmp) {
  Value *Lhs = Cmp.getOperand(0);
  if (!isSplitFatPtr(Lhs->getType()))
    return {nullptr, nullptr};
  Value *Rhs = Cmp.getOperand(1);
  IRB.SetInsertPoint(&Cmp);
  ICmpInst::Predicate Pred = Cmp.getPredicate();

  assert((Pred == ICmpInst::ICMP_EQ || Pred == ICmpInst::ICMP_NE) &&
         "Pointer comparison is only equal or unequal");
  auto [LhsRsrc, LhsOff] = getPtrParts(Lhs);
  auto [RhsRsrc, RhsOff] = getPtrParts(Rhs);
  Value *Res = IRB.CreateICmp(Pred, LhsOff, RhsOff);
  copyMetadata(Res, &Cmp);
  Res->takeName(&Cmp);
  SplitUsers.insert(&Cmp);
  Cmp.replaceAllUsesWith(Res);
  return {nullptr, nullptr};
}

PtrParts SplitPtrStructs::visitFreezeInst(FreezeInst &I) {
  if (!isSplitFatPtr(I.getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&I);
  auto [Rsrc, Off] = getPtrParts(I.getOperand(0));

  Value *RsrcRes = IRB.CreateFreeze(Rsrc, I.getName() + ".rsrc");
  copyMetadata(RsrcRes, &I);
  Value *OffRes = IRB.CreateFreeze(Off, I.getName() + ".off");
  copyMetadata(OffRes, &I);
  SplitUsers.insert(&I);
  return {RsrcRes, OffRes};
}

PtrParts SplitPtrStructs::visitExtractElementInst(ExtractElementInst &I) {
  if (!isSplitFatPtr(I.getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&I);
  Value *Vec = I.getVectorOperand();
  Value *Idx = I.getIndexOperand();
  auto [Rsrc, Off] = getPtrParts(Vec);

  Value *RsrcRes = IRB.CreateExtractElement(Rsrc, Idx, I.getName() + ".rsrc");
  copyMetadata(RsrcRes, &I);
  Value *OffRes = IRB.CreateExtractElement(Off, Idx, I.getName() + ".off");
  copyMetadata(OffRes, &I);
  SplitUsers.insert(&I);
  return {RsrcRes, OffRes};
}

PtrParts SplitPtrStructs::visitInsertElementInst(InsertElementInst &I) {
  // The mutated instructions temporarily don't return vectors, and so
  // we need the generic getType() here to avoid crashes.
  if (!isSplitFatPtr(cast<Instruction>(I).getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&I);
  Value *Vec = I.getOperand(0);
  Value *Elem = I.getOperand(1);
  Value *Idx = I.getOperand(2);
  auto [VecRsrc, VecOff] = getPtrParts(Vec);
  auto [ElemRsrc, ElemOff] = getPtrParts(Elem);

  Value *RsrcRes =
      IRB.CreateInsertElement(VecRsrc, ElemRsrc, Idx, I.getName() + ".rsrc");
  copyMetadata(RsrcRes, &I);
  Value *OffRes =
      IRB.CreateInsertElement(VecOff, ElemOff, Idx, I.getName() + ".off");
  copyMetadata(OffRes, &I);
  SplitUsers.insert(&I);
  return {RsrcRes, OffRes};
}

PtrParts SplitPtrStructs::visitShuffleVectorInst(ShuffleVectorInst &I) {
  // Cast is needed for the same reason as insertelement's.
  if (!isSplitFatPtr(cast<Instruction>(I).getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&I);

  Value *V1 = I.getOperand(0);
  Value *V2 = I.getOperand(1);
  ArrayRef<int> Mask = I.getShuffleMask();
  auto [V1Rsrc, V1Off] = getPtrParts(V1);
  auto [V2Rsrc, V2Off] = getPtrParts(V2);

  Value *RsrcRes =
      IRB.CreateShuffleVector(V1Rsrc, V2Rsrc, Mask, I.getName() + ".rsrc");
  copyMetadata(RsrcRes, &I);
  Value *OffRes =
      IRB.CreateShuffleVector(V1Off, V2Off, Mask, I.getName() + ".off");
  copyMetadata(OffRes, &I);
  SplitUsers.insert(&I);
  return {RsrcRes, OffRes};
}

PtrParts SplitPtrStructs::visitPHINode(PHINode &PHI) {
  if (!isSplitFatPtr(PHI.getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(*PHI.getInsertionPointAfterDef());
  // Phi nodes will be handled in post-processing after we've visited every
  // instruction. However, instead of just returning {nullptr, nullptr},
  // we explicitly create the temporary extractvalue operations that are our
  // temporary results so that they end up at the beginning of the block with
  // the PHIs.
  Value *TmpRsrc = IRB.CreateExtractValue(&PHI, 0, PHI.getName() + ".rsrc");
  Value *TmpOff = IRB.CreateExtractValue(&PHI, 1, PHI.getName() + ".off");
  Conditionals.push_back(&PHI);
  SplitUsers.insert(&PHI);
  return {TmpRsrc, TmpOff};
}

PtrParts SplitPtrStructs::visitSelectInst(SelectInst &SI) {
  if (!isSplitFatPtr(SI.getType()))
    return {nullptr, nullptr};
  IRB.SetInsertPoint(&SI);

  Value *Cond = SI.getCondition();
  Value *True = SI.getTrueValue();
  Value *False = SI.getFalseValue();
  auto [TrueRsrc, TrueOff] = getPtrParts(True);
  auto [FalseRsrc, FalseOff] = getPtrParts(False);

  Value *RsrcRes =
      IRB.CreateSelect(Cond, TrueRsrc, FalseRsrc, SI.getName() + ".rsrc", &SI);
  copyMetadata(RsrcRes, &SI);
  Conditionals.push_back(&SI);
  Value *OffRes =
      IRB.CreateSelect(Cond, TrueOff, FalseOff, SI.getName() + ".off", &SI);
  copyMetadata(OffRes, &SI);
  SplitUsers.insert(&SI);
  return {RsrcRes, OffRes};
}

/// Returns true if this intrinsic needs to be removed when it is
/// applied to `ptr addrspace(7)` values. Calls to these intrinsics are
/// rewritten into calls to versions of that intrinsic on the resource
/// descriptor.
static bool isRemovablePointerIntrinsic(Intrinsic::ID IID) {
  switch (IID) {
  default:
    return false;
  case Intrinsic::amdgcn_make_buffer_rsrc:
  case Intrinsic::ptrmask:
  case Intrinsic::invariant_start:
  case Intrinsic::invariant_end:
  case Intrinsic::launder_invariant_group:
  case Intrinsic::memcpy:
  case Intrinsic::memcpy_inline:
  case Intrinsic::memmove:
  case Intrinsic::memset:
  case Intrinsic::memset_inline:
  case Intrinsic::experimental_memset_pattern:
  case Intrinsic::amdgcn_load_to_lds:
  case Intrinsic::amdgcn_load_async_to_lds:
    return true;
  }
}

PtrParts SplitPtrStructs::visitIntrinsicInst(IntrinsicInst &I) {
  Intrinsic::ID IID = I.getIntrinsicID();
  switch (IID) {
  default:
    break;
  case Intrinsic::amdgcn_make_buffer_rsrc: {
    if (!isSplitFatPtr(I.getType()))
      return {nullptr, nullptr};
    Value *Base = I.getArgOperand(0);
    Value *Stride = I.getArgOperand(1);
    Value *NumRecords = I.getArgOperand(2);
    Value *Flags = I.getArgOperand(3);
    auto *SplitType = cast<StructType>(I.getType());
    Type *RsrcType = SplitType->getElementType(0);
    Type *OffType = SplitType->getElementType(1);
    IRB.SetInsertPoint(&I);
    Value *Rsrc = IRB.CreateIntrinsic(
        IID, {RsrcType, Base->getType(), NumRecords->getType()},
        {Base, Stride, NumRecords, Flags});
    copyMetadata(Rsrc, &I);
    Rsrc->takeName(&I);
    Value *Zero = Constant::getNullValue(OffType);
    SplitUsers.insert(&I);
    return {Rsrc, Zero};
  }
  case Intrinsic::ptrmask: {
    Value *Ptr = I.getArgOperand(0);
    if (!isSplitFatPtr(Ptr->getType()))
      return {nullptr, nullptr};
    Value *Mask = I.getArgOperand(1);
    IRB.SetInsertPoint(&I);
    auto [Rsrc, Off] = getPtrParts(Ptr);
    if (Mask->getType() != Off->getType())
      reportFatalUsageError("offset width is not equal to index width of fat "
                            "pointer (data layout not set up correctly?)");
    Value *OffRes = IRB.CreateAnd(Off, Mask, I.getName() + ".off");
    copyMetadata(OffRes, &I);
    SplitUsers.insert(&I);
    return {Rsrc, OffRes};
  }
  // Pointer annotation intrinsics that, given their object-wide nature
  // operate on the resource part.
  case Intrinsic::invariant_start: {
    Value *Ptr = I.getArgOperand(1);
    if (!isSplitFatPtr(Ptr->getType()))
      return {nullptr, nullptr};
    IRB.SetInsertPoint(&I);
    auto [Rsrc, Off] = getPtrParts(Ptr);
    Type *NewTy = PointerType::get(I.getContext(), AMDGPUAS::BUFFER_RESOURCE);
    auto *NewRsrc = IRB.CreateIntrinsic(IID, {NewTy}, {I.getOperand(0), Rsrc});
    copyMetadata(NewRsrc, &I);
    NewRsrc->takeName(&I);
    SplitUsers.insert(&I);
    I.replaceAllUsesWith(NewRsrc);
    return {nullptr, nullptr};
  }
  case Intrinsic::invariant_end: {
    Value *RealPtr = I.getArgOperand(2);
    if (!isSplitFatPtr(RealPtr->getType()))
      return {nullptr, nullptr};
    IRB.SetInsertPoint(&I);
    Value *RealRsrc = getPtrParts(RealPtr).first;
    Value *InvPtr = I.getArgOperand(0);
    Value *Size = I.getArgOperand(1);
    Value *NewRsrc = IRB.CreateIntrinsic(IID, {RealRsrc->getType()},
                                         {InvPtr, Size, RealRsrc});
    copyMetadata(NewRsrc, &I);
    NewRsrc->takeName(&I);
    SplitUsers.insert(&I);
    I.replaceAllUsesWith(NewRsrc);
    return {nullptr, nullptr};
  }
  case Intrinsic::launder_invariant_group: {
    Value *Ptr = I.getArgOperand(0);
    if (!isSplitFatPtr(Ptr->getType()))
      return {nullptr, nullptr};
    IRB.SetInsertPoint(&I);
    auto [Rsrc, Off] = getPtrParts(Ptr);
    Value *NewRsrc = IRB.CreateIntrinsic(IID, {Rsrc->getType()}, {Rsrc});
    copyMetadata(NewRsrc, &I);
    NewRsrc->takeName(&I);
    SplitUsers.insert(&I);
    return {NewRsrc, Off};
  }
  case Intrinsic::amdgcn_load_to_lds:
  case Intrinsic::amdgcn_load_async_to_lds: {
    Value *Ptr = I.getArgOperand(0);
    if (!isSplitFatPtr(Ptr->getType()))
      return {nullptr, nullptr};
    IRB.SetInsertPoint(&I);
    auto [Rsrc, Off] = getPtrParts(Ptr);
    Value *LDSPtr = I.getArgOperand(1);
    Value *LoadSize = I.getArgOperand(2);
    Value *ImmOff = I.getArgOperand(3);
    Value *Aux = I.getArgOperand(4);
    Value *SOffset = IRB.getInt32(0);
    Intrinsic::ID NewIntr =
        IID == Intrinsic::amdgcn_load_to_lds
            ? Intrinsic::amdgcn_raw_ptr_buffer_load_lds
            : Intrinsic::amdgcn_raw_ptr_buffer_load_async_lds;
    Instruction *NewLoad = IRB.CreateIntrinsicWithoutFolding(
        NewIntr, {}, {Rsrc, LDSPtr, LoadSize, Off, SOffset, ImmOff, Aux});
    copyMetadata(NewLoad, &I);
    SplitUsers.insert(&I);
    I.replaceAllUsesWith(NewLoad);
    return {nullptr, nullptr};
  }
  case Intrinsic::prefetch: {
    Value *Ptr = I.getArgOperand(0);
    if (!isSplitFatPtr(Ptr->getType()))
      return {nullptr, nullptr};
    // s_buffer_prefetch_data only takes an immediate offset, so only a data
    // prefetch at a constant offset can use it. Drop the others: a prefetch is
    // only a hint.
    if (ST->hasSafeSmemPrefetch() &&
        cast<ConstantInt>(I.getArgOperand(3))->isOne()) {
      IRB.SetInsertPoint(&I);
      auto [Rsrc, Off] = getPtrParts(Ptr);
      auto *ConstOff = dyn_cast<ConstantInt>(Off);
      if (ConstOff && AMDGPU::isLegalSMRDEncodedSignedOffset(
                          *ST, ConstOff->getZExtValue(), /*IsBuffer=*/true)) {
        Value *NewPrefetch =
            IRB.CreateIntrinsic(Intrinsic::amdgcn_s_buffer_prefetch_data, {},
                                {Rsrc, ConstOff, IRB.getInt32(0)});
        copyMetadata(NewPrefetch, &I);
      }
    }
    SplitUsers.insert(&I);
    return {nullptr, nullptr};
  }
  case Intrinsic::amdgcn_s_prefetch_data:
  case Intrinsic::amdgcn_s_prefetch_inst:
    if (!isSplitFatPtr(I.getArgOperand(0)->getType()))
      return {nullptr, nullptr};
    // Instruction selection drops these for every other non-global pointer.
    SplitUsers.insert(&I);
    return {nullptr, nullptr};
  }
  return {nullptr, nullptr};
}

void SplitPtrStructs::processFunction(Function &F) {
  ST = &TM->getSubtarget<GCNSubtarget>(F);
  SmallVector<Instruction *, 0> Originals(
      llvm::make_pointer_range(instructions(F)));
  LLVM_DEBUG(dbgs() << "Splitting pointer structs in function: " << F.getName()
                    << "\n");
  for (Instruction *I : Originals) {
    // In some cases, instruction order doesn't reflect program order,
    // so the visit() call will have already visited coertain instructions
    // by the time this loop gets to them. Avoid re-visiting these so as to,
    // for example, avoid processing the same conditional twice.
    if (SplitUsers.contains(I))
      continue;
    auto [Rsrc, Off] = visit(I);
    assert(((Rsrc && Off) || (!Rsrc && !Off)) &&
           "Can't have a resource but no offset");
    if (Rsrc)
      RsrcParts[I] = Rsrc;
    if (Off)
      OffParts[I] = Off;
  }
  processConditionals();
  killAndReplaceSplitInstructions(Originals);

  // Clean up after ourselves to save on memory.
  RsrcParts.clear();
  OffParts.clear();
  SplitUsers.clear();
  Conditionals.clear();
  ConditionalTemps.clear();
}

namespace {
class AMDGPULowerBufferFatPointers : public ModulePass {
public:
  static char ID;

  AMDGPULowerBufferFatPointers() : ModulePass(ID) {}

  bool run(Module &M, const TargetMachine &TM, GetTTIFn GetTTI, GetSEFn GetSE);
  bool runOnModule(Module &M) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override;
};
} // namespace

/// Returns true if there are values that have a buffer fat pointer in them,
/// which means we'll need to perform rewrites on this function. As a side
/// effect, this will populate the type remapping cache.
static bool containsBufferFatPointers(const Function &F,
                                      BufferFatPtrToStructTypeMap *TypeMap) {
  bool HasFatPointers = false;
  for (const BasicBlock &BB : F)
    for (const Instruction &I : BB) {
      HasFatPointers |= (I.getType() != TypeMap->remapType(I.getType()));
      // Catch null pointer constants in loads, stores, etc.
      for (const Value *V : I.operand_values())
        HasFatPointers |= (V->getType() != TypeMap->remapType(V->getType()));
    }
  return HasFatPointers;
}

static bool hasFatPointerInterface(const Function &F,
                                   BufferFatPtrToStructTypeMap *TypeMap) {
  Type *Ty = F.getFunctionType();
  return Ty != TypeMap->remapType(Ty);
}

/// Move the body of `OldF` into a new function, returning it.
static Function *moveFunctionAdaptingType(Function *OldF, FunctionType *NewTy,
                                          ValueToValueMapTy &CloneMap) {
  bool IsIntrinsic = OldF->isIntrinsic();
  Function *NewF =
      Function::Create(NewTy, OldF->getLinkage(), OldF->getAddressSpace());
  NewF->copyAttributesFrom(OldF);
  NewF->copyMetadata(OldF, 0);
  NewF->takeName(OldF);
  NewF->updateAfterNameChange();
  NewF->setDLLStorageClass(OldF->getDLLStorageClass());
  if (OldF->hasComdat())
    NewF->setComdat(OldF->getComdat());
  NewF->setPreferredAlignment(OldF->getPreferredAlignment());
  OldF->getParent()->getFunctionList().insertAfter(OldF->getIterator(), NewF);

  while (!OldF->empty()) {
    BasicBlock *BB = &OldF->front();
    BB->removeFromParent();
    BB->insertInto(NewF);
    CloneMap[BB] = BB;
    for (Instruction &I : *BB) {
      CloneMap[&I] = &I;
    }
  }

  SmallVector<AttributeSet> ArgAttrs;
  AttributeList OldAttrs = OldF->getAttributes();

  for (auto [I, OldArg, NewArg] : enumerate(OldF->args(), NewF->args())) {
    CloneMap[&NewArg] = &OldArg;
    NewArg.takeName(&OldArg);
    Type *OldArgTy = OldArg.getType(), *NewArgTy = NewArg.getType();
    // Temporarily mutate type of `NewArg` to allow RAUW to work.
    NewArg.mutateType(OldArgTy);
    OldArg.replaceAllUsesWith(&NewArg);
    NewArg.mutateType(NewArgTy);

    AttributeSet ArgAttr = OldAttrs.getParamAttrs(I);
    // Intrinsics get their attributes fixed later.
    if (OldArgTy != NewArgTy && !IsIntrinsic)
      ArgAttr = ArgAttr.removeAttributes(
          NewF->getContext(),
          AttributeFuncs::typeIncompatible(NewArgTy, ArgAttr));
    if (!IsIntrinsic)
      ArgAttr = AttributeFuncs::dropRetOnlyCaptureComponents(
          NewF->getContext(), ArgAttr, NewF->getReturnType());
    ArgAttrs.push_back(ArgAttr);
  }
  AttributeSet RetAttrs = OldAttrs.getRetAttrs();
  if (OldF->getReturnType() != NewF->getReturnType() && !IsIntrinsic)
    RetAttrs = RetAttrs.removeAttributes(
        NewF->getContext(),
        AttributeFuncs::typeIncompatible(NewF->getReturnType(), RetAttrs));
  NewF->setAttributes(AttributeList::get(
      NewF->getContext(), OldAttrs.getFnAttrs(), RetAttrs, ArgAttrs));
  return NewF;
}

static void makeCloneInPraceMap(Function *F, ValueToValueMapTy &CloneMap) {
  for (Argument &A : F->args())
    CloneMap[&A] = &A;
  for (BasicBlock &BB : *F) {
    CloneMap[&BB] = &BB;
    for (Instruction &I : BB)
      CloneMap[&I] = &I;
  }
}

bool AMDGPULowerBufferFatPointers::run(Module &M, const TargetMachine &TM,
                                       GetTTIFn GetTTI, GetSEFn GetSE) {
  bool Changed = false;
  const DataLayout &DL = M.getDataLayout();
  // Record the functions which need to be remapped.
  // The second element of the pair indicates whether the function has to have
  // its arguments or return types adjusted.
  SmallVector<std::pair<Function *, bool>> NeedsRemap;

  LLVMContext &Ctx = M.getContext();

  // Only a function the backend can emit needs its strided pointers
  // remapped, or the diagnostic for the forms we don't lower yet: an
  // available_externally body that nothing calls, a dead pointer chain
  // and a strided pointer in data all compile today.  An internal
  // function whose address is taken does get emitted, so direct calls
  // aren't the whole story.
  SmallPtrSet<Function *, 8> Reachable;
  SmallVector<Function *, 8> Worklist;
  for (Function &F : M.functions())
    if (!F.isDeclaration() && (!F.hasLocalLinkage() || F.hasAddressTaken()))
      Worklist.push_back(&F);
  while (!Worklist.empty()) {
    Function *F = Worklist.pop_back_val();
    if (!Reachable.insert(F).second || F->isDeclaration())
      continue;
    for (Instruction &I : instructions(*F))
      if (auto *CB = dyn_cast<CallBase>(&I))
        if (Function *Callee = CB->getCalledFunction();
            Callee && !Callee->isDeclaration())
          Worklist.push_back(Callee);
  }

  BufferFatPtrToStructTypeMap StructTM(DL);
  BufferFatPtrToIntTypeMap IntTM(DL);
  for (GlobalVariable &GV : make_early_inc_range(M.globals())) {
    if (GV.getAddressSpace() == AMDGPUAS::BUFFER_FAT_POINTER) {
      // FIXME: Use DiagnosticInfo unsupported but it requires a Function
      Ctx.emitError("global variables with a buffer fat pointer address "
                    "space (7) are not supported");
      GV.replaceAllUsesWith(PoisonValue::get(GV.getType()));
      GV.eraseFromParent();
      Changed = true;
      continue;
    }

    Type *VT = GV.getValueType();
    if (VT != StructTM.remapType(VT)) {
      // FIXME: Use DiagnosticInfo unsupported but it requires a Function
      Ctx.emitError("global variables that contain buffer fat pointers "
                    "(address space 7 pointers) are unsupported. Use "
                    "buffer resource pointers (address space 8) instead");
      GV.replaceAllUsesWith(PoisonValue::get(GV.getType()));
      GV.eraseFromParent();
      Changed = true;
      continue;
    }
  }

  {
    // Collect all constant exprs and aggregates referenced by any function.
    SmallVector<Constant *, 8> Worklist;
    for (Function &F : M.functions())
      for (Instruction &I : instructions(F))
        for (Value *Op : I.operands())
          if (isa<ConstantExpr, ConstantAggregate>(Op))
            Worklist.push_back(cast<Constant>(Op));

    // Recursively look for any referenced buffer pointer constants.
    SmallPtrSet<Constant *, 8> Visited;
    SetVector<Constant *> BufferFatPtrConsts;
    while (!Worklist.empty()) {
      Constant *C = Worklist.pop_back_val();
      if (!Visited.insert(C).second)
        continue;
      if (isBufferFatPtrOrVector(C->getType()) ||
          containsBufferStridedPtr(C->getType()))
        BufferFatPtrConsts.insert(C);
      for (Value *Op : C->operands())
        if (isa<ConstantExpr, ConstantAggregate>(Op))
          Worklist.push_back(cast<Constant>(Op));
    }

    // Expand all constant expressions using fat buffer pointers to
    // instructions.
    Changed |= convertUsersOfConstantsToInstructions(
        BufferFatPtrConsts.getArrayRef(), /*RestrictToFunc=*/nullptr,
        /*RemoveDeadConstants=*/false, /*IncludeSelf=*/true);
  }

  SmallPtrSet<Function *, 8> StridedSet;
  SmallVector<Function *, 8> StridedWorklist;
  auto AddStrided = [&](Function *F) {
    if (!F->isIntrinsic() && StridedSet.insert(F).second)
      StridedWorklist.push_back(F);
  };
  for (Function &F : M.functions())
    if (Reachable.contains(&F) && !F.hasAvailableExternallyLinkage() &&
        (hasStridedInterface(F) || hasLiveBufferStridedUse(F) ||
         hasLiveStridedMemoryUse(F)))
      AddStrided(&F);
  if (!StridedSet.empty()) {
    // A dead caller of a function whose signature is about to change has
    // to change with it, or the module stops verifying even though
    // nothing emits that caller. An available-externally callee has to
    // change too, while one nothing calls can keep compiling as it is.
    // One reverse call graph and a worklist, rather than rescanning the
    // module per level of dead callers.
    DenseMap<Function *, SmallVector<Function *, 2>> Callers;
    for (Function &F : M.functions()) {
      // An alloc variant has to keep the same signature as the function
      // naming it, call between them or not.
      if (F.hasFnAttribute("alloc-variant-zeroed"))
        if (Function *Variant = M.getFunction(
                F.getFnAttribute("alloc-variant-zeroed").getValueAsString())) {
          Callers[Variant].push_back(&F);
          Callers[&F].push_back(Variant);
        }
      for (Instruction &I : instructions(F))
        if (auto *CB = dyn_cast<CallBase>(&I))
          if (Function *Callee = CB->getCalledFunction())
            Callers[Callee].push_back(&F);
    }
    while (!StridedWorklist.empty()) {
      Function *F = StridedWorklist.pop_back_val();
      if (hasStridedInterface(*F))
        for (Function *Caller : Callers[F])
          AddStrided(Caller);
      for (Instruction &I : instructions(*F))
        if (auto *CB = dyn_cast<CallBase>(&I))
          if (Function *Callee = CB->getCalledFunction();
              Callee && hasStridedInterface(*Callee))
            AddStrided(Callee);
    }
  }

  StoreFatPtrsAsIntsAndExpandMemcpyVisitor MemOpsRewrite(&IntTM, M);
  LegalizeBufferContentTypesVisitor BufferContentsTypeRewrite(M, &TM);
  LowerBufferStridedPointers StridedRewrite(M, &TM);
  BufferStridedPtrToStructTypeMap StridedTM(DL);
  struct StridedFunction {
    Function *F;
    bool InterfaceChange;
    std::optional<LowerBufferStridedPointers::Plan> Plan;
  };
  SmallVector<StridedFunction> StridedFunctions;
  for (Function &F : M.functions()) {
    bool FatChanges = hasFatPointerInterface(F, &StructTM) ||
                      containsBufferFatPointers(F, &StructTM);
    const TargetTransformInfo *TTI = GetTTI(F);
    ScalarEvolution *SE = GetSE(F);
    Changed |= MemOpsRewrite.processFunction(F, TTI, SE);
    // Strided accesses share the contents legalizer, since a structured
    // buffer intrinsic takes the same data types as a raw one, and the
    // legalizer wants to see a pointer operand rather than the struct
    // the remapping below will make of it.
    bool StridedInterface = containsBufferStridedPtr(F.getFunctionType());
    bool Strided = StridedSet.contains(&F);
    if (Strided && !F.isDeclaration())
      diagnoseUnlegalizableStridedContents(F);
    if (FatChanges || Strided)
      Changed |= BufferContentsTypeRewrite.processFunction(F, SE);
    if (Strided) {
      diagnoseUnsupportedStridedInterface(F);
      StridedFunctions.push_back(
          {&F, StridedInterface,
           F.isDeclaration()
               ? std::nullopt
               : std::optional(StridedRewrite.prepareFunction(F))});
    }
  }

  // Remap addrspace(9) to a struct everywhere it appears in these
  // functions, then split the scalar pointers the plan recorded.  The
  // intrinsics that build a strided pointer aren't remapped: their calls
  // are in the chain and go away below, and changing the declaration
  // would break a dead function that still calls it.  This has to finish
  // before the addrspace(7) remapping, which replaces functions of its
  // own and shouldn't have to know about either set of plans.
  if (!StridedFunctions.empty()) {
    ValueToValueMapTy CloneMap;
    StridedPtrConstMaterializer Materializer(&StridedTM);
    ValueMapper Mapper(CloneMap, RF_ReuseAndMutateDistinctMDs, &StridedTM,
                       &Materializer);
    SmallVector<std::pair<Function *, LowerBufferStridedPointers::Plan>>
        LowerLater;
    for (auto &[F, InterfaceChange, Plan] : StridedFunctions) {
      Function *NewF = F;
      if (InterfaceChange)
        NewF = moveFunctionAdaptingType(
            F, cast<FunctionType>(StridedTM.remapType(F->getFunctionType())),
            CloneMap);
      else
        makeCloneInPraceMap(F, CloneMap);
      Mapper.remapFunction(*NewF);
      if (Plan)
        LowerLater.emplace_back(NewF, std::move(*Plan));
      if (InterfaceChange) {
        F->replaceAllUsesWith(NewF);
        F->eraseFromParent();
      }
      Changed = true;
    }
    for (auto &[F, Plan] : LowerLater)
      Changed |= StridedRewrite.processFunction(*F, Plan);
  }

  // Collect the addrspace(7) work now, since the remapping above may
  // have replaced some of these functions.
  for (Function &F : M.functions()) {
    bool InterfaceChange = hasFatPointerInterface(F, &StructTM);
    if (InterfaceChange || containsBufferFatPointers(F, &StructTM))
      NeedsRemap.push_back(std::make_pair(&F, InterfaceChange));
  }
  if (NeedsRemap.empty())
    return Changed;

  SmallVector<Function *> NeedsPostProcess;
  SmallVector<Function *> Intrinsics;
  // Keep one big map so as to memoize constants across functions.
  ValueToValueMapTy CloneMap;
  FatPtrConstMaterializer Materializer(&StructTM, CloneMap);

  ValueMapper LowerInFuncs(CloneMap, RF_ReuseAndMutateDistinctMDs, &StructTM,
                           &Materializer);
  for (auto [F, InterfaceChange] : NeedsRemap) {
    Function *NewF = F;
    if (InterfaceChange)
      NewF = moveFunctionAdaptingType(
          F, cast<FunctionType>(StructTM.remapType(F->getFunctionType())),
          CloneMap);
    else
      makeCloneInPraceMap(F, CloneMap);
    LowerInFuncs.remapFunction(*NewF);
    if (NewF->isIntrinsic())
      Intrinsics.push_back(NewF);
    else
      NeedsPostProcess.push_back(NewF);
    if (InterfaceChange) {
      F->replaceAllUsesWith(NewF);
      F->eraseFromParent();
    }
    Changed = true;
  }
  StructTM.clear();
  IntTM.clear();
  CloneMap.clear();

  SplitPtrStructs Splitter(M, &TM);
  for (Function *F : NeedsPostProcess)
    Splitter.processFunction(*F);
  for (Function *F : Intrinsics) {
    // use_empty() can also occur with cases like masked load, which will
    // have been rewritten out of the module by now but not erased.
    if (F->use_empty() || isRemovablePointerIntrinsic(F->getIntrinsicID())) {
      F->eraseFromParent();
    } else {
      std::optional<Function *> NewF = Intrinsic::remangleIntrinsicFunction(F);
      if (NewF)
        F->replaceAllUsesWith(*NewF);
    }
  }
  return Changed;
}

bool AMDGPULowerBufferFatPointers::runOnModule(Module &M) {
  TargetPassConfig &TPC = getAnalysis<TargetPassConfig>();
  const TargetMachine &TM = TPC.getTM<TargetMachine>();
  auto GetTTI = [&](Function &F) -> const TargetTransformInfo * {
    if (F.isDeclaration())
      return nullptr;
    return &getAnalysis<TargetTransformInfoWrapperPass>().getTTI(F);
  };
  auto GetSE = [&](Function &F) -> ScalarEvolution * {
    if (F.isDeclaration())
      return nullptr;
    return &getAnalysis<ScalarEvolutionWrapperPass>(F).getSE();
  };
  return run(M, TM, GetTTI, GetSE);
}

char AMDGPULowerBufferFatPointers::ID = 0;

char &llvm::AMDGPULowerBufferFatPointersID = AMDGPULowerBufferFatPointers::ID;

void AMDGPULowerBufferFatPointers::getAnalysisUsage(AnalysisUsage &AU) const {
  AU.addRequired<TargetPassConfig>();
  AU.addRequired<TargetTransformInfoWrapperPass>();
  AU.addRequired<ScalarEvolutionWrapperPass>();
}

#define PASS_DESC "Lower buffer fat pointer operations to buffer resources"
INITIALIZE_PASS_BEGIN(AMDGPULowerBufferFatPointers, DEBUG_TYPE, PASS_DESC,
                      false, false)
INITIALIZE_PASS_DEPENDENCY(TargetPassConfig)
INITIALIZE_PASS_DEPENDENCY(TargetTransformInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(ScalarEvolutionWrapperPass)
INITIALIZE_PASS_END(AMDGPULowerBufferFatPointers, DEBUG_TYPE, PASS_DESC, false,
                    false)
#undef PASS_DESC

ModulePass *llvm::createAMDGPULowerBufferFatPointersPass() {
  return new AMDGPULowerBufferFatPointers();
}

PreservedAnalyses
AMDGPULowerBufferFatPointersPass::run(Module &M, ModuleAnalysisManager &MA) {
  auto &FA = MA.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  auto GetTTI = [&](Function &F) -> const TargetTransformInfo * {
    if (F.isDeclaration())
      return nullptr;
    return &FA.getResult<TargetIRAnalysis>(F);
  };
  auto GetSE = [&](Function &F) -> ScalarEvolution * {
    if (F.isDeclaration())
      return nullptr;
    return &FA.getResult<ScalarEvolutionAnalysis>(F);
  };
  return AMDGPULowerBufferFatPointers().run(M, TM, GetTTI, GetSE)
             ? PreservedAnalyses::none()
             : PreservedAnalyses::all();
}
