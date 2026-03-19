//
// Created by Codex on 2025/02/XX.
//

#include <algorithm>
#include <chrono>
#include <iostream>

#include "llvm/DPP/DPPRule12.h"
#include "llvm/DPP/DPPRule1.h"
#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/SVFInitPass.h"

#include "Graphs/SVFG.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryBuiltins.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Operator.h"

#define DEBUG_TYPE "DPPRule12"

using namespace llvm;
using namespace llvm::DPP;

namespace {

struct AccessInfo {
  const Instruction *Inst = nullptr;
  const Value *Ptr = nullptr;
  const Value *LenVal = nullptr;
  const Value *IndexVal = nullptr;
  bool HasConstLen = false;
  uint64_t ConstLen = 0;
  uint64_t IndexScale = 0;
  int64_t ConstOffset = 0;
  bool HasIndex = false;
  bool IsWrite = false;
  bool FromLoop = false;
};

struct CmpConstraint {
  const Value *LHS = nullptr;
  const Value *RHS = nullptr;
  CmpInst::Predicate Pred = CmpInst::BAD_ICMP_PREDICATE;
  const Instruction *Anchor = nullptr;
  const BasicBlock *TrueBB = nullptr;
  const BasicBlock *FalseBB = nullptr;
  bool FromAssume = false;
};

enum class IntDomain {
  Unknown,
  Unsigned,
  Signed,
};

struct RangeInfo {
  ConstantRange Range = ConstantRange::getFull(1);
  bool HasLower = false;
  bool HasUpper = false;
  IntDomain Dom = IntDomain::Unknown;
  bool Valid = true;
};

struct FuncSummary {
  DenseMap<const Argument *, RangeInfo> ArgBounds;
  DenseMap<const Argument *, RangeInfo> ArgPtrSize;
  bool BoundsBuilt = false;
};

bool matchesBase(const Value *V, const Value *Base);
void applySelectBounds(const Value *V, RangeInfo &R);
const Value *getCanonicalKey(const Value *V, SVF::SVFG *svfg);
bool areEquivalentValues(const Value *A, const Value *B, SVF::SVFG *svfg);
RangeInfo getRangeWithConstraints(
    const Value *V, const Instruction *UseI, ScalarEvolution &SE,
    const SmallVectorImpl<CmpConstraint> &Constraints, const DominatorTree &DT,
    SVF::SVFG *svfg, unsigned Depth, SmallPtrSetImpl<const Value *> &Stack,
    const Value *AccessBase, const SCEV *AccessSize);
const Value *getBaseObject(const Value *Ptr);
bool getObjectSizeSCEV(const Value *Base, const DataLayout &DL,
                       ScalarEvolution &SE, const SCEV *&Size);
bool getStaticTypeSizeSCEV(const Value *Base, const DataLayout &DL,
                           ScalarEvolution &SE, const SCEV *&Size);
bool getOffsetSCEV(const Value *Ptr, const Value *Base, const DataLayout &DL,
                   ScalarEvolution &SE, const SCEV *&Offset);

bool isTaintedValue(const Value *V, const DPPRule1GResult &Taint,
                    unsigned Depth = 4) {
  if (!V || Depth == 0)
    return false;
  if (Taint.isValueTainted(V))
    return true;
  if (const auto *I = dyn_cast<Instruction>(V)) {
    for (const Value *Op : I->operands()) {
      if (isTaintedValue(Op, Taint, Depth - 1))
        return true;
    }
  } else if (const auto *O = dyn_cast<Operator>(V)) {
    for (const Value *Op : O->operands()) {
      if (isTaintedValue(Op, Taint, Depth - 1))
        return true;
    }
  }
  return false;
}

bool hasPotentialOverflow(const Value *V, unsigned Depth = 4) {
  if (!V || Depth == 0)
    return false;
  if (const auto *BO = dyn_cast<BinaryOperator>(V)) {
    unsigned Op = BO->getOpcode();
    if (Op == Instruction::Add || Op == Instruction::Sub ||
        Op == Instruction::Mul || Op == Instruction::Shl) {
      if (!BO->hasNoUnsignedWrap() && !BO->hasNoSignedWrap())
        return true;
    }
  } else if (isa<TruncInst>(V)) {
    return true;
  }
  if (const auto *I = dyn_cast<Instruction>(V)) {
    for (const Value *Op : I->operands()) {
      if (hasPotentialOverflow(Op, Depth - 1))
        return true;
    }
  }
  return false;
}

bool addMemAccess(Instruction *I, const Value *Ptr, bool IsWrite,
                  uint64_t LenBytes, bool FromLoop,
                  SmallVectorImpl<AccessInfo> &Out) {
  if (!Ptr || !Ptr->getType()->isPointerTy())
    return false;
  AccessInfo AI;
  AI.Inst = I;
  AI.Ptr = Ptr;
  AI.HasConstLen = true;
  AI.ConstLen = LenBytes;
  AI.IsWrite = IsWrite;
  AI.FromLoop = FromLoop;
  Out.push_back(AI);
  return true;
}

bool addMemAccessWithLen(Instruction *I, const Value *Ptr, const Value *LenVal,
                         bool IsWrite, bool FromLoop,
                         SmallVectorImpl<AccessInfo> &Out) {
  if (!Ptr || !Ptr->getType()->isPointerTy())
    return false;
  AccessInfo AI;
  AI.Inst = I;
  AI.Ptr = Ptr;
  AI.LenVal = LenVal;
  AI.IsWrite = IsWrite;
  AI.FromLoop = FromLoop;
  Out.push_back(AI);
  return true;
}

bool collectMemIntrinsicAccesses(CallBase *CB, bool FromLoop,
                                 SmallVectorImpl<AccessInfo> &Out) {
  auto *MI = dyn_cast<MemIntrinsic>(CB);
  if (!MI)
    return false;
  if (auto *MT = dyn_cast<MemTransferInst>(MI)) {
    addMemAccessWithLen(CB, MT->getDest(), MT->getLength(), true, FromLoop,
                        Out);
    addMemAccessWithLen(CB, MT->getSource(), MT->getLength(), false, FromLoop,
                        Out);
    return true;
  }
  if (auto *MS = dyn_cast<MemSetInst>(MI)) {
    addMemAccessWithLen(CB, MS->getDest(), MS->getLength(), true, FromLoop,
                        Out);
    return true;
  }
  return false;
}

bool collectLibCallAccesses(CallBase *CB, bool FromLoop,
                            SmallVectorImpl<AccessInfo> &Out) {
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return false;
  StringRef Name = Callee->getName();
  auto hasName = [&](StringRef N) { return Name == N; };

  if (hasName("memcpy") || hasName("__memcpy_chk")) {
    if (CB->arg_size() >= 3) {
      addMemAccessWithLen(CB, CB->getArgOperand(0), CB->getArgOperand(2), true,
                          FromLoop, Out);
      addMemAccessWithLen(CB, CB->getArgOperand(1), CB->getArgOperand(2), false,
                          FromLoop, Out);
      return true;
    }
  }
  if (hasName("memmove") || hasName("__memmove_chk")) {
    if (CB->arg_size() >= 3) {
      addMemAccessWithLen(CB, CB->getArgOperand(0), CB->getArgOperand(2), true,
                          FromLoop, Out);
      addMemAccessWithLen(CB, CB->getArgOperand(1), CB->getArgOperand(2), false,
                          FromLoop, Out);
      return true;
    }
  }
  if (hasName("memset") || hasName("__memset_chk")) {
    if (CB->arg_size() >= 3) {
      addMemAccessWithLen(CB, CB->getArgOperand(0), CB->getArgOperand(2), true,
                          FromLoop, Out);
      return true;
    }
  }
  if (hasName("strncpy") || hasName("strncat") || hasName("strlcpy")) {
    if (CB->arg_size() >= 3) {
      addMemAccessWithLen(CB, CB->getArgOperand(0), CB->getArgOperand(2), true,
                          FromLoop, Out);
      addMemAccessWithLen(CB, CB->getArgOperand(1), CB->getArgOperand(2), false,
                          FromLoop, Out);
      return true;
    }
  }
  if (hasName("strcpy") || hasName("strcat")) {
    if (CB->arg_size() >= 2) {
      addMemAccessWithLen(CB, CB->getArgOperand(0), nullptr, true, FromLoop,
                          Out);
      addMemAccessWithLen(CB, CB->getArgOperand(1), nullptr, false, FromLoop,
                          Out);
      return true;
    }
  }
  if (hasName("snprintf") || hasName("vsnprintf")) {
    if (CB->arg_size() >= 2) {
      addMemAccessWithLen(CB, CB->getArgOperand(0), CB->getArgOperand(1), true,
                          FromLoop, Out);
      return true;
    }
  }
  if (hasName("sprintf")) {
    if (CB->arg_size() >= 1) {
      addMemAccessWithLen(CB, CB->getArgOperand(0), nullptr, true, FromLoop,
                          Out);
      return true;
    }
  }
  if (hasName("read")) {
    if (CB->arg_size() >= 3) {
      addMemAccessWithLen(CB, CB->getArgOperand(1), CB->getArgOperand(2), true,
                          FromLoop, Out);
      return true;
    }
  }
  if (hasName("recv") || hasName("recvfrom")) {
    if (CB->arg_size() >= 3) {
      addMemAccessWithLen(CB, CB->getArgOperand(1), CB->getArgOperand(2), true,
                          FromLoop, Out);
      return true;
    }
  }
  if (hasName("fread")) {
    if (CB->arg_size() >= 3) {
      const Value *Size = CB->getArgOperand(1);
      const Value *Nmemb = CB->getArgOperand(2);
      const Value *LenVal = nullptr;
      if (const auto *C1 = dyn_cast<ConstantInt>(Size)) {
        if (const auto *C2 = dyn_cast<ConstantInt>(Nmemb)) {
          uint64_t Len =
              C1->getZExtValue() * static_cast<uint64_t>(C2->getZExtValue());
          AccessInfo AI;
          AI.Inst = CB;
          AI.Ptr = CB->getArgOperand(0);
          AI.HasConstLen = true;
          AI.ConstLen = Len;
          AI.IsWrite = true;
          AI.FromLoop = FromLoop;
          Out.push_back(AI);
          return true;
        }
      }
      addMemAccessWithLen(CB, CB->getArgOperand(0), LenVal, true, FromLoop,
                          Out);
      return true;
    }
  }
  return false;
}

void collectStoredValues(const Value *Ptr,
                         SmallVectorImpl<const Value *> &Out) {
  if (!Ptr)
    return;
  const Value *Base = Ptr->stripPointerCasts();
  for (const User *U : Base->users()) {
    const auto *SI = dyn_cast<StoreInst>(U);
    if (!SI)
      continue;
    if (SI->getPointerOperand()->stripPointerCasts() != Base)
      continue;
    Out.push_back(SI->getValueOperand());
  }
}

const Value *stripIntCasts(const Value *V) {
  const Value *Cur = V;
  while (Cur) {
    const auto *CI = dyn_cast<CastInst>(Cur);
    if (!CI)
      break;
    if (!CI->getType()->isIntegerTy() ||
        !CI->getOperand(0)->getType()->isIntegerTy())
      break;
    Cur = CI->getOperand(0);
  }
  return Cur;
}

const Argument *findArgumentForValue(const Value *V, unsigned Depth) {
  if (!V || Depth == 0)
    return nullptr;
  V = stripIntCasts(V);
  if (!V)
    return nullptr;
  if (const auto *Arg = dyn_cast<Argument>(V))
    return Arg;
  if (const auto *LI = dyn_cast<LoadInst>(V)) {
    llvm::SmallVector<const Value *, 4> Stored;
    collectStoredValues(LI->getPointerOperand(), Stored);
    for (const Value *S : Stored) {
      if (const Argument *Arg = findArgumentForValue(S, Depth - 1))
        return Arg;
    }
  }
  if (const auto *PN = dyn_cast<PHINode>(V)) {
    for (const Value *In : PN->incoming_values()) {
      if (const Argument *Arg = findArgumentForValue(In, Depth - 1))
        return Arg;
    }
  }
  if (const auto *SI = dyn_cast<SelectInst>(V)) {
    if (const Argument *Arg =
            findArgumentForValue(SI->getTrueValue(), Depth - 1))
      return Arg;
    if (const Argument *Arg =
            findArgumentForValue(SI->getFalseValue(), Depth - 1))
      return Arg;
  }
  if (const auto *I = dyn_cast<Instruction>(V)) {
    for (const Value *Op : I->operands()) {
      if (const Argument *Arg = findArgumentForValue(Op, Depth - 1))
        return Arg;
    }
  }
  return nullptr;
}

bool isIndexedPointer(const Value *Ptr, unsigned Depth,
                      SmallPtrSet<const Value *, 16> &Visited) {
  if (!Ptr || Depth == 0)
    return false;
  Ptr = Ptr->stripPointerCasts();
  if (!Visited.insert(Ptr).second)
    return false;

  if (isa<GEPOperator>(Ptr))
    return true;
  if (isa<IntToPtrInst>(Ptr) || isa<PtrToIntInst>(Ptr))
    return true;

  if (const auto *LI = dyn_cast<LoadInst>(Ptr)) {
    llvm::SmallVector<const Value *, 4> Stored;
    collectStoredValues(LI->getPointerOperand(), Stored);
    for (const Value *V : Stored) {
      if (isIndexedPointer(V, Depth - 1, Visited))
        return true;
    }
    return false;
  }
  if (const auto *PN = dyn_cast<PHINode>(Ptr)) {
    for (const Value *V : PN->incoming_values()) {
      if (isIndexedPointer(V, Depth - 1, Visited))
        return true;
    }
    return false;
  }
  if (const auto *SI = dyn_cast<SelectInst>(Ptr)) {
    return isIndexedPointer(SI->getTrueValue(), Depth - 1, Visited) ||
           isIndexedPointer(SI->getFalseValue(), Depth - 1, Visited);
  }
  if (const auto *I = dyn_cast<Instruction>(Ptr)) {
    if (I->getNumOperands() == 1 && I->getType()->isPointerTy())
      return isIndexedPointer(I->getOperand(0), Depth - 1, Visited);
  }

  return false;
}

bool collectAccessesFromInstruction(Instruction *I, const DataLayout &DL,
                                    LoopInfo &LI,
                                    SmallVectorImpl<AccessInfo> &Out) {
  bool FromLoop = LI.getLoopFor(I->getParent()) != nullptr;

  if (auto *CB = dyn_cast<CallBase>(I)) {
    if (collectMemIntrinsicAccesses(CB, FromLoop, Out))
      return true;
    if (collectLibCallAccesses(CB, FromLoop, Out))
      return true;
    return false;
  }

  auto ShouldTrack = [&](const Value *Ptr) -> bool {
    SmallPtrSet<const Value *, 16> Visited;
    return isIndexedPointer(Ptr, 6, Visited);
  };

  if (auto *LdI = dyn_cast<LoadInst>(I)) {
    if (!ShouldTrack(LdI->getPointerOperand()))
      return false;
    TypeSize TS = DL.getTypeStoreSize(LdI->getType());
    if (!TS.isScalable())
      return addMemAccess(I, LdI->getPointerOperand(), false,
                          TS.getFixedValue(), FromLoop, Out);
  } else if (auto *SI = dyn_cast<StoreInst>(I)) {
    if (!ShouldTrack(SI->getPointerOperand()))
      return false;
    TypeSize TS = DL.getTypeStoreSize(SI->getValueOperand()->getType());
    if (!TS.isScalable())
      return addMemAccess(I, SI->getPointerOperand(), true, TS.getFixedValue(),
                          FromLoop, Out);
  } else if (auto *RMW = dyn_cast<AtomicRMWInst>(I)) {
    if (!ShouldTrack(RMW->getPointerOperand()))
      return false;
    TypeSize TS = DL.getTypeStoreSize(RMW->getValOperand()->getType());
    if (!TS.isScalable())
      return addMemAccess(I, RMW->getPointerOperand(), true, TS.getFixedValue(),
                          FromLoop, Out);
  } else if (auto *XCHG = dyn_cast<AtomicCmpXchgInst>(I)) {
    if (!ShouldTrack(XCHG->getPointerOperand()))
      return false;
    TypeSize TS = DL.getTypeStoreSize(XCHG->getCompareOperand()->getType());
    if (!TS.isScalable())
      return addMemAccess(I, XCHG->getPointerOperand(), true, TS.getFixedValue(),
                          FromLoop, Out);
  }

  return false;
}

bool fillIndexInfo(const Value *Ptr, const DataLayout &DL, AccessInfo &AI) {
  const Value *V = Ptr ? Ptr->stripPointerCasts() : nullptr;
  const auto *GEP = dyn_cast_or_null<GEPOperator>(V);
  if (!GEP)
    return false;

  int64_t ConstOff = 0;
  const Value *IndexVal = nullptr;
  uint64_t IndexScale = 0;

  for (auto GTI = gep_type_begin(GEP), GTE = gep_type_end(GEP); GTI != GTE;
       ++GTI) {
    Value *Idx = GTI.getOperand();
    if (GTI.isStruct()) {
      auto *ST = GTI.getStructType();
      auto *CI = dyn_cast<ConstantInt>(Idx);
      if (!ST || !CI)
        return false;
      const StructLayout *SL = DL.getStructLayout(ST);
      ConstOff += static_cast<int64_t>(SL->getElementOffset(CI->getZExtValue()));
      continue;
    }

    Type *ElemTy = GTI.getIndexedType();
    TypeSize ElemSize = DL.getTypeAllocSize(ElemTy);
    if (ElemSize.isScalable())
      return false;
    uint64_t Scale = ElemSize.getFixedValue();
    if (auto *CI = dyn_cast<ConstantInt>(Idx)) {
      ConstOff += static_cast<int64_t>(CI->getSExtValue()) *
                  static_cast<int64_t>(Scale);
      continue;
    }
    if (IndexVal)
      return false;
    IndexVal = Idx;
    IndexScale = Scale;
  }

  if (!IndexVal)
    return false;

  AI.IndexVal = IndexVal;
  AI.IndexScale = IndexScale;
  AI.ConstOffset = ConstOff;
  AI.HasIndex = true;
  return true;
}

void collectCmpConstraints(Function &F, SmallVectorImpl<CmpConstraint> &Out) {
  for (Instruction &I : instructions(F)) {
    if (auto *CB = dyn_cast<CallBase>(&I)) {
      const Function *Callee = CB->getCalledFunction();
      if (!Callee)
        continue;
      if (!Callee->getName().startswith("llvm.assume"))
        continue;
      Value *Cond = CB->getArgOperand(0);
      if (auto *Cmp = dyn_cast<ICmpInst>(Cond)) {
        CmpConstraint C;
        C.LHS = Cmp->getOperand(0);
        C.RHS = Cmp->getOperand(1);
        C.Pred = Cmp->getPredicate();
        C.Anchor = CB;
        C.FromAssume = true;
        Out.push_back(C);
      }
      continue;
    }

    auto *BI = dyn_cast<BranchInst>(&I);
    if (!BI || !BI->isConditional())
      continue;
    auto *Cmp = dyn_cast<ICmpInst>(BI->getCondition());
    if (!Cmp)
      continue;
    CmpConstraint C;
    C.LHS = Cmp->getOperand(0);
    C.RHS = Cmp->getOperand(1);
    C.Pred = Cmp->getPredicate();
    C.Anchor = Cmp;
    C.TrueBB = BI->getSuccessor(0);
    C.FalseBB = BI->getSuccessor(1);
    Out.push_back(C);
  }
}

llvm::SmallVector<CmpConstraint, 64> &getOrBuildConstraints(
    Function &F,
    DenseMap<const Function *, llvm::SmallVector<CmpConstraint, 64>> &Cache) {
  auto It = Cache.find(&F);
  if (It != Cache.end())
    return It->second;
  llvm::SmallVector<CmpConstraint, 64> Tmp;
  collectCmpConstraints(F, Tmp);
  auto Res = Cache.try_emplace(&F, std::move(Tmp));
  return Res.first->second;
}

const Instruction *getEntryUseInst(Function &F) {
  return F.getEntryBlock().getFirstNonPHIOrDbgOrLifetime();
}

FuncSummary &getOrBuildSummary(
    Function &F, FunctionAnalysisManager &FAM, SVF::SVFG *svfg,
    DenseMap<const Function *, llvm::SmallVector<CmpConstraint, 64>> &ConstraintCache,
    DenseMap<const Function *, FuncSummary> &SummaryCache) {
  auto It = SummaryCache.find(&F);
  if (It != SummaryCache.end() && It->second.BoundsBuilt)
    return It->second;
  FuncSummary &Sum = SummaryCache[&F];
  if (Sum.BoundsBuilt)
    return Sum;
  const Instruction *EntryI = getEntryUseInst(F);
  if (!EntryI) {
    Sum.BoundsBuilt = true;
    return Sum;
  }
  auto &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
  auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  auto &Constraints = getOrBuildConstraints(F, ConstraintCache);
  for (Argument &Arg : F.args()) {
    if (!Arg.getType()->isIntegerTy())
      continue;
    SmallPtrSet<const Value *, 8> Stack;
    RangeInfo R = getRangeWithConstraints(&Arg, EntryI, SE, Constraints, DT,
                                          svfg, 3, Stack, nullptr, nullptr);
    if (!R.Valid)
      continue;
    if (R.Dom == IntDomain::Unknown)
      R.Dom = IntDomain::Unsigned;
    if (!R.HasLower || !R.HasUpper)
      continue;
    Sum.ArgBounds[&Arg] = R;
  }
  Sum.BoundsBuilt = true;
  return Sum;
}

bool constraintApplies(const CmpConstraint &C, const Instruction *UseI,
                       const DominatorTree &DT,
                       CmpInst::Predicate &OutPred) {
  if (!C.Anchor || !UseI)
    return false;
  if (!DT.dominates(C.Anchor, UseI))
    return false;
  if (C.FromAssume) {
    OutPred = C.Pred;
    return true;
  }
  const BasicBlock *UseBB = UseI->getParent();
  if (C.TrueBB && DT.dominates(C.TrueBB, UseBB)) {
    OutPred = C.Pred;
    return true;
  }
  if (C.FalseBB && DT.dominates(C.FalseBB, UseBB)) {
    OutPred = CmpInst::getInversePredicate(C.Pred);
    return true;
  }
  return false;
}

IntDomain domainFromPredicate(CmpInst::Predicate Pred) {
  if (ICmpInst::isUnsigned(Pred))
    return IntDomain::Unsigned;
  if (ICmpInst::isSigned(Pred))
    return IntDomain::Signed;
  return IntDomain::Unknown;
}

bool updateDomain(RangeInfo &R, IntDomain NewDom) {
  if (NewDom == IntDomain::Unknown)
    return true;
  if (R.Dom == IntDomain::Unknown) {
    R.Dom = NewDom;
    return true;
  }
  if (R.Dom != NewDom) {
    R.Valid = false;
    return false;
  }
  return true;
}

bool applyUpperBound(ConstantRange &R, const APInt &Bound, bool Inclusive) {
  unsigned Width = R.getBitWidth();
  APInt Upper = Bound.zextOrTrunc(Width);
  if (Inclusive) {
    bool Ov = false;
    Upper = Upper.uadd_ov(APInt(Width, 1), Ov);
    if (Ov)
      return false;
  }
  ConstantRange Lim(APInt(Width, 0), Upper);
  R = R.intersectWith(Lim);
  return true;
}

bool applyUpperBoundFromRange(ConstantRange &R, const ConstantRange &BoundR,
                              bool Inclusive) {
  if (BoundR.isFullSet())
    return false;
  return applyUpperBound(R, BoundR.getUnsignedMax(), Inclusive);
}

bool applyLowerBound(ConstantRange &R, const APInt &Bound, bool Inclusive) {
  unsigned Width = R.getBitWidth();
  APInt Lower = Bound.zextOrTrunc(Width);
  if (!Inclusive) {
    bool Ov = false;
    Lower = Lower.uadd_ov(APInt(Width, 1), Ov);
    if (Ov)
      return false;
  }
  ConstantRange Lim(Lower, APInt(Width, 0));
  R = R.intersectWith(Lim);
  return true;
}

bool applyLowerBoundFromRange(ConstantRange &R, const ConstantRange &BoundR,
                              bool Inclusive) {
  if (BoundR.isFullSet() || BoundR.isWrappedSet())
    return false;
  return applyLowerBound(R, BoundR.getUnsignedMin(), Inclusive);
}

bool isLowerBoundPredicate(CmpInst::Predicate Pred) {
  return Pred == ICmpInst::ICMP_UGT || Pred == ICmpInst::ICMP_UGE ||
         Pred == ICmpInst::ICMP_SGT || Pred == ICmpInst::ICMP_SGE;
}

RangeInfo makeFullRangeInfo(unsigned Width) {
  RangeInfo R;
  R.Range = ConstantRange::getFull(Width);
  R.HasLower = false;
  R.HasUpper = false;
  R.Dom = IntDomain::Unknown;
  R.Valid = true;
  return R;
}

RangeInfo makeConstRangeInfo(const APInt &Val) {
  unsigned Width = Val.getBitWidth();
  RangeInfo R;
  APInt Upper = Val;
  bool Ov = false;
  Upper = Upper.uadd_ov(APInt(Width, 1), Ov);
  if (Ov) {
    R.Range = ConstantRange::getFull(Width);
    R.Valid = false;
    return R;
  }
  R.Range = ConstantRange(Val, Upper);
  R.HasLower = true;
  R.HasUpper = true;
  R.Dom = IntDomain::Unsigned;
  R.Valid = true;
  return R;
}

bool getUnsignedMinMax(const RangeInfo &R, APInt &Min, APInt &Max) {
  if (!R.Valid || !R.HasLower || !R.HasUpper)
    return false;
  if (R.Range.isFullSet() || R.Range.isWrappedSet())
    return false;
  Min = R.Range.getUnsignedMin();
  Max = R.Range.getUnsignedMax();
  return true;
}

bool intersectRangeInfo(RangeInfo &R, const RangeInfo &Other) {
  if (!R.Valid || !Other.Valid)
    return false;
  if (Other.Dom != IntDomain::Unknown) {
    if (!updateDomain(R, Other.Dom))
      return false;
  }
  ConstantRange OtherR = Other.Range;
  if (R.Range.getBitWidth() != OtherR.getBitWidth())
    OtherR = OtherR.zextOrTrunc(R.Range.getBitWidth());
  ConstantRange NewR = R.Range.intersectWith(OtherR);
  R.Range = NewR;
  if (Other.HasLower)
    R.HasLower = true;
  if (Other.HasUpper)
    R.HasUpper = true;
  if (R.Range.isEmptySet())
    return false;
  return true;
}

void zextOrTruncRangeInfo(RangeInfo &R, unsigned Width) {
  R.Range = R.Range.zextOrTrunc(Width);
}

RangeInfo makeRangeInfoFromSCEV(const SCEV *S, ScalarEvolution &SE) {
  if (!S)
    return makeFullRangeInfo(1);
  RangeInfo R = makeFullRangeInfo(S->getType()->getIntegerBitWidth());
  R.Range = SE.getUnsignedRange(S);
  if (!R.Range.isFullSet() && !R.Range.isWrappedSet()) {
    R.HasLower = true;
    R.HasUpper = true;
  }
  R.Dom = IntDomain::Unsigned;
  return R;
}

bool isUpperBoundPredicate(CmpInst::Predicate Pred) {
  return Pred == ICmpInst::ICMP_ULT || Pred == ICmpInst::ICMP_ULE ||
         Pred == ICmpInst::ICMP_SLT || Pred == ICmpInst::ICMP_SLE;
}

bool getConstIntValue(const Value *V, APInt &Out) {
  if (const auto *CI = dyn_cast<ConstantInt>(V)) {
    Out = CI->getValue();
    return true;
  }
  return false;
}

bool buildUnsignedRangeFromMinMax(const APInt &Min, const APInt &Max,
                                  ConstantRange &Out) {
  if (Min.getBitWidth() != Max.getBitWidth())
    return false;
  if (Min.ugt(Max))
    return false;
  bool Ov = false;
  APInt Upper = Max.uadd_ov(APInt(Min.getBitWidth(), 1), Ov);
  if (Ov)
    return false;
  Out = ConstantRange(Min, Upper);
  return true;
}

bool buildAddRange(const ConstantRange &BaseR, const APInt &Add,
                   ConstantRange &Out) {
  if (BaseR.isFullSet())
    return false;
  unsigned Width = BaseR.getBitWidth();
  APInt C = Add.zextOrTrunc(Width);
  if (C.isNegative())
    return false;
  APInt Min = BaseR.getUnsignedMin();
  APInt Max = BaseR.getUnsignedMax();
  bool Ov = false;
  APInt MinAdd = Min.uadd_ov(C, Ov);
  if (Ov)
    return false;
  APInt MaxAdd = Max.uadd_ov(C, Ov);
  if (Ov)
    return false;
  return buildUnsignedRangeFromMinMax(MinAdd, MaxAdd, Out);
}

bool buildSubRange(const ConstantRange &BaseR, const APInt &Sub,
                   ConstantRange &Out) {
  if (BaseR.isFullSet())
    return false;
  unsigned Width = BaseR.getBitWidth();
  APInt C = Sub.zextOrTrunc(Width);
  if (C.isNegative())
    return false;
  APInt Min = BaseR.getUnsignedMin();
  APInt Max = BaseR.getUnsignedMax();
  if (Min.ult(C))
    return false;
  bool Ov = false;
  APInt MinSub = Min.usub_ov(C, Ov);
  if (Ov)
    return false;
  APInt MaxSub = Max.usub_ov(C, Ov);
  if (Ov)
    return false;
  return buildUnsignedRangeFromMinMax(MinSub, MaxSub, Out);
}

bool buildMulRange(const ConstantRange &BaseR, const APInt &Mul,
                   ConstantRange &Out) {
  if (BaseR.isFullSet())
    return false;
  unsigned Width = BaseR.getBitWidth();
  APInt C = Mul.zextOrTrunc(Width);
  if (C.isNegative())
    return false;
  APInt Min = BaseR.getUnsignedMin();
  APInt Max = BaseR.getUnsignedMax();
  bool Ov = false;
  APInt MinMul = Min.umul_ov(C, Ov);
  if (Ov)
    return false;
  APInt MaxMul = Max.umul_ov(C, Ov);
  if (Ov)
    return false;
  return buildUnsignedRangeFromMinMax(MinMul, MaxMul, Out);
}

bool buildAffineRange(const ConstantRange &BaseR, const APInt &Mul,
                      const APInt &Add, ConstantRange &Out) {
  unsigned Width = BaseR.getBitWidth();
  APInt M = Mul.zextOrTrunc(Width);
  APInt A = Add.zextOrTrunc(Width);
  ConstantRange Tmp = BaseR;
  if (!M.isOneValue()) {
    if (M.isNullValue()) {
      if (!buildUnsignedRangeFromMinMax(APInt(Width, 0), APInt(Width, 0), Tmp))
        return false;
    } else if (!buildMulRange(BaseR, M, Tmp)) {
      return false;
    }
  }
  if (!A.isNullValue()) {
    ConstantRange Added = ConstantRange::getFull(Width);
    if (!buildAddRange(Tmp, A, Added))
      return false;
    Tmp = Added;
  }
  Out = Tmp;
  return true;
}

bool getLinearForm(const Value *V, const Argument *&Arg, APInt &Mul, APInt &Add,
                   unsigned Depth) {
  if (!V || Depth == 0)
    return false;
  V = stripIntCasts(V);
  if (!V || !V->getType()->isIntegerTy())
    return false;
  if (const auto *A = dyn_cast<Argument>(V)) {
    Arg = A;
    unsigned Width = A->getType()->getIntegerBitWidth();
    Mul = APInt(Width, 1);
    Add = APInt(Width, 0);
    return true;
  }
  if (const auto *BO = dyn_cast<BinaryOperator>(V)) {
    APInt C;
    const Value *Other = nullptr;
    unsigned Op = BO->getOpcode();
    if (Op == Instruction::Add) {
      if (getConstIntValue(BO->getOperand(0), C))
        Other = BO->getOperand(1);
      else if (getConstIntValue(BO->getOperand(1), C))
        Other = BO->getOperand(0);
      else
        return false;
      if (C.isNegative())
        return false;
      if (!getLinearForm(Other, Arg, Mul, Add, Depth - 1))
        return false;
      bool Ov = false;
      Add = Add.uadd_ov(C.zextOrTrunc(Add.getBitWidth()), Ov);
      return !Ov;
    }
    if (Op == Instruction::Sub) {
      if (!getConstIntValue(BO->getOperand(1), C))
        return false;
      if (C.isNegative())
        return false;
      if (!getLinearForm(BO->getOperand(0), Arg, Mul, Add, Depth - 1))
        return false;
      bool Ov = false;
      Add = Add.usub_ov(C.zextOrTrunc(Add.getBitWidth()), Ov);
      return !Ov;
    }
    if (Op == Instruction::Mul) {
      if (getConstIntValue(BO->getOperand(0), C))
        Other = BO->getOperand(1);
      else if (getConstIntValue(BO->getOperand(1), C))
        Other = BO->getOperand(0);
      else
        return false;
      if (C.isNegative())
        return false;
      if (!getLinearForm(Other, Arg, Mul, Add, Depth - 1))
        return false;
      bool Ov = false;
      Mul = Mul.umul_ov(C.zextOrTrunc(Mul.getBitWidth()), Ov);
      if (Ov)
        return false;
      Add = Add.umul_ov(C.zextOrTrunc(Add.getBitWidth()), Ov);
      return !Ov;
    }
  }
  return false;
}

bool isLengthFuncName(StringRef Name) {
  return Name == "strlen" || Name == "strnlen" || Name == "wcslen" ||
         Name == "wcsnlen";
}

const Value *getLengthCallArg(const Value *V, const Value *&MaxArg) {
  MaxArg = nullptr;
  const auto *CB = dyn_cast<CallBase>(V);
  if (!CB)
    return nullptr;
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return nullptr;
  if (!isLengthFuncName(Callee->getName()))
    return nullptr;
  if (CB->arg_size() < 1)
    return nullptr;
  if ((Callee->getName() == "strnlen" || Callee->getName() == "wcsnlen") &&
      CB->arg_size() >= 2)
    MaxArg = CB->getArgOperand(1);
  return CB->getArgOperand(0);
}

RangeInfo getRangeWithConstraints(
    const Value *V, const Instruction *UseI, ScalarEvolution &SE,
    const SmallVectorImpl<CmpConstraint> &Constraints, const DominatorTree &DT,
    SVF::SVFG *svfg, unsigned Depth, SmallPtrSetImpl<const Value *> &Stack,
    const Value *AccessBase, const SCEV *AccessSize) {
  if (!V)
    return makeFullRangeInfo(1);
  V = stripIntCasts(V);
  if (!V || !V->getType()->isIntegerTy())
    return makeFullRangeInfo(1);
  unsigned Width = V->getType()->getIntegerBitWidth();
  if (Depth == 0)
    return makeFullRangeInfo(Width);
  if (!Stack.insert(V).second) {
    RangeInfo R = makeFullRangeInfo(Width);
    R.Range = SE.getUnsignedRange(SE.getSCEV(const_cast<Value *>(V)));
    if (!R.Range.isFullSet() && !R.Range.isWrappedSet()) {
      R.HasLower = true;
      R.HasUpper = true;
    }
    return R;
  }

  RangeInfo R = makeFullRangeInfo(Width);
  R.Range = SE.getUnsignedRange(SE.getSCEV(const_cast<Value *>(V)));
  if (!R.Range.isFullSet() && !R.Range.isWrappedSet()) {
    R.HasLower = true;
    R.HasUpper = true;
  }
  applySelectBounds(V, R);

  const Value *MaxArg = nullptr;
  const Value *LenArg = getLengthCallArg(V, MaxArg);
  if (LenArg && AccessBase && AccessSize) {
    if (matchesBase(LenArg, AccessBase)) {
      ConstantRange SizeR = SE.getUnsignedRange(AccessSize);
      applyUpperBoundFromRange(R.Range, SizeR, true);
      R.HasUpper = true;
      if (MaxArg) {
        RangeInfo MaxR = getRangeWithConstraints(
            MaxArg, UseI, SE, Constraints, DT, svfg, Depth - 1, Stack,
            AccessBase, AccessSize);
        if (MaxR.Valid && MaxR.HasUpper) {
          applyUpperBoundFromRange(R.Range, MaxR.Range, true);
          R.HasUpper = true;
        }
      }
    }
  }

  for (const auto &C : Constraints) {
    CmpInst::Predicate Pred;
    if (!constraintApplies(C, UseI, DT, Pred))
      continue;
    const Value *LHS = stripIntCasts(C.LHS);
    const Value *RHS = stripIntCasts(C.RHS);
    const Value *Other = nullptr;
    CmpInst::Predicate UsePred = Pred;
    if (areEquivalentValues(LHS, V, svfg)) {
      Other = RHS;
    } else if (areEquivalentValues(RHS, V, svfg)) {
      Other = LHS;
      UsePred = ICmpInst::getSwappedPredicate(Pred);
    } else {
      continue;
    }
    if (!updateDomain(R, domainFromPredicate(UsePred)))
      break;
    RangeInfo OtherR = getRangeWithConstraints(
        Other, UseI, SE, Constraints, DT, svfg, Depth - 1, Stack, AccessBase,
        AccessSize);
    if (!OtherR.Valid) {
      R.Valid = false;
      break;
    }
    if (isUpperBoundPredicate(UsePred) && OtherR.HasUpper) {
      applyUpperBoundFromRange(R.Range, OtherR.Range,
                               UsePred == ICmpInst::ICMP_ULE ||
                                   UsePred == ICmpInst::ICMP_SLE);
      R.HasUpper = true;
    } else if (isLowerBoundPredicate(UsePred) && OtherR.HasLower) {
      applyLowerBoundFromRange(R.Range, OtherR.Range,
                               UsePred == ICmpInst::ICMP_UGE ||
                                   UsePred == ICmpInst::ICMP_SGE);
      R.HasLower = true;
    }
  }

  if (const auto *BO = dyn_cast<BinaryOperator>(V)) {
    unsigned Op = BO->getOpcode();
    const Value *Other = nullptr;
    APInt C;
    RangeInfo OtherR = makeFullRangeInfo(Width);
    ConstantRange AffR = ConstantRange::getFull(Width);
    bool HasAffine = false;
    if (Op == Instruction::Add) {
      if (getConstIntValue(BO->getOperand(0), C))
        Other = BO->getOperand(1);
      else if (getConstIntValue(BO->getOperand(1), C))
        Other = BO->getOperand(0);
      if (Other && !C.isNegative()) {
        OtherR = getRangeWithConstraints(Other, UseI, SE, Constraints, DT, svfg,
                                         Depth - 1, Stack, AccessBase,
                                         AccessSize);
        HasAffine = buildAddRange(OtherR.Range, C, AffR);
      }
    } else if (Op == Instruction::Sub) {
      if (getConstIntValue(BO->getOperand(1), C)) {
        if (!C.isNegative()) {
          Other = BO->getOperand(0);
          OtherR =
              getRangeWithConstraints(Other, UseI, SE, Constraints, DT, svfg,
                                       Depth - 1, Stack, AccessBase, AccessSize);
          HasAffine = buildSubRange(OtherR.Range, C, AffR);
        }
      }
    } else if (Op == Instruction::Mul) {
      if (getConstIntValue(BO->getOperand(0), C))
        Other = BO->getOperand(1);
      else if (getConstIntValue(BO->getOperand(1), C))
        Other = BO->getOperand(0);
      if (Other && !C.isNegative()) {
        OtherR = getRangeWithConstraints(Other, UseI, SE, Constraints, DT, svfg,
                                         Depth - 1, Stack, AccessBase,
                                         AccessSize);
        HasAffine = buildMulRange(OtherR.Range, C, AffR);
      }
    }
    if (HasAffine) {
      R.Range = R.Range.intersectWith(AffR);
      if (!AffR.isFullSet() && !AffR.isWrappedSet()) {
        R.HasLower = true;
        R.HasUpper = true;
      }
    }
  }

  if (R.Dom == IntDomain::Unsigned && !R.HasLower) {
    applyLowerBound(R.Range, APInt(Width, 0), true);
    R.HasLower = true;
  }

  Stack.erase(V);
  return R;
}

void applySelectBounds(const Value *V, RangeInfo &R) {
  const auto *SI = dyn_cast<SelectInst>(V);
  if (!SI)
    return;
  const auto *CI = dyn_cast<ConstantInt>(SI->getFalseValue());
  const Value *TV = SI->getTrueValue();
  auto *Cmp = dyn_cast<ICmpInst>(SI->getCondition());
  if (!CI || !TV || !Cmp)
    return;
  if (Cmp->getOperand(0) != TV || Cmp->getOperand(1) != CI)
    return;
  IntDomain Dom = domainFromPredicate(Cmp->getPredicate());
  if (!updateDomain(R, Dom))
    return;
  if (isUpperBoundPredicate(Cmp->getPredicate())) {
    applyUpperBound(R.Range, CI->getValue(),
                    Cmp->getPredicate() == ICmpInst::ICMP_ULE ||
                        Cmp->getPredicate() == ICmpInst::ICMP_SLE);
    R.HasUpper = true;
  } else if (isLowerBoundPredicate(Cmp->getPredicate())) {
    applyLowerBound(R.Range, CI->getValue(),
                    Cmp->getPredicate() == ICmpInst::ICMP_UGE ||
                        Cmp->getPredicate() == ICmpInst::ICMP_SGE);
    R.HasLower = true;
  }
}

bool getArgRangeFromCallersInternal(
    const Argument *Arg,
    const DenseMap<const Function *, llvm::SmallVector<const CallBase *, 8>> &Callers,
    FunctionAnalysisManager &FAM, SVF::SVFG *svfg,
    DenseMap<const Function *, llvm::SmallVector<CmpConstraint, 64>> &ConstraintCache,
    DenseMap<const Function *, FuncSummary> &SummaryCache,
    unsigned Depth, RangeInfo &Out,
    SmallPtrSetImpl<const Function *> &Visited) {
  if (!Arg || Depth == 0)
    return false;
  if (!Arg->getType()->isIntegerTy())
    return false;
  const Function *Callee = Arg->getParent();
  if (!Callee)
    return false;
  if (!Visited.insert(Callee).second)
    return false;
  auto It = Callers.find(Callee);
  if (It == Callers.end())
    return false;

  unsigned Width = Arg->getType()->getIntegerBitWidth();
  bool Any = false;
  RangeInfo Acc = makeFullRangeInfo(Width);
  for (const CallBase *CB : It->second) {
    if (!CB || Arg->getArgNo() >= CB->arg_size())
      return false;
    Function *Caller = const_cast<Function *>(CB->getFunction());
    if (!Caller || Caller->isDeclaration())
      return false;
    const Value *Actual = CB->getArgOperand(Arg->getArgNo());
    auto &SE = FAM.getResult<ScalarEvolutionAnalysis>(*Caller);
    auto &DT = FAM.getResult<DominatorTreeAnalysis>(*Caller);
    auto &Constraints = getOrBuildConstraints(*Caller, ConstraintCache);
    SmallPtrSet<const Value *, 8> Stack;
    RangeInfo R = makeFullRangeInfo(Width);
    if (const auto *CallerArg = dyn_cast<Argument>(stripIntCasts(Actual))) {
      FuncSummary &Sum =
          getOrBuildSummary(*Caller, FAM, svfg, ConstraintCache, SummaryCache);
      auto ItS = Sum.ArgBounds.find(CallerArg);
      if (ItS != Sum.ArgBounds.end())
        R = ItS->second;
    }
    if (R.Range.isFullSet()) {
      R = getRangeWithConstraints(Actual, CB, SE, Constraints, DT, svfg, 3,
                                  Stack, nullptr, nullptr);
    }
    const Argument *BaseArg = nullptr;
    APInt Mul;
    APInt Add;
    if (getLinearForm(Actual, BaseArg, Mul, Add, 4)) {
      RangeInfo ParentR =
          makeFullRangeInfo(BaseArg->getType()->getIntegerBitWidth());
      if (getArgRangeFromCallersInternal(BaseArg, Callers, FAM, svfg,
                                         ConstraintCache, SummaryCache,
                                         Depth - 1, ParentR, Visited)) {
        zextOrTruncRangeInfo(ParentR, Width);
        ConstantRange AffR = ConstantRange::getFull(Width);
        if (buildAffineRange(ParentR.Range, Mul, Add, AffR)) {
          RangeInfo AffRI = makeFullRangeInfo(Width);
          AffRI.Range = AffR;
          if (!AffR.isFullSet() && !AffR.isWrappedSet()) {
            AffRI.HasLower = true;
            AffRI.HasUpper = true;
          }
          AffRI.Dom = ParentR.Dom;
          if (R.Range.isFullSet())
            R = AffRI;
          else
            intersectRangeInfo(R, AffRI);
        }
      }
    }
    if (!R.Valid || R.Range.isFullSet())
      return false;
    zextOrTruncRangeInfo(R, Width);
    if (!Any)
      Acc = R;
    else
      intersectRangeInfo(Acc, R);
    if (Acc.Range.isEmptySet())
      return false;
    Any = true;
  }
  if (!Any)
    return false;
  Out = Acc;
  if (Out.Dom == IntDomain::Unknown)
    Out.Dom = IntDomain::Unsigned;
  return true;
}

bool getArgRangeFromCallers(
    const Argument *Arg,
    const DenseMap<const Function *, llvm::SmallVector<const CallBase *, 8>> &Callers,
    FunctionAnalysisManager &FAM, SVF::SVFG *svfg,
    DenseMap<const Function *, llvm::SmallVector<CmpConstraint, 64>> &ConstraintCache,
    DenseMap<const Function *, FuncSummary> &SummaryCache,
    unsigned Depth, RangeInfo &Out) {
  SmallPtrSet<const Function *, 8> Visited;
  return getArgRangeFromCallersInternal(Arg, Callers, FAM, svfg,
                                        ConstraintCache, SummaryCache, Depth,
                                        Out, Visited);
}

bool getArgPtrSizeFromCallersInternal(
    const Argument *Arg,
    const DenseMap<const Function *, llvm::SmallVector<const CallBase *, 8>> &Callers,
    FunctionAnalysisManager &FAM, SVF::SVFG *svfg,
    DenseMap<const Function *, llvm::SmallVector<CmpConstraint, 64>> &ConstraintCache,
    DenseMap<const Function *, FuncSummary> &SummaryCache,
    const DataLayout &DL, unsigned Depth, RangeInfo &Out,
    SmallPtrSetImpl<const Function *> &Visited) {
  if (!Arg || Depth == 0)
    return false;
  if (!Arg->getType()->isPointerTy())
    return false;
  const Function *Callee = Arg->getParent();
  if (!Callee)
    return false;
  FuncSummary &Sum =
      getOrBuildSummary(*const_cast<Function *>(Callee), FAM, svfg,
                        ConstraintCache, SummaryCache);
  auto ItS = Sum.ArgPtrSize.find(Arg);
  if (ItS != Sum.ArgPtrSize.end()) {
    Out = ItS->second;
    return Out.Valid;
  }
  if (!Visited.insert(Callee).second)
    return false;
  auto It = Callers.find(Callee);
  if (It == Callers.end())
    return false;

  unsigned PtrBits = DL.getPointerSizeInBits();
  RangeInfo Acc = makeFullRangeInfo(PtrBits);
  bool Any = false;
  for (const CallBase *CB : It->second) {
    if (!CB || Arg->getArgNo() >= CB->arg_size())
      return false;
    Function *Caller = const_cast<Function *>(CB->getFunction());
    if (!Caller || Caller->isDeclaration())
      return false;
    auto &SE = FAM.getResult<ScalarEvolutionAnalysis>(*Caller);
    const Value *Actual = CB->getArgOperand(Arg->getArgNo());
    const Value *Base = getBaseObject(Actual);
    if (!Base)
      return false;

    RangeInfo BaseSize = makeFullRangeInfo(PtrBits);
    if (const auto *BaseArg = dyn_cast<Argument>(Base)) {
      if (!getArgPtrSizeFromCallersInternal(BaseArg, Callers, FAM, svfg,
                                            ConstraintCache, SummaryCache, DL,
                                            Depth - 1, BaseSize, Visited))
        return false;
    } else {
      const SCEV *SizeS = nullptr;
      if (!getObjectSizeSCEV(Base, DL, SE, SizeS) &&
          !getStaticTypeSizeSCEV(Base, DL, SE, SizeS))
        return false;
      BaseSize = makeRangeInfoFromSCEV(SizeS, SE);
      if (BaseSize.Dom == IntDomain::Unknown)
        BaseSize.Dom = IntDomain::Unsigned;
    }
    if (!BaseSize.Valid || !BaseSize.HasLower || !BaseSize.HasUpper)
      return false;

    const SCEV *OffS = nullptr;
    if (!getOffsetSCEV(Actual, Base, DL, SE, OffS))
      return false;
    RangeInfo OffR = makeRangeInfoFromSCEV(OffS, SE);
    if (!OffR.Valid || !OffR.HasLower || !OffR.HasUpper)
      return false;

    APInt BaseMin;
    APInt BaseMax;
    APInt OffMin;
    APInt OffMax;
    if (!getUnsignedMinMax(BaseSize, BaseMin, BaseMax))
      return false;
    if (!getUnsignedMinMax(OffR, OffMin, OffMax))
      return false;
    if (OffMax.ugt(BaseMin))
      return false;
    APInt EffMin = BaseMin - OffMax;
    APInt EffMax = BaseMax - OffMin;
    if (EffMax.ult(EffMin))
      return false;

    RangeInfo Eff = makeFullRangeInfo(PtrBits);
    if (!buildUnsignedRangeFromMinMax(EffMin, EffMax, Eff.Range))
      return false;
    Eff.HasLower = true;
    Eff.HasUpper = true;
    Eff.Dom = IntDomain::Unsigned;

    if (!Any)
      Acc = Eff;
    else
      intersectRangeInfo(Acc, Eff);
    if (Acc.Range.isEmptySet())
      return false;
    Any = true;
  }
  if (!Any)
    return false;
  Acc.Dom = IntDomain::Unsigned;
  Acc.Valid = true;
  Sum.ArgPtrSize[Arg] = Acc;
  Out = Acc;
  return true;
}

bool getArgPtrSizeFromCallers(
    const Argument *Arg,
    const DenseMap<const Function *, llvm::SmallVector<const CallBase *, 8>> &Callers,
    FunctionAnalysisManager &FAM, SVF::SVFG *svfg,
    DenseMap<const Function *, llvm::SmallVector<CmpConstraint, 64>> &ConstraintCache,
    DenseMap<const Function *, FuncSummary> &SummaryCache,
    const DataLayout &DL, unsigned Depth, RangeInfo &Out) {
  SmallPtrSet<const Function *, 8> Visited;
  return getArgPtrSizeFromCallersInternal(Arg, Callers, FAM, svfg,
                                          ConstraintCache, SummaryCache, DL,
                                          Depth, Out, Visited);
}

bool getIndexRange(const AccessInfo &AI, ScalarEvolution &SE,
                   const SmallVectorImpl<CmpConstraint> &Constraints,
                   const DominatorTree &DT, SVF::SVFG *svfg,
                   const Value *AccessBase, const SCEV *AccessSize,
                   RangeInfo &Out) {
  if (!AI.HasIndex || !AI.IndexVal || !AI.Inst)
    return false;
  SmallPtrSet<const Value *, 8> Stack;
  Out = getRangeWithConstraints(AI.IndexVal, AI.Inst, SE, Constraints, DT, svfg,
                                3, Stack, AccessBase, AccessSize);
  return Out.Valid && Out.HasLower && Out.HasUpper &&
         !Out.Range.isFullSet();
}

bool getIVAndInc(const Value *V, const PHINode *&IV, const Instruction *&Inc, APInt &Step) {
  IV = nullptr;
  Inc = nullptr;
  Step = APInt(1, 0);
  if (const auto *PN = dyn_cast<PHINode>(V)) {
    IV = PN;
    for (const Value *In : PN->incoming_values()) {
      const auto *BO = dyn_cast<BinaryOperator>(In);
      if (!BO || BO->getOpcode() != Instruction::Add)
        continue;
      if (BO->getOperand(0) != PN && BO->getOperand(1) != PN)
        continue;
      const Value *Other = BO->getOperand(0) == PN ? BO->getOperand(1) : BO->getOperand(0);
      const auto *CI = dyn_cast<ConstantInt>(Other);
      if (!CI)
        continue;
      Inc = BO;
      Step = CI->getValue();
      return true;
    }
  }
  if (const auto *BO = dyn_cast<BinaryOperator>(V)) {
    if (BO->getOpcode() != Instruction::Add)
      return false;
    const auto *CI = dyn_cast<ConstantInt>(BO->getOperand(1));
    const auto *PN = dyn_cast<PHINode>(BO->getOperand(0));
    if (!CI || !PN) {
      CI = dyn_cast<ConstantInt>(BO->getOperand(0));
      PN = dyn_cast<PHINode>(BO->getOperand(1));
      if (!CI || !PN)
        return false;
    }
    IV = PN;
    Inc = BO;
    Step = CI->getValue();
    return true;
  }
  return false;
}

bool adjustIndexRangeOffByOne(const AccessInfo &AI, LoopInfo &LI,
                              ConstantRange &IdxR) {
  if (!AI.FromLoop || !AI.HasIndex || !AI.IndexVal || !AI.Inst)
    return false;
  const Loop *L = LI.getLoopFor(AI.Inst->getParent());
  if (!L)
    return false;

  const PHINode *IV = nullptr;
  const Instruction *Inc = nullptr;
  APInt Step;
  if (!getIVAndInc(AI.IndexVal, IV, Inc, Step))
    return false;
  if (!Inc || !IV || Step.isNullValue())
    return false;
  if (Step.isNegative())
    return false;
  if (AI.IndexVal == Inc)
    return false;

  auto checkCmp = [&](BasicBlock *BB) -> bool {
    if (!BB)
      return false;
    auto *Term = BB->getTerminator();
    auto *BI = dyn_cast<BranchInst>(Term);
    if (!BI || !BI->isConditional())
      return false;
    auto *Cmp = dyn_cast<ICmpInst>(BI->getCondition());
    if (!Cmp)
      return false;
    if (Cmp->getOperand(0) != Inc && Cmp->getOperand(1) != Inc)
      return false;
    auto Pred = Cmp->getPredicate();
    if (Pred != ICmpInst::ICMP_ULT && Pred != ICmpInst::ICMP_ULE &&
        Pred != ICmpInst::ICMP_SLT && Pred != ICmpInst::ICMP_SLE)
      return false;
    return true;
  };

  if (!checkCmp(L->getHeader()) && !checkCmp(L->getLoopLatch()))
    return false;

  APInt OffMax = IdxR.getUnsignedMax();
  APInt StepAdj = Step.zextOrTrunc(OffMax.getBitWidth());
  if (OffMax.ult(StepAdj))
    return false;
  APInt NewMax = OffMax - StepAdj;
  APInt Lower = IdxR.getUnsignedMin();
  unsigned Width = OffMax.getBitWidth();
  bool Ov = false;
  APInt Upper = NewMax.uadd_ov(APInt(Width, 1), Ov);
  if (Ov)
    return false;
  IdxR = ConstantRange(Lower, Upper);
  return true;
}

bool isPointerSlot(const Value *V) {
  if (!V)
    return false;
  if (const auto *AI = dyn_cast<AllocaInst>(V)) {
    Type *Ty = AI->getAllocatedType();
    return Ty && Ty->isPointerTy();
  }
  if (const auto *GV = dyn_cast<GlobalVariable>(V)) {
    Type *Ty = GV->getValueType();
    return Ty && Ty->isPointerTy();
  }
  return false;
}

const Value *getPTASingletonObj(const Value *Ptr, SVF::SVFG *svfg) {
  if (!Ptr || !svfg)
    return nullptr;
  SVF::PAG *P = svfg->getPAG();
  if (!P || !P->hasValueNode(Ptr))
    return nullptr;
  SVF::NodeID vNodeId = P->getValueNode(Ptr);
  const SVF::NodeBS &pts = svfg->getPTA()->getPts(vNodeId);
  if (pts.count() != 1)
    return nullptr;
  SVF::NodeID objId = *pts.begin();
  if (!P->hasGNode(objId))
    return nullptr;
  SVF::PAGNode *ObjNode = P->getPAGNode(objId);
  if (ObjNode && ObjNode->hasValue())
    return ObjNode->getValue();
  return nullptr;
}

const Value *getCanonicalKey(const Value *V, SVF::SVFG *svfg) {
  const Value *Raw = stripIntCasts(V);
  if (!Raw)
    return nullptr;
  if (const auto *LI = dyn_cast<LoadInst>(Raw)) {
    const Value *Ptr = LI->getPointerOperand()->stripPointerCasts();
    if (isPointerSlot(Ptr))
      return Ptr;
    if (const Value *Obj = getPTASingletonObj(Ptr, svfg))
      return Obj;
    return Raw;
  }
  return Raw;
}

bool areEquivalentValues(const Value *A, const Value *B, SVF::SVFG *svfg) {
  const Value *KA = getCanonicalKey(A, svfg);
  const Value *KB = getCanonicalKey(B, svfg);
  return KA && KB && KA == KB;
}

const Value *resolveBaseValue(const Value *V, unsigned Depth,
                              SmallPtrSet<const Value *, 16> &Visited) {
  if (!V || Depth == 0)
    return nullptr;
  V = V->stripPointerCasts();
  if (!Visited.insert(V).second)
    return nullptr;

  if (const auto *GEP = dyn_cast<GEPOperator>(V))
    return resolveBaseValue(GEP->getPointerOperand(), Depth - 1, Visited);
  if (isa<AllocaInst>(V) || isa<GlobalVariable>(V))
    return V;
  if (const auto *CB = dyn_cast<CallBase>(V)) {
    if (DPP::isWrapperAllocCall(CB))
      return V;
    const Function *Callee = CB->getCalledFunction();
    if (!Callee)
      return nullptr;
    StringRef Name = Callee->getName();
    if (DPP::isKnownAllocFunction(Name) || DPP::matchesBuiltinNewPrefix(Name) ||
        Name.startswith("operator new"))
      return V;
    return nullptr;
  }
  if (const auto *LI = dyn_cast<LoadInst>(V)) {
    llvm::SmallVector<const Value *, 4> Stored;
    collectStoredValues(LI->getPointerOperand(), Stored);
    if (Stored.size() != 1)
      return nullptr;
    return resolveBaseValue(Stored.front(), Depth - 1, Visited);
  }
  if (const auto *PN = dyn_cast<PHINode>(V)) {
    const Value *Base = nullptr;
    for (const Value *In : PN->incoming_values()) {
      SmallPtrSet<const Value *, 16> LocalVisited;
      const Value *InBase = resolveBaseValue(In, Depth - 1, LocalVisited);
      if (!InBase)
        return nullptr;
      if (Base && Base != InBase)
        return nullptr;
      Base = InBase;
    }
    return Base;
  }
  if (const auto *SI = dyn_cast<SelectInst>(V)) {
    SmallPtrSet<const Value *, 16> TrueVisited;
    SmallPtrSet<const Value *, 16> FalseVisited;
    const Value *TBase = resolveBaseValue(SI->getTrueValue(), Depth - 1, TrueVisited);
    const Value *FBase = resolveBaseValue(SI->getFalseValue(), Depth - 1, FalseVisited);
    if (TBase && FBase && TBase == FBase)
      return TBase;
    return nullptr;
  }
  if (const auto *Arg = dyn_cast<Argument>(V)) {
    if (Arg->getType()->isPointerTy())
      return Arg;
  }
  if (const auto *I2P = dyn_cast<IntToPtrInst>(V)) {
    return resolveBaseValue(I2P->getOperand(0), Depth - 1, Visited);
  }

  return nullptr;
}

bool matchesBase(const Value *V, const Value *Base) {
  if (!V || !Base)
    return false;
  if (V == Base)
    return true;
  SmallPtrSet<const Value *, 16> Visited;
  const Value *Resolved = resolveBaseValue(V, 6, Visited);
  return Resolved && Resolved == Base;
}

const Value *getBaseObject(const Value *Ptr) {
  if (!Ptr)
    return nullptr;
  SmallPtrSet<const Value *, 16> Visited;
  if (const Value *Resolved = resolveBaseValue(Ptr, 6, Visited))
    return Resolved;
  const Value *Base = getUnderlyingObject(Ptr);
  if (isPointerSlot(Base))
    return nullptr;
  return Base;
}

bool getObjectSizeSCEV(const Value *Base, const DataLayout &DL,
                       ScalarEvolution &SE, const SCEV *&Size) {
  if (!Base)
    return false;
  unsigned PtrBits = DL.getPointerSizeInBits();

  if (const auto *AI = dyn_cast<AllocaInst>(Base)) {
    TypeSize ElemSize = DL.getTypeAllocSize(AI->getAllocatedType());
    if (ElemSize.isScalable())
      return false;
    const SCEV *ElemS =
        SE.getConstant(APInt(PtrBits, ElemSize.getFixedValue()));
    if (AI->isArrayAllocation()) {
      const SCEV *ArrS = SE.getSCEV(const_cast<Value *>(AI->getArraySize()));
      Size = SE.getMulExpr(ElemS, ArrS);
    } else {
      Size = ElemS;
    }
    return true;
  }
  if (const auto *GV = dyn_cast<GlobalVariable>(Base)) {
    TypeSize ElemSize = DL.getTypeAllocSize(GV->getValueType());
    if (ElemSize.isScalable())
      return false;
    Size = SE.getConstant(APInt(PtrBits, ElemSize.getFixedValue()));
    return true;
  }
  if (const auto *CB = dyn_cast<CallBase>(Base)) {
    if (DPP::isWrapperAllocCall(CB))
      return false;
    const Function *Callee = CB->getCalledFunction();
    if (!Callee)
      return false;
    StringRef Name = Callee->getName();
    if (!DPP::isKnownAllocFunction(Name) && !DPP::matchesBuiltinNewPrefix(Name) &&
        !Name.startswith("operator new"))
      return false;
    if (Name == "calloc" && CB->arg_size() >= 2) {
      const SCEV *N = SE.getSCEV(const_cast<Value *>(CB->getArgOperand(0)));
      const SCEV *S = SE.getSCEV(const_cast<Value *>(CB->getArgOperand(1)));
      Size = SE.getMulExpr(N, S);
      return true;
    }
    if (Name == "realloc" && CB->arg_size() >= 2) {
      Size = SE.getSCEV(const_cast<Value *>(CB->getArgOperand(1)));
      return true;
    }
    if (CB->arg_size() >= 1) {
      Size = SE.getSCEV(const_cast<Value *>(CB->getArgOperand(0)));
      return true;
    }
  }

  return false;
}

bool getStaticTypeSizeSCEV(const Value *Base, const DataLayout &DL,
                           ScalarEvolution &SE, const SCEV *&Size) {
  if (!Base || !Base->getType()->isPointerTy())
    return false;
  Type *ElemTy = Base->getType()->getPointerElementType();
  if (!ElemTy || (!ElemTy->isStructTy() && !ElemTy->isArrayTy()))
    return false;
  if (!ElemTy->isSized())
    return false;
  TypeSize ElemSize = DL.getTypeAllocSize(ElemTy);
  if (ElemSize.isScalable())
    return false;
  unsigned PtrBits = DL.getPointerSizeInBits();
  Size = SE.getConstant(APInt(PtrBits, ElemSize.getFixedValue()));
  return true;
}

bool addGEPOffset(const GEPOperator *GEP, const DataLayout &DL,
                  ScalarEvolution &SE, unsigned PtrBits, const SCEV *&Offset) {
  const SCEV *Cur = SE.getConstant(APInt(PtrBits, 0));

  for (auto GTI = gep_type_begin(GEP), GTE = gep_type_end(GEP); GTI != GTE;
       ++GTI) {
    Value *Idx = GTI.getOperand();
    if (GTI.isStruct()) {
      auto *ST = GTI.getStructType();
      auto *CI = dyn_cast<ConstantInt>(Idx);
      if (!ST || !CI)
        return false;
      const StructLayout *SL = DL.getStructLayout(ST);
      uint64_t FieldOff = SL->getElementOffset(CI->getZExtValue());
      Cur = SE.getAddExpr(Cur, SE.getConstant(APInt(PtrBits, FieldOff)));
      continue;
    }

    Type *ElemTy = GTI.getIndexedType();
    TypeSize ElemSize = DL.getTypeAllocSize(ElemTy);
    if (ElemSize.isScalable())
      return false;
    const SCEV *IdxS = nullptr;
    if (auto *CI = dyn_cast<ConstantInt>(Idx)) {
      IdxS = SE.getConstant(APInt(PtrBits, CI->getZExtValue()));
    } else {
      IdxS = SE.getSCEV(Idx);
    }
    const SCEV *Scale =
        SE.getConstant(APInt(PtrBits, ElemSize.getFixedValue()));
    Cur = SE.getAddExpr(Cur, SE.getMulExpr(IdxS, Scale));
  }

  Offset = Cur;
  return true;
}

bool isSafeByConstGEPType(const AccessInfo &AI, const DataLayout &DL) {
  if (!AI.Ptr || !AI.HasConstLen)
    return false;
  const auto *GEP =
      dyn_cast<GEPOperator>(AI.Ptr->stripPointerCasts());
  if (!GEP)
    return false;
  Type *BaseTy = GEP->getSourceElementType();
  if (!BaseTy || (!BaseTy->isStructTy() && !BaseTy->isArrayTy()))
    return false;
  for (auto Idx = GEP->idx_begin(); Idx != GEP->idx_end(); ++Idx) {
    if (!isa<ConstantInt>(Idx->get()))
      return false;
  }
  APInt OffAP(DL.getPointerSizeInBits(), 0);
  if (!GEP->accumulateConstantOffset(DL, OffAP))
    return false;
  if (OffAP.isNegative())
    return false;
  TypeSize BaseSize = DL.getTypeAllocSize(BaseTy);
  if (BaseSize.isScalable())
    return false;
  APInt SizeAP(OffAP.getBitWidth(), BaseSize.getFixedValue());
  APInt LenAP(OffAP.getBitWidth(), AI.ConstLen);
  if (SizeAP.uge(OffAP) && (SizeAP - OffAP).uge(LenAP))
    return true;
  return false;
}

bool getOffsetSCEV(const Value *Ptr, const Value *Base, const DataLayout &DL,
                   ScalarEvolution &SE, const SCEV *&Offset) {
  if (!Ptr || !Base)
    return false;
  unsigned PtrBits = DL.getPointerSizeInBits();

  const Value *V = Ptr->stripPointerCasts();
  llvm::SmallVector<const GEPOperator *, 4> Geps;
  while (true) {
    if (const auto *GEP = dyn_cast<GEPOperator>(V)) {
      Geps.push_back(GEP);
      V = GEP->getPointerOperand()->stripPointerCasts();
      continue;
    }
    if (const auto *BC = dyn_cast<BitCastOperator>(V)) {
      V = BC->getOperand(0)->stripPointerCasts();
      continue;
    }
    if (const auto *ASC = dyn_cast<AddrSpaceCastOperator>(V)) {
      V = ASC->getOperand(0)->stripPointerCasts();
      continue;
    }
    break;
  }

  if (!matchesBase(V, Base))
    return false;

  Offset = SE.getConstant(APInt(PtrBits, 0));
  for (auto It = Geps.rbegin(); It != Geps.rend(); ++It) {
    const SCEV *GOff = nullptr;
    if (!addGEPOffset(*It, DL, SE, PtrBits, GOff))
      return false;
    Offset = SE.getAddExpr(Offset, GOff);
  }

  return true;
}

const SCEV *getLengthSCEV(const AccessInfo &AI, ScalarEvolution &SE,
                          unsigned PtrBits) {
  if (AI.HasConstLen) {
    return SE.getConstant(APInt(PtrBits, AI.ConstLen));
  }
  if (AI.LenVal) {
    if (!AI.LenVal->getType()->isIntegerTy())
      return nullptr;
    return SE.getSCEV(const_cast<Value *>(AI.LenVal));
  }
  return nullptr;
}

bool isSafeByObjSize(const AccessInfo &AI,
                     ObjectSizeOffsetVisitor &ObjSizeVis) {
  if (!AI.HasConstLen || !AI.Ptr)
    return false;
  SizeOffsetType SO = ObjSizeVis.compute(const_cast<Value *>(AI.Ptr));
  if (!ObjectSizeOffsetVisitor::bothKnown(SO))
    return false;

  APInt Size = SO.first;
  APInt Off = SO.second;
  if (Off.isNegative())
    return false;
  unsigned Width = Size.getBitWidth();
  APInt Len = APInt(Width, AI.ConstLen);
  if (Size.uge(Off) && (Size - Off).uge(Len))
    return true;
  return false;
}

bool isSafeByRanges(const AccessInfo &AI, const SCEV *Offset, const SCEV *Len,
                    const SCEV *Size, ScalarEvolution &SE, LoopInfo &LI,
                    const DominatorTree &DT, SVF::SVFG *svfg,
                    const SmallVectorImpl<CmpConstraint> &Constraints,
                    const Value *AccessBase, const RangeInfo *LenOverride,
                    const RangeInfo *IdxOverride, const RangeInfo *SizeOverride) {
  if (!Offset || !Len || !Size)
    return false;
  RangeInfo LenInfo = makeRangeInfoFromSCEV(Len, SE);
  if (AI.HasConstLen) {
    LenInfo = makeConstRangeInfo(
        APInt(LenInfo.Range.getBitWidth(), AI.ConstLen));
  } else if (AI.LenVal && AI.Inst) {
    SmallPtrSet<const Value *, 8> Stack;
    LenInfo = getRangeWithConstraints(AI.LenVal, AI.Inst, SE, Constraints, DT,
                                      svfg, 3, Stack, AccessBase, Size);
  }
  if (LenOverride && LenOverride->Valid)
    intersectRangeInfo(LenInfo, *LenOverride);
  if (LenInfo.Dom == IntDomain::Unknown)
    LenInfo.Dom = IntDomain::Unsigned;
  if (LenInfo.Dom == IntDomain::Unsigned && !LenInfo.HasLower) {
    applyLowerBound(LenInfo.Range,
                    APInt(LenInfo.Range.getBitWidth(), 0), true);
    LenInfo.HasLower = true;
  }
  if (!LenInfo.Valid || !LenInfo.HasLower || !LenInfo.HasUpper)
    return false;
  if (LenInfo.Dom == IntDomain::Signed)
    return false;

  RangeInfo SizeInfo = makeRangeInfoFromSCEV(Size, SE);
  if (SizeOverride && SizeOverride->Valid)
    intersectRangeInfo(SizeInfo, *SizeOverride);
  if (SizeInfo.Dom == IntDomain::Unknown)
    SizeInfo.Dom = IntDomain::Unsigned;
  if (SizeInfo.Dom == IntDomain::Unsigned && !SizeInfo.HasLower) {
    applyLowerBound(SizeInfo.Range,
                    APInt(SizeInfo.Range.getBitWidth(), 0), true);
    SizeInfo.HasLower = true;
  }
  if (!SizeInfo.Valid || !SizeInfo.HasLower)
    return false;
  if (SizeInfo.Dom == IntDomain::Signed)
    return false;

  bool UseIndexRange = false;
  RangeInfo IdxInfo = makeFullRangeInfo(Offset->getType()->getIntegerBitWidth());
  if (getIndexRange(AI, SE, Constraints, DT, svfg, AccessBase, Size, IdxInfo)) {
    adjustIndexRangeOffByOne(AI, LI, IdxInfo.Range);
    UseIndexRange = true;
  }
  if (IdxOverride && IdxOverride->Valid) {
    if (IdxInfo.Range.isFullSet())
      IdxInfo = *IdxOverride;
    else
      intersectRangeInfo(IdxInfo, *IdxOverride);
    adjustIndexRangeOffByOne(AI, LI, IdxInfo.Range);
    UseIndexRange = true;
  }
  if (UseIndexRange) {
    if (IdxInfo.Dom == IntDomain::Unknown)
      IdxInfo.Dom = IntDomain::Unsigned;
    if (IdxInfo.Dom == IntDomain::Unsigned && !IdxInfo.HasLower) {
      applyLowerBound(IdxInfo.Range,
                      APInt(IdxInfo.Range.getBitWidth(), 0), true);
      IdxInfo.HasLower = true;
    }
    if (!IdxInfo.Valid || !IdxInfo.HasLower || !IdxInfo.HasUpper)
      return false;
    if (IdxInfo.Dom == IntDomain::Signed)
      return false;
  }

  RangeInfo OffInfo = makeRangeInfoFromSCEV(Offset, SE);
  if (!UseIndexRange) {
    if (OffInfo.Dom == IntDomain::Unknown)
      OffInfo.Dom = IntDomain::Unsigned;
    if (OffInfo.Dom == IntDomain::Unsigned && !OffInfo.HasLower) {
      applyLowerBound(OffInfo.Range,
                      APInt(OffInfo.Range.getBitWidth(), 0), true);
      OffInfo.HasLower = true;
    }
    if (!OffInfo.Valid || !OffInfo.HasLower || !OffInfo.HasUpper)
      return false;
    if (OffInfo.Dom == IntDomain::Signed)
      return false;
  }

  APInt OffMax;
  APInt OffMin;
  if (UseIndexRange) {
    APInt IdxMax;
    APInt IdxMin;
    if (!getUnsignedMinMax(IdxInfo, IdxMin, IdxMax))
      return false;
    if (AI.ConstOffset < 0)
      return false;
    unsigned Width = IdxMax.getBitWidth();
    APInt Scale(Width, AI.IndexScale);
    bool Ov = false;
    APInt MaxMul = IdxMax.umul_ov(Scale, Ov);
    if (Ov)
      return false;
    APInt MinMul = IdxMin.umul_ov(Scale, Ov);
    if (Ov)
      return false;
    APInt OffAdd(Width, static_cast<uint64_t>(AI.ConstOffset));
    OffMax = MaxMul.uadd_ov(OffAdd, Ov);
    if (Ov)
      return false;
    OffMin = MinMul.uadd_ov(OffAdd, Ov);
    if (Ov)
      return false;
  } else {
    if (!getUnsignedMinMax(OffInfo, OffMin, OffMax))
      return false;
  }

  APInt LenMin;
  APInt LenMax;
  if (!getUnsignedMinMax(LenInfo, LenMin, LenMax))
    return false;
  APInt SizeMin;
  APInt SizeMax;
  if (!getUnsignedMinMax(SizeInfo, SizeMin, SizeMax))
    return false;
  (void)LenMin;
  (void)SizeMax;

  unsigned Width =
      std::max(OffMax.getBitWidth(),
               std::max(LenMax.getBitWidth(), SizeMin.getBitWidth()));
  OffMax = OffMax.zextOrTrunc(Width);
  OffMin = OffMin.zextOrTrunc(Width);
  LenMax = LenMax.zextOrTrunc(Width);
  SizeMin = SizeMin.zextOrTrunc(Width);

  bool Overflow = false;
  APInt Sum = OffMax.uadd_ov(LenMax, Overflow);
  if (Overflow)
    return false;
  return Sum.ule(SizeMin);
}

std::string getSinkKind(const AccessInfo &AI) {
  if (const auto *CB = dyn_cast<CallBase>(AI.Inst)) {
    if (const Function *Callee = CB->getCalledFunction())
      return Callee->getName().str();
    return "call";
  }
  if (AI.FromLoop)
    return AI.IsWrite ? "loop-store" : "loop-load";
  return AI.IsWrite ? "store" : "load";
}

} // namespace

[[maybe_unused]] const char DPPRule12G::RuleName[] = "DPPRule12G";
AnalysisKey DPPRule12G::Key;

DPPRule12G::Result DPPRule12G::run(Module &M, AnalysisManager<Module> &AM) {
  Result Result{};

  using std::chrono::duration;
  using std::chrono::high_resolution_clock;
  duration<double, std::milli> runtime_ms;

  auto &TaintResult = AM.getResult<DPPRule1G>(M);
  auto R = AM.getResult<SVFInitPass>(M);
  SVF::SVFG *svfg = R.SVFParams.svfg;
  auto &FAM = AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();

  DPP::initializeAllocWrapperRegistry();

  auto t1 = high_resolution_clock::now();
  const DataLayout &DL = M.getDataLayout();
  DenseMap<const Function *, SmallVector<const CallBase *, 8>> Callers;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    for (Instruction &I : instructions(F)) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB)
        continue;
      const Function *Callee = CB->getCalledFunction();
      if (!Callee)
        continue;
      Callers[Callee].push_back(CB);
    }
  }
  DenseMap<const Function *, SmallVector<CmpConstraint, 64>> ConstraintCache;
  DenseMap<const Function *, FuncSummary> SummaryCache;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    getOrBuildSummary(F, FAM, svfg, ConstraintCache, SummaryCache);
  }

  for (Function &F : M) {
    if (F.isDeclaration())
      continue;

    auto &LI = FAM.getResult<LoopAnalysis>(F);
    auto &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
    auto &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    const TargetLibraryInfo *TLI = &FAM.getResult<TargetLibraryAnalysis>(F);

    auto &Constraints = getOrBuildConstraints(F, ConstraintCache);

    ObjectSizeOpts ObjSizeOpts;
    ObjSizeOpts.RoundToAlign = true;
    ObjectSizeOffsetVisitor ObjSizeVis(DL, TLI, F.getContext(), ObjSizeOpts);

    SmallVector<AccessInfo, 64> Accesses;
    for (Instruction &I : instructions(F)) {
      collectAccessesFromInstruction(&I, DL, LI, Accesses);
    }

    SmallPtrSet<const Instruction *, 32> SeenSinks;

    for (auto &AI : Accesses) {
      fillIndexInfo(AI.Ptr, DL, AI);
      const Value *Base = getBaseObject(AI.Ptr);
      if (!Base)
        Base = AI.Ptr;

      RangeInfo LenOverride = makeFullRangeInfo(1);
      RangeInfo IdxOverride = makeFullRangeInfo(1);
      RangeInfo SizeOverride = makeFullRangeInfo(1);
      const RangeInfo *LenOverridePtr = nullptr;
      const RangeInfo *IdxOverridePtr = nullptr;
      const RangeInfo *SizeOverridePtr = nullptr;
      if (AI.LenVal) {
        if (const Argument *Arg = findArgumentForValue(AI.LenVal, 4)) {
          if (Arg->getType()->isIntegerTy()) {
            RangeInfo R =
                makeFullRangeInfo(Arg->getType()->getIntegerBitWidth());
            if (getArgRangeFromCallers(Arg, Callers, FAM, svfg,
                                       ConstraintCache, SummaryCache, 5, R)) {
              LenOverride = R;
              LenOverridePtr = &LenOverride;
            }
          }
        }
      }
      if (AI.IndexVal) {
        if (const Argument *Arg = findArgumentForValue(AI.IndexVal, 4)) {
          if (Arg->getType()->isIntegerTy()) {
            RangeInfo R =
                makeFullRangeInfo(Arg->getType()->getIntegerBitWidth());
            if (getArgRangeFromCallers(Arg, Callers, FAM, svfg,
                                       ConstraintCache, SummaryCache, 5, R)) {
              IdxOverride = R;
              IdxOverridePtr = &IdxOverride;
            }
          }
        }
      }
      if (const Argument *BaseArg = dyn_cast<Argument>(Base)) {
        RangeInfo R = makeFullRangeInfo(DL.getPointerSizeInBits());
        if (getArgPtrSizeFromCallers(BaseArg, Callers, FAM, svfg,
                                     ConstraintCache, SummaryCache, DL, 5,
                                     R)) {
          SizeOverride = R;
          SizeOverridePtr = &SizeOverride;
        }
      }

      bool Safe = false;
      Safe = isSafeByConstGEPType(AI, DL);

      if (!Safe)
        Safe = isSafeByObjSize(AI, ObjSizeVis);

      if (!Safe) {
        const SCEV *SizeS = nullptr;
        const SCEV *OffS = nullptr;
        const SCEV *LenS = nullptr;
        bool HasSize = getObjectSizeSCEV(Base, DL, SE, SizeS);
        if (!HasSize)
          HasSize = getStaticTypeSizeSCEV(Base, DL, SE, SizeS);
        if (HasSize &&
            getOffsetSCEV(AI.Ptr, Base, DL, SE, OffS)) {
          LenS = getLengthSCEV(AI, SE, DL.getPointerSizeInBits());
          Safe = isSafeByRanges(AI, OffS, LenS, SizeS, SE, LI, DT, svfg,
                                Constraints, Base, LenOverridePtr,
                                IdxOverridePtr, SizeOverridePtr);
        }
      }

      if (Safe)
        continue;

      bool Tainted = isTaintedValue(AI.Ptr, TaintResult) ||
                     isTaintedValue(AI.LenVal, TaintResult);
      bool Overflow =
          hasPotentialOverflow(AI.Ptr) || hasPotentialOverflow(AI.LenVal);

      int Score = 1;
      if (Tainted)
        Score += 1;
      if (Overflow)
        Score += 1;

      auto It = Result.PrioritizedPtrMap.find(Base);
      if (It == Result.PrioritizedPtrMap.end())
        Result.PrioritizedPtrMap.try_emplace(Base, Score);
      else if (Score > It->second)
        It->second = Score;

      if (AI.Inst && SeenSinks.insert(AI.Inst).second) {
        DPPRule12GResult::SinkInfo Sink;
        Sink.Inst = AI.Inst;
        Sink.Kind = getSinkKind(AI);
        Sink.FromLoop = AI.FromLoop;
        Sink.IsWrite = AI.IsWrite;
        Result.Sinks.push_back(Sink);
      }
    }
  }

  auto t2 = high_resolution_clock::now();
  runtime_ms = t2 - t1;
  std::cout.precision(2);
  std::cout << "Rule12 done...time taken = " << std::fixed
            << runtime_ms.count() / 1000 << "\n";

  return Result;
}

raw_ostream &DPPRule12GResult::print(raw_ostream &OS) const {
  OS << "Prioritized data objects by Rule 12:\n";
  for (auto Ptr : PrioritizedPtrMap) {
    auto *const I = Ptr.getFirst();
    auto score = Ptr.getSecond();
    OS << *I << ", score = " << score << "\n";
  }
  return OS;
}
