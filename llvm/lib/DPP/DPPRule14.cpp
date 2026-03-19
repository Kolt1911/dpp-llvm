//
// Created by Codex on 2025/02/XX.
//

#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <memory>

#include "llvm/DPP/DPPRule14.h"
#include "llvm/DPP/DPPRule8.h"
#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/SVFInitPass.h"

#include "Graphs/PTACallGraph.h"
#include "Graphs/SVFG.h"
#include "Graphs/SVFGEdge.h"
#include "Graphs/SVFGNode.h"
#include "Graphs/VFGEdge.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/CFG.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryBuiltins.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/TypeSize.h"
#include "SVF-FE/LLVMModule.h"

#define DEBUG_TYPE "DPPRule14"

using namespace llvm;
using namespace llvm::DPP;
using namespace SVF;

namespace {

constexpr unsigned kMaxCrossProcDepth = 5;
constexpr size_t kRule14MemStatsBucketThreshold = 2000;
constexpr size_t kRule14MemStatsConstraintThreshold = 50000;
constexpr size_t kRule14MemStatsStoreThreshold = 50000;
constexpr size_t kRule14MemStatsInterprocWorklistThreshold = 20000;
constexpr size_t kRule14MemStatsInterprocVisitedThreshold = 50000;

bool isWhitelistedCallName(StringRef Name,
                           SmallVectorImpl<unsigned> &PtrArgs) {
  PtrArgs.clear();
  if (Name == "memcpy" || Name == "memmove" || Name == "__memcpy_chk" ||
      Name == "__memmove_chk") {
    PtrArgs.push_back(0);
    PtrArgs.push_back(1);
    return true;
  }
  if (Name == "memset" || Name == "__memset_chk") {
    PtrArgs.push_back(0);
    return true;
  }
  if (Name == "strncpy" || Name == "strncat" || Name == "strlcpy") {
    PtrArgs.push_back(0);
    PtrArgs.push_back(1);
    return true;
  }
  if (Name == "snprintf" || Name == "vsnprintf" || Name == "sprintf") {
    PtrArgs.push_back(0);
    return true;
  }
  if (Name == "read" || Name == "recv" || Name == "recvfrom") {
    PtrArgs.push_back(1);
    return true;
  }
  if (Name == "fread") {
    PtrArgs.push_back(0);
    return true;
  }
  return false;
}

[[maybe_unused]] bool isReachableValue(
    const Value *V, const DenseSet<const Function *> &Reachable) {
  if (!V)
    return false;
  if (const auto *I = dyn_cast<Instruction>(V)) {
    const Function *F = I->getFunction();
    return !F || Reachable.count(F) != 0;
  }
  if (const auto *A = dyn_cast<Argument>(V)) {
    const Function *F = A->getParent();
    return !F || Reachable.count(F) != 0;
  }
  return true;
}

void addReachableFunction(const Function *F,
                          DenseSet<const Function *> &Reachable,
                          SmallVectorImpl<const Function *> &Worklist) {
  if (!F || F->isDeclaration())
    return;
  if (Reachable.insert(F).second)
    Worklist.push_back(F);
}

template <typename AddRootFn>
void addGlobalCtorRoots(const Module &M, AddRootFn &&AddRoot) {
  const GlobalVariable *GV = M.getGlobalVariable("llvm.global_ctors");
  if (!GV || !GV->hasInitializer())
    return;
  const auto *CA = dyn_cast<ConstantArray>(GV->getInitializer());
  if (!CA)
    return;
  for (const Value *Op : CA->operands()) {
    const auto *CS = dyn_cast<ConstantStruct>(Op);
    if (!CS || CS->getNumOperands() < 2)
      continue;
    const Value *FnVal = CS->getOperand(1)->stripPointerCasts();
    const Function *F = dyn_cast<Function>(FnVal);
    if (F)
      AddRoot(F);
  }
}

DenseSet<const Function *> buildReachableFunctions(const Module &M,
                                                   PTACallGraph *CallGraph) {
  if (!CallGraph) {
    DenseSet<const Function *> Reachable;
    llvm::SmallVector<const Function *, 32> Worklist;

    if (const Function *Main = M.getFunction("main"))
      addReachableFunction(Main, Reachable, Worklist);

    for (const Function &F : M) {
      if (F.isDeclaration())
        continue;
      if (F.hasAddressTaken())
        addReachableFunction(&F, Reachable, Worklist);
      //if (F.hasExternalLinkage())当前的ir是完整的ir，不需要分析外部的函数
      //  addReachableFunction(&F, Reachable, Worklist);
    }

    addGlobalCtorRoots(M, [&](const Function *F) {
      addReachableFunction(F, Reachable, Worklist);
    });

    if (Worklist.empty()) {
      for (const Function &F : M)
        addReachableFunction(&F, Reachable, Worklist);
    }

    while (!Worklist.empty()) {
      const Function *F = Worklist.pop_back_val();
      for (const Instruction &I : instructions(F)) {
        const auto *CB = dyn_cast<CallBase>(&I);
        if (!CB)
          continue;
        const Function *Callee = CB->getCalledFunction();
        if (!Callee)
          continue;
        addReachableFunction(Callee, Reachable, Worklist);
      }
    }
    return Reachable;
  }

  DenseSet<const Function *> Reachable;
  llvm::SmallVector<const PTACallGraphNode *, 32> Worklist;
  llvm::SmallPtrSet<const PTACallGraphNode *, 32> Visited;

  auto addReachableNode = [&](const PTACallGraphNode *N) {
    if (!N)
      return;
    if (Visited.insert(N).second)
      Worklist.push_back(N);
    const SVFFunction *SF = N->getFunction();
    if (!SF)
      return;
    Function *F = SF->getLLVMFun();
    if (!F || F->isDeclaration())
      return;
    Reachable.insert(F);
  };

  auto addRootFunction = [&](const Function *F) {
    if (!F || F->isDeclaration())
      return;
    const SVFFunction *SF =
        LLVMModuleSet::getLLVMModuleSet()->getSVFFunction(F);
    if (!SF) {
      Reachable.insert(F);
      return;
    }
    const PTACallGraphNode *Node = CallGraph->getCallGraphNode(SF);
    if (!Node) {
      Reachable.insert(F);
      return;
    }
    addReachableNode(Node);
  };

  if (const Function *Main = M.getFunction("main"))
    addRootFunction(Main);

  for (const Function &F : M) {
    if (F.isDeclaration())
      continue;
    if (F.hasAddressTaken())
      addRootFunction(&F);
    if (F.hasExternalLinkage())
      addRootFunction(&F);
  }

  addGlobalCtorRoots(M, addRootFunction);

  if (Worklist.empty()) {
    for (const Function &F : M)
      addRootFunction(&F);
  }

  while (!Worklist.empty()) {
    const PTACallGraphNode *N = Worklist.pop_back_val();
    for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End; ++It) {
      const PTACallGraphEdge *E = *It;
      if (!E)
        continue;
      const PTACallGraphNode *Dst = E->getDstNode();
      addReachableNode(Dst);
    }
  }
  return Reachable;
}

[[maybe_unused]] bool getObjectNodeIds(const Value *Obj, PAG *P,
                                       PointerAnalysis *PTA,
                                       SmallVectorImpl<NodeID> &Out) {
  if (!Obj || !P || !PTA)
    return false;
  if (P->hasValueNode(Obj)) {
    NodeID VId = P->getValueNode(Obj);
    const NodeBS &Pts = PTA->getPts(VId);
    for (NodeID Id : Pts)
      Out.push_back(Id);
    return !Out.empty();
  }
  return false;
}

[[maybe_unused]] bool pointerMayReferToObject(const Value *Ptr,
                                              const DenseSet<NodeID> &ObjIds,
                                              PAG *P, PointerAnalysis *PTA) {
  if (!Ptr || !Ptr->getType()->isPointerTy())
    return false;
  if (!P || !PTA || !P->hasValueNode(Ptr))
    return false;
  NodeID VId = P->getValueNode(Ptr);
  const NodeBS &Pts = PTA->getPts(VId);
  for (NodeID Id : Pts) {
    if (ObjIds.count(Id))
      return true;
  }
  return false;
}

bool isConstStructFieldGEP(const GetElementPtrInst *GEP) {
  if (!GEP)
    return false;
  if (!GEP->getSourceElementType() ||
      !GEP->getSourceElementType()->isStructTy())
    return false;
  if (GEP->getNumIndices() < 2)
    return false;
  for (const Value *Idx : GEP->indices()) {
    if (!isa<ConstantInt>(Idx))
      return false;
  }
  return true;
}

void fillAccessLocation(DPPRule14GResult::AccessInfo &AI) {
  if (!AI.Inst)
    return;
  const DebugLoc &DL = AI.Inst->getDebugLoc();
  if (!DL)
    return;
  const DILocation *Loc = DL.get();
  if (!Loc)
    return;
  AI.Line = Loc->getLine();
  AI.Col = Loc->getColumn();
  AI.File = Loc->getFilename().str();
}

bool extractGEPAccessInfo(const GetElementPtrInst *GEP, const DataLayout &DL,
                          DPPRule14GResult::AccessInfo &AI) {
  if (!GEP)
    return false;
  if (isConstStructFieldGEP(GEP))
    return false;

  AI.Kind = "gep";
  AI.Base = GEP->getPointerOperand();
  AI.IsWrite = false;

  int64_t ConstOffset = 0;
  const Value *VarIdx = nullptr;
  uint64_t VarScale = 1;

  Type *CurTy = GEP->getSourceElementType();
  for (auto It = GEP->idx_begin(), End = GEP->idx_end(); It != End; ++It) {
    const Value *Idx = *It;
    if (!CurTy)
      return false;
    if (CurTy->isStructTy()) {
      const auto *CI = dyn_cast<ConstantInt>(Idx);
      if (!CI)
        return false;
      auto *STy = cast<StructType>(CurTy);
      unsigned Field = CI->getZExtValue();
      if (Field >= STy->getNumElements())
        return false;
      const StructLayout *SL = DL.getStructLayout(STy);
      ConstOffset += SL->getElementOffset(Field);
      CurTy = STy->getElementType(Field);
      continue;
    }

    Type *ElemTy = nullptr;
    if (const auto *AT = dyn_cast<ArrayType>(CurTy))
      ElemTy = AT->getElementType();
    else if (const auto *VT = dyn_cast<VectorType>(CurTy))
      ElemTy = VT->getElementType();

    if (!ElemTy) {
      if (!CurTy->isSized())
        return false;
      if (std::next(It) != End)
        return false;
      ElemTy = CurTy;
    }
    uint64_t ElemSize = DL.getTypeAllocSize(ElemTy);
    if (const auto *CI = dyn_cast<ConstantInt>(Idx)) {
      ConstOffset += ElemSize * CI->getSExtValue();
    } else {
      if (VarIdx)
        return false;
      VarIdx = Idx;
      VarScale = ElemSize;
    }
    CurTy = ElemTy;
  }

  AI.Offset = VarIdx;
  AI.OffsetScale = VarScale;
  AI.OffsetConst = ConstOffset;
  AI.HasOffset = true;
  AI.OffsetIsIndex = true;
  AI.LenConst = DL.getTypeStoreSize(GEP->getResultElementType());
  AI.LenIsConst = true;
  return true;
}

bool extractPtrAccessInfo(const Value *Ptr, const DataLayout &DL,
                          DPPRule14GResult::AccessInfo &AI) {
  if (!Ptr)
    return false;
  Ptr = Ptr->stripPointerCasts();
  if (const auto *GEP = dyn_cast<GetElementPtrInst>(Ptr)) {
    return extractGEPAccessInfo(GEP, DL, AI);
  }
  AI.Base = Ptr;
  AI.Offset = nullptr;
  AI.OffsetScale = 1;
  AI.OffsetConst = 0;
  AI.HasOffset = true;
  AI.OffsetIsIndex = false;
  return true;
}

bool appendAccessForPtr(const Instruction *I, const Value *Ptr, bool IsWrite,
                        StringRef Kind, const DataLayout &DL, const Value *Len,
                        bool LenIsConst, uint64_t LenConst,
                        bool LenIsSizeT,
                        SmallVectorImpl<DPPRule14GResult::AccessInfo> &Out) {
  DPPRule14GResult::AccessInfo AI;
  AI.Inst = I;
  AI.Kind = Kind.str();
  AI.IsWrite = IsWrite;
  AI.Base = Ptr;
  if (!extractPtrAccessInfo(Ptr, DL, AI))
    return false;
  AI.Len = Len;
  AI.LenIsConst = LenIsConst;
  AI.LenConst = LenConst;
  AI.LenIsSizeT = LenIsSizeT;
  fillAccessLocation(AI);
  Out.push_back(AI);
  return true;
}

bool collectAccessInfoFromCall(const CallBase *CB, const DataLayout &DL,
                               SmallVectorImpl<DPPRule14GResult::AccessInfo>
                                   &Out) {
  if (!CB)
    return false;
  if (const auto *MI = dyn_cast<MemIntrinsic>(CB)) {
    if (const auto *MT = dyn_cast<MemTransferInst>(MI)) {
      const Value *Dst = MT->getDest();
      const Value *Src = MT->getSource();
      appendAccessForPtr(CB, Dst, true, "memtransfer", DL, MT->getLength(),
                         false, 0, true, Out);
      appendAccessForPtr(CB, Src, false, "memtransfer", DL, MT->getLength(),
                         false, 0, true, Out);
      return true;
    }
    if (const auto *MS = dyn_cast<MemSetInst>(MI)) {
      const Value *Dst = MS->getDest();
      appendAccessForPtr(CB, Dst, true, "memset", DL, MS->getLength(), false,
                         0, true, Out);
      return true;
    }
    return false;
  }

  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return false;
  llvm::SmallVector<unsigned, 4> PtrArgs;
  if (!isWhitelistedCallName(Callee->getName(), PtrArgs))
    return false;

  for (unsigned ArgIdx : PtrArgs) {
    if (ArgIdx >= CB->arg_size())
      continue;
    const Value *Arg = CB->getArgOperand(ArgIdx);
    const Value *Len = nullptr;
    if (Callee->getName() == "read" || Callee->getName() == "recv" ||
        Callee->getName() == "recvfrom") {
      if (CB->arg_size() > 2)
        Len = CB->getArgOperand(2);
    } else if (Callee->getName() == "fread") {
      if (CB->arg_size() > 2)
        Len = CB->getArgOperand(2);
    } else if (Callee->getName() == "snprintf" ||
               Callee->getName() == "vsnprintf") {
      if (CB->arg_size() > 1)
        Len = CB->getArgOperand(1);
    } else if (Callee->getName() == "sprintf") {
      Len = nullptr;
    } else if (CB->arg_size() > 2) {
      Len = CB->getArgOperand(2);
    }
    appendAccessForPtr(CB, Arg, true, Callee->getName(), DL, Len, false, 0,
                       Len != nullptr, Out);
  }
  return true;
}

void collectFunctionAccesses(Function &F, const DataLayout &DL,
                             SmallVectorImpl<DPPRule14GResult::AccessInfo>
                                 &Out) {
  for (Instruction &I : instructions(F)) {
    if (const auto *GEP = dyn_cast<GetElementPtrInst>(&I)) {
      DPPRule14GResult::AccessInfo AI;
      if (!extractGEPAccessInfo(GEP, DL, AI))//这是加了gep对象语义的，所以直接将base定位到了最初的栈变量
        continue;
      AI.Inst = &I;
      fillAccessLocation(AI);
      Out.push_back(AI);
      continue;
    }
    if (const auto *CB = dyn_cast<CallBase>(&I)) {
      collectAccessInfoFromCall(CB, DL, Out);
      continue;
    }
  }
}

[[maybe_unused]] bool collectAccessInfoForObject(
    const Instruction *I, const DenseSet<NodeID> &ObjIds, PAG *P,
    PointerAnalysis *PTA, const DataLayout &DL,
    DPPRule14GResult::AccessInfo &AI) {
  if (!I)
    return false;
  if (const auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
    if (!pointerMayReferToObject(GEP, ObjIds, P, PTA))
      return false;
    if (!extractGEPAccessInfo(GEP, DL, AI))
      return false;
    AI.Inst = I;
    fillAccessLocation(AI);
    return true;
  }
  if (const auto *LI = dyn_cast<LoadInst>(I)) {
    if (!pointerMayReferToObject(LI->getPointerOperand(), ObjIds, P, PTA))
      return false;
    AI.Kind = "load";
    AI.IsWrite = false;
    AI.Inst = I;
    if (!extractPtrAccessInfo(LI->getPointerOperand(), DL, AI))
      return false;
    AI.LenConst = DL.getTypeStoreSize(LI->getType());
    AI.LenIsConst = true;
    fillAccessLocation(AI);
    return true;
  }
  if (const auto *SI = dyn_cast<StoreInst>(I)) {
    if (!pointerMayReferToObject(SI->getPointerOperand(), ObjIds, P, PTA))
      return false;
    AI.Kind = "store";
    AI.IsWrite = true;
    AI.Inst = I;
    if (!extractPtrAccessInfo(SI->getPointerOperand(), DL, AI))
      return false;
    AI.LenConst = DL.getTypeStoreSize(SI->getValueOperand()->getType());
    AI.LenIsConst = true;
    fillAccessLocation(AI);
    return true;
  }
  if (const auto *CB = dyn_cast<CallBase>(I)) {
    llvm::SmallVector<unsigned, 4> PtrArgs;
    if (const auto *MI = dyn_cast<MemIntrinsic>(CB)) {
      if (const auto *MT = dyn_cast<MemTransferInst>(MI)) {
        const Value *Dst = MT->getDest();
        const Value *Src = MT->getSource();
        if (pointerMayReferToObject(Dst, ObjIds, P, PTA) ||
            pointerMayReferToObject(Src, ObjIds, P, PTA)) {
          AI.Kind = "memtransfer";
          AI.IsWrite = pointerMayReferToObject(Dst, ObjIds, P, PTA);
          AI.Inst = I;
          AI.Base = pointerMayReferToObject(Dst, ObjIds, P, PTA) ? Dst : Src;
          if (!extractPtrAccessInfo(AI.Base, DL, AI))
            return false;
          AI.Len = MT->getLength();
          AI.LenIsConst = false;
          AI.LenIsSizeT = true;
          fillAccessLocation(AI);
          return true;
        }
      } else if (const auto *MS = dyn_cast<MemSetInst>(MI)) {
        if (pointerMayReferToObject(MS->getDest(), ObjIds, P, PTA)) {
          AI.Kind = "memset";
          AI.IsWrite = true;
          AI.Inst = I;
          AI.Base = MS->getDest();
          if (!extractPtrAccessInfo(AI.Base, DL, AI))
            return false;
          AI.Len = MS->getLength();
          AI.LenIsConst = false;
          AI.LenIsSizeT = true;
          fillAccessLocation(AI);
          return true;
        }
      }
      return false;
    }
    const Function *Callee = CB->getCalledFunction();
    if (!Callee)
      return false;
    if (!isWhitelistedCallName(Callee->getName(), PtrArgs))
      return false;
    for (unsigned ArgIdx : PtrArgs) {
      if (ArgIdx >= CB->arg_size())
        continue;
      const Value *Arg = CB->getArgOperand(ArgIdx);
      if (pointerMayReferToObject(Arg, ObjIds, P, PTA)) {
        AI.Kind = Callee->getName().str();
        AI.IsWrite = true;
        AI.Inst = I;
        AI.Base = Arg;
        if (!extractPtrAccessInfo(AI.Base, DL, AI))
          return false;
        if (Callee->getName() == "read" || Callee->getName() == "recv" ||
            Callee->getName() == "recvfrom") {
          if (CB->arg_size() > 2)
            AI.Len = CB->getArgOperand(2);
        } else if (Callee->getName() == "fread") {
          if (CB->arg_size() > 2)
            AI.Len = CB->getArgOperand(2);
        } else if (Callee->getName() == "snprintf" ||
                   Callee->getName() == "vsnprintf") {
          if (CB->arg_size() > 1)
            AI.Len = CB->getArgOperand(1);
        } else if (Callee->getName() == "sprintf") {
          AI.Len = nullptr;
        } else if (CB->arg_size() > 2) {
          AI.Len = CB->getArgOperand(2);
        }
        AI.LenIsConst = false;
        AI.LenIsSizeT = AI.Len != nullptr;
        fillAccessLocation(AI);
        return true;
      }
    }
  }
  return false;
}

[[maybe_unused]] const SVFGNode *getDefSVFGNodeForObject(const Value *Obj,
                                                         PAG *P, SVFG *SV) {
  if (!Obj || !P || !SV)
    return nullptr;
  PAGNode *PN = nullptr;
  if (P->hasValueNode(Obj)) {
    PN = P->getPAGNode(P->getValueNode(Obj));
  }
  if (!PN)
    return nullptr;
  return SV->getDefSVFGNode(PN);
}

[[maybe_unused]] const Function *getOwningFunction(const Value *V) {
  if (const auto *I = dyn_cast<Instruction>(V))
    return I->getFunction();
  if (const auto *A = dyn_cast<Argument>(V))
    return A->getParent();
  return nullptr;
}

[[maybe_unused]] const SVFFunction *getOwningSVFFunction(const Value *V) {
  const Function *F = getOwningFunction(V);
  if (!F)
    return nullptr;
  return LLVMModuleSet::getLLVMModuleSet()->getSVFFunction(F);
}

bool isSVFGNodeInFunction(const SVFGNode *N, const SVFFunction *F) {
  if (!N || !F)
    return true;
  const ICFGNode *IC = N->getICFGNode();
  if (!IC)
    return true;
  return IC->getFun() == F;
}

enum class DomainKind { Unknown, Signed, Unsigned };

struct RangeInfo {
  ConstantRange Range;
  bool HasLower = false;
  bool HasUpper = false;
  DomainKind Domain = DomainKind::Unknown;
  bool SignedEvidence = false;
  bool UnsignedEvidence = false;
  bool SawSExt = false;
  bool SawSignedCmp = false;
  const Instruction *SExtInst = nullptr;
  const Instruction *SignedCmpInst = nullptr;
  const Value *RootValue = nullptr;
  bool DomainConflict = false;
  bool OverflowRisk = false;
  llvm::SmallVector<const Instruction *, 8> RiskInsts;
  bool HasAlternatives = false;
  struct RangeAlt {
    ConstantRange Range;
    bool HasLower = false;
    bool HasUpper = false;
    DomainKind Domain = DomainKind::Unknown;
    bool SignedEvidence = false;
    bool UnsignedEvidence = false;
    bool DomainConflict = false;
    bool OverflowRisk = false;
    llvm::SmallVector<const Instruction *, 8> RiskInsts;
    RangeAlt() : Range(ConstantRange::getFull(1)) {}
    explicit RangeAlt(unsigned Width) : Range(ConstantRange::getFull(Width)) {}
  };
  llvm::SmallVector<RangeAlt, 4> Alternatives;

  RangeInfo() : Range(ConstantRange::getFull(1)) {}
  explicit RangeInfo(unsigned Width) : Range(ConstantRange::getFull(Width)) {}
};

APInt getRangeMin(const RangeInfo &R);
APInt getRangeMax(const RangeInfo &R);

void addRiskInst(RangeInfo &R, const Instruction *I) {
  R.OverflowRisk = true;
  if (!I)
    return;
  if (!llvm::is_contained(R.RiskInsts, I))
    R.RiskInsts.push_back(I);
}

void mergeRiskInsts(RangeInfo &Dst, const RangeInfo &Src) {
  if (!Src.OverflowRisk)
    return;
  Dst.OverflowRisk = true;
  for (const Instruction *I : Src.RiskInsts) {
    if (!llvm::is_contained(Dst.RiskInsts, I))
      Dst.RiskInsts.push_back(I);
  }
}

void mergeEvidenceMeta(RangeInfo &Dst, const RangeInfo &Src) {
  Dst.SignedEvidence |= Src.SignedEvidence;
  Dst.UnsignedEvidence |= Src.UnsignedEvidence;
  Dst.SawSExt |= Src.SawSExt;
  Dst.SawSignedCmp |= Src.SawSignedCmp;
  if (!Dst.SExtInst)
    Dst.SExtInst = Src.SExtInst;
  if (!Dst.SignedCmpInst)
    Dst.SignedCmpInst = Src.SignedCmpInst;
}

RangeInfo::RangeAlt toAlt(const RangeInfo &R) {
  RangeInfo::RangeAlt Alt;
  Alt.Range = R.Range;
  Alt.HasLower = R.HasLower;
  Alt.HasUpper = R.HasUpper;
  Alt.Domain = R.Domain;
  Alt.SignedEvidence = R.SignedEvidence;
  Alt.UnsignedEvidence = R.UnsignedEvidence;
  Alt.DomainConflict = R.DomainConflict;
  Alt.OverflowRisk = R.OverflowRisk;
  Alt.RiskInsts = R.RiskInsts;
  return Alt;
}

RangeInfo fromAlt(const RangeInfo::RangeAlt &Alt) {
  RangeInfo R(Alt.Range.getBitWidth());
  R.Range = Alt.Range;
  R.HasLower = Alt.HasLower;
  R.HasUpper = Alt.HasUpper;
  R.Domain = Alt.Domain;
  R.SignedEvidence = Alt.SignedEvidence;
  R.UnsignedEvidence = Alt.UnsignedEvidence;
  R.DomainConflict = Alt.DomainConflict;
  R.OverflowRisk = Alt.OverflowRisk;
  R.RiskInsts = Alt.RiskInsts;
  return R;
}

struct AccessAnalysisState;

struct InterprocAnalysisContext;

struct AccessContext {
  const DataLayout &DL;
  DominatorTree &DT;
  ScalarEvolution &SE;
  const Instruction *AccessInst = nullptr;
  const SVFFunction *Func = nullptr;
  SVFG *Svfg = nullptr;
  PAG *Pag = nullptr;
  const DenseSet<const BasicBlock *> *Region = nullptr;
  LoopInfo *LI = nullptr;
  bool HasCSId = false;
  CallSiteID CSId = 0;
  AccessAnalysisState *AnalysisState = nullptr;
  const Instruction *ContainerAccess = nullptr;
  unsigned CrossProcDepth = 0;
  InterprocAnalysisContext *IPCtx = nullptr;
};

struct InterprocAnalysisContext {
  const DataLayout &DL;
  FunctionAnalysisManager &FAM;
  SVFG *Svfg = nullptr;
  PAG *Pag = nullptr;
};

void normalizeDomain(RangeInfo &R);

bool isInRegion(const Instruction *I, const AccessContext &Ctx);
bool shouldDumpRule14Constraints();
void dumpInst(raw_ostream &OS, const Instruction *I);

bool isPreLoopStore(const StoreInst *S, const AccessContext &Ctx) {
  if (!S || !Ctx.AccessInst || !Ctx.LI)
    return false;
  if (!isInRegion(S, Ctx))
    return false;
  if (!Ctx.DT.dominates(S, Ctx.AccessInst))
    return false;
  const BasicBlock *AccessBB = Ctx.AccessInst->getParent();
  const Loop *L = Ctx.LI->getLoopFor(AccessBB);
  if (!L)
    return true;
  const Loop *Lroot = L;
  while (Lroot->getParentLoop())
    Lroot = Lroot->getParentLoop();
  bool IsPre = !Lroot->contains(S->getParent());
  if (shouldDumpRule14Constraints()) {
    raw_ostream &OS = errs();
    OS << "[DPPRule14][Range][PreLoopStore] result=" << (IsPre ? "true" : "false")
       << "\n";
    dumpInst(OS, S);
    OS << "  in-region=" << (isInRegion(S, Ctx) ? "true" : "false")
       << " dominates="
       << (Ctx.DT.dominates(S, Ctx.AccessInst) ? "true" : "false")
       << " has-loop=" << (L ? "true" : "false")
       << " in-root-loop="
       << (Lroot && Lroot->contains(S->getParent()) ? "true" : "false")
       << "\n";
  }
  return IsPre;
}

bool isPointerInductionValue(const Value *Ptr, AccessContext &Ctx,
                             const Instruction *&Anchor) {
  if (!Ptr || !Ptr->getType()->isPointerTy())
    return false;
  if (!Ctx.SE.isSCEVable(Ptr->getType()))
    return false;
  const SCEV *S = Ctx.SE.getSCEV(const_cast<Value *>(Ptr));
  const auto *AR = dyn_cast<SCEVAddRecExpr>(S);
  if (!AR)
    return false;
  const SCEV *Step = AR->getStepRecurrence(Ctx.SE);
  if (!isa<SCEVConstant>(Step))
    return false;
  if (const auto *I = dyn_cast<Instruction>(Ptr))
    Anchor = I;
  return true;
}

bool getBaseSizeRange(const Value *BasePtr, AccessContext &Ctx, RangeInfo &Out);
bool getGepDerivedBaseSizeRange(const GEPOperator *GEP, AccessContext &Ctx,
                                RangeInfo &Out);

unsigned getBitWidth(const Value *V, const DataLayout &DL) {
  if (!V)
    return 1;
  Type *Ty = V->getType();
  if (Ty->isIntegerTy())
    return Ty->getIntegerBitWidth();
  if (Ty->isPointerTy())
    return DL.getPointerSizeInBits();
  return 1;
}

bool isInRegion(const Instruction *I, const AccessContext &Ctx) {
  if (!I || !Ctx.Region)
    return true;
  return Ctx.Region->count(I->getParent()) != 0;
}

bool isConstraintUseInst(const Instruction *I) {
  if (!I)
    return false;
  if (isa<ICmpInst>(I) || isa<SelectInst>(I))
    return true;
  if (const auto *BI = dyn_cast<BranchInst>(I))
    return BI->isConditional();
  if (const auto *CB = dyn_cast<CallBase>(I)) {
    const Function *Callee = CB->getCalledFunction();
    if (!Callee)
      return false;
    return Callee->getName() == "llvm.assume";
  }
  return false;
}

void addLoopBlocks(const Loop *L, DenseSet<const BasicBlock *> &Out) {
  if (!L)
    return;
  for (const BasicBlock *BB : L->blocks())
    Out.insert(BB);
  for (const Loop *Sub : L->getSubLoops())
    addLoopBlocks(Sub, Out);
}

DenseSet<const BasicBlock *> buildBackwardsRegion(
    const DenseSet<const BasicBlock *> &Seeds) {
  DenseSet<const BasicBlock *> Region = Seeds;
  llvm::SmallVector<const BasicBlock *, 64> Worklist;
  for (const BasicBlock *BB : Seeds)
    Worklist.push_back(BB);

  while (!Worklist.empty()) {
    const BasicBlock *BB = Worklist.pop_back_val();
    for (const BasicBlock *Pred : predecessors(BB)) {
      if (Region.insert(Pred).second)
        Worklist.push_back(Pred);
    }
  }
  return Region;
}

DenseSet<const BasicBlock *> buildAccessRegion(const Instruction *AccessInst,
                                               LoopInfo &LI) {
  DenseSet<const BasicBlock *> Seeds;
  if (!AccessInst)
    return Seeds;
  const BasicBlock *AccessBB = AccessInst->getParent();
  const Loop *Lcur = LI.getLoopFor(AccessBB);
  const Loop *Lroot = Lcur;
  while (Lroot && Lroot->getParentLoop())
    Lroot = Lroot->getParentLoop();

  if (Lroot)
    addLoopBlocks(Lroot, Seeds);
  else
    Seeds.insert(AccessBB);

  return buildBackwardsRegion(Seeds);
}
void mergeDomain(RangeInfo &R, DomainKind D) {
  if (D == DomainKind::Unknown)
    return;
  if (D == DomainKind::Signed)
    R.SignedEvidence = true;
  if (D == DomainKind::Unsigned)
    R.UnsignedEvidence = true;
  if (R.Domain == DomainKind::Unknown)
    R.Domain = D;
}

bool applyUpperBound(ConstantRange &R, const APInt &Bound, bool Inclusive) {
  unsigned Width = R.getBitWidth();
  APInt Upper = Bound.zextOrTrunc(Width);
  if (Inclusive)
    Upper = Upper + 1;
  ConstantRange Lim(APInt(Width, 0), Upper);
  ConstantRange NewR = R.intersectWith(Lim);
  if (NewR.isEmptySet())
    return false;
  R = NewR;
  return true;
}

bool applyLowerBoundWithDomain(ConstantRange &R, const APInt &Bound,
                               bool UseSigned) {
  unsigned Width = R.getBitWidth();
  APInt Lower = UseSigned ? Bound.sextOrTrunc(Width)
                          : Bound.zextOrTrunc(Width);
  ConstantRange BoundR(Lower, Lower + 1);
  CmpInst::Predicate Pred =
      UseSigned ? CmpInst::ICMP_SGE : CmpInst::ICMP_UGE;
  ConstantRange Lim = ConstantRange::makeSatisfyingICmpRegion(Pred, BoundR);
  ConstantRange NewR = R.intersectWith(Lim);
  if (NewR.isEmptySet())
    return false;
  R = NewR;
  return true;
}

bool applyLowerBound(ConstantRange &R, const APInt &Bound, bool Inclusive) {
  unsigned Width = R.getBitWidth();
  APInt Lower = Bound.zextOrTrunc(Width);
  if (!Inclusive)
    Lower = Lower + 1;
  ConstantRange Lim(Lower, APInt(Width, 0));
  ConstantRange NewR = R.intersectWith(Lim);
  if (NewR.isEmptySet())
    return false;
  R = NewR;
  return true;
}

bool applyUpperBoundFromRange(ConstantRange &R, const ConstantRange &BoundR,
                              bool Inclusive, bool UseSigned) {
  if (BoundR.isEmptySet())
    return false;
  APInt Upper = UseSigned ? BoundR.getSignedMax() : BoundR.getUnsignedMax();
  if (!applyUpperBound(R, Upper, Inclusive))
    return false;
  return true;
}

bool applyLowerBoundFromRange(ConstantRange &R, const ConstantRange &BoundR,
                              bool Inclusive, bool UseSigned) {
  if (BoundR.isEmptySet())
    return false;
  APInt Lower = UseSigned ? BoundR.getSignedMin() : BoundR.getUnsignedMin();
  if (!applyLowerBound(R, Lower, Inclusive))
    return false;
  return true;
}

bool buildAddRange(const ConstantRange &BaseR, const APInt &Add,
                   ConstantRange &Out) {
  unsigned Width = BaseR.getBitWidth();
  ConstantRange Added = ConstantRange::getFull(Width);
  if (!applyUpperBound(Added, Add, true))
    return false;
  if (!applyLowerBound(Added, Add, true))
    return false;
  Out = BaseR.add(Added);
  return !Out.isEmptySet();
}

bool buildMulRange(const ConstantRange &BaseR, const APInt &Mul,
                   ConstantRange &Out) {
  if (Mul.isNullValue()) {
    Out = ConstantRange(APInt(BaseR.getBitWidth(), 0),
                        APInt(BaseR.getBitWidth(), 1));
    return true;
  }
  Out = BaseR.multiply(ConstantRange(Mul, Mul + 1));
  return !Out.isEmptySet();
}

const Value *stripIntCasts(const Value *V) {
  const Value *Cur = V;
  while (true) {
    if (const auto *CI = dyn_cast<CastInst>(Cur))
      Cur = CI->getOperand(0);
    else
      break;
  }
  return Cur;
}

const Value *stripAllCasts(const Value *V) {
  const Value *Cur = V;
  while (true) {
    if (const auto *CI = dyn_cast<CastInst>(Cur)) {
      Cur = CI->getOperand(0);
      continue;
    }
    if (const auto *CE = dyn_cast<ConstantExpr>(Cur)) {
      if (CE->isCast()) {
        Cur = CE->getOperand(0);
        continue;
      }
    }
    break;
  }
  return Cur;
}

bool dominatesValue(const Instruction *I, const Instruction *Access,
                    DominatorTree &DT) {
  if (!I || !Access)
    return false;
  return DT.dominates(I, Access);
}

bool getCmpPredicateForAccess(const ICmpInst *Cmp,
                              const Instruction *Access,
                              DominatorTree &DT,
                              ICmpInst::Predicate &PredOut) {
  if (!Cmp || !Access)
    return false;
  if (shouldDumpRule14Constraints()) {
    raw_ostream &OS = errs();
    OS << "[DPPRule14][Range][CmpPred] cmp=";
    Cmp->print(OS);
    OS << " access=";
    Access->print(OS);
    OS << "\n";
  }
  for (const User *U : Cmp->users()) {
    if (const auto *AI = dyn_cast<CallInst>(U)) {
      if (const Function *Callee = AI->getCalledFunction()) {
        if (Callee->getName() == "llvm.assume" &&
            dominatesValue(AI, Access, DT)) {
          PredOut = Cmp->getPredicate();
          if (shouldDumpRule14Constraints()) {
            raw_ostream &OS = errs();
            OS << "  via llvm.assume pred="
               << CmpInst::getPredicateName(PredOut) << "\n";
            dumpInst(OS, AI);
          }
          return true;
        }
      }
    }
    const auto *BI = dyn_cast<BranchInst>(U);
    if (!BI || !BI->isConditional())
      continue;
    if (!dominatesValue(BI, Access, DT))
      continue;
    BasicBlock *TrueBB = BI->getSuccessor(0);
    BasicBlock *FalseBB = BI->getSuccessor(1);
    const BasicBlock *AccessBB = Access->getParent();
    if (DT.dominates(TrueBB, AccessBB)) {
      PredOut = Cmp->getPredicate();
      if (shouldDumpRule14Constraints()) {
        raw_ostream &OS = errs();
        OS << "  via true-branch pred="
           << CmpInst::getPredicateName(PredOut) << "\n";
        dumpInst(OS, BI);
      }
      return true;
    }
    if (DT.dominates(FalseBB, AccessBB)) {
      PredOut = Cmp->getInversePredicate();
      if (shouldDumpRule14Constraints()) {
        raw_ostream &OS = errs();
        OS << "  via false-branch pred="
           << CmpInst::getPredicateName(PredOut) << "\n";
        dumpInst(OS, BI);
      }
      return true;
    }
  }
  if (shouldDumpRule14Constraints()) {
    raw_ostream &OS = errs();
    OS << "  no dominating use\n";
  }
  return false;
}

bool isUnsignedPredicate(ICmpInst::Predicate Pred) {
  return Pred == ICmpInst::ICMP_ULT || Pred == ICmpInst::ICMP_ULE ||
         Pred == ICmpInst::ICMP_UGT || Pred == ICmpInst::ICMP_UGE;
}

bool isSignedPredicate(ICmpInst::Predicate Pred) {
  return Pred == ICmpInst::ICMP_SLT || Pred == ICmpInst::ICMP_SLE ||
         Pred == ICmpInst::ICMP_SGT || Pred == ICmpInst::ICMP_SGE;
}

bool updateRangeFromCmp(RangeInfo &R, ICmpInst::Predicate Pred,
                        const ConstantRange &BoundR, bool VarIsLHS,
                        bool &AppliedUpper) {
  if (!isUnsignedPredicate(Pred) && !isSignedPredicate(Pred))
    return false;

  bool IsUpper = false;
  if (VarIsLHS) {
    IsUpper = (Pred == ICmpInst::ICMP_ULT || Pred == ICmpInst::ICMP_ULE ||
               Pred == ICmpInst::ICMP_SLT || Pred == ICmpInst::ICMP_SLE);
  } else {
    IsUpper = (Pred == ICmpInst::ICMP_UGT || Pred == ICmpInst::ICMP_UGE ||
               Pred == ICmpInst::ICMP_SGT || Pred == ICmpInst::ICMP_SGE);
  }
  AppliedUpper = IsUpper;

  ICmpInst::Predicate UsePred = Pred;
  if (!VarIsLHS)
    UsePred = CmpInst::getSwappedPredicate(Pred);

  ConstantRange Bound = BoundR;
  unsigned Width = R.Range.getBitWidth();
  if (Bound.getBitWidth() != Width) {
    if (isSignedPredicate(UsePred))
      Bound = Bound.sextOrTrunc(Width);
    else
      Bound = Bound.zextOrTrunc(Width);
  }

  if (shouldDumpRule14Constraints()) {
    raw_ostream &OS = errs();
    OS << "[DPPRule14][Range][UpdateFromCmp] pred="
       << CmpInst::getPredicateName(Pred)
       << " use-pred=" << CmpInst::getPredicateName(UsePred)
       << " var-is-lhs=" << (VarIsLHS ? "true" : "false")
       << " is-upper=" << (IsUpper ? "true" : "false") << "\n";
    OS << "  bound-range=";
    Bound.print(OS);
    OS << "\n  before=";
    R.Range.print(OS);
    OS << "\n";
  }

  ConstantRange Allowed =
      ConstantRange::makeAllowedICmpRegion(UsePred, Bound);
  ConstantRange NewR = R.Range.intersectWith(Allowed);
  bool Ok = !NewR.isEmptySet();
  if (Ok)
    R.Range = NewR;
  if (shouldDumpRule14Constraints()) {
    raw_ostream &OS = errs();
    OS << "  allowed=";
    Allowed.print(OS);
    OS << "\n  after=";
    R.Range.print(OS);
    OS << " ok=" << (Ok ? "true" : "false") << "\n";
  }
  return Ok;
}

bool getDefSVFGNodeForValue(const Value *V, PAG *P, SVFG *SV,
                            const SVFGNode *&Out) {
  Out = nullptr;
  if (!V || !P || !SV)
    return false;
  if (!P->hasValueNode(V))
    return false;
  PAGNode *PN = P->getPAGNode(P->getValueNode(V));
  if (!PN)
    return false;
  Out = SV->getDefSVFGNode(PN);
  return Out != nullptr;
}

[[maybe_unused]] void collectConstraintInsts(
    const Value *V, AccessContext &Ctx,
    SmallPtrSetImpl<const Instruction *> &Out) {
  if (!V)
    return;
  const SVFGNode *Seed = nullptr;
  if (getDefSVFGNodeForValue(V, Ctx.Pag, Ctx.Svfg, Seed) &&
      isSVFGNodeInFunction(Seed, Ctx.Func)) {
    llvm::SmallVector<const SVFGNode *, 32> Worklist;
    llvm::SmallPtrSet<const SVFGNode *, 32> Visited;
    Worklist.push_back(Seed);
    Visited.insert(Seed);
    while (!Worklist.empty()) {
      const SVFGNode *N = Worklist.pop_back_val();
      if (!isSVFGNodeInFunction(N, Ctx.Func))
        continue;
      if (const auto *Stmt = dyn_cast<StmtSVFGNode>(N)) {
        if (const Instruction *I = dyn_cast<Instruction>(Stmt->getInst()))
          Out.insert(I);
      }
      for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End; ++It) {
        const SVFGEdge *E = *It;
        if (!E)
          continue;
        const SVFGNode *Dst = E->getDstNode();
        if (Dst && Visited.insert(Dst).second)
          Worklist.push_back(Dst);
      }
      for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End; ++It) {
        const SVFGEdge *E = *It;
        if (!E)
          continue;
        const SVFGNode *Src = E->getSrcNode();
        if (Src && Visited.insert(Src).second)
          Worklist.push_back(Src);
      }
      if (Visited.size() > 2048)
        break;
    }
    return;
  }

  if (const auto *I = dyn_cast<Instruction>(V))
    Out.insert(I);
  for (const User *U : V->users()) {
    if (const auto *I = dyn_cast<Instruction>(U))
      Out.insert(I);
  }
}

RangeInfo getRangeFromConstant(const ConstantInt *CI) {
  unsigned Width = CI->getBitWidth();
  APInt Val = CI->getValue();
  RangeInfo R(Width);
  R.Range = ConstantRange(Val, Val + 1);
  R.HasLower = true;
  R.HasUpper = true;
  return R;
}

RangeInfo getRangeFromSCEV(const Value *V, AccessContext &Ctx, DomainKind Dom) {
  unsigned Width = getBitWidth(V, Ctx.DL);
  RangeInfo R(Width);
  if (!V || !Ctx.SE.isSCEVable(V->getType()))
    return R;
  const SCEV *S = Ctx.SE.getSCEV(const_cast<Value *>(V));
  if (Dom == DomainKind::Signed) {
    R.Range = Ctx.SE.getSignedRange(S);
  } else {
    R.Range = Ctx.SE.getUnsignedRange(S);
  }
  if (!R.Range.isFullSet()) {
    R.HasLower = true;
    R.HasUpper = true;
  }
  return R;
}

RangeInfo collectValueRangeInternal(const Value *V, AccessContext &Ctx,
                                    SmallPtrSetImpl<const Value *> &Stack);

struct ConstraintCollector {
  llvm::SmallVector<const Value *, 32> Worklist;
  llvm::SmallPtrSet<const Value *, 32> SeenVals;
  llvm::SmallPtrSet<const Instruction *, 32> Insts;
  llvm::SmallPtrSet<const Value *, 32> EquivVals;
  llvm::SmallVector<const Value *, 8> StoreValues;
  llvm::SmallPtrSet<const Value *, 8> StoreValueSet;
  llvm::SmallVector<const Instruction *, 8> StoreInsts;
};

struct SeedKey;
struct SVFGAccessConstraints;
struct SVFGConstraintBucket;

void applyNonStoreConstraints(RangeInfo &R, const ConstraintCollector &CC,
                              AccessContext &Ctx,
                              SmallPtrSetImpl<const Value *> &Stack,
                              const Value *V);
void applyNonStoreConstraintsWithDeps(
    RangeInfo &R, const ConstraintCollector &CC, AccessContext &Ctx,
    SmallPtrSetImpl<const Value *> &Stack, const Value *V,
    SmallPtrSetImpl<const Value *> *SeedStack,
    const SVFGAccessConstraints *LocalCons,
    const SVFGAccessConstraints *CallCons,
    const SVFGConstraintBucket *LocalB, const SVFGConstraintBucket *CallB);
void applyStoreConstraints(RangeInfo &R, const ConstraintCollector &CC,
                           AccessContext &Ctx,
                           SmallPtrSetImpl<const Value *> &Stack);
bool applyScaleAndOffset(RangeInfo &R, uint64_t Scale, int64_t Offset);
bool applyScaleAndOffsetForIndex(RangeInfo &R, uint64_t Scale, int64_t Offset);
void applyOverflowRules(RangeInfo &R, bool UnsignedUse,
                        const Instruction *Fallback);
bool isSafeByRanges(RangeInfo SizeR, RangeInfo OffR, RangeInfo LenR);
bool isSafeByRangesWithPolicy(RangeInfo SizeR, RangeInfo OffR, RangeInfo LenR,
                              bool NeedOff, bool NeedLen);
void collectRiskInsts(SmallVectorImpl<const Instruction *> &Out,
                      const RangeInfo &R,
                      SmallPtrSetImpl<const Instruction *> &Seen);
void expandAlternatives(const RangeInfo &R, SmallVectorImpl<RangeInfo> &Out);
const Value *resolveBaseObjectInFunction(const Value *BasePtr,
                                         AccessContext &Ctx);
void dumpRangeInfo(raw_ostream &OS, StringRef Label, const RangeInfo &R);
bool getAllocSizeRangeFromCall(const CallBase *CB, AccessContext &Ctx,
                               RangeInfo &Out);
bool buildRangeFromConstSeeds(const SVFGConstraintBucket &B, RangeInfo &Out);
bool buildRangeFromParamConstSeeds(const SVFGConstraintBucket &B,
                                   RangeInfo &Out);
bool buildRangeFromValueConstSeeds(const SVFGConstraintBucket &B,
                                   RangeInfo &Out);
bool buildMulRangeFromConstSeeds(const SVFGConstraintBucket &B, RangeInfo &Out);
bool intersectRanges(RangeInfo &Base, const RangeInfo &Other);
void buildAlternativesFromRanges(const llvm::SmallVector<RangeInfo, 8> &Ranges,
                                 RangeInfo &Out);
bool buildRangeForSeedInScope(const SeedKey &Key, const Value *Root,
                              const SVFGAccessConstraints &LocalCons,
                              const SVFGAccessConstraints *CallCons,
                              AccessContext &Ctx, RangeInfo &Out,
                              SmallPtrSetImpl<const Value *> &Stack);
bool hasConstSeeds(const SVFGAccessConstraints &Cons);

void pushConstraintValue(const Value *V, ConstraintCollector &C) {
  if (!V)
    return;
  if (isa<Constant>(V))
    return;
  if (C.SeenVals.insert(V).second)
    C.Worklist.push_back(V);
}

bool getObjIdsForPtr(const Value *Ptr, AccessContext &Ctx,
                     DenseSet<NodeID> &Out) {
  if (!Ptr || !Ctx.Pag || !Ctx.Svfg)
    return false;
  if (!Ctx.Pag->hasValueNode(Ptr))
    return false;
  NodeID VId = Ctx.Pag->getValueNode(Ptr);
  PointerAnalysis *PTA = Ctx.Svfg->getPTA();
  const NodeBS &Pts = PTA->getPts(VId);
  for (NodeID Id : Pts)
    Out.insert(Id);
  return !Out.empty();
}

void collectConstraintsViaSVFG(const Value *Start, AccessContext &Ctx,
                               ConstraintCollector &C) {
  pushConstraintValue(Start, C);

  while (!C.Worklist.empty()) {
    const Value *V = C.Worklist.pop_back_val();

    if (const auto *I = dyn_cast<Instruction>(V)) {
      if (!isInRegion(I, Ctx))
        continue;
      C.Insts.insert(I);
      C.EquivVals.insert(stripIntCasts(V));
    } else if (isa<Argument>(V)) {
      C.EquivVals.insert(stripIntCasts(V));
    }
    if (const auto *U = dyn_cast<User>(V)) {
      for (const User *Usr : U->users()) {
        if (const auto *UI = dyn_cast<Instruction>(Usr)) {
          if (isInRegion(UI, Ctx) && isConstraintUseInst(UI))
            C.Insts.insert(UI);
        }
      }
    }

    if (const auto *CI = dyn_cast<CastInst>(V)) {
      pushConstraintValue(CI->getOperand(0), C);
      continue;
    }
    if (const auto *BO = dyn_cast<BinaryOperator>(V)) {
      const Value *Op0 = BO->getOperand(0);
      const Value *Op1 = BO->getOperand(1);
      if (!isa<Constant>(Op0))
        pushConstraintValue(Op0, C);
      if (!isa<Constant>(Op1))
        pushConstraintValue(Op1, C);
      continue;
    }
    if (const auto *Phi = dyn_cast<PHINode>(V)) {
      for (const Value *Op : Phi->incoming_values())
        pushConstraintValue(Op, C);
      continue;
    }
    if (const auto *Sel = dyn_cast<SelectInst>(V)) {
      const Value *T = Sel->getTrueValue();
      const Value *F = Sel->getFalseValue();
      if (!isa<Constant>(T))
        pushConstraintValue(T, C);
      if (!isa<Constant>(F))
        pushConstraintValue(F, C);
      continue;
    }
    if (const auto *LI = dyn_cast<LoadInst>(V)) {
      if (!isInRegion(LI, Ctx))
        continue;
      const Value *Ptr = LI->getPointerOperand()->stripPointerCasts();
      DenseSet<NodeID> ObjIds;
      if (!getObjIdsForPtr(Ptr, Ctx, ObjIds))
        continue;
      if (Ctx.Region) {
        for (const BasicBlock *BB : *Ctx.Region) {
          for (const Instruction &I : *BB) {
            const auto *Load = dyn_cast<LoadInst>(&I);
            if (!Load)
              continue;
            if (!Ctx.DT.dominates(Load, Ctx.AccessInst))
              continue;
            const Value *LPtr = Load->getPointerOperand()->stripPointerCasts();
            if (pointerMayReferToObject(LPtr, ObjIds, Ctx.Pag,
                                        Ctx.Svfg->getPTA())) {
              pushConstraintValue(Load, C);
            }
          }
        }
      }
      const SVFGNode *Seed = nullptr;
      if (getDefSVFGNodeForValue(LI, Ctx.Pag, Ctx.Svfg, Seed) && Seed) {
        llvm::SmallVector<const SVFGNode *, 32> NodeWL;
        llvm::SmallPtrSet<const SVFGNode *, 32> NodeSeen;
        NodeWL.push_back(Seed);
        NodeSeen.insert(Seed);
        while (!NodeWL.empty()) {
          const SVFGNode *N = NodeWL.pop_back_val();
          if (!isSVFGNodeInFunction(N, Ctx.Func))
            continue;
          if (const auto *Stmt = dyn_cast<StmtSVFGNode>(N)) {
            if (const Instruction *NI = dyn_cast<Instruction>(Stmt->getInst())) {
              if (!isInRegion(NI, Ctx))
                continue;
              if (const auto *Store = dyn_cast<StoreInst>(NI)) {
                const Value *SPtr =
                    Store->getPointerOperand()->stripPointerCasts();
                if (pointerMayReferToObject(SPtr, ObjIds, Ctx.Pag,
                                            Ctx.Svfg->getPTA())) {
                  if (Store->getParent() == LI->getParent() &&
                      LI->comesBefore(Store)) {
                    continue;
                  }
                  const Value *Val = Store->getValueOperand();
                  if (C.StoreValueSet.insert(Val).second) {
                    C.StoreValues.push_back(Val);
                    C.StoreInsts.push_back(Store);
                  }
                }
                continue;
              } else if (const auto *Load = dyn_cast<LoadInst>(NI)) {
                const Value *LPtr =
                    Load->getPointerOperand()->stripPointerCasts();
                if (pointerMayReferToObject(LPtr, ObjIds, Ctx.Pag,
                                            Ctx.Svfg->getPTA())) {
                  pushConstraintValue(Load, C);
                }
              }
            }
          }
          for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End;
               ++It) {
            const SVFGEdge *E = *It;
            if (!E)
              continue;
            const SVFGNode *Src = E->getSrcNode();
            if (Src && NodeSeen.insert(Src).second)
              NodeWL.push_back(Src);
          /*}
          for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End;
               ++It) {
            const SVFGEdge *E = *It;
            if (!E)
              continue;
            const SVFGNode *Dst = E->getDstNode();
            if (Dst && NodeSeen.insert(Dst).second)
              NodeWL.push_back(Dst);*/
          }
          if (NodeSeen.size() > 2048)
            break;
        }
      }
    }
  }
}

enum class SeedKind { Base, Index, Len };

struct SeedKey {
  const Value *V = nullptr;
  SeedKind Kind = SeedKind::Base;
};

struct ConstraintDepKey {
  const Instruction *Inst = nullptr;
  SeedKey Seed;
  SeedKey Root;
};

struct LoadEquivKey {
  const Instruction *AccessInst = nullptr;
  const SVFGNode *Def = nullptr;
  const Value *Ptr = nullptr;
};

} // namespace

namespace llvm {
template <> struct DenseMapInfo<SeedKey> {
  static inline SeedKey getEmptyKey() {
    return {DenseMapInfo<const Value *>::getEmptyKey(), ::SeedKind::Base};
  }
  static inline SeedKey getTombstoneKey() {
    return {DenseMapInfo<const Value *>::getTombstoneKey(), ::SeedKind::Base};
  }
  static unsigned getHashValue(const SeedKey &K) {
    return hash_combine(K.V, static_cast<unsigned>(K.Kind));
  }
  static bool isEqual(const SeedKey &L, const SeedKey &R) {
    return L.V == R.V && L.Kind == R.Kind;
  }
};
template <> struct DenseMapInfo<ConstraintDepKey> {
  static inline ConstraintDepKey getEmptyKey() {
    return {DenseMapInfo<const Instruction *>::getEmptyKey(),
            DenseMapInfo<SeedKey>::getEmptyKey(),
            DenseMapInfo<SeedKey>::getEmptyKey()};
  }
  static inline ConstraintDepKey getTombstoneKey() {
    return {DenseMapInfo<const Instruction *>::getTombstoneKey(),
            DenseMapInfo<SeedKey>::getTombstoneKey(),
            DenseMapInfo<SeedKey>::getTombstoneKey()};
  }
  static unsigned getHashValue(const ConstraintDepKey &K) {
    return hash_combine(K.Inst, DenseMapInfo<SeedKey>::getHashValue(K.Seed),
                        DenseMapInfo<SeedKey>::getHashValue(K.Root));
  }
  static bool isEqual(const ConstraintDepKey &L, const ConstraintDepKey &R) {
    return L.Inst == R.Inst &&
           DenseMapInfo<SeedKey>::isEqual(L.Seed, R.Seed) &&
           DenseMapInfo<SeedKey>::isEqual(L.Root, R.Root);
  }
};
template <> struct DenseMapInfo<LoadEquivKey> {
  static inline LoadEquivKey getEmptyKey() {
    return {DenseMapInfo<const Instruction *>::getEmptyKey(),
            DenseMapInfo<const SVFGNode *>::getEmptyKey(),
            DenseMapInfo<const Value *>::getEmptyKey()};
  }
  static inline LoadEquivKey getTombstoneKey() {
    return {DenseMapInfo<const Instruction *>::getTombstoneKey(),
            DenseMapInfo<const SVFGNode *>::getTombstoneKey(),
            DenseMapInfo<const Value *>::getTombstoneKey()};
  }
  static unsigned getHashValue(const LoadEquivKey &K) {
    return hash_combine(K.AccessInst, K.Def, K.Ptr);
  }
  static bool isEqual(const LoadEquivKey &L, const LoadEquivKey &R) {
    return L.AccessInst == R.AccessInst && L.Def == R.Def && L.Ptr == R.Ptr;
  }
};
} // namespace llvm

namespace {

struct SVFGConstraintBucket {
  SmallPtrSet<const Instruction *, 32> ConstraintInsts;
  DenseMap<const Instruction *, llvm::SmallVector<SeedKey, 2>> ConstraintDeps;
  llvm::SmallVector<const Instruction *, 16> StoreInsts;
  llvm::SmallVector<const SVFGNode *, 16> MSSAPhis;
  llvm::SmallVector<const Value *, 16> ForwardValues;
  llvm::SmallVector<const SVFGNode *, 16> ForwardNodes;
  llvm::SmallVector<const Value *, 8> ConstSeeds;
  llvm::SmallVector<const Value *, 8> ParamConstSeeds;
  llvm::SmallVector<const Value *, 8> ValueConstSeeds;
  llvm::SmallVector<const Value *, 8> LenSeeds;
  const Value *BaseSourceGEP = nullptr;
  llvm::SmallVector<const Instruction *, 8> AliasLoads;
  enum class StoreTiming { PreAccess, InLoop, Unknown };
  enum class StoreSourceKind {
    Unknown,
    IntFromGEP,
    IntFromCallLen,
    IntFromCallValue,
    PtrFromGEP,
    PtrFromAlloc,
    PtrFromCopy
  };
  enum class BaseSourceKind {
    Unknown,
    GEP,
    Alloca,
    Global,
    AllocCall,
    CopyCall,
    Argument,
    Other
  };
  struct BaseSourceInfo {
    const Value *Source = nullptr;
    const StoreInst *Store = nullptr;
    BaseSourceKind Kind = BaseSourceKind::Unknown;
  };
  struct StoreMeta {
    const StoreInst *Inst = nullptr;
    StoreTiming Timing = StoreTiming::Unknown;
    StoreSourceKind SourceKind = StoreSourceKind::Unknown;
    const Value *SourceValue = nullptr;
    unsigned GroupId = 0;
  };
  llvm::SmallVector<BaseSourceInfo, 8> BaseSources;
  DenseMap<const StoreInst *, StoreMeta> StoreMetaMap;
  SmallPtrSet<const Instruction *, 32> StoreInstSet;
  SmallPtrSet<const SVFGNode *, 32> MSSAPhiSet;
  SmallPtrSet<const Value *, 32> ForwardValueSet;
  SmallPtrSet<const SVFGNode *, 32> ForwardNodeSet;
  SmallPtrSet<const Value *, 32> ConstSeedSet;
  SmallPtrSet<const Value *, 32> ParamConstSeedSet;
  SmallPtrSet<const Value *, 32> ValueConstSeedSet;
  SmallPtrSet<const Value *, 32> LenSeedSet;
  SmallPtrSet<const Value *, 32> BaseSourceSet;
  SmallPtrSet<const Instruction *, 16> AliasLoadSet;
};

struct SVFGAccessConstraints {
  DenseMap<SeedKey, std::shared_ptr<SVFGConstraintBucket>> Buckets;
};

enum class CrossProcDir { Backward, Forward };

struct SVFGAccessConstraintsByCallsite {
  SVFGAccessConstraints Local;
  DenseMap<const Instruction *, SVFGAccessConstraints> PerCallsite;
  const Instruction *ContainerAccess = nullptr;
};

struct AccessAnalysisState {
  DenseMap<const Instruction *, const Instruction *> ContainerAccessMap;
  DenseMap<const Instruction *, SVFGAccessConstraintsByCallsite> AccessConsCache;
  DenseSet<const Instruction *> AccessAnalyzed;
  DenseSet<const Instruction *> AccessInProgress;
  DenseSet<ConstraintDepKey> DepVisited;
  DenseMap<LoadEquivKey, const LoadInst *> LoadCanonical;
};

struct CrossProcSeed {
  const Instruction *CallInst = nullptr;
  const Function *TargetFunc = nullptr;
  const SVFGNode *SeedNode = nullptr;
  const Value *SeedValue = nullptr;
  SeedKind Kind = SeedKind::Base;
  CrossProcDir Dir = CrossProcDir::Backward;
  bool HasCSId = false;
  CallSiteID CSId = 0;
  const Value *BucketValue = nullptr;
  unsigned Depth = 0;
};

struct InterprocState {
  llvm::SmallVector<CrossProcSeed, 16> Worklist;
  llvm::SmallVector<CrossProcSeed, 64> Visited;
  DenseMap<const Instruction *, SVFGAccessConstraints> *PerCallsite = nullptr;
};

struct AccessSeed {
  const Value *V = nullptr;
  SeedKind Kind = SeedKind::Base;
};

const Value *getValueFromPAGNode(const PAGNode *PN) {
  if (!PN || !PN->hasValue())
    return nullptr;
  return PN->getValue();
}

const Instruction *getCallInstFromCallSite(const CallBlockNode *CBN) {
  return CBN ? CBN->getCallSite() : nullptr;
}

bool isSameCrossProcSeed(const CrossProcSeed &A, const CrossProcSeed &B) {
  return A.CallInst == B.CallInst && A.TargetFunc == B.TargetFunc &&
         A.SeedNode == B.SeedNode && A.SeedValue == B.SeedValue &&
         A.Kind == B.Kind && A.Dir == B.Dir && A.HasCSId == B.HasCSId &&
         (!A.HasCSId || A.CSId == B.CSId) && A.BucketValue == B.BucketValue;
}

bool pushCrossProcSeed(InterprocState &State, const CrossProcSeed &Seed) {
  if (!State.PerCallsite || !Seed.CallInst || !Seed.TargetFunc)
    return false;
  if (!Seed.SeedValue && !Seed.SeedNode)
    return false;
  if (Seed.Depth > kMaxCrossProcDepth)
    return false;
  if (Seed.TargetFunc->isDeclaration())
    return false;
  for (const CrossProcSeed &Seen : State.Visited) {
    if (isSameCrossProcSeed(Seen, Seed))
      return false;
  }
  State.Visited.push_back(Seed);
  State.Worklist.push_back(Seed);
  return true;
}

bool getCallSiteIdFromEdge(const SVFGEdge *E, CallSiteID &Out) {
  if (!E)
    return false;
  if (const auto *CE = dyn_cast<CallDirSVFGEdge>(E)) {
    Out = CE->getCallSiteId();
    return true;
  }
  if (const auto *CE = dyn_cast<CallIndSVFGEdge>(E)) {
    Out = CE->getCallSiteId();
    return true;
  }
  if (const auto *RE = dyn_cast<RetDirSVFGEdge>(E)) {
    Out = RE->getCallSiteId();
    return true;
  }
  if (const auto *RE = dyn_cast<RetIndSVFGEdge>(E)) {
    Out = RE->getCallSiteId();
    return true;
  }
  return false;
}

SVFGConstraintBucket &getBucket(SVFGAccessConstraints &Out,
                                const SeedKey &Key) {
  std::shared_ptr<SVFGConstraintBucket> &Ptr = Out.Buckets[Key];
  if (!Ptr)
    Ptr = std::make_shared<SVFGConstraintBucket>();
  return *Ptr;
}

const Value *normalizeSeedValue(const Value *V, SeedKind Kind) {
  if (!V)
    return nullptr;
  if (Kind == SeedKind::Base)
    return V->stripPointerCasts();
  return stripIntCasts(V);
}

SeedKey makeSeedKey(const Value *V, SeedKind Kind) {
  return {normalizeSeedValue(V, Kind), Kind};
}

const char *seedKindToString(SeedKind Kind) {
  switch (Kind) {
  case SeedKind::Base:
    return "base";
  case SeedKind::Index:
    return "offset";
  case SeedKind::Len:
    return "len";
  }
  return "seed";
}

const SVFGNode *getUniqueIndirectDefNode(const SVFGNode *N);
const Value *canonicalizeSeedValue(const Value *V, SeedKind Kind,
                                   AccessContext &Ctx,
                                   SVFGAccessConstraints *Owner);

const Instruction *findContainerAccessFromPtr(const Value *Ptr) {
  if (!Ptr)
    return nullptr;
  llvm::SmallVector<const Value *, 8> Worklist;
  llvm::SmallPtrSet<const Value *, 16> Seen;
  const Instruction *Found = nullptr;
  Worklist.push_back(Ptr);

  while (!Worklist.empty()) {
    const Value *V = Worklist.pop_back_val();
    if (!V)
      continue;
    V = V->stripPointerCasts();
    if (!Seen.insert(V).second)
      continue;

    if (const auto *GEP = dyn_cast<GetElementPtrInst>(V)) {
      if (!Found)
        Found = GEP;
      else if (Found != GEP)
        return nullptr;
      continue;
    }

    if (const auto *PN = dyn_cast<PHINode>(V)) {
      for (const Value *Inc : PN->incoming_values())
        Worklist.push_back(Inc);
      continue;
    }

    if (const auto *SI = dyn_cast<SelectInst>(V)) {
      Worklist.push_back(SI->getTrueValue());
      Worklist.push_back(SI->getFalseValue());
      continue;
    }
  }
  return Found;
}

const Instruction *findContainerAccessFromSeed(const Value *Seed) {
  if (!Seed)
    return nullptr;
  const Value *V = Seed->stripPointerCasts();
  const auto *L = dyn_cast<LoadInst>(V);
  if (!L)
    return nullptr;
  if (!L->getType()->isPointerTy())
    return nullptr;
  return findContainerAccessFromPtr(L->getPointerOperand());
}

bool isStoreToContainerElement(const StoreInst *S,
                               const Instruction *ContainerAccess) {
  if (!S || !ContainerAccess)
    return false;
  const auto *CA = dyn_cast<GetElementPtrInst>(ContainerAccess);
  if (!CA)
    return false;
  const Value *CA_Base = CA->getPointerOperand()->stripPointerCasts();
  const Value *SP = S->getPointerOperand()->stripPointerCasts();
  const auto *SGEP = dyn_cast<GetElementPtrInst>(SP);
  if (!SGEP)
    return false;
  const Value *SG_Base = SGEP->getPointerOperand()->stripPointerCasts();
  if (SG_Base == CA_Base)
    return true;
  const auto *CA_Load = dyn_cast<LoadInst>(CA_Base);
  const auto *SG_Load = dyn_cast<LoadInst>(SG_Base);
  if (!CA_Load || !SG_Load)
    return false;
  const Value *CA_Ptr = CA_Load->getPointerOperand()->stripPointerCasts();
  const Value *SG_Ptr = SG_Load->getPointerOperand()->stripPointerCasts();
  return CA_Ptr == SG_Ptr;
}

bool collectCallInstsFromSeedNode(
    const SVFGNode *SeedNode,
    llvm::SmallVectorImpl<const Instruction *> &Out) {
  if (!SeedNode)
    return false;
  llvm::SmallVector<const SVFGNode *, 64> Worklist;
  llvm::SmallPtrSet<const SVFGNode *, 32> Seen;
  llvm::SmallPtrSet<const Instruction *, 16> SeenCalls;
  Worklist.push_back(SeedNode);
  Seen.insert(SeedNode);

  while (!Worklist.empty()) {
    const SVFGNode *N = Worklist.pop_back_val();
    if (!N)
      continue;

    if (const auto *AR = dyn_cast<ActualRetVFGNode>(N)) {
      const Instruction *CallInst = getCallInstFromCallSite(AR->getCallSite());
      if (CallInst && SeenCalls.insert(CallInst).second)
        Out.push_back(CallInst);
    } else if (const auto *AP = dyn_cast<ActualParmVFGNode>(N)) {
      const Instruction *CallInst = getCallInstFromCallSite(AP->getCallSite());
      if (CallInst && SeenCalls.insert(CallInst).second)
        Out.push_back(CallInst);
    }

    for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End; ++It) {
      const SVFGEdge *E = *It;
      if (!E)
        continue;
      if (!E->isDirectVFGEdge() && !E->isRetVFGEdge())
        continue;
      const SVFGNode *Src = E->getSrcNode();
      if (Src && Seen.insert(Src).second)
        Worklist.push_back(Src);
    }
    if (Seen.size() > 512)
      break;
  }
  return !Out.empty();
}

bool collectBucketsForSeed(
    SeedKind Kind, const Value *Seed, AccessContext &Ctx,
    const SVFGAccessConstraintsByCallsite &Cons,
    llvm::SmallVectorImpl<const SVFGConstraintBucket *> &Out) {
  const Value *Canon = canonicalizeSeedValue(Seed, Kind, Ctx, nullptr);
  SeedKey Key = makeSeedKey(Canon, Kind);
  if (!Key.V)
    return false;

  llvm::SmallPtrSet<const SVFGConstraintBucket *, 8> Seen;
  auto AddBucket = [&](const SVFGConstraintBucket *B) {
    if (B && Seen.insert(B).second)
      Out.push_back(B);
  };

  auto LIt = Cons.Local.Buckets.find(Key);
  if (LIt != Cons.Local.Buckets.end())
    AddBucket(LIt->second.get());

  const SVFGNode *SeedNode = nullptr;
  llvm::SmallVector<const Instruction *, 8> CallInsts;
  if (getDefSVFGNodeForValue(Key.V, Ctx.Pag, Ctx.Svfg, SeedNode) &&
      SeedNode) {
    collectCallInstsFromSeedNode(SeedNode, CallInsts);
    for (const Instruction *CallInst : CallInsts) {
      auto It = Cons.PerCallsite.find(CallInst);
      if (It == Cons.PerCallsite.end())
        continue;
      auto BIt = It->second.Buckets.find(Key);
      if (BIt != It->second.Buckets.end())
        AddBucket(BIt->second.get());
    }
  }

  if (isa<Argument>(Key.V) && !Cons.PerCallsite.empty()) {
    for (const auto &It : Cons.PerCallsite) {
      auto BIt = It.second.Buckets.find(Key);
      if (BIt != It.second.Buckets.end())
        AddBucket(BIt->second.get());
    }
  }

  return !Out.empty();
}

void addForwardValue(SVFGConstraintBucket &B, const Value *V) {
  if (!V)
    return;
  if (B.ForwardValueSet.insert(V).second)
    B.ForwardValues.push_back(V);
}

void addForwardNode(SVFGConstraintBucket &B, const SVFGNode *N) {
  if (!N)
    return;
  if (B.ForwardNodeSet.insert(N).second)
    B.ForwardNodes.push_back(N);
}

void addStoreInst(SVFGConstraintBucket &B, const Instruction *I) {
  if (!I)
    return;
  if (B.StoreInstSet.insert(I).second)
    B.StoreInsts.push_back(I);
}

void addBaseSource(SVFGConstraintBucket &B, const Value *V,
                   SVFGConstraintBucket::BaseSourceKind Kind,
                   const StoreInst *S) {
  if (!V)
    return;
  const Value *Key = stripAllCasts(V);
  if (!Key)
    return;
  if (!B.BaseSourceSet.insert(Key).second)
    return;
  SVFGConstraintBucket::BaseSourceInfo Info;
  Info.Source = Key;
  Info.Store = S;
  Info.Kind = Kind;
  B.BaseSources.push_back(Info);
}

void addMSSAPhi(SVFGConstraintBucket &B, const SVFGNode *N) {
  if (!N)
    return;
  if (B.MSSAPhiSet.insert(N).second)
    B.MSSAPhis.push_back(N);
}

void addConstSeed(SVFGConstraintBucket &B, const Value *V) {
  if (!V)
    return;
  if (B.ConstSeedSet.insert(V).second)
    B.ConstSeeds.push_back(V);
}

void addParamConstSeed(SVFGConstraintBucket &B, const Value *V) {
  if (!V)
    return;
  if (B.ParamConstSeedSet.insert(V).second)
    B.ParamConstSeeds.push_back(V);
}

void addValueConstSeed(SVFGConstraintBucket &B, const Value *V) {
  if (!V)
    return;
  if (B.ValueConstSeedSet.insert(V).second)
    B.ValueConstSeeds.push_back(V);
}

void addLenSeedValue(SVFGConstraintBucket &B, const Value *V) {
  if (!V)
    return;
  if (B.LenSeedSet.insert(V).second)
    B.LenSeeds.push_back(V);
}

bool isConstraintOrCalcInst(const Instruction *I);
bool shouldExpandConstraintOperand(const Value *V);

void collectConstraintsBackward(const Value *Seed, SeedKind Kind,
                                const Value *BucketValue, AccessContext &Ctx,
                                SVFGAccessConstraints *Owner,
                                SVFGConstraintBucket &Out,
                                InterprocState *Interproc);

void recordConstraintDeps(const Instruction *I, SeedKind Kind,
                          const Value *Seed, AccessContext &Ctx,
                          SVFGAccessConstraints *Owner,
                          SVFGConstraintBucket &B,
                          InterprocState *Interproc) {
  if (!I)
    return;
  if (Kind == SeedKind::Base)
    return;
  if (!isConstraintOrCalcInst(I))
    return;
  if (!Owner)
    return;

  const Value *NormSeed = canonicalizeSeedValue(Seed, Kind, Ctx, Owner);
  SeedKey RootKey = makeSeedKey(NormSeed, Kind);
  if (!RootKey.V)
    return;
  for (const Use &U : I->operands()) {
    const Value *Op = U.get();
    if (!shouldExpandConstraintOperand(Op))
      continue;
    const Value *NormOp = canonicalizeSeedValue(Op, Kind, Ctx, Owner);
    if (!NormOp || NormOp == NormSeed)
      continue;
    if (const auto *OpI = dyn_cast<Instruction>(NormOp)) {
      if (!isInRegion(OpI, Ctx))
        continue;
    }
    SeedKey DepKey = makeSeedKey(NormOp, Kind);
    if (!DepKey.V)
      continue;
    if (Ctx.AnalysisState) {
      ConstraintDepKey Key{I, DepKey, RootKey};
      if (!Ctx.AnalysisState->DepVisited.insert(Key).second)
        continue;
    }

    auto &Deps = B.ConstraintDeps[I];
    bool Exists = false;
    for (const SeedKey &Seen : Deps) {
      if (Seen.V == DepKey.V && Seen.Kind == DepKey.Kind) {
        Exists = true;
        break;
      }
    }
    if (!Exists)
      Deps.push_back(DepKey);

    SVFGConstraintBucket &DepBucket = getBucket(*Owner, DepKey);
    if (isa<Constant>(DepKey.V))
      addValueConstSeed(DepBucket, DepKey.V);
    else
      addForwardValue(DepBucket, DepKey.V);
    collectConstraintsBackward(DepKey.V, Kind, DepKey.V, Ctx, Owner, DepBucket,
                               Interproc);
  }
}

bool isMemoryPhiNode(const SVFGNode *N) {
  if (!N)
    return false;
  auto K = static_cast<VFGNode::VFGNodeK>(N->getNodeKind());
  return K == VFGNode::MPhi || K == VFGNode::MIntraPhi ||
         K == VFGNode::MInterPhi;
}

bool isCrossProcMemNode(const SVFGNode *N) {
  if (!N)
    return false;
  auto K = static_cast<VFGNode::VFGNodeK>(N->getNodeKind());
  return K == VFGNode::APIN || K == VFGNode::APOUT || K == VFGNode::FPIN ||
         K == VFGNode::FPOUT;
}

bool isConstraintOrCalcInst(const Instruction *I) {
  if (!I)
    return false;
  if (isa<ICmpInst>(I) || isa<FCmpInst>(I) || isa<SelectInst>(I))
    return true;
  if (isa<BinaryOperator>(I) || isa<UnaryOperator>(I))
    return true;
  if (isa<CastInst>(I))
    return true;
  if (const auto *CB = dyn_cast<CallBase>(I)) {
    const Function *Callee = CB->getCalledFunction();
    return Callee && Callee->getName() == "llvm.assume";
  }
  return false;
}

bool shouldExpandConstraintOperand(const Value *V) {
  if (!V)
    return false;
  if (isa<Constant>(V))
    return false;
  Type *Ty = V->getType();
  if (!Ty || Ty->isPointerTy())
    return false;
  return Ty->isIntegerTy();
}

const SVFGNode *getUniqueIndirectDefNode(const SVFGNode *N) {
  if (!N)
    return nullptr;
  const SVFGNode *Def = nullptr;
  for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End; ++It) {
    const SVFGEdge *E = *It;
    if (!E || !E->isIndirectVFGEdge())
      continue;
    const SVFGNode *Src = E->getSrcNode();
    if (!Src)
      continue;
    if (!Def)
      Def = Src;
    else if (Def != Src)
      return nullptr;
  }
  return Def;
}

const Value *canonicalizeSeedValue(const Value *V, SeedKind Kind,
                                   AccessContext &Ctx,
                                   SVFGAccessConstraints *Owner) {
  const Value *Norm = normalizeSeedValue(V, Kind);
  if (!Norm)
    return nullptr;
  if (Kind == SeedKind::Base)
    return Norm;
  if (!Ctx.AnalysisState)
    return Norm;
  const auto *L = dyn_cast<LoadInst>(Norm);
  if (!L || !L->getType()->isIntegerTy())
    return Norm;

  const SVFGNode *LoadNode = nullptr;
  if (!getDefSVFGNodeForValue(L, Ctx.Pag, Ctx.Svfg, LoadNode) || !LoadNode)
    return Norm;
  const SVFGNode *Def = getUniqueIndirectDefNode(LoadNode);
  if (!Def)
    return Norm;
  const Value *Ptr = L->getPointerOperand()->stripPointerCasts();
  LoadEquivKey Key{Ctx.AccessInst, Def, Ptr};
  auto It = Ctx.AnalysisState->LoadCanonical.find(Key);
  if (It == Ctx.AnalysisState->LoadCanonical.end()) {
    Ctx.AnalysisState->LoadCanonical.insert({Key, L});
    return L;
  }
  const LoadInst *Canon = It->second;
  if (Canon != L) {
    if (Owner) {
      SeedKey CanonKey = makeSeedKey(Canon, Kind);
      if (CanonKey.V) {
        SVFGConstraintBucket &B = getBucket(*Owner, CanonKey);
        if (B.AliasLoadSet.insert(L).second)
          B.AliasLoads.push_back(L);
      }
    }
  }
  return Canon;
}

bool isArithOrCastInst(const Instruction *I) {
  if (!I)
    return false;
  if (isa<BinaryOperator>(I) || isa<UnaryOperator>(I) || isa<CastInst>(I))
    return true;
  if (isa<PHINode>(I) || isa<SelectInst>(I))
    return true;
  return false;
}

bool isAllocaMemoryObject(const AllocaInst *AI) {
  if (!AI)
    return false;
  Type *Ty = AI->getAllocatedType();
  if (!Ty)
    return false;
  if (Ty->isPointerTy())
    return false;
  if (Ty->isArrayTy() || Ty->isStructTy() || Ty->isVectorTy())
    return true;
  if (AI->isArrayAllocation())
    return true;
  return false;
}

bool collectAllocLenSeedsFromCall(const CallBase *CB,
                                  SmallVectorImpl<const Value *> &Out) {
  if (!CB)
    return false;
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return false;
  StringRef Name = Callee->getName();
  if (Name == "malloc" || Name.startswith("_Znwm") || Name.startswith("_Znam")) {
    if (CB->arg_size() < 1)
      return false;
    Out.push_back(CB->getArgOperand(0));
    return true;
  }
  if (Name == "realloc") {
    if (CB->arg_size() < 2)
      return false;
    Out.push_back(CB->getArgOperand(1));
    return true;
  }
  if (Name == "calloc") {
    if (CB->arg_size() < 2)
      return false;
    Out.push_back(CB->getArgOperand(0));
    Out.push_back(CB->getArgOperand(1));
    return true;
  }
  return false;
}

bool collectAllocLenSeedsFromWrapperReturn(
    const Function *F, SmallVectorImpl<const Value *> &Out) {
  if (!F || F->isDeclaration())
    return false;
  llvm::SmallVector<const Value *, 16> Worklist;
  llvm::SmallPtrSet<const Value *, 32> Seen;

  auto PushValue = [&](const Value *V) {
    if (!V)
      return;
    V = V->stripPointerCasts();
    if (Seen.insert(V).second)
      Worklist.push_back(V);
  };

  for (const BasicBlock &BB : *F) {
    const auto *RI = dyn_cast<ReturnInst>(BB.getTerminator());
    if (!RI)
      continue;
    const Value *RV = RI->getReturnValue();
    PushValue(RV);
  }

  bool Added = false;
  while (!Worklist.empty()) {
    const Value *V = Worklist.pop_back_val();
    if (!V)
      continue;

    if (const auto *CB = dyn_cast<CallBase>(V)) {
      llvm::SmallVector<const Value *, 2> SizeSeeds;
      if (collectAllocLenSeedsFromCall(CB, SizeSeeds)) {
        for (const Value *SizeVal : SizeSeeds)
          Out.push_back(SizeVal);
        Added = true;
      }
      continue;
    }

    if (const auto *PN = dyn_cast<PHINode>(V)) {
      for (const Value *Inc : PN->incoming_values()) {
        PushValue(Inc);
      }
      continue;
    }

    if (const auto *SI = dyn_cast<SelectInst>(V)) {
      const Value *TV = SI->getTrueValue();
      const Value *FV = SI->getFalseValue();
      PushValue(TV);
      PushValue(FV);
      continue;
    }

    if (const auto *LI = dyn_cast<LoadInst>(V)) {
      const Value *Ptr = LI->getPointerOperand()->stripPointerCasts();
      if (const auto *GEP = dyn_cast<GetElementPtrInst>(Ptr))
        Ptr = GEP->getPointerOperand()->stripPointerCasts();
      if (const auto *AI = dyn_cast<AllocaInst>(Ptr)) {
        for (const User *U : AI->users()) {
          const auto *SI = dyn_cast<StoreInst>(U);
          if (!SI)
            continue;
          const Value *Stored = SI->getValueOperand();
          PushValue(Stored);
        }
      }
      continue;
    }
  }
  return Added;
}

const Value *getValueFromSVFGNode(const SVFGNode *N) {
  if (!N)
    return nullptr;
  if (const auto *Stmt = dyn_cast<StmtSVFGNode>(N))
    return Stmt->getInst();
  return nullptr;
}

const Instruction *getInstFromVFGNode(const SVFGNode *N) {
  if (!N)
    return nullptr;
  if (const auto *Stmt = dyn_cast<StmtSVFGNode>(N))
    return dyn_cast_or_null<Instruction>(Stmt->getInst());
  if (const auto *Cmp = dyn_cast<CmpVFGNode>(N))
    return dyn_cast_or_null<Instruction>(Cmp->getRes()->getValue());
  if (const auto *Bin = dyn_cast<BinaryOPVFGNode>(N))
    return dyn_cast_or_null<Instruction>(Bin->getRes()->getValue());
  if (const auto *Un = dyn_cast<UnaryOPVFGNode>(N))
    return dyn_cast_or_null<Instruction>(Un->getRes()->getValue());
  return nullptr;
}

enum class CallValueSemantics { Unknown, Len, Value, Alloc, Copy };

const char *storeTimingToString(SVFGConstraintBucket::StoreTiming T) {
  switch (T) {
  case SVFGConstraintBucket::StoreTiming::PreAccess:
    return "pre";
  case SVFGConstraintBucket::StoreTiming::InLoop:
    return "inloop";
  case SVFGConstraintBucket::StoreTiming::Unknown:
    break;
  }
  return "unknown";
}

const char *storeSourceKindToString(SVFGConstraintBucket::StoreSourceKind K) {
  switch (K) {
  case SVFGConstraintBucket::StoreSourceKind::IntFromGEP:
    return "int-gep";
  case SVFGConstraintBucket::StoreSourceKind::IntFromCallLen:
    return "int-call-len";
  case SVFGConstraintBucket::StoreSourceKind::IntFromCallValue:
    return "int-call-value";
  case SVFGConstraintBucket::StoreSourceKind::PtrFromGEP:
    return "ptr-gep";
  case SVFGConstraintBucket::StoreSourceKind::PtrFromAlloc:
    return "ptr-alloc";
  case SVFGConstraintBucket::StoreSourceKind::PtrFromCopy:
    return "ptr-copy";
  case SVFGConstraintBucket::StoreSourceKind::Unknown:
    break;
  }
  return "unknown";
}

const char *baseSourceKindToString(SVFGConstraintBucket::BaseSourceKind K) {
  switch (K) {
  case SVFGConstraintBucket::BaseSourceKind::GEP:
    return "gep";
  case SVFGConstraintBucket::BaseSourceKind::Alloca:
    return "alloca";
  case SVFGConstraintBucket::BaseSourceKind::Global:
    return "global";
  case SVFGConstraintBucket::BaseSourceKind::AllocCall:
    return "alloc-call";
  case SVFGConstraintBucket::BaseSourceKind::CopyCall:
    return "copy-call";
  case SVFGConstraintBucket::BaseSourceKind::Argument:
    return "argument";
  case SVFGConstraintBucket::BaseSourceKind::Other:
    return "other";
  case SVFGConstraintBucket::BaseSourceKind::Unknown:
    break;
  }
  return "unknown";
}

SVFGConstraintBucket::StoreMeta &
getStoreMeta(SVFGConstraintBucket &B, const StoreInst *S) {
  auto It = B.StoreMetaMap.find(S);
  if (It != B.StoreMetaMap.end())
    return It->second;
  SVFGConstraintBucket::StoreMeta M;
  M.Inst = S;
  return B.StoreMetaMap.insert({S, M}).first->second;
}

SVFGConstraintBucket::StoreTiming classifyStoreTiming(const StoreInst *S,
                                                      AccessContext &Ctx) {
  if (!S || !Ctx.AccessInst)
    return SVFGConstraintBucket::StoreTiming::Unknown;
  if (!isInRegion(S, Ctx))
    return SVFGConstraintBucket::StoreTiming::Unknown;
  if (!Ctx.DT.dominates(S, Ctx.AccessInst))
    return SVFGConstraintBucket::StoreTiming::Unknown;
  const Loop *L =
      Ctx.LI ? Ctx.LI->getLoopFor(Ctx.AccessInst->getParent()) : nullptr;
  if (!L)
    return SVFGConstraintBucket::StoreTiming::PreAccess;
  if (isPreLoopStore(S, Ctx))
    return SVFGConstraintBucket::StoreTiming::PreAccess;
  return SVFGConstraintBucket::StoreTiming::InLoop;
}

CallValueSemantics classifyLibCallSemantics(const CallBase *CB) {
  if (!CB)
    return CallValueSemantics::Unknown;
  llvm::SmallVector<const Value *, 2> SizeSeeds;
  if (collectAllocLenSeedsFromCall(CB, SizeSeeds))
    return CallValueSemantics::Alloc;
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return CallValueSemantics::Unknown;
  StringRef Name = Callee->getName();
  if (Name == "strlen" || Name == "strnlen")
    return CallValueSemantics::Len;
  if (Name == "atoi" || Name == "atol" || Name == "atoll" ||
      Name == "strtol" || Name == "strtoll" || Name == "strtoul" ||
      Name == "strtoull")
    return CallValueSemantics::Value;
  if (Name == "memcpy" || Name == "memmove" || Name == "strcpy" ||
      Name == "strncpy" || Name == "strcat" || Name == "strncat" ||
      Name == "bcopy")
    return CallValueSemantics::Copy;
  return CallValueSemantics::Unknown;
}

SVFGConstraintBucket::StoreSourceKind
classifyStoreValueSource(const Value *V, const Value *&OutSource) {
  OutSource = nullptr;
  if (!V)
    return SVFGConstraintBucket::StoreSourceKind::Unknown;
  const Value *Stripped = stripAllCasts(V);
  if (const auto *GEP = dyn_cast<GEPOperator>(Stripped)) {
    OutSource = GEP;
    if (V->getType()->isPointerTy())
      return SVFGConstraintBucket::StoreSourceKind::PtrFromGEP;
    if (V->getType()->isIntegerTy())
      return SVFGConstraintBucket::StoreSourceKind::IntFromGEP;
    return SVFGConstraintBucket::StoreSourceKind::Unknown;
  }
  const auto *CB = dyn_cast<CallBase>(Stripped);
  if (!CB)
    return SVFGConstraintBucket::StoreSourceKind::Unknown;
  CallValueSemantics Sem = classifyLibCallSemantics(CB);
  if (V->getType()->isIntegerTy()) {
    if (Sem == CallValueSemantics::Len) {
      OutSource = CB->arg_size() > 0 ? CB->getArgOperand(0) : CB;
      return SVFGConstraintBucket::StoreSourceKind::IntFromCallLen;
    }
    if (Sem == CallValueSemantics::Value) {
      OutSource = CB->arg_size() > 0 ? CB->getArgOperand(0) : CB;
      return SVFGConstraintBucket::StoreSourceKind::IntFromCallValue;
    }
  }
  if (V->getType()->isPointerTy()) {
    if (Sem == CallValueSemantics::Alloc) {
      OutSource = CB;
      return SVFGConstraintBucket::StoreSourceKind::PtrFromAlloc;
    }
    if (Sem == CallValueSemantics::Copy) {
      OutSource = CB;
      return SVFGConstraintBucket::StoreSourceKind::PtrFromCopy;
    }
  }
  return SVFGConstraintBucket::StoreSourceKind::Unknown;
}

SVFGConstraintBucket::BaseSourceKind
classifyBaseSourceValue(const Value *V, const Value *&OutSource) {
  OutSource = nullptr;
  if (!V)
    return SVFGConstraintBucket::BaseSourceKind::Unknown;
  const Value *Stripped = stripAllCasts(V);
  if (!Stripped)
    return SVFGConstraintBucket::BaseSourceKind::Unknown;
  OutSource = Stripped;
  if (isa<GEPOperator>(Stripped))
    return SVFGConstraintBucket::BaseSourceKind::GEP;
  if (isa<AllocaInst>(Stripped))
    return SVFGConstraintBucket::BaseSourceKind::Alloca;
  if (isa<GlobalVariable>(Stripped))
    return SVFGConstraintBucket::BaseSourceKind::Global;
  if (isa<Argument>(Stripped))
    return SVFGConstraintBucket::BaseSourceKind::Argument;
  if (const auto *CB = dyn_cast<CallBase>(Stripped)) {
    CallValueSemantics Sem = classifyLibCallSemantics(CB);
    if (Sem == CallValueSemantics::Alloc)
      return SVFGConstraintBucket::BaseSourceKind::AllocCall;
    if (Sem == CallValueSemantics::Copy)
      return SVFGConstraintBucket::BaseSourceKind::CopyCall;
  }
  return SVFGConstraintBucket::BaseSourceKind::Other;
}

void buildStorePhiGroups(SVFGConstraintBucket &B) {
  unsigned NextGroupId = 1;
  for (const SVFGNode *Phi : B.MSSAPhis) {
    if (!Phi)
      continue;
    llvm::SmallVector<const StoreInst *, 8> Stores;
    for (auto It = Phi->InEdgeBegin(), End = Phi->InEdgeEnd(); It != End;
         ++It) {
      const SVFGEdge *E = *It;
      if (!E)
        continue;
      const SVFGNode *Src = E->getSrcNode();
      const auto *Stmt = dyn_cast_or_null<StmtSVFGNode>(Src);
      if (!Stmt)
        continue;
      const auto *I = dyn_cast_or_null<Instruction>(Stmt->getInst());
      const auto *S = dyn_cast_or_null<StoreInst>(I);
      if (!S)
        continue;
      if (!B.StoreInstSet.count(S))
        continue;
      Stores.push_back(S);
    }
    if (Stores.empty())
      continue;
    unsigned GroupId = NextGroupId++;
    for (const StoreInst *S : Stores) {
      SVFGConstraintBucket::StoreMeta &M = getStoreMeta(B, S);
      if (M.GroupId == 0)
        M.GroupId = GroupId;
    }
  }
}

bool shouldFollowGepBaseEdge(const GetElementPtrInst *GEP,
                             const SVFGNode *Src) {
  if (!GEP || !Src)
    return true;
  const Value *Base = GEP->getPointerOperand()->stripPointerCasts();
  const Value *SrcVal = getValueFromSVFGNode(Src);
  if (!SrcVal)
    return true;
  SrcVal = SrcVal->stripPointerCasts();
  return Base == SrcVal;
}

bool shouldTraverseInEdge(const SVFGNode *Cur, const SVFGEdge *E,
                          SeedKind Kind) {
  if (!Cur || !E)
    return false;
  if (E->isRetVFGEdge())
    return true;
  auto K = static_cast<VFGNode::VFGNodeK>(Cur->getNodeKind());
  if (K == VFGNode::Load) {
    const Instruction *I = getInstFromVFGNode(Cur);
    const auto *L = dyn_cast_or_null<LoadInst>(I);
    if (L && L->getType()->isIntegerTy())
      return E->isDirectVFGEdge() || E->isIndirectVFGEdge();
    return E->isIndirectVFGEdge();
  }
  if (isCrossProcMemNode(Cur))
    return E->isIndirectVFGEdge();
  if (isMemoryPhiNode(Cur))
    return E->isIndirectVFGEdge();
  if (K == VFGNode::Store)
    return E->isDirectVFGEdge();
  if (K == VFGNode::Gep)
    return E->isDirectVFGEdge();
  return E->isDirectVFGEdge();
}

bool collectAccessSeeds(const Instruction *I,
                        SmallVectorImpl<AccessSeed> &Out) {
  if (!I)
    return false;
  if (const auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
    Out.push_back({GEP->getPointerOperand(), SeedKind::Base});
    for (const Value *Idx : GEP->indices()) {
      if (!isa<ConstantInt>(Idx))
        Out.push_back({Idx, SeedKind::Index});
    }
    return !Out.empty();
  }

  const auto *CB = dyn_cast<CallBase>(I);
  if (!CB)
    return false;

  if (const auto *MI = dyn_cast<MemIntrinsic>(CB)) {
    if (const auto *MT = dyn_cast<MemTransferInst>(MI)) {
      Out.push_back({MT->getDest(), SeedKind::Base});
      Out.push_back({MT->getSource(), SeedKind::Base});
      Out.push_back({MT->getLength(), SeedKind::Len});
      return true;
    }
    if (const auto *MS = dyn_cast<MemSetInst>(MI)) {
      Out.push_back({MS->getDest(), SeedKind::Base});
      Out.push_back({MS->getLength(), SeedKind::Len});
      return true;
    }
  }

  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return false;
  llvm::SmallVector<unsigned, 4> PtrArgs;
  if (!isWhitelistedCallName(Callee->getName(), PtrArgs))
    return false;

  llvm::SmallVector<const Value *, 2> LenSeeds;
  if (Callee->getName() == "read" || Callee->getName() == "recv" ||
      Callee->getName() == "recvfrom") {
    if (CB->arg_size() > 2)
      LenSeeds.push_back(CB->getArgOperand(2));
  } else if (Callee->getName() == "fread") {
    if (CB->arg_size() > 2) {
      LenSeeds.push_back(CB->getArgOperand(1));
      LenSeeds.push_back(CB->getArgOperand(2));
    }
  } else if (Callee->getName() == "snprintf" ||
             Callee->getName() == "vsnprintf") {
    if (CB->arg_size() > 1)
      LenSeeds.push_back(CB->getArgOperand(1));
  } else if (Callee->getName() == "sprintf") {
    // sprintf has no length parameter.
  } else if (CB->arg_size() > 2) {
    LenSeeds.push_back(CB->getArgOperand(2));
  }

  for (unsigned ArgIdx : PtrArgs) {
    if (ArgIdx >= CB->arg_size())
      continue;
    Out.push_back({CB->getArgOperand(ArgIdx), SeedKind::Base});
  }
  for (const Value *LenSeed : LenSeeds)
    Out.push_back({LenSeed, SeedKind::Len});
  return !Out.empty();
}

void collectConstraintsBackwardFromNode(const SVFGNode *SeedNode,
                                        SeedKind Kind,
                                        const Value *BucketValue,
                                        AccessContext &Ctx,
                                        SVFGAccessConstraints *Owner,
                                        SVFGConstraintBucket &Out,
                                        InterprocState *Interproc) {
  if (!SeedNode)
    return;
  const Value *NormBucket = normalizeSeedValue(BucketValue, Kind);
  struct BackwardItem {
    const SVFGNode *Node = nullptr;
    bool TrackOps = false;
  };

  llvm::SmallVector<BackwardItem, 64> Worklist;
  llvm::SmallPtrSet<const SVFGNode *, 32> Visited;
  llvm::SmallPtrSet<const Function *, 4> WrapperSeen;
  const Instruction *ContainerAccess = Ctx.ContainerAccess;
  bool TrackSeedOps = (Kind != SeedKind::Base);
  Worklist.push_back({SeedNode, TrackSeedOps});
  Visited.insert(SeedNode);

  auto addLenSeed = [&](const Value *SizeVal) {
    if (!SizeVal)
      return;
    const Value *NormSize = normalizeSeedValue(SizeVal, SeedKind::Len);
    if (!NormSize)
      return;
    addLenSeedValue(Out, NormSize);
    if (isa<Constant>(NormSize)) {
      addConstSeed(Out, NormSize);
      return;
    }
    addForwardValue(Out, NormSize);
    const SVFGNode *SizeNode = nullptr;
    if (getDefSVFGNodeForValue(NormSize, Ctx.Pag, Ctx.Svfg, SizeNode) &&
        SizeNode && Visited.insert(SizeNode).second) {
      Worklist.push_back({SizeNode, true});
    }
  };

  while (!Worklist.empty()) {
    BackwardItem Item = Worklist.pop_back_val();
    const SVFGNode *N = Item.Node;
    bool TrackOps = Item.TrackOps;
    if (!isSVFGNodeInFunction(N, Ctx.Func))
      continue;
    if (isCrossProcMemNode(N)) {
      if (Interproc) {
        if (const auto *AOut = dyn_cast<ActualOUTSVFGNode>(N)) {
          const Instruction *CallInst =
              getCallInstFromCallSite(AOut->getCallSite());
          if (CallInst) {
            for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End;
                 ++It) {
              const SVFGEdge *E = *It;
              if (!E)
                continue;
              CallSiteID EdgeCSId = 0;
              bool EdgeHasCSId = getCallSiteIdFromEdge(E, EdgeCSId);
              if (Ctx.HasCSId && (!EdgeHasCSId || EdgeCSId != Ctx.CSId))
                continue;
              const SVFGNode *Src = E->getSrcNode();
              const auto *FOut = dyn_cast_or_null<FormalOUTSVFGNode>(Src);
              if (!FOut)
                continue;
              const ICFGNode *IC = FOut->getICFGNode();
              const SVFFunction *SF = IC ? IC->getFun() : nullptr;
              const Function *Callee = SF ? SF->getLLVMFun() : nullptr;
              CrossProcSeed Seed{CallInst, Callee, FOut, nullptr, Kind,
                                 CrossProcDir::Backward};
              Seed.Depth = Ctx.CrossProcDepth + 1;
              Seed.BucketValue = NormBucket;
              if (EdgeHasCSId) {
                Seed.HasCSId = true;
                Seed.CSId = EdgeCSId;
              }
              pushCrossProcSeed(*Interproc, Seed);
            }
          }
        }
      }
      if (!isa<FormalOUTSVFGNode>(N))
        continue;
    }

    if (Interproc) {
      if (const auto *FP = dyn_cast<FormalParmVFGNode>(N)) {
        for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End;
             ++It) {
          const SVFGEdge *E = *It;
          if (!E)
            continue;
          CallSiteID EdgeCSId = 0;
          bool EdgeHasCSId = getCallSiteIdFromEdge(E, EdgeCSId);
          if (Ctx.HasCSId && (!EdgeHasCSId || EdgeCSId != Ctx.CSId))
            continue;
          const SVFGNode *Src = E->getSrcNode();
          const auto *AP = dyn_cast_or_null<ActualParmVFGNode>(Src);
          if (!AP)
            continue;
          const Instruction *CallInst =
              getCallInstFromCallSite(AP->getCallSite());
          const Value *ActualVal = getValueFromPAGNode(AP->getParam());
          const Function *Caller = CallInst ? CallInst->getFunction() : nullptr;
          CrossProcSeed Seed{CallInst, Caller, nullptr, ActualVal, Kind,
                             CrossProcDir::Backward};
          Seed.Depth = Ctx.CrossProcDepth + 1;
          Seed.BucketValue = NormBucket;
          pushCrossProcSeed(*Interproc, Seed);
        }
      } else if (const auto *ARet = dyn_cast<ActualRetVFGNode>(N)) {
        const Instruction *CallInst =
            getCallInstFromCallSite(ARet->getCallSite());
        bool PushedRetSeed = false;
        if (CallInst) {
          if (Ctx.AccessInst && !isInRegion(CallInst, Ctx))
            goto after_actual_ret;
          for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End;
               ++It) {
            const SVFGEdge *E = *It;
            if (!E)
              continue;
            CallSiteID EdgeCSId = 0;
            bool EdgeHasCSId = getCallSiteIdFromEdge(E, EdgeCSId);
            const SVFGNode *Src = E->getSrcNode();
            const auto *FRet = dyn_cast_or_null<FormalRetVFGNode>(Src);
            if (!FRet)
              continue;
            const SVFFunction *SF = FRet->getFun();
            const Function *Callee = SF ? SF->getLLVMFun() : nullptr;
            CrossProcSeed Seed{CallInst, Callee, FRet, nullptr, Kind,
                               CrossProcDir::Backward};
            Seed.Depth = Ctx.CrossProcDepth + 1;
            Seed.BucketValue = NormBucket;
            if (EdgeHasCSId) {
              Seed.HasCSId = true;
              Seed.CSId = EdgeCSId;
            }
            if (pushCrossProcSeed(*Interproc, Seed))
              PushedRetSeed = true;
          }
          if (!PushedRetSeed) {
            const auto *CB = dyn_cast<CallBase>(CallInst);
            const Function *Callee = CB ? CB->getCalledFunction() : nullptr;
            if (Callee && Ctx.Pag && Ctx.Svfg) {
              const SVFFunction *SF =
                  LLVMModuleSet::getLLVMModuleSet()->getSVFFunction(Callee);
              if (SF) {
                NodeID RetId = Ctx.Pag->getReturnNode(SF);
                const PAGNode *RetPN = Ctx.Pag->getPAGNode(RetId);
                if (RetPN && Ctx.Svfg->hasVFGNodes(SF)) {
                  const FormalRetVFGNode *FRet = nullptr;
                  for (const VFGNode *VN : Ctx.Svfg->getVFGNodes(SF)) {
                    const auto *FR = dyn_cast<FormalRetVFGNode>(VN);
                    if (!FR)
                      continue;
                    if (FR->getRet() != RetPN)
                      continue;
                    FRet = FR;
                    break;
                  }
                  if (FRet) {
                    CrossProcSeed Seed{CallInst, Callee, FRet, nullptr, Kind,
                                       CrossProcDir::Backward};
                    Seed.Depth = Ctx.CrossProcDepth + 1;
                    Seed.BucketValue = NormBucket;
                    pushCrossProcSeed(*Interproc, Seed);
                  }
                }
              }
            }
          }
        }
      }
    after_actual_ret:;
    }

    if (isMemoryPhiNode(N)) {
      addMSSAPhi(Out, N);
      addForwardNode(Out, N);
    }

    if (Kind == SeedKind::Base) {
      if (const auto *FRet = dyn_cast<FormalRetVFGNode>(N)) {
        const SVFFunction *SF = FRet->getFun();
        const Function *F = SF ? SF->getLLVMFun() : nullptr;
        if (F && WrapperSeen.insert(F).second) {
          llvm::SmallVector<const Value *, 4> SizeSeeds;
          if (collectAllocLenSeedsFromWrapperReturn(F, SizeSeeds)) {
            for (const Value *SizeVal : SizeSeeds)
              addLenSeed(SizeVal);
          }
        }
      }
      if (const auto *AR = dyn_cast<ActualRetVFGNode>(N)) {
        const CallBlockNode *CBN = AR->getCallSite();
        const Instruction *CS = CBN ? CBN->getCallSite() : nullptr;
        if (const auto *CB = dyn_cast_or_null<CallBase>(CS)) {
          llvm::SmallVector<const Value *, 2> SizeSeeds;
          if (collectAllocLenSeedsFromCall(CB, SizeSeeds)) {
            for (const Value *SizeVal : SizeSeeds)
              addLenSeed(SizeVal);
          }
        }
      }
    }

    if (TrackOps) {
      if (const Instruction *OpI = getInstFromVFGNode(N)) {
        if (isInRegion(OpI, Ctx) &&
            (isArithOrCastInst(OpI) || isConstraintOrCalcInst(OpI))) {
          Out.ConstraintInsts.insert(OpI);
          recordConstraintDeps(OpI, Kind, NormBucket, Ctx, Owner, Out,
                               Interproc);
        }
      }
    }

    if (const auto *Stmt = dyn_cast<StmtSVFGNode>(N)) {
      const Instruction *I = dyn_cast<Instruction>(Stmt->getInst());
      if (I && !isInRegion(I, Ctx))
        goto traverse_edges;
      if (N->getNodeKind() == VFGNode::Addr && Kind == SeedKind::Base) {
        if (const auto *AI = dyn_cast_or_null<AllocaInst>(I)) {
          if (!isAllocaMemoryObject(AI))
            goto skip_alloca_len;
          Optional<TypeSize> SizeBits = AI->getAllocationSizeInBits(Ctx.DL);
          if (SizeBits && !SizeBits->isScalable()) {
            uint64_t Size = SizeBits->getFixedSize() / 8;
            ConstantInt *C =
                ConstantInt::get(Type::getInt64Ty(AI->getContext()), Size);
            addConstSeed(Out, C);
          }
          if (AI->isArrayAllocation()) {
            const Value *SizeVal = AI->getArraySize();
            if (SizeVal) {
              if (isa<ConstantInt>(SizeVal)) {
                addConstSeed(Out, SizeVal);
              } else {
                addForwardValue(Out, SizeVal);
                const Value *NormSize =
                    normalizeSeedValue(SizeVal, SeedKind::Len);
                const SVFGNode *SizeNode = nullptr;
                if (NormSize &&
                    getDefSVFGNodeForValue(NormSize, Ctx.Pag, Ctx.Svfg,
                                           SizeNode) &&
                    SizeNode && Visited.insert(SizeNode).second) {
                  Worklist.push_back({SizeNode, true});
                }
              }
            }
            uint64_t ElemSize = Ctx.DL.getTypeAllocSize(AI->getAllocatedType());
            ConstantInt *ElemC =
                ConstantInt::get(Type::getInt64Ty(AI->getContext()), ElemSize);
            addConstSeed(Out, ElemC);
          }
        }
      }
    skip_alloca_len:
      if (const auto *Store = dyn_cast_or_null<StoreInst>(I)) {
        if (Kind == SeedKind::Base && ContainerAccess) {
          if (!isStoreToContainerElement(Store, ContainerAccess))
            continue;
        }
        addStoreInst(Out, Store);
        addForwardNode(Out, N);
        const Value *RawVal = Store->getValueOperand();
        SVFGConstraintBucket::StoreMeta &Meta = getStoreMeta(Out, Store);
        if (Meta.Timing ==
            SVFGConstraintBucket::StoreTiming::Unknown) {
          Meta.Timing = classifyStoreTiming(Store, Ctx);
        }
        if (Meta.SourceKind ==
            SVFGConstraintBucket::StoreSourceKind::Unknown) {
          const Value *SourceVal = nullptr;
          SVFGConstraintBucket::StoreSourceKind SrcKind =
              classifyStoreValueSource(RawVal, SourceVal);
          if (SrcKind != SVFGConstraintBucket::StoreSourceKind::Unknown) {
            Meta.SourceKind = SrcKind;
            Meta.SourceValue = SourceVal;
          }
        }
        bool SkipValueFlow =
            Meta.SourceKind ==
            SVFGConstraintBucket::StoreSourceKind::IntFromCallValue;
        const Value *Val = RawVal;
        Val = normalizeSeedValue(Val, Kind);
        if (Kind == SeedKind::Base && Val) {
          const Value *BaseSource = nullptr;
          auto BKind = classifyBaseSourceValue(Val, BaseSource);
          if (BKind != SVFGConstraintBucket::BaseSourceKind::Unknown)
            addBaseSource(Out, BaseSource, BKind, Store);
          if (BKind == SVFGConstraintBucket::BaseSourceKind::GEP) {
            if (!Out.BaseSourceGEP)
              Out.BaseSourceGEP = BaseSource;
            SkipValueFlow = true;
          }
        }
        if (Val && !SkipValueFlow) {
          if (isa<Constant>(Val)) {
            if (Kind != SeedKind::Base)
              addValueConstSeed(Out, Val);
          } else {
            addForwardValue(Out, Val);
            if (Kind == SeedKind::Base && Val->getType()->isPointerTy()) {
              const Value *Stripped = Val->stripPointerCasts();
              if (const auto *CB = dyn_cast<CallBase>(Stripped)) {
                llvm::SmallVector<const Value *, 2> SizeSeeds;
                if (collectAllocLenSeedsFromCall(CB, SizeSeeds)) {
                  for (const Value *SizeVal : SizeSeeds)
                    addLenSeed(SizeVal);
                }
              }
            }
            const SVFGNode *ValNode = nullptr;
            if (getDefSVFGNodeForValue(Val, Ctx.Pag, Ctx.Svfg, ValNode) &&
                ValNode && Visited.insert(ValNode).second) {
              Worklist.push_back({ValNode, true});
            }
          }
        }
      } else if (const auto *Load = dyn_cast_or_null<LoadInst>(I)) {
        if (Load->getType()->isIntegerTy())
          addForwardValue(Out, Load);
      }
    }

  traverse_edges:
    if (const auto *Stmt = dyn_cast<StmtSVFGNode>(N)) {
      if (const auto *GEP = dyn_cast_or_null<GetElementPtrInst>(Stmt->getInst())) {
        for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End; ++It) {
          const SVFGEdge *E = *It;
          if (!E)
            continue;
          if (!shouldTraverseInEdge(N, E, Kind))
            continue;
          const SVFGNode *Src = E->getSrcNode();
          if (Kind == SeedKind::Base && !shouldFollowGepBaseEdge(GEP, Src))
            continue;
          if (Src && Visited.insert(Src).second)
            Worklist.push_back({Src, TrackOps});
        }
        continue;
      }
    }

    for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End; ++It) {
      const SVFGEdge *E = *It;
      if (!E)
        continue;
      if (!shouldTraverseInEdge(N, E, Kind))
        continue;
      const SVFGNode *Src = E->getSrcNode();
      if (Src && Visited.insert(Src).second)
        Worklist.push_back({Src, TrackOps});
    }
    if (Visited.size() > 4096)
      break;
  }
}

void collectConstraintsBackward(const Value *Seed, SeedKind Kind,
                                const Value *BucketValue, AccessContext &Ctx,
                                SVFGAccessConstraints *Owner,
                                SVFGConstraintBucket &Out,
                                InterprocState *Interproc) {
  const Value *Start = normalizeSeedValue(Seed, Kind);
  const Value *NormBucket = normalizeSeedValue(BucketValue, Kind);
  if (!NormBucket)
    NormBucket = Start;
  if (!Start)
    return;
  if (isa<Constant>(Start)) {
    if (Kind == SeedKind::Len)
      addConstSeed(Out, Start);
    else if (Kind != SeedKind::Base)
      addParamConstSeed(Out, Start);
    return;
  }

  const SVFGNode *SeedNode = nullptr;
  if (!getDefSVFGNodeForValue(Start, Ctx.Pag, Ctx.Svfg, SeedNode) || !SeedNode)
    return;
  collectConstraintsBackwardFromNode(SeedNode, Kind, NormBucket, Ctx, Owner,
                                     Out, Interproc);
}

void collectConstraintsForwardFromNode(const SVFGNode *Start, AccessContext &Ctx,
                                       SVFGAccessConstraints *Owner,
                                       SVFGConstraintBucket &Out,
                                       SeedKind Kind,
                                       const Value *BucketValue,
                                       InterprocState *Interproc) {
  if (!Start)
    return;
  const Value *NormBucket = normalizeSeedValue(BucketValue, Kind);
  llvm::SmallVector<const SVFGNode *, 64> Worklist;
  llvm::SmallPtrSet<const SVFGNode *, 32> Visited;
  Worklist.push_back(Start);
  Visited.insert(Start);

  while (!Worklist.empty()) {
    const SVFGNode *N = Worklist.pop_back_val();
    if (!isSVFGNodeInFunction(N, Ctx.Func))
      continue;
    if (isCrossProcMemNode(N))
      continue;

    if (Interproc) {
      if (const auto *FRet = dyn_cast<FormalRetVFGNode>(N)) {
        // TODO: cache FormalRet constraints for reuse.
        for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End;
             ++It) {
          const SVFGEdge *E = *It;
          if (!E)
            continue;
          CallSiteID EdgeCSId = 0;
          bool EdgeHasCSId = getCallSiteIdFromEdge(E, EdgeCSId);
          if (Ctx.HasCSId && (!EdgeHasCSId || EdgeCSId != Ctx.CSId))
            continue;
          const SVFGNode *Dst = E->getDstNode();
          const auto *ARet = dyn_cast_or_null<ActualRetVFGNode>(Dst);
          if (!ARet)
            continue;
          const Instruction *CallInst =
              getCallInstFromCallSite(ARet->getCallSite());
          const Value *RetVal = getValueFromPAGNode(ARet->getRev());
          const Function *Caller = CallInst ? CallInst->getFunction() : nullptr;
          CrossProcSeed Seed{CallInst, Caller, nullptr, RetVal, Kind,
                             CrossProcDir::Forward};
          Seed.Depth = Ctx.CrossProcDepth + 1;
          Seed.BucketValue = NormBucket;
          pushCrossProcSeed(*Interproc, Seed);
        }
      } else if (const auto *AP = dyn_cast<ActualParmVFGNode>(N)) {
        const Instruction *CallInst =
            getCallInstFromCallSite(AP->getCallSite());
        if (CallInst && Ctx.AccessInst && !isInRegion(CallInst, Ctx))
          goto after_actual_param_forward;
        for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End;
             ++It) {
          const SVFGEdge *E = *It;
          if (!E)
            continue;
          CallSiteID EdgeCSId = 0;
          bool EdgeHasCSId = getCallSiteIdFromEdge(E, EdgeCSId);
          const SVFGNode *Dst = E->getDstNode();
          const auto *FP = dyn_cast_or_null<FormalParmVFGNode>(Dst);
          if (!FP)
            continue;
          const SVFFunction *SF = FP->getFun();
          const Function *Callee = SF ? SF->getLLVMFun() : nullptr;
          const Value *ParamVal = getValueFromPAGNode(FP->getParam());
          CrossProcSeed Seed{CallInst, Callee, nullptr, ParamVal, Kind,
                             CrossProcDir::Forward};
          Seed.Depth = Ctx.CrossProcDepth + 1;
          Seed.BucketValue = NormBucket;
          if (EdgeHasCSId) {
            Seed.HasCSId = true;
            Seed.CSId = EdgeCSId;
          }
          pushCrossProcSeed(*Interproc, Seed);
        }
      }
    after_actual_param_forward:;
    }

    if (const Instruction *I = getInstFromVFGNode(N)) {
      if (isInRegion(I, Ctx) && isConstraintOrCalcInst(I)) {
        Out.ConstraintInsts.insert(I);
        recordConstraintDeps(I, Kind, NormBucket, Ctx, Owner, Out, Interproc);
      }
    }

    bool AllowIndirect = (N->getNodeKind() == VFGNode::Store) ||
                         isMemoryPhiNode(N);

    for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End; ++It) {
      const SVFGEdge *E = *It;
      if (!E)
        continue;
      if (E->isIndirectVFGEdge() && !AllowIndirect)
        continue;
      if (E->isDirectVFGEdge() || AllowIndirect) {
        const SVFGNode *Dst = E->getDstNode();
        if (Dst && Visited.insert(Dst).second)
          Worklist.push_back(Dst);
      }
    }
    if (Visited.size() > 4096)
      break;
  }
}

void collectConstraintsForwardFromValue(const Value *Start, AccessContext &Ctx,
                                        SVFGAccessConstraints *Owner,
                                        SVFGConstraintBucket &Out,
                                        SeedKind Kind,
                                        const Value *BucketValue,
                                        InterprocState *Interproc) {
  if (!Start)
    return;
  const Value *NormBucket = normalizeSeedValue(BucketValue, Kind);
  if (!NormBucket)
    NormBucket = normalizeSeedValue(Start, Kind);
  const Value *Seed = Start;
  if (isa<Constant>(Seed)) {
    if (Kind == SeedKind::Len)
      addConstSeed(Out, Seed);
    else if (Kind != SeedKind::Base)
      addParamConstSeed(Out, Seed);
    return;
  }
  const SVFGNode *SeedNode = nullptr;
  if (!getDefSVFGNodeForValue(Seed, Ctx.Pag, Ctx.Svfg, SeedNode) || !SeedNode)
    return;

  llvm::SmallVector<const SVFGNode *, 64> Worklist;
  llvm::SmallPtrSet<const SVFGNode *, 32> Visited;
  Worklist.push_back(SeedNode);
  Visited.insert(SeedNode);

  while (!Worklist.empty()) {
    const SVFGNode *N = Worklist.pop_back_val();
    if (!isSVFGNodeInFunction(N, Ctx.Func))
      continue;
    if (isCrossProcMemNode(N))
      continue;

    if (Interproc) {
      if (const auto *FRet = dyn_cast<FormalRetVFGNode>(N)) {
        // TODO: cache FormalRet constraints for reuse.
        for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End;
             ++It) {
          const SVFGEdge *E = *It;
          if (!E)
            continue;
          const SVFGNode *Dst = E->getDstNode();
          const auto *ARet = dyn_cast_or_null<ActualRetVFGNode>(Dst);
          if (!ARet)
            continue;
          const Instruction *CallInst =
              getCallInstFromCallSite(ARet->getCallSite());
          const Value *RetVal = getValueFromPAGNode(ARet->getRev());
          const Function *Caller = CallInst ? CallInst->getFunction() : nullptr;
          CrossProcSeed Seed{CallInst, Caller, nullptr, RetVal, Kind,
                             CrossProcDir::Forward};
          Seed.Depth = Ctx.CrossProcDepth + 1;
          Seed.BucketValue = NormBucket;
          pushCrossProcSeed(*Interproc, Seed);
        }
      } else if (const auto *AP = dyn_cast<ActualParmVFGNode>(N)) {
        const Instruction *CallInst =
            getCallInstFromCallSite(AP->getCallSite());
        if (CallInst && Ctx.AccessInst && !isInRegion(CallInst, Ctx))
          goto after_actual_param_value;
        for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End;
             ++It) {
          const SVFGEdge *E = *It;
          if (!E)
            continue;
          const SVFGNode *Dst = E->getDstNode();
          const auto *FP = dyn_cast_or_null<FormalParmVFGNode>(Dst);
          if (!FP)
            continue;
          const SVFFunction *SF = FP->getFun();
          const Function *Callee = SF ? SF->getLLVMFun() : nullptr;
          const Value *ParamVal = getValueFromPAGNode(FP->getParam());
          CrossProcSeed Seed{CallInst, Callee, nullptr, ParamVal, Kind,
                             CrossProcDir::Forward};
          Seed.Depth = Ctx.CrossProcDepth + 1;
          Seed.BucketValue = NormBucket;
          pushCrossProcSeed(*Interproc, Seed);
        }
      }
    after_actual_param_value:;
    }

    if (const Instruction *I = getInstFromVFGNode(N)) {
      if (isInRegion(I, Ctx) && isConstraintOrCalcInst(I)) {
        Out.ConstraintInsts.insert(I);
        recordConstraintDeps(I, Kind, NormBucket, Ctx, Owner, Out, Interproc);
      }
    }

    for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End; ++It) {
      const SVFGEdge *E = *It;
      if (!E || !E->isDirectVFGEdge())
        continue;
      const SVFGNode *Dst = E->getDstNode();
      if (Dst && Visited.insert(Dst).second)
        Worklist.push_back(Dst);
    }
    if (Visited.size() > 4096)
      break;
  }
}

bool collectInterprocConstraints(InterprocAnalysisContext &IPCtx,
                                 InterprocState &State);

void finalizeStoreMeta(SVFGAccessConstraintsByCallsite &Cons) {
  auto ProcessBuckets = [](SVFGAccessConstraints &Buckets) {
    for (auto &It : Buckets.Buckets) {
      if (!It.second)
        continue;
      buildStorePhiGroups(*It.second);
    }
  };
  ProcessBuckets(Cons.Local);
  for (auto &It : Cons.PerCallsite)
    ProcessBuckets(It.second);
}

bool collectSVFGConstraintsFromAccess(const Instruction *AccessInst,
                                      AccessContext &Ctx,
                                      InterprocAnalysisContext &IPCtx,
                                      SVFGAccessConstraintsByCallsite &Out) {
  if (!AccessInst)
    return false;
  AccessAnalysisState *State = Ctx.AnalysisState;
  if (State) {
    auto It = State->AccessConsCache.find(AccessInst);
    if (It != State->AccessConsCache.end() &&
        State->AccessAnalyzed.count(AccessInst)) {
      Out = It->second;
      return true;
    }
    if (!State->AccessInProgress.insert(AccessInst).second)
      return false;
    State->DepVisited.clear();
  }
  llvm::SmallVector<AccessSeed, 8> Seeds;
  if (!collectAccessSeeds(AccessInst, Seeds)) {
    if (State)
      State->AccessInProgress.erase(AccessInst);
    return false;
  }

  if (State) {
    const Instruction *ContainerInst = nullptr;
    for (const AccessSeed &S : Seeds) {
      if (S.Kind != SeedKind::Base)
        continue;
      ContainerInst = findContainerAccessFromSeed(S.V);
      break;
    }
    if (ContainerInst && ContainerInst == AccessInst)
      ContainerInst = nullptr;
    if (ContainerInst &&
        ContainerInst->getFunction() != AccessInst->getFunction())
      ContainerInst = nullptr;
    if (ContainerInst)
      State->ContainerAccessMap[AccessInst] = ContainerInst;
    Ctx.ContainerAccess = ContainerInst;
    Out.ContainerAccess = ContainerInst;

    if (ContainerInst && !State->AccessAnalyzed.count(ContainerInst) &&
        !State->AccessInProgress.count(ContainerInst)) {
      if (Ctx.LI) {
        DenseSet<const BasicBlock *> ContainerRegion =
            buildAccessRegion(ContainerInst, *Ctx.LI);
        AccessContext ContainerCtx{Ctx.DL, Ctx.DT, Ctx.SE, ContainerInst,
                                   Ctx.Func, Ctx.Svfg, Ctx.Pag,
                                   &ContainerRegion, Ctx.LI};
        ContainerCtx.AnalysisState = State;
        ContainerCtx.IPCtx = Ctx.IPCtx;
        SVFGAccessConstraintsByCallsite ContainerCons;
        collectSVFGConstraintsFromAccess(ContainerInst, ContainerCtx, IPCtx,
                                         ContainerCons);
        State->AccessAnalyzed.insert(ContainerInst);
        State->AccessConsCache[ContainerInst] = ContainerCons;
      }
    }
  }

  InterprocState Interproc;
  Interproc.PerCallsite = &Out.PerCallsite;

  for (const AccessSeed &S : Seeds) {
    const Value *SeedV = canonicalizeSeedValue(S.V, S.Kind, Ctx, &Out.Local);
    SeedKey Key = makeSeedKey(SeedV, S.Kind);
    if (!Key.V)
      continue;
    SVFGConstraintBucket &B = getBucket(Out.Local, Key);
    const Value *V = Key.V;
    if (isa<Constant>(V)) {
      if (S.Kind == SeedKind::Len)
        addConstSeed(B, V);
      else if (S.Kind != SeedKind::Base)
        addParamConstSeed(B, V);
    } else {
      addForwardValue(B, V);
    }
    collectConstraintsBackward(V, S.Kind, V, Ctx, &Out.Local, B, &Interproc);
  }

  auto runForward = [&](const SeedKey &Key, SVFGConstraintBucket &B) {
    for (const SVFGNode *N : B.ForwardNodes)
      collectConstraintsForwardFromNode(N, Ctx, &Out.Local, B, Key.Kind, Key.V,
                                        &Interproc);
    for (const Value *V : B.ForwardValues)
      collectConstraintsForwardFromValue(V, Ctx, &Out.Local, B, Key.Kind,
                                         Key.V, &Interproc);
  };

  llvm::SmallVector<SeedKey, 32> ForwardKeys;
  llvm::DenseSet<SeedKey> SeenKeys;
  ForwardKeys.reserve(Out.Local.Buckets.size());
  for (const auto &It : Out.Local.Buckets) {
    if (!It.second)
      continue;
    if (SeenKeys.insert(It.first).second)
      ForwardKeys.push_back(It.first);
  }

  size_t ScanSize = Out.Local.Buckets.size();
  for (size_t Idx = 0; Idx < ForwardKeys.size(); ++Idx) {
    const SeedKey &Key = ForwardKeys[Idx];
    auto It = Out.Local.Buckets.find(Key);
    if (It == Out.Local.Buckets.end() || !It->second)
      continue;
    runForward(Key, *It->second);
    if (Out.Local.Buckets.size() == ScanSize)
      continue;
    ScanSize = Out.Local.Buckets.size();
    for (const auto &Entry : Out.Local.Buckets) {
      if (!Entry.second)
        continue;
      if (SeenKeys.insert(Entry.first).second)
        ForwardKeys.push_back(Entry.first);
    }
  }

  collectInterprocConstraints(IPCtx, Interproc);
  finalizeStoreMeta(Out);
  if (State) {
    State->AccessAnalyzed.insert(AccessInst);
    State->AccessConsCache[AccessInst] = Out;
    State->AccessInProgress.erase(AccessInst);
  }
  return true;
}

bool shouldDumpRule14Constraints() {
  static int Cached = -1;
  if (Cached != -1)
    return Cached == 1;
  const char *Env = std::getenv("DPP_RULE14_DUMP_CONSTRAINTS");
  if (Env && Env[0] != '\0' && Env[0] != '0') {
    Cached = 1;
  } else {
    Cached = 0;
  }
  return Cached == 1;
}

bool shouldDumpRule14MemStats() {
  static int Cached = -1;
  if (Cached != -1)
    return Cached == 1;
  const char *Env = std::getenv("DPP_RULE14_MEM_STATS");
  if (Env && Env[0] != '\0' && Env[0] != '0') {
    Cached = 1;
  } else {
    Cached = 0;
  }
  return Cached == 1;
}

struct Rule14MemStats {
  size_t Buckets = 0;
  size_t Stores = 0;
  size_t Constraints = 0;
  size_t ForwardNodes = 0;
  size_t ForwardValues = 0;
  size_t MSSAPhis = 0;
  size_t AliasLoads = 0;
  size_t BaseSources = 0;
  size_t LenSeeds = 0;
};

void accumulateMemStats(const SVFGAccessConstraints &C, Rule14MemStats &S) {
  S.Buckets += C.Buckets.size();
  for (const auto &It : C.Buckets) {
    if (!It.second)
      continue;
    const SVFGConstraintBucket &B = *It.second;
    S.Stores += B.StoreInsts.size();
    S.Constraints += B.ConstraintInsts.size();
    S.ForwardNodes += B.ForwardNodes.size();
    S.ForwardValues += B.ForwardValues.size();
    S.MSSAPhis += B.MSSAPhis.size();
    S.AliasLoads += B.AliasLoads.size();
    S.BaseSources += B.BaseSources.size();
    S.LenSeeds += B.LenSeeds.size();
  }
}

bool shouldEmitMemStats(const Rule14MemStats &S) {
  return S.Buckets > kRule14MemStatsBucketThreshold ||
         S.Constraints > kRule14MemStatsConstraintThreshold ||
         S.Stores > kRule14MemStatsStoreThreshold;
}

const char *domainToString(DomainKind D) {
  switch (D) {
  case DomainKind::Unknown:
    return "unknown";
  case DomainKind::Signed:
    return "signed";
  case DomainKind::Unsigned:
    return "unsigned";
  }
  return "unknown";
}

void dumpInst(raw_ostream &OS, const Instruction *I) {
  if (!I)
    return;
  const DebugLoc &DL = I->getDebugLoc();
  if (DL) {
    const DILocation *Loc = DL.get();
    if (Loc) {
      OS << "  (" << Loc->getFilename() << ":" << Loc->getLine() << ":"
         << Loc->getColumn() << ")";
    }
  }
  OS << " " << *I << "\n";
}

void dumpRangeInfo(raw_ostream &OS, StringRef Label, const RangeInfo &R) {
  OS << "  [" << Label << "]"
     << " has-lower=" << (R.HasLower ? "true" : "false")
     << " has-upper=" << (R.HasUpper ? "true" : "false")
     << " domain=" << domainToString(R.Domain)
     << " signed-evidence=" << (R.SignedEvidence ? "true" : "false")
     << " unsigned-evidence=" << (R.UnsignedEvidence ? "true" : "false")
     << " domain-conflict=" << (R.DomainConflict ? "true" : "false")
     << " overflow-risk=" << (R.OverflowRisk ? "true" : "false") << "\n";
  OS << "    range=";
  R.Range.print(OS);
  OS << "\n";
}

void dumpConstraintBucket(raw_ostream &OS, StringRef Label,
                          const SVFGConstraintBucket &B,
                          const SeedKey *Key = nullptr) {
  OS << " [" << Label << "]";
  if (Key && Key->V) {
    OS << " seed=";
    Key->V->print(OS);
  }
  OS << " constraints=" << B.ConstraintInsts.size()
     << " stores=" << B.StoreInsts.size()
     << " mssa=" << B.MSSAPhis.size()
     << " const=" << B.ConstSeeds.size()
     << " param-const=" << B.ParamConstSeeds.size() << "\n";
  if (!B.ConstSeeds.empty()) {
    OS << "  const:\n";
    for (const Value *V : B.ConstSeeds) {
      if (!V)
        continue;
      OS << "   ";
      V->print(OS);
      OS << "\n";
    }
  }
  if (!B.ParamConstSeeds.empty()) {
    OS << "  param-const:\n";
    for (const Value *V : B.ParamConstSeeds) {
      if (!V)
        continue;
      OS << "   ";
      V->print(OS);
      OS << "\n";
    }
  }
  if (!B.ValueConstSeeds.empty()) {
    OS << "  value-const:\n";
    for (const Value *V : B.ValueConstSeeds) {
      if (!V)
        continue;
      OS << "   ";
      V->print(OS);
      OS << "\n";
    }
  }
  if (!B.LenSeeds.empty()) {
    OS << "  len-seeds:\n";
    for (const Value *V : B.LenSeeds) {
      if (!V)
        continue;
      OS << "   ";
      V->print(OS);
      OS << "\n";
    }
  }
  if (!B.StoreInsts.empty()) {
    OS << "  store:\n";
    for (const Instruction *I : B.StoreInsts) {
      dumpInst(OS, I);
      const auto *S = dyn_cast<StoreInst>(I);
      if (!S)
        continue;
      auto It = B.StoreMetaMap.find(S);
      if (It == B.StoreMetaMap.end())
        continue;
      const SVFGConstraintBucket::StoreMeta &M = It->second;
      OS << "    store-meta: timing=" << storeTimingToString(M.Timing);
      if (M.GroupId != 0)
        OS << " group=" << M.GroupId;
      if (M.SourceKind !=
          SVFGConstraintBucket::StoreSourceKind::Unknown) {
        OS << " source=" << storeSourceKindToString(M.SourceKind);
        if (M.SourceValue) {
          OS << " src=";
          M.SourceValue->print(OS);
        }
      }
      OS << "\n";
    }
  }
  if (!B.BaseSources.empty()) {
    OS << "  base-sources:\n";
    for (const auto &Info : B.BaseSources) {
      if (!Info.Source)
        continue;
      OS << "   ";
      Info.Source->print(OS);
      OS << " kind=" << baseSourceKindToString(Info.Kind);
      if (Info.Store) {
        OS << " store=";
        Info.Store->print(OS);
      }
      OS << "\n";
    }
  }
  if (B.BaseSourceGEP) {
    OS << "  base-source-gep:\n";
    OS << "   ";
    B.BaseSourceGEP->print(OS);
    OS << "\n";
  }
  if (!B.AliasLoads.empty()) {
    OS << "  alias-loads:\n";
    for (const Instruction *I : B.AliasLoads)
      dumpInst(OS, I);
  }
  if (!B.MSSAPhis.empty()) {
    OS << "  mssa:\n";
    for (const SVFGNode *N : B.MSSAPhis) {
      if (!N)
        continue;
      OS << "   " << *N << "\n";
    }
  }
  if (!B.ConstraintInsts.empty()) {
    OS << "  constraint:\n";
    for (const Instruction *I : B.ConstraintInsts) {
      dumpInst(OS, I);
      auto It = B.ConstraintDeps.find(I);
      if (It == B.ConstraintDeps.end())
        continue;
      for (const SeedKey &Dep : It->second) {
        if (!Dep.V)
          continue;
        OS << "    dep (" << seedKindToString(Dep.Kind) << "): ";
        Dep.V->print(OS);
        OS << "\n";
      }
    }
  }
}

void dumpSVFGAccessConstraints(const DPPRule14GResult::AccessInfo &AI,
                               const SVFGAccessConstraintsByCallsite &Cons) {
  raw_ostream &OS = errs();
  OS << "[DPPRule14][SVFG] access=" << AI.Kind;
  if (AI.Inst)
    OS << " " << *AI.Inst;
  if (AI.Inst) {
    if (const Function *F = AI.Inst->getFunction())
      OS << " func=" << F->getName();
  }
  OS << "\n";
  if (Cons.ContainerAccess) {
    OS << " [container-access]\n";
    dumpInst(OS, Cons.ContainerAccess);
  }
  auto dumpBuckets = [&](const SVFGAccessConstraints &Buckets) {
    for (const auto &It : Buckets.Buckets) {
      if (!It.second)
        continue;
      dumpConstraintBucket(OS, seedKindToString(It.first.Kind), *It.second,
                           &It.first);
    }
  };
  dumpBuckets(Cons.Local);
  if (!Cons.PerCallsite.empty()) {
    OS << " [callsite-buckets] count=" << Cons.PerCallsite.size() << "\n";
    for (const auto &It : Cons.PerCallsite) {
      const Instruction *CallInst = It.first;
      OS << "  callsite:\n";
      dumpInst(OS, CallInst);
      dumpBuckets(It.second);
    }
  }
}

bool isNumericValue(const Value *V) {
  return V && V->getType()->isIntegerTy();
}

void addConstraintInsts(const SVFGConstraintBucket &B,
                        ConstraintCollector &CC) {
  for (const Instruction *I : B.ConstraintInsts)
    CC.Insts.insert(I);
}

void addEquivValue(const Value *V, ConstraintCollector &CC) {
  if (!V)
    return;
  CC.EquivVals.insert(stripIntCasts(V));
}

void addStoreConstraintsFromBucket(const SVFGConstraintBucket &B,
                                   ConstraintCollector &CC) {
  for (const Instruction *I : B.StoreInsts) {
    const auto *S = dyn_cast<StoreInst>(I);
    if (!S)
      continue;
    const Value *Val = S->getValueOperand();
    if (!isNumericValue(Val))
      continue;
    CC.StoreInsts.push_back(S);
    CC.StoreValues.push_back(Val);
  }
}

struct StoreGroup {
  unsigned GroupId = 0;
  bool IsPhiGroup = false;
  bool HasInLoop = false;
  llvm::SmallVector<const StoreInst *, 4> Stores;
};

const StoreInst *
pickLatestStore(const llvm::SmallVector<const StoreInst *, 4> &Stores,
                AccessContext &Ctx) {
  if (Stores.empty())
    return nullptr;
  if (Stores.size() == 1)
    return Stores.front();
  const BasicBlock *BB = Stores.front()->getParent();
  bool SameBB = true;
  for (const StoreInst *S : Stores) {
    if (S->getParent() != BB) {
      SameBB = false;
      break;
    }
  }
  if (SameBB) {
    const StoreInst *Latest = Stores.front();
    for (const StoreInst *S : Stores) {
      if (Latest->comesBefore(S))
        Latest = S;
    }
    return Latest;
  }
  llvm::SmallVector<const StoreInst *, 4> Maximal;
  for (const StoreInst *S : Stores) {
    bool DominatedByOther = false;
    for (const StoreInst *T : Stores) {
      if (S == T)
        continue;
      if (Ctx.DT.dominates(T, S)) {
        DominatedByOther = true;
        break;
      }
    }
    if (!DominatedByOther)
      Maximal.push_back(S);
  }
  if (Maximal.size() == 1)
    return Maximal.front();
  return nullptr;
}

void collectStoreGroups(const SVFGConstraintBucket &B,
                        const ConstraintCollector &CC, AccessContext &Ctx,
                        llvm::SmallVectorImpl<StoreGroup> &OutGroups) {
  DenseMap<unsigned, unsigned> GroupIndex;
  llvm::SmallVector<const StoreInst *, 8> LinearStores;
  bool LinearHasInLoop = false;
  for (const Instruction *I : CC.StoreInsts) {
    const auto *S = dyn_cast<StoreInst>(I);
    if (!S)
      continue;
    auto It = B.StoreMetaMap.find(S);
    SVFGConstraintBucket::StoreTiming Timing =
        SVFGConstraintBucket::StoreTiming::Unknown;
    unsigned GroupId = 0;
    if (It != B.StoreMetaMap.end()) {
      Timing = It->second.Timing;
      GroupId = It->second.GroupId;
    } else {
      Timing = isPreLoopStore(S, Ctx)
                   ? SVFGConstraintBucket::StoreTiming::PreAccess
                   : SVFGConstraintBucket::StoreTiming::Unknown;
    }
    if (GroupId == 0) {
      if (Timing == SVFGConstraintBucket::StoreTiming::PreAccess)
        LinearStores.push_back(S);
      else
        LinearHasInLoop = true;
      continue;
    }
    auto GI = GroupIndex.find(GroupId);
    if (GI == GroupIndex.end()) {
      unsigned Idx = OutGroups.size();
      GroupIndex.insert({GroupId, Idx});
      StoreGroup G;
      G.GroupId = GroupId;
      G.IsPhiGroup = true;
      OutGroups.push_back(G);
      GI = GroupIndex.find(GroupId);
    }
    if (Timing == SVFGConstraintBucket::StoreTiming::PreAccess)
      OutGroups[GI->second].Stores.push_back(S);
    else
      OutGroups[GI->second].HasInLoop = true;
  }
  if (!LinearStores.empty() || LinearHasInLoop) {
    StoreGroup G;
    G.GroupId = 0;
    G.IsPhiGroup = false;
    G.HasInLoop = LinearHasInLoop;
    G.Stores.append(LinearStores.begin(), LinearStores.end());
    OutGroups.push_back(G);
  }
}

RangeInfo buildRangeForCandidate(const Value *V,
                                 const SVFGConstraintBucket &B,
                                 AccessContext &Ctx,
                                 const SVFGAccessConstraints *LocalCons,
                                 const SVFGAccessConstraints *CallCons,
                                 const SVFGConstraintBucket *LocalB,
                                 const SVFGConstraintBucket *CallB,
                                 SmallPtrSetImpl<const Value *> *SeedStack) {
  llvm::SmallPtrSet<const Value *, 16> Stack;
  RangeInfo R = collectValueRangeInternal(V, Ctx, Stack);
  RangeInfo ParamR;
  if (buildRangeFromParamConstSeeds(B, ParamR)) {
    mergeRiskInsts(ParamR, R);
    mergeEvidenceMeta(ParamR, R);
    if (R.Domain != DomainKind::Unknown)
      mergeDomain(ParamR, R.Domain);
    R = ParamR;
  }
  ConstraintCollector CC;
  addConstraintInsts(B, CC);
  addEquivValue(V, CC);
  for (const Instruction *I : B.AliasLoads)
    addEquivValue(I, CC);
  addStoreConstraintsFromBucket(B, CC);
  RangeInfo CmpR = R;
  applyNonStoreConstraintsWithDeps(CmpR, CC, Ctx, Stack, V, SeedStack,
                                   LocalCons, CallCons, LocalB, CallB);

  llvm::SmallVector<StoreGroup, 8> Groups;
  collectStoreGroups(B, CC, Ctx, Groups);

  DenseMap<const StoreInst *, const Value *> StoreValueMap;
  for (size_t I = 0; I < CC.StoreInsts.size(); ++I) {
    const auto *S = dyn_cast<StoreInst>(CC.StoreInsts[I]);
    if (!S)
      continue;
    StoreValueMap[S] = CC.StoreValues[I];
  }

  llvm::SmallVector<RangeInfo, 8> AltRanges;
  for (const StoreGroup &G : Groups) {
    llvm::SmallVector<const StoreInst *, 4> Candidates = G.Stores;
    if (!G.IsPhiGroup) {
      if (const StoreInst *Latest = pickLatestStore(Candidates, Ctx)) {
        Candidates.clear();
        Candidates.push_back(Latest);
      }
    }
    if (G.HasInLoop) {
      if (Candidates.empty()) {
        AltRanges.push_back(CmpR);
        continue;
      }
      for (const StoreInst *S : Candidates) {
        const Value *Val = StoreValueMap.lookup(S);
        if (!Val) {
          AltRanges.push_back(CmpR);
          continue;
        }
        llvm::SmallPtrSet<const Value *, 16> StoreStack;
        RangeInfo SR = collectValueRangeInternal(Val, Ctx, StoreStack);
        normalizeDomain(SR);
        RangeInfo Cand = CmpR;
        if (SR.HasLower) {
          if (applyLowerBound(Cand.Range, SR.Range.getLower(), true))
            Cand.HasLower = true;
        }
        AltRanges.push_back(Cand);
      }
      continue;
    }
    for (const StoreInst *S : Candidates) {
      const Value *Val = StoreValueMap.lookup(S);
      if (!Val) {
        AltRanges.push_back(CmpR);
        continue;
      }
      auto It = B.StoreMetaMap.find(S);
      if (It != B.StoreMetaMap.end() &&
          It->second.SourceKind ==
              SVFGConstraintBucket::StoreSourceKind::IntFromCallValue) {
        AltRanges.push_back(CmpR);
        continue;
      }
      llvm::SmallPtrSet<const Value *, 16> StoreStack;
      RangeInfo SR = collectValueRangeInternal(Val, Ctx, StoreStack);
      normalizeDomain(SR);
      if (!SR.HasLower && !SR.HasUpper) {
        AltRanges.push_back(CmpR);
        continue;
      }
      RangeInfo Cand = SR;
      if (!intersectRanges(Cand, CmpR))
        continue;
      AltRanges.push_back(Cand);
    }
  }

  RangeInfo Out;
  if (!AltRanges.empty()) {
    buildAlternativesFromRanges(AltRanges, Out);
  } else {
    Out = CmpR;
  }
  if (Out.Range.isFullSet()) {
    Out.HasLower = false;
    Out.HasUpper = false;
  }
  return Out;
}

RangeInfo buildRangeForCandidate(const Value *V,
                                 const SVFGConstraintBucket &B,
                                 AccessContext &Ctx) {
  return buildRangeForCandidate(V, B, Ctx, nullptr, nullptr, nullptr, nullptr,
                                nullptr);
}

void buildAlternativesFromRanges(const llvm::SmallVector<RangeInfo, 8> &Ranges,
                                 RangeInfo &Out) {
  if (Ranges.empty())
    return;
  if (Ranges.size() == 1) {
    Out = Ranges.front();
    return;
  }
  Out = Ranges.front();
  Out.HasAlternatives = true;
  Out.Alternatives.clear();
  for (const RangeInfo &R : Ranges)
    Out.Alternatives.push_back(toAlt(R));
}

const SVFGConstraintBucket *getBucketPtr(const SVFGAccessConstraints *Cons,
                                         const SeedKey &Key) {
  if (!Cons)
    return nullptr;
  auto It = Cons->Buckets.find(Key);
  if (It == Cons->Buckets.end())
    return nullptr;
  return It->second.get();
}

bool buildRangeFromConstSeeds(const SVFGConstraintBucket &B, RangeInfo &Out) {
  unsigned Width = 0;
  APInt Min(1, 0);
  APInt Max(1, 0);
  bool Init = false;
  for (const Value *V : B.ConstSeeds) {
    const auto *CI = dyn_cast<ConstantInt>(V);
    if (!CI)
      continue;
    if (!Init) {
      Width = CI->getBitWidth();
      Min = CI->getValue();
      Max = CI->getValue();
      Init = true;
      continue;
    }
    if (CI->getBitWidth() > Width)
      Width = CI->getBitWidth();
  }
  if (!Init)
    return false;

  Min = Min.zextOrTrunc(Width);
  Max = Max.zextOrTrunc(Width);
  for (const Value *V : B.ConstSeeds) {
    const auto *CI = dyn_cast<ConstantInt>(V);
    if (!CI)
      continue;
    APInt Val = CI->getValue().zextOrTrunc(Width);
    if (Val.ult(Min))
      Min = Val;
    if (Max.ult(Val))
      Max = Val;
  }

  Out = RangeInfo(Width);
  Out.Range = ConstantRange(Min, Max + 1);
  Out.HasLower = true;
  Out.HasUpper = true;
  return true;
}

bool buildRangeFromParamConstSeeds(const SVFGConstraintBucket &B,
                                   RangeInfo &Out) {
  unsigned Width = 0;
  APInt Min(1, 0);
  APInt Max(1, 0);
  bool Init = false;
  for (const Value *V : B.ParamConstSeeds) {
    const auto *CI = dyn_cast<ConstantInt>(V);
    if (!CI)
      continue;
    if (!Init) {
      Width = CI->getBitWidth();
      Min = CI->getValue();
      Max = CI->getValue();
      Init = true;
      continue;
    }
    if (CI->getBitWidth() > Width)
      Width = CI->getBitWidth();
  }
  if (!Init)
    return false;

  Min = Min.zextOrTrunc(Width);
  Max = Max.zextOrTrunc(Width);
  for (const Value *V : B.ParamConstSeeds) {
    const auto *CI = dyn_cast<ConstantInt>(V);
    if (!CI)
      continue;
    APInt Val = CI->getValue().zextOrTrunc(Width);
    if (Val.ult(Min))
      Min = Val;
    if (Max.ult(Val))
      Max = Val;
  }

  Out = RangeInfo(Width);
  Out.Range = ConstantRange(Min, Max + 1);
  Out.HasLower = true;
  Out.HasUpper = true;
  return true;
}

bool buildRangeFromValueConstSeeds(const SVFGConstraintBucket &B,
                                   RangeInfo &Out) {
  unsigned Width = 0;
  APInt Min(1, 0);
  APInt Max(1, 0);
  bool Init = false;
  for (const Value *V : B.ValueConstSeeds) {
    const auto *CI = dyn_cast<ConstantInt>(V);
    if (!CI)
      continue;
    if (!Init) {
      Width = CI->getBitWidth();
      Min = CI->getValue();
      Max = CI->getValue();
      Init = true;
      continue;
    }
    if (CI->getBitWidth() > Width)
      Width = CI->getBitWidth();
  }
  if (!Init)
    return false;

  Min = Min.zextOrTrunc(Width);
  Max = Max.zextOrTrunc(Width);
  for (const Value *V : B.ValueConstSeeds) {
    const auto *CI = dyn_cast<ConstantInt>(V);
    if (!CI)
      continue;
    APInt Val = CI->getValue().zextOrTrunc(Width);
    if (Val.ult(Min))
      Min = Val;
    if (Max.ult(Val))
      Max = Val;
  }

  Out = RangeInfo(Width);
  Out.Range = ConstantRange(Min, Max + 1);
  Out.HasLower = true;
  Out.HasUpper = true;
  return true;
}

bool buildMulRangeFromConstSeeds(const SVFGConstraintBucket &B, RangeInfo &Out) {
  llvm::SmallVector<APInt, 4> Consts;
  unsigned Width = 0;
  for (const Value *V : B.ConstSeeds) {
    const auto *CI = dyn_cast<ConstantInt>(V);
    if (!CI)
      continue;
    if (CI->getBitWidth() > Width)
      Width = CI->getBitWidth();
    Consts.push_back(CI->getValue());
  }
  if (Consts.size() < 2)
    return false;

  APInt Min(Width, 0);
  APInt Max(Width, 0);
  bool Init = false;
  for (size_t I = 0; I < Consts.size(); ++I) {
    for (size_t J = I + 1; J < Consts.size(); ++J) {
      APInt A = Consts[I].zextOrTrunc(Width);
      APInt Bv = Consts[J].zextOrTrunc(Width);
      bool Overflow = false;
      APInt P = A.umul_ov(Bv, Overflow);
      if (Overflow)
        return false;
      if (!Init) {
        Min = P;
        Max = P;
        Init = true;
        continue;
      }
      if (P.ult(Min))
        Min = P;
      if (Max.ult(P))
        Max = P;
    }
  }
  if (!Init)
    return false;
  Out = RangeInfo(Width);
  Out.Range = ConstantRange(Min, Max + 1);
  Out.HasLower = true;
  Out.HasUpper = true;
  return true;
}

bool intersectRanges(RangeInfo &Base, const RangeInfo &Other) {
  if (!Other.HasLower && !Other.HasUpper)
    return true;
  unsigned Width =
      std::max(Base.Range.getBitWidth(), Other.Range.getBitWidth());
  ConstantRange A = Base.Range.zextOrTrunc(Width);
  ConstantRange B = Other.Range.zextOrTrunc(Width);
  ConstantRange R = A.intersectWith(B);
  if (R.isEmptySet())
    return false;
  Base.Range = R;
  Base.HasLower = Base.HasLower || Other.HasLower;
  Base.HasUpper = Base.HasUpper || Other.HasUpper;
  mergeRiskInsts(Base, Other);
  mergeEvidenceMeta(Base, Other);
  if (Other.Domain != DomainKind::Unknown)
    mergeDomain(Base, Other.Domain);
  return true;
}

bool buildRangeForSeedInScope(const SeedKey &Key, const Value *Root,
                              const SVFGAccessConstraints &LocalCons,
                              const SVFGAccessConstraints *CallCons,
                              AccessContext &Ctx, RangeInfo &Out,
                              SmallPtrSetImpl<const Value *> &Stack) {
  const SVFGConstraintBucket *LB = getBucketPtr(&LocalCons, Key);
  const SVFGConstraintBucket *CB = getBucketPtr(CallCons, Key);
  RangeInfo LocalR;
  RangeInfo CallR;
  bool HasLocal = false;
  bool HasCall = false;

  const Value *Seed = Root;
  if (Seed && !isNumericValue(Seed))
    Seed = nullptr;
  if (LB && Seed) {
    if (!Stack.insert(Seed).second)
      return false;
    LocalR = buildRangeForCandidate(Seed, *LB, Ctx, &LocalCons, CallCons, LB,
                                    CB, &Stack);
    Stack.erase(Seed);
    HasLocal = LocalR.HasLower || LocalR.HasUpper;
  } else if (LB) {
    HasLocal = buildRangeFromConstSeeds(*LB, LocalR);
    if (!HasLocal)
      HasLocal = buildRangeFromParamConstSeeds(*LB, LocalR);
  }

  if (CB) {
    HasCall = buildRangeFromConstSeeds(*CB, CallR);
    if (!HasCall)
      HasCall = buildRangeFromParamConstSeeds(*CB, CallR);
  }

  if (!HasLocal && !HasCall)
    return false;
  if (HasLocal && HasCall) {
    if (!intersectRanges(LocalR, CallR))
      return false;
    Out = LocalR;
    return true;
  }
  Out = HasLocal ? LocalR : CallR;
  return true;
}

bool hasConstSeeds(const SVFGAccessConstraints &Cons) {
  for (const auto &It : Cons.Buckets) {
    if (!It.second)
      continue;
    for (const Value *V : It.second->ConstSeeds) {
      if (isa<ConstantInt>(V))
        return true;
    }
    for (const Value *V : It.second->ParamConstSeeds) {
      if (isa<ConstantInt>(V))
        return true;
    }
    if (!It.second->LenSeeds.empty())
      return true;
  }
  return false;
}

bool collectCandidateRangesFromBucket(const SVFGConstraintBucket &B,
                                      AccessContext &Ctx, const Value *Root,
                                      llvm::SmallVector<RangeInfo, 8> &Out) {
  llvm::SmallPtrSet<const Value *, 16> Seen;
  auto AddCandidate = [&](const Value *V) {
    if (!V || !isNumericValue(V))
      return;
    if (!Seen.insert(V).second)
      return;
    Out.push_back(buildRangeForCandidate(V, B, Ctx));
  };

  AddCandidate(Root);
  for (const Value *V : B.ConstSeeds) {
    if (isa<ConstantInt>(V))
      AddCandidate(V);
  }
  for (const Value *V : B.ParamConstSeeds) {
    if (isa<ConstantInt>(V))
      AddCandidate(V);
  }
  return !Out.empty();
}

bool buildRangeFromBucket(const SVFGConstraintBucket &B, AccessContext &Ctx,
                          const Value *Root, RangeInfo &Out) {
  const Value *Seed = Root;
  if (Seed && !isNumericValue(Seed))
    Seed = nullptr;

  if (!Seed) {
    llvm::SmallVector<const Value *, 4> Seeds;
    for (const Value *V : B.ConstSeeds) {
      if (isa<ConstantInt>(V))
        Seeds.push_back(V);
    }
    for (const Value *V : B.ParamConstSeeds) {
      if (isa<ConstantInt>(V))
        Seeds.push_back(V);
    }
    for (const Value *V : B.ForwardValues) {
      if (isNumericValue(V))
        Seeds.push_back(V);
    }
    if (Seeds.empty())
      return false;

    if (Seeds.size() == 1) {
      const Value *Only = Seeds.front();
      if (const auto *CI = dyn_cast<ConstantInt>(Only)) {
        Out = getRangeFromConstant(CI);
        return true;
      }
      Out = buildRangeForCandidate(Only, B, Ctx);
      return Out.HasLower || Out.HasUpper;
    }

    if (Seeds.size() == 2) {
      RangeInfo A;
      RangeInfo Bv;
      if (const auto *CI = dyn_cast<ConstantInt>(Seeds[0]))
        A = getRangeFromConstant(CI);
      else
        A = buildRangeForCandidate(Seeds[0], B, Ctx);
      if (const auto *CI = dyn_cast<ConstantInt>(Seeds[1]))
        Bv = getRangeFromConstant(CI);
      else
        Bv = buildRangeForCandidate(Seeds[1], B, Ctx);
      if ((!A.HasLower && !A.HasUpper) || (!Bv.HasLower && !Bv.HasUpper))
        return false;
      unsigned Width =
          std::max(A.Range.getBitWidth(), Bv.Range.getBitWidth());
      ConstantRange AR = A.Range.zextOrTrunc(Width);
      ConstantRange BR = Bv.Range.zextOrTrunc(Width);
      ConstantRange PR = AR.multiply(BR);
      if (PR.isEmptySet())
        return false;
      Out = RangeInfo(Width);
      Out.Range = PR;
      Out.HasLower = A.HasLower && Bv.HasLower;
      Out.HasUpper = A.HasUpper && Bv.HasUpper;
      Out.DomainConflict = A.DomainConflict || Bv.DomainConflict;
      mergeRiskInsts(Out, A);
      mergeRiskInsts(Out, Bv);
      mergeEvidenceMeta(Out, A);
      mergeEvidenceMeta(Out, Bv);
      return true;
    }

    return false;
  }

  Out = buildRangeForCandidate(Seed, B, Ctx);
  return Out.HasLower || Out.HasUpper;
}

bool buildMulRangeFromBucket(const SVFGConstraintBucket &B, AccessContext &Ctx,
                             const Value *Root, RangeInfo &Out) {
  llvm::SmallVector<RangeInfo, 8> Ranges;
  if (!collectCandidateRangesFromBucket(B, Ctx, Root, Ranges))
    return false;
  if (Ranges.size() < 2)
    return false;

  llvm::SmallVector<RangeInfo, 8> Products;
  for (size_t I = 0; I < Ranges.size(); ++I) {
    for (size_t J = I + 1; J < Ranges.size(); ++J) {
      RangeInfo A = Ranges[I];
      RangeInfo Bv = Ranges[J];
      unsigned Width =
          std::max(A.Range.getBitWidth(), Bv.Range.getBitWidth());
      ConstantRange AR = A.Range.zextOrTrunc(Width);
      ConstantRange BR = Bv.Range.zextOrTrunc(Width);
      ConstantRange PR = AR.multiply(BR);
      if (PR.isEmptySet())
        continue;
      RangeInfo R(Width);
      R.Range = PR;
      R.HasLower = A.HasLower && Bv.HasLower;
      R.HasUpper = A.HasUpper && Bv.HasUpper;
      R.DomainConflict = A.DomainConflict || Bv.DomainConflict;
      mergeRiskInsts(R, A);
      mergeRiskInsts(R, Bv);
      mergeEvidenceMeta(R, A);
      mergeEvidenceMeta(R, Bv);
      Products.push_back(R);
    }
  }
  if (Products.empty())
    return false;
  buildAlternativesFromRanges(Products, Out);
  return true;
}

void mergeUnsignedDomain(RangeInfo &R) { mergeDomain(R, DomainKind::Unsigned); }

void mergeUnsignedDomainForRanges(llvm::SmallVector<RangeInfo, 8> &Ranges) {
  for (RangeInfo &R : Ranges)
    mergeUnsignedDomain(R);
}

void rebuildAlternatives(const llvm::SmallVector<RangeInfo, 8> &Ranges,
                         RangeInfo &Out) {
  buildAlternativesFromRanges(Ranges, Out);
}

struct AccessCheckPolicy {
  bool NeedOffset = true;
  bool NeedLen = true;
};

AccessCheckPolicy getAccessCheckPolicy(const DPPRule14GResult::AccessInfo &AI) {
  StringRef Kind(AI.Kind);
  if (Kind == "gep")
    return {true, false};
  if (Kind == "memset" || Kind == "memtransfer" || Kind == "read" ||
      Kind == "recv" || Kind == "recvfrom" || Kind == "fread" ||
      Kind == "snprintf" || Kind == "vsnprintf" || Kind == "sprintf") {
    return {false, true};
  }
  return {true, true};
}

bool shouldUseUnsignedIndex(const RangeInfo &R,
                            const DPPRule14GResult::AccessInfo &AI) {
  if (!AI.OffsetIsIndex)
    return false;
  if (R.Domain == DomainKind::Unsigned)
    return true;
  if (R.UnsignedEvidence && !R.SignedEvidence)
    return true;
  return false;
}

bool buildConstRangeFromU64(uint64_t Val, AccessContext &Ctx, RangeInfo &Out,
                            bool Unsigned) {
  unsigned Width = Ctx.DL.getPointerSizeInBits();
  Out = RangeInfo(Width);
  APInt Lower(Width, Val);
  APInt Upper = Lower + 1;
  Out.Range = ConstantRange(Lower, Upper);
  Out.HasLower = true;
  Out.HasUpper = true;
  if (Unsigned)
    mergeDomain(Out, DomainKind::Unsigned);
  return true;
}

bool buildRangeForBaseSource(const SVFGConstraintBucket::BaseSourceInfo &BS,
                             AccessContext &Ctx, RangeInfo &Out) {
  const Value *Src = BS.Source;
  if (!Src)
    return false;
  switch (BS.Kind) {
  case SVFGConstraintBucket::BaseSourceKind::GEP: {
    const auto *GEP = dyn_cast<GEPOperator>(Src);
    return GEP && getGepDerivedBaseSizeRange(GEP, Ctx, Out);
  }
  case SVFGConstraintBucket::BaseSourceKind::AllocCall: {
    const auto *CB = dyn_cast<CallBase>(Src);
    return CB && getAllocSizeRangeFromCall(CB, Ctx, Out);
  }
  case SVFGConstraintBucket::BaseSourceKind::Alloca:
  case SVFGConstraintBucket::BaseSourceKind::Global:
  case SVFGConstraintBucket::BaseSourceKind::Argument:
  case SVFGConstraintBucket::BaseSourceKind::Other:
    return getBaseSizeRange(Src, Ctx, Out);
  case SVFGConstraintBucket::BaseSourceKind::CopyCall:
  case SVFGConstraintBucket::BaseSourceKind::Unknown:
    break;
  }
  return false;
}

bool getBaseSizeRangeFromConstraints(
    const DPPRule14GResult::AccessInfo &AI, AccessContext &Ctx,
    const SVFGAccessConstraintsByCallsite &Cons, RangeInfo &Out) {
  llvm::SmallVector<RangeInfo, 8> Ranges;

  const Value *Seed = canonicalizeSeedValue(AI.Base, SeedKind::Base, Ctx,
                                            nullptr);
  SeedKey Key = makeSeedKey(Seed, SeedKind::Base);
  if (Key.V) {
    llvm::SmallPtrSet<const Value *, 16> SeenBaseSources;
    auto addBaseSourceRanges = [&](const SVFGConstraintBucket *B,
                                   AccessContext &UseCtx) {
      if (!B)
        return false;
      bool AddedBounded = false;
      for (const auto &BS : B->BaseSources) {
        const Value *KeyV = BS.Source ? stripAllCasts(BS.Source) : nullptr;
        if (!KeyV)
          continue;
        if (!SeenBaseSources.insert(KeyV).second)
          continue;
        RangeInfo SR;
        if (!buildRangeForBaseSource(BS, UseCtx, SR)) {
          if (shouldDumpRule14Constraints()) {
            raw_ostream &OS = errs();
            OS << "[DPPRule14][Range][BaseSrc] kind="
               << baseSourceKindToString(BS.Kind) << " src=";
            KeyV->print(OS);
            OS << " build=failed\n";
          }
          continue;
        }
        if (shouldDumpRule14Constraints()) {
          raw_ostream &OS = errs();
          OS << "[DPPRule14][Range][BaseSrc] kind="
             << baseSourceKindToString(BS.Kind) << " src=";
          if (KeyV)
            KeyV->print(OS);
          OS << " has-lower=" << (SR.HasLower ? "true" : "false")
             << " has-upper=" << (SR.HasUpper ? "true" : "false") << "\n";
        }
        Ranges.push_back(SR);
        AddedBounded = true;
      }
      return AddedBounded;
    };
    auto BuildForScope = [&](const SVFGAccessConstraints *CallCons,
                             const Instruction *CallInst) {
      const SVFGConstraintBucket *LB = getBucketPtr(&Cons.Local, Key);
      const SVFGConstraintBucket *CB = getBucketPtr(CallCons, Key);
      RangeInfo LocalR;
      RangeInfo CallR;
      bool HasLocal = false;
      bool HasCall = false;
      bool AddedAny = false;
      bool HasLBBase = LB && !LB->BaseSources.empty();
      bool HasCBBase = CB && !CB->BaseSources.empty();

      std::unique_ptr<AccessContext> CallCtxHolder;
      AccessContext *CallCtxPtr = nullptr;
      DenseSet<const BasicBlock *> CallRegion;
      if (CallCons && CallInst && Ctx.IPCtx) {
        Function &CF = *const_cast<Function *>(CallInst->getFunction());
        DominatorTree &CDT =
            Ctx.IPCtx->FAM.getResult<DominatorTreeAnalysis>(CF);
        LoopInfo &CLI = Ctx.IPCtx->FAM.getResult<LoopAnalysis>(CF);
        ScalarEvolution &CSE =
            Ctx.IPCtx->FAM.getResult<ScalarEvolutionAnalysis>(CF);
        const SVFFunction *CSF =
            LLVMModuleSet::getLLVMModuleSet()->getSVFFunction(&CF);
        const DenseSet<const BasicBlock *> *CallRegionPtr = nullptr;
        CallRegion = buildAccessRegion(CallInst, CLI);
        CallRegionPtr = &CallRegion;
        CallCtxHolder = std::unique_ptr<AccessContext>(new AccessContext{
            Ctx.IPCtx->DL, CDT, CSE, CallInst, CSF, Ctx.IPCtx->Svfg,
            Ctx.IPCtx->Pag, CallRegionPtr, &CLI});
        CallCtxHolder->HasCSId = Ctx.HasCSId;
        CallCtxHolder->CSId = Ctx.CSId;
        CallCtxHolder->AnalysisState = Ctx.AnalysisState;
        CallCtxHolder->ContainerAccess = Ctx.ContainerAccess;
        CallCtxHolder->CrossProcDepth = Ctx.CrossProcDepth;
        CallCtxHolder->IPCtx = Ctx.IPCtx;
        CallCtxPtr = CallCtxHolder.get();
      }

      if (HasLBBase)
        AddedAny |= addBaseSourceRanges(LB, Ctx);
      if (!AddedAny && HasCBBase) {
        AccessContext &UseCtx = CallCtxPtr ? *CallCtxPtr : Ctx;
        AddedAny |= addBaseSourceRanges(CB, UseCtx);
      }

      if (LB)
        HasLocal = buildRangeFromConstSeeds(*LB, LocalR);
      if (CB)
        HasCall = buildRangeFromConstSeeds(*CB, CallR);
      if (HasLocal && HasCall) {
        if (intersectRanges(LocalR, CallR)) {
          Ranges.push_back(LocalR);
          AddedAny = true;
        }
      } else if (HasLocal) {
        Ranges.push_back(LocalR);
        AddedAny = true;
      } else if (HasCall) {
        Ranges.push_back(CallR);
        AddedAny = true;
      }
      DenseMap<const Value *, RangeInfo> LocalLenRanges;
      DenseMap<const Value *, RangeInfo> CallLenRanges;
      auto AddLenRanges =
          [&](const SVFGConstraintBucket *B,
              DenseMap<const Value *, RangeInfo> &Map,
              AccessContext &UseCtx) {
            if (!B)
              return;
            for (const Value *V : B->LenSeeds) {
              if (!isNumericValue(V))
                continue;
              const Value *Seed =
                  canonicalizeSeedValue(V, SeedKind::Len, UseCtx, nullptr);
              if (!Seed)
                continue;
              llvm::SmallPtrSet<const Value *, 16> Stack;
              RangeInfo SR =
                  buildRangeForCandidate(Seed, *B, UseCtx, &Cons.Local, CallCons,
                                         LB, CB, &Stack);
              if (!SR.HasLower && !SR.HasUpper)
                continue;
              Map[Seed] = SR;
            }
          };
      AddLenRanges(LB, LocalLenRanges, Ctx);
      if (CB) {
        AccessContext &UseCtx = CallCtxPtr ? *CallCtxPtr : Ctx;
        AddLenRanges(CB, CallLenRanges, UseCtx);
      }
      for (auto &It : LocalLenRanges) {
        auto CIt = CallLenRanges.find(It.first);
        if (CIt != CallLenRanges.end()) {
          RangeInfo M = It.second;
          if (intersectRanges(M, CIt->second)) {
            Ranges.push_back(M);
            AddedAny = true;
          }
        } else {
          Ranges.push_back(It.second);
          AddedAny = true;
        }
      }
      for (auto &It : CallLenRanges) {
        if (LocalLenRanges.count(It.first))
          continue;
        Ranges.push_back(It.second);
        AddedAny = true;
      }
      return AddedAny;
    };

    bool Added = false;
    if (!Cons.PerCallsite.empty()) {
      for (const auto &It : Cons.PerCallsite) {
        const SVFGConstraintBucket *CB = getBucketPtr(&It.second, Key);
        if (!CB && !hasConstSeeds(It.second))
          continue;
        if (BuildForScope(&It.second, It.first))
          Added = true;
      }
    }
    if (!Added)
      BuildForScope(nullptr, nullptr);
  }

  {
    RangeInfo ObjR;
    if (getBaseSizeRange(AI.Base, Ctx, ObjR))
      Ranges.push_back(ObjR);
  }

  if (Ranges.empty())
    return false;
  mergeUnsignedDomainForRanges(Ranges);
  rebuildAlternatives(Ranges, Out);
  return true;
}

bool getOffsetRangeFromConstraints(
    const DPPRule14GResult::AccessInfo &AI, AccessContext &Ctx,
    const SVFGAccessConstraintsByCallsite &Cons, RangeInfo &Out) {
  if (!AI.HasOffset)
    return false;
  if (!AI.Offset) {
    unsigned Width = Ctx.DL.getPointerSizeInBits();
    Out = RangeInfo(Width);
    APInt Lower(Width, AI.OffsetConst, true);
    APInt Upper = Lower + 1;
    Out.Range = ConstantRange(Lower, Upper);
    Out.HasLower = true;
    Out.HasUpper = true;
    if (AI.OffsetIsIndex)
      mergeDomain(Out, DomainKind::Unsigned);
    return true;
  }

  const Value *Seed =
      canonicalizeSeedValue(AI.Offset, SeedKind::Index, Ctx, nullptr);
  SeedKey Key = makeSeedKey(Seed, SeedKind::Index);
  if (!Key.V)
    return false;

  llvm::SmallVector<RangeInfo, 8> Ranges;
  auto BuildForScope = [&](const SVFGAccessConstraints *CallCons) {
    llvm::SmallPtrSet<const Value *, 16> Stack;
    RangeInfo Tmp;
    if (!buildRangeForSeedInScope(Key, Seed, Cons.Local, CallCons, Ctx, Tmp,
                                  Stack))
      return;
    llvm::SmallVector<RangeInfo, 8> Alts;
    expandAlternatives(Tmp, Alts);
    for (RangeInfo &R : Alts) {
      if (AI.OffsetIsIndex) {
        if (!applyScaleAndOffsetForIndex(R, AI.OffsetScale, AI.OffsetConst))
          return;
      } else if (!applyScaleAndOffset(R, AI.OffsetScale, AI.OffsetConst)) {
        return;
      }
      bool NonNeg = R.HasLower && !R.Range.getLower().isNegative();
      if (AI.OffsetIsIndex && R.UnsignedEvidence && !R.SignedEvidence)
        mergeDomain(R, DomainKind::Unsigned);
      if (!AI.OffsetIsIndex) {
        const Instruction *Anchor = nullptr;
        if (isPointerInductionValue(AI.Base, Ctx, Anchor))
          addRiskInst(R, Anchor ? Anchor : AI.Inst);
      }
      if (AI.OffsetIsIndex && R.SignedEvidence && R.UnsignedEvidence &&
          !NonNeg) {
        if (const auto *OI = dyn_cast<Instruction>(AI.Offset))
          addRiskInst(R, OI);
      }
      Ranges.push_back(R);
    }
  };

  bool Added = false;
  if (!Cons.PerCallsite.empty()) {
    for (const auto &It : Cons.PerCallsite) {
      if (!hasConstSeeds(It.second))
        continue;
      BuildForScope(&It.second);
      Added = true;
    }
  }
  if (!Added)
    BuildForScope(nullptr);

  if (Ranges.empty())
    return false;
  rebuildAlternatives(Ranges, Out);
  return true;
}

bool getLenRangeFromConstraints(const DPPRule14GResult::AccessInfo &AI,
                                AccessContext &Ctx,
                                const SVFGAccessConstraintsByCallsite &Cons,
                                RangeInfo &Out) {
  if (AI.LenIsConst) {
    unsigned Width = Ctx.DL.getPointerSizeInBits();
    Out = RangeInfo(Width);
    Out.Range = ConstantRange(APInt(Width, AI.LenConst),
                              APInt(Width, AI.LenConst + 1));
    Out.HasLower = true;
    Out.HasUpper = true;
    if (AI.LenIsSizeT)
      mergeDomain(Out, DomainKind::Unsigned);
    return true;
  }
  if (!AI.Len)
    return false;

  bool UseMultiply = (AI.Kind == "fread");
  const Value *Seed = canonicalizeSeedValue(AI.Len, SeedKind::Len, Ctx, nullptr);
  SeedKey Key = makeSeedKey(Seed, SeedKind::Len);
  if (!Key.V)
    return false;

  llvm::SmallVector<RangeInfo, 8> Ranges;
  auto BuildForScope = [&](const SVFGAccessConstraints *CallCons) {
    RangeInfo Tmp;
    bool HasLocal = false;
    bool HasCall = false;
    RangeInfo LocalR;
    RangeInfo CallR;
    const SVFGConstraintBucket *LB = getBucketPtr(&Cons.Local, Key);
    const SVFGConstraintBucket *CB = getBucketPtr(CallCons, Key);

    if (UseMultiply) {
      if (LB)
        HasLocal = buildMulRangeFromConstSeeds(*LB, LocalR);
      if (CB)
        HasCall = buildMulRangeFromConstSeeds(*CB, CallR);
    } else {
      llvm::SmallPtrSet<const Value *, 16> Stack;
      if (buildRangeForSeedInScope(Key, Seed, Cons.Local, CallCons, Ctx, LocalR,
                                   Stack))
        HasLocal = true;
      if (CB)
        HasCall = buildRangeFromConstSeeds(*CB, CallR);
    }

    if (!HasLocal && !HasCall)
      return;
    if (HasLocal && HasCall) {
      if (!intersectRanges(LocalR, CallR))
        return;
      Tmp = LocalR;
    } else {
      Tmp = HasLocal ? LocalR : CallR;
    }

    llvm::SmallVector<RangeInfo, 8> Alts;
    expandAlternatives(Tmp, Alts);
    for (RangeInfo &R : Alts) {
      if (AI.LenIsSizeT)
        mergeDomain(R, DomainKind::Unsigned);
      if (AI.LenIsSizeT && R.SignedEvidence && R.UnsignedEvidence &&
          (!R.HasLower || R.Range.getLower().isNegative())) {
        if (const auto *LI = dyn_cast<Instruction>(AI.Len))
          addRiskInst(R, LI);
      }
      Ranges.push_back(R);
    }
  };

  bool Added = false;
  if (!Cons.PerCallsite.empty()) {
    for (const auto &It : Cons.PerCallsite) {
      if (!hasConstSeeds(It.second))
        continue;
      BuildForScope(&It.second);
      Added = true;
    }
  }
  if (!Added)
    BuildForScope(nullptr);

  if (Ranges.empty())
    return false;
  rebuildAlternatives(Ranges, Out);
  return true;
}

bool isAccessSafeByConstraints(
    const DPPRule14GResult::AccessInfo &AI, AccessContext &Ctx,
    const SVFGAccessConstraintsByCallsite &Cons, bool &HasRanges,
    SmallVectorImpl<const Instruction *> *RiskInsts) {
  AccessCheckPolicy Policy = getAccessCheckPolicy(AI);
  RangeInfo SizeR;
  RangeInfo OffR;
  RangeInfo LenR;
  if (!getBaseSizeRangeFromConstraints(AI, Ctx, Cons, SizeR) ||
      (Policy.NeedOffset &&
       !getOffsetRangeFromConstraints(AI, Ctx, Cons, OffR))) {
    HasRanges = false;
    return false;
  }
  if (!Policy.NeedOffset)
    buildConstRangeFromU64(0, Ctx, OffR, true);
  if (Policy.NeedLen) {
    if (!getLenRangeFromConstraints(AI, Ctx, Cons, LenR)) {
      HasRanges = false;
      return false;
    }
  } else {
    if (!AI.LenIsConst) {
      HasRanges = false;
      return false;
    }
    buildConstRangeFromU64(AI.LenConst, Ctx, LenR, true);
  }
  HasRanges = true;

  llvm::SmallVector<RangeInfo, 4> SizeAlts;
  llvm::SmallVector<RangeInfo, 4> OffAlts;
  llvm::SmallVector<RangeInfo, 4> LenAlts;
  expandAlternatives(SizeR, SizeAlts);
  expandAlternatives(OffR, OffAlts);
  expandAlternatives(LenR, LenAlts);

  // TODO: Path-consistency filter for MSSA alternatives (test2_nested_slice.c).
  for (auto &SR : SizeAlts)
    applyOverflowRules(SR, true, AI.Inst);
  for (auto &OR : OffAlts)
    applyOverflowRules(OR, shouldUseUnsignedIndex(OR, AI), AI.Inst);
  for (auto &LR : LenAlts)
    applyOverflowRules(LR, AI.LenIsSizeT, AI.Inst);

  for (const auto &SR : SizeAlts) {
    for (const auto &OR : OffAlts) {
      for (const auto &LR : LenAlts) {
        if (!isSafeByRangesWithPolicy(SR, OR, LR, Policy.NeedOffset,
                                      Policy.NeedLen)) {
          if (RiskInsts) {
            SmallPtrSet<const Instruction *, 16> Seen;
            collectRiskInsts(*RiskInsts, SR, Seen);
            collectRiskInsts(*RiskInsts, OR, Seen);
            collectRiskInsts(*RiskInsts, LR, Seen);
          }
          return false;
        }
      }
    }
  }
  return true;
}

void applyNonStoreConstraints(RangeInfo &R, const ConstraintCollector &CC,
                              AccessContext &Ctx,
                              SmallPtrSetImpl<const Value *> &Stack,
                              const Value *V) {
  applyNonStoreConstraintsWithDeps(R, CC, Ctx, Stack, V, nullptr, nullptr,
                                   nullptr, nullptr, nullptr);
}

void applyNonStoreConstraintsWithDeps(
    RangeInfo &R, const ConstraintCollector &CC, AccessContext &Ctx,
    SmallPtrSetImpl<const Value *> &Stack, const Value *V,
    SmallPtrSetImpl<const Value *> *SeedStack,
    const SVFGAccessConstraints *LocalCons,
    const SVFGAccessConstraints *CallCons,
    const SVFGConstraintBucket *LocalB, const SVFGConstraintBucket *CallB) {
  llvm::SmallPtrSet<const Instruction *, 32> Insts = CC.Insts;
  auto MatchesValue = [&](const Value *Op) {
    return CC.EquivVals.count(stripIntCasts(Op)) != 0;
  };
  auto ResolveDepRange = [&](const Instruction *I, const Value *BoundV,
                             RangeInfo &OutR) -> bool {
    if (!I || !BoundV || !LocalCons)
      return false;
    const Value *BoundNorm =
        canonicalizeSeedValue(BoundV, SeedKind::Index, Ctx, nullptr);
    const llvm::SmallVector<SeedKey, 2> *Deps = nullptr;
    if (LocalB) {
      auto It = LocalB->ConstraintDeps.find(I);
      if (It != LocalB->ConstraintDeps.end())
        Deps = &It->second;
    }
    if (!Deps && CallB) {
      auto It = CallB->ConstraintDeps.find(I);
      if (It != CallB->ConstraintDeps.end())
        Deps = &It->second;
    }
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Dep] inst=";
      I->print(OS);
      OS << " bound=";
      BoundV->print(OS);
      OS << "\n";
      if (Deps) {
        for (const SeedKey &Dep : *Deps) {
          OS << "  dep(" << seedKindToString(Dep.Kind) << "): ";
          if (Dep.V)
            Dep.V->print(OS);
          OS << "\n";
        }
      } else {
        OS << "  dep: none\n";
      }
    }
    if (!Deps)
      return false;
    auto BuildValueConstRangeForDep = [&](const SeedKey &Dep,
                                          RangeInfo &OutVC) -> bool {
      const SVFGConstraintBucket *LB = getBucketPtr(LocalCons, Dep);
      const SVFGConstraintBucket *CB = getBucketPtr(CallCons, Dep);
      RangeInfo LocalR;
      RangeInfo CallR;
      bool HasLocal = false;
      bool HasCall = false;
      if (LB)
        HasLocal = buildRangeFromValueConstSeeds(*LB, LocalR);
      if (CB)
        HasCall = buildRangeFromValueConstSeeds(*CB, CallR);
      if (!HasLocal && !HasCall)
        return false;
      if (HasLocal && HasCall) {
        if (!intersectRanges(LocalR, CallR))
          return false;
        OutVC = LocalR;
      } else {
        OutVC = HasLocal ? LocalR : CallR;
      }
      return true;
    };
    for (const SeedKey &Dep : *Deps) {
      const Value *NormBound =
          canonicalizeSeedValue(BoundNorm ? BoundNorm : BoundV, Dep.Kind, Ctx,
                                nullptr);
      bool Match = false;
      if (NormBound && NormBound == Dep.V) {
        Match = true;
      } else {
        const auto *BoundL =
            dyn_cast<LoadInst>(stripIntCasts(BoundNorm ? BoundNorm : BoundV));
        if (BoundL) {
          const SVFGConstraintBucket *DepLB = getBucketPtr(LocalCons, Dep);
          const SVFGConstraintBucket *DepCB = getBucketPtr(CallCons, Dep);
          bool HitLB = DepLB && DepLB->AliasLoadSet.count(BoundL);
          bool HitCB = DepCB && DepCB->AliasLoadSet.count(BoundL);
          if (shouldDumpRule14Constraints()) {
            raw_ostream &OS = errs();
            OS << "[DPPRule14][Range][DepAlias] bound=";
            BoundL->print(OS);
            OS << " dep=";
            if (Dep.V)
              Dep.V->print(OS);
            OS << " local-alias=" << (HitLB ? "true" : "false")
               << " call-alias=" << (HitCB ? "true" : "false") << "\n";
          }
          if (HitLB || HitCB) {
            Match = true;
          }
        } else if (shouldDumpRule14Constraints()) {
          raw_ostream &OS = errs();
          OS << "[DPPRule14][Range][DepAlias] bound-not-load ";
          if (BoundV)
            BoundV->print(OS);
          OS << "\n";
        }
      }
      if (!Match)
        continue;
      if (SeedStack && SeedStack->count(Dep.V))
        continue;
      SmallPtrSetImpl<const Value *> &UseStack =
          SeedStack ? *SeedStack : Stack;
      if (buildRangeForSeedInScope(Dep, Dep.V, *LocalCons, CallCons, Ctx, OutR,
                                   UseStack)) {
        RangeInfo VC;
        if (BuildValueConstRangeForDep(Dep, VC)) {
          RangeInfo M = OutR;
          if (!OutR.HasLower && !OutR.HasUpper) {
            OutR = VC;
          } else if (intersectRanges(M, VC)) {
            OutR = M;
          }
          if (shouldDumpRule14Constraints()) {
            raw_ostream &OS = errs();
            OS << "  dep-match value-const refine range=";
            OutR.Range.print(OS);
            OS << " has-lower=" << (OutR.HasLower ? "true" : "false")
               << " has-upper=" << (OutR.HasUpper ? "true" : "false") << "\n";
          }
        }
        if (shouldDumpRule14Constraints()) {
          raw_ostream &OS = errs();
          OS << "  dep-match ok range=";
          OutR.Range.print(OS);
          OS << " has-lower=" << (OutR.HasLower ? "true" : "false")
             << " has-upper=" << (OutR.HasUpper ? "true" : "false") << "\n";
        }
        if (OutR.HasLower || OutR.HasUpper)
          return true;
      }
      if (!BuildValueConstRangeForDep(Dep, OutR))
        continue;
      if (shouldDumpRule14Constraints()) {
        raw_ostream &OS = errs();
        OS << "  dep-match value-const range=";
        OutR.Range.print(OS);
        OS << " has-lower=" << (OutR.HasLower ? "true" : "false")
           << " has-upper=" << (OutR.HasUpper ? "true" : "false") << "\n";
      }
      return true;
    }
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "  dep-match failed\n";
    }
    return false;
  };

  for (const Instruction *I : Insts) {
    if (const auto *Cmp = dyn_cast<ICmpInst>(I)) {
      ICmpInst::Predicate Pred;
      if (!getCmpPredicateForAccess(Cmp, Ctx.AccessInst, Ctx.DT, Pred))
        continue;
      const Value *LHS = stripIntCasts(Cmp->getOperand(0));
      const Value *RHS = stripIntCasts(Cmp->getOperand(1));
      bool VarIsLHS = MatchesValue(LHS);
      bool VarIsRHS = MatchesValue(RHS);
      if (!VarIsLHS && !VarIsRHS)
        continue;

      if (isUnsignedPredicate(Pred))
        mergeDomain(R, DomainKind::Unsigned);
      if (isSignedPredicate(Pred)) {
        mergeDomain(R, DomainKind::Signed);
        R.SawSignedCmp = true;
        if (!R.SignedCmpInst)
          R.SignedCmpInst = Cmp;
      }

      const Value *BoundV = VarIsLHS ? Cmp->getOperand(1) : Cmp->getOperand(0);
      RangeInfo BoundR;
      if (!ResolveDepRange(I, BoundV, BoundR)) {
        BoundR = collectValueRangeInternal(BoundV, Ctx, Stack);
      }
      if (!BoundR.HasLower && !BoundR.HasUpper)
        continue;
      bool AppliedUpper = false;
      if (updateRangeFromCmp(R, Pred, BoundR.Range, VarIsLHS, AppliedUpper)) {
        if (AppliedUpper)
          R.HasUpper = true;
        else
          R.HasLower = true;
      }
    } else if (const auto *Sel = dyn_cast<SelectInst>(I)) {
      if (Sel != V)
        continue;
      if (!dominatesValue(Sel, Ctx.AccessInst, Ctx.DT))
        continue;
      const auto *Cmp = dyn_cast<ICmpInst>(Sel->getCondition());
      if (!Cmp)
        continue;
      ICmpInst::Predicate Pred = Cmp->getPredicate();
      const Value *LHS = Cmp->getOperand(0);
      const Value *RHS = Cmp->getOperand(1);
      const Value *T = Sel->getTrueValue();
      const Value *F = Sel->getFalseValue();
      if (T == LHS && isa<ConstantInt>(RHS) && F == RHS) {
        RangeInfo BoundR = getRangeFromConstant(cast<ConstantInt>(RHS));
        if (isUnsignedPredicate(Pred))
          mergeDomain(R, DomainKind::Unsigned);
        if (isSignedPredicate(Pred))
          mergeDomain(R, DomainKind::Signed);
        bool AppliedUpper = false;
        if (updateRangeFromCmp(R, Pred, BoundR.Range, true, AppliedUpper)) {
          if (AppliedUpper)
            R.HasUpper = true;
          else
            R.HasLower = true;
        }
      } else if (T == RHS && isa<ConstantInt>(LHS) && F == LHS) {
        RangeInfo BoundR = getRangeFromConstant(cast<ConstantInt>(LHS));
        if (isUnsignedPredicate(Pred))
          mergeDomain(R, DomainKind::Unsigned);
        if (isSignedPredicate(Pred))
          mergeDomain(R, DomainKind::Signed);
        bool AppliedUpper = false;
        if (updateRangeFromCmp(R, Pred, BoundR.Range, false, AppliedUpper)) {
          if (AppliedUpper)
            R.HasUpper = true;
          else
            R.HasLower = true;
        }
      }
    } else if (const auto *Phi = dyn_cast<PHINode>(I)) {
      if (Phi != V)
        continue;
      const SCEV *S = Ctx.SE.getSCEV(const_cast<PHINode *>(Phi));
      if (const auto *AR = dyn_cast<SCEVAddRecExpr>(S)) {
        if (!AR->isAffine())
          continue;
        const SCEV *Start = AR->getStart();
        const SCEV *Step = AR->getStepRecurrence(Ctx.SE);
        const auto *CStart = dyn_cast<SCEVConstant>(Start);
        const auto *CStep = dyn_cast<SCEVConstant>(Step);
        if (!CStart || !CStep)
          continue;
        APInt StartVal = CStart->getAPInt();
        APInt StepVal = CStep->getAPInt();
        if (StepVal.isNegative() || StepVal == 0)
          continue;
        if (!StartVal.isNegative()) {
          if (applyLowerBound(R.Range, StartVal, true))
            R.HasLower = true;
        }
      }
    }
  }
}

void applyStoreConstraints(RangeInfo &R, const ConstraintCollector &CC,
                           AccessContext &Ctx,
                           SmallPtrSetImpl<const Value *> &Stack) {
  RangeInfo BaseR = R;
  llvm::SmallVector<RangeInfo, 8> Alts;
  bool HasInLoop = false;
  for (const Instruction *I : CC.StoreInsts) {
    const auto *S = dyn_cast<StoreInst>(I);
    if (!S)
      continue;
    if (isInRegion(S, Ctx) && !isPreLoopStore(S, Ctx)) {
      HasInLoop = true;
      break;
    }
  }
  for (size_t I = 0; I < CC.StoreInsts.size(); ++I) {
    const auto *S = dyn_cast<StoreInst>(CC.StoreInsts[I]);
    if (!S)
      continue;
    if (!isPreLoopStore(S, Ctx))
      continue;
    const Value *Val = CC.StoreValues[I];
    RangeInfo SR = collectValueRangeInternal(Val, Ctx, Stack);
    normalizeDomain(SR);
    if (!SR.HasLower && !SR.HasUpper)
      continue;
    RangeInfo Cand = BaseR;
    if (HasInLoop) {
      if (SR.HasLower) {
        bool UseSigned = false;
        if (Cand.SignedEvidence && !Cand.UnsignedEvidence)
          UseSigned = true;
        else if (Cand.Domain == DomainKind::Signed)
          UseSigned = true;
        if (applyLowerBoundWithDomain(Cand.Range, SR.Range.getLower(),
                                      UseSigned))
          Cand.HasLower = true;
      }
    } else {
      Cand = SR;
      if (!intersectRanges(Cand, BaseR))
        continue;
    }
    Alts.push_back(Cand);
  }
  if (Alts.empty())
    return;
  buildAlternativesFromRanges(Alts, R);
}

RangeInfo collectValueRangeInternal(const Value *V, AccessContext &Ctx,
                                    SmallPtrSetImpl<const Value *> &Stack) {
  RangeInfo R(getBitWidth(V, Ctx.DL));
  if (!V)
    return R;
  R.RootValue = V;
  if (!Stack.insert(V).second)
    return R;
  auto Cleanup = llvm::make_scope_exit([&]() { Stack.erase(V); });
  if (const auto *CI = dyn_cast<ConstantInt>(V)) {
    R = getRangeFromConstant(CI);
    return R;
  }

  if (const auto *Cast = dyn_cast<CastInst>(V)) {
    if (isa<SExtInst>(Cast))
      mergeDomain(R, DomainKind::Signed);
    else if (isa<ZExtInst>(Cast))
      mergeDomain(R, DomainKind::Unsigned);
    else if (isa<TruncInst>(Cast)) {
      RangeInfo SrcR = collectValueRangeInternal(Cast->getOperand(0), Ctx, Stack);
      mergeRiskInsts(R, SrcR);
      mergeEvidenceMeta(R, SrcR);
      if (SrcR.HasLower && SrcR.HasUpper) {
        APInt Min = getRangeMin(SrcR);
        APInt Max = getRangeMax(SrcR);
        unsigned DstWidth = Cast->getType()->getIntegerBitWidth();
        if (Min.isNegative()) {
          addRiskInst(R, Cast);
        } else if (DstWidth < Max.getBitWidth()) {
          APInt Limit(Max.getBitWidth(), 1);
          Limit = Limit.shl(DstWidth);
          if (!Max.ult(Limit))
            addRiskInst(R, Cast);
        }
      } else {
        addRiskInst(R, Cast);
      }
    }
    if (isa<SExtInst>(Cast)) {
      R.SawSExt = true;
      if (!R.SExtInst)
        R.SExtInst = Cast;
    }
  }

  RangeInfo SR = getRangeFromSCEV(V, Ctx, R.Domain);
  if (!SR.Range.isFullSet()) {
    R.Range = SR.Range;
    R.HasLower = SR.HasLower;
    R.HasUpper = SR.HasUpper;
  }

  if (const auto *CB = dyn_cast<CallBase>(V)) {
    const Function *Callee = CB->getCalledFunction();
    if (Callee) {
      StringRef Name = Callee->getName();
      if (Name == "strlen" || Name == "strnlen") {
        mergeDomain(R, DomainKind::Unsigned);
        unsigned Width = R.Range.getBitWidth();
        if (applyLowerBound(R.Range, APInt(Width, 0), true))
          R.HasLower = true;
        if (Name == "strnlen" && CB->arg_size() > 1) {
          RangeInfo MaxR =
              collectValueRangeInternal(CB->getArgOperand(1), Ctx, Stack);
          if (MaxR.HasLower || MaxR.HasUpper) {
            ConstantRange Bound = MaxR.Range.zextOrTrunc(Width);
            if (applyUpperBoundFromRange(R.Range, Bound, false, false))
              R.HasUpper = true;
          }
        } else if (CB->arg_size() > 0) {
          RangeInfo SizeR;
          if (getBaseSizeRange(CB->getArgOperand(0), Ctx, SizeR) &&
              (SizeR.HasLower || SizeR.HasUpper)) {
            ConstantRange Bound = SizeR.Range.zextOrTrunc(Width);
            if (applyUpperBoundFromRange(R.Range, Bound, false, false))
              R.HasUpper = true;
          }
        }
      }
    }
  }

  if (const auto *BO = dyn_cast<BinaryOperator>(V)) {
    if (BO->getOpcode() == Instruction::Add ||
        BO->getOpcode() == Instruction::Sub ||
        BO->getOpcode() == Instruction::Mul) {
      const Value *Op0 = BO->getOperand(0);
      const Value *Op1 = BO->getOperand(1);
      const auto *C0 = dyn_cast<ConstantInt>(Op0);
      const auto *C1 = dyn_cast<ConstantInt>(Op1);
      bool NeedsWrapCheck =
          !BO->hasNoUnsignedWrap() && !BO->hasNoSignedWrap();
      if (NeedsWrapCheck && !C0 && !C1)
        addRiskInst(R, BO);
      if (C0 || C1) {
        const Value *Var = C0 ? Op1 : Op0;
        const APInt ConstVal = C0 ? C0->getValue() : C1->getValue();
        RangeInfo BaseR = collectValueRangeInternal(Var, Ctx, Stack);
        mergeRiskInsts(R, BaseR);
        mergeEvidenceMeta(R, BaseR);
        if (BaseR.HasLower || BaseR.HasUpper) {
          ConstantRange OutR = BaseR.Range;
          bool Ok = false;
          if (BO->getOpcode() == Instruction::Add) {
            Ok = buildAddRange(BaseR.Range, ConstVal, OutR);
          } else if (BO->getOpcode() == Instruction::Sub) {
            APInt Neg = -ConstVal;
            Ok = buildAddRange(BaseR.Range, Neg, OutR);
          } else if (BO->getOpcode() == Instruction::Mul) {
            Ok = buildMulRange(BaseR.Range, ConstVal, OutR);
          }
          if (Ok) {
            R.Range = OutR;
            R.HasLower = true;
            R.HasUpper = true;
          } else if (NeedsWrapCheck) {
            addRiskInst(R, BO);
          }
          if (NeedsWrapCheck && BaseR.HasLower && BaseR.HasUpper) {
            bool UseUnsigned =
                BaseR.UnsignedEvidence ||
                (BaseR.HasLower && !getRangeMin(BaseR).isNegative());
            unsigned Width = BaseR.Range.getBitWidth();
            APInt C = ConstVal.zextOrTrunc(Width);
            if (BO->getOpcode() == Instruction::Sub)
              C = -C;
            bool Overflow = false;
            if (BO->getOpcode() == Instruction::Add ||
                BO->getOpcode() == Instruction::Sub) {
              APInt Min = getRangeMin(BaseR).zextOrTrunc(Width);
              APInt Max = getRangeMax(BaseR).zextOrTrunc(Width);
              if (UseUnsigned) {
                Max.uadd_ov(C, Overflow);
              } else {
                Min.sadd_ov(C, Overflow);
                if (!Overflow)
                  Max.sadd_ov(C, Overflow);
              }
            } else if (BO->getOpcode() == Instruction::Mul) {
              APInt Max = getRangeMax(BaseR).zextOrTrunc(Width);
              if (UseUnsigned) {
                Max.umul_ov(C, Overflow);
              } else {
                APInt Min = getRangeMin(BaseR).zextOrTrunc(Width);
                Min.smul_ov(C, Overflow);
                if (!Overflow)
                  Max.smul_ov(C, Overflow);
              }
            }
            if (Overflow)
              addRiskInst(R, BO);
          } else if (NeedsWrapCheck && !BaseR.HasUpper) {
            addRiskInst(R, BO);
          }
        }
      }
    }
  }

  ConstraintCollector CC;
  collectConstraintsViaSVFG(V, Ctx, CC);
  bool FilterOperandEquivs = false;
  if (const auto *BO = dyn_cast<BinaryOperator>(V)) {
    if (BO->getOpcode() == Instruction::Add ||
        BO->getOpcode() == Instruction::Sub ||
        BO->getOpcode() == Instruction::Mul) {
      const auto *C0 = dyn_cast<ConstantInt>(BO->getOperand(0));
      const auto *C1 = dyn_cast<ConstantInt>(BO->getOperand(1));
      if (C0 || C1)
        FilterOperandEquivs = true;
    }
  }
  if (FilterOperandEquivs) {
    CC.EquivVals.clear();
    CC.EquivVals.insert(stripIntCasts(V));
  }
  /*if (!CC.StoreValues.empty()) {
    RangeInfo BaseR = R;
    bool UnionInit = false;
    ConstantRange UnionR = ConstantRange::getEmpty(R.Range.getBitWidth());
    bool AllLower = true;
    bool AllUpper = true;
    for (const Value *Val : CC.StoreValues) {
      RangeInfo Cand = collectValueRangeInternal(Val, Ctx, Stack);
      applyNonStoreConstraints(Cand, CC, Ctx, Stack, V);
      mergeRiskInsts(Cand, BaseR);
      mergeEvidenceMeta(Cand, BaseR);
      if (!BaseR.Range.isFullSet()) {
      if (BaseR.HasLower) {
        if (applyLowerBound(Cand.Range, BaseR.Range.getLower(), true))
          Cand.HasLower = true;
      }
      if (BaseR.HasUpper) {
        APInt Upper = BaseR.Range.getUpper() - 1;
        if (applyUpperBound(Cand.Range, Upper, true))
          Cand.HasUpper = true;
      }
      }
      R.Alternatives.push_back(toAlt(Cand));
      R.HasAlternatives = true;
      AllLower &= Cand.HasLower;
      AllUpper &= Cand.HasUpper;
      ConstantRange CandR = Cand.Range.zextOrTrunc(R.Range.getBitWidth());
      if (!UnionInit) {
        UnionR = CandR;
        UnionInit = true;
      } else {
        UnionR = UnionR.unionWith(CandR);
      }
      mergeRiskInsts(R, Cand);
      mergeEvidenceMeta(R, Cand);
    }
    if (UnionInit) {
      R.Range = UnionR;
      R.HasLower = AllLower;
      R.HasUpper = AllUpper;
    }
  }*/
  applyNonStoreConstraints(R, CC, Ctx, Stack, V);
  applyStoreConstraints(R, CC, Ctx, Stack);

  if (R.Range.isFullSet()) {
    R.HasLower = false;
    R.HasUpper = false;
  }

  return R;
}

RangeInfo collectValueRange(const Value *V, AccessContext &Ctx) {
  llvm::SmallPtrSet<const Value *, 16> Stack;
  return collectValueRangeInternal(V, Ctx, Stack);
}

bool applyScaleAndOffset(RangeInfo &R, uint64_t Scale, int64_t Offset) {
  if (Scale != 1) {
    ConstantRange Out = ConstantRange::getFull(R.Range.getBitWidth());
    if (!buildMulRange(R.Range, APInt(R.Range.getBitWidth(), Scale), Out))
      return false;
    R.Range = Out;
  }
  if (Offset != 0) {
    ConstantRange Out = ConstantRange::getFull(R.Range.getBitWidth());
    if (!buildAddRange(R.Range, APInt(R.Range.getBitWidth(), Offset, true), Out))
      return false;
    R.Range = Out;
  }
  return true;
}

bool applyScaleAndOffsetForIndex(RangeInfo &R, uint64_t Scale, int64_t Offset) {
  if (Scale == 1 && Offset == 0)
    return true;
  if (!R.HasLower || !R.HasUpper)
    return applyScaleAndOffset(R, Scale, Offset);
  if (R.Range.isWrappedSet())
    return applyScaleAndOffset(R, Scale, Offset);
  if (R.Range.getLower().isNegative())
    return applyScaleAndOffset(R, Scale, Offset);
  if (Scale == 0 || Offset < 0)
    return applyScaleAndOffset(R, Scale, Offset);

  unsigned Width = R.Range.getBitWidth();
  APInt L = R.Range.getLower().zextOrTrunc(Width);
  APInt U = R.Range.getUpper().zextOrTrunc(Width);
  if (U.ule(L))
    return applyScaleAndOffset(R, Scale, Offset);

  APInt ScaleVal(Width, Scale);
  bool Overflow = false;
  APInt Lower = L.umul_ov(ScaleVal, Overflow);
  if (Overflow)
    return applyScaleAndOffset(R, Scale, Offset);
  APInt MaxIdx = U - 1;
  APInt Upper = MaxIdx.umul_ov(ScaleVal, Overflow);
  if (Overflow)
    return applyScaleAndOffset(R, Scale, Offset);

  if (Offset != 0) {
    APInt OffVal(Width, static_cast<uint64_t>(Offset));
    Lower = Lower.uadd_ov(OffVal, Overflow);
    if (Overflow)
      return applyScaleAndOffset(R, Scale, Offset);
    Upper = Upper.uadd_ov(OffVal, Overflow);
    if (Overflow)
      return applyScaleAndOffset(R, Scale, Offset);
  }

  APInt UpperExcl = Upper.uadd_ov(APInt(Width, 1), Overflow);
  if (Overflow)
    return applyScaleAndOffset(R, Scale, Offset);

  ConstantRange NewR(Lower, UpperExcl);
  if (NewR.isEmptySet())
    return false;
  R.Range = NewR;
  R.HasLower = true;
  R.HasUpper = true;
  return true;
}

bool isNonNegative(const RangeInfo &R) {
  if (!R.HasLower)
    return false;
  APInt Min = R.Range.getLower();
  return !Min.isNegative();
}

APInt getRangeMin(const RangeInfo &R) {
  return R.Range.getLower();
}

APInt getRangeMax(const RangeInfo &R) {
  return R.Range.getUpper() - 1;
}

void normalizeDomain(RangeInfo &R) {
  R.DomainConflict = false;
  if (R.SignedEvidence && R.UnsignedEvidence) {
    if (R.HasLower && !R.Range.getLower().isNegative()) {
      R.Domain = DomainKind::Unsigned;
    } else {
      R.DomainConflict = true;
    }
  } else if (R.Domain == DomainKind::Unknown) {
    if (R.SignedEvidence)
      R.Domain = DomainKind::Signed;
    else if (R.UnsignedEvidence)
      R.Domain = DomainKind::Unsigned;
  }
  if (R.Domain == DomainKind::Unknown) {
    if (R.HasLower && R.Range.getLower().isNegative())
      R.Domain = DomainKind::Signed;
    else if (R.HasLower && !R.Range.getLower().isNegative())
      R.Domain = DomainKind::Unsigned;
    else if (R.HasUpper && getRangeMax(R).isNegative())
      R.Domain = DomainKind::Signed;
  }
}

bool isSafeByRanges(RangeInfo SizeR, RangeInfo OffR, RangeInfo LenR) {
  return isSafeByRangesWithPolicy(SizeR, OffR, LenR, true, true);
}

bool isSafeByRangesWithPolicy(RangeInfo SizeR, RangeInfo OffR, RangeInfo LenR,
                              bool NeedOff, bool NeedLen) {
  if (!SizeR.HasLower || !SizeR.HasUpper) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] base missing bounds\n";
      dumpRangeInfo(OS, "base", SizeR);
    }
    return false;
  }
  if (NeedOff && (!OffR.HasLower || !OffR.HasUpper)) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] offset missing bounds\n";
      dumpRangeInfo(OS, "offset", OffR);
    }
    return false;
  }
  if (NeedLen && (!LenR.HasLower || !LenR.HasUpper)) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] len missing bounds\n";
      dumpRangeInfo(OS, "len", LenR);
    }
    return false;
  }
  normalizeDomain(SizeR);
  normalizeDomain(OffR);
  normalizeDomain(LenR);
  if (SizeR.Domain == DomainKind::Unknown) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] base domain unknown\n";
      dumpRangeInfo(OS, "base", SizeR);
    }
    return false;
  }
  if (NeedOff && OffR.Domain == DomainKind::Unknown) {
    if (!(OffR.HasLower && !OffR.Range.getLower().isNegative())) {
      if (shouldDumpRule14Constraints()) {
        raw_ostream &OS = errs();
        OS << "[DPPRule14][Range][Check] offset domain unknown\n";
        dumpRangeInfo(OS, "offset", OffR);
      }
      return false;
    }
  }
  if (NeedLen && LenR.Domain == DomainKind::Unknown) {
    if (!(LenR.HasLower && !LenR.Range.getLower().isNegative())) {
      if (shouldDumpRule14Constraints()) {
        raw_ostream &OS = errs();
        OS << "[DPPRule14][Range][Check] len domain unknown\n";
        dumpRangeInfo(OS, "len", LenR);
      }
      return false;
    }
  }
  if (SizeR.OverflowRisk) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] base overflow risk\n";
      dumpRangeInfo(OS, "base", SizeR);
    }
    return false;
  }
  if (NeedOff && OffR.OverflowRisk) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] offset overflow risk\n";
      dumpRangeInfo(OS, "offset", OffR);
    }
    return false;
  }
  if (NeedLen && LenR.OverflowRisk) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] len overflow risk\n";
      dumpRangeInfo(OS, "len", LenR);
    }
    return false;
  }
  if (SizeR.DomainConflict) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] base domain conflict\n";
      dumpRangeInfo(OS, "base", SizeR);
    }
    return false;
  }
  if (NeedOff && OffR.DomainConflict) {
    if (!(OffR.HasLower && !OffR.Range.getLower().isNegative())) {
      if (shouldDumpRule14Constraints()) {
        raw_ostream &OS = errs();
        OS << "[DPPRule14][Range][Check] offset domain conflict\n";
        dumpRangeInfo(OS, "offset", OffR);
      }
      return false;
    }
  }
  if (NeedLen && LenR.DomainConflict) {
    if (!(LenR.HasLower && !LenR.Range.getLower().isNegative())) {
      if (shouldDumpRule14Constraints()) {
        raw_ostream &OS = errs();
        OS << "[DPPRule14][Range][Check] len domain conflict\n";
        dumpRangeInfo(OS, "len", LenR);
      }
      return false;
    }
  }
  if (!isNonNegative(OffR)) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] offset negative\n";
      dumpRangeInfo(OS, "offset", OffR);
    }
    return false;
  }
  if (!isNonNegative(LenR)) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] len negative\n";
      dumpRangeInfo(OS, "len", LenR);
    }
    return false;
  }

  APInt SizeMin = getRangeMin(SizeR);
  APInt OffMax = getRangeMax(OffR);
  APInt LenMax = getRangeMax(LenR);
  unsigned Width = std::max(SizeMin.getBitWidth(),
                            std::max(OffMax.getBitWidth(),
                                     LenMax.getBitWidth()));
  SizeMin = SizeMin.zextOrTrunc(Width);
  OffMax = OffMax.zextOrTrunc(Width);
  LenMax = LenMax.zextOrTrunc(Width);

  bool Overflow = false;
  APInt Sum = OffMax.uadd_ov(LenMax, Overflow);
  if (Overflow) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] off+len overflow\n";
      dumpRangeInfo(OS, "offset", OffR);
      dumpRangeInfo(OS, "len", LenR);
    }
    return false;
  }
  if (!Sum.ule(SizeMin)) {
    if (shouldDumpRule14Constraints()) {
      raw_ostream &OS = errs();
      OS << "[DPPRule14][Range][Check] off+len > base\n";
      dumpRangeInfo(OS, "base", SizeR);
      dumpRangeInfo(OS, "offset", OffR);
      dumpRangeInfo(OS, "len", LenR);
      OS << "  size-min=" << SizeMin << " off-max=" << OffMax
         << " len-max=" << LenMax << " sum=" << Sum << "\n";
    }
    return false;
  }
  if (shouldDumpRule14Constraints()) {
    raw_ostream &OS = errs();
    OS << "[DPPRule14][Range][Check] ok\n";
    dumpRangeInfo(OS, "base", SizeR);
    if (NeedOff)
      dumpRangeInfo(OS, "offset", OffR);
    if (NeedLen)
      dumpRangeInfo(OS, "len", LenR);
  }
  return true;
}

bool getAllocSizeRangeFromCall(const CallBase *CB, AccessContext &Ctx,
                               RangeInfo &Out) {
  if (!CB)
    return false;
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return false;
  StringRef Name = Callee->getName();
  if (Name == "malloc" || Name == "realloc") {
    if (CB->arg_size() < 1)
      return false;
    Out = collectValueRange(CB->getArgOperand(0), Ctx);
    mergeDomain(Out, DomainKind::Unsigned);
    return Out.HasLower || Out.HasUpper;
  }
  if (Name == "calloc") {
    if (CB->arg_size() < 2)
      return false;
    RangeInfo A = collectValueRange(CB->getArgOperand(0), Ctx);
    RangeInfo B = collectValueRange(CB->getArgOperand(1), Ctx);
    if (!A.HasLower && !A.HasUpper)
      return false;
    if (!B.HasLower && !B.HasUpper)
      return false;
    unsigned Width = std::max(A.Range.getBitWidth(), B.Range.getBitWidth());
    ConstantRange AR = A.Range.zextOrTrunc(Width);
    ConstantRange BR = B.Range.zextOrTrunc(Width);
    ConstantRange OutR = AR.multiply(BR);
    if (OutR.isEmptySet())
      return false;
    Out = A;
    Out.Range = OutR;
    Out.HasLower = true;
    Out.HasUpper = true;
    mergeDomain(Out, DomainKind::Unsigned);
    return true;
  }
  if (Name.startswith("_Znwm") || Name.startswith("_Znam")) {
    if (CB->arg_size() < 1)
      return false;
    Out = collectValueRange(CB->getArgOperand(0), Ctx);
    mergeDomain(Out, DomainKind::Unsigned);
    return Out.HasLower || Out.HasUpper;
  }
  return false;
}

const Value *resolveBaseObjectInFunction(const Value *BasePtr,
                                         AccessContext &Ctx) {
  if (!BasePtr)
    return nullptr;
  const Value *Stripped = BasePtr->stripPointerCasts();
  const Value *Obj = getUnderlyingObject(Stripped);
  auto IsRootValue = [](const Value *V) {
    return isa<AllocaInst>(V) || isa<GlobalVariable>(V) ||
           isa<Argument>(V) || isa<CallBase>(V) ||
           isa<GetElementPtrInst>(V);
  };
  if (Obj && IsRootValue(Obj))
    return Obj;

  const SVFGNode *Seed = nullptr;
  if (!getDefSVFGNodeForValue(Stripped, Ctx.Pag, Ctx.Svfg, Seed) || !Seed)
    return Obj;

  llvm::SmallVector<const SVFGNode *, 32> Worklist;
  llvm::SmallPtrSet<const SVFGNode *, 32> Visited;
  Worklist.push_back(Seed);
  Visited.insert(Seed);

  const Value *Found = nullptr;
  while (!Worklist.empty()) {
    const SVFGNode *N = Worklist.pop_back_val();
    if (!isSVFGNodeInFunction(N, Ctx.Func))
      continue;
    if (const auto *Stmt = dyn_cast<StmtSVFGNode>(N)) {
      if (const Instruction *I = dyn_cast<Instruction>(Stmt->getInst())) {
        if (IsRootValue(I)) { //TODO: 函数可能为堆分配包装函数！
          if (isa<GetElementPtrInst>(I))
            return I;
          if (Found && Found != I)
            return nullptr;
          Found = I;
          continue;
        }
      }
    }
    for (auto It = N->InEdgeBegin(), End = N->InEdgeEnd(); It != End; ++It) {
      const SVFGEdge *E = *It;
      if (!E)
        continue;
      const SVFGNode *Src = E->getSrcNode();
      if (Src && Visited.insert(Src).second)
        Worklist.push_back(Src);
    }
    if (Visited.size() > 2048)
      break;
  }
  if (Found)
    return Found;
  return Obj;
}

bool getGepDerivedBaseSizeRange(const GEPOperator *GEP, AccessContext &Ctx,
                                RangeInfo &Out) {
  if (!GEP)
    return false;
  Type *SrcTy = GEP->getSourceElementType();
  if (!SrcTy)
    return false;

  auto computeGepMaxOffsetBytes = [&](uint64_t &OutBytes) -> bool {
    uint64_t Total = 0;
    for (auto GTI = gep_type_begin(GEP), E = gep_type_end(GEP); GTI != E;
         ++GTI) {
      const Value *IdxVal = GTI.getOperand();
      if (!IdxVal)
        return false;
      if (StructType *ST = GTI.getStructTypeOrNull()) {
        const auto *CI = dyn_cast<ConstantInt>(IdxVal);
        if (!CI)
          return false;
        unsigned FieldIdx = CI->getZExtValue();
        if (FieldIdx >= ST->getNumElements())
          return false;
        const StructLayout *SL = Ctx.DL.getStructLayout(ST);
        uint64_t FieldOff = SL->getElementOffset(FieldIdx);
        if (__builtin_add_overflow(Total, FieldOff, &Total))
          return false;
        continue;
      }
      RangeInfo IdxR = collectValueRange(IdxVal, Ctx);
      if (!IdxR.HasUpper || !IdxR.HasLower)
        return false;
      if (IdxR.Range.getLower().isNegative())
        return false;
      APInt MaxIdx = getRangeMax(IdxR);
      if (MaxIdx.isNegative())
        return false;
      if (MaxIdx.getActiveBits() > 63)
        return false;
      uint64_t MaxVal = MaxIdx.getZExtValue();
      uint64_t ElemSize = Ctx.DL.getTypeAllocSize(GTI.getIndexedType());
      uint64_t Add = 0;
      if (__builtin_mul_overflow(MaxVal, ElemSize, &Add))
        return false;
      if (__builtin_add_overflow(Total, Add, &Total))
        return false;
    }
    OutBytes = Total;
    return true;
  };

  uint64_t MaxOffsetBytes = 0;
  APInt ConstOffset(Ctx.DL.getPointerSizeInBits(), 0);
  if (GEP->accumulateConstantOffset(Ctx.DL, ConstOffset)) {
    if (ConstOffset.isNegative())
      return false;
    MaxOffsetBytes = ConstOffset.getZExtValue();
  } else {
    if (!computeGepMaxOffsetBytes(MaxOffsetBytes))
      return false;
  }

  if (auto *ST = dyn_cast<StructType>(SrcTy)) {
    if (GEP->getNumIndices() < 2)
      return false;
    auto It = GEP->idx_begin();
    const auto *Idx0 = dyn_cast<ConstantInt>(It->get());
    if (!Idx0 || !Idx0->isZero())
      return false;
    ++It;
    const auto *FieldIdxC = dyn_cast<ConstantInt>(It->get());
    if (!FieldIdxC)
      return false;
    unsigned FieldIdx = FieldIdxC->getZExtValue();
    if (FieldIdx >= ST->getNumElements())
      return false;
    Type *FieldTy = ST->getElementType(FieldIdx);
    if (!FieldTy || FieldTy->isPointerTy())
      return false; // TODO: struct pointer member
    uint64_t FieldSize = Ctx.DL.getTypeAllocSize(FieldTy);
    const StructLayout *SL = Ctx.DL.getStructLayout(ST);
    uint64_t FieldOffset = SL->getElementOffset(FieldIdx);
    if (MaxOffsetBytes < FieldOffset)
      return false;
    uint64_t InField = MaxOffsetBytes - FieldOffset;
    if (InField > FieldSize)
      return false;
    uint64_t Size = FieldSize - InField;
    Out = RangeInfo(Ctx.DL.getPointerSizeInBits());
    Out.Range = ConstantRange(APInt(Out.Range.getBitWidth(), Size),
                              APInt(Out.Range.getBitWidth(), Size + 1));
    Out.HasLower = true;
    Out.HasUpper = true;
    mergeDomain(Out, DomainKind::Unsigned);
    return true;
  }

  uint64_t ContainerSize = Ctx.DL.getTypeAllocSize(SrcTy);
  if (MaxOffsetBytes > ContainerSize)
    return false;
  uint64_t Remaining = ContainerSize - MaxOffsetBytes;
  Out = RangeInfo(Ctx.DL.getPointerSizeInBits());
  Out.Range = ConstantRange(APInt(Out.Range.getBitWidth(), Remaining),
                            APInt(Out.Range.getBitWidth(), Remaining + 1));
  Out.HasLower = true;
  Out.HasUpper = true;
  mergeDomain(Out, DomainKind::Unsigned);
  return true;
}

bool getBaseSizeRange(const Value *BasePtr, AccessContext &Ctx,
                      RangeInfo &Out) {
  const Value *Stripped = BasePtr ? BasePtr->stripPointerCasts() : nullptr;
  if (const auto *GEP = dyn_cast_or_null<GEPOperator>(Stripped)) {
    if (getGepDerivedBaseSizeRange(GEP, Ctx, Out))
      return true;
    return false;
  }
  const Value *Obj = resolveBaseObjectInFunction(BasePtr, Ctx);
  if (const auto *GEP = dyn_cast_or_null<GEPOperator>(Obj)) {
    if (getGepDerivedBaseSizeRange(GEP, Ctx, Out))
      return true;
    return false;
  }
  if (!Obj)
    Obj = getUnderlyingObject(BasePtr);
  if (!Obj)
    return false;
  if (const auto *AI = dyn_cast<AllocaInst>(Obj)) {
    if (!isAllocaMemoryObject(AI))
      return false;
    Optional<TypeSize> SizeBits = AI->getAllocationSizeInBits(Ctx.DL);
    if (SizeBits && !SizeBits->isScalable()) {
      uint64_t Size = SizeBits->getFixedSize() / 8;
      Out = RangeInfo(Ctx.DL.getPointerSizeInBits());
      Out.Range = ConstantRange(APInt(Out.Range.getBitWidth(), Size),
                                APInt(Out.Range.getBitWidth(), Size + 1));
      Out.HasLower = true;
      Out.HasUpper = true;
      mergeDomain(Out, DomainKind::Unsigned);
      return true;
    }
    if (AI->isArrayAllocation()) {
      uint64_t ElemSize = Ctx.DL.getTypeAllocSize(AI->getAllocatedType());
      RangeInfo CountR = collectValueRange(AI->getArraySize(), Ctx);
      if (!CountR.HasLower && !CountR.HasUpper)
        return false;
      if (!applyScaleAndOffset(CountR, ElemSize, 0))
        return false;
      Out = CountR;
      Out.HasLower = true;
      Out.HasUpper = true;
      mergeDomain(Out, DomainKind::Unsigned);
      return true;
    }
    return false;
  }
  if (const auto *GV = dyn_cast<GlobalVariable>(Obj)) {
    Type *Ty = GV->getValueType();
    if (Ty && Ty->isPointerTy())
      return false;
    uint64_t Size = Ctx.DL.getTypeAllocSize(Ty);
    Out = RangeInfo(Ctx.DL.getPointerSizeInBits());
    Out.Range = ConstantRange(APInt(Out.Range.getBitWidth(), Size),
                              APInt(Out.Range.getBitWidth(), Size + 1));
    Out.HasLower = true;
    Out.HasUpper = true;
    mergeDomain(Out, DomainKind::Unsigned);
    return true;
  }
  if (const auto *CB = dyn_cast<CallBase>(Obj)) {
    return getAllocSizeRangeFromCall(CB, Ctx, Out);
  }
  return false;
}

bool getOffsetRange(const DPPRule14GResult::AccessInfo &AI, AccessContext &Ctx,
                    RangeInfo &Out) {
  if (!AI.HasOffset) {
    return false;
  }
  if (!AI.Offset) {
    unsigned Width = Ctx.DL.getPointerSizeInBits();
    Out = RangeInfo(Width);
    APInt Lower(Width, AI.OffsetConst, true);
    APInt Upper = Lower + 1;
    Out.Range = ConstantRange(Lower, Upper);
    Out.HasLower = true;
    Out.HasUpper = true;
    if (AI.OffsetIsIndex)
      mergeDomain(Out, DomainKind::Unsigned);
    return true;
  }
  Out = collectValueRange(AI.Offset, Ctx);
  if (AI.OffsetIsIndex) {
    if (!applyScaleAndOffsetForIndex(Out, AI.OffsetScale, AI.OffsetConst))
      return false;
  } else if (!applyScaleAndOffset(Out, AI.OffsetScale, AI.OffsetConst)) {
    return false;
  }
  bool NonNeg = Out.HasLower && !Out.Range.getLower().isNegative();
  if (AI.OffsetIsIndex && Out.UnsignedEvidence && !Out.SignedEvidence)
    mergeDomain(Out, DomainKind::Unsigned);
  if (!AI.OffsetIsIndex) {
    const Instruction *Anchor = nullptr;
    if (isPointerInductionValue(AI.Base, Ctx, Anchor)) {
      addRiskInst(Out, Anchor ? Anchor : AI.Inst);
    }
  }
  if (AI.OffsetIsIndex && Out.SignedEvidence && Out.UnsignedEvidence &&
      !NonNeg) {
    if (const auto *OI = dyn_cast<Instruction>(AI.Offset))
      addRiskInst(Out, OI);
  }
  return true;
}

bool getLenRange(const DPPRule14GResult::AccessInfo &AI, AccessContext &Ctx,
                 RangeInfo &Out) {
  if (AI.LenIsConst) {
    unsigned Width = Ctx.DL.getPointerSizeInBits();
    Out = RangeInfo(Width);
    Out.Range = ConstantRange(APInt(Width, AI.LenConst),
                              APInt(Width, AI.LenConst + 1));
    Out.HasLower = true;
    Out.HasUpper = true;
    if (AI.LenIsSizeT)
      mergeDomain(Out, DomainKind::Unsigned);
    return true;
  }
  if (!AI.Len)
    return false;
  Out = collectValueRange(AI.Len, Ctx);
  if (AI.LenIsSizeT)
    mergeDomain(Out, DomainKind::Unsigned);
  if (AI.LenIsSizeT && Out.SignedEvidence && Out.UnsignedEvidence &&
      (!Out.HasLower || Out.Range.getLower().isNegative())) {
    if (const auto *LI = dyn_cast<Instruction>(AI.Len))
      addRiskInst(Out, LI);
  }
  return true;
}

void applyOverflowRules(RangeInfo &R, bool UnsignedUse,
                        const Instruction *Fallback) {
  const Instruction *Anchor = Fallback;
  if (!Anchor && R.RootValue)
    Anchor = dyn_cast<Instruction>(R.RootValue);
  if (UnsignedUse) {
    if (R.SawSExt && (!R.HasLower || R.Range.getLower().isNegative())) {
      addRiskInst(R, R.SExtInst ? R.SExtInst : Anchor);
    }
    if (R.SawSignedCmp && (!R.HasLower || R.Range.getLower().isNegative())) {
      addRiskInst(R, R.SignedCmpInst ? R.SignedCmpInst : Anchor);
    }
  }
}

void expandAlternatives(const RangeInfo &R,
                        SmallVectorImpl<RangeInfo> &Out) {
  if (!R.HasAlternatives) {
    Out.push_back(R);
    return;
  }
  for (const auto &Alt : R.Alternatives)
    Out.push_back(fromAlt(Alt));
}

void collectRiskInsts(SmallVectorImpl<const Instruction *> &Out,
                      const RangeInfo &R,
                      SmallPtrSetImpl<const Instruction *> &Seen) {
  for (const Instruction *I : R.RiskInsts) {
    if (!I)
      continue;
    if (Seen.insert(I).second)
      Out.push_back(I);
  }
}

bool isAccessSafe(const DPPRule14GResult::AccessInfo &AI, AccessContext &Ctx,
                  SmallVectorImpl<const Instruction *> *RiskInsts) {
  AccessCheckPolicy Policy = getAccessCheckPolicy(AI);
  RangeInfo SizeR;
  RangeInfo OffR;
  RangeInfo LenR;
  if (!getBaseSizeRange(AI.Base, Ctx, SizeR))
    return false;
  if (Policy.NeedOffset && !getOffsetRange(AI, Ctx, OffR))
    return false;
  if (!Policy.NeedOffset)
    buildConstRangeFromU64(0, Ctx, OffR, true);
  if (Policy.NeedLen) {
    if (!getLenRange(AI, Ctx, LenR))
      return false;
  } else {
    if (!AI.LenIsConst)
      return false;
    buildConstRangeFromU64(AI.LenConst, Ctx, LenR, true);
  }
  llvm::SmallVector<RangeInfo, 4> SizeAlts;
  llvm::SmallVector<RangeInfo, 4> OffAlts;
  llvm::SmallVector<RangeInfo, 4> LenAlts;
  expandAlternatives(SizeR, SizeAlts);
  expandAlternatives(OffR, OffAlts);
  expandAlternatives(LenR, LenAlts);

  for (auto &SR : SizeAlts)
    applyOverflowRules(SR, true, AI.Inst);
  for (auto &OR : OffAlts)
    applyOverflowRules(OR, shouldUseUnsignedIndex(OR, AI), AI.Inst);
  for (auto &LR : LenAlts)
    applyOverflowRules(LR, AI.LenIsSizeT, AI.Inst);

  for (const auto &SR : SizeAlts) {
    for (const auto &OR : OffAlts) {
      for (const auto &LR : LenAlts) {
        if (!isSafeByRangesWithPolicy(SR, OR, LR, Policy.NeedOffset,
                                      Policy.NeedLen)) {
          if (RiskInsts) {
            SmallPtrSet<const Instruction *, 16> Seen;
            collectRiskInsts(*RiskInsts, SR, Seen);
            collectRiskInsts(*RiskInsts, OR, Seen);
            collectRiskInsts(*RiskInsts, LR, Seen);
          }
          return false;
        }
      }
    }
  }
  return true;
}

bool collectInterprocConstraints(InterprocAnalysisContext &IPCtx,
                                 InterprocState &State) {
  bool Changed = false;
  if (!State.PerCallsite)
    return false;

  while (!State.Worklist.empty()) {
    CrossProcSeed Seed = State.Worklist.pop_back_val();
    if (shouldDumpRule14MemStats()) {
      static unsigned Dumped = 0;
      if (Dumped < 5 &&
          (State.Worklist.size() > kRule14MemStatsInterprocWorklistThreshold ||
           State.Visited.size() > kRule14MemStatsInterprocVisitedThreshold)) {
        ++Dumped;
        raw_ostream &OS = errs();
        OS << "[DPPRule14][Mem][Interproc] worklist=" << State.Worklist.size()
           << " visited=" << State.Visited.size() << " depth=" << Seed.Depth
           << " kind=" << seedKindToString(Seed.Kind) << "\n";
        if (Seed.CallInst)
          dumpInst(OS, Seed.CallInst);
      }
    }
    if (!Seed.CallInst || !Seed.TargetFunc ||
        (!Seed.SeedValue && !Seed.SeedNode))
      continue;
    if (Seed.TargetFunc->isDeclaration())
      continue;

    const Value *BucketValue = Seed.BucketValue;
    if (!BucketValue)
      BucketValue = Seed.SeedValue;
    if (!BucketValue && Seed.SeedNode)
      BucketValue = getValueFromSVFGNode(Seed.SeedNode);
    BucketValue = normalizeSeedValue(BucketValue, Seed.Kind);
    if (!BucketValue)
      continue;

    SVFGAccessConstraints &Bucket = (*State.PerCallsite)[Seed.CallInst];
    SeedKey Key{BucketValue, Seed.Kind};
    SVFGConstraintBucket &B = getBucket(Bucket, Key);

    Function &F = *const_cast<Function *>(Seed.TargetFunc);
    DominatorTree &DT = IPCtx.FAM.getResult<DominatorTreeAnalysis>(F);
    LoopInfo &LI = IPCtx.FAM.getResult<LoopAnalysis>(F);
    ScalarEvolution &SE = IPCtx.FAM.getResult<ScalarEvolutionAnalysis>(F);
    const SVFFunction *SF =
        LLVMModuleSet::getLLVMModuleSet()->getSVFFunction(&F);
    DenseSet<const BasicBlock *> Region;
    const DenseSet<const BasicBlock *> *RegionPtr = nullptr;
    const Instruction *AccessInst = nullptr;

    if (Seed.CallInst->getFunction() == &F) {
      AccessInst = Seed.CallInst;
      Region = buildAccessRegion(AccessInst, LI);
      RegionPtr = &Region;
    }

    AccessContext Ctx{IPCtx.DL, DT, SE, AccessInst, SF, IPCtx.Svfg, IPCtx.Pag,
                      RegionPtr, &LI};
    Ctx.HasCSId = Seed.HasCSId;
    Ctx.CSId = Seed.CSId;
    Ctx.CrossProcDepth = Seed.Depth;
    Ctx.IPCtx = &IPCtx;

    if (Seed.Dir == CrossProcDir::Backward) {
      if (Seed.SeedNode) {
        collectConstraintsBackwardFromNode(Seed.SeedNode, Seed.Kind,
                                           BucketValue, Ctx, &Bucket, B,
                                           &State);
      } else if (Seed.SeedValue) {
        collectConstraintsBackward(Seed.SeedValue, Seed.Kind, BucketValue, Ctx,
                                   &Bucket, B, &State);
      }
    } else {
      if (Seed.SeedNode) {
        collectConstraintsForwardFromNode(Seed.SeedNode, Ctx, &Bucket, B,
                                          Seed.Kind, BucketValue, &State);
      } else if (Seed.SeedValue) {
        collectConstraintsForwardFromValue(Seed.SeedValue, Ctx, &Bucket, B,
                                           Seed.Kind, BucketValue, &State);
      }
    }
    Changed = true;
    if (State.Visited.size() > 4096)
      break;
  }
  return Changed;
}

} // namespace

[[maybe_unused]] const char DPPRule14G::RuleName[] = "DPPRule14G";
AnalysisKey DPPRule14G::Key;

DPPRule14G::Result DPPRule14G::run(Module &M, AnalysisManager<Module> &AM) {
  Result Result{};

  auto R = AM.getResult<SVFInitPass>(M);
  PAG *Pag = R.SVFParams.pag;
  SVFG *Svfg = R.SVFParams.svfg;
  PointerAnalysis *PTA = Svfg ? Svfg->getPTA() : nullptr;
  if (!Pag || !Svfg || !PTA)
    return Result;

  DenseSet<const Function *> Reachable =
      buildReachableFunctions(M, R.SVFParams.CallGraph);

  auto &FAM = AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  const DataLayout &DL = M.getDataLayout();
  InterprocAnalysisContext IPCtx{DL, FAM, Svfg, Pag};
  AccessAnalysisState AccessState;

  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    if (Reachable.count(&F) == 0)
      continue;

    llvm::SmallVector<DPPRule14GResult::AccessInfo, 32> Accesses;
    collectFunctionAccesses(F, DL, Accesses);
    if (Accesses.empty())
      continue;

    DominatorTree &DT = FAM.getResult<DominatorTreeAnalysis>(F);
    LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
    ScalarEvolution &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
    const SVFFunction *SF =
        LLVMModuleSet::getLLVMModuleSet()->getSVFFunction(&F);

    for (auto &AI : Accesses) {
      if (!AI.Inst)
        continue;
      DenseSet<const BasicBlock *> Region = buildAccessRegion(AI.Inst, LI);
      AccessContext Ctx{DL, DT, SE, AI.Inst, SF, Svfg, Pag, &Region, &LI};
      Ctx.AnalysisState = &AccessState;
      Ctx.IPCtx = &IPCtx;
      SVFGAccessConstraintsByCallsite AccessCons;
      bool HasCons =
          collectSVFGConstraintsFromAccess(AI.Inst, Ctx, IPCtx, AccessCons);
      if (HasCons && shouldDumpRule14Constraints()) {
        dumpSVFGAccessConstraints(AI, AccessCons);
      }
      SmallVector<const Instruction *, 8> RiskInsts;
      bool HasRanges = false;
      bool IsSafe = false;
      if (HasCons) {
        IsSafe = isAccessSafeByConstraints(AI, Ctx, AccessCons, HasRanges,
                                           &RiskInsts);
      }
      if (!HasCons || !HasRanges) {
        RiskInsts.clear();
        IsSafe = isAccessSafe(AI, Ctx, &RiskInsts);
      }
      if (HasCons && shouldDumpRule14MemStats()) {
        Rule14MemStats S;
        accumulateMemStats(AccessCons.Local, S);
        for (const auto &It : AccessCons.PerCallsite)
          accumulateMemStats(It.second, S);
        if (shouldEmitMemStats(S)) {
          raw_ostream &OS = errs();
          OS << "[DPPRule14][Mem][Access] buckets=" << S.Buckets
             << " stores=" << S.Stores << " constraints=" << S.Constraints
             << " mssa=" << S.MSSAPhis << " fwd-nodes=" << S.ForwardNodes
             << " fwd-values=" << S.ForwardValues
             << " alias-loads=" << S.AliasLoads
             << " base-sources=" << S.BaseSources
             << " len-seeds=" << S.LenSeeds
             << " callsites=" << AccessCons.PerCallsite.size() << "\n";
          dumpInst(OS, AI.Inst);
        }
      }
      if (!shouldDumpRule14Constraints()) {
        AccessCons.Local.Buckets.shrink_and_clear();
        AccessCons.PerCallsite.shrink_and_clear();
        AccessCons.ContainerAccess = nullptr;

        AccessState.AccessConsCache.shrink_and_clear();
        AccessState.ContainerAccessMap.shrink_and_clear();
        AccessState.LoadCanonical.shrink_and_clear();
        llvm::DenseSet<const Instruction *>().swap(AccessState.AccessAnalyzed);
        llvm::DenseSet<const Instruction *>().swap(AccessState.AccessInProgress);
        llvm::DenseSet<ConstraintDepKey>().swap(AccessState.DepVisited);
      }
      if (IsSafe)
        continue;
      AI.RiskInsts = std::move(RiskInsts);
      Result.Accesses.push_back(AI);
      const Value *Obj = resolveBaseObjectInFunction(AI.Base, Ctx);
      if (Obj)
        Result.PrioritizedPtrMap.try_emplace(Obj, 1);
    }
  }

  return Result;
}

raw_ostream &DPPRule14GResult::print(raw_ostream &OS) const {
  OS << "DPPRule14G: objects=" << PrioritizedPtrMap.size()
     << " accesses=" << Accesses.size() << "\n";
  for (const auto &AI : Accesses) {
    if (!AI.Inst)
      continue;
    const Function *F = AI.Inst->getFunction();
    StringRef FuncName = F ? F->getName() : "<unknown>";
    OS << "[access=" << AI.Kind << "] func=" << FuncName;
    if (!AI.File.empty() && AI.Line != 0)
      OS << " " << AI.File << ":" << AI.Line << ":" << AI.Col;
    OS << " ";
    std::string InstStr;
    raw_string_ostream RSO(InstStr);
    RSO << *AI.Inst;
    RSO.flush();
    OS << InstStr << "\n";
    for (const Instruction *RI : AI.RiskInsts) {
      if (!RI)
        continue;
      const DebugLoc &DL = RI->getDebugLoc();
      std::string LocStr;
      if (DL) {
        const DILocation *Loc = DL.get();
        if (Loc) {
          LocStr = Loc->getFilename().str();
          LocStr += ":";
          LocStr += std::to_string(Loc->getLine());
          LocStr += ":";
          LocStr += std::to_string(Loc->getColumn());
        }
      }
      std::string RiskStr;
      raw_string_ostream RiskOS(RiskStr);
      RiskOS << *RI;
      RiskOS.flush();
      OS << "  [risk-inst]";
      if (!LocStr.empty())
        OS << " " << LocStr;
      OS << " " << RiskStr << "\n";
    }
  }
  return OS;
}
