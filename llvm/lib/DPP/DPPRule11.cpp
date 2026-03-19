#include "llvm/DPP/DPPRule11.h"
#include "llvm/DPP/DPPRule1.h"
#include "llvm/DPP/SVFInitPass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/LineIterator.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <array>
#include <memory>
#include <utility>
//这个尝试自己写的分配函数上下文约束
#include "Graphs/PAG.h"
#include "SVF-FE/LLVMUtil.h"
#include "WPA/Andersen.h"
#include "DDA/ContextDDA.h"
#include "DDA/DDAClient.h"
#include "SABER/LeakChecker.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/DPP/DPPTraceInstr.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/ADT/APInt.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include <map>
#include <set>
#include "Graphs/SVFG.h"
#include "Graphs/SVFGNode.h"

using namespace llvm;
using namespace llvm::DPP;
using namespace SVF;

static cl::opt<bool> EnableRule11ContextDDA(
    "dpp-rule11-context-dda",
    cl::desc("Enable ContextDDA refinement when collecting Rule11 aliases"),
    cl::init(true));
static cl::opt<bool> EnableRule11ContainerDebug(
    "dpp-rule11-debug-container",
    cl::desc("Debug SVFG store/load propagation for container flows"),
    cl::init(false));

AnalysisKey DPPRule11G::Key;
const char DPPRule11G::RuleName[] = "DPPRule11G";

bool DPPRule11G::isValueInActiveScope(const Value *V) const {
  if (!ActiveScopeFilter || ActiveScopeFilter->empty() || V == nullptr)
    return true;

  const Function *Owner = nullptr;
  if (const Instruction *Inst = dyn_cast<Instruction>(V))
    Owner = Inst->getFunction();
  else if (const Argument *Arg = dyn_cast<Argument>(V))
    Owner = Arg->getParent();

  return Owner == nullptr || ActiveScopeFilter->count(Owner);
}

bool isValueAlias(const Value *V, const SetVector<const Value*> &AliasVals) {
  if (!V || !V->getType()->isPointerTy())
    return false;
  if (AliasVals.count(V))
    return true;
  if (const Value *Base = V->stripPointerCasts())
    return Base && AliasVals.count(Base);
  return false;
}

bool isReturnAliasOfPointer(const ReturnInst *RI,
                            const SetVector<const Value*> &AliasVals) {
  if (!RI)
    return false;
  const Value *RetV = RI->getReturnValue();
  if (!RetV || !RetV->getType()->isPointerTy())
    return false;
  return isValueAlias(RetV, AliasVals);
}


static bool isNullLike(const Value *V) {
  if (!V) return false;
  if (isa<ConstantPointerNull>(V))
    return true;
  if (const auto *CI = dyn_cast<ConstantInt>(V))
    return CI->isZero();
  if (isa<UndefValue>(V) || isa<PoisonValue>(V))
    return true;
  if (const auto *CAG = dyn_cast<ConstantAggregateZero>(V))
    return CAG->isNullValue();
  return false;
}

bool isReturnAliasOfPointerFromPred(const ReturnInst *RI,
                                    const BasicBlock *Pred,
                                    const SetVector<const Value*> &AliasVals) {
  if (!RI)
    return false;
  const Value *RetV = RI->getReturnValue();
  if (!RetV || !RetV->getType()->isPointerTy())
    return false;
  if (const auto *PN = dyn_cast<PHINode>(RetV)) {
    int Idx = PN->getBasicBlockIndex(Pred);
    if (Idx >= 0)
      RetV = PN->getIncomingValue(Idx);
  }
  return isValueAlias(RetV, AliasVals);
}

bool blockReturnsImmediately(const BasicBlock *BB, const BasicBlock *Pred,
                             const SetVector<const Value*> &AliasVals) {
  if (!BB)
    return false;
  if (const auto *RI = dyn_cast<ReturnInst>(BB->getTerminator()))
    return !isReturnAliasOfPointerFromPred(RI, Pred, AliasVals);
  return false;
}

// 提前声明：在静态辅助函数中也需要获取调用名/判断释放
static StringRef getCalledFuncNameStatic(const CallBase *CB) {
  if (!CB) return "";
  if (const Function *F = CB->getCalledFunction())
    return F->getName();
  const Value *CV = CB->getCalledOperand();
  if (!CV) return "";
  CV = CV->stripPointerCasts();
  if (const Function *F2 = dyn_cast<Function>(CV))
    return F2->getName();
  return "";
}

static bool isDeallocCallStatic(const CallBase *CB) {
  if (!CB) return false;
  StringRef Name = getCalledFuncNameStatic(CB);
  const Function *Caller = CB->getFunction();
  auto WrapperKind = DPP::classifyWrapperCall(CB);
  if (WrapperKind == DPP::WrapperCallKind::Dealloc) {
    if (!Caller)
      return true;
    StringRef CallerName = Caller->getName();
    return !(DPP::isKnownDeallocFunction(CallerName) ||
             DPP::isWrapperDeallocLikeName(CallerName));
  }
  if (WrapperKind == DPP::WrapperCallKind::Alloc)
    return false;
  if (DPP::isDeallocFunc(Name)) {
    if (!Caller)
      return true;
    StringRef CallerName = Caller->getName();
    return !(DPP::isKnownDeallocFunction(CallerName) ||
             DPP::isWrapperDeallocLikeName(CallerName));
  }
  if (SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB))
    return !Caller || !(DPP::isKnownDeallocFunction(Caller->getName()) ||
                        DPP::isWrapperDeallocLikeName(Caller->getName()));
  return false;
}


// 判断 Free 所在路径上是否已通过写入 null/0 “杀死”了 Use 的别名，降低 free->ret null 汇合的误报。
static bool killedOnPredPathByNull(const Instruction *FreeI,
                                   const Instruction *UseI) {
  if (!FreeI || !UseI)
    return false;
  const BasicBlock *FBB = FreeI->getParent();
  const BasicBlock *UBB = UseI->getParent();
  if (!FBB || !UBB)
    return false;

  // 情况 1: Use 是 PHI，且从 Free 的前驱 incoming 为 null/0。
  if (const auto *PN = dyn_cast<PHINode>(UseI)) {
    int Idx = PN->getBasicBlockIndex(FBB);
    if (Idx >= 0) {
      const Value *Incoming = PN->getIncomingValue(Idx);
      if (isNullLike(Incoming))
        return true;
    }
  }

  // 情况 2: Use 是 load，Free 块是其前驱/同块，并且 Free 之后有 store null/0 到同一地址。
  const Value *LoadPtr = nullptr;
  if (const auto *LI = dyn_cast<LoadInst>(UseI))
    LoadPtr = LI->getPointerOperand()->stripPointerCasts();
  if (LoadPtr) {
    bool PredPath = (FBB == UBB);
    if (!PredPath) {
      for (const BasicBlock *Pred : predecessors(UBB)) {
        if (Pred == FBB) {
          PredPath = true;
          break;
        }
      }
    }
    if (PredPath) {
      for (const Instruction *Inst = FreeI; Inst; Inst = Inst->getNextNode()) {
        if (Inst == UseI)
          break;
        if (const auto *SI = dyn_cast<StoreInst>(Inst)) {
          const Value *Dst = SI->getPointerOperand()->stripPointerCasts();
          if (Dst == LoadPtr && isNullLike(SI->getValueOperand()))
            return true;
        }
      }
    }
  }

  // 情况 3: Use 是 select 且两个备选值均为 null/0（无论路径），视为已杀死。
  if (const auto *Sel = dyn_cast<SelectInst>(UseI)) {
    if (isNullLike(Sel->getTrueValue()) && isNullLike(Sel->getFalseValue()))
      return true;
  }

  return false;
}

static bool isKillStore(const Instruction *I,
                        const SetVector<const Value*> &AliasVals,
                        const SetVector<const Value*> &AliasSlots) {
  const auto *SI = dyn_cast<StoreInst>(I);
  if (!SI)
    return false;
  const Value *Dst = SI->getPointerOperand();
  const Value *Val = SI->getValueOperand();
  // 写入释放对象本体是 UAF use，不是 kill
  if (isValueAlias(Dst, AliasVals))
    return false;
  // 只在指针槽位上判定 kill
  if (!isValueAlias(Dst, AliasSlots))
    return false;
  if (isNullLike(Val))
    return true;
  if (!Val->getType()->isPointerTy())
    return true;
  if (!isValueAlias(Val, AliasVals))
    return true;
  return false;
}

static bool killedOnPathByStore(const Instruction *FreeI,
                                const Instruction *UseI,
                                const SetVector<const Value*> &AliasVals,
                                const SetVector<const Value*> &AliasSlots) {
  if (!FreeI || !UseI)
    return false;
  const BasicBlock *FBB = FreeI->getParent();
  const BasicBlock *UBB = UseI->getParent();
  if (!FBB || !UBB)
    return false;

  // 同块：free 后到 use 前有 kill store
  if (FBB == UBB) {
    for (const Instruction *Inst = FreeI->getNextNode(); Inst && Inst != UseI;
         Inst = Inst->getNextNode()) {
      if (isKillStore(Inst, AliasVals, AliasSlots))
        return true;
    }
    return false;
  }

  // free 块为 use 块直接前驱：检查 free 块中 free 之后的 kill store
  for (const BasicBlock *Pred : predecessors(UBB)) {
    if (Pred != FBB)
      continue;
    for (const Instruction *Inst = FreeI->getNextNode(); Inst;
         Inst = Inst->getNextNode()) {
      if (isKillStore(Inst, AliasVals, AliasSlots))
        return true;
    }
  }

  return false;
}

static bool killedByReturnValue(const Instruction *UseI,
                                const SetVector<const Value*> &AliasVals,
                                const BasicBlock *Pred) {
  if (!UseI)
    return false;
  const auto *RI = dyn_cast<ReturnInst>(UseI);
  if (!RI)
    return false;
  const Value *RetV = RI->getReturnValue();
  if (!RetV)
    return false;
  // 前驱敏感：若返回 PHI/Select 等且来自 Pred 的 incoming 为 null/非别名，则视为 kill
  if (const auto *PN = dyn_cast<PHINode>(RetV)) {
    int Idx = Pred ? PN->getBasicBlockIndex(Pred) : -1;
    if (Idx >= 0) {
      const Value *Inc = PN->getIncomingValue(Idx);
      if (isNullLike(Inc) || !isValueAlias(Inc, AliasVals))
        return true;
    }
  } else if (const auto *Sel = dyn_cast<SelectInst>(RetV)) {
    if (isNullLike(Sel->getTrueValue()) && isNullLike(Sel->getFalseValue()))
      return true;
    if (Pred && !isValueAlias(Sel, AliasVals)) {
      // 如果整体非别名，也视为 kill
      return true;
    }
  } else {
    // 直接返回常量/非别名
    if (isNullLike(RetV) || !isValueAlias(RetV, AliasVals))
      return true;
  }
  return false;
}

static bool usesAlias(const Instruction *I,
                      const SetVector<const Value*> &AliasVals,
                      const SetVector<const Value*> &AliasSlots) {
  if (!I) return false;
  if (isValueAlias(I, AliasVals) || isValueAlias(I, AliasSlots))
    return true;
  for (const Value *Op : I->operands())
    if (isValueAlias(Op, AliasVals) || isValueAlias(Op, AliasSlots))
      return true;
  return false;
}

// 保守路径遍历：若存在一条从 DF 到 Use 的可达路径，在遇到未 kill 的别名 use 之前先出现 kill store，则视为已 kill
static bool killedOnCFGPath(const Instruction *DF,
                            const Instruction *UseI,
                            const SetVector<const Value*> &AliasVals,
                            const SetVector<const Value*> &AliasSlots) {
  if (!DF || !UseI)
    return false;
  const BasicBlock *StartBB = DF->getParent();
  const BasicBlock *TargetBB = UseI->getParent();
  if (!StartBB || !TargetBB)
    return false;

  struct Node {
    const BasicBlock *BB;
    const Instruction *Start;
    bool Killed;
  };
  llvm::SmallVector<Node, 16> WL;
  DenseSet<std::pair<const BasicBlock*, unsigned>> Visited;

  auto enqueue = [&](const BasicBlock *B, const Instruction *Start, bool K) {
    if (!B) return;
    std::pair<const BasicBlock*, unsigned> Key{B, K ? 1u : 0u};
    if (Visited.insert(Key).second)
      WL.push_back({B, Start, K});
  };

  const Instruction *StartInst = DF->getNextNode();
  if (StartBB != TargetBB && StartInst == nullptr)
    StartInst = StartBB->empty() ? nullptr : &StartBB->front();
  enqueue(StartBB, StartInst, false);

  unsigned Step = 0, MaxStep = 512;
  while (!WL.empty()) {
    if (++Step > MaxStep)
      return false;
    Node N = WL.pop_back_val();
    const BasicBlock *BB = N.BB;
    const Instruction *Inst = N.Start ? N.Start : BB->empty() ? nullptr : &BB->front();
    bool Killed = N.Killed;

    for (; Inst; Inst = Inst->getNextNode()) {
      if (Inst == UseI)
        return Killed;
      if (isa<DbgInfoIntrinsic>(Inst))
        continue;
      if (isKillStore(Inst, AliasVals, AliasSlots)) {
        Killed = true;
        continue;
      }
      if (!Killed && usesAlias(Inst, AliasVals, AliasSlots))
        break; // 在遇到 kill 前就有别名 use，视为未 kill 路径
    }

    const Instruction *TI = BB->getTerminator();
    if (!TI)
      continue;
    for (unsigned i = 0, e = TI->getNumSuccessors(); i != e; ++i) {
      const BasicBlock *Succ = TI->getSuccessor(i);
      const Instruction *SuccStart = Succ->empty() ? nullptr : &Succ->front();
      enqueue(Succ, SuccStart, Killed);
    }
  }
  return false;
}


// 检查从 Succ 开始的所有路径是否都只经过与别名无关的清理指令，最终以非别名返回/终止。
static bool cleanPathLeadsToSafeReturn(const BasicBlock *Succ,
                                       const BasicBlock *Pred,
                                       const SetVector<const Value*> &AliasVals,
                                       const SetVector<const Value*> &AliasSlots,
                                       bool InitialKilled = false) {
  if (!Succ)
    return false;
  struct Frame {
    const BasicBlock *BB;
    const BasicBlock *From;
    bool Killed;
  };
  llvm::SmallVector<Frame, 8> WL;
  // 状态敏感去重：同一块在 kill/非 kill 两种状态下都要遍历
  DenseSet<std::pair<const BasicBlock*, unsigned>> Visited;
  WL.push_back({Succ, Pred, InitialKilled});
  while (!WL.empty()) {
    Frame F = WL.pop_back_val();
    const BasicBlock *BB = F.BB;
    const BasicBlock *From = F.From;
    bool Killed = F.Killed;
    if (!Visited.insert({BB, Killed ? 1u : 0u}).second)
      continue;
    for (const Instruction &Inst : *BB) {
      if (isa<DbgInfoIntrinsic>(&Inst))
        continue;
      if (const auto *RI = dyn_cast<ReturnInst>(&Inst)) {
        if (!Killed && isReturnAliasOfPointerFromPred(RI, From, AliasVals))
          return false;
        // 安全返回，继续检查其他块
        goto NextBlock;
      }
      if (isKillStore(&Inst, AliasVals, AliasSlots)) {
        Killed = true;
        continue;
      }
      if (!Killed && usesAlias(&Inst, AliasVals, AliasSlots))
        return false;
    }
    if (const auto *TI = BB->getTerminator()) {
      if (TI->getNumSuccessors() == 0) {
        // unreachable 或终止，视为安全
        goto NextBlock;
      }
      for (unsigned i = 0, e = TI->getNumSuccessors(); i != e; ++i)
        WL.push_back({TI->getSuccessor(i), BB, Killed});
    }
NextBlock:
    continue;
  }
  return true;
}

bool isLocalSafeFree(const Instruction *FreeI,
                     const SetVector<const Value*> &AliasVals,
                     const SetVector<const Value*> &AliasSlots,
                     bool PointerEscapesViaCall) {
  if (!FreeI)
    return false;

  const BasicBlock *BB = FreeI->getParent();
  const Instruction *Term = BB ? BB->getTerminator() : nullptr;
  if (!BB || !Term)
    return false;

  struct State {
    const BasicBlock *BB;
    const Instruction *StartInst;
    const BasicBlock *PredBB;
    bool Killed;
  };

  llvm::SmallVector<State, 16> WL;
  DenseSet<std::pair<const BasicBlock*, unsigned>> Visited;
  auto enqueue = [&](const BasicBlock *B, const Instruction *Start, const BasicBlock *Pred, bool Killed) {
    if (!B) return;
    std::pair<const BasicBlock*, unsigned> Key{B, Killed ? 1u : 0u};
    if (Visited.insert(Key).second)
      WL.push_back({B, Start, Pred, Killed});
  };

  enqueue(BB, FreeI->getNextNode(), BB, false);

  unsigned Step = 0, MaxStep = 512;
  while (!WL.empty()) {
    if (++Step > MaxStep)
      return false; // 防止路径爆炸，保守处理
    State S = WL.pop_back_val();
    const BasicBlock *CurBB = S.BB;
    const Instruction *Inst = S.StartInst ? S.StartInst : CurBB->empty() ? nullptr : &CurBB->front();
    const BasicBlock *PredBB = S.PredBB;
    bool Killed = S.Killed;

    for (; Inst; Inst = Inst->getNextNode()) {
      if (isa<DbgInfoIntrinsic>(Inst))
        continue;
      if (isKillStore(Inst, AliasVals, AliasSlots)) {
        Killed = true;
        continue;
      }
      if (const auto *RI = dyn_cast<ReturnInst>(Inst)) {
        if (!Killed && isReturnAliasOfPointerFromPred(RI, PredBB, AliasVals))
          return false;
        goto ProcessSucc;
      }
      if (usesAlias(Inst, AliasVals, AliasSlots) && !Killed)
        return false;
    }

ProcessSucc:
    const Instruction *TI = CurBB->getTerminator();
    if (!TI)
      return false;
    if (TI->getNumSuccessors() == 0) {
      // 终止，非别名返回视为安全；return 已在上面处理
      continue;
    }
    for (unsigned i = 0, e = TI->getNumSuccessors(); i != e; ++i) {
      const BasicBlock *Succ = TI->getSuccessor(i);
      const Instruction *SuccStart = Succ->empty() ? nullptr : &Succ->front();
      enqueue(Succ, SuccStart, CurBB, Killed);
    }
  }

  return true;
}

bool DPPRule11G::isCallerKnownAlloc(const Function *F) const {
  if (!F)
    return false;
  //initializeAllocNameCache();
  llvm::StringRef Name = F->getName();
  return DPP::isKnownAllocFunction(Name) || DPP::isWrapperAllocLikeName(Name);
  //if (Name.empty())
  //  return false;
  //return KnownAllocNames.contains(Name) || matchesBuiltinNewPrefix(Name);
}

bool DPPRule11G::isAllocFunc(StringRef CalleeName, const Function *Caller) const {
  //initializeAllocNameCache();
  if (CalleeName.empty())
    return false;
  if (!DPP::isKnownAllocFunction(CalleeName) )
    //if (!(KnownAllocNames.contains(CalleeName) || matchesBuiltinNewPrefix(CalleeName)))
    return false;
  if (Caller && isCallerKnownAlloc(Caller))
    return false;
  return true;
}

bool DPPRule11G::isAllocCall(const CallBase *CB) const {
  if (!CB)
    return false;
  StringRef Name = getCalledFuncName(CB);
  const Function *Caller = CB->getFunction();
  auto WrapperKind = DPP::classifyWrapperCall(CB);
  if (WrapperKind == DPP::WrapperCallKind::Alloc)
    return !isCallerKnownAlloc(Caller);
  if (WrapperKind == DPP::WrapperCallKind::Dealloc)
    return false;
  if (isAllocFunc(Name, Caller))
    return true;
  if (SaberCheckerAPI::getCheckerAPI()->isMemAlloc(CB))
    return !isCallerKnownAlloc(Caller);
  return false;
}


bool DPPRule11G::isCallerKnownDealloc(const Function *F) const {
  if (!F)
    return false;
  //initializeAllocNameCache();
  llvm::StringRef Name = F->getName();
  return DPP::isKnownDeallocFunction(Name) || DPP::isWrapperDeallocLikeName(Name);
  //if (Name.empty())
  //  return false;
  //return KnownAllocNames.contains(Name) || matchesBuiltinNewPrefix(Name);
}

bool DPPRule11G::isDeallocFunc(StringRef CalleeName, const Function *Caller) const {
  //initializeAllocNameCache();
  if (CalleeName.empty())
    return false;
  if (!DPP::isKnownDeallocFunction(CalleeName) )
    //if (!(KnownAllocNames.contains(CalleeName) || matchesBuiltinNewPrefix(CalleeName)))
    return false;
  if (Caller && isCallerKnownDealloc(Caller))
    return false;
  return true;
}

bool DPPRule11G::isDeallocCall(const CallBase *CB) const {
  if (!CB)
    return false;
  StringRef Name = getCalledFuncName(CB);
  const Function *Caller = CB->getFunction();
  auto WrapperKind = DPP::classifyWrapperCall(CB);
  if (WrapperKind == DPP::WrapperCallKind::Dealloc)
    return !isCallerKnownDealloc(Caller);
  if (WrapperKind == DPP::WrapperCallKind::Alloc)
    return false;
  if (isDeallocFunc(Name, Caller))
    return true;
  if (SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB))
    return !isCallerKnownDealloc(Caller);
  return false;
}

void DPPRule11G::collectAllAllocationSites(Module &M, AllocInfoMap &AllocAliases) {
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    for (Instruction &I : instructions(F)) {
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        if (isAllocCall(CB))
          AllocAliases[CB];
          //InstSet &S = AllocAliases[CB];// 仅记录 Key，后续分析会填充
        //if (S.empty())
          //expandPointerAliases(CB, S);
      }
    }
  }
}


StringRef DPPRule11G::getCalledFuncName(const CallBase *CB) const {
  if (!CB) return "";
  if (const Function *F = CB->getCalledFunction())
    return F->getName();
  const Value *CV = CB->getCalledOperand();
  if (!CV) return "";
  CV = CV->stripPointerCasts();
  if (const Function *F2 = dyn_cast<Function>(CV))
    return F2->getName();
  return "";
}


bool DPPRule11G::isTaintedInst(const Instruction *I,
                               const DPPRule1G::Result &TaintedInfo,
                               PAG *pag, SVFG *svfg) const {
  if (!I) return false;
  // 仅用 DPPRule1 收集的污点 Value，避免访问 SVFG Def 映射
  if (TaintedInfo.isValueTainted(I)) return true;
  for (const Value *Op : I->operands())
    if (TaintedInfo.isValueTainted(Op)) return true;
  return false;
}

// 判断函数是否是“释放后返回新指针/空指针”的替换型包装
static bool isReplacementWrapperFunc(const Function *F,
                                     const SetVector<const Value*> &AliasVals,
                                     const SetVector<const Value*> &AliasSlots,
                                     FlowSensitive *pta, PAG *pag,
                                     const llvm::SmallVector<const Instruction*, 8> *CandFrees,
                                     const llvm::SmallVector<const Instruction*, 8> *CallerStores) {
  if (!F || F->isDeclaration())
    return false;
  if (!F->getReturnType()->isPointerTy())
    return false;
  if (!CandFrees || CandFrees->empty())
    return false;
  // 快速过滤：若调用点未使用/存储返回值，则不视为替换包装
  bool RetUsedViaStore = false;
  if (CallerStores) {
    for (const Instruction *I : *CallerStores) {
      if (isa<StoreInst>(I)) {
        RetUsedViaStore = true;
        break;
      }
      // TODO: 如有必要，进一步确认 store 地址与被释放槽位一致
    }
  }
  if (!RetUsedViaStore)
    return false;

  auto ptsIntersects = [&](const Value *V) -> bool {
    if (!V || !V->getType()->isPointerTy() || !pag || !pta || !pag->hasValueNode(V))
      return false;
    const NodeBS &PtsV = pta->getPts(pag->getValueNode(V));
    for (const Value *AliasV : AliasVals) {
      if (!AliasV || !AliasV->getType()->isPointerTy() || !pag->hasValueNode(AliasV))
        continue;
      const NodeBS &PtsA = pta->getPts(pag->getValueNode(AliasV));
      for (auto it = PtsV.begin(); it != PtsV.end(); ++it)
        if (PtsA.test(*it))
          return true;
    }
    return false;
  };

  // 逐个候选释放调用检查：free 后若被 kill/重绑且返回值与目标不别名，则视为替换
  for (const Instruction *FI : *CandFrees) {
    const auto *CB = dyn_cast_or_null<CallBase>(FI);
    if (!CB)
      continue;
    bool HasAliasArg = false;
    for (const Value *Arg : CB->args()) {
      if (isValueAlias(Arg, AliasVals)) { HasAliasArg = true; break; }
    }
    if (!HasAliasArg)
      continue;
    if (!(SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB) ||
          DPP::isWrapperDeallocCall(CB) ||
          DPP::isDeallocFunc(getCalledFuncNameStatic(CB)) ||
          isDeallocCallStatic(CB)))
      continue;

    struct Frame {
      const BasicBlock *BB;
      const Instruction *Start;
      bool Killed;
    };
    llvm::SmallVector<Frame, 16> WL;
    SmallPtrSet<const BasicBlock*, 32> Visited;
    const BasicBlock *StartBB = CB->getParent();
    const Instruction *StartInst = CB->getNextNode();
    WL.push_back({StartBB, StartInst, false});

    while (!WL.empty()) {
      Frame Fr = WL.pop_back_val();
      const BasicBlock *BB = Fr.BB;
      const Instruction *Inst = Fr.Start ? Fr.Start : (BB->empty() ? nullptr : &BB->front());
      bool Killed = Fr.Killed;
      for (; Inst; Inst = Inst->getNextNode()) {
        if (const auto *SI = dyn_cast<StoreInst>(Inst)) {
          if (isKillStore(Inst, AliasVals, AliasSlots))
            Killed = true;
        }
        if (!Killed && usesAlias(Inst, AliasVals, AliasSlots))
          goto NextFrame; // 未 kill 前再次使用，视为非替换
        if (const auto *RI = dyn_cast<ReturnInst>(Inst)) {
          const Value *RetV = RI->getReturnValue();
          if (!RetV)
            goto NextFrame;
          if (isNullLike(RetV))
            return true;
          if (Killed || !ptsIntersects(RetV))
            return true; // 返回值不别名目标，视为替换
          goto NextFrame;
        }
      }
      if (const Instruction *TI = BB->getTerminator()) {
        for (unsigned i = 0, e = TI->getNumSuccessors(); i != e; ++i) {
          const BasicBlock *Succ = TI->getSuccessor(i);
          if (!Succ)
            continue;
          if (Visited.insert(Succ).second) {
            const Instruction *SuccStart = Succ->empty() ? nullptr : &Succ->front();
            WL.push_back({Succ, SuccStart, Killed});
          }
        }
      }
    NextFrame:
      continue;
    }
  }

  return false;
}

const Loop* DPPRule11G::getInnermostLoop(const Instruction *I, const LoopInfo &LI) const {
  return I ? LI.getLoopFor(I->getParent()) : nullptr;
}

// 保守判定 After 是否可能出现在 Before 之后。
static bool occursAfterInCFG(const Instruction *Before, const Instruction *After,
                             const DominatorTree &DT, const LoopInfo &LI) {
  if (!Before || !After || Before == After)
    return false;
  const BasicBlock *BB1 = Before->getParent();
  const BasicBlock *BB2 = After->getParent();
  if (!BB1 || !BB2)
    return false;
  if (BB1 == BB2)
    return Before->comesBefore(After);

  const Loop *L1 = LI.getLoopFor(BB1);
  const Loop *L2 = LI.getLoopFor(BB2);
  const Loop *Scope = nullptr;
  if (L1 && L2) {
    if (L1 == L2)
      Scope = L1;
    else if (L1->contains(BB2))
      Scope = L1;
    else if (L2->contains(BB1))
      Scope = L2;
    else
      return false; // 不在同一/嵌套循环，认为无回边
  } else if (L1 && !L1->contains(BB2)) {
    return false;
  } else if (L2 && !L2->contains(BB1)) {
    return false;
  }

  llvm::SmallVector<const BasicBlock*, 32> WL;
  SmallPtrSet<const BasicBlock*, 32> Visited;
  WL.push_back(BB1);
  Visited.insert(BB1);

  while (!WL.empty()) {
    const BasicBlock *Cur = WL.pop_back_val();
    if (Cur == BB2)
      return true;
    const Instruction *TI = Cur->getTerminator();
    if (!TI)
      continue;
    for (unsigned i = 0, e = TI->getNumSuccessors(); i < e; ++i) {
      const BasicBlock *Succ = TI->getSuccessor(i);
      if (!Succ)
        continue;
      if (Scope && !Scope->contains(Succ))
        continue;
      if (Visited.insert(Succ).second)
        WL.push_back(Succ);
    }
  }
  return false;
}


DPPRule11G::PtrLifespan
DPPRule11G::collectPtrLifespan(const Instruction *AllocI,
                               PAG *pag, FlowSensitive *pta, SVFG *svfg,
                               ContextDDA *CtxDDA,
                               const DataLayout &DL,
                               FunctionAnalysisManager &FAMgr,
                               const DenseMap<const Instruction*, const StmtSVFGNode*> *InstSVFGMap) const {
  PtrLifespan LS;
  if (!AllocI || !pag || !pta)
    return LS;

  FuncSet ScopedFuncs;
  if (const Function *RootF = AllocI->getFunction())
    ScopedFuncs.insert(RootF);

  // 目标对象集合：用于过滤 load/返回值是否真的指向当前分配
  SetVector<SVF::NodeID> TargetObjs;
  if (pag->hasValueNode(AllocI)) {
    SVF::NodeID vId = pag->getValueNode(AllocI);
    const NodeBS &pts = pta->getPts(vId);
    for (auto it = pts.begin(); it != pts.end(); ++it)
      TargetObjs.insert(*it);
  }

  struct WorkItem {
    const Value *V = nullptr;
    const Instruction *StartI = nullptr;
    bool IsAddr = false;
  };
  struct WorkItemKey {
    const Value *V = nullptr;
    const Instruction *StartI = nullptr;
    bool IsAddr = false;
  };
  struct WorkItemKeyInfo {
    static inline WorkItemKey getEmptyKey() {
      return {reinterpret_cast<const Value*>(~0ULL),
              reinterpret_cast<const Instruction*>(~0ULL), false};
    }
    static inline WorkItemKey getTombstoneKey() {
      return {reinterpret_cast<const Value*>(~1ULL),
              reinterpret_cast<const Instruction*>(~1ULL), true};
    }
    static unsigned getHashValue(const WorkItemKey &K) {
      return hash_combine(K.V, K.StartI, K.IsAddr);
    }
    static bool isEqual(const WorkItemKey &LHS, const WorkItemKey &RHS) {
      return LHS.V == RHS.V && LHS.StartI == RHS.StartI && LHS.IsAddr == RHS.IsAddr;
    }
  };

  SmallVector<WorkItem, 64> PtrWL;
  SmallVector<WorkItem, 64> AddrWL;
  SetVector<const Value*> TrackedAddrs;
  SetVector<const Value*> ExternalSlots;
  DenseMap<const Function*, SmallVector<unsigned, 4>> ParamEscapes;
  SmallPtrSet<const Instruction*, 32> SeenUse, SeenFree;
  DenseSet<WorkItemKey, WorkItemKeyInfo> SeenWork;

  struct AddrKey {
    const Value *Base = nullptr;
    bool OffsetKnown = false;
    int64_t Offset = 0;
  };
  struct AddrKeyLess {
    bool operator()(const AddrKey &A, const AddrKey &B) const {
      if (A.Base != B.Base)
        return A.Base < B.Base;
      if (A.OffsetKnown != B.OffsetKnown)
        return A.OffsetKnown < B.OffsetKnown;
      return A.Offset < B.Offset;
    }
  };
  std::set<AddrKey, AddrKeyLess> TrackedAddrKeys;
  std::map<AddrKey, const Instruction*, AddrKeyLess> SlotActiveStart;

  auto getAddrKey = [&](const Value *Addr) -> AddrKey {
    AddrKey K;
    if (!Addr || !Addr->getType()->isPointerTy())
      return K;
    const Value *Base = Addr->stripPointerCasts();
    const GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(Addr);
    if (GEP) {
      Base = GEP->getPointerOperand()->stripPointerCasts();
      APInt Off(DL.getIndexSizeInBits(GEP->getPointerAddressSpace()), 0);
      if (GEP->accumulateConstantOffset(DL, Off)) {
        K.OffsetKnown = true;
        K.Offset = Off.getSExtValue();
      } else if (const Function *F = GEP->getFunction()) {
        auto &SE = FAMgr.getResult<ScalarEvolutionAnalysis>(*const_cast<Function*>(F));
        const SCEV *S = SE.getSCEV(const_cast<GetElementPtrInst*>(GEP));
        if (const auto *SC = dyn_cast<SCEVConstant>(S)) {
          K.OffsetKnown = true;
          K.Offset = SC->getAPInt().getSExtValue();
        }
      }
    }
    K.Base = Base;
    return K;
  };

  auto addrKeyAlias = [&](const AddrKey &A, const AddrKey &B) -> bool {
    if (A.Base == nullptr || B.Base == nullptr)
      return false;
    if (A.Base != B.Base)
      return false;
    if (A.OffsetKnown && B.OffsetKnown)
      return A.Offset == B.Offset;
    // 任一未知则保守认为同基址别名
    return true;
  };

  auto stripSlotBase = [&](const Value *V) -> const Value* {
    if (!V)
      return nullptr;
    const Value *Base = V->stripPointerCasts();
    if (const auto *GEP = dyn_cast<GetElementPtrInst>(Base))
      Base = GEP->getPointerOperand()->stripPointerCasts();
    return Base;
  };

  auto markExternalSlotRoot = [&](const Value *V) {
    const Value *Base = stripSlotBase(V);
    if (!Base)
      return;
    if (!isa<Argument>(Base) && !isa<GlobalValue>(Base))
      return;
    ExternalSlots.insert(V);
    ExternalSlots.insert(Base);
  };

  auto isSlotParamType = [&](Type *Ty) -> bool {
    if (!Ty || !Ty->isPointerTy())
      return false;
    auto *PT = dyn_cast<PointerType>(Ty);
    if (!PT)
      return false;
    Type *ElemTy = PT->getElementType();
    return ElemTy && ElemTy->isPointerTy();
  };

  auto allowUseAfterStart = [&](const Instruction *StartI,
                                const Instruction *UseI) -> bool {
    if (!StartI || !UseI)
      return true;
    const Function *F = StartI->getFunction();
    if (!F || F != UseI->getFunction())
      return true;
    auto &LI = FAMgr.getResult<LoopAnalysis>(*const_cast<Function*>(F));
    auto &DT = FAMgr.getResult<DominatorTreeAnalysis>(*const_cast<Function*>(F));
    return occursAfterInCFG(StartI, UseI, DT, LI);
  };

  auto setSlotActive = [&](const Value *Slot, const Instruction *StartI) {
    if (!Slot || !StartI)
      return;
    AddrKey K = getAddrKey(Slot);
    if (!K.Base)
      return;
    SlotActiveStart[K] = StartI;
  };

  auto clearSlotActive = [&](const Value *Slot) {
    AddrKey K = getAddrKey(Slot);
    if (!K.Base)
      return;
    for (auto It = SlotActiveStart.begin(); It != SlotActiveStart.end();) {
      if (addrKeyAlias(It->first, K))
        It = SlotActiveStart.erase(It);
      else
        ++It;
    }
  };

  auto getSlotStartForUse = [&](const Value *Slot,
                                const Instruction *UseI) -> const Instruction* {
    if (!Slot)
      return nullptr;
    AddrKey K = getAddrKey(Slot);
    if (!K.Base)
      return nullptr;
    for (const auto &E : SlotActiveStart) {
      if (!addrKeyAlias(E.first, K))
        continue;
      const Instruction *Start = E.second;
      if (!Start)
        continue;
      if (UseI && !allowUseAfterStart(Start, UseI))
        continue;
      return Start;
    }
    return nullptr;
  };

  auto enqueuePtr = [&](const Value *Ptr, const Instruction *StartI = nullptr) {
    if (!Ptr || !Ptr->getType()->isPointerTy())
      return;
    WorkItemKey Key{Ptr, StartI, false};
    if (!SeenWork.insert(Key).second)
      return;
    PtrWL.push_back({Ptr, StartI, false});
    LS.Ptrs.insert(Ptr);
  };

  auto enqueueAddr = [&](const Value *Addr, const Instruction *StartI = nullptr) {
    if (!Addr || !Addr->getType()->isPointerTy())
      return;
    WorkItemKey Key{Addr, StartI, true};
    if (!SeenWork.insert(Key).second)
      return;
    AddrWL.push_back({Addr, StartI, true});
    TrackedAddrs.insert(Addr);
    AddrKey K = getAddrKey(Addr);
    bool Exists = false;
    for (const auto &E : TrackedAddrKeys)
      if (addrKeyAlias(E, K)) {
        Exists = true;
        break;
      }
    if (!Exists)
      TrackedAddrKeys.insert(K);
  };

  auto samePtr = [&](const Value *A, const Value *B) -> bool {
    if (A == B) return true;
    const Value *SA = A ? A->stripPointerCasts() : nullptr;
    const Value *SB = B ? B->stripPointerCasts() : nullptr;
    return SA && SA == SB;
  };

  auto isPtrAlias = [&](const Value *V) -> bool {
    if (!V || !V->getType()->isPointerTy())
      return false;
    if (LS.Ptrs.count(V) || LS.Ptrs.count(V->stripPointerCasts()))
      return true;
    return false;
  };

  auto addrAlias = [&](const Value *A, const Value *B) -> bool {
    if (!A || !B || !A->getType()->isPointerTy() || !B->getType()->isPointerTy())
      return false;
    if (samePtr(A, B))
      return true;
    auto baseOf = [](const Value *V) -> const Value* {
      if (!V) return nullptr;
      if (const auto *G = dyn_cast<GetElementPtrInst>(V))
        return G->getPointerOperand()->stripPointerCasts();
      return V->stripPointerCasts();
    };
    const Value *BaseA = baseOf(A);
    const Value *BaseB = baseOf(B);
    if (BaseA && BaseB && BaseA == BaseB)
      return true;
    if (CtxDDA && pag->hasValueNode(A) && pag->hasValueNode(B)) {
      ContextCond Cond;
      CxtVar VarA(Cond, pag->getValueNode(A));
      CxtVar VarB(Cond, pag->getValueNode(B));
      const CxtPtSet &PtsA = CtxDDA->computeDDAPts(VarA);
      const CxtPtSet &PtsB = CtxDDA->computeDDAPts(VarB);
      for (auto ItA = PtsA.begin(); ItA != PtsA.end(); ++ItA)
        for (auto ItB = PtsB.begin(); ItB != PtsB.end(); ++ItB)
          if (ItA->get_id() == ItB->get_id())
            return true;
    } else if (pag->hasValueNode(A) && pag->hasValueNode(B)) {
      const NodeBS &PtsA = pta->getPts(pag->getValueNode(A));
      const NodeBS &PtsB = pta->getPts(pag->getValueNode(B));
      for (auto it = PtsA.begin(); it != PtsA.end(); ++it)
        if (PtsB.test(*it))
          return true;
    }
    return false;
  };

  auto isAddrTracked = [&](const Value *Addr) -> bool {
    if (!Addr || !Addr->getType()->isPointerTy())
      return false;
    AddrKey K = getAddrKey(Addr);
    for (const auto &E : TrackedAddrKeys)
      if (addrKeyAlias(E, K))
        return true;
    for (const Value *T : TrackedAddrs)
      if (addrAlias(Addr, T))
        return true;
    return false;
  };

  auto ptrIntersectsTarget = [&](const Value *V) -> bool {
    if (!V || !V->getType()->isPointerTy() || TargetObjs.empty())
      return false;
    if (!pag->hasValueNode(V))
      return false;
    if (CtxDDA) {
      ContextCond Cond;
      CxtVar Var(Cond, pag->getValueNode(V));
      const CxtPtSet &Pts = CtxDDA->computeDDAPts(Var);
      for (auto It = Pts.begin(); It != Pts.end(); ++It)
        if (TargetObjs.count(It->get_id()))
          return true;
      return false;
    }
    const NodeBS &Pts = pta->getPts(pag->getValueNode(V));
    for (auto it = Pts.begin(); it != Pts.end(); ++it)
      if (TargetObjs.count(*it))
        return true;
    return false;
  };

  auto recordEscapingArg = [&](const Argument *SeedArg) {
    if (!SeedArg)
      return;
    SmallVector<const Argument*, 8> Worklist;
    Worklist.push_back(SeedArg);
    while (!Worklist.empty()) {
      const Argument *Arg = Worklist.pop_back_val();
      const Function *F = Arg->getParent();
      if (!F || F->isDeclaration())
        continue;
      unsigned ArgNo = Arg->getArgNo();
      auto &Args = ParamEscapes[F];
      bool Seen = false;
      for (unsigned Existing : Args) {
        if (Existing == ArgNo) {
          Seen = true;
          break;
        }
      }
      if (Seen)
        continue;
      Args.push_back(ArgNo);

      const bool ArgIsSlot = isSlotParamType(Arg->getType());
      for (const User *CallerU : F->users()) {
        const CallBase *CB = dyn_cast<CallBase>(CallerU);
        if (!CB)
          continue;
        if (const Function *CallerF = CB->getFunction())
          ScopedFuncs.insert(CallerF);
        if (ArgNo >= CB->arg_size())
          continue;
        const Value *Actual = CB->getArgOperand(ArgNo);
        if (!Actual || !Actual->getType()->isPointerTy())
          continue;
        if (ArgIsSlot) {
          enqueueAddr(Actual, CB);
          setSlotActive(Actual, CB);
          const Value *ActualBase = stripSlotBase(Actual);
          if (ActualBase && (isa<Argument>(ActualBase) || isa<GlobalValue>(ActualBase)))
            markExternalSlotRoot(Actual);
          if (const auto *ActualArg = dyn_cast_or_null<Argument>(ActualBase))
            Worklist.push_back(ActualArg);
        } else {
          enqueuePtr(Actual, CB);
        }
      }
    }
  };

  auto recordParamEscapeForStore = [&](const Value *Dst, const Function *F) {
    if (!Dst || !F || !pag || !pta)
      return;
    if (!Dst->getType()->isPointerTy())
      return;
    const Value *Base = stripSlotBase(Dst);
    if (!Base || !pag->hasValueNode(Base))
      return;
    const NodeBS &PtsDst = pta->getPts(pag->getValueNode(Base));
    if (PtsDst.empty())
      return;
    for (const Argument &Arg : F->args()) {
      if (!Arg.getType()->isPointerTy())
        continue;
      if (!isSlotParamType(Arg.getType()))
        continue;
      if (!pag->hasValueNode(&Arg))
        continue;
      const NodeBS &PtsArg = pta->getPts(pag->getValueNode(&Arg));
      bool Intersects = false;
      for (auto It = PtsArg.begin(); It != PtsArg.end(); ++It) {
        if (PtsDst.test(*It)) {
          Intersects = true;
          break;
        }
      }
      if (!Intersects)
        continue;
      recordEscapingArg(&Arg);
    }
  };

  auto propagateStoreViaSVFG = [&](const StoreInst *SI, const Instruction *StartI) {
    if (!svfg || !pag || !SI)
      return;
    const bool DebugStore = EnableRule11ContainerDebug &&
                            SI->getFunction() &&
                            SI->getFunction()->getName().contains("vector");
    if (DebugStore) {
      errs() << "[DPP11][svfg] store in " << SI->getFunction()->getName()
             << ": " << *SI << "\n";
    }
    const SVFGNode *Def = nullptr;
    if (InstSVFGMap) {
      auto It = InstSVFGMap->find(SI);
      if (It != InstSVFGMap->end())
        Def = It->second;
    }
    if (!Def)
      return;
    SmallPtrSet<const SVFGNode*, 32> Visited;
    SmallVector<const SVFGNode*, 16> Worklist;
    Worklist.push_back(Def);
    Visited.insert(Def);
    while (!Worklist.empty()) {
      const SVFGNode *N = Worklist.pop_back_val();
      for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End; ++It) {
        const SVFGEdge *E = *It;
        if (!E)
          continue;
        if (!SVFUtil::isa<IndirectSVFGEdge>(E))
          continue;
        const SVFGNode *Dst = E->getDstNode();
        if (!Dst || !Visited.insert(Dst).second)
          continue;
        if (SVFUtil::isa<IntraMSSAPHISVFGNode>(Dst) ||
            SVFUtil::isa<InterMSSAPHISVFGNode>(Dst)) {
          Worklist.push_back(Dst);
          continue;
        }
        if (const auto *Stmt = dyn_cast<StmtSVFGNode>(Dst)) {
          const Instruction *Inst = dyn_cast_or_null<Instruction>(Stmt->getInst());
          if (const auto *LI = dyn_cast_or_null<LoadInst>(Inst)) {
            if (!LI->getType()->isPointerTy())
              continue;
            if (ptrIntersectsTarget(LI)) {
              if (SeenUse.insert(LI).second)
                LS.Uses.push_back(LI);
              enqueuePtr(LI, StartI);
              enqueueAddr(LI->getPointerOperand(), StartI);
              if (isSlotParamType(LI->getType()))
                enqueueAddr(LI, StartI);
              if (EnableRule11ContainerDebug) {
                const Function *LF = LI->getFunction();
                if (DebugStore || (LF && LF->getName().contains("vector"))|| (LF && LF->getName().contains("allocator"))|| (LF && LF->getName().contains("construct"))) {
                  errs() << "  -> load in "
                         << (LF ? LF->getName() : "<null>")
                         << ": " << *LI << "\n";
                }
              }
            }
          }
        }
      }
    }
  };

  enqueuePtr(AllocI, AllocI);//原来是nullptr，也许应该将AllocI插入StartI？

  auto handlePtrWork = [&](const WorkItem &Item) {
    const Value *Cur = Item.V;
    const Instruction *StartI = Item.StartI;
    if (!Cur)
      return;
    for (const User *U : Cur->users()) {
      const Instruction *Inst = dyn_cast<Instruction>(U);
      if (!Inst)
        continue;
      if (isCallerKnownAlloc(Inst->getFunction()))
        continue;
      if (!allowUseAfterStart(StartI, Inst)) {
        const CallBase *CB = dyn_cast<CallBase>(Inst);
        if (!CB || Inst != StartI)
          continue;
        const Function *Callee = CB->getCalledFunction();
        bool IsAllocOrFree = false;
        if (Callee && (isCallerKnownAlloc(Callee) || isCallerKnownDealloc(Callee)))
          IsAllocOrFree = true;
        if (!IsAllocOrFree && (isAllocCall(CB) || isDeallocCall(CB)))
          IsAllocOrFree = true;
        if (IsAllocOrFree)
          continue;
      }

      if (const BitCastInst *BC = dyn_cast<BitCastInst>(Inst)) {
        enqueuePtr(BC, StartI);
        continue;
      }
      if (const PHINode *PHI = dyn_cast<PHINode>(Inst)) {
        enqueuePtr(PHI, StartI);
        continue;
      }
      if (const SelectInst *Sel = dyn_cast<SelectInst>(Inst)) {
        enqueuePtr(Sel, StartI);
        continue;
      }
      if (const GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(Inst)) {
        if (SeenUse.insert(Inst).second)
          LS.Uses.push_back(Inst);
        continue;
      }
      if (const LoadInst *LI = dyn_cast<LoadInst>(Inst)) {
        if (SeenUse.insert(Inst).second)
          LS.Uses.push_back(Inst);
        if (isAddrTracked(LI->getPointerOperand()) ||
            addrAlias(LI->getPointerOperand(), Cur)) {
          if (ptrIntersectsTarget(LI))
            enqueuePtr(LI, StartI);
        }
        continue;
      }
      if (const StoreInst *SI = dyn_cast<StoreInst>(Inst)) {
        if (SeenUse.insert(Inst).second)
          LS.Uses.push_back(Inst);
        const Value *Stored = SI->getValueOperand();
        const bool StoredAlias = Stored && Stored->getType()->isPointerTy() &&
                                 (isPtrAlias(Stored) || ptrIntersectsTarget(Stored));
        if (StoredAlias) {
          const Value *Dst = SI->getPointerOperand();
          setSlotActive(Dst, SI);
          enqueueAddr(Dst, SI);
          recordParamEscapeForStore(Dst, Inst->getFunction());
          propagateStoreViaSVFG(SI, SI);
        }
        continue;
      }
      if (const CallBase *CB = dyn_cast<CallBase>(Inst)) {
        bool HasPtrAliasArg = false;
        bool HasAddrAliasArg = false;
        for (auto &Arg : CB->args()) {
          if (isPtrAlias(Arg) || ptrIntersectsTarget(Arg))
            HasPtrAliasArg = true;
          if (isAddrTracked(Arg))
            HasAddrAliasArg = true;
          if (HasPtrAliasArg && HasAddrAliasArg)
            break;
        }
        bool IsDealloc = (DPP::isWrapperDeallocCall(CB) ||
                          DPP::isDeallocFunc(getCalledFuncName(CB)) ||
                          SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB)) &&
                         isDeallocCall(CB);
        if (HasPtrAliasArg && IsDealloc) {
          if (SeenFree.insert(Inst).second)
            LS.Frees.push_back(Inst);
          continue;
        } else {
          if ((HasPtrAliasArg || HasAddrAliasArg) && SeenUse.insert(Inst).second)
            LS.Uses.push_back(Inst);
        }

        if (HasPtrAliasArg || HasAddrAliasArg) {
          if (const Function *Callee = CB->getCalledFunction()) {
            if (!isCallerKnownAlloc(Callee) && !isCallerKnownDealloc(Callee)) {
              if (!Callee->isDeclaration())
                ScopedFuncs.insert(Callee);
              auto ParamIt = Callee->arg_begin();
              auto ParamEnd = Callee->arg_end();
              for (auto ArgIt = CB->arg_begin(); ArgIt != CB->arg_end() && ParamIt != ParamEnd; ++ArgIt, ++ParamIt) {
                Value *ArgV = ArgIt->get();
                if (!ArgV || !ArgV->getType()->isPointerTy())
                  continue;
                if (!isPtrAlias(ArgV) && !ptrIntersectsTarget(ArgV) && !isAddrTracked(ArgV))
                  continue;
                if (isSlotParamType(ParamIt->getType())) {
                  setSlotActive(&*ParamIt, CB);//如果是函数内，不要跨函数，则考虑加入队列时第二参数全部nullptr？
                  enqueueAddr(&*ParamIt, CB);
                } else {
                  enqueuePtr(&*ParamIt, CB);
                }
              }
            }
          }
          if (CB->getType()->isPointerTy() && !isAllocCall(CB) && !isDeallocCall(CB))
            enqueuePtr(CB, CB);
        }
        continue;
      }
      if (const ReturnInst *RI = dyn_cast<ReturnInst>(Inst)) {
        const Value *RetV = RI->getReturnValue();
        if (RetV && RetV->getType()->isPointerTy() &&
            (isPtrAlias(RetV) || ptrIntersectsTarget(RetV))) {
          if (const Function *Parent = RI->getFunction()) {
            if (!isCallerKnownAlloc(Parent)) {
              for (const User *CallerU : Parent->users()) {
                if (const CallBase *Caller = dyn_cast<CallBase>(CallerU)) {
                  if (const Function *CallerF = Caller->getFunction()) {
                    ScopedFuncs.insert(CallerF);
                    if (Caller->getType()->isPointerTy() && !isAllocCall(Caller))
                      enqueuePtr(Caller, Caller);
                  }
                }
              }
            }
          }
        }
        continue;
      }
    }
  };

  auto handleAddrWork = [&](const WorkItem &Item) {
    const Value *Addr = Item.V;
    const Instruction *StartI = Item.StartI;
    if (!Addr)
      return;
    const Instruction *DefaultStart = StartI;
    if (!DefaultStart)
      DefaultStart = getSlotStartForUse(Addr, nullptr);
    for (const User *U : Addr->users()) {
      const Instruction *Inst = dyn_cast<Instruction>(U);
      if (!Inst)
        continue;
      const Instruction *UseStart = DefaultStart;
      if (!UseStart)
        UseStart = getSlotStartForUse(Addr, Inst);
      if (!UseStart)
        continue;
      if (!allowUseAfterStart(UseStart, Inst)) {
        const CallBase *CB = dyn_cast<CallBase>(Inst);
        if (!CB || Inst != UseStart)
          continue;
        const Function *Callee = CB->getCalledFunction();
        bool IsAllocOrFree = false;
        if (Callee && (isCallerKnownAlloc(Callee) || isCallerKnownDealloc(Callee)))
          IsAllocOrFree = true;
        if (!IsAllocOrFree && (isAllocCall(CB) || isDeallocCall(CB)))
          IsAllocOrFree = true;
        if (IsAllocOrFree)
          continue;
      }

      if (const BitCastInst *BC = dyn_cast<BitCastInst>(Inst)) {
        enqueueAddr(BC, UseStart);
        continue;
      }
      if (const PHINode *PHI = dyn_cast<PHINode>(Inst)) {
        enqueueAddr(PHI, UseStart);
        continue;
      }
      if (const SelectInst *Sel = dyn_cast<SelectInst>(Inst)) {
        enqueueAddr(Sel, UseStart);
        continue;
      }
      if (const GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(Inst)) {
        enqueueAddr(GEP, UseStart);
        continue;
      }
      if (const CallBase *CB = dyn_cast<CallBase>(Inst)) {
        bool HasAddrAliasArg = false;
        for (const Value *Arg : CB->args()) {
          if (!Arg || !Arg->getType()->isPointerTy())
            continue;
          if (isAddrTracked(Arg) || addrAlias(Arg, Addr)) {
            HasAddrAliasArg = true;
            break;
          }
        }
        if (!HasAddrAliasArg)
          continue;
        if (SeenUse.insert(Inst).second)
          LS.Uses.push_back(Inst);

        if (const Function *Callee = CB->getCalledFunction()) {
          if (!isCallerKnownAlloc(Callee) && !isCallerKnownDealloc(Callee)) {
            if (!Callee->isDeclaration())
              ScopedFuncs.insert(Callee);
            auto ParamIt = Callee->arg_begin();
            auto ParamEnd = Callee->arg_end();
            for (auto ArgIt = CB->arg_begin(); ArgIt != CB->arg_end() && ParamIt != ParamEnd; ++ArgIt, ++ParamIt) {
              Value *ArgV = ArgIt->get();
              if (!ArgV || !ArgV->getType()->isPointerTy())
                continue;
              if (!isAddrTracked(ArgV) && !addrAlias(ArgV, Addr))
                continue;
              if (isSlotParamType(ParamIt->getType())){
                setSlotActive(&*ParamIt, CB);
                enqueueAddr(&*ParamIt, CB);
              }else{
                enqueuePtr(&*ParamIt, CB);
              }
            }
          }
        }
        continue;
      }
      if (const StoreInst *SI = dyn_cast<StoreInst>(Inst)) {
        const Value *Dst = SI->getPointerOperand();
        const Value *Val = SI->getValueOperand();
        const bool DstHit = Dst && (isAddrTracked(Dst) || addrAlias(Dst, Addr));
        const bool ValHit = Val && Val->getType()->isPointerTy() &&
                            (isAddrTracked(Val) || addrAlias(Val, Addr));
        if (DstHit) {
          if (SeenUse.insert(Inst).second)
            LS.Uses.push_back(Inst);
          if (Val && Val->getType()->isPointerTy()) {
            const bool IsTargetPtr = isPtrAlias(Val) || ptrIntersectsTarget(Val);
            if (isSlotParamType(Val->getType()))
              enqueueAddr(Val, UseStart);
            else
              enqueuePtr(Val, UseStart);
            if (IsTargetPtr) {
              setSlotActive(Dst, SI);
              enqueueAddr(Dst, SI);
              propagateStoreViaSVFG(SI, SI);
            } else {
              clearSlotActive(Dst);
            }
          } else {
            clearSlotActive(Dst);
          }
        } else if (ValHit && Dst) {
          if (SeenUse.insert(Inst).second)
            LS.Uses.push_back(Inst);
          const Instruction *ValStart = getSlotStartForUse(Val, Inst);
          if (ValStart) {
            setSlotActive(Dst, SI);
            enqueueAddr(Dst, SI);
          }
        }
        continue;
      }
      if (const LoadInst *LI = dyn_cast<LoadInst>(Inst)) {
        if (isAddrTracked(LI->getPointerOperand()) ||
            addrAlias(LI->getPointerOperand(), Addr)) {
          if (SeenUse.insert(Inst).second)
            LS.Uses.push_back(Inst);
          enqueuePtr(LI, UseStart);
          if (isSlotParamType(LI->getType()))
            enqueueAddr(LI, UseStart);
        }
        continue;
      }
    }
  };

  while (!PtrWL.empty() || !AddrWL.empty()) {
    if (!PtrWL.empty()) {
      WorkItem Item = PtrWL.pop_back_val();
      handlePtrWork(Item);
      continue;
    }
    WorkItem Item = AddrWL.pop_back_val();
    handleAddrWork(Item);
  }

  for (const Value *Addr : TrackedAddrs) {
    LS.Slots.insert(Addr);
    if (const Value *Base = Addr ? Addr->stripPointerCasts() : nullptr)
      LS.Slots.insert(Base);
    if (const auto *GEP = dyn_cast<GetElementPtrInst>(Addr))
      LS.Slots.insert(GEP->getPointerOperand()->stripPointerCasts());
  }
  for (const Value *Ext : ExternalSlots)
    LS.ExternalSlots.insert(Ext);

  AllocScopeCache[AllocI] = ScopedFuncs;
  return LS;
}

// run 中接入 PTA 别名（保留原 IR 扩展作为补充）
DPPRule11G::Result DPPRule11G::run(Module &M, AnalysisManager<Module> &AM) {
  Result R{};
  auto &SVFRes = AM.getResult<SVFInitPass>(M);
  PAG *pag = SVFRes.SVFParams.pag;
  SVFG *svfg = SVFRes.SVFParams.svfg;
  FlowSensitive *pta = static_cast<FlowSensitive*>(svfg->getPTA());
  DDAClient *ddaClient = SVFRes.SVFParams.dda;
  std::unique_ptr<ContextDDA> OwnedCtxDDA;
  ContextDDA *CtxDDA = nullptr;
  if (EnableRule11ContextDDA && pag && ddaClient) {
    OwnedCtxDDA = std::make_unique<ContextDDA>(pag, ddaClient);
    OwnedCtxDDA->initialize();
    CtxDDA = OwnedCtxDDA.get();
  }

  ///const auto &TaintedInfo = AM.getResult<DPPRule1G>(M);///先不需要污点信息

  AllocInfoMap AllocAliases;
  collectAllAllocationSites(M, AllocAliases);

  auto &FAMgr = AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();

  // 预先识别所有已知的释放函数（不包括包装函数，仅底层 free/delete）
  SetVector<const Function*> KnownDeallocFuncs;
  for (Function &Fn : M) {
    if (Fn.isDeclaration())
      continue;
    if (DPP::isKnownDeallocFunction(Fn.getName()))
        KnownDeallocFuncs.insert(&Fn);
  }

  SmallVector<DPPTraceLifespan, 32> RiskLifespans;

  for (auto &KV : AllocAliases) {
    const Instruction *AllocInst = KV.first;
    const Function *AllocFunc = AllocInst->getFunction();
    if (!AllocFunc || AllocFunc->isDeclaration()) continue;

    // 1. 前向生命周期收集（默认使用 ContextDDA 精化）
    PtrLifespan LS = collectPtrLifespan(AllocInst, pag, pta, svfg, CtxDDA, M.getDataLayout(), FAMgr, &SVFRes.SVFParams.InstToSVFG);
    //for (const Instruction *I : KV.second) LS.Ptrs.insert(I);
    SetVector<const Value*> AliasVals = LS.Ptrs;

    SetVector<const Value*> AliasQueryVals = AliasVals;
    for (const Value *V : AliasVals)
      if (const Value *Base = V ? V->stripPointerCasts() : nullptr)
        AliasQueryVals.insert(Base);

    SetVector<const Value*> AliasSlots = LS.Slots;
    SetVector<const Value*> AliasSlotQueryVals = AliasSlots;
    for (const Value *V : AliasSlots) {
      if (const Value *Base = V ? V->stripPointerCasts() : nullptr)
        AliasSlotQueryVals.insert(Base);
      if (const auto *GEP = dyn_cast<GetElementPtrInst>(V))
        AliasSlotQueryVals.insert(GEP->getPointerOperand()->stripPointerCasts());
    }
    for (const Value *V : LS.ExternalSlots) {
      AliasSlots.insert(V);
      AliasSlotQueryVals.insert(V);
      if (const Value *Base = V ? V->stripPointerCasts() : nullptr)
        AliasSlotQueryVals.insert(Base);
    }

    // 2. 按函数分桶的候选集（来自 collectPtrLifespan），后续仅在这些函数中判定
    DenseMap<const Function*, SmallVector<const Instruction*, 8>> UsesByFunc, FreesByFunc;
    for (const Instruction *I : LS.Uses)
      if (const Function *Fn = I ? I->getFunction() : nullptr)
        UsesByFunc[Fn].push_back(I);
    for (const Instruction *I : LS.Frees)
      if (const Function *Fn = I ? I->getFunction() : nullptr)
        FreesByFunc[Fn].push_back(I);

    SetVector<const Function*> RelatedFuncs;
    for (auto &KV : UsesByFunc)
      if (KV.first) RelatedFuncs.insert(KV.first);
    for (auto &KV : FreesByFunc)
      if (KV.first) RelatedFuncs.insert(KV.first);

    // 3. 计算 ReleasingFuncs (不动点迭代)，候选仅来自 collectPtrLifespan 桶
    // 识别哪些函数会释放该指针（直接释放 或 调用了释放函数）
    SetVector<const Function*> ReleasingFuncs;
    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (const Function *F : RelatedFuncs) {
        if (ReleasingFuncs.count(F)) continue;
        if (isCallerKnownDealloc(F)) continue; // 包装函数本身不视为释放源，防止内部误报，但调用它的地方视为释放

        bool F_Frees = false;
        auto ItUF = UsesByFunc.find(F);
        if (ItUF != UsesByFunc.end()) {
          for (const Instruction *I : ItUF->second) {
            if (const CallBase *CB = dyn_cast<CallBase>(I)) {
              bool HasAliasArg = false;
              for (const Value *Arg : CB->args()) {
                if (isValueAlias(Arg, AliasQueryVals)) {
                  HasAliasArg = true;
                  break;
                }
              }
              if (!HasAliasArg) continue;
              // 情况A: 直接调用底层释放函数
              if ((DPP::isWrapperDeallocCall(CB) ||
                   DPP::isDeallocFunc(getCalledFuncNameStatic(CB)) ||
                   SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB)) && isDeallocCallStatic(CB)) {
                F_Frees = true;
                break;
              }
              // 情况B: 调用了已知的 ReleasingFunc
              if (const Function *Callee = CB->getCalledFunction()) {
                if (ReleasingFuncs.count(Callee)) {
                  F_Frees = true;
                  break;
                }
              }
            }
          }
        }
        if (!F_Frees) {
          auto ItFF = FreesByFunc.find(F);
          if (ItFF != FreesByFunc.end()) {
            for (const Instruction *I : ItFF->second) {
              if (const CallBase *CB = dyn_cast<CallBase>(I)) {
                bool HasAliasArg = false;
                for (const Value *Arg : CB->args()) {
                  if (isValueAlias(Arg, AliasQueryVals)) {
                    HasAliasArg = true;
                    break;
                  }
                }
                if (!HasAliasArg) continue;
                if ((DPP::isWrapperDeallocCall(CB) ||
                     DPP::isDeallocFunc(getCalledFuncNameStatic(CB)) ||
                     SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB)) && isDeallocCallStatic(CB)) {
                  F_Frees = true;
                  break;
                }
              }
            }
          }
        }

        const SmallVector<const Instruction*, 8> *CandFrees = nullptr;
        const SmallVector<const Instruction*, 8> *CallerStores = nullptr;
        auto ItFF2 = FreesByFunc.find(F);
        if (ItFF2 != FreesByFunc.end())
          CandFrees = &ItFF2->second;
        auto ItUses2 = UsesByFunc.find(F);
        if (ItUses2 != UsesByFunc.end())
          CallerStores = &ItUses2->second; // 粗略使用 Uses 集合作为返回值存储的候选
        if (F_Frees && !isReplacementWrapperFunc(F, AliasQueryVals, AliasSlotQueryVals, pta, pag, CandFrees, CallerStores)) {
          ReleasingFuncs.insert(F);
          Changed = true;
        }
      }
    }

    // 4. 逐函数分析风险
    bool GlobalVuln = false;
    SmallVector<const Instruction*, 32> AllUses, AllFrees;

    for (const Function *F : RelatedFuncs) {
      if (isCallerKnownDealloc(F)) continue; // 跳过释放包装函数内部
      if (!F || F->isDeclaration() || F->empty()) continue; // 无函数体无法进行循环/支配分析

      auto &nF = const_cast<Function&>(*F);
      auto &LI = FAMgr.getResult<LoopAnalysis>(nF);
      auto &DT = FAMgr.getResult<DominatorTreeAnalysis>(nF);

      // 收集本函数内的 Use, Free, ReleasingCall, Escape（候选来源于 collectPtrLifespan）
      SmallVector<const Instruction*, 16> LocalUses;
      SmallVector<const Instruction*, 8> LocalDirectFrees;
      SmallVector<const CallBase*, 8> LocalReleasingCalls;
      SmallVector<const Instruction*, 8> LocalEscapes;
      SmallPtrSet<const Instruction*, 32> UseSet, FreeSet, RelSet, EscSet;

      auto isExternalSlotValue = [&](const Value *V) -> bool {
        if (!V)
          return false;
        const Value *Base = V->stripPointerCasts();
        if (LS.ExternalSlots.count(V) || (Base && LS.ExternalSlots.count(Base)))
          return true;
        return false;
      };

      auto classifyInst = [&](const Instruction *I) {
        if (!I) return;
        bool IsAliasRelated = false;
        // TODO: point-sensitive alias check to avoid rebinding混淆
        if (isValueAlias(I, AliasQueryVals)) IsAliasRelated = true;
        for (const Value *Op : I->operands())
          if (isValueAlias(Op, AliasQueryVals) || isValueAlias(Op, AliasSlotQueryVals)) {
            IsAliasRelated = true;
            break;
          }
        if (!IsAliasRelated) return;

        if (const CallBase *CB = dyn_cast<CallBase>(I)) {
          bool HasAliasArg = false;
          for (const Value *Arg : CB->args())
            if (isValueAlias(Arg, AliasQueryVals) || isValueAlias(Arg, AliasSlotQueryVals)) {
              HasAliasArg = true;
              break;
            }
          if (!HasAliasArg) return;

          if ((DPP::isWrapperDeallocCall(CB) ||
               DPP::isDeallocFunc(getCalledFuncName(CB)) ||
               SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB)) && isDeallocCall(CB)) {
            if (FreeSet.insert(CB).second)
              LocalDirectFrees.push_back(CB);
          } else if (const Function *Callee = CB->getCalledFunction()) {
            if (ReleasingFuncs.count(Callee)) {
              if (RelSet.insert(CB).second)
                LocalReleasingCalls.push_back(CB);
            } else {
              if (UseSet.insert(I).second)
                LocalUses.push_back(I);
            }
          } else {
            if (UseSet.insert(I).second)
              LocalUses.push_back(I); // 间接调用保守视为 Use
          }
        } else if (const auto *RI = dyn_cast<ReturnInst>(I)) {
          if (isReturnAliasOfPointer(RI, AliasQueryVals))
            if (EscSet.insert(I).second)
              LocalEscapes.push_back(I);
        } else if (const StoreInst *SI = dyn_cast<StoreInst>(I)) {
          // 如果将别名存入全局变量，视为逃逸
          if (isValueAlias(SI->getValueOperand(), AliasQueryVals)) {
            if (isa<GlobalValue>(SI->getPointerOperand()->stripPointerCasts()) ||
                isExternalSlotValue(SI->getPointerOperand())) {
              if (EscSet.insert(I).second)
                LocalEscapes.push_back(I);
            } else {
              if (UseSet.insert(I).second)
                LocalUses.push_back(I);
            }
          }
        } else if (isa<LoadInst>(I) || isa<GetElementPtrInst>(I) || isa<MemIntrinsic>(I)) {
          if (UseSet.insert(I).second)
            LocalUses.push_back(I);
        }
      };

      DenseMap<const Function*, SmallVector<const Instruction*, 8>>::iterator ItUses = UsesByFunc.find(F);
      if (ItUses != UsesByFunc.end())
        for (const Instruction *I : ItUses->second)
          classifyInst(I);
      DenseMap<const Function*, SmallVector<const Instruction*, 8>>::iterator ItFrees = FreesByFunc.find(F);
      if (ItFrees != FreesByFunc.end())
        for (const Instruction *I : ItFrees->second)
          classifyInst(I);

      AllUses.append(LocalUses.begin(), LocalUses.end());
      AllFrees.append(LocalDirectFrees.begin(), LocalDirectFrees.end());
      for(auto *C : LocalReleasingCalls) {AllFrees.push_back(C);LocalUses.push_back(C);}//func中有一个free，这里会导致func被算入free
      LocalUses.append(LocalDirectFrees.begin(), LocalDirectFrees.end());

      // 区分 Safe Free 和 Dangerous Free
      SmallVector<const Instruction*, 8> DangerousFrees;
      // 所有的 ReleasingCall 默认视为 Dangerous (因为调用返回后继续执行)
      // 除非该 Call 之后紧接 Ret (类似 SafeFree 逻辑，但对 Call 而言)
      // 这里简化处理：如果 ReleasingCall 后有 Use，则必然是风险。

      auto escapeReachableFromFree = [&](const Instruction *FreeI) -> bool {
        for (const Instruction *Esc : LocalEscapes)
          if (occursAfterInCFG(FreeI, Esc, DT, LI))
            return true;
        return false;
      };

      for (const Instruction *FreeI : LocalDirectFrees) {
        const bool EscapesAfterFree = escapeReachableFromFree(FreeI);
        if (!isLocalSafeFree(FreeI, AliasQueryVals, AliasSlotQueryVals, EscapesAfterFree))
          DangerousFrees.push_back(FreeI);
      }

      bool LocalVuln = false;

      // 规则 1: Dangerous Free -> Use/Free/ReleasingCall
      for (const Instruction *DF : DangerousFrees) {
        for (const Instruction *U : LocalUses)//localUse和localfree都要可达。
          if (occursAfterInCFG(DF, U, DT, LI)) {
            // 若 Use 是 kill store（覆盖为非别名/空），视为已 kill，跳过
            if (isKillStore(U, AliasQueryVals, AliasSlotQueryVals))
              continue;
            const BasicBlock *PredBB = DF ? DF->getParent() : nullptr;
            if (!killedOnPredPathByNull(DF, U) &&
                !killedOnPathByStore(DF, U, AliasQueryVals, AliasSlotQueryVals) &&
                !killedOnCFGPath(DF, U, AliasQueryVals, AliasSlotQueryVals) &&
                !(isa<ReturnInst>(U) && killedByReturnValue(U, AliasQueryVals, PredBB))) {
              LocalVuln = true;
              break;
            }
          }
        
        if (!LocalVuln) for (const Instruction *F2 : LocalDirectFrees) if (DF != F2 && occursAfterInCFG(DF, F2, DT, LI)) { LocalVuln = true; break; }
        if (!LocalVuln) for (const CallBase *RC : LocalReleasingCalls) if (occursAfterInCFG(DF, RC, DT, LI)) { LocalVuln = true; break; }
        if (LocalVuln) break;
      }

      // 规则 2: Releasing Call -> Use/Free/ReleasingCall (调用返回后的 UAF)
      if (!LocalVuln) {
        for (const CallBase *RC : LocalReleasingCalls) {
          for (const Instruction *U : LocalUses)
            if (occursAfterInCFG(RC, U, DT, LI)) {
              if (isKillStore(U, AliasQueryVals, AliasSlotQueryVals))
                continue;
              const BasicBlock *PredBB = RC ? RC->getParent() : nullptr;
              if (!killedOnPredPathByNull(RC, U) &&
                  !killedOnPathByStore(RC, U, AliasQueryVals, AliasSlotQueryVals) &&
                  !killedOnCFGPath(RC, U, AliasQueryVals, AliasSlotQueryVals) &&
                  !(isa<ReturnInst>(U) && killedByReturnValue(U, AliasQueryVals, PredBB))) {
                LocalVuln = true;
                break;
              }
            }
          if (!LocalVuln) for (const Instruction *F2 : LocalDirectFrees) if (occursAfterInCFG(RC, F2, DT, LI)) { LocalVuln = true; break; }
          if (!LocalVuln) for (const CallBase *RC2 : LocalReleasingCalls) if (RC != RC2 && occursAfterInCFG(RC, RC2, DT, LI)) { LocalVuln = true; break; }
          if (LocalVuln) break;
        }
      }

      auto escapeKilledBeforeUse = [&](const Instruction *Esc,
                                       const Instruction *U) -> bool {
        if (!Esc || !U)
          return false;
        const BasicBlock *PredBB = Esc ? Esc->getParent() : nullptr;
        return killedOnPredPathByNull(Esc, U) ||
               killedOnPathByStore(Esc, U, AliasQueryVals, AliasSlotQueryVals) ||
               killedOnCFGPath(Esc, U, AliasQueryVals, AliasSlotQueryVals) ||
               (isa<ReturnInst>(U) && killedByReturnValue(U, AliasQueryVals, PredBB));
      };

      // 规则 3: Escape -> Free/ReleasingCall (逃逸后被释放)
      if (!LocalVuln) {
        for (const Instruction *Esc : LocalEscapes) {
          // 注意：ReturnInst 之后通常不可达，除非是 Store 逃逸
          if (isa<ReturnInst>(Esc)) continue; 
          for (const Instruction *F2 : LocalDirectFrees) {
            if (!occursAfterInCFG(Esc, F2, DT, LI))
              continue;
            if (escapeKilledBeforeUse(Esc, F2))
              continue;
            LocalVuln = true;
            break;
          }
          if (!LocalVuln) {
            for (const CallBase *RC : LocalReleasingCalls) {
              if (!occursAfterInCFG(Esc, RC, DT, LI))
                continue;
              if (escapeKilledBeforeUse(Esc, RC))
                continue;
              LocalVuln = true;
              break;
            }
          }
          if (LocalVuln) break;
        }
      }

      if (LocalVuln) GlobalVuln = true;
    }

    if (GlobalVuln) {
      R.PrioritizedPtrMap.try_emplace(AllocInst, 1);

      DPPTraceLifespan LSOut;
      LSOut.Alloc = AllocInst;
      LSOut.Uses.append(AllUses.begin(), AllUses.end());
      LSOut.Frees.append(AllFrees.begin(), AllFrees.end());
      RiskLifespans.push_back(std::move(LSOut));

      SmallVector<const Instruction*, 32> RelatedInsts;
      RelatedInsts.push_back(AllocInst);
      RelatedInsts.append(AllUses.begin(), AllUses.end());
      RelatedInsts.append(AllFrees.begin(), AllFrees.end());

      SetVector<const Function*> UniqueFuncs;
      SmallVector<std::pair<const Instruction *, const Function *>, 8> InstFuncOrder;
      SetVector<const BasicBlock*> UniqueBlocks;

      for (const Instruction *Inst : RelatedInsts) {
        if (!Inst) continue;
        if (const BasicBlock *BB = Inst->getParent()) UniqueBlocks.insert(BB);
        if (const Function *Fn = Inst->getFunction()) {
            UniqueFuncs.insert(Fn);
            InstFuncOrder.emplace_back(Inst, Fn);
        }
      }

      errs() << "堆分配函数：" << *AllocInst << "  use数量|free数量：" << AllUses.size() << "|" << AllFrees.size() << "\n";
      errs() << "  Functions(" << UniqueFuncs.size() << "):";
      for (const auto &Entry : InstFuncOrder)
        errs() << *Entry.first << " 位于(" << Entry.second->getName() << ")\t";
      errs() << "\n  BasicBlocks:" << UniqueBlocks.size() << "\n------------------------------\n";
    }
  }

  if (OwnedCtxDDA)
    OwnedCtxDDA->finalize();

  if (!RiskLifespans.empty())
    dppTraceInstrumentLifespans(M, RiskLifespans);
  return R;
}

raw_ostream &DPPRule11GResult::print(raw_ostream &OS) const {
  OS << "Prioritized data objects by Rule11:\n";
  for (auto &P : PrioritizedPtrMap)
    OS << *P.getFirst() << " score=" << P.getSecond() << "\n";
  return OS;
}
