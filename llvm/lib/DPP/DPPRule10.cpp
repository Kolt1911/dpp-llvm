#include "llvm/DPP/DPPRule10.h"
#include "llvm/DPP/DPPRule1.h"
#include "llvm/DPP/SVFInitPass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/LineIterator.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <array>
#include <utility>

#include "Graphs/PAG.h"
#include "SVF-FE/LLVMUtil.h"
#include "WPA/Andersen.h"
#include "SABER/LeakChecker.h"
//这个本来想做cxtdda的，但自己编写的cxt敏感（rule11）似乎可以，就先搁置了
/*
FlowSensitive::createFSWPA 和 ContextDDA/FlowDDA 属于两个层次的指针分析：

FlowSensitive WPA 是离线（whole-program）分析，跑完之后你得到一个 PointerAnalysis*，可以拿它的 getPts()、getRevPts()、getPTACallGraph() 来用，还能用来构建 SVFG。
ContextDDA / FlowDDA 是按需分析，需要你提供 DDAClient 的 Query 集，调用 initialize()→answerQueries()→finalize() 得到特定 Node 的 points-to。
它们可以共存的方式很简单：公用同一个 PAG，但各自实例化：
SVFModule *svfModule = LLVMModuleSet::getLLVMModuleSet()->buildSVFModule(M);
PAGBuilder builder;
PAG *pag = builder.build(svfModule);

// 1) WPA (流敏) 构造/运行
FlowSensitive *fspta = FlowSensitive::createFSWPA(pag);
SVFG *svfg = SVFGBuilder().buildFullSVFGWithoutOPT(fspta);

// 2) DDA 查询
auto *client = new DDAClient(svfModule);
client->setQuery(pag->getValueNode(SomeValue));
client->initialise(svfModule);

PointerAnalysis *cxtDDA = new ContextDDA(pag, client);
cxtDDA->initialize();
client->answerQueries(cxtDDA);
cxtDDA->finalize();
const PointsTo &pts = cxtDDA->getPts(q);
for (NodeID obj : pts)
    outs() << "ptr may point to obj " << obj << "\n";
*/
using namespace llvm;
using namespace llvm::DPP;
using namespace SVF;

AnalysisKey DPPRule10G::Key;
const char DPPRule10G::RuleName[] = "DPPRule10G";



bool DPPRule10G::isCallerKnownAlloc(const Function *F) const {
  if (!F)
    return false;
  //initializeAllocNameCache();
  llvm::StringRef Name = F->getName();
  return DPP::isKnownAllocFunction(Name);
  //if (Name.empty())
  //  return false;
  //return KnownAllocNames.contains(Name) || matchesBuiltinNewPrefix(Name);
}

bool DPPRule10G::isAllocFunc(StringRef CalleeName, const Function *Caller) const {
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

bool DPPRule10G::isAllocCall(const CallBase *CB) const {
  if (!CB)
    return false;
  StringRef Name = getCalledFuncName(CB);
  const Function *Caller = CB->getFunction();
  if (isAllocFunc(Name, Caller))
    return true;
  if (SaberCheckerAPI::getCheckerAPI()->isMemAlloc(CB))
    return !isCallerKnownAlloc(Caller);
  return false;
}

void DPPRule10G::collectAllAllocationSites(Module &M, AllocInfoMap &AllocAliases) {
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    for (Instruction &I : instructions(F)) {
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        if (!isAllocCall(CB))
          continue;
        InstSet &S = AllocAliases[CB];
        if (S.empty())
          expandPointerAliases(CB, S);
      }
    }
  }
}

void DPPRule10G::expandPointerAliases(const Instruction *Start, InstSet &AliasSet) {
  SmallVector<const Value*, 16> WL{Start};
  DenseSet<const Value*> Visited;
  while (!WL.empty()) {
    const Value *V = WL.pop_back_val();
    if (!Visited.insert(V).second) continue;

    if (const Instruction *I = dyn_cast<Instruction>(V))
      AliasSet.insert(I);

    for (const User *U : V->users()) {
      if (const BitCastInst *BC = dyn_cast<BitCastInst>(U))
        WL.push_back(BC);
      else if (const PHINode *PHI = dyn_cast<PHINode>(U))
        WL.push_back(PHI);
      else if (const SelectInst *Sel = dyn_cast<SelectInst>(U))
        WL.push_back(Sel);
      else if (const GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(U))
        WL.push_back(GEP);
      else if (const CallBase *CB = dyn_cast<CallBase>(U)) {
        // 作为参数传递也视为别名使用
        WL.push_back(CB);//TODO: 函数逃逸和传出
      }
    }
  }
}

StringRef DPPRule10G::getCalledFuncName(const CallBase *CB) const {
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


bool DPPRule10G::isTaintedInst(const Instruction *I,
                               const DPPRule1G::Result &TaintedInfo,
                               PAG *pag, SVFG *svfg) const {
  if (!I) return false;
  // 仅用 DPPRule1 收集的污点 Value，避免访问 SVFG Def 映射
  if (TaintedInfo.isValueTainted(I)) return true;
  for (const Value *Op : I->operands())
    if (TaintedInfo.isValueTainted(Op)) return true;
  return false;
}

const Loop* DPPRule10G::getInnermostLoop(const Instruction *I, const LoopInfo &LI) const {
  return I ? LI.getLoopFor(I->getParent()) : nullptr;
}

bool DPPRule10G::rule3DoubleFree(ArrayRef<const Instruction*> Frees,
                                 const DPPRule1G::Result &TaintedInfo,
                                 PAG *pag, SVFG *svfg,
                                 const DominatorTree &DT) const {
  if (Frees.size() < 2) return false;
  // 同路径或支配关系
  for (size_t i=0;i<Frees.size();++i)
    for (size_t j=i+1;j<Frees.size();++j) {
      const BasicBlock *B1 = Frees[i]->getParent();
      const BasicBlock *B2 = Frees[j]->getParent();
      if (B1==B2 || DT.dominates(B1,B2) || DT.dominates(B2,B1))
        return true;
    }
  // 污点分支
  unsigned taintCnt=0;
  for (auto *FI : Frees)
    if (isTaintedInst(FI,TaintedInfo,pag,svfg)) ++taintCnt;
  return taintCnt >= 2;
}

bool DPPRule10G::rule2UAF(ArrayRef<const Instruction*> Uses,
                          ArrayRef<const Instruction*> Frees,
                          const DPPRule1G::Result &TaintedInfo,
                          PAG *pag, SVFG *svfg,
                          const DominatorTree &DT) const {
  if (Frees.empty()) return false;
  for (auto *F : Frees) {
    for (auto *U : Uses) {
      const BasicBlock *FB = F->getParent();
      const BasicBlock *UB = U->getParent();
      bool after=false;
      if (FB==UB) {
        if (F->comesBefore(U)) after=true;
      } else if (DT.dominates(FB,UB)) after=true;
      if (after) {
        if (isTaintedInst(F,TaintedInfo,pag,svfg) ||
            isTaintedInst(U,TaintedInfo,pag,svfg))
          return true;
      }
    }
  }
  return false;
}

bool DPPRule10G::rule1LoopPattern(const Instruction *AllocI,
                                  ArrayRef<const Instruction*> Uses,
                                  ArrayRef<const Instruction*> Frees,
                                  const LoopInfo &LI,
                                  const DPPRule1G::Result &TaintedInfo,
                                  PAG *pag, SVFG *svfg) const {
  if (!AllocI || Frees.empty()) return false;
  const Loop *L = getInnermostLoop(AllocI, LI);
  if (!L) return false;
  bool hasLoopUse=false, hasLoopFree=false;
  for (auto *U:Uses) if (getInnermostLoop(U,LI)==L) { hasLoopUse=true; break; }
  for (auto *F:Frees) if (getInnermostLoop(F,LI)==L) { hasLoopFree=true; break; }
  if (!hasLoopUse && !hasLoopFree) return false;
  if (isTaintedInst(AllocI,TaintedInfo,pag,svfg)) return true;
  for (auto *U:Uses) if (isTaintedInst(U,TaintedInfo,pag,svfg)) return true;
  for (auto *F:Frees) if (isTaintedInst(F,TaintedInfo,pag,svfg)) return true;
  return false;
}

// 基于 PAG/PTA 的跨函数别名收集
DenseSet<const Value*>
DPPRule10G::buildPTAAliasesForAlloc(const Instruction *AllocI,
                                    PAG *pag, AndersenWaveDiff *pta) const {
DenseSet<const Value*> AliasVals;
  if (!AllocI || !pag || !pta) return AliasVals;

  // 1) 取分配返回值的 value-node
  SVF::NodeID valNid = pag->getValueNode(AllocI);
  // 2) 取其 points-to 的对象集合（PointsTo 可迭代）
  auto objPts = pta->getPts(valNid);
  SmallVector<SVF::NodeID, 8> objIds;
  for (auto it = objPts.begin(); it != objPts.end(); ++it)
    objIds.push_back(*it);
  // 4) worklist：从 AllocI 出发沿指针前向传播，发现别名再加入
  SmallVector<const Value*, 16> WL;
  DenseSet<const Value*> VisitedVals;
  DenseSet<SVF::NodeID> KnownObjs(objIds.begin(), objIds.end());

  auto mergePtsFrom = [&](const Value *Ptr) {
    if (!Ptr || !Ptr->getType()->isPointerTy())
      return;
    if (!pag->hasValueNode(Ptr))
      return;
    SVF::NodeID vId = pag->getValueNode(Ptr);
    const NodeBS &pts = pta->getPts(vId);
    for (auto it = pts.begin(); it != pts.end(); ++it)
      KnownObjs.insert(*it);
  };

  auto intersectsKnownObjs = [&](const Value *Ptr) -> bool {
    if (!Ptr || !Ptr->getType()->isPointerTy())//每个都有个getType()->isPointerTy()，这相当于返回值是指针，但对于use来说，似乎不必要，反倒会减少use数量
      return false;
    if (!pag->hasValueNode(Ptr))
      return false;
    SVF::NodeID vId = pag->getValueNode(Ptr);
    const NodeBS &pts = pta->getPts(vId);
    for (auto it = pts.begin(); it != pts.end(); ++it)
      if (KnownObjs.count(*it))
        return true;
    return false;
  };

  auto enqueue = [&](const Value *Ptr) {
    if (!Ptr || !Ptr->getType()->isPointerTy())
      return;
    mergePtsFrom(Ptr);
    if (!VisitedVals.insert(Ptr).second)
      return;
    WL.push_back(Ptr);
    AliasVals.insert(Ptr);
  };

  enqueue(AllocI);

  while (!WL.empty()) {
    const Value *Cur = WL.pop_back_val();
    mergePtsFrom(Cur);

    for (const User *U : Cur->users()) {
      const Instruction *Inst = dyn_cast<Instruction>(U);
      if (!Inst)
        continue;
      if (isCallerKnownAlloc(Inst->getFunction()))
        continue;

      /*if (const BitCastInst *BC = dyn_cast<BitCastInst>(Inst)) {
        if (intersectsKnownObjs(BC) || intersectsKnownObjs(BC->getOperand(0)))
        enqueue(BC);//bitcast不需要，其必然不会单独出现。还会被误认为同一个指针
        continue;
      }*/
      if (const PHINode *PHI = dyn_cast<PHINode>(Inst)) {
        enqueue(PHI);
        continue;
      }
      if (const SelectInst *Sel = dyn_cast<SelectInst>(Inst)) {
        enqueue(Sel);
        continue;
      }
      if (const GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(Inst)) {
        enqueue(GEP);
        continue;
      }
      if (const LoadInst *LI = dyn_cast<LoadInst>(Inst)) {
        if (LI->getType()->isPointerTy() && intersectsKnownObjs(LI->getPointerOperand()))
          enqueue(LI);
        continue;
      }
      if (const StoreInst *SI = dyn_cast<StoreInst>(Inst)) {
        const Value *Stored = SI->getValueOperand();
        if (Stored && Stored->getType()->isPointerTy() && intersectsKnownObjs(Stored))
          enqueue(SI->getPointerOperand());
        continue;
      }
      if (const CallBase *CB = dyn_cast<CallBase>(Inst)) {
        if (CB->getType()->isPointerTy() && !isAllocCall(CB) && intersectsKnownObjs(CB))
          enqueue(CB);

        if (const Function *Callee = CB->getCalledFunction()) {
          if (!Callee->isDeclaration() && !isCallerKnownAlloc(Callee)) {
            auto ParamIt = Callee->arg_begin();
            auto ParamEnd = Callee->arg_end();
            for (auto ArgIt = CB->arg_begin(); ArgIt != CB->arg_end() && ParamIt != ParamEnd; ++ArgIt, ++ParamIt) {
              Value *ArgV = ArgIt->get();
              if (!ArgV || !ArgV->getType()->isPointerTy())
                continue;
              if (!intersectsKnownObjs(ArgV))
                continue;
              enqueue(&*ParamIt);
            }
          }
        }
        continue;
      }
      if (const ReturnInst *RI = dyn_cast<ReturnInst>(Inst)) {
        const Value *RetV = RI->getReturnValue();
        if (RetV && RetV->getType()->isPointerTy() && intersectsKnownObjs(RetV)) {
          if (const Function *Parent = RI->getFunction()) {
            if (!isCallerKnownAlloc(Parent)) {
              for (const User *CallerU : Parent->users())
                if (const CallBase *Caller = dyn_cast<CallBase>(CallerU))
                  if (Caller->getType()->isPointerTy() && !isAllocCall(Caller))
                    enqueue(Caller);
            }
          }
        }
        continue;
      }

      if (Inst->getType()->isPointerTy() && intersectsKnownObjs(Inst))
        enqueue(Inst);
    }
  }

  // 遍历 KnownObjs 时使用快照，避免在循环体内 enqueue/mergePtsFrom 修改 KnownObjs 导致迭代器失效
  SmallVector<SVF::NodeID, 32> ObjSnapshot;
  ObjSnapshot.reserve(KnownObjs.size());
  for (auto id : KnownObjs)
    ObjSnapshot.push_back(id);

  for (SVF::NodeID objId : ObjSnapshot) {
    const auto &rev = pta->getRevPts(objId);
    for (auto it = rev.begin(); it != rev.end(); ++it) {
      SVF::NodeID ptrId = *it;
      if (!pag->hasGNode(ptrId))
        continue;
      PAGNode *PtrNode = pag->getPAGNode(ptrId);
      if (!PtrNode || !PtrNode->hasValue())
        continue;
      const Value *V = PtrNode->getValue();
      if (!V || !V->getType()->isPointerTy())
        continue;
      if (const Instruction *VI = dyn_cast<Instruction>(V)) {
        if (isCallerKnownAlloc(VI->getFunction()))
          continue;
        if (const CallBase *CB = dyn_cast<CallBase>(VI))
          if (isAllocCall(CB))
            continue;
      } else if (const Argument *Arg = dyn_cast<Argument>(V)) {
        if (isCallerKnownAlloc(Arg->getParent()))
          continue;
      }
      enqueue(V);
    }

  return AliasVals;
}}




// FlowSensitive基于 PAG/PTA 的跨函数别名收集
DenseSet<const Value*>
DPPRule10G::buildPTAAliasesForAlloc(const Instruction *AllocI,
                                    PAG *pag, FlowSensitive *pta) const {
  DenseSet<const Value*> AliasVals;
  if (!AllocI || !pag || !pta) return AliasVals;

  // 1) 取分配返回值的 value-node
  SVF::NodeID valNid = pag->getValueNode(AllocI);
  // 2) 取其 points-to 的对象集合（PointsTo 可迭代）
  auto objPts = pta->getPts(valNid);
  SmallVector<SVF::NodeID, 8> objIds;
  for (auto it = objPts.begin(); it != objPts.end(); ++it)
    objIds.push_back(*it);

  // 把 alloc 本身加入别名基
  //AliasVals.insert(AllocI);

  // 3) 对每个对象，合并反向指针集合 revPts(ObjId) -> 指向该对象的“指针节点”
  /*
  for (SVF::NodeID oid : objIds) {
    const auto &rev = pta->getRevPts(oid); // NodeBS = SparseBitVector
    for (auto it = rev.begin(); it != rev.end(); ++it) {
      SVF::NodeID pid = *it;
      if (!pag->hasGNode(pid)) continue;
      PAGNode *p = pag->getPAGNode(pid);
      if (!p || !p->hasValue()) continue;
      if (const Value *V = p->getValue()) {
        // 如果该 Value 位于已知的堆分配包装函数中，则跳过（任何指令/参数都要检查）
        bool inKnownAllocFunc = false;
        if (const Instruction *VI = dyn_cast<Instruction>(V)) {
          if (const Function *VF = VI->getFunction())
            if (isCallerKnownAlloc(VF)) inKnownAllocFunc = true;
        } else if (const Argument *Arg = dyn_cast<Argument>(V)) {
          if (const Function *VF = Arg->getParent())
            if (isCallerKnownAlloc(VF)) inKnownAllocFunc = true;
        }
        if (inKnownAllocFunc)
          continue;

        // 如果这个 value 是一个分配调用（已知的 alloc wrapper / malloc 等），跳过它
        if (const Instruction *VI = dyn_cast<Instruction>(V)) {
          if (const CallBase *CB = dyn_cast<CallBase>(VI)) {
            if (!isAllocCall(CB)) continue;// 不是分配调用，才加入别名。这里的逻辑和判断alloccall的逻辑正好相反
          }
        }
        AliasVals.insert(V);
      }
    }
  }
  */
  // 4) worklist：从 AllocI 出发沿指针前向传播，发现别名再加入
  SmallVector<const Value*, 16> WL;
  DenseSet<const Value*> VisitedVals;
  DenseSet<SVF::NodeID> KnownObjs(objIds.begin(), objIds.end());

  auto mergePtsFrom = [&](const Value *Ptr) {
    if (!Ptr || !Ptr->getType()->isPointerTy())
      return;
    if (!pag->hasValueNode(Ptr))
      return;
    SVF::NodeID vId = pag->getValueNode(Ptr);
    const NodeBS &pts = pta->getPts(vId);
    for (auto it = pts.begin(); it != pts.end(); ++it)
      KnownObjs.insert(*it);
  };

  auto intersectsKnownObjs = [&](const Value *Ptr) -> bool {
    if (!Ptr || !Ptr->getType()->isPointerTy())//每个都有个getType()->isPointerTy()，这相当于返回值是指针，但对于use来说，似乎不必要，反倒会减少use数量
      return false;
    if (!pag->hasValueNode(Ptr))
      return false;
    SVF::NodeID vId = pag->getValueNode(Ptr);
    const NodeBS &pts = pta->getPts(vId);
    for (auto it = pts.begin(); it != pts.end(); ++it)
      if (KnownObjs.count(*it))
        return true;
    return false;
  };

  auto enqueue = [&](const Value *Ptr) {
    if (!Ptr || !Ptr->getType()->isPointerTy())
      return;
    mergePtsFrom(Ptr);
    if (!VisitedVals.insert(Ptr).second)
      return;
    WL.push_back(Ptr);
    AliasVals.insert(Ptr);
  };

  enqueue(AllocI);

  while (!WL.empty()) {
    const Value *Cur = WL.pop_back_val();
    mergePtsFrom(Cur);

    for (const User *U : Cur->users()) {
      const Instruction *Inst = dyn_cast<Instruction>(U);
      if (!Inst)
        continue;
      if (isCallerKnownAlloc(Inst->getFunction()))
        continue;

      /*if (const BitCastInst *BC = dyn_cast<BitCastInst>(Inst)) {
        if (intersectsKnownObjs(BC) || intersectsKnownObjs(BC->getOperand(0)))
        enqueue(BC);//bitcast不需要，其必然不会单独出现。还会被误认为同一个指针
        continue;
      }*/
      if (const PHINode *PHI = dyn_cast<PHINode>(Inst)) {
        enqueue(PHI);
        continue;
      }
      if (const SelectInst *Sel = dyn_cast<SelectInst>(Inst)) {
        enqueue(Sel);
        continue;
      }
      if (const GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(Inst)) {
        enqueue(GEP);
        continue;
      }
      if (const LoadInst *LI = dyn_cast<LoadInst>(Inst)) {//dyn_cast<PtrToLongInst>(Inst)
        if (LI->getType()->isPointerTy() && intersectsKnownObjs(LI->getPointerOperand()))
          enqueue(LI);
        continue;
      }
      if (const StoreInst *SI = dyn_cast<StoreInst>(Inst)) {
        const Value *Stored = SI->getValueOperand();
        if (Stored && Stored->getType()->isPointerTy() && intersectsKnownObjs(Stored))
          enqueue(SI->getPointerOperand());
        continue;
      }
      if (const CallBase *CB = dyn_cast<CallBase>(Inst)) {
        if (CB->getType()->isPointerTy() && !isAllocCall(CB) && intersectsKnownObjs(CB))
          enqueue(CB);

        if (const Function *Callee = CB->getCalledFunction()) {
          if (!Callee->isDeclaration() && !isCallerKnownAlloc(Callee)) {
            auto ParamIt = Callee->arg_begin();
            auto ParamEnd = Callee->arg_end();
            for (auto ArgIt = CB->arg_begin(); ArgIt != CB->arg_end() && ParamIt != ParamEnd; ++ArgIt, ++ParamIt) {
              Value *ArgV = ArgIt->get();
              if (!ArgV || !ArgV->getType()->isPointerTy())
                continue;
              if (!intersectsKnownObjs(ArgV))
                continue;
              enqueue(&*ParamIt);
            }
          }
        }
        continue;
      }
      if (const ReturnInst *RI = dyn_cast<ReturnInst>(Inst)) {
        const Value *RetV = RI->getReturnValue();
        if (RetV && RetV->getType()->isPointerTy() && intersectsKnownObjs(RetV)) {
          if (const Function *Parent = RI->getFunction()) {
            if (!isCallerKnownAlloc(Parent)) {
              for (const User *CallerU : Parent->users())
                if (const CallBase *Caller = dyn_cast<CallBase>(CallerU))
                  if (Caller->getType()->isPointerTy() && !isAllocCall(Caller))
                    enqueue(Caller);
            }
          }
        }
        continue;
      }

      if (Inst->getType()->isPointerTy() && intersectsKnownObjs(Inst))
        enqueue(Inst);
    }
  }

  // 遍历 KnownObjs 时使用快照，避免在循环体内 enqueue/mergePtsFrom 修改 KnownObjs 导致迭代器失效
  SmallVector<SVF::NodeID, 32> ObjSnapshot;
  ObjSnapshot.reserve(KnownObjs.size());
  for (auto id : KnownObjs)
    ObjSnapshot.push_back(id);

  for (SVF::NodeID objId : ObjSnapshot) {
    const auto &rev = pta->getRevPts(objId);
    for (auto it = rev.begin(); it != rev.end(); ++it) {
      SVF::NodeID ptrId = *it;
      if (!pag->hasGNode(ptrId))
        continue;
      PAGNode *PtrNode = pag->getPAGNode(ptrId);
      if (!PtrNode || !PtrNode->hasValue())
        continue;
      const Value *V = PtrNode->getValue();
      if (!V || !V->getType()->isPointerTy())
        continue;
      if (const Instruction *VI = dyn_cast<Instruction>(V)) {
        if (isCallerKnownAlloc(VI->getFunction()))
          continue;
        if (const CallBase *CB = dyn_cast<CallBase>(VI))
          if (isAllocCall(CB))
            continue;
      } else if (const Argument *Arg = dyn_cast<Argument>(V)) {
        if (isCallerKnownAlloc(Arg->getParent()))
          continue;
      }
      enqueue(V);
    }

  return AliasVals;
}}

// 从 Value* 集合收集 use/free
void DPPRule10G::collectUsesAndFreesFromValues(const DenseSet<const Value*> &AliasVals,
                                               SmallVectorImpl<const Instruction*> &Uses,
                                               SmallVectorImpl<const Instruction*> &Frees,
                                               PAG *pag,
                                               AndersenWaveDiff *pta) const {
  DenseSet<const Instruction*> SeenUse, SeenFree;
  if (AliasVals.empty() || !pag || !pta)
    return;

  DenseSet<const Value*> PointerVals;
  DenseSet<SVF::NodeID> TargetObjIds;

  auto addPointerVal = [&](const Value *Ptr) {
    if (!Ptr)
      return;
    PointerVals.insert(Ptr);
  };

  for (const Value *V : AliasVals) {
    addPointerVal(V);
    if (pag->hasValueNode(V)) {
      SVF::NodeID vNodeId = pag->getValueNode(V);
      const NodeBS &pts = pta->getPts(vNodeId);
      for (auto it = pts.begin(); it != pts.end(); ++it)
        TargetObjIds.insert(*it);
    }
  }

/*  for (SVF::NodeID objId : TargetObjIds) {
    const auto &rev = pta->getRevPts(objId);
    for (auto it = rev.begin(); it != rev.end(); ++it) {
      SVF::NodeID ptrId = *it;
      if (!pag->hasGNode(ptrId))
        continue;
      PAGNode *PtrNode = pag->getPAGNode(ptrId);
      if (!PtrNode || !PtrNode->hasValue())
        continue;
      addPointerVal(PtrNode->getValue());
    }
  }
*/
  auto handleUserInst = [&](const Instruction *UI) {
    const Function *UF = UI->getFunction();
    if (isCallerKnownAlloc(UF))
      return;

    if (const CallBase *CB = dyn_cast<CallBase>(UI)) {
      StringRef Name = getCalledFuncName(CB);
      if (!Name.empty() &&
          (DPP::isDeallocFunc(Name) || SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB))) {
        if (SeenFree.insert(UI).second)
          Frees.push_back(UI);
      } else {
        if (SeenUse.insert(UI).second)
          Uses.push_back(UI);
      }
      return;
    }

    if (isa<LoadInst>(UI) || isa<StoreInst>(UI) ||
        isa<GetElementPtrInst>(UI) || isa<MemIntrinsic>(UI)) {
      if (SeenUse.insert(UI).second)
        Uses.push_back(UI);
      return;
    }

    if (SeenUse.insert(UI).second)
      Uses.push_back(UI);
  };

  for (const Value *PtrVal : PointerVals) {
    if (!PtrVal)
      continue;

    if (const Instruction *PI = dyn_cast<Instruction>(PtrVal)) {
      if (isCallerKnownAlloc(PI->getFunction()))
        continue;
    } else if (const Argument *PA = dyn_cast<Argument>(PtrVal)) {
      if (isCallerKnownAlloc(PA->getParent()))
        continue;
    }

    for (const User *U : PtrVal->users()) {
      if (const Instruction *UI = dyn_cast<Instruction>(U))
        handleUserInst(UI);
    }
  }
}


//FlowSensitive
void DPPRule10G::collectUsesAndFreesFromValues(const DenseSet<const Value*> &AliasVals,
                                               SmallVectorImpl<const Instruction*> &Uses,
                                               SmallVectorImpl<const Instruction*> &Frees,
                                               PAG *pag,
                                               FlowSensitive *pta) const {
  DenseSet<const Instruction*> SeenUse, SeenFree;
  if (AliasVals.empty() || !pag || !pta)
    return;

  DenseSet<const Value*> PointerVals;
  DenseSet<SVF::NodeID> TargetObjIds;

  auto addPointerVal = [&](const Value *Ptr) {
    if (!Ptr)
      return;
    PointerVals.insert(Ptr);
  };

  for (const Value *V : AliasVals) {
    addPointerVal(V);
    if (pag->hasValueNode(V)) {
      SVF::NodeID vNodeId = pag->getValueNode(V);
      const NodeBS &pts = pta->getPts(vNodeId);
      for (auto it = pts.begin(); it != pts.end(); ++it)
        TargetObjIds.insert(*it);
    }
  }

/*  for (SVF::NodeID objId : TargetObjIds) {
    const auto &rev = pta->getRevPts(objId);
    for (auto it = rev.begin(); it != rev.end(); ++it) {
      SVF::NodeID ptrId = *it;
      if (!pag->hasGNode(ptrId))
        continue;
      PAGNode *PtrNode = pag->getPAGNode(ptrId);
      if (!PtrNode || !PtrNode->hasValue())
        continue;
      addPointerVal(PtrNode->getValue());
    }
  }
*/
  auto handleUserInst = [&](const Instruction *UI) {
    const Function *UF = UI->getFunction();
    if (isCallerKnownAlloc(UF))
      return;

    if (const CallBase *CB = dyn_cast<CallBase>(UI)) {
      StringRef Name = getCalledFuncName(CB);
      if (!Name.empty() &&
          (DPP::isDeallocFunc(Name) || SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB))) {
        if (SeenFree.insert(UI).second)
          Frees.push_back(UI);
      } else {
        if (SeenUse.insert(UI).second)
          Uses.push_back(UI);
      }
      return;
    }

    if (isa<LoadInst>(UI) || isa<StoreInst>(UI) ||
        isa<GetElementPtrInst>(UI) || isa<MemIntrinsic>(UI)) {
      if (SeenUse.insert(UI).second)
        Uses.push_back(UI);
      return;
    }

    if (SeenUse.insert(UI).second)
      Uses.push_back(UI);
  };

  for (const Value *PtrVal : PointerVals) {
    if (!PtrVal)
      continue;

    if (const Instruction *PI = dyn_cast<Instruction>(PtrVal)) {
      if (isCallerKnownAlloc(PI->getFunction()))
        continue;
    } else if (const Argument *PA = dyn_cast<Argument>(PtrVal)) {
      if (isCallerKnownAlloc(PA->getParent()))
        continue;
    }

    for (const User *U : PtrVal->users()) {
      if (const Instruction *UI = dyn_cast<Instruction>(U))
        handleUserInst(UI);
    }
  }
}


// run 中接入 PTA 别名（保留原 IR 扩展作为补充）
DPPRule10G::Result DPPRule10G::run(Module &M, AnalysisManager<Module> &AM) {
  Result R{};
  auto &SVFRes = AM.getResult<SVFInitPass>(M);
  PAG *pag = SVFRes.SVFParams.pag;
  SVFG *svfg = SVFRes.SVFParams.svfg;
  //AndersenWaveDiff *pta = static_cast<AndersenWaveDiff*>(svfg->getPTA());
  FlowSensitive *pta = static_cast<FlowSensitive*>(svfg->getPTA());

  const auto &TaintedInfo = AM.getResult<DPPRule1G>(M);

  AllocInfoMap AllocAliases;
  collectAllAllocationSites(M, AllocAliases);

  auto &FAMgr = AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();

  for (auto &KV : AllocAliases) {
    const Instruction *AllocInst = KV.first;
    const Function *F = AllocInst->getFunction();
    if (!F || F->isDeclaration()) continue;

    // 1) 基于 PTA 的跨函数别名
    DenseSet<const Value*> AliasVals = buildPTAAliasesForAlloc(AllocInst, pag, pta);
    // 2) 加入 IR 工作队列扩展到的别名（作为补充）
    for (const Instruction *I : KV.second) AliasVals.insert(I);

    SmallVector<const Instruction*,16> Uses;
    SmallVector<const Instruction*,8> Frees;
    collectUsesAndFreesFromValues(AliasVals, Uses, Frees, pag, pta);

    auto &nF = const_cast<Function&>(*F);
    auto &LI = FAMgr.getResult<LoopAnalysis>(nF);
    auto &DT = FAMgr.getResult<DominatorTreeAnalysis>(nF);

    bool vul = false;
    if (rule3DoubleFree(Frees, TaintedInfo, pag, svfg, DT)) vul = true;
    if (rule2UAF(Uses, Frees, TaintedInfo, pag, svfg, DT)) vul = true;
    if (rule1LoopPattern(AllocInst, Uses, Frees, LI, TaintedInfo, pag, svfg)) vul = true;

    if (vul) {
      R.PrioritizedPtrMap.try_emplace(AllocInst, 1);

      SmallVector<const Instruction*, 32> RelatedInsts;
      RelatedInsts.push_back(AllocInst);
      //RelatedInsts.append(Uses.begin(), Uses.end());
      RelatedInsts.append(Frees.begin(), Frees.end());

      DenseSet<const Function*> UniqueFuncs;
      SmallVector<const Function*, 8> FuncOrder;
      DenseSet<const BasicBlock*> UniqueBlocks;

      for (const Instruction *Inst : RelatedInsts) {
        if (!Inst)
          continue;
        if (const BasicBlock *BB = Inst->getParent())
          UniqueBlocks.insert(BB);
        if (const Function *Fn = Inst->getFunction())
          if (UniqueFuncs.insert(Fn).second)
            FuncOrder.push_back(Fn);
      }

      errs()<<"堆分配函数："<<*AllocInst<<"  use数量|free数量："<<Uses.size()<<"|"<<Frees.size()<<"\n";
      errs()<<"  Functions("<<UniqueFuncs.size()<<"):";
      for (const Function *Fn : FuncOrder)
        errs()<<" "<<Fn->getName();
      errs()<<"\n  BasicBlocks:"<<UniqueBlocks.size()<<"\n------------------------------\n";
    }
  }
  return R;
}

raw_ostream &DPPRule10GResult::print(raw_ostream &OS) const {
  OS << "Prioritized data objects by Rule10:\n";
  for (auto &P : PrioritizedPtrMap)
    OS << *P.getFirst() << " score=" << P.getSecond() << "\n";
  return OS;
}
