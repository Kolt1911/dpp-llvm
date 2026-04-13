//
// Created by salman on 3/8/21.
//

#include "llvm/DPP/DPPRule17.h"
#include "llvm/DPP/SVFInitPass.h"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <queue>
#include <string>
#include <utility>

#include "Graphs/PAG.h"
#include "Graphs/PTACallGraph.h"
#include "Graphs/SVFG.h"
#include "Graphs/SVFGNode.h"
#include "Graphs/VFGNode.h"
#include "SVF-FE/LLVMUtil.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace llvm::DPP;
using namespace SVF;

#define DEBUG_TYPE "DPPRule17"

AnalysisKey DPPRule17G::Key;
[[maybe_unused]] const char DPPRule17G::RuleName[] = "DPPRule17G";

namespace {

using EventKind = DPPRule17GResult::EventKind;
using ChainStep = DPPRule17GResult::CallChainStep;
using OriginCellBinding = DPPRule17GResult::EventRecord::OriginCellBinding;
using CellOriginMapTy = DenseMap<unsigned, llvm::SmallVector<unsigned, 4>>;

static const Value *stripSimpleCasts(const Value *V);
static const Value *getNodeValue(const VFGNode *Node);

/// 中文注释：flow状态（仅保存必要摘要，不保存路径）。
struct Rule17FlowState {
  enum class IncomingRole : uint8_t {
    Unknown = 0,
    StoreVal,
    StorePtr
  };
  enum class IncomingEdgeKind : uint8_t {
    Unknown = 0,
    IntraDirect,
    IntraIndirect,
    CallDirect,
    CallIndirect,
    RetDirect,
    RetIndirect,
    ThreadMHPIndirect
  };

  const VFGNode *Node = nullptr;
  // 中文注释：当前值流携带的堆来源（active origins）。
  llvm::SmallVector<unsigned, 4> ActiveOrigins;
  // 中文注释：内存槽位Cell -> 当前保存的堆来源集合。
  CellOriginMapTy CellToOrigins;
  // 中文注释：当前节点是经由哪类入边到达，用于store处做“边语义”判定。
  IncomingRole InRole = IncomingRole::Unknown;
  // 中文注释：当前入边类型（intra/call/ret/direct/indirect），用于语义机判定。
  IncomingEdgeKind InEdgeKind = IncomingEdgeKind::Unknown;
  unsigned PrevNodeId = 0;
  uint64_t ChainHash = 0;
  llvm::SmallVector<ChainStep, 8> Chain;
};

static bool hasID(ArrayRef<unsigned> IDs, unsigned ID) {
  for (unsigned CurID : IDs) {
    if (CurID == ID)
      return true;
  }
  return false;
}

static void addCellID(llvm::SmallVectorImpl<unsigned> &Cells, unsigned CellID) {
  if (CellID == 0)
    return;
  if (!hasID(Cells, CellID))
    Cells.push_back(CellID);
}

static void addOriginID(llvm::SmallVectorImpl<unsigned> &Origins, unsigned OriginID) {
  if (OriginID == 0)
    return;
  if (!hasID(Origins, OriginID))
    Origins.push_back(OriginID);
}

static void mergeOriginIDs(llvm::SmallVectorImpl<unsigned> &OutOrigins,
                           ArrayRef<unsigned> InOrigins) {
  for (unsigned OriginID : InOrigins)
    addOriginID(OutOrigins, OriginID);
}

static llvm::SmallVector<unsigned, 4>
collectOriginsForCells(const CellOriginMapTy &CellToOrigins,
                       ArrayRef<unsigned> CellIDs) {
  llvm::SmallVector<unsigned, 4> Origins;
  for (unsigned CellID : CellIDs) {
    auto It = CellToOrigins.find(CellID);
    if (It == CellToOrigins.end())
      continue;
    mergeOriginIDs(Origins, It->second);
  }
  return Origins;
}

static void removeID(llvm::SmallVectorImpl<unsigned> &IDs, unsigned ID) {
  if (ID == 0)
    return;
  for (size_t I = 0; I < IDs.size(); ++I) {
    if (IDs[I] != ID)
      continue;
    IDs.erase(IDs.begin() + I);
    return;
  }
}

/// 中文注释：是否开启RHS恢复调试日志（环境变量 DPP_RULE17_DEBUG_RHS=1）。
static bool isRule17RhsDebugEnabled() {
  static int Cached = -1;
  if (Cached != -1)
    return Cached == 1;
  const char *Env = std::getenv("DPP_RULE17_DEBUG_RHS");
  Cached = (Env && *Env && std::string(Env) != "0") ? 1 : 0;
  return Cached == 1;
}

static void printUIntList(raw_ostream &OS, ArrayRef<unsigned> IDs) {
  OS << "[";
  for (size_t I = 0; I < IDs.size(); ++I) {
    if (I)
      OS << ", ";
    OS << IDs[I];
  }
  OS << "]";
}

/// 中文注释：基于SVFG/PTA查询某个指针值的points-to对象集合。
static DenseSet<PAGNode *> getPointedObjectsByPtrValue(const Value *Ptr,
                                                       SVFG *Svfg) {
  DenseSet<PAGNode *> PointsToObjects;
  if (!Ptr || !Svfg)
    return PointsToObjects;

  PAG *Pag = Svfg->getPAG();
  if (!Pag || !Pag->hasValueNode(Ptr))
    return PointsToObjects;

  NodeID PNodeId = Pag->getValueNode(Ptr);
  const NodeBS &Pts = Svfg->getPTA()->getPts(PNodeId);
  for (unsigned Pt : Pts) {
    if (!Pag->hasGNode(Pt))
      continue;
    PAGNode *TargetObj = Pag->getPAGNode(Pt);
    if (TargetObj && TargetObj->hasValue())
      PointsToObjects.insert(TargetObj);
  }

  return PointsToObjects;
}

/// 中文注释：获取指针值的points-to对象集合（不过滤hasValue，用于字段级匹配）。
static DenseSet<PAGNode *> getPointedObjectsByPtrValueAll(const Value *Ptr,
                                                          SVFG *Svfg) {
  DenseSet<PAGNode *> PointsToObjects;
  if (!Ptr || !Svfg)
    return PointsToObjects;

  PAG *Pag = Svfg->getPAG();
  if (!Pag || !Pag->hasValueNode(Ptr))
    return PointsToObjects;

  NodeID PNodeId = Pag->getValueNode(Ptr);
  const NodeBS &Pts = Svfg->getPTA()->getPts(PNodeId);
  for (unsigned Pt : Pts) {
    if (!Pag->hasGNode(Pt))
      continue;
    PAGNode *TargetObj = Pag->getPAGNode(Pt);
    if (TargetObj && SVFUtil::isa<ObjPN>(TargetObj))
      PointsToObjects.insert(TargetObj);
  }

  return PointsToObjects;
}

/// 中文注释：判断两个points-to对象集合是否存在交集。
static bool hasPointsToIntersection(const DenseSet<PAGNode *> &A,
                                    const DenseSet<PAGNode *> &B) {
  if (A.empty() || B.empty())
    return false;
  const DenseSet<PAGNode *> *Small = &A;
  const DenseSet<PAGNode *> *Large = &B;
  if (Small->size() > Large->size())
    std::swap(Small, Large);
  for (PAGNode *Obj : *Small) {
    if (Large->count(Obj))
      return true;
  }
  return false;
}

/// 中文注释：按目标对象集合过滤alloc源；常用于free/kill事件的精确归因。
static llvm::SmallVector<unsigned, 4> filterAllocOriginsByTargetObjects(
    const DenseSet<PAGNode *> &TargetPts, ArrayRef<unsigned> AllocOriginIDs,
    SVFG *Svfg, DenseMap<unsigned, DenseSet<PAGNode *>> &OriginPtsCache) {
  llvm::SmallVector<unsigned, 4> Filtered;
  if (!Svfg || TargetPts.empty()) {
    for (unsigned OriginID : AllocOriginIDs)
      addOriginID(Filtered, OriginID);
    return Filtered;
  }

  for (unsigned OriginID : AllocOriginIDs) {
    DenseSet<PAGNode *> *OriginPtsPtr = nullptr;
    auto It = OriginPtsCache.find(OriginID);
    if (It == OriginPtsCache.end()) {
      DenseSet<PAGNode *> OriginPts;
      if (const VFGNode *OriginNode = Svfg->getSVFGNode(OriginID)) {
        const Value *OriginVal = stripSimpleCasts(getNodeValue(OriginNode));
        OriginPts = getPointedObjectsByPtrValue(OriginVal, Svfg);
      }
      auto Inserted = OriginPtsCache.try_emplace(OriginID, std::move(OriginPts));
      OriginPtsPtr = &Inserted.first->second;
    } else {
      OriginPtsPtr = &It->second;
    }

    if (!OriginPtsPtr)
      continue;
    if (hasPointsToIntersection(*OriginPtsPtr, TargetPts))
      addOriginID(Filtered, OriginID);
  }

  return Filtered;
}

/// 中文注释：槽位解析模式。
/// `Propagation`：值流传播态，允许经过栈槽位，避免首个store/跨语句传播被截断。
/// `Event`：事件展示态，可按需裁剪（当前保留原有“持久对象优先”行为）。
enum class CellResolveMode : uint8_t {
  Propagation = 0,
  Event
};

/// 中文注释：按模式判断一个对象节点是否允许作为槽位参与分析。
static bool isTrackedCellNode(const PAGNode *Node, CellResolveMode Mode) {
  const auto *Obj = SVFUtil::dyn_cast<ObjPN>(Node);
  if (!Obj)
    return false;
  const MemObj *Mem = Obj->getMemObj();
  if (!Mem)
    return false;
  if (Mem->isBlackHoleObj())
    return false;
  if (Mode == CellResolveMode::Propagation) {
    // 中文注释：传播阶段必须保留栈槽位，否则malloc首store常会直接丢失。
    return Mem->isHeap() || Mem->isGlobalObj() || Mem->isStaticObj() ||
           Mem->isStack();
  }
  return Mem->isHeap() || Mem->isGlobalObj() || Mem->isStaticObj();
}

/// 中文注释：从指针值解析其目标内存槽位Cell ID集合（优先字段对象，其次对象级）。
static llvm::SmallVector<unsigned, 4>
resolveCellIDsFromPointer(const Value *PtrValue, SVFG *Svfg,
                          bool *HasVariableIndex = nullptr,
                          bool *IsPreciseCellAccess = nullptr,
                          CellResolveMode Mode = CellResolveMode::Event) {
  llvm::SmallVector<unsigned, 4> CellIDs;
  if (HasVariableIndex)
    *HasVariableIndex = false;
  if (IsPreciseCellAccess)
    *IsPreciseCellAccess = true;
  if (!PtrValue || !Svfg)
    return CellIDs;

  PAG *Pag = Svfg->getPAG();
  if (!Pag)
    return CellIDs;

  const Value *PtrBase = stripSimpleCasts(PtrValue);
  const auto *GEP = dyn_cast_or_null<GEPOperator>(PtrBase);
  if (GEP) {
    bool LocalHasVariableIndex = false;
    for (auto IdxIt = GEP->idx_begin(), IdxE = GEP->idx_end(); IdxIt != IdxE;
         ++IdxIt) {
      const Value *IdxV = stripSimpleCasts(*IdxIt);
      if (!isa<ConstantInt>(IdxV)) {
        LocalHasVariableIndex = true;
        if (IsPreciseCellAccess)
          *IsPreciseCellAccess = false;
        break;
      }
    }
    if (HasVariableIndex)
      *HasVariableIndex = LocalHasVariableIndex;

    SymbolTableInfo *SymInfo = SymbolTableInfo::SymbolInfo();
    if (SymInfo) {
      LocationSet LS;
      if (SymInfo->computeGepOffset(cast<User>(GEP), LS) && LS.isConstantOffset()) {
        const Value *BasePtr = stripSimpleCasts(GEP->getPointerOperand());
        DenseSet<PAGNode *> BasePts = getPointedObjectsByPtrValueAll(BasePtr, Svfg);
        for (PAGNode *BaseObjNode : BasePts) {
          const auto *Obj = SVFUtil::dyn_cast<ObjPN>(BaseObjNode);
          if (!Obj)
            continue;
          const MemObj *Mem = Obj->getMemObj();
          if (!Mem || Mem->isFieldInsensitive())
          {
            // 中文注释：字段不敏感对象无法区分成员槽位，标记为不精确访问。
            if (IsPreciseCellAccess)
              *IsPreciseCellAccess = false;
            continue;
          }
          NodeID CellID = Pag->getGepObjNode(Mem, LS);
          if (!Pag->hasGNode(CellID))
            continue;
          PAGNode *CellNode = Pag->getPAGNode(CellID);
          if (isTrackedCellNode(CellNode, Mode))
            addCellID(CellIDs, CellID);
        }
      } else {
        // 中文注释：GEP偏移不可常量化时，退化为不精确槽位访问。
        if (IsPreciseCellAccess)
          *IsPreciseCellAccess = false;
      }
    }
  }

  if (!CellIDs.empty())
    return CellIDs;

  // 中文注释：若GEP未能解析出字段cell，只能退化到对象级cell，视为不精确访问。
  if (GEP && IsPreciseCellAccess)
    *IsPreciseCellAccess = false;

  DenseSet<PAGNode *> ObjPts = getPointedObjectsByPtrValueAll(PtrBase, Svfg);
  for (PAGNode *ObjNode : ObjPts) {
    if (isTrackedCellNode(ObjNode, Mode))
      addCellID(CellIDs, ObjNode->getId());
  }
  return CellIDs;
}

static std::string getValueText(const Value *V) {
  if (!V)
    return "<null>";
  std::string S;
  raw_string_ostream OS(S);
  V->print(OS);
  OS.flush();
  return S;
}

static std::string getFunctionNameOrUnknown(const Function *F) {
  if (!F)
    return "<unknown-func>";
  if (F->getName().empty())
    return "<anon-func>";
  return F->getName().str();
}

static std::string getInstDebugLocText(const Instruction *I) {
  if (!I)
    return "<no-debug>";
  const DebugLoc &DL = I->getDebugLoc();
  if (!DL)
    return "<no-debug>";
  const DILocation *Loc = DL.get();
  if (!Loc)
    return "<no-debug>";
  std::string File = Loc->getFilename().str();
  std::string Dir = Loc->getDirectory().str();
  std::string Where;
  if (!Dir.empty())
    Where = Dir + "/";
  Where += File.empty() ? "<unknown-file>" : File;
  Where += ":" + std::to_string(Loc->getLine());
  Where += ":" + std::to_string(Loc->getColumn());
  return Where;
}

static const Instruction *getNodeRelatedInstruction(const VFGNode *Node) {
  if (!Node)
    return nullptr;
  if (const auto *Stmt = SVFUtil::dyn_cast<StmtVFGNode>(Node))
    return dyn_cast_or_null<Instruction>(Stmt->getInst());
  if (const auto *Addr = SVFUtil::dyn_cast<AddrVFGNode>(Node))
    return dyn_cast_or_null<Instruction>(Addr->getInst());
  if (const auto *AP = SVFUtil::dyn_cast<ActualParmVFGNode>(Node))
    return AP->getCallSite() ? AP->getCallSite()->getCallSite() : nullptr;
  if (const auto *AR = SVFUtil::dyn_cast<ActualRetVFGNode>(Node))
    return AR->getCallSite() ? AR->getCallSite()->getCallSite() : nullptr;
  if (const auto *AI = SVFUtil::dyn_cast<ActualINSVFGNode>(Node))
    return AI->getCallSite() ? AI->getCallSite()->getCallSite() : nullptr;
  if (const auto *AO = SVFUtil::dyn_cast<ActualOUTSVFGNode>(Node))
    return AO->getCallSite() ? AO->getCallSite()->getCallSite() : nullptr;
  return nullptr;
}

static uint64_t makeStateKey(const Rule17FlowState &S) {
  uint64_t OriginsHash = 0;
  for (unsigned OriginID : S.ActiveOrigins)
    OriginsHash =
        static_cast<uint64_t>(llvm::hash_combine(OriginsHash, OriginID));

  llvm::SmallVector<unsigned, 32> CellKeys;
  CellKeys.reserve(S.CellToOrigins.size());
  for (const auto &KV : S.CellToOrigins)
    CellKeys.push_back(KV.getFirst());
  std::sort(CellKeys.begin(), CellKeys.end());

  uint64_t CellHash = 0;
  for (unsigned CellID : CellKeys) {
    CellHash = static_cast<uint64_t>(llvm::hash_combine(CellHash, CellID));
    auto It = S.CellToOrigins.find(CellID);
    if (It == S.CellToOrigins.end())
      continue;
    for (unsigned OriginID : It->second)
      CellHash = static_cast<uint64_t>(llvm::hash_combine(CellHash, OriginID));
  }

  return static_cast<uint64_t>(llvm::hash_combine(
      S.Node ? S.Node->getId() : 0u, OriginsHash, CellHash,
      static_cast<unsigned>(S.InRole), static_cast<unsigned>(S.InEdgeKind),
      S.PrevNodeId, S.ChainHash,
      static_cast<unsigned>(S.Chain.size())));
}

static bool pushUniqueState(std::queue<Rule17FlowState> &Q,
                            DenseSet<uint64_t> &Visited,
                            const Rule17FlowState &S) {
  if (!S.Node)
    return false;
  uint64_t K = makeStateKey(S);
  if (!Visited.insert(K).second)
    return false;
  Q.push(S);
  return true;
}

static ChainStep makeChainStep(const Function *Caller, const Instruction *Callsite,
                               const Function *Callee, StringRef StepTag) {
  ChainStep Step;
  Step.CallerFuncName = getFunctionNameOrUnknown(Caller);
  Step.CallsiteInstText = getValueText(Callsite);
  Step.CalleeFuncName = getFunctionNameOrUnknown(Callee);
  Step.CallsiteDebugLoc = getInstDebugLocText(Callsite);
  Step.StepTag = StepTag.str();
  return Step;
}

static void appendChainStep(Rule17FlowState &S, const ChainStep &Step) {
  S.Chain.push_back(Step);
  S.ChainHash = static_cast<uint64_t>(llvm::hash_combine(
      S.ChainHash, Step.CallerFuncName, Step.CallsiteInstText, Step.CalleeFuncName));
}

static bool isSameChainForDedup(ArrayRef<ChainStep> A, ArrayRef<ChainStep> B) {
  if (A.size() != B.size())
    return false;
  for (size_t I = 0; I < A.size(); ++I) {
    if (A[I].CallerFuncName != B[I].CallerFuncName)
      return false;
    if (A[I].CallsiteInstText != B[I].CallsiteInstText)
      return false;
    if (A[I].CalleeFuncName != B[I].CalleeFuncName)
      return false;
  }
  return true;
}

static bool hasOriginCellBinding(
    ArrayRef<OriginCellBinding> Bindings,
    unsigned OriginID, unsigned CellID) {
  for (const auto &B : Bindings) {
    if (B.AllocOriginID == OriginID && B.CellID == CellID)
      return true;
  }
  return false;
}

static void addOriginCellBinding(llvm::SmallVectorImpl<OriginCellBinding> &Out,
                                 unsigned OriginID, unsigned CellID) {
  if (OriginID == 0)
    return;
  if (CellID == 0) {
    if (!hasOriginCellBinding(Out, OriginID, 0))
      Out.push_back({OriginID, 0});
    return;
  }
  if (!hasOriginCellBinding(Out, OriginID, CellID))
    Out.push_back({OriginID, CellID});
}

static void mergeEventOriginCellBindings(
    llvm::SmallVectorImpl<OriginCellBinding> &EventBindings,
    ArrayRef<OriginCellBinding> IncomingBindings) {
  for (const auto &B : IncomingBindings)
    addOriginCellBinding(EventBindings, B.AllocOriginID, B.CellID);
}

/// 中文注释：将来源ID集合降级为“未知槽位(0)”绑定。
static llvm::SmallVector<OriginCellBinding, 8>
buildUnknownCellBindings(ArrayRef<unsigned> OriginIDs) {
  llvm::SmallVector<OriginCellBinding, 8> Out;
  for (unsigned OriginID : OriginIDs)
    addOriginCellBinding(Out, OriginID, 0);
  return Out;
}

/// 中文注释：从状态映射里按给定cell提取真实(origin,cell)绑定，避免笛卡尔误配对。
static llvm::SmallVector<OriginCellBinding, 8>
collectOriginCellBindingsForCells(const CellOriginMapTy &CellToOrigins,
                                  ArrayRef<unsigned> CellIDs) {
  llvm::SmallVector<OriginCellBinding, 8> Out;
  for (unsigned CellID : CellIDs) {
    if (CellID == 0)
      continue;
    auto It = CellToOrigins.find(CellID);
    if (It == CellToOrigins.end())
      continue;
    for (unsigned OriginID : It->second)
      addOriginCellBinding(Out, OriginID, CellID);
  }
  return Out;
}

static llvm::SmallVector<unsigned, 4>
extractOriginIDsFromBindings(ArrayRef<OriginCellBinding> Bindings) {
  llvm::SmallVector<unsigned, 4> Out;
  for (const auto &B : Bindings)
    addOriginID(Out, B.AllocOriginID);
  return Out;
}

static void rebuildEventSummaryFromBindings(DPPRule17GResult::EventRecord &Rec) {
  Rec.AllocOriginIDs.clear();
  Rec.CellIDs.clear();
  for (const auto &B : Rec.OriginCellBindings) {
    addOriginID(Rec.AllocOriginIDs, B.AllocOriginID);
    if (B.CellID == 0) {
      if (!hasID(Rec.CellIDs, 0))
        Rec.CellIDs.push_back(0);
    } else {
      addCellID(Rec.CellIDs, B.CellID);
    }
  }
}

static void recordEvent(DPPRule17G::Result &R, EventKind Kind, unsigned NodeID,
                        ArrayRef<OriginCellBinding> Bindings,
                        const VFGNode *Node, ArrayRef<ChainStep> Chain) {
  if (Kind == EventKind::Use)
    R.UseNodeIDs.insert(NodeID);
  else if (Kind == EventKind::Kill)
    R.KillNodeIDs.insert(NodeID);
  else
    R.FreeNodeIDs.insert(NodeID);

  llvm::SmallVector<DPPRule17GResult::EventRecord, 2> &Records =
      R.EventRecordsByNode[NodeID];
  for (DPPRule17GResult::EventRecord &Rec : Records) {
    if (Rec.Kind != Kind)
      continue;
    if (isSameChainForDedup(Rec.Chain, Chain)) {
      mergeEventOriginCellBindings(Rec.OriginCellBindings, Bindings);
      rebuildEventSummaryFromBindings(Rec);
      return;
    }
  }

  DPPRule17GResult::EventRecord NewRec;
  NewRec.Kind = Kind;
  NewRec.NodeID = NodeID;
  mergeEventOriginCellBindings(NewRec.OriginCellBindings, Bindings);
  rebuildEventSummaryFromBindings(NewRec);
  const Instruction *I = getNodeRelatedInstruction(Node);
  NewRec.InstText = getValueText(I);
  NewRec.InstFuncName = I ? getFunctionNameOrUnknown(I->getFunction())
                          : std::string("<unknown-func>");
  NewRec.InstDebugLoc = getInstDebugLocText(I);
  // 中文注释：这里是逐事件拷贝调用链文本，语义清晰但会产生跨事件的重复文本存储。
  // 中文注释：若后续出现内存压力，可改为“链表池 + 整数ID”模式，仅在事件里存链ID。
  for (const ChainStep &Step : Chain)
    NewRec.Chain.push_back(Step);
  Records.push_back(std::move(NewRec));
}

static void recordEventForBindings(DPPRule17G::Result &R, EventKind Kind,
                                   unsigned NodeID,
                                   ArrayRef<OriginCellBinding> Bindings,
                                   const VFGNode *Node,
                                   ArrayRef<ChainStep> Chain) {
  if (Bindings.empty())
    return;
  recordEvent(R, Kind, NodeID, Bindings, Node, Chain);
}

static void printIDList(raw_ostream &OS, ArrayRef<unsigned> IDs) {
  OS << "[";
  for (size_t I = 0; I < IDs.size(); ++I) {
    if (I != 0)
      OS << ", ";
    OS << IDs[I];
  }
  OS << "]";
}

static void printOriginCellBindings(
    raw_ostream &OS,
    ArrayRef<DPPRule17GResult::EventRecord::OriginCellBinding> Bindings) {
  OS << "[";
  for (size_t I = 0; I < Bindings.size(); ++I) {
    if (I != 0)
      OS << ", ";
    OS << "(" << Bindings[I].AllocOriginID << "->" << Bindings[I].CellID << ")";
  }
  OS << "]";
}

static const char *eventKindToString(EventKind Kind) {
  if (Kind == EventKind::Use)
    return "use";
  if (Kind == EventKind::Kill)
    return "kill";
  return "free";
}

static const Value *stripSimpleCasts(const Value *V) {
  const Value *Cur = V;
  while (Cur) {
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

static bool isSameValue(const Value *A, const Value *B) {
  if (!A || !B)
    return false;
  return stripSimpleCasts(A) == stripSimpleCasts(B);
}

/// 中文注释：计算LLVM类型里的指针星级（例如 i8* 为1，i8** 为2）。
static unsigned getPointerDepth(const Type *Ty) {
  unsigned Depth = 0;
  const Type *Cur = Ty;
  while (Cur && Cur->isPointerTy()) {
    ++Depth;
    Cur = Cur->getPointerElementType();
  }
  return Depth;
}

/// 中文注释：仅将形如“%a = load ty, ty* %b”的一层解引用视为load-use。
static bool isOneLevelDerefLoad(const VFGNode *Node) {
  const auto *Ld = SVFUtil::dyn_cast<LoadVFGNode>(Node);
  if (!Ld)
    return false;
  const auto *LI = dyn_cast_or_null<LoadInst>(Ld->getInst());
  if (!LI)
    return false;
  const Value *PtrOp = LI->getPointerOperand();
  return PtrOp && getPointerDepth(PtrOp->getType()) == 1;
}

/// 中文注释：仅将形如“store ty %a, ty* %b”的一层解引用视为store-use。
static bool isOneLevelDerefStore(const VFGNode *Node) {
  const auto *St = SVFUtil::dyn_cast<StoreVFGNode>(Node);
  if (!St)
    return false;
  const auto *SI = dyn_cast_or_null<StoreInst>(St->getInst());
  if (!SI)
    return false;
  const Value *PtrOp = SI->getPointerOperand();
  return PtrOp && getPointerDepth(PtrOp->getType()) == 1;
}

/// 中文注释：判断是否是SVFG中的GEP节点。
static bool isGepVFGNode(const VFGNode *Node) {
  return Node && Node->getNodeKind() == VFGNode::VFGNodeK::Gep;
}

/// 中文注释：从起点前向最多MaxHops跳，若可达任意GEP节点则返回true。
static bool hasForwardReachableGepWithinHops(const VFGNode *Start,
                                             unsigned MaxHops) {
  if (!Start || MaxHops == 0)
    return false;

  std::queue<std::pair<const VFGNode *, unsigned>> Q;
  DenseSet<unsigned> Visited;
  Q.push({Start, 0});
  Visited.insert(Start->getId());

  while (!Q.empty()) {
    const VFGNode *Cur = Q.front().first;
    const unsigned Depth = Q.front().second;
    Q.pop();
    if (!Cur || Depth >= MaxHops)
      continue;

    for (auto It = Cur->OutEdgeBegin(), Eit = Cur->OutEdgeEnd(); It != Eit; ++It) {
      const VFGNode *Dst = (*It)->getDstNode();
      if (!Dst)
        continue;
      if (!Visited.insert(Dst->getId()).second)
        continue;
      if (isGepVFGNode(Dst))
        return true;
      Q.push({Dst, Depth + 1});
    }
  }
  return false;
}

/// 中文注释：统一获取节点关联的IR值（无值则返回nullptr）。
static const Value *getNodeValue(const VFGNode *Node) {
  if (!Node)
    return nullptr;

  if (const auto *Stmt = SVFUtil::dyn_cast<StmtVFGNode>(Node))
    return Stmt->getInst();
  if (const auto *Addr = SVFUtil::dyn_cast<AddrVFGNode>(Node))
    return Addr->getInst();
  if (const auto *AP = SVFUtil::dyn_cast<ActualParmVFGNode>(Node)) {
    if (AP->getParam() && AP->getParam()->hasValue())
      return AP->getParam()->getValue();
  }
  if (const auto *FP = SVFUtil::dyn_cast<FormalParmVFGNode>(Node)) {
    if (FP->getParam() && FP->getParam()->hasValue())
      return FP->getParam()->getValue();
  }
  if (const auto *AR = SVFUtil::dyn_cast<ActualRetVFGNode>(Node)) {
    if (AR->getRev() && AR->getRev()->hasValue())
      return AR->getRev()->getValue();
  }
  if (const auto *FR = SVFUtil::dyn_cast<FormalRetVFGNode>(Node)) {
    if (FR->getRet() && FR->getRet()->hasValue())
      return FR->getRet()->getValue();
  }
  if (const auto *AI = SVFUtil::dyn_cast<ActualINSVFGNode>(Node)) {
    if (AI->getCallSite())
      return AI->getCallSite()->getCallSite();
  }
  if (const auto *AO = SVFUtil::dyn_cast<ActualOUTSVFGNode>(Node)) {
    if (AO->getCallSite())
      return AO->getCallSite()->getCallSite();
  }
  return nullptr;
}

/// 中文注释：解析store右值对应的堆来源集合，优先从“load对应cell旧值”恢复，否则回退当前活动来源。
struct RHSResolveDebugInfo {
  bool IsPointerRHS = false;
  bool IsLoadRHS = false;
  bool HadSrcCells = false;
  bool RecoveredFromCells = false;
  bool UsedFallback = false;
  llvm::SmallVector<unsigned, 4> SrcCells;
  llvm::SmallVector<unsigned, 4> RecoveredOrigins;
  llvm::SmallVector<unsigned, 4> FallbackOrigins;
  llvm::SmallVector<unsigned, 4> FinalOrigins;
};

static llvm::SmallVector<unsigned, 4>
resolveOriginsFromRHSValue(const Value *RHSValue, SVFG *Svfg,
                           const Rule17FlowState &State,
                           ArrayRef<unsigned> FallbackOrigins,
                           RHSResolveDebugInfo *DebugInfo = nullptr) {
  llvm::SmallVector<unsigned, 4> Out;
  const Value *Base = stripSimpleCasts(RHSValue);
  if (!Base)
    return Out;
  if (!Base->getType()->isPointerTy()) {
    if (DebugInfo)
      DebugInfo->IsPointerRHS = false;
    return Out;
  }
  if (DebugInfo)
    DebugInfo->IsPointerRHS = true;
  if (isa<Constant>(Base))
    return Out;

  if (const auto *LI = dyn_cast<LoadInst>(Base)) {
    if (DebugInfo)
      DebugInfo->IsLoadRHS = true;
    llvm::SmallVector<unsigned, 4> SrcCells =
        resolveCellIDsFromPointer(LI->getPointerOperand(), Svfg, nullptr,
                                  nullptr, CellResolveMode::Propagation);
    if (DebugInfo) {
      DebugInfo->SrcCells = SrcCells;
      DebugInfo->HadSrcCells = !SrcCells.empty();
    }
    Out = collectOriginsForCells(State.CellToOrigins, SrcCells);
    if (!Out.empty()) {
      if (DebugInfo) {
        DebugInfo->RecoveredFromCells = true;
        DebugInfo->RecoveredOrigins = Out;
        DebugInfo->FinalOrigins = Out;
      }
      return Out;
    }
    // 中文注释：关键收紧点——若RHS是load且已解析到来源槽位，但槽位里没有可恢复来源，
    // 则不允许回退到ActiveOrigins，避免把容器来源(如14)错误写入成员槽位(如93)。
    if (!SrcCells.empty()) {
      if (DebugInfo)
        DebugInfo->FinalOrigins = Out;
      return Out;
    }
  }

  if (DebugInfo)
    DebugInfo->FallbackOrigins.assign(FallbackOrigins.begin(), FallbackOrigins.end());
  mergeOriginIDs(Out, FallbackOrigins);
  if (DebugInfo) {
    DebugInfo->UsedFallback = !FallbackOrigins.empty();
    DebugInfo->FinalOrigins = Out;
  }
  return Out;
}

/// 中文注释：打印RHS来源恢复细节，定位“恢复失败回退”与“来源污染”问题。
static void emitRule17RhsDebugLog(const VFGNode *CurNode, const StoreInst *SI,
                                  ArrayRef<unsigned> StoreCells,
                                  ArrayRef<unsigned> StoreCellOldOrigins,
                                  ArrayRef<unsigned> CurEventOrigins,
                                  const RHSResolveDebugInfo &Info) {
  if (!isRule17RhsDebugEnabled())
    return;
  errs() << "[rule17-rhs-debug] node=" << (CurNode ? CurNode->getId() : 0)
         << ", dbg=" << getInstDebugLocText(SI) << "\n";
  errs() << "  inst: " << getValueText(SI) << "\n";
  errs() << "  rhs: " << getValueText(SI ? SI->getValueOperand() : nullptr)
         << ", is-pointer=" << (Info.IsPointerRHS ? "yes" : "no")
         << ", is-load=" << (Info.IsLoadRHS ? "yes" : "no") << "\n";
  errs() << "  store-cells=";
  printUIntList(errs(), StoreCells);
  errs() << ", old-origins=";
  printUIntList(errs(), StoreCellOldOrigins);
  errs() << ", active-origins=";
  printUIntList(errs(), CurEventOrigins);
  errs() << "\n";
  errs() << "  rhs-src-cells=";
  printUIntList(errs(), Info.SrcCells);
  errs() << ", recovered-origins=";
  printUIntList(errs(), Info.RecoveredOrigins);
  errs() << ", fallback-origins=";
  printUIntList(errs(), Info.FallbackOrigins);
  errs() << ", final-rhs-origins=";
  printUIntList(errs(), Info.FinalOrigins);
  errs() << ", recovered-from-cells=" << (Info.RecoveredFromCells ? "yes" : "no")
         << ", used-fallback=" << (Info.UsedFallback ? "yes" : "no") << "\n";
}

/// 中文注释：按给定指针值的points-to集合过滤alloc源，避免无关源落到事件中。
static llvm::SmallVector<unsigned, 4> filterAllocOriginsByPointerValue(
    const Value *PtrValue, ArrayRef<unsigned> AllocOriginIDs, SVFG *Svfg,
    DenseMap<unsigned, DenseSet<PAGNode *>> &OriginPtsCache) {
  const Value *PtrBase = stripSimpleCasts(PtrValue);
  DenseSet<PAGNode *> PtrPts = getPointedObjectsByPtrValue(PtrBase, Svfg);
  return filterAllocOriginsByTargetObjects(PtrPts, AllocOriginIDs, Svfg,
                                           OriginPtsCache);
}

/// 中文注释：按free/realloc“释放指针实参”的points-to集合过滤alloc源，避免无关源被误记为free。
static llvm::SmallVector<unsigned, 4>
filterAllocOriginsByFreeArg(const CallBase *CB, ArrayRef<unsigned> AllocOriginIDs,
                            SVFG *Svfg,
                            DenseMap<unsigned, DenseSet<PAGNode *>> &OriginPtsCache) {
  if (!CB || CB->arg_empty()) {
    llvm::SmallVector<unsigned, 4> Copy;
    for (unsigned OriginID : AllocOriginIDs)
      addOriginID(Copy, OriginID);
    return Copy;
  }
  unsigned ArgIndex = 0;
  if (const Function *Callee = CB->getCalledFunction())
    ArgIndex = DPP::getDeallocArgIndex(Callee->getName());
  if (ArgIndex >= CB->arg_size())
    ArgIndex = 0;
  return filterAllocOriginsByPointerValue(CB->getArgOperand(ArgIndex),
                                          AllocOriginIDs, Svfg, OriginPtsCache);
}

static bool isHeapAllocCall(const CallBase *CB) {
  if (!CB)
    return false;
  if (DPP::isWrapperAllocCall(CB))
    return true;
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return false;
  return DPP::isKnownAllocFunction(Callee);
}

static bool isHeapFreeCall(const CallBase *CB) {
  if (!CB)
    return false;
  if (DPP::isWrapperDeallocCall(CB))
    return true;
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return false;
  return DPP::isKnownDeallocFunction(Callee->getName()) ||
         DPP::isDeallocFunc(Callee->getName());
}

/// 中文注释：识别realloc调用（当前用于must-free语义截断旧来源）。
static bool isReallocCall(const CallBase *CB) {
  if (!CB)
    return false;
  const Function *Callee = CB->getCalledFunction();
  return Callee && Callee->getName() == "realloc";
}

/// 中文注释：获取释放类调用的“被释放指针”实参；优先使用DPP已知参数位置信息。
static const Value *getDeallocPointerArg(const CallBase *CB) {
  if (!CB || CB->arg_empty())
    return nullptr;

  unsigned ArgIndex = 0;
  if (const Function *Callee = CB->getCalledFunction())
    ArgIndex = DPP::getDeallocArgIndex(Callee->getName());
  if (ArgIndex >= CB->arg_size())
    ArgIndex = 0;
  return CB->getArgOperand(ArgIndex);
}

/// 中文注释：把一组origin从ActiveOrigins和CellToOrigins中统一移除（用于free/must-free截断）。
static void removeOriginsFromState(llvm::SmallVectorImpl<unsigned> &ActiveOrigins,
                                   CellOriginMapTy &CellToOrigins,
                                   ArrayRef<unsigned> RemovedOrigins) {
  if (RemovedOrigins.empty())
    return;

  for (unsigned OriginID : RemovedOrigins)
    removeID(ActiveOrigins, OriginID);

  llvm::SmallVector<unsigned, 8> EmptyCells;
  for (auto &KV : CellToOrigins) {
    llvm::SmallVector<unsigned, 4> &Origins = KV.second;
    for (unsigned OriginID : RemovedOrigins)
      removeID(Origins, OriginID);
    if (Origins.empty())
      EmptyCells.push_back(KV.first);
  }
  for (unsigned CellID : EmptyCells)
    CellToOrigins.erase(CellID);
}

/// 中文注释：弱截断：仅从ActiveOrigins移除，避免在非精确场景下误清理cell映射。
static void removeOriginsFromActiveOnly(
    llvm::SmallVectorImpl<unsigned> &ActiveOrigins,
    ArrayRef<unsigned> RemovedOrigins) {
  for (unsigned OriginID : RemovedOrigins)
    removeID(ActiveOrigins, OriginID);
}

static const VFGNode *getVFGNodeFromValueSafe(PAG *Pag, SVFG *Svfg,
                                              const Value *Val) {
  if (!Pag || !Svfg || !Val)
    return nullptr;
  if (!Pag->hasValueNode(Val))
    return nullptr;
  NodeID Nid = Pag->getValueNode(Val);
  if (Nid == Pag->getBlkPtr() || Nid == Pag->getNullPtr())
    return nullptr;
  if (!Pag->hasGNode(Nid))
    return nullptr;
  PAGNode *PN = Pag->getPAGNode(Nid);
  if (!PN)
    return nullptr;
  return Svfg->getDefSVFGNode(PN);
}

/// 中文注释：SVFG前向可达性查询（用于first-store valstore严格校验）。
static bool isForwardReachable(const VFGNode *Start, const VFGNode *Target,
                               unsigned MaxHops) {
  if (!Start || !Target)
    return false;
  if (Start->getId() == Target->getId())
    return true;

  std::queue<std::pair<const VFGNode *, unsigned>> Q;
  DenseSet<unsigned> Visited;
  Q.push({Start, 0});
  Visited.insert(Start->getId());

  while (!Q.empty()) {
    const VFGNode *Cur = Q.front().first;
    const unsigned Depth = Q.front().second;
    Q.pop();
    if (!Cur || Depth >= MaxHops)
      continue;

    for (auto It = Cur->OutEdgeBegin(), Eit = Cur->OutEdgeEnd(); It != Eit; ++It) {
      const VFGNode *Dst = (*It)->getDstNode();
      if (!Dst)
        continue;
      if (!Visited.insert(Dst->getId()).second)
        continue;
      if (Dst->getId() == Target->getId())
        return true;
      Q.push({Dst, Depth + 1});
    }
  }
  return false;
}

/// 中文注释：严格判断“alloc seed -> first store”是否为valstore（值写入槽位）。
static bool isFirstStoreValStoreFromAlloc(const VFGNode *StoreNode,
                                          const VFGNode *AllocSeed,
                                          SVFG *Svfg) {
  const auto *St = SVFUtil::dyn_cast<StoreVFGNode>(StoreNode);
  const auto *SI = St ? dyn_cast_or_null<StoreInst>(St->getInst()) : nullptr;
  if (!SI || !Svfg)
    return false;

  const Value *AllocV = stripSimpleCasts(getNodeValue(AllocSeed));
  const Value *ValOp = stripSimpleCasts(SI->getValueOperand());
  if (!AllocV || !ValOp || !ValOp->getType()->isPointerTy())
    return false;

  // 中文注释：直接同SSA值（含cast剥离）视为严格valstore。
  if (isSameValue(AllocV, ValOp))
    return true;

  // 中文注释：否则要求“alloc seed能到达val-op定义节点，且val-op定义能到达该store”。
  const VFGNode *ValDef = getVFGNodeFromValueSafe(Svfg->getPAG(), Svfg, ValOp);
  if (!ValDef)
    return false;
  if (!isForwardReachable(AllocSeed, ValDef, 256))
    return false;
  return isForwardReachable(ValDef, StoreNode, 128);
}

/// 中文注释：从alloc种子前向找到“第一层可达store”（按最短层级）。
static llvm::SmallVector<const VFGNode *, 8>
findFirstStores(const VFGNode *Seed) {
  llvm::SmallVector<const VFGNode *, 8> Out;
  if (!Seed)
    return Out;

  std::queue<std::pair<const VFGNode *, unsigned>> Q;
  DenseSet<unsigned> Visited;
  DenseSet<unsigned> AddedStoreIDs;
  Q.push({Seed, 0});
  Visited.insert(Seed->getId());

  unsigned FirstStoreDepth = std::numeric_limits<unsigned>::max();
  while (!Q.empty()) {
    const VFGNode *Cur = Q.front().first;
    unsigned Depth = Q.front().second;
    Q.pop();
    if (!Cur)
      continue;

    if (Depth > FirstStoreDepth)
      break;

    if (SVFUtil::isa<StoreVFGNode>(Cur)) {
      FirstStoreDepth = Depth;
      if (AddedStoreIDs.insert(Cur->getId()).second)
        Out.push_back(Cur);
      continue;
    }

    for (auto It = Cur->OutEdgeBegin(), Eit = Cur->OutEdgeEnd(); It != Eit; ++It) {
      const VFGNode *Dst = (*It)->getDstNode();
      if (!Dst)
        continue;
      if (!Visited.insert(Dst->getId()).second)
        continue;
      Q.push({Dst, Depth + 1});
    }
  }

  return Out;
}

static const Function *getCalledFuncFromInst(const Instruction *I) {
  const auto *CB = dyn_cast_or_null<CallBase>(I);
  if (!CB)
    return nullptr;
  return CB->getCalledFunction();
}

/// 中文注释：将VFG边分类为intra/call/ret/direct/indirect语义类型。
static Rule17FlowState::IncomingEdgeKind
classifyIncomingEdgeKind(const VFGEdge *Edge) {
  if (!Edge)
    return Rule17FlowState::IncomingEdgeKind::Unknown;
  if (Edge->isCallDirectVFGEdge())
    return Rule17FlowState::IncomingEdgeKind::CallDirect;
  if (Edge->isCallIndirectVFGEdge())
    return Rule17FlowState::IncomingEdgeKind::CallIndirect;
  if (Edge->isRetDirectVFGEdge())
    return Rule17FlowState::IncomingEdgeKind::RetDirect;
  if (Edge->isRetIndirectVFGEdge())
    return Rule17FlowState::IncomingEdgeKind::RetIndirect;
  if (Edge->isThreadMHPIndirectVFGEdge())
    return Rule17FlowState::IncomingEdgeKind::ThreadMHPIndirect;
  if (Edge->isDirectVFGEdge())
    return Rule17FlowState::IncomingEdgeKind::IntraDirect;
  if (Edge->isIndirectVFGEdge())
    return Rule17FlowState::IncomingEdgeKind::IntraIndirect;
  return Rule17FlowState::IncomingEdgeKind::Unknown;
}

/// 中文注释：按PAG值节点ID取points-to对象集合（支持缓存，避免重复PTA查询）。
static void mergePointedObjectsByPAGValueNodeID(
    unsigned PAGValueNodeID, SVFG *Svfg,
    DenseMap<unsigned, DenseSet<PAGNode *>> *PAGNodePtsCache,
    DenseSet<PAGNode *> &Out) {
  if (PAGValueNodeID == 0 || !Svfg)
    return;
  PAG *Pag = Svfg->getPAG();
  if (!Pag || !Pag->hasGNode(PAGValueNodeID))
    return;
  const PAGNode *PN = Pag->getPAGNode(PAGValueNodeID);
  if (!PN || !PN->isPointer())
    return;

  auto CollectPts = [&](DenseSet<PAGNode *> &DstPts) {
    const NodeBS &Pts = Svfg->getPTA()->getPts(PAGValueNodeID);
    for (unsigned Pt : Pts) {
      if (!Pag->hasGNode(Pt))
        continue;
      PAGNode *Obj = Pag->getPAGNode(Pt);
      if (Obj && SVFUtil::isa<ObjPN>(Obj))
        DstPts.insert(Obj);
    }
  };

  if (PAGNodePtsCache) {
    auto It = PAGNodePtsCache->find(PAGValueNodeID);
    if (It == PAGNodePtsCache->end()) {
      DenseSet<PAGNode *> CachedPts;
      CollectPts(CachedPts);
      It = PAGNodePtsCache->try_emplace(PAGValueNodeID, std::move(CachedPts)).first;
    }
    for (PAGNode *Obj : It->second)
      Out.insert(Obj);
    return;
  }

  CollectPts(Out);
}

/// 中文注释：将“节点角色”转换成可比较token：定义PAG节点ID集合 + points-to对象集合。
static void extractRoleTokenFromNode(
    const VFGNode *Node, SVFG *Svfg, llvm::SmallVectorImpl<unsigned> &DefPAGNodeIDs,
    DenseSet<PAGNode *> &PointsToObjs,
    DenseMap<unsigned, DenseSet<PAGNode *>> *PAGNodePtsCache) {
  auto AddDefPAGNode = [&](const PAGNode *PN) {
    if (!PN)
      return;
    const unsigned ID = PN->getId();
    if (!hasID(DefPAGNodeIDs, ID))
      DefPAGNodeIDs.push_back(ID);
    mergePointedObjectsByPAGValueNodeID(ID, Svfg, PAGNodePtsCache, PointsToObjs);
  };

  if (!Node)
    return;

  if (const auto *Stmt = SVFUtil::dyn_cast<StmtVFGNode>(Node)) {
    const unsigned DefID = Stmt->getPAGDstNodeID();
    if (DefID != 0 && !hasID(DefPAGNodeIDs, DefID))
      DefPAGNodeIDs.push_back(DefID);
    mergePointedObjectsByPAGValueNodeID(DefID, Svfg, PAGNodePtsCache,
                                        PointsToObjs);
  }

  if (const auto *Phi = SVFUtil::dyn_cast<PHIVFGNode>(Node))
    AddDefPAGNode(Phi->getRes());
  if (const auto *AP = SVFUtil::dyn_cast<ActualParmVFGNode>(Node))
    AddDefPAGNode(AP->getParam());
  if (const auto *FP = SVFUtil::dyn_cast<FormalParmVFGNode>(Node))
    AddDefPAGNode(FP->getParam());
  if (const auto *AR = SVFUtil::dyn_cast<ActualRetVFGNode>(Node))
    AddDefPAGNode(AR->getRev());
  if (const auto *FR = SVFUtil::dyn_cast<FormalRetVFGNode>(Node))
    AddDefPAGNode(FR->getRet());

  if (const auto *MR = SVFUtil::dyn_cast<MRSVFGNode>(Node)) {
    if (Svfg) {
      PAG *Pag = Svfg->getPAG();
      if (Pag) {
        for (unsigned Pt : MR->getPointsTo()) {
          if (!Pag->hasGNode(Pt))
            continue;
          PAGNode *Obj = Pag->getPAGNode(Pt);
          if (Obj && SVFUtil::isa<ObjPN>(Obj))
            PointsToObjs.insert(Obj);
        }
      }
    }
  }

  // 中文注释：最后补一层Value级points-to兜底，避免节点角色提取遗漏。
  const Value *NodeV = stripSimpleCasts(getNodeValue(Node));
  if (NodeV && NodeV->getType()->isPointerTy()) {
    DenseSet<PAGNode *> ByValue = getPointedObjectsByPtrValueAll(NodeV, Svfg);
    for (PAGNode *Obj : ByValue)
      PointsToObjs.insert(Obj);
  }
}

/// 中文注释：按“边类型 + 节点角色 + StorePE(src/dst PAG)”综合判定store入边角色。
static Rule17FlowState::IncomingRole
classifyIncomingRoleOnEdge(
    const VFGNode *Cur, const VFGNode *Dst, const VFGEdge *Edge, SVFG *Svfg,
    DenseMap<unsigned, DenseSet<PAGNode *>> *PAGNodePtsCache = nullptr) {
  if (!Cur || !Dst)
    return Rule17FlowState::IncomingRole::Unknown;

  const auto *St = SVFUtil::dyn_cast<StoreVFGNode>(Dst);
  const auto *SI = St ? dyn_cast_or_null<StoreInst>(St->getInst()) : nullptr;
  if (!SI)
    return Rule17FlowState::IncomingRole::Unknown;

  // 中文注释：StorePE语义：src=val侧PAG节点，dst=ptr侧PAG节点。
  const unsigned StoreValPAGNodeID = St->getPAGSrcNodeID();
  const unsigned StorePtrPAGNodeID = St->getPAGDstNodeID();
  const Rule17FlowState::IncomingEdgeKind EdgeKind =
      classifyIncomingEdgeKind(Edge);

  llvm::SmallVector<unsigned, 4> CurDefPAGNodeIDs;
  DenseSet<PAGNode *> CurPts;
  extractRoleTokenFromNode(Cur, Svfg, CurDefPAGNodeIDs, CurPts, PAGNodePtsCache);

  bool HitValByDef = false;
  bool HitPtrByDef = false;
  for (unsigned ID : CurDefPAGNodeIDs) {
    if (ID == StoreValPAGNodeID)
      HitValByDef = true;
    if (ID == StorePtrPAGNodeID)
      HitPtrByDef = true;
  }
  if (HitValByDef && !HitPtrByDef)
    return Rule17FlowState::IncomingRole::StoreVal;
  if (HitPtrByDef && !HitValByDef)
    return Rule17FlowState::IncomingRole::StorePtr;
  if (HitValByDef && HitPtrByDef &&
      (EdgeKind == Rule17FlowState::IncomingEdgeKind::CallDirect ||
       EdgeKind == Rule17FlowState::IncomingEdgeKind::CallIndirect ||
       EdgeKind == Rule17FlowState::IncomingEdgeKind::RetDirect ||
       EdgeKind == Rule17FlowState::IncomingEdgeKind::RetIndirect))
    return Rule17FlowState::IncomingRole::Unknown;

  DenseSet<PAGNode *> StoreValPts;
  DenseSet<PAGNode *> StorePtrPts;
  mergePointedObjectsByPAGValueNodeID(StoreValPAGNodeID, Svfg, PAGNodePtsCache,
                                      StoreValPts);
  mergePointedObjectsByPAGValueNodeID(StorePtrPAGNodeID, Svfg, PAGNodePtsCache,
                                      StorePtrPts);
  const bool HitValByPts = hasPointsToIntersection(CurPts, StoreValPts);
  const bool HitPtrByPts = hasPointsToIntersection(CurPts, StorePtrPts);
  if (HitValByPts && !HitPtrByPts)
    return Rule17FlowState::IncomingRole::StoreVal;
  if (HitPtrByPts && !HitValByPts)
    return Rule17FlowState::IncomingRole::StorePtr;
  if (HitValByPts && HitPtrByPts &&
      (EdgeKind == Rule17FlowState::IncomingEdgeKind::CallDirect ||
       EdgeKind == Rule17FlowState::IncomingEdgeKind::CallIndirect ||
       EdgeKind == Rule17FlowState::IncomingEdgeKind::RetDirect ||
       EdgeKind == Rule17FlowState::IncomingEdgeKind::RetIndirect))
    return Rule17FlowState::IncomingRole::Unknown;

  // 中文注释：仅在角色token无法判定时，才回退到Value SSA比较。
  const Value *CurV = stripSimpleCasts(getNodeValue(Cur));
  const Value *ValOp = stripSimpleCasts(SI->getValueOperand());
  const Value *PtrOp = stripSimpleCasts(SI->getPointerOperand());
  if (CurV && ValOp && isSameValue(CurV, ValOp))
    return Rule17FlowState::IncomingRole::StoreVal;
  if (CurV && PtrOp && isSameValue(CurV, PtrOp))
    return Rule17FlowState::IncomingRole::StorePtr;
  if (Svfg && CurV && CurV->getType()->isPointerTy() && PtrOp &&
      PtrOp->getType()->isPointerTy()) {
    DenseSet<PAGNode *> CurVByValuePts = getPointedObjectsByPtrValueAll(CurV, Svfg);
    DenseSet<PAGNode *> PtrVByValuePts = getPointedObjectsByPtrValueAll(PtrOp, Svfg);
    if (hasPointsToIntersection(CurVByValuePts, PtrVByValuePts))
      return Rule17FlowState::IncomingRole::StorePtr;
  }

  return Rule17FlowState::IncomingRole::Unknown;
}

static void enrichChainByNode(const VFGNode *Node, Rule17FlowState &S) {
  if (!Node)
    return;

  if (const auto *AI = SVFUtil::dyn_cast<ActualINSVFGNode>(Node)) {
    const Instruction *CallI =
        AI->getCallSite() ? AI->getCallSite()->getCallSite() : nullptr;
    const Function *Caller = CallI ? CallI->getFunction() : nullptr;
    const Function *Callee = getCalledFuncFromInst(CallI);
    if (!Callee && AI->getFun())
      Callee = AI->getFun()->getLLVMFun();
    appendChainStep(S, makeChainStep(Caller, CallI, Callee, "actualin"));
    return;
  }
  if (const auto *AO = SVFUtil::dyn_cast<ActualOUTSVFGNode>(Node)) {
    const Instruction *CallI =
        AO->getCallSite() ? AO->getCallSite()->getCallSite() : nullptr;
    const Function *Caller = CallI ? CallI->getFunction() : nullptr;
    const Function *Callee = getCalledFuncFromInst(CallI);
    appendChainStep(S, makeChainStep(Caller, CallI, Callee, "actualout"));
  }
}

static void enrichChainByCrossProcEdge(const VFGNode *Cur, const VFGNode *Dst,
                                       Rule17FlowState &S) {
  if (!Cur || !Dst)
    return;

  if (const auto *AP = SVFUtil::dyn_cast<ActualParmVFGNode>(Cur)) {
    if (const auto *FP = SVFUtil::dyn_cast<FormalParmVFGNode>(Dst)) {
      const Instruction *CallI =
          AP->getCallSite() ? AP->getCallSite()->getCallSite() : nullptr;
      const Function *Caller = CallI ? CallI->getFunction() : nullptr;
      const Function *Callee = FP->getFun() ? FP->getFun()->getLLVMFun() : nullptr;
      appendChainStep(S, makeChainStep(Caller, CallI, Callee, "actualparm->formalparm"));
      return;
    }
  }
  if (const auto *FR = SVFUtil::dyn_cast<FormalRetVFGNode>(Cur)) {
    if (const auto *AR = SVFUtil::dyn_cast<ActualRetVFGNode>(Dst)) {
      const Instruction *CallI =
          AR->getCallSite() ? AR->getCallSite()->getCallSite() : nullptr;
      const Function *Caller = CallI ? CallI->getFunction() : nullptr;
      const Function *Callee = FR->getFun() ? FR->getFun()->getLLVMFun() : nullptr;
      appendChainStep(S, makeChainStep(Caller, CallI, Callee, "formalret->actualret"));
    }
  }
}

static bool hasFormalParmSuccessor(const VFGNode *Node) {
  if (!Node)
    return false;
  for (auto It = Node->OutEdgeBegin(), Eit = Node->OutEdgeEnd(); It != Eit; ++It) {
    const VFGNode *Dst = (*It)->getDstNode();
    if (Dst && SVFUtil::isa<FormalParmVFGNode>(Dst))
      return true;
  }
  return false;
}

static void collectAllocSeeds(Module &M, PAG *Pag, SVFG *Svfg,
                              llvm::SmallVectorImpl<const VFGNode *> &Seeds,
                              DenseSet<const Value *> &AllocCallInsts) {
  DenseSet<unsigned> AddedSeedIDs;
  DenseMap<const Instruction *, llvm::SmallVector<const VFGNode *, 4>> CallToNodes;

  for (auto It = Svfg->begin(), Eit = Svfg->end(); It != Eit; ++It) {
    VFGNode *N = It->second;
    if (!N)
      continue;

    if (const auto *Addr = SVFUtil::dyn_cast<AddrVFGNode>(N)) {
      const Instruction *I = Addr->getInst();
      const auto *CB = dyn_cast_or_null<CallBase>(I);
      if (!CB || !isHeapAllocCall(CB))
        continue;
      if (I)
        CallToNodes[I].push_back(N);
    }
    if (const auto *AR = SVFUtil::dyn_cast<ActualRetVFGNode>(N)) {
      const Instruction *I =
          AR->getCallSite() ? AR->getCallSite()->getCallSite() : nullptr;
      const auto *CB = dyn_cast_or_null<CallBase>(I);
      if (!CB || !isHeapAllocCall(CB))
        continue;
      if (I)
        CallToNodes[I].push_back(N);
    }
  }

  DPP::initializeAllocWrapperRegistry();

  for (Function &F : M) {
    for (Instruction &I : instructions(F)) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB || !isHeapAllocCall(CB))
        continue;

      AllocCallInsts.insert(CB);

      const VFGNode *DefNode = getVFGNodeFromValueSafe(Pag, Svfg, CB);
      if (DefNode && AddedSeedIDs.insert(DefNode->getId()).second)
        Seeds.push_back(DefNode);

      auto It = CallToNodes.find(&I);
      if (It == CallToNodes.end())
        continue;
      for (const VFGNode *N : It->second) {
        if (N && AddedSeedIDs.insert(N->getId()).second)
          Seeds.push_back(N);
      }
    }
  }
}

static void traverseSlotFlowFromStore(
    const VFGNode *StoreSeed, const VFGNode *AllocSeed, SVFG *Svfg,
    DPPRule17G::Result &R) {
  if (!StoreSeed || !AllocSeed || !Svfg)
    return;

  std::queue<Rule17FlowState> Q;
  DenseSet<uint64_t> Visited;
  DenseMap<unsigned, bool> LoadNearGepUseCache;
  DenseMap<unsigned, DenseSet<PAGNode *>> OriginPtsCache;
  DenseMap<unsigned, DenseSet<PAGNode *>> PAGNodePtsCache;

  Rule17FlowState Init;
  Init.Node = StoreSeed;
  Init.InRole = Rule17FlowState::IncomingRole::StoreVal;
  addOriginID(Init.ActiveOrigins, AllocSeed->getId());
  if (const auto *SeedStore = SVFUtil::dyn_cast<StoreVFGNode>(StoreSeed)) {
    if (const auto *SI = dyn_cast_or_null<StoreInst>(SeedStore->getInst())) {
      llvm::SmallVector<unsigned, 4> SeedCells =
          resolveCellIDsFromPointer(SI->getPointerOperand(), Svfg, nullptr,
                                    nullptr, CellResolveMode::Propagation);
      for (unsigned CellID : SeedCells)
        Init.CellToOrigins[CellID] = Init.ActiveOrigins;
    }
  }
  Init.PrevNodeId = 0;
  Init.ChainHash = static_cast<uint64_t>(
      llvm::hash_combine(0x517u, StoreSeed->getId(), StoreSeed->getId()));
  pushUniqueState(Q, Visited, Init);

  while (!Q.empty()) {
    Rule17FlowState CurState = Q.front();
    Q.pop();
    const VFGNode *Cur = CurState.Node;
    if (!Cur)
      continue;

    // 中文注释：每次处理当前节点时，将节点级调用链信息并入当前状态。
    Rule17FlowState CurEval = CurState;
    enrichChainByNode(Cur, CurEval);
    llvm::SmallVector<unsigned, 4> CurEventOrigins = CurEval.ActiveOrigins;
    llvm::SmallVector<unsigned, 4> NextActiveOrigins = CurEventOrigins;
    CellOriginMapTy NextCellToOrigins = CurEval.CellToOrigins;

    if (SVFUtil::isa<LoadVFGNode>(Cur)) {
      bool LoadAsUse = isOneLevelDerefLoad(Cur);
      if (!LoadAsUse) {
        auto It = LoadNearGepUseCache.find(Cur->getId());
        if (It != LoadNearGepUseCache.end()) {
          LoadAsUse = It->second;
        } else {
          // 中文注释：新增规则：任意load在前向SVFG 3跳内可达GEP，也记作use。
          LoadAsUse = hasForwardReachableGepWithinHops(Cur, 3);
          LoadNearGepUseCache.try_emplace(Cur->getId(), LoadAsUse);
        }
      }
      if (LoadAsUse) {
        llvm::SmallVector<unsigned, 4> LoadCells;
        if (const auto *Ld = SVFUtil::dyn_cast<LoadVFGNode>(Cur)) {
          if (const auto *LI = dyn_cast_or_null<LoadInst>(Ld->getInst())) {
            LoadCells = resolveCellIDsFromPointer(
                LI->getPointerOperand(), Svfg, nullptr, nullptr,
                CellResolveMode::Propagation);
          }
        }
        llvm::SmallVector<unsigned, 4> LoadOrigins =
            collectOriginsForCells(CurEval.CellToOrigins, LoadCells);
        llvm::SmallVector<unsigned, 4> UseOrigins = LoadOrigins.empty() ? CurEventOrigins
                                                                         : LoadOrigins;
        if (!LoadOrigins.empty())
          NextActiveOrigins = LoadOrigins;
        llvm::SmallVector<OriginCellBinding, 8> UseBindings =
            collectOriginCellBindingsForCells(CurEval.CellToOrigins, LoadCells);
        if (UseBindings.empty())
          UseBindings = buildUnknownCellBindings(UseOrigins);
        recordEventForBindings(R, EventKind::Use, Cur->getId(), UseBindings, Cur,
                               CurEval.Chain);
      }
    }

    if (const auto *AP = SVFUtil::dyn_cast<ActualParmVFGNode>(Cur)) {
      const Instruction *CallI =
          AP->getCallSite() ? AP->getCallSite()->getCallSite() : nullptr;
      const auto *CB = dyn_cast_or_null<CallBase>(CallI);

      if (CB && isHeapFreeCall(CB)) {
        // 中文注释：free/realloc优先按“目标cell中旧值来源”归因。
        const Value *FreeArg = getDeallocPointerArg(CB);
        bool IsFreeCellPrecise = true;
        llvm::SmallVector<unsigned, 4> FreeCells =
            resolveCellIDsFromPointer(FreeArg, Svfg, nullptr, &IsFreeCellPrecise,
                                      CellResolveMode::Propagation);
        llvm::SmallVector<OriginCellBinding, 8> FreeBindings =
            collectOriginCellBindingsForCells(CurEval.CellToOrigins, FreeCells);
        // 中文注释：当cell语义无法恢复时，回退到points-to过滤作为保守兜底。
        if (FreeBindings.empty()) {
          llvm::SmallVector<unsigned, 4> FreeAllocOrigins = filterAllocOriginsByFreeArg(
              CB, CurEventOrigins, Svfg, OriginPtsCache);
          FreeBindings = buildUnknownCellBindings(FreeAllocOrigins);
        }
        recordEventForBindings(R, EventKind::Free, Cur->getId(), FreeBindings, Cur,
                               CurEval.Chain);

        llvm::SmallVector<unsigned, 4> FreeOriginIDs =
            extractOriginIDsFromBindings(FreeBindings);
        const bool AllowPreciseFree = IsFreeCellPrecise && FreeCells.size() == 1;

        const bool IsRealloc = isReallocCall(CB);
        const bool IsMustFree = true;
        // 中文注释：当前将free/realloc都按must-free处理；若后续要支持may-free，可在此拆分。
        if (IsMustFree && !FreeOriginIDs.empty()) {
          if (AllowPreciseFree)
            removeOriginsFromState(NextActiveOrigins, NextCellToOrigins,
                                   FreeOriginIDs);
          else
            // 中文注释：非精确free/realloc时做弱截断，仅移除active来源，保留cell映射避免误删。
            removeOriginsFromActiveOnly(NextActiveOrigins, FreeOriginIDs);
          if (IsRealloc) {
            // 中文注释：realloc在非精确场景也保留free事件，并通过弱截断阻断直接值流延续。
          }
        }
      } else if (!hasFormalParmSuccessor(Cur)) {
        // 中文注释：实参节点若无法进入formalparm，则作为一次“外部use”记录。
        llvm::SmallVector<unsigned, 4> ParmCells;
        const Value *ParmV = getNodeValue(Cur);
        if (ParmV)
          ParmCells = resolveCellIDsFromPointer(ParmV, Svfg, nullptr, nullptr,
                                                CellResolveMode::Propagation);
        llvm::SmallVector<OriginCellBinding, 8> ParmBindings =
            collectOriginCellBindingsForCells(CurEval.CellToOrigins, ParmCells);
        if (ParmBindings.empty())
          ParmBindings = buildUnknownCellBindings(CurEventOrigins);
        recordEventForBindings(R, EventKind::Use, Cur->getId(), ParmBindings, Cur,
                               CurEval.Chain);
      }
    }

    if (const auto *St = SVFUtil::dyn_cast<StoreVFGNode>(Cur)) {
      const auto *SI = dyn_cast_or_null<StoreInst>(St->getInst());
      if (SI) {
        bool HasVariableIndex = false;
        bool IsStoreCellPrecise = true;
        llvm::SmallVector<unsigned, 4> StoreCells = resolveCellIDsFromPointer(
            SI->getPointerOperand(), Svfg, &HasVariableIndex, &IsStoreCellPrecise,
            CellResolveMode::Propagation);
        const bool IsWeakUpdate =
            HasVariableIndex || StoreCells.size() != 1;
        const bool AllowPreciseKill = IsStoreCellPrecise && !IsWeakUpdate;
        llvm::SmallVector<unsigned, 4> StoreCellOldOrigins =
            collectOriginsForCells(CurEval.CellToOrigins, StoreCells);

        // 中文注释：按需求仅记录ptrop星级=1的真实store为use。
        if (isOneLevelDerefStore(Cur)) {
          llvm::SmallVector<unsigned, 4> UseOrigins =
              StoreCellOldOrigins.empty() ? CurEventOrigins : StoreCellOldOrigins;
          llvm::SmallVector<OriginCellBinding, 8> StoreUseBindings =
              collectOriginCellBindingsForCells(CurEval.CellToOrigins, StoreCells);
          if (StoreUseBindings.empty())
            StoreUseBindings = buildUnknownCellBindings(UseOrigins);
          recordEventForBindings(R, EventKind::Use, Cur->getId(), StoreUseBindings,
                                 Cur, CurEval.Chain);
        }

        const bool FromVal =
            CurState.InRole == Rule17FlowState::IncomingRole::StoreVal;
        bool FromPtr =
            CurState.InRole == Rule17FlowState::IncomingRole::StorePtr;

        bool FromValWithFallback = FromVal;
        // 中文注释：若边语义无法判定，回退到旧的值相等/points-to判定，避免kill/use被过度过滤。
        if ((!FromValWithFallback || !FromPtr) && CurState.PrevNodeId) {
          const VFGNode *PrevNode = Svfg->getSVFGNode(CurState.PrevNodeId);
          const Value *PrevV = stripSimpleCasts(getNodeValue(PrevNode));
          const Value *ValOp = stripSimpleCasts(SI->getValueOperand());
          const Value *PtrOp = stripSimpleCasts(SI->getPointerOperand());
          if (!FromValWithFallback && PrevV && ValOp && isSameValue(PrevV, ValOp))
            FromValWithFallback = true;
          if (!FromPtr && PrevV && PtrOp && isSameValue(PrevV, PtrOp))
            FromPtr = true;
          if (!FromPtr && PrevV && PtrOp && Svfg && PrevV->getType()->isPointerTy() &&
              PtrOp->getType()->isPointerTy()) {
            DenseSet<PAGNode *> PrevPts = getPointedObjectsByPtrValueAll(PrevV, Svfg);
            DenseSet<PAGNode *> PtrPts = getPointedObjectsByPtrValueAll(PtrOp, Svfg);
            if (hasPointsToIntersection(PrevPts, PtrPts))
              FromPtr = true;
          }
        }

        // 中文注释：统一store语义第一步：ptr侧命中优先；若已知目标槽位有旧来源，也允许记录kill兜底。
        const bool ShouldRecordKill = FromPtr || !StoreCellOldOrigins.empty();
        if (ShouldRecordKill) {
          // 中文注释：后续可选增强（暂不改行为）：
          // 可改为KillOrigins = OldOrigins - RHSOrigins，仅记录“被替换掉的旧来源”，
          // 以减少同源覆盖或新值引入时的误报。
          llvm::SmallVector<OriginCellBinding, 8> KillBindings =
              collectOriginCellBindingsForCells(CurEval.CellToOrigins, StoreCells);
          if (KillBindings.empty())
            KillBindings = buildUnknownCellBindings(StoreCellOldOrigins);
          recordEventForBindings(R, EventKind::Kill, Cur->getId(), KillBindings, Cur,
                                 CurEval.Chain);
          // 中文注释：强更新（单cell且非变量索引）会清空旧值；弱更新仅记录事件不清空。
          if (AllowPreciseKill) {
            for (unsigned CellID : StoreCells)
              NextCellToOrigins.erase(CellID);
          }
        }

        // 中文注释：统一store语义第二步：若值流命中val侧，则解析RHS来源并写回目标cell。
        if (FromValWithFallback) {
          RHSResolveDebugInfo RhsDbg;
          llvm::SmallVector<unsigned, 4> RHSOrigins = resolveOriginsFromRHSValue(
              SI->getValueOperand(), Svfg, CurEval, CurEventOrigins, &RhsDbg);
          // 中文注释：按RHS指针值做来源过滤，避免类型/points-to不匹配来源写入目标槽位。
          RHSOrigins = filterAllocOriginsByPointerValue(
              SI->getValueOperand(), RHSOrigins, Svfg, OriginPtsCache);
          RhsDbg.FinalOrigins = RHSOrigins;
          emitRule17RhsDebugLog(Cur, SI, StoreCells, StoreCellOldOrigins,
                                CurEventOrigins, RhsDbg);
          for (unsigned CellID : StoreCells) {
            if (IsWeakUpdate) {
              llvm::SmallVector<unsigned, 4> &Existing = NextCellToOrigins[CellID];
              mergeOriginIDs(Existing, RHSOrigins);
            } else {
              if (RHSOrigins.empty())
                NextCellToOrigins.erase(CellID);
              else
                NextCellToOrigins[CellID] = RHSOrigins;
            }
          }
          if (!RHSOrigins.empty())
            NextActiveOrigins = RHSOrigins;
        }
      }
    }

    // 中文注释：状态中已无任何来源信息时提前截断，避免无效扩散占用内存。
    if (NextActiveOrigins.empty() && NextCellToOrigins.empty())
      continue;

    for (auto It = Cur->OutEdgeBegin(), Eit = Cur->OutEdgeEnd(); It != Eit; ++It) {
      const VFGEdge *Edge = *It;
      const VFGNode *Dst = Edge ? Edge->getDstNode() : nullptr;
      if (!Dst)
        continue;

      Rule17FlowState NS = CurEval;
      NS.Node = Dst;
      NS.ActiveOrigins = NextActiveOrigins;
      NS.CellToOrigins = NextCellToOrigins;
      NS.InEdgeKind = classifyIncomingEdgeKind(Edge);
      NS.InRole =
          classifyIncomingRoleOnEdge(Cur, Dst, Edge, Svfg, &PAGNodePtsCache);
      NS.PrevNodeId = Cur->getId();
      enrichChainByCrossProcEdge(Cur, Dst, NS);
      pushUniqueState(Q, Visited, NS);
    }
  }
}

} // namespace

void DPPRule17G::Rule1Init() {
  // 中文注释：Rule17 初始化：清理旧状态。
  InputSVFGNodes.clear();
  TaintedSVFNodes.clear();
  UnsafeSVFNodes.clear();
  InputFunctions.clear();
}

bool DPPRule17G::isInputReadingFunction(StringRef FuncName) {
  return InputFunctions.find(FuncName) != InputFunctions.end();
}

unsigned int DPPRule17G::getInputArgStart(StringRef FuncName) {
  if (InputFunctions.find(FuncName) == InputFunctions.end())
    return 0;
  return InputFunctions.lookup(FuncName)->inputArgStart;
}

const VFGNode *DPPRule17G::getVFGNodeFromValue(PAG *Pag, SVFG *Svfg,
                                                const Value *Val) {
  // 中文注释：保留基于 PAG/SVFG 的值到 VFG 节点查询接口。
  if (!Pag || !Svfg || !Val)
    return nullptr;
  if (!Pag->hasValueNode(Val))
    return nullptr;

  NodeID Ptr = Pag->getValueNode(Val);
  if (Ptr == Pag->getBlkPtr() || Ptr == Pag->getNullPtr())
    return nullptr;
  if (!Pag->hasGNode(Ptr))
    return nullptr;

  PAGNode *PNode = Pag->getPAGNode(Ptr);
  return Svfg->getDefSVFGNode(PNode);
}

DenseSet<PAGNode *> DPPRule17G::getPointedObjectsByPtr(const Value *Ptr,
                                                       SVFG *Svfg) {
  DenseSet<PAGNode *> PointsToObjects;
  // 中文注释：保留 PTA 指针分析结果访问接口，返回 points-to 对象集合。
  if (!Ptr || !Svfg)
    return PointsToObjects;

  PAG *Pag = Svfg->getPAG();
  if (!Pag || !Pag->hasValueNode(Ptr))
    return PointsToObjects;

  NodeID PNodeId = Pag->getValueNode(Ptr);
  const NodeBS &Pts = Svfg->getPTA()->getPts(PNodeId);
  for (unsigned Pt : Pts) {
    if (!Pag->hasGNode(Pt))
      continue;
    PAGNode *TargetObj = Pag->getPAGNode(Pt);
    if (TargetObj && TargetObj->hasValue())
      PointsToObjects.insert(TargetObj);
  }

  return PointsToObjects;
}

void DPPRule17G::updateTaintList(SVFG *Svfg, const VFGNode *ArgVNode) {
  (void)Svfg;
  if (!ArgVNode)
    return;
  TaintedSVFNodes.insert(ArgVNode->getId());
}

DPPRule17G::Result DPPRule17G::run(Module &M, AnalysisManager<Module> &AM) {
  Result R{};

  // 中文注释：获取SVF核心对象（SVFG/PAG/CallGraph）。
  auto Init = AM.getResult<SVFInitPass>(M);
  PAG *Pag = Init.SVFParams.pag;
  PTACallGraph *CallGraph = Init.SVFParams.CallGraph;
  SVFG *Svfg = Init.SVFParams.svfg;

  Rule1Init();
  if (!Pag || !CallGraph || !Svfg)
    return R;

  // 中文注释：阶段1：扫描IR收集堆分配调用，并映射到SVFG种子节点。
  llvm::SmallVector<const VFGNode *, 32> AllocSeeds;
  DenseSet<const Value *> AllocCallInsts;
  collectAllocSeeds(M, Pag, Svfg, AllocSeeds, AllocCallInsts);

  // 中文注释：阶段2：从每个alloc种子出发，找第一层可达store，作为Cell传播起点。
  for (const VFGNode *Seed : AllocSeeds) {
    llvm::SmallVector<const VFGNode *, 8> FirstStores = findFirstStores(Seed);
    for (const VFGNode *S : FirstStores) {
      // 中文注释：严格要求first-store是“alloc值写入槽位”的valstore，才作为传播起点。
      if (!isFirstStoreValStoreFromAlloc(S, Seed, Svfg))
        continue;
      traverseSlotFlowFromStore(S, Seed, Svfg, R);
    }
  }

  // 中文注释：对外仍保留PrioritizedPtrMap接口，这里以堆分配调用作为基础对象集合。
  for (const Value *V : AllocCallInsts)
    R.PrioritizedPtrMap.try_emplace(V, 1);

  // 中文注释：兜底逻辑，避免空结果影响DPPAnalysis现有流程。
  if (R.PrioritizedPtrMap.empty()) {
    ValSet AllDataObjects = DPP::GetDataPointerInstructions(Svfg, true);
    for (const Value *DPVal : AllDataObjects)
      R.PrioritizedPtrMap.try_emplace(DPVal, 1);
  }

  return R;
}

raw_ostream &DPPRule17GResult::print(raw_ostream &OS) const {
  OS << "Prioritized data objects by Rule 17:\n";
  for (auto Ptr : PrioritizedPtrMap) {
    const Value *V = Ptr.getFirst();
    auto Score = Ptr.getSecond();
    OS << *V << ", score = " << Score << "\n";
  }

  OS << "Rule17 events detail:\n";
  for (const auto &NodeToEvents : EventRecordsByNode) {
    const unsigned NodeID = NodeToEvents.getFirst();
    const llvm::SmallVector<EventRecord, 2> &Records = NodeToEvents.getSecond();
    for (const EventRecord &Rec : Records) {
      OS << "  [" << eventKindToString(Rec.Kind) << "]"
         << " node=" << NodeID
         << ", origin-cell-binding-count=" << Rec.OriginCellBindings.size()
         << ", origin-cell-bindings=";
      printOriginCellBindings(OS, Rec.OriginCellBindings);
      OS
         << ", alloc-origin-count=" << Rec.AllocOriginIDs.size()
         << ", alloc-origins=";
      printIDList(OS, Rec.AllocOriginIDs);
      OS
         << ", cell-count=" << Rec.CellIDs.size()
         << ", cells=";
      printIDList(OS, Rec.CellIDs);
      OS << ", func=" << Rec.InstFuncName << ", dbg=" << Rec.InstDebugLoc << "\n";
      OS << "    inst: " << Rec.InstText << "\n";
      OS << "    chain-size=" << Rec.Chain.size() << "\n";
      for (size_t I = 0; I < Rec.Chain.size(); ++I) {
        const CallChainStep &Step = Rec.Chain[I];
        OS << "      (" << I << ") "
           << Step.CallerFuncName << " --[" << Step.CallsiteInstText << "]--> "
           << Step.CalleeFuncName;
        OS << " @ " << Step.CallsiteDebugLoc;
        OS << " {" << Step.StepTag << "}\n";
      }
    }
  }

  OS << "Rule17 event summary: use=" << UseNodeIDs.size()
     << ", kill=" << KillNodeIDs.size() << ", free=" << FreeNodeIDs.size()
     << "\n";
  errs() << "Total tainted data objects = " << PrioritizedPtrMap.size() << "\n";
  return OS;
}
