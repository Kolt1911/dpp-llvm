//
// Minimal DPPRule15 pass skeleton (rule15 common run/print behavior).
//

#include "llvm/DPP/DPPRule15.h"
#include "llvm/DPP/DPPTraceInstr.h"
#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/SVFInitPass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include "Graphs/PAG.h"
#include "Graphs/PTACallGraph.h"
#include "Graphs/SVFG.h"
#include "Graphs/SVFGEdge.h"
#include "Graphs/SVFGNode.h"
#include "Graphs/ICFGNode.h"
#include "Graphs/VFGNode.h"
#include "SVF-FE/LLVMModule.h"
#include "SABER/SaberCheckerAPI.h"
#include <algorithm>
#include <chrono>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <tuple>

using namespace llvm;
using namespace llvm::DPP;

#define DEBUG_TYPE "DPPRule15"

AnalysisKey DPPRule15G::Key;
[[maybe_unused]] const char DPPRule15G::RuleName[] = "DPPRule15G";

namespace {

using SteadyClock = std::chrono::steady_clock;

static uint64_t elapsedMs(SteadyClock::time_point T0,
                          SteadyClock::time_point T1) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(T1 - T0).count());
}

static cl::opt<bool> Rule15DumpSVFG(
    "dpp-rule15-dump-svfg",
    cl::desc("Dump SVFG graph (.dot) during DPPRule15 run"),
    cl::init(false));

static cl::opt<std::string> Rule15DumpSVFGPath(
    "dpp-rule15-dump-svfg-path",
    cl::desc("Output path for --dpp-rule15-dump-svfg"),
    cl::init("/tmp/dpp_rule15_runtime_svfg.dot"));

static cl::opt<bool> Rule15LoopDebug(
    "dpp-rule15-loop-debug",
    cl::desc("Print loop monotonicity debug logs in DPPRule15"),
    cl::init(false));

static cl::opt<int> Rule15CFGWindowDepth(
    "dpp-rule15-cfg-window-depth",
    cl::desc("CFG forward window depth for per-free event collection (-1 means unlimited)"),
    cl::init(-1));

static cl::opt<bool> Rule15StepsDebug(
    "dpp-rule15-steps-debug",
    cl::desc("Print forward-steps building logs in DPPRule15"),
    cl::init(false));

static cl::opt<std::string> Rule15StepsDebugFunc(
    "dpp-rule15-steps-debug-func",
    cl::desc("Comma-separated function names for --dpp-rule15-steps-debug (empty means all)"),
    cl::init(""));

static cl::opt<bool> Rule15EnableAliasXProc(
    "dpp-rule15-enable-aliasxproc",
    cl::desc("Enable independent alias-xproc analysis in DPPRule15"),
    cl::init(true));

// === Minimal SVFG-backed backward collection types ===

enum class PtrStageStepKind : uint8_t {
  Load,
  Gep,
  Cast,
  ValStore
};

struct PtrStageStep {
  PtrStageStepKind Kind = PtrStageStepKind::Load;
  unsigned LoadDepth = 0;
  llvm::SmallVector<int64_t, 4> Indices;
  // 仅用于循环中 gep(var) 单调性判定，不参与日志输出。
  llvm::SmallVector<const Value *, 4> IndexValues;
};

enum class PropagationKind : uint8_t {
  Normal,
  FormalOutPathLoad,
  // 跨过程别名值流命中的风险 use（由 free 锚点触发）。
  AliasXProcUse,
  FreeCall
};

struct Propagation {
  PropagationKind Kind = PropagationKind::Normal;
  const Instruction *Inst = nullptr;
  const Function *Func = nullptr;
  bool FromActualParm = false;
  const Value *TailVal = nullptr;
  // 跨函数合并场景：Anchor 所在函数中的“进入 callee 的调用点”。
  // 用于沿用 caller 的 CFG 可达性约束。
  const Instruction *AnchorGateway = nullptr;
  unsigned CrceDepth = 0;
  // 仅对 Kind==FreeCall 有意义：
  // bit0: 当前函数内（含现有 local/parent/ret/crce 规则）已判定 kill。
  // bit1: CECR 虚拟 free 条目（用于避免作为 CECR 合并基底重复参与拼接）。
  uint8_t FreeKillMask = 0;
};
static constexpr uint8_t kFreeKillBit = 1u << 0;
static constexpr uint8_t kFreeVirtualBit = 1u << 1;

struct StepsEntry {
  enum class ScopeKind : uint8_t {
    Full,
    CECRSlice
  };
  llvm::SmallVector<PtrStageStep, 8> Steps;
  llvm::SmallVector<Propagation, 4> Propagations;
  ScopeKind Scope = ScopeKind::Full;
  const Instruction *ScopeAnchorInst = nullptr;
  const CallBase *ScopeCallSiteInst = nullptr;
};

// caller-callee (crce) 连接信息（阶段1：只做识别与定位，不做合并分析）。
struct CrceSummaryKey {
  const Function *Callee = nullptr;
  const SVF::FormalParmVFGNode *Formal = nullptr;
  const Value *DefOrigin = nullptr;
};

struct CrceEdge {
  const Function *Caller = nullptr;
  const Instruction *AnchorFree = nullptr;
  const CallBase *CallSite = nullptr;
  const Function *Callee = nullptr;
  const SVF::ActualParmVFGNode *ActualParm = nullptr;
  unsigned Depth = 0;
  llvm::SmallVector<CrceSummaryKey, 4> CalleeSummaries;
};

struct CrceMergedEntry {
  const Function *Caller = nullptr;
  const Function *Callee = nullptr;
  const Instruction *CallInst = nullptr;
  const Instruction *AnchorGateway = nullptr;
  unsigned Depth = 0;
  llvm::SmallVector<PtrStageStep, 8> CallerSteps;
  llvm::SmallVector<PtrStageStep, 8> CalleeStepsRaw;
  llvm::SmallVector<PtrStageStep, 8> CalleeStepsTrimmed;
  llvm::SmallVector<PtrStageStep, 16> MergedSteps;
  llvm::SmallVector<Propagation, 8> MergedPropagations;
  const Value *CalleeDefOrigin = nullptr;
  // 便于调试：该 callee steps 对应的第一个终止传播节点（非 load/gep/cast）。
  const Instruction *CalleeFirstTerminalInst = nullptr;
  PropagationKind CalleeFirstTerminalKind = PropagationKind::Normal;
  bool HasCalleeFirstTerminal = false;
  llvm::SmallVector<const Function *, 8> TraceFuncs;
  llvm::SmallVector<const CallBase *, 8> TraceCalls;
};

enum class PtrStageKeyKind : uint8_t {
  Formal,
  Global,
  Local
};

struct PtrStageRecord {
  PtrStageKeyKind Kind = PtrStageKeyKind::Local;
  const Argument *Formal = nullptr;
  const GlobalValue *Global = nullptr;
  llvm::SmallVector<PtrStageStep, 4> Steps;
};

enum class ValueOriginKind : uint8_t {
  Unknown,
  Formal,
  Local,
  Global
};

struct ValueOriginInfo {
  ValueOriginKind Kind = ValueOriginKind::Unknown;
  const SVF::FormalParmVFGNode *Formal = nullptr;
  bool HasActualParam = false;
  bool HasCallerActual = false;
};

struct BackwardCollectStats {
  uint64_t BackwardVisited = 0;
  uint64_t BackwardMaxWorklist = 0;
  uint64_t StageVisited = 0;
  uint64_t StageMaxWorklist = 0;
  uint64_t StageRecords = 0;
  uint64_t StageSteps = 0;
};

struct BackwardSourceInfo {
  SmallPtrSet<const SVF::FormalParmVFGNode *, 8> FormalParams;
  llvm::SmallVector<const Instruction *, 8> EscapeLoads;
  SmallPtrSet<const GlobalValue *, 4> GlobalBases;
  llvm::SmallVector<const Value *, 4> OriginValues;
  llvm::SmallVector<const Value *, 4> DefOriginValues;
  const Value *DefOriginValue = nullptr;
  // 从 DefOrigin 到当前 anchor 的步骤（forward 顺序）。
  llvm::SmallVector<PtrStageStep, 8> DefOriginSteps;
  int DefOriginMSSAPhiId = -1;
  bool EscapeFound = false;
  bool EscapeAfterFree = false;
  bool HasGlobalOrigin = false;
  bool HasInternalOrigin = false;
  bool HasUnknownOrigin = false;
  bool SawStore = false;
};

static constexpr int64_t kVarIndexSentinel =
    std::numeric_limits<int64_t>::min();

// Steps 列表类型（每个 DefOrigin 缓存多条 steps）。
using StepsList = llvm::SmallVector<StepsEntry, 8>;

static bool stepsEntryScopeMatch(const StepsEntry &E, StepsEntry::ScopeKind K,
                                 const Instruction *AnchorInst,
                                 const CallBase *CallSiteInst) {
  if (E.Scope != K)
    return false;
  if (E.Scope == StepsEntry::ScopeKind::Full)
    return true;
  return E.ScopeAnchorInst == AnchorInst && E.ScopeCallSiteInst == CallSiteInst;
}

// Forward declaration for helpers used early.
static const Value *getValueFromPAGNode(const SVF::PAGNode *PN);
static bool sameSlotBase(const Value *A, const Value *B);
static const Instruction *getNodeInst(const SVF::SVFGNode *N);
static const SVF::SVFFunction *getSVFFunction(const Function *F);

// === 轻量级工具函数（来自备份逻辑的最小子集） ===

// 去掉指针转换/常量表达式的层次，保留可能的 GEP 作为 slot。
static const Value *stripSlotCasts(const Value *V) {
  if (!V || !V->getType()->isPointerTy())
    return nullptr;
  const Value *Cur = V;
  for (;;) {
    if (isa<GetElementPtrInst>(Cur) || isa<GEPOperator>(Cur))
      return Cur;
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
    return Cur;
  }
}

// 判定常量/空值。
static bool isNullLike(const Value *V) {
  if (!V)
    return false;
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

// 只比较同一指针值流的直接/去 cast 后相等。
static bool sameValueOrCasts(const Value *A, const Value *B) {
  if (!A || !B)
    return false;
  if (!A->getType()->isPointerTy() || !B->getType()->isPointerTy())
    return false;
  if (A == B)
    return true;
  const Value *SA = A->stripPointerCasts();
  const Value *SB = B->stripPointerCasts();
  return SA && SA == SB;
}

// 判断 SVFG 节点是否对应某个指针值（用于 GEP 仅追 base 的入边）。
static bool svfgNodeMatchesValue(const SVF::SVFGNode *N, const Value *V) {
  if (!N || !V)
    return false;
  V = V->stripPointerCasts();
  if (!V)
    return false;
  if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(N)) {
    const Instruction *I = Stmt->getInst();
    if (I && sameValueOrCasts(I, V))
      return true;
  }
  if (const auto *FP = dyn_cast<SVF::FormalParmVFGNode>(N)) {
    const Value *PV = getValueFromPAGNode(FP->getParam());
    if (PV && sameValueOrCasts(PV, V))
      return true;
  }
  if (const auto *AP = dyn_cast<SVF::ActualParmVFGNode>(N)) {
    const Value *PV = getValueFromPAGNode(AP->getParam());
    if (PV && sameValueOrCasts(PV, V))
      return true;
  }
  return false;
}

// 对 steps 构建做一致性约束：
// 仅当 SVFG 节点类型与其对应 IR 指令语义一致时，才让该节点参与 steps 语义判定。
// 例如：LoadVFGNode/StoreVFGNode/GepVFGNode 但 Inst 实际是 call（库函数内存建模）时，
// 不在当前节点做 use/kill/propagation 判定，避免产生“跨过真实 load/gep 链”的伪路径。
static bool isStepNodeInstMismatch(const SVF::SVFGNode *N,
                                   const Instruction *I) {
  if (!N || !I)
    return false;
  // 仅允许 StmtSVFGNode 参与 load/gep/cast/store 的 step 语义。
  // 对 MSSA-PHI 等非 Stmt 节点，即使 getNodeInst() 回退到了某条块内指令，
  // 也不把该指令当作当前节点的 step，避免出现伪造的连续 load steps。
  if (!isa<SVF::StmtSVFGNode>(N)) {
    if (isa<LoadInst>(I) || isa<StoreInst>(I) || isa<CastInst>(I) ||
        isa<GEPOperator>(I))
      return true;
  }
  switch (N->getNodeKind()) {
  case SVF::VFGNode::Load:
    return !isa<LoadInst>(I);
  case SVF::VFGNode::Store:
    return !isa<StoreInst>(I);
  case SVF::VFGNode::Gep:
    return !isa<GEPOperator>(I);
  default:
    return false;
  }
}

// 指针层级深度。
static unsigned getPointerDepth(const Type *Ty) {
  unsigned Depth = 0;
  const Type *Cur = Ty;
  while (Cur && Cur->isPointerTy()) {
    ++Depth;
    Cur = Cur->getPointerElementType();
  }
  return Depth;
}

// load 的指针操作数层级。
static unsigned getLoadOperandDepth(const LoadInst *LI) {
  if (!LI)
    return 0;
  // 直接使用指针操作数类型，避免将 0,0 GEP 误当作 cast 而剥掉层级。
  const Value *Ptr = LI->getPointerOperand();
  const Type *Ty = Ptr ? Ptr->getType() : nullptr;
  return Ty ? getPointerDepth(Ty) : 0;
}

// 指令顺序与行号（用于 free 前后关系判断）。
static void buildInstOrder(const Function *F,
                           DenseMap<const Instruction *, unsigned> &Out) {
  Out.clear();
  if (!F)
    return;
  unsigned Order = 0;
  for (const Instruction &I : instructions(*F))
    Out[&I] = Order++;
}

static unsigned getInstLine(const Instruction *I) {
  if (!I)
    return 0;
  const DebugLoc &DL = I->getDebugLoc();
  if (!DL)
    return 0;
  return DL.getLine();
}

// 函数内 CFG 前向可达判断（可复用）：同块比较指令顺序，跨块用 CFG 可达。
static bool isInstructionForwardReachableInFunction(const Instruction *From,
                                                    const Instruction *To) {
  if (!From || !To)
    return false;
  const Function *FFrom = From->getFunction();
  const Function *FTo = To->getFunction();
  if (!FFrom || !FTo || FFrom != FTo)
    return false;
  const BasicBlock *BFrom = From->getParent();
  const BasicBlock *BTo = To->getParent();
  if (!BFrom || !BTo)
    return false;

  // 同一基本块：To 必须在 From 之后。
  if (BFrom == BTo) {
    bool SeenFrom = false;
    for (const Instruction &I : *BFrom) {
      if (&I == From) {
        SeenFrom = true;
        continue;
      }
      if (&I == To)
        return SeenFrom;
    }
    return false;
  }

  // 不同基本块：仅需判断基本块层面的前向可达性。
  return isPotentiallyReachable(BFrom, BTo);
}

// 从 Anchor 到 Target，是否存在一条“在遇到任何 kill 之前即可到达 Target”的路径。
// 若存在该路径，则说明 Target 不能被 kill 全路径覆盖。
static bool isReachableFromAnchorBeforeAnyKill(
    const Instruction *Anchor, const Instruction *Target,
    const DenseSet<const Instruction *> &KillSet) {
  if (!Anchor || !Target)
    return false;
  const Function *F = Anchor->getFunction();
  if (!F || Target->getFunction() != F)
    return false;
  const BasicBlock *StartBB = Anchor->getParent();
  if (!StartBB)
    return false;

  struct State {
    const BasicBlock *BB = nullptr;
    bool StartAfterAnchor = false;
  };
  llvm::SmallVector<State, 64> Q;
  DenseSet<size_t> Visited;
  Q.push_back({StartBB, true});
  Visited.insert(hash_combine(StartBB, true));

  size_t Head = 0;
  while (Head < Q.size()) {
    const State S = Q[Head++];
    if (!S.BB)
      continue;
    bool Started = !S.StartAfterAnchor;
    bool BlockedByKill = false;
    for (const Instruction &I : *S.BB) {
      if (!Started) {
        if (&I == Anchor)
          Started = true;
        continue;
      }
      if (&I == Target)
        return true;
      if (KillSet.contains(&I)) {
        BlockedByKill = true;
        break;
      }
    }
    if (BlockedByKill)
      continue;
    for (const BasicBlock *Succ : successors(S.BB)) {
      if (!Succ)
        continue;
      const size_t K = hash_combine(Succ, false);
      if (!Visited.insert(K).second)
        continue;
      Q.push_back({Succ, false});
    }
  }
  return false;
}

// 函数内“是否可回到该指令所在位置”的近似判定（用于循环场景复用）。
static bool isInstructionRevisitReachableInFunction(const Instruction *I) {
  if (!I)
    return false;
  const Function *F = I->getFunction();
  const BasicBlock *BB = I->getParent();
  if (!F || !BB)
    return false;

  // 只要存在从 BB 的某个后继回到 BB 的路径，即认为该点可在后续迭代再次到达。
  for (const BasicBlock *Succ : successors(BB)) {
    if (!Succ)
      continue;
    if (Succ == BB)
      return true;
    if (isPotentiallyReachable(Succ, BB))
      return true;
  }
  return false;
}

// 统一的“Anchor -> propagation”可达性判定：
// - 同函数：直接按指令前向可达；
// - 跨函数：使用 AnchorGateway（caller 中进入 callee 的调用点）做可达性约束。
static bool isPropagationReachableFromAnchor(const Instruction *Anchor,
                                             const Propagation &P) {
  if (!Anchor || !P.Inst)
    return false;
  const Function *AF = Anchor->getFunction();
  const Function *UF = P.Inst->getFunction();
  if (AF && UF && AF == UF)
    return isInstructionForwardReachableInFunction(Anchor, P.Inst);
  if (P.AnchorGateway && P.AnchorGateway->getFunction() == AF)
    return isInstructionForwardReachableInFunction(Anchor, P.AnchorGateway);
  return false;
}

// 仅用于 CRCE/callee 场景：判断某个目标指令是否被同函数内的 kill 集合覆盖。
// 规则：K 与 Target 同函数，且 K dominates Target，且 K->Target 可达，
// 且非 Target->K（避免循环/回边下的先后不确定）。
static bool isCoveredByKillInFunction(
    const Instruction *Target, ArrayRef<const Instruction *> KillInsts,
    DenseMap<const Function *, std::unique_ptr<DominatorTree>> &DTCache,
    const Instruction *Anchor = nullptr) {
  if (!Target)
    return false;
  const Function *F = Target->getFunction();
  if (!F)
    return false;

  // 中文注释：传入 Anchor 时，优先使用“free/realloc 锚点语义”：
  // 1) Target 必须从 Anchor 可达；
  // 2) 不允许存在 Anchor->Target 且途中不经过任何 kill 的路径；
  // 3) 至少存在一个 Anchor->Kill->Target 的时序链。
  if (Anchor && Anchor->getFunction() == F) {
    DenseSet<const Instruction *> KillSet;
    llvm::SmallVector<const Instruction *, 8> KillsInFunc;
    for (const Instruction *K : KillInsts) {
      if (!K || K->getFunction() != F)
        continue;
      if (KillSet.insert(K).second)
        KillsInFunc.push_back(K);
    }
    if (KillsInFunc.empty())
      return false;
    if (!isInstructionForwardReachableInFunction(Anchor, Target))
      return false;
    if (isReachableFromAnchorBeforeAnyKill(Anchor, Target, KillSet))
      return false;
    for (const Instruction *K : KillsInFunc) {
      if (!isInstructionForwardReachableInFunction(Anchor, K))
        continue;
      if (!isInstructionForwardReachableInFunction(K, Target))
        continue;
      if (isInstructionForwardReachableInFunction(Target, K))
        continue;
      return true;
    }
    return false;
  }

  DominatorTree *DT = nullptr;
  auto It = DTCache.find(F);
  if (It == DTCache.end()) {
    auto NewDT = std::make_unique<DominatorTree>(
        *const_cast<Function *>(F));
    DT = NewDT.get();
    DTCache.try_emplace(F, std::move(NewDT));
  } else {
    DT = It->second.get();
  }
  if (!DT)
    return false;

  for (const Instruction *K : KillInsts) {
    if (!K || K->getFunction() != F)
      continue;
    if (!isInstructionForwardReachableInFunction(K, Target))
      continue;
    if (isInstructionForwardReachableInFunction(Target, K))
      continue;
    if (DT->dominates(K, Target))
      return true;
  }
  return false;
}

static const SVF::SVFGNode *getSVFGNodeForValue(
    const Value *V,
    const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap) {
  if (!V || !InstMap)
    return nullptr;
  const Value *S = V->stripPointerCasts();
  const auto *I = dyn_cast_or_null<Instruction>(S);
  if (!I)
    return nullptr;
  auto It = InstMap->find(I);
  if (It == InstMap->end())
    return nullptr;
  return It->second;
}

static void collectSlotDefNodesBySVFG(
    const SVF::SVFGNode *Start, const Function *F,
    DenseSet<const SVF::SVFGNode *> &OutDefs) {
  OutDefs.clear();
  if (!Start || !F)
    return;
  SmallPtrSet<const SVF::SVFGNode *, 32> Visited;
  llvm::SmallVector<const SVF::SVFGNode *, 64> WL;
  WL.push_back(Start);
  Visited.insert(Start);
  const SVF::SVFFunction *SF = getSVFFunction(F);
  if (!SF)
    return;

  auto sameFuncNode = [&](const SVF::SVFGNode *N) {
    if (!N)
      return false;
    const SVF::ICFGNode *IC = N->getICFGNode();
    return IC && IC->getFun() == SF;
  };

  while (!WL.empty()) {
    const SVF::SVFGNode *Cur = WL.pop_back_val();
    if (!sameFuncNode(Cur))
      continue;
    const Instruction *CurInst = getNodeInst(Cur);

    if (isa<SVF::IntraMSSAPHISVFGNode>(Cur) || isa<SVF::InterMSSAPHISVFGNode>(Cur)) {
      OutDefs.insert(Cur);
      continue;
    }
    if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Cur)) {
      if (isa<StoreInst>(Stmt->getInst())) {
        OutDefs.insert(Cur);
        continue;
      }
    }

    const Value *FollowBase = nullptr;
    if (const auto *LI = dyn_cast_or_null<LoadInst>(CurInst))
      FollowBase = LI->getPointerOperand();
    else if (const auto *GEP = dyn_cast_or_null<GEPOperator>(CurInst))
      FollowBase = GEP->getPointerOperand();
    else if (const auto *CI = dyn_cast_or_null<CastInst>(CurInst))
      FollowBase = CI->getOperand(0);

    for (auto ItE = Cur->InEdgeBegin(), EndE = Cur->InEdgeEnd(); ItE != EndE;
         ++ItE) {
      const SVF::SVFGEdge *E = *ItE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge()))
        continue;
      const SVF::SVFGNode *Src = E->getSrcNode();
      if (!Src || !sameFuncNode(Src))
        continue;
      if (FollowBase && !svfgNodeMatchesValue(Src, FollowBase))
        continue;
      if (Visited.insert(Src).second)
        WL.push_back(Src);
    }
  }
}

static bool sameSlotBySvfgFlow(
    const Value *A, const Value *B, const Function *F,
    const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap) {
  if (!A || !B || !F || !InstMap)
    return false;
  const SVF::SVFGNode *NA = getSVFGNodeForValue(A, InstMap);
  const SVF::SVFGNode *NB = getSVFGNodeForValue(B, InstMap);
  if (!NA || !NB)
    return false;

  DenseSet<const SVF::SVFGNode *> DA;
  DenseSet<const SVF::SVFGNode *> DB;
  collectSlotDefNodesBySVFG(NA, F, DA);
  collectSlotDefNodesBySVFG(NB, F, DB);
  if (DA.empty() || DB.empty())
    return false;
  for (const SVF::SVFGNode *D : DA) {
    if (DB.count(D))
      return true;
  }
  return false;
}

// TODO(rule15/effective-null-kill): 当前实现仍不稳定，不能保证“有效 null kill”
// 语义在所有 IR/SVFG 形态下都正确识别；目前仅作为实验性近似逻辑使用。
//
// 逻辑说明（期望语义）：
// 1) 目标 store 必须是“向某个指针槽位写入 null”；
// 2) 该 store 所在块的前驱必须是条件分支块；
// 3) 条件必须是“同一槽位值 与 null 比较”（icmp eq/ne）；
// 4) 且进入 store 块的那条边对应“槽位值为非空”的分支；
// 5) 若满足 1~4，则将该 guard 分支视为覆盖点（语义上代表：
//    非空分支执行 store null；空分支跳过但本就为 null）。
//
// 返回守卫分支指令（作为语义覆盖点）；否则返回空。
static const BranchInst *findEffectiveNullKillGuard(
    const StoreInst *SI,
    const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap) {
  if (!SI)
    return nullptr;
  if (!isNullLike(SI->getValueOperand()))
    return nullptr;
  const Value *StorePtr = SI->getPointerOperand();
  if (!StorePtr)
    return nullptr;
  const BasicBlock *StoreBB = SI->getParent();
  if (!StoreBB)
    return nullptr;
  const Function *F = SI->getFunction();
  if (!F)
    return nullptr;

  for (const BasicBlock *Pred : predecessors(StoreBB)) {
    if (!Pred)
      continue;
    const auto *BI = dyn_cast<BranchInst>(Pred->getTerminator());
    if (!BI || !BI->isConditional())
      continue;
    const unsigned SuccIdx =
        (BI->getSuccessor(0) == StoreBB ? 0 : (BI->getSuccessor(1) == StoreBB ? 1 : 2));
    if (SuccIdx > 1)
      continue;

    const auto *Cmp = dyn_cast<ICmpInst>(BI->getCondition());
    if (!Cmp)
      continue;

    const Value *Op0 = Cmp->getOperand(0);
    const Value *Op1 = Cmp->getOperand(1);
    const bool Op0Slot = sameSlotBySvfgFlow(Op0, StorePtr, F, InstMap);
    const bool Op1Slot = sameSlotBySvfgFlow(Op1, StorePtr, F, InstMap);
    const bool Op0Null = isNullLike(Op0);
    const bool Op1Null = isNullLike(Op1);
    if (!((Op0Slot && Op1Null) || (Op1Slot && Op0Null)))
      continue;

    bool TrueIsNonNull = false;
    bool FalseIsNonNull = false;
    if (Cmp->getPredicate() == ICmpInst::ICMP_NE) {
      TrueIsNonNull = true;
      FalseIsNonNull = false;
    } else if (Cmp->getPredicate() == ICmpInst::ICMP_EQ) {
      TrueIsNonNull = false;
      FalseIsNonNull = true;
    } else {
      continue;
    }

    const bool EdgeIsTrue = (SuccIdx == 0);
    const bool ThisEdgeNonNull = EdgeIsTrue ? TrueIsNonNull : FalseIsNonNull;
    if (!ThisEdgeNonNull)
      continue;
    return BI;
  }
  return nullptr;
}

// 父指针 kill 规则的路径约束：成员指针所在分析点之后的所有路径都应到达 kill。
// 实现为同函数内的 post-dominance（Kill post-dominates Anchor）。
static bool allMemberPathsReachKill(
    const Instruction *Anchor, const Instruction *Kill,
    DenseMap<const Function *, std::unique_ptr<PostDominatorTree>> &PDTCache) {
  if (!Anchor || !Kill)
    return false;
  const Function *AF = Anchor->getFunction();
  const Function *KF = Kill->getFunction();
  if (!AF || !KF || AF != KF)
    return false;

  PostDominatorTree *PDT = nullptr;
  auto It = PDTCache.find(AF);
  if (It == PDTCache.end()) {
    auto NewPDT = std::make_unique<PostDominatorTree>(
        *const_cast<Function *>(AF));
    PDT = NewPDT.get();
    PDTCache.try_emplace(AF, std::move(NewPDT));
  } else {
    PDT = It->second.get();
  }
  if (!PDT)
    return false;
  return PDT->dominates(Kill, Anchor);
}

// 计算从 Anchor 基本块出发、前向最多 MaxDepth 跳可达的基本块最短层数。
static void collectForwardBBMinDepth(const Instruction *AnchorInst,
                                     unsigned MaxDepth,
                                     DenseMap<const BasicBlock *, unsigned> &Out) {
  Out.clear();
  if (!AnchorInst || !AnchorInst->getParent())
    return;
  const BasicBlock *Start = AnchorInst->getParent();
  llvm::SmallVector<const BasicBlock *, 32> Q;
  Out[Start] = 0;
  Q.push_back(Start);
  size_t Head = 0;
  while (Head < Q.size()) {
    const BasicBlock *BB = Q[Head++];
    unsigned D = Out.lookup(BB);
    if (D >= MaxDepth)
      continue;
    for (const BasicBlock *Succ : successors(BB)) {
      if (!Succ)
        continue;
      auto It = Out.find(Succ);
      if (It != Out.end() && It->second <= D + 1)
        continue;
      Out[Succ] = D + 1;
      Q.push_back(Succ);
    }
  }
}

// ret-kill 常量判定：
// - ret null: kill
// - ret ConstantInt(任意值): kill
// - ret void: 非 kill
static bool isRetKillConstantRet(const ReturnInst *RI) {
  if (!RI)
    return false;
  const Value *RV = RI->getReturnValue();
  if (!RV)
    return false; // ret void 不是 ret-kill
  if (isNullLike(RV))
    return true;
  return isa<ConstantInt>(RV);
}

static bool isInstAfterAnchorInSameBB(const Instruction *AnchorInst,
                                      const Instruction *I) {
  if (!AnchorInst || !I)
    return false;
  if (AnchorInst->getParent() != I->getParent())
    return false;
  bool SeenAnchor = false;
  for (const Instruction &Cur : *AnchorInst->getParent()) {
    if (&Cur == AnchorInst) {
      SeenAnchor = true;
      continue;
    }
    if (&Cur == I)
      return SeenAnchor;
  }
  return false;
}

// 指令是否位于“free 之后同块 + 前向 CFG 可达的 MaxDepth 基本块窗口”内。
static bool isInstInRetWindow(
    const Instruction *AnchorInst, const Instruction *I, unsigned MaxDepth,
    const DenseMap<const BasicBlock *, unsigned> &WindowBBDepth) {
  if (!AnchorInst || !I)
    return false;
  if (AnchorInst->getFunction() != I->getFunction())
    return false;
  const BasicBlock *ABB = AnchorInst->getParent();
  const BasicBlock *IBB = I->getParent();
  if (!ABB || !IBB)
    return false;
  auto It = WindowBBDepth.find(IBB);
  if (It == WindowBBDepth.end())
    return false;
  if (It->second > MaxDepth)
    return false;
  if (ABB == IBB)
    return isInstAfterAnchorInSameBB(AnchorInst, I);
  return isInstructionForwardReachableInFunction(AnchorInst, I);
}

enum class RetKillReqKind : uint8_t {
  DirectConst,       // ret 直接是 null 或常量
  ReturnSlotLoad,    // ret 是 load 某返回槽
  Unsupported        // 无法识别的返回形式
};

struct RetKillRequirement {
  RetKillReqKind Kind = RetKillReqKind::Unsupported;
  const Value *ReturnSlot = nullptr;
};

// 从函数“最后一个基本块”的 return 形式提取 ret-kill 规则。
static RetKillRequirement getRetKillRequirement(const Function *F) {
  RetKillRequirement Req;
  if (!F || F->empty())
    return Req;
  const BasicBlock &LastBB = F->back();
  const auto *RI = dyn_cast<ReturnInst>(LastBB.getTerminator());
  if (!RI)
    return Req;
  const Value *RV = RI->getReturnValue();
  if (!RV) {
    // ret void 不参与 ret-kill。
    Req.Kind = RetKillReqKind::Unsupported;
    return Req;
  }
  if (isNullLike(RV) || isa<ConstantInt>(RV)) {
    Req.Kind = RetKillReqKind::DirectConst;
    return Req;
  }
  if (const auto *LI = dyn_cast<LoadInst>(RV)) {
    Req.Kind = RetKillReqKind::ReturnSlotLoad;
    Req.ReturnSlot = stripSlotCasts(LI->getPointerOperand());
    if (!Req.ReturnSlot)
      Req.Kind = RetKillReqKind::Unsupported;
    return Req;
  }
  return Req;
}

static bool isStoreToRetSlot(const StoreInst *SI, const Value *RetSlot) {
  if (!SI || !RetSlot)
    return false;
  const Value *Ptr = stripSlotCasts(SI->getPointerOperand());
  return Ptr && sameValueOrCasts(Ptr, RetSlot);
}

// 对返回槽的 store 覆盖语义：
// - store null 或 ConstantInt: 视为“已 kill”
// - 其他 store: 覆盖为“未 kill”
static void updateRetSlotKillState(const StoreInst *SI, const Value *RetSlot,
                                   bool &SlotKilled) {
  if (!isStoreToRetSlot(SI, RetSlot))
    return;
  const Value *Stored = SI->getValueOperand();
  const Value *S = Stored ? stripSlotCasts(Stored) : nullptr;
  if (!S)
    S = Stored;
  SlotKilled = (S && (isNullLike(S) || isa<ConstantInt>(S)));
}

static bool returnSatisfiesRetKillReq(const ReturnInst *RI,
                                      const RetKillRequirement &Req,
                                      bool SlotKilled) {
  if (!RI)
    return false;
  if (Req.Kind == RetKillReqKind::DirectConst)
    return isRetKillConstantRet(RI);
  if (Req.Kind != RetKillReqKind::ReturnSlotLoad || !Req.ReturnSlot)
    return false;

  const Value *RV = RI->getReturnValue();
  if (!RV)
    return false;
  if (isNullLike(RV))
    return true;
  if (const auto *LI = dyn_cast<LoadInst>(RV)) {
    const Value *Ptr = stripSlotCasts(LI->getPointerOperand());
    if (Ptr && sameValueOrCasts(Ptr, Req.ReturnSlot))
      return SlotKilled;
  }
  return false;
}

// 检查从 Anchor 出发，所有前向路径是否都在 MaxDepth 基本块内满足“返回安全”：
// - 直接 ret null 或常量（ret void 不算）；或
// - ret 从返回槽 load，且路径上对该槽有 null/常量覆盖。
static bool allForwardPathsRetSafeWithinDepth(const Instruction *AnchorInst,
                                              unsigned MaxDepth) {
  if (!AnchorInst || !AnchorInst->getParent())
    return false;
  const Function *F = AnchorInst->getFunction();
  RetKillRequirement Req = getRetKillRequirement(F);
  if (Req.Kind == RetKillReqKind::Unsupported)
    return false;

  struct Key {
    const BasicBlock *BB = nullptr;
    unsigned Depth = 0;
    bool SlotKilledIn = false;
  };
  struct KeyInfo {
    static Key getEmptyKey() {
      return {DenseMapInfo<const BasicBlock *>::getEmptyKey(), ~0u, false};
    }
    static Key getTombstoneKey() {
      return {DenseMapInfo<const BasicBlock *>::getTombstoneKey(), ~0u, false};
    }
    static unsigned getHashValue(const Key &K) {
      return hash_combine(K.BB, K.Depth, K.SlotKilledIn);
    }
    static bool isEqual(const Key &A, const Key &B) {
      return A.BB == B.BB && A.Depth == B.Depth &&
             A.SlotKilledIn == B.SlotKilledIn;
    }
  };

  DenseMap<Key, bool, KeyInfo> Memo;
  std::function<bool(const BasicBlock *, unsigned, bool)> Check =
      [&](const BasicBlock *BB, unsigned Depth, bool SlotKilledIn) -> bool {
    if (!BB)
      return false;
    if (Depth > MaxDepth)
      return false;
    Key K{BB, Depth, SlotKilledIn};
    auto ItM = Memo.find(K);
    if (ItM != Memo.end())
      return ItM->second;

    bool SlotKilled = SlotKilledIn;
    bool AfterAnchor = !(Depth == 0 && BB == AnchorInst->getParent());
    for (const Instruction &I : *BB) {
      if (!AfterAnchor) {
        if (&I == AnchorInst)
          AfterAnchor = true;
        continue;
      }
      if (Req.Kind == RetKillReqKind::ReturnSlotLoad) {
        if (const auto *SI = dyn_cast<StoreInst>(&I))
          updateRetSlotKillState(SI, Req.ReturnSlot, SlotKilled);
      }
    }

    const Instruction *TI = BB->getTerminator();
    if (const auto *RI = dyn_cast_or_null<ReturnInst>(TI)) {
      bool OK = returnSatisfiesRetKillReq(RI, Req, SlotKilled);
      Memo[K] = OK;
      return OK;
    }
    if (Depth == MaxDepth) {
      Memo[K] = false;
      return false;
    }
    if (!TI || succ_empty(BB)) {
      Memo[K] = false;
      return false;
    }
    for (const BasicBlock *Succ : successors(BB)) {
      if (!Check(Succ, Depth + 1, SlotKilled)) {
        Memo[K] = false;
        return false;
      }
    }
    Memo[K] = true;
    return true;
  };

  return Check(AnchorInst->getParent(), 0, false);
}

// Return-kill 规则：在 5 个基本块窗口内，
// 全路径满足“ret null/常量（ret void 不算）或 ret 从返回槽 load 且槽已被 null/常量覆盖”，
// 且窗口内无 use/escape 事件。
static bool isRetWindowKill(
    const Instruction *AnchorInst, const BackwardSourceInfo &SourceInfo,
    ArrayRef<Propagation> MatchedTrueUses, ArrayRef<Propagation> MatchedRelated,
    const Instruction *&KillInstOut) {
  KillInstOut = nullptr;
  if (!AnchorInst)
    return false;
  // NOTE: 这里原本限制“仅限局部来源”，用于避免把来自 formal/global 的
  // 值错误判成 ret-kill（即：存在 FormalParams 或 GlobalOrigin 时直接拒绝）。
  // 目前按调试需求临时注释掉，允许 formal/global 来源也进入 ret-kill 判定路径。
  // if (!SourceInfo.FormalParams.empty() || SourceInfo.HasGlobalOrigin)
  //   return false;

  static constexpr unsigned kRetKillWindowDepth = 5;
  DenseMap<const BasicBlock *, unsigned> WindowBBDepth;
  collectForwardBBMinDepth(AnchorInst, kRetKillWindowDepth, WindowBBDepth);

  auto isEscapePropagation = [](const Propagation &U) {
    if (U.Kind == PropagationKind::FormalOutPathLoad)
      return true;
    if (U.Kind == PropagationKind::AliasXProcUse)
      return true;
    if (U.FromActualParm) {
      const auto *CB = dyn_cast_or_null<CallBase>(U.Inst);
      const Function *Callee = CB ? CB->getCalledFunction() : nullptr;
      // 传入有函数体的函数视为传播到函数内部（escape 风险）。
      if (Callee && !Callee->isDeclaration())
        return true;
    }
    return false;
  };

  // 第4条约束：窗口内出现 use 或 escape，直接否决 return-kill。
  for (const Propagation &U : MatchedTrueUses) {
    if (!U.Inst)
      continue;
    if (isInstInRetWindow(AnchorInst, U.Inst, kRetKillWindowDepth, WindowBBDepth))
      return false;
  }
  for (const Propagation &U : MatchedRelated) {
    if (!U.Inst || !isEscapePropagation(U))
      continue;
    if (isInstInRetWindow(AnchorInst, U.Inst, kRetKillWindowDepth, WindowBBDepth))
      return false;
  }

  if (!allForwardPathsRetSafeWithinDepth(AnchorInst, kRetKillWindowDepth))
    return false;

  // 用“同块内后续第一个 ret”作为日志锚点；找不到则回落到 Anchor。
  const BasicBlock *BB = AnchorInst->getParent();
  if (BB) {
    bool Seen = false;
    for (const Instruction &I : *BB) {
      if (&I == AnchorInst) {
        Seen = true;
        continue;
      }
      if (!Seen)
        continue;
      if (isa<ReturnInst>(I)) {
        KillInstOut = &I;
        return true;
      }
    }
  }
  KillInstOut = AnchorInst;
  return true;
}

// SVF 层：从 LLVM Function 获取 SVFFunction。
static const SVF::SVFFunction *getSVFFunction(const Function *F) {
  if (!F)
    return nullptr;
  return SVF::LLVMModuleSet::getLLVMModuleSet()->getSVFFunction(F);
}

// SVF 层：从 PAGNode 获取 LLVM Value。
static const Value *getValueFromPAGNode(const SVF::PAGNode *PN) {
  if (!PN || !PN->hasValue())
    return nullptr;
  return PN->getValue();
}

// 简化源头 value。
static const Value *simplifyOriginValue(const Value *V) {
  if (!V)
    return nullptr;
  if (V->getType()->isPointerTy())
    return V->stripPointerCasts();
  return V;
}

// 从 SVF CallBlockNode 获取 LLVM Call 指令。
static const Instruction *getCallInstFromCallSite(
    const SVF::CallBlockNode *CBN) {
  return CBN ? CBN->getCallSite() : nullptr;
}

// 中文注释：根据已知释放函数配置，获取“释放指针参数”的 0-based 下标。
static unsigned getDeallocArgIndexForCall(const CallBase *CB) {
  if (!CB)
    return 0;
  return DPP::getDeallocArgIndex(DPPRule15G::getCalledFuncName(CB));
}

// 中文注释：按释放函数参数下标获取被释放指针实参；参数越界时返回空。
static const Value *getDeallocPointerArg(const CallBase *CB) {
  if (!CB)
    return nullptr;
  const unsigned ArgIndex = getDeallocArgIndexForCall(CB);
  if (ArgIndex >= CB->arg_size())
    return nullptr;
  return CB->getArgOperand(ArgIndex);
}

// 从 SVFG 节点提取指令。
static const Instruction *getNodeInst(const SVF::SVFGNode *N) {
  if (!N)
    return nullptr;
  if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(N))
    return Stmt->getInst();
  if (const auto *InterPhi = dyn_cast<SVF::InterMSSAPHISVFGNode>(N)) {
    if (InterPhi->isActualOUTPHI())
      return getCallInstFromCallSite(InterPhi->getCallSite());
  }
  if (const SVF::ICFGNode *IC = N->getICFGNode()) {
    if (const auto *Intra = dyn_cast<SVF::IntraBlockNode>(IC))
      return Intra->getInst();
  }
  return nullptr;
}

// 判断 SVFG Addr 节点是否为 alloca。
static bool isAllocaAddrNode(const SVF::SVFGNode *N) {
  const auto *Stmt = dyn_cast_or_null<SVF::StmtSVFGNode>(N);
  if (!Stmt)
    return false;
  if (Stmt->getNodeKind() != SVF::VFGNode::Addr)
    return false;
  const Instruction *I = Stmt->getInst();
  return I && isa<AllocaInst>(I);
}

// 仅用于本文件的轻量 debug（保持接口以兼容备份逻辑）。
static void debugRule15(StringRef Tag, const Instruction *I,
                        const Value *Slot, const Value *Ptr) {
  (void)Tag;
  (void)I;
  (void)Slot;
  (void)Ptr;
}

// 中文注释：steps 调试日志的双门控。
// 1) 需显式打开 --dpp-rule15-steps-debug；
// 2) 可通过 --dpp-rule15-steps-debug-func 指定函数名过滤（逗号分隔）。
static bool shouldLogRule15StepsForFunc(const Function *F) {
  if (!Rule15StepsDebug)
    return false;
  StringRef Filter = StringRef(Rule15StepsDebugFunc).trim();
  if (Filter.empty() || Filter == "*")
    return true;
  if (!F)
    return false;
  SmallVector<StringRef, 8> Names;
  Filter.split(Names, ',', -1, /*KeepEmpty=*/false);
  for (StringRef N : Names) {
    N = N.trim();
    if (!N.empty() && N == F->getName())
      return true;
  }
  return false;
}

// 保证 vector 内不重复添加。
static void addValueUnique(SmallVectorImpl<const Value *> &Out,
                           const Value *V) {
  if (!V)
    return;
  for (const Value *E : Out) {
    if (E == V)
      return;
  }
  Out.push_back(V);
}

// 记录全局基址（不依赖访问路径，避免非 SVFG 构造）。
static void addGlobalBaseUnique(BackwardSourceInfo &Out,
                                const GlobalValue *GV) {
  if (!GV)
    return;
  if (Out.GlobalBases.insert(GV).second)
    Out.HasGlobalOrigin = true;
}

// 打印 SVFG 处理得到的指针处置阶段信息（steps），便于核对。
static void dumpPtrStageSteps(raw_ostream &OS,
                              ArrayRef<PtrStageStep> Steps) {
  OS << "[";
  bool First = true;
  for (const PtrStageStep &S : Steps) {
    if (!First)
      OS << ", ";
    First = false;
    if (S.Kind == PtrStageStepKind::Load) {
      if (S.LoadDepth != 0)
        OS << "load L" << S.LoadDepth;
    } else if (S.Kind == PtrStageStepKind::Gep) {
      OS << "gep";
    } else if (S.Kind == PtrStageStepKind::Cast) {
      OS << "cast";
    } else if (S.Kind == PtrStageStepKind::ValStore) {
      OS << "valst";
    }
    if (!S.Indices.empty()) {
      if (S.Kind == PtrStageStepKind::Load)
        OS << " ";
      OS << "(";
      for (size_t i = 0; i < S.Indices.size(); ++i) {
        if (i)
          OS << ",";
        if (S.Indices[i] == kVarIndexSentinel)
          OS << "var";
        else
          OS << S.Indices[i];
      }
      OS << ")";
    }
    if (S.Kind == PtrStageStepKind::Load && S.LoadDepth == 0 &&
        S.Indices.empty())
      OS << "empty";
  }
  OS << "]";
}

// 对 steps 序列计算哈希，用于去重与访问路径缓存。
static uint64_t hashSteps(ArrayRef<PtrStageStep> Steps) {
  uint64_t H = 0;
  H = hash_combine(H, Steps.size());
  for (const PtrStageStep &S : Steps) {
    H = hash_combine(H, static_cast<uint8_t>(S.Kind), S.LoadDepth,
                     S.Indices.size());
    for (int64_t Idx : S.Indices)
      H = hash_combine(H, Idx);
    H = hash_combine(H, S.IndexValues.size());
    for (const Value *IV : S.IndexValues)
      H = hash_combine(H, IV);
  }
  return H;
}

// 输出每个分析点的 stage 记录（SVFG 后向遍历结果）。
static void dumpStageRecords(raw_ostream &OS, const Instruction *AnchorInst,
                             const Function *Func,
                             ArrayRef<PtrStageRecord> Records) {
  OS << "[DPPRule15] ptr.stage.svfg ";
  if (Func)
    OS << "func=" << Func->getName() << " ";
  if (AnchorInst) {
    OS << "anchor=" << *AnchorInst;
    if (const DebugLoc &DL = AnchorInst->getDebugLoc()) {
      OS << " " << DL->getFilename() << ":" << DL.getLine();
      if (DL.getCol())
        OS << ":" << DL.getCol();
    }
  }
  OS << "\n";
  for (const PtrStageRecord &R : Records) {
    OS << "  kind=";
    switch (R.Kind) {
    case PtrStageKeyKind::Formal:
      OS << "formal";
      if (R.Formal)
        OS << " arg=" << R.Formal->getName();
      break;
    case PtrStageKeyKind::Global:
      OS << "global";
      if (R.Global)
        OS << " gv=" << R.Global->getName();
      break;
    case PtrStageKeyKind::Local:
      OS << "local";
      break;
    }
    OS << " steps=";
    dumpPtrStageSteps(OS, R.Steps);
    OS << "\n";
  }
}

// 打印 DefOrigin 的缓存信息（steps + 传播用途）。
static void dumpDefOriginCacheEntry(raw_ostream &OS, const Function *Func,
                                    const Value *DefOrigin,
                                    const StepsList &Entries,
                                    bool Hit) {
  OS << "[DPPRule15] def.cache " << (Hit ? "hit" : "miss");
  if (Func)
    OS << " func=" << Func->getName();
  if (DefOrigin)
    OS << " def=" << *DefOrigin;
  OS << " entries=" << Entries.size() << "\n";
  for (size_t i = 0; i < Entries.size(); ++i) {
    const StepsEntry &E = Entries[i];
    OS << "  [" << i << "] steps=";
    dumpPtrStageSteps(OS, E.Steps);
    OS << " props=" << E.Propagations.size();
    OS << " scope="
       << (E.Scope == StepsEntry::ScopeKind::Full ? "full" : "cecr-slice");
    if (E.Scope == StepsEntry::ScopeKind::CECRSlice) {
      OS << " scope_anchor=";
      if (E.ScopeAnchorInst)
        OS << *E.ScopeAnchorInst;
      else
        OS << "<null>";
      OS << " scope_callsite=";
      if (E.ScopeCallSiteInst)
        OS << *E.ScopeCallSiteInst;
      else
        OS << "<null>";
    }
    OS << "\n";
    for (size_t j = 0; j < E.Propagations.size(); ++j) {
      const Propagation &U = E.Propagations[j];
      OS << "    prop[" << j << "] kind=";
      if (U.Kind == PropagationKind::FormalOutPathLoad)
        OS << "formalout";
      else if (U.Kind == PropagationKind::AliasXProcUse)
        OS << "alias-xproc";
      else if (U.Kind == PropagationKind::FreeCall)
        OS << "free";
      else
        OS << "normal";
      if (U.Func)
        OS << " func=" << U.Func->getName();
      if (U.Inst)
        OS << " inst=" << *U.Inst;
      if (U.TailVal)
        OS << " tail=" << *U.TailVal;
      OS << " actualparm=" << (U.FromActualParm ? 1 : 0);
      if (U.Kind == PropagationKind::FreeCall)
        OS << " killmask=" << static_cast<unsigned>(U.FreeKillMask);
      OS << "\n";
    }
  }
}


// SVF Formal 参数节点定位。
static const SVF::FormalParmVFGNode *findFormalParmForValue(
    const Value *V, const Function *F, SVF::PAG *pag, SVF::SVFG *svfg) {
  if (!V || !F || !pag || !svfg)
    return nullptr;
  V = stripSlotCasts(V);
  if (!V)
    return nullptr;
  if (!pag->hasValueNode(V))
    return nullptr;
  const SVF::PAGNode *PN = pag->getPAGNode(pag->getValueNode(V));
  if (!PN)
    return nullptr;
  const SVF::SVFFunction *SF = getSVFFunction(F);
  if (!SF || !svfg->hasVFGNodes(SF))
    return nullptr;
  for (auto It = svfg->getVFGNodeBegin(SF), End = svfg->getVFGNodeEnd(SF);
       It != End; ++It) {
    const SVF::VFGNode *N = *It;
    const auto *FP = dyn_cast<SVF::FormalParmVFGNode>(N);
    if (!FP)
      continue;
    if (FP->getParam() == PN)
      return FP;
  }
  return nullptr;
}

// 通过 callsite + 实参值定位 ActualParmVFGNode（适用于库函数调用）。
static const SVF::ActualParmVFGNode *findActualParmForCallArg(
    const CallBase *CB, const Value *Arg, SVF::PAG *pag, SVF::SVFG *svfg) {
  if (!CB || !Arg || !pag || !svfg)
    return nullptr;
  const Value *RawV = Arg;
  const Value *StripV = Arg->stripPointerCasts();
  const SVF::PAGNode *PNRaw = nullptr;
  const SVF::PAGNode *PNSrc = nullptr;
  if (RawV && pag->hasValueNode(RawV))
    PNRaw = pag->getPAGNode(pag->getValueNode(RawV));
  if (StripV && pag->hasValueNode(StripV))
    PNSrc = pag->getPAGNode(pag->getValueNode(StripV));
  if (!PNRaw && !PNSrc)
    return nullptr;
  const SVF::CallBlockNode *CBN = pag->getICFG()->getCallBlockNode(CB);
  if (!CBN)
    return nullptr;

  // SVF 2.2 的 getActualParmVFGNode 会在找不到时断言，改为手动扫描。
  // 先尝试双键精确匹配：raw-arg 与 strip-arg 的 PAG 节点。
  const auto MaxId = svfg->getSVFGNodeNum();
  llvm::SmallVector<const SVF::ActualParmVFGNode *, 8> CallsiteCands;
  for (SVF::NodeID Id = 0; Id < MaxId; ++Id) {
    if (!svfg->hasSVFGNode(Id))
      continue;
    const SVF::SVFGNode *N = svfg->getSVFGNode(Id);
    if (!N)
      continue;
    const auto *AP = dyn_cast<SVF::ActualParmVFGNode>(N);
    if (!AP)
      continue;
    if (AP->getCallSite() != CBN)
      continue;
    CallsiteCands.push_back(AP);
    const SVF::PAGNode *Param = AP->getParam();
    if ((PNRaw && Param == PNRaw) || (PNSrc && Param == PNSrc))
      return AP;
  }

  // 回退：若 callsite 下仅一个 actualparam，直接使用，避免 cast 形态漏配。
  if (CallsiteCands.size() == 1) {
    errs() << "[DPPRule15] actualparm.fallback.unique call=" << *CB;
    if (RawV)
      errs() << " raw=" << *RawV;
    if (StripV && StripV != RawV)
      errs() << " strip=" << *StripV;
    errs() << "\n";
    return CallsiteCands.front();
  }

  return nullptr;
}

// 从 propagation（actualparm）恢复对应的 ActualParmVFGNode。
static const SVF::ActualParmVFGNode *findActualParmForPropagation(
    const Propagation &U, SVF::PAG *Pag, SVF::SVFG *Svfg) {
  if (!U.FromActualParm || !U.Inst || !Pag || !Svfg)
    return nullptr;
  const auto *CB = dyn_cast<CallBase>(U.Inst);
  if (!CB)
    return nullptr;

  if (U.TailVal) {
    if (const auto *AP = findActualParmForCallArg(CB, U.TailVal, Pag, Svfg))
      return AP;
  }

  // 回退：按调用点的指针参数逐个尝试匹配。
  for (const Use &AU : CB->args()) {
    const Value *AV = AU.get();
    if (!AV || !AV->getType()->isPointerTy())
      continue;
    if (const auto *AP = findActualParmForCallArg(CB, AV, Pag, Svfg))
      return AP;
  }
  return nullptr;
}

// 沿 SVFG 走 actualparm -> formalparm -> store，收集 callee 的定义源点 store。
static void collectCalleeDefOriginsFromActualParm(
    const SVF::ActualParmVFGNode *AP, const Function *Callee,
    SmallVectorImpl<const SVF::FormalParmVFGNode *> &OutFormals,
    SmallVectorImpl<const Instruction *> &OutStores) {
  if (!AP || !Callee)
    return;

  struct WorkItem {
    const SVF::SVFGNode *Node = nullptr;
    bool SeenFormal = false;
    const SVF::FormalParmVFGNode *Formal = nullptr;
    unsigned Depth = 0;
  };

  SmallPtrSet<const SVF::SVFGNode *, 32> SeenNoFormal;
  SmallPtrSet<const SVF::SVFGNode *, 32> SeenWithFormal;
  SmallPtrSet<const SVF::FormalParmVFGNode *, 8> FormalDedup;
  SmallPtrSet<const Instruction *, 16> StoreDedup;
  SmallPtrSet<const SVF::FormalParmVFGNode *, 8> FormalStoreDone;
  llvm::SmallVector<WorkItem, 64> WL;
  WL.push_back({AP, false, nullptr, 0});

  static constexpr unsigned kMaxDepth = 10;
  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem Item = WL[Head++];
    const SVF::SVFGNode *Cur = Item.Node;
    if (!Cur || Item.Depth > kMaxDepth)
      continue;
    if (Item.Formal && FormalStoreDone.count(Item.Formal))
      continue;

    if (Item.SeenFormal) {
      if (!SeenWithFormal.insert(Cur).second)
        continue;
    } else {
      if (!SeenNoFormal.insert(Cur).second)
        continue;
    }

    bool SeenFormal = Item.SeenFormal;
    const SVF::FormalParmVFGNode *Formal = Item.Formal;
    if (const auto *FP = dyn_cast<SVF::FormalParmVFGNode>(Cur)) {
      const SVF::ICFGNode *IC = Cur->getICFGNode();
      if (IC && IC->getFun() == getSVFFunction(Callee)) {
        SeenFormal = true;
        Formal = FP;
        if (FormalDedup.insert(FP).second)
          OutFormals.push_back(FP);
      }
    }

    // 定义源点仅取 formal 对应值流遇到的第一个入口 store
    // （store.value operand 与 formal 参数同值流），后续更新 store 不作为 DefOrigin。
    if (SeenFormal && Formal && !FormalStoreDone.count(Formal)) {
      if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Cur)) {
        if (const auto *SI = dyn_cast_or_null<StoreInst>(Stmt->getInst())) {
          const Value *FormalV = getValueFromPAGNode(Formal->getParam());
          const Value *StoredV = SI->getValueOperand();
          if (SI->getFunction() == Callee && FormalV && StoredV &&
              sameValueOrCasts(StoredV, FormalV) &&
              StoreDedup.insert(SI).second) {
            OutStores.push_back(SI);
            FormalStoreDone.insert(Formal);
          }
        }
      }
    }

    for (auto ItE = Cur->OutEdgeBegin(), EndE = Cur->OutEdgeEnd(); ItE != EndE;
         ++ItE) {
      const SVF::SVFGEdge *E = *ItE;
      // actualparm -> formalparm 可能是 call-direct 边；
      // formalparm 之后仍按函数内值流继续。
      if (!E ||
          !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
            E->isCallVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst)
        continue;
      // 进入 formal 之后，仅在 callee 内继续。
      if (SeenFormal) {
        const SVF::ICFGNode *DIC = Dst->getICFGNode();
        if (DIC && DIC->getFun() && DIC->getFun() != getSVFFunction(Callee))
          continue;
      }
      WL.push_back({Dst, SeenFormal, Formal, Item.Depth + 1});
    }
  }
}

// Formal -> Actual 的 SVFG 关系枚举。
static void collectActualParamNodes(
    const SVF::FormalParmVFGNode *FP,
    SmallVectorImpl<const SVF::ActualParmVFGNode *> &Out) {
  if (!FP)
    return;
  for (auto It = FP->InEdgeBegin(), End = FP->InEdgeEnd(); It != End; ++It) {
    const SVF::SVFGEdge *E = *It;
    if (!E)
      continue;
    const auto *AP = dyn_cast_or_null<SVF::ActualParmVFGNode>(E->getSrcNode());
    if (!AP)
      continue;
    Out.push_back(AP);
  }
}

// Actual 参数是否为常量或 null。
static bool isConstOrNullActualParam(const SVF::ActualParmVFGNode *AP,
                                     const SVF::PAG *Pag) {
  if (!AP)
    return false;
  const Value *ActualVal = getValueFromPAGNode(AP->getParam());
  const SVF::PAGNode *ParamNode = AP->getParam();
  const Value *ParamVal =
      (ParamNode && ParamNode->hasValue()) ? ParamNode->getValue() : nullptr;
  bool IsNullActual = false;
  if (ActualVal && ActualVal->getType()->isPointerTy() &&
      isa<ConstantPointerNull>(ActualVal)) {
    IsNullActual = true;
  }
  if (!IsNullActual && ParamVal && ParamVal->getType()->isPointerTy() &&
      isa<ConstantPointerNull>(ParamVal)) {
    IsNullActual = true;
  }
  if (!IsNullActual && ParamNode && Pag && Pag->isNullPtr(ParamNode->getId())) {
    IsNullActual = true;
  }
  if (IsNullActual)
    return true;
  if ((ActualVal && isa<Constant>(ActualVal)) ||
      (ParamVal && isa<Constant>(ParamVal)))
    return true;
  return false;
}

// alloca -> store const -> load 的局部常量判定。
static bool isConstLocalAllocaLoad(const LoadInst *LI) {
  if (!LI)
    return false;
  const Value *Ptr = LI->getPointerOperand();
  const Value *Base = Ptr ? Ptr->stripPointerCasts() : nullptr;
  const auto *AI = dyn_cast_or_null<AllocaInst>(Base);
  if (!AI)
    return false;
  bool SeenStore = false;
  for (const User *U : AI->users()) {
    const auto *SI = dyn_cast<StoreInst>(U);
    if (!SI)
      continue;
    if (SI->getPointerOperand()->stripPointerCasts() != AI)
      continue;
    SeenStore = true;
    const Value *Val = SI->getValueOperand();
    const Value *Stripped = Val ? Val->stripPointerCasts() : nullptr;
    if (!Stripped || (!isa<Constant>(Stripped) && !isNullLike(Stripped)))
      return false;
  }
  return SeenStore;
}

// 判定 value 的源头类型（formal/global/local/unknown）。
static ValueOriginInfo classifyValueOrigin(const Value *V, const Function *F,
                                           SVF::PAG *pag, SVF::SVFG *svfg) {
  ValueOriginInfo Info;
  if (!V || !F || !pag || !svfg)
    return Info;
  const Value *Stripped = V->stripPointerCasts();
  if (!Stripped)
    return Info;
  if (isa<Constant>(Stripped) || isNullLike(Stripped)) {
    Info.Kind = ValueOriginKind::Local;
    return Info;
  }
  if (const auto *LI = dyn_cast<LoadInst>(Stripped)) {
    if (isConstLocalAllocaLoad(LI)) {
      Info.Kind = ValueOriginKind::Local;
      return Info;
    }
  }
  if (const auto *GV = dyn_cast<GlobalValue>(Stripped)) {
    Info.Kind = ValueOriginKind::Global;
    return Info;
  }
  if (const auto *FP = findFormalParmForValue(Stripped, F, pag, svfg)) {
    Info.Formal = FP;
    llvm::SmallVector<const SVF::ActualParmVFGNode *, 4> Actuals;
    collectActualParamNodes(FP, Actuals);
    bool AllConst = true;
    bool HasCaller = false;
    if (!Actuals.empty())
      Info.HasActualParam = true;
    for (const auto *AP : Actuals) {
      if (AP->InEdgeBegin() != AP->InEdgeEnd())
        HasCaller = true;
      if (!isConstOrNullActualParam(AP, pag))
        AllConst = false;
    }
    Info.HasCallerActual = HasCaller;
    if (Info.HasActualParam && AllConst && !HasCaller) {
      Info.Kind = ValueOriginKind::Local;
    } else {
      Info.Kind = ValueOriginKind::Formal;
    }
    return Info;
  }
  if (isa<CallBase>(Stripped) || isa<AllocaInst>(Stripped)) {
    Info.Kind = ValueOriginKind::Local;
    return Info;
  }
  Info.Kind = ValueOriginKind::Unknown;
  return Info;
}

// FormalOUT -> ActualOUT -> load 的逃逸路径收集。
static void collectEscapeLoadsFromFormalOut(
    const SVF::FormalOUTSVFGNode *FOut,
    SmallVectorImpl<const Instruction *> &Out) {
  if (!FOut)
    return;
  for (auto It = FOut->OutEdgeBegin(), End = FOut->OutEdgeEnd(); It != End;
       ++It) {
    const SVF::SVFGEdge *E = *It;
    if (!E || !E->isIndirectVFGEdge())
      continue;
    const auto *AOut =
        dyn_cast_or_null<SVF::ActualOUTSVFGNode>(E->getDstNode());
    if (!AOut)
      continue;
    for (auto It2 = AOut->OutEdgeBegin(), End2 = AOut->OutEdgeEnd();
         It2 != End2; ++It2) {
      const SVF::SVFGEdge *E2 = *It2;
      if (!E2 || !E2->isIndirectVFGEdge())
        continue;
      const auto *Stmt = dyn_cast_or_null<SVF::StmtSVFGNode>(E2->getDstNode());
      if (!Stmt)
        continue;
      if (const auto *LI = dyn_cast_or_null<LoadInst>(Stmt->getInst()))
        Out.push_back(LI);
    }
  }
}

static void collectEscapeLoadsFromNode(
    const SVF::SVFGNode *Start, SmallVectorImpl<const Instruction *> &Out) {
  if (!Start)
    return;
  if (const auto *FOut = dyn_cast<SVF::FormalOUTSVFGNode>(Start))
    collectEscapeLoadsFromFormalOut(FOut, Out);

  llvm::SmallVector<const SVF::SVFGNode *, 32> WL;
  SmallPtrSet<const SVF::SVFGNode *, 32> Visited;
  WL.push_back(Start);
  Visited.insert(Start);

  while (!WL.empty()) {
    const SVF::SVFGNode *Cur = WL.pop_back_val();
    for (auto It = Cur->OutEdgeBegin(), End = Cur->OutEdgeEnd(); It != End;
         ++It) {
      const SVF::SVFGEdge *E = *It;
      if (!E || !E->isIndirectVFGEdge())
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst)
        continue;
      if (const auto *FOut = dyn_cast<SVF::FormalOUTSVFGNode>(Dst))
        collectEscapeLoadsFromFormalOut(FOut, Out);
      if (Visited.insert(Dst).second)
        WL.push_back(Dst);
    }
  }
}

// StageRecords 的去重与构建（后向阶段记录）。
static void addStageRecordUnique(SmallVectorImpl<PtrStageRecord> &Out,
                                 PtrStageRecord &&Record) {
  for (const PtrStageRecord &E : Out) {
    if (E.Kind != Record.Kind)
      continue;
    if (E.Kind == PtrStageKeyKind::Formal && E.Formal != Record.Formal)
      continue;
    if (E.Kind == PtrStageKeyKind::Global && E.Global != Record.Global)
      continue;
    if (E.Steps.size() != Record.Steps.size())
      continue;
    bool Same = true;
    for (size_t i = 0; i < E.Steps.size(); ++i) {
      if (E.Steps[i].Kind != Record.Steps[i].Kind ||
          E.Steps[i].LoadDepth != Record.Steps[i].LoadDepth ||
          E.Steps[i].Indices != Record.Steps[i].Indices ||
          E.Steps[i].IndexValues != Record.Steps[i].IndexValues) {
        Same = false;
        break;
      }
    }
    if (Same)
      return;
  }
  Out.push_back(std::move(Record));
}

// steps 序列去重，避免缓存重复路径。
static void addStepsUnique(StepsList &Out, ArrayRef<PtrStageStep> Steps,
                           ArrayRef<Propagation> Propagations,
                           StepsEntry::ScopeKind Scope =
                               StepsEntry::ScopeKind::Full,
                           const Instruction *ScopeAnchorInst = nullptr,
                           const CallBase *ScopeCallSiteInst = nullptr) {
  if (Steps.empty() && Propagations.empty())
    return;
  for (auto &E : Out) {
    if (E.Scope != Scope || E.ScopeAnchorInst != ScopeAnchorInst ||
        E.ScopeCallSiteInst != ScopeCallSiteInst)
      continue;
    if (E.Steps.size() != Steps.size())
      continue;
    bool Same = true;
    for (size_t i = 0; i < E.Steps.size(); ++i) {
      if (E.Steps[i].Kind != Steps[i].Kind ||
          E.Steps[i].LoadDepth != Steps[i].LoadDepth ||
          E.Steps[i].Indices != Steps[i].Indices ||
          E.Steps[i].IndexValues != Steps[i].IndexValues) {
        Same = false;
        break;
      }
    }
    if (Same) {
      // 合并传播用途，避免丢失同一路径的不同用途。
      for (const Propagation &U : Propagations) {
        bool Exists = false;
        for (Propagation &EU : E.Propagations) {
          if (EU.Kind == U.Kind && EU.Inst == U.Inst && EU.Func == U.Func &&
              EU.TailVal == U.TailVal) {
            Exists = true;
            EU.FreeKillMask |= U.FreeKillMask;
            break;
          }
        }
        if (!Exists)
          E.Propagations.push_back(U);
      }
      return;
    }
  }
  StepsEntry Entry;
  Entry.Steps.append(Steps.begin(), Steps.end());
  Entry.Propagations.append(Propagations.begin(), Propagations.end());
  Entry.Scope = Scope;
  Entry.ScopeAnchorInst = ScopeAnchorInst;
  Entry.ScopeCallSiteInst = ScopeCallSiteInst;
  Out.push_back(std::move(Entry));
}

// 步骤逐元素比较（kind/load-depth/gep-indices）。
static bool stepEquals(const PtrStageStep &A, const PtrStageStep &B) {
  return A.Kind == B.Kind && A.LoadDepth == B.LoadDepth &&
         A.Indices == B.Indices;
}

// 前缀比较归一化：
// - 每个 valStore 对应跳过其后第一个 load（中间允许任意非 load 节点）；
// - 该归一化仅用于“同对象前缀比较”，不改原始 steps 缓存与日志。
static llvm::SmallVector<PtrStageStep, 8>
normalizeStepsForPrefixCompare(ArrayRef<PtrStageStep> Steps) {
  llvm::SmallVector<PtrStageStep, 8> Out;
  unsigned SkipNextLoad = 0;
  for (const PtrStageStep &S : Steps) {
    if (S.Kind == PtrStageStepKind::ValStore) {
      ++SkipNextLoad;
      continue;
    }
    if (SkipNextLoad && S.Kind == PtrStageStepKind::Load) {
      --SkipNextLoad;
      continue;
    }
    Out.push_back(S);
  }
  return Out;
}

static bool stepsEqualNormalized(ArrayRef<PtrStageStep> A,
                                 ArrayRef<PtrStageStep> B) {
  llvm::SmallVector<PtrStageStep, 8> NA =
      normalizeStepsForPrefixCompare(A);
  llvm::SmallVector<PtrStageStep, 8> NB =
      normalizeStepsForPrefixCompare(B);
  if (NA.size() != NB.size())
    return false;
  for (size_t I = 0; I < NA.size(); ++I) {
    if (!stepEquals(NA[I], NB[I]))
      return false;
  }
  return true;
}

// 比较 Candidate 是否与 Freed 在前缀上相同（不比最后一个元素）。
static bool stepsPrefixMatchBeforeLast(ArrayRef<PtrStageStep> Candidate,
                                       ArrayRef<PtrStageStep> Freed) {
  llvm::SmallVector<PtrStageStep, 8> NCand =
      normalizeStepsForPrefixCompare(Candidate);
  llvm::SmallVector<PtrStageStep, 8> NFreed =
      normalizeStepsForPrefixCompare(Freed);
  if (NFreed.empty())
    return false;
  // 常规按 n-1 比较；当 n==1 时退化为比较 1 个元素，避免前缀长度为 0 导致全匹配。
  size_t PrefixLen = NFreed.size() > 1 ? NFreed.size() - 1 : NFreed.size();
  if (NCand.size() < PrefixLen || NFreed.size() < PrefixLen)
    return false;
  for (size_t I = 0; I < PrefixLen; ++I) {
    if (!stepEquals(NCand[I], NFreed[I]))
      return false;
  }
  return true;
}

// 比较 Prefix 是否是 Candidate 的完整前缀（用于“父指针 kill 覆盖成员”规则）。
static bool stepsPrefixMatchFull(ArrayRef<PtrStageStep> Prefix,
                                 ArrayRef<PtrStageStep> Candidate) {
  llvm::SmallVector<PtrStageStep, 8> NPrefix =
      normalizeStepsForPrefixCompare(Prefix);
  llvm::SmallVector<PtrStageStep, 8> NCand =
      normalizeStepsForPrefixCompare(Candidate);
  if (NPrefix.empty())
    return false;
  if (NCand.size() < NPrefix.size())
    return false;
  for (size_t I = 0; I < NPrefix.size(); ++I) {
    if (!stepEquals(NPrefix[I], NCand[I]))
      return false;
  }
  return true;
}

// 判断 Parent 是否是 Child 的“严格前缀”（用于父指针传播：Parent 更短）。
static bool stepsStrictParentPrefix(ArrayRef<PtrStageStep> Parent,
                                    ArrayRef<PtrStageStep> Child) {
  llvm::SmallVector<PtrStageStep, 8> NParent =
      normalizeStepsForPrefixCompare(Parent);
  llvm::SmallVector<PtrStageStep, 8> NChild =
      normalizeStepsForPrefixCompare(Child);
  if (NParent.empty() || NChild.empty())
    return false;
  if (NParent.size() >= NChild.size())
    return false;
  for (size_t I = 0; I < NParent.size(); ++I) {
    if (!stepEquals(NParent[I], NChild[I]))
      return false;
  }
  return true;
}

// 严格解引用 use（store 形态）：
// CandidateSteps 与 Freed 的“去掉最后一个 step 的前缀”完全一致，
// 表示在同一对象前缀上发生了写入（store 取代 free 末尾 load）。
static bool stepsStrictDerefStoreUse(ArrayRef<PtrStageStep> CandidateSteps,
                                     ArrayRef<PtrStageStep> Freed) {
  llvm::SmallVector<PtrStageStep, 8> NCand =
      normalizeStepsForPrefixCompare(CandidateSteps);
  llvm::SmallVector<PtrStageStep, 8> NFreed =
      normalizeStepsForPrefixCompare(Freed);
  if (NFreed.empty())
    return false;
  const size_t PrefixLen =
      NFreed.size() > 1 ? NFreed.size() - 1 : NFreed.size();
  if (NCand.size() != PrefixLen)
    return false;
  for (size_t I = 0; I < PrefixLen; ++I) {
    if (!stepEquals(NCand[I], NFreed[I]))
      return false;
  }
  return true;
}

// 严格解引用 use（load 形态）：
// CandidateSteps 在 Freed 的比较前缀基础上，额外多出一个 load。
static bool stepsStrictDerefLoadUse(ArrayRef<PtrStageStep> CandidateSteps,
                                    ArrayRef<PtrStageStep> Freed) {
  llvm::SmallVector<PtrStageStep, 8> NCand =
      normalizeStepsForPrefixCompare(CandidateSteps);
  llvm::SmallVector<PtrStageStep, 8> NFreed =
      normalizeStepsForPrefixCompare(Freed);
  if (NFreed.empty() || NCand.empty())
    return false;
  const size_t PrefixLen =
      NFreed.size() > 1 ? NFreed.size() - 1 : NFreed.size();
  if (NCand.size() != PrefixLen + 1)
    return false;
  for (size_t I = 0; I < PrefixLen; ++I) {
    if (!stepEquals(NCand[I], NFreed[I]))
      return false;
  }
  return NCand.back().Kind == PtrStageStepKind::Load;
}

// 子指针解引用 use（通用形态）：
// Freed steps 作为前缀命中后，Candidate 在其后续路径中出现额外 load，
// 说明对被释放对象的子指针发生了解引用访问。
static bool stepsHasDerefLoadAfterFreedPrefix(ArrayRef<PtrStageStep> CandidateSteps,
                                              ArrayRef<PtrStageStep> Freed) {
  llvm::SmallVector<PtrStageStep, 8> NCand =
      normalizeStepsForPrefixCompare(CandidateSteps);
  llvm::SmallVector<PtrStageStep, 8> NFreed =
      normalizeStepsForPrefixCompare(Freed);
  if (NFreed.empty() || NCand.size() <= NFreed.size())
    return false;
  for (size_t I = 0; I < NFreed.size(); ++I) {
    if (!stepEquals(NCand[I], NFreed[I]))
      return false;
  }
  for (size_t I = NFreed.size(); I < NCand.size(); ++I) {
    if (NCand[I].Kind == PtrStageStepKind::Load)
      return true;
  }
  return false;
}

// 判断某个 steps 条目是否包含当前正在分析的 free 调用。
static bool entryHasAnchorFreeUse(const StepsEntry &Entry,
                                  const Instruction *AnchorInst) {
  for (const Propagation &U : Entry.Propagations) {
    if (U.Kind == PropagationKind::FreeCall && U.Inst == AnchorInst)
      return true;
  }
  return false;
}

// steps 是否满足 kill 分析关注模式：包含 gep 或包含 L3+ load。
static bool isKillRelevantSteps(ArrayRef<PtrStageStep> Steps) {
  bool HasGep = false;
  bool HasHighLoad = false;
  for (const PtrStageStep &S : Steps) {
    if (S.Kind == PtrStageStepKind::Gep)
      HasGep = true;
    if (S.Kind == PtrStageStepKind::Load && S.LoadDepth >= 3)
      HasHighLoad = true;
  }
  return HasGep || HasHighLoad;
}

// store 是否可视为 kill：写入 null/常量/不同(新)对象；
// 对“同对象回写”采用启发式：若该 store 位于可回访（循环）位置，则按 kill。
static bool isKillStoreByValue(const StoreInst *SI, const Value *DanglingV,
                               SVF::PAG *Pag) {
  if (!SI || !Pag)
    return false;
  const Value *RawStoredV = SI->getValueOperand();
  if (!RawStoredV)
    return false;
  // kill 仅针对指针值覆盖。
  if (!RawStoredV->getType()->isPointerTy())
    return false;

  const Value *StoredV = stripSlotCasts(RawStoredV);
  const Value *BaseV = stripSlotCasts(DanglingV);
  if (!StoredV)
    StoredV = RawStoredV;
  if (!BaseV)
    BaseV = DanglingV;

  // 同值流回写：循环内视为 kill，循环外不算 kill。
  if (sameValueOrCasts(StoredV, BaseV))
    return isInstructionRevisitReachableInFunction(SI);

  // null/常量 直接视为 kill。
  if (isa<ConstantPointerNull>(StoredV))
    return true;
  if (isa<Constant>(StoredV))
    return true;

  // PAG 层不同对象视为 kill；相同对象在循环内视为 kill。
  if (Pag->hasValueNode(StoredV) && BaseV && Pag->hasValueNode(BaseV)) {
    SVF::NodeID Sid = Pag->getValueNode(StoredV);
    SVF::NodeID Bid = Pag->getValueNode(BaseV);
    if (Sid != Bid)
      return true;
    return isInstructionRevisitReachableInFunction(SI);
  }

  // 未知时保守：不判 kill。
  return false;
}

// 计算 free 侧用于前缀比较的长度。
static size_t getFreedComparePrefixLen(ArrayRef<PtrStageStep> Freed) {
  if (Freed.empty())
    return 0;
  // 比较到被分析 free 的最后一个 step 之前（通常最后一个是 load）。
  return Freed.size() > 1 ? Freed.size() - 1 : Freed.size();
}

// 跨函数合并时，去掉 callee steps 的第一个 load（仅用于合并视图）。
static llvm::SmallVector<PtrStageStep, 8>
trimFirstLoadForCrce(ArrayRef<PtrStageStep> Steps) {
  llvm::SmallVector<PtrStageStep, 8> Out;
  bool Removed = false;
  for (const PtrStageStep &S : Steps) {
    if (!Removed && S.Kind == PtrStageStepKind::Load) {
      Removed = true;
      continue;
    }
    Out.push_back(S);
  }
  return Out;
}

// 仅对 load/store 取 ptrop；其他节点返回空。
static const Value *getInstPointerOperand(const Instruction *I) {
  if (!I)
    return nullptr;
  if (const auto *LI = dyn_cast<LoadInst>(I))
    return LI->getPointerOperand();
  if (const auto *SI = dyn_cast<StoreInst>(I))
    return SI->getPointerOperand();
  return nullptr;
}

// load/store 的 use 判定：当前节点 ptrop 是否与 steps 尾值流相同（去 cast 比较）。
static bool isLoadStoreUseByTailVal(const Propagation &P) {
  if (!P.Inst || !P.TailVal)
    return false;
  if (!isa<LoadInst>(P.Inst) && !isa<StoreInst>(P.Inst))
    return false;
  const Value *PtrOp = getInstPointerOperand(P.Inst);
  if (!PtrOp)
    return false;
  const Value *A = stripSlotCasts(PtrOp);
  const Value *B = stripSlotCasts(P.TailVal);
  if (!A)
    A = PtrOp;
  if (!B)
    B = P.TailVal;
  return sameValueOrCasts(A, B);
}

static bool hasVarGepInSteps(ArrayRef<PtrStageStep> Steps) {
  for (const PtrStageStep &S : Steps) {
    if (S.Kind != PtrStageStepKind::Gep)
      continue;
    for (int Idx : S.Indices) {
      if (Idx == kVarIndexSentinel)
        return true;
    }
  }
  return false;
}

// 仅用于 escape-use 扩展：从 formalout/actualout-load 出发，沿 SVFG 继续追踪
// “load -> valStore -> ... -> load”链，记录经过的函数。
static void collectEscapeUseFunctionsFromLoad(
    const Instruction *StartLoad,
    const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap,
    SmallVectorImpl<const Function *> &OutFuncs) {
  if (!StartLoad || !InstMap)
    return;
  const auto ItN = InstMap->find(StartLoad);
  if (ItN == InstMap->end() || !ItN->second)
    return;

  auto addFuncUnique = [&](const Function *F) {
    if (!F)
      return;
    for (const Function *EF : OutFuncs) {
      if (EF == F)
        return;
    }
    OutFuncs.push_back(F);
  };

  struct QItem {
    const SVF::SVFGNode *Node = nullptr;
    unsigned Depth = 0;
  };
  static constexpr unsigned kEscapeDepthLimit = 64;
  llvm::SmallVector<QItem, 64> Q;
  DenseSet<size_t> Visited;
  Q.push_back({ItN->second, 0});
  Visited.insert(hash_combine(ItN->second, static_cast<unsigned>(0)));

  size_t Head = 0;
  while (Head < Q.size()) {
    QItem It = Q[Head++];
    const SVF::SVFGNode *Cur = It.Node;
    if (!Cur || It.Depth > kEscapeDepthLimit)
      continue;

    const Instruction *CI = getNodeInst(Cur);
    if (CI && CI->getFunction())
      addFuncUnique(CI->getFunction());

    const auto *CL = dyn_cast_or_null<LoadInst>(CI);
    const auto *CS = dyn_cast_or_null<StoreInst>(CI);

    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst)
        continue;
      const Instruction *DI = getNodeInst(Dst);

      if (CL) {
        const auto *SI = dyn_cast_or_null<StoreInst>(DI);
        if (!SI)
          continue;
        const Value *SV = stripSlotCasts(SI->getValueOperand());
        const Value *LV = stripSlotCasts(CL);
        if (!SV)
          SV = SI->getValueOperand();
        if (!LV)
          LV = CL;
        if (!sameValueOrCasts(SV, LV))
          continue;
      } else if (CS && isa<StoreInst>(DI)) {
        // valStore 之后遇到 store 不继续，避免噪声扩散。
        continue;
      }

      size_t K = hash_combine(Dst, It.Depth + 1);
      if (Visited.insert(K).second)
        Q.push_back({Dst, It.Depth + 1});
    }
  }
}

// 这类节点仅表示控制/比较传播，不视为漏洞 use。
static bool isControlOnlyPropagationInst(const Instruction *I) {
  if (!I)
    return false;
  return isa<CmpInst>(I) || isa<BranchInst>(I) || isa<SwitchInst>(I) ||
         isa<ReturnInst>(I) || isa<PHINode>(I);
}

// 整数索引上去 cast，提取底层 load（用于 var-index 单调性分析）。
static const LoadInst *stripIndexCastsToLoad(const Value *V) {
  const Value *Cur = V;
  for (unsigned Depth = 0; Cur && Depth < 8; ++Depth) {
    if (const auto *LI = dyn_cast<LoadInst>(Cur))
      return LI;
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
  return nullptr;
}

static bool sameGepIndices(const GEPOperator *GA, const GEPOperator *GB) {
  if (!GA || !GB)
    return false;
  if (GA->getNumIndices() != GB->getNumIndices())
    return false;
  auto IA = GA->idx_begin();
  auto IB = GB->idx_begin();
  for (; IA != GA->idx_end() && IB != GB->idx_end(); ++IA, ++IB) {
    const Value *VA = *IA;
    const Value *VB = *IB;
    if (!VA || !VB)
      return false;
    if (const auto *CIA = dyn_cast<ConstantInt>(VA)) {
      const auto *CIB = dyn_cast<ConstantInt>(VB);
      if (!CIB || CIA->getValue() != CIB->getValue())
        return false;
      continue;
    }
    auto stripIndexCasts = [](const Value *V) -> const Value * {
      const Value *Cur = V;
      for (unsigned D = 0; Cur && D < 8; ++D) {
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
    };
    const Value *SA = stripIndexCasts(VA);
    const Value *SB = stripIndexCasts(VB);
    // 变量索引：按“去 cast 后同值”比较。
    if (!SA || !SB || SA != SB)
      return false;
  }
  return true;
}

static bool sameSlotBase(const Value *A, const Value *B) {
  const Value *SA = stripSlotCasts(A);
  const Value *SB = stripSlotCasts(B);
  if (!SA || !SB)
    return false;
  if (SA == SB || sameValueOrCasts(SA, SB))
    return true;

  if (const auto *GA = dyn_cast<GEPOperator>(SA)) {
    if (const auto *GB = dyn_cast<GEPOperator>(SB)) {
      if (sameGepIndices(GA, GB) &&
          sameSlotBase(GA->getPointerOperand(), GB->getPointerOperand()))
        return true;
    }
  }
  return false;
}

static bool extractConstNonNegative(const Value *V, int64_t &Out) {
  const auto *CI = dyn_cast_or_null<ConstantInt>(V);
  if (!CI)
    return false;
  const APInt &API = CI->getValue();
  if (API.isNegative())
    return false;
  // 支持任意整数位宽（i8/i16/i32/i64/...）：
  // 只要值可表示为非负 int64_t 即接受。
  const APInt MaxVal(API.getBitWidth(),
                     static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                     /*isSigned=*/false);
  if (API.ugt(MaxVal))
    return false;
  Out = static_cast<int64_t>(
      API.getLimitedValue(static_cast<uint64_t>(std::numeric_limits<int64_t>::max())));
  return true;
}

// 识别更新 store：load(slot) +/- C，或 load(slot) * C(>1)。
static bool parseIndexUpdateStore(const StoreInst *SI, const Value *SlotBase,
                                  int64_t &StepOrMul, bool &IsMul) {
  if (!SI || !SlotBase)
    return false;
  if (!sameSlotBase(SI->getPointerOperand(), SlotBase))
    return false;
  const auto *BO = dyn_cast<BinaryOperator>(SI->getValueOperand());
  if (!BO)
    return false;

  auto IsLoadFromSlot = [&](const Value *V) -> bool {
    const LoadInst *LI = stripIndexCastsToLoad(V);
    return LI && sameSlotBase(LI->getPointerOperand(), SlotBase);
  };
  auto GetPositiveConst = [&](const Value *V, int64_t &C) -> bool {
    if (!extractConstNonNegative(V, C))
      return false;
    return C > 0;
  };

  const Value *Op0 = BO->getOperand(0);
  const Value *Op1 = BO->getOperand(1);
  int64_t C = 0;
  switch (BO->getOpcode()) {
  case Instruction::Add:
    if (IsLoadFromSlot(Op0) && GetPositiveConst(Op1, C)) {
      StepOrMul = C;
      IsMul = false;
      return true;
    }
    if (IsLoadFromSlot(Op1) && GetPositiveConst(Op0, C)) {
      StepOrMul = C;
      IsMul = false;
      return true;
    }
    return false;
  case Instruction::Sub:
    if (IsLoadFromSlot(Op0) && GetPositiveConst(Op1, C)) {
      StepOrMul = -C;
      IsMul = false;
      return true;
    }
    return false;
  case Instruction::Mul:
    if (IsLoadFromSlot(Op0) && GetPositiveConst(Op1, C) && C > 1) {
      StepOrMul = C;
      IsMul = true;
      return true;
    }
    if (IsLoadFromSlot(Op1) && GetPositiveConst(Op0, C) && C > 1) {
      StepOrMul = C;
      IsMul = true;
      return true;
    }
    return false;
  default:
    return false;
  }
}

// 基于 SVFG(load<-mssaphi/store)判断 var-index 是否在“其自身更新循环”内简单单调。
// 注意：这里不要求所有 var 共用同一个 use-loop；每个 var 可落在不同嵌套循环。
static bool isMonotonicVarIndexInLoop(
    const Value *IdxVal, const Instruction *UseInst, const LoopInfo &LI,
    const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap,
    SVF::SVFG *Svfg) {
  auto logLoop = [&](StringRef Event) {
    if (!Rule15LoopDebug)
      return;
    errs() << "[DPPRule15] loop.mono event=" << Event;
    errs() << " func="
           << ((UseInst && UseInst->getFunction())
                   ? UseInst->getFunction()->getName()
                   : StringRef("<null>"));
    errs() << " use=";
    if (UseInst)
      errs() << *UseInst;
    else
      errs() << "<null>";
    errs() << " idx=";
    if (IdxVal)
      errs() << *IdxVal;
    else
      errs() << "<null>";
    errs() << "\n";
  };

  if (!IdxVal || !UseInst || !InstMap || !Svfg) {
    logLoop("skip-invalid-input");
    return false;
  }

  const LoadInst *IdxLoad = stripIndexCastsToLoad(IdxVal);
  if (!IdxLoad) {
    logLoop("skip-no-idx-load");
    return false;
  }
  auto ItN = InstMap->find(IdxLoad);
  if (ItN == InstMap->end()) {
    logLoop("skip-no-svfg-node-for-idx-load");
    return false;
  }
  const SVF::SVFGNode *LoadNode = ItN->second;
  if (!LoadNode) {
    logLoop("skip-null-load-node");
    return false;
  }

  const Value *SlotBase = stripSlotCasts(IdxLoad->getPointerOperand());
  if (!SlotBase) {
    logLoop("skip-no-slot-base");
    return false;
  }

  llvm::SmallVector<const StoreInst *, 8> Stores;
  SmallPtrSet<const StoreInst *, 8> StoreDedup;
  auto CollectStore = [&](const SVF::SVFGNode *N) {
    const auto *Stmt = dyn_cast_or_null<SVF::StmtSVFGNode>(N);
    const auto *SI = Stmt ? dyn_cast_or_null<StoreInst>(Stmt->getInst()) : nullptr;
    if (SI && StoreDedup.insert(SI).second)
      Stores.push_back(SI);
  };

  for (auto ItE = LoadNode->InEdgeBegin(), EndE = LoadNode->InEdgeEnd();
       ItE != EndE; ++ItE) {
    const SVF::SVFGNode *Src = (*ItE)->getSrcNode();
    if (!Src)
      continue;
    if (isa<SVF::IntraMSSAPHISVFGNode>(Src) || isa<SVF::InterMSSAPHISVFGNode>(Src)) {
      for (auto Pit = Src->InEdgeBegin(), Pend = Src->InEdgeEnd(); Pit != Pend;
           ++Pit)
        CollectStore((*Pit)->getSrcNode());
      continue;
    }
    CollectStore(Src);
  }
  if (Rule15LoopDebug) {
    errs() << "[DPPRule15] loop.mono event=store-sources"
           << " func="
           << ((UseInst && UseInst->getFunction())
                   ? UseInst->getFunction()->getName()
                   : StringRef("<null>"))
           << " stores=" << Stores.size() << "\n";
    for (const StoreInst *SI : Stores) {
      errs() << "  store=";
      if (SI)
        errs() << *SI;
      else
        errs() << "<null>";
      errs() << "\n";
    }
  }
  if (Stores.empty()) {
    logLoop("skip-no-store-sources");
    return false;
  }

  // 先找“该 var 自身的更新循环”：update store 所在循环，且该循环包含当前 use 点。
  const Loop *IdxLoop = nullptr;
  int64_t StepOrMul = 0;
  bool IsMul = false;
  bool HasUpdate = false;
  for (const StoreInst *SI : Stores) {
    if (!SI || !sameSlotBase(SI->getPointerOperand(), SlotBase))
      continue;
    int64_t V = 0;
    bool Mul = false;
    const bool Parsed = parseIndexUpdateStore(SI, SlotBase, V, Mul);
    if (Rule15LoopDebug) {
      errs() << "[DPPRule15] loop.mono event=update-cand"
             << " parsed=" << (Parsed ? 1 : 0);
      if (Parsed)
        errs() << " step=" << V << " is_mul=" << (Mul ? 1 : 0);
      errs() << " inst=" << *SI << "\n";
    }
    if (!Parsed)
      continue;
    const Loop *L = LI.getLoopFor(SI->getParent());
    if (!L)
      continue;
    if (!L->contains(UseInst->getParent()))
      continue;
    // 选择包含 use 的最内层更新循环作为该 var 的循环。
    if (!IdxLoop || IdxLoop->contains(L)) {
      IdxLoop = L;
      StepOrMul = V;
      IsMul = Mul;
      HasUpdate = true;
    }
  }

  if (Rule15LoopDebug) {
    errs() << "[DPPRule15] loop.mono event=update-summary"
           << " has_update=" << (HasUpdate ? 1 : 0)
           << " has_loop=" << (IdxLoop ? 1 : 0);
    if (HasUpdate)
      errs() << " step=" << StepOrMul << " is_mul=" << (IsMul ? 1 : 0);
    errs() << "\n";
  }
  if (!HasUpdate || !IdxLoop) {
    logLoop("reject-no-update-or-loop");
    return false;
  }

  // 再找初始值：位于该 var 更新循环之外的非负常量 store。
  bool HasInit = false;
  int64_t Init = 0;
  for (const StoreInst *SI : Stores) {
    if (!SI || !sameSlotBase(SI->getPointerOperand(), SlotBase))
      continue;
    if (IdxLoop->contains(SI->getParent()))
      continue;
    int64_t C = 0;
    if (extractConstNonNegative(SI->getValueOperand(), C)) {
      HasInit = true;
      Init = C;
      if (Rule15LoopDebug) {
        errs() << "[DPPRule15] loop.mono event=init-hit"
               << " init=" << Init << " inst=" << *SI << "\n";
      }
      break;
    }
  }

  if (Rule15LoopDebug) {
    errs() << "[DPPRule15] loop.mono event=init-summary"
           << " has_init=" << (HasInit ? 1 : 0);
    if (HasInit)
      errs() << " init=" << Init;
    errs() << "\n";
  }
  if (!HasInit || !HasUpdate) {
    logLoop("reject-no-init-or-update");
    return false;
  }
  if (Init < 0) {
    logLoop("reject-negative-init");
    return false;
  }
  bool Mono = IsMul ? (StepOrMul > 1) : (StepOrMul != 0);
  if (Rule15LoopDebug) {
    errs() << "[DPPRule15] loop.mono event=result"
           << " mono=" << (Mono ? 1 : 0)
           << " init=" << Init << " step=" << StepOrMul
           << " is_mul=" << (IsMul ? 1 : 0) << "\n";
  }
  return Mono;
}

// 仅当 use 可能通过回边回到 free（跨迭代）时，才进入循环单调性豁免。
static bool isPotentialCrossIterationUse(const Instruction *AnchorInst,
                                         const Instruction *UseInst,
                                         const LoopInfo &LI) {
  if (!AnchorInst || !UseInst)
    return false;
  if (AnchorInst->getFunction() != UseInst->getFunction())
    return false;
  const Loop *AnchorLoop = LI.getLoopFor(AnchorInst->getParent());
  const Loop *UseLoop = LI.getLoopFor(UseInst->getParent());
  if (!AnchorLoop || !UseLoop)
    return false;
  if (!AnchorLoop->contains(UseInst->getParent()))
    return false;
  // 分析点自身（同一条 free 指令）：若可回到自身，视为跨迭代候选。
  if (AnchorInst == UseInst)
    return isInstructionRevisitReachableInFunction(AnchorInst);
  if (AnchorInst->getParent() == UseInst->getParent())
    return false;
  return isPotentiallyReachable(UseInst->getParent(), AnchorInst->getParent());
}

static const LoadInst *stripCastsToLoadInst(const Value *V) {
  const Value *Cur = V;
  for (unsigned D = 0; Cur && D < 8; ++D) {
    if (const auto *LI = dyn_cast<LoadInst>(Cur))
      return LI;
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
  return nullptr;
}

// 识别链表推进形态：old=cur; cur=cur->next; free(old)。
// 仅用于抑制 anchor 自身在循环中的伪 DF use。
static bool isListAdvanceSelfFree(const CallBase *FreeCB, const LoopInfo &LI) {
  if (!FreeCB)
    return false;
  const BasicBlock *BB = FreeCB->getParent();
  if (!BB)
    return false;
  const Loop *L = LI.getLoopFor(const_cast<BasicBlock *>(BB));
  if (!L)
    return false;
  if (!isInstructionRevisitReachableInFunction(FreeCB))
    return false;

  const Value *FreedArg = getDeallocPointerArg(FreeCB);
  const LoadInst *OldLoad = stripCastsToLoadInst(FreedArg);
  if (!OldLoad)
    return false;
  const Value *OldSlot = stripSlotCasts(OldLoad->getPointerOperand());
  if (!OldSlot)
    return false;

  const StoreInst *OldSnapStore = nullptr;
  for (const Instruction &I : *BB) {
    if (&I == FreeCB)
      break;
    const auto *SI = dyn_cast<StoreInst>(&I);
    if (!SI)
      continue;
    if (!sameSlotBase(SI->getPointerOperand(), OldSlot))
      continue;
    OldSnapStore = SI;
  }
  if (!OldSnapStore)
    return false;

  const LoadInst *CurLoad = stripCastsToLoadInst(OldSnapStore->getValueOperand());
  if (!CurLoad)
    return false;
  const Value *CurSlot = stripSlotCasts(CurLoad->getPointerOperand());
  if (!CurSlot)
    return false;
  if (sameSlotBase(CurSlot, OldSlot))
    return false;

  auto isNextFromCurSlot = [&](const Value *V) -> bool {
    const LoadInst *NextLoad = stripCastsToLoadInst(V);
    if (!NextLoad)
      return false;
    const Value *Ptr = stripSlotCasts(NextLoad->getPointerOperand());
    const auto *GEP = dyn_cast_or_null<GEPOperator>(Ptr);
    if (!GEP)
      return false;
    const LoadInst *BaseLoad = stripCastsToLoadInst(GEP->getPointerOperand());
    if (!BaseLoad)
      return false;
    return sameSlotBase(BaseLoad->getPointerOperand(), CurSlot);
  };

  bool AfterSnap = false;
  for (const Instruction &I : *BB) {
    if (&I == OldSnapStore) {
      AfterSnap = true;
      continue;
    }
    if (!AfterSnap)
      continue;
    if (&I == FreeCB)
      break;
    const auto *SI = dyn_cast<StoreInst>(&I);
    if (!SI)
      continue;
    if (!sameSlotBase(SI->getPointerOperand(), CurSlot))
      continue;
    if (isNextFromCurSlot(SI->getValueOperand()))
      return true;
  }

  return false;
}

// 根据 steps 列表与来源类型，构建 StageRecords。
static void buildStageRecordsFromStepsList(
    const BackwardSourceInfo &SrcInfo, const StepsList &Steps,
    SmallVectorImpl<PtrStageRecord> &Out, BackwardCollectStats *Stats,
    const Instruction *AnchorInst, const Function *Func) {
  StepsList Effective = Steps;
  if (Effective.empty()) {
    // 保留空 steps（代表无 load/gep 的路径）。
    Effective.push_back(StepsEntry());
  }
  for (const auto &Entry : Effective) {
    const auto &StageSteps = Entry.Steps;
    auto recordFormal = [&](const Argument *Arg) {
      if (!Arg)
        return;
      PtrStageRecord R;
      R.Kind = PtrStageKeyKind::Formal;
      R.Formal = Arg;
      R.Steps.assign(StageSteps.begin(), StageSteps.end());
      addStageRecordUnique(Out, std::move(R));
    };
    auto recordGlobal = [&](const GlobalValue *GV) {
      if (!GV)
        return;
      PtrStageRecord R;
      R.Kind = PtrStageKeyKind::Global;
      R.Global = GV;
      R.Steps.assign(StageSteps.begin(), StageSteps.end());
      addStageRecordUnique(Out, std::move(R));
    };
    auto recordLocal = [&]() {
      PtrStageRecord R;
      R.Kind = PtrStageKeyKind::Local;
      R.Steps.assign(StageSteps.begin(), StageSteps.end());
      addStageRecordUnique(Out, std::move(R));
    };

    bool HasFormal = !SrcInfo.FormalParams.empty();
    bool HasGlobal = !SrcInfo.GlobalBases.empty();
    if (HasFormal) {
      for (const SVF::FormalParmVFGNode *FP : SrcInfo.FormalParams) {
        const Value *FormalVal =
            getValueFromPAGNode(FP ? FP->getParam() : nullptr);
        const auto *Arg = dyn_cast_or_null<Argument>(FormalVal);
        recordFormal(Arg);
      }
    }
    if (HasGlobal) {
      for (const GlobalValue *GV : SrcInfo.GlobalBases)
        recordGlobal(GV);
    }
    if (!HasFormal && !HasGlobal)
      recordLocal();
  }

  if (Stats) {
    Stats->StageRecords = Out.size();
    Stats->StageSteps =
        Effective.empty() ? 0 : Effective.front().Steps.size();
  }

  if (!Out.empty())
    dumpStageRecords(errs(), AnchorInst, Func, Out);
}

// valStore 扩展追踪：
// 从 valop-store 节点继续沿 SVFG 前向遍历（允许跨函数），
// 将扩展得到的 steps/propagation 并入当前 DefOrigin 的缓存结果。
static bool hasFormalOutToActualOutBridge(const Function *Func,
                                          SVF::SVFG *Svfg) {
  if (!Func || !Svfg)
    return false;
  const SVF::SVFFunction *SF = getSVFFunction(Func);
  if (!SF || !Svfg->hasFormalOUTSVFGNodes(SF))
    return false;
  auto &Formals = Svfg->getFormalOUTSVFGNodes(SF);
  for (auto It = Formals.begin(), End = Formals.end(); It != End; ++It) {
    const SVF::SVFGNode *FN = Svfg->getSVFGNode(*It);
    if (!FN)
      continue;
    llvm::SmallVector<std::pair<const SVF::SVFGNode *, unsigned>, 32> WL;
    SmallPtrSet<const SVF::SVFGNode *, 32> Seen;
    WL.push_back({FN, 0});
    Seen.insert(FN);
    size_t Head = 0;
    static constexpr unsigned kBridgeDepth = 8;
    while (Head < WL.size()) {
      const SVF::SVFGNode *Cur = WL[Head].first;
      const unsigned Depth = WL[Head].second;
      ++Head;
      if (!Cur || Depth > kBridgeDepth)
        continue;
      if (isa<SVF::ActualOUTSVFGNode>(Cur))
        return true;
      for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
           ++OE) {
        const SVF::SVFGEdge *E = *OE;
        if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                    E->isCallVFGEdge() || E->isRetVFGEdge()))
          continue;
        const SVF::SVFGNode *Dst = E->getDstNode();
        if (!Dst || !Seen.insert(Dst).second)
          continue;
        WL.push_back({Dst, Depth + 1});
      }
    }
  }
  return false;
}

static void collectLoadsFromActualOutNode(const SVF::SVFGNode *ActualOutNode,
                                          unsigned MaxHop,
                                          SmallVectorImpl<const SVF::SVFGNode *> &OutLoadNodes) {
  OutLoadNodes.clear();
  if (!ActualOutNode)
    return;
  llvm::SmallVector<std::pair<const SVF::SVFGNode *, unsigned>, 64> WL;
  SmallPtrSet<const SVF::SVFGNode *, 32> Seen;
  SmallPtrSet<const SVF::SVFGNode *, 16> LoadDedup;
  WL.push_back({ActualOutNode, 0});
  Seen.insert(ActualOutNode);
  size_t Head = 0;
  while (Head < WL.size()) {
    const SVF::SVFGNode *Cur = WL[Head].first;
    const unsigned Depth = WL[Head].second;
    ++Head;
    if (!Cur || Depth > MaxHop)
      continue;
    const Instruction *CI = getNodeInst(Cur);
    if (isa_and_nonnull<LoadInst>(CI) && LoadDedup.insert(Cur).second) {
      OutLoadNodes.push_back(Cur);
      continue;
    }
    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst || !Seen.insert(Dst).second)
        continue;
      WL.push_back({Dst, Depth + 1});
    }
  }
}

static void collectActualOutNodesFromFormalOut(
    const SVF::FormalOUTSVFGNode *FormalOutNode, unsigned MaxHop,
    SmallVectorImpl<const SVF::ActualOUTSVFGNode *> &OutActualOutNodes) {
  OutActualOutNodes.clear();
  if (!FormalOutNode)
    return;
  llvm::SmallVector<std::pair<const SVF::SVFGNode *, unsigned>, 32> WL;
  SmallPtrSet<const SVF::SVFGNode *, 32> Seen;
  SmallPtrSet<const SVF::SVFGNode *, 8> AODedup;
  WL.push_back({FormalOutNode, 0});
  Seen.insert(FormalOutNode);
  size_t Head = 0;
  while (Head < WL.size()) {
    const SVF::SVFGNode *Cur = WL[Head].first;
    const unsigned Depth = WL[Head].second;
    ++Head;
    if (!Cur || Depth > MaxHop)
      continue;
    if (const auto *AO = dyn_cast<SVF::ActualOUTSVFGNode>(Cur)) {
      if (AODedup.insert(Cur).second)
        OutActualOutNodes.push_back(AO);
      continue;
    }
    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst || !Seen.insert(Dst).second)
        continue;
      WL.push_back({Dst, Depth + 1});
    }
  }
}

struct FormalOutBackwardMatch {
  bool Related = false;
  bool HitStore = false;
  bool HitMSSAPhi = false;
  llvm::SmallVector<PtrStageStep, 8> BackwardSteps;
};

// 仅做“去 cast 后的直接相关性”判定：
// StartNode 的入边（允许穿过 cast 节点）是否直连 DefOrigin store 或 DefOrigin MSSAPhi。
static bool isDirectDefOrMSSAPhiRelatedFromNode(
    const SVF::SVFGNode *StartNode, const Instruction *DefInst,
    int DefOriginMSSAPhiId) {
  if (!StartNode)
    return false;

  llvm::SmallVector<const SVF::SVFGNode *, 16> WL;
  SmallPtrSet<const SVF::SVFGNode *, 32> Seen;
  WL.push_back(StartNode);
  Seen.insert(StartNode);

  while (!WL.empty()) {
    const SVF::SVFGNode *Cur = WL.pop_back_val();
    for (auto IE = Cur->InEdgeBegin(), IEnd = Cur->InEdgeEnd(); IE != IEnd;
         ++IE) {
      const SVF::SVFGEdge *E = *IE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Src = E->getSrcNode();
      if (!Src)
        continue;

      if (DefOriginMSSAPhiId >= 0 &&
          (isa<SVF::IntraMSSAPHISVFGNode>(Src) ||
           isa<SVF::InterMSSAPHISVFGNode>(Src)) &&
          static_cast<int>(Src->getId()) == DefOriginMSSAPhiId)
        return true;

      if (DefInst) {
        const Instruction *SI = getNodeInst(Src);
        if (SI && SI == DefInst && isa<StoreInst>(SI))
          return true;
      }

      const Instruction *SI = getNodeInst(Src);
      if (SI && isa<CastInst>(SI) && Seen.insert(Src).second)
        WL.push_back(Src);
    }
  }

  return false;
}

static FormalOutBackwardMatch collectBackwardMatchToDefOriginFromNode(
    const SVF::SVFGNode *StartNode, const Function *Func,
    const Value *DefOriginValue, int DefOriginMSSAPhiId, unsigned MaxHop,
    bool RequireSawStepForOriginMatch = true) {
  FormalOutBackwardMatch Out;
  if (!StartNode || !Func)
    return Out;

  const auto *DefInst =
      dyn_cast_or_null<Instruction>(simplifyOriginValue(DefOriginValue));
  const SVF::SVFFunction *SF = getSVFFunction(Func);

  struct WorkItem {
    const SVF::SVFGNode *Node = nullptr;
    unsigned Depth = 0;
    bool SawStep = false;
    llvm::SmallVector<PtrStageStep, 8> Steps;
  };

  llvm::SmallVector<WorkItem, 64> WL;
  DenseSet<size_t> Visited;
  WL.push_back({StartNode, 0, false, {}});
  Visited.insert(hash_combine(StartNode, static_cast<uint64_t>(0), false));

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem Item = std::move(WL[Head++]);
    const SVF::SVFGNode *Cur = Item.Node;
    if (!Cur || Item.Depth > MaxHop)
      continue;
    const SVF::ICFGNode *IC = Cur->getICFGNode();
    if (IC && IC->getFun() && SF && IC->getFun() != SF)
      continue;

    bool SawStep = Item.SawStep;
    llvm::SmallVector<PtrStageStep, 8> CurSteps = std::move(Item.Steps);
    const Instruction *CI = getNodeInst(Cur);
    if (CI && CI->getFunction() != Func)
      continue;

    if (CI && !isStepNodeInstMismatch(Cur, CI)) {
      if (isa<CastInst>(CI)) {
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Cast;
        CurSteps.push_back(std::move(Step));
        SawStep = true;
      } else if (const auto *LI = dyn_cast<LoadInst>(CI)) {
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Load;
        Step.LoadDepth = getLoadOperandDepth(LI);
        CurSteps.push_back(std::move(Step));
        SawStep = true;
      } else if (const auto *GEP = dyn_cast<GEPOperator>(CI)) {
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Gep;
        for (auto It = GEP->idx_begin(), End = GEP->idx_end(); It != End;
             ++It) {
          const Value *Idx = *It;
          if (const auto *CIdx = dyn_cast<ConstantInt>(Idx))
            Step.Indices.push_back(CIdx->getSExtValue());
          else {
            Step.Indices.push_back(kVarIndexSentinel);
            Step.IndexValues.push_back(Idx);
          }
        }
        CurSteps.push_back(std::move(Step));
        SawStep = true;
      }
    }

    if (SawStep || !RequireSawStepForOriginMatch) {
      if (DefOriginMSSAPhiId >= 0 &&
          (isa<SVF::IntraMSSAPHISVFGNode>(Cur) ||
           isa<SVF::InterMSSAPHISVFGNode>(Cur)) &&
          static_cast<int>(Cur->getId()) == DefOriginMSSAPhiId) {
        Out.Related = true;
        Out.HitMSSAPhi = true;
        Out.BackwardSteps = std::move(CurSteps);
        return Out;
      }
      if (DefInst && CI && isa<StoreInst>(CI) && CI == DefInst) {
        Out.Related = true;
        Out.HitStore = true;
        Out.BackwardSteps = std::move(CurSteps);
        return Out;
      }
    }

    for (auto IE = Cur->InEdgeBegin(), IEnd = Cur->InEdgeEnd(); IE != IEnd;
         ++IE) {
      const SVF::SVFGEdge *E = *IE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Src = E->getSrcNode();
      if (!Src)
        continue;
      size_t K = hash_combine(Src, hashSteps(CurSteps), SawStep);
      if (!Visited.insert(K).second)
        continue;
      llvm::SmallVector<PtrStageStep, 8> Copy;
      Copy.append(CurSteps.begin(), CurSteps.end());
      WL.push_back({Src, Item.Depth + 1, SawStep, std::move(Copy)});
    }
  }

  return Out;
}

static FormalOutBackwardMatch collectFormalOutBackwardMatchToDefOrigin(
    const SVF::FormalOUTSVFGNode *FormalOutNode, const Function *Func,
    const Value *DefOriginValue, int DefOriginMSSAPhiId, unsigned MaxHop) {
  return collectBackwardMatchToDefOriginFromNode(
      FormalOutNode, Func, DefOriginValue, DefOriginMSSAPhiId, MaxHop);
}

static void collectValStoreExpansion(const SVF::SVFGNode *StartNode,
                                     ArrayRef<PtrStageStep> BaseSteps,
                                     const Value *BaseTailVal,
                                     const Function *Func, SVF::SVFG *Svfg,
                                     StepsList &OutSteps) {
  if (!StartNode || !Func)
    return;

  struct WorkItem {
    const SVF::SVFGNode *Node = nullptr;
    llvm::SmallVector<PtrStageStep, 8> Steps;
    bool SawFormalOut = false;
    bool SawActualOut = false;
    const Value *TailVal = nullptr;
    unsigned Depth = 0;
  };

  static constexpr unsigned kExpandDepthLimit = 64;
  llvm::SmallVector<WorkItem, 128> WL;
  DenseSet<size_t> Visited;
  llvm::SmallVector<PtrStageStep, 8> InitSteps;
  InitSteps.append(BaseSteps.begin(), BaseSteps.end());
  WL.push_back({StartNode, std::move(InitSteps), false, false, BaseTailVal, 0});
  Visited.insert(hash_combine(StartNode, hashSteps(BaseSteps), false, false,
                              static_cast<unsigned>(0)));
  const bool HasEscapeBridge = hasFormalOutToActualOutBridge(Func, Svfg);

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem Item = std::move(WL[Head++]);
    const SVF::SVFGNode *Cur = Item.Node;
    if (!Cur || Item.Depth > kExpandDepthLimit)
      continue;

    llvm::SmallVector<PtrStageStep, 8> CurSteps = Item.Steps;
    bool SawFormalOut = Item.SawFormalOut;
    bool SawActualOut = Item.SawActualOut;
    const Value *TailVal = Item.TailVal;
    bool CurIsValStore = false;
    bool StopExpanding = false;

    if (isa<SVF::FormalOUTSVFGNode>(Cur))
      SawFormalOut = true;
    if (isa<SVF::ActualOUTSVFGNode>(Cur))
      SawActualOut = true;

    const Instruction *CurInst = getNodeInst(Cur);
    if (CurInst) {
      const bool StepMismatch = isStepNodeInstMismatch(Cur, CurInst);
      if (StepMismatch) {
        // 建模节点：不记 step，仅保留遍历连通性。
      } else if (isa<CastInst>(CurInst)) {
        TailVal = CurInst;
      } else if (const auto *LI = dyn_cast<LoadInst>(CurInst)) {
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Load;
        Step.LoadDepth = getLoadOperandDepth(LI);
        CurSteps.push_back(std::move(Step));
        TailVal = LI;
        if (SawFormalOut && SawActualOut) {
          Propagation Use;
          Use.Kind = PropagationKind::FormalOutPathLoad;
          Use.Inst = LI;
          Use.Func = LI->getFunction();
          Use.FromActualParm = false;
          Use.TailVal = TailVal;
          llvm::SmallVector<Propagation, 4> Ps;
          Ps.push_back(Use);
          addStepsUnique(OutSteps, CurSteps, Ps);
        }
      } else if (const auto *GEP = dyn_cast<GEPOperator>(CurInst)) {
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Gep;
        for (auto It = GEP->idx_begin(), End = GEP->idx_end(); It != End;
             ++It) {
          const Value *Idx = *It;
          if (const auto *CI = dyn_cast<ConstantInt>(Idx))
            Step.Indices.push_back(CI->getSExtValue());
          else {
            Step.Indices.push_back(kVarIndexSentinel);
            Step.IndexValues.push_back(Idx);
          }
        }
        CurSteps.push_back(std::move(Step));
        TailVal = CurInst;
      } else if (const auto *SI = dyn_cast<StoreInst>(CurInst)) {
        const Value *SV = stripSlotCasts(SI->getValueOperand());
        const Value *TV = stripSlotCasts(TailVal);
        if (!SV)
          SV = SI->getValueOperand();
        if (!TV)
          TV = TailVal;
        if (SV && TV && sameValueOrCasts(SV, TV)) {
          PtrStageStep Step;
          Step.Kind = PtrStageStepKind::ValStore;
          CurSteps.push_back(std::move(Step));
          CurIsValStore = true;
        } else {
          Propagation Use;
          Use.Kind = PropagationKind::Normal;
          Use.Inst = SI;
          Use.Func = SI->getFunction();
          Use.FromActualParm = isa<SVF::ActualParmVFGNode>(Cur);
          Use.TailVal = TailVal;
          llvm::SmallVector<Propagation, 4> Ps;
          Ps.push_back(Use);
          addStepsUnique(OutSteps, CurSteps, Ps);
          StopExpanding = true;
        }
      } else {
        if (isa<DbgInfoIntrinsic>(CurInst)) {
          // 调试信息调用不作为传播/使用记录。
        } else if (isControlOnlyPropagationInst(CurInst)) {
          // 控制流节点（icmp/br/ret/phi）仅用于连通性，不落入 prop。
        } else {
        Propagation Use;
        Use.Kind = PropagationKind::Normal;
        if (const auto *CB = dyn_cast<CallBase>(CurInst)) {
          if (DPPRule15G::isDeallocCall(CB))
            Use.Kind = PropagationKind::FreeCall;
        }
        Use.Inst = CurInst;
        Use.Func = CurInst->getFunction();
        Use.FromActualParm = isa<SVF::ActualParmVFGNode>(Cur);
        Use.TailVal = TailVal;
        llvm::SmallVector<Propagation, 4> Ps;
        Ps.push_back(Use);
        addStepsUnique(OutSteps, CurSteps, Ps);
          StopExpanding = true;
        }
      }
    } else if (const auto *AP = dyn_cast<SVF::ActualParmVFGNode>(Cur)) {
      const Instruction *CallI = getCallInstFromCallSite(AP->getCallSite());
      Propagation Use;
      Use.Kind = PropagationKind::Normal;
      if (const auto *CB = dyn_cast_or_null<CallBase>(CallI)) {
        if (DPPRule15G::isDeallocCall(CB))
          Use.Kind = PropagationKind::FreeCall;
      }
      Use.Inst = CallI;
      Use.Func = CallI ? CallI->getFunction() : nullptr;
      Use.FromActualParm = true;
      Use.TailVal = TailVal;
      llvm::SmallVector<Propagation, 4> Ps;
      Ps.push_back(Use);
      addStepsUnique(OutSteps, CurSteps, Ps);
    }

    // 逃逸链式分析：存在 formalout->actualout bridge 时，
    // 从 actualout 前向 5 跳找 load，确认跨函数值流传播。
    if (!StopExpanding && HasEscapeBridge && isa<SVF::ActualOUTSVFGNode>(Cur)) {
      llvm::SmallVector<const SVF::SVFGNode *, 8> EscapeLoadNodes;
      collectLoadsFromActualOutNode(Cur, 5, EscapeLoadNodes);
      for (const SVF::SVFGNode *LN : EscapeLoadNodes) {
        const auto *LI = dyn_cast_or_null<LoadInst>(getNodeInst(LN));
        if (!LI)
          continue;
        llvm::SmallVector<PtrStageStep, 8> EscSteps = CurSteps;
        PtrStageStep LStep;
        LStep.Kind = PtrStageStepKind::Load;
        LStep.LoadDepth = getLoadOperandDepth(LI);
        EscSteps.push_back(std::move(LStep));
        Propagation Use;
        Use.Kind = PropagationKind::FormalOutPathLoad;
        Use.Inst = LI;
        Use.Func = LI->getFunction();
        Use.FromActualParm = false;
        Use.TailVal = LI;
        llvm::SmallVector<Propagation, 4> Ps;
        Ps.push_back(Use);
        addStepsUnique(OutSteps, EscSteps, Ps);
      }
    }

    if (StopExpanding)
      continue;

    for (auto ItE = Cur->OutEdgeBegin(), EndE = Cur->OutEdgeEnd(); ItE != EndE;
         ++ItE) {
      const SVF::SVFGEdge *E = *ItE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst)
        continue;
      if (CurIsValStore) {
        const Instruction *DstI = getNodeInst(Dst);
        if (isa_and_nonnull<StoreInst>(DstI))
          continue;
      }
      size_t Key = hash_combine(Dst, hashSteps(CurSteps), SawFormalOut,
                                SawActualOut, Item.Depth + 1);
      if (!Visited.insert(Key).second)
        continue;
      llvm::SmallVector<PtrStageStep, 8> Copy;
      Copy.append(CurSteps.begin(), CurSteps.end());
      WL.push_back({Dst, std::move(Copy), SawFormalOut, SawActualOut, TailVal,
                    Item.Depth + 1});
    }
  }
}

// 从 DefOrigin 出边前向遍历 SVFG，收集该 DefOrigin 的所有 steps。
static void collectForwardStepsFromDefOrigin(
    const SVF::SVFGNode *DefNode, const Function *Func, SVF::SVFG *Svfg,
    StepsList &OutSteps, const Instruction *AnchorInstForSlice = nullptr,
    const Value *SliceDefOriginValue = nullptr,
    int SliceDefOriginMSSAPhiId = -1) {
  if (!DefNode || !Func)
    return;

  const bool StepsDbg = shouldLogRule15StepsForFunc(Func);
  const auto StepsStart = SteadyClock::now();
  const size_t OutStepsBefore = OutSteps.size();
  uint64_t PopCnt = 0;
  uint64_t MaxWorklist = 1;
  uint64_t NullNodeSkipCnt = 0;
  uint64_t FuncBoundarySkipCnt = 0;
  uint64_t SliceReachSkipCnt = 0;
  uint64_t SliceBackwardSkipCnt = 0;
  uint64_t MismatchCnt = 0;
  uint64_t MismatchLogCnt = 0;
  uint64_t MismatchStopCnt = 0;
  uint64_t RecordedUseStopCnt = 0;
  uint64_t ValStoreStopCnt = 0;
  uint64_t ValBridgeStartCnt = 0;
  uint64_t ValBridgeTerminalCnt = 0;
  uint64_t ValBridgeMissCnt = 0;
  uint64_t LeafStopCnt = 0;
  uint64_t EdgeScanCnt = 0;
  uint64_t EdgeFilteredCnt = 0;
  uint64_t EdgeVisitedDupCnt = 0;
  uint64_t EdgeEnqueueCnt = 0;
  static constexpr uint64_t kStepsProgressInterval = 5000;
  static constexpr uint64_t kMismatchLogCap = 32;
  auto getNodeKindTag = [](const SVF::SVFGNode *N) -> const char * {
    if (!N)
      return "null";
    if (isa<SVF::StmtSVFGNode>(N))
      return "stmt";
    if (isa<SVF::IntraMSSAPHISVFGNode>(N))
      return "intra-mssaphi";
    if (isa<SVF::InterMSSAPHISVFGNode>(N))
      return "inter-mssaphi";
    if (isa<SVF::FormalINSVFGNode>(N))
      return "formalin";
    if (isa<SVF::FormalOUTSVFGNode>(N))
      return "formalout";
    if (isa<SVF::ActualINSVFGNode>(N))
      return "actualin";
    if (isa<SVF::ActualOUTSVFGNode>(N))
      return "actualout";
    return "other";
  };
  if (StepsDbg) {
    errs() << "[DPPRule15] steps.fwd.start"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " def_node_id=" << static_cast<uint64_t>(DefNode->getId())
           << " def_node_kind=" << getNodeKindTag(DefNode)
           << " def_inst=";
    if (const Instruction *DI = getNodeInst(DefNode))
      errs() << *DI;
    else
      errs() << "<null>";
    errs() << " slice_anchor=";
    if (AnchorInstForSlice)
      errs() << *AnchorInstForSlice;
    else
      errs() << "<null>";
    errs() << "\n";
  }

  struct WorkItem {
    const SVF::SVFGNode *Node = nullptr;
    llvm::SmallVector<PtrStageStep, 8> Steps;
    bool SawFormalOut = false;
    bool SawActualOut = false;
    const Value *TailVal = nullptr;
  };

  llvm::SmallVector<WorkItem, 64> WL;
  DenseSet<size_t> Visited;
  WL.push_back({DefNode, {}, false, false, nullptr});
  Visited.insert(hash_combine(DefNode, static_cast<uint64_t>(0)));

  size_t Head = 0;
  while (Head < WL.size()) {
    ++PopCnt;
    const uint64_t CurWL = static_cast<uint64_t>(WL.size() - Head);
    if (CurWL > MaxWorklist)
      MaxWorklist = CurWL;
    WorkItem Item = WL[Head++];
    const SVF::SVFGNode *Cur = Item.Node;
    llvm::SmallVector<PtrStageStep, 8> CurSteps = Item.Steps;
    bool SawFormalOut = Item.SawFormalOut;
    bool SawActualOut = Item.SawActualOut;
    const Value *TailVal = Item.TailVal;
    if (!Cur) {
      ++NullNodeSkipCnt;
      continue;
    }

    if (StepsDbg && (PopCnt % kStepsProgressInterval == 0)) {
      errs() << "[DPPRule15] steps.fwd.progress"
             << " func=" << (Func ? Func->getName() : StringRef("<null>"))
             << " popped=" << PopCnt
             << " wl_pending=" << (WL.size() - Head)
             << " visited_states=" << Visited.size()
             << " cur_node_id=" << static_cast<uint64_t>(Cur->getId())
             << " cur_kind=" << getNodeKindTag(Cur)
             << " cur_steps=" << CurSteps.size() << "\n";
    }

    const SVF::ICFGNode *IC = Cur->getICFGNode();
    if (IC && IC->getFun() && IC->getFun() != getSVFFunction(Func)) {
      ++FuncBoundarySkipCnt;
      continue;
    }

    const Instruction *CurInst = getNodeInst(Cur);
    if (AnchorInstForSlice && CurInst && CurInst != AnchorInstForSlice) {
      if (!isInstructionForwardReachableInFunction(AnchorInstForSlice, CurInst)) {
        ++SliceReachSkipCnt;
        continue;
      }
    }
    if (AnchorInstForSlice && CurInst &&
        (isa<LoadInst>(CurInst) || isa<StoreInst>(CurInst))) {
      FormalOutBackwardMatch BM = collectBackwardMatchToDefOriginFromNode(
          Cur, Func, SliceDefOriginValue, SliceDefOriginMSSAPhiId, 16,
          /*RequireSawStepForOriginMatch=*/false);
      if (!BM.Related) {
        ++SliceBackwardSkipCnt;
        continue;
      }
    }
    bool RecordedUse = false;
    bool IsValStoreNode = false;
    bool StopByMismatch = false;
    const bool IsDefNode = (Cur == DefNode);
    if (CurInst) {
      const bool StepMismatch = isStepNodeInstMismatch(Cur, CurInst);
      const bool IsMSSAPhiNode =
          isa<SVF::IntraMSSAPHISVFGNode>(Cur) ||
          isa<SVF::InterMSSAPHISVFGNode>(Cur);
      if (StepMismatch) {
        ++MismatchCnt;
        if (StepsDbg && MismatchLogCnt < kMismatchLogCap) {
          ++MismatchLogCnt;
          errs() << "[DPPRule15] steps.fwd.mismatch"
                 << " func="
                 << (Func ? Func->getName() : StringRef("<null>"))
                 << " node_id=" << static_cast<uint64_t>(Cur->getId())
                 << " node_kind=" << getNodeKindTag(Cur)
                 << " inst=" << *CurInst
                 << " action="
                 << (IsMSSAPhiNode ? "skip-semantics-continue"
                                   : "skip-semantics-stop")
                 << "\n";
        }
        // 中文注释：普通 mismatch 节点硬终止当前路径；
        // 但 MSSAPHI 仅作为内存版本合流点，允许跳过语义后继续沿边扩展，
        // 避免因 ICFG 回退指令（如控制变量 load）导致误截断后续真实 use。
        if (!IsMSSAPhiNode) {
          StopByMismatch = true;
          ++MismatchStopCnt;
        }
      } else if (isa<CastInst>(CurInst)) {
        // cast 只用于跳过，不进入 steps（避免把类型转换当成访问路径）。
        TailVal = CurInst;
      } else if (const auto *LI = dyn_cast<LoadInst>(CurInst)) {
        // 记录 load 的指针层级。
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Load;
        Step.LoadDepth = getLoadOperandDepth(LI);
        CurSteps.push_back(std::move(Step));
        TailVal = LI;
        if (SawFormalOut && SawActualOut) {
          // formalout -> actualout -> (cast)load 的传播用途。
          Propagation Use;
          Use.Kind = PropagationKind::FormalOutPathLoad;
          Use.Inst = LI;
          Use.Func = LI->getFunction();
          Use.FromActualParm = false;
          Use.TailVal = TailVal;
          llvm::SmallVector<Propagation, 4> Propagations;
          Propagations.push_back(Use);
          addStepsUnique(OutSteps, CurSteps, Propagations);
        }
      } else if (const auto *GEP = dyn_cast<GEPOperator>(CurInst)) {
        // 记录 gep 的 indices（变量索引用 var 占位）。
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Gep;
        for (auto It = GEP->idx_begin(), End = GEP->idx_end(); It != End;
             ++It) {
          const Value *Idx = *It;
          if (const auto *CI = dyn_cast<ConstantInt>(Idx))
            Step.Indices.push_back(CI->getSExtValue());
          else {
            Step.Indices.push_back(kVarIndexSentinel);
            // 只记录 var index 的值，常量 index 不记录。
            Step.IndexValues.push_back(Idx);
          }
        }
        CurSteps.push_back(std::move(Step));
        TailVal = CurInst;
      } else if (const auto *SI = dyn_cast<StoreInst>(CurInst)) {
        // valop-store 传播：store 的 value 与当前值流 tail 相同，视为传播节点继续追踪。
        const Value *SV = stripSlotCasts(SI->getValueOperand());
        const Value *TV = stripSlotCasts(TailVal);
        if (!SV)
          SV = SI->getValueOperand();
        if (!TV)
          TV = TailVal;
        if (!IsDefNode && SV && TV && sameValueOrCasts(SV, TV)) {
          // valstore 桥接：不计入 steps，后续在函数内前向跳过传播链继续分析。
          IsValStoreNode = true;
        } else if (!IsDefNode) {
          // 非 valop-store 的 store 仍按终止传播处理。
          Propagation Use;
          Use.Kind = PropagationKind::Normal;
          Use.Inst = CurInst;
          Use.Func = CurInst->getFunction();
          Use.FromActualParm = isa<SVF::ActualParmVFGNode>(Cur);
          Use.TailVal = TailVal;
          llvm::SmallVector<Propagation, 4> Propagations;
          Propagations.push_back(Use);
          addStepsUnique(OutSteps, CurSteps, Propagations);
          RecordedUse = true;
        }
      } else if (!IsDefNode) {
        // 非 load/gep/cast：视为进一步传播/使用指针，记录用途并终止该路径。
        // 不依赖返回类型是否为指针，避免遗漏 store/icmp/call/ret 等场景。
        Propagation Use;
        Use.Kind = PropagationKind::Normal;
        if (const auto *CB = dyn_cast<CallBase>(CurInst)) {
          // 若当前节点本身就是 free/delete 调用，则标记为释放行为。
          if (DPPRule15G::isDeallocCall(CB))
            Use.Kind = PropagationKind::FreeCall;
        }
        Use.Inst = CurInst;
        Use.Func = CurInst->getFunction();
        Use.FromActualParm = isa<SVF::ActualParmVFGNode>(Cur);
        Use.TailVal = TailVal;
        llvm::SmallVector<Propagation, 4> Propagations;
        Propagations.push_back(Use);
        addStepsUnique(OutSteps, CurSteps, Propagations);
        RecordedUse = true;
      }
    } else {
      // ActualParm 节点可能没有对应指令（外部库函数等），记录调试信息。
      if (!IsDefNode) {
        if (const auto *AP = dyn_cast<SVF::ActualParmVFGNode>(Cur)) {
          const Instruction *CallI = getCallInstFromCallSite(AP->getCallSite());
          Propagation Use;
          Use.Kind = PropagationKind::Normal;
          if (const auto *CB = dyn_cast_or_null<CallBase>(CallI)) {
            // actualparam 后接 free/delete，标记为释放行为。
            if (DPPRule15G::isDeallocCall(CB))
              Use.Kind = PropagationKind::FreeCall;
          }
          Use.Inst = CallI;
          Use.Func = CallI ? CallI->getFunction() : nullptr;
          Use.FromActualParm = true;
          Use.TailVal = TailVal;
          llvm::SmallVector<Propagation, 4> Propagations;
          Propagations.push_back(Use);
          addStepsUnique(OutSteps, CurSteps, Propagations);
          RecordedUse = true;
          if (!CallI) {
            // 仅做调试提示，便于定位无指令的 ActualParm 节点。
            errs() << "[DPPRule15] actualparm.noinst node=" << AP->toString()
                   << "\n";
          }
        }
      }
    }
    if (StopByMismatch)
      continue;
    if (RecordedUse) {
      ++RecordedUseStopCnt;
      continue;
    }

    if (IsValStoreNode) {
      ++ValStoreStopCnt;
      ++ValBridgeStartCnt;
      struct BridgeItem {
        const SVF::SVFGNode *Node = nullptr;
        const Value *TailVal = nullptr;
        unsigned Depth = 0;
      };
      static constexpr unsigned kValBridgeDepthLimit = 64;
      llvm::SmallVector<BridgeItem, 32> BWL;
      DenseSet<size_t> BVisited;
      BWL.push_back({Cur, TailVal, 0});
      BVisited.insert(hash_combine(Cur, reinterpret_cast<uintptr_t>(TailVal)));
      bool BridgeFoundTerminal = false;

      auto isBridgeINOUT = [](const SVF::SVFGNode *N) {
        return isa<SVF::FormalINSVFGNode>(N) || isa<SVF::FormalOUTSVFGNode>(N) ||
               isa<SVF::ActualINSVFGNode>(N) || isa<SVF::ActualOUTSVFGNode>(N);
      };
      auto isBridgeMSSAPhi = [](const SVF::SVFGNode *N) {
        return isa<SVF::IntraMSSAPHISVFGNode>(N) ||
               isa<SVF::InterMSSAPHISVFGNode>(N);
      };

      size_t BHead = 0;
      while (BHead < BWL.size()) {
        BridgeItem BI = BWL[BHead++];
        const SVF::SVFGNode *BN = BI.Node;
        if (!BN || BI.Depth > kValBridgeDepthLimit)
          continue;
        const SVF::ICFGNode *BIC = BN->getICFGNode();
        if (BIC && BIC->getFun() && BIC->getFun() != getSVFFunction(Func))
          continue;

        bool BridgeCont = false;
        const bool BNIsINOUT = isBridgeINOUT(BN);
        const bool BNIsMSSAPhi = isBridgeMSSAPhi(BN);
        const Instruction *BIInst = getNodeInst(BN);
        const Value *BTail = BI.TailVal;

        if (BNIsINOUT || BNIsMSSAPhi) {
          BridgeCont = true;
        } else if (BIInst) {
          if (const auto *BCI = dyn_cast<CastInst>(BIInst)) {
            BTail = BCI;
            BridgeCont = true;
          } else if (const auto *BLI = dyn_cast<LoadInst>(BIInst)) {
            BTail = BLI;
            BridgeCont = true;
          } else if (const auto *BStore = dyn_cast<StoreInst>(BIInst)) {
            const Value *SV = stripSlotCasts(BStore->getValueOperand());
            const Value *TV = stripSlotCasts(BTail);
            if (!SV)
              SV = BStore->getValueOperand();
            if (!TV)
              TV = BTail;
            // 仅沿“当前值流槽位”桥接，避免跨到不相关 store。
            BridgeCont = (SV && TV && sameValueOrCasts(SV, TV));
          } else if (const auto *BPN = dyn_cast<PHINode>(BIInst)) {
            if (BPN->getType() && BPN->getType()->isPointerTy())
              BTail = BPN;
            BridgeCont = true;
          }
        }

        if (!BridgeCont) {
          // 命中首个非 store/cast/load/phi 节点：回到常规 steps 分析逻辑。
          size_t Key = hash_combine(BN, hashSteps(CurSteps), SawFormalOut,
                                    SawActualOut);
          if (Visited.insert(Key).second) {
            llvm::SmallVector<PtrStageStep, 8> Copy;
            Copy.append(CurSteps.begin(), CurSteps.end());
            WL.push_back({BN, std::move(Copy), SawFormalOut, SawActualOut,
                          BTail});
            ++EdgeEnqueueCnt;
          } else {
            ++EdgeVisitedDupCnt;
          }
          BridgeFoundTerminal = true;
          ++ValBridgeTerminalCnt;
          continue;
        }

        for (auto ItE = BN->OutEdgeBegin(), EndE = BN->OutEdgeEnd(); ItE != EndE;
             ++ItE) {
          const SVF::SVFGEdge *E = *ItE;
          if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge()))
            continue;
          const SVF::SVFGNode *Dst = E->getDstNode();
          if (!Dst)
            continue;
          size_t BK =
              hash_combine(Dst, reinterpret_cast<uintptr_t>(BTail));
          if (!BVisited.insert(BK).second)
            continue;
          BWL.push_back({Dst, BTail, BI.Depth + 1});
        }
      }

      if (!BridgeFoundTerminal) {
        ++ValBridgeMissCnt;
        if (Cur != DefNode)
          addStepsUnique(OutSteps, CurSteps, {});
      }
      continue;
    }

    // 记录 formalout/actualout 经过情况。
    if (isa<SVF::FormalOUTSVFGNode>(Cur))
      SawFormalOut = true;
    if (isa<SVF::ActualOUTSVFGNode>(Cur))
      SawActualOut = true;

    bool EnqueuedEdge = false;
    for (auto ItE = Cur->OutEdgeBegin(), EndE = Cur->OutEdgeEnd(); ItE != EndE;
         ++ItE) {
      ++EdgeScanCnt;
      const SVF::SVFGEdge *E = *ItE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge())) {
        ++EdgeFilteredCnt;
        continue;
      }
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst) {
        ++EdgeFilteredCnt;
        continue;
      }
      size_t Key = hash_combine(Dst, hashSteps(CurSteps), SawFormalOut,
                                SawActualOut);
      if (Visited.insert(Key).second) {
        llvm::SmallVector<PtrStageStep, 8> Copy;
        Copy.append(CurSteps.begin(), CurSteps.end());
        WL.push_back({Dst, std::move(Copy), SawFormalOut, SawActualOut, TailVal});
        EnqueuedEdge = true;
        ++EdgeEnqueueCnt;
      } else {
        ++EdgeVisitedDupCnt;
      }
    }
    if (!EnqueuedEdge && Cur != DefNode) {
      // DefNode 自身不保留叶子路径，避免产生空 steps 的占位记录。
      addStepsUnique(OutSteps, CurSteps, {});
      ++LeafStopCnt;
    }
  }

  if (StepsDbg) {
    const auto StepsDone = SteadyClock::now();
    errs() << "[DPPRule15] steps.fwd.done"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " ms=" << elapsedMs(StepsStart, StepsDone)
           << " popped=" << PopCnt
           << " max_wl=" << MaxWorklist
           << " visited_states=" << Visited.size()
           << " out_steps_before=" << OutStepsBefore
           << " out_steps_after=" << OutSteps.size()
           << " out_steps_added=" << (OutSteps.size() - OutStepsBefore)
           << " mismatch_cnt=" << MismatchCnt
           << " mismatch_logged=" << MismatchLogCnt
           << " mismatch_stopped=" << MismatchStopCnt
           << " mismatch_suppressed="
           << ((MismatchCnt > MismatchLogCnt) ? (MismatchCnt - MismatchLogCnt) : 0)
           << " stop_use=" << RecordedUseStopCnt
           << " stop_valstore=" << ValStoreStopCnt
           << " valbridge_start=" << ValBridgeStartCnt
           << " valbridge_terminal=" << ValBridgeTerminalCnt
           << " valbridge_miss=" << ValBridgeMissCnt
           << " stop_leaf=" << LeafStopCnt
           << " skip_null=" << NullNodeSkipCnt
           << " skip_func_boundary=" << FuncBoundarySkipCnt
           << " skip_slice_reach=" << SliceReachSkipCnt
           << " skip_slice_backward=" << SliceBackwardSkipCnt
           << " edge_scan=" << EdgeScanCnt
           << " edge_filtered=" << EdgeFilteredCnt
           << " edge_dup=" << EdgeVisitedDupCnt
           << " edge_enqueue=" << EdgeEnqueueCnt << "\n";
  }
}

static void collectForwardReachableBlocksFromAnchor(
    const Instruction *AnchorInst,
    llvm::SmallPtrSetImpl<const BasicBlock *> &Out) {
  Out.clear();
  if (!AnchorInst || !AnchorInst->getParent())
    return;
  llvm::SmallVector<const BasicBlock *, 64> Q;
  const BasicBlock *Start = AnchorInst->getParent();
  Out.insert(Start);
  Q.push_back(Start);
  size_t Head = 0;
  while (Head < Q.size()) {
    const BasicBlock *BB = Q[Head++];
    for (const BasicBlock *Succ : successors(BB)) {
      if (!Succ || !Out.insert(Succ).second)
        continue;
      Q.push_back(Succ);
    }
  }
}

static void collectCecrSliceStepsFromCfgCandidates(
    const Instruction *AnchorInst, const Function *Func,
    const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap,
    const Value *DefOriginValue, int DefOriginMSSAPhiId, StepsList &OutSteps) {
  if (!AnchorInst || !Func || !InstMap || !DefOriginValue)
    return;

  llvm::SmallPtrSet<const BasicBlock *, 32> ReachableBBs;
  collectForwardReachableBlocksFromAnchor(AnchorInst, ReachableBBs);
  if (ReachableBBs.empty())
    return;

  unsigned TotalCandidates = 0;
  unsigned RelatedCandidates = 0;

  for (const BasicBlock *BB : ReachableBBs) {
    if (!BB)
      continue;
    bool SeenAnchorInBB = (BB != AnchorInst->getParent());
    for (const Instruction &I : *BB) {
      if (!SeenAnchorInBB) {
        if (&I == AnchorInst)
          SeenAnchorInBB = true;
        continue;
      }
      const auto *LI = dyn_cast<LoadInst>(&I);
      const auto *SI = dyn_cast<StoreInst>(&I);
      if (!LI && !SI)
        continue;
      ++TotalCandidates;
      auto ItN = InstMap->find(&I);
      if (ItN == InstMap->end() || !ItN->second)
        continue;
      FormalOutBackwardMatch BM = collectBackwardMatchToDefOriginFromNode(
          ItN->second, Func, DefOriginValue, DefOriginMSSAPhiId, 24,
          /*RequireSawStepForOriginMatch=*/false);
      if (!BM.Related)
        continue;
      ++RelatedCandidates;

      llvm::SmallVector<PtrStageStep, 8> Steps;
      Steps.append(BM.BackwardSteps.rbegin(), BM.BackwardSteps.rend());
      llvm::SmallVector<Propagation, 4> Ps;

      if (LI) {
        Propagation PU;
        PU.Kind = PropagationKind::Normal;
        PU.Inst = LI;
        PU.Func = Func;
        PU.FromActualParm = false;
        PU.TailVal = LI;
        Ps.push_back(PU);

        for (const User *U : LI->users()) {
          const auto *CB = dyn_cast<CallBase>(U);
          if (!CB || CB->getFunction() != Func)
            continue;
          bool AsActual = false;
          for (const Value *Arg : CB->args()) {
            if (Arg == LI) {
              AsActual = true;
              break;
            }
          }
          if (!AsActual)
            continue;
          Propagation CP;
          CP.Kind = DPPRule15G::isDeallocCall(CB) ? PropagationKind::FreeCall
                                                  : PropagationKind::Normal;
          CP.Inst = CB;
          CP.Func = Func;
          CP.FromActualParm = true;
          CP.TailVal = LI;
          Ps.push_back(CP);
        }
      } else if (SI) {
        Propagation PU;
        PU.Kind = PropagationKind::Normal;
        PU.Inst = SI;
        PU.Func = Func;
        PU.FromActualParm = false;
        PU.TailVal = SI->getPointerOperand();
        Ps.push_back(PU);
      }

      if (!Ps.empty())
        addStepsUnique(OutSteps, Steps, Ps);
    }
  }

  errs() << "[DPPRule15] cecr.slice.candidates"
         << " func=" << (Func ? Func->getName() : StringRef("<null>"))
         << " anchor=";
  if (AnchorInst)
    errs() << *AnchorInst;
  else
    errs() << "<null>";
  errs() << " total=" << TotalCandidates
         << " related=" << RelatedCandidates
         << " entries=" << OutSteps.size() << "\n";
}

// 从 DefOrigin 到 Anchor 的 load/gep 序列构造 StageSteps。
// === 核心：SVFG 后向遍历获取源头与定义源头 ===
static BackwardSourceInfo collectBackwardSources(
    const SVF::SVFGNode *StartNode, const Instruction *AnchorInst,
    const Function *Func,
    const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap,
    SVF::PAG *pag, SVF::SVFG *svfg,
    SmallVectorImpl<PtrStageRecord> *StageRecords,
    BackwardCollectStats *Stats) {
  BackwardSourceInfo Out;
  if (!StartNode || !Func || !InstMap || !pag || !svfg)
    return Out;

  // 仅依据值本身判断全局来源，避免构造访问路径。
  auto recordGlobalFromValue = [&](const Value *V) {
    if (!V || !V->getType()->isPointerTy())
      return;
    const Value *Stripped = V->stripPointerCasts();
    const auto *GV = dyn_cast_or_null<GlobalValue>(Stripped);
    if (!GV)
      return;
    addGlobalBaseUnique(Out, GV);
  };

  const SVF::SVFFunction *SF = getSVFFunction(Func);
  DenseMap<const Instruction *, unsigned> InstOrder;
  buildInstOrder(Func, InstOrder);
  auto AnchorIt = AnchorInst ? InstOrder.find(AnchorInst) : InstOrder.end();
  unsigned AnchorOrder = AnchorIt != InstOrder.end() ? AnchorIt->second : 0;
  unsigned AnchorLine = getInstLine(AnchorInst);

  auto IsBeforeAnchor = [&](const Instruction *I) -> bool {
    if (!I)
      return false;
    if (I->getFunction() != Func)
      return false;
    if (AnchorIt == InstOrder.end() && !AnchorLine)
      return true;
    if (AnchorIt != InstOrder.end()) {
      auto ItO = InstOrder.find(I);
      if (ItO != InstOrder.end())
        return ItO->second < AnchorOrder;
    }
    unsigned Line = getInstLine(I);
    if (Line && AnchorLine)
      return Line < AnchorLine;
    return true;
  };

  const Value *OtherOrigin = nullptr;
  const Value *DefOrigin = nullptr;
  unsigned DefOriginDepth = std::numeric_limits<unsigned>::max();
  unsigned BestOriginDepth = std::numeric_limits<unsigned>::max();
  int DefOriginMSSAPhiId = -1;
  bool DefOriginFromFormal = false;
  llvm::SmallVector<PtrStageStep, 8> DefOriginSteps;
  bool HasDefOriginSteps = false;

  auto recordOtherOrigin = [&](const Value *V) {
    V = simplifyOriginValue(V);
    if (!OtherOrigin && V)
      OtherOrigin = V;
  };

  // 记录定义源头，并同时缓存此路径上的 steps（来自同一次 SVFG 后向遍历）。
  auto recordDefOrigin = [&](const Value *V, unsigned Depth,
                             ArrayRef<PtrStageStep> Steps,
                             int MSSAPhiId = -1,
                             bool FromFormal = false) {
    V = simplifyOriginValue(V);
    if (!V)
      return;
    bool Better = false;
    if (!DefOrigin || Depth < DefOriginDepth)
      Better = true;
    else if (Depth == DefOriginDepth && FromFormal && !DefOriginFromFormal)
      Better = true;
    else if (Depth == DefOriginDepth && FromFormal == DefOriginFromFormal &&
             DefOriginMSSAPhiId < 0 && MSSAPhiId >= 0)
      Better = true;
    if (Better) {
      DefOrigin = V;
      DefOriginDepth = Depth;
      BestOriginDepth = Depth;
      DefOriginMSSAPhiId = MSSAPhiId;
      DefOriginFromFormal = FromFormal;
      DefOriginSteps.assign(Steps.begin(), Steps.end());
      HasDefOriginSteps = true;
    }
  };

  struct WorkItem {
    const SVF::SVFGNode *Node = nullptr;
    unsigned Depth = 0;
    llvm::SmallVector<PtrStageStep, 8> Steps;
  };

  llvm::SmallVector<WorkItem, 64> WL;
  DenseSet<const SVF::SVFGNode *> Visited;
  WL.push_back({StartNode, 0, {}});
  Visited.insert(StartNode);
  uint64_t MaxWL = 0;
  size_t Head = 0;

  bool PhiHandled = false;

  auto enqueue = [&](const SVF::SVFGNode *N, unsigned Depth,
                     ArrayRef<PtrStageStep> Steps) {
    if (!N)
      return;
    if (Depth > BestOriginDepth)
      return;
    if (Visited.insert(N).second) {
      llvm::SmallVector<PtrStageStep, 8> Copy;
      Copy.append(Steps.begin(), Steps.end());
      WL.push_back({N, Depth, std::move(Copy)});
    }
  };

  while (Head < WL.size()) {
    uint64_t CurWL = WL.size() - Head;
    if (CurWL > MaxWL)
      MaxWL = CurWL;
    WorkItem Item = WL[Head++];
    const SVF::SVFGNode *Cur = Item.Node;
    unsigned Depth = Item.Depth;
    if (Depth > BestOriginDepth)
      break;
    llvm::SmallVector<PtrStageStep, 8> CurSteps = Item.Steps;
    if (!Cur)
      continue;

    if (SF) {
      const SVF::ICFGNode *IC = Cur->getICFGNode();
      if (IC && IC->getFun() && IC->getFun() != SF)
        continue;
    }

    const Instruction *CurInst = getNodeInst(Cur);
    if (CurInst) {
      const bool StepMismatch = isStepNodeInstMismatch(Cur, CurInst);
      if (StepMismatch) {
        // 节点类型与指令语义不一致（常见于库函数 memory model 派生节点），
        // 不将其计入 steps；仅保留遍历连通性。
      } else if (isa<CastInst>(CurInst)) {
        // 记录 cast 但不展开细节。
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Cast;
        CurSteps.push_back(std::move(Step));
      } else if (const auto *LI = dyn_cast<LoadInst>(CurInst)) {
        // 记录 load 的指针层级（按其指针操作数的指针深度）。
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Load;
        Step.LoadDepth = getLoadOperandDepth(LI);
        CurSteps.push_back(std::move(Step));
      } else if (const auto *GEP = dyn_cast<GEPOperator>(CurInst)) {
        // 记录 gep 的 indices（变量索引用 var 占位）。
        PtrStageStep Step;
        Step.Kind = PtrStageStepKind::Gep;
        for (auto It = GEP->idx_begin(), End = GEP->idx_end(); It != End;
             ++It) {
          const Value *Idx = *It;
          if (const auto *CI = dyn_cast<ConstantInt>(Idx))
            Step.Indices.push_back(CI->getSExtValue());
          else {
            Step.Indices.push_back(kVarIndexSentinel);
            // 只记录 var index 的值，常量 index 不记录。
            Step.IndexValues.push_back(Idx);
          }
        }
        CurSteps.push_back(std::move(Step));
      }
    }

    // 打印后向遍历节点与当前 steps。

    if (isa<SVF::ActualRetVFGNode>(Cur)) {
      Out.HasInternalOrigin = true;
      recordOtherOrigin(getNodeInst(Cur));
      continue;
    }

    if (const auto *FP = dyn_cast<SVF::FormalParmVFGNode>(Cur)) {
      Out.FormalParams.insert(FP);
      continue;
    }

    if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Cur)) {
      recordGlobalFromValue(getValueFromPAGNode(Stmt->getPAGSrcNode()));
      recordGlobalFromValue(getValueFromPAGNode(Stmt->getPAGDstNode()));
      if (Stmt->getNodeKind() == SVF::VFGNode::Addr) {
        const Instruction *I = Stmt->getInst();
        if (!I) {
          Out.HasUnknownOrigin = true;
          continue;
        }
        if (isa<CallBase>(I)) {
          Out.HasInternalOrigin = true;
          recordOtherOrigin(I);
          continue;
        }
      }
    }

    if (isa<SVF::IntraMSSAPHISVFGNode>(Cur) ||
        isa<SVF::InterMSSAPHISVFGNode>(Cur)) {
      if (!PhiHandled) {
        PhiHandled = true;
        llvm::SmallVector<const Instruction *, 4> EscapeLoads;
        collectEscapeLoadsFromNode(Cur, EscapeLoads);
        if (!EscapeLoads.empty())
          Out.EscapeLoads.append(EscapeLoads.begin(), EscapeLoads.end());
      }
      struct PhiStoreCand {
        const SVF::SVFGNode *Src = nullptr;
        const StoreInst *SI = nullptr;
        ValueOriginInfo Origin;
      };
      llvm::SmallVector<PhiStoreCand, 8> PhiStores;
      for (auto ItE = Cur->InEdgeBegin(), EndE = Cur->InEdgeEnd(); ItE != EndE;
           ++ItE) {
        const SVF::SVFGEdge *E = *ItE;
        if (!E || !E->isIntraVFGEdge())
          continue;
        const SVF::SVFGNode *Src = E->getSrcNode();
        if (!Src)
          continue;
        const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Src);
        const auto *SI =
            Stmt ? dyn_cast_or_null<StoreInst>(Stmt->getInst()) : nullptr;
        if (!SI || !IsBeforeAnchor(SI))
          continue;
        Out.SawStore = true;
        recordGlobalFromValue(SI->getPointerOperand());
        recordGlobalFromValue(SI->getValueOperand());
        ValueOriginInfo Origin =
            classifyValueOrigin(SI->getValueOperand(), Func, pag, svfg);
        if (Origin.Kind == ValueOriginKind::Formal && Origin.Formal)
          Out.FormalParams.insert(Origin.Formal);
        if (Origin.Kind == ValueOriginKind::Local) {
          Out.HasInternalOrigin = true;
          recordOtherOrigin(SI->getValueOperand());
        }
        PhiStores.push_back({Src, SI, Origin});
      }

      if (!PhiStores.empty()) {
        unsigned Chosen = 0;
        for (unsigned I = 0; I < PhiStores.size(); ++I) {
          if (PhiStores[I].Origin.Kind == ValueOriginKind::Formal) {
            Chosen = I;
            break;
          }
        }
        recordDefOrigin(PhiStores[Chosen].SI, Depth, CurSteps, Cur->getId(),
                        PhiStores[Chosen].Origin.Kind ==
                            ValueOriginKind::Formal);
      }

      for (const PhiStoreCand &C : PhiStores) {
        if (C.Origin.Kind == ValueOriginKind::Formal ||
            C.Origin.Kind == ValueOriginKind::Local ||
            C.Origin.Kind == ValueOriginKind::Global)
          continue;
        const Value *Val = C.SI ? C.SI->getValueOperand() : nullptr;
        const Value *Stripped = Val ? Val->stripPointerCasts() : nullptr;
        if (!Stripped || isa<Constant>(Stripped))
          continue;
        enqueue(C.Src, Depth + 1, CurSteps);
      }
      continue;
    }

    if (isAllocaAddrNode(Cur)) {
      unsigned InCount = 0;
      bool AllocaOnly = true;
      for (auto InIt = Cur->InEdgeBegin(), InEnd = Cur->InEdgeEnd();
           InIt != InEnd; ++InIt) {
        ++InCount;
        const SVF::SVFGEdge *E = *InIt;
        if (!E || !E->isDirectVFGEdge() || !isAllocaAddrNode(E->getSrcNode())) {
          AllocaOnly = false;
          break;
        }
      }
      if (InCount == 1 && AllocaOnly) {
        debugRule15("alloca.expand", getNodeInst(Cur), nullptr, nullptr);
        for (auto OutIt = Cur->OutEdgeBegin(), OutEnd = Cur->OutEdgeEnd();
             OutIt != OutEnd; ++OutIt) {
          const SVF::SVFGEdge *E = *OutIt;
          if (!E || !E->isDirectVFGEdge())
            continue;
          const SVF::SVFGNode *Dst = E->getDstNode();
          if (!Dst)
            continue;
          if (isa<SVF::IntraMSSAPHISVFGNode>(Dst) ||
              isa<SVF::InterMSSAPHISVFGNode>(Dst)) {
            enqueue(Dst, Depth + 1, CurSteps);
            continue;
          }
          if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Dst)) {
            if (isa<StoreInst>(Stmt->getInst())) {
              enqueue(Dst, Depth + 1, CurSteps);
            }
          }
        }
        continue;
      }
    }

    if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Cur)) {
      const auto *SI = dyn_cast_or_null<StoreInst>(Stmt->getInst());
      if (SI) {
        if (!IsBeforeAnchor(SI))
          continue;
        Out.SawStore = true;
        recordDefOrigin(SI, Depth, CurSteps);
        recordGlobalFromValue(SI->getPointerOperand());
        recordGlobalFromValue(SI->getValueOperand());
        // 仅依赖值本身的形式判断来源，不使用访问路径构造。
        ValueOriginInfo Origin =
            classifyValueOrigin(SI->getValueOperand(), Func, pag, svfg);
        if (Origin.Kind == ValueOriginKind::Formal) {
          if (Origin.Formal)
            Out.FormalParams.insert(Origin.Formal);
          for (auto InIt = Cur->InEdgeBegin(), InEnd = Cur->InEdgeEnd();
               InIt != InEnd; ++InIt) {
            const SVF::SVFGEdge *E = *InIt;
            if (!E)
              continue;
            if (const auto *FP =
                    dyn_cast<SVF::FormalParmVFGNode>(E->getSrcNode()))
              Out.FormalParams.insert(FP);
          }
          continue;
        }
        if (Origin.Kind == ValueOriginKind::Local) {
          Out.HasInternalOrigin = true;
          recordOtherOrigin(SI->getValueOperand());
          continue;
        }
        if (Origin.Kind == ValueOriginKind::Global) {
          continue;
        }
        const Value *Val = SI->getValueOperand();
        const Value *Stripped = Val ? Val->stripPointerCasts() : nullptr;
        if (!Stripped || isa<Constant>(Stripped))
          continue;
        if (const auto *VInst = dyn_cast<Instruction>(Stripped)) {
          auto ItV = InstMap->find(VInst);
          if (ItV != InstMap->end())
            enqueue(ItV->second, Depth + 1, CurSteps);
        }
        continue;
      }
    }

    // 对 GEP，仅沿 base 指针的入边继续，不追 index 操作数的入边。
    if (CurInst) {
      if (const auto *GEP = dyn_cast<GEPOperator>(CurInst)) {
        const Value *Base = GEP->getPointerOperand();
        bool Enqueued = false;
        for (auto ItE = Cur->InEdgeBegin(), EndE = Cur->InEdgeEnd();
             ItE != EndE; ++ItE) {
          const SVF::SVFGEdge *E = *ItE;
          if (!E)
            continue;
          const SVF::SVFGNode *Src = E->getSrcNode();
          if (!Src)
            continue;
          const bool IsIntra = E->isIntraVFGEdge();
          const bool IsMatch = svfgNodeMatchesValue(Src, Base);
          if (!IsIntra || !IsMatch)
            continue;
          enqueue(Src, Depth + 1, CurSteps);
          Enqueued = true;
        }
        if (Enqueued)
          continue;
      }
    }

    for (auto ItE = Cur->InEdgeBegin(), EndE = Cur->InEdgeEnd(); ItE != EndE;
         ++ItE) {
      const SVF::SVFGEdge *E = *ItE;
      if (!E || !E->isIntraVFGEdge())
        continue;
      const SVF::SVFGNode *Src = E->getSrcNode();
      if (!Src)
        continue;
      enqueue(Src, Depth + 1, CurSteps);
    }
  }

  if (Stats) {
    Stats->BackwardVisited = Visited.size();
    Stats->BackwardMaxWorklist = MaxWL;
  }

  if (Out.FormalParams.empty() && !Out.HasGlobalOrigin &&
      !Out.HasInternalOrigin && !Out.HasUnknownOrigin && Out.SawStore)
    Out.HasUnknownOrigin = true;

  for (const SVF::FormalParmVFGNode *FP : Out.FormalParams) {
    const Value *FormalVal = getValueFromPAGNode(FP ? FP->getParam() : nullptr);
    addValueUnique(Out.OriginValues, simplifyOriginValue(FormalVal));
  }
  for (const GlobalValue *GV : Out.GlobalBases)
    addValueUnique(Out.OriginValues, GV);
  if (Out.OriginValues.empty() && OtherOrigin)
    addValueUnique(Out.OriginValues, OtherOrigin);

  if (DefOrigin) {
    bool Shared = false;
    for (const Value *V : Out.OriginValues) {
      if (V == DefOrigin) {
        Shared = true;
        break;
      }
    }
    if (!Shared)
      addValueUnique(Out.DefOriginValues, DefOrigin);
  }
  Out.DefOriginValue = DefOrigin;
  Out.DefOriginMSSAPhiId = DefOriginMSSAPhiId;
  if (HasDefOriginSteps) {
    Out.DefOriginSteps.assign(DefOriginSteps.begin(), DefOriginSteps.end());
    std::reverse(Out.DefOriginSteps.begin(), Out.DefOriginSteps.end());
  }

  if (StageRecords) {
    // 兼容旧接口：保留后向 steps 作为单一路径输出。
    StepsList BackSteps;
    if (HasDefOriginSteps) {
      llvm::SmallVector<PtrStageStep, 8> StageSteps;
      StageSteps.assign(DefOriginSteps.begin(), DefOriginSteps.end());
      std::reverse(StageSteps.begin(), StageSteps.end());
      addStepsUnique(BackSteps, StageSteps, {});
    }
    buildStageRecordsFromStepsList(Out, BackSteps, *StageRecords, Stats,
                                   AnchorInst, Func);
  }

  return Out;
}

static const Instruction *findFirstRetAfterAnchor(const Instruction *AnchorInst) {
  if (!AnchorInst)
    return nullptr;
  const BasicBlock *BB = AnchorInst->getParent();
  if (!BB)
    return nullptr;
  bool SeenAnchor = false;
  for (const Instruction &I : *BB) {
    if (&I == AnchorInst) {
      SeenAnchor = true;
      continue;
    }
    if (!SeenAnchor)
      continue;
    if (isa<ReturnInst>(I))
      return &I;
  }
  return nullptr;
}

static bool tryCecrPriorityRetKill(const Instruction *AnchorInst,
                                   const BackwardSourceInfo &SourceInfo,
                                   const Instruction *&KillInstOut) {
  KillInstOut = nullptr;
  if (!AnchorInst)
    return false;
  if (!SourceInfo.FormalParams.empty() || SourceInfo.HasGlobalOrigin)
    return false;
  static constexpr unsigned kRetKillWindowDepth = 5;
  if (!allForwardPathsRetSafeWithinDepth(AnchorInst, kRetKillWindowDepth))
    return false;
  if (const Instruction *RI = findFirstRetAfterAnchor(AnchorInst)) {
    KillInstOut = RI;
    return true;
  }
  KillInstOut = AnchorInst;
  return true;
}

struct CECRVirtualFreeAtom {
  llvm::SmallVector<PtrStageStep, 8> Steps;
  uint8_t FreeMask = 0;
  unsigned AnchorFreeCnt = 0;
};

struct CECRVirtualFreeCtx {
  const CallBase *CallSite = nullptr;
  llvm::SmallVector<CECRVirtualFreeAtom, 8> IncomingUnkilledSet;
};

static size_t hashCECRVirtualFreeSet(const CECRVirtualFreeCtx *VirtualCtx) {
  if (!VirtualCtx)
    return 0;
  size_t H = 0;
  for (const CECRVirtualFreeAtom &A : VirtualCtx->IncomingUnkilledSet) {
    H = hash_combine(H, hashSteps(A.Steps),
                     static_cast<unsigned>(A.FreeMask), A.AnchorFreeCnt);
  }
  return H;
}

static size_t buildCECRVerdictCacheKey(const Function *Func,
                                       const Instruction *AnchorInst,
                                       const Value *PtrVal,
                                       const CECRVirtualFreeCtx *VirtualCtx,
                                       unsigned CECRDepth) {
  const Value *Slot = stripSlotCasts(PtrVal);
  const CallBase *CS = VirtualCtx ? VirtualCtx->CallSite : nullptr;
  const size_t SetH = hashCECRVirtualFreeSet(VirtualCtx);
  return hash_combine(Func, AnchorInst, Slot, CS, SetH, CECRDepth);
}

static bool tryCecrPriorityStoreKill(
    const Instruction *AnchorInst, const Function *Func,
    const BackwardSourceInfo &SourceInfo, const Value *DanglingV,
    const CECRVirtualFreeCtx *VirtualCtx,
    const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap,
    SVF::PAG *Pag, const Instruction *&KillInstOut) {
  KillInstOut = nullptr;
  if (!AnchorInst || !Func || !DanglingV || !InstMap || !Pag)
    return false;
  if (!SourceInfo.DefOriginValue)
    return false;

  llvm::SmallVector<PtrStageStep, 16> FreedMergedSteps;
  FreedMergedSteps.append(SourceInfo.DefOriginSteps.begin(),
                          SourceInfo.DefOriginSteps.end());
  if (VirtualCtx && VirtualCtx->IncomingUnkilledSet.size() == 1) {
    llvm::SmallVector<PtrStageStep, 8> CETrimmed = trimFirstLoadForCrce(
        VirtualCtx->IncomingUnkilledSet.front().Steps);
    FreedMergedSteps.append(CETrimmed.begin(), CETrimmed.end());
  }

  DenseSet<const StoreInst *> DirectDefEdgeStores;
  if (SourceInfo.FormalParams.empty() && !SourceInfo.HasGlobalOrigin) {
    const auto *DefInst = dyn_cast<Instruction>(SourceInfo.DefOriginValue);
    const SVF::SVFGNode *DefNode = nullptr;
    if (DefInst) {
      auto ItN = InstMap->find(DefInst);
      if (ItN != InstMap->end())
        DefNode = ItN->second;
    }
    if (DefNode) {
      for (auto ItE = DefNode->OutEdgeBegin(), EndE = DefNode->OutEdgeEnd();
           ItE != EndE; ++ItE) {
        const SVF::SVFGEdge *E = *ItE;
        if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge()))
          continue;
        const SVF::SVFGNode *Dst = E->getDstNode();
        const Instruction *DI = getNodeInst(Dst);
        while (DI && isa<CastInst>(DI)) {
          const SVF::SVFGNode *Next = nullptr;
          unsigned Cnt = 0;
          for (auto OE = Dst->OutEdgeBegin(), OEnd = Dst->OutEdgeEnd();
               OE != OEnd; ++OE) {
            const SVF::SVFGEdge *CE = *OE;
            if (!CE || !(CE->isIntraVFGEdge() || CE->isIndirectVFGEdge()))
              continue;
            Next = CE->getDstNode();
            ++Cnt;
            if (Cnt > 1)
              break;
          }
          if (Cnt != 1 || !Next)
            break;
          Dst = Next;
          DI = getNodeInst(Dst);
        }
        if (const auto *SI = dyn_cast_or_null<StoreInst>(DI))
          DirectDefEdgeStores.insert(SI);
      }
    }
  }

  static constexpr unsigned kStoreKillWindowDepth = 5;
  DenseMap<const BasicBlock *, unsigned> WindowDepth;
  collectForwardBBMinDepth(AnchorInst, kStoreKillWindowDepth, WindowDepth);

  auto isStoreInWindow = [&](const StoreInst *SI) {
    return SI && isInstInRetWindow(AnchorInst, SI, kStoreKillWindowDepth,
                                   WindowDepth);
  };

  for (const BasicBlock &BB : *Func) {
    if (WindowDepth.find(&BB) == WindowDepth.end())
      continue;
    bool SeenAnchor = (&BB != AnchorInst->getParent());
    for (const Instruction &I : BB) {
      if (!SeenAnchor) {
        if (&I == AnchorInst)
          SeenAnchor = true;
        continue;
      }
      const auto *SI = dyn_cast<StoreInst>(&I);
      if (!SI)
        continue;
      if (!isStoreInWindow(SI))
        continue;

      const bool DirectDefEdgeHit = DirectDefEdgeStores.count(SI) != 0;
      FormalOutBackwardMatch BM;
      if (!DirectDefEdgeHit) {
        auto ItNode = InstMap->find(SI);
        if (ItNode == InstMap->end())
          continue;
        BM = collectBackwardMatchToDefOriginFromNode(
            ItNode->second, Func, SourceInfo.DefOriginValue,
            SourceInfo.DefOriginMSSAPhiId, 32,
            /*RequireSawStepForOriginMatch=*/false);
        if (!BM.Related)
          continue;
      }

      llvm::SmallVector<PtrStageStep, 8> StoreSteps;
      StoreSteps.append(BM.BackwardSteps.rbegin(), BM.BackwardSteps.rend());

      const bool ValueHit = isKillStoreByValue(SI, DanglingV, Pag);
      llvm::SmallVector<PtrStageStep, 8> StoreStepsNoCast;
      for (const PtrStageStep &S : StoreSteps) {
        if (S.Kind == PtrStageStepKind::Cast)
          continue;
        StoreStepsNoCast.push_back(S);
      }
      bool StepsHit = false;
      if (FreedMergedSteps.empty())
        StepsHit = true;
      else
        StepsHit =
            stepsPrefixMatchBeforeLast(StoreStepsNoCast, FreedMergedSteps) ||
            stepsStrictParentPrefix(StoreStepsNoCast, FreedMergedSteps);
      const bool KillHit = ValueHit && (StepsHit || DirectDefEdgeHit);
      errs() << "[DPPRule15] cecr.prio-kill.store.check"
             << " func="
             << (Func ? Func->getName() : StringRef("<null>"))
             << " anchor=";
      if (AnchorInst)
        errs() << *AnchorInst;
      else
        errs() << "<null>";
      errs() << " store=" << *SI
             << " related=" << (BM.Related ? 1 : 0)
             << " hit_store=" << (BM.HitStore ? 1 : 0)
             << " hit_mssaphi=" << (BM.HitMSSAPhi ? 1 : 0)
             << " direct_defedge=" << (DirectDefEdgeHit ? 1 : 0)
             << " value_hit=" << (ValueHit ? 1 : 0)
             << " steps_hit=" << (StepsHit ? 1 : 0)
             << " kill_hit=" << (KillHit ? 1 : 0) << "\n";
      if (!KillHit)
        continue;

      if (isInstructionForwardReachableInFunction(SI, AnchorInst))
        continue;

      KillInstOut = SI;
      return true;
    }
  }
  return false;
}

// === 跨过程别名值流（以 free 为中心）的辅助结构与工具 ===
static constexpr SVF::NodeID kInvalidSVFGNodeId =
    std::numeric_limits<SVF::NodeID>::max();

struct AliasActualInCtx {
  // 按约束仅保存节点 ID，不缓存 SVFGNode*。
  SVF::NodeID ActualInId = kInvalidSVFGNodeId;
  const CallBase *Call = nullptr;
  const Function *Func = nullptr;
  unsigned Depth = 0;
};

enum class AliasOriginKind {
  Store,
  MSSAPhiWithStores
};

struct AliasOrigin {
  // 当前值流对应的唯一 origin（store 或 mssaphi）。
  SVF::NodeID OriginNodeId = kInvalidSVFGNodeId;
  AliasOriginKind Kind = AliasOriginKind::Store;
  int MSSAPhiId = -1;
  // 若 origin 是 mssaphi，则保存其关联的 store 入边节点 ID 集合。
  llvm::SmallVector<SVF::NodeID, 8> RelatedStoreNodeIds;
};

struct AliasXProcCallChain {
  // 中文注释：仅保存“可输出调用链”所需信息，不保存 SVFG 节点对象。
  llvm::SmallVector<const Function *, 8> FuncPath;
  llvm::SmallVector<const CallBase *, 8> Calls;
  // 中文注释：按“单条链路”独立保存 in/out 节点 ID，避免所有 use.path 共用一份 inout。
  llvm::SmallVector<SVF::NodeID, 8> FormalOutNodeIds;
  llvm::SmallVector<SVF::NodeID, 8> ActualOutNodeIds;
  llvm::SmallVector<SVF::NodeID, 8> ActualInNodeIds;
  llvm::SmallVector<SVF::NodeID, 8> MSSAPhiNodeIds;
};

struct AliasXProcRiskVerdict {
  bool Triggered = false;
  bool HasSplitValStore = false;
  bool HasReachableActualOut = false;
  const Instruction *EvidenceInst = nullptr;
  llvm::SmallVector<const Function *, 8> TraceFuncs;
  llvm::SmallVector<const CallBase *, 8> TraceCalls;
  // 关键 in/out 节点 ID 汇总：仅保存 ID，结果层可据此回查图。
  llvm::SmallVector<SVF::NodeID, 8> FormalInNodeIds;
  llvm::SmallVector<SVF::NodeID, 8> ActualInNodeIds;
  llvm::SmallVector<SVF::NodeID, 8> FormalOutNodeIds;
  llvm::SmallVector<SVF::NodeID, 8> ActualOutNodeIds;
  llvm::SmallVector<SVF::NodeID, 8> MSSAPhiNodeIds;
  llvm::SmallVector<SVF::NodeID, 8> OriginStoreNodeIds;
  // 中文注释：记录“从 formalout/actualout 前向可达的调用链”，用于最终 use.path 输出。
  llvm::SmallVector<AliasXProcCallChain, 8> ReachableCallChains;
};

static void appendFuncUnique(llvm::SmallVectorImpl<const Function *> &Out,
                             const Function *F) {
  if (!F)
    return;
  for (const Function *EF : Out) {
    if (EF == F)
      return;
  }
  Out.push_back(F);
}

static void appendCallUnique(llvm::SmallVectorImpl<const CallBase *> &Out,
                             const CallBase *CB) {
  if (!CB)
    return;
  for (const CallBase *EC : Out) {
    if (EC == CB)
      return;
  }
  Out.push_back(CB);
}

static const Function *resolveDirectCalleeFromCallsite(const CallBase *CB) {
  if (!CB)
    return nullptr;
  if (const Function *CF = CB->getCalledFunction())
    return CF;
  const Value *CV = CB->getCalledOperand();
  if (!CV)
    return nullptr;
  CV = CV->stripPointerCasts();
  return dyn_cast<Function>(CV);
}

// 中文注释：统一归一化 callsite 顺序，目标序为“最外层 -> 最内层”。
// 若输入顺序不确定（例如值流遍历逆序），通过相邻 caller/callee 连通性评分
// 选择正序或反序；评分打平时用 sink 所在函数做尾部贴合决策。
static llvm::SmallVector<const CallBase *, 16>
normalizeTraceCallsiteOrder(ArrayRef<const CallBase *> InCalls,
                            const Instruction *SinkInst) {
  llvm::SmallVector<const CallBase *, 16> Seq;
  Seq.reserve(InCalls.size());
  for (const CallBase *CB : InCalls) {
    if (CB)
      Seq.push_back(CB);
  }
  if (Seq.size() <= 1)
    return Seq;

  auto scoreAdjConnectivity = [&](ArrayRef<const CallBase *> S) -> int {
    int Score = 0;
    for (size_t I = 0; I + 1 < S.size(); ++I) {
      const CallBase *Cur = S[I];
      const CallBase *Next = S[I + 1];
      const Function *CurCallee = resolveDirectCalleeFromCallsite(Cur);
      const Function *NextCaller = Next ? Next->getFunction() : nullptr;
      if (CurCallee && NextCaller && CurCallee == NextCaller)
        ++Score;
    }
    return Score;
  };

  llvm::SmallVector<const CallBase *, 16> Rev(Seq.rbegin(), Seq.rend());
  const int ForwardScore = scoreAdjConnectivity(Seq);
  const int ReverseScore = scoreAdjConnectivity(Rev);
  if (ReverseScore > ForwardScore)
    return Rev;

  if (ReverseScore == ForwardScore && SinkInst) {
    const Function *SinkF = SinkInst->getFunction();
    const Function *ForwardTail =
        resolveDirectCalleeFromCallsite(Seq.empty() ? nullptr : Seq.back());
    const Function *ReverseTail =
        resolveDirectCalleeFromCallsite(Rev.empty() ? nullptr : Rev.back());
    const bool ForwardHit = (SinkF && ForwardTail == SinkF);
    const bool ReverseHit = (SinkF && ReverseTail == SinkF);
    if (ReverseHit && !ForwardHit)
      return Rev;
  }
  return Seq;
}

// 统一追加并去重 NodeID，满足“只保存节点 ID”约束。
static void appendNodeIdUnique(llvm::SmallVectorImpl<SVF::NodeID> &Out,
                               SVF::NodeID Id) {
  if (Id == kInvalidSVFGNodeId)
    return;
  for (SVF::NodeID E : Out) {
    if (E == Id)
      return;
  }
  Out.push_back(Id);
}

static bool hasValStoreStep(ArrayRef<PtrStageStep> Steps) {
  for (const PtrStageStep &S : Steps) {
    if (S.Kind == PtrStageStepKind::ValStore)
      return true;
  }
  return false;
}

static bool sameAliasXProcCallChain(const AliasXProcCallChain &A,
                                    const AliasXProcCallChain &B) {
  auto sameNodeList = [](ArrayRef<SVF::NodeID> LA, ArrayRef<SVF::NodeID> LB) {
    if (LA.size() != LB.size())
      return false;
    for (size_t I = 0; I < LA.size(); ++I) {
      if (LA[I] != LB[I])
        return false;
    }
    return true;
  };
  if (A.FuncPath.size() != B.FuncPath.size())
    return false;
  // 中文注释：链路去重以“可打印路径 + 路径内 in/out 节点”为准，不依赖 CallBase* 地址。
  for (size_t I = 0; I < A.FuncPath.size(); ++I) {
    if (A.FuncPath[I] != B.FuncPath[I])
      return false;
  }
  if (!sameNodeList(A.FormalOutNodeIds, B.FormalOutNodeIds))
    return false;
  if (!sameNodeList(A.ActualOutNodeIds, B.ActualOutNodeIds))
    return false;
  if (!sameNodeList(A.ActualInNodeIds, B.ActualInNodeIds))
    return false;
  if (!sameNodeList(A.MSSAPhiNodeIds, B.MSSAPhiNodeIds))
    return false;
  return true;
}

static void appendAliasXProcCallChainUnique(
    llvm::SmallVectorImpl<AliasXProcCallChain> &Out,
    const AliasXProcCallChain &Chain) {
  if (Chain.FuncPath.empty() && Chain.Calls.empty())
    return;
  for (const AliasXProcCallChain &E : Out) {
    if (sameAliasXProcCallChain(E, Chain))
      return;
  }
  Out.push_back(Chain);
}

// 合并风险裁决：仅在子裁决触发时，把分支级信息并入总裁决。
static void mergeAliasXProcRiskVerdict(const AliasXProcRiskVerdict &From,
                                       AliasXProcRiskVerdict &To) {
  if (!From.Triggered)
    return;
  To.Triggered = true;
  To.HasSplitValStore |= From.HasSplitValStore;
  To.HasReachableActualOut |= From.HasReachableActualOut;
  if (!To.EvidenceInst)
    To.EvidenceInst = From.EvidenceInst;
  for (const Function *F : From.TraceFuncs)
    appendFuncUnique(To.TraceFuncs, F);
  for (const CallBase *CB : From.TraceCalls)
    appendCallUnique(To.TraceCalls, CB);
  for (SVF::NodeID Id : From.FormalInNodeIds)
    appendNodeIdUnique(To.FormalInNodeIds, Id);
  for (SVF::NodeID Id : From.ActualInNodeIds)
    appendNodeIdUnique(To.ActualInNodeIds, Id);
  for (SVF::NodeID Id : From.FormalOutNodeIds)
    appendNodeIdUnique(To.FormalOutNodeIds, Id);
  for (SVF::NodeID Id : From.ActualOutNodeIds)
    appendNodeIdUnique(To.ActualOutNodeIds, Id);
  for (SVF::NodeID Id : From.MSSAPhiNodeIds)
    appendNodeIdUnique(To.MSSAPhiNodeIds, Id);
  for (SVF::NodeID Id : From.OriginStoreNodeIds)
    appendNodeIdUnique(To.OriginStoreNodeIds, Id);
  for (const AliasXProcCallChain &C : From.ReachableCallChains)
    appendAliasXProcCallChainUnique(To.ReachableCallChains, C);
}

// 判断节点是否属于“跨过程值流核心节点”（允许经过 mssaphi）。
static bool isAliasXProcCoreNode(const SVF::SVFGNode *N) {
  return N && (isa<SVF::FormalINSVFGNode>(N) || isa<SVF::ActualINSVFGNode>(N) ||
               isa<SVF::FormalOUTSVFGNode>(N) ||
               isa<SVF::ActualOUTSVFGNode>(N) ||
               isa<SVF::IntraMSSAPHISVFGNode>(N) ||
               isa<SVF::InterMSSAPHISVFGNode>(N));
}

// free 附近的桥接节点：仅用于从 actualparm 回溯到 formalin 的入口。
static bool isAliasBridgeStmtNode(const SVF::SVFGNode *N) {
  const auto *Stmt = dyn_cast_or_null<SVF::StmtSVFGNode>(N);
  if (!Stmt)
    return false;
  const Instruction *I = Stmt->getInst();
  return isa_and_nonnull<LoadInst>(I) || isa_and_nonnull<StoreInst>(I) ||
         isa_and_nonnull<CastInst>(I) || isa_and_nonnull<GetElementPtrInst>(I);
}

// 从 formalin 入边回溯 actualin，收集跨上下文 actualin 与 actualout 种子。
static void collectActualInAndActualOutFromFormalIn(
    SVF::NodeID FormalInId, SVF::SVFG *Svfg,
    llvm::SmallVectorImpl<AliasActualInCtx> &OutCtx,
    llvm::SmallVectorImpl<SVF::NodeID> &OutActualOutSeeds) {
  if (!Svfg || FormalInId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(FormalInId))
    return;

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 24;
  llvm::SmallVector<WorkItem, 64> WL;
  DenseSet<SVF::NodeID> Visited;
  DenseSet<SVF::NodeID> SeedDedup;
  WL.push_back({FormalInId, 0});
  Visited.insert(FormalInId);

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    if (const auto *AI = dyn_cast<SVF::ActualINSVFGNode>(Cur)) {
      const Instruction *CallI = getCallInstFromCallSite(AI->getCallSite());
      const auto *CB = dyn_cast_or_null<CallBase>(CallI);
      AliasActualInCtx C;
      C.ActualInId = It.NodeId;
      C.Call = CB;
      C.Func = CallI ? CallI->getFunction() : nullptr;
      C.Depth = It.Depth;
      bool Seen = false;
      for (const AliasActualInCtx &EC : OutCtx) {
        if (EC.ActualInId == C.ActualInId && EC.Call == C.Call) {
          Seen = true;
          break;
        }
      }
      if (!Seen)
        OutCtx.push_back(C);
    }

    if (isa<SVF::ActualOUTSVFGNode>(Cur)) {
      if (SeedDedup.insert(It.NodeId).second)
        OutActualOutSeeds.push_back(It.NodeId);
    } else if (const auto *IP = dyn_cast<SVF::InterMSSAPHISVFGNode>(Cur)) {
      if (IP->isActualOUTPHI() && SeedDedup.insert(It.NodeId).second)
        OutActualOutSeeds.push_back(It.NodeId);
    }

    for (auto IE = Cur->InEdgeBegin(), IEnd = Cur->InEdgeEnd(); IE != IEnd;
         ++IE) {
      const SVF::SVFGEdge *E = *IE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Src = E->getSrcNode();
      // 中文注释：formalin 回溯保持严格语义，只允许跨过程核心节点与 mssaphi。
      if (!Src || !isAliasXProcCoreNode(Src))
        continue;
      SVF::NodeID Sid = Src->getId();
      if (!Visited.insert(Sid).second)
        continue;
      WL.push_back({Sid, It.Depth + 1});
    }
  }
}

// 从 mssaphi 反向仅穿过 mssaphi，收集其关联的 store 源点。
static void collectStoresBehindMSSAPhi(
    SVF::NodeID PhiId, SVF::SVFG *Svfg,
    llvm::SmallVectorImpl<SVF::NodeID> &OutStoreNodeIds) {
  OutStoreNodeIds.clear();
  if (!Svfg || PhiId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(PhiId))
    return;

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 16;
  llvm::SmallVector<WorkItem, 32> WL;
  DenseSet<SVF::NodeID> Visited;
  DenseSet<SVF::NodeID> StoreDedup;
  WL.push_back({PhiId, 0});
  Visited.insert(PhiId);

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    for (auto IE = Cur->InEdgeBegin(), IEnd = Cur->InEdgeEnd(); IE != IEnd;
         ++IE) {
      const SVF::SVFGEdge *E = *IE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Src = E->getSrcNode();
      if (!Src)
        continue;
      if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Src)) {
        if (isa<StoreInst>(Stmt->getInst())) {
          const SVF::NodeID Sid = Src->getId();
          if (StoreDedup.insert(Sid).second)
            OutStoreNodeIds.push_back(Sid);
          continue;
        }
      }
      if (!(isa<SVF::IntraMSSAPHISVFGNode>(Src) ||
            isa<SVF::InterMSSAPHISVFGNode>(Src)))
        continue;
      const SVF::NodeID Sid = Src->getId();
      if (!Visited.insert(Sid).second)
        continue;
      WL.push_back({Sid, It.Depth + 1});
    }
  }

  // 中文注释：稳定选择策略——优先把“第一个 valop 非 null 的 store”放到首位。
  // 其余 store 维持原先遍历顺序，保证结果可复现。
  if (!Svfg || OutStoreNodeIds.size() < 2)
    return;
  auto isNullValStore = [&](SVF::NodeID Sid) -> bool {
    if (Sid == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(Sid))
      return false;
    const SVF::SVFGNode *SN = Svfg->getSVFGNode(Sid);
    const auto *Stmt = dyn_cast_or_null<SVF::StmtSVFGNode>(SN);
    const auto *SI = dyn_cast_or_null<StoreInst>(Stmt ? Stmt->getInst() : nullptr);
    if (!SI)
      return false;
    const Value *SV = stripSlotCasts(SI->getValueOperand());
    if (!SV)
      SV = SI->getValueOperand();
    const auto *C = dyn_cast_or_null<Constant>(SV);
    return C && C->isNullValue();
  };

  size_t PreferredIdx = 0;
  bool FoundPreferred = false;
  for (size_t I = 0; I < OutStoreNodeIds.size(); ++I) {
    if (!isNullValStore(OutStoreNodeIds[I])) {
      PreferredIdx = I;
      FoundPreferred = true;
      break;
    }
  }
  if (FoundPreferred && PreferredIdx > 0) {
    const SVF::NodeID PreferredId = OutStoreNodeIds[PreferredIdx];
    OutStoreNodeIds.erase(OutStoreNodeIds.begin() + PreferredIdx);
    OutStoreNodeIds.insert(OutStoreNodeIds.begin(), PreferredId);
  }
}

static void appendAliasOriginUnique(llvm::SmallVectorImpl<AliasOrigin> &Out,
                                    const AliasOrigin &In) {
  for (const AliasOrigin &E : Out) {
    if (E.Kind != In.Kind)
      continue;
    if (E.OriginNodeId != In.OriginNodeId)
      continue;
    if (E.MSSAPhiId != In.MSSAPhiId)
      continue;
    if (E.RelatedStoreNodeIds.size() != In.RelatedStoreNodeIds.size())
      continue;
    bool SameStores = true;
    for (size_t I = 0; I < E.RelatedStoreNodeIds.size(); ++I) {
      if (E.RelatedStoreNodeIds[I] != In.RelatedStoreNodeIds[I]) {
        SameStores = false;
        break;
      }
    }
    if (SameStores)
      return;
  }
  Out.push_back(In);
}

// 中文注释：从当前锚点的 DefOrigin 信息构造 R3/R4 专用 origin 列表。
// 约束：R3/R4 仅使用 DefOrigin 入口，不混入 R1 的 actualout-seed 路径。
static void collectAliasOriginsFromDefOriginInfo(
    const BackwardSourceInfo &SourceInfo,
    const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap,
    SVF::SVFG *Svfg, llvm::SmallVectorImpl<AliasOrigin> &OutOrigins) {
  OutOrigins.clear();
  if (!InstMap || !Svfg)
    return;

  auto buildStoreOriginFromValue = [&](const Value *V,
                                       AliasOrigin &OutOrigin) -> bool {
    OutOrigin = AliasOrigin{};
    const auto *I = dyn_cast_or_null<Instruction>(simplifyOriginValue(V));
    if (!I)
      return false;
    const auto It = InstMap->find(I);
    if (It == InstMap->end() || !It->second)
      return false;
    const SVF::NodeID Nid = It->second->getId();
    if (Nid == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(Nid))
      return false;
    OutOrigin.OriginNodeId = Nid;
    OutOrigin.Kind = AliasOriginKind::Store;
    return true;
  };

  if (SourceInfo.DefOriginMSSAPhiId >= 0) {
    const SVF::NodeID PhiId = static_cast<SVF::NodeID>(SourceInfo.DefOriginMSSAPhiId);
    if (Svfg->hasSVFGNode(PhiId)) {
      AliasOrigin PhiOrigin;
      PhiOrigin.OriginNodeId = PhiId;
      PhiOrigin.Kind = AliasOriginKind::MSSAPhiWithStores;
      PhiOrigin.MSSAPhiId = SourceInfo.DefOriginMSSAPhiId;
      collectStoresBehindMSSAPhi(PhiId, Svfg, PhiOrigin.RelatedStoreNodeIds);
      if (!PhiOrigin.RelatedStoreNodeIds.empty())
        appendAliasOriginUnique(OutOrigins, PhiOrigin);
    }
  }

  if (SourceInfo.DefOriginValue) {
    AliasOrigin StoreOrigin;
    if (buildStoreOriginFromValue(SourceInfo.DefOriginValue, StoreOrigin))
      appendAliasOriginUnique(OutOrigins, StoreOrigin);
  }
  for (const Value *V : SourceInfo.DefOriginValues) {
    AliasOrigin StoreOrigin;
    if (buildStoreOriginFromValue(V, StoreOrigin))
      appendAliasOriginUnique(OutOrigins, StoreOrigin);
  }
}

// 从单个 actualout 种子继续后向：先经过 formalout，再定位“当前值流唯一 origin”。
static bool collectSingleAliasOriginFromActualOutSeed(
    SVF::NodeID SeedId, SVF::SVFG *Svfg, AliasOrigin &OutOrigin,
    llvm::SmallVectorImpl<SVF::NodeID> *OutFormalOutNodeIds = nullptr,
    llvm::SmallVectorImpl<SVF::NodeID> *OutMSSAPhiNodeIds = nullptr) {
  OutOrigin = AliasOrigin{};
  if (!Svfg || SeedId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(SeedId))
    return false;

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    bool SawFormalOut = false;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 32;
  llvm::SmallVector<WorkItem, 64> WL;
  DenseSet<size_t> Visited;
  WL.push_back({SeedId, false, 0});
  Visited.insert(hash_combine(SeedId, false));

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    if (isa<SVF::FormalOUTSVFGNode>(Cur) && OutFormalOutNodeIds)
      appendNodeIdUnique(*OutFormalOutNodeIds, It.NodeId);
    if ((isa<SVF::IntraMSSAPHISVFGNode>(Cur) ||
         isa<SVF::InterMSSAPHISVFGNode>(Cur)) &&
        OutMSSAPhiNodeIds)
      appendNodeIdUnique(*OutMSSAPhiNodeIds, It.NodeId);

    const bool SawFormalOut = It.SawFormalOut || isa<SVF::FormalOUTSVFGNode>(Cur);
    if (SawFormalOut) {
      if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Cur)) {
        if (isa<StoreInst>(Stmt->getInst())) {
          OutOrigin.OriginNodeId = It.NodeId;
          OutOrigin.Kind = AliasOriginKind::Store;
          return true;
        }
      }
      if (isa<SVF::IntraMSSAPHISVFGNode>(Cur) ||
          isa<SVF::InterMSSAPHISVFGNode>(Cur)) {
        llvm::SmallVector<SVF::NodeID, 8> Stores;
        collectStoresBehindMSSAPhi(It.NodeId, Svfg, Stores);
        if (!Stores.empty()) {
          OutOrigin.OriginNodeId = It.NodeId;
          OutOrigin.Kind = AliasOriginKind::MSSAPhiWithStores;
          OutOrigin.MSSAPhiId = static_cast<int>(It.NodeId);
          OutOrigin.RelatedStoreNodeIds.append(Stores.begin(), Stores.end());
          return true;
        }
      }
    }

    for (auto IE = Cur->InEdgeBegin(), IEnd = Cur->InEdgeEnd(); IE != IEnd;
         ++IE) {
      const SVF::SVFGEdge *E = *IE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Src = E->getSrcNode();
      if (!Src)
        continue;
      if (!(isAliasXProcCoreNode(Src) || isAliasBridgeStmtNode(Src)))
        continue;
      const SVF::NodeID Sid = Src->getId();
      const size_t K = hash_combine(Sid, SawFormalOut);
      if (!Visited.insert(K).second)
        continue;
      WL.push_back({Sid, SawFormalOut, It.Depth + 1});
    }
  }
  return false;
}

static const StoreInst *getStoreInstFromSVFGNode(const SVF::SVFGNode *N) {
  const auto *Stmt = dyn_cast_or_null<SVF::StmtSVFGNode>(N);
  return Stmt ? dyn_cast_or_null<StoreInst>(Stmt->getInst()) : nullptr;
}

static bool isStoreValOpNullLike(const StoreInst *SI) {
  if (!SI)
    return false;
  const Value *SV = stripSlotCasts(SI->getValueOperand());
  if (!SV)
    SV = SI->getValueOperand();
  const auto *C = dyn_cast_or_null<Constant>(SV);
  return C && C->isNullValue();
}

// 中文注释：近似“formalparm 入边”判定：
// 对 store 的 value-op 对应入边锚点，若 load 锚点存在 formalin 入边，则判为 formal-like。
static bool hasFormalLikeIncomingForStoreValOp(const SVF::SVFGNode *StoreNode) {
  const auto *SI = getStoreInstFromSVFGNode(StoreNode);
  if (!SI)
    return false;
  const Value *ValOp = stripSlotCasts(SI->getValueOperand());
  if (!ValOp)
    ValOp = SI->getValueOperand();
  if (!ValOp)
    return false;

  auto hasIncomingFormalinEdgeLocal = [](const SVF::SVFGNode *N) -> bool {
    if (!N)
      return false;
    for (auto IE = N->InEdgeBegin(), IEnd = N->InEdgeEnd(); IE != IEnd; ++IE) {
      const SVF::SVFGEdge *E = *IE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      if (isa_and_nonnull<SVF::FormalINSVFGNode>(E->getSrcNode()))
        return true;
    }
    return false;
  };

  for (auto IE = StoreNode->InEdgeBegin(), IEnd = StoreNode->InEdgeEnd();
       IE != IEnd; ++IE) {
    const SVF::SVFGEdge *E = *IE;
    if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                E->isCallVFGEdge() || E->isRetVFGEdge()))
      continue;
    const SVF::SVFGNode *Src = E->getSrcNode();
    if (!Src)
      continue;
    if (!svfgNodeMatchesValue(Src, ValOp))
      continue;
    if (isa<SVF::FormalParmVFGNode>(Src) || isa<SVF::FormalINSVFGNode>(Src))
      return true;
    const auto *SStmt = dyn_cast_or_null<SVF::StmtSVFGNode>(Src);
    const Instruction *SIrc = SStmt ? SStmt->getInst() : nullptr;
    if (isa_and_nonnull<LoadInst>(SIrc) && hasIncomingFormalinEdgeLocal(Src))
      return true;
  }
  return false;
}

static bool choosePreferredStoreFromList(
    ArrayRef<SVF::NodeID> StoreIds, SVF::SVFG *Svfg,
    SVF::NodeID &OutPickedStoreId) {
  OutPickedStoreId = kInvalidSVFGNodeId;
  if (!Svfg || StoreIds.empty())
    return false;

  unsigned BestScore = 0;
  bool Have = false;
  for (SVF::NodeID Sid : StoreIds) {
    if (Sid == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(Sid))
      continue;
    const SVF::SVFGNode *SN = Svfg->getSVFGNode(Sid);
    const StoreInst *SI = getStoreInstFromSVFGNode(SN);
    if (!SI)
      continue;
    const bool FormalLike = hasFormalLikeIncomingForStoreValOp(SN);
    const bool NonNullValOp = !isStoreValOpNullLike(SI);
    // 中文注释：优先级：
    // 1) formal-like；2) 非 null valop；3) 保持首次出现稳定性。
    const unsigned Score =
        (FormalLike ? 2u : 0u) + (NonNullValOp ? 1u : 0u);
    if (!Have || Score > BestScore) {
      Have = true;
      BestScore = Score;
      OutPickedStoreId = Sid;
    }
  }
  return Have;
}

// 中文注释：当没有 actualout seed 时，从 actualin 直接后向找 origin（store/mssaphi+stores）。
// 该路径用于“后向链存在，但未形成 out 节点”的场景，避免 aliasxproc 早停。
static bool collectSingleAliasOriginFromActualInSeed(
    SVF::NodeID SeedActualInId, SVF::SVFG *Svfg, AliasOrigin &OutOrigin,
    llvm::SmallVectorImpl<SVF::NodeID> *OutMSSAPhiNodeIds = nullptr) {
  OutOrigin = AliasOrigin{};
  if (!Svfg || SeedActualInId == kInvalidSVFGNodeId ||
      !Svfg->hasSVFGNode(SeedActualInId))
    return false;

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
    const Value *TailVal = nullptr;
  };
  static constexpr unsigned kMaxDepth = 32;
  llvm::SmallVector<WorkItem, 64> WL;
  DenseSet<size_t> Visited;
  WL.push_back({SeedActualInId, 0, nullptr});
  Visited.insert(hash_combine(SeedActualInId, static_cast<const void *>(nullptr)));

  bool HaveCandidate = false;
  bool CandidateIsMSSAPhi = false;
  bool CandidateFormalLike = false;
  bool CandidateNonNullValOp = false;
  AliasOrigin CandidateOrigin;
  SVF::NodeID CandidateStoreId = kInvalidSVFGNodeId;

  auto considerStoreCandidate = [&](SVF::NodeID StoreId, int MSSAPhiId,
                                    ArrayRef<SVF::NodeID> RelatedStores) {
    if (StoreId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(StoreId))
      return;
    const SVF::SVFGNode *SN = Svfg->getSVFGNode(StoreId);
    const StoreInst *SI = getStoreInstFromSVFGNode(SN);
    if (!SI)
      return;
    const bool FormalLike = hasFormalLikeIncomingForStoreValOp(SN);
    const bool NonNullValOp = !isStoreValOpNullLike(SI);
    const bool IsMSSA = MSSAPhiId >= 0;

    bool Better = false;
    if (!HaveCandidate)
      Better = true;
    else if (IsMSSA && !CandidateIsMSSAPhi)
      Better = true;
    else if (FormalLike && !CandidateFormalLike)
      Better = true;
    else if (FormalLike == CandidateFormalLike &&
             NonNullValOp && !CandidateNonNullValOp)
      Better = true;

    if (!Better)
      return;

    HaveCandidate = true;
    CandidateIsMSSAPhi = IsMSSA;
    CandidateFormalLike = FormalLike;
    CandidateNonNullValOp = NonNullValOp;
    CandidateStoreId = StoreId;
    CandidateOrigin = AliasOrigin{};
    if (IsMSSA) {
      CandidateOrigin.Kind = AliasOriginKind::MSSAPhiWithStores;
      CandidateOrigin.OriginNodeId = static_cast<SVF::NodeID>(MSSAPhiId);
      CandidateOrigin.MSSAPhiId = MSSAPhiId;
      CandidateOrigin.RelatedStoreNodeIds.append(RelatedStores.begin(),
                                                 RelatedStores.end());
      // 中文注释：把优先选出的 store 置于首位，便于后续统一读取。
      auto It =
          llvm::find(CandidateOrigin.RelatedStoreNodeIds, CandidateStoreId);
      if (It != CandidateOrigin.RelatedStoreNodeIds.end() &&
          It != CandidateOrigin.RelatedStoreNodeIds.begin()) {
        CandidateOrigin.RelatedStoreNodeIds.erase(It);
        CandidateOrigin.RelatedStoreNodeIds.insert(
            CandidateOrigin.RelatedStoreNodeIds.begin(), CandidateStoreId);
      }
    } else {
      CandidateOrigin.Kind = AliasOriginKind::Store;
      CandidateOrigin.OriginNodeId = StoreId;
      CandidateOrigin.MSSAPhiId = -1;
    }
  };

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    if (isa<SVF::IntraMSSAPHISVFGNode>(Cur) ||
        isa<SVF::InterMSSAPHISVFGNode>(Cur)) {
      if (OutMSSAPhiNodeIds)
        appendNodeIdUnique(*OutMSSAPhiNodeIds, It.NodeId);
      llvm::SmallVector<SVF::NodeID, 8> Stores;
      collectStoresBehindMSSAPhi(It.NodeId, Svfg, Stores);
      if (!Stores.empty()) {
        SVF::NodeID PickedStoreId = kInvalidSVFGNodeId;
        if (choosePreferredStoreFromList(Stores, Svfg, PickedStoreId))
          considerStoreCandidate(PickedStoreId, static_cast<int>(It.NodeId),
                                Stores);
        else
          considerStoreCandidate(Stores.front(), static_cast<int>(It.NodeId),
                                Stores);
        // 中文注释：mssaphi+store 组合下，继续沿选中 store 的 valop 入边后向。
        if (CandidateStoreId != kInvalidSVFGNodeId) {
          const size_t K = hash_combine(CandidateStoreId, It.Depth + 1,
                                        static_cast<const void *>(It.TailVal));
          if (Visited.insert(K).second)
            WL.push_back({CandidateStoreId, It.Depth + 1, It.TailVal});
        }
      }
      continue;
    }

    if (const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Cur)) {
      if (Stmt->getNodeKind() == SVF::VFGNode::Addr) {
        if (HaveCandidate) {
          OutOrigin = CandidateOrigin;
          return true;
        }
      }
      if (const auto *SI = dyn_cast_or_null<StoreInst>(Stmt->getInst())) {
        considerStoreCandidate(It.NodeId, -1, {});
        const Value *TailVal = It.TailVal ? It.TailVal : stripSlotCasts(SI->getValueOperand());
        if (!TailVal)
          TailVal = SI->getValueOperand();
        bool EnqueuedValLane = false;
        for (auto IE = Cur->InEdgeBegin(), IEnd = Cur->InEdgeEnd(); IE != IEnd;
             ++IE) {
          const SVF::SVFGEdge *E = *IE;
          if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                      E->isCallVFGEdge() || E->isRetVFGEdge()))
            continue;
          const SVF::SVFGNode *Src = E->getSrcNode();
          if (!Src)
            continue;
          if (TailVal && !svfgNodeMatchesValue(Src, TailVal))
            continue;
          const size_t K = hash_combine(Src->getId(), It.Depth + 1,
                                        static_cast<const void *>(TailVal));
          if (!Visited.insert(K).second)
            continue;
          WL.push_back({Src->getId(), It.Depth + 1, TailVal});
          EnqueuedValLane = true;
        }
        // 中文注释：优先按 valop 槽位后向；若无可走入边，再退回通用后向扩展。
        if (EnqueuedValLane)
          continue;
      }
    }

    for (auto IE = Cur->InEdgeBegin(), IEnd = Cur->InEdgeEnd(); IE != IEnd;
         ++IE) {
      const SVF::SVFGEdge *E = *IE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Src = E->getSrcNode();
      if (!Src)
        continue;
      if (!(isAliasXProcCoreNode(Src) || isAliasBridgeStmtNode(Src)))
        continue;
      const SVF::NodeID Sid = Src->getId();
      const size_t K =
          hash_combine(Sid, It.Depth + 1, static_cast<const void *>(It.TailVal));
      if (!Visited.insert(K).second)
        continue;
      WL.push_back({Sid, It.Depth + 1, It.TailVal});
    }
  }
  if (HaveCandidate) {
    OutOrigin = CandidateOrigin;
    return true;
  }
  return false;
}

struct AliasValStoreCandidate {
  SVF::NodeID StartStoreId = kInvalidSVFGNodeId;
  const Instruction *DefInst = nullptr;
  const Function *DefFunc = nullptr;
  bool HasValStore = false;
  const Instruction *FirstValStoreInst = nullptr;
  llvm::SmallVector<SVF::NodeID, 8> ValStoreNodeIds;
  llvm::SmallVector<const Instruction *, 8> ValStoreInsts;
  llvm::SmallVector<SVF::NodeID, 8> ActualOutSeeds;
};

struct AliasFrontierSemantics {
  bool HasUse = false;
  bool HasValStore = false;
  bool HasKillCandidate = false;
  bool HasDeallocCall = false;
  bool HasControlOnlyLoad = false;
  llvm::SmallVector<const Instruction *, 8> UseInsts;
  llvm::SmallVector<const Instruction *, 8> ValStoreInsts;
  llvm::SmallVector<const StoreInst *, 8> KillStores;
  llvm::SmallVector<const Instruction *, 8> DeallocInsts;
};

struct AliasMustKillResult {
  bool MustKill = false;
  bool HasUseBeforeKill = false;
  bool AnyPathNoKill = false;
  const Instruction *FirstKillInst = nullptr;
};

struct AliasMustKillAnchorPick {
  const Instruction *Inst = nullptr;
  const char *Kind = "none";
  const AliasActualInCtx *RefCtx = nullptr;
};

struct AliasActualInLayer {
  SVF::NodeID ActualOutId = kInvalidSVFGNodeId;
  SVF::NodeID ActualInId = kInvalidSVFGNodeId;
  SVF::NodeID FormalInId = kInvalidSVFGNodeId;
  const CallBase *Call = nullptr;
  const Function *Func = nullptr;
  unsigned BfsDepth = 0;
  int ChainIndex = -1;
};

static const Instruction *getStmtInstExact(const SVF::SVFGNode *N) {
  const auto *Stmt = dyn_cast_or_null<SVF::StmtSVFGNode>(N);
  return Stmt ? Stmt->getInst() : nullptr;
}

static const Value *stripPtrValueOrSelf(const Value *V) {
  const Value *S = stripSlotCasts(V);
  return S ? S : V;
}

// load 若仅参与比较/分支等控制用途，则不视为漏洞 use。
static bool isLoadControlOnlyAfterCast(const LoadInst *LI) {
  if (!LI)
    return false;
  llvm::SmallVector<const Value *, 16> WL;
  SmallPtrSet<const Value *, 16> Visited;
  WL.push_back(LI);
  Visited.insert(LI);
  bool SawTerminalUse = false;
  size_t Head = 0;
  while (Head < WL.size()) {
    const Value *Cur = WL[Head++];
    for (const User *U : Cur->users()) {
      const Value *UV = dyn_cast<Value>(U);
      if (!UV)
        return false;
      const Instruction *UI = dyn_cast<Instruction>(U);
      if (!UI)
        return false;
      if (isa<CastInst>(UI) || isa<GetElementPtrInst>(UI) || isa<PHINode>(UI)) {
        if (Visited.insert(UV).second)
          WL.push_back(UV);
        continue;
      }
      SawTerminalUse = true;
      if (!isControlOnlyPropagationInst(UI))
        return false;
    }
  }
  return SawTerminalUse;
}

struct StoreIncomingLoadAnchor {
  const SVF::SVFGNode *Node = nullptr;
  const Instruction *Inst = nullptr;
  const Value *Val = nullptr;
  bool HasFormalinIn = false;
};

// 中文注释：检查某个 SVFG 节点是否存在“直接入边来自 formalin”。
static bool hasIncomingFormalinEdge(const SVF::SVFGNode *N) {
  if (!N)
    return false;
  for (auto IE = N->InEdgeBegin(), IEnd = N->InEdgeEnd(); IE != IEnd; ++IE) {
    const SVF::SVFGEdge *E = *IE;
    if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                E->isCallVFGEdge() || E->isRetVFGEdge()))
      continue;
    const SVF::SVFGNode *Src = E->getSrcNode();
    if (isa_and_nonnull<SVF::FormalINSVFGNode>(Src))
      return true;
  }
  return false;
}

// 中文注释：从 store 每条入边独立回溯，跳过 cast，提取“最近的 load/gep 锚点”。
static void collectStoreIncomingAnchors(
    const SVF::SVFGNode *StoreNode,
    llvm::SmallVectorImpl<StoreIncomingLoadAnchor> &Out) {
  Out.clear();
  if (!StoreNode)
    return;

  struct WorkItem {
    const SVF::SVFGNode *Node = nullptr;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 8;

  DenseSet<const Instruction *> InstDedup;
  for (auto IE = StoreNode->InEdgeBegin(), IEnd = StoreNode->InEdgeEnd(); IE != IEnd;
       ++IE) {
    const SVF::SVFGEdge *StartE = *IE;
    if (!StartE || !(StartE->isIntraVFGEdge() || StartE->isIndirectVFGEdge() ||
                     StartE->isCallVFGEdge() || StartE->isRetVFGEdge()))
      continue;
    const SVF::SVFGNode *Start = StartE->getSrcNode();
    if (!Start)
      continue;

    llvm::SmallVector<WorkItem, 16> WL;
    DenseSet<SVF::NodeID> Visited;
    WL.push_back({Start, 0});
    Visited.insert(Start->getId());
    size_t Head = 0;
    unsigned FoundDepth = std::numeric_limits<unsigned>::max();
    while (Head < WL.size()) {
      WorkItem It = WL[Head++];
      if (!It.Node || It.Depth > kMaxDepth || It.Depth > FoundDepth)
        continue;

      const Instruction *I = getStmtInstExact(It.Node);
      if (I) {
        if (isa<CastInst>(I)) {
          // 继续回溯 cast 入边。
        } else if (isa<LoadInst>(I) || isa<GetElementPtrInst>(I)) {
          StoreIncomingLoadAnchor A;
          A.Node = It.Node;
          A.Inst = I;
          A.Val = stripPtrValueOrSelf(I);
          A.HasFormalinIn = isa<LoadInst>(I) && hasIncomingFormalinEdge(It.Node);
          if (InstDedup.insert(I).second)
            Out.push_back(A);
          FoundDepth = It.Depth;
          continue;
        } else {
          continue;
        }
      } else if (!isAliasXProcCoreNode(It.Node)) {
        continue;
      }

      for (auto InE = It.Node->InEdgeBegin(), InEnd = It.Node->InEdgeEnd();
           InE != InEnd; ++InE) {
        const SVF::SVFGEdge *E = *InE;
        if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                    E->isCallVFGEdge() || E->isRetVFGEdge()))
          continue;
        const SVF::SVFGNode *Src = E->getSrcNode();
        if (!Src)
          continue;
        const SVF::NodeID Sid = Src->getId();
        if (!Visited.insert(Sid).second)
          continue;
        WL.push_back({Src, It.Depth + 1});
      }
    }
  }
}

// 中文注释：按“入边 load 是否来自 formalin”判 store 是 kill 还是 valstore。
// 规则：
// 1) value operand 为 null/常量：直接 kill；
// 2) ptr-load 有 formalin 且 val-load 无 formalin：kill；
// 3) val-load 有 formalin 且 ptr-load 无 formalin：valstore；
// 4) 其他不确定：按 kill（unknown->kill）。
static void classifyStoreByIncomingValOp(const StoreInst *SI,
                                         const SVF::SVFGNode *StoreNode,
                                         bool &IsKill, bool &IsValStore) {
  IsKill = false;
  IsValStore = false;
  if (!SI)
    return;

  const Value *RawVal = SI->getValueOperand();
  if (!RawVal || isa<Constant>(RawVal)) {
    IsKill = true;
    return;
  }

  const Value *PtrOp = stripSlotCasts(SI->getPointerOperand());
  if (!PtrOp)
    PtrOp = SI->getPointerOperand();
  const Value *ValOp = stripSlotCasts(RawVal);
  if (!ValOp)
    ValOp = RawVal;

  llvm::SmallVector<StoreIncomingLoadAnchor, 8> Anchors;
  collectStoreIncomingAnchors(StoreNode, Anchors);
  bool PtrLoadHasFormalin = false;
  bool ValLoadHasFormalin = false;
  for (const StoreIncomingLoadAnchor &A : Anchors) {
    const Value *AV = A.Val;
    if (!AV)
      continue;
    if (PtrOp && sameValueOrCasts(PtrOp, AV)) {
      PtrLoadHasFormalin |= A.HasFormalinIn;
    }
    if (ValOp && sameValueOrCasts(ValOp, AV)) {
      ValLoadHasFormalin |= A.HasFormalinIn;
    }
  }

  if (PtrLoadHasFormalin && !ValLoadHasFormalin) {
    IsKill = true;
    return;
  }
  if (ValLoadHasFormalin && !PtrLoadHasFormalin) {
    IsValStore = true;
    return;
  }

  // unknown 或双侧同时命中时，按 kill。
  IsKill = true;
}

// 中文注释：从单个 valstore 出发，仅收集“首次可达”的 actualout 作为 seed。
// 要点：
// 1) 仅 actualout 是 seed，actualout-phi 只作为中继扩展；
// 2) 一旦命中首层 actualout，只保留同层 actualout，不再向更深层扩散。
static void collectFirstActualOutSeedsFromValStore(
    SVF::NodeID ValStoreId, SVF::SVFG *Svfg,
    llvm::SmallVectorImpl<SVF::NodeID> &OutSeeds) {
  OutSeeds.clear();
  if (!Svfg || ValStoreId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(ValStoreId))
    return;

  auto getNodeKindTag = [](const SVF::SVFGNode *N) -> const char * {
    if (!N)
      return "null";
    if (isa<SVF::FormalINSVFGNode>(N))
      return "formalin";
    if (isa<SVF::ActualINSVFGNode>(N))
      return "actualin";
    if (isa<SVF::FormalOUTSVFGNode>(N))
      return "formalout";
    if (isa<SVF::ActualOUTSVFGNode>(N))
      return "actualout";
    if (isa<SVF::IntraMSSAPHISVFGNode>(N))
      return "intra-mssaphi";
    if (isa<SVF::InterMSSAPHISVFGNode>(N))
      return "inter-mssaphi";
    if (isa<SVF::StmtSVFGNode>(N))
      return "stmt";
    return "other";
  };
  auto getEdgeKindTag = [](const SVF::SVFGEdge *E) -> const char * {
    if (!E)
      return "null";
    if (E->isIntraVFGEdge())
      return "intra";
    if (E->isIndirectVFGEdge())
      return "indirect";
    if (E->isCallVFGEdge())
      return "call";
    if (E->isRetVFGEdge())
      return "ret";
    return "other";
  };
  auto isSeedSearchNode = [](const SVF::SVFGNode *N) -> bool {
    if (!N)
      return false;
    // 中文注释：seed 搜索只保留“到 actualout 必需”的节点，避免跨过程扩散到 actualin/formalin。
    return isAliasBridgeStmtNode(N) || isa<SVF::FormalOUTSVFGNode>(N) ||
           isa<SVF::ActualOUTSVFGNode>(N) || isa<SVF::IntraMSSAPHISVFGNode>(N) ||
           isa<SVF::InterMSSAPHISVFGNode>(N);
  };

  errs() << "[DPPRule15] aliasxproc.seedsearch.start"
         << " valstore=" << static_cast<uint64_t>(ValStoreId) << "\n";

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 48;
  llvm::SmallVector<WorkItem, 64> WL;
  DenseMap<SVF::NodeID, unsigned> BestDepth;
  DenseSet<SVF::NodeID> SeedDedup;
  WL.push_back({ValStoreId, 0});
  BestDepth[ValStoreId] = 0;
  unsigned FirstActualOutDepth = std::numeric_limits<unsigned>::max();

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth ||
        It.Depth > FirstActualOutDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;
    errs() << "[DPPRule15] aliasxproc.seedsearch.pop"
           << " valstore=" << static_cast<uint64_t>(ValStoreId)
           << " cur=" << static_cast<uint64_t>(It.NodeId)
           << " cur_kind=" << getNodeKindTag(Cur)
           << " depth=" << It.Depth << "\n";

    if (isa<SVF::ActualOUTSVFGNode>(Cur)) {
      if (It.Depth < FirstActualOutDepth) {
        FirstActualOutDepth = It.Depth;
        OutSeeds.clear();
        SeedDedup.clear();
      }
      if (It.Depth == FirstActualOutDepth && SeedDedup.insert(It.NodeId).second) {
        OutSeeds.push_back(It.NodeId);
        errs() << "[DPPRule15] aliasxproc.seedsearch.seed.add"
               << " valstore=" << static_cast<uint64_t>(ValStoreId)
               << " seed=" << static_cast<uint64_t>(It.NodeId)
               << " depth=" << It.Depth << "\n";
      }
      continue;
    }

    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E) {
        errs() << "[DPPRule15] aliasxproc.seedsearch.edge"
               << " valstore=" << static_cast<uint64_t>(ValStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=<null>"
               << " edge_kind=null"
               << " action=drop reason=null-edge\n";
        continue;
      }
      if (!(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
            E->isCallVFGEdge() || E->isRetVFGEdge())) {
        errs() << "[DPPRule15] aliasxproc.seedsearch.edge"
               << " valstore=" << static_cast<uint64_t>(ValStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=<unknown>"
               << " edge_kind=" << getEdgeKindTag(E)
               << " action=drop reason=edge-kind-filter\n";
        continue;
      }
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst) {
        errs() << "[DPPRule15] aliasxproc.seedsearch.edge"
               << " valstore=" << static_cast<uint64_t>(ValStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=<null>"
               << " edge_kind=" << getEdgeKindTag(E)
               << " action=drop reason=null-dst\n";
        continue;
      }
      if (!isSeedSearchNode(Dst)) {
        errs() << "[DPPRule15] aliasxproc.seedsearch.edge"
               << " valstore=" << static_cast<uint64_t>(ValStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Dst->getId())
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=drop reason=dst-kind-filter\n";
        continue;
      }
      const unsigned NextDepth = It.Depth + 1;
      const SVF::NodeID Did = Dst->getId();
      if (NextDepth > FirstActualOutDepth) {
        errs() << "[DPPRule15] aliasxproc.seedsearch.edge"
               << " valstore=" << static_cast<uint64_t>(ValStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Did)
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=drop reason=beyond-first-actualout\n";
        continue;
      }
      auto BI = BestDepth.find(Did);
      if (BI != BestDepth.end() && BI->second <= NextDepth) {
        errs() << "[DPPRule15] aliasxproc.seedsearch.edge"
               << " valstore=" << static_cast<uint64_t>(ValStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Did)
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=drop reason=visited\n";
        continue;
      }
      BestDepth[Did] = NextDepth;
      errs() << "[DPPRule15] aliasxproc.seedsearch.edge"
             << " valstore=" << static_cast<uint64_t>(ValStoreId)
             << " src=" << static_cast<uint64_t>(It.NodeId)
             << " dst=" << static_cast<uint64_t>(Did)
             << " edge_kind=" << getEdgeKindTag(E)
             << " dst_kind=" << getNodeKindTag(Dst)
             << " action=push"
             << " depth=" << NextDepth << "\n";
      WL.push_back({Did, NextDepth});
    }
  }

  errs() << "[DPPRule15] aliasxproc.seedsearch.summary"
         << " valstore=" << static_cast<uint64_t>(ValStoreId)
         << " first_actualout_depth="
         << (FirstActualOutDepth == std::numeric_limits<unsigned>::max()
                 ? -1
                 : static_cast<int>(FirstActualOutDepth))
         << " seed_cnt=" << OutSeeds.size() << "\n";
}

// Candidate 收集：origin 前向命中 valstore，再从每个 valstore 提取首层 actualout seed。
static void collectValStoreCandidateFromStartStore(
    SVF::NodeID StartStoreId, const Instruction *DefInst, const Function *DefFunc,
    SVF::SVFG *Svfg, AliasValStoreCandidate &Out) {
  Out = AliasValStoreCandidate{};
  Out.StartStoreId = StartStoreId;
  Out.DefInst = DefInst;
  Out.DefFunc = DefFunc;
  if (!Svfg || StartStoreId == kInvalidSVFGNodeId ||
      !Svfg->hasSVFGNode(StartStoreId))
    return;

  auto getNodeKindTag = [](const SVF::SVFGNode *N) -> const char * {
    if (!N)
      return "null";
    if (isa<SVF::FormalINSVFGNode>(N))
      return "formalin";
    if (isa<SVF::ActualINSVFGNode>(N))
      return "actualin";
    if (isa<SVF::FormalOUTSVFGNode>(N))
      return "formalout";
    if (isa<SVF::ActualOUTSVFGNode>(N))
      return "actualout";
    if (isa<SVF::IntraMSSAPHISVFGNode>(N))
      return "intra-mssaphi";
    if (isa<SVF::InterMSSAPHISVFGNode>(N))
      return "inter-mssaphi";
    if (isa<SVF::StmtSVFGNode>(N))
      return "stmt";
    return "other";
  };
  auto getEdgeKindTag = [](const SVF::SVFGEdge *E) -> const char * {
    if (!E)
      return "null";
    if (E->isIntraVFGEdge())
      return "intra";
    if (E->isIndirectVFGEdge())
      return "indirect";
    if (E->isCallVFGEdge())
      return "call";
    if (E->isRetVFGEdge())
      return "ret";
    return "other";
  };

  const SVF::SVFGNode *StartNode = Svfg->getSVFGNode(StartStoreId);
  const Instruction *StartInst = getStmtInstExact(StartNode);
  const Function *LocalFunc = StartInst ? StartInst->getFunction() : DefFunc;
  auto isLocalCandidateNode = [&](const SVF::SVFGNode *N) -> bool {
    if (!N)
      return false;
    if (const Instruction *NI = getStmtInstExact(N))
      return !LocalFunc || NI->getFunction() == LocalFunc;
    // 中文注释：candidate 第一段仅做函数内 steps 扫描，允许函数内 mssaphi 作为桥接。
    return isa<SVF::IntraMSSAPHISVFGNode>(N);
  };

  errs() << "[DPPRule15] aliasxproc.candidate.trace.start"
         << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
         << " func=" << (DefFunc ? DefFunc->getName() : StringRef("<null>"))
         << " local_func="
         << (LocalFunc ? LocalFunc->getName() : StringRef("<null>"))
         << " start_inst=";
  if (StartInst)
    errs() << *StartInst;
  else if (DefInst)
    errs() << *DefInst;
  else
    errs() << "<null>";
  errs() << "\n";

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    const Value *TailVal = nullptr;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 64;
  llvm::SmallVector<WorkItem, 128> WL;
  DenseSet<size_t> Visited;
  WL.push_back({StartStoreId, nullptr, 0});
  Visited.insert(hash_combine(StartStoreId, static_cast<uintptr_t>(0)));

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    const Instruction *CurInst = getStmtInstExact(Cur);
    const Value *TailVal = It.TailVal;
    errs() << "[DPPRule15] aliasxproc.candidate.trace.pop"
           << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
           << " cur=" << static_cast<uint64_t>(It.NodeId)
           << " cur_kind=" << getNodeKindTag(Cur)
           << " depth=" << It.Depth
           << " inst=";
    if (CurInst)
      errs() << *CurInst;
    else
      errs() << "<null>";
    errs() << "\n";
    if (CurInst) {
      // 中文注释：起点 origin store 仅作为前向传播起点，不在此处直接判为 valstore。
      const bool IsOriginStartStore = (It.NodeId == StartStoreId);
      if (isa<CastInst>(CurInst) || isa<GetElementPtrInst>(CurInst)) {
        TailVal = CurInst;
      } else if (const auto *LI = dyn_cast<LoadInst>(CurInst)) {
        TailVal = LI;
      } else if (const auto *SI = dyn_cast<StoreInst>(CurInst)) {
        if (IsOriginStartStore) {
          // 中文注释：跳过 origin 自身 store 的 kill/valstore 分类，避免“起点即 valstore”误判。
          errs() << "[DPPRule15] aliasxproc.candidate.trace.store.skip"
                 << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
                 << " node=" << static_cast<uint64_t>(It.NodeId)
                 << " reason=origin-store\n";
        } else {
          // 中文注释：candidate 阶段仅按“value 流”判 valstore。
          // 规则：store 的 value operand 与当前 TailVal 同值（忽略 cast）则判为 valstore。
          const Value *SV = stripSlotCasts(SI->getValueOperand());
          const Value *TV = stripSlotCasts(TailVal);
          if (!SV)
            SV = SI->getValueOperand();
          if (!TV)
            TV = TailVal;
          const bool IsValStore =
              (SV && TV && sameValueOrCasts(SV, TV));
          errs() << "[DPPRule15] aliasxproc.candidate.trace.store.classify"
                 << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
                 << " node=" << static_cast<uint64_t>(It.NodeId)
                 << " kill=0"
                 << " valstore=" << (IsValStore ? 1 : 0)
                 << " sv=";
          if (SV)
            errs() << *SV;
          else
            errs() << "<null>";
          errs() << " tv=";
          if (TV)
            errs() << *TV;
          else
            errs() << "<null>";
          errs()
                 << " inst=" << *SI << "\n";
          if (IsValStore) {
            Out.HasValStore = true;
            if (!Out.FirstValStoreInst)
              Out.FirstValStoreInst = SI;
            appendNodeIdUnique(Out.ValStoreNodeIds, It.NodeId);
            bool SeenInst = false;
            for (const Instruction *EI : Out.ValStoreInsts) {
              if (EI == SI) {
                SeenInst = true;
                break;
              }
            }
            if (!SeenInst)
              Out.ValStoreInsts.push_back(SI);
            errs() << "[DPPRule15] aliasxproc.candidate.trace.valstore.hit"
                   << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
                   << " node=" << static_cast<uint64_t>(It.NodeId)
                   << " inst=" << *SI << "\n";
          }
        }
      }
    }

    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E) {
        errs() << "[DPPRule15] aliasxproc.candidate.trace.edge"
               << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=<null>"
               << " edge_kind=null"
               << " action=drop reason=null-edge\n";
        continue;
      }
      if (!(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
            E->isCallVFGEdge() || E->isRetVFGEdge())) {
        errs() << "[DPPRule15] aliasxproc.candidate.trace.edge"
               << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=<unknown>"
               << " edge_kind=" << getEdgeKindTag(E)
               << " action=drop reason=edge-kind-filter\n";
        continue;
      }
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst) {
        errs() << "[DPPRule15] aliasxproc.candidate.trace.edge"
               << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=<null>"
               << " edge_kind=" << getEdgeKindTag(E)
               << " action=drop reason=null-dst\n";
        continue;
      }
      if (!(isAliasXProcCoreNode(Dst) || isAliasBridgeStmtNode(Dst))) {
        errs() << "[DPPRule15] aliasxproc.candidate.trace.edge"
               << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Dst->getId())
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=drop reason=dst-kind-filter\n";
        continue;
      }
      if (isa<SVF::FormalINSVFGNode>(Dst) || isa<SVF::ActualINSVFGNode>(Dst) ||
          isa<SVF::FormalOUTSVFGNode>(Dst) || isa<SVF::ActualOUTSVFGNode>(Dst) ||
          isa<SVF::InterMSSAPHISVFGNode>(Dst)) {
        errs() << "[DPPRule15] aliasxproc.candidate.trace.edge"
               << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Dst->getId())
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=drop reason=xproc-prune\n";
        continue;
      }
      if (!isLocalCandidateNode(Dst)) {
        errs() << "[DPPRule15] aliasxproc.candidate.trace.edge"
               << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Dst->getId())
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=drop reason=local-boundary\n";
        continue;
      }
      const SVF::NodeID Did = Dst->getId();
      const size_t K = hash_combine(Did, reinterpret_cast<uintptr_t>(TailVal));
      if (!Visited.insert(K).second) {
        errs() << "[DPPRule15] aliasxproc.candidate.trace.edge"
               << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Did)
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=drop reason=visited\n";
        continue;
      }
      errs() << "[DPPRule15] aliasxproc.candidate.trace.edge"
             << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
             << " src=" << static_cast<uint64_t>(It.NodeId)
             << " dst=" << static_cast<uint64_t>(Did)
             << " edge_kind=" << getEdgeKindTag(E)
             << " dst_kind=" << getNodeKindTag(Dst)
             << " action=push\n";
      WL.push_back({Did, TailVal, It.Depth + 1});
    }
  }

  DenseSet<SVF::NodeID> ActualOutDedup;
  for (SVF::NodeID VId : Out.ValStoreNodeIds) {
    llvm::SmallVector<SVF::NodeID, 8> SeedsFromValStore;
    collectFirstActualOutSeedsFromValStore(VId, Svfg, SeedsFromValStore);
    for (SVF::NodeID SeedId : SeedsFromValStore) {
      if (!ActualOutDedup.insert(SeedId).second)
        continue;
      Out.ActualOutSeeds.push_back(SeedId);
      errs() << "[DPPRule15] aliasxproc.candidate.trace.seed.add"
             << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
             << " from_valstore=" << static_cast<uint64_t>(VId)
             << " seed=" << static_cast<uint64_t>(SeedId)
             << " kind=actualout\n";
    }
  }

  errs() << "[DPPRule15] aliasxproc.candidate.trace.summary"
         << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
         << " valstore_cnt=" << Out.ValStoreNodeIds.size()
         << " actualout_seed_cnt=" << Out.ActualOutSeeds.size() << "\n";
  for (SVF::NodeID VId : Out.ValStoreNodeIds) {
    const SVF::SVFGNode *VN =
        (Svfg && Svfg->hasSVFGNode(VId)) ? Svfg->getSVFGNode(VId) : nullptr;
    const Instruction *VI = getStmtInstExact(VN);
    errs() << "[DPPRule15] aliasxproc.candidate.trace.valstore"
           << " node=" << static_cast<uint64_t>(VId)
           << " inst=";
    if (VI)
      errs() << *VI;
    else
      errs() << "<null>";
    errs() << "\n";
  }
  for (SVF::NodeID SeedId : Out.ActualOutSeeds) {
    const SVF::SVFGNode *SN =
        (Svfg && Svfg->hasSVFGNode(SeedId)) ? Svfg->getSVFGNode(SeedId) : nullptr;
    errs() << "[DPPRule15] aliasxproc.candidate.trace.seed"
           << " node=" << static_cast<uint64_t>(SeedId)
           << " kind=" << getNodeKindTag(SN)
           << " call_inst=";
    if (const auto *AO = dyn_cast_or_null<SVF::ActualOUTSVFGNode>(SN)) {
      if (const Instruction *CI = getCallInstFromCallSite(AO->getCallSite()))
        errs() << *CI;
      else
        errs() << "<null>";
    } else {
      errs() << "<null>";
    }
    errs() << "\n";
  }
}

// 把后向得到的 actualin 上下文反转成前向匹配链，按深度从深到浅排序。
static void buildExpectedForwardChainFromBackwardActualIn(
    ArrayRef<AliasActualInCtx> BackwardCtx,
    llvm::SmallVectorImpl<AliasActualInCtx> &OutExpectedChain) {
  OutExpectedChain.clear();
  llvm::SmallVector<AliasActualInCtx, 16> Tmp;
  for (const AliasActualInCtx &C : BackwardCtx) {
    bool Seen = false;
    for (const AliasActualInCtx &E : Tmp) {
      if (E.Call == C.Call && E.Func == C.Func) {
        Seen = true;
        break;
      }
    }
    if (!Seen)
      Tmp.push_back(C);
  }
  llvm::sort(Tmp, [](const AliasActualInCtx &A, const AliasActualInCtx &B) {
    if (A.Depth != B.Depth)
      return A.Depth > B.Depth;
    if (A.Func != B.Func)
      return A.Func < B.Func;
    return A.Call < B.Call;
  });
  OutExpectedChain.append(Tmp.begin(), Tmp.end());
}

static int findExpectedChainIndex(ArrayRef<AliasActualInCtx> ExpectedChain,
                                  const Function *F, const CallBase *CB) {
  // 仅做 callsite 精确匹配，避免把不同调用点（如 fixed/vulnerable）混到同一层。
  for (size_t I = 0; I < ExpectedChain.size(); ++I) {
    const AliasActualInCtx &E = ExpectedChain[I];
    if (E.Call && CB && E.Call == CB)
      return static_cast<int>(I);
  }
  // 仅在 callsite 不可得时允许“唯一函数回退”，避免误匹配同函数多调用点。
  if (!CB && F) {
    int OnlyMatch = -1;
    for (size_t I = 0; I < ExpectedChain.size(); ++I) {
      const AliasActualInCtx &E = ExpectedChain[I];
      if (!E.Func || E.Func != F)
        continue;
      if (OnlyMatch >= 0)
        return -1;
      OnlyMatch = static_cast<int>(I);
    }
    return OnlyMatch;
  }
  return -1;
}

// 从 actualout 种子提取调用点指令，仅用于“无可匹配 actualin”时的 fallback 裁决锚点。
static const Instruction *getCallInstFromActualOutSeed(SVF::NodeID ActualOutSeed,
                                                       SVF::SVFG *Svfg) {
  if (!Svfg || ActualOutSeed == kInvalidSVFGNodeId ||
      !Svfg->hasSVFGNode(ActualOutSeed))
    return nullptr;
  const SVF::SVFGNode *N = Svfg->getSVFGNode(ActualOutSeed);
  if (!N)
    return nullptr;
  if (const auto *AO = dyn_cast<SVF::ActualOUTSVFGNode>(N))
    return getCallInstFromCallSite(AO->getCallSite());
  return nullptr;
}

static void collectFormalInFrontiersFromActualIn(
    SVF::NodeID ActualInId, SVF::SVFG *Svfg,
    llvm::SmallVectorImpl<SVF::NodeID> &OutFormalIns) {
  OutFormalIns.clear();
  if (!Svfg || ActualInId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(ActualInId))
    return;

  const SVF::SVFGNode *Start = Svfg->getSVFGNode(ActualInId);
  if (!Start || !isa<SVF::ActualINSVFGNode>(Start))
    return;

  // 中文注释：打印更细粒度的节点/边级日志，用于定位“某个 formalin 从哪条边进入队列”。
  auto getNodeKindTag = [](const SVF::SVFGNode *N) -> const char * {
    if (!N)
      return "null";
    if (isa<SVF::FormalINSVFGNode>(N))
      return "formalin";
    if (isa<SVF::ActualINSVFGNode>(N))
      return "actualin";
    if (isa<SVF::FormalOUTSVFGNode>(N))
      return "formalout";
    if (isa<SVF::ActualOUTSVFGNode>(N))
      return "actualout";
    if (isa<SVF::IntraMSSAPHISVFGNode>(N))
      return "intra-mssaphi";
    if (isa<SVF::InterMSSAPHISVFGNode>(N))
      return "inter-mssaphi";
    if (isa<SVF::StmtSVFGNode>(N))
      return "stmt";
    return "other";
  };
  auto getEdgeKindTag = [](const SVF::SVFGEdge *E) -> const char * {
    if (!E)
      return "null";
    if (E->isIntraVFGEdge())
      return "intra";
    if (E->isIndirectVFGEdge())
      return "indirect";
    if (E->isCallVFGEdge())
      return "call";
    if (E->isRetVFGEdge())
      return "ret";
    return "other";
  };
  auto getFormalInFuncName = [](const SVF::SVFGNode *N) -> StringRef {
    const auto *FIN = dyn_cast_or_null<SVF::FormalINSVFGNode>(N);
    if (!FIN)
      return StringRef("<null>");
    const SVF::SVFFunction *SF = FIN->getFun();
    const Function *LF = SF ? SF->getLLVMFun() : nullptr;
    return LF ? LF->getName() : StringRef("<null>");
  };

  const auto *StartAI = dyn_cast<SVF::ActualINSVFGNode>(Start);
  const Instruction *StartCallI =
      StartAI ? getCallInstFromCallSite(StartAI->getCallSite()) : nullptr;
  errs() << "[DPPRule15] aliasxproc.formalin.trace.start"
         << " from_actualin=" << static_cast<uint64_t>(ActualInId)
         << " start_kind=" << getNodeKindTag(Start)
         << " call_inst=";
  if (StartCallI)
    errs() << *StartCallI;
  else
    errs() << "<null>";
  errs() << "\n";

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
    bool ViaMSSAPhi = false;
  };
  // 约束：formalin 只能来自“当前 actualin 的出边可达”，且中间最多允许穿过 mssaphi。
  // 这样可避免跨分支/跨槽位扩散，把无关 formalin（如 323）混入当前层裁决。
  static constexpr unsigned kMaxDepth = 4;
  llvm::SmallVector<WorkItem, 32> WL;
  DenseSet<SVF::NodeID> Visited;
  DenseSet<SVF::NodeID> Dedup;
  WL.push_back({ActualInId, 0, false});
  Visited.insert(ActualInId);

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    errs() << "[DPPRule15] aliasxproc.formalin.trace.pop"
           << " from_actualin=" << static_cast<uint64_t>(ActualInId)
           << " cur=" << static_cast<uint64_t>(It.NodeId)
           << " cur_kind=" << getNodeKindTag(Cur)
           << " depth=" << It.Depth
           << " via_mssaphi=" << (It.ViaMSSAPhi ? 1 : 0) << "\n";

    if (isa<SVF::FormalINSVFGNode>(Cur) && It.NodeId != ActualInId) {
      if (Dedup.insert(It.NodeId).second)
        OutFormalIns.push_back(It.NodeId);
      // 日志：记录当前 actualin 前向命中的 formalin（用于定位进入了哪个 formalin）。
      errs() << "[DPPRule15] aliasxproc.formalin.pick"
             << " from_actualin=" << static_cast<uint64_t>(ActualInId)
             << " picked_formalin=" << static_cast<uint64_t>(It.NodeId)
             << " bfs_depth=" << It.Depth
             << " via=" << (It.ViaMSSAPhi ? "mssaphi" : "direct")
             << " picked_fun=" << getFormalInFuncName(Cur) << "\n";
      continue;
    }

    // 只允许从 actualin 本身，或 mssaphi 节点继续扩展。
    const bool CanExpand = (It.NodeId == ActualInId) ||
                           isa<SVF::IntraMSSAPHISVFGNode>(Cur) ||
                           isa<SVF::InterMSSAPHISVFGNode>(Cur);
    if (!CanExpand) {
      errs() << "[DPPRule15] aliasxproc.formalin.trace.skip"
             << " from_actualin=" << static_cast<uint64_t>(ActualInId)
             << " cur=" << static_cast<uint64_t>(It.NodeId)
             << " reason=non-expandable-kind\n";
      continue;
    }

    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E) {
        errs() << "[DPPRule15] aliasxproc.formalin.trace.edge"
               << " from_actualin=" << static_cast<uint64_t>(ActualInId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=<null>"
               << " edge_kind=null"
               << " action=drop reason=null-edge\n";
        continue;
      }
      if (!(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
            E->isCallVFGEdge() || E->isRetVFGEdge())) {
        errs() << "[DPPRule15] aliasxproc.formalin.trace.edge"
               << " from_actualin=" << static_cast<uint64_t>(ActualInId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=<unknown>"
               << " edge_kind=" << getEdgeKindTag(E)
               << " action=drop reason=edge-kind-filter\n";
        continue;
      }
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst) {
        errs() << "[DPPRule15] aliasxproc.formalin.trace.edge"
               << " from_actualin=" << static_cast<uint64_t>(ActualInId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=<null>"
               << " edge_kind=" << getEdgeKindTag(E)
               << " action=drop reason=null-dst\n";
        continue;
      }
      const bool IsFormalIn = isa<SVF::FormalINSVFGNode>(Dst);
      const bool IsMSSAPhi = isa<SVF::IntraMSSAPHISVFGNode>(Dst) ||
                             isa<SVF::InterMSSAPHISVFGNode>(Dst);
      // 严格约束：只走“actualin -> (mssaphi)* -> formalin”。
      if (!IsFormalIn && !IsMSSAPhi) {
        errs() << "[DPPRule15] aliasxproc.formalin.trace.edge"
               << " from_actualin=" << static_cast<uint64_t>(ActualInId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Dst->getId())
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=drop reason=dst-kind-filter\n";
        continue;
      }
      const SVF::NodeID Did = Dst->getId();
      if (!Visited.insert(Did).second) {
        errs() << "[DPPRule15] aliasxproc.formalin.trace.edge"
               << " from_actualin=" << static_cast<uint64_t>(ActualInId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Did)
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=drop reason=visited\n";
        continue;
      }
      errs() << "[DPPRule15] aliasxproc.formalin.trace.edge"
             << " from_actualin=" << static_cast<uint64_t>(ActualInId)
             << " src=" << static_cast<uint64_t>(It.NodeId)
             << " dst=" << static_cast<uint64_t>(Did)
             << " edge_kind=" << getEdgeKindTag(E)
             << " dst_kind=" << getNodeKindTag(Dst)
             << " dst_fun="
             << (IsFormalIn ? getFormalInFuncName(Dst) : StringRef("<null>"))
             << " action=push\n";
      WL.push_back({Did, It.Depth + 1, It.ViaMSSAPhi || IsMSSAPhi});
    }
  }
}

// 从 candidate 的 actualout 前向收集可达 actualin，并按期望链索引标记。
static void collectActualInLayersFromActualOutSeed(
    SVF::NodeID ActualOutSeed, ArrayRef<AliasActualInCtx> ExpectedChain,
    SVF::SVFG *Svfg, llvm::SmallVectorImpl<AliasActualInLayer> &OutLayers) {
  OutLayers.clear();
  if (!Svfg || ActualOutSeed == kInvalidSVFGNodeId ||
      !Svfg->hasSVFGNode(ActualOutSeed))
    return;

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 32;
  llvm::SmallVector<WorkItem, 64> WL;
  DenseSet<SVF::NodeID> Visited;
  DenseSet<size_t> LayerDedup;
  WL.push_back({ActualOutSeed, 0});
  Visited.insert(ActualOutSeed);

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    if (const auto *AI = dyn_cast<SVF::ActualINSVFGNode>(Cur)) {
      const Instruction *CallI = getCallInstFromCallSite(AI->getCallSite());
      const auto *CB = dyn_cast_or_null<CallBase>(CallI);
      const Function *F = CallI ? CallI->getFunction() : nullptr;
      const int ChainIdx = findExpectedChainIndex(ExpectedChain, F, CB);
      const AliasActualInCtx *MatchedCtx =
          (ChainIdx >= 0 && static_cast<size_t>(ChainIdx) < ExpectedChain.size())
              ? &ExpectedChain[static_cast<size_t>(ChainIdx)]
              : nullptr;
      // 日志：记录 actualout->actualin 匹配尝试，以及匹配到后向链中的哪个 actualin。
      errs() << "[DPPRule15] aliasxproc.match.try"
             << " seed_actualout=" << static_cast<uint64_t>(ActualOutSeed)
             << " cur_actualin=" << static_cast<uint64_t>(It.NodeId)
             << " matched=" << (ChainIdx >= 0 ? 1 : 0)
             << " chain_idx=" << ChainIdx
             << " cur_func=" << (F ? F->getName() : StringRef("<null>"))
             << " cur_call=";
      if (CB)
        errs() << *CB;
      else
        errs() << "<null>";
      errs() << " expected_actualin="
             << static_cast<uint64_t>(MatchedCtx ? MatchedCtx->ActualInId
                                                 : kInvalidSVFGNodeId)
             << " expected_func="
             << (MatchedCtx && MatchedCtx->Func ? MatchedCtx->Func->getName()
                                                : StringRef("<null>"))
             << " expected_call=";
      if (MatchedCtx && MatchedCtx->Call)
        errs() << *MatchedCtx->Call;
      else
        errs() << "<null>";
      errs() << "\n";
      if (ChainIdx >= 0) {
        llvm::SmallVector<SVF::NodeID, 4> FormalIns;
        collectFormalInFrontiersFromActualIn(It.NodeId, Svfg, FormalIns);
        if (FormalIns.empty()) {
          const size_t K = hash_combine(It.NodeId, kInvalidSVFGNodeId, ChainIdx);
          if (LayerDedup.insert(K).second) {
            AliasActualInLayer L;
            L.ActualOutId = ActualOutSeed;
            L.ActualInId = It.NodeId;
            L.Call = CB;
            L.Func = F;
            L.BfsDepth = It.Depth;
            L.ChainIndex = ChainIdx;
            OutLayers.push_back(L);
          }
        } else {
          for (SVF::NodeID Fid : FormalIns) {
            const size_t K = hash_combine(It.NodeId, Fid, ChainIdx);
            if (!LayerDedup.insert(K).second)
              continue;
            AliasActualInLayer L;
            L.ActualOutId = ActualOutSeed;
            L.ActualInId = It.NodeId;
            L.FormalInId = Fid;
            L.Call = CB;
            L.Func = F;
            L.BfsDepth = It.Depth;
            L.ChainIndex = ChainIdx;
            OutLayers.push_back(L);
          }
        }
      }
    }

    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst)
        continue;
      if (!(isAliasXProcCoreNode(Dst) || isAliasBridgeStmtNode(Dst)))
        continue;
      const SVF::NodeID Did = Dst->getId();
      if (!Visited.insert(Did).second)
        continue;
      WL.push_back({Did, It.Depth + 1});
    }
  }
}

// frontier 局部语义：收集 use/valstore/store-kill 候选。
static AliasFrontierSemantics analyzeAliasFrontierSemantics(
    SVF::NodeID FrontierId, SVF::SVFG *Svfg) {
  AliasFrontierSemantics S;
  if (!Svfg || FrontierId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(FrontierId))
    return S;

  // 中文注释：补充 frontier（通常是 formalin）出边遍历明细日志，便于核对每条边是否被分析。
  auto getNodeKindTag = [](const SVF::SVFGNode *N) -> const char * {
    if (!N)
      return "null";
    if (isa<SVF::FormalINSVFGNode>(N))
      return "formalin";
    if (isa<SVF::ActualINSVFGNode>(N))
      return "actualin";
    if (isa<SVF::FormalOUTSVFGNode>(N))
      return "formalout";
    if (isa<SVF::ActualOUTSVFGNode>(N))
      return "actualout";
    if (isa<SVF::IntraMSSAPHISVFGNode>(N))
      return "intra-mssaphi";
    if (isa<SVF::InterMSSAPHISVFGNode>(N))
      return "inter-mssaphi";
    if (isa<SVF::StmtSVFGNode>(N))
      return "stmt";
    return "other";
  };
  auto getEdgeKindTag = [](const SVF::SVFGEdge *E) -> const char * {
    if (!E)
      return "null";
    if (E->isIntraVFGEdge())
      return "intra";
    if (E->isIndirectVFGEdge())
      return "indirect";
    if (E->isCallVFGEdge())
      return "call";
    if (E->isRetVFGEdge())
      return "ret";
    return "other";
  };

  const SVF::SVFGNode *FrontierNode = Svfg->getSVFGNode(FrontierId);
  const auto *FrontierFIN = dyn_cast_or_null<SVF::FormalINSVFGNode>(FrontierNode);
  const bool FrontierIsFormalin = (FrontierFIN != nullptr);
  const SVF::SVFFunction *FrontierSF = FrontierFIN ? FrontierFIN->getFun() : nullptr;
  const Function *FrontierFunc = FrontierSF ? FrontierSF->getLLVMFun() : nullptr;
  errs() << "[DPPRule15] aliasxproc.frontier.trace.start"
         << " frontier=" << static_cast<uint64_t>(FrontierId)
         << " is_formalin=" << (FrontierIsFormalin ? 1 : 0)
         << " frontier_func="
         << (FrontierFunc ? FrontierFunc->getName() : StringRef("<null>"))
         << "\n";

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    const Value *TailVal = nullptr;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 24;
  llvm::SmallVector<WorkItem, 64> WL;
  DenseSet<size_t> Visited;
  WL.push_back({FrontierId, nullptr, 0});
  Visited.insert(hash_combine(FrontierId, static_cast<uintptr_t>(0)));

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    errs() << "[DPPRule15] aliasxproc.frontier.trace.pop"
           << " frontier=" << static_cast<uint64_t>(FrontierId)
           << " cur=" << static_cast<uint64_t>(It.NodeId)
           << " cur_kind=" << getNodeKindTag(Cur)
           << " depth=" << It.Depth << "\n";

    if (FrontierIsFormalin && It.NodeId != FrontierId) {
      if (isa<SVF::FormalOUTSVFGNode>(Cur) || isa<SVF::ActualOUTSVFGNode>(Cur)) {
        errs() << "[DPPRule15] aliasxproc.frontier.trace.skip"
               << " frontier=" << static_cast<uint64_t>(FrontierId)
               << " cur=" << static_cast<uint64_t>(It.NodeId)
               << " reason=xproc-out-boundary\n";
        continue;
      }
      if (const Instruction *CI = getStmtInstExact(Cur)) {
        if (FrontierFunc && CI->getFunction() != FrontierFunc) {
          errs() << "[DPPRule15] aliasxproc.frontier.trace.skip"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " cur=" << static_cast<uint64_t>(It.NodeId)
                 << " reason=func-boundary"
                 << " cur_func="
                 << (CI->getFunction() ? CI->getFunction()->getName()
                                       : StringRef("<null>"))
                 << " frontier_func="
                 << (FrontierFunc ? FrontierFunc->getName() : StringRef("<null>"))
                 << "\n";
          continue;
        }
      }
    }

    const Instruction *I = getStmtInstExact(Cur);
    const Value *TailVal = It.TailVal;
    if (I) {
      if (isa<CastInst>(I) || isa<GetElementPtrInst>(I)) {
        TailVal = I;
      } else if (const auto *LI = dyn_cast<LoadInst>(I)) {
        TailVal = LI;
        if (isLoadControlOnlyAfterCast(LI)) {
          S.HasControlOnlyLoad = true;
          errs() << "[DPPRule15] aliasxproc.frontier.trace.hit"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " node=" << static_cast<uint64_t>(It.NodeId)
                 << " kind=control-only-load"
                 << " inst=" << *LI << "\n";
        } else {
          S.HasUse = true;
          bool Seen = false;
          for (const Instruction *EI : S.UseInsts) {
            if (EI == LI) {
              Seen = true;
              break;
            }
          }
          if (!Seen)
            S.UseInsts.push_back(LI);
          errs() << "[DPPRule15] aliasxproc.frontier.trace.hit"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " node=" << static_cast<uint64_t>(It.NodeId)
                 << " kind=use-load"
                 << " inst=" << *LI << "\n";
        }
      } else if (const auto *SI = dyn_cast<StoreInst>(I)) {
        bool IsKill = false;
        bool IsValStore = false;
        classifyStoreByIncomingValOp(SI, Cur, IsKill, IsValStore);
        if (IsKill) {
          S.HasKillCandidate = true;
          bool Seen = false;
          for (const StoreInst *ES : S.KillStores) {
            if (ES == SI) {
              Seen = true;
              break;
            }
          }
          if (!Seen)
            S.KillStores.push_back(SI);
          errs() << "[DPPRule15] aliasxproc.frontier.trace.hit"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " node=" << static_cast<uint64_t>(It.NodeId)
                 << " kind=kill-store"
                 << " inst=" << *SI << "\n";
        }
        if (IsValStore) {
          S.HasValStore = true;
          bool Seen = false;
          for (const Instruction *EI : S.ValStoreInsts) {
            if (EI == SI) {
              Seen = true;
              break;
            }
          }
          if (!Seen)
            S.ValStoreInsts.push_back(SI);
          errs() << "[DPPRule15] aliasxproc.frontier.trace.hit"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " node=" << static_cast<uint64_t>(It.NodeId)
                 << " kind=valstore"
                 << " inst=" << *SI << "\n";
        }
      } else if (const auto *CB = dyn_cast<CallBase>(I)) {
        // 中文注释：记录 frontier 语义里的 dealloc 指令，供“有后向 out 时仅看二次 free”裁决。
        if (DPPRule15G::isDeallocCall(CB)) {
          S.HasDeallocCall = true;
          bool Seen = false;
          for (const Instruction *EI : S.DeallocInsts) {
            if (EI == I) {
              Seen = true;
              break;
            }
          }
          if (!Seen)
            S.DeallocInsts.push_back(I);
          errs() << "[DPPRule15] aliasxproc.frontier.trace.hit"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " node=" << static_cast<uint64_t>(It.NodeId)
                 << " kind=dealloc"
                 << " inst=" << *I << "\n";
        }
      }
    }

    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E) {
        if (It.NodeId == FrontierId) {
          errs() << "[DPPRule15] aliasxproc.frontier.trace.edge"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " src=" << static_cast<uint64_t>(It.NodeId)
                 << " dst=<null>"
                 << " edge_kind=null"
                 << " action=drop reason=null-edge\n";
        }
        continue;
      }
      if (!(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
            E->isCallVFGEdge() || E->isRetVFGEdge())) {
        if (It.NodeId == FrontierId) {
          errs() << "[DPPRule15] aliasxproc.frontier.trace.edge"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " src=" << static_cast<uint64_t>(It.NodeId)
                 << " dst=<unknown>"
                 << " edge_kind=" << getEdgeKindTag(E)
                 << " action=drop reason=edge-kind-filter\n";
        }
        continue;
      }
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst) {
        if (It.NodeId == FrontierId) {
          errs() << "[DPPRule15] aliasxproc.frontier.trace.edge"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " src=" << static_cast<uint64_t>(It.NodeId)
                 << " dst=<null>"
                 << " edge_kind=" << getEdgeKindTag(E)
                 << " action=drop reason=null-dst\n";
        }
        continue;
      }
      if (!(isAliasXProcCoreNode(Dst) || isAliasBridgeStmtNode(Dst))) {
        if (It.NodeId == FrontierId) {
          errs() << "[DPPRule15] aliasxproc.frontier.trace.edge"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " src=" << static_cast<uint64_t>(It.NodeId)
                 << " dst=" << static_cast<uint64_t>(Dst->getId())
                 << " edge_kind=" << getEdgeKindTag(E)
                 << " dst_kind=" << getNodeKindTag(Dst)
                 << " action=drop reason=dst-kind-filter\n";
        }
        continue;
      }
      if (FrontierIsFormalin) {
        if (isa<SVF::FormalOUTSVFGNode>(Dst) || isa<SVF::ActualOUTSVFGNode>(Dst)) {
          if (It.NodeId == FrontierId) {
            errs() << "[DPPRule15] aliasxproc.frontier.trace.edge"
                   << " frontier=" << static_cast<uint64_t>(FrontierId)
                   << " src=" << static_cast<uint64_t>(It.NodeId)
                   << " dst=" << static_cast<uint64_t>(Dst->getId())
                   << " edge_kind=" << getEdgeKindTag(E)
                   << " dst_kind=" << getNodeKindTag(Dst)
                   << " action=drop reason=xproc-out-boundary\n";
          }
          continue;
        }
        if (const Instruction *DI = getStmtInstExact(Dst)) {
          if (FrontierFunc && DI->getFunction() != FrontierFunc) {
            if (It.NodeId == FrontierId) {
              errs() << "[DPPRule15] aliasxproc.frontier.trace.edge"
                     << " frontier=" << static_cast<uint64_t>(FrontierId)
                     << " src=" << static_cast<uint64_t>(It.NodeId)
                     << " dst=" << static_cast<uint64_t>(Dst->getId())
                     << " edge_kind=" << getEdgeKindTag(E)
                     << " dst_kind=" << getNodeKindTag(Dst)
                     << " action=drop reason=func-boundary\n";
            }
            continue;
          }
        } else if (!isa<SVF::IntraMSSAPHISVFGNode>(Dst) &&
                   !isa<SVF::FormalINSVFGNode>(Dst)) {
          if (It.NodeId == FrontierId) {
            errs() << "[DPPRule15] aliasxproc.frontier.trace.edge"
                   << " frontier=" << static_cast<uint64_t>(FrontierId)
                   << " src=" << static_cast<uint64_t>(It.NodeId)
                   << " dst=" << static_cast<uint64_t>(Dst->getId())
                   << " edge_kind=" << getEdgeKindTag(E)
                   << " dst_kind=" << getNodeKindTag(Dst)
                   << " action=drop reason=frontier-kind-boundary\n";
          }
          continue;
        }
      }
      const SVF::NodeID Did = Dst->getId();
      const size_t K = hash_combine(Did, reinterpret_cast<uintptr_t>(TailVal));
      if (!Visited.insert(K).second) {
        if (It.NodeId == FrontierId) {
          errs() << "[DPPRule15] aliasxproc.frontier.trace.edge"
                 << " frontier=" << static_cast<uint64_t>(FrontierId)
                 << " src=" << static_cast<uint64_t>(It.NodeId)
                 << " dst=" << static_cast<uint64_t>(Did)
                 << " edge_kind=" << getEdgeKindTag(E)
                 << " dst_kind=" << getNodeKindTag(Dst)
                 << " action=drop reason=visited\n";
        }
        continue;
      }
      if (It.NodeId == FrontierId) {
        errs() << "[DPPRule15] aliasxproc.frontier.trace.edge"
               << " frontier=" << static_cast<uint64_t>(FrontierId)
               << " src=" << static_cast<uint64_t>(It.NodeId)
               << " dst=" << static_cast<uint64_t>(Did)
               << " edge_kind=" << getEdgeKindTag(E)
               << " dst_kind=" << getNodeKindTag(Dst)
               << " action=push\n";
      }
      WL.push_back({Did, TailVal, It.Depth + 1});
    }
  }

  // 日志：frontier 局部语义扫描结果，便于核对 use/kill/valstore 中间态。
  errs() << "[DPPRule15] aliasxproc.frontier.scan"
         << " frontier=" << static_cast<uint64_t>(FrontierId)
         << " use_cnt=" << S.UseInsts.size()
         << " valstore_cnt=" << S.ValStoreInsts.size()
         << " kill_store_cnt=" << S.KillStores.size()
         << " dealloc_cnt=" << S.DeallocInsts.size()
         << " control_only_load=" << (S.HasControlOnlyLoad ? 1 : 0)
         << " first_use=";
  if (!S.UseInsts.empty())
    errs() << *S.UseInsts.front();
  else
    errs() << "<null>";
  errs() << " first_valstore=";
  if (!S.ValStoreInsts.empty())
    errs() << *S.ValStoreInsts.front();
  else
    errs() << "<null>";
  errs() << " first_kill_store=";
  if (!S.KillStores.empty())
    errs() << *S.KillStores.front();
  else
    errs() << "<null>";
  errs() << " first_dealloc=";
  if (!S.DeallocInsts.empty())
    errs() << *S.DeallocInsts.front();
  else
    errs() << "<null>";
  errs() << "\n";

  return S;
}

// 中文注释：二次 free 检查。
// 从 Anchor 指令出发，若存在路径在遇到 kill-store 之前先到达 dealloc，则判风险。
static bool checkSecondFreeBeforeKillFromCallsite(
    const Instruction *AnchorInst, ArrayRef<const Instruction *> DeallocInsts,
    ArrayRef<const StoreInst *> KillStores, const Instruction *&OutSecondFree) {
  OutSecondFree = nullptr;
  if (!AnchorInst || !AnchorInst->getFunction() || DeallocInsts.empty())
    return false;
  const Function *F = AnchorInst->getFunction();
  DenseSet<const Instruction *> FreeSet;
  DenseSet<const Instruction *> KillSet;
  for (const Instruction *I : DeallocInsts) {
    if (!I || I->getFunction() != F || I == AnchorInst)
      continue;
    FreeSet.insert(I);
  }
  for (const StoreInst *SI : KillStores) {
    if (!SI || SI->getFunction() != F)
      continue;
    KillSet.insert(SI);
  }
  if (FreeSet.empty())
    return false;

  enum class PathRes : uint8_t {
    HitSecondFree = 0,
    HitKill = 1,
    NoEvent = 2
  };
  std::function<PathRes(const BasicBlock *, const Instruction *,
                        SmallPtrSetImpl<const BasicBlock *> &)>
      DFS = [&](const BasicBlock *BB, const Instruction *StartI,
                SmallPtrSetImpl<const BasicBlock *> &PathVisited) -> PathRes {
    if (!BB)
      return PathRes::NoEvent;
    if (!PathVisited.insert(BB).second)
      return PathRes::NoEvent;

    bool Started = (StartI == nullptr);
    for (const Instruction &I : *BB) {
      if (!Started) {
        if (&I == StartI)
          Started = true;
        continue;
      }
      if (FreeSet.count(&I)) {
        OutSecondFree = &I;
        PathVisited.erase(BB);
        return PathRes::HitSecondFree;
      }
      if (KillSet.count(&I)) {
        PathVisited.erase(BB);
        return PathRes::HitKill;
      }
    }
    if (succ_empty(BB)) {
      PathVisited.erase(BB);
      return PathRes::NoEvent;
    }
    bool AnyNoEvent = false;
    for (const BasicBlock *Succ : successors(BB)) {
      PathRes SR = DFS(Succ, nullptr, PathVisited);
      if (SR == PathRes::HitSecondFree) {
        PathVisited.erase(BB);
        return PathRes::HitSecondFree;
      }
      if (SR == PathRes::NoEvent)
        AnyNoEvent = true;
    }
    PathVisited.erase(BB);
    return AnyNoEvent ? PathRes::NoEvent : PathRes::HitKill;
  };

  SmallPtrSet<const BasicBlock *, 32> PathVisited;
  const PathRes R = DFS(AnchorInst->getParent(), AnchorInst, PathVisited);
  return R == PathRes::HitSecondFree;
}

// must-kill：从 actualin 调用点出发，所有路径先到 kill，且中间没有 frontier 的 load/valstore。
static AliasMustKillResult checkAliasMustKillFromCallsite(
    const Instruction *CallInst, ArrayRef<const StoreInst *> KillStores,
    ArrayRef<const Instruction *> BlockingInsts) {
  AliasMustKillResult R;
  if (!CallInst || KillStores.empty() || !CallInst->getFunction())
    return R;

  const Function *F = CallInst->getFunction();
  DenseSet<const Instruction *> KillSet;
  DenseSet<const Instruction *> BlockSet;
  for (const StoreInst *SI : KillStores) {
    if (!SI || SI->getFunction() != F)
      continue;
    KillSet.insert(SI);
    if (!R.FirstKillInst)
      R.FirstKillInst = SI;
  }
  for (const Instruction *I : BlockingInsts) {
    if (!I || I->getFunction() != F)
      continue;
    BlockSet.insert(I);
  }
  if (KillSet.empty())
    return R;

  // 日志：must-kill 起点，说明从哪个调用指令开始做前向 CFG 裁决。
  errs() << "[DPPRule15] aliasxproc.mustkill.start"
         << " func=" << (F ? F->getName() : StringRef("<null>"))
         << " call_inst=" << *CallInst
         << " call_bb="
         << (CallInst->getParent() && CallInst->getParent()->hasName()
                 ? CallInst->getParent()->getName()
                 : StringRef("<anon>"))
         << " kill_store_cnt=" << KillSet.size()
         << " blocking_cnt=" << BlockSet.size() << "\n";

  enum class PathRes : uint8_t {
    Killed = 0,
    UseBeforeKill = 1,
    NoKill = 2
  };
  std::function<PathRes(const BasicBlock *, const Instruction *, SmallPtrSetImpl<const BasicBlock *> &)>
      DFS = [&](const BasicBlock *BB, const Instruction *StartI,
                SmallPtrSetImpl<const BasicBlock *> &PathVisited) -> PathRes {
    if (!BB)
      return PathRes::NoKill;
    if (!PathVisited.insert(BB).second)
      return PathRes::NoKill;

    bool Started = (StartI == nullptr);
    for (const Instruction &I : *BB) {
      if (!Started) {
        if (&I == StartI)
          Started = true;
        continue;
      }
      if (BlockSet.count(&I)) {
        // 日志：路径在 kill 前先遇到 use/valstore 阻断指令。
        errs() << "[DPPRule15] aliasxproc.mustkill.path"
               << " bb=" << (BB->hasName() ? BB->getName() : StringRef("<anon>"))
               << " result=use-before-kill"
               << " inst=" << I << "\n";
        PathVisited.erase(BB);
        return PathRes::UseBeforeKill;
      }
      if (KillSet.count(&I)) {
        // 日志：路径命中 kill store。
        errs() << "[DPPRule15] aliasxproc.mustkill.path"
               << " bb=" << (BB->hasName() ? BB->getName() : StringRef("<anon>"))
               << " result=killed"
               << " inst=" << I << "\n";
        PathVisited.erase(BB);
        return PathRes::Killed;
      }
      if (isa<ReturnInst>(&I)) {
        // 日志：路径到达返回仍未 kill。
        errs() << "[DPPRule15] aliasxproc.mustkill.path"
               << " bb=" << (BB->hasName() ? BB->getName() : StringRef("<anon>"))
               << " result=no-kill"
               << " inst=" << I << "\n";
        PathVisited.erase(BB);
        return PathRes::NoKill;
      }
    }

    if (succ_empty(BB)) {
      // 日志：路径到达无后继块仍未 kill。
      errs() << "[DPPRule15] aliasxproc.mustkill.path"
             << " bb=" << (BB->hasName() ? BB->getName() : StringRef("<anon>"))
             << " result=no-kill"
             << " inst=<end-of-bb>\n";
      PathVisited.erase(BB);
      return PathRes::NoKill;
    }

    bool AnyNoKill = false;
    for (const BasicBlock *Succ : successors(BB)) {
      PathRes SR = DFS(Succ, nullptr, PathVisited);
      if (SR == PathRes::UseBeforeKill) {
        PathVisited.erase(BB);
        return PathRes::UseBeforeKill;
      }
      if (SR == PathRes::NoKill)
        AnyNoKill = true;
    }
    PathVisited.erase(BB);
    return AnyNoKill ? PathRes::NoKill : PathRes::Killed;
  };

  SmallPtrSet<const BasicBlock *, 32> PathVisited;
  PathRes PR = DFS(CallInst->getParent(), CallInst, PathVisited);
  R.HasUseBeforeKill = (PR == PathRes::UseBeforeKill);
  R.AnyPathNoKill = (PR == PathRes::NoKill);
  R.MustKill = (PR == PathRes::Killed);
  // 日志：must-kill 汇总结论。
  errs() << "[DPPRule15] aliasxproc.mustkill.result"
         << " mustkill=" << (R.MustKill ? 1 : 0)
         << " use_before_kill=" << (R.HasUseBeforeKill ? 1 : 0)
         << " any_path_no_kill=" << (R.AnyPathNoKill ? 1 : 0)
         << " first_kill=";
  if (R.FirstKillInst)
    errs() << *R.FirstKillInst;
  else
    errs() << "<null>";
  errs() << "\n";
  return R;
}

// 中文注释：为当前层选择 must-kill 的 CFG 起点锚点。
// 规则：
// 1) 优先取“后向链中更深一层 actualin 的 callsite”，且该 callsite 位于当前 frontier 函数内；
// 2) 若不存在更深层（说明前向已匹配到后向最深层），回退到本次 alias-xproc 记录的 root-free；
// 3) root-free 不可用时回退 root-load；
// 4) 最后仅在函数匹配时允许 layer 自身 callsite 兜底。
static AliasMustKillAnchorPick selectMustKillAnchorInstForLayer(
    const AliasActualInLayer &L, const AliasActualInCtx *MatchedCtx,
    ArrayRef<AliasActualInCtx> ExpectedChain, const Function *FrontierFunc,
    const Instruction *RootFreeAnchorInst,
    const Instruction *RootNearestLoadInst) {
  AliasMustKillAnchorPick P;

  if (MatchedCtx && FrontierFunc) {
    const AliasActualInCtx *BestDeeperCtx = nullptr;
    unsigned BestDepth = std::numeric_limits<unsigned>::max();
    for (const AliasActualInCtx &C : ExpectedChain) {
      if (C.Depth <= MatchedCtx->Depth || !C.Call)
        continue;
      const Instruction *CI = static_cast<const Instruction *>(C.Call);
      if (!CI || CI->getFunction() != FrontierFunc)
        continue;
      if (!BestDeeperCtx || C.Depth < BestDepth) {
        BestDeeperCtx = &C;
        BestDepth = C.Depth;
      }
    }
    if (BestDeeperCtx) {
      P.Inst = static_cast<const Instruction *>(BestDeeperCtx->Call);
      P.Kind = "deeper-actualin-call";
      P.RefCtx = BestDeeperCtx;
      return P;
    }
  }

  if (RootFreeAnchorInst &&
      (!FrontierFunc || RootFreeAnchorInst->getFunction() == FrontierFunc)) {
    P.Inst = RootFreeAnchorInst;
    P.Kind = "root-free";
    return P;
  }

  if (RootNearestLoadInst &&
      (!FrontierFunc || RootNearestLoadInst->getFunction() == FrontierFunc)) {
    P.Inst = RootNearestLoadInst;
    P.Kind = "root-load";
    return P;
  }

  if (L.Call) {
    const Instruction *LI = static_cast<const Instruction *>(L.Call);
    if (LI && (!FrontierFunc || LI->getFunction() == FrontierFunc)) {
      P.Inst = LI;
      P.Kind = "layer-call-fallback";
      return P;
    }
  }

  return P;
}

// 中文注释：从 actualin/actualout 节点提取“节点函数 + callsite 指令”。
// 说明：cs 函数也会进入输出链，满足“in/out 节点里的 cs 函数也要算上”。
static const Function *getAliasInOutNodeFunc(const SVF::SVFGNode *N) {
  if (!N)
    return nullptr;
  if (const auto *AI = dyn_cast<SVF::ActualINSVFGNode>(N)) {
    const SVF::SVFFunction *SF = AI->getFun();
    return SF ? SF->getLLVMFun() : nullptr;
  }
  if (const auto *AO = dyn_cast<SVF::ActualOUTSVFGNode>(N)) {
    const SVF::SVFFunction *SF = AO->getFun();
    return SF ? SF->getLLVMFun() : nullptr;
  }
  return nullptr;
}

static const CallBase *getAliasInOutNodeCall(const SVF::SVFGNode *N) {
  if (!N)
    return nullptr;
  if (const auto *AI = dyn_cast<SVF::ActualINSVFGNode>(N)) {
    return dyn_cast_or_null<CallBase>(getCallInstFromCallSite(AI->getCallSite()));
  }
  if (const auto *AO = dyn_cast<SVF::ActualOUTSVFGNode>(N)) {
    return dyn_cast_or_null<CallBase>(getCallInstFromCallSite(AO->getCallSite()));
  }
  return nullptr;
}

// 中文注释：从 actualout seed 前向递归收集调用链。
// 约束：
// 1) 仅收集 actualin/actualout（以及其 cs）产生的调用链信息；
// 2) 遇到 formalin 立即截断该分支，不跨 formalin 继续；
// 3) 仅保存节点 ID 与调用链，不缓存 SVFG 节点对象。
static void collectAliasReachableCallChainsFromActualOutSeed(
    SVF::NodeID ActualOutSeed, SVF::SVFG *Svfg,
    llvm::SmallVectorImpl<AliasXProcCallChain> &OutChains,
    llvm::SmallVectorImpl<SVF::NodeID> &OutFormalOutNodeIds,
    llvm::SmallVectorImpl<SVF::NodeID> &OutActualOutNodeIds,
    llvm::SmallVectorImpl<SVF::NodeID> &OutActualInNodeIds) {
  if (!Svfg || ActualOutSeed == kInvalidSVFGNodeId ||
      !Svfg->hasSVFGNode(ActualOutSeed))
    return;

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxHop = 64;
  llvm::SmallVector<WorkItem, 128> WL;
  DenseSet<SVF::NodeID> Visited;
  DenseMap<SVF::NodeID, SVF::NodeID> Pred;
  llvm::SmallVector<SVF::NodeID, 64> Targets;
  DenseSet<SVF::NodeID> TargetDedup;

  WL.push_back({ActualOutSeed, 0});
  Visited.insert(ActualOutSeed);
  Pred[ActualOutSeed] = kInvalidSVFGNodeId;

  size_t Head = 0;
  while (Head < WL.size()) {
    const WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxHop)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    if (isa<SVF::FormalOUTSVFGNode>(Cur))
      appendNodeIdUnique(OutFormalOutNodeIds, It.NodeId);
    if (isa<SVF::ActualOUTSVFGNode>(Cur)) {
      appendNodeIdUnique(OutActualOutNodeIds, It.NodeId);
      if (TargetDedup.insert(It.NodeId).second)
        Targets.push_back(It.NodeId);
    }
    if (isa<SVF::ActualINSVFGNode>(Cur)) {
      appendNodeIdUnique(OutActualInNodeIds, It.NodeId);
      if (TargetDedup.insert(It.NodeId).second)
        Targets.push_back(It.NodeId);
    }

    // 中文注释：不跨过 formalin，避免把其它值流分支的上下文混入当前链。
    if (It.NodeId != ActualOutSeed && isa<SVF::FormalINSVFGNode>(Cur))
      continue;

    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst)
        continue;
      if (isa<SVF::FormalINSVFGNode>(Dst))
        continue;
      if (!(isAliasXProcCoreNode(Dst) || isAliasBridgeStmtNode(Dst)))
        continue;
      const SVF::NodeID Did = Dst->getId();
      if (!Visited.insert(Did).second)
        continue;
      Pred[Did] = It.NodeId;
      WL.push_back({Did, It.Depth + 1});
    }
  }

  for (SVF::NodeID Tgt : Targets) {
    llvm::SmallVector<SVF::NodeID, 32> RevNodes;
    SVF::NodeID Cur = Tgt;
    while (Cur != kInvalidSVFGNodeId) {
      RevNodes.push_back(Cur);
      auto PI = Pred.find(Cur);
      if (PI == Pred.end())
        break;
      Cur = PI->second;
    }
    std::reverse(RevNodes.begin(), RevNodes.end());

    AliasXProcCallChain Chain;
    for (SVF::NodeID Nid : RevNodes) {
      if (!Svfg->hasSVFGNode(Nid))
        continue;
      const SVF::SVFGNode *N = Svfg->getSVFGNode(Nid);
      if (!N)
        continue;
      if (isa<SVF::FormalOUTSVFGNode>(N))
        appendNodeIdUnique(Chain.FormalOutNodeIds, Nid);
      if (isa<SVF::ActualOUTSVFGNode>(N))
        appendNodeIdUnique(Chain.ActualOutNodeIds, Nid);
      if (isa<SVF::ActualINSVFGNode>(N))
        appendNodeIdUnique(Chain.ActualInNodeIds, Nid);
      if (isa<SVF::IntraMSSAPHISVFGNode>(N) || isa<SVF::InterMSSAPHISVFGNode>(N))
        appendNodeIdUnique(Chain.MSSAPhiNodeIds, Nid);

      const Function *NodeFunc = getAliasInOutNodeFunc(N);
      if (NodeFunc &&
          (Chain.FuncPath.empty() || Chain.FuncPath.back() != NodeFunc))
        Chain.FuncPath.push_back(NodeFunc);

      const CallBase *CB = getAliasInOutNodeCall(N);
      if (CB) {
        if (Chain.Calls.empty() || Chain.Calls.back() != CB)
          Chain.Calls.push_back(CB);
        const Function *CSFunc = CB->getFunction();
        if (CSFunc &&
            (Chain.FuncPath.empty() || Chain.FuncPath.back() != CSFunc))
          Chain.FuncPath.push_back(CSFunc);
        const Function *CalleeF = resolveDirectCalleeFromCallsite(CB);
        if (CalleeF &&
            (Chain.FuncPath.empty() || Chain.FuncPath.back() != CalleeF))
          Chain.FuncPath.push_back(CalleeF);
      }
    }
    appendAliasXProcCallChainUnique(OutChains, Chain);
  }
}

// 中文注释：在指定函数内选择 must-kill 锚点，优先后向链中“最深且位于该函数”的 callsite。
static const Instruction *selectMustKillAnchorInstForFunction(
    ArrayRef<AliasActualInCtx> ExpectedChain, const Function *F,
    const Instruction *RootFreeAnchorInst, const Instruction *RootNearestLoadInst,
    const AliasActualInCtx **OutPickedCtx = nullptr) {
  if (OutPickedCtx)
    *OutPickedCtx = nullptr;
  if (F) {
    for (const AliasActualInCtx &C : ExpectedChain) {
      if (!C.Call)
        continue;
      const Instruction *CI = static_cast<const Instruction *>(C.Call);
      if (!CI || CI->getFunction() != F)
        continue;
      if (OutPickedCtx)
        *OutPickedCtx = &C;
      return CI;
    }
  }
  if (RootFreeAnchorInst && (!F || RootFreeAnchorInst->getFunction() == F))
    return RootFreeAnchorInst;
  if (RootNearestLoadInst && (!F || RootNearestLoadInst->getFunction() == F))
    return RootNearestLoadInst;
  return nullptr;
}

// 中文注释：把 frontier 语义收敛到指定函数内，避免跨函数节点干扰浅层裁决。
static AliasFrontierSemantics filterAliasSemanticsByFunction(
    const AliasFrontierSemantics &In, const Function *F) {
  if (!F)
    return In;
  AliasFrontierSemantics Out;
  Out.HasControlOnlyLoad = In.HasControlOnlyLoad;
  for (const Instruction *I : In.UseInsts) {
    if (I && I->getFunction() == F) {
      Out.HasUse = true;
      Out.UseInsts.push_back(I);
    }
  }
  for (const Instruction *I : In.ValStoreInsts) {
    if (I && I->getFunction() == F) {
      Out.HasValStore = true;
      Out.ValStoreInsts.push_back(I);
    }
  }
  for (const StoreInst *SI : In.KillStores) {
    if (SI && SI->getFunction() == F) {
      Out.HasKillCandidate = true;
      Out.KillStores.push_back(SI);
    }
  }
  for (const Instruction *I : In.DeallocInsts) {
    if (I && I->getFunction() == F) {
      Out.HasDeallocCall = true;
      Out.DeallocInsts.push_back(I);
    }
  }
  return Out;
}

// 中文注释：origin 所在函数内浅层裁决（兜底路径）。
// 用于“无 actualout seed / 无 valstore 候选”时仍可在 start-store 函数内判 use/kill。
static bool evaluateAliasRiskFromStartStoreLocalShallow(
    SVF::NodeID StartStoreId, const Function *DefFunc,
    ArrayRef<AliasActualInCtx> ExpectedChain, const Instruction *RootFreeAnchorInst,
    const Instruction *RootNearestLoadInst, bool OnlySecondFreeMode,
    SVF::SVFG *Svfg,
    AliasXProcRiskVerdict &OutVerdict) {
  if (!Svfg || StartStoreId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(StartStoreId))
    return false;

  AliasFrontierSemantics Raw = analyzeAliasFrontierSemantics(StartStoreId, Svfg);
  AliasFrontierSemantics S = filterAliasSemanticsByFunction(Raw, DefFunc);
  if (!S.HasUse && !S.HasValStore)
    return false;

  const AliasActualInCtx *PickedCtx = nullptr;
  const Instruction *AnchorInst = selectMustKillAnchorInstForFunction(
      ExpectedChain, DefFunc, RootFreeAnchorInst, RootNearestLoadInst,
      &PickedCtx);
  AliasMustKillResult MK;
  errs() << "[DPPRule15] aliasxproc.local-shallow"
         << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
         << " func=" << (DefFunc ? DefFunc->getName() : StringRef("<null>"))
         << " secondfree_mode=" << (OnlySecondFreeMode ? 1 : 0)
         << " use=" << (S.HasUse ? 1 : 0)
         << " valstore=" << (S.HasValStore ? 1 : 0)
         << " killcand=" << (S.HasKillCandidate ? 1 : 0)
         << " dealloc=" << (S.HasDeallocCall ? 1 : 0)
         << " mustkill=" << (MK.MustKill ? 1 : 0)
         << " anchor=";
  if (AnchorInst)
    errs() << *AnchorInst;
  else
    errs() << "<null>";
  errs() << "\n";

  // 中文注释：无锚点时无法进行“free->kill/use”的时序裁决。
  // 按用户要求此场景直接视为安全，不以 use/valstore 触发风险。
  if (!AnchorInst) {
    errs() << "[DPPRule15] aliasxproc.local-shallow.skip"
           << " reason=no-anchor"
           << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
           << " func=" << (DefFunc ? DefFunc->getName() : StringRef("<null>"))
           << "\n";
    return false;
  }

  llvm::SmallVector<const Instruction *, 16> Blocking;
  Blocking.append(S.UseInsts.begin(), S.UseInsts.end());
  Blocking.append(S.ValStoreInsts.begin(), S.ValStoreInsts.end());
  MK = checkAliasMustKillFromCallsite(AnchorInst, S.KillStores, Blocking);

  if (OnlySecondFreeMode) {
    const Instruction *SecondFree = nullptr;
    const bool HitSecondFree = checkSecondFreeBeforeKillFromCallsite(
        AnchorInst, S.DeallocInsts, S.KillStores, SecondFree);
    errs() << "[DPPRule15] aliasxproc.local-shallow.secondfree"
           << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
           << " hit=" << (HitSecondFree ? 1 : 0)
           << " second_free=";
    if (SecondFree)
      errs() << *SecondFree;
    else
      errs() << "<null>";
    errs() << "\n";
    if (!HitSecondFree)
      return false;
    OutVerdict.Triggered = true;
    if (!OutVerdict.EvidenceInst)
      OutVerdict.EvidenceInst = SecondFree;
    appendFuncUnique(OutVerdict.TraceFuncs, DefFunc);
    if (PickedCtx && PickedCtx->Call)
      appendCallUnique(OutVerdict.TraceCalls, PickedCtx->Call);
    appendNodeIdUnique(OutVerdict.OriginStoreNodeIds, StartStoreId);
    if (PickedCtx)
      appendNodeIdUnique(OutVerdict.ActualInNodeIds, PickedCtx->ActualInId);
    return true;
  }

  if ((S.HasUse || S.HasValStore) && !MK.MustKill) {
    OutVerdict.Triggered = true;
    OutVerdict.HasSplitValStore |= S.HasValStore;
    if (!OutVerdict.EvidenceInst) {
      OutVerdict.EvidenceInst = !S.UseInsts.empty()
                                    ? S.UseInsts.front()
                                    : (!S.ValStoreInsts.empty()
                                           ? S.ValStoreInsts.front()
                                           : nullptr);
    }
    appendFuncUnique(OutVerdict.TraceFuncs, DefFunc);
    if (PickedCtx && PickedCtx->Call)
      appendCallUnique(OutVerdict.TraceCalls, PickedCtx->Call);
    appendNodeIdUnique(OutVerdict.OriginStoreNodeIds, StartStoreId);
    if (PickedCtx)
      appendNodeIdUnique(OutVerdict.ActualInNodeIds, PickedCtx->ActualInId);
    return true;
  }
  return false;
}

// 中文注释：direct-consume 路径。
// 当后向链能到 actualin/formalin，但没有 actualout seed 时，直接在最深层做 use/kill 裁决。
static bool evaluateAliasRiskDirectFromExpectedChain(
    ArrayRef<AliasActualInCtx> ExpectedChain, SVF::SVFG *Svfg,
    const Instruction *RootFreeAnchorInst, const Instruction *RootNearestLoadInst,
    bool OnlySecondFreeMode,
    AliasXProcRiskVerdict &OutVerdict) {
  if (!Svfg || ExpectedChain.empty())
    return false;

  for (size_t Idx = 0; Idx < ExpectedChain.size(); ++Idx) {
    const AliasActualInCtx &Ctx = ExpectedChain[Idx];
    if (Ctx.ActualInId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(Ctx.ActualInId))
      continue;

    llvm::SmallVector<SVF::NodeID, 4> FormalIns;
    collectFormalInFrontiersFromActualIn(Ctx.ActualInId, Svfg, FormalIns);
    if (FormalIns.empty())
      FormalIns.push_back(kInvalidSVFGNodeId);

    for (SVF::NodeID Fid : FormalIns) {
      const SVF::NodeID FrontierId =
          (Fid == kInvalidSVFGNodeId) ? Ctx.ActualInId : Fid;
      AliasFrontierSemantics S = analyzeAliasFrontierSemantics(FrontierId, Svfg);

      const Function *FrontierFunc = Ctx.Func;
      if (Fid != kInvalidSVFGNodeId && Svfg->hasSVFGNode(Fid)) {
        if (const auto *FIN =
                dyn_cast_or_null<SVF::FormalINSVFGNode>(Svfg->getSVFGNode(Fid))) {
          const SVF::SVFFunction *SF = FIN->getFun();
          if (SF)
            FrontierFunc = SF->getLLVMFun();
        }
      }

      AliasActualInLayer L;
      L.ActualInId = Ctx.ActualInId;
      L.FormalInId = (Fid == kInvalidSVFGNodeId) ? kInvalidSVFGNodeId : Fid;
      L.Call = Ctx.Call;
      L.Func = Ctx.Func;
      L.ChainIndex = static_cast<int>(Idx);
      const AliasMustKillAnchorPick AnchorPick = selectMustKillAnchorInstForLayer(
          L, &Ctx, ExpectedChain, FrontierFunc, RootFreeAnchorInst,
          RootNearestLoadInst);

      llvm::SmallVector<const Instruction *, 16> Blocking;
      Blocking.append(S.UseInsts.begin(), S.UseInsts.end());
      Blocking.append(S.ValStoreInsts.begin(), S.ValStoreInsts.end());
      AliasMustKillResult MK =
          checkAliasMustKillFromCallsite(AnchorPick.Inst, S.KillStores, Blocking);
      errs() << "[DPPRule15] aliasxproc.direct.layer"
             << " actualin=" << static_cast<uint64_t>(Ctx.ActualInId)
             << " formalin=" << static_cast<uint64_t>(Fid)
             << " secondfree_mode=" << (OnlySecondFreeMode ? 1 : 0)
             << " use=" << (S.HasUse ? 1 : 0)
             << " valstore=" << (S.HasValStore ? 1 : 0)
             << " killcand=" << (S.HasKillCandidate ? 1 : 0)
             << " dealloc=" << (S.HasDeallocCall ? 1 : 0)
             << " mustkill=" << (MK.MustKill ? 1 : 0)
             << " anchor_kind=" << AnchorPick.Kind
             << " anchor=";
      if (AnchorPick.Inst)
        errs() << *AnchorPick.Inst;
      else
        errs() << "<null>";
      errs() << "\n";

      // 中文注释：无锚点时无法证明时序关系，按“安全兜底”跳过本层。
      if (!AnchorPick.Inst) {
        errs() << "[DPPRule15] aliasxproc.direct.skip"
               << " reason=no-anchor"
               << " actualin=" << static_cast<uint64_t>(Ctx.ActualInId)
               << " formalin=" << static_cast<uint64_t>(Fid) << "\n";
        continue;
      }

      if (OnlySecondFreeMode) {
        const Instruction *SecondFree = nullptr;
        const bool HitSecondFree = checkSecondFreeBeforeKillFromCallsite(
            AnchorPick.Inst, S.DeallocInsts, S.KillStores, SecondFree);
        errs() << "[DPPRule15] aliasxproc.direct.secondfree"
               << " actualin=" << static_cast<uint64_t>(Ctx.ActualInId)
               << " formalin=" << static_cast<uint64_t>(Fid)
               << " hit=" << (HitSecondFree ? 1 : 0)
               << " second_free=";
        if (SecondFree)
          errs() << *SecondFree;
        else
          errs() << "<null>";
        errs() << "\n";
        if (HitSecondFree) {
          OutVerdict.Triggered = true;
          if (!OutVerdict.EvidenceInst)
            OutVerdict.EvidenceInst = SecondFree;
          appendNodeIdUnique(OutVerdict.ActualInNodeIds, Ctx.ActualInId);
          if (Fid != kInvalidSVFGNodeId)
            appendNodeIdUnique(OutVerdict.FormalInNodeIds, Fid);
          appendFuncUnique(OutVerdict.TraceFuncs, FrontierFunc);
          appendCallUnique(OutVerdict.TraceCalls, Ctx.Call);
          return true;
        }
        continue;
      }

      if ((S.HasUse || S.HasValStore) && !MK.MustKill) {
        OutVerdict.Triggered = true;
        OutVerdict.HasSplitValStore |= S.HasValStore;
        if (!OutVerdict.EvidenceInst) {
          OutVerdict.EvidenceInst = !S.UseInsts.empty()
                                        ? S.UseInsts.front()
                                        : (!S.ValStoreInsts.empty()
                                               ? S.ValStoreInsts.front()
                                               : nullptr);
        }
        appendNodeIdUnique(OutVerdict.ActualInNodeIds, Ctx.ActualInId);
        if (Fid != kInvalidSVFGNodeId)
          appendNodeIdUnique(OutVerdict.FormalInNodeIds, Fid);
        appendFuncUnique(OutVerdict.TraceFuncs, FrontierFunc);
        appendCallUnique(OutVerdict.TraceCalls, Ctx.Call);
        return true;
      }
    }
  }
  return false;
}

static bool evaluateAliasRiskFromCandidateDeepestFirst(
    const AliasValStoreCandidate &Cand, ArrayRef<AliasActualInCtx> ExpectedChain,
    const Instruction *RootFreeAnchorInst, const Instruction *RootNearestLoadInst,
    SVF::SVFG *Svfg, AliasXProcRiskVerdict &OutVerdict) {
  if (!Svfg || Cand.ActualOutSeeds.empty())
    return false;

  for (SVF::NodeID AOSeed : Cand.ActualOutSeeds) {
    AliasXProcRiskVerdict SeedVerdict;
    llvm::SmallVector<AliasActualInLayer, 16> Layers;
    collectActualInLayersFromActualOutSeed(AOSeed, ExpectedChain, Svfg, Layers);
    llvm::sort(Layers, [](const AliasActualInLayer &A, const AliasActualInLayer &B) {
      if (A.ChainIndex != B.ChainIndex)
        return A.ChainIndex < B.ChainIndex;
      return A.BfsDepth < B.BfsDepth;
    });

    auto markSeedRisk = [&](AliasXProcRiskVerdict &V, const Instruction *Evidence,
                            const Function *F, const CallBase *CB,
                            SVF::NodeID ActualInId, SVF::NodeID FormalInId) {
      V.Triggered = true;
      V.HasSplitValStore |= Cand.HasValStore;
      V.HasReachableActualOut = true;
      if (!V.EvidenceInst)
        V.EvidenceInst = Evidence ? Evidence : Cand.FirstValStoreInst;
      // 中文注释：收集从 seed actualout 前向可达的 in/out 调用链，
      // 作为最终 use.path 的补充链路信息（含 cs 函数）。
      llvm::SmallVector<AliasXProcCallChain, 8> ReachChains;
      llvm::SmallVector<SVF::NodeID, 8> ReachFormalOuts;
      llvm::SmallVector<SVF::NodeID, 8> ReachActualOuts;
      llvm::SmallVector<SVF::NodeID, 8> ReachActualIns;
      collectAliasReachableCallChainsFromActualOutSeed(
          AOSeed, Svfg, ReachChains, ReachFormalOuts, ReachActualOuts,
          ReachActualIns);
      // 中文注释：每条前向链以 origin 所在函数作为前缀，保留 manager_init 等来源上下文。
      for (AliasXProcCallChain &C : ReachChains) {
        if (Cand.DefFunc &&
            (C.FuncPath.empty() || C.FuncPath.front() != Cand.DefFunc))
          C.FuncPath.insert(C.FuncPath.begin(), Cand.DefFunc);
      }
      for (const AliasXProcCallChain &C : ReachChains) {
        appendAliasXProcCallChainUnique(V.ReachableCallChains, C);
        for (const Function *CF : C.FuncPath)
          appendFuncUnique(V.TraceFuncs, CF);
        for (const CallBase *CC : C.Calls)
          appendCallUnique(V.TraceCalls, CC);
      }
      for (SVF::NodeID FOutId : ReachFormalOuts)
        appendNodeIdUnique(V.FormalOutNodeIds, FOutId);
      for (SVF::NodeID AOutId : ReachActualOuts)
        appendNodeIdUnique(V.ActualOutNodeIds, AOutId);
      for (SVF::NodeID AInId : ReachActualIns)
        appendNodeIdUnique(V.ActualInNodeIds, AInId);
      // 回退：当 seed 未收集出调用链时，保留本层证据函数/调用点。
      if (V.TraceFuncs.empty())
        appendFuncUnique(V.TraceFuncs, F ? F : Cand.DefFunc);
      if (V.TraceCalls.empty())
        appendCallUnique(V.TraceCalls, CB);
      if (Cand.StartStoreId != kInvalidSVFGNodeId)
        appendNodeIdUnique(V.OriginStoreNodeIds, Cand.StartStoreId);
      appendNodeIdUnique(V.ActualOutNodeIds, AOSeed);
      appendNodeIdUnique(V.ActualInNodeIds, ActualInId);
      appendNodeIdUnique(V.FormalInNodeIds, FormalInId);
    };

    if (Layers.empty()) {
      if (!ExpectedChain.empty()) {
        errs() << "[DPPRule15] aliasxproc.seed.skip"
               << " reason=no-expected-layer"
               << " seed=" << static_cast<uint64_t>(AOSeed) << "\n";
        continue;
      }
      // 中文注释：按用户要求禁用 candidate 的 fallback 裁决。
      // 保留原代码结构与注释，避免后续改动误删除历史逻辑。
      errs() << "[DPPRule15] aliasxproc.seed.skip"
             << " reason=fallback-disabled"
             << " seed=" << static_cast<uint64_t>(AOSeed) << "\n";
      continue;
#if 0
      // fallback：仅在没有期望链时，才对 actualout 本地语义做裁决。
      AliasFrontierSemantics S = analyzeAliasFrontierSemantics(AOSeed, Svfg);
      llvm::SmallVector<const Instruction *, 16> Blocking;
      Blocking.append(S.UseInsts.begin(), S.UseInsts.end());
      Blocking.append(S.ValStoreInsts.begin(), S.ValStoreInsts.end());
      const Instruction *CallI = getCallInstFromActualOutSeed(AOSeed, Svfg);
      // 中文注释：candidate fallback 无锚点时不做风险触发，避免 anchor=null 误报。
      if (!CallI) {
        errs() << "[DPPRule15] aliasxproc.seed.skip"
               << " reason=no-anchor"
               << " seed=" << static_cast<uint64_t>(AOSeed) << "\n";
        continue;
      }
      AliasMustKillResult MK =
          checkAliasMustKillFromCallsite(CallI, S.KillStores, Blocking);
      errs() << "[DPPRule15] aliasxproc.seed.fallback"
             << " seed=" << static_cast<uint64_t>(AOSeed)
             << " use=" << (S.HasUse ? 1 : 0)
             << " valstore=" << (S.HasValStore ? 1 : 0)
             << " killcand=" << (S.HasKillCandidate ? 1 : 0)
             << " mustkill=" << (MK.MustKill ? 1 : 0) << "\n";
      if ((S.HasUse || S.HasValStore) && !MK.MustKill) {
        const Instruction *Ev = !S.UseInsts.empty()
                                    ? S.UseInsts.front()
                                    : (!S.ValStoreInsts.empty()
                                           ? S.ValStoreInsts.front()
                                           : Cand.FirstValStoreInst);
        markSeedRisk(SeedVerdict, Ev, CallI ? CallI->getFunction() : Cand.DefFunc,
                     dyn_cast_or_null<CallBase>(CallI), kInvalidSVFGNodeId,
                     kInvalidSVFGNodeId);
        mergeAliasXProcRiskVerdict(SeedVerdict, OutVerdict);
        return true;
      }
      continue;
#endif
    }

    for (const AliasActualInLayer &L : Layers) {
      const SVF::NodeID FrontierId =
          (L.FormalInId != kInvalidSVFGNodeId) ? L.FormalInId : AOSeed;
      AliasFrontierSemantics S = analyzeAliasFrontierSemantics(FrontierId, Svfg);

      llvm::SmallVector<const Instruction *, 16> Blocking;
      Blocking.append(S.UseInsts.begin(), S.UseInsts.end());
      Blocking.append(S.ValStoreInsts.begin(), S.ValStoreInsts.end());
      const AliasActualInCtx *MatchedCtx =
          (L.ChainIndex >= 0 && static_cast<size_t>(L.ChainIndex) < ExpectedChain.size())
              ? &ExpectedChain[static_cast<size_t>(L.ChainIndex)]
              : nullptr;
      const Function *FrontierFunc = nullptr;
      if (L.FormalInId != kInvalidSVFGNodeId && Svfg &&
          Svfg->hasSVFGNode(L.FormalInId)) {
        if (const auto *FIN =
                dyn_cast_or_null<SVF::FormalINSVFGNode>(Svfg->getSVFGNode(L.FormalInId))) {
          const SVF::SVFFunction *SF = FIN->getFun();
          FrontierFunc = SF ? SF->getLLVMFun() : nullptr;
        }
      }
      if (!FrontierFunc)
        FrontierFunc = L.Func;
      const AliasMustKillAnchorPick AnchorPick = selectMustKillAnchorInstForLayer(
          L, MatchedCtx, ExpectedChain, FrontierFunc, RootFreeAnchorInst,
          RootNearestLoadInst);
      errs() << "[DPPRule15] aliasxproc.mustkill.anchor"
             << " seed=" << static_cast<uint64_t>(AOSeed)
             << " actualin=" << static_cast<uint64_t>(L.ActualInId)
             << " formalin=" << static_cast<uint64_t>(L.FormalInId)
             << " chain=" << L.ChainIndex
             << " matched_depth=" << (MatchedCtx ? MatchedCtx->Depth : 0)
             << " chosen_kind=" << AnchorPick.Kind
             << " frontier_func="
             << (FrontierFunc ? FrontierFunc->getName() : StringRef("<null>"))
             << " chosen_inst=";
      if (AnchorPick.Inst)
        errs() << *AnchorPick.Inst;
      else
        errs() << "<null>";
      errs() << " deeper_actualin="
             << static_cast<uint64_t>(AnchorPick.RefCtx
                                          ? AnchorPick.RefCtx->ActualInId
                                          : kInvalidSVFGNodeId)
             << "\n";
      AliasMustKillResult MK =
          checkAliasMustKillFromCallsite(AnchorPick.Inst, S.KillStores, Blocking);
      // 日志：层裁决入口，展示当前 formalin 与“后向链匹配到哪个 actualin”。
      errs() << "[DPPRule15] aliasxproc.layer.enter"
             << " seed=" << static_cast<uint64_t>(AOSeed)
             << " frontier=" << static_cast<uint64_t>(FrontierId)
             << " actualin=" << static_cast<uint64_t>(L.ActualInId)
             << " formalin=" << static_cast<uint64_t>(L.FormalInId)
             << " matched_backward_actualin="
             << static_cast<uint64_t>(MatchedCtx ? MatchedCtx->ActualInId
                                                 : kInvalidSVFGNodeId)
             << " chain=" << L.ChainIndex
             << " call_inst=";
      if (AnchorPick.Inst)
        errs() << *AnchorPick.Inst;
      else
        errs() << "<null>";
      errs() << "\n";
      errs() << "[DPPRule15] aliasxproc.layer"
             << " seed=" << static_cast<uint64_t>(AOSeed)
             << " actualin=" << static_cast<uint64_t>(L.ActualInId)
             << " formalin=" << static_cast<uint64_t>(L.FormalInId)
             << " chain=" << L.ChainIndex
             << " bfs=" << L.BfsDepth
             << " use=" << (S.HasUse ? 1 : 0)
             << " valstore=" << (S.HasValStore ? 1 : 0)
             << " killcand=" << (S.HasKillCandidate ? 1 : 0)
             << " mustkill=" << (MK.MustKill ? 1 : 0) << "\n";

      // 中文注释：分层裁决无锚点时直接跳过，不用 use/valstore 触发风险。
      if (!AnchorPick.Inst) {
        errs() << "[DPPRule15] aliasxproc.layer.skip"
               << " reason=no-anchor"
               << " seed=" << static_cast<uint64_t>(AOSeed)
               << " actualin=" << static_cast<uint64_t>(L.ActualInId)
               << " formalin=" << static_cast<uint64_t>(L.FormalInId)
               << " chain=" << L.ChainIndex << "\n";
        continue;
      }

      // 规则：存在 use/传播（valstore）且不满足 must-kill，则判风险。
      if ((S.HasUse || S.HasValStore) && !MK.MustKill) {
        const Instruction *Ev = !S.UseInsts.empty()
                                    ? S.UseInsts.front()
                                    : (!S.ValStoreInsts.empty()
                                           ? S.ValStoreInsts.front()
                                           : Cand.FirstValStoreInst);
        markSeedRisk(SeedVerdict, Ev, L.Func, L.Call, L.ActualInId, L.FormalInId);
        mergeAliasXProcRiskVerdict(SeedVerdict, OutVerdict);
        return true;
      }

      // 最深层只有控制用途时，继续回退浅层；不在此处直接判风险。
      if (S.HasControlOnlyLoad && !S.HasUse && !S.HasValStore)
        continue;
    }
  }

  return false;
}

// 中文注释：R3/R4 前向裁决目标类型（到 actualout 或 actualin）。
enum class AliasForwardTargetKind : uint8_t {
  ToActualOut = 0,
  ToActualIn = 1
};
// 中文注释：前置声明，避免 R3/R4 在调用点“先调用后定义”。
static bool evaluateForwardUseKillFromOriginTarget(
    SVF::NodeID StartNodeId, const AliasOrigin &Origin, const Function *DefFunc,
    AliasForwardTargetKind TargetKind, SVF::SVFG *Svfg,
    AliasXProcRiskVerdict &OutVerdict);

// 在“单个 origin（store 或 mssaphi 关联 stores）”上做候选触发+最深层精细裁决。
static bool evaluateAliasXProcRiskFromOrigin(
    const AliasOrigin &Origin, const Function *FallbackFunc, SVF::SVFG *Svfg,
    ArrayRef<AliasActualInCtx> ExpectedChain,
    const Instruction *RootFreeAnchorInst, const Instruction *RootNearestLoadInst,
    bool OnlySecondFreeMode, bool EnableForwardInOutRisk,
    AliasXProcRiskVerdict &OutVerdict,
    bool *OutAbortOnConstStartStore = nullptr) {
  if (OutAbortOnConstStartStore)
    *OutAbortOnConstStartStore = false;
  if (!Svfg || Origin.OriginNodeId == kInvalidSVFGNodeId ||
      !Svfg->hasSVFGNode(Origin.OriginNodeId))
    return false;

  llvm::SmallVector<SVF::NodeID, 8> StartStoreIds;
  if (Origin.Kind == AliasOriginKind::Store) {
    StartStoreIds.push_back(Origin.OriginNodeId);
  } else {
    StartStoreIds.append(Origin.RelatedStoreNodeIds.begin(),
                         Origin.RelatedStoreNodeIds.end());
  }
  if (StartStoreIds.empty())
    return false;

  bool R34Checked = false;
  for (SVF::NodeID StartStoreId : StartStoreIds) {
    if (StartStoreId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(StartStoreId))
      continue;
    const SVF::SVFGNode *DefNode = Svfg->getSVFGNode(StartStoreId);
    if (!DefNode)
      continue;
    const Instruction *DefInst = getStmtInstExact(DefNode);
    const Function *DefFunc = DefInst ? DefInst->getFunction() : FallbackFunc;
    if (!DefFunc)
      continue;
    // 中文注释：跨过程 aliasxproc 的 start-store 若写入常量/null，视为初始空值，
    // 不再继续做“被释放指针”的跨过程扩展，避免无意义误报。
    if (const auto *SI = dyn_cast_or_null<StoreInst>(DefInst)) {
      const Value *SV = stripSlotCasts(SI->getValueOperand());
      if (!SV)
        SV = SI->getValueOperand();
      if (isa_and_nonnull<Constant>(SV)) {
        errs() << "[DPPRule15] aliasxproc.origin.skip"
               << " reason=start-store-const-or-null"
               << " func="
               << (DefFunc ? DefFunc->getName() : StringRef("<null>"))
               << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
               << " store=" << *SI << "\n";
        // 中文注释：用户要求只要出现该 skip，就终止本锚点后续 aliasxproc。
        if (OutAbortOnConstStartStore)
          *OutAbortOnConstStartStore = true;
        return false;
      }
    }

    StepsList Tmp;
    collectForwardStepsFromDefOrigin(DefNode, DefFunc, Svfg, Tmp);
    bool HasValStoreStepFlag = false;
    for (const StepsEntry &E : Tmp) {
      if (hasValStoreStep(E.Steps)) {
        HasValStoreStepFlag = true;
        break;
      }
    }
    bool CandidateUsable = false;
    if (HasValStoreStepFlag) {
      AliasValStoreCandidate Cand;
      collectValStoreCandidateFromStartStore(StartStoreId, DefInst, DefFunc, Svfg,
                                             Cand);
      if (Cand.HasValStore && !Cand.ActualOutSeeds.empty()) {
        CandidateUsable = true;
        errs() << "[DPPRule15] aliasxproc.candidate"
               << " func=" << (DefFunc ? DefFunc->getName() : StringRef("<null>"))
               << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
               << " actualout_seeds=" << Cand.ActualOutSeeds.size()
               << " has_valstore=" << (Cand.HasValStore ? 1 : 0)
               << " start_store_inst=";
        if (DefInst)
          errs() << *DefInst;
        else
          errs() << "<null>";
        errs() << " first_valstore_inst=";
        if (Cand.FirstValStoreInst)
          errs() << *Cand.FirstValStoreInst;
        else
          errs() << "<null>";
        errs() << "\n";

        if (evaluateAliasRiskFromCandidateDeepestFirst(
                Cand, ExpectedChain, RootFreeAnchorInst, RootNearestLoadInst, Svfg,
                OutVerdict))
          return true;
      }
    }

    // 中文注释：R3/R4 扩展。
    // 仅在“存在未 kill 的 free steps”门禁通过时启用，且每个 origin 仅执行一次。
    if (EnableForwardInOutRisk && !R34Checked && !OutVerdict.Triggered) {
      R34Checked = true;
      const SVF::NodeID R34StartNode =
          (Origin.Kind == AliasOriginKind::MSSAPhiWithStores)
              ? Origin.OriginNodeId
              : StartStoreId;
      bool HitRisk = false;
      HitRisk |= evaluateForwardUseKillFromOriginTarget(
          R34StartNode, Origin, DefFunc, AliasForwardTargetKind::ToActualOut,
          Svfg, OutVerdict);
      if (!HitRisk) {
        HitRisk |= evaluateForwardUseKillFromOriginTarget(
            R34StartNode, Origin, DefFunc, AliasForwardTargetKind::ToActualIn,
            Svfg, OutVerdict);
      }
      if (HitRisk)
        return true;
    }

    // 中文注释：按用户要求禁用 start-store 的 local-shallow 兜底裁决。
    // 保留原逻辑代码（见下方 #if 0）仅用于后续核对，不再执行。
    if (!CandidateUsable) {
      errs() << "[DPPRule15] aliasxproc.local-shallow.skip"
             << " reason=fallback-disabled"
             << " start_store_id=" << static_cast<uint64_t>(StartStoreId)
             << " func=" << (DefFunc ? DefFunc->getName() : StringRef("<null>"))
             << "\n";
    }
#if 0
    if (!CandidateUsable &&
        evaluateAliasRiskFromStartStoreLocalShallow(
            StartStoreId, DefFunc, ExpectedChain, RootFreeAnchorInst,
            RootNearestLoadInst, OnlySecondFreeMode, Svfg, OutVerdict))
      return true;
#endif
  }
  return false;
}

struct AliasXProcIndependentResult {
  bool HasStartAP = false;
  bool HasNearestLoad = false;
  // 中文注释：R1~R4 并列规则的启动/命中状态，互不依赖。
  bool R1Started = false;
  bool R2Started = false;
  bool R3Started = false;
  bool R4Started = false;
  bool R1Triggered = false;
  bool R2Triggered = false;
  bool R3Triggered = false;
  bool R4Triggered = false;
  // 中文注释：记录本次 alias-xproc 起始锚点（用于最深层匹配时的 must-kill CFG 起点）。
  const Instruction *RootFreeAnchorInst = nullptr;
  const Instruction *RootNearestLoadInst = nullptr;
  bool HasFormalinActualIn = false;
  unsigned FormalInCount = 0;
  unsigned SeedActualInCount = 0;
  unsigned ActualInCount = 0;
  unsigned ActualOutSeedCount = 0;
  unsigned ActualInOnlyOriginCount = 0;
  bool ActualInOnlyTriggered = false;
  unsigned OriginCount = 0;
  unsigned OriginStoreCount = 0;
  bool AbortByConstStartStore = false;
  bool AbortByNoStartStore = false;
  AliasXProcRiskVerdict Verdict;
};

// 从（虚拟）free 的 actualparm 入边，去 cast 后定位“最近 load”。
static bool findNearestLoadFromFreeActualParm(
    const SVF::ActualParmVFGNode *StartAP, SVF::SVFG *Svfg,
    SVF::NodeID &OutLoadNodeId) {
  OutLoadNodeId = kInvalidSVFGNodeId;
  if (!StartAP || !Svfg)
    return false;

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 10;
  llvm::SmallVector<WorkItem, 32> WL;
  DenseSet<SVF::NodeID> Visited;
  WL.push_back({StartAP->getId(), 0});
  Visited.insert(StartAP->getId());

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    const auto *Stmt = dyn_cast<SVF::StmtSVFGNode>(Cur);
    const Instruction *I = Stmt ? Stmt->getInst() : nullptr;
    if (I && isa<LoadInst>(I)) {
      OutLoadNodeId = It.NodeId;
      return true;
    }

    for (auto IE = Cur->InEdgeBegin(), IEnd = Cur->InEdgeEnd(); IE != IEnd;
         ++IE) {
      const SVF::SVFGEdge *E = *IE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Src = E->getSrcNode();
      if (!Src)
        continue;
      bool Accept = false;
      if (const auto *SStmt = dyn_cast<SVF::StmtSVFGNode>(Src)) {
        if (const Instruction *SI = SStmt->getInst()) {
          if (isa<CastInst>(SI) || isa<LoadInst>(SI))
            Accept = true;
        }
      }
      if (isa<SVF::ActualParmVFGNode>(Src))
        Accept = true;
      if (!Accept)
        continue;
      const SVF::NodeID Sid = Src->getId();
      if (!Visited.insert(Sid).second)
        continue;
      WL.push_back({Sid, It.Depth + 1});
    }
  }
  return false;
}

// 仅接受满足“load <- formalin <- actualin”的 formalin 起点。
static void collectFormalInSeedsFromNearestLoad(
    SVF::NodeID LoadNodeId, SVF::SVFG *Svfg,
    llvm::SmallVectorImpl<SVF::NodeID> &OutFormalInSeeds,
    llvm::SmallVectorImpl<AliasActualInCtx> &OutSeedActualInCtx) {
  OutFormalInSeeds.clear();
  OutSeedActualInCtx.clear();
  if (!Svfg || LoadNodeId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(LoadNodeId))
    return;
  const SVF::SVFGNode *LoadN = Svfg->getSVFGNode(LoadNodeId);
  if (!LoadN)
    return;

  DenseSet<SVF::NodeID> FormalDedup;
  DenseSet<SVF::NodeID> ActualInDedup;
  for (auto IE = LoadN->InEdgeBegin(), IEnd = LoadN->InEdgeEnd(); IE != IEnd;
       ++IE) {
    const SVF::SVFGEdge *E = *IE;
    if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                E->isCallVFGEdge() || E->isRetVFGEdge()))
      continue;
    const auto *FIN = dyn_cast_or_null<SVF::FormalINSVFGNode>(E->getSrcNode());
    if (!FIN)
      continue;

    bool HasActualInPred = false;
    for (auto FIE = FIN->InEdgeBegin(), FIEnd = FIN->InEdgeEnd(); FIE != FIEnd;
         ++FIE) {
      const SVF::SVFGEdge *FE = *FIE;
      if (!FE || !(FE->isIntraVFGEdge() || FE->isIndirectVFGEdge() ||
                   FE->isCallVFGEdge() || FE->isRetVFGEdge()))
        continue;
      const auto *AIN = dyn_cast_or_null<SVF::ActualINSVFGNode>(FE->getSrcNode());
      if (!AIN)
        continue;
      HasActualInPred = true;
      const SVF::NodeID Aid = AIN->getId();
      if (ActualInDedup.insert(Aid).second) {
        const Instruction *CallI = getCallInstFromCallSite(AIN->getCallSite());
        const auto *CB = dyn_cast_or_null<CallBase>(CallI);
        AliasActualInCtx C;
        C.ActualInId = Aid;
        C.Call = CB;
        C.Func = CallI ? CallI->getFunction() : nullptr;
        C.Depth = 0;
        OutSeedActualInCtx.push_back(C);
      }
    }
    if (!HasActualInPred)
      continue;
    if (FormalDedup.insert(FIN->getId()).second)
      OutFormalInSeeds.push_back(FIN->getId());
  }
}

// 中文注释：按“ActualInId + Call”去重追加上下文。
static void appendActualInCtxUnique(
    llvm::SmallVectorImpl<AliasActualInCtx> &OutCtx,
    const AliasActualInCtx &InCtx) {
  for (const AliasActualInCtx &E : OutCtx) {
    if (E.ActualInId == InCtx.ActualInId && E.Call == InCtx.Call)
      return;
  }
  OutCtx.push_back(InCtx);
}

// 中文注释：R2 补强。
// 对单个 store 的入边“最近 load”做后向 in/out 收集（load <- formalin <- actualin）。
static bool collectR2ActualInCtxFromStoreNode(
    SVF::NodeID StoreNodeId, SVF::SVFG *Svfg,
    llvm::SmallVectorImpl<AliasActualInCtx> &InOutCtx,
    llvm::SmallVectorImpl<SVF::NodeID> &InOutActualOutSeeds) {
  if (!Svfg || StoreNodeId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(StoreNodeId))
    return false;
  const SVF::SVFGNode *StoreNode = Svfg->getSVFGNode(StoreNodeId);
  if (!StoreNode)
    return false;

  llvm::SmallVector<StoreIncomingLoadAnchor, 8> Anchors;
  collectStoreIncomingAnchors(StoreNode, Anchors);
  bool Added = false;
  for (const StoreIncomingLoadAnchor &A : Anchors) {
    if (!A.Node || !isa_and_nonnull<LoadInst>(A.Inst))
      continue;
    const SVF::NodeID LoadId = A.Node->getId();
    llvm::SmallVector<SVF::NodeID, 8> FormalSeeds;
    llvm::SmallVector<AliasActualInCtx, 8> SeedCtx;
    collectFormalInSeedsFromNearestLoad(LoadId, Svfg, FormalSeeds, SeedCtx);
    if (FormalSeeds.empty() || SeedCtx.empty())
      continue;

    for (const AliasActualInCtx &C : SeedCtx) {
      const size_t Before = InOutCtx.size();
      appendActualInCtxUnique(InOutCtx, C);
      if (InOutCtx.size() > Before)
        Added = true;
    }
    for (SVF::NodeID FId : FormalSeeds) {
      llvm::SmallVector<AliasActualInCtx, 16> ExtraCtx;
      llvm::SmallVector<SVF::NodeID, 16> ExtraAOutSeeds;
      collectActualInAndActualOutFromFormalIn(FId, Svfg, ExtraCtx, ExtraAOutSeeds);
      for (const AliasActualInCtx &C : ExtraCtx) {
        const size_t Before = InOutCtx.size();
        appendActualInCtxUnique(InOutCtx, C);
        if (InOutCtx.size() > Before)
          Added = true;
      }
      for (SVF::NodeID AO : ExtraAOutSeeds)
        appendNodeIdUnique(InOutActualOutSeeds, AO);
    }
  }
  return Added;
}

// 中文注释：R2 对 DefOrigin 的统一入口。
// 若 origin 是 mssaphi，则对每个入边 store 都做“最近 load”后向分析。
static bool augmentBackwardActualInByOriginR2(
    const AliasOrigin &Origin, SVF::SVFG *Svfg,
    llvm::SmallVectorImpl<AliasActualInCtx> &InOutCtx,
    llvm::SmallVectorImpl<SVF::NodeID> &InOutActualOutSeeds) {
  if (!Svfg)
    return false;
  llvm::SmallVector<SVF::NodeID, 8> StoreIds;
  if (Origin.Kind == AliasOriginKind::Store) {
    StoreIds.push_back(Origin.OriginNodeId);
  } else {
    StoreIds.append(Origin.RelatedStoreNodeIds.begin(),
                    Origin.RelatedStoreNodeIds.end());
  }
  bool Added = false;
  for (SVF::NodeID Sid : StoreIds) {
    if (collectR2ActualInCtxFromStoreNode(Sid, Svfg, InOutCtx, InOutActualOutSeeds))
      Added = true;
  }
  return Added;
}

// 中文注释：从 load 前向仅穿过 cast/gep，寻找其出边上的首个 store。
static const StoreInst *findFirstStoreFromLoadForward(
    SVF::NodeID LoadNodeId, SVF::SVFG *Svfg,
    SVF::NodeID *OutStoreNodeId = nullptr) {
  if (!Svfg || LoadNodeId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(LoadNodeId))
    return nullptr;
  if (OutStoreNodeId)
    *OutStoreNodeId = kInvalidSVFGNodeId;

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 4;
  llvm::SmallVector<WorkItem, 16> WL;
  DenseSet<SVF::NodeID> Visited;
  WL.push_back({LoadNodeId, 0});
  Visited.insert(LoadNodeId);

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;
    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst)
        continue;
      const Instruction *DI = getStmtInstExact(Dst);
      if (const auto *SI = dyn_cast_or_null<StoreInst>(DI)) {
        if (OutStoreNodeId)
          *OutStoreNodeId = Dst->getId();
        return SI;
      }
      if (!(isa_and_nonnull<CastInst>(DI) || isa_and_nonnull<GetElementPtrInst>(DI)))
        continue;
      const SVF::NodeID Did = Dst->getId();
      if (!Visited.insert(Did).second)
        continue;
      WL.push_back({Did, It.Depth + 1});
    }
  }
  return nullptr;
}

static unsigned getPtrOpStarDepth(const Value *V) {
  const Type *Ty = V ? V->getType() : nullptr;
  unsigned D = 0;
  while (Ty && Ty->isPointerTy()) {
    ++D;
    Ty = Ty->getPointerElementType();
  }
  return D;
}

static bool isDerivedFromTrackedPtr(const Value *V, const Value *Tracked,
                                    unsigned Depth = 0) {
  if (!V || !Tracked || Depth > 12)
    return false;
  const Value *SV = stripSlotCasts(V);
  const Value *ST = stripSlotCasts(Tracked);
  if (!SV)
    SV = V;
  if (!ST)
    ST = Tracked;
  if (sameValueOrCasts(SV, ST))
    return true;
  if (const auto *G = dyn_cast<GEPOperator>(SV))
    return isDerivedFromTrackedPtr(G->getPointerOperand(), ST, Depth + 1);
  if (const auto *CI = dyn_cast<CastInst>(SV))
    return isDerivedFromTrackedPtr(CI->getOperand(0), ST, Depth + 1);
  if (const auto *CE = dyn_cast<ConstantExpr>(SV)) {
    if (CE->isCast() || CE->getOpcode() == Instruction::GetElementPtr)
      return isDerivedFromTrackedPtr(CE->getOperand(0), ST, Depth + 1);
  }
  return false;
}

struct AliasR34RefinedUseHit {
  bool Hit = false;
  const Instruction *EvidenceInst = nullptr;
  const char *HitKind = "none";
  bool SuppressCallChain = false;
  llvm::SmallVector<const Function *, 8> TraceFuncs;
  llvm::SmallVector<const CallBase *, 8> TraceCalls;
};

// 中文注释：R3/R4 的 load 后细化遍历（不走 in/out）。
// 语义：
// 1) 从 load 的出边继续前向；
// 2) 每条分支遇到首个一级 load/store/gep 或无出边 actualparm 即记为 use；
// 3) 记录后继续分析 load 的其它分支；
// 4) 分支预算上限 8。
static unsigned collectR34RefinedUsesFromLoadForward(
    SVF::NodeID StartLoadNodeId, const LoadInst *StartLoadInst, SVF::SVFG *Svfg,
    llvm::SmallVectorImpl<AliasR34RefinedUseHit> &OutHits,
    SVF::NodeID SkipFirstNodeId = kInvalidSVFGNodeId) {
  OutHits.clear();
  if (!Svfg || StartLoadNodeId == kInvalidSVFGNodeId || !StartLoadInst ||
      !Svfg->hasSVFGNode(StartLoadNodeId))
    return 0;

  const Value *TrackedPtr = stripSlotCasts(StartLoadInst);
  if (!TrackedPtr)
    TrackedPtr = StartLoadInst;

  auto isInOutNode = [](const SVF::SVFGNode *N) -> bool {
    return N && (isa<SVF::FormalINSVFGNode>(N) || isa<SVF::ActualINSVFGNode>(N) ||
                 isa<SVF::FormalOUTSVFGNode>(N) ||
                 isa<SVF::ActualOUTSVFGNode>(N));
  };
  auto isFirstLevelLoadUse = [&](const LoadInst *LI) -> bool {
    if (!LI)
      return false;
    const Value *PtrOp = stripSlotCasts(LI->getPointerOperand());
    if (!PtrOp)
      PtrOp = LI->getPointerOperand();
    if (!PtrOp || !isDerivedFromTrackedPtr(PtrOp, TrackedPtr))
      return false;
    return getPtrOpStarDepth(PtrOp) == 1;
  };
  auto isFirstLevelStoreUse = [&](const StoreInst *SI) -> bool {
    if (!SI)
      return false;
    const Value *PtrOp = stripSlotCasts(SI->getPointerOperand());
    if (!PtrOp)
      PtrOp = SI->getPointerOperand();
    if (!PtrOp || !isDerivedFromTrackedPtr(PtrOp, TrackedPtr))
      return false;
    return getPtrOpStarDepth(PtrOp) == 1;
  };
  auto isFirstLevelGepUse = [&](const GetElementPtrInst *GI) -> bool {
    if (!GI)
      return false;
    const Value *PtrOp = stripSlotCasts(GI->getPointerOperand());
    if (!PtrOp)
      PtrOp = GI->getPointerOperand();
    if (!PtrOp || !isDerivedFromTrackedPtr(PtrOp, TrackedPtr))
      return false;
    return getPtrOpStarDepth(GI) == 1;
  };

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
    llvm::SmallVector<const Function *, 8> TraceFuncs;
    llvm::SmallVector<const CallBase *, 8> TraceCalls;
  };
  static constexpr unsigned kMaxDepth = 64;
  static constexpr unsigned kPathBudget = 8;
  static constexpr unsigned kMaxStates = 2048;
  llvm::SmallVector<WorkItem, 128> WL;
  DenseSet<size_t> Visited;

  const SVF::SVFGNode *StartNode = Svfg->getSVFGNode(StartLoadNodeId);
  if (!StartNode)
    return 0;
  for (auto OE = StartNode->OutEdgeBegin(), OEnd = StartNode->OutEdgeEnd();
       OE != OEnd; ++OE) {
    const SVF::SVFGEdge *E = *OE;
    if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                E->isCallVFGEdge() || E->isRetVFGEdge()))
      continue;
    const SVF::SVFGNode *Dst = E->getDstNode();
    if (!Dst || isInOutNode(Dst))
      continue;
    const SVF::NodeID Did = Dst->getId();
    if (Did == kInvalidSVFGNodeId)
      continue;
    const size_t K = hash_combine(static_cast<uint64_t>(Did), 1u);
    if (!Visited.insert(K).second)
      continue;
    WL.push_back({Did, 1, {}, {}});
  }

  size_t Head = 0;
  unsigned Expanded = 0;
  while (Head < WL.size() && OutHits.size() < kPathBudget && Expanded < kMaxStates) {
    WorkItem It = std::move(WL[Head++]);
    ++Expanded;
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    if (const auto *AP = dyn_cast<SVF::ActualParmVFGNode>(Cur)) {
      const Instruction *CallI = getCallInstFromCallSite(AP->getCallSite());
      const auto *CB = dyn_cast_or_null<CallBase>(CallI);

      unsigned OutEdgeCnt = 0;
      for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
           ++OE) {
        const SVF::SVFGEdge *E = *OE;
        if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                    E->isCallVFGEdge() || E->isRetVFGEdge()))
          continue;
        ++OutEdgeCnt;
      }

      if (OutEdgeCnt == 0) {
        AliasR34RefinedUseHit H;
        H.Hit = true;
        H.HitKind = "actualparm-leaf";
        // 中文注释：leaf actualparm 仅用于“判 use”，不把该 leaf 自身写入调用链；
        // 但必须保留此前路径上已收集到的 caller/callee 调用链信息。
        H.SuppressCallChain = false;
        H.EvidenceInst = CallI ? CallI : StartLoadInst;
        H.TraceFuncs = It.TraceFuncs;
        H.TraceCalls = It.TraceCalls;
        OutHits.push_back(std::move(H));
        continue;
      }

      if (CB) {
        appendCallUnique(It.TraceCalls, CB);
        appendFuncUnique(It.TraceFuncs, CB->getFunction());
        appendFuncUnique(It.TraceFuncs, CB->getCalledFunction());
      }
    }

    if (const Instruction *CI = getStmtInstExact(Cur)) {
      if (const auto *LI = dyn_cast<LoadInst>(CI)) {
        if (isFirstLevelLoadUse(LI)) {
          AliasR34RefinedUseHit H;
          H.Hit = true;
          H.HitKind = "load-l1";
          H.EvidenceInst = LI;
          H.TraceFuncs = It.TraceFuncs;
          H.TraceCalls = It.TraceCalls;
          OutHits.push_back(std::move(H));
          continue;
        }
      } else if (const auto *SI = dyn_cast<StoreInst>(CI)) {
        // 中文注释：首个 store（由 path.judge 发现）不作为 refine 终点命中，
        // 但必须允许穿透继续沿其出边遍历。
        if (isFirstLevelStoreUse(SI) && It.NodeId != SkipFirstNodeId) {
          AliasR34RefinedUseHit H;
          H.Hit = true;
          H.HitKind = "store-l1";
          H.EvidenceInst = SI;
          H.TraceFuncs = It.TraceFuncs;
          H.TraceCalls = It.TraceCalls;
          OutHits.push_back(std::move(H));
          continue;
        }
      } else if (const auto *GI = dyn_cast<GetElementPtrInst>(CI)) {
        if (isFirstLevelGepUse(GI)) {
          AliasR34RefinedUseHit H;
          H.Hit = true;
          H.HitKind = "gep-l1";
          H.EvidenceInst = GI;
          H.TraceFuncs = It.TraceFuncs;
          H.TraceCalls = It.TraceCalls;
          OutHits.push_back(std::move(H));
          continue;
        }
      }
    }

    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst || isInOutNode(Dst))
        continue;
      const SVF::NodeID Did = Dst->getId();
      if (Did == kInvalidSVFGNodeId)
        continue;
      const unsigned NextDepth = It.Depth + 1;
      const size_t K = hash_combine(static_cast<uint64_t>(Did), NextDepth);
      if (!Visited.insert(K).second)
        continue;
      WL.push_back({Did, NextDepth, It.TraceFuncs, It.TraceCalls});
    }
  }
  return static_cast<unsigned>(OutHits.size());
}

// 中文注释：R3/R4 的 use 加严门槛。
// 仅当命中的 store 在 SVFG 前向两跳内存在“继续传播证据”时，才保留 use。
// 这样可过滤掉 store->formalout->actualout 这类仅跨过程桥接、无后续语义节点的噪声。
static bool hasForwardContinuationFromStoreWithin2Hops(SVF::NodeID StoreNodeId,
                                                       SVF::SVFG *Svfg) {
  if (!Svfg || StoreNodeId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(StoreNodeId))
    return false;

  auto isContinuationEvidenceNode = [](const SVF::SVFGNode *N) -> bool {
    if (!N)
      return false;
    if (isa<SVF::ActualINSVFGNode>(N) || isa<SVF::FormalINSVFGNode>(N))
      return true;
    if (const Instruction *I = getStmtInstExact(N)) {
      if (isa<LoadInst>(I) || isa<StoreInst>(I) || isa<CallBase>(I) ||
          isa<ReturnInst>(I))
        return true;
    }
    return false;
  };

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 2;
  llvm::SmallVector<WorkItem, 16> WL;
  DenseSet<SVF::NodeID> Visited;
  WL.push_back({StoreNodeId, 0});
  Visited.insert(StoreNodeId);

  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth >= kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;
    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst)
        continue;
      const unsigned NextDepth = It.Depth + 1;
      if (NextDepth <= kMaxDepth && isContinuationEvidenceNode(Dst))
        return true;
      if (!(isAliasXProcCoreNode(Dst) || isAliasBridgeStmtNode(Dst)))
        continue;
      const SVF::NodeID Did = Dst->getId();
      if (!Visited.insert(Did).second)
        continue;
      WL.push_back({Did, NextDepth});
    }
  }
  return false;
}

static bool isAliasForwardTargetNode(const SVF::SVFGNode *N,
                                     AliasForwardTargetKind K) {
  if (!N)
    return false;
  if (K == AliasForwardTargetKind::ToActualOut)
    return isa<SVF::ActualOUTSVFGNode>(N);
  return isa<SVF::ActualINSVFGNode>(N);
}

// 中文注释：R3/R4 前向路径裁决。
// 规则：
// 1) 命中目标 in/out 后，只看前向首个 load；
// 2) 取该 load 的出边 store，若 load.valop == store.valop 判 use，否则判 kill；
// 3) kill/use 命中均终止当前路径，继续分析其他路径。
static bool evaluateForwardUseKillFromOriginTarget(
    SVF::NodeID StartNodeId, const AliasOrigin &Origin, const Function *DefFunc,
    AliasForwardTargetKind TargetKind, SVF::SVFG *Svfg,
    AliasXProcRiskVerdict &OutVerdict) {
  if (!Svfg || StartNodeId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(StartNodeId))
    return false;

  struct WorkItem {
    SVF::NodeID NodeId = kInvalidSVFGNodeId;
    bool HitTarget = false;
    SVF::NodeID HitTargetId = kInvalidSVFGNodeId;
    unsigned Depth = 0;
  };
  static constexpr unsigned kMaxDepth = 28;
  llvm::SmallVector<WorkItem, 128> WL;
  DenseSet<size_t> Visited;
  WL.push_back({StartNodeId, false, kInvalidSVFGNodeId, 0});
  Visited.insert(hash_combine(StartNodeId, false, kInvalidSVFGNodeId));

  auto markForwardUse = [&](const Instruction *EvidenceInst, SVF::NodeID HitTargetId) {
    OutVerdict.Triggered = true;
    OutVerdict.HasReachableActualOut |=
        (TargetKind == AliasForwardTargetKind::ToActualOut);
    if (!OutVerdict.EvidenceInst)
      OutVerdict.EvidenceInst = EvidenceInst;
    appendFuncUnique(OutVerdict.TraceFuncs, DefFunc);
    appendNodeIdUnique(OutVerdict.OriginStoreNodeIds,
                       (Origin.Kind == AliasOriginKind::Store)
                           ? Origin.OriginNodeId
                           : StartNodeId);
    if (Origin.Kind == AliasOriginKind::MSSAPhiWithStores &&
        Origin.MSSAPhiId >= 0)
      appendNodeIdUnique(OutVerdict.MSSAPhiNodeIds,
                         static_cast<SVF::NodeID>(Origin.MSSAPhiId));
    if (TargetKind == AliasForwardTargetKind::ToActualOut) {
      appendNodeIdUnique(OutVerdict.ActualOutNodeIds, HitTargetId);
      if (const auto *AO = dyn_cast_or_null<SVF::ActualOUTSVFGNode>(
              Svfg->getSVFGNode(HitTargetId))) {
        const Instruction *CallI =
            getCallInstFromCallSite(AO->getCallSite());
        appendCallUnique(OutVerdict.TraceCalls, dyn_cast_or_null<CallBase>(CallI));
        appendFuncUnique(OutVerdict.TraceFuncs,
                         CallI ? CallI->getFunction() : nullptr);
      }
    } else {
      appendNodeIdUnique(OutVerdict.ActualInNodeIds, HitTargetId);
      if (const auto *AI = dyn_cast_or_null<SVF::ActualINSVFGNode>(
              Svfg->getSVFGNode(HitTargetId))) {
        const Instruction *CallI =
            getCallInstFromCallSite(AI->getCallSite());
        appendCallUnique(OutVerdict.TraceCalls, dyn_cast_or_null<CallBase>(CallI));
        appendFuncUnique(OutVerdict.TraceFuncs,
                         CallI ? CallI->getFunction() : nullptr);
      }
    }
  };
  auto markForwardUseWithTrace = [&](const Instruction *EvidenceInst,
                                     SVF::NodeID HitTargetId,
                                     ArrayRef<const Function *> ExtraFuncs,
                                     ArrayRef<const CallBase *> ExtraCalls,
                                     bool SuppressExtraChain) {
    markForwardUse(EvidenceInst, HitTargetId);
    if (SuppressExtraChain)
      return;
    for (const Function *F : ExtraFuncs)
      appendFuncUnique(OutVerdict.TraceFuncs, F);
    for (const CallBase *CB : ExtraCalls)
      appendCallUnique(OutVerdict.TraceCalls, CB);
  };

  bool AnyUseHit = false;
  size_t Head = 0;
  while (Head < WL.size()) {
    WorkItem It = WL[Head++];
    if (It.NodeId == kInvalidSVFGNodeId || It.Depth > kMaxDepth)
      continue;
    const SVF::SVFGNode *Cur = Svfg->getSVFGNode(It.NodeId);
    if (!Cur)
      continue;

    if (!It.HitTarget && isAliasForwardTargetNode(Cur, TargetKind)) {
      It.HitTarget = true;
      It.HitTargetId = It.NodeId;
      errs() << "[DPPRule15] aliasxproc.r34.target.hit"
             << " start=" << static_cast<uint64_t>(StartNodeId)
             << " target_kind="
             << (TargetKind == AliasForwardTargetKind::ToActualOut ? "aout"
                                                                    : "ain")
             << " target_id=" << static_cast<uint64_t>(It.HitTargetId)
             << " depth=" << It.Depth << "\n";
    }

    if (It.HitTarget) {
      if (const auto *LI = dyn_cast_or_null<LoadInst>(getStmtInstExact(Cur))) {
        SVF::NodeID StoreNodeId = kInvalidSVFGNodeId;
        const StoreInst *SI =
            findFirstStoreFromLoadForward(It.NodeId, Svfg, &StoreNodeId);
        errs() << "[DPPRule15] aliasxproc.r34.loadstore.check"
               << " start=" << static_cast<uint64_t>(StartNodeId)
               << " target_kind="
               << (TargetKind == AliasForwardTargetKind::ToActualOut ? "aout"
                                                                    : "ain")
               << " target_id=" << static_cast<uint64_t>(It.HitTargetId)
               << " load=" << *LI << " store=";
        if (SI)
          errs() << *SI;
        else
          errs() << "<null>";
        errs() << "\n";

        if (!SI) {
          // 中文注释：load 后未找到 store 时，继续做细化前向追踪。
          // 命中一级 load/store/gep 或无出边 actualparm 视为 use。
          const bool ControlOnly = isLoadControlOnlyAfterCast(LI);
          llvm::SmallVector<AliasR34RefinedUseHit, 8> RefinedHits;
          const unsigned RefinedHitCount = collectR34RefinedUsesFromLoadForward(
              It.NodeId, LI, Svfg, RefinedHits);
          const bool Refined = RefinedHitCount > 0;
          const bool IsUseNoStore = !ControlOnly;
          errs() << "[DPPRule15] aliasxproc.r34.path.judge"
                 << " start=" << static_cast<uint64_t>(StartNodeId)
                 << " target_kind="
                 << (TargetKind == AliasForwardTargetKind::ToActualOut ? "aout"
                                                                        : "ain")
                 << " target_id=" << static_cast<uint64_t>(It.HitTargetId)
                 << " refine_hit=" << (Refined ? 1 : 0)
                 << " refine_hits=" << RefinedHitCount
                 << " refine_kind="
                 << ((Refined && RefinedHits.front().HitKind)
                         ? RefinedHits.front().HitKind
                         : "none")
                 << " use_no_store=" << (IsUseNoStore ? 1 : 0)
                 << " control_only=" << (ControlOnly ? 1 : 0)
                 << " use=" << ((Refined || IsUseNoStore) ? 1 : 0)
                 << " kill=0\n";

          if (Refined) {
            for (const AliasR34RefinedUseHit &H : RefinedHits) {
              const Instruction *Evidence = H.EvidenceInst ? H.EvidenceInst : LI;
              markForwardUseWithTrace(Evidence, It.HitTargetId, H.TraceFuncs,
                                      H.TraceCalls, H.SuppressCallChain);
              AnyUseHit = true;
            }
            continue;
          }
          if (IsUseNoStore) {
            markForwardUseWithTrace(LI, It.HitTargetId, {}, {}, false);
            AnyUseHit = true;
            continue;
          }
          // 仅控制用途，不算 use，终止当前路径。
          continue;
        }
        const Value *LV = stripPtrValueOrSelf(LI);
        const Value *SV = stripPtrValueOrSelf(SI->getValueOperand());
        const bool IsUse = (LV && SV && sameValueOrCasts(LV, SV));
        const bool HasStoreForward2Hop =
            hasForwardContinuationFromStoreWithin2Hops(StoreNodeId, Svfg);
        errs() << "[DPPRule15] aliasxproc.r34.path.judge"
               << " start=" << static_cast<uint64_t>(StartNodeId)
               << " target_kind="
               << (TargetKind == AliasForwardTargetKind::ToActualOut ? "aout"
                                                                    : "ain")
               << " target_id=" << static_cast<uint64_t>(It.HitTargetId)
               << " store_fwd2hop=" << (HasStoreForward2Hop ? 1 : 0)
               << " use=" << ((IsUse && HasStoreForward2Hop) ? 1 : 0)
               << " kill=" << ((IsUse && HasStoreForward2Hop) ? 0 : 1)
               << "\n";

        if (IsUse && HasStoreForward2Hop) {
          // 中文注释：出现“load -> store 且有后续传播”仅作为 refine 前置条件，
          // 不直接把当前 load 记为 use，最终是否记 use 由 refine 命中决定。
          llvm::SmallVector<AliasR34RefinedUseHit, 8> RefinedHits;
          const unsigned RefinedHitCount = collectR34RefinedUsesFromLoadForward(
              It.NodeId, LI, Svfg, RefinedHits, StoreNodeId);
          errs() << "[DPPRule15] aliasxproc.r34.post-use-refine"
                 << " start=" << static_cast<uint64_t>(StartNodeId)
                 << " target_kind="
                 << (TargetKind == AliasForwardTargetKind::ToActualOut ? "aout"
                                                                        : "ain")
                 << " target_id=" << static_cast<uint64_t>(It.HitTargetId)
                 << " refine_hits=" << RefinedHitCount
                 << " budget=8\n";
          for (const AliasR34RefinedUseHit &H : RefinedHits) {
            const Instruction *Evidence = H.EvidenceInst ? H.EvidenceInst : LI;
            markForwardUseWithTrace(Evidence, It.HitTargetId, H.TraceFuncs,
                                    H.TraceCalls, H.SuppressCallChain);
            AnyUseHit = true;
          }
          continue;
        }
        // kill 命中：终止当前路径，不触发风险。
        continue;
      }
    }

    for (auto OE = Cur->OutEdgeBegin(), OEnd = Cur->OutEdgeEnd(); OE != OEnd;
         ++OE) {
      const SVF::SVFGEdge *E = *OE;
      if (!E || !(E->isIntraVFGEdge() || E->isIndirectVFGEdge() ||
                  E->isCallVFGEdge() || E->isRetVFGEdge()))
        continue;
      const SVF::SVFGNode *Dst = E->getDstNode();
      if (!Dst)
        continue;
      if (!(isAliasXProcCoreNode(Dst) || isAliasBridgeStmtNode(Dst)))
        continue;
      const SVF::NodeID Did = Dst->getId();
      const size_t K = hash_combine(Did, It.HitTarget, It.HitTargetId);
      if (!Visited.insert(K).second)
        continue;
      WL.push_back({Did, It.HitTarget, It.HitTargetId, It.Depth + 1});
    }
  }
  return AnyUseHit;
}

// 中文注释：把“actualin + actualout-seed -> origin -> 风险判定”抽成公共入口。
// R1/R2 启动条件互不影响，但可复用同一判定接口并把结果合并到统一 Verdict。
static bool evaluateAliasRiskFromActualInAndActualOutSeeds(
    ArrayRef<AliasActualInCtx> ActualInCtx, ArrayRef<SVF::NodeID> ActualOutSeeds,
    const Function *FallbackFunc, SVF::SVFG *Svfg,
    const Instruction *RootFreeAnchorInst, const Instruction *RootNearestLoadInst,
    bool EnableForwardInOutRisk, AliasXProcRiskVerdict &InOutVerdict,
    bool &OutAnyStartStore, unsigned &OutOriginCount, unsigned &OutOriginStoreCount,
    bool &OutAbortByConstStartStore, unsigned *OutActualInOnlyOriginCount = nullptr,
    bool *OutActualInOnlyTriggered = nullptr) {
  OutAnyStartStore = false;
  OutOriginCount = 0;
  OutOriginStoreCount = 0;
  OutAbortByConstStartStore = false;
  if (OutActualInOnlyOriginCount)
    *OutActualInOnlyOriginCount = 0;
  if (OutActualInOnlyTriggered)
    *OutActualInOnlyTriggered = false;
  if (!Svfg || ActualInCtx.empty())
    return false;

  llvm::SmallVector<AliasActualInCtx, 16> ExpectedForwardChain;
  buildExpectedForwardChainFromBackwardActualIn(ActualInCtx, ExpectedForwardChain);

  AliasXProcRiskVerdict LocalVerdict;
  bool AnyTriggered = false;
  // 中文注释：入口1（保持原语义）——actualout seed 非空时，走 actualout -> origin。
  if (!ActualOutSeeds.empty()) {
    for (SVF::NodeID SeedId : ActualOutSeeds) {
      AliasOrigin Origin;
      if (!collectSingleAliasOriginFromActualOutSeed(SeedId, Svfg, Origin, nullptr,
                                                     nullptr))
        continue;
      OutAnyStartStore = true;
      ++OutOriginCount;
      if (Origin.Kind == AliasOriginKind::Store)
        ++OutOriginStoreCount;
      else
        OutOriginStoreCount += Origin.RelatedStoreNodeIds.size();

      bool AbortByConstOrigin = false;
      if (evaluateAliasXProcRiskFromOrigin(
              Origin, FallbackFunc, Svfg, ExpectedForwardChain, RootFreeAnchorInst,
              RootNearestLoadInst, false, EnableForwardInOutRisk, LocalVerdict,
              &AbortByConstOrigin))
        AnyTriggered = true;
      if (AbortByConstOrigin)
        OutAbortByConstStartStore = true;
    }
  } else {
    // 中文注释：入口2（新增）——actualout 为空时，走 actualin-only -> 定义源点x。
    DenseSet<size_t> SeenAinOriginKeys;
    auto buildOriginKey = [](const AliasOrigin &O) -> size_t {
      size_t K = hash_combine(static_cast<int>(O.Kind), O.OriginNodeId,
                              static_cast<int64_t>(O.MSSAPhiId));
      for (SVF::NodeID Sid : O.RelatedStoreNodeIds)
        K = hash_combine(K, Sid);
      return K;
    };
    for (const AliasActualInCtx &Ctx : ActualInCtx) {
      if (Ctx.ActualInId == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(Ctx.ActualInId))
        continue;
      AliasOrigin Origin;
      if (!collectSingleAliasOriginFromActualInSeed(Ctx.ActualInId, Svfg, Origin,
                                                    nullptr))
        continue;
      const size_t K = buildOriginKey(Origin);
      if (!SeenAinOriginKeys.insert(K).second)
        continue;

      OutAnyStartStore = true;
      ++OutOriginCount;
      if (OutActualInOnlyOriginCount)
        ++(*OutActualInOnlyOriginCount);
      if (Origin.Kind == AliasOriginKind::Store)
        ++OutOriginStoreCount;
      else
        OutOriginStoreCount += Origin.RelatedStoreNodeIds.size();

      const Function *CurFunc = Ctx.Func ? Ctx.Func : FallbackFunc;
      bool AbortByConstOrigin = false;
      const bool ThisTriggered = evaluateAliasXProcRiskFromOrigin(
          Origin, CurFunc, Svfg, ExpectedForwardChain, RootFreeAnchorInst,
          RootNearestLoadInst, false, EnableForwardInOutRisk, LocalVerdict,
          &AbortByConstOrigin);
      if (ThisTriggered) {
        AnyTriggered = true;
        if (OutActualInOnlyTriggered)
          *OutActualInOnlyTriggered = true;
      }
      if (AbortByConstOrigin)
        OutAbortByConstStartStore = true;
    }
  }
  if (LocalVerdict.Triggered)
    AnyTriggered = true;
  mergeAliasXProcRiskVerdict(LocalVerdict, InOutVerdict);
  return AnyTriggered;
}

// 独立跨过程规则：仅围绕（虚拟）free 的 actualparm 启动，不依赖当前 use/kill 裁决。
static AliasXProcIndependentResult runIndependentAliasXProcRuleForFree(
    const CallBase *Anchor, const Value *PtrVal, const Function *Func,
    SVF::PAG *Pag, SVF::SVFG *Svfg, bool EnableForwardInOutRisk,
    ArrayRef<AliasOrigin> DefOriginsForR34) {
  AliasXProcIndependentResult R;
  if (!Anchor || !Func || !Pag || !Svfg)
    return R;
  R.RootFreeAnchorInst = static_cast<const Instruction *>(Anchor);
  bool AnyStartStoreOverall = false;

  // ------------------------------ R1（独立） ------------------------------
  {
    const SVF::ActualParmVFGNode *StartAP = nullptr;
    if (PtrVal && PtrVal->getType()->isPointerTy())
      StartAP = findActualParmForCallArg(Anchor, PtrVal, Pag, Svfg);
    if (!StartAP) {
      for (const Use &AU : Anchor->args()) {
        const Value *AV = AU.get();
        if (!AV || !AV->getType()->isPointerTy())
          continue;
        StartAP = findActualParmForCallArg(Anchor, AV, Pag, Svfg);
        if (StartAP)
          break;
      }
    }
    if (StartAP)
      R.HasStartAP = true;

    SVF::NodeID NearestLoadId = kInvalidSVFGNodeId;
    if (StartAP && findNearestLoadFromFreeActualParm(StartAP, Svfg, NearestLoadId)) {
      R.HasNearestLoad = true;
      if (Svfg && Svfg->hasSVFGNode(NearestLoadId))
        R.RootNearestLoadInst = getStmtInstExact(Svfg->getSVFGNode(NearestLoadId));
    }

    llvm::SmallVector<SVF::NodeID, 8> FormalInSeeds;
    llvm::SmallVector<AliasActualInCtx, 8> SeedActualInCtx;
    if (R.HasNearestLoad) {
      collectFormalInSeedsFromNearestLoad(NearestLoadId, Svfg, FormalInSeeds,
                                          SeedActualInCtx);
    }
    R.FormalInCount = static_cast<unsigned>(FormalInSeeds.size());
    R.SeedActualInCount = static_cast<unsigned>(SeedActualInCtx.size());
    if (!FormalInSeeds.empty() && !SeedActualInCtx.empty()) {
      R.R1Started = true;
      R.HasFormalinActualIn = true;
    }

    if (R.R1Started) {
      llvm::SmallVector<AliasActualInCtx, 16> ActualInCtx;
      llvm::SmallVector<SVF::NodeID, 16> ActualOutSeeds;
      for (const AliasActualInCtx &C : SeedActualInCtx)
        ActualInCtx.push_back(C);
      for (SVF::NodeID FId : FormalInSeeds)
        collectActualInAndActualOutFromFormalIn(FId, Svfg, ActualInCtx,
                                                ActualOutSeeds);
      R.ActualInCount = static_cast<unsigned>(ActualInCtx.size());
      R.ActualOutSeedCount = static_cast<unsigned>(ActualOutSeeds.size());
      bool R1AnyStartStore = false;
      unsigned R1OriginCount = 0;
      unsigned R1OriginStoreCount = 0;
      unsigned R1AinOnlyOriginCount = 0;
      bool R1AinOnlyTriggered = false;
      bool R1AbortByConstStartStore = false;
      if (evaluateAliasRiskFromActualInAndActualOutSeeds(
              ActualInCtx, ActualOutSeeds, Func, Svfg, R.RootFreeAnchorInst,
              R.RootNearestLoadInst, false, R.Verdict, R1AnyStartStore,
              R1OriginCount, R1OriginStoreCount, R1AbortByConstStartStore,
              &R1AinOnlyOriginCount, &R1AinOnlyTriggered))
        R.R1Triggered = true;
      AnyStartStoreOverall |= R1AnyStartStore;
      R.ActualInOnlyOriginCount += R1AinOnlyOriginCount;
      R.ActualInOnlyTriggered |= R1AinOnlyTriggered;
      R.OriginCount += R1OriginCount;
      R.OriginStoreCount += R1OriginStoreCount;
      R.AbortByConstStartStore |= R1AbortByConstStartStore;
    }
  }

  // ------------------------------ R2（独立） ------------------------------
  // 中文注释：R2 仅做“DefOrigin 入边最近 load 的后向 actualin 扩充”探测，不依赖 R1。
  if (!DefOriginsForR34.empty()) {
    R.R2Started = true;
    llvm::SmallVector<AliasActualInCtx, 16> R2Ctx;
    llvm::SmallVector<SVF::NodeID, 16> R2AOutSeeds;
    bool AnyR2Hit = false;
    for (const AliasOrigin &Origin : DefOriginsForR34) {
      if (augmentBackwardActualInByOriginR2(Origin, Svfg, R2Ctx, R2AOutSeeds))
        AnyR2Hit = true;
    }
    bool R2AnyStartStore = false;
    unsigned R2OriginCount = 0;
    unsigned R2OriginStoreCount = 0;
    unsigned R2AinOnlyOriginCount = 0;
    bool R2AinOnlyTriggered = false;
    bool R2AbortByConstStartStore = false;
    const bool R2RiskTriggered = evaluateAliasRiskFromActualInAndActualOutSeeds(
        R2Ctx, R2AOutSeeds, Func, Svfg, R.RootFreeAnchorInst,
        R.RootNearestLoadInst, false, R.Verdict, R2AnyStartStore, R2OriginCount,
        R2OriginStoreCount, R2AbortByConstStartStore,
        &R2AinOnlyOriginCount, &R2AinOnlyTriggered);
    R.R2Triggered = AnyR2Hit || R2RiskTriggered;
    AnyStartStoreOverall |= R2AnyStartStore;
    R.ActualInOnlyOriginCount += R2AinOnlyOriginCount;
    R.ActualInOnlyTriggered |= R2AinOnlyTriggered;
    R.OriginCount += R2OriginCount;
    R.OriginStoreCount += R2OriginStoreCount;
    R.AbortByConstStartStore |= R2AbortByConstStartStore;
  }

  // --------------------------- R3 / R4（独立） ---------------------------
  // 中文注释：R3/R4 仅从 DefOrigin 前向启动，不混入 R1 的 actualout seed 路径。
  if (EnableForwardInOutRisk && !DefOriginsForR34.empty()) {
    R.R3Started = true;
    R.R4Started = true;
    for (const AliasOrigin &Origin : DefOriginsForR34) {
      llvm::SmallVector<SVF::NodeID, 8> StartNodes;
      if (Origin.Kind == AliasOriginKind::Store) {
        StartNodes.push_back(Origin.OriginNodeId);
      } else {
        StartNodes.push_back(Origin.OriginNodeId);
      }
      for (SVF::NodeID StartNode : StartNodes) {
        if (StartNode == kInvalidSVFGNodeId || !Svfg->hasSVFGNode(StartNode))
          continue;
        const SVF::SVFGNode *DefNode = Svfg->getSVFGNode(StartNode);
        if (!DefNode)
          continue;
        const Instruction *DefInst = getStmtInstExact(DefNode);
        const Function *DefFunc = DefInst ? DefInst->getFunction() : Func;
        if (!DefFunc)
          continue;

        // 中文注释：R3/R4 也遵循“start-store 为常量/null 则跳过”的约束。
        if (const auto *SI = dyn_cast_or_null<StoreInst>(DefInst)) {
          const Value *SV = stripSlotCasts(SI->getValueOperand());
          if (!SV)
            SV = SI->getValueOperand();
          if (isa_and_nonnull<Constant>(SV)) {
            errs() << "[DPPRule15] aliasxproc.origin.skip"
                   << " reason=start-store-const-or-null"
                   << " func="
                   << (DefFunc ? DefFunc->getName() : StringRef("<null>"))
                   << " start_store_id=" << static_cast<uint64_t>(StartNode)
                   << " store=" << *SI << "\n";
            R.AbortByConstStartStore = true;
            continue;
          }
        }

        AnyStartStoreOverall = true;
        ++R.OriginCount;
        if (Origin.Kind == AliasOriginKind::Store)
          ++R.OriginStoreCount;
        else
          R.OriginStoreCount += Origin.RelatedStoreNodeIds.size();

        if (evaluateForwardUseKillFromOriginTarget(
                StartNode, Origin, DefFunc, AliasForwardTargetKind::ToActualOut,
                Svfg, R.Verdict))
          R.R3Triggered = true;
        if (evaluateForwardUseKillFromOriginTarget(
                StartNode, Origin, DefFunc, AliasForwardTargetKind::ToActualIn,
                Svfg, R.Verdict))
          R.R4Triggered = true;
      }
    }
  }

  if (!AnyStartStoreOverall)
    R.AbortByNoStartStore = true;

  return R;
}

struct ChainOutcome {
  bool Safe = false;
  bool AnyKill = false;
  bool AnyUse = false;
  llvm::SmallVector<DPPRule15GResult::DeallocCallInfo::UseTraceInfo, 8>
      UseHits;
  llvm::SmallVector<llvm::SmallVector<const CallBase *, 8>, 4> RiskChains;
};

// === analyzeChainFromCall 的最小后向调用逻辑 ===
struct AnalysisContext {
  SVF::PAG *Pag = nullptr;
  SVF::SVFG *Svfg = nullptr;
  SVF::PTACallGraph *CallGraph = nullptr;
  const DenseMap<const Instruction *, const SVF::StmtSVFGNode *> *InstMap =
      nullptr;
  DenseMap<size_t, ChainOutcome> CECRVerdictCache;
};

// DefOrigin -> steps 的函数级缓存。
using DefOriginStepsCache =
    DenseMap<const Function *, DenseMap<const Value *, StepsList>>;
static DefOriginStepsCache gDefOriginStepsCache;

// 最小后向入口：仅完成 collectBackwardSources 及结果写入。
static ChainOutcome analyzeChainFromCall(
    const CallBase *Anchor, const Value *PtrVal, const Function *Func,
    AnalysisContext &Ctx, DPPRule15GResult::DeallocCallInfo *Info,
    const CECRVirtualFreeCtx *VirtualCtx = nullptr, unsigned CECRDepth = 0,
    DenseSet<size_t> *CECRVisited = nullptr,
    const llvm::SmallVector<const Function *, 8> *TraceFuncsIn = nullptr,
    const llvm::SmallVector<const CallBase *, 8> *TraceCallsIn = nullptr) {
  ChainOutcome Out;
  if (!Anchor || !Func || !Ctx.Pag || !Ctx.Svfg || !Ctx.InstMap)
    return Out;

  const Instruction *AnchorInst =
      static_cast<const Instruction *>(Anchor);
  const bool IsCECRScope = (VirtualCtx && VirtualCtx->CallSite == Anchor);
  const bool CanUseCECRVerdictCache = IsCECRScope && (Info == nullptr);
  size_t CECRVerdictCacheKey = 0;
  if (CanUseCECRVerdictCache) {
    CECRVerdictCacheKey = buildCECRVerdictCacheKey(
        Func, AnchorInst, PtrVal, VirtualCtx, CECRDepth);
    auto ItVC = Ctx.CECRVerdictCache.find(CECRVerdictCacheKey);
    if (ItVC != Ctx.CECRVerdictCache.end()) {
      errs() << "[DPPRule15] cecr.verdict-cache"
             << " event=hit"
             << " func=" << (Func ? Func->getName() : StringRef("<null>"))
             << " depth=" << CECRDepth
             << " key=" << CECRVerdictCacheKey
             << " kill=" << (ItVC->second.AnyKill ? 1 : 0)
             << " use=" << (ItVC->second.AnyUse ? 1 : 0)
             << " use_hits=" << ItVC->second.UseHits.size() << "\n";
      return ItVC->second;
    }
    errs() << "[DPPRule15] cecr.verdict-cache"
           << " event=miss"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " depth=" << CECRDepth
           << " key=" << CECRVerdictCacheKey << "\n";
  }
  DenseSet<size_t> LocalCECRVisited;
  if (!CECRVisited)
    CECRVisited = &LocalCECRVisited;

  llvm::SmallVector<const Function *, 8> CurTraceFuncs;
  if (TraceFuncsIn && !TraceFuncsIn->empty())
    CurTraceFuncs.append(TraceFuncsIn->begin(), TraceFuncsIn->end());
  else if (Func)
    CurTraceFuncs.push_back(Func);

  llvm::SmallVector<const CallBase *, 8> CurTraceCalls;
  if (TraceCallsIn && !TraceCallsIn->empty())
    CurTraceCalls.append(TraceCallsIn->begin(), TraceCallsIn->end());
  if (Info) {
    // 中文注释：记录锚点调用链（独立于 use 链），用于最终日志输出 anchor.path。
    Info->ValueFlowBackwardCalls.clear();
    Info->ValueFlowBackwardCalls.append(CurTraceCalls.begin(),
                                        CurTraceCalls.end());
    Info->ValueFlowBackwardFuncs.clear();
    for (const CallBase *CB : CurTraceCalls) {
      if (!CB)
        continue;
      appendFuncUnique(Info->ValueFlowBackwardFuncs, CB->getFunction());
      appendFuncUnique(Info->ValueFlowBackwardFuncs,
                       resolveDirectCalleeFromCallsite(CB));
    }
    if (Info->ValueFlowBackwardFuncs.empty()) {
      for (const Function *FPath : CurTraceFuncs)
        appendFuncUnique(Info->ValueFlowBackwardFuncs, FPath);
    }
  }
  // 中文注释：R3/R4 门禁标记。仅当当前锚点存在“未 kill 的 free steps”时才开启。
  bool EnableAliasXProcForwardR34 = false;

  using UseTraceInfo = DPPRule15GResult::DeallocCallInfo::UseTraceInfo;
  auto sameUseTrace = [](const UseTraceInfo &A, const UseTraceInfo &B) {
    auto sameNodeList = [](ArrayRef<unsigned> LA, ArrayRef<unsigned> LB) {
      if (LA.size() != LB.size())
        return false;
      for (size_t I = 0; I < LA.size(); ++I) {
        if (LA[I] != LB[I])
          return false;
      }
      return true;
    };
    if (A.UseInst != B.UseInst)
      return false;
    if (A.Kind != B.Kind)
      return false;
    if (A.ContextAnchorInst != B.ContextAnchorInst)
      return false;
    if (A.ContextDefOriginInst != B.ContextDefOriginInst)
      return false;
    if (A.ContextDefOriginMSSAPhiId != B.ContextDefOriginMSSAPhiId)
      return false;
    // 中文注释：use 去重以“可打印路径 + in/out 节点 + use inst”为主，不按 CallBase* 地址区分。
    if (A.FuncPath.size() != B.FuncPath.size())
      return false;
    for (size_t I = 0; I < A.FuncPath.size(); ++I) {
      if (A.FuncPath[I] != B.FuncPath[I])
        return false;
    }
    if (!sameNodeList(A.FormalInNodeIds, B.FormalInNodeIds))
      return false;
    if (!sameNodeList(A.ActualInNodeIds, B.ActualInNodeIds))
      return false;
    if (!sameNodeList(A.FormalOutNodeIds, B.FormalOutNodeIds))
      return false;
    if (!sameNodeList(A.ActualOutNodeIds, B.ActualOutNodeIds))
      return false;
    if (!sameNodeList(A.MSSAPhiNodeIds, B.MSSAPhiNodeIds))
      return false;
    if (!sameNodeList(A.OriginStoreNodeIds, B.OriginStoreNodeIds))
      return false;
    return true;
  };
  llvm::SmallVector<UseTraceInfo, 16> AccUseTraces;
  auto addAccUseTraceUnique = [&](const UseTraceInfo &T) {
    for (const auto &ET : AccUseTraces) {
      if (sameUseTrace(ET, T))
        return;
    }
    AccUseTraces.push_back(T);
  };

  if (Info) {
    Info->Load = nullptr;
    Info->Slot = stripSlotCasts(PtrVal);
  }

  const SVF::SVFGNode *SeedNode = nullptr;
  if (IsCECRScope) {
    errs() << "[DPPRule15] cecr.stage event=enter"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " depth=" << CECRDepth << " anchor=";
    if (AnchorInst)
      errs() << *AnchorInst;
    else
      errs() << "<null>";
    errs() << " callsite=";
    if (VirtualCtx && VirtualCtx->CallSite)
      errs() << *VirtualCtx->CallSite;
    else
      errs() << "<null>";
    errs() << "\n";
    errs() << "[DPPRule15] cecr.stage event=actualparm.start"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " depth=" << CECRDepth << " anchor=";
    if (AnchorInst)
      errs() << *AnchorInst;
    else
      errs() << "<null>";
    errs() << "\n";
  }

  const auto APStart = SteadyClock::now();
  if (const auto *AP = findActualParmForCallArg(Anchor, PtrVal, Ctx.Pag, Ctx.Svfg)) {
    SeedNode = AP;
  }
  if (IsCECRScope) {
    const auto APDone = SteadyClock::now();
    errs() << "[DPPRule15] cecr.stage event=actualparm.done"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " depth=" << CECRDepth
           << " ms=" << elapsedMs(APStart, APDone)
           << " found=" << (SeedNode ? 1 : 0) << "\n";
  }

  llvm::SmallVector<PtrStageRecord, 8> StageRecords;
  BackwardCollectStats Stats;
  BackwardSourceInfo SourceInfo;
  if (SeedNode) {
    const auto BWStart = SteadyClock::now();
    if (IsCECRScope) {
      errs() << "[DPPRule15] cecr.stage event=backward.start"
             << " func=" << (Func ? Func->getName() : StringRef("<null>"))
             << " depth=" << CECRDepth << "\n";
    }
    SourceInfo =
        collectBackwardSources(SeedNode, AnchorInst, Func, Ctx.InstMap, Ctx.Pag,
                               Ctx.Svfg, nullptr, &Stats);
    if (IsCECRScope) {
      const auto BWDone = SteadyClock::now();
      errs() << "[DPPRule15] cecr.stage event=backward.done"
             << " func=" << (Func ? Func->getName() : StringRef("<null>"))
             << " depth=" << CECRDepth
             << " ms=" << elapsedMs(BWStart, BWDone)
             << " formal_cnt=" << SourceInfo.FormalParams.size()
             << " origins=" << SourceInfo.OriginValues.size()
             << " deforigins=" << SourceInfo.DefOriginValues.size()
             << " has_global=" << (SourceInfo.HasGlobalOrigin ? 1 : 0)
             << " has_internal=" << (SourceInfo.HasInternalOrigin ? 1 : 0)
             << " has_unknown=" << (SourceInfo.HasUnknownOrigin ? 1 : 0)
             << " def_mssaphi=" << SourceInfo.DefOriginMSSAPhiId << "\n";
    }
    errs() << "[DPPRule15] deforigin.select"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " anchor=";
    if (AnchorInst)
      errs() << *AnchorInst;
    else
      errs() << "<null>";
    errs() << " store=";
    if (SourceInfo.DefOriginValue)
      errs() << *SourceInfo.DefOriginValue;
    else
      errs() << "<null>";
    errs() << " mssaphi=" << SourceInfo.DefOriginMSSAPhiId << "\n";
  }

  const auto *CurrentDefOriginInst =
      dyn_cast_or_null<Instruction>(simplifyOriginValue(SourceInfo.DefOriginValue));
  auto fillUseTraceContext = [&](UseTraceInfo &T) {
    T.ContextAnchorInst = AnchorInst;
    T.ContextDefOriginInst = CurrentDefOriginInst;
    T.ContextDefOriginMSSAPhiId = SourceInfo.DefOriginMSSAPhiId;
  };

  bool CECRPriorityKillApplied = false;
  const Instruction *CECRPriorityKillInst = nullptr;
  const char *CECRPriorityKillKind = nullptr;
  if (IsCECRScope && SourceInfo.DefOriginValue) {
    const Value *DanglingVPre = nullptr;
    if (PtrVal)
      DanglingVPre = stripSlotCasts(PtrVal);
    if (!DanglingVPre)
      DanglingVPre = stripSlotCasts(getDeallocPointerArg(Anchor));
    errs() << "[DPPRule15] cecr.prio-kill.try"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " depth=" << CECRDepth << " anchor=";
    if (AnchorInst)
      errs() << *AnchorInst;
    else
      errs() << "<null>";
    errs() << " def=";
    if (SourceInfo.DefOriginValue)
      errs() << *SourceInfo.DefOriginValue;
    else
      errs() << "<null>";
    errs() << "\n";

    // NOTE:
    // 暂时禁用 CECR 前置 ret-kill，避免在 steps/use/crce 分析前被提前短路。
    // ret-kill 统一复用后置 isRetWindowKill(...) 逻辑（已考虑 use/escape 约束）。
    // if (tryCecrPriorityRetKill(AnchorInst, SourceInfo, CECRPriorityKillInst)) {
    //   CECRPriorityKillApplied = true;
    //   CECRPriorityKillKind = "ret";
    // } else if (tryCecrPriorityStoreKill(AnchorInst, Func, SourceInfo,
    //                                     DanglingVPre, VirtualCtx, Ctx.InstMap,
    //                                     Ctx.Pag,
    //                                     CECRPriorityKillInst)) {
    if (tryCecrPriorityStoreKill(AnchorInst, Func, SourceInfo, DanglingVPre,
                                 VirtualCtx, Ctx.InstMap, Ctx.Pag,
                                 CECRPriorityKillInst)) {
      CECRPriorityKillApplied = true;
      CECRPriorityKillKind = "store";
    }
    if (CECRPriorityKillApplied) {
      errs() << "[DPPRule15] cecr.prio-kill.hit"
             << " kind=" << (CECRPriorityKillKind ? CECRPriorityKillKind : "unknown")
             << " func=" << (Func ? Func->getName() : StringRef("<null>"))
             << " depth=" << CECRDepth << " anchor=";
      if (AnchorInst)
        errs() << *AnchorInst;
      else
        errs() << "<null>";
      errs() << " kill_inst=";
      if (CECRPriorityKillInst)
        errs() << *CECRPriorityKillInst;
      else
        errs() << "<null>";
      errs() << "\n";
      Out.AnyKill = true;
      if (Info) {
        Info->HasStoreKill = true;
        Info->KillInst = CECRPriorityKillInst ? CECRPriorityKillInst : AnchorInst;
        Info->HasUseBeforeKill = false;
      }
    } else {
      errs() << "[DPPRule15] cecr.prio-kill.miss"
             << " func=" << (Func ? Func->getName() : StringRef("<null>"))
             << " depth=" << CECRDepth << " anchor=";
      if (AnchorInst)
        errs() << *AnchorInst;
      else
        errs() << "<null>";
      errs() << "\n";
    }
  }

  // 基于 DefOrigin 做函数级 steps 缓存与复用。
  if (!CECRPriorityKillApplied && SourceInfo.DefOriginValue) {
    const Value *DefVal = SourceInfo.DefOriginValue;
    auto &FuncMap = gDefOriginStepsCache[Func];
    auto It = FuncMap.find(DefVal);
    if (It == FuncMap.end())
      It = FuncMap.try_emplace(DefVal, StepsList{}).first;

    const StepsEntry::ScopeKind CurrentScopeKind =
        IsCECRScope ? StepsEntry::ScopeKind::CECRSlice
                    : StepsEntry::ScopeKind::Full;
    const Instruction *CurrentScopeAnchor =
        IsCECRScope ? AnchorInst : nullptr;
    const CallBase *CurrentScopeCallsite =
        IsCECRScope ? VirtualCtx->CallSite : nullptr;

    auto isEntryInCurrentScope = [&](const StepsEntry &E) {
      return stepsEntryScopeMatch(E, CurrentScopeKind, CurrentScopeAnchor,
                                  CurrentScopeCallsite);
    };

    auto hasScopedUsableContent = [&](const StepsEntry &E) {
      if (!isEntryInCurrentScope(E))
        return false;
      if (E.Propagations.empty())
        return false;
      if (!IsCECRScope)
        return true;
      for (const Propagation &U : E.Propagations) {
        if (U.Inst == AnchorInst)
          return true;
      }
      return false;
    };

    bool ScopeHit = false;
    for (const StepsEntry &E : It->second) {
      if (hasScopedUsableContent(E)) {
        ScopeHit = true;
        break;
      }
    }

    if (!ScopeHit) {
      StepsList NewSteps;
      const auto *DefInst = dyn_cast<Instruction>(DefVal);
      const SVF::SVFGNode *DefNode = nullptr;
      if (DefInst) {
        auto ItN = Ctx.InstMap->find(DefInst);
        if (ItN != Ctx.InstMap->end())
          DefNode = ItN->second;
      }
      if (DefNode) {
        const auto FWStart = SteadyClock::now();
        if (IsCECRScope) {
          errs() << "[DPPRule15] cecr.stage event=forward-steps.start"
                 << " func=" << (Func ? Func->getName() : StringRef("<null>"))
                 << " depth=" << CECRDepth
                 << " mode="
                 << (CurrentScopeKind == StepsEntry::ScopeKind::Full ? "full"
                                                                      : "cecr-slice")
                 << "\n";
        }
        if (IsCECRScope) {
          collectCecrSliceStepsFromCfgCandidates(
              AnchorInst, Func, Ctx.InstMap, SourceInfo.DefOriginValue,
              SourceInfo.DefOriginMSSAPhiId, NewSteps);
        } else {
          collectForwardStepsFromDefOrigin(
              DefNode, Func, Ctx.Svfg, NewSteps, nullptr,
              SourceInfo.DefOriginValue, SourceInfo.DefOriginMSSAPhiId);
        }
        if (IsCECRScope) {
          const auto FWDone = SteadyClock::now();
          errs() << "[DPPRule15] cecr.stage event=forward-steps.done"
                 << " func=" << (Func ? Func->getName() : StringRef("<null>"))
                 << " depth=" << CECRDepth
                 << " ms=" << elapsedMs(FWStart, FWDone)
                 << " entries=" << NewSteps.size() << "\n";
        }
      }
      for (const StepsEntry &NE : NewSteps) {
        addStepsUnique(It->second, NE.Steps, NE.Propagations, CurrentScopeKind,
                       CurrentScopeAnchor, CurrentScopeCallsite);
      }
    }

    errs() << "[DPPRule15] def.cache "
           << (ScopeHit ? "hit" : "miss")
           << " mode="
           << (CurrentScopeKind == StepsEntry::ScopeKind::Full ? "full"
                                                                : "cecr-slice")
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " def=";
    if (DefVal)
      errs() << *DefVal;
    else
      errs() << "<null>";
    errs() << "\n";
    dumpDefOriginCacheEntry(errs(), Func, DefVal, It->second, ScopeHit);

    // === free 后续同值流前缀匹配：找与当前 free 同对象的其它传播/使用 ===
    {
      StepsList &Entries = It->second;
      const bool AnchorSelfReachable =
          isInstructionRevisitReachableInFunction(AnchorInst);
      llvm::SmallVector<const StepsEntry *, 8> FreedEntries;
      for (const StepsEntry &E : Entries) {
        if (!isEntryInCurrentScope(E))
          continue;
        if (entryHasAnchorFreeUse(E, AnchorInst))
          FreedEntries.push_back(&E);
      }
      // CECR 虚拟 free：
      // 在 caller 侧，把“调用该 callee 的 actualparm 值流 steps”与
      // “callee 未被 kill 的 free steps（去首 load）”做一次合并，
      // 并作为 caller 的虚拟 free 结果写入 steps 缓存。
      // 注意：合并基底只允许“原始 caller 到 callsite 的条目”，
      // 不能再拿已虚拟化条目当基底二次拼接。
      if (VirtualCtx && VirtualCtx->CallSite == Anchor) {
        llvm::SmallVector<llvm::SmallVector<PtrStageStep, 16>, 8> BaseSteps;
        llvm::SmallVector<llvm::SmallVector<PtrStageStep, 16>, 8>
            MaterializedMerged;
        llvm::SmallVector<llvm::SmallVector<PtrStageStep, 16>, 8>
            MaterializedCaller;
        unsigned BaseEntries = 0;
        unsigned SkippedVirtualBase = 0;
        unsigned SyntheticBase = 0;

        auto addBaseStepsUnique =
            [&](ArrayRef<PtrStageStep> S) {
              for (const auto &B : BaseSteps) {
                if (stepsEqualNormalized(B, S))
                  return;
              }
              BaseSteps.emplace_back(S.begin(), S.end());
            };

        for (const StepsEntry &E : Entries) {
          if (!isEntryInCurrentScope(E))
            continue;
          bool HasAnchorActual = false;
          bool HasAnchorVirtualFree = false;
          for (const Propagation &U : E.Propagations) {
            if (U.Inst == AnchorInst && U.FromActualParm) {
              HasAnchorActual = true;
            }
            if (U.Kind == PropagationKind::FreeCall && U.Inst == AnchorInst &&
                (U.FreeKillMask & kFreeVirtualBit)) {
              HasAnchorVirtualFree = true;
            }
          }
          if (!HasAnchorActual)
            continue;
          if (HasAnchorVirtualFree) {
            ++SkippedVirtualBase;
            continue;
          }
          ++BaseEntries;
          addBaseStepsUnique(E.Steps);
        }
        if (BaseSteps.empty() && !SourceInfo.DefOriginSteps.empty()) {
          addBaseStepsUnique(SourceInfo.DefOriginSteps);
          SyntheticBase = 1;
        }
        for (const auto &B : BaseSteps)
          MaterializedCaller.push_back(B);
        for (const CECRVirtualFreeAtom &A : VirtualCtx->IncomingUnkilledSet) {
          llvm::SmallVector<PtrStageStep, 8> CETrimmed =
              trimFirstLoadForCrce(A.Steps);
          for (const auto &B : BaseSteps) {
            llvm::SmallVector<PtrStageStep, 16> Merged;
            Merged.append(B.begin(), B.end());
            Merged.append(CETrimmed.begin(), CETrimmed.end());
            MaterializedMerged.push_back(std::move(Merged));
          }
        }

        unsigned Cached = 0;
        for (size_t MI = 0; MI < MaterializedMerged.size(); ++MI) {
          const auto &Merged = MaterializedMerged[MI];
          uint8_t AtomMask = 0;
          if (!VirtualCtx->IncomingUnkilledSet.empty()) {
            const size_t AtomIdx = MI / std::max<size_t>(1, BaseSteps.size());
            if (AtomIdx < VirtualCtx->IncomingUnkilledSet.size())
              AtomMask = VirtualCtx->IncomingUnkilledSet[AtomIdx].FreeMask;
          }
          Propagation VU;
          VU.Kind = PropagationKind::FreeCall;
          VU.Inst = AnchorInst;
          VU.Func = Func;
          VU.FromActualParm = true;
          VU.FreeKillMask = static_cast<uint8_t>(AtomMask | kFreeVirtualBit);
          const Propagation One[] = {VU};
          const size_t Before = Entries.size();
          addStepsUnique(Entries, Merged, One, StepsEntry::ScopeKind::CECRSlice,
                         AnchorInst, VirtualCtx->CallSite);
          if (Entries.size() != Before)
            ++Cached;
        }

        FreedEntries.clear();
        for (const StepsEntry &E : Entries) {
          if (!isEntryInCurrentScope(E))
            continue;
          if (entryHasAnchorFreeUse(E, AnchorInst))
            FreedEntries.push_back(&E);
        }

        errs() << "[DPPRule15] cecr.virtual-free"
               << " event=cache"
               << " func="
               << (Func ? Func->getName() : StringRef("<null>"))
               << " depth=" << CECRDepth << " anchor_inst=";
        if (AnchorInst)
          errs() << *AnchorInst;
        else
          errs() << "<null>";
        errs() << " virtual_callsite_inst=";
        if (VirtualCtx->CallSite)
          errs() << *VirtualCtx->CallSite;
        else
          errs() << "<null>";
        errs() << " incoming_atoms=" << VirtualCtx->IncomingUnkilledSet.size()
               << " base_entries=" << BaseEntries
               << " synthetic_base=" << SyntheticBase
               << " skipped_virtual_base=" << SkippedVirtualBase
               << " cached=" << Cached
               << " freed_entries=" << FreedEntries.size()
               << " virtual_freed_steps="
               << (VirtualCtx->IncomingUnkilledSet.empty()
                       ? 0
                       : VirtualCtx->IncomingUnkilledSet.front().Steps.size())
               << "\n";
        if (!VirtualCtx->IncomingUnkilledSet.empty()) {
          errs() << "  ce_freed_steps=";
          dumpPtrStageSteps(errs(), VirtualCtx->IncomingUnkilledSet.front().Steps);
          errs() << "\n";
        }
        if (!MaterializedCaller.empty()) {
          errs() << "  caller_steps=";
          dumpPtrStageSteps(errs(), MaterializedCaller.front());
          errs() << "\n";
        }
        if (!MaterializedMerged.empty()) {
          errs() << "  merged_steps=";
          dumpPtrStageSteps(errs(), MaterializedMerged.front());
          errs() << "\n";
        }
      }

      auto isFreedEntryKilledCached = [&](const StepsEntry *FE) {
        if (!FE)
          return false;
        for (const Propagation &U : FE->Propagations) {
          if (U.Kind == PropagationKind::FreeCall && U.Inst == AnchorInst)
            return (U.FreeKillMask & kFreeKillBit) != 0;
        }
        return false;
      };
      bool HasUnkilledFreedByCache = false;
      for (const StepsEntry *FE : FreedEntries) {
        if (!isFreedEntryKilledCached(FE)) {
          HasUnkilledFreedByCache = true;
          break;
        }
      }

      // formalout 逃逸候选：
      // 仅保留 formalout->...->actualout 且 actualout 在优先跳数内可达 load 的节点。
      DenseMap<const Instruction *,
               llvm::SmallVector<const SVF::FormalOUTSVFGNode *, 2>>
          EscapeLoadToFormalOuts;
      if (HasUnkilledFreedByCache && Func && Ctx.Svfg) {
        const SVF::SVFFunction *SF = getSVFFunction(Func);
        if (SF && Ctx.Svfg->hasFormalOUTSVFGNodes(SF)) {
          auto &Formals = Ctx.Svfg->getFormalOUTSVFGNodes(SF);
          for (auto ItF = Formals.begin(), EndF = Formals.end(); ItF != EndF;
               ++ItF) {
            const SVF::SVFGNode *FN = Ctx.Svfg->getSVFGNode(*ItF);
            const auto *FOut = dyn_cast_or_null<SVF::FormalOUTSVFGNode>(FN);
            if (!FOut)
              continue;
            llvm::SmallVector<const SVF::ActualOUTSVFGNode *, 8> ActualOutNodes;
            collectActualOutNodesFromFormalOut(FOut, 8, ActualOutNodes);
            if (ActualOutNodes.empty())
              continue;
            bool Selected = false;
            for (const SVF::ActualOUTSVFGNode *AOut : ActualOutNodes) {
              llvm::SmallVector<const SVF::SVFGNode *, 8> LoadNodes;
              collectLoadsFromActualOutNode(AOut, 5, LoadNodes);
              for (const SVF::SVFGNode *LN : LoadNodes) {
                const auto *LI = dyn_cast_or_null<LoadInst>(getNodeInst(LN));
                if (!LI)
                  continue;
                auto &FVec = EscapeLoadToFormalOuts[LI];
                bool Seen = false;
                for (const SVF::FormalOUTSVFGNode *EF : FVec) {
                  if (EF == FOut) {
                    Seen = true;
                    break;
                  }
                }
                if (!Seen)
                  FVec.push_back(FOut);
                Selected = true;
              }
            }
            if (!Selected)
              continue;
          }
        }
      }

      DenseSet<const StepsEntry *> MatchedEntries;
      llvm::SmallVector<Propagation, 16> MatchedRelated;
      llvm::SmallVector<Propagation, 16> MatchedRelatedRaw;
      const Value *DanglingV =
          stripSlotCasts(PtrVal ? PtrVal : getDeallocPointerArg(Anchor));
      bool FoundKill = false;
      const Instruction *KillInst = nullptr;
      unsigned KillCandidates = 0;
      unsigned KillHits = 0;
      bool VirtualKillAdded = false;
      unsigned ParentKillCandidates = 0;
      unsigned ParentKillHits = 0;
      llvm::SmallVector<Propagation, 16> MatchedTrueUses;
      llvm::SmallVector<Propagation, 16> CoveredTrueUses;
      llvm::SmallVector<Propagation, 16> KillCandidateProps;
      llvm::SmallVector<const Instruction *, 16> KillInsts;
      llvm::SmallVector<Propagation, 16> CallPropCandidates;
      struct TrueUseRecord {
        Propagation Use;
        const StepsEntry *Cand = nullptr;
        const StepsEntry *Freed = nullptr;
        llvm::SmallVector<const Function *, 8> TraceFuncs;
        llvm::SmallVector<const CallBase *, 8> TraceCalls;
      };
      llvm::SmallVector<TrueUseRecord, 16> MatchedTrueUseRecords;
      struct KillRecord {
        Propagation Kill;
        const StepsEntry *Cand = nullptr;
        const StepsEntry *Freed = nullptr;
      };
      llvm::SmallVector<KillRecord, 16> KillRecords;
      auto addMatchedRelatedUnique = [&](const Propagation &U) {
        for (Propagation &EU : MatchedRelated) {
          if (EU.Kind == U.Kind && EU.Inst == U.Inst && EU.Func == U.Func &&
              EU.TailVal == U.TailVal) {
            if (U.FromActualParm)
              EU.FromActualParm = true;
            return;
          }
        }
        MatchedRelated.push_back(U);
      };
      auto addMatchedRelatedRawUnique = [&](const Propagation &U) {
        for (Propagation &EU : MatchedRelatedRaw) {
          if (EU.Kind == U.Kind && EU.Inst == U.Inst && EU.Func == U.Func &&
              EU.TailVal == U.TailVal) {
            if (U.FromActualParm)
              EU.FromActualParm = true;
            return;
          }
        }
        MatchedRelatedRaw.push_back(U);
      };
      auto addMatchedTrueUseUnique = [&](const Propagation &U) {
        for (Propagation &EU : MatchedTrueUses) {
          if (EU.Kind == U.Kind && EU.Inst == U.Inst && EU.Func == U.Func &&
              EU.TailVal == U.TailVal) {
            if (U.FromActualParm)
              EU.FromActualParm = true;
            return;
          }
        }
        MatchedTrueUses.push_back(U);
      };
      auto addKillInstUnique = [&](const Instruction *I) {
        if (!I)
          return;
        for (const Instruction *KI : KillInsts) {
          if (KI == I)
            return;
        }
        KillInsts.push_back(I);
      };
      auto addKillCandidateUnique = [&](const Propagation &U) {
        for (const Propagation &EU : KillCandidateProps) {
          if (EU.Kind == U.Kind && EU.Inst == U.Inst && EU.Func == U.Func &&
              EU.TailVal == U.TailVal) {
            return;
          }
        }
        KillCandidateProps.push_back(U);
      };
      auto addCallPropCandidateUnique = [&](const Propagation &U) {
        for (const Propagation &EU : CallPropCandidates) {
          if (EU.Kind == U.Kind && EU.Inst == U.Inst && EU.Func == U.Func &&
              EU.TailVal == U.TailVal) {
            return;
          }
        }
        CallPropCandidates.push_back(U);
      };
      auto addKillRecordUnique = [&](const Propagation &K, const StepsEntry *Cand,
                                     const StepsEntry *Freed) {
        for (KillRecord &R : KillRecords) {
          if (R.Kill.Kind == K.Kind && R.Kill.Inst == K.Inst &&
              R.Kill.Func == K.Func && R.Kill.TailVal == K.TailVal) {
            if (!R.Cand)
              R.Cand = Cand;
            if (!R.Freed)
              R.Freed = Freed;
            return;
          }
        }
        KillRecord R;
        R.Kill = K;
        R.Cand = Cand;
        R.Freed = Freed;
        KillRecords.push_back(R);
      };
      auto addMatchedTrueUseRecordUnique =
          [&](const Propagation &U, const StepsEntry *Cand,
              const StepsEntry *Freed,
              const llvm::SmallVector<const Function *, 8> *TraceFuncs,
              const llvm::SmallVector<const CallBase *, 8> *TraceCalls)
              -> TrueUseRecord * {
            for (TrueUseRecord &R : MatchedTrueUseRecords) {
              if (R.Use.Kind == U.Kind && R.Use.Inst == U.Inst &&
                  R.Use.Func == U.Func && R.Use.TailVal == U.TailVal) {
                if (!R.Cand)
                  R.Cand = Cand;
                if (!R.Freed)
                  R.Freed = Freed;
                if (R.TraceFuncs.empty() && TraceFuncs)
                  R.TraceFuncs.append(TraceFuncs->begin(), TraceFuncs->end());
                if (R.TraceCalls.empty() && TraceCalls)
                  R.TraceCalls.append(TraceCalls->begin(), TraceCalls->end());
                return &R;
              }
            }
            TrueUseRecord R;
            R.Use = U;
            R.Cand = Cand;
            R.Freed = Freed;
            if (TraceFuncs)
              R.TraceFuncs.append(TraceFuncs->begin(), TraceFuncs->end());
            if (TraceCalls)
              R.TraceCalls.append(TraceCalls->begin(), TraceCalls->end());
            MatchedTrueUseRecords.push_back(R);
            return &MatchedTrueUseRecords.back();
          };
      auto isNoBodyLikeCall = [](const CallBase *CB) {
        if (!CB)
          return true;
        const Function *Callee = CB->getCalledFunction();
        if (!Callee)
          return true;
        if (Callee->isDeclaration())
          return true;
        // ExtraDealloc wrappers (e.g., mosquitto__free) are treated
        // as no-body calls even when IR body exists.
        if (DPP::isExtraDeallocFunction(Callee->getName()))
          return true;
        return false;
      };
      // 中文注释：统一解析调用可达 callee（支持函数指针调用）。
      // 规则：
      // - 直接调用：取直接 callee；
      // - 间接调用：通过 actualparm + SVF callgraph 取候选 callee。
      auto resolveCallableCalleesFromPropagation =
          [&](const Propagation &U,
              llvm::SmallVectorImpl<const Function *> &OutCallees) {
            OutCallees.clear();
            const auto *CB = dyn_cast_or_null<CallBase>(U.Inst);
            if (!CB)
              return;
            if (const Function *Direct = CB->getCalledFunction()) {
              if (!Direct->isDeclaration() &&
                  !DPP::isExtraDeallocFunction(Direct->getName()))
                OutCallees.push_back(Direct);
              return;
            }
            if (!Ctx.CallGraph || !Ctx.Pag || !Ctx.Svfg || !U.FromActualParm)
              return;
            const SVF::ActualParmVFGNode *AP =
                findActualParmForPropagation(U, Ctx.Pag, Ctx.Svfg);
            if (!AP || !AP->getCallSite())
              return;
            SVF::PTACallGraph::FunctionSet Callees;
            Ctx.CallGraph->getCallees(AP->getCallSite(), Callees);
            SmallPtrSet<const Function *, 8> Dedup;
            for (const SVF::SVFFunction *SF : Callees) {
              const Function *CF = SF ? SF->getLLVMFun() : nullptr;
              if (!CF || CF->isDeclaration())
                continue;
              if (DPP::isExtraDeallocFunction(CF->getName()))
                continue;
              if (Dedup.insert(CF).second)
                OutCallees.push_back(CF);
            }
          };
      auto hasResolvableBodyForPropagation = [&](const Propagation &U) {
        llvm::SmallVector<const Function *, 4> CalleeCands;
        resolveCallableCalleesFromPropagation(U, CalleeCands);
        return !CalleeCands.empty();
      };
      auto isExternalNoBodyCall = [&](const Propagation &U) {
        const auto *CB = dyn_cast_or_null<CallBase>(U.Inst);
        if (!CB)
          return false;
        // 中文注释：只要 direct 或 indirect 能解析到有定义 callee，就不算 no-body。
        if (hasResolvableBodyForPropagation(U))
          return false;
        return isNoBodyLikeCall(CB);
      };
      auto isEscapeUseByFormalOut = [&](const StepsEntry *Cand,
                                        const StepsEntry *FreedE,
                                        const Propagation &U) {
        if (!Cand || !FreedE || U.Kind != PropagationKind::FormalOutPathLoad)
          return false;
        if (isFreedEntryKilledCached(FreedE))
          return false;
        const auto *LI = dyn_cast_or_null<LoadInst>(U.Inst);
        if (!LI)
          return false;

        auto stepsSameNormalized = [&](ArrayRef<PtrStageStep> A,
                                       ArrayRef<PtrStageStep> B) {
          auto NA = normalizeStepsForPrefixCompare(A);
          auto NB = normalizeStepsForPrefixCompare(B);
          if (NA.size() != NB.size())
            return false;
          for (size_t I = 0; I < NA.size(); ++I) {
            if (!stepEquals(NA[I], NB[I]))
              return false;
          }
          return true;
        };

        auto loadIt = EscapeLoadToFormalOuts.find(LI);
        if (loadIt == EscapeLoadToFormalOuts.end())
          return false;
        for (const SVF::FormalOUTSVFGNode *FOut : loadIt->second) {
          FormalOutBackwardMatch BM = collectFormalOutBackwardMatchToDefOrigin(
              FOut, Func, SourceInfo.DefOriginValue,
              SourceInfo.DefOriginMSSAPhiId, 32);
          if (!BM.Related)
            continue;

          llvm::SmallVector<PtrStageStep, 8> EscapeSteps;
          EscapeSteps.append(BM.BackwardSteps.rbegin(), BM.BackwardSteps.rend());
          const bool Same = stepsSameNormalized(EscapeSteps, FreedE->Steps);
          const bool Parent = stepsStrictParentPrefix(EscapeSteps, FreedE->Steps);
          const bool Hit = Same || Parent;
          errs() << "[DPPRule15] escape.check"
                 << " func=" << (Func ? Func->getName() : StringRef("<null>"))
                 << " anchor=";
          if (AnchorInst)
            errs() << *AnchorInst;
          else
            errs() << "<null>";
          errs() << " load=" << *LI
                 << " related=" << (BM.Related ? 1 : 0)
                 << " same=" << (Same ? 1 : 0)
                 << " parent=" << (Parent ? 1 : 0)
                 << " hit=" << (Hit ? 1 : 0) << "\n";
          if (Hit)
            return true;
        }
        return false;
      };
      auto appendFuncTraceUnique = [](llvm::SmallVector<const Function *, 8> &Dst,
                                      ArrayRef<const Function *> Src) {
        for (const Function *F : Src) {
          if (!F)
            continue;
          bool Seen = false;
          for (const Function *EF : Dst) {
            if (EF == F) {
              Seen = true;
              break;
            }
          }
          if (!Seen)
            Dst.push_back(F);
        }
      };
      enum class LazyCrceOutcome : uint8_t {
        NoSignal = 0,
        MustKill = 1,
        HasUse = 2,
      };
      DenseMap<size_t, LazyCrceOutcome> LazyCrceOutcomeCache;
      DenseMap<const Function *, std::unique_ptr<DominatorTree>> LazyCrceDTCaches;
      auto isCalleeVulnUseForLazy = [&](const Propagation &U) {
        if (!U.Inst)
          return false;
        if (isControlOnlyPropagationInst(U.Inst))
          return false;
        if (U.Kind == PropagationKind::FormalOutPathLoad)
          return true;
        if (U.Kind == PropagationKind::AliasXProcUse)
          return true;
        if (isLoadStoreUseByTailVal(U))
          return true;
        if (U.FromActualParm) {
          // 中文注释：actualparm 调用若无法解析到有定义 callee，按保守 use 处理；
          // 否则交给 CRCE 继续分析，不在此处直接判 use。
          if (!hasResolvableBodyForPropagation(U))
            return true;
        }
        if (U.Kind == PropagationKind::FreeCall)
          return true;
        return false;
      };
      auto ensureFullEntriesForDefOrigin =
          [&](const Function *Callee, const Value *DefOrigin) -> StepsList * {
        if (!Callee || !DefOrigin)
          return nullptr;
        auto &CalleeMap = gDefOriginStepsCache[Callee];
        auto ItC = CalleeMap.find(DefOrigin);
        if (ItC == CalleeMap.end())
          ItC = CalleeMap.try_emplace(DefOrigin, StepsList{}).first;
        bool HasFull = false;
        for (const StepsEntry &CE : ItC->second) {
          if (CE.Scope == StepsEntry::ScopeKind::Full) {
            HasFull = true;
            break;
          }
        }
        if (!HasFull) {
          const auto *DefInst = dyn_cast<Instruction>(DefOrigin);
          const SVF::SVFGNode *DefNode = nullptr;
          if (DefInst) {
            auto ItN = Ctx.InstMap->find(DefInst);
            if (ItN != Ctx.InstMap->end())
              DefNode = ItN->second;
          }
          if (DefNode) {
            StepsList NewSteps;
            collectForwardStepsFromDefOrigin(DefNode, Callee, Ctx.Svfg, NewSteps);
            for (const StepsEntry &NE : NewSteps) {
              addStepsUnique(ItC->second, NE.Steps, NE.Propagations,
                             StepsEntry::ScopeKind::Full, nullptr, nullptr);
            }
          }
        }
        return &ItC->second;
      };
      auto evaluateCrceOutcomeForCall = [&](const CallBase *CB,
                                            const Value *ActualV,
                                            ArrayRef<PtrStageStep>
                                                CallerObjectSteps)
          -> LazyCrceOutcome {
        if (!CB || !ActualV || !Ctx.Pag || !Ctx.Svfg)
          return LazyCrceOutcome::NoSignal;
        size_t CacheKey =
            hash_combine(CB, stripSlotCasts(ActualV), hashSteps(CallerObjectSteps));
        auto ItCache = LazyCrceOutcomeCache.find(CacheKey);
        if (ItCache != LazyCrceOutcomeCache.end())
          return ItCache->second;

        const auto *AP = findActualParmForCallArg(CB, ActualV, Ctx.Pag, Ctx.Svfg);
        if (!AP) {
          LazyCrceOutcomeCache[CacheKey] = LazyCrceOutcome::NoSignal;
          return LazyCrceOutcome::NoSignal;
        }

        llvm::SmallVector<const Function *, 4> CalleeCands;
        if (const Function *Direct = CB->getCalledFunction()) {
          if (!Direct->isDeclaration() &&
              !DPP::isExtraDeallocFunction(Direct->getName()))
            CalleeCands.push_back(Direct);
        } else if (Ctx.CallGraph && AP->getCallSite()) {
          SVF::PTACallGraph::FunctionSet Callees;
          Ctx.CallGraph->getCallees(AP->getCallSite(), Callees);
          SmallPtrSet<const Function *, 8> Dedup;
          for (const SVF::SVFFunction *SF : Callees) {
            const Function *CF = SF ? SF->getLLVMFun() : nullptr;
            if (!CF || CF->isDeclaration())
              continue;
            if (DPP::isExtraDeallocFunction(CF->getName()))
              continue;
            if (Dedup.insert(CF).second)
              CalleeCands.push_back(CF);
          }
        }
        if (CalleeCands.empty()) {
          LazyCrceOutcomeCache[CacheKey] = LazyCrceOutcome::NoSignal;
          return LazyCrceOutcome::NoSignal;
        }

        bool AnyMustKill = false;
        for (const Function *Callee : CalleeCands) {
          llvm::SmallVector<const SVF::FormalParmVFGNode *, 4> Formals;
          llvm::SmallVector<const Instruction *, 8> DefStores;
          collectCalleeDefOriginsFromActualParm(AP, Callee, Formals, DefStores);
          if (DefStores.empty())
            continue;

          llvm::SmallVector<const Instruction *, 16> CalleeKills;
          llvm::SmallVector<Propagation, 16> CalleeUses;
          SmallPtrSet<const Value *, 8> DefDedup;
          for (const Instruction *DS : DefStores) {
            if (!DS || !DefDedup.insert(DS).second)
              continue;
            StepsList *EntriesPtr = ensureFullEntriesForDefOrigin(Callee, DS);
            if (!EntriesPtr)
              continue;
            for (const StepsEntry &E : *EntriesPtr) {
              if (E.Scope != StepsEntry::ScopeKind::Full)
                continue;
              const bool SameRelated =
                  E.Steps.empty() ||
                  stepsPrefixMatchBeforeLast(E.Steps, CallerObjectSteps);
              const bool ParentRelated =
                  !SameRelated &&
                  stepsStrictParentPrefix(E.Steps, CallerObjectSteps);
              if (!SameRelated && !ParentRelated)
                continue;
              for (const Propagation &P : E.Propagations) {
                if (!P.Inst || P.Inst->getFunction() != Callee)
                  continue;
                if (const auto *SI = dyn_cast<StoreInst>(P.Inst)) {
                  if (isKillStoreByValue(SI, DanglingV, Ctx.Pag)) {
                    bool Seen = false;
                    for (const Instruction *KI : CalleeKills) {
                      if (KI == SI) {
                        Seen = true;
                        break;
                      }
                    }
                    if (!Seen)
                      CalleeKills.push_back(SI);
                    continue;
                  }
                }
                // CRCE use must be same-steps only; parent-steps can trigger
                // CRCE and kill reasoning, but must not be promoted to use.
                if (!SameRelated)
                  continue;
                if (!isCalleeVulnUseForLazy(P))
                  continue;
                bool SeenUse = false;
                for (const Propagation &EU : CalleeUses) {
                  if (EU.Kind == P.Kind && EU.Inst == P.Inst &&
                      EU.Func == P.Func && EU.TailVal == P.TailVal) {
                    SeenUse = true;
                    break;
                  }
                }
                if (!SeenUse)
                  CalleeUses.push_back(P);
              }
            }
          }

          if (CalleeKills.empty()) {
            if (!CalleeUses.empty()) {
              LazyCrceOutcomeCache[CacheKey] = LazyCrceOutcome::HasUse;
              return LazyCrceOutcome::HasUse;
            }
            continue;
          }

          bool HasUncovered = false;
          for (const Propagation &U : CalleeUses) {
            if (!U.Inst)
              continue;
            if (!isCoveredByKillInFunction(U.Inst, CalleeKills, LazyCrceDTCaches,
                                           AnchorInst)) {
              HasUncovered = true;
              break;
            }
          }
          if (HasUncovered) {
            LazyCrceOutcomeCache[CacheKey] = LazyCrceOutcome::HasUse;
            return LazyCrceOutcome::HasUse;
          }
          AnyMustKill = true;
        }

        LazyCrceOutcome Outc =
            AnyMustKill ? LazyCrceOutcome::MustKill : LazyCrceOutcome::NoSignal;
        LazyCrceOutcomeCache[CacheKey] = Outc;
        return Outc;
      };
      // 判断调用是否“有可解析函数体”：
      // 1) 直接调用且函数有定义；
      // 2) 间接调用通过 SVF callgraph + actualparm 解析到至少一个有定义 callee。
      auto hasResolvableBodyForCall = [&](const CallBase *CB,
                                          const Value *ActualV) -> bool {
        if (!CB)
          return false;
        if (const Function *Direct = CB->getCalledFunction()) {
          if (!Direct->isDeclaration() &&
              !DPP::isExtraDeallocFunction(Direct->getName()))
            return true;
        }
        if (!ActualV || !Ctx.Pag || !Ctx.Svfg || !Ctx.CallGraph)
          return false;
        const auto *AP = findActualParmForCallArg(CB, ActualV, Ctx.Pag, Ctx.Svfg);
        if (!AP || !AP->getCallSite())
          return false;
        SVF::PTACallGraph::FunctionSet Callees;
        Ctx.CallGraph->getCallees(AP->getCallSite(), Callees);
        for (const SVF::SVFFunction *SF : Callees) {
          const Function *CF = SF ? SF->getLLVMFun() : nullptr;
          if (!CF || CF->isDeclaration())
            continue;
          if (DPP::isExtraDeallocFunction(CF->getName()))
            continue;
          return true;
        }
        return false;
      };
      enum class LazyKillResult : uint8_t {
        Killed = 0,
        HasUse = 1,
        NoKill = 2,
      };
      enum class FreeEventKind : uint8_t {
        Use = 0,
        Kill = 1,
        Crce = 2,
        Propagate = 3,
      };
      struct FreeEvent {
        FreeEventKind Kind = FreeEventKind::Propagate;
        PropagationKind PropKind = PropagationKind::Normal;
        const Instruction *Inst = nullptr;
        const Function *Func = nullptr;
        llvm::SmallVector<PtrStageStep, 8> Steps;
        const CallBase *CallSite = nullptr;
        const Function *Callee = nullptr;
        bool ExternalNoBody = false;
        bool IsAnchorSelfFree = false;
      };
      struct FreeEventCollectResult {
        llvm::SmallVector<FreeEvent, 32> Events;
        bool AnyPathUse = false;
        bool AnyPathNoKill = false;
        bool AllPathsKilled = true;
      };
      enum class FreedVerdictKind : uint8_t {
        Killed = 0,
        HasUse = 1,
        Unkilled = 2,
      };
      struct FreedVerdict {
        const StepsEntry *Freed = nullptr;
        FreedVerdictKind Kind = FreedVerdictKind::Unkilled;
        const Instruction *KillInst = nullptr;
      };
      DominatorTree LocalDT(*const_cast<Function *>(Func));
      LoopInfo LocalLI(LocalDT);
      DenseMap<const StepsEntry *, FreedVerdict> FreedVerdicts;
      auto collectEventsForFreed = [&](const StepsEntry *FreedE)
          -> FreeEventCollectResult {
        FreeEventCollectResult Res;
        if (!FreedE || !AnchorInst || !Func) {
          Res.AllPathsKilled = false;
          Res.AnyPathNoKill = true;
          return Res;
        }

        const int CfgDepthLimit = Rule15CFGWindowDepth;
        const RetKillRequirement RetReq = getRetKillRequirement(Func);
        const auto *DefInst = dyn_cast_or_null<Instruction>(
            simplifyOriginValue(SourceInfo.DefOriginValue));
        struct RelatedCacheEntry {
          bool Inited = false;
          bool Related = false;
          llvm::SmallVector<PtrStageStep, 8> Steps;
        };
        DenseMap<const Instruction *, RelatedCacheEntry> RelatedCache;
        DenseMap<const Value *, unsigned> BestLoadRank;
        auto getRelatedSteps = [&](const Instruction *I,
                                   llvm::SmallVector<PtrStageStep, 8> &StepsOut)
            -> bool {
          StepsOut.clear();
          if (!I)
            return false;
          auto &CE = RelatedCache[I];
          if (!CE.Inited) {
            CE.Inited = true;
            auto ItN = Ctx.InstMap->find(I);
            if (ItN != Ctx.InstMap->end() && ItN->second) {
              if (!isDirectDefOrMSSAPhiRelatedFromNode(
                      ItN->second, DefInst, SourceInfo.DefOriginMSSAPhiId)) {
                CE.Related = false;
              } else {
              FormalOutBackwardMatch BM = collectBackwardMatchToDefOriginFromNode(
                  ItN->second, Func, SourceInfo.DefOriginValue,
                  SourceInfo.DefOriginMSSAPhiId, 24,
                  /*RequireSawStepForOriginMatch=*/false);
              CE.Related = BM.Related;
              if (BM.Related)
                CE.Steps.append(BM.BackwardSteps.rbegin(),
                                BM.BackwardSteps.rend());
              }
            }
          }
          if (!CE.Related)
            return false;
          StepsOut.append(CE.Steps.begin(), CE.Steps.end());
          return true;
        };
        auto appendEvent = [&](FreeEventKind K, PropagationKind PK,
                               const Instruction *I,
                               ArrayRef<PtrStageStep> Steps = {},
                               const CallBase *CS = nullptr,
                               const Function *Callee = nullptr,
                               bool ExtNoBody = false,
                               bool IsAnchorSelfFree = false) {
          FreeEvent E;
          E.Kind = K;
          E.PropKind = PK;
          E.Inst = I;
          E.Func = I ? I->getFunction() : Func;
          E.Steps.append(Steps.begin(), Steps.end());
          E.CallSite = CS;
          E.Callee = Callee;
          E.ExternalNoBody = ExtNoBody;
          E.IsAnchorSelfFree = IsAnchorSelfFree;
          Res.Events.push_back(std::move(E));
        };

        std::function<LazyKillResult(const BasicBlock *, const Instruction *,
                                     unsigned, bool,
                                     SmallPtrSetImpl<const BasicBlock *> &)>
            DFS = [&](const BasicBlock *BB, const Instruction *StartAfter,
                      unsigned Depth, bool SlotKilledIn,
                      SmallPtrSetImpl<const BasicBlock *> &PathVisited)
            -> LazyKillResult {
          if (!BB) {
            Res.AnyPathNoKill = true;
            Res.AllPathsKilled = false;
            return LazyKillResult::NoKill;
          }
          if (CfgDepthLimit >= 0 && static_cast<int>(Depth) > CfgDepthLimit) {
            Res.AnyPathNoKill = true;
            Res.AllPathsKilled = false;
            return LazyKillResult::NoKill;
          }
          if (!PathVisited.insert(BB).second) {
            // CFG cycle on current path: conservatively treat as unkilled path.
            Res.AnyPathNoKill = true;
            Res.AllPathsKilled = false;
            return LazyKillResult::NoKill;
          }

          bool SeenStart = (StartAfter == nullptr);
          bool SlotKilled = SlotKilledIn;
          for (const Instruction &I : *BB) {
            if (!SeenStart) {
              if (&I == StartAfter)
                SeenStart = true;
              continue;
            }

            if (RetReq.Kind == RetKillReqKind::ReturnSlotLoad) {
              if (const auto *SI = dyn_cast<StoreInst>(&I))
                updateRetSlotKillState(SI, RetReq.ReturnSlot, SlotKilled);
            }

            if (const auto *CBI = dyn_cast<CallBase>(&I)) {
              if (DPPRule15G::isDeallocCall(CBI)) {
                const bool IsSelf = (&I == AnchorInst);
                const bool AllowSelfUse =
                    IsSelf && isInstructionRevisitReachableInFunction(AnchorInst);
                if (IsSelf && AllowSelfUse &&
                    isListAdvanceSelfFree(CBI, LocalLI))
                  continue;
                if (IsSelf && !AllowSelfUse)
                  continue;

                bool MatchedUse = false;
                for (const Value *Arg : CBI->args()) {
                  if (!Arg || !Arg->getType()->isPointerTy())
                    continue;

                  llvm::SmallVector<PtrStageStep, 8> ArgSteps;
                  const SVF::ActualParmVFGNode *AP =
                      findActualParmForCallArg(CBI, Arg, Ctx.Pag, Ctx.Svfg);
                  if (AP) {
                    FormalOutBackwardMatch BM =
                        collectBackwardMatchToDefOriginFromNode(
                            AP, Func, SourceInfo.DefOriginValue,
                            SourceInfo.DefOriginMSSAPhiId, 24,
                            /*RequireSawStepForOriginMatch=*/false);
                    if (BM.Related)
                      ArgSteps.append(BM.BackwardSteps.rbegin(),
                                      BM.BackwardSteps.rend());
                  }
                  if (ArgSteps.empty()) {
                    const Instruction *ArgI = dyn_cast<Instruction>(Arg);
                    if (ArgI)
                      (void)getRelatedSteps(ArgI, ArgSteps);
                  }

                  llvm::SmallVector<PtrStageStep, 8> ArgNoCast;
                  for (const PtrStageStep &S : ArgSteps) {
                    if (S.Kind != PtrStageStepKind::Cast)
                      ArgNoCast.push_back(S);
                  }
                  const bool SameMatch =
                      stepsPrefixMatchBeforeLast(ArgNoCast, FreedE->Steps);
                  const bool ParentMatch =
                      !SameMatch &&
                      stepsStrictParentPrefix(ArgNoCast, FreedE->Steps);
                  const Function *Callee = CBI->getCalledFunction();
                  const bool HasBody = hasResolvableBodyForCall(CBI, Arg);
                  if (!SameMatch && !ParentMatch)
                    continue;
                  if (!HasBody) {
                    // 外部/库函数：仅 same steps 才算 use，parent 不放宽。
                    if (!SameMatch)
                      continue;
                    appendEvent(FreeEventKind::Use, PropagationKind::FreeCall, &I,
                                ArgNoCast, CBI, Callee, true, IsSelf);
                    MatchedUse = true;
                    break;
                  }
                  // 有函数体：same/parent 均可触发 CRCE。
                  appendEvent(FreeEventKind::Crce, PropagationKind::FreeCall, CBI,
                              ArgNoCast, CBI, Callee, false, IsSelf);
                  LazyCrceOutcome CO =
                      evaluateCrceOutcomeForCall(CBI, Arg, ArgNoCast);
                  if (CO == LazyCrceOutcome::HasUse) {
                    appendEvent(FreeEventKind::Use, PropagationKind::FreeCall,
                                CBI, ArgNoCast, CBI, Callee, false, IsSelf);
                    MatchedUse = true;
                    break;
                  }
                  if (CO == LazyCrceOutcome::MustKill) {
                    appendEvent(FreeEventKind::Kill, PropagationKind::FreeCall,
                                CBI, ArgNoCast, CBI, Callee, false, IsSelf);
                    return LazyKillResult::Killed;
                  }
                }

                if (MatchedUse) {
                  Res.AnyPathUse = true;
                  Res.AllPathsKilled = false;
                  return LazyKillResult::HasUse;
                }
              }
            }

            if (const auto *RI = dyn_cast<ReturnInst>(&I)) {
              if (SourceInfo.FormalParams.empty() && !SourceInfo.HasGlobalOrigin &&
                  returnSatisfiesRetKillReq(RI, RetReq, SlotKilled)) {
                appendEvent(FreeEventKind::Kill, PropagationKind::Normal, &I);
                return LazyKillResult::Killed;
              }
              Res.AnyPathNoKill = true;
              Res.AllPathsKilled = false;
              return LazyKillResult::NoKill;
            }

            if (const auto *SI = dyn_cast<StoreInst>(&I)) {
              llvm::SmallVector<PtrStageStep, 8> StoreSteps;
              if (!getRelatedSteps(SI, StoreSteps))
                continue;
              llvm::SmallVector<PtrStageStep, 8> NoCast;
              for (const PtrStageStep &S : StoreSteps) {
                if (S.Kind != PtrStageStepKind::Cast)
                  NoCast.push_back(S);
              }
              const bool KillByValue = isKillStoreByValue(SI, DanglingV, Ctx.Pag);
              if (KillByValue) {
                const bool StepsHit =
                    NoCast.empty() ||
                    stepsPrefixMatchBeforeLast(NoCast, FreedE->Steps) ||
                    stepsStrictParentPrefix(NoCast, FreedE->Steps);
                if (StepsHit) {
                  appendEvent(FreeEventKind::Kill, PropagationKind::Normal, &I,
                              NoCast);
                  return LazyKillResult::Killed;
                }
              }

              // 复用原严格规则：同 free 前缀下的 store 解引用算 use。
              if (!stepsStrictDerefStoreUse(NoCast, FreedE->Steps))
                continue;
              Propagation U;
              U.Kind = PropagationKind::Normal;
              U.Inst = SI;
              U.Func = SI->getFunction();
              U.FromActualParm = false;
              U.TailVal = SI->getPointerOperand();
              if (!isLoadStoreUseByTailVal(U))
                continue;
              appendEvent(FreeEventKind::Use, PropagationKind::Normal, &I,
                          NoCast);
              Res.AnyPathUse = true;
              Res.AllPathsKilled = false;
              return LazyKillResult::HasUse;
            }

            if (const auto *LI = dyn_cast<LoadInst>(&I)) {
              llvm::SmallVector<PtrStageStep, 8> LoadSteps;
              if (!getRelatedSteps(LI, LoadSteps))
                continue;
              llvm::SmallVector<PtrStageStep, 8> LoadNoCast;
              for (const PtrStageStep &S : LoadSteps) {
                if (S.Kind != PtrStageStepKind::Cast)
                  LoadNoCast.push_back(S);
              }
              const bool SameMatch =
                  stepsPrefixMatchBeforeLast(LoadNoCast, FreedE->Steps);
              const bool ParentMatch =
                  !SameMatch &&
                  stepsStrictParentPrefix(LoadNoCast, FreedE->Steps);
              if (!SameMatch && !ParentMatch)
                continue;
              // 返回槽 load（仅用于 ret）不应在这里提前当作 use，
              // 交给后面的 ReturnInst + return-slot 规则统一判定。
              if (RetReq.Kind == RetKillReqKind::ReturnSlotLoad &&
                  RetReq.ReturnSlot) {
                const Value *Ptr = stripSlotCasts(LI->getPointerOperand());
                if (Ptr && sameValueOrCasts(Ptr, RetReq.ReturnSlot)) {
                  bool UsedByRet = false;
                  bool UsedByNonRet = false;
                  for (const User *U : LI->users()) {
                    const auto *UI = dyn_cast<Instruction>(U);
                    if (!UI)
                      continue;
                    if (isa<ReturnInst>(UI))
                      UsedByRet = true;
                    else if (!isa<DbgInfoIntrinsic>(UI))
                      UsedByNonRet = true;
                  }
                  if (UsedByRet && !UsedByNonRet)
                    continue;
                }
              }
              const Value *Slot = stripSlotCasts(LI->getPointerOperand());
              if (Slot) {
                unsigned Rank = static_cast<unsigned>(LoadNoCast.size());
                auto ItBest = BestLoadRank.find(Slot);
                if (ItBest != BestLoadRank.end() && Rank > ItBest->second)
                  continue;
                BestLoadRank[Slot] = Rank;
              }
              // 复用原严格规则：free 前缀后额外一个 load，且 ptrop 命中 TailVal。
              Propagation U;
              U.Kind = PropagationKind::Normal;
              U.Inst = LI;
              U.Func = LI->getFunction();
              U.FromActualParm = false;
              U.TailVal = LI->getPointerOperand();
              if (LI->getType()->isPointerTy() &&
                  stepsStrictDerefLoadUse(LoadNoCast, FreedE->Steps) &&
                  isLoadStoreUseByTailVal(U)) {
                appendEvent(FreeEventKind::Use, PropagationKind::Normal, &I,
                            LoadNoCast);
                Res.AnyPathUse = true;
                Res.AllPathsKilled = false;
                return LazyKillResult::HasUse;
              }
              bool SawCall = false;
              for (const User *U : LI->users()) {
                const auto *CB = dyn_cast<CallBase>(U);
                if (!CB)
                  continue;
                bool UsesThisLoad = false;
                for (const Value *Arg : CB->args()) {
                  if (Arg == LI) {
                    UsesThisLoad = true;
                    break;
                  }
                }
                if (!UsesThisLoad)
                  continue;
                SawCall = true;
                const Function *Callee = CB->getCalledFunction();
                const bool HasBody = hasResolvableBodyForCall(CB, LI);
                if (!HasBody) {
                  // 外部/库函数：仅 same steps 才算 use，parent 不放宽。
                  if (!SameMatch)
                    continue;
                  appendEvent(FreeEventKind::Use, PropagationKind::Normal,
                              CB, LoadNoCast, CB, Callee, true);
                  Res.AnyPathUse = true;
                  Res.AllPathsKilled = false;
                  return LazyKillResult::HasUse;
                }
                // 有函数体：same/parent 均可触发 CRCE。
                appendEvent(FreeEventKind::Crce, PropagationKind::Normal, CB,
                            LoadNoCast, CB, Callee, false);
                LazyCrceOutcome CO =
                    evaluateCrceOutcomeForCall(CB, LI, LoadNoCast);
                if (CO == LazyCrceOutcome::HasUse) {
                  appendEvent(FreeEventKind::Use, PropagationKind::Normal, CB,
                              LoadNoCast, CB, Callee, false);
                  Res.AnyPathUse = true;
                  Res.AllPathsKilled = false;
                  return LazyKillResult::HasUse;
                }
                if (CO == LazyCrceOutcome::MustKill) {
                  appendEvent(FreeEventKind::Kill, PropagationKind::Normal, CB,
                              LoadNoCast, CB, Callee, false);
                  return LazyKillResult::Killed;
                }
              }
              if (!SawCall)
                appendEvent(FreeEventKind::Propagate, PropagationKind::Normal, &I,
                            LoadNoCast);
            }
          }

          if (succ_empty(BB)) {
            PathVisited.erase(BB);
            Res.AnyPathNoKill = true;
            Res.AllPathsKilled = false;
            return LazyKillResult::NoKill;
          }

          bool AnySuccUse = false;
          bool AnySuccNoKill = false;
          for (const BasicBlock *Succ : successors(BB)) {
            LazyKillResult SuccRes =
                DFS(Succ, nullptr, Depth + 1, SlotKilled, PathVisited);
            if (SuccRes == LazyKillResult::HasUse)
              AnySuccUse = true;
            else if (SuccRes == LazyKillResult::NoKill)
              AnySuccNoKill = true;
          }
          PathVisited.erase(BB);
          if (AnySuccUse)
            return LazyKillResult::HasUse;
          if (AnySuccNoKill)
            return LazyKillResult::NoKill;
          return LazyKillResult::Killed;
        };

        SmallPtrSet<const BasicBlock *, 32> PathVisited;
        (void)DFS(AnchorInst->getParent(), AnchorInst, 0, false, PathVisited);
        return Res;
      };
      auto processCandidateAgainstFreed =
          [&](const StepsEntry *Cand, const StepsEntry *FreedE,
              const llvm::SmallVector<const Function *, 8> *TraceFuncs,
              const llvm::SmallVector<const CallBase *, 8> *TraceCalls) {
        if (!Cand || !FreedE)
          return;
        // 同一 DefOrigin（含经 MSSAPHI 回溯命中）下，steps 为空的 store
        // 仍可作为“根指针 store kill”。
        // 该分支用于覆盖“store 直接替代最后一个 load”的场景，
        // 不依赖 Cand/Freed 的 steps 前缀匹配。
        bool RootStoreKillHit = false;
        if (Cand->Steps.empty()) {
          for (const Propagation &U : Cand->Propagations) {
            const auto *SI = dyn_cast_or_null<StoreInst>(U.Inst);
            if (!SI)
              continue;
            if (!isPropagationReachableFromAnchor(AnchorInst, U))
              continue;
            if (!isKillStoreByValue(SI, DanglingV, Ctx.Pag))
              continue;
            auto ItNode = Ctx.InstMap->find(SI);
            if (ItNode == Ctx.InstMap->end() || !ItNode->second)
              continue;
            FormalOutBackwardMatch BM = collectBackwardMatchToDefOriginFromNode(
                ItNode->second, Func, SourceInfo.DefOriginValue,
                SourceInfo.DefOriginMSSAPhiId, 24,
                /*RequireSawStepForOriginMatch=*/false);
            if (!BM.Related)
              continue;
            ++KillCandidates;
            ++KillHits;
            addKillCandidateUnique(U);
            addKillInstUnique(SI);
            addKillRecordUnique(U, Cand, FreedE);
            RootStoreKillHit = true;
          }
          if (RootStoreKillHit)
            return;
        }
        const bool PrefixMatch =
            stepsPrefixMatchBeforeLast(Cand->Steps, FreedE->Steps);
        const bool ParentPrefixOnly =
            !PrefixMatch &&
            stepsStrictParentPrefix(Cand->Steps, FreedE->Steps);
        if (!PrefixMatch && !ParentPrefixOnly)
          return;
        const auto *DefOriginStoreInst = dyn_cast_or_null<StoreInst>(
            dyn_cast_or_null<Instruction>(
                simplifyOriginValue(SourceInfo.DefOriginValue)));
        MatchedEntries.insert(Cand);
        for (const Propagation &U : Cand->Propagations) {
          addMatchedRelatedRawUnique(U);
          // 分析点自身 free：不直接记为 use，交由后续 kill/可达性路径裁决。
          if (U.Inst == AnchorInst) {
            if (AnchorSelfReachable)
              addMatchedRelatedUnique(U);
            continue;
          }
          // 仅保留 free 之后 CFG 前向可达的 use/传播。
          if (!U.Inst)
            continue;
          const bool IsEscapeUse = isEscapeUseByFormalOut(Cand, FreedE, U);
          if (!IsEscapeUse && !isPropagationReachableFromAnchor(AnchorInst, U))
            continue;
          addMatchedRelatedUnique(U);

          // 父指针传播匹配：仅用于补齐 CRCE 的调用传播候选，
          // 不在当前层直接把该条目作为 use/kill 裁决。
          if (ParentPrefixOnly) {
            if (U.FromActualParm) {
              if (hasResolvableBodyForPropagation(U))
                addCallPropCandidateUnique(U);
            }
            continue;
          }

          bool IsKillRelated = false;
          // kill 候选收集：不提前终止，后续统一裁决。
          if (isKillRelevantSteps(Cand->Steps)) {
            if (const auto *SI = dyn_cast<StoreInst>(U.Inst)) {
              ++KillCandidates;
              if (isKillStoreByValue(SI, DanglingV, Ctx.Pag)) {
                IsKillRelated = true;
                ++KillHits;
                addKillCandidateUnique(U);
                addKillInstUnique(SI);
                addKillRecordUnique(U, Cand, FreedE);
              }
            }
          }
          if (IsKillRelated)
            continue;

          // 路径级 DefOrigin 截断：
          // 若 anchor -> DefOriginStore -> UseInst 可达，且不存在“先到达 UseInst 再遇到 DefOriginStore”的路径，
          // 则该 Use 仅存在于已被 DefOrigin 重定义覆盖的路径上，按 kill 处理并继续分析其它路径。
          if (DefOriginStoreInst && AnchorInst && U.Inst &&
              DefOriginStoreInst->getFunction() == Func &&
              U.Inst->getFunction() == Func &&
              isInstructionForwardReachableInFunction(AnchorInst,
                                                      DefOriginStoreInst) &&
              isInstructionForwardReachableInFunction(DefOriginStoreInst,
                                                      U.Inst)) {
            DenseSet<const Instruction *> DefOriginKillSet;
            DefOriginKillSet.insert(DefOriginStoreInst);
            const bool ReachUseBeforeDefOrigin =
                isReachableFromAnchorBeforeAnyKill(AnchorInst, U.Inst,
                                                   DefOriginKillSet);
            if (!ReachUseBeforeDefOrigin) {
              Propagation K;
              K.Kind = PropagationKind::Normal;
              K.Inst = DefOriginStoreInst;
              K.Func = DefOriginStoreInst->getFunction();
              K.FromActualParm = false;
              K.TailVal = DefOriginStoreInst->getPointerOperand();
              ++KillCandidates;
              ++KillHits;
              addKillCandidateUnique(K);
              addKillInstUnique(K.Inst);
              addKillRecordUnique(K, Cand, FreedE);
              if (Rule15LoopDebug) {
                errs() << "[DPPRule15] loop.probe.deforigin-pathkill"
                       << " func="
                       << (Func ? Func->getName() : StringRef("<null>"))
                       << " anchor=";
                if (AnchorInst)
                  errs() << *AnchorInst;
                else
                  errs() << "<null>";
                errs() << " use_inst=";
                if (U.Inst)
                  errs() << *U.Inst;
                else
                  errs() << "<null>";
                errs() << " deforigin_store=" << *DefOriginStoreInst << "\n";
              }
              continue;
            }
          }

          // uaf/df 语义 use 判定（去 cast 后 steps 已比较）：
          // - 子指针解引用 use：Freed steps 作为前缀，后续出现额外 load；
          //   命中即算 use（含控制使用，如 switch/icmp）。
          // - 其余控制传播（icmp/br/ret/phi）不算 use；
          // - load/store 可由 ptrop == TailVal 触发 use；
          // - actualparam 且目标函数无函数体（库函数）算 use；
          // - 非锚点 free（双重释放）算 use。
          bool IsVulnUse = false;
          const bool IsAnchorSelfFree =
              (U.Kind == PropagationKind::FreeCall && U.Inst == AnchorInst);
          const bool IsChildDerefUse =
              stepsHasDerefLoadAfterFreedPrefix(Cand->Steps, FreedE->Steps);
          if (IsChildDerefUse)
            IsVulnUse = true;
          else if (isControlOnlyPropagationInst(U.Inst))
            IsVulnUse = false;
          else if (U.Kind == PropagationKind::AliasXProcUse)
            IsVulnUse = true;
          else if (IsEscapeUse)
            IsVulnUse = true;
          else if (isLoadStoreUseByTailVal(U))
            IsVulnUse = true;
          else if (IsAnchorSelfFree) {
            if (!AnchorSelfReachable) {
              IsVulnUse = false;
            } else {
              const auto *SelfCB = dyn_cast_or_null<CallBase>(U.Inst);
              IsVulnUse = !(SelfCB && isListAdvanceSelfFree(SelfCB, LocalLI));
            }
          } else if (U.FromActualParm && isExternalNoBodyCall(U))
            IsVulnUse = true;
          else if (U.Kind == PropagationKind::FreeCall)
            IsVulnUse = true;

          if (IsVulnUse) {
            addMatchedTrueUseUnique(U);
            TrueUseRecord *R = addMatchedTrueUseRecordUnique(
                U, Cand, FreedE, TraceFuncs, TraceCalls);
            if (IsEscapeUse && R) {
              llvm::SmallVector<const Function *, 16> EscapeFuncs;
              collectEscapeUseFunctionsFromLoad(U.Inst, Ctx.InstMap, EscapeFuncs);
              appendFuncTraceUnique(R->TraceFuncs, EscapeFuncs);
            }
          }

          // 后续可进入 callee 的调用传播候选（actualparm 且 callee 有函数体）。
          if (U.FromActualParm) {
            if (hasResolvableBodyForPropagation(U))
              addCallPropCandidateUnique(U);
          }
        }
      };
      auto decideFreedStatus = [&](const StepsEntry *FreedE) -> FreedVerdict {
        FreedVerdict V;
        V.Freed = FreedE;
        if (!FreedE)
          return V;
        if (Rule15LoopDebug) {
          errs() << "[DPPRule15] loop.probe"
                 << " func="
                 << (Func ? Func->getName() : StringRef("<null>"))
                 << " anchor=";
          if (AnchorInst)
            errs() << *AnchorInst;
          else
            errs() << "<null>";
          errs() << " freed_steps=";
          dumpPtrStageSteps(errs(), FreedE->Steps);
          errs() << "\n";
        }
        if (isFreedEntryKilledCached(FreedE)) {
          V.Kind = FreedVerdictKind::Killed;
          return V;
        }

        FreeEventCollectResult ER = collectEventsForFreed(FreedE);
        LazyKillResult LRes = LazyKillResult::NoKill;
        if (ER.AnyPathUse)
          LRes = LazyKillResult::HasUse;
        else if (ER.AllPathsKilled && !ER.AnyPathNoKill)
          LRes = LazyKillResult::Killed;

        const FreeEvent *KillEv = nullptr;
        const FreeEvent *UseEv = nullptr;
        for (const FreeEvent &E : ER.Events) {
          if (!KillEv && E.Kind == FreeEventKind::Kill)
            KillEv = &E;
          if (!UseEv && E.Kind == FreeEventKind::Use)
            UseEv = &E;
        }
        if (Rule15LoopDebug && LRes == LazyKillResult::HasUse) {
          const bool UseEvValid = (UseEv != nullptr);
          const bool IsSelfInst = (UseEv && UseEv->Inst == AnchorInst);
          const bool IsFreeKind =
              (UseEv && UseEv->PropKind == PropagationKind::FreeCall);
          const bool CrossIter =
              isPotentialCrossIterationUse(AnchorInst, AnchorInst, LocalLI);
          errs() << "[DPPRule15] loop.probe.selffree"
                 << " stage=early-gate"
                 << " func="
                 << (Func ? Func->getName() : StringRef("<null>"))
                 << " useev=" << (UseEvValid ? 1 : 0)
                 << " self_inst=" << (IsSelfInst ? 1 : 0)
                 << " free_kind=" << (IsFreeKind ? 1 : 0)
                 << " cross_iter=" << (CrossIter ? 1 : 0)
                 << " anchor=";
          if (AnchorInst)
            errs() << *AnchorInst;
          else
            errs() << "<null>";
          if (UseEv && UseEv->Inst) {
            errs() << " use_inst=" << *UseEv->Inst;
          }
          errs() << "\n";
        }
        if (LRes == LazyKillResult::HasUse && UseEv &&
            UseEv->Inst == AnchorInst &&
            UseEv->PropKind == PropagationKind::FreeCall &&
            isPotentialCrossIterationUse(AnchorInst, AnchorInst, LocalLI)) {
          const bool HasVarGep = hasVarGepInSteps(FreedE->Steps);
          bool SuppressSelf = false;
          if (!HasVarGep) {
            const auto *SelfCB = dyn_cast_or_null<CallBase>(AnchorInst);
            SuppressSelf = (SelfCB && isListAdvanceSelfFree(SelfCB, LocalLI));
          }
          if (Rule15LoopDebug) {
            errs() << "[DPPRule15] loop.probe.selffree"
                   << " stage=early"
                   << " func="
                   << (Func ? Func->getName() : StringRef("<null>"))
                   << " has_var_gep=" << (HasVarGep ? 1 : 0)
                   << " suppress=" << (SuppressSelf ? 1 : 0)
                   << " anchor=";
            if (AnchorInst)
              errs() << *AnchorInst;
            else
              errs() << "<null>";
            errs() << "\n";
          }
          if (SuppressSelf)
            LRes = LazyKillResult::NoKill;
        }
        if (LRes == LazyKillResult::Killed) {
          Propagation K;
          K.Kind = KillEv ? KillEv->PropKind : PropagationKind::Normal;
          K.Inst = KillEv ? KillEv->Inst : AnchorInst;
          K.Func = K.Inst ? K.Inst->getFunction() : Func;
          K.FromActualParm = isa_and_nonnull<CallBase>(K.Inst);
          ++KillCandidates;
          ++KillHits;
          addKillCandidateUnique(K);
          addKillInstUnique(K.Inst ? K.Inst : AnchorInst);
          addKillRecordUnique(K, nullptr, FreedE);
          errs() << "[DPPRule15] free.decide"
                 << " anchor=" << *AnchorInst
                 << " result=kill"
                 << " kill_inst=";
          if (K.Inst)
            errs() << *K.Inst;
          else
            errs() << "<null>";
          errs() << " steps=";
          dumpPtrStageSteps(errs(), FreedE->Steps);
          errs() << "\n";
          V.Kind = FreedVerdictKind::Killed;
          V.KillInst = K.Inst;
          return V;
        }
        if (LRes == LazyKillResult::HasUse && Rule15LoopDebug) {
          errs() << "[DPPRule15] free.decide"
                 << " anchor=" << *AnchorInst
                 << " result=defer-use-to-processCandidate"
                 << " use_inst=";
          if (UseEv && UseEv->Inst)
            errs() << *UseEv->Inst;
          else
            errs() << "<null>";
          errs() << " steps=";
          dumpPtrStageSteps(errs(), FreedE->Steps);
          errs() << "\n";
        }
        const size_t PrevUseRecN = MatchedTrueUseRecords.size();
        const size_t PrevKillRecN = KillRecords.size();

        for (const StepsEntry &Cand : Entries) {
          if (!isEntryInCurrentScope(Cand))
            continue;
          processCandidateAgainstFreed(&Cand, FreedE, &CurTraceFuncs,
                                       &CurTraceCalls);
        }
        // 取消 anchor-self 的二次补 use，避免“可回到自身即直接判 use”的短接。

        bool HasUse = false;
        for (size_t I = PrevUseRecN, E = MatchedTrueUseRecords.size(); I < E;
             ++I) {
          if (MatchedTrueUseRecords[I].Freed == FreedE) {
            HasUse = true;
            break;
          }
        }
        bool HasKill = false;
        const Instruction *LocalKillInst = nullptr;
        for (size_t I = PrevKillRecN, E = KillRecords.size(); I < E; ++I) {
          if (KillRecords[I].Freed != FreedE)
            continue;
          HasKill = true;
          if (!LocalKillInst)
            LocalKillInst = KillRecords[I].Kill.Inst;
        }
        if (HasUse)
          V.Kind = FreedVerdictKind::HasUse;
        else if (HasKill) {
          V.Kind = FreedVerdictKind::Killed;
          V.KillInst = LocalKillInst;
        } else
          V.Kind = FreedVerdictKind::Unkilled;

        errs() << "[DPPRule15] free.decide"
               << " anchor=" << *AnchorInst
               << " result="
               << (V.Kind == FreedVerdictKind::Killed
                       ? "kill"
                       : (V.Kind == FreedVerdictKind::HasUse ? "use"
                                                             : "unkilled"))
               << " steps=";
        dumpPtrStageSteps(errs(), FreedE->Steps);
        errs() << "\n";
        return V;
      };
      for (const StepsEntry *FreedE : FreedEntries) {
        if (!FreedE)
          continue;
        FreedVerdicts[FreedE] = decideFreedStatus(FreedE);
      }
      // 循环抑制：仅对“跨迭代候选 use”做 var-index 单调性校验。
      llvm::SmallVector<Propagation, 16> LoopSuppressedUses;
      if (!MatchedTrueUses.empty()) {
        DominatorTree DT(*const_cast<Function *>(Func));
        LoopInfo LI(DT);

        auto collectVarIndices = [&](const StepsEntry *Cand,
                                     const StepsEntry *Freed,
                                     llvm::SmallVectorImpl<const Value *> &OutIdxs) {
          if (!Cand || !Freed)
            return;
          const size_t PrefixLen = getFreedComparePrefixLen(Freed->Steps);
          const size_t Limit = std::min(PrefixLen, Cand->Steps.size());
          SmallPtrSet<const Value *, 8> Dedup;
          for (size_t SI = 0; SI < Limit; ++SI) {
            const PtrStageStep &S = Cand->Steps[SI];
            if (S.Kind != PtrStageStepKind::Gep)
              continue;
            size_t VarPos = 0;
            for (size_t I = 0, E = S.Indices.size(); I < E; ++I) {
              if (S.Indices[I] != kVarIndexSentinel)
                continue;
              if (VarPos >= S.IndexValues.size())
                continue;
              const Value *Idx = S.IndexValues[VarPos++];
              if (!Idx || !Dedup.insert(Idx).second)
                continue;
              OutIdxs.push_back(Idx);
            }
          }
        };

        llvm::SmallVector<Propagation, 16> FilteredTrueUses;
        for (const Propagation &U : MatchedTrueUses) {
          const TrueUseRecord *Rec = nullptr;
          for (const TrueUseRecord &TR : MatchedTrueUseRecords) {
            if (TR.Use.Kind == U.Kind && TR.Use.Inst == U.Inst &&
                TR.Use.Func == U.Func && TR.Use.TailVal == U.TailVal) {
              Rec = &TR;
              break;
            }
          }
          if (!Rec || !U.Inst ||
              !isPotentialCrossIterationUse(AnchorInst, U.Inst, LI)) {
            const bool IsAnchorSelfFreeUse =
                (U.Kind == PropagationKind::FreeCall && U.Inst == AnchorInst);
            const bool CrossIter =
                (U.Inst && isPotentialCrossIterationUse(AnchorInst, U.Inst, LI));
            bool SuppressSelfNoRec = false;
            if (!Rec && IsAnchorSelfFreeUse && CrossIter) {
              const auto *SelfCB = dyn_cast_or_null<CallBase>(U.Inst);
              SuppressSelfNoRec =
                  (SelfCB && isListAdvanceSelfFree(SelfCB, LI));
              if (SuppressSelfNoRec)
                LoopSuppressedUses.push_back(U);
            }
            if (Rule15LoopDebug && U.Kind == PropagationKind::FreeCall &&
                U.Inst == AnchorInst) {
              errs() << "[DPPRule15] loop.probe.selffree"
                     << " stage=late-gate"
                     << " func="
                     << (Func ? Func->getName() : StringRef("<null>"))
                     << " rec=" << (Rec ? 1 : 0)
                     << " inst=" << (U.Inst ? 1 : 0)
                     << " cross_iter=" << (CrossIter ? 1 : 0)
                     << " suppress_no_rec=" << (SuppressSelfNoRec ? 1 : 0)
                     << " anchor=";
              if (AnchorInst)
                errs() << *AnchorInst;
              else
                errs() << "<null>";
              errs() << "\n";
            }
            if (!SuppressSelfNoRec)
              FilteredTrueUses.push_back(U);
            continue;
          }

          llvm::SmallVector<const Value *, 8> VarIdxVals;
          collectVarIndices(Rec->Cand, Rec->Freed, VarIdxVals);
          if (VarIdxVals.empty()) {
            // 无 var 索引：若是 anchor 自身 free，尝试链表推进豁免。
            const bool IsAnchorSelfFreeUse =
                (U.Kind == PropagationKind::FreeCall && U.Inst == AnchorInst);
            bool SuppressSelf = false;
            if (IsAnchorSelfFreeUse && Rec->Freed &&
                !hasVarGepInSteps(Rec->Freed->Steps)) {
              const auto *SelfCB = dyn_cast_or_null<CallBase>(U.Inst);
              SuppressSelf = (SelfCB && isListAdvanceSelfFree(SelfCB, LI));
              if (Rule15LoopDebug) {
                errs() << "[DPPRule15] loop.probe.selffree"
                       << " stage=late"
                       << " func="
                       << (Func ? Func->getName() : StringRef("<null>"))
                       << " has_var_gep=0"
                       << " suppress=" << (SuppressSelf ? 1 : 0)
                       << " anchor=";
                if (AnchorInst)
                  errs() << *AnchorInst;
                else
                  errs() << "<null>";
                errs() << "\n";
              }
            }
            if (SuppressSelf)
              LoopSuppressedUses.push_back(U);
            else
              FilteredTrueUses.push_back(U);
            continue;
          }

          bool AllMonotonic = true;
          for (const Value *IdxV : VarIdxVals) {
            if (!isMonotonicVarIndexInLoop(IdxV, U.Inst, LI, Ctx.InstMap,
                                           Ctx.Svfg)) {
              AllMonotonic = false;
              break;
            }
          }

          if (AllMonotonic)
            LoopSuppressedUses.push_back(U);
          else
            FilteredTrueUses.push_back(U);
        }
        MatchedTrueUses.swap(FilteredTrueUses);

        // 被循环单调性证明为“不同迭代不同对象”的项：
        // 从 related 中也移除，避免再按 propagate/use 参与后续统计与判定。
        auto samePropagation = [](const Propagation &A, const Propagation &B) {
          return A.Kind == B.Kind && A.Inst == B.Inst && A.Func == B.Func &&
                 A.TailVal == B.TailVal;
        };
        llvm::SmallVector<Propagation, 16> FilteredRelated;
        for (const Propagation &R : MatchedRelated) {
          bool Suppressed = false;
          for (const Propagation &S : LoopSuppressedUses) {
            if (samePropagation(R, S)) {
              Suppressed = true;
              break;
            }
          }
          if (!Suppressed)
            FilteredRelated.push_back(R);
        }
        MatchedRelated.swap(FilteredRelated);
      }

      // 阶段1-3：caller-callee 递归（depth<=3）分析与防环。
      // 仅在临时对象中合并 steps，不改写 caller/callee 原缓存。
      static constexpr unsigned kCrceMaxDepth = 3;
      llvm::SmallVector<CrceEdge, 16> CrceEdges;
      llvm::SmallVector<CrceMergedEntry, 64> CrceMergedEntries;
      DenseSet<size_t> CrceVisitedEdge;
      DenseMap<size_t, llvm::SmallVector<CrceSummaryKey, 4>> CrceSummaryCache;
      DenseMap<const Function *, std::unique_ptr<DominatorTree>> CrceDTCaches;
      DenseMap<const Function *, std::unique_ptr<PostDominatorTree>>
          ParentKillPDTCaches;

      struct CrcePending {
        const Function *Caller = nullptr;
        const CallBase *CallSite = nullptr;
        const Function *Callee = nullptr;
        const SVF::ActualParmVFGNode *ActualParm = nullptr;
        const Instruction *AnchorGateway = nullptr;
        unsigned Depth = 0;
        llvm::SmallVector<PtrStageStep, 16> CallerSteps;
        llvm::SmallVector<const Function *, 8> TraceFuncs;
        llvm::SmallVector<const CallBase *, 8> TraceCalls;
      };
      auto appendCallAdjDedup =
          [](llvm::SmallVectorImpl<const CallBase *> &Out,
             const CallBase *CB) {
            if (!CB)
              return;
            if (!Out.empty() && Out.back() == CB)
              return;
            Out.push_back(CB);
          };

      auto resolveCrceCallees =
          [&](const CallBase *CB, const SVF::ActualParmVFGNode *AP,
              llvm::SmallVectorImpl<const Function *> &OutCallees) {
            if (!CB)
              return;
            if (const Function *Direct = CB->getCalledFunction()) {
              if (!Direct->isDeclaration())
                OutCallees.push_back(Direct);
              return;
            }
            if (!Ctx.CallGraph || !AP || !AP->getCallSite())
              return;
            SVF::PTACallGraph::FunctionSet Callees;
            Ctx.CallGraph->getCallees(AP->getCallSite(), Callees);
            SmallPtrSet<const Function *, 8> Dedup;
            for (const SVF::SVFFunction *SF : Callees) {
              const Function *CF = SF ? SF->getLLVMFun() : nullptr;
              if (!CF || CF->isDeclaration())
                continue;
              if (Dedup.insert(CF).second)
                OutCallees.push_back(CF);
            }
          };

      llvm::SmallVector<CrcePending, 32> Pending;
      for (const Propagation &PU : CallPropCandidates) {
        if (!PU.FromActualParm || !PU.Inst)
          continue;
        const auto *CB = dyn_cast<CallBase>(PU.Inst);
        if (!CB)
          continue;
        const SVF::ActualParmVFGNode *AP =
            findActualParmForPropagation(PU, Ctx.Pag, Ctx.Svfg);
        if (!AP)
          continue;
        if (!isPropagationReachableFromAnchor(AnchorInst, PU))
          continue;

        llvm::SmallVector<const Function *, 4> CalleeCands;
        resolveCrceCallees(CB, AP, CalleeCands);
        if (CalleeCands.empty()) {
          errs() << "[DPPRule15] crce.skip"
                 << " reason=indirect-unresolved"
                 << " caller=" << (Func ? Func->getName() : StringRef("<null>"))
                 << " call=" << *CB << "\n";
          continue;
        }

        for (const Function *Callee : CalleeCands) {
          CrcePending P;
          P.Caller = Func;
          P.CallSite = CB;
          P.Callee = Callee;
          P.ActualParm = AP;
          P.AnchorGateway = CB;
          P.Depth = 0;
          P.TraceFuncs.append(CurTraceFuncs.begin(), CurTraceFuncs.end());
          P.TraceCalls.append(CurTraceCalls.begin(), CurTraceCalls.end());
          for (const StepsEntry *ME : MatchedEntries) {
            if (!ME)
              continue;
            for (const Propagation &MP : ME->Propagations) {
              if (MP.Kind == PU.Kind && MP.Inst == PU.Inst &&
                  MP.Func == PU.Func && MP.TailVal == PU.TailVal) {
                P.CallerSteps.append(ME->Steps.begin(), ME->Steps.end());
                break;
              }
            }
            if (!P.CallerSteps.empty())
              break;
          }
          if (P.CallerSteps.empty() && !FreedEntries.empty() &&
              FreedEntries.front())
            P.CallerSteps.append(FreedEntries.front()->Steps.begin(),
                                 FreedEntries.front()->Steps.end());
          Pending.push_back(std::move(P));
        }
      }

      size_t CrceHead = 0;
      while (CrceHead < Pending.size()) {
        CrcePending Item = std::move(Pending[CrceHead++]);
        if (!Item.Caller || !Item.CallSite || !Item.Callee || !Item.ActualParm)
          continue;
        if (Item.Depth > kCrceMaxDepth)
          continue;

        llvm::SmallVector<const SVF::FormalParmVFGNode *, 4> Formals;
        llvm::SmallVector<const Instruction *, 8> DefStores;
        collectCalleeDefOriginsFromActualParm(Item.ActualParm, Item.Callee,
                                              Formals, DefStores);
        const SVF::FormalParmVFGNode *FormalKey =
            Formals.empty() ? nullptr : Formals.front();
        const int FormalId = FormalKey ? FormalKey->getId() : -1;
        size_t EdgeKey = hash_combine(Item.Caller, Item.CallSite, Item.Callee,
                                      Item.ActualParm->getId(), FormalId);

        auto ItS = CrceSummaryCache.find(EdgeKey);
        if (ItS == CrceSummaryCache.end()) {
          llvm::SmallVector<CrceSummaryKey, 4> Summaries;
          SmallPtrSet<const Value *, 8> DefDedup;
          for (const Instruction *SI : DefStores) {
            if (!SI || !DefDedup.insert(SI).second)
              continue;
            CrceSummaryKey K;
            K.Callee = Item.Callee;
            K.Formal = FormalKey;
            K.DefOrigin = SI;
            Summaries.push_back(K);
          }
          ItS = CrceSummaryCache.try_emplace(EdgeKey, std::move(Summaries)).first;

          CrceEdge Edge;
          Edge.Caller = Item.Caller;
          Edge.AnchorFree = AnchorInst;
          Edge.CallSite = Item.CallSite;
          Edge.Callee = Item.Callee;
          Edge.ActualParm = Item.ActualParm;
          Edge.Depth = Item.Depth;
          Edge.CalleeSummaries = ItS->second;
          CrceEdges.push_back(std::move(Edge));
        }

        bool FirstVisit = CrceVisitedEdge.insert(EdgeKey).second;
        for (CrceSummaryKey &K : ItS->second) {
          if (!K.Callee || !K.DefOrigin)
            continue;

          auto &CalleeMap = gDefOriginStepsCache[K.Callee];
          auto ItC = CalleeMap.find(K.DefOrigin);
          if (ItC == CalleeMap.end())
            ItC = CalleeMap.try_emplace(K.DefOrigin, StepsList{}).first;
          bool CalleeHasFull = false;
          for (const StepsEntry &CE : ItC->second) {
            if (CE.Scope == StepsEntry::ScopeKind::Full) {
              CalleeHasFull = true;
              break;
            }
          }
          if (!CalleeHasFull) {
            StepsList NewSteps;
            const auto *DefInst = dyn_cast<Instruction>(K.DefOrigin);
            const SVF::SVFGNode *DefNode = nullptr;
            if (DefInst) {
              auto ItN = Ctx.InstMap->find(DefInst);
              if (ItN != Ctx.InstMap->end())
                DefNode = ItN->second;
            }
            if (DefNode)
              collectForwardStepsFromDefOrigin(DefNode, K.Callee, Ctx.Svfg,
                                               NewSteps);
            for (const StepsEntry &NE : NewSteps) {
              addStepsUnique(ItC->second, NE.Steps, NE.Propagations,
                             StepsEntry::ScopeKind::Full, nullptr, nullptr);
            }
            dumpDefOriginCacheEntry(errs(), K.Callee, K.DefOrigin, ItC->second,
                                    false);
          } else {
            dumpDefOriginCacheEntry(errs(), K.Callee, K.DefOrigin, ItC->second,
                                    true);
          }

          for (const StepsEntry &CalleeE : ItC->second) {
            if (CalleeE.Scope != StepsEntry::ScopeKind::Full)
              continue;
            // 跳过 callee 空 steps 条目，避免构造无意义 merged entry。
            if (CalleeE.Steps.empty())
              continue;
            CrceMergedEntry M;
            M.Caller = Item.Caller;
            M.Callee = K.Callee;
            M.CallInst = Item.CallSite;
            M.AnchorGateway = Item.AnchorGateway;
            M.Depth = Item.Depth;
            M.CalleeDefOrigin = K.DefOrigin;
            M.CallerSteps.append(Item.CallerSteps.begin(), Item.CallerSteps.end());
            M.TraceFuncs.append(Item.TraceFuncs.begin(), Item.TraceFuncs.end());
            if (M.TraceFuncs.empty() ||
                M.TraceFuncs.back() != K.Callee) {
              if (K.Callee)
                M.TraceFuncs.push_back(K.Callee);
            }
            for (const CallBase *CB : Item.TraceCalls)
              appendCallAdjDedup(M.TraceCalls, CB);
            appendCallAdjDedup(M.TraceCalls, Item.CallSite);
            M.CalleeStepsRaw.append(CalleeE.Steps.begin(), CalleeE.Steps.end());
            M.CalleeStepsTrimmed = trimFirstLoadForCrce(CalleeE.Steps);
            M.MergedSteps.append(M.CallerSteps.begin(), M.CallerSteps.end());
            M.MergedSteps.append(M.CalleeStepsTrimmed.begin(),
                                 M.CalleeStepsTrimmed.end());
            M.MergedPropagations.append(CalleeE.Propagations.begin(),
                                        CalleeE.Propagations.end());
            for (Propagation &MP : M.MergedPropagations) {
              MP.AnchorGateway = Item.AnchorGateway;
              MP.CrceDepth = Item.Depth;
            }
            if (!CalleeE.Propagations.empty()) {
              const Propagation &P = CalleeE.Propagations.front();
              M.CalleeFirstTerminalInst = P.Inst;
              M.CalleeFirstTerminalKind = P.Kind;
              M.HasCalleeFirstTerminal = true;
            }
            CrceMergedEntries.push_back(M);

            if (!FirstVisit || Item.Depth >= kCrceMaxDepth)
              continue;
            llvm::SmallVector<const Instruction *, 8> MergedKillInsts;
            for (const Propagation &KP : M.MergedPropagations) {
              const auto *SI = dyn_cast_or_null<StoreInst>(KP.Inst);
              if (!SI)
                continue;
              if (!isKillStoreByValue(SI, DanglingV, Ctx.Pag))
                continue;
              bool Seen = false;
              for (const Instruction *KI : MergedKillInsts) {
                if (KI == SI) {
                  Seen = true;
                  break;
                }
              }
              if (!Seen)
                MergedKillInsts.push_back(SI);
            }
            for (const Propagation &MP : M.MergedPropagations) {
              if (!MP.FromActualParm || !MP.Inst)
                continue;
              const auto *CB2 = dyn_cast<CallBase>(MP.Inst);
              if (!CB2)
                continue;
              const SVF::ActualParmVFGNode *AP2 =
                  findActualParmForPropagation(MP, Ctx.Pag, Ctx.Svfg);
              if (!AP2)
                continue;
              llvm::SmallVector<const Function *, 4> Callee2Cands;
              resolveCrceCallees(CB2, AP2, Callee2Cands);
              if (Callee2Cands.empty())
                continue;
              // CRCE 场景：若该 actualparm 调用点已被 callee 内 kill 覆盖，则不再递归。
              if (isCoveredByKillInFunction(CB2, MergedKillInsts, CrceDTCaches,
                                            AnchorInst)) {
                errs() << "[DPPRule15] crce.prune call=" << *CB2
                       << " by-kill=1\n";
                continue;
              }
              for (const Function *Callee2 : Callee2Cands) {
                CrcePending NP;
                NP.Caller = M.Callee;
                NP.CallSite = CB2;
                NP.Callee = Callee2;
                NP.ActualParm = AP2;
                NP.AnchorGateway = Item.AnchorGateway;
                NP.Depth = Item.Depth + 1;
                NP.CallerSteps.append(M.MergedSteps.begin(), M.MergedSteps.end());
                NP.TraceFuncs.append(M.TraceFuncs.begin(), M.TraceFuncs.end());
                if (Callee2 && (NP.TraceFuncs.empty() ||
                                NP.TraceFuncs.back() != Callee2))
                  NP.TraceFuncs.push_back(Callee2);
                for (const CallBase *CBX : M.TraceCalls)
                  appendCallAdjDedup(NP.TraceCalls, CBX);
                appendCallAdjDedup(NP.TraceCalls, CB2);
                errs() << "[DPPRule15] crce.recurse call=" << *CB2
                       << " reason=uncovered depth=" << NP.Depth
                       << " callee=" << Callee2->getName() << "\n";
                Pending.push_back(std::move(NP));
              }
            }
          }
        }
      }

      // 阶段6：在临时合并结果上复用现有 use/kill 规则（不改原缓存）。
      struct SyntheticEntryWithTrace {
        StepsEntry Entry;
        llvm::SmallVector<const Function *, 8> TraceFuncs;
        llvm::SmallVector<const CallBase *, 8> TraceCalls;
      };
      llvm::SmallVector<SyntheticEntryWithTrace, 64> CrceSyntheticEntries;
      CrceSyntheticEntries.reserve(CrceMergedEntries.size());
      for (const CrceMergedEntry &M : CrceMergedEntries) {
        SyntheticEntryWithTrace SE;
        SE.Entry.Steps.append(M.MergedSteps.begin(), M.MergedSteps.end());
        SE.Entry.Propagations.append(M.MergedPropagations.begin(),
                                     M.MergedPropagations.end());
        SE.TraceFuncs.append(M.TraceFuncs.begin(), M.TraceFuncs.end());
        SE.TraceCalls.append(M.TraceCalls.begin(), M.TraceCalls.end());
        CrceSyntheticEntries.push_back(std::move(SE));
      }
      for (const StepsEntry *FreedE : FreedEntries) {
        if (!FreedE)
          continue;
        for (SyntheticEntryWithTrace &SE : CrceSyntheticEntries)
          processCandidateAgainstFreed(&SE.Entry, FreedE, &SE.TraceFuncs,
                                       &SE.TraceCalls);
      }

      // CRCE must-kill summary:
      // 若某个 callee 在对应 callsite 下“存在 kill 且无未覆盖 use”，
      // 则把 caller 中该 callsite 作为虚拟 kill，复用现有 kill 覆盖规则。
      struct CrceCallsiteSummary {
        const CallBase *Call = nullptr;
        const Function *Caller = nullptr;
        const Function *Callee = nullptr;
        llvm::SmallVector<Propagation, 16> CalleeUses;
        llvm::SmallVector<const Instruction *, 8> CalleeKillInsts;
      };
      llvm::SmallVector<CrceCallsiteSummary, 16> CrceCallSummaries;
      auto getCrceSummary = [&](const CallBase *Call, const Function *Caller,
                                const Function *Callee)
          -> CrceCallsiteSummary * {
        if (!Call || !Caller || !Callee)
          return nullptr;
        for (CrceCallsiteSummary &S : CrceCallSummaries) {
          if (S.Call == Call && S.Caller == Caller && S.Callee == Callee)
            return &S;
        }
        CrceCallsiteSummary S;
        S.Call = Call;
        S.Caller = Caller;
        S.Callee = Callee;
        CrceCallSummaries.push_back(std::move(S));
        return &CrceCallSummaries.back();
      };
      auto addCalleeUseUnique = [&](CrceCallsiteSummary &S,
                                    const Propagation &U) {
        for (const Propagation &EU : S.CalleeUses) {
          if (EU.Kind == U.Kind && EU.Inst == U.Inst && EU.Func == U.Func &&
              EU.TailVal == U.TailVal)
            return;
        }
        S.CalleeUses.push_back(U);
      };
      auto addCalleeKillInstUnique = [&](CrceCallsiteSummary &S,
                                         const Instruction *I) {
        if (!I)
          return;
        for (const Instruction *KI : S.CalleeKillInsts) {
          if (KI == I)
            return;
        }
        S.CalleeKillInsts.push_back(I);
      };
      auto isCalleeVulnUse = [&](const Propagation &U) {
        if (!U.Inst)
          return false;
        if (isControlOnlyPropagationInst(U.Inst))
          return false;
        if (U.Kind == PropagationKind::FormalOutPathLoad)
          return true;
        if (U.Kind == PropagationKind::AliasXProcUse)
          return true;
        if (isLoadStoreUseByTailVal(U))
          return true;
        if (U.FromActualParm && isExternalNoBodyCall(U))
          return true;
        if (U.Kind == PropagationKind::FreeCall)
          return true;
        return false;
      };
      for (const CrceMergedEntry &M : CrceMergedEntries) {
        const auto *Call = dyn_cast_or_null<CallBase>(M.CallInst);
        CrceCallsiteSummary *S = getCrceSummary(Call, M.Caller, M.Callee);
        if (!S)
          continue;
        for (const Propagation &P : M.MergedPropagations) {
          if (!P.Inst || P.Inst->getFunction() != M.Callee)
            continue;
          if (const auto *SI = dyn_cast<StoreInst>(P.Inst)) {
            if (isKillStoreByValue(SI, DanglingV, Ctx.Pag)) {
              addCalleeKillInstUnique(*S, SI);
              // kill-store 不再重复计入 callee use，避免 must-kill 误留未覆盖 use。
              continue;
            }
          }
          if (isCalleeVulnUse(P))
            addCalleeUseUnique(*S, P);
        }
      }
      for (CrceCallsiteSummary &S : CrceCallSummaries) {
        if (!S.Call || !S.Caller || !S.Callee || S.CalleeKillInsts.empty())
          continue;
        unsigned UncoveredUses = 0;
        for (const Propagation &U : S.CalleeUses) {
          if (!U.Inst)
            continue;
          if (!isCoveredByKillInFunction(U.Inst, S.CalleeKillInsts,
                                         CrceDTCaches, AnchorInst))
            ++UncoveredUses;
        }
        errs() << "[DPPRule15] crce.must-kill"
               << " caller=" << S.Caller->getName()
               << " callee=" << S.Callee->getName()
               << " call=" << *S.Call
               << " kills=" << S.CalleeKillInsts.size()
               << " uses=" << S.CalleeUses.size()
               << " uncovered_uses=" << UncoveredUses << "\n";
        if (UncoveredUses != 0)
          continue;
        Propagation VK;
        VK.Kind = PropagationKind::Normal;
        VK.Inst = S.Call;
        VK.Func = S.Caller;
        VK.FromActualParm = false;
        addKillCandidateUnique(VK);
        addKillInstUnique(S.Call);
        addKillRecordUnique(VK, nullptr, nullptr);
        VirtualKillAdded = true;
        ++KillCandidates;
        ++KillHits;
        errs() << "[DPPRule15] crce.virtual-kill"
               << " anchor=" << *AnchorInst
               << " caller=" << S.Caller->getName()
               << " callsite=" << *S.Call
               << " applied=1\n";
      }

      // 父指针 kill 追加收集（不改变原本 kill 逻辑）：
      // Cand steps 作为 Freed steps 的“更短全前缀”时，若出现 kill store，
      // 则把该 kill 作为父 kill 候选。
      auto collectParentKillCandidates = [&](const StepsEntry *Cand,
                                             const StepsEntry *FreedE) {
        if (!Cand || !FreedE)
          return;
        if (Cand->Steps.empty() || FreedE->Steps.empty())
          return;
        if (Cand->Steps.size() >= FreedE->Steps.size())
          return;
        if (!stepsPrefixMatchFull(Cand->Steps, FreedE->Steps))
          return;
        for (const Propagation &U : Cand->Propagations) {
          const auto *SI = dyn_cast_or_null<StoreInst>(U.Inst);
          if (!SI)
            continue;
          if (!isPropagationReachableFromAnchor(AnchorInst, U))
            continue;
          const BranchInst *EffectiveNullGuard = nullptr;
          bool PathCovered =
              allMemberPathsReachKill(AnchorInst, SI, ParentKillPDTCaches);
          if (!PathCovered) {
            // TODO(rule15/effective-null-kill): 该 guard 识别仍是近似实现。
            const BranchInst *GB = findEffectiveNullKillGuard(SI, Ctx.InstMap);
            if (GB && isInstructionForwardReachableInFunction(AnchorInst, GB)) {
              PathCovered = true;
              EffectiveNullGuard = GB;
            }
          }
          if (!PathCovered)
            continue;
          ++ParentKillCandidates;
          ++KillCandidates;
          if (!isKillStoreByValue(SI, DanglingV, Ctx.Pag))
            continue;
          ++ParentKillHits;
          ++KillHits;
          addKillCandidateUnique(U);
          addKillInstUnique(SI);
          addKillRecordUnique(U, Cand, FreedE);
          errs() << "[DPPRule15] parent-kill.collect steps=";
          dumpPtrStageSteps(errs(), Cand->Steps);
          errs() << " inst=" << *SI << "\n";
          if (EffectiveNullGuard)
            errs() << "[DPPRule15] parent-kill.effective-null guard="
                   << *EffectiveNullGuard << "\n";
        }
      };
      for (const StepsEntry *FreedE : FreedEntries) {
        if (!FreedE)
          continue;
        for (const StepsEntry &Cand : Entries)
          if (isEntryInCurrentScope(Cand))
            collectParentKillCandidates(&Cand, FreedE);
        for (SyntheticEntryWithTrace &SE : CrceSyntheticEntries)
          collectParentKillCandidates(&SE.Entry, FreedE);
      }

      // 说明：根指针 store kill（含 mssaphi 相关）已在
      // processCandidateAgainstFreed() 中统一处理，避免重复计数/双通道分叉。

      // use 覆盖判定：
      // 1) CRCE/callee 指令覆盖（基于 kill 指令 CFG + 支配）；
      // 2) 父指针 kill 覆盖成员（最短 kill steps 前缀覆盖更长同前缀 steps）。
      if (VirtualKillAdded) {
        errs() << "[DPPRule15] virtual-kill.recompute"
               << " anchor=" << *AnchorInst
               << " trigger=1"
               << " pre_uses=" << MatchedTrueUses.size()
               << " kill_insts=" << KillInsts.size() << "\n";
      }
      if (!MatchedTrueUses.empty() && !KillInsts.empty()) {
        llvm::SmallVector<Propagation, 16> RawUses = MatchedTrueUses;
        llvm::SmallVector<Propagation, 16> EffectiveUses;
        auto getTrueUseRec = [&](const Propagation &U) -> const TrueUseRecord * {
          for (const TrueUseRecord &TR : MatchedTrueUseRecords) {
            if (TR.Use.Kind == U.Kind && TR.Use.Inst == U.Inst &&
                TR.Use.Func == U.Func && TR.Use.TailVal == U.TailVal)
              return &TR;
          }
          return nullptr;
        };
        auto isCoveredByParentKill = [&](const Propagation &U,
                                         const TrueUseRecord *Rec) -> bool {
          if (!Rec || !Rec->Freed || !U.Inst)
            return false;
          const Function *UF = U.Inst->getFunction();
          if (!UF)
            return false;

          llvm::SmallVector<const KillRecord *, 8> ParentKills;
          llvm::DenseMap<const Instruction *, const Instruction *> ParentCoverPoint;
          for (const KillRecord &KR : KillRecords) {
            if (!KR.Kill.Inst || KR.Kill.Inst->getFunction() != UF)
              continue;
            if (!KR.Cand || KR.Cand->Steps.empty())
              continue;
            // 父指针 kill：kill 的 steps 必须是被分析 free steps 的更短全前缀。
            if (KR.Cand->Steps.size() >= Rec->Freed->Steps.size())
              continue;
            if (!stepsPrefixMatchFull(KR.Cand->Steps, Rec->Freed->Steps))
              continue;
            const Instruction *CoverPoint = KR.Kill.Inst;
            bool PathCovered =
                allMemberPathsReachKill(AnchorInst, KR.Kill.Inst,
                                        ParentKillPDTCaches);
            if (!PathCovered) {
              if (const auto *SI = dyn_cast<StoreInst>(KR.Kill.Inst)) {
                // TODO(rule15/effective-null-kill): 该 guard 识别仍是近似实现。
                const BranchInst *GB = findEffectiveNullKillGuard(SI, Ctx.InstMap);
                if (GB &&
                    isInstructionForwardReachableInFunction(AnchorInst, GB)) {
                  CoverPoint = GB;
                  PathCovered = true;
                }
              }
            }
            if (!PathCovered)
              continue;
            if (!isInstructionForwardReachableInFunction(CoverPoint, U.Inst))
              continue;
            if (isInstructionForwardReachableInFunction(U.Inst, CoverPoint))
              continue;
            ParentKills.push_back(&KR);
            ParentCoverPoint[KR.Kill.Inst] = CoverPoint;
          }
          if (ParentKills.empty())
            return false;

          for (const KillRecord *PK : ParentKills) {
            if (!PK || !PK->Kill.Inst || !PK->Cand)
              continue;
            errs() << "[DPPRule15] parent-kill base_steps=";
            dumpPtrStageSteps(errs(), PK->Cand->Steps);
            errs() << " kill_inst=" << *PK->Kill.Inst << "\n";
            auto ItCP = ParentCoverPoint.find(PK->Kill.Inst);
            if (ItCP != ParentCoverPoint.end() && ItCP->second &&
                ItCP->second != PK->Kill.Inst)
              errs() << "[DPPRule15] parent-kill.effective-null guard="
                     << *ItCP->second << "\n";
          }

          DominatorTree *DT = nullptr;
          auto ItDT = CrceDTCaches.find(UF);
          if (ItDT == CrceDTCaches.end()) {
            auto NewDT =
                std::make_unique<DominatorTree>(*const_cast<Function *>(UF));
            DT = NewDT.get();
            CrceDTCaches.try_emplace(UF, std::move(NewDT));
          } else {
            DT = ItDT->second.get();
          }
          if (!DT)
            return false;

          for (const KillRecord *PK : ParentKills) {
            if (!PK || !PK->Kill.Inst)
              continue;
            const Instruction *CoverPoint = PK->Kill.Inst;
            auto ItCP = ParentCoverPoint.find(PK->Kill.Inst);
            if (ItCP != ParentCoverPoint.end() && ItCP->second)
              CoverPoint = ItCP->second;
            if (DT->dominates(CoverPoint, U.Inst))
              return true;
          }
          return false;
        };
        auto isCoveredByTraceCallsiteKill =
            [&](const TrueUseRecord *Rec, const CallBase *&OutCall) -> bool {
          OutCall = nullptr;
          if (!Rec)
            return false;
          for (const CallBase *CS : Rec->TraceCalls) {
            if (!CS)
              continue;
            if (isCoveredByKillInFunction(CS, KillInsts, CrceDTCaches,
                                          AnchorInst)) {
              OutCall = CS;
              return true;
            }
          }
          return false;
        };
        for (const Propagation &U : RawUses) {
          if (U.Kind == PropagationKind::FreeCall) {
            EffectiveUses.push_back(U);
            continue;
          }
          bool CoveredDirect = false;
          bool CoveredParent = false;
          bool CoveredByTraceCall = false;
          if (U.Inst)
            CoveredDirect = isCoveredByKillInFunction(U.Inst, KillInsts,
                                                      CrceDTCaches, AnchorInst);
          const TrueUseRecord *Rec = getTrueUseRec(U);
          if (!CoveredDirect)
            CoveredParent = isCoveredByParentKill(U, Rec);
          const CallBase *CoveredCall = nullptr;
          if (!CoveredDirect && !CoveredParent)
            CoveredByTraceCall = isCoveredByTraceCallsiteKill(Rec, CoveredCall);
          const bool Covered = CoveredDirect || CoveredParent || CoveredByTraceCall;
          errs() << "[DPPRule15] kill.cover use=";
          if (U.Inst)
            errs() << *U.Inst;
          else
            errs() << "<null>";
          errs() << " covered=" << (Covered ? 1 : 0);
          errs() << " direct=" << (CoveredDirect ? 1 : 0);
          errs() << " parent=" << (CoveredParent ? 1 : 0);
          errs() << " tracecall=" << (CoveredByTraceCall ? 1 : 0) << "\n";
          if (CoveredByTraceCall && CoveredCall) {
            errs() << "[DPPRule15] kill.cover.trace-callsite use=";
            if (U.Inst)
              errs() << *U.Inst;
            else
              errs() << "<null>";
            errs() << " callsite=" << *CoveredCall << " covered=1\n";
          }
          errs() << "[DPPRule15] parent-kill.cover cand_inst=";
          if (U.Inst)
            errs() << *U.Inst;
          else
            errs() << "<null>";
          errs() << " covered=" << (CoveredParent ? 1 : 0) << "\n";
          if (!Covered)
            EffectiveUses.push_back(U);
          else
            CoveredTrueUses.push_back(U);
        }
        MatchedTrueUses.swap(EffectiveUses);
      }

      FoundKill = !KillInsts.empty();
      if (FoundKill && !KillInst)
        KillInst = KillInsts.front();

      // return-kill：free 之后同块 + 前向 3 个基本块窗口内全路径返回 const/null/void，
      // 且窗口内无 use/escape 事件，则将该分析点视为 kill。
      bool RetKillApplied = false;
      if (!FoundKill) {
        const Instruction *RetKillInst = nullptr;
        if (isRetWindowKill(AnchorInst, SourceInfo, MatchedTrueUses,
                            MatchedRelated, RetKillInst)) {
          FoundKill = true;
          KillInst = RetKillInst;
          RetKillApplied = true;
        }
      }

      DenseSet<const StepsEntry *> KilledFreedForMark;
      for (const auto &KV : FreedVerdicts) {
        if (KV.first && KV.second.Kind == FreedVerdictKind::Killed)
          KilledFreedForMark.insert(KV.first);
      }
      for (const KillRecord &KR : KillRecords) {
        if (KR.Freed)
          KilledFreedForMark.insert(KR.Freed);
      }
      const bool MarkAllFreed = FoundKill && KilledFreedForMark.empty();

      unsigned UpdatedFreeMarks = 0;
      if (AnchorInst) {
        for (StepsEntry &E : Entries) {
          if (!isEntryInCurrentScope(E))
            continue;
          for (Propagation &U : E.Propagations) {
            if (U.Kind != PropagationKind::FreeCall || U.Inst != AnchorInst)
              continue;
            if (!MarkAllFreed && !KilledFreedForMark.contains(&E))
              continue;
            const uint8_t OldMask = U.FreeKillMask;
            if (FoundKill)
              U.FreeKillMask |= 1u;
            if (U.FreeKillMask != OldMask)
              ++UpdatedFreeMarks;
          }
        }
      }
      errs() << "[DPPRule15] free.kill-mark"
             << " func=" << (Func ? Func->getName() : StringRef("<null>"))
             << " anchor=";
      if (AnchorInst)
        errs() << *AnchorInst;
      else
        errs() << "<null>";
      errs() << " killed=" << (FoundKill ? 1 : 0)
             << " updated=" << UpdatedFreeMarks << "\n";

      if (Info) {
        Info->HasStoreKill = FoundKill;
        if (FoundKill)
          Info->KillInst = KillInst;
      }
      for (const Propagation &EU : MatchedTrueUses) {
        const TrueUseRecord *Rec = nullptr;
        for (const TrueUseRecord &TR : MatchedTrueUseRecords) {
          if (TR.Use.Kind == EU.Kind && TR.Use.Inst == EU.Inst &&
              TR.Use.Func == EU.Func && TR.Use.TailVal == EU.TailVal) {
            Rec = &TR;
            break;
          }
        }
        UseTraceInfo T;
        T.UseInst = EU.Inst;
        T.Kind = (EU.Kind == PropagationKind::FreeCall)
                     ? UseTraceInfo::SinkKind::Free
                     : UseTraceInfo::SinkKind::Use;
        fillUseTraceContext(T);
        if (Rec) {
          T.Calls.append(Rec->TraceCalls.begin(), Rec->TraceCalls.end());
          T.FuncPath.append(Rec->TraceFuncs.begin(), Rec->TraceFuncs.end());
        } else {
          T.Calls.append(CurTraceCalls.begin(), CurTraceCalls.end());
          T.FuncPath.append(CurTraceFuncs.begin(), CurTraceFuncs.end());
        }
        const Function *UseF = EU.Inst ? EU.Inst->getFunction() : nullptr;
        if (UseF && (T.FuncPath.empty() || T.FuncPath.back() != UseF))
          T.FuncPath.push_back(UseF);
        // 中文注释：函数指针调用场景，将可解析 callee 具体展开到输出调用链。
        // 若有多个候选，拆成多条 use.path，避免把所有候选揉成一条路径。
        const auto *UseCB = dyn_cast_or_null<CallBase>(EU.Inst);
        if (UseCB && !UseCB->getCalledFunction()) {
          llvm::SmallVector<const Function *, 4> ResolvedCallees;
          resolveCallableCalleesFromPropagation(EU, ResolvedCallees);
          if (!ResolvedCallees.empty()) {
            for (const Function *CF : ResolvedCallees) {
              UseTraceInfo TC = T;
              if (CF && (TC.FuncPath.empty() || TC.FuncPath.back() != CF))
                TC.FuncPath.push_back(CF);
              addAccUseTraceUnique(TC);
            }
            continue;
          }
        }
        addAccUseTraceUnique(T);
      }
      Out.AnyUse = !MatchedTrueUses.empty();
      Out.AnyKill = FoundKill;

      errs() << "[DPPRule15] free.prefix.match";
      errs() << " func=" << Func->getName();
      errs() << " def=" << *DefVal;
      errs() << " anchor=" << *AnchorInst;
      errs() << " anchor_self_reachable=" << (AnchorSelfReachable ? 1 : 0);
      errs() << " freed_entries=" << FreedEntries.size();
      errs() << " prefix_matched_entries=" << MatchedEntries.size();
      errs() << " prefix_matched_related_raw=" << MatchedRelatedRaw.size();
      errs() << " prefix_matched_related=" << MatchedRelated.size();
      errs() << " prefix_matched_uses=" << MatchedTrueUses.size();
      errs() << " final.kept_uses=" << MatchedTrueUses.size();
      errs() << " loop_suppressed_uses=" << LoopSuppressedUses.size();
      errs() << " kill_candidates=" << KillCandidates;
      errs() << " virtual_kill_added=" << (VirtualKillAdded ? 1 : 0);
      errs() << " parent_kill_candidates=" << ParentKillCandidates;
      errs() << " parent_kill_hits=" << ParentKillHits;
      errs() << " kill_hits=" << KillHits;
      errs() << " ret_kill=" << (RetKillApplied ? 1 : 0);
      errs() << " kill=" << (FoundKill ? 1 : 0) << "\n";
      errs() << "[DPPRule15] dealloc.emit anchor=" << *AnchorInst
             << " emit=" << (MatchedTrueUses.empty() ? 0 : 1)
             << " reason=" << (MatchedTrueUses.empty() ? "no-kept-use"
                                                       : "has-kept-use")
             << "\n";
      if (FoundKill && KillInst)
        errs() << "  kill inst=" << *KillInst << "\n";
      for (const StepsEntry *ME : MatchedEntries) {
        if (!ME)
          continue;
        errs() << "  matched steps=";
        dumpPtrStageSteps(errs(), ME->Steps);
        errs() << " props=" << ME->Propagations.size() << "\n";
      }
      for (const Propagation &U : MatchedRelated) {
        bool IsKillRelated = false;
        if (const auto *SI = dyn_cast_or_null<StoreInst>(U.Inst))
          IsKillRelated = isKillStoreByValue(SI, DanglingV, Ctx.Pag);
        bool IsTrueUse = false;
        for (const Propagation &TU : MatchedTrueUses) {
          if (TU.Kind == U.Kind && TU.Inst == U.Inst && TU.Func == U.Func) {
            IsTrueUse = true;
            break;
          }
        }
        bool IsCoveredUse = false;
        for (const Propagation &CU : CoveredTrueUses) {
          if (CU.Kind == U.Kind && CU.Inst == U.Inst && CU.Func == U.Func) {
            IsCoveredUse = true;
            break;
          }
        }
        errs() << "  matched propagation role=";
        if (IsKillRelated)
          errs() << "kill";
        else if (IsTrueUse)
          errs() << "use";
        else if (IsCoveredUse)
          errs() << "use-covered";
        else
          errs() << "propagate";
        errs() << " kind=";
        if (U.Kind == PropagationKind::FormalOutPathLoad)
          errs() << "formalout";
        else if (U.Kind == PropagationKind::AliasXProcUse)
          errs() << "alias-xproc";
        else if (U.Kind == PropagationKind::FreeCall)
          errs() << "free";
        else
          errs() << "normal";
        if (U.Func)
          errs() << " func=" << U.Func->getName();
        if (U.Inst)
          errs() << " inst=" << *U.Inst;
        else
          errs() << " inst=<null>";
        errs() << " actualparm=" << (U.FromActualParm ? 1 : 0);
        if (U.Kind == PropagationKind::FreeCall)
          errs() << " killmask=" << static_cast<unsigned>(U.FreeKillMask);
        errs() << "\n";
      }
      for (const Propagation &U : LoopSuppressedUses) {
        errs() << "  loop-safe different-iter-object";
        errs() << " kind=";
        if (U.Kind == PropagationKind::FormalOutPathLoad)
          errs() << "formalout";
        else if (U.Kind == PropagationKind::AliasXProcUse)
          errs() << "alias-xproc";
        else if (U.Kind == PropagationKind::FreeCall)
          errs() << "free";
        else
          errs() << "normal";
        if (U.Func)
          errs() << " func=" << U.Func->getName();
        if (U.Inst)
          errs() << " inst=" << *U.Inst;
        else
          errs() << " inst=<null>";
        errs() << " actualparm=" << (U.FromActualParm ? 1 : 0);
        errs() << "\n";
      }
      for (const CrceEdge &E : CrceEdges) {
        errs() << "[DPPRule15] crce.edge caller="
               << (E.Caller ? E.Caller->getName() : StringRef("<null>"));
        errs() << " depth=" << E.Depth;
        errs() << " anchor=";
        if (E.AnchorFree)
          errs() << *E.AnchorFree;
        else
          errs() << "<null>";
        errs() << " call=";
        if (E.CallSite)
          errs() << *E.CallSite;
        else
          errs() << "<null>";
        errs() << " callee="
               << (E.Callee ? E.Callee->getName() : StringRef("<null>"));
        errs() << " actualparm=" << (E.ActualParm ? E.ActualParm->getId() : -1);
        errs() << " summaries=" << E.CalleeSummaries.size() << "\n";
        for (const CrceSummaryKey &K : E.CalleeSummaries) {
          errs() << "  crce.summary callee="
                 << (K.Callee ? K.Callee->getName() : StringRef("<null>"));
          errs() << " formal=" << (K.Formal ? K.Formal->getId() : -1);
          errs() << " def=";
          if (K.DefOrigin)
            errs() << *K.DefOrigin;
          else
            errs() << "<null>";
          errs() << "\n";
        }
      }
      for (const CrceMergedEntry &M : CrceMergedEntries) {
        errs() << "[DPPRule15] crce.merge caller="
               << (M.Caller ? M.Caller->getName() : StringRef("<null>"));
        errs() << " depth=" << M.Depth;
        errs() << " callee="
               << (M.Callee ? M.Callee->getName() : StringRef("<null>"));
        errs() << " call=";
        if (M.CallInst)
          errs() << *M.CallInst;
        else
          errs() << "<null>";
        errs() << " def=";
        if (M.CalleeDefOrigin)
          errs() << *M.CalleeDefOrigin;
        else
          errs() << "<null>";
        errs() << "\n";
        errs() << "  caller steps=";
        dumpPtrStageSteps(errs(), M.CallerSteps);
        errs() << "\n";
        errs() << "  callee steps(raw)=";
        dumpPtrStageSteps(errs(), M.CalleeStepsRaw);
        errs() << "\n";
        errs() << "  callee steps(trimmed)=";
        dumpPtrStageSteps(errs(), M.CalleeStepsTrimmed);
        errs() << "\n";
        errs() << "  merged steps=";
        dumpPtrStageSteps(errs(), M.MergedSteps);
        errs() << "\n";
        errs() << "  callee first-terminal kind=";
        if (!M.HasCalleeFirstTerminal)
          errs() << "none";
        else if (M.CalleeFirstTerminalKind == PropagationKind::FormalOutPathLoad)
          errs() << "formalout";
        else if (M.CalleeFirstTerminalKind == PropagationKind::AliasXProcUse)
          errs() << "alias-xproc";
        else if (M.CalleeFirstTerminalKind == PropagationKind::FreeCall)
          errs() << "free";
        else
          errs() << "normal";
        errs() << " inst=";
        if (M.CalleeFirstTerminalInst)
          errs() << *M.CalleeFirstTerminalInst;
        else
          errs() << "<null>";
        errs() << "\n";
        errs() << "  callee propagations=" << M.MergedPropagations.size()
               << "\n";
        for (const Propagation &MP : M.MergedPropagations) {
          errs() << "    callee prop kind=";
          if (MP.Kind == PropagationKind::FormalOutPathLoad)
            errs() << "formalout";
          else if (MP.Kind == PropagationKind::AliasXProcUse)
            errs() << "alias-xproc";
          else if (MP.Kind == PropagationKind::FreeCall)
            errs() << "free";
          else
            errs() << "normal";
          errs() << " inst=";
          if (MP.Inst)
            errs() << *MP.Inst;
          else
            errs() << "<null>";
          errs() << " actualparm=" << (MP.FromActualParm ? 1 : 0) << "\n";
        }
      }

      // CECR: 当 free 的源头来自 formalparm，且当前锚点存在“未被 kill 消解”的释放值流时，
      // 沿 formal<-actual 回到 caller。在 caller 侧以 callsite 作为“虚拟 free anchor”
      // 继续复用函数内分析。
      //
      // 这里的最小门槛采用：
      // - 有保留 use：必然需要继续 CECR；
      // - 或当前没有任何 kill：保守继续 CECR；
      // - 若已有 kill 且无保留 use：视为本函数内已被 kill 消解，不再 CECR 扩展。
      llvm::SmallVector<CECRVirtualFreeAtom, 8> ActiveFreedCandidates;
      for (const StepsEntry *FE : FreedEntries) {
        if (!FE)
          continue;
        if (isFreedEntryKilledCached(FE))
          continue;
        CECRVirtualFreeAtom C;
        C.Steps.append(FE->Steps.begin(), FE->Steps.end());
        for (const Propagation &U : FE->Propagations) {
          if (U.Kind == PropagationKind::FreeCall && U.Inst == AnchorInst) {
            ++C.AnchorFreeCnt;
            C.FreeMask |= U.FreeKillMask;
          }
        }
        ActiveFreedCandidates.push_back(std::move(C));
      }
      const bool HasUnkilledFreedFlow = !ActiveFreedCandidates.empty();
      EnableAliasXProcForwardR34 = HasUnkilledFreedFlow;
      if (CECRDepth < 3 && !FreedEntries.empty() &&
          !SourceInfo.FormalParams.empty() && HasUnkilledFreedFlow) {
        for (const SVF::FormalParmVFGNode *FP : SourceInfo.FormalParams) {
          if (!FP)
            continue;
          llvm::SmallVector<const SVF::ActualParmVFGNode *, 8> Actuals;
          collectActualParamNodes(FP, Actuals);
          for (const SVF::ActualParmVFGNode *AP : Actuals) {
            if (!AP)
              continue;
            if (isConstOrNullActualParam(AP, Ctx.Pag))
              continue;
            const Instruction *CallI = getCallInstFromCallSite(AP->getCallSite());
            const auto *CallCB = dyn_cast_or_null<CallBase>(CallI);
            if (!CallCB)
              continue;
            if (!CallCB->getCalledFunction()) {
              bool ResolvedToCurrentCallee = false;
              if (Ctx.CallGraph && AP->getCallSite()) {
                SVF::PTACallGraph::FunctionSet Callees;
                Ctx.CallGraph->getCallees(AP->getCallSite(), Callees);
                const SVF::SVFFunction *CurSF = getSVFFunction(Func);
                ResolvedToCurrentCallee =
                    CurSF && Callees.find(CurSF) != Callees.end();
              }
              if (!ResolvedToCurrentCallee) {
                errs() << "[DPPRule15] cecr.skip"
                       << " reason=indirect-unresolved"
                       << " callee_func="
                       << (Func ? Func->getName() : StringRef("<null>"))
                       << " depth=" << CECRDepth << " callee_anchor_inst=";
                if (AnchorInst)
                  errs() << *AnchorInst;
                else
                  errs() << "<null>";
                errs() << " caller_callsite_inst=" << *CallCB
                       << " formal_id=" << FP->getId()
                       << " actual_id=" << AP->getId() << "\n";
                continue;
              }
            }
            const Function *CallerF = CallCB->getFunction();
            if (!CallerF || CallerF == Func)
              continue;
            const Value *ActualV = getValueFromPAGNode(AP->getParam());
            if (!ActualV)
              continue;

            CECRVirtualFreeCtx VC;
            VC.CallSite = CallCB;
            for (const CECRVirtualFreeAtom &FC : ActiveFreedCandidates) {
              bool Seen = false;
              for (const CECRVirtualFreeAtom &EX : VC.IncomingUnkilledSet) {
                if (EX.FreeMask == FC.FreeMask &&
                    EX.AnchorFreeCnt == FC.AnchorFreeCnt &&
                    stepsEqualNormalized(EX.Steps, FC.Steps)) {
                  Seen = true;
                  break;
                }
              }
              if (!Seen)
                VC.IncomingUnkilledSet.push_back(FC);
            }
            if (VC.IncomingUnkilledSet.empty())
              continue;

            const size_t SetSig = hashCECRVirtualFreeSet(&VC);
            size_t EdgeKey = hash_combine(Func, AnchorInst, CallerF, CallCB,
                                          FP->getId(), AP->getId(), SetSig);
            if (!CECRVisited->insert(EdgeKey).second) {
              errs() << "[DPPRule15] cecr.edge"
                     << " event=skip-visited"
                     << " callee_func="
                     << (Func ? Func->getName() : StringRef("<null>"))
                     << " depth=" << CECRDepth << " callee_anchor_inst=";
              if (AnchorInst)
                errs() << *AnchorInst;
              else
                errs() << "<null>";
              errs() << " caller_func="
                     << (CallerF ? CallerF->getName() : StringRef("<null>"))
                     << " caller_callsite_inst=" << *CallCB
                     << " formal_id=" << FP->getId()
                     << " actual_id=" << AP->getId()
                     << " incoming_atoms=" << VC.IncomingUnkilledSet.size()
                     << " edge_key=" << EdgeKey << "\n";
              continue;
            }
            errs() << "[DPPRule15] cecr.virtual-free"
                   << " event=push"
                   << " callee_func="
                   << (Func ? Func->getName() : StringRef("<null>"))
                   << " caller_func="
                   << (CallerF ? CallerF->getName() : StringRef("<null>"))
                   << " depth=" << CECRDepth << " callee_anchor_inst=";
            if (AnchorInst)
              errs() << *AnchorInst;
            else
              errs() << "<null>";
            errs() << " callsite=" << *CallCB
                   << " incoming_atoms=" << VC.IncomingUnkilledSet.size()
                   << " freed_steps_sig=";
            dumpPtrStageSteps(errs(), VC.IncomingUnkilledSet.front().Steps);
            errs() << "\n";
            errs() << "[DPPRule15] cecr.edge"
                   << " event=recurse"
                   << " callee_func="
                   << (Func ? Func->getName() : StringRef("<null>"))
                   << " depth=" << CECRDepth << " callee_anchor_inst=";
            if (AnchorInst)
              errs() << *AnchorInst;
            else
              errs() << "<null>";
            errs() << " caller_func="
                   << (CallerF ? CallerF->getName() : StringRef("<null>"))
                   << " caller_callsite_inst=" << *CallCB
                   << " formal_id=" << FP->getId()
                   << " actual_id=" << AP->getId()
                   << " incoming_atoms=" << VC.IncomingUnkilledSet.size()
                   << " edge_key=" << EdgeKey << "\n";
            llvm::SmallVector<const Function *, 8> NextTraceFuncs(
                CurTraceFuncs.begin(), CurTraceFuncs.end());
            if (CallerF &&
                (NextTraceFuncs.empty() || NextTraceFuncs.back() != CallerF))
              NextTraceFuncs.push_back(CallerF);
            llvm::SmallVector<const CallBase *, 8> NextTraceCalls(
                CurTraceCalls.begin(), CurTraceCalls.end());
            NextTraceCalls.push_back(CallCB);
            ChainOutcome ChildOut = analyzeChainFromCall(
                CallCB, ActualV, CallerF, Ctx, nullptr, &VC, CECRDepth + 1,
                CECRVisited, &NextTraceFuncs, &NextTraceCalls);
            for (const UseTraceInfo &UT : ChildOut.UseHits)
              addAccUseTraceUnique(UT);
            if (ChildOut.AnyUse) {
              Propagation PU;
              PU.Kind = PropagationKind::Normal;
              PU.Inst = CallCB;
              PU.Func = CallerF;
              PU.FromActualParm = true;
              PU.TailVal = ActualV;
              addMatchedRelatedRawUnique(PU);
              addMatchedRelatedUnique(PU);
              addMatchedTrueUseUnique(PU);
              addMatchedTrueUseRecordUnique(PU, nullptr, nullptr,
                                            &NextTraceFuncs,
                                            &NextTraceCalls);
            }
          }
        }
      }
      else if (CECRDepth < 3 && !FreedEntries.empty() &&
               !SourceInfo.FormalParams.empty() && !HasUnkilledFreedFlow) {
        errs() << "[DPPRule15] cecr.skip"
               << " reason=killed-in-callee"
               << " func=" << Func->getName()
               << " anchor=" << *AnchorInst
               << " kept_uses=" << MatchedTrueUses.size()
               << " kill=" << (FoundKill ? 1 : 0) << "\n";
      }
    }

    auto ItFuncFinal = gDefOriginStepsCache.find(Func);
    if (ItFuncFinal != gDefOriginStepsCache.end()) {
      auto ItFinal = ItFuncFinal->second.find(DefVal);
      if (ItFinal != ItFuncFinal->second.end()) {
        buildStageRecordsFromStepsList(SourceInfo, ItFinal->second, StageRecords,
                                       &Stats, AnchorInst, Func);
      }
    }
  }

  // 中文注释：为 R3/R4 准备 DefOrigin 入口（独立于 R1 的后向种子链）。
  llvm::SmallVector<AliasOrigin, 8> DefOriginsForAliasR34;
  collectAliasOriginsFromDefOriginInfo(SourceInfo, Ctx.InstMap, Ctx.Svfg,
                                       DefOriginsForAliasR34);

  // 独立跨过程规则：
  // 对每个（虚拟）free 锚点单独执行，不与当前跨函数 use/kill 主体逻辑耦合。
  {
    AliasXProcIndependentResult XProc;
    // 中文注释：跨过程分析总开关。关闭时直接跳过 aliasxproc 主体。
    if (Rule15EnableAliasXProc) {
      XProc = runIndependentAliasXProcRuleForFree(Anchor, PtrVal, Func, Ctx.Pag,
                                                  Ctx.Svfg,
                                                  EnableAliasXProcForwardR34,
                                                  DefOriginsForAliasR34);
    } else {
      errs() << "[DPPRule15] aliasxproc.rule.skip"
             << " reason=disabled-by-flag"
             << " func=" << (Func ? Func->getName() : StringRef("<null>"))
             << "\n";
    }
    errs() << "[DPPRule15] aliasxproc.rule"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " anchor=";
    if (AnchorInst)
      errs() << *AnchorInst;
    else
      errs() << "<null>";
    errs() << " start_ap=" << (XProc.HasStartAP ? 1 : 0)
           << " nearest_load=" << (XProc.HasNearestLoad ? 1 : 0)
           << " formalin_actualin=" << (XProc.HasFormalinActualIn ? 1 : 0)
           << " formalins=" << XProc.FormalInCount
           << " seed_actualins=" << XProc.SeedActualInCount
           << " ctxs=" << XProc.ActualInCount
           << " seeds=" << XProc.ActualOutSeedCount
           << " ain_only_origins=" << XProc.ActualInOnlyOriginCount
           << " ain_only_triggered=" << (XProc.ActualInOnlyTriggered ? 1 : 0)
           << " origins=" << XProc.OriginCount
           << " origin_stores=" << XProc.OriginStoreCount
           << " abort_const_origin="
           << (XProc.AbortByConstStartStore ? 1 : 0)
           << " abort_no_start_store="
           << (XProc.AbortByNoStartStore ? 1 : 0)
           << " r1_started=" << (XProc.R1Started ? 1 : 0)
           << " r2_started=" << (XProc.R2Started ? 1 : 0)
           << " r3_started=" << (XProc.R3Started ? 1 : 0)
           << " r4_started=" << (XProc.R4Started ? 1 : 0)
           << " r1_triggered=" << (XProc.R1Triggered ? 1 : 0)
           << " r2_triggered=" << (XProc.R2Triggered ? 1 : 0)
           << " r3_triggered=" << (XProc.R3Triggered ? 1 : 0)
           << " r4_triggered=" << (XProc.R4Triggered ? 1 : 0)
           << " triggered=" << (XProc.Verdict.Triggered ? 1 : 0)
           << " root_free=";
    if (XProc.RootFreeAnchorInst)
      errs() << *XProc.RootFreeAnchorInst;
    else
      errs() << "<null>";
    errs() << " root_load=";
    if (XProc.RootNearestLoadInst)
      errs() << *XProc.RootNearestLoadInst;
    else
      errs() << "<null>";
    errs() << "\n";
    if (XProc.Verdict.Triggered) {
      auto appendCallWithAdjDedup =
          [](llvm::SmallVectorImpl<const CallBase *> &OutCalls,
             const CallBase *CB) {
            if (!CB)
              return;
            // 中文注释：仅做相邻去重，避免打平合法重复调用边。
            if (!OutCalls.empty() && OutCalls.back() == CB)
              return;
            OutCalls.push_back(CB);
          };
      auto appendFuncWithAdjDedup =
          [](llvm::SmallVectorImpl<const Function *> &OutFuncs,
             const Function *F) {
            if (!F)
              return;
            // 中文注释：仅做相邻去重，保留路径中“同名函数再次出现”的语义。
            if (!OutFuncs.empty() && OutFuncs.back() == F)
              return;
            OutFuncs.push_back(F);
          };
      auto fillCommonInOutNodeIds = [&](UseTraceInfo &T) {
        for (SVF::NodeID Nid : XProc.Verdict.FormalInNodeIds)
          T.FormalInNodeIds.push_back(static_cast<unsigned>(Nid));
        for (SVF::NodeID Nid : XProc.Verdict.ActualInNodeIds)
          T.ActualInNodeIds.push_back(static_cast<unsigned>(Nid));
        for (SVF::NodeID Nid : XProc.Verdict.FormalOutNodeIds)
          T.FormalOutNodeIds.push_back(static_cast<unsigned>(Nid));
        for (SVF::NodeID Nid : XProc.Verdict.ActualOutNodeIds)
          T.ActualOutNodeIds.push_back(static_cast<unsigned>(Nid));
        for (SVF::NodeID Nid : XProc.Verdict.MSSAPhiNodeIds)
          T.MSSAPhiNodeIds.push_back(static_cast<unsigned>(Nid));
        for (SVF::NodeID Nid : XProc.Verdict.OriginStoreNodeIds)
          T.OriginStoreNodeIds.push_back(static_cast<unsigned>(Nid));
      };
      auto fillPerChainInOutNodeIds =
          [&](UseTraceInfo &T, const AliasXProcCallChain *Chain) {
            auto appendUnsignedNodeUnique =
                [](llvm::SmallVectorImpl<unsigned> &OutIds, SVF::NodeID Nid) {
                  if (Nid == kInvalidSVFGNodeId)
                    return;
                  const unsigned U = static_cast<unsigned>(Nid);
                  for (unsigned E : OutIds) {
                    if (E == U)
                      return;
                  }
                  OutIds.push_back(U);
                };
            if (!Chain) {
              fillCommonInOutNodeIds(T);
              return;
            }
            // 中文注释：按链路输出 in/out，避免每条 use.path 都打印同一份聚合节点。
            for (SVF::NodeID Nid : XProc.Verdict.FormalInNodeIds)
              appendUnsignedNodeUnique(T.FormalInNodeIds, Nid);
            for (SVF::NodeID Nid : Chain->ActualInNodeIds)
              appendUnsignedNodeUnique(T.ActualInNodeIds, Nid);
            for (SVF::NodeID Nid : Chain->FormalOutNodeIds)
              appendUnsignedNodeUnique(T.FormalOutNodeIds, Nid);
            for (SVF::NodeID Nid : Chain->ActualOutNodeIds)
              appendUnsignedNodeUnique(T.ActualOutNodeIds, Nid);
            for (SVF::NodeID Nid : Chain->MSSAPhiNodeIds)
              appendUnsignedNodeUnique(T.MSSAPhiNodeIds, Nid);
            for (SVF::NodeID Nid : XProc.Verdict.OriginStoreNodeIds)
              appendUnsignedNodeUnique(T.OriginStoreNodeIds, Nid);
          };
      auto emitAliasTrace = [&](ArrayRef<const Function *> ExtraFuncs,
                                ArrayRef<const CallBase *> ExtraCalls,
                                const AliasXProcCallChain *Chain) {
        UseTraceInfo T;
        T.UseInst = XProc.Verdict.EvidenceInst
                        ? XProc.Verdict.EvidenceInst
                        : static_cast<const Instruction *>(Anchor);
        // 中文注释：AliasXProc 证据点若是 dealloc 调用（如第二次 free），
        // 必须映射为 Free sink，避免 DF 被误标成 UAF。
        if (const auto *CB = dyn_cast_or_null<CallBase>(T.UseInst)) {
          T.Kind = DPPRule15G::isDeallocCall(CB)
                       ? UseTraceInfo::SinkKind::Free
                       : UseTraceInfo::SinkKind::Use;
        } else {
          T.Kind = UseTraceInfo::SinkKind::Use;
        }
        fillUseTraceContext(T);

        if (Info && Info->ValueFlowBackwardCalls.empty()) {
          llvm::SmallVector<const CallBase *, 16> RawCalls;
          RawCalls.append(CurTraceCalls.begin(), CurTraceCalls.end());
          RawCalls.append(ExtraCalls.begin(), ExtraCalls.end());
          const Function *AnchorF = AnchorInst ? AnchorInst->getFunction() : nullptr;
          if (AnchorF && !RawCalls.empty()) {
            size_t EndAt = RawCalls.size();
            bool FoundAnchorCall = false;
            for (size_t I = 0; I < RawCalls.size(); ++I) {
              const CallBase *CB = RawCalls[I];
              if (!CB)
                continue;
              if (resolveDirectCalleeFromCallsite(CB) == AnchorF) {
                EndAt = I + 1;
                FoundAnchorCall = true;
                break;
              }
            }
            // 中文注释：命中 anchor 调用边即记录前缀，包含“anchor 边在末尾”的情况。
            if (FoundAnchorCall) {
              llvm::SmallVector<const CallBase *, 16> AnchorPrefix(
                  RawCalls.begin(), RawCalls.begin() + EndAt);
              AnchorPrefix =
                  normalizeTraceCallsiteOrder(AnchorPrefix, AnchorInst);
              Info->ValueFlowBackwardCalls.clear();
              Info->ValueFlowBackwardCalls.append(AnchorPrefix.begin(),
                                                  AnchorPrefix.end());
              Info->ValueFlowBackwardFuncs.clear();
              for (const CallBase *CB : Info->ValueFlowBackwardCalls) {
                if (!CB)
                  continue;
                appendFuncUnique(Info->ValueFlowBackwardFuncs, CB->getFunction());
                appendFuncUnique(Info->ValueFlowBackwardFuncs,
                                 resolveDirectCalleeFromCallsite(CB));
              }
            }
          }
        }
        auto hasDirectCallerToCallee = [&](const Function *Caller,
                                           const Function *Callee) -> bool {
          if (!Caller || !Callee || Caller->isDeclaration())
            return false;
          for (const BasicBlock &BB : *Caller) {
            for (const Instruction &I : BB) {
              const auto *CB = dyn_cast<CallBase>(&I);
              if (!CB)
                continue;
              if (resolveDirectCalleeFromCallsite(CB) == Callee)
                return true;
            }
          }
          return false;
        };

        llvm::SmallVector<const CallBase *, 16> ExtraCallsNorm(
            ExtraCalls.begin(), ExtraCalls.end());
        const Function *UseF = T.UseInst ? T.UseInst->getFunction() : nullptr;
        bool DropAnchorOnlyIngress = false;
        // 中文注释：去除后链中与前链相同的公共前缀，避免重复拼接同一段 callsite。
        size_t CommonPrefix = 0;
        while (CommonPrefix < CurTraceCalls.size() &&
               CommonPrefix < ExtraCallsNorm.size() &&
               CurTraceCalls[CommonPrefix] == ExtraCallsNorm[CommonPrefix]) {
          ++CommonPrefix;
        }
        if (CommonPrefix) {
          ExtraCallsNorm.erase(ExtraCallsNorm.begin(),
                               ExtraCallsNorm.begin() + CommonPrefix);
        }

        // 中文注释：若当前无前链、后链仅表示“caller->anchor 函数”的入链，
        // 且后链中不存在非 anchor callee，则不把该入链并入 use.path。
        // 典型场景：double-free 中 use.inst 落在 caller，本轮后链仅用于定位 anchor。
        if (CurTraceCalls.empty() && !ExtraCallsNorm.empty() && AnchorInst &&
            UseF) {
          const Function *AnchorF = AnchorInst->getFunction();
          if (AnchorF && UseF != AnchorF) {
            bool HasNonAnchorCallee = false;
            const Function *FirstCaller =
                ExtraCallsNorm.front() ? ExtraCallsNorm.front()->getFunction()
                                       : nullptr;
            const Function *LastCallee = nullptr;
            for (const CallBase *CB : ExtraCallsNorm) {
              const Function *Callee = resolveDirectCalleeFromCallsite(CB);
              LastCallee = Callee ? Callee : LastCallee;
              if (Callee && Callee != AnchorF)
                HasNonAnchorCallee = true;
            }
            if (!HasNonAnchorCallee && FirstCaller == UseF &&
                LastCallee == AnchorF) {
              DropAnchorOnlyIngress = true;
              ExtraCallsNorm.clear();
            }
          }
        }

        // 中文注释：只有“前链尾 -> 后链首”在调用语义上连通时才拼接；
        // 否则 use 链仅使用后链，避免把 anchor 链硬拼进 use.path。
        bool SplicePrefix = true;
        if (DropAnchorOnlyIngress)
          SplicePrefix = false;
        if (!CurTraceCalls.empty() && !ExtraCallsNorm.empty()) {
          const CallBase *TailCB = CurTraceCalls.back();
          const CallBase *HeadCB = ExtraCallsNorm.front();
          const Function *PrevTail =
              TailCB ? resolveDirectCalleeFromCallsite(TailCB) : nullptr;
          const Function *NextHead = HeadCB ? HeadCB->getFunction() : nullptr;
          if (PrevTail && NextHead) {
            const bool Connected =
                (PrevTail == NextHead) ||
                hasDirectCallerToCallee(PrevTail, NextHead);
            if (!Connected)
              SplicePrefix = false;
          }
        } else if (!CurTraceCalls.empty() && ExtraCallsNorm.empty()) {
          // 中文注释：后链为空时，使用 use.inst 所在函数作为“后链首函数”
          // 做同样的连通性判断；不连通则不拼接锚点前缀。
          const CallBase *TailCB = CurTraceCalls.back();
          const Function *PrevTail =
              TailCB ? resolveDirectCalleeFromCallsite(TailCB) : nullptr;
          const Function *NextHead = UseF;
          if (PrevTail && NextHead) {
            const bool Connected =
                (PrevTail == NextHead) ||
                hasDirectCallerToCallee(PrevTail, NextHead);
            if (!Connected)
              SplicePrefix = false;
          }
        }

        // 中文注释：连通时拼接后向前缀 + 前向后缀；不连通时仅保留后缀（use 链）。
        if (SplicePrefix) {
          for (const CallBase *CB : CurTraceCalls)
            appendCallWithAdjDedup(T.Calls, CB);
        }
        for (const CallBase *CB : ExtraCallsNorm)
          appendCallWithAdjDedup(T.Calls, CB);

        // 中文注释：若 callsite 序列中出现“前一条 callee 与后一条 caller
        // 不连通”的断链，仅保留断链后的后缀，避免把 anchor 链误拼进 use 链。
        if (T.Calls.size() > 1) {
          size_t KeepFrom = 0;
          for (size_t I = 0; I + 1 < T.Calls.size(); ++I) {
            const CallBase *L = T.Calls[I];
            const CallBase *R = T.Calls[I + 1];
            const Function *LeftTail =
                L ? resolveDirectCalleeFromCallsite(L) : nullptr;
            const Function *RightHead = R ? R->getFunction() : nullptr;
            if (!LeftTail || !RightHead)
              continue;
            const bool Connected =
                (LeftTail == RightHead) ||
                hasDirectCallerToCallee(LeftTail, RightHead);
            if (!Connected)
              KeepFrom = I + 1;
          }
          if (KeepFrom > 0 && KeepFrom < T.Calls.size()) {
            T.Calls.erase(T.Calls.begin(), T.Calls.begin() + KeepFrom);
          }
        }

        // 中文注释：统一 use.trace 的 callsite 顺序语义，后续日志与插桩都按外->内解释。
        T.Calls = normalizeTraceCallsiteOrder(T.Calls, T.UseInst);

        // 中文注释：优先按 callsite 还原真实调用链（caller->callee），
        // 避免把值流遍历顺序直接当成调用链输出。
        auto appendCallerCalleeFromCall = [&](const CallBase *CB) {
          if (!CB)
            return;
          appendFuncWithAdjDedup(T.FuncPath, CB->getFunction());
          appendFuncWithAdjDedup(T.FuncPath, resolveDirectCalleeFromCallsite(CB));
        };
        for (const CallBase *CB : T.Calls)
          appendCallerCalleeFromCall(CB);

        // 无 callsite 时退化到原函数集合，保证路径可读。
        if (T.FuncPath.empty()) {
          if (SplicePrefix) {
            for (const Function *FPath : CurTraceFuncs)
              appendFuncWithAdjDedup(T.FuncPath, FPath);
          }
          if (!DropAnchorOnlyIngress) {
            for (const Function *FPath : ExtraFuncs)
              appendFuncWithAdjDedup(T.FuncPath, FPath);
          }
        }

        if (UseF)
          appendFuncWithAdjDedup(T.FuncPath, UseF);
        fillPerChainInOutNodeIds(T, Chain);
        addAccUseTraceUnique(T);
      };

      if (!XProc.Verdict.ReachableCallChains.empty()) {
        for (const AliasXProcCallChain &C : XProc.Verdict.ReachableCallChains)
          emitAliasTrace(C.FuncPath, C.Calls, &C);
      } else {
        emitAliasTrace(XProc.Verdict.TraceFuncs, XProc.Verdict.TraceCalls,
                       nullptr);
      }
    }
  }

  if (Info) {
    for (const Value *V : SourceInfo.OriginValues)
      addValueUnique(Info->OriginValues, V);
    for (const Value *V : SourceInfo.DefOriginValues)
      addValueUnique(Info->DefOriginValues, V);
  }

  for (const UseTraceInfo &UT : AccUseTraces) {
    bool Seen = false;
    for (const UseTraceInfo &ET : Out.UseHits) {
      if (sameUseTrace(ET, UT)) {
        Seen = true;
        break;
      }
    }
    if (!Seen)
      Out.UseHits.push_back(UT);
  }
  Out.AnyUse = !Out.UseHits.empty();

  if (Info) {
    for (const UseTraceInfo &UT : Out.UseHits) {
      bool Seen = false;
      for (const auto &ET : Info->UseTraces) {
        if (sameUseTrace(ET, UT)) {
          Seen = true;
          break;
        }
      }
      if (!Seen)
        Info->UseTraces.push_back(UT);
    }

    // 中文注释：RiskChains 仅表示 anchor 调用链，不再用 use.trace 覆盖。
    // 若当前未显式收集到 anchor 链，则用 backward 链做兜底。
    if (Info->RiskChains.empty() && !Info->ValueFlowBackwardCalls.empty()) {
      DPPRule15GResult::DeallocCallInfo::CallChainInfo AnchorChain;
      AnchorChain.Calls.append(Info->ValueFlowBackwardCalls.begin(),
                               Info->ValueFlowBackwardCalls.end());
      Info->RiskChains.push_back(std::move(AnchorChain));
    }

    // 中文注释：UseChains 专用于 use/free sink 的调用链展示与映射。
    Info->UseChains.clear();
    auto sameCallSeq = [](ArrayRef<const CallBase *> A,
                          ArrayRef<const CallBase *> B) -> bool {
      if (A.size() != B.size())
        return false;
      for (size_t I = 0; I < A.size(); ++I) {
        if (A[I] != B[I])
          return false;
      }
      return true;
    };
    for (const UseTraceInfo &UT : Info->UseTraces) {
      const llvm::SmallVector<const CallBase *, 16> OrderedCalls =
          normalizeTraceCallsiteOrder(UT.Calls, UT.UseInst);
      if (OrderedCalls.empty())
        continue;
      bool SeenChain = false;
      for (const auto &RC : Info->UseChains) {
        if (sameCallSeq(RC.Calls, OrderedCalls)) {
          SeenChain = true;
          break;
        }
      }
      if (SeenChain)
        continue;
      DPPRule15GResult::DeallocCallInfo::CallChainInfo C;
      C.Calls.append(OrderedCalls.begin(), OrderedCalls.end());
      Info->UseChains.push_back(std::move(C));
    }

    Info->HasUseBeforeKill = !Info->UseTraces.empty();
  }

  if (CanUseCECRVerdictCache) {
    Ctx.CECRVerdictCache[CECRVerdictCacheKey] = Out;
    errs() << "[DPPRule15] cecr.verdict-cache"
           << " event=store"
           << " func=" << (Func ? Func->getName() : StringRef("<null>"))
           << " depth=" << CECRDepth
           << " key=" << CECRVerdictCacheKey
           << " kill=" << (Out.AnyKill ? 1 : 0)
           << " use=" << (Out.AnyUse ? 1 : 0)
           << " use_hits=" << Out.UseHits.size() << "\n";
  }

  return Out;
}

// Collect all dealloc callsites in the module (IR scan), while skipping
// inner frees inside extra dealloc wrapper functions (e.g., mosquitto__free).
static void collectDeallocCallsites(Module &M,
                                    SmallVectorImpl<const CallBase *> &Out) {
  Out.clear();
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    bool IsWrapper = DPP::isExtraDeallocFunction(F.getName());
    for (Instruction &I : instructions(F)) {
      const auto *CB = dyn_cast<CallBase>(&I);
      if (!CB)
        continue;
      if (!DPPRule15G::isDeallocCall(CB))
        continue;
      if (IsWrapper)
        continue;
      Out.push_back(CB);
    }
  }
}

} // namespace

DPPRule15G::Result DPPRule15G::run(Module &M, AnalysisManager<Module> &AM) {
  // Common Rule1-8 style: return an empty prioritized map for now.
  Result R{};
  errs() << "[DPPRule15] loop.debug.enabled=" << (Rule15LoopDebug ? 1 : 0)
         << " cfg_window=" << Rule15CFGWindowDepth << "\n";
  auto &SVFRes = AM.getResult<SVFInitPass>(M);
  SVF::PAG *pag = SVFRes.SVFParams.pag;
  SVF::SVFG *svfg = SVFRes.SVFParams.svfg;
  SVF::PTACallGraph *callgraph = SVFRes.SVFParams.CallGraph;
  const auto *InstSVFGMap = &SVFRes.SVFParams.InstToSVFG;
  AnalysisContext Ctx;
  Ctx.Pag = pag;
  Ctx.Svfg = svfg;
  Ctx.CallGraph = callgraph;
  Ctx.InstMap = InstSVFGMap;

  // 调试：按参数导出运行时 SVFG，便于与现有 dot 对比。
  if (Rule15DumpSVFG && svfg && !Rule15DumpSVFGPath.empty()) {
    svfg->dump(Rule15DumpSVFGPath);
    errs() << "[DPPRule15] svfg.dump path=" << Rule15DumpSVFGPath << "\n";
  }

  // Original call pattern: collect analysis points (free/delete) in the module.
  llvm::SmallVector<const CallBase *, 64> DeallocCalls;
  collectDeallocCallsites(M, DeallocCalls);

  // Keep the original call-site traversal structure without extra analysis.
  unsigned Ordinal = 0;
  for (const CallBase *CB : DeallocCalls) {
    if (!CB)
      continue;
    const Function *F = CB->getFunction();
    if (!F)
      continue;

    // 保存原始分析点信息（与备份逻辑一致）。
    DPPRule15GResult::DeallocCallInfo Info;
    Info.Call = CB;
    Info.Caller = F;
    Info.CalleeName = getCalledFuncName(CB);
    Info.Ordinal = Ordinal++;

    // 中文注释：释放函数统一按配置的释放参数下标取值（默认首参数）。
    const Value *PtrVal = getDeallocPointerArg(CB);
    Info.PtrValue = PtrVal;

    // 仅执行“后向遍历得到源头与定义源头”的最小流程。
    (void)analyzeChainFromCall(CB, PtrVal, F, Ctx, &Info);

    R.DeallocCalls.push_back(std::move(Info));
  }

  // 中文注释：根据 Rule15 分析结果构建“仅控制流证据”的轻量插桩计划。
  // 运行时只记录“顶层点”执行，不在插桩阶段做 UAF/DF 判定。
  DPPTraceRiskPlan RiskPlan;
  SmallPtrSet<const Function *, 32> SeenMapFuncs;
  SmallPtrSet<const BasicBlock *, 32> SeenCondBlocks;
  SmallPtrSet<const Instruction *, 32> SeenFlagIncSites;
  SmallPtrSet<const Instruction *, 32> SeenFlagDecSites;

  auto addCondBlock = [&](const BasicBlock *BB) {
    if (!BB)
      return;
    if (!SeenCondBlocks.insert(BB).second)
      return;
    RiskPlan.ConditionalBlocks.push_back(BB);
  };

  auto addMapFunc = [&](const Function *F) {
    if (!F || F->isDeclaration())
      return;
    if (!SeenMapFuncs.insert(F).second)
      return;
    RiskPlan.MapFunctions.push_back(F);
    // 中文注释：值流相关函数保持“函数内全 BB 条件插桩”，用于运行时还原控制流。
    for (const BasicBlock &BB : *F)
      addCondBlock(&BB);
  };

  auto addFlagIncSite = [&](const Instruction *I) {
    if (!I)
      return;
    if (!SeenFlagIncSites.insert(I).second)
      return;
    RiskPlan.FlagIncSites.push_back(I);
  };

  auto addFlagDecSite = [&](const Instruction *I) {
    if (!I)
      return;
    if (!SeenFlagDecSites.insert(I).second)
      return;
    RiskPlan.FlagDecSites.push_back(I);
  };

  auto getTopPoint = [&](ArrayRef<const CallBase *> Calls,
                         const Instruction *Fallback) -> const Instruction * {
    // 中文注释：最上层点统一取“外层第一条 callsite”；无调用链时回退当前指令。
    const llvm::SmallVector<const CallBase *, 16> OrderedCalls =
        normalizeTraceCallsiteOrder(Calls, Fallback);
    if (!OrderedCalls.empty()) {
      const CallBase *TopCall = OrderedCalls.front();
      return TopCall;
    }
    return Fallback;
  };

  using UseTraceInfo = DPPRule15GResult::DeallocCallInfo::UseTraceInfo;
  struct ObjectKey final {
    const Instruction *AnchorInst = nullptr;
    const Instruction *DefOriginInst = nullptr;
    int DefOriginMSSAPhiId = -1;
    bool operator<(const ObjectKey &O) const {
      return std::tie(AnchorInst, DefOriginInst, DefOriginMSSAPhiId) <
             std::tie(O.AnchorInst, O.DefOriginInst, O.DefOriginMSSAPhiId);
    }
  };

  std::map<ObjectKey, uint32_t> ObjectIdMap;
  uint32_t NextObjectId = 1;
  uint32_t NextChainId = 1;

  auto getOrCreateObjectId = [&](const Instruction *AnchorInst,
                                 const Instruction *DefOriginInst,
                                 int DefOriginMSSAPhiId) -> uint32_t {
    ObjectKey K{AnchorInst, DefOriginInst, DefOriginMSSAPhiId};
    auto It = ObjectIdMap.find(K);
    if (It != ObjectIdMap.end())
      return It->second;
    const uint32_t NewId = NextObjectId++;
    ObjectIdMap.emplace(K, NewId);
    return NewId;
  };

  auto resolveDirectCallee = [](const CallBase *CB) -> const Function * {
    if (!CB)
      return nullptr;
    if (const Function *CF = CB->getCalledFunction())
      return CF;
    const Value *CV = CB->getCalledOperand();
    if (!CV)
      return nullptr;
    CV = CV->stripPointerCasts();
    return dyn_cast<Function>(CV);
  };

  auto addObjectChain = [&](uint32_t ObjectId, DPPTraceRiskPlan::SiteType Type,
                            ArrayRef<const CallBase *> Calls,
                            const Instruction *SinkInst) {
    const llvm::SmallVector<const CallBase *, 16> OrderedCalls =
        normalizeTraceCallsiteOrder(Calls, SinkInst);
    const uint32_t ChainId = NextChainId++;
    uint32_t StepNo = 0;
    // 中文注释：调用链统一按“最外层 -> 最内层”写出，便于离线按步骤重放。
    for (const CallBase *CS : OrderedCalls) {
      DPPTraceRiskPlan::ObjectChainStep S;
      S.ObjectId = ObjectId;
      S.ChainId = ChainId;
      S.Type = Type;
      S.StepNo = StepNo++;
      S.CallSite = CS;
      S.Callee = resolveDirectCallee(CS);
      RiskPlan.ObjectChainSteps.push_back(S);
    }
    DPPTraceRiskPlan::ObjectSinkPoint Sink;
    Sink.ObjectId = ObjectId;
    Sink.ChainId = ChainId;
    Sink.Type = Type;
    Sink.Inst = SinkInst;
    RiskPlan.ObjectSinks.push_back(Sink);
  };

  for (const auto &Info : R.DeallocCalls) {
    if (!Info.Call || !Info.HasUseBeforeKill)
      continue;

    // 中文注释：anchor 链优先使用 RiskChains（专用 anchor 链），
    // 若为空则回退到 backward 链，避免误用 use 链导致 anchor 错位。
    llvm::SmallVector<const CallBase *, 16> AnchorCallsGlobalStorage;
    if (!Info.RiskChains.empty()) {
      AnchorCallsGlobalStorage =
          normalizeTraceCallsiteOrder(Info.RiskChains.front().Calls, Info.Call);
    } else if (!Info.ValueFlowBackwardCalls.empty()) {
      AnchorCallsGlobalStorage =
          normalizeTraceCallsiteOrder(Info.ValueFlowBackwardCalls, Info.Call);
    }
    ArrayRef<const CallBase *> AnchorCallsGlobal(AnchorCallsGlobalStorage);

    const Instruction *AnchorTopInst =
        getTopPoint(AnchorCallsGlobal, Info.Call);
    const Function *AnchorTopFunc =
        AnchorTopInst ? AnchorTopInst->getFunction() : nullptr;

    // 中文注释：最上层函数由点位单独处理，不参与 ConditionalBlocks 的 BB 入口插桩。
    SmallPtrSet<const Function *, 4> SkipFullMapFuncs;
    if (AnchorTopFunc)
      SkipFullMapFuncs.insert(AnchorTopFunc);
    for (const auto &UT : Info.UseTraces) {
      if (!UT.UseInst)
        continue;
      const llvm::SmallVector<const CallBase *, 16> OrderedUseCalls =
          normalizeTraceCallsiteOrder(UT.Calls, UT.UseInst);
      const Instruction *UseTopInst = getTopPoint(OrderedUseCalls, UT.UseInst);
      const Function *UseTopFunc = UseTopInst ? UseTopInst->getFunction() : nullptr;
      if (UseTopFunc)
        SkipFullMapFuncs.insert(UseTopFunc);
      if (AnchorTopFunc && UseTopFunc && AnchorTopFunc != UseTopFunc) {
        errs() << "[DPPRule15][trace-plan][warn] top-func-mismatch anchorTop="
               << AnchorTopFunc->getName() << " useTop="
               << UseTopFunc->getName() << "\n";
      }
    }

    auto addMapFuncMaybe = [&](const Function *F) {
      if (!F)
        return;
      if (SkipFullMapFuncs.count(F))
        return;
      addMapFunc(F);
    };

    auto addMapFuncFromInstMaybe = [&](const Instruction *I) {
      if (!I)
        return;
      addMapFuncMaybe(I->getFunction());
    };

    auto addMapFuncFromCallMaybe = [&](const CallBase *CB) {
      if (!CB)
        return;
      addMapFuncMaybe(CB->getFunction());
      if (const Function *CalleeF = CB->getCalledFunction())
        addMapFuncMaybe(CalleeF);
    };

    // 中文注释：把值流相关函数全集加入 map 输出，便于离线精确还原 func/bb。
    addMapFuncMaybe(Info.Call->getFunction());
    for (const Function *F : Info.ValueFlowBackwardFuncs)
      addMapFuncMaybe(F);
    for (const Function *F : Info.ValueFlowForwardFuncs)
      addMapFuncMaybe(F);
    for (const auto &RC : Info.RiskChains)
      for (const CallBase *CB : RC.Calls)
        addMapFuncFromCallMaybe(CB);
    for (const CallBase *CB : Info.ValueFlowBackwardCalls)
      addMapFuncFromCallMaybe(CB);
    addMapFuncFromInstMaybe(AnchorTopInst);

    const Instruction *DefaultDefOriginInst = nullptr;
    for (const Value *DV : Info.DefOriginValues) {
      if (const auto *DI = dyn_cast_or_null<Instruction>(DV)) {
        DefaultDefOriginInst = DI;
        break;
      }
    }

    std::map<uint32_t, bool> AnchorAddedByObject;
    ArrayRef<const CallBase *> AnchorCalls = AnchorCallsGlobal;

    // 中文注释：anchor 最上层点先开门并记录自身，解决“同一 BB 入口先判 flag=0 导致漏记”。
    addFlagIncSite(AnchorTopInst);

    // 中文注释：每个 use/free sink 独立布置窗口；是否为 UAF/DF 留给离线脚本判定。
    for (const auto &UT : Info.UseTraces) {
      if (!UT.UseInst)
        continue;
      const llvm::SmallVector<const CallBase *, 16> OrderedUseCalls =
          normalizeTraceCallsiteOrder(UT.Calls, UT.UseInst);

      addMapFuncMaybe(UT.UseInst->getFunction());
      for (const Function *F : UT.FuncPath)
        addMapFuncMaybe(F);
      for (const CallBase *CB : OrderedUseCalls)
        addMapFuncFromCallMaybe(CB);

      const Instruction *UseTopInst = getTopPoint(OrderedUseCalls, UT.UseInst);
      addMapFuncFromInstMaybe(UseTopInst);

      // 中文注释：若 anchor/use 的最上层点位于同一函数，则把二者之间
      // “可能经过”的中间 BB 加入条件插桩，补齐顶层控制流窗口。
      const BasicBlock *AnchorTopBB =
          AnchorTopInst ? AnchorTopInst->getParent() : nullptr;
      const BasicBlock *UseTopBB =
          UseTopInst ? UseTopInst->getParent() : nullptr;
      if (AnchorTopBB && UseTopBB &&
          AnchorTopBB->getParent() == UseTopBB->getParent() &&
          AnchorTopBB != UseTopBB) {
        const Function *TopF = AnchorTopBB->getParent();
        for (const BasicBlock &MidBB : *TopF) {
          if (&MidBB == AnchorTopBB || &MidBB == UseTopBB)
            continue;
          if (!isPotentiallyReachable(AnchorTopBB, &MidBB))
            continue;
          if (!isPotentiallyReachable(&MidBB, UseTopBB))
            continue;
          addCondBlock(&MidBB);
        }
      }

      const Instruction *ObjAnchorInst =
          UT.ContextAnchorInst ? UT.ContextAnchorInst : Info.Call;
      const Instruction *ObjDefOriginInst =
          UT.ContextDefOriginInst ? UT.ContextDefOriginInst
                                  : DefaultDefOriginInst;
      const int ObjMSSAPhiId = UT.ContextDefOriginMSSAPhiId;
      const uint32_t ObjectId =
          getOrCreateObjectId(ObjAnchorInst, ObjDefOriginInst, ObjMSSAPhiId);

      if (!AnchorAddedByObject[ObjectId]) {
        // 中文注释：若全局 anchor 链为空，尝试从当前 use 链提取“到 anchor 函数为止”的前缀。
        ArrayRef<const CallBase *> AnchorCallsForObject = AnchorCalls;
        llvm::SmallVector<const CallBase *, 8> AnchorCallsDerived;
        if (AnchorCallsForObject.empty()) {
          const Instruction *CtxAnchorInst =
              UT.ContextAnchorInst ? UT.ContextAnchorInst : Info.Call;
          const Function *CtxAnchorFunc =
              CtxAnchorInst ? CtxAnchorInst->getFunction() : nullptr;
          if (CtxAnchorFunc) {
            bool HitAnchor = false;
            for (const CallBase *CB : OrderedUseCalls) {
              if (!CB)
                continue;
              AnchorCallsDerived.push_back(CB);
              if (resolveDirectCallee(CB) == CtxAnchorFunc) {
                HitAnchor = true;
                break;
              }
            }
            if (HitAnchor)
              AnchorCallsForObject = AnchorCallsDerived;
          }
        }
        addObjectChain(ObjectId, DPPTraceRiskPlan::SiteType::AnchorFree,
                       AnchorCallsForObject, Info.Call);
        AnchorAddedByObject[ObjectId] = true;
      }

      const DPPTraceRiskPlan::SiteType SinkType =
          (UT.Kind == UseTraceInfo::SinkKind::Free)
              ? DPPTraceRiskPlan::SiteType::FreeSink
              : DPPTraceRiskPlan::SiteType::UseSink;
      addObjectChain(ObjectId, SinkType, OrderedUseCalls, UT.UseInst);

      // 中文注释：use 顶层点由“log_if + dec”一体化处理，不再走 PointCondLogSites。
      addFlagDecSite(UseTopInst);
    }
  }

  if (!RiskPlan.MapFunctions.empty() || !RiskPlan.PointAlwaysLogSites.empty() ||
      !RiskPlan.PointCondLogSites.empty() || !RiskPlan.FlagIncSites.empty() ||
      !RiskPlan.FlagDecSites.empty() || !RiskPlan.FlagDecBlocks.empty() ||
      !RiskPlan.ObjectChainSteps.empty() || !RiskPlan.ObjectSinks.empty())
    dppTraceInstrumentRiskPlan(M, RiskPlan);

  return R;
}

bool DPPRule15G::isCallerKnownAlloc(const Function *F) {
  // Minimal wrapper: reuse known alloc registry when queried.
  return F && DPP::isKnownAllocFunction(F->getName());
}

bool DPPRule15G::isAllocFunc(StringRef CalleeName, const Function *Caller) {
  (void)Caller;
  // Minimal wrapper: treat known alloc names as alloc functions.
  return !CalleeName.empty() && DPP::isKnownAllocFunction(CalleeName);
}

bool DPPRule15G::isAllocCall(const CallBase *CB) {
  // Minimal wrapper: use known alloc names or Saber checker.
  if (!CB)
    return false;
  StringRef Name = getCalledFuncName(CB);
  if (DPP::isKnownAllocFunction(Name))
    return true;
  return SVF::SaberCheckerAPI::getCheckerAPI()->isMemAlloc(CB);
}

bool DPPRule15G::isCallerKnownDealloc(const Function *F) {
  // Minimal wrapper: reuse known dealloc registry when queried.
  return F && DPP::isKnownDeallocFunction(F->getName());
}

bool DPPRule15G::isDeallocFunc(StringRef CalleeName, const Function *Caller) {
  (void)Caller;
  // Minimal wrapper: treat known dealloc names as dealloc functions.
  return !CalleeName.empty() && DPP::isKnownDeallocFunction(CalleeName);
}

bool DPPRule15G::isDeallocCall(const CallBase *CB) {
  // Minimal wrapper: use known dealloc names or Saber checker.
  if (!CB)
    return false;
  StringRef Name = getCalledFuncName(CB);
  if (DPP::isKnownDeallocFunction(Name))
    return true;
  return SVF::SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB);
}

StringRef DPPRule15G::getCalledFuncName(const CallBase *CB) {
  // Minimal helper: return direct callee name when possible.
  if (!CB)
    return "";
  if (const Function *F = CB->getCalledFunction())
    return F->getName();
  const Value *CV = CB->getCalledOperand();
  if (!CV)
    return "";
  CV = CV->stripPointerCasts();
  if (const Function *F2 = dyn_cast<Function>(CV))
    return F2->getName();
  return "";
}

raw_ostream &DPPRule15GResult::print(raw_ostream &OS) const {
  // Common Rule1-8 style printing: only dump prioritized map.
  OS << "Prioritized data objects by Rule 15:\n";
  for (auto Ptr : PrioritizedPtrMap) {
    auto *const I = Ptr.getFirst();
    auto Score = Ptr.getSecond();
    OS << *I << ", score = " << Score << "\n";
  }
  return OS;
}
