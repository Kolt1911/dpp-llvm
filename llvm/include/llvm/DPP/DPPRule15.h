#ifndef LLVM_DPP_DPPRULE15_H
#define LLVM_DPP_DPPRULE15_H

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/DPPRule.h"
#include "llvm/IR/PassManager.h"

namespace llvm {
class Instruction;
class CallBase;
class LoadInst;
class Function;
class Module;
class Value;

namespace DPP {

class DPPRule15GResult;

class DPPRule15G : public AnalysisInfoMixin<DPPRule15G> {
  friend AnalysisInfoMixin<DPPRule15G>;
public:
  using Result = DPPRule15GResult;

  static AnalysisKey Key;
  static const char RuleName[];

  Result run(Module &M, AnalysisManager<Module> &AM);

  static bool isCallerKnownAlloc(const Function *F);
  static bool isAllocFunc(StringRef CalleeName, const Function *Caller);
  static bool isAllocCall(const CallBase *CB);
  static bool isCallerKnownDealloc(const Function *F);
  static bool isDeallocFunc(StringRef CalleeName, const Function *Caller);
  static bool isDeallocCall(const CallBase *CB);
  static StringRef getCalledFuncName(const CallBase *CB);
};

class DPPRule15GResult : public DPPResult<DPPRule15G> {
  friend DPPRule15G;
public:
  struct DeallocCallInfo {
    struct CrossCallsiteInfo {
      const CallBase *Call = nullptr;
      const Value *ActualVal = nullptr;
    };
    struct CallChainInfo {
      SmallVector<const CallBase *, 8> Calls;
    };
    struct UseTraceInfo {
      enum class SinkKind : uint8_t {
        Use,
        Free
      };
      const Instruction *UseInst = nullptr;
      SinkKind Kind = SinkKind::Use;
      // 当前 use 对应的分析上下文（use 级别）：
      // - ContextAnchorInst: 当前层正在分析的（虚拟）free 指令
      // - ContextDefOriginInst: 当前层定义源点（通常是 store）
      // - ContextDefOriginMSSAPhiId: 当前层定义源点对应的 MSSAPHI id
      const Instruction *ContextAnchorInst = nullptr;
      const Instruction *ContextDefOriginInst = nullptr;
      int ContextDefOriginMSSAPhiId = -1;
      SmallVector<const CallBase *, 8> Calls;
      SmallVector<const Function *, 8> FuncPath;
      // 跨过程 in/out 关键节点（仅保存 SVFG NodeID，避免保存节点对象或完整路径）。
      SmallVector<unsigned, 8> FormalInNodeIds;
      SmallVector<unsigned, 8> ActualInNodeIds;
      SmallVector<unsigned, 8> FormalOutNodeIds;
      SmallVector<unsigned, 8> ActualOutNodeIds;
      SmallVector<unsigned, 8> MSSAPhiNodeIds;
      SmallVector<unsigned, 8> OriginStoreNodeIds;
    };
    const CallBase *Call = nullptr;
    const Function *Caller = nullptr;
    StringRef CalleeName;
    const Value *PtrValue = nullptr;
    const Value *Slot = nullptr;
    const LoadInst *Load = nullptr;
    SmallVector<const Value *, 4> OriginValues;
    SmallVector<const Value *, 4> DefOriginValues;
    const Instruction *KillInst = nullptr;
    bool HasStoreKill = false;
    bool HasUseBeforeKill = false;
    bool HasEscapeRisk = false;
    bool LimitExceeded = false;
    bool HasCrossFunction = false;
    bool IsSafe = false;
    unsigned Ordinal = 0;
    SmallVector<CrossCallsiteInfo, 8> CrossCalls;
    // 中文注释：Anchor 专用调用链（用于 anchor top-point 与 anchor step 映射）。
    SmallVector<CallChainInfo, 4> RiskChains;
    // 中文注释：Use/Free sink 专用调用链（用于 risk.chain 打印与 use step 映射）。
    SmallVector<CallChainInfo, 8> UseChains;
    SmallVector<UseTraceInfo, 16> UseTraces;
    SmallVector<const CallBase *, 8> ValueFlowBackwardCalls;
    SmallVector<const CallBase *, 8> ValueFlowForwardCalls;
    SmallVector<const Function *, 8> ValueFlowBackwardFuncs;
    SmallVector<const Function *, 8> ValueFlowForwardFuncs;
    SmallVector<const Instruction *, 4> ValueFlowOrigins;
  };

  DPPMap PrioritizedPtrMap;
  SmallVector<DeallocCallInfo, 32> DeallocCalls;
  raw_ostream &print(raw_ostream &OS) const;
  bool empty() const { return PrioritizedPtrMap.empty(); }
};

class [[maybe_unused]] DPPRule15GPrinterPass
    : public DPPGlobalPrinterPass<DPPRule15G> {
public:
  [[maybe_unused]] DPPRule15GPrinterPass(raw_ostream &OS)
      : DPPGlobalPrinterPass(OS) {}
};

} // namespace DPP
} // namespace llvm

#endif // LLVM_DPP_DPPRULE15_H
