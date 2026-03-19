#ifndef LLVM_DPP_DPPRULE13_H
#define LLVM_DPP_DPPRULE13_H

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/DPP/DPPRule.h"
#include "llvm/IR/IRBuilder.h"

// SVF 前向声明
namespace SVF {
class PAG;
class FlowSensitive;
class SVFG;
class ContextDDA;
class StmtVFGNode;
}

namespace llvm {
namespace DPP {

class DPPRule13 : public PassInfoMixin<DPPRule13> {
public:
  // 类型定义必须在 public 部分(被 public 方法引用)
  using InstSet = SetVector<const Instruction *>;

  struct PtrLifespan {
    SetVector<const Value *> Ptrs;
    SmallVector<const Instruction *, 32> Uses;
    SmallVector<const Instruction *, 16> Frees;
  };

  using AllocInfoMap = MapVector<const Instruction *, InstSet>;

  PreservedAnalyses run(Module &M, AnalysisManager<Module> &AM);

  // 工具方法
  StringRef getCalledFuncName(const CallBase *CB) const;
  bool isAllocFunc(StringRef CalleeName, const Function *Caller) const;
  bool isDeallocFunc(StringRef CalleeName, const Function *Caller) const;
  bool isAllocCall(const CallBase *CB) const;
  bool isDeallocCall(const CallBase *CB) const;
  Value *getSizeValue(Instruction *I, IRBuilder<> &B, Module &M) const;

  // 复用 Rule11 的接口
  void collectAllAllocationSites(Module &M, AllocInfoMap &AllocAliases);
  PtrLifespan collectPtrLifespan(const Instruction *AllocI,
                                 SVF::PAG *pag, SVF::FlowSensitive *pta, SVF::SVFG *svfg,
                                 SVF::ContextDDA *CtxDDA, const DataLayout &DL,
                                 AnalysisManager<Function> &FAMgr,
                                 const DenseMap<const Instruction *, const SVF::StmtVFGNode *> *InstSVFGMap) const;

private:

  using FuncSet = SetVector<const Function *>;
  // Mirror Rule11 per-allocation scope cache for collectPtrLifespan
  mutable MapVector<const Instruction *, FuncSet> AllocScopeCache;

  bool isCallerKnownAlloc(const Function *F) const;
  bool isCallerKnownDealloc(const Function *F) const;

  // 插桩辅助
  struct RuntimeHooks {
    FunctionCallee AllocFn;
    FunctionCallee FreeFn;
    FunctionCallee UseFn;
  };

  RuntimeHooks getOrCreateRuntimeHooks(Module &M) const;
  Value *castToI8Ptr(IRBuilder<> &B, Value *Ptr) const;
  const Value *guessPtrForUse(const Instruction *I) const;
  const Value *guessPtrForFree(const Instruction *I) const;
};

} // namespace DPP
} // namespace llvm

#endif // LLVM_DPP_DPPRULE13_H
