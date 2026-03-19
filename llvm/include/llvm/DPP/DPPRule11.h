// /media/hyb/DPP/dpp-llvm/llvm/include/llvm/DPP/DPPRule11.h

#ifndef LLVM_DPP_DPPRule11_H
#define LLVM_DPP_DPPRule11_H

#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/DPPRule.h"
#include "llvm/DPP/DPPRule1.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/SmallVector.h"
#include <string>


namespace SVF {
class SVFG;
class PAG;
class AndersenWaveDiff;
class FlowSensitive;
class ContextDDA;
typedef unsigned NodeID;
class StmtVFGNode;
typedef StmtVFGNode StmtSVFGNode;
}

namespace llvm {
class Loop;
class DominatorTree;
namespace DPP {

class DPPRule11GResult;

/*struct WrapperFunctionInfo {
  std::string File;
  std::string Kind;
  std::string Name;
  unsigned StartLine = 0;
  unsigned EndLine = 0;
  llvm::SmallVector<std::string, 4> CalleeNames;
  llvm::SmallVector<unsigned, 4> CallLines;
};*/

class DPPRule11G : public AnalysisInfoMixin<DPPRule11G> {
  friend AnalysisInfoMixin<DPPRule11G>;
public:
  using Result = DPPRule11GResult;
  static AnalysisKey Key;
  static const char RuleName[];
  Result run(Module &M, AnalysisManager<Module> &AM);

private:
  using InstSet = SetVector<const Instruction*>;
  using FuncSet = SetVector<const Function*>;
  using AllocInfoMap = MapVector<const Instruction*, InstSet>;

  bool isAllocFunc(StringRef CalleeName, const Function *Caller) const;
  bool isAllocCall(const CallBase *CB) const;
  bool isCallerKnownAlloc(const Function *F) const;
  bool matchesBuiltinNewPrefix(StringRef Name) const;
  void initializeAllocNameCache() const;

  bool isDeallocFunc(StringRef CalleeName, const Function *Caller) const;
  bool isDeallocCall(const CallBase *CB) const;
  bool isCallerKnownDealloc(const Function *F) const;

  mutable bool AllocNameCacheBuilt = false;
  mutable llvm::StringSet<> KnownAllocNames;
  mutable llvm::StringSet<> WrapperAllocNames;
  mutable llvm::StringSet<> KnownDeallocNames;
  mutable llvm::StringSet<> WrapperDeallocNames;
  mutable llvm::StringMap<WrapperFunctionInfo> WrapperFunctionInfos;

  bool isDeallocFunc(StringRef Name) const;
  StringRef getCalledFuncName(const CallBase *CB) const;

  void collectAllAllocationSites(Module &M, AllocInfoMap &AllocAliases);
  void expandPointerAliases(const Instruction *Start, InstSet &AliasSet);

  struct PtrLifespan {
    SetVector<const Value*> Ptrs;
    SetVector<const Value*> Slots;
    SetVector<const Value*> ExternalSlots;
    SmallVector<const Instruction*, 32> Uses;
    SmallVector<const Instruction*, 16> Frees;
  };

  PtrLifespan collectPtrLifespan(const Instruction *AllocI,
                                 SVF::PAG *pag,
                                 SVF::FlowSensitive *pta,
                                 SVF::SVFG *svfg,
                                 SVF::ContextDDA *CtxDDA,
                                 const DataLayout &DL,
                                 llvm::FunctionAnalysisManager &FAMgr,
                                 const llvm::DenseMap<const llvm::Instruction*, const SVF::StmtSVFGNode*> *InstSVFGMap) const;

  PtrLifespan collectPtrLifespanMSSA(const Instruction *AllocI,
                                     SVF::PAG *pag,
                                     SVF::FlowSensitive *pta,
                                     SVF::SVFG *svfg,
                                     SVF::ContextDDA *CtxDDA,
                                     const DataLayout &DL,
                                     llvm::FunctionAnalysisManager &FAMgr) const;

  bool isTaintedInst(const Instruction *I,
                     const DPPRule1G::Result &TaintedInfo,
                     SVF::PAG *pag, SVF::SVFG *svfg) const;

  bool rule1LoopPattern(const Instruction *AllocI,
                        ArrayRef<const Instruction*> Uses,
                        ArrayRef<const Instruction*> Frees,
                        const LoopInfo &LI,
                        const DPPRule1G::Result &TaintedInfo,
                        SVF::PAG *pag, SVF::SVFG *svfg) const;

  bool rule2UAF(ArrayRef<const Instruction*> Uses,
                ArrayRef<const Instruction*> Frees,
                const DPPRule1G::Result &TaintedInfo,
                SVF::PAG *pag, SVF::SVFG *svfg,
                const DominatorTree &DT) const;

  bool rule3DoubleFree(ArrayRef<const Instruction*> Frees,
                       const DPPRule1G::Result &TaintedInfo,
                       SVF::PAG *pag, SVF::SVFG *svfg,
                       const DominatorTree &DT) const;

  const Loop *getInnermostLoop(const Instruction *I, const LoopInfo &LI) const;
  /// Per-allocation scope control to avoid cross-function noise when collecting uses
  mutable MapVector<const Instruction*, FuncSet> AllocScopeCache;
  mutable const FuncSet *ActiveScopeFilter = nullptr;
  bool isValueInActiveScope(const Value *V) const;

};

class DPPRule11GResult : public DPPResult<DPPRule11G> {
  friend DPPRule11G;
public:
  DPPMap PrioritizedPtrMap;
  raw_ostream &print(raw_ostream &OS) const;
  bool empty() const { return PrioritizedPtrMap.empty(); }
};

class [[maybe_unused]] DPPRule11GPrinterPass
    : public DPPGlobalPrinterPass<DPPRule11G> {
public:
  [[maybe_unused]] DPPRule11GPrinterPass(raw_ostream &OS)
      : DPPGlobalPrinterPass(OS) {}
};

} // namespace DPP
} // namespace llvm

#endif
