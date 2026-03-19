// /media/hyb/DPP/dpp-llvm/llvm/include/llvm/DPP/DPPRule10.h

#ifndef LLVM_DPP_DPPRULE10_H
#define LLVM_DPP_DPPRULE10_H

#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/DPPRule.h"
#include "llvm/DPP/DPPRule1.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/SmallVector.h"
#include <string>


namespace SVF {
class SVFG;
class PAG;
class AndersenWaveDiff;
class FlowSensitive;
class FlowSensitiveTBHC;
typedef unsigned NodeID;
}

namespace llvm {
class Loop;
class DominatorTree;
namespace DPP {

class DPPRule10GResult;

/*struct WrapperFunctionInfo {
  std::string File;
  std::string Kind;
  std::string Name;
  unsigned StartLine = 0;
  unsigned EndLine = 0;
  llvm::SmallVector<std::string, 4> CalleeNames;
  llvm::SmallVector<unsigned, 4> CallLines;
};*/

class DPPRule10G : public AnalysisInfoMixin<DPPRule10G> {
  friend AnalysisInfoMixin<DPPRule10G>;
public:
  using Result = DPPRule10GResult;
  static AnalysisKey Key;
  static const char RuleName[];
  Result run(Module &M, AnalysisManager<Module> &AM);

private:
  using InstSet = DenseSet<const Instruction*>;
  using AllocInfoMap = DenseMap<const Instruction*, InstSet>;

  bool isAllocFunc(StringRef CalleeName, const Function *Caller) const;
  bool isAllocCall(const CallBase *CB) const;
  bool isCallerKnownAlloc(const Function *F) const;
  bool matchesBuiltinNewPrefix(StringRef Name) const;
  void initializeAllocNameCache() const;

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

  DenseSet<const Value*> buildPTAAliasesForAlloc(const Instruction *AllocI,
                                                 SVF::PAG *pag,
                                                 SVF::AndersenWaveDiff *pta) const;

  DenseSet<const Value*> buildPTAAliasesForAlloc(const Instruction *AllocI,
                                                 SVF::PAG *pag,
                                                 SVF::FlowSensitiveTBHC *pta) const;

  void collectUsesAndFreesFromValues(const DenseSet<const Value*> &AliasVals,
                                     SmallVectorImpl<const Instruction*> &Uses,
                                     SmallVectorImpl<const Instruction*> &Frees,
                                     SVF::PAG *pag,
                                     SVF::AndersenWaveDiff *pta) const;

  void collectUsesAndFreesFromValues(const DenseSet<const Value*> &AliasVals,
                                     SmallVectorImpl<const Instruction*> &Uses,
                                     SmallVectorImpl<const Instruction*> &Frees,
                                     SVF::PAG *pag,
                                     SVF::FlowSensitiveTBHC *pta) const;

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
  

};

class DPPRule10GResult : public DPPResult<DPPRule10G> {
  friend DPPRule10G;
public:
  DPPMap PrioritizedPtrMap;
  raw_ostream &print(raw_ostream &OS) const;
  bool empty() const { return PrioritizedPtrMap.empty(); }
};

class [[maybe_unused]] DPPRule10GPrinterPass
    : public DPPGlobalPrinterPass<DPPRule10G> {
public:
  [[maybe_unused]] DPPRule10GPrinterPass(raw_ostream &OS)
      : DPPGlobalPrinterPass(OS) {}
};

} // namespace DPP
} // namespace llvm

#endif
