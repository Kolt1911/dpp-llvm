#ifndef LLVM_DPP_DPPRULE12_H
#define LLVM_DPP_DPPRULE12_H

#include <string>

#include "llvm/ADT/SmallVector.h"
#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/DPPRule.h"
#include "llvm/IR/PassManager.h"

namespace llvm {
namespace DPP {

class DPPRule12GResult;

class DPPRule12G : public AnalysisInfoMixin<DPPRule12G> {
  friend AnalysisInfoMixin<DPPRule12G>;
public:
  using Result = DPPRule12GResult;

  static const char RuleName[];
  static AnalysisKey Key;

  Result run(Module &M, AnalysisManager<Module> &AM);
};

class DPPRule12GResult : public DPPResult<DPPRule12G> {
  friend DPPRule12G;
public:
  struct SinkInfo {
    const Instruction *Inst = nullptr;
    std::string Kind;
    bool FromLoop = false;
    bool IsWrite = false;
  };
  llvm::DPP::DPPMap PrioritizedPtrMap;
  SmallVector<SinkInfo, 32> Sinks;
  DPPRule12GResult() {}
  raw_ostream &print(raw_ostream &OS) const;
};

class [[maybe_unused]] DPPRule12GPrinterPass
    : public DPPGlobalPrinterPass<DPPRule12G> {
public:
  [[maybe_unused]] DPPRule12GPrinterPass(raw_ostream &OS)
      : DPPGlobalPrinterPass(OS) {}
};

} // namespace DPP
} // namespace llvm

#endif // LLVM_DPP_DPPRULE12_H
