#ifndef LLVM_DPP_DPPRULE14_H
#define LLVM_DPP_DPPRULE14_H

#include <string>
#include <cstdint>

#include "llvm/ADT/SmallVector.h"
#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/DPPRule.h"
#include "llvm/IR/PassManager.h"

namespace llvm {
class Instruction;
class Module;
class Value;

namespace DPP {

class DPPRule14GResult;

class DPPRule14G : public AnalysisInfoMixin<DPPRule14G> {
  friend AnalysisInfoMixin<DPPRule14G>;
public:
  using Result = DPPRule14GResult;

  static const char RuleName[];
  static AnalysisKey Key;

  Result run(Module &M, AnalysisManager<Module> &AM);
};

class DPPRule14GResult : public DPPResult<DPPRule14G> {
  friend DPPRule14G;
public:
  struct AccessInfo {
    const Instruction *Inst = nullptr;
    std::string Kind;
    bool IsWrite = false;
    std::string File;
    unsigned Line = 0;
    unsigned Col = 0;
    const Value *Base = nullptr;
    const Value *Offset = nullptr;
    uint64_t OffsetScale = 1;
    int64_t OffsetConst = 0;
    bool HasOffset = false;
    bool OffsetIsIndex = false;
    const Value *Len = nullptr;
    uint64_t LenConst = 0;
    bool LenIsConst = false;
    bool LenIsSizeT = false;
    SmallVector<const Instruction *, 8> RiskInsts;
  };

  llvm::DPP::DPPMap PrioritizedPtrMap;
  SmallVector<AccessInfo, 64> Accesses;
  raw_ostream &print(raw_ostream &OS) const;
};

class [[maybe_unused]] DPPRule14GPrinterPass
    : public DPPGlobalPrinterPass<DPPRule14G> {
public:
  [[maybe_unused]] DPPRule14GPrinterPass(raw_ostream &OS)
      : DPPGlobalPrinterPass(OS) {}
};

} // namespace DPP
} // namespace llvm

#endif // LLVM_DPP_DPPRULE14_H
