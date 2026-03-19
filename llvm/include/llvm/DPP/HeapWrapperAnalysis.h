//
// HeapWrapperAnalysis.h
//

#ifndef LLVM_DPP_HEAPWRAPPERANALYSIS_H
#define LLVM_DPP_HEAPWRAPPERANALYSIS_H

#include "llvm/DPP/DPPRule.h"
#include "llvm/DPP/DPPUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Function.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>

namespace llvm {
namespace DPP {

enum class AllocOutKind {
  Return = 0,
  OutParam
};

struct AllocSemantic {
  llvm::StringRef Name;
  AllocOutKind OutKind = AllocOutKind::Return;
  unsigned OutParamIndex = 0;
  llvm::SmallVector<unsigned, 2> SizeArgIndices;
};

struct SizeMapping {
  enum Kind {
    Param = 0,
    Const,
    Unknown
  } MapKind = Unknown;
  unsigned ParamIndex = 0;
  uint64_t ConstValue = 0;
  std::string Note;
};

struct FieldPath {
  enum RootKind {
    Return = 0,
    SRet,
    OutParam,
    ParamAlias
  } Root = Return;
  unsigned RootIndex = 0;
  llvm::SmallVector<int64_t, 4> Indices;
};

struct AllocSite {
  const llvm::CallBase *Call = nullptr;
  const AllocSemantic *Sem = nullptr;
  const llvm::Value *OutPtr = nullptr;
  llvm::SmallVector<const llvm::Value *, 2> SizeArgs;
  const llvm::Type *AllocType = nullptr;
  unsigned AllocSiteIndex = 0;
};

struct WrapperBinding {
  enum ExposeKind {
    ExposeReturn = 0,
    ExposeOutParam,
    ExposeReturnField,
    ExposeParamAlias
  } Expose = ExposeReturn;
  unsigned ParamIndex = 0;
  FieldPath Field;
  llvm::SmallVector<SizeMapping, 2> SizeMaps;
  unsigned AllocSiteIndex = 0;
  const llvm::Type *PrimaryType = nullptr;
};

struct FieldBinding {
  FieldPath Path;
  WrapperBinding Binding;
};

struct WrapperSummary {
  const llvm::Function *Wrapper = nullptr;
  llvm::SmallVector<AllocSite, 4> AllocSites;
  llvm::SmallVector<WrapperBinding, 8> Bindings;
  llvm::SmallVector<FieldBinding, 8> FieldMap;
  const llvm::Type *PrimaryType = nullptr;
  bool IsWrapper = false;
  llvm::SmallVector<std::string, 4> Notes;
};

class HeapWrapperAnalysisResult;

class HeapWrapperAnalysis : public AnalysisInfoMixin<HeapWrapperAnalysis> {
  friend AnalysisInfoMixin<HeapWrapperAnalysis>;
public:
  using Result = HeapWrapperAnalysisResult;

  static AnalysisKey Key;
  static const char RuleName[];

  Result run(llvm::Module &M, llvm::AnalysisManager<llvm::Module> &AM);
};

class HeapWrapperAnalysisResult : public DPPResult<HeapWrapperAnalysis> {
  friend HeapWrapperAnalysis;
public:
  const WrapperSummary *getSummary(const llvm::Function *F) const;
  bool isWrapper(const llvm::Function *F) const;
  const llvm::DenseMap<const llvm::Function *, WrapperSummary> &getAllSummaries() const {
    return Summaries;
  }
  raw_ostream &print(raw_ostream &OS) const;

private:
  llvm::DenseMap<const llvm::Function *, WrapperSummary> Summaries;
};

} // namespace DPP
} // namespace llvm

#endif // LLVM_DPP_HEAPWRAPPERANALYSIS_H
