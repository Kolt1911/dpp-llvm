//
// Created by salman on 3/8/21.
//

#ifndef DPP_DPPRULE17_H
#define DPP_DPPRULE17_H

#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/DPPRule.h"

#include "set"

namespace SVF {
class PAG;
class PTACallGraph;
class SVFG;
} // namespace SVF

using namespace llvm;
using namespace std;
using namespace SVF;


#define BACKWARD_CMPS17 2
#define BACKWARD_CMP_PATHS17 2

#define NO_CMP17 -3
#define YES_CMP17 1
#define HAVE_NONE_BOUND17 -2
#define HAVE_CONSTANT_BOUND17 1
#define HAVE_VARIABLE_BOUND17 -2
#define POTENTIALLY_UNSAFE_USE17 -1
#define POTENTIALLY_SAFE_USE17 1

typedef struct DPPScore17_t {
    unsigned long long ID;
    signed int Score;
} DPPScore17;

enum class BoundApproxType17 {
    VARIABLE = 0,
    CONSTANT
};

typedef struct InputFunction17_t {
    StringRef name;
    unsigned int inputArgStart;
    bool considerRet;
} InputFunction17;

using InputFunctionMap17 = DenseMap<StringRef, InputFunction17 *>;

//DenseMap<const Value *, int32_t> Rule1Global(PAG *pag, PTACallGraph* callgraph, SVFG *svfg);


namespace llvm {
namespace DPP {

class DPPRule17G;
class DPPRule17GResult;

class DPPRule17G : public AnalysisInfoMixin<DPPRule17G> {
    friend AnalysisInfoMixin<DPPRule17G>;
public:
    using SVFNodeSet = std::set<uint32_t>;

public:
    SVFNodeSet InputSVFGNodes;
    SVFNodeSet TaintedSVFNodes;
    SVFNodeSet UnsafeSVFNodes;

    // to store input dependent library functions
    InputFunctionMap17 InputFunctions;

public:
    using Result = DPPRule17GResult;

    static const char RuleName[];
    static AnalysisKey Key;

    Result run(Module &M, AnalysisManager <Module> &AM);
    void Rule1Init();
    bool isInputReadingFunction(StringRef funcName);
    unsigned int getInputArgStart(StringRef funcName);
    const VFGNode* getVFGNodeFromValue(SVF::PAG *pag, SVF::SVFG *svfg, const Value *val);
    DenseSet<SVF::PAGNode *> getPointedObjectsByPtr(const Value *Ptr, SVF::SVFG *svfg);
    void updateTaintList(SVF::SVFG *svfg, const SVF::VFGNode* arg_vNode);
};

class DPPRule17GResult : public DPPResult<DPPRule17G> {
  friend DPPRule17G;
public:
  llvm::DPP::DPPMap PrioritizedPtrMap;
  DenseSet<unsigned> TaintedSVFObjNodes;

  // 新增：直接保存被判定为污点的 IR Value（用于其它规则避免访问 SVFG）
  DenseSet<const Value*> TaintedValues;

  bool isValueTainted(const Value *V) const {
    return V && TaintedValues.count(V);
  }

  raw_ostream &print(raw_ostream &OS) const;
};

class [[maybe_unused]] DPPRule17GPrinterPass
    : public DPPGlobalPrinterPass<DPPRule17G> {
public:
    [[maybe_unused]] DPPRule17GPrinterPass(raw_ostream &OS)
            : DPPGlobalPrinterPass(OS) {}
};

} // namespace DPP
} // namespace llvm

#endif //DPP_DPPRULE17_H
