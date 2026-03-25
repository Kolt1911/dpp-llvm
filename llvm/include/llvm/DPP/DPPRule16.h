//
// Created by salman on 3/8/21.
//

#ifndef DPP_DPPRULE16_H
#define DPP_DPPRULE16_H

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


#define BACKWARD_CMPS16 2
#define BACKWARD_CMP_PATHS16 2

#define NO_CMP16 -3
#define YES_CMP16 1
#define HAVE_NONE_BOUND16 -2
#define HAVE_CONSTANT_BOUND16 1
#define HAVE_VARIABLE_BOUND16 -2
#define POTENTIALLY_UNSAFE_USE16 -1
#define POTENTIALLY_SAFE_USE16 1

typedef struct DPPScore16_t {
    unsigned long long ID;
    signed int Score;
} DPPScore16;

enum class BoundApproxType16 {
    VARIABLE = 0,
    CONSTANT
};

typedef struct InputFunction16_t {
    StringRef name;
    unsigned int inputArgStart;
    bool considerRet;
} InputFunction16;

using InputFunctionMap16 = DenseMap<StringRef, InputFunction16 *>;

//DenseMap<const Value *, int32_t> Rule1Global(PAG *pag, PTACallGraph* callgraph, SVFG *svfg);


namespace llvm {
namespace DPP {

class DPPRule16G;
class DPPRule16GResult;

class DPPRule16G : public AnalysisInfoMixin<DPPRule16G> {
    friend AnalysisInfoMixin<DPPRule16G>;
public:
    using SVFNodeSet = std::set<uint32_t>;

public:
    SVFNodeSet InputSVFGNodes;
    SVFNodeSet TaintedSVFNodes;
    SVFNodeSet UnsafeSVFNodes;

    // to store input dependent library functions
    InputFunctionMap16 InputFunctions;

public:
    using Result = DPPRule16GResult;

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

class DPPRule16GResult : public DPPResult<DPPRule16G> {
  friend DPPRule16G;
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

class [[maybe_unused]] DPPRule16GPrinterPass
    : public DPPGlobalPrinterPass<DPPRule16G> {
public:
    [[maybe_unused]] DPPRule16GPrinterPass(raw_ostream &OS)
            : DPPGlobalPrinterPass(OS) {}
};

} // namespace DPP
} // namespace llvm

#endif //DPP_DPPRULE16_H
