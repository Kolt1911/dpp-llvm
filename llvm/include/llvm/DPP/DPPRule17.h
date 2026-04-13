//
// Created by salman on 3/8/21.
//

#ifndef DPP_DPPRULE17_H
#define DPP_DPPRULE17_H

#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/DPPRule.h"
#include "llvm/ADT/SmallVector.h"

#include "set"
#include <string>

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
  enum class EventKind {
    Use = 0,
    Kill,
    Free
  };

  struct CallChainStep {
    // 中文注释：调用点所在函数（caller）名称。
    std::string CallerFuncName;
    // 中文注释：调用点指令文本（用于链条去重关键字段）。
    std::string CallsiteInstText;
    // 中文注释：被调函数（callee）名称。
    std::string CalleeFuncName;
    // 中文注释：调用点调试信息（展示用途，不参与链条去重）。
    std::string CallsiteDebugLoc;
    // 中文注释：链段来源标签（展示用途，不参与链条去重）。
    std::string StepTag;
  };

  struct EventRecord {
    struct OriginCellBinding {
      // 中文注释：事件中的堆来源节点ID。
      unsigned AllocOriginID = 0;
      // 中文注释：事件中的内存槽位Cell ID；0表示未知/缺失槽位。
      unsigned CellID = 0;
    };

    EventKind Kind = EventKind::Use;
    unsigned NodeID = 0;
    // 中文注释：事件核心数据，保存(alloc-origin, cell)一一绑定关系。
    llvm::SmallVector<OriginCellBinding, 8> OriginCellBindings;
    // 中文注释：兼容字段，来源于OriginCellBindings汇总，便于旧打印/统计逻辑复用。
    llvm::SmallVector<unsigned, 2> AllocOriginIDs;
    // 中文注释：兼容字段，来源于OriginCellBindings汇总，便于旧打印/统计逻辑复用。
    llvm::SmallVector<unsigned, 4> CellIDs;
    // 中文注释：事件节点对应指令文本。
    std::string InstText;
    // 中文注释：事件指令所在函数名。
    std::string InstFuncName;
    // 中文注释：事件指令调试信息。
    std::string InstDebugLoc;
    // 中文注释：落脚到该事件的调用链（文本化）。
    // 中文注释：注意该字段会随事件复制保存；当事件量很大时可能带来内存压力，
    // 中文注释：后续若需要可改为“调用链池化 + 链ID映射”以降低重复文本占用。
    llvm::SmallVector<CallChainStep, 8> Chain;
  };

  llvm::DPP::DPPMap PrioritizedPtrMap;
  DenseSet<unsigned> TaintedSVFObjNodes;
  // 中文注释：记录值流阶段识别出的 use/kill/free 事件节点（仅保存 SVFG NodeID）。
  DenseSet<unsigned> UseNodeIDs;
  DenseSet<unsigned> KillNodeIDs;
  DenseSet<unsigned> FreeNodeIDs;
  // 中文注释：事件节点 -> 事件明细列表（包含文本调用链、alloc源ID列表与Cell ID列表）。
  DenseMap<unsigned, llvm::SmallVector<EventRecord, 2>> EventRecordsByNode;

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
