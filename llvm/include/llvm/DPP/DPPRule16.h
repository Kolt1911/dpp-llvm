//
// Created by salman on 3/8/21.
//

#ifndef DPP_DPPRULE16_H
#define DPP_DPPRULE16_H

#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/DPPRule.h"

#include "set"
#include <cstdint>
#include <string>
#include <vector>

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

/// 规则16整数污点使用点类型
enum class IntUseKind16 {
    AllocSize,
    AccessOffset,
    LengthArg
};

/// 规则16约束强度分级
enum class ConstraintStrength16 {
    Strong,
    Medium,
    Weak,
    None
};

/// 规则16：整数污点源等级（第一阶段只做分级与展示，不改风险计算）
enum class IntSourceTier16 {
    Unknown,
    Secondary,
    Primary,
    PromotedSecondary
};

/// 规则16：次级源升级原因（位掩码，可组合）
enum class PromoteReason16 : uint32_t {
    None = 0,
    MissingNonNegativeGuard = 1u << 0,
    HasTruncOrNarrow = 1u << 1,
    HasMulOrShlNoUpperBound = 1u << 2,
    SignMix = 1u << 3
};

/// 规则16整数污点使用点记录
struct IntTaintUseInfo16 {
    IntUseKind16 Kind = IntUseKind16::LengthArg;
    const Instruction *Inst = nullptr;
    const Value *Operand = nullptr;
    unsigned ArgIndex = 0;
    unsigned SourceNodeID = 0;
    bool ExpectedUnsigned = false;
    bool IsMemorySizeLikeUse = false;
    IntSourceTier16 SourceTier = IntSourceTier16::Unknown;
    uint32_t PromoteReasonMask = static_cast<uint32_t>(PromoteReason16::None);
    bool IsPromotedSource = false;
    bool IsRecvLikeSource = false;
    bool IsLengthLikeSource = false;
    bool IsTextToIntSource = false;
    bool IsScanfLikeSource = false;
    bool HasNonNegativeGuard = false;
    std::string SourceFunctionName;
    std::string FunctionName;
    std::string DebugLoc;
};

/// 规则16：单条整数污点使用点的约束归纳结果
struct IntUseConstraintInfo16 {
    ConstraintStrength16 Level = ConstraintStrength16::None;
    bool HasCmpEvidence = false;
    bool HasUpperBoundCmp = false;
    bool HasControlBranch = false;
    bool HasDominatingBranch = false;
    bool HasInterprocEvidence = false;
    unsigned EvidenceCount = 0;
    /// 中文注释：约束原子过滤统计，便于核对噪声过滤与去重效果。
    unsigned RawAtomCount = 0;
    unsigned NormalizedAtomCount = 0;
    unsigned DroppedNoiseAtomCount = 0;
    unsigned DroppedDuplicateAtomCount = 0;
};

/// 规则16：约束证据条目（供调试与后续分级调优）
struct IntConstraintEvidence16 {
    IntUseKind16 UseKind = IntUseKind16::LengthArg;
    unsigned UseIndex = 0;
    unsigned CmpNodeID = 0;
    const Instruction *UseInst = nullptr;
    const Instruction *CmpInst = nullptr;
    const Instruction *BranchInst = nullptr;
    bool IsUpperBound = false;
    bool DominatesUse = false;
    bool IsCrossFunction = false;
    bool HasCallGraphPath = false;
    unsigned Distance = 0;
    std::string FunctionName;
    std::string UseFunctionName;
    std::string DebugLoc;
};

/// 规则16：离散区间片段（用于incoming区间与并集区间表达）
struct IntInterval16 {
    bool HasLower = false;
    bool LowerStrict = false;
    bool LowerConstKnown = false;
    int64_t LowerConst = 0;
    bool HasUpper = false;
    bool UpperStrict = false;
    bool UpperConstKnown = false;
    int64_t UpperConst = 0;
    bool IsBottom = false;
};

/// 规则16：基于约束原子合成的区间摘要
struct IntRangeSummary16 {
    bool HasLowerBound = false;
    bool HasUpperBound = false;
    bool LowerBoundFromConst = false;
    bool UpperBoundFromConst = false;
    bool LowerBoundNonNegative = false;
    bool HasStableBoundPair = false;
    bool HasOnlyWeakBounds = false;
    bool HasTaintedOtherOperand = false;
    bool HasPhiIncomingWithoutConstraint = false;
    /// 中文注释：phi incoming 为“非常量且确认污点”的定义，按保守策略处理。
    bool HasTaintedNonConstIncoming = false;
    /// 中文注释：phi incoming 为“非常量但污点性未知”的定义，按保守策略处理。
    bool HasUnknownNonConstIncoming = false;
    /// 中文注释：incoming逐一求交得到的区间列表（每个incoming一个区间片段）。
    std::vector<IntInterval16> IncomingIntervals;
    /// 中文注释：把incoming区间做并集后的区间片段列表（可不连续）。
    std::vector<IntInterval16> UnionIntervals;
    /// 中文注释：并集区间的包络下界（便于快速分级）。
    bool EnvelopeHasLower = false;
    bool EnvelopeLowerStrict = false;
    bool EnvelopeLowerConstKnown = false;
    int64_t EnvelopeLowerConst = 0;
    /// 中文注释：并集区间的包络上界（便于快速分级）。
    bool EnvelopeHasUpper = false;
    bool EnvelopeUpperStrict = false;
    bool EnvelopeUpperConstKnown = false;
    int64_t EnvelopeUpperConst = 0;
    /// 中文注释：并集是否不连续（例如(0,10]∪[20,20]）。
    bool HasDisjointIntervals = false;
    /// 中文注释：无法建区间的incoming数量（用于保守策略）。
    unsigned UnknownIncomingCount = 0;
    unsigned DominatingBoundCount = 0;
    unsigned AtomCount = 0;
    unsigned PhiIncomingCount = 0;
    /// 中文注释：触发保守策略的incoming数量（按phi+incoming去重后计数）。
    unsigned ConservativeIncomingCount = 0;
};

/// 规则16：整数溢出语义特征摘要
struct IntOverflowSemantic16 {
    bool HasTrunc = false;
    bool HasNarrowingCast = false;
    bool HasSignMix = false;
    bool HasSignedToUnsignedSinkMix = false;
    bool HasMul = false;
    bool HasShl = false;
    bool HasSub = false;
    bool HasAdd = false;
    unsigned SemanticNodeCount = 0;
};

/// 规则16：单条use的综合风险摘要
struct IntRiskSummary16 {
    ConstraintStrength16 FinalLevel = ConstraintStrength16::None;
    bool HasRangeRisk = false;
    bool HasSemanticRisk = false;
    unsigned AtomCount = 0;
    unsigned PhiIncomingCount = 0;
    std::string Reason;
};

/// 规则16：当前污点值流上的定义节点事实（定义驱动分析入口）
struct DefNodeFact16 {
    IntUseKind16 UseKind = IntUseKind16::LengthArg;
    unsigned UseIndex = 0;
    unsigned DefNodeID = 0;
    const Instruction *DefInst = nullptr;
    bool IsStoreDef = false;
    bool IsParamTransfer = false;
    std::string FunctionName;
    std::string DebugLoc;
};

/// 规则16：定义节点与其直接后继mssaphi/tphi的关联
struct DefPhiLink16 {
    IntUseKind16 UseKind = IntUseKind16::LengthArg;
    unsigned UseIndex = 0;
    unsigned CurrentDefNodeID = 0;
    unsigned PhiNodeID = 0;
    bool HasCurrentIncoming = false;
    unsigned CurrentIncomingIndex = 0;
    std::vector<unsigned> IncomingDefNodeIDs;
    std::string FunctionName;
};

/// 规则16：定义驱动约束原子（由Def->Phi分支重定义关系推导）
struct DefConstraintAtom16 {
    IntUseKind16 UseKind = IntUseKind16::LengthArg;
    unsigned UseIndex = 0;
    unsigned CurrentDefNodeID = 0;
    unsigned PhiNodeID = 0;
    unsigned TargetIncomingDefNodeID = 0;
    unsigned CmpNodeID = 0;
    const Instruction *CmpInst = nullptr;
    const Instruction *BranchInst = nullptr;
    bool CurrentOnLHS = false;
    bool CurrentOnRHS = false;
    bool IsSignedCmp = false;
    bool IsUnsignedCmp = false;
    bool IsUpperBound = false;
    bool IsLowerBound = false;
    bool OtherIsConstant = false;
    bool OtherHasConstInt = false;
    int64_t OtherConstSigned = 0;
    bool OtherIsTainted = false;
    bool TargetIncomingConstStore = false;
    /// 中文注释：目标incoming是非常量且确认污点值。
    bool TargetIncomingTaintedNonConst = false;
    /// 中文注释：目标incoming是非常量但污点性无法确认，按保守处理。
    bool TargetIncomingUnknownNonConst = false;
    bool TargetIncomingParamTransfer = false;
    bool PolarityKnown = false;
    bool TrueEdgeToTarget = false;
    bool DominatesUse = false;
    std::string FunctionName;
    std::string UseFunctionName;
    std::string DebugLoc;
};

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
  /// 基于SVFG传播得到的整数污点节点
  DenseSet<unsigned> TaintedIntSVFNodes;
  /// 基于SVFG传播得到的整数污点值
  DenseSet<const Value*> TaintedIntValues;
  /// 基于SVFG传播命中的比较节点
  DenseSet<unsigned> TaintedCmpSVFNodes;
  /// 三类整数污点使用点记录
  std::vector<IntTaintUseInfo16> AllocSizeUses;
  std::vector<IntTaintUseInfo16> AccessOffsetUses;
  std::vector<IntTaintUseInfo16> LengthUses;
  /// 三类使用点的约束强度分级结果
  std::vector<IntUseConstraintInfo16> AllocSizeUseConstraints;
  std::vector<IntUseConstraintInfo16> AccessOffsetUseConstraints;
  std::vector<IntUseConstraintInfo16> LengthUseConstraints;
  /// 扁平化约束证据列表
  std::vector<IntConstraintEvidence16> ConstraintEvidences;
  /// 新增：三类use的区间摘要
  std::vector<IntRangeSummary16> AllocSizeRangeSummaries;
  std::vector<IntRangeSummary16> AccessOffsetRangeSummaries;
  std::vector<IntRangeSummary16> LengthRangeSummaries;
  /// 新增：三类use的溢出语义特征摘要
  std::vector<IntOverflowSemantic16> AllocSizeSemanticSummaries;
  std::vector<IntOverflowSemantic16> AccessOffsetSemanticSummaries;
  std::vector<IntOverflowSemantic16> LengthSemanticSummaries;
  /// 新增：三类use的综合风险摘要
  std::vector<IntRiskSummary16> AllocSizeRiskSummaries;
  std::vector<IntRiskSummary16> AccessOffsetRiskSummaries;
  std::vector<IntRiskSummary16> LengthRiskSummaries;
  /// 新增：定义驱动分析中抽取的“定义节点事实”
  std::vector<DefNodeFact16> DefNodeFacts;
  /// 新增：定义节点与直接后继mssaphi/tphi的关联
  std::vector<DefPhiLink16> DefPhiLinks;
  /// 新增：定义驱动约束原子（Def->Phi->Cmp/Branch）
  std::vector<DefConstraintAtom16> DefConstraintAtoms;

  bool isValueTainted(const Value *V) const {
    return V && TaintedValues.count(V);
  }

  bool isIntValueTainted(const Value *V) const {
    return V && TaintedIntValues.count(V);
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
