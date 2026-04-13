//
// Created by salman on 3/8/21.
//
#include <queue>
#include "set"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

#include "llvm/DPP/SVFInitPass.h"
#include "llvm/DPP/DPPRule16.h"
#include "llvm/IR/Dominators.h"

#include "Graphs/SVFG.h"
#include "SVF-FE/LLVMUtil.h"
#include "SVF-FE/PAGBuilder.h"
#include "WPA/Andersen.h"

//DenseMap<const Value *, int32_t> Rule1Global(PAG *pag, PTACallGraph* callgraph, SVFG *svfg);

using namespace llvm;
using namespace llvm::DPP;
using namespace std;
using namespace SVF;

#define DEBUG_TYPE "DPPRule16"

AnalysisKey DPPRule16G::Key;
[[maybe_unused]] const char DPPRule16G::RuleName[] = "DPPRule16G";

/// Rule1 返回策略
/// 通过环境变量 DPP_RULE1_RETURN_MODE 控制：
///   - "auto" (默认): 无污点时返回全部对象
///   - "all" : 始终返回全部对象
///   - "taint" : 仅返回污点对象
enum class Rule1ReturnMode { Auto, All, Taint };

static Rule1ReturnMode getRule1ReturnMode() {
    static int Cached = -1;
    if (Cached != -1)
        return static_cast<Rule1ReturnMode>(Cached);

    const char *Env = std::getenv("DPP_RULE1_RETURN_MODE");
    if (!Env || *Env == '\0') {
        Cached = static_cast<int>(Rule1ReturnMode::Auto);
        return static_cast<Rule1ReturnMode>(Cached);
    }

    if (std::strcmp(Env, "all") == 0) {
        Cached = static_cast<int>(Rule1ReturnMode::All);
    } else if (std::strcmp(Env, "taint") == 0) {
        Cached = static_cast<int>(Rule1ReturnMode::Taint);
    } else {
        Cached = static_cast<int>(Rule1ReturnMode::Auto);
    }
    return static_cast<Rule1ReturnMode>(Cached);
}

/// 判断是否为整数类型（含向量整型）
static bool isIntLikeType(const Type *Ty) {
    return Ty && Ty->isIntOrIntVectorTy();
}

/// 去掉常见的整数无损cast，便于在污点集合中做归一化匹配
static const Value *stripNoopIntCasts(const Value *V) {
    const Value *Cur = V;
    while (Cur) {
        if (const auto *CI = dyn_cast<CastInst>(Cur)) {
            Cur = CI->getOperand(0);
            continue;
        }
        if (const auto *CE = dyn_cast<ConstantExpr>(Cur)) {
            if (CE->isCast()) {
                Cur = CE->getOperand(0);
                continue;
            }
        }
        break;
    }
    return Cur;
}

/// 从SVFG节点中提取关联的IR Value（若存在）
static const Value *getNodeValue(const VFGNode *Node) {
    if (!Node)
        return nullptr;

    if (const auto *Stmt = SVFUtil::dyn_cast<StmtVFGNode>(Node))
        return Stmt->getInst();

    if (const auto *Addr = SVFUtil::dyn_cast<AddrVFGNode>(Node))
        return Addr->getInst();

    // 中文注释：补充Cmp/Binary/Unary节点到IR Value的映射，避免约束阶段无法还原比较/算术指令。
    if (const auto *Cmp = SVFUtil::dyn_cast<CmpVFGNode>(Node)) {
        if (Cmp->getRes() && Cmp->getRes()->hasValue())
            return Cmp->getRes()->getValue();
    }
    if (const auto *Bin = SVFUtil::dyn_cast<BinaryOPVFGNode>(Node)) {
        if (Bin->getRes() && Bin->getRes()->hasValue())
            return Bin->getRes()->getValue();
    }
    if (const auto *Un = SVFUtil::dyn_cast<UnaryOPVFGNode>(Node)) {
        if (Un->getRes() && Un->getRes()->hasValue())
            return Un->getRes()->getValue();
    }

    // 中文注释：不同参数节点在SVF里接口不同，需分别读取其关联PAGNode上的Value。
    if (const auto *AP = SVFUtil::dyn_cast<ActualParmVFGNode>(Node)) {
        if (AP->getParam() && AP->getParam()->hasValue())
            return AP->getParam()->getValue();
    }
    if (const auto *FP = SVFUtil::dyn_cast<FormalParmVFGNode>(Node)) {
        if (FP->getParam() && FP->getParam()->hasValue())
            return FP->getParam()->getValue();
    }
    if (const auto *AR = SVFUtil::dyn_cast<ActualRetVFGNode>(Node)) {
        if (AR->getRev() && AR->getRev()->hasValue())
            return AR->getRev()->getValue();
    }
    if (const auto *FR = SVFUtil::dyn_cast<FormalRetVFGNode>(Node)) {
        if (FR->getRet() && FR->getRet()->hasValue())
            return FR->getRet()->getValue();
    }
    return nullptr;
}

/// 判断SVFG节点是否属于“整数污点传播候选节点”
static bool isIntCandidateNode(const VFGNode *Node) {
    if (!Node)
        return false;

    switch (Node->getNodeKind()) {
        case VFGNode::VFGNodeK::Cmp:
        case VFGNode::VFGNodeK::BinaryOp:
        case VFGNode::VFGNodeK::UnaryOp:
        case VFGNode::VFGNodeK::TPhi:
        case VFGNode::VFGNodeK::TIntraPhi:
        case VFGNode::VFGNodeK::TInterPhi:
        // 中文注释：补充MSSA phi类型，避免store->mssaphi链路在候选识别阶段被忽略。
        case VFGNode::VFGNodeK::MPhi:
        case VFGNode::VFGNodeK::MIntraPhi:
        case VFGNode::VFGNodeK::MInterPhi:
        case VFGNode::VFGNodeK::AParm:
        case VFGNode::VFGNodeK::FParm:
        case VFGNode::VFGNodeK::ARet:
        case VFGNode::VFGNodeK::FRet:
        case VFGNode::VFGNodeK::APIN:
        case VFGNode::VFGNodeK::APOUT:
        case VFGNode::VFGNodeK::FPIN:
        case VFGNode::VFGNodeK::FPOUT:
            return true;
        default:
            break;
    }

    const Value *NV = getNodeValue(Node);
    if (!NV)
        return false;

    if (const auto *I = dyn_cast<Instruction>(NV)) {
        if (isa<ICmpInst>(I))
            return true;
    }
    return isIntLikeType(NV->getType());
}

/// 从Instruction提取调试位置信息，便于结果输出定位
static std::string getDebugLocStr(const Instruction *I) {
    if (!I)
        return "";
    DebugLoc DL = I->getDebugLoc();
    if (!DL)
        return "";
    std::string S = DL->getFilename().str();
    S += ":" + std::to_string(DL.getLine());
    if (DL.getCol())
        S += ":" + std::to_string(DL.getCol());
    return S;
}

/// 是否为长度函数（当输入指针被污点污染时，返回值可视为整数污点）
static bool isLengthFuncName(StringRef Name) {
    return Name == "strlen" || Name == "strnlen" ||
           Name == "wcslen" || Name == "wcsnlen";
}

/// 判断是否为“文本转整数”函数（第一优先级整数污点源）
static bool isTextToIntFuncName(StringRef Name) {
    return Name == "atoi" || Name == "atol" || Name == "atoll" ||
           Name == "strtol" || Name == "strtoll" || Name == "strtoimax" ||
           Name == "strtoul" || Name == "strtoull" || Name == "strtoumax";
}

/// 判断是否为“读取字节数”类返回函数（次级整数污点源）
static bool isRecvLikeFuncName(StringRef Name) {
    return Name == "recv" || Name == "recvfrom" || Name == "recvmsg" ||
           Name == "read" || Name == "fread";
}

/// 判断是否为scanf家族（当前只处理可直接拿到输出实参的变体）
static bool isScanfFamilyFuncName(StringRef Name) {
    return Name == "scanf" || Name == "__isoc99_scanf" ||
           Name == "fscanf" || Name == "__isoc99_fscanf" ||
           Name == "sscanf" || Name == "__isoc99_sscanf";
}

/// 获取scanf家族中“输出参数”起始下标（用于定位%d等写入目标）
static bool getScanfOutputArgStart(StringRef Name, unsigned &OutStart) {
    if (Name == "scanf" || Name == "__isoc99_scanf") {
        OutStart = 1; // scanf(fmt, &out, ...)
        return true;
    }
    if (Name == "fscanf" || Name == "__isoc99_fscanf" ||
        Name == "sscanf" || Name == "__isoc99_sscanf") {
        OutStart = 2; // fscanf/sscanf(stream_or_buf, fmt, &out, ...)
        return true;
    }
    return false;
}

/// 判断一个指针实参是否“看起来是整数输出目标”
static bool isIntLikeOutputPointer(const Value *PtrV) {
    if (!PtrV)
        return false;
    const Type *PtrTy = PtrV->getType();
    if (!PtrTy || !PtrTy->isPointerTy())
        return false;

    // 中文注释：在当前工程的typed-pointer语义下，用元素类型快速筛选%d/%u等整数输出目标。
    const auto *PT = dyn_cast<PointerType>(PtrTy);
    if (!PT)
        return false;
    const Type *ElemTy = PT->getPointerElementType();
    return isIntLikeType(ElemTy);
}

/// 判断调用是否属于分配函数，并返回size参数下标
static bool getAllocSizeArgIndices(const CallBase *CB,
                                   SmallVectorImpl<unsigned> &Out) {
    if (!CB || !CB->getCalledFunction())
        return false;
    StringRef Name = CB->getCalledFunction()->getName();

    if (Name == "malloc" || Name == "_Znwm" || Name == "_Znam" ||
        Name == "_Znwj" || Name == "_Znaj") {
        if (CB->arg_size() > 0)
            Out.push_back(0);
        return !Out.empty();
    }
    if (Name == "realloc") {
        if (CB->arg_size() > 1)
            Out.push_back(1);
        return !Out.empty();
    }
    if (Name == "calloc") {
        if (CB->arg_size() > 0)
            Out.push_back(0);
        if (CB->arg_size() > 1)
            Out.push_back(1);
        return !Out.empty();
    }
    return false;
}

/// 判断调用是否包含“长度参数”，并返回对应参数下标
static bool getLengthArgIndices(const CallBase *CB,
                                SmallVectorImpl<unsigned> &Out) {
    if (!CB || !CB->getCalledFunction())
        return false;
    StringRef Name = CB->getCalledFunction()->getName();

    if (Name == "memcpy" || Name == "memmove" || Name == "memcmp" ||
        Name == "memset" || Name == "strncpy" || Name == "strncat" ||
        Name == "strncmp") {
        if (CB->arg_size() > 2)
            Out.push_back(2);
        return !Out.empty();
    }
    if (Name == "snprintf" || Name == "vsnprintf") {
        if (CB->arg_size() > 1)
            Out.push_back(1);
        return !Out.empty();
    }
    if (Name == "read" || Name == "recv" || Name == "recvfrom") {
        if (CB->arg_size() > 2)
            Out.push_back(2);
        return !Out.empty();
    }
    if (Name == "fread") {
        if (CB->arg_size() > 1)
            Out.push_back(1);
        if (CB->arg_size() > 2)
            Out.push_back(2);
        return !Out.empty();
    }
    return false;
}

/// 判断调用中哪些参数位应按“无符号长度/大小”语义解释
static bool getUnsignedSemanticArgIndices(const CallBase *CB,
                                          SmallVectorImpl<unsigned> &Out) {
    if (!CB || !CB->getCalledFunction())
        return false;
    StringRef Name = CB->getCalledFunction()->getName();

    // 中文注释：内存分配族size参数本质对应size_t。
    if (Name == "malloc" || Name == "_Znwm" || Name == "_Znam" ||
        Name == "_Znwj" || Name == "_Znaj") {
        if (CB->arg_size() > 0)
            Out.push_back(0);
        return !Out.empty();
    }
    if (Name == "realloc") {
        if (CB->arg_size() > 1)
            Out.push_back(1);
        return !Out.empty();
    }
    if (Name == "calloc") {
        if (CB->arg_size() > 0)
            Out.push_back(0);
        if (CB->arg_size() > 1)
            Out.push_back(1);
        return !Out.empty();
    }

    // 中文注释：长度/边界参数语义按size_t处理。
    if (Name == "memcpy" || Name == "memmove" || Name == "memcmp" ||
        Name == "memset" || Name == "strncpy" || Name == "strncat" ||
        Name == "strncmp") {
        if (CB->arg_size() > 2)
            Out.push_back(2);
        return !Out.empty();
    }
    if (Name == "snprintf" || Name == "vsnprintf") {
        if (CB->arg_size() > 1)
            Out.push_back(1);
        return !Out.empty();
    }
    if (Name == "read" || Name == "recv" || Name == "recvfrom") {
        if (CB->arg_size() > 2)
            Out.push_back(2);
        return !Out.empty();
    }
    if (Name == "fread") {
        if (CB->arg_size() > 1)
            Out.push_back(1);
        if (CB->arg_size() > 2)
            Out.push_back(2);
        return !Out.empty();
    }

    return false;
}

/// 判断参数下标是否在列表中
static bool containsArgIndex(const SmallVectorImpl<unsigned> &Indices, unsigned ArgIdx) {
    for (unsigned I : Indices) {
        if (I == ArgIdx)
            return true;
    }
    return false;
}

/// 判断“指针值”是否已在指针污点集合中（用于strlen等函数的返回值建种子）
static bool isPointerValueTaintedBySVFG(const Value *V, SVFG *svfg,
                                        const DPPRule16G::SVFNodeSet &PtrTaint) {
    if (!V || !V->getType()->isPointerTy())
        return false;
    if (!svfg || !svfg->getPAG())
        return false;

    PAG *Pag = svfg->getPAG();
    if (!Pag->hasValueNode(V))
        return false;
    NodeID Nid = Pag->getValueNode(V);
    if (Nid == Pag->getBlkPtr() || Nid == Pag->getNullPtr())
        return false;

    PAGNode *PN = Pag->getPAGNode(Nid);
    if (!PN)
        return false;
    const VFGNode *Def = svfg->getDefSVFGNode(PN);
    return Def && PtrTaint.find(Def->getId()) != PtrTaint.end();
}

/// 判断一个整数值是否已在整数污点集合中（包含简单cast归一化）
static bool isIntValueTainted(const Value *V,
                              const DenseSet<const Value *> &TaintedIntValues) {
    if (!V)
        return false;
    if (TaintedIntValues.find(V) != TaintedIntValues.end())
        return true;
    const Value *Base = stripNoopIntCasts(V);
    return Base && TaintedIntValues.find(Base) != TaintedIntValues.end();
}

/// 安全获取Value定义节点，避免直接调用时触发空节点问题
static const VFGNode *getVFGNodeFromValueSafe(SVFG *svfg, const Value *V) {
    if (!svfg || !svfg->getPAG() || !V)
        return nullptr;
    PAG *Pag = svfg->getPAG();
    if (!Pag->hasValueNode(V))
        return nullptr;
    NodeID Nid = Pag->getValueNode(V);
    if (Nid == Pag->getBlkPtr() || Nid == Pag->getNullPtr())
        return nullptr;
    PAGNode *PN = Pag->getPAGNode(Nid);
    if (!PN)
        return nullptr;
    return svfg->getDefSVFGNode(PN);
}

/// 生成“节点+定义上下文”组合键，避免同一上下文重复入队
static uint64_t makeNodeDefKey(unsigned NodeID, unsigned DefNodeID) {
    return (static_cast<uint64_t>(NodeID) << 32) |
           static_cast<uint64_t>(DefNodeID);
}

/// 往vector里追加唯一ID
static void appendUniqueID(SmallVectorImpl<unsigned> &Vec, unsigned ID) {
    for (unsigned X : Vec) {
        if (X == ID)
            return;
    }
    Vec.push_back(ID);
}

/// 在未访问前把“节点+定义上下文”放入工作队列
static void tryPushVFGNode(
    const VFGNode *Node, unsigned DefNodeID,
    DenseSet<uint64_t> &VisitedNodeDefPairs,
    std::queue<std::pair<const VFGNode *, unsigned>> &WorkList) {
    if (!Node)
        return;
    const uint64_t Key = makeNodeDefKey(Node->getId(), DefNodeID);
    if (!VisitedNodeDefPairs.insert(Key).second)
        return;
    WorkList.push({Node, DefNodeID});
}

/// 跨函数桥接1：AParm -> callee formal arg
static void enqueueInterprocFromActualParm(
    SVFG *svfg, const ActualParmVFGNode *AP,
    unsigned DefNodeID, DenseSet<uint64_t> &VisitedNodeDefPairs,
    std::queue<std::pair<const VFGNode *, unsigned>> &WorkList) {
    if (!svfg || !svfg->getCallGraph() || !AP || !AP->getParam() ||
        !AP->getParam()->hasValue())
        return;

    const Value *APVal = AP->getParam()->getValue();
    const auto *CB = SVFUtil::dyn_cast<CallBase>(AP->getCallSite()->getCallSite());
    if (!CB)
        return;

    llvm::SmallVector<unsigned, 4> ArgIdxList;
    for (unsigned I = 0; I < CB->arg_size(); ++I) {
        if (CB->getArgOperand(I) == APVal)
            ArgIdxList.push_back(I);
    }
    if (ArgIdxList.empty())
        return;

    auto EnqueueCalleeArgs = [&](const SVFFunction *Callee) {
        if (!Callee || Callee->isDeclaration() || Callee->isIntrinsic())
            return;
        Function *LF = Callee->getLLVMFun();
        if (!LF)
            return;
        for (unsigned ArgIdx : ArgIdxList) {
            if (ArgIdx >= LF->arg_size())
                continue;
            const Argument *CalleeArg = LF->getArg(ArgIdx);
            if (!CalleeArg || !isIntLikeType(CalleeArg->getType()))
                continue;
            const VFGNode *ArgNode = getVFGNodeFromValueSafe(svfg, CalleeArg);
            tryPushVFGNode(ArgNode, DefNodeID, VisitedNodeDefPairs, WorkList);
        }
    };

    if (AP->getCallSite()->isIndirectCall()) {
        if (!svfg->getPTA()->hasIndCSCallees(AP->getCallSite()))
            return;
        auto IndirectCallees = svfg->getPTA()->getIndCSCallees(AP->getCallSite());
        for (auto *SF : IndirectCallees)
            EnqueueCalleeArgs(SF);
    } else {
        PTACallGraph::FunctionSet DirectCallees;
        svfg->getCallGraph()->getCallees(AP->getCallSite(), DirectCallees);
        for (auto *SF : DirectCallees)
            EnqueueCalleeArgs(SF);
    }
}

/// 跨函数桥接2：FormalRet -> caller ARet（回传）
static void enqueueInterprocFromFormalRet(
    SVFG *svfg, const FormalRetVFGNode *FR,
    unsigned DefNodeID, DenseSet<uint64_t> &VisitedNodeDefPairs,
    std::queue<std::pair<const VFGNode *, unsigned>> &WorkList) {
    if (!svfg || !svfg->getCallGraph() || !FR || !FR->getFun())
        return;

    PTACallGraphEdge::CallInstSet CallSites;
    svfg->getCallGraph()->getAllCallSitesInvokingCallee(FR->getFun(), CallSites);
    for (const CallBlockNode *CS : CallSites) {
        if (!CS)
            continue;
        const RetBlockNode *RB = CS->getRetBlockNode();
        if (!RB || !RB->getActualRet())
            continue;
        const VFGNode *ARNode = svfg->getDefSVFGNode(RB->getActualRet());
        if (!ARNode)
            continue;
        const Value *ARVal = getNodeValue(ARNode);
        if (ARVal && !isIntLikeType(ARVal->getType()))
            continue;
        tryPushVFGNode(ARNode, DefNodeID, VisitedNodeDefPairs, WorkList);
    }
}

/// 判断store节点是否属于参数搬运（AParm/APIN/APOUT -> FParm/FPIN/FPOUT -> Store）
static bool isParamTransferStoreNode(const VFGNode *StoreNode) {
    if (!StoreNode)
        return false;
    if (!SVFUtil::isa<StoreVFGNode>(StoreNode))
        return false;
    for (auto It = StoreNode->InEdgeBegin(), Eit = StoreNode->InEdgeEnd(); It != Eit;
         ++It) {
        const VFGNode *Mid = (*It)->getSrcNode();
        if (!Mid)
            continue;
        auto MK = Mid->getNodeKind();
        if (MK != VFGNode::VFGNodeK::FParm && MK != VFGNode::VFGNodeK::FPIN &&
            MK != VFGNode::VFGNodeK::FPOUT)
            continue;
        for (auto It2 = Mid->InEdgeBegin(), Eit2 = Mid->InEdgeEnd(); It2 != Eit2;
             ++It2) {
            const VFGNode *Src = (*It2)->getSrcNode();
            if (!Src)
                continue;
            auto SK = Src->getNodeKind();
            if (SK == VFGNode::VFGNodeK::AParm || SK == VFGNode::VFGNodeK::APIN ||
                SK == VFGNode::VFGNodeK::APOUT) {
                return true;
            }
        }
    }
    return false;
}

/// 规则16本地整数源元数据（用于给use打源等级标签）
struct IntSourceMetaLocal16 {
    IntSourceTier16 Tier = IntSourceTier16::Unknown;
    bool IsRecvLike = false;
    bool IsLengthLike = false;
    bool IsTextToInt = false;
    bool IsScanfLike = false;
    std::string SourceFunctionName;
};

/// 源等级排序：Primary > Secondary > Unknown
static int sourceTierRank(IntSourceTier16 Tier) {
    switch (Tier) {
        case IntSourceTier16::Primary:
            return 2;
        case IntSourceTier16::Secondary:
            return 1;
        case IntSourceTier16::PromotedSecondary:
            return 1;
        case IntSourceTier16::Unknown:
            return 0;
    }
    return 0;
}

/// 合并源元数据（保留更高等级，同时合并标签位）
static IntSourceMetaLocal16 mergeSourceMeta(const IntSourceMetaLocal16 &OldMeta,
                                            const IntSourceMetaLocal16 &NewMeta) {
    IntSourceMetaLocal16 M = OldMeta;
    if (sourceTierRank(NewMeta.Tier) > sourceTierRank(M.Tier)) {
        M.Tier = NewMeta.Tier;
        if (!NewMeta.SourceFunctionName.empty())
            M.SourceFunctionName = NewMeta.SourceFunctionName;
    } else if (M.SourceFunctionName.empty() && !NewMeta.SourceFunctionName.empty()) {
        M.SourceFunctionName = NewMeta.SourceFunctionName;
    }
    M.IsRecvLike = M.IsRecvLike || NewMeta.IsRecvLike;
    M.IsLengthLike = M.IsLengthLike || NewMeta.IsLengthLike;
    M.IsTextToInt = M.IsTextToInt || NewMeta.IsTextToInt;
    M.IsScanfLike = M.IsScanfLike || NewMeta.IsScanfLike;
    return M;
}

/// 基于SVFG进行整数污点传播（阶段B：支持跨函数桥接）
static void updateIntTaintListBySVFG(
    SVFG *svfg, const VFGNode *Seed,
    DenseSet<unsigned> &TaintedIntSVFNodes,
    DenseSet<unsigned> &TaintedCmpSVFNodes,
    DenseSet<const Value *> &TaintedIntValues,
    DenseMap<const Value *, unsigned> &TaintedIntSourceNodeID,
    DenseMap<const Value *, IntSourceMetaLocal16> &TaintedIntSourceMeta,
    const IntSourceMetaLocal16 &SeedMeta,
    DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> &NodeToDefNodeIDs,
    DenseMap<const Value *, llvm::SmallVector<unsigned, 4>> &ValueToDefNodeIDs,
    DenseMap<unsigned, bool> &DefNodeIsParamTransfer,
    DenseSet<uint64_t> &VisitedNodeDefPairs) {
    if (!svfg || !Seed)
        return;

    std::queue<std::pair<const VFGNode *, unsigned>> WorkList;
    tryPushVFGNode(Seed, 0, VisitedNodeDefPairs, WorkList);

    while (!WorkList.empty()) {
        const VFGNode *Cur = WorkList.front().first;
        unsigned CurDefNodeID = WorkList.front().second;
        WorkList.pop();
        if (!Cur)
            continue;

        TaintedIntSVFNodes.insert(Cur->getId());

        if (CurDefNodeID != 0) {
            appendUniqueID(NodeToDefNodeIDs[Cur->getId()], CurDefNodeID);
        }

        const Value *NodeVal = getNodeValue(Cur);
        if (NodeVal) {
            const Value *Base = stripNoopIntCasts(NodeVal);
            if (isIntLikeType(NodeVal->getType())) {
                TaintedIntValues.insert(NodeVal);
                TaintedIntSourceNodeID.try_emplace(NodeVal, Cur->getId());
                if (CurDefNodeID != 0) {
                    appendUniqueID(ValueToDefNodeIDs[NodeVal], CurDefNodeID);
                }
                auto ItM = TaintedIntSourceMeta.find(NodeVal);
                if (ItM == TaintedIntSourceMeta.end()) {
                    TaintedIntSourceMeta.try_emplace(NodeVal, SeedMeta);
                } else {
                    ItM->second = mergeSourceMeta(ItM->second, SeedMeta);
                }
            }
            if (Base && isIntLikeType(Base->getType())) {
                TaintedIntValues.insert(Base);
                TaintedIntSourceNodeID.try_emplace(Base, Cur->getId());
                if (CurDefNodeID != 0) {
                    appendUniqueID(ValueToDefNodeIDs[Base], CurDefNodeID);
                }
                auto ItM = TaintedIntSourceMeta.find(Base);
                if (ItM == TaintedIntSourceMeta.end()) {
                    TaintedIntSourceMeta.try_emplace(Base, SeedMeta);
                } else {
                    ItM->second = mergeSourceMeta(ItM->second, SeedMeta);
                }
            }

            if (const auto *I = dyn_cast<Instruction>(NodeVal)) {
                if (isa<ICmpInst>(I))
                    TaintedCmpSVFNodes.insert(Cur->getId());
            }
        }

        if (Cur->getNodeKind() == VFGNode::VFGNodeK::Cmp)
            TaintedCmpSVFNodes.insert(Cur->getId());

        // 中文注释：定义驱动主线：遇到store时，后续值流上下文切换到“当前store定义节点”。
        if (SVFUtil::isa<StoreVFGNode>(Cur)) {
            CurDefNodeID = Cur->getId();
            appendUniqueID(NodeToDefNodeIDs[Cur->getId()], CurDefNodeID);
            DefNodeIsParamTransfer.try_emplace(CurDefNodeID,
                                               isParamTransferStoreNode(Cur));
        }

        for (auto It = Cur->OutEdgeBegin(), Eit = Cur->OutEdgeEnd(); It != Eit; ++It) {
            const VFGNode *Dst = (*It)->getDstNode();
            if (!Dst)
                continue;
            // 中文注释：这里不再按int候选节点硬过滤，避免store/phi链路断开。
            tryPushVFGNode(Dst, CurDefNodeID, VisitedNodeDefPairs, WorkList);
        }

        // 中文注释：补充跨函数桥接，避免仅依赖普通边遍历导致参数/返回传递漏检。
        if (const auto *AP = SVFUtil::dyn_cast<ActualParmVFGNode>(Cur)) {
            enqueueInterprocFromActualParm(svfg, AP, CurDefNodeID, VisitedNodeDefPairs,
                                           WorkList);
        }
        if (const auto *FR = SVFUtil::dyn_cast<FormalRetVFGNode>(Cur)) {
            enqueueInterprocFromFormalRet(svfg, FR, CurDefNodeID, VisitedNodeDefPairs,
                                          WorkList);
        }
    }
}

/// 构造整数污点使用点记录
static IntTaintUseInfo16 buildIntUseInfo(
    IntUseKind16 Kind, const Instruction *Inst, const Value *Operand,
    unsigned ArgIndex, const DenseMap<const Value *, unsigned> &SrcIDMap,
    const DenseMap<const Value *, IntSourceMetaLocal16> &SrcMetaMap,
    bool ExpectedUnsigned, bool IsMemorySizeLikeUse) {
    IntTaintUseInfo16 Info;
    Info.Kind = Kind;
    Info.Inst = Inst;
    Info.Operand = Operand;
    Info.ArgIndex = ArgIndex;
    Info.ExpectedUnsigned = ExpectedUnsigned;
    Info.IsMemorySizeLikeUse = IsMemorySizeLikeUse;
    const Value *Base = stripNoopIntCasts(Operand);
    auto It = SrcIDMap.find(Operand);
    if (It != SrcIDMap.end()) {
        Info.SourceNodeID = It->second;
    } else if (Base) {
        auto It2 = SrcIDMap.find(Base);
        if (It2 != SrcIDMap.end())
            Info.SourceNodeID = It2->second;
    }

    const IntSourceMetaLocal16 *Meta = nullptr;
    auto ItM = SrcMetaMap.find(Operand);
    if (ItM != SrcMetaMap.end()) {
        Meta = &ItM->second;
    } else if (Base) {
        auto ItM2 = SrcMetaMap.find(Base);
        if (ItM2 != SrcMetaMap.end())
            Meta = &ItM2->second;
    }
    if (Meta) {
        Info.SourceTier = Meta->Tier;
        Info.IsRecvLikeSource = Meta->IsRecvLike;
        Info.IsLengthLikeSource = Meta->IsLengthLike;
        Info.IsTextToIntSource = Meta->IsTextToInt;
        Info.IsScanfLikeSource = Meta->IsScanfLike;
        Info.SourceFunctionName = Meta->SourceFunctionName;
    }

    if (Inst && Inst->getFunction())
        Info.FunctionName = Inst->getFunction()->getName().str();
    Info.DebugLoc = getDebugLocStr(Inst);
    return Info;
}

/// 强度枚举转字符串，便于打印
static StringRef constraintStrengthToString(ConstraintStrength16 S) {
    switch (S) {
        case ConstraintStrength16::Strong:
            return "Strong";
        case ConstraintStrength16::Medium:
            return "Medium";
        case ConstraintStrength16::Weak:
            return "Weak";
        case ConstraintStrength16::None:
            return "None";
    }
    return "None";
}

/// 整数污点源等级转字符串
static StringRef intSourceTierToString(IntSourceTier16 T) {
    switch (T) {
        case IntSourceTier16::Unknown:
            return "Unknown";
        case IntSourceTier16::Secondary:
            return "Secondary";
        case IntSourceTier16::Primary:
            return "Primary";
        case IntSourceTier16::PromotedSecondary:
            return "PromotedSecondary";
    }
    return "Unknown";
}

/// 升级原因掩码转字符串
static std::string promoteReasonMaskToString(uint32_t Mask) {
    if (Mask == static_cast<uint32_t>(PromoteReason16::None))
        return "None";
    std::string S;
    auto Append = [&](const char *Name) {
        if (!S.empty())
            S += "|";
        S += Name;
    };
    if (Mask & static_cast<uint32_t>(PromoteReason16::MissingNonNegativeGuard))
        Append("MissingNonNegativeGuard");
    if (Mask & static_cast<uint32_t>(PromoteReason16::HasTruncOrNarrow))
        Append("HasTruncOrNarrow");
    if (Mask & static_cast<uint32_t>(PromoteReason16::HasMulOrShlNoUpperBound))
        Append("HasMulOrShlNoUpperBound");
    if (Mask & static_cast<uint32_t>(PromoteReason16::SignMix))
        Append("SignMix");
    return S.empty() ? "None" : S;
}

/// 使用点类型转字符串，便于打印证据
static StringRef intUseKindToString(IntUseKind16 K) {
    switch (K) {
        case IntUseKind16::AllocSize:
            return "AllocSize";
        case IntUseKind16::AccessOffset:
            return "AccessOffset";
        case IntUseKind16::LengthArg:
            return "LengthArg";
    }
    return "LengthArg";
}

/// 判断指令是否属于比较类
static bool isCmpInstLike(const Instruction *I) {
    // 中文注释：本阶段聚焦整数溢出，约束节点只考虑ICmp，忽略FCmp。
    return I && isa<ICmpInst>(I);
}

/// 前置声明：定义驱动约束分析里会提前调用该工具函数。
static bool isConstantStoreDefNode(const VFGNode *Node);

/// 对单条use进行约束证据关联与强度分级（同函数）
static IntUseConstraintInfo16 analyzeConstraintForUse(
    IntUseKind16 UseKind, unsigned UseIndex, const IntTaintUseInfo16 &Use, SVFG *svfg,
    const DenseSet<unsigned> &TaintedCmpSVFNodes,
    const DenseSet<const Value *> &TaintedIntValues,
    const DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> &NodeToDefNodeIDs,
    const DenseMap<const Value *, llvm::SmallVector<unsigned, 4>> &ValueToDefNodeIDs,
    const DenseMap<unsigned, bool> &DefNodeIsParamTransfer,
    std::vector<IntConstraintEvidence16> &OutEvidence,
    std::vector<DefNodeFact16> &OutDefNodeFacts,
    std::vector<DefPhiLink16> &OutDefPhiLinks,
    std::vector<DefConstraintAtom16> &OutDefAtoms,
    std::unordered_map<const Function *, std::unique_ptr<DominatorTree>>
        &DTCache) {
    IntUseConstraintInfo16 Info;
    if (!svfg)
        return Info;

    const Instruction *UseInst = Use.Inst;
    const Function *UseFunc = UseInst ? UseInst->getFunction() : nullptr;
    unsigned RawAtomCount = 0;
    unsigned NormalizedAtomCount = 0;
    unsigned DroppedNoiseAtomCount = 0;
    unsigned DroppedDuplicateAtomCount = 0;

    auto IsPhiNodeKind = [](const VFGNode *N) -> bool {
        if (!N)
            return false;
        // 中文注释：优先用节点类判断phi，避免不同SVF版本的枚举差异导致漏掉MSSA/值phi。
        return SVFUtil::isa<PHIVFGNode>(N) || SVFUtil::isa<MSSAPHISVFGNode>(N);
    };

    auto getOrCreateDominatorTree =
        [&](const Function *F) -> DominatorTree * {
        if (!F)
            return nullptr;
        auto It = DTCache.find(F);
        if (It != DTCache.end())
            return It->second.get();
        auto DT = std::make_unique<DominatorTree>();
        DT->recalculate(*const_cast<Function *>(F));
        DominatorTree *Raw = DT.get();
        DTCache.emplace(F, std::move(DT));
        return Raw;
    };

    auto collectControlBranchesForCmp = [&](const Instruction *CmpI,
                                            SmallVectorImpl<const Instruction *> &Out) {
        if (!CmpI)
            return;
        DenseSet<const Instruction *> Seen;
        auto TryAdd = [&](const Instruction *I) {
            if (!I)
                return;
            if (!isa<BranchInst>(I) && !isa<SwitchInst>(I))
                return;
            if (Seen.insert(I).second)
                Out.push_back(I);
        };

        for (const User *U : CmpI->users()) {
            const auto *UI = dyn_cast<Instruction>(U);
            if (!UI)
                continue;
            if (isa<BranchInst>(UI) || isa<SwitchInst>(UI)) {
                TryAdd(UI);
                continue;
            }
            if (isa<CastInst>(UI) || isa<BinaryOperator>(UI) || isa<PHINode>(UI) ||
                isa<SelectInst>(UI)) {
                for (const User *UU : UI->users()) {
                    const auto *UUI = dyn_cast<Instruction>(UU);
                    TryAdd(UUI);
                }
            }
        }
    };

    auto collectUseDefNodeIDs = [&](SmallVectorImpl<unsigned> &OutDefNodeIDs) {
        DenseSet<unsigned> Added;
        auto AddFromNodeID = [&](unsigned NodeID) {
            auto It = NodeToDefNodeIDs.find(NodeID);
            if (It == NodeToDefNodeIDs.end())
                return;
            for (unsigned DefNodeID : It->second) {
                if (DefNodeID != 0 && Added.insert(DefNodeID).second)
                    OutDefNodeIDs.push_back(DefNodeID);
            }
        };
        auto AddFromValue = [&](const Value *V) {
            if (!V)
                return;
            auto It = ValueToDefNodeIDs.find(V);
            if (It != ValueToDefNodeIDs.end()) {
                for (unsigned DefNodeID : It->second) {
                    if (DefNodeID != 0 && Added.insert(DefNodeID).second)
                        OutDefNodeIDs.push_back(DefNodeID);
                }
            }
            const Value *Base = stripNoopIntCasts(V);
            if (Base && Base != V) {
                auto It2 = ValueToDefNodeIDs.find(Base);
                if (It2 != ValueToDefNodeIDs.end()) {
                    for (unsigned DefNodeID : It2->second) {
                        if (DefNodeID != 0 && Added.insert(DefNodeID).second)
                            OutDefNodeIDs.push_back(DefNodeID);
                    }
                }
            }
        };

        if (Use.SourceNodeID != 0)
            AddFromNodeID(Use.SourceNodeID);
        if (const VFGNode *ON = getVFGNodeFromValueSafe(svfg, Use.Operand))
            AddFromNodeID(ON->getId());
        if (const VFGNode *IN = getVFGNodeFromValueSafe(svfg, Use.Inst))
            AddFromNodeID(IN->getId());
        AddFromValue(Use.Operand);
        AddFromValue(Use.Inst);
    };

    auto collectDirectPhiSuccessors = [&](const VFGNode *DefNode,
                                          SmallVectorImpl<const VFGNode *> &Out) {
        DenseSet<unsigned> Added;
        if (!DefNode)
            return;
        for (auto It = DefNode->OutEdgeBegin(), Eit = DefNode->OutEdgeEnd(); It != Eit; ++It) {
            const VFGNode *Dst = (*It)->getDstNode();
            if (!Dst)
                continue;
            if (IsPhiNodeKind(Dst)) {
                if (Added.insert(Dst->getId()).second)
                    Out.push_back(Dst);
                continue;
            }
            // 中文注释：某些图形态中store不会直接连到phi，而是经由一跳中间节点（如copy/load），这里做一跳兜底。
            for (auto It2 = Dst->OutEdgeBegin(), Eit2 = Dst->OutEdgeEnd(); It2 != Eit2;
                 ++It2) {
                const VFGNode *Dst2 = (*It2)->getDstNode();
                if (!Dst2 || !IsPhiNodeKind(Dst2))
                    continue;
                if (Added.insert(Dst2->getId()).second)
                    Out.push_back(Dst2);
            }
        }
    };

    auto forwardReachesNodeID = [&](const VFGNode *Start, unsigned TargetID) -> bool {
        if (!Start || TargetID == 0)
            return false;
        std::queue<std::pair<const VFGNode *, unsigned>> Q;
        DenseMap<unsigned, unsigned> SeenDepth;
        Q.push({Start, 0});
        SeenDepth[Start->getId()] = 0;
        const unsigned MaxNodes = 3000;
        const unsigned MaxDepth = 64;
        unsigned Visited = 0;
        while (!Q.empty() && Visited < MaxNodes) {
            const VFGNode *Cur = Q.front().first;
            const unsigned Depth = Q.front().second;
            Q.pop();
            ++Visited;
            if (!Cur)
                continue;
            if (Cur->getId() == TargetID)
                return true;
            if (Depth >= MaxDepth)
                continue;
            for (auto It = Cur->OutEdgeBegin(), Eit = Cur->OutEdgeEnd(); It != Eit; ++It) {
                const VFGNode *Dst = (*It)->getDstNode();
                if (!Dst)
                    continue;
                auto SeenIt = SeenDepth.find(Dst->getId());
                if (SeenIt != SeenDepth.end() && SeenIt->second <= Depth + 1)
                    continue;
                SeenDepth[Dst->getId()] = Depth + 1;
                Q.push({Dst, Depth + 1});
            }
        }
        return false;
    };

    auto operandFromCurrentDef = [&](const VFGNode *DefNode, const Value *Op) -> bool {
        if (!DefNode || !Op)
            return false;
        auto CheckOne = [&](const Value *V) -> bool {
            const VFGNode *ON = getVFGNodeFromValueSafe(svfg, V);
            if (!ON)
                return false;
            return forwardReachesNodeID(DefNode, ON->getId());
        };
        if (CheckOne(Op))
            return true;
        const Value *Base = stripNoopIntCasts(Op);
        return Base && Base != Op && CheckOne(Base);
    };

    auto detectCmpSideForCurrentDef = [&](const ICmpInst *IC, const VFGNode *DefNode,
                                          bool &CurrentOnLHS,
                                          bool &CurrentOnRHS) -> bool {
        CurrentOnLHS = operandFromCurrentDef(DefNode, IC->getOperand(0));
        CurrentOnRHS = operandFromCurrentDef(DefNode, IC->getOperand(1));
        if (!CurrentOnLHS && !CurrentOnRHS)
            return false;
        // 中文注释：当前定义值同时出现在比较两侧时无法稳定抽象上下界，按噪声处理。
        if (CurrentOnLHS && CurrentOnRHS)
            return false;
        return true;
    };

    auto detectCmpSideForAnchorValue = [&](const ICmpInst *IC, const Value *Anchor,
                                           bool &CurrentOnLHS,
                                           bool &CurrentOnRHS) -> bool {
        auto extractLoadPointerBase = [&](const Value *V) -> const Value * {
            if (!V)
                return nullptr;
            const Value *Base = stripNoopIntCasts(V);
            const auto *LI = dyn_cast_or_null<LoadInst>(Base);
            if (!LI)
                return nullptr;
            const Value *Ptr = LI->getPointerOperand();
            return Ptr ? Ptr->stripPointerCasts() : nullptr;
        };
        auto sameValue = [&](const Value *A, const Value *B) -> bool {
            if (!A || !B)
                return false;
            if (A == B)
                return true;
            const Value *ABase = stripNoopIntCasts(A);
            const Value *BBase = stripNoopIntCasts(B);
            if (ABase && BBase && ABase == BBase)
                return true;
            // 中文注释：跨函数参数场景常见“同一槽位多次load形成不同SSA值”，
            // 这里按load指针基址补齐同源判定，避免只看SSA导致约束丢失。
            const Value *APtr = extractLoadPointerBase(A);
            const Value *BPtr = extractLoadPointerBase(B);
            return APtr && BPtr && APtr == BPtr;
        };
        CurrentOnLHS = sameValue(IC->getOperand(0), Anchor);
        CurrentOnRHS = sameValue(IC->getOperand(1), Anchor);
        if (!CurrentOnLHS && !CurrentOnRHS)
            return false;
        // 中文注释：若锚点值同时在两侧出现（如x==x），无法稳定提取上下界，直接跳过。
        if (CurrentOnLHS && CurrentOnRHS)
            return false;
        return true;
    };

    auto deriveBoundFromPredicate = [&](CmpInst::Predicate Pred,
                                        bool CurrentOnLHS, bool CurrentOnRHS,
                                        bool &IsSignedCmp, bool &IsUnsignedCmp,
                                        bool &IsUpperBound, bool &IsLowerBound) -> void {
        IsSignedCmp = false;
        IsUnsignedCmp = false;
        IsUpperBound = false;
        IsLowerBound = false;
        switch (Pred) {
            case CmpInst::ICMP_EQ:
            case CmpInst::ICMP_NE:
                break;
            case CmpInst::ICMP_SLT:
            case CmpInst::ICMP_SLE:
                IsSignedCmp = true;
                IsUpperBound = CurrentOnLHS;
                IsLowerBound = CurrentOnRHS;
                break;
            case CmpInst::ICMP_SGT:
            case CmpInst::ICMP_SGE:
                IsSignedCmp = true;
                IsLowerBound = CurrentOnLHS;
                IsUpperBound = CurrentOnRHS;
                break;
            case CmpInst::ICMP_ULT:
            case CmpInst::ICMP_ULE:
                IsUnsignedCmp = true;
                IsUpperBound = CurrentOnLHS;
                IsLowerBound = CurrentOnRHS;
                break;
            case CmpInst::ICMP_UGT:
            case CmpInst::ICMP_UGE:
                IsUnsignedCmp = true;
                IsLowerBound = CurrentOnLHS;
                IsUpperBound = CurrentOnRHS;
                break;
            default:
                break;
        }
    };

    auto cfgReachable = [&](const BasicBlock *From, const BasicBlock *To) -> bool {
        if (!From || !To)
            return false;
        if (From == To)
            return true;
        llvm::SmallVector<const BasicBlock *, 32> WL;
        DenseSet<const BasicBlock *> Vis;
        WL.push_back(From);
        Vis.insert(From);
        unsigned Steps = 0;
        while (!WL.empty() && Steps < 2048) {
            const BasicBlock *BB = WL.pop_back_val();
            ++Steps;
            const Instruction *TI = BB->getTerminator();
            if (!TI)
                continue;
            for (unsigned I = 0; I < TI->getNumSuccessors(); ++I) {
                const BasicBlock *Succ = TI->getSuccessor(I);
                if (!Succ)
                    continue;
                if (Succ == To)
                    return true;
                if (Vis.insert(Succ).second)
                    WL.push_back(Succ);
            }
        }
        return false;
    };

    auto collectForwardCmpFromDef = [&](const VFGNode *DefNode,
                                        SmallVectorImpl<const VFGNode *> &OutCmpNodes) {
        DenseSet<unsigned> Added;
        if (!DefNode)
            return;
        std::queue<std::pair<const VFGNode *, unsigned>> Q;
        DenseMap<unsigned, unsigned> SeenDepth;
        Q.push({DefNode, 0});
        SeenDepth[DefNode->getId()] = 0;
        const unsigned MaxNodes = 3000;
        const unsigned MaxDepth = 64;
        unsigned Visited = 0;
        while (!Q.empty() && Visited < MaxNodes) {
            const VFGNode *Cur = Q.front().first;
            const unsigned Depth = Q.front().second;
            Q.pop();
            ++Visited;
            if (!Cur)
                continue;
            const Value *NV = getNodeValue(Cur);
            const auto *NI = dyn_cast_or_null<Instruction>(NV);
            const bool IsCmpNode =
                (TaintedCmpSVFNodes.find(Cur->getId()) != TaintedCmpSVFNodes.end()) ||
                Cur->getNodeKind() == VFGNode::VFGNodeK::Cmp || isCmpInstLike(NI);
            if (IsCmpNode && Added.insert(Cur->getId()).second)
                OutCmpNodes.push_back(Cur);
            if (Depth >= MaxDepth)
                continue;
            for (auto It = Cur->OutEdgeBegin(), Eit = Cur->OutEdgeEnd(); It != Eit; ++It) {
                const VFGNode *Dst = (*It)->getDstNode();
                if (!Dst)
                    continue;
                auto SeenIt = SeenDepth.find(Dst->getId());
                if (SeenIt != SeenDepth.end() && SeenIt->second <= Depth + 1)
                    continue;
                SeenDepth[Dst->getId()] = Depth + 1;
                Q.push({Dst, Depth + 1});
            }
        }
    };

    auto collectInterprocAtomsFromParamTransferDef =
        [&](unsigned CurrentDefNodeID, const StoreInst *DefStore) {
        if (!DefStore)
            return;

        // 中文注释：参数搬运store的value若是callee形参，则把该形参映射回caller实参做跨函数约束抽取。
        const Value *StoredV = stripNoopIntCasts(DefStore->getValueOperand());
        const auto *FormalArg = dyn_cast_or_null<Argument>(StoredV);
        if (!FormalArg)
            return;
        const Function *CalleeF = FormalArg->getParent();
        if (!CalleeF)
            return;
        const unsigned ArgNo = FormalArg->getArgNo();

        DenseSet<uint64_t> SeenNormalizedAtoms;
        for (const User *FU : CalleeF->users()) {
            const auto *CB = dyn_cast<CallBase>(FU);
            if (!CB)
                continue;
            const Value *CalledV = CB->getCalledOperand();
            const auto *CalledF = CalledV
                                      ? dyn_cast_or_null<Function>(
                                            CalledV->stripPointerCasts())
                                      : nullptr;
            if (CalledF != CalleeF)
                continue;
            if (ArgNo >= CB->arg_size())
                continue;

            const Value *ActualArg = stripNoopIntCasts(CB->getArgOperand(ArgNo));
            if (!ActualArg || !isIntLikeType(ActualArg->getType()))
                continue;
            const Value *AnchorPtr = nullptr;
            if (const auto *ALI =
                    dyn_cast_or_null<LoadInst>(stripNoopIntCasts(ActualArg))) {
                const Value *P = ALI->getPointerOperand();
                AnchorPtr = P ? P->stripPointerCasts() : nullptr;
            }

            const Function *CallerF = CB->getFunction();
            if (!CallerF)
                continue;
            DominatorTree *CallerDT = getOrCreateDominatorTree(CallerF);
            const BasicBlock *CallBB = CB->getParent();
            if (!CallBB)
                continue;

            for (const BasicBlock &BB : *CallerF) {
                for (const Instruction &I : BB) {
                    const auto *IC = dyn_cast<ICmpInst>(&I);
                    if (!IC)
                        continue;

                    bool CurrentOnLHS = false, CurrentOnRHS = false;
                    if (!detectCmpSideForAnchorValue(IC, ActualArg, CurrentOnLHS,
                                                     CurrentOnRHS))
                        continue;

                    llvm::SmallVector<const Instruction *, 4> Branches;
                    collectControlBranchesForCmp(IC, Branches);
                    if (Branches.empty())
                        continue;

                    const VFGNode *CmpNode = getVFGNodeFromValueSafe(svfg, IC);
                    const unsigned CmpNodeID = CmpNode ? CmpNode->getId() : 0;

                    for (const Instruction *BrI : Branches) {
                        ++RawAtomCount;
                        bool PolarityKnown = false;
                        bool TrueEdgeToTarget = false;
                        if (const auto *BI = dyn_cast<BranchInst>(BrI)) {
                            if (BI->isConditional()) {
                                bool TReach = cfgReachable(BI->getSuccessor(0), CallBB);
                                bool FReach = cfgReachable(BI->getSuccessor(1), CallBB);
                                if (!(TReach || FReach)) {
                                    ++DroppedNoiseAtomCount;
                                    continue;
                                }
                                if (TReach ^ FReach) {
                                    PolarityKnown = true;
                                    TrueEdgeToTarget = TReach;
                                } else {
                                    auto blockStoresConstToAnchor =
                                        [&](const BasicBlock *BB) -> bool {
                                        if (!BB || !AnchorPtr)
                                            return false;
                                        for (const Instruction &SIRef : *BB) {
                                            const auto *SI =
                                                dyn_cast<StoreInst>(&SIRef);
                                            if (!SI)
                                                continue;
                                            const Value *StorePtr =
                                                SI->getPointerOperand();
                                            if (!StorePtr)
                                                continue;
                                            if (StorePtr->stripPointerCasts() !=
                                                AnchorPtr)
                                                continue;
                                            if (isa<ConstantInt>(
                                                    stripNoopIntCasts(
                                                        SI->getValueOperand())))
                                                return true;
                                        }
                                        return false;
                                    };

                                    // 中文注释：两侧都可达call时，优先识别“某侧先把同槽位重定义为常量”的模式。
                                    // 这类分支上比较条件主要约束的是“未被重定义”的另一侧原值。
                                    const bool TStoreConst =
                                        blockStoresConstToAnchor(
                                            BI->getSuccessor(0));
                                    const bool FStoreConst =
                                        blockStoresConstToAnchor(
                                            BI->getSuccessor(1));
                                    if (TStoreConst ^ FStoreConst) {
                                        PolarityKnown = true;
                                        TrueEdgeToTarget = !TStoreConst;
                                    }
                                }
                                if (!PolarityKnown) {
                                    // 中文注释：两侧都可达时，允许“直接命中call所在块”的一侧作为极性判定。
                                    const bool TDirect = BI->getSuccessor(0) == CallBB;
                                    const bool FDirect = BI->getSuccessor(1) == CallBB;
                                    if (TDirect ^ FDirect) {
                                        PolarityKnown = true;
                                        TrueEdgeToTarget = TDirect;
                                    }
                                }
                            }
                        }
                        if (!PolarityKnown) {
                            ++DroppedNoiseAtomCount;
                            continue;
                        }

                        CmpInst::Predicate EffectivePred = IC->getPredicate();
                        // 中文注释：这里分析的是“到达callsite时成立的条件”，极性与Def->Target分支语义相反。
                        if (!TrueEdgeToTarget)
                            EffectivePred = CmpInst::getInversePredicate(IC->getPredicate());

                        bool IsSignedCmp = false, IsUnsignedCmp = false;
                        bool IsUpperBound = false, IsLowerBound = false;
                        deriveBoundFromPredicate(EffectivePred, CurrentOnLHS,
                                                 CurrentOnRHS, IsSignedCmp,
                                                 IsUnsignedCmp, IsUpperBound,
                                                 IsLowerBound);

                        // 中文注释：eq/ne不提供上下界语义，按噪声丢弃。
                        if (!IsUpperBound && !IsLowerBound) {
                            ++DroppedNoiseAtomCount;
                            continue;
                        }

                        uint64_t NormKey = 1469598103934665603ULL;
                        auto Mix = [&](uint64_t V) {
                            NormKey ^= V + 0x9e3779b97f4a7c15ULL +
                                       (NormKey << 6) + (NormKey >> 2);
                        };
                        Mix(UseIndex);
                        Mix(static_cast<uint64_t>(UseKind));
                        Mix(CurrentDefNodeID);
                        Mix(CmpNodeID);
                        Mix(reinterpret_cast<uintptr_t>(BrI));
                        Mix(reinterpret_cast<uintptr_t>(CB));
                        Mix(static_cast<uint64_t>(EffectivePred));
                        if (!SeenNormalizedAtoms.insert(NormKey).second) {
                            ++DroppedDuplicateAtomCount;
                            continue;
                        }
                        ++NormalizedAtomCount;

                        bool Dom = false;
                        if (CallerDT)
                            Dom = CallerDT->dominates(BrI->getParent(), CallBB);

                        DefConstraintAtom16 DAtom;
                        DAtom.UseKind = UseKind;
                        DAtom.UseIndex = UseIndex;
                        DAtom.CurrentDefNodeID = CurrentDefNodeID;
                        DAtom.PhiNodeID = 0; // 中文注释：跨函数参数约束没有mssaphi，使用0标识“无phi场景”。
                        DAtom.TargetIncomingDefNodeID = CurrentDefNodeID;
                        DAtom.CmpNodeID = CmpNodeID;
                        DAtom.CmpInst = IC;
                        DAtom.BranchInst = BrI;
                        DAtom.CurrentOnLHS = CurrentOnLHS;
                        DAtom.CurrentOnRHS = CurrentOnRHS;
                        DAtom.IsSignedCmp = IsSignedCmp;
                        DAtom.IsUnsignedCmp = IsUnsignedCmp;
                        DAtom.IsUpperBound = IsUpperBound;
                        DAtom.IsLowerBound = IsLowerBound;
                        const Value *OtherOp = nullptr;
                        if (CurrentOnLHS && !CurrentOnRHS)
                            OtherOp = stripNoopIntCasts(IC->getOperand(1));
                        else if (!CurrentOnLHS && CurrentOnRHS)
                            OtherOp = stripNoopIntCasts(IC->getOperand(0));
                        DAtom.OtherIsConstant = OtherOp && isa<ConstantInt>(OtherOp);
                        if (const auto *CI = dyn_cast_or_null<ConstantInt>(OtherOp)) {
                            DAtom.OtherHasConstInt = true;
                            DAtom.OtherConstSigned = CI->getSExtValue();
                        }
                        DAtom.OtherIsTainted =
                            OtherOp && isIntLikeType(OtherOp->getType()) &&
                            isIntValueTainted(OtherOp, TaintedIntValues);
                        DAtom.TargetIncomingConstStore = false;
                        DAtom.TargetIncomingTaintedNonConst = false;
                        DAtom.TargetIncomingUnknownNonConst = false;
                        DAtom.TargetIncomingParamTransfer = true;
                        DAtom.PolarityKnown = PolarityKnown;
                        DAtom.TrueEdgeToTarget = TrueEdgeToTarget;
                        DAtom.DominatesUse = Dom;
                        DAtom.FunctionName = CallerF->getName().str();
                        if (UseInst && UseInst->getFunction())
                            DAtom.UseFunctionName = UseInst->getFunction()->getName().str();
                        DAtom.DebugLoc = getDebugLocStr(IC);
                        OutDefAtoms.push_back(std::move(DAtom));

                        IntConstraintEvidence16 Ev;
                        Ev.UseKind = UseKind;
                        Ev.UseIndex = UseIndex;
                        Ev.CmpNodeID = CmpNodeID;
                        Ev.UseInst = UseInst;
                        Ev.CmpInst = IC;
                        Ev.BranchInst = BrI;
                        Ev.IsUpperBound = IsUpperBound;
                        Ev.DominatesUse = Dom;
                        Ev.IsCrossFunction = true;
                        Ev.HasCallGraphPath = true;
                        Ev.Distance = 1;
                        Ev.FunctionName = CallerF->getName().str();
                        if (UseInst && UseInst->getFunction())
                            Ev.UseFunctionName = UseInst->getFunction()->getName().str();
                        Ev.DebugLoc = getDebugLocStr(IC);
                        OutEvidence.push_back(std::move(Ev));

                        Info.HasCmpEvidence = true;
                        if (IsUpperBound)
                            Info.HasUpperBoundCmp = true;
                        Info.HasControlBranch = true;
                        if (Dom)
                            Info.HasDominatingBranch = true;
                        Info.HasInterprocEvidence = true;
                        ++Info.EvidenceCount;
                    }
                }
            }
        }
    };

    auto collectIntraNoPhiAtomsForDef = [&](const VFGNode *CurrentDefNode) {
        if (!CurrentDefNode || !UseInst)
            return;
        if (!UseFunc)
            return;
        DominatorTree *LocalDT = getOrCreateDominatorTree(UseFunc);
        if (!LocalDT)
            return;

        DenseSet<uint64_t> SeenNormalizedAtoms;
        llvm::SmallVector<const VFGNode *, 32> CmpForward;
        collectForwardCmpFromDef(CurrentDefNode, CmpForward);
        const BasicBlock *UseBB = UseInst->getParent();
        if (!UseBB)
            return;

        for (const VFGNode *CmpNode : CmpForward) {
            const auto *CmpInst = dyn_cast_or_null<Instruction>(getNodeValue(CmpNode));
            const auto *IC = dyn_cast_or_null<ICmpInst>(CmpInst);
            if (!IC)
                continue;

            bool CurrentOnLHS = false, CurrentOnRHS = false;
            if (!detectCmpSideForCurrentDef(IC, CurrentDefNode, CurrentOnLHS,
                                            CurrentOnRHS))
                continue;

            llvm::SmallVector<const Instruction *, 4> Branches;
            collectControlBranchesForCmp(CmpInst, Branches);
            if (Branches.empty())
                continue;

            for (const Instruction *BrI : Branches) {
                ++RawAtomCount;
                bool PolarityKnown = false;
                bool TrueEdgeToTarget = false;
                if (const auto *BI = dyn_cast<BranchInst>(BrI)) {
                    if (BI->isConditional()) {
                        bool TReach = cfgReachable(BI->getSuccessor(0), UseBB);
                        bool FReach = cfgReachable(BI->getSuccessor(1), UseBB);
                        if (!(TReach || FReach)) {
                            ++DroppedNoiseAtomCount;
                            continue;
                        }
                        if (TReach ^ FReach) {
                            PolarityKnown = true;
                            TrueEdgeToTarget = TReach;
                        } else {
                            const bool TDirect = BI->getSuccessor(0) == UseBB;
                            const bool FDirect = BI->getSuccessor(1) == UseBB;
                            if (TDirect ^ FDirect) {
                                PolarityKnown = true;
                                TrueEdgeToTarget = TDirect;
                            }
                        }
                    }
                }
                if (!PolarityKnown) {
                    ++DroppedNoiseAtomCount;
                    continue;
                }

                CmpInst::Predicate EffectivePred = IC->getPredicate();
                // 中文注释：函数内无phi场景直接对“到达use时成立”的谓词求边界。
                if (!TrueEdgeToTarget)
                    EffectivePred = CmpInst::getInversePredicate(IC->getPredicate());

                bool IsSignedCmp = false, IsUnsignedCmp = false;
                bool IsUpperBound = false, IsLowerBound = false;
                deriveBoundFromPredicate(EffectivePred, CurrentOnLHS, CurrentOnRHS,
                                         IsSignedCmp, IsUnsignedCmp, IsUpperBound,
                                         IsLowerBound);
                if (!IsUpperBound && !IsLowerBound) {
                    ++DroppedNoiseAtomCount;
                    continue;
                }

                uint64_t NormKey = 1469598103934665603ULL;
                auto Mix = [&](uint64_t V) {
                    NormKey ^= V + 0x9e3779b97f4a7c15ULL + (NormKey << 6) + (NormKey >> 2);
                };
                Mix(UseIndex);
                Mix(static_cast<uint64_t>(UseKind));
                Mix(CurrentDefNode->getId());
                Mix(CmpNode->getId());
                Mix(reinterpret_cast<uintptr_t>(BrI));
                Mix(static_cast<uint64_t>(EffectivePred));
                if (!SeenNormalizedAtoms.insert(NormKey).second) {
                    ++DroppedDuplicateAtomCount;
                    continue;
                }
                ++NormalizedAtomCount;

                bool Dom = LocalDT->dominates(BrI->getParent(), UseBB);

                DefConstraintAtom16 DAtom;
                DAtom.UseKind = UseKind;
                DAtom.UseIndex = UseIndex;
                DAtom.CurrentDefNodeID = CurrentDefNode->getId();
                DAtom.PhiNodeID = 0;
                DAtom.TargetIncomingDefNodeID = CurrentDefNode->getId();
                DAtom.CmpNodeID = CmpNode->getId();
                DAtom.CmpInst = CmpInst;
                DAtom.BranchInst = BrI;
                DAtom.CurrentOnLHS = CurrentOnLHS;
                DAtom.CurrentOnRHS = CurrentOnRHS;
                DAtom.IsSignedCmp = IsSignedCmp;
                DAtom.IsUnsignedCmp = IsUnsignedCmp;
                DAtom.IsUpperBound = IsUpperBound;
                DAtom.IsLowerBound = IsLowerBound;
                const Value *OtherOp = nullptr;
                if (CurrentOnLHS && !CurrentOnRHS)
                    OtherOp = stripNoopIntCasts(IC->getOperand(1));
                else if (!CurrentOnLHS && CurrentOnRHS)
                    OtherOp = stripNoopIntCasts(IC->getOperand(0));
                DAtom.OtherIsConstant = OtherOp && isa<ConstantInt>(OtherOp);
                if (const auto *CI = dyn_cast_or_null<ConstantInt>(OtherOp)) {
                    DAtom.OtherHasConstInt = true;
                    DAtom.OtherConstSigned = CI->getSExtValue();
                }
                DAtom.OtherIsTainted =
                    OtherOp && isIntLikeType(OtherOp->getType()) &&
                    isIntValueTainted(OtherOp, TaintedIntValues);
                DAtom.TargetIncomingConstStore = false;
                DAtom.TargetIncomingTaintedNonConst = false;
                DAtom.TargetIncomingUnknownNonConst = false;
                DAtom.TargetIncomingParamTransfer = false;
                DAtom.PolarityKnown = PolarityKnown;
                DAtom.TrueEdgeToTarget = TrueEdgeToTarget;
                DAtom.DominatesUse = Dom;
                if (CmpInst && CmpInst->getFunction())
                    DAtom.FunctionName = CmpInst->getFunction()->getName().str();
                if (UseInst && UseInst->getFunction())
                    DAtom.UseFunctionName = UseInst->getFunction()->getName().str();
                DAtom.DebugLoc = getDebugLocStr(CmpInst);
                OutDefAtoms.push_back(std::move(DAtom));

                IntConstraintEvidence16 Ev;
                Ev.UseKind = UseKind;
                Ev.UseIndex = UseIndex;
                Ev.CmpNodeID = CmpNode->getId();
                Ev.UseInst = UseInst;
                Ev.CmpInst = CmpInst;
                Ev.BranchInst = BrI;
                Ev.IsUpperBound = IsUpperBound;
                Ev.DominatesUse = Dom;
                Ev.IsCrossFunction = false;
                Ev.HasCallGraphPath = true;
                Ev.Distance = 0;
                if (CmpInst && CmpInst->getFunction())
                    Ev.FunctionName = CmpInst->getFunction()->getName().str();
                if (UseInst && UseInst->getFunction())
                    Ev.UseFunctionName = UseInst->getFunction()->getName().str();
                Ev.DebugLoc = getDebugLocStr(CmpInst);
                OutEvidence.push_back(std::move(Ev));

                Info.HasCmpEvidence = true;
                if (IsUpperBound)
                    Info.HasUpperBoundCmp = true;
                Info.HasControlBranch = true;
                if (Dom)
                    Info.HasDominatingBranch = true;
                ++Info.EvidenceCount;
            }
        }
    };

    llvm::SmallVector<unsigned, 8> UseDefNodeIDs;
    collectUseDefNodeIDs(UseDefNodeIDs);
    if (UseDefNodeIDs.empty())
        return Info;

    DominatorTree *UseDT = getOrCreateDominatorTree(UseFunc);

    for (unsigned DefNodeID : UseDefNodeIDs) {
        const VFGNode *CurrentDefNode = svfg->getSVFGNode(DefNodeID);
        if (!CurrentDefNode || !SVFUtil::isa<StoreVFGNode>(CurrentDefNode))
            continue;

        DefNodeFact16 DefFact;
        DefFact.UseKind = UseKind;
        DefFact.UseIndex = UseIndex;
        DefFact.DefNodeID = CurrentDefNode->getId();
        DefFact.IsStoreDef = true;
        auto ItPT = DefNodeIsParamTransfer.find(CurrentDefNode->getId());
        DefFact.IsParamTransfer =
            (ItPT != DefNodeIsParamTransfer.end()) ? ItPT->second
                                                   : isParamTransferStoreNode(CurrentDefNode);
        DefFact.DefInst = dyn_cast_or_null<Instruction>(getNodeValue(CurrentDefNode));
        if (DefFact.DefInst && DefFact.DefInst->getFunction())
            DefFact.FunctionName = DefFact.DefInst->getFunction()->getName().str();
        DefFact.DebugLoc = getDebugLocStr(DefFact.DefInst);
        OutDefNodeFacts.push_back(std::move(DefFact));

        llvm::SmallVector<const VFGNode *, 8> DirectPhiNodes;
        collectDirectPhiSuccessors(CurrentDefNode, DirectPhiNodes);
        // 中文注释：跨函数闭环：参数搬运定义不论是否有本地phi，都先叠加caller侧约束。
        if (DefFact.IsParamTransfer) {
            const auto *DefStore = dyn_cast_or_null<StoreInst>(DefFact.DefInst);
            collectInterprocAtomsFromParamTransferDef(CurrentDefNode->getId(),
                                                      DefStore);
        }
        if (DirectPhiNodes.empty()) {
            // 中文注释：无phi的普通定义同样可能受if分支约束（如if(cond){alloc/use}），需在函数内提原子。
            collectIntraNoPhiAtomsForDef(CurrentDefNode);
            continue;
        }

        DenseSet<uint64_t> SeenNormalizedAtoms;
        for (const VFGNode *PhiNode : DirectPhiNodes) {
            DefPhiLink16 Link;
            Link.UseKind = UseKind;
            Link.UseIndex = UseIndex;
            Link.CurrentDefNodeID = CurrentDefNode->getId();
            Link.PhiNodeID = PhiNode->getId();
        if (PhiNode->getFun())
            Link.FunctionName = PhiNode->getFun()->getName().str();

        llvm::SmallVector<const VFGNode *, 16> IncomingDefs;
        unsigned IncomingIndex = 0;
        for (auto It = PhiNode->InEdgeBegin(), Eit = PhiNode->InEdgeEnd(); It != Eit;
             ++It, ++IncomingIndex) {
            const VFGNode *IncDef = (*It)->getSrcNode();
            if (!IncDef)
                continue;
            IncomingDefs.push_back(IncDef);
            Link.IncomingDefNodeIDs.push_back(IncDef->getId());
            if (IncDef->getId() == CurrentDefNode->getId()) {
                Link.HasCurrentIncoming = true;
                Link.CurrentIncomingIndex = IncomingIndex;
            }
        }
            OutDefPhiLinks.push_back(Link);

            llvm::SmallVector<const VFGNode *, 32> CmpForward;
            collectForwardCmpFromDef(CurrentDefNode, CmpForward);
            for (const VFGNode *CmpNode : CmpForward) {
            const auto *CmpInst = dyn_cast_or_null<Instruction>(getNodeValue(CmpNode));
            const auto *IC = dyn_cast_or_null<ICmpInst>(CmpInst);
            if (!IC)
                continue;

            bool CurrentOnLHS = false, CurrentOnRHS = false;
            if (!detectCmpSideForCurrentDef(IC, CurrentDefNode, CurrentOnLHS, CurrentOnRHS))
                continue;

                llvm::SmallVector<const Instruction *, 4> Branches;
                collectControlBranchesForCmp(CmpInst, Branches);
                if (Branches.empty())
                    continue;

                for (const VFGNode *TargetDef : IncomingDefs) {
                if (!TargetDef || TargetDef->getId() == CurrentDefNode->getId())
                    continue;

                const bool TargetConst = isConstantStoreDefNode(TargetDef);
                const bool TargetParamTransfer = isParamTransferStoreNode(TargetDef);
                const auto *TargetStore = dyn_cast_or_null<StoreInst>(getNodeValue(TargetDef));
                const BasicBlock *TargetBB = TargetStore ? TargetStore->getParent() : nullptr;
                bool TargetTaintedNonConst = false;
                bool TargetUnknownNonConst = false;
                if (TargetStore) {
                    const Value *TargetVal =
                        stripNoopIntCasts(TargetStore->getValueOperand());
                    if (TargetVal && !isa<Constant>(TargetVal)) {
                        // 中文注释：非常量incoming按“可确认污点/未知”二分类，后续统一走保守风险策略。
                        if (isIntLikeType(TargetVal->getType()) &&
                            isIntValueTainted(TargetVal, TaintedIntValues)) {
                            TargetTaintedNonConst = true;
                        } else {
                            TargetUnknownNonConst = true;
                        }
                    }
                } else if (!TargetConst) {
                    // 中文注释：非store形式的incoming定义（若出现）默认按未知非常量处理，避免误判安全。
                    TargetUnknownNonConst = true;
                }

                    for (const Instruction *BrI : Branches) {
                    ++RawAtomCount;
                    bool PolarityKnown = false;
                    bool TrueEdgeToTarget = false;
                    if (const auto *BI = dyn_cast<BranchInst>(BrI)) {
                        if (BI->isConditional() && TargetBB) {
                            bool TReach = cfgReachable(BI->getSuccessor(0), TargetBB);
                            bool FReach = cfgReachable(BI->getSuccessor(1), TargetBB);
                            if (!(TReach || FReach)) {
                                // 中文注释：两侧都不可达target，说明该比较与当前重定义无关。
                                ++DroppedNoiseAtomCount;
                                continue;
                            }
                            if (TReach ^ FReach) {
                                // 中文注释：经典单侧触发，可直接判定当前定义应取cmp或!cmp。
                                PolarityKnown = true;
                                TrueEdgeToTarget = TReach;
                            } else {
                                // 中文注释：两侧都可达target时，不直接视为噪声；若某一侧“直接命中重定义块”，
                                // 仍可作为当前定义的必要条件（如example3中的sle分支）。
                                const bool TDirect = BI->getSuccessor(0) == TargetBB;
                                const bool FDirect = BI->getSuccessor(1) == TargetBB;
                                if (TDirect ^ FDirect) {
                                    PolarityKnown = true;
                                    TrueEdgeToTarget = TDirect;
                                }
                            }
                        }
                    }
                    // 中文注释：只有在“targetDef仅落到真/假单侧”时，cmp才是该重定义的有效约束。
                    if (!PolarityKnown) {
                        ++DroppedNoiseAtomCount;
                        continue;
                    }

                    CmpInst::Predicate EffectivePred = IC->getPredicate();
                    // 中文注释：若target在真边，说明cmp为真会进入target重定义；当前定义的可行条件应取反。
                    if (TrueEdgeToTarget)
                        EffectivePred = CmpInst::getInversePredicate(IC->getPredicate());

                    bool IsSignedCmp = false, IsUnsignedCmp = false;
                    bool IsUpperBound = false, IsLowerBound = false;
                    deriveBoundFromPredicate(EffectivePred, CurrentOnLHS, CurrentOnRHS,
                                             IsSignedCmp, IsUnsignedCmp, IsUpperBound,
                                             IsLowerBound);

                    // 中文注释：按“规范化原子键”去重，避免同一cmp在同一use上下文重复计入。
                    uint64_t NormKey = 1469598103934665603ULL;
                    auto Mix = [&](uint64_t V) {
                        NormKey ^= V + 0x9e3779b97f4a7c15ULL + (NormKey << 6) + (NormKey >> 2);
                    };
                    Mix(UseIndex);
                    Mix(static_cast<uint64_t>(UseKind));
                    Mix(CurrentDefNode->getId());
                    Mix(PhiNode->getId());
                    Mix(TargetDef->getId());
                    Mix(CmpNode->getId());
                    Mix(static_cast<uint64_t>(EffectivePred));
                    Mix(reinterpret_cast<uintptr_t>(BrI));
                    if (!SeenNormalizedAtoms.insert(NormKey).second) {
                        ++DroppedDuplicateAtomCount;
                        continue;
                    }
                    ++NormalizedAtomCount;

                    bool Dom = false;
                    if (UseInst && BrI && UseDT && BrI->getFunction() == UseInst->getFunction())
                        Dom = UseDT->dominates(BrI->getParent(), UseInst->getParent());

                    DefConstraintAtom16 DAtom;
                    DAtom.UseKind = UseKind;
                    DAtom.UseIndex = UseIndex;
                    DAtom.CurrentDefNodeID = CurrentDefNode->getId();
                    DAtom.PhiNodeID = PhiNode->getId();
                    DAtom.TargetIncomingDefNodeID = TargetDef->getId();
                    DAtom.CmpNodeID = CmpNode->getId();
                    DAtom.CmpInst = CmpInst;
                    DAtom.BranchInst = BrI;
                    DAtom.CurrentOnLHS = CurrentOnLHS;
                    DAtom.CurrentOnRHS = CurrentOnRHS;
                    DAtom.IsSignedCmp = IsSignedCmp;
                    DAtom.IsUnsignedCmp = IsUnsignedCmp;
                    DAtom.IsUpperBound = IsUpperBound;
                    DAtom.IsLowerBound = IsLowerBound;
                    // 中文注释：约束另一侧操作数统一挂到定义驱动原子，替代旧ConstraintAtoms路径。
                    const Value *OtherOp = nullptr;
                    if (CurrentOnLHS && !CurrentOnRHS)
                        OtherOp = stripNoopIntCasts(IC->getOperand(1));
                    else if (!CurrentOnLHS && CurrentOnRHS)
                        OtherOp = stripNoopIntCasts(IC->getOperand(0));
                    DAtom.OtherIsConstant = OtherOp && isa<ConstantInt>(OtherOp);
                    if (const auto *CI = dyn_cast_or_null<ConstantInt>(OtherOp)) {
                        DAtom.OtherHasConstInt = true;
                        DAtom.OtherConstSigned = CI->getSExtValue();
                    }
                    DAtom.OtherIsTainted =
                        OtherOp && isIntLikeType(OtherOp->getType()) &&
                        isIntValueTainted(OtherOp, TaintedIntValues);
                    DAtom.TargetIncomingConstStore = TargetConst;
                    DAtom.TargetIncomingTaintedNonConst = TargetTaintedNonConst;
                    DAtom.TargetIncomingUnknownNonConst = TargetUnknownNonConst;
                    DAtom.TargetIncomingParamTransfer = TargetParamTransfer;
                    DAtom.PolarityKnown = PolarityKnown;
                    DAtom.TrueEdgeToTarget = TrueEdgeToTarget;
                    DAtom.DominatesUse = Dom;
                    if (CmpInst && CmpInst->getFunction())
                        DAtom.FunctionName = CmpInst->getFunction()->getName().str();
                    if (UseInst && UseInst->getFunction())
                        DAtom.UseFunctionName = UseInst->getFunction()->getName().str();
                    DAtom.DebugLoc = getDebugLocStr(CmpInst);
                    OutDefAtoms.push_back(std::move(DAtom));

                        IntConstraintEvidence16 Ev;
                    Ev.UseKind = UseKind;
                    Ev.UseIndex = UseIndex;
                    Ev.CmpNodeID = CmpNode->getId();
                    Ev.UseInst = UseInst;
                    Ev.CmpInst = CmpInst;
                    Ev.BranchInst = BrI;
                    Ev.IsUpperBound = IsUpperBound;
                    Ev.DominatesUse = Dom;
                    Ev.IsCrossFunction = false;
                    Ev.HasCallGraphPath = true;
                    Ev.Distance = 0;
                    if (CmpInst && CmpInst->getFunction())
                        Ev.FunctionName = CmpInst->getFunction()->getName().str();
                    if (UseInst && UseInst->getFunction())
                        Ev.UseFunctionName = UseInst->getFunction()->getName().str();
                    Ev.DebugLoc = getDebugLocStr(CmpInst);
                    OutEvidence.push_back(std::move(Ev));

                        Info.HasCmpEvidence = true;
                    if (IsUpperBound)
                        Info.HasUpperBoundCmp = true;
                    if (!Branches.empty())
                        Info.HasControlBranch = true;
                    if (Dom)
                        Info.HasDominatingBranch = true;
                    ++Info.EvidenceCount;
                    }
                }
            }
        }
    }

    if (Info.HasUpperBoundCmp && Info.HasDominatingBranch) {
        Info.Level = ConstraintStrength16::Strong;
    } else if (Info.HasCmpEvidence && (Info.HasControlBranch || Info.HasUpperBoundCmp)) {
        Info.Level = ConstraintStrength16::Medium;
    } else if (Info.HasCmpEvidence) {
        Info.Level = ConstraintStrength16::Weak;
    } else {
        Info.Level = ConstraintStrength16::None;
    }
    Info.RawAtomCount = RawAtomCount;
    Info.NormalizedAtomCount = NormalizedAtomCount;
    Info.DroppedNoiseAtomCount = DroppedNoiseAtomCount;
    Info.DroppedDuplicateAtomCount = DroppedDuplicateAtomCount;
    return Info;
}

/// 收集use关联的起始节点（操作数/源节点/指令节点）
static void collectUseStartNodes(const IntTaintUseInfo16 &Use, SVFG *svfg,
                                 SmallVectorImpl<const VFGNode *> &Starts) {
    DenseSet<unsigned> StartIDs;
    auto TryAddStart = [&](const VFGNode *N) {
        if (!N)
            return;
        if (StartIDs.insert(N->getId()).second)
            Starts.push_back(N);
    };
    TryAddStart(getVFGNodeFromValueSafe(svfg, Use.Operand));
    if (Use.SourceNodeID != 0)
        TryAddStart(svfg->getSVFGNode(Use.SourceNodeID));
    TryAddStart(getVFGNodeFromValueSafe(svfg, Use.Inst));
}

/// 判断某个定义节点是否是“store常量”终点
static bool isConstantStoreDefNode(const VFGNode *Node) {
    if (!Node)
        return false;
    const auto *St = SVFUtil::dyn_cast<StoreVFGNode>(Node);
    if (!St || !St->getInst())
        return false;
    const auto *SI = dyn_cast<StoreInst>(St->getInst());
    if (!SI)
        return false;
    return isa<Constant>(SI->getValueOperand());
}

/// 从store定义节点提取常量整数值
static bool getConstIntFromStoreDefNode(const VFGNode *Node, int64_t &Out) {
    if (!Node)
        return false;
    const auto *St = SVFUtil::dyn_cast<StoreVFGNode>(Node);
    if (!St || !St->getInst())
        return false;
    const auto *SI = dyn_cast<StoreInst>(St->getInst());
    if (!SI)
        return false;
    const auto *CI = dyn_cast<ConstantInt>(SI->getValueOperand());
    if (!CI)
        return false;
    Out = CI->getSExtValue();
    return true;
}

/// 区间下界收紧：交集语义下取更大的下界
static void applyLowerBoundToInterval(IntInterval16 &I, int64_t Val, bool Strict) {
    if (!I.HasLower) {
        I.HasLower = true;
        I.LowerConstKnown = true;
        I.LowerConst = Val;
        I.LowerStrict = Strict;
        return;
    }
    if (!I.LowerConstKnown) {
        I.LowerConstKnown = true;
        I.LowerConst = Val;
        I.LowerStrict = Strict;
        return;
    }
    if (Val > I.LowerConst) {
        I.LowerConst = Val;
        I.LowerStrict = Strict;
    } else if (Val == I.LowerConst) {
        // 中文注释：同值时，交集语义下更严格的下界（>）应保留。
        I.LowerStrict = I.LowerStrict || Strict;
    }
}

/// 区间上界收紧：交集语义下取更小的上界
static void applyUpperBoundToInterval(IntInterval16 &I, int64_t Val, bool Strict) {
    if (!I.HasUpper) {
        I.HasUpper = true;
        I.UpperConstKnown = true;
        I.UpperConst = Val;
        I.UpperStrict = Strict;
        return;
    }
    if (!I.UpperConstKnown) {
        I.UpperConstKnown = true;
        I.UpperConst = Val;
        I.UpperStrict = Strict;
        return;
    }
    if (Val < I.UpperConst) {
        I.UpperConst = Val;
        I.UpperStrict = Strict;
    } else if (Val == I.UpperConst) {
        // 中文注释：同值时，交集语义下更严格的上界（<）应保留。
        I.UpperStrict = I.UpperStrict || Strict;
    }
}

/// 判断区间是否矛盾为空集
static bool isBottomInterval(const IntInterval16 &I) {
    if (!(I.HasLower && I.HasUpper && I.LowerConstKnown && I.UpperConstKnown))
        return false;
    if (I.LowerConst > I.UpperConst)
        return true;
    if (I.LowerConst == I.UpperConst && (I.LowerStrict || I.UpperStrict))
        return true;
    return false;
}

/// 判断两个“常量上下界完整”的区间是否可并（重叠或相邻）
static bool canMergeIntervals(const IntInterval16 &A, const IntInterval16 &B) {
    if (!(A.HasLower && A.HasUpper && A.LowerConstKnown && A.UpperConstKnown))
        return false;
    if (!(B.HasLower && B.HasUpper && B.LowerConstKnown && B.UpperConstKnown))
        return false;
    if (A.UpperConst < B.LowerConst)
        return false;
    if (B.UpperConst < A.LowerConst)
        return false;
    if (A.UpperConst == B.LowerConst && A.UpperStrict && B.LowerStrict)
        return false;
    if (B.UpperConst == A.LowerConst && B.UpperStrict && A.LowerStrict)
        return false;
    return true;
}

/// 把两个区间做并（调用方保证二者可并）
static IntInterval16 mergeIntervals(const IntInterval16 &A, const IntInterval16 &B) {
    IntInterval16 R = A;
    // 中文注释：并集语义下下界取更小（更宽松）的那个。
    if (B.LowerConst < R.LowerConst) {
        R.LowerConst = B.LowerConst;
        R.LowerStrict = B.LowerStrict;
    } else if (B.LowerConst == R.LowerConst) {
        R.LowerStrict = R.LowerStrict && B.LowerStrict;
    }
    // 中文注释：并集语义下上界取更大（更宽松）的那个。
    if (B.UpperConst > R.UpperConst) {
        R.UpperConst = B.UpperConst;
        R.UpperStrict = B.UpperStrict;
    } else if (B.UpperConst == R.UpperConst) {
        R.UpperStrict = R.UpperStrict && B.UpperStrict;
    }
    return R;
}

/// 区间格式化，便于终端日志对照
static std::string intervalToString(const IntInterval16 &I) {
    if (I.IsBottom || isBottomInterval(I))
        return "{}";
    std::string S;
    S += (I.LowerStrict ? "(" : "[");
    if (I.HasLower && I.LowerConstKnown)
        S += std::to_string(I.LowerConst);
    else
        S += "-inf";
    S += ",";
    if (I.HasUpper && I.UpperConstKnown)
        S += std::to_string(I.UpperConst);
    else
        S += "+inf";
    S += (I.UpperStrict ? ")" : "]");
    return S;
}

/// 区间列表格式化
static std::string intervalListToString(const std::vector<IntInterval16> &Intervals) {
    if (Intervals.empty())
        return "<none>";
    std::string S;
    for (size_t I = 0; I < Intervals.size(); ++I) {
        if (I)
            S += " U ";
        S += intervalToString(Intervals[I]);
    }
    return S;
}

/// 基于“定义驱动原子 + DefPhiLink”归纳区间摘要（替代旧ConstraintAtoms/PhiIncomingFacts路径）
static IntRangeSummary16 synthesizeRangeSummaryForUse(
    IntUseKind16 UseKind, unsigned UseIndex,
    const std::vector<DefConstraintAtom16> &DefAtoms,
    const std::vector<DefPhiLink16> &DefPhiLinks, SVFG *svfg) {
    IntRangeSummary16 R;
    DenseSet<uint64_t> ConservativeIncoming;

    llvm::SmallVector<const DefConstraintAtom16 *, 32> UseAtoms;
    for (const auto &A : DefAtoms) {
        if (A.UseKind != UseKind || A.UseIndex != UseIndex)
            continue;
        UseAtoms.push_back(&A);
        ++R.AtomCount;
        if (A.OtherIsTainted)
            R.HasTaintedOtherOperand = true;
        if (A.DominatesUse && (A.IsLowerBound || A.IsUpperBound))
            ++R.DominatingBoundCount;
        const uint64_t K = (static_cast<uint64_t>(A.PhiNodeID) << 32) |
                           static_cast<uint64_t>(A.TargetIncomingDefNodeID);
        if (A.TargetIncomingTaintedNonConst || A.TargetIncomingUnknownNonConst) {
            // 中文注释：非常量incoming一旦出现，后续分级阶段按保守策略处理。
            ConservativeIncoming.insert(K);
            if (A.TargetIncomingTaintedNonConst)
                R.HasTaintedNonConstIncoming = true;
            if (A.TargetIncomingUnknownNonConst)
                R.HasUnknownNonConstIncoming = true;
        }
    }

    DenseSet<uint64_t> SeenIncoming;
    for (const auto &L : DefPhiLinks) {
        if (L.UseKind != UseKind || L.UseIndex != UseIndex)
            continue;
        for (unsigned IncomingDefID : L.IncomingDefNodeIDs) {
            const uint64_t K = (static_cast<uint64_t>(L.PhiNodeID) << 32) |
                               static_cast<uint64_t>(IncomingDefID);
            if (!SeenIncoming.insert(K).second)
                continue;
            ++R.PhiIncomingCount;

            IntInterval16 I;
            bool Known = false;
            bool HasConstStore = false;
            int64_t ConstStoreV = 0;
            if (svfg) {
                if (const VFGNode *IN = svfg->getSVFGNode(IncomingDefID)) {
                    HasConstStore = getConstIntFromStoreDefNode(IN, ConstStoreV);
                }
            }
            if (HasConstStore) {
                // 中文注释：常量重定义incoming直接形成定值区间。
                I.HasLower = I.HasUpper = true;
                I.LowerConstKnown = I.UpperConstKnown = true;
                I.LowerConst = I.UpperConst = ConstStoreV;
                I.LowerStrict = I.UpperStrict = false;
                Known = true;
            } else {
                bool HasIncomingAtom = false;
                for (const DefConstraintAtom16 *AP : UseAtoms) {
                    if (!AP)
                        continue;
                    // 中文注释：允许phi=0（跨函数参数约束）参与当前incoming区间，完成跨函数闭环叠加。
                    if (AP->PhiNodeID != L.PhiNodeID && AP->PhiNodeID != 0)
                        continue;
                    if (AP->CurrentDefNodeID != IncomingDefID)
                        continue;
                    HasIncomingAtom = true;
                    if (AP->IsLowerBound) {
                        if (AP->OtherHasConstInt) {
                            bool Strict = false;
                            if (const auto *AIC = dyn_cast_or_null<ICmpInst>(AP->CmpInst))
                                Strict = CmpInst::isStrictPredicate(AIC->getPredicate());
                            applyLowerBoundToInterval(I, AP->OtherConstSigned, Strict);
                            Known = true;
                        } else {
                            I.HasLower = true;
                            I.LowerConstKnown = false;
                            Known = true;
                        }
                    }
                    if (AP->IsUpperBound) {
                        if (AP->OtherHasConstInt) {
                            bool Strict = false;
                            if (const auto *AIC = dyn_cast_or_null<ICmpInst>(AP->CmpInst))
                                Strict = CmpInst::isStrictPredicate(AIC->getPredicate());
                            applyUpperBoundToInterval(I, AP->OtherConstSigned, Strict);
                            Known = true;
                        } else {
                            I.HasUpper = true;
                            I.UpperConstKnown = false;
                            Known = true;
                        }
                    }
                }
                if (!HasIncomingAtom)
                    Known = false;
            }

            if (Known && isBottomInterval(I))
                I.IsBottom = true;
            if (Known && !I.IsBottom) {
                R.IncomingIntervals.push_back(I);
            } else {
                ++R.UnknownIncomingCount;
                R.HasPhiIncomingWithoutConstraint = true;
            }
        }
    }

    // 中文注释：跨函数约束兜底——当没有phi链路（例如形参直接传入callee）时，
    // 按“当前定义节点”聚合约束原子生成区间，避免因无mssaphi而丢失边界信息。
    if (R.PhiIncomingCount == 0 && !UseAtoms.empty()) {
        DenseSet<unsigned> SeenDefs;
        for (const DefConstraintAtom16 *AP : UseAtoms) {
            if (!AP)
                continue;
            const unsigned DefID = AP->CurrentDefNodeID;
            if (DefID == 0 || !SeenDefs.insert(DefID).second)
                continue;

            ++R.PhiIncomingCount;
            IntInterval16 I;
            bool Known = false;
            bool HasAnyBound = false;
            for (const DefConstraintAtom16 *BP : UseAtoms) {
                if (!BP || BP->CurrentDefNodeID != DefID)
                    continue;
                if (BP->IsLowerBound) {
                    HasAnyBound = true;
                    if (BP->OtherHasConstInt) {
                        bool Strict = false;
                        if (const auto *BIC = dyn_cast_or_null<ICmpInst>(BP->CmpInst))
                            Strict = CmpInst::isStrictPredicate(BIC->getPredicate());
                        applyLowerBoundToInterval(I, BP->OtherConstSigned, Strict);
                        Known = true;
                    } else {
                        I.HasLower = true;
                        I.LowerConstKnown = false;
                        Known = true;
                    }
                }
                if (BP->IsUpperBound) {
                    HasAnyBound = true;
                    if (BP->OtherHasConstInt) {
                        bool Strict = false;
                        if (const auto *BIC = dyn_cast_or_null<ICmpInst>(BP->CmpInst))
                            Strict = CmpInst::isStrictPredicate(BIC->getPredicate());
                        applyUpperBoundToInterval(I, BP->OtherConstSigned, Strict);
                        Known = true;
                    } else {
                        I.HasUpper = true;
                        I.UpperConstKnown = false;
                        Known = true;
                    }
                }
            }

            if (Known && isBottomInterval(I))
                I.IsBottom = true;
            if (Known && !I.IsBottom) {
                R.IncomingIntervals.push_back(I);
            } else {
                if (HasAnyBound || DefID != 0) {
                    ++R.UnknownIncomingCount;
                    R.HasPhiIncomingWithoutConstraint = true;
                }
            }
        }
    }

    // 中文注释：先按下界排序，再做并集合并（仅对“常量上下界完整”区间做可并判断）。
    std::vector<IntInterval16> Sorted = R.IncomingIntervals;
    std::sort(Sorted.begin(), Sorted.end(),
              [](const IntInterval16 &A, const IntInterval16 &B) {
                  if (A.HasLower != B.HasLower)
                      return A.HasLower && !B.HasLower;
                  if (A.LowerConstKnown != B.LowerConstKnown)
                      return A.LowerConstKnown && !B.LowerConstKnown;
                  if (A.LowerConstKnown && B.LowerConstKnown) {
                      if (A.LowerConst != B.LowerConst)
                          return A.LowerConst < B.LowerConst;
                      if (A.LowerStrict != B.LowerStrict)
                          return !A.LowerStrict && B.LowerStrict;
                  }
                  return false;
              });
    for (const auto &I : Sorted) {
        if (R.UnionIntervals.empty()) {
            R.UnionIntervals.push_back(I);
            continue;
        }
        IntInterval16 &Back = R.UnionIntervals.back();
        if (canMergeIntervals(Back, I)) {
            Back = mergeIntervals(Back, I);
        } else {
            R.UnionIntervals.push_back(I);
        }
    }
    R.HasDisjointIntervals = R.UnionIntervals.size() > 1;

    // 中文注释：从并集区间生成包络上下界，供风险分级快速读取。
    if (!R.UnionIntervals.empty()) {
        R.EnvelopeHasLower = true;
        R.EnvelopeHasUpper = true;
        R.EnvelopeLowerConstKnown = true;
        R.EnvelopeUpperConstKnown = true;

        int64_t MinLower = 0, MaxUpper = 0;
        bool MinLowerStrict = false, MaxUpperStrict = false;
        bool MinLowerInit = false, MaxUpperInit = false;

        for (const auto &I : R.UnionIntervals) {
            if (!I.HasLower)
                R.EnvelopeHasLower = false;
            if (!I.HasUpper)
                R.EnvelopeHasUpper = false;
            if (!I.LowerConstKnown)
                R.EnvelopeLowerConstKnown = false;
            if (!I.UpperConstKnown)
                R.EnvelopeUpperConstKnown = false;

            if (I.HasLower && I.LowerConstKnown) {
                if (!MinLowerInit || I.LowerConst < MinLower) {
                    MinLower = I.LowerConst;
                    MinLowerStrict = I.LowerStrict;
                    MinLowerInit = true;
                } else if (I.LowerConst == MinLower) {
                    // 中文注释：包络下界取更宽松的闭区间。
                    MinLowerStrict = MinLowerStrict && I.LowerStrict;
                }
            }
            if (I.HasUpper && I.UpperConstKnown) {
                if (!MaxUpperInit || I.UpperConst > MaxUpper) {
                    MaxUpper = I.UpperConst;
                    MaxUpperStrict = I.UpperStrict;
                    MaxUpperInit = true;
                } else if (I.UpperConst == MaxUpper) {
                    // 中文注释：包络上界取更宽松的闭区间。
                    MaxUpperStrict = MaxUpperStrict && I.UpperStrict;
                }
            }
        }

        if (R.EnvelopeHasLower && R.EnvelopeLowerConstKnown && MinLowerInit) {
            R.EnvelopeLowerConst = MinLower;
            R.EnvelopeLowerStrict = MinLowerStrict;
        }
        if (R.EnvelopeHasUpper && R.EnvelopeUpperConstKnown && MaxUpperInit) {
            R.EnvelopeUpperConst = MaxUpper;
            R.EnvelopeUpperStrict = MaxUpperStrict;
        }
    }

    R.HasLowerBound = R.EnvelopeHasLower;
    R.HasUpperBound = R.EnvelopeHasUpper;
    R.LowerBoundFromConst = R.EnvelopeHasLower && R.EnvelopeLowerConstKnown;
    R.UpperBoundFromConst = R.EnvelopeHasUpper && R.EnvelopeUpperConstKnown;
    if (R.LowerBoundFromConst) {
        if (R.EnvelopeLowerConst > 0)
            R.LowerBoundNonNegative = true;
        else if (R.EnvelopeLowerConst == 0)
            // 中文注释：无论是[0,...)还是(0,...)，都能保证取值非负。
            R.LowerBoundNonNegative = true;
    }
    R.HasStableBoundPair =
        R.HasLowerBound && R.HasUpperBound && R.UnknownIncomingCount == 0;
    R.HasOnlyWeakBounds =
        (R.HasLowerBound || R.HasUpperBound) && !R.HasStableBoundPair;
    R.ConservativeIncomingCount = ConservativeIncoming.size();

    return R;
}

/// 收集use值流上的整数溢出语义特征（SVFG后向遍历）
static IntOverflowSemantic16 analyzeOverflowSemanticForUse(
    const IntTaintUseInfo16 &Use, SVFG *svfg, const DenseSet<unsigned> &TaintedIntSVFNodes) {
    IntOverflowSemantic16 S;
    if (!svfg)
        return S;

    llvm::SmallVector<const VFGNode *, 4> Starts;
    collectUseStartNodes(Use, svfg, Starts);
    if (Starts.empty())
        return S;

    std::queue<std::pair<const VFGNode *, unsigned>> Q;
    DenseMap<unsigned, unsigned> SeenDepth;
    for (const VFGNode *N : Starts) {
        Q.push({N, 0});
        SeenDepth[N->getId()] = 0;
    }

    bool SeenSignedCmp = false, SeenUnsignedCmp = false;
    bool SeenSExt = false, SeenZExt = false;
    bool SeenSignedArith = false, SeenUnsignedArith = false;
    const unsigned MaxNodes = 3000;
    const unsigned MaxDepth = 48;
    unsigned Visited = 0;
    while (!Q.empty() && Visited < MaxNodes) {
        const VFGNode *Cur = Q.front().first;
        const unsigned Depth = Q.front().second;
        Q.pop();
        ++Visited;
        if (!Cur)
            continue;

        const bool IsTaintedNode =
            TaintedIntSVFNodes.find(Cur->getId()) != TaintedIntSVFNodes.end();
        if (Depth > 0 && !IsTaintedNode)
            continue;

        const auto *I = dyn_cast_or_null<Instruction>(getNodeValue(Cur));
        if (I) {
            ++S.SemanticNodeCount;
            if (const auto *CI = dyn_cast<CastInst>(I)) {
                if (I->getOpcode() == Instruction::Trunc)
                    S.HasTrunc = true;
                if (I->getOpcode() == Instruction::SExt)
                    SeenSExt = true;
                if (I->getOpcode() == Instruction::ZExt)
                    SeenZExt = true;
                if (CI->getSrcTy()->isIntOrIntVectorTy() &&
                    CI->getDestTy()->isIntOrIntVectorTy() &&
                    CI->getSrcTy()->getScalarSizeInBits() >
                        CI->getDestTy()->getScalarSizeInBits()) {
                    S.HasNarrowingCast = true;
                }
            }
            if (const auto *IC = dyn_cast<ICmpInst>(I)) {
                switch (IC->getPredicate()) {
                    case CmpInst::ICMP_SLT:
                    case CmpInst::ICMP_SLE:
                    case CmpInst::ICMP_SGT:
                    case CmpInst::ICMP_SGE:
                        SeenSignedCmp = true;
                        break;
                    case CmpInst::ICMP_ULT:
                    case CmpInst::ICMP_ULE:
                    case CmpInst::ICMP_UGT:
                    case CmpInst::ICMP_UGE:
                        SeenUnsignedCmp = true;
                        break;
                    default:
                        break;
                }
            }
            if (const auto *BO = dyn_cast<BinaryOperator>(I)) {
                switch (BO->getOpcode()) {
                    case Instruction::Mul:
                        S.HasMul = true;
                        break;
                    case Instruction::Shl:
                        S.HasShl = true;
                        break;
                    case Instruction::Sub:
                        S.HasSub = true;
                        break;
                    case Instruction::Add:
                        S.HasAdd = true;
                        break;
                    case Instruction::AShr:
                    case Instruction::SDiv:
                    case Instruction::SRem:
                        SeenSignedArith = true;
                        break;
                    case Instruction::LShr:
                    case Instruction::UDiv:
                    case Instruction::URem:
                        SeenUnsignedArith = true;
                        break;
                    default:
                        break;
                }
            }
        }

        if (Depth >= MaxDepth)
            continue;
        for (auto It = Cur->InEdgeBegin(), Eit = Cur->InEdgeEnd(); It != Eit; ++It) {
            const VFGNode *Src = (*It)->getSrcNode();
            if (!Src)
                continue;
            auto SeenIt = SeenDepth.find(Src->getId());
            if (SeenIt != SeenDepth.end() && SeenIt->second <= Depth + 1)
                continue;
            SeenDepth[Src->getId()] = Depth + 1;
            Q.push({Src, Depth + 1});
        }
    }

    // 中文注释：符号语义混用可来自比较谓词混用，也可来自sext/zext并存。
    S.HasSignMix = (SeenSignedCmp && SeenUnsignedCmp) || (SeenSExt && SeenZExt) ||
                   ((SeenSignedCmp || SeenSExt || SeenSignedArith) &&
                    (SeenUnsignedCmp || SeenZExt || SeenUnsignedArith));
    // 中文注释：若use参数语义应为无符号长度/大小，但值流体现了有符号语义，则单独记录混用特征。
    if (Use.ExpectedUnsigned &&
        (SeenSignedCmp || SeenSExt || SeenSignedArith)) {
        S.HasSignedToUnsignedSinkMix = true;
    }
    return S;
}

/// 统一接口：语义层是否存在核心整数溢出风险特征
static bool hasCoreSemanticOverflowRisk(const IntOverflowSemantic16 &Semantic) {
    return Semantic.HasTrunc || Semantic.HasNarrowingCast || Semantic.HasSignMix ||
           Semantic.HasSignedToUnsignedSinkMix || Semantic.HasMul || Semantic.HasShl;
}

/// 统一接口：mul/shl 在“缺上界”下是否构成风险特征
static bool hasMulOrShlNoUpperBoundRisk(const IntRangeSummary16 &Range,
                                        const IntOverflowSemantic16 &Semantic) {
    return (Semantic.HasMul || Semantic.HasShl) && !Range.HasUpperBound;
}

/// 统一接口：按当前特征生成次级源升级原因掩码
static uint32_t buildPromoteReasonMaskForUse(const IntTaintUseInfo16 &UseInfo,
                                             const IntRangeSummary16 &Range,
                                             const IntOverflowSemantic16 &Semantic,
                                             bool HasNonNegativeGuard) {
    uint32_t PromoteMask = static_cast<uint32_t>(PromoteReason16::None);
    if (UseInfo.IsRecvLikeSource && !HasNonNegativeGuard) {
        PromoteMask |= static_cast<uint32_t>(PromoteReason16::MissingNonNegativeGuard);
    }
    if (Semantic.HasTrunc || Semantic.HasNarrowingCast) {
        PromoteMask |= static_cast<uint32_t>(PromoteReason16::HasTruncOrNarrow);
    }
    if (hasMulOrShlNoUpperBoundRisk(Range, Semantic)) {
        PromoteMask |= static_cast<uint32_t>(PromoteReason16::HasMulOrShlNoUpperBound);
    }
    if (Semantic.HasSignMix) {
        PromoteMask |= static_cast<uint32_t>(PromoteReason16::SignMix);
    }
    if (Semantic.HasSignedToUnsignedSinkMix) {
        PromoteMask |= static_cast<uint32_t>(PromoteReason16::SignMix);
    }
    return PromoteMask;
}

/// 统一接口：recv-like use 的“非负约束”近似判定（当前版本）
static bool analyzeRecvNonNegativeGuardForUseApprox(const IntRangeSummary16 &Range) {
    // TODO(规则16-recv-nonneg-path): 这里是近似判定，后续需实现“专门的recv非负约束路径分析函数”。
    // TODO(规则16-recv-nonneg-path): 目标是在SVFG主导下回溯recv返回值，并结合CFG支配关系判断`ret >= 0`
    // TODO(规则16-recv-nonneg-path): 是否在到达当前use的所有可行路径上成立。
    return Range.HasLowerBound && Range.LowerBoundNonNegative &&
           Range.DominatingBoundCount > 0;
}

/// 统一接口：可被“明确上下界”消解的语义风险集合
static bool hasBoundMitigableSemanticRisk(const IntOverflowSemantic16 &Semantic) {
    return Semantic.HasSignMix || Semantic.HasSignedToUnsignedSinkMix ||
           Semantic.HasMul || Semantic.HasShl;
}

/// 统一接口：判断是否形成“明确且可用”的上下界约束
static bool isStrongBoundMitigationForUse(const IntTaintUseInfo16 &Use,
                                          const IntRangeSummary16 &Range) {
    (void)Use;
    // 中文注释：MVP版本要求上下界都存在且下界非负，避免误把弱约束当作消解证据。
    if (!Range.HasLowerBound || !Range.HasUpperBound)
        return false;
    if (!Range.LowerBoundNonNegative)
        return false;
    // 中文注释：上下界必须是常量，才能可靠消解符号混用类语义风险。
    if (!Range.EnvelopeLowerConstKnown || !Range.EnvelopeUpperConstKnown)
        return false;
    // 中文注释：边界跨度过大时不做语义风险消解，避免把“宽区间”误当安全区间。
    if (Range.EnvelopeUpperConst < Range.EnvelopeLowerConst)
        return false;
    if (Range.EnvelopeUpperConst - Range.EnvelopeLowerConst > 4096)
        return false;
    // 中文注释：存在非常量incoming时禁止“强边界消解”，避免把不确定分支误当安全。
    if (Range.HasTaintedNonConstIncoming || Range.HasUnknownNonConstIncoming)
        return false;
    if (Range.HasOnlyWeakBounds || Range.HasPhiIncomingWithoutConstraint ||
        Range.HasTaintedOtherOperand)
        return false;
    // 中文注释：定义驱动+phi场景下，成对稳定边界可以替代“两个支配约束”的刚性要求。
    if (Range.HasStableBoundPair)
        return true;
    return Range.DominatingBoundCount >= 2;
}

/// 基于区间与语义特征做综合风险分级
static IntRiskSummary16 gradeRiskForUse(const IntTaintUseInfo16 &Use,
                                        const IntRangeSummary16 &Range,
                                        const IntOverflowSemantic16 &Semantic) {
    IntRiskSummary16 R;
    R.AtomCount = Range.AtomCount;
    R.PhiIncomingCount = Range.PhiIncomingCount;
    const bool ConservativeNonConstIncoming =
        Range.HasTaintedNonConstIncoming || Range.HasUnknownNonConstIncoming;

    // TODO(规则16-risk-grading): 当前风险分级仍是MVP启发式规则。
    // TODO(规则16-risk-grading): 后续需要结合“源等级/调用上下文/约束强度”重构为可配置评分模型。
    // TODO(规则16-risk-grading): 重构后应复用统一特征接口，避免分散逻辑导致不可维护。
    // 中文注释：区间风险判定以“缺上界/缺下界/phi分支缺约束/仅弱边界”为核心。
    R.HasRangeRisk = !Range.HasUpperBound || !Range.HasLowerBound ||
                     Range.HasPhiIncomingWithoutConstraint || Range.HasOnlyWeakBounds ||
                     Range.HasTaintedOtherOperand || ConservativeNonConstIncoming;
    // 中文注释：语义风险以截断、符号混用、乘法/位移为主。
    const bool RawSemanticRisk = hasCoreSemanticOverflowRisk(Semantic);
    const bool StrongBoundMitigation = isStrongBoundMitigationForUse(Use, Range);
    if (StrongBoundMitigation && hasBoundMitigableSemanticRisk(Semantic) &&
        !Semantic.HasTrunc && !Semantic.HasNarrowingCast) {
        // 中文注释：当边界足够明确时，消解“符号混用/乘法/位移”类风险，降低误报。
        R.HasSemanticRisk = false;
    } else {
        R.HasSemanticRisk = RawSemanticRisk;
    }

    if (R.HasRangeRisk && R.HasSemanticRisk) {
        R.FinalLevel = ConstraintStrength16::Strong;
        R.Reason = "range-risk+semantic-risk";
    } else if (R.HasRangeRisk || R.HasSemanticRisk) {
        R.FinalLevel = ConstraintStrength16::Medium;
        R.Reason = R.HasRangeRisk ? "range-risk" : "semantic-risk";
    } else if (StrongBoundMitigation && hasBoundMitigableSemanticRisk(Semantic)) {
        R.FinalLevel = ConstraintStrength16::None;
        R.Reason = "mitigated-by-strong-bounds";
    } else if (Range.DominatingBoundCount > 0 && Range.HasStableBoundPair) {
        R.FinalLevel = ConstraintStrength16::None;
        R.Reason = "stable-bounds";
    } else {
        R.FinalLevel = ConstraintStrength16::Weak;
        R.Reason = "insufficient-evidence";
    }
    if (ConservativeNonConstIncoming) {
        if (!R.Reason.empty())
            R.Reason += "+";
        R.Reason += "conservative-nonconst-incoming";
    }
    return R;
}

void DPPRule16G::Rule1Init() {
    LLVM_DEBUG(dbgs() << "Initializing Rule 1\n");

    // clear any SVF nodes from the dataset
    InputSVFGNodes.clear();
    TaintedSVFNodes.clear();
    UnsafeSVFNodes.clear();

    // clear and obtain input functions
    InputFunctions.clear();

    auto IF = DPP::getInputLibFunctions();
    for(auto item: IF) {
        //todo: marking the return type as input dependent
        InputFunction16 Func = {StringRef(item->c_str()), 0, false};
        InputFunctions.try_emplace(Func.name, &Func);
    }
}


bool DPPRule16G::isInputReadingFunction(StringRef funcName) {
    if (InputFunctions.find(funcName) != InputFunctions.end())
        return true;
    return false;
}

unsigned int DPPRule16G::getInputArgStart(StringRef funcName) {
    return InputFunctions.lookup(funcName)->inputArgStart;
}

const VFGNode* DPPRule16G::getVFGNodeFromValue(PAG *pag, SVFG *svfg, const Value *val) {
    if (val == nullptr) {
        errs() << "\n\n\n\n\n=========VALNULL=============\n\n\n\n";
    }
    NodeID ptr = pag->getValueNode(val);
    if(ptr!= pag->getBlkPtr() && ptr!= pag->getNullPtr()) {
        PAGNode* pNode = pag->getPAGNode(ptr);
        const VFGNode* vNode = svfg->getDefSVFGNode(pNode);
        return vNode;
    }
    //PAGNode* pNode = pag->getPAGNode(pag->getValueNode(val));
    //const VFGNode* vNode = svfg->getDefSVFGNode(pNode);
    return nullptr;
}

DenseSet<SVF::PAGNode *> DPPRule16G::getPointedObjectsByPtr(const Value *Ptr, SVFG *svfg) {
    DenseSet<SVF::PAGNode *> pointsToObjects;
    // get the points-to set
    NodeID pNodeId = svfg->getPAG()->getValueNode(Ptr);
    const NodeBS& pts = svfg->getPTA()->getPts(pNodeId);
    for (unsigned int pt : pts)
    {
        if (!svfg->getPAG()->hasGNode(pt))
            continue;

        PAGNode* targetObj = svfg->getPAG()->getPAGNode(pt);
        if(targetObj->hasValue())
        {
            LLVM_DEBUG(dbgs() << *targetObj << "\n");
            pointsToObjects.insert(targetObj);
        }
    }
    return pointsToObjects;
}

/*!
 * This function traverse the SVF graph and collect taint list
 * by following nodes that are dependent on user input相当于考虑分配、ldr、str和函数传播
 */
void DPPRule16G::updateTaintList(SVFG *svfg, const VFGNode* arg_vNode) {

    if (TaintedSVFNodes.find(arg_vNode->getId()) != TaintedSVFNodes.end())
        return;

    FIFOWorkList<const VFGNode*> worklist;
    //Set<const VFGNode*> visited;

    worklist.push(arg_vNode);
    //visited.insert(arg_vNode);

    /// Traverse along VFG
    while (!worklist.empty())
    {
        const VFGNode* vNode = worklist.pop();//arg_vNode
        LLVM_DEBUG(dbgs() << "TAINTING: " << *vNode << "\n");
        //errs() << "TAINTING: " << *vNode << "\n";

        TaintedSVFNodes.insert(vNode->getId());

        // if an allocation site is found, then propagate the input dependency to all successor nodes
        if (vNode->getNodeKind() == VFGNode::VFGNodeK::Addr) {//addr就是分配，分配污染了，则后续节点都污染，然后确定污染的分配是否有界
            UnsafeSVFNodes.insert(vNode->getId());
        }

        for (auto it = vNode->OutEdgeBegin(), eit = vNode->OutEdgeEnd(); it != eit; ++it) {
            VFGEdge *edge = *it;
            VFGNode *dstNode = edge->getDstNode();

            //if (visited.find(dstNode) == visited.end()) {
            if (TaintedSVFNodes.find(dstNode->getId()) == TaintedSVFNodes.end()) {
                worklist.push(dstNode);
                //visited.insert(dstNode);
            }
        }

        if (vNode->getNodeKind() == VFGNode::VFGNodeK::Load) {
            if(const auto *LdVFG = SVFUtil::dyn_cast<LoadVFGNode>(vNode)) {
                if (LdVFG->getInst() != nullptr) {
                    if(const auto *LI = SVFUtil::dyn_cast<LoadInst>(LdVFG->getInst())) {
                        // we know the instruction is load, so get the first operand读取节点九江污点传到第一个参数
                        auto Operand1 = LI->getOperand(0);

                        /// get objects pointed by the operand and taint the objects and their successorsldr是内存对象，一定有指针
                        auto objPointsToSet = getPointedObjectsByPtr(Operand1, svfg);
                        //errs() << "printing pointed objects...\n";
                        for (auto Item: objPointsToSet) {
                            const VFGNode *objVFGNode = getVFGNodeFromValue(svfg->getPAG(), svfg, Item->getValue());
                            //errs() << "\n get_vfg cw17 " << *objVFGNode << "\n";
                            if (TaintedSVFNodes.find(objVFGNode->getId()) == TaintedSVFNodes.end()) {
                                //errs() << *objVFGNode << "\n";
                                worklist.push(objVFGNode);
                                //visited.insert(objVFGNode);
                            }
                        }
                        //errs() << "end printing pointed objects...\n";
                    }
                }
            }
        }

        // if the VFG node is a store and if the first param is stored on the second param of a store instruction,
        // then include the second param as well.储存str是传到第二个参数
        if (vNode->getNodeKind() == VFGNode::VFGNodeK::Store) {
            if(const auto *StVFG = SVFUtil::dyn_cast<StoreVFGNode>(vNode)) {
                if (StVFG->getInst() != nullptr) {
                    //errs() << *StVFG->getInst() << "\n";
                    if(const auto *SI = SVFUtil::dyn_cast<StoreInst>(StVFG->getInst())) {
                        // we know the instruction is store, so get the second operand
                        auto Operand2 = SI->getOperand(1);

                        /// get objects pointed by the operand and taint the objects and their successors
                        auto objPointsToSet = getPointedObjectsByPtr(Operand2, svfg);
                        //errs() << "printing pointed objects...\n";
                        for (auto Item: objPointsToSet) {
                            const VFGNode *objVFGNode = getVFGNodeFromValue(svfg->getPAG(), svfg, Item->getValue());
                            //errs() << "\n get_vfg cw18 " << *objVFGNode << "\n";
                            if (TaintedSVFNodes.find(objVFGNode->getId()) == TaintedSVFNodes.end()) {
                                //errs() << *objVFGNode << "\n";
                                worklist.push(objVFGNode);
                                //visited.insert(objVFGNode);
                            }
                        }

                        /// may not need it as this comes as a child node of the points-to object指向对象的子节点，要取祖先节点比较参数2
                        // fetch the predecessor nodes and compare the operand2
                        for (auto it = vNode->InEdgeBegin(), eit = vNode->InEdgeEnd(); it != eit; ++it) {
                            VFGEdge *edge = *it;

                            // if storing to a variable indirectly, discard it for now如果是间接储存变量，则抛弃。可以考虑间接储存
                            // todo: visit here to think about the indirect store间接储存是一个指针不是直接指向原生对象的储存方法，比如int y；int *p=&y；*p=10; 以及别名指针结构体成员的访问，如函数传参结构体的成员访问
                            if (edge->isIndirectVFGEdge())//[StoreSVFGNode] → [Obj(y)]：store 的目标是通过指针解引用得到的内存对象（这里是 y），因此这是间接存储边
                                continue;

                            VFGNode *predNode = edge->getSrcNode();

                            // no need to consider the already visited one
                            //if (visited.find(predNode) == visited.end()) {刚才访问的
                            if (TaintedSVFNodes.find(predNode->getId()) == TaintedSVFNodes.end()) {
                                // Only considering the statement nodes就是普通指令call load store ret 等
                                // todo: revisit here to consider other nodes such as memory region and params含有指针分析结果的objpn等，间接ldr和str。params实参和返回值节点（这个传播是函数内的，ret传播应该在这个外层设计？）
                                if(auto *Smt = SVFUtil::dyn_cast<StmtVFGNode>(predNode)) {
                                    // Insert this node if the following is true, i.e.,
                                    // user dependent variable is being stored in operand2
                                    if (Smt->getInst() == Operand2) {
                                        worklist.push(Smt);
                                        //visited.insert(Smt);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // 函数传入污点参数
        /// to handle when a tainted parameter passed to an argument of a function (direct or indirect)
        if (vNode->getNodeKind() == VFGNode::VFGNodeK::AParm) {
            if(const auto *APVFG = SVFUtil::dyn_cast<ActualParmVFGNode>(vNode)) {
                if (APVFG->getParam() != nullptr && APVFG->getParam()->hasValue()) {
                    /// convert callsite into its call instruction to get the operand number that matches with the
                    /// value of the ActualParamVFGNode
                    //errs() << "Inside ActualParamNode\n";
                    //errs() << *APVFG << "\n";遍历所有参数
                    if(const auto *CSI = SVFUtil::dyn_cast<CallInst>(APVFG->getCallSite()->getCallSite())) {
                        //errs() << "Inside Call Site\n";
                        //errs() << "Call Site = " << *APVFG->getCallSite() << "\n";
                        //errs() << "Param = " << *APVFG->getParam()->getValue() << "\n";
                        for (auto Arg = CSI->arg_begin(); Arg != CSI->arg_end(); Arg++) {
                            //errs() << "Arg = " << *Arg->get() << "\n";
                            /// if the operand number of the callsite and the Actual Param matches
                            if (Arg->get() == APVFG->getParam()->getValue()) {
                                /// handle when invokes an indirect call
                                if (APVFG->getCallSite()->isIndirectCall()) {
                                    /// PTA may fail to resolve some indirect calls; skip if none were found
                                    if (!svfg->getPTA()->hasIndCSCallees(APVFG->getCallSite()))
                                        continue;

                                    /// get all the indirect callee functions获得所有间接会被调用函数
                                    auto IndFuncSet = svfg->getPTA()->getIndCSCallees(APVFG->getCallSite());

                                    /// skips if a function is library or llvm intrinsic function
                                    for (auto IndFunc: IndFuncSet) {
                                        if (IndFunc->isDeclaration() || IndFunc->isIntrinsic())
                                            continue;



                                        /// get the correct argument from the called function by checking if the
                                        /// argument number of the callee function and the argument number of the
                                        /// callsite match. If so, taint the argument of the callee function by
                                        /// inserting it in the worklist
                                        auto llvmFunc = IndFunc->getLLVMFun();
                                        //errs() << *llvmFunc << "\n";
                                        for (auto callee_arg=llvmFunc->arg_begin(); callee_arg != llvmFunc->arg_end(); callee_arg++) {
                                            if (callee_arg->getArgNo() == Arg->getOperandNo()) {
                                                const VFGNode *argVFGNode = getVFGNodeFromValue(svfg->getPAG(), svfg, callee_arg);
                                                if (TaintedSVFNodes.find(argVFGNode->getId()) == TaintedSVFNodes.end()) {
                                                    worklist.push(argVFGNode);
                                                }
                                                break; // since one ActualParamVFG matches with one argument, no need to go further
                                            }
                                        }
                                    }
                                }
                                    /// handles when invokes a direct call
                                else {//直接调用
                                    PTACallGraph::FunctionSet DirCallees;
                                    svfg->getCallGraph()->getCallees(APVFG->getCallSite(), DirCallees);

                                    for (auto DirFunc : DirCallees) {
                                        if (DirFunc->isDeclaration() || DirFunc->isIntrinsic())
                                            continue;

                                        /// get the correct argument from the called function by checking if the
                                        /// argument number of the callee function and the argument number of the
                                        /// callsite match. If so, taint the argument of the callee function by
                                        /// inserting it in the worklist
                                        auto llvmFunc = DirFunc->getLLVMFun();
                                        for (auto callee_arg=llvmFunc->arg_begin(); callee_arg != llvmFunc->arg_end(); callee_arg++) {
                                            if (callee_arg->getArgNo() == Arg->getOperandNo()) {
                                                const VFGNode *argVFGNode = getVFGNodeFromValue(svfg->getPAG(), svfg, callee_arg);
                                                if (TaintedSVFNodes.find(argVFGNode->getId()) == TaintedSVFNodes.end()) {
                                                    worklist.push(argVFGNode);
                                                }

                                                break; // since one ActualParamVFG matches with one argument, no need to go further
                                            }
                                        }
                                    }
                                }
                                break; // no need to check further because one actual param matches with one callsite arg
                            }
                        }
                    }
                }
            }
        }
    }
}

DPPRule16G::Result DPPRule16G::run(Module &M, AnalysisManager<Module> &AM) {
    Result Result{};
    // 中文注释：整数污点集合（MVP阶段）
    DenseSet<unsigned> TaintedIntSVFNodesLocal;
    DenseSet<unsigned> TaintedCmpSVFNodesLocal;
    DenseSet<const Value *> TaintedIntValuesLocal;
    DenseMap<const Value *, unsigned> TaintedIntSourceNodeID;
    DenseMap<const Value *, IntSourceMetaLocal16> TaintedIntSourceMeta;
    // 中文注释：前向传播时记录“节点/值 -> 当前定义store节点”的绑定关系。
    DenseMap<unsigned, SmallVector<unsigned, 4>> NodeToDefNodeIDs;
    DenseMap<const Value *, SmallVector<unsigned, 4>> ValueToDefNodeIDs;
    DenseMap<unsigned, bool> DefNodeIsParamTransfer;
    DenseSet<uint64_t> VisitedNodeDefPairs;

    using std::chrono::high_resolution_clock;
    using std::chrono::duration;
    duration<double, std::milli> runtime_ms;

    auto R = AM.getResult<SVFInitPass>(M);

    PAG *pag = R.SVFParams.pag;
    PTACallGraph *CallGraph = R.SVFParams.CallGraph;
    SVFG *svfg = R.SVFParams.svfg;

    auto t1 = high_resolution_clock::now();

    Rule1Init();

    LLVM_DEBUG(dbgs() << "Rule1 initialization done...\n");
    //errs() << "Rule1 initialization done...\n";
    svfg->dump("test.svfg", false);
    //svfg->dump("/home/salman/DPP/dpp-data/current.svfg", false);


    /// construct the ICFG graph to get the compare instructions to approximate whether
    /// a variable or memory allocation is bounded or not
    ICFG *icfg = pag->getICFG();
    //icfg->dump("/home/salman/DPP/data/rules-minimal/figure/figure2.icfg", true);

    LLVM_DEBUG(dbgs() << "First node = " << *icfg->begin()->second << "\n");
    LLVM_DEBUG(dbgs() << "Total nodes = " << icfg->getTotalNodeNum() << "\n");

    /// get the entry block using global block node, the entry block is the parent of global block
    /// the entry block function is the main function污染主函数的参数
    auto gBN = icfg->getGlobalBlockNode();
    ICFGNode *entryBlock = nullptr;
    for (auto it = gBN->InEdgeBegin(), eit = gBN->InEdgeEnd(); it != eit; ++it) {
        ICFGEdge *edge = *it;
        entryBlock = edge->getSrcNode();
        break;
    }

    if (entryBlock && entryBlock->getFun()) {
        auto mainFunc = entryBlock->getFun()->getLLVMFun();
        /// tainting argument of main function
        if (mainFunc) {
            if (isInputReadingFunction(mainFunc->getName())) {
                LLVM_DEBUG(dbgs() << "Tainting main function = " << mainFunc->getName() << "...\n");
                for (auto Arg = mainFunc->arg_begin(); Arg != mainFunc->arg_end(); ++Arg) {
                    //errs() << *Arg << "\n";
                    if (auto *ArgVal = dyn_cast<Value>(Arg)) {
                        //errs() << "Arg value = " << *ArgVal << "\n";这里会怎么处理argc和argv？
                        const VFGNode *vfgNode = getVFGNodeFromValue(pag, svfg, ArgVal);
                        //errs() << "\n get_vfg cw20 " << *vfgNode << "\n";
                        updateTaintList(svfg, vfgNode);
                    }
                }
            }
        }
    }

    LLVM_DEBUG(dbgs() << "Tainting parameters of other functions...\n");

    //NodeSet alreadyTaintedObjVFGNode;

    /// Filter input reading functions, and mark the nodes dependent on input reading functions
    for (const CallBlockNode *CS: pag->getCallSiteSet()) {
        /// get the names of the calle functions to filter input functions
        PTACallGraph::FunctionSet callees;
        CallGraph->getCallees(CS, callees);
        for (auto func: callees) {
            //errs() << func->getName() << "\n";
            if (isInputReadingFunction(func->getName())) {
                LLVM_DEBUG(dbgs() << func->getName() << "\n");
                //errs() << "Function = " << func->getName() << "\n";

                unsigned int paramIndex = 0;
                for (auto P: CS->getActualParms()) {
                    LLVM_DEBUG(dbgs() << "Param " << paramIndex << ": " << *P << "\n");
                    //errs() << "Param " << paramIndex << ": " << *P << "\n";
                    paramIndex++;

                    /// skip dummy pag nodes
                    if (!P->hasValue())
                        continue;

                    /// skip constant type parameter
                    if (SVFUtil::isa<Constant>(P->getValue())) {
                        continue;
                    }

                    /// skip a constant getelemptr that is deduced from constants, e.g., getelemetptr str_0, 0, 0
                    if (DPP::isConstantGetElemInst(P->getValue())) {
                        continue;
                    }
                    //只要非常数，输入函数的参数均是污点，找到其def，实际上应该找到的是目标对象，源对象则不应该加入，然后要对比len和其定义。
                    LLVM_DEBUG(dbgs() << "Param SVFGNode ID = " << *svfg->getDefSVFGNode(P) << "\n");

                    /// update the taint list with all successors starting from the svf node of param P
                    updateTaintList(svfg, svfg->getDefSVFGNode(P));

                    /// get objects pointed by the operand and taint the objects and their successors这个承接外部输入的指针指向的所有对象都加入污点
                    auto objPointsToSet = getPointedObjectsByPtr(P->getValue(), svfg);
                    for (auto Item: objPointsToSet) {
                        const VFGNode *objVFGNode = getVFGNodeFromValue(pag, svfg, Item->getValue());
                        //errs() << "\n get_vfg cw1 " << *objVFGNode << "\n";
                        if (TaintedSVFNodes.find(objVFGNode->getId()) == TaintedSVFNodes.end()) {
                            updateTaintList(svfg, objVFGNode);
                            //alreadyTaintedObjVFGNode.insert(objVFGNode->getId());
                            Result.TaintedSVFObjNodes.insert(objVFGNode->getId());
                        }
                    }
                }
                LLVM_DEBUG(dbgs() << "----------------------------------------------------\n");
            }
        }
    }

    //return Result;

    /// Taint call instructions that have one or more tainted parameters调用函数的污点传播，有参数被污染，且？返回值返回污点
    /// propagate the taints through the return value of the call instructions意思是函数中有memcpy，则其返回值传播污点？
    for (auto SV = svfg->begin(); SV != svfg->end(); ++SV) {
        VFGNode *V = SV->second;
        //errs() << *SV->second << "\n";
        if (auto *ARV = SVFUtil::dyn_cast<ActualRetVFGNode>(V)) {//如果转换vfg节点为ret节点成功
            if (TaintedSVFNodes.find(ARV->getId()) != TaintedSVFNodes.end()) {
                /// just to make sure the taints get propagated当前节点已污染且不是最后一个？？为什么，总有最后一个的情况吧？可能意思是和上一个节点不同
                updateTaintList(svfg, ARV);
                continue;
            }
            //errs() << *ARV->getCallSite()->getCallSite() << "\n";

            /// to tackle memory store operations处理内存储存库函数
            if (const auto *CI = SVFUtil::dyn_cast<CallInst>(ARV->getCallSite()->getCallSite())) {// 返回函数被调用所在的函数
                //errs() << *CI << "\n";
                if (CI->getCalledFunction() != nullptr && CI->getCalledFunction()->hasName()) {
                    //errs() << CI->getCalledFunction()->getName() << "\n";
                    if (CI->getCalledFunction()->getName().contains("memcpy") ||//如果一个函数调用的函数名称包含库函数
                        CI->getCalledFunction()->getName().contains("strcpy") ||
                        CI->getCalledFunction()->getName().contains("strncpy") ||
                        CI->getCalledFunction()->getName().contains("snprintf")) {
                        //errs() << *CI << "\n";
                        //errs() << "ALL " << CI->getCalledFunction()->getName() << "\n";

                        auto Operand2Arg = 1;//第2个参数是污点源
                        if (CI->getCalledFunction()->getName().contains("snprintf"))
                            Operand2Arg = 2;//第3个参数是污点源

                        auto Operand1 = CI->getOperand(0);//调用库函数的函数？第一个操作数是dst
                        auto Operand2 = CI->getOperand(Operand2Arg);//src
                        //这怎么能确定调用库函数的函数的第一个参数就是库函数第一个参数
                        /// skip constant type parameter
                        if (!SVFUtil::isa<Constant>(Operand2)) {

                            /// get objects pointed by the operand and taint the objects and their successors
                            const VFGNode *objVFGNode2 = getVFGNodeFromValue(svfg->getPAG(), svfg, Operand2);
                            //errs() << "\n get_vfg cw2 " << *objVFGNode2 << "\n";
                            if (TaintedSVFNodes.find(objVFGNode2->getId()) != TaintedSVFNodes.end()) {//src是污点
                                //errs() << *objVFGNode << "\n";
                                const VFGNode *objVFGNode1 = getVFGNodeFromValue(svfg->getPAG(), svfg, Operand1);
                                //errs() << "\n get_vfg cw3 " << *objVFGNode1 << "\n";
                                updateTaintList(svfg, objVFGNode1);//将dst变为污点
                                auto objPointsToSet = getPointedObjectsByPtr(Operand1, svfg);
                                for (auto Item: objPointsToSet) {//这个是找到指针指向的所有对象都加入污染集合
                                    if (Item->hasValue()) {
                                        const VFGNode *objVFGNode5 = getVFGNodeFromValue(svfg->getPAG(), svfg,
                                                                                         Item->getValue());
                                        //errs() << "\n get_vfg cw4 " << *objVFGNode5 << "\n";
                                        updateTaintList(svfg, objVFGNode5);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            /// check if a call instruction has one or more tainted params
            /// if so, taint the return value of the call instruction这个是普通的函数
            bool RetSVFGTainted = false;
            for (auto P: ARV->getCallSite()->getActualParms()) {//从ret节点获取调用位置，获取调用的参数
                /// skip dummy pag nodes
                if (!P->hasValue())
                    continue;

                /// skip constant type parameter
                if (SVFUtil::isa<Constant>(P->getValue())) {
                    continue;
                }

                /// skip a constant getelemptr that is deduced from constants, e.g., getelemetptr str_0, 0, 0
                if (DPP::isConstantGetElemInst(P->getValue())) {
                    continue;
                }
                auto P_SVF = svfg->getDefSVFGNode(P);
                if (TaintedSVFNodes.find(P_SVF->getId()) != TaintedSVFNodes.end()) {
                    //errs() << "Param: " << *P_SVF << "\n";
                    RetSVFGTainted = true;
                    break;
                }
            }

            /// taint a ActualRetVFGNode (i.e., the return data) if any param is tainted
            if (RetSVFGTainted) {
                //errs() << *ARV << "\n";
                updateTaintList(svfg, ARV);
                Result.TaintedSVFObjNodes.insert(ARV->getId());
            }
        }
    }


    /// Taint store-type call instructions that have a tainted parameter and stored in another param, e.g., memcpy
    /// propagate the taints
    for (auto SV = svfg->begin(); SV != svfg->end(); ++SV) {
        VFGNode *vNode = SV->second;
        if (vNode->getNodeKind() == VFGNode::VFGNodeK::Store) {
            if (const auto *StVFG = SVFUtil::dyn_cast<StoreVFGNode>(vNode)) {
                if (StVFG->getInst() != nullptr) {
                    // errs() << *StVFG->getInst() << "\n";
                    if (const auto *CI =
                        SVFUtil::dyn_cast<CallInst>(StVFG->getInst())) {
                        // if (TaintedSVFNodes.find(ARV->getId()) != TaintedSVFNodes.end())
                        //   continue;

                        if (CI->getCalledFunction()->getName().contains("memcpy") ||
                            CI->getCalledFunction()->getName().contains("strcpy") ||
                            CI->getCalledFunction()->getName().contains("strncpy") ||
                            CI->getCalledFunction()->getName().contains("snprintf")) {
                            // errs() << *CI << "\n";
                            // errs() << "STORE " << CI->getCalledFunction()->getName() << "\n";

                            auto Operand2Arg = 1;
                            if (CI->getCalledFunction()->getName().contains("snprintf"))
                                Operand2Arg = 2;

                            auto Operand1 = CI->getOperand(0);
                            auto Operand2 = CI->getOperand(Operand2Arg);
                            /// skip constant type parameter
                            if (!SVFUtil::isa<Constant>(Operand2)) {

                                /// get objects pointed by the operand and taint the objects and their successors
                                const VFGNode *objVFGNode2 =
                                    getVFGNodeFromValue(svfg->getPAG(), svfg, Operand2);
                                // errs() << "\n get_vfg cw5 " << *objVFGNode2 << "\n";
                                if (TaintedSVFNodes.find(objVFGNode2->getId()) !=
                                    TaintedSVFNodes.end()) {
                                    // errs() << *objVFGNode << "\n";
                                    const VFGNode *objVFGNode1 =
                                        getVFGNodeFromValue(svfg->getPAG(), svfg, Operand1);
                                    // errs() << "\n get_vfg cw6 " << *objVFGNode1 << "\n";
                                    updateTaintList(svfg, vNode);//多个这是什么？？？？？？？？
                                    updateTaintList(svfg, objVFGNode1);
                                    auto objPointsToSet =
                                        getPointedObjectsByPtr(Operand1, svfg);
                                    for (auto Item: objPointsToSet) {
                                        if (Item->hasValue()) {
                                            const VFGNode *objVFGNode6 = getVFGNodeFromValue(
                                                svfg->getPAG(), svfg, Item->getValue());
                                            // errs() << "\n get_vfg cw7 " << *objVFGNode6 << "\n";
                                            updateTaintList(svfg, objVFGNode6);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (vNode->getNodeKind() == VFGNode::VFGNodeK::Load) {
            if (const auto *StVFG = SVFUtil::dyn_cast<LoadVFGNode>(vNode)) {
                if (StVFG->getInst() != nullptr) {
                    // errs() << *StVFG->getInst() << "\n";
                    if (const auto *CI =
                        SVFUtil::dyn_cast<CallInst>(StVFG->getInst())) {
                        // if (TaintedSVFNodes.find(ARV->getId()) != TaintedSVFNodes.end())
                        //   continue;

                        if (CI->getCalledFunction()->getName().contains("memcpy") ||
                            CI->getCalledFunction()->getName().contains("strcpy") ||
                            CI->getCalledFunction()->getName().contains("strncpy") ||
                            CI->getCalledFunction()->getName().contains("snprintf")) {
                            // errs() << *CI << "\n";
                            // errs() << "Load " << CI->getCalledFunction()->getName() << "\n";

                            auto Operand2Arg = 1;
                            if (CI->getCalledFunction()->getName().contains("snprintf"))
                                Operand2Arg = 2;

                            auto Operand1 = CI->getOperand(0);
                            auto Operand2 = CI->getOperand(Operand2Arg);
                            /// skip constant type parameter
                            if (!SVFUtil::isa<Constant>(Operand2)) {

                                /// get objects pointed by the operand and taint the objects and their successors
                                const VFGNode *objVFGNode2 =
                                    getVFGNodeFromValue(svfg->getPAG(), svfg, Operand2);
                                // errs() << "\n get_vfg cw8 " << *objVFGNode2 << "\n";
                                if (TaintedSVFNodes.find(objVFGNode2->getId()) !=
                                    TaintedSVFNodes.end()) {
                                    // errs() << *objVFGNode << "\n";
                                    const VFGNode *objVFGNode1 =
                                        getVFGNodeFromValue(svfg->getPAG(), svfg, Operand1);
                                    // errs() << "\n get_vfg cw9 " << *objVFGNode1 << "\n";
                                    updateTaintList(svfg, vNode);
                                    updateTaintList(svfg, objVFGNode1);
                                    auto objPointsToSet =
                                        getPointedObjectsByPtr(Operand1, svfg);
                                    for (auto Item: objPointsToSet) {
                                        if (Item->hasValue()) {
                                            const VFGNode *objVFGNode8 = getVFGNodeFromValue(
                                                svfg->getPAG(), svfg, Item->getValue());
                                            // errs() << "\n get_vfg cw10 " << *objVFGNode8 << "\n";
                                            updateTaintList(svfg, objVFGNode8);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (vNode->getNodeKind() == VFGNode::VFGNodeK::Gep) {
            if (const auto *StVFG = SVFUtil::dyn_cast<GepVFGNode>(vNode)) {
                if (StVFG->getInst() != nullptr) {
                    // errs() << *StVFG->getInst() << "\n";
                    if (const auto *CI =
                        SVFUtil::dyn_cast<CallInst>(StVFG->getInst())) {
                        // if (TaintedSVFNodes.find(ARV->getId()) != TaintedSVFNodes.end())
                        //   continue;

                        if (CI->getCalledFunction()->getName().contains("memcpy") ||
                            CI->getCalledFunction()->getName().contains("strcpy") ||
                            CI->getCalledFunction()->getName().contains("strncpy") ||
                            CI->getCalledFunction()->getName().contains("snprintf")) {
                            // errs() << *CI << "\n";
                            // errs() << "GEP " << CI->getCalledFunction()->getName() << "\n";

                            auto Operand2Arg = 1;
                            if (CI->getCalledFunction()->getName().contains("snprintf"))
                                Operand2Arg = 2;

                            auto Operand1 = CI->getOperand(0);
                            auto Operand2 = CI->getOperand(Operand2Arg);
                            /// get objects pointed by the operand and taint the objects and their successors
                            // auto objPointsToSet = getPointedObjectsByPtr(Operand2, svfg);
                            // errs() << objPointsToSet.size() << "\n";

                            /// skip constant type parameter
                            if (!SVFUtil::isa<Constant>(Operand2)) {

                                const VFGNode *objVFGNode2 =
                                    getVFGNodeFromValue(svfg->getPAG(), svfg, Operand2);
                                // errs() << "\n get_vfg cw11 " << *objVFGNode2 << "\n";
                                if (TaintedSVFNodes.find(objVFGNode2->getId()) !=
                                    TaintedSVFNodes.end()) {
                                    // errs() << *objVFGNode << "\n";
                                    const VFGNode *objVFGNode1 =
                                        getVFGNodeFromValue(svfg->getPAG(), svfg, Operand1);
                                    // errs() << "\n get_vfg cw12 " << *objVFGNode1 << "\n";
                                    updateTaintList(svfg, vNode);
                                    updateTaintList(svfg, objVFGNode1);
                                    auto objPointsToSet =
                                        getPointedObjectsByPtr(Operand1, svfg);
                                    for (auto Item: objPointsToSet) {
                                        if (Item->hasValue()) {
                                            const VFGNode *objVFGNode4 = getVFGNodeFromValue(
                                                svfg->getPAG(), svfg, Item->getValue());
                                            // errs() << "\n get_vfg cw13 " << *objVFGNode4 << "\n";
                                            updateTaintList(svfg, objVFGNode4);
                                        }
                                    }
                                }
                            }

                        }
                    }
                }
            }
        }
    }

    LLVM_DEBUG(dbgs() << "Tainting address taken memory allocation nodes that have tainted dependency...\n");
    /// 用污点遍历进行内存分配的，所以许多都是unsafe节点，unsafe节点应该主要关注使用污点变量分配的。
    /// Taint the objects (pointed by function operand pointers) and their successors
    /// Taint each address taken memory allocation node if one or more operands are already tainted
    /// Taint get element pointer nodes that have one or more nodes tainted
    for (auto SV = svfg->begin(); SV != svfg->end(); ++SV) {
        VFGNode *V = SV->second;


        if (auto *AVF = SVFUtil::dyn_cast<AddrVFGNode>(V)) {
            /// skip already tainted object VFG nodes
            // if (alreadyTaintedObjVFGNode.find(AVF->getId()) != alreadyTaintedObjVFGNode.end())
            if (TaintedSVFNodes.find(AVF->getId()) != TaintedSVFNodes.end())
                continue;

            /// taint each address taken memory allocation node if one or more operands are already tainted rest of the nodes that does not satisfy AVF->getICFGNode()->getId() == 0 condition are instructions
            if (AVF->getInst() && SVFUtil::dyn_cast<Instruction>(AVF->getInst())) {
                const auto *I = SVFUtil::dyn_cast<Instruction>(AVF->getInst());
                /// skip the alloca instruction because its operand does not have any associated SVF node
                if (I->getOpcode() == Instruction::Alloca) {
                    continue;
                }

                /// loop through all the operands and update the taint list if
                /// any operands of the instruction depend on user input
                // errs() << "Instruction = " << *I << "\n";
                for (auto Op = I->op_begin(); Op != I->op_end(); ++Op) {
                    // if (true) continue;
                    if (I->getOpcode() == Instruction::Invoke &&
                        Op->getOperandNo() > 0)
                        continue;

                    /// skip constant type parameter
                    if (!SVFUtil::isa<Constant>(Op->get())) {

                        const VFGNode *vNode =
                            getVFGNodeFromValue(pag, svfg, Op->get());
                        // errs() << "\n get_vfg cw14 " << *vNode << "\n";
                        /// if an operand is tainted, update the tainted list
                        if (TaintedSVFNodes.find(vNode->getId()) !=
                            TaintedSVFNodes.end()) {
                            // if (true)continue;
                            {

                                /// get svf node for the instruction
                                auto vNodeInst = getVFGNodeFromValue(pag, svfg, I);
                                // errs() << "\n get_vfg cw22 " << *vNodeInst << "\n";
                                LLVM_DEBUG(dbgs() << "ADDR: " << *vNodeInst << "\n");

                                /// update the unsafe svf node
                                UnsafeSVFNodes.insert(vNodeInst->getId());

                                LLVM_DEBUG(dbgs() << "********UPDATE TAINT LIST START: "
                                                  << vNodeInst->getId() << "********\n");
                                updateTaintList(svfg, vNodeInst);
                                LLVM_DEBUG(dbgs()
                                               << "********UPDATE TAINT LIST END**********\n");

                                Result.TaintedSVFObjNodes.insert(vNodeInst->getId());

                                /// no need to look further because vNode is for the whole instruction, other operand will also have the same instruction
                                break;
                            }
                        }
                    }
                }
            }
        } else if (V->getNodeKind() == VFGNode::VFGNodeK::Gep) {
            const auto *GepVFG = SVFUtil::dyn_cast<GepVFGNode>(V);
            if(!GepVFG->getInst())continue;//这里可能取不到inst？为什么都有vfg了没有inst？
            if (const auto *I =
                SVFUtil::dyn_cast<Instruction>(GepVFG->getInst())) {
                bool foundTaintedOperand = false;
                /// loop through all the operands and update the taint list if
                /// any operands of the instruction depend on user input
                for (auto Op = I->op_begin(); Op != I->op_end(); ++Op) {
                    /// skip constant type operand
                    if (SVFUtil::isa<Constant>(Op->get())) {
                        continue;
                    }
                    /// skip a constant getelemptr that is deduced from constants, e.g., getelemetptr str_0, 0, 0
                    if (DPP::isConstantGetElemInst(Op->get())) {
                        continue;
                    }

                    const VFGNode *vNode = getVFGNodeFromValue(pag, svfg, Op->get());
                    // errs() << "\n get_vfg cw15 " << *vNode << "\n";
                    if (TaintedSVFNodes.find(vNode->getId()) !=
                        TaintedSVFNodes.end()) {
                        foundTaintedOperand = true;
                        break;
                    }
                }
                /// if a tainted operand is found, find the pointed object of get element pointer instruction and insert the pointed object to unsafe object list.
                if (foundTaintedOperand) {
                    auto Operand1 = I->getOperand(0);
                    auto objPointsToSet = getPointedObjectsByPtr(Operand1, svfg);
                    for (auto Item: objPointsToSet) {
                        // lookup the svf node from the pag.value and insert the ID to unsafe node list
                        // UnsafeSVFNodes.insert(getVFGNodeFromValue(pag, svfg, Item->getValue())->getId());
                        const VFGNode *PtrvNode =
                            getVFGNodeFromValue(pag, svfg, Item->getValue());
                        // errs() << "\n get_vfg cw16 " << *PtrvNode << "\n";
                        updateTaintList(svfg, PtrvNode);

                        Result.TaintedSVFObjNodes.insert(PtrvNode->getId());
                    }
                }
            }
        }
        /*else if (auto *ARV = SVFUtil::dyn_cast<ActualRetVFGNode>(V)) {
            if (TaintedSVFNodes.find(ARV->getId()) != TaintedSVFNodes.end())
                continue;

            bool RetSVFGTainted = false;
            for (auto P: ARV->getCallSite()->getActualParms()) {
                /// skip dummy pag nodes
                if (!P->hasValue())
                    continue;

                /// skip constant type parameter
                if(SVFUtil::isa<Constant>(P->getValue())) {
                    continue;
                }

                /// skip a constant getelemptr that is deduced from constants, e.g., getelemetptr str_0, 0, 0
                if (DPP::isConstantGetElemInst(P->getValue())) {
                    continue;
                }
                auto P_SVF = svfg->getDefSVFGNode(P);
                if (TaintedSVFNodes.find(P_SVF->getId()) != TaintedSVFNodes.end()){
                    //errs() << "Param: " << *P_SVF << "\n";
                    RetSVFGTainted = true;
                    break;
                }
            }

            /// taint a ActualRetVFGNode (i.e., the return data) if any param is tainted
            if (RetSVFGTainted) {
                //errs() << *ARV << "\n";
                updateTaintList(svfg, ARV);
                Result.TaintedSVFObjNodes.insert(ARV->getId());
            }
        }*/
    }

    //for (auto ID: TaintedSVFNodes) {
    //    errs() << "===== Tainted " << ID << '\n';
    //}

    /// ==================== 规则16增量：基于SVFG的整数污点传播 ====================
    /// 1) 收集整数污点种子，并附带“源等级”元数据
    std::vector<std::pair<const VFGNode *, IntSourceMetaLocal16>> IntSeeds;
    auto PushSeed = [&](const VFGNode *SeedNode, const IntSourceMetaLocal16 &Meta) {
        if (!SeedNode)
            return;
        IntSeeds.push_back({SeedNode, Meta});
    };

    for (auto SV = svfg->begin(); SV != svfg->end(); ++SV) {
        VFGNode *Node = SV->second;
        auto *ARV = SVFUtil::dyn_cast<ActualRetVFGNode>(Node);
        if (!ARV)
            continue;

        auto *CB = SVFUtil::dyn_cast<CallBase>(ARV->getCallSite()->getCallSite());
        if (!CB || !CB->getCalledFunction())
            continue;

        bool SeedInt = false;
        IntSourceMetaLocal16 SeedMeta;
        StringRef CalleeName = CB->getCalledFunction()->getName();

        // 中文注释：输入函数若返回整数，作为整数污点源；文本转整数接口标记为Primary。
        if (isInputReadingFunction(CalleeName) && isIntLikeType(CB->getType())) {
            SeedInt = true;
            SeedMeta.Tier = IntSourceTier16::Secondary;
            SeedMeta.SourceFunctionName = CalleeName.str();
            if (isTextToIntFuncName(CalleeName)) {
                SeedMeta.Tier = IntSourceTier16::Primary;
                SeedMeta.IsTextToInt = true;
            }
            if (isRecvLikeFuncName(CalleeName))
                SeedMeta.IsRecvLike = true;
        }

        // 中文注释：即便不在输入库白名单，也单独识别atoi/strto*返回值（其输入指针已污点时）为Primary。
        if (!SeedInt && isTextToIntFuncName(CalleeName) && CB->arg_size() > 0) {
            const Value *Arg0 = CB->getArgOperand(0);
            if (isPointerValueTaintedBySVFG(Arg0, svfg, TaintedSVFNodes)) {
                SeedInt = true;
                SeedMeta.Tier = IntSourceTier16::Primary;
                SeedMeta.IsTextToInt = true;
                SeedMeta.SourceFunctionName = CalleeName.str();
            }
        }

        // 中文注释：即便不在输入库白名单，也识别recv/read/fread返回计数为Secondary。
        if (!SeedInt && isRecvLikeFuncName(CalleeName) && isIntLikeType(CB->getType())) {
            SeedInt = true;
            SeedMeta.Tier = IntSourceTier16::Secondary;
            SeedMeta.IsRecvLike = true;
            SeedMeta.SourceFunctionName = CalleeName.str();
        }

        // 中文注释：当strlen/strnlen输入指针已被指针污点污染时，其返回长度作为整数污点源。
        if (!SeedInt && isLengthFuncName(CalleeName) && CB->arg_size() > 0) {
            const Value *Arg0 = CB->getArgOperand(0);
            if (isPointerValueTaintedBySVFG(Arg0, svfg, TaintedSVFNodes)) {
                SeedInt = true;
                SeedMeta.Tier = IntSourceTier16::Secondary;
                SeedMeta.IsLengthLike = true;
                SeedMeta.SourceFunctionName = CalleeName.str();
            }
        }

        // 中文注释：补充scanf家族整数输出参数（如%d）的整数污点种子。
        if (isScanfFamilyFuncName(CalleeName)) {
            IntSourceMetaLocal16 ScanfMeta;
            ScanfMeta.Tier = IntSourceTier16::Primary;
            ScanfMeta.IsScanfLike = true;
            ScanfMeta.SourceFunctionName = CalleeName.str();
            unsigned OutStart = 0;
            if (getScanfOutputArgStart(CalleeName, OutStart)) {
                for (unsigned ArgIdx = OutStart; ArgIdx < CB->arg_size(); ++ArgIdx) {
                    const Value *ArgV = CB->getArgOperand(ArgIdx);
                    if (!isIntLikeOutputPointer(ArgV))
                        continue;

                    // 中文注释：优先从实参指向对象建种子，覆盖“scanf把整数写入内存后再load使用”的模式。
                    bool SeededByPointsTo = false;
                    auto ObjPointsToSet = getPointedObjectsByPtr(ArgV, svfg);
                    for (auto *ObjNode : ObjPointsToSet) {
                        if (!ObjNode || !ObjNode->hasValue())
                            continue;
                        const Value *ObjVal = ObjNode->getValue();
                        const VFGNode *ObjVFGNode = getVFGNodeFromValue(pag, svfg, ObjVal);
                        if (!ObjVFGNode)
                            continue;
                        PushSeed(ObjVFGNode, ScanfMeta);
                        SeededByPointsTo = true;
                    }

                    // 中文注释：若points-to不完整，则退化为以输出指针实参节点建种子，尽量避免漏检。
                    if (!SeededByPointsTo) {
                        const VFGNode *ArgNode = getVFGNodeFromValueSafe(svfg, ArgV);
                        PushSeed(ArgNode, ScanfMeta);
                    }
                }
            }
        }

        if (SeedInt)
            PushSeed(ARV, SeedMeta);
    }

    // 中文注释：先传播Primary，再传播Secondary，避免源等级受遍历顺序影响。
    std::stable_sort(IntSeeds.begin(), IntSeeds.end(),
                     [](const std::pair<const VFGNode *, IntSourceMetaLocal16> &L,
                        const std::pair<const VFGNode *, IntSourceMetaLocal16> &R) {
                         return sourceTierRank(L.second.Tier) >
                                sourceTierRank(R.second.Tier);
                     });
    for (const auto &SeedItem : IntSeeds) {
        updateIntTaintListBySVFG(svfg, SeedItem.first, TaintedIntSVFNodesLocal,
                                 TaintedCmpSVFNodesLocal, TaintedIntValuesLocal,
                                 TaintedIntSourceNodeID, TaintedIntSourceMeta,
                                 SeedItem.second, NodeToDefNodeIDs, ValueToDefNodeIDs,
                                 DefNodeIsParamTransfer, VisitedNodeDefPairs);
    }

    /// 2) 从“已在指针污点闭包中的整数候选节点”补充整数传播种子（默认为Secondary）
    for (auto SV = svfg->begin(); SV != svfg->end(); ++SV) {
        VFGNode *Node = SV->second;
        if (TaintedSVFNodes.find(Node->getId()) == TaintedSVFNodes.end())
            continue;
        if (!isIntCandidateNode(Node))
            continue;
        IntSourceMetaLocal16 GenericMeta;
        GenericMeta.Tier = IntSourceTier16::Secondary;
        GenericMeta.SourceFunctionName = "<svfg-int-candidate>";
        updateIntTaintListBySVFG(svfg, Node, TaintedIntSVFNodesLocal,
                                 TaintedCmpSVFNodesLocal, TaintedIntValuesLocal,
                                 TaintedIntSourceNodeID, TaintedIntSourceMeta,
                                 GenericMeta, NodeToDefNodeIDs, ValueToDefNodeIDs,
                                 DefNodeIsParamTransfer, VisitedNodeDefPairs);
    }

    /// 3) 三类use采集：分配大小/访问偏移/长度参数
    // 中文注释：当前采用“前向定义驱动”。
    // 中文注释：整数污点传播阶段已构建 Node/Value -> Def(store) 绑定，这里只负责采use，不做后向切片。
    for (const Function &F : M) {
        for (const BasicBlock &BB : F) {
            for (const Instruction &I : BB) {
                if (const auto *CB = dyn_cast<CallBase>(&I)) {
                    llvm::SmallVector<unsigned, 4> AllocSizeIdx;
                    llvm::SmallVector<unsigned, 4> UnsignedSemanticIdx;
                    getUnsignedSemanticArgIndices(CB, UnsignedSemanticIdx);
                    if (getAllocSizeArgIndices(CB, AllocSizeIdx)) {
                        for (unsigned ArgIdx : AllocSizeIdx) {
                            if (ArgIdx >= CB->arg_size())
                                continue;
                            const Value *ArgV = CB->getArgOperand(ArgIdx);
                            if (!isIntValueTainted(ArgV, TaintedIntValuesLocal))
                                continue;
                            Result.AllocSizeUses.push_back(
                                buildIntUseInfo(IntUseKind16::AllocSize, &I, ArgV, ArgIdx,
                                                TaintedIntSourceNodeID,
                                                TaintedIntSourceMeta,
                                                containsArgIndex(UnsignedSemanticIdx, ArgIdx),
                                                true));
                        }
                    }

                    llvm::SmallVector<unsigned, 4> LenIdx;
                    if (getLengthArgIndices(CB, LenIdx)) {
                        for (unsigned ArgIdx : LenIdx) {
                            if (ArgIdx >= CB->arg_size())
                                continue;
                            const Value *ArgV = CB->getArgOperand(ArgIdx);
                            if (!isIntValueTainted(ArgV, TaintedIntValuesLocal))
                                continue;
                            Result.LengthUses.push_back(
                                buildIntUseInfo(IntUseKind16::LengthArg, &I, ArgV, ArgIdx,
                                                TaintedIntSourceNodeID,
                                                TaintedIntSourceMeta,
                                                containsArgIndex(UnsignedSemanticIdx, ArgIdx),
                                                true));
                        }
                    }
                }

                if (const auto *AI = dyn_cast<AllocaInst>(&I)) {
                    // 中文注释：把动态alloca(array size)视为与malloc一致的“分配大小use”。
                    // 中文注释：静态alloca（无数组长度操作数）不在此处采集。
                    if (AI->isArrayAllocation()) {
                        const Value *SizeV = AI->getArraySize();
                        if (isIntValueTainted(SizeV, TaintedIntValuesLocal)) {
                            // 中文注释：alloca长度语义按size_t处理，统一标记为ExpectedUnsigned。
                            Result.AllocSizeUses.push_back(
                                buildIntUseInfo(IntUseKind16::AllocSize, &I, SizeV, 0,
                                                TaintedIntSourceNodeID,
                                                TaintedIntSourceMeta,
                                                true, true));
                        }
                    }
                }

                if (const auto *GEP = dyn_cast<GetElementPtrInst>(&I)) {
                    unsigned OperandNo = 1; // operand[0]是base pointer，索引从1开始
                    for (auto IdxIt = GEP->idx_begin(); IdxIt != GEP->idx_end();
                         ++IdxIt, ++OperandNo) {
                        const Value *IdxV = *IdxIt;
                        if (!isIntValueTainted(IdxV, TaintedIntValuesLocal))
                            continue;
                        Result.AccessOffsetUses.push_back(
                            buildIntUseInfo(IntUseKind16::AccessOffset, &I, IdxV,
                                            OperandNo, TaintedIntSourceNodeID,
                                            TaintedIntSourceMeta,
                                            false, false));
                    }
                }
            }
        }
    }

    /// 4) 约束证据关联 + 强度分级（阶段B先做同函数）
    std::unordered_map<const Function *, std::unique_ptr<DominatorTree>> DTCache;
    Result.AllocSizeUseConstraints.reserve(Result.AllocSizeUses.size());
    Result.AccessOffsetUseConstraints.reserve(Result.AccessOffsetUses.size());
    Result.LengthUseConstraints.reserve(Result.LengthUses.size());
    Result.AllocSizeRangeSummaries.reserve(Result.AllocSizeUses.size());
    Result.AccessOffsetRangeSummaries.reserve(Result.AccessOffsetUses.size());
    Result.LengthRangeSummaries.reserve(Result.LengthUses.size());
    Result.AllocSizeSemanticSummaries.reserve(Result.AllocSizeUses.size());
    Result.AccessOffsetSemanticSummaries.reserve(Result.AccessOffsetUses.size());
    Result.LengthSemanticSummaries.reserve(Result.LengthUses.size());
    Result.AllocSizeRiskSummaries.reserve(Result.AllocSizeUses.size());
    Result.AccessOffsetRiskSummaries.reserve(Result.AccessOffsetUses.size());
    Result.LengthRiskSummaries.reserve(Result.LengthUses.size());

    auto AnalyzeUseSet = [&](IntUseKind16 Kind, std::vector<IntTaintUseInfo16> &Uses,
                             std::vector<IntUseConstraintInfo16> &UseConstraints,
                             std::vector<IntRangeSummary16> &RangeSummaries,
                             std::vector<IntOverflowSemantic16> &SemanticSummaries,
                             std::vector<IntRiskSummary16> &RiskSummaries) {
        for (unsigned I = 0; I < Uses.size(); ++I) {
            auto CInfo = analyzeConstraintForUse(
                Kind, I, Uses[I], svfg, TaintedCmpSVFNodesLocal, TaintedIntValuesLocal,
                NodeToDefNodeIDs, ValueToDefNodeIDs, DefNodeIsParamTransfer,
                Result.ConstraintEvidences, Result.DefNodeFacts, Result.DefPhiLinks,
                Result.DefConstraintAtoms, DTCache);
            UseConstraints.push_back(CInfo);

            auto Range = synthesizeRangeSummaryForUse(
                Kind, I, Result.DefConstraintAtoms, Result.DefPhiLinks, svfg);
            auto Semantic = analyzeOverflowSemanticForUse(Uses[I], svfg, TaintedIntSVFNodesLocal);

            // 中文注释：第一阶段只做源分级与升级原因标注，不改变既有风险打分逻辑。
            auto &UseInfo = Uses[I];
            const bool HasNonNegativeGuard = analyzeRecvNonNegativeGuardForUseApprox(Range);
            UseInfo.HasNonNegativeGuard = HasNonNegativeGuard;

            // 中文注释：统一从同一个接口生成升级原因，避免各处分散判断导致规则漂移。
            uint32_t PromoteMask =
                buildPromoteReasonMaskForUse(UseInfo, Range, Semantic, HasNonNegativeGuard);
            UseInfo.PromoteReasonMask = PromoteMask;
            if (UseInfo.SourceTier == IntSourceTier16::Secondary &&
                PromoteMask != static_cast<uint32_t>(PromoteReason16::None)) {
                UseInfo.IsPromotedSource = true;
                UseInfo.SourceTier = IntSourceTier16::PromotedSecondary;
            }

            auto Risk = gradeRiskForUse(UseInfo, Range, Semantic);

            RangeSummaries.push_back(std::move(Range));
            SemanticSummaries.push_back(std::move(Semantic));
            RiskSummaries.push_back(std::move(Risk));
        }
    };

    AnalyzeUseSet(IntUseKind16::AllocSize, Result.AllocSizeUses,
                  Result.AllocSizeUseConstraints, Result.AllocSizeRangeSummaries,
                  Result.AllocSizeSemanticSummaries, Result.AllocSizeRiskSummaries);
    AnalyzeUseSet(IntUseKind16::AccessOffset, Result.AccessOffsetUses,
                  Result.AccessOffsetUseConstraints, Result.AccessOffsetRangeSummaries,
                  Result.AccessOffsetSemanticSummaries, Result.AccessOffsetRiskSummaries);
    AnalyzeUseSet(IntUseKind16::LengthArg, Result.LengthUses,
                  Result.LengthUseConstraints, Result.LengthRangeSummaries,
                  Result.LengthSemanticSummaries, Result.LengthRiskSummaries);

    // 中文注释：把本轮整数污点分析结果写回Result，供打印与后续规则复用。
    Result.TaintedIntSVFNodes = TaintedIntSVFNodesLocal;
    Result.TaintedCmpSVFNodes = TaintedCmpSVFNodesLocal;
    Result.TaintedIntValues = TaintedIntValuesLocal;
    for (const Value *IV : TaintedIntValuesLocal)
        Result.TaintedValues.insert(IV);

    LLVM_DEBUG(dbgs() << "Checking whether tainted nodes are bounded using heuristics...\n");

    /// write some logs to file
    //string dppLog = "#################### RULE 1 #########################\n";

    /// 根据环境变量 DPP_RULE1_RETURN_MODE 决定返回策略
    /// auto: 无污点时返回全部对象
    /// all : 始终返回全部对象
    /// taint: 仅返回污点对象
    Rule1ReturnMode ReturnMode = getRule1ReturnMode();
    bool ShouldReturnAll = (ReturnMode == Rule1ReturnMode::All) ||
                           (ReturnMode == Rule1ReturnMode::Auto && UnsafeSVFNodes.empty());

    if (ShouldReturnAll) {
        LLVM_DEBUG(dbgs() << "Returning all data pointer objects (mode="
                          << (ReturnMode == Rule1ReturnMode::All ? "all" : "auto")
                          << ")...\n");
        
        // 获取所有数据指针对象
        ValSet AllDataObjects = DPP::GetDataPointerInstructions(svfg, true);
        
        for (auto DPVal : AllDataObjects) {
            if (const auto *I = dyn_cast<Instruction>(DPVal)) {
                if (I->getOpcode() == Instruction::Alloca) {
                    if (const AllocaInst *AI = dyn_cast<AllocaInst>(I)) {
                        Type *PTy = AI->getAllocatedType();
                        if (PTy && DPP::isDataPointer(PTy)) {
                            Result.PrioritizedPtrMap.try_emplace(I, 1);
                        }
                    }
                } else if (I->getOpcode() == Instruction::Call) {
                    if (const CallInst *CI = dyn_cast<CallInst>(I)) {
                        if (CI->getCalledFunction()) {
                            Type *PTy = CI->getCalledFunction()->getReturnType();
                            if (PTy && DPP::isDataPointer(PTy)) {
                                Result.PrioritizedPtrMap.try_emplace(I, 1);
                            }
                        }
                    }
                }
            } else if (const auto *GV = dyn_cast<GlobalVariable>(DPVal)) {
                if (DPP::isDataPointer(GV->getType()->getPointerElementType())) {
                    Result.PrioritizedPtrMap.try_emplace(GV, 1);
                }
            }
        }
        
        LLVM_DEBUG(dbgs() << "Total fallback data objects collected: " << Result.PrioritizedPtrMap.size() << "\n");
    } else if (UnsafeSVFNodes.empty() && ReturnMode == Rule1ReturnMode::Taint) {
        LLVM_DEBUG(dbgs() << "No tainted objects found and mode=taint. Returning empty result.\n");
    }

    /// At this point, we have all the unsafe nodes. We loop through all the unsafe nodes,
    /// check if the nodes are bounded using compare instructions.所有不安全的节点，检查似乎否有比较指令约束
    for (auto ID: UnsafeSVFNodes) {
        const auto SVFNode = svfg->getSVFGNode(ID);
        //uint32_t nodeDepth = DepthMap.lookup(SVFNode->getICFGNode()->getId());
        //errs() << *SVFNode << ", Depth = " << DepthMap.lookup(SVFNode->getICFGNode()->getId()) << "\n";

        Type *PTy = NULL;
        if (auto *AVF = SVFUtil::dyn_cast<AddrVFGNode>(SVFNode)) {
            if (AVF->getInst() && SVFUtil::dyn_cast<Instruction>(AVF->getInst())) {
                const Instruction *I = SVFUtil::dyn_cast<Instruction>(AVF->getInst());
                if (I->getOpcode() == Instruction::Alloca) {
                    if (const AllocaInst *AI = SVFUtil::dyn_cast<AllocaInst>(I)) {
                        PTy = AI->getAllocatedType();
                    }
                } else if (I->getOpcode() == Instruction::Call) {
                    if (const CallInst *CI = SVFUtil::dyn_cast<CallInst>(I)) {
                        PTy = CI->getCalledFunction()->getReturnType();
                    }
                }

                /// if the type is data pointer
                if (PTy && DPP::isDataPointer(PTy)) {
                    /// storing the score so that we can pass the result
                    //R.try_emplace(I, 1);
                    Result.PrioritizedPtrMap.try_emplace(I, 1);
                }
            } else {
                /// add the global variable (may be) here
                if (AVF->getPAGSrcNode()->hasValue()) {
                    if (auto GlobalVar = llvm::dyn_cast<GlobalVariable>(AVF->getPAGSrcNode()->getValue())) {
                        if (DPP::isDataPointer(GlobalVar->getType()->getPointerElementType())) {
                            //R.try_emplace(GlobalVar, 1);
                            Result.PrioritizedPtrMap.try_emplace(GlobalVar, 1);
                        }
                    }
                }
            }
        }
    }
    unsigned long vfgnodenum,memopnum=0;
    for(auto ID: TaintedSVFNodes)
    {
        const auto V = svfg->getSVFGNode(ID);
        const Instruction* inst = nullptr;
        if (auto *stmt = SVFUtil::dyn_cast<StmtVFGNode>(V)) {
            if (stmt->getInst() == nullptr) {
                //errs() << "StmtVFGNode with null instruction: " << *stmt << "\n";
                continue;
            }
            inst = SVFUtil::dyn_cast<Instruction>(stmt->getInst());
        } 
        else if (auto *addr = SVFUtil::dyn_cast<AddrVFGNode>(V)) {
            if (addr->getInst() == nullptr) {
                //errs() << "AddrVFGNode with null instruction: " << *addr << "\n";
                continue;
            }
            inst = SVFUtil::dyn_cast<Instruction>(addr->getInst());
        } // 其他类型节点可类似处理

        
        /*
        if (inst) {
            vfgnodenum++;
            if (isa<AllocaInst>(inst)) {
                memopnum++;
                Result.TaintedValues.insert(inst);
            } 
            else if (const CallInst *CI = dyn_cast<CallInst>(inst)) {
                if (CI->getCalledFunction()) {
                    auto name = CI->getCalledFunction()->getName();
                    if (name == "malloc") memopnum++;
                    if (name.contains("memcpy") || name.contains("memset")) memopnum++;
                }
            } 
            else if (isa<GetElementPtrInst>(inst)) {
                memopnum++;
                Result.TaintedValues.insert(inst);
            }
            else if (isa<ICmpInst>(inst) || isa<FCmpInst>(inst)) {
                memopnum++;
                Result.TaintedValues.insert(inst);
            } 
            else if (isa<BranchInst>(inst)) {
                memopnum++;
            }
            const BasicBlock* bb = inst->getParent();
            if (bb) {
                errs() << "VFGNode " << V->getId() << " is in BasicBlock: " << bb << ", there are "<<bb->size()<<" ir insts. "<<"\n";
                }
            }*/
        
    }

    for(auto ID: UnsafeSVFNodes)
    {
        const auto V = svfg->getSVFGNode(ID);
        const Instruction* inst = nullptr;
        if (auto *stmt = SVFUtil::dyn_cast<StmtVFGNode>(V)) {
            if (stmt->getInst() == nullptr) {
                //errs() << "StmtVFGNode with null instruction: " << *stmt << "\n";
                continue;
            }
            inst = SVFUtil::dyn_cast<Instruction>(stmt->getInst());
        } 
        else if (auto *addr = SVFUtil::dyn_cast<AddrVFGNode>(V)) {
            if (addr->getInst() == nullptr) {
                //errs() << "AddrVFGNode with null instruction: " << *addr << "\n";
                continue;
            }
            inst = SVFUtil::dyn_cast<Instruction>(addr->getInst());
        } // 其他类型节点可类似处理

        /*if (inst) {
            vfgnodenum++;
            if (isa<AllocaInst>(inst)) {
                memopnum++;
                Result.TaintedValues.insert(inst);
            } 
            else if (const CallInst *CI = dyn_cast<CallInst>(inst)) {
                if (CI->getCalledFunction()) {
                    auto name = CI->getCalledFunction()->getName();
                    if (name == "malloc") memopnum++;
                    if (name.contains("memcpy") || name.contains("memset")) memopnum++;
                }
            } 
            else if (isa<GetElementPtrInst>(inst)) {
                memopnum++;
                Result.TaintedValues.insert(inst);
            }
            else if (isa<ICmpInst>(inst) || isa<FCmpInst>(inst)) {
                memopnum++;
                Result.TaintedValues.insert(inst);
            } 
            else if (isa<BranchInst>(inst)) {
                memopnum++;
            }
            const BasicBlock* bb = inst->getParent();
            if (bb) {
                errs() << "VFGNode " << V->getId() << " is in BasicBlock: " << bb << ", there are "<<bb->size()<<" ir insts. "<<"\n";
                }
            }*/
    }

    //errs() << "There are total " << vfgnodenum << " vfg nodes related to taint, among which "<<memopnum<<" nodes are sensitive operations.\n";

    //dppLog += "##################################################\n\n\n";
    //DPP::writeDPPLogsToFile(dppLog);

    auto t2 = high_resolution_clock::now();

    runtime_ms = t2 - t1;

    std::cout.precision(2);
    std::cout << "Rule1 done...time taken = " << std::fixed << runtime_ms.count()/1000 << "\n";

    return Result;
}

raw_ostream &DPPRule16GResult::print(raw_ostream &OS) const {
    OS << "Prioritized data objects by Rule 1:\n";
    for (auto Ptr: PrioritizedPtrMap) {
        auto *const I = Ptr.getFirst();
        auto score = Ptr.getSecond();
        OS << *I << ", score = " << score << "\n";
    }

    // 中文注释：输出规则16新增的整数污点统计，便于快速观察覆盖范围。
    OS << "Rule16 integer taint summary:\n";
    OS << "  tainted int SVFG nodes = " << TaintedIntSVFNodes.size() << "\n";
    OS << "  tainted int IR values  = " << TaintedIntValues.size() << "\n";
    OS << "  tainted cmp SVFG nodes = " << TaintedCmpSVFNodes.size() << "\n";

    // 中文注释：输出每类use的强度分级统计，便于快速评估约束质量。
    auto DumpConstraintSummary = [&](StringRef Title,
                                     const std::vector<IntUseConstraintInfo16> &Infos) {
        unsigned Strong = 0, Medium = 0, Weak = 0, None = 0;
        unsigned Interproc = 0;
        for (const auto &Info : Infos) {
            switch (Info.Level) {
                case ConstraintStrength16::Strong:
                    ++Strong;
                    break;
                case ConstraintStrength16::Medium:
                    ++Medium;
                    break;
                case ConstraintStrength16::Weak:
                    ++Weak;
                    break;
                case ConstraintStrength16::None:
                    ++None;
                    break;
            }
            if (Info.HasInterprocEvidence)
                ++Interproc;
        }
        OS << Title << ": strong=" << Strong << ", medium=" << Medium
           << ", weak=" << Weak << ", none=" << None
           << ", interproc=" << Interproc << "\n";
    };

    DumpConstraintSummary("Rule16 alloc-size constraint summary",
                          AllocSizeUseConstraints);
    DumpConstraintSummary("Rule16 access-offset constraint summary",
                          AccessOffsetUseConstraints);
    DumpConstraintSummary("Rule16 length-arg constraint summary",
                          LengthUseConstraints);

    // 中文注释：输出风险分级统计，快速查看“区间风险/语义风险”综合结果。
    auto DumpRiskSummary = [&](StringRef Title,
                               const std::vector<IntRiskSummary16> &Risks) {
        unsigned Strong = 0, Medium = 0, Weak = 0, None = 0;
        for (const auto &R : Risks) {
            switch (R.FinalLevel) {
                case ConstraintStrength16::Strong:
                    ++Strong;
                    break;
                case ConstraintStrength16::Medium:
                    ++Medium;
                    break;
                case ConstraintStrength16::Weak:
                    ++Weak;
                    break;
                case ConstraintStrength16::None:
                    ++None;
                    break;
            }
        }
        OS << Title << ": strong=" << Strong << ", medium=" << Medium
           << ", weak=" << Weak << ", none=" << None << "\n";
    };

    DumpRiskSummary("Rule16 alloc-size risk summary", AllocSizeRiskSummaries);
    DumpRiskSummary("Rule16 access-offset risk summary", AccessOffsetRiskSummaries);
    DumpRiskSummary("Rule16 length-arg risk summary", LengthRiskSummaries);

    unsigned SrcPrimary = 0, SrcSecondary = 0, SrcPromoted = 0, SrcUnknown = 0;
    auto CountSourceTier = [&](const std::vector<IntTaintUseInfo16> &Uses) {
        for (const auto &U : Uses) {
            switch (U.SourceTier) {
                case IntSourceTier16::Primary:
                    ++SrcPrimary;
                    break;
                case IntSourceTier16::Secondary:
                    ++SrcSecondary;
                    break;
                case IntSourceTier16::PromotedSecondary:
                    ++SrcPromoted;
                    break;
                case IntSourceTier16::Unknown:
                    ++SrcUnknown;
                    break;
            }
        }
    };
    CountSourceTier(AllocSizeUses);
    CountSourceTier(AccessOffsetUses);
    CountSourceTier(LengthUses);
    OS << "Rule16 source-tier summary: primary=" << SrcPrimary
       << ", secondary=" << SrcSecondary
       << ", promoted-secondary=" << SrcPromoted
       << ", unknown=" << SrcUnknown << "\n";

    OS << "Rule16 def-node facts = " << DefNodeFacts.size() << "\n";
    OS << "Rule16 def-phi links = " << DefPhiLinks.size() << "\n";
    OS << "Rule16 def-constraint atoms = " << DefConstraintAtoms.size() << "\n";

    // 中文注释：统一打印三类use信息及其约束/区间/语义/风险等级。
    auto DumpUses =
        [&](StringRef Title, const std::vector<IntTaintUseInfo16> &Uses,
            const std::vector<IntUseConstraintInfo16> &Constraints,
            const std::vector<IntRangeSummary16> &RangeSummaries,
            const std::vector<IntOverflowSemantic16> &SemanticSummaries,
            const std::vector<IntRiskSummary16> &RiskSummaries) {
        OS << Title << " (" << Uses.size() << "):\n";
        for (size_t I = 0; I < Uses.size(); ++I) {
            const auto &Info = Uses[I];
            IntUseConstraintInfo16 C;
            ConstraintStrength16 Lvl = ConstraintStrength16::None;
            bool Interproc = false;
            IntRangeSummary16 Range;
            IntOverflowSemantic16 Semantic;
            IntRiskSummary16 Risk;
            if (I < Constraints.size()) {
                C = Constraints[I];
                Lvl = C.Level;
                Interproc = C.HasInterprocEvidence;
            }
            if (I < RangeSummaries.size())
                Range = RangeSummaries[I];
            if (I < SemanticSummaries.size())
                Semantic = SemanticSummaries[I];
            if (I < RiskSummaries.size())
                Risk = RiskSummaries[I];
            OS << "  [" << I << "] ";
            if (Info.Inst) {
                OS << *Info.Inst;
            } else {
                OS << "<null-inst>";
            }
            OS << ", level=" << constraintStrengthToString(Lvl);
            OS << ", interproc=" << (Interproc ? "yes" : "no");
            OS << ", atoms[raw=" << C.RawAtomCount
               << ", normalized=" << C.NormalizedAtomCount
               << ", dropNoise=" << C.DroppedNoiseAtomCount
               << ", dropDup=" << C.DroppedDuplicateAtomCount << "]";
            OS << ", arg#" << Info.ArgIndex
               << ", srcVFG=" << Info.SourceNodeID;
            OS << ", expectUnsigned=" << (Info.ExpectedUnsigned ? "yes" : "no")
               << ", memSizeUse=" << (Info.IsMemorySizeLikeUse ? "yes" : "no");
            OS << ", sourceTier=" << intSourceTierToString(Info.SourceTier);
            if (!Info.SourceFunctionName.empty())
                OS << ", sourceFunc=" << Info.SourceFunctionName;
            OS << ", recvSrc=" << (Info.IsRecvLikeSource ? "yes" : "no")
               << ", lenSrc=" << (Info.IsLengthLikeSource ? "yes" : "no")
               << ", text2intSrc=" << (Info.IsTextToIntSource ? "yes" : "no")
               << ", scanfSrc=" << (Info.IsScanfLikeSource ? "yes" : "no");
            OS << ", nonNegGuard=" << (Info.HasNonNegativeGuard ? "yes" : "no");
            if (Info.PromoteReasonMask != static_cast<uint32_t>(PromoteReason16::None)) {
                OS << ", promoteReasons="
                   << promoteReasonMaskToString(Info.PromoteReasonMask);
            }
            if (!Info.FunctionName.empty())
                OS << ", func=" << Info.FunctionName;
            if (!Info.DebugLoc.empty())
                OS << ", loc=" << Info.DebugLoc;
            if (Info.Operand)
                OS << ", operand=" << *Info.Operand;
            OS << ", range=["
               << (Range.HasLowerBound ? "L" : "-")
               << (Range.HasUpperBound ? "U" : "-")
               << "], stable=" << (Range.HasStableBoundPair ? "yes" : "no")
                << ", weakBound=" << (Range.HasOnlyWeakBounds ? "yes" : "no")
                << ", phiGap=" << (Range.HasPhiIncomingWithoutConstraint ? "yes" : "no")
                << ", otherTainted=" << (Range.HasTaintedOtherOperand ? "yes" : "no");
            OS << ", incomingRanges=" << intervalListToString(Range.IncomingIntervals)
               << ", unionRange=" << intervalListToString(Range.UnionIntervals);
            std::string Envelope = "<none>";
            if (Range.EnvelopeHasLower || Range.EnvelopeHasUpper) {
                Envelope.clear();
                Envelope += (Range.EnvelopeLowerStrict ? "(" : "[");
                if (Range.EnvelopeHasLower && Range.EnvelopeLowerConstKnown)
                    Envelope += std::to_string(Range.EnvelopeLowerConst);
                else
                    Envelope += "-inf";
                Envelope += ",";
                if (Range.EnvelopeHasUpper && Range.EnvelopeUpperConstKnown)
                    Envelope += std::to_string(Range.EnvelopeUpperConst);
                else
                    Envelope += "+inf";
                Envelope += (Range.EnvelopeUpperStrict ? ")" : "]");
            }
            OS << ", envelope=" << Envelope
               << ", disjoint=" << (Range.HasDisjointIntervals ? "yes" : "no")
               << ", unknownIncoming=" << Range.UnknownIncomingCount;
            const char *IncomingRiskTag =
                Range.HasTaintedNonConstIncoming ? "tainted-nonconst"
                : (Range.HasUnknownNonConstIncoming ? "unknown-nonconst" : "no");
            OS << ", incomingRisk=" << IncomingRiskTag
               << ", incomingRiskCount=" << Range.ConservativeIncomingCount;
            OS << ", semantic[trunc=" << (Semantic.HasTrunc ? "yes" : "no")
               << ", narrow=" << (Semantic.HasNarrowingCast ? "yes" : "no")
               << ", signMix=" << (Semantic.HasSignMix ? "yes" : "no")
               << ", signed2unsigned=" << (Semantic.HasSignedToUnsignedSinkMix ? "yes" : "no")
               << ", mul=" << (Semantic.HasMul ? "yes" : "no")
               << ", shl=" << (Semantic.HasShl ? "yes" : "no") << "]";
            OS << ", risk=" << constraintStrengthToString(Risk.FinalLevel);
            if (!Risk.Reason.empty())
                OS << ", reason=" << Risk.Reason;
            OS << "\n";
        }
    };

    DumpUses("Rule16 alloc-size uses", AllocSizeUses, AllocSizeUseConstraints,
             AllocSizeRangeSummaries, AllocSizeSemanticSummaries,
             AllocSizeRiskSummaries);
    DumpUses("Rule16 access-offset uses", AccessOffsetUses,
             AccessOffsetUseConstraints, AccessOffsetRangeSummaries,
             AccessOffsetSemanticSummaries, AccessOffsetRiskSummaries);
    DumpUses("Rule16 length-arg uses", LengthUses, LengthUseConstraints,
             LengthRangeSummaries, LengthSemanticSummaries, LengthRiskSummaries);

    OS << "Rule16 def-node facts (" << DefNodeFacts.size() << "):\n";
    for (size_t I = 0; I < DefNodeFacts.size(); ++I) {
        const auto &F = DefNodeFacts[I];
        OS << "  [" << I << "] kind=" << intUseKindToString(F.UseKind)
           << ", use#" << F.UseIndex << ", defVFG=" << F.DefNodeID
           << ", store=" << (F.IsStoreDef ? "yes" : "no")
           << ", paramTransfer=" << (F.IsParamTransfer ? "yes" : "no");
        if (!F.FunctionName.empty())
            OS << ", func=" << F.FunctionName;
        if (!F.DebugLoc.empty())
            OS << ", loc=" << F.DebugLoc;
        if (F.DefInst)
            OS << ", def=" << *F.DefInst;
        OS << "\n";
    }

    OS << "Rule16 def-phi links (" << DefPhiLinks.size() << "):\n";
    for (size_t I = 0; I < DefPhiLinks.size(); ++I) {
        const auto &L = DefPhiLinks[I];
        OS << "  [" << I << "] kind=" << intUseKindToString(L.UseKind)
           << ", use#" << L.UseIndex << ", curDefVFG=" << L.CurrentDefNodeID
           << ", phiVFG=" << L.PhiNodeID
           << ", hasCurIncoming=" << (L.HasCurrentIncoming ? "yes" : "no");
        if (L.HasCurrentIncoming)
            OS << ", curIncoming#" << L.CurrentIncomingIndex;
        if (!L.FunctionName.empty())
            OS << ", func=" << L.FunctionName;
        if (!L.IncomingDefNodeIDs.empty()) {
            OS << ", incomingDefs=";
            for (size_t K = 0; K < L.IncomingDefNodeIDs.size(); ++K) {
                if (K)
                    OS << ",";
                OS << L.IncomingDefNodeIDs[K];
            }
        }
        OS << "\n";
    }

    OS << "Rule16 def-constraint atoms (" << DefConstraintAtoms.size() << "):\n";
    for (size_t I = 0; I < DefConstraintAtoms.size(); ++I) {
        const auto &A = DefConstraintAtoms[I];
        OS << "  [" << I << "] kind=" << intUseKindToString(A.UseKind)
           << ", use#" << A.UseIndex << ", curDefVFG=" << A.CurrentDefNodeID
           << ", phiVFG=" << A.PhiNodeID
           << ", targetDefVFG=" << A.TargetIncomingDefNodeID
           << ", cmpVFG=" << A.CmpNodeID
           << ", lhsCur=" << (A.CurrentOnLHS ? "yes" : "no")
           << ", rhsCur=" << (A.CurrentOnRHS ? "yes" : "no")
           << ", signed=" << (A.IsSignedCmp ? "yes" : "no")
           << ", unsigned=" << (A.IsUnsignedCmp ? "yes" : "no")
           << ", upper=" << (A.IsUpperBound ? "yes" : "no")
           << ", lower=" << (A.IsLowerBound ? "yes" : "no")
           << ", otherConst=" << (A.OtherIsConstant ? "yes" : "no")
           << ", otherTainted=" << (A.OtherIsTainted ? "yes" : "no")
           << ", targetConst=" << (A.TargetIncomingConstStore ? "yes" : "no")
           << ", targetTaintedNonConst="
           << (A.TargetIncomingTaintedNonConst ? "yes" : "no")
           << ", targetUnknownNonConst="
           << (A.TargetIncomingUnknownNonConst ? "yes" : "no")
           << ", targetParamTransfer=" << (A.TargetIncomingParamTransfer ? "yes" : "no")
           << ", polarityKnown=" << (A.PolarityKnown ? "yes" : "no")
           << ", trueEdgeToTarget=" << (A.TrueEdgeToTarget ? "yes" : "no")
           << ", dominates=" << (A.DominatesUse ? "yes" : "no");
        if (A.OtherHasConstInt)
            OS << ", otherConstSExt=" << A.OtherConstSigned;
        if (!A.FunctionName.empty())
            OS << ", func=" << A.FunctionName;
        if (!A.UseFunctionName.empty())
            OS << ", useFunc=" << A.UseFunctionName;
        if (!A.DebugLoc.empty())
            OS << ", loc=" << A.DebugLoc;
        if (A.CmpInst)
            OS << ", cmp=" << *A.CmpInst;
        if (A.BranchInst)
            OS << ", branch=" << *A.BranchInst;
        OS << "\n";
    }

    OS << "Rule16 constraint evidences (" << ConstraintEvidences.size() << "):\n";
    for (size_t I = 0; I < ConstraintEvidences.size(); ++I) {
        const auto &Ev = ConstraintEvidences[I];
        OS << "  [" << I << "] kind=" << intUseKindToString(Ev.UseKind)
           << ", use#" << Ev.UseIndex << ", cmpVFG=" << Ev.CmpNodeID
           << ", upper=" << (Ev.IsUpperBound ? "yes" : "no")
           << ", cross=" << (Ev.IsCrossFunction ? "yes" : "no")
           << ", cgPath=" << (Ev.HasCallGraphPath ? "yes" : "no")
           << ", dominates=" << (Ev.DominatesUse ? "yes" : "no")
           << ", dist=" << Ev.Distance;
        if (!Ev.FunctionName.empty())
            OS << ", func=" << Ev.FunctionName;
        if (!Ev.UseFunctionName.empty())
            OS << ", useFunc=" << Ev.UseFunctionName;
        if (!Ev.DebugLoc.empty())
            OS << ", loc=" << Ev.DebugLoc;
        if (Ev.CmpInst)
            OS << ", cmp=" << *Ev.CmpInst;
        if (Ev.BranchInst)
            OS << ", branch=" << *Ev.BranchInst;
        OS << "\n";
    }

    errs() << "Total tainted data objects = " << PrioritizedPtrMap.size() << "\n";
    return OS;
}
