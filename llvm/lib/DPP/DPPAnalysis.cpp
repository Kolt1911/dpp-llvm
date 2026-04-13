//==- DPPGlobalAnalysis.cpp ------------------------------------------------==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//===----------------------------------------------------------------------===//

#include <cstdlib>
#include <cstring>
#include <utility>

#include "llvm/DPP/DPPAnalysis.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/Support/raw_ostream.h"


#include "Graphs/SVFG.h"
#include "SVF-FE/LLVMUtil.h"
#include "SVF-FE/PAGBuilder.h"
#include "WPA/Andersen.h"

#define DEBUG_TYPE "DPPGlobalAnalysis"

using namespace llvm;
using namespace llvm::DPP;
using namespace SVF;

static bool isRule15PrintSafeEnabled() {
    static int Cached = -1;
    if (Cached != -1)
        return Cached;
    const char *Env = std::getenv("DPP_RULE15_PRINT_SAFE");
    Cached = (Env && *Env && std::strcmp(Env, "0") != 0) ? 1 : 0;
    return Cached;
}

AnalysisKey DPPAnalysis::Key;

const VFGNode* DPPAnalysis::getVFGNodeFromValue(PAG *pag, SVFG *svfg, const Value *val) {
    PAGNode* pNode = pag->getPAGNode(pag->getValueNode(val));
    const VFGNode* vNode = svfg->getDefSVFGNode(pNode);
    return vNode;
}

ValSet DPPAnalysis::GetCompleteUsers(const Value *Val, SVFG *svfg) {
    FIFOWorkList<const Value *> worklist;//这个用svfg做的，有些函数调用可能没有svfg节点
    ValSet visited;//svfg是产生新值的节点

    /// insert the Val in the worklist as we need to check its existence as well
    worklist.push(Val);

    /// get all the pointers pointing to an object, i.e., the object pointed by Val
    auto Pointers = getPointersToObject(Val, svfg);
    for (auto Ptr: Pointers) {
        if (visited.find(Ptr) == visited.end())
            worklist.push(Ptr);
    }

    /// Traverse along all uses of Val
    while (!worklist.empty()) {
        const Value *V = worklist.pop();
        //errs() << "POPPING: " << *V << "\n";
        visited.insert(V);

        for (const auto U : V->users()) {
            //errs() << *U << "\n";
            if (visited.find(U) == visited.end())
                worklist.push(U);
        }
    }

    return visited;
}

/// get all the pointers pointing to the object pointed by Val
ValSet DPPAnalysis::getPointersToObject(const Value *Val, SVFG *svfg) {
    ValSet Pointers;
    PAG *P = svfg->getPAG();
    auto *PTA = svfg->getPTA();

    auto isRule10KnownAlloc = [&](StringRef Name) {
    if (Name.empty())
        return false;
    //static DPPRule10G Rule10Helper;
    if (DPP::getKnownAllocNames().contains(Name))
        return true;
    static constexpr std::array<StringRef, 4> NewPrefixes{{"_Znwm", "_Znam", "_Znwj", "_Znaj"}};
    for (StringRef P : NewPrefixes)
        if (Name.startswith(P))
        return true;
    return Name.startswith("operator new");
    };


    // 1) 对于明确的对象定义（安全调用 getObjectNode）
    //    包括 Alloca、GlobalVariable，以及直接调用已知分配函数的 call 指令
    if (isa<AllocaInst>(Val) || isa<GlobalVariable>(Val)) {
        NodeID objNodeId = P->getObjectNode(Val); // 安全：这些 Value 应该有 object node
        const NodeBS& revPts = PTA->getRevPts(objNodeId);
        for (NodeID pt : revPts) {
            if (!P->hasGNode(pt)) continue;
            PAGNode *targetPtr = P->getPAGNode(pt);
            if (targetPtr && targetPtr->hasValue()) Pointers.insert(targetPtr->getValue());
        }
        return Pointers;
    }

    // 如果 Val 是 CallInst，且调用的是已知的分配函数（malloc/calloc/mmap/new wrapper）
    else if (const CallInst *CI = dyn_cast<CallInst>(Val)) {
        if (const Function *F = CI->getCalledFunction()) {
            StringRef fname = F->getName();
            if (isRule10KnownAlloc(fname)) {
                if (P->hasValueNode(Val)) {
                    NodeID vNodeId = P->getValueNode(Val);
                    const NodeBS &pts = PTA->getPts(vNodeId);
                    for (NodeID objId : pts) {
                        if (!P->hasGNode(objId)) continue;
                        PAGNode *ObjNode = P->getPAGNode(objId);
                        if (ObjNode && ObjNode->hasValue()) Pointers.insert(ObjNode->getValue());
                    }
                    return Pointers;
                }
            }
        }
    }

    // 2) 对于一般情况，使用 value-node -> pts -> object-node 路径（最安全、不会 abort）
    else if (P->hasValueNode(Val)) {
        NodeID vNodeId = P->getValueNode(Val);
        const NodeBS &pts = PTA->getPts(vNodeId);
        for (NodeID objId : pts) {
            if (!P->hasGNode(objId)) continue;
            PAGNode *ObjNode = P->getPAGNode(objId);
            if (ObjNode && ObjNode->hasValue()) Pointers.insert(ObjNode->getValue());
        }
        return Pointers;
    }

    // 3) 无任何节点可用，返回空集（安全）
    return Pointers;
}

std::pair<ValSet, uint32_t> DPPAnalysis::getTotalDataPointers(SVFG *svfg) {
    ValSet totalDataPointers;//这个是否可以获得基本块数量？我的对象和他的对象数量统计似乎有差异
    auto DPValues = DPP::GetDataPointerInstructions(svfg, true);
    for (auto DPVal: DPValues) {
        //auto Pointers = getPointersToObject(DPVal, svfg);
        auto Pointers = GetCompleteUsers(DPVal, svfg);
        for (auto Item: Pointers) {
            if (const auto *I = dyn_cast<Instruction>(Item)) {//针对mftwm选出的那个指针，本身就没有store和load
                if (I->getOpcode() == Instruction::Load || I->getOpcode() == Instruction::Store \
                || I->getOpcode() == Instruction::Call || I->getOpcode() == Instruction::PHI \
                || I->getOpcode() == Instruction::GetElementPtr || I->getOpcode() == Instruction::Select \
                || I->getOpcode() == Instruction::Ret) {
                    totalDataPointers.insert(Item);
                }
            }
        }
    }
    return std::make_pair(totalDataPointers, DPValues.size());
}

ValSet DPPAnalysis::getDataPointersToObjects(DPPMap Map, SVFG *svfg) {
    ValSet totalDataPointers;
    for (auto Item : Map) {
        auto *const Val = Item.getFirst();
        //auto Pointers = getPointersToObject(Val, svfg);
        auto Pointers = GetCompleteUsers(Val, svfg);
        for (auto Ptr: Pointers) {
            if (const auto *I = dyn_cast<Instruction>(Ptr)) {//必须是load或store才能插入，这样算是使用确实没问题
                if (I->getOpcode() == Instruction::Load || I->getOpcode() == Instruction::Store \
                || I->getOpcode() == Instruction::Call || I->getOpcode() == Instruction::PHI \
                || I->getOpcode() == Instruction::GetElementPtr || I->getOpcode() == Instruction::Select \
                || I->getOpcode() == Instruction::Ret) {
                    totalDataPointers.insert(Ptr);
                }
            }
        }
    }
    return totalDataPointers;
}

ValSet DPPAnalysis::getDataPointersToObject2(const Value *Val, SVFG *svfg) {
    ValSet totalDataPointers;
    //for (auto Item : Map) {
        //auto *const Val = Item.getFirst();
        //auto Pointers = getPointersToObject(Val, svfg);
        auto Pointers = GetCompleteUsers(Val, svfg);
        for (auto Ptr: Pointers) {
            if (const auto *I = dyn_cast<Instruction>(Ptr)) {
                if (I->getOpcode() == Instruction::Load || I->getOpcode() == Instruction::Store \
                || I->getOpcode() == Instruction::Call || I->getOpcode() == Instruction::PHI \
                || I->getOpcode() == Instruction::GetElementPtr || I->getOpcode() == Instruction::Select \
                || I->getOpcode() == Instruction::Ret) {
                    totalDataPointers.insert(Ptr);
                }
            }
        }
    //}
    return totalDataPointers;
}

ValSet DPPAnalysis::getDataObjects(DPPMap Map) {
    ValSet totalDataObjects;
    for (auto Item : Map) {
        auto *const Val = Item.getFirst();
        totalDataObjects.insert(Val);
    }
    return totalDataObjects;
}

DPPMap DPPAnalysis::filterObjects(DPPMap Map1, DPPMap Map2) {
    DPPMap R;
    for (auto Item : Map1) {
        auto *const Val = Item.getFirst();
        if (Map2.find(Val) == Map2.end())
            continue;

        R.try_emplace(Val, Item.getSecond());
    }

    return R;
}

DPPAnalysis::Result DPPAnalysis::run(Module &M, AnalysisManager<Module> &AM) {
    Result Result {};

    LLVM_DEBUG(dbgs() << "DPPGlobalAnalysis::run starting up...\n");
    //errs() << "DPPGlobalAnalysis::run starting up...\n";

    auto R = AM.getResult<SVFInitPass>(M);

    PAG *pag = R.SVFParams.pag;
    PTACallGraph *CallGraph = R.SVFParams.CallGraph;
    SVFG *svfg = R.SVFParams.svfg;
    DDAClient *dda = R.SVFParams.dda;
    //ContextDDA *ddaContext = R.SVFParams.ddaContext;

    LLVM_DEBUG(dbgs() << "Counting total data pointers\n");
    //errs() << "Counting total data pointers\n";
    DPP::initializeAllocWrapperRegistry();
    ValSet AllDataObjects = DPP::GetDataPointerInstructions(svfg, true);

    auto objPtrPair = getTotalDataPointers(svfg);
    auto totalDataPointers = objPtrPair.first; // set of data pointers
    auto totalDataObjects = objPtrPair.second; // number of data objects

    auto ruleNum = DPP::getRuleNum();

    auto getValueContextName = [](const Value *V) -> std::string {
        if (!V)
            return "unknown";
        if (const auto *I = dyn_cast<Instruction>(V)) {
            if (const Function *F = I->getFunction())
                return F->getName().str();
            return "unknown";
        }
        if (const auto *A = dyn_cast<Argument>(V)) {
            if (const Function *F = A->getParent())
                return F->getName().str();
            return "unknown";
        }
        return "global";
    };

    if (ruleNum.compare("rule1") == 0) {
        auto Rule1Result = AM.getResult<DPPRule1G>(M);
        auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);
        //auto Rule1Objects = getDataObjects(Rule1Result.PrioritizedPtrMap);

        /// store the load/store instructions in result这个可能是指针的ldr和str，但指针的ldr和str什么时候需要出现？
        Result.FilteredInstructions.insert(Rule1Set.begin(), Rule1Set.end());

        totalDataPointers.insert(Rule1Set.begin(), Rule1Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule1Set.size() << "(" << Rule1Result.PrioritizedPtrMap.size() << ") " << "\n";
    }
    // 规则16：规则1的第一份副本，后续用于“规则1-9筛选对象的值流到达函数”统计。
    else if (ruleNum.compare("rule16") == 0) {
        auto Rule16Result = AM.getResult<DPPRule16G>(M);
        auto Rule16Set = getDataPointersToObjects(Rule16Result.PrioritizedPtrMap, svfg);

        Result.FilteredInstructions.insert(Rule16Set.begin(), Rule16Set.end());
        totalDataPointers.insert(Rule16Set.begin(), Rule16Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
               << Rule16Set.size() << "(" << Rule16Result.PrioritizedPtrMap.size() << ") "
               << "\n";
        // 中文注释：将Rule16详细分析结果直接输出到终端，便于与被分析程序逐行对照。
        Rule16Result.print(errs());
    }
    // 规则17：规则1的第二份副本，后续用于“长度/偏移等整数污点变量”扩展。
    else if (ruleNum.compare("rule17") == 0) {
        auto Rule17Result = AM.getResult<DPPRule17G>(M);
        auto Rule17Set = getDataPointersToObjects(Rule17Result.PrioritizedPtrMap, svfg);

        Result.FilteredInstructions.insert(Rule17Set.begin(), Rule17Set.end());
        totalDataPointers.insert(Rule17Set.begin(), Rule17Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
               << Rule17Set.size() << "(" << Rule17Result.PrioritizedPtrMap.size() << ") "
               << "\n";
    }
    else if (ruleNum.compare("rule2") == 0) {
        //auto Rule1Result = AM.getResult<DPPRule1G>(M);
        //auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);

        auto Rule2Result = AM.getResult<DPPRule2G>(M);
        /// filter rule 2
        //auto FilteredRule2Result = filterObjects(Rule2Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);
        auto Rule2Set = getDataPointersToObjects(Rule2Result.PrioritizedPtrMap, svfg);
        auto Rule2Objects = getDataObjects(Rule2Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule2Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule2Set.begin(), Rule2Set.end());

        totalDataPointers.insert(Rule2Set.begin(), Rule2Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule2Set.size() << "(" << Rule2Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule3") == 0) {
        //auto Rule1Result = AM.getResult<DPPRule1G>(M);
        //auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);

        auto Rule3Result = AM.getResult<DPPRule3G>(M);
        /// filter rule 3
        //auto FilteredRule3Result = filterObjects(Rule3Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);
        auto Rule3Set = getDataPointersToObjects(Rule3Result.PrioritizedPtrMap, svfg);
        auto Rule3Objects = getDataObjects(Rule3Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule3Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule3Set.begin(), Rule3Set.end());

        totalDataPointers.insert(Rule3Set.begin(), Rule3Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule3Set.size() << "(" << Rule3Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule4") == 0) {
        //auto Rule1Result = AM.getResult<DPPRule1G>(M);
        //auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);

        auto Rule4Result = AM.getResult<DPPRule4G>(M);
        /// filter rule 3
        //auto FilteredRule3Result = filterObjects(Rule3Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);
        auto Rule4Set = getDataPointersToObjects(Rule4Result.PrioritizedPtrMap, svfg);
        auto Rule4Objects = getDataObjects(Rule4Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule4Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule4Set.begin(), Rule4Set.end());

        totalDataPointers.insert(Rule4Set.begin(), Rule4Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule4Set.size() << "(" << Rule4Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule5") == 0) {
        auto Rule5Result = AM.getResult<DPPRule5G>(M);
        auto Rule5Set = getDataPointersToObjects(Rule5Result.PrioritizedPtrMap, svfg);
        auto Rule5Objects = getDataObjects(Rule5Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule5Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule5Set.begin(), Rule5Set.end());

        totalDataPointers.insert(Rule5Set.begin(), Rule5Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule5Set.size() << "(" << Rule5Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule6") == 0) {
        //auto Rule1Result = AM.getResult<DPPRule1G>(M);
        //auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);

        auto Rule6Result = AM.getResult<DPPRule6G>(M);
        /// filter rule 6
        //auto FilteredRule6Result = filterObjects(Rule6Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);
        auto Rule6Set = getDataPointersToObjects(Rule6Result.PrioritizedPtrMap, svfg);
        auto Rule6Objects = getDataObjects(Rule6Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule6Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule6Set.begin(), Rule6Set.end());

        totalDataPointers.insert(Rule6Set.begin(), Rule6Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule6Set.size() << "(" << Rule6Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule7") == 0) {
        //auto Rule1Result = AM.getResult<DPPRule1G>(M);
        //auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);

        auto Rule7Result = AM.getResult<DPPRule7G>(M);
        /// filter rule 7
        //auto FilteredRule7Result = filterObjects(Rule7Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);
        auto Rule7Set = getDataPointersToObjects(Rule7Result.PrioritizedPtrMap, svfg);
        auto Rule7Objects = getDataObjects(Rule7Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule7Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule7Set.begin(), Rule7Set.end());

        totalDataPointers.insert(Rule7Set.begin(), Rule7Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule7Set.size() << "(" << Rule7Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule8") == 0) {
        //auto Rule1Result = AM.getResult<DPPRule1G>(M);
        //auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);

        auto Rule8Result = AM.getResult<DPPRule8G>(M);
        /// filter rule 8 by considering buffers that are dependent on user, i.e., tainted
        //auto FilteredRule8Result = filterObjects(Rule8Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);

        auto Rule8Set = getDataPointersToObjects(Rule8Result.PrioritizedPtrMap, svfg);
        auto Rule8Objects = getDataObjects(Rule8Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule8Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule8Set.begin(), Rule8Set.end());

        totalDataPointers.insert(Rule8Set.begin(), Rule8Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule8Set.size() << "(" << Rule8Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule9") == 0) {
        //auto Rule1Result = AM.getResult<DPPRule1G>(M);
        //auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);

        auto Rule9Result = AM.getResult<DPPRule9G>(M);
        /// filter rule 9
        //auto FilteredRule9Result = filterObjects(Rule9Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);
        auto Rule9Set = getDataPointersToObjects(Rule9Result.PrioritizedPtrMap, svfg);
        auto Rule9Objects = getDataObjects(Rule9Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule9Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule9Set.begin(), Rule9Set.end());

        totalDataPointers.insert(Rule9Set.begin(), Rule9Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule9Set.size() << "(" << Rule9Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule10") == 0) {
        auto Rule1Result = AM.getResult<DPPRule1G>(M);
        auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);

        auto Rule10Result = AM.getResult<DPPRule10G>(M);
        /// filter rule 10 这个指令似乎没有对原来的结果产生影响
        //auto FilteredRule10ResulRut = filterObjects(Rule10Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);
        auto Rule10Set = getDataPointersToObjects(Rule10Result.PrioritizedPtrMap, svfg);
        auto Rule10Objects = getDataObjects(Rule10Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule10Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule10Set.begin(), Rule10Set.end());

        totalDataPointers.insert(Rule10Set.begin(), Rule10Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule10Set.size() << "(" << Rule10Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule11") == 0) {
        //auto Rule1Result = AM.getResult<DPPRule1G>(M);
        //auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);

        auto Rule11Result = AM.getResult<DPPRule11G>(M);
        /// filter rule 10 这个指令似乎没有对原来的结果产生影响
        //auto FilteredRule10ResulRut = filterObjects(Rule10Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);
        auto Rule11Set = getDataPointersToObjects(Rule11Result.PrioritizedPtrMap, svfg);
        auto Rule11Objects = getDataObjects(Rule11Result.PrioritizedPtrMap);

        string  dppLog = "";

        for(auto Item: Rule11Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
          //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + " | func=" + getValueContextName(Item) + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }
        errs() << dppLog << "\n";

        /// store the load/store instructions in result
        Result.FilteredInstructions.insert(Rule11Set.begin(), Rule11Set.end());

        totalDataPointers.insert(Rule11Set.begin(), Rule11Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule11Set.size() << "(" << Rule11Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule12") == 0) {
        auto Rule12Result = AM.getResult<DPPRule12G>(M);
        auto Rule12Set = getDataPointersToObjects(Rule12Result.PrioritizedPtrMap, svfg);
        auto Rule12Objects = getDataObjects(Rule12Result.PrioritizedPtrMap);

        string dppLog = "";

        for (auto Item: Rule12Objects) {
          auto LoadStorePtrs = getDataPointersToObject2(Item, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());
        }

        for (const auto &Sink : Rule12Result.Sinks) {
          const Instruction *I = Sink.Inst;
          if (!I)
            continue;
          const Function *F = I->getFunction();
          StringRef FuncName = F ? F->getName() : "<unknown>";
          dppLog += "[sink=" + Sink.Kind + "] func=" + FuncName.str();
          dppLog += Sink.FromLoop ? " loop=1" : " loop=0";
          dppLog += Sink.IsWrite ? " write=1" : " write=0";

          DebugLoc Loc = I->getDebugLoc();
          if (Loc) {
            dppLog += " ";
            dppLog += Loc->getFilename().str();
            dppLog += ":" + std::to_string(Loc.getLine());
            if (Loc.getCol())
              dppLog += ":" + std::to_string(Loc.getCol());
          }
          dppLog += "\n";

          std::string InstStr;
          raw_string_ostream RSO(InstStr);
          RSO << *I;
          RSO.flush();
          dppLog += "  " + InstStr + "\n";
          dppLog += "--------------------------------------------------------------\n";

        }

        if (!dppLog.empty())
          errs() << dppLog << "\n";

        Result.FilteredInstructions.insert(Rule12Set.begin(), Rule12Set.end());
        totalDataPointers.insert(Rule12Set.begin(), Rule12Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule12Set.size() << "(" << Rule12Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule14") == 0) {
        auto Rule14Result = AM.getResult<DPPRule14G>(M);
        auto Rule14Set = getDataPointersToObjects(Rule14Result.PrioritizedPtrMap, svfg);
        auto Rule14Objects = getDataObjects(Rule14Result.PrioritizedPtrMap);

        string dppLog = "";
        for (const auto &AI : Rule14Result.Accesses) {
          const Instruction *I = AI.Inst;
          if (!I)
            continue;
          const Function *F = I->getFunction();
          StringRef FuncName = F ? F->getName() : "<unknown>";
          dppLog += "[access=" + AI.Kind + "] func=" + FuncName.str();

          DebugLoc Loc = I->getDebugLoc();
          if (Loc) {
            dppLog += " ";
            dppLog += Loc->getFilename().str();
            dppLog += ":" + std::to_string(Loc.getLine());
            if (Loc.getCol())
              dppLog += ":" + std::to_string(Loc.getCol());
          }
          dppLog += "\n";

          std::string InstStr;
          raw_string_ostream RSO(InstStr);
          RSO << *I;
          RSO.flush();
          dppLog += "  " + InstStr + "\n";
          dppLog += "--------------------------------------------------------------\n";
        }

        if (!dppLog.empty())
          errs() << dppLog << "\n";

        Result.FilteredInstructions.insert(Rule14Set.begin(), Rule14Set.end());
        totalDataPointers.insert(Rule14Set.begin(), Rule14Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule14Set.size() << "(" << Rule14Objects.size() << ") " << "\n";
    }
    else if (ruleNum.compare("rule15") == 0) {
        auto Rule15Result = AM.getResult<DPPRule15G>(M);
        auto Rule15Set = getDataPointersToObjects(Rule15Result.PrioritizedPtrMap, svfg);
        auto Rule15Objects = getDataObjects(Rule15Result.PrioritizedPtrMap);

        bool PrintSafe = isRule15PrintSafeEnabled();
        auto getBBOrdinalInFunction = [](const BasicBlock *BB) -> unsigned {
          if (!BB)
            return 0;
          const Function *F = BB->getParent();
          if (!F)
            return 0;
          unsigned Ord = 0;
          for (const BasicBlock &Cur : *F) {
            if (&Cur == BB)
              return Ord;
            ++Ord;
          }
          return Ord;
        };
        auto getInstOrdinalInBlock = [](const Instruction *I) -> unsigned {
          if (!I || !I->getParent())
            return 0;
          unsigned Ord = 0;
          for (const Instruction &Cur : *I->getParent()) {
            if (&Cur == I)
              return Ord;
            ++Ord;
          }
          return Ord;
        };
        auto appendDebugLoc = [](std::string &S, const Instruction *I) {
          if (!I) {
            S += "<none>";
            return;
          }
          DebugLoc Loc = I->getDebugLoc();
          if (!Loc) {
            S += "<none>";
            return;
          }
          S += Loc->getFilename().str();
          S += ":" + std::to_string(Loc.getLine());
          if (Loc.getCol())
            S += ":" + std::to_string(Loc.getCol());
        };
        auto appendInstDetail = [&](std::string &S, StringRef Prefix,
                                    const Instruction *I) {
          S += "  ";
          S += Prefix.str();
          S += ".func=";
          const Function *F = I ? I->getFunction() : nullptr;
          S += F ? F->getName().str() : "<unknown>";
          S += " ";
          S += Prefix.str();
          S += ".bb_label=";
          const BasicBlock *BB = I ? I->getParent() : nullptr;
          if (BB) {
            std::string BBLabel;
            raw_string_ostream BOS(BBLabel);
            BB->printAsOperand(BOS, /*PrintType=*/false); // e.g. %50 / %entry
            BOS.flush();
            if (!BBLabel.empty() && BBLabel.front() == '%')
              BBLabel.erase(BBLabel.begin()); // align with IR block definition label
            S += BBLabel;
          } else {
            S += "<none>";
          }
          S += " ";
          S += Prefix.str();
          S += ".bb_idx=" + std::to_string(getBBOrdinalInFunction(BB));
          S += " ";
          S += Prefix.str();
          S += ".inst_idx=" + std::to_string(getInstOrdinalInBlock(I));
          S += " ";
          S += Prefix.str();
          S += ".dbg=";
          appendDebugLoc(S, I);
          S += "\n";
          S += "  ";
          S += Prefix.str();
          S += ".inst=";
          if (I) {
            std::string InstStr;
            raw_string_ostream IOS(InstStr);
            IOS << *I;
            IOS.flush();
            S += InstStr;
          } else {
            S += "<null>";
          }
          S += "\n";
        };
        auto appendPathFuncAdj =
            [&](llvm::SmallVector<const Function *, 8> &Path,
                const Function *F) {
              if (!F)
                return;
              if (!Path.empty() && Path.back() == F)
                return;
              Path.push_back(F);
            };
        auto buildAnchorPathFromInfo =
            [&](const decltype(Rule15Result.DeallocCalls)::value_type &Info,
                const Instruction *AnchorI) {
              llvm::SmallVector<const Function *, 8> Path;
              for (const CallBase *CB : Info.ValueFlowBackwardCalls) {
                if (!CB)
                  continue;
                appendPathFuncAdj(Path, CB->getFunction());
                appendPathFuncAdj(Path, CB->getCalledFunction());
              }
              if (Path.empty()) {
                for (const Function *F : Info.ValueFlowBackwardFuncs)
                  appendPathFuncAdj(Path, F);
              }
              if (Path.empty() && AnchorI && AnchorI->getFunction())
                appendPathFuncAdj(Path, AnchorI->getFunction());
              return Path;
            };
        auto appendFuncPathLine =
            [&](std::string &S, StringRef Prefix,
                const llvm::SmallVector<const Function *, 8> &Path) {
              S += "  ";
              S += Prefix.str();
              S += "=";
              if (Path.empty()) {
                S += "<unknown>\n";
                return;
              }
              bool First = true;
              for (const Function *F : Path) {
                if (!F)
                  continue;
                if (!First)
                  S += "->";
                S += F->getName().str();
                First = false;
              }
              if (First)
                S += "<unknown>";
              S += "\n";
            };
        string dppLog = "";
        for (const auto &Info : Rule15Result.DeallocCalls) {
          const Instruction *I = Info.Call;
          if (!I)
            continue;
          if (!Info.HasUseBeforeKill)
            continue;
          if (!PrintSafe && Info.IsSafe)
            continue;
          const Function *F = I->getFunction();
          StringRef FuncName = F ? F->getName() : "<unknown>";
          dppLog += "[dealloc] func=" + FuncName.str();
          dppLog += " callee=" + Info.CalleeName.str();
          dppLog += " safe=" + std::to_string(Info.IsSafe ? 1 : 0);
          dppLog += " kill=" + std::to_string(Info.HasStoreKill ? 1 : 0);
          dppLog += " use=" + std::to_string(Info.HasUseBeforeKill ? 1 : 0);
          dppLog += " escape=" + std::to_string(Info.HasEscapeRisk ? 1 : 0);
          dppLog += " limit=" + std::to_string(Info.LimitExceeded ? 1 : 0);

          DebugLoc Loc = I->getDebugLoc();
          if (Loc) {
            dppLog += " ";
            dppLog += Loc->getFilename().str();
            dppLog += ":" + std::to_string(Loc.getLine());
            if (Loc.getCol())
              dppLog += ":" + std::to_string(Loc.getCol());
          }
          dppLog += "\n";

          std::string InstStr;
          raw_string_ostream RSO(InstStr);
          RSO << *I;
          RSO.flush();
          dppLog += "  " + InstStr + "\n";
          appendInstDetail(dppLog, "anchor", I);
          llvm::SmallVector<const Function *, 8> AnchorPathGlobal =
              buildAnchorPathFromInfo(Info, I);

	          if (!Info.DefOriginValues.empty()) {
	            dppLog += "  deforigin.count=" +
	                      std::to_string(Info.DefOriginValues.size()) + "\n";
            for (size_t DI = 0; DI < Info.DefOriginValues.size(); ++DI) {
              const Value *DV = Info.DefOriginValues[DI];
              dppLog += "  deforigin[" + std::to_string(DI) + "].value=";
              if (DV) {
                std::string VS;
                raw_string_ostream VOS(VS);
                VOS << *DV;
                VOS.flush();
                dppLog += VS;
              } else {
                dppLog += "<null>";
              }
              dppLog += "\n";
              const auto *DIInst = dyn_cast_or_null<Instruction>(DV);
              if (DIInst)
                appendInstDetail(dppLog,
                                 ("deforigin[" + std::to_string(DI) + "]").c_str(),
                                 DIInst);
            }
          }
          dppLog += "--------------------------------------------------------------\n";

          if (!Info.UseTraces.empty()) {
            dppLog += "  use.paths=" + std::to_string(Info.UseTraces.size()) + "\n";
            // 按要求输出 in/out 关键节点 ID，便于后续按图重建值流切片。
            auto appendNodeIds = [&](llvm::StringRef Name,
                                     const llvm::SmallVector<unsigned, 8> &Ids) {
              dppLog += Name.str();
              dppLog += "=";
              if (Ids.empty()) {
                dppLog += "[]";
                return;
              }
              dppLog += "[";
              for (size_t I = 0; I < Ids.size(); ++I) {
                if (I)
                  dppLog += ",";
                dppLog += std::to_string(Ids[I]);
              }
              dppLog += "]";
            };
            for (size_t UI = 0; UI < Info.UseTraces.size(); ++UI) {
              const auto &UT = Info.UseTraces[UI];
              dppLog += "  use.path[" + std::to_string(UI) + "]=";
              bool FirstF = true;
              for (const Function *PF : UT.FuncPath) {
                if (!PF)
                  continue;
                if (!FirstF)
                  dppLog += "->";
                dppLog += PF->getName().str();
                FirstF = false;
              }
              if (FirstF)
                dppLog += "<unknown>";
              dppLog += "\n";

              dppLog += "  use.inst[" + std::to_string(UI) + "]=";
              if (UT.UseInst) {
                std::string UseInstStr;
                raw_string_ostream UOS(UseInstStr);
                UOS << *UT.UseInst;
                UOS.flush();
                dppLog += UseInstStr;
              } else {
                dppLog += "<null>";
              }
              dppLog += "\n";
              appendInstDetail(dppLog, ("use[" + std::to_string(UI) + "]").c_str(),
                               UT.UseInst);

              appendInstDetail(
                  dppLog, ("use.anchor[" + std::to_string(UI) + "]").c_str(),
                  UT.ContextAnchorInst);
              llvm::SmallVector<const Function *, 8> UseAnchorPath;
              if (UT.ContextAnchorInst && !UT.Calls.empty()) {
                const Function *AnchorFunc = UT.ContextAnchorInst->getFunction();
                bool HitAnchor = false;
                for (const CallBase *CB : UT.Calls) {
                  if (!CB)
                    continue;
                  appendPathFuncAdj(UseAnchorPath, CB->getFunction());
                  const Function *Callee = CB->getCalledFunction();
                  appendPathFuncAdj(UseAnchorPath, Callee);
                  if (AnchorFunc && Callee == AnchorFunc) {
                    HitAnchor = true;
                    break;
                  }
                }
                if (!HitAnchor)
                  UseAnchorPath.clear();
              }
              if (UseAnchorPath.empty())
                UseAnchorPath = AnchorPathGlobal;
              if (UseAnchorPath.empty() && UT.ContextAnchorInst)
                appendPathFuncAdj(UseAnchorPath, UT.ContextAnchorInst->getFunction());
              appendFuncPathLine(
                  dppLog, ("use.anchor.path[" + std::to_string(UI) + "]").c_str(),
                  UseAnchorPath);
              dppLog += "  use.deforigin[" + std::to_string(UI) + "].mssaphi=" +
                        std::to_string(UT.ContextDefOriginMSSAPhiId) + "\n";
              appendInstDetail(
                  dppLog, ("use.deforigin[" + std::to_string(UI) + "]").c_str(),
                  UT.ContextDefOriginInst);

              dppLog += "  use.callsites[" + std::to_string(UI) + "]=" +
                        std::to_string(UT.Calls.size()) + "\n";
              for (size_t CI = 0; CI < UT.Calls.size(); ++CI) {
                const CallBase *CB = UT.Calls[CI];
                const Instruction *CSI = dyn_cast_or_null<Instruction>(CB);
                appendInstDetail(dppLog,
                                 ("use.callsite[" + std::to_string(UI) + "." +
                                  std::to_string(CI) + "]")
                                     .c_str(),
                                 CSI);
              }

              dppLog += "  use.inout[" + std::to_string(UI) + "] ";
              appendNodeIds("formalin", UT.FormalInNodeIds);
              dppLog += " ";
              appendNodeIds("actualin", UT.ActualInNodeIds);
              dppLog += " ";
              appendNodeIds("formalout", UT.FormalOutNodeIds);
              dppLog += " ";
              appendNodeIds("actualout", UT.ActualOutNodeIds);
              dppLog += " ";
              appendNodeIds("mssaphi", UT.MSSAPhiNodeIds);
              dppLog += " ";
              appendNodeIds("origin_store", UT.OriginStoreNodeIds);
              dppLog += "\n";
            }
          }

          // 中文注释：risk.chain 日志优先展示 use/free sink 链；
          // 若缺失则回退到 anchor 链，保证兼容旧数据结构。
          if (!Info.IsSafe) {
            auto appendRiskChains = [&](const auto &Chains) {
            unsigned ChainIdx = 0;
            for (const auto &ChainInfo : Chains) {
              dppLog += "  risk.chain[" + std::to_string(ChainIdx) + "]: ";
              bool First = true;
              // 中文注释：调用链按“最外层 -> 最内层”输出，与 map/插桩顺序保持一致。
              for (const CallBase *CB : ChainInfo.Calls) {
                if (!CB)
                  continue;
                StringRef Caller =
                    CB->getFunction() ? CB->getFunction()->getName() : "<unknown>";
                StringRef Callee = "<indirect>";
                if (const Function *CF = CB->getCalledFunction())
                  Callee = CF->getName();
                if (!First)
                  dppLog += " -> ";
                dppLog += Caller.str() + "/" + Callee.str();
                First = false;
              }
              if (!First)
                dppLog += " -> ";
              dppLog += "free(" + Info.CalleeName.str() + ")\n";

              dppLog += "  risk.callsites[" + std::to_string(ChainIdx) + "]: ";
              bool FirstSite = true;
              for (const CallBase *CB : ChainInfo.Calls) {
                if (!CB)
                  continue;
                if (!FirstSite)
                  dppLog += "; ";
                StringRef Caller =
                    CB->getFunction() ? CB->getFunction()->getName() : "<unknown>";
                dppLog += Caller.str();
                DebugLoc CDL = CB->getDebugLoc();
                if (CDL) {
                  dppLog += " ";
                  dppLog += CDL->getFilename().str();
                  dppLog += ":" + std::to_string(CDL.getLine());
                  if (CDL.getCol())
                    dppLog += ":" + std::to_string(CDL.getCol());
                }
                FirstSite = false;
              }
              dppLog += "\n";

              if (!ChainInfo.Calls.empty()) {
                const CallBase *Outer = ChainInfo.Calls.front();
                DebugLoc ODL = Outer ? Outer->getDebugLoc() : DebugLoc();
                dppLog += "  risk.outer[" + std::to_string(ChainIdx) + "]: ";
                if (Outer && Outer->getFunction())
                  dppLog += Outer->getFunction()->getName().str();
                else
                  dppLog += "<unknown>";
                if (ODL) {
                  dppLog += " ";
                  dppLog += ODL->getFilename().str();
                  dppLog += ":" + std::to_string(ODL.getLine());
                  if (ODL.getCol())
                    dppLog += ":" + std::to_string(ODL.getCol());
                }
                dppLog += "\n";
              }
              ++ChainIdx;
            }
            };
            if (!Info.UseChains.empty())
              appendRiskChains(Info.UseChains);
            else if (!Info.RiskChains.empty())
              appendRiskChains(Info.RiskChains);
          }
        }

        if (!dppLog.empty())
          errs() << dppLog << "\n";

        Result.FilteredInstructions.insert(Rule15Set.begin(), Rule15Set.end());
        totalDataPointers.insert(Rule15Set.begin(), Rule15Set.end());

        errs() << ruleNum << ":: " << totalDataPointers.size() << "(" << totalDataObjects << ") "
        << Rule15Set.size() << "(" << Rule15Objects.size() << ") " << "\n";
    }
    else {
        //errs() << "Before rule results..\n";
        auto Rule1Result = AM.getResult<DPPRule1G>(M);
        auto Rule2Result = AM.getResult<DPPRule2G>(M);
        auto Rule3Result = AM.getResult<DPPRule3G>(M);
        //auto Rule4Result = AM.getResult<DPPRule4G>(M);
        auto Rule5Result = AM.getResult<DPPRule5G>(M);
        auto Rule6Result = AM.getResult<DPPRule6G>(M);
        auto Rule7Result = AM.getResult<DPPRule7G>(M);
        auto Rule8Result = AM.getResult<DPPRule8G>(M);
        auto Rule9Result = AM.getResult<DPPRule9G>(M);
        //auto Rule10Result = AM.getResult<DPPRule10G>(M);

        //errs() << "After rule results..\n";

        /// filter rule 2
        //auto FilteredRule2Result = filterObjects(Rule2Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);

        /// filter rule 3
        //auto FilteredRule3Result = filterObjects(Rule3Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);

        /// filter rule 6
        //auto FilteredRule6Result = filterObjects(Rule6Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);

        /// filter rule 7
        //auto FilteredRule7Result = filterObjects(Rule7Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);

        /// filter rule 8 by considering buffers that are dependent on user, i.e., tainted
        //auto FilteredRule8Result = filterObjects(Rule8Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);
        //errs() << "Before size = " << Rule8Result.PrioritizedPtrMap.size() << " After = " << FilteredRule8Result.size() << "\n";

        /// filter rule 9
        //auto FilteredRule9Result = filterObjects(Rule9Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);

        /// filter rule 10
        //auto FilteredRule10Result = filterObjects(Rule10Result.PrioritizedPtrMap, Rule1Result.PrioritizedPtrMap);

        auto Rule1Objects = getDataObjects(Rule1Result.PrioritizedPtrMap);
        auto Rule2Objects = getDataObjects(Rule2Result.PrioritizedPtrMap);
        auto Rule3Objects = getDataObjects(Rule3Result.PrioritizedPtrMap);
        //auto Rule4Objects = getDataObjects(Rule4Result.PrioritizedPtrMap);
        auto Rule5Objects = getDataObjects(Rule5Result.PrioritizedPtrMap);
        auto Rule6Objects = getDataObjects(Rule6Result.PrioritizedPtrMap);
        auto Rule7Objects = getDataObjects(Rule7Result.PrioritizedPtrMap);
        auto Rule8Objects = getDataObjects(Rule8Result.PrioritizedPtrMap);
        auto Rule9Objects = getDataObjects(Rule9Result.PrioritizedPtrMap);
        //auto Rule10Objects = getDataObjects(Rule10Result.PrioritizedPtrMap);

        auto Rule1Set = getDataPointersToObjects(Rule1Result.PrioritizedPtrMap, svfg);
        auto Rule2Set = getDataPointersToObjects(Rule2Result.PrioritizedPtrMap, svfg);
        auto Rule3Set = getDataPointersToObjects(Rule3Result.PrioritizedPtrMap, svfg);
        //auto Rule4Set = getDataPointersToObjects(Rule4Result.PrioritizedPtrMap, svfg);
        auto Rule5Set = getDataPointersToObjects(Rule5Result.PrioritizedPtrMap, svfg);
        auto Rule6Set = getDataPointersToObjects(Rule6Result.PrioritizedPtrMap, svfg);
        auto Rule7Set = getDataPointersToObjects(Rule7Result.PrioritizedPtrMap, svfg);
        auto Rule8Set = getDataPointersToObjects(Rule8Result.PrioritizedPtrMap, svfg);
        auto Rule9Set = getDataPointersToObjects(Rule9Result.PrioritizedPtrMap, svfg);
        //auto Rule10Set = getDataPointersToObjects(Rule10Result.PrioritizedPtrMap, svfg);
        



        /// compute total data pointers, i.e., load/store instructions
        ValSet CombinedSet;
        //CombinedSet.insert(Rule1Set.begin(), Rule1Set.end());
        CombinedSet.insert(Rule2Set.begin(), Rule2Set.end());
        CombinedSet.insert(Rule3Set.begin(), Rule3Set.end());
        //CombinedSet.insert(Rule4Set.begin(), Rule4Set.end());
        CombinedSet.insert(Rule5Set.begin(), Rule5Set.end());
        CombinedSet.insert(Rule6Set.begin(), Rule6Set.end());
        CombinedSet.insert(Rule7Set.begin(), Rule7Set.end());
        CombinedSet.insert(Rule8Set.begin(), Rule8Set.end());
        CombinedSet.insert(Rule9Set.begin(), Rule9Set.end());
        //CombinedSet.insert(Rule10Set.begin(), Rule10Set.end());
        //CombinedSet.insert(Rule10Set.begin(), Rule10Set.end()); // 启用


        /// store the load/store instructions in result
        //Result.FilteredInstructions.insert(CombinedSet.begin(), CombinedSet.end());

        /// compute total objects
        ValSet CombinedObjects;
        //CombinedObjects.insert(Rule1Objects.begin(), Rule1Objects.end());
        CombinedObjects.insert(Rule2Objects.begin(), Rule2Objects.end());
        CombinedObjects.insert(Rule3Objects.begin(), Rule3Objects.end());
        //CombinedObjects.insert(Rule4Objects.begin(), Rule4Objects.end());
        CombinedObjects.insert(Rule5Objects.begin(), Rule5Objects.end());
        CombinedObjects.insert(Rule6Objects.begin(), Rule6Objects.end());
        CombinedObjects.insert(Rule7Objects.begin(), Rule7Objects.end());
        CombinedObjects.insert(Rule8Objects.begin(), Rule8Objects.end());
        CombinedObjects.insert(Rule9Objects.begin(), Rule9Objects.end());
        //CombinedObjects.insert(Rule10Objects.begin(), Rule10Objects.end());
        //CombinedObjects.insert(Rule10Objects.begin(), Rule10Objects.end()); // 启用


        /// Rank data object based number of times various rules flag them
        DPPMap DObjRanks;
        for (auto DObj: CombinedObjects) {
            //DObjRanks.try_emplace(DObj, 10);
            //DObjRanks.try_emplace(DObj, 20);
            //errs() << "Look up " << DObjRanks.lookup(DObj) << "\n";
            if (Rule2Objects.contains(DObj)) {
                if (DObjRanks.find(DObj) != DObjRanks.end()) {
                    auto rank = DObjRanks.lookup(DObj);
                    DObjRanks.erase(DObj);
                    DObjRanks.try_emplace(DObj, rank+1);
                } else {
                    DObjRanks.try_emplace(DObj, 1);
                }
            }

            if (Rule3Objects.contains(DObj)) {
                if (DObjRanks.find(DObj) != DObjRanks.end()) {
                    auto rank = DObjRanks.lookup(DObj);
                    DObjRanks.erase(DObj);
                    DObjRanks.try_emplace(DObj, rank+1);
                } else {
                    DObjRanks.try_emplace(DObj, 1);
                }
            }

            if (Rule5Objects.contains(DObj)) {
                if (DObjRanks.find(DObj) != DObjRanks.end()) {
                    auto rank = DObjRanks.lookup(DObj);
                    DObjRanks.erase(DObj);
                    DObjRanks.try_emplace(DObj, rank+1);
                } else {
                    DObjRanks.try_emplace(DObj, 1);
                }
            }

            if (Rule6Objects.contains(DObj)) {
                if (DObjRanks.find(DObj) != DObjRanks.end()) {
                    auto rank = DObjRanks.lookup(DObj);
                    DObjRanks.erase(DObj);
                    DObjRanks.try_emplace(DObj, rank+1);
                } else {
                    DObjRanks.try_emplace(DObj, 1);
                }
            }

            if (Rule7Objects.contains(DObj)) {
                if (DObjRanks.find(DObj) != DObjRanks.end()) {
                    auto rank = DObjRanks.lookup(DObj);
                    DObjRanks.erase(DObj);
                    DObjRanks.try_emplace(DObj, rank+1);
                } else {
                    DObjRanks.try_emplace(DObj, 1);
                }
            }

           if (Rule8Objects.contains(DObj)) {
                if (DObjRanks.find(DObj) != DObjRanks.end()) {
                    auto rank = DObjRanks.lookup(DObj);
                    DObjRanks.erase(DObj);
                    DObjRanks.try_emplace(DObj, rank+1);
                } else {
                    DObjRanks.try_emplace(DObj, 1);
                }
            }

            if (Rule9Objects.contains(DObj)) {
                if (DObjRanks.find(DObj) != DObjRanks.end()) {
                    auto rank = DObjRanks.lookup(DObj);
                    DObjRanks.erase(DObj);
                    DObjRanks.try_emplace(DObj, rank+1);
                } else {
                    DObjRanks.try_emplace(DObj, 1);
                }
            }

            /*if (Rule10Objects.contains(DObj)) {
                if (DObjRanks.find(DObj) != DObjRanks.end()) {
                    auto rank = DObjRanks.lookup(DObj);
                    DObjRanks.erase(DObj);
                    DObjRanks.try_emplace(DObj, rank+1);
                } else {
                    DObjRanks.try_emplace(DObj, 1);
                }
            }*/
        }
        

        //std::vector<std::pair<const Value *, int>> DObjItems;
        std::vector<ObjectInfo> DObjItems;
        for (auto Item: DObjRanks) {
            auto Pointers = GetCompleteUsers(Item.getFirst(), svfg);
            auto LoadStorePtrs = getDataPointersToObject2(Item.getFirst(), svfg);
            ObjectInfo Obj = {Item.getFirst(), Item.getSecond(), static_cast<int>(LoadStorePtrs.size())};
            //DObjItems.push_back(std::make_pair(Item.getFirst(),
                                        //       Item.getSecond() * (0.5*Pointers.size() + 0.5*LoadStorePtrs.size())));
            DObjItems.push_back(Obj);
        }

        //auto cmp = [](std::pair<const Value *, int> const & a, std::pair<const Value *, int> const & b) {
          //  return a.second != b.second?  a.second > b.second : a.first > b.first;
        //};

        auto cmp = [](ObjectInfo const & a, ObjectInfo const & b) {
            return a.NumRulesFlagObj != b.NumRulesFlagObj?  a.NumRulesFlagObj > b.NumRulesFlagObj : a.NumPointers > b.NumPointers;
        };

        std::sort(DObjItems.begin(), DObjItems.end(), cmp);

        auto topk = int(round(DObjItems.size() * DPP::getNumTopKDObjs() / 100.0)); //top-k percent of data objects

        if (topk < 1)
            topk = 1;

        /// write some logs to file
        string dppLog = "#################### SUMMARY: " + to_string(topk) +" data objects #########################\n";

        errs() << "Top k = " << topk << "\n";

        int count = 0;
        for(auto Item: DObjItems) {
          if (count >= topk)
            break;
          count++;

          auto LoadStorePtrs = getDataPointersToObject2(Item.Obj, svfg);
          Result.FilteredInstructions.insert(LoadStorePtrs.begin(),
                                             LoadStorePtrs.end());

          auto SVFNode = getVFGNodeFromValue(pag, svfg, Item.Obj);
          //errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t"
            //     << Item.NumPointers << "\n";
          dppLog += SVFNode->toString() + "\t" +
                    to_string(Item.NumRulesFlagObj) + "\t" + //规则数量
                    to_string(Item.NumPointers) + "\t" +
                    "func=" + getValueContextName(Item.Obj) + "\n"; //指向数据的指针数量
          dppLog += "--------------------------------------------------------------\n";
        }

/*
        int count = 0;
        int lastItemNumRulesFlagObj = 0;
        int lastItemNumPointers = 0;
        for(auto Item: DObjItems) {
            if (count >= topk) break;
            count++;
            //errs() << *Item.first << "============>" << Item.second << "\n";
            lastItemNumRulesFlagObj = Item.NumRulesFlagObj;
            lastItemNumPointers = Item.NumPointers;
        }
        int actual_objects = 0;
        for(auto Item: DObjItems) {
            if (lastItemNumRulesFlagObj > 0 && Item.NumRulesFlagObj >= lastItemNumRulesFlagObj &&
            Item.NumPointers >= lastItemNumPointers) {
                actual_objects++;
                auto SVFNode = getVFGNodeFromValue(pag, svfg, Item.Obj);
                errs() << SVFNode->toString() << "\t" << Item.NumRulesFlagObj << "\t" << Item.NumPointers << "\n";
                dppLog += SVFNode->toString() + "\t" +
                        to_string(Item.NumRulesFlagObj) + "\t" +
                        to_string(Item.NumPointers) + "\n";
                dppLog += "--------------------------------------------------------------\n";
            }
        }*/


        /// Also store the objects
        /// it's done inside dobj items print loop
        //Result.FilteredInstructions.insert(CombinedObjects.begin(), CombinedObjects.end());

        /// in case, tht total pointer calculation missed some pointers
        totalDataPointers.insert(CombinedSet.begin(), CombinedSet.end());

        //errs() << "\nTOP-K = " + to_string(topk) + ", Actual = " + to_string(actual_objects) + "\n";

        //errs() << totalDataPointers.size() << "(" << totalDataObjects << ") "
        //<< Rule1Set.size() << "(" << Rule1Objects.size() << ") "
        //<< Rule2Set.size() << "(" << Rule2Objects.size() << ") "
        //<< Rule3Set.size() << "(" << Rule3Objects.size() << ") "
        // //        << Rule4Set.size() << "(" << Rule4Objects.size() << ") "
        //<< " - "
        //<< Rule5Set.size() << "(" << Rule5Objects.size() << ") "
        //<< Rule6Set.size() << "(" << Rule6Objects.size() << ") "
        //<< Rule7Set.size() << "(" << Rule7Objects.size() << ") "
        //<< Rule8Set.size() << "(" << Rule8Objects.size() << ") "
        //<< Rule9Set.size() << "(" << Rule9Objects.size() << ") "
        //<< CombinedSet.size() << "(" << CombinedObjects.size() << ") " << "\n";

        dppLog += "\nTOP-K = " + to_string(topk) + ", Actual = " + to_string(/*actual_objects*/0) + "\n"
                +"ptr总数和对象总数"+ to_string(totalDataPointers.size()) + "(" + to_string(totalDataObjects) + ") \n"
                +"污点ptr数和对象数"+ to_string(Rule1Set.size()) + "(" + to_string(Rule1Objects.size()) + ") \n"
                +"规则1：位于分支的ptr总数和对象总数"+ to_string(Rule2Set.size()) + "(" + to_string(Rule2Objects.size()) + ") \n"
                +"规则2：位于循环的ptr总数和对象总数"+ to_string(Rule3Set.size()) + "(" + to_string(Rule3Objects.size()) + ") \n"
                //        << Rule4Set.size() << "(" << Rule4Objects.size() << ") "
                + " - \n"
                +"规则3：靠近缓冲区的对象的ptr总数和对象总数"+ to_string(Rule5Set.size()) + "(" + to_string(Rule5Objects.size()) + ") \n"
                +"规则4：被内存库函数使用的对象的ptr总数和对象总数"+ to_string(Rule6Set.size()) + "(" + to_string(Rule6Objects.size()) + ") \n"
                +"规则5：被类型转换指令使用的对象的ptr总数和对象总数"+ to_string(Rule7Set.size()) + "(" + to_string(Rule7Objects.size()) + ") \n"
                +"规则6：ssa和osov检查的oob的ptr总数和对象总数"+ to_string(Rule8Set.size()) + "(" + to_string(Rule8Objects.size()) + ") \n"
                +"规则7：无限制的内存分配对象的ptr总数和对象总数"+ to_string(Rule9Set.size()) + "(" + to_string(Rule9Objects.size()) + ") \n"
                //+"规则8：uaf/df的ptr总数和对象总数"+ to_string(Rule10Set.size()) + "(" + to_string(Rule10Objects.size()) + ") "
                + to_string(CombinedSet.size()) + "(" + to_string(CombinedObjects.size()) + ") " + "\n";


        /*dppLog += "====================HERE STARTS ALL THE OBJECTS=====================\n";
        for(auto Item: AllDataObjects) {
            ///skip if prioritized objects have this item
            if (CombinedObjects.find(Item) != CombinedObjects.end())
                continue;

            auto SVFNode = getVFGNodeFromValue(pag, svfg, Item);
            dppLog += SVFNode->toString() + "\n";
            dppLog += "--------------------------------------------------------------\n";
        }*/

        //DPP::writeDPPLogsToFile(dppLog);
        errs() << dppLog << "\n";
    }

    return Result;
}

PreservedAnalyses DPPAnalysisPrinterPass::run(Module &M, AnalysisManager<Module> &AM) {
  OS << "Data Pointer Prioritization Analysis\n";

  auto Results = AM.getResult<DPPAnalysis>(M);
  Results.print(OS);

  return PreservedAnalyses::all();
}

raw_ostream &DPPAnalysisResult::print(raw_ostream &OS) const {
    //OS << "DPP Analysis:\n";

    return OS;
}
