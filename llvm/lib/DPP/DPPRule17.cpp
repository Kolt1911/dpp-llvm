//
// Created by salman on 3/8/21.
//
#include <queue>
#include "set"
#include <chrono>
#include <cstdlib>
#include <cstring>

#include "llvm/DPP/SVFInitPass.h"
#include "llvm/DPP/DPPRule17.h"

#include "Graphs/SVFG.h"
#include "SVF-FE/LLVMUtil.h"
#include "SVF-FE/PAGBuilder.h"
#include "WPA/Andersen.h"

//DenseMap<const Value *, int32_t> Rule1Global(PAG *pag, PTACallGraph* callgraph, SVFG *svfg);

using namespace llvm;
using namespace llvm::DPP;
using namespace std;
using namespace SVF;

#define DEBUG_TYPE "DPPRule17"

AnalysisKey DPPRule17G::Key;
[[maybe_unused]] const char DPPRule17G::RuleName[] = "DPPRule17G";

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

void DPPRule17G::Rule1Init() {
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
        InputFunction17 Func = {StringRef(item->c_str()), 0, false};
        InputFunctions.try_emplace(Func.name, &Func);
    }
}


bool DPPRule17G::isInputReadingFunction(StringRef funcName) {
    if (InputFunctions.find(funcName) != InputFunctions.end())
        return true;
    return false;
}

unsigned int DPPRule17G::getInputArgStart(StringRef funcName) {
    return InputFunctions.lookup(funcName)->inputArgStart;
}

const VFGNode* DPPRule17G::getVFGNodeFromValue(PAG *pag, SVFG *svfg, const Value *val) {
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

DenseSet<SVF::PAGNode *> DPPRule17G::getPointedObjectsByPtr(const Value *Ptr, SVFG *svfg) {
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
void DPPRule17G::updateTaintList(SVFG *svfg, const VFGNode* arg_vNode) {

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

DPPRule17G::Result DPPRule17G::run(Module &M, AnalysisManager<Module> &AM) {
    Result Result{};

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

raw_ostream &DPPRule17GResult::print(raw_ostream &OS) const {
    OS << "Prioritized data objects by Rule 1:\n";
    for (auto Ptr: PrioritizedPtrMap) {
        auto *const I = Ptr.getFirst();
        auto score = Ptr.getSecond();
        OS << *I << ", score = " << score << "\n";
    }
    errs() << "Total tainted data objects = " << PrioritizedPtrMap.size() << "\n";
    return OS;
}
