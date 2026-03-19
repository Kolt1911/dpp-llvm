//
// Created by salman on 7/26/21.
//
#include <chrono>
#include <iostream>

#include "llvm/DPP/SVFInitPass.h"

#include "Graphs/SVFG.h"
#include "SVF-FE/LLVMUtil.h"
#include "SVF-FE/PAGBuilder.h"
#include "WPA/Andersen.h"
//#include "WPA/Steensgaard.h"//field-sensitive应该是./bin/opt ... -pre-field-sensitive=false --dpp-rule=rule10 -disable-output
#include "WPA/FlowSensitive.h"
#include "WPA/VersionedFlowSensitive.h"//应该是加速流敏感分析的d

#include "DDA/ContextDDA.h"
#include "DDA/DDAClient.h"
#include "Graphs/SVFGNode.h"

//MemModel和PointerAnalysis有fieldsensitive
#define DEBUG_TYPE "SVFInitPass"

using namespace llvm;
using namespace llvm::DPP;
using namespace SVF;


[[maybe_unused]] const char SVFInitPass::RuleName[] = "SVFInitPass";
AnalysisKey SVFInitPass::Key;


SVFInitPass::Result SVFInitPass::run(Module &M, AnalysisManager<Module> &AM) {
    Result Result {};

    using std::chrono::high_resolution_clock;
    using std::chrono::duration;
    duration<double, std::milli> runtime_ms;

    auto t1 = high_resolution_clock::now();

    SVFModule* svfModule = LLVMModuleSet::getLLVMModuleSet()->buildSVFModule(M);
    //svfModule->buildSymbolTableInfo();

    /// Build Program Assignment Graph (PAG)
    PAGBuilder builder;
    PAG* pag = builder.build(svfModule);//pag build is fast

    auto *ddaclient = new DDAClient(svfModule);
    //PointerAnalysis *cdda = new ContextDDA(pag, ddaclient); // 或 FlowDDA

    /// Create Andersen's pointer analysis (flow-insensitive)
    //Steensgaard* ander = Steensgaard::createSteensgaard(pag);
    Andersen* ander = AndersenWaveDiff::createAndersenWaveDiff(pag);
    //VersionedFlowSensitive * ander = VersionedFlowSensitive::createVFSWPA(pag);
    //FlowSensitiveTBHC * ander = new FlowSensitiveTBHC(pag);

    /// Call Graph
    PTACallGraph* callgraph = ander->getPTACallGraph();

    /// Sparse value-flow graph (SVFG)
    // 对齐 wpa -ander -svfg 的构建路径：启用 SVFGWithIndCall。
    SVFGBuilder svfBuilder(/*SVFGWithIndCall*/ true);
    SVFG* svfg = svfBuilder.buildFullSVFGWithoutOPT(ander);

    auto t2 = high_resolution_clock::now();

    runtime_ms = t2 - t1;
    std::cout.precision(2);
    std::cout << "SVF Initialization Done, time taken = " << std::fixed << runtime_ms.count()/1000 << "\n";

    Result.SVFParams.pag = pag;
    Result.SVFParams.CallGraph = callgraph;
    Result.SVFParams.svfg = svfg;
    Result.SVFParams.dda = ddaclient;
    Result.SVFParams.ddaContext = nullptr;//static_cast<ContextDDA*>(cdda);

    // 建立 Inst -> StmtSVFGNode 映射
    if (svfg) {
        for (auto It = svfg->begin(), End = svfg->end(); It != End; ++It) {
            if (const auto *Stmt = SVFUtil::dyn_cast<SVF::StmtSVFGNode>(It->second)) {
                if (const llvm::Instruction *I = llvm::dyn_cast_or_null<llvm::Instruction>(Stmt->getInst())) {
                    Result.SVFParams.InstToSVFG[I] = Stmt;
                }
            }
        }
    }

    return Result;
}
