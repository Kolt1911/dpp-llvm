#include "llvm/DPP/DPPTraceInstr.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/Twine.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>

using namespace llvm;

namespace {

cl::opt<std::string> TraceTargetsFile(
    "dpp-trace-targets",
    cl::desc("File listing function:basicblock names to instrument"),
    cl::value_desc("path"), cl::init(""));

cl::opt<std::string> TraceOutputFile(
    "dpp-trace-output",
    cl::desc("File to append control-flow trace (instrumented basic blocks)"),
    cl::value_desc("path"), cl::init("dpp-trace.log"));

cl::opt<std::string> TraceMapFile(
    "dpp-trace-map-out",
    cl::desc("Optional file to record id-to-function:basicblock mapping"),
    cl::value_desc("path"), cl::init(""));

cl::opt<std::string> BBMapOutFile(
    "dpp-bb-map-out",
    cl::desc("Write bb_map.csv for instrumented basic blocks"),
    cl::value_desc("path"), cl::init("bb_map.csv"));

cl::opt<std::string> LifespanOutFile(
    "dpp-lifespan-out",
    cl::desc("Write lifespan.csv for risk lifespans (deduplicated)"),
    cl::value_desc("path"), cl::init("lifespan.csv"));

cl::opt<std::string> EvidenceMapOutFile(
    "dpp-evidence-map-out",
    cl::desc("Write evidence_map.csv for evidence state transitions/sinks"),
    cl::value_desc("path"), cl::init("evidence_map.csv"));

/// Parse targets file: each non-empty, non-comment line is "func:bb".
static StringMap<SmallVector<std::string, 8>> parseTargets() {
  StringMap<SmallVector<std::string, 8>> Map;
  if (TraceTargetsFile.empty())
    return Map;

  auto BufOrErr = MemoryBuffer::getFileOrSTDIN(TraceTargetsFile);
  if (!BufOrErr) {
    errs() << "[dpp-trace] cannot read targets file: " << TraceTargetsFile
           << "\n";
    return Map;
  }

  std::unique_ptr<MemoryBuffer> Buf = std::move(*BufOrErr);
  SmallVector<StringRef, 32> Lines;
  StringRef(Buf->getBuffer()).split(Lines, '\n', /*MaxSplit*/ -1,
                                    /*KeepEmpty*/ false);
  for (StringRef L : Lines) {
    L = L.trim();
    if (L.empty() || L.startswith("#"))
      continue;
    StringRef Func, BB;
    std::tie(Func, BB) = L.split(':');
    if (Func.empty() || BB.empty()) {
      errs() << "[dpp-trace] skip malformed line: " << L << "\n";
      continue;
    }
    Map[Func.str()].push_back(BB.str());
  }
  return Map;
}

/// Ensure logger helper exists: void __dpp_trace_log(i32 funcId, i32 bbId)
/// 中文注释：运行时热路径仅写内存环形缓冲，退出/崩溃时再批量 write 到文件。
static Function *getOrCreateLogger(Module &M) {
  LLVMContext &Ctx = M.getContext();
  Function *LogF = M.getFunction("__dpp_trace_log");
  if (LogF)
    return LogF;

  constexpr uint32_t TraceRingSlots = 4096; // 必须是 2 的幂
  constexpr uint32_t TraceRingMask = TraceRingSlots - 1;
  constexpr uint32_t TraceFlushEvery = 256;
  constexpr uint32_t TraceRecordBytes = 8; // i64: [func32 | bb32]

  Type *VoidTy = Type::getVoidTy(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  Type *I64Ty = Type::getInt64Ty(Ctx);
  Type *I8Ty = Type::getInt8Ty(Ctx);
  PointerType *I8PtrTy = PointerType::get(I8Ty, 0);
  Type *IntPtrTy = M.getDataLayout().getIntPtrType(Ctx);

  auto getOrCreateI32GV = [&](StringRef Name, int32_t Init,
                              unsigned AlignBytes) -> GlobalVariable * {
    auto *GV = dyn_cast_or_null<GlobalVariable>(M.getNamedValue(Name));
    if (GV)
      return GV;
    GV = new GlobalVariable(
        M, I32Ty, /*isConstant=*/false, GlobalValue::InternalLinkage,
        ConstantInt::get(I32Ty, Init), Name);
    GV->setAlignment(Align(AlignBytes));
    return GV;
  };

  // 中文注释：fd/索引均为 i32，兼容 AArch32 与 x86-64。
  GlobalVariable *FdGV = getOrCreateI32GV("__dpp_trace_fd", -1, 4);
  GlobalVariable *InitGV = getOrCreateI32GV("__dpp_trace_inited", 0, 4);
  GlobalVariable *InFlushGV = getOrCreateI32GV("__dpp_trace_in_flush", 0, 4);
  GlobalVariable *WriteIdxGV = getOrCreateI32GV("__dpp_trace_write_idx", 0, 4);
  GlobalVariable *FlushIdxGV = getOrCreateI32GV("__dpp_trace_flush_idx", 0, 4);
  GlobalVariable *CommittedIdxGV =
      getOrCreateI32GV("__dpp_trace_committed_idx", 0, 4);

  ArrayType *RingTy = ArrayType::get(I64Ty, TraceRingSlots);
  auto *RingGV =
      dyn_cast_or_null<GlobalVariable>(M.getNamedValue("__dpp_trace_ring"));
  if (!RingGV) {
    RingGV = new GlobalVariable(
        M, RingTy, /*isConstant=*/false, GlobalValue::InternalLinkage,
        ConstantAggregateZero::get(RingTy), "__dpp_trace_ring");
    RingGV->setAlignment(Align(8));
  }

  Constant *Zero32 = ConstantInt::get(I32Ty, 0);
  Constant *NegOne32 = ConstantInt::getSigned(I32Ty, -1);

  StringRef OutPath =
      TraceOutputFile.empty() ? StringRef("dpp-trace.log") : TraceOutputFile;
  Constant *OutPathConst = ConstantDataArray::getString(Ctx, OutPath, true);
  auto *OutPathGV = new GlobalVariable(
      M, OutPathConst->getType(), /*isConstant=*/true,
      GlobalValue::PrivateLinkage, OutPathConst, ".dpp.trace.outpath");
  OutPathGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  OutPathGV->setAlignment(Align(1));
  Constant *OutIdxs[] = {Zero32, Zero32};
  Constant *OutPathPtr = ConstantExpr::getInBoundsGetElementPtr(
      OutPathConst->getType(), OutPathGV, OutIdxs);

  // int open(const char*, int, ...);
  FunctionType *OpenTy = FunctionType::get(I32Ty, {I8PtrTy, I32Ty}, true);
  FunctionCallee OpenC = M.getOrInsertFunction("open", OpenTy);
  // ssize_t write(int, const void*, size_t);
  FunctionType *WriteTy =
      FunctionType::get(IntPtrTy, {I32Ty, I8PtrTy, IntPtrTy}, false);
  FunctionCallee WriteC = M.getOrInsertFunction("write", WriteTy);
  // int close(int);
  FunctionType *CloseTy = FunctionType::get(I32Ty, {I32Ty}, false);
  FunctionCallee CloseC = M.getOrInsertFunction("close", CloseTy);
  // int atexit(void (*)(void));
  FunctionType *ATy = FunctionType::get(I32Ty, {I8PtrTy}, false);
  FunctionCallee AtexitC = M.getOrInsertFunction("atexit", ATy);
  // sighandler_t signal(int, sighandler_t);
  FunctionType *SignalTy = FunctionType::get(I8PtrTy, {I32Ty, I8PtrTy}, false);
  FunctionCallee SignalC = M.getOrInsertFunction("signal", SignalTy);
  // void _exit(int);
  FunctionType *ExitTy = FunctionType::get(VoidTy, {I32Ty}, false);
  FunctionCallee ExitC = M.getOrInsertFunction("_exit", ExitTy);

  FunctionType *VoidNoArgTy = FunctionType::get(VoidTy, {}, false);
  FunctionType *SigHandlerTy = FunctionType::get(VoidTy, {I32Ty}, false);

  Function *FlushF = M.getFunction("__dpp_trace_flush_buffer");
  if (!FlushF)
    FlushF = Function::Create(VoidNoArgTy, GlobalValue::InternalLinkage,
                              "__dpp_trace_flush_buffer", &M);
  Function *FinalizeF = M.getFunction("__dpp_trace_finalize");
  if (!FinalizeF)
    FinalizeF = Function::Create(VoidNoArgTy, GlobalValue::InternalLinkage,
                                 "__dpp_trace_finalize", &M);
  Function *InitF = M.getFunction("__dpp_trace_init_once");
  if (!InitF)
    InitF = Function::Create(VoidNoArgTy, GlobalValue::InternalLinkage,
                             "__dpp_trace_init_once", &M);
  Function *SigF = M.getFunction("__dpp_trace_signal_handler");
  if (!SigF)
    SigF = Function::Create(SigHandlerTy, GlobalValue::InternalLinkage,
                            "__dpp_trace_signal_handler", &M);

  if (FlushF->empty()) {
    BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", FlushF);
    BasicBlock *FdOk = BasicBlock::Create(Ctx, "fd.ok", FlushF);
    BasicBlock *InFlush = BasicBlock::Create(Ctx, "inflush", FlushF);
    BasicBlock *TryFlush = BasicBlock::Create(Ctx, "try", FlushF);
    BasicBlock *Loop = BasicBlock::Create(Ctx, "loop", FlushF);
    BasicBlock *Advance = BasicBlock::Create(Ctx, "advance", FlushF);
    BasicBlock *Done = BasicBlock::Create(Ctx, "done", FlushF);
    BasicBlock *Ret = BasicBlock::Create(Ctx, "ret", FlushF);

    IRBuilder<> B(Entry);
    Value *Fd = B.CreateLoad(I32Ty, FdGV);
    Value *FdValid = B.CreateICmpSGE(Fd, Zero32);
    B.CreateCondBr(FdValid, FdOk, Ret);

    IRBuilder<> FdB(FdOk);
    Value *NowInFlush = FdB.CreateLoad(I32Ty, InFlushGV);
    Value *Already = FdB.CreateICmpNE(NowInFlush, Zero32);
    FdB.CreateCondBr(Already, Ret, InFlush);

    IRBuilder<> IFB(InFlush);
    IFB.CreateStore(ConstantInt::get(I32Ty, 1), InFlushGV);
    Value *RawFlush = IFB.CreateLoad(I32Ty, FlushIdxGV);
    Value *Committed = IFB.CreateLoad(I32Ty, CommittedIdxGV);
    Value *Delta = IFB.CreateSub(Committed, RawFlush);
    Value *Overflow =
        IFB.CreateICmpUGT(Delta, ConstantInt::get(I32Ty, TraceRingSlots));
    Value *AdjFlush =
        IFB.CreateSub(Committed, ConstantInt::get(I32Ty, TraceRingSlots));
    Value *SafeFlush = IFB.CreateSelect(Overflow, AdjFlush, RawFlush);
    Value *NeedFlush = IFB.CreateICmpNE(SafeFlush, Committed);
    IFB.CreateCondBr(NeedFlush, TryFlush, Done);

    IRBuilder<> TryB(TryFlush);
    TryB.CreateBr(Loop);

    IRBuilder<> LoopB(Loop);
    PHINode *Cur = LoopB.CreatePHI(I32Ty, 2);
    Cur->addIncoming(SafeFlush, TryFlush);
    Value *Slot = LoopB.CreateAnd(Cur, ConstantInt::get(I32Ty, TraceRingMask));
    Value *RecPtr = LoopB.CreateInBoundsGEP(
        RingTy, RingGV, {Zero32, Slot});
    Value *RecI8 = LoopB.CreateBitCast(RecPtr, I8PtrTy);
    LoopB.CreateCall(WriteC, {Fd, RecI8, ConstantInt::get(IntPtrTy, TraceRecordBytes)});
    Value *Next = LoopB.CreateAdd(Cur, ConstantInt::get(I32Ty, 1));
    Value *End = LoopB.CreateICmpEQ(Next, Committed);
    LoopB.CreateCondBr(End, Advance, Loop);

    Cur->addIncoming(Next, Loop);

    IRBuilder<> AdvB(Advance);
    AdvB.CreateStore(Committed, FlushIdxGV);
    AdvB.CreateBr(Done);

    IRBuilder<> DoneB(Done);
    DoneB.CreateStore(Zero32, InFlushGV);
    DoneB.CreateBr(Ret);

    IRBuilder<> RB(Ret);
    RB.CreateRetVoid();
  }

  if (FinalizeF->empty()) {
    BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", FinalizeF);
    BasicBlock *CloseBB = BasicBlock::Create(Ctx, "close", FinalizeF);
    BasicBlock *Ret = BasicBlock::Create(Ctx, "ret", FinalizeF);
    IRBuilder<> B(Entry);
    B.CreateCall(FlushF);
    Value *Fd = B.CreateLoad(I32Ty, FdGV);
    Value *FdValid = B.CreateICmpSGE(Fd, Zero32);
    B.CreateCondBr(FdValid, CloseBB, Ret);

    IRBuilder<> CB(CloseBB);
    CB.CreateCall(CloseC, {Fd});
    CB.CreateStore(NegOne32, FdGV);
    CB.CreateBr(Ret);

    IRBuilder<> RB(Ret);
    RB.CreateRetVoid();
  }

  if (SigF->empty()) {
    BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", SigF);
    IRBuilder<> B(Entry);
    Value *Sig = SigF->getArg(0);
    B.CreateCall(FlushF);
    Value *ExitCode = B.CreateAdd(Sig, ConstantInt::get(I32Ty, 128));
    B.CreateCall(ExitC, {ExitCode});
    B.CreateUnreachable();
  }

  if (InitF->empty()) {
    BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", InitF);
    BasicBlock *DoInit = BasicBlock::Create(Ctx, "do.init", InitF);
    BasicBlock *FdOk = BasicBlock::Create(Ctx, "fd.ok", InitF);
    BasicBlock *RegSig = BasicBlock::Create(Ctx, "reg.sig", InitF);
    BasicBlock *Ret = BasicBlock::Create(Ctx, "ret", InitF);
    IRBuilder<> B(Entry);
    Value *Inited = B.CreateLoad(I32Ty, InitGV);
    Value *Need = B.CreateICmpEQ(Inited, Zero32);
    B.CreateCondBr(Need, DoInit, Ret);

    IRBuilder<> IB(DoInit);
    // 中文注释：先置位，避免在信号/重入场景重复初始化。
    IB.CreateStore(ConstantInt::get(I32Ty, 1), InitGV);
    // O_WRONLY | O_CREAT | O_APPEND
    Value *Fd = IB.CreateCall(
        OpenC, {OutPathPtr, ConstantInt::get(I32Ty, 1 | 64 | 1024),
                ConstantInt::get(I32Ty, 0644)});
    IB.CreateStore(Fd, FdGV);
    Value *FdValid = IB.CreateICmpSGE(Fd, Zero32);
    IB.CreateCondBr(FdValid, FdOk, RegSig);

    IRBuilder<> FB(FdOk);
    Value *FinalPtr = FB.CreateBitCast(FinalizeF, I8PtrTy);
    FB.CreateCall(AtexitC, {FinalPtr});
    FB.CreateBr(RegSig);

    IRBuilder<> SB(RegSig);
    Value *SigPtr = SB.CreateBitCast(SigF, I8PtrTy);
    // 中文注释：信号路径只依赖 write/_exit，避免非异步信号安全调用。
    SB.CreateCall(SignalC, {ConstantInt::get(I32Ty, 6), SigPtr});  // SIGABRT
    SB.CreateCall(SignalC, {ConstantInt::get(I32Ty, 11), SigPtr}); // SIGSEGV
    SB.CreateCall(SignalC, {ConstantInt::get(I32Ty, 7), SigPtr});  // SIGBUS
    SB.CreateCall(SignalC, {ConstantInt::get(I32Ty, 4), SigPtr});  // SIGILL
    SB.CreateCall(SignalC, {ConstantInt::get(I32Ty, 8), SigPtr});  // SIGFPE
    SB.CreateBr(Ret);

    IRBuilder<> RB(Ret);
    RB.CreateRetVoid();
  }

  FunctionType *LogTy = FunctionType::get(VoidTy, {I32Ty, I32Ty}, false);
  LogF = Function::Create(LogTy, GlobalValue::InternalLinkage,
                          "__dpp_trace_log", &M);

  BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", LogF);
  BasicBlock *DoFlush = BasicBlock::Create(Ctx, "flush", LogF);
  BasicBlock *Ret = BasicBlock::Create(Ctx, "ret", LogF);
  IRBuilder<> B(Entry);
  B.CreateCall(InitF);
  Value *W = B.CreateLoad(I32Ty, WriteIdxGV);
  Value *Slot = B.CreateAnd(W, ConstantInt::get(I32Ty, TraceRingMask));
  Value *Func64 = B.CreateZExt(LogF->getArg(0), I64Ty);
  Value *BB64 = B.CreateZExt(LogF->getArg(1), I64Ty);
  Value *Packed = B.CreateOr(B.CreateShl(Func64, ConstantInt::get(I64Ty, 32)), BB64);
  Value *RecPtr = B.CreateInBoundsGEP(RingTy, RingGV, {Zero32, Slot});
  B.CreateStore(Packed, RecPtr);
  Value *Next = B.CreateAdd(W, ConstantInt::get(I32Ty, 1));
  B.CreateStore(Next, WriteIdxGV);
  // 中文注释：committed_idx 只在整条记录写完后更新，崩溃时避免半条脏记录。
  B.CreateStore(Next, CommittedIdxGV);
  Value *FlushTick =
      B.CreateAnd(Next, ConstantInt::get(I32Ty, TraceFlushEvery - 1));
  Value *NeedFlush = B.CreateICmpEQ(FlushTick, Zero32);
  B.CreateCondBr(NeedFlush, DoFlush, Ret);

  IRBuilder<> FB(DoFlush);
  FB.CreateCall(FlushF);
  FB.CreateBr(Ret);

  IRBuilder<> RB(Ret);
  RB.CreateRetVoid();

  return LogF;
}

static GlobalVariable *getOrCreateFlag(Module &M) {
  LLVMContext &Ctx = M.getContext();
  auto *GV = dyn_cast_or_null<GlobalVariable>(M.getNamedValue("__dpp_trace_flag"));
  if (GV)
    return GV;
  Type *I32Ty = Type::getInt32Ty(Ctx);
  GV = new GlobalVariable(
      M, I32Ty, /*isConstant=*/false, GlobalValue::InternalLinkage,
      ConstantInt::get(I32Ty, 0), "__dpp_trace_flag");
  GV->setAlignment(Align(4));
  return GV;
}

static Function *getOrCreateFlagInc(Module &M) {
  LLVMContext &Ctx = M.getContext();
  Function *F = M.getFunction("__dpp_trace_flag_inc");
  if (F)
    return F;
  Type *VoidTy = Type::getVoidTy(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  FunctionType *FTy = FunctionType::get(VoidTy, {}, /*isVarArg=*/false);
  F = Function::Create(FTy, GlobalValue::InternalLinkage,
                       "__dpp_trace_flag_inc", &M);
  BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", F);
  IRBuilder<> B(Entry);
  GlobalVariable *FlagGV = getOrCreateFlag(M);
  Value *Cur = B.CreateLoad(I32Ty, FlagGV);
  Value *Next = B.CreateAdd(Cur, ConstantInt::get(I32Ty, 1));
  B.CreateStore(Next, FlagGV);
  B.CreateRetVoid();
  return F;
}

static Function *getOrCreateFlagDec(Module &M) {
  LLVMContext &Ctx = M.getContext();
  Function *F = M.getFunction("__dpp_trace_flag_dec");
  if (F)
    return F;
  Type *VoidTy = Type::getVoidTy(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  FunctionType *FTy = FunctionType::get(VoidTy, {}, /*isVarArg=*/false);
  F = Function::Create(FTy, GlobalValue::InternalLinkage,
                       "__dpp_trace_flag_dec", &M);
  BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", F);
  IRBuilder<> B(Entry);
  GlobalVariable *FlagGV = getOrCreateFlag(M);
  Value *Cur = B.CreateLoad(I32Ty, FlagGV);
  Value *IsPos = B.CreateICmpUGT(Cur, ConstantInt::get(I32Ty, 0));
  Value *Dec = B.CreateSub(Cur, ConstantInt::get(I32Ty, 1));
  Value *Next = B.CreateSelect(IsPos, Dec, Cur);
  B.CreateStore(Next, FlagGV);
  B.CreateRetVoid();
  return F;
}

static Function *getOrCreateConditionalLogger(Module &M) {
  LLVMContext &Ctx = M.getContext();
  Function *LogIf = M.getFunction("__dpp_trace_log_if");
  if (LogIf)
    return LogIf;

  Function *LogF = getOrCreateLogger(M);
  Type *VoidTy = Type::getVoidTy(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  FunctionType *FTy = FunctionType::get(VoidTy, {I32Ty, I32Ty},
                                        /*isVarArg=*/false);
  LogIf = Function::Create(FTy, GlobalValue::InternalLinkage,
                           "__dpp_trace_log_if", &M);

  BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", LogIf);
  BasicBlock *LogBB = BasicBlock::Create(Ctx, "log", LogIf);
  BasicBlock *ExitBB = BasicBlock::Create(Ctx, "exit", LogIf);

  IRBuilder<> B(Entry);
  GlobalVariable *FlagGV = getOrCreateFlag(M);
  Value *Cur = B.CreateLoad(I32Ty, FlagGV);
  Value *IsPos = B.CreateICmpUGT(Cur, ConstantInt::get(I32Ty, 0));
  B.CreateCondBr(IsPos, LogBB, ExitBB);

  IRBuilder<> LogB(LogBB);
  Value *FuncID = LogIf->getArg(0);
  Value *BBID = LogIf->getArg(1);
  LogB.CreateCall(LogF, {FuncID, BBID});
  LogB.CreateBr(ExitBB);

  IRBuilder<> ExitB(ExitBB);
  ExitB.CreateRetVoid();

  return LogIf;
}

static void buildStableGlobalIds(
    Module &M, DenseMap<const Function *, uint32_t> &FuncId,
    DenseMap<const BasicBlock *, uint32_t> &BBIndex) {
  SmallVector<Function *, 64> Funcs;
  for (Function &F : M)
    if (!F.isDeclaration())
      Funcs.push_back(&F);

  std::sort(Funcs.begin(), Funcs.end(),
            [](const Function *A, const Function *B) {
              return A->getName() < B->getName();
            });

  uint32_t NextFuncId = 0;
  for (Function *F : Funcs) {
    FuncId[F] = NextFuncId++;
    uint32_t Idx = 0;
    for (BasicBlock &BB : *F)
      BBIndex[&BB] = Idx++;
  }
}

static void writeBBMapCSV(
    ArrayRef<const BasicBlock *> Blocks,
    const DenseMap<const Function *, uint32_t> &FuncId,
    const DenseMap<const BasicBlock *, uint32_t> &BBIndex) {
  if (BBMapOutFile.empty() || Blocks.empty())
    return;

  std::error_code EC;
  raw_fd_ostream OS(BBMapOutFile, EC, sys::fs::OF_Text);
  if (EC) {
    errs() << "[dpp-trace] cannot open bb_map file " << BBMapOutFile << ": "
           << EC.message() << "\n";
    return;
  }

  OS << "funcId,bbIndex,functionName,bbName\n";
  for (const BasicBlock *BB : Blocks) {
    if (!BB)
      continue;
    const Function *F = BB->getParent();
    if (!F)
      continue;
    auto FIt = FuncId.find(F);
    auto BIt = BBIndex.find(BB);
    if (FIt == FuncId.end() || BIt == BBIndex.end())
      continue;

    OS << FIt->second << "," << BIt->second << ",";
    OS << F->getName() << ",";
    if (BB->hasName())
      OS << BB->getName();
    OS << "\n";
  }
}

static const char *eventKindToString(DPPTraceEventKind K) {
  switch (K) {
  case DPPTraceEventKind::Alloc:
    return "ALLOC";
  case DPPTraceEventKind::Use:
    return "USE";
  case DPPTraceEventKind::Free:
    return "FREE";
  }
  return "UNKNOWN";
}

static const char *evidenceKindToString(DPPTraceEvidenceKind K) {
  switch (K) {
  case DPPTraceEvidenceKind::AnchorFree:
    return "ANCHOR_FREE";
  case DPPTraceEvidenceKind::UseSink:
    return "USE";
  case DPPTraceEvidenceKind::FreeSink:
    return "FREE";
  }
  return "UNKNOWN";
}

static const char *riskSiteTypeToString(DPPTraceRiskPlan::SiteType T) {
  switch (T) {
  case DPPTraceRiskPlan::SiteType::AnchorFree:
    return "ANCHOR_FREE";
  case DPPTraceRiskPlan::SiteType::UseSink:
    return "USE";
  case DPPTraceRiskPlan::SiteType::FreeSink:
    return "FREE";
  }
  return "UNKNOWN";
}

static uint32_t computeBitsForMax(uint32_t MaxVal) {
  uint32_t Bits = 0;
  while ((1u << Bits) <= MaxVal && Bits < 31)
    ++Bits;
  return Bits;
}

static uint32_t packEdgeCode(uint32_t FuncId, uint32_t BBId, uint32_t BBBits) {
  // 中文注释：调用边编码仅做位拼接，不使用哈希，保证常量时间开销。
  const uint64_t V = (static_cast<uint64_t>(FuncId) << BBBits) |
                     static_cast<uint64_t>(BBId);
  return static_cast<uint32_t>(V & 0xffffffffu);
}

static bool isKnownHeapFreeCall(const Instruction *I) {
  const auto *CB = dyn_cast_or_null<CallBase>(I);
  if (!CB)
    return false;
  const Function *Callee = CB->getCalledFunction();
  if (!Callee)
    return false;
  StringRef N = Callee->getName();
  // 中文注释：覆盖 C 与 C++ 常见释放接口名，避免把普通调用误当作 DF sink。
  return N == "free" || N == "_ZdlPv" || N == "_ZdaPv" || N == "_ZdlPvm" ||
         N == "_ZdaPvm" || N.contains("operator delete");
}

static GlobalVariable *getOrCreateEvidenceStateArray(Module &M,
                                                     uint32_t RiskSlotCount) {
  LLVMContext &Ctx = M.getContext();
  const uint32_t Slots = std::max<uint32_t>(RiskSlotCount, 1u);
  auto *GV = dyn_cast_or_null<GlobalVariable>(
      M.getNamedValue("__dpp_evidence_state"));
  if (GV)
    return GV;
  Type *I32Ty = Type::getInt32Ty(Ctx);
  ArrayType *ArrTy = ArrayType::get(I32Ty, Slots);
  GV = new GlobalVariable(M, ArrTy, /*isConstant=*/false,
                          GlobalValue::InternalLinkage,
                          ConstantAggregateZero::get(ArrTy),
                          "__dpp_evidence_state");
  GV->setAlignment(Align(4));
  return GV;
}

static GlobalVariable *getOrCreateEvidenceSeqGV(Module &M) {
  LLVMContext &Ctx = M.getContext();
  auto *GV = dyn_cast_or_null<GlobalVariable>(
      M.getNamedValue("__dpp_evidence_seq"));
  if (GV)
    return GV;
  Type *I32Ty = Type::getInt32Ty(Ctx);
  GV = new GlobalVariable(M, I32Ty, /*isConstant=*/false,
                          GlobalValue::InternalLinkage,
                          ConstantInt::get(I32Ty, 0), "__dpp_evidence_seq");
  GV->setAlignment(Align(4));
  return GV;
}

static Function *getOrCreateEvidenceEmit(Module &M) {
  LLVMContext &Ctx = M.getContext();
  Function *EmitF = M.getFunction("__dpp_evidence_emit");
  if (EmitF)
    return EmitF;

  Type *VoidTy = Type::getVoidTy(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  PointerType *I8PtrTy = PointerType::get(Type::getInt8Ty(Ctx), 0);

  FunctionType *FPrintfTy =
      FunctionType::get(I32Ty, {I8PtrTy, I8PtrTy}, /*isVarArg=*/true);
  FunctionCallee FPrintf = M.getOrInsertFunction("fprintf", FPrintfTy);

  FunctionType *FOpenTy =
      FunctionType::get(I8PtrTy, {I8PtrTy, I8PtrTy}, /*isVarArg=*/false);
  FunctionCallee FOpen = M.getOrInsertFunction("fopen", FOpenTy);

  FunctionType *FFlushTy =
      FunctionType::get(I32Ty, {I8PtrTy}, /*isVarArg=*/false);
  FunctionCallee FFlush = M.getOrInsertFunction("fflush", FFlushTy);

  Constant *Fmt =
      ConstantDataArray::getString(Ctx, "DPP_EVID %d %d %d %u\n", true);
  GlobalVariable *FmtGV =
      new GlobalVariable(M, Fmt->getType(), /*isConstant=*/true,
                         GlobalValue::PrivateLinkage, Fmt, ".dpp.evid.fmt");
  FmtGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  FmtGV->setAlignment(Align(1));

  Constant *Zero = ConstantInt::get(I32Ty, 0);
  Constant *Idxs[] = {Zero, Zero};
  Constant *FmtPtr =
      ConstantExpr::getInBoundsGetElementPtr(Fmt->getType(), FmtGV, Idxs);

  StringRef OutPath =
      TraceOutputFile.empty() ? StringRef("dpp-trace.log") : TraceOutputFile;
  Constant *OutPathConst = ConstantDataArray::getString(Ctx, OutPath, true);
  GlobalVariable *OutPathGV = new GlobalVariable(
      M, OutPathConst->getType(), /*isConstant=*/true,
      GlobalValue::PrivateLinkage, OutPathConst, ".dpp.evid.outpath");
  OutPathGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  OutPathGV->setAlignment(Align(1));
  Constant *OutPathPtr = ConstantExpr::getInBoundsGetElementPtr(
      OutPathConst->getType(), OutPathGV, Idxs);

  Constant *ModeConst = ConstantDataArray::getString(Ctx, "a", true);
  GlobalVariable *ModeGV = new GlobalVariable(
      M, ModeConst->getType(), /*isConstant=*/true, GlobalValue::PrivateLinkage,
      ModeConst, ".dpp.evid.mode");
  ModeGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  ModeGV->setAlignment(Align(1));
  Constant *ModePtr = ConstantExpr::getInBoundsGetElementPtr(
      ModeConst->getType(), ModeGV, Idxs);

  GlobalVariable *FileGV =
      dyn_cast_or_null<GlobalVariable>(M.getNamedValue("__dpp_trace_file"));
  if (!FileGV) {
    FileGV = new GlobalVariable(
        M, I8PtrTy, /*isConstant=*/false, GlobalValue::InternalLinkage,
        ConstantPointerNull::get(I8PtrTy), "__dpp_trace_file");
    FileGV->setAlignment(Align(8));
  }

  GlobalVariable *SeqGV = getOrCreateEvidenceSeqGV(M);

  FunctionType *EmitTy =
      FunctionType::get(VoidTy, {I32Ty, I32Ty, I32Ty}, /*isVarArg=*/false);
  EmitF = Function::Create(EmitTy, GlobalValue::InternalLinkage,
                           "__dpp_evidence_emit", &M);

  BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", EmitF);
  BasicBlock *OpenBB = BasicBlock::Create(Ctx, "open", EmitF);
  BasicBlock *WriteBB = BasicBlock::Create(Ctx, "write", EmitF);
  BasicBlock *LogBB = BasicBlock::Create(Ctx, "log", EmitF);
  BasicBlock *ExitBB = BasicBlock::Create(Ctx, "exit", EmitF);

  IRBuilder<> B(Entry);
  Value *CurFile = B.CreateLoad(I8PtrTy, FileGV);
  Value *NeedsOpen =
      B.CreateICmpEQ(CurFile, ConstantPointerNull::get(I8PtrTy));
  B.CreateCondBr(NeedsOpen, OpenBB, WriteBB);

  IRBuilder<> OpenB(OpenBB);
  Value *Opened = OpenB.CreateCall(FOpen, {OutPathPtr, ModePtr});
  OpenB.CreateStore(Opened, FileGV);
  OpenB.CreateBr(WriteBB);

  IRBuilder<> WriteB(WriteBB);
  PHINode *FilePHI = WriteB.CreatePHI(I8PtrTy, 2);
  FilePHI->addIncoming(CurFile, Entry);
  FilePHI->addIncoming(Opened, OpenBB);
  Value *HasFile =
      WriteB.CreateICmpNE(FilePHI, ConstantPointerNull::get(I8PtrTy));
  WriteB.CreateCondBr(HasFile, LogBB, ExitBB);

  IRBuilder<> LogB(LogBB);
  Value *RiskId = EmitF->getArg(0);
  Value *Kind = EmitF->getArg(1);
  Value *SiteId = EmitF->getArg(2);
  Value *Seq = LogB.CreateLoad(I32Ty, SeqGV);
  Value *NextSeq = LogB.CreateAdd(Seq, ConstantInt::get(I32Ty, 1));
  LogB.CreateStore(NextSeq, SeqGV);
  LogB.CreateCall(FPrintf, {FilePHI, FmtPtr, RiskId, Kind, SiteId, Seq});
  LogB.CreateCall(FFlush, {FilePHI});
  LogB.CreateBr(ExitBB);

  IRBuilder<> ExitB(ExitBB);
  ExitB.CreateRetVoid();

  return EmitF;
}

static Function *getOrCreateEvidenceStep(Module &M, GlobalVariable *StateGV) {
  LLVMContext &Ctx = M.getContext();
  Function *F = M.getFunction("__dpp_evidence_step");
  if (F)
    return F;
  if (!StateGV)
    return nullptr;

  auto *ArrTy = dyn_cast<ArrayType>(StateGV->getValueType());
  if (!ArrTy)
    return nullptr;

  Type *VoidTy = Type::getVoidTy(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  FunctionType *FTy =
      FunctionType::get(VoidTy, {I32Ty, I32Ty, I32Ty}, /*isVarArg=*/false);
  F = Function::Create(FTy, GlobalValue::InternalLinkage,
                       "__dpp_evidence_step", &M);

  BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", F);
  IRBuilder<> B(Entry);
  Value *Risk = F->getArg(0);
  Value *Expect = F->getArg(1);
  Value *Next = F->getArg(2);
  Value *Zero = ConstantInt::get(I32Ty, 0);
  Value *Ptr = B.CreateInBoundsGEP(ArrTy, StateGV, {Zero, Risk});
  Value *Cur = B.CreateLoad(I32Ty, Ptr);
  Value *Match = B.CreateICmpEQ(Cur, Expect);
  Value *Out = B.CreateSelect(Match, Next, Cur);
  B.CreateStore(Out, Ptr);
  B.CreateRetVoid();
  return F;
}

static Function *getOrCreateEvidenceSink(Module &M, GlobalVariable *StateGV) {
  LLVMContext &Ctx = M.getContext();
  Function *F = M.getFunction("__dpp_evidence_sink");
  if (F)
    return F;
  if (!StateGV)
    return nullptr;

  auto *ArrTy = dyn_cast<ArrayType>(StateGV->getValueType());
  if (!ArrTy)
    return nullptr;

  Function *Emit = getOrCreateEvidenceEmit(M);
  Type *VoidTy = Type::getVoidTy(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  FunctionType *FTy =
      FunctionType::get(VoidTy, {I32Ty, I32Ty, I32Ty, I32Ty},
                        /*isVarArg=*/false);
  F = Function::Create(FTy, GlobalValue::InternalLinkage,
                       "__dpp_evidence_sink", &M);

  BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *HitBB = BasicBlock::Create(Ctx, "hit", F);
  BasicBlock *ExitBB = BasicBlock::Create(Ctx, "exit", F);
  IRBuilder<> B(Entry);
  Value *Risk = F->getArg(0);
  Value *Expect = F->getArg(1);
  Value *Kind = F->getArg(2);
  Value *Site = F->getArg(3);
  Value *Zero = ConstantInt::get(I32Ty, 0);
  Value *Ptr = B.CreateInBoundsGEP(ArrTy, StateGV, {Zero, Risk});
  Value *Cur = B.CreateLoad(I32Ty, Ptr);
  Value *Match = B.CreateICmpEQ(Cur, Expect);
  B.CreateCondBr(Match, HitBB, ExitBB);

  IRBuilder<> HB(HitBB);
  HB.CreateCall(Emit, {Risk, Kind, Site});
  HB.CreateStore(Zero, Ptr);
  HB.CreateBr(ExitBB);

  IRBuilder<> XB(ExitBB);
  XB.CreateRetVoid();
  return F;
}

static void writeEvidenceMapCSV(
    Module &M, const DPPTraceEvidencePlan &Plan,
    const DenseMap<const Function *, uint32_t> &FuncId,
    const DenseMap<const BasicBlock *, uint32_t> &BBIndex) {
  if (EvidenceMapOutFile.empty())
    return;
  std::error_code EC;
  raw_fd_ostream OS(EvidenceMapOutFile, EC, sys::fs::OF_Text);
  if (EC) {
    errs() << "[dpp-trace] cannot open evidence map file " << EvidenceMapOutFile
           << ": " << EC.message() << "\n";
    return;
  }

  uint32_t MaxBB = 0;
  for (auto &KV : BBIndex)
    MaxBB = std::max(MaxBB, KV.second);
  const uint32_t BBBits = computeBitsForMax(MaxBB);

  auto getInstIndex = [](const Instruction *I) -> uint32_t {
    if (!I || !I->getParent())
      return 0;
    uint32_t Idx = 0;
    for (const Instruction &Cur : *I->getParent()) {
      if (&Cur == I)
        break;
      ++Idx;
    }
    return Idx;
  };

  OS << "rowType,riskId,expect,next,siteId,kind,funcId,bbId,instIdx,edgeCode\n";
  for (const DPPTraceCSStateStep &S : Plan.Steps) {
    const Instruction *I = S.CallSite;
    const BasicBlock *BB = I ? I->getParent() : nullptr;
    const Function *F = BB ? BB->getParent() : nullptr;
    const uint32_t FId = FuncId.lookup(F);
    const uint32_t BId = BBIndex.lookup(BB);
    const uint32_t Edge = packEdgeCode(FId, BId, BBBits);
    OS << "step," << S.RiskId << "," << S.Expect << "," << S.Next << ","
       << "0,NA," << FId << "," << BId << "," << getInstIndex(I) << ","
       << Edge << "\n";
  }
  for (const DPPTraceEvidenceSink &S : Plan.Sinks) {
    const Instruction *I = S.Inst;
    const BasicBlock *BB = I ? I->getParent() : nullptr;
    const Function *F = BB ? BB->getParent() : nullptr;
    const uint32_t FId = FuncId.lookup(F);
    const uint32_t BId = BBIndex.lookup(BB);
    const uint32_t Edge = packEdgeCode(FId, BId, BBBits);
    OS << "sink," << S.RiskId << "," << S.Expect << "," << 0 << ","
       << S.SiteId << "," << evidenceKindToString(S.Kind) << "," << FId << ","
       << BId << "," << getInstIndex(I) << "," << Edge << "\n";
  }
}

static int64_t lookupFuncIdOrNeg1(const DenseMap<const Function *, uint32_t> &FuncId,
                                  const Function *F) {
  if (!F)
    return -1;
  auto It = FuncId.find(F);
  if (It == FuncId.end())
    return -1;
  return static_cast<int64_t>(It->second);
}

static int64_t lookupBBIdOrNeg1(const DenseMap<const BasicBlock *, uint32_t> &BBIndex,
                                const BasicBlock *BB) {
  if (!BB)
    return -1;
  auto It = BBIndex.find(BB);
  if (It == BBIndex.end())
    return -1;
  return static_cast<int64_t>(It->second);
}

static void writeRiskObjectMapCSV(
    const DPPTraceRiskPlan &Plan,
    const DenseMap<const Function *, uint32_t> &FuncId,
    const DenseMap<const BasicBlock *, uint32_t> &BBIndex) {
  if (EvidenceMapOutFile.empty())
    return;
  if (Plan.ObjectChainSteps.empty() && Plan.ObjectSinks.empty())
    return;

  std::error_code EC;
  raw_fd_ostream OS(EvidenceMapOutFile, EC, sys::fs::OF_Text);
  if (EC) {
    errs() << "[dpp-trace] cannot open risk object map file "
           << EvidenceMapOutFile << ": " << EC.message() << "\n";
    return;
  }

  OS << "rowType,objectId,chainId,siteType,stepNo,callerFuncId,callsiteBbId,"
        "calleeFuncId,sinkFuncId,sinkBbId,sinkInstIdx\n";

  for (const DPPTraceRiskPlan::ObjectChainStep &S : Plan.ObjectChainSteps) {
    const Instruction *I = dyn_cast_or_null<Instruction>(S.CallSite);
    const BasicBlock *BB = I ? I->getParent() : nullptr;
    const Function *Caller = BB ? BB->getParent() : nullptr;
    const int64_t CallerId = lookupFuncIdOrNeg1(FuncId, Caller);
    const int64_t CallsiteBbId = lookupBBIdOrNeg1(BBIndex, BB);
    const int64_t CalleeId = lookupFuncIdOrNeg1(FuncId, S.Callee);
    OS << "step," << S.ObjectId << "," << S.ChainId << ","
       << riskSiteTypeToString(S.Type) << "," << S.StepNo << "," << CallerId
       << "," << CallsiteBbId << "," << CalleeId
       << ",-1,-1,-1\n";
  }

  auto getInstIndex = [](const Instruction *I) -> int64_t {
    if (!I || !I->getParent())
      return -1;
    uint32_t Idx = 0;
    for (const Instruction &Cur : *I->getParent()) {
      if (&Cur == I)
        break;
      ++Idx;
    }
    return static_cast<int64_t>(Idx);
  };

  for (const DPPTraceRiskPlan::ObjectSinkPoint &S : Plan.ObjectSinks) {
    const Instruction *I = S.Inst;
    const BasicBlock *BB = I ? I->getParent() : nullptr;
    const Function *F = BB ? BB->getParent() : nullptr;
    const int64_t SinkFuncId = lookupFuncIdOrNeg1(FuncId, F);
    const int64_t SinkBbId = lookupBBIdOrNeg1(BBIndex, BB);
    OS << "sink," << S.ObjectId << "," << S.ChainId << ","
       << riskSiteTypeToString(S.Type)
       << ",-1,-1,-1,-1," << SinkFuncId << "," << SinkBbId << ","
       << getInstIndex(I) << "\n";
  }
}

} // namespace

namespace llvm {

namespace {
struct LifespanEventKey {
  uint32_t LifeId;
  uint32_t FuncId;
  uint32_t BBIndex;
  uint8_t Kind;
};

struct LifespanEventKeyInfo {
  static inline LifespanEventKey getEmptyKey() {
    return {~0u, ~0u, ~0u, 0xff};
  }
  static inline LifespanEventKey getTombstoneKey() {
    return {~0u - 1, ~0u - 1, ~0u - 1, 0xfe};
  }
  static unsigned getHashValue(const LifespanEventKey &K) {
    return hash_combine(K.LifeId, K.FuncId, K.BBIndex, K.Kind);
  }
  static bool isEqual(const LifespanEventKey &A, const LifespanEventKey &B) {
    return A.LifeId == B.LifeId && A.FuncId == B.FuncId && A.BBIndex == B.BBIndex &&
           A.Kind == B.Kind;
  }
};
} // namespace

static DenseMap<unsigned, uint32_t> buildLifeIdMap(
    ArrayRef<DPPTraceLifespan> Lifespans,
    const DenseMap<const Function *, uint32_t> &FuncId,
    const DenseMap<const BasicBlock *, uint32_t> &BBIndex) {
  DenseMap<unsigned, uint32_t> LifeIdByIndex;
  bool HasExplicit = false;
  uint32_t MaxExplicit = 0;
  for (unsigned i = 0; i < Lifespans.size(); ++i) {
    if (Lifespans[i].LifeId != ~0u) {
      HasExplicit = true;
      MaxExplicit = std::max(MaxExplicit, Lifespans[i].LifeId);
    }
  }

  auto instPosInBlock = [](const Instruction *I) -> uint32_t {
    if (!I)
      return 0;
    uint32_t Pos = 0;
    for (const Instruction &Cur : *I->getParent()) {
      if (&Cur == I)
        break;
      ++Pos;
    }
    return Pos;
  };

  if (!HasExplicit) {
    SmallVector<unsigned, 256> LifeOrder;
    LifeOrder.reserve(Lifespans.size());
    for (unsigned i = 0; i < Lifespans.size(); ++i)
      LifeOrder.push_back(i);

    std::sort(LifeOrder.begin(), LifeOrder.end(),
              [&](unsigned IA, unsigned IB) {
                const Instruction *A = Lifespans[IA].Alloc;
                const Instruction *B = Lifespans[IB].Alloc;
                const BasicBlock *BBA = A ? A->getParent() : nullptr;
                const BasicBlock *BBB = B ? B->getParent() : nullptr;
                const Function *FA = BBA ? BBA->getParent() : nullptr;
                const Function *FB = BBB ? BBB->getParent() : nullptr;
                uint32_t FAId = FuncId.lookup(FA);
                uint32_t FBId = FuncId.lookup(FB);
                if (FAId != FBId)
                  return FAId < FBId;
                uint32_t BBAIdx = BBIndex.lookup(BBA);
                uint32_t BBBIdx = BBIndex.lookup(BBB);
                if (BBAIdx != BBBIdx)
                  return BBAIdx < BBBIdx;
                return instPosInBlock(A) < instPosInBlock(B);
              });

    uint32_t NextLifeId = 0;
    for (unsigned Idx : LifeOrder)
      LifeIdByIndex[Idx] = NextLifeId++;
    return LifeIdByIndex;
  }

  for (unsigned i = 0; i < Lifespans.size(); ++i) {
    if (Lifespans[i].LifeId != ~0u)
      LifeIdByIndex[i] = Lifespans[i].LifeId;
  }

  SmallVector<unsigned, 256> LifeOrder;
  LifeOrder.reserve(Lifespans.size());
  for (unsigned i = 0; i < Lifespans.size(); ++i)
    if (Lifespans[i].LifeId == ~0u)
      LifeOrder.push_back(i);

  std::sort(LifeOrder.begin(), LifeOrder.end(), [&](unsigned IA, unsigned IB) {
    const Instruction *A = Lifespans[IA].Alloc;
    const Instruction *B = Lifespans[IB].Alloc;
    const BasicBlock *BBA = A ? A->getParent() : nullptr;
    const BasicBlock *BBB = B ? B->getParent() : nullptr;
    const Function *FA = BBA ? BBA->getParent() : nullptr;
    const Function *FB = BBB ? BBB->getParent() : nullptr;
    uint32_t FAId = FuncId.lookup(FA);
    uint32_t FBId = FuncId.lookup(FB);
    if (FAId != FBId)
      return FAId < FBId;
    uint32_t BBAIdx = BBIndex.lookup(BBA);
    uint32_t BBBIdx = BBIndex.lookup(BBB);
    if (BBAIdx != BBBIdx)
      return BBAIdx < BBBIdx;
    return instPosInBlock(A) < instPosInBlock(B);
  });

  uint32_t NextLifeId = MaxExplicit + 1;
  for (unsigned Idx : LifeOrder)
    LifeIdByIndex[Idx] = NextLifeId++;
  return LifeIdByIndex;
}

static void writeLifespanCSV(
    ArrayRef<DPPTraceLifespan> Lifespans,
    const DenseMap<const Function *, uint32_t> &FuncId,
    const DenseMap<const BasicBlock *, uint32_t> &BBIndex) {
  if (LifespanOutFile.empty() || Lifespans.empty())
    return;
  std::error_code EC;
  raw_fd_ostream OS(LifespanOutFile, EC, sys::fs::OF_Text);
  if (EC) {
    errs() << "[dpp-trace] cannot open lifespan file " << LifespanOutFile
           << ": " << EC.message() << "\n";
    return;
  }

  DenseMap<unsigned, uint32_t> LifeIdByIndex =
      buildLifeIdMap(Lifespans, FuncId, BBIndex);
  OS << "lifeId,eventKind,funcId,bbIndex\n";
  DenseSet<LifespanEventKey, LifespanEventKeyInfo> Seen;

  auto emitInst = [&](uint32_t LifeId, DPPTraceEventKind Kind,
                      const Instruction *I) {
    if (!I)
      return;
    const BasicBlock *BB = I->getParent();
    if (!BB)
      return;
    const Function *F = BB->getParent();
    if (!F)
      return;
    auto FIt = FuncId.find(F);
    auto BIt = BBIndex.find(BB);
    if (FIt == FuncId.end() || BIt == BBIndex.end())
      return;

    LifespanEventKey K{LifeId, FIt->second, BIt->second,
                       static_cast<uint8_t>(Kind)};
    if (!Seen.insert(K).second)
      return;
    OS << LifeId << "," << eventKindToString(Kind) << "," << FIt->second
       << "," << BIt->second << "\n";
  };

  for (unsigned OrigIdx = 0; OrigIdx < Lifespans.size(); ++OrigIdx) {
    uint32_t LifeId = LifeIdByIndex.lookup(OrigIdx);
    const DPPTraceLifespan &LS = Lifespans[OrigIdx];
    emitInst(LifeId, DPPTraceEventKind::Alloc, LS.Alloc);
    for (const Instruction *U : LS.Uses)
      emitInst(LifeId, DPPTraceEventKind::Use, U);
    for (const Instruction *F : LS.Frees)
      emitInst(LifeId, DPPTraceEventKind::Free, F);
  }
}

void dppTraceInstrumentLifespans(Module &M,
                                 ArrayRef<DPPTraceLifespan> Lifespans) {
  if (Lifespans.empty())
    return;

  DenseMap<const Function *, uint32_t> FuncId;
  DenseMap<const BasicBlock *, uint32_t> BBIndex;
  buildStableGlobalIds(M, FuncId, BBIndex);

  // Collect involved blocks (alloc/use/free BBs).
  SmallPtrSet<const BasicBlock *, 32> BlockSet;
  auto addInstBB = [&](const Instruction *I) {
    if (!I)
      return;
    const BasicBlock *BB = I->getParent();
    if (!BB)
      return;
    if (!BBIndex.count(BB))
      return;
    if (const Function *F = BB->getParent())
      if (FuncId.count(F))
        BlockSet.insert(BB);
  };

  for (const DPPTraceLifespan &LS : Lifespans) {
    addInstBB(LS.Alloc);
    for (const Instruction *U : LS.Uses)
      addInstBB(U);
    for (const Instruction *F : LS.Frees)
      addInstBB(F);
  }

  SmallVector<const BasicBlock *, 256> Blocks;
  Blocks.reserve(BlockSet.size());
  for (const BasicBlock *BB : BlockSet)
    Blocks.push_back(BB);

  std::sort(Blocks.begin(), Blocks.end(),
            [&](const BasicBlock *A, const BasicBlock *B) {
              const Function *FA = A->getParent();
              const Function *FB = B->getParent();
              uint32_t FAId = FuncId.lookup(FA);
              uint32_t FBId = FuncId.lookup(FB);
              if (FAId != FBId)
                return FAId < FBId;
              return BBIndex.lookup(A) < BBIndex.lookup(B);
            });

  writeBBMapCSV(Blocks, FuncId, BBIndex);

  writeLifespanCSV(Lifespans, FuncId, BBIndex);

  // Instrument involved basic blocks.
  Function *Logger = getOrCreateLogger(M);
  LLVMContext &Ctx = M.getContext();
  for (const BasicBlock *CBB : Blocks) {
    if (!CBB)
      continue;
    const Function *CF = CBB->getParent();
    if (!CF)
      continue;
    uint32_t ThisFuncId = FuncId.lookup(CF);
    uint32_t ThisBBId = BBIndex.lookup(CBB);

    BasicBlock *BB = const_cast<BasicBlock *>(CBB);
    BasicBlock::iterator It = BB->getFirstInsertionPt();
    if (It == BB->end())
      continue;
    Instruction *IP = &*It;
    if (auto *CB = dyn_cast<CallBase>(IP))
      if (CB->getCalledFunction() == Logger)
        continue;

    IRBuilder<> B(IP);
    B.CreateCall(Logger, {ConstantInt::get(Type::getInt32Ty(Ctx), ThisFuncId),
                          ConstantInt::get(Type::getInt32Ty(Ctx), ThisBBId)});
  }
}

void dppTraceInstrumentRiskPlan(Module &M, const DPPTraceRiskPlan &Plan) {
  if (Plan.MapFunctions.empty() && Plan.ConditionalBlocks.empty() &&
      Plan.UnconditionalBlocks.empty() && Plan.PointAlwaysLogSites.empty() &&
      Plan.PointCondLogSites.empty() && Plan.FlagIncSites.empty() &&
      Plan.FlagDecSites.empty() && Plan.FlagDecBlocks.empty() &&
      Plan.Lifespans.empty() && Plan.ObjectChainSteps.empty() &&
      Plan.ObjectSinks.empty())
    return;

  DenseMap<const Function *, uint32_t> FuncId;
  DenseMap<const BasicBlock *, uint32_t> BBIndex;
  buildStableGlobalIds(M, FuncId, BBIndex);

  SmallPtrSet<const BasicBlock *, 32> BlockSet;
  // 中文注释：映射集合按“相关函数全 BB + 显式插桩点/块”做并集，避免遗漏局部切片 BB。
  for (const Function *F : Plan.MapFunctions) {
    if (!F || F->isDeclaration())
      continue;
    for (const BasicBlock &BB : *F)
      BlockSet.insert(&BB);
  }
  for (const BasicBlock *BB : Plan.ConditionalBlocks)
    if (BB)
      BlockSet.insert(BB);
  for (const BasicBlock *BB : Plan.UnconditionalBlocks)
    if (BB)
      BlockSet.insert(BB);
  for (const Instruction *I : Plan.FlagIncSites)
    if (I && I->getParent())
      BlockSet.insert(I->getParent());
  for (const Instruction *I : Plan.PointAlwaysLogSites)
    if (I && I->getParent())
      BlockSet.insert(I->getParent());
  for (const Instruction *I : Plan.PointCondLogSites)
    if (I && I->getParent())
      BlockSet.insert(I->getParent());
  for (const Instruction *I : Plan.FlagDecSites)
    if (I && I->getParent())
      BlockSet.insert(I->getParent());
  for (const DPPTraceRiskPlan::ObjectChainStep &S : Plan.ObjectChainSteps) {
    const Instruction *I = dyn_cast_or_null<Instruction>(S.CallSite);
    if (I && I->getParent())
      BlockSet.insert(I->getParent());
  }
  for (const DPPTraceRiskPlan::ObjectSinkPoint &S : Plan.ObjectSinks) {
    if (S.Inst && S.Inst->getParent())
      BlockSet.insert(S.Inst->getParent());
  }

  SmallVector<const BasicBlock *, 256> MapBlocks;
  MapBlocks.reserve(BlockSet.size());
  for (const BasicBlock *BB : BlockSet)
    MapBlocks.push_back(BB);

  std::sort(MapBlocks.begin(), MapBlocks.end(),
            [&](const BasicBlock *A, const BasicBlock *B) {
              const Function *FA = A->getParent();
              const Function *FB = B->getParent();
              uint32_t FAId = FuncId.lookup(FA);
              uint32_t FBId = FuncId.lookup(FB);
              if (FAId != FBId)
                return FAId < FBId;
              return BBIndex.lookup(A) < BBIndex.lookup(B);
            });

  writeBBMapCSV(MapBlocks, FuncId, BBIndex);
  writeLifespanCSV(Plan.Lifespans, FuncId, BBIndex);
  writeRiskObjectMapCSV(Plan, FuncId, BBIndex);

  Function *Logger = getOrCreateLogger(M);
  Function *CondLogger = getOrCreateConditionalLogger(M);
  Function *FlagInc = getOrCreateFlagInc(M);
  Function *FlagDec = getOrCreateFlagDec(M);
  LLVMContext &Ctx = M.getContext();
  Type *I32Ty = Type::getInt32Ty(Ctx);

  SmallPtrSet<const BasicBlock *, 32> UncondSet;
  for (const BasicBlock *BB : Plan.UnconditionalBlocks)
    if (BB)
      UncondSet.insert(BB);
  SmallPtrSet<const BasicBlock *, 32> CondEntryLoggedSet;
  DenseMap<uint32_t, const Function *> ObjectTopFunc;
  SmallPtrSet<const Instruction *, 32> TopFreeSinkPreDecSites;

  for (const BasicBlock *CBB : Plan.UnconditionalBlocks) {
    if (!CBB)
      continue;
    const Function *CF = CBB->getParent();
    if (!CF)
      continue;
    auto FIt = FuncId.find(CF);
    auto BIt = BBIndex.find(CBB);
    if (FIt == FuncId.end() || BIt == BBIndex.end())
      continue;
    BasicBlock *BB = const_cast<BasicBlock *>(CBB);
    BasicBlock::iterator It = BB->getFirstInsertionPt();
    if (It == BB->end())
      continue;
    Instruction *IP = &*It;
    if (auto *CB = dyn_cast<CallBase>(IP))
      if (CB->getCalledFunction() == Logger)
        continue;
    IRBuilder<> B(IP);
    B.CreateCall(Logger,
                 {ConstantInt::get(I32Ty, FIt->second),
                  ConstantInt::get(I32Ty, BIt->second)});
  }

  for (const BasicBlock *CBB : Plan.ConditionalBlocks) {
    if (!CBB || UncondSet.count(CBB))
      continue;
    const Function *CF = CBB->getParent();
    if (!CF)
      continue;
    auto FIt = FuncId.find(CF);
    auto BIt = BBIndex.find(CBB);
    if (FIt == FuncId.end() || BIt == BBIndex.end())
      continue;
    BasicBlock *BB = const_cast<BasicBlock *>(CBB);
    BasicBlock::iterator It = BB->getFirstInsertionPt();
    if (It == BB->end())
      continue;
    Instruction *IP = &*It;
    if (auto *CB = dyn_cast<CallBase>(IP))
      if (CB->getCalledFunction() == CondLogger)
        continue;
    IRBuilder<> B(IP);
    B.CreateCall(CondLogger,
                 {ConstantInt::get(I32Ty, FIt->second),
                  ConstantInt::get(I32Ty, BIt->second)});
    CondEntryLoggedSet.insert(CBB);
  }

  auto ensureCondEntryLogForBlock = [&](const BasicBlock *CBB) {
    if (!CBB || UncondSet.count(CBB))
      return;
    if (CondEntryLoggedSet.count(CBB))
      return;
    const Function *CF = CBB->getParent();
    if (!CF)
      return;
    auto FIt = FuncId.find(CF);
    auto BIt = BBIndex.find(CBB);
    if (FIt == FuncId.end() || BIt == BBIndex.end())
      return;
    BasicBlock *BB = const_cast<BasicBlock *>(CBB);
    BasicBlock::iterator It = BB->getFirstInsertionPt();
    if (It == BB->end())
      return;
    Instruction *IP = &*It;
    // 中文注释：若块入口已经有条件日志调用则不重复插桩，避免冗余记录。
    if (auto *CB = dyn_cast<CallBase>(IP))
      if (CB->getCalledFunction() == CondLogger) {
        CondEntryLoggedSet.insert(CBB);
        return;
      }
    // 中文注释：确保 dec 终止动作不会影响窗口内控制流块在入口的稳定记录。
    IRBuilder<> EntryB(IP);
    EntryB.CreateCall(CondLogger,
                      {ConstantInt::get(I32Ty, FIt->second),
                       ConstantInt::get(I32Ty, BIt->second)});
    CondEntryLoggedSet.insert(CBB);
  };

  // 中文注释：优先用 anchor 链第 0 步的 caller 作为对象最上层函数。
  for (const DPPTraceRiskPlan::ObjectChainStep &S : Plan.ObjectChainSteps) {
    if (S.Type != DPPTraceRiskPlan::SiteType::AnchorFree || S.StepNo != 0)
      continue;
    if (!S.CallSite)
      continue;
    const Function *TopF = S.CallSite->getFunction();
    if (!TopF)
      continue;
    if (!ObjectTopFunc.count(S.ObjectId))
      ObjectTopFunc[S.ObjectId] = TopF;
  }
  // 中文注释：若没有链步骤，则退化到 anchor sink 所在函数作为最上层函数。
  for (const DPPTraceRiskPlan::ObjectSinkPoint &S : Plan.ObjectSinks) {
    if (S.Type != DPPTraceRiskPlan::SiteType::AnchorFree || !S.Inst)
      continue;
    const Function *F = S.Inst->getFunction();
    if (!F)
      continue;
    if (!ObjectTopFunc.count(S.ObjectId))
      ObjectTopFunc[S.ObjectId] = F;
  }
  // 中文注释：仅标记“FREE sink + 堆释放库调用 + 位于最上层函数”的 dec 位点前置。
  for (const DPPTraceRiskPlan::ObjectSinkPoint &S : Plan.ObjectSinks) {
    if (S.Type != DPPTraceRiskPlan::SiteType::FreeSink || !S.Inst)
      continue;
    if (!isKnownHeapFreeCall(S.Inst))
      continue;
    const Function *F = S.Inst->getFunction();
    auto It = ObjectTopFunc.find(S.ObjectId);
    if (!F || It == ObjectTopFunc.end() || !It->second)
      continue;
    if (It->second == F)
      TopFreeSinkPreDecSites.insert(S.Inst);
  }

  for (const Instruction *I : Plan.FlagIncSites) {
    if (!I)
      continue;
    const BasicBlock *BB = I->getParent();
    const Function *F = BB ? BB->getParent() : nullptr;
    IRBuilder<> B(const_cast<Instruction *>(I));
    // 中文注释：anchor 顶层点按“inc 后紧接 log_if”执行。
    B.CreateCall(FlagInc);
    if (F && BBIndex.count(BB))
      B.CreateCall(CondLogger, {ConstantInt::get(I32Ty, FuncId.lookup(F)),
                                ConstantInt::get(I32Ty, BBIndex.lookup(BB))});
  }

  for (const Instruction *I : Plan.PointAlwaysLogSites) {
    if (!I)
      continue;
    const BasicBlock *BB = I->getParent();
    const Function *F = BB ? BB->getParent() : nullptr;
    if (!F || !BBIndex.count(BB))
      continue;
    IRBuilder<> B(const_cast<Instruction *>(I));
    B.CreateCall(Logger, {ConstantInt::get(I32Ty, FuncId.lookup(F)),
                          ConstantInt::get(I32Ty, BBIndex.lookup(BB))});
  }

  for (const Instruction *I : Plan.PointCondLogSites) {
    if (!I)
      continue;
    const BasicBlock *BB = I->getParent();
    const Function *F = BB ? BB->getParent() : nullptr;
    if (!F || !BBIndex.count(BB))
      continue;
    IRBuilder<> B(const_cast<Instruction *>(I));
    B.CreateCall(CondLogger, {ConstantInt::get(I32Ty, FuncId.lookup(F)),
                              ConstantInt::get(I32Ty, BBIndex.lookup(BB))});
  }

  // 中文注释：use 顶层点按“call 后 log_if，再 dec”执行。
  for (const Instruction *I : Plan.FlagDecSites) {
    if (!I)
      continue;
    const BasicBlock *BB = I->getParent();
    const Function *F = BB ? BB->getParent() : nullptr;
    // 中文注释：先补齐 dec 所在块入口日志，保证调用点前就能看到该 step。
    ensureCondEntryLogForBlock(BB);
    const bool PreDecAtTopFreeSink = TopFreeSinkPreDecSites.count(I);
    if (PreDecAtTopFreeSink) {
      // 中文注释：仅对“最上层 FREE sink”在调用前记录并 dec，避免 double-free
      // 当场崩溃导致调用后日志丢失。
      IRBuilder<> PreB(const_cast<Instruction *>(I));
      if (F && BB && BBIndex.count(BB))
        PreB.CreateCall(CondLogger, {ConstantInt::get(I32Ty, FuncId.lookup(F)),
                                     ConstantInt::get(I32Ty, BBIndex.lookup(BB))});
      PreB.CreateCall(FlagDec);
      continue;
    }
    // 中文注释：普通 call 结束点采用“调用后 log_if，再 flag_dec”。
    if (auto *CB = dyn_cast<CallBase>(const_cast<Instruction *>(I))) {
      if (!isa<InvokeInst>(CB)) {
        if (Instruction *Next = CB->getNextNode()) {
          IRBuilder<> PostB(Next);
          if (F && BB && BBIndex.count(BB))
            PostB.CreateCall(
                CondLogger, {ConstantInt::get(I32Ty, FuncId.lookup(F)),
                             ConstantInt::get(I32Ty, BBIndex.lookup(BB))});
          PostB.CreateCall(FlagDec);
        } else {
          // 中文注释：兜底场景（理论上普通 call 后应有 next 指令）。
          // 无法稳定放到“调用后”时，退化为调用前插入，保证记录与 dec 不丢失。
          IRBuilder<> PreB(const_cast<Instruction *>(I));
          if (F && BB && BBIndex.count(BB))
            PreB.CreateCall(
                CondLogger, {ConstantInt::get(I32Ty, FuncId.lookup(F)),
                             ConstantInt::get(I32Ty, BBIndex.lookup(BB))});
          PreB.CreateCall(FlagDec);
        }
        continue;
      }
    }

    IRBuilder<> B(const_cast<Instruction *>(I));
    if (F && BB && BBIndex.count(BB))
      B.CreateCall(CondLogger, {ConstantInt::get(I32Ty, FuncId.lookup(F)),
                                ConstantInt::get(I32Ty, BBIndex.lookup(BB))});
    B.CreateCall(FlagDec);
  }

  for (const BasicBlock *CBB : Plan.FlagDecBlocks) {
    if (!CBB)
      continue;
    Instruction *TI =
        const_cast<Instruction *>(CBB->getTerminator());
    if (!TI || !isa<ReturnInst>(TI))
      continue;
    IRBuilder<> B(TI);
    B.CreateCall(FlagDec);
  }
}

void dppTraceInstrumentEvidencePlan(Module &M, const DPPTraceEvidencePlan &Plan) {
  if (Plan.Steps.empty() && Plan.Sinks.empty())
    return;

  DenseMap<const Function *, uint32_t> FuncId;
  DenseMap<const BasicBlock *, uint32_t> BBIndex;
  buildStableGlobalIds(M, FuncId, BBIndex);

  SmallPtrSet<const BasicBlock *, 32> BlockSet;
  for (const DPPTraceCSStateStep &S : Plan.Steps) {
    const BasicBlock *BB = S.CallSite ? S.CallSite->getParent() : nullptr;
    if (BB)
      BlockSet.insert(BB);
  }
  for (const DPPTraceEvidenceSink &S : Plan.Sinks) {
    const BasicBlock *BB = S.Inst ? S.Inst->getParent() : nullptr;
    if (BB)
      BlockSet.insert(BB);
  }
  SmallVector<const BasicBlock *, 256> Blocks;
  Blocks.reserve(BlockSet.size());
  for (const BasicBlock *BB : BlockSet)
    Blocks.push_back(BB);
  std::sort(Blocks.begin(), Blocks.end(),
            [&](const BasicBlock *A, const BasicBlock *B) {
              const Function *FA = A->getParent();
              const Function *FB = B->getParent();
              uint32_t FAId = FuncId.lookup(FA);
              uint32_t FBId = FuncId.lookup(FB);
              if (FAId != FBId)
                return FAId < FBId;
              return BBIndex.lookup(A) < BBIndex.lookup(B);
            });
  writeBBMapCSV(Blocks, FuncId, BBIndex);
  writeEvidenceMapCSV(M, Plan, FuncId, BBIndex);

  uint32_t MaxRiskId = 0;
  for (const DPPTraceCSStateStep &S : Plan.Steps)
    MaxRiskId = std::max(MaxRiskId, S.RiskId);
  for (const DPPTraceEvidenceSink &S : Plan.Sinks)
    MaxRiskId = std::max(MaxRiskId, S.RiskId);
  const uint32_t SlotCount = MaxRiskId + 1;

  // 中文注释：状态数组按 risk 槽位保存调用链状态，单线程模型下使用一个全局数组即可。
  GlobalVariable *StateGV = getOrCreateEvidenceStateArray(M, SlotCount);
  Function *StepF = getOrCreateEvidenceStep(M, StateGV);
  Function *SinkF = getOrCreateEvidenceSink(M, StateGV);
  if (!StepF || !SinkF)
    return;

  LLVMContext &Ctx = M.getContext();
  Type *I32Ty = Type::getInt32Ty(Ctx);

  DenseSet<size_t> SeenStep;
  for (const DPPTraceCSStateStep &S : Plan.Steps) {
    if (!S.CallSite)
      continue;
    size_t K = static_cast<size_t>(
        hash_combine(S.CallSite, S.RiskId, S.Expect, S.Next));
    if (!SeenStep.insert(K).second)
      continue;
    IRBuilder<> B(const_cast<Instruction *>(S.CallSite));
    B.CreateCall(StepF, {ConstantInt::get(I32Ty, S.RiskId),
                         ConstantInt::get(I32Ty, S.Expect),
                         ConstantInt::get(I32Ty, S.Next)});
  }

  DenseSet<size_t> SeenSink;
  for (const DPPTraceEvidenceSink &S : Plan.Sinks) {
    if (!S.Inst)
      continue;
    size_t K = static_cast<size_t>(
        hash_combine(S.Inst, S.RiskId, S.Expect, S.SiteId,
                     static_cast<uint32_t>(S.Kind)));
    if (!SeenSink.insert(K).second)
      continue;
    IRBuilder<> B(const_cast<Instruction *>(S.Inst));
    B.CreateCall(
        SinkF, {ConstantInt::get(I32Ty, S.RiskId),
                ConstantInt::get(I32Ty, S.Expect),
                ConstantInt::get(I32Ty, static_cast<uint32_t>(S.Kind)),
                ConstantInt::get(I32Ty, S.SiteId)});
  }
}

unsigned dppInstrumentBasicBlocks(Module &M,
                                  ArrayRef<const BasicBlock *> Blocks,
                                  uint32_t BaseFuncId) {
  SmallVector<const BasicBlock *, 32> LocalBlocks;
  ArrayRef<const BasicBlock *> BlockList = Blocks;

  if (BlockList.empty()) {
    StringMap<SmallVector<std::string, 8>> Targets = parseTargets();
    if (!Targets.empty()) {
      StringMap<StringSet<>> TargetSets;
      for (auto &KV : Targets) {
        StringSet<> &Set = TargetSets[KV.getKey()];
        for (const std::string &BBName : KV.getValue())
          Set.insert(BBName);
      }

      for (Function &F : M) {
        auto It = Targets.find(F.getName());
        if (It == Targets.end())
          continue;
        const StringSet<> &BBSet = TargetSets[F.getName()];
        for (BasicBlock &BB : F)
          if (BBSet.contains(BB.getName()))
            LocalBlocks.push_back(&BB);
      }
      BlockList = LocalBlocks;
      if (BlockList.empty()) {
        errs() << "[dpp-trace] no basic blocks matched targets from "
               << TraceTargetsFile << "\n";
      }
    }
  }

  if (BlockList.empty())
    return 0;

  // Build deterministic ordering: module order, then block order in function.
  DenseMap<const Function *, unsigned> FuncOrder;
  unsigned FnIdx = 0;
  for (Function &F : M)
    FuncOrder[&F] = FnIdx++;

  auto blockRank = [&](const BasicBlock *BB) {
    unsigned FnOrd = FuncOrder.lookup(BB->getParent());
    unsigned BBOrd = 0;
    for (const BasicBlock &Cur : *BB->getParent()) {
      if (&Cur == BB)
        break;
      ++BBOrd;
    }
    return std::make_pair(FnOrd, BBOrd);
  };

  SmallVector<const BasicBlock *, 32> SortedBlocks;
  SortedBlocks.reserve(BlockList.size());
  for (const BasicBlock *BB : BlockList)
    if (BB)
      SortedBlocks.push_back(BB);
  std::sort(SortedBlocks.begin(), SortedBlocks.end(),
            [&](const BasicBlock *A, const BasicBlock *B) {
              auto RA = blockRank(A);
              auto RB = blockRank(B);
              if (RA.first != RB.first)
                return RA.first < RB.first;
              return RA.second < RB.second;
            });

  SmallPtrSet<const BasicBlock *, 32> Seen;
  SmallVector<const BasicBlock *, 32> UniqueBlocks;
  UniqueBlocks.reserve(SortedBlocks.size());
  for (const BasicBlock *BB : SortedBlocks)
    if (BB && Seen.insert(BB).second)
      UniqueBlocks.push_back(BB);

  Function *Logger = getOrCreateLogger(M);
  LLVMContext &Ctx = M.getContext();
  DenseMap<const Function *, unsigned> FuncId;
  DenseMap<const Function *, unsigned> NextLocalBBId;
  unsigned NextFuncId = BaseFuncId;

  struct MapEntry {
    unsigned Func;
    unsigned BB;
    const BasicBlock *Block;
  };
  SmallVector<MapEntry, 32> Mapping;

  for (const BasicBlock *CBB : UniqueBlocks) {
    if (!CBB)
      continue;
    const Function *CF = CBB->getParent();
    if (!CF)
      continue;
    if (!FuncId.count(CF)) {
      FuncId[CF] = NextFuncId++;
      NextLocalBBId[CF] = 0;
      if (CF->getName().empty())
        const_cast<Function *>(CF)->setName("dpp.func." + Twine(FuncId[CF]));
    }

    unsigned LocalId = NextLocalBBId[CF]++;
    unsigned ThisFuncId = FuncId[CF];

    BasicBlock *BB = const_cast<BasicBlock *>(CBB);
    if (!BB->hasName())
      BB->setName("dpp.bb." + Twine(ThisFuncId) + "." + Twine(LocalId));

    IRBuilder<> B(&*BB->getFirstInsertionPt());
    B.CreateCall(Logger, {ConstantInt::get(Type::getInt32Ty(Ctx), ThisFuncId),
                         ConstantInt::get(Type::getInt32Ty(Ctx), LocalId)});

    Mapping.push_back({ThisFuncId, LocalId, CBB});
  }

  if (!TraceMapFile.empty() && !Mapping.empty()) {
    std::error_code EC;
    raw_fd_ostream OS(TraceMapFile, EC,
                      sys::fs::OF_Append | sys::fs::OF_Text);
    if (EC) {
      errs() << "[dpp-trace] cannot open map file " << TraceMapFile << ": "
             << EC.message() << "\n";
    } else {
      SmallVector<std::pair<unsigned, const Function *>, 16> FuncList;
      FuncList.reserve(FuncId.size());
      for (auto &KV : FuncId)
        FuncList.push_back({KV.second, KV.first});
      std::sort(FuncList.begin(), FuncList.end(),
                [](const auto &A, const auto &B) { return A.first < B.first; });
      for (auto &E : FuncList)
        OS << "func " << E.first << " "
           << (E.second ? E.second->getName() : "<unknown-func>") << "\n";

      for (auto &E : Mapping) {
        const BasicBlock *BB = E.Block;
        const Function *F = BB ? BB->getParent() : nullptr;
        OS << "bb " << E.Func << " " << E.BB << " ";
        OS << (F ? F->getName() : "<unknown-func>") << ":";
        if (BB && BB->hasName())
          OS << BB->getName();
        else
          OS << "<anon>";
        OS << "\n";
      }
    }
  }

  return NextFuncId - BaseFuncId;
}

} // namespace llvm
