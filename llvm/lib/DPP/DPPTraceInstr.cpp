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
static Function *getOrCreateLogger(Module &M) {
  LLVMContext &Ctx = M.getContext();
  Function *LogF = M.getFunction("__dpp_trace_log");
  if (LogF)
    return LogF;

  Type *VoidTy = Type::getVoidTy(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  PointerType *I8PtrTy = PointerType::get(Type::getInt8Ty(Ctx), 0);

  // int fprintf(FILE*, const char*, ...);
  FunctionType *FPrintfTy =
      FunctionType::get(I32Ty, {I8PtrTy, I8PtrTy}, /*isVarArg=*/true);
  FunctionCallee FPrintf = M.getOrInsertFunction("fprintf", FPrintfTy);

  // FILE *fopen(const char*, const char*);
  FunctionType *FOpenTy =
      FunctionType::get(I8PtrTy, {I8PtrTy, I8PtrTy}, /*isVarArg=*/false);
  FunctionCallee FOpen = M.getOrInsertFunction("fopen", FOpenTy);

  // int fflush(FILE*);
  FunctionType *FFlushTy =
      FunctionType::get(I32Ty, {I8PtrTy}, /*isVarArg=*/false);
  FunctionCallee FFlush = M.getOrInsertFunction("fflush", FFlushTy);

  // format string for fprintf
  Constant *Fmt =
      ConstantDataArray::getString(Ctx, "DPP_TRACE %d %d\n", true);
  GlobalVariable *FmtGV = new GlobalVariable(
      M, Fmt->getType(), /*isConstant=*/true, GlobalValue::PrivateLinkage, Fmt,
      ".dpp.trace.fmt");
  FmtGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  FmtGV->setAlignment(Align(1));

  Constant *Zero = ConstantInt::get(I32Ty, 0);
  Constant *Idxs[] = {Zero, Zero};
  Constant *FmtPtr =
      ConstantExpr::getInBoundsGetElementPtr(Fmt->getType(), FmtGV, Idxs);

  // output path and mode strings
  StringRef OutPath =
      TraceOutputFile.empty() ? StringRef("dpp-trace.log") : TraceOutputFile;
  Constant *OutPathConst =
      ConstantDataArray::getString(Ctx, OutPath, true);
  GlobalVariable *OutPathGV = new GlobalVariable(
      M, OutPathConst->getType(), /*isConstant=*/true,
      GlobalValue::PrivateLinkage, OutPathConst, ".dpp.trace.outpath");
  OutPathGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  OutPathGV->setAlignment(Align(1));
  Constant *OutPathPtr = ConstantExpr::getInBoundsGetElementPtr(
      OutPathConst->getType(), OutPathGV, Idxs);

  Constant *ModeConst =
      ConstantDataArray::getString(Ctx, "a", true);
  GlobalVariable *ModeGV = new GlobalVariable(
      M, ModeConst->getType(), /*isConstant=*/true,
      GlobalValue::PrivateLinkage, ModeConst, ".dpp.trace.mode");
  ModeGV->setUnnamedAddr(GlobalValue::UnnamedAddr::Global);
  ModeGV->setAlignment(Align(1));
  Constant *ModePtr = ConstantExpr::getInBoundsGetElementPtr(
      ModeConst->getType(), ModeGV, Idxs);

  // FILE* holder
  GlobalVariable *FileGV =
      dyn_cast_or_null<GlobalVariable>(M.getNamedValue("__dpp_trace_file"));
  if (!FileGV) {
    FileGV = new GlobalVariable(
        M, I8PtrTy, /*isConstant=*/false, GlobalValue::InternalLinkage,
        ConstantPointerNull::get(I8PtrTy), "__dpp_trace_file");
    FileGV->setAlignment(Align(8));
  }

  FunctionType *LogTy =
      FunctionType::get(VoidTy, {I32Ty, I32Ty}, /*isVarArg=*/false);
  LogF = Function::Create(LogTy, GlobalValue::InternalLinkage,
                          "__dpp_trace_log", &M);

  BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", LogF);
  BasicBlock *OpenBB = BasicBlock::Create(Ctx, "open", LogF);
  BasicBlock *WriteBB = BasicBlock::Create(Ctx, "write", LogF);
  BasicBlock *ExitBB = BasicBlock::Create(Ctx, "exit", LogF);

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
  BasicBlock *LogBB = BasicBlock::Create(Ctx, "log", LogF);
  WriteB.CreateCondBr(HasFile, LogBB, ExitBB);

  IRBuilder<> LogB(LogBB);
  Value *FuncID = LogF->getArg(0);
  Value *BBID = LogF->getArg(1);
  LogB.CreateCall(FPrintf, {FilePHI, FmtPtr, FuncID, BBID});
  LogB.CreateCall(FFlush, {FilePHI});
  LogB.CreateBr(ExitBB);

  IRBuilder<> ExitB(ExitBB);
  ExitB.CreateRetVoid();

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
  if (Plan.ConditionalBlocks.empty() && Plan.UnconditionalBlocks.empty() &&
      Plan.FlagIncSites.empty() && Plan.FlagDecBlocks.empty() &&
      Plan.Lifespans.empty())
    return;

  DenseMap<const Function *, uint32_t> FuncId;
  DenseMap<const BasicBlock *, uint32_t> BBIndex;
  buildStableGlobalIds(M, FuncId, BBIndex);

  SmallPtrSet<const BasicBlock *, 32> BlockSet;
  for (const BasicBlock *BB : Plan.ConditionalBlocks)
    if (BB)
      BlockSet.insert(BB);
  for (const BasicBlock *BB : Plan.UnconditionalBlocks)
    if (BB)
      BlockSet.insert(BB);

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
  writeLifespanCSV(Plan.Lifespans, FuncId, BBIndex);

  Function *Logger = getOrCreateLogger(M);
  Function *CondLogger = getOrCreateConditionalLogger(M);
  Function *FlagInc = getOrCreateFlagInc(M);
  Function *FlagDec = getOrCreateFlagDec(M);
  LLVMContext &Ctx = M.getContext();

  SmallPtrSet<const BasicBlock *, 32> UncondSet;
  for (const BasicBlock *BB : Plan.UnconditionalBlocks)
    if (BB)
      UncondSet.insert(BB);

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
                 {ConstantInt::get(Type::getInt32Ty(Ctx), FIt->second),
                  ConstantInt::get(Type::getInt32Ty(Ctx), BIt->second)});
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
                 {ConstantInt::get(Type::getInt32Ty(Ctx), FIt->second),
                  ConstantInt::get(Type::getInt32Ty(Ctx), BIt->second)});
  }

  for (const Instruction *I : Plan.FlagIncSites) {
    if (!I)
      continue;
    IRBuilder<> B(const_cast<Instruction *>(I));
    B.CreateCall(FlagInc);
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
