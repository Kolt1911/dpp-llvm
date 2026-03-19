#include "llvm/DPP/DPPRule13.h"
#include "llvm/DPP/DPPUtils.h"
#include "llvm/DPP/SVFInitPass.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "DDA/ContextDDA.h"
#include "Graphs/PAG.h"
#include "Graphs/SVFG.h"
#include "Graphs/SVFGNode.h"
#include "SABER/SaberCheckerAPI.h"
#include "Util/SVFUtil.h"
#include <set>

using namespace llvm;
using namespace llvm::DPP;
using namespace SVF;

namespace {
// 前置声明：允许在 insertLogBefore 中调用 insertLogAfter
static void insertLogAfter(Instruction *IP, uint64_t Id, int Op, const Value *Ptr,
                          Value *Size, Module &M, const std::string &LogPath);


cl::opt<bool> Rule13EnableContextDDA(
    "dpp-rule13-context-dda",
    cl::desc("Enable ContextDDA refinement when collecting Rule13 aliases"),
    cl::init(true));

cl::opt<bool> Rule13Verbose(
    "dpp-rule13-verbose",
    cl::desc("Verbose logging for Rule13 instrumentation"),
    cl::init(false));

cl::opt<std::string> Rule13LogPath(
    "dpp-rule13-log-path",
    cl::desc("Path for DPPRule13 trace log (default: /tmp/dpp_rule13.csv)"),
    cl::init("/tmp/dpp_rule13.csv"));

static bool isKnownAllocName(StringRef N) {
  if (N.empty()) return false;
  static constexpr const char* CAlloc[] = {
    "malloc","calloc","realloc","aligned_alloc","memalign","valloc",
    "strdup","strndup"
  };
  for (auto s : CAlloc) if (N.equals(s)) return true;
  static constexpr const char* NewMangled[] = {
    "_Znwm","_Znam",
    "_ZnwmRKSt9nothrow_t","_ZnamRKSt9nothrow_t",
    "_ZnwmSt11align_val_t","_ZnamSt11align_val_t",
    "_ZnwmSt11align_val_tRKSt9nothrow_t","_ZnamSt11align_val_tRKSt9nothrow_t"
  };
  for (auto s : NewMangled) if (N.startswith(s)) return true;
  return false;
}

static bool isKnownDeallocName(StringRef N) {
  if (N.empty()) return false;
  if (N.equals("free")) return true;
  static constexpr const char* DelMangled[] = {
    "_ZdlPv","_ZdaPv","_ZdlPvm","_ZdaPvm",
    "_ZdlPvSt11align_val_t","_ZdaPvSt11align_val_t",
    "_ZdlPvSt11align_val_tm","_ZdaPvSt11align_val_tm"
  };
  for (auto s : DelMangled) if (N.startswith(s)) return true;
  return false;
}

// 日志函数实现：采用批量缓冲策略
static Function* createLoggerImplementation(Module &M, const std::string &LogPath) {
  LLVMContext &C = M.getContext();
  
  Type *VoidTy = Type::getVoidTy(C);
  Type *I32Ty = Type::getInt32Ty(C);
  Type *I64Ty = Type::getInt64Ty(C);
  Type *I8Ty = Type::getInt8Ty(C);
  Type *I8PtrTy = Type::getInt8PtrTy(C);
  PointerType *FilePtrTy = PointerType::get(I8Ty, 0);
  
  FunctionType *FopenTy = FunctionType::get(FilePtrTy, {I8PtrTy, I8PtrTy}, false);
  FunctionCallee Fopen = M.getOrInsertFunction("fopen", FopenTy);
  
  FunctionType *FprintfTy = FunctionType::get(I32Ty, {FilePtrTy, I8PtrTy}, true);
  FunctionCallee Fprintf = M.getOrInsertFunction("fprintf", FprintfTy);
  
  FunctionType *FflushTy = FunctionType::get(I32Ty, {FilePtrTy}, false);
  FunctionCallee Fflush = M.getOrInsertFunction("fflush", FflushTy);
  
  FunctionType *GetenvTy = FunctionType::get(I8PtrTy, {I8PtrTy}, false);
  FunctionCallee Getenv = M.getOrInsertFunction("getenv", GetenvTy);
  
  FunctionType *AtoiTy = FunctionType::get(I32Ty, {I8PtrTy}, false);
  FunctionCallee Atoi = M.getOrInsertFunction("atoi", AtoiTy);
  
  FunctionType *FreeTy = FunctionType::get(VoidTy, {I8PtrTy}, false);
  FunctionCallee Free = M.getOrInsertFunction("free", FreeTy);
  
  FunctionType *MallocTy = FunctionType::get(I8PtrTy, {I64Ty}, false);
  FunctionCallee Malloc = M.getOrInsertFunction("malloc", MallocTy);
  
  FunctionType *SprintfTy = FunctionType::get(I32Ty, {I8PtrTy, I8PtrTy}, true);
  FunctionCallee Sprintf = M.getOrInsertFunction("sprintf", SprintfTy);
  
  FunctionType *StrlenTy = FunctionType::get(I64Ty, {I8PtrTy}, false);
  FunctionCallee Strlen = M.getOrInsertFunction("strlen", StrlenTy);
  
  // __dpp_log(id, op, ptr, size)
  FunctionType *LogFnTy = FunctionType::get(VoidTy, {I64Ty, I32Ty, I8PtrTy, I64Ty}, false);
  Function *LogFn = Function::Create(LogFnTy, GlobalValue::InternalLinkage, "__dpp_log", M);
  
  PointerType *I8PtrTy_checked = dyn_cast<PointerType>(I8PtrTy);
  if (!I8PtrTy_checked) I8PtrTy_checked = PointerType::get(I8Ty, 0);
  
  GlobalVariable *GFP = new GlobalVariable(
      M, I8PtrTy_checked, false, GlobalValue::InternalLinkage,
      ConstantPointerNull::get(I8PtrTy_checked), "g_dpp_fp");
  
  GlobalVariable *GBuffer = new GlobalVariable(
      M, I8PtrTy_checked, false, GlobalValue::InternalLinkage,
      ConstantPointerNull::get(I8PtrTy_checked), "g_dpp_buffer");
  
  GlobalVariable *GBufferCnt = new GlobalVariable(
      M, I64Ty, false, GlobalValue::InternalLinkage,
      ConstantInt::get(I64Ty, 0), "g_dpp_buffer_cnt");
  
  GlobalVariable *GBufferCap = new GlobalVariable(
      M, I64Ty, false, GlobalValue::InternalLinkage,
      ConstantInt::get(I64Ty, 0), "g_dpp_buffer_cap");
  
  Constant *LogPathStr = ConstantDataArray::getString(C, LogPath, true);
  GlobalVariable *GLogPath = new GlobalVariable(
      M, LogPathStr->getType(), true, GlobalValue::PrivateLinkage,
      LogPathStr, ".dpp_log_path");
  
  Constant *FmtStr = ConstantDataArray::getString(C, "%llu,%d,%p,%llu\n", true);
  GlobalVariable *GFmt = new GlobalVariable(
      M, FmtStr->getType(), true, GlobalValue::PrivateLinkage,
      FmtStr, ".dpp_log_fmt");
  
  Constant *ModeStr = ConstantDataArray::getString(C, "a", true);
  GlobalVariable *GMode = new GlobalVariable(
      M, ModeStr->getType(), true, GlobalValue::PrivateLinkage,
      ModeStr, ".dpp_log_mode");
  
  // 缓冲阈值环境变量 "DPP_LOG_BUFFER_SIZE" (默认 10000)
  Constant *EnvKeyStr = ConstantDataArray::getString(C, "DPP_LOG_BUFFER_SIZE", true);
  GlobalVariable *GEnvKey = new GlobalVariable(
      M, EnvKeyStr->getType(), true, GlobalValue::PrivateLinkage,
      EnvKeyStr, ".dpp_env_key");
  
  Constant *DefaultBufferSizeStr = ConstantDataArray::getString(C, "10000", true);
  GlobalVariable *GDefaultSize = new GlobalVariable(
      M, DefaultBufferSizeStr->getType(), true, GlobalValue::PrivateLinkage,
      DefaultBufferSizeStr, ".dpp_default_size");
  
  GlobalVariable *GBufferThreshold = new GlobalVariable(
      M, I64Ty, false, GlobalValue::InternalLinkage,
      ConstantInt::get(I64Ty, -1), "g_dpp_buffer_threshold");
  
  // 行缓冲大小 (~256 字节)
  Constant *LineBufferSizeConst = ConstantInt::get(I64Ty, 256);
  
  BasicBlock *Entry = BasicBlock::Create(C, "entry", LogFn);
  BasicBlock *OpenFile = BasicBlock::Create(C, "open_file", LogFn);
  BasicBlock *AllocBuf = BasicBlock::Create(C, "alloc_buf", LogFn);
  BasicBlock *GetThreshold = BasicBlock::Create(C, "get_threshold", LogFn);
  BasicBlock *FormatLog = BasicBlock::Create(C, "format_log", LogFn);
  BasicBlock *CheckFull = BasicBlock::Create(C, "check_full", LogFn);
  BasicBlock *Flush = BasicBlock::Create(C, "flush", LogFn);
  BasicBlock *Append = BasicBlock::Create(C, "append", LogFn);
  BasicBlock *Exit = BasicBlock::Create(C, "exit", LogFn);
  
  llvm::IRBuilder<> B(Entry);
  
  auto ArgIt = LogFn->arg_begin();
  Value *Id = &*ArgIt++;
  Value *Op = &*ArgIt++;
  Value *Ptr = &*ArgIt++;
  Value *Size = &*ArgIt;
  Id->setName("id");
  Op->setName("op");
  Ptr->setName("ptr");
  Size->setName("size");
  
  // Entry: 检查文件是否打开
  Value *FP = B.CreateLoad(I8PtrTy_checked, GFP, "fp");
  Value *IsNull = B.CreateIsNull(FP, "is_null");
  B.CreateCondBr(IsNull, OpenFile, AllocBuf);
  
  // OpenFile: fopen 打开日志文件
  B.SetInsertPoint(OpenFile);
  Value *PathGEP = B.CreateInBoundsGEP(
      GLogPath->getValueType(), GLogPath,
      {B.getInt32(0), B.getInt32(0)}, "path_ptr");
  Value *ModeGEP = B.CreateInBoundsGEP(
      GMode->getValueType(), GMode,
      {B.getInt32(0), B.getInt32(0)}, "mode_ptr");
  Value *NewFP = B.CreateCall(Fopen, {PathGEP, ModeGEP}, "new_fp");
  B.CreateStore(NewFP, GFP);
  B.CreateBr(AllocBuf);
  
  // AllocBuf: 初始化缓冲区（第一次调用）
  B.SetInsertPoint(AllocBuf);
  Value *BufPtr = B.CreateLoad(I8PtrTy_checked, GBuffer, "buf_ptr");
  Value *BufIsNull = B.CreateIsNull(BufPtr, "buf_is_null");
  
  BasicBlock *InitBuf = BasicBlock::Create(C, "init_buf", LogFn);
  BasicBlock *HaveBuf = BasicBlock::Create(C, "have_buf", LogFn);
  B.CreateCondBr(BufIsNull, InitBuf, HaveBuf);
  
  B.SetInsertPoint(InitBuf);
  // 分配 1MB 缓冲区
  Value *BufSize = B.getInt64(1024 * 1024);
  Value *NewBuf = B.CreateCall(Malloc, {BufSize}, "new_buf");
  B.CreateStore(NewBuf, GBuffer);
  B.CreateStore(BufSize, GBufferCap);
  B.CreateStore(B.getInt64(0), GBufferCnt);
  B.CreateBr(GetThreshold);
  
  B.SetInsertPoint(HaveBuf);
  B.CreateBr(GetThreshold);
  
  // GetThreshold: 读取缓冲阈值环境变量
  B.SetInsertPoint(GetThreshold);
  Value *Threshold = B.CreateLoad(I64Ty, GBufferThreshold, "threshold");
  Value *ThresholdIsNeg = B.CreateICmpSLT(Threshold, B.getInt64(0), "threshold_is_neg");
  
  BasicBlock *ReadEnv = BasicBlock::Create(C, "read_env", LogFn);
  BasicBlock *UseThreshold = BasicBlock::Create(C, "use_threshold", LogFn);
  B.CreateCondBr(ThresholdIsNeg, ReadEnv, UseThreshold);
  
  B.SetInsertPoint(ReadEnv);
  Value *EnvKeyGEP = B.CreateInBoundsGEP(
      GEnvKey->getValueType(), GEnvKey,
      {B.getInt32(0), B.getInt32(0)}, "env_key_ptr");
  Value *EnvVal = B.CreateCall(Getenv, {EnvKeyGEP}, "env_val");
  Value *EnvIsNull = B.CreateIsNull(EnvVal, "env_is_null");
  
  BasicBlock *ParseEnv = BasicBlock::Create(C, "parse_env", LogFn);
  BasicBlock *UseDefault = BasicBlock::Create(C, "use_default", LogFn);
  B.CreateCondBr(EnvIsNull, UseDefault, ParseEnv);
  
  B.SetInsertPoint(ParseEnv);
  Value *ParsedThreshold = B.CreateCall(Atoi, {EnvVal}, "parsed_threshold");
  Value *ParsedThresholdExt = B.CreateSExt(ParsedThreshold, I64Ty, "parsed_threshold_ext");
  B.CreateStore(ParsedThresholdExt, GBufferThreshold);
  B.CreateBr(UseThreshold);
  
  B.SetInsertPoint(UseDefault);
  Value *DefaultGEP = B.CreateInBoundsGEP(
      GDefaultSize->getValueType(), GDefaultSize,
      {B.getInt32(0), B.getInt32(0)}, "default_size_ptr");
  Value *DefaultParsed = B.CreateCall(Atoi, {DefaultGEP}, "default_parsed");
  Value *DefaultExt = B.CreateSExt(DefaultParsed, I64Ty, "default_ext");
  B.CreateStore(DefaultExt, GBufferThreshold);
  B.CreateBr(UseThreshold);
  
  B.SetInsertPoint(UseThreshold);
  Value *FinalThreshold = B.CreateLoad(I64Ty, GBufferThreshold, "final_threshold");
  B.CreateBr(FormatLog);
  
  // FormatLog: 格式化单行日志 (256 字节行缓冲)
  B.SetInsertPoint(FormatLog);
  Value *LineBuffer = B.CreateAlloca(I8Ty, LineBufferSizeConst, "line_buf");
  Value *FmtGEP = B.CreateInBoundsGEP(
      GFmt->getValueType(), GFmt,
      {B.getInt32(0), B.getInt32(0)}, "fmt_ptr");
  B.CreateCall(Sprintf, {LineBuffer, FmtGEP, Id, Op, Ptr, Size});
    B.CreateBr(CheckFull);
  // CheckFull: 检查缓冲区是否满
  B.SetInsertPoint(CheckFull);
  Value *CurCnt = B.CreateLoad(I64Ty, GBufferCnt, "cur_cnt");
  Value *IsFull = B.CreateICmpUGE(CurCnt, FinalThreshold, "is_full");
  B.CreateCondBr(IsFull, Flush, Append);
  
  // Flush: 缓冲区满，fflush 并清空
  B.SetInsertPoint(Flush);
  Value *FPFlush = B.CreateLoad(I8PtrTy_checked, GFP, "fp_flush");
  Value *BufToWrite = B.CreateLoad(I8PtrTy_checked, GBuffer, "buf_to_write");
  Value *CntToWrite = B.CreateLoad(I64Ty, GBufferCnt, "cnt_to_write");
  
  // fprintf(fp, "%s", buffer)
  Constant *FmtRawStr = ConstantDataArray::getString(C, "%s", true);
  GlobalVariable *GFmtRaw = new GlobalVariable(
      M, FmtRawStr->getType(), true, GlobalValue::PrivateLinkage,
      FmtRawStr, ".dpp_fmt_raw");
  Value *FmtRawGEP = B.CreateInBoundsGEP(
      GFmtRaw->getValueType(), GFmtRaw,
      {B.getInt32(0), B.getInt32(0)}, "fmt_raw_ptr");
  B.CreateCall(Fprintf, {FPFlush, FmtRawGEP, BufToWrite});
  B.CreateCall(Fflush, {FPFlush});
  
  // 清空缓冲区
  B.CreateStore(B.getInt64(0), GBufferCnt);
  B.CreateBr(Append);
  
  // Append: 追加当前行到缓冲区
  B.SetInsertPoint(Append);
  Value *BufToAppend = B.CreateLoad(I8PtrTy_checked, GBuffer, "buf_to_append");
  Value *Offset = B.CreateLoad(I64Ty, GBufferCnt, "offset");
  ArrayRef<Value *> OffsetArr(&Offset, 1);
  Value *AppendPtr = B.CreateInBoundsGEP(I8Ty, BufToAppend, OffsetArr, "append_ptr");
  
  // strcat 替代品：手动复制 line_buf 内容
  Value *LineLen = B.CreateCall(Strlen, {LineBuffer}, "line_len");
  Value *CapUsed = B.CreateLoad(I64Ty, GBufferCap, "cap_used");
  Value *AvailSpace = B.CreateSub(CapUsed, Offset, "avail_space");
  Value *CanAppend = B.CreateICmpUGT(AvailSpace, LineLen, "can_append");
  
  BasicBlock *DoAppend = BasicBlock::Create(C, "do_append", LogFn);
  B.CreateCondBr(CanAppend, DoAppend, Exit);
  
  B.SetInsertPoint(DoAppend);
  // 简单方式：逐字符复制（或用 memcpy）
  // 这里为简化，用 sprintf 直接追加到缓冲区偏移处
  Constant *FmtAppendStr = ConstantDataArray::getString(C, "%s", true);
  GlobalVariable *GFmtAppend = new GlobalVariable(
      M, FmtAppendStr->getType(), true, GlobalValue::PrivateLinkage,
      FmtAppendStr, ".dpp_fmt_append");
  Value *FmtAppendGEP = B.CreateInBoundsGEP(
      GFmtAppend->getValueType(), GFmtAppend,
      {B.getInt32(0), B.getInt32(0)}, "fmt_append_ptr");
  B.CreateCall(Sprintf, {AppendPtr, FmtAppendGEP, LineBuffer});
  
  // 更新计数器
  Value *NewCnt = B.CreateAdd(Offset, LineLen, "new_cnt");
  B.CreateStore(NewCnt, GBufferCnt);
  B.CreateBr(Exit);
  
  B.SetInsertPoint(Exit);
  B.CreateRetVoid();
  
  return LogFn;
}

static Function* getOrCreateLogger(Module &M, const std::string &LogPath) {
  Function *Existing = M.getFunction("__dpp_log");
  if (Existing && !Existing->isDeclaration())
    return Existing;
  return createLoggerImplementation(M, LogPath);
}

// 可保留的纯工具静态函数（不涉及成员声明）
static uint64_t getOperationSize(const Instruction *I) {
  if (const auto *LI = dyn_cast<LoadInst>(I)) {
    if (auto *Ty = LI->getType(); Ty->isSized()) {
      // 无法在编译期获取，返回0
      return 0;
    }
  }
  if (const auto *SI = dyn_cast<StoreInst>(I)) {
    if (auto *Ty = SI->getValueOperand()->getType(); Ty->isSized()) {
      return 0;
    }
  }
  if (const auto *CB = dyn_cast<CallBase>(I)) {
    if (const Function *F = CB->getCalledFunction()) {
      StringRef Name = F->getName();
      // malloc/calloc 可从参数推断，但这里先简化
      if (Name.equals("malloc") || Name.equals("calloc")) {
        // 从第一个参数读取大小值（编译期可能不可得）
        if (CB->arg_size() > 0) {
          if (auto *CI = dyn_cast<ConstantInt>(CB->getArgOperand(0))) {
            return CI->getZExtValue();
          }
        }
      }
    }
  }
  return 0;
}

static void insertLogBefore(Instruction *IP, uint64_t Id, int Op, const Value *Ptr, 
                           Value *Size, Module &M, const std::string &LogPath) {
  if (!IP || !Ptr) {
    if (Op == 2) errs() << "[INSERT-LOG-BEFORE] 跳过：IP或Ptr为空\n";
    return;
  }
  
  // 跳过 __dpp_log 函数内部的任何插桩，避免无限递归
  if (const Function *F = IP->getFunction()) {
    if (F->getName().equals("__dpp_log")) {
      if (Op == 2) errs() << "[INSERT-LOG-BEFORE] 跳过：在__dpp_log函数内部\n";
      return;
    }
  }
  
  // 检查 Ptr 是否为指针类型
  if (!Ptr->getType()->isPointerTy()) {
    if (Op == 2) errs() << "[INSERT-LOG-BEFORE] 跳过：Ptr非指针类型\n";
    return; // 跳过非指针类型
  }
  
  // 如果 Ptr 是由另一条指令定义，确保插入点不在其定义之前
  if (const auto *PtrInst = dyn_cast<Instruction>(Ptr)) {
    const BasicBlock *DefBB = PtrInst->getParent();
    const BasicBlock *UseBB = IP->getParent();
    if (DefBB != UseBB) {
      // 跨基本块：在定义之后插桩，避免支配性问题
      insertLogAfter(const_cast<Instruction*>(PtrInst), Id, Op, Ptr, Size, M, LogPath);
      return;
    }
  }
  
  llvm::IRBuilder<> B(IP);
  
  // 同一基本块但定义在使用之后，则移动插入点到定义之后
  if (const auto *PtrInst2 = dyn_cast<Instruction>(Ptr)) {
    if (!PtrInst2->comesBefore(IP)) {
      if (const Instruction *AfterDefC = PtrInst2->getNextNode()) {
        Instruction *AfterDef = const_cast<Instruction*>(AfterDefC);
        B.SetInsertPoint(AfterDef);
      } else {
        // 无法安全移动，保守跳过
        return;
      }
    }
  }
  
  Type *I8PtrTy = Type::getInt8PtrTy(M.getContext());
  Value *Cast = nullptr;
  
  // 如果已经是 i8*,直接使用;否则进行 bitcast
  if (Ptr->getType() == I8PtrTy) {
    Cast = const_cast<Value*>(Ptr);
  } else {
    Cast = B.CreateBitCast(const_cast<Value*>(Ptr), I8PtrTy);
  }
  
  if (!Size) Size = B.getInt64(0);
  B.CreateCall(getOrCreateLogger(M, LogPath), {B.getInt64(Id), B.getInt32(Op), Cast, Size});
  
  if (Op == 2) {
    errs() << "[INSERT-LOG-BEFORE] ✓ 成功插入 id=" << Id << " Op=" << Op << "\n";
  }
}

static void insertLogAfter(Instruction *IP, uint64_t Id, int Op, const Value *Ptr,
                          Value *Size, Module &M, const std::string &LogPath) {
  if (!IP || !Ptr) return;
  Instruction *Next = IP->getNextNode();
  if (!Next) return insertLogBefore(IP, Id, Op, Ptr, Size, M, LogPath);
  insertLogBefore(Next, Id, Op, Ptr, Size, M, LogPath);
}

} // namespace

// ========== 改为成员实现（public）==========

StringRef DPPRule13::getCalledFuncName(const CallBase *CB) const {
  if (!CB) return "";
  if (const Function *F = CB->getCalledFunction())
    return F->getName();
  const Value *CV = CB->getCalledOperand();
  if (!CV) return "";
  CV = CV->stripPointerCasts();
  if (const Function *F2 = dyn_cast<Function>(CV))
    return F2->getName();
  return "";
}

bool DPPRule13::isCallerKnownAlloc(const Function *F) const {
  if (!F) return false;
  StringRef Name = F->getName();
  return DPP::isKnownAllocFunction(Name) || DPP::isWrapperAllocLikeName(Name);
}

bool DPPRule13::isCallerKnownDealloc(const Function *F) const {
  if (!F) return false;
  StringRef Name = F->getName();
  return DPP::isKnownDeallocFunction(Name) || DPP::isWrapperDeallocLikeName(Name);
}

bool DPPRule13::isAllocFunc(StringRef CalleeName, const Function *Caller) const {
  if (CalleeName.empty()) return false;
  if (!DPP::isKnownAllocFunction(CalleeName)) return false;
  // 避免把包装函数内部的分配再计一次
  if (Caller && isCallerKnownAlloc(Caller)) return false;
  return true;
}

bool DPPRule13::isDeallocFunc(StringRef CalleeName, const Function *Caller) const {
  if (CalleeName.empty()) return false;
  if (!DPP::isKnownDeallocFunction(CalleeName)) return false;
  // 过滤包装函数内部的释放调用（已通过 Step 4 参数插桩捕获）
  if (Caller && isCallerKnownDealloc(Caller)) return false;
  return true;
}

bool DPPRule13::isAllocCall(const CallBase *CB) const {
  if (!CB) return false;
  StringRef Name = getCalledFuncName(CB);
  const Function *Caller = CB->getFunction();
  auto WrapperKind = DPP::classifyWrapperCall(CB);
  if (WrapperKind == DPP::WrapperCallKind::Alloc)
    return !isCallerKnownAlloc(Caller);
  if (WrapperKind == DPP::WrapperCallKind::Dealloc)
    return false;
  
  // 1) 优先通过名称识别（包括外部声明的 malloc/new 等）
  if (isAllocFunc(Name, Caller)) return true;
  
  // 2) 仅对有定义的直接调用使用 Saber（避免 SVF 断言）
  const Function *Callee = CB->getCalledFunction();
  if (Callee && !Callee->isDeclaration()) {
    if (SaberCheckerAPI::getCheckerAPI()->isMemAlloc(CB))
      return !isCallerKnownAlloc(Caller);
  }
  
  return false;
}

bool DPPRule13::isDeallocCall(const CallBase *CB) const {
  if (!CB) return false;
  StringRef Name = getCalledFuncName(CB);
  const Function *Caller = CB->getFunction();
  auto WrapperKind = DPP::classifyWrapperCall(CB);
  if (WrapperKind == DPP::WrapperCallKind::Dealloc)
    return !isCallerKnownDealloc(Caller);
  if (WrapperKind == DPP::WrapperCallKind::Alloc)
    return false;
  
  // 1) 优先通过名称识别（包括外部声明的 free/delete 等）
  if (isDeallocFunc(Name, Caller)) return true;
  
  // 2) 仅对有定义的直接调用使用 Saber（避免 SVF 断言）
  const Function *Callee = CB->getCalledFunction();
  if (Callee && !Callee->isDeclaration()) {
    //if (SaberCheckerAPI::getCheckerAPI()->isMemDealloc(CB))
      return !isCallerKnownDealloc(Caller);
  }
  
  return false;
}

// 以前是静态的 getSizeValue，改为成员
Value *DPPRule13::getSizeValue(Instruction *I, IRBuilder<> &B, Module &M) const {
  Type *I64Ty = Type::getInt64Ty(M.getContext());
  if (const auto *CB = dyn_cast<CallBase>(I)) {
    StringRef Name = getCalledFuncName(CB);
    if (Name.equals("malloc")) {
      Value *Arg = const_cast<Value*>(CB->getArgOperand(0));
      if (Arg->getType() == I64Ty) return Arg;
      if (Arg->getType()->isIntegerTy()) {
        unsigned BW = cast<IntegerType>(Arg->getType())->getBitWidth();
        return BW < 64 ? (Value*)B.CreateZExt(Arg, I64Ty) : (Value*)B.CreateTrunc(Arg, I64Ty);
      }
      return B.getInt64(0);
    }
    if (Name.equals("calloc")) {
      Value *Count = const_cast<Value*>(CB->getArgOperand(0));
      Value *Size  = const_cast<Value*>(CB->getArgOperand(1));
      if (Count->getType() != I64Ty) {
        if (Count->getType()->isIntegerTy()) {
          unsigned BW = cast<IntegerType>(Count->getType())->getBitWidth();
          Count = BW < 64 ? (Value*)B.CreateZExt(Count, I64Ty) : (Value*)B.CreateTrunc(Count, I64Ty);
        } else {
          return B.getInt64(0);
        }
      }
      if (Size->getType() != I64Ty) {
        if (Size->getType()->isIntegerTy()) {
          unsigned BW = cast<IntegerType>(Size->getType())->getBitWidth();
          Size = BW < 64 ? (Value*)B.CreateZExt(Size, I64Ty) : (Value*)B.CreateTrunc(Size, I64Ty);
        } else {
          return B.getInt64(0);
        }
      }
      return B.CreateMul(Count, Size);
    }
  }
  return B.getInt64(0);
}

// ========== 其余逻辑保持不变（collectAllAllocationSites/collectPtrLifespan/run 等）==========

// 在 run() 中，修改调用点为成员 getSizeValue：
/*
  if (auto *CB = dyn_cast<CallBase>(Seed)) {
    IRBuilder<> B(const_cast<CallBase*>(CB));
    Value *Size = this->getSizeValue(const_cast<Instruction*>(Seed), B, M);
    insertLogAfter(const_cast<CallBase*>(CB), Id, 0, CB, Size, M, LogPath);
    // ...
  }
*/

// 确保 isAllocCall/isDeallocCall 的内部已改为调用成员 isAllocFunc/isDeallocFunc

PreservedAnalyses DPPRule13::run(Module &M, AnalysisManager<Module> &AM) {
  auto &SVFRes = AM.getResult<SVFInitPass>(M);
  PAG *pag = SVFRes.SVFParams.pag;
  SVFG *svfg = SVFRes.SVFParams.svfg;
  FlowSensitive *pta = svfg ? static_cast<FlowSensitive *>(svfg->getPTA()) : nullptr;
  DDAClient *ddaClient = SVFRes.SVFParams.dda;

  std::unique_ptr<ContextDDA> OwnedCtxDDA;
  ContextDDA *CtxDDA = nullptr;
  if (Rule13EnableContextDDA && pag && ddaClient) {
    OwnedCtxDDA = std::make_unique<ContextDDA>(pag, ddaClient);
    OwnedCtxDDA->initialize();
    CtxDDA = OwnedCtxDDA.get();
  }

  // 1) 收集所有分配点（已在本文件实现：collectAllAllocationSites）
  AllocInfoMap AllocAliases;
  collectAllAllocationSites(M, AllocAliases);

  // 2) 准备分析器
  auto &FAMgr = AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();

  // 3) 分配唯一ID并插桩
  DenseMap<const Instruction *, uint64_t> AllocIds;
  uint64_t NextId = 0;
  bool Changed = false;
  std::string LogPath = Rule13LogPath;

  DenseSet<const Instruction*> DoneAlloc, DoneUse, DoneFree;

  for (auto &KV : AllocAliases) {
    const Instruction *Seed = KV.first;
    if (!Seed) continue;

    uint64_t Id = NextId++;
    AllocIds[Seed] = Id;

    // 2.5) 计算生命周期（已在本文件实现：collectPtrLifespan）
    PtrLifespan LS = collectPtrLifespan(Seed, pag, pta, svfg, CtxDDA,
                                        M.getDataLayout(), FAMgr,
                                        &SVFRes.SVFParams.InstToSVFG);

    // 调试：检查特定分配函数的释放指令
    if (const auto *AllocCB = dyn_cast<CallBase>(Seed)) {
      StringRef AllocFuncName = getCalledFuncName(AllocCB);
      if (AllocFuncName.equals("_zip_buffer_new_from_source")) {
        errs() << "\n========== 调试信息: _zip_buffer_new_from_source ==========\n";
        errs() << "分配指令: " << *Seed << "\n";
        if (const DILocation *DILoc = Seed->getDebugLoc()) {
          errs() << "分配位置: " << DILoc->getFilename() << ":" 
                 << DILoc->getLine() << ":" << DILoc->getColumn() << "\n";
        }
        errs() << "LS.Frees 中有 " << LS.Frees.size() << " 个释放指令:\n";
        
        for (size_t i = 0; i < LS.Frees.size(); i++) {
          const Instruction *FreeInst = LS.Frees[i];
          errs() << "\n  [释放 #" << (i+1) << "]\n";
          errs() << "    IR: " << *FreeInst << "\n";
          
          if (const DILocation *DI = FreeInst->getDebugLoc()) {
            errs() << "    位置: " << DI->getFilename() << ":" 
                   << DI->getLine() << ":" << DI->getColumn() << "\n";
          } else {
            errs() << "    位置: 无调试信息\n";
          }
          
          // 打印调用者函数信息
          if (const Function *ParentFunc = FreeInst->getFunction()) {
            errs() << "    所在函数: " << ParentFunc->getName() << "\n";
            
            // 如果是 call 指令，打印被调用函数名
            if (const auto *CB = dyn_cast<CallBase>(FreeInst)) {
              StringRef CalledName = getCalledFuncName(CB);
              errs() << "    调用的函数: " << CalledName << "\n";
              
              // 打印参数
              errs() << "    参数个数: " << CB->arg_size() << "\n";
              for (unsigned argIdx = 0; argIdx < CB->arg_size(); argIdx++) {
                Value *Arg = CB->getArgOperand(argIdx);
                if (Arg && Arg->getType()->isPointerTy()) {
                  errs() << "      [参数 " << argIdx << "] 指针参数: ";
                  if (const Instruction *ArgInst = dyn_cast<Instruction>(Arg)) {
                    errs() << "定义于: " << *ArgInst;
                    if (const DILocation *ArgDI = ArgInst->getDebugLoc()) {
                      errs() << " 位置: " << ArgDI->getFilename() << ":"
                             << ArgDI->getLine();
                    }
                  } else {
                    errs() << Arg->getName();
                  }
                  errs() << "\n";
                }
              }
            }
          }
        }
        errs() << "\n========== 调试信息结束 ==========\n\n";
      }
    }

    // 分配:在调用点之后插桩(无论是包装函数还是直接分配)
    if (auto *CB = dyn_cast<CallBase>(Seed)) {
      if (!DoneAlloc.count(CB)) {
        IRBuilder<> B(const_cast<CallBase*>(CB));
        Value *Size = this->getSizeValue(const_cast<Instruction*>(Seed), B, M);
        
        // 在调用点之后插桩,记录返回值
        insertLogAfter(const_cast<CallBase*>(CB), Id, /*op=*/0, CB, Size, M, LogPath);
        DoneAlloc.insert(CB);
        Changed = true;
        
        if (Rule13Verbose) {
          StringRef CalleeName = getCalledFuncName(CB);
          errs() << "[Rule13] alloc id=" << Id << " @call " << CalleeName << "\n";
        }
      }
    }

    // 使用：记录，但确保被记录值的定义支配插入点
    for (const Instruction *U : LS.Uses) {
      if (!U || DoneUse.count(U)) continue;
      const Value *PtrToLog = nullptr;

      if (const auto *LI = dyn_cast<LoadInst>(U)) {
        // 记录 load 的结果，必须在其之后插桩
        PtrToLog = LI;
        insertLogAfter(const_cast<Instruction*>(U), Id, /*op=*/1, PtrToLog, nullptr, M, LogPath);
        DoneUse.insert(U);
        Changed = true;
        if (Rule13Verbose)
          errs() << "[Rule13] use(load) id=" << Id << " @" << *U << "\n";
        continue;
      }

      if (const auto *SI = dyn_cast<StoreInst>(U)) {
        const Value *V = SI->getValueOperand();
        if (V && V->getType()->isPointerTy())
          PtrToLog = V;
        if (PtrToLog) {
          if (const auto *DefI = dyn_cast<Instruction>(PtrToLog)) {
            if (DefI->getParent() == U->getParent() && DefI->comesBefore(U)) {
              insertLogBefore(const_cast<Instruction*>(U), Id, /*op=*/1, PtrToLog, nullptr, M, LogPath);
            } else {
              // 在定义之后插桩，避免跨块或定义在后导致的支配问题
              insertLogAfter(const_cast<Instruction*>(DefI), Id, /*op=*/1, PtrToLog, nullptr, M, LogPath);
            }
          } else {
            // 参数/全局/常量：安全
            insertLogBefore(const_cast<Instruction*>(U), Id, /*op=*/1, PtrToLog, nullptr, M, LogPath);
          }
          DoneUse.insert(U);
          Changed = true;
          if (Rule13Verbose)
            errs() << "[Rule13] use(store) id=" << Id << " @" << *U << "\n";
        }
        continue;
      }

      if (const auto *CB = dyn_cast<CallBase>(U)) {
        // 优先记录别名的指针实参；若无则若调用返回值是指针则记录其结果（在之后）
        for (auto &A : CB->args()) {
          if (A && A->getType()->isPointerTy()) { PtrToLog = A.get(); break; }
        }
        if (PtrToLog) {
          if (const auto *DefI = dyn_cast<Instruction>(PtrToLog)) {
            if (DefI->getParent() == U->getParent() && DefI->comesBefore(U)) {
              insertLogBefore(const_cast<Instruction*>(U), Id, /*op=*/1, PtrToLog, nullptr, M, LogPath);
            } else {
              insertLogAfter(const_cast<Instruction*>(DefI), Id, /*op=*/1, PtrToLog, nullptr, M, LogPath);
            }
          } else {
            insertLogBefore(const_cast<Instruction*>(U), Id, /*op=*/1, PtrToLog, nullptr, M, LogPath);
          }
          DoneUse.insert(U);
          Changed = true;
          if (Rule13Verbose)
            errs() << "[Rule13] use(call-arg) id=" << Id << " @" << *U << "\n";
          continue;
        }
        // 无指针参数但返回指针：在调用之后记录返回值
        if (U->getType()->isPointerTy()) {
          PtrToLog = U;
          insertLogAfter(const_cast<Instruction*>(U), Id, /*op=*/1, PtrToLog, nullptr, M, LogPath);
          DoneUse.insert(U);
          Changed = true;
          if (Rule13Verbose)
            errs() << "[Rule13] use(call-ret) id=" << Id << " @" << *U << "\n";
        }
        continue;
      }
    }

    // 释放：记录 free/delete 调用所用的指针，但保证支配性
    for (size_t FreeIdx = 0; FreeIdx < LS.Frees.size(); FreeIdx++) {
      const Instruction *F = LS.Frees[FreeIdx];
      if (!F || DoneFree.count(F)) continue;
      
      // 诊断：检查指令指针有效性
      if (const auto *AllocCB = dyn_cast<CallBase>(Seed)) {
        StringRef AllocFuncName = getCalledFuncName(AllocCB);
        if (AllocFuncName.equals("_zip_buffer_new_from_source")) {
          errs() << "[DIAG-Free-" << FreeIdx << "] 指令内存地址: " << (void*)F << "\n";
          errs() << "             指令: " << *F << "\n";
          if (const auto *TestCB = dyn_cast<CallBase>(F)) {
            errs() << "             dyn_cast<CallBase>: " << (void*)TestCB << " (指针相等: " << (TestCB == F ? "是" : "否") << ")\n";
          }
        }
      }
      
      if (const auto *CB = dyn_cast<CallBase>(F)) {
        // 不在释放包装函数体内插桩（如 _zip_free 内部的 free）
        if (isCallerKnownDealloc(CB->getFunction())) continue;
        
        // 调试：检查特定函数的释放
        if (const auto *AllocCB = dyn_cast<CallBase>(Seed)) {
          StringRef AllocFuncName = getCalledFuncName(AllocCB);
          if (AllocFuncName.equals("_zip_buffer_new_from_source")) {
            StringRef FreeFuncName = getCalledFuncName(CB);
            errs() << "[DEBUG-Free-" << FreeIdx << "] 处理释放指令: " << FreeFuncName << " @" << *CB << "\n";
            errs() << "               指针地址: " << (void*)CB << "\n";
            errs() << "               是否在 DoneFree 中: " << (DoneFree.count(F) ? "是" : "否") << "\n";
            errs() << "               是否在释放包装函数体内: " << (isCallerKnownDealloc(CB->getFunction()) ? "是" : "否") << "\n";
          }
        }
        
        for (auto &A : CB->args()) {
          if (A && A->getType()->isPointerTy()) {
            const Value *PtrArg = A.get();
            
            // 诊断：检查参数
            if (const auto *AllocCB = dyn_cast<CallBase>(Seed)) {
              StringRef AllocFuncName = getCalledFuncName(AllocCB);
              if (AllocFuncName.equals("_zip_buffer_new_from_source")) {
                errs() << "[FREE-ARG] 释放指令的指针参数: " << *PtrArg << "\n";
              }
            }
            
            if (const auto *DefI = dyn_cast<Instruction>(PtrArg)) {
              if (DefI->getParent() == F->getParent() && DefI->comesBefore(F)) {
                if (const auto *AllocCB = dyn_cast<CallBase>(Seed)) {
                  StringRef AllocFuncName = getCalledFuncName(AllocCB);
                  if (AllocFuncName.equals("_zip_buffer_new_from_source")) {
                    errs() << "[INSERTING-LOG] 在 CB 前插入日志\n";
                  }
                }
                insertLogBefore(const_cast<CallBase*>(CB), Id, /*op=*/2, PtrArg, nullptr, M, LogPath);
              } else {
                if (const auto *AllocCB = dyn_cast<CallBase>(Seed)) {
                  StringRef AllocFuncName = getCalledFuncName(AllocCB);
                  if (AllocFuncName.equals("_zip_buffer_new_from_source")) {
                    errs() << "[INSERTING-LOG] 在 DefI 后插入日志\n";
                  }
                }
                insertLogAfter(const_cast<Instruction*>(DefI), Id, /*op=*/2, PtrArg, nullptr, M, LogPath);
              }
            } else {
              if (const auto *AllocCB = dyn_cast<CallBase>(Seed)) {
                StringRef AllocFuncName = getCalledFuncName(AllocCB);
                if (AllocFuncName.equals("_zip_buffer_new_from_source")) {
                  errs() << "[INSERTING-LOG] PtrArg非指令，在 CB 前插入日志\n";
                }
              }
              insertLogBefore(const_cast<CallBase*>(CB), Id, /*op=*/2, PtrArg, nullptr, M, LogPath);
            }
            DoneFree.insert(F);
            Changed = true;
            if (Rule13Verbose)
              errs() << "[Rule13] free id=" << Id << " @" << *CB << "\n";
            break;
          }
        }
      }
    }
  }

  if (OwnedCtxDDA) OwnedCtxDDA->finalize();
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

// ================= 实现：收集分配点 =================
void DPPRule13::collectAllAllocationSites(Module &M, AllocInfoMap &AllocAliases) {
  for (Function &F : M) {
    if (F.isDeclaration()) continue;
    // 跳过 __dpp_log 函数，避免对其内部的 malloc 插桩导致无限递归
    if (F.getName().equals("__dpp_log")) continue;
    for (Instruction &I : instructions(F)) {
      if (auto *CB = dyn_cast<CallBase>(&I)) {
        if (isAllocCall(CB))
          AllocAliases[CB];
      }
    }
  }
}

// ================= 实现：生命周期收集（复用 Rule11 逻辑） =================
DPPRule13::PtrLifespan DPPRule13::collectPtrLifespan(
    const Instruction *AllocI, SVF::PAG *pag, SVF::FlowSensitive *pta, SVF::SVFG *svfg,
    SVF::ContextDDA *CtxDDA, const DataLayout &DL, AnalysisManager<Function> &FAMgr,
    const DenseMap<const Instruction *, const SVF::StmtVFGNode *> *InstSVFGMap) const {

  PtrLifespan LS;
  if (!AllocI || !pag || !pta)
    return LS;

  FuncSet ScopedFuncs;
  if (const Function *RootF = AllocI->getFunction())
    ScopedFuncs.insert(RootF);

  // 目标对象集合：用于过滤 load/返回值是否真的指向当前分配
  SetVector<SVF::NodeID> TargetObjs;
  if (pag->hasValueNode(AllocI)) {
    SVF::NodeID vId = pag->getValueNode(AllocI);
    const SVF::NodeBS &pts = pta->getPts(vId);
    for (auto it = pts.begin(); it != pts.end(); ++it)
      TargetObjs.insert(*it);
  }

  SetVector<const Value *> PtrWL;
  SetVector<const Value *> AddrWL;
  SetVector<const Value *> TrackedAddrs;
  SmallPtrSet<const Instruction *, 32> SeenUse, SeenFree;
  SmallPtrSet<const Value *, 32> ProcessedPtr;

  struct AddrKey {
    const Value *Base = nullptr;
    bool OffsetKnown = false;
    int64_t Offset = 0;
  };
  struct AddrKeyLess {
    bool operator()(const AddrKey &A, const AddrKey &B) const {
      if (A.Base != B.Base)
        return A.Base < B.Base;
      if (A.OffsetKnown != B.OffsetKnown)
        return A.OffsetKnown < B.OffsetKnown;
      return A.Offset < B.Offset;
    }
  };
  std::set<AddrKey, AddrKeyLess> TrackedAddrKeys;

  auto getAddrKey = [&](const Value *Addr) -> AddrKey {
    AddrKey K;
    if (!Addr || !Addr->getType()->isPointerTy())
      return K;
    const Value *Base = Addr->stripPointerCasts();
    const GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(Addr);
    if (GEP) {
      Base = GEP->getPointerOperand()->stripPointerCasts();
      APInt Off(DL.getIndexSizeInBits(GEP->getPointerAddressSpace()), 0);
      if (GEP->accumulateConstantOffset(DL, Off)) {
        K.OffsetKnown = true;
        K.Offset = Off.getSExtValue();
      } else if (const Function *F = GEP->getFunction()) {
        auto &SE = FAMgr.getResult<ScalarEvolutionAnalysis>(*const_cast<Function *>(F));
        const SCEV *S = SE.getSCEV(const_cast<GetElementPtrInst *>(GEP));
        if (const auto *SC = dyn_cast<SCEVConstant>(S)) {
          K.OffsetKnown = true;
          K.Offset = SC->getAPInt().getSExtValue();
        }
      }
    }
    K.Base = Base;
    return K;
  };

  auto addrKeyAlias = [&](const AddrKey &A, const AddrKey &B) -> bool {
    if (A.Base == nullptr || B.Base == nullptr)
      return false;
    if (A.Base != B.Base)
      return false;
    if (A.OffsetKnown && B.OffsetKnown)
      return A.Offset == B.Offset;
    // 任一未知则保守认为同基址别名
    return true;
  };

  auto enqueuePtr = [&](const Value *Ptr) {
    if (!Ptr || !Ptr->getType()->isPointerTy())
      return;
    // 已经处理过的指针不再重复入队，避免 PHI/bitcast 自循环导致的反复 def-use 传播
    if (ProcessedPtr.count(Ptr))
      return;
    if (!PtrWL.insert(Ptr))
      return;
    LS.Ptrs.insert(Ptr);
  };

  auto enqueueAddr = [&](const Value *Addr) {
    if (!Addr || !Addr->getType()->isPointerTy())
      return;
    if (!AddrWL.insert(Addr))
      return;
    TrackedAddrs.insert(Addr);
    AddrKey K = getAddrKey(Addr);
    bool Exists = false;
    for (const auto &E : TrackedAddrKeys)
      if (addrKeyAlias(E, K)) {
        Exists = true;
        break;
      }
    if (!Exists)
      TrackedAddrKeys.insert(K);
  };

  auto samePtr = [&](const Value *A, const Value *B) -> bool {
    if (A == B)
      return true;
    const Value *SA = A ? A->stripPointerCasts() : nullptr;
    const Value *SB = B ? B->stripPointerCasts() : nullptr;
    return SA && SA == SB;
  };

  auto isPtrAlias = [&](const Value *V) -> bool {
    if (!V || !V->getType()->isPointerTy())
      return false;
    if (LS.Ptrs.count(V) || LS.Ptrs.count(V->stripPointerCasts()))
      return true;
    return false;
  };

  auto addrAlias = [&](const Value *A, const Value *B) -> bool {
    if (!A || !B || !A->getType()->isPointerTy() || !B->getType()->isPointerTy())
      return false;
    if (samePtr(A, B))
      return true;
    auto baseOf = [](const Value *V) -> const Value * {
      if (!V)
        return nullptr;
      if (const auto *G = dyn_cast<GetElementPtrInst>(V))
        return G->getPointerOperand()->stripPointerCasts();
      return V->stripPointerCasts();
    };
    const Value *BaseA = baseOf(A);
    const Value *BaseB = baseOf(B);
    if (BaseA && BaseB && BaseA == BaseB)
      return true;
    if (CtxDDA && pag->hasValueNode(A) && pag->hasValueNode(B)) {
      ContextCond Cond;
      CxtVar VarA(Cond, pag->getValueNode(A));
      CxtVar VarB(Cond, pag->getValueNode(B));
      const CxtPtSet &PtsA = CtxDDA->computeDDAPts(VarA);
      const CxtPtSet &PtsB = CtxDDA->computeDDAPts(VarB);
      for (auto ItA = PtsA.begin(); ItA != PtsA.end(); ++ItA)
        for (auto ItB = PtsB.begin(); ItB != PtsB.end(); ++ItB)
          if (ItA->get_id() == ItB->get_id())
            return true;
    } else if (pag->hasValueNode(A) && pag->hasValueNode(B)) {
      const SVF::NodeBS &PtsA = pta->getPts(pag->getValueNode(A));
      const SVF::NodeBS &PtsB = pta->getPts(pag->getValueNode(B));
      for (auto it = PtsA.begin(); it != PtsA.end(); ++it)
        if (PtsB.test(*it))
          return true;
    }
    return false;
  };

  auto isAddrTracked = [&](const Value *Addr) -> bool {
    if (!Addr || !Addr->getType()->isPointerTy())
      return false;
    AddrKey K = getAddrKey(Addr);
    for (const auto &E : TrackedAddrKeys)
      if (addrKeyAlias(E, K))
        return true;
    for (const Value *T : TrackedAddrs)
      if (addrAlias(Addr, T))
        return true;
    return false;
  };

  auto ptrIntersectsTarget = [&](const Value *V) -> bool {
    if (!V || !V->getType()->isPointerTy() || TargetObjs.empty())
      return false;
    if (!pag->hasValueNode(V))
      return false;
    if (CtxDDA) {
      ContextCond Cond;
      CxtVar Var(Cond, pag->getValueNode(V));
      const CxtPtSet &Pts = CtxDDA->computeDDAPts(Var);
      for (auto It = Pts.begin(); It != Pts.end(); ++It)
        if (TargetObjs.count(It->get_id()))
          return true;
      return false;
    }
    const SVF::NodeBS &Pts = pta->getPts(pag->getValueNode(V));
    for (auto it = Pts.begin(); it != Pts.end(); ++it)
      if (TargetObjs.count(*it))
        return true;
    return false;
  };

  auto propagateStoreViaSVFG = [&](const StoreInst *SI) {
    if (!svfg || !pag || !SI)
      return;
    const SVFGNode *Def = nullptr;
    if (InstSVFGMap) {
      auto It = InstSVFGMap->find(SI);
      if (It != InstSVFGMap->end())
        Def = It->second;
    }
    if (!Def)
      return;
    SmallPtrSet<const SVFGNode *, 32> Visited;
    SmallVector<const SVFGNode *, 16> Worklist;
    Worklist.push_back(Def);
    Visited.insert(Def);
    while (!Worklist.empty()) {
      const SVFGNode *N = Worklist.pop_back_val();
      for (auto It = N->OutEdgeBegin(), End = N->OutEdgeEnd(); It != End; ++It) {
        const SVFGEdge *E = *It;
        if (!E)
          continue;
        if (!SVFUtil::isa<IndirectSVFGEdge>(E))
          continue;
        const SVFGNode *Dst = E->getDstNode();
        if (!Dst || !Visited.insert(Dst).second)
          continue;
        if (SVFUtil::isa<IntraMSSAPHISVFGNode>(Dst) ||
            SVFUtil::isa<InterMSSAPHISVFGNode>(Dst)) {
          Worklist.push_back(Dst);
          continue;
        }
        if (const auto *Stmt = dyn_cast<StmtSVFGNode>(Dst)) {
          const Instruction *Inst = dyn_cast_or_null<Instruction>(Stmt->getInst());
          if (const auto *LI = dyn_cast_or_null<LoadInst>(Inst)) {
            if (!LI->getType()->isPointerTy())
              continue;
            if (ptrIntersectsTarget(LI)) {
              if (SeenUse.insert(LI).second)
                LS.Uses.push_back(LI);
              enqueuePtr(LI);
              enqueueAddr(LI->getPointerOperand());
            }
          }
        }
      }
    }
  };

  enqueuePtr(AllocI);

  while (!PtrWL.empty()) {
    const Value *Cur = PtrWL.pop_back_val();
    if (!ProcessedPtr.insert(Cur).second)
      continue;

    for (const User *U : Cur->users()) {
      const Instruction *Inst = dyn_cast<Instruction>(U);
      if (!Inst)
        continue;
      if (isCallerKnownAlloc(Inst->getFunction()))
        continue;

      if (const BitCastInst *BC = dyn_cast<BitCastInst>(Inst)) {
        enqueuePtr(BC);
        continue;
      }
      if (const PHINode *PHI = dyn_cast<PHINode>(Inst)) {
        enqueuePtr(PHI);
        continue;
      }
      if (const SelectInst *Sel = dyn_cast<SelectInst>(Inst)) {
        enqueuePtr(Sel);
        continue;
      }
      if (const GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(Inst)) {
        if (SeenUse.insert(Inst).second)
          LS.Uses.push_back(Inst);
        continue;
      }
      if (const LoadInst *LI = dyn_cast<LoadInst>(Inst)) {
        if (SeenUse.insert(Inst).second)
          LS.Uses.push_back(Inst);
        if (isAddrTracked(LI->getPointerOperand()) ||
            addrAlias(LI->getPointerOperand(), Cur)) {
          if (ptrIntersectsTarget(LI))
            enqueuePtr(LI);
        }
        continue;
      }
      if (const StoreInst *SI = dyn_cast<StoreInst>(Inst)) {
        if (SeenUse.insert(Inst).second)
          LS.Uses.push_back(Inst);
        const Value *Stored = SI->getValueOperand();
        if (Stored && Stored->getType()->isPointerTy() &&
            (isPtrAlias(Stored) || ptrIntersectsTarget(Stored)))
          enqueueAddr(SI->getPointerOperand());
        propagateStoreViaSVFG(SI);
        continue;
      }
      if (const CallBase *CB = dyn_cast<CallBase>(Inst)) {
        bool HasAliasArg = false;
        for (auto &Arg : CB->args()) {
          if (isPtrAlias(Arg)) {
            HasAliasArg = true;
            break;
          }
        }
        bool IsDealloc = (DPP::isWrapperDeallocCall(CB) ||
                          DPP::isDeallocFunc(getCalledFuncName(CB)) ) &&
                         isDeallocCall(CB);
        if (HasAliasArg && IsDealloc) {
          if (SeenFree.insert(Inst).second)
            LS.Frees.push_back(Inst);
          continue;
        } else {
          if (HasAliasArg && SeenUse.insert(Inst).second)
            LS.Uses.push_back(Inst);
        }

        if (HasAliasArg) {
        if (const Function *Callee = CB->getCalledFunction()) {
          if (!isCallerKnownAlloc(Callee) && !isCallerKnownDealloc(Callee)) {
            if (!Callee->isDeclaration())
              ScopedFuncs.insert(Callee);
            auto ParamIt = Callee->arg_begin();
            auto ParamEnd = Callee->arg_end();
            for (auto ArgIt = CB->arg_begin(); ArgIt != CB->arg_end() && ParamIt != ParamEnd; ++ArgIt, ++ParamIt) {
              Value *ArgV = ArgIt->get();
              if (!ArgV || !ArgV->getType()->isPointerTy())
                continue;
              if (isPtrAlias(ArgV) || ptrIntersectsTarget(ArgV))
                enqueuePtr(&*ParamIt);
            }
          }
        }
        if (CB->getType()->isPointerTy() && !isAllocCall(CB) && !isDeallocCall(CB))
          enqueuePtr(CB);
        }
        continue;
      }
      if (const ReturnInst *RI = dyn_cast<ReturnInst>(Inst)) {
        const Value *RetV = RI->getReturnValue();
        if (RetV && RetV->getType()->isPointerTy() &&
            (isPtrAlias(RetV) || ptrIntersectsTarget(RetV))) {
          if (const Function *Parent = RI->getFunction()) {
            if (!isCallerKnownAlloc(Parent)) {
              for (const User *CallerU : Parent->users()) {
                if (const CallBase *Caller = dyn_cast<CallBase>(CallerU)) {
                  if (const Function *CallerF = Caller->getFunction()) {
                    ScopedFuncs.insert(CallerF);
                    if (Caller->getType()->isPointerTy() && !isAllocCall(Caller))
                      enqueuePtr(Caller);
                  }
                }
              }
            }
          }
        }
        continue;
      }
    }
  }

  // 地址传播：仅沿 phi/select/bitcast/gep 传播已跟踪地址，再次触发 load
  while (!AddrWL.empty()) {//
    const Value *Addr = AddrWL.pop_back_val();
    for (const User *U : Addr->users()) {
      const Instruction *Inst = dyn_cast<Instruction>(U);
      if (!Inst)
        continue;

      if (const BitCastInst *BC = dyn_cast<BitCastInst>(Inst)) {
        enqueueAddr(BC);
        continue;
      }
      if (const PHINode *PHI = dyn_cast<PHINode>(Inst)) {
        enqueueAddr(PHI);
        continue;
      }
      if (const SelectInst *Sel = dyn_cast<SelectInst>(Inst)) {
        enqueueAddr(Sel);
        continue;
      }
      if (const GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(Inst)) {
        enqueueAddr(GEP);
        continue;
      }
      if (const LoadInst *LI = dyn_cast<LoadInst>(Inst)) {
        if (isAddrTracked(LI->getPointerOperand()) || addrAlias(LI->getPointerOperand(), Addr)) {
          if (SeenUse.insert(Inst).second)
            LS.Uses.push_back(Inst);
          enqueuePtr(LI);
        }
        continue;
      }
    }
  }

  AllocScopeCache[AllocI] = ScopedFuncs;
  return LS;
}
