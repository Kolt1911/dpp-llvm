//
// Created by salman on 7/18/21.
//

#include <fstream>

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/DPP/DPPUtils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/LineIterator.h"

#include "Graphs/SVFG.h"
#include "SVF-FE/LLVMUtil.h"
#include "SVF-FE/PAGBuilder.h"
#include "WPA/Andersen.h"

#define DEBUG_TYPE "DPPUtils"

using namespace llvm;
using namespace llvm::DPP;
using namespace SVF;
using namespace std;

static cl::opt<string> DppRuleNum("dpp-rule", cl::init("all"),
                                     cl::desc("Specify the rule number <rule x>"),
                                     cl::value_desc("rule number"));

static cl::opt<int32_t> DppTopK("dpp-topk", cl::init(100),
                                         cl::desc("Specify the number of top-k data objects"),
                                         cl::value_desc("number"));

static cl::opt<bool> DppIsLogIndividualRule("dpp-log-rule", cl::Hidden,
                                  cl::desc("DPP log individual rule"),
                                  cl::init(false));

static cl::opt<string> InputFileLibFunctions("dpp-input", cl::init("/media/hyb/DPP/dpp-llvm/dpp/data/functions.txt"),
                                             cl::desc("Specify the file for DPP related input"),
                                             cl::value_desc("filename"));

static cl::opt<string> DppOutputFile("dpp-output", cl::init("/media/hyb/DPP/dpp-llvm/dpp/data/dpp-logs.txt"),
                                     cl::desc("Specify the output file for DPP logs"),
                                     cl::value_desc("filename"));

static cl::opt<DpiType> DppDpiType("dpi-type", cl::init(DpiNone),
        cl::desc("Data-pointer prioritization type"),
        cl::value_desc("mode"),
        cl::values(clEnumValN(DpiNone, "none", "No data-pointer protection"),
                   clEnumValN(DpiFull, "full", "Data-pointer protection"),
                   clEnumValN(DpiDpp, "dpp", "Data-pointer protection with prioritization")));

static cl::opt<bool> EnableDppDpi("dpp-dpi", cl::Hidden,
                                    cl::desc("DPP backward-edge CFI"),
                                    cl::init(false));

static cl::opt<bool> EnableDppDpiUnionTypePunning("dpp-dpi-union-type-punning", cl::Hidden,
                                                    cl::desc("Disable DPP when loading union data members"),
                                                    cl::init(false));

static cl::opt<int32_t> BackwardCmps("dpp-num-backward-cmps", cl::init(2),
                                     cl::desc("Specify the number of backward cmps to consider for bound checking"),
                                     cl::value_desc("number"));

static cl::opt<int32_t> BackwardCmpPaths("dpp-num-backward-cmp-paths", cl::init(2),
                                         cl::desc("Specify the number of backward cmp paths to consider for bound checking"),
                                         cl::value_desc("number"));

static cl::opt<int32_t> NodeInPaths("dpp-num-nodes-in-path", cl::init(50),
                                         cl::desc("Specify the number of nodes in a path to get backward paths"),
                                         cl::value_desc("number"));


static cl::opt<std::string> Rule10WrapperCSV(
    "dpp-rule10-wrapper-csv",
    cl::desc("CSV file describing heap allocation wrapper functions for Rule10"),
    cl::init(""));


void llvm::DPP::setDppDpiUnionTypePunning(bool value) {
    EnableDppDpiUnionTypePunning = value;
}

bool llvm::DPP::useDpi() {
    return EnableDppDpi || (DppDpiType != DpiNone);
}

bool llvm::DPP::isUnionTypePunningSupported() {
    return EnableDppDpiUnionTypePunning;
}

llvm::DPP::DpiType DPP::getDpiType() {
    return DppDpiType;
}

int32_t llvm::DPP::getNumTopKDObjs() {
    return DppTopK;
}

bool llvm::DPP::isLogIndividualRule() {
    return DppIsLogIndividualRule;
}

string llvm::DPP::getRuleNum() {
    return DppRuleNum;
}

string llvm::DPP::getInputFilename() {
    return InputFileLibFunctions;
}

string llvm::DPP::getOutputFilename() {
    return DppOutputFile;
}

int32_t llvm::DPP::getNumBackwardCmps() {
    return BackwardCmps;
}

int32_t llvm::DPP::getNumBackwardCmpPaths() {
    return BackwardCmpPaths;
}

int32_t llvm::DPP::getNumNodesInPath() {
    return NodeInPaths;
}

bool llvm::DPP::isDataPointer(const Type *const T) {
    if (T && T->isPointerTy() && !T->isFunctionTy())
        return true;

    if (T && T->isArrayTy() && !T->isFunctionTy())
        return true;

    return false;
}

DenseSet<string *> llvm::DPP::getInputLibFunctions() {
    DenseSet<string *> IF;
    string line;
    ifstream inputFile (DPP::getInputFilename());
    string delimiter = " ";
    if (inputFile.is_open()) {
        while (getline(inputFile, line)) {
            auto pos = line.find(delimiter);
            string type = line.substr(0, pos);

            line.erase(0, pos + delimiter.length());

            string *func = new string(line);
            LLVM_DEBUG(dbgs() << "Reading function name = " << line << "\n");
            if (type.compare("IF") == 0)
                IF.insert(func);
        }
        inputFile.close();
    }
    else {
        LLVM_DEBUG(dbgs() << "Unable to open file\n");
    }

    return IF;
}

DenseSet<string *> llvm::DPP::getVulnLibFunctions() {
    DenseSet<string *> VF;
    string line;
    ifstream inputFile (DPP::getInputFilename());
    string delimiter = " ";
    if (inputFile.is_open()) {
        while (getline(inputFile, line)) {
            auto pos = line.find(delimiter);
            string type = line.substr(0, pos);

            line.erase(0, pos + delimiter.length());

            string *func = new string(line);
            LLVM_DEBUG(dbgs() << "Reading function name = " << line << "\n");
            if (type.compare("VULN") == 0)
                VF.insert(func);
        }
        inputFile.close();
    }
    else {
        LLVM_DEBUG(dbgs() << "Unable to open file\n");
    }

    return VF;
}

void llvm::DPP::writeDPPLogsToFile(string data) {
    std::ofstream outfile;
    auto filename = DPP::getOutputFilename();
    outfile.open(filename, std::ios_base::app); // append instead of overwrite
    outfile << data;
    outfile.close();
}

/// return the instructions where address taken objects are created, e.g., alloca or malloc, etc.
ValSet llvm::DPP::GetDataPointerInstructions(SVFG *svfg, bool needTotal) {
    ValSet Insts;

    /// for each address taken nodes
    for (auto SV = svfg->begin(); SV != svfg->end(); ++SV) {
        VFGNode *V = SV->second;
        if (auto *AVF = SVFUtil::dyn_cast<AddrVFGNode>(V) ) { // address vfg node
            Type *PTy = nullptr;//这里控制进入的节点，包装函数不是addrvfg，而是形参实参相关的

            if (AVF->getInst() && SVFUtil::dyn_cast<Instruction>(AVF->getInst())) {
                const auto *I = SVFUtil::dyn_cast<Instruction>(AVF->getInst());
                if (I->getOpcode() == Instruction::Alloca) {
                    if (const auto *AI = SVFUtil::dyn_cast<AllocaInst>(I)) {
                        PTy = AI->getAllocatedType();
                    }
                } else if (I->getOpcode() == Instruction::Call) {
                    if (const auto *CI = SVFUtil::dyn_cast<CallInst>(I)) {
                        auto CCF=CI->getFunction();
                        if (DPP::isKnownAllocFunction(CCF))//这里需要去掉位于已知allocfunc的malloc指针
                            continue;
                        PTy = CI->getCalledFunction()->getReturnType();
                    }//这个似乎不用管，就是获取全部的指针的
                }

            } else {
                /// add the global variable (may be) here
                if (AVF->getPAGSrcNode()->hasValue()) {
                    if (auto GlobalVar = llvm::dyn_cast<GlobalVariable>(AVF->getPAGSrcNode()->getValue())) {
                        if (DPP::isDataPointer(GlobalVar->getType()->getPointerElementType())) {
                            Insts.insert(GlobalVar);
                        }
                    }
                }

            }

            if (PTy && DPP::isDataPointer(PTy)) {
                if (const auto *I = SVFUtil::dyn_cast<Instruction>(AVF->getInst())) {
                    // for counting the total objects
                    if (needTotal) {
                        Insts.insert(I);

                    }else {
                        /// discard objects with constant operands
                        bool hasVarOperand = false;
                        for (auto Op = I->op_begin(); Op != I->op_end(); ++Op) {
                            if (llvm::isa<Constant>(Op->get()))
                                continue;

                            if (isConstantGetElemInst(Op->get()))
                                continue;

                            hasVarOperand = true;
                        }

                        if (hasVarOperand)
                            Insts.insert(I);
                    }
                }
            }
        }
        // 2) 新增：堆分配包装函数的实际返回/参数节点
  if (auto *RetNode = SVFUtil::dyn_cast<ActualRetVFGNode>(V)) {
    auto *cs = RetNode->getCallSite(); // getCallSite() 在 VFG 节点上是常见接口
    if (!cs) continue;
    auto CI=cs->getCallSite();
    if (!CI)
      continue;
    
    auto *CB = dyn_cast<CallBase>(CI);
    const Function *Callee = CB->getCalledFunction();
    if (!Callee)
      continue;

    // 只对已知堆分配（包装）函数处理
    if (!DPP::isKnownAllocFunction(Callee))
      continue;

    Type *PTy = Callee->getReturnType();
    if (PTy && DPP::isDataPointer(PTy)) {
      if (needTotal) {
        Insts.insert(CI);     // 把调用指令作为数据指针定义
      } else {
        bool hasVarOperand = false;
        for (auto Op = CI->op_begin(); Op != CI->op_end(); ++Op) {
          if (isa<Constant>(Op->get()))
            continue;
          if (isConstantGetElemInst(Op->get()))
            continue;
          hasVarOperand = true;
        }
        if (hasVarOperand)
          Insts.insert(CI);
      }
    }
  }
    }

    return Insts;
}


bool llvm::DPP::isConstantGetElemInst(const Value *V) {
    /// convert the value to a get element instruction and check all its operand to see if they are constant
    /// return false if any operand is not constant, otherwise return true
    if (const Instruction *I = llvm::dyn_cast<Instruction>(V)) {
        if (I->getOpcode() == Instruction::GetElementPtr) {
            for (auto Op = I->op_begin(); Op != I->op_end(); ++Op) {
                if (!llvm::isa<Constant>(Op->get()))
                    return false;
            }
            return true; // because we know get elem has two or three params and all of them are constant
        }
    }
    return false;
}


static llvm::StringRef stripQuotes(llvm::StringRef S) {
  S = S.trim();
  if (S.size() >= 2 && S.front() == '"' && S.back() == '"')
    S = S.drop_front().drop_back();
  return S.trim();
}


bool DPP::matchesBuiltinNewPrefix(StringRef Name) {
  static constexpr std::array<llvm::StringRef, 4> Prefixes{{"_Znwm", "_Znam", "_Znwj", "_Znaj"}};
  for (llvm::StringRef P : Prefixes)
    if (Name.startswith(P))
      return true;
  return false;
}

static bool AllocRegistryOnce=false;
static StringSet<> KnownAllocNames, WrapperAllocNames, KnownDeallocNames,
    WrapperDeallocNames, ExtraDeallocNames;
// 中文注释：记录已知释放函数对应的“释放参数下标”（0-based）。
static llvm::StringMap<unsigned> DeallocArgIndexMap;
static llvm::StringMap<WrapperFunctionInfo> WrapperFunctionInfos;

static void buildAllocWrapperRegistry() {

  KnownAllocNames.clear();
  WrapperAllocNames.clear();
  KnownDeallocNames.clear();
  WrapperDeallocNames.clear();
  ExtraDeallocNames.clear();
  DeallocArgIndexMap.clear();
  WrapperFunctionInfos.clear();

  auto AddAllocName = [&](llvm::StringRef Name, bool IsWrapper) {
    if (Name.empty())
      return;
    KnownAllocNames.insert(Name);
    if (IsWrapper)
      WrapperAllocNames.insert(Name);
  };

  auto AddDeallocName = [&](llvm::StringRef Name, bool IsWrapper,
                            unsigned ArgIndex = 0) {
    if (Name.empty())
      return;
    KnownDeallocNames.insert(Name);
    DeallocArgIndexMap[Name] = ArgIndex;
    if (IsWrapper)
      WrapperDeallocNames.insert(Name);
  };
  auto AddExtraDeallocName = [&](llvm::StringRef Name) {
    if (Name.empty())
      return;
    KnownDeallocNames.insert(Name);
    DeallocArgIndexMap[Name] = 0;
    ExtraDeallocNames.insert(Name);
  };

  for (llvm::StringRef N : {"malloc", "calloc", "realloc", "aligned_alloc",
                            "posix_memalign", "mmap", "mmap64"})
    AddAllocName(N, /*IsWrapper=*/false);
  for (llvm::StringRef N : {"_Znwm", "_Znam", "_Znwj", "_Znaj"})
    AddAllocName(N, /*IsWrapper=*/false);

  for (llvm::StringRef N : {"free", "munmap", "munmap64", "realloc"})
    AddDeallocName(N, /*IsWrapper=*/false);
  for (llvm::StringRef N : {"_ZdlPv", "_ZdaPv", "_Zdl", "_Zda"})
    AddDeallocName(N, /*IsWrapper=*/false);
  // Extra project-specific dealloc wrappers (non-standard library names).
  AddExtraDeallocName("mosquitto__free");

  if (Rule10WrapperCSV.empty())
    return;

  auto BufferOrErr = llvm::MemoryBuffer::getFile(Rule10WrapperCSV);
  if (!BufferOrErr) {
    llvm::errs() << "[DPPRule10] failed to read wrapper csv '" << Rule10WrapperCSV
                 << "': " << BufferOrErr.getError().message() << "\n";
    return;
  }

  std::unique_ptr<llvm::MemoryBuffer> Buffer = std::move(*BufferOrErr);
  for (llvm::line_iterator It(*Buffer, /*SkipBlanks=*/true); !It.is_at_end(); ++It) {
    llvm::StringRef Line = It->trim();
    if (Line.empty() || Line.startswith("#"))
      continue;

    llvm::SmallVector<llvm::StringRef, 8> Columns;
    Line.split(Columns, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
    if (Columns.size() < 3)
      continue;

    llvm::StringRef KindCol = stripQuotes(Columns[1]);
    llvm::StringRef NameCol = stripQuotes(Columns[2]);
    llvm::StringRef ArgkCol = Columns.size() > 3 ? stripQuotes(Columns[3]) : llvm::StringRef();

    if (KindCol.equals_lower("kind") || KindCol.equals_lower("type") ||
        NameCol.equals_lower("name") || NameCol.equals_lower("function_name"))
      continue; // likely header

    if (NameCol.empty() || KindCol.empty())
      continue;

    bool IsAllocKind = KindCol.equals_lower("alloc");
    bool IsFreeKind = KindCol.equals_lower("free") ||
              KindCol.equals_lower("dealloc") ||
              KindCol.equals_lower("dispose");
    if (!IsAllocKind && !IsFreeKind)
      continue;

    WrapperFunctionInfo Info;
    Info.Kind = KindCol.str();
    Info.Name = NameCol.str();

    auto ParseUnsignedColumn = [](llvm::StringRef S) -> unsigned {
      unsigned Value = 0;
      if (!S.empty() && !S.getAsInteger(/*Radix=*/10, Value))
        return Value;
      return 0;
    };

    if (!ArgkCol.empty())
      Info.ArgK = ParseUnsignedColumn(ArgkCol);

    if (Info.ArgK == 0) {
      if (IsAllocKind)
        AddAllocName(NameCol, /*IsWrapper=*/true);
      else if (IsFreeKind)
        AddDeallocName(NameCol, /*IsWrapper=*/true, /*ArgIndex=*/0);
    } else if (IsFreeKind) {
      // 中文注释：支持在 wrapper CSV 中显式给出释放参数位置（ArgK 为 1-based）。
      AddDeallocName(NameCol, /*IsWrapper=*/true, Info.ArgK - 1);
    }

    WrapperFunctionInfos[Info.Name] = std::move(Info);
  }
}

void llvm::DPP::initializeAllocWrapperRegistry() {
    if (AllocRegistryOnce)
    return;
  AllocRegistryOnce = true;
  buildAllocWrapperRegistry();
}

static bool isAllocKind(llvm::StringRef Kind) {
  return Kind.equals_lower("alloc");
}

static bool isFreeKind(llvm::StringRef Kind) {
  return Kind.equals_lower("free") ||
         Kind.equals_lower("dealloc") ||
         Kind.equals_lower("dispose");
}

static llvm::StringRef getCalledName(const llvm::CallBase *CB) {
  if (!CB)
    return "";
  if (const llvm::Function *F = CB->getCalledFunction())
    return F->getName();
  const llvm::Value *CV = CB->getCalledOperand();
  if (!CV)
    return "";
  CV = CV->stripPointerCasts();
  if (const llvm::Function *F2 = llvm::dyn_cast<llvm::Function>(CV))
    return F2->getName();
  return "";
}

static const WrapperFunctionInfo *findWrapperInfo(llvm::StringRef Name) {
  if (Name.empty())
    return nullptr;
  initializeAllocWrapperRegistry();
  auto It = WrapperFunctionInfos.find(Name);
  if (It == WrapperFunctionInfos.end())
    return nullptr;
  return &It->second;
}

bool llvm::DPP::isWrapperFunctionName(StringRef Name) {
  return findWrapperInfo(Name) != nullptr;
}

bool llvm::DPP::isWrapperAllocLikeName(StringRef Name) {
  if (const WrapperFunctionInfo *Info = findWrapperInfo(Name)) {
    if (Info->ArgK > 0)
      return true;
    return isAllocKind(Info->Kind);
  }
  return false;
}

bool llvm::DPP::isWrapperDeallocLikeName(StringRef Name) {
  if (const WrapperFunctionInfo *Info = findWrapperInfo(Name)) {
    if (Info->ArgK > 0)
      return true;
    return isFreeKind(Info->Kind);
  }
  return false;
}

WrapperCallKind llvm::DPP::classifyWrapperCall(const CallBase *CB) {
  if (!CB)
    return WrapperCallKind::Unknown;
  llvm::StringRef Name = getCalledName(CB);
  const WrapperFunctionInfo *Info = findWrapperInfo(Name);
  if (!Info)
    return WrapperCallKind::Unknown;

  if (Info->ArgK == 0) {
    if (isAllocKind(Info->Kind))
      return WrapperCallKind::Alloc;
    if (isFreeKind(Info->Kind))
      return WrapperCallKind::Dealloc;
    return WrapperCallKind::Unknown;
  }

  unsigned ArgIndex = Info->ArgK - 1;
  if (ArgIndex >= CB->arg_size())
    return WrapperCallKind::Unknown;

  const llvm::Value *Arg = CB->getArgOperand(ArgIndex);
  if (!Arg)
    return WrapperCallKind::Unknown;

  Arg = Arg->stripPointerCasts();
  if (const auto *C = llvm::dyn_cast<llvm::Constant>(Arg)) {
    if (C->isZeroValue())
      return WrapperCallKind::Dealloc;
    return WrapperCallKind::Alloc;
  }

  return WrapperCallKind::Alloc;
}

bool llvm::DPP::isWrapperAllocCall(const CallBase *CB) {
  return classifyWrapperCall(CB) == WrapperCallKind::Alloc;
}

bool llvm::DPP::isWrapperDeallocCall(const CallBase *CB) {
  return classifyWrapperCall(CB) == WrapperCallKind::Dealloc;
}

bool DPP::isDeallocFunc(StringRef N)  {//我现在没有建立malloc和free的对应关系，因为我假设指针分析不会混淆指针类型，所以一个指针不会出现多余类型的free包装函数
  initializeAllocWrapperRegistry();
  if (N.empty())
    return false;

  if (KnownDeallocNames.contains(N))
    return true;

  if (N.startswith("_ZdlPv") || N.startswith("_ZdaPv") ||
      N.startswith("_Zdl") || N.startswith("_Zda"))
    return true;

  return false;
}

bool llvm::DPP::isKnownAllocFunction(StringRef Name) {
  if (Name.empty()) return false;
  initializeAllocWrapperRegistry();
  return KnownAllocNames.contains(Name) || matchesBuiltinNewPrefix(Name);
}

bool llvm::DPP::isKnownDeallocFunction(StringRef Name) {
  if (Name.empty()) return false;
  initializeAllocWrapperRegistry();
  return KnownDeallocNames.contains(Name);
}

unsigned llvm::DPP::getDeallocArgIndex(StringRef Name) {
  // 中文注释：默认释放参数为首参数；若注册表中有配置，则返回配置值。
  if (Name.empty())
    return 0;
  initializeAllocWrapperRegistry();
  auto It = DeallocArgIndexMap.find(Name);
  if (It == DeallocArgIndexMap.end())
    return 0;
  return It->second;
}

bool llvm::DPP::isExtraDeallocFunction(StringRef Name) {
  if (Name.empty())
    return false;
  initializeAllocWrapperRegistry();
  return ExtraDeallocNames.contains(Name);
}

bool llvm::DPP::isKnownAllocFunction(const Function *F) {
    initializeAllocWrapperRegistry();
  return F  && isKnownAllocFunction(F->getName());//&& !F->isDeclaration()这个不会考虑malloc
}

const llvm::StringSet<> &DPP::getKnownAllocNames() {
  //initializeAllocNameCache();
  return KnownAllocNames;
}
