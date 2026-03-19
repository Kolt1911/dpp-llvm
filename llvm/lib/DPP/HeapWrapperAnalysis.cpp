#include "llvm/DPP/HeapWrapperAnalysis.h"
#include "llvm/DPP/SVFInitPass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/raw_ostream.h"
#include "Graphs/PAG.h"
#include "Graphs/SVFG.h"
#include "MemoryModel/PointerAnalysis.h"
#include <initializer_list>

using namespace llvm;
using namespace llvm::DPP;
using namespace SVF;

namespace {

static StringRef getCalledName(const CallBase *CB) {
  if (!CB)
    return "";
  if (const Function *F = CB->getCalledFunction())
    return F->getName();
  const Value *CV = CB->getCalledOperand();
  if (!CV)
    return "";
  CV = CV->stripPointerCasts();
  if (const Function *F2 = dyn_cast<Function>(CV))
    return F2->getName();
  return "";
}

static const Function *getDirectCallee(const CallBase *CB) {
  if (!CB)
    return nullptr;
  if (const Function *F = CB->getCalledFunction())
    return F;
  const Value *CV = CB->getCalledOperand();
  if (!CV)
    return nullptr;
  CV = CV->stripPointerCasts();
  return dyn_cast<Function>(CV);
}

static const AllocSemantic *getBaseAllocSemantic(StringRef Name) {
  static bool Inited = false;
static llvm::StringMap<AllocSemantic> Sems;
  static AllocSemantic NewSem;
  if (!Inited) {
    Inited = true;
    auto Add = [&](StringRef N, std::initializer_list<unsigned> SizeArgs) {
      AllocSemantic Sem;
      Sem.Name = N;
      Sem.OutKind = AllocOutKind::Return;
      Sem.OutParamIndex = 0;
      for (unsigned Idx : SizeArgs)
        Sem.SizeArgIndices.push_back(Idx);
      Sems[N] = Sem;
    };
    Add("malloc", {0});
    Add("calloc", {0, 1});
    Add("realloc", {1});
    Add("mmap", {1});
    Add("mmap64", {1});

    NewSem.Name = "<builtin_new>";
    NewSem.OutKind = AllocOutKind::Return;
    NewSem.OutParamIndex = 0;
    NewSem.SizeArgIndices.push_back(0);
    // TODO: add posix_memalign/aligned_alloc semantics.
    // TODO: add Saber CK_ALLOC list entries.
  }
  auto It = Sems.find(Name);
  if (It != Sems.end())
    return &It->second;
  if (DPP::matchesBuiltinNewPrefix(Name))
    return &NewSem;
  return nullptr;
}

static bool isBaseAllocName(StringRef Name) {
  return getBaseAllocSemantic(Name) != nullptr;
}

static bool matchesBuiltinDeletePrefix(StringRef Name) {
  return Name.startswith("_Zdl") || Name.startswith("_Zda");
}

static bool isBaseDeallocName(StringRef Name) {
  if (Name.empty())
    return false;
  if (Name == "free" || Name == "munmap" || Name == "munmap64")
    return true;
  if (matchesBuiltinDeletePrefix(Name))
    return true;
  return false;
}

static const Argument *getSRetArg(const Function *F) {
  if (!F)
    return nullptr;
  for (const Argument &Arg : F->args()) {
    if (Arg.hasStructRetAttr())
      return &Arg;
  }
  return nullptr;
}

static bool mayAlias(const Value *A, const Value *B, SVF::PAG *pag,
                     SVF::PointerAnalysis *pta) {
  if (!A || !B)
    return false;
  if (!A->getType()->isPointerTy() || !B->getType()->isPointerTy())
    return false;
  if (A == B)
    return true;
  const Value *SA = A->stripPointerCasts();
  const Value *SB = B->stripPointerCasts();
  if (SA && SA == SB)
    return true;
  if (!pag || !pta)
    return false;
  if (!pag->hasValueNode(A) || !pag->hasValueNode(B))
    return false;
  const SVF::NodeBS &PtsA = pta->getPts(pag->getValueNode(A));
  const SVF::NodeBS &PtsB = pta->getPts(pag->getValueNode(B));
  for (auto It = PtsA.begin(); It != PtsA.end(); ++It) {
    if (PtsB.test(*It))
      return true;
  }
  return false;
}

static const Value *stripIntCasts(const Value *V) {
  const Value *Cur = V;
  for (;;) {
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

static SizeMapping mapSizeValue(const Value *V, const Function *F, unsigned Depth) {
  SizeMapping M;
  if (!V || !F)
    return M;
  if (Depth > 4) {
    M.MapKind = SizeMapping::Unknown;
    M.Note = "depth_limit";
    return M;
  }
  V = stripIntCasts(V);
  if (const auto *Arg = dyn_cast<Argument>(V)) {
    if (Arg->getParent() == F) {
    M.MapKind = SizeMapping::Param;
      M.ParamIndex = Arg->getArgNo();
      return M;
    }
  }
  if (const auto *CI = dyn_cast<ConstantInt>(V)) {
    M.MapKind = SizeMapping::Const;
    M.ConstValue = CI->getZExtValue();
    return M;
  }
  if (const auto *BO = dyn_cast<BinaryOperator>(V)) {
    SizeMapping L = mapSizeValue(BO->getOperand(0), F, Depth + 1);
    SizeMapping R = mapSizeValue(BO->getOperand(1), F, Depth + 1);
    if (L.MapKind == SizeMapping::Param &&
        R.MapKind == SizeMapping::Const) {
      M.MapKind = SizeMapping::Param;
      M.ParamIndex = L.ParamIndex;
      if (BO->getOpcode() == Instruction::Mul)
        M.Note = "param*const";
      else if (BO->getOpcode() == Instruction::Add)
        M.Note = "param+const";
      return M;
    }
    if (R.MapKind == SizeMapping::Param &&
        L.MapKind == SizeMapping::Const) {
      M.MapKind = SizeMapping::Param;
      M.ParamIndex = R.ParamIndex;
      if (BO->getOpcode() == Instruction::Mul)
        M.Note = "param*const";
      else if (BO->getOpcode() == Instruction::Add)
        M.Note = "param+const";
      return M;
    }
  }
  M.MapKind = SizeMapping::Unknown;
  return M;
}

static bool extractFieldPath(const Value *Ptr, FieldPath &Path,
                             const Value **BaseOut) {
  const Value *Base = nullptr;
  const GEPOperator *GEP = dyn_cast<GEPOperator>(Ptr);
  if (!GEP)
    return false;

  Base = GEP->getPointerOperand();
  if (!Base)
    return false;
  Base = Base->stripPointerCasts();
  if (BaseOut)
    *BaseOut = Base;

  Path.Indices.clear();
  for (auto It = GEP->idx_begin(); It != GEP->idx_end(); ++It) {
    const Value *Idx = *It;
    if (const auto *CI = dyn_cast<ConstantInt>(Idx))
      Path.Indices.push_back(static_cast<int64_t>(CI->getSExtValue()));
    else
      Path.Indices.push_back(-1);
  }
  return true;
}

static const Type *getPrimaryTypeFromPtr(const Value *Ptr) {
  if (!Ptr)
    return nullptr;
  if (!Ptr->getType()->isPointerTy())
    return nullptr;
  const Type *Elem = Ptr->getType()->getPointerElementType();
  return Elem;
}

static bool sameFieldPath(const FieldPath &A, const FieldPath &B) {
  if (A.Root != B.Root)
    return false;
  if (A.RootIndex != B.RootIndex)
    return false;
  if (A.Indices.size() != B.Indices.size())
    return false;
  for (size_t I = 0; I < A.Indices.size(); ++I) {
    if (A.Indices[I] != B.Indices[I])
      return false;
  }
  return true;
}

static bool sameBindingKey(const WrapperBinding &A, const WrapperBinding &B) {
  if (A.Expose != B.Expose)
    return false;
  if (A.ParamIndex != B.ParamIndex)
    return false;
  if (A.Expose == WrapperBinding::ExposeReturnField ||
      A.Expose == WrapperBinding::ExposeParamAlias) {
    if (!sameFieldPath(A.Field, B.Field))
      return false;
  }
  return true;
}

static void addBinding(WrapperSummary &Summary, const WrapperBinding &Binding) {
  for (const auto &Existing : Summary.Bindings) {
    if (sameBindingKey(Existing, Binding))
      return;
  }
  Summary.Bindings.push_back(Binding);
  if (Binding.Expose == WrapperBinding::ExposeReturnField ||
      Binding.Expose == WrapperBinding::ExposeParamAlias) {
    bool Found = false;
    for (const auto &FB : Summary.FieldMap) {
      if (sameFieldPath(FB.Path, Binding.Field)) {
        Found = true;
        break;
      }
    }
    if (!Found) {
      FieldBinding FB;
      FB.Path = Binding.Field;
      FB.Binding = Binding;
      Summary.FieldMap.push_back(FB);
    }
  }
  if (!Summary.PrimaryType && Binding.PrimaryType)
    Summary.PrimaryType = Binding.PrimaryType;
  Summary.IsWrapper = true;
}

static bool functionCallsBaseAllocFree(
    const Function *F, const DenseSet<const Function *> &KnownWrappers,
    DenseMap<const Function *, bool> &Cache,
    SmallPtrSetImpl<const Function *> &Visiting) {
  if (!F || F->isDeclaration())
    return false;
  auto It = Cache.find(F);
  if (It != Cache.end())
    return It->second;
  if (!Visiting.insert(F).second)
    return false;

  bool Found = false;
  for (const Instruction &I : instructions(*F)) {
    const auto *CB = dyn_cast<CallBase>(&I);
    if (!CB)
      continue;
    StringRef Name = getCalledName(CB);
    if (isBaseAllocName(Name) || isBaseDeallocName(Name)) {
      Found = true;
      break;
    }
    const Function *Callee = getDirectCallee(CB);
    if (!Callee)
      continue;
    if (KnownWrappers.count(Callee))
      continue;
    if (functionCallsBaseAllocFree(Callee, KnownWrappers, Cache, Visiting)) {
      Found = true;
      break;
    }
  }
  Visiting.erase(F);
  Cache[F] = Found;
  return Found;
}

static bool isEligibleLayer(const Function *F,
                            const DenseSet<const Function *> &KnownWrappers,
                            DenseMap<const Function *, bool> &Cache) {
  SmallPtrSet<const Function *, 8> Visiting;
  for (const Instruction &I : instructions(*F)) {
    const auto *CB = dyn_cast<CallBase>(&I);
    if (!CB)
      continue;
    StringRef Name = getCalledName(CB);
    if (isBaseAllocName(Name) || isBaseDeallocName(Name))
      continue;
    const Function *Callee = getDirectCallee(CB);
    if (!Callee)
      continue;
    if (KnownWrappers.count(Callee))
      continue;
    if (functionCallsBaseAllocFree(Callee, KnownWrappers, Cache, Visiting))
      return false;
  }
  return true;
}

static const Argument *findAliasArg(const Value *Ptr,
                                    ArrayRef<const Argument *> Args,
                                    SVF::PAG *pag,
                                    SVF::PointerAnalysis *pta) {
  for (const Argument *Arg : Args) {
    if (mayAlias(Ptr, Arg, pag, pta))
      return Arg;
  }
  return nullptr;
}

static bool returnAliases(const Value *V, ArrayRef<const Value *> Returns,
                          SVF::PAG *pag, SVF::PointerAnalysis *pta) {
  for (const Value *RV : Returns) {
    if (mayAlias(V, RV, pag, pta))
      return true;
  }
  return false;
}

static void analyzeAllocSite(
    const AllocSite &Site, const Function *F,
    ArrayRef<const Value *> Returns, ArrayRef<const StoreInst *> Stores,
    ArrayRef<const Argument *> PtrArgs, const Argument *SRetArg,
    SVF::PAG *pag, SVF::PointerAnalysis *pta, WrapperSummary &Summary,
    const llvm::SmallVector<SizeMapping, 2> *OverrideSizes) {
  if (!F || !Site.OutPtr)
    return;

  llvm::SmallVector<SizeMapping, 2> SizeMaps;
  if (OverrideSizes) {
    SizeMaps = *OverrideSizes;
  } else {
    for (const Value *SizeV : Site.SizeArgs)
      SizeMaps.push_back(mapSizeValue(SizeV, F, 0));
  }

  if (returnAliases(Site.OutPtr, Returns, pag, pta)) {
    WrapperBinding B;
    B.Expose = WrapperBinding::ExposeReturn;
    B.ParamIndex = 0;
    B.SizeMaps = SizeMaps;
    B.AllocSiteIndex = Site.AllocSiteIndex;
    B.PrimaryType = getPrimaryTypeFromPtr(Site.OutPtr);
    addBinding(Summary, B);
  }

  for (const StoreInst *SI : Stores) {
    const Value *Stored = SI->getValueOperand();
    if (!Stored || !Stored->getType()->isPointerTy())
      continue;
    if (!mayAlias(Stored, Site.OutPtr, pag, pta))
      continue;
    const Value *Dst = SI->getPointerOperand();
    const Argument *OutArg = findAliasArg(Dst, PtrArgs, pag, pta);
    if (OutArg) {
      WrapperBinding B;
      B.Expose = WrapperBinding::ExposeOutParam;
      B.ParamIndex = OutArg->getArgNo();
      B.SizeMaps = SizeMaps;
      B.AllocSiteIndex = Site.AllocSiteIndex;
      B.PrimaryType = getPrimaryTypeFromPtr(Site.OutPtr);
      addBinding(Summary, B);
    }

    FieldPath Path;
    const Value *Base = nullptr;
    if (!extractFieldPath(Dst, Path, &Base))
      continue;

    if (Base && returnAliases(Base, Returns, pag, pta)) {
      Path.Root = FieldPath::Return;
      Path.RootIndex = 0;
      WrapperBinding B;
      B.Expose = WrapperBinding::ExposeReturnField;
      B.Field = Path;
      B.SizeMaps = SizeMaps;
      B.AllocSiteIndex = Site.AllocSiteIndex;
      B.PrimaryType = getPrimaryTypeFromPtr(Site.OutPtr);
      addBinding(Summary, B);
      continue;
    }

    if (SRetArg && Base && mayAlias(Base, SRetArg, pag, pta)) {
      Path.Root = FieldPath::SRet;
      Path.RootIndex = SRetArg->getArgNo();
      WrapperBinding B;
      B.Expose = WrapperBinding::ExposeReturnField;
      B.Field = Path;
      B.SizeMaps = SizeMaps;
      B.AllocSiteIndex = Site.AllocSiteIndex;
      B.PrimaryType = getPrimaryTypeFromPtr(Site.OutPtr);
      addBinding(Summary, B);
      continue;
    }

    const Argument *ArgBase = findAliasArg(Base, PtrArgs, pag, pta);
    if (ArgBase) {
      Path.Root = FieldPath::OutParam;
      Path.RootIndex = ArgBase->getArgNo();
      WrapperBinding B;
      B.Expose = WrapperBinding::ExposeParamAlias;
      B.Field = Path;
      B.ParamIndex = ArgBase->getArgNo();
      B.SizeMaps = SizeMaps;
      B.AllocSiteIndex = Site.AllocSiteIndex;
      B.PrimaryType = getPrimaryTypeFromPtr(Site.OutPtr);
      addBinding(Summary, B);
      continue;
    }
  }
}

static AllocSite buildAllocSiteFromCall(const CallBase *CB,
                                        const AllocSemantic *Sem) {
  AllocSite Site;
  Site.Call = CB;
  Site.Sem = Sem;
  Site.OutPtr = CB;
  if (Sem) {
    for (unsigned Idx : Sem->SizeArgIndices) {
      if (Idx < CB->arg_size())
        Site.SizeArgs.push_back(CB->getArgOperand(Idx));
    }
  }
  Site.AllocType = getPrimaryTypeFromPtr(CB);
  return Site;
}

static bool isCandidateFunction(const Function *F,
                                const DenseSet<const Function *> &KnownWrappers) {
  for (const Instruction &I : instructions(*F)) {
    const auto *CB = dyn_cast<CallBase>(&I);
    if (!CB)
      continue;
    StringRef Name = getCalledName(CB);
    if (isBaseAllocName(Name))
      return true;
    const Function *Callee = getDirectCallee(CB);
    if (Callee && KnownWrappers.count(Callee))
      return true;
  }
  return false;
}

static bool mayAliasCallResultToReturn(const CallBase *CB,
                                       ArrayRef<const Value *> Returns,
                                       SVF::PAG *pag,
                                       SVF::PointerAnalysis *pta) {
  if (!CB || !CB->getType()->isPointerTy())
    return false;
  return returnAliases(CB, Returns, pag, pta);
}

static llvm::SmallVector<SizeMapping, 2>
mapWrapperSizesToCaller(const WrapperBinding &Binding, const CallBase *CB,
                        const Function *Caller) {
  llvm::SmallVector<SizeMapping, 2> Out;
  if (!CB || !Caller)
    return Out;
  for (const SizeMapping &M : Binding.SizeMaps) {
    if (M.MapKind == SizeMapping::Param) {
      if (M.ParamIndex < CB->arg_size()) {
        const Value *Arg = CB->getArgOperand(M.ParamIndex);
        Out.push_back(mapSizeValue(Arg, Caller, 0));
      } else {
        Out.push_back(M);
      }
    } else {
      Out.push_back(M);
    }
  }
  return Out;
}

static void analyzeFunction(const Function *F,
                            const DenseSet<const Function *> &KnownWrappers,
                            const DenseMap<const Function *, WrapperSummary> &KnownSummaries,
                            SVF::PAG *pag, SVF::PointerAnalysis *pta,
                            WrapperSummary &Summary) {
  Summary.Wrapper = F;
  Summary.IsWrapper = false;

  llvm::SmallVector<const Value *, 8> ReturnValues;
  llvm::SmallVector<const StoreInst *, 16> Stores;
  llvm::SmallVector<const Argument *, 8> PtrArgs;
  const Argument *SRetArg = getSRetArg(F);
  DenseMap<const CallBase *, unsigned> WrapperCallSites;

  for (const Argument &Arg : F->args()) {
    if (Arg.getType()->isPointerTy())
      PtrArgs.push_back(&Arg);
  }

  for (const Instruction &I : instructions(*F)) {
    if (const auto *RI = dyn_cast<ReturnInst>(&I)) {
      if (const Value *RV = RI->getReturnValue()) {
        if (RV->getType()->isPointerTy())
          ReturnValues.push_back(RV);
      }
    }
    if (const auto *SI = dyn_cast<StoreInst>(&I))
      Stores.push_back(SI);
  }

  for (const Instruction &I : instructions(*F)) {
    const auto *CB = dyn_cast<CallBase>(&I);
    if (!CB)
      continue;

    StringRef Name = getCalledName(CB);
    if (const AllocSemantic *Sem = getBaseAllocSemantic(Name)) {
      if (!CB->getType()->isPointerTy())
        continue;
      AllocSite Site = buildAllocSiteFromCall(CB, Sem);
      Site.AllocSiteIndex = Summary.AllocSites.size();
      Summary.AllocSites.push_back(Site);
      analyzeAllocSite(Summary.AllocSites.back(), F, ReturnValues, Stores, PtrArgs,
                       SRetArg, pag, pta, Summary, nullptr);
      continue;
    }

    const Function *Callee = getDirectCallee(CB);
    if (!Callee || !KnownWrappers.count(Callee))
      continue;

    auto It = KnownSummaries.find(Callee);
    if (It == KnownSummaries.end())
      continue;

    const WrapperSummary &WS = It->second;
    for (const WrapperBinding &WB : WS.Bindings) {
      llvm::SmallVector<SizeMapping, 2> SizeMaps = mapWrapperSizesToCaller(WB, CB, F);
      auto getWrapperSiteIndex = [&]() -> unsigned {
        auto Sit = WrapperCallSites.find(CB);
        if (Sit != WrapperCallSites.end())
          return Sit->second;
        AllocSite Site;
        Site.Call = CB;
        Site.Sem = nullptr;
        if (CB->getType()->isPointerTy())
          Site.OutPtr = CB;
        Site.AllocType = getPrimaryTypeFromPtr(CB);
        Site.AllocSiteIndex = Summary.AllocSites.size();
        Summary.AllocSites.push_back(Site);
        WrapperCallSites[CB] = Site.AllocSiteIndex;
        return Site.AllocSiteIndex;
      };

      if (WB.Expose == WrapperBinding::ExposeReturn &&
          CB->getType()->isPointerTy()) {
        AllocSite Site;
        Site.Call = CB;
        Site.Sem = nullptr;
        Site.OutPtr = CB;
        Site.AllocType = getPrimaryTypeFromPtr(CB);
        Site.AllocSiteIndex = Summary.AllocSites.size();
        Summary.AllocSites.push_back(Site);
        analyzeAllocSite(Summary.AllocSites.back(), F, ReturnValues, Stores,
                         PtrArgs, SRetArg, pag, pta, Summary, &SizeMaps);
        continue;
      }

      if (WB.Expose == WrapperBinding::ExposeOutParam ||
          WB.Expose == WrapperBinding::ExposeParamAlias) {
        WrapperBinding B = WB;
        B.SizeMaps = SizeMaps;
        B.AllocSiteIndex = getWrapperSiteIndex();
        if (WB.ParamIndex < CB->arg_size()) {
          const Value *Arg = CB->getArgOperand(WB.ParamIndex);
          const Argument *ArgBase = findAliasArg(Arg, PtrArgs, pag, pta);
          if (ArgBase) {
            B.Expose = WrapperBinding::ExposeParamAlias;
            B.ParamIndex = ArgBase->getArgNo();
            addBinding(Summary, B);
          }
        }
        continue;
      }

      if (WB.Expose == WrapperBinding::ExposeReturnField) {
        if (mayAliasCallResultToReturn(CB, ReturnValues, pag, pta)) {
          WrapperBinding B = WB;
          B.SizeMaps = SizeMaps;
          B.AllocSiteIndex = getWrapperSiteIndex();
          B.Field.Root = FieldPath::Return;
          B.Field.RootIndex = 0;
          addBinding(Summary, B);
        }
        if (SRetArg && mayAlias(CB, SRetArg, pag, pta)) {
          WrapperBinding B = WB;
          B.SizeMaps = SizeMaps;
          B.AllocSiteIndex = getWrapperSiteIndex();
          B.Field.Root = FieldPath::SRet;
          B.Field.RootIndex = SRetArg->getArgNo();
          addBinding(Summary, B);
        }
      }
    }
  }
}

} // namespace

AnalysisKey HeapWrapperAnalysis::Key;
const char HeapWrapperAnalysis::RuleName[] = "HeapWrapperAnalysis";

HeapWrapperAnalysisResult HeapWrapperAnalysis::run(Module &M,
                                                   AnalysisManager<Module> &AM) {
  HeapWrapperAnalysisResult Result;

  auto &SVFRes = AM.getResult<SVFInitPass>(M);
  SVF::SVFG *svfg = SVFRes.SVFParams.svfg;
  SVF::PAG *pag = SVFRes.SVFParams.pag;
  SVF::PointerAnalysis *pta = svfg ? svfg->getPTA() : nullptr;

  DenseSet<const Function *> KnownWrappers;
  DenseSet<const Function *> NonWrappers;
  DenseMap<const Function *, bool> CallsBaseCache;

  bool Progress = true;
  while (Progress) {
    Progress = false;
    CallsBaseCache.clear();
    for (Function &F : M) {
      if (F.isDeclaration())
        continue;
      if (KnownWrappers.count(&F) || NonWrappers.count(&F))
        continue;
      if (!isCandidateFunction(&F, KnownWrappers))
        continue;
      if (!isEligibleLayer(&F, KnownWrappers, CallsBaseCache))
        continue;

      WrapperSummary Summary;
      analyzeFunction(&F, KnownWrappers, Result.Summaries, pag, pta, Summary);
      if (Summary.IsWrapper) {
        Result.Summaries[&F] = std::move(Summary);
        KnownWrappers.insert(&F);
        Progress = true;
      } else {
        NonWrappers.insert(&F);
      }
    }
  }

  return Result;
}

const WrapperSummary *HeapWrapperAnalysisResult::getSummary(const Function *F) const {
  auto It = Summaries.find(F);
  if (It == Summaries.end())
    return nullptr;
  return &It->second;
}

bool HeapWrapperAnalysisResult::isWrapper(const Function *F) const {
  return getSummary(F) != nullptr;
}

raw_ostream &HeapWrapperAnalysisResult::print(raw_ostream &OS) const {
  OS << "HeapWrapperAnalysis: wrappers=" << Summaries.size() << "\n";
  return OS;
}
