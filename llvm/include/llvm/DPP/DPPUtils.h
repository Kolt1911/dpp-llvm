//
// Created by salman on 7/18/21.
//

#ifndef DPP_LLVM_DPPUTILS_H
#define DPP_LLVM_DPPUTILS_H

#include <string>

#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/SmallVector.h"




namespace SVF {
    class SVFG;
    class VFGNode;
    class PAG;
    class PAGNode;
} // namespace SVF

namespace llvm {
class CallBase;

namespace DPP {

enum DpiType {
    DpiNone,
    DpiFull,
    DpiDpp
};

using ValSet = DenseSet<const Value *>;
using ValUserMap = DenseMap<const Value *, ValSet >;
using DPPMap = DenseMap<const Value *, int32_t>;

//+++++++++++++++ uses SVF functionalities ++++++++++++++++++++++++++
ValSet GetDataPointerInstructions(SVF::SVFG *svfg, bool needTotal);

bool useDpi();
bool isUnionTypePunningSupported(void);
void setDppDpiUnionTypePunning(bool value);

DpiType getDpiType();
std::string getRuleNum();
bool isLogIndividualRule();
int32_t getNumTopKDObjs();
std::string getInputFilename();
std::string getOutputFilename();
int32_t getNumBackwardCmps();
int32_t getNumBackwardCmpPaths();
int32_t getNumNodesInPath();

bool isDataPointer(const Type *const T);

DenseSet<std::string *> getInputLibFunctions();
DenseSet<std::string *> getVulnLibFunctions();
void writeDPPLogsToFile(std::string data);

struct WrapperFunctionInfo {
  std::string File, Kind, Name;
  unsigned ArgK = 0;
  unsigned StartLine = 0, EndLine = 0;
  SmallVector<std::string, 4> CalleeNames;
  SmallVector<unsigned, 4> CallLines;
};

enum class WrapperCallKind {
  Unknown = 0,
  Alloc,
  Dealloc
};


void initializeAllocWrapperRegistry();
bool isKnownAllocFunction(StringRef Name);
bool isKnownDeallocFunction(StringRef Name);
// 中文注释：返回已知释放函数的“释放指针参数”下标，默认返回 0（首参数）。
unsigned getDeallocArgIndex(StringRef Name);
bool isExtraDeallocFunction(StringRef Name);
bool isKnownAllocFunction(const Function *F);
bool matchesBuiltinNewPrefix(StringRef Name);
const StringSet<> &getAllKnownAllocNames();
const StringMap<WrapperFunctionInfo> &getAllocWrapperInfos();
bool isDeallocFunc(StringRef Name);
const llvm::StringSet<> &getKnownAllocNames();
bool isWrapperFunctionName(StringRef Name);
bool isWrapperAllocLikeName(StringRef Name);
bool isWrapperDeallocLikeName(StringRef Name);
WrapperCallKind classifyWrapperCall(const CallBase *CB);
bool isWrapperAllocCall(const CallBase *CB);
bool isWrapperDeallocCall(const CallBase *CB);

//++++++++++++++++ LLVM related ++++++++++++++++++++++
bool isConstantGetElemInst(const Value *V);



} // namespace DPP
} // namespace llvm

#endif //DPP_LLVM_DPPUTILS_H
