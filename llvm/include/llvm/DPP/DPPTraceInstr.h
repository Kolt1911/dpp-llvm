#ifndef LLVM_DPP_TRACEINSTR_H
#define LLVM_DPP_TRACEINSTR_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>

namespace llvm {

class Module;
class BasicBlock;
class Function;
class Instruction;
class CallBase;

/// Insert lightweight logging calls at the beginning of selected basic blocks.
/// Each Function gets a short id (starting at BaseFuncId), and each basic block
/// within that function gets a local id starting at 0. The logger signature is
/// __dpp_trace_log(i32 funcId, i32 bbId). 运行时实现使用内存缓冲并在退出/
/// 崩溃路径批量写文件（定长二进制记录），以降低热路径 I/O 开销。A mapping
/// file can be emitted with function/local id to "func:bb" names. When Blocks is
/// empty but --dpp-trace-targets is provided, matching function:basicblock pairs
/// from that file are instrumented.
unsigned dppInstrumentBasicBlocks(Module &M,
                                  ArrayRef<const BasicBlock *> Blocks,
                                  uint32_t BaseFuncId = 0);

enum class DPPTraceEventKind : uint8_t { Alloc, Use, Free };

struct DPPTraceLifespan {
  uint32_t LifeId = ~0u;
  const Instruction *Alloc = nullptr;
  SmallVector<const Instruction *, 32> Uses;
  SmallVector<const Instruction *, 16> Frees;
};

/// Instrument and emit mappings for a set of risk lifespans (alloc sites).
/// The implementation assigns stable global ids:
/// - funcId: functions sorted by name (definitions only)
/// - bbIndex: basic blocks in IR order within function
/// It emits:
/// - bb_map.csv: funcId,bbIndex,functionName,bbName (only blocks involved)
/// - lifespan.csv: lifeId,eventKind,funcId,bbIndex (deduplicated)
/// and instruments each involved basic block entry to log a binary trace record.
void dppTraceInstrumentLifespans(Module &M, ArrayRef<DPPTraceLifespan> Lifespans);

struct DPPTraceRiskPlan {
  enum class SiteType : uint8_t {
    AnchorFree = 0,
    UseSink = 1,
    FreeSink = 2,
  };

  // 中文注释：调用链步骤（caller/callsite/callee），用于离线重建链路命中。
  struct ObjectChainStep {
    uint32_t ObjectId = 0;
    uint32_t ChainId = 0;
    SiteType Type = SiteType::UseSink;
    uint32_t StepNo = 0;
    const CallBase *CallSite = nullptr;
    const Function *Callee = nullptr;
  };

  // 中文注释：链路终点（anchor_free/use/free），用于离线漏洞证据判定。
  struct ObjectSinkPoint {
    uint32_t ObjectId = 0;
    uint32_t ChainId = 0;
    SiteType Type = SiteType::UseSink;
    const Instruction *Inst = nullptr;
  };

  SmallVector<const BasicBlock *, 256> ConditionalBlocks;
  SmallVector<const BasicBlock *, 256> UnconditionalBlocks;
  // 中文注释：仅用于输出 bb_map（把相关函数内所有 BB 都写入映射）。
  SmallVector<const Function *, 128> MapFunctions;
  // 中文注释：无条件记录的指令点（如 anchor 最上层点，先开门后记录自身）。
  SmallVector<const Instruction *, 128> PointAlwaysLogSites;
  // 中文注释：仅在 flag>0 时记录的指令点（如 use 最上层点）。
  SmallVector<const Instruction *, 128> PointCondLogSites;
  SmallVector<const Instruction *, 64> FlagIncSites;
  // 中文注释：在指定指令点前做 flag--，用于在 sink 处快速结束当前采集窗口。
  SmallVector<const Instruction *, 128> FlagDecSites;
  SmallVector<const BasicBlock *, 64> FlagDecBlocks;
  SmallVector<DPPTraceLifespan, 64> Lifespans;
  SmallVector<ObjectChainStep, 512> ObjectChainSteps;
  SmallVector<ObjectSinkPoint, 256> ObjectSinks;
};

/// Instrument risk basic blocks with a global flag gate. Flag is incremented at
/// FlagIncSites, decremented at FlagDecSites, and also decremented at
/// FlagDecBlocks' return instructions.
/// ConditionalBlocks are logged only when flag > 0; UnconditionalBlocks are
/// always logged. Lifespans are emitted as mapping files.
void dppTraceInstrumentRiskPlan(Module &M, const DPPTraceRiskPlan &Plan);

/// 证据事件类型：仅用于运行时最小证据收集，不在插桩阶段做漏洞判定。
enum class DPPTraceEvidenceKind : uint8_t {
  AnchorFree = 0,
  UseSink = 1,
  FreeSink = 2
};

/// 调用链状态转移步：在某个 callsite 上把 risk 的状态从 Expect 推进到 Next。
struct DPPTraceCSStateStep {
  const Instruction *CallSite = nullptr;
  uint32_t RiskId = 0;
  uint32_t Expect = 0;
  uint32_t Next = 0;
};

/// 证据汇点：当状态命中 Expect 时记录一条事件并把状态清零。
struct DPPTraceEvidenceSink {
  const Instruction *Inst = nullptr;
  uint32_t RiskId = 0;
  uint32_t Expect = 0;
  uint32_t SiteId = 0;
  DPPTraceEvidenceKind Kind = DPPTraceEvidenceKind::UseSink;
};

/// 证据插桩计划：由规则分析阶段构建，再交给插桩阶段执行。
struct DPPTraceEvidencePlan {
  SmallVector<DPPTraceCSStateStep, 256> Steps;
  SmallVector<DPPTraceEvidenceSink, 256> Sinks;
};

/// 根据 EvidencePlan 做轻量化状态机插桩：
/// - callsite: if state[risk]==Expect => state[risk]=Next
/// - sink: if state[risk]==Expect => emit(risk,kind,site,seq), 然后 state=0
void dppTraceInstrumentEvidencePlan(Module &M, const DPPTraceEvidencePlan &Plan);

} // namespace llvm

#endif // LLVM_DPP_TRACEINSTR_H
