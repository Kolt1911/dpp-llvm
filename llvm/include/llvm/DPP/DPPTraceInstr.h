#ifndef LLVM_DPP_TRACEINSTR_H
#define LLVM_DPP_TRACEINSTR_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>

namespace llvm {

class Module;
class BasicBlock;
class Instruction;

/// Insert lightweight logging calls at the beginning of selected basic blocks.
/// Each Function gets a short id (starting at BaseFuncId), and each basic block
/// within that function gets a local id starting at 0. The logger signature is
/// __dpp_trace_log(i32 funcId, i32 bbId) and writes "DPP_TRACE func bb" lines
/// to the output file. A mapping file can be emitted with function/local id to
/// "func:bb" names. When Blocks is empty but --dpp-trace-targets is provided,
/// matching function:basicblock pairs from that file are instrumented.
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
/// and instruments each involved basic block entry to log "DPP_TRACE funcId bbIndex".
void dppTraceInstrumentLifespans(Module &M, ArrayRef<DPPTraceLifespan> Lifespans);

struct DPPTraceRiskPlan {
  SmallVector<const BasicBlock *, 256> ConditionalBlocks;
  SmallVector<const BasicBlock *, 256> UnconditionalBlocks;
  SmallVector<const Instruction *, 64> FlagIncSites;
  SmallVector<const BasicBlock *, 64> FlagDecBlocks;
  SmallVector<DPPTraceLifespan, 64> Lifespans;
};

/// Instrument risk basic blocks with a global flag gate. Flag is incremented at
/// FlagIncSites and decremented at FlagDecBlocks' return instructions.
/// ConditionalBlocks are logged only when flag > 0; UnconditionalBlocks are
/// always logged. Lifespans are emitted as mapping files.
void dppTraceInstrumentRiskPlan(Module &M, const DPPTraceRiskPlan &Plan);

} // namespace llvm

#endif // LLVM_DPP_TRACEINSTR_H
