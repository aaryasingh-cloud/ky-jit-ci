// JX-IR Tier-2 — the compile entry (Tier-1 emitter reuse, no second codegen)
//
// Tier-2 does not lower anything. It decides WHICH verified code runs, asks the
// Tier-1 baseline emitter (read-only) to produce it, and reports both the plan
// and the emitter's own statistics. That is the whole point of "emitter reuse":
// there is exactly one native code generator for the Tier-1 body, so a Tier-2
// program cannot drift from the code Tier-1 already passes differential
// testing on.
//
// The emitter-side hook that consumes a `CallPin`/`ShapePin` (emit the direct
// call / direct offset behind the pin's recipe) is deliberately NOT implemented
// here. It belongs in `backend::baseline`, which this round does not own; until
// it lands, a pin licenses a measurement and a report line, and the program
// still runs the unchanged Tier-1 body. Documented next step: see
// /tmp/opencode/writer-tier2/STATUS.md.

use crate::backend::baseline::{BaselineStats, CompiledUnit};
use crate::backend::tier2::plan::Tier2Plan;
use crate::vm::bytecode::BytecodeModule;

/// What the Tier-2 compile step decided.
pub enum EmitOutcome {
    /// The plan admitted at least one function and the Tier-1 emitter produced
    /// a unit for the whole module (every function, exactly as Tier-1 does).
    Admitted {
        unit: CompiledUnit,
        baseline: BaselineStats,
    },
    /// Nothing to admit, or the emitter refused. Reasons are machine-readable.
    Declined(Vec<String>),
}

/// Compile through the Tier-1 emitter for an admitted plan.
///
/// Errors are REFUSALS, never guest failures: an unverifiable module or an
/// unsupported `Value` layout declines to the JX-VM exactly as Tier-1 does.
pub fn compile(module: &BytecodeModule, plan: &Tier2Plan) -> Result<EmitOutcome, String> {
    if !plan.is_admitted() {
        return Ok(EmitOutcome::Declined(vec![
            "no function admitted".to_string(),
        ]));
    }
    // The reused emitter: verify + lower + install, unchanged.
    let unit = CompiledUnit::compile(module)?;
    let baseline = unit.stats();
    Ok(EmitOutcome::Admitted {
        unit,
        baseline,
    })
}

/// The machine-code footprint the plan actually justified: the sum of the
/// admitted functions' installed code, read back from the (reused) unit.
pub fn admitted_code_bytes(unit: &CompiledUnit, plan: &Tier2Plan) -> usize {
    plan.admitted
        .iter()
        .map(|fid| unit.code_len(*fid as usize))
        .sum()
}

/// Whether the reused emitter actually installed a body for `fid` (a function
/// the emitter refused stays on the VM-call path inside the same unit).
pub fn installed(unit: &CompiledUnit, fid: u32) -> bool {
    unit.entry_of(fid as usize).is_some()
}