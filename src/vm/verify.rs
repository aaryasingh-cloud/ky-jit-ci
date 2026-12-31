// JX-VM Structural Verifier — Phase 1.2 (AGENTS.md §9 Agent 3)
//
// Contract: spec/bytecode-semantics.md §2. Runs BEFORE any execution; the
// interpreter only accepts verified modules. Checks:
//   1. well-formed CFG (all branch targets are block starts; no fallthrough
//      into nowhere; every block non-empty and terminated);
//   2. register usage (defs dominate uses; no use of an undefined register;
//      all register/constant/function operands in bounds);
//   3. stack balance (handler ranges are properly nested — the handler stack
//      depth is consistent at every join point; `Catch` only at handler entry);
//   4. exception-handler metadata well-formed (valid PCs, handler block starts
//      with `Catch`, catch register in bounds);
//   5. call/allocation/safepoint markers present exactly where required;
//   6. versioned encoding accepted.
//
// This is the STRUCTURAL verifier only. Semantic verification (proofs, facts,
// witness checking) is the Phase 4 `verify/` tree; handler *coverage* of
// throwing regions is semantic and lands there too (see `Opcode::may_throw`).
//
// Determinism: pure function of the module; errors collected in a stable
// (block, offset) order.

use std::fmt;

use crate::vm::bytecode::{
    BytecodeFunction, BytecodeModule, Constant, MarkerKind, Pc, BYTECODE_VERSION,
};
use crate::vm::opcodes::{Instr, Opcode};

/// Largest instruction count whose marker index is built.
///
/// The index is three `u8` counters per instruction, so this caps it at 12 MiB.
/// A function past this size keeps the original linear scan: the verifier stays
/// correct (the scan answers the same counts by construction) and a pathological
/// input cannot make verification allocate without bound.
const MAX_INDEXED_INSTRS: u64 = 4_000_000;

/// Test-only switch that forces the unindexed marker scan, so the equivalence
/// of the two paths is checked rather than assumed (`mod tests` below).
///
/// Thread-local, not global: `cargo test` runs tests in parallel and flipping a
/// process-wide flag under another test's feet would make both meaningless.
#[cfg(test)]
std::thread_local! {
    static FORCE_LINEAR_MARKER_SCAN: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

#[cfg(test)]
fn force_linear_marker_scan(on: bool) -> bool {
    FORCE_LINEAR_MARKER_SCAN.with(|c| c.replace(on))
}

#[cfg(test)]
fn marker_scan_is_forced_linear() -> bool {
    FORCE_LINEAR_MARKER_SCAN.with(|c| c.get())
}

/// How many markers of a given kind sit at a given PC, answered in O(1).
///
/// Rule 5 of the verifier ("a marker is present exactly once per kind at every
/// PC whose opcode requires it") derives one `(pc, kinds)` entry per
/// instruction, then asked the marker table how many markers it held at that
/// PC. Answering each question with `f.markers.iter().filter(..).count()` is
/// O(instrs × markers) — quadratic for any single large block, and a script's
/// top level is one block. This index makes the whole cross-check
/// O(instrs + markers).
///
/// Scope, and why it is safe: only the three opcode-derived kinds
/// (`Alloc`/`Call`/`Safepoint`) are indexed, because those are the only kinds
/// the `required` table is built from. Anything else — another kind, a PC that
/// is not an instruction of this function, or an index that was not built at
/// all — falls through to the identical linear scan, so the count, the error
/// text and the error order cannot differ from the unindexed verifier. Counts
/// saturate at `u8::MAX`, which is exact for every question asked (`== 0` and
/// `> 1`).
struct MarkerIndex<'a> {
    func: &'a BytecodeFunction,
    /// Flat index at which each block's first instruction sits.
    bases: Vec<u32>,
    /// `counts[3 * flat + slot]`, `slot` = 0/1/2 for Alloc/Call/Safepoint.
    counts: Vec<u8>,
}

impl<'a> MarkerIndex<'a> {
    /// Build the index, or `None` when this function should keep the scan.
    ///
    /// Markers whose PC is not a real instruction are skipped: no `required`
    /// entry can name such a PC (the `required` table is built from the live
    /// instruction stream), so skipping them cannot change any count that is
    /// ever asked — and those markers are rejected by their own check above.
    fn build(f: &'a BytecodeFunction) -> Option<MarkerIndex<'a>> {
        #[cfg(test)]
        if marker_scan_is_forced_linear() {
            return None;
        }
        let mut bases: Vec<u32> = Vec::with_capacity(f.blocks.len());
        let mut total: u64 = 0;
        for b in &f.blocks {
            bases.push(total as u32);
            total += b.instrs.len() as u64;
            if total > MAX_INDEXED_INSTRS {
                return None;
            }
        }
        let mut counts = vec![0u8; (total as usize) * 3];
        for m in &f.markers {
            let Some(slot) = marker_kind_slot(m.kind) else { continue };
            let Some(&base) = bases.get(m.pc.block as usize) else { continue };
            if (m.pc.offset as usize) >= f.blocks[m.pc.block as usize].instrs.len() {
                continue;
            }
            let at = (base as usize + m.pc.offset as usize) * 3 + slot;
            if let Some(c) = counts.get_mut(at) {
                *c = c.saturating_add(1);
            }
        }
        Some(MarkerIndex { func: f, bases, counts })
    }

    /// `f.markers.iter().filter(|m| m.pc == pc && m.kind == kind).count()`.
    fn count(&self, pc: Pc, kind: MarkerKind) -> usize {
        if let Some(slot) = marker_kind_slot(kind) {
            if let Some(&base) = self.bases.get(pc.block as usize) {
                if (pc.offset as usize) < self.func.blocks[pc.block as usize].instrs.len() {
                    let at = (base as usize + pc.offset as usize) * 3 + slot;
                    if let Some(&c) = self.counts.get(at) {
                        return c as usize;
                    }
                }
            }
        }
        // Fail closed: keep the exact scan for every case the index does not
        // represent.
        self.func.markers.iter().filter(|m| m.pc == pc && m.kind == kind).count()
    }
}

/// The index slot for `kind`, or `None` for a kind the index does not carry
/// (fail closed — the caller scans).
fn marker_kind_slot(kind: MarkerKind) -> Option<usize> {
    match kind {
        MarkerKind::Alloc => Some(0),
        MarkerKind::Call => Some(1),
        MarkerKind::Safepoint => Some(2),
        MarkerKind::CatchHandler | MarkerKind::FinallyResume { .. } => None,
    }
}

/// One structural verification failure, tagged with where it was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyError {
    pub context: String,
    pub message: String,
}

impl VerifyError {
    fn new(context: impl Into<String>, message: impl Into<String>) -> Self {
        VerifyError { context: context.into(), message: message.into() }
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.context, self.message)
    }
}

impl std::error::Error for VerifyError {}

/// Verify a whole module: version, entry point, and every function.
pub fn verify_module(m: &BytecodeModule) -> Result<(), Vec<VerifyError>> {
    let mut errors = Vec::new();
    if m.version != BYTECODE_VERSION {
        errors.push(VerifyError::new(
            "module",
            format!("bytecode version mismatch: got {}, expected {}", m.version, BYTECODE_VERSION),
        ));
    }
    if m.functions.is_empty() {
        errors.push(VerifyError::new("module", "module has no functions"));
        return Err(errors);
    }
    if m.entry as usize >= m.functions.len() {
        errors.push(VerifyError::new(
            "module",
            format!("entry function index {} out of bounds ({} functions)", m.entry, m.functions.len()),
        ));
    }
    for (i, f) in m.functions.iter().enumerate() {
        if let Err(mut es) = verify_function(f, m) {
            errors.append(&mut es);
        }
        let _ = i;
    }
    if errors.is_empty() { Ok(()) } else { Err(errors) }
}

/// Verify one function against its module (function-index operands are
/// checked against `module.functions`).
pub fn verify_function(f: &BytecodeFunction, module: &BytecodeModule) -> Result<(), Vec<VerifyError>> {
    let ctx = format!("function `{}`", f.name);
    let mut errors: Vec<VerifyError> = Vec::new();
    let nblocks = f.blocks.len() as u32;

    if f.blocks.is_empty() {
        errors.push(VerifyError::new(&ctx, "function has no basic blocks"));
        return Err(errors);
    }
    if f.param_count > f.register_count {
        errors.push(VerifyError::new(
            &ctx,
            format!("param_count {} exceeds register_count {}", f.param_count, f.register_count),
        ));
    }

    // Mapped-arguments metadata is carried by the existing function-name
    // metadata channel; malformed entries must never reach MakeArguments.
    if crate::vm::helpers::has_mapped_arguments_metadata(&f.name) {
        let valid = crate::vm::helpers::decode_mapped_arguments(&f.name).is_some_and(|names| {
            names.len() == f.param_count as usize
                && names.iter().all(|n| !n.is_empty() && n != "arguments" && !n.starts_with('«') && !n.starts_with("..."))
        });
        let make_count = f.blocks.iter().flat_map(|b| &b.instrs)
            .filter(|i| matches!(i, Instr::MakeArguments { .. })).count();
        if !valid || make_count != 1 || crate::vm::helpers::has_arrow_marker(&f.name) {
            errors.push(VerifyError::new(&ctx, "invalid mapped arguments metadata"));
        }
    }

    // ---- 1. well-formed CFG -------------------------------------------------
    for (b, block) in f.blocks.iter().enumerate() {
        let bctx = format!("{} block {}", ctx, b);
        if block.instrs.is_empty() {
            errors.push(VerifyError::new(&bctx, "empty basic block"));
            continue;
        }
        let last = block.instrs.last().unwrap();
        if !last.opcode().is_terminator() {
            errors.push(VerifyError::new(
                &bctx,
                format!("block does not end with a terminator (last op {:?})", last.opcode()),
            ));
        }
        // Jcc falls through to the next block in layout order: that block must
        // exist ("no fallthrough into nowhere").
        if matches!(last, Instr::Jcc { .. }) && b as u32 + 1 >= nblocks {
            errors.push(VerifyError::new(
                &bctx,
                "conditional branch in the last block falls through into nowhere",
            ));
        }
        for instr in &block.instrs {
            for target in instr.branch_targets() {
                if target >= nblocks {
                    errors.push(VerifyError::new(
                        &bctx,
                        format!("branch target block {} out of bounds ({} blocks)", target, nblocks),
                    ));
                }
            }
            // `Catch` is a handler-entry op: only legal at offset 0 of a block.
            if matches!(instr, Instr::Catch { .. }) {
                // checked per-position below
            }
        }
        for (off, instr) in block.instrs.iter().enumerate() {
            if matches!(instr, Instr::Catch { .. }) && off != 0 {
                errors.push(VerifyError::new(
                    &bctx,
                    format!("Catch at offset {} — handler-entry op must be the first instruction of a block", off),
                ));
            }
        }
    }

    // ---- 2. register usage: defs dominate uses ------------------------------
    // Dataflow over "defined at block entry" sets. Block 0 has an implicit
    // entry edge defining the parameter registers 0..param_count.
    let n = f.blocks.len();
    // Greatest-fixpoint dominance: start from TOP (all defined) for every
    // non-entry block and shrink. Starting from ⊥ (all undefined) and growing
    // computes the LEAST fixpoint, which is over-conservative inside loops:
    // a register defined before the loop and not redefined in the body would
    // be reported undefined at the loop head (the back-edge's out-set depends
    // on the head's in-set, so the least fixpoint loses it). The greatest
    // fixpoint is the correct "defined on every path" analysis.
    let mut defined_in: Vec<Vec<bool>> = vec![vec![true; f.register_count as usize]; n];
    let mut defined_out: Vec<Vec<bool>> = vec![vec![true; f.register_count as usize]; n];
    // Block 0's entry edge defines exactly the parameter registers.
    defined_in[0] = vec![false; f.register_count as usize];
    for r in 0..f.param_count as usize {
        if r < defined_in[0].len() {
            defined_in[0][r] = true;
        }
    }
    // Predecessors from branch targets + fallthrough (Jcc in non-last block).
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (b, block) in f.blocks.iter().enumerate() {
        if let Some(last) = block.instrs.last() {
            for t in last.branch_targets() {
                if (t as usize) < n {
                    preds[t as usize].push(b as u32);
                }
            }
            if matches!(last, Instr::Jcc { .. }) && b + 1 < n {
                preds[b + 1].push(b as u32);
            }
        }
    }
    // Iterate to fixpoint (sets only shrink; bounded by register_count * blocks).
    // Uses are NOT checked here: in a loop, a block's in-set depends on a
    // successor's out-set, so intermediate iterations are not yet converged.
    loop {
        let mut changed = false;
        for b in 0..n {
            // defined_in[b] = (b == 0 ? params : TOP) ∩ ⋂ preds defined_out
            let mut new_in = if b == 0 {
                let mut v = vec![false; f.register_count as usize];
                for r in 0..f.param_count as usize {
                    if r < v.len() { v[r] = true; }
                }
                v
            } else {
                vec![true; f.register_count as usize]
            };
            for &p in &preds[b] {
                for r in 0..new_in.len() {
                    new_in[r] = new_in[r] && defined_out[p as usize][r];
                }
            }
            if new_in != defined_in[b] {
                defined_in[b] = new_in;
                changed = true;
            }
            // Walk the block: defs add.
            let mut cur = defined_in[b].clone();
            for instr in &f.blocks[b].instrs {
                for d in instr.defs() {
                    if (d as usize) < cur.len() {
                        cur[d as usize] = true;
                    }
                }
            }
            if cur != defined_out[b] {
                defined_out[b] = cur;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // ---- 2b. register/constant/function operand checks on the converged sets --
    for b in 0..n {
        let mut cur = defined_in[b].clone();
        for (off, instr) in f.blocks[b].instrs.iter().enumerate() {
            let ictx = format!("{} block {} offset {}", ctx, b, off);
            for u in instr.uses() {
                if u >= f.register_count {
                    errors.push(VerifyError::new(
                        &ictx,
                        format!("use of register {} out of bounds (register_count {})", u, f.register_count),
                    ));
                } else if !cur[u as usize] {
                    errors.push(VerifyError::new(
                        &ictx,
                        format!("use of undefined register {} (no dominating def)", u),
                    ));
                }
            }
            for d in instr.defs() {
                if d >= f.register_count {
                    errors.push(VerifyError::new(
                        &ictx,
                        format!("def of register {} out of bounds (register_count {})", d, f.register_count),
                    ));
                } else {
                    cur[d as usize] = true;
                }
            }
            match instr {
                Instr::Const { k, .. } | Instr::Str { k, .. } => {
                    if *k as usize >= f.constants.len() {
                        errors.push(VerifyError::new(
                            &ictx,
                            format!("constant index {} out of bounds ({} constants)", k, f.constants.len()),
                        ));
                    } else if matches!(instr,Instr::Str{..}) && !matches!(&f.constants[*k as usize], Constant::Str(_) | Constant::Utf16(_)) {
                        errors.push(VerifyError::new(&ictx,"Str operand must be a string constant"));
                    }
                }
                Instr::Closure { fid, .. } | Instr::ClosureEnv { fid, .. } => {
                    if *fid as usize >= module.functions.len() {
                        errors.push(VerifyError::new(
                            &ictx,
                            format!("closure function index {} out of bounds ({} functions)", fid, module.functions.len()),
                        ));
                    }
                }
                // CheckTDZ (erratum E): the checked result must not be the
                // sentinel itself, so dst must differ from src. The def of dst
                // and the use of src are covered by the generic def/use
                // fixpoint above (dst is defined here, src must have a
                // dominating def).
                Instr::CheckTDZ { dst, src } => {
                    if dst == src {
                        errors.push(VerifyError::new(
                            &ictx,
                            "CheckTDZ dst must differ from src (the checked result must not be the TDZ sentinel itself)",
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    // ---- 3 + 4. handler metadata well-formed + stack balance ----------------
    let valid_pc = |pc: Pc| -> bool {
        (pc.block as usize) < n && f.blocks[pc.block as usize].instrs.get(pc.offset as usize).is_some()
    };
    // end may be one-past-the-last instruction of its block (exclusive range).
    let valid_end = |pc: Pc| -> bool {
        (pc.block as usize) < n
            && pc.offset as usize <= f.blocks[pc.block as usize].instrs.len()
    };
    let mut ranges: Vec<(Pc, Pc)> = Vec::new();
    for (i, h) in f.handlers.iter().enumerate() {
        let hctx = format!("{} handler {}", ctx, i);
        if !valid_pc(h.start) {
            errors.push(VerifyError::new(&hctx, format!("invalid start pc {:?}", h.start)));
        }
        if !valid_end(h.end) {
            errors.push(VerifyError::new(&hctx, format!("invalid end pc {:?}", h.end)));
        }
        if valid_pc(h.start) && valid_end(h.end) && h.start >= h.end {
            errors.push(VerifyError::new(&hctx, "empty or inverted protected range [start, end)"));
        }
        if !valid_pc(h.handler) {
            errors.push(VerifyError::new(&hctx, format!("invalid handler pc {:?}", h.handler)));
        } else {
            let hb = &f.blocks[h.handler.block as usize];
            match hb.instrs.first() {
                Some(Instr::Catch { .. }) => {}
                _ => errors.push(VerifyError::new(
                    &hctx,
                    "handler target block does not start with a Catch instruction",
                )),
            }
        }
        if h.catch_reg >= f.register_count {
            errors.push(VerifyError::new(
                &hctx,
                format!("catch register {} out of bounds (register_count {})", h.catch_reg, f.register_count),
            ));
        }
        ranges.push((h.start, h.end));
    }
    // Stack balance: handler ranges must be disjoint or properly nested —
    // partial overlap would make the handler-stack depth inconsistent at a
    // join point.
    for i in 0..ranges.len() {
        for j in (i + 1)..ranges.len() {
            let (s1, e1) = ranges[i];
            let (s2, e2) = ranges[j];
            let overlap = s1 < e2 && s2 < e1;
            let nested = (s1 <= s2 && e2 <= e1) || (s2 <= s1 && e1 <= e2);
            if overlap && !nested {
                errors.push(VerifyError::new(
                    &ctx,
                    format!("handlers {} and {} partially overlap — handler stack would be unbalanced", i, j),
                ));
            }
        }
    }

    // ---- 5. call / alloc / safepoint markers --------------------------------
    // Required marker set per instruction PC, derived from the opcode contract.
    let mut required: Vec<(Pc, Vec<crate::vm::bytecode::MarkerKind>)> = Vec::new();
    for (b, block) in f.blocks.iter().enumerate() {
        for (off, instr) in block.instrs.iter().enumerate() {
            let pc = Pc::new(b as u32, off as u32);
            let op = instr.opcode();
            let mut kinds = Vec::new();
            if op.may_allocate() {
                kinds.push(crate::vm::bytecode::MarkerKind::Alloc);
            }
            if op.may_call() {
                kinds.push(crate::vm::bytecode::MarkerKind::Call);
            }
            if op.is_safepoint() {
                kinds.push(crate::vm::bytecode::MarkerKind::Safepoint);
            }
            required.push((pc, kinds));
        }
    }
    // Every marker must sit on a real instruction and be required there.
    for m in &f.markers {
        let ictx = format!("{} marker at {:?}", ctx, m.pc);
        if !valid_pc(m.pc) {
            errors.push(VerifyError::new(&ictx, "marker on a non-existent instruction".to_string()));
            continue;
        }
        let instr = &f.blocks[m.pc.block as usize].instrs[m.pc.offset as usize];
        let op = instr.opcode();
        let ok = match m.kind {
            crate::vm::bytecode::MarkerKind::Alloc => op.may_allocate(),
            crate::vm::bytecode::MarkerKind::Call => op.may_call(),
            crate::vm::bytecode::MarkerKind::Safepoint => op.is_safepoint(),
            crate::vm::bytecode::MarkerKind::CatchHandler => {
                m.pc.offset == 0 && f.handlers.iter().any(|h| h.handler == m.pc
                    && matches!(instr, Instr::Catch { dst } if *dst == h.catch_reg))
                    && f.markers.iter().filter(|other| other.pc == m.pc && other.kind == m.kind).count() == 1
                    && !f.markers.iter().any(|other| matches!(other.kind,
                        crate::vm::bytecode::MarkerKind::FinallyResume { handler } if handler == m.pc))
            }
            crate::vm::bytecode::MarkerKind::FinallyResume { handler } => {
                handler.offset == 0 && handler <= m.pc
                    && f.handlers.iter().any(|h| h.handler == handler
                        && matches!(f.instr_at(handler), Some(Instr::Catch { dst }) if *dst == h.catch_reg)
                        && matches!(instr, Instr::Throw { val } if *val == h.catch_reg)
                        && !(m.pc >= h.start && m.pc < h.end))
                    && f.markers.iter().filter(|other| other.kind == m.kind).count() == 1
                    && !f.markers.iter().any(|other| other.pc == handler
                        && other.kind == crate::vm::bytecode::MarkerKind::CatchHandler)
            }
        };
        if !ok {
            errors.push(VerifyError::new(
                &ictx,
                format!("{:?} marker on {:?} which does not require it", m.kind, op),
            ));
        }
    }
    // Every required marker must be present (exactly once per kind per PC).
    // The marker table is indexed once per function instead of being rescanned
    // for every instruction: O(instrs + markers), not O(instrs × markers). The
    // index answers exactly what the scan does (see `MarkerIndex`), and the
    // errors below are pushed in the same order with the same text.
    let marker_index = MarkerIndex::build(f);
    for (pc, kinds) in &required {
        for kind in kinds {
            let count = match marker_index.as_ref() {
                Some(ix) => ix.count(*pc, *kind),
                None => f.markers.iter().filter(|m| m.pc == *pc && m.kind == *kind).count(),
            };
            if count == 0 {
                errors.push(VerifyError::new(
                    &ctx,
                    format!("missing {:?} marker at {:?}", kind, pc),
                ));
            } else if count > 1 {
                errors.push(VerifyError::new(
                    &ctx,
                    format!("duplicate {:?} marker at {:?}", kind, pc),
                ));
            }
        }
    }

    // ---- source map bounds ---------------------------------------------------
    let total: u32 = f.blocks.iter().map(|b| b.instrs.len() as u32).sum();
    for (flat, _line) in &f.src_map {
        if *flat >= total {
            errors.push(VerifyError::new(
                &ctx,
                format!("src_map flat index {} out of bounds ({} instructions)", flat, total),
            ));
        }
    }

    if errors.is_empty() { Ok(()) } else { Err(errors) }
}

/// Convenience: verify and decode in one step (spec §2 item 6).
pub fn verify_encoded(bytes: &[u8]) -> Result<BytecodeModule, String> {
    let m = BytecodeModule::decode(bytes)?;
    verify_module(&m).map_err(|es| {
        let mut s = String::from("bytecode verification failed:");
        for e in es {
            s.push_str(&format!("\n  {}", e));
        }
        s
    })?;
    Ok(m)
}

// Silence unused-import warning pattern: Opcode is used via instr.opcode().
#[allow(unused)]
fn _opcode_type_marker(_o: Opcode) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::bytecode::{Block, Marker};

    /// Run the verifier with the marker index disabled (`linear` = the original
    /// scan) or enabled, and return its error list.
    fn errors_with(linear: bool, f: &BytecodeFunction) -> Result<(), Vec<VerifyError>> {
        let prev = force_linear_marker_scan(linear);
        let m = BytecodeModule::new(vec![f.clone()], 0);
        let out = verify_function(f, &m);
        force_linear_marker_scan(prev);
        out
    }

    /// The two paths must agree exactly — same accept/reject decision, same
    /// errors, same order, same text.
    fn assert_same(f: &BytecodeFunction, why: &str) {
        let linear = errors_with(true, f);
        let indexed = errors_with(false, f);
        assert_eq!(linear.is_ok(), indexed.is_ok(), "{why}: decision differs");
        assert_eq!(linear, indexed, "{why}: error set/order differs");
    }

    fn func(instrs: Vec<Instr>, register_count: u32) -> BytecodeFunction {
        BytecodeFunction {
            name: "<main>".into(),
            param_count: 0,
            register_count,
            constants: vec![Constant::Int(1), Constant::Int(2)],
            blocks: vec![Block { instrs }],
            handlers: vec![],
            markers: vec![],
            src_map: vec![],
        }
    }

    /// `n` `Add`s (each requires an `Alloc` marker) at offsets 2..2+n, then a
    /// `Ret`.
    fn adds(n: usize) -> BytecodeFunction {
        let mut instrs = vec![
            Instr::Const { dst: 0, k: 0 },
            Instr::Const { dst: 1, k: 1 },
        ];
        for _ in 0..n {
            instrs.push(Instr::Add { dst: 0, a: 0, b: 1 });
        }
        instrs.push(Instr::Ret { val: 0 });
        func(instrs, 2)
    }

    /// The markers a correct `adds(n)` needs: one `Alloc` per `Add`.
    fn alloc_markers(n: usize) -> Vec<Marker> {
        (0..n)
            .map(|i| Marker { pc: Pc::new(0, 2 + i as u32), kind: MarkerKind::Alloc })
            .collect()
    }

    #[test]
    fn index_and_scan_agree_on_a_correct_function() {
        let mut f = adds(64);
        f.markers = alloc_markers(64);
        assert_same(&f, "all markers present");
        assert!(errors_with(false, &f).is_ok(), "the indexed path must accept it");
        // The index is really built for this size — otherwise the comparison
        // above would be vacuous.
        assert!(MarkerIndex::build(&f).is_some(), "index must be built");
    }

    #[test]
    fn index_and_scan_agree_on_missing_markers() {
        let mut f = adds(48);
        f.markers = alloc_markers(48)
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % 3 != 0)
            .map(|(_, m)| m)
            .collect();
        let errs = errors_with(false, &f).expect_err("missing markers must be rejected");
        assert_eq!(errs.len(), 16, "one missing marker per skipped Add");
        assert!(errs.iter().all(|e| e.message.starts_with("missing ")));
        assert_same(&f, "missing markers");
    }

    #[test]
    fn index_and_scan_agree_on_duplicate_markers() {
        let mut f = adds(48);
        f.markers = alloc_markers(48);
        for i in [0u32, 7, 31] {
            f.markers.push(Marker { pc: Pc::new(0, 2 + i), kind: MarkerKind::Alloc });
        }
        let errs = errors_with(false, &f).expect_err("duplicate markers must be rejected");
        assert_eq!(errs.len(), 3);
        assert!(errs.iter().all(|e| e.message.starts_with("duplicate ")));
        assert_same(&f, "duplicate markers");
    }

    #[test]
    fn index_and_scan_agree_on_spurious_and_out_of_range_markers() {
        let mut f = adds(16);
        f.markers = alloc_markers(16);
        // On an instruction that does not require it (a `Const`).
        f.markers.push(Marker { pc: Pc::new(0, 0), kind: MarkerKind::Alloc });
        // Past the end of the block.
        f.markers.push(Marker { pc: Pc::new(0, 999), kind: MarkerKind::Alloc });
        // In a block that does not exist.
        f.markers.push(Marker { pc: Pc::new(7, 0), kind: MarkerKind::Alloc });
        assert_same(&f, "spurious / out-of-range markers");
    }

    #[test]
    fn index_and_scan_agree_on_call_and_safepoint_kinds() {
        let mut f = func(
            vec![
                Instr::Const { dst: 0, k: 0 },
                Instr::Call { dst: 1, callee: 0, args: vec![0] },
                Instr::Ret { val: 1 },
            ],
            2,
        );
        f.blocks.push(Block { instrs: vec![Instr::LoopPoll { target: 1 }] });
        f.markers = vec![
            Marker { pc: Pc::new(0, 1), kind: MarkerKind::Alloc },
            Marker { pc: Pc::new(0, 1), kind: MarkerKind::Call },
            Marker { pc: Pc::new(1, 0), kind: MarkerKind::Safepoint },
        ];
        assert_same(&f, "all three kinds present");
        assert!(errors_with(false, &f).is_ok(), "three-kind block must verify");
        // One duplicate, one missing, one on the wrong op.
        f.markers.push(Marker { pc: Pc::new(0, 1), kind: MarkerKind::Call });
        f.markers.retain(|m| m.kind != MarkerKind::Safepoint);
        f.markers.push(Marker { pc: Pc::new(0, 0), kind: MarkerKind::Safepoint });
        assert_same(&f, "three-kind block, wrong markers");
    }

    #[test]
    fn index_and_scan_agree_on_unindexed_kinds() {
        // `CatchHandler` / `FinallyResume` are outside the index, so those
        // queries take the fail-closed scan in both configurations.
        let mut f = func(vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }], 1);
        f.markers = vec![
            Marker { pc: Pc::new(0, 0), kind: MarkerKind::CatchHandler },
            Marker {
                pc: Pc::new(0, 1),
                kind: MarkerKind::FinallyResume { handler: Pc::new(0, 1) },
            },
        ];
        assert_same(&f, "unindexed kinds");
        assert!(marker_kind_slot(MarkerKind::CatchHandler).is_none());
        assert!(marker_kind_slot(MarkerKind::FinallyResume { handler: Pc::new(0, 0) }).is_none());
        assert_eq!(marker_kind_slot(MarkerKind::Alloc), Some(0));
        assert_eq!(marker_kind_slot(MarkerKind::Call), Some(1));
        assert_eq!(marker_kind_slot(MarkerKind::Safepoint), Some(2));
    }

    #[test]
    fn index_and_scan_agree_on_a_markerless_function() {
        let f = func(vec![Instr::Ret { val: 0 }], 1);
        assert_same(&f, "markerless function");
        let mut f2 = adds(1);
        f2.markers = alloc_markers(1);
        assert_same(&f2, "single Add");
    }

    #[test]
    fn index_reports_the_same_errors_the_scan_reported_exactly() {
        // The text and the order are part of the verifier's contract: a caller
        // (and `verify_encoded`'s rendered string) sees them verbatim. Pin them
        // so neither path can drift.
        let mut f = adds(3);
        // Only the first Add keeps its marker: offsets 3 and 4 are missing.
        f.markers = alloc_markers(3).into_iter().take(1).collect();
        let errs = errors_with(false, &f).expect_err("missing markers must be rejected");
        let got: Vec<(String, String)> =
            errs.iter().map(|e| (e.context.clone(), e.message.clone())).collect();
        let main = || "function `<main>`".to_string();
        let want: Vec<(String, String)> = vec![
            (main(), "missing Alloc marker at Pc { block: 0, offset: 3 }".to_string()),
            (main(), "missing Alloc marker at Pc { block: 0, offset: 4 }".to_string()),
        ];
        assert_eq!(got, want, "the indexed path changed the errors or their order");

        // Same function, with one Add's marker duplicated instead of missing.
        let mut f2 = adds(3);
        f2.markers = alloc_markers(3);
        f2.markers.push(Marker { pc: Pc::new(0, 3), kind: MarkerKind::Alloc });
        let errs2 = errors_with(false, &f2).expect_err("duplicate marker must be rejected");
        let got2: Vec<(String, String)> =
            errs2.iter().map(|e| (e.context.clone(), e.message.clone())).collect();
        assert_eq!(
            got2,
            vec![(main(), "duplicate Alloc marker at Pc { block: 0, offset: 3 }".to_string())]
        );
    }

    #[test]
    fn index_and_scan_agree_on_a_long_block() {
        // Past the point where the quadratic scan dominates a real program:
        // 3 000 instructions, every 97th marker missing and every 211th
        // duplicated.
        let n = 3_000usize;
        let mut f = adds(n);
        let mut markers = alloc_markers(n);
        markers.retain(|m| (m.pc.offset as usize - 2) % 97 != 0);
        let dups: Vec<Marker> = (0..n)
            .filter(|i| i % 211 == 0)
            .map(|i| Marker { pc: Pc::new(0, 2 + i as u32), kind: MarkerKind::Alloc })
            .collect();
        markers.extend(dups);
        f.markers = markers;
        let indexed = errors_with(false, &f).expect_err("must be rejected");
        assert_same(&f, "long block");
        assert!(indexed.len() > 30, "the malformed set is a substantial one");
    }
}
