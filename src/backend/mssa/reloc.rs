//! MSSA D5: Relocations
//!
//! This module provides relocation collection for MSSA functions,
//! including code-relative, data-relative, and absolute relocations
//! for calls, constants, globals, and external symbols.
//!
//! It is the **reference half of the D5 contract**: `collect_relocations`
//! says what a function's code refers to, and [`validate_relocs`] is the
//! independent check that every one of those references resolves. A
//! relocation that names a function the image does not contain, or an
//! instruction that needs a relocation and has none, is a dangling reference
//! — the loader either refuses the artifact or, worse, patches the wrong
//! bytes. Both are refused here, before emission.
//!
//! This module used to be orphaned: nothing declared `mod reloc`, so it was
//! never compiled and its `estimate_inst_size` had drifted three `MOp`
//! variants behind `mssa`'s (it had no arm for `FAdd`/`FSub`/`FMul`/`FDiv`,
//! `DirectCall`/`HelperCall` or `Gep`, so it could not have compiled at all).
//! `mssa.rs` now declares it, and the size table below is the one the
//! relocation offsets are actually derived from.

use crate::backend::mssa::{
    ConstImm, FuncId, MFunction, MInstId, MOp, MType, RelocKind, RelocTarget, Relocation,
};
use crate::ir::pcssa::ids::ConstantId;

/// Collect relocations for code emission.
///
/// Iterates through all instructions in the function and generates
/// relocation entries for:
/// - Call targets (code-relative)
/// - Constant pointers (data-relative)
/// - Global base addresses (data-relative)
/// - Address-of operations (data-relative/external)
pub fn collect_relocations(func: &MFunction) -> Vec<Relocation> {
    let mut relocations = Vec::new();
    let mut offset = 0u32;

    for (_block_id, inst_ids) in &func.blocks {
        for &inst_id in inst_ids {
            let Some(inst) = func.insts.get(&inst_id) else {
                continue;
            };
            let inst_size = estimate_inst_size(&inst.op);

            if let Some((kind, target)) = expected_reloc(&inst.op) {
                relocations.push(Relocation {
                    offset,
                    kind,
                    target,
                });
            }

            offset += inst_size;
        }
    }

    relocations
}

/// The relocation an instruction *must* carry, if any.
///
/// This is the canonical statement of the D5 coverage rule, shared by the
/// collector and by [`validate_relocs`] so the two can never disagree about
/// what "needs a relocation" means.
///
/// The three call forms are not the same reference, and treating them as if
/// they were is the D5 gap this closes:
///
/// * `Call` is an **indirect** call. Its target is a pointer *value* — the
///   LLVM backend lowers it with `build_indirect_call` on a value read out of
///   a register or a stack slot — so it carries no relocation at all. The old
///   collector emitted `Function(FuncId(target.0))` for it, naming a function
///   id that is really a value id: a relocation the loader would patch bytes
///   for that no direct call occupies.
/// * `DirectCall` names a function **by id**, resolved against the native
///   image's symbol table (`function_symbol(func)`), so it is the one form
///   that genuinely needs a code relocation — and the old collector emitted
///   nothing, leaving the call to land on whatever bytes followed.
/// * `HelperCall` names a **runtime helper** by dispatch id, resolved to an
///   `extern "C"` symbol (`runtime_helper_symbol`). That is an external
///   symbol reference, not a function in this image, so it relocates as one.
pub fn expected_reloc(op: &MOp) -> Option<(RelocKind, RelocTarget)> {
    match op {
        MOp::DirectCall { func, .. } => Some((
            RelocKind::CodeRelative,
            RelocTarget::Function(FuncId(*func)),
        )),
        MOp::HelperCall { helper, .. } => {
            // A dispatch id with no table row has no symbol to name; the
            // backend refuses the instruction before it ever emits one.
            let id = crate::backend::metal_dispatch::runtime_helper_from_dispatch_id(*helper)?;
            let symbol = crate::backend::metal_dispatch::runtime_helper_symbol(id)?;
            Some((RelocKind::Absolute, RelocTarget::External(symbol.to_string())))
        }
        MOp::Const { ty, imm } if *ty == MType::Ptr => {
            // Constant pool entries (addresses) need relocations. A null
            // pointer constant is the one address that needs none.
            if let ConstImm::Int(addr) = imm {
                if *addr != 0 {
                    return Some((
                        RelocKind::DataRelative,
                        RelocTarget::Constant(ConstantId(*addr as u32)),
                    ));
                }
            }
            None
        }
        MOp::GlobalBase { name } => Some((
            RelocKind::DataRelative,
            RelocTarget::GlobalSymbol(format!("global_{}", name)),
        )),
        MOp::AddrOf { .. } => Some((
            RelocKind::DataRelative,
            RelocTarget::External("global_data".to_string()),
        )),
        _ => None,
    }
}

/// Total estimated size of `func`'s code, in bytes.
///
/// The bound [`validate_relocs`] checks every relocation offset against. It is
/// the same estimate the collector walks, so an offset the collector produced
/// is always inside it; an offset a hand-edited table invented is not.
pub fn reloc_code_size(func: &MFunction) -> u32 {
    func.blocks
        .values()
        .flatten()
        .filter_map(|id| func.insts.get(id))
        .map(|inst| estimate_inst_size(&inst.op))
        .fold(0u32, |acc, n| acc.saturating_add(n))
}

/// Estimate instruction size in bytes for relocation offset calculation.
///
/// The single source of truth for instruction size: `mssa::estimate_inst_size`
/// delegates here, so the offsets the collector derives and the bound
/// [`validate_relocs`] checks them against can never disagree.
pub fn estimate_inst_size(op: &MOp) -> u32 {
    match op {
        MOp::Load { .. } | MOp::Store { .. } => 8,
        MOp::Add { .. } | MOp::Sub { .. } | MOp::Mul { .. } | MOp::Div { .. } => 4,
        MOp::FAdd { .. } | MOp::FSub { .. } | MOp::FMul { .. } | MOp::FDiv { .. } => 4,
        MOp::And { .. } | MOp::Or { .. } | MOp::Xor { .. } => 4,
        MOp::Shl { .. } | MOp::Sar { .. } | MOp::ShrU { .. } => 4,
        MOp::ICmp { .. } | MOp::FCmp { .. } => 4,
        MOp::Convert { .. } => 4,
        MOp::VecLoad { .. } | MOp::VecStore { .. } => 8,
        MOp::VecBinOp { .. } => 4,
        MOp::Br { .. } | MOp::Jump { .. } => 5,
        MOp::Ret { .. } => 2,
        MOp::Call { .. } => 5,
        MOp::DirectCall { .. } | MOp::HelperCall { .. } => 5,
        MOp::Switch { .. } => 16,
        MOp::Throw { .. } => 2,
        MOp::TryEnter { .. } => 8,
        MOp::Unreachable => 1,
        MOp::Trap { .. } => 2,
        MOp::Deopt { .. } => 8,
        MOp::Guard { .. } => 6,
        MOp::AddrOf { .. } => 4,
        MOp::GlobalBase { .. } => 4,
        MOp::Phi { .. } => 0, // Phi is not a real instruction
        MOp::Gep { .. } => 4,
        MOp::Alloc { .. } => 0, // Frame setup in the entry block, not relocated
        MOp::Safepoint { .. } => 0, // Safepoint is metadata
        MOp::Box { .. } | MOp::Unbox { .. } => 4,
        MOp::Const { .. } => 8,
    }
}

// ============================================================================
// D5 contract validation
// ============================================================================

/// Why a relocation table is not admissible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelocContractError {
    /// A relocation offset lies outside the function's estimated code.
    OffsetOutOfCode { offset: u32, code_size: u32 },
    /// Two relocations claim the same offset.
    DuplicateOffset { offset: u32 },
    /// Relocation offsets are not in increasing order, so the table does not
    /// describe the code it is meant to patch.
    OffsetsNotIncreasing { previous: u32, next: u32 },
    /// A relocation names a function this image does not contain: not the
    /// function itself and not one of its companions. The loader has nothing
    /// to resolve it against.
    DanglingFunction { func: FuncId },
    /// A symbol name is empty, so no symbol can ever be resolved for it.
    EmptySymbol { offset: u32, target: String },
    /// A constant-pool relocation names constant 0, which is the null pointer
    /// and needs no relocation.
    NullConstant { offset: u32 },
    /// The relocation kind does not match the category of its target: a
    /// code-relative relocation against a data symbol, or the reverse.
    KindTargetMismatch {
        offset: u32,
        kind: RelocKind,
        target: String,
    },
    /// An instruction that must carry a relocation has none at its offset.
    MissingRelocation { inst: MInstId, offset: u32, target: String },
}

impl std::fmt::Display for RelocContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RelocContractError::OffsetOutOfCode { offset, code_size } => write!(
                f,
                "relocation at offset {} lies outside the {}-byte function",
                offset, code_size
            ),
            RelocContractError::DuplicateOffset { offset } => {
                write!(f, "two relocations claim offset {}", offset)
            }
            RelocContractError::OffsetsNotIncreasing { previous, next } => write!(
                f,
                "relocation offsets go backwards: {} then {}",
                previous, next
            ),
            RelocContractError::DanglingFunction { func } => write!(
                f,
                "relocation names function {}, which is not in this image",
                func.0
            ),
            RelocContractError::EmptySymbol { offset, target } => write!(
                f,
                "relocation at offset {} names the empty symbol '{}'",
                offset, target
            ),
            RelocContractError::NullConstant { offset } => {
                write!(f, "relocation at offset {} names constant 0", offset)
            }
            RelocContractError::KindTargetMismatch { offset, kind, target } => write!(
                f,
                "relocation at offset {} is {:?} but targets {}",
                offset, kind, target
            ),
            RelocContractError::MissingRelocation { inst, offset, target } => write!(
                f,
                "instruction {} at offset {} needs a relocation to {} and has none",
                inst.0, offset, target
            ),
        }
    }
}

impl std::error::Error for RelocContractError {}

/// Validate a relocation table against the function it describes.
///
/// Fail-closed and independent: it re-walks the function's instructions to
/// derive both the code bound and the set of offsets that must carry a
/// relocation, then checks the table against them. It never repairs a table —
/// a caller that gets `Err` must decline the artifact, because emitting it
/// anyway means the loader patches bytes nobody meant to patch.
///
/// `func_id` is the dispatch-table id of `func` itself; a relocation may name
/// it (a self-reference) or any companion, and nothing else.
pub fn validate_relocs(
    func: &MFunction,
    func_id: FuncId,
    relocs: &[Relocation],
) -> Result<(), RelocContractError> {
    let code_size = reloc_code_size(func);

    // The functions this image contains: itself plus its companions.
    let mut known: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    known.insert(func_id.0);
    for (fid, _) in &func.companions {
        known.insert(*fid);
    }

    // ---- 1. Offsets are ordered, unique and inside the code -------------
    let mut previous: Option<u32> = None;
    let mut seen: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    for reloc in relocs {
        if reloc.offset >= code_size {
            return Err(RelocContractError::OffsetOutOfCode {
                offset: reloc.offset,
                code_size,
            });
        }
        if !seen.insert(reloc.offset) {
            return Err(RelocContractError::DuplicateOffset { offset: reloc.offset });
        }
        if let Some(prev) = previous {
            if reloc.offset < prev {
                return Err(RelocContractError::OffsetsNotIncreasing {
                    previous: prev,
                    next: reloc.offset,
                });
            }
        }
        previous = Some(reloc.offset);
    }

    // ---- 2. Every target resolves, and its kind matches its category -----
    for reloc in relocs {
        match &reloc.target {
            RelocTarget::Function(fid) => {
                if !known.contains(&fid.0) {
                    return Err(RelocContractError::DanglingFunction { func: *fid });
                }
                if reloc.kind != RelocKind::CodeRelative {
                    return Err(RelocContractError::KindTargetMismatch {
                        offset: reloc.offset,
                        kind: reloc.kind,
                        target: format!("function {}", fid.0),
                    });
                }
            }
            RelocTarget::Constant(idx) => {
                if idx.0 == 0 {
                    return Err(RelocContractError::NullConstant { offset: reloc.offset });
                }
                if !matches!(reloc.kind, RelocKind::DataRelative | RelocKind::Absolute) {
                    return Err(RelocContractError::KindTargetMismatch {
                        offset: reloc.offset,
                        kind: reloc.kind,
                        target: format!("constant {}", idx.0),
                    });
                }
            }
            RelocTarget::GlobalSymbol(name) => {
                if name.is_empty() {
                    return Err(RelocContractError::EmptySymbol {
                        offset: reloc.offset,
                        target: "global symbol".to_string(),
                    });
                }
                if !matches!(reloc.kind, RelocKind::DataRelative | RelocKind::Absolute) {
                    return Err(RelocContractError::KindTargetMismatch {
                        offset: reloc.offset,
                        kind: reloc.kind,
                        target: format!("global symbol '{}'", name),
                    });
                }
            }
            RelocTarget::External(name) => {
                if name.is_empty() {
                    return Err(RelocContractError::EmptySymbol {
                        offset: reloc.offset,
                        target: "external symbol".to_string(),
                    });
                }
                if !matches!(reloc.kind, RelocKind::DataRelative | RelocKind::Absolute) {
                    return Err(RelocContractError::KindTargetMismatch {
                        offset: reloc.offset,
                        kind: reloc.kind,
                        target: format!("external symbol '{}'", name),
                    });
                }
            }
        }
    }

    // ---- 3. Every instruction that needs one has one --------------------
    // The offsets the collector produced, so a hand-edited table that dropped
    // an entry is caught even when the entries it kept are all valid.
    let produced: std::collections::BTreeSet<u32> = relocs.iter().map(|r| r.offset).collect();
    let mut offset = 0u32;
    for inst_ids in func.blocks.values() {
        for &inst_id in inst_ids {
            let Some(inst) = func.insts.get(&inst_id) else {
                continue;
            };
            if let Some((_, target)) = expected_reloc(&inst.op) {
                if !produced.contains(&offset) {
                    return Err(RelocContractError::MissingRelocation {
                        inst: inst_id,
                        offset,
                        target: describe_target(&target),
                    });
                }
            }
            offset += estimate_inst_size(&inst.op);
        }
    }

    Ok(())
}

/// Human-readable form of a relocation target, for error messages.
pub fn describe_target(target: &RelocTarget) -> String {
    match target {
        RelocTarget::Function(fid) => format!("function {}", fid.0),
        RelocTarget::Constant(idx) => format!("constant {}", idx.0),
        RelocTarget::GlobalSymbol(name) => format!("global symbol '{}'", name),
        RelocTarget::External(name) => format!("external symbol '{}'", name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mssa::{MFunction, MType, MValueId};

    #[test]
    fn test_relocation_rip_relative_const() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        // Add a constant pointer (address)
        let const_addr = f.add_inst(entry, MOp::Const { ty: MType::Ptr, imm: ConstImm::Int(0x1000) }, MType::Ptr);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(const_addr.0)) }, MType::I64);

        let relocations = collect_relocations(&f);

        // Should have a relocation for the constant pointer
        let const_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::Constant(_))).collect();
        assert_eq!(const_relocs.len(), 1, "Should have one constant relocation");
        assert_eq!(const_relocs[0].kind, RelocKind::DataRelative);
    }

    #[test]
    fn test_relocation_call_target() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        f.params.push((MValueId(100), MType::Ptr));

        // An *indirect* call: the target is a pointer value, so there is no
        // function id to relocate against and the table stays empty.
        let call = f.add_inst(entry, MOp::Call { target: MValueId(100), args: vec![MValueId(100)], ret: MType::I64 }, MType::I64);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        let relocations = collect_relocations(&f);
        let call_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::Function(_))).collect();
        assert_eq!(call_relocs.len(), 0, "an indirect call carries no relocation");

        // A *direct* call names a function by id, so it does.
        let mut g = MFunction::new(MType::I64);
        let gentry = g.entry;
        let direct = g.add_inst(gentry, MOp::DirectCall { func: 200, args: vec![], ret: MType::I64 }, MType::I64);
        let _ret = g.add_inst(gentry, MOp::Ret { val: Some(MValueId(direct.0)) }, MType::I64);

        let relocations = collect_relocations(&g);
        let call_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::Function(_))).collect();
        assert_eq!(call_relocs.len(), 1, "Should have one direct-call relocation");
        assert_eq!(call_relocs[0].kind, RelocKind::CodeRelative);
        if let RelocTarget::Function(FuncId(id)) = call_relocs[0].target {
            assert_eq!(id, 200, "Direct-call target should be FuncId(200)");
        } else {
            panic!("Expected Function relocation target");
        }
    }

    #[test]
    fn test_relocation_global_base() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        let global_base = f.add_inst(entry, MOp::GlobalBase { name: 42 }, MType::Ptr);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(global_base.0)) }, MType::I64);

        let relocations = collect_relocations(&f);

        // Should have a relocation for the global base
        let global_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::GlobalSymbol(_))).collect();
        assert_eq!(global_relocs.len(), 1, "Should have one global symbol relocation");
        assert_eq!(global_relocs[0].kind, RelocKind::DataRelative);
        if let RelocTarget::GlobalSymbol(name) = &global_relocs[0].target {
            assert_eq!(name, "global_42");
        } else {
            panic!("Expected GlobalSymbol relocation");
        }
    }

    #[test]
    fn test_relocation_addr_of() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        let addr_of = f.add_inst(entry, MOp::AddrOf { obj: MValueId(100) }, MType::Ptr);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(addr_of.0)) }, MType::I64);

        let relocations = collect_relocations(&f);

        // Should have a relocation for the address-of
        let addr_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::External(_))).collect();
        assert_eq!(addr_relocs.len(), 1, "Should have one external relocation");
        assert_eq!(addr_relocs[0].kind, RelocKind::DataRelative);
        if let RelocTarget::External(name) = &addr_relocs[0].target {
            assert_eq!(name, "global_data");
        } else {
            panic!("Expected External relocation target");
        }
    }

    #[test]
    fn test_relocation_offsets_increase() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        // Add multiple instructions that generate relocations
        let call1 = f.add_inst(entry, MOp::DirectCall { func: 200, args: vec![], ret: MType::Void }, MType::Void);
        let call2 = f.add_inst(entry, MOp::DirectCall { func: 300, args: vec![], ret: MType::Void }, MType::Void);
        let _ret = f.add_inst(entry, MOp::Ret { val: None }, MType::I64);

        let relocations = collect_relocations(&f);

        // Should have two call relocations at different offsets
        let call_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::Function(_))).collect();
        assert_eq!(call_relocs.len(), 2, "Should have two call relocs");

        // Offsets should be different (second call comes after first)
        assert_ne!(call_relocs[0].offset, call_relocs[1].offset, "Relocation offsets should differ");
        assert!(call_relocs[0].offset < call_relocs[1].offset, "Second call should have higher offset");
    }

    #[test]
    fn test_relocation_no_reloc_for_non_ptr_const() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        // Add a constant integer (not a pointer)
        let const_int = f.add_inst(entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(const_int.0)) }, MType::I64);

        let relocations = collect_relocations(&f);

        // Should NOT have a relocation for the integer constant
        let const_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::Constant(_))).collect();
        assert_eq!(const_relocs.len(), 0, "Should not have relocation for non-pointer constant");
    }

    #[test]
    fn test_relocation_zero_address_no_reloc() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;

        // Add a constant pointer with zero address (null)
        let const_null = f.add_inst(entry, MOp::Const { ty: MType::Ptr, imm: ConstImm::Int(0) }, MType::Ptr);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(const_null.0)) }, MType::I64);

        let relocations = collect_relocations(&f);

        // Should NOT have a relocation for null pointer
        let const_relocs: Vec<_> = relocations.iter().filter(|r| matches!(r.target, RelocTarget::Constant(_))).collect();
        assert_eq!(const_relocs.len(), 0, "Should not have relocation for null pointer");
    }

    // -----------------------------------------------------------------------
    // D5 contract validation
    // -----------------------------------------------------------------------

    #[test]
    fn a_collected_table_validates_against_its_own_function() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let c = f.add_inst(entry, MOp::Const { ty: MType::Ptr, imm: ConstImm::Int(0x2000) }, MType::Ptr);
        let direct = f.add_inst(entry, MOp::DirectCall { func: 9, args: vec![], ret: MType::I64 }, MType::I64);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(direct.0)) }, MType::Void);
        let _ = c;

        let relocs = collect_relocations(&f);
        assert!(!relocs.is_empty());
        // Function 9 is this function itself, so the direct call is a
        // self-reference and resolves.
        validate_relocs(&f, FuncId(9), &relocs).expect("a collected table must validate");
    }

    #[test]
    fn an_indirect_call_carries_no_relocation() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        f.params.push((MValueId(100), MType::Ptr));
        let call = f.add_inst(entry, MOp::Call { target: MValueId(100), args: vec![], ret: MType::I64 }, MType::I64);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        let relocs = collect_relocations(&f);
        assert!(
            relocs.is_empty(),
            "an indirect call's target is a pointer value, not a function id"
        );
        validate_relocs(&f, FuncId(0), &relocs).expect("an empty table is trivially valid");
    }

    #[test]
    fn a_helper_call_relocates_to_its_runtime_symbol() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        // A real dispatch id: the runtime-helper table's own encoding of one
        // of its rows. Ids below the base are real func ids and have no
        // symbol, which is why the collector declines them rather than
        // inventing a name.
        let helper = crate::backend::metal_dispatch::runtime_helper_dispatch_id(
            crate::backend::metal_dispatch::RuntimeHelper::AllocObject,
        );
        let call = f.add_inst(entry, MOp::HelperCall { helper, args: vec![], ret: MType::I64 }, MType::I64);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        let relocs = collect_relocations(&f);
        assert!(
            relocs.iter().any(|r| matches!(&r.target, RelocTarget::External(n) if !n.is_empty())),
            "a helper call must name its runtime symbol, got {relocs:?}"
        );
        validate_relocs(&f, FuncId(0), &relocs).expect("a runtime symbol resolves");
    }

    #[test]
    fn a_direct_call_relocates_to_a_companion() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let call = f.add_inst(entry, MOp::DirectCall { func: 4, args: vec![], ret: MType::I64 }, MType::I64);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);
        // Companion 4 is in the image; 5 is not.
        f.companions.push((4, MFunction::new(MType::I64)));

        let relocs = collect_relocations(&f);
        assert!(
            relocs.iter().any(|r| matches!(r.target, RelocTarget::Function(FuncId(4)))),
            "a direct call must carry a code relocation"
        );
        validate_relocs(&f, FuncId(0), &relocs).expect("companion target resolves");
    }

    #[test]
    fn a_dangling_function_reloc_is_refused() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let call = f.add_inst(entry, MOp::DirectCall { func: 77, args: vec![], ret: MType::I64 }, MType::I64);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::I64);

        let relocs = collect_relocations(&f);
        let err = validate_relocs(&f, FuncId(0), &relocs)
            .expect_err("function 77 is not in this image");
        assert!(
            matches!(err, RelocContractError::DanglingFunction { func } if func == FuncId(77)),
            "got {err:?}"
        );
    }

    #[test]
    fn a_dropped_relocation_is_refused() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let a = f.add_inst(entry, MOp::GlobalBase { name: 1 }, MType::Ptr);
        let b = f.add_inst(entry, MOp::GlobalBase { name: 2 }, MType::Ptr);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(a.0)) }, MType::Void);
        let _ = b;

        let mut relocs = collect_relocations(&f);
        assert_eq!(relocs.len(), 2);
        relocs.remove(1);

        let err = validate_relocs(&f, FuncId(0), &relocs)
            .expect_err("the second global base has no relocation");
        assert!(
            matches!(err, RelocContractError::MissingRelocation { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn an_out_of_code_offset_is_refused() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let g = f.add_inst(entry, MOp::GlobalBase { name: 1 }, MType::Ptr);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(g.0)) }, MType::Void);

        let mut relocs = collect_relocations(&f);
        relocs[0].offset = 9999;
        let err = validate_relocs(&f, FuncId(0), &relocs)
            .expect_err("offset 9999 is outside the function");
        assert!(
            matches!(err, RelocContractError::OffsetOutOfCode { offset: 9999, .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn an_empty_symbol_is_refused() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let g = f.add_inst(entry, MOp::GlobalBase { name: 1 }, MType::Ptr);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(g.0)) }, MType::Void);

        let mut relocs = collect_relocations(&f);
        relocs[0].target = RelocTarget::GlobalSymbol(String::new());
        let err = validate_relocs(&f, FuncId(0), &relocs)
            .expect_err("an empty symbol can never resolve");
        assert!(
            matches!(err, RelocContractError::EmptySymbol { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn a_kind_that_does_not_match_its_target_is_refused() {
        let mut f = MFunction::new(MType::I64);
        let entry = f.entry;
        let g = f.add_inst(entry, MOp::GlobalBase { name: 1 }, MType::Ptr);
        let _ret = f.add_inst(entry, MOp::Ret { val: Some(MValueId(g.0)) }, MType::Void);

        let mut relocs = collect_relocations(&f);
        relocs[0].kind = RelocKind::CodeRelative;
        let err = validate_relocs(&f, FuncId(0), &relocs)
            .expect_err("a data symbol is not a code reference");
        assert!(
            matches!(err, RelocContractError::KindTargetMismatch { .. }),
            "got {err:?}"
        );
    }
}