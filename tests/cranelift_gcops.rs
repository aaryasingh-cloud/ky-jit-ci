//! Agent E — JX-Metal native GC ops through BOTH backends.
//!
//! The three GC ops (`PcssaOp::GcAllocObject`, `GcWriteBarrier`,
//! `GcSafepoint`) are lowered by the ONE shared D2 builder
//! (`backend::mssa::MssaBuilder::lower_function`) into `MOp::HelperCall`
//! (the canonical runtime helper) and `MOp::Safepoint`. This suite pins that
//! the Cranelift backend compiles exactly that MSSA identically to the LLVM
//! backend:
//!
//! * the same admission (both compile, or both decline),
//! * the same imports (same helper symbols, same safepoint symbol),
//! * the same safepoint/stack-map shape (one machine map per call site plus
//!   one per explicit safepoint, projected to the same artifact stack maps),
//! * the same adversarial refusals (arity, unknown id, untaggable slot).
//!
//! Feature-gated on BOTH backends: a parity test that only has one side is
//! not a parity test.

#![cfg(all(feature = "llvm-backend", feature = "cranelift-backend"))]

mod cranelift_common;

use cranelift_common::Compiled;
use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{
    InstalledVariant, NativeVariant, StackMap, TargetFeatures, UnwindInfo,
};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::cranelift::emit::extract_undefined_symbols;
use jx_ir::backend::cranelift::emit::{link_text_image as cl_link, CraneliftEmitter};
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::CraneliftBuilder;
use jx_ir::backend::llvm::emit::extract_undefined_symbols as llvm_undefined_symbols;
use jx_ir::backend::llvm::{
    link_text_image, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel,
};
use jx_ir::backend::metal_dispatch::{
    patch_externals_with_bridge, resolve_runtime_symbol, runtime_helper_dispatch_id, FarCallBridge,
    NativeRuntimeScope, ResolvedExternal, RuntimeHelper,
};
use jx_ir::backend::mssa::{ConstImm, MOp, MssaBuilder, MssaFunction, MType, MValueId};
use jx_ir::backend::mssa::{PcssaFunctionView, PcssaInst, PcssaOp};
use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ValueId};
use jx_ir::ir::pcssa::{Terminator, ValueDefinition};
use jx_ir::runtime::heap::{Heap as NativeHeap, NativeField};
use std::collections::HashMap;
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// The shared input: PC-SSA GC ops → ONE MSSA function.
// ---------------------------------------------------------------------------

/// `fn() -> ptr { let o = gc_alloc(shape=7, 2); gc_safepoint(1); gc_barrier(o, 0, o); o }`
///
/// Every operand is a PC-SSA constant, exactly as the producer materializes
/// them: the machine helper ABI takes machine words only. The safepoint is
/// deliberately NOT the block's last instruction, so the shared
/// `MssaFunction::emit_safepoints` analysis records it (it skips a trailing
/// safepoint, which has no live-after uses to describe).
fn gc_ops_view() -> PcssaFunctionView {
    let shape_val = ValueId(0);
    let count_val = ValueId(1);
    let alloc_val = ValueId(2);
    let field_val = ValueId(3);
    let shape_cid = ConstantId(0);
    let count_cid = ConstantId(1);
    let field_cid = ConstantId(2);

    let mut view = PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: MType::Ptr,
        blocks: [(BlockId(0), Vec::new())].into_iter().collect(),
        insts: Default::default(),
        phis: Default::default(),
        terminators: [(
            BlockId(0),
            Terminator::Return { value: Some(alloc_val) },
        )]
        .into_iter()
        .collect(),
        value_defs: [
            (shape_val, ValueDefinition::Constant(shape_cid)),
            (count_val, ValueDefinition::Constant(count_cid)),
            (alloc_val, ValueDefinition::Instruction(InstId(0))),
            (field_val, ValueDefinition::Constant(field_cid)),
        ]
        .into_iter()
        .collect(),
        params: Vec::new(),
        constants: [
            (shape_cid, (MType::I64, ConstImm::Int(7))),
            (count_cid, (MType::I64, ConstImm::Int(2))),
            (field_cid, (MType::I64, ConstImm::Int(0))),
        ]
        .into_iter()
        .collect(),
        edges: Default::default(),
    };
    view.blocks
        .insert(BlockId(0), vec![InstId(0), InstId(1), InstId(2)]);
    view.insts.insert(
        InstId(0),
        PcssaInst {
            id: InstId(0),
            op: PcssaOp::GcAllocObject {
                shape: shape_val,
                field_count: count_val,
            },
            ty: MType::Ptr,
        },
    );
    view.insts.insert(
        InstId(1),
        PcssaInst {
            id: InstId(1),
            op: PcssaOp::GcSafepoint {
                id: 1,
                roots: vec![alloc_val],
            },
            ty: MType::Void,
        },
    );
    view.insts.insert(
        InstId(2),
        PcssaInst {
            id: InstId(2),
            op: PcssaOp::GcWriteBarrier {
                obj: alloc_val,
                field: field_val,
                val: alloc_val,
            },
            ty: MType::Void,
        },
    );
    view
}

/// The MSSA value the allocation produces.
///
/// The shared D2 builder keeps the identity mapping for instruction results
/// (`MValueId(inst.0)`), and the allocation is `InstId(0)`, so its machine
/// value is `MValueId(0)` — not the PC-SSA `ValueId(2)` the view names.
const ALLOC_RESULT: MValueId = MValueId(0);

/// Lower the GC-op view through the ONE shared D2 builder.
fn gc_ops_mssa() -> MssaFunction {
    MssaBuilder::lower_function(&gc_ops_view())
}

/// The ops the shared builder produced, in order, as one stable string.
fn mssa_op_names(mssa: &MssaFunction) -> Vec<String> {
    mssa.blocks
        .values()
        .flatten()
        .filter_map(|id| mssa.insts.get(id))
        .map(|inst| format!("{:?}", inst.op))
        .collect()
}

/// The artifact stack maps one backend projects, as a comparable shape:
/// `(pc block, pc offset, number of live GC refs)` per safepoint.
fn stack_map_shape(maps: &[StackMap]) -> Vec<(u32, u32, usize)> {
    maps.iter()
        .map(|m| (m.pc.block, m.pc.offset, m.live_gc_refs.len()))
        .collect()
}

// ---------------------------------------------------------------------------
// The two backends.
// ---------------------------------------------------------------------------

fn compile_cranelift(mssa: &MssaFunction) -> Compiled {
    cranelift_common::compile(mssa, CraneliftOptLevel::Aggressive)
        .unwrap_or_else(|e| panic!("cranelift compile failed: {e}"))
}

/// Build (but do not install) the LLVM side, so the caller can read the
/// builder's own projections before any W^X step.
struct LlvmSide {
    maps: Vec<StackMap>,
    object: Vec<u8>,
}

fn build_llvm(mssa: &MssaFunction, tag: &str) -> LlvmSide {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, tag);
    builder.build_function(mssa).expect("LLVM IR build");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("LLVM C4 coverage");
    let maps = builder.native_stack_maps(mssa);
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");
    let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("emit");
    LlvmSide {
        maps,
        object: obj.code,
    }
}

fn install_llvm(object: &[u8], tag: &str, func_id: u32) -> InstalledVariant {
    let linked = link_text_image(object, "jx_func_0").expect("link");
    let variant = NativeVariant {
        func_id,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code: linked.image,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!("{tag}-gcops-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    install_native_variant(&variant, &cache).expect("install")
}

// ---------------------------------------------------------------------------
// 1. The shared lowering.
// ---------------------------------------------------------------------------

#[test]
fn the_shared_builder_lowers_the_three_gc_ops() {
    let mssa = gc_ops_mssa();
    let ops = mssa_op_names(&mssa).join(" | ");
    let alloc = runtime_helper_dispatch_id(RuntimeHelper::AllocObject);
    let store = runtime_helper_dispatch_id(RuntimeHelper::StoreRootReference);
    assert!(ops.contains("HelperCall"), "allocation must be a helper call: {ops}");
    assert!(
        ops.contains(&format!("helper: {alloc}")),
        "and it must be the canonical allocation helper: {ops}"
    );
    assert!(
        ops.contains(&format!("helper: {store}")),
        "the barrier must be the canonical reference-store helper: {ops}"
    );
    assert!(ops.contains("Safepoint"), "the explicit safepoint must survive: {ops}");
    assert!(!ops.contains("Alloc {"), "a GC object is never a stack slot: {ops}");
}

// ---------------------------------------------------------------------------
// 2. Admission parity.
// ---------------------------------------------------------------------------

#[test]
fn both_backends_admit_the_same_gc_ops() {
    let mssa = gc_ops_mssa();
    let cl = compile_cranelift(&mssa);
    let llvm = build_llvm(&mssa, "jx-gcops-admit");
    let _ = install_llvm(&llvm.object, "jx-gcops-admit", 301);
    assert!(cl.code_bytes > 0, "cranelift must emit code for the GC ops");
    assert!(!llvm.object.is_empty(), "llvm must emit an object for the GC ops");
}

#[test]
fn both_backends_import_the_same_gc_symbols() {
    let mssa = gc_ops_mssa();
    let cl = compile_cranelift(&mssa);
    let llvm = build_llvm(&mssa, "jx-gcops-imports");
    let cl_imports = extract_undefined_symbols(&cl.object).expect("cranelift object is ELF64");
    let llvm_imports =
        llvm_undefined_symbols(&llvm.object).expect("llvm object is ELF64");
    for sym in [
        "jx_rt_alloc_object",
        "jx_rt_store_root_reference",
        "jx_safepoint",
    ] {
        assert!(
            cl_imports.iter().any(|s| s.as_str() == sym),
            "cranelift object must import {sym}; got {cl_imports:?}"
        );
        assert!(
            llvm_imports.iter().any(|s| s.as_str() == sym),
            "llvm object must import {sym}; got {llvm_imports:?}"
        );
    }
    // The GC symbols each backend needs are the same set: neither may need a
    // symbol the other does not.
    let gc_of = |imports: &[String]| -> Vec<String> {
        let mut v: Vec<String> = imports
            .iter()
            .filter(|s| s.starts_with("jx_rt_") || s.as_str() == "jx_safepoint")
            .cloned()
            .collect();
        v.sort();
        v
    };
    assert_eq!(
        gc_of(&cl_imports),
        gc_of(&llvm_imports),
        "both backends must reach for the same runtime symbols"
    );
}

// ---------------------------------------------------------------------------
// 3. Safepoint / stack-map parity.
// ---------------------------------------------------------------------------

#[test]
fn both_backends_capture_the_same_safepoint_shape() {
    // The MSSA the shared builder produced, with the shared safepoint
    // analysis run over it so the artifact stack maps carry their GC refs.
    let mut mssa = gc_ops_mssa();
    mssa.emit_safepoints();

    let mut cl_builder = CraneliftBuilder::new("jx_cl_gcops");
    cl_builder.build_function(&mssa).expect("cranelift IR build");
    cl_builder
        .verify_machine_map_coverage(&mssa)
        .expect("cranelift C4 coverage");
    let cl_maps = cl_builder.native_stack_maps(&mssa);

    let llvm = build_llvm(&mssa, "jx-gcops-maps");

    // Three safepoints: one per helper call site (the call site IS a
    // safepoint) plus the explicit `GcSafepoint`.
    assert_eq!(cl_maps.len(), 3, "cranelift: 2 call sites + 1 explicit safepoint");
    assert_eq!(llvm.maps.len(), 3, "llvm: 2 call sites + 1 explicit safepoint");
    assert_eq!(
        stack_map_shape(&cl_maps),
        stack_map_shape(&llvm.maps),
        "both backends must project the same stack maps"
    );
    // The explicit safepoint's map must root the allocated object: it is a
    // pointer-typed value live across the safepoint.
    let rooted = cl_maps
        .iter()
        .chain(llvm.maps.iter())
        .any(|m| !m.live_gc_refs.is_empty());
    assert!(rooted, "the allocated root must appear in a stack map");
}

#[test]
fn cranelift_captures_a_machine_map_at_the_safepoint() {
    let mssa = gc_ops_mssa();
    let mut builder = CraneliftBuilder::new("jx_cl_gcops_map");
    builder.build_function(&mssa).expect("cranelift IR build");
    builder
        .verify_machine_map_coverage(&mssa)
        .expect("C4 coverage");
    let maps = builder.safepoint_maps();
    assert_eq!(maps.len(), 3, "one map per call site plus the explicit safepoint");
    // Every map captured AFTER the allocation covers the allocated root: it
    // is live from the allocation to the return. The allocation's own call
    // site cannot cover it — the value does not exist until the call
    // returns, which is exactly why the LLVM backend excludes it too.
    let after_alloc = &maps[1..];
    let alloc_live = after_alloc
        .iter()
        .all(|m| m.entries.iter().any(|(v, _)| *v == ALLOC_RESULT));
    assert!(alloc_live, "the allocated root must be in every later map");
    // Each helper call site also roots its argument block, under the
    // reserved synthetic id both backends share.
    let block_root = jx_ir::backend::cranelift::builder::HELPER_BLOCK_ROOT;
    let block_rooted = maps
        .iter()
        .filter(|m| m.entries.iter().any(|(v, _)| *v == block_root))
        .count();
    assert_eq!(block_rooted, 2, "both helper call sites root their argument block");
}

// ---------------------------------------------------------------------------
// 4. Adversarial refusals — identical on both backends.
// ---------------------------------------------------------------------------

/// A one-instruction function whose single op is `helper(args)`.
fn helper_call_mssa(helper: u32, args: Vec<MValueId>, ret: MType) -> MssaFunction {
    let mut f = MssaFunction::new(ret);
    for (i, ty) in [(0u32, MType::I64), (1, MType::I64), (2, MType::Ptr)] {
        if args.len() > i as usize {
            f.params.push((MValueId(100 + i), ty));
        }
    }
    let b0 = f.entry;
    let id = f.add_inst(b0, MOp::HelperCall { helper, args, ret }, ret);
    // A void helper defines nothing, so the return carries no value.
    let ret_val = if ret == MType::Void {
        None
    } else {
        Some(MValueId(id.0))
    };
    f.add_inst(b0, MOp::Ret { val: ret_val }, MType::Void);
    f
}

fn cranelift_refuses(mssa: &MssaFunction) -> Option<String> {
    let mut builder = CraneliftBuilder::new("jx_cl_refuse");
    builder.build_function(mssa).err()
}

fn llvm_refuses(mssa: &MssaFunction) -> Option<String> {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_llvm_refuse");
    builder.build_function(mssa).err()
}

/// Both backends must reach the same verdict, and the Cranelift message must
/// name the same reason the LLVM one does.
fn assert_same_refusal(label: &str, mssa: &MssaFunction, needle: &str) {
    let cl = cranelift_refuses(mssa);
    let llvm = llvm_refuses(mssa);
    assert!(
        cl.is_some() && llvm.is_some(),
        "{label}: both backends must decline; cranelift={cl:?} llvm={llvm:?}"
    );
    let cl = cl.unwrap();
    let llvm = llvm.unwrap();
    assert!(
        cl.contains(needle),
        "{label}: cranelift refusal must name the reason ({needle}): {cl}"
    );
    assert!(
        llvm.contains(needle),
        "{label}: llvm refusal must name the same reason ({needle}): {llvm}"
    );
}

#[test]
fn an_unknown_helper_id_is_refused_by_both_backends() {
    let mssa = helper_call_mssa(0x8000_0fff, vec![], MType::I64);
    assert_same_refusal("unknown helper id", &mssa, "no table row");
}

#[test]
fn a_narrow_alloc_call_is_refused_by_both_backends() {
    // `AllocObject` pins two fixed slots; one is a caller bug, not a
    // convention, so the exact-arity check must fire on both backends.
    let alloc = runtime_helper_dispatch_id(RuntimeHelper::AllocObject);
    let mssa = helper_call_mssa(alloc, vec![MValueId(100)], MType::Ptr);
    assert_same_refusal(
        "narrow alloc",
        &mssa,
        "wire encoding specifies 2 fixed argument slots, got 1",
    );
}

#[test]
fn a_wide_alloc_call_is_refused_by_both_backends() {
    // `AllocObject` is NOT variadic: a third slot cannot be smuggled in as a
    // tail, so a wider call is refused rather than silently truncated.
    let alloc = runtime_helper_dispatch_id(RuntimeHelper::AllocObject);
    let mssa = helper_call_mssa(
        alloc,
        vec![MValueId(100), MValueId(101), MValueId(102)],
        MType::Ptr,
    );
    assert_same_refusal(
        "wide alloc",
        &mssa,
        "wire encoding specifies 2 argument slots, got 3",
    );
}

#[test]
fn a_narrow_barrier_call_is_refused_by_both_backends() {
    // The barrier's three slots (owner, slot index, child root) are all Raw.
    let store = runtime_helper_dispatch_id(RuntimeHelper::StoreRootReference);
    let mssa = helper_call_mssa(store, vec![MValueId(100), MValueId(101)], MType::Void);
    assert_same_refusal(
        "narrow barrier",
        &mssa,
        "wire encoding specifies 3 fixed argument slots, got 2",
    );
}

#[test]
fn an_untaggable_slot_is_refused_by_both_backends() {
    // `StoreRootScalar`'s third slot is a TAGGED JS value. A pointer has no
    // wire tag, so the call must be refused rather than encoded under a tag
    // it does not have — the fail-closed floor both backends share.
    let store = runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar);
    let mssa = helper_call_mssa(
        store,
        vec![MValueId(100), MValueId(101), MValueId(102)],
        MType::Void,
    );
    assert_same_refusal(
        "untaggable slot",
        &mssa,
        "is a tagged JS value but its machine type has no wire tag",
    );
}

#[test]
fn the_gc_ops_themselves_are_never_refused() {
    // The positive control for the refusals above: the canonical GC ops
    // carry exactly the arity and kinds their table rows pin, so neither
    // backend may decline them.
    let mssa = gc_ops_mssa();
    assert!(cranelift_refuses(&mssa).is_none(), "cranelift must admit the GC ops");
    assert!(llvm_refuses(&mssa).is_none(), "llvm must admit the GC ops");
}
// ---------------------------------------------------------------------------
// 5. Behavioural parity: the same GC ops, executed on both backends.
// ---------------------------------------------------------------------------

/// One rel32 call site, normalised across the two backends' relocation
/// structs (they are distinct types describing the same thing).
#[derive(Debug, Clone)]
struct Reloc {
    offset: u64,
    symbol: String,
    addend: i64,
}

/// An installed native image plus everything needed to call into it.
struct ExecImage {
    installed: InstalledVariant,
    entry: usize,
    relocs: Vec<Reloc>,
    bridge: Option<FarCallBridge>,
    _dir: PathBuf,
}

impl ExecImage {
    fn entry(&self) -> *const u8 {
        assert!(self.entry < self.installed.code_size, "entry outside the image");
        unsafe { self.installed.code_ptr.add(self.entry) }
    }

    /// Resolve every external and write its rel32. `extra` is consulted first
    /// (test-owned symbols such as the safepoint poll stub), then the declared
    /// runtime-helper table. An unresolved external is an error, never a
    /// silently-zeroed call site.
    fn patch(&mut self, extra: &[(&str, usize)]) -> Result<usize, String> {
        let mut patches: Vec<ResolvedExternal> = Vec::with_capacity(self.relocs.len());
        for r in &self.relocs {
            let addr = extra
                .iter()
                .find(|(name, _)| *name == r.symbol)
                .map(|(_, a)| *a)
                .or_else(|| resolve_runtime_symbol(&r.symbol))
                .ok_or_else(|| format!("unresolved external symbol {}", r.symbol))?;
            patches.push(ResolvedExternal { offset: r.offset, addend: r.addend, target: addr });
        }
        let count = patches.len();
        self.bridge = Some(patch_externals_with_bridge(
            self.installed.code_ptr,
            self.installed.code_size,
            &patches,
        )?);
        Ok(count)
    }

    /// The symbols this image imports, for the parity assertion.
    fn imports(&self) -> Vec<String> {
        let mut v: Vec<String> = self.relocs.iter().map(|r| r.symbol.clone()).collect();
        v.sort();
        v.dedup();
        v
    }
}

/// Install one linked image through the same W^X path both backends use.
fn install(code: Vec<u8>, tag: &str, func_id: u32) -> (InstalledVariant, PathBuf) {
    let variant = NativeVariant {
        func_id,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures { arch: "x86_64".into(), features: vec![] },
        abi_fingerprint: [0u8; 32],
        code,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!("{tag}-gcops-exec-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir.clone()).unwrap();
    (install_native_variant(&variant, &cache).expect("install"), dir)
}

/// Compile the GC-op MSSA through Cranelift, leaving its externals unresolved.
fn exec_cranelift(mssa: &MssaFunction) -> ExecImage {
    let mut builder = CraneliftBuilder::new("jx_cl_gcops_exec");
    builder.build_function(mssa).expect("cranelift IR build");
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::Aggressive).expect("pipeline");
    let isa = pipeline.isa().expect("isa");
    builder.verify_with(&*isa).expect("cranelift verifier");
    builder.verify_machine_map_coverage(mssa).expect("cranelift C4 coverage");
    let emitter = CraneliftEmitter::new(isa, "jx_cl_gcops_exec").expect("emitter");
    let symbol = builder.entry_symbol().to_string();
    let emitted = emitter.compile(&builder, mssa).expect("emit");
    let linked = cl_link(&emitted.code, &symbol).expect("link");
    let relocs = linked
        .externals
        .iter()
        .map(|r| Reloc { offset: r.offset, symbol: r.symbol.clone(), addend: r.addend })
        .collect();
    let (installed, dir) = install(linked.image, "jx-cl", 311);
    ExecImage { installed, entry: linked.entry as usize, relocs, bridge: None, _dir: dir }
}

/// Compile the GC-op MSSA through LLVM, leaving its externals unresolved.
fn exec_llvm(mssa: &MssaFunction) -> ExecImage {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_llvm_gcops_exec");
    builder.build_function(mssa).expect("LLVM IR build");
    builder.verify_machine_map_coverage(mssa).expect("LLVM C4 coverage");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");
    let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("emit");
    let linked = link_text_image(&obj.code, "jx_func_0").expect("link");
    let relocs = linked
        .externals
        .iter()
        .map(|r| Reloc { offset: r.offset, symbol: r.symbol.clone(), addend: r.addend })
        .collect();
    let (installed, dir) = install(linked.image, "jx-llvm", 312);
    ExecImage { installed, entry: linked.entry as usize, relocs, bridge: None, _dir: dir }
}

/// A heap configured so allocation genuinely collects: a 64 KB nursery,
/// promotion after one survival, every threshold at its minimum — the same
/// configuration the canonical owner's own moving-GC tests use.
fn native_heap() -> NativeHeap {
    NativeHeap::with_config(jx_ir::gc::generational::GcConfig {
        nursery_size: 1 << 16,
        old_gen_size: 1 << 20,
        promotion_threshold: 1,
        allocation_threshold: 0,
        major_threshold: 0,
        compaction_threshold: 0.0,
        ..Default::default()
    })
}

/// `(scalar: non-reference, next: reference)` — the ordinary shape the
/// canonical owner's own tests use.
fn ordinary_shape(heap: &mut NativeHeap) -> u32 {
    heap.define_shape("Ordinary", &[("scalar", false), ("next", true)]).0
}

/// A host-side no-op standing in for the GC poll. The real poll is provided
/// by the host at integration time; what matters here is that the safepoint
/// call site exists, is patched, and is survived.
extern "C" fn poll_noop(_id: i64) {}

/// The default `jx_trap` target for a unit that must NOT trap: reaching it is
/// a test bug, so it says so on stderr and aborts rather than falling through
/// into the `unreachable` that follows the call.
extern "C" fn trap_unreachable(trap_id: i64) {
    let msg = format!("native GC-op unit trapped with {trap_id:#x}; this test expected no trap\n");
    unsafe { libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len()) };
    unsafe { libc::abort() };
}

/// The executable shape of the three GC ops: allocate an ordinary object,
/// write a scalar into slot 0, run the WRITE BARRIER to store the object into
/// its own reference slot 1, take an explicit safepoint, then read slot 0 back.
///
/// The barrier is the load-bearing part: `StoreRootReference` is the op whose
/// elision would be silent, so a backend that dropped it would still return
/// 42 while leaving slot 1 un-written. The host-side check below catches that.
fn gc_ops_exec_mssa(shape: u32) -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let e = f.entry;
    let shape_v = MValueId(f.add_inst(e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(i64::from(shape)) }, MType::I64).0);
    let count_v = MValueId(f.add_inst(e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(2) }, MType::I64).0);
    let root = MValueId(f.add_inst(
        e,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::AllocObject),
            args: vec![shape_v, count_v],
            ret: MType::I64,
        },
        MType::I64,
    )
    .0);
    let idx0 = MValueId(f.add_inst(e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64).0);
    let idx1 = MValueId(f.add_inst(e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64).0);
    let val42 = MValueId(f.add_inst(e, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64).0);
    // A scalar store first, so the object has a non-reference field to read.
    let _ = f.add_inst(
        e,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::StoreRootScalar),
            args: vec![root, idx0, val42],
            ret: MType::Void,
        },
        MType::Void,
    );
    // The barrier: the object becomes its own child. Slot 1 is a reference
    // field, so this store must carry the write barrier.
    let _ = f.add_inst(
        e,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::StoreRootReference),
            args: vec![root, idx1, root],
            ret: MType::Void,
        },
        MType::Void,
    );
    // The explicit safepoint, naming the root set it must publish.
    let _ = f.add_inst(e, MOp::Safepoint { id: 1 }, MType::Void);
    let read = MValueId(f.add_inst(
        e,
        MOp::HelperCall {
            helper: runtime_helper_dispatch_id(RuntimeHelper::ReadRootSlot),
            args: vec![root, idx0],
            ret: MType::I64,
        },
        MType::I64,
    )
    .0);
    f.add_inst(e, MOp::Ret { val: Some(read) }, MType::Void);
    f
}

/// Run one backend's image of the GC-op unit and return what it read back.
fn run_gc_ops(image: &mut ExecImage) -> i64 {
    let patched = image
        .patch(&[
            ("jx_safepoint", poll_noop as *const () as usize),
            ("jx_trap", trap_unreachable as *const () as usize),
        ])
        .expect("every GC-op symbol must resolve");
    assert!(patched >= 4, "alloc + 2 stores + read are four helper calls, patched {patched}");
    let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(image.entry()) };
    f()
}

#[test]
fn both_backends_execute_the_gc_ops_identically() {
    let mut heap = native_heap();
    let shape = ordinary_shape(&mut heap);
    let mssa = gc_ops_exec_mssa(shape);

    // --- Cranelift ---
    let mut cl = exec_cranelift(&mssa);
    // Inside the scope only the unit runs and the root is read out: the
    // scope guard holds the heap mutably, so the independent slot checks
    // happen after it is dropped, exactly as `tests/metal_objects.rs` does.
    let (cl_observed, cl_object) = {
        let guard = NativeRuntimeScope::enter(&mut heap).expect("cranelift scope");
        let observed = run_gc_ops(&mut cl);
        let object = NativeRuntimeScope::host_object_of(1)
            .unwrap_or_else(|| panic!("cranelift: the allocated root must resolve inside the scope"));
        drop(guard);
        (observed, object)
    };
    // Independent check through the canonical owner's own public API: the
    // barrier really wrote slot 1, and slot 0 really holds 42.
    {
        let handle = heap.pin_native_object(cl_object);
        match heap.load_native_slot(handle, 0) {
            NativeField::Bits(bits) => assert_eq!(bits, 42, "cranelift: slot 0 must hold 42"),
            other => panic!("cranelift: slot 0 is a reference slot, got {other:?}"),
        }
        match heap.load_native_slot(handle, 1) {
            NativeField::Reference(child) => {
                let child_obj = heap
                    .resolve_native_handle(child)
                    .unwrap_or_else(|| panic!("cranelift: the barrier's child must resolve"));
                assert_eq!(
                    child_obj.as_ptr() as usize,
                    cl_object.as_ptr() as usize,
                    "cranelift: the write barrier must have stored the object into slot 1"
                );
            }
            other => panic!("cranelift: slot 1 must be a reference, got {other:?}"),
        }
    }

    // --- LLVM, same MSSA, same heap configuration ---
    let mut heap2 = native_heap();
    let shape2 = ordinary_shape(&mut heap2);
    assert_eq!(shape, shape2, "both runs must use the same shape id");
    let mut llvm = exec_llvm(&mssa);
    let (llvm_observed, llvm_object) = {
        let guard = NativeRuntimeScope::enter(&mut heap2).expect("llvm scope");
        let observed = run_gc_ops(&mut llvm);
        let object = NativeRuntimeScope::host_object_of(1)
            .unwrap_or_else(|| panic!("llvm: the allocated root must resolve inside the scope"));
        drop(guard);
        (observed, object)
    };
    {
        let handle = heap2.pin_native_object(llvm_object);
        match heap2.load_native_slot(handle, 0) {
            NativeField::Bits(bits) => assert_eq!(bits, 42, "llvm: slot 0 must hold 42"),
            other => panic!("llvm: slot 0 is a reference slot, got {other:?}"),
        }
        match heap2.load_native_slot(handle, 1) {
            NativeField::Reference(child) => {
                let child_obj = heap2
                    .resolve_native_handle(child)
                    .unwrap_or_else(|| panic!("llvm: the barrier's child must resolve"));
                assert_eq!(
                    child_obj.as_ptr() as usize,
                    llvm_object.as_ptr() as usize,
                    "llvm: the write barrier must have stored the object into slot 1"
                );
            }
            other => panic!("llvm: slot 1 must be a reference, got {other:?}"),
        }
    }

    assert_eq!(
        cl_observed, llvm_observed,
        "both backends must read back the same word from the object they allocated"
    );
    assert_eq!(cl_observed, 42, "the value read back must be the one stored");

    // And both reach for exactly the same symbols.
    assert_eq!(cl.imports(), llvm.imports(), "both backends import the same symbols");
    for sym in [
        "jx_rt_alloc_object",
        "jx_rt_store_root_reference",
        "jx_safepoint",
    ] {
        assert!(
            cl.imports().iter().any(|s| s == sym),
            "cranelift image must call {sym}; got {:?}",
            cl.imports()
        );
    }
}
