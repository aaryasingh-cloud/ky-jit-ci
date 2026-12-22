//! Variadic runtime-helper wire parity on the **Cranelift** backend.
//!
//! The callvar round made the LLVM lowering admit `jx_rt_call`'s variadic
//! tail: `metal_dispatch::helper_wire_arity` reports `CallFunction` as
//! `(2, true)`, so a call of any width at or above the two fixed slots is
//! admitted, with the tail carried by an argc/args-pointer header and a
//! separate buffer rather than by block slots. Cranelift used to compare the
//! call's width against the *fixed* slots and refuse — a fail-closed floor,
//! but a floor the other backend no longer has, which meant the same wire
//! form was admitted by one backend and declined by the other.
//!
//! This suite pins the parity:
//!
//! * **A — the wire forms LLVM admits are admitted here too.** Tail widths
//!   0/1/3/7/8, the two-slot header after the fixed slots, the tail buffer
//!   sized from the call site's arity, and the buffer as a second precise
//!   safepoint root (a variadic tail holds tagged JS words in the frame, so a
//!   moving collection must be able to find them).
//! * **B — the refusals are the same refusals.** A call shorter than the
//!   fixed slots, a wider call to a non-variadic helper, and a helper whose
//!   wire encoding is not pinned all decline at compile time, with the same
//!   message the LLVM lowering produces.
//! * **C — cross-backend differential.** One MSSA unit through both backends:
//!   both admit it, both call `jx_rt_call`, both root the same two frame
//!   allocations, and both decline the same malformed units identically.
//!
//! Nothing here weakens verification: the Cranelift IR verifier and the C4
//! machine-map coverage check run on every unit before any assertion reads
//! its IR, exactly as they do for every other shape.
//!
//! Feature-gated on BOTH backends: the differential half needs the other side
//! to compare against.

#![cfg(all(feature = "llvm-backend", feature = "cranelift-backend"))]

use jx_ir::backend::cranelift::builder::{HELPER_BLOCK_ROOT, HELPER_TAIL_ROOT};
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::CraneliftBuilder;
use inkwell::values::AnyValue;
use jx_ir::backend::llvm::LlvmBuilder;
use jx_ir::backend::metal_dispatch::{
    helper_wire_arity, runtime_helper_dispatch_id, RuntimeHelper, RUNTIME_HELPER_MAX_ARGS,
};
use jx_ir::backend::mssa::{ConstImm, MOp, MType, MValueId, MssaFunction};

// ---------------------------------------------------------------------------
// Shapes — one unit per tail width, identical for both backends.
// ---------------------------------------------------------------------------

/// `callee = p0; this = p1; <tail args>; _ = jx_rt_call(callee, this, tail...); return _`.
///
/// The result is returned rather than dropped so the ok path stays live: the
/// status dispatch, the result load and the tag check are all part of what a
/// variadic call site emits.
fn call_unit(tail: usize) -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    for i in 0..(2 + tail) as u32 {
        f.params.push((MValueId(100 + i), MType::I64));
    }
    let args: Vec<MValueId> = (0..(2 + tail) as u32).map(|i| MValueId(100 + i)).collect();
    let helper = runtime_helper_dispatch_id(RuntimeHelper::CallFunction);
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall { helper, args, ret: MType::I64 },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// The same unit with the tail arguments replaced by constants, so the wire
/// tags come from `iconst`s rather than from parameters.
fn call_unit_consts(tail: usize) -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let callee = f.add_inst(
        f.entry,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) },
        MType::I64,
    );
    let this = f.add_inst(
        f.entry,
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) },
        MType::I64,
    );
    let mut args = vec![MValueId(callee.0), MValueId(this.0)];
    for i in 0..tail as i64 {
        let v = f.add_inst(
            f.entry,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(100 + i) },
            MType::I64,
        );
        args.push(MValueId(v.0));
    }
    let helper = runtime_helper_dispatch_id(RuntimeHelper::CallFunction);
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall { helper, args, ret: MType::I64 },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// A call to a NON-variadic helper (`AllocObject` pins two raw slots) with one
/// slot too many.
fn too_wide_for_fixed_helper() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    for i in 0..3u32 {
        f.params.push((MValueId(100 + i), MType::I64));
    }
    let args: Vec<MValueId> = (0..3u32).map(|i| MValueId(100 + i)).collect();
    let helper = runtime_helper_dispatch_id(RuntimeHelper::AllocObject);
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall { helper, args, ret: MType::I64 },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// A call with FEWER slots than the two the variadic row pins.
fn short_call() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(100), MType::I64));
    let helper = runtime_helper_dispatch_id(RuntimeHelper::CallFunction);
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall { helper, args: vec![MValueId(100)], ret: MType::I64 },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// A call to a helper whose wire encoding is not pinned at all.
fn unpinned_helper() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(100), MType::I64));
    f.params.push((MValueId(101), MType::I64));
    let helper = runtime_helper_dispatch_id(RuntimeHelper::GetProperty);
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall {
            helper,
            args: vec![MValueId(100), MValueId(101)],
            ret: MType::I64,
        },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

/// A dispatch id with no table row.
fn unknown_helper() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let call = f.add_inst(
        f.entry,
        MOp::HelperCall { helper: 0x8000_0fff, args: vec![], ret: MType::I64 },
        MType::I64,
    );
    f.add_inst(f.entry, MOp::Ret { val: Some(MValueId(call.0)) }, MType::Void);
    f
}

// ---------------------------------------------------------------------------
// Lowering helpers
// ---------------------------------------------------------------------------

/// Lower `mssa` through Cranelift, verify it, and return `(clif, externs)`.
///
/// The Cranelift IR verifier and the C4 machine-map coverage check both run
/// here, so reaching a caller at all asserts them.
fn clif_of(mssa: &MssaFunction) -> (String, Vec<String>) {
    let mut builder = CraneliftBuilder::new("jx_cl_call");
    builder
        .build_function(mssa)
        .unwrap_or_else(|e| panic!("MSSA → Cranelift IR must build: {e}"));
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::None).expect("isa");
    let isa = pipeline.isa().expect("isa handle");
    builder
        .verify_with(&*isa)
        .expect("the Cranelift verifier must accept the built IR");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("C4 machine-map coverage");
    let externs = builder.extern_symbols().to_vec();
    (builder.clif_text(), externs)
}

/// Lower `mssa` through Cranelift and return the builder, for map assertions.
fn built(mssa: &MssaFunction) -> CraneliftBuilder {
    let mut builder = CraneliftBuilder::new("jx_cl_call");
    builder
        .build_function(mssa)
        .unwrap_or_else(|e| panic!("MSSA → Cranelift IR must build: {e}"));
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::None).expect("isa");
    let isa = pipeline.isa().expect("isa handle");
    builder
        .verify_with(&*isa)
        .expect("the Cranelift verifier must accept the built IR");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("C4 machine-map coverage");
    builder
}

/// Lower `mssa` through LLVM and return `(function IR, module IR)`.
fn llvm_of(mssa: &MssaFunction) -> (String, String) {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_llvm_call");
    let func = builder
        .build_function(mssa)
        .unwrap_or_else(|e| panic!("MSSA → LLVM IR must build: {e}"));
    let text = func.print_to_string().to_str().unwrap().to_string();
    let module = builder.module().print_to_string().to_str().unwrap().to_string();
    (text, module)
}

/// Lower `mssa` through LLVM and return the builder, for map assertions.
fn llvm_built<'ctx>(context: &'ctx inkwell::context::Context, mssa: &MssaFunction) -> LlvmBuilder<'ctx> {
    let mut builder = LlvmBuilder::new(context, "jx_llvm_call");
    builder
        .build_function(mssa)
        .unwrap_or_else(|e| panic!("MSSA → LLVM IR must build: {e}"));
    builder
}

/// Every byte offset a `store` in the rendered CLIF writes to.
///
/// Cranelift renders a store as `store <value>, <address>+<off>  ; comment`,
/// so the offset is the `+`-suffixed integer on the address operand (absent
/// means 0). This is how the header layout is observed without trusting a
/// private field: the block's slot 2 (offset 16) must carry `argc` and slot 3
/// (offset 24) the buffer pointer.
fn store_offsets(clif: &str) -> Vec<i64> {
    clif.lines()
        .filter_map(|l| {
            let t = l.trim();
            if !t.starts_with("store") {
                return None;
            }
            // Drop the trailing `; vN = …` value comment.
            let body = t.split(';').next().unwrap_or(t);
            // The last operand is the address: `v2+16`.
            let addr = body.rsplit(',').next()?.trim();
            let off = match addr.rsplit_once('+') {
                Some((_, o)) => o.trim(),
                None => "0",
            };
            off.parse::<i64>().ok()
        })
        .collect()
}

/// The declared size of every explicit stack slot in the rendered CLIF.
fn slot_sizes(clif: &str) -> Vec<u64> {
    clif.lines()
        .filter_map(|l| {
            let t = l.trim();
            let rest = t.strip_prefix("ss")?;
            // `ss0 = explicit_slot 136, align = 8`
            let body = rest.split_once("= explicit_slot ")?;
            let _ = body.0;
            let size = body.1.split(',').next()?;
            size.trim().parse::<u64>().ok()
        })
        .collect()
}

/// How many `stack_addr` instructions the rendered CLIF carries.
fn stack_addr_count(clif: &str) -> usize {
    clif.lines()
        .filter(|l| l.trim_start().contains("stack_addr"))
        .count()
}

fn imports(externs: &[String], symbol: &str) -> bool {
    externs.iter().any(|s| s == symbol)
}

// ---------------------------------------------------------------------------
// A — the wire forms the LLVM backend admits are admitted here too
// ---------------------------------------------------------------------------

/// The row really is variadic: this suite is only meaningful if
/// `helper_wire_arity` still says so.
#[test]
fn a_the_call_row_is_variadic() {
    let (fixed, variadic) = helper_wire_arity(RuntimeHelper::CallFunction).expect("the row exists");
    assert_eq!(fixed, 2, "callee + this are the fixed slots");
    assert!(variadic, "the call's arguments form the tail");
}

/// Every tail width the header can express is admitted, and the emitted IR
/// carries the header and a buffer sized from the call site's arity.
///
/// The widths cover the whole interesting range: zero (the empty tail — a null
/// pointer, no buffer at all), one, three, seven and eight. Eight is the
/// load-bearing one: ten total slots is more than the
/// `RUNTIME_HELPER_MAX_ARGS`-slot block holds, so before the header
/// convention this call could not be encoded at all and the unit was refused
/// with a capacity error. Now it compiles, and the tail rides in its own
/// buffer.
#[test]
fn a_every_tail_width_is_admitted_with_the_header_and_buffer() {
    for tail in [0usize, 1, 3, 7, 8] {
        let mssa = call_unit(tail);
        let (clif, externs) = clif_of(&mssa);

        assert!(
            imports(&externs, "jx_rt_call"),
            "tail {tail}: the call must reach the declared shim, got {externs:?}"
        );

        // The block is one 136-byte slot; a non-empty tail adds one more,
        // sized `2 * tail` words.
        let sizes = slot_sizes(&clif);
        assert_eq!(
            sizes,
            if tail == 0 {
                vec![136]
            } else {
                vec![136, (2 * tail * 8) as u64]
            },
            "tail {tail}: the block plus a tail buffer of the call site's arity, got {sizes:?}"
        );
        assert_eq!(
            stack_addr_count(&clif),
            if tail == 0 { 1 } else { 2 },
            "tail {tail}: one address for the block, one for the buffer, got:\n{clif}"
        );

        // The header: slot 2 carries the tail's argc, slot 3 the buffer
        // address. Both are past the two fixed slots, at word offsets 16 and
        // 24.
        let offsets = store_offsets(&clif);
        for want in [16i64, 24] {
            assert!(
                offsets.contains(&want),
                "tail {tail}: the header slot at offset {want} must be written, got {offsets:?}"
            );
        }
        // The block's own `argc` field (offset 96) reports the slots the block
        // carries — the two fixed slots plus the two-slot header — not the
        // call's width.
        assert!(
            offsets.contains(&96),
            "tail {tail}: the block's argc field must be written, got {offsets:?}"
        );
    }
}

/// An empty tail allocates nothing and encodes a null pointer.
///
/// The shim's header check is `argc > 0 ⇒ args_ptr != 0`: a dangling non-null
/// pointer would make a zero-argument call look like a malformed one, so the
/// well-formed encoding of "no arguments" is a null pointer.
#[test]
fn a_an_empty_tail_encodes_a_null_pointer_and_no_buffer() {
    let mssa = call_unit(0);
    let (clif, _) = clif_of(&mssa);

    assert_eq!(slot_sizes(&clif), vec![136], "an empty tail allocates nothing:\n{clif}");
    assert_eq!(stack_addr_count(&clif), 1, "only the block has an address:\n{clif}");
    // The header is still present: `argc = 0` and a null pointer, which is a
    // well-formed empty tail rather than an absent one.
    let offsets = store_offsets(&clif);
    for want in [16i64, 24, 96] {
        assert!(
            offsets.contains(&want),
            "the empty tail's header must still be written, got {offsets:?}"
        );
    }
    assert!(clif.contains("iconst.i64 0"), "the null pointer is a zero word:\n{clif}");
}

/// A non-empty tail's buffer is a second precise safepoint root.
///
/// The buffer holds tagged JS words in this frame, so a collection that moves
/// them must be able to find them. Recording the buffer's base address under
/// its own reserved id — not a PC-SSA value, so no value can collide with it —
/// is what makes the frame's root set complete.
#[test]
fn a_the_tail_buffer_is_a_precise_safepoint_root() {
    for tail in [0usize, 1, 8] {
        let mssa = call_unit(tail);
        let builder = built(&mssa);
        assert_eq!(builder.safepoint_maps().len(), 1, "one safepoint per call site");
        let map = &builder.safepoint_maps()[0];
        let ids: Vec<MValueId> = map.entries.iter().map(|(v, _)| *v).collect();
        assert!(
            ids.contains(&HELPER_BLOCK_ROOT),
            "tail {tail}: the argument block must be a precise root, got {ids:?}"
        );
        if tail == 0 {
            assert!(
                !ids.contains(&HELPER_TAIL_ROOT),
                "tail {tail}: an empty tail has no buffer to root, got {ids:?}"
            );
        } else {
            assert!(
                ids.contains(&HELPER_TAIL_ROOT),
                "tail {tail}: the tail buffer must be a precise root, got {ids:?}"
            );
        }
    }
}

/// Constant tail arguments are encoded under the tag their machine type
/// pins, exactly as the fixed slots are.
#[test]
fn a_constant_tail_arguments_carry_their_wire_tags() {
    let mssa = call_unit_consts(3);
    let (clif, externs) = clif_of(&mssa);
    assert!(imports(&externs, "jx_rt_call"), "got {externs:?}");
    // Three tail words at buffer offsets 0/8/16 and their tags at 24/32/40 —
    // `words[0..n]` then `tags[0..n]`, the layout the pointer alone describes.
    let offsets = store_offsets(&clif);
    for want in [0i64, 8, 16, 24, 32, 40] {
        assert!(
            offsets.contains(&want),
            "the tail buffer must carry word and tag per argument, got {offsets:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// B — the refusals are the same refusals
// ---------------------------------------------------------------------------

/// A call with FEWER slots than the two the encoding pins is refused at
/// compile time, by both backends, with the same message.
#[test]
fn b_a_short_call_is_refused_like_llvm() {
    let mssa = short_call();
    let err = CraneliftBuilder::new("jx_cl_call")
        .build_function(&mssa)
        .expect_err("a 1-argument call must be refused at compile time");
    assert!(
        err.contains("wire encoding specifies 2 fixed argument slots, got 1"),
        "expected the short-call refusal, got: {err}"
    );
}

/// A NON-variadic helper still refuses a wider call: its encoding is a fixed
/// slice, so an extra slot has no pinned tag and no place to go.
///
/// The variadic row is the one exception, and it is tested above — the point
/// of the split is that widening one row does not widen the rest.
#[test]
fn b_a_wider_call_to_a_fixed_helper_is_refused_like_llvm() {
    let mssa = too_wide_for_fixed_helper();
    let err = CraneliftBuilder::new("jx_cl_call")
        .build_function(&mssa)
        .expect_err("a 3-slot call to a 2-slot helper must be refused");
    assert!(
        err.contains("wire encoding specifies 2 argument slots, got 3"),
        "expected the exact-arity refusal, got: {err}"
    );
}

/// A helper whose wire encoding is not pinned declines rather than guessing a
/// tag.
#[test]
fn b_an_unpinned_helper_is_refused_like_llvm() {
    let mssa = unpinned_helper();
    let err = CraneliftBuilder::new("jx_cl_call")
        .build_function(&mssa)
        .expect_err("a helper with no pinned encoding must be refused");
    assert!(
        err.contains("no native wire encoding is specified"),
        "expected the unpinned-encoding refusal, got: {err}"
    );
}

/// A dispatch id with no table row declines rather than calling a guessed
/// symbol.
#[test]
fn b_an_unknown_helper_id_is_refused_like_llvm() {
    let mssa = unknown_helper();
    let err = CraneliftBuilder::new("jx_cl_call")
        .build_function(&mssa)
        .expect_err("an unknown dispatch id must be refused");
    assert!(err.contains("no table row"), "expected the no-row refusal, got: {err}");
}

/// Cranelift now admits what it previously refused.
///
/// This is the pin that replaces the D-group divergence in
/// `tests/metal_call.rs`: a three-slot call — two fixed slots plus a
/// one-argument tail — used to be refused here with "wire encoding specifies
/// 2 argument slots, got 3", which was the exact-arity check counting the
/// tail against the fixed slots. It now compiles, exactly as it does on the
/// LLVM side.
#[test]
fn b_a_one_argument_tail_is_no_longer_refused() {
    let mssa = call_unit(1);
    let (clif, externs) = clif_of(&mssa);
    assert!(imports(&externs, "jx_rt_call"), "got {externs:?}");
    assert_eq!(slot_sizes(&clif), vec![136, 16], "one tail word plus its tag:\n{clif}");
}

/// A tail wider than the argument BLOCK is no longer a capacity error.
///
/// `RUNTIME_HELPER_MAX_ARGS` is 6 and a seven-argument call cannot be encoded
/// in six slots no matter how the tags are arranged — which is exactly what
/// the pointer convention exists for. The block carries four slots (two fixed
/// plus the header) and the seven arguments ride in the buffer.
#[test]
fn b_a_tail_wider_than_the_block_is_no_longer_a_capacity_error() {
    let tail = RUNTIME_HELPER_MAX_ARGS + 1;
    let mssa = call_unit(tail);
    let (clif, externs) = clif_of(&mssa);
    assert!(imports(&externs, "jx_rt_call"), "got {externs:?}");
    assert_eq!(
        slot_sizes(&clif),
        vec![136, (2 * tail * 8) as u64],
        "the whole tail rides in its own buffer:\n{clif}"
    );
}

// ---------------------------------------------------------------------------
// C — cross-backend differential
// ---------------------------------------------------------------------------

/// One variadic unit through both backends: both admit it, both call
/// `jx_rt_call`, and both root the same two frame allocations.
///
/// The header layout is compared at the level both backends expose: the
/// safepoint machine map's root set. A variadic call site has exactly two
/// frame allocations the collector must find — the argument block and the tail
/// buffer — and they are recorded under the same reserved ids on both sides.
#[test]
fn c_both_backends_admit_the_same_variadic_unit() {
    for tail in [0usize, 1, 3, 8] {
        let mssa = call_unit(tail);

        // Cranelift.
        let cl = built(&mssa);
        let cl_ids: Vec<MValueId> = cl.safepoint_maps()[0].entries.iter().map(|(v, _)| *v).collect();
        assert_eq!(cl.safepoint_maps().len(), 1, "tail {tail}: one call site");
        assert!(cl_ids.contains(&HELPER_BLOCK_ROOT), "tail {tail}: cl block root");
        assert_eq!(
            cl_ids.contains(&HELPER_TAIL_ROOT),
            tail > 0,
            "tail {tail}: cl tail root exactly when there is a buffer"
        );
        assert!(
            imports(cl.extern_symbols(), "jx_rt_call"),
            "tail {tail}: cl must call the shim"
        );

        // LLVM, from the same MSSA.
        let context = inkwell::context::Context::create();
        let ll = llvm_built(&context, &mssa);
        assert_eq!(ll.safepoint_maps.len(), 1, "tail {tail}: one call site");
        let ll_ids: Vec<MValueId> =
            ll.safepoint_maps[0].entries.iter().map(|(v, _)| *v).collect();
        assert!(
            ll_ids.contains(&MValueId(u32::MAX)),
            "tail {tail}: llvm block root"
        );
        assert_eq!(
            ll_ids.contains(&MValueId(u32::MAX - 1)),
            tail > 0,
            "tail {tail}: llvm tail root exactly when there is a buffer"
        );

        // Same root set: the two synthetic ids, and nothing else synthetic.
        let cl_synth: Vec<u32> = cl_ids
            .iter()
            .filter(|v| v.0 >= u32::MAX - 1)
            .map(|v| v.0)
            .collect();
        let ll_synth: Vec<u32> = ll_ids
            .iter()
            .filter(|v| v.0 >= u32::MAX - 1)
            .map(|v| v.0)
            .collect();
        assert_eq!(
            cl_synth, ll_synth,
            "tail {tail}: both backends must root the same frame allocations"
        );
        // And the same total entry count: the live MSSA values plus the
        // synthetic roots, so neither backend dropped a live value.
        assert_eq!(
            cl_ids.len(),
            ll_ids.len(),
            "tail {tail}: both backends must cover the same live values"
        );

        // Both call the same shim.
        let (clif, _) = clif_of(&mssa);
        let (llvm_text, llvm_module) = llvm_of(&mssa);
        assert!(
            llvm_module.contains("declare i64 @jx_rt_call(ptr)"),
            "tail {tail}: llvm must declare the shim:\n{llvm_module}"
        );
        assert!(
            llvm_text.contains("call i64 @jx_rt_call(ptr"),
            "tail {tail}: llvm must call the shim:\n{llvm_text}"
        );
        assert!(
            clif.contains("stack_addr") && imports(cl.extern_symbols(), "jx_rt_call"),
            "tail {tail}: cranelift must call the shim:\n{clif}"
        );
    }
}

/// Both backends emit the tail buffer sized from the call site's arity.
///
/// The LLVM side names its alloca `rt_tail_args` and sizes it `2 * tail`
/// words; the Cranelift side declares an explicit slot of the same byte size.
/// The two are the same allocation described in two IRs.
#[test]
fn c_both_backends_size_the_tail_buffer_from_the_arity() {
    let tail = 4usize;
    let mssa = call_unit(tail);

    let (llvm_text, _) = llvm_of(&mssa);
    assert!(
        llvm_text.contains("rt_tail_args"),
        "llvm must allocate the tail buffer:\n{llvm_text}"
    );
    assert!(
        llvm_text.contains(&format!("alloca i64, i64 {}", 2 * tail)),
        "llvm must size the buffer from the call site's arity:\n{llvm_text}"
    );
    assert!(llvm_text.contains("rt_tail_argc"), "llvm header argc:\n{llvm_text}");
    assert!(llvm_text.contains("rt_tail_ptr"), "llvm header pointer:\n{llvm_text}");

    let (clif, _) = clif_of(&mssa);
    assert_eq!(
        slot_sizes(&clif),
        vec![136, (2 * tail * 8) as u64],
        "cranelift must size the buffer from the call site's arity:\n{clif}"
    );
}

/// Both backends decline the same malformed units, with the same message.
///
/// A malformed unit is one the wire encoding cannot describe: a short call, a
/// wider call to a fixed helper, an unpinned encoding, an unknown row. The
/// two backends read the same `helper_wire_arity`, so the refusals match word
/// for word — which is what makes the admission parity a property of the
/// shared table rather than of two independent checks.
#[test]
fn c_both_backends_decline_the_same_malformed_units() {
    let cases: Vec<(&str, MssaFunction)> = vec![
        ("short call", short_call()),
        ("too wide for a fixed helper", too_wide_for_fixed_helper()),
        ("unpinned encoding", unpinned_helper()),
        ("unknown dispatch id", unknown_helper()),
    ];
    for (name, mssa) in cases {
        let cl = CraneliftBuilder::new("jx_cl_call").build_function(&mssa);
        let context = inkwell::context::Context::create();
        let ll = LlvmBuilder::new(&context, "jx_llvm_call").build_function(&mssa);
        match (cl, ll) {
            (Err(cl_err), Err(ll_err)) => assert_eq!(
                cl_err, ll_err,
                "{name}: both backends must decline with the same message"
            ),
            (Ok(_), Ok(_)) => panic!("{name}: both backends must decline"),
            (cl, ll) => panic!("{name}: the backends diverged: cl={cl:?} ll={ll:?}"),
        }
    }
}

/// The block's `argc` field reports the slots the block carries, not the
/// call's width — on both backends.
///
/// A variadic call's block carries the two fixed slots plus the two-slot
/// header, so `argc` is 4 whatever the tail's length. The shim reads the real
/// arity from the header; a block that claimed the tail's length would be
/// describing slots it does not hold.
#[test]
fn c_both_backends_report_the_block_slot_count_not_the_call_width() {
    for tail in [0usize, 1, 8] {
        let mssa = call_unit(tail);
        let expected = format!("{}", 2 + 2);

        let (llvm_text, _) = llvm_of(&mssa);
        assert!(
            llvm_text.contains(&format!("store i64 {expected}, ptr %rt_argc")),
            "tail {tail}: llvm must report {expected} block slots:\n{llvm_text}"
        );

        let (clif, _) = clif_of(&mssa);
        assert!(
            clif.contains(&format!("iconst.i64 {expected}")),
            "tail {tail}: cranelift must materialise {expected} block slots:\n{clif}"
        );
        let offsets = store_offsets(&clif);
        assert!(
            offsets.contains(&96),
            "tail {tail}: cranelift must write the block's argc field:\n{clif}"
        );
    }
}

/// The pipeline runs the Cranelift verifier over the variadic unit at every
/// optimisation level: an admitted unit is not an unverified one.
#[test]
fn c_the_variadic_unit_survives_the_optimising_pipeline() {
    for opt in [CraneliftOptLevel::None, CraneliftOptLevel::Default, CraneliftOptLevel::Aggressive] {
        let mssa = call_unit(3);
        let mut builder = CraneliftBuilder::new("jx_cl_call");
        builder.build_function(&mssa).expect("build");
        let pipeline = CraneliftPipeline::new(opt).expect("isa");
        let isa = pipeline.isa().expect("isa handle");
        builder.verify_with(&*isa).expect("verifier");
        builder.verify_machine_map_coverage(&mssa).expect("coverage");
        let emitter = jx_ir::backend::cranelift::CraneliftEmitter::new(isa, "jx_cl_call")
            .expect("emitter");
        let emitted = emitter.compile(&builder, &mssa).expect("emit");
        assert!(!emitted.code.is_empty(), "{opt:?}: the object must not be empty");
    }
}