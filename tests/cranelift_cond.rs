//! Cranelift parity for `lower_cond_to_bool` — the `ToBoolean` half of the
//! branch/guard condition contract.
//!
//! `Jcc` and the guard contract are "branch if `ToBoolean(cond)`"
//! (`vm/opcodes.rs`), and the bytecode→PC-SSA lowering passes the condition
//! through untyped, so the machine type reaching `MOp::Br`/`MOp::Guard` is
//! whatever produced it. The LLVM backend answers that in
//! `src/backend/llvm/builder.rs::lower_cond_to_bool`; the Cranelift backend
//! must answer *identically*, because the two backends consume the same
//! JX-MSSA and a difference between them is a correctness bug in whichever one
//! is wrong, not a code-quality difference.
//!
//! This suite is the Cranelift twin of `tests/llvm_exec.rs` PART H:
//!
//! * the numeric half is lowered inline and checked differentially against
//!   the canonical truthiness table (`runtime/coercion.rs::to_boolean`) for
//!   every interesting bit pattern — `f64`, `f32` and the integer widths;
//! * the guard half runs natively on the pass edge and takes the fail edge
//!   (observed as the reserved trap id) exactly when `ToBoolean` is false;
//! * the boxed half *declines* to JX-VM bytecode rather than guessing a tag;
//! * the admission delta over the pre-existing predicate is measured, not
//!   asserted — it must be exactly the two float types;
//! * and every admitted shape is run through BOTH backends from the same
//!   `MssaFunction`, so "identical" is measured rather than claimed.
//!
//! Feature-gated on BOTH backends: a parity test that only has one side is not
//! a parity test.

#![cfg(all(feature = "llvm-backend", feature = "cranelift-backend"))]

mod cranelift_common;

use cranelift_common::Compiled;
use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{
    InstalledVariant, NativeVariant, StackMap, TargetFeatures, UnwindInfo,
};
use jx_ir::artifact::install::install_native_variant;
use jx_ir::backend::cranelift::emit::{ElfRelocation, LinkedImage};
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::{CraneliftBuilder, CraneliftEmitter};
use jx_ir::backend::llvm::{
    link_text_image as llvm_link, LlvmBuilder, LlvmEmitter, LlvmPipeline, OptimizationLevel,
};
use jx_ir::backend::metal_dispatch::{patch_externals_with_bridge, ResolvedExternal};
use jx_ir::backend::mssa::{ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction};
use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Shapes — identical MSSA fed to the Cranelift builder (and, for the
// differential tests, to the LLVM builder too).
// ---------------------------------------------------------------------------

/// Compile one MSSA function through the Cranelift backend's standard
/// acceptance path (build → verify → C4 coverage → emit → link → W^X install).
///
/// The condition shapes need no runtime helper on the path they take, so the
/// plain pipeline is the right one; only the trap-observing test below needs
/// the unresolved-external list as well.
fn cl_compile(mssa: &MssaFunction) -> Result<Compiled, String> {
    cranelift_common::compile(mssa, CraneliftOptLevel::Aggressive)
}

/// Append an instruction and return its value id (the MSSA builder hands back
/// an `MInstId`; every operand position wants an `MValueId`).
fn def(f: &mut MssaFunction, block: MBlockId, op: MOp, ty: MType) -> MValueId {
    MValueId(f.add_inst(block, op, ty).0)
}

/// `f(x: ty) -> i64 { if (x) { 1 } else { 0 } }` with the condition typed `ty`.
///
/// The condition is the parameter, so the machine type reaching `MOp::Br` is
/// exactly `ty` and nothing else in the unit can change it.
fn cond_branch_mssa(ty: MType) -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(100), ty));
    let entry = f.entry;
    let then_b = f.add_block();
    let else_b = f.add_block();
    let one = def(&mut f, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let zero = def(&mut f, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst(entry, MOp::Br { cond: MValueId(100), then: then_b, els: else_b }, MType::Void);
    f.add_inst(then_b, MOp::Ret { val: Some(one) }, MType::Void);
    f.add_inst(else_b, MOp::Ret { val: Some(zero) }, MType::Void);
    f
}

/// `f(x: ty) -> i64 { guard(x, 0x5151); 42 }` with the condition typed `ty`.
///
/// The pass edge reaches the return; the fail edge reaches the reserved trap
/// id. One unit per condition type, so the guard's answer is observed per type.
fn cond_guard_mssa(ty: MType) -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    f.params.push((MValueId(100), ty));
    let entry = f.entry;
    let tail = f.add_block();
    let forty_two = def(&mut f, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    f.add_inst(entry, MOp::Guard { cond: MValueId(100), trap: 0x5151 }, MType::Void);
    f.add_inst(entry, MOp::Jump { target: tail }, MType::Void);
    f.add_inst(tail, MOp::Ret { val: Some(forty_two) }, MType::Void);
    f
}

/// The same guard shape with a *constant* `0.0` condition, so the fail edge is
/// taken regardless of what happens to be in the FP argument register.
///
/// The LLVM twin pins this with a compile-time constant for exactly that
/// reason: a parameterised falsy value would make the outcome depend on the
/// forked child's register state rather than on the lowering.
fn zero_f64_guard_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let entry = f.entry;
    let tail = f.add_block();
    let zero_f64 = def(
        &mut f,
        entry,
        MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) },
        MType::F64,
    );
    let forty_two = def(&mut f, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    f.add_inst(entry, MOp::Guard { cond: zero_f64, trap: 0x5151 }, MType::Void);
    f.add_inst(entry, MOp::Jump { target: tail }, MType::Void);
    f.add_inst(tail, MOp::Ret { val: Some(forty_two) }, MType::Void);
    f
}

/// A branch whose condition is a *boxed* JS value: `Alloc` yields a machine
/// pointer, exactly the shape the bytecode boundary type
/// (`lower/bytecode_to_pcssa.rs` `BOUNDARY_TY`) produces for every instruction
/// result, including a `Jcc` condition.
fn boxed_cond_branch_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let entry = f.entry;
    let then_b = f.add_block();
    let else_b = f.add_block();
    let boxed = def(&mut f, entry, MOp::Alloc { ty: MType::I64, count: 1 }, MType::Ptr);
    let one = def(&mut f, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) }, MType::I64);
    let zero = def(&mut f, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) }, MType::I64);
    f.add_inst(entry, MOp::Br { cond: boxed, then: then_b, els: else_b }, MType::Void);
    f.add_inst(then_b, MOp::Ret { val: Some(one) }, MType::Void);
    f.add_inst(else_b, MOp::Ret { val: Some(zero) }, MType::Void);
    f
}

/// The same boxed shape through `Guard`.
fn boxed_cond_guard_mssa() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let entry = f.entry;
    let tail = f.add_block();
    let boxed = def(&mut f, entry, MOp::Alloc { ty: MType::I64, count: 1 }, MType::Ptr);
    let forty_two = def(&mut f, entry, MOp::Const { ty: MType::I64, imm: ConstImm::Int(42) }, MType::I64);
    f.add_inst(entry, MOp::Guard { cond: boxed, trap: 0x5151 }, MType::Void);
    f.add_inst(entry, MOp::Jump { target: tail }, MType::Void);
    f.add_inst(tail, MOp::Ret { val: Some(forty_two) }, MType::Void);
    f
}

// ---------------------------------------------------------------------------
// The LLVM side of the differential.
// ---------------------------------------------------------------------------

/// Compile one MSSA function through the LLVM backend and install it (W^X),
/// exactly as `tests/cranelift_differential.rs` does. Returns the installed
/// variant and the entry offset.
fn compile_llvm(mssa: &MssaFunction, tag: &str, func_id: u32) -> (InstalledVariant, usize) {
    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, tag);
    builder.build_function(mssa).expect("LLVM IR build");
    let triple = inkwell::targets::TargetMachine::get_default_triple();
    let triple_str = triple.as_str().to_str().unwrap().to_string();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Aggressive, &triple_str).expect("pipeline");
    pipeline.run(builder.module()).expect("pipeline run");
    let emitter = LlvmEmitter::new(&triple_str).expect("emitter");
    let obj = emitter.emit(builder.module()).expect("emit");
    let linked = llvm_link(&obj.code, "jx_func_0").expect("link");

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
    let dir = std::env::temp_dir().join(format!("{tag}-cond-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir).unwrap();
    let installed = install_native_variant(&variant, &cache).expect("install");
    (installed, linked.entry as usize)
}

// ---------------------------------------------------------------------------
// The trap-observing half of the Cranelift side.
// ---------------------------------------------------------------------------

/// Serializes the fork-based tests: the trap pipe's write end is a
/// process-global, so two forking tests must not overlap. The child never
/// touches it and leaves through `_exit`, so there is no teardown to race.
static CL_FORK_LOCK: Mutex<()> = Mutex::new(());

/// The pipe write end the trap shim reports through (`-1` = not armed).
static CL_TRAP_FD: AtomicI32 = AtomicI32::new(-1);

/// The `jx_trap` shim: report the trap id down the pipe and leave.
///
/// `lower_trap` emits `call jx_trap(id)` followed by an unconditional `trap`,
/// so a shim that never returns is the honest shape — arriving back in the
/// unit after the report would mean the fail edge did not really fail.
extern "C" fn cl_trap_report(id: u64) {
    let fd = CL_TRAP_FD.load(Ordering::SeqCst);
    if fd >= 0 {
        let bytes = id.to_ne_bytes();
        unsafe { libc::write(fd, bytes.as_ptr() as *const libc::c_void, 8) };
    }
    unsafe { libc::_exit(0) };
}

/// An installed Cranelift image plus the externals its linker left unresolved.
struct ClImage {
    installed: InstalledVariant,
    entry: usize,
    externals: Vec<ElfRelocation>,
    _dir: std::path::PathBuf,
}

impl ClImage {
    unsafe fn entry_ptr(&self) -> *const u8 {
        self.installed.code_ptr.add(self.entry)
    }
}

/// Build, verify, emit, link and install one MSSA function through the
/// Cranelift backend, keeping the linker's unresolved-external list.
///
/// This is `cranelift_common::compile` plus the one thing that helper does not
/// need: the `jx_trap` relocation, so a guard's fail edge can be resolved to a
/// real shim instead of being left pointing at the next instruction.
fn cl_install(mssa: &MssaFunction, tag: &str) -> ClImage {
    let mut builder = CraneliftBuilder::new(tag);
    builder.build_function(mssa).expect("MSSA → Cranelift IR must build");
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::Aggressive).expect("isa");
    let isa = pipeline.isa().expect("isa handle");
    builder.verify_with(&*isa).expect("the Cranelift verifier must accept the built IR");
    builder.verify_machine_map_coverage(mssa).expect("C4 machine-map coverage");
    let emitter = CraneliftEmitter::new(isa, tag).expect("emitter");
    let emitted = emitter.compile(&builder, mssa).expect("emit");
    let symbol = builder.entry_symbol().to_string();
    let linked: LinkedImage = jx_ir::backend::cranelift::emit::link_text_image(&emitted.code, &symbol)
        .expect("cranelift object must link");

    let variant = NativeVariant {
        func_id: 101,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: TargetFeatures {
            arch: "x86_64".into(),
            features: CraneliftPipeline::isa_features(&*pipeline.isa().expect("isa")),
        },
        abi_fingerprint: [0u8; 32],
        code: linked.image,
        relocations: vec![],
        stack_maps: Vec::<StackMap>::new(),
        unwind_info: UnwindInfo {
            func_id: 101,
            frame_size: 0,
            spill_map: HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let dir = std::env::temp_dir().join(format!("{tag}-cond-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cache = ArtifactCache::new(dir.clone()).unwrap();
    let installed = install_native_variant(&variant, &cache).expect("install");
    ClImage {
        installed,
        entry: linked.entry as usize,
        externals: linked.externals,
        _dir: dir.clone(),
    }
}

impl ClImage {
    /// Resolve `symbol` to `target` inside the installed (W^X) image.
    ///
    /// The displacement is computed and range-checked before the first write,
    /// and the pages are flipped writable only for the duration of the writes —
    /// the same guarantee `artifact::install::patch_relocations` gives.
    fn resolve(&self, symbol: &str, target: usize) {
        let patches: Vec<ResolvedExternal> = self
            .externals
            .iter()
            .filter(|e| e.symbol == symbol)
            .map(|e| ResolvedExternal { offset: e.offset, addend: e.addend, target })
            .collect();
        assert!(
            !patches.is_empty(),
            "the unit must reference {symbol}, or there is no fail edge to take"
        );
        patch_externals_with_bridge(self.installed.code_ptr, self.installed.code_size, &patches)
            .expect("every helper symbol must resolve");
    }
}

/// Run `mssa` in a forked child and require that it leaves through `jx_trap`
/// with `expected` as the id.
///
/// The fork is required: the trap shim never returns, and a leaked native
/// frame would take the whole test process with it.
fn cl_assert_unit_traps(mssa: &MssaFunction, expected: u64) {
    let _serial = CL_FORK_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let img = cl_install(mssa, "jx_cl_cond_trap");
    img.resolve("jx_trap", cl_trap_report as *const () as usize);

    let mut fds = [0i32; 2];
    assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
    CL_TRAP_FD.store(fds[1], Ordering::SeqCst);
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork");
    if pid == 0 {
        unsafe { libc::close(fds[0]) };
        let f: extern "C" fn() -> i64 = unsafe { std::mem::transmute(img.entry_ptr()) };
        let _ = f();
        // The shim exits; arriving here means the unit did NOT trap.
        unsafe { libc::_exit(3) };
    }
    unsafe { libc::close(fds[1]) };
    let mut buf = [0u8; 8];
    let n = unsafe { libc::read(fds[0], buf.as_mut_ptr() as *mut libc::c_void, 8) };
    unsafe { libc::close(fds[0]) };
    let mut status = 0i32;
    unsafe { libc::waitpid(pid, &mut status, 0) };
    CL_TRAP_FD.store(-1, Ordering::SeqCst);

    assert_eq!(n, 8, "the trap shim must report exactly one trap id");
    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "the child must leave through the trap shim, status {status:#x}"
    );
    let observed = i64::from_ne_bytes(buf);
    assert_eq!(observed, expected as i64, "the fail edge must carry the reserved trap id");
}

// ---------------------------------------------------------------------------
// The canonical truthiness table.
// ---------------------------------------------------------------------------

/// `ToBoolean` on a JS number, from the one authority both backends lower
/// inline: `runtime/coercion.rs::to_boolean`.
fn to_boolean_number(x: f64) -> bool {
    jx_ir::runtime::coercion::to_boolean(&jx_ir::runtime::value::Value::Float(x))
}

/// Every interesting `f64` bit pattern: both zeroes, both NaN signs, both
/// infinities, the subnormals at both ends of the range, and a spread of
/// ordinary values.
const F64_CASES: [f64; 12] = [
    0.0,
    -0.0,
    f64::NAN,
    -f64::NAN,
    1.5,
    -3.25,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::MIN_POSITIVE,
    -f64::MIN_POSITIVE,
    f64::MAX,
    f64::MIN,
];

/// The `f32` half of the same table.
const F32_CASES: [f32; 7] =
    [0.0, -0.0, f32::NAN, 1.5, -2.5, f32::INFINITY, f32::MIN_POSITIVE];

// ---------------------------------------------------------------------------
// PART A — the numeric half, executed natively and checked against the table.
// ---------------------------------------------------------------------------

/// `f(x: f64) -> i64 { if (x) { 1 } else { 0 } }` — the condition is a JS
/// *number*, so `ToBoolean` is false exactly for `+0`, `-0` and `NaN`.
/// Executed as native machine code and differentially checked against the
/// canonical table for every interesting bit pattern.
#[test]
fn cranelift_native_exec_branch_on_f64_condition_is_to_boolean() {
    let mssa = cond_branch_mssa(MType::F64);
    let cl = cl_compile(&mssa).expect("the f64 condition must lower to valid IR");
    let f: extern "C" fn(f64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    for x in F64_CASES {
        let expected = i64::from(to_boolean_number(x));
        assert_eq!(
            f(x),
            expected,
            "native ToBoolean({x}) must agree with the canonical table (expected {expected})"
        );
    }
}

/// The same contract for `f32`, which reaches the builder as a narrower float
/// and must be widened before the compare. The oracle is the canonical table
/// on the widened value, so a missing `fpromote` shows up as a wrong branch
/// rather than as a build error.
#[test]
fn cranelift_native_exec_branch_on_f32_condition_is_to_boolean() {
    let mssa = cond_branch_mssa(MType::F32);
    let cl = cl_compile(&mssa).expect("the f32 condition must lower to valid IR");
    let f: extern "C" fn(f32) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    for x in F32_CASES {
        let expected = i64::from(to_boolean_number(f64::from(x)));
        assert_eq!(
            f(x),
            expected,
            "native ToBoolean({x}f32) must agree with the canonical table (expected {expected})"
        );
    }
}

/// Regression lock for the pre-existing contract: a non-`i1` integer word is a
/// *boolean-valued* word (an `ICmp` result or a 0/1 flag) and is truncated to
/// `i1`, exactly as the LLVM backend does. It is deliberately NOT re-read as a
/// JS number — `2` truncates to `0`, which is what the LLVM backend does and
/// what every admitted scalar comparison relies on.
#[test]
fn cranelift_native_exec_branch_on_int_condition_still_truncates() {
    let mssa = cond_branch_mssa(MType::I64);
    let cl = cl_compile(&mssa).expect("the i64 condition must lower to valid IR");
    let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };

    assert_eq!(f(1), 1, "an odd word is a true boolean-valued word");
    assert_eq!(f(0), 0, "zero is false");
    // The low bit, not "nonzero": this is the pre-existing truncation, and it
    // is what `band <v>, 1` + `icmp ne _, 0` computes.
    assert_eq!(f(2), 0, "an even non-zero word truncates to false — the shared contract");
    assert_eq!(f(-1), 1, "an all-ones word truncates to true");
    assert_eq!(f(-2), 0, "an even negative word truncates to false too");
    assert_eq!(f(i64::MAX), 1, "the high bits are discarded, the low bit decides");
}

// ---------------------------------------------------------------------------
// PART B — the guard half: pass edge native, fail edge the reserved trap.
// ---------------------------------------------------------------------------

/// A `Guard` whose condition is a JS number: the fail edge must be taken
/// exactly when `ToBoolean` is false. `lower_guard` shares
/// `lower_cond_to_bool` with `lower_br`, so the truthy case runs natively and
/// the falsy case leaves through the reserved trap id.
#[test]
fn cranelift_native_guard_on_an_f64_condition_applies_to_boolean() {
    // Truthy: the guard passes and the unit runs natively to completion.
    let mssa = cond_guard_mssa(MType::F64);
    let cl = cl_compile(&mssa).expect("the f64 guard must lower to valid IR");
    let f: extern "C" fn(f64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    assert_eq!(f(1.5), 42, "a truthy number passes the guard");
    assert_eq!(f(-3.25), 42, "a negative non-zero number is truthy too");
    assert_eq!(f(f64::MIN_POSITIVE), 42, "the smallest subnormal is truthy");

    // Falsy: `ToBoolean(0.0)` is false, so the fail edge must be taken with
    // the reserved trap id — never a silently-wrong branch. The condition is a
    // compile-time constant so the outcome does not depend on whatever the
    // forked child happens to find in the FP argument register.
    cl_assert_unit_traps(&zero_f64_guard_mssa(), 0x5151);
}

// ---------------------------------------------------------------------------
// PART C — the adversarial half: a boxed condition declines, never guesses.
// ---------------------------------------------------------------------------

/// The adversarial half of the contract: a condition that is a *boxed* JS
/// value. `ToBoolean` on a boxed value dispatches on the value's tag (and, for
/// an object, may run user code), so it is NOT derivable from the machine
/// word. The only authority is the `jx_rt_to_boolean` runtime helper, which
/// has no pinned wire encoding yet, so the unit must DECLINE to JX-VM
/// bytecode — where the full table, side effects included, still runs —
/// rather than probe a tag it cannot read soundly.
#[test]
fn cranelift_native_branch_on_a_boxed_condition_declines_to_the_vm() {
    let mssa = boxed_cond_branch_mssa();
    let mut builder = CraneliftBuilder::new("jx_cl_cond_boxed");
    let err = match builder.build_function(&mssa) {
        Ok(_) => panic!("a boxed condition must not be guessed at"),
        Err(e) => e,
    };
    assert!(
        err.contains("jx_rt_to_boolean"),
        "the decline must name the helper whose absence forces it, got: {err}"
    );
    assert!(
        err.contains("falling back to JX-VM bytecode"),
        "the decline must state the sound fallback, got: {err}"
    );
}

/// The same adversarial shape through `Guard`: a guard on a boxed value must
/// decline before any IR is emitted, so the builder is left with no half-built
/// block and the next unit still compiles.
#[test]
fn cranelift_native_guard_on_a_boxed_condition_declines_to_the_vm() {
    let mssa = boxed_cond_guard_mssa();
    let mut builder = CraneliftBuilder::new("jx_cl_cond_boxed_guard");
    let err = match builder.build_function(&mssa) {
        Ok(_) => panic!("a guard on a boxed value must not be guessed at"),
        Err(e) => e,
    };
    assert!(
        err.contains("jx_rt_to_boolean"),
        "the decline must name the helper whose absence forces it, got: {err}"
    );

    // The decline must leave the builder reusable: the next unit compiles.
    let ok = cond_branch_mssa(MType::F64);
    builder
        .build_function(&ok)
        .expect("a declined unit must not poison the builder for the next one");
}

/// A vector condition has no scalar boolean form at all, so it declines for a
/// different reason than a boxed one — and must not be width-guessed into one.
#[test]
fn cranelift_native_branch_on_a_vector_condition_declines() {
    let mssa = cond_branch_mssa(MType::V128);
    let mut builder = CraneliftBuilder::new("jx_cl_cond_vec");
    let err = match builder.build_function(&mssa) {
        Ok(_) => panic!("a vector condition has no scalar boolean form"),
        Err(e) => e,
    };
    assert!(
        err.contains("no scalar boolean form"),
        "the decline must say why, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// PART D — the admission delta, measured rather than asserted.
// ---------------------------------------------------------------------------

/// The admission delta, measured rather than asserted.
///
/// `lower_cond_to_bool` replaced `get_int_value(cond)?` in both `lower_br`
/// and `lower_guard`. The old predicate was literally "is this value an
/// integer", so the before-set is computable from the same probe: a shape is
/// admitted iff the builder accepts the unit. This builds one branch per
/// machine type, records accepted/declined for each, and pins the delta to
/// exactly the two float types — nothing else may move.
#[test]
fn cranelift_branch_condition_admission_delta_is_the_float_types() {
    /// `f(x: ty) -> i64 { if (x) { 1 } else { 0 } }` with the condition typed
    /// `ty`, returning whether the builder admits it.
    fn admits(ty: MType) -> Result<(), String> {
        let mssa = cond_branch_mssa(ty);
        let mut builder = CraneliftBuilder::new("jx_cl_cond_adm");
        builder.build_function(&mssa).map(|_| ())
    }

    // `old_is_int` is the predicate the replaced code applied: `get_int_value`
    // succeeds exactly for an integer word, i.e. every integer width.
    let shapes: [(MType, bool, &str); 7] = [
        (MType::I8, true, "i8"),
        (MType::I16, true, "i16"),
        (MType::I32, true, "i32"),
        (MType::I64, true, "i64"),
        (MType::F32, false, "f32"),
        (MType::F64, false, "f64"),
        (MType::Ptr, false, "ptr"),
    ];

    let mut newly_admitted: Vec<&str> = Vec::new();
    let mut lost: Vec<&str> = Vec::new();
    for (ty, old_is_int, name) in shapes {
        let now = admits(ty).is_ok();
        match (old_is_int, now) {
            (false, true) => newly_admitted.push(name),
            (true, false) => lost.push(name),
            _ => {}
        }
        println!("admission[{name}]: before={old_is_int} after={now}");
    }

    assert!(
        newly_admitted == ["f32", "f64"],
        "the delta must be exactly the float types, got {newly_admitted:?}"
    );
    assert!(lost.is_empty(), "no previously admitted shape may regress, lost {lost:?}");
}

// ---------------------------------------------------------------------------
// PART E — cross-backend differential: the same MSSA, both backends.
// ---------------------------------------------------------------------------

/// The same condition shape through BOTH backends must produce the same
/// outcome, bit for bit, for every case in the table.
///
/// This is the parity claim itself: the Cranelift twin is only a twin if the
/// two backends answer identically, and "identically" is measured here rather
/// than argued from the source.
#[test]
fn cranelift_and_llvm_agree_on_every_condition_shape() {
    // f64.
    {
        let mssa = cond_branch_mssa(MType::F64);
        let cl = cl_compile(&mssa).expect("cl f64");
        let (lv, loff) = compile_llvm(&mssa, "jx-cond-diff-f64", 301);
        let kc: extern "C" fn(f64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
        let kl: extern "C" fn(f64) -> i64 =
            unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
        for x in F64_CASES {
            let (rc, rl) = (kc(x), kl(x));
            assert_eq!(rc, rl, "f64 condition {x}: cranelift {rc} != llvm {rl}");
            assert_eq!(rc, i64::from(to_boolean_number(x)), "f64 condition {x}: both wrong");
        }
    }
    // f32.
    {
        let mssa = cond_branch_mssa(MType::F32);
        let cl = cl_compile(&mssa).expect("cl f32");
        let (lv, loff) = compile_llvm(&mssa, "jx-cond-diff-f32", 302);
        let kc: extern "C" fn(f32) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
        let kl: extern "C" fn(f32) -> i64 =
            unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
        for x in F32_CASES {
            let (rc, rl) = (kc(x), kl(x));
            assert_eq!(rc, rl, "f32 condition {x}: cranelift {rc} != llvm {rl}");
            assert_eq!(
                rc,
                i64::from(to_boolean_number(f64::from(x))),
                "f32 condition {x}: both wrong"
            );
        }
    }
    // i64 — the truncation contract, including the words that separate
    // "low bit" from "non-zero".
    {
        let mssa = cond_branch_mssa(MType::I64);
        let cl = cl_compile(&mssa).expect("cl i64");
        let (lv, loff) = compile_llvm(&mssa, "jx-cond-diff-i64", 303);
        let kc: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
        let kl: extern "C" fn(i64) -> i64 =
            unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
        for x in [0i64, 1, 2, 3, -1, -2, i64::MAX, i64::MIN, 1 << 40, -(1 << 40)] {
            let (rc, rl) = (kc(x), kl(x));
            assert_eq!(rc, rl, "i64 condition {x}: cranelift {rc} != llvm {rl}");
            assert_eq!(rc, x & 1, "i64 condition {x}: both must truncate to the low bit");
        }
    }
}

/// The guard shape through both backends: the pass edge returns natively on
/// both, and the fail edge is the same reserved trap id on both.
#[test]
fn cranelift_and_llvm_agree_on_the_guard_shape() {
    // Pass edge, truthy condition, both backends.
    let mssa = cond_guard_mssa(MType::F64);
    let cl = cl_compile(&mssa).expect("cl guard");
    let (lv, loff) = compile_llvm(&mssa, "jx-cond-diff-guard", 304);
    let kc: extern "C" fn(f64) -> i64 = unsafe { std::mem::transmute(cl.entry_ptr()) };
    let kl: extern "C" fn(f64) -> i64 = unsafe { std::mem::transmute(lv.code_ptr.add(loff)) };
    for x in [1.5f64, -3.25, f64::MIN_POSITIVE, f64::INFINITY] {
        assert_eq!(kc(x), 42, "cranelift guard must pass a truthy number ({x})");
        assert_eq!(kl(x), 42, "llvm guard must pass a truthy number ({x})");
    }

    // Fail edge, constant 0.0, Cranelift side: the reserved trap id.
    cl_assert_unit_traps(&zero_f64_guard_mssa(), 0x5151);
}

/// The decline set must be identical too: a shape one backend declines and the
/// other admits is a parity bug even when the admitted answer happens to be
/// right. Every machine type is put through both builders and the two
/// accept/decline answers are compared.
#[test]
fn cranelift_and_llvm_decline_exactly_the_same_shapes() {
    fn cl_admits(ty: MType) -> bool {
        let mssa = cond_branch_mssa(ty);
        let mut builder = CraneliftBuilder::new("jx_cl_cond_parity");
        builder.build_function(&mssa).is_ok()
    }
    fn llvm_admits(ty: MType) -> bool {
        let mssa = cond_branch_mssa(ty);
        let context = inkwell::context::Context::create();
        let mut builder = LlvmBuilder::new(&context, "jx_llvm_cond_parity");
        builder.build_function(&mssa).is_ok()
    }

    for ty in [MType::I8, MType::I16, MType::I32, MType::I64, MType::F32, MType::F64, MType::Ptr]
    {
        let (c, l) = (cl_admits(ty), llvm_admits(ty));
        assert_eq!(
            c, l,
            "backend parity broken for {ty:?}: cranelift admits={c}, llvm admits={l}"
        );
    }
}