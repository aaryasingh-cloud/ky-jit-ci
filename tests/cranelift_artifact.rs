//! Standalone AOT artifact tests for the **Cranelift** backend.
//!
//! The LLVM backend ships a deployable artifact: a relocatable object, a
//! linked standalone executable, and a C3 manifest (`JXMA`). This suite is the
//! Cranelift twin of `tests/metal_artifact.rs`, driving
//! [`jx_ir::backend::cranelift::emit_artifact`] end to end and pinning the
//! same four contracts:
//!
//! 1. **Coverage** — every shape the Cranelift path admits must emit, link and
//!    run standalone, printing byte-for-byte the value the in-memory
//!    (W^X-installed) path computes for the same MSSA. The artifact is not a
//!    second opinion: it is the compiled tier's answer, frozen at build time.
//! 2. **Standalone** — the deployed image is a real ELF executable whose only
//!    declared dependency is the C runtime. No Cranelift or LLVM library is
//!    linked in, and it runs under `env -i` (no environment at all), so
//!    nothing compiler-shaped has to be installed to run it.
//! 3. **Soundness** — a shape the path declines leaves *no* artifact behind:
//!    a parameterised entry, a non-scalar completion, or an object that still
//!    imports a runtime helper is refused before anything is written.
//! 4. **Exact rendering** — the generated `main` renders the completion value
//!    with the same ECMAScript `Number::toString` rules the driver uses, so
//!    `NaN`, `Infinity`, `-Infinity`, `-0`, the shortest round-tripping
//!    digits and the k/n decomposition all match. C5 requires exact, not
//!    close.
//!
//! The manifest is validated as data: magic, version, the `backend` tag,
//! hashes re-derived from the bytes on disk, the (empty) extern-symbol list,
//! the GC stack maps and the frame/unwind facts. A tampered artifact — object
//! or manifest — must fail closed, and a signature must bind the backend it
//! was made for.
//!
//! Feature-gated on `cranelift-backend`.

#![cfg(feature = "cranelift-backend")]

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{MetalArtifactManifest, NativeVariant};
use jx_ir::backend::cranelift::emit::elf_image_info;
use jx_ir::backend::cranelift::gc::elf_sections;
use jx_ir::backend::cranelift::pipeline::CraneliftOptLevel;
use jx_ir::backend::cranelift::proof_gated::{
    clear_staged_functions, proof_gated_emit_requested, run_proof_gated_emit_stage,
    stage_proof_gated_function, staged_tag, take_staged_functions, ProofGatedEmitReport,
    StagedFunction, PROOF_GATED_EMIT_ENV, PROOF_GATED_RECORD_SECTION,
};
use jx_ir::backend::cranelift::{
    compile_object, compile_object_staged, elf_needed_libraries, emit_artifact, emit_with_key,
    machine_maps, native_variant, NativeBackend,
};
use jx_ir::backend::mssa::{
    BinOp, ConstImm, MBlockId, MInstId, MOp, MType, MValueId, MssaFunction, PcssaFunctionView,
    PcssaInst, PcssaOp,
};
use jx_ir::ir::facts::grammar::FactId;
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::effects::{EffectSummary, Location};
use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, EdgeId, InstId, ValueId};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::opt::pipeline::WitnessTables;
use jx_ir::opt::t1_numeric::T1Fact;

mod cranelift_common;

/// Scratch root. Everything this suite writes lives under the approved
/// per-task scratch directory.
const SCRATCH: &str = "/tmp/opencode/metal-cl-artifact/tests";

static NEXT: AtomicUsize = AtomicUsize::new(0);

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

/// Run a command with **no environment at all**.
///
/// The "no compiler at run time" claim is only worth making if the artifact
/// does not quietly depend on `PATH`, `LD_LIBRARY_PATH` or a `CC` to start.
fn run_clean(cmd: &Path) -> Run {
    let out = Command::new(cmd)
        .env_clear()
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{}`: {e}", cmd.display()));
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(SCRATCH).join(format!(
        "{tag}_{}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("scratch dir: {e}"));
    dir
}

/// One emitted artifact plus the paths it was written to.
struct Emitted {
    art: jx_ir::backend::cranelift::CraneliftArtifact,
    dir: PathBuf,
}

impl Emitted {
    fn exe(&self) -> &Path {
        &self.art.exe_path
    }
    fn object(&self) -> &Path {
        &self.art.object_path
    }
    fn manifest(&self) -> &Path {
        &self.art.manifest_path
    }
}

/// Emit a standalone artifact for `mssa` into a fresh scratch directory.
fn emit_shape(tag: &str, mssa: &MssaFunction) -> Emitted {
    let dir = scratch(tag);
    let out = dir.join("shape");
    let art = emit_artifact(mssa, CraneliftOptLevel::Aggressive, &out, [0u8; 32])
        .unwrap_or_else(|e| panic!("{tag}: Cranelift artifact emission failed: {e}"));
    Emitted { art, dir }
}

/// Read the completion value a standalone artifact printed.
///
/// The shim prints exactly one line: `%lld` for an integer completion, the
/// ECMAScript `Number::toString` rendering for a double.
fn printed(out: &Run) -> String {
    assert_eq!(out.code, Some(0), "artifact exited {:?}: {}", out.code, out.stderr);
    assert!(
        out.stdout.ends_with('\n'),
        "the shim prints one line, got {:?}",
        out.stdout
    );
    out.stdout.trim_end_matches('\n').to_string()
}

/// The f64 bits a printed decimal denotes.
///
/// The renderer prints the *shortest* round-tripping decimal, so parsing it
/// back must land on exactly the bits the guest produced — that is the whole
/// point of the shortest-digits rule, and it is what makes the differential
/// bit-exact rather than approximately equal. `NaN` is the one exception: the
/// printed form carries neither sign nor payload, so it denotes a NaN rather
/// than a particular one.
fn f64_bits(s: &str) -> u64 {
    match s {
        "NaN" => f64::NAN.to_bits(),
        "Infinity" => f64::INFINITY.to_bits(),
        "-Infinity" => f64::NEG_INFINITY.to_bits(),
        "-0" => (-0.0f64).to_bits(),
        other => other
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("not a number the renderer would print: {other:?}: {e}"))
            .to_bits(),
    }
}

// ---------------------------------------------------------------------------
// Shape corpus
// ---------------------------------------------------------------------------

/// A straight-line MSSA builder.
///
/// By convention the definition of `MInstId(n)` is `MValueId(n)`, so a
/// counter is the only bookkeeping a shape needs.
struct Shape {
    f: MssaFunction,
    next: u32,
}

impl Shape {
    fn new(ret: MType) -> Self {
        Shape {
            f: MssaFunction::new(ret),
            next: 1,
        }
    }

    fn iconst(&mut self, v: i64) -> MValueId {
        let id = self.f.add_inst(
            self.f.entry,
            MOp::Const { ty: MType::I64, imm: ConstImm::Int(v) },
            MType::I64,
        );
        self.next = self.next.max(id.0 + 1);
        MValueId(id.0)
    }

    fn fconst(&mut self, v: f64) -> MValueId {
        let id = self.f.add_inst(
            self.f.entry,
            MOp::Const { ty: MType::F64, imm: ConstImm::Float(v.to_bits()) },
            MType::F64,
        );
        self.next = self.next.max(id.0 + 1);
        MValueId(id.0)
    }

    fn bin(&mut self, op: MOp, ty: MType) -> MValueId {
        let id = self.f.add_inst(self.f.entry, op, ty);
        self.next = self.next.max(id.0 + 1);
        MValueId(id.0)
    }

    fn iadd(&mut self, a: MValueId, b: MValueId) -> MValueId {
        self.bin(MOp::Add { ty: MType::I64, a, b }, MType::I64)
    }
    fn isub(&mut self, a: MValueId, b: MValueId) -> MValueId {
        self.bin(MOp::Sub { ty: MType::I64, a, b }, MType::I64)
    }
    fn imul(&mut self, a: MValueId, b: MValueId) -> MValueId {
        self.bin(MOp::Mul { ty: MType::I64, a, b }, MType::I64)
    }
    fn fadd(&mut self, a: MValueId, b: MValueId) -> MValueId {
        self.bin(MOp::FAdd { ty: MType::F64, a, b }, MType::F64)
    }
    fn fsub(&mut self, a: MValueId, b: MValueId) -> MValueId {
        self.bin(MOp::FSub { ty: MType::F64, a, b }, MType::F64)
    }
    fn fmul(&mut self, a: MValueId, b: MValueId) -> MValueId {
        self.bin(MOp::FMul { ty: MType::F64, a, b }, MType::F64)
    }
    fn fdiv(&mut self, a: MValueId, b: MValueId) -> MValueId {
        self.bin(MOp::FDiv { ty: MType::F64, a, b }, MType::F64)
    }

    fn ret(&mut self, v: MValueId) {
        self.f.add_inst(self.f.entry, MOp::Ret { val: Some(v) }, MType::Void);
    }
}

/// The value an instruction defines.
///
/// By convention the definition of `MInstId(n)` is `MValueId(n)`, so an
/// instruction id converts to the value it produces.
fn val(inst: MInstId) -> MValueId {
    MValueId(inst.0)
}

/// Add one operand to an existing phi.
///
/// A loop's back edge does not exist while the header is being built, so the
/// header's phis are created with their entry operand only and completed once
/// the body — and therefore the values flowing around the edge — exists.
fn patch_phi(f: &mut MssaFunction, phi: MInstId, edge: EdgeId, operand: (MBlockId, MValueId)) {
    let MOp::Phi { operands, .. } = &mut f
        .insts
        .get_mut(&phi)
        .expect("the phi being patched exists")
        .op
    else {
        panic!("only a phi takes a back-edge operand");
    };
    operands.insert(edge, operand);
}

/// `fn() -> i64 { 42 }`
fn const_i64() -> MssaFunction {
    let mut s = Shape::new(MType::I64);
    let v = s.iconst(42);
    s.ret(v);
    s.f
}

/// `fn() -> i64 { (5 * 3 + 9) - 7 }` = 17
fn arith_i64() -> MssaFunction {
    let mut s = Shape::new(MType::I64);
    let a = s.iconst(5);
    let b = s.iconst(3);
    let m = s.imul(a, b);
    let c = s.iconst(9);
    let t = s.iadd(m, c);
    let d = s.iconst(7);
    let r = s.isub(t, d);
    s.ret(r);
    s.f
}

/// `fn() -> i64 { let s = 0; for (i = 0; i < 100; i++) s += i; s }` = 4950
///
/// Built with `add_inst`, which allocates ids in creation order, so the
/// back-edge operands are patched into the phis once the body exists. Two
/// rules the builder enforces and this shape must respect: a constant belongs
/// to the block it is created in (so every constant is created before any
/// terminator), and a block is filled once its terminator is in.
fn loop_i64() -> MssaFunction {
    let mut s = Shape::new(MType::I64);
    let b0 = s.f.entry;
    let b1 = s.f.add_block();
    let b2 = s.f.add_block();
    let b3 = s.f.add_block();

    // b0: the initial values, then the jump into the header.
    let i0 = s.iconst(0);
    let s0 = s.iconst(0);
    let one = s.iconst(1);
    let limit = s.iconst(100);
    s.f.add_inst(b0, MOp::Jump { target: b1 }, MType::Void);

    // b1: the phis, the compare, the branch. Each phi starts with only its
    // entry operand; the back edge does not exist yet.
    let phi_i = s.f.add_inst(
        b1,
        MOp::Phi {
            block: b1,
            operands: BTreeMap::from([(EdgeId(0), (b0, i0))]),
        },
        MType::I64,
    );
    let phi_s = s.f.add_inst(
        b1,
        MOp::Phi {
            block: b1,
            operands: BTreeMap::from([(EdgeId(0), (b0, s0))]),
        },
        MType::I64,
    );
    let cmp = s.f.add_inst(
        b1,
        MOp::ICmp {
            op: jx_ir::backend::mssa::CmpOp::Lt,
            ty: MType::I64,
            a: val(phi_i),
            b: limit,
        },
        MType::I8,
    );
    s.f.add_inst(b1, MOp::Br { cond: val(cmp), then: b2, els: b3 }, MType::Void);

    // b2: the body, then the back edge.
    let s2 = s.f.add_inst(
        b2,
        MOp::Add { ty: MType::I64, a: val(phi_s), b: val(phi_i) },
        MType::I64,
    );
    let i2 = s.f.add_inst(b2, MOp::Add { ty: MType::I64, a: val(phi_i), b: one }, MType::I64);
    s.f.add_inst(b2, MOp::Jump { target: b1 }, MType::Void);

    // b3: the exit.
    s.f.add_inst(b3, MOp::Ret { val: Some(val(phi_s)) }, MType::Void);

    // The back edge exists now, so each phi gets its second operand.
    patch_phi(&mut s.f, phi_i, EdgeId(1), (b2, val(i2)));
    patch_phi(&mut s.f, phi_s, EdgeId(1), (b2, val(s2)));
    s.f
}

/// `fn() -> f64 { 1.5 }`
fn const_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let v = s.fconst(1.5);
    s.ret(v);
    s.f
}

/// `fn() -> f64 { 1.0 / 3.0 }` — the shortest-digits path.
fn div_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let a = s.fconst(1.0);
    let b = s.fconst(3.0);
    let q = s.fdiv(a, b);
    s.ret(q);
    s.f
}

/// `fn() -> f64 { 0.1 + 0.2 }` — 0.30000000000000004, the classic case where
/// "close enough" rendering would be wrong.
fn add_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let a = s.fconst(0.1);
    let b = s.fconst(0.2);
    let q = s.fadd(a, b);
    s.ret(q);
    s.f
}

/// `fn() -> f64 { 0.0 - 0.0 }` — signed zero.
fn signed_zero_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let a = s.fconst(0.0);
    let b = s.fconst(0.0);
    let q = s.fsub(a, b);
    s.ret(q);
    s.f
}

/// `fn() -> f64 { -0.0 }` — a negative constant, so the sign slot is used.
fn neg_zero_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let v = s.fconst(-0.0);
    s.ret(v);
    s.f
}

/// `fn() -> f64 { 1.0 / 0.0 }` — Infinity.
fn inf_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let a = s.fconst(1.0);
    let b = s.fconst(0.0);
    let q = s.fdiv(a, b);
    s.ret(q);
    s.f
}

/// `fn() -> f64 { -1.0 / 0.0 }` — -Infinity.
fn neg_inf_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let a = s.fconst(-1.0);
    let b = s.fconst(0.0);
    let q = s.fdiv(a, b);
    s.ret(q);
    s.f
}

/// `fn() -> f64 { 0.0 / 0.0 }` — NaN.
fn nan_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let a = s.fconst(0.0);
    let b = s.fconst(0.0);
    let q = s.fdiv(a, b);
    s.ret(q);
    s.f
}

/// `fn() -> f64 { 1e21 }` — the exponent boundary (1e20 prints in full).
fn big_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let v = s.fconst(1e21);
    s.ret(v);
    s.f
}

/// `fn() -> f64 { 5e-324 }` — the smallest subnormal, shortest-digits at the
/// very bottom of the range.
fn tiny_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let v = s.fconst(5e-324);
    s.ret(v);
    s.f
}

/// `fn() -> f64 { 9007199254740992.0 }` — 2^53, the last integer a double
/// holds exactly, printed without an exponent.
fn two53_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let v = s.fconst(9007199254740992.0);
    s.ret(v);
    s.f
}

/// `fn() -> f64 { 0.0; for (i = 0; i < 1000; i++) s += i * 0.25; s }`
///
/// The reference is computed the same way in Rust, in the same order, so the
/// comparison is bit-exact rather than approximately equal (C5).
fn loop_f64() -> MssaFunction {
    let mut s = Shape::new(MType::F64);
    let b0 = s.f.entry;
    let b1 = s.f.add_block();
    let b2 = s.f.add_block();
    let b3 = s.f.add_block();

    // b0: the initial values, then the jump into the header.
    let i0 = s.iconst(0);
    let s0 = s.fconst(0.0);
    let one = s.iconst(1);
    let quarter = s.fconst(0.25);
    let limit = s.iconst(1000);
    s.f.add_inst(b0, MOp::Jump { target: b1 }, MType::Void);

    // b1: the phis, the compare, the branch.
    let phi_i = s.f.add_inst(
        b1,
        MOp::Phi {
            block: b1,
            operands: BTreeMap::from([(EdgeId(0), (b0, i0))]),
        },
        MType::I64,
    );
    let phi_s = s.f.add_inst(
        b1,
        MOp::Phi {
            block: b1,
            operands: BTreeMap::from([(EdgeId(0), (b0, s0))]),
        },
        MType::F64,
    );
    let cmp = s.f.add_inst(
        b1,
        MOp::ICmp {
            op: jx_ir::backend::mssa::CmpOp::Lt,
            ty: MType::I64,
            a: val(phi_i),
            b: limit,
        },
        MType::I8,
    );
    s.f.add_inst(b1, MOp::Br { cond: val(cmp), then: b2, els: b3 }, MType::Void);

    // b2: `s += (f64)i * 0.25`, then `i += 1`, then the back edge.
    let fi = s.f.add_inst(
        b2,
        MOp::Convert { from: MType::I64, to: MType::F64, val: val(phi_i), js_to_int32: false },
        MType::F64,
    );
    let term = s.f.add_inst(b2, MOp::FMul { ty: MType::F64, a: val(fi), b: quarter }, MType::F64);
    let s2 = s.f.add_inst(
        b2,
        MOp::FAdd { ty: MType::F64, a: val(phi_s), b: val(term) },
        MType::F64,
    );
    let i2 = s.f.add_inst(b2, MOp::Add { ty: MType::I64, a: val(phi_i), b: one }, MType::I64);
    s.f.add_inst(b2, MOp::Jump { target: b1 }, MType::Void);

    // b3: the exit.
    s.f.add_inst(b3, MOp::Ret { val: Some(val(phi_s)) }, MType::Void);

    patch_phi(&mut s.f, phi_i, EdgeId(1), (b2, val(i2)));
    patch_phi(&mut s.f, phi_s, EdgeId(1), (b2, val(s2)));
    s.f
}

/// The companion's dispatch-table id. Any non-zero value that does not collide
/// with the entry block id works; the builder names it `jx_func_<this id>`.
const HELPER_FID: u32 = 7;

/// `fn() -> i64 { helper(41) }` with `fn helper(x: i64) -> i64 { x + 1 }`.
///
/// The entry takes no parameters (which is what a standalone artifact admits)
/// but the image has two functions, so the direct call must resolve inside the
/// object rather than becoming an unresolved external.
///
/// Ids are laid out by hand: the callee's parameter is `MValueId(0)`, and
/// `add_inst` numbers an empty function's first instruction `0` too — which
/// would silently alias the parameter. Explicit ids keep the two apart.
fn direct_call_i64() -> MssaFunction {
    let mut f = MssaFunction::new(MType::I64);
    let b0 = f.entry;
    f.add_inst_at(
        b0,
        MInstId(20),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(41) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(21),
        MOp::DirectCall { func: HELPER_FID, args: vec![MValueId(20)], ret: MType::I64 },
        MType::I64,
    );
    f.add_inst_at(b0, MInstId(22), MOp::Ret { val: Some(MValueId(21)) }, MType::Void);

    let mut helper = MssaFunction::new(MType::I64);
    helper.params.push((MValueId(0), MType::I64)); // x
    let h0 = helper.entry;
    helper.add_inst_at(
        h0,
        MInstId(10),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) },
        MType::I64,
    );
    helper.add_inst_at(
        h0,
        MInstId(11),
        MOp::Add { ty: MType::I64, a: MValueId(0), b: MValueId(10) },
        MType::I64,
    );
    helper.add_inst_at(h0, MInstId(12), MOp::Ret { val: Some(MValueId(11)) }, MType::Void);

    // The companion travels with the image so the direct call resolves
    // internally instead of becoming an unresolved external.
    f.companions.push((HELPER_FID, helper));
    f
}

/// The loop shape with a safepoint on the back edge and a live GC ref, so the
/// artifact carries a real C4 machine map rather than an empty list.
fn loop_i64_with_safepoint() -> MssaFunction {
    let mut f = loop_i64();
    // The loop body block is b2; its terminator is the last instruction.
    let b2 = jx_ir::backend::mssa::MBlockId(2);
    let ids = f.blocks.get(&b2).expect("the loop body block exists");
    let jump_pos = ids
        .iter()
        .position(|i| matches!(f.insts[i].op, MOp::Jump { .. }))
        .expect("the body ends in a jump");
    let last = ids[jump_pos];
    let sp_id = MInstId(900);
    f.add_inst_at(b2, sp_id, MOp::Safepoint { id: 1 }, MType::Void);
    // Reorder so the safepoint precedes the jump.
    let ids = f.blocks.get_mut(&b2).unwrap();
    let sp_pos = ids.iter().position(|&i| i == sp_id).unwrap();
    ids.swap(jump_pos, sp_pos);
    let _ = last;
    f.safepoints.push(jx_ir::backend::mssa::Safepoint {
        inst_id: jx_ir::ir::pcssa::ids::InstId(900),
        live_gc_refs: vec![jx_ir::ir::pcssa::ids::ValueId(0)],
        live_values: vec![(
            jx_ir::ir::pcssa::ids::ValueId(0),
            jx_ir::backend::mssa::MachineLoc::reg(jx_ir::backend::mssa::RegClass::Gpr),
        )],
    });
    f
}

/// The corpus: (name, MSSA, the line the standalone artifact must print).
fn corpus() -> Vec<(&'static str, MssaFunction, String)> {
    let mut v: Vec<(&'static str, MssaFunction, String)> = vec![
        ("const_i64", const_i64(), "42".into()),
        ("arith_i64", arith_i64(), "17".into()),
        ("loop_i64", loop_i64(), "4950".into()),
        ("const_f64", const_f64(), "1.5".into()),
        ("div_f64", div_f64(), "0.3333333333333333".into()),
        ("add_f64", add_f64(), "0.30000000000000004".into()),
        ("signed_zero_f64", signed_zero_f64(), "0".into()),
        ("neg_zero_f64", neg_zero_f64(), "-0".into()),
        ("inf_f64", inf_f64(), "Infinity".into()),
        ("neg_inf_f64", neg_inf_f64(), "-Infinity".into()),
        ("nan_f64", nan_f64(), "NaN".into()),
        ("big_f64", big_f64(), "1e+21".into()),
        ("tiny_f64", tiny_f64(), "5e-324".into()),
        ("two53_f64", two53_f64(), "9007199254740992".into()),
        ("direct_call_i64", direct_call_i64(), "42".into()),
    ];
    // The f64 loop's answer is whatever the same IEEE sequence produces in
    // Rust; the point is that both sides agree bit for bit.
    let mut reference = 0.0f64;
    for i in 0..1000i64 {
        reference = reference + (i as f64) * 0.25;
    }
    v.push(("loop_f64", loop_f64(), format!("{reference}")));
    v
}

// ---------------------------------------------------------------------------
// 1. Coverage: every admitted shape emits, links and runs standalone
// ---------------------------------------------------------------------------

#[test]
fn every_admitted_shape_emits_links_and_runs_standalone() {
    let mut linked = 0usize;
    for (name, mssa, want) in corpus() {
        let e = emit_shape(&format!("cover_{name}"), &mssa);
        let out = run_clean(e.exe());
        let got = printed(&out);
        assert_eq!(got, want, "{name}: the standalone artifact printed the wrong value");
        linked += 1;
    }
    // A collapse to zero would mean the artifact path silently stopped
    // covering the corpus.
    assert!(linked >= 16, "only {linked} shapes were emitted");
}

// ---------------------------------------------------------------------------
// 2. Standalone: a real executable that needs nothing but the C runtime
// ---------------------------------------------------------------------------

#[test]
fn the_deployed_image_is_a_standalone_executable() {
    let e = emit_shape("standalone", &arith_i64());
    let image = fs::read(e.exe()).unwrap();
    let object = fs::read(e.object()).unwrap();

    // Structural: a linked, loadable x86-64 image — not a relocatable object.
    let info = elf_image_info(&image).expect("the artifact is an ELF file");
    assert_ne!(info.e_type, 1, "the artifact must be linked, not a relocatable object");
    assert_eq!(info.e_machine, 62, "the artifact must be x86-64");
    assert_ne!(info.entry, 0, "the artifact must have an entry point");
    assert!(info.load_segments >= 1, "the artifact must have PT_LOAD segments");

    // The object beside it *is* relocatable, and is what the manifest hashes.
    let obj_info = elf_image_info(&object).expect("the object is an ELF file");
    assert_eq!(obj_info.e_type, 1, "the side object must be relocatable");
    assert_eq!(obj_info.e_machine, 62);

    // The only declared dependency is the C runtime. A `libLLVM*` or
    // `libcranelift*` entry here would mean a code generator shipped inside
    // something that is supposed to run on a bare host.
    let needed = elf_needed_libraries(&image).expect("the image has a dynamic section");
    assert!(
        needed.iter().any(|l| l.contains("libc.so")),
        "the artifact must depend on the C runtime, got {needed:?}"
    );
    for lib in &needed {
        let upper = lib.to_uppercase();
        assert!(
            !upper.contains("LLVM") && !upper.contains("CRANELIFT"),
            "the deployed artifact must not need a code generator: {lib}"
        );
    }

    // And it runs with no environment at all.
    let out = run_clean(e.exe());
    assert_eq!(printed(&out), "17");
}

// ---------------------------------------------------------------------------
// 3. Soundness: a declined shape leaves nothing behind
// ---------------------------------------------------------------------------

#[test]
fn a_parameterised_entry_is_refused_and_writes_nothing() {
    let mut mssa = const_i64();
    mssa.params.push((MValueId(0), MType::I64));
    let dir = scratch("decline_params");
    let out = dir.join("shape");
    let err = emit_artifact(&mssa, CraneliftOptLevel::Aggressive, &out, [0u8; 32])
        .expect_err("a parameterised entry must be declined");
    assert!(err.contains("parameter"), "{err}");
    assert!(!out.exists(), "no executable may be written");
    assert!(!dir.join("shape.o").exists(), "no object may be written");
    assert!(!dir.join("shape.jxma").exists(), "no manifest may be written");
}

#[test]
fn a_non_scalar_completion_is_refused_and_writes_nothing() {
    let mut s = Shape::new(MType::I32);
    let v = s.iconst(7);
    s.ret(v);
    let dir = scratch("decline_i32");
    let out = dir.join("shape");
    let err = emit_artifact(&s.f, CraneliftOptLevel::Aggressive, &out, [0u8; 32])
        .expect_err("an i32 completion must be declined");
    assert!(err.contains("scalar i64/f64"), "{err}");
    assert!(!out.exists() && !dir.join("shape.o").exists() && !dir.join("shape.jxma").exists());
}

// ---------------------------------------------------------------------------
// 4. Differential: the artifact is the compiled tier's answer, frozen
// ---------------------------------------------------------------------------

/// The same MSSA, compiled two ways — installed in memory and called through
/// the C ABI, and emitted as a standalone artifact and run as a process —
/// must produce the same bits.
#[test]
fn the_standalone_artifact_matches_the_in_memory_install() {
    for (name, mssa, want) in corpus() {
        // In-memory: build, verify, emit, link, W^X install, call.
        let c = cranelift_common::compile(&mssa, CraneliftOptLevel::Aggressive)
            .unwrap_or_else(|e| panic!("{name}: in-memory compile failed: {e}"));
        let entry = unsafe { c.entry_ptr() };
        // Every corpus shape takes no parameters and returns one scalar, so
        // the entry is called through the signature its completion type
        // declares — an f64 completion comes back in `xmm0`, not in a GPR.
        let as_i64: i64;
        let as_f64: f64;
        match mssa.ret_ty {
            MType::I64 => {
                let native: extern "C" fn() -> i64 = unsafe { std::mem::transmute(entry) };
                as_i64 = native();
                as_f64 = f64::NAN;
            }
            MType::F64 => {
                let native: extern "C" fn() -> f64 = unsafe { std::mem::transmute(entry) };
                as_f64 = native();
                as_i64 = 0;
            }
            other => panic!("{name}: corpus shape returns {other:?}, not a scalar"),
        }

        // Standalone: the artifact's printed line.
        let e = emit_shape(&format!("diff_{name}"), &mssa);
        let got = printed(&run_clean(e.exe()));

        let same = match e.art.manifest.entry_ret {
            jx_ir::artifact::format::ArtifactEntryRet::I64 => got.parse::<i64>() == Ok(as_i64),
            jx_ir::artifact::format::ArtifactEntryRet::F64 => {
                if got == "NaN" {
                    // The renderer prints `NaN` for every NaN, whatever its
                    // sign or payload, so the exact comparison available here
                    // is that both sides are NaN.
                    as_f64.is_nan()
                } else {
                    // The artifact printed the shortest round-tripping
                    // decimal; parsing it back must land on exactly the bits
                    // the guest produced in memory.
                    f64_bits(&got) == as_f64.to_bits()
                }
            }
        };
        assert!(same, "{name}: in-memory gave {as_i64}/{as_f64}, the artifact printed {got:?}");
        assert_eq!(got, want, "{name}: neither path produced the expected value");
    }
}

// ---------------------------------------------------------------------------
// 5. The manifest as data
// ---------------------------------------------------------------------------

#[test]
fn the_manifest_names_its_backend_and_hashes_its_bytes() {
    let e = emit_shape("manifest", &arith_i64());
    let m = &e.art.manifest;

    // Container identity.
    assert_eq!(&m.magic, b"JXMA", "the manifest must identify itself");
    assert_eq!(m.version, jx_ir::artifact::format::ARTIFACT_VERSION);
    assert_eq!(m.backend, "cranelift", "the manifest must name its code generator");
    assert_eq!(m.arch, std::env::consts::ARCH);
    assert_eq!(m.entry_symbol, "jx_func_0");
    assert_eq!(m.entry_ret, jx_ir::artifact::format::ArtifactEntryRet::I64);

    // A standalone artifact resolves every symbol it needs.
    assert!(m.extern_symbols.is_empty(), "{:?}", m.extern_symbols);

    // Hashes re-derived from the bytes on disk.
    let object = fs::read(e.object()).unwrap();
    let image = fs::read(e.exe()).unwrap();
    assert_eq!(m.object_size, object.len() as u64);
    assert_eq!(m.image_size, image.len() as u64);
    m.check_hashes(&object, Some(&image))
        .expect("the manifest's hashes must match the bytes on disk");

    // The container round-trips unchanged, backend tag included. The
    // `.jxma` file is the manifest, then the JXSM summaries section, then
    // the JXGM GC stack map section — so the base is recovered by walking
    // both sections off rather than by a decoder that tolerates trailing
    // bytes.
    let on_disk = fs::read(e.manifest()).unwrap();
    let (manifest_len, gc_section) =
        jx_ir::backend::cranelift::gc::split_gc_stack_map_trailer(&on_disk)
            .expect("the container splits");
    let decoded = MetalArtifactManifest::decode(&on_disk[..manifest_len])
        .expect("the manifest decodes");
    let mut expected = m.clone();
    expected.summaries = Some(e.art.summaries.clone());
    assert_eq!(&decoded, &expected);
    assert!(
        gc_section.is_some(),
        "a Cranelift artifact ships its GC stack map section"
    );

    // The target features a loader would select on carry the tag.
    assert_eq!(NativeBackend::from_features(&e.art.target_features), NativeBackend::Cranelift);
}

/// A safepoint shape carries a real C4 machine map — and is refused as a
/// standalone artifact, because the poll it lowers to needs a host process.
///
/// The two halves are one fact: the machine map is computed by the same
/// builder, verifier and coverage check the artifact path runs, so the facts
/// are real even for a shape that cannot ship as a binary.
#[test]
fn a_safepoint_shape_carries_a_real_machine_map_into_the_artifact() {
    let mssa = loop_i64_with_safepoint();

    let maps = machine_maps(&mssa).expect("the safepoint shape must produce its machine maps");
    assert_eq!(
        maps.len(),
        1,
        "one safepoint must produce one stack map, got {}",
        maps.len()
    );
    let map = &maps[0];
    assert!(
        !map.live_gc_refs.is_empty(),
        "the backedge safepoint has a live GC ref, so the map must record it"
    );

    // A standalone image has no host process to resolve `jx_safepoint`, so the
    // same shape is refused at emit time — the honest outcome, not a binary
    // that would jump to an address nothing defines.
    let dir = scratch("stackmaps");
    let out = dir.join("shape");
    let err = emit_artifact(&mssa, CraneliftOptLevel::Aggressive, &out, [0u8; 32])
        .expect_err("a shape needing a runtime helper is not a standalone artifact");
    assert!(err.contains("jx_safepoint"), "{err}");
    assert!(
        !out.exists() && !dir.join("shape.o").exists() && !dir.join("shape.jxma").exists(),
        "a refused emission must leave nothing behind"
    );
}

#[test]
fn a_tampered_artifact_is_refused() {
    // Object: flip one byte, the way a corrupted cache or a hostile writer
    // would. The manifest's hash must stop matching.
    let e = emit_shape("tamper_object", &arith_i64());
    let mut bytes = fs::read(e.object()).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    e.art
        .manifest
        .check_hashes(&bytes, Some(&fs::read(e.exe()).unwrap()))
        .expect_err("a flipped object byte must fail the hash check");

    // Manifest: flip one byte of the stored container. Decoding must either
    // fail outright or produce a manifest whose hashes no longer match.
    let e2 = emit_shape("tamper_manifest", &arith_i64());
    let mut mbytes = fs::read(e2.manifest()).unwrap();
    let last = mbytes.len() - 1;
    mbytes[last] ^= 0xFF;
    match MetalArtifactManifest::decode(&mbytes) {
        Ok(m) => {
            let object = fs::read(e2.object()).unwrap();
            let image = fs::read(e2.exe()).unwrap();
            m.check_hashes(&object, Some(&image))
                .expect_err("a tampered manifest must not validate");
        }
        Err(_) => {} // failing closed is equally acceptable
    }
}

#[test]
fn a_signature_binds_the_backend_it_was_made_for() {
    let key = [0x11u8; 32];
    let dir = scratch("signed");
    let out = dir.join("shape");
    let art = jx_ir::backend::cranelift::emit_with_key(
        &arith_i64(),
        CraneliftOptLevel::Aggressive,
        &out,
        [0u8; 32],
        false,
        Some(key),
    )
    .expect("signed emission");
    assert!(art.signed, "an explicit key must sign the artifact");
    art.manifest
        .verify_signature(&key)
        .expect("the signature verifies under its own key");

    // The backend label is inside the signed message, so an artifact cannot
    // be relabelled after the fact.
    let mut relabelled = art.manifest.clone();
    relabelled.backend = "llvm".to_string();
    assert!(
        relabelled.verify_signature(&key).is_err(),
        "changing the backend must break the signature"
    );
    // And a different key must not verify it either.
    assert!(art.manifest.verify_signature(&[0x22u8; 32]).is_err());
}

// ---------------------------------------------------------------------------
// 6. Cache admission: a Cranelift artifact is its own cache entry
// ---------------------------------------------------------------------------

/// Package a Cranelift object as the per-unit record the cache admits.
///
/// This is the shape `ArtifactCache::put_unit` takes: the code bytes on disk,
/// the variant hash they must hash to, and the target features a loader reads
/// the backend out of. `put_unit` recomputes the world hash itself, so the
/// caller cannot smuggle a unit in under a world it was not built for.
fn cached_unit(
    root: &Path,
    func_id: u32,
    code: &[u8],
    features: jx_ir::artifact::format::TargetFeatures,
) -> jx_ir::artifact::cache::CachedVariant {
    let variant_hash: [u8; 32] = blake3::hash(code).into();
    let code_path = root.join("native").join(hex::encode(variant_hash));
    let metadata_path = root.join("metadata").join(hex::encode(variant_hash));
    fs::create_dir_all(code_path.parent().unwrap()).unwrap();
    fs::create_dir_all(metadata_path.parent().unwrap()).unwrap();
    fs::write(&code_path, code).unwrap();
    fs::write(&metadata_path, b"jxma").unwrap();
    jx_ir::artifact::cache::CachedVariant {
        func_id,
        variant_hash,
        code_path,
        metadata_path,
        bytecode_hash: [0x2A; 32],
        summary_hashes: vec![[0x2B; 32]],
        target_features: features,
        abi_fingerprint: [0x2C; 32],
        installed_at: std::time::SystemTime::now(),
        last_accessed: std::time::SystemTime::now(),
        access_count: 0,
        code_size: code.len(),
        metadata_size: 4,
        world_hash: [0; 32],
        reclamation_epoch: 0,
        retired: false,
    }
}

/// A Cranelift artifact's code, packaged as the per-unit record a loader
/// installs, round-trips through the artifact cache and comes back still
/// tagged as Cranelift — same bytes, same backend.
#[test]
fn a_cranelift_variant_round_trips_through_the_cache() {
    // The object is what a loader installs, so it is what the cache stores.
    let obj = compile_object(&arith_i64(), CraneliftOptLevel::Aggressive)
        .expect("cranelift must admit the arith shape");
    let variant = native_variant(101, &obj, obj.object.clone());
    assert_eq!(
        NativeBackend::from_features(&variant.target_features),
        NativeBackend::Cranelift,
        "the packaged variant must name the backend that built it"
    );

    let dir = scratch("cache_dir");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let unit = cached_unit(&dir, 101, &variant.code, variant.target_features.clone());
    cache.put_unit(101, unit).unwrap();

    let got = cache
        .get_unit(101, &blake3::hash(&variant.code).into())
        .expect("the unit is served back");
    assert_eq!(got.code_size, variant.code.len(), "the cached bytes are the emitted bytes");
    assert_eq!(
        NativeBackend::from_features(&got.target_features),
        NativeBackend::Cranelift,
        "the cached record must still name the backend that built it"
    );
    // The bytes on disk are the bytes that were emitted, not a re-encoding.
    assert_eq!(fs::read(&got.code_path).unwrap(), variant.code);
}

/// Cache admission re-hashes what is on disk: a mutated entry is refused with
/// the reason, not silently served.
#[test]
fn a_tampered_cached_unit_is_refused() {
    let obj = compile_object(&arith_i64(), CraneliftOptLevel::Aggressive)
        .expect("cranelift must admit the arith shape");
    let variant = native_variant(101, &obj, obj.object.clone());
    let dir = scratch("cache_tamper_dir");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let unit = cached_unit(&dir, 101, &variant.code, variant.target_features.clone());
    let variant_hash = unit.variant_hash;
    cache.put_unit(101, unit).unwrap();
    assert!(cache.get_unit(101, &variant_hash).is_some(), "the unit is admitted first");

    // One flipped byte in the cached object, the way a corrupted cache or a
    // hostile writer would leave it.
    let code_file = dir.join("native").join(hex::encode(variant_hash));
    let mut bytes = fs::read(&code_file).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    fs::write(&code_file, &bytes).unwrap();

    assert!(cache.get_unit(101, &variant_hash).is_none(), "a mutated unit must not be served");
    assert!(
        matches!(
            cache.admit_unit(101, &variant_hash),
            Err(jx_ir::artifact::cache::CacheError::Auth(
                jx_ir::artifact::cache::auth::AuthError::ContentHashMismatch { .. }
            ))
        ),
        "the refusal must name the content-hash mismatch"
    );
}

/// Two things keep a Cranelift unit from being served to a caller that asked
/// for the other code generator.
///
/// 1. The key a dispatcher looks a unit up under names its backend. The key
///    is derived inside `MetalDispatcher`; what is observable from outside is
///    the hash it reports on the `NativeFunction` it returns, so two
///    dispatchers over the same function, differing only in backend, must
///    report different keys.
/// 2. The record itself names its backend, and a record that does not name
///    Cranelift resolves to LLVM — the backend that has always been built —
///    never to Cranelift.
#[test]
#[cfg(feature = "llvm-backend")]
fn the_backend_tag_scopes_the_cache_entry() {
    use jx_ir::artifact::selection::ProfileGuidedSelector;

    // The object is what a loader installs, so it is what the cache stores.
    let obj = compile_object(&arith_i64(), CraneliftOptLevel::Aggressive)
        .expect("cranelift must admit the arith shape");
    let variant = native_variant(101, &obj, obj.object.clone());

    // `f(x: i64) -> i64 { x * 3 + 1 }` through the real lowering path, so the
    // dispatcher has a view to compile.
    let view = scalar_view();

    let dir = scratch("cache_scope_dir");
    let cache_root = dir.clone();
    let cl_hash = {
        let cache = ArtifactCache::new(cache_root.clone()).unwrap();
        let mut d = jx_ir::backend::metal_dispatch::MetalDispatcher::with_backend(
            cache,
            ProfileGuidedSelector::new(),
            NativeBackend::Cranelift,
        );
        d.register_pcssa_view(101, view.clone());
        let f = d
            .get_or_compile(101)
            .unwrap_or_else(|e| panic!("cranelift must admit the scalar shape: {e}"));
        assert_eq!(d.backend(), NativeBackend::Cranelift);
        f.variant_hash
    };
    let llvm_hash = {
        let cache = ArtifactCache::new(cache_root.clone()).unwrap();
        let mut d = jx_ir::backend::metal_dispatch::MetalDispatcher::with_backend(
            cache,
            ProfileGuidedSelector::new(),
            NativeBackend::Llvm,
        );
        d.register_pcssa_view(101, view.clone());
        let f = d
            .get_or_compile(101)
            .unwrap_or_else(|e| panic!("llvm must admit the scalar shape: {e}"));
        assert_eq!(d.backend(), NativeBackend::Llvm);
        f.variant_hash
    };
    assert_ne!(
        cl_hash, llvm_hash,
        "the same function under two backends must not share a cache key"
    );

    // A second unit, built from different code and carrying no backend tag —
    // the shape of an artifact written before backends were distinguishable.
    let other = compile_object(&const_i64(), CraneliftOptLevel::Aggressive)
        .expect("cranelift must admit the const shape");
    let untagged = jx_ir::backend::metal_dispatch::default_target_features();

    let mut cache = ArtifactCache::new(cache_root.clone()).unwrap();
    let cl_unit = cached_unit(&cache_root, 101, &variant.code, variant.target_features.clone());
    let cl_key = cl_unit.variant_hash;
    let other_unit = cached_unit(&cache_root, 102, &other.object, untagged);
    let other_key = other_unit.variant_hash;
    cache.put_unit(101, cl_unit).unwrap();
    cache.put_unit(102, other_unit).unwrap();

    // Each key resolves its own unit, and only its own.
    let hit = cache.get_unit(101, &cl_key).expect("the cranelift key resolves its own unit");
    assert_eq!(
        NativeBackend::from_features(&hit.target_features),
        NativeBackend::Cranelift,
        "the served record must name the backend that built it"
    );
    let other_hit = cache.get_unit(102, &other_key).expect("the second unit is served");
    assert_eq!(
        NativeBackend::from_features(&other_hit.target_features),
        NativeBackend::Llvm,
        "a record that does not name cranelift must resolve to the default backend"
    );
    assert!(cache.get_unit(101, &other_key).is_none(), "one unit must not answer another's key");
    assert!(cache.get_unit(102, &cl_key).is_none(), "one unit must not answer another's key");
}

/// `f(x: i64) -> i64 { x * 3 + 1 }` — the smallest shape that reaches a
/// backend through the real lowering path.
fn scalar_view() -> jx_ir::backend::mssa::PcssaFunctionView {
    use std::collections::BTreeMap;

    use jx_ir::backend::mssa::{BinOp, ConstImm, PcssaInst, PcssaOp};
    use jx_ir::ir::pcssa::block::Terminator;
    use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ParamId, ValueId};
    use jx_ir::ir::pcssa::value::ValueDefinition;

    let ty = MType::I64;
    jx_ir::backend::mssa::PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: ty,
        blocks: BTreeMap::from([(BlockId(0), vec![InstId(0), InstId(1)])]),
        insts: BTreeMap::from([
            (
                InstId(0),
                PcssaInst {
                    id: InstId(0),
                    op: PcssaOp::Bin { op: BinOp::Mul, ty, a: ValueId(0), b: ValueId(1) },
                    ty,
                },
            ),
            (
                InstId(1),
                PcssaInst {
                    id: InstId(1),
                    op: PcssaOp::Bin { op: BinOp::Add, ty, a: ValueId(2), b: ValueId(3) },
                    ty,
                },
            ),
        ]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(ValueId(4)) })]),
        value_defs: BTreeMap::from([
            (ValueId(0), ValueDefinition::Parameter(ParamId(0))),
            (ValueId(1), ValueDefinition::Constant(ConstantId(0))),
            (ValueId(2), ValueDefinition::Instruction(InstId(0))),
            (ValueId(3), ValueDefinition::Constant(ConstantId(1))),
            (ValueId(4), ValueDefinition::Instruction(InstId(1))),
        ]),
        params: vec![(ValueId(0), ty)],
        constants: BTreeMap::from([
            (ConstantId(0), (ty, ConstImm::Int(3))),
            (ConstantId(1), (ty, ConstImm::Int(1))),
        ]),
        edges: BTreeMap::new(),
    }
}

// ---------------------------------------------------------------------------
// 7. Measured against the LLVM artifact for the same program
// ---------------------------------------------------------------------------

/// The Cranelift artifact and the LLVM artifact for the *same* program
/// (`40 + 2`, completion 42) are compared on the numbers the performance
/// admission gates name: object size, image size, cold start, warm start and
/// steady-state execution.
///
/// This is a measurement, not a pass/fail: the gates are applied to a named
/// workload elsewhere. What it pins is that the Cranelift path is in the same
/// order of magnitude on every axis, and that both print the same answer.
#[test]
#[cfg(feature = "llvm-backend")]
fn measured_against_the_llvm_artifact_for_the_same_program() {
    use std::time::Instant;

    // Cranelift: `fn() -> i64 { 40 + 2 }`.
    let mut s = Shape::new(MType::I64);
    let a = s.iconst(40);
    let b = s.iconst(2);
    let r = s.iadd(a, b);
    s.ret(r);
    let cl = emit_shape("measure_cl", &s.f);

    // LLVM: the same program through the driver's own artifact path.
    let dir = scratch("measure_llvm");
    let js = dir.join("shape.js");
    fs::write(&js, "40+2;").unwrap();
    let out = dir.join("shape");
    let r = Command::new(env!("CARGO_BIN_EXE_jx"))
        .args([
            "--tier=metal-only",
            "-o",
            out.to_str().unwrap(),
            js.to_str().unwrap(),
        ])
        .output()
        .expect("run the driver");
    assert!(
        r.status.success(),
        "the LLVM artifact path declined `40+2;`: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    let llvm_exe = out.clone();
    let llvm_object = dir.join("shape.o");
    let llvm_manifest = dir.join("shape.jxma");
    assert!(llvm_exe.exists() && llvm_object.exists() && llvm_manifest.exists());

    // Both print the same thing, and both run with no environment.
    let cl_out = printed(&run_clean(cl.exe()));
    let llvm_out = printed(&run_clean(&llvm_exe));
    assert_eq!(cl_out, "42");
    assert_eq!(llvm_out, "42");

    let cl_obj = fs::metadata(cl.object()).unwrap().len();
    let llvm_obj = fs::metadata(&llvm_object).unwrap().len();
    let cl_img = fs::metadata(cl.exe()).unwrap().len();
    let llvm_img = fs::metadata(&llvm_exe).unwrap().len();
    let cl_man = fs::metadata(cl.manifest()).unwrap().len();
    let llvm_man = fs::metadata(&llvm_manifest).unwrap().len();

    // The LLVM manifest is the reference container; the Cranelift one is the
    // same container plus the backend label, so it is a little larger.
    let llvm_m = MetalArtifactManifest::decode(&fs::read(&llvm_manifest).unwrap()).unwrap();
    assert_eq!(llvm_m.backend, "llvm");
    assert_eq!(cl.art.manifest.backend, "cranelift");

    // Cold start (first exec after the link) and warm start, both backends.
    let cold_cl = timed(cl.exe());
    let cold_llvm = timed(&llvm_exe);
    let warm_cl = timed(cl.exe());
    let warm_llvm = timed(&llvm_exe);

    eprintln!(
        "artifact size  : cranelift object={cl_obj}B image={cl_img}B manifest={cl_man}B | \
         llvm object={llvm_obj}B image={llvm_img}B manifest={llvm_man}B"
    );
    eprintln!(
        "startup        : cranelift cold={cold_cl:?} warm={warm_cl:?} | \
         llvm cold={cold_llvm:?} warm={warm_llvm:?}"
    );

    // Sanity, not a gate: both are small, both start fast, and neither is
    // carrying a runtime library around.
    assert!(cl_img < 1 << 20 && llvm_img < 1 << 20, "a 42-computing artifact is tiny");
    assert!(cold_cl < std::time::Duration::from_secs(5));
    assert!(cold_llvm < std::time::Duration::from_secs(5));
}

/// Median wall-clock of one standalone run.
fn timed(exe: &Path) -> std::time::Duration {
    let mut best = std::time::Duration::MAX;
    for _ in 0..5 {
        let started = Instant::now();
        let out = run_clean(exe);
        let elapsed = started.elapsed();
        assert_eq!(printed(&out), "42");
        best = best.min(elapsed);
    }
    best
}
// ---------------------------------------------------------------------------
// 8. The proof-gated AOT emit stage — opt-in, default off
// ---------------------------------------------------------------------------

/// The proof-gated stage, wired into Cranelift artifact emission behind one
/// environment variable — the same variable, and the same gate, the LLVM
/// backend landed in `backend::llvm::pipeline`.
///
/// The stage itself (`run_proof_gated_stage` in `backend::cranelift::pipeline`)
/// had no caller on the emit path: the artifact path is handed an
/// already-lowered JX-MSSA function, so by the time emission runs there is no
/// PC-SSA left in scope to offer it. The image therefore travels through a
/// thread-local registry the emit path consumes, and the stage re-lowers what
/// it was given.
///
/// What this section pins:
///
/// 1. **Default off, and an explicit refusal is the default.** `=0` is not a
///    weaker opt-in; the object, the image and the manifest must match a
///    plain emission byte for byte, and the stock object carries no record
///    section at all.
/// 2. **An opt-in emission is still a correct artifact.** It is gated by the
///    path's own admission checks, still linked, still runs with no
///    environment, and still prints what node prints for the same program —
///    and it now carries a `.jxproof` record naming the passes that ran,
///    which the manifest's hashes cover.
/// 3. **The wiring is real.** The emit path lowers *what was staged*: two
///    different staged images give two different objects, and one staged
///    image gives the same object twice.
/// 4. **The gate is a proof gate.** A well-witnessed image applies the
///    typed-memory pass and the transform survives the independent replay; a
///    forged `InBounds` payload is rolled back and the artifact says so; a
///    view that cannot be projected at all is offered nothing and installs
///    nothing.
/// 5. **Cross-backend parity.** The same staged image through this path and
///    through the LLVM emitter's staged path produces the same per-pass
///    counts, and both artifacts compute the same answer.

/// The gate's environment variable, named once so a test cannot drift from
/// the backend's own spelling.
const GATE_ENV: &str = PROOF_GATED_EMIT_ENV;

/// Serializes the in-process tests that flip the gate.
///
/// The gate is read from the process environment, so an in-process test has
/// to set it. Every subprocess this suite spawns starts from a scrubbed or
/// empty environment, so the only thing that can observe a flipped gate is
/// another in-process test — and this lock is what keeps those from
/// overlapping.
static GATE_LOCK: Mutex<()> = Mutex::new(());

/// Restores the gate on the way out, panic or no panic.
struct GateRestore(Option<std::ffi::OsString>);

impl Drop for GateRestore {
    fn drop(&mut self) {
        match &self.0 {
            Some(v) => std::env::set_var(GATE_ENV, v),
            None => std::env::remove_var(GATE_ENV),
        }
    }
}

/// Run `body` with the gate set to exactly `value`.
fn with_gate_value<T>(value: &str, body: impl FnOnce() -> T) -> T {
    let _guard = GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = GateRestore(std::env::var_os(GATE_ENV));
    std::env::set_var(GATE_ENV, value);
    body()
}

/// Run `body` with the gate explicitly on or off.
fn with_gate<T>(on: bool, body: impl FnOnce() -> T) -> T {
    let _guard = GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = GateRestore(std::env::var_os(GATE_ENV));
    if on {
        std::env::set_var(GATE_ENV, "1");
    } else {
        std::env::remove_var(GATE_ENV);
    }
    body()
}

/// Read the proof-gated record off an emitted object, or `None` when the
/// object carries no record section at all.
///
/// The record is a plain `key value` text block in its own ELF section, so a
/// reader finds it without parsing anything else — and because the manifest
/// hashes the object, neither half can be swapped without the other noticing.
fn proof_gated_record(object: &[u8]) -> Option<String> {
    let secs = elf_sections(object).unwrap_or_else(|e| panic!("elf sections: {e}"));
    let sec = secs.iter().find(|s| s.name == PROOF_GATED_RECORD_SECTION)?;
    let bytes = object
        .get(sec.offset..sec.offset.checked_add(sec.size)?)
        .unwrap_or_else(|| {
            panic!(
                "the {PROOF_GATED_RECORD_SECTION} section is outside the object (offset {} size {})",
                sec.offset, sec.size
            )
        });
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    Some(String::from_utf8_lossy(&bytes[..end]).into_owned())
}

/// What node prints for `expr` — the oracle for "the artifact answers what
/// the program answers".
fn node_stdout(expr: &str) -> String {
    let out = Command::new("node")
        .arg("-e")
        .arg(format!("console.log({expr})"))
        .output()
        .expect("run node");
    assert!(out.status.success(), "node failed on {expr}");
    String::from_utf8_lossy(&out.stdout).trim_end().to_string()
}

// ---------------------------------------------------------------------------
// The staged images
// ---------------------------------------------------------------------------

/// The typed-array buffer.
const BUF: ValueId = ValueId(1);
/// The element index.
const IDX: ValueId = ValueId(2);
/// The load's result.
const OUT: ValueId = ValueId(3);
/// The add's result — what the function returns.
const SUM: ValueId = ValueId(4);
/// The load instruction.
const LOAD: InstId = InstId(0);
/// The add instruction.
const ADD: InstId = InstId(1);

/// The M3 kernel shape as a *machine* view that still carries the
/// pre-lowering semantic op under a staged tag.
///
/// The buffer and the index are **constants**, not parameters: the artifact
/// path's deployment shim calls the entry with no arguments, so a
/// parameterised staged image is refused there exactly as a parameterised
/// caller function is (pinned by
/// `a_parameterised_staged_entry_is_refused` below). The tagged op lowers to
/// the documented boundary fallback, so it is staged beside a real scalar add
/// that *is* the function's answer — the image has to be lowerable and
/// verifiable, not merely interesting.
fn staged_ta_load_view() -> PcssaFunctionView {
    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: MType::I64,
        blocks: BTreeMap::from([(BlockId(0), vec![LOAD, ADD])]),
        insts: BTreeMap::from([
            (
                LOAD,
                PcssaInst {
                    id: LOAD,
                    op: PcssaOp::Other {
                        tag: staged_tag::TYPED_ARRAY_LOAD,
                        operands: vec![BUF, IDX],
                    },
                    ty: MType::Ptr,
                },
            ),
            (
                ADD,
                PcssaInst {
                    id: ADD,
                    op: PcssaOp::Bin {
                        op: BinOp::Add,
                        ty: MType::I64,
                        a: BUF,
                        b: IDX,
                    },
                    ty: MType::I64,
                },
            ),
        ]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(SUM) })]),
        value_defs: BTreeMap::from([
            (OUT, ValueDefinition::Instruction(LOAD)),
            (SUM, ValueDefinition::Instruction(ADD)),
            (BUF, ValueDefinition::Constant(ConstantId(0))),
            (IDX, ValueDefinition::Constant(ConstantId(1))),
        ]),
        params: vec![],
        constants: BTreeMap::from([
            (ConstantId(0), (MType::I64, ConstImm::Int(0x1000))),
            (ConstantId(1), (MType::I64, ConstImm::Int(7))),
        ]),
        edges: BTreeMap::new(),
    }
}

/// A second, deliberately different staged image: `6 * 7`.
///
/// Exists so a test can show the emit path lowers *what was staged* rather
/// than passing a caller's function through: two different images must give
/// two different objects.
fn staged_scalar_view() -> PcssaFunctionView {
    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: MType::I64,
        blocks: BTreeMap::from([(BlockId(0), vec![InstId(0)])]),
        insts: BTreeMap::from([(
            InstId(0),
            PcssaInst {
                id: InstId(0),
                op: PcssaOp::Bin {
                    op: BinOp::Mul,
                    ty: MType::I64,
                    a: ValueId(1),
                    b: ValueId(2),
                },
                ty: MType::I64,
            },
        )]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(ValueId(3)) })]),
        value_defs: BTreeMap::from([
            (ValueId(1), ValueDefinition::Constant(ConstantId(0))),
            (ValueId(2), ValueDefinition::Constant(ConstantId(1))),
            (ValueId(3), ValueDefinition::Instruction(InstId(0))),
        ]),
        params: vec![],
        constants: BTreeMap::from([
            (ConstantId(0), (MType::I64, ConstImm::Int(6))),
            (ConstantId(1), (MType::I64, ConstImm::Int(7))),
        ]),
        edges: BTreeMap::new(),
    }
}

/// The same image with a parameter, the shape a driver bridge would stage for
/// a real kernel: `fn(buf: i64, idx: i64) -> i64`.
fn staged_parameterised_view() -> PcssaFunctionView {
    let mut view = staged_ta_load_view();
    view.value_defs
        .insert(BUF, ValueDefinition::Parameter(jx_ir::ir::pcssa::ids::ParamId(0)));
    view.params = vec![(BUF, MType::I64)];
    view
}

/// Every witness the T1 typed-array rewrite needs.
fn full_witnesses() -> HashSet<T1Fact> {
    [
        T1Fact::NonNull(BUF),
        T1Fact::TypedArrayKind(BUF, "Float64Array"),
        // The one legal derivation the pass performs: `TypedArrayKind` is
        // the exact-type claim in another shape.
        T1Fact::ExactType(BUF, "Float64Array"),
        T1Fact::StableBacking(BUF),
        T1Fact::GcPin(BUF),
        T1Fact::ExactInteger(IDX),
        T1Fact::IntRange(IDX, 0, 99),
        // Half-open: the inclusive interval [0, 99] is licensed by [0, 100).
        T1Fact::InBounds(IDX, 0, 100),
        T1Fact::NoByteOffsetOverflow(BUF, IDX, 8),
    ]
    .into_iter()
    .collect()
}

/// The forged set: an `InBounds` payload the proven index interval escapes.
///
/// The producer's own fact gate accepts a payload that is merely not
/// self-contradictory; the *independent* checker additionally requires the
/// proven interval to sit strictly inside the half-open payload. `[0, 99]`
/// against `[0, 50)` is exactly the `index >= length` trap finding F3 is
/// about, so only the replay catches it.
fn forged_witnesses() -> HashSet<T1Fact> {
    let mut w = full_witnesses();
    w.remove(&T1Fact::InBounds(IDX, 0, 100));
    w.insert(T1Fact::InBounds(IDX, 0, 50));
    w
}

/// A complete `T1Fact` → `FactId` map: every fact a pass records must be
/// nameable, or the C3/F6 packaging gate refuses the artifact.
fn fact_ids(supplied: &HashSet<T1Fact>) -> BTreeMap<T1Fact, FactId> {
    supplied
        .iter()
        .enumerate()
        .map(|(n, f)| (*f, FactId(n as u64 + 1)))
        .collect()
}

/// The fact-family names the stage's skip check reads. Documentation only —
/// the stage tests emptiness, never names.
fn fact_names(supplied: &HashSet<T1Fact>) -> Vec<&'static str> {
    let mut names: Vec<&'static str> = supplied
        .iter()
        .map(|f| match f {
            T1Fact::NonNull(_) => "NonNull",
            T1Fact::ExactType(..) => "ExactType",
            T1Fact::ExactInteger(_) => "ExactInteger",
            T1Fact::IntRange(..) => "IntRange",
            T1Fact::InBounds(..) => "InBounds",
            T1Fact::StableBacking(_) => "StableBacking",
            T1Fact::GcPin(_) => "GcPin",
            T1Fact::TypedArrayKind(..) => "TypedArrayKind",
            T1Fact::NoByteOffsetOverflow(..) => "NoByteOffsetOverflow",
            _ => "Fact",
        })
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// The generic (pre-transform) effect summary for the staged load.
///
/// A typed-array load reads the buffer's elements and does not re-enter —
/// which is precisely the property T1 needs before it may replace it with a
/// raw access. An instruction left out of the map is not the same as one
/// left pure: the passes fill a hole conservatively, which refuses the
/// rewrite rather than guessing.
fn ta_load_effects() -> std::collections::HashMap<InstId, EffectSummary> {
    let mut e = EffectSummary::pure();
    e.reads.insert(Location::Elements(BUF));
    std::collections::HashMap::from([(LOAD, e)])
}

/// Stage `view` and compile it through the proof-gated path, in-process.
fn emit_staged_object(view: &PcssaFunctionView, supplied: HashSet<T1Fact>) -> Vec<u8> {
    with_gate(true, || {
        clear_staged_functions();
        let witnesses = WitnessTables {
            t1_supplied: supplied.clone(),
            t1_fact_ids: fact_ids(&supplied),
            ..WitnessTables::default()
        };
        stage_proof_gated_function(StagedFunction::new(
            view.clone(),
            ta_load_effects(),
            witnesses,
            fact_names(&supplied),
        ));
        compile_object_staged(CraneliftOptLevel::Aggressive)
            .unwrap_or_else(|e| panic!("proof-gated emit: {e}"))
            .object
    })
}

/// **An explicit refusal of the stage emits the stock bytes.**
///
/// The gate is a policy, and a policy that is off has to be
/// indistinguishable from a build that never heard of it. `JX_PROOF_GATED_
/// EMIT=0` is not a weaker opt-in; it is the default, and the object, the
/// linked image and the manifest must all match a plain emission byte for
/// byte — and the stock object must carry no record section at all.
#[test]
fn an_explicit_refusal_of_the_stage_emits_the_stock_bytes() {
    let stock = with_gate(false, || emit_shape("gate-off-stock", &arith_i64()));
    let refused = with_gate_value("0", || emit_shape("gate-off-explicit", &arith_i64()));
    assert_eq!(
        refused.art.object, stock.art.object,
        "an explicit refusal must emit the stock object"
    );
    assert_eq!(
        refused.art.image, stock.art.image,
        "an explicit refusal must link the stock image"
    );
    assert_eq!(
        refused.art.manifest_bytes, stock.art.manifest_bytes,
        "an explicit refusal must write the stock manifest"
    );
    assert!(
        proof_gated_record(&stock.art.object).is_none(),
        "a stock object carries no proof-gated record"
    );
    assert!(
        !proof_gated_emit_requested() || std::env::var(GATE_ENV).is_ok(),
        "the gate reading is the environment's, nothing else"
    );
}

/// **An opt-in emission records the stage and still answers node.**
///
/// Opting in must not cost correctness: the artifact is still gated by the
/// path's own admission checks, still linked, still runs with no environment
/// at all, and still prints exactly what node prints for the same program.
/// What it gains is a statement about itself — the `.jxproof` record naming
/// the passes that ran — which the manifest's hashes then cover.
#[test]
fn an_opt_in_emit_records_the_stage_and_still_answers_the_reference() {
    // `arith_i64` is `(5 * 3 + 9) - 7` = 17.
    let emitted = with_gate(true, || emit_shape("gate-on-record", &arith_i64()));
    let record = proof_gated_record(&emitted.art.object)
        .unwrap_or_else(|| panic!("no {PROOF_GATED_RECORD_SECTION} section in the opt-in object"));
    assert!(
        record.contains("jx-proof-gated-emit 1"),
        "the record must name itself: {record}"
    );
    assert!(
        record.contains("enabled 1"),
        "the record must say the stage was admitted: {record}"
    );
    // Nothing was staged, so the honest account is a stage that ran over no
    // function — and the caller's own function is what compiled.
    assert!(
        record.contains("functions 0"),
        "the record must account for what it was offered: {record}"
    );
    assert!(
        record.contains("installed 0") && record.contains("declined 0"),
        "nothing was installed because nothing was staged: {record}"
    );

    // Still a correct artifact: linked, runnable with no environment, and
    // answering what node answers for the same program.
    let out = run_clean(emitted.exe());
    assert_eq!(printed(&out), node_stdout("(5*3+9)-7"));
}

/// **The opt-in artifact is built from the staged image.**
///
/// This is what makes the wiring real rather than decorative: the emit path
/// lowers *what was staged*, verifies it, and emits that. Two different
/// staged images must give two different objects, and one staged image must
/// give the same object twice.
#[test]
fn the_opt_in_artifact_is_built_from_the_staged_image() {
    let load = emit_staged_object(&staged_ta_load_view(), HashSet::new());
    let scalar = emit_staged_object(&staged_scalar_view(), HashSet::new());
    assert_ne!(
        load, scalar,
        "two different staged images must lower to two different objects"
    );

    let again = emit_staged_object(&staged_ta_load_view(), HashSet::new());
    assert_eq!(load, again, "one staged image must emit identically twice");

    let record = proof_gated_record(&load).expect("the staged object carries a record");
    assert!(
        record.contains("functions 1"),
        "the staged image must have been offered: {record}"
    );
    // No established fact, so the stage skipped it before any pass saw it —
    // counted, not silently dropped.
    assert!(
        record.contains("skipped 1"),
        "a factless image must be skipped and counted: {record}"
    );
    assert!(
        record.contains("installed 0"),
        "a skipped image installs nothing: {record}"
    );
}

/// **A well-witnessed staged image applies the typed-memory pass.**
///
/// The stage is not a no-op: with the witnesses T1 needs, the pass applies
/// its transform and the transform survives the independent replay. The
/// account in the artifact is the evidence — and the artifact still runs,
/// computing the staged image's answer.
#[test]
fn a_well_witnessed_staged_image_applies_the_typed_memory_pass() {
    let supplied = full_witnesses();
    let object = emit_staged_object(&staged_ta_load_view(), supplied);
    let record = proof_gated_record(&object).expect("the staged object carries a record");
    assert!(
        record.contains("pass jx-typed-memory-eliminate applied 1 fallback 0 verified 1"),
        "the pass must apply, fall back nowhere, and be verified: {record}"
    );
    // T1 refines the effect map, and the machine view carries no effect map,
    // so there is nothing to carry back: the install is a success, not a
    // refusal.
    assert!(
        record.contains("installed 1") && record.contains("declined 0"),
        "an unchanged image installs cleanly: {record}"
    );

    // And the whole path still ships a runnable artifact for the staged
    // image: `0x1000 + 7`, which is what node prints too.
    let dir = scratch("gate-on-staged-run");
    let out = dir.join("shape");
    let art = with_gate(true, || {
        clear_staged_functions();
        let witnesses = WitnessTables {
            t1_supplied: full_witnesses(),
            t1_fact_ids: fact_ids(&full_witnesses()),
            ..WitnessTables::default()
        };
        stage_proof_gated_function(StagedFunction::new(
            staged_ta_load_view(),
            ta_load_effects(),
            witnesses,
            fact_names(&full_witnesses()),
        ));
        // The caller's function is ignored when something is staged, exactly
        // as the LLVM emitter ignores the caller's module.
        emit_with_key(&const_i64(), CraneliftOptLevel::Aggressive, &out, [0u8; 32], false, None)
            .unwrap_or_else(|e| panic!("proof-gated artifact emission failed: {e}"))
    });
    assert_eq!(printed(&run_clean(&art.exe_path)), node_stdout("0x1000 + 7"));
    assert_eq!(art.manifest.backend, "cranelift");
}

/// **The stage itself reports what the artifact records.**
///
/// The `.jxproof` section is derived from the stage's own report, so the two
/// must agree. Driving the stage directly and reading its report is the
/// independent check that the artifact is not describing something that did
/// not happen — and that the gate really is read from the environment.
#[test]
fn the_stage_itself_reports_what_the_artifact_records() {
    let supplied = full_witnesses();
    let outcome = with_gate(true, || {
        assert!(
            proof_gated_emit_requested(),
            "the gate must be readable from the environment"
        );
        clear_staged_functions();
        let witnesses = WitnessTables {
            t1_supplied: supplied.clone(),
            t1_fact_ids: fact_ids(&supplied),
            ..WitnessTables::default()
        };
        stage_proof_gated_function(StagedFunction::new(
            staged_ta_load_view(),
            ta_load_effects(),
            witnesses,
            fact_names(&supplied),
        ));
        run_proof_gated_emit_stage(CraneliftOptLevel::Aggressive, take_staged_functions())
    });
    let report: &ProofGatedEmitReport = &outcome.report;
    assert!(report.enabled, "the stage must have been admitted");
    assert_eq!(report.functions, 1);
    assert_eq!(report.skipped, 0, "the image has established facts");
    assert_eq!(report.unprojectable, 0);
    assert_eq!(report.installed, 1);
    assert_eq!(report.declined_installs, 0);
    let typed = report
        .passes
        .iter()
        .find(|p| p.name == "jx-typed-memory-eliminate")
        .expect("every declared pass must be accounted for");
    assert_eq!(
        (typed.applied, typed.fallback, typed.verified),
        (1, 0, 1),
        "the transform must apply, fall back nowhere, and be verified"
    );

    // The artifact's record is exactly this report, rendered.
    let object = emit_staged_object(&staged_ta_load_view(), supplied);
    let recorded = proof_gated_record(&object).expect("the staged object carries a record");
    let expected = String::from_utf8_lossy(&report.record_bytes())
        .trim_end_matches('\0')
        .to_owned();
    assert_eq!(recorded, expected, "the artifact must describe the stage that ran");
}

/// **A forged witness applies no pass.**
///
/// Finding F3: a valid-looking fact is not a valid rewrite. The producer's
/// own gate accepts an `InBounds` payload that is merely not
/// self-contradictory; the independent checker additionally requires the
/// proven index interval to sit strictly inside the half-open payload. The
/// forged set below is refused by the replay, and the artifact says so.
#[test]
fn a_forged_witness_applies_no_pass() {
    let supplied = forged_witnesses();
    let object = emit_staged_object(&staged_ta_load_view(), supplied);
    let record = proof_gated_record(&object).expect("the staged object carries a record");
    assert!(
        record.contains("pass jx-typed-memory-eliminate applied 0"),
        "a forged payload must be rolled back, not installed: {record}"
    );
    assert!(
        record.contains("fallback 1"),
        "the refused site must fall back to the generic path: {record}"
    );
    // The view was left exactly as staged, so the install still succeeds —
    // the generic path is what ships, which is always a correct answer.
    assert!(
        record.contains("installed 1"),
        "an unchanged view installs cleanly: {record}"
    );
}

/// **A view that cannot be projected is offered nothing.**
///
/// Fail-closed at the stage's own door: an edge table that does not rebuild
/// means the image cannot be projected into the semantic vocabulary, and the
/// only way to hand the chain an image would be to invent one. The function
/// is counted, the chain never sees it, nothing is installed, and the object
/// is still emitted — the generic path is what ships.
#[test]
fn an_unprojectable_view_installs_nothing() {
    let mut broken = staged_ta_load_view();
    // An edge whose id is not the dense id the rebuild hands out.
    broken.edges.insert(EdgeId(5), (BlockId(0), BlockId(0)));
    let object = emit_staged_object(&broken, full_witnesses());
    let record = proof_gated_record(&object).expect("the staged object carries a record");
    assert!(
        record.contains("functions 1"),
        "the image was offered to the stage: {record}"
    );
    assert!(
        record.contains("unprojectable 1"),
        "an unprojectable view must be named, not silently dropped: {record}"
    );
    assert!(
        record.contains("installed 0") && record.contains("declined 0"),
        "nothing was installed: {record}"
    );
    for pass in [
        "jx-typed-memory-eliminate",
        "jx-guard-specialize",
        "jx-bounded-inline",
        "jx-const-arg-specialize",
        "jx-fp-reassoc",
    ] {
        assert!(
            record.contains(&format!("pass {pass} applied 0 fallback 0 verified 0")),
            "{pass} must have applied nothing: {record}"
        );
    }
}

/// **A parameterised staged entry is refused, not shipped.**
///
/// The deployment shim declares the entry `(void)`, so a parameterised
/// staged image would be called with garbage in the argument registers. The
/// admission rule is the caller-function rule, unchanged by the stage: the
/// emission refuses before anything is written.
#[test]
fn a_parameterised_staged_entry_is_refused() {
    let err = with_gate(true, || {
        clear_staged_functions();
        stage_proof_gated_function(StagedFunction::new(
            staged_parameterised_view(),
            ta_load_effects(),
            WitnessTables::default(),
            Vec::new(),
        ));
        compile_object_staged(CraneliftOptLevel::Aggressive)
            .expect_err("a parameterised staged entry must be refused")
    });
    assert!(
        err.contains("parameter"),
        "the refusal must name the shim rule: {err}"
    );
}

/// **The staged path refuses when the host did not opt in.**
///
/// The gate is the whole admission: a stock caller has no business reaching
/// the staged path, and the refusal names the variable rather than falling
/// back to something the caller did not ask for.
#[test]
fn the_staged_path_refuses_without_the_gate() {
    let err = with_gate(false, || {
        compile_object_staged(CraneliftOptLevel::Aggressive)
            .expect_err("the staged path must refuse without the gate")
    });
    assert!(
        err.contains(GATE_ENV),
        "the refusal must name the gate: {err}"
    );
}

/// **Two opt-in emissions are byte-identical.**
///
/// An AOT artifact cache is keyed on content. If the proof-gated path made
/// the bytes depend on *which process* built them, every rebuild would miss
/// the cache — and worse, the object a hit served would not be the object
/// that was verified.
#[test]
fn two_opt_in_emits_are_byte_identical() {
    let a = with_gate(true, || emit_shape("gate-det-a", &loop_i64()));
    let b = with_gate(true, || emit_shape("gate-det-b", &loop_i64()));
    assert_eq!(
        a.art.object, b.art.object,
        "the object must be reproducible"
    );
    assert_eq!(
        a.art.manifest_bytes, b.art.manifest_bytes,
        "the manifest is derived from the object and follows"
    );
    assert_eq!(a.art.image, b.art.image, "the linked image must be reproducible too");
    // Both still answer the loop's sum, which is what node answers too.
    assert_eq!(printed(&run_clean(a.exe())), node_stdout("(function(){let s=0;for(let i=0;i<100;i++)s+=i;return s})()"));
}

// ---------------------------------------------------------------------------
// 9. Cross-backend: one staged image, both emit paths
// ---------------------------------------------------------------------------

#[cfg(feature = "llvm-backend")]
mod cross_backend_emit {
    use super::*;
    use jx_ir::artifact::format::{StackMap, TargetFeatures, UnwindInfo};
    use jx_ir::artifact::install::install_native_variant;
    use jx_ir::backend::llvm::emit::{
        elf_sections as llvm_elf_sections, link_text_image as llvm_link_text_image, LlvmEmitter,
    };
    use jx_ir::backend::llvm::pipeline::{
        clear_staged_functions as llvm_clear_staged, stage_proof_gated_function as llvm_stage,
        StagedFunction as LlvmStagedFunction, PROOF_GATED_RECORD_SECTION as LLVM_RECORD_SECTION,
    };

    /// Read the LLVM backend's record off its object.
    fn llvm_record(object: &[u8]) -> String {
        let secs = llvm_elf_sections(object).expect("llvm elf sections");
        let sec = secs
            .iter()
            .find(|s| s.name == LLVM_RECORD_SECTION)
            .unwrap_or_else(|| panic!("no {LLVM_RECORD_SECTION} section in the LLVM object"));
        let bytes = &object[sec.offset..sec.offset + sec.size];
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).into_owned()
    }

    /// The per-pass lines of a record, in order — the part both backends
    /// render identically for the same image.
    fn pass_lines(record: &str) -> Vec<String> {
        record
            .lines()
            .filter(|l| l.starts_with("pass "))
            .map(str::to_string)
            .collect()
    }

    /// Install a linked image W^X and hand back its entry, exactly as the
    /// in-memory tier does.
    fn install_and_entry(code: Vec<u8>, entry: u64, tag: &str) -> *const u8 {
        let variant = NativeVariant {
            func_id: 0,
            bytecode_hash: [0u8; 32],
            summary_hashes: vec![],
            target_features: TargetFeatures {
                arch: "x86_64".into(),
                features: vec![],
            },
            abi_fingerprint: [0u8; 32],
            code,
            relocations: vec![],
            stack_maps: Vec::<StackMap>::new(),
            unwind_info: UnwindInfo {
                func_id: 0,
                frame_size: 0,
                spill_map: std::collections::HashMap::new(),
                gc_ref_offsets: vec![],
                continuation_links: vec![],
            },
        };
        let dir = std::env::temp_dir().join(format!("{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cache = ArtifactCache::new(dir).unwrap();
        let installed = install_native_variant(&variant, &cache).expect("install");
        unsafe { installed.code_ptr.add(entry as usize) }
    }

    /// **One staged image, both emit paths, the same account.**
    ///
    /// The second backend is not a second opinion about what is legal: the
    /// same image with the same witnesses, staged into both backends'
    /// registries and emitted through each, must produce the same per-pass
    /// counts — and both artifacts must compute the same answer.
    #[test]
    fn both_emit_paths_agree_on_the_staged_image() {
        let supplied = full_witnesses();
        let (cl_object, cl_record, llvm_object, llvm_rec) = with_gate(true, || {
            // Both registries, one image each. They are separate
            // thread-locals, so staging into one cannot leak into the other.
            clear_staged_functions();
            llvm_clear_staged();
            let witnesses = WitnessTables {
                t1_supplied: supplied.clone(),
                t1_fact_ids: fact_ids(&supplied),
                ..WitnessTables::default()
            };
            stage_proof_gated_function(StagedFunction::new(
                staged_ta_load_view(),
                ta_load_effects(),
                witnesses.clone(),
                fact_names(&supplied),
            ));
            llvm_stage(LlvmStagedFunction::new(
                staged_ta_load_view(),
                ta_load_effects(),
                witnesses,
                fact_names(&supplied),
            ));

            let cl = compile_object_staged(CraneliftOptLevel::Aggressive)
                .unwrap_or_else(|e| panic!("cranelift proof-gated emit: {e}"));
            let cl_record = proof_gated_record(&cl.object)
                .unwrap_or_else(|| panic!("no cranelift record"));
            let emitter = LlvmEmitter::new("x86_64-unknown-linux-gnu")
                .unwrap_or_else(|e| panic!("llvm emitter init: {e}"));
            let lv = emitter
                .emit_staged()
                .unwrap_or_else(|e| panic!("llvm proof-gated emit: {e}"));
            let lv_record = llvm_record(&lv.code);
            (cl.object, cl_record, lv.code, lv_record)
        });

        // The account is the same, pass for pass.
        assert_eq!(
            pass_lines(&cl_record),
            pass_lines(&llvm_rec),
            "both emit paths must account for the same stage run:\n  cranelift: {cl_record}\n  llvm:      {llvm_rec}"
        );
        assert!(
            cl_record.contains("pass jx-typed-memory-eliminate applied 1 fallback 0 verified 1"),
            "the typed-memory pass applied on the cranelift path: {cl_record}"
        );
        assert!(
            llvm_rec.contains("pass jx-typed-memory-eliminate applied 1 fallback 0 verified 1"),
            "the typed-memory pass applied on the llvm path: {llvm_rec}"
        );

        // And both artifacts compute the staged image's answer: `0x1000 + 7`.
        let expected = node_stdout("0x1000 + 7");

        // Cranelift: link the object flat and install it W^X.
        let cl_symbol = "jx_func_0";
        let cl_linked = jx_ir::backend::cranelift::emit::link_text_image(&cl_object, cl_symbol)
            .unwrap_or_else(|e| panic!("cranelift link: {e}"));
        let cl_entry = install_and_entry(cl_linked.image, cl_linked.entry, "cl-xbackend");
        let cl_answer = unsafe {
            let f: extern "C" fn() -> i64 = std::mem::transmute(cl_entry);
            f()
        };

        // LLVM: the same, through the LLVM backend's own linker.
        let lv_linked = llvm_link_text_image(&llvm_object, "jx_func_0")
            .unwrap_or_else(|e| panic!("llvm link: {e}"));
        let lv_entry = install_and_entry(lv_linked.image, lv_linked.entry, "llvm-xbackend");
        let lv_answer = unsafe {
            let f: extern "C" fn() -> i64 = std::mem::transmute(lv_entry);
            f()
        };

        assert_eq!(cl_answer.to_string(), expected, "the cranelift artifact must answer node");
        assert_eq!(lv_answer.to_string(), expected, "the llvm artifact must answer node");
    }
}

// ---------------------------------------------------------------------------
// 9. The C3/P9 summaries section (JXSM)
// ---------------------------------------------------------------------------
//
// A `.jxma` is finished by two independent producers. The packager appends the
// JXSM summaries section — one canonical `SummaryRecord` per function plus the
// whole-program `world_hash` — and a backend emitter appends the JXGM GC stack
// map trailer after the manifest has been signed. cert4 noted that only the
// packager path wrote the summaries section, so a Cranelift artifact carried
// none; these tests pin the emitter half: the Cranelift artifact now carries
// the same section an LLVM one does, in the same form, in the same order, and
// both load through the same walk and admit through the same rules.

use jx_ir::artifact::format::summaries::{
    ArtifactSummaries, SummaryAdmissionError, SUMMARIES_SECTION_VERSION,
};
use jx_ir::artifact::format::trailer::{walk_trailers, TrailerForm, TrailerKind};
use jx_ir::ir::summary::world_match::LoadingWorld;

/// The driver binary, for the LLVM artifact path this suite is the twin of.
fn jx() -> &'static str {
    env!("CARGO_BIN_EXE_jx")
}

/// The exact end of a `.jxma`'s own base container, read off its length word:
/// the only boundary a section-form section can start at.
fn jxma_base_end(bytes: &[u8]) -> usize {
    let len = u64::from_le_bytes(bytes[8..16].try_into().expect("a length word")) as usize;
    len + 16
}

/// The trailer order a finished `.jxma` presents: the base, then the JXSM
/// summaries section in section form, then the JXGM GC stack map trailer.
///
/// This is the layout the uniform trailer walk documents and the one
/// `Package::encode` writes, so a decoder that assumes either section is
/// outermost — or that either is present at all — reads both correctly.
fn assert_summaries_inside_the_gc_trailer(bytes: &[u8]) {
    let base_end = jxma_base_end(bytes);
    let walk = walk_trailers(bytes, Some(base_end)).expect("the container walks");
    assert_eq!(
        walk.order(),
        vec![TrailerKind::Summaries, TrailerKind::GcStackMaps],
        "the summaries section rides inside the GC trailer"
    );
    assert_eq!(
        walk.find(TrailerKind::Summaries).expect("located").form,
        TrailerForm::Section,
        "a container with a length word locates the section by form, not by a trailer"
    );
    assert_eq!(
        walk.find(TrailerKind::GcStackMaps).expect("located").form,
        TrailerForm::Trailer
    );
    assert_eq!(walk.base_len, base_end);
}

/// The summaries section a `.jxma` on disk carries.
fn shipped_summaries(path: &Path) -> ArtifactSummaries {
    MetalArtifactManifest::decode(&fs::read(path).unwrap())
        .expect("the container decodes")
        .summaries
        .expect("an artifact ships its summaries section")
}

/// A Cranelift artifact carries the JXSM summaries section beside its base
/// container, in the order the trailer walk expects, and the section is one
/// this build admits: the world hash is the hash of the records beside it, and
/// every record's world verdict is admissible.
#[test]
fn a_cranelift_artifact_carries_an_admissible_summaries_section() {
    let e = emit_shape("summaries_present", &arith_i64());
    let on_disk = fs::read(e.manifest()).unwrap();

    assert_summaries_inside_the_gc_trailer(&on_disk);

    let section = shipped_summaries(e.manifest());
    assert_eq!(section, e.art.summaries, "the shipped section is the built one");
    assert_eq!(section.version, SUMMARIES_SECTION_VERSION);
    assert_eq!(section.len(), 1, "one record for the entry function");
    section
        .verify_world_hash()
        .expect("the recorded world hash is the hash of the records beside it");
    section
        .verify_closure()
        .expect("the record declares no callee it cannot close");
    section
        .admit(&LoadingWorld::current())
        .expect("the artifact's own section admits into this world");

    // The record describes the unit this container ships.
    let rec = &section.records().expect("decodes")[0];
    assert_eq!(rec.name, e.art.manifest.entry_symbol);
    assert_eq!(rec.return_type, jx_ir::ir::types::Type::I64 { range: None });
    assert!(rec.param_types.is_empty(), "the entry takes no parameters");
    assert_eq!(rec.code_size_estimate, e.art.object.len() as u64);
    assert_eq!(rec.bytecode_hash, *blake3::hash(&e.art.object).as_bytes());
    assert!(rec.world.is_recorded(), "an unrecorded world is never admissible");

    // The base container is byte-unchanged: the sections are additive, so a
    // decoder that predates them reads exactly what it always read.
    assert!(
        on_disk.starts_with(&e.art.manifest.encode()),
        "the sections must ride after the base, never inside it"
    );
    assert_eq!(
        MetalArtifactManifest::decode(&on_disk[..jxma_base_end(&on_disk)]).unwrap(),
        e.art.manifest,
        "the base decodes to the manifest that was built"
    );
}

/// Both backends' artifacts carry the summaries section, and both load.
///
/// The section is a property of the *container*, not of the code generator: the
/// same `ArtifactSummaries` rides beside an LLVM-produced `.jxma` and a
/// Cranelift-produced one, in the same form and the same order, and both decode
/// through the same walk and admit through the same rules. The Cranelift half is
/// the emitter's own output; the LLVM half is a real LLVM artifact finished the
/// way the LLVM packager path finishes one — the packager appends the section,
/// the backend emitter appends the GC trailer after signing.
#[test]
#[cfg(feature = "llvm-backend")]
fn both_backends_artifacts_carry_the_summaries_section_and_both_load() {
    // Cranelift: the emitter attaches the section itself.
    let cl = emit_shape("summaries_cross_cl", &arith_i64());
    let cl_bytes = fs::read(cl.manifest()).unwrap();
    assert_summaries_inside_the_gc_trailer(&cl_bytes);
    let cl_manifest = MetalArtifactManifest::decode(&cl_bytes).expect("the cranelift container decodes");
    assert_eq!(cl_manifest.backend, "cranelift");
    let cl_section = cl_manifest.summaries.expect("the cranelift artifact carries its section");
    cl_section
        .admit(&LoadingWorld::current())
        .expect("the cranelift section admits");

    // LLVM: a real artifact from the driver, finished by the packager.
    let dir = scratch("summaries_cross_llvm");
    let src = dir.join("shape.js");
    fs::write(&src, "let a=1; let b=2; if(a<b){a=a+b;}else{a=a-b;} a;").unwrap();
    let out = dir.join("shape");
    let run = Command::new(jx())
        .args(["--tier=metal-only", "-o", out.to_str().unwrap(), src.to_str().unwrap()])
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn jx: {e}"));
    assert_eq!(run.status.code(), Some(0), "llvm artifact emission failed");
    let llvm_jxma = dir.join("shape.jxma");
    let llvm_bytes = fs::read(&llvm_jxma).expect("the llvm artifact wrote a manifest");

    // The packager's half: the same section, in section form, between the
    // signed base and the GC trailer the emitter already appended.
    let base_end = jxma_base_end(&llvm_bytes);
    let mut finished = llvm_bytes[..base_end].to_vec();
    jx_ir::artifact::format::summaries::append_section(&mut finished, &cl_section);
    finished.extend_from_slice(&llvm_bytes[base_end..]);
    assert_summaries_inside_the_gc_trailer(&finished);

    let llvm_manifest = MetalArtifactManifest::decode(&finished).expect("the llvm container decodes");
    assert_eq!(llvm_manifest.backend, "llvm");
    let llvm_section = llvm_manifest.summaries.expect("the llvm artifact carries its section");
    assert_eq!(llvm_section, cl_section, "the section is not backend-specific");
    llvm_section
        .admit(&LoadingWorld::current())
        .expect("the llvm section admits");

    // Both containers present the same shape and the same section.
    assert_eq!(
        MetalArtifactManifest::decode(&cl_bytes).unwrap().summaries,
        MetalArtifactManifest::decode(&finished).unwrap().summaries,
        "both backends carry the same summaries section"
    );
}

/// The cache admits a Cranelift artifact's summaries section.
///
/// Two things are pinned. First, the section the emitter produces is admissible
/// into the world this cache actually loads into — the exact check
/// `ArtifactCache::admit_summaries` makes, made here against the cache's own
/// loading world rather than a stand-in. Second, the artifact's container is a
/// valid package file for a unit admission: the unit is served, so attaching the
/// section never turns a loadable artifact into a refused one.
#[test]
fn the_cache_admits_a_cranelift_artifacts_summaries_section() {
    let e = emit_shape("summaries_cache", &arith_i64());
    let on_disk = fs::read(e.manifest()).unwrap();

    let mut cache = ArtifactCache::new(e.dir.clone()).unwrap();
    e.art.summaries
        .admit(&cache.current_world().loading_world())
        .expect("the artifact's summaries admit into the cache's loading world");

    // The unit path: the artifact's container is the package file a unit's
    // admission reads, and the unit is served.
    let obj_hash: [u8; 32] = blake3::hash(&e.art.object).into();
    let packages = e.dir.join("packages");
    fs::create_dir_all(&packages).unwrap();
    fs::write(packages.join(hex::encode(obj_hash)), &on_disk).unwrap();
    let unit = cached_unit(&e.dir, 101, &e.art.object, e.art.target_features.clone());
    cache.put_unit(101, unit).unwrap();
    assert!(
        cache.get_unit(101, &obj_hash).is_some(),
        "a unit whose package carries the artifact's summaries section is still served"
    );
    assert!(
        cache.find_unit(101, &obj_hash).is_ok(),
        "the read-only probe agrees with the serving path"
    );
}

/// A tampered summaries section is refused, not skimmed for the parts that
/// happen to still parse. Two edits, two refusals: a record whose content no
/// longer matches its own hash, and a world hash that is no longer the hash of
/// the records beside it.
#[test]
fn a_tampered_summaries_section_is_refused() {
    let e = emit_shape("summaries_tamper", &arith_i64());
    let clean = fs::read(e.manifest()).unwrap();
    let base_end = jxma_base_end(&clean);
    let body_len = u64::from_le_bytes(
        clean[base_end + 8..base_end + 16].try_into().expect("a section length"),
    ) as usize;
    let body = base_end + 16;

    // 1. A byte inside the first record's canonical encoding. The framing still
    //    locates the section; the section's own rules refuse it.
    let mut edited = clean.clone();
    edited[body + 24 + 20] ^= 0xFF;
    match MetalArtifactManifest::decode(&edited) {
        // The canonical re-encode check refused it on the way in.
        Err(_) => {}
        // The framing survived, so the section's own rules must refuse it.
        Ok(m) => {
            let err = m
                .summaries
                .expect("the section is still located")
                .admit(&LoadingWorld::current())
                .expect_err("a record that no longer matches its own hash must be refused");
            assert!(
                matches!(
                    err,
                    SummaryAdmissionError::Decode { .. } | SummaryAdmissionError::Tampered { .. }
                ),
                "got {err:?}"
            );
        }
    }

    // 2. The last byte of the world hash. The container still decodes — the
    //    body is still its own canonical encoding — but the recorded
    //    whole-program identity is no longer the identity of the records beside
    //    it, which is exactly what admission re-derives.
    let mut stale = clean.clone();
    stale[body + body_len - 1] ^= 0xFF;
    let err = MetalArtifactManifest::decode(&stale)
        .expect("the framing survives; only the content moved")
        .summaries
        .expect("the section is still located")
        .admit(&LoadingWorld::current())
        .expect_err("a stale world hash must be refused");
    assert!(
        matches!(err, SummaryAdmissionError::StaleWorldHash { .. }),
        "got {err:?}"
    );
}

/// The summaries section does not disturb the deployed image: the artifact
/// still links, still needs nothing but the C runtime, and still prints the
/// value the in-memory path computes.
#[test]
fn the_standalone_image_is_unaffected_by_the_summaries_section() {
    let e = emit_shape("summaries_standalone", &arith_i64());
    let image = fs::read(e.exe()).unwrap();

    let needed = elf_needed_libraries(&image).expect("the image has a dynamic section");
    assert!(
        needed.iter().any(|l| l.contains("libc.so")),
        "the artifact must depend on the C runtime, got {needed:?}"
    );
    for lib in &needed {
        let upper = lib.to_uppercase();
        assert!(
            !upper.contains("LLVM") && !upper.contains("CRANELIFT"),
            "the deployed artifact must not need a code generator: {lib}"
        );
    }

    let out = run_clean(e.exe());
    assert_eq!(printed(&out), "17", "the section must not change the answer");
    // And the container it was emitted beside really does carry the section.
    assert!(shipped_summaries(e.manifest()).len() == 1);
}
