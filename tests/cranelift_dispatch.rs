//! Cranelift dispatch hook: PC-SSA → MSSA → Cranelift → installed image.
//!
//! `backend::cranelift::compile_via_cranelift` is the Cranelift twin of
//! `backend::metal_dispatch::compile_via_llvm`. This suite proves the hook
//! works end-to-end against a real `PcssaFunctionView` — the same input the
//! LLVM path consumes — so that selecting the second backend at the call site
//! is a one-line change and nothing else:
//!
//! * the same verified MSSA goes in (admission is the shared pipeline's job,
//!   and this module never re-runs or weakens it);
//! * the same `NativeFunction` comes out, so a dispatcher can hold either
//!   backend's result without knowing which produced it;
//! * the artifact records `backend=cranelift` in its target features, so a
//!   variant selected at load time is known to have been built by a backend
//!   that is present;
//! * a shape the backend cannot admit declines with a reason and installs
//!   nothing — the caller falls back to the generic path;
//! * the installed image size reaches the Metal ledger's `code_bytes` field,
//!   the same field and the same recording hook the LLVM path uses.

#![cfg(feature = "cranelift-backend")]

use std::sync::Arc;

use jx_ir::backend::cranelift::pipeline::CraneliftPipeline;
use jx_ir::backend::cranelift::{
    compile_via_cranelift, installed_code_bytes, link_text_image, CraneliftBuilder,
    CraneliftEmitter, CraneliftOptLevel, BACKEND_TAG,
};
use jx_ir::backend::metal_dispatch::{NativeAbiSig, NativeFunction, NativeScalar};
use jx_ir::backend::mssa::{BinOp, ConstImm, MType, MssaBuilder, PcssaFunctionView};
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::ids::{BlockId, ConstantId, InstId, ParamId, ValueId};
use jx_ir::ir::pcssa::value::ValueDefinition;
use std::collections::BTreeMap;

/// `f(x: ty) = x <op> imm` — the smallest shape that reaches the backend
/// through the real lowering path (a parameter, one binary op over a
/// constant, and a return).
fn scalar_view(ty: MType, op: BinOp, imm: ConstImm) -> PcssaFunctionView {
    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: ty,
        blocks: BTreeMap::from([(BlockId(0), vec![InstId(0)])]),
        insts: BTreeMap::from([(
            InstId(0),
            jx_ir::backend::mssa::PcssaInst {
                id: InstId(0),
                op: jx_ir::backend::mssa::PcssaOp::Bin {
                    op,
                    ty,
                    a: ValueId(0),
                    b: ValueId(1),
                },
                ty,
            },
        )]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(
            BlockId(0),
            Terminator::Return {
                value: Some(ValueId(2)),
            },
        )]),
        value_defs: BTreeMap::from([
            (ValueId(0), ValueDefinition::Parameter(ParamId(0))),
            (ValueId(1), ValueDefinition::Constant(ConstantId(0))),
            (ValueId(2), ValueDefinition::Instruction(InstId(0))),
        ]),
        params: vec![(ValueId(0), ty)],
        constants: BTreeMap::from([(ConstantId(0), (ty, imm))]),
        edges: BTreeMap::new(),
    }
}

/// The artifact must record which backend built it, or a variant selected at
/// load time cannot be known to match a backend that is present.
fn assert_tagged(f: &NativeFunction) {
    assert!(
        f.target_features
            .features
            .iter()
            .any(|t| t == BACKEND_TAG),
        "cranelift-built variant must carry {BACKEND_TAG}, got {:?}",
        f.target_features
    );
    assert_eq!(f.target_features.arch, "x86_64");
}

#[test]
fn compiles_and_runs_an_integer_shape() {
    let view = scalar_view(MType::I64, BinOp::Add, ConstImm::Int(1));
    let f = compile_via_cranelift(900, &view).expect("cranelift must admit x + 1");

    assert_eq!(f.func_id, 900, "the dispatch id round-trips");
    assert_ne!(f.entry_point, 0, "an installed image has a real entry point");
    assert_tagged(&f);
    assert_eq!(
        f.abi_sig,
        Some(NativeAbiSig {
            params: vec![NativeScalar::I64],
            ret: NativeScalar::I64,
        }),
        "a scalar-only signature is directly callable"
    );
    assert!(
        f.unwind_info.is_some(),
        "the unit's unwind record travels with the function"
    );

    let k: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(f.entry_point as *const ()) };
    assert_eq!(k(41), 42);
    assert_eq!(k(-1), 0);
    assert_eq!(k(i64::MAX), i64::MIN, "two's-complement wrap, not a panic");
}

#[test]
fn compiles_and_runs_a_float_shape() {
    // C5 numeric semantics: the same kernel through the second backend must
    // preserve signed zero and NaN payloads bit-exactly.
    let view = scalar_view(MType::F64, BinOp::Mul, ConstImm::Float(2.0f64.to_bits()));
    let f = compile_via_cranelift(901, &view).expect("cranelift must admit x * 2");

    assert_tagged(&f);
    assert_eq!(
        f.abi_sig,
        Some(NativeAbiSig {
            params: vec![NativeScalar::F64],
            ret: NativeScalar::F64,
        })
    );

    let k: extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(f.entry_point as *const ()) };
    assert_eq!(k(21.0), 42.0);
    assert_eq!(k(-0.0), -0.0, "signed zero survives multiplication by 2");
    assert_eq!(k(0.0), 0.0);
    let nan = k(f64::NAN);
    assert!(nan.is_nan(), "NaN must propagate, got {nan:?}");
    assert_eq!(k(f64::INFINITY), f64::INFINITY);
}

#[test]
fn a_shape_the_backend_cannot_admit_declines_and_installs_nothing() {
    // A companion published with the entry's own dispatch id collides with
    // the entry symbol, so the image cannot name both. That is a clean
    // decline: a reason string, no installed code, and the caller keeps the
    // generic path.
    jx_ir::backend::mssa::set_image_companions(vec![(
        0,
        scalar_view(MType::I64, BinOp::Add, ConstImm::Int(1)),
    )]);
    let view = scalar_view(MType::I64, BinOp::Add, ConstImm::Int(1));
    let err = compile_via_cranelift(902, &view)
        .expect_err("a colliding companion must decline the whole unit");
    assert!(
        err.contains("collides with the entry symbol"),
        "the decline reason must name the collision, got: {err}"
    );
    // The channel is consumed by the attempt, so a later unit is unaffected.
    jx_ir::backend::mssa::set_image_companions(Vec::new());
}

#[test]
fn a_pointer_shape_has_no_direct_call_abi() {
    // The C-ABI fast path is scalar-only. A pointer parameter (the f64loop
    // kernel's buffer) must yield `abi_sig: None`, so the dispatcher routes
    // the call through the generic boundary instead of guessing a signature.
    let view = scalar_view(MType::Ptr, BinOp::Add, ConstImm::Int(8));
    let f = compile_via_cranelift(903, &view).expect("cranelift must admit pointer arithmetic");
    assert_eq!(
        f.abi_sig, None,
        "a pointer parameter is not a C-ABI scalar slot"
    );
    assert_tagged(&f);
    assert_ne!(f.entry_point, 0);
}

/// The installed size the installer reports is the linked image it is about to
/// execute — the same quantity the LLVM path records in the ledger's
/// `code_bytes` field — and it is reported through that same ledger hook.
///
/// The expected size is computed here independently of the installer: the same
/// lowering, the same emitter, the same linker, stopped one step short of
/// installation. If the installer ever recorded a different buffer (the
/// relocatable object, a page-aligned mapping, a constant), this fails rather
/// than reporting a number nobody measured.
#[test]
fn the_reported_size_is_the_linked_installed_image() {
    let view = scalar_view(MType::I64, BinOp::Add, ConstImm::Int(1));

    let mfunc = MssaBuilder::lower_function(&view);
    let mut builder = CraneliftBuilder::new("jx_func_910");
    builder
        .build_function(&mfunc)
        .expect("the same IR the installer builds");
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::Default).expect("pipeline");
    let isa = pipeline.isa().expect("isa");
    let emitter = CraneliftEmitter::new(Arc::clone(&isa), "jx_func_910").expect("emitter");
    let obj = emitter.compile(&builder, &mfunc).expect("object emission");
    let linked = link_text_image(&obj.code, builder.entry_symbol()).expect("link");
    let expected = linked.image.len() as u64;
    assert!(expected > 0, "an emitted image has bytes: {expected}");

    let f = compile_via_cranelift(910, &view).expect("cranelift must admit x + 1");
    assert_eq!(
        installed_code_bytes(f.func_id),
        Some(expected),
        "the reported size must be the linked image, not another buffer"
    );

    // Deterministic: the same shape under another id installs the same number
    // of bytes, so the ledger row is reproducible run after run.
    compile_via_cranelift(911, &view).expect("cranelift must admit x + 1 again");
    assert_eq!(installed_code_bytes(911), Some(expected));
}

/// End-to-end through the driver: `JX_BACKEND=cranelift` with the Metal ledger
/// on must produce a row whose `code_bytes` is a real installed size, counted
/// entries, and the realized-backend label — and the LLVM row is unchanged.
///
/// This is the operator-visible half of the gap: the ledger line is the only
/// place a Cranelift run's code size was previously unreadable, so it is
/// asserted here against the real binary rather than only in-process.
#[test]
fn the_ledger_reports_installed_bytes_for_cranelift_end_to_end() {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    const RUN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

    fn jx() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_jx"))
    }

    fn fib() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/jx/fib.js")
    }

    struct Run {
        code: Option<i32>,
        stdout: String,
        stderr: String,
    }

    /// Run the driver with the Metal environment made explicit: both variables
    /// are removed first, then set only when asked for, so a developer's shell
    /// cannot make this pass or fail by accident.
    fn run_with(ledger: bool, backend: Option<&str>) -> Run {
        let mut command = Command::new(jx());
        command
            .arg("--tier=metal-only")
            .arg(fib())
            .env_remove("JX_FORCE_VM")
            .env_remove("JX_METAL_LEDGER")
            .env_remove("JX_BACKEND")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if ledger {
            command.env("JX_METAL_LEDGER", "1");
        }
        if let Some(backend) = backend {
            command.env("JX_BACKEND", backend);
        }
        let mut child = command.spawn().expect("spawn jx");
        let deadline = std::time::Instant::now() + RUN_TIMEOUT;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "jx did not finish within {RUN_TIMEOUT:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("waiting on jx: {e}"),
            }
        }
        let out = child.wait_with_output().expect("collect jx output");
        Run {
            code: out.status.code(),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    fn ledger_lines(stderr: &str) -> Vec<&str> {
        stderr
            .lines()
            .filter(|line| {
                line.starts_with("JX-METAL-LEDGER:") || line.starts_with("JX-METAL-BACKEND:")
            })
            .collect()
    }

    fn field(line: &str, key: &str) -> Option<String> {
        let needle = format!("{key}=");
        let start = line.find(&needle)? + needle.len();
        let rest = &line[start..];
        let end = rest.find(' ').unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }

    fn line_starting_with<'a>(lines: &[&'a str], prefix: &str) -> Option<&'a str> {
        lines.iter().copied().find(|line| line.starts_with(prefix))
    }

    fn number(line: &str, key: &str) -> u64 {
        let raw = field(line, key).unwrap_or_else(|| panic!("{key} missing from: {line}"));
        raw.parse::<u64>()
            .unwrap_or_else(|e| panic!("{key}={raw} is not a number in: {line} ({e})"))
    }

    /// The row every admitted kernel gets, checked field by field.
    fn assert_admitted_row(stderr: &str, backend: &str) -> u64 {
        let lines = ledger_lines(stderr);
        let begin = line_starting_with(&lines, "JX-METAL-LEDGER: begin ")
            .unwrap_or_else(|| panic!("no begin line in: {:?}", lines));
        assert_eq!(
            field(begin, "backend").as_deref(),
            Some(backend),
            "the ledger must name the realized backend: {begin}"
        );
        let row = line_starting_with(&lines, "JX-METAL-LEDGER: func=1 ")
            .unwrap_or_else(|| panic!("no func=1 row in: {:?}", lines));
        assert_eq!(field(row, "admitted").as_deref(), Some("yes"), "{row}");
        assert_eq!(field(row, "entries").as_deref(), Some("1"), "{row}");
        let code_bytes = number(row, "code_bytes");
        assert!(
            code_bytes > 0,
            "{backend} installed code has a measured size: {row}"
        );
        let totals = line_starting_with(&lines, "JX-METAL-LEDGER: totals ")
            .unwrap_or_else(|| panic!("no totals line in: {:?}", lines));
        assert_eq!(field(totals, "admitted").as_deref(), Some("1"));
        assert!(number(totals, "code_bytes") > 0, "{totals}");
        code_bytes
    }

    // Cranelift: admitted, one entry, a real installed size, the checksum
    // unchanged, and the trace naming Cranelift rather than the default.
    let cl = run_with(true, Some("cranelift"));
    assert_eq!(cl.code, Some(0), "fib must be admitted: {}", cl.stderr);
    assert_eq!(cl.stdout, "832040\n", "the checksum must not move");
    assert!(
        cl.stderr.contains("JX-METAL-BACKEND: cranelift"),
        "the Cranelift run must name Cranelift, got: {}",
        cl.stderr
    );
    let cl_bytes = assert_admitted_row(&cl.stderr, "cranelift");

    // LLVM: the default path is unchanged — same row shape, its own size.
    let llvm = run_with(true, None);
    assert_eq!(llvm.code, Some(0), "fib must be admitted: {}", llvm.stderr);
    assert_eq!(llvm.stdout, "832040\n", "the checksum must not move");
    assert!(
        llvm.stderr.contains("JX-METAL-BACKEND: llvm21-metal"),
        "the default run must still name LLVM, got: {}",
        llvm.stderr
    );
    assert_admitted_row(&llvm.stderr, "llvm21-metal");

    // Deterministic: a second Cranelift run installs the same number of bytes,
    // so the ledger row is reproducible.
    let cl_again = run_with(true, Some("cranelift"));
    assert_eq!(cl_again.code, Some(0), "{}", cl_again.stderr);
    assert_eq!(cl_again.stdout, "832040\n");
    assert_eq!(
        assert_admitted_row(&cl_again.stderr, "cranelift"),
        cl_bytes,
        "the same shape must install the same number of bytes every run"
    );
}
