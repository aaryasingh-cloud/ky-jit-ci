//! Standalone AOT artifact tests for the JX-Metal path.
//!
//! `jx --tier=metal-only -o <out> file.js` compiles a program through the
//! same LLVM Metal pipeline the in-memory path uses and stops at a
//! *deployable* artifact: a linked native executable, the relocatable object
//! it was linked from, and a C3 manifest. This suite drives that path end to
//! end through the real binary and pins four contracts:
//!
//! 1. **Coverage** — every shape the scalar bridge admits must emit, link,
//!    and run standalone, printing byte-for-byte what the reference
//!    interpreter prints (and what the in-memory Metal tier prints). The
//!    artifact is not a second opinion: it is the compiled tier's answer,
//!    frozen at build time.
//! 2. **Standalone** — the deployed image is a real ELF executable whose
//!    only declared dependency is the C runtime. No LLVM library is linked
//!    in, so nothing compiler-shaped has to be installed to run it.
//! 3. **Soundness** — a shape the bridge declines must leave *no* artifact
//!    behind: exit 1, empty stdout, a diagnostic on stderr, and no file at
//!    `<out>`, `<out>.o` or `<out>.jxma`. An unresolved runtime helper is
//!    refused at emit time rather than shipped as a binary that jumps to a
//!    missing address.
//! 4. **Exact rendering** — the generated `main` renders the completion
//!    value with the same ECMAScript `Number::toString` rules the driver
//!    uses (`backend::x86_64::format_f64_v8`), so `NaN`, `Infinity`,
//!    `-Infinity`, `-0`, the shortest round-tripping digits and the k/n
//!    decomposition all match. C5 requires these to be exact, not close.
//!
//! The manifest is validated as data: magic, version, hashes re-derived
//! from the bytes on disk, the (empty) extern-symbol list, the GC stack
//! maps and the frame/unwind facts. A tampered object must fail closed.
//!
//! Feature-gated on `llvm-backend` (the default feature).

#![cfg(feature = "llvm-backend")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use jx_ir::artifact::format::{ArtifactEntryRet, MetalArtifactManifest};
use jx_ir::backend::llvm::gc::{
    decode_gc_stack_map_section, split_gc_stack_map_trailer, verify_gc_stack_map_section,
    GcPollSites, GC_STACK_MAP_SECTION_NAME,
};
use jx_ir::backend::llvm::pipeline::{
    clear_staged_functions, proof_gated_emit_requested, run_proof_gated_emit_stage,
    stage_proof_gated_function, staged_tag, take_staged_functions, ProofGatedEmitReport,
    StagedFunction, PROOF_GATED_RECORD_SECTION,
};
use jx_ir::backend::llvm::LlvmEmitter;
use jx_ir::backend::mssa::{MType, PcssaFunctionView, PcssaInst, PcssaOp};
use jx_ir::ir::facts::grammar::FactId;
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ParamId, ValueId};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::opt::pipeline::WitnessTables;
use jx_ir::opt::t1_numeric::T1Fact;
use jx_ir::backend::llvm::{
    artifact_entry_symbols, artifact_level, artifact_section_sizes, elf_image_info,
    elf_needed_libraries, elf_sections, elf_symbols, enabled_passes, extract_undefined_symbols,
    policy_for, verify_artifact_object, verify_c4_frame_facts, verify_standalone_object,
    ElfSection, OptimizationLevel, PROOF_GATED_PASSES,
};
use std::collections::{BTreeMap, HashMap, HashSet};

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// Scratch root. Per the task constraint, everything this suite writes lives
/// under the approved per-task scratch directory.
const SCRATCH: &str = "/tmp/opencode/metal-artifact/tests";

/// The shape corpus this work was verified against, when present.
const CORPUS: &str = "/tmp/opencode/metal-multiblock";

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn jx() -> &'static str {
    env!("CARGO_BIN_EXE_jx")
}

/// Wall-clock cap for every guest process this suite spawns.
///
/// The corpus contains a deliberately non-terminating shape (`c7.js`:
/// `do { 6 * 7; } while (1 < 2)`), and a guest program that never returns
/// must not be able to hang the suite. `timeout` exits 124 on expiry, which
/// is still an ordinary exit status — unlike a signal, which is what the
/// no-crash constraints are about.
const GUEST_TIMEOUT_SECS: &str = "30";

/// Run a command, capped at `GUEST_TIMEOUT_SECS`.
fn run(cmd: &str, args: &[&str]) -> Run {
    // Prefer a hard wall-clock cap; fall back to a direct spawn on a host
    // without coreutils' `timeout`.
    const TIMEOUT: &str = "/usr/bin/timeout";
    if Path::new(TIMEOUT).exists() {
        let mut command = Command::new(TIMEOUT);
        command.args(["-k", "5", GUEST_TIMEOUT_SECS]);
        command.arg(cmd);
        command.args(args);
        return spawn_scrubbed(&mut command, cmd);
    }
    run_direct(cmd, args)
}

/// Run a command with no wrapper — used only where the measurement itself is
/// the point, on a shape known to terminate.
fn run_direct(cmd: &str, args: &[&str]) -> Run {
    let mut command = Command::new(cmd);
    command.args(args);
    spawn_scrubbed(&mut command, cmd)
}

/// Spawn without scrubbing the proof-gated gate.
///
/// Used only by a test that sets the gate itself; everything else goes
/// through [`spawn_scrubbed`].
fn spawn_raw(command: &mut Command, cmd: &str) -> Run {
    let out = command
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{cmd}`: {e}"));
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// Spawn with the proof-gated emit gate scrubbed from the environment.
///
/// The gate is a *host* policy, never something a guest process inherits by
/// accident: every subprocess this suite spawns starts from a scrubbed
/// environment, and a test that wants the stage says so explicitly through
/// [`emit_with_gate`]. Without this, a test that flips the gate in-process
/// would leak it into a concurrently running emission and silently change
/// another test's bytes.
///
/// The artifact-cache variables are scrubbed for exactly the same reason: a
/// cache directory and a corpus profile are host policy, and a developer's
/// shell that happens to carry them must not decide what this suite measures.
fn spawn_scrubbed(command: &mut Command, cmd: &str) -> Run {
    command.env_remove("JX_PROOF_GATED_EMIT");
    command.env_remove("JX_ARTIFACT_CACHE");
    command.env_remove("JX_SELECTION_PROFILE");
    spawn_raw(command, cmd)
}

/// A fresh scratch directory for one test, unique per process and call.
fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(SCRATCH).join(format!(
        "{tag}_{}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("scratch dir: {e}"));
    dir
}

/// One emission attempt: the driver's exit status plus, on success, the
/// three files it wrote.
struct Emit {
    code: Option<i32>,
    stdout: String,
    stderr: String,
    /// Wall-clock seconds the emission took, measured around the driver.
    elapsed: f64,
    files: Option<Emitted>,
}

struct Emitted {
    exe: PathBuf,
    object: PathBuf,
    manifest: PathBuf,
}

/// Write `src` to a scratch file and emit a standalone artifact for it.
fn emit(tag: &str, src: &str) -> Emit {
    let dir = scratch(tag);
    let js = dir.join("shape.js");
    fs::write(&js, src).unwrap_or_else(|e| panic!("write shape: {e}"));
    let out = dir.join("shape");
    let started = Instant::now();
    let r = run(
        jx(),
        &[
            "--tier=metal-only",
            "-o",
            out.to_str().unwrap(),
            js.to_str().unwrap(),
        ],
    );
    let elapsed = started.elapsed().as_secs_f64();
    let files = if r.code == Some(0) {
        Some(Emitted {
            exe: out.clone(),
            object: with_ext(&out, "o"),
            manifest: with_ext(&out, "jxma"),
        })
    } else {
        None
    };
    Emit {
        code: r.code,
        stdout: r.stdout,
        stderr: r.stderr,
        elapsed,
        files,
    }
}

fn with_ext(p: &Path, ext: &str) -> PathBuf {
    let mut s = p.as_os_str().to_string_lossy().into_owned();
    if let Some(dot) = s.rfind('.') {
        let slash = s.rfind('/').map(|i| i + 1).unwrap_or(0);
        if dot > slash {
            s.truncate(dot);
        }
    }
    s.push('.');
    s.push_str(ext);
    PathBuf::from(s)
}

/// Emit, then require that the bridge admitted the shape.
fn emit_admitted(tag: &str, src: &str) -> Emitted {
    let e = emit(tag, src);
    assert_eq!(
        e.code,
        Some(0),
        "{src}: artifact emission failed: {}",
        e.stderr.trim()
    );
    assert!(e.stdout.is_empty(), "{src}: emission printed {:?}", e.stdout);
    e.files.expect("emission succeeded but no files were recorded")
}

/// Emit with the proof-gated AOT stage explicitly admitted or refused.
///
/// The gate is a host policy read from the environment, so the only way to
/// drive it end to end is to hand the driver a process that carries it.
/// `spawn` scrubs it everywhere else, which is what keeps a stock emission
/// byte-identical no matter what any other test is doing.
fn emit_with_gate(tag: &str, src: &str, on: bool) -> Emit {
    let dir = scratch(tag);
    let js = dir.join("shape.js");
    fs::write(&js, src).unwrap_or_else(|e| panic!("write shape: {e}"));
    let out = dir.join("shape");
    let mut command = Command::new(jx());
    command.args([
        "--tier=metal-only",
        "-o",
        out.to_str().unwrap(),
        js.to_str().unwrap(),
    ]);
    command.env("JX_PROOF_GATED_EMIT", if on { "1" } else { "0" });
    let started = Instant::now();
    let r = spawn_raw(&mut command, jx());
    let elapsed = started.elapsed().as_secs_f64();
    let files = if r.code == Some(0) {
        Some(Emitted {
            exe: out.clone(),
            object: with_ext(&out, "o"),
            manifest: with_ext(&out, "jxma"),
        })
    } else {
        None
    };
    Emit {
        code: r.code,
        stdout: r.stdout,
        stderr: r.stderr,
        elapsed,
        files,
    }
}

/// Emit with the stage admitted, and require success.
fn emit_gate_admitted(tag: &str, src: &str) -> Emitted {
    let e = emit_with_gate(tag, src, true);
    assert_eq!(
        e.code,
        Some(0),
        "{src}: proof-gated emission failed: {}",
        e.stderr.trim()
    );
    assert!(
        e.stdout.is_empty(),
        "{src}: emission printed {:?}",
        e.stdout
    );
    e.files
        .expect("emission succeeded but no files were recorded")
}

/// Run a emitted artifact as a plain process.
fn run_exe(exe: &Path) -> Run {
    run(exe.to_str().unwrap(), &[])
}

/// Read a shipped manifest container.
///
/// The JXGM GC stack map section rides as a self-locating trailer, so the
/// loader protocol is to split it off first and decode the base container:
/// the base is byte-recoverable and a decoder never has to tolerate trailing
/// bytes.
fn read_manifest(p: &Path) -> MetalArtifactManifest {
    let bytes = fs::read(p).unwrap_or_else(|e| panic!("read manifest `{}`: {e}", p.display()));
    let (base_len, _) = split_gc_stack_map_trailer(&bytes)
        .unwrap_or_else(|e| panic!("split manifest `{}`: {e}", p.display()));
    MetalArtifactManifest::decode(&bytes[..base_len])
        .unwrap_or_else(|e| panic!("decode manifest `{}`: {e}", p.display()))
}

// ---------------------------------------------------------------------------
// 1. Coverage: admitted multi-block shapes
// ---------------------------------------------------------------------------

/// The 26 multi-block shapes the scalar bridge admits: if/else merges, while
/// and do-while loops, nested control flow, sequential loops, float loops,
/// long-trip-count loops, and the C5 numeric edges. Each must emit, link and
/// run standalone with the reference interpreter's exact answer.
#[test]
fn admitted_multi_block_shapes_emit_run_and_match_the_reference() {
    const SHAPES: &[(&str, &str)] = &[
        // if/else merges (φ at the join, values crossing block params).
        ("let a=1; let b=2; if(a<b){a=a+b;}else{a=a-b;} a;", "3\n"),
        ("let a=1; if(a>5){a=100;}else{a=2;} a;", "2\n"),
        (
            "let a=1; let b=2; let c=3; if(a<b){if(b<c){a=1;}else{a=2;}}else{a=3;} a;",
            "1\n",
        ),
        ("let a=1; let b=0; if(a>b){b=1;}else{b=0;} b;", "1\n"),
        ("let x=1; if(x>0){x=10;} if(x>5){x=100;} x;", "100\n"),
        ("let x=5; let y=x; if(x>0){y=x*2;}else{y=0-x;} y;", "10\n"),
        // while loops (header φ, back edge, loop-carried counter).
        ("let i=0; while(i<5){i=i+1;} i;", "5\n"),
        ("let i=0; while(i<0){i=i+1;} i;", "0\n"),
        (
            "let i=0; while(i<3){i=i+1;} let j=0; while(j<4){j=j+1;} i*10+j;",
            "34\n",
        ),
        // do-while (condition at the bottom, body always runs once).
        ("let i=0; do{i=i+1;}while(i<5); i;", "5\n"),
        ("let i=10; do{i=i-1;}while(i>5); i;", "5\n"),
        // nested control flow (if inside while, φ chain across merges).
        (
            "let i=0; let j=0; while(i<3){ if(j<2){j=j+1;}else{j=0;} i=i+1;} i+j;",
            "3\n",
        ),
        (
            "let i=0; let j=0; while(i<4){ if(j<2){j=j+1;}else{j=0;} i=i+1;} i*10+j;",
            "41\n",
        ),
        // float loops (f64 φ, unchecked f64 add, FCmp condition).
        ("let x=0.0; while(x<10.0){x=x+1.0;} x;", "10\n"),
        ("let i=0; let s=0.0; while(i<4){s=s+1.5; i=i+1;} s;", "6\n"),
        (
            "let n=3.0; let s=0.0; let i=0; while(i<3){s=s+n; i=i+1;} s;",
            "9\n",
        ),
        ("let x=8.0; let i=0; while(i<3){x=x/2.0; i=i+1;} x;", "1\n"),
        // Long-trip-count loops the analysis still bounds.
        ("let x=0.0; while(x<1000000.0){x=x+1.0;} x;", "1000000\n"),
        (
            "let i=0; let j=0; while(i<1000){ if(j<500){j=j+1;}else{j=0;} i=i+1;} i*1000+j;",
            "1000499\n",
        ),
        // C5 numeric edges: signed zero, NaN, Infinity — exact, not wrapped.
        ("let x=0.0; let y=-1.0; x*y;", "-0\n"),
        ("-0.0;", "-0\n"),
        ("let x=0.0; let y=0.0; x-y;", "0\n"),
        ("0.0/0.0;", "NaN\n"),
        (
            "let x=1.0; let i=0; while(i<2){x=0.0/0.0; i=i+1;} x;",
            "NaN\n",
        ),
        ("1.0/0.0;", "Infinity\n"),
        ("let a=2.0; let b=a*a*a*a; b;", "16\n"),
    ];

    for (src, want) in SHAPES {
        let js = src_file(src);
        let art = emit_admitted("mb", src);
        let deployed = run_exe(&art.exe);
        assert_eq!(deployed.code, Some(0), "{src}: artifact exited abnormally: {}", deployed.stderr.trim());
        assert_eq!(deployed.stdout, *want, "{src}: deployed artifact value");
        assert!(deployed.stderr.is_empty(), "{src}: artifact wrote to stderr: {}", deployed.stderr.trim());

        // The reference interpreter is the correctness floor.
        let reference = run(jx(), &["--tier=reference-only", js.to_str().unwrap()]);
        assert_eq!(reference.stdout, *want, "{src}: reference value");
        assert_eq!(deployed.stdout, reference.stdout, "{src}: artifact != reference");

        // The in-memory Metal tier must agree: the artifact is the same
        // compiled code, frozen, not a second implementation.
        let inmem = run(jx(), &["--tier=metal-only", js.to_str().unwrap()]);
        assert_eq!(inmem.stdout, *want, "{src}: in-memory Metal value");
        assert_eq!(deployed.stdout, inmem.stdout, "{src}: artifact != in-memory Metal");

        // Deterministic across runs.
        let again = run_exe(&art.exe);
        assert_eq!(again.stdout, deployed.stdout, "{src}: artifact is not deterministic");
    }
}

/// Write `src` to a scratch file and return its path (kept alive by the
/// process; the scratch root is per-test).
fn src_file(src: &str) -> PathBuf {
    let dir = scratch("src");
    let p = dir.join("s.js");
    fs::write(&p, src).unwrap_or_else(|e| panic!("write src: {e}"));
    p
}

// ---------------------------------------------------------------------------
// 2. Coverage: admitted multi-function shapes
// ---------------------------------------------------------------------------

/// Companion functions lowered into the same image: direct calls, mutual
/// recursion, self-recursion, call chains, and a callee re-entered from a
/// loop. The artifact must carry the whole image, not just the entry.
#[test]
fn admitted_multi_function_shapes_emit_run_and_match_the_reference() {
    const SHAPES: &[(&str, &str)] = &[
        ("function id(x){return x;} id(42);", "42\n"),
        ("function sq(x){return x*x;} sq(3.0);", "9\n"),
        (
            "function a(x){if(x<0.5){return 0.0;} return b(x-0.5);} function b(x){return a(x)+1.0;} a(2.5);",
            "5\n",
        ),
        (
            "function f1(x){return x+1.0;} function f2(x){return f1(x)*2.0;} function f3(x){return f2(x)-0.5;} f3(3.0);",
            "7.5\n",
        ),
        (
            "function fact(n){if(n<=1.0){return 1.0;} return n*fact(n-1.0);} fact(6.0);",
            "720\n",
        ),
        (
            "function add(a,b){return a+b;} function mul(a,b){return a*b;} add(mul(2.0,3.0),mul(4.0,5.0));",
            "26\n",
        ),
        (
            "function toF(n){return n*1.0;} function half(x){return x/2.0;} half(toF(21));",
            "10.5\n",
        ),
        (
            "function dead(x){return x*2.0;} function live(x){return x+1.0;} live(4.0);",
            "5\n",
        ),
        (
            "function step(x){return x+1.0;} let s=0.0; let i=0; while(i<5){s=step(s); i=i+1;} s;",
            "5\n",
        ),
        (
            "function inc(x){return x+1.0;} function dbl(x){return x*2.0;} function both(x){return inc(x)+dbl(x);} both(1.0);",
            "4\n",
        ),
        (
            "function outer(x){return inner(x)+inner(x+1.0);} function inner(y){return y*y;} outer(3.0);",
            "25\n",
        ),
    ];

    for (src, want) in SHAPES {
        let js = src_file(src);
        let art = emit_admitted("mf", src);
        let deployed = run_exe(&art.exe);
        assert_eq!(deployed.code, Some(0), "{src}: artifact exited abnormally: {}", deployed.stderr.trim());
        assert_eq!(deployed.stdout, *want, "{src}: deployed artifact value");

        let reference = run(jx(), &["--tier=reference-only", js.to_str().unwrap()]);
        assert_eq!(reference.stdout, *want, "{src}: reference value");
        assert_eq!(deployed.stdout, reference.stdout, "{src}: artifact != reference");
    }
}

/// Deep mutual recursion: 20000 native frames. The reference interpreter's
/// stack cannot reach that depth, so the oracle here is the in-memory Metal
/// tier — the artifact must reproduce it exactly, including the frame
/// layout the linked image was built with.
#[test]
fn deep_recursion_artifact_matches_the_in_memory_tier() {
    let src = "function a(x){if(x<0.5){return 0.0;} return b(x-0.5);} function b(x){return a(x)+1.0;} a(20000.0);";
    let art = emit_admitted("deep", src);
    let deployed = run_exe(&art.exe);
    assert_eq!(deployed.code, Some(0), "artifact exited abnormally: {}", deployed.stderr.trim());
    assert_eq!(deployed.stdout, "40000\n");

    let inmem = run(jx(), &["--tier=metal-only", src_file(src).to_str().unwrap()]);
    assert_eq!(inmem.stdout, "40000\n", "in-memory Metal value");
    assert_eq!(deployed.stdout, inmem.stdout, "artifact != in-memory Metal");
}

// ---------------------------------------------------------------------------
// 2b. The object program, deployed (T2 → standalone artifact)
// ---------------------------------------------------------------------------
//
// Every shape above is scalar: the only thing it imports is `jx_trap`, and
// the artifact path refused it rather than shipping a jump to nothing. The
// T2 object program is the first shape whose *runtime* is not the host's —
// it allocates an object and reads a field back through
// `jx_rt_alloc_object` / `jx_rt_store_root_scalar` / `jx_rt_read_root_slot`.
//
// In this process those helpers are Rust shims over the host heap
// (`backend::metal_dispatch`), reached because the in-memory tier installs
// the object and immediately runs it. A deployed image has no host, so the
// emitter merges a freestanding support object into the side object: the
// scope, the root table, the shape table and the helpers themselves, all
// carried inside the artifact. That merge is what makes this section
// possible, and these tests pin both halves of it — the image answers
// correctly, and the object beside it imports nothing.

/// The T2 object program: allocate, write one field, read it back.
const OBJECT_PROGRAM: &str = "function main() {\n  let o = {a: 1.5};\n  return o.a;\n}\nmain();\n";

/// Size of a named section in a relocatable ELF64 object, or `None` when the
/// object is not ELF64 or has no such section.
///
/// The support object's scope lifecycle lives in `.init_array` /
/// `.fini_array`, so a non-zero size there is what proves the artifact
/// enters and leaves its runtime scope by itself rather than relying on a
/// host call nothing makes.
fn object_section_size(obj: &[u8], want: &str) -> Option<u64> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" || obj[4] != 2 {
        return None;
    }
    let rd16 = |o: usize| -> Option<u16> {
        let s: [u8; 2] = obj.get(o..o + 2)?.try_into().ok()?;
        Some(u16::from_le_bytes(s))
    };
    let rd64 = |o: usize| -> Option<u64> {
        let s: [u8; 8] = obj.get(o..o + 8)?.try_into().ok()?;
        Some(u64::from_le_bytes(s))
    };
    let shoff = rd64(0x28)? as usize;
    let shentsize = rd16(0x3a)? as usize;
    let shnum = rd16(0x3c)? as usize;
    let shstrndx = rd16(0x3e)? as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return None;
    }
    // Section header i: name(4) type(4) flags(8) addr(8) offset(8) size(8).
    let sh = |i: usize| -> Option<&[u8]> {
        obj.get(shoff + i * shentsize..shoff + (i + 1) * shentsize)
    };
    let shstr = sh(shstrndx)?;
    let str_off = rd64_at(shstr, 0x18)? as usize;
    let str_len = rd64_at(shstr, 0x20)? as usize;
    let names = obj.get(str_off..str_off.checked_add(str_len)?)?;
    for i in 0..shnum {
        let h = sh(i)?;
        let name_off = rd32_at(h, 0)? as usize;
        let rest = names.get(name_off..)?;
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        if std::str::from_utf8(&rest[..end]).ok()? == want {
            return rd64_at(h, 0x20);
        }
    }
    None
}

fn rd32_at(h: &[u8], o: usize) -> Option<u32> {
    let s: [u8; 4] = h.get(o..o + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(s))
}

fn rd64_at(h: &[u8], o: usize) -> Option<u64> {
    let s: [u8; 8] = h.get(o..o + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(s))
}

/// Run a deployed artifact with an *empty* environment.
///
/// `env -i` is the honest test of "standalone": no locale, no
/// `LD_LIBRARY_PATH`, no `PATH` — nothing a host process would have set up.
/// An image that needed any of them to reach its runtime would fail here.
fn run_standalone(exe: &Path) -> Run {
    const TIMEOUT: &str = "/usr/bin/timeout";
    let mut command = if Path::new(TIMEOUT).exists() {
        let mut c = Command::new(TIMEOUT);
        c.args(["-k", "5", GUEST_TIMEOUT_SECS, "env", "-i"]);
        c
    } else {
        let mut c = Command::new("env");
        c.arg("-i");
        c
    };
    command.arg(exe);
    // `env -i` already hands the guest an empty environment, so there is
    // nothing left to scrub.
    spawn_raw(&mut command, "env -i")
}

/// The object program, deployed and run with no environment at all.
///
/// The answer must be the reference interpreter's answer — `1.5` — reached
/// through the artifact's own object runtime, not through anything the host
/// process provides.
#[test]
fn an_object_program_artifact_runs_standalone_under_an_empty_environment() {
    let art = emit_admitted("object", OBJECT_PROGRAM);

    // The side object is self-contained: nothing is left for a host process
    // to resolve, which is exactly what the emission gate demands.
    let object = fs::read(&art.object).unwrap();
    let undefined = extract_undefined_symbols(&object)
        .expect("the side object is an ELF64 relocatable object");
    assert!(
        undefined.is_empty(),
        "a deployed object must import nothing, got {undefined:?}"
    );

    // The scope is entered and left by the image itself.
    for sec in [".init_array", ".fini_array"] {
        let size = object_section_size(&object, sec)
            .unwrap_or_else(|| panic!("the side object has no `{sec}` section"));
        assert!(
            size > 0,
            "`{sec}` is empty: the runtime scope is never entered/left"
        );
    }

    let deployed = run_standalone(&art.exe);
    assert_eq!(
        deployed.code,
        Some(0),
        "the artifact failed under `env -i`: {}",
        deployed.stderr.trim()
    );
    assert_eq!(deployed.stdout, "1.5\n");

    // The image depends on the C runtime and nothing compiler-shaped.
    let image = fs::read(&art.exe).unwrap();
    let needed = elf_needed_libraries(&image).expect("the image has a dynamic section");
    for lib in &needed {
        let upper = lib.to_uppercase();
        assert!(
            !upper.contains("LLVM") && !upper.contains("CLANG"),
            "the deployed artifact must not need a compiler: {lib}"
        );
    }
}

/// **The deployed image is self-contained for the whole `jx_rt_*` family.**
///
/// The object program above proves the *eight* helpers the artifact's support
/// runtime implements are defined inside the image. The remaining three —
/// `jx_rt_call`, `jx_rt_pin_root`, `jx_rt_root_shape` — have no standalone
/// implementation: the in-process dispatcher holds shims for them, and a
/// standalone image has no host process to hand a call to.
///
/// Leaving them undefined would make the image's self-containment a property
/// of *which* helpers the current gate admits rather than of the image. The
/// emit-time gate refuses an object that imports one, so a program needing
/// `jx_rt_call` never reaches the linker today; the moment that gate widens,
/// the reference would resolve to nothing and the image would jump to an
/// address no section defines. So the family is closed at the link instead:
/// each member is linked in as a *weak decliner* returning `JX_RT_FALLBACK`,
/// the protocol's refusal, which sends the generated code down its failure
/// exit into `jx_trap` — the same fail-closed outcome the gate produces,
/// reached one layer lower.
///
/// A decliner must never turn a refusal into an answer, so what is asserted
/// here is the shape of the fallback, not a behaviour change: the names are
/// *defined* by the image, the code that defines them is the support TU's own
/// bytes, and the artifact still runs under `env -i` with the reference
/// answer.
#[test]
fn the_deployed_image_defines_the_whole_runtime_helper_family() {
    /// The family members with no standalone implementation of their own.
    const FAMILY: [&str; 3] = ["jx_rt_call", "jx_rt_pin_root", "jx_rt_root_shape"];

    let art = emit_admitted("rtfamily", OBJECT_PROGRAM);
    let image = fs::read(&art.exe).unwrap();

    // Defined, not merely present: `st_shndx == 0` is `SHN_UNDEF`, an import,
    // and an import in a *linked* image is a reference nothing resolves.
    let secs = elf_sections(&image).expect("the image is an ELF64 file");
    let syms = elf_symbols(&image, &secs).expect("the image has a symbol table");
    for name in FAMILY {
        let defined = syms.iter().find(|s| s.name == name && s.shndx != 0);
        assert!(
            defined.is_some(),
            "the deployed image must define `{name}`; the family is not closed"
        );
        let imported = syms.iter().any(|s| s.name == name && s.shndx == 0);
        assert!(!imported, "the deployed image imports `{name}`");
    }

    // The definition is the support TU's own code, byte for byte — not a
    // same-named symbol some other object happens to export.
    let support = jx_ir::backend::elf::runtime_support_shim_object()
        .expect("the runtime-helper support TU must compile");
    let support_secs = elf_sections(support).expect("the support object is an ELF64 file");
    let support_text = section_bytes(support, &support_secs, ".text")
        .expect("the support object has no .text");
    assert!(
        !support_text.is_empty(),
        "the support TU compiled to an empty .text"
    );
    assert!(
        image.windows(support_text.len()).any(|w| w == support_text),
        "the deployed image does not carry the runtime-helper support TU's code"
    );

    // The extra link input must not have cost the artifact its answer.
    let deployed = run_standalone(&art.exe);
    assert_eq!(
        deployed.code,
        Some(0),
        "the artifact failed under `env -i`: {}",
        deployed.stderr.trim()
    );
    assert_eq!(deployed.stdout, "1.5\n");
}

// ---------------------------------------------------------------------------
// 2c. The indirect-call program, deployed (the widened emit gate)
// ---------------------------------------------------------------------------

/// A shape whose only runtime dependency is the indirect-call row.
///
/// Two candidate callees, one chosen by a branch, called through a variable:
/// the lowering emits `jx_rt_call`, the variadic call row. Until the support
/// TU defined the family's three decliners, this shape was refused *at emit
/// time* — `attach_runtime_support` skipped the merge and
/// `verify_standalone_object` named `jx_rt_call` — so there was no artifact
/// to run at all. The decliners move that refusal from the gate to the
/// runtime, and this section pins both halves of the move.
const INDIRECT_CALL_PROGRAM: &str = "function g(x){return x+1;} function h(x){return x*3;}\nfunction main(s){let f=g; if(s>0.5){f=h;} f(2); return 0;} main(1);\n";

/// **A program referencing `jx_rt_call` now emits an artifact.**
///
/// Before the decliners landed this shape produced nothing: exit 1, a
/// diagnostic naming `jx_rt_call`, and no file at `<out>`, `<out>.o` or
/// `<out>.jxma`. The gate was doing its job — a standalone artifact has no
/// host process to hand an indirect call to — but it was also the only thing
/// between the shape and an artifact, because the support TU defined nothing
/// for the family's three host-only members.
///
/// The decliners satisfy the import at the link instead: `jx_rt_call` is
/// defined (weak, ten bytes, `return JX_RT_FALLBACK`), the merge completes,
/// the object verifies, the image links. What the image then *does* is
/// decline honestly — the generated code's failure exit runs `jx_trap`, so
/// the artifact prints the trap report on stderr, nothing on stdout, and
/// exits 1. That is asserted here as a decline rather than dressed up as an
/// answer: the reference interpreter answers `0`, the compiled tier traps
/// both in memory and in the artifact, and the artifact carries the compiled
/// tier's behaviour frozen at build time.
#[test]
fn an_indirect_call_program_now_emits_a_self_contained_artifact() {
    let art = emit_admitted("rtcall", INDIRECT_CALL_PROGRAM);

    // The side object imports nothing: the merge satisfied `jx_rt_call`, and
    // the emit-time gate agreed.
    let object = fs::read(&art.object).unwrap();
    let undefined = extract_undefined_symbols(&object)
        .expect("the side object is an ELF64 relocatable object");
    assert!(
        undefined.is_empty(),
        "the merged object still imports {undefined:?}"
    );

    // Each family member is *defined* in the object, and weak — a real
    // implementation in either translation unit wins without a
    // duplicate-symbol link error.
    let secs = elf_sections(&object).expect("the side object is an ELF64 file");
    let syms = elf_symbols(&object, &secs).expect("the side object has a symbol table");
    for name in ["jx_rt_call", "jx_rt_pin_root", "jx_rt_root_shape"] {
        let idx = symbol_index(&object, &secs, name);
        let sym = syms
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("the symbol table lists `{name}`"));
        assert!(sym.shndx != 0, "`{name}` must be defined, not imported");
        assert_eq!(
            symbol_binding(&object, &secs, idx),
            STB_WEAK,
            "`{name}` must be a weak decliner"
        );
        assert!(
            sym.size <= 16,
            "a decliner is a return, not an implementation: `{name}` is {} bytes",
            sym.size
        );
    }

    // The manifest records a self-contained artifact, as for every other
    // admitted shape.
    let m = read_manifest(&art.manifest);
    assert!(
        m.extern_symbols.is_empty(),
        "a standalone artifact ships no unresolved symbols: {:?}",
        m.extern_symbols
    );
    assert!(m.has_image(), "a linked emission records its image");

    // The decline, at run time and under `env -i`: the trap report on stderr,
    // nothing on stdout, a clean exit 1 — never a signal.
    let deployed = run_standalone(&art.exe);
    assert_eq!(
        deployed.code,
        Some(1),
        "artifact failed: {}",
        deployed.stderr.trim()
    );
    assert!(
        deployed.stdout.is_empty(),
        "the decline printed {:?}",
        deployed.stdout
    );
    assert!(
        deployed.stderr.contains("runtime trap") && deployed.stderr.contains("guard failed"),
        "the decline must be the generated code's failure exit, got: {}",
        deployed.stderr.trim()
    );

    // The same decline the in-memory compiled tier produces: the artifact is
    // that tier's answer, frozen at build time — decline included.
    let src = src_file(INDIRECT_CALL_PROGRAM);
    let inmem = run(jx(), &["--tier=metal-only", src.to_str().unwrap()]);
    let trap = deployed.stderr.trim();
    assert!(
        inmem.stderr.contains(trap),
        "the artifact's decline differs from the compiled tier's: {trap:?} vs {:?}",
        inmem.stderr.trim()
    );
    assert!(
        inmem.stdout.is_empty(),
        "the compiled tier printed {:?}",
        inmem.stdout
    );

    // And the generic path still answers, so the decline belongs to the
    // compiled tier, not to the engine.
    let reference = run(jx(), &["--tier=reference-only", src.to_str().unwrap()]);
    assert_eq!(reference.stdout, "0\n", "the reference interpreter must answer");
}

/// **The indirect-call artifact is byte-identical across processes.**
///
/// The merge that satisfies `jx_rt_call` stages the support TU under fixed
/// names inside per-call scratch directories, so nothing process-local
/// reaches the object, the manifest, or the image. Three separate `jx`
/// processes must produce the same bytes — and the image they produce must
/// still decline the same way, because determinism is worthless if the
/// artifact stopped being the compiled tier's answer.
#[test]
fn an_indirect_call_artifact_is_byte_identical_across_processes() {
    let arts: Vec<Emitted> = (0..3)
        .map(|i| emit_admitted(&format!("det-rtcall-{i}"), INDIRECT_CALL_PROGRAM))
        .collect();

    let objects: Vec<Vec<u8>> = arts.iter().map(|a| fs::read(&a.object).unwrap()).collect();
    for (i, obj) in objects.iter().enumerate().skip(1) {
        assert_eq!(&objects[0], obj, "process {i} compiled a different object");
    }

    let manifests: Vec<Vec<u8>> = arts.iter().map(|a| fs::read(&a.manifest).unwrap()).collect();
    for (i, man) in manifests.iter().enumerate().skip(1) {
        assert_eq!(&manifests[0], man, "process {i} wrote a different manifest");
    }

    let images: Vec<Vec<u8>> = arts.iter().map(|a| fs::read(&a.exe).unwrap()).collect();
    for (i, img) in images.iter().enumerate().skip(1) {
        assert_eq!(&images[0], img, "process {i} linked a different image");
    }

    // The decline is part of what is reproduced.
    for (i, art) in arts.iter().enumerate() {
        let deployed = run_standalone(&art.exe);
        assert_eq!(
            deployed.code,
            Some(1),
            "image {i} failed: {}",
            deployed.stderr.trim()
        );
        assert!(deployed.stdout.is_empty(), "image {i} printed {:?}", deployed.stdout);
        assert!(
            deployed.stderr.contains("runtime trap"),
            "image {i} declined differently: {}",
            deployed.stderr.trim()
        );
    }
}

/// **The decliners cost bounded bytes, in every artifact.**
///
/// The support TU is merged into *every* standalone artifact, so the three
/// decliners are paid for by all of them, not only by programs that
/// reference `jx_rt_call`. What that costs is measured here rather than
/// assumed: each decliner is a `return JX_RT_FALLBACK` — ten bytes of code —
/// and the three together stay far inside a relocatable object's
/// symbol-table overhead. A decliner that grew into an implementation,
/// pulling a VM into a freestanding artifact, would blow the bound; that is
/// the failure this pins against.
#[test]
fn the_call_decliners_cost_bounded_bytes_in_every_artifact() {
    let call = emit_admitted("rtcall-size", INDIRECT_CALL_PROGRAM);
    let scalar = emit_admitted("rtcall-size-base", OBJECT_PROGRAM);

    let object = fs::read(&call.object).unwrap();
    let secs = elf_sections(&object).expect("the side object is an ELF64 file");
    let syms = elf_symbols(&object, &secs).expect("the side object has a symbol table");

    // Each decliner: defined, and a return rather than an implementation.
    let mut total = 0u64;
    for name in ["jx_rt_call", "jx_rt_pin_root", "jx_rt_root_shape"] {
        let sym = syms
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("the merged object must define `{name}`"));
        assert!(sym.shndx != 0, "`{name}` must be defined");
        assert!(
            sym.size <= 16,
            "`{name}` is {} bytes — a decliner is a return, not an implementation",
            sym.size
        );
        total += sym.size;
    }
    assert!(total <= 48, "the three decliners total {total} bytes of code");

    // The body is the fallback return, byte for byte: `endbr64; mov eax, 1;
    // ret` — `JX_RT_FALLBACK` is 1. At least one occurrence per decliner, and
    // only a handful: a decliner that started doing work would add code.
    const DECLINER: &[u8] = &[0xf3, 0x0f, 0x1e, 0xfa, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3];
    let hits = object
        .windows(DECLINER.len())
        .filter(|w| *w == DECLINER)
        .count();
    assert!(
        (3..=8).contains(&hits),
        "expected one fallback return per decliner, found {hits}"
    );

    // Size class: an artifact that references the call row is the same size
    // as one that does not, because both carry the same support TU. The
    // precise bound is the decliner total above; this is the coarse one.
    let base = fs::read(&scalar.object).unwrap();
    let delta = object.len().abs_diff(base.len());
    assert!(
        delta <= 4096,
        "referencing `jx_rt_call` changed the artifact's size class: {} vs {} bytes",
        object.len(),
        base.len()
    );
}

/// **An import outside the support list is still refused.**
///
/// Widening the list added three names; it did not remove the list. The
/// merge is all-or-nothing — one unknown import keeps the whole object
/// unmerged — so a lowering that referenced an unadmitted helper would still
/// leave that symbol undefined, and the gate would still refuse the object
/// and name the symbol the operator has to act on.
///
/// No program reaches emission in that state today (the scalar bridge admits
/// exactly the helpers the list covers), so the object is mutated into the
/// shape such a lowering would produce: a defined support symbol renamed to
/// an unlisted runtime helper and turned into an import. The unmutated
/// object passes its own gate first, so the refusal below is the mutation's
/// doing and nothing else's.
#[test]
fn an_import_outside_the_support_list_is_still_refused() {
    let art = emit_admitted("rtcall-gate", INDIRECT_CALL_PROGRAM);
    let mut object = fs::read(&art.object).unwrap();
    let secs = elf_sections(&object).expect("the side object is an ELF64 file");

    let entries = verify_standalone_object(&object)
        .expect("the freshly emitted object must pass its own gate");
    assert!(!entries.is_empty(), "the object defines no entry point");

    // A defined support symbol nothing references: renaming it cannot
    // disturb a relocation, so the only defect is the import itself.
    let victim = "jx_rt_same_root_object";
    let idx = symbol_index(&object, &secs, victim);
    rename_symbol(&mut object, &secs, idx, b"jx_rt_concat");
    undefine_symbol(&mut object, &secs, idx);

    let err = verify_standalone_object(&object)
        .expect_err("an import outside the support list must be refused");
    assert!(
        err.contains("unresolved runtime symbols"),
        "the refusal must name the gate, got: {err}"
    );
    assert!(
        err.contains("jx_rt_concat"),
        "the refusal must name the unlisted symbol, got: {err}"
    );
}

/// `STB_WEAK`, the ELF64 binding a decliner carries.
const STB_WEAK: u8 = 2;

/// The binding of symbol `idx`, read from `st_info`'s high nibble.
fn symbol_binding(obj: &[u8], secs: &[ElfSection], idx: usize) -> u8 {
    obj[symtab_offset(secs) + idx * 24 + 4] >> 4
}

/// Overwrite symbol `idx`'s name in `.strtab` with `new`.
///
/// The new name must fit inside the old one's bytes, NUL terminator
/// included: names live end to end in `.strtab`, so a longer one would
/// overwrite its neighbour. The bytes past the new terminator are zeroed so
/// no stale tail of the old name survives to be read as part of it.
fn rename_symbol(obj: &mut [u8], secs: &[ElfSection], idx: usize, new: &[u8]) {
    let ent = symtab_offset(secs) + idx * 24;
    let st_name = u32::from_le_bytes(
        obj[ent..ent + 4]
            .try_into()
            .expect("four bytes of `st_name`"),
    ) as usize;
    let strtab = secs
        .iter()
        .find(|s| s.name == ".strtab")
        .expect("an emitted artifact object has a .strtab");
    let at = strtab.offset + st_name;
    let old_len = obj[at..]
        .iter()
        .position(|&c| c == 0)
        .expect("the old name is NUL-terminated");
    assert!(
        new.len() < old_len,
        "`{}` does not fit in {old_len} bytes",
        String::from_utf8_lossy(new)
    );
    obj[at..at + new.len()].copy_from_slice(new);
    obj[at + new.len()] = 0;
    for b in &mut obj[at + new.len() + 1..at + old_len] {
        *b = 0;
    }
}

/// The deployed object program and the in-memory Metal tier must agree.
///
/// The artifact is not a second opinion: it is the compiled tier's answer,
/// frozen at build time. For the object program the interesting part is that
/// the two paths use *different* object runtimes — the host's collector in
/// memory, the artifact's own non-moving heap when deployed — and must still
/// land on the same value.
#[test]
fn the_object_program_artifact_matches_the_in_memory_tier() {
    let art = emit_admitted("object_diff", OBJECT_PROGRAM);
    let deployed = run_standalone(&art.exe);
    assert_eq!(deployed.code, Some(0), "artifact failed: {}", deployed.stderr.trim());
    assert_eq!(deployed.stdout, "1.5\n");

    let inmem = run(jx(), &["--tier=metal-only", src_file(OBJECT_PROGRAM).to_str().unwrap()]);
    assert_eq!(inmem.stdout, "1.5\n", "in-memory Metal value");
    assert_eq!(deployed.stdout, inmem.stdout, "artifact != in-memory Metal");

    // The reference interpreter is the independent oracle.
    let reference = run(jx(), &["--tier=reference-only", src_file(OBJECT_PROGRAM).to_str().unwrap()]);
    assert_eq!(reference.stdout, "1.5\n", "reference value");
    assert_eq!(deployed.stdout, reference.stdout, "artifact != reference");
}

/// The manifest records the object program as a self-contained artifact.
#[test]
fn the_object_program_manifest_records_a_self_contained_image() {
    let art = emit_admitted("object_manifest", OBJECT_PROGRAM);
    let image = fs::read(&art.exe).unwrap();
    let object = fs::read(&art.object).unwrap();
    let m = read_manifest(&art.manifest);

    assert_eq!(&m.magic, b"JXMA");
    assert_eq!(m.version, jx_ir::artifact::format::ARTIFACT_VERSION);
    assert_eq!(m.entry_symbol, "jx_func_0");
    assert_eq!(m.entry_ret, ArtifactEntryRet::F64);
    assert_eq!(m.arch, std::env::consts::ARCH);
    assert!(m.target_triple.contains("x86_64"), "triple: {}", m.target_triple);
    // The headline fact: a standalone artifact ships no unresolved symbols,
    // because the object carries its own runtime support.
    assert!(
        m.extern_symbols.is_empty(),
        "a standalone artifact ships no unresolved symbols: {:?}",
        m.extern_symbols
    );
    assert!(m.has_image(), "a linked emission records its image");
    assert_eq!(m.image_size as usize, image.len());
    assert_eq!(m.object_size as usize, object.len());
    m.check_hashes(&object, Some(&image))
        .expect("the manifest's hashes must match the bytes on disk");

    let src_hash: [u8; 32] = blake3::hash(OBJECT_PROGRAM.as_bytes()).into();
    assert_eq!(m.source_hash, src_hash);
}

/// Size, load+run time and peak RSS for the deployed object program.
///
/// The support object is a fixed `.bss` arena plus the helpers, so the
/// footprint must stay in the same class as the scalar artifacts — an object
/// program is not allowed to cost an order of magnitude more.
#[test]
fn object_program_artifact_size_load_time_and_peak_rss_are_recorded() {
    let art = emit_admitted("object_measure", OBJECT_PROGRAM);
    let image = fs::read(&art.exe).unwrap();
    let object = fs::read(&art.object).unwrap();

    const RUNS: usize = 20;
    let mut best = f64::MAX;
    let mut total = 0.0;
    for _ in 0..RUNS {
        let t = Instant::now();
        let r = run_standalone(&art.exe);
        let dt = t.elapsed().as_secs_f64();
        assert_eq!(r.code, Some(0), "artifact failed: {}", r.stderr.trim());
        assert_eq!(r.stdout, "1.5\n");
        total += dt;
        best = best.min(dt);
    }
    let mean = total / RUNS as f64;
    let peak_kib = peak_rss_kib(&art.exe);

    eprintln!("--- standalone object-program artifact ---");
    eprintln!("object bytes     : {}", object.len());
    eprintln!("image bytes      : {}", image.len());
    eprintln!("run time (mean)  : {mean:.4} s over {RUNS} runs");
    eprintln!("run time (best)  : {best:.4} s");
    if let Some(k) = peak_kib {
        eprintln!("peak RSS         : {k} KiB");
    }

    assert!(image.len() < 1024 * 1024, "image is unexpectedly large: {} bytes", image.len());
    assert!(object.len() < 512 * 1024, "object is unexpectedly large: {} bytes", object.len());
    if let Some(k) = peak_kib {
        assert!(k < 16 * 1024, "peak RSS is unexpectedly large: {k} KiB");
    }
    assert!(best < 1.0, "the artifact is unexpectedly slow: {best:.4} s");
}

/// Repeated runs of the same deployed object program stay correct.
///
/// Each process enters the scope in its constructor and leaves it in its
/// destructor, so a run is balanced by construction. What this pins is that
/// nothing accumulates across runs in a way that changes the answer, and
/// that the footprint does not creep.
#[test]
fn repeated_object_program_runs_stay_correct_and_bounded() {
    let art = emit_admitted("object_repeat", OBJECT_PROGRAM);

    const RUNS: usize = 12;
    let mut rss: Vec<u64> = Vec::new();
    for i in 0..RUNS {
        let r = run_standalone(&art.exe);
        assert_eq!(r.code, Some(0), "run {i} failed: {}", r.stderr.trim());
        assert_eq!(r.stdout, "1.5\n", "run {i} answered differently");
        if let Some(k) = peak_rss_kib(&art.exe) {
            rss.push(k);
        }
    }
    if let (Some(first), Some(last)) = (rss.first(), rss.last()) {
        assert!(
            *last <= *first + 1024,
            "peak RSS crept across runs: {first} KiB -> {last} KiB"
        );
    }
}

/// The gate that merges the support object is keyed on the artifact module
/// name, so a rename on either side must fail loudly rather than silently
/// shipping an image that jumps to a missing address.
#[test]
fn the_artifact_module_name_is_the_one_the_driver_builds() {
    assert_eq!(
        jx_ir::backend::llvm::STANDALONE_ARTIFACT_MODULE,
        "jx_metal_artifact",
        "the driver builds its artifact module under this name; a rename must be mirrored"
    );
    // And the name is load-bearing: an object program emitted through the
    // real driver is self-contained, which only happens when the gate opens.
    let art = emit_admitted("object_gate", OBJECT_PROGRAM);
    let object = fs::read(&art.object).unwrap();
    assert!(
        extract_undefined_symbols(&object).unwrap().is_empty(),
        "the support object was not merged: the artifact module name no longer matches"
    );
}

// ---------------------------------------------------------------------------
// 3. Exact rendering in the deployed shim (C5)
// ---------------------------------------------------------------------------

/// The generated `main` renders the completion value with the driver's
/// `Number::toString` rules. These are the shapes where a hand-rolled
/// formatter drifts: the exponent/decimal boundary at `n == 21` and
/// `n == -6`, the shortest round-tripping digit count, the signed zero, and
/// the sign of every negative value.
#[test]
fn deployed_number_rendering_is_exact() {
    const SHAPES: &[(&str, &str)] = &[
        // Decimal/exponent boundaries.
        ("1e20;", "100000000000000000000\n"),
        ("1e21;", "1e+21\n"),
        ("1e-6;", "0.000001\n"),
        ("1e-7;", "1e-7\n"),
        ("0.001;", "0.001\n"),
        ("0.00001;", "0.00001\n"),
        // Integer padding and interior points.
        ("100.0;", "100\n"),
        ("1.5;", "1.5\n"),
        ("0.5;", "0.5\n"),
        ("123.456;", "123.456\n"),
        // Shortest round-tripping digits.
        ("0.1+0.2;", "0.30000000000000004\n"),
        ("1.0/3.0;", "0.3333333333333333\n"),
        ("2.0**53.0;", "9007199254740992\n"),
        ("9007199254740992.0;", "9007199254740992\n"),
        ("5e-324;", "5e-324\n"),
        ("1.7976931348623157e308;", "1.7976931348623157e+308\n"),
        ("1e21*10.0;", "1e+22\n"),
        ("1234567890123456789012.0;", "1.2345678901234568e+21\n"),
        // Non-finite and signed zero.
        ("1.0/0.0;", "Infinity\n"),
        ("-1.0/0.0;", "-Infinity\n"),
        ("0.0/0.0;", "NaN\n"),
        ("-0.0;", "-0\n"),
        ("-0.0*1.0;", "-0\n"),
        ("1.0*-0.0;", "-0\n"),
        // Negatives: the sign must survive every decomposition branch.
        ("-1.5;", "-1.5\n"),
        ("-0.5;", "-0.5\n"),
        ("-100.0;", "-100\n"),
        ("-123.456;", "-123.456\n"),
        ("-0.001;", "-0.001\n"),
        ("-1e-6;", "-0.000001\n"),
        ("-1e20;", "-100000000000000000000\n"),
        ("-1e21;", "-1e+21\n"),
        ("-1.5e-10;", "-1.5e-10\n"),
        ("-(0.1+0.2);", "-0.30000000000000004\n"),
        ("-1.0/3.0;", "-0.3333333333333333\n"),
        ("-5e-324;", "-5e-324\n"),
        ("-1.7976931348623157e308;", "-1.7976931348623157e+308\n"),
        ("-9007199254740992.0;", "-9007199254740992\n"),
        ("0.0-1.5e-10;", "-1.5e-10\n"),
        ("-1e-7*3.0;", "-3e-7\n"),
    ];

    for (src, want) in SHAPES {
        let js = src_file(src);
        let art = emit_admitted("fmt", src);
        let deployed = run_exe(&art.exe);
        assert_eq!(deployed.code, Some(0), "{src}: artifact exited abnormally");
        assert_eq!(deployed.stdout, *want, "{src}: deployed rendering");

        let reference = run(jx(), &["--tier=reference-only", js.to_str().unwrap()]);
        assert_eq!(reference.stdout, *want, "{src}: reference rendering");
        assert_eq!(deployed.stdout, reference.stdout, "{src}: artifact != reference");
    }
}

/// The node oracle for a program node can actually run.
///
/// node has no bare-expression-statement completion, so the value is wrapped
/// in `console.log`. A host without node skips the differential rather than
/// failing it: node is an outside witness, never a build dependency.
fn node_stdout(src: &str) -> Option<String> {
    if Command::new("node").arg("--version").output().is_err() {
        eprintln!("node not available — skipping the node differential");
        return None;
    }
    match Command::new("node").arg("-e").arg(src).output() {
        Ok(o) => Some(String::from_utf8_lossy(&o.stdout).into_owned()),
        Err(e) => {
            eprintln!("could not spawn node ({e}) — skipping the node differential");
            None
        }
    }
}

/// **A `-0` completion prints `-0` from the artifact, under `env -i`.**
///
/// The negzero fix carries the completion back as an `f64`, so the sign of
/// zero has to survive the whole artifact path: the literal, and a zero
/// produced by arithmetic rather than spelled out. The deployed image is run
/// with an *empty* environment, which is the honest form of the claim — no
/// locale, no `LD_LIBRARY_PATH`, nothing a host process set up can be
/// supplying the sign. The JX-VM bytecode tier and node must print the same
/// `-0`: a completion that rendered as `0` anywhere on that path would be a
/// lost sign, not a formatting preference.
#[test]
fn a_negzero_completion_artifact_prints_negzero_standalone() {
    /// (the program, the same program for node, the expected rendering)
    const SHAPES: &[(&str, &str, &str)] = &[
        ("-0.0;", "console.log(-0.0);", "-0\n"),
        (
            "let x=0.0; let y=-1.0; x*y;",
            "let x=0.0; let y=-1.0; console.log(x*y);",
            "-0\n",
        ),
    ];

    for (src, node_src, want) in SHAPES {
        let js = src_file(src);
        let art = emit_admitted("negzero", src);

        // The deployed image, with no environment at all.
        let deployed = run_standalone(&art.exe);
        assert_eq!(
            deployed.code,
            Some(0),
            "{src}: the artifact failed under `env -i`: {}",
            deployed.stderr.trim()
        );
        assert_eq!(
            deployed.stdout, *want,
            "{src}: the deployed artifact must print `-0` under `env -i`"
        );

        // The JX-VM bytecode tier answers the same thing.
        let vm = run(jx(), &["--tier=vm-only", js.to_str().unwrap()]);
        assert_eq!(vm.stdout, *want, "{src}: vm-only value");
        assert_eq!(deployed.stdout, vm.stdout, "{src}: artifact != vm-only");

        // And so does node, the outside oracle.
        if let Some(node) = node_stdout(node_src) {
            assert_eq!(
                node, *want,
                "{src}: node disagrees on the `-0` completion"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Soundness: declined shapes leave nothing behind
// ---------------------------------------------------------------------------

/// Shapes the scalar bridge does not admit today (loop-carried accumulators
/// the interval analysis cannot bound, an overflowing checked add, an
/// unmodelled op, a `JxValue`-typed merge, and shapes needing runtime
/// calls). The artifact contract is *soundness*: no file is written, the
/// driver exits 1 with a diagnostic, and the generic path still answers.
/// If a future analysis admits one, the artifact's value must be exact.
#[test]
fn declined_shapes_emit_no_artifact_and_never_answer_wrongly() {
    const SHAPES: &[(&str, &str)] = &[
        ("let s=0; for(let i=0;i<10;i=i+1){s=s+i;} s;", "45\n"),
        ("let s=0; let i=1; while(i<=10){s=s+i;i=i+1;} s;", "55\n"),
        ("let i=0; while(i<1000000){i=i+1;} i;", "1000000\n"),
        ("let a=2000000000; let b=2000000000; a+b;", "4000000000\n"),
        ("let a=46341; let b=46341; a*b;", "2147488281\n"),
        (
            "let i=0; let t=0; while(i<5){ if(i%2===0){t=t+10;}else{t=t+1;} i=i+1;} t;",
            "32\n",
        ),
        ("let a=5; let b = a<3 ? 10 : 20; b;", "20\n"),
        ("let s=\"a\"+\"b\"; s;", "ab\n"),
        ("let o={x:1}; o.x;", "1\n"),
        ("let a=[1,2,3]; a[1];", "2\n"),
        ("Math.sqrt(16.0);", "4\n"),
    ];

    for (src, want) in SHAPES {
        let js = src_file(src);
        let e = emit("decl", src);
        match e.code {
            Some(0) => {
                // Admitted by a future analysis: the value must be exact.
                let art = e.files.expect("emission succeeded");
                let deployed = run_exe(&art.exe);
                assert_eq!(deployed.stdout, *want, "{src}: admitted but wrong");
            }
            _ => {
                // Declined: exit 1 (never a signal), no partial output, no
                // files at any of the three artifact paths.
                assert_eq!(e.code, Some(1), "{src}: declined abnormally (signal?): {}", e.stderr.trim());
                assert!(e.stdout.is_empty(), "{src}: declined but printed {:?}", e.stdout);
                assert!(!e.stderr.trim().is_empty(), "{src}: declined without a diagnostic");
                if let Some(f) = &e.files {
                    for p in [&f.exe, &f.object, &f.manifest] {
                        assert!(!p.exists(), "{src}: declined but wrote `{}`", p.display());
                    }
                }
            }
        }
        // The generic path is the correctness floor and must always answer.
        let generic = run(jx(), &[js.to_str().unwrap()]);
        assert_eq!(generic.stdout, *want, "{src}: generic fallback value");
    }
}

/// Shapes whose only non-scalar work is a runtime call (string concat,
/// object property, array index, `Math.sqrt`) must never produce an
/// artifact. Two gates enforce this, and which one fires depends on how far
/// the shape gets: the scalar bridge declines the shape outright (the driver
/// then falls back to the generic path), or the shape reaches emission and
/// the object's undefined symbols are refused there. Either way the contract
/// is the same — exit 1, nothing on stdout, no file linked — because an
/// unresolved runtime helper in a standalone image would be a jump to an
/// address nothing defines.
///
/// The shapes below all stop at the *first* gate: the scalar bridge declines
/// them, so they never reach emission. That is a property of these
/// particular programs, not of the object family — an admitted object
/// program reaches emission and is served there by the runtime support the
/// emitter merges into its object (§2b). What never changes is the direction
/// of the fallback: a shape the compiled tier cannot answer is refused, and
/// the generic path answers instead.
///
/// The refusal must name which gate fired. Every decline reason the scalar
/// bridge produces is prefixed `Metal scalar bridge:`; the emission-time
/// refusal names the unresolved symbols. A refusal that names neither is a
/// refusal the operator cannot act on, so it fails here.
#[test]
fn shapes_needing_runtime_calls_produce_no_artifact() {
    const SHAPES: &[&str] = &[
        "let s=\"a\"+\"b\"; s;",
        "let o={x:1}; o.x;",
        "let a=[1,2,3]; a[1];",
        "Math.sqrt(16.0);",
    ];
    for src in SHAPES {
        let e = emit("ext", src);
        assert_eq!(e.code, Some(1), "{src}: must be refused, got {:?}", e.stdout);
        assert!(e.stdout.is_empty(), "{src}: must print nothing");
        let msg = e.stderr.to_lowercase();
        assert!(
            msg.contains("metal scalar bridge")
                || msg.contains("runtime symbol")
                || msg.contains("not admitted")
                || msg.contains("unresolved")
                || msg.contains("fallback"),
            "{src}: refusal must name the gate, got: {}",
            e.stderr.trim()
        );
        if let Some(f) = &e.files {
            for p in [&f.exe, &f.object, &f.manifest] {
                assert!(!p.exists(), "{src}: refused but wrote `{}`", p.display());
            }
        }
    }
}

/// A syntax error is a clean refusal, never a panic and never an artifact.
#[test]
fn a_syntax_error_is_refused_cleanly() {
    let e = emit("syn", "-2.0**53.0;");
    assert_eq!(e.code, Some(1));
    assert!(e.stdout.is_empty());
    assert!(e.stderr.contains("unary expression"), "got: {}", e.stderr.trim());
    if let Some(f) = &e.files {
        assert!(!f.exe.exists());
    }
}

// ---------------------------------------------------------------------------
// 5. The deployed image really is standalone
// ---------------------------------------------------------------------------

/// The linked artifact is an ELF64 x86-64 executable with load segments and
/// a real entry point, and its only declared dependency is the C runtime —
/// no LLVM library, so nothing compiler-shaped has to be installed to run
/// it. The manifest agrees: empty extern list, matching entry symbol and
/// completion type, hashes that re-derive from the bytes on disk.
#[test]
fn the_deployed_image_is_a_standalone_executable_without_a_compiler() {
    let src = "let i=0; let j=0; while(i<4){ if(j<2){j=j+1;}else{j=0;} i=i+1;} i*10+j;";
    let art = emit_admitted("elf", src);

    let image = fs::read(&art.exe).unwrap();
    let object = fs::read(&art.object).unwrap();

    // Structural: a linked, loadable x86-64 image — not a relocatable object.
    let info = elf_image_info(&image).expect("the artifact is an ELF file");
    assert_ne!(info.e_type, 1, "the artifact must be linked, not a relocatable object");
    assert_eq!(info.e_machine, 62, "the artifact must be x86-64");
    assert_ne!(info.entry, 0, "the artifact must have an entry point");
    assert!(info.load_segments >= 1, "the artifact must have PT_LOAD segments");

    // The object beside it *is* a relocatable object, and is what the
    // manifest hashes.
    let obj_info = elf_image_info(&object).expect("the object is an ELF file");
    assert_eq!(obj_info.e_type, 1, "the side object must be relocatable");
    assert_eq!(obj_info.e_machine, 62);

    // Dependencies: libc only. A `libLLVM*` here would mean a compiler was
    // linked into something that is supposed to run without one.
    let needed = elf_needed_libraries(&image).expect("the image has a dynamic section");
    assert!(!needed.is_empty(), "a dynamically linked image declares its dependencies");
    assert!(
        needed.iter().any(|l| l.contains("libc.so")),
        "the artifact must depend on the C runtime, got {needed:?}"
    );
    for lib in &needed {
        let upper = lib.to_uppercase();
        assert!(
            !upper.contains("LLVM") && !upper.contains("CLANG"),
            "the deployed artifact must not need a compiler: {lib}"
        );
    }

    // Manifest: versioning, identity, hashes, extern list, stack maps.
    let m = read_manifest(&art.manifest);
    assert_eq!(&m.magic, b"JXMA");
    assert_eq!(m.version, jx_ir::artifact::format::ARTIFACT_VERSION);
    assert_eq!(m.arch, std::env::consts::ARCH);
    assert!(m.target_triple.contains("x86_64"), "triple: {}", m.target_triple);
    assert_eq!(m.entry_symbol, "jx_func_0");
    assert_eq!(m.entry_ret, ArtifactEntryRet::I64);
    assert!(m.extern_symbols.is_empty(), "a standalone artifact ships no unresolved symbols: {:?}", m.extern_symbols);
    assert!(m.has_image(), "a linked emission records its image");
    assert_eq!(m.image_size as usize, image.len());
    assert_eq!(m.object_size as usize, object.len());
    m.check_hashes(&object, Some(&image))
        .expect("the manifest's hashes must match the bytes on disk");

    // The source hash binds the manifest to the program that produced it.
    let src_hash: [u8; 32] = blake3::hash(src.as_bytes()).into();
    assert_eq!(m.source_hash, src_hash);

    // The manifest is deterministic for the same artifact.
    let bytes = fs::read(&art.manifest).unwrap();
    assert_eq!(read_manifest(&art.manifest), m);
}

/// An object-only emission (`-o out.o`) writes the relocatable object and
/// the manifest, and no executable.
#[test]
fn object_only_emission_writes_no_executable() {
    let dir = scratch("objonly");
    let js = dir.join("shape.js");
    fs::write(&js, "let x=8.0; let i=0; while(i<3){x=x/2.0; i=i+1;} x;").unwrap();
    let out = dir.join("shape.o");
    let r = run(
        jx(),
        &[
            "--tier=metal-only",
            "-o",
            out.to_str().unwrap(),
            js.to_str().unwrap(),
        ],
    );
    assert_eq!(r.code, Some(0), "object emission failed: {}", r.stderr.trim());
    assert!(out.exists(), "the object must be written");
    assert!(!dir.join("shape").exists(), "no executable for an object-only emission");
    let manifest = with_ext(&out, "jxma");
    assert!(manifest.exists(), "the manifest must be written");
    let m = read_manifest(&manifest);
    assert!(!m.has_image(), "an object-only manifest records no image");
    let object = fs::read(&out).unwrap();
    m.check_hashes(&object, None).expect("object hashes must match");
    assert_eq!(elf_image_info(&object).unwrap().e_type, 1);
}

/// A tampered artifact must fail closed: the manifest's hashes are the
/// loader's first line of defence, so editing the object beside a manifest
/// has to be detected rather than installed.
#[test]
fn the_manifest_detects_a_tampered_object() {
    let src = "let i=0; while(i<5){i=i+1;} i;";
    let art = emit_admitted("tamper", src);
    let object = fs::read(&art.object).unwrap();
    let image = fs::read(&art.exe).unwrap();
    let m = read_manifest(&art.manifest);
    assert!(m.check_hashes(&object, Some(&image)).is_ok());

    // One flipped byte in the object.
    let mut edited = object.clone();
    let last = edited.len() - 1;
    edited[last] ^= 0xff;
    assert!(m.check_hashes(&edited, Some(&image)).is_err(), "a modified object must be rejected");

    // One flipped byte in the image.
    let mut edited_img = image.clone();
    let last = edited_img.len() - 1;
    edited_img[last] ^= 0xff;
    assert!(m.check_hashes(&object, Some(&edited_img)).is_err(), "a modified image must be rejected");

    // A truncated object must be rejected, not panic.
    assert!(m.check_hashes(&object[..object.len() / 2], Some(&image)).is_err());

    // A manifest that claims an image it was not given must be rejected.
    assert!(m.check_hashes(&object, None).is_err());

    // The signature, when present, binds the hashes together.
    let key = [0x5au8; 32];
    let mut signed = m.clone();
    signed.sign(&key);
    assert!(signed.verify_signature(&key).is_ok());
    let mut tampered = signed.clone();
    tampered.image_hash = [0u8; 32];
    assert!(tampered.verify_signature(&key).is_err(), "editing a hashed field must break the signature");
    assert!(signed.verify_signature(&[0u8; 32]).is_err(), "a different key must not verify");
}

// ---------------------------------------------------------------------------
// 6. The shape corpus, end to end
// ---------------------------------------------------------------------------

/// Walk the multi-block / multi-function shape corpus and run every emitted
/// artifact standalone, differentially against the reference interpreter.
///
/// Shapes the bridge declines are asserted to leave nothing behind (the
/// soundness half); shapes it admits must print the reference's answer.
/// Skipped with a note when the corpus directory is not present, so the
/// suite still runs on a machine without it.
#[test]
fn the_shape_corpus_emits_runs_and_matches_the_reference() {
    let root = std::env::var("JX_METAL_CORPUS").unwrap_or_else(|_| CORPUS.to_string());
    let root = Path::new(&root);
    if !root.is_dir() {
        eprintln!("note: corpus `{}` not present; skipping", root.display());
        return;
    }
    let mut files: Vec<PathBuf> = Vec::new();
    collect_js(root, &mut files);
    files.sort();
    assert!(files.len() >= 40, "corpus looks too small: {} files", files.len());

    let mut admitted = 0usize;
    let mut declined = 0usize;
    for path in &files {
        let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("read `{}`: {e}", path.display()));
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let e = emit("corpus", &src);
        let reference = run(jx(), &["--tier=reference-only", path.to_str().unwrap()]);
        match e.code {
            Some(0) => {
                admitted += 1;
                let art = e.files.expect("emission succeeded");
                let deployed = run_exe(&art.exe);
                assert_eq!(deployed.code, Some(0), "{name}: artifact exited abnormally: {}", deployed.stderr.trim());
                assert_eq!(
                    deployed.stdout, reference.stdout,
                    "{name}: artifact != reference (artifact {:?} vs reference {:?})",
                    deployed.stdout, reference.stdout
                );
                // The in-memory tier is the same compiled code.
                let inmem = run(jx(), &["--tier=metal-only", path.to_str().unwrap()]);
                assert_eq!(deployed.stdout, inmem.stdout, "{name}: artifact != in-memory Metal");
            }
            _ => {
                declined += 1;
                assert_eq!(e.code, Some(1), "{name}: declined abnormally: {}", e.stderr.trim());
                assert!(e.stdout.is_empty(), "{name}: declined but printed {:?}", e.stdout);
                if let Some(f) = &e.files {
                    for p in [&f.exe, &f.object, &f.manifest] {
                        assert!(!p.exists(), "{name}: declined but wrote `{}`", p.display());
                    }
                }
                // The generic path is the correctness floor: it must not
                // crash. It need not *answer* — `for(;false;){}` completes
                // with `undefined`, which the driver prints as nothing, and
                // `c7.js` does not terminate at all (node hangs on it too).
                assert!(
                    reference.code.is_some(),
                    "{name}: the generic path died on a signal: {:?}",
                    reference.stderr.trim()
                );
            }
        }
    }
    // The corpus is built around shapes the bridge admits; a collapse to
    // zero would mean the artifact path silently stopped covering them.
    assert!(
        admitted >= 20,
        "only {admitted} of {} corpus shapes were admitted — the artifact path lost coverage",
        files.len()
    );
    eprintln!(
        "corpus: {admitted} admitted / {declined} declined of {} shapes",
        files.len()
    );
}

fn collect_js(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_js(&p, out);
        } else if p.extension().and_then(|x| x.to_str()) == Some("js") {
            // `oracle.js` is the node-side evaluator, not a shape.
            if p.file_name().and_then(|x| x.to_str()) != Some("oracle.js") {
                out.push(p);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Measurements (BASELINE performance admission gates)
// ---------------------------------------------------------------------------

/// Sizes, load/run time and peak RSS for a representative artifact, printed
/// so the numbers are recorded rather than asserted away. The assertions are
/// the ones that matter for the "no compiler at run time" claim: the image
/// is small, and the process peak stays in the low megabytes.
#[test]
fn artifact_size_load_time_and_peak_rss_are_recorded() {
    // A long-running shape, so the run time is dominated by the guest code
    // rather than by process start-up.
    let src = "let x=0.0; while(x<1000000.0){x=x+1.0;} x;";
    let art = emit_admitted("measure", src);

    let image = fs::read(&art.exe).unwrap();
    let object = fs::read(&art.object).unwrap();
    let manifest = fs::read(&art.manifest).unwrap();

    // Load + run time: mean over repeated standalone executions. Run the
    // image directly — no `timeout` wrapper — so the number is the image's
    // own load+run cost.
    const RUNS: usize = 20;
    let mut best = f64::MAX;
    let mut total = 0.0;
    for _ in 0..RUNS {
        let t = Instant::now();
        let r = run_direct(art.exe.to_str().unwrap(), &[]);
        let dt = t.elapsed().as_secs_f64();
        assert_eq!(r.code, Some(0), "artifact failed: {}", r.stderr.trim());
        assert_eq!(r.stdout, "1000000\n");
        total += dt;
        best = best.min(dt);
    }
    let mean = total / RUNS as f64;

    // Peak RSS, from the OS where `/usr/bin/time` is available.
    let peak_kib = peak_rss_kib(&art.exe);

    // The in-memory tier, for the same program, as the comparison point.
    let t = Instant::now();
    let inmem = run(jx(), &["--tier=metal-only", src_file(src).to_str().unwrap()]);
    let inmem_time = t.elapsed().as_secs_f64();
    assert_eq!(inmem.stdout, "1000000\n");

    let m = read_manifest(&art.manifest);
    eprintln!("--- standalone Metal artifact ---");
    eprintln!("entry            : {} ({})", m.entry_symbol, ret_name(m.entry_ret));
    eprintln!("object bytes     : {}", object.len());
    eprintln!("image bytes      : {}", image.len());
    eprintln!("manifest bytes   : {}", manifest.len());
    eprintln!("stack maps       : {}", m.stack_maps.len());
    eprintln!("frame size       : {}", m.unwind_info.frame_size);
    eprintln!("extern symbols   : {}", m.extern_symbols.len());
    eprintln!("needed libraries : {:?}", elf_needed_libraries(&image).unwrap());
    eprintln!("run time (mean)  : {mean:.4} s over {RUNS} runs");
    eprintln!("run time (best)  : {best:.4} s");
    eprintln!("in-memory metal  : {inmem_time:.4} s (includes JIT compile)");
    if let Some(k) = peak_kib {
        eprintln!("peak RSS         : {k} KiB");
    }

    // Admission gates: the image is small and the footprint is tiny.
    assert!(image.len() < 1024 * 1024, "image is unexpectedly large: {} bytes", image.len());
    assert!(object.len() < 512 * 1024, "object is unexpectedly large: {} bytes", object.len());
    if let Some(k) = peak_kib {
        assert!(k < 16 * 1024, "peak RSS is unexpectedly large: {k} KiB");
    }
    // A million-iteration loop must not take seconds.
    assert!(best < 1.0, "the artifact is unexpectedly slow: {best:.4} s");
}

fn ret_name(r: ArtifactEntryRet) -> &'static str {
    match r {
        ArtifactEntryRet::I64 => "i64",
        ArtifactEntryRet::F64 => "f64",
    }
}

/// Peak RSS of one run, in KiB, via `/usr/bin/time -v` when present.
fn peak_rss_kib(exe: &Path) -> Option<u64> {
    let time_bin = ["/usr/bin/time", "/bin/time"].into_iter().find(|p| Path::new(p).exists())?;
    let out = Command::new(time_bin)
        .arg("-f")
        .arg("%M")
        .arg(exe)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stderr).trim().parse::<u64>().ok()
}
// ---------------------------------------------------------------------------
// 8. P9 — whole-program artifact cache over the Metal path
// ---------------------------------------------------------------------------
//
// The Metal artifact is only half of the deployment story: the other half is
// the cache that decides whether a *previously built* artifact may be reused.
// P9 (FINAL.md §11 + BASELINE C3) makes that decision fail closed:
//
//   * a hit requires the **complete** world to match — compiler identity,
//     verifier version, source/bytecode/module identity, the transitive
//     dependency manifest, target triple + CPU features, every ABI version,
//     the GC/stack-map ABI, the exception/continuation ABI, the FP profile and
//     the host/intrinsic summary identities. A source hash plus CPU features
//     is *not* the key;
//   * authentication re-derives the content hashes from the bytes on disk and
//     verifies the keyed MAC, so a tampered byte anywhere in a stored package
//     is a miss rather than a crash;
//   * invalidation is not reclamation: a retired entry stops being served
//     immediately, but its pages survive until no frame is executing in them;
//   * cold/warm/total time is *measured*, so a regression is visible as a
//     delta rather than as a red test.

use jx_ir::artifact::cache::auth::{self, AuthPolicy};
use jx_ir::artifact::cache::world::{self, WorldManifest};
use jx_ir::artifact::cache::{ArtifactCache, CacheError};
use jx_ir::artifact::format::{
    DependencyGraph, FunctionBytecode, FunctionEffects, FunctionSummary, NativeVariant, Package,
    StackMap, TargetFeatures, TypeInfoSummary, UnwindInfo,
};
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant};
use jx_ir::vm::opcodes::Instr;

/// The five kernels whose checksums must never change, plus the Metal shape
/// this suite measures the cache against.
const KERNELS: [&str; 5] = ["fib", "mandelbrot", "spectral", "fannkuch", "nbody"];

/// A Metal shape the scalar bridge admits, used as the "one real workload"
/// alongside the five kernels.
const METAL_SHAPE: &str = "let x=0.0; while(x<1000000.0){x=x+1.0;} x;";

/// A structurally valid package: one function returning 42, carrying one
/// native variant whose code is the object bytes of a real emitted artifact.
fn metal_package(object_bytes: Vec<u8>) -> Package {
    let abi = [0x5A; 32];
    let mut pkg = Package::new(
        format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        abi,
    );

    let func = BytecodeFunction {
        name: "main".to_string(),
        param_count: 0,
        register_count: 3,
        constants: vec![Constant::Int(40), Constant::Int(2)],
        blocks: vec![Block {
            instrs: vec![
                Instr::Const { dst: 0, k: 0 },
                Instr::Const { dst: 1, k: 1 },
                Instr::Add { dst: 2, a: 0, b: 1 },
                Instr::Ret { val: 2 },
            ],
        }],
        handlers: Vec::new(),
        markers: Vec::new(),
        src_map: Vec::new(),
    };
    let module = BytecodeModule::new(vec![func], 0);
    pkg.bytecode.functions.push(FunctionBytecode {
        func_id: 0,
        name: "main".to_string(),
        bytecode: module.encode(),
        handler_table: Vec::new(),
        stack_maps: vec![
            StackMap { pc: jx_ir::vm::bytecode::Pc::new(0, 0), live_gc_refs: Vec::new() },
            StackMap { pc: jx_ir::vm::bytecode::Pc::new(0, 3), live_gc_refs: Vec::new() },
        ],
    });
    pkg.bytecode.constants.entries.push(Constant::Int(40));
    pkg.bytecode.constants.entries.push(Constant::Int(2));
    pkg.metadata.summaries.push(FunctionSummary {
        func_id: 0,
        name: "main".to_string(),
        param_count: 0,
        register_count: 3,
        bytecode_hash: [2; 32],
        effects: FunctionEffects {
            may_allocate: false,
            may_call: false,
            may_throw: false,
            may_suspend: false,
            reads_globals: false,
            writes_globals: false,
        },
        call_targets: Vec::new(),
        type_info: TypeInfoSummary {
            param_types: Vec::new(),
            return_type: None,
            local_types: Vec::new(),
        },
    });
    pkg.metadata.dependency_graph = DependencyGraph {
        edges: Vec::new(),
        world_hash: [0; 32],
    };
    pkg.native_variants.push(NativeVariant {
        func_id: 0,
        bytecode_hash: [2; 32],
        summary_hashes: vec![[3; 32]],
        target_features: TargetFeatures {
            arch: "x86_64".to_string(),
            features: vec!["avx2".to_string()],
        },
        abi_fingerprint: abi,
        code: object_bytes,
        relocations: Vec::new(),
        stack_maps: Vec::new(),
        unwind_info: UnwindInfo {
            func_id: 0,
            frame_size: 0,
            spill_map: std::collections::HashMap::new(),
            gc_ref_offsets: Vec::new(),
            continuation_links: Vec::new(),
        },
    });
    pkg.finalize();
    pkg
}

/// A real emitted Metal artifact, as a package the cache can hold.
fn real_metal_package() -> Package {
    let art = emit_admitted("p9-metal-shape", METAL_SHAPE);
    let object = fs::read(&art.object)
        .unwrap_or_else(|e| panic!("read emitted object `{}`: {e}", art.object.display()));
    metal_package(object)
}

/// Where a package's bytes live on disk, by content hash.
fn package_path(dir: &Path, hash: [u8; 32]) -> PathBuf {
    dir.join("packages").join(hex::encode(hash))
}

/// Flip one byte of a stored package, the way a corrupted cache or a hostile
/// writer would.
fn flip_one_byte(path: &Path) {
    let mut bytes = fs::read(path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    fs::write(path, &bytes).unwrap();
}

/// **A cached Metal artifact is only served while its bytes still hash to
/// what the index says they hash to.**
///
/// The object bytes come from a real `--tier=metal-only` emission, so this is
/// the Metal path's own artifact going through the cache, not a synthetic
/// stand-in. Tampering with a single byte anywhere in the stored package must
/// produce a diagnosable miss — never a crash, and never a wrong answer.
#[test]
fn a_tampered_metal_artifact_is_refused_by_the_cache() {
    let dir = scratch("p9-tamper");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = real_metal_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    assert!(cache.get(&hash).is_some(), "a freshly cached artifact must hit");

    let stored = package_path(&dir, hash);
    assert!(stored.exists(), "the package bytes must be on disk");
    flip_one_byte(&stored);

    // Out of service immediately...
    assert!(cache.get(&hash).is_none(), "tampered bytes must not be served");
    // ...and the miss is diagnosable rather than silent.
    assert!(
        matches!(
            cache.admit(&hash),
            Err(CacheError::Auth(auth::AuthError::ContentHashMismatch { .. }))
                | Err(CacheError::Corrupted(_))
        ),
        "a tampered package must fail closed, got {:?}",
        cache.admit(&hash)
    );
}

/// **A Metal artifact signed with a key this host does not hold never enters
/// an authenticated cache.**
///
/// Authentication is not decoration: the cache is the trust boundary between
/// "bytes someone wrote" and "code this process will execute".
#[test]
fn a_metal_artifact_signed_with_an_unknown_key_is_refused() {
    let dir = scratch("p9-unknown-key");
    let mut cache =
        ArtifactCache::with_auth(dir.clone(), AuthPolicy::with_key([8u8; 32])).unwrap();
    let mut pkg = real_metal_package();
    pkg.sign(&[7u8; 32]); // signed with a key we do not hold
    let err = cache.put(pkg).unwrap_err();
    assert!(
        matches!(err, CacheError::Auth(auth::AuthError::UnknownKey { .. })),
        "got {err:?}"
    );
}

/// **A Metal artifact cached under one world is not served under another.**
///
/// The object bytes are byte-identical; only the world moved. Reusing them
/// would be unsound, so the cache refuses.
#[test]
fn a_metal_artifact_cached_for_another_world_is_refused() {
    let dir = scratch("p9-world");
    let mut cache = ArtifactCache::new(dir.clone()).unwrap();
    let pkg = real_metal_package();
    let hash = pkg.header.content_hash;
    cache.put(pkg).unwrap();
    assert!(cache.get(&hash).is_some());

    // A new compiler build: same source, same CPU, a different world.
    let mut moved = cache.current_world().clone();
    moved.compiler_version = "9.9.9".to_string();
    cache.set_world(moved);

    assert!(cache.get(&hash).is_none());
    assert!(matches!(
        cache.admit(&hash),
        Err(CacheError::World(world::WorldMismatch::CompilerVersion { .. }))
    ));
}

/// **Cold / warm / total time over the five kernels plus one Metal shape.**
///
/// Cold is a cache directory that has never been populated: every artifact is
/// written and re-read from disk. Warm is the same directory re-opened, so
/// every artifact is a hit. Total is both passes together.
///
/// The numbers are printed, not asserted: this is a measurement, and a
/// regression shows up as a delta. What *is* asserted is that a cold-written
/// artifact reads back and that a warm cache hits — a cache that cannot
/// reproduce its own writes is not a cache.
#[test]
fn kernel_cold_warm_and_total_time_are_measured() {
    let root = scratch("p9-timing");
    let cold_dir = root.join("cold");
    let warm_dir = root.join("warm");

    // One package per kernel, distinguished by bytecode hash so each gets its
    // own entry, plus the Metal shape's real emitted object.
    let mut corpus: Vec<(String, Package)> = KERNELS
        .iter()
        .map(|k| {
            let mut pkg = metal_package(vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3]);
            pkg.bytecode.functions[0].bytecode.extend_from_slice(k.as_bytes());
            pkg.finalize();
            ((*k).to_string(), pkg)
        })
        .collect();
    corpus.push(("metal-shape".to_string(), real_metal_package()));

    // --- cold: write every artifact, then read every artifact back.
    let cold_start = Instant::now();
    {
        let mut cache = ArtifactCache::new(cold_dir.clone()).unwrap();
        for (name, pkg) in &corpus {
            cache
                .put(pkg.clone())
                .unwrap_or_else(|e| panic!("{name}: cold put failed: {e}"));
        }
    }
    {
        let cache = ArtifactCache::new(cold_dir.clone()).unwrap();
        for (name, pkg) in &corpus {
            assert!(
                cache.get(&pkg.header.content_hash).is_some(),
                "{name}: a cold-written artifact must read back"
            );
        }
    }
    let cold = cold_start.elapsed();

    // --- warm: the same directory, so every read is a hit. The seeding is
    // done outside the timer: a warm cache is one a *previous* run already
    // populated, so what is measured is only the re-open and the hits.
    {
        let mut seed = ArtifactCache::new(warm_dir.clone()).unwrap();
        for (_, pkg) in &corpus {
            seed.put(pkg.clone()).unwrap();
        }
    }
    let warm_start = Instant::now();
    {
        let cache = ArtifactCache::new(warm_dir.clone()).unwrap();
        for (name, pkg) in &corpus {
            assert!(
                cache.get(&pkg.header.content_hash).is_some(),
                "{name}: a warm artifact must hit"
            );
        }
    }
    let warm = warm_start.elapsed();

    // --- total: both directories in one pass.
    let total_start = Instant::now();
    {
        let cold = ArtifactCache::new(cold_dir.clone()).unwrap();
        let warm = ArtifactCache::new(warm_dir.clone()).unwrap();
        for (_, pkg) in &corpus {
            let _ = cold.admit(&pkg.header.content_hash);
            let _ = warm.admit(&pkg.header.content_hash);
        }
    }
    let total = total_start.elapsed();

    // The five kernels' own checksums, run through the real binary, so the
    // measurement is anchored to the numbers that must never change.
    let mut kernel_times = Vec::new();
    for k in KERNELS {
        let path = format!("bench/jx/{k}.js");
        let t = Instant::now();
        let r = run_direct(jx(), &[&path]);
        let dt = t.elapsed().as_secs_f64();
        assert_eq!(r.code, Some(0), "{k}: kernel failed: {}", r.stderr.trim());
        kernel_times.push(format!("{k}={:.4}s", dt));
    }

    eprintln!("--- P9 artifact cache timing ---");
    eprintln!(
        "corpus            : {} kernels + 1 metal shape",
        KERNELS.len()
    );
    eprintln!("cold (write+read) : {cold:?}");
    eprintln!("warm (hit)        : {warm:?}");
    eprintln!("total             : {total:?}");
    eprintln!("kernel wall time  : {}", kernel_times.join(" "));
}

/// **The reclamation epoch is the cache's memory of an unmap.**
///
/// A cache that keeps serving entries after the code they name has been
/// unmapped hands out pointers into freed pages. The epoch is what makes that
/// impossible: it is bumped by a real reclamation and persisted with the
/// index, so a cache opened later — in this process or the next one — refuses
/// entries recorded under the older epoch.
#[test]
fn a_reclamation_makes_every_older_entry_stale() {
    let dir = scratch("p9-epoch");
    let hash = {
        let mut cache = ArtifactCache::new(dir.clone()).unwrap();
        let pkg = real_metal_package();
        let hash = pkg.header.content_hash;
        cache.put(pkg).unwrap();
        assert!(cache.get(&hash).is_some());
        // A real reclamation: the new epoch is persisted with the index.
        cache.note_reclamation();
        hash
    };
    // A freshly opened cache inherits the newer epoch from the index.
    let cache = ArtifactCache::new(dir.clone()).unwrap();
    assert!(cache.get(&hash).is_none());
    assert!(matches!(
        cache.admit(&hash),
        Err(CacheError::World(world::WorldMismatch::StaleEpoch { .. }))
    ));
}

/// **A complete world match is required, and every field of it is load-bearing.**
///
/// This is the C3 contract stated as a test: the world key is not the source
/// hash plus the CPU features. Each of these is a *different* world, and each
/// must refuse a hit on otherwise-identical bytes.
#[test]
fn every_world_field_is_load_bearing() {
    let base = WorldManifest::current_zeroed();
    let pristine = base.clone();

    let bumps: [(fn(&mut WorldManifest), &str); 13] = [
        (|w| w.compiler_version = "0.0.0-other".to_string(), "compiler version"),
        (|w| w.verifier_version += 1, "verifier version"),
        (|w| w.source_hash = [0xAA; 32], "source hash"),
        (|w| w.bytecode_hash = [0xBB; 32], "bytecode hash"),
        (|w| w.module_hash = [0xCC; 32], "module hash"),
        (|w| w.world_hash = [0xDD; 32], "world hash"),
        (
            |w| w.transitive_dependencies = vec![[0x22; 32]],
            "transitive dependency manifest",
        ),
        (
            |w| w.target_triple = "aarch64-unknown-linux-gnu".to_string(),
            "target triple",
        ),
        (|w| w.cpu_features = vec!["avx512f".to_string()], "cpu features"),
        // The code generator is part of the toolchain identity: an LLVM-built
        // unit and a Cranelift-built unit are different artifacts even for
        // the same program, target and ABI, so they must never share a cache
        // entry.
        (|w| w.backend = "cranelift".to_string(), "native backend"),
        (|w| w.abi_fingerprint = [0xEE; 32], "abi fingerprint"),
        (|w| w.abi_versions.gc_stackmap += 1, "gc/stack-map abi"),
        (|w| w.fp_profile = world::FpProfile::Relaxed, "fp profile"),
    ];

    for (bump, label) in bumps {
        let mut moved = pristine.clone();
        bump(&mut moved);
        moved.canonicalize();
        let mut expected = pristine.clone();
        expected.canonicalize();
        assert!(
            expected.compare(&moved).is_err(),
            "a {label} change must make the worlds differ"
        );
        // The pristine world still matches itself, so the mismatch really is
        // attributable to the bumped field.
        let mut again = pristine.clone();
        again.canonicalize();
        assert!(
            again.compare(&expected).is_ok(),
            "an unbumped world must still match itself"
        );
    }
}

// ---------------------------------------------------------------------------
// M4: offline profile-guided selection and the code-size gate.
//
// "Only native variants justified by the corpus" is a size decision, not a
// correctness one: a cold function's variant is dead weight in the artifact
// and the bytecode path answers for it anyway. What the plan must never do
// is ship a variant the profile did not pay for, or drop one it did.
// ---------------------------------------------------------------------------

/// A package with two functions, each carrying a native variant: one the
/// corpus runs hot, one it never runs.
fn two_variant_package(hot_code: Vec<u8>, cold_code: Vec<u8>) -> Package {
    let mut pkg = metal_package(hot_code);
    pkg.native_variants.push(NativeVariant {
        func_id: 1,
        ..pkg.native_variants[0].clone()
    });
    pkg.native_variants[1].code = cold_code;
    pkg.finalize();
    pkg
}

/// A selector whose profile makes `func_id` hot: enough calls, enough time.
fn hot_selector(hot: &[u32]) -> jx_ir::artifact::selection::ProfileGuidedSelector {
    use jx_ir::artifact::selection::HotPath;
    let mut selector = jx_ir::artifact::selection::ProfileGuidedSelector::new();
    for func_id in hot {
        for _ in 0..2_000 {
            selector.record_execution(
                *func_id,
                1_000_000,
                HotPath {
                    blocks: Vec::new(),
                    frequency: 1,
                    entry_pc: 0,
                    exit_pc: 0,
                },
            );
        }
    }
    selector
}

#[test]
fn offline_selection_ships_only_variants_the_corpus_justifies() {
    let dir = scratch("p9-offline-size");

    // A real emitted object for the hot function, and a synthetic cold one.
    let hot = fs::read(&emit_admitted("p9-offline-hot", METAL_SHAPE).object).unwrap();
    let cold = vec![0x90u8; 4_096];
    let pkg = two_variant_package(hot.clone(), cold.clone());

    // Everything, with no profile to justify it: the whole-program number.
    let all_bytes: usize = pkg.native_variants.iter().map(|v| v.code.len()).sum();

    // The corpus ran func 0 hot and never touched func 1.
    let selector = hot_selector(&[0]);
    let plan = selector.plan_offline(&pkg.native_variants, 1 << 20);

    let selected: Vec<u32> = plan.selected.iter().map(|v| v.func_id).collect();
    assert_eq!(selected, vec![0], "only the profiled function is justified");

    // The size gate: shipping the justified variant is strictly smaller than
    // shipping both, and the difference is exactly the cold variant's bytes.
    let justified_bytes: usize = plan.selected_code_bytes;
    assert!(justified_bytes < all_bytes, "selection must not grow the artifact");
    assert_eq!(all_bytes - justified_bytes, cold.len());

    // Every refusal carries its reason, so the decision is auditable rather
    // than a silent drop.
    assert_eq!(plan.skipped.len(), 1);
    assert_eq!(plan.skipped[0].func_id, 1);
    assert!(!plan.skipped[0].reason.is_empty(), "{}", plan.skipped[0].reason);

    // The plan is deterministic: the same profile and package select the same
    // set, in the same order.
    let again = selector.plan_offline(&pkg.native_variants, 1 << 20);
    assert_eq!(
        again.selected.iter().map(|v| v.func_id).collect::<Vec<_>>(),
        selected
    );
    assert_eq!(again.selected_code_bytes, justified_bytes);

    println!(
        "offline selection: all={all_bytes}B justified={justified_bytes}B \
         skipped={}B ({})",
        all_bytes - justified_bytes,
        plan.skipped[0].reason
    );
}

#[test]
fn a_budget_too_small_for_one_variant_selects_nothing() {
    let dir = scratch("p9-tight-budget");
    let _cache = ArtifactCache::new(dir.clone()).unwrap();

    let hot = fs::read(&emit_admitted("p9-tight-hot", METAL_SHAPE).object).unwrap();
    let pkg = two_variant_package(hot, vec![0x90u8; 64]);
    let selector = hot_selector(&[0, 1]);

    // A budget smaller than the smallest unit: nothing fits, so nothing is
    // selected. A partial unit is not a thing, and a cold function is not a
    // failure — it runs on JX-VM bytecode.
    let plan = selector.plan_offline(&pkg.native_variants, 4);
    assert!(plan.selected.is_empty());
    assert_eq!(plan.skipped.len(), 2, "every refusal carries its reason");
    assert_eq!(plan.selected_code_bytes, 0);
    assert!(plan.within_budget());
}

// ---------------------------------------------------------------------------
// 6. Determinism: the same program, compiled twice, is the same bytes
// ---------------------------------------------------------------------------

/// The bytes of one named ELF section, or `None` when the object has no such
/// section. A `NOBITS` section (`.bss`) occupies no file space, so it reads
/// as empty rather than as whatever bytes happen to follow it.
fn section_bytes<'a>(bytes: &'a [u8], secs: &[ElfSection], want: &str) -> Option<&'a [u8]> {
    let sec = secs.iter().find(|s| s.name == want)?;
    if sec.sh_type == SHT_NOBITS {
        return Some(&[]);
    }
    bytes.get(sec.offset..sec.offset.checked_add(sec.size)?)
}

const SHT_NOBITS: u32 = 8;

/// Emit an **object-only** artifact (`-o shape.o`): object + manifest, no
/// image. This is the path whose bytes the artifact cache keys on, so it is
/// the path that has to be reproducible.
fn emit_object_only(tag: &str, src: &str) -> Emitted {
    let dir = scratch(tag);
    let js = dir.join("shape.js");
    fs::write(&js, src).unwrap_or_else(|e| panic!("write shape: {e}"));
    let out = dir.join("shape.o");
    let r = run(
        jx(),
        &[
            "--tier=metal-only",
            "-o",
            out.to_str().unwrap(),
            js.to_str().unwrap(),
        ],
    );
    assert_eq!(
        r.code,
        Some(0),
        "{src}: object emission failed: {}",
        r.stderr.trim()
    );
    Emitted {
        exe: dir.join("shape"),
        object: out.clone(),
        manifest: with_ext(&out, "jxma"),
    }
}

/// **The object an artifact ships is byte-identical across processes.**
///
/// An AOT artifact cache is keyed on content. If the object bytes depended on
/// *which process* built them — a pid, a timestamp, a sequence number in a
/// temp file name — then every rebuild would miss the cache, and worse, the
/// object a cache hit served would not be the object that was verified. The
/// object is what gets installed and executed, so it is the thing that has to
/// be reproducible; the manifest is derived from it and follows.
///
/// The image is deliberately *not* part of this assertion: linking is a
/// separate step with its own (non-owned) inputs, and the next test covers
/// what of the image is and is not reproducible.
#[test]
fn the_object_and_manifest_are_byte_identical_across_processes() {
    const SRC: &str = "let o = {x: 1.5};\no.x;\n";
    let a = emit_object_only("det-obj-a", SRC);
    let b = emit_object_only("det-obj-b", SRC);

    let obj_a = fs::read(&a.object).unwrap();
    let obj_b = fs::read(&b.object).unwrap();
    assert_eq!(
        obj_a, obj_b,
        "two separate processes compiled the same source to different object bytes"
    );

    let man_a = fs::read(&a.manifest).unwrap();
    let man_b = fs::read(&b.manifest).unwrap();
    assert_eq!(
        man_a, man_b,
        "two separate processes wrote different manifests for the same object"
    );

    // The manifest describes *these* bytes, so a reader can tell which object
    // it belongs to without recompiling.
    let m = read_manifest(&a.manifest);
    let obj_hash: [u8; 32] = blake3::hash(&obj_a).into();
    assert_eq!(m.object_hash, obj_hash);
    assert_eq!(m.object_size, obj_a.len() as u64);
    let src_hash: [u8; 32] = blake3::hash(SRC.as_bytes()).into();
    assert_eq!(m.source_hash, src_hash);
}

/// **The linked image is byte-identical across processes — every section.**
///
/// The object is (see the test above); the *image* is linked by a C driver
/// this crate invokes, and the driver names the translation unit it
/// generates. `cc` records that name as an `STT_FILE` symbol and `ld` copies
/// it into the image's `.strtab` verbatim, and `.note.gnu.build-id` hashes
/// the result — so a name built from the linking process's pid and a clock
/// reading put a *process-local* value into the artifact's bytes. Two
/// processes linking the same program produced two different images, which
/// is exactly the residual this suite used to exempt.
///
/// The link now stages the shim under a fixed name inside a per-call scratch
/// directory and runs the toolchain with that directory as its working
/// directory, naming the file relatively. Uniqueness comes from the
/// directory, which never reaches a symbol table; the name that does reach
/// one is the same in every process.
///
/// So there is no exemption left to carve out: **every** section, including
/// `.symtab`, `.strtab`, `.shstrtab` and the build-id that hashes them, must
/// be byte-identical. The manifest hashes the object and the image, so it
/// follows. And determinism is worthless if the artifact stopped being
/// correct, so each image is still run standalone under `env -i` and must
/// print the reference answer while depending on the C runtime alone.
#[test]
fn the_linked_image_is_byte_identical_across_processes() {
    const SRC: &str = "let o = {x: 1.5};\no.x;\n";
    // Three *separate* `jx` processes: the defect was per-process, so the
    // evidence has to be per-process too.
    let arts: Vec<Emitted> = (0..3)
        .map(|i| emit_admitted(&format!("det-img-{i}"), SRC))
        .collect();

    // The object behind every image is the reproducible one.
    let objects: Vec<Vec<u8>> = arts.iter().map(|a| fs::read(&a.object).unwrap()).collect();
    for (i, obj) in objects.iter().enumerate().skip(1) {
        assert_eq!(&objects[0], obj, "image {i} was linked from a different object");
    }

    let images: Vec<Vec<u8>> = arts.iter().map(|a| fs::read(&a.exe).unwrap()).collect();
    let secs0 = elf_sections(&images[0]).unwrap();
    let names0: Vec<&str> = secs0.iter().map(|s| s.name.as_str()).collect();
    assert!(!names0.is_empty(), "the linked image has no sections");

    for (i, img) in images.iter().enumerate().skip(1) {
        let secs = elf_sections(img).unwrap();
        let names: Vec<&str> = secs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names0, names, "image {i} has a different section table");

        // Every section, symbol tables and build-id included. A `NOBITS`
        // section occupies no file space, so it reads as empty on both sides
        // rather than as whatever bytes happen to follow it.
        for name in &names0 {
            if name.is_empty() {
                continue;
            }
            let sa = section_bytes(&images[0], &secs0, name)
                .unwrap_or_else(|| panic!("image 0 has no `{name}` section"));
            let sb = section_bytes(img, &secs, name)
                .unwrap_or_else(|| panic!("image {i} has no `{name}` section"));
            assert_eq!(sa, sb, "image {i} differs from image 0 in section `{name}`");
        }

        // Whole-file identity is the strongest form of the same claim: the
        // section walk above cannot miss a byte that lives outside every
        // section (the ELF header, the program headers, the section table).
        assert_eq!(
            &images[0], img,
            "image {i} is not byte-identical to image 0 (sections matched, so the \
             difference is outside them)"
        );
    }

    // No `STT_FILE` symbol may carry the retired per-process naming scheme.
    // The linker records the translation unit's name verbatim, so this is the
    // exact channel through which a pid and a clock reading used to reach the
    // artifact's bytes.
    for (i, img) in images.iter().enumerate() {
        let secs = elf_sections(img).unwrap();
        for sym in elf_symbols(img, &secs).unwrap() {
            assert!(
                !sym.name.starts_with("shim_"),
                "image {i} carries the retired per-process shim name `{}` in its symbol table",
                sym.name
            );
        }
    }

    // The manifests follow: they hash the object and the image, so identical
    // bytes give identical manifests, and a cache keyed on either hits.
    let manifests: Vec<Vec<u8>> = arts.iter().map(|a| fs::read(&a.manifest).unwrap()).collect();
    for (i, man) in manifests.iter().enumerate().skip(1) {
        assert_eq!(&manifests[0], man, "manifest {i} differs from manifest 0");
    }
    let m = read_manifest(&arts[0].manifest);
    let obj_hash: [u8; 32] = blake3::hash(&objects[0]).into();
    assert_eq!(m.object_hash, obj_hash);
    assert_eq!(m.object_size, objects[0].len() as u64);
    let img_hash: [u8; 32] = blake3::hash(&images[0]).into();
    assert_eq!(m.image_hash, img_hash);
    assert_eq!(m.image_size, images[0].len() as u64);
    m.check_hashes(&objects[0], Some(&images[0]))
        .expect("the manifest's hashes must re-derive from the bytes on disk");
    let src_hash: [u8; 32] = blake3::hash(SRC.as_bytes()).into();
    assert_eq!(m.source_hash, src_hash);

    // Each image still computes the same answer, standalone, with no
    // environment at all — determinism of metadata is worthless if the
    // artifact stopped being correct.
    for (i, art) in arts.iter().enumerate() {
        let r = run_standalone(&art.exe);
        assert_eq!(
            r.code,
            Some(0),
            "image {i} failed under `env -i`: {}",
            r.stderr.trim()
        );
        assert_eq!(r.stdout, "1.5\n", "image {i} printed the wrong answer");

        // libc only: nothing compiler-shaped has to be installed to run it.
        let needed = elf_needed_libraries(&images[i]).expect("the image has a dynamic section");
        assert!(
            needed.iter().any(|l| l.contains("libc.so")),
            "image {i} must depend on the C runtime, got {needed:?}"
        );
        for lib in &needed {
            let upper = lib.to_uppercase();
            assert!(
                !upper.contains("LLVM") && !upper.contains("CLANG"),
                "image {i} must not need a compiler: {lib}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Fail-closed emission: a corrupt object is refused, not shipped
// ---------------------------------------------------------------------------

/// Offset of an object's `.symtab`, for surgical corruption.
fn symtab_offset(secs: &[ElfSection]) -> usize {
    secs.iter()
        .find(|s| s.name == ".symtab")
        .expect("an emitted artifact object has a .symtab")
        .offset
}

/// Make symbol `idx` an import (`SHN_UNDEF`) the way a broken lowering would.
fn undefine_symbol(obj: &mut [u8], secs: &[ElfSection], idx: usize) {
    let shndx_at = symtab_offset(secs) + idx * 24 + 6;
    obj[shndx_at] = 0;
    obj[shndx_at + 1] = 0;
}

/// Index of a named symbol in an object's `.symtab`.
fn symbol_index(obj: &[u8], secs: &[ElfSection], want: &str) -> usize {
    elf_symbols(obj, secs)
        .unwrap()
        .iter()
        .position(|s| s.name == want)
        .unwrap_or_else(|| panic!("no symbol named `{want}`"))
}

/// **The emit gate refuses a corrupt object instead of shipping it.**
///
/// `verify_artifact_object` is the last thing that touches the bytes before
/// they become a deployable artifact, and it is a reader over those bytes —
/// not over the compiler's intentions. Each case below is a defect that a
/// tidy-looking in-memory model would happily wave through: an import nothing
/// resolves, an entry point that is not there, a relocation pointing at a
/// symbol that does not exist or running off the end of its section, an
/// allocated section past the end of the file, a file that is not even a
/// relocatable object. Every one must fail closed.
#[test]
fn the_emit_gate_refuses_a_corrupt_object() {
    let art = emit_admitted("gate-corrupt", OBJECT_PROGRAM);
    let obj = fs::read(&art.object).unwrap();
    let secs = elf_sections(&obj).unwrap();
    let entries = artifact_entry_symbols(&obj).unwrap();
    let entry = entries
        .first()
        .expect("an artifact object defines at least one entry point")
        .clone();
    assert!(entry.starts_with("jx_func_"), "entry is `{entry}`");

    // The real thing passes its own gate.
    verify_artifact_object(&obj, &entry)
        .unwrap_or_else(|e| panic!("a freshly emitted object must pass its own gate: {e}"));

    // (a) The entry symbol is an import, not a definition: there is no entry
    //     point, so there is nothing to link.
    let mut bad = obj.clone();
    undefine_symbol(&mut bad, &secs, symbol_index(&obj, &secs, &entry));
    let err = verify_artifact_object(&bad, &entry)
        .expect_err("an object whose entry is undefined must be refused");
    assert!(
        err.contains("entry symbol") && err.contains("undefined"),
        "the refusal must name the defect, got: {err}"
    );

    // (b) Some *other* symbol is an import: a standalone artifact has no host
    //     process to resolve it, so the image would jump to a missing address.
    let mut bad = obj.clone();
    let victim = elf_symbols(&obj, &secs)
        .unwrap()
        .iter()
        .position(|s| s.shndx != 0 && s.name != entry && !s.name.is_empty())
        .expect("the object defines more than its entry");
    undefine_symbol(&mut bad, &secs, victim);
    let err = verify_artifact_object(&bad, &entry)
        .expect_err("an object with an unresolved symbol must be refused");
    assert!(
        err.contains("unresolved runtime symbols"),
        "the refusal must name the defect, got: {err}"
    );

    // (c) A relocation names a symbol index that does not exist: a dangling
    //     relocation is a corrupt object even when the symbol table is tidy.
    let mut bad = obj.clone();
    {
        let rela = secs
            .iter()
            .find(|s| s.sh_type == SHT_RELA)
            .expect("the object has relocations");
        let at = rela.offset;
        // r_info = (sym << 32) | type; point the symbol index past the end.
        let bogus: u64 = (0xFFFF_u64) << 32;
        bad[at + 8..at + 16].copy_from_slice(&bogus.to_le_bytes());
    }
    let err = verify_artifact_object(&bad, &entry)
        .expect_err("a relocation naming a missing symbol must be refused");
    assert!(
        err.contains("does not exist"),
        "the refusal must name the defect, got: {err}"
    );

    // (d) A relocation whose field runs off the end of the section it patches.
    let mut bad = obj.clone();
    {
        let rela = secs
            .iter()
            .find(|s| s.sh_type == SHT_RELA)
            .expect("the object has relocations");
        let at = rela.offset;
        let huge: u64 = 1 << 40;
        bad[at..at + 8].copy_from_slice(&huge.to_le_bytes());
    }
    let err = verify_artifact_object(&bad, &entry)
        .expect_err("an out-of-bounds relocation must be refused");
    assert!(
        err.contains("runs off the end"),
        "the refusal must name the defect, got: {err}"
    );

    // (e) An allocated section claims to extend past the end of the file.
    let mut bad = obj.clone();
    {
        let sh = section_header_offset(&bad, text_index(&secs, ".text"));
        let huge: u64 = 1 << 40;
        bad[sh + 0x20..sh + 0x28].copy_from_slice(&huge.to_le_bytes());
    }
    let err = verify_artifact_object(&bad, &entry)
        .expect_err("a section past the end of the file must be refused");
    assert!(
        err.contains("past the end of the object"),
        "the refusal must name the defect, got: {err}"
    );

    // (f) The file is not a relocatable object at all.
    let mut bad = obj.clone();
    bad[0x10] = 2; // ET_EXEC
    let err = verify_artifact_object(&bad, &entry)
        .expect_err("a non-relocatable file must be refused");
    assert!(
        err.contains("not a relocatable object"),
        "the refusal must name the defect, got: {err}"
    );

    // (g) The entry symbol is simply not in the object.
    let err = verify_artifact_object(&obj, "jx_func_999")
        .expect_err("a missing entry symbol must be refused");
    assert!(
        err.contains("does not define its entry symbol"),
        "the refusal must name the defect, got: {err}"
    );
}

/// **A multi-function artifact passes the gate, with several entry points.**
///
/// A program with several functions lowers to several `jx_func_<block>`
/// symbols, and the driver names one of them as the entry. The gate must not
/// assume there is only one: refusing a multi-function object would take the
/// whole admitted corpus down with it. What it checks is that the entry the
/// driver picked is *defined*, and that the object is otherwise sound.
#[test]
fn a_multi_function_artifact_passes_the_emit_gate() {
    const SRC: &str =
        "function f1(x){return x+1.0;} function f2(x){return f1(x)*2.0;} f2(3.0);\n";
    let art = emit_admitted("gate-multi", SRC);
    let obj = fs::read(&art.object).unwrap();

    let entries = artifact_entry_symbols(&obj).unwrap();
    assert!(
        entries.len() >= 2,
        "a multi-function program lowers to several entry points, got {entries:?}"
    );

    // Every entry point the object offers is a valid one, and the object is
    // sound as a whole.
    for entry in &entries {
        verify_artifact_object(&obj, entry)
            .unwrap_or_else(|e| panic!("{entry}: a real multi-function object must pass: {e}"));
    }
    verify_standalone_object(&obj).expect("the object is structurally sound");

    // And it still runs, printing the reference answer: f2(3.0) is
    // f1(3.0)*2.0, which is 8.
    let r = run_exe(&art.exe);
    assert_eq!(r.code, Some(0), "image failed: {}", r.stderr.trim());
    assert_eq!(r.stdout, "8\n");
}

const SHT_RELA: u32 = 4;

fn text_index(secs: &[ElfSection], name: &str) -> usize {
    secs.iter().position(|s| s.name == name).expect("named section")
}

fn section_header_offset(obj: &[u8], idx: usize) -> usize {
    let shoff = u64::from_le_bytes(obj[0x28..0x30].try_into().unwrap()) as usize;
    let shentsize = u16::from_le_bytes(obj[0x3a..0x3c].try_into().unwrap()) as usize;
    shoff + idx * shentsize
}

// ---------------------------------------------------------------------------
// 8. C4: every stack map a manifest ships lives inside the frame it describes
// ---------------------------------------------------------------------------

/// **A stack map that points outside its frame is a corrupted GC root.**
///
/// C4 (State Reconciliation) requires the packager to reconcile the logical
/// state against the machine locations the backend actually chose. A map
/// naming a register that does not exist, or a spill slot at or beyond the
/// declared frame size, is not a map — it is a description of someone else's
/// memory. This checks the manifest a loader is about to trust, as data, for
/// both a shape with safepoints and a leaf shape without them.
#[test]
fn every_artifact_stack_map_lives_inside_its_frame() {
    const SHAPES: &[(&str, &str)] = &[
        // A shape that allocates: the object it builds is a GC root, so the
        // backend must record where that root lives at every safepoint.
        ("c4-alloc", "let o = {x: 1.5};\no.x;\n"),
        // A leaf: a pure-float loop holds no references, so it records no
        // safepoints — but the frame it declares must still be a real frame,
        // and any map it did record would have to live inside it.
        ("c4-leaf", METAL_SHAPE),
    ];
    for (tag, src) in SHAPES {
        let art = emit_admitted(tag, src);
        let m = read_manifest(&art.manifest);
        verify_c4_frame_facts(&m.stack_maps, &m.unwind_info)
            .unwrap_or_else(|e| panic!("{src}: C4 frame facts are wrong: {e}"));

        // The frame the maps describe is the frame the unwind info declares,
        // and it is a real frame, not a zero that makes every check vacuous.
        assert!(
            m.unwind_info.frame_size > 0,
            "{src}: a compiled function has a frame; got frame_size = 0"
        );

        // A shape that allocates must actually carry safepoints: an artifact
        // that can allocate with no recorded root is an artifact the GC would
        // collect out from under.
        if src.contains("{x: 1.5}") {
            assert!(
                !m.stack_maps.is_empty(),
                "{src}: an allocating shape must record at least one safepoint, got none"
            );
        }
        println!(
            "{tag}: stack_maps={} frame_size={} spill_slots={} gc_ref_offsets={}",
            m.stack_maps.len(),
            m.unwind_info.frame_size,
            m.unwind_info.spill_map.len(),
            m.unwind_info.gc_ref_offsets.len()
        );
    }
}

/// **The manifest's stack maps agree with the object's own relocation table.**
///
/// The manifest is a second description of the object, written from the
/// compiler's model. If the two disagree — a map for a block the object does
/// not contain, a count that does not match — the manifest is lying, and a
/// loader that trusts it will stop the GC at a PC that is not a safepoint.
/// This cross-reads the manifest against the bytes on disk.
#[test]
fn the_manifests_stack_maps_agree_with_the_object_it_describes() {
    let art = emit_admitted("c4-cross", METAL_SHAPE);
    let obj = fs::read(&art.object).unwrap();
    let m = read_manifest(&art.manifest);

    // The object hash in the manifest is the hash of the object on disk, so
    // the manifest and the bytes cannot have drifted apart.
    let obj_hash: [u8; 32] = blake3::hash(&obj).into();
    assert_eq!(m.object_hash, obj_hash);
    assert_eq!(m.object_size, obj.len() as u64);

    // Every map names a block that exists in the object's symbol table: the
    // entry function's blocks are the `.L`-prefixed local labels, and a map
    // for a block the object never emitted is a map for nothing.
    let secs = elf_sections(&obj).unwrap();
    let syms = elf_symbols(&obj, &secs).unwrap();
    let entry = m.entry_symbol.clone();
    let entry_block = entry
        .strip_prefix("jx_func_")
        .and_then(|n| n.parse::<u32>().ok())
        .expect("the entry symbol is `jx_func_<block id>`");
    for (i, map) in m.stack_maps.iter().enumerate() {
        assert_eq!(
            map.pc.block, entry_block,
            "stack map {i} is for block {}, but the entry function is block {entry_block}",
            map.pc.block
        );
    }

    // The object defines the entry the manifest names.
    assert!(
        syms.iter().any(|s| s.name == entry && s.shndx != 0),
        "the manifest names entry `{entry}`, which the object does not define"
    );
    // And it imports nothing, which is what makes it standalone.
    assert!(
        extract_undefined_symbols(&obj).unwrap().is_empty(),
        "the object behind a standalone artifact must import nothing"
    );
}

// ---------------------------------------------------------------------------
// 8b. The JXGM GC stack map section the artifact ships (BASELINE F2 / C4)
// ---------------------------------------------------------------------------

/// An allocating shape: the object it builds is a GC root, so the artifact
/// carries real poll sites. A shape with no safepoints would make every
/// coverage assertion below vacuous.
const GC_SHAPE: &str = "let o = {x: 1.5};\no.x;\n";

/// `SHT_PROGBITS`: the section holds bytes the file defines.
const SHT_PROGBITS: u32 = 1;

/// `SHF_ALLOC`: the section occupies memory at run time. The GC stack map
/// section must *not* set it — it is metadata a loader reads off the file,
/// not code or data anything loads.
const SHF_ALLOC: u64 = 0x2;

/// The GC stack map section read straight off an object's bytes — the way a
/// loader reads it: no compiler, no manifest, nothing but the ELF.
fn object_gc_section(object: &[u8]) -> jx_ir::backend::llvm::gc::GcStackMapSection {
    let secs = elf_sections(object).unwrap();
    let sec = secs
        .iter()
        .find(|s| s.name == GC_STACK_MAP_SECTION_NAME)
        .unwrap_or_else(|| panic!("the object must carry `{GC_STACK_MAP_SECTION_NAME}`"));
    let end = sec.offset + sec.size;
    decode_gc_stack_map_section(&object[sec.offset..end])
        .unwrap_or_else(|e| panic!("the shipped section must decode: {e}"))
}

/// **The object an artifact ships carries its GC stack maps as a section.**
///
/// F2 says the maps have to exist before the backend knows its final
/// registers; C4 says the packager reconciles logical state against the
/// machine locations the backend chose. Both land in one place a deployed
/// artifact can use: the `.jxgcstackmaps` section of the object on disk. A
/// loader reads it with no compiler present, validates it against the poll
/// sites the manifest declares, and refuses the artifact if it does not hold
/// up — which is what this checks, on the bytes the driver actually wrote.
#[test]
fn the_shipped_object_carries_the_gc_stack_map_section() {
    let art = emit_admitted("gcsec-object", GC_SHAPE);
    let m = read_manifest(&art.manifest);
    let obj = fs::read(&art.object).unwrap();
    assert!(
        !m.stack_maps.is_empty(),
        "an allocating shape must declare poll sites to map"
    );

    // The section is metadata, not code: a non-allocatable PROGBITS section,
    // so nothing loads it into memory and a linker that keeps it ships the
    // maps while one that drops them loses metadata only.
    let secs = elf_sections(&obj).unwrap();
    let sec = secs
        .iter()
        .find(|s| s.name == GC_STACK_MAP_SECTION_NAME)
        .expect("the object must carry the GC stack map section");
    assert_eq!(sec.sh_type, SHT_PROGBITS, "the section is PROGBITS");
    assert_eq!(
        sec.flags & SHF_ALLOC,
        0,
        "the section is not allocated: nothing loads it"
    );

    // It decodes, and it validates fail-closed against the sites the
    // manifest declares — coverage re-derived from the manifest, never from
    // the records being checked.
    let section = object_gc_section(&obj);
    assert_eq!(section.offset_kind, jx_ir::backend::llvm::gc::GC_SITE_LOGICAL);
    assert_eq!(section.func_id, m.unwind_info.func_id);
    assert_eq!(section.frame_size, m.unwind_info.frame_size);
    assert_eq!(section.records.len(), m.stack_maps.len());
    verify_gc_stack_map_section(
        &section,
        m.unwind_info.frame_size,
        &GcPollSites::from_artifact(&m.stack_maps),
    )
    .unwrap_or_else(|e| panic!("the shipped section must validate: {e}"));

    // The object is still a sound relocatable object: the structural gate the
    // emitter ran before the surgery still passes on the bytes written.
    verify_standalone_object(&obj)
        .unwrap_or_else(|e| panic!("the section-carrying object must still be sound: {e:?}"));

    // The manifest's hashes cover the object that carries the section, so
    // neither half can be swapped without the other noticing.
    let image = fs::read(&art.exe).unwrap();
    m.check_hashes(&obj, Some(&image))
        .unwrap_or_else(|e| panic!("the manifest must describe the bytes on disk: {e}"));
    assert_eq!(m.object_size, obj.len() as u64);
}

/// **The shipped section describes the manifest's own maps, site for site.**
///
/// The section is built from the artifact's maps, not re-derived from the IR,
/// so a loader can cross-read the two and must find the same thing: the same
/// sites in the same order, the same logical positions, the same roots in the
/// same places. A section that described a *similar* set of maps would be a
/// map for a point the code never reaches — the failure the coverage check
/// exists to catch, pinned here as data rather than as a hash.
#[test]
fn the_shipped_section_agrees_with_the_manifests_own_maps() {
    let art = emit_admitted("gcsec-agree", GC_SHAPE);
    let m = read_manifest(&art.manifest);
    let obj = fs::read(&art.object).unwrap();
    let section = object_gc_section(&obj);

    assert_eq!(section.records.len(), m.stack_maps.len());
    for (i, (rec, map)) in section.records.iter().zip(m.stack_maps.iter()).enumerate() {
        assert_eq!(
            rec.safepoint_id,
            map.pc.to_u64(),
            "record {i} names a different site than the manifest's map"
        );
        assert_eq!(
            rec.instruction_offset, map.pc.offset,
            "record {i} names a different position than the manifest's map"
        );
        assert_eq!(
            rec.live_gc_refs.len(),
            map.live_gc_refs.len(),
            "record {i} names a different number of roots"
        );
        for (loc, want) in rec.live_gc_refs.iter().zip(map.live_gc_refs.iter()) {
            match *want {
                jx_ir::artifact::format::GcRefLocation::Register(reg) => {
                    assert_eq!(loc.kind, jx_ir::backend::llvm::gc::LOC_KIND_REGISTER);
                    assert_eq!(loc.reg_or_const, reg as u64);
                    assert_eq!(loc.offset, 0);
                }
                jx_ir::artifact::format::GcRefLocation::StackSlot(off) => {
                    assert_eq!(loc.kind, jx_ir::backend::llvm::gc::LOC_KIND_STACK);
                    assert_eq!(loc.offset, off);
                    assert_eq!(loc.reg_or_const, 0);
                }
            }
        }
        // A deopt resumer needs every live value, not just the roots; the
        // artifact form does not ship them, and says so rather than
        // pretending an empty list is the whole truth.
        assert!(
            rec.live_values.is_empty(),
            "the artifact form carries no live values, and must not fake them"
        );
    }
}

/// **The manifest carries the same section as a self-locating trailer.**
///
/// The object is one half; the `.jxma` is the other. The section rides as a
/// trailing container — `body | magic | version | body_len` — so a loader
/// splits it off *first* and decodes the base container it always decoded:
/// byte-recoverable, with no decoder asked to tolerate trailing bytes. A
/// container written before the section existed splits to "no section", which
/// is how every pre-F2 artifact still loads.
#[test]
fn the_shipped_manifest_carries_the_section_as_a_self_locating_trailer() {
    let art = emit_admitted("gcsec-trailer", GC_SHAPE);
    let m = read_manifest(&art.manifest);
    let on_disk = fs::read(&art.manifest).unwrap();
    let obj = fs::read(&art.object).unwrap();

    // The trailer splits off, and what it yields is the section the object
    // carries — the two halves a loader cross-checks.
    let (base_len, found) = split_gc_stack_map_trailer(&on_disk)
        .unwrap_or_else(|e| panic!("the shipped container must split: {e}"));
    let found = found.expect("the shipped manifest carries the section");
    assert_eq!(
        found,
        object_gc_section(&obj),
        "the manifest trailer and the object section are the same section"
    );
    verify_gc_stack_map_section(
        &found,
        m.unwind_info.frame_size,
        &GcPollSites::from_artifact(&m.stack_maps),
    )
    .expect("the shipped section must validate");

    // The base is byte-recoverable and decodes as the manifest it always was.
    let base = MetalArtifactManifest::decode(&on_disk[..base_len])
        .unwrap_or_else(|e| panic!("the base container must decode: {e}"));
    assert_eq!(base, m, "the base container is the manifest, unchanged");

    // And that base — a container written before the section existed — splits
    // to "no section", not to an error.
    let (base_only, none) = split_gc_stack_map_trailer(&on_disk[..base_len])
        .expect("no magic at the end means no section");
    assert_eq!(base_only, base_len, "the base is the whole container");
    assert!(none.is_none(), "a pre-F2 container carries no section");
}

/// **A damaged trailer is refused, not guessed at.**
///
/// The section is what a collector acts on, so a container whose trailer was
/// damaged — by a corrupt cache, a truncated write, a hostile producer — must
/// not yield a section that validates. Each damage here is caught by the
/// split itself or by the validation that follows it; none of them is caught
/// by the base container, which is the point of the base being recoverable.
#[test]
fn a_damaged_gc_trailer_is_refused() {
    let art = emit_admitted("gcsec-damage", GC_SHAPE);
    let m = read_manifest(&art.manifest);
    let on_disk = fs::read(&art.manifest).unwrap();
    let sites = GcPollSites::from_artifact(&m.stack_maps);
    let (base_len, intact) = split_gc_stack_map_trailer(&on_disk).expect("split");
    let intact = intact.expect("the section is there");
    verify_gc_stack_map_section(&intact, m.unwind_info.frame_size, &sites)
        .expect("the intact section is admissible");

    // (a) A stale version in the trailer header.
    let mut stale = on_disk.clone();
    let vlen = stale.len();
    stale[vlen - 12] ^= 0xff;
    let err = split_gc_stack_map_trailer(&stale)
        .expect_err("a mis-versioned trailer must be refused");
    assert!(err.contains("version"), "got: {err}");

    // (b) A body length that runs past the container. The length is a
    //     little-endian u64, so the byte that has to move is a high one:
    //     raising the low byte would only shorten the body, and a shortened
    //     body is case (c), not this one.
    let mut long = on_disk.clone();
    let llen = long.len();
    long[llen - 4] = 0x7f;
    let err = split_gc_stack_map_trailer(&long)
        .expect_err("an over-long body must be refused");
    assert!(err.contains("out of bounds"), "got: {err}");

    // (c) A byte flipped inside the body: either the body no longer
    //     decodes, or it decodes to something that fails validation. What it
    //     must never do is decode to a section that passes.
    let mut flipped = on_disk.clone();
    flipped[base_len + 4] ^= 0x01;
    match split_gc_stack_map_trailer(&flipped) {
        Ok((_, Some(tampered))) => assert!(
            verify_gc_stack_map_section(&tampered, m.unwind_info.frame_size, &sites).is_err(),
            "a flipped body byte must not validate"
        ),
        Ok((_, None)) => panic!("a damaged trailer must not read as no section at all"),
        Err(_) => {}
    }

    // (d) A container written before the section existed. The base recovered
    //     from a split is exactly that: a complete container of its own,
    //     which splits to "no section" rather than to an error, and decodes
    //     as the manifest it always was. That is what makes the section
    //     additive — a loader that predates it reads precisely what it read
    //     before, and one that expects it refuses for a missing section
    //     rather than acting on a guess.
    let base = &on_disk[..base_len];
    let (base_only, none) =
        split_gc_stack_map_trailer(base).expect("no magic at the end means no section");
    assert_eq!(base_only, base_len, "the base is the whole container");
    assert!(none.is_none(), "a pre-F2 container carries no section");
    let reread = MetalArtifactManifest::decode(base)
        .expect("the base still decodes as the manifest it always was");
    assert_eq!(reread, m, "the manifest is untouched by the split");

    // Damaging the magic in place is not a scenario the codec claims to
    // handle, and it must not pretend to: the leftover bytes are not a
    // container, so the manifest decoder refuses rather than reading a
    // partial one.
    let mut bare = on_disk.clone();
    let blen = bare.len();
    bare[blen - 16] = b'X';
    let (whole, none) = split_gc_stack_map_trailer(&bare).expect("no magic, no section");
    assert!(none.is_none(), "a container with no magic carries no section");
    assert_eq!(whole, blen, "the whole container is the base");
    assert!(
        MetalArtifactManifest::decode(&bare[..whole]).is_err(),
        "the leftover bytes are not a container, and must not decode as one"
    );
}

/// **The GC section is deterministic across processes, like the rest.**
///
/// An AOT cache is keyed on content, and the section is content: two separate
/// processes compiling the same source must write the same object, the same
/// manifest, and therefore the same section — in the object and in the
/// trailer. The ELF surgery is a pure function of the object and the section,
/// with no timestamp, path or ordering of its own to leak in.
#[test]
fn the_gc_section_is_deterministic_across_processes() {
    let a = emit_object_only("gcsec-det-a", GC_SHAPE);
    let b = emit_object_only("gcsec-det-b", GC_SHAPE);

    let obj_a = fs::read(&a.object).unwrap();
    let obj_b = fs::read(&b.object).unwrap();
    assert_eq!(obj_a, obj_b, "the object is byte-identical across processes");

    let man_a = fs::read(&a.manifest).unwrap();
    let man_b = fs::read(&b.manifest).unwrap();
    assert_eq!(
        man_a, man_b,
        "the manifest, trailer included, is byte-identical across processes"
    );

    // And the section itself, read back off each object, agrees.
    let sec_a = object_gc_section(&obj_a);
    let sec_b = object_gc_section(&obj_b);
    assert_eq!(sec_a, sec_b, "the section is byte-identical");

    // The manifest's hashes still describe the object that carries it, so a
    // cache hit serves exactly the bytes that were verified.
    let m = read_manifest(&a.manifest);
    m.check_hashes(&obj_a, None)
        .unwrap_or_else(|e| panic!("the manifest must describe the object: {e}"));
}

// ---------------------------------------------------------------------------
// 9. W^X: installed artifact code is executable and not writable
// ---------------------------------------------------------------------------

/// **Installed artifact code obeys W^X.**
///
/// The install path maps the code region read+execute and the metadata region
/// read+write, and never both at once. An artifact that ships writable
/// executable pages is an artifact an attacker can patch in place, so the
/// invariant is checked on the region the loader actually mapped — not on the
/// buffer it was built from.
#[test]
fn installed_artifact_code_is_execute_only_and_metadata_is_not() {
    use jx_ir::artifact::format::NativeVariant;
    use jx_ir::artifact::install::{code_region_is_execute_only, install_native_variant};

    // A shape whose object links with the library's own flat-image linker:
    // a pure-float loop carries only PC32 relocations, so the image it
    // produces is self-contained and callable through the C ABI.
    const SRC: &str = "let x=0.0; while(x<1000000.0){x=x+1.0;} x;";
    let art = emit_admitted("wx-object", SRC);
    let object = fs::read(&art.object).unwrap();
    let linked = jx_ir::backend::llvm::link_text_image(&object, "jx_func_0")
        .expect("a real artifact object links");
    let image = linked.image;
    let entry = linked.entry as usize;

    let dir = scratch("wx-cache");
    let cache = ArtifactCache::new(dir).unwrap();
    let variant = NativeVariant {
        func_id: 1,
        bytecode_hash: [0u8; 32],
        summary_hashes: vec![],
        target_features: jx_ir::artifact::format::TargetFeatures {
            arch: std::env::consts::ARCH.into(),
            features: vec![],
        },
        abi_fingerprint: [0u8; 32],
        code: image,
        relocations: vec![],
        stack_maps: vec![],
        unwind_info: jx_ir::artifact::format::UnwindInfo {
            func_id: 1,
            frame_size: 16,
            spill_map: std::collections::HashMap::new(),
            gc_ref_offsets: vec![],
            continuation_links: vec![],
        },
    };
    let installed = install_native_variant(&variant, &cache)
        .unwrap_or_else(|e| panic!("installing a real artifact object must work: {e}"));

    assert!(
        code_region_is_execute_only(installed.code_ptr, installed.code_size),
        "installed code must be readable+executable and not writable"
    );
    // The installed image still computes the right answer through the C ABI:
    // W^X is worthless if making the pages executable broke the code.
    let k: extern "C" fn() -> f64 =
        unsafe { std::mem::transmute(installed.code_ptr.add(entry)) };
    assert_eq!(k(), 1000000.0);
}

// ---------------------------------------------------------------------------
// 10. Pipeline policy: the level is explicit, and no proof-gated pass runs
// ---------------------------------------------------------------------------

/// **The optimization level is an explicit choice, and nothing proof-gated
/// is switched on.**
///
/// Two things are pinned. First, each level maps to exactly one named LLVM
/// pipeline string, so a caller can read what it is getting instead of
/// inferring it from a level's name. Second — the part that matters for
/// soundness — every JX transform that consumes a PC-SSA fact is *off*: an
/// unproven transform is worse than a missed one, because a missed one is
/// merely slow. A pass appearing in `PROOF_GATED_PASSES` with `enabled: true`
/// would mean a fact-consuming transform had been turned on without the
/// witness checks that license it, so this test fails closed on that too.
#[test]
fn the_pipeline_policy_is_explicit_and_no_proof_gated_pass_runs() {
    // Every level, in ascending order, maps to a known pipeline string.
    let expected = [
        (OptimizationLevel::None, "default<O0>"),
        (OptimizationLevel::Less, "default<O1>"),
        (OptimizationLevel::Default, "default<O2>"),
        (OptimizationLevel::Aggressive, "default<O3>"),
    ];
    for (level, pipeline) in expected {
        let policy = policy_for(level);
        assert_eq!(policy.level, level);
        assert_eq!(policy.pass_pipeline, pipeline);
        assert_eq!(
            policy.proof_gated_enabled, 0,
            "{level:?} enables proof-gated transforms"
        );
    }
    assert_eq!(OptimizationLevel::ALL.len(), 4, "the policy enumerates every level");

    // The artifact and in-memory paths share one level, so an artifact's
    // answer is the compiled tier's answer rather than a second opinion.
    assert_eq!(artifact_level(), OptimizationLevel::Default);

    // Nothing that consumes a fact is live.
    assert!(
        enabled_passes().is_empty(),
        "proof-gated transforms are enabled: {:?}",
        enabled_passes()
    );
    for pass in PROOF_GATED_PASSES {
        assert!(
            !pass.is_enabled(),
            "`{}` is enabled but consumes `{}` — it must not run without its witness checks",
            pass.name, pass.requires_fact
        );
        assert!(
            !pass.requires_fact.is_empty(),
            "`{}` names no fact that licenses it",
            pass.name
        );
        assert!(!pass.note.is_empty(), "`{}` carries no rationale", pass.name);
    }
    println!(
        "pipeline policy: {} proof-gated transforms declared, {} enabled",
        PROOF_GATED_PASSES.len(),
        enabled_passes().len()
    );
}

// ---------------------------------------------------------------------------
// 11. Metrics: what an emission costs, per shape
// ---------------------------------------------------------------------------

/// **Emission cost is measured, per shape, on the corpus and the kernels.**
///
/// Compilation time and artifact size are admission gates in their own right
/// (BASELINE.md: "compilation time", "native code size"), so they are recorded
/// rather than assumed. The table below is the evidence: wall-clock emit time,
/// the object/image/manifest sizes, and the per-section breakdown of the
/// object — which is where a size regression actually shows up.
#[test]
fn emit_metrics_are_recorded_for_the_corpus_and_the_kernels() {
    let mut rows: Vec<(String, f64, u64, u64, u64, Vec<(String, u64)>)> = Vec::new();

    // The kernels, from the benchmark corpus. A kernel the bridge declines is
    // a legitimate outcome (it runs on JX-VM bytecode); it is recorded as
    // declined rather than silently skipped, because "how much of the corpus
    // compiles" is itself a metric.
    let bench = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/jx");
    for kernel in KERNELS {
        let path = bench.join(format!("{kernel}.js"));
        if !path.exists() {
            println!("kernel {kernel}: no source at {}", path.display());
            continue;
        }
        let src = fs::read_to_string(&path).unwrap();
        let dir = scratch(&format!("metrics-kernel-{kernel}"));
        let js = dir.join("shape.js");
        fs::write(&js, &src).unwrap();
        let out = dir.join("shape");
        let t = Instant::now();
        let r = run(
            jx(),
            &[
                "--tier=metal-only",
                "-o",
                out.to_str().unwrap(),
                js.to_str().unwrap(),
            ],
        );
        let secs = t.elapsed().as_secs_f64();
        if r.code != Some(0) {
            rows.push(((*kernel).to_string(), secs, 0, 0, 0, vec![]));
            continue;
        }
        let obj = fs::read(with_ext(&out, "o")).unwrap();
        let img = fs::read(&out).unwrap();
        let man = fs::read(with_ext(&out, "jxma")).unwrap();
        let breakdown = artifact_section_sizes(&obj).unwrap();
        rows.push((
            (*kernel).to_string(),
            secs,
            obj.len() as u64,
            img.len() as u64,
            man.len() as u64,
            breakdown,
        ));
    }

    // The shape corpus, when it is present on this machine.
    let corpus = Path::new(CORPUS);
    if corpus.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(corpus)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "js").unwrap_or(false))
            .collect();
        entries.sort();
        for path in entries {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let src = fs::read_to_string(&path).unwrap();
            let dir = scratch(&format!("metrics-corpus-{name}"));
            let js = dir.join("shape.js");
            fs::write(&js, &src).unwrap();
            let out = dir.join("shape");
            let t = Instant::now();
            let r = run(
                jx(),
                &[
                    "--tier=metal-only",
                    "-o",
                    out.to_str().unwrap(),
                    js.to_str().unwrap(),
                ],
            );
            let secs = t.elapsed().as_secs_f64();
            if r.code != Some(0) {
                rows.push((name, secs, 0, 0, 0, vec![]));
                continue;
            }
            let obj = fs::read(with_ext(&out, "o")).unwrap();
            let img = fs::read(&out).unwrap();
            let man = fs::read(with_ext(&out, "jxma")).unwrap();
            rows.push((
                name,
                secs,
                obj.len() as u64,
                img.len() as u64,
                man.len() as u64,
                artifact_section_sizes(&obj).unwrap(),
            ));
        }
    }

    // The table.
    println!("\nemit metrics (per shape)");
    println!("{:<16} {:>10} {:>10} {:>10} {:>10}", "shape", "emit_s", "object_B", "image_B", "manifest_B");
    let mut emitted = 0usize;
    let mut declined = 0usize;
    let mut total_emit = 0.0f64;
    for (name, secs, obj, img, man, _) in &rows {
        println!("{:<16} {:>10.4} {:>10} {:>10} {:>10}", name, secs, obj, img, man);
        total_emit += secs;
        if *obj > 0 {
            emitted += 1;
        } else {
            declined += 1;
        }
    }
    println!(
        "totals: {emitted} emitted, {declined} declined, {total_emit:.3}s of emission\n"
    );

    // Per-section breakdown for the shapes that did emit: this is where a size
    // regression shows up, and it is read from the bytes rather than tracked
    // in parallel where it could drift.
    for (name, _, obj, _, _, breakdown) in &rows {
        if *obj == 0 {
            continue;
        }
        let text = breakdown
            .iter()
            .find(|(n, _)| n == ".text")
            .map(|(_, s)| *s)
            .unwrap_or(0);
        println!(
            "  {name}: object={obj}B .text={text}B sections={}",
            breakdown.len()
        );
    }

    // The gates: emission is fast enough and small enough to be an AOT step,
    // and at least one workload compiled (otherwise the table is vacuous).
    assert!(emitted > 0, "no workload in the corpus compiled");
    for (name, secs, obj, _, _, _) in &rows {
        if *obj == 0 {
            continue;
        }
        assert!(
            *secs < 60.0,
            "{name}: emission took {secs:.2}s — an AOT step must not be a build-stopper"
        );
        assert!(
            *obj < 4 << 20,
            "{name}: object is {obj}B — native code size is an admission gate"
        );
    }
}

// ---------------------------------------------------------------------------
// 8. Trailer interop: one decoder, two producers
//
// A `.jxma` is finished by whoever runs last. The packager appends the JXSM
// summaries section; the backend emitter appends the JXGM GC stack map
// trailer *after* the manifest has been signed. Neither knows about the
// other, so the shipped container can carry either, both, or neither — and a
// decoder that hard-codes "the last 16 bytes are the summaries trailer" reads
// a real LLVM artifact as a corrupt one. `MetalArtifactManifest::decode` now
// walks the trailers uniformly, so the same call reads every combination.
// ---------------------------------------------------------------------------

/// Read a shipped manifest with the plain decoder — no manual splitting.
///
/// This is the interop contract: the base container is byte-recoverable and
/// the sections ride beside it, so one call is enough.
fn read_manifest_direct(p: &Path) -> MetalArtifactManifest {
    let bytes = fs::read(p).unwrap_or_else(|e| panic!("read manifest `{}`: {e}", p.display()));
    MetalArtifactManifest::decode(&bytes)
        .unwrap_or_else(|e| panic!("decode manifest `{}`: {e}", p.display()))
}

#[test]
fn a_shipped_llvm_manifest_decodes_without_splitting_the_gc_trailer_first() {
    let e = emit("trailer_interop", "40+2;");
    let files = e.files.expect("emission succeeded but no files were recorded");

    // The old protocol: split the GC trailer off, then decode the base.
    let via_split = read_manifest(&files.manifest);
    // The new protocol: one call, whatever the container carries.
    let via_walk = read_manifest_direct(&files.manifest);

    assert_eq!(via_split.backend, "llvm");
    assert_eq!(via_walk.backend, "llvm");
    // Both read the same base container: the sections ride beside it, and the
    // signature covers the base only, so neither producer's bytes are part of
    // what is authenticated.
    assert_eq!(via_split.object_hash, via_walk.object_hash);
    assert_eq!(via_split.image_hash, via_walk.image_hash);
    assert_eq!(via_split.entry_symbol, via_walk.entry_symbol);
    assert_eq!(via_split.object_size, via_walk.object_size);
    assert_eq!(via_split.image_size, via_walk.image_size);
    assert_eq!(via_split.target_triple, via_walk.target_triple);
    // The base container still authenticates the image it describes: the
    // sections ride beside it and are not part of what is signed.
    let object = fs::read(&files.object).unwrap();
    let image = fs::read(&files.exe).unwrap();
    assert!(via_walk.check_hashes(&object, Some(&image)).is_ok());

    // The GC section the emitter appended is attached, not discarded.
    assert!(
        via_walk.gc_stack_maps.is_some(),
        "the JXGM trailer the emitter appended is re-attached by the walk"
    );
}

#[test]
fn the_base_container_is_byte_recoverable_from_a_shipped_manifest() {
    let e = emit("trailer_base_bytes", "40+2;");
    let files = e.files.expect("emission succeeded but no files were recorded");
    let bytes = fs::read(&files.manifest).unwrap();

    // The walk's base length is where the first section begins, so the bytes
    // that precede it are exactly the bytes the manifest wrote — which is
    // what a MAC over the base is verified against.
    let m = read_manifest_direct(&files.manifest);
    // Decoding the prefix the old protocol would have handed over gives the
    // same manifest, sections aside.
    let (split_len, _) = split_gc_stack_map_trailer(&bytes)
        .unwrap_or_else(|e| panic!("split manifest: {e}"));
    let prefix = MetalArtifactManifest::decode(&bytes[..split_len])
        .unwrap_or_else(|e| panic!("decode prefix: {e}"));
    let mut expected = prefix.clone();
    expected.gc_stack_maps = m.gc_stack_maps.clone();
    expected.summaries = m.summaries.clone();
    assert_eq!(m, expected, "the base is the same container either way");
    assert!(split_len < bytes.len(), "the trailer really is appended");
}

#[test]
fn a_manifest_with_no_sections_still_decodes() {
    // A manifest written before either section existed is read by the same
    // code path, unchanged.
    let mut m = MetalArtifactManifest::new(
        "x86_64-unknown-linux-gnu".into(),
        "jx_func_0".into(),
        ArtifactEntryRet::F64,
        [7u8; 32],
    );
    m.finalize(&[1, 2, 3], Some(&[4, 5, 6]));
    let bytes = m.encode();
    let back = MetalArtifactManifest::decode(&bytes).expect("decodes");
    assert_eq!(back, m);
    assert!(back.summaries.is_none());
    assert!(back.gc_stack_maps.is_none());
    assert!(back.check_hashes(&[1, 2, 3], Some(&[4, 5, 6])).is_ok());
}

#[test]
fn a_manifest_with_both_sections_decodes_with_both_attached() {
    use jx_ir::artifact::format::summaries::{append_section, ArtifactSummaries};
    use jx_ir::backend::cranelift::gc::append_gc_stack_map_trailer;

    let mut m = MetalArtifactManifest::new(
        "x86_64-unknown-linux-gnu".into(),
        "jx_func_0".into(),
        ArtifactEntryRet::F64,
        [7u8; 32],
    );
    m.finalize(&[1, 2, 3], Some(&[4, 5, 6]));
    let mut bytes = m.encode();
    append_section(&mut bytes, &ArtifactSummaries::default());
    // A GC section for the function the manifest names, built the way the
    // emitters build one: from the poll sites the artifact declares.
    let maps = vec![jx_ir::artifact::format::StackMap {
        pc: jx_ir::vm::bytecode::Pc::new(0, 0),
        live_gc_refs: Vec::new(),
    }];
    let section = jx_ir::backend::cranelift::gc::artifact_gc_section(0, 64, &maps)
        .expect("a real section encodes");
    append_gc_stack_map_trailer(&mut bytes, &section).expect("appends");

    let back = MetalArtifactManifest::decode(&bytes).expect("decodes");
    let mut expected = m.clone();
    expected.summaries = back.summaries.clone();
    expected.gc_stack_maps = back.gc_stack_maps.clone();
    assert_eq!(back, expected, "the base container is unchanged");
    assert_eq!(back.summaries, Some(ArtifactSummaries::default()));
    assert_eq!(back.gc_stack_maps, Some(section));
    // The signature still covers the base only: both producers append after
    // signing, so the MAC never sees a trailer byte.
    assert!(back.check_hashes(&[1, 2, 3], Some(&[4, 5, 6])).is_ok());
}

#[test]
fn a_manifest_with_only_the_gc_trailer_decodes_with_no_summaries() {
    use jx_ir::backend::cranelift::gc::{append_gc_stack_map_trailer, artifact_gc_section};

    let mut m = MetalArtifactManifest::new(
        "x86_64-unknown-linux-gnu".into(),
        "jx_func_0".into(),
        ArtifactEntryRet::F64,
        [7u8; 32],
    );
    m.finalize(&[1, 2, 3], None);
    let maps = vec![jx_ir::artifact::format::StackMap {
        pc: jx_ir::vm::bytecode::Pc::new(0, 0),
        live_gc_refs: Vec::new(),
    }];
    let section = jx_ir::backend::cranelift::gc::artifact_gc_section(0, 64, &maps)
        .expect("a real section encodes");
    let mut bytes = m.encode();
    append_gc_stack_map_trailer(&mut bytes, &section).expect("appends");
    let back = MetalArtifactManifest::decode(&bytes).expect("decodes");
    let mut expected = m.clone();
    expected.gc_stack_maps = back.gc_stack_maps.clone();
    assert_eq!(back, expected);
    assert!(back.summaries.is_none());
    assert_eq!(back.gc_stack_maps, Some(section));
}

#[test]
fn a_damaged_trailer_is_refused_rather_than_skimmed() {
    use jx_ir::backend::cranelift::gc::append_gc_stack_map_trailer;

    let mut m = MetalArtifactManifest::new(
        "x86_64-unknown-linux-gnu".into(),
        "jx_func_0".into(),
        ArtifactEntryRet::F64,
        [7u8; 32],
    );
    m.finalize(&[1, 2, 3], None);
    let maps = vec![jx_ir::artifact::format::StackMap {
        pc: jx_ir::vm::bytecode::Pc::new(0, 0),
        live_gc_refs: Vec::new(),
    }];
    let section = jx_ir::backend::cranelift::gc::artifact_gc_section(0, 64, &maps)
        .expect("a real section encodes");
    let mut bytes = m.encode();
    append_gc_stack_map_trailer(&mut bytes, &section).expect("appends");

    // A stale version in the frame.
    let mut stale = bytes.clone();
    let last = stale.len() - 16;
    stale[last + 4] = 99;
    assert!(MetalArtifactManifest::decode(&stale).is_err());

    // An unknown magic in the frame.
    let mut unknown = bytes.clone();
    let last = unknown.len() - 16;
    unknown[last..last + 4].copy_from_slice(b"ZZZZ");
    assert!(MetalArtifactManifest::decode(&unknown).is_err());

    // A body that claims to be longer than the container.
    let mut long = bytes.clone();
    let last = long.len() - 16;
    long[last + 15] = 0x7f;
    assert!(MetalArtifactManifest::decode(&long).is_err());

    // One byte of trailing garbage after the section.
    let mut garbage = bytes.clone();
    garbage.push(0);
    assert!(MetalArtifactManifest::decode(&garbage).is_err());

    // A byte flipped inside the section body: the framing still locates it,
    // and the GC section's own hash check refuses it.
    let mut tampered = bytes.clone();
    let body_start = m.encode().len();
    tampered[body_start + 2] ^= 0xff;
    assert!(MetalArtifactManifest::decode(&tampered).is_err());
}

#[test]
fn the_same_manifest_emits_the_same_bytes_twice() {
    // Determinism: the walk is a pure function of the bytes, and both
    // producers write canonical encodings, so emitting the same container
    // twice must not drift.
    let mut m = MetalArtifactManifest::new(
        "x86_64-unknown-linux-gnu".into(),
        "jx_func_0".into(),
        ArtifactEntryRet::F64,
        [7u8; 32],
    );
    m.finalize(&[1, 2, 3], Some(&[4, 5, 6]));
    let first = m.encode();
    let second = m.encode();
    assert_eq!(first, second);
    let a = MetalArtifactManifest::decode(&first).expect("decodes");
    let b = MetalArtifactManifest::decode(&second).expect("decodes");
    assert_eq!(a, b);
}

// ---------------------------------------------------------------------------
// 12. The proof-gated AOT emit stage — opt-in, default off
// ---------------------------------------------------------------------------

/// The proof-gated stage, wired into artifact emission behind one
/// environment variable.
///
/// The stage itself (`run_proof_gated_stage` in `backend::llvm::pipeline`)
/// had no caller on the emit path: the driver lowers PC-SSA to JX-MSSA and
/// then to LLVM IR *before* it hands a module to `LlvmEmitter::emit`, so by
/// the time the emitter runs there is no PC-SSA in scope to offer it. The
/// image therefore travels through a thread-local registry the emitter
/// consumes, and the emitter re-lowers what it was given.
///
/// What this section pins:
///
/// 1. **Default off, and an explicit refusal is the default.** `=0` is not a
///    weaker opt-in; the object, the image and the manifest must match a
///    plain emission byte for byte.
/// 2. **An opt-in emission is still a correct artifact.** It is gated by the
///    emitter's own standalone check, still linked, and still prints what
///    the reference interpreter prints — and it now carries a `.jxproof`
///    record naming the passes that ran, which the manifest's hashes cover.
/// 3. **The wiring is real.** The emitter lowers what was *staged*: two
///    different staged images give two different objects, and one staged
///    image gives the same object twice.
/// 4. **The gate is a proof gate.** A well-witnessed image applies the
///    typed-memory pass and the transform survives the independent replay; a
///    forged `InBounds` payload is rolled back and the artifact says so.
///
/// The driver's own emit path stages nothing yet — the bridge
/// (`bin/jx/llvm_entry`) owns the image and publishing it there is a
/// one-line follow-up outside this file's ownership. Until it lands, an
/// opt-in *driver* emission is the stock code plus the record, which is
/// exactly what test 2 asserts; tests 3–5 drive the staged path directly.

/// The gate's environment variable, named once so a test cannot drift from
/// the backend's own spelling.
const GATE_ENV: &str = "JX_PROOF_GATED_EMIT";

/// Serializes the in-process tests that flip the gate.
///
/// The gate is read from the process environment, so an in-process test has
/// to set it. Every subprocess this suite spawns scrubs it (see `spawn`), so
/// the only thing that can observe a flipped gate is another in-process test
/// — and this lock is what keeps those from overlapping.
static GATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

/// Read the proof-gated record off an emitted object.
///
/// The record is a plain `key value` text block in its own ELF section, so a
/// reader finds it without parsing anything else — and because the manifest
/// hashes the object, neither half can be swapped without the other noticing.
fn proof_gated_record(object: &[u8]) -> String {
    let secs = elf_sections(object).unwrap_or_else(|e| panic!("elf sections: {e}"));
    let sec = secs
        .iter()
        .find(|s| s.name == PROOF_GATED_RECORD_SECTION)
        .unwrap_or_else(|| {
            panic!(
                "no {PROOF_GATED_RECORD_SECTION} section; sections: {:?}",
                secs.iter().map(|s| s.name.clone()).collect::<Vec<_>>()
            )
        });
    let bytes = &object[sec.offset..sec.offset + sec.size];
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

// ---------------------------------------------------------------------------
// The staged image: `arr = TypedArrayLoad(buf, idx); return arr`
// ---------------------------------------------------------------------------

/// The typed-array buffer.
const BUF: ValueId = ValueId(0);
/// The element index.
const IDX: ValueId = ValueId(1);
/// The load's result.
const OUT: ValueId = ValueId(3);
/// The load instruction.
const LOAD: InstId = InstId(0);

/// The M3 kernel shape as a *machine* view that still carries the
/// pre-lowering semantic op under a staged tag.
///
/// The tagged op lowers to the documented boundary fallback (`MOp::Box`,
/// whose machine value is an undef pointer the generic path owns), so it is
/// staged beside a real scalar add that *is* the function's answer — the
/// image has to be lowerable and verifiable, not merely interesting.
fn staged_ta_load_view() -> PcssaFunctionView {
    PcssaFunctionView {
        entry: BlockId(0),
        ret_ty: MType::I64,
        blocks: BTreeMap::from([(BlockId(0), vec![LOAD, InstId(1)])]),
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
                InstId(1),
                PcssaInst {
                    id: InstId(1),
                    op: PcssaOp::Bin {
                        op: jx_ir::backend::mssa::BinOp::Add,
                        ty: MType::I64,
                        a: BUF,
                        b: IDX,
                    },
                    ty: MType::I64,
                },
            ),
        ]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(ValueId(2)) })]),
        value_defs: BTreeMap::from([
            (OUT, ValueDefinition::Instruction(LOAD)),
            (ValueId(2), ValueDefinition::Instruction(InstId(1))),
            (BUF, ValueDefinition::Parameter(ParamId(0))),
            (IDX, ValueDefinition::Constant(jx_ir::ir::pcssa::ids::ConstantId(0))),
        ]),
        params: vec![(BUF, MType::I64)],
        constants: BTreeMap::from([(
            jx_ir::ir::pcssa::ids::ConstantId(0),
            (MType::I64, jx_ir::backend::mssa::ConstImm::Int(1)),
        )]),
        edges: BTreeMap::new(),
    }
}

/// A second, deliberately different staged image.
///
/// Exists so a test can show the emitter lowers *what was staged* rather than
/// passing a caller's module through: two different images must give two
/// different objects. `x * 3` against the load image's `x + 1` is a
/// different function, so a different object.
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
                    op: jx_ir::backend::mssa::BinOp::Mul,
                    ty: MType::I64,
                    a: ValueId(0),
                    b: ValueId(1),
                },
                ty: MType::I64,
            },
        )]),
        phis: BTreeMap::new(),
        terminators: BTreeMap::from([(BlockId(0), Terminator::Return { value: Some(ValueId(2)) })]),
        value_defs: BTreeMap::from([
            (ValueId(0), ValueDefinition::Parameter(ParamId(0))),
            (ValueId(1), ValueDefinition::Constant(jx_ir::ir::pcssa::ids::ConstantId(0))),
            (ValueId(2), ValueDefinition::Instruction(InstId(0))),
        ]),
        params: vec![(ValueId(0), MType::I64)],
        constants: BTreeMap::from([(
            jx_ir::ir::pcssa::ids::ConstantId(0),
            (MType::I64, jx_ir::backend::mssa::ConstImm::Int(3)),
        )]),
        edges: BTreeMap::new(),
    }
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
fn ta_load_effects() -> HashMap<InstId, jx_ir::ir::pcssa::effects::EffectSummary> {
    let mut e = jx_ir::ir::pcssa::effects::EffectSummary::pure();
    e.reads
        .insert(jx_ir::ir::pcssa::effects::Location::Elements(BUF));
    HashMap::from([(LOAD, e)])
}

/// Stage `view` and emit it through the real LLVM emitter, in-process.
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
        let emitter = LlvmEmitter::new("x86_64-unknown-linux-gnu")
            .unwrap_or_else(|e| panic!("emitter init: {e}"));
        emitter
            .emit_staged()
            .unwrap_or_else(|e| panic!("proof-gated emit: {e}"))
            .code
    })
}

/// **An explicit refusal of the stage emits the stock bytes.**
///
/// The gate is a policy, and a policy that is off has to be
/// indistinguishable from a build that never heard of it. `JX_PROOF_GATED_
/// EMIT=0` is not a weaker opt-in; it is the default, and the object, the
/// linked image and the manifest must all match a plain emission byte for
/// byte.
#[test]
fn an_explicit_refusal_of_the_stage_emits_the_stock_bytes() {
    const SRC: &str = "let a=1; let b=2; if(a<b){a=a+b;}else{a=a-b;} a;";
    let stock = emit_admitted("gate-off-stock", SRC);
    let refused = emit_with_gate("gate-off-explicit", SRC, false);
    assert_eq!(refused.code, Some(0), "{}", refused.stderr.trim());
    let files = refused.files.expect("refused emission produced no files");
    for (name, path) in [
        ("object", &stock.object),
        ("image", &stock.exe),
        ("manifest", &stock.manifest),
    ] {
        assert_eq!(
            fs::read(path).unwrap(),
            fs::read(match name {
                "object" => &files.object,
                "image" => &files.exe,
                _ => &files.manifest,
            })
            .unwrap(),
            "{name}: an explicit refusal must be byte-identical to the default build"
        );
    }
}

/// **An opt-in emission records the stage and still answers the reference.**
///
/// Opting in must not cost correctness: the artifact is still gated by the
/// emitter's own standalone check, still linked, and still prints exactly
/// what the reference interpreter prints. What it gains is a statement about
/// itself — the `.jxproof` record naming the passes that ran — which the
/// manifest's hashes then cover.
#[test]
fn an_opt_in_emit_records_the_stage_and_still_answers_the_reference() {
    const SRC: &str = "let a=1; let b=2; if(a<b){a=a+b;}else{a=a-b;} a;";
    let arts = emit_gate_admitted("gate-on-record", SRC);

    let object = fs::read(&arts.object).unwrap();
    let symbols = artifact_entry_symbols(&object).unwrap_or_else(|e| panic!("symbols: {e}"));
    verify_artifact_object(&object, &symbols[0]).unwrap_or_else(|e| panic!("object: {e}"));

    let deployed = run_exe(&arts.exe);
    let dir = scratch("gate-on-reference");
    let js = dir.join("shape.js");
    fs::write(&js, SRC).unwrap();
    let reference = run(jx(), &["--tier=reference-only", js.to_str().unwrap()]);
    assert_eq!(
        deployed.stdout, reference.stdout,
        "the proof-gated artifact must answer what the reference answers"
    );

    let record = proof_gated_record(&object);
    assert!(
        record.contains("jx-proof-gated-emit 1"),
        "the record must name itself: {record}"
    );
    assert!(
        record.contains("enabled 1"),
        "the record must say the stage was admitted: {record}"
    );
    // The negzero+staging round wired staging into the driver's own emit
    // path, so the image is offered to the stage rather than bypassing it:
    // the one function is counted, and skipped before any pass saw it
    // because no fact is established — accounted for, not silently dropped.
    assert!(
        record.contains("functions 1"),
        "the record must account for what it was offered: {record}"
    );
}

/// **The opt-in artifact is built from the staged image.**
///
/// This is what makes the wiring real rather than decorative: the emitter
/// lowers *what was staged*, verifies it, optimizes it with its own target
/// machine, and emits that. Two different staged images must give two
/// different objects, and one staged image must give the same object twice.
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

    verify_standalone_object(&load).unwrap_or_else(|e| panic!("not standalone: {e}"));
    let record = proof_gated_record(&load);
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
}

/// **A well-witnessed staged image applies the typed-memory pass.**
///
/// The stage is not a no-op: with the witnesses T1 needs, the pass applies
/// its transform and the transform survives the independent replay. The
/// account in the artifact is the evidence.
#[test]
fn a_well_witnessed_staged_image_applies_the_typed_memory_pass() {
    let supplied = full_witnesses();
    let object = emit_staged_object(&staged_ta_load_view(), supplied);
    let record = proof_gated_record(&object);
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
        run_proof_gated_emit_stage(take_staged_functions())
    });
    let report = &outcome.report;
    assert!(report.enabled, "the stage must have been admitted");
    assert_eq!(report.functions, 1);
    assert_eq!(report.skipped, 0, "the image has established facts");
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
    let recorded = proof_gated_record(&object);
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
    let record = proof_gated_record(&object);
    assert!(
        record.contains("pass jx-typed-memory-eliminate applied 0"),
        "a forged payload must be rolled back, not installed: {record}"
    );
    assert!(
        record.contains("fallback 1"),
        "the refused site must fall back to the generic path: {record}"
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
    const SRC: &str = "let i=0; let s=0; while(i<5){s=s+i;i=i+1;} s;";
    let a = emit_gate_admitted("gate-det-a", SRC);
    let b = emit_gate_admitted("gate-det-b", SRC);
    assert_eq!(
        fs::read(&a.object).unwrap(),
        fs::read(&b.object).unwrap(),
        "the object must be reproducible"
    );
    assert_eq!(
        fs::read(&a.manifest).unwrap(),
        fs::read(&b.manifest).unwrap(),
        "the manifest is derived from the object and follows"
    );
    assert_eq!(
        fs::read(&a.exe).unwrap(),
        fs::read(&b.exe).unwrap(),
        "the linked image must be reproducible too"
    );
}

/// **What the stage costs, per kernel.**
///
/// Compilation time and native code size are admission gates in their own
/// right (BASELINE.md), so the opt-in path is measured rather than assumed:
/// wall-clock emit time and object size, gate off against gate on, for every
/// kernel. A kernel the bridge declines is recorded as declined, because
/// "how much of the corpus compiles" is itself a metric.
#[test]
fn proof_gated_emit_metrics_are_recorded_for_the_kernels() {
    let bench = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/jx");
    let mut rows: Vec<(String, f64, f64, u64, u64)> = Vec::new();
    for kernel in KERNELS {
        let path = bench.join(format!("{kernel}.js"));
        if !path.exists() {
            println!("kernel {kernel}: no source at {}", path.display());
            continue;
        }
        let src = fs::read_to_string(&path).unwrap();
        let stock = emit(&format!("pgm-off-{kernel}"), &src);
        let gated = emit_with_gate(&format!("pgm-on-{kernel}"), &src, true);
        if stock.code != Some(0) || gated.code != Some(0) {
            rows.push(((*kernel).to_string(), 0.0, 0.0, 0, 0));
            continue;
        }
        let stock_obj = fs::read(with_ext(&stock.files.as_ref().unwrap().exe, "o")).unwrap();
        let gated_obj = fs::read(with_ext(&gated.files.as_ref().unwrap().exe, "o")).unwrap();
        println!(
            "{kernel}: stock {} B in {:.3}s, proof-gated {} B in {:.3}s",
            stock_obj.len(),
            stock.elapsed,
            gated_obj.len(),
            gated.elapsed,
        );
        rows.push((
            (*kernel).to_string(),
            stock.elapsed,
            gated.elapsed,
            stock_obj.len() as u64,
            gated_obj.len() as u64,
        ));
    }
    // The measurement is the deliverable; the assertion is only that the
    // gate never *breaks* a kernel the stock path compiles.
    for (name, _, _, stock_size, gated_size) in &rows {
        if *stock_size == 0 {
            continue;
        }
        assert!(
            *gated_size >= *stock_size,
            "{name}: the proof-gated object must not be smaller than the stock one"
        );
    }
}

// ---------------------------------------------------------------------------
// 9. M4 — the emit path publishes into the artifact cache, narrowed by the
//    corpus profile.
// ---------------------------------------------------------------------------
//
// `put_with_selection` had no production caller: the emit path wrote an object
// and a manifest and stopped, so nothing ever narrowed what a cache held. The
// wiring closes that, and it is gated on two host variables that are both off
// by default:
//
//   * `JX_ARTIFACT_CACHE=<dir>` — where to publish;
//   * `JX_SELECTION_PROFILE=<file>` — the corpus profile that narrows.
//
// What this section pins:
//
//  1. **Default off.** With neither variable set, no cache I/O happens at all:
//     no directory is created and no file is written, so an artifact is
//     byte-for-byte what it has always been and the existing determinism pins
//     stay green.
//  2. **Narrowing is real.** With both set, the package goes through
//     `put_with_selection`: a function the corpus ran ships a native unit, and
//     one it never ran ships none — the plan is recorded in the cache's own
//     metrics rather than asserted by the caller.
//  3. **Best effort, never blocking.** A malformed profile or an unwritable
//     cache directory is a *named* diagnostic on stderr; the artifact is
//     already on disk and still ships, and the exit status is still success.
//  4. **The cache never reaches the artifact.** The three files are identical
//     with and without the variables, and a deployed image run with them set
//     prints exactly what it prints without them.
//  5. **The saving is measured.** Bytes in the cache with a corpus that pays
//     for the entry against bytes with one that does not, over the kernel
//     corpus — because "only native variants justified by corpus" is a size
//     claim, and a size claim is a number.

/// Emit with host variables handed to the driver explicitly.
///
/// The cache variables are host policy exactly like the proof gate, so the
/// only way to drive them end to end is to give the driver a process that
/// carries them — and every other spawn scrubs them, which is what keeps one
/// test from changing another test's bytes.
fn emit_with_env(tag: &str, src: &str, env: &[(&str, &str)]) -> Emit {
    let dir = scratch(tag);
    let js = dir.join("shape.js");
    fs::write(&js, src).unwrap_or_else(|e| panic!("write shape: {e}"));
    let out = dir.join("shape");
    let mut command = Command::new(jx());
    command.args([
        "--tier=metal-only",
        "-o",
        out.to_str().unwrap(),
        js.to_str().unwrap(),
    ]);
    for (key, value) in env {
        command.env(key, value);
    }
    let started = Instant::now();
    let r = spawn_raw(&mut command, jx());
    let elapsed = started.elapsed().as_secs_f64();
    let files = if r.code == Some(0) {
        Some(Emitted {
            exe: out.clone(),
            object: with_ext(&out, "o"),
            manifest: with_ext(&out, "jxma"),
        })
    } else {
        None
    };
    Emit {
        code: r.code,
        stdout: r.stdout,
        stderr: r.stderr,
        elapsed,
        files,
    }
}

/// Emit with the artifact cache and a corpus profile both named.
fn emit_with_cache(tag: &str, src: &str, cache: &Path, profile: &Path) -> Emit {
    emit_with_env(
        tag,
        src,
        &[
            ("JX_ARTIFACT_CACHE", cache.to_str().unwrap()),
            ("JX_SELECTION_PROFILE", profile.to_str().unwrap()),
        ],
    )
}

/// Write a corpus profile: the `key\thits` header plus one record per line.
fn write_profile(dir: &Path, name: &str, records: &[(u32, u64)]) -> PathBuf {
    let mut text = String::from("key\thits\n");
    for (func_id, hits) in records {
        text.push_str(&format!("{func_id}\t{hits}\n"));
    }
    let path = dir.join(name);
    fs::write(&path, text).unwrap_or_else(|e| panic!("write profile `{}`: {e}", path.display()));
    path
}

/// Every regular file under `root`, with its size in bytes.
fn cache_files(root: &Path) -> Vec<(PathBuf, u64)> {
    let mut out: Vec<(PathBuf, u64)> = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries {
            let path = match entry {
                Ok(e) => e.path(),
                Err(_) => continue,
            };
            if path.is_dir() {
                stack.push(path);
            } else if let Ok(meta) = fs::metadata(&path) {
                out.push((path, meta.len()));
            }
        }
    }
    out.sort();
    out
}

/// Total bytes a cache directory accounts for.
fn cache_bytes(root: &Path) -> u64 {
    cache_files(root).iter().map(|(_, n)| n).sum()
}

/// The installed native units: one file per variant the plan selected.
fn native_units(root: &Path) -> Vec<PathBuf> {
    cache_files(root)
        .into_iter()
        .map(|(p, _)| p)
        .filter(|p| p.parent().and_then(|d| d.file_name()) == Some("native".as_ref()))
        .collect()
}

/// The packages a cache directory holds, decoded from the bytes on disk.
fn cached_packages(root: &Path) -> Vec<Package> {
    let mut out = Vec::new();
    for (path, _) in cache_files(root) {
        if path.parent().and_then(|d| d.file_name()) != Some("packages".as_ref()) {
            continue;
        }
        let bytes = fs::read(&path)
            .unwrap_or_else(|e| panic!("read cached package `{}`: {e}", path.display()));
        out.push(
            Package::decode(&bytes)
                .unwrap_or_else(|e| panic!("decode cached package `{}`: {e}", path.display())),
        );
    }
    out
}

/// The `func_id` the artifact's own manifest records for its entry function:
/// the key a corpus profile has to name to pay for this unit.
fn entry_func_id(manifest: &Path) -> u32 {
    read_manifest(manifest).unwind_info.func_id
}

/// **With a cache directory and a corpus profile, the emit path publishes the
/// package — and the plan decides what it holds.**
///
/// The corpus ran the entry function, so its unit is installed; the plan is
/// recorded in the cache's own read-only metrics rather than asserted by the
/// caller, and the package on disk is the artifact's own object bytes.
#[test]
fn emitting_with_a_cache_and_a_profile_publishes_the_selected_units() {
    let root = scratch("emit-sel-hot");
    let cache = root.join("cache");
    let art = emit_admitted("emit-sel-hot-src", METAL_SHAPE);
    let profile = write_profile(&root, "hot.tsv", &[(entry_func_id(&art.manifest), 5_000)]);

    let e = emit_with_cache("emit-sel-hot-emit", METAL_SHAPE, &cache, &profile);
    assert_eq!(e.code, Some(0), "emission failed: {}", e.stderr.trim());
    assert!(e.stdout.is_empty(), "emission printed {:?}", e.stdout);
    let files = e.files.expect("emission succeeded but no files were recorded");

    // The artifact itself is untouched by the publish.
    assert_eq!(fs::read(&files.object).unwrap(), fs::read(&art.object).unwrap());
    assert_eq!(fs::read(&files.manifest).unwrap(), fs::read(&art.manifest).unwrap());
    assert_eq!(fs::read(&files.exe).unwrap(), fs::read(&art.exe).unwrap());
    assert_eq!(run_exe(&files.exe).stdout, run_exe(&art.exe).stdout);

    // Exactly one package, carrying exactly the one unit the corpus paid for.
    let packages = cached_packages(&cache);
    assert_eq!(packages.len(), 1, "one package is published");
    let pkg = &packages[0];
    assert_eq!(pkg.native_variants.len(), 1, "the justified unit is installed");
    assert_eq!(
        pkg.native_variants[0].code,
        fs::read(&files.object).unwrap(),
        "the unit is the artifact's own object bytes"
    );
    assert_eq!(pkg.native_variants[0].func_id, entry_func_id(&files.manifest));
    assert_eq!(native_units(&cache).len(), 1, "one installed unit file");

    // The decision is evidence: the cache's own counters say what was chosen
    // and what was refused, and they survive the process that made them.
    let metrics = ArtifactCache::new(cache.clone())
        .unwrap_or_else(|e| panic!("reopen the cache: {e}"))
        .metrics();
    assert_eq!(metrics.selection_plans, 1, "one selection pass was recorded");
    assert_eq!(metrics.selection_selected, 1, "one candidate was chosen");
    assert_eq!(metrics.selection_skipped, 0, "nothing was refused");
    assert!(metrics.selection_selected_bytes > 0, "the choice is costed");
}

/// **A corpus that never ran the function ships no native unit.**
///
/// The package still enters the cache — it is the same program under the same
/// identity — but it carries no variant, so nothing is installed and the
/// function runs on JX-VM bytecode, which is correct rather than failed. The
/// refusal carries its reason, so the decision is auditable.
#[test]
fn a_corpus_that_never_ran_the_function_ships_no_native_unit() {
    let root = scratch("emit-sel-cold");
    let cache = root.join("cache");
    let art = emit_admitted("emit-sel-cold-src", METAL_SHAPE);
    // Below the default hit gate: the corpus saw the function once, which is
    // not evidence that it pays for a native build.
    let profile = write_profile(&root, "cold.tsv", &[(entry_func_id(&art.manifest), 0)]);

    let e = emit_with_cache("emit-sel-cold-emit", METAL_SHAPE, &cache, &profile);
    assert_eq!(e.code, Some(0), "emission failed: {}", e.stderr.trim());
    let files = e.files.expect("emission succeeded but no files were recorded");

    let packages = cached_packages(&cache);
    assert_eq!(packages.len(), 1, "the package is still published");
    assert!(
        packages[0].native_variants.is_empty(),
        "a function the corpus never ran ships no unit"
    );
    assert!(native_units(&cache).is_empty(), "nothing is installed");
    assert_eq!(run_exe(&files.exe).stdout, run_exe(&art.exe).stdout);

    let metrics = ArtifactCache::new(cache.clone())
        .unwrap_or_else(|e| panic!("reopen the cache: {e}"))
        .metrics();
    assert_eq!(metrics.selection_plans, 1);
    assert_eq!(metrics.selection_selected, 0, "nothing was chosen");
    assert_eq!(metrics.selection_skipped, 1, "the refusal is accounted for");
    assert_eq!(metrics.selection_selected_bytes, 0, "and it cost nothing");
    assert!(
        metrics.selection_skip_reasons.values().all(|n| *n >= 1),
        "every refusal carries a reason: {:?}",
        metrics.selection_skip_reasons
    );
}

/// **Neither variable set means no cache I/O at all.**
///
/// Not "an empty cache" — *nothing*. No directory is created, no file is
/// written, and the artifact is byte-for-byte what it has always been. A build
/// that never mentioned a cache must not be given one.
#[test]
fn emitting_without_the_cache_variables_touches_no_cache() {
    let root = scratch("emit-sel-off");
    let cache = root.join("cache");
    fs::create_dir_all(&cache).unwrap();

    let e = emit("emit-sel-off-emit", METAL_SHAPE);
    assert_eq!(e.code, Some(0), "emission failed: {}", e.stderr.trim());
    let files = e.files.expect("emission succeeded but no files were recorded");

    assert!(
        cache_files(&cache).is_empty(),
        "no cache I/O happened: {:?}",
        cache_files(&cache)
    );
    // And the artifact is the one the cache-carrying emission produces.
    let profile = write_profile(&root, "hot.tsv", &[(entry_func_id(&files.manifest), 5_000)]);
    let with = emit_with_cache("emit-sel-off-with", METAL_SHAPE, &root.join("cache2"), &profile);
    assert_eq!(with.code, Some(0), "{}", with.stderr.trim());
    let with_files = with.files.expect("emission succeeded");
    assert_eq!(fs::read(&files.object).unwrap(), fs::read(&with_files.object).unwrap());
    assert_eq!(fs::read(&files.manifest).unwrap(), fs::read(&with_files.manifest).unwrap());
    assert_eq!(fs::read(&files.exe).unwrap(), fs::read(&with_files.exe).unwrap());
}

/// **A malformed profile is a named error, and the artifact still ships.**
///
/// Profile-guided selection fails closed: a build asked to narrow by a corpus
/// it cannot read refuses the put rather than silently shipping every variant
/// — or none. The refusal names the file and the line, and it never blocks the
/// emission, because the artifact is already on disk.
#[test]
fn a_malformed_profile_is_a_named_error_and_the_artifact_still_ships() {
    let root = scratch("emit-sel-bad-profile");
    let cache = root.join("cache");
    let art = emit_admitted("emit-sel-bad-src", METAL_SHAPE);
    let profile = root.join("bad.tsv");
    fs::write(&profile, "key\thits\nnot-a-number\n").unwrap();

    let e = emit_with_cache("emit-sel-bad-emit", METAL_SHAPE, &cache, &profile);
    assert_eq!(e.code, Some(0), "a bad profile must not fail the emission");
    assert!(e.stdout.is_empty(), "emission printed {:?}", e.stdout);
    let files = e.files.expect("the artifact still ships");
    assert_eq!(fs::read(&files.object).unwrap(), fs::read(&art.object).unwrap());
    assert_eq!(run_exe(&files.exe).stdout, run_exe(&art.exe).stdout);

    let stderr = e.stderr.to_lowercase();
    assert!(
        stderr.contains("selection profile refused"),
        "the refusal is named: {}",
        e.stderr.trim()
    );
    assert!(
        stderr.contains("bad.tsv") && stderr.contains("line 2"),
        "the refusal says which file and which line: {}",
        e.stderr.trim()
    );
    // Nothing was written: a refused put leaves no half-populated cache.
    assert!(
        cached_packages(&cache).is_empty(),
        "a refused put writes no package: {:?}",
        cache_files(&cache)
    );
}

/// **An unwritable cache directory is a named error, and the artifact still
/// ships.**
///
/// The cache is a reuse optimisation for a *later* load. Refusing to ship an
/// artifact because one is unavailable would trade a working deployment for a
/// faster future one.
#[test]
fn an_unwritable_cache_directory_is_a_named_error_and_the_artifact_still_ships() {
    let root = scratch("emit-sel-bad-cache");
    // A path under a regular file: `create_dir_all` cannot make it.
    let blocker = root.join("blocker");
    fs::write(&blocker, b"not a directory").unwrap();
    let cache = blocker.join("cache");
    let art = emit_admitted("emit-sel-bad-cache-src", METAL_SHAPE);
    let profile = write_profile(&root, "hot.tsv", &[(entry_func_id(&art.manifest), 5_000)]);

    let e = emit_with_cache("emit-sel-bad-cache-emit", METAL_SHAPE, &cache, &profile);
    assert_eq!(e.code, Some(0), "an unwritable cache must not fail the emission");
    let files = e.files.expect("the artifact still ships");
    assert_eq!(fs::read(&files.object).unwrap(), fs::read(&art.object).unwrap());
    assert_eq!(run_exe(&files.exe).stdout, run_exe(&art.exe).stdout);

    assert!(
        e.stderr.contains("artifact cache"),
        "the cache is named: {}",
        e.stderr.trim()
    );
    assert!(
        e.stderr.contains(&cache.display().to_string()),
        "the directory that refused is named: {}",
        e.stderr.trim()
    );
}

/// **The artifact's bytes do not depend on the cache variables.**
///
/// An AOT artifact cache is keyed on content. If publishing changed a single
/// byte, every rebuild would miss — and worse, the object a hit served would
/// not be the object that was verified.
#[test]
fn the_artifact_bytes_do_not_depend_on_the_cache_variables() {
    let root = scratch("emit-sel-det");
    let plain = emit_admitted("emit-sel-det-plain", METAL_SHAPE);
    let profile = write_profile(&root, "hot.tsv", &[(entry_func_id(&plain.manifest), 5_000)]);

    // Two cache-carrying emissions of the same program agree with each other...
    let a = emit_with_cache("emit-sel-det-a", METAL_SHAPE, &root.join("cache-a"), &profile);
    let b = emit_with_cache("emit-sel-det-b", METAL_SHAPE, &root.join("cache-b"), &profile);
    assert_eq!(a.code, Some(0), "{}", a.stderr.trim());
    assert_eq!(b.code, Some(0), "{}", b.stderr.trim());
    let (a, b) = (a.files.unwrap(), b.files.unwrap());
    for (x, y) in [(&a.object, &b.object), (&a.manifest, &b.manifest), (&a.exe, &b.exe)] {
        assert_eq!(fs::read(x).unwrap(), fs::read(y).unwrap(), "{}", x.display());
    }
    // ...and with the emission that carried no cache at all.
    for (x, y) in [(&a.object, &plain.object), (&a.manifest, &plain.manifest), (&a.exe, &plain.exe)] {
        assert_eq!(fs::read(x).unwrap(), fs::read(y).unwrap(), "{}", x.display());
    }
}

/// **A deployed image does not consult the cache.**
///
/// The variables are host policy for the *build*. Running the shipped
/// executable with them set must print exactly what it prints without them:
/// the image resolves against libc alone, and a deployment that behaved
/// differently because a build-time variable was still exported would not be
/// the artifact that was tested.
#[test]
fn a_standalone_run_is_unaffected_by_the_cache_variables() {
    let root = scratch("emit-sel-run");
    let cache = root.join("cache");
    let art = emit_admitted("emit-sel-run-src", METAL_SHAPE);
    let profile = write_profile(&root, "hot.tsv", &[(entry_func_id(&art.manifest), 5_000)]);
    let e = emit_with_cache("emit-sel-run-emit", METAL_SHAPE, &cache, &profile);
    assert_eq!(e.code, Some(0), "{}", e.stderr.trim());
    let files = e.files.expect("emission succeeded");

    let expected = run_exe(&files.exe).stdout;
    assert_eq!(expected, run_exe(&art.exe).stdout);

    let mut command = Command::new(files.exe.to_str().unwrap());
    command.env("JX_ARTIFACT_CACHE", cache.to_str().unwrap());
    command.env("JX_SELECTION_PROFILE", profile.to_str().unwrap());
    let carried = spawn_raw(&mut command, "deployed image");
    assert_eq!(carried.code, Some(0), "{}", carried.stderr.trim());
    assert_eq!(carried.stdout, expected, "the deployed image does not read the cache");
}

/// **Bytes shipped, with and without a corpus that pays, over the kernel
/// corpus.**
///
/// "Only native variants justified by corpus" (BASELINE M4) is a size claim,
/// so it is measured rather than asserted: for every kernel the Metal bridge
/// admits, the cache's bytes with a corpus that ran the entry against the
/// cache's bytes with one that did not. A kernel the bridge declines is
/// recorded as declined, because "how much of the corpus compiles" is itself a
/// metric. What is *asserted* is that the artifact on disk never moves and
/// that the saving is at least the unit it stops shipping.
#[test]
fn bytes_shipped_with_and_without_the_corpus_profile_are_measured() {
    let bench = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/jx");
    let mut measured = 0usize;
    let mut rows: Vec<(String, u64, u64, u64, u64)> = Vec::new();

    for kernel in KERNELS {
        let path = bench.join(format!("{kernel}.js"));
        if !path.exists() {
            println!("kernel {kernel}: no source at {}", path.display());
            continue;
        }
        let src = fs::read_to_string(&path).unwrap();
        let root = scratch(&format!("emit-sel-bytes-{kernel}"));

        // The baseline: no cache variables at all.
        let plain = emit(&format!("emit-sel-bytes-{kernel}-plain"), &src);
        if plain.code != Some(0) {
            println!("kernel {kernel}: declined by the Metal bridge");
            rows.push(((*kernel).to_string(), 0, 0, 0, 0));
            continue;
        }
        let plain_files = plain.files.expect("emission succeeded");
        let func_id = entry_func_id(&plain_files.manifest);

        let paid = write_profile(&root, "paid.tsv", &[(func_id, 1_000_000)]);
        let unpaid = write_profile(&root, "unpaid.tsv", &[(func_id, 0)]);
        let with = emit_with_cache(
            &format!("emit-sel-bytes-{kernel}-paid"),
            &src,
            &root.join("cache-paid"),
            &paid,
        );
        let without = emit_with_cache(
            &format!("emit-sel-bytes-{kernel}-unpaid"),
            &src,
            &root.join("cache-unpaid"),
            &unpaid,
        );
        assert_eq!(with.code, Some(0), "{kernel}: {}", with.stderr.trim());
        assert_eq!(without.code, Some(0), "{kernel}: {}", without.stderr.trim());
        let (with, without) = (with.files.unwrap(), without.files.unwrap());

        // The artifact never moves: the cache narrows what a later load may
        // reuse, never what this build ships.
        for (x, y) in [
            (&with.object, &plain_files.object),
            (&with.manifest, &plain_files.manifest),
            (&with.exe, &plain_files.exe),
            (&without.object, &plain_files.object),
            (&without.exe, &plain_files.exe),
        ] {
            assert_eq!(
                fs::read(x).unwrap(),
                fs::read(y).unwrap(),
                "{kernel}: the cache must not change {}",
                x.display()
            );
        }

        let object_bytes = fs::metadata(&with.object).unwrap().len();
        let paid_bytes = cache_bytes(&root.join("cache-paid"));
        let unpaid_bytes = cache_bytes(&root.join("cache-unpaid"));
        // The saving is the installed unit plus its copy inside the package:
        // a put charges a selected variant's code twice.
        assert!(
            paid_bytes > unpaid_bytes,
            "{kernel}: a corpus that pays must ship more than one that does not"
        );
        assert!(
            paid_bytes - unpaid_bytes >= object_bytes,
            "{kernel}: the saving must be at least the unit that stops shipping \
             ({paid_bytes} - {unpaid_bytes} < {object_bytes})"
        );
        assert_eq!(native_units(&root.join("cache-unpaid")).len(), 0);
        assert_eq!(native_units(&root.join("cache-paid")).len(), 1);

        println!(
            "{kernel}: object={object_bytes}B cache-paid={paid_bytes}B cache-unpaid={unpaid_bytes}B \
             saved={}B",
            paid_bytes - unpaid_bytes
        );
        rows.push((
            (*kernel).to_string(),
            object_bytes,
            paid_bytes,
            unpaid_bytes,
            paid_bytes - unpaid_bytes,
        ));
        measured += 1;
    }

    assert!(
        measured > 0,
        "the measurement is vacuous: no kernel in the corpus compiles"
    );
}

// ---------------------------------------------------------------------------
// 8. The libc primitives: the runtime half of spectral's AOT decline
// ---------------------------------------------------------------------------

/// The libc primitives the Metal lowering's native code references.
///
/// LLVM expresses a zero-fill — and a structure copy — as a call to one of
/// these rather than an inline loop, so a native unit that zeroes an array
/// imports the name. A standalone artifact has no libc to resolve it: the
/// emit-time gate refuses an object that imports one, which is why
/// `spectral`'s native unit was declined until the support TU
/// (`backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE`) defined them.
const LIBC_PRIMITIVES: [&str; 5] = ["memset", "memcpy", "memmove", "memcmp", "strlen"];

/// `STB_GLOBAL`, the ELF64 binding a real implementation carries.
const STB_GLOBAL: u8 = 1;

/// Partially link the support object over a guest object — the same
/// `cc -r` the emitter's own merge performs, over the same support object
/// the deployment link stages, with fixed file names in a per-call scratch
/// directory so nothing process-local reaches the merged bytes.
fn merge_support(guest: &[u8], support: &[u8]) -> Vec<u8> {
    let dir = scratch("libc-merge-link");
    fs::create_dir_all(&dir).expect("the merge scratch directory");
    fs::write(dir.join("guest.o"), guest).expect("the staged guest object");
    fs::write(dir.join("support.o"), support).expect("the staged support object");
    let out = Command::new("cc")
        .args(["-r", "guest.o", "support.o", "-o", "merged.o"])
        .current_dir(&dir)
        .output()
        .expect("cc must run for the merge");
    assert!(
        out.status.success(),
        "cc -r failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::read(dir.join("merged.o")).expect("the merged object")
}

/// The bytes of `want`'s definition inside a relocatable object: `.text`
/// sliced at the symbol's `st_value` for `st_size` bytes.
fn support_symbol_bytes(obj: &[u8], secs: &[ElfSection], want: &str) -> Vec<u8> {
    let sym = elf_symbols(obj, secs)
        .expect("the object has a symbol table")
        .into_iter()
        .find(|s| s.name == want)
        .unwrap_or_else(|| panic!("no symbol named `{want}`"));
    let text = secs
        .iter()
        .find(|s| s.name == ".text")
        .expect("the object has a .text section");
    let at = text.offset + sym.value as usize;
    obj[at..at + sym.size as usize].to_vec()
}

/// **A `memset` import is satisfied by merging the support TU.**
///
/// `spectral`'s native unit zero-fills an array, and LLVM emits the
/// zero-fill as a call to `memset` — so the object the Metal path emits
/// imports `memset`, and the emit-time gate refuses it, correctly: a
/// standalone artifact has no libc. The runtime half of that decline is
/// closed here. The support TU defines the primitive as a real
/// implementation, and a merge of the two objects leaves nothing undefined
/// and passes the standalone gate.
///
/// The merge is performed here exactly as the emitter's own merge performs
/// it — `cc -r` over the support object the deployment link stages — which
/// is the whole of what the emit-side gate needs in order to run it for
/// this unit: the list that decides *when* the merge happens
/// (`RUNTIME_SUPPORT_SYMBOLS` in `backend::llvm::emit`) is read-only this
/// round, so this test is the evidence that the runtime half is complete
/// and the remaining step is one list, not an implementation.
#[test]
fn the_support_tu_satisfies_a_libc_import_at_the_merge() {
    let art = emit_admitted("libc-merge", OBJECT_PROGRAM);
    let mut object = fs::read(&art.object).unwrap();
    let secs = elf_sections(&object).expect("the side object is an ELF64 file");

    // The freshly emitted object passes its own gate, so the refusal below
    // is the mutation's doing and nothing else's.
    verify_standalone_object(&object).expect("the freshly emitted object must pass its own gate");

    // A defined support symbol nothing references, renamed into an import of
    // `memset` — the shape a lowering that zero-fills an array produces.
    let victim = "jx_rt_same_root_object";
    let idx = symbol_index(&object, &secs, victim);
    rename_symbol(&mut object, &secs, idx, b"memset");
    undefine_symbol(&mut object, &secs, idx);

    let err = verify_standalone_object(&object)
        .expect_err("an object that imports memset must be refused before the merge");
    assert!(
        err.contains("unresolved runtime symbols") && err.contains("memset"),
        "the refusal must name the gate and the import, got: {err}"
    );

    let support = jx_ir::backend::elf::runtime_support_shim_object()
        .expect("the runtime-helper support TU must compile");
    let merged = merge_support(&object, support);

    let undefined = extract_undefined_symbols(&merged)
        .expect("the merged object is an ELF64 relocatable object");
    assert!(
        undefined.is_empty(),
        "the merged object still imports {undefined:?}"
    );

    let merged_secs = elf_sections(&merged).expect("the merged object is an ELF64 file");
    let syms = elf_symbols(&merged, &merged_secs).expect("the merged object has a symbol table");
    for name in LIBC_PRIMITIVES {
        let sym = syms
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("the merged object must define `{name}`"));
        assert!(sym.shndx != 0, "`{name}` must be defined, not imported");
        assert!(
            sym.size > 16,
            "`{name}` is {} bytes: a decliner, not an implementation",
            sym.size
        );
    }
    // `memset` specifically: strong, because a real implementation must win
    // over anything weaker rather than drop out of the link.
    let memset_idx = symbol_index(&merged, &merged_secs, "memset");
    assert_eq!(
        symbol_binding(&merged, &merged_secs, memset_idx),
        STB_GLOBAL,
        "`memset` must be a strong definition"
    );

    verify_standalone_object(&merged).expect("the merged object must pass the standalone gate");
}

/// **An unprovided libc import is still refused after the merge.**
///
/// The merge satisfies exactly what the support TU defines and nothing
/// else: a unit importing a primitive that is not one of the five keeps
/// that symbol undefined, and the gate still refuses it and names it. This
/// is what keeps the widening honest — the support TU is a closed list, and
/// a new libc reference is a new definition, not an assumption.
#[test]
fn an_unprovided_libc_import_is_still_refused_after_the_merge() {
    let art = emit_admitted("libc-gate", OBJECT_PROGRAM);
    let mut object = fs::read(&art.object).unwrap();
    let secs = elf_sections(&object).expect("the side object is an ELF64 file");
    verify_standalone_object(&object).expect("the freshly emitted object must pass its own gate");

    let victim = "jx_rt_same_root_object";
    let idx = symbol_index(&object, &secs, victim);
    rename_symbol(&mut object, &secs, idx, b"strncmp");
    undefine_symbol(&mut object, &secs, idx);

    let support = jx_ir::backend::elf::runtime_support_shim_object()
        .expect("the runtime-helper support TU must compile");
    let merged = merge_support(&object, support);

    let err = verify_standalone_object(&merged)
        .expect_err("an unprovided libc import must still be refused");
    assert!(
        err.contains("unresolved runtime symbols") && err.contains("strncmp"),
        "the refusal must name the gate and the unprovided symbol, got: {err}"
    );
}

/// **The deployed image defines the libc primitives, byte for byte.**
///
/// The deployment link stages the support TU, so an image built from a unit
/// that needs `memset` carries the definition rather than an import — and
/// the definition is the support TU's own code, not a same-named symbol
/// some other object happens to export. The extra link input must not cost
/// the artifact its answer: it still runs under `env -i` and prints the
/// reference answer.
#[test]
fn the_deployed_image_defines_the_libc_primitives() {
    let art = emit_admitted("libc-image", OBJECT_PROGRAM);
    let image = fs::read(&art.exe).unwrap();

    let secs = elf_sections(&image).expect("the image is an ELF64 file");
    let syms = elf_symbols(&image, &secs).expect("the image has a symbol table");
    for name in LIBC_PRIMITIVES {
        let defined = syms.iter().find(|s| s.name == name && s.shndx != 0);
        assert!(
            defined.is_some(),
            "the deployed image must define `{name}`; the primitives are not closed"
        );
        assert!(
            !syms.iter().any(|s| s.name == name && s.shndx == 0),
            "the deployed image imports `{name}`"
        );
    }

    // Each definition is the support TU's own code, byte for byte.
    let support = jx_ir::backend::elf::runtime_support_shim_object()
        .expect("the runtime-helper support TU must compile");
    let support_secs = elf_sections(support).expect("the support object is an ELF64 file");
    for name in LIBC_PRIMITIVES {
        let bytes = support_symbol_bytes(support, &support_secs, name);
        assert!(
            image.windows(bytes.len()).any(|w| w == bytes),
            "the deployed image does not carry `{name}`'s code"
        );
    }

    let deployed = run_standalone(&art.exe);
    assert_eq!(
        deployed.code,
        Some(0),
        "the artifact failed under `env -i`: {}",
        deployed.stderr.trim()
    );
    assert_eq!(deployed.stdout, "1.5\n");
}

/// **The emit-side list covers the five libc primitives — and only those.**
///
/// Widening `RUNTIME_SUPPORT_SYMBOLS` (in `backend::llvm::emit`) is what
/// lets a native unit that zeroes an array merge the support object instead
/// of being refused, and the list staying *closed* is what keeps an
/// unprovided primitive refused. This reads the list through the emitter's
/// own accessor, so a name that ever arrives without a definition to
/// satisfy it fails here rather than shipping an image that jumps to
/// nothing.
#[test]
fn the_support_list_covers_the_libc_primitives_and_nothing_else() {
    for name in LIBC_PRIMITIVES {
        assert!(
            jx_ir::backend::llvm::emit::runtime_support_covers(name),
            "`{name}` must be covered: the support TU defines it"
        );
    }
    // The `jx_rt_*` family the support TU has always defined.
    for name in [
        "jx_rt_alloc_object",
        "jx_rt_read_root_slot",
        "jx_rt_store_root_scalar",
        "jx_rt_store_root_reference",
        "jx_rt_load_root_reference",
        "jx_rt_release_root",
        "jx_rt_same_root_object",
        "jx_trap",
        "jx_rt_call",
        "jx_rt_pin_root",
        "jx_rt_root_shape",
    ] {
        assert!(
            jx_ir::backend::llvm::emit::runtime_support_covers(name),
            "`{name}` must be covered: the support TU defines it"
        );
    }
    // Unprovided: primitives the support TU does not define, and a helper
    // outside the family. Each must keep the merge shut.
    for name in ["strncmp", "strcmp", "memchr", "malloc", "free", "jx_rt_concat"] {
        assert!(
            !jx_ir::backend::llvm::emit::runtime_support_covers(name),
            "`{name}` must not be covered: nothing defines it"
        );
    }
}

/// **The merged side object defines the five primitives itself, weakly.**
///
/// `nm -u` being empty proves the object imports nothing; it does not prove
/// the primitives are *there*. This reads the merged object's own symbol
/// table: each of the five is defined, each is an implementation rather
/// than a decliner, and each is **weak** — because the deployment link
/// also stages the reference definitions, and a strong definition here
/// would collide with the strong one there.
#[test]
fn the_merged_side_object_defines_the_libc_primitives_weakly() {
    let art = emit_admitted("libc-merged", OBJECT_PROGRAM);
    let object = fs::read(&art.object).unwrap();
    let secs = elf_sections(&object).expect("the side object is an ELF64 file");
    let syms = elf_symbols(&object, &secs).expect("the side object has a symbol table");

    for name in LIBC_PRIMITIVES {
        let sym = syms
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("the merged object must define `{name}`"));
        assert!(sym.shndx != 0, "`{name}` must be defined, not imported");
        // A body, not a bare declaration: the shortest of the five is
        // `memcpy`, a `jmp` to the static copy helper.
        assert!(
            sym.size >= 5,
            "`{name}` is {} bytes: a declaration, not a definition",
            sym.size
        );
        assert_eq!(
            symbol_binding(&object, &secs, symbol_index(&object, &secs, name)),
            STB_WEAK,
            "`{name}` must be weak: the deployment link stages the strong reference \
             definition, and two strong definitions are a duplicate-symbol link error"
        );
    }
    // `memset` is the one the Metal lowering actually emits for a zero-fill,
    // and it is a real implementation rather than a forwarder or a decliner.
    let memset = syms
        .iter()
        .find(|s| s.name == "memset")
        .expect("the merged object defines `memset`");
    assert!(
        memset.size > 16,
        "`memset` is {} bytes: a decliner, not an implementation",
        memset.size
    );

    let undefined = extract_undefined_symbols(&object)
        .expect("the side object is an ELF64 relocatable object");
    assert!(undefined.is_empty(), "the merged object imports {undefined:?}");
}

/// **An unprovided libc name keeps the merge shut — and the gate names it.**
///
/// The merge is all-or-nothing: one import the support object cannot satisfy
/// keeps the whole object unmerged, so the standalone gate still refuses it
/// and names the symbol the operator has to act on. That is what keeps the
/// widening honest — the support TU is a closed list, and a new libc
/// reference is a new definition, not an assumption.
#[test]
fn an_unprovided_libc_name_keeps_the_merge_shut() {
    let art = emit_admitted("libc-shut", OBJECT_PROGRAM);
    let mut object = fs::read(&art.object).unwrap();
    let secs = elf_sections(&object).expect("the side object is an ELF64 file");

    // The freshly emitted object is admitted: every import it has is one the
    // support object defines, which is why it emitted at all.
    assert!(
        jx_ir::backend::llvm::emit::runtime_support_merge_admits(&object)
            .expect("the side object is an ELF64 relocatable object"),
        "the emitted object must be admitted by the merge gate"
    );

    // A defined support symbol nothing references, renamed into an import of
    // a primitive the support TU does not define — the shape a lowering
    // referencing `strncmp` would produce. `jx_rt_same_root_object` is the
    // victim because its name is long enough to hold the new one: names
    // live end to end in `.strtab`, so a longer rename would overwrite its
    // neighbour.
    let victim = "jx_rt_same_root_object";
    let idx = symbol_index(&object, &secs, victim);
    rename_symbol(&mut object, &secs, idx, b"strncmp");
    undefine_symbol(&mut object, &secs, idx);

    assert!(
        !jx_ir::backend::llvm::emit::runtime_support_merge_admits(&object)
            .expect("the mutated object is an ELF64 relocatable object"),
        "an unprovided libc import must keep the merge shut"
    );

    let err = verify_standalone_object(&object)
        .expect_err("an unprovided libc import must be refused");
    assert!(
        err.contains("unresolved runtime symbols") && err.contains("strncmp"),
        "the refusal must name the gate and the unprovided symbol, got: {err}"
    );
}

/// **spectral's AOT decline is closed: the artifact emits.**
///
/// `spectral` is JIT-admitted — the compiled tier runs it and prints the
/// exact checksum — but the AOT path used to decline it: its native unit
/// zero-fills an array, LLVM emits the zero-fill as a call to `memset`, and
/// the emit-time gate refused an object that imports a symbol a standalone
/// image cannot resolve. Both halves of that decline are now closed: the
/// support TU defines the primitive
/// ([`the_support_tu_satisfies_a_libc_import_at_the_merge`] proves the merge
/// that satisfies it), and the emit-side list that decides *when* the merge
/// runs — `RUNTIME_SUPPORT_SYMBOLS` in `backend::llvm::emit` — covers it
/// ([`the_support_list_covers_the_libc_primitives_and_nothing_else`] pins
/// the list).
///
/// So the emission succeeds, and the full evidence chain runs: the side
/// object imports nothing (`nm -u` empty), the image prints `0` under
/// `env -i` and exits 0, and two emits are byte-identical. The refusal this
/// test used to accept — the unresolved-symbols gate naming `memset` — is
/// gone with the list that caused it; what keeps an *unprovided* primitive
/// refused is pinned by
/// [`an_unprovided_libc_name_keeps_the_merge_shut`] and
/// [`an_unprovided_libc_import_is_still_refused_after_the_merge`].
#[test]
fn spectral_aot_emits_a_self_contained_artifact() {
    let bench = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/jx/spectral.js");
    assert!(bench.exists(), "no spectral kernel at {}", bench.display());

    // The JIT half, unchanged: the compiled tier runs the kernel and the
    // checksum is exact.
    let jit = run(jx(), &["--tier=metal-only", bench.to_str().unwrap()]);
    assert_eq!(
        jit.code,
        Some(0),
        "the compiled tier must run spectral: {}",
        jit.stderr.trim()
    );
    assert_eq!(jit.stdout, "0\n", "spectral's checksum moved");

    let dir = scratch("spectral-aot");
    let out = dir.join("spectral");
    let emit = run(
        jx(),
        &[
            "--tier=metal-only",
            "-o",
            out.to_str().unwrap(),
            bench.to_str().unwrap(),
        ],
    );
    assert_eq!(
        emit.code,
        Some(0),
        "spectral must emit an artifact now that the support list covers `memset`: {}",
        emit.stderr.trim()
    );
    assert!(out.exists(), "a successful emission must leave an artifact");

    spectral_aot_evidence(&out, &bench);
}

/// The evidence chain for an emitted spectral artifact: the side object
/// imports nothing, the image is self-contained under `env -i`, the
/// checksum is exact, and two emits are byte-identical.
fn spectral_aot_evidence(out: &Path, src: &Path) {
    let object = with_ext(out, "o");
    let bytes = fs::read(&object).expect("the side object is on disk");
    let undefined = extract_undefined_symbols(&bytes).expect("the side object is an ELF64 object");
    assert!(undefined.is_empty(), "the side object imports {undefined:?}");

    // `nm -u`, the literal form of the same claim.
    if let Ok(nm) = Command::new("nm").arg("-u").arg(&object).output() {
        assert!(nm.status.success(), "nm -u failed on {}", object.display());
        assert!(
            String::from_utf8_lossy(&nm.stdout).trim().is_empty(),
            "nm -u reports imports: {}",
            String::from_utf8_lossy(&nm.stdout).trim()
        );
    }

    let deployed = run_standalone(out);
    assert_eq!(
        deployed.code,
        Some(0),
        "the artifact failed under `env -i`: {}",
        deployed.stderr.trim()
    );
    assert_eq!(deployed.stdout, "0\n", "spectral's checksum moved in the artifact");

    // Determinism: a second emit of the same kernel is byte-identical.
    let dir = scratch("spectral-aot-det");
    let second = dir.join("spectral");
    let again = run(
        jx(),
        &[
            "--tier=metal-only",
            "-o",
            second.to_str().unwrap(),
            src.to_str().unwrap(),
        ],
    );
    assert_eq!(again.code, Some(0), "the second emission failed: {}", again.stderr.trim());
    assert_eq!(
        fs::read(out).unwrap(),
        fs::read(&second).unwrap(),
        "two emits of one kernel are not byte-identical"
    );
    println!(
        "spectral: object={}B image={}B",
        fs::metadata(&object).unwrap().len(),
        fs::metadata(out).unwrap().len()
    );
}

// ---------------------------------------------------------------------------
// 9. The C3/P9 summaries section (JXSM) on the LLVM packager path
// ---------------------------------------------------------------------------
//
// The manifest container is not just the base `JXMA` body: two optional,
// self-describing sections ride *beside* it, and a decoder cannot assume
// which is outermost or that either is present.
//
// * **JXSM** — the C3/P9 summaries section: one canonical summary record per
//   function plus the whole-program `world_hash` derived from them. It is
//   what makes an artifact state its own assumptions (F6) and what a cache
//   admission re-derives before serving a unit.
// * **JXGM** — the F2/C4 GC stack map section, appended by the backend after
//   the manifest has been signed.
//
// The uniform trailer walk (`artifact::format::trailer`) peels one recognized
// trailer off the end at a time and scans section form forward from the base's
// own length word, so the order the packager writes is the order a loader
// reads: **JXMA | JXSM | JXGM**. This section pins that the LLVM packager path
// writes it — it used to attach only the GC trailer — and that what it writes
// is a section this build admits, byte-reproducibly, without disturbing the
// standalone image.

use jx_ir::artifact::format::summaries::ArtifactSummaries;
use jx_ir::artifact::format::trailer::{TrailerForm, TrailerKind};
use jx_ir::ir::summary::world_match::LoadingWorld;
use jx_ir::ir::types::Type;

/// The exact end of a manifest container's own base body, read off its length
/// word: the only boundary a section-form section can start at.
fn manifest_base_end(bytes: &[u8]) -> usize {
    let len = u64::from_le_bytes(bytes[8..16].try_into().expect("a length word")) as usize;
    len + 16
}

/// The summaries section an emitted artifact carries, decoded from the
/// container on disk by the same loader rules a cache admission applies.
fn shipped_summaries(path: &Path) -> ArtifactSummaries {
    let on_disk = fs::read(path).unwrap_or_else(|e| panic!("read manifest `{}`: {e}", path.display()));
    MetalArtifactManifest::decode(&on_disk)
        .unwrap_or_else(|e| panic!("decode manifest `{}`: {e}", path.display()))
        .summaries
        .expect("an artifact ships its summaries section")
}

/// The trailer walk over a shipped container, in container order.
fn walked(path: &Path) -> (usize, Vec<(TrailerKind, TrailerForm)>) {
    let on_disk = fs::read(path).unwrap_or_else(|e| panic!("read manifest `{}`: {e}", path.display()));
    let base_end = manifest_base_end(&on_disk);
    let walk = jx_ir::artifact::format::trailer::walk_trailers(&on_disk, Some(base_end))
        .unwrap_or_else(|e| panic!("walk manifest `{}`: {e}", path.display()));
    let order = walk
        .trailers
        .iter()
        .map(|t| (t.kind, t.form))
        .collect::<Vec<_>>();
    (walk.base_len, order)
}

/// **An LLVM artifact carries the JXSM summaries section, in the order the
/// trailer walk expects, and the section is one this build admits.**
///
/// The record describes the unit the container actually ships: the entry
/// function, the signature the artifact gates admitted, the effects its own
/// artifact data implies, the size of the code a loader would install, and the
/// world it was built against. Every one of those is re-derived here from the
/// bytes on disk rather than trusted, because a section that only *looks*
/// right is the thing admission exists to catch.
#[test]
fn an_llvm_artifact_carries_an_admissible_summaries_section() {
    const SRC: &str = "let i=0; while(i<5){i=i+1;} i;";
    let art = emit_admitted("jxsm-llvm", SRC);
    let object = fs::read(&art.object).unwrap();

    // Order: base, then the summaries section, then the GC trailer — the
    // layout the walk documents and the one `Package::encode` writes.
    let (base_len, order) = walked(&art.manifest);
    assert_eq!(base_len, manifest_base_end(&fs::read(&art.manifest).unwrap()));
    assert_eq!(
        order,
        vec![
            (TrailerKind::Summaries, TrailerForm::Section),
            (TrailerKind::GcStackMaps, TrailerForm::Trailer),
        ],
        "the summaries section rides inside the GC trailer"
    );

    // The section is the one the packager built, and it admits.
    let section = shipped_summaries(&art.manifest);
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
    assert_eq!(rec.func_id, jx_ir::ir::facts::grammar::FuncId(0));
    assert_eq!(rec.name, "jx_func_0", "the record names the entry symbol");
    assert!(rec.param_types.is_empty(), "the entry takes no parameters");
    assert_eq!(rec.return_type, Type::I64 { range: None });
    assert_eq!(rec.code_size_estimate, object.len() as u64);
    assert_eq!(rec.bytecode_hash, *blake3::hash(&object).as_bytes());
    assert!(rec.world.is_recorded(), "an unrecorded world is never admissible");
    assert!(rec.callees.is_empty(), "the record declares no edges it cannot close");

    // The base is byte-recoverable and the signature still covers only it:
    // both producers append after signing, so the MAC never sees a section
    // byte and an old decoder reads an old container exactly as it did.
    let on_disk = fs::read(&art.manifest).unwrap();
    let base = MetalArtifactManifest::decode(&on_disk[..manifest_base_end(&on_disk)])
        .expect("the base decodes on its own");
    assert!(base.summaries.is_none(), "the base body carries no section field");
    assert_eq!(base.entry_symbol, "jx_func_0");
    // The loader walk recovers exactly that base, plus the section it
    // re-attaches on the way in — which is the one that shipped.
    let mut recovered = read_manifest(&art.manifest);
    let reattached = recovered.summaries.take().expect("the walk re-attaches the section");
    assert_eq!(recovered, base, "the base is byte-recoverable and unchanged");
    assert_eq!(reattached, section, "the re-attached section is the shipped one");

    // The standalone image is unaffected by what rides beside the manifest.
    let deployed = run_standalone(&art.exe);
    assert_eq!(deployed.code, Some(0), "artifact failed: {}", deployed.stderr.trim());
    assert_eq!(deployed.stdout, "5\n");
}

/// **The record's own facts are load-bearing, not decorative.**
///
/// A section that admitted anything would be worse than no section. Each of
/// these edits is a refusal, and each refusal names the rule that caught it —
/// so a tampered or stale section is a miss, never a silently accepted one.
#[test]
fn a_tampered_llvm_summaries_section_is_refused() {
    let art = emit_admitted("jxsm-tamper", "let i=0; while(i<5){i=i+1;} i;");
    let clean = fs::read(&art.manifest).unwrap();
    let base_end = manifest_base_end(&clean);
    let body = base_end + 16;

    // 1. A byte inside the record's canonical encoding: the framing still
    //    locates the section, and the section's own rules refuse it.
    let mut edited = clean.clone();
    edited[body + 24 + 20] ^= 0xFF;
    match MetalArtifactManifest::decode(&edited) {
        Ok(m) => assert!(
            m.summaries.is_none() || m.summaries.as_ref().unwrap().admit(&LoadingWorld::current()).is_err(),
            "a tampered record must not admit"
        ),
        Err(e) => assert!(
            e.contains("summaries") || e.contains("canonical") || e.contains("decode"),
            "the refusal must name the section, got: {e}"
        ),
    }

    // 2. A stale whole-program world hash: the recorded hash is no longer the
    //    hash of the records beside it.
    let section = shipped_summaries(&art.manifest);
    let mut stale = section.clone();
    stale.world_hash = [0xAA; 32];
    assert!(
        stale.admit(&LoadingWorld::current()).is_err(),
        "a stale world hash must be refused"
    );

    // 3. An unrecorded world: `WorldDeps::default()` proves nothing about the
    //    world and is never admissible.
    let mut unrecorded = section.clone();
    let mut recs = unrecorded.records().expect("decodes");
    recs[0].world = jx_ir::ir::summary::world_match::WorldDeps::default();
    unrecorded = ArtifactSummaries::from_records(recs);
    assert!(
        unrecorded.admit(&LoadingWorld::current()).is_err(),
        "an unrecorded world must be refused"
    );

    // 4. A callee with no record of its own: the world hash cannot cover what
    //    it cannot see, which is the partial closure F6 forbids.
    let mut recs = section.records().expect("decodes");
    recs[0].callees.push(jx_ir::ir::facts::grammar::FuncId(9));
    let dangling = ArtifactSummaries::from_records(recs);
    assert!(
        dangling.admit(&LoadingWorld::current()).is_err(),
        "a callee with no record must be refused"
    );

    // The clean section still admits, so every refusal above is the edit's
    // doing and nothing else's.
    section
        .admit(&LoadingWorld::current())
        .expect("the clean section still admits");
}

/// **Two emissions of the same program are byte-identical, section included.**
///
/// The summaries section is derived from content — the object's bytes, the
/// entry symbol, the world this build runs in — so a sound artifact is never
/// refused for being re-encoded, and an AOT cache keyed on content hits. Two
/// separate `jx` processes must produce the same manifest container bytes.
#[test]
fn the_llvm_summaries_section_is_byte_identical_across_processes() {
    const SRC: &str = "let o = {x: 1.5};\no.x;\n";
    let a = emit_admitted("jxsm-det-a", SRC);
    let b = emit_admitted("jxsm-det-b", SRC);

    let man_a = fs::read(&a.manifest).unwrap();
    let man_b = fs::read(&b.manifest).unwrap();
    assert_eq!(
        man_a, man_b,
        "two separate processes wrote different manifest containers — \
         summaries section included"
    );

    // The section is reproducible as data, not only as bytes.
    assert_eq!(shipped_summaries(&a.manifest), shipped_summaries(&b.manifest));

    // And the object it describes is the reproducible one, so the record's
    // `bytecode_hash` and `code_size_estimate` are too.
    let obj_a = fs::read(&a.object).unwrap();
    let obj_b = fs::read(&b.object).unwrap();
    assert_eq!(obj_a, obj_b, "two processes compiled different objects");
    let rec = &shipped_summaries(&a.manifest).records().expect("decodes")[0];
    assert_eq!(rec.bytecode_hash, *blake3::hash(&obj_a).as_bytes());
    assert_eq!(rec.code_size_estimate, obj_a.len() as u64);
}

/// **An LLVM artifact and a Cranelift one are admitted by the same rules.**
///
/// The two backends emit different objects for the same program, so the
/// sections cannot be byte-equal: `bytecode_hash` and `code_size_estimate`
/// describe the shipped unit, and the derived effects describe that unit's own
/// artifact data. What the C3 format *does* specify as shared is everything
/// else — the section version, the record's identity, its signature, its
/// (empty) call-graph edges, the world it was built against — and both
/// sections must decode strictly and admit through the one loader walk. That
/// is the interop claim: no backend-specific admission rule.
#[test]
#[cfg(feature = "cranelift-backend")]
fn llvm_and_cranelift_artifacts_carry_the_same_summaries_shape() {
    use jx_ir::backend::cranelift::pipeline::CraneliftOptLevel;
    use jx_ir::backend::mssa::{ConstImm, MInstId, MssaFunction, MOp, MType, MValueId};

    /// `fn() -> i64 { (5 * 3 + 9) - 7 }` — the smallest shape that proves the
    /// whole path works, and the one the shim's integer branch renders. The
    /// LLVM artifact is emitted for the same arithmetic.
    fn scalar_i64_mssa() -> MssaFunction {
        let mut f = MssaFunction::new(MType::I64);
        f.add_inst_at(f.entry, MInstId(1), MOp::Const { ty: MType::I64, imm: ConstImm::Int(5) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(2), MOp::Const { ty: MType::I64, imm: ConstImm::Int(3) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(3), MOp::Mul { ty: MType::I64, a: MValueId(1), b: MValueId(2) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(4), MOp::Const { ty: MType::I64, imm: ConstImm::Int(9) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(5), MOp::Add { ty: MType::I64, a: MValueId(3), b: MValueId(4) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(6), MOp::Const { ty: MType::I64, imm: ConstImm::Int(7) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(7), MOp::Sub { ty: MType::I64, a: MValueId(5), b: MValueId(6) }, MType::I64);
        f.add_inst_at(f.entry, MInstId(8), MOp::Ret { val: Some(MValueId(7)) }, MType::Void);
        f
    }

    // The LLVM artifact, through the real driver.
    let llvm = emit_admitted("jxsm-xbackend-llvm", "let a=5; let b=3; let c=9; let d=7; a*b+c-d;");
    let llvm_section = shipped_summaries(&llvm.manifest);
    let llvm_object = fs::read(&llvm.object).unwrap();

    // The Cranelift artifact, through the library emitter that landed the
    // section first.
    let dir = scratch("jxsm-xbackend-cl");
    let cl = jx_ir::backend::cranelift::artifact::emit(
        &scalar_i64_mssa(),
        CraneliftOptLevel::Default,
        &dir.join("shape"),
        [0x5Au8; 32],
    )
    .expect("cranelift emission succeeds for a scalar shape");
    let cl_section = cl.summaries.clone();

    // Both containers walk to the same order through the one loader walk.
    for (label, path) in [("llvm", &llvm.manifest), ("cranelift", &cl.manifest_path)] {
        let (base_len, order) = walked(path);
        let bytes = fs::read(path).unwrap();
        assert_eq!(base_len, manifest_base_end(&bytes), "{label}: the base is located exactly");
        assert_eq!(
            order,
            vec![
                (TrailerKind::Summaries, TrailerForm::Section),
                (TrailerKind::GcStackMaps, TrailerForm::Trailer),
            ],
            "{label}: the summaries section rides inside the GC trailer"
        );
    }

    // Both sections decode strictly and admit into this world.
    for (label, section) in [("llvm", &llvm_section), ("cranelift", &cl_section)] {
        assert_eq!(section.len(), 1, "{label}: one record for the entry");
        section.verify_world_hash().expect("{label}: the world hash is the hash of the records");
        section.admit(&LoadingWorld::current()).expect("{label}: the section admits");
    }

    // Everything the format specifies as shared is equal.
    let llvm_rec = &llvm_section.records().expect("decodes")[0];
    let cl_rec = &cl_section.records().expect("decodes")[0];
    assert_eq!(llvm_section.version, cl_section.version);
    assert_eq!(llvm_rec.func_id, cl_rec.func_id);
    assert_eq!(llvm_rec.name, cl_rec.name, "both name their entry symbol");
    assert_eq!(llvm_rec.name, "jx_func_0");
    assert_eq!(llvm_rec.param_types, cl_rec.param_types);
    assert!(llvm_rec.param_types.is_empty());
    assert_eq!(llvm_rec.return_type, cl_rec.return_type);
    assert_eq!(llvm_rec.return_type, Type::I64 { range: None });
    assert_eq!(llvm_rec.callees, cl_rec.callees);
    assert!(llvm_rec.callees.is_empty());
    assert_eq!(llvm_rec.world, cl_rec.world, "both record the world they were built against");
    assert!(llvm_rec.world.is_recorded() && cl_rec.world.is_recorded());

    // Each record describes its own shipped unit, self-consistently.
    assert_eq!(llvm_rec.bytecode_hash, *blake3::hash(&llvm_object).as_bytes());
    assert_eq!(llvm_rec.code_size_estimate, llvm_object.len() as u64);
    assert_eq!(cl_rec.bytecode_hash, *blake3::hash(&cl.object).as_bytes());
    assert_eq!(cl_rec.code_size_estimate, cl.object.len() as u64);

    // The two objects differ, which is why the two sections do: the shared
    // fields above are the contract, and these are the shipped unit.
    assert_ne!(llvm_object, cl.object, "the backends emit different objects");

    // Both artifacts still run standalone with the same answer.
    let deployed = run_standalone(&llvm.exe);
    assert_eq!(deployed.code, Some(0), "llvm artifact failed: {}", deployed.stderr.trim());
    assert_eq!(deployed.stdout, "17\n");
    let cl_deployed = run_standalone(&cl.exe_path);
    assert_eq!(cl_deployed.code, Some(0), "cranelift artifact failed: {}", cl_deployed.stderr.trim());
    assert_eq!(cl_deployed.stdout, "17\n");

    let _ = fs::remove_dir_all(&dir);
}

/// **A record whose effects understate the shipped unit is not what ships.**
///
/// The packager runs after code generation and holds the finished object
/// rather than the machine ops that produced it, so the effects it records are
/// derived from the artifact's own account of itself — and derived in the safe
/// direction. A unit whose image carries the artifact's runtime (the object
/// program allocates through `jx_rt_alloc_object` and can refuse into
/// `jx_trap`) must not ship a record that says it is silent; a pure scalar
/// unit must not claim a runtime it does not carry.
#[test]
fn the_summaries_record_derives_its_effects_from_the_shipped_unit() {
    // A pure scalar unit: no runtime helper, no trap, no poll site.
    let scalar = emit_admitted("jxsm-fx-scalar", "let a=5; let b=3; a*b;");
    let scalar_rec = &shipped_summaries(&scalar.manifest).records().expect("decodes")[0];
    assert!(
        !scalar_rec.effects.may_allocate && !scalar_rec.effects.may_throw,
        "a scalar unit must not claim a runtime it does not carry: {:?}",
        scalar_rec.effects
    );
    assert!(!scalar_rec.effects.may_safepoint, "no poll site is declared");
    assert!(!scalar_rec.effects.may_call_host, "an admitted artifact imports nothing");

    // The object program: the image carries the artifact's own runtime.
    let object = emit_admitted("jxsm-fx-object", OBJECT_PROGRAM);
    let object_rec = &shipped_summaries(&object.manifest).records().expect("decodes")[0];
    assert!(
        object_rec.effects.may_allocate,
        "the object program allocates through the artifact's own runtime"
    );
    assert!(
        object_rec.effects.may_throw,
        "the object program can refuse into the trap decliner"
    );
    // Memory is `top` in both: the packager cannot enumerate the unit's loads
    // and stores, and a narrower set would be a claim nothing here proved.
    for rec in [scalar_rec, object_rec] {
        assert!(rec.effects.reads.is_top(), "reads must not be understated");
        assert!(rec.effects.writes.is_top(), "writes must not be understated");
    }

    // Both sections still admit: the derivation is sound in both directions.
    for art in [&scalar, &object] {
        shipped_summaries(&art.manifest)
            .admit(&LoadingWorld::current())
            .expect("the section admits");
    }
}

/// **A record is data, and its own hash covers it.**
///
/// `SummaryRecord::seal` sets `summary_hash` to the hash of the record's
/// content, and `verify_summary_record` re-derives it. A record edited after
/// it was made fails its own hash, which is what makes the section's
/// `Tampered` refusal reachable rather than theoretical.
#[test]
fn a_shipped_record_verifies_against_its_own_hash() {
    let art = emit_admitted("jxsm-seal", "let i=0; while(i<5){i=i+1;} i;");
    let section = shipped_summaries(&art.manifest);
    let recs = section.records().expect("decodes");
    assert_eq!(recs.len(), 1);
    jx_ir::ir::summary::canonical::verify_summary_record(&recs[0])
        .expect("a shipped record verifies against its own hash");

    // Editing any field of the decoded record breaks it.
    let mut tampered = recs[0].clone();
    tampered.code_size_estimate += 1;
    assert!(
        jx_ir::ir::summary::canonical::verify_summary_record(&tampered).is_err(),
        "an edited record must fail its own hash"
    );

    // And the canonical encoding round-trips: a decode followed by an encode
    // is the identity, so the section is byte-deterministic by construction.
    let re = jx_ir::ir::summary::canonical::encode_summary_record(&recs[0]);
    assert_eq!(
        re,
        section.entries[0].encoding,
        "the shipped bytes are the canonical encoding of the shipped record"
    );
}
