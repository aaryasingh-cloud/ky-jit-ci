//! DWARF debug info for Cranelift-emitted native code.
//!
//! Cranelift 0.122 has no DWARF emitter of its own: `cranelift-object` writes
//! code and data only, and `cranelift-codegen`'s `dbg` module is log tracing.
//! So the line table is hand-emitted in
//! [`jx_ir::backend::cranelift::debug`], from the source-location ranges the
//! compiler reports for the `SourceLoc` tags the builder attaches.
//!
//! ## What this suite establishes
//!
//! 1. **A block→line map becomes correct `.debug_line` rows.** Every row the
//!    emitted object carries names a line that was mapped, and the loop
//!    header, loop body and exit of a known program each land on the line
//!    they are written on.
//! 2. **The reader is independent.** [`dwarf_line_table`] parses the emitted
//!    bytes without asking the emitter what they meant, so a malformed table
//!    fails here instead of in a debugger. Where `llvm-dwarfdump` is
//!    installed it is used as a second, external opinion.
//! 3. **Debug info cannot change the deployed image.** The debug sections are
//!    not `SHF_ALLOC`, so the flat image linked from an object with debug
//!    info is byte-identical to the one linked from the same object without
//!    it — and the code still runs, linked and installed, under `env -i`.
//! 4. **It is deterministic.** Two emits of the same program are
//!    byte-identical, debug sections included.
//! 5. **The derivation reads the lowering's own side tables**, and a body
//!    with no recorded line gets no row rather than an invented one.
//! 6. **Both backends name the same lines.** The same source, lowered once
//!    and emitted through both backends, produces line tables that agree on
//!    every line — which is the property that makes a debugger's answer
//!    independent of which backend compiled the unit.
//!
//! ## What it does not establish, and why
//!
//! The last hop of "MSSA inst → bytecode `Pc` → flat index → source line" is
//! only as fine as the spans the AST carries, and the AST records a
//! `SourceSpan` on callables only. So a real lowering yields one line per
//! function *body*: every block of a body maps to the line its
//! `function`/`class` keyword sits on, and a top-level body maps to no line
//! at all. Distinct per-statement lines — header 3, body 4, exit 6 — are a
//! `src/lower/` change, not a debug-emitter one; until it lands the emitter
//! produces the coarsest TRUE line. The multi-line case is carried by the
//! fixture tests below, which prove a map that *does* distinguish those lines
//! reaches DWARF faithfully.
//!
//! Feature-gated on `cranelift-backend` (a default feature). The cross-backend
//! differential test additionally needs `llvm-backend`, and is skipped when
//! it is off.

#![cfg(feature = "cranelift-backend")]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use jx_ir::backend::cranelift::debug::{
    dwarf_file_table, dwarf_line_table, dwarf_lookup_line, named_lines, source_line_map,
    source_line_map_for_lowered, DwarfRow, SourceLineMap, SourceLocation,
};
use jx_ir::backend::cranelift::emit::{extract_text_and_symbol, symbol_sizes, CraneliftEmitter};
use jx_ir::backend::cranelift::gc::{elf_gc_section, elf_sections};
use jx_ir::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use jx_ir::backend::cranelift::CraneliftBuilder;
use jx_ir::backend::mssa::{
    ConstImm, CmpOp, MInstId, MOp, MType, MValueId, MssaBuilder, MssaFunction,
};
use jx_ir::ir::pcssa::ids::{EdgeId, InstId};
use jx_ir::lower::bytecode_to_pcssa::build_view;
use jx_ir::lower::BytecodeLowerer;
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc};
use jx_ir::vm::helpers::decode_fn_meta;
use jx_ir::vm::opcodes::Instr;

/// Scratch root. Everything this suite writes lives under the approved
/// per-task scratch directory.
const SCRATCH: &str = "/tmp/opencode/metal-cl-dwarf/tests";

/// The source file name recorded in the debug info. A bare name keeps the
/// emitted bytes free of the build directory, which is what makes two emits
/// on two machines comparable.
const SOURCE_NAME: &str = "shape.js";

/// The file index every location is recorded against: the unit has exactly
/// one file entry, so it is file 1.
const FILE_INDEX: u32 = 1;

/// The optimization level every emit uses.
///
/// `Aggressive` is the level the M3 gate measures, and it is the level that
/// would delete or merge a block whose line then vanished from the table —
/// so the tests below are written against what survives it, not against what
/// the unoptimized IR contained.
const OPT: CraneliftOptLevel = CraneliftOptLevel::Aggressive;

// ---------------------------------------------------------------------------
// The program the fixture models
// ---------------------------------------------------------------------------

/// A float accumulator and an integer index, summed in a loop — the program
/// [`loop_fixture`] models:
///
/// ```text
/// let sum = 0.0;
/// let i = 0;
/// while (i < 10) {
///   sum = sum + 1.5;
///   i = i + 1;
/// }
/// sum;
/// ```
///
/// The line of every statement is asserted against, so the numbering below is
/// load-bearing — do not reflow it without renumbering the assertions.
///
/// Line of `let sum = 0.0;`.
const ENTRY_LINE: u32 = 1;
/// Line of the `while` header.
const HEADER_LINE: u32 = 3;
/// Line of `sum = sum + 1.5;` — the first statement of the loop body.
const BODY_LINE: u32 = 4;
/// Line of the final `sum;`.
const EXIT_LINE: u32 = 6;

/// Every line the fixture's block map assigns. A `.debug_line` row naming
/// anything else is a fabricated line.
const MAPPED_LINES: [u32; 4] = [ENTRY_LINE, HEADER_LINE, BODY_LINE, EXIT_LINE];

/// What the fixture's loop returns for a bound of 10: `1.5 * 10`.
///
/// The shim in the standalone test calls the function with this bound and
/// prints the result, so the number is the end-to-end answer the linked
/// image has to produce.
const FIXTURE_OUTPUT: &str = "15.000000";

/// A program the artifact driver admits, and what its artifact prints.
///
/// The work sits inside a callable, because that is the only shape a real
/// lowering can produce lines for at all: the AST records a `SourceSpan` on
/// callables only, so the `function` keyword's line is the one line a body
/// records. The line numbering is load-bearing — [`ARTIFACT_FN_LINE`] is
/// asserted against, and it is not line 1 so a defaulted line cannot pass for
/// a recorded one.
const ARTIFACT_SRC: &str = "\
// The counter loop, inside a callable the artifact driver admits.
function step(x) {
  return x + 1.0;
}
let s = 0.0;
let i = 0;
while (i < 5) {
  s = step(s);
  i = i + 1;
}
s;
";
/// Line of `function step(x) {` — the only line the real lowering records for
/// that body.
const ARTIFACT_FN_LINE: u32 = 2;

/// The display name the lowering gives the callable in [`ARTIFACT_SRC`], as
/// `decode_fn_meta` reports it.
const ARTIFACT_FN_NAME: &str = "step";

/// A guarded body: two protected regions in sequence, so the function has
/// several basic blocks and several annotated instructions while every value
/// it moves stays a tagged pointer.
///
/// The shape is chosen for what the *emitter* can be driven with, not for what
/// the driver admits: a conditional branch on a boxed value is the one thing
/// the builders refuse, so a `while`/`if` body cannot reach `.debug_line`
/// through this path at all. Exception handlers split blocks without a
/// conditional branch, which is what makes a multi-block real lowering
/// reachable here.
///
/// The line numbering is load-bearing — [`FN_LINE`] is asserted against, and
/// it is deliberately not line 1 so a defaulted line cannot pass for a
/// recorded one.
const FN_GUARD_SRC: &str = "\
// The guarded counter: two protected regions, so the body has several blocks.
function guarded(x) {
  try {
    x = x + 1.0;
  } catch (a) {
    x = 0.0;
  }
  try {
    x = x + 2.0;
  } catch (b) {
    x = 1.0;
  }
  return x;
}
guarded(10.0);
";

/// Line of `function guarded(x) {` — the only line the real lowering
/// records for that body.
const FN_LINE: u32 = 2;

/// The display name the lowering gives the function, as `decode_fn_meta`
/// reports it.
const FN_NAME: &str = "guarded";

// ---------------------------------------------------------------------------
// Fixture: the MSSA the Cranelift builder lowers for the program above
// ---------------------------------------------------------------------------

/// The f64-accumulator loop with an integer index: the shape
/// `tests/metal_continuation.rs` proves the builders lower, carrying the
/// block structure of the program above — entry, loop header, loop body,
/// exit.
///
/// The loop bound is a parameter, not a constant: a constant bound lets the
/// optimizer fold the whole loop away and take the header and body lines with
/// it, which would make the emission test vacuous.
///
/// Returns the function and the source line of each of its blocks. The line
/// map is the *input* under test (does a block→line map reach DWARF
/// faithfully?), which is why it is built here beside the function it models
/// rather than derived from it: the real-path tests below derive a map from a
/// real lowering, and that map cannot distinguish these four lines (see the
/// module docs). This fixture is what proves the emitter faithful to a map
/// that does.
fn loop_fixture() -> (MssaFunction, SourceLineMap) {
    let mut f = MssaFunction::new(MType::F64);
    // The loop bound, as a parameter: `while (i < n)`.
    f.params.push((MValueId(0), MType::I64));
    let b0 = f.entry; // `let sum = 0.0;` / `let i = 0;`  -> ENTRY_LINE
    let b1 = f.add_block(); // `while (i < n)`            -> HEADER_LINE
    let b2 = f.add_block(); // `sum = sum + 1.5;`          -> BODY_LINE
    let b3 = f.add_block(); // `sum;`                      -> EXIT_LINE

    // Entry: the two `let`s and the loop's constants.
    f.add_inst_at(
        b0,
        MInstId(100),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(0) },
        MType::I64,
    );
    f.add_inst_at(
        b0,
        MInstId(101),
        MOp::Const { ty: MType::F64, imm: ConstImm::Float(0.0f64.to_bits()) },
        MType::F64,
    );
    f.add_inst_at(
        b0,
        MInstId(102),
        MOp::Const { ty: MType::F64, imm: ConstImm::Float(1.5f64.to_bits()) },
        MType::F64,
    );
    f.add_inst_at(
        b0,
        MInstId(104),
        MOp::Const { ty: MType::I64, imm: ConstImm::Int(1) },
        MType::I64,
    );
    f.add_inst_at(b0, MInstId(105), MOp::Jump { target: b1 }, MType::Void);

    // Header: the two phis and the loop test.
    let mut ops_i = BTreeMap::new();
    ops_i.insert(EdgeId(0), (b0, MValueId(100)));
    ops_i.insert(EdgeId(1), (b2, MValueId(111)));
    f.add_inst_at(b1, MInstId(106), MOp::Phi { block: b1, operands: ops_i }, MType::I64);

    let mut ops_sum = BTreeMap::new();
    ops_sum.insert(EdgeId(0), (b0, MValueId(101)));
    ops_sum.insert(EdgeId(1), (b2, MValueId(110)));
    f.add_inst_at(b1, MInstId(107), MOp::Phi { block: b1, operands: ops_sum }, MType::F64);

    f.add_inst_at(
        b1,
        MInstId(108),
        MOp::ICmp { op: CmpOp::Lt, ty: MType::I64, a: MValueId(106), b: MValueId(0) },
        MType::I8,
    );
    f.add_inst_at(b1, MInstId(109), MOp::Br { cond: MValueId(108), then: b2, els: b3 }, MType::Void);

    // Body: `sum = sum + 1.5; i = i + 1;`
    f.add_inst_at(
        b2,
        MInstId(110),
        MOp::FAdd { ty: MType::F64, a: MValueId(107), b: MValueId(102) },
        MType::F64,
    );
    f.add_inst_at(
        b2,
        MInstId(111),
        MOp::Add { ty: MType::I64, a: MValueId(106), b: MValueId(104) },
        MType::I64,
    );
    f.add_inst_at(b2, MInstId(112), MOp::Jump { target: b1 }, MType::Void);

    // Exit: `sum;`
    f.add_inst_at(b3, MInstId(113), MOp::Ret { val: Some(MValueId(107)) }, MType::Void);

    let mut lines = SourceLineMap::new();
    lines.insert(b0, SourceLocation { file: FILE_INDEX, line: ENTRY_LINE, column: 0 });
    lines.insert(b1, SourceLocation { file: FILE_INDEX, line: HEADER_LINE, column: 0 });
    lines.insert(b2, SourceLocation { file: FILE_INDEX, line: BODY_LINE, column: 0 });
    lines.insert(b3, SourceLocation { file: FILE_INDEX, line: EXIT_LINE, column: 0 });
    (f, lines)
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// The object-file symbol name of a function: `jx_func_<entry block id>`.
fn symbol_of(mssa: &MssaFunction) -> String {
    format!("jx_func_{}", mssa.entry.0)
}

/// Build the Cranelift function, attach the block→line map as source
/// locations, verify, and emit the relocatable object — reporting how many
/// instructions were annotated.
///
/// The count is returned rather than asserted so the no-provenance case can
/// be emitted too: a function whose blocks have no recorded line must still
/// produce a valid object, just one that names no line.
fn emit_debug(mssa: &MssaFunction, lines: &SourceLineMap) -> (Vec<u8>, usize) {
    // The block→line map is attached *before* the function is built: the
    // builder reads it while tagging instructions, not afterwards.
    let mut builder = CraneliftBuilder::new("jx_cl_debug").with_source_lines(vec![lines.clone()]);
    builder.build_function(mssa).expect("build");
    let annotated = builder.annotated_instruction_count();
    let pipeline = CraneliftPipeline::new(OPT).expect("pipeline");
    let isa = pipeline.isa().expect("isa");
    builder.verify_with(&*isa).expect("cranelift verifier");
    builder
        .verify_machine_map_coverage(mssa)
        .expect("C4 machine-map coverage");
    let emitter = CraneliftEmitter::new(isa, "jx_cl_debug").expect("emitter");
    let object = emitter
        .with_debug_info(SOURCE_NAME)
        .compile(&builder, mssa)
        .expect("emit object")
        .code;
    (object, annotated)
}

/// [`emit_debug`] for the cases where a line table is expected to exist.
fn emit_with_dwarf(mssa: &MssaFunction, lines: &SourceLineMap) -> Vec<u8> {
    let (object, annotated) = emit_debug(mssa, lines);
    assert!(
        annotated > 0,
        "no instruction was annotated, so no line table can be emitted"
    );
    object
}

/// [`emit_with_dwarf`] with the entry symbol exported.
///
/// `Linkage::Local` — what [`emit_with_dwarf`] uses — is invisible across
/// object files, so a shim in another translation unit cannot call it.
/// Exporting the entry is what the artifact path does for exactly this
/// reason, and it changes the linkage attribute only: the code bytes, the
/// relocations and the debug sections are the same either way.
fn emit_exported_with_dwarf(mssa: &MssaFunction, lines: &SourceLineMap) -> Vec<u8> {
    let mut builder = CraneliftBuilder::new("jx_cl_debug").with_source_lines(vec![lines.clone()]);
    builder.build_function(mssa).expect("build");
    let pipeline = CraneliftPipeline::new(OPT).expect("pipeline");
    let isa = pipeline.isa().expect("isa");
    builder.verify_with(&*isa).expect("cranelift verifier");
    let emitter = CraneliftEmitter::new(isa, "jx_cl_debug").expect("emitter");
    emitter
        .with_debug_info(SOURCE_NAME)
        .compile_exported(&builder, mssa)
        .expect("emit object")
        .code
}

/// The same object with no source locations attached, for the comparisons
/// that need a debug-free baseline.
fn emit_without_dwarf(mssa: &MssaFunction) -> Vec<u8> {
    let mut builder = CraneliftBuilder::new("jx_cl_nodebug");
    builder.build_function(mssa).expect("build");
    let pipeline = CraneliftPipeline::new(OPT).expect("pipeline");
    let isa = pipeline.isa().expect("isa");
    builder.verify_with(&*isa).expect("cranelift verifier");
    let emitter = CraneliftEmitter::new(isa, "jx_cl_nodebug").expect("emitter");
    emitter.compile(&builder, mssa).expect("emit object").code
}

/// `(st_value, st_size)` of `name` in the object's `.symtab`.
///
/// `extract_text_and_symbol` is used rather than a local ELF walk so the
/// assertion reads the symbol the way the linker does.
fn elf_symbol(object: &[u8], name: &str) -> Option<(u64, u64)> {
    let (_, value) = extract_text_and_symbol(object, name).ok()?;
    let size = symbol_sizes(object).ok()?.get(name).copied()?;
    Some((value, size))
}

fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(SCRATCH).join(tag);
    fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("create scratch `{}`: {e}", dir.display()));
    dir
}

fn run(cmd: &str, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(cmd)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("spawn `{cmd}`: {e}"));
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Run `cmd` with an empty environment, the way a service would.
fn run_clean_env(cmd: &str, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(cmd)
        .args(args)
        .env_clear()
        .output()
        .unwrap_or_else(|e| panic!("spawn `{cmd}`: {e}"));
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Run `cmd` inside `dir` with relative arguments.
///
/// The working directory is part of the contract: a linker records the
/// translation unit's name as given on its command line, so the names here
/// must be the fixed ones rather than paths through a scratch directory.
fn run_in(dir: &Path, cmd: &str, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(cmd)
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap_or_else(|e| panic!("spawn `{cmd}` in `{}`: {e}", dir.display()));
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// `llvm-dwarfdump` under whatever name this image ships it.
fn dwarfdump() -> Option<&'static str> {
    for candidate in [
        "llvm-dwarfdump-21",
        "llvm-dwarfdump-20",
        "llvm-dwarfdump-19",
        "llvm-dwarfdump",
    ] {
        if Command::new(candidate)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Some(candidate);
        }
    }
    None
}

/// One past the last byte the line table describes: the address of its
/// end-sequence row.
///
/// A lookup at or beyond it must find no line. The compiler's epilogue sits
/// between the last row and the end of the function, and it has no source
/// location — stretching the last row over it would be inventing one.
fn table_end(rows: &[DwarfRow]) -> u64 {
    rows.iter()
        .rev()
        .find(|r| r.end_sequence)
        .map(|r| r.address)
        .unwrap_or(0)
}

/// [`table_end`] for the LLVM reader's rows.
fn llvm_table_end(rows: &[jx_ir::backend::llvm::debug::DwarfRow]) -> u64 {
    rows.iter()
        .rev()
        .find(|r| r.end_sequence)
        .map(|r| r.address)
        .unwrap_or(0)
}

/// Total size of the `.debug_*` sections, which is what debug info costs.
fn debug_section_bytes(object: &[u8]) -> u64 {
    elf_sections(object)
        .unwrap_or_default()
        .into_iter()
        .filter(|s| s.name.starts_with(".debug"))
        .map(|s| s.size as u64)
        .sum()
}

/// Total size of the allocated sections — the bytes that actually load.
fn allocated_bytes(object: &[u8]) -> u64 {
    elf_sections(object)
        .expect("sections")
        .into_iter()
        .filter(|s| s.flags & 0x2 != 0)
        .map(|s| s.size as u64)
        .sum()
}

/// The lines an `llvm-dwarfdump --debug-line` run reports, in its own order.
///
/// Parsed from the tool's output rather than from the object, so the two
/// readers being compared are genuinely independent.
fn dwarfdump_lines(dump: &str, path: &Path) -> Vec<u32> {
    let (code, stdout, stderr) = run(dump, &["--debug-line", path.to_str().unwrap()]);
    assert_eq!(code, Some(0), "{dump} failed: {stderr}");
    stdout
        .lines()
        .filter_map(|l| {
            let mut fields = l.split_whitespace();
            if !fields.next()?.starts_with("0x") {
                return None;
            }
            fields.next()?.parse::<u32>().ok()
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. A block→line map becomes correct `.debug_line` rows
// ---------------------------------------------------------------------------

#[test]
fn a_block_line_map_becomes_correct_debug_line_rows() {
    let (mssa, lines) = loop_fixture();
    let object = emit_with_dwarf(&mssa, &lines);

    let rows = dwarf_line_table(&object).expect("the emitted object carries a line table");

    // Every row names a line that was mapped. A row naming anything else is a
    // fabricated line, which is the one failure mode that makes debug info
    // worse than none.
    let named = named_lines(&rows);
    assert!(
        !named.is_empty(),
        "the line table names no line at all: {rows:?}"
    );
    for line in &named {
        assert!(
            MAPPED_LINES.contains(line),
            "the line table names line {line}, which was never mapped (mapped: {MAPPED_LINES:?})"
        );
    }

    // The loop survives optimization as a loop, so its header and body are
    // still distinct blocks with distinct lines. The entry block is merged
    // into the header by the optimizer (its only content is constants and an
    // unconditional jump), so `ENTRY_LINE` may or may not appear as its own
    // row — that is the optimizer's business, not the debug info's.
    for required in [HEADER_LINE, BODY_LINE, EXIT_LINE] {
        assert!(
            named.contains(&required),
            "no row maps to line {required}; lines present: {named:?}"
        );
    }

    // The function's first instruction that carries provenance maps to a
    // mapped line, and its last byte maps to the line the function returns
    // from. A debugger stopped anywhere in the function therefore lands on a
    // real statement.
    //
    // The bytes before the first row are the compiler's own prologue — frame
    // setup and a stack check, which Cranelift emits with the default source
    // location. They carry no row, and that is the honest answer: there is no
    // JavaScript statement a `push rbp` came from. Asserting a line for them
    // would be inventing one.
    let symbol = symbol_of(&mssa);
    let (entry, _size) =
        elf_symbol(&object, &symbol).unwrap_or_else(|| panic!("the object defines {symbol}"));
    let first = rows
        .iter()
        .find(|r| !r.end_sequence)
        .expect("the table has a row naming a line");
    assert!(
        first.address >= entry,
        "the first row at {:#x} is before the function at {entry:#x}",
        first.address
    );
    assert!(
        MAPPED_LINES.contains(&first.line),
        "the first row maps to line {}, which was never mapped",
        first.line
    );
    assert!(
        dwarf_lookup_line(&object, first.address).is_some(),
        "no line covers the first row's own address"
    );
    // Every row's own address resolves back to that row's line, which is the
    // property a debugger actually relies on: stop at an address, get the
    // statement that produced the instruction there.
    for row in rows.iter().filter(|r| !r.end_sequence) {
        let found = dwarf_lookup_line(&object, row.address)
            .unwrap_or_else(|| panic!("no line covers the row at {:#x}", row.address));
        assert_eq!(
            found.line, row.line,
            "the row at {:#x} names line {} but a lookup there returns line {}",
            row.address, row.line, found.line
        );
    }

    // The last byte the table covers maps to a mapped line. Which one depends
    // on the block layout the optimizer chose — Cranelift is free to put the
    // exit block before the loop body — so the assertion is that it is a
    // real line, not that it is a particular one.
    let last = dwarf_lookup_line(&object, table_end(&rows).saturating_sub(1))
        .unwrap_or_else(|| panic!("no line covers the table's last byte"));
    assert!(
        MAPPED_LINES.contains(&last.line),
        "the table's last byte maps to line {}, which was never mapped",
        last.line
    );

    // And past the table there is honestly no line, rather than the last
    // row's line repeated forever: the bytes after it are the compiler's
    // epilogue, which has no source location either.
    assert!(
        dwarf_lookup_line(&object, table_end(&rows)).is_none(),
        "an address past the table still resolves to a line"
    );

    // And the rows are ordered by address, as a line program must be: a
    // debugger walks them in order.
    let mut previous = 0u64;
    for row in &rows {
        assert!(
            row.address >= previous,
            "the line table is not address-ordered at {:#x}",
            row.address
        );
        previous = row.address;
    }

    // The file table names the file the emitter was told about, and the
    // directory it is recorded against is the fixed `.` rather than the build
    // directory — otherwise two emits on two machines would differ.
    let files = dwarf_file_table(&object).expect("the object carries a file table");
    assert_eq!(
        files,
        vec![(SOURCE_NAME.to_string(), 1u64)],
        "the file table is not the one entry the emitter was given"
    );
}

// ---------------------------------------------------------------------------
// 2. The reader is independent — and agrees with an external tool
// ---------------------------------------------------------------------------

#[test]
fn an_external_dwarfdump_agrees_with_the_in_crate_reader() {
    let Some(dump) = dwarfdump() else {
        eprintln!("skipping: no llvm-dwarfdump on PATH");
        return;
    };
    let (mssa, lines) = loop_fixture();
    let object = emit_with_dwarf(&mssa, &lines);
    let dir = scratch("dwarfdump");
    let path = dir.join("shape.o");
    fs::write(&path, &object).expect("write object");

    // The external dump names the same file and the same body line.
    let stdout = {
        let (code, stdout, stderr) = run(dump, &["--debug-line", path.to_str().unwrap()]);
        assert_eq!(code, Some(0), "{dump} failed: {stderr}");
        stdout
    };
    assert!(
        stdout.contains(SOURCE_NAME),
        "{dump} did not name {SOURCE_NAME}: {stdout}"
    );
    assert!(
        stdout
            .lines()
            .any(|l| l.split_whitespace().any(|f| f == BODY_LINE.to_string())),
        "{dump} reported no row for line {BODY_LINE}: {stdout}"
    );

    // And every row the in-crate reader reports is a row the external tool
    // reports too — the strongest agreement available without trusting either
    // implementation alone.
    let external_lines = dwarfdump_lines(dump, &path);
    let rows = dwarf_line_table(&object).expect("line table");
    for row in &rows {
        if row.end_sequence {
            continue;
        }
        assert!(
            external_lines.contains(&row.line),
            "row at {:#x} names line {}, which {dump} does not report",
            row.address,
            row.line
        );
    }

    // And the same agreement for a real lowering: the one line the bytecode
    // lowerer records for a callable body is the one line the external tool
    // reports, and it reports no other.
    let (mssa, lines, _) = real_lowering_lines();
    let object = emit_with_dwarf(&mssa, &lines);
    let path = dir.join("real.o");
    fs::write(&path, &object).expect("write object");
    let external_lines = dwarfdump_lines(dump, &path);
    let rows = dwarf_line_table(&object).expect("line table");
    for row in &rows {
        if row.end_sequence || row.line == 0 {
            continue;
        }
        assert_eq!(row.line, FN_LINE, "a real lowering named line {}", row.line);
        assert!(
            external_lines.contains(&row.line),
            "{dump} does not report line {} for the real lowering",
            row.line
        );
    }
}

#[test]
fn the_reader_reports_a_missing_line_section_rather_than_inventing_one() {
    let (mssa, _) = loop_fixture();
    let object = emit_without_dwarf(&mssa);
    let names: Vec<String> = elf_sections(&object)
        .expect("sections")
        .into_iter()
        .map(|s| s.name)
        .collect();
    assert!(
        !names.iter().any(|n| n == ".debug_line"),
        "an object built without debug info must not carry a line table"
    );
    assert!(
        dwarf_line_table(&object).is_err(),
        "the reader must refuse an object with no .debug_line"
    );
}

// ---------------------------------------------------------------------------
// 3. Debug info cannot change the deployed image
// ---------------------------------------------------------------------------

#[test]
fn debug_sections_do_not_break_the_object_or_the_deployed_image() {
    let (mssa, lines) = loop_fixture();
    let with = emit_with_dwarf(&mssa, &lines);
    let without = emit_without_dwarf(&mssa);

    // The debug sections exist and are not allocated, so they cannot widen
    // the loaded image or move a single byte of code.
    let sections = elf_sections(&with).expect("sections");
    let names: Vec<&str> = sections.iter().map(|s| s.name.as_str()).collect();
    for required in [".debug_line", ".debug_info", ".debug_abbrev"] {
        assert!(
            names.contains(&required),
            "the object is missing {required}; sections: {names:?}"
        );
    }
    for section in &sections {
        if section.name.starts_with(".debug") {
            assert_eq!(
                section.flags & 0x2,
                0,
                "{} is SHF_ALLOC — debug info must not be loaded",
                section.name
            );
        }
    }

    // The flat-image linker still links it, and the image it produces is
    // byte-identical to the one produced from the same object without debug
    // info. This is the property that matters for deployment: debug info is
    // not merely *allowed* beside the code, it is provably inert.
    let symbol = symbol_of(&mssa);
    let linked_with = jx_ir::backend::cranelift::emit::link_text_image(&with, &symbol)
        .expect("an object with debug sections links");
    let linked_without = jx_ir::backend::cranelift::emit::link_text_image(&without, &symbol)
        .expect("the baseline object links");
    assert_eq!(
        linked_with.image, linked_without.image,
        "debug info changed the deployed image"
    );
    assert_eq!(
        linked_with.entry, linked_without.entry,
        "debug info moved the entry point"
    );
    // The image is the allocated sections, laid out: every byte of it is code
    // or data that loads, and the entry point is inside it.
    assert!(
        linked_with.image.len() as u64 >= allocated_bytes(&with),
        "the linked image is smaller than the sections it lays out"
    );
    assert!(
        (linked_with.entry as usize) < linked_with.image.len(),
        "the entry point is outside the image"
    );

    // And the object still links into a real executable with a real linker,
    // which then runs with an empty environment and prints the loop's
    // answer. Debug work must not be able to break execution, and the only
    // way to know that is to run the code.
    //
    // The shim is written beside the object and both are named relatively,
    // with the linker run in that directory: `cc` records the translation
    // unit's name as an `STT_FILE` symbol, so an absolute path would put a
    // process-local string into the linked image.
    let dir = scratch("standalone");
    let exported = emit_exported_with_dwarf(&mssa, &lines);
    fs::write(dir.join("shape.o"), &exported).expect("write object");
    fs::write(
        dir.join("shim.c"),
        "extern double jx_func_0(long n);\n\n#include <stdio.h>\n\nint main(void) {\n  printf(\"%f\\n\", jx_func_0(10));\n  return 0;\n}\n",
    )
    .expect("write shim");
    let (code, _, stderr) = run_in(&dir, "cc", &["-O2", "-o", "shape", "shim.c", "shape.o"]);
    assert_eq!(code, Some(0), "the object with debug sections did not link: {stderr}");

    let (code, stdout, stderr) = run_clean_env(dir.join("shape").to_str().unwrap(), &[]);
    assert_eq!(code, Some(0), "the linked image did not run: {stderr}");
    assert_eq!(
        stdout.trim(),
        FIXTURE_OUTPUT,
        "the linked image printed {stdout:?}"
    );
}

#[test]
fn debug_info_costs_a_bounded_number_of_bytes() {
    let (mssa, lines) = loop_fixture();
    let with = emit_with_dwarf(&mssa, &lines);
    let without = emit_without_dwarf(&mssa);

    let debug_bytes = debug_section_bytes(&with);
    assert!(debug_bytes > 0, "no debug sections were emitted at all");

    // Debug info for one small function is metadata, not code. If it ever
    // grows past a small multiple of the object it describes, something is
    // emitting per-instruction records instead of a line table.
    let ratio = debug_bytes as f64 / without.len() as f64;
    assert!(
        ratio < 4.0,
        "debug info is {debug_bytes} bytes against a {n}-byte object ({ratio:.2}x) — \
         that is not a line table",
        n = without.len()
    );

    // The code itself is untouched: the allocated sections are the same size
    // with and without debug info.
    assert_eq!(
        allocated_bytes(&with),
        allocated_bytes(&without),
        "debug info changed the size of the loaded image"
    );

    // And the GC stack map section the artifact path reads is unaffected, so
    // a loader that keeps non-allocatable sections gains metadata only.
    assert_eq!(
        elf_gc_section(&with).is_ok(),
        elf_gc_section(&without).is_ok(),
        "debug info changed whether the GC section parses"
    );

    eprintln!(
        "object without debug info: {n0} bytes; with: {n1} bytes \
         (.debug_* = {debug_bytes} bytes, {ratio:.2}x)",
        n0 = without.len(),
        n1 = with.len(),
    );
}

// ---------------------------------------------------------------------------
// 4. It is deterministic
// ---------------------------------------------------------------------------

#[test]
fn two_emits_are_byte_identical_debug_sections_included() {
    let (mssa, lines) = loop_fixture();
    let first = emit_with_dwarf(&mssa, &lines);
    let second = emit_with_dwarf(&mssa, &lines);
    assert_eq!(first.len(), second.len(), "the two objects differ in size");
    assert!(
        first == second,
        "two emits of the same program are not byte-identical"
    );

    // The comparison is only meaningful if the debug sections are actually
    // present in the bytes being compared.
    assert!(debug_section_bytes(&first) > 0);

    // And the line tables agree row for row, not just byte for byte.
    let a = dwarf_line_table(&first).expect("first line table");
    let b = dwarf_line_table(&second).expect("second line table");
    assert_eq!(a, b, "the two line tables differ");
}

// ---------------------------------------------------------------------------
// 5. The derivation reads the lowering's own side tables
// ---------------------------------------------------------------------------

/// A hand-built, verified one-block bytecode function — the shape
/// `tests/verify/bytecode_to_pcssa.rs` uses — whose `src_map` records lines.
///
/// Flat index 0 and 1 are on line 7; the `Add` at flat 2 and the `Ret` at
/// flat 3 are on line 9. The map is compressed: an index with no entry of its
/// own inherits the last entry at or before it.
fn module_with_src_map(src_map: Vec<(u32, u32)>) -> BytecodeModule {
    let instrs = vec![
        Instr::Const { dst: 0, k: 0 },
        Instr::Const { dst: 1, k: 1 },
        Instr::Add { dst: 2, a: 0, b: 1 },
        Instr::Ret { val: 2 },
    ];
    let markers = required_markers(&instrs);
    let f = BytecodeFunction {
        name: "<main>".to_string(),
        param_count: 0,
        register_count: 4,
        constants: vec![Constant::Int(1), Constant::Int(2)],
        blocks: vec![Block { instrs }],
        handlers: Vec::new(),
        markers,
        src_map,
    };
    BytecodeModule::new(vec![f], 0)
}

/// The markers the VM verifier requires for `instrs`, derived from the
/// opcode's own predicates — the same derivation
/// `tests/verify/bytecode_to_pcssa.rs` uses, so the fixture stays correct if
/// the predicate lists move.
fn required_markers(instrs: &[Instr]) -> Vec<Marker> {
    let mut out = Vec::new();
    for (oi, ins) in instrs.iter().enumerate() {
        let op = ins.opcode();
        if op.may_allocate() {
            out.push(Marker { pc: Pc::new(0, oi as u32), kind: MarkerKind::Alloc });
        }
        if op.may_call() {
            out.push(Marker { pc: Pc::new(0, oi as u32), kind: MarkerKind::Call });
        }
        if op.is_safepoint() {
            out.push(Marker { pc: Pc::new(0, oi as u32), kind: MarkerKind::Safepoint });
        }
    }
    out
}

#[test]
fn the_source_line_map_is_derived_from_the_lowerings_side_tables() {
    let src_map = vec![(0u32, 7u32), (2, 9)];
    let module = module_with_src_map(src_map.clone());
    let lowered = build_view(&module, module.entry).expect("a verified module lowers");
    let mssa = MssaBuilder::lower_function(&lowered.view);

    // The side tables are real: the lowering recorded a bytecode PC and a
    // flat index for the instructions it lowered.
    assert!(
        !lowered.bytecode_pc.is_empty(),
        "the lowering recorded no bytecode PCs"
    );
    assert_eq!(
        lowered.bytecode_pc.len(),
        lowered.flat_index.len(),
        "every instruction with a bytecode PC must have a flat index"
    );

    let lines = source_line_map(&mssa, &lowered.bytecode_pc, &lowered.flat_index, &src_map, FILE_INDEX);

    // One block, and its line is the line of its first instruction that has
    // provenance — flat 0, which the map puts on line 7.
    assert_eq!(lines.len(), 1, "one block, one line");
    let entry = mssa.entry;
    let location = lines.get(entry).expect("the entry block has provenance");
    assert_eq!(location.line, 7, "the block's line is the line of its first instruction");
    assert_eq!(location.file, FILE_INDEX);

    // Recomputed here from the raw side tables, so the assertion does not lean
    // on the code under test.
    let expected = mssa.blocks[&entry].iter().find_map(|&inst| {
        let id = InstId(inst.0);
        if !lowered.bytecode_pc.contains_key(&id) {
            return None;
        }
        let flat = *lowered.flat_index.get(&id)?;
        src_map
            .iter()
            .filter(|&&(idx, _)| idx <= flat)
            .max_by_key(|&&(idx, _)| idx)
            .map(|&(_, line)| line)
    });
    assert_eq!(
        Some(location.line),
        expected,
        "the derived line disagrees with the side tables"
    );
}

#[test]
fn a_block_with_no_source_map_is_given_no_line_rather_than_an_invented_one() {
    // The same verified module with an empty `src_map`: there is provenance
    // (the side tables are populated) but nothing to map it to.
    let module = module_with_src_map(Vec::new());
    let lowered = build_view(&module, module.entry).expect("a verified module lowers");
    let mssa = MssaBuilder::lower_function(&lowered.view);

    assert!(
        !lowered.bytecode_pc.is_empty(),
        "the fixture must have provenance for this test to mean anything"
    );
    let lines = source_line_map(&mssa, &lowered.bytecode_pc, &lowered.flat_index, &[], FILE_INDEX);
    assert!(
        lines.is_empty(),
        "a bytecode function with no source map must not be given invented lines"
    );
}

/// Parse and lower [`FN_GUARD_SRC`] the way the Metal path does: real parser,
/// real bytecode lowerer. Returns the module and the index of the guarded
/// function in it.
fn real_lowering() -> (BytecodeModule, u32) {
    let program = jx_ir::frontend::parse(FN_GUARD_SRC).expect("parse");
    let module = BytecodeLowerer::lower_program(&program)
        .expect("lower to bytecode")
        .module;
    let idx = module
        .functions
        .iter()
        .position(|f| decode_fn_meta(&f.name).is_some_and(|(display, ..)| display == FN_NAME))
        .unwrap_or_else(|| panic!("the lowering produced no `{FN_NAME}` function"));
    (module, idx as u32)
}

/// The MSSA and the derived block→line map for the guarded function, lowered
/// for real.
fn real_lowering_lines() -> (MssaFunction, SourceLineMap, Vec<(u32, u32)>) {
    let (module, fn_idx) = real_lowering();
    let src_map = module.functions[fn_idx as usize].src_map.clone();
    let lowered = build_view(&module, fn_idx).expect("a verified module lowers");
    let mssa = MssaBuilder::lower_function(&lowered.view);
    let lines = source_line_map_for_lowered(&mssa, &lowered, &src_map, FILE_INDEX);
    (mssa, lines, src_map)
}

#[test]
fn the_real_lowering_records_source_lines() {
    let (module, fn_idx) = real_lowering();
    let entry = module.entry;
    let main_src_map = module.functions[entry as usize].src_map.clone();
    let src_map = module.functions[fn_idx as usize].src_map.clone();

    // `<main>` has no span of its own, so it records nothing. That is the
    // case where the machinery must refuse rather than invent, and it is
    // still pinned here — the producer that landed covers callables only.
    assert!(
        main_src_map.is_empty(),
        "<main> has no span, so it records no line: {main_src_map:?}"
    );

    // A callable body does have a span, and the map is populated: one entry,
    // at flat index 0, naming the line the `function` keyword sits on. A
    // body's line never changes while it is lowered, so the compressed table
    // is exactly this — and `line_at_flat_index`'s "last entry at or before"
    // rule then resolves every instruction of the body to it.
    assert_eq!(
        src_map,
        vec![(0, FN_LINE)],
        "the body's source map is not the one entry its span implies"
    );

    let lowered = build_view(&module, fn_idx).expect("a verified module lowers");
    let mssa = MssaBuilder::lower_function(&lowered.view);

    // The chain is real up to the flat index: the lowering records a bytecode
    // PC and a flat index for every instruction it lowered from bytecode.
    assert!(
        !lowered.bytecode_pc.is_empty(),
        "the lowering recorded no bytecode PCs"
    );
    assert_eq!(
        lowered.bytecode_pc.len(),
        lowered.flat_index.len(),
        "every instruction with a bytecode PC must have a flat index"
    );

    let lines = source_line_map_for_lowered(&mssa, &lowered, &src_map, FILE_INDEX);

    // Every block the lowering produced is mapped, and they are all mapped to
    // the function's own line, because that is the only line the body records.
    // A debugger stopped anywhere in this function therefore lands on the
    // function, which is true; landing on `x = x + 1.0;` would be a guess.
    assert!(
        lines.len() >= 3,
        "only {} of the function's blocks carry a line: {lines:?}",
        lines.len()
    );
    for (block, location) in lines.iter() {
        assert_eq!(
            location.line, FN_LINE,
            "block {block:?} maps to line {}, not the line its body records",
            location.line
        );
        assert_eq!(location.file, FILE_INDEX);
    }

    // Recomputed here from the raw side tables, so the assertion does not lean
    // on the code under test.
    for (block, location) in lines.iter() {
        let expected = mssa.blocks[&block].iter().find_map(|&inst| {
            let id = InstId(inst.0);
            if !lowered.bytecode_pc.contains_key(&id) {
                return None;
            }
            let flat = *lowered.flat_index.get(&id)?;
            src_map
                .iter()
                .filter(|&&(idx, _)| idx <= flat)
                .max_by_key(|&&(idx, _)| idx)
                .map(|&(_, line)| line)
        });
        assert_eq!(
            Some(location.line),
            expected,
            "block {block:?} disagrees with the side tables"
        );
    }
}

#[test]
fn a_real_lowering_reaches_the_line_table() {
    let (mssa, lines, src_map) = real_lowering_lines();
    let object = emit_with_dwarf(&mssa, &lines);

    let rows = dwarf_line_table(&object).expect("the emitted object carries a line table");
    let named = named_lines(&rows);

    // The line table names the one line the body records, and nothing else.
    assert_eq!(
        named,
        vec![FN_LINE],
        "the line table does not name exactly the recorded line: {named:?}"
    );

    // The lines the body is *written* on are not named. The lowering records
    // the function's line, not per-statement lines; naming HEADER_LINE,
    // BODY_LINE or EXIT_LINE here would mean inventing them, which is the
    // failure this suite exists to catch. (The fixture tests above carry the
    // multi-line case: when a map *does* distinguish them, they survive.)
    for unrecorded in [HEADER_LINE, BODY_LINE, EXIT_LINE] {
        assert!(
            !named.contains(&unrecorded),
            "the line table names line {unrecorded}, which the lowering never recorded"
        );
    }

    // Every row that names a line names one the source map records.
    let recorded: Vec<u32> = src_map.iter().map(|&(_, line)| line).collect();
    for line in &named {
        assert!(
            recorded.contains(line),
            "the line table names line {line}, which the source map does not record"
        );
    }

    // A debugger stopped anywhere in the function lands on a real line. The
    // compiler's prologue carries no row — there is no statement a frame
    // setup came from — so the lookup starts at the first row rather than at
    // the symbol, and the symbol's own address is asserted to be at or before
    // it.
    let symbol = symbol_of(&mssa);
    let (entry, _size) =
        elf_symbol(&object, &symbol).unwrap_or_else(|| panic!("the object defines {symbol}"));
    let first = rows
        .iter()
        .find(|r| !r.end_sequence)
        .expect("the table has a row naming a line");
    assert!(
        first.address >= entry,
        "the first row at {:#x} is before the function at {entry:#x}",
        first.address
    );
    assert_eq!(
        first.line, FN_LINE,
        "the first row maps to line {}, not the line the body records",
        first.line
    );
    let last = dwarf_lookup_line(&object, table_end(&rows).saturating_sub(1))
        .unwrap_or_else(|| panic!("no line covers the table's last byte"));
    assert_eq!(
        last.line, FN_LINE,
        "the table's last byte maps to line {}, not the line the body records",
        last.line
    );

    // And the rows are ordered by address, as a line program must be.
    let mut previous = 0u64;
    for row in &rows {
        assert!(
            row.address >= previous,
            "the line table is not address-ordered at {:#x}",
            row.address
        );
        previous = row.address;
    }
}

#[test]
fn a_body_with_no_source_map_emits_no_line_rows_rather_than_invented_ones() {
    // `<main>` of the real lowering: real provenance (the side tables are
    // populated) but no recorded line, because a top-level body has no span
    // in the file being compiled. This is also the entry function of every
    // artifact the driver emits, so the case is the artifact path's own, not
    // a fixture's.
    let (module, _) = real_lowering();
    let entry = module.entry;
    assert!(
        module.functions[entry as usize].src_map.is_empty(),
        "<main> has no span, so it records no line"
    );
    let lowered = build_view(&module, entry).expect("a verified module lowers");
    let mssa = MssaBuilder::lower_function(&lowered.view);

    assert!(
        !lowered.bytecode_pc.is_empty(),
        "the fixture must have provenance for this test to mean anything"
    );
    let lines = source_line_map_for_lowered(&mssa, &lowered, &[], FILE_INDEX);
    assert!(
        lines.is_empty(),
        "a body with no source map must not be given invented lines"
    );

    // The object is still emitted — debug info must not be able to fail a
    // build — but it names no line at all.
    let (object, annotated) = emit_debug(&mssa, &lines);
    assert_eq!(annotated, 0, "an unmapped body annotated instructions anyway");
    let rows = dwarf_line_table(&object).unwrap_or_default();
    assert!(
        named_lines(&rows).is_empty(),
        "an unmapped body produced line rows: {:?}",
        named_lines(&rows)
    );
    // And the object is still a valid object: it links, which is the
    // structural gate a loader applies.
    let symbol = symbol_of(&mssa);
    jx_ir::backend::cranelift::emit::link_text_image(&object, &symbol)
        .expect("an unmapped body still emits a linkable object");
}

// ---------------------------------------------------------------------------
// 6. Both backends name the same lines
// ---------------------------------------------------------------------------

/// Lower [`ARTIFACT_SRC`] for real and return its callable's MSSA, the
/// derived block→line map and the source map it was derived from.
///
/// The callable, not the entry: the artifact object the driver emits is for
/// `<main>`, and a top-level body has no span, so it records no line at all
/// (that is the previous test's subject). The callable is the part of an
/// admitted program that *can* carry a line, and it is lowered here through
/// exactly the chain the artifact path uses — real parser, real bytecode
/// lowerer, `build_view`, `MssaBuilder::lower_function` — so the line table
/// below is the program's own provenance rather than a fixture's.
fn artifact_lowering() -> (MssaFunction, SourceLineMap, Vec<(u32, u32)>) {
    let program = jx_ir::frontend::parse(ARTIFACT_SRC).expect("parse");
    let module = BytecodeLowerer::lower_program(&program)
        .expect("lower to bytecode")
        .module;
    let fn_idx = module
        .functions
        .iter()
        .position(|f| {
            decode_fn_meta(&f.name).is_some_and(|(display, ..)| display == ARTIFACT_FN_NAME)
        })
        .expect("the lowering produced the callable");
    let src_map = module.functions[fn_idx].src_map.clone();
    let lowered = build_view(&module, fn_idx as u32).expect("a verified module lowers");
    let mssa = MssaBuilder::lower_function(&lowered.view);
    let lines = source_line_map_for_lowered(&mssa, &lowered, &src_map, FILE_INDEX);
    (mssa, lines, src_map)
}

#[test]
fn an_admitted_program_emits_a_reproducible_line_table() {
    let (mssa, lines, src_map) = artifact_lowering();

    // The object an artifact is built from: a real lowering of an admitted
    // program's callable, emitted with debug info through the same builder,
    // pipeline and emitter the artifact path uses. `.debug_line` is present
    // and names the one line the body records.
    let first = emit_with_dwarf(&mssa, &lines);
    let names: Vec<String> = elf_sections(&first)
        .expect("sections")
        .into_iter()
        .map(|s| s.name)
        .collect();
    assert!(
        names.iter().any(|n| n == ".debug_line"),
        "the object carries no .debug_line"
    );
    let named = named_lines(&dwarf_line_table(&first).expect("line table"));
    assert_eq!(
        named,
        vec![ARTIFACT_FN_LINE],
        "the line table does not name exactly the recorded line: {named:?}"
    );
    for line in &named {
        assert!(
            src_map.iter().any(|&(_, recorded)| recorded == *line),
            "the line table names line {line}, which the source map does not record"
        );
    }
    assert!(debug_section_bytes(&first) > 0, "no debug sections were emitted");

    // Two emits are byte-identical, so a cached artifact is reproducible —
    // the property an offline artifact cache (BASELINE M4) rests on.
    let second = emit_with_dwarf(&mssa, &lines);
    assert_eq!(
        first, second,
        "two emits of the same admitted program are not byte-identical"
    );
}

/// The same source, through both backends, names the same lines.
///
/// This is the property that makes a debugger's answer independent of which
/// backend compiled the unit: the two backends are free to lay code out
/// differently, so the *addresses* are compared only for internal consistency
/// and the *lines* are compared for equality. A backend that named a line the
/// other did not — or a different line for the same function — would make a
/// stack trace depend on a build flag.
#[cfg(feature = "llvm-backend")]
#[test]
fn both_backends_name_the_same_source_lines() {
    use jx_ir::backend::llvm::debug::{
        dwarf_line_table as llvm_line_table, source_line_map_for_lowered as llvm_lines_for,
        SourceLineMap as LlvmSourceLineMap,
    };
    use jx_ir::backend::llvm::{
        LlvmBuilder, LlvmDebug, LlvmEmitter, LlvmPipeline, OptimizationLevel,
    };

    let (mssa, lines, src_map) = artifact_lowering();

    // Cranelift, through the same path the tests above use.
    let cl_object = emit_with_dwarf(&mssa, &lines);
    let cl_named = named_lines(&dwarf_line_table(&cl_object).expect("cranelift line table"));

    // LLVM, through its own debug emitter. The block→line map is rebuilt from
    // the same side tables rather than shared, so neither backend can inherit
    // the other's answer.
    let lowered = {
        let program = jx_ir::frontend::parse(ARTIFACT_SRC).expect("parse");
        let module = BytecodeLowerer::lower_program(&program)
            .expect("lower to bytecode")
            .module;
        let fn_idx = module
            .functions
            .iter()
            .position(|f| {
                decode_fn_meta(&f.name).is_some_and(|(display, ..)| display == ARTIFACT_FN_NAME)
            })
            .expect("the lowering produced the callable");
        build_view(&module, fn_idx as u32).expect("a verified module lowers")
    };
    let llvm_lines: LlvmSourceLineMap =
        llvm_lines_for(&mssa, &lowered, &src_map, FILE_INDEX);

    let context = inkwell::context::Context::create();
    let mut builder = LlvmBuilder::new(&context, "jx_cl_diff");
    let func = builder.build_function(&mssa).expect("llvm build");
    let mut debug = LlvmDebug::new(&context, builder.module(), SOURCE_NAME);
    jx_ir::backend::llvm::debug::build_function_debug_info(
        &mut debug,
        &mssa,
        &func,
        SOURCE_NAME,
        &llvm_lines,
    )
    .expect("llvm debug info");
    debug.finalize();
    let pipeline = LlvmPipeline::new(OptimizationLevel::Default, "x86_64-unknown-linux-gnu")
        .expect("llvm pipeline");
    pipeline.run(builder.module()).expect("llvm pipeline run");
    let emitter = LlvmEmitter::new("x86_64-unknown-linux-gnu").expect("llvm emitter");
    let llvm_object = emitter
        .emit(builder.module())
        .expect("llvm emit object")
        .code;
    let llvm_named = llvm_lines_of(&llvm_line_table(&llvm_object).expect("llvm line table"));

    // The same lines, from the same source, whichever backend compiled it.
    assert_eq!(
        cl_named, llvm_named,
        "the two backends disagree about which lines the source maps to"
    );
    assert_eq!(
        cl_named,
        vec![ARTIFACT_FN_LINE],
        "neither backend's table is the recorded line: {cl_named:?}"
    );

    // And each table is internally consistent: every row's address is inside
    // the function it describes, so a lookup at the entry lands on a row.
    //
    // The two backends' readers return their own `DwarfRow` types, so the
    // comparison is made on the fields a debugger actually reads — address,
    // line, and whether the row closes a sequence — rather than on a type
    // neither backend shares.
    let cl_rows = dwarf_line_table(&cl_object).expect("cranelift rows");
    let llvm_rows = llvm_line_table(&llvm_object).expect("llvm rows");
    let cl_pairs = row_pairs(&cl_rows);
    let llvm_pairs = llvm_row_pairs(&llvm_rows);
    for (name, pairs) in [("cranelift", &cl_pairs), ("llvm", &llvm_pairs)] {
        assert!(
            !pairs.is_empty(),
            "{name}: the line table has no row naming a line"
        );
        for &(_, line) in pairs {
            assert_eq!(
                line, ARTIFACT_FN_LINE,
                "{name}: a row names line {line}, not the recorded line"
            );
        }
        // Ordered by address, as a line program must be.
        let mut previous = 0u64;
        for &(address, _) in pairs {
            assert!(
                address >= previous,
                "{name}: the line table is not address-ordered at {address:#x}"
            );
            previous = address;
        }
    }

    // A lookup at each function's first row lands on the recorded line, and
    // one at its last byte still finds a row. The lookup starts at the first
    // row rather than at the symbol: the compiler's prologue carries no row,
    // and neither backend may invent one for it.
    let symbol = format!("jx_func_{}", mssa.entry.0);
    let (cl_entry, cl_size) =
        elf_symbol(&cl_object, &symbol).unwrap_or_else(|| panic!("cranelift defines {symbol}"));
    let (llvm_entry, llvm_size) = jx_ir::backend::llvm::debug::elf64_symbol(&llvm_object, &symbol)
        .unwrap_or_else(|| panic!("llvm defines {symbol}"));
    for (name, object, entry, _size, first_row) in [
        ("cranelift", &cl_object, cl_entry, cl_size, cl_pairs[0].0),
        ("llvm", &llvm_object, llvm_entry, llvm_size, llvm_pairs[0].0),
    ] {
        assert!(
            first_row >= entry,
            "{name}: the first row at {first_row:#x} is before the function at {entry:#x}"
        );
        let at_first = if name == "cranelift" {
            dwarf_lookup_line(object, first_row).is_some()
        } else {
            jx_ir::backend::llvm::debug::dwarf_lookup_line(object, first_row).is_some()
        };
        assert!(
            at_first,
            "{name}: no line covers the first row's own address {first_row:#x}"
        );
        let last_at = if name == "cranelift" {
            table_end(&cl_rows)
        } else {
            llvm_table_end(&llvm_rows)
        }
        .saturating_sub(1);
        let last = if name == "cranelift" {
            dwarf_lookup_line(object, last_at).is_some()
        } else {
            jx_ir::backend::llvm::debug::dwarf_lookup_line(object, last_at).is_some()
        };
        assert!(
            last,
            "{name}: no line covers the table's last byte"
        );
    }
}

/// The lines an LLVM `DwarfRow` set names, in the same shape
/// [`named_lines`] produces for a Cranelift one.
///
/// The two backends' readers are independent implementations over
/// independent emitters, so their row types are distinct types; normalizing
/// here is what lets the differential test compare them at all.
fn llvm_lines_of(rows: &[jx_ir::backend::llvm::debug::DwarfRow]) -> Vec<u32> {
    let mut out: Vec<u32> = rows
        .iter()
        .filter(|r| !r.end_sequence && r.line != 0)
        .map(|r| r.line)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// [`row_pairs`] for the LLVM reader's rows.
fn llvm_row_pairs(rows: &[jx_ir::backend::llvm::debug::DwarfRow]) -> Vec<(u64, u32)> {
    rows.iter()
        .filter(|r| !r.end_sequence && r.line != 0)
        .map(|r| (r.address, r.line))
        .collect()
}

/// The rows the emitter produced, as a set of `(address, line)` pairs.
///
/// Used by the differential test to compare what the two backends claim
/// without depending on either one's row count.
fn row_pairs(rows: &[DwarfRow]) -> Vec<(u64, u32)> {
    rows.iter()
        .filter(|r| !r.end_sequence && r.line != 0)
        .map(|r| (r.address, r.line))
        .collect()
}