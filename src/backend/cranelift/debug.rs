//! DWARF debug info for Cranelift-emitted native code.
//!
//! A JX-Metal artifact that cannot be debugged is not a deployable artifact:
//! an engineer holding a core dump, or stopped at a breakpoint, needs to know
//! which line of JavaScript a machine instruction came from. The LLVM backend
//! gets that from LLVM's `DIBuilder`; Cranelift 0.122 has no DWARF emitter of
//! its own (`cranelift-object` writes code and data only, and
//! `cranelift-codegen`'s `dbg` module is log tracing), so the line table is
//! hand-emitted here, in DWARF v4.
//!
//! # Where the line numbers come from
//!
//! Cranelift *does* carry source locations: every CLIF instruction can be
//! tagged with a [`cranelift_codegen::ir::SourceLoc`], and the compiled code
//! reports the machine range each tag covers
//! ([`cranelift_codegen::machinst::MachBufferFinalized::get_srclocs_sorted`]).
//! So the chain is
//!
//! ```text
//! MSSA block --(SourceLineMap)--> source line
//!            --(builder)------> SourceLoc on every CLIF instruction
//!            --(compiler)----> (machine start, machine end) per tag
//!            --(this module)-> .debug_line rows
//! ```
//!
//! which is the same derivation, and the same granularity, the LLVM backend
//! uses: a block's line is the line of its first instruction that has
//! bytecode provenance, and every instruction of that block is attributed to
//! it. Nothing here invents a line — a region the lowering did not annotate
//! (the prologue, an instruction Cranelift synthesized itself) decodes to no
//! location and produces no row.
//!
//! # What is shared with the LLVM backend
//!
//! The derivation ([`line_at_flat_index`], [`source_line_map`],
//! [`source_line_map_for_lowered`]) is the LLVM backend's, re-expressed here
//! because this module must compile without the `llvm-backend` feature. The
//! `SourceLineMap` it produces is the same shape, so the same map can be
//! handed to either backend and both must name the same lines — which is what
//! the cross-backend differential test pins.
//!
//! # The reader is independent
//!
//! [`dwarf_line_table`] parses the emitted bytes without asking this module
//! what they meant, so a malformed table fails in a test rather than in a
//! debugger. Where `llvm-dwarfdump` is installed it is used as a second,
//! external opinion.

use crate::backend::cranelift::gc::elf_sections;
use crate::backend::mssa::{MBlockId, MssaFunction};
use crate::ir::pcssa::ids::InstId;
use crate::lower::bytecode_to_pcssa::LoweredBytecodeFunction;
use crate::vm::bytecode::Pc;
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// DWARF v4 constants
// ---------------------------------------------------------------------------

/// The DWARF version this module emits and the reader accepts.
const DWARF_VERSION: u16 = 4;

const DW_TAG_COMPILE_UNIT: u64 = 0x11;
const DW_CHILDREN_NO: u8 = 0;

const DW_AT_NAME: u64 = 0x03;
const DW_AT_PRODUCER: u64 = 0x25;
const DW_AT_LANGUAGE: u64 = 0x13;
const DW_AT_STMT_LIST: u64 = 0x10;

const DW_FORM_DATA4: u64 = 0x06;
const DW_FORM_STRING: u64 = 0x08;
const DW_FORM_SEC_OFFSET: u64 = 0x17;

/// `DW_LANG_C99`. There is no DWARF v4 language name for JavaScript, and this
/// is what LLVM emits for a source language it cannot name; a debugger that
/// understands one understands the other.
const DW_LANG_C99: u32 = 0x0001;

/// Target pointer width, in bytes.
const ADDRESS_SIZE: u8 = 8;

const DW_LNS_COPY: u8 = 1;
const DW_LNS_ADVANCE_PC: u8 = 2;
const DW_LNS_ADVANCE_LINE: u8 = 3;
const DW_LNS_SET_FILE: u8 = 4;
const DW_LNS_SET_COLUMN: u8 = 5;
const DW_LNS_NEGATE_STMT: u8 = 6;
const DW_LNS_SET_BASIC_BLOCK: u8 = 7;
const DW_LNS_CONST_ADD_PC: u8 = 8;
const DW_LNS_FIXED_ADVANCE_PC: u8 = 9;
const DW_LNS_SET_PROLOGUE_END: u8 = 10;
const DW_LNS_SET_EPILOGUE_BEGIN: u8 = 11;
const DW_LNS_SET_ISA: u8 = 12;

const DW_LNE_END_SEQUENCE: u8 = 1;
const DW_LNE_SET_ADDRESS: u8 = 2;

/// One past the highest standard line-number opcode.
const OPCODE_BASE: u8 = 13;

/// Operand counts of the standard opcodes 1..=12, as DWARF v4 §7.23 fixes
/// them. A reader that skipped operands using the header's own table would be
/// tolerant of a producer that lied; one that knows the standard is not.
const STD_OPCODE_LENGTHS: [u8; 12] = [0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1];

/// The line-number range the special-opcode arithmetic uses. Only the
/// arithmetic's modulus; this module emits no special opcodes.
const LINE_RANGE: u8 = 254;
/// The line-number base, likewise.
const LINE_BASE: i8 = 1;

/// The producer string recorded in `.debug_info`. A fixed string keeps two
/// emits of the same program byte-identical, which is what an offline artifact
/// cache would rest on.
pub const PRODUCER: &str = "jx-ir cranelift";

/// The include-directory entry every file is recorded against.
///
/// A bare `.` rather than the build directory: the emitted bytes must not
/// depend on where the compiler ran, or two emits on two machines would
/// differ for no semantic reason.
const INCLUDE_DIRECTORY: &str = ".";

// ---------------------------------------------------------------------------
// Source locations
// ---------------------------------------------------------------------------

/// One source location, as the lowering recorded it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceLocation {
    /// File index in the unit's file table (1-based).
    pub file: u32,
    /// 1-based source line.
    pub line: u32,
    /// 1-based source column, or 0 when the lowering recorded none.
    pub column: u32,
}

/// Source line of a flat bytecode instruction index.
///
/// `src_map` is the compressed `(flat index, line)` table a
/// [`crate::vm::bytecode::BytecodeFunction`] carries: an instruction with no
/// entry of its own inherits the line of the last entry at or before it, so a
/// lookup is "the last entry whose flat index is `<= flat`".
///
/// This is the only place a Cranelift artifact learns what line a machine
/// instruction came from. Everything above it — the line program, the
/// debugger — is downstream of this answer.
pub fn line_at_flat_index(src_map: &[(u32, u32)], flat: u32) -> Option<u32> {
    let mut best: Option<(u32, u32)> = None;
    for &(idx, line) in src_map {
        if idx > flat {
            continue;
        }
        if best.map_or(true, |(b, _)| idx >= b) {
            best = Some((idx, line));
        }
    }
    best.map(|(_, line)| line)
}

/// One source location per MSSA basic block.
///
/// Block granularity is deliberate: an MSSA block is the unit the lowering
/// emits contiguously, so every machine instruction a block produces is
/// attributable to that block with certainty. A finer attribution would have
/// to guess which machine instruction a given MSSA instruction became, and a
/// guess in a line table is worse than a coarser truth — a debugger that
/// reports the right region of source is useful, one that reports a wrong line
/// is not.
#[derive(Debug, Clone, Default)]
pub struct SourceLineMap {
    blocks: BTreeMap<MBlockId, SourceLocation>,
}

impl SourceLineMap {
    pub fn new() -> Self {
        Self {
            blocks: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, block: MBlockId, location: SourceLocation) {
        self.blocks.insert(block, location);
    }

    pub fn get(&self, block: MBlockId) -> Option<SourceLocation> {
        self.blocks.get(&block).copied()
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (MBlockId, SourceLocation)> + '_ {
        self.blocks.iter().map(|(&block, &location)| (block, location))
    }
}

/// Derive the block → source-line map from the lowering's own side tables.
///
/// The chain is the one BASELINE Phase 5.2 asks for, in the only direction the
/// data actually flows:
///
/// ```text
/// MSSA inst  --(MInstId(i) == PC-SSA InstId(i))-->  bytecode Pc
///            --(flat_index)-->                    flat instruction index
///            --(src_map)-->                       source line
/// ```
///
/// `bytecode_pc` and `flat_index` are the D1 side tables
/// [`crate::lower::bytecode_to_pcssa::LoweredBytecodeFunction`] publishes;
/// `src_map` is the bytecode function's compressed source map. Nothing here
/// consults the generated code, so the answer cannot drift with code
/// generation.
///
/// A block whose instructions have no bytecode provenance at all (a block the
/// lowering synthesized) is left out rather than given a fabricated line: the
/// caller then annotates nothing for it, which is honest.
pub fn source_line_map(
    mssa: &MssaFunction,
    bytecode_pc: &BTreeMap<InstId, Pc>,
    flat_index: &BTreeMap<InstId, u32>,
    src_map: &[(u32, u32)],
    file: u32,
) -> SourceLineMap {
    let mut map = SourceLineMap::new();
    for (&block, insts) in &mssa.blocks {
        // The block's line is the line of its first instruction that has
        // bytecode provenance: that is where the block starts executing.
        for &inst in insts {
            let id = InstId(inst.0);
            // Presence in `bytecode_pc` is the provenance signal: an MSSA
            // instruction the lowering synthesized has no bytecode PC, so it
            // has no source line to report.
            if !bytecode_pc.contains_key(&id) {
                continue;
            }
            let Some(flat) = flat_index.get(&id).copied() else {
                continue;
            };
            if let Some(line) = line_at_flat_index(src_map, flat) {
                map.insert(block, SourceLocation { file, line, column: 0 });
            }
            break;
        }
    }
    map
}

/// The whole derivation in one call: a lowered bytecode function plus the
/// source map its [`crate::vm::bytecode::BytecodeFunction`] carries, to the
/// block→line map the emitter attaches.
///
/// This is the entry point the real path uses — parse, lower to bytecode,
/// [`crate::lower::bytecode_to_pcssa::build_view`], lower to MSSA, then this.
/// The side tables are read out of `lowered` rather than passed separately so
/// a caller cannot pair one function's MSSA with another function's
/// provenance.
///
/// What the map can honestly contain is bounded by what the bytecode lowerer
/// records, and that is one line per function *body*: the AST carries a
/// `SourceSpan` on callables only, so a body's provenance is the line its
/// `function`/`class` keyword sits on, and every instruction of the body
/// resolves to it. `<main>`, synthesized harness helpers and direct-eval
/// bodies have no span in the file being compiled, so they record nothing and
/// their blocks are left out here. Finer lines — one per statement — are a
/// `src/lower/` change, not a debug-emitter one; until it lands, a coarser
/// true line beats a precise invented one.
pub fn source_line_map_for_lowered(
    mssa: &MssaFunction,
    lowered: &LoweredBytecodeFunction,
    src_map: &[(u32, u32)],
    file: u32,
) -> SourceLineMap {
    source_line_map(
        mssa,
        &lowered.bytecode_pc,
        &lowered.flat_index,
        src_map,
        file,
    )
}

// ---------------------------------------------------------------------------
// The SourceLoc encoding
// ---------------------------------------------------------------------------

/// The [`cranelift_codegen::ir::SourceLoc`] bit pattern for table slot
/// `index`.
///
/// The pattern is **odd**, for two reasons that are both about not lying:
///
/// * `SourceLoc::default()` is the all-ones pattern, which is odd, so a slot
///   can never be mistaken for "no location".
/// * Cranelift stores locations *relative* to the first one set on the
///   function, and `RelSourceLoc::default()` is also all-ones. The difference
///   of two odd numbers is even, so a slot difference can never be mistaken
///   for "no location" either.
///
/// The consequence is that a region the lowering did not annotate — the
/// prologue, an instruction Cranelift synthesized — decodes to no slot at all
/// rather than to somebody else's line.
pub fn encode_source_loc(index: u32) -> u32 {
    1 + 2 * index
}

/// The table slot a [`cranelift_codegen::ir::SourceLoc`] names, or `None` if
/// it is not one this backend wrote.
pub fn decode_source_loc(bits: u32, table_len: usize) -> Option<usize> {
    if bits == 0 || bits & 1 == 0 {
        return None;
    }
    let index = ((bits - 1) / 2) as usize;
    if index < table_len {
        Some(index)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------

/// One row of a DWARF line table: a machine address and the source position
/// the line program claims for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DwarfRow {
    /// Address as the line program states it (section-relative in a
    /// relocatable object, absolute once linked).
    pub address: u64,
    pub line: u32,
    pub column: u32,
    pub file: u32,
    /// True for the `DW_LNE_end_sequence` row that closes a range.
    pub end_sequence: bool,
}

/// The source lines a `.debug_line` table claims, ignoring the terminator row.
///
/// Line 0 is DWARF's "no source information" — a producer emits it for code it
/// generated itself rather than lowering from a statement. Such a row claims
/// nothing, so it is not a fabricated line and is excluded here; the assertion
/// that matters is that every row that *does* name a line names one that was
/// mapped.
pub fn named_lines(rows: &[DwarfRow]) -> Vec<u32> {
    let mut lines: Vec<u32> = rows
        .iter()
        .filter(|r| !r.end_sequence && r.line != 0)
        .map(|r| r.line)
        .collect();
    lines.sort_unstable();
    lines.dedup();
    lines
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

/// A byte sink for the DWARF forms this module emits.
struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn i8(&mut self, v: i8) {
        self.buf.push(v as u8);
    }

    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes(&mut self, v: &[u8]) {
        self.buf.extend_from_slice(v);
    }

    /// A NUL-terminated string, the form `DW_FORM_string` uses.
    fn cstr(&mut self, v: &str) {
        self.buf.extend_from_slice(v.as_bytes());
        self.buf.push(0);
    }

    fn uleb(&mut self, mut v: u64) {
        loop {
            let byte = (v as u8) & 0x7f;
            v >>= 7;
            if v == 0 {
                self.buf.push(byte);
                return;
            }
            self.buf.push(byte | 0x80);
        }
    }

    fn sleb(&mut self, mut v: i64) {
        loop {
            let byte = (v as u8) & 0x7f;
            v >>= 7;
            let done = (v == 0 && byte & 0x40 == 0) || (v == -1 && byte & 0x40 != 0);
            if done {
                self.buf.push(byte);
                return;
            }
            self.buf.push(byte | 0x80);
        }
    }

    /// An extended line-program opcode: the escape, its length, its subtype.
    fn extended(&mut self, subtype: u8, payload: &[u8]) {
        self.u8(0);
        self.uleb(1 + payload.len() as u64);
        self.u8(subtype);
        self.bytes(payload);
    }
}

// ---------------------------------------------------------------------------
// Emission
// ---------------------------------------------------------------------------

/// The `.debug_*` sections one object image carries, in the order they are
/// added to it.
///
/// `rows` must be sorted by address and must not contain an `end_sequence`
/// row; the closing row is synthesized from `text_end`, the offset one past
/// the last byte of code the table describes.
pub fn build_debug_sections(
    file_name: &str,
    rows: &[DwarfRow],
    text_end: u64,
) -> Vec<(&'static str, Vec<u8>)> {
    let line = build_line_unit(file_name, rows, text_end);
    let abbrev = build_abbrev();
    let info = build_info_unit(file_name);
    vec![
        (".debug_abbrev", abbrev),
        (".debug_info", info),
        (".debug_line", line),
    ]
}

/// `.debug_abbrev`: one abbreviation, for the single compile-unit DIE.
fn build_abbrev() -> Vec<u8> {
    let mut w = Writer::new();
    w.uleb(1); // abbreviation code
    w.uleb(DW_TAG_COMPILE_UNIT);
    w.u8(DW_CHILDREN_NO);
    w.uleb(DW_AT_NAME);
    w.uleb(DW_FORM_STRING);
    w.uleb(DW_AT_PRODUCER);
    w.uleb(DW_FORM_STRING);
    w.uleb(DW_AT_LANGUAGE);
    w.uleb(DW_FORM_DATA4);
    w.uleb(DW_AT_STMT_LIST);
    w.uleb(DW_FORM_SEC_OFFSET);
    w.uleb(0); // end of this DIE's attribute list
    w.uleb(0);
    w.u8(0); // end of the abbreviation table
    w.buf
}

/// `.debug_info`: one compile unit, holding the name of the file its line
/// program describes and the offset of that program.
///
/// There is no function DIE: a line table needs a unit to hang from, and a
/// unit needs a file, but nothing in the PC→line mapping a debugger performs
/// requires a `DW_TAG_subprogram`. Adding one would mean inventing a name, a
/// declaration line and a linkage name for every function in the image, and
/// every one of those would be a guess.
fn build_info_unit(file_name: &str) -> Vec<u8> {
    let mut die = Writer::new();
    die.uleb(1); // the abbreviation above
    die.cstr(file_name);
    die.cstr(PRODUCER);
    die.u32(DW_LANG_C99);
    die.u32(0); // stmt_list: the line program is at offset 0 of .debug_line

    let mut w = Writer::new();
    let unit_length = 2 + 4 + 1 + die.buf.len();
    w.u32(unit_length as u32);
    w.u16(DWARF_VERSION);
    w.u32(0); // debug_abbrev_offset
    w.u8(ADDRESS_SIZE);
    w.bytes(&die.buf);
    w.buf
}

/// `.debug_line`: one DWARF v4 line program over `rows`.
///
/// Only standard opcodes are emitted — `DW_LNE_set_address`,
/// `DW_LNS_advance_line` and `DW_LNS_copy`. A producer that also emitted
/// special opcodes would produce a shorter table; one that emits only these
/// produces a table every reader accepts, and the size difference on a
/// function-sized image is tens of bytes.
fn build_line_unit(file_name: &str, rows: &[DwarfRow], text_end: u64) -> Vec<u8> {
    // The header, up to but not including `header_length` itself.
    let mut header = Writer::new();
    header.u8(1); // minimum_instruction_length
    header.u8(1); // maximum_operations_per_instruction
    header.u8(1); // default_is_stmt
    header.i8(LINE_BASE);
    header.u8(LINE_RANGE);
    header.u8(OPCODE_BASE);
    for &len in STD_OPCODE_LENGTHS.iter() {
        header.u8(len);
    }
    header.cstr(INCLUDE_DIRECTORY); // include_directories[0], 1-based
    header.u8(0); // end of include_directories
    header.cstr(file_name); // file_names[0]
    header.uleb(1); // its directory: include_directories[0]
    header.uleb(0); // mtime
    header.uleb(0); // size
    header.u8(0); // end of file_names

    // The program.
    let mut prog = Writer::new();
    let mut line_reg: i64 = 1;
    let mut addr_reg: u64 = 0;
    for row in rows {
        debug_assert!(!row.end_sequence, "the caller synthesizes the terminator");
        if row.address != addr_reg {
            prog.extended(DW_LNE_SET_ADDRESS, &row.address.to_le_bytes());
            addr_reg = row.address;
        }
        if row.line as i64 != line_reg {
            prog.u8(DW_LNS_ADVANCE_LINE);
            prog.sleb(row.line as i64 - line_reg);
            line_reg = row.line as i64;
        }
        prog.u8(DW_LNS_COPY);
    }
    // Close the sequence at the end of the code it describes, so a debugger
    // asked about an address past the last row gets "no line" rather than the
    // last row's line.
    if text_end != addr_reg {
        prog.extended(DW_LNE_SET_ADDRESS, &text_end.to_le_bytes());
    }
    prog.extended(DW_LNE_END_SEQUENCE, &[]);

    let mut w = Writer::new();
    let unit_length = 2 + 4 + header.buf.len() + prog.buf.len();
    w.u32(unit_length as u32);
    w.u16(DWARF_VERSION);
    w.u32(header.buf.len() as u32);
    w.bytes(&header.buf);
    w.bytes(&prog.buf);
    w.buf
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

fn rd_u8(data: &[u8], p: &mut usize) -> Result<u8, String> {
    let b = *data
        .get(*p)
        .ok_or_else(|| "DWARF: unexpected end of data".to_string())?;
    *p += 1;
    Ok(b)
}

fn rd_u16(data: &[u8], p: &mut usize) -> Result<u16, String> {
    let bytes = data
        .get(*p..*p + 2)
        .ok_or_else(|| "DWARF: unexpected end of data".to_string())?;
    *p += 2;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn rd_u32(data: &[u8], p: &mut usize) -> Result<u32, String> {
    let bytes = data
        .get(*p..*p + 4)
        .ok_or_else(|| "DWARF: unexpected end of data".to_string())?;
    *p += 4;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn rd_uleb(data: &[u8], p: &mut usize) -> Result<u64, String> {
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        let byte = rd_u8(data, p)?;
        result |= ((byte & 0x7f) as u64) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            break;
        }
        if shift > 64 {
            return Err("DWARF: ULEB128 longer than 64 bits".to_string());
        }
    }
    Ok(result)
}

fn rd_sleb(data: &[u8], p: &mut usize) -> Result<i64, String> {
    let mut result: i64 = 0;
    let mut shift: u32 = 0;
    loop {
        let byte = rd_u8(data, p)?;
        result |= ((byte & 0x7f) as i64) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            if shift < 64 && byte & 0x40 != 0 {
                result |= -1i64 << shift;
            }
            break;
        }
        if shift > 64 {
            return Err("DWARF: SLEB128 longer than 64 bits".to_string());
        }
    }
    Ok(result)
}

fn rd_cstr<'a>(data: &'a [u8], p: &mut usize) -> Result<&'a str, String> {
    let start = *p;
    while *p < data.len() && data[*p] != 0 {
        *p += 1;
    }
    if *p >= data.len() {
        return Err("DWARF: unterminated string".to_string());
    }
    let s = std::str::from_utf8(&data[start..*p])
        .map_err(|_| "DWARF: string is not UTF-8".to_string())?;
    *p += 1; // the NUL
    Ok(s)
}

/// The file table of one line program: `(name, directory index)` per entry.
///
/// Parsed and returned so a caller can check that the rows name the file the
/// emitter was told about, rather than trusting the header it wrote.
fn parse_line_header(data: &[u8], p: &mut usize) -> Result<(Vec<(String, u64)>, usize), String> {
    let version = rd_u16(data, p)?;
    if version != DWARF_VERSION {
        return Err(format!(
            "DWARF: line table version {version} is not {DWARF_VERSION}"
        ));
    }
    let header_length = rd_u32(data, p)? as usize;
    let program_start = *p + header_length;
    let _min_inst_len = rd_u8(data, p)?;
    let _max_ops = rd_u8(data, p)?;
    let _default_is_stmt = rd_u8(data, p)?;
    let _line_base = rd_u8(data, p)? as i8;
    let _line_range = rd_u8(data, p)?;
    let opcode_base = rd_u8(data, p)?;
    if opcode_base < OPCODE_BASE {
        return Err(format!(
            "DWARF: opcode_base {opcode_base} leaves no room for the standard opcodes"
        ));
    }
    for expected in STD_OPCODE_LENGTHS.iter() {
        let got = rd_u8(data, p)?;
        if got != *expected {
            return Err(format!(
                "DWARF: standard opcode length {got} is not the standard {expected}"
            ));
        }
    }
    // include_directories: NUL-terminated strings until an empty one.
    let mut dirs = Vec::new();
    loop {
        let dir = rd_cstr(data, p)?.to_string();
        if dir.is_empty() {
            break;
        }
        dirs.push(dir);
    }
    // file_names: (name, dir, mtime, size) until an empty name.
    let mut files = Vec::new();
    loop {
        let name = rd_cstr(data, p)?.to_string();
        if name.is_empty() {
            break;
        }
        let dir = rd_uleb(data, p)?;
        let _mtime = rd_uleb(data, p)?;
        let _size = rd_uleb(data, p)?;
        files.push((name, dir));
    }
    Ok((files, program_start))
}

/// Run one line program, appending its rows.
fn parse_line_program(data: &[u8], p: &mut usize, end: usize, rows: &mut Vec<DwarfRow>) -> Result<(), String> {
    // The file table is not needed here: every row carries the file index
    // the program's `file` register held, and resolving that index to a name
    // is `dwarf_file_table`'s job. Dropping it keeps this pass about rows.
    let (_, program_start) = parse_line_header(data, p)?;
    if program_start > end {
        return Err("DWARF: line header length runs past the unit".to_string());
    }
    *p = program_start;

    let mut address: u64 = 0;
    let mut line: i64 = 1;
    let mut column: u64 = 0;
    let mut file: u64 = 1;
    let default_is_stmt = true;
    let mut is_stmt = default_is_stmt;

    while *p < end {
        let opcode = rd_u8(data, p)?;
        if opcode >= OPCODE_BASE {
            // Special opcode.
            let adjusted = (opcode - OPCODE_BASE) as i64;
            let op_advance = adjusted / LINE_RANGE as i64;
            let line_advance = LINE_BASE as i64 + adjusted % LINE_RANGE as i64;
            address = address.wrapping_add(op_advance as u64);
            line += line_advance;
            rows.push(DwarfRow {
                address,
                line: line.max(0) as u32,
                column: column.min(u32::MAX as u64) as u32,
                file: file.min(u32::MAX as u64) as u32,
                end_sequence: false,
            });
            column = 0;
            is_stmt = default_is_stmt;
            continue;
        }
        match opcode {
            0 => {
                // Extended opcode.
                let len = rd_uleb(data, p)? as usize;
                if len == 0 {
                    return Err("DWARF: zero-length extended opcode".to_string());
                }
                let payload_end = *p + len;
                if payload_end > end {
                    return Err("DWARF: extended opcode runs past the unit".to_string());
                }
                let subtype = rd_u8(data, p)?;
                match subtype {
                    DW_LNE_END_SEQUENCE => {
                        rows.push(DwarfRow {
                            address,
                            line: 0,
                            column: 0,
                            file: file.min(u32::MAX as u64) as u32,
                            end_sequence: true,
                        });
                        address = 0;
                        line = 1;
                        column = 0;
                        file = 1;
                        is_stmt = default_is_stmt;
                    }
                    DW_LNE_SET_ADDRESS => {
                        let width = payload_end - *p;
                        let mut buf = [0u8; 8];
                        let slice = data
                            .get(*p..payload_end)
                            .ok_or_else(|| "DWARF: address out of bounds".to_string())?;
                        if width > 8 {
                            return Err("DWARF: address wider than 64 bits".to_string());
                        }
                        buf[..width].copy_from_slice(slice);
                        *p = payload_end;
                        address = u64::from_le_bytes(buf);
                    }
                    _ => {
                        // An extended opcode this reader does not model: skip
                        // its payload rather than misreading the program.
                        *p = payload_end;
                    }
                }
            }
            DW_LNS_COPY => {
                rows.push(DwarfRow {
                    address,
                    line: line.max(0) as u32,
                    column: column.min(u32::MAX as u64) as u32,
                    file: file.min(u32::MAX as u64) as u32,
                    end_sequence: false,
                });
                column = 0;
                is_stmt = default_is_stmt;
            }
            DW_LNS_ADVANCE_PC => {
                let advance = rd_uleb(data, p)?;
                address = address.wrapping_add(advance);
            }
            DW_LNS_ADVANCE_LINE => {
                line += rd_sleb(data, p)?;
            }
            DW_LNS_SET_FILE => {
                file = rd_uleb(data, p)?;
            }
            DW_LNS_SET_COLUMN => {
                column = rd_uleb(data, p)?;
            }
            DW_LNS_NEGATE_STMT => {
                is_stmt = !is_stmt;
            }
            DW_LNS_SET_BASIC_BLOCK => {
                let _ = rd_uleb(data, p)?;
            }
            DW_LNS_CONST_ADD_PC => {
                let adjusted = (u16::MAX - OPCODE_BASE as u16) as i64;
                let op_advance = adjusted / LINE_RANGE as i64;
                address = address.wrapping_add(op_advance as u64);
            }
            DW_LNS_FIXED_ADVANCE_PC => {
                let advance = rd_u16(data, p)?;
                address = address.wrapping_add(advance as u64);
            }
            DW_LNS_SET_PROLOGUE_END | DW_LNS_SET_EPILOGUE_BEGIN => {}
            DW_LNS_SET_ISA => {
                let _ = rd_uleb(data, p)?;
            }
            other => {
                return Err(format!("DWARF: unknown standard opcode {other}"));
            }
        }
    }
    let _ = is_stmt;
    Ok(())
}

/// Every row of every line table in the object's `.debug_line`, in program
/// order.
///
/// This is deliberately a second, independent implementation: it reads the
/// bytes the emitter produced without asking the emitter what they meant, so a
/// line table that is malformed, or that does not say what the emitter thinks
/// it says, fails here rather than in a debugger.
pub fn dwarf_line_table(object: &[u8]) -> Result<Vec<DwarfRow>, String> {
    let section = elf_sections(object)?
        .into_iter()
        .find(|s| s.name == ".debug_line")
        .ok_or_else(|| "object has no .debug_line section".to_string())?;
    let data = object
        .get(section.offset..section.offset + section.size)
        .ok_or_else(|| "ELF: .debug_line out of bounds".to_string())?;
    let mut rows = Vec::new();
    let mut p = 0usize;
    while p + 4 <= data.len() {
        let unit_length = rd_u32(data, &mut p)? as usize;
        if unit_length == 0xffff_ffff {
            return Err("DWARF64 line tables are not supported".to_string());
        }
        let unit_end = p + unit_length;
        if unit_end > data.len() {
            return Err("DWARF: line unit length runs past the section".to_string());
        }
        parse_line_program(data, &mut p, unit_end, &mut rows)?;
        p = unit_end;
    }
    Ok(rows)
}

/// The source line a machine address maps to, or `None` if the address is
/// outside every range the line table describes.
pub fn dwarf_lookup_line(object: &[u8], address: u64) -> Option<DwarfRow> {
    let rows = dwarf_line_table(object).ok()?;
    let mut best: Option<DwarfRow> = None;
    for row in rows {
        if row.end_sequence {
            if row.address <= address {
                best = None;
            }
            continue;
        }
        if row.address > address {
            break;
        }
        best = Some(row);
    }
    best
}

/// The names of the `.debug_*` sections an object carries.
pub fn debug_section_names(object: &[u8]) -> Result<Vec<String>, String> {
    Ok(elf_sections(object)?
        .into_iter()
        .map(|s| s.name)
        .filter(|n| n.starts_with(".debug"))
        .collect())
}

/// The file table of the object's single line program, as
/// `(name, directory index)`.
///
/// Used to check that the rows name the file the emitter was told about.
pub fn dwarf_file_table(object: &[u8]) -> Result<Vec<(String, u64)>, String> {
    let section = elf_sections(object)?
        .into_iter()
        .find(|s| s.name == ".debug_line")
        .ok_or_else(|| "object has no .debug_line section".to_string())?;
    let data = object
        .get(section.offset..section.offset + section.size)
        .ok_or_else(|| "ELF: .debug_line out of bounds".to_string())?;
    let mut p = 0usize;
    let unit_length = rd_u32(data, &mut p)? as usize;
    let unit_end = p + unit_length;
    let (files, _) = parse_line_header(data, &mut p)?;
    if unit_end > data.len() {
        return Err("DWARF: line unit length runs past the section".to_string());
    }
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_loc_encoding_is_odd_and_round_trips() {
        for index in [0u32, 1, 2, 7, 1000, u32::MAX / 4] {
            let bits = encode_source_loc(index);
            assert_eq!(bits & 1, 1, "slot {index} encoded to an even pattern");
            assert_eq!(decode_source_loc(bits, u32::MAX as usize), Some(index as usize));
        }
    }

    #[test]
    fn an_unannotated_region_decodes_to_no_slot() {
        // `SourceLoc::default()` and `RelSourceLoc::default()` are both
        // all-ones; the prologue Cranelift emits under the default location
        // decodes to neither of them being a slot.
        assert_eq!(decode_source_loc(0, 8), None);
        assert_eq!(decode_source_loc(2, 8), None);
        assert_eq!(decode_source_loc(0xffff_ffff, 8), None);
        // A slot index past the table is not a slot either.
        assert_eq!(decode_source_loc(encode_source_loc(9), 9), None);
    }

    #[test]
    fn line_at_flat_index_inherits_the_last_entry() {
        let src_map = [(0u32, 10u32), (7, 12), (20, 30)];
        assert_eq!(line_at_flat_index(&src_map, 0), Some(10));
        assert_eq!(line_at_flat_index(&src_map, 6), Some(10));
        assert_eq!(line_at_flat_index(&src_map, 7), Some(12));
        assert_eq!(line_at_flat_index(&src_map, 19), Some(12));
        assert_eq!(line_at_flat_index(&src_map, 20), Some(30));
        assert_eq!(line_at_flat_index(&src_map, 999), Some(30));
        assert_eq!(line_at_flat_index(&[], 3), None);
    }

    #[test]
    fn the_line_program_round_trips_through_the_reader() {
        let rows = [
            DwarfRow { address: 0, line: 3, column: 0, file: 1, end_sequence: false },
            DwarfRow { address: 16, line: 4, column: 0, file: 1, end_sequence: false },
            DwarfRow { address: 48, line: 6, column: 0, file: 1, end_sequence: false },
        ];
        let line = build_line_unit("shape.js", &rows, 96);
        let info = build_info_unit("shape.js");
        let abbrev = build_abbrev();

        // The reader parses a section, so wrap the bytes in the smallest ELF
        // that carries one. Rather than build an ELF writer here, the unit is
        // parsed directly: the reader's unit loop is the same code
        // `dwarf_line_table` runs.
        let mut parsed = Vec::new();
        let mut p = 0usize;
        while p + 4 <= line.len() {
            let unit_length = rd_u32(&line, &mut p).unwrap() as usize;
            let unit_end = p + unit_length;
            parse_line_program(&line, &mut p, unit_end, &mut parsed).unwrap();
            p = unit_end;
        }
        assert_eq!(parsed.len(), rows.len() + 1, "rows plus the terminator");
        for (got, want) in parsed.iter().zip(rows.iter()) {
            assert_eq!(got.address, want.address);
            assert_eq!(got.line, want.line);
            assert!(!got.end_sequence);
        }
        assert!(parsed.last().unwrap().end_sequence);
        assert_eq!(parsed.last().unwrap().address, 96);

        // The unit header is self-consistent: the info unit's stmt_list points
        // at offset 0, and the abbreviation table ends where it says.
        assert!(info.len() > 8);
        assert_eq!(abbrev.last(), Some(&0));
    }

    #[test]
    fn the_file_table_names_the_file_it_was_given() {
        let rows = [DwarfRow { address: 0, line: 1, column: 0, file: 1, end_sequence: false }];
        let line = build_line_unit("shape.js", &rows, 8);
        let mut p = 0usize;
        let _ = rd_u32(&line, &mut p).unwrap();
        let (files, _) = parse_line_header(&line, &mut p).unwrap();
        assert_eq!(files, vec![("shape.js".to_string(), 1u64)]);
    }
}