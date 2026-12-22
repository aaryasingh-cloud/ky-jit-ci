//! LLVM Debug Info — DWARF via DebugInfoBuilder
//!
//! Emits DWARF debug information for JX-Metal native code.
//! Uses LLVM's DebugInfoBuilder for gimli-compatible debug info.
//!
//! It also emits the **unwind metadata** the runtime needs to walk a native
//! frame and reconstruct a continuation ([`emit_unwind_metadata`]). DWARF
//! describes the frame for a debugger; `jx.unwind` describes it for the
//! resumer, which has to find spilled values and GC roots without a symbol
//! table.

use crate::backend::mssa::continuation::ExitStateTable;
use crate::backend::mssa::{
    ContKind, FuncId, MssaFunction, MBlockId, MInstId, StateId, UnwindInfo,
};
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::lower::bytecode_to_pcssa::LoweredBytecodeFunction;
use crate::vm::bytecode::Pc;
use inkwell::{
    context::Context,
    module::Module,
    builder::Builder,
    debug_info::*,
    values::*,
    AddressSpace,
};
use std::path::Path;
use std::collections::{BTreeMap, HashMap};

// DWARF type encodings (LLVM C API `LLVMDWARFTypeEncoding`, a raw c_uint).
const DW_ATE_FLOAT: u32 = 0x04;
const DW_ATE_SIGNED: u32 = 0x05;
const DW_ATE_UNSIGNED: u32 = 0x07;

/// Named-metadata key carrying the module's unwind metadata.
pub const UNWIND_METADATA_KEY: &str = "jx.unwind";

/// Continuation-kind tags (must match the runtime's reader).
const CONT_KIND_NORMAL: u32 = 0;
const CONT_KIND_EXCEPTION: u32 = 1;
const CONT_KIND_DEOPT: u32 = 2;
const CONT_KIND_OSR_ENTRY: u32 = 3;
const CONT_KIND_OSR_EXIT: u32 = 4;

/// Wire tag of a continuation kind.
pub fn cont_kind_tag(kind: ContKind) -> u32 {
    match kind {
        ContKind::Normal => CONT_KIND_NORMAL,
        ContKind::Exception => CONT_KIND_EXCEPTION,
        ContKind::Deopt => CONT_KIND_DEOPT,
        ContKind::OsrEntry => CONT_KIND_OSR_ENTRY,
        ContKind::OsrExit => CONT_KIND_OSR_EXIT,
    }
}

/// Source location information.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceLocation {
    pub file: u32,
    pub line: u32,
    pub column: u32,
}

/// LLVM debug info builder for JX-Metal.
pub struct LlvmDebug<'ctx> {
    context: &'ctx Context,
    dibuilder: DebugInfoBuilder<'ctx>,
    compile_unit: DICompileUnit<'ctx>,
    file_map: HashMap<String, DIFile<'ctx>>,
    func_map: HashMap<String, DISubprogram<'ctx>>,
    location_map: HashMap<(MBlockId, MInstId), DILocation<'ctx>>,
}

impl<'ctx> LlvmDebug<'ctx> {
    /// Create a new debug info builder.
    pub fn new(context: &'ctx Context, module: &Module<'ctx>, file: &str) -> Self {
        let file_path = Path::new(file);
        let dir = file_path.parent().unwrap_or(Path::new(".")).to_str().unwrap_or(".");
        let filename = file_path.file_name().unwrap_or_default().to_str().unwrap_or("unknown");

        // On LLVM 13+ the DIBuilder and compile unit are created together
        // from the module (the old `Context::create_debug_info_builder` and
        // separate `create_compile_unit` are gone).
        let (dibuilder, compile_unit) = module.create_debug_info_builder(
            true,                    // allow_unresolved
            DWARFSourceLanguage::C,
            filename,
            dir,
            "JX-Metal",              // producer
            false,                   // is_optimized
            "",                      // flags
            0,                       // runtime_ver
            "",                      // split_name
            DWARFEmissionKind::Full,
            0,                       // dwo_id
            false,                   // split_debug_inlining
            false,                   // debug_info_for_profiling
            "",                      // sysroot
            "",                      // sdk
        );
        let di_file = dibuilder.create_file(filename, dir);

        let mut file_map = HashMap::new();
        file_map.insert(file.to_string(), di_file);

        LlvmDebug {
            context,
            dibuilder,
            compile_unit,
            file_map,
            func_map: HashMap::new(),
            location_map: HashMap::new(),
        }
    }

    /// Emit debug info for a function.
    pub fn emit_function(&mut self, func: &FunctionValue<'ctx>, name: &str, line: u32) -> Result<(), String> {
        let file = self.compile_unit.get_file();
        let ret_ty = self.create_type(crate::backend::mssa::MType::Ptr)?;
        let sp = self.dibuilder.create_function(
            self.compile_unit.as_debug_info_scope(),
            name,
            Some(name),
            file,
            line,
            self.dibuilder.create_subroutine_type(
                file,
                Some(ret_ty),
                &[],
                DIFlags::PROTOTYPED,
            ),
            false,   // is_local_to_unit
            true,    // is_definition
            line,    // scope_line
            DIFlags::PROTOTYPED,
            false,   // is_optimized
        );

        func.set_subprogram(sp);
        self.func_map.insert(name.to_string(), sp);
        Ok(())
    }

    /// Emit a source location for the current builder position.
    pub fn emit_location(&self, builder: &Builder<'ctx>, file: &str, line: u32, col: u32) {
        let di_file = self.file_map.get(file).copied().unwrap_or_else(|| self.compile_unit.get_file());
        let loc = self.dibuilder.create_debug_location(
            self.context,
            line,
            col,
            di_file.as_debug_info_scope(),
            None,
        );
        builder.set_current_debug_location(loc);
    }

    /// Emit a location for a specific block and instruction.
    pub fn emit_inst_location(&mut self, builder: &Builder<'ctx>, block: MBlockId, inst: MInstId, file: &str, line: u32, col: u32) {
        let di_file = self.get_or_create_file(file);
        let loc = self.dibuilder.create_debug_location(
            self.context,
            line,
            col,
            di_file.as_debug_info_scope(),
            None,
        );
        builder.set_current_debug_location(loc);
        self.location_map.insert((block, inst), loc);
    }

    /// Get the LLVM context.
    pub fn context(&self) -> &'ctx Context {
        self.context
    }

    /// Get or create a DIFile for a source file (public wrapper for
    /// free functions in this module).
    pub fn get_or_create_file_pub(&mut self, file: &str) -> DIFile<'ctx> {
        self.get_or_create_file(file)
    }

    /// Get or create a DIFile for a source file.
    fn get_or_create_file(&mut self, file: &str) -> DIFile<'ctx> {
        if let Some(di_file) = self.file_map.get(file) {
            *di_file
        } else {
            let path = Path::new(file);
            let dir = path.parent().unwrap_or(Path::new(".")).to_str().unwrap_or(".");
            let filename = path.file_name().unwrap_or_default().to_str().unwrap_or("unknown");
            let di_file = self.dibuilder.create_file(filename, dir);
            self.file_map.insert(file.to_string(), di_file);
            di_file
        }
    }

    /// Create a local variable debug info.
    ///
    /// There is no argument-index parameter: inkwell's `create_auto_variable`
    /// emits a `DW_TAG_variable`, which carries no formal-parameter slot. An
    /// earlier signature took one and dropped it, which read as if parameters
    /// were being described as formals when they were not.
    pub fn create_local_variable(
        &mut self,
        scope: DIScope<'ctx>,
        name: &str,
        file: &str,
        line: u32,
        ty: DIType<'ctx>,
    ) -> Result<DILocalVariable<'ctx>, String> {
        let di_file = self.get_or_create_file(file);
        Ok(self.dibuilder.create_auto_variable(
            scope,
            name,
            di_file,
            line,
            ty,
            false,              // always_preserve
            0,                  // flags (DIFlags is a raw c_int)
            0,                  // align_in_bits
        ))
    }

    /// Create a debug type for an MType.
    pub fn create_type(&self, mtype: crate::backend::mssa::MType) -> Result<DIType<'ctx>, String> {
        // `DIFlags` is a raw c_int in this LLVM version; 0 = no flags.
        let basic = |name: &str, bits: u64, enc: u32| {
            self.dibuilder
                .create_basic_type(name, bits, enc, 0)
                .map(|t| t.as_type())
                .map_err(|e| e.to_string())
        };
        match mtype {
            crate::backend::mssa::MType::I8 => basic("i8", 8, DW_ATE_SIGNED),
            crate::backend::mssa::MType::I16 => basic("i16", 16, DW_ATE_SIGNED),
            crate::backend::mssa::MType::I32 => basic("i32", 32, DW_ATE_SIGNED),
            crate::backend::mssa::MType::I64 => basic("i64", 64, DW_ATE_SIGNED),
            crate::backend::mssa::MType::F32 => basic("f32", 32, DW_ATE_FLOAT),
            crate::backend::mssa::MType::F64 => basic("f64", 64, DW_ATE_FLOAT),
            crate::backend::mssa::MType::Ptr => {
                let void = basic("void", 8, DW_ATE_UNSIGNED)?;
                Ok(self.dibuilder
                    .create_pointer_type("ptr", void, 64, 0, AddressSpace::default())
                    .as_type())
            }
            // No dedicated vector DIType constructor in this inkwell version;
            // a sized basic type is an adequate debug representation.
            crate::backend::mssa::MType::V128 => basic("v128", 128, DW_ATE_SIGNED),
            crate::backend::mssa::MType::V256 => basic("v256", 256, DW_ATE_SIGNED),
            crate::backend::mssa::MType::V512 => basic("v512", 512, DW_ATE_SIGNED),
            crate::backend::mssa::MType::Void => basic("void", 0, DW_ATE_UNSIGNED),
        }
    }

    /// Finalize debug info emission.
    pub fn finalize(&self) {
        self.dibuilder.finalize();
    }

    /// Get the DebugInfoBuilder for advanced usage.
    pub fn dibuilder(&self) -> &DebugInfoBuilder<'ctx> {
        &self.dibuilder
    }

    /// Get the compile unit.
    pub fn compile_unit(&self) -> DICompileUnit<'ctx> {
        self.compile_unit
    }
}

/// Debug info for a JX-Metal function.
#[derive(Debug, Clone)]
pub struct FunctionDebugInfo<'ctx> {
    pub name: String,
    pub subprogram: DISubprogram<'ctx>,
    pub variables: HashMap<String, DILocalVariable<'ctx>>,
    pub locations: HashMap<(MBlockId, MInstId), DILocation<'ctx>>,
    /// How many machine-level LLVM instructions carry a real source location.
    pub annotated: usize,
}

// =============================================================================
// Real source lines: bytecode PC -> source line
// =============================================================================

/// Source line of a flat bytecode instruction index.
///
/// `src_map` is the compressed `(flat index, line)` table a
/// [`crate::vm::bytecode::BytecodeFunction`] carries: an instruction with no
/// entry of its own inherits the line of the last entry at or before it, so a
/// lookup is "the last entry whose flat index is `<= flat`".
///
/// This is the only place a JX-Metal artifact learns what line a machine
/// instruction came from. Everything above it — the DIBuilder, the line table,
/// the debugger — is downstream of this answer.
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

/// Derive the block -> source-line map from the lowering's own side tables.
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
/// consults the LLVM IR, so the answer cannot drift with code generation.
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

/// Attach a real source location to every instruction of every block of `func`.
///
/// LLVM blocks are matched to MSSA blocks by the `block_<id>` name the builder
/// gives them, so the correspondence does not depend on iteration order and
/// survives a pipeline that reorders blocks.
///
/// Returns how many instructions were annotated.
pub fn attach_source_locations<'ctx>(
    debug: &LlvmDebug<'ctx>,
    func: &FunctionValue<'ctx>,
    lines: &SourceLineMap,
    scope: DIScope<'ctx>,
) -> usize {
    let mut annotated = 0usize;
    for block in func.get_basic_blocks() {
        let name = block.get_name().to_string_lossy();
        let Some(id) = name
            .strip_prefix("block_")
            .and_then(|rest| rest.parse::<u32>().ok())
        else {
            continue;
        };
        let Some(location) = lines.get(MBlockId(id)) else {
            continue;
        };
        let dilocation = debug.dibuilder().create_debug_location(
            debug.context(),
            location.line,
            location.column,
            scope,
            None,
        );
        for instruction in block.get_instructions() {
            instruction.set_debug_location(Some(dilocation));
            annotated += 1;
        }
    }
    annotated
}

/// Build debug info for an entire MSSA function.
///
/// `lines` supplies the real source location of every block (see
/// [`source_line_map`]). Every instruction of every block that has one is
/// annotated, so the emitted `.debug_line` maps machine addresses to the
/// source lines the bytecode actually came from. A block with no provenance
/// is left unannotated rather than given an invented line.
pub fn build_function_debug_info<'ctx>(
    debug: &mut LlvmDebug<'ctx>,
    mssa: &MssaFunction,
    func: &FunctionValue<'ctx>,
    source_file: &str,
    lines: &SourceLineMap,
) -> Result<FunctionDebugInfo<'ctx>, String> {
    let func_name = format!("jx_func_{}", mssa.entry.0);
    // The subprogram's own line is the entry block's line when the lowering
    // recorded one. When it did not — a body with no span in the file being
    // compiled — the honest answer is DWARF's "no line" (0), the same
    // convention the line table uses for code the compiler generated itself.
    // Defaulting to 1 would put a fabricated position on a function whose
    // body starts anywhere in the file, which is the one failure mode that
    // makes debug info worse than none.
    let entry_line = lines.get(mssa.entry).map(|l| l.line).unwrap_or(0);
    debug.emit_function(func, &func_name, entry_line)?;

    let subprogram = *debug.func_map.get(&func_name).ok_or("Missing subprogram")?;
    let mut variables = HashMap::new();

    // Add parameters as local variables
    for (i, (_, mtype)) in mssa.params.iter().enumerate() {
        let var_name = format!("param_{}", i);
        let var = debug.create_local_variable(
            subprogram.as_debug_info_scope(),
            &var_name,
            source_file,
            entry_line,
            debug.create_type(*mtype)?,
        )?;
        variables.insert(var_name, var);
    }

    let scope = subprogram.as_debug_info_scope();
    let annotated = attach_source_locations(debug, func, lines, scope);

    let mut locations = HashMap::new();
    for (block, location) in lines.iter() {
        if let Some(&first) = mssa.blocks.get(&block).and_then(|ids| ids.first()) {
            let dilocation = debug.dibuilder().create_debug_location(
                debug.context(),
                location.line,
                location.column,
                scope,
                None,
            );
            locations.insert((block, first), dilocation);
        }
    }

    Ok(FunctionDebugInfo {
        name: func_name,
        subprogram,
        variables,
        locations,
        annotated,
    })
}

// =============================================================================
// Reading DWARF back — the independent oracle
// =============================================================================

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

fn rd_u8(data: &[u8], p: &mut usize) -> Result<u8, String> {
    let b = *data.get(*p).ok_or_else(|| "DWARF: unexpected end of data".to_string())?;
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

fn rd_u64(data: &[u8], p: &mut usize) -> Result<u64, String> {
    let bytes = data
        .get(*p..*p + 8)
        .ok_or_else(|| "DWARF: unexpected end of data".to_string())?;
    *p += 8;
    Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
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
    let text = std::str::from_utf8(data.get(start..*p).unwrap_or(&[]))
        .map_err(|e| format!("DWARF: invalid UTF-8 in a string: {e}"))?;
    if *p < data.len() {
        *p += 1;
    }
    Ok(text)
}

/// `(name, file offset, size)` for every section of an ELF64 object.
pub fn elf64_sections(object: &[u8]) -> Result<Vec<(String, usize, usize)>, String> {
    if object.len() < 64 || &object[0..4] != b"\x7fELF" {
        return Err("not an ELF file".to_string());
    }
    if object[4] != 2 {
        return Err("not ELF64".to_string());
    }
    if object[5] != 1 {
        return Err("not little-endian ELF".to_string());
    }
    // ELF64 header: e_shoff sits at byte 40, after e_ident(16), e_type(2),
    // e_machine(2), e_version(4), e_entry(8) and e_phoff(8). Reading it from
    // the start of the header would read e_type/e_machine instead.
    let e_shoff = rd_u64(object, &mut 40usize)? as usize;
    let mut at = 0x3ausize;
    let e_shentsize = rd_u16(object, &mut at)? as usize;
    let e_shnum = rd_u16(object, &mut at)? as usize;
    let e_shstrndx = rd_u16(object, &mut at)? as usize;
    if e_shoff == 0 || e_shnum == 0 {
        return Err("ELF has no section headers".to_string());
    }
    let shstr = e_shstrndx
        .checked_mul(e_shentsize)
        .and_then(|o| o.checked_add(e_shoff))
        .ok_or_else(|| "ELF: section header offset overflow".to_string())?;
    // The string table's own section header: sh_offset is at byte 24 and
    // sh_size at byte 32 of an ELF64 section header.
    let mut cursor = shstr + 24;
    let str_off = rd_u64(object, &mut cursor)? as usize;
    let str_size = rd_u64(object, &mut cursor)? as usize;
    let strtab = object
        .get(str_off..str_off + str_size)
        .ok_or_else(|| "ELF: .shstrtab out of bounds".to_string())?;

    let mut out = Vec::with_capacity(e_shnum);
    for index in 0..e_shnum {
        let base = e_shoff + index * e_shentsize;
        let mut cursor = base;
        let name_off = rd_u32(object, &mut cursor)? as usize;
        let _sh_type = rd_u32(object, &mut cursor)?;
        cursor += 8; // sh_flags
        cursor += 8; // sh_addr
        let sh_offset = rd_u64(object, &mut cursor)? as usize;
        let sh_size = rd_u64(object, &mut cursor)? as usize;
        let name = rd_cstr(strtab, &mut name_off.min(strtab.len()))
            .unwrap_or("")
            .to_string();
        out.push((name, sh_offset, sh_size));
    }
    Ok(out)
}

/// File offset and size of a named section.
pub fn elf64_section(object: &[u8], name: &str) -> Option<(usize, usize)> {
    elf64_sections(object)
        .ok()?
        .into_iter()
        .find(|(n, _, _)| n == name)
        .map(|(_, offset, size)| (offset, size))
}

/// `(st_value, st_size)` of a named symbol in `.symtab`.
pub fn elf64_symbol(object: &[u8], name: &str) -> Option<(u64, u64)> {
    let (sym_off, sym_size) = elf64_section(object, ".symtab")?;
    let (str_off, str_size) = elf64_section(object, ".strtab")?;
    let strtab = object.get(str_off..str_off + str_size)?;
    let symtab = object.get(sym_off..sym_off + sym_size)?;
    for entry in symtab.chunks_exact(24) {
        let st_name = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]) as usize;
        let st_value = u64::from_le_bytes(entry[8..16].try_into().ok()?);
        let st_size = u64::from_le_bytes(entry[16..24].try_into().ok()?);
        let mut cursor = st_name.min(strtab.len());
        if rd_cstr(strtab, &mut cursor).ok() == Some(name) {
            return Some((st_value, st_size));
        }
    }
    None
}

/// Parse one DWARF v2–v4 line-number program unit.
fn parse_line_unit(
    data: &[u8],
    start: usize,
    unit_end: usize,
    out: &mut Vec<DwarfRow>,
) -> Result<(), String> {
    let mut p = start;
    let version = rd_u16(data, &mut p)?;
    if !(2..=4).contains(&version) {
        return Err(format!("unsupported .debug_line version {version}"));
    }
    let header_length = rd_u32(data, &mut p)? as usize;
    let program_start = p + header_length;
    let min_inst_length = rd_u8(data, &mut p)? as u64;
    let max_ops = rd_u8(data, &mut p)?;
    let _max_ops = if max_ops == 0 { 1 } else { max_ops as u64 };
    let default_is_stmt = rd_u8(data, &mut p)? != 0;
    let line_base = rd_u8(data, &mut p)? as i8 as i64;
    let line_range = rd_u8(data, &mut p)? as i64;
    if line_range <= 0 {
        return Err("DWARF: line_range must be positive".to_string());
    }
    let opcode_base = rd_u8(data, &mut p)?;
    for _ in 1..opcode_base {
        let _ = rd_u8(data, &mut p)?;
    }
    // v2–v4: include_directories, then file_names, both NUL-terminated lists.
    loop {
        if rd_cstr(data, &mut p)?.is_empty() {
            break;
        }
    }
    loop {
        if rd_cstr(data, &mut p)?.is_empty() {
            break;
        }
        let _ = rd_uleb(data, &mut p)?;
        let _ = rd_uleb(data, &mut p)?;
        let _ = rd_uleb(data, &mut p)?;
    }

    let mut p = program_start.min(unit_end);
    let mut address: u64 = 0;
    let mut line: i64 = 1;
    let mut column: u32 = 0;
    let mut file: u32 = 1;
    let mut is_stmt = default_is_stmt;
    let row = |address: u64, line: i64, column: u32, file: u32, end: bool| DwarfRow {
        address,
        line: line.max(0) as u32,
        column,
        file,
        end_sequence: end,
    };

    while p < unit_end {
        let opcode = rd_u8(data, &mut p)?;
        if opcode == 0 {
            let length = rd_uleb(data, &mut p)? as usize;
            let sub_end = p + length;
            if length == 0 {
                continue;
            }
            let sub = rd_u8(data, &mut p)?;
            match sub {
                1 => {
                    out.push(row(address, line, column, file, true));
                    address = 0;
                    line = 1;
                    column = 0;
                    file = 1;
                    is_stmt = default_is_stmt;
                }
                2 => {
                    let bytes = sub_end.saturating_sub(p).min(8);
                    let mut value: u64 = 0;
                    for i in 0..bytes {
                        value |= (rd_u8(data, &mut p)? as u64) << (8 * i);
                    }
                    address = value;
                }
                _ => {}
            }
            p = sub_end;
            continue;
        }
        if opcode < opcode_base {
            match opcode {
                1 => out.push(row(address, line, column, file, false)),
                2 => {
                    let imm = rd_uleb(data, &mut p)?;
                    address = address.wrapping_add(imm * min_inst_length);
                }
                3 => line += rd_sleb(data, &mut p)?,
                4 => file = rd_uleb(data, &mut p)? as u32,
                5 => column = rd_uleb(data, &mut p)? as u32,
                6 => is_stmt = !is_stmt,
                7 => {
                    let _ = rd_uleb(data, &mut p)?;
                }
                8 => {
                    let adjusted = 255i64 - opcode_base as i64;
                    address = address.wrapping_add((adjusted / line_range) as u64 * min_inst_length);
                }
                9 => {
                    let imm = rd_u16(data, &mut p)? as u64;
                    address = address.wrapping_add(imm);
                }
                10 | 11 => {}
                12 => {
                    let _ = rd_uleb(data, &mut p)?;
                }
                other => return Err(format!("DWARF: unknown standard opcode {other}")),
            }
            continue;
        }
        let adjusted = opcode as i64 - opcode_base as i64;
        address = address.wrapping_add((adjusted / line_range) as u64);
        line += line_base + (adjusted % line_range);
        out.push(row(address, line, column, file, false));
    }
    Ok(())
}

/// Every row of every line table in the object's `.debug_line`, in program
/// order.
///
/// This is deliberately a second, independent implementation: it reads the
/// bytes the emitter produced without asking the emitter what it meant, so a
/// line table that is malformed, or that does not say what the emitter thinks
/// it says, fails here rather than in a debugger.
pub fn dwarf_line_table(object: &[u8]) -> Result<Vec<DwarfRow>, String> {
    let (offset, size) = elf64_section(object, ".debug_line")
        .ok_or_else(|| "object has no .debug_line section".to_string())?;
    let data = object
        .get(offset..offset + size)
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
        parse_line_unit(data, p, unit_end, &mut rows)?;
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

/// Why a function's unwind metadata is not admissible.
///
/// The vocabulary mirrors `artifact::reconcile::CoverageError` and
/// `mssa::continuation::ExitVerifyError` so the packager, the exit-state
/// verifier and this one report the same failures for the same defects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnwindCoverageError {
    /// A GC reference offset that is not inside the frame.
    GcRefOutsideFrame { offset: u32, frame_size: u32 },
    /// A spill offset that is not inside the frame.
    SpillOutsideFrame {
        value: ValueId,
        offset: u32,
        frame_size: u32,
    },
    /// A frame size the ABI does not allow.
    UnalignedFrame { frame_size: u32 },
    /// A deopt continuation link whose target state has no mapped exit.
    MissingDeoptTarget { state: StateId },
    /// An exception link whose target state has no mapped exit.
    MissingExceptionTarget { state: StateId },
    /// A function with exits but no unwind metadata at all.
    MissingUnwindInfo { func_id: FuncId },
}

impl std::fmt::Display for UnwindCoverageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UnwindCoverageError::GcRefOutsideFrame { offset, frame_size } => write!(
                f,
                "GC reference at offset {offset} is outside the {frame_size}-byte frame"
            ),
            UnwindCoverageError::SpillOutsideFrame { value, offset, frame_size } => write!(
                f,
                "spilled value {} is at offset {offset}, outside the {frame_size}-byte frame",
                value.0
            ),
            UnwindCoverageError::UnalignedFrame { frame_size } => {
                write!(f, "frame size {frame_size} is not 16-byte aligned")
            }
            UnwindCoverageError::MissingDeoptTarget { state } => {
                write!(f, "deopt continuation {:?} has no mapped exit", state)
            }
            UnwindCoverageError::MissingExceptionTarget { state } => {
                write!(f, "exception continuation {:?} has no mapped exit", state)
            }
            UnwindCoverageError::MissingUnwindInfo { func_id } => {
                write!(f, "function {} has exits but no unwind metadata", func_id.0)
            }
        }
    }
}

impl std::error::Error for UnwindCoverageError {}

/// Verify one function's unwind metadata against its exit state table.
///
/// Independent by construction: the expected coverage is re-derived from the
/// exit table and the frame bounds, never read from the metadata being
/// checked. A resumer that trusts unverified unwind metadata walks a frame
/// that does not exist.
pub fn verify_unwind_coverage(
    unwind: &UnwindInfo,
    table: &ExitStateTable,
) -> Result<(), UnwindCoverageError> {
    // The frame must be a size the ABI allows, or every offset in it is a
    // guess.
    if unwind.frame_size % 16 != 0 {
        return Err(UnwindCoverageError::UnalignedFrame {
            frame_size: unwind.frame_size,
        });
    }

    // Every GC root must be inside the frame: a root outside it is not a
    // root, and the collector would read whatever follows the frame.
    for &offset in &unwind.gc_ref_offsets {
        if offset >= unwind.frame_size {
            return Err(UnwindCoverageError::GcRefOutsideFrame {
                offset,
                frame_size: unwind.frame_size,
            });
        }
    }

    // Same for spilled values.
    for (value, &offset) in &unwind.spill_map {
        if offset >= unwind.frame_size {
            return Err(UnwindCoverageError::SpillOutsideFrame {
                value: *value,
                offset,
                frame_size: unwind.frame_size,
            });
        }
    }

    // Every continuation link must land somewhere the resumer can go.
    for link in &unwind.continuation_links {
        let landed = table
            .exits
            .values()
            .any(|m| m.state_id == link.to_state);
        if !landed {
            return Err(match link.kind {
                ContKind::Deopt => UnwindCoverageError::MissingDeoptTarget {
                    state: link.to_state,
                },
                ContKind::Exception => UnwindCoverageError::MissingExceptionTarget {
                    state: link.to_state,
                },
                _ => continue,
            });
        }
    }

    Ok(())
}

/// Emit one function's unwind metadata as a `jx.unwind` named-metadata node.
///
/// The layout is `!{ i32 func_id, i32 frame_size, i32 spill_count, !spill…,
/// i32 gc_ref_count, !offset…, i32 link_count, !link… }` where a spill is
/// `!{ i32 value_id, i32 offset }`, an offset is `i32`, and a link is
/// `!{ i32 from_state, i32 to_state, i32 kind }`.
///
/// The metadata is emitted even when the function has no spills or links: an
/// absent node and an empty node mean different things to a walker, and only
/// one of them is true.
pub fn emit_unwind_metadata(
    module: &Module<'_>,
    unwind: &UnwindInfo,
) -> Result<(), String> {
    let ctx = module.get_context();
    let i32 = ctx.i32_type();

    let mut fields: Vec<inkwell::values::BasicMetadataValueEnum<'_>> = vec![
        i32.const_int(unwind.func_id.0 as u64, false).into(),
        i32.const_int(unwind.frame_size as u64, false).into(),
    ];

    // Spill map, in a deterministic order: a walker comparing two builds of
    // the same function must see the same node.
    let mut spills: Vec<(&ValueId, &u32)> = unwind.spill_map.iter().collect();
    spills.sort_by_key(|(v, _)| v.0);
    fields.push(i32.const_int(spills.len() as u64, false).into());
    for (value, offset) in spills {
        fields.push(
            ctx.metadata_node(&[
                i32.const_int(value.0 as u64, false).into(),
                i32.const_int(*offset as u64, false).into(),
            ])
            .into(),
        );
    }

    // GC root offsets, sorted and deduplicated: the same slot must not be
    // traced twice.
    let mut refs: Vec<u32> = unwind.gc_ref_offsets.clone();
    refs.sort_unstable();
    refs.dedup();
    fields.push(i32.const_int(refs.len() as u64, false).into());
    for offset in refs {
        fields.push(i32.const_int(offset as u64, false).into());
    }

    // Continuation links.
    fields.push(i32.const_int(unwind.continuation_links.len() as u64, false).into());
    for link in &unwind.continuation_links {
        fields.push(
            ctx.metadata_node(&[
                i32.const_int(link.from_state.0 as u64, false).into(),
                i32.const_int(link.to_state.0 as u64, false).into(),
                i32.const_int(cont_kind_tag(link.kind) as u64, false).into(),
            ])
            .into(),
        );
    }

    let node = ctx.metadata_node(&fields);
    module
        .add_global_metadata(UNWIND_METADATA_KEY, &node)
        .map_err(|e| format!("failed to attach {UNWIND_METADATA_KEY}: {e:?}"))
}

/// Emit debug info for a value.
pub fn emit_value_debug_info<'ctx>(
    debug: &mut LlvmDebug<'ctx>,
    builder: &Builder<'ctx>,
    value: &BasicValueEnum<'ctx>,
    name: &str,
    ty: crate::backend::mssa::MType,
    scope: DIScope<'ctx>,
    file: &str,
    line: u32,
) -> Result<(), String> {
    let di_file = debug.get_or_create_file_pub(file);
    let var = debug.create_local_variable(scope, name, file, line, debug.create_type(ty)?)?;

    // Insert dbg.declare for the value
    if !value.is_pointer_value() {
        return Err("debug value is not a pointer".to_string());
    }
    let ptr = value.into_pointer_value();
    let di_expr = debug.dibuilder().create_expression(vec![]);
    let block = builder.get_insert_block().ok_or("Builder has no insert block")?;
    debug.dibuilder().insert_declare_at_end(
        ptr,
        Some(var),
        Some(di_expr),
        debug.dibuilder().create_debug_location(debug.context(), line, 0, di_file.as_debug_info_scope(), None),
        block,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkwell::context::Context;

    #[test]
    fn test_debug_info() {
        let context = Context::create();
        let module = context.create_module("test_debug");
        let mut debug = LlvmDebug::new(&context, &module, "test.js");

        let i32_type = module.get_context().i32_type();
        let fn_type = i32_type.fn_type(&[i32_type.into()], false);
        let func = module.add_function("test_func", fn_type, None);

        debug.emit_function(&func, "test_func", 10).unwrap();
        debug.emit_location(&module.get_context().create_builder(), "test.js", 10, 5);
        debug.finalize();

        // Verify debug info was attached to the function
        assert!(func.get_subprogram().is_some());
    }

    #[test]
    fn test_debug_types() {
        let context = Context::create();
        let module = context.create_module("test_debug_types");
        let debug = LlvmDebug::new(&context, &module, "test.js");

        // create_type returns Result — a successful return is a valid DIType.
        let i32_type = debug.create_type(crate::backend::mssa::MType::I32).unwrap();
        assert_eq!(i32_type.get_size_in_bits(), 32);

        let f64_type = debug.create_type(crate::backend::mssa::MType::F64).unwrap();
        assert_eq!(f64_type.get_size_in_bits(), 64);

        let ptr_type = debug.create_type(crate::backend::mssa::MType::Ptr).unwrap();
        assert_eq!(ptr_type.get_size_in_bits(), 64);

        let v128_type = debug.create_type(crate::backend::mssa::MType::V128).unwrap();
        assert_eq!(v128_type.get_size_in_bits(), 128);
    }

    #[test]
    fn test_build_function_debug_info() {
        let context = Context::create();
        let module = context.create_module("test_func_debug");
        let mut debug = LlvmDebug::new(&context, &module, "test.js");

        let i32_type = context.i32_type();
        let fn_type = i32_type.fn_type(&[i32_type.into(), i32_type.into()], false);
        let func = module.add_function("test_func", fn_type, None);

        let mut mssa = crate::backend::mssa::MssaFunction::new(crate::backend::mssa::MType::I32);
        mssa.params.push((crate::backend::mssa::MValueId(100), crate::backend::mssa::MType::I32));
        mssa.params.push((crate::backend::mssa::MValueId(101), crate::backend::mssa::MType::I32));

        let entry = mssa.entry;
        let add = mssa.add_inst(entry, crate::backend::mssa::MOp::Add { ty: crate::backend::mssa::MType::I32, a: crate::backend::mssa::MValueId(100), b: crate::backend::mssa::MValueId(101) }, crate::backend::mssa::MType::I32);
        let _ret = mssa.add_inst(entry, crate::backend::mssa::MOp::Ret { val: Some(crate::backend::mssa::MValueId(add.0)) }, crate::backend::mssa::MType::Void);

        // A real compressed source map: flat index 0 is line 1, flat index 3
        // is line 7. An instruction with no entry of its own inherits the
        // last entry at or before it.
        let src_map = [(0u32, 1u32), (3, 7)];
        assert_eq!(line_at_flat_index(&src_map, 0), Some(1));
        assert_eq!(line_at_flat_index(&src_map, 2), Some(1));
        assert_eq!(line_at_flat_index(&src_map, 3), Some(7));
        assert_eq!(line_at_flat_index(&src_map, 9), Some(7));
        assert_eq!(line_at_flat_index(&[], 0), None);

        let mut lines = SourceLineMap::new();
        lines.insert(
            mssa.entry,
            SourceLocation {
                file: 1,
                line: line_at_flat_index(&src_map, 3).unwrap(),
                column: 0,
            },
        );

        let func_debug =
            build_function_debug_info(&mut debug, &mssa, &func, "test.js", &lines).unwrap();

        assert_eq!(func_debug.name, "jx_func_0");
        assert_eq!(func_debug.variables.len(), 2);
        assert!(func_debug.variables.contains_key("param_0"));
        assert!(func_debug.variables.contains_key("param_1"));
        // The entry block's line is the subprogram's line.
        assert_eq!(func_debug.locations.len(), 1);
    }

    #[test]
    fn test_source_location() {
        let loc = SourceLocation { file: 1, line: 42, column: 10 };
        assert_eq!(loc.line, 42);
        assert_eq!(loc.column, 10);
    }

    // =====================================================================
    // The DWARF reader, against a hand-built line program
    // =====================================================================

    /// A DWARF v4 `.debug_line` unit with one file and three rows, built byte
    /// by byte so the reader is tested against a known answer rather than
    /// against whatever an emitter happened to produce.
    fn handbuilt_line_section() -> Vec<u8> {
        // The header *after* the `header_length` field:
        //   min_inst_length 1, max_ops_per_inst 1, default_is_stmt 1,
        //   line_base -5, line_range 14, opcode_base 13, the twelve standard
        //   opcode lengths, one include directory (none), one file entry,
        //   then the terminating empty entry.
        let mut header = Vec::new();
        header.push(1); // min_inst_length
        header.push(1); // max_ops_per_inst
        header.push(1); // default_is_stmt
        header.push(0xfb); // line_base = -5
        header.push(14); // line_range
        header.push(13); // opcode_base
        header.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
        header.push(0); // end of include_directories
        header.extend_from_slice(b"a.js\0");
        header.push(1); // dir index
        header.push(0); // mtime
        header.push(0); // length
        header.push(0); // end of file_names

        // Program: set address 0x1000, emit line 5, advance 4, emit line 6,
        // copy, advance 8, end the sequence.
        let mut program = Vec::new();
        program.extend_from_slice(&[0x00, 0x09, 0x02]); // DW_LNE_set_address
        program.extend_from_slice(&0x1000u64.to_le_bytes());
        program.push(22); // special: line 1 -> 5, no advance
        program.extend_from_slice(&[0x02, 0x04]); // DW_LNS_advance_pc 4
        program.push(19); // special: line 5 -> 6, no advance
        program.push(0x01); // DW_LNS_copy
        program.extend_from_slice(&[0x02, 0x08]); // DW_LNS_advance_pc 8
        program.extend_from_slice(&[0x00, 0x01, 0x01]); // DW_LNE_end_sequence

        // unit_length counts everything after itself: version, header_length,
        // the header and the program.
        let unit_length = 2 + 4 + header.len() + program.len();
        let mut unit = Vec::new();
        unit.extend_from_slice(&(unit_length as u32).to_le_bytes());
        unit.extend_from_slice(&4u16.to_le_bytes()); // version
        unit.extend_from_slice(&(header.len() as u32).to_le_bytes()); // header_length
        unit.extend_from_slice(&header);
        unit.extend_from_slice(&program);
        unit
    }

    /// A full 64-byte ELF64 section header. The size is load-bearing: the
    /// header declares `e_shentsize = 64`, and a short header would shift every
    /// later one out from under the reader.
    fn section_header(name: u32, sh_type: u32, offset: usize, size: usize) -> Vec<u8> {
        let mut sh = Vec::with_capacity(64);
        sh.extend_from_slice(&name.to_le_bytes()); // sh_name
        sh.extend_from_slice(&sh_type.to_le_bytes()); // sh_type
        sh.extend_from_slice(&0u64.to_le_bytes()); // sh_flags
        sh.extend_from_slice(&0u64.to_le_bytes()); // sh_addr
        sh.extend_from_slice(&(offset as u64).to_le_bytes()); // sh_offset
        sh.extend_from_slice(&(size as u64).to_le_bytes()); // sh_size
        sh.extend_from_slice(&0u32.to_le_bytes()); // sh_link
        sh.extend_from_slice(&0u32.to_le_bytes()); // sh_info
        sh.extend_from_slice(&1u64.to_le_bytes()); // sh_addralign
        sh.extend_from_slice(&0u64.to_le_bytes()); // sh_entsize
        sh.resize(64, 0);
        sh
    }

    #[test]
    fn test_dwarf_reader_reads_a_handbuilt_line_program() {
        // Wrap the unit in the smallest ELF64 the section reader accepts, so
        // the whole path — ELF header, section headers, shstrtab, the line
        // program itself — is exercised.
        let debug = handbuilt_line_section();
        let shstrtab = {
            let mut s = Vec::new();
            s.push(0);
            s.extend_from_slice(b".shstrtab\0");
            s.extend_from_slice(b".debug_line\0");
            s
        };
        let shstr_off = 0x40usize;
        let debug_off = shstr_off + shstrtab.len();
        let shoff = debug_off + debug.len();

        let mut elf = vec![0u8; 64];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELF64
        elf[5] = 1; // little-endian
        elf[6] = 1; // EV_CURRENT
        elf.extend_from_slice(&shstrtab);
        elf.extend_from_slice(&debug);
        while elf.len() < shoff {
            elf.push(0);
        }
        // e_shoff at 0x28, e_shentsize/e_shnum/e_shstrndx at 0x3a.
        elf[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
        elf[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        elf[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes()); // NULL + 2 sections
        elf[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes()); // .shstrtab is #1

        // Section 0: all-zero NULL header.
        elf.extend_from_slice(&[0u8; 64]);
        // Section 1: .shstrtab.
        let mut sh = section_header(1, 3, shstr_off, shstrtab.len());
        elf.append(&mut sh);
        // Section 2: .debug_line.
        let mut sh = section_header(11, 1, debug_off, debug.len());
        elf.append(&mut sh);

        let names: Vec<String> = elf64_sections(&elf)
            .unwrap()
            .into_iter()
            .map(|(n, _, _)| n)
            .collect();
        assert!(names.contains(&".debug_line".to_string()), "{names:?}");
        assert!(names.contains(&".shstrtab".to_string()), "{names:?}");

        let rows = dwarf_line_table(&elf).expect("the hand-built line program parses");
        assert_eq!(rows.len(), 4, "{rows:?}");

        assert_eq!(rows[0].address, 0x1000);
        assert_eq!(rows[0].line, 5);
        assert_eq!(rows[0].file, 1);
        assert!(!rows[0].end_sequence);

        assert_eq!(rows[1].address, 0x1004);
        assert_eq!(rows[1].line, 6);

        assert_eq!(rows[2].address, 0x1004);
        assert_eq!(rows[2].line, 6);

        assert_eq!(rows[3].address, 0x100c);
        assert!(rows[3].end_sequence);

        // A lookup inside the range answers with the row that covers it.
        let at_1002 = dwarf_lookup_line(&elf, 0x1002).expect("0x1002 is covered");
        assert_eq!(at_1002.line, 5);
        let at_1008 = dwarf_lookup_line(&elf, 0x1008).expect("0x1008 is covered");
        assert_eq!(at_1008.line, 6);
        // Past the end of the sequence, nothing answers.
        assert!(dwarf_lookup_line(&elf, 0x1010).is_none());
        // Before the first row, nothing answers.
        assert!(dwarf_lookup_line(&elf, 0x0ff0).is_none());
    }

    #[test]
    fn test_dwarf_reader_rejects_non_elf_and_missing_sections() {
        assert!(elf64_sections(b"not an object at all").is_err());
        assert!(dwarf_line_table(b"not an object at all").is_err());
        // A valid ELF with no `.debug_line` says so rather than inventing rows.
        let mut elf = vec![0u8; 64];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[0x28..0x30].copy_from_slice(&0u64.to_le_bytes());
        assert!(dwarf_line_table(&elf).is_err());
    }

    // =====================================================================
    // Unwind metadata (BASELINE F2 / C4)
    // =====================================================================

    use crate::backend::mssa::continuation::frame::FrameLayout;
    use crate::backend::mssa::continuation::{build_exit_state_table, ExitKind};
    use crate::backend::mssa::{ContinuationLink, MOp, MType, MValueId};

    /// A function with one trap and one deopt, so the exit table has two
    /// states a continuation link can land on.
    fn unwind_mfunc() -> crate::backend::mssa::MFunction {
        let mut f = crate::backend::mssa::MFunction::new(MType::I64);
        f.params.push((MValueId(100), MType::Ptr));
        f.params.push((MValueId(101), MType::I64));
        let entry = f.entry;
        let _ = f.add_inst(entry, MOp::Trap { trap_id: 42 }, MType::Void);
        let _ = f.add_inst(
            entry,
            MOp::Deopt { continuation: 7, values: vec![MValueId(101)] },
            MType::Void,
        );
        f
    }

    fn unwind_info(func_id: u32, frame_size: u32) -> UnwindInfo {
        let mut spill_map = HashMap::new();
        spill_map.insert(ValueId(101), 8u32);
        UnwindInfo {
            func_id: FuncId(func_id),
            frame_size,
            spill_map,
            gc_ref_offsets: vec![16],
            continuation_links: vec![ContinuationLink {
                from_state: StateId(1),
                to_state: StateId(42),
                kind: ContKind::Deopt,
            }],
        }
    }

    #[test]
    fn unwind_metadata_emits_and_round_trips() {
        let context = Context::create();
        let module = context.create_module("test_unwind");
        let mfunc = unwind_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let table = build_exit_state_table(&mfunc, &layout, 0x1000);
        let unwind = unwind_info(3, 64);

        verify_unwind_coverage(&unwind, &table).expect("a well-formed frame must verify");
        emit_unwind_metadata(&module, &unwind).expect("metadata must attach");

        let nodes = module.get_global_metadata(UNWIND_METADATA_KEY);
        assert_eq!(nodes.len(), 1, "one function, one node");
        // func_id, frame_size, spill_count, 1 spill, gc_ref_count, 1 offset,
        // link_count, 1 link.
        assert_eq!(nodes[0].get_node_size(), Some(8));
    }

    #[test]
    fn unwind_metadata_is_deterministic() {
        // Two builds of the same function must produce byte-identical
        // metadata, or a packager cannot compare artifacts.
        let mut a = HashMap::new();
        a.insert(ValueId(30), 8u32);
        a.insert(ValueId(10), 0u32);
        a.insert(ValueId(20), 24u32);
        let mut b = HashMap::new();
        b.insert(ValueId(20), 24u32);
        b.insert(ValueId(10), 0u32);
        b.insert(ValueId(30), 8u32);

        let context = Context::create();
        let m1 = context.create_module("test_unwind_a");
        let m2 = context.create_module("test_unwind_b");
        let mut ua = unwind_info(1, 64);
        ua.spill_map = a;
        let mut ub = unwind_info(1, 64);
        ub.spill_map = b;
        emit_unwind_metadata(&m1, &ua).unwrap();
        emit_unwind_metadata(&m2, &ub).unwrap();

        let print = |m: &Module<'_>| {
            m.get_global_metadata(UNWIND_METADATA_KEY)
                .into_iter()
                .next()
                .map(|n| n.print_to_string().to_string())
                .unwrap_or_default()
        };
        assert_eq!(
            print(&m1),
            print(&m2),
            "metadata must not depend on HashMap iteration order"
        );
    }

    #[test]
    fn unwind_coverage_rejects_a_gc_ref_outside_the_frame() {
        let mfunc = unwind_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let table = build_exit_state_table(&mfunc, &layout, 0x1000);
        let mut unwind = unwind_info(1, 64);
        unwind.gc_ref_offsets = vec![64];
        let err = verify_unwind_coverage(&unwind, &table)
            .expect_err("a root outside the frame must be rejected");
        assert!(
            matches!(
                err,
                UnwindCoverageError::GcRefOutsideFrame { offset: 64, frame_size: 64 }
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn unwind_coverage_rejects_an_unaligned_frame() {
        let mfunc = unwind_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let table = build_exit_state_table(&mfunc, &layout, 0x1000);
        let unwind = unwind_info(1, 63);
        let err = verify_unwind_coverage(&unwind, &table)
            .expect_err("a misaligned frame must be rejected");
        assert!(
            matches!(err, UnwindCoverageError::UnalignedFrame { frame_size: 63 }),
            "got {err:?}"
        );
    }

    #[test]
    fn unwind_coverage_rejects_a_dangling_deopt_link() {
        let mfunc = unwind_mfunc();
        let layout = FrameLayout::new(&mfunc);
        let table = build_exit_state_table(&mfunc, &layout, 0x1000);
        let mut unwind = unwind_info(1, 64);
        unwind.continuation_links[0].to_state = StateId(4242);
        let err = verify_unwind_coverage(&unwind, &table)
            .expect_err("a link landing nowhere must be rejected");
        assert!(
            matches!(
                err,
                UnwindCoverageError::MissingDeoptTarget { state } if state == StateId(4242)
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn cont_kind_tags_are_distinct() {
        let tags = [
            cont_kind_tag(ContKind::Normal),
            cont_kind_tag(ContKind::Exception),
            cont_kind_tag(ContKind::Deopt),
            cont_kind_tag(ContKind::OsrEntry),
            cont_kind_tag(ContKind::OsrExit),
        ];
        let mut sorted = tags.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), tags.len(), "every kind needs its own tag");
    }
}
