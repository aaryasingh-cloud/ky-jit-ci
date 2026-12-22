//! Cranelift object emission and the tiny static linker.
//!
//! `cranelift-module` + `cranelift-object` turn the IR functions a
//! [`crate::backend::cranelift::CraneliftBuilder`] produced into a
//! relocatable object file. There is deliberately **no** `cranelift-jit`
//! dependency: BASELINE forbids runtime code generation, so the object is
//! linked into a flat image by [`link_text_image`] and installed through the
//! same W^X path the LLVM backend uses.
//!
//! # What is shared with the LLVM backend
//!
//! * **The emitted shape.** `cranelift-object`'s x86-64 backend emits
//!   `R_X86_64_PC32`/`R_X86_64_PLT32` relocations against a `.symtab`, which
//!   is exactly the shape [`crate::backend::llvm::emit::link_text_image`]
//!   parses. The linker below is therefore the same algorithm, written out
//!   again so this backend does not depend on the `llvm-backend` feature
//!   being enabled.
//! * **PIC, not static.** The LLVM emitter builds its target machine with
//!   `RelocMode::PIC` for the same reason the object module is built from a
//!   PIC ISA: the linked image is mmap'd at an address no linker chose, so
//!   every reference to a non-text section must be rip-relative.
//! * **Unresolved externals.** Runtime helpers (`jx_rt_*`, `jx_trap`,
//!   `jx_throw`, `jx_deopt`, `jx_safepoint`) are declared
//!   [`Linkage::Import`], which puts them in `.symtab` as undefined. They are
//!   returned to the caller to patch after install, exactly as on the LLVM
//!   path.
//!
//! # Declaration order is the ABI
//!
//! The builder names each function `UserFuncName::user(0, i)` where `i` is
//! its index in declaration order, and resolves direct calls through
//! `UserExternalName::new(0, extern_base + position)`. Both only work if the
//! emitter assigns `FuncId`s in that same order, so [`CraneliftEmitter::compile`]
//! declares every function of the image first (entry, then companions), and
//! only then the externs.

use crate::artifact::format::StackMap;
use crate::backend::cranelift::builder::CraneliftBuilder;
use crate::backend::cranelift::debug::{self, DwarfRow};
use crate::backend::mssa::{Relocation, UnwindInfo};
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::isa::OwnedTargetIsa;
use cranelift_codegen::Context;
use cranelift_module::{DataDescription, Linkage, Module, ModuleReloc};
use cranelift_object::{ObjectBuilder, ObjectModule};
use cranelift_object::object::write::SectionKind;
use std::collections::HashMap;

/// Emitted object file with metadata.
///
/// Structurally the LLVM backend's `EmittedObject`: the same fields, the same
/// types, so a consumer that handles one handles the other.
#[derive(Debug, Clone)]
pub struct EmittedObject {
    /// Raw object file bytes (ELF on this host).
    pub code: Vec<u8>,
    /// Relocations for code and data.
    ///
    /// Empty, as on the LLVM path: the object file carries its own
    /// relocations and [`link_text_image`] reads them from there. Keeping the
    /// field means a consumer does not have to know which backend produced
    /// the bytes.
    pub relocations: Vec<Relocation>,
    /// Stack maps for GC, in artifact form.
    pub stack_maps: Vec<StackMap>,
    /// Unwind information for exception handling.
    pub unwind_info: UnwindInfo,
}

/// Compiles built IR functions into a relocatable object.
///
/// The emitter owns the ISA and the `ObjectModule`; the builder owns the IR.
/// They meet once, in [`Self::compile`], which declares the whole image,
/// defines it, and writes the object bytes.
pub struct CraneliftEmitter {
    isa: OwnedTargetIsa,
    module: ObjectModule,
    /// Symbol of the entry function, recorded for the caller's convenience.
    entry_symbol: String,
    /// `FuncId` of each declared function, in declaration order.
    func_ids: Vec<cranelift_module::FuncId>,
    /// Extern symbols declared after the image's own functions.
    extern_ids: Vec<cranelift_module::FuncId>,
    /// An already-encoded JXGM GC stack map section, written into the object
    /// as its `.jxgcstackmaps` section. `None` leaves the object exactly as
    /// it was, which is what the in-memory install path wants: the maps it
    /// needs are already in the manifest it installs from.
    gc_section: Option<Vec<u8>>,
    /// File name to record in the emitted `.debug_line`/`.debug_info`, or
    /// `None` to emit no debug sections at all.
    ///
    /// The default is `None`, so an artifact built without asking for debug
    /// info is byte-identical to one built before this field existed. Asking
    /// for it adds three non-allocatable sections and changes nothing else —
    /// not the code bytes, not the relocations, not the linked image (the
    /// linker below only lays out `SHF_ALLOC` sections, and `.debug_*` carry
    /// no such flag).
    debug_file: Option<String>,
    /// An already-rendered proof-gated emit record, written into the object
    /// as its `.jxproof` section. `None` leaves the object exactly as it
    /// was, which is what every stock emission wants: the record is opt-in
    /// (`JX_PROOF_GATED_EMIT`), and a build that did not ask for it is
    /// byte-identical to one that never heard of the stage.
    proof_record: Option<Vec<u8>>,
}

impl CraneliftEmitter {
    /// An emitter for `isa`, naming the object module `module_name`.
    ///
    /// Returns an error only when the ISA's binary format is one
    /// `cranelift-object` cannot emit (Wasm); every host target is fine.
    pub fn new(isa: OwnedTargetIsa, module_name: &str) -> Result<Self, String> {
        // `OwnedTargetIsa` is an `Arc`, so the emitter keeps its own handle
        // for `Self::isa` while the module takes the one it needs.
        let kept = isa.clone();
        let builder = ObjectBuilder::new(
            isa,
            module_name.as_bytes().to_vec(),
            cranelift_module::default_libcall_names(),
        )
        .map_err(|e| format!("cranelift: cannot build an object module: {e}"))?;
        Ok(Self {
            isa: kept,
            module: ObjectModule::new(builder),
            entry_symbol: String::new(),
            func_ids: Vec::new(),
            extern_ids: Vec::new(),
            gc_section: None,
            debug_file: None,
            proof_record: None,
        })
    }

    /// The entry symbol of the last compiled image.
    pub fn entry_symbol(&self) -> &str {
        &self.entry_symbol
    }

    /// The ISA this emitter compiles with.
    pub fn isa(&self) -> &dyn cranelift_codegen::isa::TargetIsa {
        &*self.isa
    }

    /// Attach an encoded JXGM GC stack map section to the object.
    ///
    /// The bytes are written as the `.jxgcstackmaps` section of the emitted
    /// object, so the maps travel *inside* the artifact: a loader reads them
    /// off the bytes on disk with no compiler present. Nothing in the emitted
    /// code references the section, so it is additive — a linker that keeps
    /// non-allocatable sections ships the maps and one that drops them loses
    /// metadata only, never correctness.
    ///
    /// The caller is responsible for validating the bytes first (see
    /// [`crate::backend::cranelift::gc::artifact_gc_section_bytes`]); this
    /// method writes what it is given and checks nothing.
    pub fn with_gc_section(mut self, bytes: Vec<u8>) -> Self {
        self.gc_section = Some(bytes);
        self
    }

    /// Record `file_name` in the emitted `.debug_line` and `.debug_info`.
    ///
    /// The rows themselves come from the builder: a
    /// [`CraneliftBuilder::with_source_lines`] map is turned into a
    /// `SourceLoc` per Cranelift instruction, the compiler reports the machine
    /// range each tag covers, and those ranges become the line table (see
    /// [`crate::backend::cranelift::debug`]). Asking for debug info without
    /// supplying a map therefore emits nothing — there is no line to record,
    /// and inventing one is not an option.
    ///
    /// `file_name` is recorded verbatim as the unit's single file entry. It is
    /// not resolved against the filesystem: the emitted bytes must not depend
    /// on where the compiler ran.
    pub fn with_debug_info(mut self, file_name: &str) -> Self {
        self.debug_file = Some(file_name.to_string());
        self
    }

    /// Attach an already-rendered proof-gated emit record to the object.
    ///
    /// The bytes are written as the `.jxproof` ELF section of the emitted
    /// object — the same section name, and the same "bytes on disk referenced
    /// by nothing" shape, the LLVM backend's private record global produces.
    /// The manifest hashes the object, so neither half can be swapped without
    /// the other noticing, which is how an artifact states that its code came
    /// out of the proof-gated stage rather than the stock one.
    ///
    /// The record is *rendered* by the caller (see
    /// [`crate::backend::cranelift::proof_gated::ProofGatedEmitReport::record_bytes`])
    /// and checked by nothing here: this method writes what it is given, and
    /// the bytes are a pure function of the stage's own account, so two emits
    /// of the same image produce the same object.
    ///
    /// Additive by construction: nothing in the emitted code references the
    /// section, and the linker below only lays out `SHF_ALLOC` sections, so a
    /// linked image carrying the record is the same image as one without it.
    pub fn with_proof_gated_record(mut self, bytes: Vec<u8>) -> Self {
        self.proof_record = Some(bytes);
        self
    }

    /// Declare, define and emit one image.
    ///
    /// `builder` must already have run `build_function` for the unit; its
    /// `functions()` are in declaration order, which is the order the FuncIds
    /// are handed out in (see the module docs).
    ///
    /// Every function is declared [`Linkage::Local`]: the image is linked
    /// flat in memory by [`link_text_image`], which resolves symbols by name
    /// out of `.symtab` and never needs one of them to be globally visible.
    /// A caller that hands the object to a *real* linker wants the opposite —
    /// see [`Self::compile_exported`].
    pub fn compile(
        self,
        builder: &CraneliftBuilder,
        mssa: &crate::backend::mssa::MssaFunction,
    ) -> Result<EmittedObject, String> {
        self.compile_with(builder, mssa, Linkage::Local)
    }

    /// [`Self::compile`] with the entry function declared [`Linkage::Export`].
    ///
    /// A standalone artifact is linked by a C compiler acting as a linker, and
    /// a `Local` symbol is invisible across object files: the shim's
    /// `extern ... jx_func_0(void)` would not resolve. Exporting the entry —
    /// and only the entry — is exactly what the LLVM artifact path does, and
    /// leaves companions local so a direct call between them still resolves
    /// inside the object.
    pub fn compile_exported(
        self,
        builder: &CraneliftBuilder,
        mssa: &crate::backend::mssa::MssaFunction,
    ) -> Result<EmittedObject, String> {
        self.compile_with(builder, mssa, Linkage::Export)
    }

    fn compile_with(
        mut self,
        builder: &CraneliftBuilder,
        mssa: &crate::backend::mssa::MssaFunction,
        entry_linkage: Linkage,
    ) -> Result<EmittedObject, String> {
        self.entry_symbol = builder.entry_symbol().to_string();

        // 1. Declare every function of the image first, so a direct call from
        //    one to another resolves inside this object rather than becoming
        //    an unresolved external.
        for (index, (symbol, func)) in builder.functions().iter().enumerate() {
            // The entry is the one symbol a standalone link names; everything
            // else stays local unless the caller asked otherwise.
            let linkage = if index == 0 { entry_linkage } else { Linkage::Local };
            let id = self
                .module
                .declare_function(symbol, linkage, &func.signature)
                .map_err(|e| format!("cranelift: cannot declare {symbol}: {e}"))?;
            self.func_ids.push(id);
        }

        // 2. Then the externs. Their declared signature is bookkeeping only:
        //    the object's relocations reference the *symbol name*, and the
        //    calling function carries the real signature in its own imported
        //    `SigRef`. `Linkage::Import` is what puts them in `.symtab` as
        //    undefined, which is what `extract_undefined_symbols` and the
        //    post-install patcher look for.
        for symbol in builder.extern_symbols() {
            let sig = cranelift_codegen::ir::Signature::new(
                self.module.isa().default_call_conv(),
            );
            let id = self
                .module
                .declare_function(symbol, Linkage::Import, &sig)
                .map_err(|e| format!("cranelift: cannot declare extern {symbol}: {e}"))?;
            self.extern_ids.push(id);
        }

        // 3. Define each function. `define_function` compiles `ctx.func`, so
        //    the built IR is moved into a fresh context per function.
        //
        //    The compilation is driven here rather than through
        //    `Module::define_function` for exactly one reason: the compiled
        //    code's source-location ranges are only reachable from the
        //    `Context`, and `define_function` consumes the context's result
        //    internally. Everything after `ctx.compile` is the same sequence
        //    `cranelift-object`'s own `define_function_with_control_plane`
        //    runs, call for call, so the emitted bytes are identical — only
        //    the rows are additionally kept.
        let mut ctx: Context = self.module.make_context();
        // `(function index, row, function-relative end)`, in emission order.
        // The `.text` offset of each function is not known until the object is
        // finished, so the addresses are filled in afterwards — which is why
        // the index travels with the row rather than the offset being added
        // here.
        let mut rows: Vec<(usize, DwarfRow, u64)> = Vec::new();
        for (index, (symbol, func)) in builder.functions().iter().enumerate() {
            let id = *self
                .func_ids
                .get(index)
                .ok_or_else(|| format!("cranelift: {symbol} was never declared"))?;
            self.module.clear_context(&mut ctx);
            ctx.func = func.clone();
            ctx.compile(&*self.isa, &mut ControlPlane::default())
                .map_err(|e| format!("cranelift: cannot compile {symbol}: {e:?}"))?;
            let compiled = ctx
                .compiled_code()
                .ok_or_else(|| format!("cranelift: {symbol} produced no compiled code"))?;
            // The builder's table for this function, or an empty one: a
            // function the caller supplied no provenance for decodes to no
            // slot at all and contributes no rows.
            let table = builder.source_locations(index).unwrap_or(&[]);
            for srcloc in compiled.buffer.get_srclocs_sorted() {
                let Some(slot) = debug::decode_source_loc(srcloc.loc.bits(), table.len()) else {
                    // A range Cranelift synthesized rather than lowered: the
                    // prologue, or an instruction the compiler introduced. It
                    // has no source line, so it gets no row.
                    continue;
                };
                let location = table[slot];
                rows.push((
                    index,
                    DwarfRow {
                        // The function-relative start, for now: the object's
                        // symbol values are not known until it is finished.
                        address: srcloc.start as u64,
                        line: location.line,
                        column: location.column,
                        file: location.file,
                        end_sequence: false,
                    },
                    srcloc.end as u64,
                ));
            }
            let relocs = compiled
                .buffer
                .relocs()
                .iter()
                .map(|reloc| ModuleReloc::from_mach_reloc(reloc, &ctx.func, id))
                .collect::<Vec<_>>();
            self.module
                .define_function_bytes(
                    id,
                    compiled.buffer.alignment as u64,
                    compiled.buffer.data(),
                    &relocs,
                )
                .map_err(|e| format!("cranelift: cannot compile {symbol}: {e}"))?;
        }

        // 4. The JXGM GC stack map section, as image-side data. A data object
        //    in a custom section is the same shape the LLVM backend's private
        //    constant global produces: bytes on disk, referenced by nothing.
        if let Some(bytes) = self.gc_section.take() {
            let data_id = self
                .module
                .declare_data(
                    crate::backend::cranelift::gc::GC_STACK_MAP_SECTION_GLOBAL,
                    Linkage::Local,
                    false,
                    false,
                )
                .map_err(|e| {
                    format!(
                        "cranelift: cannot declare the GC stack map section: {e}"
                    )
                })?;
            let mut desc = DataDescription::new();
            desc.define(bytes.into_boxed_slice());
            desc.set_align(1);
            desc.set_segment_section(
                "",
                crate::backend::cranelift::gc::GC_STACK_MAP_SECTION_NAME,
            );
            self.module.define_data(data_id, &desc).map_err(|e| {
                format!("cranelift: cannot write the GC stack map section: {e}")
            })?;
        }

        // 4b. The proof-gated emit record, the same way: a data object in its
        //     own section, referenced by nothing, so the manifest's hashes
        //     cover it. Written at module level rather than after the
        //     per-function compilation because a module-level data object is
        //     not something the compiler's own passes can drop — which is why
        //     the GC section rides the same way.
        if let Some(bytes) = self.proof_record.take() {
            let data_id = self
                .module
                .declare_data(
                    crate::backend::cranelift::proof_gated::PROOF_GATED_RECORD_GLOBAL,
                    Linkage::Local,
                    false,
                    false,
                )
                .map_err(|e| {
                    format!("cranelift: cannot declare the proof-gated record: {e}")
                })?;
            let mut desc = DataDescription::new();
            desc.define(bytes.into_boxed_slice());
            desc.set_align(1);
            desc.set_segment_section(
                "",
                crate::backend::cranelift::proof_gated::PROOF_GATED_RECORD_SECTION,
            );
            self.module.define_data(data_id, &desc).map_err(|e| {
                format!("cranelift: cannot write the proof-gated record: {e}")
            })?;
        }

        // 5. Write the object.
        let mut product = self.module.finish();

        // 6. Debug info, if it was asked for and there is anything to say.
        //    The symbol values are only available now: in a relocatable
        //    object `st_value` is section-relative, so a function's first
        //    instruction sits at `symbol value + srcloc.start`.
        if let Some(file_name) = self.debug_file.take() {
            let mut addressed: Vec<DwarfRow> = Vec::with_capacity(rows.len());
            // One past the last byte of code any row describes, in `.text`
            // coordinates. The end-sequence row closes the table there, so a
            // debugger asked about an address beyond it gets "no line" rather
            // than the last row's line.
            let mut text_end: u64 = 0;
            for (index, mut row, rel_end) in rows {
                let id = *self.func_ids.get(index).ok_or_else(|| {
                    "cranelift: a compiled function lost its FuncId".to_string()
                })?;
                // `function_symbol` panics on an undefined function; every id
                // here was declared in step 1 and defined in step 3, so it is
                // defined.
                let symbol = product.function_symbol(id);
                let base = product.object.symbol(symbol).value;
                row.address += base;
                text_end = text_end.max(base + rel_end);
                addressed.push(row);
            }
            addressed.sort_by_key(|r| r.address);
            if !addressed.is_empty() {
                for (name, bytes) in debug::build_debug_sections(&file_name, &addressed, text_end) {
                    let section = product.object.add_section(
                        Vec::new(),
                        name.as_bytes().to_vec(),
                        SectionKind::Debug,
                    );
                    product.object.append_section_data(section, &bytes, 1);
                }
            }
        }

        let code = product
            .emit()
            .map_err(|e| format!("cranelift: cannot write object: {e}"))?;

        Ok(EmittedObject {
            code,
            relocations: Vec::new(),
            stack_maps: builder.native_stack_maps(mssa),
            // The LLVM emitter reports one unwind record per object and fills
            // it with defaults; here the entry function's real record is
            // available, so it is used instead. Same type, same field, so a
            // consumer handles both.
            unwind_info: mssa.build_unwind_info(crate::backend::mssa::FuncId(0)),
        })
    }
}

// ---------------------------------------------------------------------------
// Tiny static linker for emitted objects. Same algorithm as the LLVM
// backend's: lay out the SHF_ALLOC sections contiguously in one executable
// image and apply the PC32/PLT32 relocations, so rip-relative references
// resolve. External (undefined) symbols are returned for the caller to patch
// post-install.
// ---------------------------------------------------------------------------

/// A linked, executable image plus the entry offset and unresolved externals.
#[derive(Debug, Clone)]
pub struct LinkedImage {
    pub image: Vec<u8>,
    /// Offset of the entry symbol within `image`.
    pub entry: u64,
    /// Unresolved external symbols: (offset within image of the rel32 field,
    /// symbol name) — patch these after install (W^X) with the real target.
    pub externals: Vec<ElfRelocation>,
}

/// One ELF relocation: byte offset within `.text` and the symbol it targets.
///
/// `addend` is the relocation's own addend (for `R_X86_64_PC32`/`PLT32` it is
/// `-4`). A patcher that resolves the symbol later MUST apply it, or every
/// patched call lands four bytes off its target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElfRelocation {
    pub offset: u64,
    pub symbol: String,
    pub addend: i64,
}

const SHT_NOBITS: u32 = 8;
const SHF_ALLOC: u64 = 0x2;
const R_X86_64_PC32: u64 = 2;
const R_X86_64_PLT32: u64 = 4;

fn u16le(b: &[u8], off: usize) -> u16 {
    b.get(off..off + 2)
        .and_then(|s| <[u8; 2]>::try_from(s).ok())
        .map(u16::from_le_bytes)
        .unwrap_or(0)
}
fn u32le(b: &[u8], off: usize) -> u32 {
    b.get(off..off + 4)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map(u32::from_le_bytes)
        .unwrap_or(0)
}
fn u64le(b: &[u8], off: usize) -> u64 {
    b.get(off..off + 8)
        .and_then(|s| <[u8; 8]>::try_from(s).ok())
        .map(u64::from_le_bytes)
        .unwrap_or(0)
}

/// Extract (`.text` bytes, `symbol`'s offset within `.text`) from an ELF64
/// relocatable object. In a `.o`, `st_value` is section-relative, so the
/// function's entry point is `text_base + returned_offset`.
pub fn extract_text_and_symbol(obj: &[u8], symbol: &str) -> Result<(Vec<u8>, u64), String> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" {
        return Err("not an ELF file".into());
    }
    if obj[4] != 2 {
        return Err("not ELF64".into());
    }
    let shoff = u64le(obj, 0x28) as usize;
    let shentsize = u16le(obj, 0x3a) as usize;
    let shnum = u16le(obj, 0x3c) as usize;
    let shstrndx = u16le(obj, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("ELF section table overflow")?)
        .ok_or("ELF section table overflow")?;
    if table_end > obj.len() {
        return Err("ELF section table out of bounds".into());
    }

    let sh = |i: usize| &obj[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names_start = u64le(shstr, 0x18) as usize;
    let names_len = u64le(shstr, 0x20) as usize;
    let names_end = names_start.checked_add(names_len).ok_or("ELF strtab overflow")?;
    if names_end > obj.len() {
        return Err("ELF strtab out of bounds".into());
    }
    let names = &obj[names_start..names_end];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else {
            return String::new();
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };

    let mut text: Option<(usize, usize)> = None;
    let mut symtab: Option<(usize, usize, usize)> = None;
    for i in 0..shnum {
        match sec_name(i).as_str() {
            ".text" => text = Some((u64le(sh(i), 0x18) as usize, u64le(sh(i), 0x20) as usize)),
            ".symtab" => {
                symtab = Some((
                    u64le(sh(i), 0x18) as usize,
                    u64le(sh(i), 0x20) as usize,
                    u16le(sh(i), 0x28) as usize,
                ))
            }
            _ => {}
        }
    }
    let (toff, tlen) = text.ok_or("no .text section")?;
    let text_end = toff.checked_add(tlen).ok_or("ELF .text overflow")?;
    if text_end > obj.len() {
        return Err("ELF .text out of bounds".into());
    }
    let text_bytes = obj[toff..text_end].to_vec();

    let (soff, slen, slink) = symtab.ok_or("no .symtab")?;
    if slink >= shnum {
        return Err("ELF symtab link out of bounds".into());
    }
    let strs = sh(slink);
    let str_start = u64le(strs, 0x18) as usize;
    let str_len = u64le(strs, 0x20) as usize;
    let str_end = str_start.checked_add(str_len).ok_or("ELF symstr overflow")?;
    if str_end > obj.len() {
        return Err("ELF symstr out of bounds".into());
    }
    let strtab = &obj[str_start..str_end];
    let sym_end = soff.checked_add(slen).ok_or("ELF symtab overflow")?;
    if sym_end > obj.len() {
        return Err("ELF symtab out of bounds".into());
    }
    let n = slen / 24;
    for i in 0..n {
        let e = &obj[soff + i * 24..soff + (i + 1) * 24];
        let name_off = u32le(e, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else {
            continue;
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        if &rest[..end] == symbol.as_bytes() {
            return Ok((text_bytes, u64le(e, 8))); // st_value
        }
    }
    Err(format!("symbol {symbol} not found"))
}

/// Names an ELF64 relocatable object leaves undefined (its imports).
///
/// Same contract as the LLVM backend's: a standalone AOT artifact must ship
/// none of these for the *guest* code, because an unresolved runtime helper
/// would be linked into an image that jumps to an address nothing defines.
pub fn extract_undefined_symbols(obj: &[u8]) -> Result<Vec<String>, String> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" || obj[4] != 2 {
        return Err("not an ELF64 file".into());
    }
    let shoff = u64le(obj, 0x28) as usize;
    let shentsize = u16le(obj, 0x3a) as usize;
    let shnum = u16le(obj, 0x3c) as usize;
    let shstrndx = u16le(obj, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > obj.len() {
        return Err("ELF section table out of bounds".into());
    }
    let sh = |i: usize| &obj[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names_start = u64le(shstr, 0x18) as usize;
    let names_len = u64le(shstr, 0x20) as usize;
    let names_end = names_start.checked_add(names_len).ok_or("ELF strtab overflow")?;
    if names_end > obj.len() {
        return Err("ELF strtab out of bounds".into());
    }
    let names = &obj[names_start..names_end];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else {
            return String::new();
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };

    let mut symtab: Option<(usize, usize, usize)> = None; // (offset, size, strtab link)
    for i in 0..shnum {
        if sec_name(i) == ".symtab" {
            symtab = Some((
                u64le(sh(i), 0x18) as usize,
                u64le(sh(i), 0x20) as usize,
                u16le(sh(i), 0x28) as usize,
            ));
        }
    }
    let Some((soff, slen, slink)) = symtab else {
        return Ok(Vec::new());
    };
    if slink >= shnum {
        return Err("ELF symtab link out of bounds".into());
    }
    let strs = sh(slink);
    let str_start = u64le(strs, 0x18) as usize;
    let str_len = u64le(strs, 0x20) as usize;
    let str_end = str_start.checked_add(str_len).ok_or("ELF symstr overflow")?;
    if str_end > obj.len() {
        return Err("ELF symstr out of bounds".into());
    }
    let strtab = &obj[str_start..str_end];
    let sym_end = soff.checked_add(slen).ok_or("ELF symtab overflow")?;
    if sym_end > obj.len() {
        return Err("ELF symtab out of bounds".into());
    }

    let mut out: Vec<String> = Vec::new();
    let n = slen / 24;
    for i in 0..n {
        let e = &obj[soff + i * 24..soff + (i + 1) * 24];
        // An import is a *named* symbol with no defining section
        // (`st_shndx == SHN_UNDEF (0)`). `st_value` is 0 for every undefined
        // symbol in a relocatable object, so it must not be used to filter
        // them out.
        if u16le(e, 6) != 0 {
            continue;
        }
        let name_off = u32le(e, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else {
            continue;
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        let name = String::from_utf8_lossy(&rest[..end]).into_owned();
        if !name.is_empty() && !out.iter().any(|s| s == &name) {
            out.push(name);
        }
    }
    out.sort();
    Ok(out)
}

/// Structural facts about an ELF64 image, read the way `readelf` reads them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElfImageInfo {
    /// `e_type`: 1 = relocatable object, 2 = shared/PIE, 3 = plain EXEC.
    pub e_type: u16,
    /// `e_machine`: 62 = x86-64.
    pub e_machine: u16,
    /// `e_entry`, or 0 for a relocatable object.
    pub entry: u64,
    /// Number of `PT_LOAD` program headers.
    pub load_segments: usize,
    /// Total size of the file.
    pub file_size: usize,
}

/// Read the ELF64 header and program-header table of `bytes`.
pub fn elf_image_info(bytes: &[u8]) -> Result<ElfImageInfo, String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" {
        return Err("not an ELF file".into());
    }
    if bytes[4] != 2 {
        return Err("not ELF64".into());
    }
    let phoff = u64le(bytes, 0x20) as usize;
    let phentsize = u16le(bytes, 0x36) as usize;
    let phnum = u16le(bytes, 0x38) as usize;
    let mut load_segments = 0usize;
    if phoff != 0 && phnum != 0 && phentsize >= 56 {
        let end = phoff
            .checked_add(phnum.checked_mul(phentsize).ok_or("overflow")?)
            .ok_or("overflow")?;
        if end > bytes.len() {
            return Err("ELF program header table out of bounds".into());
        }
        for i in 0..phnum {
            if u32le(bytes, phoff + i * phentsize) == 1 {
                load_segments += 1;
            }
        }
    }
    Ok(ElfImageInfo {
        e_type: u16le(bytes, 0x10),
        e_machine: u16le(bytes, 0x12),
        entry: u64le(bytes, 0x18),
        load_segments,
        file_size: bytes.len(),
    })
}

/// Link an ELF64 relocatable object into a single executable image.
///
/// The algorithm is the LLVM backend's, step for step, because
/// `cranelift-object` emits exactly the shape it expects: SHF_ALLOC sections
/// (`.text`, plus `.rodata`/`.data` when the unit has constants), a
/// `.symtab` with section-relative `st_value`, and `SHT_RELA` sections whose
/// entries are 24-byte `r_offset`/`r_info`/`r_addend` triples.
pub fn link_text_image(obj: &[u8], entry_symbol: &str) -> Result<LinkedImage, String> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" || obj[4] != 2 {
        return Err("not an ELF64 file".into());
    }
    let shoff = u64le(obj, 0x28) as usize;
    let shentsize = u16le(obj, 0x3a) as usize;
    let shnum = u16le(obj, 0x3c) as usize;
    let shstrndx = u16le(obj, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > obj.len() {
        return Err("ELF section table out of bounds".into());
    }
    let sh = |i: usize| &obj[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names_start = u64le(shstr, 0x18) as usize;
    let names_len = u64le(shstr, 0x20) as usize;
    let names_end = names_start.checked_add(names_len).ok_or("ELF strtab overflow")?;
    if names_end > obj.len() {
        return Err("ELF strtab out of bounds".into());
    }
    let names = &obj[names_start..names_end];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else {
            return String::new();
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };

    // 1. Collect SHF_ALLOC sections and lay them out.
    let mut image: Vec<u8> = Vec::new();
    let mut image_off = vec![0u64; shnum];
    for i in 0..shnum {
        let flags = u64le(sh(i), 8);
        let ty = u32le(sh(i), 4);
        let size = u64le(sh(i), 0x20) as usize;
        if flags & SHF_ALLOC == 0 {
            continue;
        }
        let align = u64le(sh(i), 0x30).max(1).min(64) as usize;
        let off = (image.len() + align - 1) & !(align - 1);
        image.resize(off, 0);
        image_off[i] = off as u64;
        if ty != SHT_NOBITS {
            let start = u64le(sh(i), 0x18) as usize;
            let end = start.checked_add(size).ok_or("overflow")?;
            if end > obj.len() {
                return Err("ELF section out of bounds".into());
            }
            image.extend_from_slice(&obj[start..end]);
        } else {
            image.resize(off + size, 0);
        }
    }

    // 2. Resolve symbols to image offsets.
    let mut symtab: Option<(usize, usize, usize)> = None;
    for i in 0..shnum {
        if sec_name(i) == ".symtab" {
            symtab = Some((
                u64le(sh(i), 0x18) as usize,
                u64le(sh(i), 0x20) as usize,
                u16le(sh(i), 0x28) as usize,
            ));
        }
    }
    let (soff, slen, slink) = symtab.ok_or("no .symtab")?;
    if slink >= shnum {
        return Err("symtab link out of bounds".into());
    }
    let strs = sh(slink);
    let str_start = u64le(strs, 0x18) as usize;
    let str_len = u64le(strs, 0x20) as usize;
    let str_end = str_start.checked_add(str_len).ok_or("ELF symstr overflow")?;
    if str_end > obj.len() {
        return Err("ELF symstr out of bounds".into());
    }
    let strtab = &obj[str_start..str_end];
    let sym_image_off = |idx: usize| -> Result<Option<(u64, String)>, String> {
        if idx == 0 {
            return Ok(None);
        }
        let e = &obj[soff + idx * 24..soff + (idx + 1) * 24];
        let shndx = u16le(e, 6) as usize;
        let value = u64le(e, 8);
        let name_off = u32le(e, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else {
            return Ok(None);
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        let name = String::from_utf8_lossy(&rest[..end]).into_owned();
        if shndx == 0 {
            return Ok(Some((u64::MAX, name))); // undefined → external
        }
        if shndx >= shnum {
            return Err("symbol section out of bounds".into());
        }
        Ok(Some((image_off[shndx] + value, name)))
    };

    // 3. Apply relocations from every RELA section targeting an alloc section.
    let mut externals = Vec::new();
    let mut entry = None;
    for i in 0..shnum {
        if u32le(sh(i), 4) != 4 {
            continue; // SHT_RELA
        }
        let target = u16le(sh(i), 0x2c) as usize; // sh_info = target section
        if target >= shnum || u64le(sh(target), 8) & SHF_ALLOC == 0 {
            continue;
        }
        let roff = u64le(sh(i), 0x18) as usize;
        let rlen = u64le(sh(i), 0x20) as usize;
        let rend = roff.checked_add(rlen).ok_or("overflow")?;
        if rend > obj.len() {
            return Err("ELF rela out of bounds".into());
        }
        let base = image_off[target];
        let n = rlen / 24;
        for k in 0..n {
            let e = &obj[roff + k * 24..roff + (k + 1) * 24];
            let r_offset = u64le(e, 0);
            let r_info = u64le(e, 8);
            let r_addend = u64le(e, 16) as i64;
            let sym_idx = (r_info >> 32) as usize;
            let rtype = r_info & 0xffffffff;
            if rtype != R_X86_64_PC32 && rtype != R_X86_64_PLT32 {
                return Err(format!("unsupported alloc-section ELF relocation type {rtype}"));
            }
            let Some((s_off, name)) = sym_image_off(sym_idx)? else {
                continue;
            };
            let p = base + r_offset; // image-relative position of the rel32 field
            let pos = p as usize;
            if pos + 4 > image.len() {
                return Err("relocation out of image bounds".into());
            }
            if s_off == u64::MAX {
                // External symbol: record for post-install patching.
                externals.push(ElfRelocation {
                    offset: p,
                    symbol: name,
                    addend: r_addend,
                });
                image[pos..pos + 4].copy_from_slice(&0i32.to_le_bytes());
            } else {
                // R_X86_64_PC32/PLT32: disp32 = S + A - P (the addend already
                // carries the -4; the CPU's rip-relative EA is P+4+disp).
                let rel = (s_off as i64 + r_addend) - (p as i64);
                let rel32 = i32::try_from(rel).map_err(|_| "relocation overflow".to_string())?;
                image[pos..pos + 4].copy_from_slice(&rel32.to_le_bytes());
            }
        }
    }

    // 4. Entry symbol.
    let send = soff.checked_add(slen).ok_or("overflow")?;
    if send > obj.len() {
        return Err("symtab out of bounds".into());
    }
    let n = slen / 24;
    for k in 0..n {
        let e = &obj[soff + k * 24..soff + (k + 1) * 24];
        let name_off = u32le(e, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else {
            continue;
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        if &rest[..end] == entry_symbol.as_bytes() {
            let shndx = u16le(e, 6) as usize;
            entry = Some(image_off[shndx] + u64le(e, 8));
            break;
        }
    }
    let entry = entry.ok_or_else(|| format!("entry symbol {entry_symbol} not found"))?;

    Ok(LinkedImage {
        image,
        entry,
        externals,
    })
}

/// Per-function code size, read from the emitted object's `.symtab`.
///
/// Reported by the acceptance tests as one of the admission gates (native
/// code size). A symbol with no size (`st_size == 0`, which is what an
/// undefined import has) is skipped.
pub fn symbol_sizes(obj: &[u8]) -> Result<HashMap<String, u64>, String> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" || obj[4] != 2 {
        return Err("not an ELF64 file".into());
    }
    let shoff = u64le(obj, 0x28) as usize;
    let shentsize = u16le(obj, 0x3a) as usize;
    let shnum = u16le(obj, 0x3c) as usize;
    let shstrndx = u16le(obj, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > obj.len() {
        return Err("ELF section table out of bounds".into());
    }
    let sh = |i: usize| &obj[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names_start = u64le(shstr, 0x18) as usize;
    let names_len = u64le(shstr, 0x20) as usize;
    let names_end = names_start.checked_add(names_len).ok_or("ELF strtab overflow")?;
    if names_end > obj.len() {
        return Err("ELF strtab out of bounds".into());
    }
    let names = &obj[names_start..names_end];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else {
            return String::new();
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };
    let mut symtab: Option<(usize, usize, usize)> = None;
    for i in 0..shnum {
        if sec_name(i) == ".symtab" {
            symtab = Some((
                u64le(sh(i), 0x18) as usize,
                u64le(sh(i), 0x20) as usize,
                u16le(sh(i), 0x28) as usize,
            ));
        }
    }
    let Some((soff, slen, slink)) = symtab else {
        return Ok(HashMap::new());
    };
    if slink >= shnum {
        return Err("ELF symtab link out of bounds".into());
    }
    let strs = sh(slink);
    let str_start = u64le(strs, 0x18) as usize;
    let str_len = u64le(strs, 0x20) as usize;
    let str_end = str_start.checked_add(str_len).ok_or("ELF symstr overflow")?;
    if str_end > obj.len() {
        return Err("ELF symstr out of bounds".into());
    }
    let strtab = &obj[str_start..str_end];
    let sym_end = soff.checked_add(slen).ok_or("ELF symtab overflow")?;
    if sym_end > obj.len() {
        return Err("ELF symtab out of bounds".into());
    }
    let mut out = HashMap::new();
    let n = slen / 24;
    for i in 0..n {
        let e = &obj[soff + i * 24..soff + (i + 1) * 24];
        let size = u64le(e, 16);
        if size == 0 || u16le(e, 6) == 0 {
            continue;
        }
        let name_off = u32le(e, 0) as usize;
        let Some(rest) = strtab.get(name_off..) else {
            continue;
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        let name = String::from_utf8_lossy(&rest[..end]).into_owned();
        if !name.is_empty() {
            out.insert(name, size);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_elf() {
        assert!(link_text_image(b"not an object at all", "jx_func_0").is_err());
        assert!(extract_undefined_symbols(b"nope").is_err());
    }

    #[test]
    fn elf_image_info_reads_header() {
        // A minimal ELF64 header: e_type=1 (REL), e_machine=62 (x86-64).
        let mut h = vec![0u8; 64];
        h[0..4].copy_from_slice(b"\x7fELF");
        h[4] = 2;
        h[0x10..0x12].copy_from_slice(&1u16.to_le_bytes());
        h[0x12..0x14].copy_from_slice(&62u16.to_le_bytes());
        let info = elf_image_info(&h).expect("header");
        assert_eq!(info.e_type, 1);
        assert_eq!(info.e_machine, 62);
        assert_eq!(info.entry, 0);
        assert_eq!(info.load_segments, 0);
    }
}