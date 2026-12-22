//! JXGM: GC stack maps as *image-side* data for Cranelift artifacts.
//!
//! This is the Cranelift half of BASELINE finding F2 / contract C4. The LLVM
//! backend landed the section in [`crate::backend::llvm::gc`]: a container
//! (`magic | version | body_len | bincode(body)`) that carries one function's
//! GC stack maps as bytes a loader can read off an artifact with no compiler,
//! no process and no trust in whoever produced them. A Cranelift artifact
//! ships the *same* container, so a loader validates either backend's
//! artifact with one code path.
//!
//! # Where the bytes come from
//!
//! * **The object.** [`crate::backend::cranelift::emit::CraneliftEmitter`]
//!   writes the encoded section as the `.jxgcstackmaps` ELF section of the
//!   relocatable object it emits. Nothing in the code references it, so it is
//!   additive: a linker that keeps non-allocatable sections ships the maps and
//!   one that drops them loses metadata only.
//! * **The manifest.** [`crate::backend::cranelift::artifact`] appends the
//!   same body to the `.jxma` container as a self-locating trailer, so a
//!   manifest written before the section existed decodes exactly as it always
//!   did.
//!
//! # One codec, two build configurations
//!
//! `cranelift-backend` does not depend on `llvm-backend`, so this module
//! re-exports the LLVM definitions when that feature is on and carries a
//! mirrored copy when it is off. The mirror is not a second opinion: it is
//! the same layout, and [`tests`] pins it against hand-written bytes so a
//! `--no-default-features --features cranelift-backend` build cannot drift
//! from the LLVM one silently.
//!
//! # Fail-closed
//!
//! [`artifact_gc_section`] never hands back a section it would not accept:
//! the section is validated against the poll sites the artifact itself
//! declares, in both directions, before it is written anywhere.

#[cfg(feature = "llvm-backend")]
pub use crate::backend::llvm::gc::{
    decode_gc_stack_map_section, encode_gc_stack_map_section, gc_record_hash, gc_section_hash,
    gc_stack_map_section_from_artifact, looks_like_gc_stack_map_section,
    split_gc_stack_map_trailer, verify_gc_stack_map_section, append_gc_stack_map_trailer,
    GcPollSites, GcStackMapLocation, GcStackMapRecord, GcStackMapSection, GC_SITE_LOGICAL,
    GC_SITE_NATIVE, GC_STACK_MAP_SECTION_MAGIC, GC_STACK_MAP_SECTION_NAME,
    GC_STACK_MAP_SECTION_VERSION, LOC_KIND_CONSTANT, LOC_KIND_REGISTER, LOC_KIND_STACK,
};

/// Name of the private data object holding the encoded section in the object.
///
/// The LLVM backend keeps its own copy of this name private
/// (`GC_STACK_MAP_SECTION_GLOBAL` in `backend::llvm::gc`); it is spelled out
/// again here because a private constant cannot be re-exported, and because
/// the two objects must not collide if a linker ever sees both.
pub const GC_STACK_MAP_SECTION_GLOBAL: &str = "jx_gc_stack_maps";

/// The JXGM container, mirrored for builds without the `llvm-backend` feature.
///
/// Every constant, field order, hash input and refusal below is the LLVM
/// backend's, copied so this backend stands alone. The golden-bytes test at
/// the bottom of this file is what keeps the two in step.
#[cfg(not(feature = "llvm-backend"))]
mod mirror {
    use crate::artifact::format::{GcRefLocation, StackMap};
    use crate::vm::bytecode::Pc;

    /// Version of the GC stack map section container.
    pub const GC_STACK_MAP_SECTION_VERSION: u32 = 1;

    /// Section magic: "JXGM" (0x4A, 0x58, 0x47, 0x4D).
    pub const GC_STACK_MAP_SECTION_MAGIC: [u8; 4] = [0x4A, 0x58, 0x47, 0x4D];

    /// `magic(4) | version(4) | body_len(8)`.
    const GC_SECTION_HEADER_LEN: usize = 16;

    /// ELF section name the encoded section is written into.
    pub const GC_STACK_MAP_SECTION_NAME: &str = ".jxgcstackmaps";

    /// `instruction_offset` is a native code offset. Zero is the function
    /// entry, which is never a poll site, so a zero offset in this mode is a
    /// placeholder and is refused.
    pub const GC_SITE_NATIVE: u32 = 0;

    /// `instruction_offset` is a logical position — the in-block instruction
    /// index of an artifact manifest PC. Zero is legal here.
    pub const GC_SITE_LOGICAL: u32 = 1;

    pub const LOC_KIND_REGISTER: u32 = 0;
    pub const LOC_KIND_STACK: u32 = 1;
    pub const LOC_KIND_CONSTANT: u32 = 2;

    /// x86-64 general-purpose registers: the machine file this backend lowers
    /// to. A map naming a higher register number is not a location, and a GC
    /// reference in a non-GPR is not a traceable root.
    const X86_64_GPRS: u64 = 16;

    /// One value's machine location in a section record.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct GcStackMapLocation {
        /// The value id the location names.
        pub value_id: u32,
        /// One of [`LOC_KIND_REGISTER`], [`LOC_KIND_STACK`], [`LOC_KIND_CONSTANT`].
        pub kind: u32,
        /// Register number (`LOC_KIND_REGISTER`) or constant payload
        /// (`LOC_KIND_CONSTANT`); zero otherwise.
        pub reg_or_const: u64,
        /// Frame offset **from the frame base, non-negative**
        /// (`LOC_KIND_STACK`); zero otherwise.
        pub offset: i32,
    }

    /// One safepoint's map, with a hash of its own content.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct GcStackMapRecord {
        /// Safepoint identity: an MSSA `MInstId`, or a flat artifact PC.
        pub safepoint_id: u64,
        /// Position of the site, per the section's `offset_kind`.
        pub instruction_offset: u32,
        /// Live GC references — the roots the collector must scan and update.
        pub live_gc_refs: Vec<GcStackMapLocation>,
        /// Every live value at the site (what a deopt resumer needs).
        pub live_values: Vec<GcStackMapLocation>,
        /// blake3 of this record's canonical content (every field but this one).
        pub record_hash: [u8; 32],
    }

    /// The whole section: one function's GC stack maps as image-side data.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct GcStackMapSection {
        /// Always [`GC_STACK_MAP_SECTION_VERSION`].
        pub version: u32,
        /// Function the maps belong to.
        pub func_id: u32,
        /// Frame size in bytes every stack location is bounded by.
        pub frame_size: u32,
        /// [`GC_SITE_NATIVE`] or [`GC_SITE_LOGICAL`].
        pub offset_kind: u32,
        /// Records in canonical order (sorted by `safepoint_id`).
        pub records: Vec<GcStackMapRecord>,
        /// blake3 chaining every record hash, in canonical order.
        pub section_hash: [u8; 32],
    }

    // -----------------------------------------------------------------------
    // Canonical content encodings and hashes
    //
    // The hash inputs are fixed-width little-endian byte strings written by
    // hand, not `bincode` of the struct: a hashed field cannot hash itself,
    // and a hand-written encoding cannot change meaning when a field is added
    // elsewhere in the struct.
    // -----------------------------------------------------------------------

    fn loc_content_bytes(loc: &GcStackMapLocation, out: &mut Vec<u8>) {
        out.extend_from_slice(&loc.value_id.to_le_bytes());
        out.extend_from_slice(&loc.kind.to_le_bytes());
        out.extend_from_slice(&loc.reg_or_const.to_le_bytes());
        out.extend_from_slice(&loc.offset.to_le_bytes());
    }

    fn locs_content_bytes(locs: &[GcStackMapLocation], out: &mut Vec<u8>) {
        out.extend_from_slice(&(locs.len() as u64).to_le_bytes());
        for loc in locs {
            loc_content_bytes(loc, out);
        }
    }

    /// The canonical content of one record: everything but `record_hash`.
    fn record_content_bytes(rec: &GcStackMapRecord) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&rec.safepoint_id.to_le_bytes());
        out.extend_from_slice(&rec.instruction_offset.to_le_bytes());
        locs_content_bytes(&rec.live_gc_refs, &mut out);
        locs_content_bytes(&rec.live_values, &mut out);
        out
    }

    /// The canonical content of the section: everything but `section_hash`.
    fn section_content_bytes(section: &GcStackMapSection) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&section.version.to_le_bytes());
        out.extend_from_slice(&section.func_id.to_le_bytes());
        out.extend_from_slice(&section.frame_size.to_le_bytes());
        out.extend_from_slice(&section.offset_kind.to_le_bytes());
        out.extend_from_slice(&(section.records.len() as u64).to_le_bytes());
        for rec in &section.records {
            // Chain the record hashes rather than re-hashing their bodies.
            out.extend_from_slice(&rec.record_hash);
        }
        out
    }

    /// blake3 of a record's canonical content.
    pub fn gc_record_hash(rec: &GcStackMapRecord) -> [u8; 32] {
        *blake3::hash(&record_content_bytes(rec)).as_bytes()
    }

    /// blake3 of the section's canonical content.
    pub fn gc_section_hash(section: &GcStackMapSection) -> [u8; 32] {
        *blake3::hash(&section_content_bytes(section)).as_bytes()
    }

    /// Sort into canonical order and fill in both hash levels.
    fn finish_gc_section(
        func_id: u32,
        frame_size: u32,
        offset_kind: u32,
        mut records: Vec<GcStackMapRecord>,
    ) -> GcStackMapSection {
        records.sort_by_key(|r| r.safepoint_id);
        for rec in &mut records {
            rec.record_hash = [0u8; 32];
            rec.record_hash = gc_record_hash(rec);
        }
        let mut section = GcStackMapSection {
            version: GC_STACK_MAP_SECTION_VERSION,
            func_id,
            frame_size,
            offset_kind,
            records,
            section_hash: [0u8; 32],
        };
        section.section_hash = gc_section_hash(&section);
        section
    }

    /// Build a section from the maps an artifact manifest already ships — the
    /// packaging path, and the only one this backend needs.
    ///
    /// The manifest describes its safepoints as logical PCs (block, in-block
    /// index) and its roots as registers or frame slots, so the section
    /// records those positions as [`GC_SITE_LOGICAL`] and carries no
    /// `live_values` (the manifest does not ship them).
    pub fn gc_stack_map_section_from_artifact(
        func_id: u32,
        frame_size: u32,
        maps: &[StackMap],
    ) -> GcStackMapSection {
        let mut out = Vec::with_capacity(maps.len());
        for map in maps {
            let mut live_gc_refs = Vec::with_capacity(map.live_gc_refs.len());
            for loc in &map.live_gc_refs {
                let wire = match *loc {
                    GcRefLocation::Register(reg) => GcStackMapLocation {
                        value_id: reg,
                        kind: LOC_KIND_REGISTER,
                        reg_or_const: reg as u64,
                        offset: 0,
                    },
                    GcRefLocation::StackSlot(off) => GcStackMapLocation {
                        value_id: 0,
                        kind: LOC_KIND_STACK,
                        reg_or_const: 0,
                        offset: off,
                    },
                };
                live_gc_refs.push(wire);
            }
            out.push(GcStackMapRecord {
                safepoint_id: map.pc.to_u64(),
                instruction_offset: map.pc.offset,
                live_gc_refs,
                live_values: Vec::new(),
                record_hash: [0u8; 32],
            });
        }
        finish_gc_section(func_id, frame_size, GC_SITE_LOGICAL, out)
    }

    /// Encode as the self-describing section form:
    /// `magic | version | body_len | bincode(body)`.
    pub fn encode_gc_stack_map_section(section: &GcStackMapSection) -> Result<Vec<u8>, String> {
        let body =
            bincode::serialize(section).map_err(|e| format!("GC stack map section body: {e}"))?;
        let mut out = Vec::with_capacity(GC_SECTION_HEADER_LEN + body.len());
        out.extend_from_slice(&GC_STACK_MAP_SECTION_MAGIC);
        out.extend_from_slice(&GC_STACK_MAP_SECTION_VERSION.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Decode a section written by [`encode_gc_stack_map_section`]. Strict:
    /// bad magic, stale version, truncated body and trailing bytes are all
    /// refusals.
    pub fn decode_gc_stack_map_section(bytes: &[u8]) -> Result<GcStackMapSection, String> {
        if bytes.len() < GC_SECTION_HEADER_LEN {
            return Err("GC stack map section too short".into());
        }
        if bytes[0..4] != GC_STACK_MAP_SECTION_MAGIC {
            return Err(format!(
                "invalid GC stack map section magic: got {:?}, expected {:?}",
                &bytes[0..4],
                GC_STACK_MAP_SECTION_MAGIC
            ));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != GC_STACK_MAP_SECTION_VERSION {
            return Err(format!(
                "GC stack map section version mismatch: got {version}, expected {GC_STACK_MAP_SECTION_VERSION}"
            ));
        }
        let len = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]) as usize;
        let end = len
            .checked_add(GC_SECTION_HEADER_LEN)
            .ok_or("GC stack map section length overflow")?;
        if end > bytes.len() {
            return Err("GC stack map section body out of bounds".into());
        }
        if end != bytes.len() {
            return Err("trailing bytes after GC stack map section".into());
        }
        let section: GcStackMapSection = bincode::deserialize(&bytes[GC_SECTION_HEADER_LEN..end])
            .map_err(|e| format!("GC stack map section decode failed: {e}"))?;
        if section.version != GC_STACK_MAP_SECTION_VERSION {
            return Err("GC stack map section header/body mismatch".into());
        }
        Ok(section)
    }

    /// Whether `bytes` begins with a GC stack map section.
    pub fn looks_like_gc_stack_map_section(bytes: &[u8]) -> bool {
        bytes.len() >= 4 && bytes[0..4] == GC_STACK_MAP_SECTION_MAGIC
    }

    /// Append `section` to `out` as a trailing, self-locating container:
    /// `bincode(body) | magic | version | body_len`.
    pub fn append_gc_stack_map_trailer(
        out: &mut Vec<u8>,
        section: &GcStackMapSection,
    ) -> Result<(), String> {
        let body =
            bincode::serialize(section).map_err(|e| format!("GC stack map section body: {e}"))?;
        out.extend_from_slice(&body);
        out.extend_from_slice(&GC_STACK_MAP_SECTION_MAGIC);
        out.extend_from_slice(&GC_STACK_MAP_SECTION_VERSION.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        Ok(())
    }

    /// Split a trailing GC stack map container off `bytes`.
    ///
    /// Returns `(base_len, section)`: `base_len` is the length of the bytes
    /// that precede the section, so a caller decodes its own body from
    /// `&bytes[..base_len]` and never relies on a decoder tolerating trailing
    /// bytes.
    pub fn split_gc_stack_map_trailer(
        bytes: &[u8],
    ) -> Result<(usize, Option<GcStackMapSection>), String> {
        if bytes.len() < GC_SECTION_HEADER_LEN {
            return Ok((bytes.len(), None));
        }
        let trailer = &bytes[bytes.len() - GC_SECTION_HEADER_LEN..];
        if trailer[0..4] != GC_STACK_MAP_SECTION_MAGIC {
            return Ok((bytes.len(), None));
        }
        let version = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
        if version != GC_STACK_MAP_SECTION_VERSION {
            return Err(format!(
                "GC stack map section version mismatch: got {version}, expected {GC_STACK_MAP_SECTION_VERSION}"
            ));
        }
        let body_len = u64::from_le_bytes([
            trailer[8], trailer[9], trailer[10], trailer[11], trailer[12], trailer[13], trailer[14],
            trailer[15],
        ]) as usize;
        let total = body_len
            .checked_add(GC_SECTION_HEADER_LEN)
            .ok_or("GC stack map section length overflow")?;
        if total > bytes.len() {
            return Err("GC stack map section body out of bounds".into());
        }
        let base_len = bytes.len() - total;
        let body = &bytes[base_len..base_len + body_len];
        let section: GcStackMapSection = bincode::deserialize(body)
            .map_err(|e| format!("GC stack map section decode failed: {e}"))?;
        if section.version != GC_STACK_MAP_SECTION_VERSION {
            return Err("GC stack map section header/body mismatch".into());
        }
        Ok((base_len, Some(section)))
    }

    /// The GC-poll sites an image declares, read off the image itself.
    ///
    /// Coverage is checked against these, never against the records being
    /// validated: a section that "covers itself" proves nothing.
    #[derive(Debug, Clone, Default)]
    pub struct GcPollSites {
        /// Safepoint identities the image must have a record for.
        pub safepoint_ids: Vec<u64>,
        /// Site positions the image must have a record for.
        pub instruction_offsets: Vec<u32>,
    }

    impl GcPollSites {
        /// No declared sites: an image that polls nowhere.
        pub fn none() -> Self {
            GcPollSites::default()
        }

        /// The sites an artifact manifest declares.
        pub fn from_artifact(maps: &[StackMap]) -> Self {
            GcPollSites {
                safepoint_ids: maps.iter().map(|m| m.pc.to_u64()).collect(),
                instruction_offsets: maps.iter().map(|m| m.pc.offset).collect(),
            }
        }
    }

    /// Validate a section as image-side data, fail-closed.
    ///
    /// Every rule here is something a loader can re-derive from the bytes plus
    /// the frame size it read off the image; nothing is taken on trust:
    ///
    /// 1. the container version and the offset kind are ones this build knows;
    /// 2. the section's frame size is the frame the caller is about to run,
    ///    and a section with records describes a real frame;
    /// 3. the section hash is the hash of the records beside it;
    /// 4. every record hashes to what it claims, names a site at most once,
    ///    and (in native mode) carries a real instruction offset;
    /// 5. every location names a value at most once per record, uses a
    ///    location kind a collector can act on, keeps a register inside the
    ///    x86-64 GPR file and a slot inside the frame;
    /// 6. a live GC reference is a heap pointer, so it is never a constant;
    /// 7. **every declared poll site has a record**, and — when sites are
    ///    declared at all — every record names a declared site.
    pub fn verify_gc_stack_map_section(
        section: &GcStackMapSection,
        frame_size: u32,
        sites: &GcPollSites,
    ) -> Result<(), String> {
        if section.version != GC_STACK_MAP_SECTION_VERSION {
            return Err(format!(
                "GC stack map section version mismatch: got {}, expected {GC_STACK_MAP_SECTION_VERSION}",
                section.version
            ));
        }
        if section.offset_kind != GC_SITE_NATIVE && section.offset_kind != GC_SITE_LOGICAL {
            return Err(format!(
                "GC stack map section has unknown offset kind {}",
                section.offset_kind
            ));
        }
        if section.frame_size != frame_size {
            return Err(format!(
                "GC stack map section describes a {}-byte frame, the image has {frame_size}",
                section.frame_size
            ));
        }
        if !section.records.is_empty() && frame_size == 0 {
            return Err("GC stack map section has records but no frame to bound them".into());
        }
        if section.section_hash != gc_section_hash(section) {
            return Err("GC stack map section hash does not match its records".into());
        }

        let mut seen_sites = std::collections::BTreeSet::new();
        for rec in &section.records {
            if rec.record_hash != gc_record_hash(rec) {
                return Err(format!(
                    "record for safepoint {} does not hash to its content",
                    rec.safepoint_id
                ));
            }
            if !seen_sites.insert(rec.safepoint_id) {
                return Err(format!(
                    "safepoint {} has more than one record",
                    rec.safepoint_id
                ));
            }
            if section.offset_kind == GC_SITE_NATIVE && rec.instruction_offset == 0 {
                return Err(format!(
                    "record for safepoint {} has no real instruction offset",
                    rec.safepoint_id
                ));
            }

            let mut refs_seen = std::collections::BTreeSet::new();
            for loc in &rec.live_gc_refs {
                if !refs_seen.insert(loc.value_id) {
                    return Err(format!(
                        "safepoint {} gives GC reference {} more than one location",
                        rec.safepoint_id, loc.value_id
                    ));
                }
            }
            let mut vals_seen = std::collections::BTreeSet::new();
            for loc in &rec.live_values {
                if !vals_seen.insert(loc.value_id) {
                    return Err(format!(
                        "safepoint {} gives value {} more than one location",
                        rec.safepoint_id, loc.value_id
                    ));
                }
            }
            for loc in rec.live_gc_refs.iter().chain(rec.live_values.iter()) {
                match loc.kind {
                    LOC_KIND_REGISTER => {
                        if loc.reg_or_const >= X86_64_GPRS {
                            return Err(format!(
                                "safepoint {} names value {} in register {}, which is not an x86-64 general register",
                                rec.safepoint_id, loc.value_id, loc.reg_or_const
                            ));
                        }
                    }
                    LOC_KIND_STACK => {
                        if frame_size == 0 || loc.offset < 0 || loc.offset as u32 >= frame_size {
                            return Err(format!(
                                "safepoint {} names value {} at frame offset {}, outside the {frame_size}-byte frame",
                                rec.safepoint_id, loc.value_id, loc.offset
                            ));
                        }
                    }
                    LOC_KIND_CONSTANT => {}
                    _ => {
                        return Err(format!(
                            "safepoint {} names value {} with unknown location kind {}",
                            rec.safepoint_id, loc.value_id, loc.kind
                        ));
                    }
                }
            }
            for loc in &rec.live_gc_refs {
                if let Some(twin) = rec.live_values.iter().find(|l| l.value_id == loc.value_id) {
                    if *twin != *loc {
                        return Err(format!(
                            "safepoint {} puts GC reference {} in two different places",
                            rec.safepoint_id, loc.value_id
                        ));
                    }
                }
            }
            for loc in &rec.live_gc_refs {
                if loc.kind == LOC_KIND_CONSTANT {
                    return Err(format!(
                        "safepoint {} records GC reference {} at a constant, which is not a traceable root",
                        rec.safepoint_id, loc.value_id
                    ));
                }
            }
        }

        // Coverage, in both directions.
        for id in &sites.safepoint_ids {
            if !section.records.iter().any(|r| r.safepoint_id == *id) {
                return Err(format!("poll site {id} has no stack map record"));
            }
        }
        for off in &sites.instruction_offsets {
            if !section
                .records
                .iter()
                .any(|r| r.instruction_offset == *off)
            {
                return Err(format!("poll site at offset {off} has no stack map record"));
            }
        }
        if !sites.safepoint_ids.is_empty() {
            for rec in &section.records {
                if !sites.safepoint_ids.contains(&rec.safepoint_id) {
                    return Err(format!(
                        "record for safepoint {} names a site the image does not declare",
                        rec.safepoint_id
                    ));
                }
            }
        }
        if !sites.instruction_offsets.is_empty() {
            for rec in &section.records {
                if !sites.instruction_offsets.contains(&rec.instruction_offset) {
                    return Err(format!(
                        "record at offset {} names a site the image does not declare",
                        rec.instruction_offset
                    ));
                }
            }
        }

        Ok(())
    }
}

#[cfg(not(feature = "llvm-backend"))]
pub use mirror::*;

// ---------------------------------------------------------------------------
// The Cranelift producer
// ---------------------------------------------------------------------------

/// The GC stack map section a Cranelift artifact ships, validated.
///
/// `maps` are the artifact's own stack maps — the packager-facing form
/// [`crate::backend::cranelift::CraneliftBuilder::native_stack_maps`]
/// produces, logical PCs and register roots. `frame_size` is the frame the
/// manifest declares, so a section that described any other frame is refused
/// here rather than shipped.
///
/// The check is the same one a loader runs, against the sites the artifact
/// itself declares: coverage in both directions, both hash levels, frame
/// bounds. A producer that cannot produce an admissible section gets an error,
/// never a half-written container.
pub fn artifact_gc_section(
    func_id: u32,
    frame_size: u32,
    maps: &[crate::artifact::format::StackMap],
) -> Result<GcStackMapSection, String> {
    let section = gc_stack_map_section_from_artifact(func_id, frame_size, maps);
    verify_gc_stack_map_section(&section, frame_size, &GcPollSites::from_artifact(maps))?;
    Ok(section)
}

/// The encoded section bytes, ready to be written into an object file.
pub fn artifact_gc_section_bytes(
    func_id: u32,
    frame_size: u32,
    maps: &[crate::artifact::format::StackMap],
) -> Result<Vec<u8>, String> {
    encode_gc_stack_map_section(&artifact_gc_section(func_id, frame_size, maps)?)
}

// ---------------------------------------------------------------------------
// Reading the section back off an object file
//
// A loader has the bytes and nothing else, so the reader is a plain ELF64
// section-table walk written out here rather than borrowed from the LLVM
// backend: this backend must not depend on that feature being enabled.
// ---------------------------------------------------------------------------

/// One ELF64 section header, as a loader needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElfSection {
    pub name: String,
    /// `sh_type`: 1 = PROGBITS, 8 = NOBITS, …
    pub sh_type: u32,
    /// `sh_flags`: bit 1 (0x2) is `SHF_ALLOC`.
    pub flags: u64,
    /// `sh_offset`, `sh_size`.
    pub offset: usize,
    pub size: usize,
}

fn u16le(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32le(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn u64le(bytes: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(b)
}

/// The section table of an ELF64 relocatable object.
pub fn elf_sections(bytes: &[u8]) -> Result<Vec<ElfSection>, String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 {
        return Err("not an ELF64 file".into());
    }
    let shoff = u64le(bytes, 0x28) as usize;
    let shentsize = u16le(bytes, 0x3a) as usize;
    let shnum = u16le(bytes, 0x3c) as usize;
    let shstrndx = u16le(bytes, 0x3e) as usize;
    if shoff == 0 || shnum == 0 || shstrndx >= shnum || shentsize < 64 {
        return Err("ELF has no usable section headers".into());
    }
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("overflow")?)
        .ok_or("overflow")?;
    if table_end > bytes.len() {
        return Err("ELF section table out of bounds".into());
    }
    let sh = |i: usize| &bytes[shoff + i * shentsize..shoff + (i + 1) * shentsize];
    let shstr = sh(shstrndx);
    let names_off = u64le(shstr, 0x18) as usize;
    let names_len = u64le(shstr, 0x20) as usize;
    let names_end = names_off.checked_add(names_len).ok_or("overflow")?;
    if names_end > bytes.len() {
        return Err("ELF shstrtab out of bounds".into());
    }
    let names = &bytes[names_off..names_end];
    let sec_name = |i: usize| -> String {
        let noff = u32le(sh(i), 0) as usize;
        let Some(rest) = names.get(noff..) else {
            return String::new();
        };
        let end = rest.iter().position(|&c| c == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end]).into_owned()
    };

    let mut out = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let h = sh(i);
        out.push(ElfSection {
            name: sec_name(i),
            sh_type: u32le(h, 4),
            flags: u64le(h, 8),
            offset: u64le(h, 0x18) as usize,
            size: u64le(h, 0x20) as usize,
        });
    }
    Ok(out)
}

/// The `.jxgcstackmaps` section of an object, decoded.
///
/// `Ok(None)` is an object written before the section existed — the reader
/// never invents one, and never fails because it is absent.
pub fn elf_gc_section(bytes: &[u8]) -> Result<Option<GcStackMapSection>, String> {
    let secs = elf_sections(bytes)?;
    let Some(sec) = secs.iter().find(|s| s.name == GC_STACK_MAP_SECTION_NAME) else {
        return Ok(None);
    };
    let end = sec
        .offset
        .checked_add(sec.size)
        .ok_or("GC stack map section extent overflow")?;
    if end > bytes.len() {
        return Err("GC stack map section out of bounds".into());
    }
    decode_gc_stack_map_section(&bytes[sec.offset..end]).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A section with one record and one register root, built by hand.
    fn one_record_section() -> GcStackMapSection {
        let mut rec = GcStackMapRecord {
            safepoint_id: 0x00_00_00_02_0000_0001,
            instruction_offset: 3,
            live_gc_refs: vec![GcStackMapLocation {
                value_id: 7,
                kind: LOC_KIND_REGISTER,
                reg_or_const: 5,
                offset: 0,
            }],
            live_values: Vec::new(),
            record_hash: [0u8; 32],
        };
        rec.record_hash = gc_record_hash(&rec);
        let mut section = GcStackMapSection {
            version: GC_STACK_MAP_SECTION_VERSION,
            func_id: 0,
            frame_size: 32,
            offset_kind: GC_SITE_LOGICAL,
            records: vec![rec],
            section_hash: [0u8; 32],
        };
        section.section_hash = gc_section_hash(&section);
        section
    }

    /// The wire form of that section, written out field by field.
    ///
    /// This is the pin that keeps the mirror honest: the expected bytes are
    /// produced by the *layout*, not by the encoder under test, so a change
    /// to a field order, a width or a hash input breaks this test rather than
    /// silently shipping a section the LLVM backend's loader cannot read.
    fn expected_body() -> Vec<u8> {
        let section = one_record_section();
        let rec = &section.records[0];
        let mut out = Vec::new();
        // section: version | func_id | frame_size | offset_kind | records
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&32u32.to_le_bytes());
        out.extend_from_slice(&GC_SITE_LOGICAL.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        // record: safepoint_id | instruction_offset | refs | values | hash
        out.extend_from_slice(&rec.safepoint_id.to_le_bytes());
        out.extend_from_slice(&rec.instruction_offset.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&rec.live_gc_refs[0].value_id.to_le_bytes());
        out.extend_from_slice(&rec.live_gc_refs[0].kind.to_le_bytes());
        out.extend_from_slice(&rec.live_gc_refs[0].reg_or_const.to_le_bytes());
        out.extend_from_slice(&rec.live_gc_refs[0].offset.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&rec.record_hash);
        // section hash
        out.extend_from_slice(&section.section_hash);
        out
    }

    #[test]
    fn the_mirror_encodes_the_layout_the_llvm_backend_ships() {
        let bytes = encode_gc_stack_map_section(&one_record_section()).expect("encode");
        assert_eq!(&bytes[0..4], &GC_STACK_MAP_SECTION_MAGIC, "magic");
        assert_eq!(
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            GC_STACK_MAP_SECTION_VERSION,
            "version"
        );
        let body_len = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        assert_eq!(body_len as usize + 16, bytes.len(), "length word");
        assert_eq!(&bytes[16..], &expected_body()[..], "body layout");
        assert_eq!(
            decode_gc_stack_map_section(&bytes).expect("decode"),
            one_record_section(),
            "the round trip is lossless"
        );
    }

    #[test]
    fn the_trailer_is_self_locating_and_additive() {
        let section = one_record_section();
        let mut base = vec![0xAAu8; 40];
        let original = base.clone();
        append_gc_stack_map_trailer(&mut base, &section).expect("append");
        assert_eq!(&base[..40], &original[..], "the base is untouched");

        let (base_len, found) = split_gc_stack_map_trailer(&base).expect("split");
        assert_eq!(base_len, 40);
        assert_eq!(found.expect("the section is there"), section);

        // A container with no section splits to "no section", not an error.
        let (len, none) = split_gc_stack_map_trailer(&original).expect("no magic, no section");
        assert_eq!(len, original.len());
        assert!(none.is_none());
    }

    #[test]
    fn a_lying_section_is_refused() {
        let section = one_record_section();
        let sites = GcPollSites::from_artifact(&[]);
        verify_gc_stack_map_section(&section, 32, &sites).expect("the intact section is admissible");

        // A root outside its frame, with both hash levels repaired.
        let mut outside = section.clone();
        outside.records[0].live_gc_refs[0].kind = LOC_KIND_STACK;
        outside.records[0].live_gc_refs[0].offset = 32 + 64;
        for rec in &mut outside.records {
            rec.record_hash = gc_record_hash(rec);
        }
        outside.section_hash = gc_section_hash(&outside);
        let err = verify_gc_stack_map_section(&outside, 32, &sites)
            .expect_err("a root outside the frame must be refused");
        assert!(err.contains("outside the"), "got: {err}");

        // A register outside the GPR file.
        let mut bad_reg = section.clone();
        bad_reg.records[0].live_gc_refs[0].reg_or_const = 64;
        for rec in &mut bad_reg.records {
            rec.record_hash = gc_record_hash(rec);
        }
        bad_reg.section_hash = gc_section_hash(&bad_reg);
        assert!(verify_gc_stack_map_section(&bad_reg, 32, &sites).is_err());

        // A constant standing in for a heap pointer.
        let mut constant = section.clone();
        constant.records[0].live_gc_refs[0].kind = LOC_KIND_CONSTANT;
        for rec in &mut constant.records {
            rec.record_hash = gc_record_hash(rec);
        }
        constant.section_hash = gc_section_hash(&constant);
        let err = verify_gc_stack_map_section(&constant, 32, &sites)
            .expect_err("a constant is not a traceable root");
        assert!(err.contains("not a traceable root"), "got: {err}");

        // A frame that is not the frame the image has.
        let err = verify_gc_stack_map_section(&section, 64, &sites)
            .expect_err("the section must describe the image's frame");
        assert!(err.contains("the image has"), "got: {err}");
    }

    #[test]
    fn a_malformed_container_is_refused() {
        let bytes = encode_gc_stack_map_section(&one_record_section()).expect("encode");
        assert!(decode_gc_stack_map_section(&bytes[..bytes.len() - 1]).is_err());
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(decode_gc_stack_map_section(&extra).is_err());
        let mut magic = bytes.clone();
        magic[0] = b'X';
        assert!(decode_gc_stack_map_section(&magic).is_err());
        let mut stale = bytes.clone();
        stale[4] = 9;
        assert!(decode_gc_stack_map_section(&stale).is_err());
        assert!(decode_gc_stack_map_section(&bytes[..4]).is_err());
    }

    #[test]
    fn the_artifact_producer_validates_against_the_artifacts_own_sites() {
        use crate::artifact::format::{GcRefLocation, StackMap};
        use crate::vm::bytecode::Pc;

        let maps = vec![
            StackMap {
                pc: Pc::new(1, 2),
                live_gc_refs: vec![GcRefLocation::Register(3)],
            },
            StackMap {
                pc: Pc::new(2, 0),
                live_gc_refs: vec![],
            },
        ];
        let section = artifact_gc_section(0, 48, &maps).expect("the artifact's maps must validate");
        assert_eq!(section.offset_kind, GC_SITE_LOGICAL);
        assert_eq!(section.records.len(), maps.len());
        assert_eq!(section.records[0].safepoint_id, Pc::new(1, 2).to_u64());
        assert_eq!(section.records[0].instruction_offset, 2);
        assert_eq!(section.records[0].live_gc_refs[0].reg_or_const, 3);

        // An undercovering section is refused by the producer's own check.
        let err = verify_gc_stack_map_section(
            &gc_stack_map_section_from_artifact(0, 48, &maps[..1]),
            48,
            &GcPollSites::from_artifact(&maps),
        )
        .expect_err("an undercovering section must be refused");
        assert!(err.contains("no stack map record"), "got: {err}");
    }
}