//! JXGM: one codec path for the GC stack map section, whichever native
//! backend this build has.
//!
//! The JXGM container (`magic | version | body_len | bincode(body)`) is
//! BASELINE finding F2 / contract C4 made concrete: one function's GC stack
//! maps as *image-side* data, so a loader can validate an artifact with no
//! compiler, no process and no trust in whoever produced it. Both native
//! backends ship the same container — the LLVM backend defines it in
//! [`crate::backend::llvm::gc`] and the Cranelift backend re-exports those
//! definitions when it can and carries a byte-identical mirror when it
//! cannot.
//!
//! # Why this module exists
//!
//! The artifact layer is backend-*agnostic*: a package carries a GC stack map
//! section beside its body no matter which backend produced it, and the
//! uniform trailer walk ([`super::trailer`]) locates it by a magic that is the
//! section's own. Reaching for a backend module directly made that agnosticism
//! a lie — `backend::cranelift` is behind `cranelift-backend`, so a
//! `--no-default-features --features llvm-backend` build could not compile the
//! artifact layer at all, even though LLVM's codec was sitting right there.
//!
//! So the artifact layer names the codec through *this* path, and this module
//! resolves it once:
//!
//! | build | codec |
//! |-------|-------|
//! | `llvm-backend` (default, and llvm-only) | [`crate::backend::llvm::gc`] |
//! | `cranelift-backend` only | [`crate::backend::cranelift::gc`] (its mirror) |
//! | neither | the fail-closed stub below |
//!
//! # The bytes do not depend on the build
//!
//! Every configuration that can *produce* JXGM bytes produces the same bytes
//! for the same section: with `llvm-backend` on, Cranelift re-exports LLVM's
//! definitions rather than keeping a second opinion, so the two features
//! cannot drift. The mirror exists only for a Cranelift-only build, and
//! [`crate::backend::cranelift::gc`] pins it against hand-written bytes; the
//! artifact tests pin the same hand-written bytes here, so a build with
//! either feature — or with both — is checked against one layout.
//!
//! # Fail-closed with no native backend
//!
//! A build with neither feature has no code generator, so it has no codec:
//! nothing can emit a section and nothing should accept one. The stub keeps
//! the artifact layer compiling in that configuration (the VM path still
//! loads packages, which is the whole point of M1) while every entry point
//! refuses, so a container carrying JXGM bytes is rejected rather than
//! silently skimmed. The section is never optional-and-ignored: absence is
//! fine, presence in a form this build cannot read exactly is an error.

#[cfg(feature = "llvm-backend")]
pub use crate::backend::llvm::gc::{
    decode_gc_stack_map_section, encode_gc_stack_map_section, gc_record_hash, gc_section_hash,
    gc_stack_map_section_from_artifact, looks_like_gc_stack_map_section,
    split_gc_stack_map_trailer, verify_gc_stack_map_section, append_gc_stack_map_trailer,
    GcPollSites, GcStackMapLocation, GcStackMapRecord, GcStackMapSection, GC_SITE_LOGICAL,
    GC_SITE_NATIVE, GC_STACK_MAP_SECTION_MAGIC, GC_STACK_MAP_SECTION_NAME,
    GC_STACK_MAP_SECTION_VERSION, LOC_KIND_CONSTANT, LOC_KIND_REGISTER, LOC_KIND_STACK,
};

/// A Cranelift-only build: the Cranelift backend's own codec, which is the
/// LLVM one when that feature is on and a pinned mirror when it is not.
#[cfg(all(not(feature = "llvm-backend"), feature = "cranelift-backend"))]
pub use crate::backend::cranelift::gc::{
    decode_gc_stack_map_section, encode_gc_stack_map_section, gc_record_hash, gc_section_hash,
    gc_stack_map_section_from_artifact, looks_like_gc_stack_map_section,
    split_gc_stack_map_trailer, verify_gc_stack_map_section, append_gc_stack_map_trailer,
    GcPollSites, GcStackMapLocation, GcStackMapRecord, GcStackMapSection, GC_SITE_LOGICAL,
    GC_SITE_NATIVE, GC_STACK_MAP_SECTION_MAGIC, GC_STACK_MAP_SECTION_NAME,
    GC_STACK_MAP_SECTION_VERSION, LOC_KIND_CONSTANT, LOC_KIND_REGISTER, LOC_KIND_STACK,
};

/// No native backend in this build.
///
/// The container's framing constants are still spelled out — a loader has to
/// recognize the magic to refuse a section rather than mis-read it as body
/// bytes — but nothing here can encode, decode or validate a section, and
/// every function says so instead of guessing.
#[cfg(all(not(feature = "llvm-backend"), not(feature = "cranelift-backend")))]
mod no_backend {
    use serde::{Deserialize, Serialize};

    /// The only version any build has ever written.
    pub const GC_STACK_MAP_SECTION_VERSION: u32 = 1;
    /// `"JXGM"`.
    pub const GC_STACK_MAP_SECTION_MAGIC: [u8; 4] = [0x4A, 0x58, 0x47, 0x4D];
    /// The ELF section name the object writers use.
    pub const GC_STACK_MAP_SECTION_NAME: &str = ".jxgcstackmaps";
    /// A site position is a native code offset.
    pub const GC_SITE_NATIVE: u32 = 0;
    /// A site position is a logical in-block index.
    pub const GC_SITE_LOGICAL: u32 = 1;
    pub const LOC_KIND_REGISTER: u32 = 0;
    pub const LOC_KIND_STACK: u32 = 1;
    pub const LOC_KIND_CONSTANT: u32 = 2;

    /// One value's machine location. Shape only: this build never fills one in.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub struct GcStackMapLocation {
        pub value_id: u32,
        pub kind: u32,
        pub reg_or_const: u64,
        pub offset: i32,
    }

    /// One safepoint's map. Shape only.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct GcStackMapRecord {
        pub safepoint_id: u64,
        pub instruction_offset: u32,
        pub live_gc_refs: Vec<GcStackMapLocation>,
        pub live_values: Vec<GcStackMapLocation>,
        pub record_hash: [u8; 32],
    }

    /// The whole section. Shape only.
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct GcStackMapSection {
        pub version: u32,
        pub func_id: u32,
        pub frame_size: u32,
        pub offset_kind: u32,
        pub records: Vec<GcStackMapRecord>,
        pub section_hash: [u8; 32],
    }

    /// The poll sites an image declares. Always empty here: no image is built.
    #[derive(Debug, Clone, Default)]
    pub struct GcPollSites {
        pub safepoint_ids: Vec<u64>,
        pub instruction_offsets: Vec<u32>,
    }

    impl GcPollSites {
        /// The sites an artifact manifest declares.
        pub fn from_artifact(maps: &[crate::artifact::format::StackMap]) -> Self {
            GcPollSites {
                safepoint_ids: maps.iter().map(|m| m.pc.to_u64()).collect(),
                instruction_offsets: maps.iter().map(|m| m.pc.offset).collect(),
            }
        }
    }

    /// Why every entry point below refuses.
    fn no_codec(what: &str) -> String {
        format!(
            "this build has no native backend, so it has no JXGM codec: {what} is not available"
        )
    }

    /// Zeros: nothing here can hash, and a section carrying a zero record
    /// hash is refused by [`verify_gc_stack_map_section`] rather than
    /// accepted on a hash nobody computed.
    pub fn gc_record_hash(_rec: &GcStackMapRecord) -> [u8; 32] {
        [0u8; 32]
    }

    /// Zeros, for the same reason as [`gc_record_hash`].
    pub fn gc_section_hash(_section: &GcStackMapSection) -> [u8; 32] {
        [0u8; 32]
    }

    /// An empty section describing no safepoint: a shape, not a section. It
    /// carries no records, so it cannot be mistaken for a real one, and
    /// [`verify_gc_stack_map_section`] refuses it the moment any poll site is
    /// declared.
    pub fn gc_stack_map_section_from_artifact(
        _func_id: u32,
        _frame_size: u32,
        _maps: &[crate::artifact::format::StackMap],
    ) -> GcStackMapSection {
        GcStackMapSection {
            version: GC_STACK_MAP_SECTION_VERSION,
            func_id: _func_id,
            frame_size: _frame_size,
            offset_kind: GC_SITE_LOGICAL,
            records: Vec::new(),
            section_hash: [0u8; 32],
        }
    }

    pub fn encode_gc_stack_map_section(_section: &GcStackMapSection) -> Result<Vec<u8>, String> {
        Err(no_codec("encoding a GC stack map section"))
    }

    pub fn decode_gc_stack_map_section(_bytes: &[u8]) -> Result<GcStackMapSection, String> {
        Err(no_codec("decoding a GC stack map section"))
    }

    pub fn looks_like_gc_stack_map_section(bytes: &[u8]) -> bool {
        bytes.len() >= 4 && bytes[0..4] == GC_STACK_MAP_SECTION_MAGIC
    }

    pub fn append_gc_stack_map_trailer(
        _out: &mut Vec<u8>,
        _section: &GcStackMapSection,
    ) -> Result<(), String> {
        Err(no_codec("appending a GC stack map section"))
    }

    /// `(base_len, section)`: the bytes before the trailer, and the section
    /// riding on it. A container whose last 16 bytes do not carry the magic is
    /// left exactly as it was — `Ok((bytes.len(), None))` — which is how every
    /// artifact written before this section existed decodes. One that *does*
    /// carry the magic is refused here rather than read as body bytes.
    pub fn split_gc_stack_map_trailer(
        bytes: &[u8],
    ) -> Result<(usize, Option<GcStackMapSection>), String> {
        if bytes.len() < 16 {
            return Ok((bytes.len(), None));
        }
        if bytes[bytes.len() - 16..bytes.len() - 12] != GC_STACK_MAP_SECTION_MAGIC {
            return Ok((bytes.len(), None));
        }
        Err(no_codec("splitting a GC stack map section"))
    }

    pub fn verify_gc_stack_map_section(
        _section: &GcStackMapSection,
        _frame_size: u32,
        _sites: &GcPollSites,
    ) -> Result<(), String> {
        Err(no_codec("verifying a GC stack map section"))
    }
}

#[cfg(all(not(feature = "llvm-backend"), not(feature = "cranelift-backend")))]
pub use no_backend::*;