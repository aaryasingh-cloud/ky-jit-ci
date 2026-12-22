// Package Format — M1 Packaged Bytecode Path (BASELINE.md C3 + M1)
//
// Per BASELINE.md C3 Package Format: versioning, hashes, signatures, manifest,
// compatibility rules. Per M1: bytecode builder, verifier, loader, small host
// API, object/string/call runtime, initial precise GC. Fresh process loads
// packaged program → checked output.
//
// Determinism: all structures are plain data; encode/decode via bincode is
// byte-deterministic for a given package.

use blake3::Hasher;
use bincode::Options;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::vm::bytecode::{BytecodeFunction, BytecodeModule, Constant, Handler, Pc};
use crate::vm::opcodes::{BlockId, FuncIdx, Reg};

/// A `Read` that counts how many bytes were consumed.
///
/// `bincode::deserialize` allows trailing bytes, which is right for a bare body
/// and wrong for one that is supposed to end exactly where a section begins.
/// Reading through this wrapper answers the question the slice API cannot:
/// how many bytes did the body actually take?
struct CountingReader<'a> {
    inner: &'a [u8],
    pos: usize,
}

impl<'a> CountingReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        CountingReader {
            inner: bytes,
            pos: 0,
        }
    }

    fn consumed(&self) -> usize {
        self.pos
    }
}

impl std::io::Read for CountingReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.pos += n;
        Ok(n)
    }
}

/// The optional, versioned summaries section (BASELINE.md C3 + P9).
///
/// It lives in its own module because it is *additive*: neither `Package` nor
/// `MetalArtifactManifest` folds it into their `bincode` body, so an artifact
/// written before the section existed decodes exactly as it always did.
pub mod summaries;

/// The uniform walk that finds the optional sections riding beside a base
/// container (BASELINE.md C3 + F2/C4).
///
/// Two independent producers append to the same container — the packager's
/// JXSM summaries section and a backend's JXGM GC stack map trailer, written
/// after the manifest has been signed — so a decoder cannot assume which is
/// outermost, or that either is present. This module is the single rule both
/// containers decode by.
pub mod trailer;

/// The JXGM GC stack map codec, resolved to whichever native backend this
/// build has (BASELINE.md F2 / C4).
///
/// The artifact layer is backend-agnostic — a package carries the section
/// beside its body whoever produced it — so it names the codec through this
/// path instead of reaching into a feature-gated backend module. With
/// `llvm-backend` on (the default, and the llvm-only build) this *is*
/// [`crate::backend::llvm::gc`]; a Cranelift-only build gets Cranelift's
/// codec; a build with neither gets a fail-closed stub. The bytes are the
/// same in every configuration that can produce them.
pub mod jxgm;

/// Package magic bytes: "JXPK" (0x4A, 0x58, 0x50, 0x4B)
pub const PACKAGE_MAGIC: [u8; 4] = [0x4A, 0x58, 0x50, 0x4B];
/// Current package format version.
pub const PACKAGE_VERSION: u32 = 1;

/// Top-level package container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Package {
    pub header: PackageHeader,
    pub bytecode: BytecodeSection,
    pub metadata: MetadataSection,
    pub native_variants: Vec<NativeVariant>,
    pub manifest: Manifest,
    /// Optional C3/P9 summaries section: one canonical [`summaries::SummaryRecord`]
    /// per function plus the whole-program `world_hash` derived from them.
    ///
    /// Skipped by serde on purpose. `bincode` is not self-describing, so a new
    /// field inside the body would make every previously written package fail
    /// to decode — the opposite of "old manifests without it still load".
    /// Instead the section is carried *beside* the body (see
    /// [`summaries::append_trailer`]) and re-attached by [`Package::decode`].
    /// `None` means the package carries no summaries, which is exactly how
    /// every package written before this section existed behaves.
    #[serde(skip)]
    pub summaries: Option<summaries::ArtifactSummaries>,
    /// Optional F2/C4 GC stack map section (JXGM), carried beside the body as
    /// a self-locating trailer and re-attached by [`Package::decode`].
    ///
    /// Skipped by serde for the same reason as `summaries`: the section is
    /// additive, and a package written before it existed decodes exactly as it
    /// always did. `None` means the package carries no GC stack maps, which is
    /// how every package written before the section existed behaves.
    #[serde(skip)]
    pub gc_stack_maps: Option<jxgm::GcStackMapSection>,
}

/// Package header with versioning and integrity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackageHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub target_triple: String,
    pub abi_fingerprint: [u8; 32],
    pub content_hash: [u8; 32],
}

/// Bytecode section: all functions, constants, module records, exception tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BytecodeSection {
    pub functions: Vec<FunctionBytecode>,
    pub constants: ConstantPool,
    pub module_records: Vec<ModuleRecord>,
    pub exception_tables: Vec<ExceptionTable>,
}

/// One function's bytecode with its handler table and stack maps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionBytecode {
    pub func_id: u32,
    pub name: String,
    pub bytecode: Vec<u8>,
    pub handler_table: Vec<Handler>,
    pub stack_maps: Vec<StackMap>,
}

/// Constant pool shared across functions (deduplicated).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstantPool {
    pub entries: Vec<Constant>,
}

/// Module record for ES module loading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModuleRecord {
    pub name: String,
    pub entry_func: FuncIdx,
    pub imports: Vec<ModuleImport>,
    pub exports: Vec<ModuleExport>,
}

/// Module import descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModuleImport {
    pub specifier: String,
    pub local_name: String,
    pub import_kind: ImportKind,
}

/// Module export descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModuleExport {
    pub local_name: String,
    pub export_name: String,
    pub export_kind: ExportKind,
}

/// Import kind (ES module).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImportKind {
    Value,
    Namespace,
}

/// Export kind (ES module).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportKind {
    Value,
    Namespace,
}

/// Exception table for a function (handler ranges).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExceptionTable {
    pub func_id: u32,
    pub handlers: Vec<Handler>,
}

/// Stack map at a safepoint: which registers/stack slots hold GC references.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackMap {
    pub pc: Pc,
    pub live_gc_refs: Vec<GcRefLocation>,
}

/// Location of a GC reference at a safepoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GcRefLocation {
    Register(Reg),
    StackSlot(i32), // offset from frame base
}

/// Metadata section: function summaries and dependency graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetadataSection {
    pub summaries: Vec<FunctionSummary>,
    pub dependency_graph: DependencyGraph,
}

/// Function summary for whole-program optimization and caching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionSummary {
    pub func_id: u32,
    pub name: String,
    pub param_count: u32,
    pub register_count: u32,
    pub bytecode_hash: [u8; 32],
    pub effects: FunctionEffects,
    pub call_targets: Vec<CallTargetSummary>,
    pub type_info: TypeInfoSummary,
}

/// Function effects summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionEffects {
    pub may_allocate: bool,
    pub may_call: bool,
    pub may_throw: bool,
    pub may_suspend: bool,
    pub reads_globals: bool,
    pub writes_globals: bool,
}

/// Call target summary for devirtualization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallTargetSummary {
    pub call_site_pc: Pc,
    pub possible_targets: Vec<u32>, // func_ids
    pub is_direct: bool,
}

/// Type information summary for specialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypeInfoSummary {
    pub param_types: Vec<TypeInfo>,
    pub return_type: Option<TypeInfo>,
    pub local_types: Vec<TypeInfo>,
}

/// Type info for a value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypeInfo {
    pub known_type: Option<KnownType>,
    pub int_range: Option<(i64, i64)>,
    pub is_exact_int: bool,
}

/// Known type tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KnownType {
    Undefined,
    Null,
    Boolean,
    Int32,
    Float64,
    String,
    Symbol,
    Object,
    Function,
    Array,
    TypedArray,
}

/// Dependency graph for incremental compilation and cache invalidation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DependencyGraph {
    pub edges: Vec<DependencyEdge>,
    pub world_hash: [u8; 32],
}

/// Dependency edge: func A depends on func B's summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DependencyEdge {
    pub from: u32,
    pub to: u32,
    pub kind: DependencyKind,
}

/// Kind of dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DependencyKind {
    Call,
    Inline,
    TypeFeedback,
    ConstantPropagation,
}

/// Native code variant for a specific target/ABI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NativeVariant {
    pub func_id: u32,
    pub bytecode_hash: [u8; 32],
    pub summary_hashes: Vec<[u8; 32]>,
    pub target_features: TargetFeatures,
    pub abi_fingerprint: [u8; 32],
    pub code: Vec<u8>,
    pub relocations: Vec<Relocation>,
    pub stack_maps: Vec<StackMap>,
    pub unwind_info: UnwindInfo,
}

/// Target CPU features for native variant selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetFeatures {
    pub arch: String,
    pub features: Vec<String>, // e.g., "avx2", "sse4.2", "neon"
}

/// Relocation entry for native code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Relocation {
    pub offset: u32,
    pub kind: RelocKind,
    pub target: RelocTarget,
}

/// Relocation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RelocKind {
    CodeRelative,
    DataRelative,
    Absolute,
}

/// Relocation target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RelocTarget {
    Function(u32),           // func_id
    Constant(u32),           // constant pool index
    GlobalSymbol(String),    // global symbol name
    External(String),        // external symbol
}

/// Unwind information for native frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnwindInfo {
    pub func_id: u32,
    pub frame_size: u32,
    pub spill_map: HashMap<u32, u32>, // value_id -> spill slot offset
    pub gc_ref_offsets: Vec<u32>,
    pub continuation_links: Vec<ContinuationLink>,
}

/// Continuation link between logical states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContinuationLink {
    pub from_state: u32,
    pub to_state: u32,
    pub kind: ContKind,
}

/// Continuation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContKind {
    Normal,
    Exception,
    Deopt,
    OsrEntry,
    OsrExit,
}

/// Manifest: package contents and optional signature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub entries: Vec<ManifestEntry>,
    pub signature: Option<Signature>,
}

/// Manifest entry: one logical component in the package.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub name: String,
    pub hash: [u8; 32],
    pub kind: ManifestEntryKind,
}

/// Kind of manifest entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ManifestEntryKind {
    Bytecode,
    Metadata,
    NativeVariant,
}

/// Signature algorithm identifier: blake3 keyed-hash MAC over the manifest
/// (symmetric; the 32-byte key is the signing secret, and `public_key`
/// carries its blake3 digest as a public key identifier).
pub const SIGNATURE_ALGORITHM: &str = "blake3-keyed-mac-v1";

/// Cryptographic signature over the manifest (BASELINE.md C3: signatures).
///
/// M1 uses a blake3 keyed hash (MAC) as the signature primitive: no external
/// signing dependency is required, and verification is deterministic.
/// `public_key` is `blake3(secret_key)` — it identifies which key signed
/// without revealing it; `signature` is `blake3_keyed(secret_key, message)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Signature {
    pub algorithm: String,
    pub public_key: Vec<u8>,
    pub signature: Vec<u8>,
}

impl Signature {
    /// Compute a signature over `message` with the 32-byte secret `key`.
    pub fn sign(key: &[u8; 32], message: &[u8]) -> Signature {
        let mac = blake3::Hasher::new_keyed(key).update(message).finalize();
        Signature {
            algorithm: SIGNATURE_ALGORITHM.to_string(),
            public_key: blake3::hash(key).as_bytes().to_vec(),
            signature: mac.as_bytes().to_vec(),
        }
    }

    /// Verify this signature over `message` with the 32-byte secret `key`.
    /// Constant-time comparison; fails closed on any mismatch.
    pub fn verify(&self, key: &[u8; 32], message: &[u8]) -> bool {
        if self.algorithm != SIGNATURE_ALGORITHM {
            return false;
        }
        if self.public_key.as_slice() != blake3::hash(key).as_bytes() {
            return false;
        }
        if self.signature.len() != 32 {
            return false;
        }
        let expected = blake3::Hasher::new_keyed(key).update(message).finalize();
        constant_time_eq(expected.as_bytes(), &self.signature)
    }
}

/// Constant-time byte-slice equality (no early exit).
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Loaded package ready for execution.
#[derive(Debug, Clone)]
pub struct LoadedPackage {
    pub bytecode_functions: HashMap<u32, FunctionBytecode>,
    pub native_functions: HashMap<u32, InstalledVariant>,
    pub module_records: Vec<ModuleRecord>,
    pub constants: ConstantPool,
}

/// Installed native variant with executable code pointer.
#[derive(Debug, Clone)]
pub struct InstalledVariant {
    pub func_id: u32,
    pub code_ptr: *mut u8,
    pub code_size: usize,
    pub metadata_ptr: *mut u8,
    pub metadata_size: usize,
    pub stack_maps: Vec<StackMap>,
    pub unwind_info: UnwindInfo,
}

// Safety: InstalledVariant contains raw pointers but is only used in single-threaded
// initialization context. The pointers are valid for the lifetime of the process.
unsafe impl Send for InstalledVariant {}
unsafe impl Sync for InstalledVariant {}

impl Package {
    /// Create a new package with the current version and magic.
    pub fn new(target_triple: String, abi_fingerprint: [u8; 32]) -> Self {
        Package {
            header: PackageHeader {
                magic: PACKAGE_MAGIC,
                version: PACKAGE_VERSION,
                target_triple,
                abi_fingerprint,
                content_hash: [0; 32], // filled in by finalize()
            },
            bytecode: BytecodeSection {
                functions: Vec::new(),
                constants: ConstantPool { entries: Vec::new() },
                module_records: Vec::new(),
                exception_tables: Vec::new(),
            },
            metadata: MetadataSection {
                summaries: Vec::new(),
                dependency_graph: DependencyGraph {
                    edges: Vec::new(),
                    world_hash: [0; 32],
                },
            },
            native_variants: Vec::new(),
            manifest: Manifest {
                entries: Vec::new(),
                signature: None,
            },
            // No summaries until a producer attaches them. A package that says
            // nothing about its summaries is admitted exactly as it always was.
            summaries: None,
            // No GC stack maps until a producer attaches them either.
            gc_stack_maps: None,
        }
    }

    /// Finalize the package: compute content hash and manifest.
    pub fn finalize(&mut self) {
        // Compute content hash over bytecode + metadata
        let mut hasher = Hasher::new();
        let bytecode_bytes = bincode::serialize(&self.bytecode).expect("bytecode serializes");
        let metadata_bytes = bincode::serialize(&self.metadata).expect("metadata serializes");
        hasher.update(&bytecode_bytes);
        hasher.update(&metadata_bytes);
        self.header.content_hash = *hasher.finalize().as_bytes();

        // Build manifest entries
        self.manifest.entries.clear();
        self.manifest.entries.push(ManifestEntry {
            name: "bytecode".to_string(),
            hash: Hasher::new().update(&bytecode_bytes).finalize().into(),
            kind: ManifestEntryKind::Bytecode,
        });
        self.manifest.entries.push(ManifestEntry {
            name: "metadata".to_string(),
            hash: Hasher::new().update(&metadata_bytes).finalize().into(),
            kind: ManifestEntryKind::Metadata,
        });
        for (i, nv) in self.native_variants.iter().enumerate() {
            let code_hash = Hasher::new().update(&nv.code).finalize().into();
            self.manifest.entries.push(ManifestEntry {
                name: format!("native_{}", i),
                hash: code_hash,
                kind: ManifestEntryKind::NativeVariant,
            });
        }
    }

    /// Encode package to bytes (bincode, deterministic).
    ///
    /// When the package carries a summaries section it is appended after the
    /// body as a self-locating trailer, so the base bytes are byte-identical to
    /// what this function has always produced and a decoder that predates the
    /// section still reads the package. A GC stack map section, when present,
    /// is appended after that — the order the two producers write in, so a
    /// container that carries both looks the same whoever encoded it. Neither
    /// section is part of the signed message: both are appended after signing,
    /// and their integrity is admission's own re-derivation.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = bincode::serialize(self).expect("Package is plain serializable data");
        if let Some(section) = &self.summaries {
            summaries::append_trailer(&mut out, section);
        }
        if let Some(section) = &self.gc_stack_maps {
            jxgm::append_gc_stack_map_trailer(&mut out, section)
                .expect("a GC stack map section that decoded encodes again");
        }
        out
    }

    /// Decode package from bytes.
    ///
    /// The optional sections that ride beside the body — the JXSM summaries
    /// section and the JXGM GC stack map section — are located by the uniform
    /// trailer walk ([`trailer::split_artifact_trailers`]) and re-attached when
    /// present. Their absence is not an error; their presence in a form this
    /// build cannot read exactly is.
    pub fn decode(bytes: &[u8]) -> Result<Package, String> {
        let sections = trailer::split_artifact_trailers(bytes, None)?;
        let base_len = sections.base_len;
        // A bare `bincode` body has no length word of its own, so the walk's
        // stop point is the only boundary there is. When the container carries
        // a section, insist the body end exactly there: bytes appended after a
        // section are then a refusal rather than something a decoder quietly
        // absorbs into the base.
        let pkg: Package = if sections.order.is_empty() {
            bincode::deserialize(&bytes[..base_len])
                .map_err(|e| format!("package decode failed: {e}"))?
        } else {
            let mut reader = CountingReader::new(&bytes[..base_len]);
            let pkg: Package = bincode::options()
                .with_fixint_encoding()
                .deserialize_from(&mut reader)
                .map_err(|e| format!("package decode failed: {e}"))?;
            if reader.consumed() != base_len {
                return Err(format!(
                    "trailing bytes after the package body: {} unread",
                    base_len - reader.consumed()
                ));
            }
            pkg
        };
        if pkg.header.magic != PACKAGE_MAGIC {
            return Err(format!(
                "invalid package magic: got {:?}, expected {:?}",
                pkg.header.magic, PACKAGE_MAGIC
            ));
        }
        if pkg.header.version != PACKAGE_VERSION {
            return Err(format!(
                "package version mismatch: got {}, expected {}",
                pkg.header.version, PACKAGE_VERSION
            ));
        }
        let mut pkg = pkg;
        pkg.summaries = sections.summaries;
        pkg.gc_stack_maps = sections.gc_stack_maps;
        Ok(pkg)
    }

    /// The byte string covered by the manifest signature: the canonical
    /// (bincode) encoding of the manifest entries followed by the package
    /// content hash, so the signature binds both the per-section hashes and
    /// the overall content.
    pub fn signed_message(&self) -> Vec<u8> {
        let mut msg = bincode::serialize(&self.manifest.entries)
            .expect("manifest entries are plain serializable data");
        msg.extend_from_slice(&self.header.content_hash);
        msg
    }

    /// Sign the manifest with the 32-byte secret `key` (BASELINE.md C3).
    ///
    /// Note: `finalize()` recomputes the content hash, which changes the
    /// signed message — any signature made before a `finalize()` fails
    /// verification (fail closed) until the package is re-signed.
    pub fn sign(&mut self, key: &[u8; 32]) {
        let msg = self.signed_message();
        self.manifest.signature = Some(Signature::sign(key, &msg));
    }

    /// Verify the manifest signature with the 32-byte secret `key`.
    /// Returns `Err` if the package is unsigned or the signature is invalid.
    pub fn verify_signature(&self, key: &[u8; 32]) -> Result<(), String> {
        match &self.manifest.signature {
            None => Err("package manifest is unsigned".to_string()),
            Some(sig) => {
                if sig.verify(key, &self.signed_message()) {
                    Ok(())
                } else {
                    Err("manifest signature verification failed".to_string())
                }
            }
        }
    }
}

impl Default for Package {
    fn default() -> Self {
        Package::new(
            std::env::consts::ARCH.to_string() + "-" + std::env::consts::OS,
            [0; 32],
        )
    }
}

// ---------------------------------------------------------------------------
// Standalone Metal AOT artifact manifest (BASELINE.md C3 + M4)
//
// A standalone artifact is what `jx --tier=metal-only -o <out> file.js`
// writes: a relocatable LLVM object, a linked native executable that needs
// no compiler at run time, and this manifest. Per C3 the manifest carries
// versioning, hashes, the target/ABI identity, the entry symbol, the
// relocations/extern symbols the image still needs, and the GC stack maps
// (C4/F2) — so a loader can validate the artifact before installing it and
// reject a tampered or incompatible one instead of running it.
//
// Determinism: every field is plain data with a fixed iteration order
// (`spill_map` is a sorted `Vec`, not a `HashMap`), so `encode` is
// byte-deterministic for a given artifact.
// ---------------------------------------------------------------------------

/// Artifact manifest magic: "JXMA" (0x4A, 0x58, 0x4D, 0x41).
pub const ARTIFACT_MAGIC: [u8; 4] = [0x4A, 0x58, 0x4D, 0x41];
/// Current standalone-artifact manifest version.
///
/// v2 added the `backend` field (which native code generator produced the
/// artifact). The bump is deliberate: `bincode` is not self-describing, so a
/// v1 container decoded as v2 would fail *silently* at a random offset. A
/// version gate turns that into an explicit refusal, and `decode` already
/// rejects anything but the current version.
pub const ARTIFACT_VERSION: u32 = 2;

/// Scalar completion type of a standalone artifact's entry function.
///
/// The Metal ABI admits exactly two completion representations: a 64-bit
/// integer (`Value::Int`) and an IEEE double (`Value::Float`/`Number`).
/// Anything else is declined before emission, so the deployed `main` shim
/// only ever has to render one of these two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactEntryRet {
    I64,
    F64,
}

/// Frame/unwind facts for one native function, in a deterministic order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArtifactUnwindInfo {
    pub func_id: u32,
    pub frame_size: u32,
    /// (value id → spill slot offset), sorted by value id.
    pub spill_map: Vec<(u32, u32)>,
    /// Offsets of GC references inside the frame.
    pub gc_ref_offsets: Vec<u32>,
    pub continuation_links: Vec<ContinuationLink>,
}

/// Manifest for one standalone JX-Metal AOT artifact (C3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetalArtifactManifest {
    pub magic: [u8; 4],
    pub version: u32,
    /// LLVM target triple the object was emitted for.
    pub target_triple: String,
    /// Host architecture (`std::env::consts::ARCH`).
    pub arch: String,
    /// Runtime/heap/GC/frame ABI fingerprint (blake3 of the emitted image).
    pub abi_fingerprint: [u8; 32],
    /// Entry symbol inside the object (`jx_func_<entry block id>`).
    pub entry_symbol: String,
    /// Completion representation of the entry function.
    pub entry_ret: ArtifactEntryRet,
    /// blake3 of the guest source that produced the artifact.
    pub source_hash: [u8; 32],
    /// blake3 of the relocatable object bytes.
    pub object_hash: [u8; 32],
    /// blake3 of the linked standalone executable (0 when only an object
    /// was emitted).
    pub image_hash: [u8; 32],
    pub object_size: u64,
    pub image_size: u64,
    /// Symbols the object leaves undefined. A standalone artifact must ship
    /// none: an unresolved runtime helper is refused at emit time rather
    /// than linked into an image that would jump to a missing address.
    pub extern_symbols: Vec<String>,
    /// GC stack maps at every safepoint (C4 / F2).
    pub stack_maps: Vec<StackMap>,
    pub unwind_info: ArtifactUnwindInfo,
    /// Optional keyed-MAC signature over `signed_message` (C3).
    pub signature: Option<Signature>,
    /// Which native backend produced this artifact: `"llvm"` (the default) or
    /// `"cranelift"`.
    ///
    /// The same fact `NativeVariant::target_features` records for the per-unit
    /// cache path, carried here so a standalone artifact states what built it
    /// (F6: an artifact serializes its own assumptions). A loader can refuse
    /// an artifact whose backend this build does not have, instead of
    /// installing code nobody can reproduce or verify.
    pub backend: String,
    /// Optional C3/P9 summaries section: one canonical [`summaries::SummaryRecord`]
    /// per function plus the whole-program `world_hash` derived from them.
    ///
    /// Skipped by serde on purpose: `bincode` is not self-describing, so a new
    /// field inside the manifest body would force an `ARTIFACT_VERSION` bump
    /// that refuses every previously written artifact. The section is instead
    /// appended after this container (see [`summaries::append_section`]), which
    /// already carries an explicit body length, so the split is exact and an
    /// artifact written before the section existed decodes unchanged.
    #[serde(skip)]
    pub summaries: Option<summaries::ArtifactSummaries>,
    /// Optional F2/C4 GC stack map section (JXGM), appended by the backend
    /// emitter *after* the manifest has been signed, and re-attached by
    /// [`MetalArtifactManifest::decode`].
    ///
    /// Skipped by serde for the same reason as `summaries`, and asymmetric
    /// with [`MetalArtifactManifest::encode`] on purpose: the trailer is
    /// written by whoever finishes the artifact, not by the manifest, so
    /// encoding a manifest produces the base container and nothing else. A
    /// decoded manifest therefore carries the section it was read with, and a
    /// freshly built one carries none until an emitter attaches it.
    #[serde(skip)]
    pub gc_stack_maps: Option<jxgm::GcStackMapSection>,
}

impl MetalArtifactManifest {
    /// Build an unsigned manifest for `entry_symbol`, then `finalize` it.
    pub fn new(
        target_triple: String,
        entry_symbol: String,
        entry_ret: ArtifactEntryRet,
        source_hash: [u8; 32],
    ) -> Self {
        MetalArtifactManifest {
            magic: ARTIFACT_MAGIC,
            version: ARTIFACT_VERSION,
            target_triple,
            arch: std::env::consts::ARCH.to_string(),
            abi_fingerprint: [0; 32],
            entry_symbol,
            entry_ret,
            source_hash,
            object_hash: [0; 32],
            image_hash: [0; 32],
            object_size: 0,
            image_size: 0,
            extern_symbols: Vec::new(),
            stack_maps: Vec::new(),
            unwind_info: ArtifactUnwindInfo {
                func_id: 0,
                frame_size: 0,
                spill_map: Vec::new(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
            signature: None,
            // The default backend. A non-default emitter overwrites this; the
            // default is the one that has always been built, so an artifact
            // that says nothing means "LLVM".
            backend: "llvm".to_string(),
            // No summaries until a producer attaches them.
            summaries: None,
            // No GC stack maps until a producer attaches them either.
            gc_stack_maps: None,
        }
    }

    /// Record the emitted object and (optionally) the linked image, and
    /// derive the ABI fingerprint from the bytes that will actually run.
    pub fn finalize(&mut self, object: &[u8], image: Option<&[u8]>) {
        self.object_hash = *blake3::hash(object).as_bytes();
        self.object_size = object.len() as u64;
        // The ABI fingerprint identifies the code the loader installs: the
        // linked image when there is one, the object otherwise.
        let fingerprinted = image.unwrap_or(object);
        self.abi_fingerprint = *blake3::hash(fingerprinted).as_bytes();
        match image {
            Some(img) => {
                self.image_hash = *blake3::hash(img).as_bytes();
                self.image_size = img.len() as u64;
            }
            None => {
                self.image_hash = [0; 32];
                self.image_size = 0;
            }
        }
    }

    /// Encode as a self-identifying container:
    /// `magic | version | manifest_len | bincode(manifest)`.
    ///
    /// A summaries section, when present, is appended after the container. The
    /// base bytes are unchanged, so a decoder that predates the section reads
    /// the manifest exactly as it always did.
    ///
    /// The JXGM GC stack map section is deliberately **not** written here: the
    /// emitters append it themselves after signing, and a manifest that already
    /// carries one (because it was decoded from a container that had it) would
    /// then be written twice — which the trailer walk refuses as a duplicate.
    /// [`MetalArtifactManifest::decode`] re-attaches it on the way in, so a
    /// round trip through the cache still sees it.
    pub fn encode(&self) -> Vec<u8> {
        let body = bincode::serialize(self).expect("manifest is plain serializable data");
        let mut out = Vec::with_capacity(12 + body.len());
        out.extend_from_slice(&self.magic);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        out.extend_from_slice(&body);
        if let Some(section) = &self.summaries {
            summaries::append_section(&mut out, section);
        }
        out
    }

    /// Decode a container written by [`MetalArtifactManifest::encode`], with
    /// whatever optional sections ride beside it.
    ///
    /// The base container carries its own length word, so the boundary is exact
    /// and the walk is exhaustive: every byte after the manifest body must
    /// belong to a recognized section. The JXSM summaries section may sit there
    /// in section form (`magic | version | body_len | body`, what
    /// [`MetalArtifactManifest::encode`] writes) and the JXGM GC stack map
    /// section in trailer form (`body | magic | version | body_len`, what the
    /// emitters append after signing), in either order, either alone, both, or
    /// neither. Anything else — an unknown magic, a stale version, an over-long
    /// body, a duplicated section, a single byte of trailing garbage — is a
    /// refusal.
    pub fn decode(bytes: &[u8]) -> Result<MetalArtifactManifest, String> {
        if bytes.len() < 16 {
            return Err("artifact manifest too short".into());
        }
        if bytes[0..4] != ARTIFACT_MAGIC {
            return Err(format!(
                "invalid artifact manifest magic: got {:?}, expected {:?}",
                &bytes[0..4],
                ARTIFACT_MAGIC
            ));
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != ARTIFACT_VERSION {
            return Err(format!(
                "artifact manifest version mismatch: got {version}, expected {ARTIFACT_VERSION}"
            ));
        }
        let len = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]) as usize;
        let end = len.checked_add(16).ok_or("artifact manifest length overflow")?;
        if end > bytes.len() {
            return Err("artifact manifest body out of bounds".into());
        }
        let mut m: MetalArtifactManifest =
            bincode::deserialize(&bytes[16..end]).map_err(|e| format!("artifact manifest decode failed: {e}"))?;
        if m.magic != ARTIFACT_MAGIC || m.version != ARTIFACT_VERSION {
            return Err("artifact manifest header/body mismatch".into());
        }
        let sections = trailer::split_artifact_trailers(bytes, Some(end))?;
        m.summaries = sections.summaries;
        m.gc_stack_maps = sections.gc_stack_maps;
        Ok(m)
    }

    /// The byte string covered by the signature: the canonical encoding of
    /// every integrity-bearing field, so a signature binds the hashes, the
    /// target/ABI identity and the stack maps together.
    pub fn signed_message(&self) -> Vec<u8> {
        let mut msg = Vec::new();
        msg.extend_from_slice(&self.magic);
        msg.extend_from_slice(&self.version.to_le_bytes());
        msg.extend_from_slice(self.target_triple.as_bytes());
        msg.push(0);
        msg.extend_from_slice(self.arch.as_bytes());
        msg.push(0);
        msg.extend_from_slice(&self.abi_fingerprint);
        msg.extend_from_slice(self.entry_symbol.as_bytes());
        msg.push(0);
        msg.push(match self.entry_ret {
            ArtifactEntryRet::I64 => b'I',
            ArtifactEntryRet::F64 => b'F',
        });
        msg.extend_from_slice(&self.source_hash);
        msg.extend_from_slice(&self.object_hash);
        msg.extend_from_slice(&self.image_hash);
        msg.extend_from_slice(&self.object_size.to_le_bytes());
        msg.extend_from_slice(&self.image_size.to_le_bytes());
        for s in &self.extern_symbols {
            msg.extend_from_slice(s.as_bytes());
            msg.push(0);
        }
        let maps = bincode::serialize(&self.stack_maps).expect("stack maps are plain data");
        msg.extend_from_slice(&maps);
        let unwind = bincode::serialize(&self.unwind_info).expect("unwind info is plain data");
        msg.extend_from_slice(&unwind);
        // The backend is covered too: a signature over an artifact that does
        // not name its code generator would let a signed LLVM artifact be
        // re-labelled as Cranelift (or the reverse) without breaking it.
        msg.extend_from_slice(self.backend.as_bytes());
        msg.push(0);
        msg
    }

    /// Sign the manifest with the 32-byte secret `key` (C3).
    pub fn sign(&mut self, key: &[u8; 32]) {
        let msg = self.signed_message();
        self.signature = Some(Signature::sign(key, &msg));
    }

    /// Verify the manifest signature with the same secret `key`.
    pub fn verify_signature(&self, key: &[u8; 32]) -> Result<(), String> {
        match &self.signature {
            None => Err("artifact manifest is unsigned".into()),
            Some(sig) => {
                if sig.verify(key, &self.signed_message()) {
                    Ok(())
                } else {
                    Err("artifact manifest signature verification failed".into())
                }
            }
        }
    }

    /// Re-derive the recorded hashes from the artifact bytes and compare.
    ///
    /// A loader calls this before installing anything: a manifest whose
    /// hashes do not match the bytes beside it is a tampered or truncated
    /// artifact, and the only sound answer is to refuse it.
    pub fn check_hashes(&self, object: &[u8], image: Option<&[u8]>) -> Result<(), String> {
        if *blake3::hash(object).as_bytes() != self.object_hash {
            return Err("artifact object hash mismatch".into());
        }
        if object.len() as u64 != self.object_size {
            return Err("artifact object size mismatch".into());
        }
        match image {
            Some(img) => {
                if *blake3::hash(img).as_bytes() != self.image_hash {
                    return Err("artifact image hash mismatch".into());
                }
                if img.len() as u64 != self.image_size {
                    return Err("artifact image size mismatch".into());
                }
            }
            None => {
                if self.image_hash != [0; 32] || self.image_size != 0 {
                    return Err("artifact manifest records an image that was not supplied".into());
                }
            }
        }
        Ok(())
    }

    /// Whether this manifest describes a runnable standalone executable
    /// (as opposed to an object-only emission).
    pub fn has_image(&self) -> bool {
        self.image_hash != [0; 32] && self.image_size != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::bytecode::{Block, BytecodeFunction, Constant, Handler, Marker, MarkerKind, Pc};
    use crate::vm::opcodes::{BlockId, FuncIdx, Instr, Opcode, Reg};

    fn make_test_function() -> FunctionBytecode {
        let func = BytecodeFunction {
            name: "test".to_string(),
            param_count: 0,
            register_count: 2,
            constants: vec![Constant::Int(42)],
            blocks: vec![Block {
                instrs: vec![
                    Instr::Const { dst: 0, k: 0 },
                    Instr::Ret { val: 0 },
                ],
            }],
            handlers: Vec::new(),
            markers: vec![
                Marker { pc: Pc::new(0, 0), kind: MarkerKind::Alloc },
                Marker { pc: Pc::new(0, 1), kind: MarkerKind::Safepoint },
            ],
            src_map: Vec::new(),
        };
        let module = BytecodeModule::new(vec![func.clone()], 0);
        let bytecode = module.encode();
        FunctionBytecode {
            func_id: 0,
            name: "test".to_string(),
            bytecode,
            handler_table: Vec::new(),
            stack_maps: vec![
                StackMap {
                    pc: Pc::new(0, 0),
                    live_gc_refs: Vec::new(),
                },
                StackMap {
                    pc: Pc::new(0, 1),
                    live_gc_refs: Vec::new(),
                },
            ],
        }
    }

    #[test]
    fn test_package_roundtrip() {
        let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
        let mut pkg = Package::new(current_target, [1; 32]);
        pkg.bytecode.functions.push(make_test_function());
        pkg.bytecode.constants.entries.push(Constant::Int(42));
        pkg.metadata.summaries.push(FunctionSummary {
            func_id: 0,
            name: "test".to_string(),
            param_count: 0,
            register_count: 2,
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
        pkg.finalize();

        let encoded = pkg.encode();
        let decoded = Package::decode(&encoded).expect("decode failed");

        assert_eq!(decoded.header.magic, PACKAGE_MAGIC);
        assert_eq!(decoded.header.version, PACKAGE_VERSION);
        let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
        assert_eq!(decoded.header.target_triple, current_target);
        assert_eq!(decoded.header.abi_fingerprint, [1; 32]);
        assert_eq!(decoded.bytecode.functions.len(), 1);
        assert_eq!(decoded.bytecode.functions[0].name, "test");
        assert_eq!(decoded.metadata.summaries.len(), 1);
        assert_eq!(decoded.manifest.entries.len(), 2); // bytecode + metadata
    }

    #[test]
    fn test_package_with_native_variant() {
        let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
        let mut pkg = Package::new(current_target, [1; 32]);
        pkg.bytecode.functions.push(make_test_function());
        pkg.native_variants.push(NativeVariant {
            func_id: 0,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec!["avx2".to_string()],
            },
            abi_fingerprint: [1; 32],
            code: vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3], // mov rax, 42; ret
            relocations: Vec::new(),
            stack_maps: Vec::new(),
            unwind_info: UnwindInfo {
                func_id: 0,
                frame_size: 0,
                spill_map: HashMap::new(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        });
        pkg.finalize();

        let encoded = pkg.encode();
        let decoded = Package::decode(&encoded).expect("decode failed");

        assert_eq!(decoded.native_variants.len(), 1);
        assert_eq!(decoded.native_variants[0].func_id, 0);
        assert_eq!(decoded.native_variants[0].code.len(), 8);
        assert_eq!(decoded.manifest.entries.len(), 3); // bytecode + metadata + native
    }

    #[test]
    fn test_package_rejects_wrong_magic() {
        let mut pkg = Package::new("x86_64-linux".to_string(), [1; 32]);
        pkg.header.magic = [0, 0, 0, 0];
        let encoded = pkg.encode();
        let err = Package::decode(&encoded).expect_err("should reject bad magic");
        assert!(err.contains("invalid package magic"));
    }

    #[test]
    fn test_package_rejects_wrong_version() {
        let mut pkg = Package::new("x86_64-linux".to_string(), [1; 32]);
        pkg.header.version = 999;
        let encoded = pkg.encode();
        let err = Package::decode(&encoded).expect_err("should reject bad version");
        assert!(err.contains("version mismatch"));
    }

    #[test]
    fn test_signature_verification() {
        let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
        let mut pkg = Package::new(current_target, [1; 32]);
        pkg.bytecode.functions.push(make_test_function());
        pkg.bytecode.constants.entries.push(Constant::Int(42));
        pkg.finalize();

        let key = [7u8; 32];

        // Unsigned package fails verification.
        assert!(pkg.verify_signature(&key).is_err());

        // Sign and verify round-trips.
        pkg.sign(&key);
        assert!(pkg.manifest.signature.is_some());
        assert_eq!(
            pkg.manifest.signature.as_ref().unwrap().algorithm,
            SIGNATURE_ALGORITHM
        );
        assert!(pkg.verify_signature(&key).is_ok());

        // Wrong key fails (public-key digest does not match).
        let wrong_key = [8u8; 32];
        assert!(pkg.verify_signature(&wrong_key).is_err());

        // Tampered content + re-finalize changes the content hash, which is
        // part of the signed message → signature must fail (fail closed).
        pkg.bytecode.constants.entries.push(Constant::Int(43));
        pkg.finalize();
        assert!(pkg.verify_signature(&key).is_err());

        // Re-sign after finalize, then encode/decode round-trip preserves it.
        pkg.sign(&key);
        let decoded = Package::decode(&pkg.encode()).expect("decode failed");
        assert!(decoded.verify_signature(&key).is_ok());

        // Corrupted signature bytes fail verification.
        let mut bad = decoded.clone();
        if let Some(sig) = &mut bad.manifest.signature {
            sig.signature[0] ^= 0xFF;
        }
        assert!(bad.verify_signature(&key).is_err());

        // Corrupted public key (wrong key identity) fails verification.
        let mut bad2 = decoded.clone();
        if let Some(sig) = &mut bad2.manifest.signature {
            sig.public_key[0] ^= 0xFF;
        }
        assert!(bad2.verify_signature(&key).is_err());

        // Unknown algorithm fails verification.
        let mut bad3 = decoded;
        if let Some(sig) = &mut bad3.manifest.signature {
            sig.algorithm = "rot13".to_string();
        }
        assert!(bad3.verify_signature(&key).is_err());
    }

    // -----------------------------------------------------------------------
    // Standalone-artifact manifest (JXMA)
    // -----------------------------------------------------------------------

    fn artifact_manifest() -> MetalArtifactManifest {
        let mut m = MetalArtifactManifest::new(
            "x86_64-unknown-linux-gnu".into(),
            "jx_func_0".into(),
            ArtifactEntryRet::F64,
            [3u8; 32],
        );
        m.finalize(&[1, 2, 3], Some(&[4, 5, 6]));
        m
    }

    #[test]
    fn artifact_manifest_defaults_to_the_default_backend() {
        let m = artifact_manifest();
        assert_eq!(m.backend, "llvm", "an artifact that says nothing is LLVM");
        assert_eq!(m.version, ARTIFACT_VERSION);
        assert_eq!(&m.magic, b"JXMA");
    }

    #[test]
    fn artifact_manifest_round_trips_with_its_backend() {
        let mut m = artifact_manifest();
        m.backend = "cranelift".to_string();
        let back = MetalArtifactManifest::decode(&m.encode()).expect("decodes");
        assert_eq!(back, m);
        assert_eq!(back.backend, "cranelift");
        assert!(back.check_hashes(&[1, 2, 3], Some(&[4, 5, 6])).is_ok());
        // A one-byte edit of the object the manifest describes must fail.
        assert!(back.check_hashes(&[1, 2, 4], Some(&[4, 5, 6])).is_err());
    }

    #[test]
    fn artifact_manifest_version_gate_is_explicit() {
        let m = artifact_manifest();
        let bytes = m.encode();
        // Truncated, bad magic and stale version all fail closed.
        assert!(MetalArtifactManifest::decode(&bytes[..8]).is_err());
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(MetalArtifactManifest::decode(&bad).is_err());
        let mut stale = bytes.clone();
        stale[4] = (ARTIFACT_VERSION - 1) as u8;
        assert!(MetalArtifactManifest::decode(&stale).is_err());
    }

    #[test]
    fn artifact_signature_binds_the_backend() {
        let key = [0x11u8; 32];
        let mut m = artifact_manifest();
        m.backend = "cranelift".to_string();
        m.sign(&key);
        assert!(m.verify_signature(&key).is_ok());
        // Re-labelling the backend must break the signature: the signed
        // message covers it, so a signed LLVM artifact cannot be passed off as
        // a Cranelift one (or the reverse).
        let mut relabelled = m.clone();
        relabelled.backend = "llvm".to_string();
        assert!(relabelled.verify_signature(&key).is_err());
        // A different key must not verify either.
        assert!(m.verify_signature(&[0x22u8; 32]).is_err());
        // Unsigned must not verify.
        let mut unsigned = m.clone();
        unsigned.signature = None;
        assert!(unsigned.verify_signature(&key).is_err());
    }
}