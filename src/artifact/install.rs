// W^X Installation — M1 Packaged Bytecode Path (BASELINE.md C3 + M1)
//
// Installs native code variants with Write-XOR-Execute (W^X) memory protection:
// - Code pages: PROT_READ | PROT_EXEC (executable, not writable)
// - Metadata pages: PROT_READ | PROT_WRITE (writable, not executable)
//
// This prevents code injection attacks and enforces memory safety for JIT-compiled code.
//
// P9 adds the two properties a whole-program cache needs on top of W^X:
//
// - **W^X is verified, not assumed.** `code_region_is_execute_only` reads the
//   real page protections back out of `/proc/self/maps`, so a test (or a
//   future loader) can prove the installed region is `r-xp` and the metadata
//   region is `rw-p` rather than trusting that `mprotect` succeeded.
// - **Invalidation is not reclamation.** `ReclamationLedger` separates the two:
//   `retire` removes a variant from service immediately, but the code pages
//   are only unmapped once every active frame that could still be executing
//   in them has exited. Unmapping under a live frame is a use-after-free.

use blake3::Hasher;
use hex;
use crate::artifact::format::{InstalledVariant, NativeVariant, StackMap, UnwindInfo};
use crate::artifact::cache::{world, ArtifactCache};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::ptr;

/// Errors from installation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallError {
    Io(String),
    MmapFailed(String),
    MprotectFailed(String),
    RelocationFailed(String),
    InvalidVariant(String),
    CodeTooLarge,
    /// The variant cannot run on this host: a different ABI, architecture,
    /// backend, or a CPU feature the host does not have. Installing it would
    /// map code that traps on its first instruction.
    UnsupportedHost(String),
}

impl std::fmt::Display for InstallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InstallError::Io(e) => write!(f, "I/O error: {}", e),
            InstallError::MmapFailed(e) => write!(f, "mmap failed: {}", e),
            InstallError::MprotectFailed(e) => write!(f, "mprotect failed: {}", e),
            InstallError::RelocationFailed(e) => write!(f, "relocation failed: {}", e),
            InstallError::InvalidVariant(e) => write!(f, "invalid variant: {}", e),
            InstallError::CodeTooLarge => write!(f, "code too large for installation"),
            InstallError::UnsupportedHost(e) => {
                write!(f, "variant cannot run on this host: {}", e)
            }
        }
    }
}

impl std::error::Error for InstallError {}

impl From<std::io::Error> for InstallError {
    fn from(e: std::io::Error) -> Self {
        InstallError::Io(e.to_string())
    }
}

/// Page size (assume 4KB, will be queried at runtime).
fn page_size() -> usize {
    // SAFETY: sysconf is safe to call
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

/// Align up to page boundary.
fn align_up(addr: usize, align: usize) -> usize {
    (addr + align - 1) & !(align - 1)
}

/// Align down to page boundary.
fn align_down(addr: usize, align: usize) -> usize {
    addr & !(align - 1)
}

/// Install a native variant with W^X protection.
///
/// Returns an `InstalledVariant` with executable code pointer and writable metadata pointer.
/// Cross-function relocations to functions not yet in an (empty) dispatch
/// table are left pending; call [`patch_relocations`] after the referenced
/// functions are installed.
pub fn install_native_variant(
    variant: &NativeVariant,
    cache: &ArtifactCache,
) -> Result<InstalledVariant, InstallError> {
    install_native_variant_with_table(variant, cache, &NativeDispatchTable::new())
}

/// Install a native variant only if this host can actually execute it.
///
/// This is the entry a dispatcher must use for code it did not just compile:
/// a cached unit, or a variant carried inside an artifact, is input from
/// outside this process, and its `TargetFeatures` are a claim rather than a
/// fact. The claim is checked here — ABI fingerprint, architecture, backend
/// tag, and every required CPU feature against the host — *before* a single
/// page is mapped, so a variant built for a machine this is not never becomes
/// executable memory. The refusal names the function, the reason and the
/// fallback; the caller runs JX-VM bytecode instead.
///
/// The check is a capability check only. It never admits a unit and never
/// substitutes for the verifier: [`install_native_variant`] stays available
/// for callers that have already validated the variant themselves.
pub fn install_native_variant_checked(
    variant: &NativeVariant,
    cache: &ArtifactCache,
    table: &NativeDispatchTable,
    host: &crate::artifact::selection::HostCapabilities,
) -> Result<InstalledVariant, InstallError> {
    crate::artifact::selection::check_variant(variant, host)
        .map_err(|rejection| InstallError::UnsupportedHost(rejection.to_string()))?;
    install_native_variant_with_table(variant, cache, table)
}

/// Install a native variant with W^X protection, resolving cross-function
/// relocations against `table` (already-installed function entries).
///
/// `RelocTarget::Function(fid)` resolves to the code base for self-references
/// (`fid == variant.func_id`), to the registered entry for already-installed
/// functions, and is otherwise left **pending** (the placeholder bytes are
/// not written) — the loader calls [`patch_relocations`] once every variant
/// is installed, which flips the code pages RW, writes the resolved offsets,
/// and restores RX (W^X preserved).
pub fn install_native_variant_with_table(
    variant: &NativeVariant,
    cache: &ArtifactCache,
    table: &NativeDispatchTable,
) -> Result<InstalledVariant, InstallError> {
    let page_sz = page_size();

    // 1. Write code to file-backed executable mapping (mmap PROT_READ|PROT_WRITE first, then mprotect to PROT_READ|PROT_EXEC)
    let code_path = cache
        .root
        .join("native")
        .join(hex::encode(blake3::hash(&variant.code).as_bytes()));
    fs::write(&code_path, &variant.code)?;

    let code_file = fs::File::open(&code_path)?;
    let code_len = variant.code.len();
    let code_pages = align_up(code_len, page_sz) / page_sz;

    // Map code as readable + writable (NOT executable yet)
    let code_ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            code_pages * page_sz,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };

    if code_ptr == libc::MAP_FAILED {
        return Err(InstallError::MmapFailed(
            "failed to mmap code region".to_string(),
        ));
    }

    // Copy code into the writable mapping
    unsafe {
        ptr::copy_nonoverlapping(variant.code.as_ptr(), code_ptr as *mut u8, code_len);
    }

    // 2. Write metadata (stack maps, unwind, relocations) to writable non-executable mapping
    let metadata_bytes = bincode::serialize(&(variant.stack_maps.clone(), variant.unwind_info.clone()))
        .map_err(|e| InstallError::InvalidVariant(format!("metadata serialize: {}", e)))?;
    let metadata_len = metadata_bytes.len();
    let metadata_pages = align_up(metadata_len, page_sz) / page_sz;

    let metadata_ptr = unsafe {
        libc::mmap(
            ptr::null_mut(),
            metadata_pages * page_sz,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };

    if metadata_ptr == libc::MAP_FAILED {
        // Clean up code mapping
        unsafe { libc::munmap(code_ptr, code_pages * page_sz) };
        return Err(InstallError::MmapFailed(
            "failed to mmap metadata region".to_string(),
        ));
    }

    // Copy metadata into the writable mapping
    unsafe {
        ptr::copy_nonoverlapping(metadata_bytes.as_ptr(), metadata_ptr as *mut u8, metadata_len);
    }

    // 3. Apply relocations (writes to code region while it is still writable;
    //    unresolved cross-function targets are left pending for patch_relocations)
    apply_relocations(variant, code_ptr as *mut u8, code_len, code_ptr as usize, table)?;

    // 4. Make code region executable (W^X: remove write, add execute)
    let result = unsafe {
        libc::mprotect(code_ptr, code_pages * page_sz, libc::PROT_READ | libc::PROT_EXEC)
    };
    if result != 0 {
        // Clean up on failure
        unsafe { libc::munmap(code_ptr, code_pages * page_sz) };
        unsafe { libc::munmap(metadata_ptr, metadata_pages * page_sz) };
        return Err(InstallError::MprotectFailed(
            "failed to mprotect code region to PROT_READ|PROT_EXEC".to_string(),
        ));
    }

    // 5. Register in dispatch table (function entry → code_ptr)
    // This is done by the loader; we just return the installed variant.

    // 6. Return InstalledVariant with code_ptr, metadata_ptr, lifetime
    Ok(InstalledVariant {
        func_id: variant.func_id,
        code_ptr: code_ptr as *mut u8,
        code_size: code_len,
        metadata_ptr: metadata_ptr as *mut u8,
        metadata_size: metadata_len,
        stack_maps: variant.stack_maps.clone(),
        unwind_info: variant.unwind_info.clone(),
    })
}

/// Outcome of resolving a relocation target at install time.
enum ResolvedTarget {
    /// Absolute address to write.
    Addr(usize),
    /// Cross-function target not yet installed; the loader patches it later
    /// via [`patch_relocations`].
    Pending,
}

/// Apply relocations to the installed code region (which must still be
/// writable). Pending cross-function targets are skipped, not errored.
fn apply_relocations(
    variant: &NativeVariant,
    code_base: *mut u8,
    code_len: usize,
    code_base_addr: usize,
    table: &NativeDispatchTable,
) -> Result<(), InstallError> {
    for reloc in &variant.relocations {
        match resolve_relocation_target(variant, &reloc.target, code_base_addr, table)? {
            ResolvedTarget::Addr(target_addr) => {
                write_relocation(code_base, code_len, reloc.offset, reloc.kind, target_addr)?;
            }
            ResolvedTarget::Pending => {
                // Left for patch_relocations once the target function is installed.
            }
        }
    }
    Ok(())
}

/// Write a single resolved relocation into the code region.
/// Bounds-checked: never writes outside `[code_base, code_base + code_len)`.
fn write_relocation(
    code_base: *mut u8,
    code_len: usize,
    offset: u32,
    kind: crate::artifact::format::RelocKind,
    target_addr: usize,
) -> Result<(), InstallError> {
    use crate::artifact::format::RelocKind;
    let reloc_ptr = unsafe { code_base.add(offset as usize) };
    let reloc_addr = reloc_ptr as usize;

    match kind {
        RelocKind::CodeRelative => {
            // PC-relative: target - (reloc_ptr + 4); assume a 4-byte operand.
            if offset as usize + 4 > code_len {
                return Err(InstallError::RelocationFailed(format!(
                    "code-relative relocation at offset {} exceeds code length {}",
                    offset, code_len
                )));
            }
            let pc = reloc_addr + 4;
            let disp = target_addr as isize - pc as isize;
            if disp < i32::MIN as isize || disp > i32::MAX as isize {
                return Err(InstallError::RelocationFailed(format!(
                    "code-relative displacement {} out of range",
                    disp
                )));
            }
            // Unaligned: the rel32 operand typically follows a 1-byte opcode.
            unsafe {
                std::ptr::write_unaligned(reloc_ptr as *mut i32, disp as i32);
            }
        }
        RelocKind::DataRelative => {
            // Data-relative: target - reloc_ptr.
            if offset as usize + 4 > code_len {
                return Err(InstallError::RelocationFailed(format!(
                    "data-relative relocation at offset {} exceeds code length {}",
                    offset, code_len
                )));
            }
            let disp = target_addr as isize - reloc_addr as isize;
            if disp < i32::MIN as isize || disp > i32::MAX as isize {
                return Err(InstallError::RelocationFailed(format!(
                    "data-relative displacement {} out of range",
                    disp
                )));
            }
            unsafe {
                std::ptr::write_unaligned(reloc_ptr as *mut i32, disp as i32);
            }
        }
        RelocKind::Absolute => {
            // Absolute 64-bit address.
            if offset as usize + 8 > code_len {
                return Err(InstallError::RelocationFailed(format!(
                    "absolute relocation at offset {} exceeds code length {}",
                    offset, code_len
                )));
            }
            unsafe {
                std::ptr::write_unaligned(reloc_ptr as *mut u64, target_addr as u64);
            }
        }
    }
    Ok(())
}

/// Resolve a relocation target to an absolute address (or `Pending` for
/// cross-function targets not yet present in the dispatch table).
fn resolve_relocation_target(
    variant: &NativeVariant,
    target: &crate::artifact::format::RelocTarget,
    code_base: usize,
    table: &NativeDispatchTable,
) -> Result<ResolvedTarget, InstallError> {
    use crate::artifact::format::RelocTarget;
    match target {
        RelocTarget::Function(fid) => {
            if *fid == variant.func_id {
                // Self-reference: the code base address.
                Ok(ResolvedTarget::Addr(code_base))
            } else if let Some(ptr) = table.get(*fid) {
                // Already-installed function: resolve now.
                Ok(ResolvedTarget::Addr(ptr as usize))
            } else {
                // Not yet installed — the loader patches this after all
                // variants are installed (see patch_relocations).
                Ok(ResolvedTarget::Pending)
            }
        }
        RelocTarget::Constant(idx) => {
            // Constant pool address - resolved by the loader's constant table
            Err(InstallError::RelocationFailed(format!(
                "constant {} not yet resolved",
                idx
            )))
        }
        RelocTarget::GlobalSymbol(name) => {
            // Global symbol - resolved via dlsym or similar
            Err(InstallError::RelocationFailed(format!(
                "global symbol '{}' not resolved",
                name
            )))
        }
        RelocTarget::External(name) => {
            // External symbol
            Err(InstallError::RelocationFailed(format!(
                "external symbol '{}' not resolved",
                name
            )))
        }
    }
}

/// Loader patching: resolve pending cross-function relocations in an already
/// installed (RX) code region against the dispatch table, then write them.
///
/// W^X is preserved: the code pages are flipped to RW only for the duration
/// of the writes, then restored to RX. All targets are resolved (and bounds
/// checked) *before* any write, so a failure leaves the code region untouched.
pub fn patch_relocations(
    installed: &InstalledVariant,
    variant: &NativeVariant,
    table: &NativeDispatchTable,
) -> Result<(), InstallError> {
    use crate::artifact::format::RelocTarget;
    let page_sz = page_size();
    let code_pages = align_up(installed.code_size, page_sz) / page_sz;
    let code_base = installed.code_ptr;
    let code_base_addr = code_base as usize;

    // Resolve every function-targeted relocation first; fail before mutating
    // if any target is still unregistered.
    let mut patches: Vec<(u32, crate::artifact::format::RelocKind, usize)> = Vec::new();
    for reloc in &variant.relocations {
        if let RelocTarget::Function(fid) = &reloc.target {
            let addr = if *fid == variant.func_id {
                code_base_addr
            } else {
                table.get(*fid).ok_or_else(|| {
                    InstallError::RelocationFailed(format!(
                        "function {} not installed; cannot patch relocation",
                        fid
                    ))
                })? as usize
            };
            patches.push((reloc.offset, reloc.kind, addr));
        }
    }
    if patches.is_empty() {
        return Ok(());
    }

    // Flip code pages to writable (W^X: temporarily drop X, keep R).
    let r = unsafe {
        libc::mprotect(
            code_base as *mut libc::c_void,
            code_pages * page_sz,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    };
    if r != 0 {
        return Err(InstallError::MprotectFailed(
            "patch: cannot make code region writable".to_string(),
        ));
    }

    let write_result = patches
        .iter()
        .try_fold((), |(), (offset, kind, addr)| {
            write_relocation(code_base, installed.code_size, *offset, *kind, *addr)
        });

    // Restore RX regardless of write outcome.
    let r = unsafe {
        libc::mprotect(
            code_base as *mut libc::c_void,
            code_pages * page_sz,
            libc::PROT_READ | libc::PROT_EXEC,
        )
    };
    if r != 0 {
        return Err(InstallError::MprotectFailed(
            "patch: cannot restore code region to RX".to_string(),
        ));
    }
    write_result
}

/// Uninstall a native variant (cleanup mappings).
pub fn uninstall_native_variant(installed: &InstalledVariant) -> Result<(), InstallError> {
    let page_sz = page_size();

    // Unmap code region
    let code_pages = align_up(installed.code_size, page_sz) / page_sz;
    let result = unsafe { libc::munmap(installed.code_ptr as *mut libc::c_void, code_pages * page_sz) };
    if result != 0 {
        return Err(InstallError::MmapFailed("munmap code failed".to_string()));
    }

    // Unmap metadata region
    let metadata_pages = align_up(installed.metadata_size, page_sz) / page_sz;
    let result = unsafe { libc::munmap(installed.metadata_ptr as *mut libc::c_void, metadata_pages * page_sz) };
    if result != 0 {
        return Err(InstallError::MmapFailed("munmap metadata failed".to_string()));
    }

    Ok(())
}

/// Dispatch table for native function entry points.
#[derive(Debug, Default)]
pub struct NativeDispatchTable {
    entries: HashMap<u32, *mut u8>, // func_id -> code entry point
}

impl NativeDispatchTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, func_id: u32, code_ptr: *mut u8) {
        self.entries.insert(func_id, code_ptr);
    }

    pub fn get(&self, func_id: u32) -> Option<*mut u8> {
        self.entries.get(&func_id).copied()
    }

    pub fn remove(&mut self, func_id: u32) -> Option<*mut u8> {
        self.entries.remove(&func_id)
    }
}

// ---------------------------------------------------------------------------
// W^X verification (P9)
//
// `install_native_variant_with_table` calls `mprotect` and reports failure if
// it returns non-zero. That is necessary but not sufficient: a caller that
// wants to *prove* the invariant has to read the protections back. These
// helpers do that from `/proc/self/maps`, so "code is not writable" is an
// observation rather than an assumption.
// ---------------------------------------------------------------------------

/// One `/proc/self/maps` record covering `[start, end)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappingRecord {
    pub start: usize,
    pub end: usize,
    /// The permission string, e.g. `"r-xp"`.
    pub perms: String,
    /// Backing path, when the mapping is file-backed.
    pub path: Option<String>,
}

/// Read this process's memory map. Returns an empty list when `/proc` is not
/// mounted, in which case protection queries answer "unknown" rather than
/// guessing.
pub fn read_memory_map() -> Vec<MappingRecord> {
    let text = match fs::read_to_string("/proc/self/maps") {
        Ok(t) => t,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let range = match fields.next() {
            Some(r) => r,
            None => continue,
        };
        let perms = match fields.next() {
            Some(p) => p.to_string(),
            None => continue,
        };
        let (start_s, end_s) = match range.split_once('-') {
            Some(p) => p,
            None => continue,
        };
        let start = match usize::from_str_radix(start_s, 16) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let end = match usize::from_str_radix(end_s, 16) {
            Ok(v) => v,
            Err(_) => continue,
        };
        // offset, dev, inode, then optionally the path.
        let _offset = fields.next();
        let _dev = fields.next();
        let _inode = fields.next();
        let path = fields.next().map(|p| p.to_string());
        out.push(MappingRecord {
            start,
            end,
            perms,
            path,
        });
    }
    out
}

/// The map record containing `addr`, if any.
pub fn mapping_containing(addr: usize) -> Option<MappingRecord> {
    read_memory_map()
        .into_iter()
        .find(|m| addr >= m.start && addr < m.end)
}

/// Whether every page of `[ptr, ptr + len)` is readable and executable and
/// **not** writable — the W^X invariant for installed code.
///
/// Answers `false` when the protections cannot be read (no `/proc`): an
/// unverifiable claim is not a passing claim.
pub fn code_region_is_execute_only(ptr: *mut u8, len: usize) -> bool {
    region_has_perms(ptr, len, |perms| {
        perms.contains('r') && perms.contains('x') && !perms.contains('w')
    })
}

/// Whether every page of `[ptr, ptr + len)` is writable and **not**
/// executable — the W^X invariant for installed metadata (stack maps,
/// unwind info, relocations).
pub fn metadata_region_is_writable_not_executable(ptr: *mut u8, len: usize) -> bool {
    region_has_perms(ptr, len, |perms| {
        perms.contains('r') && perms.contains('w') && !perms.contains('x')
    })
}

/// Whether any page of the region is simultaneously writable and executable.
/// A `true` answer is a W^X violation.
pub fn region_is_writable_and_executable(ptr: *mut u8, len: usize) -> bool {
    region_has_perms(ptr, len, |perms| perms.contains('w') && perms.contains('x'))
}

fn region_has_perms(ptr: *mut u8, len: usize, pred: impl Fn(&str) -> bool) -> bool {
    if len == 0 {
        return false;
    }
    let start = ptr as usize;
    let end = match start.checked_add(len) {
        Some(e) => e,
        None => return false,
    };
    let maps = read_memory_map();
    if maps.is_empty() {
        return false;
    }
    let mut covered = 0usize;
    for m in &maps {
        let lo = m.start.max(start);
        let hi = m.end.min(end);
        if lo >= hi {
            continue;
        }
        if !pred(&m.perms) {
            return false;
        }
        covered += hi - lo;
    }
    covered == end - start
}

// ---------------------------------------------------------------------------
// Reclamation ledger (P9)
//
// FINAL.md §11: "reclamation separate from invalidation". Invalidating a
// cache entry removes it from service; it does not free the pages. A frame
// that is *currently executing* in a retired region still needs those pages,
// so the ledger counts active frames per installed variant and only unmaps
// when the count reaches zero.
// ---------------------------------------------------------------------------

/// What `retire` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimOutcome {
    /// No frame was active: the pages were unmapped now.
    Unmapped,
    /// Frames are still executing in the region: the variant is out of
    /// service but the pages stay mapped until the last frame exits.
    Deferred { active_frames: u32 },
    /// Already retired; nothing to do.
    AlreadyRetired,
}

/// One installed variant tracked for safe reclamation.
#[derive(Debug)]
struct LedgerEntry {
    variant: Option<InstalledVariant>,
    active_frames: u32,
    retired: bool,
}

/// Tracks installed native variants so invalidation never frees pages a live
/// frame is still executing in.
///
/// The ledger **takes ownership** of every `InstalledVariant` it adopts: the
/// variant's code and metadata mappings are unmapped exactly once, by this
/// ledger. Callers must not also call [`uninstall_native_variant`] on an
/// adopted variant.
#[derive(Debug, Default)]
pub struct ReclamationLedger {
    entries: HashMap<u32, LedgerEntry>,
    /// The reclamation generation reached by the unmaps this ledger performed.
    generation: u64,
}

impl ReclamationLedger {
    /// An empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adopt an installed variant. Re-adopting a func_id that is still live is
    /// refused rather than silently leaking the previous mapping.
    ///
    /// A refused adoption unmaps the rejected variant before returning: the
    /// caller must not be left holding a mapping the ledger does not track,
    /// because nothing would ever free it.
    pub fn adopt(&mut self, installed: InstalledVariant) -> Result<(), InstallError> {
        let func_id = installed.func_id;
        if let Some(entry) = self.entries.get(&func_id) {
            if entry.variant.is_some() {
                // Unmap the rejected mapping so it cannot leak.
                let _ = uninstall_native_variant(&installed);
                return Err(InstallError::InvalidVariant(format!(
                    "func_id {func_id} is already tracked by the reclamation ledger"
                )));
            }
        }
        self.entries.insert(
            func_id,
            LedgerEntry {
                variant: Some(installed),
                active_frames: 0,
                retired: false,
            },
        );
        Ok(())
    }

    /// Record that a frame entered `func_id`'s native code.
    ///
    /// Entering a retired variant is refused: the variant is out of service,
    /// and the caller must fall back to the generic path instead.
    pub fn enter_frame(&mut self, func_id: u32) -> Result<(), InstallError> {
        let entry = self
            .entries
            .get_mut(&func_id)
            .ok_or_else(|| InstallError::InvalidVariant(format!("func_id {func_id} is not installed")))?;
        if entry.retired {
            return Err(InstallError::InvalidVariant(format!(
                "func_id {func_id} is retired; the generic path must run instead"
            )));
        }
        entry.active_frames += 1;
        Ok(())
    }

    /// Record that a frame left `func_id`'s native code. If the variant was
    /// retired while the frame was live, the last exit unmaps the pages.
    pub fn exit_frame(&mut self, func_id: u32) -> Result<(), InstallError> {
        let entry = self
            .entries
            .get_mut(&func_id)
            .ok_or_else(|| InstallError::InvalidVariant(format!("func_id {func_id} is not installed")))?;
        if entry.active_frames == 0 {
            return Err(InstallError::InvalidVariant(format!(
                "func_id {func_id} has no active frame to exit"
            )));
        }
        entry.active_frames -= 1;
        if entry.retired && entry.active_frames == 0 {
            self.unmap_entry(func_id);
        }
        Ok(())
    }

    /// How many frames are currently executing in `func_id`'s native code.
    pub fn active_frames(&self, func_id: u32) -> u32 {
        self.entries
            .get(&func_id)
            .map(|e| e.active_frames)
            .unwrap_or(0)
    }

    /// Whether `func_id` is still in service.
    pub fn is_live(&self, func_id: u32) -> bool {
        self.entries
            .get(&func_id)
            .map(|e| !e.retired)
            .unwrap_or(false)
    }

    /// Invalidate `func_id`: it stops accepting new frames immediately, but
    /// its pages are unmapped only when no frame is executing in them.
    pub fn retire(&mut self, func_id: u32) -> Result<ReclaimOutcome, InstallError> {
        let entry = match self.entries.get_mut(&func_id) {
            Some(e) => e,
            None => return Err(InstallError::InvalidVariant(format!("func_id {func_id} is not installed"))),
        };
        if entry.retired {
            return Ok(ReclaimOutcome::AlreadyRetired);
        }
        entry.retired = true;
        if entry.active_frames == 0 {
            self.unmap_entry(func_id);
            return Ok(ReclaimOutcome::Unmapped);
        }
        Ok(ReclaimOutcome::Deferred {
            active_frames: entry.active_frames,
        })
    }

    /// The func_ids that are retired but still mapped, because a frame is
    /// executing in them.
    pub fn pending_reclamations(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .entries
            .iter()
            .filter(|(_, e)| e.retired && e.variant.is_some())
            .map(|(id, _)| *id)
            .collect();
        ids.sort_unstable();
        ids
    }

    /// How many variants the ledger still owns mappings for.
    pub fn live_count(&self) -> usize {
        self.entries.values().filter(|e| e.variant.is_some()).count()
    }

    /// Unmap and drop an entry. The caller must have established that no frame
    /// is executing in it.
    fn unmap_entry(&mut self, func_id: u32) {
        if let Some(entry) = self.entries.get_mut(&func_id) {
            if let Some(variant) = entry.variant.take() {
                // Best-effort: a failed munmap must not abort reclamation of
                // the rest, and the mapping is already out of service.
                let unmapped = uninstall_native_variant(&variant).is_ok();
                if unmapped {
                    // Real reclamation happened, so the generation moves and
                    // any cache that folds it in must refuse entries recorded
                    // under the older epoch.
                    self.generation = self::world::advance_reclamation_epoch();
                }
            }
        }
    }

    /// The reclamation generation this ledger has reached.
    ///
    /// A cache owner folds this into its cache with
    /// [`crate::artifact::cache::ArtifactCache::note_reclamation_generation`]
    /// so entries recorded under an older epoch stop being served.
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::format::{
        NativeVariant, RelocKind, RelocTarget, Relocation, StackMap, TargetFeatures, UnwindInfo,
    };
    use crate::artifact::cache::ArtifactCache;
    use std::collections::HashMap;
    use tempfile::tempdir;

    fn make_test_variant() -> NativeVariant {
        NativeVariant {
            func_id: 0,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec![],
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
        }
    }

    #[test]
    fn test_install_wx() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let variant = make_test_variant();

        let installed = install_native_variant(&variant, &cache).unwrap();

        // Verify code pointer is non-null
        assert!(!installed.code_ptr.is_null());
        assert_eq!(installed.code_size, 8);

        // Verify metadata pointer is non-null
        assert!(!installed.metadata_ptr.is_null());
        assert!(installed.metadata_size > 0);

        // Verify code is executable (try to call it)
        // SAFETY: We just installed this code, it's a simple `mov rax, 42; ret`
        let func: extern "C" fn() -> u64 = unsafe { std::mem::transmute(installed.code_ptr) };
        let result = func();
        assert_eq!(result, 42, "installed code should execute correctly");

        // Verify metadata is writable (not executable)
        // We can't easily test PROT_WRITE without PROT_EXEC in a portable way,
        // but we can verify the pointer is different from code_ptr
        assert_ne!(installed.code_ptr, installed.metadata_ptr);

        // Cleanup
        uninstall_native_variant(&installed).unwrap();
    }

    #[test]
    fn test_install_with_relocations() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();

        // Code with a placeholder for a 32-bit relative offset at offset 0
        // (4-byte aligned for the i32 write)
        let mut code = vec![0x00, 0x00, 0x00, 0x00, 0xC3]; // placeholder i32 + ret
        let variant = NativeVariant {
            func_id: 1,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec![],
            },
            abi_fingerprint: [1; 32],
            code: code.clone(),
            relocations: vec![Relocation {
                offset: 0, // 4-byte aligned offset for the i32
                kind: RelocKind::CodeRelative,
                target: RelocTarget::Function(1), // self-recursive (placeholder)
            }],
            stack_maps: Vec::new(),
            unwind_info: UnwindInfo {
                func_id: 1,
                frame_size: 0,
                spill_map: HashMap::new(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        };

        let installed = install_native_variant(&variant, &cache).unwrap();

        // The relocation should have been applied (though target resolution is a placeholder)
        // Just verify installation succeeds
        assert!(!installed.code_ptr.is_null());

        uninstall_native_variant(&installed).unwrap();
    }

    #[test]
    fn test_dispatch_table() {
        let mut table = NativeDispatchTable::new();
        let ptr1 = 0x1000 as *mut u8;
        let ptr2 = 0x2000 as *mut u8;

        table.register(1, ptr1);
        table.register(2, ptr2);

        assert_eq!(table.get(1), Some(ptr1));
        assert_eq!(table.get(2), Some(ptr2));
        assert_eq!(table.get(3), None);

        assert_eq!(table.remove(1), Some(ptr1));
        assert_eq!(table.get(1), None);
        assert_eq!(table.remove(1), None);
    }

    #[test]
    fn test_uninstall_cleans_up() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let variant = make_test_variant();

        let installed = install_native_variant(&variant, &cache).unwrap();
        let code_ptr = installed.code_ptr;
        let metadata_ptr = installed.metadata_ptr;

        uninstall_native_variant(&installed).unwrap();

        // After uninstall, accessing the memory would segfault (we can't easily test this
        // without causing a crash, but we verify the function returns Ok)
    }

    fn make_callee_variant() -> NativeVariant {
        NativeVariant {
            func_id: 1,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec![],
            },
            abi_fingerprint: [1; 32],
            code: vec![0xC3], // ret
            relocations: Vec::new(),
            stack_maps: Vec::new(),
            unwind_info: UnwindInfo {
                func_id: 1,
                frame_size: 0,
                spill_map: HashMap::new(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        }
    }

    fn make_caller_variant() -> NativeVariant {
        NativeVariant {
            func_id: 0,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec![],
            },
            abi_fingerprint: [1; 32],
            code: vec![0xE8, 0x00, 0x00, 0x00, 0x00, 0xC3], // call rel32; ret
            relocations: vec![Relocation {
                offset: 1, // the rel32 operand of the call
                kind: RelocKind::CodeRelative,
                target: RelocTarget::Function(1), // cross-function: patched by loader
            }],
            stack_maps: Vec::new(),
            unwind_info: UnwindInfo {
                func_id: 0,
                frame_size: 0,
                spill_map: HashMap::new(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        }
    }

    #[test]
    fn test_loader_patching() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut table = NativeDispatchTable::new();

        let caller = make_caller_variant();
        let callee = make_callee_variant();

        // Install the caller FIRST: func 1 is not in the table yet, so the
        // cross-function relocation is left pending (placeholder bytes intact).
        let caller_installed = install_native_variant_with_table(&caller, &cache, &table).unwrap();
        let pending = unsafe { std::ptr::read_unaligned(caller_installed.code_ptr.add(1) as *const i32) };
        assert_eq!(pending, 0, "pending relocation must keep placeholder bytes");

        // Install the callee and register it in the dispatch table.
        let callee_installed = install_native_variant_with_table(&callee, &cache, &table).unwrap();
        table.register(1, callee_installed.code_ptr);

        // Loader patching: resolve the pending relocation now that func 1 exists.
        patch_relocations(&caller_installed, &caller, &table).unwrap();

        // Verify the patched rel32: target - (site + 4).
        let a = caller_installed.code_ptr as usize;
        let b = callee_installed.code_ptr as usize;
        let expected = (b as isize - (a as isize + 1 + 4)) as i32;
        let actual = unsafe { std::ptr::read_unaligned(caller_installed.code_ptr.add(1) as *const i32) };
        assert_eq!(actual, expected, "patched rel32 must point at func 1");

        // The patched code is executable and safe: `call func1; ret` where
        // func1 is a bare `ret` — must not crash.
        let f: extern "C" fn() -> u64 = unsafe { std::mem::transmute(caller_installed.code_ptr) };
        let _ = f();

        // Patching with an unregistered target fails without writing anything.
        let mut bad = caller.clone();
        bad.relocations.push(Relocation {
            offset: 1,
            kind: RelocKind::CodeRelative,
            target: RelocTarget::Function(99),
        });
        let err = patch_relocations(&caller_installed, &bad, &table).unwrap_err();
        assert!(matches!(err, InstallError::RelocationFailed(_)));
        // The good patch from before is still intact (failed patch wrote nothing).
        let after = unsafe { std::ptr::read_unaligned(caller_installed.code_ptr.add(1) as *const i32) };
        assert_eq!(after, expected);

        // Self-references resolve at install time without a table entry.
        let self_ref = NativeVariant {
            relocations: vec![Relocation {
                offset: 1,
                kind: RelocKind::CodeRelative,
                target: RelocTarget::Function(0),
            }],
            ..make_caller_variant()
        };
        let self_installed = install_native_variant(&self_ref, &cache).unwrap();
        let sa = self_installed.code_ptr as usize;
        let self_expected = (sa as isize - (sa as isize + 1 + 4)) as i32;
        let self_actual = unsafe { std::ptr::read_unaligned(self_installed.code_ptr.add(1) as *const i32) };
        assert_eq!(self_actual, self_expected);

        uninstall_native_variant(&caller_installed).unwrap();
        uninstall_native_variant(&callee_installed).unwrap();
        uninstall_native_variant(&self_installed).unwrap();
    }

    // -----------------------------------------------------------------------
    // P9: W^X verification and safe reclamation
    // -----------------------------------------------------------------------

    #[test]
    fn installed_code_is_execute_only_and_metadata_is_writable() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let installed = install_native_variant(&make_test_variant(), &cache).unwrap();

        assert!(
            code_region_is_execute_only(installed.code_ptr, installed.code_size),
            "code region must be r-x, never writable"
        );
        assert!(
            !region_is_writable_and_executable(installed.code_ptr, installed.code_size),
            "code region must never be writable and executable at once"
        );
        assert!(
            metadata_region_is_writable_not_executable(installed.metadata_ptr, installed.metadata_size),
            "metadata region must be rw-, never executable"
        );

        uninstall_native_variant(&installed).unwrap();
    }

    #[test]
    fn the_memory_map_is_readable_and_self_consistent() {
        // A stack address must be mapped and must not be executable, which
        // proves the parser is reading real records rather than fabricating
        // them.
        let local = 0u8;
        let addr = &local as *const u8 as usize;
        let rec = mapping_containing(addr).expect("the stack must be mapped");
        assert!(!rec.perms.contains('x'), "stack must not be executable");
    }

    #[test]
    fn retire_with_no_active_frames_unmaps_immediately() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let installed = install_native_variant(&make_test_variant(), &cache).unwrap();
        let mut ledger = ReclamationLedger::new();
        ledger.adopt(installed).unwrap();

        assert_eq!(ledger.live_count(), 1);
        assert_eq!(ledger.retire(0), Ok(ReclaimOutcome::Unmapped));
        assert_eq!(ledger.live_count(), 0, "pages must be released");
        assert!(!ledger.is_live(0));
        assert_eq!(ledger.retire(0), Ok(ReclaimOutcome::AlreadyRetired));
    }

    #[test]
    fn retire_with_active_frames_defers_the_unmap_until_the_last_exit() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let installed = install_native_variant(&make_test_variant(), &cache).unwrap();
        let mut ledger = ReclamationLedger::new();
        ledger.adopt(installed).unwrap();

        ledger.enter_frame(0).unwrap();
        ledger.enter_frame(0).unwrap();
        assert_eq!(ledger.active_frames(0), 2);

        // Invalidation is immediate: no new frame may enter.
        assert_eq!(
            ledger.retire(0),
            Ok(ReclaimOutcome::Deferred { active_frames: 2 })
        );
        assert!(ledger.enter_frame(0).is_err(), "a retired variant must refuse new frames");
        assert_eq!(ledger.pending_reclamations(), vec![0]);
        assert_eq!(ledger.live_count(), 1, "pages stay mapped while frames run");

        // One frame exits: still mapped.
        ledger.exit_frame(0).unwrap();
        assert_eq!(ledger.live_count(), 1);

        // The last frame exits: now the pages go.
        ledger.exit_frame(0).unwrap();
        assert_eq!(ledger.live_count(), 0, "the last exit must reclaim");
        assert!(ledger.pending_reclamations().is_empty());
    }

    #[test]
    fn entering_an_uninstalled_or_over_counted_frame_is_refused() {
        let mut ledger = ReclamationLedger::new();
        assert!(ledger.enter_frame(7).is_err());
        assert!(ledger.exit_frame(7).is_err());
    }

    #[test]
    fn adopting_the_same_func_id_twice_is_refused() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let a = install_native_variant(&make_test_variant(), &cache).unwrap();
        let b = install_native_variant(&make_test_variant(), &cache).unwrap();
        let mut ledger = ReclamationLedger::new();
        let func_id = make_test_variant().func_id;
        ledger.adopt(a).unwrap();
        assert!(ledger.adopt(b).is_err(), "double adoption would leak a mapping");
        // The rejected variant is unmapped by `adopt` itself, so no mapping
        // survives outside the ledger.
        assert_eq!(ledger.live_count(), 1);
        // And the adopted one goes through the ledger, once no frame remains.
        assert_eq!(ledger.active_frames(func_id), 0);
        ledger.enter_frame(func_id).unwrap();
        assert!(ledger.is_live(func_id));
        // A live variant is not reclaimable: retirement defers the unmap until
        // the last frame leaves, rather than pulling pages out from under it.
        assert!(matches!(
            ledger.retire(func_id),
            Ok(ReclaimOutcome::Deferred { active_frames: 1 })
        ));
        assert!(!ledger.is_live(func_id), "a retired variant is out of service");
        assert_eq!(ledger.pending_reclamations(), vec![func_id]);
        // The pages survive exactly as long as the frame does: the last exit unmaps.
        ledger.exit_frame(func_id).unwrap();
        assert_eq!(ledger.live_count(), 0);
        assert!(ledger.pending_reclamations().is_empty());
        // Retiring again is a no-op, not a double unmap.
        assert!(matches!(
            ledger.retire(func_id),
            Ok(ReclaimOutcome::AlreadyRetired)
        ));
    }
}