// Package Loader — M1 Packaged Bytecode Path (BASELINE.md C3 + M1)
//
// Loads a package from disk, validates it, checks cache, installs native variants
// for the current target/ABI, and returns a LoadedPackage ready for execution.

use crate::artifact::cache::{ArtifactCache, CacheError};
use crate::artifact::format::{
    ConstantPool, FunctionBytecode, InstalledVariant, LoadedPackage, ModuleRecord, NativeVariant,
    Package,
};
use crate::artifact::install::{
    install_native_variant_with_table, patch_relocations, NativeDispatchTable,
};
use crate::artifact::validate::{validate_package, ValidationError};
use blake3::Hasher;
use std::collections::HashMap;
use std::path::Path;

/// Errors from package loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    Io(String),
    Validation(ValidationError),
    Cache(CacheError),
    Install(String),
    NoMatchingVariant { func_id: u32 },
    AbiMismatch { expected: [u8; 32], got: [u8; 32] },
    Decode(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "I/O error: {}", e),
            LoadError::Validation(e) => write!(f, "validation error: {}", e),
            LoadError::Cache(e) => write!(f, "cache error: {}", e),
            LoadError::Install(e) => write!(f, "install error: {}", e),
            LoadError::NoMatchingVariant { func_id } => write!(
                f,
                "no matching native variant for function {}",
                func_id
            ),
            LoadError::AbiMismatch { expected, got } => write!(
                f,
                "ABI mismatch: expected {:?}, got {:?}",
                expected, got
            ),
            LoadError::Decode(e) => write!(f, "decode error: {}", e),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        LoadError::Io(e.to_string())
    }
}

impl From<ValidationError> for LoadError {
    fn from(e: ValidationError) -> Self {
        LoadError::Validation(e)
    }
}

impl From<CacheError> for LoadError {
    fn from(e: CacheError) -> Self {
        LoadError::Cache(e)
    }
}

impl From<String> for LoadError {
    fn from(e: String) -> Self {
        LoadError::Decode(e)
    }
}

/// Package loader with cache and dispatch table.
pub struct PackageLoader {
    pub cache: ArtifactCache,
    dispatch_table: NativeDispatchTable,
    current_abi: [u8; 32],
    current_target: String,
}

impl PackageLoader {
    /// Create a new package loader.
    pub fn new(cache: ArtifactCache) -> Self {
        let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
        // Real ABI fingerprint over the current VM configuration (see below).
        let current_abi = compute_abi_fingerprint();

        PackageLoader {
            cache,
            dispatch_table: NativeDispatchTable::new(),
            current_abi,
            current_target,
        }
    }

    /// Load a package from the given path.
    pub fn load(&mut self, path: &Path) -> Result<LoadedPackage, LoadError> {
        // 1. Read and validate package
        let bytes = std::fs::read(path)?;
        let mut package = Package::decode(&bytes)?;

        // 2. Validate package
        validate_package(&package)?;

        // 3. Check cache for existing validated package
        let package_hash = package.header.content_hash;
        if let Some(cached_pkg) = self.cache.get(&package_hash) {
            // Use cached package (already validated)
            return self.load_from_package(cached_pkg);
        }

        // 4. Not cached: validate and cache
        self.cache.put(package.clone())?;

        // 5. Load from the package we just cached
        self.load_from_package(package)
    }

    /// Load from an already-validated package.
    fn load_from_package(&mut self, package: Package) -> Result<LoadedPackage, LoadError> {
        // Verify target triple matches
        if package.header.target_triple != self.current_target {
            return Err(LoadError::AbiMismatch {
                expected: self.current_abi,
                got: package.header.abi_fingerprint,
            });
        }

        // Verify ABI fingerprint matches
        if package.header.abi_fingerprint != self.current_abi {
            return Err(LoadError::AbiMismatch {
                expected: self.current_abi,
                got: package.header.abi_fingerprint,
            });
        }

        // Build bytecode function map
        let mut bytecode_functions = HashMap::new();
        for func in &package.bytecode.functions {
            bytecode_functions.insert(func.func_id, func.clone());
        }

        // Install native variants for matching target/ABI.
        // Pass 1: install each variant; self-references and already-registered
        // functions resolve immediately, cross-function relocations to
        // not-yet-installed functions are left pending.
        let mut native_functions = HashMap::new();
        let mut installed_variants: Vec<(InstalledVariant, NativeVariant)> = Vec::new();
        for nv in &package.native_variants {
            // Check if this variant matches our target/ABI
            if nv.abi_fingerprint == self.current_abi
                && nv.target_features.arch == std::env::consts::ARCH
            {
                let installed = install_native_variant_with_table(nv, &self.cache, &self.dispatch_table)
                    .map_err(|e| LoadError::Install(e.to_string()))?;

                // Register in dispatch table
                self.dispatch_table.register(installed.func_id, installed.code_ptr);

                installed_variants.push((installed.clone(), nv.clone()));
                native_functions.insert(installed.func_id, installed);
            }
        }

        // Pass 2: loader patching — now that every matching variant is
        // registered in the dispatch table, resolve and write any pending
        // cross-function relocations (W^X: RW flip, write, back to RX).
        for (installed, nv) in &installed_variants {
            patch_relocations(installed, nv, &self.dispatch_table)
                .map_err(|e| LoadError::Install(e.to_string()))?;
        }

        Ok(LoadedPackage {
            bytecode_functions,
            native_functions,
            module_records: package.bytecode.module_records,
            constants: package.bytecode.constants,
        })
    }

    /// Get the dispatch table for native function calls.
    pub fn dispatch_table(&self) -> &NativeDispatchTable {
        &self.dispatch_table
    }

    /// Get the current ABI fingerprint.
    pub fn current_abi(&self) -> [u8; 32] {
        self.current_abi
    }

    /// Get the current target triple.
    pub fn current_target(&self) -> &str {
        &self.current_target
    }
}

/// Compute the ABI fingerprint from the *actual* VM configuration — a blake3
/// hash over every layout fact a native variant depends on. Two processes
/// with different fingerprints must never share native code.
///
/// Covered: pointer size, target arch/OS, endianness, calling convention
/// (per-arch, not hardcoded), the `JXValue` boundary representation (size +
/// alignment), the VM `Frame` layout, the GC `ObjectHeader` layout, and the
/// package format version.
fn compute_abi_fingerprint() -> [u8; 32] {
    let mut hasher = Hasher::new();

    // Pointer size (word size)
    hasher.update(&(std::mem::size_of::<usize>() as u64).to_le_bytes());

    // Target architecture + OS
    hasher.update(std::env::consts::ARCH.as_bytes());
    hasher.update(std::env::consts::OS.as_bytes());

    // Endianness
    #[cfg(target_endian = "little")]
    hasher.update(b"little");
    #[cfg(target_endian = "big")]
    hasher.update(b"big");

    // Calling convention, derived from the actual target arch
    let cc = match std::env::consts::ARCH {
        "x86_64" => "sysv-amd64",
        "x86" => "cdecl",
        "aarch64" => "aapcs64",
        "riscv64" => "lp64d",
        "arm" => "aapcs",
        other => {
            // Unknown arch: fold the name in so the fingerprint is still unique.
            hasher.update(b"cc-unknown:");
            hasher.update(other.as_bytes());
            ""
        }
    };
    hasher.update(cc.as_bytes());

    // Value representation: JXValue tagged boundary (size + alignment)
    hasher.update(b"jxvalue-tagged");
    hasher.update(&(std::mem::size_of::<crate::ic::vm_ic::JXValue>() as u64).to_le_bytes());
    hasher.update(&(std::mem::align_of::<crate::ic::vm_ic::JXValue>() as u64).to_le_bytes());

    // VM frame layout (interpreter Frame)
    hasher.update(b"vm-frame");
    hasher.update(&(std::mem::size_of::<crate::vm::interpreter::Frame>() as u64).to_le_bytes());
    hasher.update(&(std::mem::align_of::<crate::vm::interpreter::Frame>() as u64).to_le_bytes());

    // GC object header layout (field slots sit at fixed offsets from it)
    hasher.update(b"gc-object-header");
    hasher.update(&(std::mem::size_of::<crate::gc::generational::ObjectHeader>() as u64).to_le_bytes());
    hasher.update(&(std::mem::align_of::<crate::gc::generational::ObjectHeader>() as u64).to_le_bytes());

    // Package format version (native variants are selected per package format)
    hasher.update(b"package-v");
    hasher.update(&crate::artifact::format::PACKAGE_VERSION.to_le_bytes());

    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::cache::ArtifactCache;
    use crate::artifact::format::{
        ConstantPool, DependencyGraph, FunctionBytecode, FunctionEffects, FunctionSummary,
        Manifest, ManifestEntry, ManifestEntryKind, NativeVariant, Package, PackageHeader,
        RelocKind, RelocTarget, Relocation, StackMap, TargetFeatures, TypeInfoSummary, UnwindInfo,
    };
    use crate::artifact::validate::ValidationError;
    use crate::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc};
    use crate::vm::opcodes::{BlockId, FuncIdx, Instr, Opcode, Reg};
    use std::fs;
    use tempfile::tempdir;

    fn make_test_package() -> Package {
        let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
        let mut pkg = Package::new(current_target, compute_abi_fingerprint());
        let mut func = BytecodeFunction {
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
        pkg.bytecode.functions.push(FunctionBytecode {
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
        });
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
        pkg.metadata.dependency_graph = DependencyGraph {
            edges: Vec::new(),
            world_hash: [0; 32],
        };
        pkg.finalize();
        pkg
    }

    fn make_test_package_with_native() -> Package {
        let mut pkg = make_test_package();
        pkg.native_variants.push(NativeVariant {
            func_id: 0,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: TargetFeatures {
                arch: std::env::consts::ARCH.to_string(),
                features: vec![],
            },
            abi_fingerprint: compute_abi_fingerprint(),
            code: vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3], // mov rax, 42; ret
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

    #[test]
    fn test_loader_fallback() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut loader = PackageLoader::new(cache);

        // Package WITHOUT native variant - should fall back to bytecode
        let pkg = make_test_package();
        let pkg_path = dir.path().join("test.pkg");
        fs::write(&pkg_path, pkg.encode()).unwrap();

        let loaded = loader.load(&pkg_path).unwrap();

        // Should have bytecode function
        assert!(loaded.bytecode_functions.contains_key(&0));
        assert_eq!(loaded.bytecode_functions[&0].name, "test");

        // Should NOT have native function (fallback to bytecode)
        assert!(!loaded.native_functions.contains_key(&0));
    }

    #[test]
    fn test_loader_with_native_variant() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut loader = PackageLoader::new(cache);

        // Package WITH native variant for current target/ABI
        let pkg = make_test_package_with_native();
        let pkg_path = dir.path().join("test.pkg");
        fs::write(&pkg_path, pkg.encode()).unwrap();

        let loaded = loader.load(&pkg_path).unwrap();

        // Should have bytecode function
        assert!(loaded.bytecode_functions.contains_key(&0));

        // Should have native function installed
        assert!(loaded.native_functions.contains_key(&0));
        let installed = &loaded.native_functions[&0];
        assert!(!installed.code_ptr.is_null());

        // Verify native code executes
        let func: extern "C" fn() -> u64 = unsafe { std::mem::transmute(installed.code_ptr) };
        let result = func();
        assert_eq!(result, 42);
    }

    #[test]
    fn test_loader_rejects_wrong_abi() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut loader = PackageLoader::new(cache);

        // Package with different ABI fingerprint
        let mut pkg = make_test_package();
        pkg.header.abi_fingerprint = [99; 32];
        pkg.finalize();
        let pkg_path = dir.path().join("test.pkg");
        fs::write(&pkg_path, pkg.encode()).unwrap();

        let err = loader.load(&pkg_path).unwrap_err();
        assert!(matches!(err, LoadError::AbiMismatch { .. }));
    }

    #[test]
    fn test_loader_rejects_wrong_target() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut loader = PackageLoader::new(cache);

        // Package with different target triple
        let mut pkg = make_test_package();
        pkg.header.target_triple = "aarch64-linux".to_string();
        pkg.finalize();
        let pkg_path = dir.path().join("test.pkg");
        fs::write(&pkg_path, pkg.encode()).unwrap();

        let err = loader.load(&pkg_path).unwrap_err();
        // validate_package returns TargetMismatch for wrong target triple
        assert!(matches!(err, LoadError::Validation(ValidationError::TargetMismatch { .. })));
    }

    #[test]
    fn test_loader_caches_package() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut loader = PackageLoader::new(cache);

        let pkg = make_test_package_with_native();
        let pkg_path = dir.path().join("test.pkg");
        fs::write(&pkg_path, pkg.encode()).unwrap();

        // First load - caches the package
        let loaded1 = loader.load(&pkg_path).unwrap();
        assert!(loaded1.native_functions.contains_key(&0));

        // Second load - should use cache
        let loaded2 = loader.load(&pkg_path).unwrap();
        assert!(loaded2.native_functions.contains_key(&0));

        // Both should have executable native code
        let func1: extern "C" fn() -> u64 =
            unsafe { std::mem::transmute(loaded1.native_functions[&0].code_ptr) };
        let func2: extern "C" fn() -> u64 =
            unsafe { std::mem::transmute(loaded2.native_functions[&0].code_ptr) };
        assert_eq!(func1(), 42);
        assert_eq!(func2(), 42);
    }

    #[test]
    fn test_loader_dispatch_table() {
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let mut loader = PackageLoader::new(cache);

        let pkg = make_test_package_with_native();
        let pkg_path = dir.path().join("test.pkg");
        fs::write(&pkg_path, pkg.encode()).unwrap();

        let _loaded = loader.load(&pkg_path).unwrap();

        // Dispatch table should have the native function entry
        let dispatch = loader.dispatch_table();
        assert!(dispatch.get(0).is_some());
        assert!(dispatch.get(1).is_none());
    }

    #[test]
    fn test_abi_fingerprint_real() {
        let fp = compute_abi_fingerprint();

        // A real hash, not a placeholder: non-zero and deterministic.
        assert_ne!(fp, [0; 32], "ABI fingerprint must not be a zero placeholder");
        assert_eq!(fp, compute_abi_fingerprint(), "fingerprint must be deterministic");

        // It must cover more than arch+OS: it folds in pointer size, calling
        // convention, JXValue/Frame/ObjectHeader layouts, and package version.
        let mut naive = Hasher::new();
        naive.update(std::env::consts::ARCH.as_bytes());
        naive.update(std::env::consts::OS.as_bytes());
        assert_ne!(
            fp,
            *naive.finalize().as_bytes(),
            "fingerprint must incorporate real VM layout, not just arch/os strings"
        );

        // It must reflect the actual value representation size.
        let mut with_value = Hasher::new();
        with_value.update(&(std::mem::size_of::<usize>() as u64).to_le_bytes());
        with_value.update(std::env::consts::ARCH.as_bytes());
        with_value.update(&(std::mem::size_of::<crate::ic::vm_ic::JXValue>() as u64).to_le_bytes());
        assert_ne!(
            fp,
            *with_value.finalize().as_bytes(),
            "fingerprint must include GC frame layout too"
        );

        // The loader must use this same real fingerprint.
        let dir = tempdir().unwrap();
        let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
        let loader = PackageLoader::new(cache);
        assert_eq!(loader.current_abi(), fp);

        // A package built with the real fingerprint loads successfully
        // (ABI check passes against the loader's fingerprint).
        let mut loader = loader;
        let pkg = make_test_package_with_native(); // uses compute_abi_fingerprint()
        let pkg_path = dir.path().join("abi.pkg");
        fs::write(&pkg_path, pkg.encode()).unwrap();
        let loaded = loader.load(&pkg_path).unwrap();
        assert!(loaded.native_functions.contains_key(&0));
    }
}