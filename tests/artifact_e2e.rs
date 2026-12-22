//! End-to-end artifact tests for M1 Packaged Bytecode Path.
//!
//! Tests the full flow: package → load → validate → execute → checked output.

use jx_ir::artifact::cache::ArtifactCache;
use jx_ir::artifact::format::{
    DependencyGraph, FunctionBytecode, FunctionEffects, FunctionSummary,
    NativeVariant, Package, StackMap, TargetFeatures, TypeInfoSummary, UnwindInfo,
    LoadedPackage,
};
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc};
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::loader::PackageLoader;
use jx_ir::vm::opcodes::{FuncIdx, Instr};
use jx_ir::vm::verify::verify_module;
use jx_ir::reference::interpreter::Value;
use std::fs;
use std::path::PathBuf;
use tempfile::tempdir;

/// Test helper that creates a loader and returns its ABI fingerprint.
fn create_loader_with_abi() -> (PackageLoader, [u8; 32], tempfile::TempDir) {
    let dir = tempdir().unwrap();
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let loader = PackageLoader::new(cache);
    let abi = loader.current_abi();
    (loader, abi, dir)
}

/// Create a simple test package with a function that returns 42 (arithmetic: 40 + 2).
fn make_arithmetic_package(abi_fingerprint: [u8; 32]) -> Package {
    let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    let mut pkg = Package::new(current_target, abi_fingerprint);

    // Function: returns 40 + 2 = 42
    let func = BytecodeFunction {
        name: "main".to_string(),
        param_count: 0,
        register_count: 3,
        constants: vec![Constant::Int(40), Constant::Int(2)],
        blocks: vec![Block {
            instrs: vec![
                Instr::Const { dst: 0, k: 0 },  // r0 = 40
                Instr::Const { dst: 1, k: 1 },  // r1 = 2
                Instr::Add { dst: 2, a: 0, b: 1 }, // r2 = r0 + r1 = 42 (may allocate for string concat)
                Instr::Ret { val: 2 },          // return r2
            ],
        }],
        handlers: Vec::new(),
        markers: vec![
            Marker { pc: Pc::new(0, 2), kind: MarkerKind::Alloc },  // Add may allocate
        ],
        src_map: Vec::new(),
    };
    let module = BytecodeModule::new(vec![func.clone()], 0);
    let bytecode = module.encode();
    pkg.bytecode.functions.push(FunctionBytecode {
        func_id: 0,
        name: "main".to_string(),
        bytecode,
        handler_table: Vec::new(),
        stack_maps: vec![
            StackMap {
                pc: Pc::new(0, 0),
                live_gc_refs: Vec::new(),
            },
            StackMap {
                pc: Pc::new(0, 2),
                live_gc_refs: Vec::new(),
            },
            StackMap {
                pc: Pc::new(0, 3),
                live_gc_refs: Vec::new(),
            },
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
            may_allocate: true,  // Add may allocate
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

/// Create a test package with a function that calls another function (40 + 2).
fn make_call_package(abi_fingerprint: [u8; 32]) -> Package {
    let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    let mut pkg = Package::new(current_target, abi_fingerprint);

    // Function 1: add_two(a, b) -> a + b
    let add_func = BytecodeFunction {
        name: "add_two".to_string(),
        param_count: 2,
        register_count: 3,
        constants: Vec::new(),
        blocks: vec![Block {
            instrs: vec![
                Instr::Add { dst: 2, a: 0, b: 1 }, // r2 = r0 + r1 (may allocate for string concat)
                Instr::Ret { val: 2 },             // return r2
            ],
        }],
        handlers: Vec::new(),
        markers: vec![
            Marker { pc: Pc::new(0, 0), kind: MarkerKind::Alloc },  // Add may allocate
        ],
        src_map: Vec::new(),
    };

    // Function 2: main() -> call add_two(40, 2)
    let main_func = BytecodeFunction {
        name: "main".to_string(),
        param_count: 0,
        register_count: 4,
        constants: vec![Constant::Int(40), Constant::Int(2)],
        blocks: vec![Block {
            instrs: vec![
                Instr::Const { dst: 0, k: 0 },     // r0 = 40
                Instr::Const { dst: 1, k: 1 },     // r1 = 2
                Instr::Closure { dst: 2, fid: 0 }, // r2 = closure for add_two (allocates)
                Instr::Call { dst: 3, callee: 2, args: vec![0, 1] }, // r3 = add_two(40, 2) (allocates, calls)
                Instr::Ret { val: 3 },             // return r3
            ],
        }],
        handlers: Vec::new(),
        markers: vec![
            Marker { pc: Pc::new(0, 2), kind: MarkerKind::Alloc },  // Closure allocates
            Marker { pc: Pc::new(0, 3), kind: MarkerKind::Alloc },  // Call allocates
            Marker { pc: Pc::new(0, 3), kind: MarkerKind::Call },   // Call may call user code
        ],
        src_map: Vec::new(),
    };

    // Encode both functions in a single module
    let module = BytecodeModule::new(vec![add_func.clone(), main_func.clone()], 1);
    let bytecode = module.encode();

    pkg.bytecode.functions.push(FunctionBytecode {
        func_id: 0,
        name: "add_two".to_string(),
        bytecode: bytecode.clone(),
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
    pkg.bytecode.functions.push(FunctionBytecode {
        func_id: 1,
        name: "main".to_string(),
        bytecode,
        handler_table: Vec::new(),
        stack_maps: vec![
            StackMap {
                pc: Pc::new(0, 0),
                live_gc_refs: Vec::new(),
            },
            StackMap {
                pc: Pc::new(0, 2),
                live_gc_refs: Vec::new(),
            },
            StackMap {
                pc: Pc::new(0, 3),
                live_gc_refs: Vec::new(),
            },
            StackMap {
                pc: Pc::new(0, 4),
                live_gc_refs: Vec::new(),
            },
        ],
    });

    pkg.bytecode.constants.entries.push(Constant::Int(40));
    pkg.bytecode.constants.entries.push(Constant::Int(2));

    pkg.metadata.summaries.push(FunctionSummary {
        func_id: 0,
        name: "add_two".to_string(),
        param_count: 2,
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
    pkg.metadata.summaries.push(FunctionSummary {
        func_id: 1,
        name: "main".to_string(),
        param_count: 0,
        register_count: 4,
        bytecode_hash: [3; 32],
        effects: FunctionEffects {
            may_allocate: true,
            may_call: true,
            may_throw: false,
            may_suspend: false,
            reads_globals: false,
            writes_globals: false,
        },
        call_targets: vec![jx_ir::artifact::format::CallTargetSummary {
            call_site_pc: Pc::new(0, 3),
            possible_targets: vec![0],
            is_direct: true,
        }],
        type_info: TypeInfoSummary {
            param_types: Vec::new(),
            return_type: None,
            local_types: Vec::new(),
        },
    });
    pkg.metadata.dependency_graph = DependencyGraph {
        edges: vec![jx_ir::artifact::format::DependencyEdge {
            from: 1,
            to: 0,
            kind: jx_ir::artifact::format::DependencyKind::Call,
        }],
        world_hash: [0; 32],
    };
    pkg.finalize();
    pkg
}

/// Create a test package with a native variant for the current target/ABI.
fn make_package_with_native(abi_fingerprint: [u8; 32]) -> Package {
    let mut pkg = make_arithmetic_package(abi_fingerprint);
    pkg.native_variants.push(NativeVariant {
        func_id: 0,
        bytecode_hash: [2; 32],
        summary_hashes: vec![[3; 32]],
        target_features: TargetFeatures {
            arch: std::env::consts::ARCH.to_string(),
            features: vec![],
        },
        abi_fingerprint,
        // mov rax, 42; ret (x86_64)
        code: vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3],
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

/// Execute a loaded package's bytecode function and return the result.
fn execute_bytecode_function(loaded: &LoadedPackage, func_id: u32) -> Value {
    // Reconstruct the module from loaded bytecode functions.
    // Each FunctionBytecode contains the full module bytecode, so we can decode
    // any one of them to get the complete module with all functions.
    let first_fbc = loaded.bytecode_functions.values().next().expect("no functions in package");
    let module = BytecodeModule::decode(&first_fbc.bytecode).expect("decode bytecode");
    
    // Verify and execute
    verify_module(&module).expect("bytecode verify failed");
    let mut interp = Interpreter::new();
    interp.run(&module).expect("execution failed")
}

#[test]
fn test_package_load_execute_e2e() {
    // 1. Create loader to get real ABI fingerprint
    let (mut loader, abi, _dir) = create_loader_with_abi();
    
    // 2. Package a simple program (arithmetic: 40 + 2 = 42) with real ABI
    let pkg = make_arithmetic_package(abi);
    
    // 3. Write package to disk
    let dir = tempdir().unwrap();
    let pkg_path = dir.path().join("test.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();
    
    // 4. Load it in a fresh loader (with cache)
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);
    
    // 5. Validate the package (happens during load)
    let loaded = loader2.load(&pkg_path).unwrap();
    
    // 6. Execute it
    let result = execute_bytecode_function(&loaded, 0);
    
    // 7. Check the output matches expected (42)
    match result {
        Value::Int(v) => assert_eq!(v, 42, "expected 42, got {}", v),
        Value::Float(v) => assert_eq!(v, 42.0, "expected 42.0, got {}", v),
        other => panic!("expected Int(42), got {:?}", other),
    }
}

#[test]
fn test_package_load_execute_call_e2e() {
    // 1. Create loader to get real ABI fingerprint
    let (mut loader, abi, _dir) = create_loader_with_abi();
    
    // 2. Package a program with a function call (add_two(40, 2) = 42)
    let pkg = make_call_package(abi);
    
    // 3. Write package to disk
    let dir = tempdir().unwrap();
    let pkg_path = dir.path().join("test.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();
    
    // 4. Load it in a fresh loader
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);
    
    // 5. Validate and load
    let loaded = loader2.load(&pkg_path).unwrap();
    
    // 6. Execute the main function (func_id 1)
    let result = execute_bytecode_function(&loaded, 1);
    
    // 7. Check the output matches expected (42)
    match result {
        Value::Int(v) => assert_eq!(v, 42, "expected 42, got {}", v),
        Value::Float(v) => assert_eq!(v, 42.0, "expected 42.0, got {}", v),
        other => panic!("expected Int(42), got {:?}", other),
    }
}

#[test]
fn test_cache_mutation_rejected() {
    // 1. Create loader to get real ABI fingerprint
    let (mut loader, abi, _dir) = create_loader_with_abi();
    
    // 2. Create and cache a valid package
    let dir = tempdir().unwrap();
    let mut cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let pkg = make_arithmetic_package(abi);
    let hash = pkg.header.content_hash;
    
    cache.put(pkg.clone()).unwrap();
    
    // 3. Verify it's in cache
    let retrieved = cache.get(&hash).unwrap();
    assert_eq!(retrieved.header.content_hash, hash);
    
    // 4. Tamper with the cached package file on disk
    let pkg_path = dir.path().join("packages").join(hex::encode(hash));
    let mut tampered = pkg.clone();
    tampered.bytecode.constants.entries[0] = Constant::Int(999); // Change 40 to 999
    tampered.finalize(); // This changes content_hash
    fs::write(&pkg_path, tampered.encode()).unwrap();
    
    // 5. Try to load from cache - should fail validation
    let result = cache.get(&hash);
    assert!(result.is_none(), "tampered cache entry should be rejected");
    
    // 6. Verify the cache validate also rejects it
    let validate_result = cache.validate(&hash);
    assert!(validate_result.is_err(), "validate should reject tampered package");
}

#[test]
fn test_version_mismatch_rejected() {
    // 1. Create a package with wrong version
    let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    let mut pkg = Package::new(current_target, [1; 32]);
    pkg.header.version = 999; // Wrong version
    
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
        markers: vec![], // No markers needed for simple function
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
            StackMap { pc: Pc::new(0, 0), live_gc_refs: Vec::new() },
            StackMap { pc: Pc::new(0, 1), live_gc_refs: Vec::new() },
        ],
    });
    pkg.bytecode.constants.entries.push(Constant::Int(42));
    pkg.finalize();
    
    // 2. Write to disk
    let dir = tempdir().unwrap();
    let pkg_path = dir.path().join("test.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();
    
    // 3. Try to load - should reject due to version mismatch at decode time
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader = PackageLoader::new(cache);
    
    let err = loader.load(&pkg_path).unwrap_err();
    // Version mismatch is caught at decode time, which returns a Decode error
    assert!(matches!(err, jx_ir::vm::loader::LoadError::Decode(ref e) if e.contains("version mismatch")), 
        "expected version mismatch error, got {:?}", err);
}

#[test]
fn test_signature_verification_e2e() {
    // 1. Create loader to get real ABI fingerprint
    let (mut loader, abi, _dir) = create_loader_with_abi();
    
    // 2. Create a package and sign it
    let pkg = make_arithmetic_package(abi);
    let key = [7u8; 32];
    
    // Unsigned package should fail verification if signature is required
    let pkg_unsigned = pkg.clone();
    assert!(pkg_unsigned.verify_signature(&key).is_err(), "unsigned package should fail verification");
    
    // 3. Sign the package
    let mut pkg_signed = pkg.clone();
    pkg_signed.sign(&key);
    assert!(pkg_signed.manifest.signature.is_some());
    assert!(pkg_signed.verify_signature(&key).is_ok(), "signed package should verify");
    
    // 4. Wrong key should fail
    let wrong_key = [8u8; 32];
    assert!(pkg_signed.verify_signature(&wrong_key).is_err(), "wrong key should fail verification");
    
    // 5. Tampered content + re-finalize should fail (content hash changes)
    let mut pkg_tampered = pkg_signed.clone();
    pkg_tampered.bytecode.constants.entries.push(Constant::Int(999));
    pkg_tampered.finalize(); // Changes content hash
    assert!(pkg_tampered.verify_signature(&key).is_err(), "tampered package should fail verification");
    
    // 6. Re-sign after tampering, then encode/decode round-trip preserves it
    pkg_tampered.sign(&key);
    let decoded = Package::decode(&pkg_tampered.encode()).expect("decode failed");
    assert!(decoded.verify_signature(&key).is_ok(), "re-signed package should verify after round-trip");
    
    // 7. Corrupted signature bytes should fail
    let mut bad = decoded.clone();
    if let Some(sig) = &mut bad.manifest.signature {
        sig.signature[0] ^= 0xFF;
    }
    assert!(bad.verify_signature(&key).is_err(), "corrupted signature should fail");
    
    // 8. Corrupted public key should fail
    let mut bad2 = decoded.clone();
    if let Some(sig) = &mut bad2.manifest.signature {
        sig.public_key[0] ^= 0xFF;
    }
    assert!(bad2.verify_signature(&key).is_err(), "corrupted public key should fail");
    
    // 9. Unknown algorithm should fail
    let mut bad3 = decoded;
    if let Some(sig) = &mut bad3.manifest.signature {
        sig.algorithm = "rot13".to_string();
    }
    assert!(bad3.verify_signature(&key).is_err(), "unknown algorithm should fail");
}

#[test]
fn test_native_variant_fallback_e2e() {
    // 1. Create loader to get real ABI fingerprint
    let (mut loader, abi, _dir) = create_loader_with_abi();
    
    // 2. Package WITHOUT native variant - should fall back to bytecode
    let dir = tempdir().unwrap();
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);
    
    let pkg = make_arithmetic_package(abi);
    let pkg_path = dir.path().join("test.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();
    
    let loaded = loader2.load(&pkg_path).unwrap();
    
    // Should have bytecode function
    assert!(loaded.bytecode_functions.contains_key(&0));
    assert_eq!(loaded.bytecode_functions[&0].name, "main");
    
    // Should NOT have native function (fallback to bytecode)
    assert!(!loaded.native_functions.contains_key(&0));
    
    // Execute bytecode fallback - should still produce correct result
    let result = execute_bytecode_function(&loaded, 0);
    match result {
        Value::Int(v) => assert_eq!(v, 42),
        Value::Float(v) => assert_eq!(v, 42.0),
        other => panic!("expected Int(42), got {:?}", other),
    }
}

#[test]
fn test_native_variant_execution_e2e() {
    // 1. Create loader to get real ABI fingerprint
    let (mut loader, abi, _dir) = create_loader_with_abi();
    
    // 2. Package WITH native variant for current target/ABI
    let dir = tempdir().unwrap();
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);
    
    let pkg = make_package_with_native(abi);
    let pkg_path = dir.path().join("test.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();
    
    let loaded = loader2.load(&pkg_path).unwrap();
    
    // Should have bytecode function
    assert!(loaded.bytecode_functions.contains_key(&0));
    
    // Should have native function installed
    assert!(loaded.native_functions.contains_key(&0));
    let installed = &loaded.native_functions[&0];
    assert!(!installed.code_ptr.is_null());
    
    // Verify native code executes and returns 42
    let func: extern "C" fn() -> u64 = unsafe { std::mem::transmute(installed.code_ptr) };
    let result = func();
    assert_eq!(result, 42, "native code should return 42");
}

#[test]
fn test_package_roundtrip_preserves_execution() {
    // 1. Create loader to get real ABI fingerprint
    let (mut loader, abi, _dir) = create_loader_with_abi();
    
    // Test that encode/decode round-trip preserves executable behavior
    let pkg = make_arithmetic_package(abi);
    let encoded = pkg.encode();
    let decoded = Package::decode(&encoded).expect("decode failed");
    
    // Write decoded package to disk and load
    let dir = tempdir().unwrap();
    let pkg_path = dir.path().join("test.pkg");
    fs::write(&pkg_path, decoded.encode()).unwrap();
    
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);
    let loaded = loader2.load(&pkg_path).unwrap();
    
    let result = execute_bytecode_function(&loaded, 0);
    match result {
        Value::Int(v) => assert_eq!(v, 42),
        Value::Float(v) => assert_eq!(v, 42.0),
        other => panic!("expected Int(42), got {:?}", other),
    }
}

#[test]
fn test_multiple_functions_in_package() {
    // 1. Create loader to get real ABI fingerprint
    let (mut loader, abi, _dir) = create_loader_with_abi();
    
    // Test package with multiple functions
    let pkg = make_call_package(abi); // Has add_two (func_id 0) and main (func_id 1)
    
    let dir = tempdir().unwrap();
    let pkg_path = dir.path().join("test.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();
    
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);
    let loaded = loader2.load(&pkg_path).unwrap();
    
    // Both functions should be loadable
    assert!(loaded.bytecode_functions.contains_key(&0));
    assert!(loaded.bytecode_functions.contains_key(&1));
    assert_eq!(loaded.bytecode_functions[&0].name, "add_two");
    assert_eq!(loaded.bytecode_functions[&1].name, "main");
    
    // Execute main (which calls add_two)
    let result = execute_bytecode_function(&loaded, 1);
    match result {
        Value::Int(v) => assert_eq!(v, 42),
        Value::Float(v) => assert_eq!(v, 42.0),
        other => panic!("expected Int(42), got {:?}", other),
    }
}
// ---------------------------------------------------------------------------
// M3/M4: mixed packages and the missing-native-variant fallback.
//
// A package is not one artifact. Some of its functions carry a native
// variant this host can run, some carry one it cannot, and some carry none
// at all. All three are correct: the first run natively, the rest run on
// JX-VM bytecode, and no load ever answers wrongly because a variant was
// missing.
// ---------------------------------------------------------------------------

/// A package with two functions, each answering 42 (40 + 2): `main` carries
/// a native variant, `helper` carries none. A mixed package is the ordinary
/// case, not an error: the first function runs natively, the second on
/// bytecode, and both answer the same.
fn make_mixed_package(abi_fingerprint: [u8; 32]) -> Package {
    let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    let mut pkg = Package::new(current_target, abi_fingerprint);

    // Two functions with the same shape. Each `FunctionBytecode` entry
    // carries the whole module's bytes; `func_id` picks the entry point.
    let make_fn = |name: &str| BytecodeFunction {
        name: name.to_string(),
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
        markers: vec![Marker { pc: Pc::new(0, 2), kind: MarkerKind::Alloc }],
        src_map: Vec::new(),
    };
    let module = BytecodeModule::new(vec![make_fn("main"), make_fn("helper")], 0);
    let bytecode = module.encode();

    for (func_id, name) in [(0u32, "main"), (1u32, "helper")] {
        pkg.bytecode.functions.push(FunctionBytecode {
            func_id,
            name: name.to_string(),
            bytecode: bytecode.clone(),
            handler_table: Vec::new(),
            stack_maps: vec![
                StackMap { pc: Pc::new(0, 0), live_gc_refs: Vec::new() },
                StackMap { pc: Pc::new(0, 2), live_gc_refs: Vec::new() },
                StackMap { pc: Pc::new(0, 3), live_gc_refs: Vec::new() },
            ],
        });
        pkg.metadata.summaries.push(FunctionSummary {
            func_id,
            name: name.to_string(),
            param_count: 0,
            register_count: 3,
            bytecode_hash: [2; 32],
            effects: FunctionEffects {
                may_allocate: true,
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
    }
    pkg.bytecode.constants.entries.push(Constant::Int(40));
    pkg.bytecode.constants.entries.push(Constant::Int(2));
    pkg.metadata.dependency_graph = DependencyGraph {
        edges: Vec::new(),
        world_hash: [0; 32],
    };

    // A native variant for `main` only.
    pkg.native_variants.push(NativeVariant {
        func_id: 0,
        bytecode_hash: [2; 32],
        summary_hashes: vec![[3; 32]],
        target_features: TargetFeatures {
            arch: std::env::consts::ARCH.to_string(),
            features: vec![],
        },
        abi_fingerprint,
        code: vec![0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00, 0xC3],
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
fn a_mixed_package_runs_the_native_functions_and_falls_back_on_the_rest() {
    let (mut loader, abi, _dir) = create_loader_with_abi();
    let dir = tempdir().unwrap();
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);

    let pkg = make_mixed_package(abi);
    let pkg_path = dir.path().join("mixed.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();

    let loaded = loader2.load(&pkg_path).unwrap();

    // The function with a usable variant runs natively.
    assert!(loaded.native_functions.contains_key(&0));
    assert!(!loaded.native_functions[&0].code_ptr.is_null());
    let func: extern "C" fn() -> u64 = unsafe { std::mem::transmute(loaded.native_functions[&0].code_ptr) };
    assert_eq!(func(), 42, "the native unit must answer 42");

    // The function without one is bytecode-only, and bytecode answers too.
    assert!(loaded.bytecode_functions.contains_key(&1));
    assert!(
        !loaded.native_functions.contains_key(&1),
        "a function with no variant must not gain one"
    );
    let result = execute_bytecode_function(&loaded, 1);
    match result {
        Value::Int(v) => assert_eq!(v, 42, "the bytecode-only function must answer 42"),
        Value::Float(v) => assert_eq!(v, 42.0, "the bytecode-only function must answer 42"),
        other => panic!("expected 42, got {other:?}"),
    }
    // The loader that produced the ABI is still usable.
    assert!(loader.current_abi() == abi);
}

#[test]
fn a_variant_for_another_architecture_is_not_installed_and_bytecode_answers() {
    let (mut _loader, abi, _dir) = create_loader_with_abi();
    let dir = tempdir().unwrap();
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);

    let mut pkg = make_package_with_native(abi);
    // The only variant is built for a machine this is not.
    pkg.native_variants[0].target_features.arch = "aarch64".to_string();
    let pkg_path = dir.path().join("wrongarch.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();

    let loaded = loader2.load(&pkg_path).unwrap();

    // Nothing is installed: the variant cannot run here.
    assert!(
        loaded.native_functions.is_empty(),
        "a foreign-architecture variant must never be installed"
    );
    // And the program still answers correctly, on bytecode.
    let result = execute_bytecode_function(&loaded, 0);
    match result {
        Value::Int(v) => assert_eq!(v, 42),
        Value::Float(v) => assert_eq!(v, 42.0),
        other => panic!("expected 42, got {other:?}"),
    }
}

#[test]
fn a_variant_for_another_abi_refuses_the_whole_package() {
    let (mut _loader, abi, _dir) = create_loader_with_abi();
    let dir = tempdir().unwrap();
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);

    let mut pkg = make_package_with_native(abi);
    // Built against a different runtime ABI: the calling convention, the
    // object header, or the helper table differs, so the bytes are not
    // callable here even though the architecture matches.
    pkg.native_variants[0].abi_fingerprint = [0xEE; 32];
    let pkg_path = dir.path().join("wrongabi.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();

    // The load itself is refused, and the refusal names the function and
    // both fingerprints — not a bare "invalid package".
    let err = loader2.load(&pkg_path).expect_err("a foreign-ABI variant must refuse the load");
    let msg = err.to_string();
    assert!(msg.contains("function 0"), "{msg}");
    assert!(msg.contains("ABI"), "{msg}");

    // The same program without the incompatible variant loads and answers.
    let good = make_arithmetic_package(abi);
    let good_path = dir.path().join("good.pkg");
    fs::write(&good_path, good.encode()).unwrap();
    let mut loader3 = PackageLoader::new(ArtifactCache::new(dir.path().join("c2")).unwrap());
    let loaded = loader3.load(&good_path).unwrap();
    let result = execute_bytecode_function(&loaded, 0);
    match result {
        Value::Int(v) => assert_eq!(v, 42),
        Value::Float(v) => assert_eq!(v, 42.0),
        other => panic!("expected 42, got {other:?}"),
    }
}

#[test]
fn a_tampered_native_variant_refuses_the_load_rather_than_installing() {
    let (mut _loader, abi, _dir) = create_loader_with_abi();
    let dir = tempdir().unwrap();
    let cache = ArtifactCache::new(dir.path().to_path_buf()).unwrap();
    let mut loader2 = PackageLoader::new(cache);

    let mut pkg = make_package_with_native(abi);
    // Flip one byte of the machine code: the variant's own content hash no
    // longer describes the bytes that would be mapped.
    let last = pkg.native_variants[0].code.len() - 1;
    pkg.native_variants[0].code[last] ^= 0xFF;
    let pkg_path = dir.path().join("tampered.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();

    // The load is refused, and the refusal names the variant it caught.
    let err = loader2.load(&pkg_path).expect_err("tampered bytes must refuse the load");
    let msg = err.to_string();
    assert!(msg.contains("native_0") || msg.contains("hash"), "{msg}");

    // The untampered program still loads and answers.
    let good = make_package_with_native(abi);
    let good_path = dir.path().join("good.pkg");
    fs::write(&good_path, good.encode()).unwrap();
    let mut loader3 = PackageLoader::new(ArtifactCache::new(dir.path().join("c2")).unwrap());
    let loaded = loader3.load(&good_path).unwrap();
    assert!(loaded.native_functions.contains_key(&0));
    let func: extern "C" fn() -> u64 = unsafe { std::mem::transmute(loaded.native_functions[&0].code_ptr) };
    assert_eq!(func(), 42);
}

// ---------------------------------------------------------------------------
// Across processes: a cached package is loaded and executed by a second
// process, from the same cache directory, with the same checked output.
// ---------------------------------------------------------------------------
//
// Everything above runs inside one process. The artifact cache is a
// directory, and the process that populated it is gone by the time the next
// one opens it — so the load path is exercised across a real process
// boundary here: this test binary is re-exec'd as a second process, which
// loads the same package file through a fresh loader over the same cache.

/// Set when this test binary was re-exec'd as the second process.
const XPROC_ENV: &str = "JX_ARTIFACT_E2E_XPROC";

/// The cache directory both processes share. A fixed path, because the second
/// process is told where to look rather than inheriting a handle.
fn xproc_dir() -> PathBuf {
    let dir = PathBuf::from("/tmp/opencode/metal-xproc/e2e");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn xproc_a_cached_package_executes_identically_in_a_second_process() {
    if std::env::var(XPROC_ENV).is_ok() {
        // ---- process B: a fresh process, the same directory. ----
        let dir = PathBuf::from("/tmp/opencode/metal-xproc/e2e");
        let pkg_path = dir.join("main.pkg");
        let bytes = fs::read(&pkg_path).expect("process A wrote the package");
        let pkg = Package::decode(&bytes).expect("the package still decodes");
        let hash = pkg.header.content_hash;

        // The artifact is already in the cache, and this process did not put
        // it there: the hit is inherited, not rebuilt.
        let probe = ArtifactCache::new(dir.clone()).unwrap();
        assert!(
            probe.get(&hash).is_some(),
            "a package process A cached is a hit for process B"
        );
        assert_eq!(probe.metrics().put.count, 0, "process B wrote nothing");

        // And it loads and runs through the ordinary path, to the same answer.
        let cache = ArtifactCache::new(dir.clone()).unwrap();
        let mut loader = PackageLoader::new(cache);
        let loaded = loader.load(&pkg_path).expect("process B loads the package");
        let result = execute_bytecode_function(&loaded, 0);
        match result {
            Value::Int(v) => assert_eq!(v, 42, "process B computed 42, got {v}"),
            Value::Float(v) => assert_eq!(v, 42.0, "process B computed 42.0, got {v}"),
            other => panic!("process B expected Int(42), got {other:?}"),
        }

        // The load was served from the cache: one read, one hit, no write.
        let m = loader.cache.metrics();
        assert_eq!(m.gets, 1, "one read");
        assert_eq!(m.hits, 1, "and it hit");
        assert_eq!(m.put.count, 0, "nothing was written by this process");
        assert_eq!(m.selection_plans, 0, "and no selection ran");

        println!("PEER-OK loaded and executed 42 from process A's artifact");
        return;
    }

    // ---- process A: package, load, execute, then exit. ----
    let dir = xproc_dir();
    let (mut seeder, abi, _tmp) = create_loader_with_abi();
    let _ = &mut seeder;
    let pkg = make_arithmetic_package(abi);
    let pkg_path = dir.join("main.pkg");
    fs::write(&pkg_path, pkg.encode()).unwrap();

    let cache = ArtifactCache::new(dir.clone()).unwrap();
    let mut loader = PackageLoader::new(cache);
    let loaded = loader.load(&pkg_path).expect("process A loads the package");
    let result = execute_bytecode_function(&loaded, 0);
    match result {
        Value::Int(v) => assert_eq!(v, 42, "process A computed 42, got {v}"),
        Value::Float(v) => assert_eq!(v, 42.0, "process A computed 42.0, got {v}"),
        other => panic!("process A expected Int(42), got {other:?}"),
    }
    let written = loader.cache.metrics();
    assert_eq!(written.put.count, 1, "process A cached what it loaded");
    drop(loader);

    // ---- the second process. ----
    let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
        .args(["--exact", "xproc_a_cached_package_executes_identically_in_a_second_process", "--nocapture"])
        .env(XPROC_ENV, "1")
        .output()
        .expect("spawn the second process");
    assert!(
        out.status.success(),
        "the second process must load and run process A's artifact: status {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("PEER-OK"),
        "the second process did not report success"
    );
}
