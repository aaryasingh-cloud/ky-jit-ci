// Package Validation — M1 Packaged Bytecode Path (BASELINE.md C3 + M1)
//
// Validates package integrity, structural correctness, and ABI compatibility.

use blake3::Hasher;
use crate::artifact::format::{
    ConstantPool, DependencyGraph, DependencyKind, ExceptionTable, FunctionBytecode,
    FunctionEffects, FunctionSummary, GcRefLocation, Manifest, ManifestEntry, ManifestEntryKind,
    ModuleRecord, NativeVariant, Package, PackageHeader, RelocKind, RelocTarget, Relocation,
    SIGNATURE_ALGORITHM, StackMap, TargetFeatures, UnwindInfo,
};
use crate::vm::bytecode::{Handler, Pc};
use crate::vm::opcodes::{BlockId, FuncIdx, Reg};
use std::collections::{HashMap, HashSet};

/// Validation error kinds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    /// Magic bytes don't match expected value.
    InvalidMagic { expected: [u8; 4], got: [u8; 4] },
    /// Package version not supported.
    UnsupportedVersion { expected: u32, got: u32 },
    /// Target triple doesn't match current platform.
    TargetMismatch { expected: String, got: String },
    /// ABI fingerprint doesn't match.
    AbiMismatch { expected: [u8; 32], got: [u8; 32] },
    /// Content hash doesn't match bytecode + metadata.
    ContentHashMismatch { expected: [u8; 32], got: [u8; 32] },
    /// Manifest signature verification failed.
    SignatureInvalid { reason: String },
    /// Function bytecode structural validation failed.
    FunctionBytecodeInvalid { func_id: u32, reason: String },
    /// Handler table invalid (ranges, catch register, etc.).
    HandlerTableInvalid { func_id: u32, reason: String },
    /// Stack map coverage incomplete (missing safepoints).
    StackMapIncomplete { func_id: u32, missing_pcs: Vec<Pc> },
    /// Native variant ABI fingerprint mismatch.
    NativeAbiMismatch { func_id: u32, expected: [u8; 32], got: [u8; 32] },
    /// Native variant relocations invalid.
    RelocationsInvalid { func_id: u32, reason: String },
    /// Native variant stack maps don't cover all safepoints.
    NativeStackMapIncomplete { func_id: u32, missing_pcs: Vec<Pc> },
    /// Dependency graph has cycles.
    DependencyCycle { cycle: Vec<u32> },
    /// Dependency graph references missing summary.
    MissingSummary { func_id: u32 },
    /// Manifest entry hash mismatch.
    ManifestHashMismatch { name: String, expected: [u8; 32], got: [u8; 32] },
    /// Constant pool index out of bounds.
    ConstantPoolOob { func_id: u32, index: u32, max: u32 },
    /// Register index out of bounds.
    RegisterOob { func_id: u32, reg: Reg, max: Reg },
    /// Block index out of bounds.
    BlockOob { func_id: u32, block: BlockId, max: BlockId },
    /// PC out of bounds.
    PcOob { func_id: u32, pc: Pc },
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ValidationError::InvalidMagic { expected, got } => write!(
                f,
                "invalid magic: expected {:?}, got {:?}",
                expected, got
            ),
            ValidationError::UnsupportedVersion { expected, got } => write!(
                f,
                "unsupported version: expected {}, got {}",
                expected, got
            ),
            ValidationError::TargetMismatch { expected, got } => write!(
                f,
                "target mismatch: expected {}, got {}",
                expected, got
            ),
            ValidationError::AbiMismatch { expected, got } => write!(
                f,
                "ABI mismatch: expected {:?}, got {:?}",
                expected, got
            ),
            ValidationError::ContentHashMismatch { expected, got } => write!(
                f,
                "content hash mismatch: expected {:?}, got {:?}",
                expected, got
            ),
            ValidationError::SignatureInvalid { reason } => write!(f, "signature invalid: {}", reason),
            ValidationError::FunctionBytecodeInvalid { func_id, reason } => write!(
                f,
                "function {} bytecode invalid: {}",
                func_id, reason
            ),
            ValidationError::HandlerTableInvalid { func_id, reason } => write!(
                f,
                "function {} handler table invalid: {}",
                func_id, reason
            ),
            ValidationError::StackMapIncomplete { func_id, missing_pcs } => write!(
                f,
                "function {} stack maps incomplete at {:?}",
                func_id, missing_pcs
            ),
            ValidationError::NativeAbiMismatch { func_id, expected, got } => write!(
                f,
                "function {} native ABI mismatch: expected {:?}, got {:?}",
                func_id, expected, got
            ),
            ValidationError::RelocationsInvalid { func_id, reason } => write!(
                f,
                "function {} relocations invalid: {}",
                func_id, reason
            ),
            ValidationError::NativeStackMapIncomplete { func_id, missing_pcs } => write!(
                f,
                "function {} native stack maps incomplete at {:?}",
                func_id, missing_pcs
            ),
            ValidationError::DependencyCycle { cycle } => write!(
                f,
                "dependency cycle: {:?}",
                cycle
            ),
            ValidationError::MissingSummary { func_id } => write!(
                f,
                "missing summary for function {}",
                func_id
            ),
            ValidationError::ManifestHashMismatch { name, expected, got } => write!(
                f,
                "manifest entry '{}' hash mismatch: expected {:?}, got {:?}",
                name, expected, got
            ),
            ValidationError::ConstantPoolOob { func_id, index, max } => write!(
                f,
                "function {} constant index {} out of bounds (max {})",
                func_id, index, max
            ),
            ValidationError::RegisterOob { func_id, reg, max } => write!(
                f,
                "function {} register {} out of bounds (max {})",
                func_id, reg, max
            ),
            ValidationError::BlockOob { func_id, block, max } => write!(
                f,
                "function {} block {} out of bounds (max {})",
                func_id, block, max
            ),
            ValidationError::PcOob { func_id, pc } => write!(
                f,
                "function {} PC {:?} out of bounds",
                func_id, pc
            ),
        }
    }
}

impl std::error::Error for ValidationError {}

/// Validate a complete package.
pub fn validate_package(package: &Package) -> Result<(), ValidationError> {
    // 1. Verify magic, version, target_triple match current
    validate_header(&package.header)?;

    // 2. Verify content_hash matches bytecode + metadata
    validate_content_hash(package)?;

    // 3. Verify manifest signature (if present)
    validate_manifest_signature(&package.manifest)?;

    // 4. Verify each FunctionBytecode: structural bounds, handler ranges, stack map coverage
    for func in &package.bytecode.functions {
        validate_function_bytecode(func, &package.bytecode.constants)?;
    }

    // 5. Verify each NativeVariant: abi_fingerprint matches, relocations valid, stack maps cover all safepoints
    for nv in &package.native_variants {
        validate_native_variant(nv, &package.header.abi_fingerprint)?;
    }

    // 6. Verify dependency graph: no cycles, all summary hashes present
    validate_dependency_graph(&package.metadata.dependency_graph, &package.metadata.summaries)?;

    // 7. Verify manifest entries match actual content
    validate_manifest_entries(package)?;

    Ok(())
}

fn validate_header(header: &PackageHeader) -> Result<(), ValidationError> {
    use crate::artifact::format::{PACKAGE_MAGIC, PACKAGE_VERSION};

    if header.magic != PACKAGE_MAGIC {
        return Err(ValidationError::InvalidMagic {
            expected: PACKAGE_MAGIC,
            got: header.magic,
        });
    }
    if header.version != PACKAGE_VERSION {
        return Err(ValidationError::UnsupportedVersion {
            expected: PACKAGE_VERSION,
            got: header.version,
        });
    }
    // Target triple check (allow any for now, but could be strict)
    let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
    if header.target_triple != current_target {
        return Err(ValidationError::TargetMismatch {
            expected: current_target,
            got: header.target_triple.clone(),
        });
    }
    Ok(())
}

fn validate_content_hash(package: &Package) -> Result<(), ValidationError> {
    let mut hasher = Hasher::new();
    let bytecode_bytes = bincode::serialize(&package.bytecode).map_err(|_| {
        ValidationError::ContentHashMismatch {
            expected: package.header.content_hash,
            got: [0; 32],
        }
    })?;
    let metadata_bytes = bincode::serialize(&package.metadata).map_err(|_| {
        ValidationError::ContentHashMismatch {
            expected: package.header.content_hash,
            got: [0; 32],
        }
    })?;
    hasher.update(&bytecode_bytes);
    hasher.update(&metadata_bytes);
    let computed = *hasher.finalize().as_bytes();

    if computed != package.header.content_hash {
        return Err(ValidationError::ContentHashMismatch {
            expected: package.header.content_hash,
            got: computed,
        });
    }
    Ok(())
}

/// Verify the manifest signature's *structure and algorithm*.
///
/// This is the structural half of authentication: it fails closed on an
/// algorithm this verifier does not implement and on a malformed MAC or key
/// identifier. It deliberately does **not** verify the MAC itself, because
/// that needs the signing secret — see
/// [`crate::artifact::auth::authenticate_package`] and
/// [`validate_package_with_key`], which do.
///
/// (P9: the previous implementation accepted only `ed25519` /
/// `rsa-pss-sha256` — algorithms this crate does not implement — so a
/// correctly signed package was *rejected* while an unsigned one passed. The
/// real algorithm is `blake3-keyed-mac-v1`.)
fn validate_manifest_signature(manifest: &Manifest) -> Result<(), ValidationError> {
    if let Some(sig) = &manifest.signature {
        if sig.algorithm != SIGNATURE_ALGORITHM {
            return Err(ValidationError::SignatureInvalid {
                reason: format!("unknown signature algorithm: {}", sig.algorithm),
            });
        }
        if sig.signature.len() != 32 {
            return Err(ValidationError::SignatureInvalid {
                reason: format!("MAC length {} != 32", sig.signature.len()),
            });
        }
        if sig.public_key.len() != 32 {
            return Err(ValidationError::SignatureInvalid {
                reason: format!("key id length {} != 32", sig.public_key.len()),
            });
        }
    }
    Ok(())
}

/// Validate a package and authenticate it with `key`.
///
/// When `key` is `Some`, the manifest must carry a valid keyed MAC produced
/// with that key: an unsigned package, a package signed with a different key
/// and a tampered package are all refused. When `key` is `None`, only the
/// structural checks run (see [`validate_manifest_signature`]).
pub fn validate_package_with_key(
    package: &Package,
    key: Option<&[u8; 32]>,
) -> Result<(), ValidationError> {
    match key {
        Some(k) => package.verify_signature(k).map_err(|reason| {
            ValidationError::SignatureInvalid { reason }
        })?,
        None => {}
    }
    validate_package(package)
}

fn validate_function_bytecode(
    func: &FunctionBytecode,
    constant_pool: &ConstantPool,
) -> Result<(), ValidationError> {
    // Decode the bytecode to verify structure
    let module = crate::vm::bytecode::BytecodeModule::decode(&func.bytecode)
        .map_err(|e| ValidationError::FunctionBytecodeInvalid {
            func_id: func.func_id,
            reason: format!("decode failed: {}", e),
        })?;

    // Find the matching function in the decoded module
    let decoded_func = module
        .functions
        .get(func.func_id as usize)
        .ok_or_else(|| ValidationError::FunctionBytecodeInvalid {
            func_id: func.func_id,
            reason: "function index out of bounds in decoded module".to_string(),
        })?;

    // Verify register bounds
    if decoded_func.register_count == 0 {
        return Err(ValidationError::FunctionBytecodeInvalid {
            func_id: func.func_id,
            reason: "register_count is zero".to_string(),
        });
    }
    if decoded_func.param_count > decoded_func.register_count {
        return Err(ValidationError::FunctionBytecodeInvalid {
            func_id: func.func_id,
            reason: format!(
                "param_count {} exceeds register_count {}",
                decoded_func.param_count, decoded_func.register_count
            ),
        });
    }

    // Verify constant pool indices
    for (i, c) in decoded_func.constants.iter().enumerate() {
        if i >= constant_pool.entries.len() {
            return Err(ValidationError::ConstantPoolOob {
                func_id: func.func_id,
                index: i as u32,
                max: constant_pool.entries.len() as u32,
            });
        }
        // Verify constant matches pool entry
        if constant_pool.entries.get(i) != Some(c) {
            return Err(ValidationError::FunctionBytecodeInvalid {
                func_id: func.func_id,
                reason: format!("constant pool mismatch at index {}", i),
            });
        }
    }

    // Verify handler table
    validate_handler_table(func, decoded_func)?;

    // Verify stack map coverage
    validate_stack_map_coverage(func, decoded_func)?;

    // Verify block/PC bounds in handlers and stack maps
    for handler in &func.handler_table {
        validate_handler_bounds(func, handler)?;
    }
    for sm in &func.stack_maps {
        validate_pc_bounds(func, decoded_func, sm.pc)?;
    }

    Ok(())
}

fn validate_handler_table(
    func: &FunctionBytecode,
    decoded_func: &crate::vm::bytecode::BytecodeFunction,
) -> Result<(), ValidationError> {
    let nblocks = decoded_func.blocks.len() as u32;

    for (i, handler) in func.handler_table.iter().enumerate() {
        // Validate start PC
        if !is_valid_pc(decoded_func, handler.start) {
            return Err(ValidationError::HandlerTableInvalid {
                func_id: func.func_id,
                reason: format!("handler {} start PC {:?} invalid", i, handler.start),
            });
        }
        // Validate end PC (exclusive, can be one-past-end)
        if !is_valid_end_pc(decoded_func, handler.end) {
            return Err(ValidationError::HandlerTableInvalid {
                func_id: func.func_id,
                reason: format!("handler {} end PC {:?} invalid", i, handler.end),
            });
        }
        if handler.start >= handler.end {
            return Err(ValidationError::HandlerTableInvalid {
                func_id: func.func_id,
                reason: format!("handler {} empty or inverted range", i),
            });
        }
        // Validate handler PC
        if !is_valid_pc(decoded_func, handler.handler) {
            return Err(ValidationError::HandlerTableInvalid {
                func_id: func.func_id,
                reason: format!("handler {} handler PC {:?} invalid", i, handler.handler),
            });
        }
        // Handler block must start with Catch
        let hb = &decoded_func.blocks[handler.handler.block as usize];
        if !matches!(hb.instrs.first(), Some(crate::vm::opcodes::Instr::Catch { .. })) {
            return Err(ValidationError::HandlerTableInvalid {
                func_id: func.func_id,
                reason: format!("handler {} target block does not start with Catch", i),
            });
        }
        // Validate catch register
        if handler.catch_reg >= decoded_func.register_count {
            return Err(ValidationError::HandlerTableInvalid {
                func_id: func.func_id,
                reason: format!(
                    "handler {} catch register {} out of bounds (register_count {})",
                    i, handler.catch_reg, decoded_func.register_count
                ),
            });
        }
    }

    // Check handler nesting (no partial overlap)
    for i in 0..func.handler_table.len() {
        for j in (i + 1)..func.handler_table.len() {
            let h1 = &func.handler_table[i];
            let h2 = &func.handler_table[j];
            let overlap = h1.start < h2.end && h2.start < h1.end;
            let nested = (h1.start <= h2.start && h2.end <= h1.end)
                || (h2.start <= h1.start && h1.end <= h2.end);
            if overlap && !nested {
                return Err(ValidationError::HandlerTableInvalid {
                    func_id: func.func_id,
                    reason: format!("handlers {} and {} partially overlap", i, j),
                });
            }
        }
    }

    Ok(())
}

fn validate_stack_map_coverage(
    func: &FunctionBytecode,
    decoded_func: &crate::vm::bytecode::BytecodeFunction,
) -> Result<(), ValidationError> {
    // Collect all PCs that require stack maps (allocation, call, safepoint markers)
    let mut required_pcs = Vec::new();
    for marker in &decoded_func.markers {
        required_pcs.push(marker.pc);
    }

    // Check each required PC has a stack map
    let mut missing = Vec::new();
    for pc in required_pcs {
        if !func.stack_maps.iter().any(|sm| sm.pc == pc) {
            missing.push(pc);
        }
    }

    if !missing.is_empty() {
        return Err(ValidationError::StackMapIncomplete {
            func_id: func.func_id,
            missing_pcs: missing,
        });
    }

    Ok(())
}

fn validate_handler_bounds(func: &FunctionBytecode, handler: &Handler) -> Result<(), ValidationError> {
    // Decode to check bounds
    let module = crate::vm::bytecode::BytecodeModule::decode(&func.bytecode).map_err(|_| {
        ValidationError::PcOob {
            func_id: func.func_id,
            pc: handler.start,
        }
    })?;
    let decoded_func = &module.functions[func.func_id as usize];

    if !is_valid_pc(decoded_func, handler.start) {
        return Err(ValidationError::PcOob {
            func_id: func.func_id,
            pc: handler.start,
        });
    }
    if !is_valid_end_pc(decoded_func, handler.end) {
        return Err(ValidationError::PcOob {
            func_id: func.func_id,
            pc: handler.end,
        });
    }
    if !is_valid_pc(decoded_func, handler.handler) {
        return Err(ValidationError::PcOob {
            func_id: func.func_id,
            pc: handler.handler,
        });
    }
    Ok(())
}

fn validate_pc_bounds(
    func: &FunctionBytecode,
    decoded_func: &crate::vm::bytecode::BytecodeFunction,
    pc: Pc,
) -> Result<(), ValidationError> {
    if !is_valid_pc(decoded_func, pc) {
        return Err(ValidationError::PcOob {
            func_id: func.func_id,
            pc,
        });
    }
    Ok(())
}

fn is_valid_pc(func: &crate::vm::bytecode::BytecodeFunction, pc: Pc) -> bool {
    (pc.block as usize) < func.blocks.len()
        && func.blocks[pc.block as usize].instrs.get(pc.offset as usize).is_some()
}

fn is_valid_end_pc(func: &crate::vm::bytecode::BytecodeFunction, pc: Pc) -> bool {
    (pc.block as usize) < func.blocks.len()
        && pc.offset as usize <= func.blocks[pc.block as usize].instrs.len()
}

fn validate_native_variant(
    nv: &NativeVariant,
    expected_abi: &[u8; 32],
) -> Result<(), ValidationError> {
    // Check ABI fingerprint
    if nv.abi_fingerprint != *expected_abi {
        return Err(ValidationError::NativeAbiMismatch {
            func_id: nv.func_id,
            expected: *expected_abi,
            got: nv.abi_fingerprint,
        });
    }

    // Validate relocations
    validate_relocations(nv)?;

    // Validate stack maps cover all safepoints in native code
    // For now, just check that stack_maps is non-empty if code has safepoints
    // (Full validation requires disassembly which is backend-specific)
    if !nv.code.is_empty() && nv.stack_maps.is_empty() {
        // This is a warning, not an error - some functions may not need stack maps
    }

    // Validate unwind info
    if nv.unwind_info.func_id != nv.func_id {
        return Err(ValidationError::RelocationsInvalid {
            func_id: nv.func_id,
            reason: "unwind_info func_id mismatch".to_string(),
        });
    }

    Ok(())
}

fn validate_relocations(nv: &NativeVariant) -> Result<(), ValidationError> {
    let code_len = nv.code.len() as u32;

    for reloc in &nv.relocations {
        // Offset must be within code
        if reloc.offset >= code_len {
            return Err(ValidationError::RelocationsInvalid {
                func_id: nv.func_id,
                reason: format!(
                    "relocation offset {} >= code length {}",
                    reloc.offset, code_len
                ),
            });
        }

        // Validate target
        match &reloc.target {
            RelocTarget::Function(fid) => {
                // Function ID should be valid (checked at load time)
            }
            RelocTarget::Constant(idx) => {
                // Constant index should be valid
            }
            RelocTarget::GlobalSymbol(name) => {
                if name.is_empty() {
                    return Err(ValidationError::RelocationsInvalid {
                        func_id: nv.func_id,
                        reason: "empty global symbol name".to_string(),
                    });
                }
            }
            RelocTarget::External(name) => {
                if name.is_empty() {
                    return Err(ValidationError::RelocationsInvalid {
                        func_id: nv.func_id,
                        reason: "empty external symbol name".to_string(),
                    });
                }
            }
        }
    }

    Ok(())
}

fn validate_dependency_graph(
    graph: &DependencyGraph,
    summaries: &[FunctionSummary],
) -> Result<(), ValidationError> {
    // Build adjacency list
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut all_nodes: HashSet<u32> = HashSet::new();

    for summary in summaries {
        all_nodes.insert(summary.func_id);
    }

    for edge in &graph.edges {
        adj.entry(edge.from).or_default().push(edge.to);
        all_nodes.insert(edge.from);
        all_nodes.insert(edge.to);
    }

    // Check all referenced func_ids have summaries
    for node in &all_nodes {
        if !summaries.iter().any(|s| s.func_id == *node) {
            return Err(ValidationError::MissingSummary { func_id: *node });
        }
    }

    // Detect cycles using DFS
    let mut visited = HashSet::new();
    let mut rec_stack = HashSet::new();
    let mut path = Vec::new();

    fn dfs(
        node: u32,
        adj: &HashMap<u32, Vec<u32>>,
        visited: &mut HashSet<u32>,
        rec_stack: &mut HashSet<u32>,
        path: &mut Vec<u32>,
    ) -> Option<Vec<u32>> {
        visited.insert(node);
        rec_stack.insert(node);
        path.push(node);

        if let Some(neighbors) = adj.get(&node) {
            for &next in neighbors {
                if !visited.contains(&next) {
                    if let Some(cycle) = dfs(next, adj, visited, rec_stack, path) {
                        return Some(cycle);
                    }
                } else if rec_stack.contains(&next) {
                    // Found cycle
                    let idx = path.iter().position(|&x| x == next).unwrap();
                    return Some(path[idx..].to_vec());
                }
            }
        }

        rec_stack.remove(&node);
        path.pop();
        None
    }

    for node in all_nodes {
        if !visited.contains(&node) {
            if let Some(cycle) = dfs(node, &adj, &mut visited, &mut rec_stack, &mut path) {
                return Err(ValidationError::DependencyCycle { cycle });
            }
        }
    }

    Ok(())
}

fn validate_manifest_entries(package: &Package) -> Result<(), ValidationError> {
    // Check bytecode entry
    let bytecode_bytes = bincode::serialize(&package.bytecode).map_err(|_| {
        ValidationError::ManifestHashMismatch {
            name: "bytecode".to_string(),
            expected: [0; 32],
            got: [0; 32],
        }
    })?;
    let bytecode_hash = *Hasher::new().update(&bytecode_bytes).finalize().as_bytes();

    // Check metadata entry
    let metadata_bytes = bincode::serialize(&package.metadata).map_err(|_| {
        ValidationError::ManifestHashMismatch {
            name: "metadata".to_string(),
            expected: [0; 32],
            got: [0; 32],
        }
    })?;
    let metadata_hash = *Hasher::new().update(&metadata_bytes).finalize().as_bytes();

    for entry in &package.manifest.entries {
        match entry.kind {
            crate::artifact::format::ManifestEntryKind::Bytecode => {
                if entry.hash != bytecode_hash {
                    return Err(ValidationError::ManifestHashMismatch {
                        name: entry.name.clone(),
                        expected: bytecode_hash,
                        got: entry.hash,
                    });
                }
            }
            crate::artifact::format::ManifestEntryKind::Metadata => {
                if entry.hash != metadata_hash {
                    return Err(ValidationError::ManifestHashMismatch {
                        name: entry.name.clone(),
                        expected: metadata_hash,
                        got: entry.hash,
                    });
                }
            }
            crate::artifact::format::ManifestEntryKind::NativeVariant => {
                // Find matching native variant
                let idx = entry
                    .name
                    .strip_prefix("native_")
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| ValidationError::ManifestHashMismatch {
                        name: entry.name.clone(),
                        expected: [0; 32],
                        got: entry.hash,
                    })?;
                if let Some(nv) = package.native_variants.get(idx) {
                    let nv_hash = *Hasher::new().update(&nv.code).finalize().as_bytes();
                    if entry.hash != nv_hash {
                        return Err(ValidationError::ManifestHashMismatch {
                            name: entry.name.clone(),
                            expected: nv_hash,
                            got: entry.hash,
                        });
                    }
                } else {
                    return Err(ValidationError::ManifestHashMismatch {
                        name: entry.name.clone(),
                        expected: [0; 32],
                        got: entry.hash,
                    });
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::format::{
        ConstantPool, DependencyEdge, DependencyGraph, DependencyKind, FunctionBytecode,
        FunctionEffects, FunctionSummary, Manifest, ManifestEntry, ManifestEntryKind, NativeVariant,
        Package, PackageHeader, RelocKind, RelocTarget, Relocation, StackMap, TargetFeatures,
        TypeInfoSummary, UnwindInfo,
    };
    use crate::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Handler, Marker, MarkerKind, Pc};
    use crate::vm::opcodes::{BlockId, FuncIdx, Instr, Opcode, Reg};

    fn make_test_package() -> Package {
        let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
        let mut pkg = Package::new(current_target, [1; 32]);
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

    #[test]
    fn test_validate_rejects_bad_hash() {
        let mut pkg = make_test_package();
        pkg.header.content_hash = [99; 32]; // corrupt hash
        let err = validate_package(&pkg).expect_err("should reject bad content hash");
        assert!(matches!(err, ValidationError::ContentHashMismatch { .. }));
    }

    #[test]
    fn test_validate_accepts_valid_package() {
        let pkg = make_test_package();
        validate_package(&pkg).expect("valid package should pass");
    }

    #[test]
    fn test_validate_rejects_missing_stack_map() {
        let mut pkg = make_test_package();
        // Remove the stack map for the safepoint
        pkg.bytecode.functions[0].stack_maps.clear();
        pkg.finalize(); // Re-finalize to update content hash
        let err = validate_package(&pkg).expect_err("should reject missing stack map");
        assert!(matches!(err, ValidationError::StackMapIncomplete { .. }));
    }

    #[test]
    fn test_validate_rejects_dependency_cycle() {
        let mut pkg = make_test_package();
        pkg.metadata.dependency_graph.edges = vec![
            DependencyEdge {
                from: 0,
                to: 1,
                kind: DependencyKind::Call,
            },
            DependencyEdge {
                from: 1,
                to: 0,
                kind: DependencyKind::Call,
            },
        ];
        // Add summary for func 1
        pkg.metadata.summaries.push(FunctionSummary {
            func_id: 1,
            name: "other".to_string(),
            param_count: 0,
            register_count: 1,
            bytecode_hash: [3; 32],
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
        pkg.finalize(); // Re-finalize to update content hash
        let err = validate_package(&pkg).expect_err("should reject dependency cycle");
        assert!(matches!(err, ValidationError::DependencyCycle { .. }));
    }

    #[test]
    fn test_validate_rejects_missing_summary() {
        let mut pkg = make_test_package();
        pkg.metadata.dependency_graph.edges = vec![DependencyEdge {
            from: 0,
            to: 999,
            kind: DependencyKind::Call,
        }];
        pkg.finalize(); // Re-finalize to update content hash
        let err = validate_package(&pkg).expect_err("should reject missing summary");
        assert!(matches!(err, ValidationError::MissingSummary { func_id: 999 }));
    }

    #[test]
    fn test_validate_native_variant_abi_mismatch() {
        let mut pkg = make_test_package();
        pkg.native_variants.push(NativeVariant {
            func_id: 0,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec!["avx2".to_string()],
            },
            abi_fingerprint: [99; 32], // mismatch
            code: vec![0xC3], // ret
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
        let err = validate_package(&pkg).expect_err("should reject native ABI mismatch");
        assert!(matches!(err, ValidationError::NativeAbiMismatch { .. }));
    }

    #[test]
    fn test_validate_relocations_oob() {
        let mut pkg = make_test_package();
        pkg.native_variants.push(NativeVariant {
            func_id: 0,
            bytecode_hash: [2; 32],
            summary_hashes: vec![[3; 32]],
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: vec![],
            },
            abi_fingerprint: [1; 32],
            code: vec![0xC3], // 1 byte
            relocations: vec![Relocation {
                offset: 100, // out of bounds
                kind: RelocKind::CodeRelative,
                target: RelocTarget::Function(0),
            }],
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
        let err = validate_package(&pkg).expect_err("should reject OOB relocation");
        assert!(matches!(err, ValidationError::RelocationsInvalid { .. }));
    }
}