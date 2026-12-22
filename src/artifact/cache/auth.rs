// Artifact authentication — fail-closed tamper rejection (BASELINE C3, FINAL §11).
//
// An artifact is **untrusted until authenticated and validated**. Two
// independent checks have to pass before cached bytes may be installed:
//
// 1. **Content integrity** — the blake3 hashes recorded in the manifest are
//    re-derived from the bytes actually on disk. A tampered or truncated
//    artifact cannot pass this.
// 2. **Authentication** — the keyed MAC over the manifest is verified with the
//    configured secret. An unsigned manifest, a manifest signed with a key we
//    do not hold, and a manifest whose MAC does not match are all refused.
//
// Nothing here is best-effort: every failure path returns an error, and the
// caller treats any error as "no cache hit, recompile". There is no path that
// installs bytes which failed either check.

use blake3::Hasher;

use crate::artifact::format::{MetalArtifactManifest, Package, Signature, SIGNATURE_ALGORITHM};

/// How the cache authenticates what it hands out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthPolicy {
    /// No signing key configured (development mode). Structural validation
    /// still runs; a manifest that *carries* a signature we cannot verify is
    /// refused rather than trusted, because an unverifiable signature is not
    /// evidence of anything.
    Open,
    /// A signing key is configured. Every package must carry a valid keyed MAC
    /// produced with this key.
    Authenticated {
        /// The signing secret.
        key: [u8; 32],
        /// blake3 of the key: the public identifier a manifest must present.
        key_id: [u8; 32],
    },
}

impl AuthPolicy {
    /// An authenticated policy for `key`.
    pub fn with_key(key: [u8; 32]) -> Self {
        AuthPolicy::Authenticated {
            key,
            key_id: *blake3::hash(&key).as_bytes(),
        }
    }

    /// Whether a signature is mandatory under this policy.
    pub fn requires_signature(&self) -> bool {
        matches!(self, AuthPolicy::Authenticated { .. })
    }

    /// The key this policy verifies with, if any.
    pub fn key(&self) -> Option<[u8; 32]> {
        match self {
            AuthPolicy::Open => None,
            AuthPolicy::Authenticated { key, .. } => Some(*key),
        }
    }
}

/// Why authentication refused an artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    /// The artifact carries no signature and the policy requires one.
    Unsigned,
    /// The artifact was signed with a key this process does not hold.
    UnknownKey {
        expected_key_id: [u8; 32],
        got_key_id: Vec<u8>,
    },
    /// The MAC does not match the manifest contents.
    MacMismatch,
    /// The signature names an algorithm this verifier does not implement.
    UnknownAlgorithm { algorithm: String },
    /// The signature is structurally malformed (wrong lengths, empty fields).
    MalformedSignature { reason: String },
    /// The recorded content hash does not match the bytes.
    ContentHashMismatch { reason: String },
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthError::Unsigned => write!(f, "artifact is unsigned"),
            AuthError::UnknownKey { got_key_id, .. } => {
                write!(f, "artifact signed with an unknown key ({:?})", got_key_id)
            }
            AuthError::MacMismatch => write!(f, "artifact MAC does not match its manifest"),
            AuthError::UnknownAlgorithm { algorithm } => {
                write!(f, "unknown signature algorithm: {algorithm}")
            }
            AuthError::MalformedSignature { reason } => {
                write!(f, "malformed signature: {reason}")
            }
            AuthError::ContentHashMismatch { reason } => {
                write!(f, "content hash mismatch: {reason}")
            }
        }
    }
}

impl std::error::Error for AuthError {}

/// Check one signature's structure and algorithm before using it.
///
/// Fails closed on anything this verifier cannot evaluate: an algorithm it
/// does not implement, a MAC of the wrong length, or an empty key identifier.
fn check_signature_shape(sig: &Signature) -> Result<(), AuthError> {
    if sig.algorithm != SIGNATURE_ALGORITHM {
        return Err(AuthError::UnknownAlgorithm {
            algorithm: sig.algorithm.clone(),
        });
    }
    if sig.signature.len() != 32 {
        return Err(AuthError::MalformedSignature {
            reason: format!("MAC length {} != 32", sig.signature.len()),
        });
    }
    if sig.public_key.len() != 32 {
        return Err(AuthError::MalformedSignature {
            reason: format!("key id length {} != 32", sig.public_key.len()),
        });
    }
    Ok(())
}

/// Re-derive a package's content hash from its own sections.
///
/// Independent of [`crate::artifact::validate::validate_package`] on purpose:
/// authentication must not depend on the validator having run.
pub fn verify_package_content_hash(package: &Package) -> Result<(), AuthError> {
    let bytecode = bincode::serialize(&package.bytecode).map_err(|e| {
        AuthError::ContentHashMismatch {
            reason: format!("bytecode section does not serialize: {e}"),
        }
    })?;
    let metadata = bincode::serialize(&package.metadata).map_err(|e| {
        AuthError::ContentHashMismatch {
            reason: format!("metadata section does not serialize: {e}"),
        }
    })?;
    let computed = *Hasher::new()
        .update(&bytecode)
        .update(&metadata)
        .finalize()
        .as_bytes();
    if computed != package.header.content_hash {
        return Err(AuthError::ContentHashMismatch {
            reason: "package content hash does not match its sections".into(),
        });
    }
    Ok(())
}

/// Authenticate a package under `policy`.
///
/// The content hash is always re-derived. The MAC is verified whenever a key
/// is configured; under [`AuthPolicy::Open`] a *present* signature is still
/// refused, because there is no key to check it against and an unverifiable
/// signature is not authentication.
pub fn authenticate_package(package: &Package, policy: &AuthPolicy) -> Result<(), AuthError> {
    verify_package_content_hash(package)?;
    authenticate_signature(package.manifest.signature.as_ref(), package.signed_message(), policy)
}

/// Authenticate a standalone Metal artifact manifest under `policy`.
pub fn authenticate_artifact_manifest(
    manifest: &MetalArtifactManifest,
    policy: &AuthPolicy,
) -> Result<(), AuthError> {
    authenticate_signature(manifest.signature.as_ref(), manifest.signed_message(), policy)
}

/// The shared authentication core: optional signature + the exact bytes it
/// must cover + the policy that decides whether it is acceptable.
fn authenticate_signature(
    signature: Option<&Signature>,
    message: Vec<u8>,
    policy: &AuthPolicy,
) -> Result<(), AuthError> {
    let sig = match signature {
        None => {
            return match policy {
                AuthPolicy::Open => Ok(()),
                AuthPolicy::Authenticated { .. } => Err(AuthError::Unsigned),
            }
        }
        Some(s) => s,
    };
    check_signature_shape(sig)?;
    let key = match policy {
        AuthPolicy::Open => return Err(AuthError::UnknownKey {
            expected_key_id: [0; 32],
            got_key_id: sig.public_key.clone(),
        }),
        AuthPolicy::Authenticated { key, key_id } => {
            if sig.public_key.as_slice() != key_id.as_slice() {
                return Err(AuthError::UnknownKey {
                    expected_key_id: *key_id,
                    got_key_id: sig.public_key.clone(),
                });
            }
            *key
        }
    };
    if !sig.verify(&key, &message) {
        return Err(AuthError::MacMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::format::{
        DependencyGraph, FunctionBytecode, FunctionEffects, FunctionSummary, Package, StackMap,
        TypeInfoSummary,
    };
    use crate::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Marker, MarkerKind, Pc};
    use crate::vm::opcodes::Instr;

    fn package() -> Package {
        let current_target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);
        let mut pkg = Package::new(current_target, [1; 32]);
        let func = BytecodeFunction {
            name: "main".to_string(),
            param_count: 0,
            register_count: 2,
            constants: vec![Constant::Int(42)],
            blocks: vec![Block {
                instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Ret { val: 0 }],
            }],
            handlers: Vec::new(),
            markers: vec![Marker {
                pc: Pc::new(0, 0),
                kind: MarkerKind::Alloc,
            }],
            src_map: Vec::new(),
        };
        let module = BytecodeModule::new(vec![func], 0);
        pkg.bytecode.functions.push(FunctionBytecode {
            func_id: 0,
            name: "main".to_string(),
            bytecode: module.encode(),
            handler_table: Vec::new(),
            stack_maps: vec![StackMap {
                pc: Pc::new(0, 0),
                live_gc_refs: Vec::new(),
            }],
        });
        pkg.bytecode.constants.entries.push(Constant::Int(42));
        pkg.metadata.summaries.push(FunctionSummary {
            func_id: 0,
            name: "main".to_string(),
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
    fn an_unsigned_package_is_accepted_only_under_the_open_policy() {
        let pkg = package();
        assert!(authenticate_package(&pkg, &AuthPolicy::Open).is_ok());
        assert_eq!(
            authenticate_package(&pkg, &AuthPolicy::with_key([7; 32])),
            Err(AuthError::Unsigned)
        );
    }

    #[test]
    fn a_signed_package_verifies_under_its_own_key() {
        let key = [7u8; 32];
        let mut pkg = package();
        pkg.sign(&key);
        assert!(authenticate_package(&pkg, &AuthPolicy::with_key(key)).is_ok());
    }

    #[test]
    fn an_unknown_key_is_refused() {
        let mut pkg = package();
        pkg.sign(&[7u8; 32]);
        let err = authenticate_package(&pkg, &AuthPolicy::with_key([8u8; 32])).unwrap_err();
        assert!(matches!(err, AuthError::UnknownKey { .. }), "got {err:?}");
    }

    #[test]
    fn a_tampered_manifest_fails_the_mac() {
        let key = [7u8; 32];
        let mut pkg = package();
        pkg.sign(&key);
        // Tamper, then re-finalize so the content hash still matches: only the
        // MAC can catch this.
        pkg.bytecode.constants.entries.push(Constant::Int(1));
        pkg.finalize();
        assert_eq!(
            authenticate_package(&pkg, &AuthPolicy::with_key(key)),
            Err(AuthError::MacMismatch)
        );
    }

    #[test]
    fn a_tampered_content_hash_is_refused_even_under_the_open_policy() {
        let mut pkg = package();
        pkg.header.content_hash = [9; 32];
        assert!(matches!(
            authenticate_package(&pkg, &AuthPolicy::Open),
            Err(AuthError::ContentHashMismatch { .. })
        ));
    }

    #[test]
    fn an_unknown_algorithm_is_refused() {
        let key = [7u8; 32];
        let mut pkg = package();
        pkg.sign(&key);
        if let Some(sig) = &mut pkg.manifest.signature {
            sig.algorithm = "rot13".to_string();
        }
        assert!(matches!(
            authenticate_package(&pkg, &AuthPolicy::with_key(key)),
            Err(AuthError::UnknownAlgorithm { .. })
        ));
    }

    #[test]
    fn a_malformed_mac_is_refused() {
        let key = [7u8; 32];
        let mut pkg = package();
        pkg.sign(&key);
        if let Some(sig) = &mut pkg.manifest.signature {
            sig.signature = vec![1, 2, 3];
        }
        assert!(matches!(
            authenticate_package(&pkg, &AuthPolicy::with_key(key)),
            Err(AuthError::MalformedSignature { .. })
        ));
    }

    #[test]
    fn a_signature_with_no_key_to_check_it_against_is_refused() {
        let mut pkg = package();
        pkg.sign(&[7u8; 32]);
        assert!(matches!(
            authenticate_package(&pkg, &AuthPolicy::Open),
            Err(AuthError::UnknownKey { .. })
        ));
    }
}