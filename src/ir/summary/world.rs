//! World policy matching — F6 correction: a cached summary/native variant is
//! reusable only if the *world* it was built against still matches the policy
//! the current package declares. World identity is a content hash
//! (`world_hash`), never a process-local pointer; mutations are classified
//! into a small closed set so matching is decidable and serializable (C3).

use serde::{Serialize, Deserialize};
use std::collections::BTreeSet;

/// Closed classification of world mutations a summary may depend on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MutationKind {
    Lexical,
    Code,
    Object,
    Host,
    ReachableWorld,
}

/// Snapshot of the world at summary-build time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldState {
    pub version: u64,
    pub world_hash: [u8; 32],
    pub mutations: BTreeSet<MutationKind>,
}

/// What the current package allows a cached variant to have assumed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldPolicy {
    pub allowed_mutations: Vec<MutationKind>,
    pub version: u64,
}

/// Result of matching a built-against world against the current policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldMatch {
    Match,
    Mismatch { reason: String },
    Unknown,
}

/// Decide whether `state` (the world a summary was built against) satisfies
/// `policy` (what the current package allows). A zero `world_hash` means the
/// state was never recorded — `Unknown`, never a silent match.
pub fn match_world(policy: &WorldPolicy, state: &WorldState) -> WorldMatch {
    if state.world_hash == [0u8; 32] {
        return WorldMatch::Unknown;
    }
    if state.version != policy.version {
        return WorldMatch::Mismatch {
            reason: format!("version mismatch: {} vs {}", state.version, policy.version)
        };
    }
    for mutation in &state.mutations {
        if !policy.allowed_mutations.contains(mutation) {
            return WorldMatch::Mismatch {
                reason: format!("disallowed mutation: {:?}", mutation)
            };
        }
    }
    WorldMatch::Match
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_world_matching() {
        let policy = WorldPolicy {
            allowed_mutations: vec![MutationKind::Object],
            version: 1,
        };

        // Match
        let state = WorldState {
            version: 1,
            world_hash: [1u8; 32],
            mutations: [MutationKind::Object].into_iter().collect(),
        };
        assert_eq!(match_world(&policy, &state), WorldMatch::Match);

        // Mismatch - disallowed mutation
        let state = WorldState {
            version: 1,
            world_hash: [1u8; 32],
            mutations: [MutationKind::Host].into_iter().collect(),
        };
        assert!(matches!(match_world(&policy, &state), WorldMatch::Mismatch { .. }));

        // Unknown - zero hash
        let state = WorldState {
            version: 1,
            world_hash: [0u8; 32],
            mutations: BTreeSet::new(),
        };
        assert_eq!(match_world(&policy, &state), WorldMatch::Unknown);
    }

    #[test]
    fn test_world_version_mismatch() {
        let policy = WorldPolicy { allowed_mutations: vec![], version: 2 };
        let state = WorldState {
            version: 1,
            world_hash: [7u8; 32],
            mutations: BTreeSet::new(),
        };
        match match_world(&policy, &state) {
            WorldMatch::Mismatch { reason } => assert!(reason.contains("version")),
            other => panic!("expected version mismatch, got {:?}", other),
        }
    }

    #[test]
    fn test_world_state_serializes() {
        let state = WorldState {
            version: 3,
            world_hash: [9u8; 32],
            mutations: [MutationKind::Lexical, MutationKind::Code].into_iter().collect(),
        };
        let bytes = bincode::serialize(&state).expect("serialize world state");
        let back: WorldState = bincode::deserialize(&bytes).expect("deserialize world state");
        assert_eq!(state, back);
    }
}
