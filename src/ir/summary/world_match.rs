//! World policy matching for summaries — BASELINE Phase 9.1 (FINAL.md §11, F6).
//!
//! A cached native variant is reusable only while the *world* it was built
//! against still matches the world it is being loaded into. For a single
//! function summary that means four things, and only those four:
//!
//! | Dependency | Why it is load-bearing |
//! |------------|----------------------|
//! | runtime ABI version | the JXValue boundary, heap header and calling convention the code assumes |
//! | GC / stack-map ABI version | the safepoint record format and derived-pointer rules the collector applies |
//! | FP profile | strict and relaxed artifacts are different programs (C5) |
//! | host summary identity | the runtime helpers the code was specialized against |
//!
//! The rule is **mismatch → reject, never assume**. A summary whose world deps
//! were never recorded is `Unknown`, which is *not* admissible: the caller must
//! decline and fall back to the generic path rather than guess.
//!
//! F6 (the finding this corrects): a transitive world match must not discard
//! unrelated functions and must not encode process-local identities. So:
//!
//! * matching is **per summary** and is decided only over that summary's own
//!   declared dependencies. An unrelated function's world — or its absence —
//!   never enters another function's verdict ([`match_package_world`] returns
//!   one verdict per function and drops nothing).
//! * identity is **content**: host summaries are matched by symbol name plus
//!   the blake3 of their canonical summary, never by a pointer, a table index
//!   or a process-local id. Two processes that agree on content agree on the
//!   verdict.
//! * the loading world may expose *more* host summaries than a summary used.
//!   Extra symbols are not a mismatch; a *missing* or *changed* one is.

use super::canonical::CanonicalWriter;
use crate::ir::facts::grammar::FuncId;
use std::collections::BTreeMap;

/// Runtime ABI version this build emits code for: the JXValue boundary
/// representation, the heap object header, the calling convention and the
/// frame layout native code assumes.
pub const RUNTIME_ABI_VERSION: u32 = 1;

/// GC / stack-map ABI version: the safepoint record format and the derived
/// pointer rules the collector applies to native frames.
pub const GC_STACKMAP_ABI_VERSION: u32 = 1;

/// Floating-point profile a summary was compiled under.
///
/// Strict is the default and the only profile that may be assumed silently:
/// no implicit reassociation, no unsafe integer narrowing, no FMA contraction.
/// `Relaxed` exists only as an explicit opt-in, and a relaxed summary is never
/// admissible in a strict world (nor the reverse).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum FpProfile {
    /// Strict JS numeric semantics (default).
    #[default]
    Strict,
    /// Explicitly opted-in relaxed profile.
    Relaxed,
}

impl FpProfile {
    /// The profile this process runs under: strict, always.
    pub fn current() -> Self {
        FpProfile::Strict
    }

    pub fn tag(self) -> u8 {
        match self {
            FpProfile::Strict => b'S',
            FpProfile::Relaxed => b'R',
        }
    }
}

/// Inverse of [`FpProfile::tag`]. An unknown tag is strict: the safe side.
pub fn fp_profile_from_tag(t: u8) -> FpProfile {
    match t {
        b'R' => FpProfile::Relaxed,
        _ => FpProfile::Strict,
    }
}

/// One host / intrinsic summary a function's native variant was specialized
/// against (FINAL.md §2.3: registered runtime and host summaries are trusted
/// computing base and are versioned).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostSummaryRef {
    /// The runtime symbol the code calls.
    pub symbol: String,
    /// blake3 of that intrinsic's canonical summary (symbol, arity, effects).
    pub summary_hash: [u8; 32],
}

/// The world dependencies one summary declares.
///
/// A default-constructed value is *unrecorded* (ABI versions 0): such a summary
/// proves nothing about the world and is never admissible.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WorldDeps {
    pub runtime_abi_version: u32,
    pub gc_stackmap_abi_version: u32,
    pub fp_profile: FpProfile,
    /// Sorted by symbol, deduplicated (a set, not a sequence).
    pub host_summaries: Vec<HostSummaryRef>,
}

impl WorldDeps {
    /// The world this build produces code for, with no host summaries.
    pub fn current() -> Self {
        WorldDeps {
            runtime_abi_version: RUNTIME_ABI_VERSION,
            gc_stackmap_abi_version: GC_STACKMAP_ABI_VERSION,
            fp_profile: FpProfile::current(),
            host_summaries: Vec::new(),
        }
    }

    /// Record a dependency on one host summary.
    pub fn with_host(mut self, symbol: &str, summary_hash: [u8; 32]) -> Self {
        self.host_summaries.push(HostSummaryRef {
            symbol: symbol.to_string(),
            summary_hash,
        });
        self.canonicalize();
        self
    }

    /// Canonicalize in place: sort and deduplicate the host list.
    pub fn canonicalize(&mut self) {
        self.host_summaries.sort();
        self.host_summaries.dedup();
    }

    /// Were the world dependencies actually recorded? ABI version 0 is reserved
    /// for "never recorded" — no real world ever has it, because versions start
    /// at 1.
    pub fn is_recorded(&self) -> bool {
        self.runtime_abi_version != 0 && self.gc_stackmap_abi_version != 0
    }

    /// The canonical byte encoding of the declared dependencies.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut w = CanonicalWriter::new();
        w.u32(b"runtime-abi", self.runtime_abi_version);
        w.u32(b"gc-stackmap-abi", self.gc_stackmap_abi_version);
        w.u8(b"fp", self.fp_profile.tag());
        let items: Vec<Vec<u8>> = self
            .host_summaries
            .iter()
            .map(|h| {
                let mut q = CanonicalWriter::new();
                q.str(b"symbol", &h.symbol);
                q.hash(b"hash", &h.summary_hash);
                q.finish()
            })
            .collect();
        w.encoded_list(b"host", &items);
        w.finish()
    }
}

/// The world a package is being loaded into.
///
/// Host summaries are a map from symbol to the hash of the summary this process
/// actually exposes, so a lookup is a content comparison and never an identity
/// comparison.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LoadingWorld {
    pub runtime_abi_version: u32,
    pub gc_stackmap_abi_version: u32,
    pub fp_profile: FpProfile,
    pub host_summaries: BTreeMap<String, [u8; 32]>,
}

impl LoadingWorld {
    /// The world this process loads into.
    pub fn current() -> Self {
        LoadingWorld {
            runtime_abi_version: RUNTIME_ABI_VERSION,
            gc_stackmap_abi_version: GC_STACKMAP_ABI_VERSION,
            fp_profile: FpProfile::current(),
            host_summaries: BTreeMap::new(),
        }
    }

    /// Expose one host summary.
    pub fn with_host(mut self, symbol: &str, summary_hash: [u8; 32]) -> Self {
        self.host_summaries.insert(symbol.to_string(), summary_hash);
        self
    }

    /// The hash of the summary this world exposes for `symbol`, if any.
    pub fn host_summary(&self, symbol: &str) -> Option<[u8; 32]> {
        self.host_summaries.get(symbol).copied()
    }
}

/// Why a summary is not admissible in a world.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldRejectReason {
    RuntimeAbi {
        built_against: u32,
        loading: u32,
    },
    GcStackmapAbi {
        built_against: u32,
        loading: u32,
    },
    FpProfile {
        built_against: FpProfile,
        loading: FpProfile,
    },
    /// The summary calls a host symbol the loading world does not expose.
    MissingHostSummary {
        symbol: String,
    },
    /// The loading world exposes the symbol with a different summary.
    HostSummaryChanged {
        symbol: String,
        built_against: [u8; 32],
        loading: [u8; 32],
    },
}

impl std::fmt::Display for WorldRejectReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorldRejectReason::RuntimeAbi {
                built_against,
                loading,
            } => write!(
                f,
                "runtime ABI version: built against {}, loading {}",
                built_against, loading
            ),
            WorldRejectReason::GcStackmapAbi {
                built_against,
                loading,
            } => write!(
                f,
                "GC/stack-map ABI version: built against {}, loading {}",
                built_against, loading
            ),
            WorldRejectReason::FpProfile {
                built_against,
                loading,
            } => write!(
                f,
                "FP profile: built against {:?}, loading {:?}",
                built_against, loading
            ),
            WorldRejectReason::MissingHostSummary { symbol } => {
                write!(f, "host summary {} is not in the loading world", symbol)
            }
            WorldRejectReason::HostSummaryChanged {
                symbol,
                built_against,
                loading,
            } => write!(
                f,
                "host summary {} changed: built against {}, loading {}",
                symbol,
                hex(built_against),
                hex(loading)
            ),
        }
    }
}

fn hex(h: &[u8; 32]) -> String {
    h.iter().map(|b| format!("{:02x}", b)).collect()
}

/// The verdict for one summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldVerdict {
    /// The summary's world deps match the loading world exactly.
    Admissible,
    /// A declared dependency does not match. Never a guess.
    Reject(WorldRejectReason),
    /// The summary never recorded its world dependencies. Not admissible.
    Unknown,
}

impl WorldVerdict {
    /// Only an explicit match is admissible. `Unknown` is a decline.
    pub fn is_admissible(&self) -> bool {
        matches!(self, WorldVerdict::Admissible)
    }
}

/// Decide whether `deps` (what a summary was built against) is satisfied by
/// `world` (what it is being loaded into).
pub fn match_summary_world(deps: &WorldDeps, world: &LoadingWorld) -> WorldVerdict {
    if !deps.is_recorded() {
        return WorldVerdict::Unknown;
    }
    if deps.runtime_abi_version != world.runtime_abi_version {
        return WorldVerdict::Reject(WorldRejectReason::RuntimeAbi {
            built_against: deps.runtime_abi_version,
            loading: world.runtime_abi_version,
        });
    }
    if deps.gc_stackmap_abi_version != world.gc_stackmap_abi_version {
        return WorldVerdict::Reject(WorldRejectReason::GcStackmapAbi {
            built_against: deps.gc_stackmap_abi_version,
            loading: world.gc_stackmap_abi_version,
        });
    }
    if deps.fp_profile != world.fp_profile {
        return WorldVerdict::Reject(WorldRejectReason::FpProfile {
            built_against: deps.fp_profile,
            loading: world.fp_profile,
        });
    }
    for h in &deps.host_summaries {
        match world.host_summary(&h.symbol) {
            None => {
                return WorldVerdict::Reject(WorldRejectReason::MissingHostSummary {
                    symbol: h.symbol.clone(),
                })
            }
            Some(got) if got != h.summary_hash => {
                return WorldVerdict::Reject(WorldRejectReason::HostSummaryChanged {
                    symbol: h.symbol.clone(),
                    built_against: h.summary_hash,
                    loading: got,
                })
            }
            Some(_) => {}
        }
    }
    WorldVerdict::Admissible
}

/// Per-function verdicts for a whole package (F6).
///
/// Every function in `verdicts_by_func` keeps its own entry: an unrelated
/// function's mismatch never removes another function's verdict, and a
/// function with no summary at all is simply absent from the map rather than
/// silently assumed admissible.
pub fn match_package_world<S>(
    summaries: impl IntoIterator<Item = (FuncId, S)>,
    world: &LoadingWorld,
    deps_of: impl Fn(&S) -> &WorldDeps,
) -> BTreeMap<FuncId, WorldVerdict> {
    summaries
        .into_iter()
        .map(|(f, s)| (f, match_summary_world(deps_of(&s), world)))
        .collect()
}

/// The functions whose summaries are admissible in `world`.
pub fn admissible_functions<S>(
    summaries: impl IntoIterator<Item = (FuncId, S)>,
    world: &LoadingWorld,
    deps_of: impl Fn(&S) -> &WorldDeps,
) -> Vec<FuncId> {
    match_package_world(summaries, world, deps_of)
        .into_iter()
        .filter(|(_, v)| v.is_admissible())
        .map(|(f, _)| f)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deps() -> WorldDeps {
        WorldDeps::current().with_host("jx_typed_array_load", [3u8; 32])
    }

    #[test]
    fn an_exact_match_is_admissible() {
        let world = LoadingWorld::current().with_host("jx_typed_array_load", [3u8; 32]);
        assert_eq!(
            match_summary_world(&deps(), &world),
            WorldVerdict::Admissible
        );
    }

    #[test]
    fn an_unrecorded_summary_is_unknown_and_not_admissible() {
        let world = LoadingWorld::current();
        let v = match_summary_world(&WorldDeps::default(), &world);
        assert_eq!(v, WorldVerdict::Unknown);
        assert!(!v.is_admissible());
    }

    #[test]
    fn a_runtime_abi_bump_is_a_reject() {
        let mut world = LoadingWorld::current().with_host("jx_typed_array_load", [3u8; 32]);
        world.runtime_abi_version += 1;
        assert!(matches!(
            match_summary_world(&deps(), &world),
            WorldVerdict::Reject(WorldRejectReason::RuntimeAbi { .. })
        ));
    }

    #[test]
    fn a_gc_stackmap_abi_bump_is_a_reject() {
        let mut world = LoadingWorld::current().with_host("jx_typed_array_load", [3u8; 32]);
        world.gc_stackmap_abi_version += 1;
        assert!(matches!(
            match_summary_world(&deps(), &world),
            WorldVerdict::Reject(WorldRejectReason::GcStackmapAbi { .. })
        ));
    }

    #[test]
    fn a_relaxed_summary_is_never_admissible_in_a_strict_world() {
        let mut d = deps();
        d.fp_profile = FpProfile::Relaxed;
        let world = LoadingWorld::current().with_host("jx_typed_array_load", [3u8; 32]);
        assert!(matches!(
            match_summary_world(&d, &world),
            WorldVerdict::Reject(WorldRejectReason::FpProfile { .. })
        ));
    }

    #[test]
    fn a_missing_host_summary_is_a_reject_not_a_guess() {
        let world = LoadingWorld::current();
        assert!(matches!(
            match_summary_world(&deps(), &world),
            WorldVerdict::Reject(WorldRejectReason::MissingHostSummary { .. })
        ));
    }

    #[test]
    fn a_changed_host_summary_is_a_reject() {
        let world = LoadingWorld::current().with_host("jx_typed_array_load", [4u8; 32]);
        assert!(matches!(
            match_summary_world(&deps(), &world),
            WorldVerdict::Reject(WorldRejectReason::HostSummaryChanged { .. })
        ));
    }

    #[test]
    fn extra_host_summaries_in_the_loading_world_are_fine() {
        let world = LoadingWorld::current()
            .with_host("jx_typed_array_load", [3u8; 32])
            .with_host("jx_str_eq", [9u8; 32]);
        assert_eq!(
            match_summary_world(&deps(), &world),
            WorldVerdict::Admissible
        );
    }

    #[test]
    fn unrelated_functions_keep_their_own_verdict() {
        // F6: one function's mismatch must not discard another's verdict.
        let good = WorldDeps::current().with_host("a", [1u8; 32]);
        let bad = WorldDeps::current().with_host("b", [2u8; 32]);
        let world = LoadingWorld::current().with_host("a", [1u8; 32]);
        let verdicts = match_package_world(
            vec![(FuncId(1), &good), (FuncId(2), &bad)],
            &world,
            |d| d,
        );
        assert!(verdicts[&FuncId(1)].is_admissible());
        assert!(!verdicts[&FuncId(2)].is_admissible());
        assert_eq!(verdicts.len(), 2);
    }

    #[test]
    fn host_deps_are_a_sorted_set() {
        let mut d = WorldDeps::current()
            .with_host("zz", [1u8; 32])
            .with_host("aa", [2u8; 32])
            .with_host("aa", [2u8; 32]);
        d.canonicalize();
        assert_eq!(d.host_summaries.len(), 2);
        assert_eq!(d.host_summaries[0].symbol, "aa");
    }

    #[test]
    fn fp_profile_tag_round_trips() {
        for p in [FpProfile::Strict, FpProfile::Relaxed] {
            assert_eq!(fp_profile_from_tag(p.tag()), p);
        }
        // An unknown tag falls to the safe side.
        assert_eq!(fp_profile_from_tag(0), FpProfile::Strict);
    }
}