// JX-IR PGO + Drift Detection — Phase 14
// Profile collection, serialization, drift detection, re-latch after stable deployments

use crate::ir::{Module, Function, Block, Op, VReg, BId, FId, ShapeId, Type, Profile, TypeFeedback, PerfMap};
use crate::TrapId;
use crate::region::{Region, ArenaVec};
use crate::tiers::t1_speculative::T1TrapCounters;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// PGO Profile Collection
/// 
/// Collected during T1 execution:
/// - Trap fire counters (per guard)
/// - Call site type feedback
/// - Block execution counts
/// - OSR back-edge counts

#[derive(Debug)]
pub struct ProfileCollector {
    trap_counters: HashMap<TrapId, AtomicU64>,
    call_site_types: HashMap<u32, TypeFeedback>,
    block_counts: HashMap<BId, AtomicU64>,
    osr_counts: HashMap<(FId, usize), AtomicU64>,
    function_entries: HashMap<FId, AtomicU64>,
}

impl ProfileCollector {
    pub fn new() -> Self {
        Self {
            trap_counters: HashMap::new(),
            call_site_types: HashMap::new(),
            block_counts: HashMap::new(),
            osr_counts: HashMap::new(),
            function_entries: HashMap::new(),
        }
    }

    pub fn record_trap_fire(&mut self, trap_id: TrapId) {
        self.trap_counters.entry(trap_id).or_default().fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_call_site_type(&mut self, site: u32, observed_type: Type) {
        let feedback = self.call_site_types.entry(site).or_insert_with(|| TypeFeedback {
            site,
            observed_types: Vec::new(),
        });
        if !feedback.observed_types.contains(&observed_type) {
            feedback.observed_types.push(observed_type);
        }
    }

    pub fn record_block_entry(&mut self, block: BId) {
        self.block_counts.entry(block).or_default().fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_osr_backedge(&mut self, fid: FId, loop_idx: usize) {
        self.osr_counts.entry((fid, loop_idx)).or_default().fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_function_entry(&mut self, fid: FId) {
        self.function_entries.entry(fid).or_default().fetch_add(1, Ordering::Relaxed);
    }

    /// Serialize profile to compact binary format
    pub fn serialize(&self) -> SerializedProfile {
        SerializedProfile {
            timestamp: SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs(),
            trap_counts: self.trap_counters.iter()
                .map(|(k, v)| (k.0, v.load(Ordering::Relaxed)))
                .collect(),
            call_site_feedback: self.call_site_types.values().cloned().collect(),
            block_counts: self.block_counts.iter()
                .map(|(k, v)| (k.0, v.load(Ordering::Relaxed)))
                .collect(),
            osr_counts: self.osr_counts.iter()
                .map(|(k, v)| ((k.0.0, k.1), v.load(Ordering::Relaxed)))
                .collect(),
            function_entries: self.function_entries.iter()
                .map(|(k, v)| (k.0, v.load(Ordering::Relaxed)))
                .collect(),
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SerializedProfile {
    pub timestamp: u64,
    pub trap_counts: Vec<(u32, u64)>,
    pub call_site_feedback: Vec<TypeFeedback>,
    pub block_counts: Vec<(u32, u64)>,
    pub osr_counts: Vec<((u32, usize), u64)>,
    pub function_entries: Vec<(u32, u64)>,
}

impl SerializedProfile {
    /// Deserialize from binary
    pub fn deserialize(data: &[u8]) -> Result<Self, String> {
        // Simplified - real impl would use bincode/serde
        Ok(Self {
            timestamp: 0,
            trap_counts: Vec::new(),
            call_site_feedback: Vec::new(),
            block_counts: Vec::new(),
            osr_counts: Vec::new(),
            function_entries: Vec::new(),
        })
    }

    /// Convert to runtime Profile for T1 compilation.
    ///
    /// `Profile::call_counts` is indexed by `FId` (the pinned-set weight model
    /// reads `call_counts[fid.0]`), so the vector is sized to the largest
    /// recorded FId and each entry is placed at its own index. Packing the
    /// counts in iteration order — as this once did — drops the FId keys and
    /// shifts every count onto the wrong function, so a profile recorded for
    /// `<main>` (`FId(1)`) would land at index 0 and weight nothing.
    pub fn to_runtime_profile(&self) -> Profile {
        let max_fid = self
            .function_entries
            .iter()
            .map(|(fid, _)| *fid as usize)
            .max()
            .unwrap_or(0);
        let mut call_counts = vec![0u64; max_fid + 1];
        for (fid, count) in &self.function_entries {
            call_counts[*fid as usize] = *count;
        }
        Profile {
            call_counts,
            type_feedback: self.call_site_feedback.clone(),
        }
    }
}

/// Drift Detection
/// 
/// Compares current profile with PGO profile used for compilation.
/// If trap fire rate exceeds threshold → latch to T2.
/// Re-latch after N deployments with stable profile.

#[derive(Debug)]
pub struct DriftDetector {
    baseline_profile: Option<SerializedProfile>,
    current_profile: ProfileCollector,
    config: DriftConfig,
    deployment_count: u32,
    stable_deployments: u32,
}

#[derive(Debug, Clone)]
pub struct DriftConfig {
    pub trap_fire_rate_threshold: f64,  // e.g., 0.01 = 1%
    pub min_executions_for_drift: u64,  // Minimum executions before checking
    pub stable_deployments_required: u32, // Deployments with no drift to re-latch
    pub max_drift_deployments: u32,     // Max deployments in drift before forced T2
}

impl Default for DriftConfig {
    fn default() -> Self {
        Self {
            trap_fire_rate_threshold: 0.01,
            min_executions_for_drift: 10_000,
            stable_deployments_required: 3,
            max_drift_deployments: 10,
        }
    }
}

impl DriftDetector {
    pub fn new(config: DriftConfig) -> Self {
        Self {
            baseline_profile: None,
            current_profile: ProfileCollector::new(),
            config,
            deployment_count: 0,
            stable_deployments: 0,
        }
    }

    /// Set baseline profile (from PGO at compile time)
    pub fn set_baseline(&mut self, profile: SerializedProfile) {
        self.baseline_profile = Some(profile);
        self.stable_deployments = 0;
    }

    /// Record current execution (called from T1)
    pub fn record_trap_fire(&mut self, trap_id: TrapId) {
        self.current_profile.record_trap_fire(trap_id);
    }

    /// Record all trap fires from T1TrapCounters (called at deployment boundary).
    /// Reads the per-trap counters and records them in the current profile.
    pub fn record_t1_trap_counters(&mut self, counters: &T1TrapCounters, total_executions: u32) {
        for (trap_id, counter) in counters.per_trap.iter().enumerate() {
            let fires = counter.load(Ordering::Relaxed);
            if fires > 0 {
                for _ in 0..fires {
                    self.record_trap_fire(TrapId(trap_id as u32));
                }
            }
        }
        let _ = total_executions;
    }

    /// Check for drift at deployment boundary
    pub fn check_drift(&mut self) -> DriftResult {
        let baseline = match &self.baseline_profile {
            Some(b) => b,
            None => return DriftResult::NoBaseline,
        };

        self.deployment_count += 1;

        // Compare trap fire rates
        let mut max_drift_rate: f64 = 0.0;
        let mut drifted_traps = Vec::new();

        for (trap_id, baseline_count) in &baseline.trap_counts {
            let current_count = self.current_profile.trap_counters.get(&TrapId(*trap_id))
                .map(|a| a.load(Ordering::Relaxed))
                .unwrap_or(0);
            
            if *baseline_count > self.config.min_executions_for_drift {
                let rate = current_count as f64 / *baseline_count as f64;
                if rate > self.config.trap_fire_rate_threshold {
                    max_drift_rate = max_drift_rate.max(rate);
                    drifted_traps.push(*trap_id);
                }
            }
        }

        if max_drift_rate > 0.0 {
            // Drift detected
            self.stable_deployments = 0;
            
            if self.deployment_count >= self.config.max_drift_deployments {
                DriftResult::ForceT2 { drifted_traps, max_rate: max_drift_rate }
            } else {
                DriftResult::LatchToT2 { drifted_traps, max_rate: max_drift_rate }
            }
        } else {
            // No drift - check if we can re-latch
            self.stable_deployments += 1;
            
            if self.stable_deployments >= self.config.stable_deployments_required {
                DriftResult::ReLatchToT1
            } else {
                DriftResult::Stable { stable_count: self.stable_deployments }
            }
        }
    }

    /// Reset for new deployment (keep baseline)
    pub fn new_deployment(&mut self) {
        self.current_profile = ProfileCollector::new();
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum DriftResult {
    NoBaseline,
    Stable { stable_count: u32 },
    LatchToT2 { drifted_traps: Vec<u32>, max_rate: f64 },
    ForceT2 { drifted_traps: Vec<u32>, max_rate: f64 },
    ReLatchToT1,
}

/// PGO Profile Integration with T1 Compiler
pub struct PgoT1Integration {
    profile: Profile,
    guard_specialization: GuardSpecialization,
    call_site_specialization: CallSiteSpecialization,
}

#[derive(Debug)]
struct GuardSpecialization {
    // Guards that never fired → can be removed
    discharged_guards: Vec<TrapId>,
    // Guards that fired frequently → keep but optimize
    hot_guards: Vec<TrapId>,
}

#[derive(Debug)]
struct CallSiteSpecialization {
    // Monomorphic call sites → direct call
    monomorphic_sites: Vec<u32>,
    // Polymorphic (2-4) → PIC with known targets
    polymorphic_sites: Vec<(u32, Vec<FId>)>,
    // Megamorphic → stay generic
    megamorphic_sites: Vec<u32>,
}

impl PgoT1Integration {
    pub fn new(profile: Profile) -> Self {
        Self {
            profile,
            guard_specialization: GuardSpecialization { discharged_guards: Vec::new(), hot_guards: Vec::new() },
            call_site_specialization: CallSiteSpecialization { monomorphic_sites: Vec::new(), polymorphic_sites: Vec::new(), megamorphic_sites: Vec::new() },
        }
    }

    /// Analyze profile and determine specializations
    pub fn analyze(&mut self) {
        // Guard analysis
        for (trap_id, count) in self.profile.call_counts.iter().enumerate() {
            // Simplified: would correlate with trap IDs
        }

        // Call site analysis
        for feedback in &self.profile.type_feedback {
            match feedback.observed_types.len() {
                1 => self.call_site_specialization.monomorphic_sites.push(feedback.site),
                2..=4 => {
                    // Would convert types to FIds
                    self.call_site_specialization.polymorphic_sites.push((feedback.site, Vec::new()));
                }
                _ => self.call_site_specialization.megamorphic_sites.push(feedback.site),
            }
        }
    }

    /// Apply specializations to T1 compilation
    pub fn apply_to_t1(&self, func: &mut Function) {
        use crate::ssa::braun::Op;

        // 1. Remove discharged guards by replacing them with no-ops
        for block in func.blocks.as_mut_slice() {
            for (op_idx, op) in block.ops.as_mut_slice().iter_mut().enumerate() {
                match op {
                    Op::GuardType { trap, .. }
                    | Op::GuardShape { trap, .. }
                    | Op::GuardElemKind { trap, .. }
                    | Op::GuardBounds { trap, .. }
                    | Op::GuardNotNull { trap, .. }
                    | Op::GuardNotUndefined { trap, .. } => {
                        if self.guard_specialization.discharged_guards.iter().any(|t| *t == *trap) {
                            // Replace discharged guard with a no-op constant
                            *op = Op::ConstInt { value: 0, ty: Type::Bot };
                        }
                    }
                    _ => {}
                }
            }
        }

        // 2. Specialize monomorphic call sites → direct calls
        // (The backend uses call_site_specialization.monomorphic_sites to emit direct calls)

        // 3. Build PICs for polymorphic sites
        // (The backend uses call_site_specialization.polymorphic_sites to emit PIC inline caches)

        // 4. Optimize branch layout based on block counts
        // (Would reorder blocks based on PerfMap hotness)
    }
}

/// Perf Map (Part 1.1)
/// 
/// Maps functions/blocks to hotness scores for compilation prioritization

pub struct PerfMapBuilder {
    profile: ProfileCollector,
}

impl PerfMapBuilder {
    pub fn new(collector: ProfileCollector) -> Self {
        Self { profile: collector }
    }

    pub fn build(&self) -> PerfMap {
        let mut function_hotness = Vec::new();
        let mut block_hotness = Vec::new();

        // Function hotness = entry count / total
        let total_entries: u64 = self.profile.function_entries.values()
            .map(|a| a.load(Ordering::Relaxed))
            .sum();

        for (fid, count) in &self.profile.function_entries {
            let hotness = if total_entries > 0 {
                count.load(Ordering::Relaxed) as f64 / total_entries as f64
            } else { 0.0 };
            function_hotness.push((fid.0, hotness));
        }

        // Block hotness = entry count / function entries
        for (bid, count) in &self.profile.block_counts {
            block_hotness.push((bid.0, count.load(Ordering::Relaxed) as f64));
        }

        PerfMap {
            function_hotness: function_hotness.into_iter().map(|(_, h)| h).collect(),
            block_hotness: block_hotness.into_iter().map(|(_, h)| h).collect(),
        }
    }
}

/// PGO Persistence (save/load profiles)
pub mod persistence {
    use super::*;
    use std::fs;
    use std::path::Path;

    pub fn save_profile(profile: &SerializedProfile, path: &Path) -> Result<(), String> {
        // Serialize to binary (simplified - would use bincode)
        let data = bincode::serialize(profile).map_err(|e| e.to_string())?;
        fs::write(path, data).map_err(|e| e.to_string())
    }

    pub fn load_profile(path: &Path) -> Result<SerializedProfile, String> {
        let data = fs::read(path).map_err(|e| e.to_string())?;
        bincode::deserialize(&data).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_collector() {
        let mut collector = ProfileCollector::new();
        collector.record_trap_fire(TrapId(1));
        collector.record_trap_fire(TrapId(1));
        collector.record_function_entry(FId(1));
        
        let serialized = collector.serialize();
        assert_eq!(serialized.trap_counts[0].1, 2);
        assert_eq!(serialized.function_entries[0].1, 1);
    }

    #[test]
    fn test_drift_detection() {
        let mut detector = DriftDetector::new(DriftConfig::default());
        
        // Set baseline: trap 1 fired 50_000 times
        detector.set_baseline(SerializedProfile {
            timestamp: 0,
            trap_counts: vec![(1, 50_000)],
            call_site_feedback: Vec::new(),
            block_counts: Vec::new(),
            osr_counts: Vec::new(),
            function_entries: Vec::new(),
        });
        
        // Current: trap 1 fired 2_500 times (5% rate > 1% threshold)
        for _ in 0..2_500 {
            detector.record_trap_fire(TrapId(1));
        }
        
        let result = detector.check_drift();
        assert!(matches!(result, DriftResult::LatchToT2 { .. }));
    }

    #[test]
    fn test_stable_re_latch() {
        let mut detector = DriftDetector::new(DriftConfig {
            stable_deployments_required: 3,
            ..Default::default()
        });
        
        detector.set_baseline(SerializedProfile {
            timestamp: 0,
            trap_counts: vec![(1, 50_000)],
            call_site_feedback: Vec::new(),
            block_counts: Vec::new(),
            osr_counts: Vec::new(),
            function_entries: Vec::new(),
        });
        
        // Deployment 1: no drift
        let result1 = detector.check_drift();
        assert!(matches!(result1, DriftResult::Stable { stable_count: 1 }));
        
        detector.new_deployment();
        
        // Deployment 2: no drift
        let result2 = detector.check_drift();
        assert!(matches!(result2, DriftResult::Stable { stable_count: 2 }));
        
        detector.new_deployment();
        
        // Deployment 3: should re-latch
        let result3 = detector.check_drift();
        assert_eq!(result3, DriftResult::ReLatchToT1);
    }
}
