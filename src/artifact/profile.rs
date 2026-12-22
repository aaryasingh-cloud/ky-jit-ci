// Profile Collection — M4 First Release Candidate (BASELINE.md M4)
//
// Per BASELINE M4: Per-unit artifact reuse, offline profile-guided selection,
// startup layout, only native variants justified by corpus.
//
// This module collects execution profiles during runtime for offline
// profile-guided optimization decisions.

use crate::artifact::selection::{CorpusProfile, ExecutionProfile, HotPath, ShapeFeedback, ShapeId, TypeFeedback};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Profile collector for runtime execution profiling.
pub struct ProfileCollector {
    profiles: Arc<Mutex<HashMap<u32, ExecutionProfile>>>,
    enabled: bool,
    /// Start times for active function executions
    active_starts: Arc<Mutex<HashMap<u32, Instant>>>,
    /// Current hot path being tracked
    current_path: Arc<Mutex<Option<HotPathBuilder>>>,
}

struct HotPathBuilder {
    func_id: u32,
    blocks: Vec<u32>,
    entry_pc: u32,
    start_time: Instant,
}

impl ProfileCollector {
    /// Create a new profile collector.
    pub fn new() -> Self {
        ProfileCollector {
            profiles: Arc::new(Mutex::new(HashMap::new())),
            enabled: false,
            active_starts: Arc::new(Mutex::new(HashMap::new())),
            current_path: Arc::new(Mutex::new(None)),
        }
    }

    /// Enable or disable profile collection.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Check if collection is enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Start profiling a function execution.
    pub fn start(&self, func_id: u32) {
        if !self.enabled {
            return;
        }
        let mut starts = self.active_starts.lock().unwrap();
        starts.insert(func_id, Instant::now());
    }

    /// Stop profiling a function execution.
    pub fn stop(&self, func_id: u32, time_ns: u64) {
        if !self.enabled {
            return;
        }
        
        let mut profiles = self.profiles.lock().unwrap();
        let profile = profiles.entry(func_id).or_insert_with(|| ExecutionProfile {
            func_id,
            call_count: 0,
            total_time_ns: 0,
            hot_paths: Vec::new(),
            type_feedback: HashMap::new(),
            shape_feedback: HashMap::new(),
            bytecode_size: 0,
            has_native_variant: false,
            native_variant_hash: None,
        });

        profile.call_count += 1;
        profile.total_time_ns += time_ns;

        // Finalize current hot path if exists
        let mut path_builder = self.current_path.lock().unwrap();
        if let Some(builder) = path_builder.take() {
            if builder.func_id == func_id {
                let frequency = builder.start_time.elapsed().as_nanos() as u64;
                let hot_path = HotPath {
                    blocks: builder.blocks,
                    frequency,
                    entry_pc: builder.entry_pc,
                    exit_pc: 0, // Would be set by VM
                };
                profile.hot_paths.push(hot_path);
                
                // Keep only top 10 hot paths
                profile.hot_paths.sort_by_key(|p| std::cmp::Reverse(p.frequency));
                if profile.hot_paths.len() > 10 {
                    profile.hot_paths.truncate(10);
                }
            }
        }
    }

    /// Record a block entry for hot path tracking.
    pub fn record_block_entry(&self, func_id: u32, block_id: u32, pc: u32) {
        if !self.enabled {
            return;
        }
        
        let mut path_builder = self.current_path.lock().unwrap();
        match path_builder.as_mut() {
            Some(builder) if builder.func_id == func_id => {
                builder.blocks.push(block_id);
            }
            _ => {
                *path_builder = Some(HotPathBuilder {
                    func_id,
                    blocks: vec![block_id],
                    entry_pc: pc,
                    start_time: Instant::now(),
                });
            }
        }
    }

    /// Record type feedback for a value slot.
    pub fn record_type(&self, func_id: u32, slot: u32, ty: TypeFeedback) {
        if !self.enabled {
            return;
        }
        let mut profiles = self.profiles.lock().unwrap();
        let profile = profiles.entry(func_id).or_insert_with(|| ExecutionProfile {
            func_id,
            call_count: 0,
            total_time_ns: 0,
            hot_paths: Vec::new(),
            type_feedback: HashMap::new(),
            shape_feedback: HashMap::new(),
            bytecode_size: 0,
            has_native_variant: false,
            native_variant_hash: None,
        });
        profile.type_feedback.insert(slot, ty);
    }

    /// Record shape feedback for a property access.
    pub fn record_shape(&self, func_id: u32, slot: u32, shape: ShapeFeedback) {
        if !self.enabled {
            return;
        }
        let mut profiles = self.profiles.lock().unwrap();
        let profile = profiles.entry(func_id).or_insert_with(|| ExecutionProfile {
            func_id,
            call_count: 0,
            total_time_ns: 0,
            hot_paths: Vec::new(),
            type_feedback: HashMap::new(),
            shape_feedback: HashMap::new(),
            bytecode_size: 0,
            has_native_variant: false,
            native_variant_hash: None,
        });
        profile.shape_feedback.insert(slot, shape);
    }

    /// Record that a function has a native variant.
    pub fn record_native_variant(&self, func_id: u32, variant_hash: [u8; 32]) {
        if !self.enabled {
            return;
        }
        let mut profiles = self.profiles.lock().unwrap();
        if let Some(profile) = profiles.get_mut(&func_id) {
            profile.has_native_variant = true;
            profile.native_variant_hash = Some(variant_hash);
        }
    }

    /// Set the bytecode size for a function.
    pub fn set_bytecode_size(&self, func_id: u32, size: usize) {
        if !self.enabled {
            return;
        }
        let mut profiles = self.profiles.lock().unwrap();
        if let Some(profile) = profiles.get_mut(&func_id) {
            profile.bytecode_size = size;
        }
    }

    /// Get a snapshot of all profiles.
    pub fn snapshot(&self) -> HashMap<u32, ExecutionProfile> {
        self.profiles.lock().unwrap().clone()
    }

    /// Finalize and compute corpus profile.
    pub fn finalize(&self) -> CorpusProfile {
        let profiles = self.profiles.lock().unwrap();
        let mut corpus = CorpusProfile {
            total_functions: profiles.len() as u32,
            hot_functions: Vec::new(),
            common_types: HashMap::new(),
            common_shapes: HashMap::new(),
            total_calls: 0,
            total_time_ns: 0,
            profile_version: 1,
        };

        // Aggregate type and shape feedback
        for profile in profiles.values() {
            corpus.total_calls += profile.call_count;
            corpus.total_time_ns += profile.total_time_ns;

            for ty in profile.type_feedback.values() {
                *corpus.common_types.entry(ty.clone()).or_insert(0) += 1;
            }
            for shape_fb in profile.shape_feedback.values() {
                *corpus.common_shapes.entry(shape_fb.shape_id).or_insert(0) += 1;
            }
        }

        // Compute hot functions: top 20% by call_count * total_time_ns
        let mut func_scores: Vec<(u32, u128)> = profiles.iter()
            .map(|(fid, p)| (*fid, (p.call_count as u128) * (p.total_time_ns as u128)))
            .collect();
        func_scores.sort_by_key(|(_, score)| std::cmp::Reverse(*score));

        let hot_count = (corpus.total_functions as usize * 20 / 100).max(1);
        corpus.hot_functions = func_scores.into_iter()
            .take(hot_count)
            .map(|(fid, _)| fid)
            .collect();

        corpus.profile_version += 1;
        corpus
    }

    /// Save profiles to disk.
    pub fn save(&self, path: &Path) -> Result<(), std::io::Error> {
        let profiles = self.profiles.lock().unwrap();
        let data = bincode::serialize(&*profiles)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, data)
    }

    /// Load profiles from disk.
    pub fn load(path: &Path) -> Result<Self, std::io::Error> {
        let data = std::fs::read(path)?;
        let profiles: HashMap<u32, ExecutionProfile> = bincode::deserialize(&data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        Ok(ProfileCollector {
            profiles: Arc::new(Mutex::new(profiles)),
            enabled: false,
            active_starts: Arc::new(Mutex::new(HashMap::new())),
            current_path: Arc::new(Mutex::new(None)),
        })
    }

    /// Clear all collected profiles.
    pub fn clear(&self) {
        self.profiles.lock().unwrap().clear();
        self.active_starts.lock().unwrap().clear();
        *self.current_path.lock().unwrap() = None;
    }

    /// Get the number of profiled functions.
    pub fn function_count(&self) -> usize {
        self.profiles.lock().unwrap().len()
    }

    /// Get total call count across all functions.
    pub fn total_calls(&self) -> u64 {
        self.profiles.lock().unwrap().values().map(|p| p.call_count).sum()
    }

    /// Get total execution time across all functions.
    pub fn total_time_ns(&self) -> u64 {
        self.profiles.lock().unwrap().values().map(|p| p.total_time_ns).sum()
    }
}

impl Default for ProfileCollector {
    fn default() -> Self {
        Self::new()
    }
}

/// Global profile collector instance (for VM integration).
static GLOBAL_COLLECTOR: std::sync::OnceLock<ProfileCollector> = std::sync::OnceLock::new();

/// Get or create the global profile collector.
pub fn global_collector() -> &'static ProfileCollector {
    GLOBAL_COLLECTOR.get_or_init(ProfileCollector::new)
}

/// Initialize the global profile collector with a specific instance.
pub fn init_global_collector(collector: ProfileCollector) -> Result<(), ProfileCollector> {
    GLOBAL_COLLECTOR.set(collector)
}

/// RAII guard for profiling a function execution.
pub struct ProfileGuard {
    func_id: u32,
    start: Instant,
    collector: &'static ProfileCollector,
}

impl ProfileGuard {
    /// Start profiling a function.
    pub fn new(func_id: u32) -> Self {
        let collector = global_collector();
        collector.start(func_id);
        ProfileGuard {
            func_id,
            start: Instant::now(),
            collector,
        }
    }

    /// Start profiling with a specific collector.
    pub fn with_collector(func_id: u32, collector: &'static ProfileCollector) -> Self {
        collector.start(func_id);
        ProfileGuard {
            func_id,
            start: Instant::now(),
            collector,
        }
    }
}

impl Drop for ProfileGuard {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed().as_nanos() as u64;
        self.collector.stop(self.func_id, elapsed);
    }
}

/// Convenience macro for profiling a function body.
#[macro_export]
macro_rules! profile_function {
    ($func_id:expr, $body:expr) => {{
        let _guard = $crate::artifact::profile::ProfileGuard::new($func_id);
        $body
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn test_profile_collector_basic() {
        let mut collector = ProfileCollector::new();
        collector.set_enabled(true);
        
        collector.start(1);
        thread::sleep(Duration::from_micros(100));
        collector.stop(1, 150_000);
        
        let profiles = collector.snapshot();
        assert_eq!(profiles.len(), 1);
        let profile = profiles.get(&1).unwrap();
        assert_eq!(profile.call_count, 1);
        assert!(profile.total_time_ns >= 100_000);
    }

    #[test]
    fn test_profile_collector_type_feedback() {
        let mut collector = ProfileCollector::new();
        collector.set_enabled(true);
        
        collector.record_type(1, 0, TypeFeedback::Int32(42));
        collector.record_type(1, 1, TypeFeedback::Float64(3.14_f64.to_bits()));
        collector.record_type(1, 2, TypeFeedback::Object(ShapeId(123)));
        
        let profiles = collector.snapshot();
        let profile = profiles.get(&1).unwrap();
        assert_eq!(profile.type_feedback.get(&0), Some(&TypeFeedback::Int32(42)));
        assert_eq!(profile.type_feedback.get(&1), Some(&TypeFeedback::Float64(3.14_f64.to_bits())));
        assert_eq!(profile.type_feedback.get(&2), Some(&TypeFeedback::Object(ShapeId(123))));
    }

    #[test]
    fn test_profile_collector_shape_feedback() {
        let mut collector = ProfileCollector::new();
        collector.set_enabled(true);
        
        collector.record_shape(1, 0, ShapeFeedback {
            shape_id: ShapeId(123),
            property_name: "x".to_string(),
            offset: 8,
            is_stable: true,
        });
        collector.record_shape(1, 1, ShapeFeedback {
            shape_id: ShapeId(456),
            property_name: "y".to_string(),
            offset: 16,
            is_stable: false,
        });
        
        let profiles = collector.snapshot();
        let profile = profiles.get(&1).unwrap();
        assert_eq!(profile.shape_feedback.get(&0).unwrap().shape_id, ShapeId(123));
        assert_eq!(profile.shape_feedback.get(&1).unwrap().is_stable, false);
    }

    #[test]
    fn test_profile_collector_hot_path() {
        let mut collector = ProfileCollector::new();
        collector.set_enabled(true);
        
        collector.record_block_entry(1, 0, 0);
        collector.record_block_entry(1, 1, 5);
        collector.record_block_entry(1, 2, 10);
        collector.record_block_entry(1, 3, 15);
        
        collector.start(1);
        thread::sleep(Duration::from_micros(50));
        collector.stop(1, 100_000);
        
        let profiles = collector.snapshot();
        let profile = profiles.get(&1).unwrap();
        assert_eq!(profile.hot_paths.len(), 1);
        assert_eq!(profile.hot_paths[0].blocks, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_profile_collector_finalize() {
        let mut collector = ProfileCollector::new();
        collector.set_enabled(true);
        
        // Hot function
        for _ in 0..1000 {
            collector.start(1);
            collector.stop(1, 1_000_000);
            collector.record_type(1, 0, TypeFeedback::Int32(1));
        }
        
        // Cold function
        for _ in 0..10 {
            collector.start(2);
            collector.stop(2, 10_000);
        }
        
        let corpus = collector.finalize();
        
        assert_eq!(corpus.total_functions, 2);
        assert_eq!(corpus.hot_functions.len(), 1); // top 20% of 2 = 1
        assert!(corpus.hot_functions.contains(&1));
        // common_types counts unique type feedbacks per function, not occurrences
        assert_eq!(corpus.common_types.get(&TypeFeedback::Int32(1)), Some(&1));
    }

    #[test]
    fn test_profile_collector_save_load() {
        let mut collector = ProfileCollector::new();
        collector.set_enabled(true);
        
        for _ in 0..100 {
            collector.start(1);
            collector.stop(1, 1_000_000);
            collector.record_type(1, 0, TypeFeedback::Int32(42));
        }
        
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profiles.bin");
        
        collector.save(&path).unwrap();
        let loaded = ProfileCollector::load(&path).unwrap();
        
        assert_eq!(loaded.function_count(), 1);
        let profiles = loaded.snapshot();
        let profile = profiles.get(&1).unwrap();
        assert_eq!(profile.call_count, 100);
        assert_eq!(profile.type_feedback.get(&0), Some(&TypeFeedback::Int32(42)));
    }

    #[test]
    fn test_profile_guard() {
        let mut collector = ProfileCollector::new();
        collector.set_enabled(true);
        init_global_collector(collector).ok();
        
        let global = global_collector();
        {
            let _guard = ProfileGuard::new(1);
            thread::sleep(Duration::from_micros(50));
        }
        
        let profiles = global.snapshot();
        let profile = profiles.get(&1).unwrap();
        assert_eq!(profile.call_count, 1);
        assert!(profile.total_time_ns >= 50_000);
    }

    #[test]
    fn test_disabled_collector() {
        let mut collector = ProfileCollector::new();
        // Not enabled
        
        collector.start(1);
        collector.stop(1, 1_000_000);
        collector.record_type(1, 0, TypeFeedback::Int32(42));
        
        let profiles = collector.snapshot();
        assert_eq!(profiles.len(), 0);
    }

    #[test]
    fn test_corpus_profile_methods() {
        let mut corpus = CorpusProfile {
            total_functions: 3,
            hot_functions: vec![1, 2],
            common_types: HashMap::new(),
            common_shapes: HashMap::new(),
            total_calls: 1000,
            total_time_ns: 1_000_000_000,
            profile_version: 1,
        };
        
        corpus.common_types.insert(TypeFeedback::Int32(1), 500);
        corpus.common_types.insert(TypeFeedback::Float64(1.0_f64.to_bits()), 300);
        corpus.common_shapes.insert(ShapeId(123), 400);
        corpus.common_shapes.insert(ShapeId(456), 200);
        
        assert!(corpus.is_hot(1));
        assert!(corpus.is_hot(2));
        assert!(!corpus.is_hot(3));
        
        assert_eq!(corpus.dominant_type(), Some(TypeFeedback::Int32(1)));
        assert_eq!(corpus.dominant_shape(), Some(ShapeId(123)));
    }
}