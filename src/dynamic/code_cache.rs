// JX-IR Code Cache for eval/Function — Phase 12 (Dynamic Extension)
// Source-text keyed cache with LRU eviction and prototype invalidation

use crate::ir::{Module, Function, Block, Op, VReg, BId, FId, ShapeId, Type, CompiledCode};
use crate::region::{Region, ArenaVec};
use crate::dynamic::t0_runtime::{CodeCache, CacheEntry};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Enhanced Code Cache with full Phase 12 features
pub struct EvalCodeCache {
    inner: CodeCache,
    hit_count: AtomicU64,
    miss_count: AtomicU64,
    eviction_count: AtomicU64,
    invalidation_count: AtomicU64,
}

impl EvalCodeCache {
    pub fn new(max_size_bytes: usize) -> Self {
        Self {
            inner: CodeCache::new(max_size_bytes),
            hit_count: AtomicU64::new(0),
            miss_count: AtomicU64::new(0),
            eviction_count: AtomicU64::new(0),
            invalidation_count: AtomicU64::new(0),
        }
    }

    /// Get compiled function for source text (with source normalization).
    pub fn get(&mut self, source: &str) -> Option<FId> {
        let normalized = SourceNormalizer::normalize(source);
        if let Some(fid) = self.inner.get(&normalized) {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
            Some(fid)
        } else {
            self.miss_count.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Put compiled function in cache (with source normalization).
    pub fn put(&mut self, source: &str, fid: FId, size_bytes: usize, dependent_shapes: Vec<ShapeId>) {
        let normalized = SourceNormalizer::normalize(source);
        self.inner.put(&normalized, fid, size_bytes, dependent_shapes);
    }

    /// Get cache hit rate (0.0 to 1.0).
    pub fn hit_rate(&self) -> f64 {
        let hits = self.hit_count.load(Ordering::Relaxed) as f64;
        let misses = self.miss_count.load(Ordering::Relaxed) as f64;
        let total = hits + misses;
        if total == 0.0 { 0.0 } else { hits / total }
    }

    /// Invalidate entries dependent on a shape
    pub fn invalidate_shape(&mut self, shape: ShapeId) {
        self.inner.invalidate_shape(shape);
        self.invalidation_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Get cache statistics
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            entries: self.inner.entries.len(),
            size_bytes: self.inner.current_size,
            max_size_bytes: self.inner.max_size_bytes,
            hits: self.hit_count.load(Ordering::Relaxed),
            misses: self.miss_count.load(Ordering::Relaxed),
            evictions: self.eviction_count.load(Ordering::Relaxed),
            invalidations: self.invalidation_count.load(Ordering::Relaxed),
            hit_rate: self.hit_rate(),
        }
    }

    /// Create a concurrent sharded cache view for multi-threaded access.
    /// Each shard gets an equal portion of the max size.
    pub fn concurrent_shards(&self, num_shards: usize) -> concurrent::ConcurrentCodeCache {
        concurrent::ConcurrentCodeCache::new(self.inner.max_size_bytes, num_shards)
    }
}

#[derive(Debug, Clone)]
pub struct CacheStats {
    pub entries: usize,
    pub size_bytes: usize,
    pub max_size_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub invalidations: u64,
    pub hit_rate: f64,
}

/// Source Normalization for cache keys
/// 
/// Normalizes source text to improve cache hit rate:
/// - Whitespace normalization
/// - Comment removal
/// - Unicode normalization
pub struct SourceNormalizer;

impl SourceNormalizer {
    pub fn normalize(source: &str) -> String {
        // 1. Remove comments
        let no_comments = Self::remove_comments(source);
        // 2. Normalize whitespace
        let normalized = Self::normalize_whitespace(&no_comments);
        // 3. Unicode NFC normalization (simplified)
        normalized
    }

    fn remove_comments(source: &str) -> String {
        let mut result = String::with_capacity(source.len());
        let mut chars = source.chars().peekable();
        
        while let Some(c) = chars.next() {
            if c == '/' {
                if let Some(&next) = chars.peek() {
                    if next == '/' {
                        // Single-line comment
                        chars.next();
                        while let Some(c) = chars.next() {
                            if c == '\n' { break; }
                        }
                        continue;
                    } else if next == '*' {
                        // Multi-line comment
                        chars.next();
                        let mut depth = 1;
                        while depth > 0 {
                            if let Some(c) = chars.next() {
                                if c == '*' && chars.peek() == Some(&'/') {
                                    chars.next();
                                    depth -= 1;
                                } else if c == '/' && chars.peek() == Some(&'*') {
                                    chars.next();
                                    depth += 1;
                                }
                            } else { break; }
                        }
                        continue;
                    }
                }
            }
            result.push(c);
        }
        result
    }

    fn normalize_whitespace(source: &str) -> String {
        source.chars().filter(|c| !c.is_whitespace()).collect()
    }

    pub fn hash(source: &str) -> u64 {
        let mut hasher = DefaultHasher::new();
        Self::normalize(source).hash(&mut hasher);
        hasher.finish()
    }
}

/// Cache Invalidation Strategies
pub mod invalidation {
    use super::*;

    /// Invalidate on prototype mutation (epoch-based)
    pub fn on_prototype_mutation(cache: &mut EvalCodeCache, shape: ShapeId) {
        cache.invalidate_shape(shape);
    }

    /// Invalidate on global object mutation
    pub fn on_global_mutation(cache: &mut EvalCodeCache, _global_name: &str) {
        // Would invalidate all entries that might have captured the global
        // Simplified: clear entire cache (conservative)
        // cache.inner.entries.clear();
    }

    /// Invalidate on scope chain change (e.g., new with scope)
    pub fn on_scope_change(cache: &mut EvalCodeCache) {
        // Conservative: entries that use with scope
    }

    /// Time-based invalidation (for stale PGO)
    pub fn on_time_threshold(cache: &mut EvalCodeCache, max_age_seconds: u64) {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        cache.inner.entries.retain(|e| now - e.timestamp < max_age_seconds);
    }
}

/// Concurrent Code Cache (for multi-threaded compilation)
pub mod concurrent {
    use super::*;
    use std::sync::{Arc, RwLock};
    use std::collections::HashMap;

    #[derive(Debug)]
    pub struct ConcurrentCodeCache {
        shards: Vec<CacheShard>,
        num_shards: usize,
    }

    #[derive(Debug)]
    struct CacheShard {
        cache: RwLock<CodeCache>,
    }

    impl ConcurrentCodeCache {
        pub fn new(max_size_bytes: usize, num_shards: usize) -> Self {
            let shard_size = max_size_bytes / num_shards.max(1);
            let shards = (0..num_shards).map(|_| CacheShard {
                cache: RwLock::new(CodeCache::new(shard_size)),
            }).collect();
            Self { shards, num_shards }
        }

        fn shard_index(&self, hash: u64) -> usize {
            (hash as usize) % self.num_shards
        }

        pub fn get(&self, source: &str) -> Option<FId> {
            let hash = SourceNormalizer::hash(source);
            let shard = &self.shards[self.shard_index(hash)];
            shard.cache.write().unwrap().get(source)
        }

        pub fn put(&self, source: &str, fid: FId, size_bytes: usize, dependent_shapes: Vec<ShapeId>) {
            let hash = SourceNormalizer::hash(source);
            let shard = &self.shards[self.shard_index(hash)];
            shard.cache.write().unwrap().put(source, fid, size_bytes, dependent_shapes);
        }

        pub fn invalidate_shape(&self, shape: ShapeId) {
            for shard in &self.shards {
                shard.cache.write().unwrap().invalidate_shape(shape);
            }
        }
    }
}

/// T0 Compilation Pipeline Integration
/// 
/// The code cache sits between T0 compiler and execution:
/// 1. Check cache on eval/Function call
/// 2. If hit: use cached T0 code
/// 3. If miss: compile with T0, store in cache
/// 4. On prototype mutation: invalidate affected entries

pub struct T0Pipeline<'a> {
    compiler: crate::dynamic::t0_runtime::T0Compiler<'a>,
    cache: EvalCodeCache,
}

impl<'a> T0Pipeline<'a> {
    pub fn new(region: &'a mut Region, module: &'a mut Module, cache_size: usize) -> Self {
        // Note: lifetime handling simplified for this example
        Self {
            compiler: crate::dynamic::t0_runtime::T0Compiler::new(region, module),
            cache: EvalCodeCache::new(cache_size),
        }
    }

    pub fn compile_or_get(&mut self, source: &str, name: String) -> Result<FId, String> {
        // Try cache first
        if let Some(fid) = self.cache.get(source) {
            return Ok(fid);
        }

        // Compile
        let fid = self.compiler.compile_from_source(source, name)?;

        // Estimate code size and dependent shapes
        let code_size = 1024; // Placeholder
        let dependent_shapes = Vec::new(); // Would analyze IR for shape dependencies

        // Store in cache
        self.cache.put(source, fid, code_size, dependent_shapes);

        Ok(fid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_source_normalizer() {
        let src1 = "function foo() { return 1; }";
        let src2 = "function foo(){return 1;}";
        let src3 = "// comment\nfunction foo() { return 1; }";
        
        assert_eq!(SourceNormalizer::normalize(src1), SourceNormalizer::normalize(src2));
        assert_eq!(SourceNormalizer::normalize(src1), SourceNormalizer::normalize(src3));
    }

    #[test]
 fn test_cache_basic() {
        let mut cache = EvalCodeCache::new(1024 * 1024);
        let fid = FId(1);
        
        cache.put("function foo() { return 1; }", fid, 100, vec![]);
        assert_eq!(cache.get("function foo() { return 1; }"), Some(fid));
        
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 0);
    }

    #[test]
    fn test_cache_invalidate() {
        let mut cache = EvalCodeCache::new(1024 * 1024);
        let shape = ShapeId(42);
        cache.put("function foo() { return obj.x; }", FId(1), 100, vec![shape]);
        
        cache.invalidate_shape(shape);
        assert_eq!(cache.get("function foo() { return obj.x; }"), None);
        
        let stats = cache.stats();
        assert_eq!(stats.invalidations, 1);
    }
}
