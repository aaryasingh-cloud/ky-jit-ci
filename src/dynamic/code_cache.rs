// JX-IR Code Cache for eval/Function — Phase 12 (Dynamic Extension)
//
// Source-text + dynamic-scope-shape keyed cache with LRU eviction and
// prototype invalidation.
//
// The key is the *exact* source text together with the scope shape the compile
// depends on (`ScopeShape`: strictness, `new.target` availability, the `super`
// home-object route, the global-script goal, and the visible private names).
// Two evals of identical text in different scope shapes lower differently —
// `eval("this.#m")` is legal only where `#m` is in scope, a direct eval
// inherits its caller's strictness, `super` resolves through a route — so they
// must never share compiled code. Keying on exact (not whitespace-normalised)
// text also keeps two literal-bearing sources such as `x = "a  b"` and
// `x = "a b"` from colliding.
//
// `EvalCodeCache` is the standalone cache component. It is NOT itself on the
// interpreter's eval path: the bytecode VM keeps its own scope-keyed cache in
// `vm::eval::EvalCache`, and the native eval helper is
// `dynamic::t0_runtime::compile_and_run_eval`. This module is exercised by its
// unit tests and by `T0Pipeline` below, and is ready to back a runtime eval
// helper (see `get_scoped`/`put_scoped`).

use crate::ir::{Module, Function, Block, Op, VReg, BId, FId, ShapeId, Type, CompiledCode};
use crate::region::{Region, ArenaVec};
use crate::dynamic::t0_runtime::{CodeCache, CacheEntry};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

const HEX: &[u8; 16] = b"0123456789abcdef";

fn push_hex(out: &mut String, bytes: &[u8]) {
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
}

/// The dynamic-scope shape an eval/`Function` compile depends on.
///
/// Two compiles of identical source lower differently when any of these differ,
/// so every field is part of the cache key. Mirrors the key
/// `vm::eval::EvalCache::compile_dynamic_context` already uses.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScopeShape {
    /// A direct eval inherits its caller's strictness; an indirect one is
    /// sloppy unless the body's own directive says otherwise.
    pub strict: bool,
    /// `new.target` is observable only inside a function body.
    pub new_target_ok: bool,
    /// Which `[[HomeObject]]` a direct eval's `super` reads
    /// (`vm::helpers::SUPER_ROUTE_*`).
    pub super_route: u8,
    /// The body is lowered under the global-script goal rather than the
    /// eval-body goal.
    pub global_script: bool,
    /// Private names (`#m`) visible at the eval site, innermost class first.
    pub private_names: Vec<String>,
}

impl ScopeShape {
    pub fn new(
        strict: bool,
        new_target_ok: bool,
        super_route: u8,
        global_script: bool,
        private_names: Vec<String>,
    ) -> Self {
        Self { strict, new_target_ok, super_route, global_script, private_names }
    }

    /// A stable, whitespace-free tag for this scope shape. Whitespace-free so
    /// the inner `CodeCache`'s whitespace collapsing leaves it untouched.
    fn tag(&self) -> String {
        let mut t = String::with_capacity(8 + self.private_names.len() * 8);
        t.push(if self.strict { 's' } else { 'S' });
        t.push(if self.new_target_ok { 'n' } else { 'N' });
        t.push(if self.global_script { 'g' } else { 'G' });
        t.push_str(&format!("{:02x}", self.super_route));
        t.push('\u{1e}');
        for n in &self.private_names {
            push_hex(&mut t, n.as_bytes());
            t.push('\u{1d}');
        }
        t
    }
}

/// Composite cache key: scope-shape tag + exact source bytes, hex-encoded so
/// the inner cache's whitespace collapsing can never merge two distinct
/// sources. The exact text is part of the key by construction.
fn cache_key(source: &str, scope: &ScopeShape) -> String {
    let mut k = scope.tag();
    k.push('\u{1f}');
    push_hex(&mut k, source.as_bytes());
    k
}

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

    /// Get compiled function for source text in the default (empty) scope
    /// shape.
    pub fn get(&mut self, source: &str) -> Option<FId> {
        self.get_scoped(source, &ScopeShape::default())
    }

    /// Get compiled function for `(source, scope shape)`.
    pub fn get_scoped(&mut self, source: &str, scope: &ScopeShape) -> Option<FId> {
        let key = cache_key(source, scope);
        if let Some(fid) = self.inner.get(&key) {
            self.hit_count.fetch_add(1, Ordering::Relaxed);
            Some(fid)
        } else {
            self.miss_count.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Put compiled function in cache under the default (empty) scope shape.
    pub fn put(&mut self, source: &str, fid: FId, size_bytes: usize, dependent_shapes: Vec<ShapeId>) {
        self.put_scoped(source, &ScopeShape::default(), fid, size_bytes, dependent_shapes);
    }

    /// Put compiled function in cache under `(source, scope shape)`.
    pub fn put_scoped(
        &mut self,
        source: &str,
        scope: &ScopeShape,
        fid: FId,
        size_bytes: usize,
        dependent_shapes: Vec<ShapeId>,
    ) {
        let key = cache_key(source, scope);
        self.inner.put(&key, fid, size_bytes, dependent_shapes);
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
/// Provides an optional canonical form for callers that want whitespace/
/// comment-insensitive *comparison* (it is not used to build the cache key —
/// the cache keys on exact text so distinct sources can never collide, and it
/// is conservative: it does not attempt to preserve literals or regex, so its
/// output must not be used as a code-cache identity).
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

        fn shard_for<'s>(&'s self, key: &str) -> &'s CacheShard {
            let hash = SourceNormalizer::hash(key);
            &self.shards[self.shard_index(hash)]
        }

        pub fn get(&self, source: &str) -> Option<FId> {
            self.get_scoped(source, &ScopeShape::default())
        }

        pub fn get_scoped(&self, source: &str, scope: &ScopeShape) -> Option<FId> {
            let key = cache_key(source, scope);
            self.shard_for(&key).cache.write().unwrap().get(&key)
        }

        pub fn put(&self, source: &str, fid: FId, size_bytes: usize, dependent_shapes: Vec<ShapeId>) {
            self.put_scoped(source, &ScopeShape::default(), fid, size_bytes, dependent_shapes);
        }

        pub fn put_scoped(
            &self,
            source: &str,
            scope: &ScopeShape,
            fid: FId,
            size_bytes: usize,
            dependent_shapes: Vec<ShapeId>,
        ) {
            let key = cache_key(source, scope);
            self.shard_for(&key).cache.write().unwrap().put(&key, fid, size_bytes, dependent_shapes);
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
///
/// The key is `(exact source, scope shape)` (see `cache_key`), so the same text
/// compiled under two different scope shapes is stored separately.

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
        self.compile_or_get_scoped(source, &ScopeShape::default(), name)
    }

    pub fn compile_or_get_scoped(
        &mut self,
        source: &str,
        scope: &ScopeShape,
        name: String,
    ) -> Result<FId, String> {
        // Try cache first
        if let Some(fid) = self.cache.get_scoped(source, scope) {
            return Ok(fid);
        }

        // Compile
        let fid = self.compiler.compile_from_source(source, name)?;

        // Estimate code size and dependent shapes
        let code_size = 1024; // Placeholder
        let dependent_shapes = Vec::new(); // Would analyze IR for shape dependencies

        // Store in cache
        self.cache.put_scoped(source, scope, fid, code_size, dependent_shapes);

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

    /// The same source under two different scope shapes must not share code:
    /// a strict-hit must not answer a sloppy miss.
    #[test]
    fn scope_shape_is_part_of_the_key() {
        let mut cache = EvalCodeCache::new(1024 * 1024);
        let src = "obj.x";
        let strict = ScopeShape::new(true, false, crate::vm::helpers::SUPER_ROUTE_NONE, false, vec![]);
        let sloppy = ScopeShape::new(false, false, crate::vm::helpers::SUPER_ROUTE_NONE, false, vec![]);

        cache.put_scoped(src, &strict, FId(7), 64, vec![]);
        assert_eq!(cache.get_scoped(src, &strict), Some(FId(7)));
        assert_eq!(cache.get_scoped(src, &sloppy), None);
        // A private-name difference is likewise a distinct key.
        let with_priv = ScopeShape::new(true, false, crate::vm::helpers::SUPER_ROUTE_NONE, false, vec!["m".into()]);
        assert_eq!(cache.get_scoped(src, &with_priv), None);
    }

    /// Distinct literal-bearing sources must never collide, even when they
    /// differ only in whitespace inside a string literal.
    #[test]
    fn exact_source_text_is_part_of_the_key() {
        let mut cache = EvalCodeCache::new(1024 * 1024);
        let a = "x = \"a  b\";";
        let b = "x = \"a b\";";
        cache.put(a, FId(1), 64, vec![]);
        assert_eq!(cache.get(a), Some(FId(1)));
        assert_eq!(cache.get(b), None);
    }
}
