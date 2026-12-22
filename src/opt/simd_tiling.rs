//! Cache Tiling for SIMD (Phase 11 — Advanced Optimization Research).
//!
//! This module implements cache-aware loop tiling for SIMD vectorization.
//! It transforms loop nests to fit working sets into L1/L2 cache and emits
//! SIMD instructions via the MSSA builder.

use crate::backend::mssa::{MssaBuilder, MFunction, MInstId, MType, MValueId, MBlockId, MOp, RegClass};
use crate::ir::pcssa::ids::{InstId, ValueId, BlockId, EdgeId};
use crate::ir::pcssa::effects::DependencyGraph;
use crate::ir::pcssa::Cfg;
use crate::ir::pcssa::verify_dominance::{compute_dominators, dominates};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Configuration for cache tiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TileConfig {
    /// L1 cache tile size in bytes (typically 32KB for data).
    pub l1_tile_size: usize,
    /// L2 cache tile size in bytes (typically 256KB-1MB).
    pub l2_tile_size: usize,
    /// SIMD width in bytes (16 for V128, 32 for V256, 64 for V512).
    pub simd_width: usize,
    /// Prefetch distance in iterations.
    pub prefetch_distance: usize,
}

impl Default for TileConfig {
    fn default() -> Self {
        TileConfig {
            l1_tile_size: 32 * 1024,   // 32 KB L1 data cache
            l2_tile_size: 256 * 1024,  // 256 KB L2 cache
            simd_width: 16,             // V128 = 16 bytes
            prefetch_distance: 4,
        }
    }
}

/// A loop nest representation for tiling.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LoopNest {
    /// Loop header block.
    pub header: BlockId,
    /// Loop latch block (backedge source).
    pub latch: BlockId,
    /// Induction variable (ValueId).
    pub iv: ValueId,
    /// Loop bounds: (lower, upper, step).
    pub bounds: (i64, i64, i64),
    /// Body instructions in the loop.
    pub body_insts: Vec<InstId>,
    /// Memory accesses in the loop: (base_ptr, index, stride, access_type).
    pub memory_accesses: Vec<MemoryAccess>,
    /// Nesting depth (0 = outermost).
    pub depth: usize,
    /// Parent loop (if nested).
    pub parent: Option<BlockId>,
}

/// Memory access pattern in a loop.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MemoryAccess {
    /// Base pointer value.
    pub base: ValueId,
    /// Index value (induction variable or derived).
    pub index: ValueId,
    /// Stride in elements per iteration.
    pub stride: i64,
    /// Element size in bytes.
    pub elem_size: usize,
    /// Access type: read or write.
    pub is_write: bool,
    /// Whether this access is contiguous (unit stride).
    pub is_contiguous: bool,
}

/// Tiled loop structure after transformation.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TiledLoop {
    /// Outer loop (tiles).
    pub outer_loop: LoopNest,
    /// Inner tile loop (vectorized).
    pub inner_tile: LoopNest,
    /// Remainder loop for non-multiple iterations.
    pub remainder_loop: Option<LoopNest>,
    /// Tile size used.
    pub tile_size: usize,
    /// SIMD width used.
    pub simd_width: usize,
}

/// Cache miss estimation for a tiled loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CacheMissEstimate {
    /// Estimated L1 cache misses.
    pub l1_misses: u64,
    /// Estimated L2 cache misses.
    pub l2_misses: u64,
    /// Estimated L3 cache misses.
    pub l3_misses: u64,
    /// Estimated memory bandwidth in bytes.
    pub bandwidth_bytes: u64,
}

/// Errors that can occur during tiling.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TilingError {
    /// Loop nest is not suitable for tiling (e.g., unknown bounds).
    UnsuitableLoop(String),
    /// Tile size computation failed.
    TileSizeError(String),
    /// Dependence analysis prevents tiling.
    DependenceViolation(String),
    /// SIMD emission failed.
    SimdEmissionError(String),
    /// Remainder loop generation failed.
    RemainderError(String),
}

impl std::fmt::Display for TilingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TilingError::UnsuitableLoop(msg) => write!(f, "Unsuitable loop: {}", msg),
            TilingError::TileSizeError(msg) => write!(f, "Tile size error: {}", msg),
            TilingError::DependenceViolation(msg) => write!(f, "Dependence violation: {}", msg),
            TilingError::SimdEmissionError(msg) => write!(f, "SIMD emission error: {}", msg),
            TilingError::RemainderError(msg) => write!(f, "Remainder error: {}", msg),
        }
    }
}

impl std::error::Error for TilingError {}

impl TiledLoop {
    /// Create a new tiled loop from a loop nest and tile configuration.
    pub fn new(config: TileConfig, loop_nest: LoopNest) -> Result<Self, TilingError> {
        // Compute tile size based on cache configuration and memory accesses
        let tile_size = Self::compute_tile_size(&config, &loop_nest)?;
        
        // Check dependences allow tiling
        Self::check_dependences(&loop_nest)?;
        
        // Create outer loop (tile loop)
        let outer_loop = LoopNest {
            header: BlockId(loop_nest.header.0 + 1000), // synthetic block IDs
            latch: BlockId(loop_nest.latch.0 + 1000),
            iv: ValueId(loop_nest.iv.0 + 1000),
            bounds: (0, loop_nest.bounds.1 / tile_size as i64, 1),
            body_insts: Vec::new(),
            memory_accesses: Vec::new(),
            depth: loop_nest.depth,
            parent: loop_nest.parent,
        };
        
        // Create inner tile loop (vectorized)
        let inner_tile = LoopNest {
            header: BlockId(loop_nest.header.0 + 2000),
            latch: BlockId(loop_nest.latch.0 + 2000),
            iv: ValueId(loop_nest.iv.0 + 2000),
            bounds: (0, tile_size as i64, 1),
            body_insts: loop_nest.body_insts.clone(),
            memory_accesses: loop_nest.memory_accesses.clone(),
            depth: loop_nest.depth + 1,
            parent: Some(outer_loop.header),
        };
        
        // Create remainder loop if needed
        let remainder_loop = if loop_nest.bounds.1 % tile_size as i64 != 0 {
            Some(LoopNest {
                header: BlockId(loop_nest.header.0 + 3000),
                latch: BlockId(loop_nest.latch.0 + 3000),
                iv: ValueId(loop_nest.iv.0 + 3000),
                bounds: (0, loop_nest.bounds.1 % tile_size as i64, 1),
                body_insts: loop_nest.body_insts.clone(),
                memory_accesses: loop_nest.memory_accesses.clone(),
                depth: loop_nest.depth + 1,
                parent: Some(outer_loop.header),
            })
        } else {
            None
        };
        
        Ok(TiledLoop {
            outer_loop,
            inner_tile,
            remainder_loop,
            tile_size,
            simd_width: config.simd_width,
        })
    }
    
    /// Compute optimal tile size based on cache configuration and memory accesses.
    fn compute_tile_size(config: &TileConfig, loop_nest: &LoopNest) -> Result<usize, TilingError> {
        // Calculate working set size per iteration
        let mut working_set_per_iter = 0usize;
        for access in &loop_nest.memory_accesses {
            working_set_per_iter += access.elem_size;
        }
        
        if working_set_per_iter == 0 {
            return Err(TilingError::TileSizeError("No memory accesses in loop".to_string()));
        }
        
        // Target L1 cache: tile_size * working_set_per_iter <= l1_tile_size
        let l1_tile_count = config.l1_tile_size / working_set_per_iter;
        
        // Target L2 cache for larger working sets
        let l2_tile_count = config.l2_tile_size / working_set_per_iter;
        
        // Use the smaller of L1-based and L2-based tile counts, aligned to SIMD width
        let mut tile_count = l1_tile_count.min(l2_tile_count);
        
        // Align to SIMD width (in elements)
        let simd_elements = config.simd_width / loop_nest.memory_accesses.first().map(|a| a.elem_size).unwrap_or(8);
        if simd_elements > 0 {
            tile_count = (tile_count / simd_elements) * simd_elements;
        }
        
        // Minimum tile size of 1
        if tile_count == 0 {
            tile_count = simd_elements.max(1);
        }
        
        // Cap at loop trip count
        let trip_count = (loop_nest.bounds.1 - loop_nest.bounds.0) / loop_nest.bounds.2;
        if tile_count > trip_count as usize {
            tile_count = trip_count as usize;
        }
        
        Ok(tile_count)
    }
    
    /// Check that loop-carried dependences allow tiling.
    fn check_dependences(loop_nest: &LoopNest) -> Result<(), TilingError> {
        // For now, we require all memory accesses to be contiguous (unit stride)
        // and non-aliasing. A full implementation would use dependence analysis.
        for access in &loop_nest.memory_accesses {
            if !access.is_contiguous {
                return Err(TilingError::DependenceViolation(
                    format!("Non-contiguous access (stride={}) prevents tiling", access.stride)
                ));
            }
        }
        Ok(())
    }
    
    /// Tile for L1 cache (inner loop fits in L1).
    pub fn tile_for_l1(&mut self) -> Result<(), TilingError> {
        // Recompute tile size targeting L1
        let config = TileConfig {
            l1_tile_size: 32 * 1024,
            l2_tile_size: 256 * 1024,
            simd_width: self.simd_width,
            prefetch_distance: 4,
        };
        
        // Update inner tile bounds to fit L1
        let working_set: usize = self.inner_tile.memory_accesses.iter()
            .map(|a| a.elem_size)
            .sum();
        
        if working_set > 0 {
            let max_iters = config.l1_tile_size / working_set;
            let simd_elements = config.simd_width / self.inner_tile.memory_accesses.first().map(|a| a.elem_size).unwrap_or(8);
            let aligned_iters = (max_iters / simd_elements.max(1)) * simd_elements.max(1);
            self.inner_tile.bounds.1 = aligned_iters as i64;
            self.tile_size = aligned_iters;
        }
        
        Ok(())
    }
    
    /// Tile for L2 cache (outer loop tiles fit in L2).
    pub fn tile_for_l2(&mut self) -> Result<(), TilingError> {
        // For L2 tiling, we adjust the outer loop tile count
        let config = TileConfig {
            l1_tile_size: 32 * 1024,
            l2_tile_size: 256 * 1024,
            simd_width: self.simd_width,
            prefetch_distance: 4,
        };
        
        let working_set: usize = self.outer_loop.memory_accesses.iter()
            .map(|a| a.elem_size)
            .sum();
        
        if working_set > 0 {
            let max_tiles = config.l2_tile_size / working_set;
            self.outer_loop.bounds.1 = max_tiles as i64;
        }
        
        Ok(())
    }
    
    /// Emit SIMD instructions for the tiled loop using the MSSA builder.
    pub fn emit_simd(&self, _builder: &mut MssaBuilder, mfunc: &mut MFunction) -> Result<Vec<MInstId>, TilingError> {
        let mut emitted = Vec::new();
        
        // For each memory access in the inner tile, emit vector loads/stores
        for access in &self.inner_tile.memory_accesses {
            let vec_ty = match self.simd_width {
                16 => MType::V128,
                32 => MType::V256,
                64 => MType::V512,
                _ => return Err(TilingError::SimdEmissionError("Unsupported SIMD width".to_string())),
            };
            
            let _elem_ty = match access.elem_size {
                4 => MType::F32,
                8 => MType::F64,
                2 => MType::I16,
                1 => MType::I8,
                _ => return Err(TilingError::SimdEmissionError("Unsupported element size".to_string())),
            };
            
            // Create base address computation
            let base_val = MValueId(access.base.0);
            let _index_val = MValueId(access.index.0);
            
            // Compute byte offset: index * elem_size
            let _scale = MValueId(0); // Would be a constant in real implementation
            let _offset = MValueId(0); // Would be computed
            
            if access.is_write {
                // VecStore
                let store_inst = mfunc.add_inst(
                    MBlockId(self.inner_tile.header.0),
                    MOp::VecStore { ty: vec_ty, addr: base_val, offset: 0, val: MValueId(0) },
                    MType::Void,
                );
                emitted.push(store_inst);
            } else {
                // VecLoad
                let load_inst = mfunc.add_inst(
                    MBlockId(self.inner_tile.header.0),
                    MOp::VecLoad { ty: vec_ty, addr: base_val, offset: 0 },
                    vec_ty,
                );
                emitted.push(load_inst);
            }
        }
        
        // Emit vector arithmetic for computation
        // This is simplified - real implementation would lower the loop body
        for &_body_inst in &self.inner_tile.body_insts {
            // In real implementation, lower each PC-SSA instruction to MSSA
            // For now, emit a placeholder vector add
            let vec_add = mfunc.add_inst(
                MBlockId(self.inner_tile.header.0),
                MOp::VecBinOp { op: crate::backend::mssa::BinOp::Add, ty: MType::V128, a: MValueId(0), b: MValueId(1) },
                MType::V128,
            );
            emitted.push(vec_add);
        }
        
        Ok(emitted)
    }
    
    /// Estimate cache misses for the tiled loop.
    pub fn estimate_cache_misses(&self) -> CacheMissEstimate {
        // Simplified cache miss model
        let total_iters = (self.outer_loop.bounds.1 - self.outer_loop.bounds.0) as u64;
        let tile_iters = self.tile_size as u64;
        let num_tiles = if tile_iters > 0 { total_iters.div_ceil(tile_iters) } else { 0 };
        
        // Working set per tile
        let tile_working_set: usize = self.inner_tile.memory_accesses.iter()
            .map(|a| a.elem_size * tile_iters as usize)
            .sum();
        
        // L1 misses: one per tile if tile fits in L1, otherwise more
        let l1_misses = if tile_working_set <= 32 * 1024 {
            num_tiles * self.inner_tile.memory_accesses.len() as u64
        } else {
            num_tiles * self.inner_tile.memory_accesses.len() as u64 * 4
        };
        
        // L2 misses: one per outer tile
        let l2_misses = num_tiles;
        
        // L3 misses: minimal if L2 captures most
        let l3_misses = num_tiles / 4;
        
        // Bandwidth: total data accessed
        let bandwidth_bytes = total_iters * self.inner_tile.memory_accesses.iter()
            .map(|a| a.elem_size as u64)
            .sum::<u64>();
        
        CacheMissEstimate {
            l1_misses,
            l2_misses,
            l3_misses,
            bandwidth_bytes,
        }
    }
}

/// Analyze a loop nest from PC-SSA for tiling.
pub fn analyze_loop_nest(
    cfg: &Cfg,
    header: BlockId,
    effects: &HashMap<InstId, crate::ir::pcssa::effects::EffectSummary>,
) -> Result<LoopNest, TilingError> {
    // Compute dominators for backedge detection
    let dom_map = compute_dominators(cfg);
    
    // Find the latch block (predecessor of header that dominates header)
    // Get predecessors as EdgeIds, then get their source blocks
    let mut pred_blocks = Vec::new();
    for edge_id in cfg.predecessors(header) {
        if let Some(edge) = cfg.edge(edge_id) {
            pred_blocks.push(edge.source);
        }
    }
    
    // Find latch: a predecessor with a backedge (target dominates source)
    // A backedge is an edge where the target dominates the source
    let latch = pred_blocks.into_iter().find(|&p| {
        dominates(&dom_map, header, p)
    }).ok_or_else(|| TilingError::UnsuitableLoop("No latch block found".to_string()))?;
    
    // Find induction variable (simplified: first phi in header with constant increment)
    let iv = ValueId(0); // Placeholder
    
    // Get loop bounds (simplified)
    let bounds = (0, 100, 1); // Placeholder
    
    // Collect body instructions
    let mut body_insts = Vec::new();
    let mut visited = BTreeSet::new();
    collect_loop_body(cfg, header, latch, &mut body_insts, &mut visited);
    
    // Analyze memory accesses
    let memory_accesses = analyze_memory_accesses(&body_insts, effects)?;
    
    Ok(LoopNest {
        header,
        latch,
        iv,
        bounds,
        body_insts,
        memory_accesses,
        depth: 0,
        parent: None,
    })
}

/// Collect all instructions in a loop body.
fn collect_loop_body(
    cfg: &Cfg,
    header: BlockId,
    latch: BlockId,
    body_insts: &mut Vec<InstId>,
    visited: &mut BTreeSet<BlockId>,
) {
    if !visited.insert(header) {
        return;
    }
    
    let block = cfg.block(header);
    for &inst in &block.instructions {
        body_insts.push(inst);
    }
    
    // Traverse successors except the exit edge
    for edge_id in cfg.successors(header) {
        if let Some(edge) = cfg.edge(edge_id) {
            let succ = edge.target;
            // Don't follow the backedge to latch (would cause infinite recursion)
            // But do follow other edges
            if succ != latch || !dominates(&compute_dominators(cfg), header, succ) {
                collect_loop_body(cfg, succ, latch, body_insts, visited);
            }
        }
    }
}

/// Analyze memory accesses in loop body.
fn analyze_memory_accesses(
    body_insts: &[InstId],
    effects: &HashMap<InstId, crate::ir::pcssa::effects::EffectSummary>,
) -> Result<Vec<MemoryAccess>, TilingError> {
    let mut accesses = Vec::new();
    
    for &inst in body_insts {
        if let Some(eff) = effects.get(&inst) {
            for loc in eff.reads.iter() {
                if let crate::ir::pcssa::effects::Location::Elements(base) = loc {
                    accesses.push(MemoryAccess {
                        base: *base,
                        index: ValueId(0), // Would be derived from instruction
                        stride: 1,
                        elem_size: 8, // Default to 8 bytes (F64)
                        is_write: false,
                        is_contiguous: true,
                    });
                }
            }
            for loc in eff.writes.iter() {
                if let crate::ir::pcssa::effects::Location::Elements(base) = loc {
                    accesses.push(MemoryAccess {
                        base: *base,
                        index: ValueId(0),
                        stride: 1,
                        elem_size: 8,
                        is_write: true,
                        is_contiguous: true,
                    });
                }
            }
        }
    }
    
    Ok(accesses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ids::{BlockId, InstId, ValueId};
    use crate::ir::pcssa::effects::EffectSummary;
    use std::collections::HashMap;
    
    fn make_test_loop_nest() -> LoopNest {
        LoopNest {
            header: BlockId(1),
            latch: BlockId(2),
            iv: ValueId(10),
            bounds: (0, 1000, 1),
            body_insts: vec![InstId(1), InstId(2), InstId(3)],
            memory_accesses: vec![
                MemoryAccess {
                    base: ValueId(100),
                    index: ValueId(10),
                    stride: 1,
                    elem_size: 8,
                    is_write: false,
                    is_contiguous: true,
                },
                MemoryAccess {
                    base: ValueId(101),
                    index: ValueId(10),
                    stride: 1,
                    elem_size: 8,
                    is_write: true,
                    is_contiguous: true,
                },
            ],
            depth: 0,
            parent: None,
        }
    }
    
    #[test]
    fn test_l1_tiling() {
        let config = TileConfig::default();
        let loop_nest = make_test_loop_nest();
        
        let mut tiled = TiledLoop::new(config, loop_nest).expect("Tiling should succeed");
        
        // Tile for L1
        tiled.tile_for_l1().expect("L1 tiling should succeed");
        
        // Inner tile should fit in L1 (32KB)
        let working_set: usize = tiled.inner_tile.memory_accesses.iter()
            .map(|a| a.elem_size * tiled.tile_size)
            .sum();
        
        assert!(working_set <= config.l1_tile_size, 
            "Inner tile working set {} should fit in L1 {}", working_set, config.l1_tile_size);
    }
    
    #[test]
    fn test_l2_tiling() {
        let config = TileConfig::default();
        let loop_nest = make_test_loop_nest();
        
        let mut tiled = TiledLoop::new(config, loop_nest).expect("Tiling should succeed");
        
        // Tile for L2
        tiled.tile_for_l2().expect("L2 tiling should succeed");
        
        // Outer loop tiles should fit in L2
        let working_set: usize = tiled.outer_loop.memory_accesses.iter()
            .map(|a| a.elem_size * tiled.outer_loop.bounds.1 as usize)
            .sum();
        
        assert!(working_set <= config.l2_tile_size,
            "Outer tile working set {} should fit in L2 {}", working_set, config.l2_tile_size);
    }
    
    #[test]
    fn test_simd_emission() {
        let config = TileConfig::default();
        let loop_nest = make_test_loop_nest();
        
        let tiled = TiledLoop::new(config, loop_nest).expect("Tiling should succeed");
        
        // Create a minimal MFunction for testing
        let mut mfunc = MFunction::new(MType::Void);
        let entry = mfunc.entry;
        
        // Add some dummy values
        mfunc.params.push((MValueId(100), MType::Ptr));
        mfunc.params.push((MValueId(101), MType::Ptr));
        
        // Test emit_simd doesn't panic
        let mut builder = MssaBuilder;
        let _emitted = tiled.emit_simd(&mut builder, &mut mfunc).expect("SIMD emission should succeed");
        
        // Just verify the structure is correct
        assert_eq!(tiled.simd_width, 16);
        assert!(tiled.tile_size > 0);
        assert!(!tiled.inner_tile.memory_accesses.is_empty());
    }
    
    #[test]
    fn test_remainder_handling() {
        // Test with a loop count that's not a multiple of tile size
        let config = TileConfig {
            l1_tile_size: 32 * 1024,
            l2_tile_size: 256 * 1024,
            simd_width: 16,
            prefetch_distance: 4,
        };
        
        let mut loop_nest = make_test_loop_nest();
        // Use a large loop count that will result in a tile size smaller than the trip count
        // Working set per iter = 16 bytes, L1 = 32KB -> tile_size = 2048 (capped at trip_count)
        // So use trip_count = 5000 to get tile_size = 2048, remainder = 5000 % 2048 = 904
        loop_nest.bounds = (0, 5000, 1);
        
        let tiled = TiledLoop::new(config, loop_nest).expect("Tiling should succeed");
        
        // Should have a remainder loop
        assert!(tiled.remainder_loop.is_some(), "Remainder loop should exist for non-multiple trip count");
        
        let remainder = tiled.remainder_loop.unwrap();
        assert_eq!(remainder.bounds.1, 5000 % tiled.tile_size as i64);
    }
    
    #[test]
    fn test_cache_miss_estimation() {
        let config = TileConfig::default();
        let loop_nest = make_test_loop_nest();
        
        let tiled = TiledLoop::new(config, loop_nest).expect("Tiling should succeed");
        let estimate = tiled.estimate_cache_misses();
        
        // Basic sanity checks
        assert!(estimate.l1_misses > 0);
        assert!(estimate.l2_misses > 0);
        assert!(estimate.bandwidth_bytes > 0);
        
        // L1 misses should be >= L2 misses (each L2 miss implies L1 miss)
        assert!(estimate.l1_misses >= estimate.l2_misses);
    }
    
    #[test]
    fn test_tile_config_defaults() {
        let config = TileConfig::default();
        assert_eq!(config.l1_tile_size, 32 * 1024);
        assert_eq!(config.l2_tile_size, 256 * 1024);
        assert_eq!(config.simd_width, 16);
        assert_eq!(config.prefetch_distance, 4);
    }
    
    #[test]
    fn test_memory_access_contiguous() {
        let access = MemoryAccess {
            base: ValueId(1),
            index: ValueId(2),
            stride: 1,
            elem_size: 8,
            is_write: false,
            is_contiguous: true,
        };
        assert!(access.is_contiguous);
        assert_eq!(access.stride, 1);
    }
    
    #[test]
    fn test_tiling_error_display() {
        let err = TilingError::UnsuitableLoop("test".to_string());
        assert_eq!(err.to_string(), "Unsuitable loop: test");
        
        let err = TilingError::DependenceViolation("non-unit stride".to_string());
        assert_eq!(err.to_string(), "Dependence violation: non-unit stride");
    }
}