// JX-IR MemorySSA Tests
// Covers: building MemorySSA, may-alias metadata, RAW/WAR/WAW, call barriers,
// allocation/guard defs, join phis, loop headers, and the operations the legacy
// overlay does not model.
//
// # Why the fixture owns a boxed `Region`
//
// `MemorySSA` (and `Function`) hold `ArenaVec`s whose storage lives in a
// `Region`. Building either one and then dropping the region leaves every
// `ArenaVec` pointing at freed chunks: reading `defs`/`uses` afterwards is a
// use-after-free, which is what made this suite SIGSEGV. The fixture therefore
// keeps the region, the function and the overlay alive together, and the region
// is *boxed* so its address never moves — `ArenaVec` keeps a raw `*mut Region`
// for growth, so relocating the region would leave every vector pointing at the
// old address.
//
// # What the legacy overlay models
//
// `src/ir/memory_ssa.rs` is the legacy (pre-PC-SSA) overlay. It records
// `(base, offset)` on every def and use so a consumer can tell locations apart,
// but it keeps ONE monolithic reaching-def chain per block rather than one chain
// per location, and it inserts join phis in a post-pass after every block's ops
// have been visited. Tests that would assert a location-sensitive chain, or a
// use inside a join block reaching that join's phi, therefore pin the actual
// behaviour and say so; the location-sensitive, pre-allocated-phi overlay lives
// in `src/ir/pcssa/effects.rs` (`MemorySsa`).

use jx_ir::ir::memory_ssa::{DefKind, MemorySSA};
use jx_ir::ir::types::{ElemKind, Type};
use jx_ir::region::Region;
use jx_ir::ssa::braun::{BraunBuilder, BId, FId, Function, Op, ShapeId, TrapId, VReg};

/// A function plus its MemorySSA overlay, with the region both allocate from.
///
/// Field order matters: `region` is declared last so it outlives the `ArenaVec`s
/// inside `func` and `mssa`.
struct MemorySsaFixture {
    func: Function,
    mssa: MemorySSA,
    region: Box<Region>,
}

/// Build `test(obj: JxValue)` with `build_fn`'s body and its MemorySSA overlay.
fn build_fixture<F>(build_fn: F) -> MemorySsaFixture
where
    F: FnOnce(&mut BraunBuilder),
{
    let mut region: Box<Region> = Box::new(Region::new());
    let func = {
        let mut builder = BraunBuilder::new(region.as_mut());
        builder.start_function(FId(1), "test".into(), vec![("obj".into(), Type::JxValue)]);
        build_fn(&mut builder);
        builder.finish_function()
    };
    let mssa = MemorySSA::build(&func, region.as_mut());
    MemorySsaFixture { func, mssa, region }
}

/// Do two recorded accesses denote the same location?
///
/// A `None` base means "all of memory" — an allocation, a call or a guard
/// records no base — so it aliases every location. Two based accesses are the
/// same location only when both the base and the offset agree.
fn same_location(
    a_base: Option<VReg>,
    a_offset: u32,
    b_base: Option<VReg>,
    b_offset: u32,
) -> bool {
    match (a_base, b_base) {
        (None, _) | (_, None) => true,
        (Some(a), Some(b)) => a == b && a_offset == b_offset,
    }
}

#[test]
fn test_memory_ssa_region_outlives_the_overlay() {
    // Regression test for the SIGSEGV this suite used to hit: `MemorySSA` and
    // `Function` allocate their `ArenaVec`s from a `Region`, so the region has
    // to outlive both. Reading the overlay (and the function's blocks) after
    // the builder is gone must stay well-defined.
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let val = b.emit(Op::ConstInt { value: 7, ty: Type::I32 { range: Some((7, 7)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val, ty: Type::I32 { range: None }});
        let loaded = b.emit(Op::Load { object: obj, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    // The function is still intact: one entry block holding the four ops.
    assert_eq!(fx.func.blocks.len(), 1);
    assert_eq!(fx.func.blocks[0].ops.len(), 4);
    assert_eq!(fx.func.entry, BId(0));

    // The region still owns the storage both were built from.
    assert!(fx.region.bytes_allocated() > 0);

    // And the overlay reads back what was recorded.
    assert_eq!(fx.mssa.defs.len(), 1);
    assert_eq!(fx.mssa.uses.len(), 1);
    assert_eq!(fx.mssa.uses[0].reaching_def, Some(fx.mssa.defs[0].def));
}

#[test]
fn test_memory_ssa_empty_function() {
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        b.return_(obj);
    });

    // No memory defs or uses in an empty function
    assert_eq!(fx.mssa.defs.len(), 0);
    assert_eq!(fx.mssa.uses.len(), 0);
    assert_eq!(fx.mssa.phis.len(), 0);
}

#[test]
fn test_memory_ssa_no_memory_ops() {
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        let sum = b.emit(Op::I32Add { left: obj, right: one, ty: Type::I32 { range: None }});
        b.return_(sum);
    });

    // Only arithmetic ops, no memory ops
    assert_eq!(fx.mssa.defs.len(), 0);
    assert_eq!(fx.mssa.uses.len(), 0);
    assert_eq!(fx.mssa.phis.len(), 0);
}

#[test]
fn test_memory_ssa_single_load_store() {
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        // Store to offset 8
        let val = b.emit(Op::ConstInt { value: 42, ty: Type::I32 { range: Some((42, 42)) }});
        b.emit(Op::Store { object: obj, offset: 8, value: val, ty: Type::I32 { range: None }});
        // Load from offset 8
        let loaded = b.emit(Op::Load { object: obj, offset: 8, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // One store (def), one load (use)
    assert_eq!(mssa.defs.len(), 1);
    assert_eq!(mssa.uses.len(), 1);
    assert_eq!(mssa.phis.len(), 0);

    // Check def info
    let def = &mssa.defs[0];
    assert_eq!(def.kind, DefKind::Store);
    assert_eq!(def.base, Some(VReg(0)));
    assert_eq!(def.offset, 8);

    // Check use info - should reach the store
    let use_ = &mssa.uses[0];
    assert_eq!(use_.reaching_def, Some(def.def));
    assert_eq!(use_.base, Some(VReg(0)));
    assert_eq!(use_.offset, 8);
    // The load and the store name the same location.
    assert!(same_location(use_.base, use_.offset, def.base, def.offset));
}

#[test]
fn test_memory_ssa_raw_dependence_load_after_store() {
    // RAW: Load after Store to same location
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let val1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val1, ty: Type::I32 { range: None }});
        let val2 = b.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val2, ty: Type::I32 { range: None }});
        let loaded = b.emit(Op::Load { object: obj, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // Two stores, one load
    assert_eq!(mssa.defs.len(), 2);
    assert_eq!(mssa.uses.len(), 1);

    // The load should reach the second store (most recent)
    let use_ = &mssa.uses[0];
    assert_eq!(use_.reaching_def, Some(mssa.defs[1].def));
    assert!(same_location(use_.base, use_.offset, mssa.defs[1].base, mssa.defs[1].offset));
}

#[test]
fn test_memory_ssa_waw_dependence_store_after_store() {
    // WAW: Store after Store to same location
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let val1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        b.emit(Op::Store { object: obj, offset: 16, value: val1, ty: Type::I32 { range: None }});
        let val2 = b.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) }});
        b.emit(Op::Store { object: obj, offset: 16, value: val2, ty: Type::I32 { range: None }});
        b.return_(obj);
    });

    let mssa = &fx.mssa;

    // Two stores to same location
    assert_eq!(mssa.defs.len(), 2);
    assert_eq!(mssa.uses.len(), 0);

    // Both are stores to same base+offset
    assert_eq!(mssa.defs[0].base, Some(VReg(0)));
    assert_eq!(mssa.defs[0].offset, 16);
    assert_eq!(mssa.defs[1].base, Some(VReg(0)));
    assert_eq!(mssa.defs[1].offset, 16);
    assert!(same_location(
        mssa.defs[0].base, mssa.defs[0].offset,
        mssa.defs[1].base, mssa.defs[1].offset,
    ));

    // The second store should be the current_def after the block
    assert_eq!(mssa.block_def[0], Some(mssa.defs[1].def));
}

#[test]
fn test_memory_ssa_war_dependence_store_after_load() {
    // WAR: Store after Load from same location
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let loaded = b.emit(Op::Load { object: obj, offset: 24, ty: Type::I32 { range: None }});
        let val = b.emit(Op::ConstInt { value: 99, ty: Type::I32 { range: Some((99, 99)) }});
        b.emit(Op::Store { object: obj, offset: 24, value: val, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // One load (use), one store (def)
    assert_eq!(mssa.defs.len(), 1);
    assert_eq!(mssa.uses.len(), 1);

    // The load should have no reaching def (first memory op in block)
    let use_ = &mssa.uses[0];
    assert_eq!(use_.reaching_def, None);

    // The store becomes the current def
    assert_eq!(mssa.block_def[0], Some(mssa.defs[0].def));
    // The load and the store name the same location.
    assert!(same_location(use_.base, use_.offset, mssa.defs[0].base, mssa.defs[0].offset));
}

#[test]
fn test_memory_ssa_call_as_barrier() {
    // Call should act as a memory barrier - conservative dependence
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let val1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        b.emit(Op::Store { object: obj, offset: 32, value: val1, ty: Type::I32 { range: None }});

        // Call - should create a memory def (barrier)
        let callee = b.emit(Op::ConstNull);
        b.emit(Op::Call { callee, args: vec![] });

        let loaded = b.emit(Op::Load { object: obj, offset: 32, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // Store + Call (as def) + Load
    assert_eq!(mssa.defs.len(), 2); // Store + Call
    assert_eq!(mssa.uses.len(), 1);

    // The call should be a DefKind::Call
    let call_def = mssa
        .defs
        .as_slice()
        .iter()
        .find(|d| d.kind == DefKind::Call)
        .cloned()
        .expect("call def");

    // The load should reach the call def (conservative - call may have modified memory)
    let use_ = &mssa.uses[0];
    assert_eq!(use_.reaching_def, Some(call_def.def));
    // A call records no base, so it aliases every location — which is exactly
    // why it is a usable barrier.
    assert_eq!(call_def.base, None);
    assert!(same_location(use_.base, use_.offset, call_def.base, call_def.offset));
}

#[test]
fn test_memory_ssa_alloc_creates_def() {
    // AllocObject and AllocArray should create memory defs
    let fx = build_fixture(|b| {
        let shape_id = ShapeId(1);
        b.emit(Op::AllocObject { shape: shape_id, field_count: 3 });
        let len = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: Some((10, 10)) }});
        b.emit(Op::AllocArray { elem_kind: ElemKind::PackedFloat64, length: len });
        b.return_(VReg(0));
    });

    let mssa = &fx.mssa;

    // Two allocations = two defs
    assert_eq!(mssa.defs.len(), 2);
    assert_eq!(mssa.uses.len(), 0);

    let alloc_defs: Vec<_> = mssa.defs.as_slice().iter().filter(|d| d.kind == DefKind::Alloc).collect();
    assert_eq!(alloc_defs.len(), 2);
    // An allocation defines fresh memory, so it carries no base: it is the
    // current memory state from that point on without naming a location.
    for def in alloc_defs {
        assert_eq!(def.base, None);
        assert_eq!(def.offset, 0);
    }
}

#[test]
fn test_memory_ssa_guard_creates_def() {
    // Guards should create memory defs (they may deopt and have side effects)
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let trap = TrapId(1);
        b.emit(Op::GuardNotNull { value: obj, trap });
        let loaded = b.emit(Op::Load { object: obj, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // Guard + Load
    assert_eq!(mssa.defs.len(), 1);
    assert_eq!(mssa.uses.len(), 1);

    let guard_def = &mssa.defs[0];
    assert_eq!(guard_def.kind, DefKind::Guard);

    // Load reaches the guard
    let use_ = &mssa.uses[0];
    assert_eq!(use_.reaching_def, Some(guard_def.def));
}

#[test]
fn test_memory_ssa_phi_at_join() {
    // Memory phi at control flow join
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let cond = b.emit(Op::ConstBool { value: true });

        let then_block = b.new_block(vec![]);
        let else_block = b.new_block(vec![]);
        let merge_block = b.new_block(vec![]);

        b.branch(cond, then_block, else_block);

        // Then block: store to offset 0
        b.set_current_block(then_block);
        let val1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val1, ty: Type::I32 { range: None }});
        b.jump(merge_block);

        // Else block: store to offset 0
        b.set_current_block(else_block);
        let val2 = b.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val2, ty: Type::I32 { range: None }});
        b.jump(merge_block);

        // Merge block: load from offset 0
        b.set_current_block(merge_block);
        let loaded = b.emit(Op::Load { object: obj, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // Two stores (one in each branch), one phi at merge, one load. The phi is
    // recorded in `phis` with its own `MemoryDef` id but has no entry in
    // `defs` — another quirk of the legacy builder.
    assert_eq!(mssa.defs.len(), 2); // the 2 branch stores
    assert_eq!(mssa.uses.len(), 1);
    assert_eq!(mssa.phis.len(), 1);

    // Check phi
    let phi = &mssa.phis[0];
    assert_eq!(phi.operands.len(), 2); // Two predecessors
    assert_eq!(phi.block, BId(3)); // the merge block

    // Every phi operand is one of the two branch stores, one per predecessor.
    let branch_stores: Vec<_> =
        mssa.defs.as_slice().iter().filter(|d| d.kind == DefKind::Store).collect();
    assert_eq!(branch_stores.len(), 2);
    for (pred, def) in &phi.operands {
        assert!(
            branch_stores.iter().any(|s| s.def == *def),
            "phi operand from {:?} must be a branch store",
            pred,
        );
    }

    // The join's memory state is the phi.
    assert_eq!(mssa.block_def[phi.block.0 as usize], Some(phi.result));

    // KNOWN LIMITATION of the legacy builder: phis are inserted in a post-pass,
    // after every block's ops have been visited, so a use *inside* the join
    // block is recorded against the pre-phi state (no reaching def) instead of
    // the phi. `pcssa::effects::MemorySsa` pre-allocates join phis and has no
    // such gap.
    let use_ = &mssa.uses[0];
    assert_eq!(use_.reaching_def, None);
    assert_eq!(use_.block, phi.block);
}

#[test]
fn test_memory_ssa_different_offsets_same_base() {
    // Different offsets of same base are different locations: the overlay
    // records (base, offset) per access so a consumer can tell them apart.
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let val1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val1, ty: Type::I32 { range: None }});
        let val2 = b.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) }});
        b.emit(Op::Store { object: obj, offset: 8, value: val2, ty: Type::I32 { range: None }});
        let loaded = b.emit(Op::Load { object: obj, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // Two stores to different offsets, one load from offset 0
    assert_eq!(mssa.defs.len(), 2);
    assert_eq!(mssa.uses.len(), 1);

    // The two stores are recorded as distinct locations of the same base.
    assert_eq!(mssa.defs[0].base, Some(VReg(0)));
    assert_eq!(mssa.defs[0].offset, 0);
    assert_eq!(mssa.defs[1].base, Some(VReg(0)));
    assert_eq!(mssa.defs[1].offset, 8);
    assert!(!same_location(
        mssa.defs[0].base, mssa.defs[0].offset,
        mssa.defs[1].base, mssa.defs[1].offset,
    ));

    // Load from offset 0 matches the store to offset 0, not the store to 8.
    let use_ = &mssa.uses[0];
    assert_eq!(use_.offset, 0);
    assert!(same_location(use_.base, use_.offset, mssa.defs[0].base, mssa.defs[0].offset));
    assert!(!same_location(use_.base, use_.offset, mssa.defs[1].base, mssa.defs[1].offset));

    // The reaching-def chain itself is monolithic — one "current memory" per
    // block rather than one per location — so the load reaches the most recent
    // store. A location-sensitive chain is what `pcssa::effects::MemorySsa`
    // provides (`Location::Field`).
    assert_eq!(use_.reaching_def, Some(mssa.defs[1].def));
}

#[test]
fn test_memory_ssa_different_bases() {
    // Different base objects are different locations.
    let fx = build_fixture(|b| {
        let obj1 = VReg(0);
        let obj2 = b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 2 });

        let val1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        b.emit(Op::Store { object: obj1, offset: 0, value: val1, ty: Type::I32 { range: None }});

        let val2 = b.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) }});
        b.emit(Op::Store { object: obj2, offset: 0, value: val2, ty: Type::I32 { range: None }});

        let loaded = b.emit(Op::Load { object: obj1, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // Alloc + 2 stores + 1 load
    assert_eq!(mssa.defs.len(), 3);
    assert_eq!(mssa.uses.len(), 1);

    let store_to_obj1 = mssa
        .defs
        .as_slice()
        .iter()
        .find(|d| d.base == Some(VReg(0)) && d.kind == DefKind::Store)
        .cloned()
        .expect("store to obj1");
    // The entry block has one parameter (`obj` = VReg(0)), so its first op —
    // the allocation — is VReg(1).
    let store_to_obj2 = mssa
        .defs
        .as_slice()
        .iter()
        .find(|d| d.base == Some(VReg(1)) && d.kind == DefKind::Store)
        .cloned()
        .expect("store to obj2");

    // The two stores name different bases, so they are different locations.
    assert!(!same_location(
        store_to_obj1.base, store_to_obj1.offset,
        store_to_obj2.base, store_to_obj2.offset,
    ));

    // The load's location is obj1's field: it aliases the store to obj1 and not
    // the store to obj2.
    let use_ = &mssa.uses[0];
    assert_eq!(use_.base, Some(VReg(0)));
    assert_eq!(use_.offset, 0);
    assert!(same_location(use_.base, use_.offset, store_to_obj1.base, store_to_obj1.offset));
    assert!(!same_location(use_.base, use_.offset, store_to_obj2.base, store_to_obj2.offset));

    // Monolithic chain (see `test_memory_ssa_different_offsets_same_base`): the
    // load reaches the most recent def, which is the store to obj2.
    assert_eq!(use_.reaching_def, Some(store_to_obj2.def));

    // The allocation is base-less, so it aliases every location.
    let alloc = mssa
        .defs
        .as_slice()
        .iter()
        .find(|d| d.kind == DefKind::Alloc)
        .expect("alloc def");
    assert_eq!(alloc.base, None);
    assert!(same_location(alloc.base, alloc.offset, use_.base, use_.offset));
}

#[test]
fn test_memory_ssa_load_elem_store_elem() {
    // KNOWN GAP: `LoadElem`/`StoreElem` — element accesses whose index is a
    // value — are not matched by the legacy builder's `process_op`, so they
    // contribute no defs and no uses. This test pins that gap so it stays
    // visible; element locations are modelled by
    // `pcssa::effects::Location::Elements` instead.
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let idx = b.emit(Op::ConstInt { value: 5, ty: Type::I32 { range: Some((5, 5)) }});
        let val = b.emit(Op::ConstInt { value: 42, ty: Type::I32 { range: Some((42, 42)) }});
        b.emit(Op::StoreElem { object: obj, index: idx, offset: 0, value: val, ty: Type::I32 { range: None }});
        let loaded = b.emit(Op::LoadElem { object: obj, index: idx, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    assert_eq!(fx.mssa.defs.len(), 0, "StoreElem is not tracked by the legacy overlay");
    assert_eq!(fx.mssa.uses.len(), 0, "LoadElem is not tracked by the legacy overlay");

    // The equivalent the legacy overlay *does* model: a fixed-offset load/store
    // pair on the same object, tracked as one def and one use.
    let fixed = build_fixture(|b| {
        let obj = VReg(0);
        let val = b.emit(Op::ConstInt { value: 42, ty: Type::I32 { range: Some((42, 42)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val, ty: Type::I32 { range: None }});
        let loaded = b.emit(Op::Load { object: obj, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    assert_eq!(fixed.mssa.defs.len(), 1);
    assert_eq!(fixed.mssa.uses.len(), 1);
    let def = &fixed.mssa.defs[0];
    assert_eq!(def.kind, DefKind::Store);
    assert_eq!(def.base, Some(VReg(0)));
    let use_ = &fixed.mssa.uses[0];
    assert_eq!(use_.reaching_def, Some(def.def));
    assert_eq!(use_.base, Some(VReg(0)));
    assert!(same_location(use_.base, use_.offset, def.base, def.offset));
}

#[test]
fn test_memory_ssa_multiple_blocks_sequential() {
    // Sequential blocks without branching
    let fx = build_fixture(|b| {
        let obj = VReg(0);

        // Block 0 (entry): store
        let val1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val1, ty: Type::I32 { range: None }});

        let block1 = b.new_block(vec![]);
        b.jump(block1);

        // Block 1: store
        b.set_current_block(block1);
        let val2 = b.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val2, ty: Type::I32 { range: None }});

        let block2 = b.new_block(vec![]);
        b.jump(block2);

        // Block 2: load
        b.set_current_block(block2);
        let loaded = b.emit(Op::Load { object: obj, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // 2 stores + 1 load
    assert_eq!(mssa.defs.len(), 2);
    assert_eq!(mssa.uses.len(), 1);

    // Load should reach the last store (in block 1), carried across the edge
    // from block 1's exit state.
    let use_ = &mssa.uses[0];
    assert_eq!(use_.reaching_def, Some(mssa.defs[1].def));
    assert_eq!(mssa.block_def[1], Some(mssa.defs[1].def));
    assert_eq!(mssa.block_def[2], Some(mssa.defs[1].def));
}

#[test]
fn test_memory_ssa_loop_header_phi() {
    // A loop header with two predecessors (the entry edge and the back edge)
    // gets a memory phi — but only when *both* edges carry a def, so the entry
    // block stores before jumping into the loop.
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let limit = b.emit(Op::ConstInt { value: 10, ty: Type::I32 { range: Some((10, 10)) }});
        let seed = b.emit(Op::ConstInt { value: 0, ty: Type::I32 { range: Some((0, 0)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: seed, ty: Type::I32 { range: None }});

        // Loop header
        let header = b.new_block(vec![]);
        b.jump(header);

        b.set_current_block(header);
        // Load from memory in loop
        let loaded = b.emit(Op::Load { object: obj, offset: 0, ty: Type::I32 { range: None }});

        // Increment and store
        let one = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        let inc = b.emit(Op::I32Add { left: loaded, right: one, ty: Type::I32 { range: None }});
        b.emit(Op::Store { object: obj, offset: 0, value: inc, ty: Type::I32 { range: None }});

        // Loop condition
        let cond = b.emit(Op::I32Lt { left: inc, right: limit });
        let exit = b.new_block(vec![]);
        b.branch(cond, header, exit);

        b.set_current_block(exit);
        b.return_(obj);
    });

    let mssa = &fx.mssa;

    // Entry store + loop-body store in `defs`, plus one phi at the header (the
    // phi is recorded in `phis` only — see the join test).
    assert_eq!(mssa.phis.len(), 1);
    assert_eq!(mssa.defs.len(), 2);

    let phi = &mssa.phis[0];
    assert_eq!(phi.block, BId(1), "the phi belongs to the loop header");
    assert_eq!(phi.operands.len(), 2, "entry edge + back edge");

    // One operand per predecessor edge: the entry store and the body store.
    let stores: Vec<_> = mssa.defs.as_slice().iter().filter(|d| d.kind == DefKind::Store).collect();
    assert_eq!(stores.len(), 2);
    for (pred, def) in &phi.operands {
        assert!(
            stores.iter().any(|s| s.def == *def),
            "phi operand from {:?} must be a loop store",
            pred,
        );
    }

    // The header's memory state is the phi; the exit block still inherits the
    // body store, because phis are installed after the blocks are visited.
    assert_eq!(mssa.block_def[phi.block.0 as usize], Some(phi.result));
    assert_eq!(mssa.block_def[2], Some(stores[1].def));

    // The loop-body load is visited before the phi exists (see the join test).
    let loads: Vec<_> = mssa.uses.as_slice().iter().collect();
    assert_eq!(loads.len(), 1);
    assert_eq!(loads[0].block, BId(1));
    assert_eq!(loads[0].reaching_def, None);
}

#[test]
fn test_memory_ssa_def_kind_classification() {
    // Verify all DefKind variants are created correctly
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let trap = TrapId(1);

        // Store
        let val = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val, ty: Type::I32 { range: None }});

        // Alloc
        b.emit(Op::AllocObject { shape: ShapeId(1), field_count: 1 });

        // Call
        let callee = b.emit(Op::ConstNull);
        b.emit(Op::Call { callee, args: vec![] });

        // Guard
        b.emit(Op::GuardNotNull { value: obj, trap });

        b.return_(obj);
    });

    let mssa = &fx.mssa;

    let kinds: Vec<_> = mssa.defs.as_slice().iter().map(|d| d.kind).collect();
    assert!(kinds.contains(&DefKind::Store));
    assert!(kinds.contains(&DefKind::Alloc));
    assert!(kinds.contains(&DefKind::Call));
    assert!(kinds.contains(&DefKind::Guard));
    assert_eq!(kinds.len(), 4);
}

#[test]
fn test_memory_ssa_reaching_def_chain() {
    // Verify reaching_def forms a proper chain
    let fx = build_fixture(|b| {
        let obj = VReg(0);

        let val1 = b.emit(Op::ConstInt { value: 1, ty: Type::I32 { range: Some((1, 1)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val1, ty: Type::I32 { range: None }});

        let val2 = b.emit(Op::ConstInt { value: 2, ty: Type::I32 { range: Some((2, 2)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val2, ty: Type::I32 { range: None }});

        let val3 = b.emit(Op::ConstInt { value: 3, ty: Type::I32 { range: Some((3, 3)) }});
        b.emit(Op::Store { object: obj, offset: 0, value: val3, ty: Type::I32 { range: None }});

        let loaded = b.emit(Op::Load { object: obj, offset: 0, ty: Type::I32 { range: None }});
        b.return_(loaded);
    });

    let mssa = &fx.mssa;

    // 3 stores, 1 load
    assert_eq!(mssa.defs.len(), 3);
    assert_eq!(mssa.uses.len(), 1);

    // Load reaches the last store
    let use_ = &mssa.uses[0];
    assert_eq!(use_.reaching_def, Some(mssa.defs[2].def));

    // block_def should be the last store
    assert_eq!(mssa.block_def[0], Some(mssa.defs[2].def));

    // Def ids are handed out in visit order, so the chain is 1 -> 2 -> 3.
    assert_eq!(mssa.defs[0].def.0, 1);
    assert_eq!(mssa.defs[1].def.0, 2);
    assert_eq!(mssa.defs[2].def.0, 3);
}

#[test]
fn test_memory_ssa_array_length_no_memory_effect() {
    // ArrayLength should not create memory defs/uses
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let len = b.emit(Op::ArrayLength { array: obj });
        b.return_(len);
    });

    // ArrayLength is a pure read of array metadata, not a memory op in our model
    assert_eq!(fx.mssa.defs.len(), 0);
    assert_eq!(fx.mssa.uses.len(), 0);
}

#[test]
fn test_memory_ssa_print_no_memory_effect() {
    // Print should not create memory defs/uses
    let fx = build_fixture(|b| {
        let obj = VReg(0);
        let val = b.emit(Op::ConstInt { value: 42, ty: Type::I32 { range: Some((42, 42)) }});
        b.emit(Op::Print { value: val });
        b.return_(obj);
    });

    // Print is a side-effecting operation but not a memory op in our model
    assert_eq!(fx.mssa.defs.len(), 0);
    assert_eq!(fx.mssa.uses.len(), 0);
}
