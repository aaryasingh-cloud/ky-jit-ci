//! Round 56 native-entry ownership bridge for the existing register JX-VM.
//!
//! This is a *pre-entry* safepoint root set, not an alternative heap, VM, or
//! a source of post-native machine values. Metal must still produce actual
//! final register/stack values and a complete V2 continuation record.
//!
//! Ordinary VM objects have one physical GcHeap owner. Other object families
//! remain legacy, so each entry ALWAYS retains its semantic CanonicalRoot
//! even if no native GcHandle exists. Never cast one receipt into the other.
//! A VM semantic compaction rebuilds GcHeap; rebind physical aliases from
//! CanonicalRoot after such compaction and before native code uses them.
use crate::gc::generational::GcHandle;
use crate::reference::interpreter::{ObjectRef, Value};
use crate::runtime::value::{CanonicalRoot, Heap};
use crate::vm::interpreter::Frame;
use std::collections::{HashMap, HashSet};

fn reject(reason: &str) -> String {
    format!("native-to-VM physical root bridge rejected: {reason}")
}

#[derive(Debug, Clone, Copy)]
struct PinnedEntry {
    semantic: CanonicalRoot,
    physical: Option<GcHandle>,
}

/// Owns both classes of root receipt during a supported native entry.
///
/// A caller must call `release` when native execution completes or is
/// declined. There is deliberately no unsafe Drop pointer back into Heap.
#[must_use = "Strong semantic and native root receipts must be explicitly released"]
#[derive(Debug)]
pub struct NativeVmRootSet {
    heap_owner: u64,
    epoch: u64,
    entries: Vec<PinnedEntry>,
}

impl NativeVmRootSet {
    /// Pin every object reference found in all caller frames and all declared
    /// hidden values. Must execute *before* entering native code, never after
    /// native execution as a substitute for the producer's missing roots.
    ///
    /// Hidden values include realm/global/intrinsic roots, pending finally
    /// values and any suspended/async records not already in a Frame. The
    /// caller is responsible for supplying them; their omission is not proof
    /// that compiled state is complete.
    pub fn pin_before_native(
        heap: &mut Heap,
        frames: &[Frame],
        hidden: &[Value],
    ) -> Result<Self, String> {
        let mut refs: HashSet<usize> = HashSet::new();
        for frame in frames {
            refs.extend(frame.gc_roots().into_iter().map(|r| r.0));
        }
        for value in hidden {
            value.visit_object_refs(&mut |r| {
                refs.insert(r.0);
            });
        }
        let roots: Vec<ObjectRef> = refs.into_iter().map(ObjectRef).collect();
        Self::pin_object_roots(heap, &roots)
    }

    /// Shared backend-neutral safepoint entry for the exact VM GC root
    /// census. This is the only root-pinning implementation; individual
    /// Frame+hidden entry points delegate here.
    pub(crate) fn pin_object_roots(
        heap: &mut Heap,
        roots: &[ObjectRef],
    ) -> Result<Self, String> {
        let mut sorted: Vec<usize> = roots.iter().map(|r| r.0).collect();
        sorted.sort_unstable();
        sorted.dedup();
        let mut pinned = Self {
            heap_owner: heap.owner_id(),
            epoch: heap.relocation_epoch(),
            entries: Vec::with_capacity(sorted.len()),
        };
        for idx in sorted {
            let obj = ObjectRef(idx);
            let Some(semantic) = heap.pin_root(obj) else {
                // Roll back all already allocated receipts on partial failure.
                let _ = pinned.release_inner(heap);
                return Err(reject("invalid object before native-entry safepoint"));
            };
            let physical = heap.pin_physical_from_canonical_root(semantic);
            pinned.entries.push(PinnedEntry { semantic, physical });
        }
        Ok(pinned)
    }

    /// The exact semantic receipts to carry into the existing NativeVmExit.
    /// ObjectRef indexes are re-resolved from roots after each semantic GC.
    pub fn semantic_receipts(&self, heap: &Heap) -> Result<Vec<(ObjectRef, CanonicalRoot)>, String> {
        if heap.owner_id() != self.heap_owner {
            return Err(reject("foreign semantic heap owner"));
        }
        self.entries
            .iter()
            .map(|entry| {
                let obj = heap.resolve_root(entry.semantic)
                    .ok_or_else(|| reject("stale semantic receipt"))?;
                Ok((obj, entry.semantic))
            })
            .collect()
    }

    /// The *actual root tokens* issued before native entry, including aliases
    /// reacquired after semantic compaction. A valid JX-Metal V2 producer must
    /// report these exact tokens, not independently created shadow handles.
    pub fn physical_receipts(&self) -> Vec<(CanonicalRoot, GcHandle)> {
        self.entries.iter().filter_map(|entry| {
            entry.physical.map(|handle| (entry.semantic, handle))
        }).collect()
    }

    /// Validate both ownership layers and exact object identity without
    /// exposing physical addresses. A new temporary alias is released on
    /// every path, so validation does not leak native roots.
    pub fn validate(&self, heap: &mut Heap) -> Result<(), String> {
        if heap.owner_id() != self.heap_owner || heap.relocation_epoch() != self.epoch {
            return Err(reject("foreign owner or stale moving-GC epoch; rebind required"));
        }
        for entry in &self.entries {
            let obj = heap.resolve_root(entry.semantic)
                .ok_or_else(|| reject("stale or released semantic receipt"))?;
            let current = heap.pin_physical_from_canonical_root(entry.semantic);
            let matches = match (entry.physical, current) {
                (None, None) => true,
                (Some(old), Some(check)) => {
                    let Some(native) = heap.native_physical_heap_mut() else {
                        return Err(reject("missing physical owner"));
                    };
                    let left = native.resolve_native_handle(old);
                    let right = native.resolve_native_handle(check);
                    let same = left.is_some() && left == right;
                    let released = native.release_native_handle(check);
                    if !released {
                        return Err(reject("temporary native handle release failed"));
                    }
                    same
                }
                (None, Some(check)) => {
                    if let Some(native) = heap.native_physical_heap_mut() {
                        let _ = native.release_native_handle(check);
                    }
                    false
                }
                (Some(_), None) => false,
            };
            if !matches {
                return Err(reject("physical handle is stale, foreign or belongs to another object"));
            }
            if obj.0 >= heap.object_count() {
                return Err(reject("semantic root resolves outside the heap"));
            }
        }
        Ok(())
    }

    /// Verify all explicit producer root tokens and exact coverage. This
    /// checks membership, ownership and identity; it does *not* certify that
    /// Metal's machine stack map or every hidden JS root is complete.
    pub fn validate_producer_roots(
        &self,
        heap: &mut Heap,
        reported_semantic: &[(ObjectRef, CanonicalRoot)],
        reported_physical: &[(CanonicalRoot, GcHandle)],
    ) -> Result<(), String> {
        self.validate(heap)?;
        let expected_sem: HashMap<_, _> = self.semantic_receipts(heap)?
            .into_iter().map(|(obj, root)| (root, obj)).collect();
        let expected_phy: HashMap<_, _> = self.physical_receipts().into_iter().collect();
        if reported_semantic.len() != expected_sem.len()
            || reported_physical.len() != expected_phy.len()
        {
            return Err(reject("producer omitted or added root receipts"));
        }
        let mut seen_sem = HashSet::new();
        for (obj, root) in reported_semantic {
            if !seen_sem.insert(*root) || expected_sem.get(root) != Some(obj) {
                return Err(reject("producer canonical root or object identity mismatch"));
            }
        }
        let mut seen_phy = HashSet::new();
        for (root, handle) in reported_physical {
            if !seen_phy.insert(*root) || expected_phy.get(root) != Some(handle) {
                return Err(reject("producer physical handle token mismatch"));
            }
        }
        Ok(())
    }

    /// Revalidate strong native aliases after VM *semantic* compaction.
    ///
    /// The current VM owns one persistent physical GcHeap: semantic GC
    /// relocates ObjectRef indices but retains the GcHeap and its live
    /// generational handles. Consequently the original physical alias MUST
    /// survive and continue naming the SAME payload as the canonical root.
    /// An epoch change invalidates all unguarded ObjectRef indices but does
    /// not invalidate a live GcHandle. Never treat a new handle as proof that
    /// a lost/stale old alias was ours, or silently replace it.
    pub fn rebind_after_semantic_gc(&mut self, heap: &mut Heap) -> Result<(), String> {
        if heap.owner_id() != self.heap_owner {
            return Err(reject("cannot rebind a foreign semantic heap"));
        }
        if heap.relocation_epoch() == self.epoch {
            return self.validate(heap);
        }
        for entry in &self.entries {
            let obj = heap.resolve_root(entry.semantic)
                .ok_or_else(|| reject("canonical root died during compaction"))?;
            if obj.0 >= heap.object_count() {
                return Err(reject("remapped object index out of bounds"));
            }
            let check = heap.pin_physical_from_canonical_root(entry.semantic);
            let identical = match (entry.physical,check) {
                (None,None) => true,
                (Some(old),Some(current)) => {
                    let native = heap.native_physical_heap_mut()
                        .ok_or_else(|| reject("missing persistent physical owner"))?;
                    let original = native.resolve_native_handle(old);
                    let actual = native.resolve_native_handle(current);
                    let matches = original.is_some() && original==actual;
                    if !native.release_native_handle(current) {
                        return Err(reject("failed to release temporary physical validation alias"));
                    }
                    matches
                },
                (None,Some(current)) => {
                    if let Some(native)=heap.native_physical_heap_mut() {
                        let _=native.release_native_handle(current);
                    }
                    false
                },
                (Some(_),None) => false,
            };
            if !identical {
                return Err(reject("physical alias lost or changed owner during semantic GC"));
            }
        }
        self.epoch = heap.relocation_epoch();
        self.validate(heap)
    }

    fn release_inner(&mut self, heap: &mut Heap) -> Result<(), String> {
        if heap.owner_id() != self.heap_owner {
            return Err(reject("cannot release receipts through a foreign heap"));
        }
        let mut all_released = true;
        for entry in self.entries.drain(..) {
            // The physical heap now survives VM semantic compaction. A live
            // generational alias must be released even when the ObjectRef
            // epoch has changed. GcHandle generation/owner validation in the
            // physical heap prevents stale aliases from releasing replacements.
            if let Some(physical) = entry.physical {
                all_released &= heap.native_physical_heap_mut()
                    .is_some_and(|owner| owner.release_native_handle(physical));
            }
            all_released &= heap.release_root(entry.semantic);
        }
        if all_released { Ok(()) } else {
            Err(reject("root release had stale or unowned receipts"))
        }
    }

    /// Explicitly relinquish ALL strong tokens after the native region exits,
    /// aborts, or its V2 record is declined. Consumes self to prevent replay.
    pub fn release(mut self, heap: &mut Heap) -> Result<(), String> {
        self.release_inner(heap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::ElemKind;
    use crate::vm::bytecode::Pc;
    use crate::vm::interpreter::Interpreter;

    fn frame_with(value: Value, hidden: Value) -> Frame {
        Frame {
            func: 0,
            regs: vec![value.clone()],
            pc: Pc::new(0, 0),
            handlers: vec![],
            pending: Some(hidden.clone()),
            this_val: value.clone(),
            env: Some(hidden.clone()),
            ctor_this: Some(value.clone()),
            self_closure: Some(value.clone()),
            yields: vec![hidden.clone()],
            args: vec![value.clone()],
            ctor_class: Some(hidden.clone()),
            new_target_override: Some(value.clone()),
            super_initialized: false,
            is_super_ctor_call: false,
            env_stack: vec![Some(hidden.clone())],
            tpk_obj: Some(value.clone()),
            tpk_stage: Some(0),
            pending_mcall: Some((0, value, vec![hidden.clone()])),
            pending_iter_proto: None,
            pending_collection: vec![],
            pending_reflect: vec![],
            is_iter_close: false,
            iter_close_throwing: false,
            ret_promise: None,
            gen_obj: Some(hidden),
            is_gen_resume: false,
            gen_start: false,
        }
    }

    #[test]
    fn round56_frame_hidden_and_legacy_roots_are_pinned_without_duplicate_aliases() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let ordinary = vm.heap.allocate(shape, 1);
        let hidden = vm.heap.allocate(shape, 0);
        let array_shape = vm.heap.create_shape(
            "Array".into(), vec![], vec![], 0, ElemKind::PackedObject,
        );
        let legacy = vm.heap.allocate(array_shape, 1);
        vm.heap.get_mut(ordinary).fields[0] = Value::Object(hidden);
        let f = frame_with(Value::Object(ordinary), Value::Object(hidden));
        let mut set = NativeVmRootSet::pin_before_native(
            &mut vm.heap, &[f], &[Value::Object(legacy), Value::Object(hidden)],
        ).expect("pre-native frame and hidden state must be rooted");
        assert_eq!(vm.heap.active_root_count(), 3);
        assert_eq!(set.semantic_receipts(&vm.heap).unwrap().len(), 3);
        assert_eq!(set.physical_receipts().len(), 2, "legacy family cannot be cast to a physical handle");
        let semantic = set.semantic_receipts(&vm.heap).unwrap();
        let physical = set.physical_receipts();
        set.validate_producer_roots(&mut vm.heap, &semantic, &physical)
            .expect("only the exact producer tokens are acceptable");
        let ptr = vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(physical[0].1).unwrap();
        vm.heap.native_physical_heap_mut().unwrap().collect_nursery();
        let moved = vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(physical[0].1).unwrap();
        assert_ne!(ptr, moved, "real native nursery evacuation must relocate ordinary object");
        set.validate(&mut vm.heap).expect("native relocation preserves strong physical handles");
        set.release(&mut vm.heap).unwrap();
        assert_eq!(vm.heap.active_root_count(), 0);
        assert!(vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(physical[0].1).is_none());
    }

    #[test]
    fn round56_semantic_compaction_rebinds_physical_root_and_traces_out_of_line_values() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        for _ in 0..340 {
            vm.heap.allocate(shape, 0);
        }
        let child = vm.heap.allocate(shape, 1);
        vm.heap.get_mut(child).fields[0] =
            Value::Float(f64::from_bits(0x7ff8_0000_0000_0015));
        let root_object = vm.heap.allocate(shape, 2);
        vm.heap.get_mut(root_object).fields[0] = Value::Object(child);
        vm.heap.get_mut(root_object).fields[1] = Value::Number(-0.0);
        let frame = frame_with(Value::Object(root_object), Value::Undefined);
        let mut roots =
            NativeVmRootSet::pin_before_native(&mut vm.heap, &[frame], &[]).unwrap();
        let before_epoch = vm.heap.relocation_epoch();
        let old_physical = roots.physical_receipts()[0].1;
        let stats = vm.collect_garbage(&[]);
        assert!(stats.compacted, "large dead prefix must compact the VM heap");
        assert_ne!(vm.heap.relocation_epoch(), before_epoch);
        assert!(roots.validate(&mut vm.heap).unwrap_err().contains("epoch"));
        assert!(vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(old_physical).is_some(),
            "semantic compaction retains canonical native physical owner");
        roots.rebind_after_semantic_gc(&mut vm.heap)
            .expect("semantic root must give a fresh physical alias");
        let current = roots.semantic_receipts(&vm.heap).unwrap()[0].0;
        let Value::Object(remapped_child) = vm.heap.get(current).fields[0] else {
            panic!("dynamic Value reference lost from out-of-line property graph")
        };
        let Value::Float(nan) = vm.heap.get(remapped_child).fields[0] else {
            panic!("child NaN field lost across semantic compaction")
        };
        assert_eq!(nan.to_bits(), 0x7ff8_0000_0000_0015);
        let Value::Number(zero) = vm.heap.get(current).fields[1] else {
            panic!("root negative zero field lost")
        };
        assert_eq!(zero.to_bits(), (-0.0_f64).to_bits());
        roots.validate(&mut vm.heap).unwrap();
        let fresh_handle = roots.physical_receipts()[0].1;
        assert_eq!(fresh_handle, old_physical,
            "rebound semantic indices retain the same strong physical root");
        assert!(vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(fresh_handle).is_some());
        roots.release(&mut vm.heap).unwrap();
        assert!(vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(fresh_handle).is_none());
        assert_eq!(vm.heap.active_root_count(), 0);
    }

    #[test]
    fn stale_semantic_epoch_release_relinquishes_retained_physical_alias() {
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        for _ in 0..340 {vm.heap.allocate(shape,0);}
        let object=vm.heap.allocate(shape,0);
        let frame=frame_with(Value::Object(object),Value::Undefined);
        let roots=NativeVmRootSet::pin_before_native(&mut vm.heap,&[frame],&[]).unwrap();
        let old=roots.physical_receipts()[0].1;
        assert!(vm.collect_garbage(&[]).compacted);
        assert!(vm.heap.native_physical_heap().unwrap().resolve_native_handle(old).is_some());
        // Release is legal across a semantic move: the strong physical alias
        // belongs to the same owner and must never be leaked.
        roots.release(&mut vm.heap).unwrap();
        assert!(vm.heap.native_physical_heap().unwrap().resolve_native_handle(old).is_none());
        assert_eq!(vm.heap.active_root_count(),0);
    }

    #[test]
    fn round56_producer_root_coverage_rejects_substitution_duplicates_and_omission() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let first = vm.heap.allocate(shape, 0);
        let second = vm.heap.allocate(shape, 0);
        let frame = frame_with(Value::Object(first), Value::Object(second));
        let roots = NativeVmRootSet::pin_before_native(&mut vm.heap, &[frame], &[])
            .unwrap();
        let sem = roots.semantic_receipts(&vm.heap).unwrap();
        let phy = roots.physical_receipts();
        assert_eq!(phy.len(), 2);
        roots.validate_producer_roots(&mut vm.heap, &sem, &phy).unwrap();
        let mut wrong_phy = phy.clone();
        wrong_phy[0].1 = phy[1].1;
        assert!(roots.validate_producer_roots(&mut vm.heap, &sem, &wrong_phy).is_err());
        let mut wrong_sem = sem.clone();
        wrong_sem[0].0 = second;
        assert!(roots.validate_producer_roots(&mut vm.heap, &wrong_sem, &phy).is_err());
        let mut duplicate = sem.clone();
        duplicate[1] = duplicate[0];
        assert!(roots.validate_producer_roots(&mut vm.heap, &duplicate, &phy).is_err());
        assert!(roots.validate_producer_roots(&mut vm.heap, &sem[..1], &phy).is_err());

        let mut outsider = Interpreter::new();
        let foreign_shape = outsider.object_shape();
        let foreign = outsider.heap.allocate(foreign_shape, 0);
        let alien = outsider.heap.pin_physical_root(foreign).unwrap();
        wrong_phy[0].1 = alien;
        assert!(roots.validate_producer_roots(&mut vm.heap, &sem, &wrong_phy).is_err());
        assert!(outsider.heap.native_physical_heap_mut().unwrap()
            .release_native_handle(alien), "foreign native handle stays with its owner");
        roots.release(&mut vm.heap).unwrap();
        assert_eq!(vm.heap.active_root_count(), 0);
    }

    #[test]
    fn round56_partial_pre_entry_failure_rolls_back_issued_root_receipts() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let valid = vm.heap.allocate(shape, 0);
        let frame = frame_with(Value::Object(valid), Value::Object(ObjectRef(usize::MAX)));
        assert!(NativeVmRootSet::pin_before_native(&mut vm.heap, &[frame], &[])
            .unwrap_err().contains("invalid object"));
        assert_eq!(vm.heap.active_root_count(), 0);
    }

    #[test]
    fn round56_interpreter_native_entry_uses_full_gc_root_census_including_realms() {
        use std::collections::BTreeSet;
        // `RealmRecord`'s tables are FxHash-keyed; the std alias would build
        // a RandomState map and fail to type-check here.
        use crate::vm::fast_hash::FxHashMap as HashMap;
        use crate::vm::realms::RealmRecord;

        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        for _ in 0..340 {
            vm.heap.allocate(shape, 0);
        }
        let frame_obj = vm.heap.allocate(shape, 0);
        let global = vm.heap.allocate(shape, 0);
        let realm_global = vm.heap.allocate(shape, 0);
        let realm_proto = vm.heap.allocate(shape, 0);
        let exceptional = vm.heap.allocate(shape, 0);
        vm.frames.push(frame_with(Value::Object(frame_obj), Value::Undefined));
        vm.global_env = Some(Value::Object(global));
        vm.uncaught = Some(Value::Object(exceptional));
        vm.realms.push(RealmRecord {
            id: 0,
            global: Value::Object(realm_global),
            global_lexical: None,
            intrinsic_prototypes: [("RegExp".to_string(), realm_proto)].into_iter().collect(),
            intrinsic_constructors: [
                ("RegExp".to_string(), Value::Object(realm_proto)),
            ].into_iter().collect(),
            guest_functions: std::collections::HashSet::new(),
            // Test-only foreign realm fixture: ShadowRealm owns no exports.
            shadowrealm: Default::default(),
        });

        let mut pinned = vm.pin_all_roots_before_native().unwrap();
        let root_set: BTreeSet<usize> = pinned.semantic_receipts(&vm.heap).unwrap()
            .iter().map(|(obj, _)| obj.0).collect();
        let expected: BTreeSet<usize> =
            [frame_obj, global, realm_global, realm_proto, exceptional]
                .into_iter().map(|o| o.0).collect();
        assert_eq!(root_set, expected, "exact same native-entry roots as the shared VM collector");
        assert_eq!(pinned.physical_receipts().len(), expected.len());
        pinned.validate(&mut vm.heap).unwrap();
        let stats = vm.collect_garbage(&[]);
        assert!(stats.compacted);
        pinned.rebind_after_semantic_gc(&mut vm.heap).unwrap();
        pinned.validate(&mut vm.heap).unwrap();
        assert_eq!(pinned.semantic_receipts(&vm.heap).unwrap().len(), expected.len());
        pinned.release(&mut vm.heap).unwrap();
        assert_eq!(vm.heap.active_root_count(), 0);
    }

    #[test]
    fn round56_stale_semantic_token_cannot_resurrect_after_generation_reuse() {
        let mut vm = Interpreter::new();
        let shape = vm.object_shape();
        let object = vm.heap.allocate(shape, 0);
        let frame = frame_with(Value::Object(object), Value::Undefined);
        let roots = NativeVmRootSet::pin_before_native(&mut vm.heap, &[frame], &[])
            .unwrap();
        let semantic = roots.semantic_receipts(&vm.heap).unwrap()[0].1;
        let physical = roots.physical_receipts()[0].1;
        assert!(vm.heap.release_root(semantic));
        let next = vm.heap.pin_root(object).unwrap();
        assert_ne!(next, semantic, "reused slot must have a newer generation");
        assert!(roots.validate(&mut vm.heap).unwrap_err().contains("stale"));
        assert!(roots.release(&mut vm.heap).is_err());
        assert!(vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(physical).is_none(), "rejected state still releases native alias");
        assert!(vm.heap.release_root(next));
        assert_eq!(vm.heap.active_root_count(), 0);
    }


    #[test]
    fn round57_native_gc_bridge_traces_dynamic_value_vec_children_before_physical_move() {
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        let parent=vm.heap.allocate(shape,1);
        let child=vm.heap.allocate(shape,1);
        vm.heap.get_mut(parent).fields[0]=Value::Object(child);
        vm.heap.get_mut(child).fields[0]=Value::Int(377);
        let owner=vm.heap.pin_root(parent).unwrap();
        let parent_alias=vm.heap.pin_physical_root(parent).unwrap();
        let child_alias=vm.heap.pin_physical_root(child).unwrap();
        let parent_before=vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(parent_alias).unwrap();
        let child_before=vm.heap.native_physical_heap().unwrap()
            .resolve_native_handle(child_alias).unwrap();

        let graph=vm.pin_native_gc_graph_for_safepoint(&[owner]).unwrap();
        assert_eq!(graph.len(),2,
            "the VM's semantic tracer must expose BOTH native physical objects");
        vm.heap.native_physical_heap_mut().unwrap().collect_nursery();
        let native=vm.heap.native_physical_heap().unwrap();
        let parent_after=native.resolve_native_handle(parent_alias).unwrap();
        let child_after=native.resolve_native_handle(child_alias).unwrap();
        assert_ne!(parent_before,parent_after,"parent really moved");
        assert_ne!(child_before,child_after,"out-of-line Vec<Value> child really moved");
        assert_eq!(vm.heap.get(parent).fields[0],Value::Object(child));
        assert_eq!(vm.heap.get(child).fields[0],Value::Int(377));
        for pin in graph {
            assert!(vm.heap.native_physical_heap_mut().unwrap().release_native_handle(pin));
        }
        assert!(vm.heap.native_physical_heap_mut().unwrap().release_native_handle(parent_alias));
        assert!(vm.heap.native_physical_heap_mut().unwrap().release_native_handle(child_alias));
        assert!(vm.heap.release_root(owner));
        assert_eq!(vm.heap.active_root_count(),0);
    }

    #[test]
    fn round57_native_gc_bridge_uses_vm_hidden_and_realm_roots_not_only_compiled_registers() {
        let mut vm=Interpreter::new();
        let shape=vm.object_shape();
        let compiled=vm.heap.allocate(shape,1);
        let via_global=vm.heap.allocate(shape,1);
        let via_child=vm.heap.allocate(shape,0);
        vm.heap.get_mut(via_global).fields[0]=Value::Object(via_child);
        vm.global_env=Some(Value::Object(via_global));
        let strong=vm.heap.pin_root(compiled).unwrap();
        let owned=vm.pin_native_gc_graph_for_safepoint(&[strong]).unwrap();
        assert_eq!(owned.len(),3,
            "native collector must pin ordinary children from all current VM roots");
        let (held,before): (Vec<_>,Vec<_>)={
            let native=vm.heap.native_physical_heap().unwrap();
            (owned.clone(),owned.iter()
                .map(|h|native.resolve_native_handle(*h).unwrap()).collect())
        };
        vm.heap.native_physical_heap_mut().unwrap().collect_nursery();
        for (h,prior) in held.iter().zip(&before) {
            assert_ne!(vm.heap.native_physical_heap().unwrap()
                .resolve_native_handle(*h).unwrap(),*prior);
        }
        assert_eq!(vm.heap.get(via_global).fields[0],Value::Object(via_child));
        for pin in owned {
            assert!(vm.heap.native_physical_heap_mut().unwrap().release_native_handle(pin));
        }
        assert!(vm.heap.release_root(strong));
        assert_eq!(vm.heap.active_root_count(),0);
    }

    #[test]
    fn round57_native_gc_bridge_refuses_foreign_canonical_root_before_collection() {
        let mut owner=Interpreter::new();
        let shape=owner.object_shape();
        let obj=owner.heap.allocate(shape,0);
        let token=owner.heap.pin_root(obj).unwrap();
        let mut alien=Interpreter::new();
        assert!(alien.pin_native_gc_graph_for_safepoint(&[token])
            .unwrap_err().contains("foreign"));
        assert_eq!(alien.heap.active_root_count(),0);
        assert!(owner.heap.release_root(token));
    }
}
