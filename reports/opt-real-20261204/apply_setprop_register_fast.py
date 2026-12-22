#!/usr/bin/env python3
"""Apply one semantically guarded SetProp register fast path to the REAL checkout.

Run only after the fifth Release binary is finished. Refuses to mutate the
source if any watched file differs from the exact fifth-source manifest.
Records exact file backups and patches; no targets, artifacts or zips created.
"""
from pathlib import Path
import hashlib,shutil,subprocess,difflib

repo=Path("/root/extraction/dataset/data/ky-jit/ir")
rec=Path("/mnt/sharedata/worktrack/jx-real-source-optimizations-20261204")
manifest=rec/"FIFTH_SOURCE_SHA256.txt"
assert (rec/"jx-real-fifth-release").is_file(), "Fifth Release binary must be complete"
for row in manifest.read_text().splitlines():
    digest,rel=row.split(maxsplit=1)
    assert hashlib.sha256((repo/rel).read_bytes()).hexdigest()==digest,(rel,"concurrent edit detected")
files=["src/vm/ops_classes.rs","src/vm/interpreter.rs"]
backup=rec/"before-sixth"
backup.mkdir(exist_ok=True)
for rel in files:
    shutil.copy2(repo/rel,backup/Path(rel).name)

p=repo/"src/vm/ops_classes.rs"
s=p.read_text()
start=s.index("    fn vm_set_prop_walk<const DISPATCH:bool>")
fast_start=s.index("        if let (Value::Object(o), Value::String(n)) = (&obj, key) {",start)
end=s.index("        let key = prop_key(&key)?;",fast_start)
original=s[fast_start:end]
assert "heap_get_mut(&mut self.heap,*o)?.fields[slot] = val" in original
new='''        if let (Value::Object(o), Value::String(n)) = (&obj, key) {
            if let Some(slot) = self.vm_fast_ordinary_own_store_slot(*o, n) {
                heap_get_mut(&mut self.heap, *o)?.fields[slot] = val;
                crate::vm::ops_objects::property_ic_direct_store();
                return Ok(SetOutcome::Done(true));
            }
        }
'''
s=s[:fast_start]+new+s[end:]
helper='''    /// Guard recipe for an existing writable own DATA field. Safe to call
    /// from the VM register opcode *before* cloning the object/key/value.
    /// Performs exactly the same exclusions as vm_set_prop_walk's original
    /// own-data fast store: Proxy, arrays, exotics, private/engine keys,
    /// accessors, readonly descriptors, mapped arguments and sidecars.
    /// No guest code executes and the returned slot contains no GC pointer.
    #[inline]
    pub(crate) fn vm_fast_ordinary_own_store_slot(
        &self, o: ObjectRef, n: &str,
    ) -> Option<usize> {
        if n.starts_with('«')
            || n=="constructor"
            || n.starts_with("@@symbol:")
            || crate::vm::helpers::is_private_key(n) {
            return None;
        }
        let h=heap_get(&self.heap,o).ok()?;
        if h.flags & (crate::runtime::object::PROXY_INSTANCE | FLAG_ARRAY) != 0 {
            return None;
        }
        let shape=self.heap.get_shape(h.shape_id)?;
        let env_record=self.env_is_record(o,shape);
        if shape.flags!=0
            || !(shape.name=="Object" || shape.name.starts_with("shape+"))
            || (!env_record
                && shape.field_names.first().is_some_and(|f|f.starts_with('«'))) {
            return None;
        }
        let slot=crate::vm::ops_objects::cached_own_field_slot(&self.heap,shape,n)?;
        if h.fields.get(slot).is_none()
            || self.buffers.get(o.0).is_some()
            || self.heap.arguments_map(o).is_some()
            || self.heap.array_named_property(o,n).is_some() {
            return None;
        }
        // Share the existing immutable shape's bounded special-slot cache
        // with GetProp. The previous direct-set guard scanned every field
        // for two accessor prefixes on *every* monomorphic write.
        let specials=cached_special_slots(&self.heap,shape,n);
        if specials.getter.is_some() || specials.setter
            || self.property_attrs.get(&crate::vm::fast_hash::attr_key(o.0,n))
                .is_some_and(|attrs|!attrs.0) {
            return None;
        }
        Some(slot)
    }

'''
anchor="    fn vm_set_prop_walk<const DISPATCH:bool>"
assert s.count(anchor)==1
s=s.replace(anchor,helper+anchor,1)
p.write_text(s)

p=repo/"src/vm/interpreter.rs"
s=p.read_text()
old='''            Instr::SetProp { dst, obj, key, val } => {
                let (dst, obj, key, val) = (*dst, *obj, *key, *val);
                let (o, k, v) = (self.get_reg(obj)?, self.get_reg(key)?, self.get_reg(val)?);'''
new='''            Instr::SetProp { dst, obj, key, val } => {
                let (dst, obj, key, val) = (*dst, *obj, *key, *val);
                // Bytecode-site ordinary own-store: inspect Object+String
                // registers by borrow before cloning three guest Values and
                // before any conversion or virtual-dispatch plumbing.
                // The guard rejects every exotic/descriptor/accessor case,
                // which continues through the unchanged generic algorithm.
                let direct_slot=self.frames.last().and_then(|frame|
                    match (frame.regs.get(obj as usize),frame.regs.get(key as usize)) {
                        (Some(Value::Object(o)),Some(Value::String(n))) =>
                            self.vm_fast_ordinary_own_store_slot(*o,n)
                                .map(|slot|(*o,slot)),
                        _=>None,
                    }
                );
                if let Some((o,slot))=direct_slot {
                    // The guard was made on live shape+object metadata and
                    // get_reg is pure. No guest effects or GC safepoint occur
                    // between proof and store. Clone only the new guest
                    // value, never the receiver/key; preserve destination
                    // and PC effects of SetOutcome::Done(true).
                    let new_value=self.get_reg(val)?;
                    heap_get_mut(&mut self.heap,o)?.fields[slot]=new_value;
                    crate::vm::ops_objects::property_ic_direct_store();
                    self.set_reg(dst,Value::Bool(true))?;
                    self.step(pc);
                    return Ok(());
                }
                let (o, k, v) = (self.get_reg(obj)?, self.get_reg(key)?, self.get_reg(val)?);'''
assert s.count(old)==1
s=s.replace(old,new,1)
p.write_text(s)

for rel in files:
    path=repo/rel
    result=subprocess.run(["/root/.cargo/bin/rustfmt","--edition","2021",
                           "--emit","stdout",str(path)],
                          stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
    if result.returncode!=0:raise RuntimeError(rel+": "+result.stderr[-3000:])
    before=(backup/path.name).read_text().splitlines(keepends=True)
    after=path.read_text().splitlines(keepends=True)
    patch=''.join(difflib.unified_diff(before,after,fromfile="a/"+rel,tofile="b/"+rel))
    assert patch,"no patch generated for "+rel
    (rec/("sixth-"+path.name+".patch")).write_text(patch)
with (rec/"SIXTH_SOURCE_SHA256.txt").open("w") as fp:
    for rel in ("src/vm/ops_calls.rs","src/vm/ops_objects.rs",
                "src/vm/ops_classes.rs","src/vm/interpreter.rs"):
        fp.write(hashlib.sha256((repo/rel).read_bytes()).hexdigest()+"  "+rel+"\n")
print("Applied live SetProp register fast path, guarded own DATA writes only.")
print("Patches and exact source hashes saved under:",rec)
