//! Reference-interpreter allocation diagnostic; not a reachability/GC audit.
use jx_ir::frontend;
use jx_ir::reference::interpreter::{HeapObject, Interpreter, ObjectRef, Value};
use std::{collections::BTreeMap, mem::size_of, path::Path};

fn resident() -> String {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default().lines()
        .filter(|l| l.starts_with("VmRSS:") || l.starts_with("VmHWM:"))
        .collect::<Vec<_>>().join(" ")
}

fn owned_payload(v: &Value) -> usize {
    match v {
        Value::String(s) => s.capacity(),
        Value::Utf16String(s) => s.capacity().saturating_mul(size_of::<u16>()),
        Value::BuiltinMethod { receiver, method } =>
            size_of::<Value>() + method.capacity() + owned_payload(receiver),
        _ => 0,
    }
}

fn report(i: &Interpreter, phase: &str) {
    let h = i.heap();
    let mut groups: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
    let mut fields = 0usize;
    let mut payload = 0usize;
    for id in 0..h.object_count() {
        let ob = h.get(ObjectRef(id));
        let name = h.get_shape(ob.shape_id).map(|s| s.name.as_str()).unwrap_or("unknown");
        let slot_bytes = ob.fields.capacity().saturating_mul(size_of::<Value>());
        let payload_bytes = ob.fields.iter().map(owned_payload).sum::<usize>();
        fields += slot_bytes;
        payload += payload_bytes;
        let g = groups.entry(name).or_default();
        g.0 += 1;
        g.1 += slot_bytes;
        g.2 += payload_bytes;
    }
    let headers = h.object_count().saturating_mul(size_of::<HeapObject>());
    eprintln!("HEAP phase={phase} objects={} shapes={} value_bytes={} header_bytes={} field_capacity_bytes={fields} owned_payload_bytes={payload} object_storage_lower_bound_bytes={} {}",
        h.object_count(), h.shape_count(), size_of::<Value>(), headers,
        headers + fields + payload, resident());
    let mut sorted: Vec<_> = groups.into_iter().collect();
    sorted.sort_unstable_by_key(|(_, (count, slots, p))| std::cmp::Reverse(count * size_of::<HeapObject>() + slots + p));
    for (name, (count, slots, p)) in sorted.into_iter().take(20) {
        eprintln!("SHAPE {name:?} count={count} field_capacity_bytes={slots} owned_payload_bytes={p}");
    }
    eprintln!("NOTE retained allocations, not reachable live bytes; excludes arena spare capacity, environment maps, shapes, runtime side tables and allocator overhead; no GC nursery is used by this arena");
}

fn main() -> Result<(), String> {
    let path = std::env::args_os().nth(1).ok_or("usage: reference_heap_probe <script.js>")?;
    let path = Path::new(&path);
    let source = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let program = frontend::parse(&source)?;
    let mut interp = Interpreter::new();
    interp.set_source_path(path);
    report(&interp, "before");
    let result = interp.run_program(&program);
    report(&interp, "after");
    result.map(|_| ())
}
