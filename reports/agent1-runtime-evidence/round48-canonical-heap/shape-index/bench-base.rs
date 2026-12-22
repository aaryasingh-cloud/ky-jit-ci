// Exercise the actual canonical heap and object modules without a whole-crate
// rebuild. Only IR types and the unused number whitespace dependency are stubs.
mod ir {
    pub mod types {
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        pub enum Type { JxValue, Bool }
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum ElemKind { PackedObject, PackedSmi }
    }
}
mod runtime {
    #[path="/root/extraction/dataset/data/ky-jit/ir/reports/agent1-runtime-evidence/round48-canonical-heap/shape-index/value-baseline.rs"]
    pub mod value;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/object.rs"]
    pub mod object;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/property_key.rs"]
    pub mod property_key;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/coercion.rs"]
    pub mod coercion;
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/number.rs"]
    pub mod number;
    pub mod regexp {
        pub(crate) fn is_js_whitespace(c: char) -> bool { c.is_whitespace() }
    }
}

use std::time::Instant;
use std::hint::black_box;
use runtime::value::Heap;
use ir::types::{Type, ElemKind};
fn shape(heap: &mut Heap, i: usize) -> u32 {
    heap.create_shape("Object".into(), vec![format!("p{i}"), "q".into()],
        vec![Type::JxValue, Type::Bool], 0, ElemKind::PackedObject)
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("large");
    let mut h = Heap::new();
    let (count, iterations) = match mode {
        "small" => (4, 200_000),
        "medium" => (128, 150_000),
        "large" => (8_000, 80_000),
        "insert" => (0, 12_000),
        _ => panic!("unknown mode"),
    };
    for i in 0..count { assert_eq!(shape(&mut h, i), i as u32 + 1); }
    let start = Instant::now();
    let mut total = 0u64;
    for i in 0..iterations {
        let k = if count == 0 { i } else { (i * 31) % count };
        let id = black_box(shape(&mut h, black_box(k)));
        assert_eq!(id, k as u32 + 1);
        total += id as u64;
    }
    println!("{} {} {} {}", mode, start.elapsed().as_nanos(), total, h.shape_count());
}
