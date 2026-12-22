// Exercise the actual canonical heap and object modules without a whole-crate
// rebuild. Only IR types and the unused number whitespace dependency are stubs.
mod ir {
    pub mod types {
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        pub enum Type { JxValue, Bool }
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum ElemKind { PackedObject }
    }
}
mod runtime {
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/value.rs"]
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
        pub(crate) fn is_js_whitespace(c: char) -> bool { (c.is_whitespace() && c != '\u{85}') || c == '\u{FEFF}' }
    }
}
