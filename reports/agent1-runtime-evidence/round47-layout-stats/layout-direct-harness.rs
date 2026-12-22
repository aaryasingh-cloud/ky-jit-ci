// Standalone unit-test harness for the actual in-tree layout.rs.
// Stubs ONLY the types imported from sibling modules; no duplicate layout logic.
mod ir {
    pub mod shapes { pub const FIELD_SLOT_SIZE: usize = 8; }
    pub mod types {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[repr(u16)]
        pub enum ElemKind {
            PackedSmi = 0, PackedFloat64 = 1, PackedDouble = 2, PackedObject = 3,
            HoleySmi = 4, HoleyFloat64 = 5, HoleyDouble = 6, HoleyObject = 7,
            Dictionary = 8
        }
    }
}
mod ssa {
    pub mod braun {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct ShapeId(pub u16);
    }
}
mod runtime {
    #[path="/root/extraction/dataset/data/ky-jit/ir/src/runtime/layout.rs"]
    pub mod layout;
}
