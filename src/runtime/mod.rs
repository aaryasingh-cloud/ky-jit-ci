// JX-IR Runtime Module — M2 Allocation/Layout Measurement
//
// Provides the runtime heap, object layout system, and measurement infrastructure
// for allocation/layout measurement and ABI freeze.

pub mod buffer;
pub mod date;
pub mod error;
pub mod uint8_encoding;
pub mod annex_b_strings;
pub mod collections;
pub mod object;
pub mod property_key;
pub mod math;
pub mod regexp_protocol;
pub mod regexp_getters;
pub mod regexp_results;
pub mod coercion;
pub mod symbol;
pub mod number;
pub mod value;
// Borrowed semantic-runtime surface; no duplicate heap or object storage.
pub mod context;
pub mod builtins;
pub mod bigint;
pub mod heap;
pub mod intl;
pub mod layout;
pub mod measurements;
pub mod regexp;
pub mod regexp_unicode;
pub mod string;
pub mod shared_string;
pub mod temporal;
// Shared Agent 4 semantic algorithms, retained alongside all newer modules.
pub mod temporal_now;
pub(crate) mod intl_datetime;

pub use buffer::{BufferTable, BufferData, ElemType};
pub use heap::{Heap, ObjectRef, ArrayKind};
pub use layout::{LayoutTable, ObjectLayout, FieldLayout, LayoutShapeId, PropertyKey, OBJECT_HEADER_SIZE};
pub use measurements::{MeasurementCollector, MeasurementReport, SizeStats, TimeStats, LayoutStats, ShapeLayoutStats, GcScanTimer, FrameTimer};