// Independent Rust ABI mirror of exact source-declared layouts.
// Private PhysicalObjectSlot and GcHandleSlot require mirror for size inspection.
#![allow(dead_code)]
#[derive(Debug,Clone,PartialEq)]
enum Value {
    Undefined, Null, Bool(bool), Int(i32), Float(f64), Number(f64),
    String(String), Utf16String(Vec<u16>), Object(ObjectRef), Symbol(u64),
    Closure { func:usize, env:usize },
    BuiltinMethod { receiver:Box<Value>,method:String }, TdzSentinel,
}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)]
struct ObjectRef(pub usize);
#[derive(Debug,Clone)]
struct HeapObject { pub shape_id:u32, pub flags:u16, pub aux:u32, pub fields:Vec<Value> }
#[derive(Debug,Clone,Copy)]
struct GcHandle { heap_id:u64, slot:usize, generation:u64 }
enum PhysicalObjectSlot { Legacy(HeapObject), Gc(GcHandle) }
struct GcHandleSlot { ptr:*mut (),generation:u64 }
#[repr(C)]
struct ObjectHeader {shape_id:u16,flags:u16,size:u32,info: [u8;8], forward:*mut ()}
fn main() {
 for (name,bytes) in [
 ("Value",std::mem::size_of::<Value>()),
 ("HeapObject",std::mem::size_of::<HeapObject>()),
 ("PhysicalObjectSlot",std::mem::size_of::<PhysicalObjectSlot>()),
 ("GcHandle",std::mem::size_of::<GcHandle>()),
 ("GcHandleSlot",std::mem::size_of::<GcHandleSlot>()),
 ("ObjectHeader",std::mem::size_of::<ObjectHeader>()),
 ] {println!("{name} {bytes}");}
}
