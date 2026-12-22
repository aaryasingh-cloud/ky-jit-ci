// Per-read allocation contract for the generic property walk
// (`ops_classes.rs::get_prop_or_accessor_walk`) and the answers it returns.
//
// The walk used to materialise the key `String` on every read of an array or a
// typed array:
//
//   1. `self.heap.array_named_property(cur, &prop_key_name(key))` was called
//      BEFORE testing the object header's `ARRAY_NAMED_PROPERTIES` bit, so a
//      receiver whose array-named sidecar is provably empty (every typed array,
//      and every array the dense lane declines) paid one `String` per read.
//      `Heap::array_named` itself returns `None` on the clear bit, so guarding
//      the call with the same bit is exactly equivalent, one AND.
//   2. The ordinary-shape branch formatted an `Index` key with
//      `i.to_string()` for its shape lookup — one `String` per read for a hole,
//      an out-of-range index, an array with indexed descriptors, and every
//      numeric key on an ordinary object. `dec_index` writes the identical
//      digits into a stack buffer.
//
// Both changes are only allowed to remove allocations, never to change an
// answer, so the answer corpus below pins the results and the slope tests pin
// the allocation counts. The counting allocator is serialised through `SERIAL`
// so the tests cannot pollute each other's measurement window.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;

use jx_ir::reference::interpreter::Value;
use jx_ir::vm::helpers;

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, SeqCst);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, SeqCst);
        System.realloc(p, l, n)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, SeqCst);
        System.alloc_zeroed(l)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

static SERIAL: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn measure<T>(f: impl FnOnce() -> T) -> (usize, T) {
    let before = ALLOCS.load(SeqCst);
    let out = f();
    (ALLOCS.load(SeqCst) - before, out)
}

fn run(src: &str) -> Value {
    jx_ir::vm::source::run_source(src).unwrap_or_else(|e| panic!("{src} threw {e}"))
}

fn rendered(v: &Value) -> String {
    helpers::render(v)
}

fn answer(src: &str) -> String {
    rendered(&run(src))
}

/// Allocation slope per loop iteration for `prog(n)`, measured as
/// `allocs(20n) - allocs(2n)` over the extra `18n` iterations, after a warm-up
/// run that pays every one-time cost (lowerer, interner, shape arena).
fn per_iteration(prog: impl Fn(usize) -> String) -> f64 {
    let _ = run(&prog(64));
    let (small, _) = measure(|| run(&prog(2_000)));
    let (big, _) = measure(|| run(&prog(20_000)));
    (big as f64 - small as f64) / 18_000.0
}

/// A typed-array element read must not allocate. Before the guard this was
/// ~2 allocations per read: the key name for `array_named_property` and the
/// cloned typed-array shape name.
#[test]
fn typed_array_element_reads_do_not_allocate() {
    let _g = lock();
    let f64_slope = per_iteration(|n| {
        format!(
            "var a=new Float64Array(64); for(var i=0;i<64;i++){{a[i]=i*0.5;}}\
             var s=0; for(var j=0;j<{n};j++){{s+=a[j&63];}} s"
        )
    });
    assert!(
        f64_slope < 0.05,
        "Float64Array element reads allocate {f64_slope:.3} times per read"
    );
    let u8_slope = per_iteration(|n| {
        format!(
            "var a=new Uint8Array(64); for(var i=0;i<64;i++){{a[i]=i;}}\
             var s=0; for(var j=0;j<{n};j++){{s+=a[j&63];}} s"
        )
    });
    assert!(
        u8_slope < 0.05,
        "Uint8Array element reads allocate {u8_slope:.3} times per read"
    );
    // Out-of-range / negative typed-array reads take the same walk (the value
    // is `undefined`) and must be allocation-free too.
    let miss_slope = per_iteration(|n| {
        format!(
            "var a=new Float64Array(8); var s=0; \
             for(var j=0;j<{n};j++){{ s += (a[100]===undefined?1:0); }} s"
        )
    });
    assert!(
        miss_slope < 0.05,
        "out-of-range typed-array reads allocate {miss_slope:.3} times per read"
    );
}

/// An array whose dense lane declines (an own indexed accessor) reaches the
/// ordinary-shape branch with an `Index` key. That branch used to format the
/// key with `i.to_string()` — one allocation per read.
#[test]
fn declined_array_element_reads_do_not_allocate() {
    let _g = lock();
    let accessor_slope = per_iteration(|n| {
        format!(
            "var a=[1,2,3,4,5,6,7,8];\
             Object.defineProperty(a,'3',{{get:function(){{return 3;}},configurable:true}});\
             var s=0; for(var j=0;j<{n};j++){{s+=a[j&7];}} s"
        )
    });
    assert!(
        accessor_slope < 0.05,
        "indexed-accessor array reads allocate {accessor_slope:.3} times per read"
    );
    // A hole read falls through the dense slot to the prototype chain, which is
    // the other way an array reaches the shape branch with an index key.
    let hole_slope = per_iteration(|n| {
        format!(
            "var a=[1,,3,,5,,7,,]; var s=0; \
             for(var j=0;j<{n};j++){{ s += (a[j&7]===undefined?1:0); }} s"
        )
    });
    assert!(
        hole_slope < 0.05,
        "hole reads allocate {hole_slope:.3} times per read"
    );
    // Out-of-range index on a dense array: same branch, same rule.
    let oob_slope = per_iteration(|n| {
        format!(
            "var a=[1,2,3]; var s=0; \
             for(var j=0;j<{n};j++){{ s += (a[99]===undefined?1:0); }} s"
        )
    });
    assert!(
        oob_slope < 0.05,
        "out-of-range array reads allocate {oob_slope:.3} times per read"
    );
    // A numeric key on an ordinary object goes through the same formatting.
    let object_slope = per_iteration(|n| {
        format!(
            "var o={{}}; o[1]=11; o[2]=22; var s=0; \
             for(var j=0;j<{n};j++){{ s += o[(j&1)+1]; }} s"
        )
    });
    assert!(
        object_slope < 0.05,
        "numeric-key object reads allocate {object_slope:.3} times per read"
    );
}

/// The array-named sidecar still serves named properties, and a receiver that
/// HAS the sidecar keeps paying for it (the guard only short-circuits the
/// provably-empty case).
#[test]
fn array_named_sidecar_still_serves() {
    let _g = lock();
    assert_eq!(answer("var a=[1,2,3]; a.tag='t'; a.tag"), "t");
    assert_eq!(answer("var a=[1,2,3]; a.tag='t'; String(a[1])+a.tag"), "2t");
    assert_eq!(answer("var a=[1,2,3]; a.tag='t'; String(a.length)+a.tag"), "3t");
    assert_eq!(answer("var a=[1,2,3]; Object.defineProperty(a,'g',{get:function(){return 42;}}); a.g"), "42");
    assert_eq!(answer("var a=[1,2,3]; a.tag='t'; delete a.tag; String(a.tag)"), "undefined");
    assert_eq!(answer("var a=[1,2,3]; a[10]='x'; String(a[10])"), "x");
    assert_eq!(answer("var t=new Float64Array(2); t.tag='t'; t.tag"), "t");
    assert_eq!(answer("var t=new Float64Array(2); t.tag='t'; String(t[1])+t.tag"), "0t");
    assert_eq!(answer("var t=new Float64Array(2); t.foo=1; delete t.foo; String(t.foo)"), "undefined");
    // Named data on an array must not disturb the element lane or the length.
    assert_eq!(
        answer("var a=[1,2,3]; a.tag='t'; var s=0; for(var i=0;i<3;i++){s+=a[i];} String(s)+':'+a.length"),
        "6:3"
    );
}

/// `dec_index` replaced `i.to_string()` for `PropKey::Index` keys. Every
/// numeric key shape the VM can produce must still resolve to the same slot:
/// small, negative, `i32::MIN`, and values above 2^32 (a `Float` key becomes
/// `PropKey::Index` up to 2^53).
#[test]
fn numeric_key_answers_unchanged() {
    let _g = lock();
    let cases: &[(&str, &str)] = &[
        ("var o={1:'one'}; String(o[1])", "one"),
        ("var o={1:'one'}; String(o['1'])", "one"),
        ("var o={1:'one'}; String(o[2])", "undefined"),
        ("var o={}; o[0]='z'; String(o[0])", "z"),
        ("var o={}; o[63]='z'; String(o[63])", "z"),
        ("var o={}; o[-3]='z'; String(o[-3])", "z"),
        ("var o={}; o[-2147483648]='z'; String(o[-2147483648])", "z"),
        ("var o={}; o[2147483647]='z'; String(o[2147483647])", "z"),
        ("var o={}; o[4294967294]='z'; String(o[4294967294])", "z"),
        ("var o={}; o[9007199254740991]='z'; String(o[9007199254740991])", "z"),
        ("var o={}; o[1234567890123]='z'; String(o[1234567890123])", "z"),
        ("var o={}; o[1.5]='z'; String(o[1.5])", "z"),
        ("var o={}; o['01']='z'; String(o['01'])", "z"),
        ("var o={}; o['']='z'; String(o[''])", "z"),
        ("var a=[10,20,30]; String(a[1])", "20"),
        ("var a=[10,20,30]; String(a[-1])", "undefined"),
        ("var a=[10,20,30]; String(a[3])", "undefined"),
        ("var a=[10,20,30]; String(a['1'])", "20"),
        ("var a=[10,20,30]; String(a['01'])", "undefined"),
        ("var a=[10,20,30]; String(a[1.0])", "20"),
        ("var a=[10,20,30]; String(a[1.5])", "undefined"),
        ("var a=[10,20,30]; String(a[4294967294])", "undefined"),
        ("var h=[1,,3]; String(h[1])", "undefined"),
        ("var h=[1,,3]; String(h[0])+String(h[2])", "13"),
        ("var b=[1]; b[-1]=5; String(b[-1])+':'+b.length", "5:1"),
    ];
    for (src, expect) in cases {
        assert_eq!(&answer(src), expect, "answer changed for {src}");
    }
}

/// The read answers for every receiver kind the guarded walk serves: typed
/// arrays, arrays (dense / named / sparse), strings, objects, `arguments`,
/// Proxies and a subclass. Any answer change here is a soundness failure.
#[test]
fn prop_read_answer_corpus_unchanged() {
    let _g = lock();
    let cases: &[(&str, &str)] = &[
        // typed arrays
        ("var t=new Uint8Array(3); t[0]=7; String(t[0])", "7"),
        ("var t=new Uint8Array(3); t[0]=7; String(t[-1])", "undefined"),
        ("var t=new Uint8Array(3); t[0]=7; String(t[3])", "undefined"),
        ("var t=new Uint8Array(3); t[0]=7; String(t['0'])", "7"),
        ("var t=new Uint8Array(3); String(t.length)", "3"),
        ("var t=new Uint8Array(3); String(t.byteLength)", "3"),
        ("var t=new Uint8Array(3); String(t.byteOffset)", "0"),
        ("var t=new Float64Array(3); String(t.byteLength)", "24"),
        ("var t=new BigInt64Array(2); t[0]=5n; String(t[0])", "5"),
        ("var t=new Uint8Array(2); t.foo='f'; t.foo", "f"),
        ("var t=new Uint8Array(2); t.foo='f'; String(t[1])", "0"),
        ("var b=new ArrayBuffer(8); var t=new Uint8Array(b,4); String(t.byteOffset)", "4"),
        // arrays
        ("var a=[1,2,3]; a.foo=7; String(a.foo)", "7"),
        ("var a=[1,2,3]; String(a.length)", "3"),
        ("var a=[1,2,3]; a.length=1; String(a.length)+String(a[2])", "1undefined"),
        ("var a=[1,2,3]; Object.defineProperty(a,'x',{get:function(){return 9;}}); a.x", "9"),
        ("var a=[]; a[5]='q'; String(a.length)+a[5]", "6q"),
        ("var a=[1,2,3]; a[1]=null; String(a[1])", "null"),
        // strings
        ("String('abc'[0])", "a"),
        ("String('abc'[3])", "undefined"),
        ("String('abc'[-1])", "undefined"),
        ("String('abc'['1'])", "b"),
        ("String('abc'.length)", "3"),
        // objects
        ("var o={1:'one',x:2}; String(o[1])+o.x", "one2"),
        ("var o={}; String(o.missing)", "undefined"),
        ("var o=Object.create({p:1}); String(o.p)", "1"),
        // arguments
        ("function f(){return String(arguments[0])+arguments.length;} f('a','b')", "a2"),
        ("function f(){return String(arguments[5]);} f(1)", "undefined"),
        // Proxy
        ("var p=new Proxy({a:1},{get:function(t,k){return k==='a'?t[k]:'trapped';}}); String(p.a)+p.b", "1trapped"),
        // subclass
        ("class A extends Array{} var a=new A(); a.push(4); String(a[0])+a.length", "41"),
    ];
    for (src, expect) in cases {
        assert_eq!(&answer(src), expect, "answer changed for {src}");
    }
}

/// The guard is exactly the bit `Heap::array_named` tests, so a receiver that
/// clears the sidecar must still see the prototype / ordinary-slot value —
/// never a stale named property.
#[test]
fn clearing_the_sidecar_restores_the_generic_path() {
    let _g = lock();
    assert_eq!(
        answer("var a=[1]; a.tag='own'; Array.prototype.tag='proto'; a.tag"),
        "own"
    );
    assert_eq!(
        answer("var a=[1]; a.tag='own'; delete a.tag; a.tag"),
        "proto"
    );
    assert_eq!(
        answer("var a=[1]; a.tag='own'; delete a.tag; String(a.tag)"),
        "undefined"
    );
    assert_eq!(
        answer("var a=[1]; a.tag='own'; a.tag=undefined; String(a.tag)"),
        "undefined"
    );
}

#[test]
fn probe_harness() {
    for src in [
        "var a=[1]; String(Object.getPrototypeOf(a)===Array.prototype)",
        "var a=[1]; a.tag='own'; Array.prototype.tag='proto'; a.tag",
        "var a=[1]; a.tag='own'; Array.prototype.tag='proto'; delete a.tag; a.tag",
        "var a=[1]; a.tag='own'; delete a.tag; String(a.tag)",
        "var a={}; a.tag='own'; Object.prototype.tag='proto'; delete a.tag; a.tag",
        "var a=[1]; a.tag='own'; a.tag",
    ] {
        println!("{src}\n   => {:?}", jx_ir::vm::source::run_source(src).map(|v| helpers::render(&v)));
    }
}
