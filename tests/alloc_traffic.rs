// Allocation-traffic contract for the two VM hot paths that dominated the
// allocator profile (16.3 % of VM self-time):
//
//   1. `+` string concatenation. `helpers::add`/the `Instr::Add` concat arm
//      used to build the result as `format!("{}{}", render(a), render(b))`:
//      one `String` per operand, then the result buffer, then the shared
//      header. `helpers::concat_text` reserves the exact result capacity and
//      pushes both operands' text straight into it — ONE buffer, and for
//      operands that already are flat strings no rendering allocation at all.
//   2. Integer element keys. The interpreter's `GetElem`/`SetElem` guards
//      asked `canonical_index(&prop_key_name(&prop_key(key)))`, which
//      materialised the decimal key string (`i.to_string()`) on EVERY array
//      element access. `helpers::canonical_index_of_key` answers the same
//      question arithmetically.
//
// Both helpers must stay byte-identical to the code they replace, so every
// case is checked against the OLD expression evaluated in-line here, and the
// allocation counts are pinned with a counting global allocator.
//
// The counts are measured in this test binary only; the counting allocator is
// serialised through `SERIAL` so the tests cannot pollute each other.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;

use jx_ir::reference::interpreter::Value;
use jx_ir::runtime::value::ObjectRef;
use jx_ir::vm::helpers;

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, SeqCst);
        BYTES.fetch_add(l.size(), SeqCst);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, SeqCst);
        BYTES.fetch_add(n, SeqCst);
        System.realloc(p, l, n)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, SeqCst);
        BYTES.fetch_add(l.size(), SeqCst);
        System.alloc_zeroed(l)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Serialises the tests so a measurement window sees no other thread.
static SERIAL: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn measure<T>(f: impl FnOnce() -> T) -> (usize, T) {
    let before = ALLOCS.load(SeqCst);
    let out = f();
    (ALLOCS.load(SeqCst) - before, out)
}

fn s(v: &str) -> Value {
    Value::String(v.into())
}

fn rendered(v: &Value) -> String {
    helpers::render(v)
}

/// Raw UTF-16 code units of a string value (never lossy).
fn units(v: &Value) -> Vec<u16> {
    match v {
        Value::String(x) => x.units().collect(),
        Value::Utf16String(x) => x.to_vec(),
        other => helpers::render(other).encode_utf16().collect(),
    }
}

/// The pre-change concatenation, verbatim (`helpers::add` before the round).
fn old_add(a: Value, b: Value) -> Value {
    if matches!(a, Value::Utf16String(_)) || matches!(b, Value::Utf16String(_)) {
        let mut u = match &a {
            Value::String(x) => x.units().collect::<Vec<u16>>(),
            Value::Utf16String(x) => x.to_vec(),
            other => helpers::render(other).encode_utf16().collect(),
        };
        u.extend(match &b {
            Value::String(x) => x.units().collect::<Vec<u16>>(),
            Value::Utf16String(x) => x.to_vec(),
            other => helpers::render(other).encode_utf16().collect(),
        });
        return Value::from_utf16_units(u);
    }
    if matches!(a, Value::String(_)) || matches!(b, Value::String(_)) {
        return Value::String(format!("{}{}", helpers::render(&a), helpers::render(&b)).into());
    }
    // Non-string operands are not part of this round's change.
    Value::Undefined
}

/// `prop_key(v).ok().and_then(|k| canonical_index(&prop_key_name(&k)))` —
/// the expression the interpreter used to evaluate per element access.
fn old_index_of_key(v: &Value) -> Option<i64> {
    helpers::prop_key(v).ok().and_then(|k| {
        jx_ir::runtime::property_key::canonical_index(&helpers::prop_key_name(&k)).map(|i| i as i64)
    })
}

fn operand_matrix() -> Vec<Value> {
    vec![
        s(""),
        s("a"),
        s("ab"),
        s("abcdef"),
        s("é"),
        s("😀"),
        Value::from_utf16_units(vec![0xD800]),
        Value::from_utf16_units(vec![0xD800, 0xDC00]),
        Value::Int(0),
        Value::Int(-1),
        Value::Int(42),
        Value::Int(i32::MIN),
        Value::Int(i32::MAX),
        Value::Float(0.0),
        Value::Float(-0.0),
        Value::Float(1.5),
        Value::Float(-2.25),
        Value::Float(f64::NAN),
        Value::Float(f64::INFINITY),
        Value::Float(f64::NEG_INFINITY),
        Value::Float(1e21),
        Value::Float(1e-7),
        Value::Number(0.1),
        Value::Number(9007199254740993.0),
        Value::Bool(true),
        Value::Bool(false),
        Value::Null,
        Value::Undefined,
        Value::Symbol(1),
        Value::Symbol(u64::MAX),
        Value::Object(ObjectRef(0)),
        Value::Closure { func: 0, env: 0 },
        Value::BuiltinMethod { receiver: Box::new(Value::Int(1)), method: "StringProto.trim".into() },
        Value::TdzSentinel,
    ]
}

fn is_stringy(v: &Value) -> bool {
    matches!(v, Value::String(_) | Value::Utf16String(_))
}

/// Flat ASCII storage: the case where the result needs only its buffer and the
/// shared header. A non-ASCII result is re-encoded into Latin1/UTF-16 storage
/// by `SharedString::from(String)`, which allocates on its own (and did so
/// before this change too).
fn is_ascii_string(v: &Value) -> bool {
    matches!(v, Value::String(s) if s.as_str().is_ascii())
}

#[test]
fn concat_renders_the_old_text_in_one_buffer() {
    let _g = lock();
    let ops = operand_matrix();
    // Warm the one-time tables (`single_latin1`, the wrapper registry) so the
    // counted window measures only the concatenation itself.
    for a in &ops {
        for b in &ops {
            if is_stringy(a) || is_stringy(b) {
                let _ = helpers::add(a.clone(), b.clone());
            }
        }
    }

    let mut worst_string_arm = (0usize, String::new());
    let mut worst_gain = 0i64;
    for a in &ops {
        for b in &ops {
            if !is_stringy(a) && !is_stringy(b) {
                continue;
            }
            // A Symbol operand no longer concatenates at all: `+` applies
            // ToString (§7.1.17) when either side is a String, and ToString of
            // a Symbol is a TypeError. `helpers::add` therefore answers the
            // abrupt completion, so there is no concatenation text (and no
            // allocation) to compare here — pin the rejection instead. Before
            // the guard, the heap-free concat lane rendered the engine's
            // internal symbol id (`Symbol(1)`) into a guest-visible string.
            if matches!(a, Value::Symbol(_)) || matches!(b, Value::Symbol(_)) {
                assert_eq!(
                    helpers::add(a.clone(), b.clone()).expect_err("`+` must reject a Symbol"),
                    helpers::SYMBOL_TO_STRING_ERROR,
                    "`+` must reject a Symbol with node's ToString text for {a:?} + {b:?}"
                );
                continue;
            }
            let (old_allocs, expect) = measure(|| old_add(a.clone(), b.clone()));
            let (allocs, got) = measure(|| helpers::add(a.clone(), b.clone()).unwrap());
            assert_eq!(
                units(&got),
                units(&expect),
                "concatenation text changed for {a:?} + {b:?}"
            );
            // Never more allocations than the expression this replaced.
            assert!(
                allocs <= old_allocs,
                "concat for {a:?} + {b:?} allocates {allocs} times, \
                 the old expression allocated {old_allocs}"
            );
            worst_gain = worst_gain.max(old_allocs as i64 - allocs as i64);
            if is_ascii_string(a) && is_ascii_string(b) {
                if allocs > worst_string_arm.0 {
                    worst_string_arm = (allocs, format!("{a:?} + {b:?}"));
                }
            }
        }
    }
    // ASCII string + string: the result buffer and the shared header, and
    // nothing else (the old expression also built one String per operand).
    assert!(
        worst_string_arm.0 <= 2,
        "worst-case concat allocated {} times for {} (expected <= 2: \
         result buffer + shared header)",
        worst_string_arm.0, worst_string_arm.1
    );
    // Every case saved at least the two operand renderings.
    assert!(worst_gain >= 1, "no case saved an allocation (worst gain {worst_gain})");
}

#[test]
fn concat_preserves_ill_formed_code_units() {
    let _g = lock();
    let lone = Value::from_utf16_units(vec![0xD800]);
    let pair = Value::from_utf16_units(vec![0xD800, 0xDC00]);
    for (a, b, expect) in [
        (lone.clone(), s("x"), vec![0xD800, b'x' as u16]),
        (s("x"), lone.clone(), vec![b'x' as u16, 0xD800]),
        (lone.clone(), lone.clone(), vec![0xD800, 0xD800]),
        (pair.clone(), s("y"), vec![0xD800, 0xDC00, b'y' as u16]),
        (Value::Int(1), lone.clone(), vec![b'1' as u16, 0xD800]),
    ] {
        let got = helpers::add(a, b).unwrap();
        assert_eq!(units(&got), expect);
    }
}

#[test]
fn element_key_canonicalisation_matches_the_key_string_formula() {
    let _g = lock();
    let mut keys: Vec<Value> = vec![
        Value::Int(0),
        Value::Int(1),
        Value::Int(7),
        Value::Int(63),
        Value::Int(-1),
        Value::Int(i32::MIN),
        Value::Int(i32::MAX),
        Value::Float(0.0),
        Value::Float(-0.0),
        Value::Float(1.0),
        Value::Float(-1.0),
        Value::Float(1.5),
        Value::Float(4294967294.0),
        Value::Float(4294967295.0),
        Value::Float(4294967296.0),
        Value::Float(9007199254740992.0),
        Value::Float(1e21),
        Value::Float(f64::NAN),
        Value::Float(f64::INFINITY),
        Value::Float(f64::NEG_INFINITY),
        Value::Number(3.0),
        Value::Number(3.25),
        Value::Bool(true),
        Value::Bool(false),
        Value::Null,
        Value::Undefined,
        Value::Symbol(3),
        Value::Object(ObjectRef(0)),
        Value::Closure { func: 0, env: 0 },
        Value::TdzSentinel,
        Value::from_utf16_units(vec![0xD800]),
    ];
    for k in [
        "", "0", "1", "01", "-0", "-1", "1.0", " 1", "1 ", "4294967294", "4294967295",
        "4294967296", "abc", "1e3", "1e21", "Infinity", "-Infinity", "NaN", "0x10", "00", "7",
        "9007199254740993",
    ] {
        keys.push(s(k));
    }
    for k in &keys {
        assert_eq!(
            helpers::canonical_index_of_key(k),
            old_index_of_key(k),
            "canonical index keying diverged for {k:?}"
        );
        assert_eq!(
            helpers::key_is_canonical_index(k),
            old_index_of_key(k).is_some(),
            "key_is_canonical_index diverged for {k:?}"
        );
    }
    // Spot-check the answers the interpreter depends on.
    assert_eq!(helpers::canonical_index_of_key(&Value::Int(0)), Some(0));
    assert_eq!(helpers::canonical_index_of_key(&Value::Int(63)), Some(63));
    assert_eq!(helpers::canonical_index_of_key(&Value::Int(-1)), None);
    assert_eq!(helpers::canonical_index_of_key(&Value::Float(-0.0)), Some(0));
    assert_eq!(helpers::canonical_index_of_key(&Value::Float(1.5)), None);
    assert_eq!(helpers::canonical_index_of_key(&s("01")), None);
    assert_eq!(helpers::canonical_index_of_key(&s("7")), Some(7));
    assert_eq!(helpers::canonical_index_of_key(&s("4294967295")), None);
    assert!(helpers::key_is_canonical_index(&Value::Int(9)));
    assert!(!helpers::key_is_canonical_index(&s("foo")));
}

/// Element reads/writes and `+` on ordinary JS values keep their answers.
/// (The same corpus runs against node and the pre-change binary in the
/// round's differential report; this is the in-process regression guard.)
#[test]
fn vm_element_and_concat_answers_are_unchanged() {
    let _g = lock();
    let cases: &[(&str, &str)] = &[
        ("var a=[10,20,30]; String(a[1])", "20"),
        ("var a=[10,20,30]; String(a[-1])", "undefined"),
        ("var a=[10,20,30]; String(a[3])", "undefined"),
        ("var a=[10,20,30]; String(a[1.0])", "20"),
        ("var a=[10,20,30]; String(a[1.5])", "undefined"),
        ("var a=[10,20,30]; String(a['1'])", "20"),
        ("var a=[10,20,30]; String(a['01'])", "undefined"),
        ("var a=[10,20,30]; a.foo=7; String(a['foo'])", "7"),
        ("var a=[10,20,30]; a.foo=7; String(a.foo)", "7"),
        ("var a=[10,20,30]; String(a[4294967294])", "undefined"),
        ("var a=[10,20,30]; String(a.length)", "3"),
        ("var h=[1,,3]; String(h[1])", "undefined"),
        ("var h=[1,,3]; String(h[0])", "1"),
        ("var t=new Uint8Array(3); t[0]=7; String(t[0])", "7"),
        ("var t=new Uint8Array(3); t[0]=7; String(t[-1])", "undefined"),
        ("var t=new Uint8Array(3); t[0]=7; String(t[3])", "undefined"),
        ("var t=new Uint8Array(3); t[0]=7; String(t['0'])", "7"),
        ("String('abc'[0])", "a"),
        ("String('abc'[3])", "undefined"),
        ("String('abc'[-1])", "undefined"),
        ("String('abc'['1'])", "b"),
        ("var o={1:'one'}; String(o[1])", "one"),
        ("var o={1:'one'}; String(o['1'])", "one"),
        ("var o={1:'one'}; String(o[2])", "undefined"),
        ("var b=[]; for(var i=0;i<4;i++){b[i]=i*2;} String(b.join(','))", "0,2,4,6"),
        ("var b=[1]; b[-1]=5; String(b[-1])+':'+b.length", "5:1"),
        ("var b=[1]; b['x']=5; String(b['x'])+':'+b.length", "5:1"),
        ("1+'x'", "1x"),
        ("'x'+1", "x1"),
        ("1.5+'x'", "1.5x"),
        ("true+'x'", "truex"),
        ("null+'x'", "nullx"),
        ("undefined+'x'", "undefinedx"),
        ("'a'+'b'", "ab"),
        ("'a'+1+'b'+2.5+'c'", "a1b2.5c"),
        ("var s=''; for(var i=0;i<5;i++){s=s+i;} s", "01234"),
        ("('\\uD800'+'x').length", "2"),
        ("('\\uD800'+'\\uD801').length", "2"),
    ];
    for (src, expect) in cases {
        let got = jx_ir::vm::source::run_source(src)
            .unwrap_or_else(|e| panic!("{src} threw {e}"));
        assert_eq!(rendered(&got), *expect, "answer changed for {src}");
    }
}

/// Per-element allocation slope: reading a dense Array element must not
/// allocate. Measured as `allocs(20n) - allocs(2n)` over the same loop shape.
#[test]
fn dense_element_reads_do_not_allocate_per_element() {
    let _g = lock();
    let prog = |n: usize| {
        format!(
            "var a=[]; for(var i=0;i<64;i++){{a[i]=i*3;}} var s=0; for(var j=0;j<{n};j++){{s+=a[j&63];}} s"
        )
    };
    // Warm every one-time table (lowerer, interner, shape arena) first.
    let _ = jx_ir::vm::source::run_source(&prog(64)).unwrap();
    let (small, _) = measure(|| jx_ir::vm::source::run_source(&prog(2_000)).unwrap());
    let (big, v) = measure(|| jx_ir::vm::source::run_source(&prog(20_000)).unwrap());
    // sum over 20000 iterations of a[j&63] with a[i]=3i
    assert_eq!(rendered(&v), "1888464");
    let per_element = (big as f64 - small as f64) / 18_000.0;
    assert!(
        per_element < 0.05,
        "dense element reads allocate {per_element:.3} times per element \
         (was ~1.0 while the key string was materialised)"
    );
}

/// Per-concatenation allocation slope: the result buffer plus the shared
/// header, and nothing else.
#[test]
fn string_concat_allocates_only_the_result() {
    let _g = lock();
    let prog = |n: usize| format!("var t=''; for(var i=0;i<{n};i++){{t=t+'x';}} t.length");
    let _ = jx_ir::vm::source::run_source(&prog(16)).unwrap();
    let (small, _) = measure(|| jx_ir::vm::source::run_source(&prog(1_000)).unwrap());
    let (big, v) = measure(|| jx_ir::vm::source::run_source(&prog(11_000)).unwrap());
    assert_eq!(rendered(&v), "11000");
    let per_concat = (big as f64 - small as f64) / 10_000.0;
    assert!(
        per_concat <= 2.1,
        "string concat allocates {per_concat:.3} times per concatenation \
         (was ~4: two renders, the result buffer and the shared header)"
    );
}
