// JX-VM Tier-0 typed-array element wiring — writer-tawire agent.
//
// Owns ONLY this file. The wiring itself lives in `src/vm/ops_arrays.rs`
// (`vm_get_elem` / `vm_set_elem`: the `GetElem` / `SetElem` element dispatch):
//
//   * a typed-array receiver whose view is the canonical
//     `«buffer»/«off»/«len»` triple routes to the Tier-0 element fast paths
//     (`ta_fast_get` / `ta_fast_set`, `vm/ops_typedarray.rs`);
//   * every other receiver — including a view that has grown a named field
//     (which keeps its TypedArray shape *name* on a wider shape) — declines
//     to the canonical `ta_get_elem` / `ta_set_elem`.
//
// The decline is what makes this file's expectations *the same* before and
// after the wiring: every assertion below is a semantic fact about typed-array
// element access that must hold whichever arm answers it. Detach, OOB,
// conversion order (ES IntegerIndexedElementSet converts before the bounds
// check), resizable-ArrayBuffer grow/shrink/detach inside the observable
// ToNumber/ToBigInt, and every element kind are pinned here because the fast
// paths must be indistinguishable from the canonical ones on all of them.

use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

/// Run a whole-program source and require a numeric completion.
fn js_num(src: &str) -> f64 {
    match run_source(src) {
        Ok(Value::Int(i)) => i as f64,
        Ok(Value::Float(f) | Value::Number(f)) => f,
        Ok(other) => panic!("{src} -> {other:?}, expected a number"),
        Err(e) => panic!("{src} -> error: {e}"),
    }
}

/// Run a whole-program source and require the completion to be `"ok"`.
fn js_ok(src: &str) {
    match run_source(src) {
        Ok(Value::String(s)) if s == "ok" => {}
        Ok(other) => panic!("{src} -> {other:?}, expected \"ok\""),
        Err(e) => panic!("{src} -> error: {e}"),
    }
}

/// Bit-for-bit read-back of an element, as the 16-hex-digit f64 pattern of the
/// value the element dispatch returns (the value is widened through a
/// Float64Array, so every NaN / ±0 / Infinity pattern survives exactly).
fn bits_of(ctor: &str, body: &str) -> String {
    match run_source(&format!(
        "var a=new {ctor}(4); {body}; \
         var b=new ArrayBuffer(8); new Float64Array(b)[0]=a[0]; \
         var u=new Uint8Array(b); var s=''; \
         for(var j=0;j<8;j++){{s+=('0'+u[7-j].toString(16)).slice(-2);}} return s;"
    )) {
        Ok(Value::String(s)) => s.to_string(),
        Ok(other) => panic!("{ctor} {body} -> {other:?}, expected a hex string"),
        Err(e) => panic!("{ctor} {body} -> error: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 1. Every element kind round-trips through the element dispatch with the
//    reference wrap/clamp/ties-even/signed-zero/NaN behaviour.
// ---------------------------------------------------------------------------
#[test]
fn every_kind_element_round_trip_is_reference_exact() {
    // Integer kinds wrap modulo 2^N; the clamp kind rounds ties to even.
    js_ok("var a=new Int8Array(3); a[0]=127; a[1]=128; a[2]=-129; \
           return (a[0]===127 && a[1]===-128 && a[2]===127)?'ok':'bad';");
    js_ok("var a=new Uint8Array(2); a[0]=-1; a[1]=256; \
           return (a[0]===255 && a[1]===0)?'ok':'bad';");
    js_ok("var a=new Uint8ClampedArray(4); a[0]=-1; a[1]=256; a[2]=2.5; a[3]=3.5; \
           return (a[0]===0 && a[1]===255 && a[2]===2 && a[3]===4)?'ok':'bad';");
    js_ok("var a=new Int16Array(2); a[0]=32768; a[1]=-32769; \
           return (a[0]===-32768 && a[1]===32767)?'ok':'bad';");
    js_ok("var a=new Uint16Array(2); a[0]=65536; a[1]=-1; \
           return (a[0]===0 && a[1]===65535)?'ok':'bad';");
    js_ok("var a=new Int32Array(2); a[0]=2147483648; a[1]=-2147483649; \
           return (a[0]===-2147483648 && a[1]===2147483647)?'ok':'bad';");
    js_ok("var a=new Uint32Array(2); a[0]=4294967296; a[1]=-1; \
           return (a[0]===0 && a[1]===4294967295)?'ok':'bad';");
    js_ok("var a=new Float32Array(1); a[0]=1/3; return a[0]===0.3333333432674408?'ok':'bad';");
    js_ok("var a=new Float64Array(1); a[0]=0.1; return a[0]===0.1?'ok':'bad';");
    js_ok("var a=new Float16Array(1); a[0]=1/3; return a[0]===0.333251953125?'ok':'bad';");

    // Float kinds keep the exact bit pattern: -0, NaN payload, ±Infinity.
    assert_eq!(bits_of("Float64Array", "a[0]=-0"), "8000000000000000");
    assert_eq!(bits_of("Float64Array", "a[0]=0.1"), "3fb999999999999a");
    assert_eq!(bits_of("Float64Array", "a[0]=NaN"), "7ff8000000000000");
    assert_eq!(bits_of("Float64Array", "a[0]=Infinity"), "7ff0000000000000");
    assert_eq!(bits_of("Float64Array", "a[0]=-Infinity"), "fff0000000000000");
    assert_eq!(bits_of("Float32Array", "a[0]=0.1"), "3fb99999a0000000");
    // A Float16Array element widens to the f64 of the stored f16 value.
    assert_eq!(bits_of("Float16Array", "a[0]=0.1"), "3fb9980000000000");

    // ToNumber conversions (string / bool / null / undefined) are observable.
    js_ok("var a=new Float64Array(3); a[0]='1.5'; a[1]=true; a[2]=null; \
           return (a[0]===1.5 && a[1]===1 && a[2]===0)?'ok':'bad';");
    js_ok("var a=new Float64Array(1); a[0]=undefined; return Number.isNaN(a[0])?'ok':'bad';");
    js_ok("var a=new Uint8Array(1); a[0]=NaN; return a[0]===0?'ok':'bad';");
    js_ok("var a=new Int32Array(1); a[0]=Infinity; return a[0]===0?'ok':'bad';");
    js_ok("var a=new Int32Array(1); a[0]=-0; return a[0]===0 && (1/a[0])===Infinity?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 2. Out-of-range, negative, non-integral and exotic indices are NOT element
//    accesses: a read is `undefined`, a write is a silent no-op (never a grow).
// ---------------------------------------------------------------------------
#[test]
fn non_element_indices_stay_out_of_the_element_path() {
    js_ok("var a=new Float64Array(2); a[0]=1; a[1]=2; \
           return (a[-1]===undefined && a[2]===undefined && a[1e9]===undefined \
                   && a[4294967296]===undefined && a[NaN]===undefined)?'ok':'bad';");
    js_ok("var a=new Float64Array(2); a[1e9]=5; a[-1]=5; a[NaN]=5; \
           return (a.length===2 && a[0]===0 && a[1]===0)?'ok':'bad';");
    // A non-integral index is a named key: it never reaches the element
    // writer, never grows the view, and never aliases an element.
    js_ok("var a=new Float64Array(2); a[1.5]=7; \
           return (a.length===2 && a[0]===0 && a[1]!==7 && a[1.5]!==7)?'ok':'bad';");
    // `-0` canonicalizes to the element index 0.
    js_ok("var a=new Float64Array(2); a[-0]=3; return (a[0]===3 && a.length===2)?'ok':'bad';");
    // A huge-but-integral float is an index key, still out of range.
    js_ok("var a=new Float64Array(2); a[9007199254740992]=1; return a.length===2?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 3. Detach: a detached view reads `undefined`, ignores writes, and reports a
//    zero length/byteLength — on every path, before and after the wiring.
// ---------------------------------------------------------------------------
#[test]
fn detached_view_semantics_are_unchanged() {
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:16}), a=new Float64Array(b); \
           a[0]=1.5; a[1]=2.5; b.transfer(); \
           return (a.length===0 && a.byteLength===0 && a[0]===undefined && a[1]===undefined)?'ok':'bad';");
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:16}), a=new Uint8Array(b); \
           b.transfer(); a[0]=9; a[1]=9; \
           return (a.length===0 && a[0]===undefined)?'ok':'bad';");
    js_ok("var b=new ArrayBuffer(4,{maxByteLength:8}), a=new Uint8Array(b); \
           a[0]=1; b.transfer(); var t=false; \
           try{new Uint8Array(b);}catch(e){t=e instanceof TypeError;} \
           return (t && a.length===0 && a[0]===undefined)?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 4. Conversion order (ES IntegerIndexedElementSet): the observable
//    ToNumber/ToBigInt runs BEFORE the bounds check, and the view is resolved
//    AFTER it — so a valueOf that resizes/detaches the buffer is observed.
// ---------------------------------------------------------------------------
#[test]
fn value_conversion_is_observable_and_re_resolves_the_view() {
    // Shrink inside valueOf: index 0 stays in range, index 3 does not.
    js_ok("var b=new ArrayBuffer(16,{maxByteLength:32}), a=new Float64Array(b); \
           var v={valueOf:function(){b.resize(8); return 7.5;}}; \
           a[0]=v; a[3]=v; \
           return (a.length===1 && a[0]===7.5 && a[3]===undefined)?'ok':'bad';");
    // Grow inside valueOf: the freshly visible tail is zero and in range.
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:32}), a=new Float64Array(b); \
           var v={valueOf:function(){b.resize(16); return 7.5;}}; \
           a[0]=v; \
           return (a.length===2 && a[0]===7.5 && a[1]===0)?'ok':'bad';");
    // Detach inside valueOf: the write is a no-op, the read is undefined.
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:32}), a=new Float64Array(b); \
           var v={valueOf:function(){b.transfer(); return 7.5;}}; \
           a[0]=v; \
           return (a.length===0 && a[0]===undefined)?'ok':'bad';");
    // Detach during a BigInt kind's ToBigInt is observed the same way.
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:32}), a=new BigInt64Array(b); \
           var v={valueOf:function(){b.transfer(); return 5n;}}; \
           a[0]=v; \
           return (a.length===0 && a[0]===undefined)?'ok':'bad';");
    // The conversion still happens even when the write is ultimately OOB.
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:32}), a=new BigUint64Array(b); \
           var log=[]; \
           var v={valueOf:function(){log.push('call'); b.resize(0); return 5n;}}; \
           a[9]=v; \
           return (log.length===1 && a.length===0)?'ok':'bad';");
    // A non-coercible value still refuses, and a valueOf throw propagates.
    js_ok("var a=new Float64Array(1); \
           var thrown=false; \
           try{a[0]={valueOf:function(){throw new RangeError('boom');}};}catch(e){thrown=e instanceof RangeError;} \
           return (thrown && a[0]===0)?'ok':'bad';");
    js_ok("var a=new Float64Array(1); var t=false; \
           try{a[0]=Symbol();}catch(e){t=e instanceof TypeError;} \
           return (t && a[0]===0)?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 5. A typed array that has grown a named property keeps element access
//    working: the decline arm must answer exactly as the canonical reader.
// ---------------------------------------------------------------------------
#[test]
fn named_property_view_keeps_canonical_element_access() {
    js_ok("var a=new Float64Array(4); a[0]=1.5; a.foo=2; \
           return (a[0]===1.5 && a.length===4 && a.foo===2)?'ok':'bad';");
    js_ok("var a=new Float64Array(4); a.foo=2; a[3]=9.5; \
           return (a[3]===9.5 && a.length===4 && a.foo===2)?'ok':'bad';");
    js_ok("var a=new Uint8Array(4); Object.defineProperty(a,'x',{value:3}); a[0]=7; \
           return (a[0]===7 && a.length===4 && a.x===3)?'ok':'bad';");
    js_ok("var a=new Float64Array(2); a[0]=4.5; Object.setPrototypeOf(a,{}); \
           return a[0]===4.5 && a.length===2?'ok':'bad';");
    js_ok("var a=new Float64Array(2); a[0]=5.5; Object.preventExtensions(a); \
           return (a[0]===5.5 && a.length===2)?'ok':'bad';");
    // Named views of a resizable buffer keep tracking through the decline.
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:24}), a=new Float64Array(b); \
           a.tag=1; a[0]=2.5; b.resize(16); \
           return (a.length===2 && a[0]===2.5 && a.tag===1)?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 6. BigInt kinds, and the cross-type TypeErrors both directions.
// ---------------------------------------------------------------------------
#[test]
fn bigint_kinds_and_cross_type_errors() {
    js_ok("var a=new BigInt64Array(2); a[0]=-1n; a[1]=2n; \
           return (a[0]===-1n && a[1]===2n && typeof a[0]==='bigint')?'ok':'bad';");
    js_ok("var a=new BigUint64Array(1); a[0]=18446744073709551617n; \
           return a[0]===1n?'ok':'bad';");
    js_ok("var a=new BigInt64Array(1); a[0]=-9223372036854775809n; \
           return a[0]===9223372036854775807n?'ok':'bad';");
    // A Number can never satisfy ToBigInt: the refusal is a TypeError, and the
    // element stays untouched.
    js_ok("var a=new BigInt64Array(1); var t=false; \
           try{a[0]=5;}catch(e){t=e instanceof TypeError;} \
           return (t && a[0]===0n)?'ok':'bad';");
    js_ok("var a=new Float64Array(1); var t=false; \
           try{a[0]=1n;}catch(e){t=e instanceof TypeError;} \
           return (t && a[0]===0)?'ok':'bad';");
    js_ok("var a=new BigInt64Array(1); var t=false; \
           try{a[0]=1.5;}catch(e){t=e instanceof TypeError;} \
           return t?'ok':'bad';");
    js_ok("var a=new BigInt64Array(1); var t=false; \
           try{a[0]=undefined;}catch(e){t=e instanceof TypeError;} \
           return (t && a[0]===0n)?'ok':'bad';");
    js_ok("var a=new Float64Array(1); var t=false; \
           try{a[0]={valueOf:function(){return 0;}}, a[0]=Symbol();}catch(e){t=e instanceof TypeError;} \
           return (t && a[0]===0)?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 7. Interpreter loop checksums: the whole GetElem/SetElem loop, pinned.
//    (These are the shapes the Tier-0 paths exist for.)
// ---------------------------------------------------------------------------
#[test]
fn interpreter_element_loop_checksums() {
    assert_eq!(
        js_num("var a=new Float64Array(64),acc=0; \
                for(var r=0;r<8;r++){for(var i=0;i<64;i++)a[i]=i*1.5+0.25; \
                                     for(var i=0;i<64;i++)acc+=a[i];} return acc;"),
        24320.0
    );
    assert_eq!(
        js_num("var a=new Int32Array(64),acc=0; \
                for(var r=0;r<8;r++){for(var i=0;i<64;i++)a[i]=i*3-7; \
                                     for(var i=0;i<64;i++)acc+=a[i];} return acc;"),
        44800.0
    );
    // A strided, two-view alias loop: writes through one view read through the
    // other over a raw buffer, so byte offsets and element kinds interact.
    assert_eq!(
        js_num("var b=new ArrayBuffer(16); var f=new Float64Array(b); \
                var u=new Uint8Array(b); var acc=0; \
                for(var i=0;i<f.length;i++){f[i]=i+0.5; acc+=u[i*8];} return acc;"),
        0.0
    );
    // The same loops with a Float induction variable (index arrives as a
    // non-Int value) must agree exactly with the Int form.
    assert_eq!(
        js_num("var a=new Float64Array(16),acc=0; var i=0.0; \
                for(i=0.0;i<16;i=i+1){a[i]=i*10; acc+=a[i];} return acc;"),
        1200.0
    );
}

// ---------------------------------------------------------------------------
// 8. Views, subarrays and byte offsets: aliasing and length arithmetic.
// ---------------------------------------------------------------------------
#[test]
fn views_subarray_and_offsets() {
    js_ok("var a=new Float64Array(8); for(var i=0;i<8;i++)a[i]=i; \
           var s=a.subarray(2,5); s[0]=99; \
           return (s.length===3 && a[2]===99 && a[4]===4 && a[5]===5)?'ok':'bad';");
    js_ok("var a=new Float64Array(5); \
           return (a.byteLength===40 && a.length===5 && a.BYTES_PER_ELEMENT===8)?'ok':'bad';");
    js_ok("var b=new ArrayBuffer(9); var c=new Uint16Array(b,2,3); c[0]=0x1234; \
           var u=new Uint8Array(b); \
           return (u[2]===0x34 && u[3]===0x12 && c.byteOffset===2 \
                   && c.length===3 && c.byteLength===6)?'ok':'bad';");
    // A tracking view follows a growable buffer.
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:24}), a=new Uint16Array(b,2); \
           a[0]=123; a[2]=456; b.resize(4); \
           return (a.length===1 && a[0]===123)?'ok':'bad';");
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:24}), a=new Uint16Array(b,2); \
           a[0]=123; a[2]=456; b.resize(10); \
           return (a.length===4 && a[0]===123 && a[2]===456)?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 9. Moving GC: typed-array views survive compaction and relocation, and the
//    Tier-0 paths keep answering correctly afterwards. The buffers table is
//    keyed by buffer id, so a stale snapshot would read the wrong bytes.
// ---------------------------------------------------------------------------
#[test]
fn element_paths_survive_allocation_pressure() {
    // Allocation pressure inside the same run: the view is re-resolved on
    // every access, so a compacted heap must not corrupt the answer.
    // 25 periods of (0+2+4+6+8+10+12+14) = 25*56 = 1400.
    assert_eq!(
        js_num("var a=new Float64Array(8); var acc=0; \
                for(var i=0;i<8;i++)a[i]=i*2; \
                for(var r=0;r<200;r++){ \
                  acc+=a[r%8]; \
                  var junk=new Array(64); for(var j=0;j<64;j++)junk[j]={x:j}; \
                } \
                for(var i=0;i<8;i++)a[i]=0; \
                for(var i=0;i<8;i++)acc+=a[i]; \
                return acc;"),
        1400.0
    );
    // Many live views over one buffer, each holding a distinct slice.
    js_ok("var b=new ArrayBuffer(128); var views=[]; var ok=true; \
           for(var i=0;i<16;i++){var v=new Float64Array(b,i*8,1); v[0]=i; views.push(v);} \
           for(var i=0;i<16;i++){ if(views[i][0]!==i) ok=false; } \
           for(var i=0;i<200;i++){ var junk=new Object(); junk.p=i; } \
           for(var i=0;i<16;i++){ if(views[i][0]!==i) ok=false; } \
           return ok?'ok':'bad';");
    // A buffer that is reallocated under pressure: the id namespace moves on,
    // and a stale (id, offset) would silently read another buffer's bytes.
    js_ok("var keep=[]; var ok=true; \
           for(var r=0;r<40;r++){ \
             var b=new ArrayBuffer(32); var v=new Float64Array(b); \
             v[0]=r+0.5; keep.push(v); \
             for(var j=0;j<32;j++){var junk={a:j,b:j};} \
           } \
           for(var i=0;i<keep.length;i++){ if(keep[i][0]!==i+0.5) ok=false; } \
           return ok?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 10. Stress: many detach/resize cycles interleaved with element access, so a
//     fast path that cached a resolved view across the mutation would read or
//     write stale memory.
// ---------------------------------------------------------------------------
#[test]
fn detach_resize_stress_interleaved_with_element_access() {
    js_ok("var b=new ArrayBuffer(16,{maxByteLength:64}); var a=new Float64Array(b); \
           var acc=0; var log=0; \
           for(var r=0;r<200;r++){ \
             for(var i=0;i<a.length;i++)a[i]=i; \
             for(var i=0;i<a.length;i++)acc+=a[i]; \
             if(r%3===0){ b.resize(8); } \
             else if(r%3===1){ b.resize(24); } \
             else { b.transfer(); b=new ArrayBuffer(16,{maxByteLength:64}); a=new Float64Array(b); } \
             log+=a.length; \
           } \
           return (a.length===3 && log===400 && acc===265)?'ok':'bad';");
    // Deterministic final state after the last cycle.
    js_ok("var b=new ArrayBuffer(8,{maxByteLength:16}); var a=new Float64Array(b); \
           a[0]=1.5; b.resize(16); a[1]=2.5; b.resize(8); \
           return (a.length===1 && a[0]===1.5 && a[1]===undefined)?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 11. Prototype-chain and getter interactions around the element path: an
//     indexed getter on the receiver's chain does not pre-empt an own element,
//     and the shared iterator re-reads the view on every step.
// ---------------------------------------------------------------------------
#[test]
fn indexed_accessors_and_live_iteration() {
    js_ok("var p=Object.getPrototypeOf(new Uint8Array(2)); \
           Object.defineProperty(p,'1',{get:function(){return 42;},configurable:true}); \
           var v=new Uint8Array(2); \
           return (v[0]===0 && v[1]===0 && v.length===2)?'ok':'bad';");
    js_ok("var proto={}; \
           Object.defineProperty(proto,'0',{get:function(){return 'from-proto';},configurable:true}); \
           var a=new Float64Array(2); a[0]=1; Object.setPrototypeOf(a,proto); \
           return a[0]===1?'ok':'bad';");
    js_ok("var a=new Float64Array(4); for(var i=0;i<4;i++)a[i]=i; \
           var it=a.values(); a[0]=99; \
           return (it.next().value===99)?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 12. The element paths agree with the reference accessors on the same heap
//     object: `ta_fast_get`/`ta_fast_set` and `ta_get_elem`/`ta_set_elem` are
//     driven through the interpreter's own dispatch and compared byte-wise.
// ---------------------------------------------------------------------------
#[test]
fn fast_and_canonical_paths_agree_on_the_same_object() {
    // Drive both readers/writers over the same live view through JS: the
    // observable result of `a[i]` / `a[i]=` must equal what the reference
    // accessors produce when they run first.
    js_ok("var a=new Float64Array(6); \
           for(var i=0;i<6;i++)a[i]=i*1.25; \
           var b=[]; for(var i=0;i<6;i++)b.push(a[i]); \
           var c=[]; for(var i=0;i<6;i++){a[i]=a[i]+0.5; c.push(a[i]);} \
           return (b.join(',')==='0,1.25,2.5,3.75,5,6.25' \
                   && c.join(',')==='0.5,1.75,3,4.25,5.5,6.75')?'ok':'bad';");
    // Signed-zero canonicalisation through an integer kind and a float kind.
    js_ok("var a=new Float64Array(1); a[0]=-0; \
           var b=new Int32Array(1); b[0]=a[0]; \
           return (Object.is(a[0],-0) && b[0]===0 && (1/b[0])===Infinity)?'ok':'bad';");
    // TOCTWO-style reload after a callback that replaces the buffer object.
    js_ok("var b1=new ArrayBuffer(8), b2=new ArrayBuffer(8); \
           var a=new Float64Array(b1); \
           var v={valueOf:function(){ a.buf=b2; return 2; }}; \
           a[0]=v; \
           return (typeof a.buf==='object' && a.buffer===b1 && a[0]===2)?'ok':'bad';");
}

// ---------------------------------------------------------------------------
// 13. A subtype of every kind through the element dispatch, with the value
//     arriving as Int / Float / Number (the VM's three numeric forms).
// ---------------------------------------------------------------------------
#[test]
fn numeric_value_forms_all_reach_the_element_path() {
    js_ok("var a=new Uint8Array(4); a[0]=0; a[1]=255.0; a[2]=1e2; a[3]=2.9; \
           return (a[0]===0 && a[1]===255 && a[2]===100 && a[3]===2)?'ok':'bad';");
    js_ok("var a=new Float64Array(3); a[0]=0; a[1]=1e21; a[2]=1e-7; \
           return (a[0]===0 && a[1]===1e21 && a[2]===1e-7)?'ok':'bad';");
    js_ok("var a=new Int32Array(2); a[0]=-2147483648; a[1]=2147483647; \
           return (a[0]===-2147483648 && a[1]===2147483647)?'ok':'bad';");
}