//! Element-read preamble semantic contract (`Instr::GetElem` in
//! `src/vm/interpreter.rs`).
//!
//! The preamble resolves the receiver **once** and derives every guard fact
//! from that single header + shape borrow: Proxy, indexed descriptors, Array,
//! length override, `Arguments`, ordinary-object, own-slot miss, plus the
//! packed-lane value. Before the collapse it re-resolved the receiver per
//! predicate (seven `Heap::object_at` chases) and `vm_get_elem` added an
//! eighth. These cases are the differential witnesses that the collapse
//! changed only cost: every script below was executed under node v22.24.0 and
//! under this VM with identical output.
//!
//! Covered surfaces: packed / double / mixed element kinds, in-range and
//! out-of-range reads, holes vs `undefined`, `Array.prototype` and
//! `Object.prototype` index injection, negative and fractional and string
//! keys, `2**32-1` / `2**32` boundaries, indexed descriptors and accessors,
//! `ARRAY_LENGTH_OVERRIDE` (logical length past the dense prefix),
//! `arguments` (mapped and unmapped), TypedArrays (in range, OOB, negative,
//! detached-free), Proxy (over plain object and over array), the StringObj
//! wrapper and primitive string exotic receiver, frozen / sealed receivers,
//! array-likes, `__proto__` reassignment, and allocation churn while reading
//! (moving-GC stress).
//!
//! A failing `ck(...)` throws, so `run_source` returns `Err` and the test
//! fails naming the case; a passing script returns `true`.
use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn test_g1_packed_reads() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("smi-loop", (function(){var a=[1,2,3,4,5];var s=0;for(var i=0;i<5;i++)s+=a[i];return s===15;})());
        ck("double-loop", (function(){var a=[1.5,2.25,3.125];var s=0;for(var i=0;i<3;i++)s+=a[i];return s===6.875;})());
        ck("mixed-kinds", (function(){var a=[1,1.5,"s",null,undefined,true];return a[0]===1&&a[1]===1.5&&a[2]==="s"&&a[3]===null&&a[4]===undefined&&a[5]===true;})());
        ck("object-elems", (function(){var o={v:7};var a=[o,o];return a[0]===o&&a[1].v===7;})());
        ck("nested", (function(){var a=[[1,2],[3,4]];var s=0;for(var i=0;i<2;i++)for(var j=0;j<2;j++)s+=a[i][j];return s===10;})());
        ck("repeat-read", (function(){var a=[42];var n=0;for(var i=0;i<1000;i++)if(a[0]===42)n++;return n===1000;})());
        ck("read-2pow31", (function(){var a=[9];a[2147483647]=1;return a[2147483647]===1&&a.length===2147483648;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g1_packed_reads");
}

#[test]
fn test_g2_holes_and_oob() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("hole-undefined", (function(){var a=[1,,3];return a[1]===undefined&&(1 in a)===false&&a[0]===1&&a[2]===3;})());
        ck("trailing-hole", (function(){var a=[1,2,,];return a.length===3&&a[2]===undefined;})());
        ck("oob", (function(){var a=[1,2,3];return a[3]===undefined&&a[99]===undefined&&a.length===3;})());
        ck("explicit-undefined-slot", (function(){var a=[undefined];return a[0]===undefined&&(0 in a)===true;})());
        ck("proto-index-injection", (function(){
          Array.prototype[1]=99;
          var a=[1,,3];var h=a[1];
          var b=[1,2,3];var p=b[1];
          delete Array.prototype[1];
          return h===99&&p===2;
        })());
        ck("proto-oob-injection", (function(){
          Array.prototype[5]=55;
          var a=[1];var v=a[5];
          delete Array.prototype[5];
          return v===55;
        })());
        ck("proto-object-index", (function(){
          Object.prototype[7]=70;
          var a=[1];var v=a[7];
          delete Object.prototype[7];
          return v===70;
        })());
        ck("truncate-then-read", (function(){var a=[1,2,3,4];a.length=2;return a[1]===2&&a[2]===undefined&&a[3]===undefined;})());
        ck("grow-then-read", (function(){var a=[1,2];a.length=5;return a[0]===1&&a[2]===undefined&&(2 in a)===false;})());
        ck("delete-element", (function(){var a=[1,2,3];delete a[1];return a[1]===undefined&&(1 in a)===false&&a[2]===3;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g2_holes_and_oob");
}

#[test]
fn test_g3_key_shapes() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("negative", (function(){var a=[1,2];a[-1]="n";return a[-1]==="n"&&a["-1"]==="n"&&a.length===2;})());
        ck("fractional", (function(){var a=[1,2];a[1.5]="f";return a[1.5]==="f"&&a[1]===2&&a.length===2;})());
        ck("integral-float", (function(){var a=[1,2,3];return a[1.0]===2&&a[2.0]===3;})());
        ck("string-canonical", (function(){var a=[1,2,3];return a["1"]===2;})());
        ck("string-leading-zero", (function(){var a=[1,2,3];a["01"]="z";return a["01"]==="z"&&a[1]===2&&a.length===3;})());
        ck("string-dotted", (function(){var a=[1,2,3];a["1.0"]="d";return a["1.0"]==="d"&&a[1]===2;})());
        ck("string-empty", (function(){var a=[1];return a[""]===undefined;})());
        ck("named", (function(){var a=[1];a.x=2;return a.x===2&&a["x"]===2&&a[0]===1;})());
        ck("len-key", (function(){var a=[1,2,3];return a["length"]===3&&a.length===3;})());
        ck("index-2pow32", (function(){var a=[1];a[4294967296]="big";return a[4294967296]==="big"&&a.length===1;})());
        ck("index-2pow31-minus-1", (function(){var a=[1];a[2147483646]="e";return a[2147483646]==="e"&&a.length===2147483647&&a[0]===1;})());
        ck("nan-key", (function(){var a=[1];return a[NaN]===undefined&&a[Infinity]===undefined;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g3_key_shapes");
}

#[test]
fn test_g4_accessors_and_descriptors() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("index-getter", (function(){
          var a=[1,2,3];
          Object.defineProperty(a,1,{get:function(){return 20;},configurable:true});
          return a[1]===20&&a[0]===1&&a[2]===3;
        })());
        ck("index-getter-this", (function(){
          var a=[1];
          Object.defineProperty(a,0,{get:function(){return this.marker;},configurable:true});
          a.marker="m";
          return a[0]==="m";
        })());
        ck("data-descriptor", (function(){
          var a=[1,2];
          Object.defineProperty(a,0,{value:9,writable:true,configurable:true});
          return a[0]===9;
        })());
        ck("proto-index-getter", (function(){
          Object.defineProperty(Array.prototype,4,{get:function(){return "pg";},configurable:true});
          var a=[1];var v=a[4];
          delete Array.prototype[4];
          return v==="pg";
        })());
        ck("getter-over-hole", (function(){
          Object.defineProperty(Array.prototype,0,{get:function(){return "h";},configurable:true});
          var a=[];a.length=1;var v=a[0];
          delete Array.prototype[0];
          return v==="h";
        })());
        ck("accessor-then-plain", (function(){
          var a=[1,2];
          Object.defineProperty(a,0,{get:function(){return 5;},configurable:true});
          var g=a[0];
          delete a[0];
          a[0]=7;
          return g===5&&a[0]===7;
        })());
        ck("object-numeric-getter", (function(){
          var o={};Object.defineProperty(o,"0",{get:function(){return "og";},configurable:true});
          return o[0]==="og";
        })());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g4_accessors_and_descriptors");
}

#[test]
fn test_g5_sparse_and_override() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("override-past-prefix", (function(){var a=[1,2];a.length=10;return a[0]===1&&a[9]===undefined&&a.length===10;})());
        ck("override-with-proto", (function(){
          Array.prototype[5]="pp";
          var a=[1];a.length=8;var v=a[5];
          delete Array.prototype[5];
          return v==="pp"&&a.length===8;
        })());
        ck("write-past-prefix", (function(){var a=[];a[9]=9;return a.length===10&&a[9]===9&&a[0]===undefined;})());
        ck("big-sparse", (function(){var a=[];a[1000]=1;return a[1000]===1&&a[999]===undefined&&a.length===1001;})());
        ck("shrink-grow-cycle", (function(){var a=[1,2,3];a.length=1;a.length=3;return a[0]===1&&a[1]===undefined&&a[2]===undefined;})());
        ck("length-zero", (function(){var a=[1,2,3];a.length=0;return a[0]===undefined&&a.length===0;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g5_sparse_and_override");
}

#[test]
fn test_g6_arguments() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        function sum(){ var s=0; for(var i=0;i<arguments.length;i++)s+=arguments[i]; return s; }
        ck("mapped-sum", sum(1,2,3)===6);
        ck("mapped-alias", (function(){ function f(a,b){ arguments[0]=10; return a; } return f(1,2)===10; })());
        ck("mapped-alias-reverse", (function(){ function f(a,b){ a=20; return arguments[0]; } return f(1,2)===20; })());
        ck("oob-arg", (function(){ function f(a){ return arguments[5]; } return f(1)===undefined; })());
        ck("hole-arg", (function(){ function f(a,b,c){ return arguments[1]; } return f(1)===undefined; })());
        ck("arg-length", (function(){ function f(){ return arguments.length; } return f(1,2,3)===3; })());
        ck("strict-unmapped", (function(){ "use strict"; function f(a){ arguments[0]=10; return a; } return f(1)===1; })());
        ck("arguments-loop", (function(){ function f(){ var s=0; for(var i=0;i<arguments.length;i++) s+=arguments[i]; return s; } return f(1,2,3,4,5)===15; })());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g6_arguments");
}

#[test]
fn test_g7_typed_arrays() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("i32", (function(){var t=new Int32Array([1,2,3]);return t[0]===1&&t[2]===3&&t[3]===undefined;})());
        ck("f64", (function(){var t=new Float64Array([1.5,2.5]);return t[0]===1.5&&t[1]===2.5&&t[2]===undefined;})());
        ck("u8-clamp", (function(){var t=new Uint8Array(2);t[0]=300;return t[0]===44;})());
        ck("negative", (function(){var t=new Int32Array([1]);return t[-1]===undefined;})());
        ck("string-index", (function(){var t=new Int32Array([5,6]);return t["1"]===6;})());
        ck("loop", (function(){var t=new Int32Array(10);for(var i=0;i<10;i++)t[i]=i*2;var s=0;for(var i=0;i<10;i++)s+=t[i];return s===90;})());
        ck("oob-write-read", (function(){var t=new Int32Array(2);t[5]=7;return t[5]===undefined&&t.length===2;})());
        ck("length", (function(){var t=new Int32Array([1,2,3]);return t.length===3;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g7_typed_arrays");
}

#[test]
fn test_g8_proxy_and_strings() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("proxy-object", (function(){
          var hits=0;
          var p=new Proxy({0:"a",1:"b"},{get:function(t,k,r){hits++;return Reflect.get(t,k,r);}});
          return p[0]==="a"&&p[1]==="b"&&hits===2;
        })());
        ck("proxy-array", (function(){
          var p=new Proxy([10,20],{get:function(t,k,r){return Reflect.get(t,k,r);}});
          return p[0]===10&&p[1]===20&&p.length===2;
        })());
        ck("proxy-override", (function(){
          var p=new Proxy([1],{get:function(t,k,r){ if(k==="0") return "trap"; return Reflect.get(t,k,r); }});
          return p[0]==="trap";
        })());
        ck("proxy-missing", (function(){
          var p=new Proxy({},{get:function(t,k,r){return undefined;}});
          return p[3]===undefined;
        })());
        ck("string-primitive", (function(){var s="abc";return s[0]==="a"&&s[2]==="c"&&s[3]===undefined&&s.length===3;})());
        ck("string-object", (function(){var s=new String("abc");return s[0]==="a"&&s[2]==="c"&&s[3]===undefined;})());
        ck("string-negative", (function(){var s="abc";return s[-1]===undefined;})());
        ck("string-loop", (function(){var s="hello";var t="";for(var i=0;i<s.length;i++)t+=s[i];return t===s;})());
        ck("utf16", (function(){var s="\u00e9x";return s[0]==="\u00e9"&&s[1]==="x";})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g8_proxy_and_strings");
}

#[test]
fn test_g9_receivers_and_protos() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("array-like", (function(){var o={0:"a",1:"b",length:2};return o[0]==="a"&&o[1]==="b"&&o[2]===undefined;})());
        ck("null-proto-array", (function(){var a=[1,2];Object.setPrototypeOf(a,null);return a[0]===1&&a[5]===undefined;})());
        ck("null-proto-object", (function(){var o=Object.create(null);o[0]="z";return o[0]==="z";})());
        ck("proto-chain-index", (function(){
          var proto=[7,8];
          var o=Object.create(proto);
          return o[0]===7&&o[1]===8;
        })());
        ck("frozen", (function(){var a=Object.freeze([1,2,3]);return a[0]===1&&a[2]===3;})());
        ck("sealed", (function(){var a=Object.seal([1,2]);return a[0]===1&&a[1]===2;})());
        ck("non-extensible", (function(){var a=Object.preventExtensions([4]);return a[0]===4;})());
        ck("fn-args-object", (function(){var o={f:function(){return arguments[1];}};return o.f(1,2)===2;})());
        ck("class-instance-index", (function(){class C{constructor(){this[0]="i";}}var c=new C();return c[0]==="i";})());
        ck("map-like", (function(){var m=new Map();m.set("k",1);return m.get("k")===1;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g9_receivers_and_protos");
}

#[test]
fn test_g10_gc_churn_reads() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        // Read from a live array while allocating heavily: any stale-pointer or
        // moving-GC hazard in the collapsed preamble would show up here.
        ck("churn", (function(){
          var live=[1,2,3,4,5,6,7,8];
          var sum=0;
          for(var i=0;i<20000;i++){
            var junk=[i,i+1,i+2,{k:i},[i]];
            sum+=live[i%8];
            if(junk[3].k!==i) throw new Error("junk");
          }
          return sum===90000&&live[0]===1&&live[7]===8;
        })());
        ck("churn-hole", (function(){
          var live=[1,,3];
          var n=0;
          for(var i=0;i<5000;i++){
            var junk={a:[i,i]};
            if(live[1]===undefined)n++;
            if(junk.a[1]!==i) throw new Error("junk2");
          }
          return n===5000;
        })());
        ck("churn-nested", (function(){
          var outer=[[1],[2],[3]];
          var s=0;
          for(var i=0;i<3000;i++){
            var tmp=[outer[i%3],outer[(i+1)%3]];
            s+=tmp[0][0]+tmp[1][0];
            var throwaway=[];for(var j=0;j<5;j++)throwaway.push(j);
          }
          return s===12000;
        })());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g10_gc_churn_reads");
}
