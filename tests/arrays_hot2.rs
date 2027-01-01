//! Array element hot-path semantic contract (`src/vm/ops_arrays.rs`).
//!
//! Every case below is a differential witness: the same program was executed
//! under node v22.24.0 and under this VM and both produced identical output
//! (see the writer-arrays2 report). The cases cover exactly the surfaces the
//! element fast paths touch: packed-smi / packed-double / mixed element kinds,
//! in-range reads and writes, append and growth, holes versus `undefined`,
//! `length` edges (truncation, extension, `2**32-1`, `2**32`, fractional,
//! string, object), `ARRAY_LENGTH_OVERRIDE` (a logical length longer than the
//! dense prefix), indexed descriptors and accessors, `Array.prototype` /
//! `Object.prototype` mutation, `@@species`, frozen / sealed /
//! non-extensible receivers, Proxy, TypedArrays, `arguments`, and the
//! `2**32-1` index boundary.
//!
//! A failing `ck(...)` throws, so `run_source` returns `Err` and the test fails
//! with the case name; a passing script returns `true`.
use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn test_g10_mixed() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("kind-transition", (function(){var a=[];a[0]=1;var k1=a.length;a[1]=1.5;a[2]="s";a[3]=null;a[4]=undefined;a[5]={};return a.length===6&&a[0]===1&&a[1]===1.5&&a[2]==="s"&&a[3]===null&&(4 in a)&&a[5]!==null;})());
        ck("hole-then-fill", (function(){var a=[];a[3]=1;var h=!(0 in a);a[0]=2;a[1]=3;a[2]=4;return h&&a.length===4&&a.join(",")==="2,3,4,1";})());
        ck("shrink-grow", (function(){var a=[1,2,3,4];a.length=2;a.length=4;return a.length===4&&!(2 in a)&&a[0]===1;})());
        ck("write-hole-proto-setter", (function(){
          var got=null;
          Object.defineProperty(Array.prototype,1,{set:function(v){got=v;},get:function(){return "g";},configurable:true});
          var a=[1];a.length=3;a[1]=5;
          var r=got;delete Array.prototype[1];
          return r===5;
        })());
        ck("append-proto-setter", (function(){
          var got=null;
          Object.defineProperty(Array.prototype,2,{set:function(v){got=v;},get:function(){return 0;},configurable:true});
          var a=[1,2];a[2]=5;
          var r=got;delete Array.prototype[2];
          return r===5;
        })());
        ck("write-beyond-proto", (function(){
          Object.defineProperty(Array.prototype,10,{value:3,writable:true,configurable:true});
          var a=[1];a[10]=5;
          var v=a[10];delete Array.prototype[10];
          return v===5&&a.length===11;
        })());
        ck("forof-mutate", (function(){var a=[1,2,3];var s=0;for(var v of a){s+=v;if(v===1)a[2]=30;}return s===33;})());
        ck("forin", (function(){var a=[10,20];var ks=[];for(var k in a)ks.push(k);return ks.join(",")==="0,1";})());
        ck("nested-arrays", (function(){var a=[[1,2],[3,4]];var s=0;for(var i=0;i<a.length;i++)for(var j=0;j<a[i].length;j++)s+=a[i][j];return s===10;})());
        ck("mixed-read-loop", (function(){var a=[1,2.5,"x",null,undefined,true,{},[1]];var n=0;for(var i=0;i<a.length;i++)if(a[i]!==undefined)n++;return n===7;})());
        ck("large-append-loop", (function(){var a=[];for(var i=0;i<5000;i++)a[i]=i;var s=0;for(var j=0;j<5000;j++)s+=a[j];return s===12497500&&a.length===5000;})());
        ck("push-many", (function(){var a=[];for(var i=0;i<1000;i++)a.push(i);return a.length===1000&&a[999]===999;})());
        ck("pop-all", (function(){var a=[];for(var i=0;i<1000;i++)a.push(i);for(var j=0;j<1000;j++)a.pop();return a.length===0;})());
        ck("unshift-many", (function(){var a=[];for(var i=0;i<50;i++)a.unshift(i);return a.length===50&&a[0]===49&&a[49]===0;})());
        ck("sort-stability", (function(){var a=[{k:1,v:"a"},{k:1,v:"b"},{k:0,v:"c"}];a.sort(function(x,y){return x.k-y.k;});return a[2].v==="b"&&a[1].v==="a";})());
        ck("sort-default-mixed", (function(){var a=[10,9,1];a.sort();return a.join(",")==="1,10,9";})());
        ck("reverse-holes", (function(){var a=[1,,3,,5];a.reverse();return a.length===5&&a[0]===5&&!(1 in a)&&a[2]===3;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g10_mixed");
}

#[test]
fn test_g11_guarded() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("indexed-descriptor-set", (function(){
          var a=[1,2];var got=0;
          Object.defineProperty(a,1,{set:function(v){got=v;},get:function(){return 99;},configurable:true});
          a[1]=7;
          return got===7&&a[1]===99;
        })());
        ck("nonwritable-sloppy", (function(){
          var a=[1];Object.defineProperty(a,0,{value:1,writable:false});
          a[0]=9;return a[0]===1;
        })());
        ck("nonwritable-strict", (function(){
          "use strict";var a=[1];Object.defineProperty(a,0,{value:1,writable:false});
          try{a[0]=9;return false;}catch(e){return e instanceof TypeError;}
        })());
        ck("length-override-in-range", (function(){
          var a=[1,2,3];a.length=10;
          a[1]=9;
          return a.length===10&&a[1]===9&&a[5]===undefined&&!(5 in a);
        })());
        ck("length-override-append", (function(){
          var a=[1,2,3];a.length=5;
          a[5]=6;
          return a.length===6&&a[5]===6;
        })());
        ck("length-override-push", (function(){
          var a=[1,2];a.length=4;var n=a.push(9);
          return n===5&&a.length===5&&a[4]===9;
        })());
        ck("length-override-pop", (function(){
          var a=[1,2];a.length=4;var v=a.pop();
          return a.length===3&&v===undefined;
        })());
        ck("named-prop-then-write", (function(){
          var a=[1];a.foo="bar";a[1]=2;
          return a.length===2&&a[1]===2&&a.foo==="bar";
        })());
        ck("named-prop-loop", (function(){
          var a=[];a.tag="t";for(var i=0;i<100;i++)a[i]=i;
          return a.length===100&&a[99]===99&&a.tag==="t";
        })());
        ck("sparse-then-dense", (function(){
          var a=[];a[5000]=1;var h=a.length;for(var i=0;i<10;i++)a[i]=i;
          return h===5001&&a.length===5001&&a[0]===0&&a[9]===9&&a[5000]===1;
        })());
        ck("dense-grow-limit", (function(){
          var a=[1];a[16384]=2;
          return a.length===16385&&a[16384]===2;
        })());
        ck("dense-grow-beyond", (function(){
          var a=[1];a[16385]=2;
          return a.length===16386&&a[16385]===2&&a[0]===1;
        })());
        ck("descriptor-then-grow", (function(){
          var a=[1];Object.defineProperty(a,0,{value:1,writable:false});
          a[5]=6;
          return a.length===6&&a[5]===6&&a[0]===1;
        })());
        ck("frozen-then-read", (function(){
          var a=[1,2,3];Object.freeze(a);var s=0;
          for(var i=0;i<a.length;i++)s+=a[i];
          return s===6&&a.length===3;
        })());
        ck("sealed-grow-denied", (function(){
          var a=[1];Object.seal(a);a[1]=2;
          return a.length===1&&!(1 in a);
        })());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g11_guarded");
}

#[test]
fn test_g12_boundary() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("write-max-idx", (function(){var a=[];a[4294967294]=1;return a.length===4294967295&&a[4294967294]===1;})());
        ck("write-2p32", (function(){var a=[1];a[4294967295]=2;return a.length===1&&a[4294967295]===2;})());
        ck("write-2p32-str", (function(){var a=[1];a["4294967295"]="x";return a.length===1&&a["4294967295"]==="x";})());
        ck("read-2p32", (function(){var a=[1];return a[4294967295]===undefined;})());
        ck("len-2p32-1", (function(){var a=[];a.length=4294967295;return a.length===4294967295&&a[4294967294]===undefined;})());
        ck("len-2p32", (function(){var a=[];try{a.length=4294967296;return false;}catch(e){return e instanceof RangeError;}})());
        ck("write-after-len-max", (function(){var a=[];a.length=4294967295;a[0]=1;return a.length===4294967295&&a[0]===1;})());
        ck("push-at-len-max", (function(){var a=[];a.length=4294967295;try{a.push(1);return false;}catch(e){return e instanceof RangeError;}})());
        ck("neg-zero-idx", (function(){var a=[1];a[-0]=5;return a[0]===5&&a.length===1;})());
        ck("huge-str-key", (function(){var a=[1];a["999999999999999999999"]=2;return a.length===1&&a["999999999999999999999"]===2;})());
        ck("float-idx", (function(){var a=[1,2,3];var v=a[1.0];return v===2;})());
        ck("bool-key", (function(){var a=[1];a[true]=2;return a.length===1&&a["true"]===2;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g12_boundary");
}

#[test]
fn test_g1_packed_smi() {
    let src = r#"
        var log=[];
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        var a=[1,2,3,4,5];
        ck("read", a[0]===1 && a[4]===5 && a[5]===undefined && a[-1]===undefined);
        ck("len", a.length===5);
        a[2]=30; ck("write", a[2]===30 && a.length===5);
        a[5]=60; ck("append", a.length===6 && a[5]===60);
        a[9]=90; ck("grow-holes", a.length===10 && !(7 in a) && a[7]===undefined);
        ck("push", a.push(100)===11 && a[10]===100);
        ck("pop", a.pop()===100 && a.length===10);
        ck("shift", a.shift()===1 && a.length===9 && a[0]===2);
        ck("unshift", a.unshift(0,1)===11 && a[0]===0 && a[1]===1);
        ck("indexOf", a.indexOf(30)===3 && a.indexOf(999)===-1);
        ck("includes", a.includes(60)===true);
        ck("join", a.slice(0,3).join(",")==="0,1,2");
        ck("reverse", [1,2,3].reverse().join("")==="321");
        ck("fill", [1,2,3].fill(7,1).join("")==="177");
        ck("copyWithin", [1,2,3,4,5].copyWithin(0,3).join("")==="45345");
        ck("slice", [1,2,3,4].slice(1,3).join("")==="23");
        ck("splice", (function(){var x=[1,2,3,4];var r=x.splice(1,2,9);return r.join("")==="23"&&x.join("")==="194";})());
        ck("concat", [1,2].concat([3],[4,5]).join("")==="12345");
        ck("sort", [3,1,2].sort().join("")==="123");
        ck("lastIndexOf", [1,2,1].lastIndexOf(1)===2);
        ck("at", [1,2,3].at(-1)===3);
        ck("entries", (function(){var s="";for(const [i,v] of [7,8].entries())s+=i+":"+v;return s==="0:71:8";})());
        ck("keys", (function(){var s="";for(const k of [7,8].keys())s+=k;return s==="01";})());
        ck("values", (function(){var s=0;for(const v of [7,8].values())s+=v;return s===15;})());
        ck("destructure", (function(){var [p,,q]=[1,2,3];return p===1&&q===3;})());
        ck("spread", [0,...[1,2],3].join("")==="0123");
        ck("from", Array.from([1,2,3]).length===3);
        ck("isArray", Array.isArray(a)===true && Array.isArray({})===false);
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g1_packed_smi");
}

#[test]
fn test_g2_packed_double() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        var d=[0.5,1.5,-0.0,3.25,1e21,NaN,Infinity,-Infinity];
        ck("read", d[0]===0.5 && d[1]===1.5 && d[5]!==d[5]);
        ck("negzero", 1/d[2]===-Infinity);
        ck("len", d.length===8);
        d[8]=2.5; ck("append", d.length===9 && d[8]===2.5);
        d[1]=9.75; ck("write", d[1]===9.75);
        ck("push", d.push(0.125)===10 && d[9]===0.125);
        ck("pop", d.pop()===0.125 && d.length===9);
        ck("sum", (function(){var s=0;for(var i=0;i<3;i++)s+=d[i];return s===9.75+(-0)+0.5+0;})());
        ck("join", [1.5,2.5].join("|")==="1.5|2.5");
        ck("slice", d.slice(0,2).length===2);
        ck("indexOf-nan", [NaN].indexOf(NaN)===-1);
        ck("includes-nan", [NaN].includes(NaN)===true);
        ck("sort-num", [3.5,1.5,2.5].sort(function(x,y){return x-y;}).join(",")==="1.5,2.5,3.5");
        ck("int32conv", (function(){var x=[2147483647];x[0]=x[0]+1;return x[0]===2147483648;})());
        ck("mixed-transition", (function(){var m=[1,2,3];m[1]=1.5;m[2]="s";m[3]={};return m.length===4&&m[1]===1.5&&m[2]==="s"&&typeof m[3]==="object";})());
        ck("double-to-smi", (function(){var m=[1.5,2.5];m[0]=1;m[1]=2;return m[0]===1&&m[1]===2;})());
        ck("reduce", [1.5,2.5].reduce(function(a,b){return a+b;},0)===4);
        ck("map", [1.5,2.5].map(function(v){return v*2;}).join(",")==="3,5");
        ck("filter", [1.5,2.5,3.5].filter(function(v){return v>2;}).join(",")==="2.5,3.5");
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g2_packed_double");
}

#[test]
fn test_g3_holey() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        var h=new Array(4);
        ck("len", h.length===4);
        ck("holes", !(0 in h) && !(3 in h));
        ck("read", h[0]===undefined && h[3]===undefined);
        h[2]=7;
        ck("own", (2 in h) && h[2]===7 && !(1 in h));
        ck("len2", h.length===4);
        ck("foreach-skips", (function(){var n=0;h.forEach(function(){n++;});return n===1;})());
        ck("map-keeps-holes", (function(){var m=h.map(function(v){return v*2;});return m.length===4&&!(0 in m)&&m[2]===14&&!(1 in m);})());
        ck("keys", Object.keys(h).join(",")==="2");
        ck("delete-holes", (function(){var x=[1,2,3];delete x[1];return x.length===3&&!(1 in x)&&x[1]===undefined;})());
        ck("undefined-vs-hole", (function(){var x=[undefined];var y=new Array(1);return (0 in x)&&!(0 in y)&&x[0]===undefined&&y[0]===undefined;})());
        ck("hole-spread", (function(){var x=[1,,3];var y=[...x];return y.length===3&&(1 in y)&&y[1]===undefined&&y[2]===3;})());
        ck("hole-join", [1,,3].join("-")==="1--3");
        ck("hole-slice", (function(){var s=[1,,3].slice(0);return s.length===3&&!(1 in s);})());
        ck("hole-indexof", [1,,3].indexOf(undefined)===-1);
        ck("hole-includes", [1,,3].includes(undefined)===true);
        ck("hole-reduce", (function(){var n=0;var t=[1,,3].reduce(function(a,b){n++;return a+b;},0);return n===2&&t===4;})());
        ck("hole-fill", (function(){var x=new Array(3);x.fill(5);return x.length===3&&x[0]===5&&x[2]===5;})());
        ck("hole-reverse", (function(){var x=[1,,3];x.reverse();return x.length===3&&x[0]===3&&!(1 in x)&&x[2]===1;})());
        ck("length-truncate", (function(){var x=[1,2,3,4,5];x.length=2;return x.length===2&&x[0]===1&&x[2]===undefined&&!(2 in x);})());
        ck("length-extend", (function(){var x=[1,2];x.length=5;return x.length===5&&x[2]===undefined&&!(2 in x);})());
        ck("length-zero", (function(){var x=[1,2];x.length=0;return x.length===0&&x[0]===undefined;})());
        ck("holey-for", (function(){var x=new Array(3);x[1]=5;var s=0;for(var i=0;i<x.length;i++){s+=(x[i]===undefined?0:x[i]);}return s===5;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g3_holey");
}

#[test]
fn test_g4_length_edges() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        var a=[];
        ck("empty", a.length===0 && a[0]===undefined);
        ck("len-neg", (function(){try{a.length=-1;return false;}catch(e){return e instanceof RangeError;}})());
        ck("len-frac", (function(){try{a.length=1.5;return false;}catch(e){return e instanceof RangeError;}})());
        ck("len-nan", (function(){try{a.length=NaN;return false;}catch(e){return e instanceof RangeError;}})());
        ck("len-str", (function(){a.length="3";return a.length===3&&a[0]===undefined;})());
        ck("len-str2", (function(){var b=[1,2,3];b.length="1";return b.length===1;})());
        ck("len-obj", (function(){var b=[1,2];try{b.length={valueOf:function(){return 1;}};return b.length===1;}catch(e){return false;}})());
        ck("len-max", (function(){var b=[];b.length=4294967295;return b.length===4294967295;})());
        ck("len-over", (function(){var b=[];try{b.length=4294967296;return false;}catch(e){return e instanceof RangeError;}})());
        ck("idx-max", (function(){var b=[1];b[4294967294]=5;return b.length===4294967295;})());
        ck("idx-2p32", (function(){var b=[1];b[4294967295]=5;return b.length===1&&b[4294967295]===5;})());
        ck("idx-2p32b", (function(){var b=[1];b["4294967295"]=7;return b.length===1&&b["4294967295"]===7;})());
        ck("idx-neg", (function(){var b=[1];b[-1]=9;return b.length===1&&b[-1]===9;})());
        ck("idx-frac", (function(){var b=[1];b[1.5]=9;return b.length===1&&b["1.5"]===9;})());
        ck("idx-str", (function(){var b=[1];b["2"]=9;return b.length===3&&b[2]===9;})());
        ck("idx-leading-zero", (function(){var b=[1];b["01"]=9;return b.length===1&&b["01"]===9;})());
        ck("idx-oob-read", (function(){var b=[1];return b[1000000]===undefined;})());
        ck("truncate-holey", (function(){var b=[1,2,3];b.length=1;b.length=3;return b.length===3&&!(1 in b)&&!(2 in b);})());
        ck("delete-last", (function(){var b=[1,2,3];delete b[2];return b.length===3&&!(2 in b);})());
        ck("len-after-pop", (function(){var b=[1,2];b.pop();b.pop();return b.length===0;})());
        ck("len-after-pop-empty", (function(){var b=[];return b.pop()===undefined&&b.length===0;})());
        ck("len-after-shift-empty", (function(){var b=[];return b.shift()===undefined&&b.length===0;})());
        ck("big-length-loop", (function(){var b=new Array(100000);b[99999]=1;return b.length===100000&&b[99999]===1&&b[0]===undefined;})());
        ck("sparse-write-beyond", (function(){var b=[1];b[20000]=2;return b.length===20001&&b[20000]===2&&b[10000]===undefined;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g4_length_edges");
}

#[test]
fn test_g5_proto() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("proto-data", (function(){Array.prototype[3]=42;var a=[1,2];var v=a[3];delete Array.prototype[3];return v===42;})());
        ck("own-shadows", (function(){Array.prototype[1]=99;var a=[1,2];var v=a[1];delete Array.prototype[1];return v===2;})());
        ck("hole-sees-proto", (function(){Array.prototype[1]=77;var a=[1];a.length=3;var v=a[1];delete Array.prototype[1];return v===77&&!(1 in a);})());
        ck("proto-after-append", (function(){Array.prototype[1]=5;var a=[];a[0]=1;var v=a[1];delete Array.prototype[1];return v===5;})());
        ck("proto-getter", (function(){var hits=0;Object.defineProperty(Array.prototype,2,{get:function(){hits++;return 33;},configurable:true});var a=[1];a.length=4;var v=a[2];delete Array.prototype[2];return v===33&&hits===1;})());
        ck("proto-in", (function(){Array.prototype[0]=9;var a=new Array(1);var r=(0 in a);delete Array.prototype[0];return r===true;})());
        ck("proto-chain-obj", (function(){Object.prototype[2]=11;var a=[1];a.length=3;var v=a[2];delete Object.prototype[2];return v===11;})());
        ck("null-proto", (function(){var a=[1,2];Object.setPrototypeOf(a,null);var v=a[0];var w=a[5];return v===1&&w===undefined;})());
        ck("proto-push-still-works", (function(){Array.prototype[0]=9;var a=[];var n=a.push(1);delete Array.prototype[0];return n===1&&a[0]===1&&a.length===1;})());
        ck("proto-indexof", (function(){Array.prototype[0]=9;var a=new Array(2);var r=a.indexOf(9);delete Array.prototype[0];return r===0;})());
        ck("proto-join", (function(){Array.prototype[0]=9;var a=new Array(2);var s=a.join(",");delete Array.prototype[0];return s==="9,";})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g5_proto");
}

#[test]
fn test_g6_accessors() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("own-getter", (function(){
          var a=[1,2,3];var hits=0;
          Object.defineProperty(a,1,{get:function(){hits++;return 42;},configurable:true});
          var v=a[1];
          return v===42&&hits===1&&a.length===3&&(1 in a);
        })());
        ck("own-getter-desc", (function(){
          var a=[1];Object.defineProperty(a,0,{get:function(){return 5;},configurable:true});
          var d=Object.getOwnPropertyDescriptor(a,0);
          return typeof d.get==="function"&&d.value===undefined;
        })());
        ck("own-setter", (function(){
          var a=[1];var got=0;
          Object.defineProperty(a,0,{get:function(){return got;},set:function(v){got=v*2;},configurable:true});
          a[0]=7;return got===14&&a[0]===14;
        })());
        ck("getter-in-loop", (function(){
          var a=[0,0,0,0];var hits=0;
          for(var i=0;i<4;i++){Object.defineProperty(a,i,{get:function(){hits++;return i;},configurable:true});}
          var s=0;for(var j=0;j<4;j++)s+=a[j];
          return hits===4;
        })());
        ck("descriptor-writable", (function(){
          var a=[1];Object.defineProperty(a,0,{value:1,writable:false,configurable:true});
          a[0]=9;
          return a[0]===1;
        })());
        ck("accessor-read-length", (function(){
          var a=[1,2];Object.defineProperty(a,0,{get:function(){return 9;},configurable:true});
          return a.length===2;
        })());
        ck("define-property-length", (function(){
          var a=[1,2,3];
          Object.defineProperty(a,"length",{value:1,writable:true,configurable:false});
          return a.length===1&&a[2]===undefined;
        })());
        ck("getOwnPropertyNames", (function(){
          var a=[1,2];a.x=3;
          return Object.getOwnPropertyNames(a).join(",")==="0,1,length,x";
        })());
        ck("hasOwn", (function(){var a=[1];return Object.prototype.hasOwnProperty.call(a,0)===true&&Object.prototype.hasOwnProperty.call(a,1)===false;})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g6_accessors");
}

#[test]
fn test_g7_species_frozen() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        class Sub extends Array { static get [Symbol.species]() { return Array; } }
        ck("species-map", (function(){var s=new Sub();s.push(1,2);var m=s.map(function(v){return v*2;});return Array.isArray(m)&&!(m instanceof Sub)&&m.join(",")==="2,4";})());
        ck("species-slice", (function(){var s=new Sub();s.push(1,2,3);var m=s.slice(0,2);return !(m instanceof Sub)&&m.join(",")==="1,2";})());
        ck("species-filter", (function(){var s=new Sub();s.push(1,2,3);var m=s.filter(function(v){return v>1;});return !(m instanceof Sub)&&m.length===2;})());
        ck("subclass-push", (function(){var s=new Sub();s.push(1);s[1]=2;return s.length===2&&s[1]===2;})());
        ck("frozen-write", (function(){var a=[1,2,3];Object.freeze(a);a[0]=9;return a[0]===1&&a.length===3;})());
        ck("frozen-push", (function(){var a=[1,2,3];Object.freeze(a);try{a.push(4);return false;}catch(e){return e instanceof TypeError;}})());
        ck("frozen-pop", (function(){var a=[1,2,3];Object.freeze(a);try{a.pop();return false;}catch(e){return e instanceof TypeError;}})());
        ck("frozen-length", (function(){var a=[1,2];Object.freeze(a);a.length=5;return a.length===2;})());
        ck("isFrozen", (function(){var a=[1];Object.freeze(a);return Object.isFrozen(a)===true;})());
        ck("sealed-write", (function(){var a=[1,2];Object.seal(a);a[0]=9;a[2]=7;return a[0]===9&&a.length===2&&!(2 in a);})());
        ck("sealed-push", (function(){var a=[1];Object.seal(a);try{a.push(2);return false;}catch(e){return e instanceof TypeError;}})());
        ck("preventExtensions-write", (function(){var a=[1,2];Object.preventExtensions(a);a[0]=5;a[2]=6;return a[0]===5&&a.length===2;})());
        ck("frozen-read", (function(){var a=[1,2,3];Object.freeze(a);var s=0;for(var i=0;i<a.length;i++)s+=a[i];return s===6;})());
        ck("strict-frozen-throws", (function(){"use strict";var a=[1];Object.freeze(a);try{a[0]=2;return false;}catch(e){return e instanceof TypeError;}})());
        ck("frozen-slice", (function(){var a=[1,2,3];Object.freeze(a);return a.slice(1).join(",")==="2,3";})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g7_species_frozen");
}

#[test]
fn test_g8_proxy() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("proxy-get", (function(){
          var log=[];var t=[1,2,3];
          var p=new Proxy(t,{get:function(o,k,r){log.push(String(k));return o[k];}});
          var v=p[1];
          return v===2&&log.join(",")==="1";
        })());
        ck("proxy-set", (function(){
          var t=[1,2];var seen=[];
          var p=new Proxy(t,{set:function(o,k,v){seen.push(k+"="+v);o[k]=v;return true;}});
          p[0]=5;
          return t[0]===5&&seen.join(",")==="0=5";
        })());
        ck("proxy-len", (function(){
          var p=new Proxy([1,2,3],{get:function(o,k){return o[k];}});
          return p.length===3;
        })());
        ck("proxy-has", (function(){
          var p=new Proxy([1,2],{has:function(o,k){return k in o;}});
          return (0 in p)===true&&(5 in p)===false;
        })());
        ck("proxy-ownkeys", (function(){
          var p=new Proxy([1,2],{});
          return Object.keys(p).join(",")==="0,1";
        })());
        ck("proxy-push", (function(){
          var t=[];var p=new Proxy(t,{set:function(o,k,v){o[k]=v;return true;},get:function(o,k){var v=o[k];return typeof v==="function"?v.bind(o):v;}});
          p.push(4);
          return t.length===1&&t[0]===4;
        })());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g8_proxy");
}

#[test]
fn test_g9_typed_arguments() {
    let src = r#"
        function ck(name,cond){ if(!cond) throw new Error("FAIL "+name); }
        ck("i32-basic", (function(){var a=new Int32Array(4);a[0]=1;a[1]=2.9;a[2]=-1;return a[0]===1&&a[1]===2&&a[2]===-1&&a[3]===0;})());
        ck("i32-oob", (function(){var a=new Int32Array(2);a[5]=9;return a.length===2&&a[5]===undefined&&a[0]===0;})());
        ck("i32-wrap", (function(){var a=new Int32Array(1);a[0]=4294967296+7;return a[0]===7;})());
        ck("f64", (function(){var a=new Float64Array(3);a[0]=1.5;a[1]=NaN;return a[0]===1.5&&a[1]!==a[1]&&a[2]===0;})());
        ck("f64-len", (function(){var a=new Float64Array(3);return a.length===3&&a.byteLength===24;})());
        ck("u8", (function(){var a=new Uint8Array(2);a[0]=300;return a[0]===44;})());
        ck("typed-for-loop", (function(){var a=new Float64Array(4);for(var i=0;i<4;i++)a[i]=i*1.5;var s=0;for(var j=0;j<4;j++)s+=a[j];return s===9;})());
        ck("typed-join", (function(){var a=new Int32Array([1,2,3]);return a.join("-")==="1-2-3";})());
        ck("typed-slice", (function(){var a=new Int32Array([1,2,3]);return a.slice(1).join(",")==="2,3";})());
        ck("typed-indexOf", (function(){var a=new Int32Array([1,2,3]);return a.indexOf(2)===1;})());
        ck("typed-set", (function(){var a=new Int32Array(3);a.set([1,2]);return a[0]===1&&a[1]===2&&a[2]===0;})());
        ck("typed-neg-idx", (function(){var a=new Int32Array(2);a[-1]=9;return a.length===2&&a[-1]===undefined;})());
        ck("arguments-idx", (function(){return (function(){var s=0;for(var i=0;i<arguments.length;i++)s+=arguments[i];return s===6;})(1,2,3);})());
        ck("arguments-len", (function(){return (function(){return arguments.length===2&&arguments[1]===5;})(1,5);})());
        ck("arguments-mapped", (function(){return (function(x){arguments[0]=9;return x===9;})(1);})());
        ck("arguments-unmapped-strict", (function(){"use strict";return (function(x){arguments[0]=9;return x===1;})(1);})());
        ck("array-like-call", (function(){var o={0:"a",1:"b",length:2};return Array.prototype.join.call(o,"")==="ab";})());
        ck("array-like-slice", (function(){var o={0:1,1:2,length:2};return Array.prototype.slice.call(o).join("")==="12";})());
        return true;
    "#;
    assert_eq!(run_source(src).unwrap(), Value::Bool(true), "g9_typed_arguments");
}
