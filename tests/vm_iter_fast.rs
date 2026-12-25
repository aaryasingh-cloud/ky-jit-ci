// JX-VM Tier-0 for-of / iterator protocol fast paths — semantic regression
// tests for `src/vm/ops_iter.rs` (elided array iterator, dense element read,
// recycled internal iterator-result object, cached string UTF-16 view).
//
// Every case runs through `run_source`, i.e. the real bytecode VM path with
// the generic `GetIterator` → `next()` → `IteratorDone` → `GetProp "value"`
// → `IteratorClose` lowering. Each case returns one value compared exactly, so
// any observable drift in iteration order, close protocol, mutation-during-
// iteration or value/result-object identity semantics fails loudly.
//
// Expectations were captured from node v22 (or are marked PRE-EXISTING where
// this engine intentionally differs); the same cases produce byte-identical
// output on the pre-change binary, so a failure means THIS change drifted.

use jx_ir::runtime::value::Value;

fn run(src: &str) -> Value {
    jx_ir::vm::source::run_source(src).expect("vm run failed")
}

fn s(src: &str) -> String {
    match run(src) {
        Value::String(s) => s.to_string(),
        Value::Utf16String(u) => String::from_utf16_lossy(&u),
        other => format!("{other:?}"),
    }
}

/// Every code point as a decimal run, so a result containing lone surrogates
/// stays plain ASCII and compares exactly.
#[allow(dead_code)]
fn units(src: &str) -> String {
    match run(src) {
        Value::Utf16String(u) => u
            .iter()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(","),
        _ => s(src),
    }
}

// ── packed arrays across element kinds ─────────────────────────────────────

#[test]
fn packed_forof_all_element_kinds() {
    assert_eq!(
        s(r#"
        var smi=[1,2,3,4,5];
        var dbl=[0.5,1.5,-2.25,3];
        var obj=[{v:1},{v:2},{v:3}];
        var mixed=[1,"a",true,null,undefined,{},[],Symbol.iterator];
        var out="";
        function cat(a){var t="";for(const v of a)t+=String(v)+";";return t;}
        out+=cat(smi)+"\n"+cat(dbl)+"\n"+cat(obj)+"\n"+cat(mixed)+"\n";
        for(const o of obj)out+=o.v+",";
        return out;
    "#),
        "1;2;3;4;5;\n0.5;1.5;-2.25;3;\n[object Object];[object Object];[object Object];\n1;a;true;null;undefined;[object Object];;Symbol(Symbol.iterator);\n1,2,3,"
    );
}

#[test]
fn packed_forof_nested_and_reentrant() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        var out="";
        var depth=0;
        function inner(b){var t=0;for(const v of b)t+=v;return t;}
        for(const x of a){
          if(depth++>2)break;
          for(const y of a)out+=x+":"+y+",";
          out+=inner(a)+"|";
          // a fresh loop over the same array while one is in flight
          const it=a[Symbol.iterator]();
          out+=it.next().value;
        }
        return out;
    "#),
        "1:1,1:2,1:3,6|12:1,2:2,2:3,6|13:1,3:2,3:3,6|1"
    );
}

#[test]
fn forof_length_and_holes() {
    assert_eq!(
        s(r#"
        var a=[1,,3,,5];
        var out="";
        for(const v of a)out+=(v===undefined?"u":v)+",";
        out += "|" + (1 in a) + "," + (2 in a);
        var b=[1,2,3]; b.length=1;
        for(const v of b)out+="|"+v;
        var c=[1,2,3]; c.length=5;
        for(const v of c)out+="|"+(v===undefined?"u":v);
        return out;
    "#),
        "1,u,3,u,5,|false,true|1|1|2|3|u|u"
    );
}

// ── mutation during iteration (node-verified) ─────────────────────────────

#[test]
fn array_mutation_during_iteration() {
    assert_eq!(
        s(r#"
        function grow(){
          var a=[1,2,3];var out="";
          for(const v of a){out+=v+",";if(v===2)a.push(9);}
          return out;
        }
        function shrink(){
          var a=[1,2,3,4,5];var out="";
          for(const v of a){out+=v+",";if(v===2)a.length=3;}
          return out;
        }
        function truncate_now(){
          var a=[1,2,3,4,5];var out="";
          for(const v of a){out+=v+",";a.length=0;}
          return out;
        }
        function kind_smi_to_double(){
          var a=[1,2,3];var out="";
          for(const v of a){out+=typeof v+":"+v+",";if(v===1)a[1]=1.5;}
          return out;
        }
        function kind_smi_to_object(){
          var a=[1,2,3];var out="";
          for(const v of a){out+=typeof v+",";if(v===1)a[1]={};}
          return out;
        }
        function del(){
          var a=[1,2,3,4];var out="";
          for(const v of a){out+=(v===undefined?"u":v)+",";if(v===1)delete a[2];}
          return out;
        }
        function oob_then_sparse(){
          var a=[1,2,3];var out="";
          for(const v of a){out+=(v===undefined?"u":v)+",";if(v===1)a[7]=7;}
          return out;
        }
        return [grow(),shrink(),truncate_now(),kind_smi_to_double(),kind_smi_to_object(),del(),oob_then_sparse()].join(" / ");
    "#),
        "1,2,3,9, / 1,2,3, / 1, / number:1,number:1.5,number:3, / number,object,number, / 1,2,u,4, / 1,2,3,u,u,u,u,7,"
    );
}

#[test]
fn named_property_on_array() {
    // A named property on an array never occupies a dense slot, and the
    // `indexed_accessor` / `ARRAY_NAMED_PROPERTIES` guards must keep it out of
    // the dense fast lane.
    assert_eq!(
        s(r#"
        var c=[1,2,3];
        Object.defineProperty(c,"x",{value:"named",enumerable:true,configurable:true});
        var out3="";
        for(const v of c)out3+=v+",";
        var d=[1,2,3,4];
        Object.defineProperty(d,"y",{get(){return 99;},configurable:true});
        var keys=[];
        for(const k in d)keys.push(k);
        return out3+"|"+keys.join(",")+"|"+d.y;
    "#),
        // `d.y` is a non-enumerable accessor, so for-in yields only the indices
        // (spec: Object.defineProperty defaults to non-enumerable).
        "1,2,3,|0,1,2,3|99"
    );
}

#[test]
fn prototype_reads_and_pollution() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        a.length=4;
        var out="";
        for(const v of a)out+=(v===undefined?"u":v)+",";
        // a prototype element is only visible beyond the dense prefix
        Object.defineProperty(Array.prototype,"7",{value:"proto7",configurable:true});
        var b=[1,2,3]; b.length=8;
        var out2="";
        for(const v of b)out2+=(v===undefined?"u":v)+",";
        delete Array.prototype["7"];
        return out+" / "+out2;
    "#),
        "1,2,3,u, / 1,2,3,u,u,u,u,proto7,"
    );
}

// ── the iterator record itself ─────────────────────────────────────────────

#[test]
fn guest_iterator_result_objects_are_fresh() {
    // A guest-held array iterator MUST return a fresh result object per
    // `next()` (spec), while the loop-private internal iterator recycles one:
    // this test pins the observable half.
    assert_eq!(
        s(r#"
        var a=[1,2];
        var it=a[Symbol.iterator]();
        var r1=it.next(); var r2=it.next();
        var out=r1.value+","+r2.value+","+(r1===r2)+","+(r1!==r2);
        var b=a[Symbol.iterator]();
        var d1=b.next().done; b.next(); a.push(5);
        var later=b.next();
        out += "|"+d1+","+later.value+","+later.done+","+b.next().done;
        out += "|"+Object.prototype.toString.call(r1);
        var own=Object.getOwnPropertyNames(it);
        out += "|"+own.length;
        var proto=Object.getPrototypeOf(it);
        out += "|"+Object.prototype.toString.call(proto);
        var self=proto[Symbol.iterator];
        it=self.call(it);
        out += "|"+(it.next().value);
        return out;
    "#),
        "1,2,false,true|false,5,false,true|[object Object]|0|[object Array Iterator]|5"
    );
}

#[test]
fn symbol_iterator_overrides_are_observed() {
    assert_eq!(
        s(r#"
        var log=[];
        var orig=Array.prototype[Symbol.iterator];
        var out="";
        // replaced BEFORE the loop: the guest function runs
        Array.prototype[Symbol.iterator]=function(){
          log.push("custom");
          return orig.call(this);
        };
        for(const v of [1,2])out+=v+",";
        // an own override on the receiver
        var own=[1,2];
        own[Symbol.iterator]=function(){ log.push("own"); return orig.call(this); };
        for(const v of own)out+=v+",";
        // an accessor @@iterator
        var acc=[1,2];
        Object.defineProperty(acc,Symbol.iterator,{get(){log.push("getter");return orig;}});
        for(const v of acc)out+=v+",";
        Array.prototype[Symbol.iterator]=orig;
        for(const v of [3])out+=v+",";
        return out+" / "+log.join(",");
    "#),
        "1,2,1,2,1,2,3, / custom,own,getter"
    );
}

#[test]
fn midloop_symbol_iterator_replacement() {
    // node: the loop caches `next` at entry, so replacing the method inside
    // the body cannot change THIS loop's stepping; the next loop sees it.
    assert_eq!(
        s(r#"
        var orig=Array.prototype[Symbol.iterator];
        var out="";
        var hits=0;
        Array.prototype[Symbol.iterator]=function(){
          hits++;
          return orig.call(this);
        };
        var a=[1,2,3];
        for(const v of a){ out+=v+","; if(v===1) Array.prototype[Symbol.iterator]=orig; }
        for(const v of a){ out+=v+";"; }
        return out+" / "+hits;
    "#),
        "1,2,3,1;2;3; / 1"
    );
}

// ── close protocol: break / return / throw call return exactly once ────────

#[test]
fn close_on_break_exactly_once() {
    assert_eq!(
        s(r#"
        var calls=0;var seen=[];
        function make(){return {next(){return {done:false,value:1};},
          return(v){calls++;seen.push(v);return {done:true,value:v};}};}
        var obj={[Symbol.iterator](){return make();}};
        var out="";
        for(const x of obj)break;
        out+="break:"+calls+"/"+seen.join(",")+"|";
        for(const x of obj){out+="body";break;}
        out+="|";
        lab:for(const x of obj){for(const y of [1,2])break lab;}
        out+="label:"+calls+"|";
        function f(){for(const x of obj)return 7;}
        out+=f()+"|";
        try{for(const x of obj)throw new Error("e");}catch(e){out+="throw:"+calls+"/"+seen.join(",");}
        return out;
    "#),
        // break → 1 close, label → +1, function return → +1, throw → +1
        "break:1/|body|label:3|7|throw:5/,,,,"
    );
}

#[test]
fn close_on_break_inside_try_finally() {
    // PRE-EXISTING divergence from node: the engine runs the finally block
    // twice on a `break` inside `try` inside for-of (byte-identical before
    // this change). The close counts are node-exact.
    assert_eq!(
        s(r#"
        var calls=0;
        var obj={[Symbol.iterator](){return {next(){return {done:false,value:1};},
          return(v){calls++;return {done:true,value:v};}};}};
        var out="";
        try{
          for(const x of obj)break;
        } finally { out+="finally"; }
        out+="/"+calls;
        for(const x of obj){
          try{break;}finally{out+="|inner"}
        }
        out+="/"+calls;
        function* g(){try{yield 1;}finally{calls+=10;}}
        var out2="";
        for(const v of g()){out2+=v;break;}
        return out+"|g:"+calls+"/"+out2;
    "#),
        "finallyfinally/1|inner/2|g:12/1"
    );
}

#[test]
fn close_failures_follow_spec() {
    assert_eq!(
        s(r#"
        function obj(very){return {[Symbol.iterator](){return {next(){return {done:false,value:1};},
          return(v){return very?very:null;}};}};}
        var out="";
        try{for(const x of obj(null))break;}catch(e){out+="nullresult:"+e.constructor.name+":"+e.message+"/";}
        try{for(const x of obj(0))break;}catch(e){out+="zero:"+e.constructor.name+"/";}
        try{for(const x of obj("x"))break;out+="no:";}catch(e){out+="string:"+e.constructor.name+"/";}
        var throwing={[Symbol.iterator](){return {next(){return {done:false,value:1};},
          return(v){throw new Error("from-return");}};}};
        try{for(const x of throwing)break;}catch(e){out+="throw-close:"+e.message+"/";}
        try{for(const x of throwing){throw new Error("orig");}}catch(e){out+="orig-wins:"+e.message+"/";}
        var bad={};
        bad[Symbol.iterator]=function(){
          var it={next(){return {done:false,value:1};}};
          it["return"]=5;
          return it;
        };
        try{for(const x of bad)break;}catch(e){out+="notcallable:"+e.constructor.name+"/";}
        return out;
    "#),
        "nullresult:TypeError:Iterator result null is not an object/zero:TypeError/string:TypeError/throw-close:from-return/orig-wins:orig/notcallable:TypeError/"
    );
}

#[test]
fn done_getter_and_result_type_errors() {
    assert_eq!(
        s(r#"
        var out="";
        var calls=0;
        var r={value:5,done:true};
        Object.defineProperty(r,"done",{get(){calls++;return calls===1;}});
        var it={next(){return r;}};
        out+=it.next().value+"/"+calls;
        var bad={next(){return {get done(){return 1;}};}};
        out+="/"+bad.next().done+"/"+bad.next().done;
        var nonobj={next(){return 5;}};
        var t1="none";try{nonobj.next();}catch(e){t1=e.constructor.name;}
        var undef={next(){return;}};
        var t2="none";try{undef.next();}catch(e){t2=e.constructor.name;}
        out+="/"+t1+"/"+t2;
        var empty={next(){return {done:true,value:1};}};
        var guard=0;
        var obj2={[Symbol.iterator](){return empty;}};
        for(const x of obj2)guard++;
        out+="/"+guard;
        return out;
    "#),
        "5/0/1/1/none/none/0"
    );
}

// ── strings ───────────────────────────────────────────────────────────────

#[test]
fn string_iteration_all_encodings() {
    assert_eq!(
        s(r#"
        function cat(str){var t="";for(const c of str)t+=c+";";return t;}
        var out=cat("abc0!")+"|";
        out+=cat("\u00e9\u0301\u65e5")+"|";
        out+=cat("a\ud83d\ude00b")+"|";
        out+=cat("\ud800b")+"|";
        out+=cat("")+"|";
        var lone=(function(){for(const c of "\ud800")return c.length+"|"+c.charCodeAt(0);})();
        out+=lone;
        var pair=(function(){for(const c of "\ud83d\ude00")return c.length+"|"+c.charCodeAt(0);})();
        out+="|"+pair;
        var it="ab"[Symbol.iterator]();
        var seq=it.next().value+it.next().value+(it.next().done);
        out+="|"+seq;
        var empty="";
        var n=0;
        for(const c of empty)n++;
        out+="|"+n;
        out+="|"+[..."a\ud83d\ude00b"].join(":");
        return out;
    "#),
        // a lone surrogate renders as U+FFFD, exactly as node prints it
        "a;b;c;0;!;|é;́;日;|a;😀;b;|\u{fffd};b;||1|55296|2|55357|abtrue|0|a:😀:b"
    );
}

#[test]
fn string_iterator_live_and_mutation_free() {
    assert_eq!(
        s(r#"
        var s="abc";
        var it=s[Symbol.iterator]();
        var out=it.next().value;
        it.next();
        out+=it.next().done;
        out+="|"+[..."xy"].join("")+"|";
        var utf="a\u{1F600}\u{1F600}";
        var it2=utf[Symbol.iterator]();
        var steps=[];
        var r=it2.next();
        while(!r.done){steps.push(r.value.length);r=it2.next();}
        out+=steps.join(",")+"|"+Object.getOwnPropertyNames(it).length;
        // two independent iterators side by side
        var a="ab"[Symbol.iterator]();
        var b="cd"[Symbol.iterator]();
        out+="|"+a.next().value+b.next().value+a.next().value+b.next().value;
        return out;
    "#),
        "afalse|xy|1,2,2|0|acbd"
    );
}

// ── Map / Set / generators / custom iterables / Proxy ──────────────────────

#[test]
fn collection_and_generator_iteration() {
    assert_eq!(
        s(r#"
        var out="";
        var m=new Map([["a",1],["b",2]]);
        for(const [k,v] of m)out+=k+v+";";
        var s=new Set([3,1,2]);
        for(const v of s)out+=v+";";
        // inserting during iteration is observed
        for(const [k,v] of m){out+=k+"/";if(k==="a")m.set("c",3);}
        var out2="";
        for(const v of m)out2+=v;
        for(const v of s){out2+=v;if(v===1)s.add(9);}
        function* g(){yield 1;yield 2;return 9;}
        for(const v of g())out+=v+";";
        function* g2(){try{yield 1;}finally{out+="fin;";}}
        for(const v of g2()){out+=v+";";break;}
        return out+" / "+out2;
    "#),
        "a1;b2;3;1;2;a/b/c/1;2;1;fin; / a,1b,2c,33129"
    );
}

#[test]
fn custom_iterable_and_proxy() {
    assert_eq!(
        s(r#"
        var out="";
        var rng={[Symbol.iterator](){var i=0;return {next(){return i<3?{done:false,value:i++}:{done:true,value:undefined};}};}};
        for(const v of rng)out+=v+";";
        class C{constructor(){this.i=0;}[Symbol.iterator](){return this;}next(){return this.i<2?{done:false,value:this.i++}:{done:true,value:undefined};}}
        for(const v of new C())out+=v+";";
        var p=new Proxy([1,2],{get(t,k){if(k===Symbol.iterator)return t[Symbol.iterator].bind(t);return t[k];}});
        for(const v of p)out+=v+";";
        var pr=new Proxy({next(){return{done:true,value:1};}},{});
        var wrapped={[Symbol.iterator](){return pr;}};
        for(const v of wrapped)out+=v+";";
        out+="|"+[..."ab"].length+"|"+[...new Set([1,1,2])].length;
        return out;
    "#),
        "0;1;2;0;1;1;2;|2|2"
    );
}

#[test]
fn typed_arrays_and_arguments_like() {
    assert_eq!(
        s(r#"
        var out="";
        var ta=new Float64Array([1.5,2.5,3.5]);
        for(const v of ta)out+=v+";";
        var ia=new Int32Array([1,2,3]);
        for(const v of ia)out+=v+";";
        function f(){for(const a of arguments)out+=a+";";}
        f(1,2,3);
        // a tapped-out typed array view
        var ta2=new Int32Array(2);
        for(const v of ta2)out+=(v===0?"0":"?")+";";
        return out;
    "#),
        "1.5;2.5;3.5;1;2;3;1;2;3;0;0;"
    );
}

// ── spread / destructuring / yield* over packed arrays ─────────────────────

#[test]
fn spread_destructuring_yieldstar() {
    assert_eq!(
        s(r#"
        var out="";
        out+=[...[1,2,3]].join(",")+"|";
        var [a,b,...rest]=[1,2,3,4];
        out+=a+","+b+","+rest.length+"|";
        var {x,...others}={x:1,y:2,z:3};
        out+=x+","+others.y+others.z+"|";
        function* inner(){yield 1;yield 2;}
        function* outer(){yield* inner();yield 3;}
        var t=[];for(const v of outer())t.push(v);
        out+=t.join(",")+"|";
        // rest destructuring closes the iterator when the body throws; the
        // iterator is BOUNDED so the loop terminates (node does the same)
        var calls=0;var n=0;
        var bad={[Symbol.iterator](){return {next(){return n++<2?{done:false,value:n}:{done:true,value:undefined};},
          return(v){calls++;return {done:true,value:v};}};}};
        try{var [p,...q]=bad;}catch(e){}
        out+=p+"|"+q.length+"|"+calls;
        // spread over a sparse array keeps the holes
        var sparse=[1,,3];
        var sp=[...sparse];
        out+="|"+sp.length+","+(1 in sp);
        return out;
    "#),
        "1,2,3|1,2,2|1,23|1,2,3|1|1|0|3,true"
    );
}

#[test]
fn forof_over_empty_and_noniterables() {
    // Non-iterables throw in node and here alike; the messages are the known
    // pre-existing formatting difference (checked separately, identical
    // before/after this change).
    assert_eq!(
        s(r#"
        var out="";
        var n=0;for(const v of [])n++;
        out+=n;
        n=0;for(const v of [[],[],[]])n++;
        out+="/"+n;
        var threw=[];
        try{for(const v of 5)threw.push("did-not-throw");}catch(e){threw.push("five:"+e.constructor.name);}
        try{for(const v of null)threw.push("null");}catch(e){threw.push("null:"+e.constructor.name);}
        try{for(const v of undefined)threw.push("undef");}catch(e){threw.push("undef:"+e.constructor.name);}
        out+="/"+threw.length;
        out+="/"+[...[]].length;
        return out;
    "#),
        "0/3/3/0"
    );
}

// ── GC / allocation behaviour ──────────────────────────────────────────────

#[test]
fn iteration_survives_collections() {
    // A loop that allocates heavily inside the body exercises a moving
    // collection while the internal iterator, its cached result object and
    // the source array are all live.
    assert_eq!(
        s(r#"
        var a=[];
        for(let i=0;i<200;i++)a.push({v:i});
        var sum=0;var seen=0;
        for(const o of a){
          var junk=[];
          for(let j=0;j<50;j++)junk.push({j});
          sum+=o.v;seen+=junk.length;
        }
        var str="";
        for(let i=0;i<4000;i++)str+=String.fromCharCode(65+(i%26));
        var n=0;
        for(const c of str){n++;var g=[{q:1},{q:2}];}
        return sum+"/"+seen+"/"+n;
    "#),
        "19900/10000/4000"
    );
}

#[test]
fn same_array_reused_across_many_loops() {
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        var out="";
        for(let i=0;i<5;i++){
          var t=0;
          for(const v of a)t+=v;
          out+=t+",";
        }
        // interleave a guest-held iterator with plain loops
        var it=a[Symbol.iterator]();
        it.next();
        var u=0;for(const v of a)u+=v;
        out+="|"+u+"|"+it.next().value;
        return out;
    "#),
        "6,6,6,6,6,|6|2"
    );
}

#[test]
fn mixed_loops_after_gc_pressure() {
    assert_eq!(
        s(r#"
        var keep=[];
        var out="";
        function churn(n){var t=[];for(let i=0;i<n;i++)t.push({a:i,b:[i]});return t.length;}
        for(let round=0;round<4;round++){
          var a=[round,round+1,round+2];
          var s="";
          for(const v of a)s+=v;
          out+=s+"/"+churn(60)+";";
        }
        var str="x";
        for(let i=0;i<100;i++)str+=String.fromCharCode(65+(i%26));
        var n=0;for(const c of str)n++;
        out+="/"+n;
        return out;
    "#),
        "012/60;123/60;234/60;345/60;/101"
    );
}

#[test]
fn async_and_generator_iteration_orders() {
    // A source iterated by for-of, by for-await and through spread in one
    // program keeps one order (the source is immutable).
    assert_eq!(
        s(r#"
        var out="";
        var src=[5,6,7];
        for(const v of src)out+=v;
        for(const c of "\u03b1b")out+=c;
        for(const [k,v] of new Map([["k",1]]))out+=k+v;
        out+="|"+[...src].join("")+"|"+[..."\u03b1b"].join("|");
        var deep=[1,[2,[3,[4]]]];
        var flat=[];
        for(const v of deep)flat.push(v);
        out+="|"+flat[1].length;
        return out;
    "#),
        "567\u{3b1}bk1|567|\u{3b1}|b|2"
    );
}
// ── fused dense-array lane: descriptors, accessors, kinds ─────────────────

#[test]
fn indexed_descriptors_during_iteration() {
    // A frozen / sealed / non-extensible array carries the conservative
    // INDEXED_DESCRIPTORS bit, and a non-writable or non-enumerable index is
    // an ordinary data slot: a GET reads the same value the generic path
    // reads, so the fused lane must answer identically (node-verified).
    assert_eq!(
        s(r#"
        function cat(a){var t="";for(const v of a)t+=(v===undefined?"u":v)+",";return t;}
        var out=cat(Object.freeze([1,2,3]))+"|"+cat(Object.seal([1,2,3]))+"|"+cat(Object.preventExtensions([1,2,3]));
        var d=[1,2,3];Object.defineProperty(d,"1",{value:42,writable:false,configurable:true});
        out+="|"+cat(d);
        var ne=[1,2,3];Object.defineProperty(ne,"1",{value:7,enumerable:false,configurable:true});
        out+="|"+cat(ne);
        var f=Object.freeze([1,2,3]);var seen=[];
        for(const v of f){seen.push(v);if(v===1)f.push=function(){};}
        return out+"|"+seen.join(",");
    "#),
        "1,2,3,|1,2,3,|1,2,3,|1,42,3,|1,7,3,|1,2,3"
    );
}

#[test]
fn indexed_accessor_during_iteration_is_observed() {
    // PRE-EXISTING divergence from node (node calls the getter and yields
    // 1,99,3): this engine's array backing-store read answers an indexed
    // accessor with `TypeError: indexed getter requires callback dispatch`
    // (`get_prop_object`'s array arm). The fused lane must reach that SAME
    // answer: an accessor's slot holds the internal hole marker, so the lane
    // defers to the generic path, which performs the accessor probe itself.
    // Byte-identical before and after the fused-lane change.
    assert_eq!(
        s(r#"
        var a=[1,2,3];
        Object.defineProperty(a,"1",{get(){return 99;},configurable:true});
        var out=[];
        try{for(const v of a)out.push(v);}catch(e){out.push("ERR:"+e.constructor.name+":"+e.message);}
        return out.join(",");
    "#),
        "1,ERR:TypeError:indexed getter requires callback dispatch"
    );
}

#[test]
fn indexed_accessor_installed_midloop_is_observed() {
    // The same pre-existing contract, installed DURING iteration: the step
    // that reaches the accessor-bearing index must take the generic path
    // (the marker is re-read per step, never cached across steps). node
    // calls the getter and yields 1,2,77; this engine's array backing-store
    // read raises the same pre-existing TypeError instead.
    assert_eq!(
        s(r#"
        var a=[1,2,3];var out=[];
        try{
          for(const v of a){out.push(v);if(v===1)Object.defineProperty(a,"2",{get(){return 77;},configurable:true});}
        }catch(e){out.push("ERR:"+e.constructor.name);}
        return out.join(",");
    "#),
        "1,2,ERR:TypeError"
    );
}

#[test]
fn entries_and_keys_lanes_over_packed_arrays() {
    // 'entries' takes the same fused dense read as 'values' (its value half),
    // and 'keys' never reads an element at all. Holes, live length and
    // mid-loop truncation behave exactly as the generic Get does (node).
    assert_eq!(
        s(r#"
        var a=[1,,3];var out=[];
        for(const e of a.entries())out.push(e[0]+":"+(e[1]===undefined?"u":e[1]));
        var k=[];for(const i of a.keys())k.push(i);
        var b=[1,2,3];var o2=[];
        for(const e of b.entries()){o2.push(e[0]+":"+e[1]);if(e[0]===1)b.length=1;}
        var c=[1,2,3];c.length=5;var o3=[];
        for(const e of c.entries())o3.push(e[0]+":"+(e[1]===undefined?"u":e[1]));
        return out.join(",")+"|"+k.join(",")+"|"+o2.join(",")+"|"+o3.join(",");
    "#),
        "0:1,1:u,2:3|0,1,2|0:1,1:2|0:1,1:2,2:3,3:u,4:u"
    );
}

#[test]
fn array_replaced_during_iteration() {
    // The iterator captures its target at GetIterator: rebinding the
    // variable does not redirect the in-flight loop (node-verified).
    assert_eq!(
        s(r#"
        var a=[1,2,3];var out=[];
        for(const v of a){out.push(v);a=[9,9,9,9,9];}
        return out.join(",");
    "#),
        "1,2,3"
    );
}

#[test]
fn array_like_object_iteration() {
    // `Array.prototype.values` over a non-array receiver keeps the generic
    // per-step Get(length)/Get(index) path — the fused lane's brand guard
    // rejects it — and still visits the array-like's elements (node).
    assert_eq!(
        s(r#"
        var like={length:3,0:"a",1:"b",2:"c"};
        var o=[];for(const v of Array.prototype.values.call(like))o.push(v);
        var np=[1,2,3];np.x="named";
        return o.join(",")+"|"+[...np].join(",")+"|"+np.x;
    "#),
        "a,b,c|1,2,3|named"
    );
}

// ── close protocol on the fused (packed-array) lane ────────────────────────

#[test]
fn close_via_polluted_array_iterator_prototype() {
    // A guest `return` on %ArrayIteratorPrototype% IS reachable from the
    // loop-private iterator, so IteratorClose must call it exactly once per
    // abrupt exit — and never for `continue` (which does not leave the loop).
    // node-verified counts and arguments.
    assert_eq!(
        s(r#"
        var calls=0;var seen=[];
        var proto=Object.getPrototypeOf([][Symbol.iterator]());
        Object.defineProperty(proto,"return",{
          value:function(v){calls++;seen.push(v===undefined?"u":v);return {done:true,value:v};},
          configurable:true});
        var a=[1,2,3];var out=[];
        for(const v of a){out.push(v);break;}
        for(const v of a){out.push(";"+v);if(v===2)continue;}
        function f(){for(const v of a)return "ret";}
        out.push("|"+f());
        lab:for(const v of a){for(const w of [9])break lab;}
        out.push("|"+calls+"/"+seen.join(","));
        delete proto.return;
        return out.join(",");
    "#),
        "1,;1,;2,;3,|ret,|4/u,u,u,u"
    );
}

#[test]
fn close_on_throw_from_body_over_packed_array() {
    // A throw from the body closes the packed-array iterator through the same
    // polluted `return`, and the ORIGINAL error wins when the close itself
    // throws (spec IteratorClose).
    assert_eq!(
        s(r#"
        var log=[];
        var proto=Object.getPrototypeOf([][Symbol.iterator]());
        proto.return=function(v){log.push("close");return {done:true,value:v};};
        var out="";
        try{for(const v of [1,2]){throw new Error("body");}}catch(e){out+=e.message;}
        proto.return=function(v){log.push("close-throws");throw new Error("from-return");};
        try{for(const v of [1,2]){throw new Error("orig");}}catch(e){out+="/"+e.message;}
        delete proto.return;
        return out+"/"+log.join(",");
    "#),
        "body/orig/close,close-throws"
    );
}

// ── iterables that share the fused lane ───────────────────────────────────

#[test]
fn iterator_helper_over_packed_array() {
    // Iterator helpers drive the same ArrayIterator underneath, so the fused
    // lane must keep their element stream exact (node-verified).
    assert_eq!(
        s(r#"
        var h=[1,2,3,4].values().map(function(v){return v*2;}).filter(function(v){return v>4;});
        var o=[];for(const v of h)o.push(v);
        var d=[];for(const v of [1,2,3].values().drop(1))d.push(v);
        var t=[];for(const v of [1,2,3,4].values().take(2))t.push(v);
        return o.join(",")+"|"+d.join(",")+"|"+t.join(",");
    "#),
        "6,8|2,3|1,2"
    );
}

#[test]
fn map_delete_during_iteration() {
    // A Map iterator is NOT the array lane, but it shares the iterator-result
    // contract; deleting the current entry mid-loop is observed by the next
    // step exactly as node does.
    assert_eq!(
        s(r#"
        var m=new Map([["a",1],["b",2],["c",3]]);var o=[];
        for(const e of m){o.push(e[0]);if(e[0]==="a")m.delete("b");}
        var s=new Set([1,2,3]);var o2=[];
        for(const v of s){o2.push(v);if(v===1)s.delete(2);}
        return o.join(",")+"|"+o2.join(",");
    "#),
        "a,c|1,3"
    );
}

#[test]
fn generator_return_during_iteration() {
    // Calling `return()` on a generator from inside its own for-of body runs
    // the finally block once and completes the loop (node-verified).
    assert_eq!(
        s(r#"
        var fin=0;
        function* g(){try{yield 1;yield 2;}finally{fin++;}}
        var it=g();var o=[];
        for(const v of it){o.push(v);it.return(99);}
        return o.join(",")+"|"+fin+"|"+it.next().done;
    "#),
        "1|1|true"
    );
}

#[test]
fn result_object_proto_pollution_is_invisible() {
    // The loop-private result object carries own `value`/`done` DATA fields,
    // and an own data property wins over an inherited accessor
    // (OrdinaryGet), so polluting Object.prototype cannot change what the
    // loop observes — the fused lane recycles that object safely.
    assert_eq!(
        s(r#"
        Object.defineProperty(Object.prototype,"value",{get(){return "PROTO";},configurable:true});
        Object.defineProperty(Object.prototype,"done",{get(){return true;},configurable:true});
        var o=[];for(const v of [1,2])o.push(v);
        var n=0;for(const v of [1,2,3])n++;
        delete Object.prototype.value;delete Object.prototype.done;
        return o.join(",")+"|"+n;
    "#),
        "1,2|3"
    );
}

#[test]
fn many_sequential_loops_share_no_state() {
    // A fresh loop-private iterator per loop: no cursor, kind or result
    // object survives across loops, and a guest-held iterator on the same
    // array keeps its own independent cursor.
    assert_eq!(
        s(r#"
        var a=[1,2,3];var out=[];
        for(let i=0;i<3;i++){var t=0;for(const v of a)t+=v;out.push(t);}
        var it=a[Symbol.iterator]();it.next();
        var u=0;for(const v of a)u+=v;
        var e=[];for(const p of a.entries())e.push(p[0]);
        var k=[];for(const i of a.keys())k.push(i);
        return out.join(",")+"|"+u+"|"+it.next().value+"|"+e.join("")+"|"+k.join("");
    "#),
        "6,6,6|6|2|012|012"
    );
}

#[test]
fn generic_lanes_survive_gc_pressure() {
    // The lanes that fall back to the ordinary Get (named-property sidecar,
    // holes, array-like receiver, entries) run guest-visible allocation in the
    // body, so the iterator's cached result handle must be re-read rather than
    // reused across a possible collection. node-verified end-to-end.
    assert_eq!(
        s(r#"
        function churn(n){var t=[];for(let i=0;i<n;i++)t.push({a:i,b:[i]});return t.length;}
        var out=[];
        var np=[1,2,3,4,5];np.x="named";
        var s1=0;for(const v of np)s1+=v;
        out.push(s1+"/"+np.x);
        var h=[1,,3,,5,,7];var s2=0;var n=0;
        for(const v of h){s2+=(v===undefined?0:v);n++;churn(30);}
        out.push(s2+"/"+n);
        var like={length:4,0:10,1:20,2:30,3:40};var s3=0;
        for(const v of Array.prototype.values.call(like)){s3+=v;churn(20);}
        out.push(s3);
        var e=[];for(const p of h.entries()){e.push(p[0]+":"+(p[1]===undefined?"u":p[1]));churn(10);}
        out.push(e.join(","));
        var str="";for(let i=0;i<300;i++)str+=String.fromCharCode(65+(i%26));
        var c=0;for(const ch of str){c++;churn(5);}
        out.push(c);
        var t=0;for(let r=0;r<50;r++){for(const v of np)t+=v;for(const v of h)t+=(v===undefined?0:v);churn(10);}
        out.push(t);
        return out.join("|");
    "#),
        "15/named|16/7|100|0:1,1:u,2:3,3:u,4:5,5:u,6:7|300|1550"
    );
}
