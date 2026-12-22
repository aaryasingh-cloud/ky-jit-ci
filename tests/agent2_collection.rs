use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;

#[test]
fn map_iterator_delete_reinsert_and_exhaustion(){
    let s=r#"
        var m=new Map([[1,10],[2,20],[3,30]]);
        var i=m.keys();
        if(i.next().value!==1) return false;
        m.delete(1);
        if(m.size!==2 || i.next().value!==2) return false;
        m.delete(3); m.set(3,31);
        if(m.size!==2 || i.next().value!==3) return false;
        if(!i.next().done) return false;
        m.set(4,40);
        return i.next().done && m.size===3;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn set_iterator_clear_then_append_and_exhaustion(){
    let s=r#"
        var s=new Set([1,2,3]);
        var i=s.values();
        if(i.next().value!==1) return false;
        s.clear(); s.add(4); s.add(4);
        if(s.size!==1 || i.next().value!==4) return false;
        if(!i.next().done) return false;
        s.add(5);
        return i.next().done && s.size===2;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn collection_prototype_methods_and_brands(){
    let s=r#"
        var m = new Map();
        var set = new Set();
        var f=Map.prototype.set;
        f.call(m,1,2);
        if(m.get(1)!==2) return false;
        var caught=0;
        try { f.call(set,1,2); } catch(e) { if(e instanceof TypeError) caught++; }
        try { f.call(new WeakMap(),{},2); } catch(e) { if(e instanceof TypeError) caught++; }
        try { f.call({},1,2); } catch(e) { if(e instanceof TypeError) caught++; }
        var d=Object.getOwnPropertyDescriptor(Map.prototype,"set");
        return caught===3 && d.writable && !d.enumerable && d.configurable &&
               Set.prototype.keys===Set.prototype.values;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn collection_iterator_prototype_brands(){
    let s=r#"
        var m=new Map([[1,2]]), s=new Set([3]);
        var i=m.values(), j=s.values();
        var p=Object.getPrototypeOf(i), q=Object.getPrototypeOf(j);
        if(p===q || p.next===q.next) return false;
        if(p!==Object.getPrototypeOf(m.keys())) return false;
        if(i[Symbol.iterator]()!==i || j[Symbol.iterator]()!==j) return false;
        if(p[Symbol.toStringTag]!=="Map Iterator" || q[Symbol.toStringTag]!=="Set Iterator") return false;
        var n=0;
        try{p.next.call(j);}catch(e){if(e instanceof TypeError)n++;}
        try{p.next.call(p);}catch(e){if(e instanceof TypeError)n++;}
        try{q.next.call(s);}catch(e){if(e instanceof TypeError)n++;}
        return n===3 && p.next.call(i).value===2 && q.next.call(j).value===3;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn collection_size_native_accessor(){
    let s=r#"
        var m=new Map([[1,2]]),s=new Set([1,2]);
        var d=Object.getOwnPropertyDescriptor(Map.prototype,"size");
        if(typeof d.get!=="function" || d.set!==undefined || d.enumerable || !d.configurable) return false;
        if(d.get.name!=="get size" || d.get.length!==0) return false;
        if(d.get.call(m)!==1 || m.size!==1 || s.size!==2) return false;
        var n=0;
        try{d.get.call(s);}catch(e){if(e instanceof TypeError)n++;}
        try{Map.prototype.size;}catch(e){if(e instanceof TypeError)n++;}
        Object.defineProperty(m,"size",{value:17});
        return n===2 && m.size===17 && d.get.call(m)===1;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn map_get_or_insert_observes_presence_not_value(){
    let s=r#"
        var m=new Map();
        if(m.getOrInsert(-0,17)!==17 || m.getOrInsert(0,18)!==17) return false;
        m.set("u",undefined);
        if(m.getOrInsert("u",19)!==undefined || m.get("u")!==undefined) return false;
        if(m.getOrInsert(NaN,23)!==23 || m.getOrInsert(NaN,24)!==23) return false;
        var o={};
        if(m.getOrInsert(o,25)!==25 || m.getOrInsert(o,26)!==25) return false;
        return m.size===4 && 1/m.keys().next().value===Infinity;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn collection_foreach_live_mutation_nested_and_abrupt(){
    let s=r#"
        var m=new Map([[1,10],[2,20],[3,30]]);
        var seen=[], ctx={};
        var result=m.forEach(function(v,k,owner){
            if(this!==ctx || owner!==m) throw "receiver";
            seen.push(k);
            if(k===1){m.delete(2);m.set(4,40);}
            if(k===3){new Set([7,8]).forEach(function(x,y,s){
                if(x!==y || !s.has(x)) throw "set arguments";
                seen.push(x);
            });}
        },ctx);
        if(result!==undefined || seen.join(",")!=="1,3,7,8,4") return false;
        var marker={},caught=false;
        try{m.forEach(function(){throw marker;});}catch(e){caught=e===marker;}
        if(!caught) return false;
        var n=0;
        m.forEach(function(){n++;});
        return n===3;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn computed_insert_reentrancy_and_exception(){
    let s=r#"
        var m=new Map(),n=0;
        var value=m.getOrInsertComputed(-0,function(k){
            if(1/k!==Infinity || arguments.length!==1) throw "key";
            n++;
            m.set(k,9);
            return m.getOrInsertComputed("nested",function(){return 7;});
        });
        if(value!==7||m.get(0)!==7||m.get("nested")!==7||n!==1)return false;
        if(m.getOrInsertComputed(0,function(){n++;})!==7||n!==1)return false;
        var marker={},caught=false;
        try{m.getOrInsertComputed("fail",function(){throw marker;});}catch(e){caught=e===marker;}
        if(!caught||m.has("fail"))return false;
        var w=new WeakMap(),obj={};
        return w.getOrInsertComputed(obj,function(k){return k===obj?8:9;})===8 && w.get(obj)===8;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
