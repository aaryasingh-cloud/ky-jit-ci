use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;

#[test]
fn registry_and_weak_key_semantics(){
    let s=r#"
        var a=Symbol.for("x"),b=Symbol.for("x"),c=Symbol("x");
        if(a!==b || a===c || Symbol.keyFor(c)!==undefined || Symbol.keyFor(a)!=="x") return false;
        if(Symbol.for(12)!==Symbol.for("12") || Symbol.for()!==Symbol.for("undefined")) return false;
        var s=Symbol.for("\uD800");
        if(s===Symbol.for("\uFFFD") || Symbol.keyFor(s).charCodeAt(0)!==55296 || s.description.charCodeAt(0)!==55296) return false;
        var w=new WeakMap(), t=new WeakSet(), obj={};
        w.set(obj,1);w.set(c,2);t.add(c);
        if(w.get(obj)!==1 || w.get(c)!==2 || !t.has(c))return false;
        if(w.get(a)!==undefined || w.has(a) || w.delete(a) || t.has(a) || t.delete(a))return false;
        if(w.getOrInsert(obj,7)!==1 || w.getOrInsert({},8)!==8)return false;
        var n=0;
        try{w.set(a,1);}catch(e){if(e instanceof TypeError)n++;}
        try{t.add(a);}catch(e){if(e instanceof TypeError)n++;}
        try{w.set(1n,1);}catch(e){if(e instanceof TypeError)n++;}
        try{Symbol.keyFor(12);}catch(e){if(e instanceof TypeError)n++;}
        try{Symbol.for(a);}catch(e){if(e instanceof TypeError)n++;}
        try{new WeakSet([a]);}catch(e){if(e instanceof TypeError)n++;}
        return n===6;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
