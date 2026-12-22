//! Agent 3 Round 54: generic resumable guest coercion acceptance tests.
//! Must execute verified JX-VM bytecode, never a reference AST evaluator.
//! Expected values are ECMAScript observable ordering and exception identity.
use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

fn yes(source: &str) {
    let result = run_source(source);
    assert_eq!(
        result,
        Ok(Value::Bool(true)),
        "VM relational guest-coercion did not preserve exact semantics"
    );
}

#[test]
fn symbol_to_primitive_getter_and_call_order_once_per_operand() {
    yes(r#"
        let e=[];
        const left={get [Symbol.toPrimitive](){e.push("LG");return function(h){e.push("LC:"+h);return 2}}};
        const right={get [Symbol.toPrimitive](){e.push("RG");return function(h){e.push("RC:"+h);return 7}}};
        const result=left<right;
        return result && e.join(",")==="LG,LC:number,RG,RC:number";
    "#);
}

#[test]
fn fallback_skips_missing_or_noncallable_valueof_and_tostring() {
    yes(r#"
        let e=[];
        const left={valueOf:17,toString(){e.push("T");return "3"}};
        return left<=3 && e.join(",")==="T";
    "#);
}

#[test]
fn ordinary_fallback_object_valueof_then_tostring() {
    yes(r#"
        let e=[];
        const left={valueOf(){e.push("valueOf");return {}},toString(){e.push("toString");return "4"}};
        const right={valueOf(){e.push("right");return 9}};
        return (left < right) && e.join(",")==="valueOf,toString,right";
    "#);
}

#[test]
fn bad_symbol_to_primitive_is_typeerror_no_ordinary_fallback() {
    yes(r#"
        let e=[];
        let obj={get [Symbol.toPrimitive](){e.push("Get");return 12},
                 valueOf(){e.push("fallback");return 2}};
        let caught;
        try{obj<5}catch(x){caught=x}
        return caught instanceof TypeError && e.join(",")==="Get";
    "#);
}

#[test]
fn primitive_method_returning_object_throws_without_other_operand() {
    yes(r#"
        let e=[];
        let left={[Symbol.toPrimitive](hint){e.push(hint);return {} }};
        let right={valueOf(){e.push("right");return 4}};
        let thrown;
        try{left>=right}catch(x){thrown=x}
        return thrown instanceof TypeError && e.join(",")==="number";
    "#);
}

#[test]
fn valueof_and_tostring_both_objects_throw() {
    yes(r#"
        let e=[];
        let left={valueOf(){e.push("v");return {}},toString(){e.push("s");return {}}};
        let caught;
        try{left>1}catch(x){caught=x}
        return caught instanceof TypeError && e.join(",")==="v,s";
    "#);
}

#[test]
fn getter_throw_preserves_original_object_and_no_replay() {
    yes(r#"
        let n=0,call=0;const error={code:71};let thrown;
        let left=Object.defineProperty({},Symbol.toPrimitive,{get(){n++;throw error}});
        let right={valueOf(){call++;return 2}};
        try{left<right}catch(e){thrown=e}
        return n===1&&call===0&&thrown===error;
    "#);
}

#[test]
fn callback_throw_preserves_original_object_and_no_replay() {
    yes(r#"
        let n=0,call=0;const error={code:72};let thrown;
        let left={[Symbol.toPrimitive](hint){n++;throw error}};
        let right={valueOf(){call++;return 2}};
        try{left<right}catch(e){thrown=e}
        return n===1&&call===0&&thrown===error;
    "#);
}

#[test]
fn proxy_trap_symbol_to_primitive_observable_once() {
    yes(r#"
        let e=[];
        let target={[Symbol.toPrimitive](hint){e.push("call:"+hint);return 7}};
        let proxy=new Proxy(target,{get(t,k,r){e.push(typeof k==="symbol"?"GetSymbol":"GetOther");return Reflect.get(t,k,r)}});
        return proxy>=7 && e.join(",")==="GetSymbol,call:number";
    "#);
}

#[test]
fn receiver_binding_and_hint_propagation() {
    yes(r#"
        let c=0;
        let left={tag:11,[Symbol.toPrimitive](h){if(this.tag===11&&h==="number")c++;return 11}};
        let right={tag:15,valueOf(){if(this.tag===15)c++;return 15}};
        return left<right && c===2;
    "#);
}

#[test]
fn nested_reentrant_comparison_preserves_outer_callback_continuation() {
    yes(r#"
        let e=[];
        let inner={valueOf(){e.push("inner");return 5}};
        let outer={valueOf(){e.push("outer1");let v=inner>3;e.push("outer2");return v?2:20}};
        return outer<7 && e.join(",")==="outer1,inner,outer2";
    "#);
}

#[test]
fn temporal_instant_relational_uses_generic_throw_path() {
    yes(r#"
        let v=new Temporal.Instant(111n),n=0;
        for (let op of [()=>v<v,()=>v<=v,()=>v>v,()=>v>=v]){
          try{op()}catch(e){if(e instanceof TypeError){n++;continue}throw e}
        }
        return n===4;
    "#);
}

#[test]
fn bigint_numeric_relations_after_coercion() {
    yes(r#"
        let n=0;
        const obj={[Symbol.toPrimitive](hint){if(hint==="number")n++;return 9007199254740993n}};
        return obj>9007199254740992n && obj<9007199254740994n && n===2;
    "#);
}

#[test]
fn negative_zero_and_nan_after_callback() {
    yes(r#"
        let n=0;
        let zero={valueOf(){n++;return -0}};
        let nan={valueOf(){n++;return NaN}};
        return !(zero<-0) && zero<=0 && !(nan<=0) && n===3;
    "#);
}

#[test]
fn mutated_right_method_observed_after_left_callback() {
    yes(r#"
        let trace=[];
        const right={valueOf(){trace.push("old");return 30}};
        const left={valueOf(){trace.push("left");right.valueOf=function(){trace.push("new");return 7};return 3}};
        return left<right && trace.join(",")==="left,new";
    "#);
}
