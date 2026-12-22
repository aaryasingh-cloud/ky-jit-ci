use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

#[test]
fn relational_to_primitive_exact_effect_order_and_hints() {
    let source=r#"
      const effects=[];
      const left={get [Symbol.toPrimitive](){effects.push('get-left');return function(h){effects.push('call-left:'+h);return 3}}};
      const right={get [Symbol.toPrimitive](){effects.push('get-right');return function(h){effects.push('call-right:'+h);return 5}}};
      const result=left<right;
      return result && effects.join(',')==='get-left,call-left:number,get-right,call-right:number';
    "#;
    assert_eq!(run_source(source).unwrap(),Value::Bool(true));
}

#[test]
fn relational_to_primitive_noncallable_and_ordered_fallback() {
    let source=r#"
      let calls=0;
      const x={[Symbol.toPrimitive]:undefined,valueOf(){calls++;return {}},toString(){calls++;return '5'}};
      return x<=5 && calls===2;
    "#;
    assert_eq!(run_source(source).unwrap(),Value::Bool(true));
}

#[test]
fn relational_to_primitive_error_completion_identity_and_no_replay() {
    let source=r#"
      const marker={message:'original'};
      let read=0,invoke=0;
      const left=Object.defineProperty({},Symbol.toPrimitive,{
        get(){read++;return function(h){invoke++;throw marker;}}
      });
      let caught=null;
      try{left<=2}catch(e){caught=e}
      return read===1 && invoke===1 && caught===marker;
    "#;
    assert_eq!(run_source(source).unwrap(),Value::Bool(true));
}

#[test]
fn relational_to_primitive_right_effects_after_left_once() {
    let source=r#"
      let events=[];
      const rhs={valueOf(){events.push('old-right');return 0}};
      const lhs={valueOf(){events.push('left');rhs.valueOf=()=>{events.push('new-right');return 7};return 3}};
      const v=lhs<rhs;
      return v && events.join(',')==='left,new-right';
    "#;
    assert_eq!(run_source(source).unwrap(),Value::Bool(true));
}

#[test]
fn temporal_instant_relational_throws_through_general_coercion() {
    let source=r#"
      const x=new Temporal.Instant(100n);
      let count=0;
      for(const f of [()=>x<x,()=>x<=x,()=>x>x,()=>x>=x]){
        try{f()}catch(e){if(e instanceof TypeError){count++;continue}throw e}
      }
      return count===4;
    "#;
    assert_eq!(run_source(source).unwrap(),Value::Bool(true));
}
