//! AsyncFunction Await continuation regression tests.
use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get,source::run_source_vm};
fn check(src:&str){
    let (v,vm)=run_source_vm(src).expect("verified VM execution");
    let Value::Object(o)=v else {panic!("expected Promise");};
    let f=&heap_get(&vm.heap,o).unwrap().fields;
    assert_eq!(f.first(),Some(&Value::String("fulfilled".into())));
    assert_eq!(f.get(1),Some(&Value::Bool(true)));
}
#[test]
fn await_yields_even_on_primitive(){
    check("var x=0; async function f(){x=1; await 0; return x===2;} var p=f(); var sync=x===1; x=2; return p.then(function(v){return sync && v;});");
}
#[test]
fn pending_promise_resumes(){
    check("var r; var p=new Promise(function(resolve){r=resolve;}); async function f(){return (await p)===7;} var q=f(); r(7); return q;");
}
#[test]
fn repeated_await_preserves_locals_and_receiver(){
    check("var o={x:3,async f(){var x=await 2; var y=await 4; return x+y+this.x===9;}}; return o.f();");
}
#[test]
fn rejection_caught_after_resume(){
    check("var reject,e={};var p=new Promise(function(r,j){reject=j;});async function f(){try{await p;return false;}catch(v){return v===e;}}var q=f();reject(e);return q;");
}
#[test]
fn return_through_awaited_finally(){
    check("var x=0;async function f(){try{return 7;}finally{await 0;x=1;}}return f().then(function(v){return v===7 && x===1;});");
}
#[test]
fn async_reaction_returns_before_resume(){
    check("var x='';var p=Promise.resolve(1);var q=p.then(async function(){x+='a';await 0;x+='c';});p.then(function(){x+='b';});return q.then(function(){return x==='abc';});");
}
#[test]
fn foreign_then_getter_is_sync_and_then_call_is_deferred(){
    check("var x=0;var t={get then(){x=1;return function(r){r(x===2);};}};async function f(){return await t;}var q=f();var sync=x===1;x=2;return q.then(function(v){return sync && v;});");
}
#[test]
fn throwing_then_getter_rejects_await(){
    check("var e={};async function f(){try{await {get then(){throw e;}};return false;}catch(v){return v===e;}}return f();");
}
#[test]
fn resumed_async_return_assimilates_thenable(){
    check("async function f(){await 0;return {then:function(r){r(7);}};}return f().then(function(v){return v===7;});");
}
#[test]
fn resumed_async_throw_rejects(){
    check("var e={};async function f(){await 0;throw e;}return f().catch(function(v){return v===e;});");
}

#[test]
fn verified_entry_await_waits_for_async_function(){
    use jx_ir::vm::{bytecode::*,interpreter::Interpreter,opcodes::Instr};
    fn func(name:&str,params:u32,regs:u32,constants:Vec<Constant>,instrs:Vec<Instr>)->BytecodeFunction{
        let mut markers=Vec::new();
        for (i,instr) in instrs.iter().enumerate(){
            let pc=Pc::new(0,i as u32);
            let op=instr.opcode();
            if op.may_allocate(){markers.push(Marker{pc,kind:MarkerKind::Alloc});}
            if op.may_call(){markers.push(Marker{pc,kind:MarkerKind::Call});}
            if op.is_safepoint(){markers.push(Marker{pc,kind:MarkerKind::Safepoint});}
        }
        BytecodeFunction{name:name.into(),param_count:params,register_count:regs,constants,
            blocks:vec![Block{instrs}],handlers:vec![],markers,src_map:vec![]}
    }
    let f=func("«async»f",0,2,vec![Constant::Int(42)],vec![
        Instr::Const{dst:0,k:0},Instr::Await{dst:1,val:0},Instr::Ret{val:1}]);
    let m=func("<main>",0,3,vec![],vec![
        Instr::Closure{dst:0,fid:0},Instr::Call{dst:1,callee:0,args:vec![]},
        Instr::Await{dst:2,val:1},Instr::Ret{val:2}]);
    assert_eq!(Interpreter::new().run(&BytecodeModule::new(vec![f,m],1)),Ok(Value::Int(42)));
}
#[test]
fn synchronous_observation_precedes_async_assignment(){
    use jx_ir::vm::source::run_source_vm;
    for src in [
        "var r=0;async function f(){r=await 42;}f();return r;",
        "var r=0;var f=async function(){r=await 7;};f();return r;",
    ]{
        let (v,_)=run_source_vm(src).expect("verified VM execution");
        assert_eq!(v,Value::Int(0));
    }
}
