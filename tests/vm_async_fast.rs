// JX-VM Tier-0 async/promise hot paths — semantic regression tests for the
// promise reaction scheduling (then/catch/finally), await suspend/resume, and
// job-queue drain reductions in `src/vm/ops_async.rs`.
//
// Every case runs through the real bytecode VM (`run_source` / `run_source_vm`)
// and is compared EXACTLY, so any observable drift in reaction order (FIFO per
// job queue), await suspension/resumption values, abrupt completions,
// thenable-assimilation call order, multiple awaits, or unhandled-rejection
// bookkeeping fails loudly.
//
// Expectations were captured from node v22 and confirmed byte-identical on the
// pre-change binary, so a failure means THIS change drifted. The reductions
// (shape_id-keyed promise membership, borrow-only state reads, allocation-free
// shape-name tests) are pure refactors: they must not change any value below.

use jx_ir::runtime::value::Value;
use jx_ir::vm::{helpers::heap_get, source::run_source_vm};

/// Run `src`; expect a settled Promise and return its settled value.
fn settled(src: &str) -> Value {
    let (v, vm) = run_source_vm(src).expect("verified VM execution");
    let Value::Object(o) = v else {
        panic!("expected a Promise result, got {v:?}");
    };
    let f = &heap_get(&vm.heap, o).expect("live promise").fields;
    assert_eq!(
        f.first(),
        Some(&Value::String("fulfilled".into())),
        "expected a fulfilled Promise, got state {f:?}"
    );
    f.get(1).cloned().unwrap_or(Value::Undefined)
}

/// Render a settled value to its comparable string form.
fn s(src: &str) -> String {
    match settled(src) {
        Value::String(s) => s.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Number(n) => jx_ir::vm::helpers::render(&Value::Number(n)),
        other => format!("{other:?}"),
    }
}

/// Run `src`; expect a settled Promise whose value is exactly `true`.
fn truth(src: &str) {
    assert_eq!(s(src), "true", "semantic check failed for:\n{src}");
}

// ── reaction order: FIFO per job queue ──────────────────────────────────────

#[test]
fn reactions_fire_in_registration_order() {
    // Three reactions on one already-resolved promise run FIFO.
    assert_eq!(
        s(r#"
        var log=[];
        var p=Promise.resolve(0);
        p.then(function(){log.push(1);});
        p.then(function(){log.push(2);});
        p.then(function(){log.push(3);});
        return p.then(function(){return log.join(",");});
    "#),
        "1,2,3"
    );
}

#[test]
fn chain_and_await_interleave_matches_node() {
    // await always defers one extra tick, so a plain .then queued after the
    // async call runs before the await resumes.
    assert_eq!(
        s(r#"
        var log=[];
        async function f(){ log.push("a"); await 0; log.push("c"); }
        f();
        Promise.resolve().then(function(){ log.push("p"); });
        log.push("s");
        return Promise.resolve().then().then().then().then(function(){ return log.join(","); });
    "#),
        "a,s,c,p"
    );
}

#[test]
fn catch_is_then_undefined_onrejected() {
    // .catch and the reject-handler arm of .then observe the same reason and
    // run in registration order.
    assert_eq!(
        s(r#"
        var log=[];
        var p=Promise.reject(5);
        p.catch(function(v){ log.push("c"+v); return v; });
        return p.then(function(){ log.push("t"); return "t"; },
                       function(v){ log.push("r"+v); return "r"; })
                .then(function(){ return log.join(","); });
    "#),
        "c5,r5"
    );
}

#[test]
fn multiple_reject_handlers_each_observe_reason() {
    assert_eq!(
        s(r#"
        var log=[];
        var p=Promise.reject("E");
        p.then(null,function(r){ log.push("a"+r); });
        p.then(null,function(r){ log.push("b"+r); });
        return p.catch(function(r){ log.push("c"+r); return log.join(","); });
    "#),
        "aE,bE,cE"
    );
}

// ── await suspension / resumption values ───────────────────────────────────

#[test]
fn await_yields_even_on_primitive() {
    truth(
        r#"
        var x=0;
        async function f(){ x=1; await 0; return x===2; }
        var p=f(); var sync=(x===1); x=2;
        return p.then(function(v){ return sync && v; });
    "#,
    );
}

#[test]
fn await_resumes_with_fulfilled_value() {
    assert_eq!(
        s(r#"
        async function f(){ var x=await 42; return x+1; }
        return f();
    "#),
        "43"
    );
}

#[test]
fn pending_promise_resumes_on_resolve() {
    truth(
        r#"
        var r;
        var p=new Promise(function(resolve){ r=resolve; });
        async function f(){ return (await p)===7; }
        var q=f(); r(7);
        return q;
    "#,
    );
}

#[test]
fn await_rejection_resumes_as_throw() {
    truth(
        r#"
        var reject,e={};
        var p=new Promise(function(res,j){ reject=j; });
        async function f(){ try{ await p; return false; }catch(v){ return v===e; } }
        var q=f(); reject(e);
        return q;
    "#,
    );
}

#[test]
fn multiple_awaits_preserve_locals_and_receiver() {
    truth(
        r#"
        var o={x:3, async f(){ var x=await 2; var y=await 4; return x+y+this.x===9; }};
        return o.f();
    "#,
    );
}

#[test]
fn await_loop_accumulates() {
    assert_eq!(
        s(r#"
        async function f(){ var s=0; for(var i=0;i<10;i++){ s+=await i; } return s; }
        return f();
    "#),
        "45"
    );
}

// ── abrupt completions ──────────────────────────────────────────────────────

#[test]
fn thrown_reaction_rejects() {
    truth("var e={}; return Promise.resolve(1).then(function(){throw e;}).catch(function(x){return x===e;});");
}

#[test]
fn async_throw_rejects_after_resume() {
    truth("var e={}; async function f(){ await 0; throw e; } return f().catch(function(v){return v===e;});");
}

#[test]
fn finally_runs_on_rejection_without_arguments() {
    truth(
        "var e={}, n=0; return Promise.reject(e).finally(function(){n=arguments.length+1;}) \
         .catch(function(x){return x===e && n===1;});",
    );
}

#[test]
fn finally_passes_through_original_value() {
    // A finally callback that returns a value does not override the settlement.
    assert_eq!(
        s("return Promise.resolve(55).finally(function(){return 999;}).then(function(v){return v;});"),
        "55"
    );
}

#[test]
fn finally_rejected_return_overrides_original() {
    truth("var e={}; return Promise.resolve(1).finally(function(){return Promise.reject(e);}).catch(function(x){return x===e;});");
}

#[test]
fn finally_both_paths_order() {
    assert_eq!(
        s(r#"
        var log=[];
        Promise.resolve(1).finally(function(){log.push("f1");}).then(function(v){log.push("t"+v);return "x";});
        Promise.reject(9).finally(function(){log.push("f2");}).catch(function(v){log.push("c"+v);return "y";});
        return Promise.resolve().then().then().then().then().then().then(function(){return log.join(",");});
    "#),
        "f1,f2,t1,c9"
    );
}

// ── thenable assimilation (observable call order) ───────────────────────────

#[test]
fn thenable_assimilation_call_order() {
    assert_eq!(
        s(r#"
        var log=[];
        var t={ then:function(res){ log.push("then"); res(99); } };
        Promise.resolve(t).then(function(v){ log.push("got"+v); return v; });
        return Promise.resolve().then().then().then(function(){ return log.join(","); });
    "#),
        "then,got99"
    );
}

#[test]
fn nested_thenable_assimilation_order() {
    assert_eq!(
        s(r#"
        var log=[];
        var inner={ then:function(res){ log.push("inner"); res(1); } };
        var outer={ then:function(res){ log.push("outer"); res(inner); } };
        return Promise.resolve(outer).then(function(v){ log.push("got"+v); return log.join(","); });
    "#),
        "outer,inner,got1"
    );
}

#[test]
fn fulfilled_reaction_adopts_promise() {
    truth("return Promise.resolve(1).then(function(){return Promise.resolve(7);}).then(function(x){return x===7;});");
}

#[test]
fn rejection_reason_that_is_a_promise_is_not_conflated() {
    // A rejected promise whose reason is itself a promise keeps the reason by
    // identity (not adopted as the fulfillment).
    truth(
        r#"
        var inner=Promise.resolve(1);
        return Promise.reject(inner).catch(function(r){ return r===inner; });
    "#,
    );
}

// ── combinators ─────────────────────────────────────────────────────────────

#[test]
fn promise_all_preserves_order() {
    assert_eq!(
        s("return Promise.all([Promise.resolve(1),Promise.resolve(2),Promise.resolve(3)]).then(function(r){return r.join('-');});"),
        "1-2-3"
    );
}

#[test]
fn promise_race_first_settlement_wins() {
    assert_eq!(
        s(r#"return Promise.race([Promise.resolve("first"),Promise.resolve("second")]).then(function(v){return v;});"#),
        "first"
    );
}

#[test]
fn promise_all_settled_reports_each() {
    assert_eq!(
        s("return Promise.allSettled([Promise.resolve(1),Promise.reject(2)]).then(function(r){return r.map(function(x){return x.status+':'+x.value+':'+x.reason;}).join('|');});"),
        "fulfilled:1:undefined|rejected:undefined:2"
    );
}

#[test]
fn promise_any_first_fulfillment() {
    assert_eq!(
        s("return Promise.any([Promise.reject(1),Promise.resolve(2)]).then(function(v){return v;});"),
        "2"
    );
}

// ── subclass promises (shape_id-keyed membership) ──────────────────────────

#[test]
fn subclass_promise_is_recognized() {
    // A derived Promise instance carries the canonical promise shape_id, so
    // the shape_id fast path in `vm_promise_completion` must accept it.
    truth(
        r#"
        class P extends Promise {}
        var p=new P(function(res){ res(5); });
        return p.then(function(v){ return v===5; });
    "#,
    );
}

#[test]
fn subclass_static_resolve_and_instanceof() {
    assert_eq!(
        s(r#"
        class P extends Promise {}
        var p=P.resolve(7);
        return p.then(function(v){ return (p instanceof P)+":"+v; });
    "#),
        "true:7"
    );
}

// ── value threading through a deep chain ────────────────────────────────────

#[test]
fn deep_chain_threads_value() {
    assert_eq!(
        s(r#"
        var p=Promise.resolve(0);
        for(var i=0;i<50;i++){ p=p.then(function(v){ return v+1; }); }
        return p;
    "#),
        "50"
    );
}

#[test]
fn passthrough_creates_distinct_promise() {
    truth(
        r#"
        var p=Promise.resolve(1), q=p.then();
        return q.then(function(x){ return p!==q && x===1; });
    "#,
    );
}

// ── unhandled-rejection bookkeeping (handled rejections stay silent) ────────

#[test]
fn handled_rejection_does_not_surface() {
    // A rejection with a registered handler completes normally; the entry
    // returns a fulfilled promise, never an abrupt completion.
    truth(
        r#"
        var seen=null;
        Promise.reject("boom").catch(function(r){ seen=r; });
        return Promise.resolve(1).then(function(){ return seen==="boom"; });
    "#,
    );
}