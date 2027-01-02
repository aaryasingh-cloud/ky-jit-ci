// Microtask-order contract for Promise ADOPTION (`src/vm/ops_async.rs`).
//
// Resolving a promise with a thenable is TWO spec jobs, not one:
// `NewPromiseResolveThenableJob` (§27.2.1.3.2 step 15) runs
// `PerformPromiseThen`, and the reaction it registers is a second job. The VM
// used to settle in one step, so `new Promise(r=>r(p))` and
// `then(()=>Promise.resolve())` settled one microtask early
// (`k1 plain outer-then k2 k3` instead of node's `k1 plain k2 outer-then k3`).
//
// Every expectation below was captured from node v22.24.0 and is compared
// EXACTLY. A failure means the adoption order drifted — an early, late or
// doubled reaction, which is the exact failure mode of this surface.
//
// The two timing cases pin the settle cost: a promise's reactions live on the
// promise, so settling one costs O(its own reactions). The old flat
// `promise_waiters` scan made these quadratic (8k-deep chain ≈ 15 s, 50k
// pending promises + 2k jobs ≈ 85 s).

use jx_ir::runtime::value::Value;
use jx_ir::vm::helpers::{heap_get, render};
use jx_ir::vm::source::run_source_vm;
use std::time::Instant;

/// Run `src` (which must `return` a Promise) and return its settled value.
fn settled(src: &str) -> Value {
    let (v, vm) = run_source_vm(src).expect("verified VM execution");
    let Value::Object(o) = v else { panic!("expected a Promise result, got {v:?}") };
    let fields = &heap_get(&vm.heap, o).expect("live promise").fields;
    assert_eq!(
        fields.first(),
        Some(&Value::String("fulfilled".into())),
        "expected a fulfilled Promise, got state {fields:?}"
    );
    fields.get(1).cloned().unwrap_or(Value::Undefined)
}

/// Run `src` and render its settled value as text.
fn value(src: &str) -> String {
    render(&settled(src))
}

fn timed(src: &str) -> (String, f64) {
    let start = Instant::now();
    let out = value(src);
    (out, start.elapsed().as_secs_f64())
}

/// 12 extra ticks after the case's own jobs: enough for every chain here to
/// drain, so the transcript is decided by the VM's own scheduling.
const TICKS: &str = "Promise.resolve()\
.then().then().then().then().then().then().then().then().then().then().then().then()";

#[test]
fn adoption_hop_counts_match_node() {
    // Hops between a job queued now and the settlement of each derived promise.
    // node: adoption of a settled promise = 2 (thenable job + reaction),
    // `then(()=>Promise.resolve())` = 3, nested adoption = 3, adoption of a
    // pending promise = 3, async function returning a promise = 2, plain
    // `.then` on a settled promise = 0.
    let src = format!(
        r#"
        var log=[];
        function hops(promise,label){{
          var n=0,done=false;
          promise.then(function(){{done=true;}});
          function step(){{ if(done){{log.push(label+'='+n);return;}} n++; Promise.resolve().then(step); }}
          Promise.resolve().then(step);
        }}
        hops(new Promise(function(r){{r(Promise.resolve('A'));}}),'A');
        hops(Promise.resolve().then(function(){{return Promise.resolve('B');}}),'B');
        (function(){{var q=Promise.resolve('C');hops(Promise.resolve().then(function(){{return q;}}),'C');}})();
        (function(){{var a=Promise.resolve('D');var b=new Promise(function(r){{r(a);}});hops(new Promise(function(r){{r(b);}}),'D');}})();
        (function(){{var res;var pend=new Promise(function(r){{res=r;}});hops(new Promise(function(r){{r(pend);}}),'E');Promise.resolve().then(function(){{res('E');}});}})();
        (function(){{async function af(){{return Promise.resolve('F');}}hops(af(),'F');}})();
        hops(Promise.resolve('G'),'G');
        return {TICKS}.then(function(){{return log.sort().join(',');}});
        "#
    );
    assert_eq!(value(&src), "A=2,B=3,C=3,D=3,E=3,F=2,G=0");
}

#[test]
fn adopting_a_settled_promise_keeps_its_two_jobs() {
    // The reported SEV-2 shape: `new Promise(r=>r(p))` must NOT settle before
    // the jobs queued after it.
    let src = format!(
        r#"
        var log=[];
        var q=Promise.resolve('k1');
        new Promise(function(r){{r(q);}}).then(function(v){{log.push('adopt:'+v);}});
        log.push('plain');
        Promise.resolve().then(function(){{log.push('k2');}});
        Promise.resolve().then(function(){{log.push('k3');}});
        Promise.resolve().then(function(){{log.push('k4');}});
        return {TICKS}.then(function(){{return log.join(',');}});
        "#
    );
    assert_eq!(value(&src), "plain,k2,k3,k4,adopt:k1");
}

#[test]
fn then_returning_a_promise_adopts_two_jobs_later() {
    let src = format!(
        r#"
        var log=[];
        Promise.resolve().then(function(){{return Promise.resolve('i1');}}).then(function(v){{log.push('i-then:'+v);}});
        Promise.resolve().then(function(){{log.push('i-j1');}});
        Promise.resolve().then(function(){{log.push('i-j2');}});
        Promise.resolve().then(function(){{log.push('i-j3');}});
        return {TICKS}.then(function(){{return log.join(',');}});
        "#
    );
    assert_eq!(value(&src), "i-j1,i-j2,i-j3,i-then:i1");
}

#[test]
fn adopting_a_pending_promise_registers_then_settles() {
    // The thenable job runs while the source is still pending, so it registers
    // the reaction (no extra turn at settle time).
    let src = format!(
        r#"
        var log=[]; var res;
        var pend=new Promise(function(r){{res=r;}});
        new Promise(function(r){{r(pend);}}).then(function(v){{log.push('got:'+v);}});
        Promise.resolve().then(function(){{log.push('t1');}});
        Promise.resolve().then(function(){{log.push('t2');res('v');}});
        Promise.resolve().then(function(){{log.push('t3');}});
        return {TICKS}.then(function(){{return log.join(',');}});
        "#
    );
    assert_eq!(value(&src), "t1,t2,t3,got:v");
}

#[test]
fn adopting_a_rejected_promise_keeps_its_two_jobs() {
    let src = format!(
        r#"
        var log=[];
        new Promise(function(r){{r(Promise.reject('J'));}}).catch(function(e){{log.push('catch:'+e);}});
        Promise.resolve().then(function(){{log.push('j1');}});
        Promise.resolve().then(function(){{log.push('j2');}});
        Promise.resolve().then(function(){{log.push('j3');}});
        return {TICKS}.then(function(){{return log.join(',');}});
        "#
    );
    assert_eq!(value(&src), "j1,j2,j3,catch:J");
}

#[test]
fn combinator_of_adopting_promises_keeps_registration_order() {
    // Both elements are adopted promises, so `Promise.all`'s and
    // `Promise.race`'s reactions are released in registration order when the
    // elements settle.
    let src = format!(
        r#"
        var log=[];
        var a1=new Promise(function(r){{r(Promise.resolve('a'));}});
        var a2=new Promise(function(r){{r(Promise.resolve('b'));}});
        Promise.all([a1,a2]).then(function(v){{log.push('all:'+v.join('|'));}});
        Promise.race([a2]).then(function(v){{log.push('race:'+v);}});
        log.push('sync');
        Promise.resolve().then(function(){{log.push('p1');}});
        Promise.resolve().then(function(){{log.push('p2');}});
        return {TICKS}.then(function(){{return log.join(',');}});
        "#
    );
    assert_eq!(value(&src), "sync,p1,p2,all:a|b,race:b");
}

#[test]
fn async_function_returning_a_promise_adopts_it() {
    let src = format!(
        r#"
        var log=[];
        async function af(){{ return Promise.resolve('v9'); }}
        af().then(function(v){{log.push('t9:'+v);}});
        log.push('plain');
        Promise.resolve().then(function(){{log.push('j1');}});
        Promise.resolve().then(function(){{log.push('j2');}});
        return {TICKS}.then(function(){{return log.join(',');}});
        "#
    );
    assert_eq!(value(&src), "plain,j1,j2,t9:v9");
}

#[test]
fn finally_passthrough_and_foreign_thenable_order_unchanged() {
    // Not an adoption: `.finally` on a settled promise is one reaction, and a
    // foreign thenable is one thenable job.
    let src = format!(
        r#"
        var log=[];
        var p=Promise.resolve(1);
        p.finally(function(){{log.push('f');}}).then(function(v){{log.push('t:'+v);}});
        Promise.resolve().then(function(){{log.push('a');}});
        Promise.resolve().then(function(){{log.push('b');}});
        Promise.resolve().then(function(){{log.push('c');}});
        return {TICKS}.then(function(){{return log.join(',');}});
        "#
    );
    assert_eq!(value(&src), "f,a,b,c,t:1");
    let src = format!(
        r#"
        var log=[];
        var t={{then:function(r){{log.push('then');r(99);}}}};
        Promise.resolve(t).then(function(v){{log.push('got'+v);}});
        Promise.resolve().then(function(){{log.push('a');}});
        Promise.resolve().then(function(){{log.push('b');}});
        return {TICKS}.then(function(){{return log.join(',');}});
        "#
    );
    assert_eq!(value(&src), "then,a,b,got99");
}

#[test]
fn deep_then_chain_is_linear_not_quadratic() {
    // 8000 reactions on 8000 pending promises. Settling each used to scan every
    // pending promise (≈15 s); with per-promise reactions it is linear.
    let (out, secs) = timed(
        r#"
        var p=Promise.resolve(0);
        for(var i=0;i<8000;i++){ p=p.then(function(v){return v+1;}); }
        return p;
        "#,
    );
    assert_eq!(out, "8000");
    assert!(secs < 10.0, "8000-deep .then chain took {secs}s (quadratic settle)");
}

#[test]
fn settling_unrelated_promises_does_not_scan_all_pending() {
    // 50k pending promises each with a reaction, then 2000 independent jobs.
    // The old flat scan cost O(50k) per settle (≈85 s).
    let (out, secs) = timed(
        r#"
        var K=2000,P=50000;
        for(var i=0;i<P;i++){ new Promise(function(){}).then(function(){}); }
        var done=0;
        for(var i=0;i<K;i++){ Promise.resolve(i).then(function(){done++;}); }
        return Promise.resolve().then().then().then().then().then().then().then().then()
            .then(function(){return done;});
        "#,
    );
    assert_eq!(out, "2000");
    assert!(secs < 20.0, "50k pending promises + 2k jobs took {secs}s (flat settle scan)");
}
