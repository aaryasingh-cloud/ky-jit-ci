// Regression: a normal Script completion is not the undefined sentinel.
// Assert the actual compiled tier rather than silently accepting a fallback.
use std::{fs, process::Command, sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
fn check(source:&str,want:&str,require_compiled:bool) {
    let p=std::env::temp_dir().join(format!("jx-completion-{}-{}.js",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
    fs::write(&p,source).unwrap();
    let out=Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1").arg(&p).output().unwrap();
    let _=fs::remove_file(p);
    let err=String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(),"{source}: {err}");
    assert_eq!(String::from_utf8(out.stdout).unwrap(),want,"{source}: {err}");
    if require_compiled {
        assert_eq!(err.lines().filter(|s|s.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec!["JX-TIER: compiled"],"{source}");
    }
}
#[test]
fn compiled_expression_completion() {
    for (src,want) in [
        ("var answer=(123*17-91)/2;answer;","1000\n"),
        ("var answer=0;for(var i=0;i<100;i++) answer+=i;answer;","4950\n"),
        ("function f(x){return x*3+1;}var answer=f(14);answer;","43\n"),
        ("var answer=1.25*4+0.5;answer;","5.5\n"),
        ("var x=9;var answer=x>5?x*7:x-1;answer;","63\n"),
        ("var a=[3,5,7,11];var answer=a[1]+a[3];answer;","16\n"),
        ("var answer=(305419896 ^ 252645135) >>> 0;answer;","490428791\n"),
        ("function outer(x){return function(y){return x+y;};}var f=outer(40);var answer=f(2);answer;","42\n"),
    ] { check(src,want,true); }
}
#[test]
fn empty_completions_do_not_discard_previous_value() {
    check("var x=42;x;var y=9;;","42\n",true);
    check("var x=42;x;{let y=9;}","42\n",true);
    check("var x=42;x;var y=1?2:3;","42\n",true);
}
#[test]
fn scalar_completion_rendering() {
    check("function f(){return 5.5;}f();","5.5\n",true);
    check("1===2;","false\n",true);
    check("null;","null\n",true);
    check("void 0;","",false);
}
#[test]
fn compound_completion_requires_semantic_tier() {
    // Until the compound statement's value is modeled by SSA, require the
    // CLI to preserve semantics through fallback rather than echo sentinel 1.
    check("if(true){42;}else{7;}","42\n",false);
    check("try{42;}finally{7;}","42\n",false);
}
