use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

/// A pattern that exhausts the matcher's step cap must never answer a **wrong**
/// value and must never fail the program.
///
/// The old contract was "cap ⇒ `false`", which is wrong whenever the pattern
/// does match: `^(a?){20}a{20}$` over 20 `a`s exhausts the cap and matches
/// (node: `true`). A capped search is now re-decided on the pinned spec engine,
/// so the answer is `false` when the pattern truly cannot match, and a
/// **catchable** `RangeError` when even that engine cannot decide the search.
/// Both are guest-level completions; neither is a wrong `true`, and neither
/// aborts the driver.
#[test]
fn step_cap_never_answers_a_wrong_value_and_never_fails_the_program() {
    let s = r#"
      function rep(n,c){var s='';for(var i=0;i<n;i++){s+=c;}return s;}
      // Reachable match behind the step cap: node answers true, so must we.
      if(new RegExp('^(a?){20}a{20}$').test(rep(20,'a'))!==true)return false;
      // Catastrophic backtracking (exponential) for a non-matching subject:
      // false (node's answer) or a catchable RangeError, never true.
      try {
        if(/^(a+)+$/.test(rep(20,'a')+'X')!==false)return false;
      } catch(e) {
        if(!(e instanceof RangeError) && e.name!=='RangeError')return false;
      }
      // Reachable answers are unchanged.
      if(/^(a+)+$/.test(rep(20,'a'))!==true)return false;
      if(/^(a+)+$/.test(rep(50,'a'))!==true)return false;
      // A legitimate long linear scan still matches.
      if(/^a+$/.test(rep(20000,'a'))!==true)return false;
      return true;
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}

/// Program reuse must share only the *immutable* compiled program: a regex
/// literal still creates a new object on every evaluation (ES §22.2.3.1) and
/// two objects with the same source+flags keep independent `lastIndex`.
#[test]
fn cached_program_does_not_share_object_state() {
    let s = r#"
      var a=/x+g/, b=/x+g/;
      if(a===b)return false;              // identity: one object per evaluation
      var o={}; o.r=/x+g/;
      if(o.r!==o.r)return false;          // the same evaluation is one object
      var r1=/x+/g, r2=/x+/g;             // same source+flags: shared program
      if(r1.lastIndex!==0||r2.lastIndex!==0)return false;
      var m1=r1.exec('xxaxx');
      if(m1.index!==0||r1.lastIndex!==2)return false;
      if(r2.lastIndex!==0)return false;   // independent lastIndex
      var m2=r2.exec('xxaxx');
      if(m2.index!==0||r2.lastIndex!==2)return false;
      var m3=r1.exec('xxaxx');
      if(m3.index!==3||r1.lastIndex!==5)return false;
      // sticky and reset-on-failure still behave
      var y=/x/y; y.lastIndex=1;
      if(y.test('xx')!==true||y.lastIndex!==2)return false;
      y.lastIndex=1;
      if(y.test('ax')!==true||y.lastIndex!==2)return false;
      var g=/z/g; g.lastIndex=2;
      if(g.test('abc')!==false||g.lastIndex!==0)return false;
      return true;
    "#;
    assert_eq!(run_source(s).unwrap(), Value::Bool(true));
}
