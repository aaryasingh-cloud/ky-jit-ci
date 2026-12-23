use jx_ir::runtime::value::Value;
use jx_ir::vm::source::run_source;

/// SEV-1 regression: a pattern that exhausts the matcher's step cap must answer
/// "no match" — the reference engine's backtrack-limit behaviour — and must
/// **never** fail the program. `/^(a+)+$/.test("a"×20+"X")` used to return
/// `Err("RegExp: complexity limit exceeded")`, which is fatal to the driver
/// (exit 1) and invisible to `try/catch`; node answers `false` in ~1 ms.
///
/// The call itself proves there is no exception: a thrown error would escape
/// the whole source instead of producing `false`. One `STEP_CAP` of work
/// (~5·10⁶ steps) is the bounded cost of the pathological case.
#[test]
fn step_cap_answers_no_match_and_never_fails_the_program() {
    let s = r#"
      function rep(n,c){var s='';for(var i=0;i<n;i++){s+=c;}return s;}
      var re=/^(a+)+$/;
      // Catastrophic backtracking (exponential) for a non-matching subject.
      if(re.test(rep(20,'a')+'X')!==false)return false;
      // Reachable answers are unchanged.
      if(re.test(rep(20,'a'))!==true)return false;
      if(re.test(rep(50,'a'))!==true)return false;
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
