//! CLI tier identity: no AST execution in the default or explicit production
//! lanes; no success from replaying native side exits.
use std::{fs, process::{Command,Output}, sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
fn run(source:&str,args:&[&str])->Output {
    let p=std::env::temp_dir().join(format!("jx-strict-tier-{}-{}.js",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
    fs::write(&p,source).unwrap();
    let o=Command::new(env!("CARGO_BIN_EXE_jx")).env_remove("JX_FORCE_VM").env("JX_TRACE_TIER","1").args(args).arg(&p).output().unwrap();
    let _=fs::remove_file(p);o
}
fn stderr(o:&Output)->String{String::from_utf8_lossy(&o.stderr).into_owned()}
fn success(o:&Output,want:&str,tier:&str){
    let e=stderr(o);
    assert!(o.status.success(),"{e}");
    assert_eq!(String::from_utf8_lossy(&o.stdout),want);
    assert_eq!(e.lines().filter(|l|l.starts_with("JX-TIER:")).collect::<Vec<_>>(),vec![format!("JX-TIER: {tier}")]);
}
#[cfg(feature = "llvm-backend")]
#[test]
fn strict_lanes_and_default() {
    for args in [&["--tier=metal-only"][..],&["--tier=hybrid"][..],&[][..]]{
        let o=run("21*2;",args);
        success(&o,"42\n","compiled");
        assert!(stderr(&o).contains("JX-BACKEND: llvm21-metal"));
    }
    let legacy=run("21*2;",&["--tier=legacy-native-only"]);
    success(&legacy,"42\n","compiled");
    assert!(stderr(&legacy).contains("JX-BACKEND: legacy-x86_64"));
    success(&run("21*2;",&["--tier=vm-only"]),"42\n","vm");
    success(&run("21*2;",&["--tier=reference-only"]),"42\n","interpreter");
}
#[test]
fn strict_native_rejection_and_vm_admission() {
    let src="try { throw 7; } catch(e) { e+35; }";
    let native=run(src,&["--tier=metal-only"]);
    assert!(!native.status.success(),"{}",stderr(&native));
    assert!(!stderr(&native).contains("JX-TIER-ENTER:"));
    for args in [&["--tier=vm-only"][..],&["--tier=hybrid"][..],&[][..]] {
        let o=run(src,args);
        assert!(!stderr(&o).contains("JX-TIER-ENTER: interpreter"));
        assert!(!stderr(&o).contains("JX-TIER: interpreter"));
        // VM may not implement Script completion through try/catch yet.
        // A failure remains a failure; never credit the reference oracle.
        if o.status.success(){assert!(stderr(&o).contains("JX-TIER: vm"));}
    }
}
#[test]
fn unsupported_module_cannot_be_credited() {
    let o=run("import {x} from './missing.js'; x;",&["--tier=hybrid","--module"]);
    assert!(!o.status.success());
    assert!(!stderr(&o).contains("JX-TIER-ENTER:"));
}
#[test]
fn vm_host_print_no_extra_echo(){
    success(&run("print(42); 99;",&["--tier=vm-only"]),"42\n","vm");
    success(&run("var print=function(x){return x+1;};print(41);",&["--tier=vm-only"]),"42\n","vm");
}

#[test]
fn vm_recursive_declaration_capture(){
    for (src,want) in [
        ("function outer(){function f(n){return n?(()=>f(n-1))():42;}return f(3);}outer();","42\n"),
        ("function outer(){function f(){return ()=>f();}var g=f();f=function(){return 42;};return g();}outer();","42\n"),
        ("function f(){return f;}var g=f;f=function(){return 42;};g()();","42\n"),
        ("function f(f){return f;}f(42);","42\n"),
        ("function f(){var f=42;return f;}f();","42\n"),
    ] {success(&run(src,&["--tier=vm-only"]),want,"vm");}
}

#[cfg(feature = "llvm-backend")]
#[test]
fn native_literal_number_division_and_remainder(){
    for (src,want) in [
        ("1/0;","Infinity\n"),("0/0;","NaN\n"),("-1/0;","-Infinity\n"),
        ("1/(-0);","-Infinity\n"),("7/2;","3.5\n"),("-7/2;","-3.5\n"),
        ("0/-2;","-0\n"),("-6%3;","-0\n"),("5%0;","NaN\n"),
        ("5.5%2;","1.5\n"),("84/2;","42\n"),
    ] {success(&run(src,&["--tier=metal-only"]),want,"compiled");}
}

#[test]
fn native_side_exit_does_not_replay(){
    let o=run("print(17);var r=new RegExp('x');print(18);",&["--tier=hybrid"]);
    let e=stderr(&o);
    assert!(!e.contains("JX-TIER-ENTER: interpreter"));
    let entered=e.lines().filter(|s|s.starts_with("JX-TIER-ENTER:")).collect::<Vec<_>>();
    assert_eq!(entered.len(),1,"{e}");
    if o.status.success(){
        assert_eq!(String::from_utf8_lossy(&o.stdout),"17\n18\n");
    }else{
        assert_eq!(entered,vec!["JX-TIER-ENTER: compiled"]);
        assert_eq!(String::from_utf8_lossy(&o.stdout),"17\n");
        assert!(e.contains("no replay"),"{e}");
    }
}

#[test]
fn vm_concise_arrow_captures_its_parameters(){
    for src in [
        "var make=x=>()=>x;make(42)();",
        "var make=x=>y=>()=>x+y;make(20)(22)();",
        "var make=x=>[()=>x,()=>++x];var a=make(40);a[1]();a[1]();a[0]();",
        "var make=x=>({f:()=>x});make(42).f();",
    ] {success(&run(src,&["--tier=vm-only"]),"42\n","vm");}
}

#[cfg(feature = "llvm-backend")]
#[test]
fn llvm_float_constants_and_real_arithmetic(){
    for (src,want) in [
        ("2.5+3.5;","6\n"),("1.25*4.5;","5.625\n"),
        ("7.5/2.0;","3.75\n"),("2.5-3.25;","-0.75\n"),
        ("1/0;","Infinity\n"),("0/0;","NaN\n"),
    ]{
        let o=run(src,&["--tier=metal-only"]);
        success(&o,want,"compiled");
        assert!(stderr(&o).contains("JX-BACKEND: llvm21-metal"));
    }
    let o=run("print(42);",&["--tier=metal-only"]);
    assert!(!o.status.success());
    assert!(!stderr(&o).contains("JX-TIER-ENTER:"));
}

#[test]
fn vm_child_function_names_do_not_create_phantom_locals(){
    for src in [
        "var f;(function(){f=function f(){return 42;};var z=function(){return f();};})();f();",
        "var f;(function(){f=function f(){return 42;};var z=function(){return f();};})();globalThis.f();",
        "function outer(){var f; (function(){f=function f(){return 42;};var z=()=>f();})();return f();}outer();",
        "var f=5;function outer(){function g(f){return f;}return ()=>f;}outer()()+37;",
    ]{success(&run(src,&["--tier=vm-only"]),"42\n","vm");}
}

#[test]
fn legacy_integer_quotient_explicit_to_int32(){
    for (src,want) in [
        ("let x=0;let y=0;while(x<7){x=x+1;y=(x/2)|0;}y;","3\n"),
        ("let x=0;let y=0;while(x<7){x=x+1;y=(x/-2)|0;}y;","-3\n"),
        ("function f(x,y){return (x/y)|0;}f(7,0);","0\n"),
        ("function f(x,y){return (x/y)|0;}f(-2147483648,-1);","-2147483648\n"),
        ("let x=0;let y=0;while(x<7){x=x+1;y=(x/2)|0;}x/2;","3.5\n"),
    ]{success(&run(src,&["--tier=legacy-native-only"]),want,"compiled");}
    // Unary minus on a computed double is not expressible in the legacy
    // SSA lowering; `legacy-native-only` must decline cleanly before entry
    // (never a SIGSEGV, never a replay through the interpreter).
    let o=run("let x=0;let y=0;while(x<7){x=x+1;y=(-x/2)|0;}y;",&["--tier=legacy-native-only"]);
    assert!(!o.status.success(),"{}",stderr(&o));
    assert!(!stderr(&o).contains("JX-TIER-ENTER:"),"{}",stderr(&o));
    assert!(stderr(&o).contains("declined before entry"),"{}",stderr(&o));
}

#[test]
fn vm_free_names_do_not_leak_through_nested_scopes(){
    for src in [
        "var out;(function(){var f=5;out=function named(x){function f(y){return y?f(y-1):42;}return f(x);};})();out(2);",
        "var out;(function(){out=function named(x){function f(y){return y?(()=>f(y-1))():42;}return f(x);};})();out(2);",
        "var out;(function(){out=function named(x){function f(y){return y?(()=>f(y-1))():42;}return f(x);};var z=()=>out(2);})();out(2);",
        "function outer(){var x=42;return ()=>{function inner(x){return x;}return x+inner(0);};}outer()();",
    ]{success(&run(src,&["--tier=vm-only"]),"42\n","vm");}
}

#[test]
fn vm_bigint_exact_conversion(){
    for (src,want) in [
        ("BigInt('0xFF');","255n\n"),
        ("BigInt('0b101010');","42n\n"),
        ("BigInt('0O52');","42n\n"),
        ("BigInt('340282366920938463463374607431768211456');","340282366920938463463374607431768211456n\n"),
        ("BigInt(1e30);","1000000000000000019884624838656n\n"),
        ("BigInt(-0);","0n\n"),
    ]{success(&run(src,&["--tier=vm-only"]),want,"vm");}
}

#[test]
fn vm_arrow_capture_does_not_shadow_lexical_receiver(){
    for src in [
        "var o={m:function(){return ()=>this;}};o.m()()===o?42:0;",
        "var o={m:function(){return x=>()=>this;}};o.m()(0)()===o?42:0;",
        "var f=()=>this;var o={f:f};o.f()===this?42:0;",
        "var o={m:function(){return x=>{return ()=>this;};}};o.m()(0)()===o?42:0;",
    ]{success(&run(src,&["--tier=vm-only"]),"42\n","vm");}
}

#[test]
fn vm_bigint_width_and_primitive_equality(){
    for (src,want) in [
        ("BigInt.asIntN(8,255n);","-1n\n"),
        ("BigInt.asUintN(8,-1n);","255n\n"),
        ("BigInt.asIntN(0,123n);","0n\n"),
        ("BigInt.asIntN(9007199254740991,-1n);","-1n\n"),
        ("Object.is(42n,BigInt('42'));","true\n"),
        ("42n===BigInt('42');","true\n"),
        ("42n===42;","false\n"),
        ("typeof 42n;","bigint\n"),
    ]{success(&run(src,&["--tier=vm-only"]),want,"vm");}
}

#[test]
fn vm_default_dense_array_sort_and_callable_array(){
    for (src,want) in [
        ("var a=['z','b','a'];a.sort()===a&&a.join(',')==='a,b,z';","true\n"),
        ("var a=[3,10,2];a.sort();a.join(',');","10,2,3\n"),
        ("var a=[undefined,'z','a'];a.sort();a[0]+a[1];","az\n"),
        ("Array(1,2,3).length;","3\n"),
        ("var a=Array(3);a.push(42);a[3];","42\n"),
    ]{success(&run(src,&["--tier=vm-only"]),want,"vm");}
}

#[test]
fn vm_primitive_equality_representations(){
    for src in [
        "null == undefined;",
        "false == 0;",
        "true == '1';",
        "!(NaN == 'not a number');",
        "!(NaN == NaN);",
        "Math.sqrt(1764) === 42;",
        "var a=['b','a'];Array.prototype.sort.call(a);a.join(',')==='a,b';",
    ] {success(&run(src,&["--tier=vm-only"]),"true\n","vm");}
}

#[test]
fn vm_bigint_arithmetic(){
    for (src,want) in [
        ("(1n<<100n)+42n;","1267650600228229401496703205418n\n"),
        ("(-42n)/9n;","-4n\n"),
        ("(-42n)%9n;","-6n\n"),
        ("(-43n)>>1n;","-22n\n"),
        ("42n<<(-1n);","21n\n"),
        ("~42n;","-43n\n"),
        ("3n**5n;","243n\n"),
    ]{success(&run(src,&["--tier=vm-only"]),want,"vm");}
}

#[test]
fn vm_numeric_update_preserves_old_numeric_kind(){
    for (src,want) in [
        ("var n=42n;n++;n;","43n\n"),
        ("var n=42n;--n;","41n\n"),
        ("var n=42n;n++;n--;n;","42n\n"),
        ("var n=42n;n++;","42n\n"),
        ("var n='42';var old=n++;typeof old==='number'&&old===42&&n===43;","true\n"),
        ("var o={n:42n};var v=o.n++;v===42n&&o.n===43n;","true\n"),
    ]{success(&run(src,&["--tier=vm-only"]),want,"vm");}
}

#[test]
fn vm_direct_eval_arrow_lexical_receiver(){
    for src in [
        "var o={m:function(){return ()=>eval('this');}};o.m()()===o;",
        "var o={m:function(){return eval('()=>this');}};o.m()()===o;",
        "function Dog(n){this.name=n;this.f=()=>eval('this.name');}new Dog('Max').f()==='Max';",
        "function Dog(n){this.name=n;this.f=()=>eval('(()=>this.name)()');}new Dog('Max').f()==='Max';",
    ]{success(&run(src,&["--tier=vm-only"]),"true\n","vm");}
}

#[test]
fn vm_number_and_string_static_methods(){
    for src in [
        "Number()===0 && Number(42n)===42;",
        "Number.isNaN(NaN)&&!Number.isNaN('x')&&!Number.isNaN(undefined);",
        "Number.isFinite(42)&&!Number.isFinite('42')&&!Number.isFinite(Infinity);",
        "Number.isInteger(-0)&&!Number.isInteger(1.5)&&!Number.isInteger(1n);",
        "Number.isSafeInteger(9007199254740991)&&!Number.isSafeInteger(9007199254740992);",
        "Number.parseInt===parseInt && Number.parseFloat===parseFloat;",
        "Number.EPSILON===2**(-52)&&Number.MIN_VALUE>0&&Number.MAX_VALUE<Infinity;",
        "String.fromCharCode(65,66,67)==='ABC' && String.fromCodePoint(0x1f600).length===2;",
        "String.fromCharCode(0xd800).length===1 && String.fromCharCode(0xd800)===String.fromCodePoint(0xd800);",
        "'abc'[5]===undefined&&'abc'[1]==='b';",
        "Math.PI>3&&Math.E>2&&Math.SQRT2>1;",
        "var o={x:42};Object(o)===o;",
        "parseInt('10',4294967298)===2;",
    ]{success(&run(src,&["--tier=vm-only"]),"true\n","vm");}
}

#[test]
fn vm_array_search_and_at(){
    for src in [
        "[1,2,1].indexOf(1)===0 && [1,2,1].lastIndexOf(1)===2;",
        "[NaN].includes(NaN) && [NaN].indexOf(NaN)===-1;",
        "[-0].includes(0)&&[-0].indexOf(0)===0;",
        "var a=Array(3);a[1]=42;a.includes(undefined)&&a.indexOf(undefined)===-1&&a.indexOf(42)===1;",
        "[1,2,3].at(-1)===3&&[1,2,3].at(3)===undefined;",
        "[1,2,1].lastIndexOf(1,undefined)===0&&[1,2,1].indexOf(1,-1)===2;",
        "Array.prototype.indexOf.call({length:3,1:42},42)===1;",
        "Array.of(42).length===1&&Array.of(42)[0]===42;",
        "[42n].indexOf(BigInt('42'))===0&&![42n].includes(42);",
    ]{success(&run(src,&["--tier=vm-only"]),"true\n","vm");}
}

#[test]
fn vm_exact_bigint_mixed_comparison_and_truthiness(){
    for src in [
        "9007199254740993n>9007199254740992&&9007199254740993n!=9007199254740992;",
        "42n==42&&42n=='0x2a'&&42n!==42;",
        "1n<1.5&&-1n>-1.5&&1.5>1n;",
        "!(1n<NaN)&&!(1n>='x')&&1n!=NaN;",
        "0n==false&&1n==true&&0n!=null;",
        "!0n&&!!1n&&!Boolean(0n)&&Boolean(42n);",
        "var x=0;if(0n)x=1;x===0;",
        "new Number(1)!=new Number(1);",
        "'😀'<'\\ue000';",
    ]{success(&run(src,&["--tier=vm-only"]),"true\n","vm");}
}
