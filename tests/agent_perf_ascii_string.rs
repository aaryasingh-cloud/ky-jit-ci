// Run against the real VM and the independently generated Node oracle.
// No missing-binary skip: a failing child or mismatch is a test failure.
use jx_ir::runtime::value::Value;
use jx_ir::vm::interpreter::Interpreter;
use std::process::Command;

fn int_result(v: Value) -> Option<u32> {
    match v {
        Value::Int(i) => Some(i as u32),
        Value::Float(f) | Value::Number(f) if f.is_nan() => None,
        Value::Undefined => None,
        other => panic!("unexpected index result: {other:?}"),
    }
}
fn string_unit(v: Value) -> Option<u32> {
    match v {
        Value::String(s) => s.encode_utf16().next().map(u32::from),
        Value::Utf16String(u) => u.first().copied().map(u32::from),
        Value::Undefined => None,
        other => panic!("unexpected string result: {other:?}"),
    }
}
#[test]
fn node_utf16_index_differential() {
    let oracle = Command::new("node").arg("-e").arg(r#"
const ss=["", "a", "aéz", "a😀b", "東京", "\ud800", "\udc00", "\ud800x\udc00",
          "a".repeat(255), "a".repeat(256), "a".repeat(257),
          "a".repeat(511)+"é", "a".repeat(512), "a".repeat(250)+"😀"+"z".repeat(260),
          "z".repeat(512), "\ud800".repeat(300)];
let seed=1234567;
const rnd=()=>seed=(Math.imul(seed,1664525)+1013904223)>>>0;
const abc=["a","z","é","中","😀","\ud800","\udc00","\u0000"];
for(let n=0;n<12;n++){let s="";for(let i=0;i<300+n;i++)s+=abc[rnd()%abc.length];ss.push(s);}
for(const s of ss){
  console.log("S\t"+Array.from({length:s.length},(_,i)=>s.charCodeAt(i).toString(16)).join(","));
  const ix=[-2147483648,-s.length-1,-s.length,-1,...Array.from({length:s.length+2},(_,i)=>i),2147483647];
  for(const i of ix) console.log([i,s.length,s.charCodeAt(i),s.codePointAt(i),s.at(i)?.charCodeAt(0),s.charAt(i).charCodeAt(0)].map(x=>x===undefined||Number.isNaN(x)?"-":x).join("\t"));
}
"#).output().expect("Node must be installed");
    assert!(oracle.status.success(), "{:?}", oracle.stderr);
    let output = String::from_utf8(oracle.stdout).unwrap();
    let mut vm = Interpreter::new();
    let mut v = Value::Undefined;
    let mut rows = 0;
    for line in output.lines() {
        let f: Vec<_> = line.split('\t').collect();
        if f[0] == "S" {
            v = Value::from_utf16_units(
                f[1].split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| u16::from_str_radix(s, 16).unwrap())
                    .collect(),
            );
            continue;
        }
        let i = Value::Int(f[0].parse().unwrap());
        let expected = |n: usize| f[n].parse::<u32>().ok();
        assert_eq!(
            int_result(vm.vm_str_len_op(v.clone()).unwrap()),
            expected(1)
        );
        assert_eq!(
            int_result(vm.vm_string_char_code_at(v.clone(), i.clone()).unwrap()),
            expected(2)
        );
        assert_eq!(
            int_result(vm.vm_string_code_point_at(v.clone(), i.clone()).unwrap()),
            expected(3)
        );
        assert_eq!(
            string_unit(vm.vm_string_at(v.clone(), i.clone()).unwrap()),
            expected(4)
        );
        assert_eq!(
            string_unit(vm.vm_string_char_at(v.clone(), i).unwrap()),
            expected(5)
        );
        rows += 1;
    }
    assert!(rows > 5000);
}

#[test]
fn cache_boundary_and_large_unicode_differential_against_utf16_units() {
    let mut vm = Interpreter::new();
    let lengths = [0usize, 1, 255, 256, 257, 4096, 8000, 16000, 32000, 64000, 128000, 256000, 262144, 262145];
    for kind in ["ascii", "latin1", "bmp", "astral"] {
        for n in lengths {
            let ch = match kind {
                "ascii" => "a",
                "latin1" => "é",
                "bmp" => "中",
                _ => "😀",
            };
            let string = ch.repeat(n);
            let units: Vec<u16> = string.encode_utf16().collect();
            let length = units.len();
            let indices = [-1i64, 0, 1, 254, 255, 256, 257,
                (length / 2) as i64, length.saturating_sub(1) as i64,
                length as i64, length as i64 + 1, i32::MAX as i64];
            let value = Value::String(string.into());
            assert_eq!(int_result(vm.vm_str_len_op(value.clone()).unwrap()), Some(length as u32));
            for i in indices {
                let key = Value::Int(i as i32);
                let expected_u = usize::try_from(i).ok().and_then(|i| units.get(i).copied());
                assert_eq!(int_result(vm.vm_string_char_code_at(value.clone(),key.clone()).unwrap()),
                    expected_u.map(u32::from),"charCodeAt {kind} n={n} i={i}");
                let expected_point = usize::try_from(i).ok()
                    .and_then(|i| jx_ir::runtime::string::code_point_at(&units,i));
                assert_eq!(int_result(vm.vm_string_code_point_at(value.clone(),key.clone()).unwrap()),
                    expected_point,"codePointAt {kind} n={n} i={i}");
                let at = if i < 0 {length.checked_sub(i.unsigned_abs() as usize)}
                    else {usize::try_from(i).ok()};
                let expected_at = at.and_then(|i| units.get(i)).copied();
                assert_eq!(string_unit(vm.vm_string_at(value.clone(),key).unwrap()),
                    expected_at.map(u32::from),"at {kind} n={n} i={i}");
            }
        }
    }
}
