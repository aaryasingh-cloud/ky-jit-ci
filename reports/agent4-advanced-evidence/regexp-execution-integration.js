function check(v){if(!v)throw new Error("RegExp execution");}
check(/^[$_a-zA-Z][$_a-zA-Z0-9]*$/u.test("fractionalSecondDigits"));
let r=/(?<x>a)/dg;
let m=r.exec("ba");check(m[0]==="a"&&m.index===1&&m.groups.x==="a"&&m.indices.groups.x===m.indices[1]);
check(r.lastIndex===2&&!r.test("ba")&&r.lastIndex===0);
let log="", custom={get exec(){log+="g";return function(s){log+="c"+s;return {};};}};
check(RegExp.prototype.test.call(custom,{toString(){log+="s";return "x";}})&&log==="sgcx");
let q=/a/g;Object.defineProperty(q,"lastIndex",{writable:false});
let caught=false;try{q.test("a");}catch(e){caught=e instanceof TypeError;}check(caught);
print("AGENT4_REGEXP_EXECUTION_OK");
