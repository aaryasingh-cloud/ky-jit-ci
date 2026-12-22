function check(v,m){if(!v)throw new Error(m);}
check(/\p{Surrogate}/u.test("\ud800"),"surrogate Unicode property");
check(!/\p{Surrogate}/u.test("\ufffd"),"replacement is distinct");
let r=/./dg,m=r.exec("😀");
check(m[0].charCodeAt(0)===55357&&m[0].length===1&&r.lastIndex===1&&m.indices[0][1]===1,"half surrogate capture");
m=r.exec("😀");check(m[0].charCodeAt(0)===56832&&m.index===1&&r.lastIndex===2,"second half");
check(r.exec("😀")===null&&r.lastIndex===0,"end resets index");
m=/(?<x>.)/du.exec("\ud800");
check(m.groups.x==="\ud800"&&m.indices.groups.x[1]===1&&m.input==="\ud800","named capture");
check(/./u.exec("😀")[0]==="😀","Unicode code point");
print("REFERENCE_REGEXP_UTF16_OK");
check(new RegExp("\ud800","u").test("\ud800"),"constructor surrogate");
check(new RegExp("\ud800","u").source==="\ud800","source preserves raw unit");
check(/[\ud800-\udfff]/u.test("\udfff"),"range of surrogate units");
check(/./g[Symbol.match]("😀").length===2,"global code unit matches");
check(/./[Symbol.search]("\ud800")===0,"search surrogate");
check(decodeURI("\ud800%41")==="\ud800A","decode raw surrogate");
check("abc".padEnd(6,"💩").charCodeAt(5)===0xd83d,"pad truncation");
