function check(v,m){if(!v)throw new Error(m);}
let high="\ud800", low="\udc00", replacement="\ufffd";
check(high.charCodeAt(0)===55296&&low.charCodeAt(0)===56320,"numeric code units");
check(high!==replacement&&low!==high,"distinct string identities");
check(!high.isWellFormed()&&!low.isWellFormed()&&high.toWellFormed()===replacement,"well-formed conversion");
check(("\ud83d"+"\udca9").codePointAt(0)===128169,"surrogate concatenation");
check(String.fromCharCode(55296)===high&&String.fromCodePoint(56320)===low,"from code units");
check("😀"[0].charCodeAt(0)===55357&&"😀".charAt(1).charCodeAt(0)===56832,"astral indexing");
check(high.length===1&&typeof high==="string","primitive metadata");
check(JSON.stringify(high)==='"\\ud800"'&&JSON.parse('"\\udc00"')===low,"JSON preserves invalid UTF16");
check([...high][0]===high,"iterator preserves surrogate");
let thrown=false;try{encodeURI(high);}catch(e){thrown=e instanceof URIError;}check(thrown,"URI rejects invalid UTF16");
function digest(){const s="a😀".repeat(2000);let sum=0;for(let i=0;i<s.length;i++)sum+=s.charCodeAt(i);return sum;}
check(digest()===2000*(97+55357+56832),"indexed constant code unit cache");
const s="x".repeat(1000);String.prototype.charCodeAt=function(){return 7;};
check(s.charCodeAt(0)===7,"prototype mutation invalidates intrinsic fast path");
print("REFERENCE_UTF16_LOSSLESS_OK");
