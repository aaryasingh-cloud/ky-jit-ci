function check(x,m){if(!x)throw Error(m);}
check(Int8Array[Symbol.isConcatSpreadable]===undefined,"missing symbol key");
const a=[1].concat(Int8Array);
check(a.length===2&&a[1]===Int8Array,"constructor is not spread");
check("\ud800".replace(/\S/g,"x")==="x","replace lone surrogate");
check("😀".replace(/./g,"x")==="xx","nonunicode code units");
check("😀".replace(/./gu,"x")==="x","unicode code points");
check("😀".replace(/\ud83d/,"") .charCodeAt(0)===0xde00,"preserve remaining unit");
check("a".replace(/a/,"\ud800").charCodeAt(0)===0xd800,"replacement units");
let r=/./g, err={};Object.defineProperty(r,"flags",{get(){throw err;}});
try{r[Symbol.replace]("abc","x");throw Error("no flags exception");}catch(e){check(e===err,"flags access order");}
print("REFERENCE_PROPERTY_LOOKUP_REGEXP_REPLACE_OK");
