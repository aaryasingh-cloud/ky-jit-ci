function check(v,m){if(!v)throw new Error(m);}
let log="";
function left(){log+="L";return {valueOf(){log+="l";return Symbol();}};}
function right(){log+="R";return {valueOf(){log+="r";throw Error("right converted");}};}
try{left()/right();throw Error("no exception");}catch(e){check(e instanceof TypeError,"left ToNumeric must throw");}
check(log==="LRl","arithmetic coercion order");
log="";
let g=(function*(){return {a:(log+="a"),...(yield 7),[(log+="k",yield 8)]:(yield 9),z:(log+="z")};})();
check(g.next().value===7&&log==="a","object spread suspension");
check(g.next({b:42}).value===8&&log==="ak","computed key suspension");
check(g.next("c").value===9&&log==="ak","computed value suspension");
let r=g.next(23);check(r.done&&r.value.b===42&&r.value.c===23&&log==="akz","resume object property state");
String.prototype[Symbol.iterator]=function*(){yield 3;yield 4;};
check(Uint8Array.from("ignored")[1]===4,"custom string iterator");
delete String.prototype[Symbol.iterator];
check(Uint8Array.from("12")[1]===2,"string array-like fallback");
print("REFERENCE_NUMERIC_ORDER_SUSPENDED_OBJECT_OK");
