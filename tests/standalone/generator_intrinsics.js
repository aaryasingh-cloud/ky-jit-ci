const out=typeof console==="object"?s=>console.log(s):print;
function check(x,label){if(!x)throw Error(label);}
function* g(){yield 3;}
async function* ag(){yield 4;}
async function af(){return 5;}
const G=Object.getPrototypeOf(g).constructor;
const AG=Object.getPrototypeOf(ag).constructor;
const AF=Object.getPrototypeOf(af).constructor;
for(const [f,C] of [[g,G],[ag,AG],[af,AF]]){
 check(typeof C==="function","constructor callable");
 check(C.prototype===Object.getPrototypeOf(f),"function kind prototype");
 check(C.prototype.constructor===C,"constructor identity");
 check(Object.getPrototypeOf(C)===Function,"constructor parent");
 const d=Object.getOwnPropertyDescriptor(C.prototype,"constructor");
 check(!d.writable&&!d.enumerable&&d.configurable,"constructor descriptor");
}
const gi=g(), ai=ag();
check(Object.getPrototypeOf(gi)===g.prototype,"generator own prototype");
check(Object.getPrototypeOf(ai)===ag.prototype,"async generator own prototype");
check(!Object.prototype.hasOwnProperty.call(g.prototype,"constructor"),"generator instance prototype own keys");
check(gi.next().value===3,"generator next");
let caught=false;
try{G.prototype.prototype.next.call({});}catch(e){caught=e instanceof TypeError;}
check(caught,"sync brand");
const f=G("x","yield x+1;");
check(f(7).next().value===8,"dynamic generator");
const h=AF("x","return x+2;");
let assertions=0;
Promise.all([
 ai.next().then(r=>{check(r.value===4&&!r.done,"async next");assertions++;}),
 AG.prototype.prototype.next.call({}).then(()=>{throw Error("bad async brand");},e=>{check(e instanceof TypeError,"async brand");assertions++;}),
 AG.prototype.prototype.next.call(g()).then(()=>{throw Error("bad sync brand");},e=>{check(e instanceof TypeError,"async sync receiver brand");assertions++;}),
 h(8).then(v=>{check(v===10,"dynamic async function");assertions++;}),
 AG("x","yield x+3;")(9).next().then(r=>{check(r.value===12&&!r.done,"dynamic async generator");assertions++;})
]).then(()=>{check(assertions===5,"all callbacks ran");out("GENERATOR_INTRINSICS_OK checks=5");});
