const out = typeof console==="object" ? s=>console.log(s):print;
function check(c,m){if(!c)throw Error(m);}
function throws(f,ctor){let caught=false;try{f();}catch(e){caught=e instanceof ctor;}check(caught,"expected "+ctor.name);}
let count=0,body=0;
const iterable={ [Symbol.iterator](){count++;throw new RangeError("get");}};
function* g([x]){body++;}
async function* ag([x]=iterable){body++;}
const o={*g([x]){body++;},async *ag([x]=iterable){body++;}};
class C{*g([x]){body++;} async *ag([x]=iterable){body++;}}
throws(()=>g(iterable),RangeError);
throws(()=>ag(),RangeError);
throws(()=>o.g(iterable),RangeError);
throws(()=>o.ag(),RangeError);
throws(()=>new C().g(iterable),RangeError);
throws(()=>new C().ag(),RangeError);
check(count===6&&body===0,"parameter/body ordering");
function* lazy(){const [x]=iterable;body++;}
const pending=lazy();check(count===6,"body deferred");
throws(()=>pending.next(),RangeError);
check(count===7&&body===0,"body execution");
function* left([x], y=x){yield y;}
check(left([3]).next().value===3,"left to right");
function* right([x=y],y=1){}
throws(()=>right([]),ReferenceError);
function* obj({x=7}={}){yield x;}
check(obj().next().value===7,"object default");
function* empty({}){}
throws(()=>empty(null),TypeError);
function* close([x]){yield x;}
let closed=0;const q={ [Symbol.iterator](){return {next(){return {done:false,value:9};},return(){closed++;return {};}};}};
const it=close(q);check(closed===1,"parameter iterator close before suspension");check(it.next().value===9,"value");
out("PARAMETER_INSTANTIATION_OK");
