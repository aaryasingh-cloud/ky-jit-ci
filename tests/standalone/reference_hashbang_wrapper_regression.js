function check(v,m){if(!v)throw new Error(m);}
function throws(C,f,m){let ok=false;try{f()}catch(e){ok=e instanceof C;}check(ok,m);}
check(eval("#! comment\n3")===3,"script hashbang");
check((0,eval)("#! comment\u2028 4")===4,"indirect eval hashbang");
function strict(){ "use strict"; return eval("#! ignored\r5"); }
check(strict()===5,"strict direct eval hashbang");
throws(SyntaxError,()=>eval(" #! bad"),"hashbang must be first");
throws(SyntaxError,()=>eval("#! ignored\n#! bad"),"second hashbang");
throws(SyntaxError,()=>Function("#! bad"),"function body hashbang");
let d=Object.getOwnPropertyDescriptor(BigInt.prototype,"constructor");
check(d.value===BigInt&&d.writable&&!d.enumerable&&d.configurable,"constructor descriptor");
d=Object.getOwnPropertyDescriptor(BigInt.prototype,Symbol.toStringTag);
check(d.value==="BigInt"&&!d.writable&&!d.enumerable&&d.configurable,"tag descriptor");
let old=BigInt.prototype.valueOf;
BigInt.prototype.valueOf=function(){return old.call(this)*2n;};
check(Object(3n)+1n===7n,"inherited bigint valueOf");
BigInt.prototype.valueOf=null;
BigInt.prototype.toString=null;
throws(TypeError,()=>1+Object(1n),"no valid primitive result");
Object.defineProperty(Number.prototype,"property",{get(){return 6},configurable:true});
let n=new Number();
n.property=8;
check(n.property===6&&!Object.hasOwn(n,"property"),"inherited getter-only wrapper property");
delete Number.prototype.property;
print("REFERENCE_HASHBANG_WRAPPER_OK");
