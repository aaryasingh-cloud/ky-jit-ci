function check(v,m){if(!v)throw new Error(m);}
let named=0;
named ||= function(){};
check(named.name==="named","logical or name");
named &&= ()=>1;
check(named.name==="named","logical and name");
let clazz=null;
clazz ??= class {};
check(clazz.name==="clazz","nullish class name");
let preserved=named;
named ||= function(){throw new Error("must not execute")};
check(named===preserved,"logical short circuit");
let evaluated=0,coerced=0;
let obj={m(){delete super[(evaluated++,{toString(){coerced++;return "x"}})];}};
let threw=false;try{obj.m();}catch(e){threw=e instanceof ReferenceError;}
check(threw&&evaluated===1&&coerced===0,"delete super reference evaluation");
threw=false;try{delete Object[0][0];}catch(e){threw=e instanceof TypeError;}
check(threw,"missing builtin index");
Function.prototype[0]=42;
check(Object[0]===42,"inherited builtin index");
delete Function.prototype[0];
print("REFERENCE_ASSIGNMENT_DELETE_OK");
