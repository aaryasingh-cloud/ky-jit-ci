function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var calls=[],marker={},target={};
var handler={has(t,k){eq(t,target);eq(this,handler);calls.push(k);if(k==="boom")throw marker;return k==="yes"||k==="0";}};
var proxy=new Proxy(target,handler),nested=new Proxy(proxy,{}),child=Object.create(nested);
eq("yes" in child,true);eq(0 in child,true);eq(Reflect.has(child,"no"),false);
Object.defineProperty(child,"own",{get(){throw new Error("must not call getter");},configurable:true});
eq("own" in child,true);eq(Reflect.has(child,"own"),true);
eq(calls.join(","),"yes,0,no");
var caught=false;try{"boom" in child;}catch(e){eq(e,marker);caught=true;}eq(caught,true);
print("PASS");
