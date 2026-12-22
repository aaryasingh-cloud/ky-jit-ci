function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function typeError(f){var threw=false;try{f();}catch(e){threw=e instanceof TypeError;}eq(threw,true);}
var t={x:1},h={get(t,k){return t[k]+1;}},r=Proxy.revocable(t,h);
eq(r.proxy.x,2);eq(typeof r.revoke,"function");eq(r.revoke.length,0);eq(r.revoke.name,"");
var f=r.revoke;eq(f(),undefined);eq(f(),undefined);
typeError(function(){return r.proxy.x;});
typeError(function(){r.proxy.x=2;});
typeError(function(){return "x" in r.proxy;});
typeError(function(){return delete r.proxy.x;});
typeError(function(){Reflect.ownKeys(r.proxy);});
typeError(function(){Reflect.getOwnPropertyDescriptor(r.proxy,"x");});
typeError(function(){Reflect.defineProperty(r.proxy,"x",{});});
typeError(function(){Reflect.getPrototypeOf(r.proxy);});
typeError(function(){Reflect.setPrototypeOf(r.proxy,null);});
typeError(function(){Reflect.isExtensible(r.proxy);});
typeError(function(){Reflect.preventExtensions(r.proxy);});
var a=Proxy.revocable({a:1},{}),b=Proxy.revocable({a:2},{});eq(a.revoke===b.revoke,false);a.revoke();eq(b.proxy.a,2);
typeError(function(){new b.revoke();});
var nested=new Proxy(a.proxy,{});typeError(function(){return nested.a;});
typeError(function(){Proxy.revocable(null,{});});typeError(function(){Proxy.revocable(1n,{});});
print("PASS");
