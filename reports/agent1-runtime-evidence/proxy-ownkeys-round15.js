function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function typeError(f){var threw=false;try{f();}catch(e){threw=e instanceof TypeError;}eq(threw,true);}
var s=Symbol("s"),t={x:1,y:2};t[s]=3;
var calls=[],p=new Proxy(t,{ownKeys(t){calls.push("keys");return {get length(){calls.push("len");return 3;},get 0(){calls.push("0");return s;},get 1(){calls.push("1");return "y";},get 2(){calls.push("2");return "x";}};}});
var keys=Reflect.ownKeys(p);eq(keys.length,3);eq(keys[0],s);eq(keys[1],"y");eq(keys[2],"x");eq(calls.join(","),"keys,len,0,1,2");
eq(Object.getOwnPropertyNames(p).join(","),"y,x");eq(Object.keys(p).join(","),"y,x");
eq(Reflect.ownKeys(new Proxy(t,{})).length,3);
typeError(function(){Reflect.ownKeys(new Proxy(t,{ownKeys(){return ["x","x"];}}));});
typeError(function(){Reflect.ownKeys(new Proxy(t,{ownKeys(){return [1];}}));});
Object.defineProperty(t,"x",{configurable:false});typeError(function(){Reflect.ownKeys(new Proxy(t,{ownKeys(){return ["y"];}}));});
Object.preventExtensions(t);typeError(function(){Reflect.ownKeys(new Proxy(t,{ownKeys(){return ["x","y",s,"z"];}}));});
eq(Reflect.ownKeys(p).length,3);
var token={},caught=false;try{Reflect.ownKeys(new Proxy({}, {ownKeys(){return {length:2,get 0(){throw token;},get 1(){throw 0;}};}}));}catch(e){eq(e,token);caught=true;}eq(caught,true);
print("PASS");
