function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var log=[],key;
key=new Proxy({}, {get(t,k,r){eq(r,key);log.push(k===Symbol.toPrimitive?"primitive":k);if(k==="toString")return function(){eq(this,key);return "x";};}});
eq(Reflect.get({x:42},key),42);eq(log.join(","),"primitive,toString");
log=[];var n=new Proxy({}, {get(t,k){log.push(k===Symbol.toPrimitive?"primitive":k);if(k==="valueOf")return function(){eq(this,n);return 2;};}});
eq(Reflect.apply(function(a,b){return a+b;},null,{length:n,0:3,1:4}),7);eq(log.join(","),"primitive,valueOf");
var token={},caught=false;
try{Reflect.get({},new Proxy({}, {get(){throw token;}}));}catch(e){eq(e,token);caught=true;}
eq(caught,true);
print("PASS");
