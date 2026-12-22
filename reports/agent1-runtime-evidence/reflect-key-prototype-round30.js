function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var k,log=[];
k=Object.create(new Proxy({}, {get(t,p,r){eq(r,k);log.push(p===Symbol.toPrimitive?"primitive":p);if(p===Symbol.toPrimitive)return function(h){eq(this,k);eq(h,"string");return "x";};}}));
eq(Reflect.get({x:42},k),42);eq(log.join(","),"primitive");
print("PASS");
