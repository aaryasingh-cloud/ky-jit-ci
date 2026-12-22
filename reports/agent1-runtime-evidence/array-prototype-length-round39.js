function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var target=Object.create(Array.prototype),p=new Proxy(target,{});
eq("foo" in p,false);eq("length" in p,true);eq(p.length,0);
var d=Object.getOwnPropertyDescriptor(Array.prototype,"length");
eq(d.value,0);eq(d.writable,true);eq(d.enumerable,false);eq(d.configurable,false);
eq(Reflect.deleteProperty(Array.prototype,"length"),false);
eq([1,2,3].length,3);
print("PASS");
