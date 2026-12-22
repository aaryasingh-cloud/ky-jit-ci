function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var b=new ArrayBuffer(4),s=new SharedArrayBuffer(4),v=new DataView(b);
var list=[b,s,v];
for(var i=0;i<list.length;i++){
 var o=list[i];o.extra=3;
 Object.freeze(o);eq(Object.isFrozen(o),true);
 eq(o.extra,3);o.extra=4;eq(o.extra,3);
 eq(o.byteLength,4);eq(Reflect.defineProperty(o,"newProp",{value:4}),false);
}
v.setUint8(0,42);eq(v.getUint8(0),42);
eq(v.buffer,b);eq(v.byteOffset,0);
print("PASS");
