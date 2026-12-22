function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var a=new RegExp("abc","g");
eq(Object.getOwnPropertyNames(a).join(","),"lastIndex");
var d=Object.getOwnPropertyDescriptor(a,"lastIndex");
eq(d.value,0);eq(d.writable,true);eq(d.enumerable,false);eq(d.configurable,false);
a.extra=5;eq(a.source,"abc");eq(a.global,true);
Object.seal(a);eq(Object.isSealed(a),true);
a.lastIndex=4;eq(a.lastIndex,4);
eq(Reflect.deleteProperty(a,"lastIndex"),false);
Object.freeze(a);eq(Object.isFrozen(a),true);a.lastIndex=8;eq(a.lastIndex,4);
eq(a.source,"abc");eq(a.global,true);eq(a.extra,5);
var b=new RegExp("x");Object.preventExtensions(b);
eq(Object.isExtensible(b),false);b.newProp=1;eq(b.newProp,undefined);
eq(Reflect.defineProperty(b,"0",{value:1}),false);
print("PASS");
