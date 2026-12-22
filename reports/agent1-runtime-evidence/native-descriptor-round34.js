function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var objects=[new Date(0),new Error("msg"),new Map(),new Set(),new WeakMap(),new WeakSet()];
for(var i=0;i<objects.length;i++){
 var o=objects[i];Object.defineProperty(o,"foo",{value:12,configurable:false});
 eq(o.foo,12);eq(Reflect.defineProperty(o,"foo",{value:11,configurable:true}),false);
 var caught=false;try{Object.defineProperty(o,"foo",{value:11,configurable:true});}catch(e){eq(e instanceof TypeError,true);caught=true;}
 eq(caught,true);eq(o.foo,12);
 var d=Object.getOwnPropertyDescriptor(o,"foo");eq(d.configurable,false);eq(d.enumerable,false);eq(d.writable,false);
 Object.defineProperty(o,"bar",{get:function(){return this.foo+1;},configurable:true});eq(o.bar,13);
 Object.seal(o);eq(Object.isSealed(o),true);eq(Reflect.defineProperty(o,"bar",{configurable:true}),false);
}
eq(objects[0].getTime(),0);eq(objects[1].message,"msg");
print("PASS");
