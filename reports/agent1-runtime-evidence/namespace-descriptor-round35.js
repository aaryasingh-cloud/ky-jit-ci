function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
eq(typeof Math,"object");eq(typeof JSON,"object");eq(Math.abs(-3),3);eq(JSON.parse('{"a":1}').a,1);
eq(Object.keys(Math).length,0);eq(Object.keys(JSON).length,0);
eq(Object.getOwnPropertyDescriptor(Math,"PI").writable,false);
eq(Object.getOwnPropertyDescriptor(Math,"PI").configurable,false);
eq(Object.getOwnPropertyDescriptor(JSON,"parse").enumerable,false);
eq(Object.getPrototypeOf(Math),Object.prototype);eq(Object.getPrototypeOf(JSON),Object.prototype);
Object.prototype.value=9;
var a={};Object.defineProperty(a,"x",Math);Object.defineProperty(a,"y",JSON);eq(a.x,9);eq(a.y,9);
delete Object.prototype.value;
Object.defineProperty(Math,"x",{value:2,configurable:false});eq(Math.x,2);
eq(Reflect.defineProperty(Math,"x",{value:3}),false);
var old=JSON.parse;JSON.parse=function(){return 42;};eq(JSON.parse("null"),42);JSON.parse=old;
eq(Object.prototype.toString.call(Math),"[object Math]");eq(Object.prototype.toString.call(JSON),"[object JSON]");
print("PASS");
