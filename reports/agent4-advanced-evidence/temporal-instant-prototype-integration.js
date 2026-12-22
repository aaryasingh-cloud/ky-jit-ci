function check(v){if(!v)throw new Error("Instant prototype");}
const I=Temporal.Instant,p=I.prototype;
check(Object.getPrototypeOf(p)===Object.prototype);
check(Object.prototype.toString.call(p)==="[object Temporal.Instant]");
check(Object.isExtensible(p)&&!p.hasOwnProperty("prototype"));
let d=Object.getOwnPropertyDescriptor(p,"constructor");check(d.value===I&&d.writable&&!d.enumerable&&d.configurable);
p.constructor=17;check(p.constructor===17);check(delete p.constructor);Object.defineProperty(p,"constructor",d);check(p.constructor===I);
let t=Object.getOwnPropertyDescriptor(p,Symbol.toStringTag);check(t.value==="Temporal.Instant"&&!t.writable&&!t.enumerable&&t.configurable);
let q=Object.getOwnPropertyDescriptor(I,"prototype");check(q.value===p&&!q.writable&&!q.enumerable&&!q.configurable);
check(!Reflect.set(I,"prototype",{}));check(!Reflect.deleteProperty(I,"prototype"));
print("AGENT4_INSTANT_PROTOTYPE_OK");
